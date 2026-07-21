#!/usr/bin/env python3
"""Evaluate VLM reranking on a frozen RoboCasa memory snapshot.

This is deliberately independent of the agent loop. It opens an existing FAISS
index for text queries, builds small controlled candidate pools from RGB frames,
and calls ``GeminiClient.rerank_memory_candidates`` directly. The scan's images,
metadata, episodic-memory files, and FAISS index are never written; by default,
reports are written only below ``scan_dir/vlm_rerank/``.

``--response-replay`` replaces Gemini with recorded JSON responses for offline
evaluation plumbing tests. Replay output is always marked
``live_vlm_schema_verified=false`` and must not be presented as evidence that a
VLM was actually exercised. Metrics cover controlled candidate pools, not the
production FAISS top-k list; full-snapshot FAISS Hit@K is reported separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_FILE = Path(__file__).with_name("robocasa_rerank_cases.json")
MEMORY_ID_RE = re.compile(r"mem_(\d{6})\Z")
INDEX_FILES = ("index.bin", "frame_paths.json", "mask_indices.json")


def _memory_index(memory_id: str) -> int:
    match = MEMORY_ID_RE.fullmatch(memory_id)
    if match is None:
        raise ValueError(f"invalid memory id: {memory_id!r}")
    return int(match.group(1))


def precision_at_one(order: list[str], relevance: dict[str, int]) -> Optional[float]:
    """Binary precision at one; None when the case intentionally has no positives."""
    if not any(value > 0 for value in relevance.values()):
        return None
    if not order:
        return 0.0
    return float(relevance[order[0]] > 0)


def average_precision(order: list[str], relevance: dict[str, int]) -> Optional[float]:
    """Average precision after converting graded relevance to relevant/not relevant."""
    positive_count = sum(value > 0 for value in relevance.values())
    if positive_count == 0:
        return None
    hits = 0
    accumulated = 0.0
    for rank, memory_id in enumerate(order, start=1):
        if relevance[memory_id] > 0:
            hits += 1
            accumulated += hits / rank
    return accumulated / positive_count


def ndcg(order: list[str], relevance: dict[str, int]) -> Optional[float]:
    """Full-list nDCG using graded gains (2**relevance - 1)."""
    ideal = sorted(relevance.values(), reverse=True)
    ideal_dcg = sum(
        (2 ** value - 1) / math.log2(rank + 1)
        for rank, value in enumerate(ideal, start=1)
    )
    if ideal_dcg == 0:
        return None
    actual_dcg = sum(
        (2 ** relevance[memory_id] - 1) / math.log2(rank + 1)
        for rank, memory_id in enumerate(order, start=1)
    )
    return actual_dcg / ideal_dcg


def ranking_metrics(order: list[str], relevance: dict[str, int]) -> dict[str, Optional[float]]:
    expected = set(relevance)
    if len(order) != len(expected) or set(order) != expected:
        raise ValueError("metric order must be an exact permutation of relevance ids")
    return {
        "precision_at_1": precision_at_one(order, relevance),
        "average_precision": average_precision(order, relevance),
        "ndcg": ndcg(order, relevance),
    }


def validate_rerank_response(
    response: Any,
    candidate_ids: list[str],
) -> tuple[list[str], dict[str, dict]]:
    """Validate the exact production rerank schema without fallback or truncation."""
    if not isinstance(response, dict):
        raise ValueError("rerank response must be a JSON object")
    expected = set(candidate_ids)
    ranked_ids = response.get("ranked_ids")
    if not isinstance(ranked_ids, list):
        raise ValueError("ranked_ids must be a list")
    if any(not isinstance(memory_id, str) for memory_id in ranked_ids):
        raise ValueError("ranked_ids must contain only memory-id strings")
    if (
        len(ranked_ids) != len(candidate_ids)
        or len(set(ranked_ids)) != len(ranked_ids)
        or set(ranked_ids) != expected
    ):
        raise ValueError("ranked_ids must be an exact permutation of candidate ids")

    raw_analysis = response.get("candidates_analysis")
    if not isinstance(raw_analysis, list) or len(raw_analysis) != len(candidate_ids):
        raise ValueError("candidates_analysis must contain exactly one entry per candidate")
    analysis_by_id: dict[str, dict] = {}
    for entry in raw_analysis:
        if not isinstance(entry, dict):
            raise ValueError("each candidates_analysis entry must be an object")
        memory_id = entry.get("memory_id")
        if not isinstance(memory_id, str):
            raise ValueError("each candidates_analysis memory_id must be a string")
        if memory_id not in expected or memory_id in analysis_by_id:
            raise ValueError("candidates_analysis ids must exactly match candidate ids")
        confidence = entry.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(f"confidence for {memory_id} must be numeric")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence for {memory_id} must be finite and in [0, 1]")
        if not isinstance(entry.get("object_location"), str):
            raise ValueError(f"object_location for {memory_id} must be a string")
        if not isinstance(entry.get("reasoning"), str):
            raise ValueError(f"reasoning for {memory_id} must be a string")
        normalized = dict(entry)
        normalized["confidence"] = confidence
        analysis_by_id[memory_id] = normalized
    if set(analysis_by_id) != expected:
        raise ValueError("candidates_analysis ids must exactly match candidate ids")
    return list(ranked_ids), analysis_by_id


def _load_cases(
    path: Path,
    selected: Optional[list[str]],
) -> tuple[int, list[dict], dict]:
    with open(path, encoding="utf-8") as file:
        payload = json.load(file)
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported case schema: {payload.get('schema_version')!r}")
    snapshot_last_frame = int(payload["snapshot_last_frame"])
    if snapshot_last_frame != 72:
        raise ValueError(
            f"controlled evaluation must freeze snapshot_last_frame=72, got {snapshot_last_frame}"
        )
    scene = payload.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("case file must declare its frozen RoboCasa scene")
    required_scene_fields = ("task", "layout", "style", "seed", "baseline_frame_count")
    if any(field not in scene for field in required_scene_fields):
        raise ValueError("case-file scene contract is incomplete")
    required_sessions = payload.get("required_live_sessions")
    if not isinstance(required_sessions, list) or not required_sessions:
        raise ValueError("case file must declare the live sessions behind temporal labels")
    dataset_contract = {
        "scene": dict(scene),
        "required_live_sessions": list(required_sessions),
    }
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("case file has no cases")

    seen_case_ids: set[str] = set()
    normalized: list[dict] = []
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not re.fullmatch(r"[a-z0-9_]+", case_id):
            raise ValueError(f"invalid case id: {case_id!r}")
        if case_id in seen_case_ids:
            raise ValueError(f"duplicate case id: {case_id}")
        seen_case_ids.add(case_id)
        query = case.get("query")
        candidate_ids = case.get("candidate_ids")
        relevance = case.get("relevance")
        known_positive_ids = case.get("known_positive_ids", [])
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"case {case_id} has no query")
        if not isinstance(candidate_ids, list) or len(candidate_ids) < 2:
            raise ValueError(f"case {case_id} needs at least two candidates")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError(f"case {case_id} has duplicate candidates")
        if not isinstance(relevance, dict) or set(relevance) != set(candidate_ids):
            raise ValueError(f"case {case_id} relevance must exactly cover candidates")
        for memory_id in candidate_ids + list(known_positive_ids):
            frame_idx = _memory_index(memory_id)
            if frame_idx > snapshot_last_frame:
                raise ValueError(f"case {case_id} leaks post-snapshot frame {memory_id}")
        normalized_relevance = {}
        for memory_id, value in relevance.items():
            if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2):
                raise ValueError(f"case {case_id} relevance must be 0, 1, or 2")
            normalized_relevance[memory_id] = value
        absent = bool(case.get("absent_target", False))
        if absent != (not any(value > 0 for value in normalized_relevance.values())):
            raise ValueError(f"case {case_id} absent_target disagrees with relevance")
        if absent and known_positive_ids:
            raise ValueError(f"absent case {case_id} cannot have known positives")
        normalized.append({
            "id": case_id,
            "query": query.strip(),
            "candidate_ids": list(candidate_ids),
            "relevance": normalized_relevance,
            "known_positive_ids": list(known_positive_ids),
            "absent_target": absent,
        })

    if selected:
        if len(set(selected)) != len(selected):
            raise ValueError("--case selections must not contain duplicates")
        unknown = [case_id for case_id in selected if case_id not in seen_case_ids]
        if unknown:
            raise ValueError("unknown case(s): " + ", ".join(unknown))
        selected_set = set(selected)
        normalized = [case for case in normalized if case["id"] in selected_set]
        # Preserve CLI order so a targeted replay file is easy to reason about.
        by_id = {case["id"]: case for case in normalized}
        normalized = [by_id[case_id] for case_id in selected]
    return snapshot_last_frame, normalized, dataset_contract


def _validate_dataset_contract(scan_dir: Path, contract: dict) -> None:
    """Refuse controlled labels when the scan is not the frozen source dataset."""
    manifest_path = scan_dir / "scan_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"scan manifest is missing: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)
    actual_scene = manifest.get("scene", {})
    expected_scene = contract["scene"]
    for field in ("task", "layout", "style", "seed"):
        if actual_scene.get(field) != expected_scene[field]:
            raise ValueError(
                f"case-file scene {field}={expected_scene[field]!r} does not match "
                f"scan value {actual_scene.get(field)!r}"
            )
    if int(manifest.get("frame_count", -1)) != int(expected_scene["baseline_frame_count"]):
        raise ValueError("baseline frame count does not match the controlled case file")

    for expected in contract["required_live_sessions"]:
        session_id = expected.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("required live session has no valid session_id")
        session_path = scan_dir / "live_sessions" / session_id / "session.json"
        if not session_path.is_file():
            raise FileNotFoundError(f"required frozen live session is missing: {session_path}")
        with open(session_path, encoding="utf-8") as file:
            session = json.load(file)
        if session.get("status") != "complete" or session.get("session_id") != session_id:
            raise ValueError(f"required live session is incomplete: {session_id}")
        if (
            int(session.get("first_frame_idx", -1)) != int(expected["first_frame_idx"])
            or int(session.get("last_frame_idx", -1)) != int(expected["last_frame_idx"])
        ):
            raise ValueError(f"required live session frame range changed: {session_id}")
        phase_ids = {"before_change": [], "after_change": []}
        for frame in session.get("frames", []):
            phase = frame.get("phase")
            if phase in phase_ids:
                phase_ids[phase].append(frame.get("memory_id"))
        if phase_ids["before_change"] != expected.get("before_memory_ids"):
            raise ValueError(f"before-change labels changed for session {session_id}")
        if phase_ids["after_change"] != expected.get("after_memory_ids"):
            raise ValueError(f"after-change labels changed for session {session_id}")


def _frame_record(scan_dir: Path, memory_id: str) -> dict:
    frame_idx = _memory_index(memory_id)
    stem = f"{frame_idx:06d}"
    image_path = scan_dir / "color" / f"{stem}.png"
    pose_path = scan_dir / "robot_xy" / f"{stem}.txt"
    metadata_path = scan_dir / "frame_meta" / f"{stem}.json"
    if not image_path.is_file():
        raise FileNotFoundError(f"missing controlled candidate image: {image_path}")
    pose: list[float] = []
    if pose_path.is_file():
        values = pose_path.read_text(encoding="utf-8").split()
        try:
            pose = [float(value) for value in values[:3]]
        except ValueError as exc:
            raise ValueError(f"invalid pose sidecar: {pose_path}") from exc
    timestamp = None
    if metadata_path.is_file():
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata.get("memory_id") not in (None, memory_id):
            raise ValueError(f"metadata id mismatch for {memory_id}")
        timestamp = metadata.get("timestamp") or metadata.get("captured_at")
    return {
        "memory_id": memory_id,
        "frame_idx": frame_idx,
        "image_path": str(image_path),
        "robot_pose": pose,
        "timestamp": timestamp,
    }


def _wait_ready(worker, timeout: float = 300.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if worker.is_ready:
            return
        if not worker._thread.is_alive():
            raise RuntimeError("EmbeddingWorker exited before becoming ready")
        time.sleep(0.2)
    raise TimeoutError(f"embedding model did not become ready within {timeout:.0f}s")


def _query_snapshot(worker, query: str, snapshot_last_frame: int) -> list[dict]:
    raw = worker.query_text(query, top_k=-1)
    results = []
    seen: set[str] = set()
    for item in raw:
        stem = Path(str(item.get("frame_path", ""))).stem
        try:
            frame_idx = int(stem)
        except ValueError:
            continue
        if frame_idx > snapshot_last_frame:
            continue
        memory_id = f"mem_{frame_idx:06d}"
        if memory_id in seen:
            continue
        seen.add(memory_id)
        results.append({
            "memory_id": memory_id,
            "frame_idx": frame_idx,
            "score": float(item.get("score", 0.0)),
        })
    if not results:
        raise RuntimeError(f"embedding query returned no snapshot frames for {query!r}")
    return results


def _permutation(base_order: list[str], case_id: str, permutation: int) -> list[str]:
    if permutation == 0:
        return list(base_order)
    digest = hashlib.sha256(f"{case_id}:{permutation}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    shuffled = list(base_order)
    rng.shuffle(shuffled)
    if shuffled == base_order and len(shuffled) > 1:
        shift = 1 + (permutation % (len(shuffled) - 1))
        shuffled = shuffled[shift:] + shuffled[:shift]
    return shuffled


def _load_replay(path: Path) -> dict[tuple[str, int], dict]:
    with open(path, encoding="utf-8") as file:
        payload = json.load(file)
    records = payload.get("responses") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("response replay must contain a responses list")
    responses: dict[tuple[str, int], dict] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each replay record must be an object")
        key = (str(record.get("case_id", "")), int(record.get("permutation", -1)))
        if key in responses:
            raise ValueError(f"duplicate replay response for {key[0]} permutation {key[1]}")
        response = record.get("response")
        if not isinstance(response, dict):
            raise ValueError(f"replay response for {key} must be an object")
        responses[key] = response
    return responses


def _confidence_metrics(
    analysis_by_id: dict[str, dict],
    relevance: dict[str, int],
) -> dict[str, Optional[float]]:
    positives = [
        analysis_by_id[memory_id]["confidence"]
        for memory_id, value in relevance.items()
        if value > 0
    ]
    negatives = [
        analysis_by_id[memory_id]["confidence"]
        for memory_id, value in relevance.items()
        if value == 0
    ]
    positive_mean = statistics.fmean(positives) if positives else None
    negative_mean = statistics.fmean(negatives) if negatives else None
    return {
        "positive_mean_confidence": positive_mean,
        "negative_mean_confidence": negative_mean,
        "positive_negative_confidence_gap": (
            positive_mean - negative_mean
            if positive_mean is not None and negative_mean is not None
            else None
        ),
        "negative_max_confidence": max(negatives) if negatives else None,
        "negative_false_positive_rate_at_0_5": (
            sum(value >= 0.5 for value in negatives) / len(negatives)
            if negatives else None
        ),
    }


def _write_contact_sheet(
    destination: Path,
    order: list[str],
    frames: dict[str, dict],
    relevance: dict[str, int],
    scores: dict[str, float],
    analysis_by_id: Optional[dict[str, dict]] = None,
) -> None:
    from PIL import Image, ImageDraw

    destination.parent.mkdir(parents=True, exist_ok=True)
    cell_w, image_h, label_h = 240, 220, 68
    columns = min(3, len(order))
    rows = math.ceil(len(order) / columns)
    sheet = Image.new("RGB", (columns * cell_w, rows * (image_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, memory_id in enumerate(order):
        image = Image.open(frames[memory_id]["image_path"]).convert("RGB")
        image.thumbnail((cell_w, image_h))
        column, row = index % columns, index // columns
        left = column * cell_w + (cell_w - image.width) // 2
        top = row * (image_h + label_h) + (image_h - image.height) // 2
        sheet.paste(image, (left, top))
        analysis = (analysis_by_id or {}).get(memory_id)
        confidence_line = (
            f" confidence={analysis['confidence']:.3f}" if analysis else ""
        )
        label = (
            f"rank={index + 1} {memory_id}\n"
            f"relevance={relevance[memory_id]} score={scores[memory_id]:.4f}\n"
            f"{confidence_line.strip()}"
        )
        draw.text((column * cell_w + 4, row * (image_h + label_h) + image_h + 3),
                  label, fill="black")
    sheet.save(destination, quality=90)


def _mean_optional(values: list[Optional[float]]) -> Optional[float]:
    present = [value for value in values if value is not None]
    return statistics.fmean(present) if present else None


def _write_summary_csv(path: Path, case_results: list[dict]) -> None:
    fields = [
        "case_id", "absent_target", "faiss_hit_at_k", "embedding_p_at_1",
        "embedding_ap", "embedding_ndcg", "valid_response_rate", "vlm_p_at_1",
        "vlm_ap", "vlm_ndcg", "delta_p_at_1", "delta_ap", "delta_ndcg",
        "negative_max_confidence",
        "negative_false_positive_rate_at_0_5", "mean_latency_seconds",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for case in case_results:
            embedding = case["embedding_metrics"]
            aggregate = case["vlm_aggregate"]
            writer.writerow({
                "case_id": case["case_id"],
                "absent_target": case["absent_target"],
                "faiss_hit_at_k": case["faiss_known_positive_hit_at_k"],
                "embedding_p_at_1": embedding["precision_at_1"],
                "embedding_ap": embedding["average_precision"],
                "embedding_ndcg": embedding["ndcg"],
                "valid_response_rate": aggregate["valid_response_rate"],
                "vlm_p_at_1": aggregate["mean_precision_at_1"],
                "vlm_ap": aggregate["mean_average_precision"],
                "vlm_ndcg": aggregate["mean_ndcg"],
                "delta_p_at_1": aggregate["mean_delta_precision_at_1"],
                "delta_ap": aggregate["mean_delta_average_precision"],
                "delta_ndcg": aggregate["mean_delta_ndcg"],
                "negative_max_confidence": aggregate["mean_negative_max_confidence"],
                "negative_false_positive_rate_at_0_5": aggregate[
                    "mean_negative_false_positive_rate_at_0_5"
                ],
                "mean_latency_seconds": aggregate["mean_latency_seconds"],
            })


def run(args) -> dict:
    scan_dir = Path(args.scan_dir).resolve()
    case_file = Path(args.case_file).resolve()
    if not (scan_dir / "color").is_dir():
        raise RuntimeError(f"scan has no color directory: {scan_dir}")
    snapshot_last_frame, cases, dataset_contract = _load_cases(case_file, args.cases)
    _validate_dataset_contract(scan_dir, dataset_contract)

    report_root = (scan_dir / "vlm_rerank").resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (report_root / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    )
    output_is_inside_scan = output_dir == scan_dir or scan_dir in output_dir.parents
    output_is_report_tree = output_dir == report_root or report_root in output_dir.parents
    if output_is_inside_scan and not output_is_report_tree:
        raise RuntimeError(
            "output inside scan_dir is allowed only below scan_dir/vlm_rerank"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    index_dir = scan_dir / f"retrieval_index_{args.model}"
    missing_index = [name for name in INDEX_FILES if not (index_dir / name).is_file()]
    if missing_index:
        raise RuntimeError(
            f"existing read-only index is incomplete at {index_dir}: {', '.join(missing_index)}"
        )

    frames: dict[str, dict] = {}
    for case in cases:
        for memory_id in case["candidate_ids"]:
            frames.setdefault(memory_id, _frame_record(scan_dir, memory_id))

    replay = None
    gemini = None
    if args.response_replay:
        backend = "replay"
        replay = _load_replay(Path(args.response_replay).resolve())
    else:
        backend = "gemini"
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is required unless --response-replay is used"
            )
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from agent.gemini_client import GeminiClient
        gemini = GeminiClient(
            api_key=api_key,
            model_name=args.vlm_model,
            log_dir=str(output_dir / "vlm_logs"),
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from memory.embedding import EmbeddingWorker

    worker = EmbeddingWorker(str(index_dir), model_name=args.model, device=args.device)
    case_results: list[dict] = []
    try:
        _wait_ready(worker)
        for case in cases:
            query_results = _query_snapshot(worker, case["query"], snapshot_last_frame)
            rank_by_id = {
                item["memory_id"]: rank for rank, item in enumerate(query_results)
            }
            score_by_id = {item["memory_id"]: item["score"] for item in query_results}
            missing_candidates = [
                memory_id for memory_id in case["candidate_ids"]
                if memory_id not in score_by_id
            ]
            if missing_candidates:
                raise RuntimeError(
                    f"index has no embedding rows for controlled candidates: {missing_candidates}"
                )
            embedding_order = sorted(
                case["candidate_ids"], key=lambda memory_id: rank_by_id[memory_id]
            )
            embedding_metrics = ranking_metrics(embedding_order, case["relevance"])
            recall_order = [item["memory_id"] for item in query_results[:args.recall_k]]
            known_positives = set(case["known_positive_ids"])
            hit_at_k = (
                bool(known_positives.intersection(recall_order))
                if known_positives else None
            )
            first_positive_rank = next(
                (rank + 1 for rank, item in enumerate(query_results)
                 if item["memory_id"] in known_positives),
                None,
            )
            case_dir = output_dir / case["id"]
            case_dir.mkdir(parents=True, exist_ok=True)
            _write_contact_sheet(
                case_dir / "embedding_order.jpg",
                embedding_order,
                frames,
                case["relevance"],
                score_by_id,
            )

            trials = []
            for permutation_index in range(args.permutations):
                input_order = _permutation(embedding_order, case["id"], permutation_index)
                candidate_metadata = []
                image_paths = []
                for memory_id in input_order:
                    frame = frames[memory_id]
                    candidate_metadata.append({
                        "memory_id": memory_id,
                        "retrieval_score": score_by_id[memory_id],
                        "frame_idx": frame["frame_idx"],
                        "timestamp": frame["timestamp"],
                        "robot_pose": frame["robot_pose"],
                    })
                    image_paths.append(frame["image_path"])

                start = time.monotonic()
                if replay is not None:
                    key = (case["id"], permutation_index)
                    if key not in replay:
                        raise RuntimeError(
                            f"response replay has no {case['id']} permutation {permutation_index}"
                        )
                    raw_response = replay[key]
                else:
                    raw_response = gemini.rerank_memory_candidates(
                        query=case["query"],
                        candidates=candidate_metadata,
                        image_paths=image_paths,
                    )
                latency = time.monotonic() - start
                trial = {
                    "permutation": permutation_index,
                    "input_order": input_order,
                    "latency_seconds": latency,
                    "valid_response": False,
                    "raw_response": raw_response,
                }
                try:
                    vlm_order, analysis_by_id = validate_rerank_response(
                        raw_response, input_order
                    )
                    metrics = ranking_metrics(vlm_order, case["relevance"])
                    confidence = _confidence_metrics(analysis_by_id, case["relevance"])
                    trial.update({
                        "valid_response": True,
                        "vlm_order": vlm_order,
                        "metrics": metrics,
                        "delta_vs_embedding": {
                            key: (
                                metrics[key] - embedding_metrics[key]
                                if metrics[key] is not None and embedding_metrics[key] is not None
                                else None
                            )
                            for key in metrics
                        },
                        "confidence": confidence,
                        "candidates_analysis": analysis_by_id,
                    })
                    _write_contact_sheet(
                        case_dir / f"vlm_permutation_{permutation_index:02d}.jpg",
                        vlm_order,
                        frames,
                        case["relevance"],
                        score_by_id,
                        analysis_by_id,
                    )
                except ValueError as exc:
                    trial["validation_error"] = str(exc)
                trials.append(trial)

            valid_trials = [trial for trial in trials if trial["valid_response"]]
            valid_count = len(valid_trials)
            aggregate = {
                "valid_response_rate": valid_count / len(trials),
                "mean_precision_at_1": _mean_optional([
                    trial["metrics"]["precision_at_1"] for trial in valid_trials
                ]),
                "mean_average_precision": _mean_optional([
                    trial["metrics"]["average_precision"] for trial in valid_trials
                ]),
                "mean_ndcg": _mean_optional([
                    trial["metrics"]["ndcg"] for trial in valid_trials
                ]),
                "mean_delta_precision_at_1": _mean_optional([
                    trial["delta_vs_embedding"]["precision_at_1"]
                    for trial in valid_trials
                ]),
                "mean_delta_average_precision": _mean_optional([
                    trial["delta_vs_embedding"]["average_precision"]
                    for trial in valid_trials
                ]),
                "mean_delta_ndcg": _mean_optional([
                    trial["delta_vs_embedding"]["ndcg"] for trial in valid_trials
                ]),
                "mean_negative_max_confidence": _mean_optional([
                    trial["confidence"]["negative_max_confidence"]
                    for trial in valid_trials
                ]),
                "mean_negative_false_positive_rate_at_0_5": _mean_optional([
                    trial["confidence"]["negative_false_positive_rate_at_0_5"]
                    for trial in valid_trials
                ]),
                "mean_latency_seconds": statistics.fmean(
                    trial["latency_seconds"] for trial in trials
                ),
            }
            case_results.append({
                "case_id": case["id"],
                "query": case["query"],
                "absent_target": case["absent_target"],
                "candidate_ids": case["candidate_ids"],
                "relevance": case["relevance"],
                "known_positive_ids": case["known_positive_ids"],
                "faiss_recall_k": args.recall_k,
                "faiss_recall_order": recall_order,
                "faiss_known_positive_hit_at_k": hit_at_k,
                "faiss_first_known_positive_rank": first_positive_rank,
                "embedding_order": embedding_order,
                "embedding_scores": {
                    memory_id: score_by_id[memory_id]
                    for memory_id in embedding_order
                },
                "embedding_metrics": embedding_metrics,
                "trials": trials,
                "vlm_aggregate": aggregate,
                "contact_sheets": {
                    "embedding_order": str(case_dir / "embedding_order.jpg"),
                    "vlm_pattern": str(case_dir / "vlm_permutation_XX.jpg"),
                },
            })
    finally:
        worker.stop()

    all_trials_valid = all(
        trial["valid_response"]
        for case in case_results
        for trial in case["trials"]
    )
    result = {
        "schema_version": 1,
        "ok": all_trials_valid,
        "backend": backend,
        "evaluation_scope": "controlled_candidate_pool",
        "live_vlm_schema_verified": backend == "gemini" and all_trials_valid,
        "vlm_model": args.vlm_model if backend == "gemini" else None,
        "embedding_model": args.model,
        "device": args.device,
        "scan_dir": str(scan_dir),
        "core_inputs_read_only": True,
        "report_output_inside_scan": output_is_report_tree,
        "case_file": str(case_file),
        "dataset_contract_validated": True,
        "snapshot_last_frame": snapshot_last_frame,
        "snapshot_frame_count": snapshot_last_frame + 1,
        "recall_k": args.recall_k,
        "permutations": args.permutations,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cases": case_results,
        "summary": {
            "case_count": len(case_results),
            "trial_count": sum(len(case["trials"]) for case in case_results),
            "valid_response_rate": statistics.fmean(
                case["vlm_aggregate"]["valid_response_rate"] for case in case_results
            ),
            "faiss_known_positive_hit_rate": _mean_optional([
                float(case["faiss_known_positive_hit_at_k"])
                if case["faiss_known_positive_hit_at_k"] is not None else None
                for case in case_results
            ]),
            "mean_delta_ndcg": _mean_optional([
                case["vlm_aggregate"]["mean_delta_ndcg"] for case in case_results
            ]),
        },
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    _write_summary_csv(output_dir / "summary.csv", case_results)
    print(json.dumps(result["summary"], indent=2))
    print(f"[rerank-eval] results: {output_dir}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only controlled VLM reranking evaluation for RoboCasa memory",
    )
    parser.add_argument("scan_dir")
    parser.add_argument("--model", default="siglip_base")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--recall-k", type=int, default=12)
    parser.add_argument("--case-file", default=str(DEFAULT_CASE_FILE))
    parser.add_argument("--case", dest="cases", action="append",
                        help="case id to run; repeatable; defaults to every case")
    parser.add_argument("--permutations", type=int, default=3)
    parser.add_argument("--vlm-model", default="gemini-2.5-pro")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--response-replay",
        help="offline JSON with responses[{case_id, permutation, response}]",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.recall_k <= 0:
        raise SystemExit("recall-k must be positive")
    if args.permutations <= 0:
        raise SystemExit("permutations must be positive")
    result = run(args)
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
