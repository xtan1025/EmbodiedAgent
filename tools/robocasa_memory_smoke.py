#!/usr/bin/env python3
"""Run the EmbodiedAgent memory core against a RoboCasa camera scan.

This deliberately stops before Habitat, navigation, Gemini reranking, or the
agent loop.  It verifies the portable chain the RoboCasa adapter depends on:

    RGB + [x, y, yaw]
      -> EpisodicMemory
      -> EmbeddingWorker / FAISS
      -> retrieve_memory_candidates
      -> image + memory_id + pose
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.episodic_memory import EpisodicMemory  # noqa: E402
from agent.toolbox_base import _in_time_window, _parse_hhmmss  # noqa: E402
from memory.embedding import EmbeddingWorker  # noqa: E402
from memory.retrieval import retrieve_memory_candidates  # noqa: E402


def _preflight() -> None:
    missing = []
    for name in ("faiss", "torch", "transformers", "sentencepiece", "google.protobuf"):
        try:
            found = importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            found = False
        if not found:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "missing memory runtime dependencies: " + ", ".join(missing)
        )


def _safe_rebuild_dir(path: Path, scan_dir: Path) -> None:
    resolved = path.resolve()
    root = scan_dir.resolve()
    if root not in resolved.parents:
        raise RuntimeError(f"refusing to rebuild path outside scan directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def _wait_ready(worker: EmbeddingWorker, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if worker.is_ready:
            return
        if not worker._thread.is_alive():
            raise RuntimeError("EmbeddingWorker exited before becoming ready")
        time.sleep(0.2)
    raise TimeoutError(f"embedding model did not become ready within {timeout:.0f}s")


def _load_pose(scan_dir: Path, frame_stem: str) -> tuple[np.ndarray, float]:
    path = scan_dir / "robot_xy" / f"{frame_stem}.txt"
    if not path.exists():
        raise RuntimeError(f"missing pose sidecar: {path}")
    values = np.loadtxt(path).reshape(-1)
    if len(values) < 3 or not np.isfinite(values[:3]).all():
        raise RuntimeError(f"invalid x y yaw pose: {path}")
    return values[:2].astype(float), float(values[2])


def _enqueue_missing_frames(worker: EmbeddingWorker, scan_dir: Path) -> int:
    existing = {str(Path(path)) for path in worker._embed_paths}
    queued = 0
    for image_path in sorted((scan_dir / "color").glob("*.png")):
        try:
            int(image_path.stem)
        except ValueError:
            continue
        canonical = str(image_path)
        if canonical in existing:
            continue
        xy, yaw = _load_pose(scan_dir, image_path.stem)
        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        worker.enqueue(rgb=rgb, frame_path=canonical, robot_xy=xy, robot_yaw=yaw)
        queued += 1
    worker.flush()
    return queued


def _validate_index_alignment(worker: EmbeddingWorker, scan_dir: Path) -> dict:
    color_paths = {
        str(path) for path in (scan_dir / "color").glob("*.png")
        if path.stem.isdigit()
    }
    embedded_paths = list(worker._embed_paths)
    indexed = int(worker._faiss_index.ntotal) if worker._faiss_index is not None else 0
    if len(embedded_paths) != indexed or len(worker._embed_midx) != indexed:
        raise RuntimeError(
            "FAISS vectors, frame paths, and mask indices are not the same length"
        )
    if len(set(embedded_paths)) != len(embedded_paths):
        raise RuntimeError("FAISS frame path map contains duplicate images")
    if set(embedded_paths) != color_paths:
        missing = sorted(color_paths - set(embedded_paths))
        stale = sorted(set(embedded_paths) - color_paths)
        raise RuntimeError(
            f"FAISS/image path mismatch: missing={missing[:5]} stale={stale[:5]}"
        )
    return {
        "vectors": indexed,
        "unique_frame_paths": len(embedded_paths),
        "mask_indices": len(worker._embed_midx),
        "matches_color_dataset": True,
    }


def _candidate_dict(candidate) -> dict:
    return {
        "memory_id": candidate.memory_id,
        "image_path": candidate.image_path,
        "robot_pose": candidate.robot_pose,
        "retrieval_score": candidate.retrieval_score,
        "timestamp": candidate.timestamp,
        "frame_idx": candidate.frame_idx,
    }


def _validate_candidate(candidate, memory: EpisodicMemory) -> None:
    if not re.fullmatch(r"mem_\d{6}", candidate.memory_id):
        raise RuntimeError(f"invalid memory id: {candidate.memory_id}")
    if not Path(candidate.image_path).is_file():
        raise RuntimeError(f"candidate image does not exist: {candidate.image_path}")
    if len(candidate.robot_pose) < 3:
        raise RuntimeError(f"candidate has no x y yaw pose: {candidate.memory_id}")
    stored = memory.get_pose(candidate.memory_id)
    if stored is None:
        raise RuntimeError(f"metadata lookup failed: {candidate.memory_id}")
    stored_xy, stored_yaw = stored
    if not np.allclose(stored_xy, candidate.robot_pose[:2], atol=1e-7):
        raise RuntimeError(f"pose mismatch for {candidate.memory_id}")
    if stored_yaw is None or not np.isclose(stored_yaw, candidate.robot_pose[2], atol=1e-7):
        raise RuntimeError(f"yaw mismatch for {candidate.memory_id}")


def _write_result_sheet(query: str, candidates: list, output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_w, image_h, label_h = 256, 256, 42
    sheet = Image.new("RGB", (cell_w * len(candidates), image_h + label_h), "white")
    draw = ImageDraw.Draw(sheet)
    for column, candidate in enumerate(candidates):
        image = Image.open(candidate.image_path).convert("RGB")
        image.thumbnail((cell_w, image_h))
        left = column * cell_w + (cell_w - image.width) // 2
        top = (image_h - image.height) // 2
        sheet.paste(image, (left, top))
        draw.text(
            (column * cell_w + 4, image_h + 3),
            f"{candidate.memory_id}\nscore={candidate.retrieval_score:.3f}",
            fill="black",
        )
    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_") or "query"
    destination = output_dir / f"{slug}.jpg"
    sheet.save(destination, quality=90)
    return str(destination)


def _query(worker: EmbeddingWorker, memory: EpisodicMemory, scan_dir: Path,
           query: str, top_k: int) -> list:
    candidates = retrieve_memory_candidates(
        query=query,
        index_dir=str(worker.index_dir),
        capture_out_dir=str(scan_dir),
        top_k=top_k,
        model=worker.model_name,
        episodic_memory=memory,
        embedding_worker=worker,
    )
    if not candidates:
        raise RuntimeError(f"query returned no candidates: {query!r}")
    for candidate in candidates:
        _validate_candidate(candidate, memory)
    return candidates


def _self_image_check(
    worker: EmbeddingWorker,
    memory: EpisodicMemory,
    scan_dir: Path,
    image_path: Path | None = None,
) -> dict:
    image_path = image_path or sorted((scan_dir / "color").glob("*.png"))[0]
    canonical = str(image_path)
    if canonical not in worker._embed_paths:
        raise RuntimeError(f"image is missing from the FAISS path map: {image_path}")
    raw = worker.query_images([canonical], top_k=1)
    if not raw or float(raw[0]["score"]) < 0.999:
        raise RuntimeError("image self-query did not return an equivalent frame at rank 1")
    rank_1_path = Path(raw[0]["frame_path"])
    mean_absolute_pixel_difference = 0.0
    visually_equivalent = rank_1_path.name == image_path.name
    if not visually_equivalent:
        source_rgb = np.asarray(Image.open(image_path).convert("RGB"))
        rank_1_rgb = np.asarray(Image.open(rank_1_path).convert("RGB"))
        if source_rgb.shape == rank_1_rgb.shape:
            mean_absolute_pixel_difference = float(
                np.abs(source_rgb.astype(np.int16) - rank_1_rgb.astype(np.int16)).mean()
            )
            # MuJoCo occasionally changes one or two pixels between otherwise identical
            # fixed-state renders.  Such a tied frame is a valid self-query result.
            visually_equivalent = mean_absolute_pixel_difference < 0.01
    if not visually_equivalent:
        raise RuntimeError(
            "image self-query rank 1 was neither the source nor a visually equivalent "
            f"frame: source={image_path.name} rank1={rank_1_path.name} "
            f"mean_abs_diff={mean_absolute_pixel_difference:.6f}"
        )
    memory_id = f"mem_{int(image_path.stem):06d}"
    if memory.get_pose(memory_id) is None:
        raise RuntimeError(f"self-query pose lookup failed: {memory_id}")
    return {
        "query_image": str(image_path),
        "rank_1_image": raw[0]["frame_path"],
        "rank_1_score": float(raw[0]["score"]),
        "rank_1_visually_equivalent": visually_equivalent,
        "rank_1_mean_absolute_pixel_difference": mean_absolute_pixel_difference,
        "memory_id": memory_id,
    }


def _parse_capture_time(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RuntimeError(f"capture timestamp has no timezone: {value}")
    return parsed


def _validate_live_session(
    scan_dir: Path,
    session_id: str,
    memory: EpisodicMemory,
) -> dict:
    session_path = scan_dir / "live_sessions" / session_id / "session.json"
    if not session_path.is_file():
        raise RuntimeError(f"live session manifest not found: {session_path}")
    with open(session_path, encoding="utf-8") as file:
        session = json.load(file)
    if session.get("status") != "complete" or session.get("session_id") != session_id:
        raise RuntimeError(f"invalid or incomplete live session: {session_path}")

    records = session.get("frames", [])
    if len(records) < 4 or len(records) != int(session.get("frame_count", -1)):
        raise RuntimeError("live session must contain at least four complete frames")
    indices = [int(record["frame_idx"]) for record in records]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise RuntimeError(f"live frame ids are not contiguous: {indices}")
    if (
        int(session.get("first_frame_idx", -1)) != indices[0]
        or int(session.get("last_frame_idx", -1)) != indices[-1]
    ):
        raise RuntimeError("live session first/last frame fields do not match its records")

    capture_times = []
    poses = []
    before_records = []
    after_records = []
    for record in records:
        frame_idx = int(record["frame_idx"])
        stem = f"{frame_idx:06d}"
        memory_id = f"mem_{stem}"
        if record.get("memory_id") != memory_id:
            raise RuntimeError(f"session memory id mismatch for frame {stem}")
        metadata_path = scan_dir / "frame_meta" / f"{stem}.json"
        if not metadata_path.is_file():
            raise RuntimeError(f"missing live frame metadata: {metadata_path}")
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata.get("memory_id") != memory_id:
            raise RuntimeError(f"metadata memory id mismatch for frame {stem}")
        if metadata.get("source_type") != "live_task":
            raise RuntimeError(f"frame {stem} is not marked live_task")
        if metadata.get("episode_id") != session_id:
            raise RuntimeError(f"frame {stem} has the wrong live episode id")

        captured_at = str(metadata.get("timestamp", ""))
        if captured_at != record.get("timestamp"):
            raise RuntimeError(f"session and frame timestamps differ for {memory_id}")
        capture_times.append(_parse_capture_time(captured_at))
        pose = np.asarray(metadata.get("robot_pose", []), dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise RuntimeError(f"invalid live pose for {memory_id}")
        poses.append(pose)

        entry = memory.get_entry(memory_id)
        if entry is None:
            raise RuntimeError(f"live memory entry missing: {memory_id}")
        if entry.sensor.timestamp != captured_at:
            raise RuntimeError(f"capture timestamp was not preserved for {memory_id}")
        if entry.source.source_type != "live_task" or entry.source.episode_id != session_id:
            raise RuntimeError(f"live provenance was not preserved for {memory_id}")
        if not np.allclose(entry.sensor.robot_pose, pose, atol=1e-7):
            raise RuntimeError(f"live pose was not preserved for {memory_id}")
        if not (scan_dir / "color" / f"{stem}.png").is_file():
            raise RuntimeError(f"live image missing for {memory_id}")

        if record.get("phase") == "before_change":
            before_records.append(record)
        elif record.get("phase") == "after_change":
            after_records.append(record)

    if not before_records or not after_records:
        raise RuntimeError("live session has no before/after split")
    if any(later < earlier for earlier, later in zip(capture_times, capture_times[1:])):
        raise RuntimeError("live capture timestamps are not monotonic")
    if any(not np.allclose(poses[0], pose, atol=1e-7) for pose in poses[1:]):
        raise RuntimeError("before/after live frames were not captured from the same pose")

    intervals = [
        (later - earlier).total_seconds()
        for earlier, later in zip(capture_times, capture_times[1:])
    ]
    requested_interval = float(session["requested_interval_seconds"])
    if intervals and min(intervals) < max(0.0, requested_interval - 0.25):
        raise RuntimeError(
            f"live capture interval was too short: requested={requested_interval}, "
            f"observed={intervals}"
        )

    before_timestamp = str(before_records[-1]["timestamp"])
    after_timestamp = str(after_records[0]["timestamp"])
    recent_from = _parse_hhmmss(after_timestamp)
    if recent_from is None or _parse_hhmmss(before_timestamp) is None:
        raise RuntimeError("ISO live timestamps are not parseable by temporal retrieval")
    if _in_time_window(before_timestamp, recent_from, None):
        raise RuntimeError("recent time window incorrectly retained the before-change frame")
    if not _in_time_window(after_timestamp, recent_from, None):
        raise RuntimeError("recent time window incorrectly removed the after-change frame")

    before_stem = f"{int(before_records[-1]['frame_idx']):06d}"
    after_stem = f"{int(after_records[0]['frame_idx']):06d}"
    before_rgb = np.asarray(
        Image.open(scan_dir / "color" / f"{before_stem}.png").convert("RGB"),
        dtype=np.int16,
    )
    after_rgb = np.asarray(
        Image.open(scan_dir / "color" / f"{after_stem}.png").convert("RGB"),
        dtype=np.int16,
    )
    difference = np.abs(before_rgb - after_rgb)
    recomputed_change = {
        "before_frame": before_stem,
        "after_frame": after_stem,
        "mean_absolute_rgb_difference": float(difference.mean()),
        "fraction_pixels_changed_over_20": float(
            np.mean(np.max(difference, axis=2) > 20)
        ),
    }
    recorded_change = session.get("visual_change", {})
    if (
        recorded_change.get("before_frame") != before_stem
        or recorded_change.get("after_frame") != after_stem
    ):
        raise RuntimeError("live visual-change ledger does not match the phase boundary")
    for key in ("mean_absolute_rgb_difference", "fraction_pixels_changed_over_20"):
        if not np.isclose(
            float(recorded_change.get(key, float("nan"))),
            float(recomputed_change[key]),
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(f"live visual-change value is stale or corrupt: {key}")
    visual_change = recomputed_change
    if (
        float(visual_change.get("mean_absolute_rgb_difference", 0.0)) < 1.0
        or float(visual_change.get("fraction_pixels_changed_over_20", 0.0)) < 0.01
    ):
        raise RuntimeError(f"before/after scene change was not visible: {visual_change}")

    return {
        "session_id": session_id,
        "frames": len(records),
        "first_memory_id": f"mem_{indices[0]:06d}",
        "last_memory_id": f"mem_{indices[-1]:06d}",
        "first_capture_time": capture_times[0].isoformat(timespec="milliseconds"),
        "last_capture_time": capture_times[-1].isoformat(timespec="milliseconds"),
        "observed_intervals_seconds": intervals,
        "same_pose": True,
        "recent_window_before_excluded": True,
        "recent_window_after_included": True,
        "visual_change": visual_change,
        "contact_sheet": str(
            scan_dir / "live_sessions" / session_id / "contact_sheet.jpg"
        ),
    }


def run(args) -> dict:
    _preflight()
    scan_dir = Path(args.scan_dir).resolve()
    color_dir = scan_dir / "color"
    if not color_dir.is_dir() or not any(color_dir.glob("*.png")):
        raise RuntimeError(f"scan has no color frames: {color_dir}")

    memory_dir = scan_dir / "memory"
    index_dir = scan_dir / f"retrieval_index_{args.model}"
    if args.rebuild:
        _safe_rebuild_dir(memory_dir, scan_dir)
        _safe_rebuild_dir(index_dir, scan_dir)

    memory = EpisodicMemory(str(memory_dir))
    imported = memory.build_from_scan_dir(str(scan_dir), embedding_model=args.model)
    frame_count = len(list(color_dir.glob("*.png")))
    if len(memory) != frame_count:
        raise RuntimeError(f"metadata count {len(memory)} != frame count {frame_count}")

    worker = EmbeddingWorker(str(index_dir), model_name=args.model, device=args.device)
    try:
        _wait_ready(worker, args.ready_timeout)
        queued = _enqueue_missing_frames(worker, scan_dir)
        indexed = int(worker._faiss_index.ntotal) if worker._faiss_index is not None else 0
        if indexed != frame_count:
            raise RuntimeError(f"FAISS count {indexed} != frame count {frame_count}")
        index_validation = _validate_index_alignment(worker, scan_dir)

        temporal_validation = None
        if args.expect_live_session:
            temporal_validation = _validate_live_session(
                scan_dir=scan_dir,
                session_id=args.expect_live_session,
                memory=memory,
            )
        self_query_path = None
        if temporal_validation:
            stem = temporal_validation["last_memory_id"].removeprefix("mem_")
            self_query_path = scan_dir / "color" / f"{stem}.png"
        self_check = _self_image_check(
            worker,
            memory,
            scan_dir,
            image_path=self_query_path,
        )
        query_results = {}
        result_dir = scan_dir / "query_results"
        for query in args.queries:
            candidates = _query(worker, memory, scan_dir, query, args.top_k)
            sheet = _write_result_sheet(query, candidates, result_dir)
            query_results[query] = {
                "contact_sheet": sheet,
                "candidates": [_candidate_dict(candidate) for candidate in candidates],
            }

        result = {
            "ok": True,
            "scan_dir": str(scan_dir),
            "model": args.model,
            "frames": frame_count,
            "metadata_imported_this_run": imported,
            "embeddings_added_this_run": queued,
            "faiss_vectors": indexed,
            "index_validation": index_validation,
            "image_self_query": self_check,
            "temporal_validation": temporal_validation,
            "text_queries": query_results,
        }
    finally:
        worker.stop()

    with open(scan_dir / "smoke_results.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate EmbodiedAgent memory with a RoboCasa camera scan",
    )
    parser.add_argument("scan_dir")
    parser.add_argument("--model", default="siglip_base")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--query", dest="queries", action="append",
                        help="repeatable text query; defaults to refrigerator/sink/stove")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ready-timeout", type=float, default=300.0)
    parser.add_argument("--rebuild", action="store_true",
                        help="replace only generated memory/ and retrieval_index_<model>/")
    parser.add_argument(
        "--expect-live-session",
        help="validate timestamp, provenance, pose, and before/after invariants for a session",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.queries = args.queries or ["refrigerator", "sink", "stove"]
    if args.top_k <= 0:
        raise SystemExit("top-k must be positive")
    try:
        result = run(args)
    finally:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
