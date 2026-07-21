"""Focused tests for memory recall pooling and safe VLM reranking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.schemas import MemoryCandidate
from agent.toolbox_base import (
    BaseToolbox,
    _candidate_image_paths,
    _is_exact_id_permutation,
    _memory_recall_pool_size,
    _validated_rerank_response,
)


class _DummyToolbox(BaseToolbox):
    def _step(self): return {}
    def _capture_rgb(self, obs): return None
    def _get_robot_pose(self): return [0.0, 0.0, 0.0]
    def _navigate_step(self, bearing): pass
    def _base_move_step(self, motion): pass
    def _plan_path(self, start_xy, goal_xy): return [start_xy, goal_xy]
    def _grasp(self, target): return False, target, 0.0
    def _release(self, target="", destination=None, target_region=None):
        return True, "released"
    def _forward_step(self): pass
    def _get_depth_and_intrinsics(self, obs): return None


def _candidates(image_dir: Path, count: int) -> list[MemoryCandidate]:
    image_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for frame_idx in range(count):
        image_path = image_dir / f"{frame_idx:06d}.png"
        image_path.write_bytes(b"frame")
        result.append(MemoryCandidate(
            memory_id=f"mem_{frame_idx:06d}",
            image_path=str(image_path),
            robot_pose=[float(frame_idx), 0.0, 0.0],
            retrieval_score=1.0 - frame_idx / 100.0,
            timestamp=f"10:00:{frame_idx:02d}",
            frame_idx=frame_idx,
        ))
    return result


def _analysis(candidates: list[MemoryCandidate]) -> list[dict]:
    return [
        {
            "memory_id": candidate.memory_id,
            "object_location": "visible",
            "confidence": 0.8,
            "reasoning": "test fixture",
        }
        for candidate in candidates
    ]


class TestMemoryRerankHelpers(unittest.TestCase):
    def test_recall_pool_rule(self):
        self.assertEqual(_memory_recall_pool_size(-1), -1)
        self.assertEqual(_memory_recall_pool_size(1), 12)
        self.assertEqual(_memory_recall_pool_size(5), 12)
        self.assertEqual(_memory_recall_pool_size(6), 12)
        self.assertEqual(_memory_recall_pool_size(7), 14)

    def test_candidate_images_must_all_exist_and_keep_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            candidates = _candidates(Path(temporary), 3)
            self.assertEqual(
                _candidate_image_paths(candidates),
                [candidate.image_path for candidate in candidates],
            )
            Path(candidates[1].image_path).unlink()
            self.assertIsNone(_candidate_image_paths(candidates))

    def test_ranked_ids_must_be_exact_unique_permutation(self):
        candidate_ids = ["mem_000000", "mem_000001", "mem_000002"]
        self.assertTrue(_is_exact_id_permutation(
            ["mem_000002", "mem_000000", "mem_000001"], candidate_ids))
        self.assertFalse(_is_exact_id_permutation(
            ["mem_000002", "mem_000002", "mem_000001"], candidate_ids))
        self.assertFalse(_is_exact_id_permutation(
            ["mem_000002", "mem_999999", "mem_000001"], candidate_ids))
        self.assertFalse(_is_exact_id_permutation(
            ["mem_000002", "mem_000001"], candidate_ids))
        self.assertFalse(_is_exact_id_permutation("not-a-list", candidate_ids))

    def test_complete_rerank_response_is_atomic(self):
        candidate_ids = ["mem_000000", "mem_000001"]
        valid = {
            "ranked_ids": list(reversed(candidate_ids)),
            "candidates_analysis": [
                {
                    "memory_id": memory_id,
                    "object_location": "visible",
                    "confidence": 0.8,
                    "reasoning": "test",
                }
                for memory_id in candidate_ids
            ],
        }
        ranked, analysis = _validated_rerank_response(valid, candidate_ids)
        self.assertEqual(ranked, list(reversed(candidate_ids)))
        self.assertEqual(set(analysis), set(candidate_ids))

        for malformed_analysis in (
            ["not-an-object", "not-an-object"],
            valid["candidates_analysis"][:1],
            [valid["candidates_analysis"][0], valid["candidates_analysis"][0]],
        ):
            response = dict(valid, candidates_analysis=malformed_analysis)
            with self.subTest(analysis=malformed_analysis):
                self.assertIsNone(
                    _validated_rerank_response(response, candidate_ids)
                )


class TestRetrieveMemoryRerank(unittest.TestCase):
    def _toolbox(self, root: Path, gemini) -> _DummyToolbox:
        capture_dir = root / "scene"
        capture_dir.mkdir()
        index_dir = capture_dir / "retrieval_index_siglip_base"
        index_dir.mkdir()
        (index_dir / "index.bin").write_bytes(b"index")
        return _DummyToolbox(
            gemini_client=gemini,
            log_dir=str(root / "logs"),
            capture_out_dir=str(capture_dir),
            retrieval_data_root=str(root),
            scene_id="scene",
        )

    def test_default_top_k_reranks_twelve_then_returns_five(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = _candidates(root / "images", 12)
            gemini = MagicMock()
            gemini.rerank_memory_candidates.return_value = {
                "ranked_ids": [c.memory_id for c in reversed(candidates)],
                "candidates_analysis": _analysis(candidates),
            }
            toolbox = self._toolbox(root, gemini)

            with patch(
                "memory.retrieval.retrieve_memory_candidates",
                return_value=candidates,
            ) as retrieve:
                result = toolbox.retrieve_memory("refrigerator")

            self.assertEqual(retrieve.call_args.kwargs["top_k"], 12)
            self.assertEqual(
                len(gemini.rerank_memory_candidates.call_args.kwargs["candidates"]),
                12,
            )
            self.assertEqual(
                [entry["memory_id"] for entry in result.data["candidates"]],
                [c.memory_id for c in reversed(candidates)][0:5],
            )

    def test_time_filter_fetches_all_then_caps_recall_pool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = _candidates(root / "images", 20)
            gemini = MagicMock()
            expected_pool = candidates[5:17]
            gemini.rerank_memory_candidates.return_value = {
                "ranked_ids": [c.memory_id for c in expected_pool],
                "candidates_analysis": _analysis(expected_pool),
            }
            toolbox = self._toolbox(root, gemini)

            with patch(
                "memory.retrieval.retrieve_memory_candidates",
                return_value=candidates,
            ) as retrieve:
                result = toolbox.retrieve_memory(
                    "refrigerator", time_from="10:00:05")

            self.assertEqual(retrieve.call_args.kwargs["top_k"], -1)
            sent = gemini.rerank_memory_candidates.call_args.kwargs["candidates"]
            self.assertEqual([entry["memory_id"] for entry in sent],
                             [c.memory_id for c in expected_pool])
            self.assertEqual(len(result.data["candidates"]), 5)

    def test_missing_image_skips_vlm_and_keeps_embedding_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = _candidates(root / "images", 12)
            Path(candidates[3].image_path).unlink()
            gemini = MagicMock()
            toolbox = self._toolbox(root, gemini)

            with patch("memory.retrieval.retrieve_memory_candidates",
                       return_value=candidates):
                result = toolbox.retrieve_memory("refrigerator")

            gemini.rerank_memory_candidates.assert_not_called()
            self.assertEqual(
                [entry["memory_id"] for entry in result.data["candidates"]],
                [c.memory_id for c in candidates[:5]],
            )

    def test_invalid_ranking_keeps_embedding_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = _candidates(root / "images", 12)
            gemini = MagicMock()
            invalid = [c.memory_id for c in candidates]
            invalid[1] = invalid[0]
            gemini.rerank_memory_candidates.return_value = {
                "ranked_ids": invalid,
                "candidates_analysis": [
                    {
                        "memory_id": candidates[0].memory_id,
                        "confidence": 0.99,
                        "reasoning": "must not survive an invalid ranking",
                    }
                ],
            }
            toolbox = self._toolbox(root, gemini)

            with patch("memory.retrieval.retrieve_memory_candidates",
                       return_value=candidates):
                result = toolbox.retrieve_memory("refrigerator")

            self.assertEqual(
                [entry["memory_id"] for entry in result.data["candidates"]],
                [c.memory_id for c in candidates[:5]],
            )
            for entry in result.data["candidates"]:
                self.assertNotIn("rerank_confidence", entry)
                self.assertNotIn("rerank_reasoning", entry)

    def test_invalid_analysis_also_keeps_embedding_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = _candidates(root / "images", 12)
            gemini = MagicMock()
            gemini.rerank_memory_candidates.return_value = {
                "ranked_ids": [c.memory_id for c in reversed(candidates)],
                "candidates_analysis": ["malformed"] * len(candidates),
            }
            toolbox = self._toolbox(root, gemini)

            with patch("memory.retrieval.retrieve_memory_candidates",
                       return_value=candidates):
                result = toolbox.retrieve_memory("refrigerator")

            self.assertEqual(
                [entry["memory_id"] for entry in result.data["candidates"]],
                [c.memory_id for c in candidates[:5]],
            )


if __name__ == "__main__":
    unittest.main()
