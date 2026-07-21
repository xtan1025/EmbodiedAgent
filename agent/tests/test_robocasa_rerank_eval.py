"""Unit tests for the standalone RoboCasa reranking evaluator."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "robocasa_memory_rerank_eval.py"
SPEC = importlib.util.spec_from_file_location("robocasa_memory_rerank_eval", SCRIPT)
rerank_eval = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(rerank_eval)


def valid_response(ids):
    return {
        "ranked_ids": list(ids),
        "candidates_analysis": [
            {
                "memory_id": memory_id,
                "object_location": "visible" if index == 0 else "absent",
                "confidence": 0.9 if index == 0 else 0.1,
                "reasoning": "test fixture",
            }
            for index, memory_id in enumerate(ids)
        ],
        "reason": "test",
    }


class TestRankingMetrics(unittest.TestCase):
    def test_perfect_and_bad_rankings(self):
        relevance = {"a": 2, "b": 0, "c": 1}
        perfect = rerank_eval.ranking_metrics(["a", "c", "b"], relevance)
        self.assertEqual(perfect["precision_at_1"], 1.0)
        self.assertEqual(perfect["average_precision"], 1.0)
        self.assertAlmostEqual(perfect["ndcg"], 1.0)

        bad = rerank_eval.ranking_metrics(["b", "c", "a"], relevance)
        self.assertEqual(bad["precision_at_1"], 0.0)
        self.assertAlmostEqual(bad["average_precision"], (0.5 + 2 / 3) / 2)
        self.assertLess(bad["ndcg"], 1.0)

    def test_all_negative_case_has_no_positive_ranking_metrics(self):
        metrics = rerank_eval.ranking_metrics(["a", "b"], {"a": 0, "b": 0})
        self.assertIsNone(metrics["precision_at_1"])
        self.assertIsNone(metrics["average_precision"])
        self.assertIsNone(metrics["ndcg"])


class TestStrictRerankValidation(unittest.TestCase):
    def test_accepts_exact_permutation_and_analysis(self):
        ids = ["mem_000001", "mem_000002", "mem_000003"]
        ranked, analysis = rerank_eval.validate_rerank_response(
            valid_response(ids), ids
        )
        self.assertEqual(ranked, ids)
        self.assertEqual(set(analysis), set(ids))

    def test_rejects_invalid_permutations(self):
        ids = ["mem_000001", "mem_000002", "mem_000003"]
        for ranked_ids in (
            ids[:-1],
            [ids[0], ids[0], ids[2]],
            [ids[0], ids[1], "mem_999999"],
        ):
            response = valid_response(ids)
            response["ranked_ids"] = ranked_ids
            with self.subTest(ranked_ids=ranked_ids):
                with self.assertRaisesRegex(ValueError, "exact permutation"):
                    rerank_eval.validate_rerank_response(response, ids)

    def test_rejects_missing_analysis_and_bad_confidence(self):
        ids = ["mem_000001", "mem_000002", "mem_000003"]
        missing = valid_response(ids)
        missing["candidates_analysis"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one entry"):
            rerank_eval.validate_rerank_response(missing, ids)

        for value in (-0.1, 1.1, math.nan, True, "0.5"):
            response = valid_response(ids)
            response["candidates_analysis"][0]["confidence"] = value
            with self.subTest(confidence=value):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    rerank_eval.validate_rerank_response(response, ids)


if __name__ == "__main__":
    unittest.main()
