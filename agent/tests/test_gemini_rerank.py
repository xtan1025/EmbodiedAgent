"""Focused tests for VLM candidate/image alignment and request numbering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from agent.gemini_client import GeminiClient


class TestGeminiMemoryRerank(unittest.TestCase):
    @staticmethod
    def _client() -> GeminiClient:
        client = GeminiClient.__new__(GeminiClient)
        client._call_count = 0
        client._call_with_retry = Mock(return_value={"ranked_ids": ["mem_000001"]})
        return client

    @staticmethod
    def _candidate(memory_id: str) -> dict:
        return {
            "memory_id": memory_id,
            "retrieval_score": 0.5,
            "frame_idx": int(memory_id.removeprefix("mem_")),
            "timestamp": "2026-07-17T15:00:00-06:00",
            "robot_pose": [0.0, 0.0, 0.0],
        }

    def test_rerank_refuses_candidate_image_count_mismatch(self):
        client = self._client()
        result = client.rerank_memory_candidates(
            query="sink",
            candidates=[self._candidate("mem_000001")],
            image_paths=[],
        )
        self.assertEqual(result, {})
        client._call_with_retry.assert_not_called()

    def test_rerank_refuses_missing_image_without_shifting_labels(self):
        client = self._client()
        result = client.rerank_memory_candidates(
            query="sink",
            candidates=[self._candidate("mem_000001")],
            image_paths=["/does/not/exist.png"],
        )
        self.assertEqual(result, {})
        client._call_with_retry.assert_not_called()

    def test_rerank_preserves_one_to_one_order_and_increments_tag(self):
        client = self._client()
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "000001.png"
            Image.new("RGB", (8, 8), "white").save(image_path)
            result = client.rerank_memory_candidates(
                query="sink",
                candidates=[self._candidate("mem_000001")],
                image_paths=[str(image_path)],
            )

        self.assertEqual(result["ranked_ids"], ["mem_000001"])
        self.assertEqual(client._call_count, 1)
        _, tag = client._call_with_retry.call_args.args[:2]
        self.assertEqual(tag, "rerank_0001")

    def test_genai_content_conversion_keeps_interleaving(self):
        class FakePart:
            @staticmethod
            def from_text(*, text):
                return ("text", text)

            @staticmethod
            def from_bytes(*, data, mime_type):
                return ("bytes", mime_type, len(data))

        class FakeContent:
            def __init__(self, *, role, parts):
                self.role = role
                self.parts = parts

        client = self._client()
        client._genai_types = SimpleNamespace(Part=FakePart, Content=FakeContent)
        converted = client._to_genai_contents(
            ["Candidate 1 image:", Image.new("RGB", (4, 4), "black")]
        )
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0].role, "user")
        self.assertEqual(converted[0].parts[0], ("text", "Candidate 1 image:"))
        self.assertEqual(converted[0].parts[1][0:2], ("bytes", "image/jpeg"))


if __name__ == "__main__":
    unittest.main()
