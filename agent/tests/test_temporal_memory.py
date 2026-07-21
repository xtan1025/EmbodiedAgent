"""Focused tests for capture-time preservation and ISO time filtering."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from agent.episodic_memory import EpisodicMemory
from agent.toolbox_base import _in_time_window, _parse_hhmmss


class TestTemporalMemory(unittest.TestCase):
    def test_iso_timestamp_uses_same_clock_window_as_hhmmss(self):
        timestamp = "2026-07-17T14:42:09.321-06:00"
        self.assertIsInstance(_parse_hhmmss(timestamp), datetime)
        self.assertFalse(
            _in_time_window(
                timestamp,
                _parse_hhmmss("2026-07-17T14:42:10-06:00"),
                None,
            )
        )
        self.assertTrue(
            _in_time_window(timestamp, _parse_hhmmss("14:42:00"), None)
        )
        self.assertFalse(
            _in_time_window(
                "2026-07-17T23:59:59-06:00",
                _parse_hhmmss("2026-07-18T00:00:00-06:00"),
                None,
            )
        )
        self.assertIsNone(_parse_hhmmss(123))
        self.assertTrue(_in_time_window(123, 0, None))
        self.assertIsNone(_parse_hhmmss("2026-07-17Tnot-a-time"))

    def test_scan_import_preserves_capture_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            scan_dir = Path(temporary) / "scan"
            memory_dir = scan_dir / "memory"
            for name in ("color", "robot_xy", "frame_meta"):
                (scan_dir / name).mkdir(parents=True, exist_ok=True)

            (scan_dir / "color" / "000007.png").write_bytes(b"test-frame")
            np.savetxt(
                scan_dir / "robot_xy" / "000007.txt",
                np.array([[1.25, -2.5, 0.75]]),
            )
            captured_at = "2026-07-17T14:42:09.321-06:00"
            metadata = {
                "memory_id": "mem_000007",
                "timestamp": captured_at,
                "source_type": "live_task",
                "episode_id": "live_test",
            }
            (scan_dir / "frame_meta" / "000007.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

            memory = EpisodicMemory(str(memory_dir))
            self.assertEqual(
                memory.build_from_scan_dir(str(scan_dir), embedding_model="siglip_base"),
                1,
            )
            entry = memory.get_entry("mem_000007")
            self.assertIsNotNone(entry)
            self.assertEqual(entry.sensor.timestamp, captured_at)
            self.assertEqual(entry.sensor.robot_pose, [1.25, -2.5, 0.75])
            self.assertEqual(entry.source.source_type, "live_task")
            self.assertEqual(entry.source.episode_id, "live_test")

            # A fresh process must reload the same durable metadata without adding a
            # duplicate entry or replacing capture time with import time.
            restarted = EpisodicMemory(str(memory_dir))
            self.assertEqual(
                restarted.build_from_scan_dir(str(scan_dir), embedding_model="siglip_base"),
                0,
            )
            self.assertEqual(
                restarted.get_entry("mem_000007").sensor.timestamp,
                captured_at,
            )

    def test_legacy_timestamp_sidecar_and_corrupt_metadata_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            scan_dir = Path(temporary) / "scan"
            for name in ("color", "robot_xy", "frame_meta", "timestamps"):
                (scan_dir / name).mkdir(parents=True, exist_ok=True)

            for frame_idx in (0, 1, 2, 3):
                stem = f"{frame_idx:06d}"
                (scan_dir / "color" / f"{stem}.png").write_bytes(b"frame")
                np.savetxt(
                    scan_dir / "robot_xy" / f"{stem}.txt",
                    np.array([[0.0, 0.0, 0.0]]),
                )
            legacy_time = "2026-07-17T15:00:00.000-06:00"
            (scan_dir / "timestamps" / "000000.txt").write_text(
                legacy_time,
                encoding="utf-8",
            )
            (scan_dir / "frame_meta" / "000001.json").write_text(
                json.dumps({
                    "memory_id": "mem_999999",
                    "timestamp": legacy_time,
                    "source_type": "live_task",
                }),
                encoding="utf-8",
            )
            (scan_dir / "frame_meta" / "000002.json").write_text(
                json.dumps({
                    "memory_id": "mem_000002",
                    "timestamp": "garbage",
                    "source_type": "live_task",
                }),
                encoding="utf-8",
            )
            (scan_dir / "frame_meta" / "000003.json").write_text(
                json.dumps({
                    "memory_id": "mem_000003",
                    "timestamp": "2026-07-17T15:00:00",
                    "source_type": "live_task",
                }),
                encoding="utf-8",
            )

            memory = EpisodicMemory(str(scan_dir / "memory"))
            self.assertEqual(memory.build_from_scan_dir(str(scan_dir)), 1)
            self.assertEqual(memory.get_entry("mem_000000").sensor.timestamp, legacy_time)
            self.assertIsNone(memory.get_entry("mem_000001"))
            self.assertIsNone(memory.get_entry("mem_000002"))
            self.assertIsNone(memory.get_entry("mem_000003"))


if __name__ == "__main__":
    unittest.main()
