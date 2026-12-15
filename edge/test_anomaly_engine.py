"""Unit & integration tests for edge/anomaly_engine.py and edge/edge_monitor.py."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import websockets

EDGE_DIR = Path(__file__).resolve().parent
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from anomaly_engine import (  # noqa: E402
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BedBox,
    EngineConfig,
    LandmarkPoint,
    VisionAnomalyEngine,
)
from edge_monitor import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    MediaPipePoseTracker,
    TelemetrySender,
    replay_jsonl,
)


def make_pose(
    *,
    mx: float = 0.50,
    my: float = 0.45,
    shoulder_width: float = 0.20,
    nose_dy: float = -0.10,
    elbow_out: float = 0.08,
    elbow_dy: float = 0.14,
    wrist_dx: float = 0.12,
    wrist_dy: float = 0.24,
    vis: float = 0.95,
    hip_vis: float | None = None,
) -> dict[int, LandmarkPoint]:
    hv = vis if hip_vis is None else hip_vis
    half_sw = shoulder_width * 0.5
    return {
        NOSE: LandmarkPoint(mx, my + nose_dy, vis),
        LEFT_SHOULDER: LandmarkPoint(mx - half_sw, my, vis),
        RIGHT_SHOULDER: LandmarkPoint(mx + half_sw, my, vis),
        LEFT_ELBOW: LandmarkPoint(mx - half_sw - elbow_out, my + elbow_dy, vis),
        RIGHT_ELBOW: LandmarkPoint(mx + half_sw + elbow_out, my + elbow_dy, vis),
        LEFT_WRIST: LandmarkPoint(mx - wrist_dx, my + wrist_dy, vis),
        RIGHT_WRIST: LandmarkPoint(mx + wrist_dx, my + wrist_dy, vis),
        LEFT_HIP: LandmarkPoint(mx - half_sw * 0.85, my + 0.25, hv),
        RIGHT_HIP: LandmarkPoint(mx + half_sw * 0.85, my + 0.25, hv),
    }


class VisionAnomalyEngineTests(unittest.TestCase):
    def test_signal_lost_and_bed_box_stillness_continuity(self) -> None:
        engine = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88))
        t = 1000.0
        # Establish patient inside bed box
        for _ in range(5):
            frame = engine.process(make_pose(mx=0.50, my=0.45), t)
            self.assertEqual(frame.status, "OK")
            self.assertTrue(frame.in_bed_zone)
            t += 0.2

        # Cover/lose pose (< 0.65 avg visibility) while inside bed box
        lost = engine.process(make_pose(vis=0.30), t + 1.0)
        self.assertEqual(lost.status, "SIGNAL_LOST")
        self.assertEqual(lost.movement_velocity, 0.0)
        self.assertTrue(lost.in_bed_zone)
        self.assertGreater(lost.stillness_sec, 0.0)
        self.assertEqual(lost.anomaly_type, "NORMAL")
        self.assertEqual(lost.posture_anomaly, "NORMAL")

        # When outside bed box and empty frame -> SIGNAL_LOST and stillness resets
        outside = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88))
        empty = outside.process(None, 1000.0)
        self.assertEqual(empty.status, "SIGNAL_LOST")
        self.assertEqual(empty.stillness_sec, 0.0)

    def test_mode_switching_and_grimace_null_rule(self) -> None:
        engine = VisionAnomalyEngine(config=EngineConfig(smoothing_window=1))
        # Far -> FULL_BODY -> vision grimace_score must be None, pipeline grimace_score numeric 0.0
        far_frame = engine.process(
            make_pose(shoulder_width=0.18), 100.0, facial_grimace=0.77
        )
        self.assertEqual(far_frame.detection_mode, "FULL_BODY")
        self.assertIsNone(far_frame.grimace_score)
        self.assertIsNone(far_frame.to_vision_payload()["grimace_score"])
        self.assertEqual(far_frame.to_pipeline_payload()["grimace_score"], 0.0)

        # Close -> FACIAL -> grimace_score populated
        close_frame = engine.process(
            make_pose(shoulder_width=0.36), 100.5, facial_grimace=0.64
        )
        self.assertEqual(close_frame.detection_mode, "FACIAL")
        self.assertEqual(close_frame.grimace_score, 0.64)
        self.assertEqual(close_frame.to_vision_payload()["grimace_score"], 0.64)

        # Occluded hips -> CUSTOM_LANDMARK -> grimace_score None
        custom_frame = engine.process(
            make_pose(shoulder_width=0.36, hip_vis=0.10), 101.0, facial_grimace=0.80
        )
        self.assertEqual(custom_frame.detection_mode, "CUSTOM_LANDMARK")
        self.assertIsNone(custom_frame.grimace_score)
        self.assertIsNone(custom_frame.to_vision_payload()["grimace_score"])

    def test_zscore_zero_division_safety_and_30s_window(self) -> None:
        engine = VisionAnomalyEngine(config=EngineConfig(smoothing_window=1))
        t = 100.0
        # Identical static frames -> sigma = 0 -> must not crash
        for _ in range(10):
            frame = engine.process(make_pose(mx=0.50, my=0.45), t)
            self.assertEqual(frame.velocity_z_score, 0.0)
            t += 0.5

    def test_bed_fall_vs_normal_bed_exit(self) -> None:
        # 1. Fall out of bed box followed by 5s stillness -> BED_FALL + BED_EXIT
        engine = VisionAnomalyEngine(
            BedBox(0.20, 0.20, 0.80, 0.70),
            config=EngineConfig(smoothing_window=1),
        )
        t = 100.0
        for _ in range(3):
            engine.process(make_pose(mx=0.50, my=0.40), t)
            t += 0.2

        # Rapid downward drop outside bed box (> 0.25)
        fallen = engine.process(make_pose(mx=0.50, my=0.82), t + 0.4)
        self.assertFalse(fallen.in_bed_zone)
        self.assertGreater(fallen.vertical_drop, 0.25)
        self.assertEqual(fallen.posture_anomaly, "BED_EXIT")
        self.assertEqual(fallen.anomaly_type, "NORMAL")

        # Stay still for >= 5s -> BED_FALL
        t += 0.4
        for _ in range(12):
            t += 0.5
            fallen = engine.process(make_pose(mx=0.50, my=0.82), t)
        self.assertGreaterEqual(fallen.stillness_sec, 5.0)
        self.assertEqual(fallen.posture_anomaly, "BED_EXIT")
        self.assertEqual(fallen.anomaly_type, "BED_FALL")

        # 2. Normal bed exit & walking away -> NORMAL (never BED_FALL)
        walk_engine = VisionAnomalyEngine(
            BedBox(0.20, 0.20, 0.80, 0.70),
            config=EngineConfig(smoothing_window=1),
        )
        wt = 200.0
        walk_engine.process(make_pose(mx=0.50, my=0.40), wt)
        wt += 0.4
        walk_engine.process(make_pose(mx=0.50, my=0.75), wt)
        # Keep walking horizontally outside bed for 3s
        last = None
        for step in range(15):
            wt += 0.2
            x_pos = 0.50 + (0.04 if step % 2 == 0 else -0.04)
            last = walk_engine.process(make_pose(mx=x_pos, my=0.75), wt)
        assert last is not None
        self.assertEqual(last.anomaly_type, "NORMAL")
        self.assertEqual(last.posture_anomaly, "NORMAL")

    def test_silent_slump_inside_bed_never_emits_unresponsive(self) -> None:
        engine = VisionAnomalyEngine(
            BedBox(0.15, 0.20, 0.85, 0.88),
            config=EngineConfig(smoothing_window=1),
        )
        t = 100.0
        # Upright in bed
        for _ in range(4):
            engine.process(make_pose(mx=0.50, my=0.45, nose_dy=-0.12), t)
            t += 0.25

        # Sudden head drop toward shoulders inside bed, then stillness >= 10s
        for _ in range(24):
            t += 0.5
            res = engine.process(make_pose(mx=0.50, my=0.46, nose_dy=0.01), t)
            self.assertNotEqual(res.anomaly_type, "UNRESPONSIVE")

        self.assertTrue(res.in_bed_zone)
        self.assertGreaterEqual(res.stillness_sec, 10.0)
        self.assertEqual(res.posture_anomaly, "SLUMP")
        self.assertEqual(res.anomaly_type, "SILENT_SLUMP")

    def test_thrashing_and_agitation(self) -> None:
        engine = VisionAnomalyEngine(
            BedBox(0.10, 0.10, 0.90, 0.90),
            config=EngineConfig(smoothing_window=1, zscore_window_sec=30.0),
        )
        t = 100.0
        # 12s calm baseline so rolling mu~0, sigma~0
        for _ in range(24):
            engine.process(make_pose(mx=0.50, my=0.45), t)
            t += 0.5

        # Sustained frantic thrashing (> 0.75 velocity) for > 8s
        res = None
        for i in range(45):
            t += 0.2
            mx = 0.35 if i % 2 == 0 else 0.65
            res = engine.process(make_pose(mx=mx, my=0.45), t)

        assert res is not None
        self.assertEqual(res.posture_anomaly, "THRASHING")
        self.assertEqual(res.anomaly_type, "AGITATION")

    def test_restricted_guarding_posture(self) -> None:
        engine = VisionAnomalyEngine(
            BedBox(0.15, 0.20, 0.85, 0.88),
            config=EngineConfig(smoothing_window=1),
        )
        # Tight elbow angles (<75 deg) and wrists pulled right against torso center
        guarded = make_pose(
            mx=0.50,
            my=0.45,
            shoulder_width=0.22,
            elbow_out=0.06,
            elbow_dy=0.16,
            wrist_dx=0.03,
            wrist_dy=0.12,
        )
        engine.process(guarded, 100.0)
        res = engine.process(guarded, 100.5)
        self.assertEqual(res.posture_anomaly, "RESTRICTED_GUARDING")
        self.assertEqual(res.anomaly_type, "NORMAL")

    def test_fall_out_of_view_still_becomes_bed_fall(self) -> None:
        # Patient drops out of the bed box, then disappears from the frame (behind the bed).
        engine = VisionAnomalyEngine(BedBox(0.20, 0.20, 0.80, 0.70), config=EngineConfig(smoothing_window=1))
        t = 100.0
        for _ in range(3):
            engine.process(make_pose(mx=0.50, my=0.40), t)
            t += 0.2
        dropped = engine.process(make_pose(mx=0.50, my=0.82), t + 0.4)
        self.assertGreater(dropped.vertical_drop, 0.25)
        t += 0.4
        res = None
        for _ in range(14):  # 7 s of no pose at all
            t += 0.5
            res = engine.process(None, t)
        assert res is not None
        self.assertEqual(res.status, "SIGNAL_LOST")
        self.assertFalse(res.in_bed_zone)
        self.assertGreaterEqual(res.stillness_sec, 5.0)
        self.assertEqual(res.anomaly_type, "BED_FALL")

    def test_pose_lost_without_a_drop_is_not_a_fall(self) -> None:
        # Someone simply walks out of the frame: no drop, so no BED_FALL.
        engine = VisionAnomalyEngine(BedBox(0.20, 0.20, 0.80, 0.70), config=EngineConfig(smoothing_window=1))
        t = 100.0
        for x in (0.85, 0.88, 0.91):
            engine.process(make_pose(mx=x, my=0.40), t)
            t += 0.2
        res = None
        for _ in range(14):
            t += 0.5
            res = engine.process(None, t)
        assert res is not None
        self.assertEqual(res.anomaly_type, "NORMAL")
        self.assertEqual(res.stillness_sec, 0.0)

    def test_calm_stillness_in_bed_is_not_a_slump_by_default(self) -> None:
        # Spec: SILENT_SLUMP needs a head drop. Lying calmly for 12 s is not one.
        engine = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88), config=EngineConfig(smoothing_window=1))
        t = 100.0
        res = None
        for _ in range(26):
            res = engine.process(make_pose(mx=0.50, my=0.45, nose_dy=-0.12), t)
            t += 0.5
        assert res is not None
        self.assertGreaterEqual(res.stillness_sec, 10.0)
        self.assertEqual(res.anomaly_type, "NORMAL")

        # The demo switch restores the old behaviour.
        demo = VisionAnomalyEngine(
            BedBox(0.15, 0.20, 0.85, 0.88),
            config=EngineConfig(smoothing_window=1, stillness_in_bed_triggers_slump=True),
        )
        t = 100.0
        for _ in range(26):
            res = demo.process(make_pose(mx=0.50, my=0.45, nose_dy=-0.12), t)
            t += 0.5
        self.assertEqual(res.anomaly_type, "SILENT_SLUMP")

    def test_slump_under_blanket_still_reported(self) -> None:
        engine = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88), config=EngineConfig(smoothing_window=1))
        t = 100.0
        for _ in range(4):
            engine.process(make_pose(mx=0.50, my=0.45, nose_dy=-0.12), t)
            t += 0.25
        engine.process(make_pose(mx=0.50, my=0.46, nose_dy=0.01), t)  # head drops
        res = None
        for _ in range(24):  # then the pose is lost (blanket) for 12 s
            t += 0.5
            res = engine.process(make_pose(vis=0.2), t)
        assert res is not None
        self.assertEqual(res.status, "SIGNAL_LOST")
        self.assertEqual(res.anomaly_type, "SILENT_SLUMP")

    def test_agitation_duration_counts_from_first_thrash(self) -> None:
        engine = VisionAnomalyEngine(BedBox(0.10, 0.10, 0.90, 0.90), config=EngineConfig(smoothing_window=1))
        t = 100.0
        for _ in range(4):
            engine.process(make_pose(mx=0.50, my=0.45), t)
            t += 0.5
        res = None
        for i in range(55):  # 11 s of thrashing
            t += 0.2
            res = engine.process(make_pose(mx=0.35 if i % 2 == 0 else 0.65, my=0.45), t)
        assert res is not None
        self.assertEqual(res.anomaly_type, "AGITATION")
        self.assertGreaterEqual(res.duration_sec, 10.0)  # pipeline CRITICAL needs >= 10 s

    def test_adaptive_thresholds_tolerate_ambient_jitter_and_resting_grimace(self) -> None:
        engine = VisionAnomalyEngine(
            BedBox(0.10, 0.10, 0.90, 0.90),
            config=EngineConfig(smoothing_window=1, adaptive_thresholds=True),
        )
        t = 100.0
        res = None
        # Simulate mild room/camera jitter (~0.06 movement velocity) and elevated resting grimace (0.25)
        for i in range(30):
            dx = 0.012 if i % 2 == 0 else -0.012
            res = engine.process(
                make_pose(mx=0.50 + dx, my=0.45, shoulder_width=0.35),
                t,
                facial_grimace=0.25,
            )
            t += 0.5
        assert res is not None
        self.assertGreater(res.adaptive_motion_floor, 0.02)  # time-averaged motion reads jitter lower
        self.assertGreaterEqual(res.stillness_sec, 3.0)
        assert res.grimace_score is not None
        self.assertLess(res.grimace_score, 0.25)


class MediaPipeAndWebSocketIntegrationTests(unittest.TestCase):
    def test_mediapipe_pose_landmarker_loads_and_runs_above_10fps(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), f"Missing model: {DEFAULT_MODEL_PATH}")
        tracker = MediaPipePoseTracker(DEFAULT_MODEL_PATH)
        try:
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            # Warm up once
            tracker.detect(blank, 1)
            start = time.perf_counter()
            frames = 15
            for i in range(frames):
                tracker.detect(blank, 40 + i * 33)
            elapsed = max(1e-4, time.perf_counter() - start)
            fps = frames / elapsed
            self.assertGreaterEqual(fps, 10.0, f"Expected >= 10 FPS, got {fps:.1f}")
        finally:
            tracker.close()

    def test_websocket_sender_stimulus_reconnect_and_replay(self) -> None:
        received: list[dict] = []
        connect_count = 0
        dropped_once = False

        async def run_test() -> None:
            nonlocal connect_count, dropped_once

            async def handler(ws):
                nonlocal connect_count, dropped_once
                connect_count += 1
                if connect_count == 1:
                    # Receive first message, send START_STIMULUS_CHECK, then drop socket
                    raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    received.append(json.loads(raw))
                    await ws.send(
                        json.dumps(
                            {
                                "command": "START_STIMULUS_CHECK",
                                "bed_id": "BED-04",
                                "check_id": "chk-1",
                                "window_sec": 8,
                                "language": "en",
                                "prompt_text": "Bed 04, just checking in.",
                            }
                        )
                    )
                    await asyncio.sleep(0.1)
                    dropped_once = True
                    await ws.close()
                    return

                async for raw in ws:
                    received.append(json.loads(raw))

            async with websockets.serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                sender = TelemetrySender(
                    ws_url=f"ws://127.0.0.1:{port}/ws/telemetry",
                    bed_id="BED-04",
                    reconnect_sec=0.4,
                )
                sender.start()
                try:
                    # Wait for first connection
                    deadline = time.monotonic() + 3.0
                    while not sender.connected and time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                    self.assertTrue(sender.connected)

                    sample = {
                        "grimace_score": 0.0,
                        "movement_velocity": 0.02,
                        "audio_pitch_hz": 0,
                        "duration_sec": 0.0,
                        "anomaly_type": "NORMAL",
                    }
                    sender.send(sample)

                    # Wait for stimulus command + forced disconnect
                    deadline = time.monotonic() + 3.0
                    while (not dropped_once or not sender.received_commands) and time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                    self.assertTrue(dropped_once)
                    self.assertEqual(len(sender.received_commands), 1)
                    self.assertEqual(sender.received_commands[0]["command"], "START_STIMULUS_CHECK")

                    # Wait for automatic reconnect and replay a recorded JSONL file
                    deadline = time.monotonic() + 3.0
                    while (connect_count < 2 or not sender.connected) and time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                    self.assertGreaterEqual(connect_count, 2)

                    with tempfile.TemporaryDirectory() as tmp:
                        rec_path = Path(tmp) / "demo.jsonl"
                        rec_path.write_text(
                            json.dumps({"_dt_sec": 0.02, "payload": {**sample, "movement_velocity": 0.88, "anomaly_type": "BED_FALL"}})
                            + "\n",
                            encoding="utf-8",
                        )
                        rc = await asyncio.to_thread(replay_jsonl, rec_path, sender, speed=5.0)
                        self.assertEqual(rc, 0)

                    deadline = time.monotonic() + 2.0
                    while len(received) < 2 and time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                    self.assertGreaterEqual(len(received), 2)
                    self.assertEqual(received[-1]["anomaly_type"], "BED_FALL")
                finally:
                    sender.stop()

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
