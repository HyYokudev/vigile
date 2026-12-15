"""Tests for the v2 engine upgrades: body-relative motion, floor-lying falls,
bed-exit early warning, contactless breathing, event confidence."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

EDGE_DIR = Path(__file__).resolve().parent
if str(EDGE_DIR) not in sys.path:
    sys.path.insert(0, str(EDGE_DIR))

from anomaly_engine import (  # noqa: E402
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    BedBox,
    EngineConfig,
    LandmarkPoint,
    VisionAnomalyEngine,
)
from respiration import RespirationEstimator  # noqa: E402
from test_anomaly_engine import make_pose  # noqa: E402

BOX = BedBox(0.20, 0.20, 0.80, 0.70)


def cfg(**kw) -> EngineConfig:
    return EngineConfig(smoothing_window=1, **kw)


def scaled_pose(scale: float, mx: float, my: float, **kw) -> dict[int, LandmarkPoint]:
    """A person `scale` times the default size (smaller = further from the camera)."""
    pose = make_pose(mx=mx, my=my, **kw)
    return {
        i: LandmarkPoint(mx + (p.x - mx) * scale, my + (p.y - my) * scale, p.visibility)
        for i, p in pose.items()
    }


def lying_pose(mx: float, my: float, vis: float = 0.95) -> dict[int, LandmarkPoint]:
    """Torso horizontal: hips level with the shoulders, off to the side."""
    pose = make_pose(mx=mx, my=my, vis=vis)
    pose[LEFT_HIP] = LandmarkPoint(mx + 0.25, my - 0.02, vis)
    pose[RIGHT_HIP] = LandmarkPoint(mx + 0.25, my + 0.02, vis)
    return pose


class BodyRelativeMotionTests(unittest.TestCase):
    def test_same_body_motion_gives_same_velocity_near_and_far(self) -> None:
        def speed(scale: float) -> float:
            e = VisionAnomalyEngine(BOX, cfg())
            # steady movement: 0.2 shoulder-widths every 0.1 s for 1.5 s
            res = None
            for i in range(16):
                res = e.process(scaled_pose(scale, 0.40 + i * 0.2 * 0.20 * scale, 0.45), 100.0 + i * 0.1)
            assert res is not None
            return res.movement_velocity

        near, far = speed(1.0), speed(0.4)
        self.assertGreater(near, 0.05)
        self.assertAlmostEqual(near, far, delta=0.01)

    def test_far_ceiling_camera_fall_is_caught(self) -> None:
        # Patient 0.4x the default size: a real fall only moves 0.13 of the frame,
        # below the spec's fixed 0.25, but well over 0.25 in body terms.
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        for _ in range(3):
            e.process(scaled_pose(0.4, 0.50, 0.55), t)
            t += 0.2
        e.process(scaled_pose(0.4, 0.50, 0.68), t + 0.3)
        t += 0.3
        res = None
        for _ in range(13):
            t += 0.5
            res = e.process(scaled_pose(0.4, 0.50, 0.75), t)
        assert res is not None
        self.assertFalse(res.in_bed_zone)
        self.assertEqual(res.anomaly_type, "BED_FALL")


class FloorFallTests(unittest.TestCase):
    def test_lying_flat_outside_bed_is_a_fall_even_without_a_seen_drop(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        for _ in range(3):
            e.process(make_pose(mx=0.50, my=0.40), t)
            t += 0.2
        # Next frames: already on the floor beside the bed (no drop in M's height).
        res = None
        for _ in range(14):
            t += 0.5
            res = e.process(lying_pose(0.88, 0.40), t)
        assert res is not None
        self.assertEqual(res.posture_anomaly, "LYING_ON_FLOOR")
        self.assertEqual(res.anomaly_type, "BED_FALL")
        self.assertGreaterEqual(res.event_confidence or 0, 0.7)
        self.assertGreater(res.torso_angle_deg or 0, 60)

    def test_upright_person_standing_outside_is_not_a_fall(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        e.process(make_pose(mx=0.50, my=0.40), t)
        res = None
        for _ in range(14):
            t += 0.5
            res = e.process(make_pose(mx=0.88, my=0.40), t)  # standing still by the bed
        assert res is not None
        self.assertEqual(res.anomaly_type, "NORMAL")


class BedExitWarningTests(unittest.TestCase):
    def test_upright_at_bed_edge_warns_before_any_fall(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        res = None
        for i in range(8):  # sitting up at the left edge, shifting slightly
            res = e.process(make_pose(mx=0.24 + (0.01 if i % 2 else 0.0), my=0.45), t)
            t += 0.25
        assert res is not None
        self.assertTrue(res.in_bed_zone)
        self.assertEqual(res.posture_anomaly, "EDGE_OF_BED")
        self.assertEqual(res.anomaly_type, "BED_EXIT_ATTEMPT")
        payload = res.to_pipeline_payload()
        self.assertEqual(payload["anomaly_type"], "BED_EXIT_ATTEMPT")
        self.assertIn("event_confidence", payload)

    def test_sitting_up_in_the_middle_of_the_bed_is_fine(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        res = None
        for _ in range(8):
            res = e.process(make_pose(mx=0.50, my=0.45), t)
            t += 0.25
        assert res is not None
        self.assertEqual(res.anomaly_type, "NORMAL")

    def test_knee_past_the_edge_counts_and_raises_confidence(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg())
        t = 100.0
        res = None
        for _ in range(10):
            pose = make_pose(mx=0.50, my=0.45)
            pose[LEFT_KNEE] = LandmarkPoint(0.15, 0.62, 0.9)  # past the left edge
            pose[RIGHT_KNEE] = LandmarkPoint(0.30, 0.62, 0.9)
            res = e.process(pose, t)
            t += 0.25
        assert res is not None
        self.assertEqual(res.anomaly_type, "BED_EXIT_ATTEMPT")
        self.assertGreaterEqual(res.event_confidence or 0, 0.8)

    def test_warning_can_be_turned_off(self) -> None:
        e = VisionAnomalyEngine(BOX, cfg(exit_warning=False))
        t = 100.0
        res = None
        for _ in range(8):
            res = e.process(make_pose(mx=0.24, my=0.45), t)
            t += 0.25
        assert res is not None
        self.assertEqual(res.anomaly_type, "NORMAL")


class BreathingTests(unittest.TestCase):
    def test_estimator_finds_15_bpm(self) -> None:
        r = RespirationEstimator()
        rng = random.Random(1)
        for i in range(15 * 20):  # 20 s at 15 fps
            t = i / 15
            r.add(t, 0.004 * math.sin(2 * math.pi * (15 / 60) * t) + rng.gauss(0, 0.0008))
        est = r.estimate()
        self.assertIsNotNone(est.respiration_bpm)
        self.assertAlmostEqual(est.respiration_bpm, 15.0, delta=1.5)
        self.assertGreaterEqual(est.confidence, 0.5)
        self.assertTrue(est.breathing_detected)

    def test_estimator_says_no_breathing_only_on_long_clean_window(self) -> None:
        r = RespirationEstimator()
        rng = random.Random(2)
        for i in range(15 * 8):
            r.add(i / 15, rng.gauss(0, 0.0005))
        self.assertIsNone(r.estimate().breathing_detected)  # too short to say
        for i in range(15 * 8, 15 * 20):
            r.add(i / 15, rng.gauss(0, 0.0005))
        est = r.estimate()
        self.assertIsNone(est.respiration_bpm)
        self.assertFalse(est.breathing_detected)

    def test_engine_reports_breathing_for_a_still_patient(self) -> None:
        e = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88), cfg())
        t = 100.0
        res = None
        for i in range(15 * 14):  # 14 s still, chest moving at 12 bpm
            sample = 0.003 * math.sin(2 * math.pi * (12 / 60) * (i / 15))
            res = e.process(make_pose(mx=0.50, my=0.45), t, breathing_sample=sample)
            t += 1 / 15
        assert res is not None
        self.assertIsNotNone(res.respiration_bpm)
        self.assertAlmostEqual(res.respiration_bpm or 0, 12.0, delta=1.5)
        payload = res.to_pipeline_payload()
        self.assertIn("respiration_bpm", payload)
        self.assertNotIn("event_confidence", payload)  # NORMAL -> no confidence sent

    def test_movement_resets_breathing_window(self) -> None:
        e = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88), cfg())
        t = 100.0
        for i in range(15 * 12):
            e.process(make_pose(mx=0.50, my=0.45), t, breathing_sample=0.003 * math.sin(i / 3))
            t += 1 / 15
        res = e.process(make_pose(mx=0.60, my=0.45), t)  # big move
        self.assertIsNone(res.respiration_bpm)


class VideoPathTests(unittest.TestCase):
    def test_chest_optical_flow_recovers_breathing_rate_from_video(self) -> None:
        import cv2
        import numpy as np

        from edge_monitor import ChestMotionSampler, enhance_low_light

        rng = np.random.default_rng(0)
        texture = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (7, 7), 0)
        sampler = ChestMotionSampler()
        pose = make_pose(mx=0.5, my=0.4, shoulder_width=0.3)
        est = RespirationEstimator()
        for i in range(15 * 20):  # 20 s at 15 fps, chest moving 1.5 px at 18 bpm
            t = i / 15
            shift = np.float32([[1, 0, 0], [0, 1, 1.5 * math.sin(2 * math.pi * (18 / 60) * t)]])
            frame = cv2.warpAffine(texture, shift, (640, 480), borderMode=cv2.BORDER_REFLECT)
            value = sampler.sample(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), pose)
            if value is not None:
                est.add(t, value)
        result = est.estimate()
        self.assertIsNotNone(result.respiration_bpm)
        self.assertAlmostEqual(result.respiration_bpm or 0, 18.0, delta=1.5)

        dark = np.full((480, 640, 3), 25, np.uint8)
        _, boosted = enhance_low_light(dark, cv2.createCLAHE(2.5, (8, 8)))
        self.assertTrue(boosted)
        bright = np.full((480, 640, 3), 160, np.uint8)
        _, boosted = enhance_low_light(bright, cv2.createCLAHE(2.5, (8, 8)))
        self.assertFalse(boosted)


if __name__ == "__main__":
    unittest.main()


class AdaptiveBaselineTests(unittest.TestCase):
    def test_slowly_building_grimace_is_not_learned_away(self) -> None:
        e = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88), cfg())
        t = 100.0
        pose = make_pose(mx=0.50, my=0.45, shoulder_width=0.36)  # close: FACIAL mode
        res = None
        for i in range(15 * 20):  # 20 s relaxed (0.15)
            res = e.process(pose, t, facial_grimace=0.15)
            t += 1 / 15
        for i in range(15 * 30):  # grimace builds 0.15 -> 0.65 over 30 s
            res = e.process(pose, t, facial_grimace=0.15 + 0.5 * i / (15 * 30))
            t += 1 / 15
        assert res is not None and res.grimace_score is not None
        self.assertGreater(res.grimace_score, 0.55)  # previous version learned most of it away

    def test_stillness_bar_rises_only_with_heavy_jitter_and_stays_capped(self) -> None:
        def bars(jitter: float) -> float:
            e = VisionAnomalyEngine(BedBox(0.15, 0.20, 0.85, 0.88))
            rng = random.Random(3)
            t = 100.0
            for _ in range(15 * 20):
                pose = make_pose(mx=0.50 + rng.gauss(0, jitter), my=0.45 + rng.gauss(0, jitter))
                e.process(pose, t)
                t += 1 / 15
            return e._stillness_bars(t, 0.0, False)[0]

        self.assertAlmostEqual(bars(0.002), 0.03, delta=0.005)  # normal camera: spec value
        heavy = bars(0.02)
        self.assertGreater(heavy, 0.03)
        self.assertLessEqual(heavy, 0.06)
