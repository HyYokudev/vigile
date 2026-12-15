"""Vision-only patient anomaly detection engine for Vigile Edge sensing.

Implements:
1. Upper-body landmark filtering (nose, shoulders, elbows, wrists, hips) with
   visibility >= 0.65 gating and SIGNAL_LOST fallback.
2. Distance-based mode switching (FACIAL / FULL_BODY / CUSTOM_LANDMARK) with
   grimace_score forced to null whenever detection_mode != "FACIAL".
3. Moving-average landmark smoothing, shoulder midpoint M velocity, and
   30-second sliding-window rolling z-score.
4. Posture & event classification: BED_EXIT / BED_FALL, THRASHING / AGITATION,
   SLUMP / SILENT_SLUMP, RESTRICTED_GUARDING, and NORMAL (never emits UNRESPONSIVE).
5. Dual payload serialization: full PIPELINE_CONTRACT.txt V2 payload and strict
   vision-only payload.

Upgrades (v2 of the engine):
6. Body-relative motion: speed and drop thresholds scale with the patient's shoulder
   width, so the same thresholds work for a close webcam and a far ceiling CCTV.
7. Fall confirmation by posture: a torso lying flat OUTSIDE the bed box (hips visible)
   plus stillness is a BED_FALL even if the drop itself was missed.
8. BED_EXIT_ATTEMPT early warning: sitting upright at the bed edge (or a knee already
   past the edge) fires BEFORE the fall, so a nurse can get there first.
9. Contactless breathing-rate estimate (respiration.py) while the patient is still.
10. event_confidence (0-1) for every non-NORMAL label.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from respiration import BreathingEstimate, RespirationEstimator

# MediaPipe Pose Landmarker indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26

UPPER_BODY_INDICES: tuple[int, ...] = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
)

CORE_INDICES: tuple[int, ...] = (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER)
# Knees are optional extras (often under a blanket): used only for the bed-exit warning,
# never for visibility gating.
KNEE_INDICES: tuple[int, ...] = (LEFT_KNEE, RIGHT_KNEE)
TRACKED_INDICES: tuple[int, ...] = UPPER_BODY_INDICES + KNEE_INDICES

UPPER_BODY_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (NOSE, LEFT_SHOULDER),
    (NOSE, RIGHT_SHOULDER),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
)


@dataclass(frozen=True)
class LandmarkPoint:
    """Normalized 2D pose landmark with visibility confidence."""

    x: float
    y: float
    visibility: float = 1.0


@dataclass
class BedBox:
    """Normalized [0..1] bounding box representing the patient bed zone."""

    x1: float = 0.15
    y1: float = 0.20
    x2: float = 0.85
    y2: float = 0.88

    def normalized(self) -> "BedBox":
        lo_x = max(0.0, min(1.0, min(self.x1, self.x2)))
        hi_x = max(0.0, min(1.0, max(self.x1, self.x2)))
        lo_y = max(0.0, min(1.0, min(self.y1, self.y2)))
        hi_y = max(0.0, min(1.0, max(self.y1, self.y2)))
        return BedBox(lo_x, lo_y, hi_x, hi_y)

    def contains(self, x: float, y: float) -> bool:
        box = self.normalized()
        return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2


@dataclass
class EngineConfig:
    """Configuration thresholds for VisionAnomalyEngine."""

    min_visibility: float = 0.65
    smoothing_window: int = 5
    zscore_window_sec: float = 30.0
    vertical_drop_window_sec: float = 1.0
    bed_fall_latch_sec: float = 15.0
    bed_walk_clear_sec: float = 2.0
    velocity_scale: float = 1.2
    facial_shoulder_threshold: float = 0.28
    stillness_enter_vel: float = 0.03
    stillness_reset_vel: float = 0.08
    bed_fall_drop_threshold: float = 0.25
    bed_fall_stillness_sec: float = 5.0
    slump_stillness_sec: float = 10.0
    slump_drop_threshold: float = 0.06
    slump_vertical_drop_threshold: float = 0.12
    agitation_velocity_threshold: float = 0.75
    agitation_duration_sec: float = 8.0
    thrashing_z_threshold: float = 3.0
    thrashing_duration_sec: float = 8.0
    guarding_elbow_deg: float = 75.0
    guarding_both_elbow_deg: float = 85.0
    guarding_torso_ratio: float = 0.65
    guarding_max_velocity: float = 0.15
    # Spec V2: SILENT_SLUMP needs a sudden head drop first. True makes ANY 10 s of
    # stillness in bed a slump (easier to demo, but a Stimulus Check every ~30 s on
    # a calmly resting patient). Turn on with edge_monitor --slump-on-stillness.
    stillness_in_bed_triggers_slump: bool = False
    camera_mode: str = "cctv_vision_only"
    custom_landmark_mode: bool = False
    # v2 upgrades
    body_relative_motion: bool = True
    reference_shoulder_width: float = 0.20  # thresholds above were tuned at this width
    min_drop_threshold: float = 0.10  # floor for the scaled drop threshold (far CCTV)
    lying_torso_deg: float = 60.0  # torso this far from vertical = lying
    upright_torso_deg: float = 35.0  # torso this close to vertical = sitting/standing
    floor_fall_recent_bed_sec: float = 120.0  # lying on floor counts only if in bed recently
    exit_warning: bool = True
    exit_edge_margin: float = 0.15  # fraction of bed-box width counted as "the edge"
    exit_hold_sec: float = 1.0
    breathing: bool = True
    # Motion estimation (frame-rate independent, robust to landmark jitter)
    motion_window_sec: float = 1.0  # "is the patient moving?" = net displacement over this
    activity_window_sec: float = 1.0  # "how active?" = mean speed over this (agitation)
    upright_fall_veto_deg: float = 25.0  # upright + full torso after a drop = chair, not floor
    # Agitation is bursty in real patients: count time clearly active in a sliding window
    agitation_window_sec: float = 12.0
    agitation_active_level: float = 0.55
    # Hands/head: short window, because a wave back and forth cancels out over 1 s
    limb_window_sec: float = 0.35
    # Adaptive baselines (from main, a96fb87): learn the patient's resting face so a
    # naturally tense face isn't scored as a grimace. The room-noise floor is learned and
    # REPORTED only: stillness/agitation thresholds stay fixed, because the time-window
    # motion measure already rejects jitter and a learned floor would also absorb real
    # small movements (e.g. a hand answering the Stimulus Check).
    adaptive_thresholds: bool = True
    adaptive_motion_alpha: float = 0.05  # (unused since v3: learning is time-based, see below)
    adaptive_facial_alpha: float = 0.05  # (unused since v3)
    # Adaptive baselines v3: learn only from calm moments, slowly, and never during an alert.
    adaptive_window_sec: float = 90.0  # room-noise history used for the robust percentiles
    adaptive_warmup_sec: float = 3.0
    adaptive_face_tau_sec: float = 60.0  # resting-face drift time constant
    adaptive_face_max_lift: float = 0.12  # most a resting-face offset can remove (x0.7)
    adaptive_still_max: float = 0.06  # stillness bar never rises above this


@dataclass
class TelemetryFrame:
    """Computed vision and pipeline telemetry output for a single frame."""

    timestamp: str
    status: str  # "OK" | "SIGNAL_LOST"
    detection_mode: str  # "FACIAL" | "FULL_BODY" | "CUSTOM_LANDMARK"
    camera_mode: str  # "cctv_vision_only" | "webcam_with_mic"
    movement_velocity: float
    velocity_z_score: float
    posture_anomaly: str  # NORMAL | BED_EXIT | THRASHING | RESTRICTED_GUARDING | SLUMP
    anomaly_type: str  # NORMAL | BED_FALL | SILENT_SLUMP | AGITATION
    grimace_score: float | None
    vertical_drop: float
    in_bed_zone: bool
    stillness_sec: float
    duration_sec: float
    audio_pitch_hz: int = 0
    avg_visibility: float = 0.0
    shoulder_midpoint: tuple[float, float] | None = None
    shoulder_width: float = 0.0
    rolling_mean: float = 0.0
    rolling_std: float = 0.0
    bed_id: str | None = None
    respiration_bpm: float | None = None
    breathing_confidence: float = 0.0
    breathing_detected: bool | None = None
    event_confidence: float | None = None
    torso_angle_deg: float | None = None
    adaptive_motion_floor: float = 0.0

    def _extras(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.respiration_bpm is not None:
            extra["respiration_bpm"] = self.respiration_bpm
            extra["breathing_confidence"] = self.breathing_confidence
        if self.breathing_detected is not None:
            extra["breathing_detected"] = self.breathing_detected
        if self.event_confidence is not None and self.anomaly_type != "NORMAL":
            extra["event_confidence"] = self.event_confidence
        return extra

    def to_vision_payload(self) -> dict[str, Any]:
        """Strict vision-only JSON payload where grimace_score is null unless FACIAL."""
        payload: dict[str, Any] = {
            "timestamp": self.timestamp,
            "detection_mode": self.detection_mode,
            "movement_velocity": self.movement_velocity,
            "velocity_z_score": self.velocity_z_score,
            "posture_anomaly": self.posture_anomaly,
            "grimace_score": self.grimace_score if self.detection_mode == "FACIAL" else None,
            "status": self.status,
            "vertical_drop": self.vertical_drop,
            "in_bed_zone": self.in_bed_zone,
            "stillness_sec": self.stillness_sec,
            "duration_sec": self.duration_sec,
            "anomaly_type": self.anomaly_type,
        }
        payload.update(self._extras())
        if self.bed_id:
            payload["bed_id"] = self.bed_id
        return payload

    def to_pipeline_payload(self) -> dict[str, Any]:
        """PIPELINE_CONTRACT.txt V2 payload (first 4 fields strictly numeric) + vision metadata."""
        wire_grimace = (
            float(self.grimace_score)
            if self.detection_mode == "FACIAL" and self.grimace_score is not None
            else 0.0
        )
        vision_grimace = self.grimace_score if self.detection_mode == "FACIAL" else None

        payload: dict[str, Any] = {
            "grimace_score": round(max(0.0, min(1.0, wire_grimace)), 3),
            "movement_velocity": self.movement_velocity,
            "audio_pitch_hz": int(self.audio_pitch_hz),
            "duration_sec": self.duration_sec,
            "timestamp": self.timestamp,
            "camera_mode": self.camera_mode,
            "vertical_drop": self.vertical_drop,
            "in_bed_zone": self.in_bed_zone,
            "stillness_sec": self.stillness_sec,
            "anomaly_type": self.anomaly_type,
            "detection_mode": self.detection_mode,
            "velocity_z_score": self.velocity_z_score,
            "posture_anomaly": self.posture_anomaly,
            "vision_grimace_score": vision_grimace,
            "status": self.status,
        }
        payload.update(self._extras())
        if self.bed_id:
            payload["bed_id"] = self.bed_id
        return payload


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _iso_utc(ts_sec: float) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _angle_degrees(a: LandmarkPoint, b: LandmarkPoint, c: LandmarkPoint) -> float:
    """Interior angle at vertex b formed by segments b->a and b->c in degrees."""
    v1x, v1y = a.x - b.x, a.y - b.y
    v2x, v2y = c.x - b.x, c.y - b.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = _clamp((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cos_val))


def extract_landmark_map(raw_landmarks: Any) -> dict[int, LandmarkPoint]:
    """Convert a MediaPipe pose landmark list or dict into a tracked index map."""
    if raw_landmarks is None:
        return {}

    if isinstance(raw_landmarks, dict):
        result: dict[int, LandmarkPoint] = {}
        for idx in TRACKED_INDICES:
            pt = raw_landmarks.get(idx)
            if pt is None:
                continue
            if isinstance(pt, LandmarkPoint):
                result[idx] = pt
            elif isinstance(pt, dict):
                result[idx] = LandmarkPoint(
                    x=float(pt["x"]),
                    y=float(pt["y"]),
                    visibility=float(pt.get("visibility", 1.0)),
                )
            else:
                result[idx] = LandmarkPoint(
                    x=float(getattr(pt, "x")),
                    y=float(getattr(pt, "y")),
                    visibility=float(getattr(pt, "visibility", 1.0) or 0.0),
                )
        return result

    try:
        length = len(raw_landmarks)
    except TypeError:
        return {}

    result = {}
    for idx in TRACKED_INDICES:
        if idx >= length:
            continue
        pt = raw_landmarks[idx]
        if isinstance(pt, LandmarkPoint):
            result[idx] = pt
        elif isinstance(pt, dict):
            result[idx] = LandmarkPoint(
                x=float(pt["x"]),
                y=float(pt["y"]),
                visibility=float(pt.get("visibility", 1.0)),
            )
        else:
            vis = getattr(pt, "visibility", 1.0)
            result[idx] = LandmarkPoint(
                x=float(getattr(pt, "x")),
                y=float(getattr(pt, "y")),
                visibility=float(1.0 if vis is None else vis),
            )
    return result


class VisionAnomalyEngine:
    """Stateful vision-only anomaly engine operating on upper-body pose landmarks."""

    def __init__(self, bed_box: BedBox | None = None, config: EngineConfig | None = None) -> None:
        self.bed_box = (bed_box or BedBox()).normalized()
        self.config = config or EngineConfig()

        self._smooth_buffers: dict[int, deque[tuple[float, float]]] = {
            idx: deque(maxlen=max(1, self.config.smoothing_window)) for idx in TRACKED_INDICES
        }
        self._velocity_window: deque[tuple[float, float]] = deque()
        self._midpoint_y_window: deque[tuple[float, float]] = deque()
        self._gap_window: deque[tuple[float, float]] = deque()

        self._last_valid_ts: float | None = None
        self._last_signal_ts: float | None = None
        self._prev_midpoint: tuple[float, float] | None = None
        self._last_in_bed_zone: bool = False
        self._last_detection_mode: str = "FULL_BODY"

        self._stillness_sec: float = 0.0
        self._recent_drop_ts: float | None = None
        self._walking_outside_sec: float = 0.0

        self._agitation_sec: float = 0.0
        self._high_z_sec: float = 0.0

        self._baseline_head_neck_gap: float | None = None
        self._slump_latched_in_bed: bool = False

        self._active_event_key: str | None = None
        self._event_start_ts: float | None = None

        # v2 state
        self._sw_ref: float | None = None  # robust frontal shoulder width (slow-decay max)
        self._drop_magnitude: float = 0.0
        self._last_in_bed_ts: float | None = None
        self._exit_sec: float = 0.0
        self._knee_out: bool = False
        self._torso_angle: float | None = None
        self._respiration = RespirationEstimator()
        self._last_breath_eval_ts: float = 0.0
        self._m_hist: deque[tuple[float, float, float]] = deque()  # (t, mx, my) smoothed M
        self._speed_hist: deque[tuple[float, float]] = deque()  # (t, path speed)
        self._moving_vel: float = 0.0  # net-displacement speed (stillness / "is moving")
        self._ema_m: tuple[float, float] | None = None  # lightly smoothed M for motion
        self._ema_still: tuple[float, float] | None = None  # heavier smoothing for stillness
        self._act_hist: deque[tuple[float, float, float]] = deque()  # (t, activity, dt)
        # Hands and head: a patient answering "please move your hand" may not move their
        # shoulders at all, so their movement must count too.
        self._limb_ema: dict[int, tuple[float, float]] = {}
        self._limb_hist: dict[int, deque[tuple[float, float, float]]] = {}
        self._limb_vel: float = 0.0
        self._limb_raw_hist: deque[tuple[float, float]] = deque()  # (t, limb speed)
        self._gap_ema: float | None = None
        self._ambient_vel_ema: float | None = None  # reported room-motion level
        self._avg_facial_grimace: float | None = None
        self._face_ts: float | None = None
        self._amb_samples: deque[tuple[float, float]] = deque()  # calm activity (t, v)
        self._still_samples: deque[tuple[float, float]] = deque()  # calm net motion (t, v)
        self._shoulder_width: float = 0.0
        self._torso_len: float | None = None
        self._last_walk_outside_ts: float | None = None  # walking upright outside the bed
        self._last_upright_ts: float | None = None
        self._drop_was_sit_down: bool = False  # drop looked like walking up to a chair
        self._fall_vetoed: bool = False  # last valid frame: "sat down on a chair", not a fall

    def set_bed_box(self, bed_box: BedBox) -> None:
        self.bed_box = bed_box.normalized()

    def process(
        self,
        raw_landmarks: Any,
        timestamp_sec: float,
        *,
        facial_grimace: float | None = None,
        audio_pitch_hz: int = 0,
        bed_id: str | None = None,
        breathing_sample: float | None = None,
    ) -> TelemetryFrame:
        """Process one frame of landmarks and return a TelemetryFrame.

        breathing_sample: optional chest-motion value for this frame (edge_monitor passes
        integrated chest optical flow). Without it, raw shoulder height is used.
        """
        landmarks = extract_landmark_map(raw_landmarks)
        dt = (
            max(0.0, min(2.0, timestamp_sec - self._last_signal_ts))
            if self._last_signal_ts is not None
            else 0.0
        )
        self._last_signal_ts = timestamp_sec

        avg_vis = self._compute_avg_visibility(landmarks)
        core_present = all(idx in landmarks for idx in CORE_INDICES)
        core_min_vis = (
            min(landmarks[idx].visibility for idx in CORE_INDICES) if core_present else 0.0
        )

        # Rule 1: Signal Filtering -> drop frame on avg visibility < 0.65 (or missing core points)
        if not core_present or avg_vis < self.config.min_visibility or core_min_vis < 0.35:
            return self._handle_signal_lost(
                timestamp_sec=timestamp_sec,
                dt=dt,
                avg_vis=avg_vis,
                audio_pitch_hz=audio_pitch_hz,
                bed_id=bed_id,
            )

        # Pose back after a REAL gap (> 0.5 s): start motion history fresh. A single dropped
        # frame must not reset it, or the next frame measures "movement" over 1/30 s and
        # landmark jitter looks like motion (this broke stillness timing at 30 fps).
        if self._last_valid_ts is not None and timestamp_sec - self._last_valid_ts > 0.5:
            for buf in self._smooth_buffers.values():
                buf.clear()
            self._prev_midpoint = None
            self._last_valid_ts = None
            self._m_hist.clear()
            self._speed_hist.clear()
            self._ema_m = None
            self._ema_still = None
            self._limb_ema.clear()
            self._limb_hist.clear()
            self._limb_raw_hist.clear()
            self._gap_ema = None
            self._respiration.reset()

        # Smooth tracked upper-body coordinates via moving average
        smoothed: dict[int, LandmarkPoint] = {}
        for idx, pt in landmarks.items():
            buf = self._smooth_buffers[idx]
            buf.append((pt.x, pt.y))
            n = len(buf)
            sx = sum(p[0] for p in buf) / n
            sy = sum(p[1] for p in buf) / n
            smoothed[idx] = LandmarkPoint(x=sx, y=sy, visibility=pt.visibility)

        nose = smoothed[NOSE]
        ls = smoothed[LEFT_SHOULDER]
        rs = smoothed[RIGHT_SHOULDER]

        # Shoulder midpoint M and shoulder width
        mx = (ls.x + rs.x) * 0.5
        my = (ls.y + rs.y) * 0.5
        shoulder_width = math.hypot(ls.x - rs.x, ls.y - rs.y)
        self._shoulder_width = shoulder_width
        lh, rh = smoothed.get(LEFT_HIP), smoothed.get(RIGHT_HIP)
        if lh and rh and lh.visibility >= 0.5 and rh.visibility >= 0.5:
            self._torso_len = math.hypot((lh.x + rh.x) * 0.5 - mx, (lh.y + rh.y) * 0.5 - my)
        else:
            self._torso_len = None
        # Body size: shoulders seen side-on overlap (tiny width), so also use torso length.
        body_size = max(shoulder_width, 0.8 * (self._torso_len or 0.0))
        if body_size > 0.02:
            # Slow-decaying max: tracks the full body size, ignores turning sideways.
            if self._sw_ref is None:
                self._sw_ref = body_size
            else:
                self._sw_ref = max(body_size, self._sw_ref * 0.999)

        # Rule 2: Distance-based mode switching & grimace_score gating
        detection_mode = self._select_detection_mode(smoothed, shoulder_width)
        self._last_detection_mode = detection_mode
        if detection_mode == "FACIAL":
            raw_grimace = _clamp(float(facial_grimace), 0.0, 1.0) if facial_grimace is not None else 0.0
            if self.config.adaptive_thresholds and facial_grimace is not None:
                # Resting face: learn slowly (~60 s), only from relaxed calm frames and never
                # during an alert, so a grimace that builds over 30 s is not learned away.
                calm = (
                    raw_grimace < 0.3
                    and self._agitation_sec == 0.0
                    and self._high_z_sec == 0.0
                    and self._active_event_key is None
                )
                if self._avg_facial_grimace is None:
                    if calm:
                        self._avg_facial_grimace = raw_grimace
                elif calm:
                    dtf = _clamp(timestamp_sec - (self._face_ts or timestamp_sec), 0.0, 0.5)
                    a = 1.0 - math.exp(-dtf / self.config.adaptive_face_tau_sec)
                    self._avg_facial_grimace += a * (raw_grimace - self._avg_facial_grimace)
                self._face_ts = timestamp_sec
                excess_face = _clamp(
                    (self._avg_facial_grimace or 0.0) - 0.12, 0.0, self.config.adaptive_face_max_lift
                )
                grimace_value = round(_clamp(raw_grimace - excess_face * 0.7, 0.0, 1.0), 3)
            else:
                grimace_value = round(raw_grimace, 3)
        else:
            grimace_value = None

        # Movement velocity v_t on shoulder midpoint M
        valid_dt = (
            timestamp_sec - self._last_valid_ts
            if self._last_valid_ts is not None
            else 0.0
        )
        k = self.config.velocity_scale * self._scale_factor()
        # Motion uses the RAW shoulder midpoint with a light time-based filter (tau 0.08 s).
        # The frame-count moving average above is for drawing/posture; at 10-15 fps it
        # spans ~0.4 s and flattens fast thrashing to almost nothing.
        raw_mx = (landmarks[LEFT_SHOULDER].x + landmarks[RIGHT_SHOULDER].x) * 0.5
        raw_my = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) * 0.5
        if self.config.smoothing_window <= 1 or self._ema_m is None or valid_dt <= 0:
            self._ema_m = (raw_mx, raw_my)
            self._ema_still = (raw_mx, raw_my)
        else:
            a = 1.0 - math.exp(-valid_dt / 0.08)
            self._ema_m = (self._ema_m[0] + a * (raw_mx - self._ema_m[0]), self._ema_m[1] + a * (raw_my - self._ema_m[1]))
            # Stillness doesn't need a fast reaction; a 0.25 s filter rejects heavy jitter.
            b = 1.0 - math.exp(-valid_dt / 0.25)
            es = self._ema_still or (raw_mx, raw_my)
            self._ema_still = (es[0] + b * (raw_mx - es[0]), es[1] + b * (raw_my - es[1]))
        emx, emy = self._ema_m
        smx, smy = self._ema_still
        # Path speed this frame (feeds "activity"; turnarounds of thrashing are averaged out).
        if self._prev_midpoint is not None and valid_dt > 1e-4:
            disp = math.hypot(emx - self._prev_midpoint[0], emy - self._prev_midpoint[1])
            path_speed = (disp / valid_dt) * k
        else:
            path_speed = 0.0
        self._prev_midpoint = (emx, emy)
        self._last_valid_ts = timestamp_sec

        self._speed_hist.append((timestamp_sec, path_speed))
        while self._speed_hist and self._speed_hist[0][0] < timestamp_sec - self.config.activity_window_sec:
            self._speed_hist.popleft()
        activity = sum(v for _, v in self._speed_hist) / len(self._speed_hist)
        movement_velocity = round(_clamp(activity, 0.0, 1.0), 3)
        episode = self._agitation_sec > 0.0 or self._active_event_key is not None
        if self.config.adaptive_thresholds and movement_velocity < 0.25 and not episode:
            self._amb_samples.append((timestamp_sec, movement_velocity))
            while self._amb_samples and self._amb_samples[0][0] < timestamp_sec - self.config.adaptive_window_sec:
                self._amb_samples.popleft()
            lvl = self._robust_level(self._amb_samples)
            if lvl is not None:
                self._ambient_vel_ema = lvl[0]

        # Net displacement over ~0.5 s: jitter averages out, real movement doesn't.
        self._m_hist.append((timestamp_sec, smx, smy))
        while len(self._m_hist) > 2 and self._m_hist[1][0] <= timestamp_sec - self.config.motion_window_sec:
            self._m_hist.popleft()
        t0, x0, y0 = self._m_hist[0]
        span = timestamp_sec - t0
        # Need a reasonable span: dividing jitter by a tiny span fakes motion.
        min_span = min(0.2, self.config.motion_window_sec * 0.4)
        if span >= min_span:
            self._moving_vel = _clamp(math.hypot(smx - x0, smy - y0) / span * k, 0.0, 1.0)
        elif span > 1e-4 and self.config.smoothing_window <= 1:
            self._moving_vel = _clamp(math.hypot(smx - x0, smy - y0) / span * k, 0.0, 1.0)
        self._limb_vel = self._limb_motion(landmarks, timestamp_sec, valid_dt, k)
        # "Moving" = shoulders OR a visible hand/head moved (limbs weighted 0.6: they
        # naturally move further than the torso for the same effort).
        moving_vel = max(self._moving_vel, self._limb_vel)

        # Rule 3: 30s sliding-window rolling mean, std, and safe z-score
        self._velocity_window.append((timestamp_sec, movement_velocity))
        cutoff_30s = timestamp_sec - self.config.zscore_window_sec
        while self._velocity_window and self._velocity_window[0][0] < cutoff_30s:
            self._velocity_window.popleft()

        rolling_mean, rolling_std, velocity_z_score = self._compute_z_score(movement_velocity)

        # Vertical drop of M over last 1.0 s (+y is downward in frame coords)
        self._midpoint_y_window.append((timestamp_sec, my))
        cutoff_drop = timestamp_sec - self.config.vertical_drop_window_sec
        while self._midpoint_y_window and self._midpoint_y_window[0][0] < cutoff_drop:
            self._midpoint_y_window.popleft()

        min_recent_y = min(item[1] for item in self._midpoint_y_window)
        vertical_drop = round(_clamp(my - min_recent_y, -1.0, 1.0), 3)

        # Bed zone check
        in_bed_zone = self.bed_box.contains(mx, my)
        self._last_in_bed_zone = in_bed_zone
        if in_bed_zone:
            self._last_in_bed_ts = timestamp_sec

        # Torso angle from vertical (needs hips) and knees past the bed edge
        self._torso_angle = self._compute_torso_angle(smoothed, (mx, my))
        if self._upright_confirmed(self.config.upright_torso_deg):
            self._last_upright_ts = timestamp_sec
            if not in_bed_zone and movement_velocity >= 0.15:
                self._last_walk_outside_ts = timestamp_sec
        self._knee_out = any(
            (k := smoothed.get(idx)) is not None
            and k.visibility >= 0.5
            and not self.bed_box.contains(k.x, k.y)
            for idx in KNEE_INDICES
        )

        # Stillness timer with hysteresis (< 0.03 increments, >= 0.08 resets)
        step_dt = valid_dt if valid_dt > 0 else dt
        still_enter, still_reset = self._stillness_bars(timestamp_sec, moving_vel, episode)
        if moving_vel < still_enter:
            self._stillness_sec += step_dt
        elif moving_vel >= still_reset:
            self._stillness_sec = 0.0

        # Track drop latch for BED_FALL
        drop_threshold = self._drop_threshold()
        if vertical_drop > drop_threshold:
            if self._recent_drop_ts is None:
                self._drop_magnitude = 0.0  # new episode
                self._fall_vetoed = False
                # A controlled sit-down: was walking upright outside the bed just before.
                self._drop_was_sit_down = (
                    self._last_walk_outside_ts is not None
                    and timestamp_sec - self._last_walk_outside_ts <= 5.0
                    and self._last_upright_ts is not None
                    and timestamp_sec - self._last_upright_ts <= 1.5
                )
            self._recent_drop_ts = timestamp_sec
            self._walking_outside_sec = 0.0
            self._drop_magnitude = max(self._drop_magnitude, vertical_drop)

        if in_bed_zone:
            self._walking_outside_sec = 0.0
            if self._recent_drop_ts is not None and moving_vel >= 0.08:
                self._recent_drop_ts = None
        else:
            if movement_velocity >= 0.15:
                self._walking_outside_sec += step_dt
                if self._walking_outside_sec >= self.config.bed_walk_clear_sec:
                    self._recent_drop_ts = None
            else:
                self._walking_outside_sec = 0.0

        if (
            self._recent_drop_ts is not None
            and (timestamp_sec - self._recent_drop_ts) > self.config.bed_fall_latch_sec
            and self._stillness_sec < self.config.bed_fall_stillness_sec
        ):
            self._recent_drop_ts = None

        # Track thrashing / agitation durations
        # Agitation: seconds of clear activity in the last 12 s (bursts and lulls both count
        # as one episode), and it must have peaked above the spec's 0.75 at least once.
        self._act_hist.append((timestamp_sec, movement_velocity, step_dt))
        while self._act_hist and self._act_hist[0][0] < timestamp_sec - self.config.agitation_window_sec:
            self._act_hist.popleft()
        active_time = sum(d for _, a, d in self._act_hist if a > self.config.agitation_active_level)
        peak = max(a for _, a, _ in self._act_hist)
        self._agitation_sec = active_time if peak > self.config.agitation_velocity_threshold else 0.0

        if velocity_z_score > self.config.thrashing_z_threshold:
            self._high_z_sec += step_dt
        elif velocity_z_score <= 2.0:
            self._high_z_sec = 0.0

        # Track nose-to-shoulder gap for SILENT_SLUMP, along the body's own axis when the
        # hips are visible (so lying down, which rotates the whole body, is not a "head
        # drop"), in body-size units so near and far cameras behave the same.
        body = self._sw_ref or max(shoulder_width, 0.05)
        if self._torso_len and self._torso_len > 1e-3:
            hx = (smoothed[LEFT_HIP].x + smoothed[RIGHT_HIP].x) * 0.5
            hy = (smoothed[LEFT_HIP].y + smoothed[RIGHT_HIP].y) * 0.5
            ax, ay = (mx - hx) / self._torso_len, (my - hy) / self._torso_len  # hips -> shoulders
            head_neck_gap = ((nose.x - mx) * ax + (nose.y - my) * ay) / body
        else:
            head_neck_gap = (my - nose.y) / body
        lying_down = self._torso_angle is not None and self._torso_angle >= 50.0
        # Smooth the gap (0.2 s): a jittery nose must not look like a head drop.
        if self._gap_ema is None or valid_dt <= 0 or self.config.smoothing_window <= 1:
            self._gap_ema = head_neck_gap
        else:
            g = 1.0 - math.exp(-valid_dt / 0.2)
            self._gap_ema += g * (head_neck_gap - self._gap_ema)
        head_neck_gap = self._gap_ema
        self._gap_window.append((timestamp_sec, head_neck_gap))
        while self._gap_window and self._gap_window[0][0] < (timestamp_sec - 1.5):
            self._gap_window.popleft()

        if (
            in_bed_zone
            and head_neck_gap > 0.25
            and moving_vel >= 0.04
            and not self._slump_latched_in_bed
        ):
            if self._baseline_head_neck_gap is None:
                self._baseline_head_neck_gap = head_neck_gap
            else:
                self._baseline_head_neck_gap = (
                    0.85 * self._baseline_head_neck_gap + 0.15 * head_neck_gap
                )

        max_recent_gap = max(item[1] for item in self._gap_window)
        # Thresholds were in frame units at the reference body size; convert to body units.
        gap_thr = self.config.slump_drop_threshold / self.config.reference_shoulder_width
        drop_thr = self.config.slump_vertical_drop_threshold / self.config.reference_shoulder_width
        if in_bed_zone and not lying_down:
            gap_collapsed_recent = (max_recent_gap - head_neck_gap) > gap_thr
            gap_collapsed_baseline = (
                self._baseline_head_neck_gap is not None
                and (self._baseline_head_neck_gap - head_neck_gap) > gap_thr
                and head_neck_gap < self._baseline_head_neck_gap * 0.65
            )
            if gap_collapsed_recent or gap_collapsed_baseline or vertical_drop / body > drop_thr:
                self._slump_latched_in_bed = True
            elif moving_vel >= still_reset and (
                self._baseline_head_neck_gap is None
                or head_neck_gap >= self._baseline_head_neck_gap * 0.8
            ):
                self._slump_latched_in_bed = False
        elif not in_bed_zone or lying_down and moving_vel >= still_reset:
            self._slump_latched_in_bed = False

        # Contactless breathing: only meaningful while the patient is still.
        breath = self._update_breathing(
            timestamp_sec,
            moving_vel,
            breathing_sample if breathing_sample is not None else (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) * 0.5,
        )

        # Bed-exit attempt: upright at the bed edge (or a knee already past it), held.
        if self.config.exit_warning and in_bed_zone and self._exit_posture(mx):
            self._exit_sec += step_dt
        else:
            # Drain rather than reset: one noisy frame shouldn't restart the 1 s hold.
            self._exit_sec = max(0.0, self._exit_sec - 2.0 * step_dt)

        # Rule 4: Posture & Event Classification
        posture_anomaly, anomaly_type = self._classify_state(
            smoothed=smoothed,
            midpoint=(mx, my),
            shoulder_width=shoulder_width,
            movement_velocity=movement_velocity,
            vertical_drop=vertical_drop,
            in_bed_zone=in_bed_zone,
        )

        # Duration of active anomaly/posture state
        if anomaly_type == "NORMAL" and posture_anomaly == "NORMAL":
            self._active_event_key = None
            self._event_start_ts = None
            duration_sec = 0.0
        else:
            event_key = f"{anomaly_type}:{posture_anomaly}"
            if self._active_event_key != event_key or self._event_start_ts is None:
                self._active_event_key = event_key
                self._event_start_ts = timestamp_sec
            duration_sec = round(max(0.0, timestamp_sec - self._event_start_ts), 1)

        # Agitation is labelled only after 8 s of thrashing; report the WHOLE sustained
        # time so the pipeline's "velocity > 0.85 for >= 10 s -> CRITICAL" rule fires at
        # 10 s of thrashing, not 8 + 10 = 18 s.
        if anomaly_type == "AGITATION":
            sustained = max(self._agitation_sec, self._high_z_sec)
            duration_sec = round(max(duration_sec, sustained), 1)

        return TelemetryFrame(
            timestamp=_iso_utc(timestamp_sec),
            status="OK",
            detection_mode=detection_mode,
            camera_mode=self.config.camera_mode,
            # Reported movement includes hands/head, so the pipeline's Stimulus Check
            # (>= 0.08 = responded) sees a hand moving. Agitation/walking use the torso.
            movement_velocity=round(max(movement_velocity, self._limb_vel), 3),
            velocity_z_score=round(velocity_z_score, 3),
            posture_anomaly=posture_anomaly,
            anomaly_type=anomaly_type,
            grimace_score=grimace_value,
            vertical_drop=vertical_drop,
            in_bed_zone=in_bed_zone,
            stillness_sec=round(self._stillness_sec, 1),
            duration_sec=duration_sec,
            audio_pitch_hz=int(audio_pitch_hz),
            avg_visibility=round(avg_vis, 3),
            shoulder_midpoint=(round(mx, 4), round(my, 4)),
            shoulder_width=round(shoulder_width, 4),
            rolling_mean=round(rolling_mean, 4),
            rolling_std=round(rolling_std, 4),
            bed_id=bed_id,
            respiration_bpm=breath.respiration_bpm,
            breathing_confidence=breath.confidence,
            breathing_detected=breath.breathing_detected,
            event_confidence=self._event_confidence(anomaly_type, posture_anomaly, breath),
            torso_angle_deg=None if self._torso_angle is None else round(self._torso_angle, 1),
            adaptive_motion_floor=round(min(0.18, self._ambient_vel_ema or 0.0), 4),
        )

    # ------------------------------------------------------------------ v2 helpers

    @staticmethod
    def _robust_level(samples: "deque[tuple[float, float]]") -> tuple[float, float] | None:
        """(mean, sigma) of the noise from the 10th/30th percentiles; None until warm."""
        if len(samples) < 2 or samples[-1][0] - samples[0][0] < 2.7:
            return None
        vals = sorted(v for _, v in samples)
        def pct(q: float) -> float:
            i = (len(vals) - 1) * q
            lo, hi = int(math.floor(i)), int(math.ceil(i))
            return vals[lo] + (vals[hi] - vals[lo]) * (i - lo)
        p10, p30 = pct(0.10), pct(0.30)
        sigma = max(0.0, (p30 - p10) / 0.758)
        return p30 + 0.524 * sigma, sigma

    def _stillness_bars(self, ts: float, moving_vel: float, episode: bool) -> tuple[float, float]:
        """Stillness enter/reset thresholds. Spec 0.03/0.08, raised only as far as the
        camera's measured jitter needs (learned from calm frames), capped at 0.06."""
        enter, reset = self.config.stillness_enter_vel, self.config.stillness_reset_vel
        if not self.config.adaptive_thresholds:
            return enter, reset
        if not episode and moving_vel < reset:
            self._still_samples.append((ts, moving_vel))
            while self._still_samples and self._still_samples[0][0] < ts - self.config.adaptive_window_sec:
                self._still_samples.popleft()
        lvl = self._robust_level(self._still_samples)
        if lvl is None:
            return enter, reset
        noise_hi = lvl[0] + 2.0 * lvl[1]  # ~98th percentile of the jitter
        enter = _clamp(max(enter, noise_hi), enter, self.config.adaptive_still_max)
        return enter, max(reset, enter + 0.03)

    def _limb_motion(
        self, landmarks: dict[int, LandmarkPoint], ts: float, dt: float, k: float
    ) -> float:
        """Net movement (over the motion window) of the nose and any visible wrist."""
        best = 0.0
        for idx in (NOSE, LEFT_WRIST, RIGHT_WRIST):
            pt = landmarks.get(idx)
            if pt is None or pt.visibility < 0.5:
                self._limb_ema.pop(idx, None)
                self._limb_hist.pop(idx, None)
                continue
            prev = self._limb_ema.get(idx)
            if prev is None or dt <= 0 or self.config.smoothing_window <= 1:
                cur = (pt.x, pt.y)
            else:
                a = 1.0 - math.exp(-dt / 0.1)
                cur = (prev[0] + a * (pt.x - prev[0]), prev[1] + a * (pt.y - prev[1]))
            self._limb_ema[idx] = cur
            hist = self._limb_hist.setdefault(idx, deque())
            hist.append((ts, cur[0], cur[1]))
            while len(hist) > 2 and hist[1][0] <= ts - self.config.limb_window_sec:
                hist.popleft()
            t0, x0, y0 = hist[0]
            span = ts - t0
            if span >= self.config.limb_window_sec * 0.6:
                best = max(best, math.hypot(cur[0] - x0, cur[1] - y0) / span * k * 0.6)
        # Must be sustained ~0.2 s: real hand movements are, single-frame jitter spikes aren't.
        self._limb_raw_hist.append((ts, best))
        while len(self._limb_raw_hist) > 1 and self._limb_raw_hist[0][0] < ts - 0.2:
            self._limb_raw_hist.popleft()
        if self.config.smoothing_window <= 1:
            return _clamp(best, 0.0, 1.0)
        return _clamp(min(v for _, v in self._limb_raw_hist), 0.0, 1.0)

    def _scale_factor(self) -> float:
        """How much to scale frame-unit motion to the reference body size."""
        if not self.config.body_relative_motion or not self._sw_ref:
            return 1.0
        return _clamp(self.config.reference_shoulder_width / self._sw_ref, 0.5, 3.0)

    def _drop_threshold(self) -> float:
        """Spec drop threshold (0.25 of frame) scaled down for small/far patients."""
        base = self.config.bed_fall_drop_threshold
        if not self.config.body_relative_motion or not self._sw_ref:
            return base
        scaled = base * self._sw_ref / self.config.reference_shoulder_width
        # Scale both ways: a close-up (big) person must drop further in frame terms.
        return _clamp(scaled, self.config.min_drop_threshold, 0.45)

    def _compute_torso_angle(
        self, smoothed: dict[int, LandmarkPoint], midpoint: tuple[float, float]
    ) -> float | None:
        lh = smoothed.get(LEFT_HIP)
        rh = smoothed.get(RIGHT_HIP)
        if not (lh and rh and lh.visibility >= 0.5 and rh.visibility >= 0.5):
            return None
        dx = (lh.x + rh.x) * 0.5 - midpoint[0]
        dy = (lh.y + rh.y) * 0.5 - midpoint[1]
        if math.hypot(dx, dy) < 1e-3:
            return None
        return math.degrees(math.atan2(abs(dx), abs(dy)))

    def _upright_confirmed(self, max_deg: float) -> bool:
        """Sitting/standing upright, not lying. Needs the hips. A body lying seen from the
        foot of the bed also looks 'vertical', but its torso is foreshortened, so require
        a full-length torso (at least 0.9x the current shoulder width)."""
        return (
            self._torso_angle is not None
            and self._torso_len is not None
            and self._torso_angle <= max_deg
            and self._torso_len >= 0.9 * self._shoulder_width
        )

    def _exit_posture(self, mx: float) -> bool:
        if not self._upright_confirmed(self.config.upright_torso_deg):
            return False
        if self._stillness_sec >= 10.0:  # sitting quietly at the edge for a while = resting
            return False
        box = self.bed_box
        margin = (box.x2 - box.x1) * self.config.exit_edge_margin
        near_edge = mx <= box.x1 + margin or mx >= box.x2 - margin
        return near_edge or self._knee_out

    def _lying_on_floor(self, in_bed_zone: bool, timestamp_sec: float) -> bool:
        return (
            not in_bed_zone
            and self._torso_angle is not None
            and self._torso_angle >= self.config.lying_torso_deg
            and self._last_in_bed_ts is not None
            and (timestamp_sec - self._last_in_bed_ts) <= self.config.floor_fall_recent_bed_sec
        )

    def _update_breathing(self, ts: float, velocity: float, sample: float) -> BreathingEstimate:
        if not self.config.breathing:
            return BreathingEstimate(None, 0.0, None, 0.0)
        if velocity >= self.config.stillness_reset_vel:
            self._respiration.reset()
            return self._respiration.last
        self._respiration.add(ts, sample)
        if ts - self._last_breath_eval_ts >= 0.5:
            self._last_breath_eval_ts = ts
            return self._respiration.estimate()
        return self._respiration.last

    def _event_confidence(self, anomaly: str, posture: str, breath: BreathingEstimate) -> float | None:
        if anomaly == "NORMAL":
            return None
        if anomaly == "BED_FALL":
            c = 0.55
            if self._drop_magnitude >= 1.5 * self._drop_threshold():
                c += 0.15
            if posture == "LYING_ON_FLOOR" or (self._torso_angle or 0) >= self.config.lying_torso_deg:
                c += 0.2
            if self._stillness_sec >= 8.0:
                c += 0.1
        elif anomaly == "SILENT_SLUMP":
            c = 0.5
            if self._slump_latched_in_bed:
                c += 0.25  # a real head drop was seen, not just stillness
            if self._stillness_sec >= 15.0:
                c += 0.15
            if breath.breathing_detected is False:
                c += 0.1
        elif anomaly == "AGITATION":
            c = 0.5 + min(0.5, max(self._agitation_sec, self._high_z_sec) / 20.0)
        elif anomaly == "BED_EXIT_ATTEMPT":
            c = 0.55 + (0.25 if self._knee_out else 0.0) + (0.2 if self._exit_sec >= 2.0 else 0.0)
        else:
            c = 0.5
        return round(_clamp(c, 0.0, 1.0), 2)

    def _compute_avg_visibility(self, landmarks: dict[int, LandmarkPoint]) -> float:
        if not landmarks:
            return 0.0
        total = sum(
            landmarks[idx].visibility if idx in landmarks else 0.0 for idx in UPPER_BODY_INDICES
        )
        return total / len(UPPER_BODY_INDICES)

    def _handle_signal_lost(
        self,
        *,
        timestamp_sec: float,
        dt: float,
        avg_vis: float,
        audio_pitch_hz: int,
        bed_id: str | None,
    ) -> TelemetryFrame:
        # Clear smoothing buffers so re-acquired pose does not compute bogus velocity spikes
        # Motion history is kept through brief dropouts; process() resets it if the pose
        # stays lost for more than 0.5 s. The exit timer and moving speed are held too.

        # A patient who just fell out of the bed box very often drops out of view
        # (behind the bed, below the frame). Losing the pose right after a drop is
        # NOT "walked away": keep counting stillness so BED_FALL still fires.
        fall_latched = (
            not self._last_in_bed_zone
            and self._recent_drop_ts is not None
            and (timestamp_sec - self._recent_drop_ts) <= self.config.bed_fall_latch_sec
            + self.config.bed_fall_stillness_sec
        )

        # Irfan Extra #1: if pose lost inside bed box, keep stillness_sec counting
        if self._last_in_bed_zone or fall_latched:
            self._stillness_sec += dt
        else:
            self._stillness_sec = 0.0
            self._recent_drop_ts = None

        posture_anomaly, anomaly_type = "NORMAL", "NORMAL"
        if fall_latched:
            posture_anomaly = "BED_EXIT"
            # Same chair check as a visible frame: a dropped frame must not turn
            # "sitting on a chair" into a fall.
            if self._stillness_sec >= self.config.bed_fall_stillness_sec and not self._fall_vetoed:
                anomaly_type = "BED_FALL"
        elif self._last_in_bed_zone and self._stillness_sec >= self.config.slump_stillness_sec and (
            self._slump_latched_in_bed or self.config.stillness_in_bed_triggers_slump
        ):
            # Slumped under a blanket / face turned away: the slump is still a slump.
            posture_anomaly, anomaly_type = "SLUMP", "SILENT_SLUMP"

        if anomaly_type == "NORMAL":
            self._active_event_key = None
            self._event_start_ts = None
            duration_sec = 0.0
        else:
            event_key = f"{anomaly_type}:{posture_anomaly}"
            if self._active_event_key != event_key or self._event_start_ts is None:
                self._active_event_key = event_key
                self._event_start_ts = timestamp_sec
            duration_sec = round(max(0.0, timestamp_sec - self._event_start_ts), 1)

        mode = self._last_detection_mode
        grimace = 0.0 if mode == "FACIAL" else None

        return TelemetryFrame(
            timestamp=_iso_utc(timestamp_sec),
            status="SIGNAL_LOST",
            detection_mode=mode,
            camera_mode=self.config.camera_mode,
            movement_velocity=0.0,
            velocity_z_score=0.0,
            posture_anomaly=posture_anomaly,
            anomaly_type=anomaly_type,
            grimace_score=grimace,
            vertical_drop=0.0,
            in_bed_zone=self._last_in_bed_zone,
            stillness_sec=round(self._stillness_sec, 1),
            duration_sec=duration_sec,
            audio_pitch_hz=int(audio_pitch_hz),
            avg_visibility=round(avg_vis, 3),
            shoulder_midpoint=None,
            shoulder_width=0.0,
            rolling_mean=0.0,
            rolling_std=0.0,
            bed_id=bed_id,
        )

    def _select_detection_mode(
        self, landmarks: dict[int, LandmarkPoint], shoulder_width: float
    ) -> str:
        if self.config.custom_landmark_mode:
            return "CUSTOM_LANDMARK"

        left_hip = landmarks.get(LEFT_HIP)
        right_hip = landmarks.get(RIGHT_HIP)
        hips_missing_or_occluded = (
            left_hip is None
            or right_hip is None
            or (left_hip.visibility < 0.50 and right_hip.visibility < 0.50)
        )
        if hips_missing_or_occluded:
            return "CUSTOM_LANDMARK"

        if shoulder_width >= self.config.facial_shoulder_threshold:
            return "FACIAL"
        return "FULL_BODY"

    def _compute_z_score(self, current_vel: float) -> tuple[float, float, float]:
        n = len(self._velocity_window)
        if n < 2:
            return current_vel, 0.0, 0.0
        values = [item[1] for item in self._velocity_window]
        mu = sum(values) / n
        variance = sum((v - mu) ** 2 for v in values) / n
        sigma = math.sqrt(variance)
        z = (current_vel - mu) / (sigma + 1e-5)
        return mu, sigma, z

    def _is_restricted_guarding(
        self,
        smoothed: dict[int, LandmarkPoint],
        midpoint: tuple[float, float],
        shoulder_width: float,
        movement_velocity: float,
    ) -> bool:
        if movement_velocity >= self.config.guarding_max_velocity:
            return False

        # Compute torso center from shoulders M and hips (fallback below M if hips occluded)
        lh = smoothed.get(LEFT_HIP)
        rh = smoothed.get(RIGHT_HIP)
        if lh and rh and lh.visibility >= 0.45 and rh.visibility >= 0.45:
            hx = (lh.x + rh.x) * 0.5
            hy = (lh.y + rh.y) * 0.5
        else:
            hx = midpoint[0]
            hy = midpoint[1] + max(0.18, shoulder_width * 1.1)
        torso_cx = (midpoint[0] + hx) * 0.5
        torso_cy = (midpoint[1] + hy) * 0.5
        ref_width = max(shoulder_width, 0.08)

        angles: list[float] = []
        wrist_ratios: list[float] = []

        for s_idx, e_idx, w_idx in (
            (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
            (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        ):
            s = smoothed.get(s_idx)
            e = smoothed.get(e_idx)
            w = smoothed.get(w_idx)
            if s and e and w and e.visibility >= 0.55 and w.visibility >= 0.55:
                angles.append(_angle_degrees(s, e, w))
                wrist_ratios.append(math.hypot(w.x - torso_cx, w.y - torso_cy) / ref_width)

        if not angles:
            return False

        min_angle = min(angles)
        both_bent = len(angles) == 2 and max(angles) < self.config.guarding_both_elbow_deg
        tight_elbow = min_angle < self.config.guarding_elbow_deg or both_bent
        avg_wrist_ratio = sum(wrist_ratios) / len(wrist_ratios)
        return tight_elbow and avg_wrist_ratio < self.config.guarding_torso_ratio

    def _classify_state(
        self,
        *,
        smoothed: dict[int, LandmarkPoint],
        midpoint: tuple[float, float],
        shoulder_width: float,
        movement_velocity: float,
        vertical_drop: float,
        in_bed_zone: bool,
    ) -> tuple[str, str]:
        # 1. BED_EXIT / BED_FALL
        lying_on_floor = self._lying_on_floor(in_bed_zone, self._last_signal_ts or 0.0)
        if not in_bed_zone and (
            vertical_drop > self._drop_threshold() or self._recent_drop_ts is not None
        ):
            self._fall_vetoed = (
                self._drop_was_sit_down
                and self._upright_confirmed(self.config.upright_fall_veto_deg)
                and not lying_on_floor
                and self._drop_magnitude <= 1.6 * (self._sw_ref or self.config.reference_shoulder_width)
            )
            if self._fall_vetoed:
                # Walked to a chair and sat down upright: not a fall. (Falling or sliding
                # OUT OF BED never matches this, even if the patient ends up sitting.)
                return "BED_EXIT", "NORMAL"
            if self._stillness_sec >= self.config.bed_fall_stillness_sec and self._recent_drop_ts is not None:
                return ("LYING_ON_FLOOR" if lying_on_floor else "BED_EXIT"), "BED_FALL"
            return ("LYING_ON_FLOOR" if lying_on_floor else "BED_EXIT"), "NORMAL"
        # 1b. Drop missed (too fast, occluded, dropped frames) but the torso is lying flat
        #     outside the bed and not moving: still a fall.
        if lying_on_floor:
            if self._stillness_sec >= self.config.bed_fall_stillness_sec:
                return "LYING_ON_FLOOR", "BED_FALL"
            return "LYING_ON_FLOOR", "NORMAL"

        # 2. THRASHING / AGITATION
        if self._agitation_sec >= self.config.agitation_duration_sec:
            return "THRASHING", "AGITATION"
        if self._high_z_sec > self.config.thrashing_duration_sec:
            anomaly = (
                "AGITATION"
                if movement_velocity > self.config.agitation_velocity_threshold
                else "NORMAL"
            )
            return "THRASHING", anomaly

        # 2b. BED_EXIT_ATTEMPT (early warning, before any fall)
        if self.config.exit_warning and in_bed_zone and self._exit_sec >= self.config.exit_hold_sec:
            return "EDGE_OF_BED", "BED_EXIT_ATTEMPT"

        # 3. SLUMP / SILENT_SLUMP
        if in_bed_zone and self._stillness_sec >= self.config.slump_stillness_sec:
            if self._slump_latched_in_bed or self.config.stillness_in_bed_triggers_slump:
                return "SLUMP", "SILENT_SLUMP"
        if in_bed_zone and self._slump_latched_in_bed and self._stillness_sec >= 2.0:
            return "SLUMP", "NORMAL"

        # 4. RESTRICTED_GUARDING
        if self._is_restricted_guarding(smoothed, midpoint, shoulder_width, movement_velocity):
            return "RESTRICTED_GUARDING", "NORMAL"

        # 5. NORMAL
        return "NORMAL", "NORMAL"
