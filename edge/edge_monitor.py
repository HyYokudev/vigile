"""Vigile Edge Vision Monitor — OpenCV + MediaPipe Pose Landmarker Lite + WebSocket client.

Connects to ws://localhost:8000/ws/telemetry?role=sensor&bedId=BED-04 and streams
telemetry 2-5 times/sec while receiving START_STIMULUS_CHECK commands.
Supports interactive bed-zone drawing, skeleton-only privacy view, automatic FPS
downscaling (>= 10 fps), and --record / --replay JSONL modes for reliable demos.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import cv2
import mediapipe as mp
import numpy as np
import websockets
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from anomaly_engine import (
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    UPPER_BODY_CONNECTIONS,
    UPPER_BODY_INDICES,
    BedBox,
    EngineConfig,
    LandmarkPoint,
    TelemetryFrame,
    VisionAnomalyEngine,
    extract_landmark_map,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task"
RESOLUTION_LADDER: tuple[tuple[int, int], ...] = ((640, 480), (480, 360), (320, 240))
KNEE_CONNECTIONS: tuple[tuple[int, int], ...] = ((LEFT_HIP, LEFT_KNEE), (RIGHT_HIP, RIGHT_KNEE))
LOW_LIGHT_MEAN = 70.0  # mean grey level below which the frame is enhanced


def enhance_low_light(bgr_frame: np.ndarray, clahe: Any) -> tuple[np.ndarray, bool]:
    """Dim ward / night light: boost local contrast (CLAHE on lightness) before pose.

    Returns (frame_for_pose, boosted). Cheap: one colour conversion + CLAHE.
    """
    small = cv2.resize(bgr_frame, (64, 48), interpolation=cv2.INTER_AREA)
    if float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) >= LOW_LIGHT_MEAN:
        return bgr_frame, False
    lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR), True


class ChestMotionSampler:
    """Breathing signal from video: vertical optical flow in a chest patch.

    The patch sits just below the shoulders (between them, ~0.6 shoulder-widths tall).
    Its mean vertical flow per frame, normalised by patch height and summed over time,
    rises and falls with each breath. Farneback on a 48x40 patch costs ~1 ms on CPU.
    """

    PATCH = (48, 40)

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._position = 0.0
        self.last_roi: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._position = 0.0
        self.last_roi = None

    def sample(self, bgr_frame: np.ndarray, landmarks: dict[int, LandmarkPoint]) -> float | None:
        ls, rs = landmarks.get(LEFT_SHOULDER), landmarks.get(RIGHT_SHOULDER)
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        if not (ls and rs and ls.visibility >= 0.5 and rs.visibility >= 0.5):
            self._prev_gray = gray
            self.last_roi = None
            return None
        h, w = gray.shape[:2]
        x_left, x_right = sorted((ls.x * w, rs.x * w))
        sw_px = x_right - x_left
        if sw_px < 12:
            self._prev_gray = gray
            self.last_roi = None
            return None
        top = (ls.y + rs.y) * 0.5 * h + sw_px * 0.05
        x1 = int(max(0, x_left + sw_px * 0.15))
        x2 = int(min(w, x_right - sw_px * 0.15))
        y1 = int(max(0, top))
        y2 = int(min(h, top + sw_px * 0.6))
        if x2 - x1 < 8 or y2 - y1 < 8:
            self._prev_gray = gray
            self.last_roi = None
            return None
        self.last_roi = (x1, y1, x2, y2)
        value: float | None = None
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            prev_patch = cv2.resize(self._prev_gray[y1:y2, x1:x2], self.PATCH, interpolation=cv2.INTER_AREA)
            cur_patch = cv2.resize(gray[y1:y2, x1:x2], self.PATCH, interpolation=cv2.INTER_AREA)
            flow = cv2.calcOpticalFlowFarneback(prev_patch, cur_patch, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            self._position += float(np.median(flow[..., 1])) / self.PATCH[1]
            value = self._position
        self._prev_gray = gray
        return value


def build_sensor_ws_url(ws_url: str, bed_id: str) -> str:
    """Attach role=sensor and bedId query params cleanly to ws_url."""
    parsed = urlparse(ws_url)
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    params["role"] = "sensor"
    params["bedId"] = bed_id
    new_query = urlencode(params)
    return urlunparse(
        (parsed.scheme, parsed.netloc, parsed.path or "/ws/telemetry", parsed.params, new_query, parsed.fragment)
    )


def parse_bed_box(spec: str) -> BedBox:
    """Parse 'x1,y1,x2,y2' normalized coordinates into a BedBox."""
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("--bed-box must be 4 comma-separated floats: x1,y1,x2,y2")
    return BedBox(parts[0], parts[1], parts[2], parts[3]).normalized()


class MediaPipePoseTracker:
    """Thin wrapper around MediaPipe PoseLandmarker Lite (Tasks API, VIDEO mode)."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        resolved = Path(model_path)
        if not resolved.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {resolved}. Download pose_landmarker_lite.task first."
            )
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = 0

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int) -> list[Any] | None:
        """Detect pose landmarks on a BGR OpenCV frame."""
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        return result.pose_landmarks[0]

    def close(self) -> None:
        self._landmarker.close()


class FacialGrimaceEstimator:
    """Lightweight OpenCV edge-energy facial grimace score (0.0-1.0) for webcam_with_mic mode."""

    def __init__(self) -> None:
        self._baseline_energy: float | None = None

    def estimate(
        self,
        bgr_frame: np.ndarray,
        landmarks: dict[int, LandmarkPoint],
        detection_mode: str,
    ) -> float | None:
        if detection_mode != "FACIAL":
            return None
        nose = landmarks.get(NOSE)
        ls = landmarks.get(LEFT_SHOULDER)
        rs = landmarks.get(RIGHT_SHOULDER)
        if not nose or not ls or not rs:
            return 0.0

        h, w = bgr_frame.shape[:2]
        sw_px = max(32.0, abs(ls.x - rs.x) * w)
        box_half_w = int(sw_px * 0.35)
        box_half_h = int(sw_px * 0.32)
        cx = int(nose.x * w)
        cy = int(nose.y * h)

        x0 = max(0, cx - box_half_w)
        x1 = min(w, cx + box_half_w)
        y0 = max(0, cy - box_half_h)
        y1 = min(h, cy + box_half_h)
        if (x1 - x0) < 12 or (y1 - y0) < 12:
            return 0.0

        roi = cv2.cvtColor(bgr_frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
        energy = float(np.mean(np.abs(gx) + np.abs(gy)))

        if self._baseline_energy is None and energy > 4.0:
            self._baseline_energy = energy
            return 0.08
        if self._baseline_energy is None:
            return 0.05

        delta = max(0.0, (energy - self._baseline_energy) / max(8.0, self._baseline_energy * 0.85))
        return round(min(1.0, max(0.05, 0.08 + delta * 0.75)), 3)


class TelemetrySender:
    """Background asyncio WebSocket client with automatic 2s reconnect & Stimulus Check listener."""

    def __init__(
        self,
        ws_url: str,
        bed_id: str,
        reconnect_sec: float = 2.0,
    ) -> None:
        self.url = build_sensor_ws_url(ws_url, bed_id)
        self.bed_id = bed_id
        self.reconnect_sec = reconnect_sec

        self._stop_event = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._thread: threading.Thread | None = None

        self._lock = threading.Lock()
        self.connected: bool = False
        self.active_stimulus: dict[str, Any] | None = None
        self.stimulus_expires_at: float = 0.0
        self.last_error: str | None = None
        self.sent_count: int = 0
        self.received_commands: list[dict[str, Any]] = []

    def start(self) -> None:
        if self._thread is not None:
            return
        ready = threading.Event()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._queue = asyncio.Queue(maxsize=32)
            ready.set()
            try:
                loop.run_until_complete(self._connection_loop())
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, name="VigileTelemetryWS", daemon=True)
        self._thread.start()
        ready.wait(timeout=3.0)

    def send(self, payload: dict[str, Any]) -> None:
        if self._loop is None or self._queue is None or self._stop_event.is_set():
            return

        def _enqueue() -> None:
            assert self._queue is not None
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(payload)

        try:
            self._loop.call_soon_threadsafe(_enqueue)
        except RuntimeError:
            pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def get_active_stimulus(self) -> dict[str, Any] | None:
        with self._lock:
            if self.active_stimulus and time.monotonic() > self.stimulus_expires_at:
                self.active_stimulus = None
            return dict(self.active_stimulus) if self.active_stimulus else None

    async def _connection_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    self.url,
                    ping_interval=20,
                    ping_timeout=20,
                    open_timeout=5,
                ) as ws:
                    with self._lock:
                        self.connected = True
                    print(f"[WS] Connected to {self.url}", flush=True)

                    send_task = asyncio.create_task(self._send_loop(ws))
                    recv_task = asyncio.create_task(self._recv_loop(ws))
                    done, pending = await asyncio.wait(
                        [send_task, recv_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    for task in done:
                        exc = task.exception()
                        if exc is not None and not isinstance(exc, asyncio.CancelledError):
                            raise exc
            except Exception as exc:
                with self._lock:
                    self.connected = False
                    self.last_error = str(exc)
                if not self._stop_event.is_set():
                    print(
                        f"[WS] Disconnected ({exc}); reconnecting in {self.reconnect_sec:.0f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
            finally:
                with self._lock:
                    self.connected = False

            if not self._stop_event.is_set():
                await self._sleep_interruptible(self.reconnect_sec)

    async def _sleep_interruptible(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop_event.is_set() and time.monotonic() < end:
            await asyncio.sleep(min(0.2, max(0.01, end - time.monotonic())))

    async def _send_loop(self, ws: Any) -> None:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                payload = await asyncio.wait_for(self._queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            await ws.send(json.dumps(payload))
            with self._lock:
                self.sent_count += 1

    async def _recv_loop(self, ws: Any) -> None:
        async for raw in ws:
            if self._stop_event.is_set():
                break
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            if msg.get("type") == "error":
                err = str(msg.get("error", "Unknown pipeline error"))
                with self._lock:
                    self.last_error = err
                print(f"[PIPELINE ERROR] {err}", file=sys.stderr, flush=True)
            elif msg.get("command") == "START_STIMULUS_CHECK":
                window_sec = float(msg.get("window_sec") or 8.0)
                with self._lock:
                    self.active_stimulus = msg
                    self.stimulus_expires_at = time.monotonic() + window_sec
                    self.received_commands.append(msg)
                print(
                    f"[STIMULUS CHECK] bed={msg.get('bed_id', self.bed_id)} "
                    f"lang={msg.get('language', 'en')} ({window_sec:.0f}s): {msg.get('prompt_text', '')}",
                    flush=True,
                )


class InteractiveBedDrawer:
    """OpenCV mouse-drag callback to reposition the bed bounding box on screen."""

    def __init__(self, engine: VisionAnomalyEngine) -> None:
        self.engine = engine
        self.dragging = False
        self.start_px: tuple[int, int] | None = None
        self.curr_px: tuple[int, int] | None = None
        self.frame_shape: tuple[int, int] = (480, 640)

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        h, w = self.frame_shape
        if w <= 0 or h <= 0:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start_px = (x, y)
            self.curr_px = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.curr_px = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self.curr_px = (x, y)
            if self.start_px is not None:
                x1, y1 = self.start_px
                x2, y2 = x, y
                if abs(x2 - x1) >= 20 and abs(y2 - y1) >= 20:
                    self.engine.set_bed_box(
                        BedBox(x1 / w, y1 / h, x2 / w, y2 / h).normalized()
                    )
            self.start_px = None
            self.curr_px = None


def render_frame(
    bgr_frame: np.ndarray,
    landmarks: dict[int, LandmarkPoint],
    telemetry: TelemetryFrame,
    bed_box: BedBox,
    *,
    skeleton_only: bool,
    fps: float,
    ms_per_frame: float,
    ws_connected: bool,
    stimulus_banner: dict[str, Any] | None,
    drag_rect: tuple[tuple[int, int], tuple[int, int]] | None,
    low_light: bool = False,
    chest_roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Draw bed box, upper-body skeleton, and live clinical HUD onto frame."""
    h, w = bgr_frame.shape[:2]
    canvas = np.zeros_like(bgr_frame) if skeleton_only else bgr_frame.copy()

    # Bed bounding box
    bx1, by1 = int(bed_box.x1 * w), int(bed_box.y1 * h)
    bx2, by2 = int(bed_box.x2 * w), int(bed_box.y2 * h)
    box_color = (60, 200, 90) if telemetry.in_bed_zone else (40, 90, 255)
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_color, 2)
    cv2.putText(
        canvas,
        "BED ZONE (drag mouse to resize, 'b' reset)",
        (bx1 + 6, max(18, by1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        box_color,
        1,
        cv2.LINE_AA,
    )

    if drag_rect is not None:
        cv2.rectangle(canvas, drag_rect[0], drag_rect[1], (255, 220, 80), 2)

    # Upper-body skeleton
    if telemetry.status == "OK" and landmarks:
        for a_idx, b_idx in UPPER_BODY_CONNECTIONS:
            pa = landmarks.get(a_idx)
            pb = landmarks.get(b_idx)
            if pa and pb and pa.visibility >= 0.4 and pb.visibility >= 0.4:
                cv2.line(
                    canvas,
                    (int(pa.x * w), int(pa.y * h)),
                    (int(pb.x * w), int(pb.y * h)),
                    (230, 195, 70),
                    2,
                    cv2.LINE_AA,
                )

        for a_idx, b_idx in KNEE_CONNECTIONS:
            pa, pb = landmarks.get(a_idx), landmarks.get(b_idx)
            if pa and pb and pa.visibility >= 0.5 and pb.visibility >= 0.5:
                cv2.line(canvas, (int(pa.x * w), int(pa.y * h)), (int(pb.x * w), int(pb.y * h)),
                         (180, 150, 60), 2, cv2.LINE_AA)
        if chest_roi is not None:
            cv2.rectangle(canvas, chest_roi[:2], chest_roi[2:], (200, 120, 255), 1)

        for idx in UPPER_BODY_INDICES:
            pt = landmarks.get(idx)
            if pt and pt.visibility >= 0.4:
                color = (0, 255, 170) if pt.visibility >= 0.65 else (0, 165, 255)
                cv2.circle(canvas, (int(pt.x * w), int(pt.y * h)), 4, color, -1, cv2.LINE_AA)

        if telemetry.shoulder_midpoint is not None:
            mx = int(telemetry.shoulder_midpoint[0] * w)
            my = int(telemetry.shoulder_midpoint[1] * h)
            cv2.circle(canvas, (mx, my), 7, (255, 90, 220), -1, cv2.LINE_AA)

    # Top status HUD bar
    cv2.rectangle(canvas, (0, 0), (w, 92), (18, 22, 30), -1)
    tier_color = (
        (60, 220, 120)
        if telemetry.anomaly_type == "NORMAL" and telemetry.posture_anomaly == "NORMAL"
        else (40, 165, 255)
        if telemetry.anomaly_type == "SILENT_SLUMP" or telemetry.posture_anomaly == "RESTRICTED_GUARDING"
        else (40, 70, 255)
    )
    ws_text = "WS:ON" if ws_connected else "WS:RETRY"
    ws_color = (70, 230, 130) if ws_connected else (60, 140, 255)

    line1 = (
        f"EVENT:{telemetry.anomaly_type} | POSTURE:{telemetry.posture_anomaly} | "
        f"MODE:{telemetry.detection_mode} | {telemetry.status}"
    )
    line2 = (
        f"FPS:{fps:.1f} ({ms_per_frame:.1f}ms) | vel:{telemetry.movement_velocity:.2f} "
        f"z:{telemetry.velocity_z_score:.2f} drop:{telemetry.vertical_drop:.2f} "
        f"still:{telemetry.stillness_sec:.1f}s dur:{telemetry.duration_sec:.1f}s"
    )
    cv2.putText(canvas, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, tier_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, ws_text, (w - 105, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ws_color, 2, cv2.LINE_AA)
    if telemetry.respiration_bpm is not None:
        breath_text = f"BREATH ~{telemetry.respiration_bpm:.0f}/min ({telemetry.breathing_confidence:.0%})"
        breath_color = (120, 230, 160)
    elif telemetry.breathing_detected is False:
        breath_text = "BREATH: no motion seen (check)"
        breath_color = (60, 120, 255)
    else:
        breath_text = "BREATH: measuring (hold still)"
        breath_color = (160, 170, 190)
    conf_text = f"conf {telemetry.event_confidence:.0%}" if telemetry.event_confidence is not None else ""
    torso_text = f"torso {telemetry.torso_angle_deg:.0f}deg" if telemetry.torso_angle_deg is not None else "torso ?"
    cv2.putText(canvas, breath_text, (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, breath_color, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{torso_text}  {conf_text}  {'LOW-LIGHT BOOST' if low_light else ''}",
        (260, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 205, 215),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Keys: [s]keleton [m]ode [c]ustom [b]ed-reset [q]uit",
        (10, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (150, 160, 180),
        1,
        cv2.LINE_AA,
    )

    alert_labels = {
        "BED_FALL": ("BED FALL", (30, 30, 220)),
        "BED_EXIT_ATTEMPT": ("BED EXIT ATTEMPT - GO TO BEDSIDE", (0, 140, 255)),
        "AGITATION": ("AGITATION", (30, 60, 220)),
        "SILENT_SLUMP": ("SILENT SLUMP - CHECKING PATIENT", (0, 170, 230)),
    }
    if telemetry.anomaly_type in alert_labels and stimulus_banner is None:
        label, color = alert_labels[telemetry.anomaly_type]
        cv2.rectangle(canvas, (10, h - 54), (w - 10, h - 10), color, -1)
        cv2.putText(canvas, f"{label}  {conf_text}", (18, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 2, cv2.LINE_AA)

    if stimulus_banner is not None:
        cv2.rectangle(canvas, (10, h - 54), (w - 10, h - 10), (20, 110, 235), -1)
        prompt = str(stimulus_banner.get("prompt_text", "Stimulus Check active..."))
        cv2.putText(
            canvas,
            f"STIMULUS CHECK: {prompt[:68]}",
            (18, h - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def replay_jsonl(
    replay_path: Path,
    sender: TelemetrySender,
    *,
    speed: float = 1.0,
    loop_forever: bool = False,
) -> int:
    """Replay recorded JSONL readings over WebSocket at recorded cadence."""
    if not replay_path.exists():
        print(f"Error: replay file not found: {replay_path}", file=sys.stderr)
        return 1

    entries: list[dict[str, Any]] = []
    with replay_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(f"Skipping invalid JSONL line {line_no}: {exc}", file=sys.stderr)
                continue
            if isinstance(item, dict):
                entries.append(item)

    if not entries:
        print("Error: replay file contained 0 valid records.", file=sys.stderr)
        return 1

    print(f"[REPLAY] Loaded {len(entries)} records from {replay_path} (speed={speed}x)", flush=True)
    speed = max(0.1, speed)

    try:
        while True:
            for item in entries:
                dt_sec = float(item.get("_dt_sec", 0.33))
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
                sender.send(payload)
                time.sleep(max(0.02, dt_sec / speed))
            if not loop_forever:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Flush final frames briefly
        time.sleep(0.3)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vigile Edge Vision Monitor (MediaPipe + OpenCV)")
    parser.add_argument("--camera", default="0", help="Camera index (default 0) or video file path.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to pose_landmarker_lite.task.")
    parser.add_argument("--ws-url", default="ws://localhost:8000/ws/telemetry", help="Pipeline WebSocket URL.")
    parser.add_argument("--bed-id", default="BED-04", help="Bed identifier (default BED-04).")
    parser.add_argument("--rate", type=float, default=3.0, help="Telemetry emit rate in Hz (default 3.0; 2-5 Hz).")
    parser.add_argument(
        "--camera-mode",
        choices=["cctv_vision_only", "webcam_with_mic"],
        default="cctv_vision_only",
        help="Camera mode reported in pipeline payload.",
    )
    parser.add_argument(
        "--payload-format",
        choices=["pipeline", "vision"],
        default="pipeline",
        help="'pipeline' sends PIPELINE_CONTRACT V2 + vision metadata; 'vision' sends strict vision-only JSON.",
    )
    parser.add_argument(
        "--bed-box",
        default="0.15,0.20,0.85,0.88",
        help="Initial normalized bed box x1,y1,x2,y2 (default 0.15,0.20,0.85,0.88).",
    )
    parser.add_argument("--width", type=int, default=640, help="Initial capture width (default 640).")
    parser.add_argument("--height", type=int, default=480, help="Initial capture height (default 480).")
    parser.add_argument("--skeleton-only", action="store_true", help="Render skeleton on black background.")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV preview window.")
    parser.add_argument("--record", default=None, help="Record emitted readings to a JSONL file.")
    parser.add_argument("--replay", default=None, help="Replay readings from a recorded JSONL file.")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default 1.0).")
    parser.add_argument("--loop", action="store_true", help="Loop replay continuously.")
    parser.add_argument(
        "--slump-on-stillness",
        action="store_true",
        help="Treat ANY 10 s of stillness in bed as SILENT_SLUMP (no head drop needed). "
        "Easier to demo; off by default to match the spec.",
    )
    parser.add_argument("--no-exit-warning", action="store_true", help="Disable the BED_EXIT_ATTEMPT early warning.")
    parser.add_argument("--no-breathing", action="store_true", help="Disable the chest-motion breathing estimate.")
    parser.add_argument("--no-low-light-boost", action="store_true", help="Disable automatic dim-light enhancement.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bed_box = parse_bed_box(args.bed_box)
    emit_interval = 1.0 / max(1.0, min(10.0, args.rate))

    sender = TelemetrySender(ws_url=args.ws_url, bed_id=args.bed_id, reconnect_sec=2.0)
    sender.start()

    try:
        if args.replay:
            return replay_jsonl(
                Path(args.replay),
                sender,
                speed=args.speed,
                loop_forever=args.loop,
            )

        cam_source: int | str = int(args.camera) if str(args.camera).isdigit() else args.camera
        cap = cv2.VideoCapture(cam_source)
        if not cap.isOpened():
            print(f"Error: unable to open camera/video source: {args.camera}", file=sys.stderr)
            return 1

        res_index = 0
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(args.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(args.height))

        tracker = MediaPipePoseTracker(args.model)
        engine = VisionAnomalyEngine(
            bed_box=bed_box,
            config=EngineConfig(
                camera_mode=args.camera_mode,
                stillness_in_bed_triggers_slump=args.slump_on_stillness,
                exit_warning=not args.no_exit_warning,
                breathing=not args.no_breathing,
            ),
        )
        grimace_estimator = FacialGrimaceEstimator()
        drawer = InteractiveBedDrawer(engine)
        chest_sampler = ChestMotionSampler()
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        low_light = False

        record_fh = Path(args.record).open("w", encoding="utf-8") if args.record else None
        skeleton_only = args.skeleton_only

        win_name = f"Vigile Edge Vision [{args.bed_id}]"
        if not args.headless:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(win_name, drawer.on_mouse)

        fps_times: deque[float] = deque(maxlen=30)
        low_fps_streak = 0
        last_emit_ts = 0.0
        prev_record_ts = time.monotonic()

        try:
            while True:
                loop_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if isinstance(cam_source, str) and args.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                now_wall = time.time()
                now_mono = time.monotonic()
                ts_ms = int(now_mono * 1000)

                pose_frame = frame
                if not args.no_low_light_boost:
                    pose_frame, low_light = enhance_low_light(frame, clahe)
                raw_landmarks = tracker.detect(pose_frame, ts_ms)
                landmark_map = extract_landmark_map(raw_landmarks)
                breathing_sample = None if args.no_breathing else chest_sampler.sample(pose_frame, landmark_map)

                facial_grimace: float | None = None
                if args.camera_mode == "webcam_with_mic" and landmark_map:
                    # Compute provisional shoulder width to estimate facial grimace when close
                    ls = landmark_map.get(LEFT_SHOULDER)
                    rs = landmark_map.get(RIGHT_SHOULDER)
                    if ls and rs and ((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2) ** 0.5 >= engine.config.facial_shoulder_threshold:
                        facial_grimace = grimace_estimator.estimate(frame, landmark_map, "FACIAL")

                telemetry = engine.process(
                    raw_landmarks,
                    now_wall,
                    facial_grimace=facial_grimace,
                    bed_id=args.bed_id,
                    breathing_sample=breathing_sample,
                )

                # Emit telemetry 2-5 times/sec
                if (now_mono - last_emit_ts) >= emit_interval:
                    last_emit_ts = now_mono
                    payload = (
                        telemetry.to_vision_payload()
                        if args.payload_format == "vision"
                        else telemetry.to_pipeline_payload()
                    )
                    sender.send(payload)

                    if record_fh is not None:
                        dt_rec = round(max(0.02, now_mono - prev_record_ts), 3)
                        prev_record_ts = now_mono
                        record_fh.write(json.dumps({"_dt_sec": dt_rec, "payload": payload}) + "\n")
                        record_fh.flush()

                # FPS & adaptive resolution check (>= 10 FPS target)
                frame_ms = (time.perf_counter() - loop_start) * 1000.0
                fps_times.append(now_mono)
                fps = (
                    (len(fps_times) - 1) / max(1e-4, fps_times[-1] - fps_times[0])
                    if len(fps_times) >= 2
                    else 0.0
                )

                if len(fps_times) >= 20 and fps < 10.0:
                    low_fps_streak += 1
                    if low_fps_streak >= 25 and res_index + 1 < len(RESOLUTION_LADDER):
                        res_index += 1
                        new_w, new_h = RESOLUTION_LADDER[res_index]
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(new_w))
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(new_h))
                        low_fps_streak = 0
                        print(f"[PERF] FPS={fps:.1f} < 10; lowering resolution to {new_w}x{new_h}", flush=True)
                else:
                    low_fps_streak = 0

                if not args.headless:
                    drawer.frame_shape = frame.shape[:2]
                    drag_rect = (
                        (drawer.start_px, drawer.curr_px)
                        if drawer.dragging and drawer.start_px and drawer.curr_px
                        else None
                    )
                    rendered = render_frame(
                        pose_frame,
                        landmark_map,
                        telemetry,
                        engine.bed_box,
                        skeleton_only=skeleton_only,
                        fps=fps,
                        ms_per_frame=frame_ms,
                        ws_connected=sender.connected,
                        stimulus_banner=sender.get_active_stimulus(),
                        drag_rect=drag_rect,
                        low_light=low_light,
                        chest_roi=chest_sampler.last_roi,
                    )
                    cv2.imshow(win_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        skeleton_only = not skeleton_only
                    elif key == ord("b"):
                        engine.set_bed_box(parse_bed_box(args.bed_box))
                    elif key == ord("m"):
                        engine.config.camera_mode = (
                            "webcam_with_mic"
                            if engine.config.camera_mode == "cctv_vision_only"
                            else "cctv_vision_only"
                        )
                    elif key == ord("c"):
                        engine.config.custom_landmark_mode = not engine.config.custom_landmark_mode
        finally:
            if record_fh is not None:
                record_fh.close()
            tracker.close()
            cap.release()
            if not args.headless:
                cv2.destroyAllWindows()
    finally:
        sender.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
