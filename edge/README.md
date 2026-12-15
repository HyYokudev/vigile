# Vigile Edge Vision Sensing (`edge/`)

Python vision-only patient anomaly engine and live WebSocket sensor client built with **OpenCV** and **MediaPipe Pose Landmarker Lite** (`edge/models/pose_landmarker_lite.task` bundled offline).

## Setup

```bash
pip install -r edge/requirements.txt
```

## Run Live Monitoring

Start the Vigile pipeline server (`npm run dev` on branch `feat/pipeline`), then run:

```bash
python edge/edge_monitor.py
```

### Key CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | Webcam index (`0`, `1`, ...) or video file path |
| `--ws-url` | `ws://localhost:8000/ws/telemetry` | Pipeline WebSocket endpoint (`?role=sensor&bedId=...` appended automatically) |
| `--bed-id` | `BED-04` | Target bed identifier |
| `--rate` | `3.0` | Telemetry emit frequency in Hz (`2–5 Hz` recommended) |
| `--camera-mode` | `cctv_vision_only` | `cctv_vision_only` or `webcam_with_mic` |
| `--payload-format` | `pipeline` | `pipeline` (PIPELINE_CONTRACT V2 + vision metadata) or `vision` (strict vision-only JSON with `null` `grimace_score` when not `FACIAL`) |
| `--bed-box` | `0.15,0.20,0.85,0.88` | Initial normalized bed bounding box (`x1,y1,x2,y2`) |
| `--skeleton-only` | `false` | Render privacy-preserving dots & lines on black background |
| `--record <file.jsonl>` | — | Record emitted readings with timestamps for reliable stage replay |
| `--replay <file.jsonl>` | — | Replay recorded JSONL readings over WebSocket without webcam |

| `--no-exit-warning` | off | Disable the BED_EXIT_ATTEMPT early warning |
| `--no-breathing` | off | Disable the chest-motion breathing estimate |
| `--no-low-light-boost` | off | Disable automatic dim-room enhancement |
| `--slump-on-stillness` | off | Any 10 s of stillness in bed = SILENT_SLUMP (no head drop needed; easier demo) |

### What the engine detects (v2)

| Label | How |
|---|---|
| `BED_FALL` | Drop > 0.25 body-scaled, outside the bed box, then 5 s still; **or** torso lying flat outside the bed (hips visible) and still; **or** pose lost right after a drop (fell behind the bed) |
| `BED_EXIT_ATTEMPT` | Upright at the bed edge, or a knee already past it, for 1 s. Fires **before** the fall |
| `SILENT_SLUMP` | Head drops towards the shoulders, then 10 s still in bed (also under a blanket) |
| `AGITATION` | Movement > 0.75 for 8 s; `duration_sec` counts from the first thrash |
| `RESTRICTED_GUARDING` (posture) | Arms held tight to the body, little movement (possible pain) |

Also sent: `respiration_bpm` + `breathing_confidence` (optical flow on a chest patch while still),
`event_confidence` (0-1) and `posture_anomaly`. Motion and drop thresholds scale with shoulder
width, so the same settings work for a close webcam and a far ceiling CCTV.

### Interactive Window Controls
- **Mouse Drag**: Draw a new Bed Zone bounding box directly on the preview window.
- **`b`**: Reset Bed Zone to `--bed-box` default.
- **`s`**: Toggle Skeleton-Only privacy view (black background).
- **`m`**: Toggle `cctv_vision_only` / `webcam_with_mic`.
- **`c`**: Toggle `CUSTOM_LANDMARK` detection mode override.
- **`q` / `Esc`**: Quit cleanly.

## Tests

```bash
python -m unittest discover -s edge -v
```
