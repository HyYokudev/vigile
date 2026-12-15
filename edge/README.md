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
