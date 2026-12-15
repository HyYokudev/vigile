# Vigile Care (NeuroPulse)

**Privacy-first, offline-capable clinical monitoring for non-verbal ICU, post-stroke, and dementia patients.**

Vigile monitors hospital beds using standard webcams, mobile devices, or existing CCTV streams—combining on-device **MediaPipe** computer vision, **contactless optical-flow respiration**, and an **Active Stimulus Check** that distinguishes *normal sleep* from *silent collapse* before alerting nurses.

> **Clinical Prototype Notice:** Vigile Care is a software monitoring prototype with PAINAD-informed scoring and is not a certified medical device. All alerts are designed to augment—not replace—qualified clinical judgment and hospital-grade patient monitors.

---

## Why Vigile?

Most vision-based ward monitors only trigger on motion or falls, creating high false-alarm rates at night while missing silent unresponsiveness. Vigile addresses both problems with a deterministic, privacy-first pipeline:

1. **Sleep vs. Unresponsive Differentiation (Active Stimulus Check):** When a patient goes abnormally still (`SILENT_SLUMP`) outside bedtime hours, Vigile speaks directly to the patient in **English, Hindi, or Tamil** (*"Can you hear me? Please move your hand"*) and watches for a physical response (8 s server pipeline window / 12 s browser window). If the patient responds, the event resolves silently as `LOW`; if there is no response, it immediately escalates to `CRITICAL`.
2. **Bedtime Mode & Alarm Funnel:** Configurable night hours (default `22:00–06:00`, with manual override) suppress daytime-only `SILENT_SLUMP` checks while keeping `BED_FALL` and `AGITATION` alerts always active. An integrated **Alarm Funnel** tracks raw events → Bedtime suppressions → Stimulus Checks → resolved responses → nurse escalations and median nurse acknowledgment time.
3. **Local-First Triage & Zero-Latency Emergency Alarms:** All four triage tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) are decided locally by deterministic clinical rules—cloud API latency or outages never delay a critical alarm.
4. **Privacy by Design:** Raw video and audio stay on-device (browser or local edge node) with optional skeleton-only preview mode. The only optional frame transmission is a small (`< 64 KB`) still image sent to `/api/vision/assess` for second-opinion context, which is never stored on disk.

---

## System Architecture & Multi-Layer Fallback Pipeline

```mermaid
flowchart TD
    subgraph SENSING["1. On-Device & Edge Sensing (Zero Raw Video Cloud Storage)"]
        B["Browser Sensor Node<br/>MediaPipe Face Landmarker + Pose Lite<br/>Adaptive Room Baseline & Audio Pitch"]
        P["Python Edge Engine (edge/)<br/>MediaPipe Pose Lite + CLAHE Low-Light<br/>Contactless FFT Respiration (6-40 BPM)"]
        C["Universal CCTV Ingestor<br/>FFmpeg (RTSP/RTSPS/HTTP/HLS; ffmpeg-static in Electron)<br/>MJPEG + 16 kHz PCM Audio"]
        M["Mobile Camera Node (PWA / Android APK)<br/>QR Pairing + Optional Cloudflare Tunnel"]
    end

    subgraph PIPELINE["2. Deterministic Local Triage & Pipeline Engine (server/)"]
        HUB["Real-Time Ingestion<br/>/ws/telemetry (ports 3000 & 8000) | /ws/feed | HTTP"]
        RULES["Local Clinical Rules & Adaptive Thresholds<br/>Bedtime Mode | Active Stimulus Check (8s / 12s)<br/>Alarm Funnel & Deduplication"]
        ADAPT["Optional Custom PAINAD Classifier<br/>POST /api/adaption/classify -> Local Rules Fallback"]
    end

    subgraph AI["3. Multi-Layer AI Enrichment Fallback Chain"]
        GEM["Google Gemini (@google/genai)<br/>Triage/SBAR: gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.5-flash-lite<br/>Vision 2nd Opinion: gemini-3.5-flash-lite -> gemini-3.8-flash -> gemini-2.5-flash"]
        GM4["Gemma 4 via Adaption Labs<br/>Responses API (gemma-4-26b-a4b-it / gemma-4-31b-it)<br/>Text Triage, SBAR & Multimodal Vision Fallback"]
        LOC["Deterministic Local Template<br/>100% Offline Clinical Wording & SBAR Fallback"]
        GEM -->|timeout / 429 / offline| GM4
        GM4 -->|unavailable / offline| LOC
    end

    subgraph ALERTS["4. Voice, Siren & Clinical Dashboard Outputs"]
        VOICE["Voice Chain<br/>26 Offline ElevenLabs MP3s (EN/HI/TA)<br/>-> Live ElevenLabs TTS (eleven_multilingual_v2 + Disk Cache)<br/>-> Browser Web Speech API"]
        SIREN["Zero-Latency Sirens<br/>Browser Web Audio API<br/>+ Server OS Speaker WAV Siren (Win/macOS/Linux)"]
        UI["Nurse Monitor Dashboard<br/>Web App / PWA / Electron Portable EXE / Android APK"]
    end

    B & P & C & M --> HUB --> RULES
    RULES --> ADAPT
    RULES --> GEM
    RULES --> SIREN
    RULES --> VOICE
    LOC & VOICE & SIREN --> UI
```

### Deterministic Local Alert Rules

Triage tiers are computed locally in [`server/pipelineEngine.ts`](server/pipelineEngine.ts) and [`src/services/triageService.ts`](src/services/triageService.ts) (see [`PIPELINE_CONTRACT.txt`](PIPELINE_CONTRACT.txt)):

| Trigger / Signal | Tier | Action |
|---|---|---|
| `BED_FALL` | `CRITICAL` | Instant siren (browser + host OS speakers) & voice alert |
| `UNRESPONSIVE` / Stimulus Check `NO_RESPONSE` | `CRITICAL` | Instant siren & critical nurse alert |
| `movement_velocity > 0.85` for `>= 10 s` | `CRITICAL` | Instant siren & voice alert (works without microphone) |
| `AGITATION` | `HIGH` | PAINAD-informed nurse alert & voice readout |
| `BED_EXIT_ATTEMPT` | `HIGH` | Early warning (*before* a fall occurs) |
| `RESTRICTED_GUARDING` posture for `>= 10 s` | `MEDIUM` | Possible pain guarding alert + AI second opinion |
| `SILENT_SLUMP` (daytime) | Check → `LOW` or `CRITICAL` | Triggers multilingual Active Stimulus Check |
| `SILENT_SLUMP` (Bedtime Mode active) | `LOW` | Logged quietly as normal sleep (`SUPPRESSED_BEDTIME`) |
| Vision second opinion (`/api/vision/assess`) | Floor raise only | Never triggers `CRITICAL` alone; 2 consecutive confirmed frames raise floor (`moderate` → `MEDIUM`, `severe`/`critical` → `HIGH`) or start an early Stimulus Check |

---

## Complete Technology Stack

### 1. AI, Triage & Clinical Intelligence

| Technology | Role & Implementation Details |
|---|---|
| **Google Gemini** (`@google/genai` `^3.9.0`) | Server-side clinical triage wording, PAINAD-informed 0–10 scoring, SBAR shift handover notes (`server/geminiTriage.ts`), and optional bedside still-frame second opinion (`server/visionAssess.ts`). Uses structured JSON `responseSchema`, 8 s timeout (7 s vision), and 60 s cooldown on HTTP `429`.<br>**Triage & SBAR chain:** `GEMINI_MODEL` (default `gemini-4-hydrogen` with `ThinkingLevel.LOW`) → `gemini-3.8-flash` → `gemini-3.5-flash-lite`.<br>**Vision chain:** `VISION_MODEL` (default `gemini-3.5-flash-lite`) → `gemini-3.8-flash` → `gemini-2.5-flash`. |
| **Adaption Labs — Gemma 4 Fallback** (`server/gemmaFallback.ts`) | OpenAI-compatible Responses API fallback (`ADAPTION_RESPONSES_URL`, default `https://api.prod.adaptionlabs.ai/api/v1/responses`) for both text triage/SBAR (12 s timeout) and multimodal vision frames via `input_image` (9 s timeout). Default model `GEMMA_MODEL=gemma-4-26b-a4b-it` (optional `gemma-4-31b-it`); disable with `GEMMA_FALLBACK=off`. |
| **Adaption Labs — Custom PAINAD Classifier & Training** (`train_adaption.py`, `POST /api/adaption/classify`) | Proxies 4-field telemetry to a custom trained model (`ADAPTION_MODEL_ID`, 3.5 s timeout, `temperature: 0`, `store: false`) with silent fallback to deterministic local rules. `train_adaption.py` (`adaption>=0.21.0`, `python-dotenv>=1.0.0`) runs `client.datasets.invent(...)` (default 1,000 synthetic PAINAD rows) followed by `client.autoscientist.create(..., training_method="instruction")`. Supports `--dry-run`, `--estimate`, `--rows`, `--dataset-id`, and `--wait`. |
| **Bundled Clinical Datasets** (`models/`, `scripts/generate_vision_dataset.py`) | Includes `vigile-painad-dataset-8c0d562e.jsonl` and a deterministic 1,000-row balanced vision-only triage dataset (`vision_triage_dataset.jsonl`, `.csv`, and `vision_triage_dataset_adaption.jsonl`; see [`VISION_DATASET_NOTE.md`](VISION_DATASET_NOTE.md)). |
| **Offline Deterministic Templates** | Built-in clinical alert & SBAR templates guarantee readable output when both Gemini and Adaption Labs are unavailable or `PIPELINE_GEMINI=off`. |

### 2. Voice, Multilingual Prompts & Offline Alarms

| Technology | Role & Implementation Details |
|---|---|
| **ElevenLabs Live TTS** (`server/voiceCache.ts`, `src/services/voiceService.ts`) | Streams natural clinical speech via `POST https://api.elevenlabs.io/v1/text-to-speech/:voiceId` using model `eleven_multilingual_v2` (default voice ID `QCzL5yD6UcwZgNMhRj6G`, overridable via `ELEVENLABS_VOICE_ID`; `stability: 0.42`, `similarity_boost: 0.8`, `style: 0.3`, `use_speaker_boost: true`, 8 s timeout). Responses are SHA-1 disk-cached as `.mp3` files in `.vigile-data/voice-cache` (or `VIGILE_DATA_DIR/pipeline/voice-cache`) and can be pre-cached offline via `POST /api/voice/prewarm`. |
| **Offline Pre-Recorded Voice Bank** (`public/voice/`, `src/services/voiceBank.ts`) | **26 bundled MP3 clips** recorded with ElevenLabs `eleven_v4` that work with zero internet or API key:<br>• **12 multilingual patient prompts** across **English (`en`)**, **Hindi (`hi`)**, and **Tamil (`ta`)**: `calibrate`, `pain`, `stimulus`, `responded` (`{phrase}-{en,hi,ta}.mp3`)<br>• **8 nurse alerts**: `alert-{unresponsive-critical,fall-critical,agitation-critical,generic-critical,agitation-high,exit-high,pain-high,generic-high}.mp3`<br>• **6 bed prefixes**: `bed-1.mp3` through `bed-6.mp3` (server strips ID3v2 headers to join `bed-N.mp3` + `alert-*.mp3` seamlessly). |
| **Browser Web Speech API Fallback** | Automatic `window.speechSynthesis` fallback prioritizing natural/neural `en-IN`, `hi-IN`, and `ta-IN` voices when offline clips or ElevenLabs are unavailable. |
| **Zero-Latency Dual Sirens** (`server/localSiren.ts`, `src/services/voiceService.ts`) | **Browser:** Web Audio API `CriticalAlarmSynthesizer` (880 / 1046.5 / 880 Hz medical cadence).<br>**Server OS Speakers:** Synthesizes mono 16-bit 22,050 Hz PCM WAV (`vigile-siren.wav`) and plays directly on host hardware (`powershell.exe` `System.Media.SoundPlayer` on Windows, `afplay` on macOS, `aplay` on Linux) on every `CRITICAL` event—even if the browser tab is muted or closed (disable via `LOCAL_SIREN=off`). |

### 3. Computer Vision & Edge Sensing

| Technology | Role & Implementation Details |
|---|---|
| **Browser MediaPipe** (`@mediapipe/tasks-vision` `^1.4.0`) | 100% local WASM runtime (`public/mediapipe/wasm/`, copied automatically from `node_modules` by `scripts/copy-mediapipe-wasm.mjs`) and bundled `.task` models—zero CDN dependency:<br>• **Face Landmarker** (`public/models/face_landmarker.task`, `src/services/faceLandmarker.ts`, `src/services/faceMetrics.ts`): GPU with CPU fallback, 478 facial landmarks + ARKit blendshapes + 4×4 head-pose matrix. Computes **PSPI-aligned facial pain units** (AU4 brow lowerer, AU6/7 cheek/lid, AU9/10 nose/lip, AU20 mouth stretch, AU43 squeezed eyes), 3 s personal neutral calibration + population baseline, scale-free identity signature, yaw/pitch gating, talking suppression, and edge-energy grimace fallback.<br>• **Pose Landmarker Lite** (`public/models/pose_landmarker_lite.task`, `src/services/poseLandmarker.ts`, `src/services/poseMetrics.ts`): 33 landmarks, torso-angle upright/lying detection, torso-relative limb motion, sudden shoulder drop + 3 s fall confirmation. |
| **Responsiveness & Adaptive Baselines** (`src/services/responsiveness.ts`, `src/services/mediaTelemetryService.ts`) | Tracks blinks, eye-opening, 25 facial expression blendshapes, and torso-relative pose motion for silent emergencies. Includes 90 s percentile adaptive room-noise compensation (ignores ceiling fans, lighting drift, and door slams without masking sustained agitation) plus Web Audio autocorrelation pitch estimation (80–950 Hz). |
| **Python Edge Vision Engine** (`edge/`) | `mediapipe>=0.10.20`, `opencv-python>=4.10.0`, `websockets>=13.0`, `numpy>=1.26.0`. Uses bundled `edge/models/pose_landmarker_lite.task`, OpenCV CLAHE low-light enhancement, interactive bed-zone bounding box, skeleton-only privacy view, and `--record` / `--replay` JSONL playback. Detects `BED_FALL`, `BED_EXIT_ATTEMPT`, `SILENT_SLUMP`, `AGITATION`, and `RESTRICTED_GUARDING`. |
| **Contactless FFT Respiration** (`edge/respiration.py`) | Farneback optical flow on a 48×40 chest patch below the shoulders → 20 s stillness buffer → 10 Hz resampling, linear detrending, Hann window, and zero-padded FFT (6–40 BPM) emitting `respiration_bpm`, `breathing_confidence`, and `breathing_detected`. |
| **Universal CCTV Ingestion** (`server/cctvIngestor.ts`) | `FFmpeg` + `jpeg-js` `^0.4.4` (standalone Node resolves `FFMPEG_PATH` or `ffmpeg` on `PATH`; Electron bundles `ffmpeg-static` `^5.3.0` and wires it into `FFMPEG_PATH` in `electron/main.cjs`). Ingests `rtsp://`, `rtsps://` (TCP/UDP), `http://`, `https://`, and HLS `.m3u8` streams; decodes 160×120 @ 4 fps MJPEG video + 16 kHz s16le mono PCM audio while scrubbing credentials from logs and UI. |

### 4. Frontend, Backend & Real-Time Infrastructure

| Layer | Technologies & Versions |
|---|---|
| **Frontend & UI** | React `^19.0.1`, React DOM `^19.0.1`, TypeScript `^7.0.2`, Vite `^8.3.0` (`@vitejs/plugin-react` `^6.1.1`), Tailwind CSS `^4.3.3` (`@tailwindcss/vite`, `autoprefixer` `^10.4.21`), Lucide React `^0.546.0`, Motion `^12.23.24`, custom SVG `DiscomfortTimelineChart`, Plus Jakarta Sans & IBM Plex Mono typography, dual modes (`monitor` dashboard + `camera` mobile camera node). |
| **Progressive Web App (PWA)** | `public/manifest.webmanifest` + `public/sw.js` service worker for installable offline shell caching. |
| **Backend Server** | Node.js ESM (`tsx` `^4.21.0` dev runner, `esbuild` `^0.28.0` server bundler → `dist-server/server.mjs` targeting `node20`), Express `^4.21.2`, `cors` `^2.8.6`, `dotenv` `^17.2.3`. |
| **Real-Time Streams** | WebSockets (`ws` `^8.23.2`): `/ws/telemetry` (`server/telemetryHub.ts`) served on both main `PORT` (default `3000`) and spec `TELEMETRY_PORT` (default `8000`, `role=sensor\|viewer\|both`), plus `/ws/feed` (`server/liveRelay.ts`) for live camera/CCTV JPEG frames & telemetry. Server-Sent Events (`GET /api/edge/stream`, up to 25 clients) + HTTP snapshot/MJPEG endpoints. |
| **Pairing, QR & Remote Tunnel** | 8-character pairing token (`.vigile-token` or `VIGILE_PAIR_TOKEN`, timing-safe verification via `x-vigile-token`, `Authorization: Bearer`, or `?token=`; local loopback open), QR code generation (`qrcode` `^1.5.4`), and optional Cloudflare Quick Tunnel (`cloudflared` / `CLOUDFLARED_PATH`) or manual HTTPS public URL (`server/tunnelManager.ts`). |

### 5. Desktop, Mobile Packaging & Testing

| Layer | Technologies & Details |
|---|---|
| **Desktop App (Windows Portable EXE)** | Electron `^45.7.0`, `electron-builder` `^26.18.0` (`electron-builder.yml`, `electron/main.cjs`, `electron/settings.html`). Bundles `dist/`, `dist-server/`, and `ffmpeg-static`, spawns the embedded Node server via `ELECTRON_RUN_AS_NODE=1`, adds a system tray & Settings GUI (writes `.env` into `VIGILE_DATA_DIR`), and outputs `release/VigileCare-Desktop-Portable.exe`. |
| **Mobile App (Android APK)** | Capacitor `^9.2.0` (`@capacitor/core`, `@capacitor/cli`, `@capacitor/android`, `capacitor.config.ts`, app ID `com.neuropulse.vigile`). Gradle `9.8.2`, Android `minSdk 26` / `compileSdk 37` / `targetSdk 37`. `android/build-apk.mjs` auto-detects JDK 17–25 & Android SDK and outputs `release/VigileCare-mobile-debug.apk`. |
| **Automated Testing & Benchmarks** | TypeScript strict type-checking (`npm run lint` → `tsc --noEmit`), 12 Node/TS unit test suites (`npm test` → `tsx --test src/services/*.test.ts server/*.test.ts`), adaptive threshold simulator (`src/services/adaptiveSim.ts` + `--heldout`), Python edge unit tests (`edge/test_anomaly_engine.py`, `edge/test_engine_v2.py`), and 1,440-run edge scenario benchmark (`edge/bench_scenarios.py` + `--stress`). |

---

## Key API Endpoints & Real-Time Streams

### Real-Time WebSocket & SSE Channels

| Endpoint | Protocol | Purpose |
|---|---|---|
| `ws://localhost:8000/ws/telemetry?role=sensor&bedId=BED-04` | WebSocket | Spec telemetry ingest socket (also on main port `ws://localhost:3000/ws/telemetry`); delivers `START_STIMULUS_CHECK` commands back to sensors |
| `ws://localhost:3000/ws/telemetry?role=viewer` | WebSocket | Real-time dashboard stream (`telemetry`, `decision`, `stimulus-check`, `gemini`, `bedtime`, `funnel`, `acknowledged`) |
| `ws://localhost:3000/ws/feed` | WebSocket | Live mobile camera / CCTV JPEG frame and telemetry relay |
| `GET /api/edge/stream` | SSE | Server-Sent Events stream for dashboard updates (legacy `edge-signal` + V2 pipeline events) |

### REST API Endpoints

| Category | Method & Path | Description |
|---|---|---|
| **Health** | `GET /api/health` | Server status, pairing auth/token check, active feed count, API key config flags, and pipeline status |
| **Pairing & Tunnel** | `GET /api/connect/info` | LAN/tunnel URLs, pairing token info, and QR code data |
| | `POST /api/connect/rotate-token` | Rotate 8-character pairing token |
| | `GET /api/tunnel/status` | Cloudflare Quick Tunnel / public URL status |
| | `POST /api/tunnel/start` / `POST /api/tunnel/stop` | Start or stop `cloudflared` tunnel |
| | `POST /api/tunnel/public-url` | Set a manual HTTPS public URL |
| **Feeds & CCTV** | `GET /api/feeds` | List connected camera & CCTV feeds |
| | `POST /api/feeds/cctv` | Add an RTSP/RTSPS/HTTP/HLS CCTV camera stream |
| | `DELETE /api/feeds/cctv/:id` | Disconnect and remove a CCTV stream |
| | `GET /api/feeds/snapshot/:id` | Latest JPEG frame snapshot |
| | `GET /api/feeds/mjpeg/:id` | Live MJPEG stream relay |
| **Edge & AI** | `POST /api/edge/signal` | HTTP telemetry ingest (`?bedId=BED-04`) |
| | `POST /api/triage/gemini` | Run Gemini → Gemma 4 → Local triage wording |
| | `POST /api/vision/assess` | Multimodal still-frame second opinion (Gemini → Gemma 4) |
| | `POST /api/adaption/classify` | Custom Adaption Labs PAINAD model classification |
| **Pipeline Control** | `GET /api/pipeline/state` | Full current pipeline state snapshot on page load |
| | `POST /api/pipeline/bedtime` | Configure Bedtime Mode (`mode: "on"\|"off"\|"auto"`, `start`, `end`) |
| | `POST /api/pipeline/stimulus-check` | Trigger or cancel (`action: "cancel"`) an Active Stimulus Check |
| | `POST /api/pipeline/language` | Set per-bed prompt language (`en`, `hi`, `ta`) |
| | `POST /api/pipeline/ack` | Record nurse acknowledgment (`decisionId`) |
| | `POST /api/pipeline/handover` | Generate SBAR shift handover note (`bedId`, `hours`) |
| **Voice & Alarms** | `POST /api/voice/speak` | ElevenLabs TTS with disk cache (or `{ mode: "fallback" }`) |
| | `GET /api/voice/phrases` | List pre-warmed / cached voice phrases |
| | `POST /api/voice/prewarm` | Pre-generate & cache EN/HI/TA prompts and alerts as MP3 |
| | `GET /api/voice/clip/:name` | Serve cached or concatenated voice clip |
| | `GET /api/alarm/siren.wav` | Download synthesized offline siren WAV |
| | `POST /api/alarm/test` | Play a test siren on the host OS speakers (`force: true`) |
| | `POST /api/alarm/siren` | Enable or disable automatic host OS speaker sirens (`{ enabled: boolean }`) |

---

## Repository Structure

```text
.
├── server.ts                          # Express + WebSocket + SSE main server entrypoint
├── server/
│   ├── pipelineEngine.ts              # Deterministic local alert rules, Bedtime Mode, Stimulus Check & funnel
│   ├── pipelineRoutes.ts              # /api/pipeline/*, /api/voice/*, and /api/alarm/* routes
│   ├── telemetryHub.ts                # /ws/telemetry hub (ports 3000 & 8000)
│   ├── liveRelay.ts                   # /ws/feed live camera & MJPEG/snapshot relay
│   ├── geminiTriage.ts                # Gemini triage & SBAR handover with Gemma 4 / local fallback
│   ├── gemmaFallback.ts               # Adaption Labs Gemma 4 Responses API (text & multimodal vision)
│   ├── visionAssess.ts                # Multimodal bedside frame second-opinion endpoint
│   ├── voiceCache.ts                  # ElevenLabs TTS + SHA-1 MP3 disk cache + offline clip joining
│   ├── localSiren.ts                  # Synthesized WAV siren & cross-platform host speaker playback
│   ├── cctvIngestor.ts                # FFmpeg RTSP/HTTP/HLS video + PCM audio ingestion (ffmpeg-static in Electron)
│   ├── tunnelManager.ts               # Pairing token auth, QR codes & Cloudflare Quick Tunnel
│   ├── build.mjs                      # esbuild server bundler (-> dist-server/server.mjs)
│   └── *.test.ts                      # 4 server/pipeline/fallback test suites
├── src/
│   ├── App.tsx                        # Main Nurse Monitor Dashboard & Mobile Camera Node router
│   ├── components/                    # MonitorHeader, AdaptiveSensorGrid, AlertTriageFeed,
│   │                                  # CriticalEmergencyBanner, DiscomfortTimelineChart,
│   │                                  # EdgeSimulatorDrawer, FeedSourceModal, MobileCameraNode
│   ├── hooks/                         # useLiveSensors.ts, useRemoteFeeds.ts
│   ├── services/                      # faceLandmarker, faceMetrics, poseLandmarker, poseMetrics,
│   │                                  # responsiveness, mediaTelemetryService, triageService,
│   │                                  # voiceBank, voiceService, remoteClient, adaptiveSim, + 8 test suites
│   └── types/telemetry.ts             # V1 + V2 telemetry & pipeline TypeScript contracts
├── edge/
│   ├── edge_monitor.py                # Python MediaPipe Pose live monitor, bed-zone UI & WS client
│   ├── anomaly_engine.py              # Body-scaled fall, bed-exit, slump, agitation & guarding detector
│   ├── respiration.py                 # Contactless chest optical-flow FFT breathing estimator
│   ├── bench_scenarios.py             # 1,440-run simulated pose benchmark (--stress supported)
│   ├── BENCH_RESULTS.txt              # Recorded benchmark & adaptive threshold metrics
│   ├── models/pose_landmarker_lite.task
│   ├── requirements.txt               # Python edge dependencies
│   ├── README.md                      # Edge sensing CLI & interactive keybinding guide
│   └── test_*.py                      # Python unit tests
├── public/
│   ├── models/                        # Bundled face_landmarker.task & pose_landmarker_lite.task
│   ├── mediapipe/wasm/                # Local MediaPipe WASM runtime (copied on predev/prebuild)
│   ├── voice/                         # 26 offline pre-recorded ElevenLabs MP3 clips (EN/HI/TA)
│   ├── manifest.webmanifest           # PWA manifest
│   └── sw.js                          # PWA offline service worker
├── electron/                          # Desktop portable EXE wrapper, preload, tray & settings GUI
├── android/                           # Capacitor Android project & automated APK build script
├── models/                            # Bundled PAINAD & 1,000-row vision-only triage datasets
├── scripts/
│   ├── copy-mediapipe-wasm.mjs        # Copies @mediapipe/tasks-vision WASM to public/mediapipe/wasm/
│   └── generate_vision_dataset.py     # Reproduces & validates 1,000-row vision triage dataset
├── train_adaption.py                  # Adaption Labs dataset invention & AutoScientist trainer
├── PIPELINE_CONTRACT.txt              # V2 telemetry schema, WS/SSE events & local alert rules
├── VISION_DATASET_NOTE.md             # Vision-only triage dataset documentation
├── docs/                              # Build plan, clinical research & live webcam test notes
├── .env.example                       # Environment variable template (placeholders only)
├── capacitor.config.ts                # Capacitor Android build config
├── electron-builder.yml               # Electron Windows portable EXE build config
├── package.json                       # Node dependencies & scripts
└── requirements.txt                   # Root Python dependencies (Adaption training)
```

---

## Quick Start

### Prerequisites

- **Node.js** 20+ and **npm**
- **Python** 3.10+ (for the optional Python `edge/` vision engine and `train_adaption.py`)
- *(Optional, Android APK only)* **JDK 17–25** and **Android SDK** (`ANDROID_HOME` or standard SDK path)

### 1. Install Dependencies

```bash
npm install
```

*(MediaPipe WASM files are automatically copied to `public/mediapipe/wasm/` on `predev` and `prebuild`, or manually via `npm run prepare:mediapipe`.)*

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in any optional API keys you plan to use. Vigile runs completely offline without any API keys by falling back to its bundled MediaPipe models, 26-clip offline voice bank, local siren, and deterministic clinical templates.

```bash
cp .env.example .env
```

#### Core Variables (`.env.example`)

| Variable | Required? | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Optional | Server-side Google Gemini clinical triage, SBAR handover, and vision second opinion |
| `ELEVENLABS_API_KEY` | Optional | Live ElevenLabs TTS voice alerts (falls back to offline voice bank & Web Speech API) |
| `ELEVENLABS_VOICE_ID` | Optional | Custom ElevenLabs voice ID (defaults to `QCzL5yD6UcwZgNMhRj6G`; `.env.example` also lists Rachel `21m00Tcm4TlvDq8ikWAM`) |
| `ADAPTION_API_KEY` | Optional | Adaption Labs API key for Gemma 4 fallback, custom PAINAD inference, and `train_adaption.py` |
| `ADAPTION_MODEL_ID` | Optional | Trained Adaption model ID for `/api/adaption/classify` (falls back to local rules when omitted) |
| `APP_URL` | Optional | Hosted application URL |

#### Additional Runtime & Pipeline Variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `3000` | Main HTTP, SSE, and WebSocket server port |
| `TELEMETRY_PORT` | `8000` | Secondary spec telemetry WebSocket port (`"off"` to disable) |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Primary Gemini model for triage & SBAR handover |
| `VISION_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model for `/api/vision/assess` |
| `GEMMA_MODEL` | `gemma-4-26b-a4b-it` | Adaption Labs Gemma 4 fallback model (or `gemma-4-31b-it`) |
| `GEMMA_FALLBACK` | enabled | Set `"off"` to skip Gemma 4 fallback (Gemini → local template) |
| `ADAPTION_RESPONSES_URL` | `https://api.prod.adaptionlabs.ai/api/v1/responses` | Override Adaption Labs Responses API endpoint |
| `PIPELINE_GEMINI` | enabled | Set `"off"` to disable automatic pipeline AI calls (local templates only) |
| `LOCAL_SIREN` | enabled | Set `"off"` to silence server OS speaker sirens during development |
| `VIGILE_BEDS` | `BED-04` | Comma-separated bed IDs pre-warmed by `POST /api/voice/prewarm` (e.g. `BED-04,BED-07`) |
| `VIGILE_PAIR_TOKEN` | auto-generated | Fixed 8-character pairing token (otherwise persisted in `.vigile-token`) |
| `VIGILE_DATA_DIR` / `VIGILE_DIST_DIR` | repo defaults | Custom data/cache or built frontend directory (used by Electron) |
| `FFMPEG_PATH` / `CLOUDFLARED_PATH` | `PATH` (`ffmpeg-static` in Electron) | Custom `ffmpeg` or `cloudflared` binary paths (standalone Node defaults to `ffmpeg` / `cloudflared` on `PATH`; Electron sets `FFMPEG_PATH` to bundled `ffmpeg-static`) |

### 3. Run the Development Server

```bash
npm run dev
```

- Dashboard UI: `http://localhost:3000`
- Spec Telemetry WebSocket: `ws://localhost:8000/ws/telemetry` (also available at `ws://localhost:3000/ws/telemetry`)
- Optional offline prep (while online):
  - Pre-cache voice clips: `curl -X POST http://localhost:3000/api/voice/prewarm`
  - Test host speaker siren: `curl -X POST http://localhost:3000/api/alarm/test`

### 4. Run the Python Edge Vision Engine (Optional)

For full-body pose monitoring, bed-zone fall/exit detection, and contactless FFT breathing estimation over a dedicated webcam or recorded stream (see [`edge/README.md`](edge/README.md)):

```bash
pip install -r edge/requirements.txt
python edge/edge_monitor.py --bed-id BED-04 --ws-url ws://localhost:8000/ws/telemetry
```

Useful flags: `--skeleton-only` (privacy black-background view), `--record demo.jsonl` / `--replay demo.jsonl` (repeatable demo playback), `--camera 0`, `--no-breathing`, `--no-exit-warning`.

### 5. Train a Custom Adaption Labs PAINAD Model (Optional)

```bash
pip install -r requirements.txt
python train_adaption.py --dry-run       # Validate config without spending credits
python train_adaption.py --estimate      # Estimate cost before launching
python train_adaption.py --rows 1000 --wait
```

Copy the resulting model ID into `ADAPTION_MODEL_ID` in `.env`.

---

## Testing & Verification Benchmarks

```bash
# TypeScript strict type-check
npm run lint

# Full TypeScript unit test suite (12 test files: 8 in src/services/ + 4 in server/)
npm test

# Adaptive browser webcam/mic threshold simulator (12 core + 7 held-out scenarios)
npx tsx src/services/adaptiveSim.ts
npx tsx src/services/adaptiveSim.ts --heldout

# Python edge anomaly engine unit tests
python -m unittest discover -s edge -v

# Python 1,440-run simulated pose scenario benchmark (normal + harsh stress)
python edge/bench_scenarios.py
python edge/bench_scenarios.py --stress

# Regenerate & validate the 1,000-row vision-only triage dataset
python scripts/generate_vision_dataset.py
```

**Recorded Simulated Benchmarks** (full breakdown in [`edge/BENCH_RESULTS.txt`](edge/BENCH_RESULTS.txt)):
- **Edge Anomaly Engine (normal conditions):** `1,440 / 1,440` simulated runs across 15 scenarios (4 distances × 2 angles × 3 frame rates × 2 jitter levels × 2 seeds, 3% dropped frames) — **0 misses, 0 false alarms**.
- **Edge Anomaly Engine (3× jitter, 10% dropped frames stress):** **0 false alarms** across all scenarios.
- **Adaptive Browser Thresholds (held-out):** `100%` 3-minute sustained agitation recall, `99%` grimace recall in noisy rooms, and `0%` false alerts on ceiling-fan activation, sunlight drift, exposure flicker, and door slams.

---

## Packaging & Distribution

### Windows Portable Desktop App (Electron)

```bash
npm run desktop:dev     # Build frontend + server bundle and launch Electron locally
npm run desktop:pack    # Unpacked directory build for inspection
npm run desktop:build   # Build Windows x64 portable EXE -> release/VigileCare-Desktop-Portable.exe
```

### Android Mobile App (Capacitor APK)

```bash
npm run mobile:sync     # Sync built web assets into android/
npm run mobile:apk      # Build debug APK via Gradle (auto-detects JDK 17-25 & Android SDK)
npm run mobile:build    # Full build: MediaPipe WASM + Vite build + cap sync + APK
                        # Output: release/VigileCare-mobile-debug.apk
```

---

## Additional Documentation

- [`PIPELINE_CONTRACT.txt`](PIPELINE_CONTRACT.txt) — Locked V2 telemetry JSON contract, WebSocket/SSE events, and deterministic alert rules
- [`edge/README.md`](edge/README.md) — Python edge engine CLI options, detection logic, and interactive window controls
- [`edge/BENCH_RESULTS.txt`](edge/BENCH_RESULTS.txt) — Simulated scenario benchmark and adaptive threshold evaluation
- [`VISION_DATASET_NOTE.md`](VISION_DATASET_NOTE.md) — 1,000-row balanced vision-only triage dataset schema and rules
- [`docs/build-plan.md`](docs/build-plan.md) — Product pitch, architecture rationale, and demo scenarios
