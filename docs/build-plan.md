# Vigile — Track 03 build plan (Unscripted 2026, 15 Dec)

> **Note:** written on the morning of 15 Dec, before the team split changed. Current owners: pipeline (server, alert rules, Gemini/Gemma, voice, alarm), Irfan (sensing / `edge/`), Rihan (dashboard), Sufiyan (Adaption, slides, demo). See [PIPELINE_CONTRACT.txt](../PIPELINE_CONTRACT.txt) and [IRFAN_TASKS.txt](../IRFAN_TASKS.txt). Most of the "what to build" list is now done; see [edge/BENCH_RESULTS.txt](../edge/BENCH_RESULTS.txt).

**The one line judges should remember:** most teams will detect falls. Vigile is the only one that can tell a *sleeping* patient from an *unresponsive* one — it asks the patient, in Tamil, "can you hear me?", watches 8 seconds for a response, and only then alerts the nurse. Fewer false alarms, faster help for silent collapses, and no video ever leaves the room.

The research behind this is in [hackathon-strategy-research.md](hackathon-strategy-research.md) (sources for every number).

---

## 1. Where the repo stands today

**Strong — keep it, don't rebuild it:**
- React dashboard, 4-tier triage (LOW / MEDIUM / HIGH / CRITICAL), alert feed, timeline chart, critical banner.
- Gemini triage (MEDIUM opinion, HIGH PAINAD alert, CRITICAL background log) and ElevenLabs voice with Web Speech fallback. ElevenLabs uses `eleven_flash_v2_5`, which already speaks **Tamil and Hindi**.
- Electron, Android, PWA builds. Type check clean, **all 20 tests pass**.

**Missing — none of the V2 spec is built yet:**
- No pose model. "Movement" is whole-frame pixel difference and "grimace" is an edge-energy guess, not a face model. A judge who asks "how do you detect a grimace?" will find this.
- No `BED_FALL`, `SILENT_SLUMP`, `AGITATION`, `UNRESPONSIVE`, bed zone, stillness, Bedtime Mode or Stimulus Check. No `edge/` folder, no client for `ws://localhost:8000/ws/telemetry`.
- **Bug against the spec:** CRITICAL only fires when audio pitch is ≥ 400 Hz (`src/services/triageService.ts:39`). On a mic-less CCTV feed pitch is always 0, so **CRITICAL can never fire**. The V2 rule is: `BED_FALL` or `UNRESPONSIVE` or velocity > 0.85 for ≥ 10 s.
- `EdgeSignalPayload` only has the 4 V1 fields; the locked V2 payload has 6 more (`timestamp`, `camera_mode`, `vertical_drop`, `in_bed_zone`, `stillness_sec`, `anomaly_type`). The validator would drop them.
- The Adaption model was trained on the V1 4-field schema, so it can't classify V2 events. Use local rules for V2; keep Adaption only for MEDIUM/HIGH on the old fields.

**Ignore today:** tunnel manager, APK/EXE builds, RTSP/ffmpeg ingest. Judges won't score them and the spec already replaced tunnelling with a local WebSocket.

---

## 2. What to build — by owner (matches the spec's split)

Spec rule kept: Member 1 only touches `edge/` (branch `feat/edge-vision`), Member 2 only touches `src/` (branch `feat/dashboard-ui`). Keys stay in the git-ignored `.env` (already in place).

### Member 1 — `edge/` (Python, Antigravity)
| Hour | Task |
|---|---|
| H0–0.5 | `pip install mediapipe opencv-python websockets`. Download `pose_landmarker_lite.task` **to disk now** (no venue Wi-Fi dependence). Measure fps on the demo laptop — need ≥ 10 fps. |
| H0.5–2 | `edge_monitor.py`: webcam → Pose Lite → nose (0), shoulders (11, 12) → shoulder midpoint. Draw the bed-zone box (keys or mouse to set it). |
| H2–3.5 | `anomaly_engine.py`: `movement_velocity`, `vertical_drop` (1 s window), `in_bed_zone`, `stillness_sec` (< 0.03 counts, ≥ 0.08 resets). Rules from spec table: BED_FALL, SILENT_SLUMP, AGITATION. **Plus "pose lost inside bed zone" as its own state**, not silence. |
| H3.5–4.5 | WebSocket server on `ws://localhost:8000/ws/telemetry`, 2–5 Hz, exact locked JSON. Listen for `{"command":"START_STIMULUS_CHECK"}` → 8 s window → emit `UNRESPONSIVE` or a normal payload with `"stimulus_result":"RESPONDED"`. |
| H4.5–5.5 | **Improvement — skeleton-only frames:** also send a small skeleton image (dots + lines on black, no raw video) so the dashboard can show the patient without showing the patient. |
| H5.5–6 | **Improvement — replay:** `--replay clip.jsonl` that plays back recorded landmark streams, so the demo works even if stage lighting kills the camera. Record the 3 demo scenes. |

### Member 2 — `src/` (Claude, that's me)
| Hour | Task |
|---|---|
| H0–1 | Extend the telemetry types and validator to the V2 locked payload (old 4 fields stay optional for V1). Fix CRITICAL rules for mic-less mode. Tests for each V2 rule. |
| H1–2 | `telemetrySocket.ts`: connect to `ws://localhost:8000/ws/telemetry`, auto-reconnect, fall back to the simulator. Add **Bed Fall** and **Silent Slump** simulator buttons. |
| H2–3 | **Bedtime Mode** toggle in the header (default 22:00–06:00, manual override). Suppresses SILENT_SLUMP only; BED_FALL and AGITATION always fire. |
| H3–4.5 | **Active Stimulus Check:** amber banner, send `START_STIMULUS_CHECK`, play the prompt, 8 s countdown on screen, then LOW ("sleeping, responded") or CRITICAL ("unresponsive"). **Improvement:** pre-generated Tamil / Hindi / English prompts as local MP3s so the check never waits on the network; language picker per bed. |
| H4.5–5.5 | **Improvement — alarm funnel panel:** raw events → after Bedtime Mode → after Stimulus Check → nurse alerts. Plus on-screen fps, latency (ms) and "event → alert" seconds. This is the answer to "won't this spam nurses?". |
| H5.5–6 | **Improvement — skeleton view** with a logged "reveal video 30 s" button; Gemini **SBAR handover note** built strictly from the event log (Gemini is already wired). |

### Members 3–5 (if you have them) — no code on the critical path
- Record 15–20 short bed clips (normal lying, rolling, sitting up, getting out normally, falling out, slumping still). Count hits/misses **per event**, not per frame → one honest results table.
- Call any nurse/doctor you know for a one-line quote about night shifts or silent collapses.
- Build the 5–7 slides, record a 60 s backup demo video, bring a clip lamp.
- Confirm on site: are Gemini / ElevenLabs / Adaption sponsor tracks? Is pre-built code allowed? (If yes, show a "built today" list — judges will ask.)

**Hour 6: feature freeze. H6–6.5 merge + full run-through. H6.5–8 rehearse the demo 5+ times.**

---

## 3. The demo (90 seconds, same actor, same spot every time)
1. **Bed fall** — actor rolls off the edge → BED_FALL → CRITICAL red banner + voice in seconds; event→alert timer on screen.
2. **Silent slump** — actor goes still in bed → Tamil prompt "can you hear me?" → no response for 8 s → UNRESPONSIVE → CRITICAL.
3. **Negative control (most teams skip this)** — Bedtime Mode on, actor lies still → nothing fires; then a daytime slump where the actor *does* move to the prompt → logged LOW, no nurse alert. Funnel counter ticks up.

Pitch shape (4 min) is in the research report: say what it does in 20 s, problem in 25 s, demo, your own numbers, cost (₹1,500–2,900 CCTV camera vs ₹5,700–31,800 bed pad), privacy, honest limits, roadmap.

## 4. Cut list (roadmap slide only)
Breathing-rate from video, UR Fall benchmark, multi-person tracking, RTSP CCTV, FHIR/ABDM, WhatsApp/Telegram, Gemini vision on frames. Each is either 6+ hours or fragile on stage.

## 5. Say these out loud before judges do
Blankets and darkness weaken pose tracking. One patient per camera. PAINAD is "informed", not scored (no mic = no vocalisation item). Numbers come from our own small clip set. We found no published system that does a stimulus check — say "we found none", not "world first".
