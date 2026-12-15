# Live webcam test: adaptive thresholds (15 Dec 2026)

One live session on the real dashboard (Chrome, laptop webcam + mic, `npm run dev`,
local siren and voice alerts off). One person, one room, about 2.8 minutes.
339 readings were recorded every 0.5 s from the dashboard's own on-screen values
(`header-tier-readout`, `signal-face-value`, `signal-movement-value`,
`signal-sound-value`, `adaptive-thresholds-badge`). No video or audio was stored.

## Routine and results

| Step | Time on alert | Movement (median / highest) | Face (median / highest) |
|---|---|---|---|
| 1. Sit still | 32% | 0.11 / 0.62 | 0.23 / 0.55 |
| 2. Light change, then still | 19% | 0.12 / 0.39 | 0.25 / 0.42 |
| 3. Fidget for 30 s | 51% | 0.29 / **0.97** | 0.26 / 0.46 |
| 4. Sit still | 25% | 0.18 / 0.86 | 0.26 / 0.46 |
| 5. Slow grimace, body still | 8% | **0.02** / 0.37 | 0.15 / **0.34** |
| 6. Moan for 5 s | 77% | 0.37 / 0.98 | 0.27 / 0.49 |

Alert line: MEDIUM at face >= 0.35 or movement >= 0.30.

## What the adaptive thresholds did (working as designed)

- **Quiet room, so nothing was removed**: the badge read "room motion -0.00" for
  the whole test.
- **Fidgeting was not learned away**: movement reached 0.97 and the room
  correction stayed at about zero (-0.00 to -0.01).
- **Resting-face drift was slow and bounded**: -9% over 2.5 minutes, inside the
  +/-20% cap.
- **Mic gate stayed at 1.5%** and the moan got through: 380 Hz, which escalated
  the dashboard to **HIGH - CLEAR PAIN**.

## What it exposed: the grimace detector (not the adaptation)

The face score comes from the dashboard's original edge-energy heuristic. The
adaptive layer only adjusts its baseline.

- A deliberate grimace with the body still only reached **0.34**, just under the
  0.35 alert line.
- During the "still" steps, ordinary head movement pushed the face score to
  **0.42-0.55**.
- So the "face" score follows **movement more than expression**, and it caused
  most of the alerts during the "still" steps. When the body was truly still
  (step 5), movement read 0.02, so the camera and room themselves are clean.
- Cause: it compares edge energy and frame-to-frame change in the middle of the
  image, with no idea where the eyebrows, eyes or mouth are.

## Smaller findings

- The moan was detected for about 1 of its 5 seconds.
- Pitch jumped to 274-553 Hz during quiet steps, probably typing or speech: the
  pitch detector also reacts to non-voice sounds.

## Caveats

One person in one room. The tester was probably reading and typing during the
"still" steps, so their alert rates are an upper bound.

## Follow-up: face landmarks (branch `feat/face-landmarker`)

Replaced the grimace measure with MediaPipe Face Landmarker blendshapes mapped to
the Prkachin-Solomon pain units (brow lowering; cheek raise / lid tightening; nose
wrinkle / upper-lip raise; eyes squeezed shut), with a per-patient neutral face
(3 s calibration, slow capped drift, never during alerts). See
`src/services/faceMetrics.ts`.

Second live check, same webcam:

- Face Landmarker loaded and ran in Chrome from local files (no CDN).
- The card went BASIC -> "RELAX FACE 94%" -> "99%" -> calibrated, 0 pain units.
- The **relaxed face scored 0.02**, against 0.20-0.55 from the old detector.
  Head movement no longer leaks into the face score.
- The first calibration flagged "RECALIBRATE?": this person's relaxed eyeSquint is
  ~0.40 with peaks to 0.78, above the 0.45 resting cap. The cap was raised to 0.6
  (eyes-closed cap to 0.5, as blinks reach ~0.67).
- An attempted pain face showed upper-lip raise up to 0.92, but brow lowering only
  0.18 and cheek/nose at 0. Not yet clear whether that was the expression or
  MediaPipe's range on this camera; **needs a guided capture before tuning the pain
  scale on real faces.**

**ElevenLabs was never working.** `ELEVENLABS_API_KEY` in `.env` holds the key's ID,
not the secret key (`sk_...`), so every voice alert silently fell back to browser
speech. The server now says so at startup, in `/api/health`
(`elevenLabsKeyProblem`) and in each fallback reason.
