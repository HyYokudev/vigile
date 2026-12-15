/**
 * Facial pain score from MediaPipe Face Landmarker blendshapes.
 *
 * Replaces the old edge-energy "grimace" heuristic, which (live test, 15 Dec) followed
 * head MOVEMENT more than facial EXPRESSION: a deliberate grimace scored 0.34 while
 * ordinary head movement scored up to 0.55.
 *
 * Scoring follows the Prkachin-Solomon Pain Intensity (PSPI) action units, the standard
 * observational facial pain measure (also behind the PAINAD "facial expression" item):
 *
 *   PSPI = AU4 (brow lowerer)
 *        + max(AU6 cheek raiser, AU7 lid tightener)
 *        + max(AU9 nose wrinkler, AU10 upper-lip raiser)
 *        + AU43 (eyes closed)
 *
 * mapped to MediaPipe's ARKit-style blendshapes (0..1). Each unit takes the STRONGER
 * side of the face (stroke patients often cannot move one side).
 *
 * Robustness rules (each one is tested in faceMetrics.test.ts):
 *  - Per-patient neutral face: 3 s calibration on a calm, frontal face; units are
 *    measured ABOVE the patient's own resting face (some people frown at rest).
 *  - Neutral drifts only slowly (tau 2 min), only on relaxed, still, frontal frames,
 *    never during an alert, and is capped near the calibration, so ongoing pain can
 *    never be learned as "neutral".
 *  - Calibration values are capped at plausible resting levels, so a patient who is
 *    already grimacing during calibration does not become the "neutral".
 *  - A single unit alone (frowning in concentration, squinting at light) is capped
 *    below the MEDIUM alert line: pain expressions involve several units.
 *  - Closed eyes count only when squeezed (with brow/lid activity): sleep is not pain.
 *  - Talking: when the jaw is open, mouth units are down-weighted.
 *  - Head turned > 35 deg or tilted > 30 deg, or no face: the frame is unreliable; the
 *    last score is held for 2 s and then fades, instead of inventing a value.
 */

export type Blendshapes = Record<string, number>;

export interface FaceObservation {
  /** Blendshape scores by category name, or null when no face was found. */
  blendshapes: Blendshapes | null;
  /** 4x4 facial transformation matrix (column-major), if available. */
  matrix?: number[] | null;
}

export interface PainUnits {
  browLower: number; // AU4
  cheekRaise: number; // AU6
  lidTighten: number; // AU7
  noseWrinkle: number; // AU9
  lipRaise: number; // AU10
  eyesClosed: number; // AU43
  mouthStretch: number; // AU20
  jawOpen: number;
}

export type UnitName = keyof PainUnits;
const UNIT_NAMES: UnitName[] = [
  'browLower',
  'cheekRaise',
  'lidTighten',
  'noseWrinkle',
  'lipRaise',
  'eyesClosed',
  'mouthStretch',
  'jawOpen',
];

const BLENDSHAPE_KEYS: Record<UnitName, string[]> = {
  browLower: ['browDownLeft', 'browDownRight'],
  cheekRaise: ['cheekSquintLeft', 'cheekSquintRight'],
  lidTighten: ['eyeSquintLeft', 'eyeSquintRight'],
  noseWrinkle: ['noseSneerLeft', 'noseSneerRight'],
  lipRaise: ['mouthUpperUpLeft', 'mouthUpperUpRight'],
  eyesClosed: ['eyeBlinkLeft', 'eyeBlinkRight'],
  mouthStretch: ['mouthStretchLeft', 'mouthStretchRight'],
  jawOpen: ['jawOpen'],
};

/** Blendshape level that counts as a full-strength unit (MediaPipe rarely reaches 1.0). */
const FULL_STRENGTH: Record<UnitName, number> = {
  browLower: 0.6,
  cheekRaise: 0.55,
  lidTighten: 0.6,
  noseWrinkle: 0.45,
  lipRaise: 0.45,
  eyesClosed: 0.7,
  mouthStretch: 0.5,
  jawOpen: 0.5,
};

/**
 * Highest plausible RESTING level; a calibration above this is capped (already in pain?).
 * Checked against a real relaxed face on a laptop webcam (15 Dec): eyeSquint rests at
 * ~0.40 with peaks to 0.78 (screen glare/glasses are common), blinks reach ~0.67.
 */
const RESTING_CAP: Record<UnitName, number> = {
  browLower: 0.35,
  cheekRaise: 0.4,
  lidTighten: 0.6,
  noseWrinkle: 0.2,
  lipRaise: 0.25,
  eyesClosed: 0.5,
  mouthStretch: 0.25,
  jawOpen: 0.3,
};

const CALIBRATION_SEC = 3;
const NEUTRAL_TAU_SEC = 120;
const NEUTRAL_MAX_RISE = 0.12; // neutral may drift at most this far above calibration
const NEUTRAL_MAX_FALL = 0.15;
const SMOOTH_TAU_SEC = 0.35;
const HOLD_SEC = 2;
const MAX_YAW_DEG = 35;
const MAX_PITCH_DEG = 30;
/** One unit alone stays below MEDIUM (0.35). */
const SINGLE_UNIT_CAP = 0.3;
const SUSTAINED_PAIN_LEVEL = 0.6;
const SUSTAINED_PAIN_SEC = 5;
const PAIN_EVENT_COOLDOWN_SEC = 60;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Raw (un-normalised) units: the stronger side of each pair. */
export function rawUnits(bs: Blendshapes): PainUnits {
  const out = {} as PainUnits;
  for (const name of UNIT_NAMES) {
    out[name] = Math.max(0, ...BLENDSHAPE_KEYS[name].map((k) => (Number.isFinite(bs[k]) ? bs[k] : 0)));
  }
  return out;
}

/** Yaw/pitch in degrees from a column-major 4x4 transform, or null. */
export function headAngles(matrix: number[] | null | undefined): { yaw: number; pitch: number } | null {
  if (!matrix || matrix.length < 16) return null;
  const m = (row: number, col: number) => matrix[col * 4 + row];
  const yaw = Math.asin(clamp(-m(2, 0), -1, 1));
  const pitch = Math.atan2(m(2, 1), m(2, 2));
  return { yaw: (yaw * 180) / Math.PI, pitch: (pitch * 180) / Math.PI };
}

/** Units above the neutral face, scaled 0..1 (1 = a strong expression of that unit). */
export function normalizedUnits(raw: PainUnits, neutral: PainUnits | null): PainUnits {
  const out = {} as PainUnits;
  for (const name of UNIT_NAMES) {
    const n = neutral ? Math.min(neutral[name], 0.6) : 0;
    const above = Math.max(0, raw[name] - n) / Math.max(0.05, 1 - n);
    out[name] = clamp(above / FULL_STRENGTH[name], 0, 1);
  }
  return out;
}

/** PSPI-style score (0..1) from normalised units. */
export function painScore(u: PainUnits): { score: number; activeUnits: number; pspi: number } {
  const talking = clamp((u.jawOpen - 0.3) / 0.4, 0, 1); // 0 = mouth closed, 1 = clearly talking
  const lip = u.lipRaise * (1 - 0.7 * talking);
  const stretch = u.mouthStretch * (1 - 0.7 * talking);
  const brow = u.browLower;
  const eye = Math.max(u.cheekRaise, u.lidTighten);
  const nose = Math.max(u.noseWrinkle, lip);
  // Eyes closed only counts when squeezed shut (brow or lids working): not sleep.
  const squeezedShut = u.eyesClosed * clamp(Math.max(brow, eye) / 0.4, 0, 1);
  const pspi = brow + eye + nose + 0.6 * squeezedShut + 0.4 * stretch;
  const activeUnits = [brow, eye, nose, squeezedShut].filter((x) => x > 0.25).length;
  let score = clamp(pspi / 2.4, 0, 1);
  if (activeUnits <= 1) score = Math.min(score, SINGLE_UNIT_CAP);
  return { score, activeUnits, pspi };
}

export type FaceEvent = 'calibration-started' | 'calibration-done' | 'sustained-pain';

export interface FaceStatus {
  /** Smoothed facial pain score 0..1, or null before any reliable face. */
  grimace: number | null;
  reliable: boolean;
  calibrating: boolean;
  calibrated: boolean;
  calibrationProgress: number; // 0..1
  activeUnits: number;
  units: PainUnits | null; // normalised, last reliable frame
  yaw: number | null;
  pitch: number | null;
  /** Largest neutral drift since calibration (blendshape units), for the badge. */
  neutralDrift: number;
  /** True when a calibration value had to be capped (patient may have been in pain). */
  neutralCapped: boolean;
}

export class FacePainEstimator {
  private calibSamples: PainUnits[] = [];
  private calibStartedAt: number | null = null;
  private calibration: PainUnits | null = null;
  private neutral: PainUnits | null = null;
  private neutralCapped = false;
  private smoothed: number | null = null;
  private lastReliableT: number | null = null;
  private lastT: number | null = null;
  private lastUnits: PainUnits | null = null;
  private activeUnits = 0;
  private angles: { yaw: number; pitch: number } | null = null;
  private reliable = false;
  private painSince: number | null = null;
  private lastPainEventAt = -Infinity;

  /** Forget the neutral face and calibrate again (e.g. new patient). */
  recalibrate(): void {
    this.calibSamples = [];
    this.calibStartedAt = null;
    this.calibration = null;
    this.neutral = null;
    this.neutralCapped = false;
    this.smoothed = null;
    this.painSince = null;
  }

  /**
   * One camera frame. `bodyMoving` / `episodeActive` stop calibration and neutral
   * learning (a moving or alerting patient is not a resting face). Returns events.
   */
  update(obs: FaceObservation, t: number, opts: { bodyMoving?: boolean; episodeActive?: boolean } = {}): FaceEvent[] {
    const events: FaceEvent[] = [];
    const dt = this.lastT === null ? 0 : clamp(t - this.lastT, 0, 1);
    this.lastT = t;

    const bs = obs.blendshapes;
    this.angles = headAngles(obs.matrix);
    const frontal =
      !this.angles || (Math.abs(this.angles.yaw) <= MAX_YAW_DEG && Math.abs(this.angles.pitch) <= MAX_PITCH_DEG);
    this.reliable = Boolean(bs) && frontal;

    if (!this.reliable || !bs) {
      // Hold the last score briefly, then fade: never invent a value from a turned head.
      if (this.smoothed !== null && this.lastReliableT !== null && t - this.lastReliableT > HOLD_SEC) {
        this.smoothed *= Math.exp(-dt / 2);
      }
      this.painSince = null;
      return events;
    }
    this.lastReliableT = t;
    const raw = rawUnits(bs);
    const calm = !opts.bodyMoving && !opts.episodeActive;

    // ---- calibration of the patient's own neutral face
    if (!this.calibration) {
      if (this.calibStartedAt === null) {
        this.calibStartedAt = t;
        events.push('calibration-started');
      }
      if (calm) this.calibSamples.push(raw);
      if (this.calibSamples.length >= 8 && t - this.calibStartedAt >= CALIBRATION_SEC) {
        const neutral = {} as PainUnits;
        for (const name of UNIT_NAMES) {
          const vals = this.calibSamples.map((s) => s[name]).sort((a, b) => a - b);
          const median = vals[Math.floor(vals.length / 2)];
          if (median > RESTING_CAP[name]) this.neutralCapped = true;
          neutral[name] = Math.min(median, RESTING_CAP[name]);
        }
        this.calibration = { ...neutral };
        this.neutral = neutral;
        this.calibSamples = [];
        events.push('calibration-done');
      }
    }

    const units = normalizedUnits(raw, this.neutral);
    const { score, activeUnits } = painScore(units);
    this.lastUnits = units;
    this.activeUnits = activeUnits;

    // ---- slow neutral drift: relaxed, still, frontal frames only; capped
    if (this.neutral && this.calibration && calm && score < 0.15 && dt > 0) {
      const a = 1 - Math.exp(-dt / NEUTRAL_TAU_SEC);
      for (const name of UNIT_NAMES) {
        const target = this.neutral[name] + a * (raw[name] - this.neutral[name]);
        this.neutral[name] = clamp(
          target,
          Math.max(0, this.calibration[name] - NEUTRAL_MAX_FALL),
          Math.min(RESTING_CAP[name], this.calibration[name] + NEUTRAL_MAX_RISE)
        );
      }
    }

    // ---- temporal smoothing (only meaningful once calibrated)
    if (this.calibration) {
      if (this.smoothed === null || dt === 0) {
        this.smoothed = score;
      } else {
        const a = 1 - Math.exp(-dt / SMOOTH_TAU_SEC);
        this.smoothed += a * (score - this.smoothed);
      }
      if (this.smoothed >= SUSTAINED_PAIN_LEVEL) {
        if (this.painSince === null) this.painSince = t;
        if (t - this.painSince >= SUSTAINED_PAIN_SEC && t - this.lastPainEventAt >= PAIN_EVENT_COOLDOWN_SEC) {
          this.lastPainEventAt = t;
          events.push('sustained-pain');
        }
      } else {
        this.painSince = null;
      }
    }
    return events;
  }

  status(): FaceStatus {
    let drift = 0;
    if (this.neutral && this.calibration) {
      for (const name of UNIT_NAMES) drift = Math.max(drift, Math.abs(this.neutral[name] - this.calibration[name]));
    }
    const progress = this.calibration
      ? 1
      : this.calibStartedAt === null || this.lastT === null
        ? 0
        : clamp((this.lastT - this.calibStartedAt) / CALIBRATION_SEC, 0, 0.99);
    return {
      grimace: this.calibration && this.smoothed !== null ? Number(this.smoothed.toFixed(3)) : null,
      reliable: this.reliable,
      calibrating: !this.calibration && this.calibStartedAt !== null,
      calibrated: Boolean(this.calibration),
      calibrationProgress: Number(progress.toFixed(2)),
      activeUnits: this.activeUnits,
      units: this.lastUnits,
      yaw: this.angles ? Number(this.angles.yaw.toFixed(1)) : null,
      pitch: this.angles ? Number(this.angles.pitch.toFixed(1)) : null,
      neutralDrift: Number(drift.toFixed(3)),
      neutralCapped: this.neutralCapped,
    };
  }
}
