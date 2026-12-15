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
 *  - Scored from the FIRST frame against a population-average resting face; once the
 *    patient's own neutral face is learned (3 s of calm, relaxed, frontal frames) units
 *    are measured above THAT (some people frown at rest).
 *  - Calibration only accepts frames that already look relaxed, so a face that is in
 *    pain (or a photo of one) is never learned as "neutral".
 *  - A different face (face-shape signature changes, e.g. a new patient or a photo held
 *    up to the camera) drops the old neutral at once and goes back to the population.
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
  /**
   * Face-shape signature (scale-free ratios of landmark distances, see faceSignature()).
   * Used to notice that a DIFFERENT face is in front of the camera (a new patient, or a
   * photo held up), so one person's neutral face is never used to score another's.
   */
  signature?: number[] | null;
}

type Point3 = { x: number; y: number; z: number };

/**
 * Scale-free face-shape ratios from the 478 Face Landmarker points (pixel units).
 * Upper-face distances only: they barely change with expression or talking.
 */
export function faceSignature(points: Point3[] | null | undefined, width: number, height: number): number[] | null {
  if (!points || points.length < 468 || width <= 0 || height <= 0) return null;
  const p = (i: number) => ({ x: points[i].x * width, y: points[i].y * height, z: points[i].z * width });
  const d = (a: number, b: number) => {
    const A = p(a);
    const B = p(b);
    return Math.hypot(A.x - B.x, A.y - B.y, A.z - B.z);
  };
  const iod = d(33, 263); // outer eye corners
  if (!(iod > 1)) return null;
  return [
    d(133, 362) / iod, // inner eye corners
    d(168, 1) / iod, // nose bridge -> tip
    d(10, 168) / iod, // forehead -> nose bridge
    d(234, 454) / iod, // face width at the cheeks
    d(168, 2) / iod, // nose bridge -> nose base (subnasale, unaffected by talking)
    d(70, 300) / iod, // brow span
  ];
}

/** Mean relative difference between two signatures (0 = same shape). */
export function signatureDistance(a: number[] | null | undefined, b: number[] | null | undefined): number | null {
  if (!a || !b || a.length !== b.length || a.length === 0) return null;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    if (!(a[i] > 0) || !(b[i] > 0)) return null;
    sum += Math.abs(Math.log(a[i] / b[i]));
  }
  return sum / a.length;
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

/**
 * Blendshapes tracked for dynamic syllable-rate modulation during speaking.
 * Only dynamic oscillation (never static held posture) triggers active speech, so a
 * motionless unconscious face with a slack open jaw or clenched lips is never mistaken
 * for speaking.
 */
const SPEECH_DYNAMIC_KEYS = [
  'jawOpen',
  'mouthFunnel',
  'mouthPucker',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthClose',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthLeft',
  'mouthRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthShrugLower',
  'mouthShrugUpper',
] as const;

const SPEECH_EMA_TAU_SEC = 0.5;
/** Require >= 2 active articulation frames within this window so a single step-onset of a frozen grimace is not speech. */
const SPEECH_BURST_WINDOW_SEC = 1.0;
/** Keep speech suppression active across inter-syllable gaps and short word pauses. */
const SPEECH_HANGOVER_SEC = 1.8;
const SPEECH_DECAY_TAU_SEC = 0.45;
const SMOOTH_TAU_SPEAKING_SEC = 0.16;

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

/**
 * Typical RESTING blendshape levels for an average adult on a webcam. Used until the
 * patient's own neutral face is learned (and for any new face), so a face is scored
 * from the very first frame - a photo or a new patient never reads "0 until calibrated".
 */
export const POPULATION_NEUTRAL: PainUnits = {
  browLower: 0.1,
  cheekRaise: 0.1,
  lidTighten: 0.35,
  noseWrinkle: 0.04,
  lipRaise: 0.08,
  eyesClosed: 0.2,
  mouthStretch: 0.08,
  jawOpen: 0.06,
};

const CALIBRATION_SEC = 3;
/** Calibration only accepts frames that look relaxed against the population neutral. */
const RELAXED_FOR_CALIBRATION = 0.3;
/** Face-shape distance above this, held for NEW_FACE_SEC, = a different face. */
export const NEW_FACE_DISTANCE = 0.1;
const NEW_FACE_SEC = 1.5;
/** Face lost this long, then back: compare shapes again before trusting the neutral. */
const FACE_LOST_SEC = 4;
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

/** 0..1 smile intensity from MediaPipe mouthSmile blendshapes (not pain). */
export function smileStrength(bs: Blendshapes): number {
  const left = Number.isFinite(bs.mouthSmileLeft) ? bs.mouthSmileLeft : 0;
  const right = Number.isFinite(bs.mouthSmileRight) ? bs.mouthSmileRight : 0;
  return clamp((Math.max(0, left, right) - 0.18) / 0.32, 0, 1);
}

export interface PainScoreOptions {
  /** 0..1 confidence that the person is actively speaking/talking. */
  speaking?: number;
  /** 0..1 confidence that the person is smiling. */
  smiling?: number;
}

/** PSPI-style score (0..1) from normalised units. */
export function painScore(
  u: PainUnits,
  opts: PainScoreOptions = {}
): { score: number; activeUnits: number; pspi: number } {
  const jawTalking = clamp((u.jawOpen - 0.3) / 0.4, 0, 1);
  const activeSpeaking = clamp(opts.speaking ?? 0, 0, 1);
  const smiling = clamp(opts.smiling ?? 0, 0, 1);
  const nonPainFacial = Math.max(activeSpeaking, smiling);

  // Mouth/lip units: mildly down-weighted on static open jaw, strongly suppressed during active speech or smiling.
  const mouthSuppress = Math.max(0.7 * jawTalking, 0.92 * nonPainFacial);
  const lip = u.lipRaise * (1 - mouthSuppress);
  const stretch = u.mouthStretch * (1 - mouthSuppress);
  // MediaPipe noseSneer is coupled with active speech & smiling, but NOT suppressed by static open-mouth pain.
  const noseWrinkle = u.noseWrinkle * (1 - 0.85 * nonPainFacial);
  const nose = Math.max(noseWrinkle, lip);

  // Expressive talking & smiling raise cheeks/squint and animate brows.
  const cheek = u.cheekRaise * (1 - 0.85 * nonPainFacial);
  const lid = u.lidTighten * (1 - 0.8 * Math.max(activeSpeaking, 0.85 * smiling));
  const eye = Math.max(cheek, lid);
  const brow = u.browLower * (1 - 0.75 * activeSpeaking) * (1 - 0.4 * smiling);

  // Eyes closed only counts when squeezed shut (brow or lids working): not sleep, not blinks while talking/smiling.
  const squeezedShut =
    u.eyesClosed *
    clamp(Math.max(brow, eye) / 0.4, 0, 1) *
    (1 - Math.max(activeSpeaking, 0.85 * smiling));

  const pspi = brow + eye + nose + 0.6 * squeezedShut + 0.4 * stretch;
  const activeUnits = [brow, eye, nose, squeezedShut].filter((x) => x > 0.25).length;
  let score = clamp(pspi / 2.4, 0, 1);
  if (activeUnits <= 1) score = Math.min(score, SINGLE_UNIT_CAP);
  // Active speech (confirmed by dynamic jaw/mouth articulation or voice+oscillation) is conscious communication, not facial distress.
  if (activeSpeaking > 0) {
    score = Math.min(score, 1 - 0.82 * activeSpeaking);
  }
  return { score, activeUnits, pspi };
}

export type FaceEvent = 'calibration-started' | 'calibration-done' | 'sustained-pain' | 'new-face';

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
  /** Whose neutral face the score is measured against. */
  neutralSource: 'personal' | 'population';
  /** Mean of both eyes' blink blendshape (0 open .. 1 closed), last reliable frame. */
  eyeClosure: number | null;
  /** Face-shape distance from the calibrated face (null = unknown). */
  identityDistance: number | null;
  /** True when jaw/mouth articulation or voice+mouth activity indicates active speaking. */
  speaking: boolean;
  /** 0..1 smoothed confidence that the person is currently speaking. */
  speechConfidence: number;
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
  private calibSignatures: number[][] = [];
  private refSignature: number[] | null = null;
  private differentSince: number | null = null;
  private identityDistance: number | null = null;
  private lastFaceSeenT: number | null = null;
  private eyeClosure: number | null = null;
  private speechEma: Record<string, number> = {};
  private prevSpeechVals: Record<string, number> = {};
  private speechMotionTimes: number[] = [];
  private lastSpeechTriggerT: number | null = null;
  private speechLevel = 0;
  private isSpeaking = false;

  /** Forget the neutral face and calibrate again (e.g. new patient). */
  recalibrate(): void {
    this.calibSamples = [];
    this.calibSignatures = [];
    this.calibStartedAt = null;
    this.calibration = null;
    this.neutral = null;
    this.neutralCapped = false;
    this.smoothed = null;
    this.painSince = null;
    this.refSignature = null;
    this.differentSince = null;
    this.identityDistance = null;
    this.speechEma = {};
    this.prevSpeechVals = {};
    this.speechMotionTimes = [];
    this.lastSpeechTriggerT = null;
    this.speechLevel = 0;
    this.isSpeaking = false;
  }

  /** A different face: drop the personal neutral, score against the population. */
  private forgetPersonalNeutral(t: number): void {
    this.calibSamples = [];
    this.calibSignatures = [];
    this.calibration = null;
    this.neutral = null;
    this.neutralCapped = false;
    this.refSignature = null;
    this.differentSince = null;
    this.calibStartedAt = t;
    this.speechEma = {};
    this.prevSpeechVals = {};
    this.speechMotionTimes = [];
    this.lastSpeechTriggerT = null;
    this.speechLevel = 0;
    this.isSpeaking = false;
  }

  /** Tracks dynamic jaw/lip syllable articulation & optional voice cues with hangover across word pauses. */
  private updateSpeechState(
    bs: Blendshapes,
    units: PainUnits,
    dt: number,
    t: number,
    opts: { audioVocalizing?: boolean; audioPitchHz?: number }
  ): number {
    const a = dt > 0 ? 1 - Math.exp(-dt / SPEECH_EMA_TAU_SEC) : 1;
    let jawOsc = 0;
    let jawStep = 0;
    let shapeOsc = 0;
    let shapeStep = 0;
    let lipOsc = 0;
    let lipStep = 0;

    for (const key of SPEECH_DYNAMIC_KEYS) {
      const v = Number.isFinite(bs[key]) ? Math.max(0, bs[key]) : 0;
      const prevEma = this.speechEma[key];
      const prevVal = this.prevSpeechVals[key];
      this.prevSpeechVals[key] = v;
      if (prevEma === undefined) {
        this.speechEma[key] = v;
        continue;
      }
      const osc = Math.abs(v - prevEma);
      const step = prevVal === undefined ? 0 : Math.abs(v - prevVal);
      if (key === 'jawOpen') {
        jawOsc = osc;
        jawStep = step;
      } else {
        if (osc > shapeOsc) shapeOsc = osc;
        if (step > shapeStep) shapeStep = step;
      }
      this.speechEma[key] = prevEma + a * (v - prevEma);
    }

    for (const key of ['mouthUpperUpLeft', 'mouthUpperUpRight', 'mouthStretchLeft', 'mouthStretchRight'] as const) {
      const v = Number.isFinite(bs[key]) ? Math.max(0, bs[key]) : 0;
      const prevEma = this.speechEma[key];
      const prevVal = this.prevSpeechVals[key];
      this.prevSpeechVals[key] = v;
      if (prevEma === undefined) {
        this.speechEma[key] = v;
        continue;
      }
      const osc = Math.abs(v - prevEma);
      const step = prevVal === undefined ? 0 : Math.abs(v - prevVal);
      if (osc > lipOsc) lipOsc = osc;
      if (step > lipStep) lipStep = step;
      this.speechEma[key] = prevEma + a * (v - prevEma);
    }

    // Only count frames with actual frame-to-frame mouth/jaw motion strictly above landmark jitter
    // (~0.03), never the decaying EMA tail of a single step-change into a static frozen grimace.
    const jawMovingNow = jawStep >= 0.04;
    const shapeMovingNow = shapeStep >= 0.045;
    const subtleMovingNow = jawStep >= 0.032 && lipStep >= 0.05;

    const jawMotionSpeech = jawMovingNow ? clamp((Math.max(jawOsc, jawStep) - 0.035) / 0.055, 0, 1) : 0;
    const shapeMotionSpeech = shapeMovingNow ? clamp((Math.max(shapeOsc, shapeStep) - 0.04) / 0.06, 0, 1) : 0;
    const subtleSpeech = subtleMovingNow ? clamp((Math.max(lipOsc, lipStep) - 0.045) / 0.08, 0, 1) : 0;

    // Strong tonic upper-face pain lock (brow + eye squeeze + nose wrinkle) without repeated syllable
    // articulation must never be reclassified as conversational speech even when moaning/vocalizing.
    const upperFacePainLock =
      units.browLower >= 0.7 &&
      Math.max(units.cheekRaise, units.lidTighten) >= 0.7 &&
      units.noseWrinkle >= 0.6;

    // Audio-assisted speech ALWAYS requires actual frame-to-frame mouth/jaw motion (never static open jaw
    // or static lip pose), so a motionless unconscious face or an open-mouth pain moan/scream never
    // triggers `isSpeaking`.
    let audioSpeech = 0;
    if (opts.audioVocalizing) {
      const pitch = opts.audioPitchHz ?? 0;
      const conversationalPitch = pitch > 0 && pitch < 280;
      const hasDynamicMotion = jawMovingNow || shapeMovingNow || subtleMovingNow;
      const hasMildMouthMotion = jawStep >= 0.032 || shapeStep >= 0.04 || (jawStep >= 0.025 && lipStep >= 0.045);
      if (hasDynamicMotion || (conversationalPitch && !upperFacePainLock && hasMildMouthMotion)) {
        audioSpeech = 1;
      }
    }

    const rawInstantSpeech = Math.max(jawMotionSpeech, subtleSpeech, shapeMotionSpeech, audioSpeech);

    // Track recent active articulation ticks; require >= 2 ticks within SPEECH_BURST_WINDOW_SEC
    // so a single step-onset (relax -> static open-mouth grimace) never triggers `isSpeaking`.
    if (rawInstantSpeech >= 0.45) {
      this.speechMotionTimes.push(t);
    }
    while (this.speechMotionTimes.length > 0 && t - this.speechMotionTimes[0] > SPEECH_BURST_WINDOW_SEC) {
      this.speechMotionTimes.shift();
    }
    const burstConfirmed = this.speechMotionTimes.length >= 2;
    const instantSpeech = burstConfirmed ? rawInstantSpeech : 0;

    if (instantSpeech >= 0.45) {
      this.lastSpeechTriggerT = t;
      this.speechLevel = Math.max(this.speechLevel, clamp(instantSpeech * 1.15, 0, 1));
    } else if (this.lastSpeechTriggerT !== null && t - this.lastSpeechTriggerT <= SPEECH_HANGOVER_SEC) {
      // Hold across brief inter-syllable closures and natural pauses between words.
      this.speechLevel = Math.max(this.speechLevel, 0.9);
    } else if (dt > 0) {
      this.speechLevel *= Math.exp(-dt / SPEECH_DECAY_TAU_SEC);
      if (this.speechLevel < 0.02) this.speechLevel = 0;
    }

    const effective = Math.max(this.speechLevel, instantSpeech);
    this.isSpeaking = effective >= 0.45;
    // Dampen a single onset frame locally in painScore without latching `isSpeaking`.
    return Math.max(effective, 0.65 * rawInstantSpeech);
  }

  /**
   * One camera frame. `bodyMoving` / `episodeActive` stop calibration and neutral
   * learning (a moving or alerting patient is not a resting face). Returns events.
   */
  update(
    obs: FaceObservation,
    t: number,
    opts: { bodyMoving?: boolean; episodeActive?: boolean; audioVocalizing?: boolean; audioPitchHz?: number } = {}
  ): FaceEvent[] {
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
      if (dt > 0) {
        this.speechLevel *= Math.exp(-dt / SPEECH_DECAY_TAU_SEC);
        if (this.speechLevel < 0.02) this.speechLevel = 0;
        this.isSpeaking = this.speechLevel >= 0.45;
      }
      this.painSince = null;
      return events;
    }
    const faceWasLost = this.lastFaceSeenT !== null && t - this.lastFaceSeenT > FACE_LOST_SEC;
    this.lastFaceSeenT = t;
    this.lastReliableT = t;
    const raw = rawUnits(bs);
    this.eyeClosure = ((bs.eyeBlinkLeft ?? 0) + (bs.eyeBlinkRight ?? 0)) / 2;
    const calm = !opts.bodyMoving && !opts.episodeActive;

    // Detect active speech & smiling BEFORE identity/calibration/scoring so speaking never
    // pollutes neutral calibration, triggers false new-face resets, or spikes facial pain.
    const preUnits = normalizedUnits(raw, this.neutral ?? POPULATION_NEUTRAL);
    const speaking = this.updateSpeechState(bs, preUnits, dt, t, opts);
    const smiling = smileStrength(bs);

    // ---- is this still the same face? (new patient, or a photo held up to the camera)
    const sig = obs.signature ?? null;
    this.identityDistance = signatureDistance(sig, this.refSignature);
    if (this.calibration && !this.isSpeaking && this.identityDistance !== null) {
      if (this.identityDistance > NEW_FACE_DISTANCE || (faceWasLost && this.identityDistance > NEW_FACE_DISTANCE * 0.7)) {
        if (this.differentSince === null) this.differentSince = t;
        if (t - this.differentSince >= NEW_FACE_SEC || faceWasLost) {
          this.forgetPersonalNeutral(t);
          events.push('new-face');
        }
      } else {
        this.differentSince = null;
      }
    }

    // Score against the patient's own neutral face once learned, else the population's.
    // Calibration checks raw pain without speech suppression so a talking face is never learned as neutral.
    const popScore = painScore(normalizedUnits(raw, POPULATION_NEUTRAL)).score;

    // ---- calibration of the patient's own neutral face (relaxed, calm, non-speaking frames only)
    if (!this.calibration) {
      if (this.calibStartedAt === null || events.includes('new-face')) {
        if (this.calibStartedAt === null) this.calibStartedAt = t;
        events.push('calibration-started');
      }
      if (calm && !this.isSpeaking && speaking < 0.25 && popScore < RELAXED_FOR_CALIBRATION) {
        this.calibSamples.push(raw);
        if (sig) this.calibSignatures.push(sig);
      }
      if (this.calibSamples.length >= 8 && t - (this.calibStartedAt ?? t) >= CALIBRATION_SEC) {
        const neutral = {} as PainUnits;
        for (const name of UNIT_NAMES) {
          const vals = this.calibSamples.map((s) => s[name]).sort((a, b) => a - b);
          const median = vals[Math.floor(vals.length / 2)];
          if (median > RESTING_CAP[name]) this.neutralCapped = true;
          neutral[name] = Math.min(median, RESTING_CAP[name]);
        }
        this.calibration = { ...neutral };
        this.neutral = neutral;
        this.refSignature = averageSignature(this.calibSignatures);
        this.calibSamples = [];
        this.calibSignatures = [];
        events.push('calibration-done');
      }
    }

    const units = normalizedUnits(raw, this.neutral ?? POPULATION_NEUTRAL);
    const { score, activeUnits } = painScore(units, { speaking, smiling });
    this.lastUnits = units;
    this.activeUnits = this.isSpeaking ? 0 : activeUnits;

    // ---- slow neutral drift: relaxed, still, non-speaking frontal frames only; capped
    if (this.neutral && this.calibration && calm && !this.isSpeaking && speaking < 0.2 && score < 0.15 && dt > 0) {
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

    // ---- temporal smoothing (from the first reliable frame: no "0 until calibrated")
    if (this.smoothed === null || dt === 0) {
      this.smoothed = score;
    } else {
      const tau = this.isSpeaking && score < this.smoothed ? SMOOTH_TAU_SPEAKING_SEC : SMOOTH_TAU_SEC;
      const a = 1 - Math.exp(-dt / tau);
      this.smoothed += a * (score - this.smoothed);
    }
    if (!this.isSpeaking && this.smoothed >= SUSTAINED_PAIN_LEVEL) {
      if (this.painSince === null) this.painSince = t;
      if (t - this.painSince >= SUSTAINED_PAIN_SEC && t - this.lastPainEventAt >= PAIN_EVENT_COOLDOWN_SEC) {
        this.lastPainEventAt = t;
        events.push('sustained-pain');
      }
    } else {
      this.painSince = null;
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
      grimace: this.smoothed !== null ? Number(this.smoothed.toFixed(3)) : null,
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
      neutralSource: this.calibration ? 'personal' : 'population',
      eyeClosure: this.eyeClosure === null ? null : Number(this.eyeClosure.toFixed(3)),
      identityDistance: this.identityDistance === null ? null : Number(this.identityDistance.toFixed(3)),
      speaking: this.isSpeaking,
      speechConfidence: Number(this.speechLevel.toFixed(2)),
    };
  }
}

function averageSignature(list: number[][]): number[] | null {
  if (list.length === 0) return null;
  const n = list[0].length;
  const out = Array<number>(n).fill(0);
  for (const s of list) for (let i = 0; i < n; i++) out[i] += s[i] / list.length;
  return out;
}
