/**
 * ============================================================================
 * REAL-TIME ON-DEVICE CAMERA & MICROPHONE SIGNAL EXTRACTOR
 * ============================================================================
 * Extracts the exact locked JSON telemetry contract directly in the browser
 * (zero raw patient video or audio ever leaves the device):
 *   - grimace_score (0.0 - 1.0): Facial ROI edge tension & micro-expression delta
 *   - movement_velocity (0.0 - 1.0): Frame-to-frame optical luminance motion flux
 *   - audio_pitch_hz (Hz): Autocorrelation fundamental pitch estimation via Web Audio
 *   - duration_sec (s): Sustained anomaly timer while cues exceed watch thresholds
 */

import { CLINICAL_THRESHOLDS } from './triageService';
import { FacePainEstimator, type Blendshapes, type FaceEvent, type FaceObservation, type FaceStatus } from './faceMetrics';
import { PoseTracker, type PosePoint, type PoseStatus } from './poseMetrics';
import {
  ResponsivenessMonitor,
  type ResponsivenessEvent,
  type ResponsivenessStatus,
} from './responsiveness';
import type { EdgeSignalPayload, VisionLevel } from '../types/telemetry';

export interface AudioFrameMetrics {
  pitchHz: number;
  rms: number;
  isVocalizing: boolean;
}

export interface AdaptiveThresholds {
  mediumGrimaceScore: number;
  highGrimaceScore: number;
  mediumMovementVelocity: number;
  highMovementVelocity: number;
  criticalMovementVelocity: number;
  /** Mic gate: quieter sound is treated as silence. Rises with a noisy room, capped. */
  audioRmsFloor: number;
  /** Learned room motion level (camera noise, fan, flicker), before compensation. */
  ambientMotionFloor: number;
  /** How much is subtracted from every motion reading (room noise above a quiet room). */
  motionCompensation: number;
  /** Adaptive resting-face edge energy (null until the face is seen). */
  avgFacialEdgeEnergy: number | null;
  /** Resting face vs calibration, in % (positive = face/lighting got "tenser"). */
  faceDriftPct: number | null;
  /** True while the first few seconds of room learning are still running. */
  calibrating: boolean;
  calibrationProgress: number; // 0..1
  samples: number;
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = clampVal((sorted.length - 1) * p, 0, sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Motion of a normal quiet room (webcam noise); only the room noise ABOVE this is removed. */
const QUIET_ROOM_MOTION = 0.06;
const MOTION_WINDOW_SEC = 90;
const AUDIO_WINDOW_SEC = 60;
const WARMUP_SEC = 3;
/**
 * If every sample has been rejected this long AND the motion was spread evenly across
 * the picture (a room-wide change: fan/flicker/exposure), the room changed: relearn.
 * Motion concentrated in part of the picture is a person moving: never auto-relearned,
 * however long it lasts (a nurse can still click "relearn room").
 */
const RELEARN_AFTER_SEC = 120;
/** Spread of motion across the 12 strips (std/mean) below this = room-wide motion. */
const ROOM_WIDE_MAX_CV = 0.35;

function bandSpread(bands: number[] | undefined): number | null {
  if (!bands || bands.length < 4) return null;
  const mean = bands.reduce((a, b) => a + b, 0) / bands.length;
  if (mean < 0.01) return null;
  const sd = Math.sqrt(bands.reduce((a, b) => a + (b - mean) ** 2, 0) / bands.length);
  return sd / mean;
}
const FACE_TAU_SEC = 60;
const FACE_DRIFT_MIN = 0.85;
const FACE_DRIFT_MAX = 1.2;

/**
 * Learns what is "normal" for this room and this patient, without learning away
 * real distress:
 *
 *  - Room motion noise: robust low percentiles (10th/30th) of the last 90 s of CALM
 *    frames only. Frames well above the current level, and everything during an alert
 *    episode, are never learned, so a restless minute cannot become "normal". Only the
 *    noise above a normal quiet room is subtracted from the reading; the clinical
 *    thresholds themselves stay fixed (one compensation, not two), so the server
 *    pipeline, Adaption and Gemini see the same corrected numbers the dashboard does.
 *  - Resting face: slow (~60 s) drift from the calibrated face, only on relaxed calm
 *    frames, capped at -15% / +20%, so a slowly building grimace still shows.
 *  - Mic floor: 30th percentile of non-voice frames over 60 s; gate = 1.6x, capped so a
 *    moan in a noisy room still gets through (periodicity check does the rest).
 *  - If the room genuinely changes (a fan switched on) and nothing has been learnable for
 *    2 minutes, it relearns.
 */
export class AdaptiveBaselineTracker {
  private readonly enabled: boolean;
  private clock = 0;
  private startedAt: number | null = null;

  private motion: { t: number; v: number }[] = [];
  private lastMotionAccepted: number | null = null;
  /** Spread of rejected (non-calm) motion since the last accepted sample. */
  private rejectedSpreadSum = 0;
  private rejectedSpreadN = 0;
  /** Learn everything (even during alerts) until this time: warm-up or a relearn. */
  private learnAllUntil: number | null = null;
  private motionLevelCache = { at: -Infinity, level: 0, spread: 0 };

  private calibFace: number | null = null;
  private faceBaseline: number | null = null;
  private lastFaceT: number | null = null;

  private audio: { t: number; rms: number }[] = [];
  private sampleCount = 0;

  constructor(options: { enabled?: boolean } = {}) {
    this.enabled = options.enabled ?? true;
  }

  private tick(nowSec?: number): number {
    this.clock = nowSec ?? this.clock + 0.11;
    if (this.startedAt === null) this.startedAt = this.clock;
    return this.clock;
  }

  /** Room motion level (center) and spread from calm frames; 0 until warmed up. */
  private motionStats(t: number): { level: number; spread: number } {
    if (t - this.motionLevelCache.at < 1 && this.motionLevelCache.at <= t) {
      return this.motionLevelCache;
    }
    const span = this.motion.length > 1 ? this.motion[this.motion.length - 1].t - this.motion[0].t : 0;
    if (span < WARMUP_SEC * 0.9) {
      this.motionLevelCache = { at: t, level: 0, spread: 0 };
      return this.motionLevelCache;
    }
    const sorted = this.motion.map((m) => m.v).sort((a, b) => a - b);
    const p10 = percentile(sorted, 0.1);
    const p30 = percentile(sorted, 0.3);
    const sigma = Math.max(0, (p30 - p10) / 0.758); // Gaussian: p30 - p10 = 0.758 sigma
    const level = clampVal(p30 + 0.524 * sigma, 0, 0.4); // estimated mean of the noise
    this.motionLevelCache = { at: t, level, spread: sigma };
    return this.motionLevelCache;
  }

  /**
   * One camera frame. `grimace` is the score vs the current face baseline;
   * `episodeActive` = an alert episode is in progress (nothing is learned then).
   */
  updateVision(
    rawMotionVelocity: number,
    rawEdgeEnergy: number,
    grimaceScore: number,
    nowSec?: number,
    episodeActive = false,
    motionBands?: number[]
  ): void {
    const t = this.tick(nowSec);
    this.sampleCount++;
    if (!this.enabled || !Number.isFinite(rawMotionVelocity) || rawMotionVelocity < 0) return;

    if (this.learnAllUntil === null) this.learnAllUntil = t + WARMUP_SEC; // first warm-up
    const spreadNow = bandSpread(motionBands);
    const roomWide =
      this.rejectedSpreadN > 0 && this.rejectedSpreadSum / this.rejectedSpreadN < ROOM_WIDE_MAX_CV;
    const stuck =
      this.lastMotionAccepted !== null && t - this.lastMotionAccepted > RELEARN_AFTER_SEC && roomWide;
    if (stuck) {
      // The room changed (fan/lighting) and has stayed changed for 2 min: start over.
      this.motion = [];
      this.motionLevelCache.at = -Infinity;
      this.learnAllUntil = t + WARMUP_SEC;
    }
    const learningRoom = t <= this.learnAllUntil;
    const { level, spread } = this.motionStats(t);
    const calmFrame = learningRoom || rawMotionVelocity - level < 0.12 + 2 * spread;
    if ((calmFrame && !episodeActive) || learningRoom) {
      this.motion.push({ t, v: rawMotionVelocity });
      this.lastMotionAccepted = t;
      this.rejectedSpreadSum = 0;
      this.rejectedSpreadN = 0;
      while (this.motion.length && this.motion[0].t < t - MOTION_WINDOW_SEC) this.motion.shift();
      this.motionLevelCache.at = Math.min(this.motionLevelCache.at, t - 0.5);
    } else {
      if (this.lastMotionAccepted === null) this.lastMotionAccepted = t;
      if (spreadNow !== null) {
        this.rejectedSpreadSum += spreadNow;
        this.rejectedSpreadN++;
      }
    }

    // Resting face: initialise on the first visible face, then drift slowly, capped.
    if (Number.isFinite(rawEdgeEnergy) && rawEdgeEnergy > 3) {
      if (this.faceBaseline === null || this.calibFace === null) {
        this.calibFace = rawEdgeEnergy;
        this.faceBaseline = rawEdgeEnergy;
        this.lastFaceT = t;
      } else if (!episodeActive && calmFrame && grimaceScore < 0.3) {
        const dt = clampVal(t - (this.lastFaceT ?? t), 0, 0.5);
        const a = 1 - Math.exp(-dt / FACE_TAU_SEC);
        this.faceBaseline = clampVal(
          this.faceBaseline + a * (rawEdgeEnergy - this.faceBaseline),
          this.calibFace * FACE_DRIFT_MIN,
          this.calibFace * FACE_DRIFT_MAX
        );
        this.lastFaceT = t;
      } else {
        this.lastFaceT = t;
      }
    }
  }

  updateAudio(rms: number, isVocalizing: boolean, nowSec?: number, episodeActive = false): void {
    const t = nowSec ?? this.clock;
    if (!this.enabled || !Number.isFinite(rms) || rms < 0) return;
    // Voice is never "room noise"; neither is anything during an alert episode.
    if (isVocalizing || episodeActive) return;
    this.audio.push({ t, rms });
    while (this.audio.length && this.audio[0].t < t - AUDIO_WINDOW_SEC) this.audio.shift();
  }

  /** Removes only the room's motion noise ABOVE a normal quiet room. */
  adjustMovement(rawMotionVelocity: number): number {
    const comp = this.motionCompensation();
    return Number(clampVal(rawMotionVelocity - comp, 0, 1).toFixed(3));
  }

  private motionCompensation(): number {
    if (!this.enabled) return 0;
    const { level, spread } = this.motionStats(this.clock);
    // remove the mean noise plus half its spread, above a normal quiet room
    return clampVal(level + 0.5 * spread - QUIET_ROOM_MOTION, 0, 0.35);
  }

  /** Face baseline the grimace should be measured against. */
  faceReference(): number | null {
    return this.enabled ? this.faceBaseline : this.calibFace;
  }

  resetFacialBaseline(rawEdgeEnergy: number): void {
    if (Number.isFinite(rawEdgeEnergy) && rawEdgeEnergy > 2) {
      this.calibFace = rawEdgeEnergy;
      this.faceBaseline = rawEdgeEnergy;
      this.lastFaceT = this.clock;
    }
  }

  /** Forget the room (e.g. the camera moved); the face calibration is kept. */
  relearnRoom(): void {
    this.motion = [];
    this.audio = [];
    this.lastMotionAccepted = null;
    this.learnAllUntil = null;
    this.rejectedSpreadSum = 0;
    this.rejectedSpreadN = 0;
    this.motionLevelCache = { at: -Infinity, level: 0, spread: 0 };
    this.startedAt = this.clock;
  }

  reset(): void {
    this.relearnRoom();
    this.calibFace = null;
    this.faceBaseline = null;
    this.lastFaceT = null;
    this.sampleCount = 0;
    this.startedAt = null;
  }

  getThresholds(): AdaptiveThresholds {
    const { level } = this.motionStats(this.clock);
    let audioFloor = 0.008;
    const audioSpan = this.audio.length > 1 ? this.audio[this.audio.length - 1].t - this.audio[0].t : 0;
    if (this.enabled && audioSpan >= WARMUP_SEC * 0.9) {
      audioFloor = percentile(this.audio.map((a) => a.rms).sort((x, y) => x - y), 0.3);
    }
    const elapsed = this.startedAt === null ? 0 : this.clock - this.startedAt;
    const progress = this.enabled ? clampVal(elapsed / WARMUP_SEC, 0, 1) : 1;
    return {
      mediumGrimaceScore: CLINICAL_THRESHOLDS.mediumGrimaceScore,
      highGrimaceScore: CLINICAL_THRESHOLDS.highGrimaceScore,
      mediumMovementVelocity: CLINICAL_THRESHOLDS.mediumMovementVelocity,
      highMovementVelocity: CLINICAL_THRESHOLDS.highMovementVelocity,
      criticalMovementVelocity: CLINICAL_THRESHOLDS.criticalMovementVelocity,
      audioRmsFloor: Number(clampVal(Math.max(0.015, audioFloor * 1.6), 0.015, 0.06).toFixed(4)),
      ambientMotionFloor: Number(level.toFixed(3)),
      motionCompensation: Number(this.motionCompensation().toFixed(3)),
      avgFacialEdgeEnergy: this.faceReference() !== null ? Number(this.faceReference()!.toFixed(2)) : null,
      faceDriftPct:
        this.faceBaseline !== null && this.calibFace
          ? Number((((this.faceBaseline - this.calibFace) / this.calibFace) * 100).toFixed(1))
          : null,
      calibrating: progress < 1,
      calibrationProgress: Number(progress.toFixed(2)),
      samples: this.sampleCount,
    };
  }
}

/**
 * The dashboard's per-tick webcam + mic processing (previously inline in useLiveSensors),
 * as a plain class so it can be unit-tested and simulated.
 */
export type FaceSource = 'landmarks' | 'edge-heuristic';

/** AI vision opinion on a still frame, as the dashboard receives it from /api/vision/assess. */
export interface VisionOpinion {
  level: VisionLevel;
  summary: string;
  appearsUnresponsive: boolean;
  painExpression: boolean;
  personVisible: boolean;
  provider?: string;
}

export interface VisionState {
  latest: (VisionOpinion & { at: number }) | null;
  /** Level confirmed by two frames in a row (the lower of the two), while fresh. */
  confirmed: VisionLevel | null;
}

const VISION_FRESH_SEC = 25;
const LEVEL_RANK: Record<VisionLevel, number> = { none: 0, mild: 1, moderate: 2, severe: 3, critical: 4 };

export class LiveSignalProcessor {
  readonly tracker: AdaptiveBaselineTracker;
  /** Facial pain from MediaPipe blendshapes (preferred over the edge heuristic). */
  readonly face = new FacePainEstimator();
  /** Body posture, limb motion and falls from MediaPipe Pose. */
  readonly pose = new PoseTracker();
  /** Signs of life -> Active Stimulus Check -> unresponsive (silent emergency). */
  readonly responsiveness: ResponsivenessMonitor;
  private landmarkFreshFrames = 0;
  private poseFreshFrames = 0;
  private lastBlendshapes: Blendshapes | null = null;
  private lastAudio: { t: number; rms: number; pitchHz: number; isVocalizing: boolean } | null = null;
  faceSource: FaceSource = 'edge-heuristic';

  constructor(options: { adaptive?: boolean; stillTriggerSec?: number } = {}) {
    this.tracker = new AdaptiveBaselineTracker({ enabled: options.adaptive ?? true });
    this.responsiveness = new ResponsivenessMonitor({ triggerSec: options.stillTriggerSec ?? 15 });
  }

  private baselineEdge: number | null = null;
  private latestRawEdge = 0;
  private smoothedGrimace = 0.11;
  private smoothedMovement = 0.07;
  private smoothedPitch = 105;
  private sustained = 0;
  /** Own timers (see EdgeSignalPayload.extreme_motion_sec / multi_cue_sec). */
  private extremeMotionSec = 0;
  private multiCueSec = 0;
  /** Movement above the MEDIUM line; decays slowly so restless BURSTS add up. */
  private restlessSec = 0;
  private vision: { history: (VisionOpinion & { at: number })[] } = { history: [] };
  private clockSec = 0;
  calibrated = false;

  /** One camera frame: raw motion, facial edge energy and ROI flux. Returns the grimace used. */
  processVision(
    v: { movementVelocity: number; rawEdgeEnergy: number; roiFlux: number; motionBands?: number[] },
    nowSec?: number
  ): number {
    if (nowSec !== undefined) this.clockSec = nowSec;
    const edgeGrimace = grimaceFromEdge(v.rawEdgeEnergy, v.roiFlux, this.tracker.faceReference() ?? this.baselineEdge);
    // While the face monitor (MediaPipe) is running, ITS score is used - it reads the
    // expression, not motion, from the first frame. The edge heuristic is only the
    // fallback for devices that cannot run MediaPipe.
    const faceStatus = this.face.status();
    const useLandmarks = this.landmarkFreshFrames > 0;
    if (this.landmarkFreshFrames > 0) this.landmarkFreshFrames--;
    this.faceSource = useLandmarks ? 'landmarks' : 'edge-heuristic';
    const grimace = useLandmarks ? (faceStatus.grimace ?? 0) : edgeGrimace;
    this.latestRawEdge = v.rawEdgeEnergy;
    if (this.baselineEdge === null && v.rawEdgeEnergy > 3) {
      this.baselineEdge = v.rawEdgeEnergy;
      this.tracker.resetFacialBaseline(v.rawEdgeEnergy);
      this.calibrated = true;
    }
    // Nothing is learned while an alert episode is running or while actively speaking.
    const isSpeaking = useLandmarks && faceStatus.speaking;
    this.tracker.updateVision(
      v.movementVelocity,
      v.rawEdgeEnergy,
      grimace,
      nowSec,
      this.sustained > 0 || isSpeaking,
      v.motionBands
    );
    const adapted = this.tracker.adjustMovement(v.movementVelocity);
    this.smoothedMovement = this.smoothedMovement * 0.55 + adapted * 0.45;
    // Decay grimace quickly toward low baseline once speech is detected so pre-speech transients drop fast.
    if (isSpeaking && grimace < this.smoothedGrimace) {
      this.smoothedGrimace = this.smoothedGrimace * 0.35 + grimace * 0.65;
    } else {
      this.smoothedGrimace = this.smoothedGrimace * 0.65 + grimace * 0.35;
    }
    return grimace;
  }

  /**
   * One face-landmark frame (from faceLandmarker.detectFace). Returns events for the
   * dashboard to act on: calibration-started (speak the "relax your face" prompt),
   * calibration-done, sustained-pain (speak the check-in), new-face.
   */
  processFace(obs: FaceObservation, nowSec: number): FaceEvent[] {
    this.clockSec = nowSec;
    this.landmarkFreshFrames = 5;
    this.lastBlendshapes = obs.blendshapes;
    const audioFresh = this.lastAudio !== null && nowSec - this.lastAudio.t <= 0.6;
    return this.face.update(obs, nowSec, {
      bodyMoving: this.smoothedMovement >= 0.25,
      episodeActive: this.sustained > 0,
      audioVocalizing: audioFresh ? this.lastAudio!.isVocalizing : false,
      audioPitchHz: audioFresh ? this.lastAudio!.pitchHz : 0,
    });
  }

  /** One pose frame. Returns true the moment a fall is confirmed. */
  processPose(points: PosePoint[] | null, nowSec: number, aspect = 4 / 3): boolean {
    this.clockSec = nowSec;
    this.poseFreshFrames = 5;
    return this.pose.update(points, nowSec, aspect).fall;
  }

  /**
   * Signs-of-life check, once per tick after face/pose. Events: check-started (speak
   * the stimulus prompt), responded, no-response (CRITICAL), recovered.
   */
  updateLife(nowSec: number): ResponsivenessEvent[] {
    this.clockSec = nowSec;
    const faceFresh = this.landmarkFreshFrames > 0 || this.poseFreshFrames > 0;
    if (!faceFresh) return []; // no MediaPipe running: cannot judge signs of life
    const poseFresh = this.poseFreshFrames > 0;
    if (this.poseFreshFrames > 0) this.poseFreshFrames--;
    const ps = this.pose.status();
    return this.responsiveness.update({
      t: nowSec,
      blendshapes: this.landmarkFreshFrames > 0 ? this.lastBlendshapes : null,
      poseVisible: poseFresh && ps.visible,
      poseMotion: poseFresh && ps.visible ? ps.limbMotion : null,
      bodyMotion: this.smoothedMovement,
      speaking: this.landmarkFreshFrames > 0 && this.face.status().speaking,
    });
  }

  /**
   * AI vision opinion on a still frame. Returns a reason when the patient should be
   * checked now (vision sees a possible emergency).
   */
  processVisionOpinion(
    op: VisionOpinion,
    nowSec: number,
    opts: { capturedWhileSpeaking?: boolean } = {}
  ): { requestCheck: string | null } {
    this.clockSec = nowSec;
    const isSpeaking =
      Boolean(opts.capturedWhileSpeaking) ||
      (this.landmarkFreshFrames > 0 && this.face.status().speaking);
    // A still frame caught mid-sentence often looks like an open-mouth grimace or blink.
    // While on-device landmarks confirm active speech (at capture or arrival), never treat it
    // as unresponsive or facial pain.
    if (isSpeaking && (op.appearsUnresponsive || op.painExpression)) {
      return { requestCheck: null };
    }
    this.vision.history.push({ ...op, at: nowSec });
    this.vision.history = this.vision.history.filter((h) => nowSec - h.at <= VISION_FRESH_SEC).slice(-3);
    const urgent =
      !isSpeaking &&
      op.personVisible &&
      (op.appearsUnresponsive || op.level === 'critical' || op.level === 'severe');
    return { requestCheck: urgent ? `AI vision: ${op.summary}` : null };
  }

  visionState(nowSec = this.clockSec): VisionState {
    const fresh = this.vision.history.filter((h) => nowSec - h.at <= VISION_FRESH_SEC && h.personVisible);
    const latest = this.vision.history[this.vision.history.length - 1] ?? null;
    let confirmed: VisionLevel | null = null;
    if (fresh.length >= 2) {
      const [a, b] = fresh.slice(-2);
      confirmed = LEVEL_RANK[a.level] <= LEVEL_RANK[b.level] ? a.level : b.level;
    }
    return { latest, confirmed };
  }

  faceStatus(): FaceStatus & { source: FaceSource } {
    return { ...this.face.status(), source: this.faceSource };
  }

  poseStatus(): PoseStatus {
    return this.pose.status();
  }

  lifeStatus(): ResponsivenessStatus {
    return this.responsiveness.status();
  }

  processAudio(m: AudioFrameMetrics, nowSec?: number): void {
    const t = nowSec ?? this.clockSec;
    this.lastAudio = { t, rms: m.rms, pitchHz: m.pitchHz, isVocalizing: m.isVocalizing };
    this.tracker.updateAudio(m.rms, m.isVocalizing, nowSec, this.sustained > 0);
    if (m.isVocalizing) {
      this.smoothedPitch = this.smoothedPitch * 0.45 + m.pitchHz * 0.55;
    } else {
      this.smoothedPitch = Math.max(0, this.smoothedPitch * 0.72);
    }
  }

  thresholds(): AdaptiveThresholds {
    return this.tracker.getThresholds();
  }

  /** ~2 Hz reading for the dashboard. */
  emit(
    dtSec: number,
    active: { camera: boolean; mic: boolean }
  ): {
    payload: EdgeSignalPayload;
    thresholds: AdaptiveThresholds;
  } {
    const faceStatus = this.face.status();
    const isSpeaking = active.camera && this.faceSource === 'landmarks' && faceStatus.speaking;
    const grimace = active.camera ? Number(this.smoothedGrimace.toFixed(2)) : 0.11;
    const movement = active.camera ? Number(this.smoothedMovement.toFixed(2)) : 0.07;
    const rawPitch = active.mic ? Math.round(this.smoothedPitch) : 108;
    // Conversational speech (confirmed by live face-landmark articulation) must not
    // be misread as non-verbal pain moaning/screaming or broadband vocal spikes.
    const pitch = isSpeaking && active.mic ? Math.min(rawPitch, 165) : rawPitch;
    const thresholds = this.tracker.getThresholds();
    const dt = Math.max(0, dtSec);
    if (isSpeaking) {
      this.sustained = Number(Math.max(0, this.sustained - dt * 1.5).toFixed(1));
      this.extremeMotionSec = Math.max(0, this.extremeMotionSec - 2 * dt);
      this.multiCueSec = Math.max(0, this.multiCueSec - 2 * dt);
      this.restlessSec = Math.max(0, this.restlessSec - 0.5 * dt);
    } else {
      this.sustained = updateSustainedDuration(
        this.sustained,
        { grimace_score: grimace, movement_velocity: movement, audio_pitch_hz: pitch },
        dtSec,
        thresholds
      );
      // Own timers: rise while the condition holds, fall fast when it stops.
      this.extremeMotionSec =
        movement > thresholds.criticalMovementVelocity
          ? this.extremeMotionSec + dt
          : Math.max(0, this.extremeMotionSec - 2 * dt);
      const highCues = [
        grimace >= thresholds.highGrimaceScore,
        movement >= thresholds.highMovementVelocity,
        pitch >= CLINICAL_THRESHOLDS.highAudioPitchHz,
      ].filter(Boolean).length;
      this.multiCueSec = highCues >= 2 ? this.multiCueSec + dt : Math.max(0, this.multiCueSec - 2 * dt);
      this.restlessSec =
        movement >= thresholds.mediumMovementVelocity
          ? Math.min(30, this.restlessSec + dt)
          : Math.max(0, this.restlessSec - 0.5 * dt);
    }

    const payload: EdgeSignalPayload = {
      grimace_score: grimace,
      movement_velocity: movement,
      audio_pitch_hz: pitch,
      duration_sec: this.sustained,
      extreme_motion_sec: Number(this.extremeMotionSec.toFixed(1)),
      multi_cue_sec: Number(this.multiCueSec.toFixed(1)),
    };
    if (active.camera) {
      payload.camera_mode = active.mic ? 'webcam_with_mic' : 'cctv_vision_only';
      const life = this.responsiveness.status();
      const pose = this.pose.status();
      if (pose.fallDetected) {
        payload.anomaly_type = 'BED_FALL';
        payload.vertical_drop = 0.25;
        payload.in_bed_zone = false;
        if (pose.posture === 'LYING') payload.posture_anomaly = 'LYING_ON_FLOOR';
      } else if (isSpeaking) {
        payload.is_speaking = true;
        payload.anomaly_type = 'NORMAL';
      } else if (life.phase === 'unresponsive') {
        payload.anomaly_type = 'UNRESPONSIVE';
        payload.stimulus_result = 'NO_RESPONSE';
        payload.stillness_sec = life.secondsWithoutSign;
      } else {
        // A one-off movement spike (gesturing, turning to talk) is labelled NORMAL so the
        // rules log it quietly; restlessness that keeps coming back (bursts add up in
        // restlessSec) is not, and alerts as before. Face and voice cues always count.
        if (movement >= thresholds.mediumMovementVelocity && this.restlessSec < 1.5) payload.anomaly_type = 'NORMAL';
        if (life.phase === 'checking') {
          payload.stimulus_result = 'PENDING';
          payload.stillness_sec = life.secondsWithoutSign;
        }
      }
      const vision = this.visionState();
      if (!isSpeaking && vision.confirmed && vision.confirmed !== 'none' && vision.latest) {
        payload.vision_level = vision.confirmed;
        payload.vision_summary = vision.latest.summary;
      }
    }
    return { payload, thresholds };
  }

  /** A nurse checked the patient: clear latched alarms (unresponsive, fall). */
  acknowledge(nowSec = this.clockSec): void {
    this.responsiveness.acknowledge(nowSec);
    this.pose.clearFall();
    this.vision.history = [];
    this.sustained = 0;
    this.extremeMotionSec = 0;
    this.multiCueSec = 0;
    this.restlessSec = 0;
  }

  calibrateNeutralFace(): boolean {
    // Landmark face: start a fresh 3 s neutral-face calibration.
    this.face.recalibrate();
    if (this.latestRawEdge <= 2) return true;
    this.baselineEdge = this.latestRawEdge;
    this.tracker.resetFacialBaseline(this.latestRawEdge);
    this.smoothedGrimace = 0.1;
    this.sustained = 0;
    this.calibrated = true;
    return true;
  }

  resetDuration(): void {
    this.sustained = 0;
    this.extremeMotionSec = 0;
    this.multiCueSec = 0;
  }

  resetCamera(): void {
    this.baselineEdge = null;
    this.calibrated = false;
    this.face.recalibrate();
    this.pose.reset();
    this.responsiveness.reset();
    this.vision.history = [];
    this.landmarkFreshFrames = 0;
    this.poseFreshFrames = 0;
    this.lastBlendshapes = null;
    this.lastAudio = null;
    this.extremeMotionSec = 0;
    this.multiCueSec = 0;
  }

  reset(): void {
    this.tracker.reset();
    this.resetCamera();
    this.sustained = 0;
  }
}

export interface VisionFrameMetrics {
  movementVelocity: number;
  grimaceScore: number;
  rawEdgeEnergy: number;
  roiFlux: number; // facial ROI micro-movement (contraction) flux
  motionBands: number[]; // 12 spatial activity bars (0..1) for real-time visualizer
}

/** Grimace score from facial edge energy vs a resting-face baseline (null = uncalibrated). */
export function grimaceFromEdge(
  rawEdgeEnergy: number,
  roiFlux: number,
  baselineEdgeEnergy: number | null
): number {
  if (baselineEdgeEnergy !== null && baselineEdgeEnergy > 2) {
    // Relative tension rise over calibrated calm face + facial micro-movement contraction
    const tensionDelta = Math.max(0, (rawEdgeEnergy - baselineEdgeEnergy) / (baselineEdgeEnergy * 0.65));
    const contractionFlux = Math.min(1, roiFlux / 20);
    return Math.min(1, Math.max(0.06, 0.1 + tensionDelta * 0.68 + contractionFlux * 0.32));
  }
  // Uncalibrated heuristic combining facial contrast tension and central facial contraction flux
  const normalizedEdge = Math.min(1, Math.max(0, (rawEdgeEnergy - 10) / 48));
  const contractionFlux = Math.min(1, roiFlux / 22);
  return Math.min(1, Math.max(0.05, normalizedEdge * 0.55 + contractionFlux * 0.45));
}

/**
 * Estimates fundamental vocalization pitch (Hz) from a time-domain Web Audio buffer
 * using normalized autocorrelation over human distress vocal range (80 - 950 Hz).
 */
export function detectPitchAutocorrelation(
  buffer: Float32Array,
  sampleRate: number,
  options?: { noiseFloorRms?: number }
): AudioFrameMetrics {
  const size = buffer.length;
  if (size < 64 || sampleRate <= 0) {
    return { pitchHz: 0, rms: 0, isVocalizing: false };
  }

  let sumSquares = 0;
  for (let i = 0; i < size; i++) {
    const sample = buffer[i];
    sumSquares += sample * sample;
  }
  const rms = Math.sqrt(sumSquares / size);
  const rmsFloor = Math.max(0.015, options?.noiseFloorRms ?? 0.015);

  // Noise floor gate prevents ambient room hiss from generating false pitch anomalies
  if (rms < rmsFloor) {
    return { pitchHz: 0, rms: Number(rms.toFixed(4)), isVocalizing: false };
  }

  const minLag = Math.max(2, Math.floor(sampleRate / 950));
  const maxLag = Math.min(Math.floor(size / 2), Math.floor(sampleRate / 80));
  const correlations = new Float32Array(maxLag + 2);

  // Compute normalized autocorrelation across human vocalization range (80 - 950 Hz)
  let globalMaxCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let cross = 0;
    let normA = 0;
    let normB = 0;
    const limit = size - lag;
    for (let i = 0; i < limit; i++) {
      const a = buffer[i];
      const b = buffer[i + lag];
      cross += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const corr = denom > 1e-8 ? cross / denom : 0;
    correlations[lag] = corr;
    if (corr > globalMaxCorr) {
      globalMaxCorr = corr;
    }
  }

  // Require periodic harmonic structure to distinguish vocalization from broadband clatter
  if (globalMaxCorr < 0.35) {
    const broadbandThreshold = options?.noiseFloorRms
      ? Math.max(0.08, rmsFloor * 3.0)
      : 0.08;
    const broadbandEstimate =
      rms > broadbandThreshold ? Math.round(180 + Math.min(1, rms) * 160) : 0;
    return {
      pitchHz: broadbandEstimate,
      rms: Number(rms.toFixed(4)),
      isVocalizing: broadbandEstimate > 0,
    };
  }

  // Pick the FIRST strong local peak (prevents locking onto 2T/3T sub-harmonics)
  const peakThreshold = Math.max(0.4, globalMaxCorr * 0.88);
  let bestLag = -1;
  let passedDip = false;
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    if (correlations[lag] < 0.2) {
      passedDip = true;
    }
    if (
      passedDip &&
      correlations[lag] >= peakThreshold &&
      correlations[lag] >= correlations[lag - 1] &&
      correlations[lag] >= correlations[lag + 1]
    ) {
      bestLag = lag;
      break;
    }
  }

  // Fallback to global peak if signal stayed above dip threshold within minLag..maxLag
  if (bestLag === -1) {
    let maxVal = -1;
    for (let lag = minLag; lag <= maxLag; lag++) {
      if (correlations[lag] > maxVal) {
        maxVal = correlations[lag];
        bestLag = lag;
      }
    }
  }

  // Parabolic interpolation around peak lag for sub-sample accuracy
  let refinedLag = bestLag;
  if (bestLag > minLag && bestLag < maxLag) {
    const prev = correlations[bestLag - 1];
    const curr = correlations[bestLag];
    const next = correlations[bestLag + 1];
    const denom = prev - 2 * curr + next;
    if (Math.abs(denom) > 1e-6) {
      refinedLag = bestLag + (0.5 * (prev - next)) / denom;
    }
  }

  const pitchHz = Math.round(Math.min(1200, Math.max(70, sampleRate / refinedLag)));
  return {
    pitchHz,
    rms: Number(rms.toFixed(4)),
    isVocalizing: true,
  };
}

/**
 * Extracts normalized luminance grayscale array from RGBA ImageData.
 */
export function extractGrayscale(rgba: Uint8ClampedArray, pixelCount: number): Uint8Array {
  const gray = new Uint8Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 4;
    gray[i] = Math.round(0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]);
  }
  return gray;
}

/**
 * Computes frame-to-frame optical motion velocity (0.0-1.0) and facial ROI grimace tension
 * (0.0-1.0) relative to an optional calibrated resting baseline.
 */
export function computeFrameMotionAndGrimace(
  prevGray: Uint8Array | null,
  currGray: Uint8Array,
  width: number,
  height: number,
  baselineEdgeEnergy: number | null = null
): VisionFrameMetrics {
  const totalPixels = width * height;
  if (totalPixels === 0 || currGray.length < totalPixels) {
    return {
      movementVelocity: 0,
      roiFlux: 0,
      grimaceScore: 0,
      rawEdgeEnergy: 0,
      motionBands: Array(12).fill(0),
    };
  }

  // 1. Optical frame-differencing movement velocity across full frame & 12 spatial columns
  const bandCount = 12;
  const bandTotals = new Float32Array(bandCount);
  const bandCounts = new Float32Array(bandCount);
  let activeDiffSum = 0;

  if (prevGray && prevGray.length === currGray.length) {
    for (let y = 0; y < height; y++) {
      const rowOffset = y * width;
      for (let x = 0; x < width; x++) {
        const diff = Math.abs(currGray[rowOffset + x] - prevGray[rowOffset + x]);
        // Gate out low-level webcam sensor grain (< 14/255)
        const gated = diff > 14 ? diff - 14 : 0;
        activeDiffSum += gated;

        const band = Math.min(bandCount - 1, Math.floor((x / width) * bandCount));
        bandTotals[band] += gated;
        bandCounts[band] += 1;
      }
    }
  }

  const meanDiff = activeDiffSum / totalPixels;
  // Calibrated so calm posture reads ~0.04-0.12, restlessness ~0.45-0.68, extreme agitation >0.85
  const movementVelocity = Number(Math.min(1, meanDiff / 22).toFixed(3));

  const motionBands = Array.from({ length: bandCount }, (_, idx) => {
    const avg = bandCounts[idx] > 0 ? bandTotals[idx] / bandCounts[idx] : 0;
    return Number(Math.min(1, avg / 26).toFixed(3));
  });

  // 2. Central facial ROI (brow/eyes + nose/mouth furrow tension gradient energy)
  const roiX0 = Math.floor(width * 0.28);
  const roiX1 = Math.floor(width * 0.72);
  const roiY0 = Math.floor(height * 0.18);
  const roiY1 = Math.floor(height * 0.78);

  let gradientSum = 0;
  let roiMotionSum = 0;
  let roiPixels = 0;

  for (let y = roiY0; y < roiY1 - 1; y++) {
    const row = y * width;
    for (let x = roiX0; x < roiX1 - 1; x++) {
      const c = currGray[row + x];
      const gx = Math.abs(currGray[row + x + 1] - c);
      const gy = Math.abs(currGray[row + x + width] - c);
      gradientSum += gx + gy;
      if (prevGray && prevGray.length === currGray.length) {
        const d = Math.abs(c - prevGray[row + x]);
        if (d > 12) roiMotionSum += d - 12;
      }
      roiPixels++;
    }
  }

  const rawEdgeEnergy = roiPixels > 0 ? gradientSum / roiPixels : 0;
  const roiFlux = roiPixels > 0 ? roiMotionSum / roiPixels : 0;

  const grimaceScore = grimaceFromEdge(rawEdgeEnergy, roiFlux, baselineEdgeEnergy);

  return {
    movementVelocity,
    grimaceScore: Number(grimaceScore.toFixed(3)),
    rawEdgeEnergy: Number(rawEdgeEnergy.toFixed(2)),
    roiFlux: Number(roiFlux.toFixed(3)),
    motionBands,
  };
}

/**
 * Updates sustained anomaly duration (duration_sec) from live sensor frames.
 */
export function updateSustainedDuration(
  prevDurationSec: number,
  signal: { grimace_score: number; movement_velocity: number; audio_pitch_hz: number },
  dtSec: number,
  thresholds?: Pick<AdaptiveThresholds, 'mediumGrimaceScore' | 'mediumMovementVelocity'>
): number {
  const medGrimace = thresholds?.mediumGrimaceScore ?? CLINICAL_THRESHOLDS.mediumGrimaceScore;
  const medMove = thresholds?.mediumMovementVelocity ?? CLINICAL_THRESHOLDS.mediumMovementVelocity;

  const isAnomalous =
    signal.grimace_score >= medGrimace ||
    signal.movement_velocity >= medMove ||
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz;

  if (isAnomalous) {
    return Number(Math.min(3600, prevDurationSec + Math.max(0, dtSec)).toFixed(1));
  }

  // Decay smoothly back to 0 when patient returns to calm resting state
  return Number(Math.max(0, prevDurationSec - Math.max(0, dtSec) * 1.5).toFixed(1));
}
