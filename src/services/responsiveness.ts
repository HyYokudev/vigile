/**
 * Silent-emergency detector for the browser dashboard (webcam / phone camera).
 *
 * The question it answers is not "is the patient moving?" (a sleeping patient barely
 * moves) but "has the patient shown ANY sign of life lately?":
 *   - a blink (eyes close and re-open within a second)
 *   - eyes opening after being closed
 *   - gaze or expression changing (eye-look / brow / mouth blendshapes)
 *   - the body moving its parts relative to each other (pose), or clear movement
 *
 * A real person, awake or asleep, shows these all the time: people blink every few
 * seconds, eyes move while reading, sleepers shift. A collapsed patient - or a
 * PHOTO of one held up to the camera - shows none: perfectly still eyes and face.
 * Moving the photo around does not count, because only movement of face parts
 * relative to each other is measured, not the whole picture sliding.
 *
 * No sign of life for `triggerSec` -> Active Stimulus Check: the dashboard asks the
 * patient out loud to move a hand or open their eyes, then watches for `windowSec`.
 *   any sign of life  -> RESPONDED (no alarm; re-check after a cooldown)
 *   nothing           -> NO_RESPONSE (CRITICAL, latched until a sign of life or a nurse
 *                        acknowledges it)
 * Other detectors (Gemini vision, a fall) can ask for a check straight away.
 */

import type { Blendshapes } from './faceMetrics';

export type ResponsivenessPhase = 'idle' | 'watching' | 'checking' | 'unresponsive';
export type LifeSign = 'blink' | 'eyes-opened' | 'expression' | 'speaking' | 'body' | 'movement';
export type ResponsivenessEvent =
  | { type: 'check-started'; reason: string }
  | { type: 'responded'; sign: LifeSign }
  | { type: 'no-response'; reason: string }
  | { type: 'recovered'; sign: LifeSign };

export interface LifeFrame {
  t: number;
  /** Face blendshapes when a face is visible this frame, else null. */
  blendshapes: Blendshapes | null;
  /** Pose visible this frame. */
  poseVisible: boolean;
  /** Pose movement of limbs/head relative to the torso (torso-lengths, smoothed), or null. */
  poseMotion: number | null;
  /** Whole-frame movement after room-noise compensation (0..1). */
  bodyMotion: number;
  /** True when live face/speech tracking detects active speaking (conscious communication). */
  speaking?: boolean;
}

export interface ResponsivenessStatus {
  phase: ResponsivenessPhase;
  /** Seconds since the last sign of life (0 when nobody is in view). */
  secondsWithoutSign: number;
  /** Seconds left in a running Stimulus Check. */
  checkSecondsLeft: number | null;
  eyesClosed: boolean | null;
  lastSign: LifeSign | null;
  /** Why the current check / alarm started. */
  reason: string | null;
  personVisible: boolean;
}

export interface ResponsivenessOptions {
  /** No sign of life this long -> Stimulus Check. */
  triggerSec?: number;
  /** How long to wait for a response after the check starts (prompt is ~7 s). */
  windowSec?: number;
  /** After a response, no automatic re-check for this long. */
  cooldownSec?: number;
}

/** Face parts whose change means "alive and doing something" (not head pose). */
const ACTIVITY_KEYS = [
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'browInnerUp',
  'browDownLeft',
  'browDownRight',
  'browOuterUpLeft',
  'browOuterUpRight',
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthPucker',
  'mouthFunnel',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthLeft',
  'mouthRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'cheekPuff',
];

/** Change of a face part (vs its own 1.5 s average) that counts as activity. */
export const EXPRESSION_ACTIVITY_THRESHOLD = 0.12;
/** Pose parts moving relative to the torso by this much (torso lengths) = alive. */
export const POSE_ACTIVITY_THRESHOLD = 0.035;
/** Whole-frame movement this large = clearly moving (fallback when no face/pose). */
const BODY_ACTIVITY_THRESHOLD = 0.45;
/**
 * Blink thresholds are relative to the person's own resting eye level (some people's
 * relaxed eyes read 0.3-0.4 on a webcam: squinting, glasses, glare).
 */
const EYES_CLOSED_ABOVE_REST = 0.25;
const EYES_OPEN_ABOVE_REST = 0.12;
const MIN_EYES_CLOSED = 0.45;
const EYE_REST_TAU_SEC = 20;
const MAX_BLINK_SEC = 1.0;
const ACTIVITY_TAU_SEC = 1.5;
/** Signs in the first moment of a check are the patient's state before the prompt. */
const CHECK_GRACE_SEC = 0.8;
/** Nobody in view this long resets the clock (a new person must be watched afresh). */
const ABSENT_RESET_SEC = 3;

export class ResponsivenessMonitor {
  private readonly triggerSec: number;
  private readonly windowSec: number;
  private readonly cooldownSec: number;

  private phase: ResponsivenessPhase = 'idle';
  private lastSignAt: number | null = null;
  private lastSign: LifeSign | null = null;
  private lastT: number | null = null;
  private lastSeenAt: number | null = null;
  private cooldownUntil = -Infinity;
  private checkStartedAt: number | null = null;
  private reason: string | null = null;

  private eyesClosed: boolean | null = null;
  private eyesClosedSince: number | null = null;
  /** Slow average of the open-eye closure level (resting eyes). */
  private eyeRest: number | null = null;
  private ema: Record<string, number> = {};
  private personVisible = false;

  constructor(options: ResponsivenessOptions = {}) {
    this.triggerSec = options.triggerSec ?? 15;
    this.windowSec = options.windowSec ?? 12;
    this.cooldownSec = options.cooldownSec ?? 45;
  }

  /** Another detector (AI vision, fall) wants the patient checked now. */
  requestCheck(reason: string, t: number): ResponsivenessEvent[] {
    if (this.phase === 'checking' || this.phase === 'unresponsive') return [];
    if (!this.personVisible) return [];
    if (t < this.cooldownUntil - this.cooldownSec * 0.6) return []; // just answered one
    return this.startCheck(reason, t);
  }

  /** A nurse acknowledged the alarm / checked the patient. */
  acknowledge(t: number): void {
    this.phase = this.personVisible ? 'watching' : 'idle';
    this.checkStartedAt = null;
    this.reason = null;
    this.lastSignAt = t;
    this.cooldownUntil = t + this.cooldownSec;
  }

  reset(): void {
    this.phase = 'idle';
    this.lastSignAt = null;
    this.lastSign = null;
    this.lastT = null;
    this.lastSeenAt = null;
    this.cooldownUntil = -Infinity;
    this.checkStartedAt = null;
    this.reason = null;
    this.eyesClosed = null;
    this.eyesClosedSince = null;
    this.eyeRest = null;
    this.ema = {};
    this.personVisible = false;
  }

  update(f: LifeFrame): ResponsivenessEvent[] {
    const dt = this.lastT === null ? 0 : Math.min(1, Math.max(0, f.t - this.lastT));
    this.lastT = f.t;
    const visible = f.blendshapes !== null || f.poseVisible;

    if (!visible) {
      // Out of view: nothing to judge. (Falls out of view are the pose detector's job.)
      if (this.lastSeenAt !== null && f.t - this.lastSeenAt > ABSENT_RESET_SEC && this.phase !== 'unresponsive') {
        this.personVisible = false;
        if (this.phase === 'checking') {
          this.checkStartedAt = null;
          this.reason = null;
        }
        this.phase = 'idle';
        this.lastSignAt = null;
        this.ema = {};
        this.eyesClosed = null;
        this.eyesClosedSince = null;
      }
      return [];
    }
    this.lastSeenAt = f.t;
    if (!this.personVisible) {
      this.personVisible = true;
      if (this.phase === 'idle') this.phase = 'watching';
      this.lastSignAt = f.t; // someone just came into view: start their clock now
    }

    const sign = this.detectSign(f, dt);
    if (sign) {
      this.lastSign = sign;
      this.lastSignAt = f.t;
    }
    return this.step(f.t, sign);
  }

  private detectSign(f: LifeFrame, dt: number): LifeSign | null {
    let sign: LifeSign | null = f.speaking ? 'speaking' : null;
    const bs = f.blendshapes;
    if (bs) {
      const closure = ((bs.eyeBlinkLeft ?? 0) + (bs.eyeBlinkRight ?? 0)) / 2;
      const rest = this.eyeRest ?? Math.min(closure, 0.3);
      const closedAt = Math.max(MIN_EYES_CLOSED, rest + EYES_CLOSED_ABOVE_REST);
      const openAt = Math.min(closedAt - 0.08, rest + EYES_OPEN_ABOVE_REST);
      if (this.eyesClosed !== true && closure < closedAt - 0.05) {
        const k = dt > 0 ? 1 - Math.exp(-dt / EYE_REST_TAU_SEC) : 0.2;
        this.eyeRest = this.eyeRest === null ? closure : this.eyeRest + k * (closure - this.eyeRest);
      }
      if (this.eyesClosed !== true && closure >= closedAt) {
        this.eyesClosed = true;
        this.eyesClosedSince = f.t;
      } else if (this.eyesClosed !== false && closure <= openAt) {
        const closedFor = this.eyesClosedSince === null ? null : f.t - this.eyesClosedSince;
        if (this.eyesClosed === true && closedFor !== null) {
          sign = closedFor <= MAX_BLINK_SEC ? 'blink' : 'eyes-opened';
        }
        this.eyesClosed = false;
        this.eyesClosedSince = null;
      }
      // Face parts changing against their own recent average.
      const a = dt > 0 ? 1 - Math.exp(-dt / ACTIVITY_TAU_SEC) : 1;
      let activity = 0;
      for (const key of ACTIVITY_KEYS) {
        const v = bs[key];
        if (!Number.isFinite(v)) continue;
        const prev = this.ema[key];
        if (prev === undefined) {
          this.ema[key] = v;
          continue;
        }
        activity = Math.max(activity, Math.abs(v - prev));
        this.ema[key] = prev + a * (v - prev);
      }
      if (!sign && activity >= EXPRESSION_ACTIVITY_THRESHOLD) sign = 'expression';
    }
    if (!sign && f.poseMotion !== null && f.poseMotion >= POSE_ACTIVITY_THRESHOLD) sign = 'body';
    if (!sign && f.bodyMotion >= BODY_ACTIVITY_THRESHOLD) sign = 'movement';
    return sign;
  }

  private step(t: number, sign: LifeSign | null): ResponsivenessEvent[] {
    switch (this.phase) {
      case 'watching': {
        const quietFor = t - (this.lastSignAt ?? t);
        if (quietFor >= this.triggerSec && t >= this.cooldownUntil) {
          const what = this.eyesClosed ? 'eyes closed and no movement' : 'no blinking, eye or body movement';
          return this.startCheck(`${what} for ${Math.round(quietFor)} s`, t);
        }
        return [];
      }
      case 'checking': {
        const started = this.checkStartedAt ?? t;
        if (sign && t - started >= CHECK_GRACE_SEC) {
          this.phase = 'watching';
          this.checkStartedAt = null;
          this.reason = null;
          this.cooldownUntil = t + this.cooldownSec;
          return [{ type: 'responded', sign }];
        }
        if (t - started >= this.windowSec) {
          this.phase = 'unresponsive';
          return [{ type: 'no-response', reason: this.reason ?? 'no response' }];
        }
        return [];
      }
      case 'unresponsive': {
        if (sign) {
          this.phase = 'watching';
          this.checkStartedAt = null;
          this.reason = null;
          this.cooldownUntil = t + this.cooldownSec;
          return [{ type: 'recovered', sign }];
        }
        return [];
      }
      default:
        return [];
    }
  }

  private startCheck(reason: string, t: number): ResponsivenessEvent[] {
    this.phase = 'checking';
    this.checkStartedAt = t;
    this.reason = reason;
    return [{ type: 'check-started', reason }];
  }

  status(): ResponsivenessStatus {
    const t = this.lastT ?? 0;
    return {
      phase: this.phase,
      secondsWithoutSign:
        this.personVisible && this.lastSignAt !== null ? Number(Math.max(0, t - this.lastSignAt).toFixed(1)) : 0,
      checkSecondsLeft:
        this.phase === 'checking' && this.checkStartedAt !== null
          ? Number(Math.max(0, this.windowSec - (t - this.checkStartedAt)).toFixed(1))
          : null,
      eyesClosed: this.eyesClosed,
      lastSign: this.lastSign,
      reason: this.reason,
      personVisible: this.personVisible,
    };
  }
}
