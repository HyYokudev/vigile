/**
 * Body signals from MediaPipe Pose Landmarker (33 points, normalised image coords).
 *
 *  - posture: UPRIGHT / LYING from the torso angle (hips -> shoulders), or, when the
 *    hips are out of frame (laptop webcam), from the head's position next to the
 *    shoulders rather than above them.
 *  - limb motion: how much the head, arms and hips move RELATIVE TO THE TORSO, in torso
 *    lengths. Moving the whole camera, or a photo held in a shaking hand, moves every
 *    point together and reads ~0; a living person's small movements do not.
 *  - fall: the shoulders drop fast (> 22% of the frame in under 1.2 s) and the person
 *    then stays low, lying, or out of view for 3 s. Leaning down to pick something up
 *    and coming back is not a fall.
 */

export interface PosePoint {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

export type PostureState = 'UPRIGHT' | 'LYING' | 'UNKNOWN';

export interface PoseStatus {
  visible: boolean;
  posture: PostureState;
  /** Torso angle from vertical in degrees (0 = upright, 90 = lying), null if unknown. */
  torsoAngleDeg: number | null;
  /** Limb/head motion relative to the torso (torso lengths, smoothed), null if not visible. */
  limbMotion: number | null;
  /** Shoulder height in the frame (0 top .. 1 bottom). */
  shoulderY: number | null;
  /** A fall was confirmed and is latched until reset/acknowledge. */
  fallDetected: boolean;
  fallReason: string | null;
}

const VIS = 0.5;
const LYING_DEG = 55;
const DROP_FRACTION = 0.22;
const DROP_WINDOW_SEC = 1.2;
const CONFIRM_SEC = 3;
const LOW_SHOULDER_Y = 0.75;
const MOTION_TAU_SEC = 0.6;
const MOTION_SMOOTH_TAU_SEC = 0.5;
const TRACKED = [0, 11, 12, 13, 14, 15, 16, 23, 24]; // nose, shoulders, elbows, wrists, hips

function visible(p: PosePoint | undefined): p is PosePoint {
  return Boolean(p) && (p!.visibility ?? 1) >= VIS;
}

export class PoseTracker {
  private lastT: number | null = null;
  private shoulderHistory: { t: number; y: number }[] = [];
  private pendingFall: { at: number; fromY: number } | null = null;
  private fallLatched = false;
  private fallReason: string | null = null;
  private ema = new Map<number, { x: number; y: number }>();
  private motion: number | null = null;
  private lastVisibleAt: number | null = null;
  private status_: PoseStatus = {
    visible: false,
    posture: 'UNKNOWN',
    torsoAngleDeg: null,
    limbMotion: null,
    shoulderY: null,
    fallDetected: false,
    fallReason: null,
  };

  /** `aspect` = frame width / height, so angles are measured in real proportions. */
  update(points: PosePoint[] | null, t: number, aspect = 4 / 3): { status: PoseStatus; fall: boolean } {
    const dt = this.lastT === null ? 0 : Math.min(1, Math.max(0, t - this.lastT));
    this.lastT = t;
    let fallNow = false;

    const ls = points?.[11];
    const rs = points?.[12];
    const isVisible = Boolean(points) && visible(ls) && visible(rs);

    if (!isVisible || !ls || !rs || !points) {
      this.ema.clear();
      this.motion = null;
      fallNow = this.checkPendingFall(t, { visible: false, lying: false, shoulderY: null });
      this.status_ = {
        visible: false,
        posture: 'UNKNOWN',
        torsoAngleDeg: null,
        limbMotion: null,
        shoulderY: null,
        fallDetected: this.fallLatched,
        fallReason: this.fallReason,
      };
      return { status: this.status_, fall: fallNow };
    }
    this.lastVisibleAt = t;

    const sx = ((ls.x + rs.x) / 2) * aspect;
    const sy = (ls.y + rs.y) / 2;
    const lh = points[23];
    const rh = points[24];
    const nose = points[0];
    let angle: number | null = null;
    let torsoLen: number;
    const shoulderWidth = Math.hypot((ls.x - rs.x) * aspect, ls.y - rs.y);
    if (visible(lh) && visible(rh)) {
      const hx = ((lh.x + rh.x) / 2) * aspect;
      const hy = (lh.y + rh.y) / 2;
      const dx = sx - hx;
      const dy = sy - hy;
      torsoLen = Math.max(1e-3, Math.hypot(dx, dy));
      angle = (Math.atan2(Math.abs(dx), -dy) * 180) / Math.PI; // 0 = shoulders straight above hips
    } else {
      torsoLen = Math.max(1e-3, shoulderWidth * 1.4);
      if (visible(nose)) {
        const dx = nose.x * aspect - sx;
        const dy = nose.y - sy;
        // head above the shoulders = upright; head beside them = lying on the side/back
        angle = (Math.atan2(Math.abs(dx), -dy) * 180) / Math.PI;
      }
    }
    const lying = angle !== null && angle >= LYING_DEG;

    // ---- limb motion relative to the torso (rigid motion of the whole body cancels)
    const a = dt > 0 ? 1 - Math.exp(-dt / MOTION_TAU_SEC) : 1;
    // Largest single-part movement: one hand moving is a sign of life even if the rest is still.
    let maxMove = 0;
    let n = 0;
    for (const i of TRACKED) {
      const p = points[i];
      if (!visible(p)) {
        this.ema.delete(i);
        continue;
      }
      const rx = (p.x * aspect - sx) / torsoLen;
      const ry = (p.y - sy) / torsoLen;
      const prev = this.ema.get(i);
      if (!prev) {
        this.ema.set(i, { x: rx, y: ry });
        continue;
      }
      maxMove = Math.max(maxMove, Math.hypot(rx - prev.x, ry - prev.y));
      n++;
      this.ema.set(i, { x: prev.x + a * (rx - prev.x), y: prev.y + a * (ry - prev.y) });
    }
    if (n > 0) {
      const inst = maxMove;
      const b = dt > 0 ? 1 - Math.exp(-dt / MOTION_SMOOTH_TAU_SEC) : 1;
      this.motion = this.motion === null ? inst : this.motion + b * (inst - this.motion);
    }

    // ---- fall: fast drop of the shoulders, then low / lying / gone for 3 s
    this.shoulderHistory.push({ t, y: sy });
    while (this.shoulderHistory.length && this.shoulderHistory[0].t < t - DROP_WINDOW_SEC) this.shoulderHistory.shift();
    const highest = Math.min(...this.shoulderHistory.map((h) => h.y));
    if (!this.pendingFall && !this.fallLatched && sy - highest >= DROP_FRACTION) {
      this.pendingFall = { at: t, fromY: highest };
    }
    fallNow = this.checkPendingFall(t, { visible: true, lying, shoulderY: sy });

    this.status_ = {
      visible: true,
      posture: angle === null ? 'UNKNOWN' : lying ? 'LYING' : 'UPRIGHT',
      torsoAngleDeg: angle === null ? null : Number(angle.toFixed(1)),
      limbMotion: this.motion === null ? null : Number(this.motion.toFixed(4)),
      shoulderY: Number(sy.toFixed(3)),
      fallDetected: this.fallLatched,
      fallReason: this.fallReason,
    };
    return { status: this.status_, fall: fallNow };
  }

  private checkPendingFall(t: number, now: { visible: boolean; lying: boolean; shoulderY: number | null }): boolean {
    if (!this.pendingFall) return false;
    const stillDown =
      !now.visible ||
      now.lying ||
      (now.shoulderY !== null && (now.shoulderY >= LOW_SHOULDER_Y || now.shoulderY - this.pendingFall.fromY >= DROP_FRACTION * 0.7));
    if (!stillDown) {
      this.pendingFall = null; // got back up: not a fall
      return false;
    }
    if (t - this.pendingFall.at >= CONFIRM_SEC) {
      this.fallLatched = true;
      this.fallReason = !now.visible
        ? 'sudden drop, then out of view'
        : now.lying
          ? 'sudden drop, now lying down'
          : 'sudden drop, now low in the frame';
      this.pendingFall = null;
      return true;
    }
    return false;
  }

  status(): PoseStatus {
    return this.status_;
  }

  /** Nurse checked the patient: clear the fall latch. */
  clearFall(): void {
    this.fallLatched = false;
    this.fallReason = null;
    this.pendingFall = null;
  }

  reset(): void {
    this.lastT = null;
    this.shoulderHistory = [];
    this.pendingFall = null;
    this.fallLatched = false;
    this.fallReason = null;
    this.ema.clear();
    this.motion = null;
    this.lastVisibleAt = null;
  }
}
