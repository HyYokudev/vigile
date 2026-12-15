import test from 'node:test';
import assert from 'node:assert/strict';
import { PoseTracker, type PosePoint } from './poseMetrics';

/** A standing/sitting person: shoulders at `sy`, hips 0.3 below; optional lying (rotated 90 deg). */
function body(opts: { sy?: number; lying?: boolean; armOffset?: number; shift?: number; hips?: boolean } = {}): PosePoint[] {
  const sy = opts.sy ?? 0.4;
  const shift = opts.shift ?? 0;
  const pts: PosePoint[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0.1 }));
  const set = (i: number, x: number, y: number) => (pts[i] = { x: x + shift, y, visibility: 0.95 });
  if (!opts.lying) {
    set(0, 0.5, sy - 0.15); // nose
    set(11, 0.42, sy);
    set(12, 0.58, sy);
    set(13, 0.38, sy + 0.12 + (opts.armOffset ?? 0));
    set(14, 0.62, sy + 0.12);
    set(15, 0.37, sy + 0.24 + (opts.armOffset ?? 0));
    set(16, 0.63, sy + 0.24);
    if (opts.hips !== false) {
      set(23, 0.45, sy + 0.3);
      set(24, 0.55, sy + 0.3);
    }
  } else {
    // lying: head to the left, torso horizontal at height sy
    set(0, 0.2, sy);
    set(11, 0.32, sy - 0.05);
    set(12, 0.32, sy + 0.05);
    set(13, 0.42, sy - 0.08);
    set(14, 0.42, sy + 0.08);
    set(15, 0.52, sy - 0.08);
    set(16, 0.52, sy + 0.08);
    set(23, 0.6, sy - 0.04);
    set(24, 0.6, sy + 0.04);
  }
  return pts;
}

function run(tr: PoseTracker, from: number, sec: number, f: (t: number) => PosePoint[] | null) {
  let fall = false;
  let t = from;
  for (; t < from + sec - 1e-9; t += 0.1) fall = tr.update(f(t), t).fall || fall;
  return { t, fall };
}

test('upright and lying postures', () => {
  const a = new PoseTracker();
  run(a, 0, 1, () => body());
  assert.equal(a.status().posture, 'UPRIGHT');
  const b = new PoseTracker();
  run(b, 0, 1, () => body({ lying: true }));
  assert.equal(b.status().posture, 'LYING');
  // laptop webcam: no hips in view, still upright from the head over the shoulders
  const c = new PoseTracker();
  run(c, 0, 1, () => body({ hips: false }));
  assert.equal(c.status().posture, 'UPRIGHT');
});

test('a photo shaken by hand has ~no limb motion; a moving arm does', () => {
  const photo = new PoseTracker();
  run(photo, 0, 3, (t) => body({ shift: 0.03 * Math.sin(t * 9) }));
  assert.ok((photo.status().limbMotion ?? 1) < 0.01, `photo ${photo.status().limbMotion}`);
  const alive = new PoseTracker();
  run(alive, 0, 3, (t) => body({ armOffset: 0.06 * Math.sin(t * 4) }));
  assert.ok((alive.status().limbMotion ?? 0) > 0.035, `arm ${alive.status().limbMotion}`);
});

test('fall: fast drop then lying -> fall confirmed after 3 s', () => {
  const tr = new PoseTracker();
  const a = run(tr, 0, 2, () => body({ sy: 0.3 }));
  const b = run(tr, a.t, 0.6, (t) => body({ sy: 0.3 + (t - a.t) * 0.8 }));
  const c = run(tr, b.t, 4, () => body({ lying: true, sy: 0.85 }));
  assert.equal(c.fall, true);
  assert.equal(tr.status().fallDetected, true);
});

test('fall out of view counts; bending down and back up does not', () => {
  const tr = new PoseTracker();
  const a = run(tr, 0, 2, () => body({ sy: 0.3 }));
  const b = run(tr, a.t, 0.5, (t) => body({ sy: 0.3 + (t - a.t) * 1.0 }));
  const c = run(tr, b.t, 4, () => null);
  assert.equal(c.fall, true);

  const bend = new PoseTracker();
  const d = run(bend, 0, 2, () => body({ sy: 0.3 }));
  const e = run(bend, d.t, 0.5, (t) => body({ sy: 0.3 + (t - d.t) * 1.0 }));
  const f = run(bend, e.t, 1.5, () => null);
  const g = run(bend, f.t, 3, () => body({ sy: 0.3 }));
  assert.equal(e.fall || f.fall || g.fall, false);
});

test('sitting down slowly is not a fall', () => {
  const tr = new PoseTracker();
  const a = run(tr, 0, 1, () => body({ sy: 0.3 }));
  const b = run(tr, a.t, 3, (t) => body({ sy: 0.3 + (t - a.t) * 0.1 }));
  const c = run(tr, b.t, 4, () => body({ sy: 0.6 }));
  assert.equal(b.fall || c.fall, false);
});
