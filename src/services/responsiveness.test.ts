import test from 'node:test';
import assert from 'node:assert/strict';
import { ResponsivenessMonitor, type ResponsivenessEvent } from './responsiveness';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296 - 0.5;
  };
}

type FaceFn = (t: number) => Record<string, number> | null;

/** 10 fps. `face` returns blendshapes (null = no face). Landmark jitter like MediaPipe on a still image. */
function run(
  m: ResponsivenessMonitor,
  from: number,
  seconds: number,
  face: FaceFn,
  opts: { pose?: boolean; poseMotion?: number; body?: number } = {},
  seed = 3
) {
  const j = rng(seed);
  const events: ResponsivenessEvent[] = [];
  let t = from;
  for (; t < from + seconds - 1e-9; t += 0.1) {
    const base = face(t);
    const bs = base
      ? Object.fromEntries(Object.entries(base).map(([k, v]) => [k, Math.max(0, v + j() * 0.03)]))
      : null;
    events.push(
      ...m.update({
        t,
        blendshapes: bs,
        poseVisible: opts.pose ?? false,
        poseMotion: opts.poseMotion ?? (opts.pose ? 0.005 : null),
        bodyMotion: opts.body ?? 0.05,
      })
    );
  }
  return { t, events };
}

const OPEN = { eyeBlinkLeft: 0.1, eyeBlinkRight: 0.1, eyeLookDownLeft: 0.2, eyeLookDownRight: 0.2, jawOpen: 0.03 };
const CLOSED = { ...OPEN, eyeBlinkLeft: 0.85, eyeBlinkRight: 0.85 };
const still: FaceFn = () => OPEN;
/** A living person: blinks every ~4 s and glances around. */
const alive: FaceFn = (t) => {
  const phase = t % 4;
  const blink = phase < 0.2 ? 0.8 : 0.1;
  const look = Math.floor(t / 2.5) % 2 === 0 ? 0.15 : 0.45;
  return { ...OPEN, eyeBlinkLeft: blink, eyeBlinkRight: blink, eyeLookDownLeft: look, eyeLookDownRight: look };
};

test('a living person (blinking, glancing) is never checked', () => {
  const m = new ResponsivenessMonitor();
  const r = run(m, 0, 120, alive);
  assert.deepEqual(r.events, []);
  assert.equal(m.status().phase, 'watching');
});

test('a sleeping person who shifts now and then is not alarmed', () => {
  const m = new ResponsivenessMonitor();
  // eyes closed, but the body shifts every 10 s
  const r = run(m, 0, 90, () => CLOSED, { pose: true, poseMotion: 0 });
  // with no movement at all a check is asked for (expected), but a shifting sleeper:
  const m2 = new ResponsivenessMonitor();
  const events: ResponsivenessEvent[] = [];
  for (let t = 0; t < 90; t += 0.1) {
    events.push(
      ...m2.update({ t, blendshapes: CLOSED, poseVisible: true, poseMotion: t % 10 < 0.3 ? 0.08 : 0.004, bodyMotion: 0.05 })
    );
  }
  assert.ok(r.events.some((e) => e.type === 'check-started'));
  assert.deepEqual(events, []);
});

test('a photo (perfectly still face) -> stimulus check -> no response -> unresponsive', () => {
  const m = new ResponsivenessMonitor();
  const r = run(m, 0, 30, still);
  const types = r.events.map((e) => e.type);
  assert.deepEqual(types, ['check-started', 'no-response']);
  assert.equal(m.status().phase, 'unresponsive');
});

test('a photo moved around by hand still counts as no response', () => {
  const m = new ResponsivenessMonitor();
  // the whole picture shakes (frame movement 0.2) but no face part moves
  const r = run(m, 0, 30, still, { body: 0.2 });
  assert.deepEqual(r.events.map((e) => e.type), ['check-started', 'no-response']);
});

test('patient answers the check by blinking or moving a hand', () => {
  const m = new ResponsivenessMonitor();
  const a = run(m, 0, 16, still);
  assert.deepEqual(a.events.map((e) => e.type), ['check-started']);
  const b = run(m, a.t, 4, alive);
  assert.equal(b.events[0]?.type, 'responded');
  assert.equal(m.status().phase, 'watching');

  const m2 = new ResponsivenessMonitor();
  const c = run(m2, 0, 16, () => CLOSED, { pose: true, poseMotion: 0.004 });
  assert.equal(c.events[0]?.type, 'check-started');
  const d = run(m2, c.t, 3, () => CLOSED, { pose: true, poseMotion: 0.09 });
  assert.equal(d.events[0]?.type, 'responded');
});

test('unresponsive latches until a sign of life, then recovers', () => {
  const m = new ResponsivenessMonitor();
  const a = run(m, 0, 40, still);
  assert.equal(m.status().phase, 'unresponsive');
  const b = run(m, a.t, 3, alive);
  assert.equal(b.events[0]?.type, 'recovered');
});

test('squinty resting eyes (0.4) still register blinks', () => {
  const m = new ResponsivenessMonitor();
  const squinty: FaceFn = (t) => {
    const blink = t % 4 < 0.2 ? 0.8 : 0.4;
    return { ...OPEN, eyeBlinkLeft: blink, eyeBlinkRight: blink };
  };
  const r = run(m, 0, 90, squinty);
  assert.deepEqual(r.events, []);
  assert.equal(m.status().lastSign, 'blink');
});

test('nobody in view: nothing happens; a newcomer gets a fresh clock', () => {
  const m = new ResponsivenessMonitor();
  const a = run(m, 0, 60, () => null);
  assert.deepEqual(a.events, []);
  const b = run(m, a.t, 10, still);
  assert.deepEqual(b.events, [], 'not checked before 15 s of their own');
});

test('AI vision can request a check at once', () => {
  const m = new ResponsivenessMonitor();
  const a = run(m, 0, 2, alive);
  const ev = m.requestCheck('AI vision: patient appears unresponsive', a.t);
  assert.equal(ev[0]?.type, 'check-started');
  assert.equal(m.status().phase, 'checking');
});

test('speaking counts as a clear sign of life and immediately answers a pending stimulus check', () => {
  const m = new ResponsivenessMonitor();
  const a = run(m, 0, 16, still);
  assert.equal(a.events[0]?.type, 'check-started');
  const events: ResponsivenessEvent[] = [];
  let t = a.t;
  for (let i = 0; i < 20; i++, t += 0.1) {
    events.push(
      ...m.update({
        t,
        blendshapes: OPEN,
        poseVisible: false,
        poseMotion: null,
        bodyMotion: 0.05,
        speaking: true,
      })
    );
  }
  assert.equal(events[0]?.type, 'responded');
  assert.equal(events[0]?.type === 'responded' ? events[0].sign : null, 'speaking');
  assert.equal(m.status().phase, 'watching');
  assert.equal(m.status().lastSign, 'speaking');
});
