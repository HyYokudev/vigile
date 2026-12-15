import test from 'node:test';
import assert from 'node:assert/strict';
import { FacePainEstimator, headAngles, type Blendshapes, type FaceEvent } from './faceMetrics';

// Deterministic jitter so runs are repeatable.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296 - 0.5;
  };
}

/** Blendshapes for a face; `units` sets both sides of each unit. */
function face(units: Partial<Record<string, number>>, jitter: () => number): Blendshapes {
  const pair = (name: string, v: number) => ({
    [`${name}Left`]: Math.max(0, v + jitter() * 0.04),
    [`${name}Right`]: Math.max(0, v + jitter() * 0.04),
  });
  return {
    ...pair('browDown', units.brow ?? 0.05),
    ...pair('cheekSquint', units.cheek ?? 0.05),
    ...pair('eyeSquint', units.squint ?? 0.12),
    ...pair('noseSneer', units.sneer ?? 0.02),
    ...pair('mouthUpperUp', units.lip ?? 0.03),
    ...pair('eyeBlink', units.blink ?? 0.08),
    ...pair('mouthStretch', units.stretch ?? 0.03),
    jawOpen: Math.max(0, (units.jaw ?? 0.02) + jitter() * 0.03),
  };
}

function yawMatrix(deg: number): number[] {
  const r = (deg * Math.PI) / 180;
  // column-major 4x4 rotation about Y
  return [Math.cos(r), 0, -Math.sin(r), 0, 0, 1, 0, 0, Math.sin(r), 0, Math.cos(r), 0, 0, 0, 0, 1];
}

/** Runs `seconds` of frames at 10 fps; returns the estimator, last score and events. */
function run(
  est: FacePainEstimator,
  from: number,
  seconds: number,
  units: (t: number) => Partial<Record<string, number>>,
  opts: { yaw?: number; noFace?: boolean; moving?: boolean; signature?: number[] } = {},
  seed = 1
) {
  const j = rng(seed);
  const events: FaceEvent[] = [];
  let t = from;
  for (; t < from + seconds; t += 0.1) {
    events.push(
      ...est.update(
        {
          blendshapes: opts.noFace ? null : face(units(t), j),
          matrix: yawMatrix(opts.yaw ?? 0),
          signature: opts.signature ?? null,
        },
        t,
        { bodyMoving: opts.moving }
      )
    );
  }
  return { t, score: est.status().grimace ?? 0, events };
}

const RELAXED = () => ({});
const CALIBRATE = (est: FacePainEstimator) => run(est, 0, 4, RELAXED);

test('head angle from the transform matrix', () => {
  assert.ok(Math.abs((headAngles(yawMatrix(40))?.yaw ?? 0) - 40) < 0.01);
  assert.equal(headAngles(null), null);
});

test('calibrates on a relaxed face, says so, and reads a relaxed face as ~0', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  assert.ok(cal.events.includes('calibration-started'));
  assert.ok(cal.events.includes('calibration-done'));
  const r = run(est, cal.t, 10, RELAXED);
  assert.ok(r.score < 0.1, `relaxed ${r.score}`);
});

test('a natural resting frown is the patient\'s neutral, not pain', () => {
  const resting = { brow: 0.3, squint: 0.35, cheek: 0.2 };
  const est = new FacePainEstimator();
  const cal = run(est, 0, 4, () => resting);
  const r = run(est, cal.t, 20, () => resting);
  assert.ok(r.score < 0.2, `resting frown ${r.score}`);
});

test('a clear pain grimace is HIGH and fires one sustained-pain event', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const r = run(est, cal.t, 8, () => ({ brow: 0.7, squint: 0.65, cheek: 0.5, sneer: 0.4, lip: 0.3 }));
  assert.ok(r.score >= 0.7, `pain ${r.score}`);
  assert.equal(r.events.filter((e) => e === 'sustained-pain').length, 1);
});

test('a moderate grimace is MEDIUM', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const r = run(est, cal.t, 5, () => ({ brow: 0.4, squint: 0.45 }));
  assert.ok(r.score >= 0.35 && r.score < 0.7, `moderate ${r.score}`);
});

test('a concentration frown alone (one unit) stays below MEDIUM', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const r = run(est, cal.t, 10, () => ({ brow: 0.75 }));
  assert.ok(r.score < 0.35, `frown only ${r.score}`);
});

test('sleeping (eyes closed, face relaxed) is not pain; eyes squeezed shut in pain is', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const sleep = run(est, cal.t, 10, () => ({ blink: 0.95 }));
  assert.ok(sleep.score < 0.15, `sleep ${sleep.score}`);
  const squeezed = run(est, sleep.t, 6, () => ({ blink: 0.95, brow: 0.6, squint: 0.6 }));
  assert.ok(squeezed.score >= 0.6, `squeezed ${squeezed.score}`);
});

test('talking (open jaw, moving mouth) is not pain', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const r = run(est, cal.t, 15, (t) => ({
    jaw: 0.35 + 0.3 * Math.abs(Math.sin(t * 6)),
    lip: 0.2 + 0.25 * Math.abs(Math.sin(t * 5)),
    stretch: 0.25,
  }));
  assert.ok(r.score < 0.35, `talking ${r.score}`);
});

test('head turned away: no invented score, last value held then fades', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const pain = run(est, cal.t, 4, () => ({ brow: 0.7, squint: 0.65, sneer: 0.4 }));
  // Turned 55 degrees: blendshapes are garbage (say, all max) but must be ignored.
  const turned = run(est, pain.t, 1, () => ({ brow: 1, squint: 1, sneer: 1, lip: 1 }), { yaw: 55 });
  assert.equal(est.status().reliable, false);
  assert.ok(Math.abs(turned.score - pain.score) < 0.05, 'held during the first 2 s');
  const away = run(est, turned.t, 10, RELAXED, { noFace: true });
  assert.ok(away.score < pain.score * 0.2, `faded ${away.score}`);
});

test('head MOVEMENT with a neutral expression stays low (the live-test failure)', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  // moving + small yaw swings, expression relaxed
  const j = rng(9);
  let t = cal.t;
  for (let i = 0; i < 150; i++, t += 0.1) {
    est.update({ blendshapes: face({}, j), matrix: yawMatrix(20 * Math.sin(i / 5)) }, t, { bodyMoving: true });
  }
  assert.ok((est.status().grimace ?? 0) < 0.15, `moving neutral ${est.status().grimace}`);
});

test('pain building slowly over 30 s is not learned away; 10 minutes later it still shows', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const strong = { brow: 0.65, squint: 0.6, cheek: 0.45, sneer: 0.35 };
  const ramp = run(est, cal.t, 30, (t) => {
    const k = Math.min(1, (t - cal.t) / 30);
    return { brow: 0.05 + 0.6 * k, squint: 0.12 + 0.48 * k, cheek: 0.05 + 0.4 * k, sneer: 0.02 + 0.33 * k };
  });
  assert.ok(ramp.score >= 0.6, `after ramp ${ramp.score}`);
  const long = run(est, ramp.t, 600, () => strong);
  assert.ok(long.score >= 0.6, `after 10 min ${long.score}`);
});

test('grimacing during calibration: pain is never learned as neutral, and shows at once', () => {
  const est = new FacePainEstimator();
  const pain = { brow: 0.7, squint: 0.7, cheek: 0.55, sneer: 0.45 };
  const cal = run(est, 0, 4, () => pain);
  assert.equal(est.status().calibrated, false, 'a grimacing face must not become the neutral');
  assert.equal(est.status().neutralSource, 'population');
  assert.ok(cal.score >= 0.6, `pain shows during calibration ${cal.score}`);
  const r = run(est, cal.t, 6, () => pain);
  assert.ok(r.score >= 0.6, `pain still shows ${r.score}`);
  assert.ok(r.events.includes('sustained-pain'));
});

test('a face is scored from the first second (no 0 while calibrating)', () => {
  const est = new FacePainEstimator();
  const r = run(est, 0, 1, () => ({ brow: 0.65, squint: 0.7, cheek: 0.5, sneer: 0.4 }));
  assert.ok(r.score >= 0.5, `first-second pain ${r.score}`);
  const relaxed = new FacePainEstimator();
  const r2 = run(relaxed, 0, 1, () => ({}));
  assert.ok(r2.score < 0.15, `first-second relaxed ${r2.score}`);
});

test('a different face (photo held up / new patient) drops the old neutral', () => {
  const est = new FacePainEstimator();
  const me = [0.36, 0.55, 0.62, 1.5, 0.3, 1.1];
  const other = [0.33, 0.66, 0.55, 1.33, 0.36, 1.0];
  // Person A has a strong resting frown: learned as their neutral.
  const cal = run(est, 0, 4, () => ({ brow: 0.3, squint: 0.4 }), { signature: me });
  assert.equal(est.status().calibrated, true);
  // A photo of someone else in pain appears: scored against the population, not A's frown.
  const r = run(est, cal.t, 3, () => ({ brow: 0.6, squint: 0.65, cheek: 0.45, sneer: 0.35 }), { signature: other });
  assert.ok(r.events.includes('new-face'), 'new face noticed');
  assert.equal(est.status().neutralSource, 'population');
  assert.ok(r.score >= 0.5, `other face's pain ${r.score}`);
  // Same person again with the same shape: no new-face event.
  const est2 = new FacePainEstimator();
  const c2 = run(est2, 0, 4, () => ({}), { signature: me });
  const r2 = run(est2, c2.t, 5, () => ({}), { signature: me.map((v) => v * 1.02) });
  assert.ok(!r2.events.includes('new-face'), 'same face kept');
});

test('neutral drift is slow and capped', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  // a relaxed face that sits slightly "tenser" for 10 min (fatigue, lighting)
  run(est, cal.t, 600, () => ({ brow: 0.14, squint: 0.2 }));
  assert.ok(est.status().neutralDrift <= 0.121, `drift ${est.status().neutralDrift}`);
});

test('recalibrate starts over', () => {
  const est = new FacePainEstimator();
  CALIBRATE(est);
  est.recalibrate();
  assert.equal(est.status().calibrated, false);
  assert.equal(est.status().grimace, null);
});

test('reports eye closure for the responsiveness check', () => {
  const est = new FacePainEstimator();
  run(est, 0, 1, () => ({ blink: 0.9 }));
  assert.ok((est.status().eyeClosure ?? 0) > 0.8);
});

test('animated talking with expressive brows, cheeks, squint, sneer, lip stretch and blinks never spikes facial distress', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const j = rng(42);
  let maxScore = 0;
  let speakingFrames = 0;
  const events: FaceEvent[] = [];
  let t = cal.t;

  // 20 s of very animated speech: syllables oscillating jaw 0.03..0.65 (including closed-mouth
  // consonants & brief 0.8 s pauses between sentences), expressive brow furrow, cheek raise,
  // eye squint, coupled noseSneer, wide lip stretch, speech lip shapes, and natural blinks.
  for (let i = 0; i < 200; i++, t += 0.1) {
    const inPause = t % 5 >= 4.2; // 0.8 s pause every 5 s
    const jaw = inPause ? 0.03 : 0.04 + 0.6 * Math.abs(Math.sin(t * 7.5));
    const blink = i % 30 < 2 ? 0.88 : 0.08;
    const bs: Blendshapes = {
      ...face(
        {
          brow: 0.45 + 0.15 * Math.sin(t * 2.1),
          cheek: 0.45,
          squint: 0.58,
          sneer: 0.3,
          lip: inPause ? 0.12 : 0.25 + 0.35 * Math.abs(Math.sin(t * 6.2)),
          stretch: inPause ? 0.1 : 0.35 + 0.2 * Math.abs(Math.cos(t * 5.1)),
          blink,
          jaw,
        },
        j
      ),
      mouthFunnel: inPause ? 0.02 : 0.35 * Math.abs(Math.sin(t * 4.3)),
      mouthPucker: inPause ? 0.02 : 0.3 * Math.abs(Math.cos(t * 3.7)),
      mouthLowerDownLeft: inPause ? 0.02 : 0.4 * Math.abs(Math.sin(t * 7.5)),
      mouthLowerDownRight: inPause ? 0.02 : 0.4 * Math.abs(Math.sin(t * 7.5)),
    };
    events.push(...est.update({ blendshapes: bs, matrix: yawMatrix(0) }, t));
    const st = est.status();
    if (st.grimace !== null) maxScore = Math.max(maxScore, st.grimace);
    if (st.speaking) speakingFrames++;
  }

  assert.ok(maxScore < 0.25, `animated talking peaked at ${maxScore} (must stay low/baseline)`);
  assert.ok(speakingFrames >= 180, `expected speaking detected across sequence, got ${speakingFrames}/200`);
  assert.equal(events.filter((e) => e === 'sustained-pain').length, 0);
});

test('smiling or laughing while talking never spikes facial pain', () => {
  const est = new FacePainEstimator();
  const cal = CALIBRATE(est);
  const j = rng(77);
  let maxScore = 0;
  let t = cal.t;

  for (let i = 0; i < 100; i++, t += 0.1) {
    const bs: Blendshapes = {
      ...face(
        {
          brow: 0.15,
          cheek: 0.6,
          squint: 0.68,
          sneer: 0.28,
          lip: 0.38,
          stretch: 0.42,
          jaw: 0.12 + 0.25 * Math.abs(Math.sin(t * 5)),
        },
        j
      ),
      mouthSmileLeft: 0.65,
      mouthSmileRight: 0.65,
    };
    est.update({ blendshapes: bs, matrix: yawMatrix(0) }, t);
    maxScore = Math.max(maxScore, est.status().grimace ?? 0);
  }
  assert.ok(maxScore < 0.25, `smiling/laughing peaked at ${maxScore}`);
});

test('talking with speech audio suppresses pain, but static pain grimace with high-pitch moan still detects HIGH pain', () => {
  const estTalk = new FacePainEstimator();
  const cal1 = CALIBRATE(estTalk);
  const j1 = rng(11);
  let maxTalk = 0;
  let t = cal1.t;
  for (let i = 0; i < 80; i++, t += 0.1) {
    // Subtle jaw movement + expressive face + normal conversational voice (190 Hz)
    const bs = face(
      {
        brow: 0.4,
        cheek: 0.4,
        squint: 0.5,
        sneer: 0.25,
        lip: 0.35,
        stretch: 0.35,
        jaw: 0.06 + 0.14 * Math.abs(Math.sin(t * 6)),
      },
      j1
    );
    estTalk.update({ blendshapes: bs, matrix: yawMatrix(0) }, t, {
      audioVocalizing: true,
      audioPitchHz: 190,
    });
    maxTalk = Math.max(maxTalk, estTalk.status().grimace ?? 0);
  }
  assert.ok(maxTalk < 0.25, `conversational speech with mic peaked at ${maxTalk}`);
  assert.equal(estTalk.status().speaking, true);

  // Genuine pain grimace + high-pitch moan (360 Hz) WITHOUT speech articulation
  const estPain = new FacePainEstimator();
  const cal2 = CALIBRATE(estPain);
  const j2 = rng(12);
  const events: FaceEvent[] = [];
  t = cal2.t;
  for (let i = 0; i < 80; i++, t += 0.1) {
    const bs = face({ brow: 0.7, squint: 0.65, cheek: 0.5, sneer: 0.4, lip: 0.3, jaw: 0.02 }, j2);
    events.push(
      ...estPain.update({ blendshapes: bs, matrix: yawMatrix(0) }, t, {
        audioVocalizing: true,
        audioPitchHz: 360,
      })
    );
  }
  assert.equal(estPain.status().speaking, false);
  assert.ok((estPain.status().grimace ?? 0) >= 0.7, `real pain + moan scored ${estPain.status().grimace}`);
  assert.equal(events.filter((e) => e === 'sustained-pain').length, 1);
});

test('talking during calibration does not corrupt neutral, and stopping speech then grimacing detects pain', () => {
  const est = new FacePainEstimator();
  // Talk right away during first 5 s before any calm baseline exists
  const talk = run(est, 0, 5, (t) => ({
    brow: 0.45,
    cheek: 0.45,
    squint: 0.55,
    sneer: 0.28,
    lip: 0.4,
    stretch: 0.4,
    jaw: 0.1 + 0.45 * Math.abs(Math.sin(t * 7)),
  }));
  assert.equal(est.status().calibrated, false, 'talking frames must not become neutral calibration');
  assert.ok(talk.score < 0.25, `talking before calibration scored ${talk.score}`);

  // Patient relaxes -> calibration completes cleanly
  const calm = run(est, talk.t, 6, RELAXED);
  assert.equal(est.status().calibrated, true);
  assert.ok(calm.score < 0.15, `calm after talking scored ${calm.score}`);

  // Patient then has a real sustained pain grimace -> detected cleanly
  const pain = run(est, calm.t, 8, () => ({ brow: 0.7, squint: 0.65, cheek: 0.5, sneer: 0.4, lip: 0.3 }));
  assert.equal(est.status().speaking, false);
  assert.ok(pain.score >= 0.7, `pain after speaking scored ${pain.score}`);
  assert.equal(pain.events.filter((e) => e === 'sustained-pain').length, 1);
});

test('frozen slack open mouth or closed lips is NOT speaking; static open-mouth pain moan + bared teeth still detects HIGH pain', () => {
  // 1. Motionless face with slack open jaw (0.25) and mouthClose (0.35) -> never speaking
  const estSlack = new FacePainEstimator();
  const cal1 = CALIBRATE(estSlack);
  const j1 = rng(101);
  let t = cal1.t;
  for (let i = 0; i < 60; i++, t += 0.1) {
    estSlack.update(
      {
        blendshapes: { ...face({ jaw: 0.25 }, j1), mouthClose: 0.35 },
        matrix: yawMatrix(0),
      },
      t
    );
  }
  assert.equal(estSlack.status().speaking, false, 'static slack jaw / mouthClose must not be speaking');

  // 2. Severe static pain grimace with open mouth (0.25), bared teeth (mouthLowerDown 0.35),
  //    and acute 400 Hz moan/scream -> NOT speaking, scores >= 0.7, fires sustained-pain.
  const estPain = new FacePainEstimator();
  const cal2 = CALIBRATE(estPain);
  const j2 = rng(102);
  const events: FaceEvent[] = [];
  t = cal2.t;
  for (let i = 0; i < 80; i++, t += 0.1) {
    events.push(
      ...estPain.update(
        {
          blendshapes: {
            ...face({ brow: 0.72, squint: 0.68, cheek: 0.55, sneer: 0.45, lip: 0.3, jaw: 0.25 }, j2),
            mouthLowerDownLeft: 0.35,
            mouthLowerDownRight: 0.35,
            mouthClose: 0.3,
          },
          matrix: yawMatrix(0),
        },
        t,
        { audioVocalizing: true, audioPitchHz: 400 }
      )
    );
  }
  assert.equal(estPain.status().speaking, false, 'static open-mouth pain moan must not be speaking');
  assert.ok((estPain.status().grimace ?? 0) >= 0.7, `open-mouth pain moan scored ${estPain.status().grimace}`);
  assert.equal(events.filter((e) => e === 'sustained-pain').length, 1);
});
