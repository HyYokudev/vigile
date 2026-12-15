import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AdaptiveBaselineTracker,
  computeFrameMotionAndGrimace,
  detectPitchAutocorrelation,
  updateSustainedDuration,
} from './mediaTelemetryService';

function generateSineWave(freqHz: number, sampleRate: number, length: number, amplitude = 0.4): Float32Array {
  const buf = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    buf[i] = amplitude * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
  }
  return buf;
}

test('detectPitchAutocorrelation accurately detects 360 Hz and 490 Hz vocal tones and gates silence', () => {
  const sampleRate = 48000;

  const silence = new Float32Array(2048);
  const silentRes = detectPitchAutocorrelation(silence, sampleRate);
  assert.equal(silentRes.pitchHz, 0);
  assert.equal(silentRes.isVocalizing, false);

  const highDistress = detectPitchAutocorrelation(generateSineWave(360, sampleRate, 2048), sampleRate);
  assert.equal(highDistress.isVocalizing, true);
  assert.ok(
    Math.abs(highDistress.pitchHz - 360) <= 6,
    `Expected ~360 Hz, got ${highDistress.pitchHz} Hz`
  );

  const acuteDistress = detectPitchAutocorrelation(generateSineWave(490, sampleRate, 2048), sampleRate);
  assert.equal(acuteDistress.isVocalizing, true);
  assert.ok(
    Math.abs(acuteDistress.pitchHz - 490) <= 8,
    `Expected ~490 Hz, got ${acuteDistress.pitchHz} Hz`
  );
});

test('computeFrameMotionAndGrimace returns near-zero motion on static frames and high velocity on rapid shifts', () => {
  const w = 48;
  const h = 36;
  const flatA = new Uint8Array(w * h).fill(120);
  const flatB = new Uint8Array(w * h).fill(120);

  const staticRes = computeFrameMotionAndGrimace(flatA, flatB, w, h, 10);
  assert.equal(staticRes.movementVelocity, 0);
  assert.ok(staticRes.grimaceScore <= 0.15);
  assert.equal(staticRes.motionBands.length, 12);

  // Simulate high-contrast agitation frame
  const agitated = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      agitated[y * w + x] = (x + y) % 2 === 0 ? 220 : 40;
    }
  }
  const activeRes = computeFrameMotionAndGrimace(flatA, agitated, w, h, 10);
  assert.ok(activeRes.movementVelocity > 0.85, `Expected velocity > 0.85, got ${activeRes.movementVelocity}`);
  assert.ok(activeRes.grimaceScore > 0.7, `Expected grimace > 0.7, got ${activeRes.grimaceScore}`);
});

test('updateSustainedDuration accumulates on anomalies and decays during calm baseline', () => {
  const d1 = updateSustainedDuration(
    0,
    { grimace_score: 0.65, movement_velocity: 0.4, audio_pitch_hz: 260 },
    2.5
  );
  assert.equal(d1, 2.5);

  const d2 = updateSustainedDuration(
    d1,
    { grimace_score: 0.1, movement_velocity: 0.05, audio_pitch_hz: 110 },
    1.0
  );
  assert.equal(d2, 1.0);
});

test('AdaptiveBaselineTracker learns room motion, mic noise and resting face; a pain spike does not corrupt it', () => {
  const tracker = new AdaptiveBaselineTracker();
  const base = tracker.getThresholds();
  assert.equal(base.mediumMovementVelocity, 0.3);
  assert.equal(base.mediumGrimaceScore, 0.35);
  assert.equal(base.calibrating, true);

  // Calm frames with elevated surrounding motion (~0.14), a resting face, and room noise.
  for (let i = 0; i < 40; i++) {
    tracker.updateVision(0.14, 18, 0.24);
    tracker.updateAudio(0.06, false);
  }

  const adapted = tracker.getThresholds();
  assert.equal(adapted.calibrating, false);
  assert.ok(adapted.ambientMotionFloor > 0.1, `ambientMotionFloor ${adapted.ambientMotionFloor}`);
  // Compensation happens in the reading, once; clinical thresholds stay fixed so the
  // server pipeline, Adaption and Gemini judge the same numbers the dashboard does.
  assert.equal(adapted.mediumMovementVelocity, base.mediumMovementVelocity);
  assert.equal(adapted.mediumGrimaceScore, base.mediumGrimaceScore);
  assert.ok(adapted.motionCompensation > 0.05, `motionCompensation ${adapted.motionCompensation}`);
  assert.ok(tracker.adjustMovement(0.14) < 0.1, `adjustMovement(0.14) = ${tracker.adjustMovement(0.14)}`);
  // Real movement above the room noise still reads as movement.
  assert.ok(tracker.adjustMovement(0.5) > 0.4, `adjustMovement(0.5) = ${tracker.adjustMovement(0.5)}`);
  assert.equal(adapted.avgFacialEdgeEnergy, 18);
  assert.ok(adapted.audioRmsFloor > base.audioRmsFloor, `audioRmsFloor ${adapted.audioRmsFloor}`);

  // Acute pain spike must NOT corrupt the calm baseline
  for (let i = 0; i < 15; i++) {
    tracker.updateVision(0.92, 42, 0.85, undefined, true);
    tracker.updateAudio(0.25, true);
  }
  const afterSpike = tracker.getThresholds();
  assert.equal(afterSpike.ambientMotionFloor, adapted.ambientMotionFloor);
  assert.equal(afterSpike.avgFacialEdgeEnergy, adapted.avgFacialEdgeEnergy);
  assert.equal(afterSpike.audioRmsFloor, adapted.audioRmsFloor);

  // Dynamic noiseFloorRms suppresses background hum below floor
  const hum = generateSineWave(220, 48000, 2048, 0.04); // RMS ~0.028
  const gatedOut = detectPitchAutocorrelation(hum, 48000, { noiseFloorRms: 0.04 });
  assert.equal(gatedOut.isVocalizing, false);
  assert.equal(gatedOut.pitchHz, 0);
});

test('resting-face drift is slow and capped, so a real grimace still shows', () => {
  const tracker = new AdaptiveBaselineTracker();
  let t = 0;
  for (; t < 5; t += 0.11) tracker.updateVision(0.05, 20, 0.1, t);
  // Face edge energy sits 60% higher for 10 minutes (sustained pain)...
  for (; t < 600; t += 0.11) tracker.updateVision(0.05, 32, 0.2, t);
  const th = tracker.getThresholds();
  // ...the baseline may drift at most +20%, so the grimace is still measured.
  assert.ok((th.avgFacialEdgeEnergy ?? 0) <= 24.01, `baseline ${th.avgFacialEdgeEnergy}`);
  assert.ok((th.faceDriftPct ?? 0) <= 20.01);
});
