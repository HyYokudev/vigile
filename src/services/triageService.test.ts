import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyAudioPitch,
  classifyEdgeSignal,
  computeDiscomfortIndex,
  DEMO_SCENARIOS,
  validateEdgePayload,
} from './triageService';

test('DEMO_SCENARIOS map accurately to all 4 escalation tiers', () => {
  const byId = Object.fromEntries(DEMO_SCENARIOS.map((s) => [s.id, s]));

  const low = classifyEdgeSignal(byId['low-resting'].payload);
  assert.equal(low.tier, 'LOW');
  assert.equal(low.requiresGemini, false);
  assert.equal(low.bypassCloudLatency, false);

  const medium = classifyEdgeSignal(byId['medium-possible'].payload);
  assert.equal(medium.tier, 'MEDIUM');
  assert.equal(medium.requiresGemini, true);
  assert.equal(medium.bypassCloudLatency, false);

  const high = classifyEdgeSignal(byId['high-clear-pain'].payload);
  assert.equal(high.tier, 'HIGH');
  assert.equal(high.requiresGemini, true);
  assert.equal(high.bypassCloudLatency, false);

  const critical = classifyEdgeSignal(byId['critical-distress'].payload);
  assert.equal(critical.tier, 'CRITICAL');
  assert.equal(critical.requiresGemini, true);
  assert.equal(critical.bypassCloudLatency, true);
});

test('CRITICAL tier requires movement_velocity > 0.85, high pitch >= 400 Hz, and duration >= 10s', () => {
  // Duration too short (9s) -> should not fire CRITICAL
  const shortDuration = classifyEdgeSignal({
    grimace_score: 0.9,
    movement_velocity: 0.92,
    audio_pitch_hz: 480,
    duration_sec: 9,
  });
  assert.equal(shortDuration.tier, 'HIGH');
  assert.equal(shortDuration.bypassCloudLatency, false);

  // Movement at boundary 0.85 (must be strictly > 0.85) -> HIGH, not CRITICAL
  const boundaryMovement = classifyEdgeSignal({
    grimace_score: 0.88,
    movement_velocity: 0.85,
    audio_pitch_hz: 450,
    duration_sec: 12,
  });
  assert.equal(boundaryMovement.tier, 'HIGH');

  // Strictly > 0.85 movement, >= 400 Hz pitch, >= 10s duration -> CRITICAL
  const exactCritical = classifyEdgeSignal({
    grimace_score: 0.65,
    movement_velocity: 0.86,
    audio_pitch_hz: 400,
    duration_sec: 10,
  });
  assert.equal(exactCritical.tier, 'CRITICAL');
  assert.equal(exactCritical.bypassCloudLatency, true);
});

test('validateEdgePayload rejects malformed inputs and accepts valid locked JSON', () => {
  assert.equal(validateEdgePayload(null).valid, false);
  assert.equal(validateEdgePayload([]).valid, false);
  assert.equal(validateEdgePayload({ grimace_score: 0.5 }).valid, false);
  assert.equal(
    validateEdgePayload({
      grimace_score: 1.5,
      movement_velocity: 0.2,
      audio_pitch_hz: 150,
      duration_sec: 4,
    }).valid,
    false
  );
  assert.equal(
    validateEdgePayload({
      grimace_score: 0.4,
      movement_velocity: -0.1,
      audio_pitch_hz: 150,
      duration_sec: 4,
    }).valid,
    false
  );

  const ok = validateEdgePayload({
    grimace_score: 0.72,
    movement_velocity: 0.58,
    audio_pitch_hz: 325,
    duration_sec: 11,
  });
  assert.equal(ok.valid, true);
  assert.deepEqual(ok.payload, {
    grimace_score: 0.72,
    movement_velocity: 0.58,
    audio_pitch_hz: 325,
    duration_sec: 11,
  });
});

test('computeDiscomfortIndex scales monotonically from resting to critical', () => {
  const resting = computeDiscomfortIndex(DEMO_SCENARIOS[0].payload);
  const medium = computeDiscomfortIndex(DEMO_SCENARIOS[1].payload);
  const high = computeDiscomfortIndex(DEMO_SCENARIOS[2].payload);
  const critical = computeDiscomfortIndex(DEMO_SCENARIOS[3].payload);

  assert.ok(resting < 20, `Expected resting < 20, got ${resting}`);
  assert.ok(medium > resting && medium < high, `Expected medium between resting and high`);
  assert.ok(high > 60 && high < critical, `Expected high > 60 and < critical`);
  assert.ok(critical >= 90 && critical <= 100, `Expected critical >= 90, got ${critical}`);
});

test('classifyAudioPitch distinguishes normal, elevated, anomaly, and acute bands', () => {
  assert.equal(classifyAudioPitch(110).level, 'NORMAL');
  assert.equal(classifyAudioPitch(240).level, 'ELEVATED');
  assert.equal(classifyAudioPitch(360).level, 'ANOMALY');
  assert.equal(classifyAudioPitch(490).level, 'ACUTE');
});
