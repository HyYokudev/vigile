import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyEdgeSignal, validateEdgePayload } from './triageService';
import type { EdgeSignalPayload } from '../types/telemetry';

const QUIET: EdgeSignalPayload = {
  grimace_score: 0,
  movement_velocity: 0.02,
  audio_pitch_hz: 0,
  duration_sec: 0,
};

test('mic-less CCTV: sustained velocity > 0.85 for >= 10s reaches CRITICAL with zero audio', () => {
  const result = classifyEdgeSignal({
    ...QUIET,
    movement_velocity: 0.9,
    duration_sec: 12,
    camera_mode: 'cctv_vision_only',
  });
  assert.equal(result.tier, 'CRITICAL');
  assert.equal(result.bypassCloudLatency, true);
});

test('locked V2 payload from the spec validates and classifies as CRITICAL BED_FALL', () => {
  const spec = {
    timestamp: '2026-12-15T06:30:00Z',
    camera_mode: 'cctv_vision_only',
    grimace_score: 0.0,
    movement_velocity: 0.88,
    audio_pitch_hz: 0,
    duration_sec: 12,
    vertical_drop: 0.42,
    in_bed_zone: false,
    stillness_sec: 8,
    anomaly_type: 'BED_FALL',
  };
  const validation = validateEdgePayload(spec);
  assert.equal(validation.valid, true, validation.error);
  assert.equal(validation.payload?.anomaly_type, 'BED_FALL');
  assert.equal(validation.payload?.in_bed_zone, false);

  const result = classifyEdgeSignal(validation.payload!);
  assert.equal(result.tier, 'CRITICAL');
  assert.equal(result.anomalyType, 'BED_FALL');
  assert.equal(result.bypassCloudLatency, true);
  assert.ok(result.triggeredSignals.some((s) => s.includes('Outside bed zone')));
});

test('V1 4-number payload still validates with no extra fields added', () => {
  const validation = validateEdgePayload({
    grimace_score: 0.2,
    movement_velocity: 0.1,
    audio_pitch_hz: 120,
    duration_sec: 2,
  });
  assert.equal(validation.valid, true);
  assert.deepEqual(Object.keys(validation.payload!).sort(), [
    'audio_pitch_hz',
    'duration_sec',
    'grimace_score',
    'movement_velocity',
  ]);
});

test('V2 validator rejects bad labels and out-of-range values', () => {
  assert.equal(validateEdgePayload({ ...QUIET, anomaly_type: 'EXPLODED' }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, in_bed_zone: 'yes' }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, vertical_drop: 3 }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, stillness_sec: -1 }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, camera_mode: 'thermal' }).valid, false);
  // Labels are case-insensitive on the way in
  assert.equal(validateEdgePayload({ ...QUIET, anomaly_type: 'bed_fall' }).payload?.anomaly_type, 'BED_FALL');
});

test('SILENT_SLUMP is MEDIUM and asks for a stimulus check instead of Gemini', () => {
  const result = classifyEdgeSignal({ ...QUIET, anomaly_type: 'SILENT_SLUMP', stillness_sec: 11 });
  assert.equal(result.tier, 'MEDIUM');
  assert.equal(result.requiresStimulusCheck, true);
  assert.equal(result.requiresGemini, false);
});

test('UNRESPONSIVE, or a NO_RESPONSE stimulus result, is CRITICAL', () => {
  assert.equal(classifyEdgeSignal({ ...QUIET, anomaly_type: 'UNRESPONSIVE' }).tier, 'CRITICAL');
  const noResponse = classifyEdgeSignal({ ...QUIET, stimulus_result: 'NO_RESPONSE' });
  assert.equal(noResponse.tier, 'CRITICAL');
  assert.equal(noResponse.anomalyType, 'UNRESPONSIVE');
});

test('AGITATION is HIGH, and CRITICAL only when also > 0.85 for >= 10s', () => {
  const agitated = classifyEdgeSignal({
    ...QUIET,
    anomaly_type: 'AGITATION',
    movement_velocity: 0.8,
    duration_sec: 9,
  });
  assert.equal(agitated.tier, 'HIGH');
  const severe = classifyEdgeSignal({
    ...QUIET,
    anomaly_type: 'AGITATION',
    movement_velocity: 0.9,
    duration_sec: 11,
  });
  assert.equal(severe.tier, 'CRITICAL');
});

test('NORMAL label falls through to the number rules', () => {
  assert.equal(classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL' }).tier, 'LOW');
});

test('runClassifier decides labelled V2 events locally, never via the Adaption model', async () => {
  const { runClassifier } = await import('./triageService');
  const result = await runClassifier({ ...QUIET, anomaly_type: 'BED_FALL', in_bed_zone: false });
  assert.equal(result.tier, 'CRITICAL');
  assert.equal(result.classifierSource, 'local-rules-v1');
});

test('sensor-labelled NORMAL: a brief velocity spike stays LOW, a sustained one still escalates', () => {
  const spike = classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL', movement_velocity: 0.95, duration_sec: 0 });
  assert.equal(spike.tier, 'LOW');
  const sustained = classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL', movement_velocity: 0.4, duration_sec: 6 });
  assert.equal(sustained.tier, 'MEDIUM');
  const extreme = classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL', movement_velocity: 0.9, duration_sec: 12 });
  assert.equal(extreme.tier, 'CRITICAL');
  // Unlabelled V1 senders keep the old behaviour.
  assert.equal(classifyEdgeSignal({ ...QUIET, movement_velocity: 0.35 }).tier, 'MEDIUM');
});

test('BED_EXIT_ATTEMPT is a HIGH early warning; posture and breathing fields validate', () => {
  const v = validateEdgePayload({
    ...QUIET,
    anomaly_type: 'BED_EXIT_ATTEMPT',
    posture_anomaly: 'EDGE_OF_BED',
    respiration_bpm: 14.2,
    breathing_confidence: 0.8,
    event_confidence: 0.75,
    detection_mode: 'FULL_BODY', // extra vision field: ignored, not rejected
  });
  assert.equal(v.valid, true, v.error);
  assert.equal(v.payload?.posture_anomaly, 'EDGE_OF_BED');
  const r = classifyEdgeSignal(v.payload!);
  assert.equal(r.tier, 'HIGH');
  assert.equal(r.anomalyType, 'BED_EXIT_ATTEMPT');
  assert.ok(r.triggeredSignals.some((s) => s.includes('bed edge')));
  assert.ok(r.triggeredSignals.some((s) => s.includes('Breathing motion: ~14/min')));
  assert.equal(validateEdgePayload({ ...QUIET, respiration_bpm: 200 }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, event_confidence: 1.5 }).valid, false);
  assert.equal(validateEdgePayload({ ...QUIET, posture_anomaly: 'DANCING' }).payload?.posture_anomaly, undefined);
});

test('sustained pain guarding is a MEDIUM second opinion, brief guarding is not', () => {
  assert.equal(classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL', posture_anomaly: 'RESTRICTED_GUARDING', duration_sec: 12 }).tier, 'MEDIUM');
  assert.equal(classifyEdgeSignal({ ...QUIET, anomaly_type: 'NORMAL', posture_anomaly: 'RESTRICTED_GUARDING', duration_sec: 3 }).tier, 'LOW');
});

test('is_speaking keeps conversational speech LOW and never UNRESPONSIVE, while BED_FALL still fires CRITICAL', () => {
  const valid = validateEdgePayload({ ...QUIET, is_speaking: true, grimace_score: 0.2, audio_pitch_hz: 240, duration_sec: 12 });
  assert.equal(valid.valid, true, valid.error);
  assert.equal(valid.payload?.is_speaking, true);
  assert.equal(validateEdgePayload({ ...QUIET, is_speaking: 'yes' }).valid, false);

  const talking = classifyEdgeSignal({
    grimace_score: 0.2,
    movement_velocity: 0.9,
    audio_pitch_hz: 320,
    duration_sec: 15,
    is_speaking: true,
  });
  assert.equal(talking.tier, 'LOW');
  assert.equal(talking.bypassCloudLatency, false);

  const notUnresponsive = classifyEdgeSignal({
    ...QUIET,
    anomaly_type: 'UNRESPONSIVE',
    is_speaking: true,
  });
  assert.equal(notUnresponsive.tier, 'LOW');

  const notSlump = classifyEdgeSignal({
    ...QUIET,
    anomaly_type: 'SILENT_SLUMP',
    is_speaking: true,
  });
  assert.equal(notSlump.tier, 'LOW');
  assert.equal(notSlump.requiresStimulusCheck, undefined);

  const fallStillCritical = classifyEdgeSignal({
    ...QUIET,
    anomaly_type: 'BED_FALL',
    in_bed_zone: false,
    is_speaking: true,
  });
  assert.equal(fallStillCritical.tier, 'CRITICAL');
});
