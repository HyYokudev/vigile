import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import { PipelineEngine, type PipelineEvent, type StimulusCommand } from './pipelineEngine';
import type { EdgeSignalPayload } from '../src/types/telemetry';

const STILL: EdgeSignalPayload = {
  grimace_score: 0,
  movement_velocity: 0.01,
  audio_pitch_hz: 0,
  duration_sec: 0,
  camera_mode: 'cctv_vision_only',
};
const SLUMP: EdgeSignalPayload = { ...STILL, anomaly_type: 'SILENT_SLUMP', vertical_drop: 0.3, stillness_sec: 11, in_bed_zone: true };
const FALL: EdgeSignalPayload = { ...STILL, anomaly_type: 'BED_FALL', vertical_drop: 0.42, in_bed_zone: false, stillness_sec: 6 };

function setup(overrides: Partial<ConstructorParameters<typeof PipelineEngine>[0]> = {}) {
  mock.timers.enable({ apis: ['setTimeout', 'Date'], now: new Date('2026-12-15T14:00:00+05:30') });
  const events: PipelineEvent[] = [];
  const commands: StimulusCommand[] = [];
  const criticals: string[] = [];
  const geminiCalls: string[] = [];
  const engine = new PipelineEngine({
    emit: (e) => events.push(e),
    sendCommand: (_bed, cmd) => {
      commands.push(cmd);
      return 1;
    },
    onCritical: (d) => criticals.push(d.anomalyType ?? 'none'),
    gemini: async (input) => {
      geminiCalls.push(input.tier);
      return { ok: true };
    },
    now: () => Date.now(),
    bedtime: { mode: 'off' },
    ...overrides,
  });
  const decisions = () =>
    events.filter((e): e is Extract<PipelineEvent, { type: 'decision' }> => e.type === 'decision').map((e) => e.decision);
  return { engine, events, commands, criticals, geminiCalls, decisions };
}

test.afterEach(() => mock.timers.reset());

test('BED_FALL fires CRITICAL once, sounds the siren, and asks Gemini for the log', async () => {
  const { engine, criticals, geminiCalls, decisions } = setup();
  engine.ingest(FALL, { bedId: 'BED-04' });
  engine.ingest(FALL, { bedId: 'BED-04' }); // same event, next frame: no repeat
  engine.ingest(FALL, { bedId: 'BED-04' });
  await Promise.resolve();
  assert.equal(decisions().length, 1);
  assert.equal(decisions()[0].tier, 'CRITICAL');
  assert.match(decisions()[0].voiceText ?? '', /Bed 4\. Urgent… it looks like the patient has fallen/);
  assert.deepEqual(criticals, ['BED_FALL']);
  assert.deepEqual(geminiCalls, ['CRITICAL']);
  assert.equal(engine.getFunnel().nurseAlerts, 1);
});

test('SILENT_SLUMP starts a stimulus check and sends the command to the sensor', () => {
  const { engine, commands, events, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  assert.equal(commands.length, 1);
  assert.equal(commands[0].command, 'START_STIMULUS_CHECK');
  assert.equal(commands[0].window_sec, 8);
  assert.match(commands[0].prompt_text, /can you hear me/i);
  assert.equal(decisions()[0].outcome, 'STIMULUS_PENDING');
  assert.ok(events.some((e) => e.type === 'stimulus-check' && e.check.status === 'PENDING'));
});

test('movement >= 0.08 during the window means sleeping: logged LOW, no nurse alert', () => {
  const { engine, criticals, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  mock.timers.tick(2000);
  engine.ingest({ ...STILL, movement_velocity: 0.12 }, { bedId: 'BED-04' });
  mock.timers.tick(10_000); // the timeout must not fire afterwards
  const last = decisions().at(-1)!;
  assert.equal(last.outcome, 'RESOLVED_RESPONDED');
  assert.equal(last.tier, 'LOW');
  assert.equal(criticals.length, 0);
  const funnel = engine.getFunnel();
  assert.equal(funnel.resolvedByStimulus, 1);
  assert.equal(funnel.nurseAlerts, 0);
});

test('no movement for 8 s escalates to CRITICAL UNRESPONSIVE', () => {
  const { engine, criticals, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  mock.timers.tick(3000);
  engine.ingest({ ...STILL, movement_velocity: 0.02 }, { bedId: 'BED-04' }); // below 0.08
  mock.timers.tick(5000);
  const last = decisions().at(-1)!;
  assert.equal(last.tier, 'CRITICAL');
  assert.equal(last.anomalyType, 'UNRESPONSIVE');
  assert.match(last.voiceText ?? '', /isn't responding/);
  assert.deepEqual(criticals, ['UNRESPONSIVE']);
  assert.equal(engine.getFunnel().escalatedNoResponse, 1);
});

test('sensor-reported RESPONDED / UNRESPONSIVE resolve the check immediately', () => {
  const a = setup();
  a.engine.ingest(SLUMP, { bedId: 'BED-04' });
  a.engine.ingest({ ...STILL, stimulus_result: 'RESPONDED' }, { bedId: 'BED-04' });
  assert.equal(a.decisions().at(-1)!.outcome, 'RESOLVED_RESPONDED');
  mock.timers.reset();

  const b = setup();
  b.engine.ingest(SLUMP, { bedId: 'BED-04' });
  b.engine.ingest({ ...STILL, anomaly_type: 'UNRESPONSIVE' }, { bedId: 'BED-04' });
  assert.equal(b.decisions().at(-1)!.anomalyType, 'UNRESPONSIVE');
  assert.equal(b.decisions().at(-1)!.tier, 'CRITICAL');
});

test('Bedtime Mode suppresses SILENT_SLUMP but never BED_FALL', () => {
  const { engine, commands, decisions } = setup({ bedtime: { mode: 'on' } });
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  assert.equal(commands.length, 0);
  assert.equal(decisions()[0].outcome, 'SUPPRESSED_BEDTIME');
  engine.ingest(FALL, { bedId: 'BED-04' });
  assert.equal(decisions().at(-1)!.tier, 'CRITICAL');
  assert.equal(engine.getFunnel().suppressedByBedtime, 1);
});

test('auto Bedtime follows the 22:00-06:00 schedule', () => {
  const { engine } = setup({ bedtime: { mode: 'auto', start: '22:00', end: '06:00' } });
  assert.equal(engine.isBedtimeActive(new Date(2026, 11, 15, 23, 30)), true);
  assert.equal(engine.isBedtimeActive(new Date(2026, 11, 15, 5, 59)), true);
  assert.equal(engine.isBedtimeActive(new Date(2026, 11, 15, 14, 0)), false);
  assert.throws(() => engine.setBedtime({ start: '25:00' }));
});

test('a new event re-alerts after the bed returns to baseline', () => {
  const { engine, decisions } = setup();
  engine.ingest(FALL, { bedId: 'BED-04' });
  engine.ingest(STILL, { bedId: 'BED-04' }); // LOW resets the episode
  engine.ingest(FALL, { bedId: 'BED-04' });
  assert.equal(decisions().filter((d) => d.anomalyType === 'BED_FALL').length, 2);
});

test('beds are independent', () => {
  const { engine, commands } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  engine.ingest(SLUMP, { bedId: 'BED-07' });
  assert.deepEqual(commands.map((c) => c.bed_id), ['BED-04', 'BED-07']);
  assert.equal(engine.getState().activeChecks.length, 2);
});

test('acknowledging records time-to-acknowledge for the funnel', () => {
  const { engine, decisions } = setup();
  engine.ingest(FALL, { bedId: 'BED-04' });
  mock.timers.tick(12_000);
  const result = engine.acknowledge(decisions()[0].id);
  assert.equal(result.ok, true);
  assert.equal(result.ackSec, 12);
  assert.equal(engine.getFunnel().medianAckSec, 12);
});

test('Gemini is throttled per bed for HIGH, but every CRITICAL gets a log', async () => {
  const { engine, geminiCalls, events } = setup();
  const agitation = { ...STILL, anomaly_type: 'AGITATION' as const, movement_velocity: 0.8, duration_sec: 9 };
  engine.ingest(agitation, { bedId: 'BED-04' });
  engine.ingest(STILL, { bedId: 'BED-04' });
  engine.ingest(agitation, { bedId: 'BED-04' }); // within 20 s throttle
  engine.ingest(FALL, { bedId: 'BED-04' });
  await Promise.resolve();
  assert.deepEqual(geminiCalls, ['HIGH', 'CRITICAL']);
  assert.ok(events.some((e) => e.type === 'gemini' && e.status === 'SKIPPED'));
});

test('payload bed_id wins over the connection bed id', () => {
  const { engine, decisions } = setup();
  engine.ingest({ ...FALL, bed_id: 'BED-09' }, { bedId: 'BED-04' });
  assert.equal(decisions()[0].bedId, 'BED-09');
});

test('bed-exit attempt alerts the nurse and counts as a fall-prevention warning', () => {
  const { engine, decisions, criticals } = setup();
  engine.ingest({ ...STILL, anomaly_type: 'BED_EXIT_ATTEMPT', posture_anomaly: 'EDGE_OF_BED' }, { bedId: 'BED-04' });
  const d = decisions()[0];
  assert.equal(d.tier, 'HIGH');
  assert.match(d.voiceText ?? '', /getting out of bed/);
  assert.equal(criticals.length, 0);
  assert.equal(engine.getFunnel().bedExitWarnings, 1);
});

test('after the patient responds, the same stillness does not start check after check', () => {
  const { engine, commands, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  mock.timers.tick(2000);
  engine.ingest({ ...STILL, movement_velocity: 0.12 }, { bedId: 'BED-04' }); // responded
  for (let i = 0; i < 20; i++) {
    mock.timers.tick(1000);
    engine.ingest(SLUMP, { bedId: 'BED-04' }); // engine still says SILENT_SLUMP
  }
  assert.equal(commands.length, 1, 'no second check within 60 s of a response');
  assert.equal(decisions().filter((d) => d.outcome === 'STIMULUS_PENDING').length, 1);
  mock.timers.tick(45_000);
  engine.ingest(STILL, { bedId: 'BED-04' });
  engine.ingest(SLUMP, { bedId: 'BED-04' }); // > 60 s later: check again
  assert.equal(commands.length, 2);
});

test('voice prewarm list includes the face monitor prompts in every language', async () => {
  const { standardPhrases } = await import('./pipelineEngine');
  const keys = standardPhrases(['BED-04']).map((p) => p.key);
  for (const lang of ['en', 'ta', 'hi']) {
    assert.ok(keys.includes(`face-calibrate-${lang}`));
    assert.ok(keys.includes(`face-pain-${lang}`));
  }
});

test('speaking during a pending stimulus check resolves as RESPONDED with zero nurse alerts', () => {
  const { engine, criticals, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  mock.timers.tick(1500);
  engine.ingest({ ...STILL, movement_velocity: 0.02, is_speaking: true }, { bedId: 'BED-04' });
  mock.timers.tick(10_000);
  const last = decisions().at(-1)!;
  assert.equal(last.outcome, 'RESOLVED_RESPONDED');
  assert.equal(last.tier, 'LOW');
  assert.equal(criticals.length, 0);
  assert.equal(engine.getFunnel().nurseAlerts, 0);
  assert.equal(engine.getFunnel().resolvedByStimulus, 1);
});

test('stimulus check timeout after early-grace is_speaking frame still escalates to CRITICAL UNRESPONSIVE', () => {
  const { engine, criticals, decisions } = setup();
  engine.ingest(SLUMP, { bedId: 'BED-04' });
  // Arrives inside the 400 ms grace period (ignored as response, stored as bed.lastSignal)
  mock.timers.tick(100);
  engine.ingest({ ...STILL, movement_velocity: 0.01, is_speaking: true }, { bedId: 'BED-04' });
  // Stream goes silent until the 8 s stimulus check times out
  mock.timers.tick(8500);
  const last = decisions().at(-1)!;
  assert.equal(last.tier, 'CRITICAL');
  assert.equal(last.anomalyType, 'UNRESPONSIVE');
  assert.equal(last.signal.is_speaking, false);
  assert.deepEqual(criticals, ['UNRESPONSIVE']);
});
