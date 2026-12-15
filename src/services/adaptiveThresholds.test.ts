import test from 'node:test';
import assert from 'node:assert/strict';
import { SIM_SCENARIOS, runSimScenario } from './adaptiveSim';

function scenario(name: string) {
  const sc = SIM_SCENARIOS.find((s) => s.name === name);
  assert.ok(sc, `missing scenario ${name}`);
  return sc!;
}

// Regression guard for the adaptive thresholds: they must remove room noise WITHOUT
// learning away real distress (the previous version caught 0% of these positives).

test('adaptive: real restlessness is still caught (quiet, noisy and very noisy rooms)', () => {
  for (const name of ['quiet room, 60 s moderate restlessness', 'noisy room + real restlessness', 'very noisy room + real restlessness']) {
    const r = runSimScenario(scenario(name), 1, true, false);
    assert.ok((r.sensitivity ?? 0) >= 0.85, `${name}: caught ${r.sensitivity}`);
    assert.ok(r.falseAlertRate <= 0.02, `${name}: false ${r.falseAlertRate}`);
  }
});

test('adaptive: a slowly building grimace is caught, a lighting change is not an alert', () => {
  const grimace = runSimScenario(scenario('grimace building slowly (30 s)'), 1, true, false);
  assert.ok((grimace.sensitivity ?? 0) >= 0.85, `grimace caught ${grimace.sensitivity}`);
  const light = runSimScenario(scenario('resting face +15% (light change)'), 1, true, false);
  assert.ok(light.falseAlertRate <= 0.02, `light change false ${light.falseAlertRate}`);
});

test('adaptive: very noisy room is quiet with adaptation and noisy without', () => {
  const sc = scenario('very noisy room (fan+flicker), still');
  assert.ok(runSimScenario(sc, 1, true, false).falseAlertRate <= 0.02);
  assert.ok(runSimScenario(sc, 1, false, false).falseAlertRate >= 0.3, 'scenario must actually be noisy');
});

test('adaptive: a fan switched on mid-session is relearned within ~2 minutes', () => {
  const r = runSimScenario(scenario('fan switched on at 40 s (room changes)'), 1, true, false);
  assert.ok(r.falseAlertRate <= 0.02, `false after relearn ${r.falseAlertRate}`);
});

test('adaptive: a soft moan in a humming room still gets through the mic gate', () => {
  const r = runSimScenario(scenario('soft moan in a humming room'), 1, true, true);
  assert.ok((r.sensitivity ?? 0) >= 0.85, `moan caught ${r.sensitivity}`);
  assert.ok(r.falseAlertRate <= 0.02);
});
