import assert from 'node:assert/strict';
import test from 'node:test';
import { resetGeminiCooldown, runGeminiTriage, runHandoverSummary } from './geminiTriage';
import { extractJsonObject } from './gemmaFallback';
import type { EdgeSignalPayload } from '../src/types/telemetry';
import type { PipelineDecision } from './pipelineEngine';

const FALL: EdgeSignalPayload = {
  grimace_score: 0,
  movement_velocity: 0.1,
  audio_pitch_hz: 0,
  duration_sec: 6,
  camera_mode: 'cctv_vision_only',
  anomaly_type: 'BED_FALL',
  in_bed_zone: false,
};
const INPUT = { signal: FALL, tier: 'CRITICAL' as const, triggeredSignals: ['Position: Outside bed zone'], bedId: 'BED-04' };
const CRITICAL_JSON = {
  severityLabel: 'Critical: Bed Fall',
  painadScore: 3,
  incidentSummary: 'Patient left the bed zone with a sudden drop and stayed still.',
  immediateCaregiverSteps: 'Go now; check for injury before moving.',
  voiceSummary: 'Emergency, bed 04 possible fall, check now.',
};

function gemmaFetch(text: string, calls: { n: number; body?: any }) {
  return (async (_url: string, init: RequestInit) => {
    calls.n++;
    calls.body = JSON.parse(String(init.body));
    return new Response(JSON.stringify({ output: [{ content: [{ type: 'output_text', text }] }] }), { status: 200 });
  }) as unknown as typeof fetch;
}

function rateLimited() {
  return Object.assign(new Error('Resource exhausted'), { status: 429 });
}

test.beforeEach(() => {
  resetGeminiCooldown();
  process.env.ADAPTION_API_KEY = 'test-adaption-key';
  delete process.env.GEMMA_FALLBACK;
  delete process.env.GEMMA_MODEL;
});

test('Gemini OK -> Gemini answer, Gemma never called', async () => {
  const calls = { n: 0 };
  const r = await runGeminiTriage(INPUT, {
    gemini: async () => JSON.stringify(CRITICAL_JSON),
    gemmaOptions: { fetchImpl: gemmaFetch('{}', calls) },
  });
  assert.equal(r.provider, 'gemini');
  assert.equal(calls.n, 0);
  assert.equal((r as any).criticalLog.severityLabel, 'Critical: Bed Fall');
});

test('Gemini 429 quota -> Gemma 4 via Adaption, then Gemini is skipped during cooldown', async () => {
  const calls = { n: 0, body: undefined as any };
  let geminiCalls = 0;
  const deps = {
    gemini: async () => {
      geminiCalls++;
      throw rateLimited();
    },
    gemmaOptions: { fetchImpl: gemmaFetch('```json\n' + JSON.stringify(CRITICAL_JSON) + '\n```', calls) },
  };
  const first = await runGeminiTriage(INPUT, deps);
  assert.equal(first.provider, 'gemma');
  assert.equal(first.model, 'gemma-4-26b-a4b-it');
  assert.match(first.fallbackReason ?? '', /rate limit/i);
  assert.equal(calls.body.model, 'gemma-4-26b-a4b-it');
  assert.match(calls.body.instructions, /severityLabel/);

  const second = await runGeminiTriage(INPUT, deps);
  assert.equal(second.provider, 'gemma');
  assert.equal(geminiCalls, 1, 'Gemini must not be retried while cooling down');
  assert.match(second.fallbackReason ?? '', /cooling down/);
});

test('Gemini timeout -> Gemma', async () => {
  const calls = { n: 0 };
  const r = await runGeminiTriage(INPUT, {
    gemini: () => new Promise(() => {}),
    geminiTimeoutMs: 50,
    gemmaOptions: { fetchImpl: gemmaFetch(JSON.stringify(CRITICAL_JSON), calls) },
  });
  assert.equal(r.provider, 'gemma');
  assert.match(r.fallbackReason ?? '', /timed out/);
});

test('Gemini and Gemma both down -> local template still gives a voice line', async () => {
  const r = await runGeminiTriage(INPUT, {
    gemini: async () => {
      throw Object.assign(new Error('overloaded'), { status: 503 });
    },
    gemmaOptions: {
      fetchImpl: (async () => {
        throw new TypeError('fetch failed');
      }) as unknown as typeof fetch,
    },
  });
  assert.equal(r.provider, 'local');
  const log = (r as any).criticalLog;
  assert.match(log.voiceSummary, /Bed 04, possible fall out of bed/);
  assert.match(log.immediateCaregiverSteps, /injury/);
  assert.match(r.fallbackReason ?? '', /unreachable/);
});

test('Gemma reply missing required fields -> local template, not a half alert', async () => {
  const calls = { n: 0 };
  const r = await runGeminiTriage(
    { ...INPUT, tier: 'HIGH', signal: { ...FALL, anomaly_type: 'BED_EXIT_ATTEMPT' } },
    {
      gemini: async () => {
        throw rateLimited();
      },
      gemmaOptions: { fetchImpl: gemmaFetch('{"severityLabel": "x"}', calls) },
    }
  );
  assert.equal(r.provider, 'local');
  assert.match((r as any).highAlert.voiceSummary, /getting out of bed/);
});

test('GEMMA_FALLBACK=off skips Gemma', async () => {
  process.env.GEMMA_FALLBACK = 'off';
  const calls = { n: 0 };
  const r = await runGeminiTriage(INPUT, {
    gemini: async () => {
      throw rateLimited();
    },
    gemmaOptions: { fetchImpl: gemmaFetch(JSON.stringify(CRITICAL_JSON), calls) },
  });
  assert.equal(r.provider, 'local');
  assert.equal(calls.n, 0);
});

test('handover falls back to Gemma too', async () => {
  const calls = { n: 0 };
  const log = [
    {
      id: '1', bedId: 'BED-04', at: new Date().toISOString(), tier: 'CRITICAL', anomalyType: 'BED_FALL',
      outcome: 'ALERTED', summaryReason: 'Bed fall', triggeredSignals: [], discomfortIndex: 95,
      bypassCloudLatency: true, requiresGemini: true, signal: FALL, source: 'test',
    },
  ] as PipelineDecision[];
  const note = await runHandoverSummary('BED-04', log, 12, {
    gemini: async () => {
      throw rateLimited();
    },
    gemmaOptions: {
      fetchImpl: gemmaFetch(
        'Here you go: {"situation":"One fall at 02:10.","background":"No prior events.","assessment":"Fall alarm acknowledged.","recommendation":"Review fall-risk plan."}',
        calls
      ),
    },
  });
  assert.equal(note.source, 'gemma');
  assert.equal(note.situation, 'One fall at 02:10.');
});

test('extractJsonObject handles fences, prose and braces inside strings', () => {
  assert.deepEqual(extractJsonObject('Sure! ```json {"a": "x } y", "b": {"c": 1}} ``` done'), { a: 'x } y', b: { c: 1 } });
  assert.equal(extractJsonObject('no json here'), null);
});
