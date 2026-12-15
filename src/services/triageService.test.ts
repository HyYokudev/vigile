import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ADAPTION_RESPONSES_ENDPOINT,
  classifyAudioPitch,
  classifyEdgeSignal,
  classifyWithAdaption,
  computeDiscomfortIndex,
  DEMO_SCENARIOS,
  resetAdaptionClassifierCache,
  runClassifier,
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

test('CRITICAL tier requires movement_velocity > 0.85 and duration >= 10s', () => {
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

test('classifyWithAdaption and runClassifier fall back to local-rules-v1 when ADAPTION_MODEL_ID is unset', async () => {
  const prevKey = process.env.ADAPTION_API_KEY;
  const prevModel = process.env.ADAPTION_MODEL_ID;
  delete process.env.ADAPTION_API_KEY;
  delete process.env.ADAPTION_MODEL_ID;

  try {
    const signal = DEMO_SCENARIOS[2].payload;
    const result = await classifyWithAdaption(signal);
    assert.equal(result.classifierSource, 'local-rules-v1');
    assert.equal(result.tier, 'HIGH');
    assert.equal(result.requiresGemini, true);
    assert.equal(result.bypassCloudLatency, false);

    const viaRunner = await runClassifier(DEMO_SCENARIOS[3].payload);
    assert.equal(viaRunner.classifierSource, 'local-rules-v1');
    assert.equal(viaRunner.tier, 'CRITICAL');
    assert.equal(viaRunner.bypassCloudLatency, true);
  } finally {
    if (prevKey !== undefined) process.env.ADAPTION_API_KEY = prevKey;
    if (prevModel !== undefined) process.env.ADAPTION_MODEL_ID = prevModel;
  }
});

test('classifyWithAdaption posts locked 4-field JSON to Adaption Responses API and maps all 4 tiers', async () => {
  const origFetch = globalThis.fetch;
  const prevKey = process.env.ADAPTION_API_KEY;
  const prevModel = process.env.ADAPTION_MODEL_ID;

  process.env.ADAPTION_API_KEY = 'test-adaption-key';
  process.env.ADAPTION_MODEL_ID = 'adaption-vigile-v1';

  const capturedRequests: Array<{ url: string; auth: string | null; body: Record<string, unknown> }> = [];
  const tierCases: Array<{
    mockPayload: unknown;
    expectedTier: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
    requiresGemini: boolean;
    bypassCloudLatency: boolean;
    signal: (typeof DEMO_SCENARIOS)[number]['payload'];
  }> = [
    {
      mockPayload: { output_text: '{"tier":"LOW"}' },
      expectedTier: 'LOW',
      requiresGemini: false,
      bypassCloudLatency: false,
      signal: DEMO_SCENARIOS[0].payload,
    },
    {
      mockPayload: { output: [{ content: [{ text: 'MEDIUM' }] }] },
      expectedTier: 'MEDIUM',
      requiresGemini: true,
      bypassCloudLatency: false,
      signal: DEMO_SCENARIOS[1].payload,
    },
    {
      mockPayload: { choices: [{ message: { content: '{"tier":"HIGH"}' } }] },
      expectedTier: 'HIGH',
      requiresGemini: true,
      bypassCloudLatency: false,
      signal: DEMO_SCENARIOS[2].payload,
    },
    {
      mockPayload: { output_text: 'CRITICAL' },
      expectedTier: 'CRITICAL',
      requiresGemini: true,
      bypassCloudLatency: true,
      signal: DEMO_SCENARIOS[3].payload,
    },
  ];

  try {
    for (const c of tierCases) {
      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const headers = new Headers(init?.headers);
        capturedRequests.push({
          url: String(input),
          auth: headers.get('authorization'),
          body: JSON.parse(String(init?.body || '{}')) as Record<string, unknown>,
        });
        return new Response(JSON.stringify(c.mockPayload), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }) as typeof fetch;

      const result = await classifyWithAdaption(c.signal);
      assert.equal(result.classifierSource, 'adaption-api');
      assert.equal(result.tier, c.expectedTier);
      assert.equal(result.requiresGemini, c.requiresGemini);
      assert.equal(result.bypassCloudLatency, c.bypassCloudLatency);
      assert.equal(result.discomfortIndex, computeDiscomfortIndex(c.signal));
      if (c.expectedTier === 'LOW') {
        assert.deepEqual(result.triggeredSignals, []);
      } else {
        assert.ok(result.triggeredSignals.length > 0);
      }
    }

    assert.equal(capturedRequests.length, 4);
    assert.equal(capturedRequests[0].url, ADAPTION_RESPONSES_ENDPOINT);
    assert.equal(capturedRequests[0].auth, 'Bearer test-adaption-key');
    assert.equal(capturedRequests[0].body.model, 'adaption-vigile-v1');
    assert.ok(
      String(capturedRequests[2].body.input).includes(JSON.stringify(DEMO_SCENARIOS[2].payload))
    );
  } finally {
    globalThis.fetch = origFetch;
    if (prevKey !== undefined) process.env.ADAPTION_API_KEY = prevKey;
    else delete process.env.ADAPTION_API_KEY;
    if (prevModel !== undefined) process.env.ADAPTION_MODEL_ID = prevModel;
    else delete process.env.ADAPTION_MODEL_ID;
  }
});

test('classifyWithAdaption falls back cleanly to local-rules-v1 on API timeout or HTTP 500 error', async () => {
  const origFetch = globalThis.fetch;

  try {
    // 1. HTTP 500 response
    globalThis.fetch = (async () =>
      new Response(JSON.stringify({ error: 'upstream down' }), { status: 500 })) as typeof fetch;

    const on500 = await classifyWithAdaption(DEMO_SCENARIOS[2].payload, {
      apiKey: 'k',
      modelId: 'm',
      timeoutMs: 1000,
    });
    assert.equal(on500.classifierSource, 'local-rules-v1');
    assert.equal(on500.tier, 'HIGH');

    // 2. AbortError / timeout
    globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('The operation was aborted.');
          err.name = 'AbortError';
          reject(err);
        });
      })) as typeof fetch;

    const onTimeout = await classifyWithAdaption(DEMO_SCENARIOS[3].payload, {
      apiKey: 'k',
      modelId: 'm',
      timeoutMs: 30,
    });
    assert.equal(onTimeout.classifierSource, 'local-rules-v1');
    assert.equal(onTimeout.tier, 'CRITICAL');
    assert.equal(onTimeout.bypassCloudLatency, true);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('browser mode proxies via /api/adaption/classify and caches unconfigured fallback to protect 2Hz streams', async () => {
  const origFetch = globalThis.fetch;
  const origWindow = (globalThis as { window?: unknown }).window;

  resetAdaptionClassifierCache();
  let fetchCount = 0;

  (globalThis as { window?: unknown }).window = {
    location: { origin: 'http://127.0.0.1:3000', search: '', protocol: 'http:' },
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    dispatchEvent: () => true,
  };

  try {
    // 1. Server configured -> returns adaption-api tier
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      fetchCount++;
      assert.equal(String(input), '/api/adaption/classify');
      return new Response(
        JSON.stringify({ fallback: false, tier: 'HIGH', modelId: 'adaption-v1' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const okRes = await classifyWithAdaption(DEMO_SCENARIOS[2].payload);
    assert.equal(okRes.classifierSource, 'adaption-api');
    assert.equal(okRes.tier, 'HIGH');
    assert.equal(fetchCount, 1);

    // 2. Server unconfigured -> caches fallback for 30s so 2nd 2Hz call skips network
    globalThis.fetch = (async () => {
      fetchCount++;
      return new Response(
        JSON.stringify({ fallback: true, reason: 'ADAPTION_MODEL_ID not configured.' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const fb1 = await classifyWithAdaption(DEMO_SCENARIOS[1].payload);
    const fb2 = await classifyWithAdaption(DEMO_SCENARIOS[1].payload);
    assert.equal(fb1.classifierSource, 'local-rules-v1');
    assert.equal(fb2.classifierSource, 'local-rules-v1');
    assert.equal(fetchCount, 2); // 1 initial + 1 unconfigured probe, 3rd call hit 30s cache!
  } finally {
    resetAdaptionClassifierCache();
    globalThis.fetch = origFetch;
    if (origWindow === undefined) {
      delete (globalThis as { window?: unknown }).window;
    } else {
      (globalThis as { window?: unknown }).window = origWindow;
    }
  }
});

test('classifyEdgeSignal honors custom adaptive thresholds while preserving static defaults', () => {
  const borderline = {
    grimace_score: 0.38,
    movement_velocity: 0.33,
    audio_pitch_hz: 120,
    duration_sec: 4,
  };

  // Static default thresholds classify borderline values as MEDIUM
  const defaultRes = classifyEdgeSignal(borderline);
  assert.equal(defaultRes.tier, 'MEDIUM');

  // Adapted thresholds raised for noisy/expressive patient keep borderline in LOW
  const adaptedRes = classifyEdgeSignal(borderline, {
    mediumGrimaceScore: 0.45,
    highGrimaceScore: 0.78,
    mediumMovementVelocity: 0.42,
    highMovementVelocity: 0.65,
    criticalMovementVelocity: 0.9,
  });
  assert.equal(adaptedRes.tier, 'LOW');
  assert.deepEqual(adaptedRes.triggeredSignals, []);
});
