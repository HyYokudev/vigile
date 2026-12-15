import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { WebSocket } from 'ws';
import { createVigileServer } from '../server';
import { buildSirenWav } from './localSiren';
import { VoiceCache, elevenLabsKeyProblem } from './voiceCache';

function openSocket(url: string): Promise<{ ws: WebSocket; messages: any[]; next: (pred: (m: any) => boolean, ms?: number) => Promise<any> }> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    const messages: any[] = [];
    const waiters: { pred: (m: any) => boolean; resolve: (m: any) => void }[] = [];
    ws.on('message', (data) => {
      const msg = JSON.parse(data.toString());
      messages.push(msg);
      for (const w of [...waiters]) {
        if (w.pred(msg)) {
          waiters.splice(waiters.indexOf(w), 1);
          w.resolve(msg);
        }
      }
    });
    const next = (pred: (m: any) => boolean, ms = 4000) =>
      new Promise<any>((res, rej) => {
        const found = messages.find(pred);
        if (found) return res(found);
        const timer = setTimeout(() => rej(new Error('Timed out waiting for message')), ms);
        waiters.push({ pred, resolve: (m) => (clearTimeout(timer), res(m)) });
      });
    ws.once('open', () => resolve({ ws, messages, next }));
    ws.once('error', reject);
  });
}

test('pipeline end to end: sensor slump -> stimulus command -> response -> LOW; fall -> CRITICAL', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vigile-pipe-'));
  process.env.VIGILE_DATA_DIR = dataDir;
  const srv = await createVigileServer({
    port: 0,
    host: '127.0.0.1',
    disableVite: true,
    telemetryPort: null,
    localSiren: false,
    pipelineGemini: false,
  });
  const base = `http://127.0.0.1:${srv.port}`;
  const wsBase = `ws://127.0.0.1:${srv.port}/ws/telemetry`;

  try {
    const sensor = await openSocket(`${wsBase}?role=sensor&bedId=BED-04`);
    const viewer = await openSocket(`${wsBase}?role=viewer`);
    await sensor.next((m) => m.type === 'welcome');
    await viewer.next((m) => m.type === 'welcome');

    // Daytime: make sure Bedtime is off for a deterministic test.
    const bedtime = await fetch(`${base}/api/pipeline/bedtime`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'off' }),
    }).then((r) => r.json());
    assert.equal(bedtime.active, false);

    sensor.ws.send(
      JSON.stringify({
        grimace_score: 0,
        movement_velocity: 0.01,
        audio_pitch_hz: 0,
        duration_sec: 0,
        camera_mode: 'cctv_vision_only',
        anomaly_type: 'SILENT_SLUMP',
        stillness_sec: 11,
        in_bed_zone: true,
      })
    );

    const command = await sensor.next((m) => m.command === 'START_STIMULUS_CHECK');
    assert.equal(command.bed_id, 'BED-04');
    assert.equal(command.window_sec, 8);
    const pending = await viewer.next((m) => m.type === 'decision' && m.decision.outcome === 'STIMULUS_PENDING');
    assert.equal(pending.decision.anomalyType, 'SILENT_SLUMP');
    await viewer.next((m) => m.type === 'telemetry' && m.payload.anomaly_type === 'SILENT_SLUMP');

    // Sensor reports the patient moved.
    sensor.ws.send(JSON.stringify({ grimace_score: 0, movement_velocity: 0.02, audio_pitch_hz: 0, duration_sec: 0, stimulus_result: 'RESPONDED' }));
    const resolved = await viewer.next((m) => m.type === 'decision' && m.decision.outcome === 'RESOLVED_RESPONDED');
    assert.equal(resolved.decision.tier, 'LOW');

    // HTTP ingest feeds the same pipeline.
    const http = await fetch(`${base}/api/edge/signal?bedId=BED-04`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        grimace_score: 0,
        movement_velocity: 0.88,
        audio_pitch_hz: 0,
        duration_sec: 12,
        vertical_drop: 0.42,
        in_bed_zone: false,
        stillness_sec: 8,
        anomaly_type: 'BED_FALL',
      }),
    });
    assert.equal(http.status, 200);
    const critical = await viewer.next((m) => m.type === 'decision' && m.decision.tier === 'CRITICAL');
    assert.equal(critical.decision.anomalyType, 'BED_FALL');
    const gemini = await viewer.next((m) => m.type === 'gemini' && m.decisionId === critical.decision.id);
    assert.equal(gemini.status, 'SKIPPED');

    // Ack + state + funnel
    const ack = await fetch(`${base}/api/pipeline/ack`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decisionId: critical.decision.id }),
    }).then((r) => r.json());
    assert.equal(ack.ok, true);
    const state = await fetch(`${base}/api/pipeline/state`).then((r) => r.json());
    assert.equal(state.funnel.rawEvents, 2);
    assert.equal(state.funnel.resolvedByStimulus, 1);
    assert.equal(state.funnel.nurseAlerts, 1);
    assert.equal(state.funnel.acknowledged, 1);
    assert.equal(state.sockets.sensors, 1);

    // Handover works offline (Gemini disabled -> no key needed for the deterministic note)
    const handover = await fetch(`${base}/api/pipeline/handover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bedId: 'BED-04' }),
    }).then((r) => r.json());
    assert.match(handover.situation, /BED-04/);

    // Viewer can start a manual check over the socket, like the spec's dashboard does.
    viewer.ws.send(JSON.stringify({ command: 'START_STIMULUS_CHECK', bed_id: 'BED-04', language: 'ta' }));
    const manual = await sensor.next((m) => m.command === 'START_STIMULUS_CHECK' && m.language === 'ta');
    assert.match(manual.prompt_text, /கேட்கிறதா/);

    // Bad payloads get an error, not a crash.
    sensor.ws.send(JSON.stringify({ movement_velocity: 3 }));
    const err = await sensor.next((m) => m.type === 'error');
    assert.match(err.error, /Missing required field|must be/);

    // Offline siren file is a real WAV.
    const wav = await fetch(`${base}/api/alarm/siren.wav`);
    assert.equal(wav.headers.get('content-type'), 'audio/wav');
    assert.equal(Buffer.from(await wav.arrayBuffer()).subarray(0, 4).toString(), 'RIFF');

    sensor.ws.close();
    viewer.ws.close();
  } finally {
    await srv.close();
    delete process.env.VIGILE_DATA_DIR;
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('siren WAV has a valid header and ~2.5 s of audio', () => {
  const wav = buildSirenWav();
  assert.equal(wav.subarray(0, 4).toString(), 'RIFF');
  assert.equal(wav.subarray(8, 12).toString(), 'WAVE');
  const seconds = wav.readUInt32LE(40) / 2 / 22050;
  assert.ok(seconds > 1.5 && seconds < 4, `unexpected length ${seconds}`);
});

test('voice cache: fetches once, then serves from disk with no network', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'vigile-voice-'));
  const prevKey = process.env.ELEVENLABS_API_KEY;
  process.env.ELEVENLABS_API_KEY = 'sk_test-key';
  let calls = 0;
  const cache = new VoiceCache({
    dir,
    fetchImpl: (async () => {
      calls++;
      return new Response(Buffer.alloc(2048, 1), { status: 200, headers: { 'Content-Type': 'audio/mpeg' } });
    }) as typeof fetch,
  });
  try {
    const first = await cache.getOrFetch('Bed 04, just checking in.');
    assert.equal(first.ok && first.cached, false);
    const second = await cache.getOrFetch('Bed 04, just checking in.');
    assert.equal(second.ok && second.cached, true);
    assert.equal(calls, 1);
    assert.ok(cache.cachedFileName('Bed 04, just checking in.'));
    assert.equal(cache.resolveClip('../../etc/passwd'), null);

    // Offline and uncached -> graceful failure so the browser can use Web Speech.
    const offline = new VoiceCache({
      dir,
      fetchImpl: (async () => {
        throw new TypeError('fetch failed');
      }) as typeof fetch,
    });
    const miss = await offline.getOrFetch('A phrase never heard before');
    assert.equal(miss.ok, false);
  } finally {
    if (prevKey === undefined) delete process.env.ELEVENLABS_API_KEY;
    else process.env.ELEVENLABS_API_KEY = prevKey;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('voice: a pasted key ID (not sk_) and ElevenLabs error details are reported clearly', async () => {
  assert.match(elevenLabsKeyProblem('abcd1234efgh5678ijkl') ?? '', /key ID, not the secret key/);
  assert.equal(elevenLabsKeyProblem('sk_live_123'), null);
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'vigile-voice-err-'));
  const prev = process.env.ELEVENLABS_API_KEY;
  process.env.ELEVENLABS_API_KEY = 'sk_test';
  try {
    const cache = new VoiceCache({
      dir,
      fetchImpl: (async () =>
        new Response(JSON.stringify({ detail: { code: 'invalid_api_key', message: 'bad key' } }), { status: 401 })) as typeof fetch,
    });
    const r = await cache.getOrFetch('hello');
    assert.equal(r.ok, false);
    assert.match(r.ok ? '' : r.reason, /HTTP 401 \(invalid_api_key: bad key\)/);
  } finally {
    if (prev === undefined) delete process.env.ELEVENLABS_API_KEY;
    else process.env.ELEVENLABS_API_KEY = prev;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
