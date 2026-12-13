import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import jpeg from 'jpeg-js';
import { WebSocket } from 'ws';
import {
  createVigileServer,
  extractAdaptionOutputText,
  parseAdaptionTier,
} from '../server';
import {
  detectCctvKind,
  extractJpegFramesFromBuffer,
  maskUrlCredentials,
  validateCctvUrl,
} from './cctvIngestor';
import { TunnelManager } from './tunnelManager';

function makeSolidOrPatternJpeg(width: number, height: number, variant: 'calm' | 'active'): Buffer {
  const data = Buffer.alloc(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const val =
        variant === 'calm'
          ? 110
          : (Math.floor(x / 8) + Math.floor(y / 8)) % 2 === 0
            ? 235
            : 25;
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }
  return Buffer.from(jpeg.encode({ data, width, height }, 75).data);
}

function connectWs(url: string): Promise<WebSocket> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    ws.once('open', () => resolve(ws));
    ws.once('error', (err) => reject(err));
  });
}

function connectWsAndReadWelcome(
  url: string,
  timeoutMs = 5000
): Promise<{ ws: WebSocket; welcome: Record<string, unknown> }> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    const timer = setTimeout(() => {
      cleanup();
      ws.terminate();
      reject(new Error(`Timed out after ${timeoutMs}ms waiting for WebSocket welcome.`));
    }, timeoutMs);

    const onMessage = (raw: Buffer | ArrayBuffer | Buffer[]) => {
      try {
        const parsed = JSON.parse(raw.toString()) as Record<string, unknown>;
        if (parsed.type === 'welcome') {
          cleanup();
          resolve({ ws, welcome: parsed });
        }
      } catch {
        // Ignore non-JSON frames
      }
    };

    const onError = (err: Error) => {
      cleanup();
      reject(err);
    };

    const cleanup = () => {
      clearTimeout(timer);
      ws.off('message', onMessage);
      ws.off('error', onError);
    };

    ws.on('message', onMessage);
    ws.once('error', onError);
  });
}

function waitForWsMessage(
  ws: WebSocket,
  predicate: (msg: Record<string, unknown>) => boolean,
  timeoutMs = 5000
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`Timed out after ${timeoutMs}ms waiting for WebSocket message.`));
    }, timeoutMs);

    const onMessage = (raw: Buffer | ArrayBuffer | Buffer[]) => {
      try {
        const parsed = JSON.parse(raw.toString()) as Record<string, unknown>;
        if (predicate(parsed)) {
          cleanup();
          resolve(parsed);
        }
      } catch {
        // Ignore non-JSON frames
      }
    };

    const onClose = () => {
      cleanup();
      reject(new Error('WebSocket closed before expected message arrived.'));
    };

    const cleanup = () => {
      clearTimeout(timer);
      ws.off('message', onMessage);
      ws.off('close', onClose);
    };

    ws.on('message', onMessage);
    ws.once('close', onClose);
  });
}

test('TunnelManager manages token lifecycle, auth rules, manual public URL, and QR info', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vigile-token-test-'));
  const prevDataDir = process.env.VIGILE_DATA_DIR;
  const prevPairToken = process.env.VIGILE_PAIR_TOKEN;
  const prevCfPath = process.env.CLOUDFLARED_PATH;
  delete process.env.VIGILE_PAIR_TOKEN;
  process.env.VIGILE_DATA_DIR = tmpDir;
  process.env.CLOUDFLARED_PATH = path.join(tmpDir, 'nonexistent-cloudflared.exe');

  try {
    const tm = new TunnelManager(3055);
    const initialToken = tm.getToken();
    assert.equal(initialToken.length, 8);
    assert.ok(fs.existsSync(path.join(tmpDir, '.vigile-token')));

    // Localhost without proxy headers is authorized frictionlessly
    const localOk = tm.checkAuth({
      headers: { host: 'localhost:3055' },
      socket: { remoteAddress: '127.0.0.1' } as never,
      url: '/api/feeds',
    });
    assert.equal(localOk.authorized, true);
    assert.equal(localOk.isLocal, true);

    // Localhost with an explicitly wrong token is rejected
    const localBadToken = tm.checkAuth({
      headers: { host: 'localhost:3055', 'x-vigile-token': 'WRONGTOK' },
      socket: { remoteAddress: '127.0.0.1' } as never,
      url: '/api/feeds',
    });
    assert.equal(localBadToken.authorized, false);

    // Cloudflare tunnel traffic arrives on loopback TCP but includes CF headers -> requires token!
    const tunnelNoToken = tm.checkAuth({
      headers: {
        host: 'demo-room.trycloudflare.com',
        'cf-connecting-ip': '198.51.100.12',
      },
      socket: { remoteAddress: '127.0.0.1' } as never,
      url: '/api/connect/info',
    });
    assert.equal(tunnelNoToken.authorized, false);
    assert.equal(tunnelNoToken.isLocal, false);

    const tunnelWithToken = tm.checkAuth({
      headers: {
        host: 'demo-room.trycloudflare.com',
        'cf-connecting-ip': '198.51.100.12',
      },
      socket: { remoteAddress: '127.0.0.1' } as never,
      url: `/api/connect/info?token=${initialToken}`,
    });
    assert.equal(tunnelWithToken.authorized, true);

    // Rotate invalidates old token
    const rotated = tm.rotateToken();
    assert.notEqual(rotated, initialToken);
    assert.equal(tm.verifyToken(initialToken), false);
    assert.equal(tm.verifyToken(rotated), true);

    // Manual publicUrl override + QR code generation
    const badManual = tm.setManualPublicUrl('ftp://invalid.example.com');
    assert.equal(badManual.ok, false);

    const goodManual = tm.setManualPublicUrl('https://vigile-care.example.org/');
    assert.equal(goodManual.ok, true);
    assert.equal(goodManual.status.publicUrl, 'https://vigile-care.example.org');

    const connectInfo = await tm.getConnectInfo('BED-04');
    assert.equal(connectInfo.token, rotated);
    assert.equal(connectInfo.port, 3055);
    assert.equal(connectInfo.publicUrl, 'https://vigile-care.example.org');
    assert.ok(connectInfo.mobileCameraUrl.includes('mode=camera'));
    assert.ok(connectInfo.mobileMonitorUrl.includes('mode=monitor'));
    assert.ok(connectInfo.mobileCameraQrDataUrl.startsWith('data:image/png;base64,'));
    assert.ok(connectInfo.mobileMonitorQrDataUrl.startsWith('data:image/png;base64,'));

    tm.dispose();
  } finally {
    if (prevDataDir === undefined) delete process.env.VIGILE_DATA_DIR;
    else process.env.VIGILE_DATA_DIR = prevDataDir;
    if (prevPairToken === undefined) delete process.env.VIGILE_PAIR_TOKEN;
    else process.env.VIGILE_PAIR_TOKEN = prevPairToken;
    if (prevCfPath === undefined) delete process.env.CLOUDFLARED_PATH;
    else process.env.CLOUDFLARED_PATH = prevCfPath;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('CCTV URL validation, credential masking, and JPEG frame extraction work cleanly', () => {
  assert.equal(validateCctvUrl('').valid, false);
  assert.equal(validateCctvUrl('file:///C:/secret.mp4').valid, false);

  const rtspCheck = validateCctvUrl('rtsp://nurse:SuperSecret99@192.168.1.50:554/stream1');
  assert.equal(rtspCheck.valid, true);
  assert.equal(rtspCheck.kind, 'cctv-rtsp');
  assert.ok(!rtspCheck.maskedUrl?.includes('SuperSecret99'));
  assert.ok(rtspCheck.maskedUrl?.includes('***'));

  assert.equal(detectCctvKind('https://cam.local/live/index.m3u8?token=1'), 'cctv-hls');
  assert.equal(detectCctvKind('http://192.168.1.25:8080/video'), 'cctv-http');
  assert.equal(
    maskUrlCredentials('http://admin:myPass@10.0.0.12/mjpeg'),
    'http://admin:***@10.0.0.12/mjpeg'
  );

  const frame1 = Buffer.from([0xff, 0xd8, 0x01, 0x02, 0xff, 0xd9]);
  const frame2 = Buffer.from([0xff, 0xd8, 0x03, 0x04, 0x05, 0xff, 0xd9]);
  const partial = Buffer.from([0xff, 0xd8, 0x06, 0x07]);
  const combined = Buffer.concat([Buffer.from([0x00, 0x11]), frame1, frame2, partial]);

  const extracted = extractJpegFramesFromBuffer(combined);
  assert.equal(extracted.frames.length, 2);
  assert.deepEqual(extracted.frames[0], frame1);
  assert.deepEqual(extracted.frames[1], frame2);
  assert.deepEqual(extracted.remainder, partial);
});

test('HTTP routes, CORS, WebSocket /ws/feed relay, and SSE /api/edge/stream work end-to-end', async () => {
  const srv = await createVigileServer({ port: 0, host: '127.0.0.1', disableVite: true });
  const baseUrl = `http://127.0.0.1:${srv.port}`;
  const wsBaseUrl = `ws://127.0.0.1:${srv.port}`;
  const token = srv.tunnelManager.getToken();

  try {
    // 1. CORS preflight for Capacitor / Mobile origins
    const preflight = await fetch(`${baseUrl}/api/connect/info`, {
      method: 'OPTIONS',
      headers: {
        Origin: 'capacitor://localhost',
        'Access-Control-Request-Method': 'GET',
        'Access-Control-Request-Headers': 'x-vigile-token, content-type',
      },
    });
    assert.ok(preflight.status === 200 || preflight.status === 204);
    assert.equal(preflight.headers.get('access-control-allow-origin'), 'capacitor://localhost');

    // 2. Health & auth enforcement
    const healthOk = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthOk.status, 200);
    const healthJson = (await healthOk.json()) as { status: string };
    assert.equal(healthJson.status, 'ok');

    const healthBadToken = await fetch(`${baseUrl}/api/health`, {
      headers: { 'x-vigile-token': 'INVALID1' },
    });
    assert.equal(healthBadToken.status, 401);

    // 3. Connect info & QR data URLs
    const connectRes = await fetch(`${baseUrl}/api/connect/info?bedId=BED-04`);
    assert.equal(connectRes.status, 200);
    const connectData = (await connectRes.json()) as {
      token: string;
      mobileCameraQrDataUrl: string;
      mobileMonitorQrDataUrl: string;
    };
    assert.equal(connectData.token, token);
    assert.ok(connectData.mobileCameraQrDataUrl.startsWith('data:image/png;base64,'));
    assert.ok(connectData.mobileMonitorQrDataUrl.startsWith('data:image/png;base64,'));

    // 4. Reject bad WebSocket token
    await assert.rejects(
      connectWs(`${wsBaseUrl}/ws/feed?role=viewer&bedId=BED-04&token=BADTOKEN`)
    );

    // 5. Connect SSE stream, WS viewer, and WS sender
    const sseAbort = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/edge/stream?token=${token}`, {
      signal: sseAbort.signal,
    });
    assert.equal(sseRes.status, 200);
    const sseReader = sseRes.body!.getReader();

    const { ws: viewer, welcome: viewerWelcome } = await connectWsAndReadWelcome(
      `${wsBaseUrl}/ws/feed?role=viewer&bedId=BED-04&token=${token}`
    );
    assert.equal(viewerWelcome.role, 'viewer');

    const { ws: sender, welcome: senderWelcome } = await connectWsAndReadWelcome(
      `${wsBaseUrl}/ws/feed?role=sender&bedId=BED-04&sourceKind=remote-mobile&label=WardPhone&token=${token}`
    );
    const feedId = senderWelcome.feedId as string;
    assert.ok(feedId);

    // Send JPEG frame from mobile sender -> verify viewer & snapshot endpoint receive it
    const jpegBuf = makeSolidOrPatternJpeg(160, 120, 'calm');
    const framePromise = waitForWsMessage(viewer, (m) => m.type === 'frame');
    sender.send(
      JSON.stringify({
        type: 'frame',
        jpegBase64: jpegBuf.toString('base64'),
        width: 160,
        height: 120,
        ts: Date.now(),
      })
    );
    const frameMsg = await framePromise;
    assert.equal(frameMsg.feedId, feedId);
    assert.equal(frameMsg.jpegBase64, jpegBuf.toString('base64'));

    const snapRes = await fetch(`${baseUrl}/api/feeds/snapshot/${encodeURIComponent(feedId)}`);
    assert.equal(snapRes.status, 200);
    assert.equal(snapRes.headers.get('content-type'), 'image/jpeg');

    // Send telemetry from mobile sender -> verify viewer & SSE stream receive it
    const telemetryPromise = waitForWsMessage(viewer, (m) => m.type === 'telemetry');
    const sampleSignal = {
      grimace_score: 0.78,
      movement_velocity: 0.61,
      audio_pitch_hz: 340,
      duration_sec: 9.5,
    };
    sender.send(
      JSON.stringify({
        type: 'telemetry',
        payload: sampleSignal,
        motionBands: [0.1, 0.2, 0.5],
        waveform: [0, 0.2, -0.2],
        micRms: 0.08,
      })
    );
    const telemetryMsg = await telemetryPromise;
    assert.deepEqual(telemetryMsg.payload, sampleSignal);

    // Read SSE chunks until edge-signal arrives
    const decoder = new TextDecoder();
    let sseText = '';
    const deadline = Date.now() + 3000;
    while (!sseText.includes('"edge-signal"') && Date.now() < deadline) {
      const { value, done } = await sseReader.read();
      if (done) break;
      sseText += decoder.decode(value, { stream: true });
    }
    assert.ok(sseText.includes('"edge-signal"'));
    assert.ok(sseText.includes('"grimace_score":0.78'));

    // Cleanup connections
    const removedPromise = waitForWsMessage(
      viewer,
      (m) => m.type === 'feed-removed' && m.feedId === feedId
    );
    sender.close();
    await removedPromise;

    viewer.close();
    sseAbort.abort();
  } finally {
    await srv.close();
  }
});

test('CCTV ffmpeg ingestion processes live HTTP MJPEG stream into frames and telemetry and stops cleanly', async () => {
  const calmJpeg = makeSolidOrPatternJpeg(160, 120, 'calm');
  const activeJpeg = makeSolidOrPatternJpeg(160, 120, 'active');
  const mjpegClients = new Set<http.ServerResponse>();
  let frameTick = 0;

  const mjpegServer = http.createServer((_req, res) => {
    res.writeHead(200, {
      'Content-Type': 'multipart/x-mixed-replace; boundary=testframe',
      'Cache-Control': 'no-cache',
    });
    mjpegClients.add(res);
    res.on('close', () => mjpegClients.delete(res));
  });

  await new Promise<void>((resolve) => mjpegServer.listen(0, '127.0.0.1', resolve));
  const mjpegPort = (mjpegServer.address() as { port: number }).port;

  const pushTimer = setInterval(() => {
    const img = frameTick++ % 2 === 0 ? calmJpeg : activeJpeg;
    for (const res of mjpegClients) {
      try {
        res.write(`--testframe\r\nContent-Type: image/jpeg\r\nContent-Length: ${img.length}\r\n\r\n`);
        res.write(img);
        res.write('\r\n');
      } catch {
        mjpegClients.delete(res);
      }
    }
  }, 150);

  const srv = await createVigileServer({ port: 0, host: '127.0.0.1', disableVite: true });
  const baseUrl = `http://127.0.0.1:${srv.port}`;
  const wsBaseUrl = `ws://127.0.0.1:${srv.port}`;
  const token = srv.tunnelManager.getToken();

  try {
    const { ws: viewer } = await connectWsAndReadWelcome(
      `${wsBaseUrl}/ws/feed?role=viewer&bedId=BED-09&token=${token}`
    );

    const framePromise = waitForWsMessage(viewer, (m) => m.type === 'frame', 10000);
    const telemetryPromise = waitForWsMessage(
      viewer,
      (m) =>
        m.type === 'telemetry' &&
        typeof (m.payload as { movement_velocity?: number })?.movement_velocity === 'number' &&
        (m.payload as { movement_velocity: number }).movement_velocity > 0.1,
      10000
    );

    const createRes = await fetch(`${baseUrl}/api/feeds/cctv`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        bedId: 'BED-09',
        name: 'Synthetic Room 9 Cam',
        url: `http://nurse:SecretPass123@127.0.0.1:${mjpegPort}/stream.mjpg`,
        audioEnabled: false,
      }),
    });
    assert.equal(createRes.status, 201);
    const created = (await createRes.json()) as {
      ok: boolean;
      feed: { id: string; kind: string; maskedUrl: string };
    };
    assert.equal(created.ok, true);
    assert.equal(created.feed.kind, 'cctv-http');
    assert.ok(!created.feed.maskedUrl.includes('SecretPass123'));
    assert.ok(created.feed.maskedUrl.includes('***'));

    const frameMsg = await framePromise;
    assert.equal(frameMsg.feedId, created.feed.id);
    assert.ok(typeof frameMsg.jpegBase64 === 'string' && frameMsg.jpegBase64.length > 100);

    const telemetryMsg = await telemetryPromise;
    assert.equal(telemetryMsg.feedId, created.feed.id);
    const sig = telemetryMsg.payload as {
      grimace_score: number;
      movement_velocity: number;
      audio_pitch_hz: number;
      duration_sec: number;
    };
    assert.ok(sig.movement_velocity > 0.1);
    assert.ok(sig.grimace_score > 0.1);

    const feedsRes = await fetch(`${baseUrl}/api/feeds`);
    const feedsJson = (await feedsRes.json()) as { feeds: Array<{ id: string; maskedUrl?: string }> };
    assert.ok(feedsJson.feeds.some((f) => f.id === created.feed.id));

    const snapRes = await fetch(`${baseUrl}/api/feeds/snapshot/${created.feed.id}`);
    assert.equal(snapRes.status, 200);
    assert.equal(snapRes.headers.get('content-type'), 'image/jpeg');

    const delRes = await fetch(`${baseUrl}/api/feeds/cctv/${created.feed.id}`, {
      method: 'DELETE',
    });
    assert.equal(delRes.status, 200);

    const afterFeedsRes = await fetch(`${baseUrl}/api/feeds`);
    const afterFeedsJson = (await afterFeedsRes.json()) as { feeds: Array<{ id: string }> };
    assert.equal(afterFeedsJson.feeds.some((f) => f.id === created.feed.id), false);

    viewer.close();
  } finally {
    clearInterval(pushTimer);
    for (const res of mjpegClients) {
      res.end();
    }
    mjpegClients.clear();
    await new Promise<void>((resolve) => mjpegServer.close(() => resolve()));
    await srv.close();
  }
});

test('POST /api/adaption/classify handles unconfigured fallback, mock Responses API tiers, errors, and timeouts', async () => {
  // Unit check for response text extraction and tier parsing across supported shapes
  assert.equal(
    parseAdaptionTier(extractAdaptionOutputText({ output_text: 'HIGH' })),
    'HIGH'
  );
  assert.equal(
    parseAdaptionTier(
      extractAdaptionOutputText({
        output: [{ content: [{ text: '```json\n{"tier":"CRITICAL"}\n```' }] }],
      })
    ),
    'CRITICAL'
  );
  assert.equal(
    parseAdaptionTier(
      extractAdaptionOutputText({
        choices: [{ message: { content: 'MEDIUM' } }],
      })
    ),
    'MEDIUM'
  );

  const prevApiKey = process.env.ADAPTION_API_KEY;
  const prevModelId = process.env.ADAPTION_MODEL_ID;
  const prevResponsesUrl = process.env.ADAPTION_RESPONSES_URL;

  let mockMode: 'output_text' | 'output_nested' | 'choices' | 'http_500' | 'garbage' | 'timeout' =
    'output_text';
  const captured = {
    authHeader: '',
    body: null as Record<string, unknown> | null,
  };

  const mockAdaptionServer = http.createServer((req, res) => {
    captured.authHeader = String(req.headers.authorization || '');
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => {
      try {
        captured.body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<
          string,
          unknown
        >;
      } catch {
        captured.body = null;
      }

      if (mockMode === 'http_500') {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Upstream server error' }));
        return;
      }
      if (mockMode === 'timeout') {
        setTimeout(() => {
          if (!res.destroyed && !res.writableEnded) {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ output_text: 'LOW' }));
          }
        }, 4200);
        return;
      }

      res.writeHead(200, { 'Content-Type': 'application/json' });
      if (mockMode === 'output_text') {
        res.end(JSON.stringify({ output_text: 'HIGH' }));
      } else if (mockMode === 'output_nested') {
        res.end(
          JSON.stringify({
            output: [{ content: [{ text: '{"tier":"CRITICAL"}' }] }],
          })
        );
      } else if (mockMode === 'choices') {
        res.end(
          JSON.stringify({
            choices: [{ message: { content: 'MEDIUM' } }],
          })
        );
      } else {
        res.end(JSON.stringify({ output_text: 'UNRECOGNIZED_STATUS' }));
      }
    });
  });

  await new Promise<void>((resolve) => mockAdaptionServer.listen(0, '127.0.0.1', resolve));
  const mockPort = (mockAdaptionServer.address() as { port: number }).port;

  delete process.env.ADAPTION_API_KEY;
  delete process.env.ADAPTION_MODEL_ID;
  delete process.env.ADAPTION_RESPONSES_URL;

  const srv = await createVigileServer({ port: 0, host: '127.0.0.1', disableVite: true });
  const baseUrl = `http://127.0.0.1:${srv.port}`;

  try {
    // 1. Unconfigured health & classify fallback
    const healthUnconfigured = (await fetch(`${baseUrl}/api/health`).then((r) =>
      r.json()
    )) as { adaptionConfigured: boolean; adaptionModelConfigured: boolean };
    assert.equal(healthUnconfigured.adaptionConfigured, false);
    assert.equal(healthUnconfigured.adaptionModelConfigured, false);

    const invalidRes = await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ grimace_score: 99 }),
    });
    assert.equal(invalidRes.status, 400);

    const validSignal = {
      grimace_score: 0.84,
      movement_velocity: 0.62,
      audio_pitch_hz: 360,
      duration_sec: 12,
    };

    const unconfiguredRes = await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    });
    assert.equal(unconfiguredRes.status, 200);
    const unconfiguredJson = (await unconfiguredRes.json()) as {
      fallback: boolean;
      reason?: string;
    };
    assert.equal(unconfiguredJson.fallback, true);
    assert.ok(unconfiguredJson.reason?.includes('not configured'));

    // 2. Configured mock Responses API checks
    process.env.ADAPTION_API_KEY = 'test-adaption-secret-key';
    process.env.ADAPTION_MODEL_ID = 'vigile-painad-v1';
    process.env.ADAPTION_RESPONSES_URL = `http://127.0.0.1:${mockPort}/api/v1/responses`;

    const healthConfigured = (await fetch(`${baseUrl}/api/health`).then((r) =>
      r.json()
    )) as { adaptionConfigured: boolean; adaptionModelConfigured: boolean };
    assert.equal(healthConfigured.adaptionConfigured, true);
    assert.equal(healthConfigured.adaptionModelConfigured, true);

    mockMode = 'output_text';
    const highJson = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as {
      fallback: boolean;
      tier?: string;
      modelId?: string;
      rawOutput?: string;
    };
    assert.equal(highJson.fallback, false);
    assert.equal(highJson.tier, 'HIGH');
    assert.equal(highJson.modelId, 'vigile-painad-v1');
    assert.equal(captured.authHeader, 'Bearer test-adaption-secret-key');
    assert.equal(captured.body?.model, 'vigile-painad-v1');

    mockMode = 'output_nested';
    const critJson = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as { fallback: boolean; tier?: string };
    assert.equal(critJson.fallback, false);
    assert.equal(critJson.tier, 'CRITICAL');

    mockMode = 'choices';
    const medJson = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as { fallback: boolean; tier?: string };
    assert.equal(medJson.fallback, false);
    assert.equal(medJson.tier, 'MEDIUM');

    // 3. Upstream HTTP 500, unparseable output, and timeout all return clean fallback: true
    mockMode = 'http_500';
    const err500Json = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as { fallback: boolean; reason?: string };
    assert.equal(err500Json.fallback, true);
    assert.ok(err500Json.reason?.includes('500'));

    mockMode = 'garbage';
    const garbageJson = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as { fallback: boolean };
    assert.equal(garbageJson.fallback, true);

    mockMode = 'timeout';
    const timeoutJson = (await fetch(`${baseUrl}/api/adaption/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(validSignal),
    }).then((r) => r.json())) as { fallback: boolean; reason?: string };
    assert.equal(timeoutJson.fallback, true);
    assert.ok(timeoutJson.reason);
  } finally {
    if (prevApiKey === undefined) delete process.env.ADAPTION_API_KEY;
    else process.env.ADAPTION_API_KEY = prevApiKey;
    if (prevModelId === undefined) delete process.env.ADAPTION_MODEL_ID;
    else process.env.ADAPTION_MODEL_ID = prevModelId;
    if (prevResponsesUrl === undefined) delete process.env.ADAPTION_RESPONSES_URL;
    else process.env.ADAPTION_RESPONSES_URL = prevResponsesUrl;
    await new Promise<void>((resolve) => mockAdaptionServer.close(() => resolve()));
    await srv.close();
  }
});
