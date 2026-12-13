import dotenv from 'dotenv';
import cors from 'cors';
import express, { type Request, type Response } from 'express';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { CctvIngestor } from './server/cctvIngestor';
import { LiveRelay } from './server/liveRelay';
import { TunnelManager } from './server/tunnelManager';
import { validateEdgePayload } from './src/services/triageService';
import type {
  CctvFeedCreateInput,
  EdgeSignalPayload,
  FeedSourceKind,
  TriageTier,
} from './src/types/telemetry';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load default .env and optional VIGILE_DATA_DIR/.env (Electron userData support)
dotenv.config();
if (process.env.VIGILE_DATA_DIR?.trim()) {
  const userEnvPath = path.join(process.env.VIGILE_DATA_DIR.trim(), '.env');
  if (fs.existsSync(userEnvPath)) {
    dotenv.config({ path: userEnvPath, override: false });
  }
}

const DEFAULT_PORT = Number(process.env.PORT || 3000);
const GEMINI_MODEL = 'gemini-4-hydrogen';
const DEFAULT_ELEVENLABS_VOICE_ID = '21m00Tcm4TlvDq8ikWAM'; // Rachel
const DEFAULT_ADAPTION_RESPONSES_URL = 'https://api.prod.adaptionlabs.ai/api/v1/responses';
const MAX_SSE_CLIENTS = 25;
const VALID_TRIAGE_TIERS = new Set<TriageTier>(['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']);

function normalizeTierLabel(candidate: unknown): TriageTier | null {
  if (typeof candidate !== 'string') return null;
  const upper = candidate.trim().toUpperCase();
  return VALID_TRIAGE_TIERS.has(upper as TriageTier) ? (upper as TriageTier) : null;
}

export function extractAdaptionOutputText(data: unknown): string {
  if (!data || typeof data !== 'object') return '';
  const record = data as Record<string, unknown>;

  if (typeof record.output_text === 'string' && record.output_text.trim().length > 0) {
    return record.output_text.trim();
  }

  if (Array.isArray(record.output)) {
    for (const item of record.output) {
      if (!item || typeof item !== 'object') continue;
      const itemObj = item as Record<string, unknown>;
      if (typeof itemObj.text === 'string' && itemObj.text.trim().length > 0) {
        return itemObj.text.trim();
      }
      if (Array.isArray(itemObj.content)) {
        for (const part of itemObj.content) {
          if (typeof part === 'string' && part.trim().length > 0) {
            return part.trim();
          }
          if (part && typeof part === 'object') {
            const textVal = (part as Record<string, unknown>).text;
            if (typeof textVal === 'string' && textVal.trim().length > 0) {
              return textVal.trim();
            }
          }
        }
      }
    }
  }

  if (Array.isArray(record.choices) && record.choices.length > 0) {
    const first = record.choices[0] as Record<string, unknown> | undefined;
    const message = first?.message as Record<string, unknown> | undefined;
    if (typeof message?.content === 'string' && message.content.trim().length > 0) {
      return message.content.trim();
    }
    if (typeof first?.text === 'string' && first.text.trim().length > 0) {
      return first.text.trim();
    }
  }

  if (typeof record.tier === 'string') {
    return record.tier.trim();
  }

  return '';
}

export function parseAdaptionTier(rawOutput: string): TriageTier | null {
  const trimmed = rawOutput.trim();
  if (!trimmed) return null;

  const direct = normalizeTierLabel(trimmed);
  if (direct) return direct;

  const unfenced = trimmed.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/i, '').trim();
  if (unfenced.startsWith('{')) {
    try {
      const parsed = JSON.parse(unfenced) as Record<string, unknown>;
      const fromJson =
        normalizeTierLabel(parsed.tier) ||
        normalizeTierLabel(parsed.label) ||
        normalizeTierLabel(parsed.classification);
      if (fromJson) return fromJson;
    } catch {
      // Fall through to regex extraction
    }
  }

  const match = trimmed.match(/\b(CRITICAL|HIGH|MEDIUM|LOW)\b/i);
  return match ? normalizeTierLabel(match[1]) : null;
}

let cachedAiClient: GoogleGenAI | null = null;
let cachedApiKey: string | undefined;

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  if (cachedAiClient && cachedApiKey === apiKey) {
    return cachedAiClient;
  }
  cachedApiKey = apiKey;
  cachedAiClient = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
  return cachedAiClient;
}

async function generateWithRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const status = (err as { status?: number })?.status;
      if (status && status >= 400 && status < 500 && status !== 429) {
        throw err;
      }
      if (attempt < maxAttempts) {
        await new Promise((resolve) => setTimeout(resolve, 400 * attempt));
      }
    }
  }
  throw lastError;
}

function resolveDistDir(): string {
  const envDist = process.env.VIGILE_DIST_DIR?.trim();
  if (envDist) return path.resolve(envDist);
  const directDist = path.resolve(__dirname, 'dist');
  if (fs.existsSync(directDist)) return directDist;
  return path.resolve(__dirname, '..', 'dist');
}

export interface VigileServerOptions {
  port?: number;
  host?: string;
  disableVite?: boolean;
}

export interface VigileServerInstance {
  app: express.Express;
  httpServer: http.Server;
  port: number;
  tunnelManager: TunnelManager;
  liveRelay: LiveRelay;
  cctvIngestor: CctvIngestor;
  close: () => Promise<void>;
}

export async function createVigileServer(
  options: VigileServerOptions = {}
): Promise<VigileServerInstance> {
  const requestedPort = options.port ?? DEFAULT_PORT;
  const host = options.host ?? '0.0.0.0';

  const app = express();
  const sseClients = new Set<Response>();

  const tunnelManager = new TunnelManager(requestedPort);

  function broadcastEdgeSignal(
    payload: EdgeSignalPayload,
    meta?: { bedId?: string; feedId?: string; sourceKind?: FeedSourceKind }
  ): void {
    const frame = `data: ${JSON.stringify({
      type: 'edge-signal',
      receivedAt: new Date().toISOString(),
      payload,
      ...(meta ?? {}),
    })}\n\n`;
    for (const client of sseClients) {
      try {
        client.write(frame);
      } catch {
        sseClients.delete(client);
      }
    }
  }

  const liveRelay = new LiveRelay({
    tunnelManager,
    onTelemetrySignal: (payload, meta) => {
      broadcastEdgeSignal(payload, meta);
    },
  });
  const cctvIngestor = new CctvIngestor(liveRelay);

  const corsMiddleware = cors({
    origin: true,
    methods: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
    allowedHeaders: ['Content-Type', 'Authorization', 'x-vigile-token'],
    maxAge: 86400,
  });

  app.use(corsMiddleware);
  app.options('*', corsMiddleware);
  app.use(express.json({ limit: '64kb' }));

  // Health / runtime capability check (never exposes secret values; validates token if provided)
  app.get('/api/health', (req, res) => {
    const auth = tunnelManager.checkAuth(req);
    if (auth.tokenProvided && !auth.authorized) {
      res.status(401).json({ error: auth.reason || 'Invalid pairing token.' });
      return;
    }

    res.json({
      status: 'ok',
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      elevenLabsConfigured: Boolean(process.env.ELEVENLABS_API_KEY?.trim()),
      adaptionConfigured: Boolean(
        process.env.ADAPTION_API_KEY?.trim() && process.env.ADAPTION_MODEL_ID?.trim()
      ),
      adaptionModelConfigured: Boolean(process.env.ADAPTION_MODEL_ID?.trim()),
      authRequired: !auth.isLocal,
      authorized: auth.authorized,
      tokenValid: auth.tokenProvided ? auth.authorized : undefined,
      activeFeeds: liveRelay.listFeeds().length,
    });
  });

  // Require pairing token for non-local /api/* requests (and reject invalid tokens everywhere)
  app.use('/api', (req, res, next) => {
    if (req.method === 'OPTIONS' || req.path === '/health') {
      next();
      return;
    }
    const auth = tunnelManager.checkAuth(req);
    if (!auth.authorized) {
      res.status(401).json({ error: auth.reason || 'Unauthorized request.' });
      return;
    }
    next();
  });

  // Pairing & Anywhere Connection endpoints
  app.get('/api/connect/info', async (req, res) => {
    try {
      const bedId = typeof req.query.bedId === 'string' ? req.query.bedId : 'BED-04';
      const info = await tunnelManager.getConnectInfo(bedId);
      res.json(info);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to generate pairing QR info.';
      res.status(500).json({ error: msg });
    }
  });

  app.post('/api/connect/rotate-token', async (req, res) => {
    try {
      tunnelManager.rotateToken();
      const bedId =
        typeof (req.body as { bedId?: unknown })?.bedId === 'string'
          ? ((req.body as { bedId: string }).bedId)
          : 'BED-04';
      const info = await tunnelManager.getConnectInfo(bedId);
      res.json(info);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to rotate pairing token.';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/tunnel/status', (_req, res) => {
    res.json(tunnelManager.getTunnelStatus());
  });

  app.post('/api/tunnel/start', async (_req, res) => {
    const result = await tunnelManager.startTunnel();
    if (!result.ok) {
      res.status(result.status.binaryAvailable ? 502 : 400).json({
        ok: false,
        error: result.status.error || 'Unable to start Cloudflare Quick Tunnel.',
        instructions: result.status.instructions,
        tunnel: result.status,
      });
      return;
    }
    res.json({ ok: true, tunnel: result.status });
  });

  app.post('/api/tunnel/stop', (_req, res) => {
    const status = tunnelManager.stopTunnel();
    res.json({ ok: true, tunnel: status });
  });

  app.post('/api/tunnel/public-url', (req, res) => {
    const publicUrl = (req.body as { publicUrl?: string | null })?.publicUrl;
    const result = tunnelManager.setManualPublicUrl(publicUrl);
    if (!result.ok) {
      res.status(400).json({ error: result.error, tunnel: result.status });
      return;
    }
    res.json({ ok: true, tunnel: result.status });
  });

  // Live Feeds & Universal CCTV Ingestion endpoints
  app.get('/api/feeds', (_req, res) => {
    res.json({ feeds: liveRelay.listFeeds() });
  });

  app.post('/api/feeds/cctv', (req, res) => {
    const body = (req.body || {}) as Partial<CctvFeedCreateInput>;
    const result = cctvIngestor.startFeed({
      bedId: typeof body.bedId === 'string' ? body.bedId : 'BED-04',
      name: typeof body.name === 'string' ? body.name : '',
      url: typeof body.url === 'string' ? body.url : '',
      transport: body.transport === 'udp' ? 'udp' : 'tcp',
      audioEnabled: body.audioEnabled !== false,
    });

    if (!result.ok || !result.feed) {
      res.status(400).json({ error: result.error || 'Failed to start CCTV stream.' });
      return;
    }

    res.status(201).json({ ok: true, feed: result.feed });
  });

  app.delete('/api/feeds/cctv/:id', (req, res) => {
    const id = req.params.id;
    const stopped = cctvIngestor.stopFeed(id);
    if (!stopped) {
      res.status(404).json({ error: `CCTV feed "${id}" not found.` });
      return;
    }
    res.json({ ok: true, id });
  });

  app.get('/api/feeds/snapshot/:id', (req, res) => {
    const feed = liveRelay.getFeed(req.params.id);
    if (!feed) {
      res.status(404).json({ error: `Feed "${req.params.id}" not found.` });
      return;
    }
    const jpegBuffer = liveRelay.getLatestFrameBuffer(req.params.id);
    if (!jpegBuffer) {
      res.status(404).json({ error: 'No video frame captured yet for this feed.' });
      return;
    }
    res.setHeader('Content-Type', 'image/jpeg');
    res.setHeader('Cache-Control', 'no-store');
    res.send(jpegBuffer);
  });

  app.get('/api/feeds/mjpeg/:id', (req, res) => {
    const unsubscribe = liveRelay.addMjpegSubscriber(req.params.id, res);
    if (!unsubscribe) {
      res.status(404).json({ error: `Feed "${req.params.id}" not found.` });
      return;
    }
    req.on('close', () => {
      unsubscribe();
    });
  });

  // SSE stream so local Python MediaPipe/audio scripts & mobile/CCTV feeds push live frames to the dashboard
  app.get('/api/edge/stream', (req, res) => {
    if (sseClients.size >= MAX_SSE_CLIENTS) {
      res.status(503).json({ error: 'Maximum live stream connections reached.' });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    res.write(
      `data: ${JSON.stringify({ type: 'connected', timestamp: new Date().toISOString() })}\n\n`
    );
    sseClients.add(res);

    const keepAlive = setInterval(() => {
      try {
        res.write(': keep-alive\n\n');
      } catch {
        clearInterval(keepAlive);
        sseClients.delete(res);
      }
    }, 25000);

    req.on('close', () => {
      clearInterval(keepAlive);
      sseClients.delete(res);
    });
  });

  // Edge ingestion endpoint accepting the locked JSON contract
  app.post('/api/edge/signal', (req, res) => {
    const validation = validateEdgePayload(req.body);
    if (!validation.valid || !validation.payload) {
      res.status(400).json({ error: validation.error || 'Invalid edge signal payload.' });
      return;
    }

    broadcastEdgeSignal(validation.payload);
    res.json({
      accepted: true,
      clientsNotified: sseClients.size,
      payload: validation.payload,
    });
  });

  // Server-side Gemini clinical triage endpoint for Tiers 2, 3, and 4
  app.post('/api/triage/gemini', async (req: Request, res: Response) => {
    const body = req.body as {
      signal?: unknown;
      tier?: unknown;
      triggeredSignals?: unknown;
      bedId?: unknown;
    };

    const validation = validateEdgePayload(body?.signal);
    if (!validation.valid || !validation.payload) {
      res.status(400).json({ error: validation.error || 'Invalid edge telemetry payload.' });
      return;
    }

    const tier = body.tier as TriageTier;
    if (tier !== 'MEDIUM' && tier !== 'HIGH' && tier !== 'CRITICAL') {
      res.status(400).json({ error: 'Tier must be MEDIUM, HIGH, or CRITICAL.' });
      return;
    }

    const bedId =
      typeof body.bedId === 'string' && body.bedId.trim().length > 0
        ? body.bedId.trim().slice(0, 60)
        : 'BED 04 · NON-VERBAL PATIENT';

    const triggeredSignals = Array.isArray(body.triggeredSignals)
      ? body.triggeredSignals
          .filter((item): item is string => typeof item === 'string')
          .map((item) => item.slice(0, 120))
          .slice(0, 8)
      : [];

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error:
          'GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets to enable Gemini clinical verification and PAINAD alerts.',
      });
      return;
    }

    const signal = validation.payload;
    const telemetryContext = [
      `Bed: ${bedId}`,
      `Tier: ${tier}`,
      `grimace_score: ${signal.grimace_score} (0.0-1.0 facial grimace scale)`,
      `movement_velocity: ${signal.movement_velocity} (0.0-1.0 agitation scale)`,
      `audio_pitch_hz: ${signal.audio_pitch_hz} Hz (normal ambient/baseline ~85-180 Hz; distress >= 300 Hz; acute >= 400 Hz)`,
      `duration_sec: ${signal.duration_sec} seconds sustained`,
      `Local trigger cues: ${triggeredSignals.length > 0 ? triggeredSignals.join('; ') : 'None'}`,
    ].join('\n');

    try {
      if (tier === 'MEDIUM') {
        const response = await generateWithRetry(() =>
          ai.models.generateContent({
            model: GEMINI_MODEL,
            contents: `Review this ambiguous non-verbal ICU patient telemetry and provide a concise non-diagnostic caregiver second opinion.\n\n${telemetryContext}`,
            config: {
              systemInstruction:
                'You are a clinical decision-support assistant for nurses monitoring non-verbal stroke, dementia, and ICU patients. Never diagnose medical conditions; provide calm, concise, observable non-diagnostic caregiver guidance only.',
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              responseMimeType: 'application/json',
              responseSchema: {
                type: Type.OBJECT,
                properties: {
                  verdict: {
                    type: Type.STRING,
                    enum: [
                      'MONITOR_CLOSELY',
                      'LIKELY_FALSE_POSITIVE',
                      'ESCALATE_TO_CAREGIVER',
                    ],
                  },
                  confidenceLabel: {
                    type: Type.STRING,
                    description: 'Short confidence label such as Moderate Confidence (74%).',
                  },
                  clinicalAssessment: {
                    type: Type.STRING,
                    description:
                      '1-2 concise sentences explaining whether these ambiguous face, movement, and sound cues suggest transient artifact or emerging discomfort.',
                  },
                  recommendedObservation: {
                    type: Type.STRING,
                    description:
                      '1 concise non-diagnostic bedside observation step for the nurse or caregiver.',
                  },
                },
                required: [
                  'verdict',
                  'confidenceLabel',
                  'clinicalAssessment',
                  'recommendedObservation',
                ],
              },
            },
          })
        );

        const parsed = JSON.parse((response.text ?? '{}').trim());
        res.json({ tier: 'MEDIUM', mediumOpinion: parsed });
        return;
      }

      if (tier === 'HIGH') {
        const response = await generateWithRetry(() =>
          ai.models.generateContent({
            model: GEMINI_MODEL,
            contents: `Generate a structured PAINAD-mapped clinical caregiver alert for this clear multi-signal discomfort event in a non-verbal patient.\n\n${telemetryContext}`,
            config: {
              systemInstruction:
                'You are a clinical caregiver alert generator using the PAINAD (Pain Assessment in Advanced Dementia) observational scale (0-10). Provide strictly non-diagnostic bedside check suggestions (repositioning, airway/IV line check, comfort check, alerting bedside nurse). Keep the voiceSummary to exactly 1 crisp spoken sentence under 25 words.',
              thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
              responseMimeType: 'application/json',
              responseSchema: {
                type: Type.OBJECT,
                properties: {
                  severityLabel: {
                    type: Type.STRING,
                    description: 'PAINAD severity description, e.g. Moderate-Severe Distress.',
                  },
                  painadScore: {
                    type: Type.INTEGER,
                    description: 'Estimated PAINAD score from 4 to 9 based on telemetry.',
                  },
                  triggerEvidence: {
                    type: Type.ARRAY,
                    items: { type: Type.STRING },
                    description:
                      '2-4 concise bullet phrases stating exact face, movement, sound, and duration cues that fired.',
                  },
                  suggestedFirstCheck: {
                    type: Type.STRING,
                    description:
                      'Clear, actionable, non-diagnostic first bedside check for the caregiver.',
                  },
                  voiceSummary: {
                    type: Type.STRING,
                    description:
                      'Exactly 1 clear spoken sentence announcing Bed ID, severity, PAINAD score, and immediate check.',
                  },
                  painadBreakdown: {
                    type: Type.OBJECT,
                    properties: {
                      breathing: { type: Type.INTEGER },
                      negativeVocalization: { type: Type.INTEGER },
                      facialExpression: { type: Type.INTEGER },
                      bodyLanguage: { type: Type.INTEGER },
                      consolability: { type: Type.INTEGER },
                    },
                    required: [
                      'breathing',
                      'negativeVocalization',
                      'facialExpression',
                      'bodyLanguage',
                      'consolability',
                    ],
                  },
                },
                required: [
                  'severityLabel',
                  'painadScore',
                  'triggerEvidence',
                  'suggestedFirstCheck',
                  'voiceSummary',
                  'painadBreakdown',
                ],
              },
            },
          })
        );

        const parsed = JSON.parse((response.text ?? '{}').trim());
        res.json({ tier: 'HIGH', highAlert: parsed });
        return;
      }

      // CRITICAL background event logging
      const response = await generateWithRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: `Log this CRITICAL zero-latency bypass emergency distress event in a non-verbal ICU patient for clinical handoff and chart documentation.\n\n${telemetryContext}`,
          config: {
            systemInstruction:
              'You are a clinical ICU incident logger. The local emergency alarm has already fired. Produce a concise, non-diagnostic PAINAD-mapped incident log entry and immediate caregiver stabilization checklist.',
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                severityLabel: {
                  type: Type.STRING,
                  description: 'e.g. Critical Acute Distress',
                },
                painadScore: {
                  type: Type.INTEGER,
                  description: 'PAINAD score 8 to 10.',
                },
                incidentSummary: {
                  type: Type.STRING,
                  description:
                    'Concise 1-2 sentence clinical handoff summary of the sustained distress cues.',
                },
                immediateCaregiverSteps: {
                  type: Type.STRING,
                  description: 'Immediate non-diagnostic bedside safety and comfort checks.',
                },
                voiceSummary: {
                  type: Type.STRING,
                  description: '1 urgent spoken sentence under 20 words for hands-free alert.',
                },
              },
              required: [
                'severityLabel',
                'painadScore',
                'incidentSummary',
                'immediateCaregiverSteps',
                'voiceSummary',
              ],
            },
          },
        })
      );

      const parsed = JSON.parse((response.text ?? '{}').trim());
      res.json({ tier: 'CRITICAL', criticalLog: parsed });
    } catch (err) {
      const errorObj = err as { status?: number; message?: string };
      const status = errorObj?.status;
      if (status === 401 || status === 403 || status === 400) {
        res.status(status).json({
          error:
            'Gemini API authentication or request error. Verify GEMINI_API_KEY in Settings > Secrets.',
        });
        return;
      }
      if (status === 429) {
        res.status(429).json({
          error: 'Gemini API rate limit reached. Retry shortly.',
        });
        return;
      }
      res.status(502).json({
        error: errorObj?.message || 'Unable to reach Gemini API for triage assessment.',
      });
    }
  });

  // Server-side ElevenLabs Voice Alert proxy with graceful Web Speech fallback signaling
  app.post('/api/voice/speak', async (req: Request, res: Response) => {
    const rawText = (req.body as { text?: unknown })?.text;
    if (typeof rawText !== 'string' || rawText.trim().length === 0) {
      res.status(400).json({ error: 'Text is required for voice alert.' });
      return;
    }

    const text = rawText.trim().slice(0, 400);
    const apiKey = process.env.ELEVENLABS_API_KEY?.trim();

    if (!apiKey) {
      res.status(200).json({
        mode: 'fallback',
        provider: 'web-speech',
        reason: 'ELEVENLABS_API_KEY not configured on server.',
      });
      return;
    }

    const configuredVoice = process.env.ELEVENLABS_VOICE_ID?.trim() || DEFAULT_ELEVENLABS_VOICE_ID;
    const voiceId = /^[A-Za-z0-9_-]{8,40}$/.test(configuredVoice)
      ? configuredVoice
      : DEFAULT_ELEVENLABS_VOICE_ID;

    try {
      const upstream = await fetch(
        `https://api.elevenlabs.io/v1/text-to-speech/${encodeURIComponent(voiceId)}`,
        {
          method: 'POST',
          headers: {
            'xi-api-key': apiKey,
            'Content-Type': 'application/json',
            Accept: 'audio/mpeg',
          },
          body: JSON.stringify({
            text,
            model_id: 'eleven_flash_v2_5',
            voice_settings: {
              stability: 0.65,
              similarity_boost: 0.75,
            },
          }),
        }
      );

      if (!upstream.ok) {
        res.status(200).json({
          mode: 'fallback',
          provider: 'web-speech',
          reason: `ElevenLabs returned HTTP ${upstream.status}; falling back to Web Speech API.`,
        });
        return;
      }

      const audioBuffer = Buffer.from(await upstream.arrayBuffer());
      res.setHeader('Content-Type', 'audio/mpeg');
      res.setHeader('Cache-Control', 'no-store');
      res.send(audioBuffer);
    } catch {
      res.status(200).json({
        mode: 'fallback',
        provider: 'web-speech',
        reason: 'ElevenLabs unreachable; falling back to Web Speech API.',
      });
    }
  });

  // Server-side Adaption Labs triage classification proxy with zero-error local fallback
  app.post('/api/adaption/classify', async (req: Request, res: Response) => {
    const validation = validateEdgePayload(req.body);
    if (!validation.valid || !validation.payload) {
      res.status(400).json({ error: validation.error || 'Invalid edge signal payload.' });
      return;
    }

    const apiKey = process.env.ADAPTION_API_KEY?.trim();
    const modelId = process.env.ADAPTION_MODEL_ID?.trim();
    if (!apiKey || !modelId) {
      res.status(200).json({
        fallback: true,
        reason: 'ADAPTION_MODEL_ID or ADAPTION_API_KEY not configured.',
      });
      return;
    }

    const endpointUrl =
      process.env.ADAPTION_RESPONSES_URL?.trim() || DEFAULT_ADAPTION_RESPONSES_URL;
    const signal = validation.payload;

    try {
      const upstream = await fetch(endpointUrl, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: modelId,
          instructions:
            'You are a PAINAD-aligned clinical telemetry classifier. Classify the telemetry strictly into one tier label: LOW, MEDIUM, HIGH, or CRITICAL.',
          input: [
            'Classify this non-verbal ICU patient telemetry into exactly one tier label (LOW, MEDIUM, HIGH, or CRITICAL).',
            'Reply strictly with JSON {"tier":"LOW|MEDIUM|HIGH|CRITICAL"} or the single label.',
            JSON.stringify(signal),
          ].join('\n'),
          temperature: 0,
          max_output_tokens: 32,
          store: false,
        }),
        signal: AbortSignal.timeout(3500),
      });

      if (!upstream.ok) {
        res.status(200).json({
          fallback: true,
          reason: `Adaption Responses API returned HTTP ${upstream.status}.`,
        });
        return;
      }

      const data = (await upstream.json().catch(() => null)) as unknown;
      const rawOutput = extractAdaptionOutputText(data);
      const tier = parseAdaptionTier(rawOutput);
      if (!tier) {
        res.status(200).json({
          fallback: true,
          reason: 'Adaption response did not contain a valid triage tier label.',
          rawOutput,
        });
        return;
      }

      res.status(200).json({
        fallback: false,
        tier,
        modelId,
        rawOutput,
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Adaption Responses API request failed.';
      res.status(200).json({
        fallback: true,
        reason: message,
      });
    }
  });

  // Unknown /api/* JSON 404 before static/SPA fallback
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  const httpServer = http.createServer(app);
  liveRelay.attach(httpServer);

  let viteServer: { close: () => Promise<void> } | null = null;
  const useViteDev = process.env.NODE_ENV !== 'production' && !options.disableVite;

  if (useViteDev) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    viteServer = vite;
    app.use(vite.middlewares);
  } else {
    const distDir = resolveDistDir();
    app.use(express.static(distDir));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/') || req.path.startsWith('/ws/')) {
        next();
        return;
      }
      const indexPath = path.join(distDir, 'index.html');
      if (fs.existsSync(indexPath)) {
        res.sendFile(indexPath);
      } else {
        res.status(404).send('Production frontend build (dist/index.html) not found.');
      }
    });
  }

  await new Promise<void>((resolve, reject) => {
    httpServer.once('error', reject);
    httpServer.listen(requestedPort, host, () => {
      httpServer.removeListener('error', reject);
      resolve();
    });
  });

  const address = httpServer.address();
  const actualPort = typeof address === 'object' && address ? address.port : requestedPort;
  tunnelManager.setPort(actualPort);

  let closed = false;
  const close = async () => {
    if (closed) return;
    closed = true;
    cctvIngestor.dispose();
    tunnelManager.dispose();
    liveRelay.dispose();
    for (const client of sseClients) {
      try {
        client.end();
      } catch {
        // Ignore
      }
    }
    sseClients.clear();
    if (viteServer) {
      await viteServer.close().catch(() => {});
      viteServer = null;
    }
    await new Promise<void>((resolve) => {
      httpServer.close(() => resolve());
    });
  };

  return {
    app,
    httpServer,
    port: actualPort,
    tunnelManager,
    liveRelay,
    cctvIngestor,
    close,
  };
}

function isRunningAsEntryPoint(): boolean {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return fs.realpathSync(path.resolve(entry)) === fs.realpathSync(path.resolve(__filename));
  } catch {
    return path.resolve(entry) === path.resolve(__filename);
  }
}

if (isRunningAsEntryPoint()) {
  void createVigileServer()
    .then((server) => {
      console.log(`NeuroPulse Care server listening on http://0.0.0.0:${server.port}`);

      const handleSignal = () => {
        void server.close().finally(() => {
          process.exit(0);
        });
      };

      process.once('SIGINT', handleSignal);
      process.once('SIGTERM', handleSignal);
      process.once('exit', () => {
        server.cctvIngestor.dispose();
        server.tunnelManager.dispose();
      });
    })
    .catch((err) => {
      console.error('Failed to start NeuroPulse Care server:', err);
      process.exit(1);
    });
}
