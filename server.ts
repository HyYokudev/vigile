import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { validateEdgePayload } from './src/services/triageService';
import type { EdgeSignalPayload, TriageTier } from './src/types/telemetry';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const GEMINI_MODEL = 'gemini-4-hydrogen';
const DEFAULT_ELEVENLABS_VOICE_ID = '21m00Tcm4TlvDq8ikWAM'; // Rachel
const MAX_SSE_CLIENTS = 25;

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

const sseClients = new Set<Response>();

function broadcastEdgeSignal(payload: EdgeSignalPayload): void {
  const frame = `data: ${JSON.stringify({
    type: 'edge-signal',
    receivedAt: new Date().toISOString(),
    payload,
  })}\n\n`;
  for (const client of sseClients) {
    try {
      client.write(frame);
    } catch {
      sseClients.delete(client);
    }
  }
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

async function createApp() {
  const app = express();
  app.use(express.json({ limit: '16kb' }));

  // Health / runtime capability check (never exposes secret values)
  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      elevenLabsConfigured: Boolean(process.env.ELEVENLABS_API_KEY?.trim()),
    });
  });

  // SSE stream so local Python MediaPipe/audio scripts can push live frames to the dashboard
  app.get('/api/edge/stream', (req, res) => {
    if (sseClients.size >= MAX_SSE_CLIENTS) {
      res.status(503).json({ error: 'Maximum live stream connections reached.' });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    res.write(`data: ${JSON.stringify({ type: 'connected', timestamp: new Date().toISOString() })}\n\n`);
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
                    description: '2-4 concise bullet phrases stating exact face, movement, sound, and duration cues that fired.',
                  },
                  suggestedFirstCheck: {
                    type: Type.STRING,
                    description: 'Clear, actionable, non-diagnostic first bedside check for the caregiver.',
                  },
                  voiceSummary: {
                    type: Type.STRING,
                    description: 'Exactly 1 clear spoken sentence announcing Bed ID, severity, PAINAD score, and immediate check.',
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
                  description: 'Concise 1-2 sentence clinical handoff summary of the sustained distress cues.',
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

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NeuroPulse Care server listening on http://0.0.0.0:${PORT}`);
  });
}

void createApp();
