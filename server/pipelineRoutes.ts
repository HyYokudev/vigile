/**
 * Builds the pipeline (engine + /ws/telemetry hub + voice cache + local siren) and its
 * REST routes. server.ts creates it early (so every ingest path can feed it) and calls
 * registerRoutes() after the /api auth middleware, so these routes need the pairing
 * token from remote devices exactly like the rest of /api.
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { IncomingMessage } from 'node:http';
import type express from 'express';
import type { Request, Response } from 'express';
import type { EdgeSignalPayload } from '../src/types/telemetry';
import { buildLocalHandover, runGeminiTriage, runHandoverSummary } from './geminiTriage';
import { LocalSiren } from './localSiren';
import {
  PipelineEngine,
  standardPhrases,
  STIMULUS_LANGUAGES,
  type PipelineEvent,
  type StimulusLanguage,
} from './pipelineEngine';
import { TELEMETRY_PATH, TelemetryHub } from './telemetryHub';
import { VoiceCache, findVoiceBankDir } from './voiceCache';

export interface PipelineOptions {
  checkAuth: (request: IncomingMessage) => { authorized: boolean };
  /** Writes one message to every SSE client of /api/edge/stream. */
  broadcastSse: (message: unknown) => void;
  dataDir: string;
  localSiren: boolean;
  /** Use Gemini for MEDIUM/HIGH/CRITICAL decisions (default true). */
  gemini?: boolean;
  bedIds?: string[];
}

export interface Pipeline {
  engine: PipelineEngine;
  hub: TelemetryHub;
  voiceCache: VoiceCache;
  siren: LocalSiren;
  /** Every input path calls this. Also forwards the raw frame to /ws/telemetry viewers. */
  ingest: (payload: EdgeSignalPayload, meta?: { bedId?: string; source?: string }) => void;
  registerRoutes: (app: express.Express) => void;
  /** Extra listener so the spec URL ws://localhost:8000/ws/telemetry works. */
  listenTelemetryPort: (port: number, host: string) => Promise<number | null>;
  telemetryPort: () => number | null;
  close: () => Promise<void>;
}

function isLanguage(value: unknown): value is StimulusLanguage {
  return typeof value === 'string' && (STIMULUS_LANGUAGES as string[]).includes(value);
}

function bedIdFrom(value: unknown, fallback = 'BED-04'): string {
  return typeof value === 'string' && value.trim() ? value.trim().slice(0, 60) : fallback;
}

export function createPipeline(options: PipelineOptions): Pipeline {
  const voiceCache = new VoiceCache({
    dir: path.join(options.dataDir, 'voice-cache'),
    // Recorded ElevenLabs lines (public/voice): human voice with no API key or network.
    bankDir: findVoiceBankDir([process.cwd(), path.dirname(fileURLToPath(import.meta.url)), path.join(path.dirname(fileURLToPath(import.meta.url)), '..')]),
  });
  const siren = new LocalSiren({ dir: options.dataDir, enabled: options.localSiren });
  const bedIds = options.bedIds?.length ? options.bedIds : ['BED-04'];

  let hub: TelemetryHub;
  const emit = (event: PipelineEvent) => {
    options.broadcastSse(event);
    hub?.broadcast(event);
  };

  const engine = new PipelineEngine({
    emit,
    sendCommand: (bedId, command) => hub.sendCommand(bedId, command),
    onCritical: () => {
      siren.play();
    },
    gemini: options.gemini === false ? undefined : (input) => runGeminiTriage(input),
    clipUrlFor: (text) => {
      const name = voiceCache.cachedFileName(text);
      return name ? `/api/voice/clip/${name}` : null;
    },
  });

  hub = new TelemetryHub({
    checkAuth: options.checkAuth,
    onTelemetry: (payload, meta) => ingest(payload, meta),
    onCommand: ({ command, bedId, language }) => {
      if (command === 'START_STIMULUS_CHECK') engine.startStimulusCheck(bedId, 'manual', language);
      else engine.cancelStimulusCheck(bedId);
    },
  });

  function ingest(payload: EdgeSignalPayload, meta: { bedId?: string; source?: string } = {}): void {
    const bedId = payload.bed_id || meta.bedId || 'BED-04';
    hub.broadcast({
      type: 'telemetry',
      bedId,
      source: meta.source ?? 'edge',
      receivedAt: new Date().toISOString(),
      payload,
    });
    engine.ingest(payload, { bedId, source: meta.source });
  }

  let telemetryServer: http.Server | null = null;
  let telemetryPortBound: number | null = null;

  async function listenTelemetryPort(port: number, host: string): Promise<number | null> {
    const server = http.createServer((_req, res) => {
      res.writeHead(426, { 'Content-Type': 'text/plain' });
      res.end(`Vigile telemetry socket. Connect a WebSocket to ${TELEMETRY_PATH}\n`);
    });
    hub.attach(server);
    try {
      await new Promise<void>((resolve, reject) => {
        server.once('error', reject);
        server.listen(port, host, () => {
          server.removeListener('error', reject);
          resolve();
        });
      });
    } catch (err) {
      const code = (err as { code?: string })?.code;
      console.warn(
        `[pipeline] Could not open ws://localhost:${port}${TELEMETRY_PATH} (${code ?? 'error'}). ` +
          `The same socket is still available on the main server port.`
      );
      server.close();
      return null;
    }
    telemetryServer = server;
    const addr = server.address();
    telemetryPortBound = typeof addr === 'object' && addr ? addr.port : port;
    return telemetryPortBound;
  }

  function registerRoutes(app: express.Express): void {
    app.get('/api/pipeline/state', (_req, res) => {
      res.json({
        ...engine.getState(),
        sockets: { ...hub.counts(), path: TELEMETRY_PATH, extraPort: telemetryPortBound },
        siren: { enabled: siren.isEnabled() },
        languages: STIMULUS_LANGUAGES,
      });
    });

    app.post('/api/pipeline/bedtime', (req: Request, res: Response) => {
      const body = (req.body ?? {}) as Record<string, unknown>;
      try {
        const settings = engine.setBedtime({
          mode: body.mode as 'auto' | 'on' | 'off' | undefined,
          start: body.start as string | undefined,
          end: body.end as string | undefined,
        });
        res.json({ settings, active: engine.isBedtimeActive() });
      } catch (err) {
        res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid bedtime settings.' });
      }
    });

    app.post('/api/pipeline/stimulus-check', (req: Request, res: Response) => {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const bedId = bedIdFrom(body.bedId);
      if (body.action === 'cancel') {
        res.json({ cancelled: engine.cancelStimulusCheck(bedId) });
        return;
      }
      if (body.language !== undefined && !isLanguage(body.language)) {
        res.status(400).json({ error: `language must be one of ${STIMULUS_LANGUAGES.join(', ')}.` });
        return;
      }
      const check = engine.startStimulusCheck(bedId, 'manual', body.language as StimulusLanguage | undefined);
      res.json({ check });
    });

    app.post('/api/pipeline/language', (req: Request, res: Response) => {
      const body = (req.body ?? {}) as Record<string, unknown>;
      if (!isLanguage(body.language)) {
        res.status(400).json({ error: `language must be one of ${STIMULUS_LANGUAGES.join(', ')}.` });
        return;
      }
      engine.setLanguage(bedIdFrom(body.bedId), body.language);
      res.json({ bedId: bedIdFrom(body.bedId), language: body.language });
    });

    app.post('/api/pipeline/ack', (req: Request, res: Response) => {
      const id = (req.body as { decisionId?: unknown })?.decisionId;
      if (typeof id !== 'string') {
        res.status(400).json({ error: 'decisionId is required.' });
        return;
      }
      const result = engine.acknowledge(id);
      if (!result.ok) {
        res.status(404).json({ error: 'Decision not found.' });
        return;
      }
      res.json(result);
    });

    app.post('/api/pipeline/handover', async (req: Request, res: Response) => {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const bedId = bedIdFrom(body.bedId);
      const hours =
        typeof body.hours === 'number' && body.hours > 0 && body.hours <= 48 ? body.hours : 12;
      const log = engine.getLog(bedId, Date.now() - hours * 3600_000);
      res.json(
        options.gemini === false
          ? buildLocalHandover(bedId, log, hours)
          : await runHandoverSummary(bedId, log, hours)
      );
    });

    // ---- offline voice
    app.get('/api/voice/phrases', (_req, res) => {
      res.json({
        phrases: standardPhrases(bedIds).map((p) => {
          const name = voiceCache.cachedFileName(p.text);
          return { ...p, cached: Boolean(name), clipUrl: name ? `/api/voice/clip/${name}` : null };
        }),
      });
    });

    app.post('/api/voice/prewarm', async (req: Request, res: Response) => {
      const requested = (req.body as { bedIds?: unknown })?.bedIds;
      const beds = Array.isArray(requested)
        ? requested.filter((b): b is string => typeof b === 'string').slice(0, 12)
        : bedIds;
      const results = [];
      for (const phrase of standardPhrases(beds.length ? beds : bedIds)) {
        const clip = await voiceCache.getOrFetch(phrase.text);
        results.push({
          key: phrase.key,
          ok: clip.ok,
          cached: clip.ok ? clip.cached : false,
          reason: clip.ok ? undefined : clip.reason,
        });
      }
      res.json({
        total: results.length,
        ready: results.filter((r) => r.ok).length,
        results,
      });
    });

    app.get('/api/voice/clip/:name', (req: Request, res: Response) => {
      const file = voiceCache.resolveClip(String(req.params.name));
      if (!file) {
        res.status(404).json({ error: 'Clip not cached.' });
        return;
      }
      res.setHeader('Content-Type', 'audio/mpeg');
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.sendFile(file);
    });

    // ---- offline alarm
    app.get('/api/alarm/siren.wav', (_req, res) => {
      try {
        res.setHeader('Content-Type', 'audio/wav');
        res.setHeader('Cache-Control', 'public, max-age=86400');
        res.sendFile(siren.ensureFile());
      } catch {
        res.status(500).json({ error: 'Could not prepare the siren file.' });
      }
    });

    app.post('/api/alarm/test', (_req, res) => {
      res.json({ played: siren.play({ force: true }) });
    });

    app.post('/api/alarm/siren', (req: Request, res: Response) => {
      const enabled = (req.body as { enabled?: unknown })?.enabled;
      if (typeof enabled !== 'boolean') {
        res.status(400).json({ error: 'enabled must be true or false.' });
        return;
      }
      siren.setEnabled(enabled);
      res.json({ enabled: siren.isEnabled() });
    });
  }

  return {
    engine,
    hub,
    voiceCache,
    siren,
    ingest,
    registerRoutes,
    listenTelemetryPort,
    telemetryPort: () => telemetryPortBound,
    close: async () => {
      engine.dispose();
      hub.close();
      if (telemetryServer) {
        await new Promise<void>((resolve) => telemetryServer!.close(() => resolve()));
        telemetryServer = null;
      }
    },
  };
}

/** Default writable data dir: VIGILE_DATA_DIR (Electron) or ./.vigile-data next to the app. */
export function defaultDataDir(): string {
  const fromEnv = process.env.VIGILE_DATA_DIR?.trim();
  const dir = fromEnv ? path.join(fromEnv, 'pipeline') : path.resolve(process.cwd(), '.vigile-data');
  try {
    fs.mkdirSync(dir, { recursive: true });
  } catch {
    // created lazily by the cache/siren if this fails
  }
  return dir;
}
