/**
 * /ws/telemetry — the spec's local WebSocket (ws://localhost:8000/ws/telemetry).
 *
 * Roles (query string ?role=...):
 *   sensor  — sends telemetry payloads; receives only START_STIMULUS_CHECK commands
 *             for its own bed (?bedId=BED-04, or bed_id inside each payload).
 *   viewer  — receives every telemetry frame and pipeline event (decisions, stimulus
 *             checks, Gemini results, bedtime, funnel). May send commands.
 *   (none)  — both: can send payloads and receives everything. Easiest for scripts.
 *
 * Messages a client may send:
 *   { ...locked payload... }                              telemetry (bare JSON)
 *   { "type": "telemetry", "payload": {...}, "bedId": "BED-04" }
 *   { "command": "START_STIMULUS_CHECK", "bed_id": "BED-04", "language": "ta" }
 *   { "command": "CANCEL_STIMULUS_CHECK", "bed_id": "BED-04" }
 *   { "type": "ping" }
 */

import type { IncomingMessage, Server as HttpServer } from 'node:http';
import type { Duplex } from 'node:stream';
import { WebSocket, WebSocketServer, type RawData } from 'ws';
import { validateEdgePayload } from '../src/services/triageService';
import type { EdgeSignalPayload } from '../src/types/telemetry';
import type { StimulusCommand, StimulusLanguage } from './pipelineEngine';

export const TELEMETRY_PATH = '/ws/telemetry';

type Role = 'sensor' | 'viewer' | 'both';

interface Client {
  ws: WebSocket;
  role: Role;
  bedId: string | null;
  isAlive: boolean;
}

export interface TelemetryHubOptions {
  /** Same pairing-token check as /ws/feed: loopback is open, remote needs the token. */
  checkAuth: (request: IncomingMessage) => { authorized: boolean };
  onTelemetry: (payload: EdgeSignalPayload, meta: { bedId?: string; source: string }) => void;
  onCommand?: (command: {
    command: 'START_STIMULUS_CHECK' | 'CANCEL_STIMULUS_CHECK';
    bedId: string;
    language?: StimulusLanguage;
  }) => void;
}

export class TelemetryHub {
  private readonly wss = new WebSocketServer({ noServer: true, maxPayload: 256 * 1024 });
  private readonly clients = new Set<Client>();
  private readonly attached: { server: HttpServer; handler: (...args: any[]) => void }[] = [];
  private heartbeat: NodeJS.Timeout | null = null;

  constructor(private readonly options: TelemetryHubOptions) {
    this.wss.on('connection', (ws, request) => this.handleConnection(ws, request));
  }

  /** Attach to an HTTP server; only upgrades to /ws/telemetry are claimed. */
  attach(server: HttpServer): void {
    const handler = (request: IncomingMessage, socket: Duplex, head: Buffer) => {
      let pathname = '/';
      try {
        pathname = new URL(request.url || '/', 'http://127.0.0.1').pathname;
      } catch {
        return;
      }
      if (pathname !== TELEMETRY_PATH) return;
      if (!this.options.checkAuth(request).authorized) {
        socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\nUnauthorized\n');
        socket.destroy();
        return;
      }
      this.wss.handleUpgrade(request, socket, head, (ws) => this.wss.emit('connection', ws, request));
    };
    server.on('upgrade', handler);
    this.attached.push({ server, handler });

    if (!this.heartbeat) {
      this.heartbeat = setInterval(() => {
        for (const client of this.clients) {
          if (!client.isAlive) {
            client.ws.terminate();
            continue;
          }
          client.isAlive = false;
          try {
            client.ws.ping();
          } catch {
            client.ws.terminate();
          }
        }
      }, 25000);
      this.heartbeat.unref?.();
    }
  }

  private handleConnection(ws: WebSocket, request: IncomingMessage): void {
    const url = new URL(request.url || TELEMETRY_PATH, 'http://127.0.0.1');
    const roleParam = url.searchParams.get('role')?.trim().toLowerCase();
    const role: Role = roleParam === 'sensor' || roleParam === 'viewer' ? roleParam : 'both';
    const bedId = url.searchParams.get('bedId')?.trim().slice(0, 60) || null;
    const client: Client = { ws, role, bedId, isAlive: true };
    this.clients.add(client);

    ws.on('pong', () => {
      client.isAlive = true;
    });
    ws.on('message', (data) => this.handleMessage(client, data));
    ws.on('close', () => this.clients.delete(client));
    ws.on('error', () => this.clients.delete(client));

    this.safeSend(ws, { type: 'welcome', role, bedId, path: TELEMETRY_PATH });
  }

  private handleMessage(client: Client, data: RawData): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(data.toString()) as Record<string, unknown>;
    } catch {
      this.safeSend(client.ws, { type: 'error', error: 'Message must be JSON.' });
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    if (msg.type === 'ping') {
      this.safeSend(client.ws, { type: 'pong', ts: Date.now() });
      return;
    }

    if (msg.command === 'START_STIMULUS_CHECK' || msg.command === 'CANCEL_STIMULUS_CHECK') {
      const bedId =
        (typeof msg.bed_id === 'string' && msg.bed_id.trim()) || client.bedId || 'BED-04';
      const language =
        msg.language === 'en' || msg.language === 'ta' || msg.language === 'hi'
          ? (msg.language as StimulusLanguage)
          : undefined;
      this.options.onCommand?.({ command: msg.command, bedId: bedId.slice(0, 60), language });
      return;
    }

    if (client.role === 'viewer') return; // viewers don't publish telemetry

    const raw = msg.type === 'telemetry' && msg.payload ? msg.payload : msg;
    const validation = validateEdgePayload(raw);
    if (!validation.valid || !validation.payload) {
      this.safeSend(client.ws, { type: 'error', error: validation.error || 'Invalid payload.' });
      return;
    }
    const bedId =
      validation.payload.bed_id ||
      (typeof msg.bedId === 'string' ? msg.bedId.trim().slice(0, 60) : '') ||
      client.bedId ||
      undefined;
    if (bedId && !client.bedId) client.bedId = bedId;
    this.options.onTelemetry(validation.payload, { bedId, source: 'ws-telemetry' });
  }

  /** Telemetry frames and pipeline events go to viewers (and role-less clients). */
  broadcast(message: unknown): void {
    const text = JSON.stringify(message);
    for (const client of this.clients) {
      if (client.role === 'sensor') continue;
      if (client.ws.readyState === WebSocket.OPEN) {
        try {
          client.ws.send(text);
        } catch {
          // dropped client; cleaned up on close
        }
      }
    }
  }

  /** Sends a command to the sensing side of one bed. Returns how many clients got it. */
  sendCommand(bedId: string, command: StimulusCommand): number {
    const text = JSON.stringify(command);
    let sent = 0;
    for (const client of this.clients) {
      if (client.role === 'viewer') continue;
      if (client.bedId && client.bedId !== bedId) continue;
      if (client.ws.readyState !== WebSocket.OPEN) continue;
      try {
        client.ws.send(text);
        sent++;
      } catch {
        // ignore
      }
    }
    return sent;
  }

  counts(): { sensors: number; viewers: number; total: number } {
    let sensors = 0;
    let viewers = 0;
    for (const c of this.clients) {
      if (c.role !== 'viewer') sensors++;
      if (c.role !== 'sensor') viewers++;
    }
    return { sensors, viewers, total: this.clients.size };
  }

  close(): void {
    if (this.heartbeat) clearInterval(this.heartbeat);
    this.heartbeat = null;
    for (const { server, handler } of this.attached) server.off('upgrade', handler);
    this.attached.length = 0;
    for (const client of this.clients) client.ws.terminate();
    this.clients.clear();
    this.wss.close();
  }

  private safeSend(ws: WebSocket, message: unknown): void {
    if (ws.readyState !== WebSocket.OPEN) return;
    try {
      ws.send(JSON.stringify(message));
    } catch {
      // ignore
    }
  }
}
