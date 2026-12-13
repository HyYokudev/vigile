import crypto from 'node:crypto';
import type { IncomingMessage, Server as HttpServer } from 'node:http';
import type { Response } from 'express';
import { WebSocket, WebSocketServer, type RawData } from 'ws';
import { validateEdgePayload } from '../src/services/triageService';
import type {
  EdgeSignalPayload,
  FeedSourceInfo,
  FeedSourceKind,
} from '../src/types/telemetry';
import type { TunnelManager } from './tunnelManager';

const VALID_SOURCE_KINDS = new Set<FeedSourceKind>([
  'local-sensors',
  'remote-mobile',
  'cctv-rtsp',
  'cctv-http',
  'cctv-hls',
  'edge-stream',
]);

const MAX_FRAME_BYTES = 2 * 1024 * 1024;
const MAX_VIEWER_BUFFERED_BYTES = 1_500_000;
const MJPEG_BOUNDARY = 'vigileframe';

interface InternalFeedState {
  info: FeedSourceInfo;
  latestJpeg: Buffer | null;
  latestJpegBase64: string | null;
  senderSocket: WebSocket | null;
  mjpegClients: Set<Response>;
}

interface ViewerClient {
  ws: WebSocket;
  bedId: string;
  feedId: string | null;
  isAlive: boolean;
}

interface SenderClient {
  ws: WebSocket;
  feedId: string;
  isAlive: boolean;
}

export interface LiveRelayOptions {
  tunnelManager: TunnelManager;
  onTelemetrySignal?: (
    payload: EdgeSignalPayload,
    meta: { bedId: string; feedId: string; sourceKind: FeedSourceKind }
  ) => void;
}

function sanitizeIdPart(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'bed';
}

function normalizeNumberArray(value: unknown, maxLen: number): number[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const result: number[] = [];
  for (let i = 0; i < value.length && i < maxLen; i++) {
    const n = Number(value[i]);
    if (Number.isFinite(n)) {
      result.push(Number(n.toFixed(4)));
    }
  }
  return result.length > 0 ? result : undefined;
}

function normalizeBase64Jpeg(raw: string): Buffer | null {
  const trimmed = raw.trim();
  const commaIdx = trimmed.indexOf(',');
  const cleanB64 =
    trimmed.startsWith('data:') && commaIdx !== -1 ? trimmed.slice(commaIdx + 1) : trimmed;
  if (!cleanB64) return null;
  const buf = Buffer.from(cleanB64, 'base64');
  if (buf.length === 0 || buf.length > MAX_FRAME_BYTES) return null;
  return buf;
}

function viewerMatchesFeed(viewer: ViewerClient, feed: FeedSourceInfo): boolean {
  if (viewer.feedId) {
    return viewer.feedId === feed.id;
  }
  if (viewer.bedId === '*') {
    return true;
  }
  return viewer.bedId.toLowerCase() === feed.bedId.toLowerCase();
}

export class LiveRelay {
  private readonly tunnelManager: TunnelManager;
  private readonly onTelemetrySignal?: LiveRelayOptions['onTelemetrySignal'];
  private readonly feeds = new Map<string, InternalFeedState>();
  private readonly viewers = new Set<ViewerClient>();
  private readonly senders = new Set<SenderClient>();
  private wss: WebSocketServer | null = null;
  private heartbeatTimer: NodeJS.Timeout | null = null;
  private upgradeHandler:
    | ((request: IncomingMessage, socket: import('node:stream').Duplex, head: Buffer) => void)
    | null = null;
  private attachedServer: HttpServer | null = null;

  constructor(options: LiveRelayOptions) {
    this.tunnelManager = options.tunnelManager;
    this.onTelemetrySignal = options.onTelemetrySignal;
  }

  attach(httpServer: HttpServer): void {
    if (this.wss) return;

    this.wss = new WebSocketServer({
      noServer: true,
      maxPayload: 4 * 1024 * 1024,
    });

    this.wss.on('connection', (ws, request) => {
      this.handleConnection(ws, request);
    });

    this.upgradeHandler = (request, socket, head) => {
      let pathname = '/';
      try {
        pathname = new URL(request.url || '/', 'http://127.0.0.1').pathname;
      } catch {
        return;
      }

      // Leave Vite HMR and any non-/ws/feed WebSocket paths completely untouched
      if (pathname !== '/ws/feed') {
        return;
      }

      const auth = this.tunnelManager.checkAuth(request);
      if (!auth.authorized) {
        socket.write(
          'HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nUnauthorized\n'
        );
        socket.destroy();
        return;
      }

      this.wss?.handleUpgrade(request, socket, head, (ws) => {
        this.wss?.emit('connection', ws, request);
      });
    };

    this.attachedServer = httpServer;
    httpServer.on('upgrade', this.upgradeHandler);

    this.heartbeatTimer = setInterval(() => {
      for (const viewer of this.viewers) {
        if (!viewer.isAlive) {
          viewer.ws.terminate();
          continue;
        }
        viewer.isAlive = false;
        try {
          viewer.ws.ping();
        } catch {
          viewer.ws.terminate();
        }
      }
      for (const sender of this.senders) {
        if (!sender.isAlive) {
          sender.ws.terminate();
          continue;
        }
        sender.isAlive = false;
        try {
          sender.ws.ping();
        } catch {
          sender.ws.terminate();
        }
      }
    }, 25000);
    this.heartbeatTimer.unref?.();
  }

  private handleConnection(ws: WebSocket, request: IncomingMessage): void {
    const parsed = new URL(request.url || '/ws/feed', 'http://127.0.0.1');
    const roleParam = parsed.searchParams.get('role')?.trim().toLowerCase();
    const role: 'sender' | 'viewer' = roleParam === 'sender' ? 'sender' : 'viewer';

    if (role === 'sender') {
      this.handleSenderConnection(ws, parsed);
    } else {
      this.handleViewerConnection(ws, parsed);
    }
  }

  private handleSenderConnection(ws: WebSocket, parsed: URL): void {
    const bedId = parsed.searchParams.get('bedId')?.trim().slice(0, 60) || 'BED-04';
    const rawKind = parsed.searchParams.get('sourceKind')?.trim() as FeedSourceKind | undefined;
    const kind: FeedSourceKind =
      rawKind && VALID_SOURCE_KINDS.has(rawKind) ? rawKind : 'remote-mobile';
    const label = parsed.searchParams.get('label')?.trim().slice(0, 80) || `Mobile Cam (${bedId})`;
    const customFeedId = parsed.searchParams.get('feedId')?.trim().slice(0, 64);
    const feedId =
      customFeedId ||
      `mobile-${sanitizeIdPart(bedId)}-${crypto.randomBytes(3).toString('hex')}`;

    const feedInfo: FeedSourceInfo = {
      id: feedId,
      bedId,
      name: label,
      kind,
      status: 'live',
      hasVideo: false,
      hasAudio: true,
      createdAt: new Date().toISOString(),
      snapshotUrl: `/api/feeds/snapshot/${encodeURIComponent(feedId)}`,
      mjpegUrl: `/api/feeds/mjpeg/${encodeURIComponent(feedId)}`,
    };

    const existing = this.feeds.get(feedId);
    if (existing?.senderSocket && existing.senderSocket !== ws) {
      try {
        existing.senderSocket.close(1000, 'Replaced by newer sender connection');
      } catch {
        // Ignore close errors
      }
    }

    const state: InternalFeedState = {
      info: feedInfo,
      latestJpeg: existing?.latestJpeg ?? null,
      latestJpegBase64: existing?.latestJpegBase64 ?? null,
      senderSocket: ws,
      mjpegClients: existing?.mjpegClients ?? new Set(),
    };
    this.feeds.set(feedId, state);

    const senderRecord: SenderClient = { ws, feedId, isAlive: true };
    this.senders.add(senderRecord);

    this.safeSend(ws, {
      type: 'welcome',
      role: 'sender',
      feedId,
      bedId,
      serverTime: new Date().toISOString(),
    });

    this.broadcastFeedsSnapshot();

    ws.on('pong', () => {
      senderRecord.isAlive = true;
    });

    ws.on('message', (data: RawData, isBinary: boolean) => {
      senderRecord.isAlive = true;
      if (isBinary) {
        const buf = Array.isArray(data)
          ? Buffer.concat(data)
          : Buffer.isBuffer(data)
            ? data
            : Buffer.from(data as ArrayBuffer);
        if (buf.length > 0 && buf.length <= MAX_FRAME_BYTES) {
          this.publishFrame(feedId, buf);
        }
        return;
      }

      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(data.toString('utf8')) as Record<string, unknown>;
      } catch {
        this.safeSend(ws, { type: 'error', error: 'Invalid JSON WebSocket message.' });
        return;
      }

      if (msg.type === 'ping') {
        this.safeSend(ws, { type: 'pong', ts: Date.now() });
        return;
      }

      if (msg.type === 'frame') {
        if (typeof msg.jpegBase64 !== 'string') {
          this.safeSend(ws, { type: 'error', error: 'Frame message requires jpegBase64 string.' });
          return;
        }
        const buf = normalizeBase64Jpeg(msg.jpegBase64);
        if (!buf) {
          this.safeSend(ws, { type: 'error', error: 'Empty or oversized JPEG frame.' });
          return;
        }
        const width = typeof msg.width === 'number' && Number.isFinite(msg.width) ? msg.width : undefined;
        const height =
          typeof msg.height === 'number' && Number.isFinite(msg.height) ? msg.height : undefined;
        const ts = typeof msg.ts === 'number' && Number.isFinite(msg.ts) ? msg.ts : Date.now();
        this.publishFrame(feedId, buf, width, height, ts);
        return;
      }

      if (msg.type === 'telemetry') {
        const validation = validateEdgePayload(msg.payload);
        if (!validation.valid || !validation.payload) {
          this.safeSend(ws, {
            type: 'error',
            error: validation.error || 'Invalid EdgeSignalPayload.',
          });
          return;
        }

        const motionBands = normalizeNumberArray(msg.motionBands, 24);
        const waveform = normalizeNumberArray(msg.waveform, 128);
        const micRms =
          typeof msg.micRms === 'number' && Number.isFinite(msg.micRms)
            ? Number(msg.micRms.toFixed(4))
            : undefined;
        const ts = typeof msg.ts === 'number' && Number.isFinite(msg.ts) ? msg.ts : Date.now();

        this.publishTelemetry(feedId, validation.payload, {
          motionBands,
          waveform,
          micRms,
          ts,
        });
      }
    });

    ws.on('close', () => {
      this.senders.delete(senderRecord);
      const current = this.feeds.get(feedId);
      if (current && current.senderSocket === ws) {
        this.removeFeed(feedId);
      }
    });

    ws.on('error', () => {
      this.senders.delete(senderRecord);
    });
  }

  private handleViewerConnection(ws: WebSocket, parsed: URL): void {
    const bedId = parsed.searchParams.get('bedId')?.trim().slice(0, 60) || '*';
    const feedId = parsed.searchParams.get('feedId')?.trim().slice(0, 64) || null;
    const viewer: ViewerClient = { ws, bedId, feedId, isAlive: true };
    this.viewers.add(viewer);

    this.safeSend(ws, {
      type: 'welcome',
      role: 'viewer',
      bedId,
      feedId,
      feeds: this.listFeeds(),
      serverTime: new Date().toISOString(),
    });

    this.replayLatestToViewer(viewer);

    ws.on('pong', () => {
      viewer.isAlive = true;
    });

    ws.on('message', (data: RawData, isBinary: boolean) => {
      viewer.isAlive = true;
      if (isBinary) return;

      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(data.toString('utf8')) as Record<string, unknown>;
      } catch {
        return;
      }

      if (msg.type === 'ping') {
        this.safeSend(ws, { type: 'pong', ts: Date.now() });
        return;
      }

      if (msg.type === 'subscribe') {
        viewer.bedId =
          typeof msg.bedId === 'string' && msg.bedId.trim().length > 0
            ? msg.bedId.trim().slice(0, 60)
            : '*';
        viewer.feedId =
          typeof msg.feedId === 'string' && msg.feedId.trim().length > 0
            ? msg.feedId.trim().slice(0, 64)
            : null;
        this.safeSend(ws, {
          type: 'subscribed',
          bedId: viewer.bedId,
          feedId: viewer.feedId,
          feeds: this.listFeeds(),
        });
        this.replayLatestToViewer(viewer);
      }
    });

    ws.on('close', () => {
      this.viewers.delete(viewer);
    });

    ws.on('error', () => {
      this.viewers.delete(viewer);
    });
  }

  private replayLatestToViewer(viewer: ViewerClient): void {
    for (const entry of this.feeds.values()) {
      if (!viewerMatchesFeed(viewer, entry.info)) continue;
      if (entry.latestJpegBase64) {
        this.safeSend(viewer.ws, {
          type: 'frame',
          feedId: entry.info.id,
          bedId: entry.info.bedId,
          sourceKind: entry.info.kind,
          label: entry.info.name,
          jpegBase64: entry.latestJpegBase64,
          width: entry.info.width,
          height: entry.info.height,
          ts: entry.info.lastFrameAt ? Date.parse(entry.info.lastFrameAt) : Date.now(),
        });
      }
      if (entry.info.lastSignal) {
        this.safeSend(viewer.ws, {
          type: 'telemetry',
          feedId: entry.info.id,
          bedId: entry.info.bedId,
          sourceKind: entry.info.kind,
          label: entry.info.name,
          payload: entry.info.lastSignal,
          motionBands: entry.info.motionBands,
          waveform: entry.info.waveform,
          micRms: entry.info.micRms,
          ts: entry.info.lastTelemetryAt ? Date.parse(entry.info.lastTelemetryAt) : Date.now(),
        });
      }
    }
  }

  upsertFeed(info: FeedSourceInfo): void {
    const existing = this.feeds.get(info.id);
    if (existing) {
      existing.info = {
        ...existing.info,
        ...info,
        snapshotUrl: info.snapshotUrl ?? `/api/feeds/snapshot/${encodeURIComponent(info.id)}`,
        mjpegUrl: info.mjpegUrl ?? `/api/feeds/mjpeg/${encodeURIComponent(info.id)}`,
      };
    } else {
      this.feeds.set(info.id, {
        info: {
          ...info,
          snapshotUrl: info.snapshotUrl ?? `/api/feeds/snapshot/${encodeURIComponent(info.id)}`,
          mjpegUrl: info.mjpegUrl ?? `/api/feeds/mjpeg/${encodeURIComponent(info.id)}`,
        },
        latestJpeg: null,
        latestJpegBase64: null,
        senderSocket: null,
        mjpegClients: new Set(),
      });
    }
    this.broadcastFeedsSnapshot();
  }

  updateFeedStatus(feedId: string, patch: Partial<FeedSourceInfo>): void {
    const entry = this.feeds.get(feedId);
    if (!entry) return;
    entry.info = { ...entry.info, ...patch };
    this.broadcastFeedsSnapshot();
  }

  removeFeed(feedId: string): void {
    const entry = this.feeds.get(feedId);
    if (!entry) return;
    for (const res of entry.mjpegClients) {
      try {
        res.end();
      } catch {
        // Ignore stream close errors
      }
    }
    entry.mjpegClients.clear();
    this.feeds.delete(feedId);

    for (const viewer of this.viewers) {
      this.safeSend(viewer.ws, { type: 'feed-removed', feedId });
    }
    this.broadcastFeedsSnapshot();
  }

  listFeeds(): FeedSourceInfo[] {
    return Array.from(this.feeds.values())
      .map((entry) => ({ ...entry.info }))
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  }

  getFeed(feedId: string): FeedSourceInfo | undefined {
    const entry = this.feeds.get(feedId);
    return entry ? { ...entry.info } : undefined;
  }

  getLatestFrameBuffer(feedId: string): Buffer | null {
    return this.feeds.get(feedId)?.latestJpeg ?? null;
  }

  addMjpegSubscriber(feedId: string, res: Response): (() => void) | null {
    const entry = this.feeds.get(feedId);
    if (!entry) return null;

    res.setHeader('Content-Type', `multipart/x-mixed-replace; boundary=${MJPEG_BOUNDARY}`);
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    entry.mjpegClients.add(res);
    if (entry.latestJpeg) {
      this.writeMjpegFrame(res, entry.latestJpeg);
    }

    return () => {
      entry.mjpegClients.delete(res);
    };
  }

  publishFrame(
    feedId: string,
    jpegBuffer: Buffer,
    width?: number,
    height?: number,
    ts = Date.now()
  ): void {
    const entry = this.feeds.get(feedId);
    if (!entry) return;

    const jpegBase64 = jpegBuffer.toString('base64');
    entry.latestJpeg = jpegBuffer;
    entry.latestJpegBase64 = jpegBase64;
    entry.info.hasVideo = true;
    entry.info.status = 'live';
    entry.info.error = undefined;
    entry.info.lastFrameAt = new Date(ts).toISOString();
    if (width) entry.info.width = width;
    if (height) entry.info.height = height;

    const payload = JSON.stringify({
      type: 'frame',
      feedId,
      bedId: entry.info.bedId,
      sourceKind: entry.info.kind,
      label: entry.info.name,
      jpegBase64,
      width: entry.info.width,
      height: entry.info.height,
      ts,
    });

    for (const viewer of this.viewers) {
      if (viewer.ws.readyState !== WebSocket.OPEN) continue;
      if (!viewerMatchesFeed(viewer, entry.info)) continue;
      if (viewer.ws.bufferedAmount > MAX_VIEWER_BUFFERED_BYTES) continue;
      viewer.ws.send(payload);
    }

    for (const res of entry.mjpegClients) {
      if (res.writableEnded || res.destroyed) {
        entry.mjpegClients.delete(res);
        continue;
      }
      this.writeMjpegFrame(res, jpegBuffer);
    }
  }

  publishTelemetry(
    feedId: string,
    payload: EdgeSignalPayload,
    extra: {
      motionBands?: number[];
      waveform?: number[];
      micRms?: number;
      ts?: number;
    } = {}
  ): void {
    const entry = this.feeds.get(feedId);
    if (!entry) return;

    const ts = extra.ts ?? Date.now();
    entry.info.lastSignal = payload;
    entry.info.lastTelemetryAt = new Date(ts).toISOString();
    entry.info.status = 'live';
    entry.info.error = undefined;
    if (extra.motionBands) entry.info.motionBands = extra.motionBands;
    if (extra.waveform) entry.info.waveform = extra.waveform;
    if (extra.micRms !== undefined) entry.info.micRms = extra.micRms;

    const frame = JSON.stringify({
      type: 'telemetry',
      feedId,
      bedId: entry.info.bedId,
      sourceKind: entry.info.kind,
      label: entry.info.name,
      payload,
      motionBands: entry.info.motionBands,
      waveform: entry.info.waveform,
      micRms: entry.info.micRms,
      ts,
    });

    for (const viewer of this.viewers) {
      if (viewer.ws.readyState !== WebSocket.OPEN) continue;
      if (!viewerMatchesFeed(viewer, entry.info)) continue;
      if (viewer.ws.bufferedAmount > MAX_VIEWER_BUFFERED_BYTES) continue;
      viewer.ws.send(frame);
    }

    this.onTelemetrySignal?.(payload, {
      bedId: entry.info.bedId,
      feedId,
      sourceKind: entry.info.kind,
    });
  }

  private writeMjpegFrame(res: Response, jpegBuffer: Buffer): void {
    try {
      res.write(
        `--${MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpegBuffer.length}\r\n\r\n`
      );
      res.write(jpegBuffer);
      res.write('\r\n');
    } catch {
      // Ignore closed stream writes
    }
  }

  private broadcastFeedsSnapshot(): void {
    const feeds = this.listFeeds();
    const message = JSON.stringify({ type: 'feeds', feeds });
    for (const viewer of this.viewers) {
      if (viewer.ws.readyState === WebSocket.OPEN) {
        viewer.ws.send(message);
      }
    }
  }

  private safeSend(ws: WebSocket, msg: unknown): void {
    if (ws.readyState !== WebSocket.OPEN) return;
    try {
      ws.send(JSON.stringify(msg));
    } catch {
      // Ignore send failures
    }
  }

  dispose(): void {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.attachedServer && this.upgradeHandler) {
      this.attachedServer.off('upgrade', this.upgradeHandler);
      this.attachedServer = null;
      this.upgradeHandler = null;
    }
    for (const viewer of this.viewers) {
      try {
        viewer.ws.close(1001, 'Server shutting down');
      } catch {
        // Ignore
      }
    }
    for (const sender of this.senders) {
      try {
        sender.ws.close(1001, 'Server shutting down');
      } catch {
        // Ignore
      }
    }
    this.viewers.clear();
    this.senders.clear();
    for (const entry of this.feeds.values()) {
      for (const res of entry.mjpegClients) {
        try {
          res.end();
        } catch {
          // Ignore
        }
      }
      entry.mjpegClients.clear();
    }
    this.feeds.clear();
    if (this.wss) {
      this.wss.close();
      this.wss = null;
    }
  }
}
