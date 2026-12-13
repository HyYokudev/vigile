import { spawn, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import type { IncomingMessage } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import QRCode from 'qrcode';
import type { RemoteConnectInfo, TunnelStatus } from '../src/types/telemetry';

const TOKEN_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const TOKEN_LENGTH = 8;
const TRYCLOUDFLARE_REGEX = /https:\/\/[a-zA-Z0-9-]+\.trycloudflare\.com/;

const CLOUDFLARED_INSTALL_INSTRUCTIONS =
  'Install Cloudflare Tunnel ("winget install Cloudflare.cloudflared" on Windows or "brew install cloudflared" on macOS) for one-click HTTPS Quick Tunnels, or paste your own HTTPS reverse-proxy/Tailscale/ngrok Public URL.';

function generatePairingToken(): string {
  const bytes = crypto.randomBytes(TOKEN_LENGTH);
  let out = '';
  for (let i = 0; i < TOKEN_LENGTH; i++) {
    out += TOKEN_ALPHABET[bytes[i] % TOKEN_ALPHABET.length];
  }
  return out;
}

function isLoopbackIp(addr: string | undefined): boolean {
  if (!addr) return false;
  return addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1';
}

function isPrivateLanIp(ip: string): boolean {
  if (ip.startsWith('192.168.') || ip.startsWith('10.')) return true;
  if (ip.startsWith('172.')) {
    const secondOctet = Number(ip.split('.')[1]);
    return secondOctet >= 16 && secondOctet <= 31;
  }
  return false;
}

function getHeaderSingle(
  headers: IncomingMessage['headers'],
  name: string
): string | null {
  const val = headers[name.toLowerCase()];
  if (typeof val === 'string') {
    const trimmed = val.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  if (Array.isArray(val) && val.length > 0) {
    const trimmed = String(val[0]).trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  return null;
}

function extractHostNameOnly(hostHeader: string): string {
  const trimmed = hostHeader.trim().toLowerCase();
  if (trimmed.startsWith('[')) {
    const endIdx = trimmed.indexOf(']');
    return endIdx !== -1 ? trimmed.slice(0, endIdx + 1) : trimmed;
  }
  const colonIdx = trimmed.indexOf(':');
  return colonIdx !== -1 ? trimmed.slice(0, colonIdx) : trimmed;
}

function killChildProcess(child: ChildProcess): void {
  if (!child.pid) return;
  try {
    child.kill('SIGTERM');
  } catch {
    // Ignore errors if already exited
  }
  if (process.platform === 'win32') {
    try {
      const killer = spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
      });
      killer.unref();
    } catch {
      // Ignore taskkill errors
    }
  }
}

export interface AuthCheckResult {
  authorized: boolean;
  isLocal: boolean;
  tokenProvided: boolean;
  reason?: string;
}

export class TunnelManager {
  private port: number;
  private readonly tokenFilePath: string;
  private activeToken: string;

  private tunnelProc: ChildProcess | null = null;
  private tunnelState: TunnelStatus['state'] = 'stopped';
  private cloudflaredPublicUrl: string | null = null;
  private manualPublicUrl: string | null = null;
  private tunnelError: string | null = null;
  private tunnelStartedAt: string | null = null;

  constructor(port: number) {
    this.port = port;
    const dataDir = process.env.VIGILE_DATA_DIR?.trim() || process.cwd();
    this.tokenFilePath = path.join(dataDir, '.vigile-token');
    this.activeToken = this.loadOrCreateToken();
  }

  private loadOrCreateToken(): string {
    const envToken = process.env.VIGILE_PAIR_TOKEN?.trim();
    if (envToken && envToken.length >= 4) {
      return envToken;
    }

    try {
      if (fs.existsSync(this.tokenFilePath)) {
        const stored = fs.readFileSync(this.tokenFilePath, 'utf8').trim();
        if (stored.length >= 4) {
          return stored;
        }
      }
    } catch {
      // Fall back to fresh token generation
    }

    const generated = generatePairingToken();
    this.persistToken(generated);
    return generated;
  }

  private persistToken(token: string): void {
    try {
      fs.mkdirSync(path.dirname(this.tokenFilePath), { recursive: true });
      fs.writeFileSync(this.tokenFilePath, `${token}\n`, 'utf8');
    } catch {
      // Non-fatal if working directory is read-only
    }
  }

  getToken(): string {
    return this.activeToken;
  }

  setPort(port: number): void {
    if (Number.isFinite(port) && port > 0) {
      this.port = port;
    }
  }

  rotateToken(): string {
    const nextToken = generatePairingToken();
    this.activeToken = nextToken;
    this.persistToken(nextToken);
    return nextToken;
  }

  verifyToken(candidate: string | null | undefined): boolean {
    if (!candidate) return false;
    const a = Buffer.from(candidate.trim(), 'utf8');
    const b = Buffer.from(this.activeToken, 'utf8');
    if (a.length === 0 || a.length !== b.length) return false;
    return crypto.timingSafeEqual(a, b);
  }

  extractToken(req: Pick<IncomingMessage, 'headers' | 'url'>): string | null {
    const headerToken = getHeaderSingle(req.headers, 'x-vigile-token');
    if (headerToken) return headerToken;

    const authHeader = getHeaderSingle(req.headers, 'authorization');
    if (authHeader && authHeader.toLowerCase().startsWith('bearer ')) {
      const bearer = authHeader.slice(7).trim();
      if (bearer.length > 0) return bearer;
    }

    if (req.url) {
      try {
        const parsed = new URL(req.url, 'http://127.0.0.1');
        const qToken = parsed.searchParams.get('token')?.trim();
        if (qToken) return qToken;
      } catch {
        // Ignore malformed URLs
      }
    }

    return null;
  }

  isLocalDirectRequest(req: Pick<IncomingMessage, 'headers' | 'socket'>): boolean {
    if (!isLoopbackIp(req.socket?.remoteAddress)) {
      return false;
    }

    // Reject requests arriving through cloudflared or reverse proxies from being treated as local
    const proxyHeaders = ['cf-connecting-ip', 'cf-ray', 'x-forwarded-host', 'x-real-ip', 'forwarded'];
    for (const h of proxyHeaders) {
      if (getHeaderSingle(req.headers, h)) {
        return false;
      }
    }

    const xff = getHeaderSingle(req.headers, 'x-forwarded-for');
    if (xff) {
      const firstIp = xff.split(',')[0]?.trim();
      if (!isLoopbackIp(firstIp)) {
        return false;
      }
    }

    const hostHeader = getHeaderSingle(req.headers, 'host');
    if (hostHeader) {
      const hostName = extractHostNameOnly(hostHeader);
      if (hostName !== 'localhost' && hostName !== '127.0.0.1' && hostName !== '[::1]') {
        return false;
      }
    }

    return true;
  }

  checkAuth(req: Pick<IncomingMessage, 'headers' | 'socket' | 'url'>): AuthCheckResult {
    const isLocal = this.isLocalDirectRequest(req);
    const provided = this.extractToken(req);

    if (provided !== null) {
      if (this.verifyToken(provided)) {
        return { authorized: true, isLocal, tokenProvided: true };
      }
      return {
        authorized: false,
        isLocal,
        tokenProvided: true,
        reason: 'Invalid pairing token.',
      };
    }

    if (isLocal) {
      return { authorized: true, isLocal: true, tokenProvided: false };
    }

    return {
      authorized: false,
      isLocal: false,
      tokenProvided: false,
      reason: 'Pairing token required for remote access (pass x-vigile-token header or ?token=).',
    };
  }

  getLocalUrls(): string[] {
    const interfaces = os.networkInterfaces();
    const privateLan: string[] = [];
    const otherIpv4: string[] = [];

    for (const entries of Object.values(interfaces)) {
      if (!entries) continue;
      for (const entry of entries) {
        if (entry.family !== 'IPv4' || entry.internal) continue;
        // Skip link-local 169.254.x.x addresses
        if (entry.address.startsWith('169.254.')) continue;
        const url = `http://${entry.address}:${this.port}`;
        if (isPrivateLanIp(entry.address)) {
          if (!privateLan.includes(url)) privateLan.push(url);
        } else if (!otherIpv4.includes(url)) {
          otherIpv4.push(url);
        }
      }
    }

    const combined = [...privateLan, ...otherIpv4];
    if (combined.length === 0) {
      combined.push(`http://localhost:${this.port}`);
    }
    return combined;
  }

  findCloudflaredBinary(): string | null {
    const envPath = process.env.CLOUDFLARED_PATH?.trim();
    if (envPath && fs.existsSync(envPath)) {
      return envPath;
    }

    const candidates = process.platform === 'win32' ? ['cloudflared.exe', 'cloudflared'] : ['cloudflared'];
    const pathEnv = process.env.PATH || '';
    for (const dir of pathEnv.split(path.delimiter)) {
      if (!dir) continue;
      for (const bin of candidates) {
        const full = path.join(dir, bin);
        if (fs.existsSync(full)) {
          return full;
        }
      }
    }

    if (process.platform === 'win32') {
      const commonPaths = [
        'C:\\Program Files\\cloudflared\\cloudflared.exe',
        'C:\\Program Files (x86)\\cloudflared\\cloudflared.exe',
      ];
      for (const full of commonPaths) {
        if (fs.existsSync(full)) {
          return full;
        }
      }
    }

    return null;
  }

  getTunnelStatus(): TunnelStatus {
    const binaryPath = this.findCloudflaredBinary();
    const publicUrl = this.cloudflaredPublicUrl || this.manualPublicUrl || null;
    const mode: TunnelStatus['mode'] = this.cloudflaredPublicUrl
      ? 'cloudflared'
      : this.manualPublicUrl
        ? 'manual'
        : 'none';

    return {
      state: this.tunnelState,
      publicUrl,
      mode,
      binaryAvailable: binaryPath !== null,
      binaryPath,
      error: this.tunnelError,
      instructions: binaryPath ? undefined : CLOUDFLARED_INSTALL_INSTRUCTIONS,
      startedAt: this.tunnelStartedAt,
    };
  }

  async startTunnel(): Promise<{ ok: boolean; status: TunnelStatus }> {
    if (this.tunnelProc && (this.tunnelState === 'running' || this.tunnelState === 'starting')) {
      return { ok: true, status: this.getTunnelStatus() };
    }

    const binaryPath = this.findCloudflaredBinary();
    if (!binaryPath) {
      this.tunnelState = this.manualPublicUrl ? 'running' : 'error';
      this.tunnelError = 'cloudflared binary not found on PATH or CLOUDFLARED_PATH.';
      return { ok: false, status: this.getTunnelStatus() };
    }

    this.tunnelError = null;
    this.cloudflaredPublicUrl = null;
    this.tunnelState = 'starting';
    this.tunnelStartedAt = new Date().toISOString();

    const child = spawn(
      binaryPath,
      ['tunnel', '--no-autoupdate', '--url', `http://127.0.0.1:${this.port}`],
      {
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: false,
        windowsHide: true,
      }
    );

    this.tunnelProc = child;

    return new Promise((resolve) => {
      let settled = false;
      const finish = (ok: boolean) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        resolve({ ok, status: this.getTunnelStatus() });
      };

      const handleOutput = (chunk: Buffer) => {
        const text = chunk.toString('utf8');
        const match = text.match(TRYCLOUDFLARE_REGEX);
        if (match) {
          this.cloudflaredPublicUrl = match[0];
          this.manualPublicUrl = null;
          this.tunnelState = 'running';
          this.tunnelError = null;
          finish(true);
        }
      };

      child.stdout?.on('data', handleOutput);
      child.stderr?.on('data', handleOutput);

      child.on('error', (err) => {
        this.tunnelProc = null;
        this.cloudflaredPublicUrl = null;
        this.tunnelState = this.manualPublicUrl ? 'running' : 'error';
        this.tunnelError = `Failed to launch cloudflared: ${err.message}`;
        finish(false);
      });

      child.on('exit', (code, signal) => {
        if (this.tunnelProc === child) {
          this.tunnelProc = null;
          this.cloudflaredPublicUrl = null;
          if (this.tunnelState === 'starting' || this.tunnelState === 'running') {
            this.tunnelState = this.manualPublicUrl ? 'running' : 'error';
            this.tunnelError = `cloudflared exited unexpectedly (${signal || `code ${code ?? 'unknown'}`}).`;
          }
        }
        finish(false);
      });

      const timeout = setTimeout(() => {
        // Still starting in background; surface current state without blocking forever
        finish(Boolean(this.cloudflaredPublicUrl));
      }, 12000);
    });
  }

  stopTunnel(): TunnelStatus {
    if (this.tunnelProc) {
      const child = this.tunnelProc;
      this.tunnelProc = null;
      this.tunnelState = 'stopped';
      killChildProcess(child);
    }
    this.cloudflaredPublicUrl = null;
    this.manualPublicUrl = null;
    this.tunnelError = null;
    this.tunnelStartedAt = null;
    this.tunnelState = 'stopped';
    return this.getTunnelStatus();
  }

  setManualPublicUrl(rawUrl: string | null | undefined): { ok: boolean; error?: string; status: TunnelStatus } {
    const trimmed = typeof rawUrl === 'string' ? rawUrl.trim() : '';
    if (!trimmed) {
      this.manualPublicUrl = null;
      if (!this.cloudflaredPublicUrl) {
        this.tunnelState = 'stopped';
        this.tunnelError = null;
      }
      return { ok: true, status: this.getTunnelStatus() };
    }

    let parsed: URL;
    try {
      parsed = new URL(trimmed);
    } catch {
      return {
        ok: false,
        error: 'Invalid publicUrl. Provide a valid https:// or http:// URL.',
        status: this.getTunnelStatus(),
      };
    }

    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
      return {
        ok: false,
        error: 'publicUrl must start with https:// or http://.',
        status: this.getTunnelStatus(),
      };
    }

    if (this.tunnelProc) {
      const child = this.tunnelProc;
      this.tunnelProc = null;
      killChildProcess(child);
    }
    this.cloudflaredPublicUrl = null;
    this.manualPublicUrl = `${parsed.origin}${parsed.pathname === '/' ? '' : parsed.pathname.replace(/\/+$/, '')}`;
    this.tunnelState = 'running';
    this.tunnelError = null;
    this.tunnelStartedAt = new Date().toISOString();

    return { ok: true, status: this.getTunnelStatus() };
  }

  async getConnectInfo(bedId = 'BED-04'): Promise<RemoteConnectInfo> {
    const cleanBedId = bedId.trim() || 'BED-04';
    const localUrls = this.getLocalUrls();
    const tunnel = this.getTunnelStatus();
    const publicUrl = tunnel.publicUrl;
    const preferredBaseUrl = publicUrl || localUrls[0] || `http://localhost:${this.port}`;
    const token = this.activeToken;

    const makeAppUrl = (mode: 'camera' | 'monitor') => {
      const url = new URL(preferredBaseUrl);
      url.searchParams.set('mode', mode);
      url.searchParams.set('server', preferredBaseUrl);
      url.searchParams.set('token', token);
      url.searchParams.set('bedId', cleanBedId);
      return url.toString();
    };

    const mobileCameraUrl = makeAppUrl('camera');
    const mobileMonitorUrl = makeAppUrl('monitor');

    const [mobileCameraQrDataUrl, mobileMonitorQrDataUrl] = await Promise.all([
      QRCode.toDataURL(mobileCameraUrl, { margin: 1, width: 240 }),
      QRCode.toDataURL(mobileMonitorUrl, { margin: 1, width: 240 }),
    ]);

    return {
      token,
      port: this.port,
      localUrls,
      publicUrl,
      preferredBaseUrl,
      tunnel,
      mobileCameraUrl,
      mobileMonitorUrl,
      mobileCameraQrDataUrl,
      mobileMonitorQrDataUrl,
    };
  }

  dispose(): void {
    if (this.tunnelProc) {
      const child = this.tunnelProc;
      this.tunnelProc = null;
      killChildProcess(child);
    }
  }
}
