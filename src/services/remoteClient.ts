import type { ServerConfig } from '../types/telemetry';

export type AppMode = ServerConfig['appMode'];
export type RemoteConfig = ServerConfig;

export interface ServerHealthPayload {
  status: string;
  geminiConfigured?: boolean;
  elevenLabsConfigured?: boolean;
  [key: string]: unknown;
}

export interface ServerHealthCheckResult {
  ok: boolean;
  status: number;
  latencyMs: number;
  url: string;
  health?: ServerHealthPayload;
  error?: string;
}

const STORAGE_KEYS = {
  serverUrl: 'vigile_remote_server_url',
  pairToken: 'vigile_remote_pair_token',
  bedId: 'vigile_remote_bed_id',
  appMode: 'vigile_app_mode',
} as const;

const DEFAULT_BED_ID = 'BED-04';
const CONFIG_EVENT_NAME = 'vigile-remote-config-changed';

type ConfigListener = (config: RemoteConfig) => void;
const listeners = new Set<ConfigListener>();

let urlModeOverride: AppMode | null = null;
let initializedFromQuery = false;

export function isNativeMobileApp(): boolean {
  if (typeof window === 'undefined') return false;
  const win = window as unknown as {
    Capacitor?: { isNativePlatform?: () => boolean };
  };
  return Boolean(win.Capacitor?.isNativePlatform?.() || window.location.protocol === 'capacitor:');
}

export function normalizeServerUrl(raw: string | null | undefined): string {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return '';

  let withProtocol = trimmed;
  if (!/^https?:\/\//i.test(withProtocol)) {
    const isLocalHostOrLan =
      /^(localhost|127\.0\.0\.1|\[::1\]|\d{1,3}(?:\.\d{1,3}){3}|[a-zA-Z0-9-]+\.local)(:\d+)?(\/|$)/i.test(
        withProtocol
      );
    withProtocol = `${isLocalHostOrLan ? 'http' : 'https'}://${withProtocol}`;
  }

  try {
    const parsed = new URL(withProtocol);
    return `${parsed.origin}${parsed.pathname === '/' ? '' : parsed.pathname.replace(/\/+$/, '')}`;
  } catch {
    return withProtocol.replace(/\/+$/, '');
  }
}

function safeReadStorage(key: string): string {
  if (typeof window === 'undefined') return '';
  try {
    return window.localStorage.getItem(key) ?? '';
  } catch {
    return '';
  }
}

function safeWriteStorage(key: string, value: string): void {
  if (typeof window === 'undefined') return;
  try {
    if (value) {
      window.localStorage.setItem(key, value);
    } else {
      window.localStorage.removeItem(key);
    }
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

function initFromQueryParams(): void {
  if (initializedFromQuery || typeof window === 'undefined') return;
  initializedFromQuery = true;

  try {
    const params = new URLSearchParams(window.location.search);
    const qServer = params.get('server');
    const qToken = params.get('token');
    const qBedId = params.get('bedId') ?? params.get('bed');
    const qMode = params.get('mode');

    if (qServer !== null && qServer.trim().length > 0) {
      safeWriteStorage(STORAGE_KEYS.serverUrl, normalizeServerUrl(qServer));
    }
    if (qToken !== null && qToken.trim().length > 0) {
      safeWriteStorage(STORAGE_KEYS.pairToken, qToken.trim());
    }
    if (qBedId !== null && qBedId.trim().length > 0) {
      safeWriteStorage(STORAGE_KEYS.bedId, qBedId.trim().slice(0, 40));
    }
    if (qMode === 'camera' || qMode === 'monitor') {
      urlModeOverride = qMode;
    }
  } catch {
    // Ignore malformed query strings
  }
}

export function getRemoteConfig(): RemoteConfig {
  initFromQueryParams();
  const storedMode = safeReadStorage(STORAGE_KEYS.appMode);
  const resolvedMode: AppMode =
    urlModeOverride ?? (storedMode === 'camera' ? 'camera' : 'monitor');

  return {
    serverUrl: normalizeServerUrl(safeReadStorage(STORAGE_KEYS.serverUrl)),
    pairToken: safeReadStorage(STORAGE_KEYS.pairToken).trim(),
    bedId: safeReadStorage(STORAGE_KEYS.bedId).trim() || DEFAULT_BED_ID,
    appMode: resolvedMode,
  };
}

function emitConfigChange(config: RemoteConfig): void {
  for (const listener of listeners) {
    try {
      listener(config);
    } catch {
      // Ignore subscriber errors
    }
  }
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(CONFIG_EVENT_NAME, { detail: config }));
  }
}

export function updateRemoteConfig(
  patch: Partial<RemoteConfig>,
  options?: { persistMode?: boolean }
): RemoteConfig {
  initFromQueryParams();
  const current = getRemoteConfig();

  if (patch.serverUrl !== undefined) {
    safeWriteStorage(STORAGE_KEYS.serverUrl, normalizeServerUrl(patch.serverUrl));
  }
  if (patch.pairToken !== undefined) {
    safeWriteStorage(STORAGE_KEYS.pairToken, patch.pairToken.trim());
  }
  if (patch.bedId !== undefined) {
    const cleanBed = patch.bedId.trim().slice(0, 40) || DEFAULT_BED_ID;
    safeWriteStorage(STORAGE_KEYS.bedId, cleanBed);
  }
  if (patch.appMode !== undefined) {
    urlModeOverride = null;
    if (options?.persistMode !== false) {
      safeWriteStorage(STORAGE_KEYS.appMode, patch.appMode);
    }
    if (typeof window !== 'undefined') {
      try {
        const url = new URL(window.location.href);
        if (url.searchParams.has('mode')) {
          url.searchParams.delete('mode');
          window.history.replaceState({}, '', url.toString());
        }
      } catch {
        // Ignore history restrictions
      }
    }
  }

  const next = getRemoteConfig();
  if (
    next.serverUrl !== current.serverUrl ||
    next.pairToken !== current.pairToken ||
    next.bedId !== current.bedId ||
    next.appMode !== current.appMode
  ) {
    emitConfigChange(next);
  } else if (patch.appMode !== undefined) {
    emitConfigChange(next);
  }
  return next;
}

export function resetRemoteServerConfig(): RemoteConfig {
  return updateRemoteConfig({ serverUrl: '' });
}

export function subscribeRemoteConfig(listener: ConfigListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function resolveServerBaseUrl(overrideServerUrl?: string): string {
  if (overrideServerUrl !== undefined) {
    return normalizeServerUrl(overrideServerUrl);
  }
  return getRemoteConfig().serverUrl;
}

export function apiUrl(path: string, overrideServerUrl?: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const base = resolveServerBaseUrl(overrideServerUrl);
  return base ? `${base}${normalizedPath}` : normalizedPath;
}

export function authedApiUrl(
  path: string,
  overrideServerUrl?: string,
  overrideToken?: string
): string {
  const rawUrl = apiUrl(path, overrideServerUrl);
  const token = (overrideToken ?? getRemoteConfig().pairToken).trim();
  if (!token) return rawUrl;

  try {
    const originFallback =
      typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:3000';
    const parsed = new URL(rawUrl, originFallback);
    if (!parsed.searchParams.has('token')) {
      parsed.searchParams.set('token', token);
    }
    const base = resolveServerBaseUrl(overrideServerUrl);
    if (!base && rawUrl.startsWith('/')) {
      return `${parsed.pathname}${parsed.search}`;
    }
    return parsed.toString();
  } catch {
    const sep = rawUrl.includes('?') ? '&' : '?';
    return `${rawUrl}${sep}token=${encodeURIComponent(token)}`;
  }
}

export function wsUrl(
  path: string,
  overrideServerUrl?: string,
  overrideToken?: string
): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const base = resolveServerBaseUrl(overrideServerUrl);
  const originFallback =
    typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:3000';
  const httpBase = base || originFallback;
  const parsed = new URL(normalizedPath, httpBase);
  const token = (overrideToken ?? getRemoteConfig().pairToken).trim();
  if (token && !parsed.searchParams.has('token')) {
    parsed.searchParams.set('token', token);
  }
  parsed.protocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:';
  return parsed.toString();
}

export async function apiFetch(
  path: string,
  init: RequestInit & { timeoutMs?: number; serverUrlOverride?: string; tokenOverride?: string } = {}
): Promise<Response> {
  const { timeoutMs, serverUrlOverride, tokenOverride, headers: initHeaders, ...rest } = init;
  const config = getRemoteConfig();
  const token = (tokenOverride ?? config.pairToken).trim();
  const headers = new Headers(initHeaders);

  if (token && !headers.has('x-vigile-token')) {
    headers.set('x-vigile-token', token);
  }

  let controller: AbortController | undefined;
  let timer: number | undefined;
  if (timeoutMs && timeoutMs > 0 && !rest.signal) {
    controller = new AbortController();
    timer = window.setTimeout(() => controller?.abort(), timeoutMs);
  }

  try {
    return await fetch(apiUrl(path, serverUrlOverride), {
      ...rest,
      headers,
      signal: rest.signal ?? controller?.signal,
    });
  } finally {
    if (timer !== undefined) {
      window.clearTimeout(timer);
    }
  }
}

export async function testServerConnection(
  overrideUrl?: string,
  overrideToken?: string
): Promise<ServerHealthCheckResult> {
  const targetUrl = apiUrl('/api/health', overrideUrl);
  const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();

  try {
    const res = await apiFetch('/api/health', {
      method: 'GET',
      timeoutMs: 6000,
      serverUrlOverride: overrideUrl,
      tokenOverride: overrideToken,
    });
    const elapsed = Math.round(
      (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt
    );
    const data = (await res.json().catch(() => ({}))) as ServerHealthPayload & { error?: string };

    if (!res.ok) {
      return {
        ok: false,
        status: res.status,
        latencyMs: elapsed,
        url: targetUrl,
        error: data.error || `Server responded with HTTP ${res.status}`,
      };
    }

    return {
      ok: true,
      status: res.status,
      latencyMs: elapsed,
      url: targetUrl,
      health: data,
    };
  } catch (err) {
    const elapsed = Math.round(
      (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startedAt
    );
    const message =
      err instanceof Error
        ? err.name === 'AbortError'
          ? 'Connection timed out after 6 seconds.'
          : err.message
        : 'Unable to reach Vigile server.';
    return {
      ok: false,
      status: 0,
      latencyMs: elapsed,
      url: targetUrl,
      error: message,
    };
  }
}
