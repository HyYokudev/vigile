import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  Camera,
  Check,
  Cloud,
  Copy,
  Globe,
  Link2,
  Loader2,
  Monitor,
  Plus,
  QrCode,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldCheck,
  Smartphone,
  Trash2,
  Video,
  Wifi,
  X,
  AlertCircle,
} from 'lucide-react';
import {
  apiFetch,
  testServerConnection,
  type ServerHealthCheckResult,
} from '../services/remoteClient';
import type {
  CctvFeedCreateInput,
  FeedSourceInfo,
  FeedSourceKind,
  RemoteConnectInfo,
  ServerConfig,
} from '../types/telemetry';

export type FeedModalTab = 'cctv' | 'connect' | 'server';

interface FeedSourceModalProps {
  isOpen: boolean;
  initialTab?: FeedModalTab;
  onClose: () => void;
  feeds: FeedSourceInfo[];
  feedsLoading: boolean;
  feedsError: string | null;
  activeSourceMode: 'local' | 'remote';
  activeFeedId: string | null;
  config: ServerConfig;
  onSelectLocal: () => void;
  onSelectRemoteFeed: (feedId: string) => void;
  onRefreshFeeds: () => Promise<void>;
  onAddCctvFeed: (input: CctvFeedCreateInput) => Promise<FeedSourceInfo>;
  onDeleteCctvFeed: (feedId: string) => Promise<void>;
  onSaveConfig: (patch: Partial<ServerConfig>) => void;
  onResetLocalServer: () => void;
  onSwitchToCameraMode: () => void;
}

const KIND_LABELS: Record<FeedSourceKind, string> = {
  'local-sensors': 'LOCAL CAM',
  'remote-mobile': 'MOBILE CAM',
  'cctv-rtsp': 'CCTV RTSP',
  'cctv-http': 'CCTV HTTP',
  'cctv-hls': 'CCTV HLS',
  'edge-stream': 'EDGE STREAM',
};

function getStatusPillStyle(status: FeedSourceInfo['status']): string {
  switch (status) {
    case 'live':
      return 'border-emerald-200 bg-emerald-50 text-emerald-700';
    case 'connecting':
    case 'reconnecting':
      return 'border-amber-200 bg-amber-50 text-amber-700';
    case 'error':
      return 'border-red-200 bg-red-50 text-red-700';
    default:
      return 'border-slate-200 bg-slate-100 text-slate-600';
  }
}

export function FeedSourceModal({
  isOpen,
  initialTab = 'cctv',
  onClose,
  feeds,
  feedsLoading,
  feedsError,
  activeSourceMode,
  activeFeedId,
  config,
  onSelectLocal,
  onSelectRemoteFeed,
  onRefreshFeeds,
  onAddCctvFeed,
  onDeleteCctvFeed,
  onSaveConfig,
  onResetLocalServer,
  onSwitchToCameraMode,
}: FeedSourceModalProps) {
  const [activeTab, setActiveTab] = useState<FeedModalTab>(initialTab);

  // Tab 1: CCTV Add Form
  const [cctvName, setCctvName] = useState('Room 04 Ceiling Camera');
  const [cctvBedId, setCctvBedId] = useState(config.bedId);
  const [cctvUrl, setCctvUrl] = useState('');
  const [cctvTransport, setCctvTransport] = useState<'tcp' | 'udp'>('tcp');
  const [cctvAudio, setCctvAudio] = useState(true);
  const [cctvSubmitting, setCctvSubmitting] = useState(false);
  const [cctvFormError, setCctvFormError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Tab 2: Connect & Tunnel
  const [connectInfo, setConnectInfo] = useState<RemoteConnectInfo | null>(null);
  const [connectLoading, setConnectLoading] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [tunnelBusy, setTunnelBusy] = useState(false);
  const [rotatingToken, setRotatingToken] = useState(false);
  const [manualPublicUrl, setManualPublicUrl] = useState('');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Tab 3: Remote Server Target
  const [draftServerUrl, setDraftServerUrl] = useState(config.serverUrl);
  const [draftToken, setDraftToken] = useState(config.pairToken);
  const [draftBedId, setDraftBedId] = useState(config.bedId);
  const [pairingLinkInput, setPairingLinkInput] = useState('');
  const [pairingParseMsg, setPairingParseMsg] = useState<string | null>(null);
  const [testingConn, setTestingConn] = useState(false);
  const [connTestResult, setConnTestResult] = useState<ServerHealthCheckResult | null>(null);

  useEffect(() => {
    if (isOpen) {
      setActiveTab(initialTab);
      setCctvBedId(config.bedId);
      setDraftServerUrl(config.serverUrl);
      setDraftToken(config.pairToken);
      setDraftBedId(config.bedId);
      setConnTestResult(null);
      setPairingParseMsg(null);
    }
  }, [isOpen, initialTab, config.bedId, config.serverUrl, config.pairToken]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  const loadConnectInfo = useCallback(async () => {
    setConnectLoading(true);
    setConnectError(null);
    try {
      const res = await apiFetch(
        `/api/connect/info?bedId=${encodeURIComponent(config.bedId || 'BED-04')}`,
        { timeoutMs: 7000 }
      );
      const data = (await res.json().catch(() => ({}))) as Partial<RemoteConnectInfo> & {
        error?: string;
      };
      if (!res.ok || !data.token) {
        throw new Error(data.error || `Unable to load pairing info (HTTP ${res.status}).`);
      }
      setConnectInfo(data as RemoteConnectInfo);
      setManualPublicUrl(data.publicUrl || '');
    } catch (err) {
      setConnectError(err instanceof Error ? err.message : 'Unable to fetch pairing details.');
    } finally {
      setConnectLoading(false);
    }
  }, [config.bedId]);

  useEffect(() => {
    if (isOpen && activeTab === 'connect') {
      void loadConnectInfo();
    }
  }, [isOpen, activeTab, loadConnectInfo]);

  if (!isOpen) return null;

  const copyText = async (key: string, value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((prev) => (prev === key ? null : prev));
      }, 1800);
    } catch {
      // Clipboard may be restricted in headless contexts
    }
  };

  const handleCctvSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmedUrl = cctvUrl.trim();
    if (!trimmedUrl) {
      setCctvFormError('Enter an RTSP, HTTP MJPEG, or HLS (.m3u8) stream URL.');
      return;
    }

    setCctvSubmitting(true);
    setCctvFormError(null);
    try {
      const created = await onAddCctvFeed({
        bedId: cctvBedId.trim() || config.bedId || 'BED-04',
        name: cctvName.trim() || 'CCTV Camera',
        url: trimmedUrl,
        transport: cctvTransport,
        audioEnabled: cctvAudio,
      });
      setCctvUrl('');
      onSelectRemoteFeed(created.id);
    } catch (err) {
      setCctvFormError(err instanceof Error ? err.message : 'Failed to start CCTV stream.');
    } finally {
      setCctvSubmitting(false);
    }
  };

  const handleDeleteCctv = async (feedId: string) => {
    setDeletingId(feedId);
    try {
      await onDeleteCctvFeed(feedId);
    } finally {
      setDeletingId(null);
    }
  };

  const handleTunnelAction = async (action: 'start' | 'stop') => {
    setTunnelBusy(true);
    setConnectError(null);
    try {
      const res = await apiFetch(`/api/tunnel/${action}`, {
        method: 'POST',
        timeoutMs: 15000,
      });
      const data = (await res.json().catch(() => ({}))) as { error?: string };
      if (!res.ok && data.error) {
        setConnectError(data.error);
      }
      await loadConnectInfo();
    } catch (err) {
      setConnectError(err instanceof Error ? err.message : `Failed to ${action} tunnel.`);
    } finally {
      setTunnelBusy(false);
    }
  };

  const handleApplyPublicUrl = async (urlValue: string) => {
    setTunnelBusy(true);
    setConnectError(null);
    try {
      const res = await apiFetch('/api/tunnel/public-url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ publicUrl: urlValue.trim() }),
        timeoutMs: 7000,
      });
      const data = (await res.json().catch(() => ({}))) as { error?: string };
      if (!res.ok) {
        throw new Error(data.error || `Failed to update public URL (HTTP ${res.status}).`);
      }
      await loadConnectInfo();
    } catch (err) {
      setConnectError(err instanceof Error ? err.message : 'Failed to set public URL.');
    } finally {
      setTunnelBusy(false);
    }
  };

  const handleRotateToken = async () => {
    setRotatingToken(true);
    setConnectError(null);
    try {
      const previousToken = connectInfo?.token;
      const res = await apiFetch('/api/connect/rotate-token', {
        method: 'POST',
        timeoutMs: 7000,
      });
      const data = (await res.json().catch(() => ({}))) as { token?: string; error?: string };
      if (!res.ok || !data.token) {
        throw new Error(data.error || `Failed to rotate pairing token (HTTP ${res.status}).`);
      }
      if (config.serverUrl && (!config.pairToken || config.pairToken === previousToken)) {
        onSaveConfig({ pairToken: data.token });
      }
      await loadConnectInfo();
    } catch (err) {
      setConnectError(err instanceof Error ? err.message : 'Failed to rotate pairing token.');
    } finally {
      setRotatingToken(false);
    }
  };

  const handleParsePairingLink = () => {
    const raw = pairingLinkInput.trim();
    if (!raw) return;
    try {
      const parsed = new URL(raw.startsWith('?') ? `http://placeholder${raw}` : raw);
      const qServer = parsed.searchParams.get('server');
      const qToken = parsed.searchParams.get('token');
      const qBed = parsed.searchParams.get('bedId') ?? parsed.searchParams.get('bed');

      if (qServer) {
        setDraftServerUrl(qServer);
      } else if (parsed.origin && parsed.origin !== 'http://placeholder') {
        setDraftServerUrl(parsed.origin);
      }
      if (qToken) setDraftToken(qToken);
      if (qBed) setDraftBedId(qBed);
      setPairingParseMsg('Pairing fields extracted. Click Test Connection or Save & Apply.');
    } catch {
      setPairingParseMsg('Could not parse link. Paste a full https:// or http:// Vigile pairing URL.');
    }
  };

  const handleTestConnection = async () => {
    setTestingConn(true);
    setConnTestResult(null);
    const result = await testServerConnection(draftServerUrl, draftToken);
    setConnTestResult(result);
    setTestingConn(false);
  };

  const handleSaveServerTarget = (e: FormEvent) => {
    e.preventDefault();
    onSaveConfig({
      serverUrl: draftServerUrl,
      pairToken: draftToken,
      bedId: draftBedId,
    });
    void onRefreshFeeds();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-3 backdrop-blur-xs sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="feed-modal-title"
      onClick={onClose}
    >
      <div
        className="flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-[#DCE1EC] bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-center justify-between gap-3 border-b border-[#EAEDF3] bg-[#FAFBFD] px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-200 bg-indigo-50 text-indigo-700">
              <Video className="h-4.5 w-4.5" aria-hidden="true" />
            </div>
            <div>
              <h2 id="feed-modal-title" className="text-base font-semibold text-slate-900">
                Remote Cameras, CCTV &amp; Anywhere Connect
              </h2>
              <p className="text-xs text-slate-500">
                Connect IP/RTSP CCTV cameras, pair a mobile bedside camera, or target a remote Vigile server
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close feed settings"
            className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-500 transition-colors hover:bg-slate-50 hover:text-slate-800"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div
          className="flex flex-wrap gap-1.5 border-b border-[#EAEDF3] bg-white px-5 py-2.5"
          role="tablist"
          aria-label="Feed source sections"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'cctv'}
            onClick={() => setActiveTab('cctv')}
            className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'cctv'
                ? 'bg-indigo-600 text-white shadow-xs'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            <span>CCTV / IP Cameras</span>
            <span
              className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] ${
                activeTab === 'cctv' ? 'bg-white/20 text-white' : 'bg-slate-100 text-slate-700'
              }`}
            >
              {feeds.length}
            </span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'connect'}
            onClick={() => setActiveTab('connect')}
            className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'connect'
                ? 'bg-indigo-600 text-white shadow-xs'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <QrCode className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Mobile Camera &amp; Anywhere QR</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'server'}
            onClick={() => setActiveTab('server')}
            className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'server'
                ? 'bg-indigo-600 text-white shadow-xs'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <Server className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Remote Server Target</span>
            {config.serverUrl && (
              <span className="h-2 w-2 rounded-full bg-emerald-400" aria-hidden="true" />
            )}
          </button>
        </div>

        {/* Tab Body */}
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          {activeTab === 'cctv' && (
            <div className="space-y-5">
              {/* Active Source Banner */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E5E8EF] bg-[#FAFBFD] px-4 py-3">
                <div className="flex items-center gap-2.5 text-xs">
                  <span
                    className={`h-2.5 w-2.5 rounded-full ${
                      activeSourceMode === 'remote' ? 'bg-indigo-500' : 'bg-emerald-500'
                    }`}
                  />
                  <span className="font-semibold text-slate-800">
                    Active Dashboard Source:{' '}
                    <span className="font-mono text-indigo-700">
                      {activeSourceMode === 'remote'
                        ? feeds.find((f) => f.id === activeFeedId)?.name || activeFeedId || 'Remote Feed'
                        : 'Local Browser Webcam & Mic'}
                    </span>
                  </span>
                </div>
                {activeSourceMode === 'remote' && (
                  <button
                    type="button"
                    onClick={() => {
                      onSelectLocal();
                      onClose();
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300 hover:text-indigo-700"
                  >
                    <Monitor className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Switch to Local Webcam &amp; Mic</span>
                  </button>
                )}
              </div>

              {/* Add CCTV Stream Form */}
              <form
                onSubmit={(e) => void handleCctvSubmit(e)}
                className="rounded-2xl border border-[#E5E8EF] bg-white p-4"
              >
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Add CCTV / IP Camera Stream (RTSP · HTTP MJPEG · HLS)
                  </h3>
                  <span className="font-mono text-[11px] text-slate-400">server ffmpeg cv</span>
                </div>

                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-12">
                  <div className="sm:col-span-5">
                    <label htmlFor="cctv-name" className="block text-xs font-medium text-slate-600">
                      Camera Label
                    </label>
                    <input
                      id="cctv-name"
                      type="text"
                      value={cctvName}
                      onChange={(e) => setCctvName(e.target.value)}
                      placeholder="Room 04 Ceiling Camera"
                      className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-3">
                    <label htmlFor="cctv-bed" className="block text-xs font-medium text-slate-600">
                      Bed ID
                    </label>
                    <input
                      id="cctv-bed"
                      type="text"
                      value={cctvBedId}
                      onChange={(e) => setCctvBedId(e.target.value)}
                      placeholder="BED-04"
                      className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-4">
                    <span className="block text-xs font-medium text-slate-600">
                      RTSP Transport
                    </span>
                    <div className="mt-1 flex rounded-xl border border-[#DCE1EC] bg-[#F5F7FB] p-0.5">
                      {(['tcp', 'udp'] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => setCctvTransport(mode)}
                          className={`flex-1 rounded-lg py-1.5 font-mono text-xs font-semibold uppercase transition-colors ${
                            cctvTransport === mode
                              ? 'bg-white text-indigo-700 shadow-2xs'
                              : 'text-slate-500 hover:text-slate-800'
                          }`}
                        >
                          {mode}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="sm:col-span-12">
                    <label htmlFor="cctv-url" className="block text-xs font-medium text-slate-600">
                      Stream URL
                    </label>
                    <input
                      id="cctv-url"
                      type="text"
                      value={cctvUrl}
                      onChange={(e) => {
                        setCctvUrl(e.target.value);
                        if (cctvFormError) setCctvFormError(null);
                      }}
                      placeholder="rtsp://user:pass@192.168.1.50:554/stream1  or  http://.../mjpeg  or  https://.../index.m3u8"
                      className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                    />
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                  <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-600">
                    <input
                      type="checkbox"
                      checked={cctvAudio}
                      onChange={(e) => setCctvAudio(e.target.checked)}
                      className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                    />
                    <span>Analyze camera audio channel for distress pitch (RTSP/HLS)</span>
                  </label>

                  <button
                    type="submit"
                    disabled={cctvSubmitting}
                    className="inline-flex min-h-[38px] items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-slate-800 disabled:opacity-60"
                  >
                    {cctvSubmitting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    ) : (
                      <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>{cctvSubmitting ? 'Connecting...' : 'Connect CCTV Stream'}</span>
                  </button>
                </div>

                {cctvFormError && (
                  <div
                    role="alert"
                    className="mt-3 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700"
                  >
                    <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{cctvFormError}</span>
                  </div>
                )}
              </form>

              {/* Active Feeds List */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold tracking-wide text-slate-700 uppercase">
                    Connected Mobile &amp; CCTV Feeds
                  </h3>
                  <button
                    type="button"
                    onClick={() => void onRefreshFeeds()}
                    disabled={feedsLoading}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:border-indigo-300 hover:text-indigo-700"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${feedsLoading ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    <span>Refresh</span>
                  </button>
                </div>

                {feedsError && (
                  <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                    {feedsError}
                  </div>
                )}

                {feeds.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-[#DCE1EC] bg-[#FAFBFD] px-5 py-8 text-center">
                    <p className="text-sm font-medium text-slate-700">No remote camera feeds active</p>
                    <p className="mt-1 text-xs text-slate-500">
                      Add an RTSP / HTTP / HLS camera above or scan the Mobile Camera QR in the next tab.
                    </p>
                  </div>
                ) : (
                  <div className="space-y-2">
                    {feeds.map((feed) => {
                      const isSelected = activeSourceMode === 'remote' && activeFeedId === feed.id;
                      const isCctv =
                        feed.kind === 'cctv-rtsp' ||
                        feed.kind === 'cctv-http' ||
                        feed.kind === 'cctv-hls';
                      return (
                        <div
                          key={feed.id}
                          className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border p-3.5 transition-colors ${
                            isSelected
                              ? 'border-indigo-300 bg-indigo-50/40'
                              : 'border-[#E5E8EF] bg-white'
                          }`}
                        >
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 font-mono text-[10px] font-bold text-indigo-700">
                                {KIND_LABELS[feed.kind] || feed.kind}
                              </span>
                              <span
                                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${getStatusPillStyle(
                                  feed.status
                                )}`}
                              >
                                {feed.status}
                              </span>
                              <span className="font-mono text-xs font-semibold text-slate-700">
                                {feed.bedId}
                              </span>
                              <span className="truncate text-sm font-semibold text-slate-900">
                                {feed.name}
                              </span>
                            </div>

                            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-500">
                              {feed.maskedUrl && (
                                <span className="max-w-md truncate">{feed.maskedUrl}</span>
                              )}
                              <span>
                                {feed.hasVideo ? 'Video' : 'No video'} ·{' '}
                                {feed.hasAudio ? 'Audio' : 'No audio'}
                              </span>
                              {feed.lastSignal && (
                                <span className="text-slate-700">
                                  F:{feed.lastSignal.grimace_score.toFixed(2)} · M:
                                  {feed.lastSignal.movement_velocity.toFixed(2)} · S:
                                  {feed.lastSignal.audio_pitch_hz}Hz
                                </span>
                              )}
                            </div>

                            {feed.error && (
                              <p className="text-xs text-red-600">{feed.error}</p>
                            )}
                          </div>

                          <div className="flex items-center gap-2 shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                onSelectRemoteFeed(feed.id);
                                onClose();
                              }}
                              className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                                isSelected
                                  ? 'border-indigo-600 bg-indigo-600 text-white'
                                  : 'border-slate-200 bg-white text-slate-800 hover:border-indigo-300 hover:text-indigo-700'
                              }`}
                            >
                              <span>{isSelected ? 'Viewing' : 'View Feed'}</span>
                            </button>

                            {isCctv && (
                              <button
                                type="button"
                                onClick={() => void handleDeleteCctv(feed.id)}
                                disabled={deletingId === feed.id}
                                aria-label={`Stop ${feed.name}`}
                                className="inline-flex min-h-[34px] items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-60"
                              >
                                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>Stop</span>
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {activeTab === 'connect' && (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-slate-600">
                  Pair any smartphone as a wireless bedside camera node or open Caregiver Monitor remotely over Wi-Fi or HTTPS tunnel.
                </p>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      onSwitchToCameraMode();
                      onClose();
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
                  >
                    <Smartphone className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Use This Device as Camera Node</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => void loadConnectInfo()}
                    disabled={connectLoading}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-indigo-300"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${connectLoading ? 'animate-spin' : ''}`}
                      aria-hidden="true"
                    />
                    <span>Refresh</span>
                  </button>
                </div>
              </div>

              {connectError && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-800"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{connectError}</span>
                </div>
              )}

              {connectLoading && !connectInfo ? (
                <div className="flex items-center justify-center py-12 text-xs text-slate-500">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
                  Loading pairing codes and tunnel status...
                </div>
              ) : connectInfo ? (
                <>
                  {/* Pairing Token & Cloudflare Quick Tunnel Row */}
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    {/* Pairing Token */}
                    <div className="rounded-2xl border border-[#E5E8EF] bg-[#FAFBFD] p-4">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <ShieldCheck className="h-4 w-4 text-indigo-600" aria-hidden="true" />
                          <h3 className="text-xs font-semibold tracking-wide text-slate-800 uppercase">
                            Pairing Security Token
                          </h3>
                        </div>
                        <button
                          type="button"
                          onClick={() => void handleRotateToken()}
                          disabled={rotatingToken}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:border-indigo-300 hover:text-indigo-700 disabled:opacity-60"
                        >
                          <RotateCcw
                            className={`h-3 w-3 ${rotatingToken ? 'animate-spin' : ''}`}
                            aria-hidden="true"
                          />
                          <span>Rotate Token</span>
                        </button>
                      </div>

                      <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-[#DCE1EC] bg-white px-3.5 py-2.5">
                        <code
                          data-testid="pairing-token-value"
                          className="font-mono text-lg font-bold tracking-widest text-indigo-700"
                        >
                          {connectInfo.token}
                        </code>
                        <button
                          type="button"
                          onClick={() => void copyText('token', connectInfo.token)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          {copiedKey === 'token' ? (
                            <>
                              <Check className="h-3.5 w-3.5 text-emerald-600" />
                              <span>Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="h-3.5 w-3.5" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>

                      <div className="mt-3 space-y-1">
                        <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                          <Wifi className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Local Wi-Fi / LAN Endpoints</span>
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {connectInfo.localUrls.map((url) => (
                            <button
                              key={url}
                              type="button"
                              onClick={() => void copyText(`lan-${url}`, url)}
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2 py-1 font-mono text-[11px] text-slate-700 hover:border-indigo-300"
                            >
                              <span>{url}</span>
                              {copiedKey === `lan-${url}` ? (
                                <Check className="h-3 w-3 text-emerald-600" />
                              ) : (
                                <Copy className="h-3 w-3 text-slate-400" />
                              )}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Cloudflare Tunnel & Public URL */}
                    <div className="rounded-2xl border border-[#E5E8EF] bg-[#FAFBFD] p-4">
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Cloud className="h-4 w-4 text-sky-600" aria-hidden="true" />
                          <h3 className="text-xs font-semibold tracking-wide text-slate-800 uppercase">
                            Anywhere Tunnel (HTTPS)
                          </h3>
                        </div>
                        <span
                          className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                            connectInfo.tunnel.state === 'running'
                              ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                              : connectInfo.tunnel.state === 'starting'
                                ? 'border-amber-200 bg-amber-50 text-amber-700'
                                : connectInfo.tunnel.state === 'error'
                                  ? 'border-red-200 bg-red-50 text-red-700'
                                  : 'border-slate-200 bg-white text-slate-600'
                          }`}
                        >
                          {connectInfo.tunnel.state}
                        </span>
                      </div>

                      <div className="mt-3 flex flex-wrap items-center gap-2">
                        {connectInfo.tunnel.state === 'running' &&
                        connectInfo.tunnel.mode === 'cloudflared' ? (
                          <button
                            type="button"
                            onClick={() => void handleTunnelAction('stop')}
                            disabled={tunnelBusy}
                            className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-60"
                          >
                            {tunnelBusy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                            <span>Stop Quick Tunnel</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={() => void handleTunnelAction('start')}
                            disabled={tunnelBusy}
                            className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
                          >
                            {tunnelBusy ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <Globe className="h-3.5 w-3.5" />
                            )}
                            <span>Start Cloudflare Quick Tunnel</span>
                          </button>
                        )}

                        {connectInfo.publicUrl && (
                          <button
                            type="button"
                            onClick={() => void copyText('puburl', connectInfo.publicUrl || '')}
                            className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 font-mono text-[11px] font-medium text-emerald-800"
                          >
                            <span className="max-w-[200px] truncate">{connectInfo.publicUrl}</span>
                            {copiedKey === 'puburl' ? (
                              <Check className="h-3 w-3" />
                            ) : (
                              <Copy className="h-3 w-3" />
                            )}
                          </button>
                        )}
                      </div>

                      {(connectInfo.tunnel.error || connectInfo.tunnel.instructions) && (
                        <p className="mt-2 text-[11px] leading-relaxed text-slate-600">
                          {connectInfo.tunnel.error || connectInfo.tunnel.instructions}
                        </p>
                      )}

                      <div className="mt-3 flex gap-1.5">
                        <input
                          type="url"
                          value={manualPublicUrl}
                          onChange={(e) => setManualPublicUrl(e.target.value)}
                          placeholder="Or paste custom https://... public URL"
                          className="min-w-0 flex-1 rounded-lg border border-[#DCE1EC] bg-white px-2.5 py-1.5 font-mono text-[11px] text-slate-800 focus:border-indigo-400 focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => void handleApplyPublicUrl(manualPublicUrl)}
                          disabled={tunnelBusy}
                          className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:border-indigo-300"
                        >
                          Apply
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* QR Pairing Cards */}
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    {/* Mobile Camera QR */}
                    <div className="flex flex-col items-center rounded-2xl border border-[#E5E8EF] bg-white p-4 text-center">
                      <span className="rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700">
                        BED CAMERA NODE QR
                      </span>
                      <h4 className="mt-2 text-sm font-semibold text-slate-900">
                        Scan on Bedside Phone
                      </h4>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Opens mobile camera &amp; mic streamer directly for {config.bedId}
                      </p>
                      <img
                        src={connectInfo.mobileCameraQrDataUrl}
                        alt="QR code to open Vigile Patient Camera Node on mobile"
                        className="mt-3 h-44 w-44 rounded-xl border border-[#E5E8EF] bg-white p-2"
                      />
                      <div className="mt-3 flex w-full items-center gap-1.5">
                        <input
                          type="text"
                          readOnly
                          value={connectInfo.mobileCameraUrl}
                          aria-label="Mobile Camera Node pairing URL"
                          className="min-w-0 flex-1 rounded-lg border border-[#DCE1EC] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-[11px] text-slate-700"
                        />
                        <button
                          type="button"
                          onClick={() => void copyText('camUrl', connectInfo.mobileCameraUrl)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300"
                        >
                          {copiedKey === 'camUrl' ? (
                            <Check className="h-3.5 w-3.5 text-emerald-600" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          <span>Copy</span>
                        </button>
                      </div>
                    </div>

                    {/* Caregiver Mobile Monitor QR */}
                    <div className="flex flex-col items-center rounded-2xl border border-[#E5E8EF] bg-white p-4 text-center">
                      <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-700">
                        CAREGIVER MOBILE QR
                      </span>
                      <h4 className="mt-2 text-sm font-semibold text-slate-900">
                        Scan on Caregiver Phone
                      </h4>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Opens live triage dashboard &amp; PAINAD alerts (installable as PWA)
                      </p>
                      <img
                        src={connectInfo.mobileMonitorQrDataUrl}
                        alt="QR code to open Vigile Caregiver Monitor on mobile"
                        className="mt-3 h-44 w-44 rounded-xl border border-[#E5E8EF] bg-white p-2"
                      />
                      <div className="mt-3 flex w-full items-center gap-1.5">
                        <input
                          type="text"
                          readOnly
                          value={connectInfo.mobileMonitorUrl}
                          aria-label="Caregiver Monitor pairing URL"
                          className="min-w-0 flex-1 rounded-lg border border-[#DCE1EC] bg-[#FAFBFD] px-2.5 py-1.5 font-mono text-[11px] text-slate-700"
                        />
                        <button
                          type="button"
                          onClick={() => void copyText('monUrl', connectInfo.mobileMonitorUrl)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300"
                        >
                          {copiedKey === 'monUrl' ? (
                            <Check className="h-3.5 w-3.5 text-emerald-600" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          <span>Copy</span>
                        </button>
                      </div>
                    </div>
                  </div>
                </>
              ) : null}
            </div>
          )}

          {activeTab === 'server' && (
            <div className="space-y-4">
              <div className="rounded-xl border border-indigo-100 bg-indigo-50/50 p-3.5 text-xs text-slate-700">
                <span className="font-semibold text-indigo-900">For Mobile APK &amp; Remote PCs:</span>{' '}
                Leave Server URL blank when viewing directly on the host machine. Enter the Caregiver PC&apos;s LAN URL (e.g.{' '}
                <code className="font-mono text-indigo-700">http://192.168.1.42:3000</code>) or Cloudflare Tunnel URL (e.g.{' '}
                <code className="font-mono text-indigo-700">https://xxx.trycloudflare.com</code>) when connecting remotely.
              </div>

              {/* Paste pairing link quick-fill */}
              <div className="rounded-2xl border border-[#E5E8EF] bg-[#FAFBFD] p-4">
                <label
                  htmlFor="paste-pairing-link"
                  className="flex items-center gap-1.5 text-xs font-semibold text-slate-700"
                >
                  <Link2 className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
                  <span>Quick-Fill from Pairing Link</span>
                </label>
                <div className="mt-2 flex gap-2">
                  <input
                    id="paste-pairing-link"
                    type="text"
                    value={pairingLinkInput}
                    onChange={(e) => setPairingLinkInput(e.target.value)}
                    placeholder="Paste https://.../?mode=monitor&server=...&token=...&bedId=BED-04"
                    className="min-w-0 flex-1 rounded-xl border border-[#DCE1EC] bg-white px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={handleParsePairingLink}
                    className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:border-indigo-300"
                  >
                    Parse Link
                  </button>
                </div>
                {pairingParseMsg && (
                  <p className="mt-1.5 text-xs text-indigo-700">{pairingParseMsg}</p>
                )}
              </div>

              <form
                onSubmit={handleSaveServerTarget}
                className="space-y-3 rounded-2xl border border-[#E5E8EF] bg-white p-4"
              >
                <div>
                  <label htmlFor="remote-server-url" className="block text-xs font-semibold text-slate-700">
                    Remote Server URL (optional — blank uses same-origin local server)
                  </label>
                  <input
                    id="remote-server-url"
                    type="text"
                    value={draftServerUrl}
                    onChange={(e) => setDraftServerUrl(e.target.value)}
                    placeholder="https://...trycloudflare.com or http://192.168.1.50:3000"
                    className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                  />
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="remote-pair-token" className="block text-xs font-semibold text-slate-700">
                      Pairing Token (x-vigile-token)
                    </label>
                    <input
                      id="remote-pair-token"
                      type="text"
                      value={draftToken}
                      onChange={(e) => setDraftToken(e.target.value)}
                      placeholder="e.g. A7K9P2QX"
                      className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <div>
                    <label htmlFor="remote-bed-id" className="block text-xs font-semibold text-slate-700">
                      Bed Identifier
                    </label>
                    <input
                      id="remote-bed-id"
                      type="text"
                      value={draftBedId}
                      onChange={(e) => setDraftBedId(e.target.value)}
                      placeholder="BED-04"
                      className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                    />
                  </div>
                </div>

                {connTestResult && (
                  <div
                    role="status"
                    className={`rounded-xl border px-3.5 py-2.5 text-xs ${
                      connTestResult.ok
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                        : 'border-red-200 bg-red-50 text-red-700'
                    }`}
                  >
                    {connTestResult.ok ? (
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold">
                          Connected to {connTestResult.url} ({connTestResult.latencyMs}ms)
                        </span>
                        <span className="font-mono text-[11px]">
                          Gemini: {connTestResult.health?.geminiConfigured ? 'ON' : 'OFF'} · Voice:{' '}
                          {connTestResult.health?.elevenLabsConfigured ? 'ElevenLabs' : 'Web Speech'}
                        </span>
                      </div>
                    ) : (
                      <span>
                        Connection failed ({connTestResult.url}): {connTestResult.error}
                      </span>
                    )}
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setDraftServerUrl('');
                      setConnTestResult(null);
                      onResetLocalServer();
                    }}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:border-slate-300"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Reset to Local Server</span>
                  </button>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleTestConnection()}
                      disabled={testingConn}
                      className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-60"
                    >
                      {testingConn && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                      <span>Test Connection</span>
                    </button>
                    <button
                      type="submit"
                      className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                    >
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Save &amp; Apply</span>
                    </button>
                  </div>
                </div>
              </form>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
