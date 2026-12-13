import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiFetch, wsUrl } from '../services/remoteClient';
import { validateEdgePayload } from '../services/triageService';
import type {
  CctvFeedCreateInput,
  EdgeSignalPayload,
  FeedSourceInfo,
  FeedSourceKind,
  ServerConfig,
} from '../types/telemetry';

interface UseRemoteFeedsOptions {
  config: ServerConfig;
  enabled?: boolean;
  onRemotePayload: (
    payload: EdgeSignalPayload,
    meta: { feedId: string; bedId: string; sourceKind?: FeedSourceKind }
  ) => void;
}

export interface RemoteFeedsState {
  feeds: FeedSourceInfo[];
  feedsLoading: boolean;
  feedsError: string | null;
  sourceMode: 'local' | 'remote';
  activeFeedId: string | null;
  activeFeed: FeedSourceInfo | null;
  wsConnected: boolean;
  wsError: string | null;
  remoteFrameDataUrl: string | null;
  remoteFrameTs: number | null;
  remoteMotionBands: number[];
  remoteWaveform: number[];
  remoteMicRms: number;
  selectLocalSource: () => void;
  selectRemoteFeed: (feedId: string) => void;
  refreshFeeds: () => Promise<void>;
  addCctvFeed: (input: CctvFeedCreateInput) => Promise<FeedSourceInfo>;
  deleteCctvFeed: (feedId: string) => Promise<void>;
}

const DEFAULT_BANDS = Array<number>(12).fill(0.06);
const DEFAULT_WAVEFORM = Array<number>(48).fill(0);

function toJpegDataUrl(raw: string): string {
  if (raw.startsWith('data:')) return raw;
  return `data:image/jpeg;base64,${raw}`;
}

export function useRemoteFeeds({
  config,
  enabled = true,
  onRemotePayload,
}: UseRemoteFeedsOptions): RemoteFeedsState {
  const [feeds, setFeeds] = useState<FeedSourceInfo[]>([]);
  const [feedsLoading, setFeedsLoading] = useState(false);
  const [feedsError, setFeedsError] = useState<string | null>(null);
  const [sourceMode, setSourceMode] = useState<'local' | 'remote'>('local');
  const [activeFeedId, setActiveFeedId] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);
  const [remoteFrameDataUrl, setRemoteFrameDataUrl] = useState<string | null>(null);
  const [remoteFrameTs, setRemoteFrameTs] = useState<number | null>(null);
  const [remoteMotionBands, setRemoteMotionBands] = useState<number[]>(DEFAULT_BANDS);
  const [remoteWaveform, setRemoteWaveform] = useState<number[]>(DEFAULT_WAVEFORM);
  const [remoteMicRms, setRemoteMicRms] = useState(0);

  const onRemotePayloadRef = useRef(onRemotePayload);
  onRemotePayloadRef.current = onRemotePayload;

  const sourceModeRef = useRef(sourceMode);
  sourceModeRef.current = sourceMode;

  const activeFeedIdRef = useRef(activeFeedId);
  activeFeedIdRef.current = activeFeedId;

  const wsRef = useRef<WebSocket | null>(null);

  const activeFeed = useMemo(
    () => (activeFeedId ? feeds.find((f) => f.id === activeFeedId) ?? null : null),
    [feeds, activeFeedId]
  );

  const refreshFeeds = useCallback(async () => {
    setFeedsLoading(true);
    try {
      const res = await apiFetch('/api/feeds', { timeoutMs: 6000 });
      const data = (await res.json().catch(() => ({}))) as {
        feeds?: FeedSourceInfo[];
        error?: string;
      };
      if (!res.ok) {
        throw new Error(data.error || `Failed to load feeds (HTTP ${res.status}).`);
      }
      setFeeds(Array.isArray(data.feeds) ? data.feeds : []);
      setFeedsError(null);
    } catch (err) {
      setFeedsError(err instanceof Error ? err.message : 'Unable to load remote feeds.');
    } finally {
      setFeedsLoading(false);
    }
  }, [config.serverUrl, config.pairToken]);

  const sendSubscription = useCallback((ws: WebSocket | null, mode: 'local' | 'remote', feedId: string | null) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    try {
      ws.send(
        JSON.stringify({
          type: 'subscribe',
          bedId: '*',
          feedId: mode === 'remote' && feedId ? feedId : '__idle__',
        })
      );
    } catch {
      // Ignore closed socket send errors
    }
  }, []);

  const selectLocalSource = useCallback(() => {
    setSourceMode('local');
    setRemoteFrameDataUrl(null);
    setRemoteFrameTs(null);
    setRemoteMotionBands(DEFAULT_BANDS);
    setRemoteWaveform(DEFAULT_WAVEFORM);
    setRemoteMicRms(0);
    sendSubscription(wsRef.current, 'local', null);
  }, [sendSubscription]);

  const selectRemoteFeed = useCallback(
    (feedId: string) => {
      setActiveFeedId(feedId);
      setSourceMode('remote');
      setRemoteFrameDataUrl(null);
      setRemoteFrameTs(null);
      setRemoteMotionBands(DEFAULT_BANDS);
      setRemoteWaveform(DEFAULT_WAVEFORM);
      setRemoteMicRms(0);
      sendSubscription(wsRef.current, 'remote', feedId);
    },
    [sendSubscription]
  );

  const addCctvFeed = useCallback(
    async (input: CctvFeedCreateInput): Promise<FeedSourceInfo> => {
      const res = await apiFetch('/api/feeds/cctv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(input),
        timeoutMs: 12000,
      });
      const data = (await res.json().catch(() => ({}))) as {
        feed?: FeedSourceInfo;
        error?: string;
      };
      if (!res.ok || !data.feed) {
        throw new Error(data.error || `Failed to connect CCTV feed (HTTP ${res.status}).`);
      }
      await refreshFeeds();
      return data.feed;
    },
    [refreshFeeds]
  );

  const deleteCctvFeed = useCallback(
    async (feedId: string): Promise<void> => {
      const res = await apiFetch(`/api/feeds/cctv/${encodeURIComponent(feedId)}`, {
        method: 'DELETE',
        timeoutMs: 6000,
      });
      if (!res.ok) {
        const data = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(data.error || `Failed to remove CCTV feed (HTTP ${res.status}).`);
      }
      if (activeFeedIdRef.current === feedId) {
        selectLocalSource();
        setActiveFeedId(null);
      }
      await refreshFeeds();
    },
    [refreshFeeds, selectLocalSource]
  );

  // Initial + periodic HTTP poll for feeds metadata when enabled
  useEffect(() => {
    if (!enabled) return;
    void refreshFeeds();
    const timer = window.setInterval(() => {
      void refreshFeeds();
    }, 6000);
    return () => window.clearInterval(timer);
  }, [enabled, refreshFeeds]);

  // Persistent WebSocket viewer connection for instant feed list updates and live frames
  useEffect(() => {
    if (!enabled || typeof WebSocket === 'undefined') return;

    let disposed = false;
    let reconnectTimer: number | null = null;
    let backoffMs = 1500;

    const connect = () => {
      if (disposed) return;

      const initialFeedParam =
        sourceModeRef.current === 'remote' && activeFeedIdRef.current
          ? activeFeedIdRef.current
          : '__idle__';
      const url = wsUrl(
        `/ws/feed?role=viewer&bedId=*&feedId=${encodeURIComponent(initialFeedParam)}`,
        config.serverUrl,
        config.pairToken
      );

      let ws: WebSocket;
      try {
        ws = new WebSocket(url);
      } catch (err) {
        setWsError(err instanceof Error ? err.message : 'Unable to open live feed WebSocket.');
        return;
      }

      wsRef.current = ws;

      ws.onopen = () => {
        if (disposed) return;
        backoffMs = 1500;
        setWsConnected(true);
        setWsError(null);
        sendSubscription(ws, sourceModeRef.current, activeFeedIdRef.current);
      };

      ws.onmessage = (event) => {
        if (disposed || typeof event.data !== 'string') return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          return;
        }

        if (msg.type === 'welcome' || msg.type === 'subscribed' || msg.type === 'feeds') {
          if (Array.isArray(msg.feeds)) {
            setFeeds(msg.feeds as FeedSourceInfo[]);
            setFeedsError(null);
          }
          return;
        }

        if (msg.type === 'feed-removed') {
          const removedId = typeof msg.feedId === 'string' ? msg.feedId : '';
          if (removedId && activeFeedIdRef.current === removedId) {
            setRemoteFrameDataUrl(null);
            setRemoteFrameTs(null);
          }
          return;
        }

        if (msg.type === 'frame') {
          const msgFeedId = typeof msg.feedId === 'string' ? msg.feedId : '';
          if (
            sourceModeRef.current === 'remote' &&
            activeFeedIdRef.current === msgFeedId &&
            typeof msg.jpegBase64 === 'string'
          ) {
            setRemoteFrameDataUrl(toJpegDataUrl(msg.jpegBase64));
            setRemoteFrameTs(typeof msg.ts === 'number' ? msg.ts : Date.now());
          }
          return;
        }

        if (msg.type === 'telemetry') {
          const msgFeedId = typeof msg.feedId === 'string' ? msg.feedId : '';
          if (
            sourceModeRef.current === 'remote' &&
            activeFeedIdRef.current === msgFeedId
          ) {
            if (Array.isArray(msg.motionBands) && msg.motionBands.length > 0) {
              setRemoteMotionBands(msg.motionBands as number[]);
            }
            if (Array.isArray(msg.waveform) && msg.waveform.length > 0) {
              setRemoteWaveform(msg.waveform as number[]);
            }
            if (typeof msg.micRms === 'number') {
              setRemoteMicRms(msg.micRms);
            }
            const validation = validateEdgePayload(msg.payload);
            if (validation.valid && validation.payload) {
              onRemotePayloadRef.current(validation.payload, {
                feedId: msgFeedId,
                bedId: typeof msg.bedId === 'string' ? msg.bedId : config.bedId,
                sourceKind: msg.sourceKind as FeedSourceKind | undefined,
              });
            }
          }
        }
      };

      ws.onerror = () => {
        if (disposed) return;
        setWsError('Live feed relay connection error.');
      };

      ws.onclose = () => {
        if (wsRef.current === ws) {
          wsRef.current = null;
        }
        if (disposed) return;
        setWsConnected(false);
        reconnectTimer = window.setTimeout(() => {
          backoffMs = Math.min(6000, Math.round(backoffMs * 1.4));
          connect();
        }, backoffMs);
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // Ignore close errors
        }
        wsRef.current = null;
      }
      setWsConnected(false);
    };
  }, [enabled, config.serverUrl, config.pairToken, config.bedId, sendSubscription]);

  // If the selected remote feed disappears completely (e.g. phone disconnected), show clear status or keep until user switches
  useEffect(() => {
    if (sourceMode === 'remote' && activeFeedId && feeds.length > 0) {
      const stillExists = feeds.some((f) => f.id === activeFeedId);
      if (!stillExists) {
        setRemoteFrameDataUrl(null);
      }
    }
  }, [feeds, sourceMode, activeFeedId]);

  return {
    feeds,
    feedsLoading,
    feedsError,
    sourceMode,
    activeFeedId,
    activeFeed,
    wsConnected,
    wsError,
    remoteFrameDataUrl,
    remoteFrameTs,
    remoteMotionBands,
    remoteWaveform,
    remoteMicRms,
    selectLocalSource,
    selectRemoteFeed,
    refreshFeeds,
    addCctvFeed,
    deleteCctvFeed,
  };
}
