import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  Check,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Link2,
  Loader2,
  Mic,
  MicOff,
  Monitor,
  Radio,
  RefreshCw,
  Server,
  Shield,
  SlidersHorizontal,
  Wifi,
} from 'lucide-react';
import {
  AdaptiveBaselineTracker,
  computeFrameMotionAndGrimace,
  detectPitchAutocorrelation,
  extractGrayscale,
  updateSustainedDuration,
} from '../services/mediaTelemetryService';
import {
  isNativeMobileApp,
  testServerConnection,
  wsUrl,
  type ServerHealthCheckResult,
} from '../services/remoteClient';
import { classifyEdgeSignal } from '../services/triageService';
import type { EdgeSignalPayload, ServerConfig, TriageTier } from '../types/telemetry';

interface MobileCameraNodeProps {
  config: ServerConfig;
  onUpdateConfig: (patch: Partial<ServerConfig>) => void;
  onSwitchToMonitor: () => void;
}

const PROCESS_WIDTH = 96;
const PROCESS_HEIGHT = 72;
const STREAM_JPEG_WIDTH = 320;
const STREAM_JPEG_HEIGHT = 240;
const STREAM_JPEG_QUALITY = 0.6;
const FRAME_INTERVAL_MS = 220; // ~4.5 FPS
const TELEMETRY_INTERVAL_MS = 500; // ~2 Hz
const MAX_WS_BUFFERED_BYTES = 512 * 1024;

const TIER_BADGE: Record<TriageTier, string> = {
  LOW: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  MEDIUM: 'border-amber-200 bg-amber-50 text-amber-700',
  HIGH: 'border-orange-200 bg-orange-50 text-orange-700',
  CRITICAL: 'border-red-300 bg-red-50 text-red-700',
};

function getOrCreateNodeId(): string {
  const key = 'vigile_camera_node_feed_id';
  try {
    const existing = window.sessionStorage.getItem(key);
    if (existing) return existing;
    const created = `mobile-${Math.random().toString(36).slice(2, 8)}`;
    window.sessionStorage.setItem(key, created);
    return created;
  } catch {
    return `mobile-${Math.random().toString(36).slice(2, 8)}`;
  }
}

export function MobileCameraNode({
  config,
  onUpdateConfig,
  onSwitchToMonitor,
}: MobileCameraNodeProps) {
  const isNative = isNativeMobileApp();
  const [settingsOpen, setSettingsOpen] = useState(
    () => (isNative && !config.serverUrl) || false
  );
  const [draftServerUrl, setDraftServerUrl] = useState(config.serverUrl);
  const [draftToken, setDraftToken] = useState(config.pairToken);
  const [draftBedId, setDraftBedId] = useState(config.bedId);
  const [deviceLabel, setDeviceLabel] = useState(
    () => `Bedside Cam (${config.bedId || 'BED-04'})`
  );
  const [pairingInput, setPairingInput] = useState('');
  const [connCheck, setConnCheck] = useState<ServerHealthCheckResult | null>(null);
  const [testingConn, setTestingConn] = useState(false);

  const [streaming, setStreaming] = useState(false);
  const [starting, setStarting] = useState(false);
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('environment');
  const [micEnabled, setMicEnabled] = useState(true);
  const [privacyBlur, setPrivacyBlur] = useState(false);
  const [mediaError, setMediaError] = useState<string | null>(null);
  const [wsStatus, setWsStatus] = useState<'disconnected' | 'connecting' | 'connected' | 'error'>(
    'disconnected'
  );
  const [wsError, setWsError] = useState<string | null>(null);
  const [wakeLockActive, setWakeLockActive] = useState(false);
  const [isCalibrated, setIsCalibrated] = useState(false);
  const [framesSent, setFramesSent] = useState(0);

  const [liveSignal, setLiveSignal] = useState<EdgeSignalPayload>({
    grimace_score: 0.1,
    movement_velocity: 0.06,
    audio_pitch_hz: 105,
    duration_sec: 0,
  });
  const [liveTier, setLiveTier] = useState<TriageTier>('LOW');
  const [liveDiscomfort, setLiveDiscomfort] = useState(8);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoStreamRef = useRef<MediaStream | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioBufferRef = useRef<Float32Array<ArrayBuffer> | null>(null);
  const processCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const jpegCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const prevGrayRef = useRef<Uint8Array | null>(null);
  const baselineEdgeRef = useRef<number | null>(null);
  const latestRawEdgeRef = useRef<number>(0);
  const trackerRef = useRef<AdaptiveBaselineTracker | null>(null);
  if (!trackerRef.current) {
    trackerRef.current = new AdaptiveBaselineTracker();
  }

  const smoothedGrimaceRef = useRef(0.1);
  const smoothedMovementRef = useRef(0.06);
  const smoothedPitchRef = useRef(105);
  const sustainedDurationRef = useRef(0);
  const latestMotionBandsRef = useRef<number[]>(Array(12).fill(0.06));
  const latestWaveformRef = useRef<number[]>(Array(48).fill(0));
  const latestMicRmsRef = useRef(0);

  const wsRef = useRef<WebSocket | null>(null);
  const wakeLockRef = useRef<WakeLockSentinel | null>(null);
  const nodeFeedIdRef = useRef<string>(getOrCreateNodeId());
  const micEnabledRef = useRef(micEnabled);
  micEnabledRef.current = micEnabled;

  useEffect(() => {
    setDraftServerUrl(config.serverUrl);
    setDraftToken(config.pairToken);
    setDraftBedId(config.bedId);
  }, [config.serverUrl, config.pairToken, config.bedId]);

  const releaseWakeLock = useCallback(async () => {
    if (wakeLockRef.current) {
      try {
        await wakeLockRef.current.release();
      } catch {
        // Ignore release errors
      }
      wakeLockRef.current = null;
    }
    setWakeLockActive(false);
  }, []);

  const acquireWakeLock = useCallback(async () => {
    if (typeof navigator === 'undefined' || !('wakeLock' in navigator)) return;
    try {
      const sentinel = await navigator.wakeLock.request('screen');
      wakeLockRef.current = sentinel;
      setWakeLockActive(true);
      sentinel.addEventListener('release', () => {
        if (wakeLockRef.current === sentinel) {
          wakeLockRef.current = null;
          setWakeLockActive(false);
        }
      });
    } catch {
      setWakeLockActive(false);
    }
  }, []);

  const stopNode = useCallback(() => {
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch {
        // Ignore
      }
      wsRef.current = null;
    }
    if (videoStreamRef.current) {
      videoStreamRef.current.getTracks().forEach((t) => t.stop());
      videoStreamRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    audioBufferRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    prevGrayRef.current = null;
    baselineEdgeRef.current = null;
    trackerRef.current?.reset();
    sustainedDurationRef.current = 0;
    setIsCalibrated(false);
    setStreaming(false);
    setStarting(false);
    setWsStatus('disconnected');
    void releaseWakeLock();
  }, [releaseWakeLock]);

  const startCameraStream = useCallback(async (targetFacing: 'user' | 'environment') => {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API is unavailable in this browser or context (requires HTTPS or localhost).');
    }

    if (videoStreamRef.current) {
      videoStreamRef.current.getTracks().forEach((t) => t.stop());
      videoStreamRef.current = null;
    }

    const vStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: targetFacing },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });

    videoStreamRef.current = vStream;
    prevGrayRef.current = null;
    baselineEdgeRef.current = null;
    setIsCalibrated(false);

    if (videoRef.current) {
      videoRef.current.srcObject = vStream;
      await videoRef.current.play().catch(() => {});
    }
  }, []);

  const startMicStream = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || micStreamRef.current) return;
    try {
      const aStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
        video: false,
      });

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        aStream.getTracks().forEach((t) => t.stop());
        return;
      }

      const audioCtx = new AudioCtx();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      const source = audioCtx.createMediaStreamSource(aStream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.25;
      source.connect(analyser);

      micStreamRef.current = aStream;
      audioCtxRef.current = audioCtx;
      analyserRef.current = analyser;
      audioBufferRef.current = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
    } catch {
      // Allow video-only node if mic permission denied or unavailable
      setMicEnabled(false);
    }
  }, []);

  const startNode = useCallback(async () => {
    if (streaming || starting) return;
    setStarting(true);
    setMediaError(null);
    setWsError(null);

    try {
      if (!processCanvasRef.current) {
        const c = document.createElement('canvas');
        c.width = PROCESS_WIDTH;
        c.height = PROCESS_HEIGHT;
        processCanvasRef.current = c;
      }
      if (!jpegCanvasRef.current) {
        const jc = document.createElement('canvas');
        jc.width = STREAM_JPEG_WIDTH;
        jc.height = STREAM_JPEG_HEIGHT;
        jpegCanvasRef.current = jc;
      }

      await startCameraStream(facingMode);
      if (micEnabledRef.current) {
        await startMicStream();
      }
      await acquireWakeLock();
      setFramesSent(0);
      setStreaming(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to access camera.';
      setMediaError(msg);
      stopNode();
    } finally {
      setStarting(false);
    }
  }, [acquireWakeLock, facingMode, startCameraStream, startMicStream, starting, stopNode, streaming]);

  const handleFlipCamera = useCallback(async () => {
    const nextFacing = facingMode === 'user' ? 'environment' : 'user';
    setFacingMode(nextFacing);
    if (streaming) {
      try {
        await startCameraStream(nextFacing);
      } catch (err) {
        setMediaError(err instanceof Error ? err.message : 'Unable to switch camera.');
      }
    }
  }, [facingMode, startCameraStream, streaming]);

  const handleToggleMic = useCallback(async () => {
    const next = !micEnabled;
    setMicEnabled(next);
    if (!streaming) return;
    if (!next) {
      if (micStreamRef.current) {
        micStreamRef.current.getTracks().forEach((t) => t.stop());
        micStreamRef.current = null;
      }
      if (audioCtxRef.current) {
        void audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
      }
      analyserRef.current = null;
      audioBufferRef.current = null;
    } else {
      await startMicStream();
    }
  }, [micEnabled, startMicStream, streaming]);

  const handleCalibrate = useCallback(() => {
    if (latestRawEdgeRef.current > 2) {
      baselineEdgeRef.current = latestRawEdgeRef.current;
      trackerRef.current?.resetFacialBaseline(latestRawEdgeRef.current);
      smoothedGrimaceRef.current = 0.1;
      sustainedDurationRef.current = 0;
      setIsCalibrated(true);
    }
  }, []);

  // Re-acquire Wake Lock if screen returns to foreground while streaming
  useEffect(() => {
    if (!streaming) return;
    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        void acquireWakeLock();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, [acquireWakeLock, streaming]);

  // WebSocket sender lifecycle + auto-reconnect while streaming
  useEffect(() => {
    if (!streaming || typeof WebSocket === 'undefined') return;

    let disposed = false;
    let reconnectTimer: number | null = null;

    const connectSender = () => {
      if (disposed) return;
      setWsStatus('connecting');
      const query = new URLSearchParams({
        role: 'sender',
        bedId: config.bedId || 'BED-04',
        sourceKind: 'remote-mobile',
        label: deviceLabel.trim() || `Mobile Cam (${config.bedId || 'BED-04'})`,
        feedId: nodeFeedIdRef.current,
      });

      const targetUrl = wsUrl(
        `/ws/feed?${query.toString()}`,
        config.serverUrl,
        config.pairToken
      );

      let ws: WebSocket;
      try {
        ws = new WebSocket(targetUrl);
      } catch (err) {
        setWsStatus('error');
        setWsError(err instanceof Error ? err.message : 'Unable to open sender WebSocket.');
        return;
      }

      wsRef.current = ws;

      ws.onopen = () => {
        if (disposed) return;
        setWsStatus('connected');
        setWsError(null);
      };

      ws.onmessage = (event) => {
        if (disposed || typeof event.data !== 'string') return;
        try {
          const msg = JSON.parse(event.data) as { type?: string; error?: string };
          if (msg.type === 'error' && msg.error) {
            setWsError(msg.error);
          }
        } catch {
          // Ignore malformed control packet
        }
      };

      ws.onerror = () => {
        if (disposed) return;
        setWsStatus('error');
        setWsError('Failed to connect to Vigile server. Check Server URL & Pairing Token.');
      };

      ws.onclose = (ev) => {
        if (wsRef.current === ws) {
          wsRef.current = null;
        }
        if (disposed) return;
        setWsStatus(ev.code === 1008 ? 'error' : 'disconnected');
        reconnectTimer = window.setTimeout(connectSender, 2500);
      };
    };

    connectSender();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // Ignore
        }
        wsRef.current = null;
      }
      setWsStatus('disconnected');
    };
  }, [streaming, config.serverUrl, config.pairToken, config.bedId, deviceLabel]);

  // Local CV/Audio loop (~2Hz telemetry) + compressed JPEG frame capture (~4.5 FPS)
  useEffect(() => {
    if (!streaming) return;

    let lastTelemetryAt = 0;
    let lastFrameAt = 0;

    const timer = window.setInterval(() => {
      const now = performance.now();
      const video = videoRef.current;

      const tracker = trackerRef.current!;

      // 1. CV motion & grimace extraction on 96x72 grayscale
      if (video && video.readyState >= 2 && processCanvasRef.current) {
        const pCtx = processCanvasRef.current.getContext('2d', { willReadFrequently: true });
        if (pCtx) {
          pCtx.drawImage(video, 0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
          const imgData = pCtx.getImageData(0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
          const gray = extractGrayscale(imgData.data, PROCESS_WIDTH * PROCESS_HEIGHT);
          const currentThresholds = tracker.getThresholds();
          const vision = computeFrameMotionAndGrimace(
            prevGrayRef.current,
            gray,
            PROCESS_WIDTH,
            PROCESS_HEIGHT,
            currentThresholds.avgFacialEdgeEnergy ?? baselineEdgeRef.current
          );
          prevGrayRef.current = gray;
          latestRawEdgeRef.current = vision.rawEdgeEnergy;

          if (baselineEdgeRef.current === null && vision.rawEdgeEnergy > 3) {
            baselineEdgeRef.current = vision.rawEdgeEnergy;
            tracker.resetFacialBaseline(vision.rawEdgeEnergy);
            setIsCalibrated(true);
          }

          tracker.updateVision(vision.movementVelocity, vision.rawEdgeEnergy, vision.grimaceScore);
          const adaptedMovement = tracker.adjustMovement(vision.movementVelocity);

          smoothedMovementRef.current =
            smoothedMovementRef.current * 0.55 + adaptedMovement * 0.45;
          smoothedGrimaceRef.current =
            smoothedGrimaceRef.current * 0.65 + vision.grimaceScore * 0.35;
          latestMotionBandsRef.current = vision.motionBands;
        }
      }

      // 2. Capture & send compressed 320x240 JPEG frame (~4.5 FPS)
      if (
        now - lastFrameAt >= FRAME_INTERVAL_MS &&
        video &&
        video.readyState >= 2 &&
        jpegCanvasRef.current &&
        wsRef.current?.readyState === WebSocket.OPEN &&
        wsRef.current.bufferedAmount < MAX_WS_BUFFERED_BYTES
      ) {
        lastFrameAt = now;
        const jCtx = jpegCanvasRef.current.getContext('2d');
        if (jCtx) {
          jCtx.drawImage(video, 0, 0, STREAM_JPEG_WIDTH, STREAM_JPEG_HEIGHT);
          const dataUrl = jpegCanvasRef.current.toDataURL('image/jpeg', STREAM_JPEG_QUALITY);
          const commaIdx = dataUrl.indexOf(',');
          const jpegBase64 = commaIdx !== -1 ? dataUrl.slice(commaIdx + 1) : dataUrl;

          try {
            wsRef.current.send(
              JSON.stringify({
                type: 'frame',
                bedId: config.bedId || 'BED-04',
                sourceKind: 'remote-mobile',
                label: deviceLabel,
                jpegBase64,
                width: STREAM_JPEG_WIDTH,
                height: STREAM_JPEG_HEIGHT,
                ts: Date.now(),
              })
            );
            setFramesSent((c) => c + 1);
          } catch {
            // Ignore transient WS send failures
          }
        }
      }

      // 3. Process microphone buffer
      if (micEnabledRef.current && analyserRef.current && audioBufferRef.current && audioCtxRef.current) {
        analyserRef.current.getFloatTimeDomainData(audioBufferRef.current);
        const audioThresholds = tracker.getThresholds();
        const audioMetrics = detectPitchAutocorrelation(
          audioBufferRef.current,
          audioCtxRef.current.sampleRate,
          { noiseFloorRms: audioThresholds.audioRmsFloor }
        );
        tracker.updateAudio(audioMetrics.rms, audioMetrics.isVocalizing);
        latestMicRmsRef.current = audioMetrics.rms;

        const buf = audioBufferRef.current;
        const step = Math.floor(buf.length / 48);
        const wave: number[] = [];
        for (let i = 0; i < 48; i++) {
          wave.push(Number((buf[i * step] || 0).toFixed(4)));
        }
        latestWaveformRef.current = wave;

        if (audioMetrics.isVocalizing) {
          smoothedPitchRef.current = smoothedPitchRef.current * 0.45 + audioMetrics.pitchHz * 0.55;
        } else {
          smoothedPitchRef.current = Math.max(0, smoothedPitchRef.current * 0.72);
        }
      } else {
        latestMicRmsRef.current = 0;
        latestWaveformRef.current = Array(48).fill(0);
        smoothedPitchRef.current = 105;
      }

      // 4. Emit 2Hz EdgeSignalPayload locally + over WebSocket
      if (now - lastTelemetryAt >= TELEMETRY_INTERVAL_MS) {
        const dtSec = lastTelemetryAt === 0 ? 0.5 : (now - lastTelemetryAt) / 1000;
        lastTelemetryAt = now;

        const grimace = Number(smoothedGrimaceRef.current.toFixed(2));
        const movement = Number(smoothedMovementRef.current.toFixed(2));
        const pitch = micEnabledRef.current ? Math.round(smoothedPitchRef.current) : 105;
        const liveThresholds = tracker.getThresholds();

        sustainedDurationRef.current = updateSustainedDuration(
          sustainedDurationRef.current,
          {
            grimace_score: grimace,
            movement_velocity: movement,
            audio_pitch_hz: pitch,
          },
          dtSec,
          liveThresholds
        );

        const payload: EdgeSignalPayload = {
          grimace_score: grimace,
          movement_velocity: movement,
          audio_pitch_hz: pitch,
          duration_sec: sustainedDurationRef.current,
        };

        const classification = classifyEdgeSignal(payload, liveThresholds);
        setLiveSignal(payload);
        setLiveTier(classification.tier);
        setLiveDiscomfort(classification.discomfortIndex);

        if (
          wsRef.current?.readyState === WebSocket.OPEN &&
          wsRef.current.bufferedAmount < MAX_WS_BUFFERED_BYTES
        ) {
          try {
            wsRef.current.send(
              JSON.stringify({
                type: 'telemetry',
                bedId: config.bedId || 'BED-04',
                sourceKind: 'remote-mobile',
                label: deviceLabel,
                payload,
                motionBands: latestMotionBandsRef.current,
                waveform: latestWaveformRef.current,
                micRms: latestMicRmsRef.current,
                ts: Date.now(),
              })
            );
          } catch {
            // Ignore transient WS errors
          }
        }
      }
    }, 100);

    return () => window.clearInterval(timer);
  }, [streaming, config.bedId, deviceLabel]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopNode();
    };
  }, [stopNode]);

  const handleParsePairingLink = () => {
    const raw = pairingInput.trim();
    if (!raw) return;
    try {
      const parsed = new URL(raw.startsWith('?') ? `http://placeholder${raw}` : raw);
      const qServer = parsed.searchParams.get('server');
      const qToken = parsed.searchParams.get('token');
      const qBed = parsed.searchParams.get('bedId') ?? parsed.searchParams.get('bed');

      const nextServer = qServer || (parsed.origin !== 'http://placeholder' ? parsed.origin : '');
      const nextToken = qToken || draftToken;
      const nextBed = qBed || draftBedId;

      if (nextServer) setDraftServerUrl(nextServer);
      if (qToken) setDraftToken(qToken);
      if (qBed) setDraftBedId(qBed);

      onUpdateConfig({
        serverUrl: nextServer,
        pairToken: nextToken,
        bedId: nextBed,
      });
      setPairingInput('');
    } catch {
      setWsError('Invalid pairing link format. Paste the full URL from the Monitor QR tab.');
    }
  };

  const handleTestServer = async () => {
    setTestingConn(true);
    const res = await testServerConnection(draftServerUrl, draftToken);
    setConnCheck(res);
    setTestingConn(false);
  };

  const handleSaveSettings = () => {
    onUpdateConfig({
      serverUrl: draftServerUrl,
      pairToken: draftToken,
      bedId: draftBedId,
    });
    setConnCheck(null);
    setSettingsOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#F8F9FC] text-[#111827]">
      {/* Mobile-First Header */}
      <header className="border-b border-[#E5E8EF] bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-2xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-indigo-200 bg-gradient-to-br from-indigo-50 via-sky-50 to-fuchsia-50 font-mono text-xs font-bold text-indigo-700">
              NP
            </div>
            <div>
              <h1 className="text-sm font-semibold text-slate-900 sm:text-base">
                Patient Camera Node
              </h1>
              <div className="flex items-center gap-1.5 font-mono text-[11px] text-slate-500">
                <span>{config.bedId || 'BED-04'}</span>
                <span aria-hidden="true">·</span>
                <span
                  className={
                    wsStatus === 'connected'
                      ? 'font-semibold text-emerald-700'
                      : wsStatus === 'connecting'
                        ? 'font-semibold text-amber-700'
                        : wsStatus === 'error'
                          ? 'font-semibold text-red-600'
                          : 'text-slate-500'
                  }
                >
                  {wsStatus === 'connected'
                    ? 'STREAMING LIVE'
                    : wsStatus === 'connecting'
                      ? 'CONNECTING'
                      : wsStatus === 'error'
                        ? 'AUTH / CONN ERROR'
                        : 'STANDBY'}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSettingsOpen((prev) => !prev)}
              aria-expanded={settingsOpen}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:border-indigo-300"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Pairing</span>
            </button>
            <button
              type="button"
              onClick={() => {
                stopNode();
                onSwitchToMonitor();
              }}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
            >
              <Monitor className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Monitor View</span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-2xl space-y-4 px-4 py-4 pb-8">
        {/* Native APK notice if serverUrl isn't configured yet */}
        {isNative && !config.serverUrl && (
          <div className="flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900">
            <Server className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
            <div>
              <p className="font-semibold">Remote Server Required on Mobile App</p>
              <p className="mt-0.5 text-amber-800">
                Enter your Caregiver Desktop LAN URL (<code className="font-mono">http://192.168.x.x:3000</code>) or Cloudflare Tunnel URL below before starting the camera node.
              </p>
            </div>
          </div>
        )}

        {/* Pairing & Server Config Accordion */}
        {settingsOpen && (
          <section className="space-y-3 rounded-2xl border border-[#E5E8EF] bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold tracking-wide text-slate-800 uppercase">
                Server &amp; Pairing Settings
              </h2>
              <span className="font-mono text-[11px] text-slate-400">
                {config.serverUrl ? 'REMOTE TARGET' : 'SAME ORIGIN'}
              </span>
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={pairingInput}
                onChange={(e) => setPairingInput(e.target.value)}
                placeholder="Paste QR pairing URL (https://.../?mode=camera&server=...&token=...)"
                className="min-w-0 flex-1 rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
              />
              <button
                type="button"
                onClick={handleParsePairingLink}
                className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:border-indigo-300"
              >
                <Link2 className="h-3.5 w-3.5" />
                <span>Apply</span>
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="block text-[11px] font-medium text-slate-600">
                  Server URL (blank = current host)
                </label>
                <input
                  type="text"
                  value={draftServerUrl}
                  onChange={(e) => setDraftServerUrl(e.target.value)}
                  placeholder="https://...trycloudflare.com or http://192.168.1.42:3000"
                  className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Pairing Token</label>
                <input
                  type="text"
                  value={draftToken}
                  onChange={(e) => setDraftToken(e.target.value)}
                  placeholder="8-char token"
                  className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600">Bed ID</label>
                <input
                  type="text"
                  value={draftBedId}
                  onChange={(e) => setDraftBedId(e.target.value)}
                  placeholder="BED-04"
                  className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 font-mono text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="block text-[11px] font-medium text-slate-600">Camera Label</label>
                <input
                  type="text"
                  value={deviceLabel}
                  onChange={(e) => setDeviceLabel(e.target.value)}
                  placeholder="Bedside Phone · Room 04"
                  className="mt-1 w-full rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] px-3 py-2 text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                />
              </div>
            </div>

            {connCheck && (
              <div
                className={`rounded-xl border px-3 py-2 text-xs ${
                  connCheck.ok
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-red-200 bg-red-50 text-red-700'
                }`}
              >
                {connCheck.ok
                  ? `Connected to ${connCheck.url} (${connCheck.latencyMs}ms)`
                  : `Failed (${connCheck.url}): ${connCheck.error}`}
              </div>
            )}

            <div className="flex flex-wrap justify-end gap-2">
              <button
                type="button"
                onClick={() => void handleTestServer()}
                disabled={testingConn}
                className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-700"
              >
                {testingConn && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Test Health</span>
              </button>
              <button
                type="button"
                onClick={handleSaveSettings}
                className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white"
              >
                <Check className="h-3.5 w-3.5" />
                <span>Save Config</span>
              </button>
            </div>
          </section>
        )}

        {/* Video Preview Stage Card */}
        <section className="overflow-hidden rounded-2xl border border-[#E5E8EF] bg-white p-4">
          <div className="relative flex h-64 w-full items-center justify-center overflow-hidden rounded-xl border border-[#ECEFF5] bg-[#F7F8FC] sm:h-80">
            <video
              ref={videoRef}
              muted
              playsInline
              className={`h-full w-full object-cover transition-all ${
                streaming ? 'opacity-100' : 'hidden'
              } ${facingMode === 'user' ? '-scale-x-100' : ''} ${
                privacyBlur ? 'scale-105 blur-md' : ''
              }`}
            />

            {streaming ? (
              <>
                <div
                  className="pointer-events-none absolute inset-0 flex items-center justify-center"
                  aria-hidden="true"
                >
                  <div className="h-[62%] w-[48%] rounded-xl border border-indigo-400/80 shadow-[0_0_0_1px_rgba(255,255,255,0.45)]" />
                </div>

                <div className="absolute top-2.5 left-2.5 flex flex-wrap items-center gap-1.5">
                  <span className="rounded-md bg-slate-900/75 px-2 py-0.5 font-mono text-[10px] font-medium text-white backdrop-blur-xs">
                    ON-DEVICE CV · {isCalibrated ? 'CALIBRATED' : 'LOCKING'}
                  </span>
                  <span className="rounded-md bg-indigo-600/85 px-2 py-0.5 font-mono text-[10px] font-medium text-white">
                    {framesSent} FRAMES SENT
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => setPrivacyBlur((p) => !p)}
                  aria-label={privacyBlur ? 'Disable privacy blur' : 'Enable privacy blur'}
                  className="absolute top-2.5 right-2.5 inline-flex h-9 w-9 items-center justify-center rounded-xl bg-white/90 text-slate-700 shadow-xs hover:bg-white"
                >
                  {privacyBlur ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>

                <div className="absolute bottom-2.5 left-2.5 flex items-center gap-2 rounded-lg bg-white/90 px-2.5 py-1 font-mono text-[10px] text-slate-700 shadow-xs">
                  <Shield className="h-3 w-3 text-emerald-600" aria-hidden="true" />
                  <span>{wakeLockActive ? 'Screen Wake Lock ON' : 'Keep Screen Awake'}</span>
                </div>
              </>
            ) : (
              <div className="flex flex-col items-center px-6 text-center">
                <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-indigo-200 bg-indigo-50 text-indigo-600">
                  <Camera className="h-7 w-7" aria-hidden="true" />
                </div>
                <p className="mt-3 text-sm font-semibold text-slate-800">
                  Bedside Camera Node Standby
                </p>
                <p className="mt-1 max-w-xs text-xs text-slate-500">
                  Computes facial grimace, movement flux &amp; vocal pitch locally and streams compressed frames to Caregiver Monitor.
                </p>
              </div>
            )}
          </div>

          {/* Primary Touch Controls */}
          <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <button
              type="button"
              onClick={() => (streaming ? stopNode() : void startNode())}
              disabled={starting}
              className={`col-span-2 inline-flex min-h-[46px] items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition-colors sm:col-span-2 ${
                streaming
                  ? 'border border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100'
                  : 'bg-slate-900 text-white hover:bg-slate-800'
              }`}
            >
              {starting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Radio className="h-4 w-4" />
              )}
              <span>{streaming ? 'Stop Camera Node' : 'Start Camera Node'}</span>
            </button>

            <button
              type="button"
              onClick={() => void handleFlipCamera()}
              className="inline-flex min-h-[46px] items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:border-indigo-300"
            >
              <FlipHorizontal2 className="h-4 w-4" aria-hidden="true" />
              <span>{facingMode === 'user' ? 'Front Cam' : 'Rear Cam'}</span>
            </button>

            <button
              type="button"
              onClick={() => void handleToggleMic()}
              className={`inline-flex min-h-[46px] items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold ${
                micEnabled
                  ? 'border-indigo-200 bg-indigo-50 text-indigo-700'
                  : 'border-slate-200 bg-slate-50 text-slate-500'
              }`}
            >
              {micEnabled ? <Mic className="h-4 w-4" /> : <MicOff className="h-4 w-4" />}
              <span>{micEnabled ? 'Mic ON' : 'Mic OFF'}</span>
            </button>
          </div>

          {streaming && (
            <div className="mt-2.5 flex justify-end">
              <button
                type="button"
                onClick={handleCalibrate}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-[#FAFBFD] px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-indigo-300"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Calibrate Calm Baseline</span>
              </button>
            </div>
          )}

          {(mediaError || wsError) && (
            <div
              role="alert"
              className="mt-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-800"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{mediaError || wsError}</span>
            </div>
          )}
        </section>

        {/* Live Telemetry Summary Badges */}
        <section className="rounded-2xl border border-[#E5E8EF] bg-white p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Wifi className="h-4 w-4 text-indigo-600" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-slate-900">On-Device Edge Telemetry</h2>
            </div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-xs text-slate-500 tabular-nums">
                Index <strong className="text-slate-900">{liveDiscomfort}</strong>/100
              </span>
              <span
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-bold ${TIER_BADGE[liveTier]}`}
              >
                {liveTier}
              </span>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <div className="rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3">
              <div className="font-mono text-[10px] text-slate-500">FACE grimace</div>
              <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums">
                {liveSignal.grimace_score.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3">
              <div className="font-mono text-[10px] text-slate-500">MOVEMENT vel</div>
              <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums">
                {liveSignal.movement_velocity.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3">
              <div className="font-mono text-[10px] text-slate-500">VOCAL pitch</div>
              <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums">
                {liveSignal.audio_pitch_hz} Hz
              </div>
            </div>
            <div className="rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3">
              <div className="font-mono text-[10px] text-slate-500">DURATION</div>
              <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums">
                {liveSignal.duration_sec}s
              </div>
            </div>
          </div>

          <p className="mt-3 text-[11px] text-slate-500">
            4-tier PAINAD classification, Gemini second opinion, and emergency voice alerts run automatically on the connected Caregiver Monitor.
          </p>
        </section>
      </main>
    </div>
  );
}
