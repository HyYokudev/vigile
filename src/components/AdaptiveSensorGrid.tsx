import { useEffect, useRef } from 'react';
import {
  Camera,
  CameraOff,
  Eye,
  EyeOff,
  Loader2,
  Mic,
  MicOff,
  Monitor,
  RefreshCw,
  Video,
  AlertCircle,
} from 'lucide-react';
import { classifyAudioPitch, CLINICAL_THRESHOLDS } from '../services/triageService';
import type { LiveSensorsState } from '../hooks/useLiveSensors';
import type { EdgeSignalPayload, FeedSourceInfo, FeedSourceKind, TriageTier } from '../types/telemetry';

interface AdaptiveSensorGridProps {
  signal: EdgeSignalPayload;
  discomfortIndex: number;
  tier: TriageTier;
  classifierSource?: 'local-rules-v1' | 'adaption-api';
  lastUpdatedLabel: string;
  sensors: LiveSensorsState;
  feedSourceMode: 'local' | 'remote';
  activeFeed: FeedSourceInfo | null;
  remoteFrameDataUrl: string | null;
  remoteMotionBands: number[];
  remoteWaveform: number[];
  remoteMicRms: number;
  onOpenFeedModal: (tab?: 'cctv' | 'connect' | 'server') => void;
  onSwitchToLocal: () => void;
  visionEnabled?: boolean;
  onToggleVision?: () => void;
}

function faceLine(sensors: LiveSensorsState): string {
  const f = sensors.faceStatus;
  if (!(f.source === 'landmarks' || f.landmarkerReady)) {
    return `ON-DEVICE CV · ${sensors.isCalibrated ? 'CALIBRATED' : 'LOCKING'} (BASIC)`;
  }
  if (f.grimace === null) return 'FACE · LOOK AT CAMERA';
  if (!f.reliable) return 'FACE · HEAD TURNED (HOLDING)';
  if (f.speaking) {
    return `FACE · SPEAKING · ${f.neutralSource === 'personal' ? 'OWN NEUTRAL' : 'AVERAGE NEUTRAL'}`;
  }
  const units = `${f.activeUnits} PAIN UNIT${f.activeUnits === 1 ? '' : 'S'}`;
  if (f.calibrating) return `FACE · ${units} · LEARNING NEUTRAL ${Math.round(f.calibrationProgress * 100)}%`;
  return `FACE · ${units} · ${f.neutralSource === 'personal' ? 'OWN NEUTRAL' : 'AVERAGE NEUTRAL'}`;
}

function lifeLine(sensors: LiveSensorsState): { text: string; tone: string } | null {
  const l = sensors.lifeStatus;
  const p = sensors.poseStatus;
  const posture = p.fallDetected ? ' · FALL DETECTED' : p.posture === 'LYING' ? ' · LYING' : '';
  if (l.phase === 'unresponsive') return { text: `NO RESPONSE TO CHECK${posture}`, tone: 'bg-red-600/90' };
  if (l.phase === 'checking') {
    return { text: `ASKING PATIENT TO RESPOND · ${Math.ceil(l.checkSecondsLeft ?? 0)}s${posture}`, tone: 'bg-amber-500/90' };
  }
  if (!l.personVisible) return p.fallDetected ? { text: 'FALL DETECTED · OUT OF VIEW', tone: 'bg-red-600/90' } : null;
  const last = l.lastSign ? l.lastSign.replace('-', ' ').toUpperCase() : 'WATCHING';
  return {
    text: `SIGNS OF LIFE · ${last} ${Math.round(l.secondsWithoutSign)}s AGO${posture}`,
    tone: p.fallDetected ? 'bg-red-600/90' : 'bg-slate-900/75',
  };
}

const SOURCE_KIND_BADGE: Record<FeedSourceKind, string> = {
  'local-sensors': 'LOCAL CAM',
  'remote-mobile': 'MOBILE CAM',
  'cctv-rtsp': 'CCTV RTSP',
  'cctv-http': 'CCTV HTTP',
  'cctv-hls': 'CCTV HLS',
  'edge-stream': 'EDGE STREAM',
};

function getScoreTone(value: number, warnAt: number, highAt: number, critAt?: number) {
  if (critAt !== undefined && value > critAt) {
    return {
      bar: 'bg-red-500',
      text: 'text-red-600',
      label: 'CRITICAL',
    };
  }
  if (value >= highAt) {
    return {
      bar: 'bg-orange-500',
      text: 'text-orange-600',
      label: 'HIGH',
    };
  }
  if (value >= warnAt) {
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-600',
      label: 'ELEVATED',
    };
  }
  return {
    bar: 'bg-emerald-500',
    text: 'text-emerald-600',
    label: 'BASELINE',
  };
}

function getTierTextColor(tier: TriageTier): string {
  switch (tier) {
    case 'CRITICAL':
      return 'text-red-600';
    case 'HIGH':
      return 'text-orange-600';
    case 'MEDIUM':
      return 'text-amber-600';
    default:
      return 'text-emerald-600';
  }
}

export function AdaptiveSensorGrid({
  signal,
  discomfortIndex,
  tier,
  classifierSource = 'local-rules-v1',
  lastUpdatedLabel,
  sensors,
  feedSourceMode,
  activeFeed,
  remoteFrameDataUrl,
  remoteMotionBands,
  remoteWaveform,
  remoteMicRms,
  onOpenFeedModal,
  onSwitchToLocal,
  visionEnabled = true,
  onToggleVision,
}: AdaptiveSensorGridProps) {
  const life = lifeLine(sensors);
  const vision = sensors.visionStatus;
  const videoPreviewRef = useRef<HTMLVideoElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const isRemote = feedSourceMode === 'remote';
  const hasRemoteMotion = isRemote && Boolean(activeFeed?.lastTelemetryAt || remoteFrameDataUrl);
  const hasRemoteAudio = isRemote && Boolean(activeFeed?.hasAudio && remoteMicRms > 0.001);
  const displayedBands = isRemote ? remoteMotionBands : sensors.motionBands;
  const displayedWaveform = isRemote ? remoteWaveform : sensors.waveform;
  const displayedMicRms = isRemote ? remoteMicRms : sensors.micRms;

  // Attach live camera MediaStream to the visible video preview
  useEffect(() => {
    const el = videoPreviewRef.current;
    if (!el) return;
    if (!isRemote && sensors.videoStream) {
      el.srcObject = sensors.videoStream;
      void el.play().catch(() => {});
    } else {
      el.srcObject = null;
    }
  }, [sensors.videoStream, isRemote]);

  // Draw crisp live microphone oscilloscope waveform (supports both local mic & remote audio stream)
  useEffect(() => {
    const canvas = waveformCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle clinical grid lines
    ctx.strokeStyle = '#E8ECF4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.moveTo(0, h * 0.25);
    ctx.lineTo(w, h * 0.25);
    ctx.moveTo(0, h * 0.75);
    ctx.lineTo(w, h * 0.75);
    ctx.stroke();

    const samples = displayedWaveform;
    const pitchInfo = classifyAudioPitch(signal.audio_pitch_hz);
    const strokeGradient = ctx.createLinearGradient(0, 0, w, 0);
    if (pitchInfo.level === 'ACUTE') {
      strokeGradient.addColorStop(0, '#DC2626');
      strokeGradient.addColorStop(1, '#F97316');
    } else if (pitchInfo.level === 'ANOMALY') {
      strokeGradient.addColorStop(0, '#EA580C');
      strokeGradient.addColorStop(1, '#F59E0B');
    } else if (pitchInfo.level === 'ELEVATED') {
      strokeGradient.addColorStop(0, '#D97706');
      strokeGradient.addColorStop(1, '#6366F1');
    } else {
      strokeGradient.addColorStop(0, '#6366F1');
      strokeGradient.addColorStop(0.55, '#0EA5E9');
      strokeGradient.addColorStop(1, '#A855F7');
    }

    ctx.strokeStyle = strokeGradient;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();

    const useLiveWave = (!isRemote && sensors.micActive) || hasRemoteAudio;
    const len = samples.length;
    for (let i = 0; i < len; i++) {
      const x = (i / Math.max(1, len - 1)) * w;
      const amp = useLiveWave
        ? Math.max(-0.9, Math.min(0.9, samples[i] * 3.8))
        : Math.sin((i / len) * Math.PI * (2 + signal.audio_pitch_hz / 95)) *
          Math.min(0.55, 0.06 + (signal.audio_pitch_hz / 550) * 0.48) *
          Math.sin((i / (len - 1)) * Math.PI);
      const y = h / 2 - amp * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [displayedWaveform, isRemote, sensors.micActive, hasRemoteAudio, signal.audio_pitch_hz]);

  const activeThresholds =
    !isRemote && (sensors.cameraActive || sensors.micActive)
      ? sensors.adaptiveThresholds
      : CLINICAL_THRESHOLDS;

  const isFaceSpeaking =
    (!isRemote && sensors.cameraActive && sensors.faceStatus.speaking) || signal.is_speaking === true;
  const faceTone = isFaceSpeaking
    ? {
        bar: 'bg-sky-500',
        text: 'text-sky-600',
        label: 'SPEAKING',
      }
    : getScoreTone(
        signal.grimace_score,
        activeThresholds.mediumGrimaceScore,
        activeThresholds.highGrimaceScore
      );

  const movementTone = getScoreTone(
    signal.movement_velocity,
    activeThresholds.mediumMovementVelocity,
    activeThresholds.highMovementVelocity,
    activeThresholds.criticalMovementVelocity
  );

  const pitchInfo = classifyAudioPitch(signal.audio_pitch_hz);
  const pitchBarColor =
    pitchInfo.level === 'ACUTE'
      ? 'bg-red-500'
      : pitchInfo.level === 'ANOMALY'
        ? 'bg-orange-500'
        : pitchInfo.level === 'ELEVATED'
          ? 'bg-amber-500'
          : 'bg-emerald-500';
  const pitchTextColor =
    pitchInfo.level === 'ACUTE'
      ? 'text-red-600'
      : pitchInfo.level === 'ANOMALY'
        ? 'text-orange-600'
        : pitchInfo.level === 'ELEVATED'
          ? 'text-amber-600'
          : 'text-emerald-600';

  const durationTone =
    signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec
      ? 'text-red-600'
      : signal.duration_sec >= CLINICAL_THRESHOLDS.highDurationSec
        ? 'text-orange-600'
        : signal.duration_sec >= CLINICAL_THRESHOLDS.mediumDurationSec
          ? 'text-amber-600'
          : 'text-emerald-600';

  const durationPct = Math.min(100, Math.round((signal.duration_sec / 20) * 100));
  const remoteSourceBadge = activeFeed
    ? SOURCE_KIND_BADGE[activeFeed.kind] || 'REMOTE FEED'
    : 'REMOTE FEED';

  return (
    <section aria-labelledby="adaptive-telemetry-heading" className="space-y-4">
      {/* Section Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2
            id="adaptive-telemetry-heading"
            className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl"
          >
            Adaptive Patient{' '}
            <span className="bg-gradient-to-r from-indigo-600 via-violet-600 to-sky-600 bg-clip-text text-transparent">
              Telemetry
            </span>
          </h2>
          <p className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-slate-500">
            <span>
              {isRemote
                ? `Remote camera & acoustic analysis (${activeFeed?.name || 'External stream'})`
                : 'On-device facial, kinetic, and vocal analysis'}{' '}
              · Last frame{' '}
              <span className="font-mono text-xs tabular-nums text-slate-700">
                {lastUpdatedLabel}
              </span>
            </span>
            <span
              data-testid="classifier-source-badge"
              className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                classifierSource === 'adaption-api'
                  ? 'border-indigo-200 bg-indigo-50 text-indigo-700'
                  : 'border-slate-200 bg-[#FAFBFD] text-slate-600'
              }`}
            >
              {classifierSource === 'adaption-api' ? 'Classifier: Adaption AI' : 'Classifier: Local Rules v1'}
            </span>
            {!isRemote && (sensors.cameraActive || sensors.micActive) && (
              <button
                type="button"
                data-testid="adaptive-thresholds-badge"
                onClick={sensors.relearnRoom}
                title="Learns this room's camera/motion noise, the mic noise floor and the patient's resting face, from calm moments only (never during an alert). Click to re-learn the room after moving the camera."
                className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                  sensors.adaptiveThresholds.calibrating
                    ? 'border-amber-200 bg-amber-50 text-amber-700'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-700'
                }`}
              >
                {sensors.adaptiveThresholds.calibrating
                  ? `LEARNING ROOM ${Math.round(sensors.adaptiveThresholds.calibrationProgress * 100)}%`
                  : `ADAPTIVE · room motion −${sensors.adaptiveThresholds.motionCompensation.toFixed(2)} · face ${
                      sensors.adaptiveThresholds.faceDriftPct === null
                        ? '–'
                        : `${sensors.adaptiveThresholds.faceDriftPct >= 0 ? '+' : ''}${sensors.adaptiveThresholds.faceDriftPct.toFixed(0)}%`
                    } · mic gate ${(sensors.adaptiveThresholds.audioRmsFloor * 100).toFixed(1)}%`}
              </button>
            )}
          </p>
        </div>

        <div className="flex items-baseline gap-2 rounded-xl border border-[#E5E8EF] bg-white px-4 py-2">
          <span className="text-xs font-medium text-slate-500">Composite Discomfort</span>
          <span
            data-testid="composite-discomfort-index"
            className={`font-mono text-2xl font-bold tabular-nums ${getTierTextColor(tier)}`}
          >
            {discomfortIndex}
          </span>
          <span className="font-mono text-xs text-slate-400">/100</span>
        </div>
      </div>

      {/* 3-Column Luminous Porcelain Cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {/* CARD 1: FACIAL EXPRESSION + LOCAL OR REMOTE CAMERA FEED */}
        <article className="flex flex-col justify-between rounded-2xl border border-[#E5E8EF] bg-white p-5">
          <div>
            {/* Visual Camera Stage */}
            <div className="relative flex h-44 w-full items-center justify-center overflow-hidden rounded-xl border border-[#ECEFF5] bg-[#F7F8FC]">
              {isRemote ? (
                <>
                  {remoteFrameDataUrl ? (
                    <img
                      src={remoteFrameDataUrl}
                      alt={activeFeed?.name ? `Live feed from ${activeFeed.name}` : 'Remote patient camera feed'}
                      className={`h-full w-full object-cover transition-all ${
                        sensors.privacyBlur ? 'scale-105 blur-md' : ''
                      }`}
                    />
                  ) : (
                    <div className="flex flex-col items-center justify-center px-4 text-center">
                      <Loader2 className="h-6 w-6 animate-spin text-indigo-500" aria-hidden="true" />
                      <span className="mt-2 text-xs font-medium text-slate-600">
                        {activeFeed?.error
                          ? activeFeed.error
                          : `Waiting for ${activeFeed?.name || 'remote'} video frames...`}
                      </span>
                    </div>
                  )}

                  {/* Clinical Facial ROI Tracking Frame */}
                  <div
                    className="pointer-events-none absolute inset-0 flex items-center justify-center"
                    aria-hidden="true"
                  >
                    <div className="h-[62%] w-[46%] rounded-lg border border-indigo-400/80 shadow-[0_0_0_1px_rgba(255,255,255,0.45)]" />
                  </div>

                  <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5">
                    <span className="rounded-md bg-indigo-700/90 px-2 py-0.5 font-mono text-[10px] font-semibold text-white backdrop-blur-xs">
                      {remoteSourceBadge} · {activeFeed?.bedId || 'REMOTE'}
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={sensors.togglePrivacyBlur}
                    aria-label={sensors.privacyBlur ? 'Disable privacy blur' : 'Enable privacy blur'}
                    className="absolute top-2 right-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-white/90 text-slate-700 shadow-xs transition-colors hover:bg-white"
                  >
                    {sensors.privacyBlur ? (
                      <EyeOff className="h-4 w-4" aria-hidden="true" />
                    ) : (
                      <Eye className="h-4 w-4" aria-hidden="true" />
                    )}
                  </button>
                </>
              ) : sensors.cameraActive ? (
                <>
                  <video
                    ref={videoPreviewRef}
                    muted
                    playsInline
                    className={`h-full w-full object-cover transition-all ${
                      sensors.privacyBlur ? 'scale-105 blur-md' : ''
                    }`}
                  />
                  {/* Subtle Clinical Facial ROI Tracking Frame */}
                  <div
                    className="pointer-events-none absolute inset-0 flex items-center justify-center"
                    aria-hidden="true"
                  >
                    <div className="h-[62%] w-[46%] rounded-lg border border-indigo-400/80 shadow-[0_0_0_1px_rgba(255,255,255,0.45)]" />
                  </div>
                  <div
                    data-testid="face-monitor-status"
                    className="absolute top-2.5 left-2.5 rounded-md bg-slate-900/75 px-2 py-0.5 font-mono text-[10px] font-medium text-white backdrop-blur-xs"
                  >
                    {faceLine(sensors)}
                  </div>
                  <button
                    type="button"
                    onClick={sensors.togglePrivacyBlur}
                    aria-label={sensors.privacyBlur ? 'Disable privacy blur' : 'Enable privacy blur'}
                    className="absolute top-2 right-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-white/90 text-slate-700 shadow-xs transition-colors hover:bg-white"
                  >
                    {sensors.privacyBlur ? (
                      <EyeOff className="h-4 w-4" aria-hidden="true" />
                    ) : (
                      <Eye className="h-4 w-4" aria-hidden="true" />
                    )}
                  </button>
                  <div className="pointer-events-none absolute right-2.5 bottom-2.5 left-2.5 flex flex-col items-start gap-1">
                    {life && (
                      <div
                        data-testid="life-status"
                        className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-semibold text-white backdrop-blur-xs ${life.tone}`}
                      >
                        {life.text}
                      </div>
                    )}
                    <div className="pointer-events-auto flex max-w-full items-center gap-1.5">
                      <button
                        type="button"
                        data-testid="vision-toggle"
                        onClick={onToggleVision}
                        title={visionEnabled ? 'AI vision on: a small still frame goes to Gemini every 8 s. Click to turn off.' : 'AI vision off. Click to turn on.'}
                        className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-semibold text-white backdrop-blur-xs ${visionEnabled ? 'bg-indigo-600/85' : 'bg-slate-500/80'}`}
                      >
                        AI VISION {visionEnabled ? 'ON' : 'OFF'}
                      </button>
                      {visionEnabled && (
                        <div
                          data-testid="vision-status"
                          className="truncate rounded-md bg-slate-900/75 px-2 py-0.5 font-mono text-[10px] text-white backdrop-blur-xs"
                        >
                          {vision.latest
                            ? `${vision.latest.level.toUpperCase()} · ${vision.latest.summary} (${vision.latest.ageSec}s)`
                            : vision.pending
                              ? 'LOOKING…'
                              : vision.error
                                ? `UNAVAILABLE · ${vision.error.slice(0, 60)}`
                                : 'WAITING FOR A PERSON'}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                /* Sculptural Light Geometric Vision Illustration when camera is idle */
                <div className="flex flex-col items-center justify-center px-4 text-center">
                  <svg
                    viewBox="0 0 120 88"
                    className="h-20 w-28"
                    aria-hidden="true"
                  >
                    <defs>
                      <linearGradient id="prismFace" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stopColor="#6366F1" stopOpacity="0.22" />
                        <stop offset="50%" stopColor="#EC4899" stopOpacity="0.24" />
                        <stop offset="100%" stopColor="#0EA5E9" stopOpacity="0.24" />
                      </linearGradient>
                    </defs>
                    <rect
                      x="24"
                      y="10"
                      width="72"
                      height="68"
                      rx="14"
                      fill="url(#prismFace)"
                      stroke="#C7D2FE"
                      strokeWidth="1.25"
                    />
                    <path
                      d="M42 26 H34 V34 M78 26 H86 V34 M42 62 H34 V54 M78 62 H86 V54"
                      fill="none"
                      stroke="#4F46E5"
                      strokeWidth="1.75"
                      strokeLinecap="round"
                    />
                    <circle cx="50" cy="40" r="2.5" fill="#4F46E5" />
                    <circle cx="70" cy="40" r="2.5" fill="#4F46E5" />
                    <path
                      d="M50 53 Q60 59 70 53"
                      fill="none"
                      stroke="#6366F1"
                      strokeWidth="1.75"
                      strokeLinecap="round"
                    />
                  </svg>
                  <span className="mt-1 text-xs font-medium text-slate-500">
                    Camera standby · Private local or remote CV
                  </span>
                </div>
              )}
            </div>

            {/* Card Title & Actions */}
            <div className="mt-4 flex items-start justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-slate-900">Facial Expression</h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  {isRemote
                    ? `Viewing ${activeFeed?.name || 'remote camera feed'}`
                    : sensors.faceStatus.source === 'landmarks'
                      ? 'Pain units from 52 face landmarks (brow, eyes, nose, lip) vs this patient\'s relaxed face'
                      : 'Tracks brow furrow & grimace tension locally'}
                </p>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                {isRemote ? (
                  <>
                    <button
                      type="button"
                      onClick={() => onOpenFeedModal('cctv')}
                      className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 whitespace-nowrap"
                    >
                      <Video className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Switch Feed</span>
                    </button>
                    <button
                      type="button"
                      onClick={onSwitchToLocal}
                      title="Return to local browser camera"
                      aria-label="Return to local camera"
                      className="inline-flex h-[34px] w-8 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 hover:border-indigo-300 hover:text-indigo-700"
                    >
                      <Monitor className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </>
                ) : (
                  <>
                    {sensors.cameraActive && (
                      <button
                        type="button"
                        onClick={sensors.calibrateNeutralFace}
                        title="Re-learn this patient's relaxed face (3 s, asks the patient to relax)"
                        aria-label="Calibrate neutral face"
                        className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600 transition-colors hover:border-indigo-300 hover:text-indigo-700"
                      >
                        <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() =>
                        sensors.cameraActive ? sensors.stopCamera() : void sensors.startCamera()
                      }
                      disabled={sensors.cameraStarting}
                      className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
                        sensors.cameraActive
                          ? 'border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100'
                          : 'border-slate-200 bg-white text-slate-700 hover:border-indigo-300 hover:text-indigo-700'
                      }`}
                    >
                      {sensors.cameraActive ? (
                        <>
                          <CameraOff className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Stop</span>
                        </>
                      ) : (
                        <>
                          <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>{sensors.cameraStarting ? 'Starting...' : 'Enable Camera'}</span>
                        </>
                      )}
                    </button>
                  </>
                )}
              </div>
            </div>

            {!isRemote && sensors.cameraError && (
              <div
                role="alert"
                className="mt-2.5 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{sensors.cameraError}</span>
              </div>
            )}
          </div>

          {/* Inner Signal Sub-Card: FACE grimace_score */}
          <div className="mt-4 rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-baseline gap-1.5">
                <span className="text-xs font-semibold text-slate-900">FACE</span>
                <span className="font-mono text-[11px] text-slate-500">grimace_score</span>
              </div>
              <div className="flex items-baseline gap-1.5">
                <span className={`font-mono text-[11px] font-semibold ${faceTone.text}`}>
                  {faceTone.label}
                </span>
                <span
                  data-testid="signal-face-value"
                  className={`font-mono text-lg font-bold tabular-nums ${faceTone.text}`}
                >
                  {signal.grimace_score.toFixed(2)}
                </span>
                <span className="font-mono text-[11px] text-slate-400">/1.0</span>
              </div>
            </div>

            <div
              className="relative mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200/80"
              role="progressbar"
              aria-label="Face grimace score"
              aria-valuemin={0}
              aria-valuemax={1}
              aria-valuenow={signal.grimace_score}
            >
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-amber-500/60"
                style={{ left: `${Math.round(activeThresholds.mediumGrimaceScore * 100)}%` }}
                aria-hidden="true"
              />
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-orange-500/70"
                style={{ left: `${Math.round(activeThresholds.highGrimaceScore * 100)}%` }}
                aria-hidden="true"
              />
              <div
                className={`h-full rounded-full transition-all duration-300 ${faceTone.bar}`}
                style={{ width: `${Math.min(100, Math.max(0, signal.grimace_score * 100))}%` }}
              />
            </div>

            <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
              <span>0.00</span>
              <span>{activeThresholds.mediumGrimaceScore.toFixed(2)} Watch</span>
              <span>{activeThresholds.highGrimaceScore.toFixed(2)} High</span>
              <span>1.00</span>
            </div>
          </div>
        </article>

        {/* CARD 2: KINETIC MOVEMENT + ANOMALY DURATION */}
        <article className="flex flex-col justify-between rounded-2xl border border-[#E5E8EF] bg-white p-5">
          <div>
            {/* Visual Kinetic Motion Flux Stage */}
            <div className="relative flex h-44 w-full flex-col justify-between overflow-hidden rounded-xl border border-[#ECEFF5] bg-[#F7F8FC] p-4">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono font-medium text-slate-500">
                  OPTICAL MOTION SPECTRUM
                </span>
                <span className="font-mono text-slate-600 tabular-nums">
                  {isRemote ? 'REMOTE FLUX' : sensors.cameraActive ? 'LIVE FLUX' : 'TELEMETRY'}
                </span>
              </div>

              {/* 12-band real-time spatial kinetic activity bars */}
              <div
                className="flex h-20 items-end justify-between gap-1.5 px-1"
                aria-hidden="true"
              >
                {displayedBands.map((band, idx) => {
                  const useRealBands = (!isRemote && sensors.cameraActive) || hasRemoteMotion;
                  const displayVal = useRealBands
                    ? Math.max(0.08, band)
                    : Math.max(
                        0.08,
                        Math.min(
                          1,
                          signal.movement_velocity *
                            (0.65 + 0.35 * Math.sin(idx * 0.75 + signal.movement_velocity * 6))
                        )
                      );
                  const barTone =
                    signal.movement_velocity > activeThresholds.criticalMovementVelocity
                      ? 'from-red-500 to-orange-400'
                      : signal.movement_velocity >= activeThresholds.highMovementVelocity
                        ? 'from-orange-500 to-amber-400'
                        : signal.movement_velocity >= activeThresholds.mediumMovementVelocity
                          ? 'from-amber-500 to-indigo-400'
                          : 'from-indigo-400 via-sky-400 to-violet-400';

                  return (
                    <div
                      key={idx}
                      className="flex h-full flex-1 items-end"
                    >
                      <div
                        className={`w-full rounded-t-md bg-gradient-to-t transition-all duration-150 ${barTone}`}
                        style={{ height: `${Math.round(displayVal * 100)}%` }}
                      />
                    </div>
                  );
                })}
              </div>

              {/* Anomaly Duration Strip embedded cleanly in the Kinetic stage */}
              <div className="flex items-center justify-between gap-3 border-t border-slate-200/80 pt-2.5">
                <div className="flex items-baseline gap-1.5">
                  <span className="text-[11px] font-semibold text-slate-700">DURATION</span>
                  <span className="font-mono text-[10px] text-slate-400">duration_sec</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-200">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        signal.duration_sec >= 10
                          ? 'bg-red-500'
                          : signal.duration_sec >= 8
                            ? 'bg-orange-500'
                            : signal.duration_sec >= 5
                              ? 'bg-amber-500'
                              : 'bg-emerald-500'
                      }`}
                      style={{ width: `${durationPct}%` }}
                    />
                  </div>
                  <span
                    data-testid="signal-duration-value"
                    className={`font-mono text-sm font-bold tabular-nums ${durationTone}`}
                  >
                    {signal.duration_sec}s
                  </span>
                </div>
              </div>
            </div>

            <div className="mt-4">
              <h3 className="text-base font-semibold text-slate-900">Kinetic Movement</h3>
              <p className="mt-0.5 text-xs text-slate-500">
                Detects limb agitation and sustained distress duration (&ge;10s bypass gate)
              </p>
            </div>
          </div>

          {/* Inner Signal Sub-Card: MOVEMENT movement_velocity */}
          <div className="mt-4 rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-baseline gap-1.5">
                <span className="text-xs font-semibold text-slate-900">MOVEMENT</span>
                <span className="font-mono text-[11px] text-slate-500">movement_velocity</span>
              </div>
              <div className="flex items-baseline gap-1.5">
                <span className={`font-mono text-[11px] font-semibold ${movementTone.text}`}>
                  {movementTone.label}
                </span>
                <span
                  data-testid="signal-movement-value"
                  className={`font-mono text-lg font-bold tabular-nums ${movementTone.text}`}
                >
                  {signal.movement_velocity.toFixed(2)}
                </span>
                <span className="font-mono text-[11px] text-slate-400">/1.0</span>
              </div>
            </div>

            <div
              className="relative mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200/80"
              role="progressbar"
              aria-label="Movement velocity"
              aria-valuemin={0}
              aria-valuemax={1}
              aria-valuenow={signal.movement_velocity}
            >
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-orange-500/60"
                style={{ left: `${Math.round(activeThresholds.highMovementVelocity * 100)}%` }}
                aria-hidden="true"
              />
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-red-500/80"
                style={{ left: `${Math.round(activeThresholds.criticalMovementVelocity * 100)}%` }}
                aria-hidden="true"
              />
              <div
                className={`h-full rounded-full transition-all duration-300 ${movementTone.bar}`}
                style={{ width: `${Math.min(100, Math.max(0, signal.movement_velocity * 100))}%` }}
              />
            </div>

            <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
              <span>0.00</span>
              <span>{activeThresholds.highMovementVelocity.toFixed(2)} High</span>
              <span>{activeThresholds.criticalMovementVelocity.toFixed(2)} Critical</span>
              <span>1.00</span>
            </div>
          </div>
        </article>

        {/* CARD 3: ACOUSTIC VOCALIZATION + LOCAL OR REMOTE MICROPHONE FEED */}
        <article className="flex flex-col justify-between rounded-2xl border border-[#E5E8EF] bg-white p-5">
          <div>
            {/* Live Microphone Oscilloscope Stage */}
            <div className="relative flex h-44 w-full flex-col justify-between overflow-hidden rounded-xl border border-[#ECEFF5] bg-[#F7F8FC] p-3.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-mono font-medium text-slate-500">
                  {isRemote
                    ? 'REMOTE AUDIO MONITOR'
                    : sensors.micActive
                      ? 'LIVE MIC OSCILLOSCOPE'
                      : 'VOCAL PITCH MONITOR'}
                </span>
                <span className="font-mono text-slate-600 tabular-nums">
                  {isRemote
                    ? activeFeed?.hasAudio
                      ? `RMS ${(displayedMicRms * 100).toFixed(1)}%`
                      : 'VIDEO ONLY'
                    : sensors.micActive
                      ? `RMS ${(displayedMicRms * 100).toFixed(1)}%`
                      : 'MIC STANDBY'}
                </span>
              </div>

              <canvas
                ref={waveformCanvasRef}
                width={320}
                height={96}
                className="h-24 w-full"
                aria-label="Live acoustic waveform visualizer"
              />

              <div className="flex items-center justify-between font-mono text-[10px] text-slate-500">
                <span>Autocorrelation 80–950 Hz</span>
                <span data-testid="signal-sound-status" className={`font-semibold ${pitchTextColor}`}>
                  {pitchInfo.label}
                </span>
              </div>
            </div>

            <div className="mt-4 flex items-start justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-slate-900">Acoustic Vocalization</h3>
                <p className="mt-0.5 text-xs text-slate-500">
                  Real-time pitch anomaly detection for moans or cries
                </p>
              </div>
              {isRemote ? (
                <span className="inline-flex min-h-[34px] items-center rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-indigo-700 whitespace-nowrap shrink-0">
                  {activeFeed?.hasAudio ? 'Remote Audio' : 'Muted Stream'}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={() => (sensors.micActive ? sensors.stopMic() : void sensors.startMic())}
                  disabled={sensors.micStarting}
                  className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                    sensors.micActive
                      ? 'border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-indigo-300 hover:text-indigo-700'
                  }`}
                >
                  {sensors.micActive ? (
                    <>
                      <MicOff className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Stop</span>
                    </>
                  ) : (
                    <>
                      <Mic className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{sensors.micStarting ? 'Starting...' : 'Enable Mic'}</span>
                    </>
                  )}
                </button>
              )}
            </div>

            {!isRemote && sensors.micError && (
              <div
                role="alert"
                className="mt-2.5 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800"
              >
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{sensors.micError}</span>
              </div>
            )}
          </div>

          {/* Inner Signal Sub-Card: SOUND audio_pitch_hz */}
          <div className="mt-4 rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] p-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-baseline gap-1.5">
                <span className="text-xs font-semibold text-slate-900">SOUND</span>
                <span className="font-mono text-[11px] text-slate-500">audio_pitch_hz</span>
              </div>
              <div className="flex items-baseline gap-1.5">
                <span
                  data-testid="signal-sound-value"
                  className={`font-mono text-lg font-bold tabular-nums ${pitchTextColor}`}
                >
                  {signal.audio_pitch_hz}
                </span>
                <span className="font-mono text-[11px] text-slate-400">Hz</span>
              </div>
            </div>

            <div
              className="relative mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-200/80"
              role="progressbar"
              aria-label="Audio pitch in Hertz"
              aria-valuemin={0}
              aria-valuemax={550}
              aria-valuenow={Math.min(550, signal.audio_pitch_hz)}
            >
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-orange-500/60"
                style={{ left: '54.5%' }}
                aria-hidden="true"
              />
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-10 w-px bg-red-500/80"
                style={{ left: '72.7%' }}
                aria-hidden="true"
              />
              <div
                className={`h-full rounded-full transition-all duration-300 ${pitchBarColor}`}
                style={{ width: `${Math.round(pitchInfo.normalized * 100)}%` }}
              />
            </div>

            <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
              <span>0 Hz</span>
              <span>210 Hz</span>
              <span>300 Hz</span>
              <span>400+ Hz</span>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
}
