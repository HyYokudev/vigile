import { Camera, Monitor, Radio, Server, Video, Volume2, VolumeX } from 'lucide-react';
import type { ServerConfig, TriageTier } from '../types/telemetry';

interface MonitorHeaderProps {
  bedId: string;
  currentTier: TriageTier;
  edgeStreamConnected: boolean;
  sensorsActive: boolean;
  voiceEnabled: boolean;
  appMode: ServerConfig['appMode'];
  feedSourceMode: 'local' | 'remote';
  activeFeedName: string | null;
  remoteFeedCount: number;
  remoteServerUrl: string;
  onToggleVoice: () => void;
  onToggleSensors: () => void;
  onSwitchMode: (mode: ServerConfig['appMode']) => void;
  onOpenFeedModal: (tab?: 'cctv' | 'connect' | 'server') => void;
  onSelectLocalSource: () => void;
  clockText: string;
}

const TIER_STYLES: Record<TriageTier, { text: string; border: string; bg: string; label: string }> = {
  LOW: {
    text: 'text-emerald-700',
    border: 'border-emerald-200',
    bg: 'bg-emerald-50',
    label: 'LOW · BASELINE',
  },
  MEDIUM: {
    text: 'text-amber-700',
    border: 'border-amber-200',
    bg: 'bg-amber-50',
    label: 'MEDIUM · VERIFYING',
  },
  HIGH: {
    text: 'text-orange-700',
    border: 'border-orange-200',
    bg: 'bg-orange-50',
    label: 'HIGH · CLEAR PAIN',
  },
  CRITICAL: {
    text: 'text-red-700',
    border: 'border-red-300',
    bg: 'bg-red-50',
    label: 'CRITICAL · EMERGENCY',
  },
};

function formatRemoteHost(rawUrl: string): string {
  try {
    return new URL(rawUrl).host;
  } catch {
    return rawUrl;
  }
}

export function MonitorHeader({
  bedId,
  currentTier,
  edgeStreamConnected,
  sensorsActive,
  voiceEnabled,
  appMode,
  feedSourceMode,
  activeFeedName,
  remoteFeedCount,
  remoteServerUrl,
  onToggleVoice,
  onToggleSensors,
  onSwitchMode,
  onOpenFeedModal,
  onSelectLocalSource,
  clockText,
}: MonitorHeaderProps) {
  const tierMeta = TIER_STYLES[currentTier];

  return (
    <header className="border-b border-[#E6E9F0] bg-white/95 backdrop-blur-xs">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
        {/* Zone 1: Patient Bed Identifier */}
        <div className="flex min-w-0 items-center gap-3.5">
          <div
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-indigo-200/80 bg-gradient-to-br from-indigo-50 via-sky-50 to-fuchsia-50 font-mono text-sm font-bold text-indigo-700"
            aria-hidden="true"
          >
            NP
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="truncate text-base font-semibold tracking-tight text-slate-900 sm:text-lg">
                {bedId}
              </h1>
              {remoteServerUrl && (
                <button
                  type="button"
                  onClick={() => onOpenFeedModal('server')}
                  title={`Connected to remote server ${remoteServerUrl}`}
                  className="inline-flex items-center gap-1 rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-700 hover:bg-sky-100"
                >
                  <Server className="h-3 w-3" aria-hidden="true" />
                  <span>{formatRemoteHost(remoteServerUrl)}</span>
                </button>
              )}
            </div>
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span>NeuroPulse Care</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums text-slate-600">{clockText}</span>
            </div>
          </div>
        </div>

        {/* Zone 2: Live Status & Current Triage Tier */}
        <div className="flex flex-wrap items-center gap-3">
          <div
            className="flex items-center gap-2 font-mono text-xs font-medium text-emerald-700 whitespace-nowrap"
            aria-label={
              feedSourceMode === 'remote'
                ? `Viewing remote feed ${activeFeedName || ''}`
                : sensorsActive
                  ? 'Live camera and microphone sensors active'
                  : edgeStreamConnected
                    ? 'Live monitoring stream connected'
                    : 'Live monitoring active'
            }
          >
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                feedSourceMode === 'remote' ? 'bg-indigo-500' : 'bg-emerald-500'
              }`}
              aria-hidden="true"
            />
            <span className={feedSourceMode === 'remote' ? 'text-indigo-700' : ''}>
              {feedSourceMode === 'remote'
                ? `REMOTE · ${activeFeedName || 'FEED'}`
                : sensorsActive
                  ? 'LIVE SENSORS'
                  : edgeStreamConnected
                    ? 'LIVE STREAM'
                    : 'LIVE MONITOR'}
            </span>
          </div>

          <span className="hidden h-4 w-px bg-slate-200 sm:inline-block" aria-hidden="true" />

          <div
            className={`rounded-lg border px-2.5 py-1 font-mono text-xs font-semibold tracking-wide whitespace-nowrap ${tierMeta.border} ${tierMeta.bg} ${tierMeta.text}`}
            data-testid="header-tier-readout"
          >
            {tierMeta.label}
          </div>
        </div>

        {/* Zone 3: Mode Switch, Remote/CCTV Feeds, Local Sensors & Voice Controls */}
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {/* Monitor vs Camera Node mode switch */}
          <div
            className="inline-flex items-center rounded-xl border border-[#E5E8EF] bg-[#F4F6FA] p-0.5"
            role="group"
            aria-label="Application mode"
          >
            <button
              type="button"
              onClick={() => onSwitchMode('monitor')}
              aria-pressed={appMode === 'monitor'}
              className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors whitespace-nowrap ${
                appMode === 'monitor'
                  ? 'bg-white text-slate-900 shadow-2xs'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <Monitor className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Monitor</span>
            </button>
            <button
              type="button"
              onClick={() => onSwitchMode('camera')}
              aria-pressed={appMode === 'camera'}
              className={`inline-flex min-h-[34px] items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors whitespace-nowrap ${
                appMode === 'camera'
                  ? 'bg-white text-indigo-700 shadow-2xs'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              <Camera className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Camera Node</span>
            </button>
          </div>

          {/* Remote & CCTV Feeds modal trigger */}
          <button
            type="button"
            onClick={() => onOpenFeedModal('cctv')}
            data-testid="open-feeds-modal-btn"
            className={`inline-flex min-h-[40px] items-center gap-2 rounded-xl border px-3 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500 ${
              feedSourceMode === 'remote'
                ? 'border-indigo-300 bg-indigo-50 text-indigo-800 hover:bg-indigo-100'
                : 'border-slate-200 bg-white text-slate-700 hover:border-indigo-300 hover:text-indigo-700'
            }`}
          >
            <Video className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
            <span>Remote &amp; CCTV</span>
            {remoteFeedCount > 0 && (
              <span className="rounded-md bg-indigo-600 px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                {remoteFeedCount}
              </span>
            )}
          </button>

          {feedSourceMode === 'remote' ? (
            <button
              type="button"
              onClick={onSelectLocalSource}
              className="inline-flex min-h-[40px] items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition-colors hover:border-indigo-300 hover:text-indigo-700 whitespace-nowrap shrink-0"
            >
              <Radio className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Use Local Cam</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onToggleSensors}
              className={`inline-flex min-h-[40px] items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500 ${
                sensorsActive
                  ? 'border-indigo-300 bg-indigo-50 text-indigo-800 hover:bg-indigo-100'
                  : 'border-slate-900 bg-slate-900 text-white hover:bg-slate-800'
              }`}
            >
              <Radio className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{sensorsActive ? 'Stop Live Feed' : 'Start Camera & Mic'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onToggleVoice}
            aria-pressed={voiceEnabled}
            className={`inline-flex min-h-[40px] items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500 ${
              voiceEnabled
                ? 'border-indigo-200 bg-white text-indigo-700 hover:bg-indigo-50/70'
                : 'border-slate-200 bg-slate-50 text-slate-500 hover:border-slate-300 hover:text-slate-700'
            }`}
          >
            {voiceEnabled ? (
              <Volume2 className="h-4 w-4 text-indigo-600" aria-hidden="true" />
            ) : (
              <VolumeX className="h-4 w-4 text-slate-400" aria-hidden="true" />
            )}
            <span>Voice Alerts: {voiceEnabled ? 'ON' : 'OFF'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
