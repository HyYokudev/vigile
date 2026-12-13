import { Radio, Volume2, VolumeX } from 'lucide-react';
import type { TriageTier } from '../types/telemetry';

interface MonitorHeaderProps {
  bedId: string;
  currentTier: TriageTier;
  edgeStreamConnected: boolean;
  sensorsActive: boolean;
  voiceEnabled: boolean;
  onToggleVoice: () => void;
  onToggleSensors: () => void;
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

export function MonitorHeader({
  bedId,
  currentTier,
  edgeStreamConnected,
  sensorsActive,
  voiceEnabled,
  onToggleVoice,
  onToggleSensors,
  clockText,
}: MonitorHeaderProps) {
  const tierMeta = TIER_STYLES[currentTier];

  return (
    <header className="border-b border-[#E6E9F0] bg-white/95 backdrop-blur-xs">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
        {/* Zone 1: Patient Bed Identifier */}
        <div className="flex min-w-0 items-center gap-3.5">
          <div
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-indigo-200/80 bg-gradient-to-br from-indigo-50 via-sky-50 to-fuchsia-50 font-mono text-sm font-bold text-indigo-700"
            aria-hidden="true"
          >
            NP
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold tracking-tight text-slate-900 sm:text-lg">
              {bedId}
            </h1>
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
              sensorsActive
                ? 'Live camera and microphone sensors active'
                : edgeStreamConnected
                  ? 'Live monitoring stream connected'
                  : 'Live monitoring active'
            }
          >
            <span
              className="inline-block h-2 w-2 rounded-full bg-emerald-500"
              aria-hidden="true"
            />
            <span>
              {sensorsActive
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

        {/* Zone 3: Sensor & Voice Controls */}
        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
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
