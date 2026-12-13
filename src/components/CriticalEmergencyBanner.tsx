import { AlertOctagon, BellOff, CheckCircle2 } from 'lucide-react';
import type { TriageAlert } from '../types/telemetry';

interface CriticalEmergencyBannerProps {
  alert: TriageAlert;
  alarmAudible: boolean;
  onSilenceAlarm: () => void;
  onAcknowledgeCritical: (alertId: string) => void;
}

export function CriticalEmergencyBanner({
  alert,
  alarmAudible,
  onSilenceAlarm,
  onAcknowledgeCritical,
}: CriticalEmergencyBannerProps) {
  return (
    <section
      role="alert"
      aria-live="assertive"
      data-testid="critical-emergency-banner"
      className="animate-critical-banner border-b-2 border-red-500 bg-red-900 text-white"
    >
      <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-start gap-3">
          <AlertOctagon className="mt-0.5 h-6 w-6 shrink-0 text-red-200" aria-hidden="true" />
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
              <span className="font-mono text-sm font-bold tracking-wider text-white">
                CRITICAL EMERGENCY · CLOUD BYPASS ACTIVE
              </span>
              <span aria-hidden="true" className="text-red-300">
                ·
              </span>
              <span className="font-mono text-xs text-red-100 tabular-nums">
                {alert.bedId}
              </span>
            </div>
            <p className="mt-1 text-sm font-medium text-red-50">
              Sustained severe agitation (movement{' '}
              <span className="font-mono font-bold tabular-nums">
                {alert.signal.movement_velocity.toFixed(2)}
              </span>
              ) and acute vocal pitch (
              <span className="font-mono font-bold tabular-nums">
                {alert.signal.audio_pitch_hz} Hz
              </span>
              ) for{' '}
              <span className="font-mono font-bold tabular-nums">
                {alert.signal.duration_sec}s
              </span>
              . Immediate bedside check required.
            </p>
            <p className="mt-0.5 text-xs text-red-200">
              {alert.geminiStatus === 'LOGGING_BACKGROUND'
                ? 'Background Gemini clinical handoff log in progress...'
                : alert.geminiStatus === 'COMPLETED' && alert.criticalLog
                  ? `Background log recorded (PAINAD ${alert.criticalLog.painadScore}/10): ${alert.criticalLog.immediateCaregiverSteps}`
                  : alert.geminiStatus === 'ERROR'
                    ? `Local alarm active. Background cloud log note: ${alert.geminiError}`
                    : 'Local emergency protocol active.'}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-2.5">
          {alarmAudible && (
            <button
              type="button"
              onClick={onSilenceAlarm}
              className="inline-flex min-h-[40px] items-center gap-2 rounded border border-red-200/60 bg-red-950/70 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-red-950 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
            >
              <BellOff className="h-4 w-4" aria-hidden="true" />
              <span>Silence Alarm</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => onAcknowledgeCritical(alert.id)}
            className="inline-flex min-h-[40px] items-center gap-2 rounded border border-white bg-white px-4 py-2 text-xs font-bold text-red-950 transition-colors hover:bg-red-50 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
          >
            <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
            <span>Acknowledge & Mark Checked</span>
          </button>
        </div>
      </div>
    </section>
  );
}
