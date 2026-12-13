import { useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Loader2,
  ShieldCheck,
  Volume2,
  AlertTriangle,
} from 'lucide-react';
import type { QuietLowLogEntry, TriageAlert, TriageTier } from '../types/telemetry';

interface AlertTriageFeedProps {
  alerts: TriageAlert[];
  quietLogs: QuietLowLogEntry[];
  onMarkChecked: (alertId: string) => void;
  onReplayVoice: (text: string) => void;
}

type FeedFilter = 'ALL' | 'UNCHECKED' | 'URGENT';

const TIER_META: Record<
  TriageTier,
  { badge: string; cardBorder: string; cardBg: string; label: string }
> = {
  LOW: {
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    cardBorder: 'border-[#E5E8EF]',
    cardBg: 'bg-[#FAFBFD]',
    label: 'LOW',
  },
  MEDIUM: {
    badge: 'bg-amber-50 text-amber-800 border-amber-200',
    cardBorder: 'border-amber-200/90',
    cardBg: 'bg-amber-50/30',
    label: 'MEDIUM',
  },
  HIGH: {
    badge: 'bg-orange-50 text-orange-800 border-orange-200',
    cardBorder: 'border-orange-200/90',
    cardBg: 'bg-orange-50/30',
    label: 'HIGH',
  },
  CRITICAL: {
    badge: 'bg-red-50 text-red-700 border-red-300',
    cardBorder: 'border-red-300',
    cardBg: 'bg-red-50/35',
    label: 'CRITICAL',
  },
};

function formatTime(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function formatVerdict(verdict: string): string {
  switch (verdict) {
    case 'ESCALATE_TO_CAREGIVER':
      return 'Escalate to Caregiver';
    case 'LIKELY_FALSE_POSITIVE':
      return 'Likely Transient Artifact';
    default:
      return 'Monitor Closely';
  }
}

export function AlertTriageFeed({
  alerts,
  quietLogs,
  onMarkChecked,
  onReplayVoice,
}: AlertTriageFeedProps) {
  const [filter, setFilter] = useState<FeedFilter>('ALL');
  const [showQuietLogs, setShowQuietLogs] = useState(false);

  const uncheckedCount = alerts.filter((a) => !a.checked).length;

  const filteredAlerts = alerts.filter((alert) => {
    if (filter === 'UNCHECKED') return !alert.checked;
    if (filter === 'URGENT') return alert.tier === 'HIGH' || alert.tier === 'CRITICAL';
    return true;
  });

  return (
    <section
      aria-labelledby="alert-feed-heading"
      className="flex h-full min-h-[380px] flex-col overflow-hidden rounded-2xl border border-[#E5E8EF] bg-white lg:absolute lg:inset-0"
    >
      {/* Feed Header & Filter Controls */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[#EEF0F5] px-5 py-4">
        <div>
          <h2 id="alert-feed-heading" className="text-base font-semibold text-slate-900">
            Alert &amp; Triage Feed
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            <span className="font-mono font-semibold tabular-nums text-slate-800">
              {uncheckedCount}
            </span>{' '}
            unchecked ·{' '}
            <span className="font-mono tabular-nums text-slate-600">{alerts.length}</span> total
            escalations
          </p>
        </div>

        <div
          className="flex items-center gap-1 rounded-xl border border-[#E6E9F0] bg-[#F5F7FB] p-1"
          role="group"
          aria-label="Filter alerts"
        >
          {(
            [
              { id: 'ALL', label: 'All' },
              { id: 'UNCHECKED', label: `Unchecked (${uncheckedCount})` },
              { id: 'URGENT', label: 'High / Critical' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilter(tab.id)}
              aria-pressed={filter === tab.id}
              className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-indigo-500 ${
                filter === tab.id
                  ? 'bg-white text-slate-900 shadow-2xs'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Scrollable Alert List */}
      <div
        className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4"
        data-testid="alert-feed-list"
      >
        {filteredAlerts.length === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-[#DCE1EC] bg-[#FAFBFD] px-6 py-10 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
              <ShieldCheck className="h-6 w-6" aria-hidden="true" />
            </div>
            <p className="mt-3 text-sm font-semibold text-slate-800">
              {alerts.length === 0
                ? 'Patient resting within normal baseline'
                : 'No alerts match this filter'}
            </p>
            <p className="mt-1 max-w-xs text-xs leading-relaxed text-slate-500">
              {alerts.length === 0
                ? 'Low-tier readings are logged quietly below to conserve compute and protect privacy. Start Camera & Mic or use the simulator below to test escalation.'
                : 'Switch back to All to inspect checked or medium-tier events.'}
            </p>
          </div>
        ) : (
          filteredAlerts.map((alert) => {
            const tierMeta = TIER_META[alert.tier];
            const timeLabel = formatTime(alert.timestamp);
            const voiceText =
              alert.highAlert?.voiceSummary || alert.criticalLog?.voiceSummary || '';

            return (
              <article
                key={alert.id}
                data-testid={`alert-card-${alert.tier.toLowerCase()}`}
                className={`rounded-xl border p-4 transition-colors ${
                  alert.checked
                    ? 'border-[#EAEDF3] bg-[#FAFBFD] opacity-80'
                    : `${tierMeta.cardBorder} ${tierMeta.cardBg}`
                }`}
              >
                {/* Row 1: Severity + Timestamp + Mark Checked */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-block rounded-md border px-2 py-0.5 font-mono text-[11px] font-bold tracking-wider ${tierMeta.badge}`}
                    >
                      {tierMeta.label}
                    </span>
                    <span className="font-mono text-xs text-slate-500 tabular-nums">
                      {timeLabel}
                    </span>
                    <span aria-hidden="true" className="text-slate-300">
                      ·
                    </span>
                    <span className="font-mono text-xs font-medium text-slate-700 tabular-nums">
                      Index {alert.discomfortIndex}/100
                    </span>
                  </div>

                  {alert.checked ? (
                    <span className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold text-emerald-700">
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      Checked {alert.checkedAt ? formatTime(alert.checkedAt) : ''}
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => onMarkChecked(alert.id)}
                      aria-label={`Mark ${alert.tier} alert at ${timeLabel} checked`}
                      className="inline-flex min-h-[34px] items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 transition-colors hover:border-emerald-300 hover:bg-emerald-50 hover:text-emerald-800 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-emerald-500"
                    >
                      <Check className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Mark Checked</span>
                    </button>
                  )}
                </div>

                {/* Exact Trigger Evidence */}
                {alert.triggeredSignals.length > 0 && (
                  <div className="mt-2.5 text-xs text-slate-600">
                    <span className="font-medium text-slate-500">Trigger evidence: </span>
                    <span className="font-mono text-slate-800">
                      {alert.triggeredSignals.join(' · ')}
                    </span>
                  </div>
                )}

                {/* TIER 2: MEDIUM — Gemini Verification State / Result */}
                {alert.tier === 'MEDIUM' && (
                  <div className="mt-3 border-t border-amber-200/70 pt-3">
                    {alert.geminiStatus === 'VERIFYING' && (
                      <div
                        className="flex items-center gap-2 text-xs font-medium text-amber-700"
                        data-testid="gemini-verifying-state"
                      >
                        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        <span>Verifying with Gemini...</span>
                      </div>
                    )}

                    {alert.geminiStatus === 'COMPLETED' && alert.mediumOpinion && (
                      <div className="space-y-1.5 text-xs">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-amber-800">
                            Gemini Second Opinion: {formatVerdict(alert.mediumOpinion.verdict)}
                          </span>
                          <span aria-hidden="true" className="text-slate-300">
                            ·
                          </span>
                          <span className="font-mono text-slate-500">
                            {alert.mediumOpinion.confidenceLabel}
                          </span>
                        </div>
                        <p className="leading-relaxed text-slate-700">
                          {alert.mediumOpinion.clinicalAssessment}
                        </p>
                        <p className="text-slate-600">
                          <span className="font-semibold text-slate-800">Observation check: </span>
                          {alert.mediumOpinion.recommendedObservation}
                        </p>
                      </div>
                    )}

                    {alert.geminiStatus === 'ERROR' && (
                      <div className="flex items-start gap-2 text-xs text-red-600">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{alert.geminiError}</span>
                      </div>
                    )}
                  </div>
                )}

                {/* TIER 3: HIGH — Structured PAINAD Clinical Alert + Voice Alert */}
                {alert.tier === 'HIGH' && (
                  <div className="mt-3 border-t border-orange-200/70 pt-3">
                    {alert.geminiStatus === 'VERIFYING' && (
                      <div className="flex items-center gap-2 text-xs font-medium text-orange-700">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        <span>Generating PAINAD clinical alert with Gemini...</span>
                      </div>
                    )}

                    {alert.geminiStatus === 'COMPLETED' && alert.highAlert && (
                      <div className="space-y-2.5 text-xs">
                        <div className="flex flex-wrap items-baseline justify-between gap-2">
                          <div className="font-semibold text-orange-800">
                            PAINAD Assessment: {alert.highAlert.severityLabel}
                          </div>
                          <div className="font-mono text-sm font-bold text-orange-700 tabular-nums">
                            {alert.highAlert.painadScore}/10
                          </div>
                        </div>

                        {alert.highAlert.triggerEvidence.length > 0 && (
                          <ul className="list-disc space-y-0.5 pl-4 text-slate-700">
                            {alert.highAlert.triggerEvidence.map((item, idx) => (
                              <li key={idx}>{item}</li>
                            ))}
                          </ul>
                        )}

                        <div className="rounded-lg border border-indigo-100 bg-white p-2.5 text-slate-700">
                          <span className="font-semibold text-indigo-700">
                            Suggested Non-Diagnostic First Check:{' '}
                          </span>
                          {alert.highAlert.suggestedFirstCheck}
                        </div>

                        {alert.highAlert.painadBreakdown && (
                          <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[11px] text-slate-500 tabular-nums">
                            <span>Breath {alert.highAlert.painadBreakdown.breathing}/2</span>
                            <span>
                              Vocal {alert.highAlert.painadBreakdown.negativeVocalization}/2
                            </span>
                            <span>Face {alert.highAlert.painadBreakdown.facialExpression}/2</span>
                            <span>Body {alert.highAlert.painadBreakdown.bodyLanguage}/2</span>
                            <span>Console {alert.highAlert.painadBreakdown.consolability}/2</span>
                          </div>
                        )}

                        {voiceText && (
                          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-500">
                            <span>
                              Voice alert:{' '}
                              <span className="font-mono font-medium text-slate-700">
                                {alert.voiceProvider === 'elevenlabs'
                                  ? 'ElevenLabs'
                                  : alert.voiceProvider === 'web-speech'
                                    ? 'Web Speech fallback'
                                    : alert.voiceProvider === 'muted'
                                      ? 'Muted'
                                      : 'Ready'}
                              </span>
                            </span>
                            <button
                              type="button"
                              onClick={() => onReplayVoice(voiceText)}
                              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-white px-2.5 py-1 text-xs font-semibold text-indigo-700 transition-colors hover:bg-indigo-50 whitespace-nowrap"
                            >
                              <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                              <span>Replay Voice</span>
                            </button>
                          </div>
                        )}
                      </div>
                    )}

                    {alert.geminiStatus === 'ERROR' && (
                      <div className="flex items-start gap-2 text-xs text-red-600">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{alert.geminiError}</span>
                      </div>
                    )}
                  </div>
                )}

                {/* TIER 4: CRITICAL — Zero-Latency Local Bypass + Background Gemini Log */}
                {alert.tier === 'CRITICAL' && (
                  <div className="mt-3 space-y-2 border-t border-red-200 pt-3 text-xs">
                    <div className="font-mono text-[11px] font-semibold text-red-700">
                      LOCAL EMERGENCY BYPASS · AUDIBLE ALARM TRIGGERED IMMEDIATELY
                    </div>

                    {alert.geminiStatus === 'LOGGING_BACKGROUND' && (
                      <div className="flex items-center gap-2 text-slate-600">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-red-600" aria-hidden="true" />
                        <span>Logging clinical incident with Gemini in background...</span>
                      </div>
                    )}

                    {alert.geminiStatus === 'COMPLETED' && alert.criticalLog && (
                      <div className="space-y-1.5">
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="font-semibold text-red-700">
                            {alert.criticalLog.severityLabel}
                          </span>
                          <span className="font-mono font-bold text-red-700 tabular-nums">
                            PAINAD {alert.criticalLog.painadScore}/10
                          </span>
                        </div>
                        <p className="leading-relaxed text-slate-700">
                          {alert.criticalLog.incidentSummary}
                        </p>
                        <div className="rounded-lg border border-red-200 bg-white p-2.5 text-red-900">
                          <span className="font-semibold">Immediate Bedside Check: </span>
                          {alert.criticalLog.immediateCaregiverSteps}
                        </div>
                      </div>
                    )}

                    {alert.geminiStatus === 'ERROR' && (
                      <div className="flex items-start gap-2 text-xs text-red-600">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>Background Gemini log failed: {alert.geminiError}</span>
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })
        )}
      </div>

      {/* Quiet Privacy-Preserving Tier 1 (LOW) Log Drawer */}
      <div className="shrink-0 border-t border-[#EEF0F5] bg-[#FAFBFD] px-5 py-3">
        <button
          type="button"
          onClick={() => setShowQuietLogs((prev) => !prev)}
          aria-expanded={showQuietLogs}
          className="flex w-full items-center justify-between text-left text-xs text-slate-500 transition-colors hover:text-slate-800"
        >
          <span>
            Quiet Baseline Log (Tier 1 Low · No cloud calls):{' '}
            <span className="font-mono font-semibold text-emerald-700 tabular-nums">
              {quietLogs.length}
            </span>{' '}
            entries
          </span>
          {showQuietLogs ? (
            <ChevronUp className="h-4 w-4 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-4 w-4 shrink-0" aria-hidden="true" />
          )}
        </button>

        {showQuietLogs && (
          <div className="mt-2.5 max-h-32 space-y-1.5 overflow-y-auto border-t border-[#E6E9F0] pt-2.5 font-mono text-[11px] text-slate-600 tabular-nums">
            {quietLogs.length === 0 ? (
              <p className="text-slate-400">No quiet baseline events recorded yet.</p>
            ) : (
              quietLogs.slice(0, 8).map((entry) => (
                <div key={entry.id} className="flex items-center justify-between gap-2">
                  <span className="font-medium text-emerald-700">
                    {formatTime(entry.timestamp)} · LOW
                  </span>
                  <span>
                    F:{entry.signal.grimace_score.toFixed(2)} · M:
                    {entry.signal.movement_velocity.toFixed(2)} · S:{entry.signal.audio_pitch_hz}Hz
                    · {entry.signal.duration_sec}s
                  </span>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </section>
  );
}
