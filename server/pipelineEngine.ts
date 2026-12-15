/**
 * ============================================================================
 * VIGILE PIPELINE ENGINE
 * ============================================================================
 * The single place where telemetry becomes a decision. Every input path
 * (POST /api/edge/signal, /ws/telemetry, /ws/feed senders, CCTV ingest) calls
 * `ingest()`, so the dashboard, voice and alarm all see the same outcome.
 *
 *   payload ─► classify (local rules, V2 events first)
 *           ─► SILENT_SLUMP: Bedtime Mode? suppress : run Active Stimulus Check (8 s)
 *           ─► de-duplicate per bed (one decision per event onset, not per frame)
 *           ─► emit decision ─► CRITICAL: local siren now, Gemini log in background
 *                            ─► HIGH / MEDIUM: Gemini (throttled per bed)
 *
 * It also keeps the alarm funnel (raw events → after Bedtime → after Stimulus
 * Check → nurse alerts) and acknowledgement times for the alarm-fatigue panel.
 */

import { randomUUID } from 'node:crypto';
import { classifyEdgeSignal } from '../src/services/triageService';
import { FACE_PROMPTS } from '../src/services/facePrompts';
import type {
  AnomalyType,
  ClassifierResult,
  EdgeSignalPayload,
  TriageTier,
} from '../src/types/telemetry';

export type StimulusLanguage = 'en' | 'ta' | 'hi';
export const STIMULUS_LANGUAGES: StimulusLanguage[] = ['en', 'ta', 'hi'];

export type BedtimeMode = 'auto' | 'on' | 'off';

export interface BedtimeSettings {
  mode: BedtimeMode;
  start: string; // HH:MM, local time
  end: string; // HH:MM, local time
}

export type DecisionOutcome =
  | 'ALERTED' // shown to the nurse (MEDIUM verification, HIGH, CRITICAL)
  | 'LOGGED' // LOW, timeline only
  | 'SUPPRESSED_BEDTIME' // SILENT_SLUMP during Bedtime Mode
  | 'STIMULUS_PENDING' // SILENT_SLUMP, waiting 8 s for the patient to respond
  | 'RESOLVED_RESPONDED'; // patient moved during the stimulus check -> sleeping

export interface PipelineDecision {
  id: string;
  bedId: string;
  at: string;
  tier: TriageTier;
  anomalyType: AnomalyType | null;
  outcome: DecisionOutcome;
  summaryReason: string;
  triggeredSignals: string[];
  discomfortIndex: number;
  bypassCloudLatency: boolean;
  requiresGemini: boolean;
  signal: EdgeSignalPayload;
  source: string;
  /** Short line the dashboard can speak at once, before Gemini answers. */
  voiceText?: string;
  stimulusCheckId?: string;
  acknowledgedAt?: string;
}

export interface StimulusCheckState {
  id: string;
  bedId: string;
  language: StimulusLanguage;
  promptText: string;
  startedAt: string;
  deadlineAt: string;
  windowSec: number;
  trigger: 'auto' | 'manual';
  status: 'PENDING' | 'RESPONDED' | 'NO_RESPONSE' | 'CANCELLED';
  resolvedAt?: string;
}

export interface FunnelCounts {
  rawEvents: number;
  suppressedByBedtime: number;
  stimulusChecks: number;
  resolvedByStimulus: number;
  escalatedNoResponse: number;
  nurseAlerts: number;
  /** Bed-exit attempts caught BEFORE a fall (the "prevention" number for the pitch). */
  bedExitWarnings: number;
  acknowledged: number;
  medianAckSec: number | null;
}

export type PipelineEvent =
  | { type: 'decision'; decision: PipelineDecision }
  | { type: 'stimulus-check'; check: StimulusCheckState; clipUrl?: string | null }
  | {
      type: 'gemini';
      decisionId: string;
      bedId: string;
      status: 'VERIFYING' | 'COMPLETED' | 'ERROR' | 'SKIPPED';
      result?: unknown;
      error?: string;
    }
  | { type: 'bedtime'; settings: BedtimeSettings; active: boolean }
  | { type: 'funnel'; funnel: FunnelCounts }
  | { type: 'acknowledged'; decisionId: string; bedId: string; ackSec: number };

export interface StimulusCommand {
  command: 'START_STIMULUS_CHECK';
  bed_id: string;
  check_id: string;
  window_sec: number;
  language: StimulusLanguage;
  prompt_text: string;
}

export interface GeminiRunner {
  (input: {
    signal: EdgeSignalPayload;
    tier: Exclude<TriageTier, 'LOW'>;
    triggeredSignals: string[];
    bedId: string;
  }): Promise<unknown>;
}

export interface PipelineEngineOptions {
  /** Broadcast to dashboards (SSE + /ws/telemetry viewers). */
  emit: (event: PipelineEvent) => void;
  /** Send a command to the sensing side for one bed. Returns how many sensors got it. */
  sendCommand?: (bedId: string, command: StimulusCommand) => number;
  /** Called the instant a CRITICAL decision is made (local siren). Must not throw. */
  onCritical?: (decision: PipelineDecision) => void;
  /** Gemini call; when absent, decisions are still made and Gemini is reported SKIPPED. */
  gemini?: GeminiRunner;
  /** Returns a playable URL for a cached voice clip, or null to let the browser speak it. */
  clipUrlFor?: (text: string) => string | null;
  now?: () => number;
  stimulusWindowSec?: number;
  /** Same tier + event on the same bed is not re-alerted within this window. */
  realertCooldownMs?: number;
  /** At most one Gemini call per bed in this window (CRITICAL always gets one). */
  geminiThrottleMs?: number;
  /** After the patient answers a check, don't re-check the same stillness for this long. */
  recheckAfterResponseMs?: number;
  defaultLanguage?: StimulusLanguage;
  bedtime?: Partial<BedtimeSettings>;
  maxLogEntries?: number;
}

/** Spec 3.3: any micro-movement at or above this during the window counts as a response. */
export const STIMULUS_RESPONSE_VELOCITY = 0.08;
/** Ignore movement in the first moments after the prompt starts (the slump itself). */
const STIMULUS_GRACE_MS = 400;

const TIER_RANK: Record<TriageTier, number> = { LOW: 0, MEDIUM: 1, HIGH: 2, CRITICAL: 3 };

const STIMULUS_PROMPTS: Record<StimulusLanguage, (bed: string) => string> = {
  en: (bed) => `Bed ${bed}, just checking in. Can you hear me? Please move your hand.`,
  // Verify by ear with a native speaker before the demo.
  ta: () => 'வணக்கம். நான் சொல்வது உங்களுக்குக் கேட்கிறதா? தயவுசெய்து உங்கள் கையை அசையுங்கள்.',
  hi: () => 'नमस्ते। क्या आप मुझे सुन सकते हैं? कृपया अपना हाथ हिलाइए।',
};

export function stimulusPromptText(language: StimulusLanguage, bedId: string): string {
  return STIMULUS_PROMPTS[language](spokenBedNumber(bedId));
}

/** "BED-04" / "Bed 04 · Non-verbal" -> "04"; falls back to the raw id. */
export function spokenBedNumber(bedId: string): string {
  const match = bedId.match(/(\d+)/);
  return match ? match[1] : bedId;
}

/** Immediate nurse-facing line for CRITICAL / HIGH, spoken before Gemini replies. */
export function nurseAlertText(bedId: string, anomaly: AnomalyType | null, tier: TriageTier): string {
  const bed = spokenBedNumber(bedId);
  switch (anomaly) {
    case 'BED_FALL':
      return `Emergency. Bed ${bed}, possible fall out of bed. Please check now.`;
    case 'UNRESPONSIVE':
      return `Emergency. Bed ${bed}, patient is not responding. Please check now.`;
    case 'BED_EXIT_ATTEMPT':
      return `Bed ${bed}, patient may be getting out of bed. Please go to the bedside now.`;
    case 'AGITATION':
      return tier === 'CRITICAL'
        ? `Emergency. Bed ${bed}, severe agitation. Please check now.`
        : `Bed ${bed}, sustained agitation. Please check on the patient.`;
    default:
      return tier === 'CRITICAL'
        ? `Emergency. Bed ${bed}, critical distress. Please check now.`
        : `Bed ${bed}, signs of distress. Please check on the patient.`;
  }
}

/** All fixed phrases worth caching for offline playback. */
export function standardPhrases(bedIds: string[]): { key: string; text: string }[] {
  const out: { key: string; text: string }[] = [];
  // Face monitor prompts (spoken to the patient by the dashboard), all languages.
  for (const lang of STIMULUS_LANGUAGES) {
    out.push({ key: `face-calibrate-${lang}`, text: FACE_PROMPTS.calibrate[lang] });
    out.push({ key: `face-pain-${lang}`, text: FACE_PROMPTS.painCheck[lang] });
  }
  for (const bedId of bedIds) {
    for (const lang of STIMULUS_LANGUAGES) {
      out.push({ key: `stimulus-${lang}-${bedId}`, text: stimulusPromptText(lang, bedId) });
    }
    const events: [AnomalyType | null, TriageTier][] = [
      ['BED_FALL', 'CRITICAL'],
      ['UNRESPONSIVE', 'CRITICAL'],
      ['AGITATION', 'CRITICAL'],
      ['AGITATION', 'HIGH'],
      ['BED_EXIT_ATTEMPT', 'HIGH'],
      [null, 'CRITICAL'],
      [null, 'HIGH'],
    ];
    for (const [anomaly, tier] of events) {
      out.push({
        key: `alert-${(anomaly ?? 'GENERIC').toLowerCase()}-${tier.toLowerCase()}-${bedId}`,
        text: nurseAlertText(bedId, anomaly, tier),
      });
    }
  }
  return out;
}

function parseHHMM(value: string): number | null {
  const match = /^(\d{1,2}):(\d{2})$/.exec(value.trim());
  if (!match) return null;
  const h = Number(match[1]);
  const m = Number(match[2]);
  if (h > 23 || m > 59) return null;
  return h * 60 + m;
}

interface BedState {
  lastKey: string | null;
  lastEmittedAt: number;
  lastSignal: EdgeSignalPayload | null;
  lastGeminiAt: number;
  language: StimulusLanguage | null;
  /** When the patient last answered a Stimulus Check (responsive -> no re-check for a while). */
  respondedAt: number;
}

export class PipelineEngine {
  private readonly opts: Required<
    Pick<
      PipelineEngineOptions,
      | 'stimulusWindowSec'
      | 'realertCooldownMs'
      | 'geminiThrottleMs'
      | 'defaultLanguage'
      | 'maxLogEntries'
      | 'recheckAfterResponseMs'
    >
  > &
    PipelineEngineOptions;
  private readonly now: () => number;
  private bedtime: BedtimeSettings;
  private readonly beds = new Map<string, BedState>();
  private readonly checks = new Map<string, { state: StimulusCheckState; timer: NodeJS.Timeout }>();
  private readonly log: PipelineDecision[] = [];
  private readonly ackSeconds: number[] = [];
  private readonly funnel = {
    rawEvents: 0,
    suppressedByBedtime: 0,
    stimulusChecks: 0,
    resolvedByStimulus: 0,
    escalatedNoResponse: 0,
    nurseAlerts: 0,
    bedExitWarnings: 0,
  };

  constructor(options: PipelineEngineOptions) {
    this.opts = {
      stimulusWindowSec: 8,
      realertCooldownMs: 30_000,
      geminiThrottleMs: 20_000,
      recheckAfterResponseMs: 60_000,
      defaultLanguage: 'en',
      maxLogEntries: 500,
      ...options,
    };
    this.now = options.now ?? Date.now;
    this.bedtime = {
      mode: options.bedtime?.mode ?? 'auto',
      start: options.bedtime?.start ?? '22:00',
      end: options.bedtime?.end ?? '06:00',
    };
  }

  // ---------------------------------------------------------------- ingest

  ingest(
    payload: EdgeSignalPayload,
    meta: { bedId?: string; source?: string } = {}
  ): PipelineDecision | null {
    const bedId = (payload.bed_id || meta.bedId || 'BED-04').slice(0, 60);
    const source = meta.source ?? 'edge';
    const bed = this.bed(bedId);
    bed.lastSignal = payload;

    // A pending stimulus check listens to every payload for this bed first.
    const pending = this.checks.get(bedId);
    if (pending) {
      const resolved = this.feedStimulusCheck(pending.state, payload, source);
      if (resolved) return resolved;
    }

    const result = classifyEdgeSignal(payload);
    const anomaly = result.anomalyType ?? null;

    if (result.tier === 'LOW') {
      // Back to baseline: the next event on this bed is a new onset.
      bed.lastKey = null;
      return null;
    }

    const key = `${result.tier}:${anomaly ?? '-'}`;
    const t = this.now();
    const sameEvent = bed.lastKey === key && t - bed.lastEmittedAt < this.opts.realertCooldownMs;
    const lastRank = bed.lastKey ? TIER_RANK[bed.lastKey.split(':')[0] as TriageTier] : -1;
    if (sameEvent || (pending && anomaly === 'SILENT_SLUMP')) {
      return null;
    }
    // A lower tier while a higher one is still fresh is the same episode winding down.
    if (lastRank > TIER_RANK[result.tier] && t - bed.lastEmittedAt < this.opts.realertCooldownMs) {
      return null;
    }
    bed.lastKey = key;
    bed.lastEmittedAt = t;
    this.funnel.rawEvents++;

    if (result.requiresStimulusCheck) {
      if (t - bed.respondedAt < this.opts.recheckAfterResponseMs) {
        // Patient answered a check moments ago: the same stillness is not a new emergency.
        bed.lastKey = key;
        return null;
      }
      if (this.isBedtimeActive()) {
        this.funnel.suppressedByBedtime++;
        const decision = this.record(bedId, payload, source, result, {
          tier: 'LOW',
          outcome: 'SUPPRESSED_BEDTIME',
          summaryReason:
            'Stillness after a head drop during Bedtime Mode: treated as sleep. Logged only; falls and agitation stay fully active.',
          requiresGemini: false,
        });
        this.emitFunnel();
        return decision;
      }
      const check = this.startStimulusCheck(bedId, 'auto');
      const decision = this.record(bedId, payload, source, result, {
        outcome: 'STIMULUS_PENDING',
        stimulusCheckId: check.id,
      });
      this.emitFunnel();
      return decision;
    }

    return this.alert(bedId, payload, source, result);
  }

  // ------------------------------------------------------ stimulus checks

  startStimulusCheck(
    bedId: string,
    trigger: 'auto' | 'manual',
    language?: StimulusLanguage
  ): StimulusCheckState {
    const existing = this.checks.get(bedId);
    if (existing) return existing.state;

    const bed = this.bed(bedId);
    const lang = language ?? bed.language ?? this.opts.defaultLanguage;
    const windowSec = this.opts.stimulusWindowSec;
    const started = this.now();
    const state: StimulusCheckState = {
      id: randomUUID(),
      bedId,
      language: lang,
      promptText: stimulusPromptText(lang, bedId),
      startedAt: new Date(started).toISOString(),
      deadlineAt: new Date(started + windowSec * 1000).toISOString(),
      windowSec,
      trigger,
      status: 'PENDING',
    };
    this.funnel.stimulusChecks++;

    const timer = setTimeout(() => this.finishStimulusCheck(bedId, 'NO_RESPONSE', 'timeout'), windowSec * 1000);
    timer.unref?.();
    this.checks.set(bedId, { state, timer });

    this.opts.sendCommand?.(bedId, {
      command: 'START_STIMULUS_CHECK',
      bed_id: bedId,
      check_id: state.id,
      window_sec: windowSec,
      language: lang,
      prompt_text: state.promptText,
    });
    this.opts.emit({
      type: 'stimulus-check',
      check: { ...state },
      clipUrl: this.opts.clipUrlFor?.(state.promptText) ?? null,
    });
    return state;
  }

  cancelStimulusCheck(bedId: string): boolean {
    const entry = this.checks.get(bedId);
    if (!entry) return false;
    clearTimeout(entry.timer);
    this.checks.delete(bedId);
    entry.state.status = 'CANCELLED';
    entry.state.resolvedAt = new Date(this.now()).toISOString();
    this.opts.emit({ type: 'stimulus-check', check: { ...entry.state } });
    return true;
  }

  private feedStimulusCheck(
    state: StimulusCheckState,
    payload: EdgeSignalPayload,
    source: string
  ): PipelineDecision | null {
    if (payload.stimulus_result === 'RESPONDED') {
      return this.finishStimulusCheck(state.bedId, 'RESPONDED', source);
    }
    if (payload.stimulus_result === 'NO_RESPONSE' || payload.anomaly_type === 'UNRESPONSIVE') {
      return this.finishStimulusCheck(state.bedId, 'NO_RESPONSE', source);
    }
    // A real emergency during the window wins immediately.
    if (payload.anomaly_type === 'BED_FALL') {
      this.cancelStimulusCheck(state.bedId);
      return null;
    }
    const sinceStart = this.now() - Date.parse(state.startedAt);
    if (sinceStart >= STIMULUS_GRACE_MS && payload.movement_velocity >= STIMULUS_RESPONSE_VELOCITY) {
      return this.finishStimulusCheck(state.bedId, 'RESPONDED', source);
    }
    return null;
  }

  private finishStimulusCheck(
    bedId: string,
    status: 'RESPONDED' | 'NO_RESPONSE',
    source: string
  ): PipelineDecision | null {
    const entry = this.checks.get(bedId);
    if (!entry) return null;
    clearTimeout(entry.timer);
    this.checks.delete(bedId);
    entry.state.status = status;
    entry.state.resolvedAt = new Date(this.now()).toISOString();
    this.opts.emit({ type: 'stimulus-check', check: { ...entry.state } });

    const bed = this.bed(bedId);
    const base: EdgeSignalPayload = bed.lastSignal ?? {
      grimace_score: 0,
      movement_velocity: 0,
      audio_pitch_hz: 0,
      duration_sec: 0,
    };

    if (status === 'RESPONDED') {
      this.funnel.resolvedByStimulus++;
      bed.lastKey = null;
      bed.respondedAt = this.now();
      const decision = this.record(
        bedId,
        { ...base, stimulus_result: 'RESPONDED' },
        source,
        classifyEdgeSignal({ ...base, anomaly_type: 'NORMAL', stimulus_result: undefined }),
        {
          tier: 'LOW',
          outcome: 'RESOLVED_RESPONDED',
          anomalyType: 'SILENT_SLUMP',
          summaryReason: 'Patient moved in response to the check-in prompt: likely sleeping. No nurse alert.',
          requiresGemini: false,
          stimulusCheckId: entry.state.id,
        }
      );
      this.emitFunnel();
      return decision;
    }

    this.funnel.escalatedNoResponse++;
    const unresponsive: EdgeSignalPayload = {
      ...base,
      anomaly_type: 'UNRESPONSIVE',
      stimulus_result: 'NO_RESPONSE',
    };
    const result = classifyEdgeSignal(unresponsive);
    bed.lastKey = `${result.tier}:UNRESPONSIVE`;
    bed.lastEmittedAt = this.now();
    return this.alert(bedId, unresponsive, source, result, entry.state.id);
  }

  // --------------------------------------------------------------- alerts

  private alert(
    bedId: string,
    payload: EdgeSignalPayload,
    source: string,
    result: ClassifierResult,
    stimulusCheckId?: string
  ): PipelineDecision {
    const anomaly = result.anomalyType ?? null;
    const voiceText =
      result.tier === 'CRITICAL' || result.tier === 'HIGH'
        ? nurseAlertText(bedId, anomaly, result.tier)
        : undefined;
    if (result.tier === 'HIGH' || result.tier === 'CRITICAL') {
      this.funnel.nurseAlerts++;
      if (anomaly === 'BED_EXIT_ATTEMPT') this.funnel.bedExitWarnings++;
    }
    const decision = this.record(bedId, payload, source, result, {
      outcome: 'ALERTED',
      voiceText,
      stimulusCheckId,
    });

    if (decision.tier === 'CRITICAL') {
      try {
        this.opts.onCritical?.(decision);
      } catch {
        // The siren is best-effort; never block the decision on it.
      }
    }
    if (decision.requiresGemini && decision.tier !== 'LOW') {
      void this.runGemini(decision);
    }
    this.emitFunnel();
    return decision;
  }

  private async runGemini(decision: PipelineDecision): Promise<void> {
    const bed = this.bed(decision.bedId);
    const t = this.now();
    const throttled = decision.tier !== 'CRITICAL' && t - bed.lastGeminiAt < this.opts.geminiThrottleMs;
    if (!this.opts.gemini || throttled) {
      this.opts.emit({
        type: 'gemini',
        decisionId: decision.id,
        bedId: decision.bedId,
        status: 'SKIPPED',
        error: this.opts.gemini ? 'Throttled: a Gemini review for this bed ran moments ago.' : 'Gemini not configured.',
      });
      return;
    }
    bed.lastGeminiAt = t;
    this.opts.emit({ type: 'gemini', decisionId: decision.id, bedId: decision.bedId, status: 'VERIFYING' });
    try {
      const result = await this.opts.gemini({
        signal: decision.signal,
        tier: decision.tier as Exclude<TriageTier, 'LOW'>,
        triggeredSignals: decision.triggeredSignals,
        bedId: decision.bedId,
      });
      this.opts.emit({
        type: 'gemini',
        decisionId: decision.id,
        bedId: decision.bedId,
        status: 'COMPLETED',
        result,
      });
    } catch (err) {
      this.opts.emit({
        type: 'gemini',
        decisionId: decision.id,
        bedId: decision.bedId,
        status: 'ERROR',
        error: err instanceof Error ? err.message : 'Gemini request failed.',
      });
    }
  }

  acknowledge(decisionId: string): { ok: boolean; ackSec?: number } {
    const decision = this.log.find((d) => d.id === decisionId);
    if (!decision) return { ok: false };
    if (decision.acknowledgedAt) {
      return { ok: true, ackSec: (Date.parse(decision.acknowledgedAt) - Date.parse(decision.at)) / 1000 };
    }
    const t = this.now();
    decision.acknowledgedAt = new Date(t).toISOString();
    const ackSec = Math.max(0, (t - Date.parse(decision.at)) / 1000);
    if (decision.outcome === 'ALERTED') this.ackSeconds.push(ackSec);
    this.opts.emit({ type: 'acknowledged', decisionId, bedId: decision.bedId, ackSec });
    this.emitFunnel();
    return { ok: true, ackSec };
  }

  // -------------------------------------------------------------- bedtime

  setBedtime(update: Partial<BedtimeSettings>): BedtimeSettings {
    const next = { ...this.bedtime };
    if (update.mode !== undefined) {
      if (update.mode !== 'auto' && update.mode !== 'on' && update.mode !== 'off') {
        throw new Error('mode must be "auto", "on" or "off".');
      }
      next.mode = update.mode;
    }
    for (const field of ['start', 'end'] as const) {
      const value = update[field];
      if (value !== undefined) {
        if (typeof value !== 'string' || parseHHMM(value) === null) {
          throw new Error(`${field} must be a time like "22:00".`);
        }
        next[field] = value;
      }
    }
    this.bedtime = next;
    this.opts.emit({ type: 'bedtime', settings: { ...next }, active: this.isBedtimeActive() });
    return { ...next };
  }

  isBedtimeActive(at: Date = new Date(this.now())): boolean {
    if (this.bedtime.mode === 'on') return true;
    if (this.bedtime.mode === 'off') return false;
    const start = parseHHMM(this.bedtime.start) ?? 22 * 60;
    const end = parseHHMM(this.bedtime.end) ?? 6 * 60;
    const minutes = at.getHours() * 60 + at.getMinutes();
    return start <= end ? minutes >= start && minutes < end : minutes >= start || minutes < end;
  }

  setLanguage(bedId: string, language: StimulusLanguage): void {
    if (!STIMULUS_LANGUAGES.includes(language)) {
      throw new Error(`language must be one of ${STIMULUS_LANGUAGES.join(', ')}.`);
    }
    this.bed(bedId).language = language;
  }

  // ---------------------------------------------------------------- state

  getFunnel(): FunnelCounts {
    const sorted = [...this.ackSeconds].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const median =
      sorted.length === 0
        ? null
        : sorted.length % 2
          ? sorted[mid]
          : (sorted[mid - 1] + sorted[mid]) / 2;
    return {
      ...this.funnel,
      acknowledged: this.ackSeconds.length,
      medianAckSec: median === null ? null : Number(median.toFixed(1)),
    };
  }

  getState() {
    const beds: Record<string, { language: StimulusLanguage; lastDecision: PipelineDecision | null }> = {};
    for (const [bedId, bed] of this.beds) {
      const last = [...this.log].reverse().find((d) => d.bedId === bedId) ?? null;
      beds[bedId] = { language: bed.language ?? this.opts.defaultLanguage, lastDecision: last };
    }
    return {
      bedtime: { ...this.bedtime },
      bedtimeActive: this.isBedtimeActive(),
      funnel: this.getFunnel(),
      activeChecks: [...this.checks.values()].map((c) => ({ ...c.state })),
      beds,
      recent: this.log.slice(-50),
    };
  }

  getLog(bedId?: string, sinceMs?: number): PipelineDecision[] {
    return this.log.filter(
      (d) => (!bedId || d.bedId === bedId) && (!sinceMs || Date.parse(d.at) >= sinceMs)
    );
  }

  dispose(): void {
    for (const entry of this.checks.values()) clearTimeout(entry.timer);
    this.checks.clear();
  }

  // -------------------------------------------------------------- helpers

  private bed(bedId: string): BedState {
    let bed = this.beds.get(bedId);
    if (!bed) {
      bed = { lastKey: null, lastEmittedAt: 0, lastSignal: null, lastGeminiAt: 0, language: null, respondedAt: 0 };
      this.beds.set(bedId, bed);
    }
    return bed;
  }

  private record(
    bedId: string,
    signal: EdgeSignalPayload,
    source: string,
    result: ClassifierResult,
    overrides: Partial<PipelineDecision>
  ): PipelineDecision {
    const decision: PipelineDecision = {
      id: randomUUID(),
      bedId,
      at: new Date(this.now()).toISOString(),
      tier: result.tier,
      anomalyType: result.anomalyType ?? null,
      outcome: 'ALERTED',
      summaryReason: result.summaryReason,
      triggeredSignals: result.triggeredSignals,
      discomfortIndex: result.discomfortIndex,
      bypassCloudLatency: result.bypassCloudLatency,
      requiresGemini: result.requiresGemini,
      signal,
      source,
      ...overrides,
    };
    this.log.push(decision);
    if (this.log.length > this.opts.maxLogEntries) {
      this.log.splice(0, this.log.length - this.opts.maxLogEntries);
    }
    this.opts.emit({ type: 'decision', decision });
    return decision;
  }

  private emitFunnel(): void {
    this.opts.emit({ type: 'funnel', funnel: this.getFunnel() });
  }
}
