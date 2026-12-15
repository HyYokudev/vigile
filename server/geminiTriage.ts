/**
 * Alert wording for the pipeline: MEDIUM second opinion, HIGH PAINAD-informed alert,
 * CRITICAL background incident log, and the SBAR shift-handover note.
 *
 * Fallback chain, so an alert always gets text:
 *   1. Gemini           (8 s timeout; on 429 it is skipped for 60 s - "cooling down")
 *   2. Gemma 4          via Adaption Labs (quota, traffic, outage, timeout, no key)
 *   3. Local template   built from the evidence; works with no network at all
 * Every result says which one wrote it (`provider`) and why it fell back.
 *
 * None of these decide the tier: local rules already did.
 */

import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type { EdgeSignalPayload, TriageTier } from '../src/types/telemetry';
import { callGemmaJson, gemmaAvailable, gemmaModel, type GemmaCallOptions } from './gemmaFallback';
import type { PipelineDecision } from './pipelineEngine';

export const GEMINI_MODEL = process.env.GEMINI_MODEL?.trim() || 'gemini-4-hydrogen';
/** Tried in order when the main model is overloaded (503) or times out. */
export function geminiModels(): string[] {
  return [...new Set([GEMINI_MODEL, 'gemini-3.8-flash', 'gemini-3.5-flash-lite'])];
}
const GEMINI_TIMEOUT_MS = 8000;
const RATE_LIMIT_COOLDOWN_MS = 60_000;

export type AlertProvider = 'gemini' | 'gemma' | 'local';

export class GeminiError extends Error {
  constructor(
    message: string,
    readonly status: number
  ) {
    super(message);
    this.name = 'GeminiError';
  }
}

let cachedAiClient: GoogleGenAI | null = null;
let cachedApiKey: string | undefined;

export function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  if (cachedAiClient && cachedApiKey === apiKey) return cachedAiClient;
  cachedApiKey = apiKey;
  cachedAiClient = new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
  return cachedAiClient;
}

export async function generateWithRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const status = (err as { status?: number })?.status;
      // 4xx (incl. 429 quota) won't fix itself in 400 ms: fail fast so the fallback runs.
      if (status && status >= 400 && status < 500) throw err;
      if (attempt < maxAttempts) {
        await new Promise((resolve) => setTimeout(resolve, 400 * attempt));
      }
    }
  }
  throw lastError;
}

/** Maps SDK errors to a status + caregiver-readable message. */
export function toGeminiError(err: unknown): GeminiError {
  if (err instanceof GeminiError) return err;
  const errorObj = err as { status?: number; message?: string };
  const status = errorObj?.status;
  if (status === 401 || status === 403 || status === 400) {
    return new GeminiError(
      'Gemini API authentication or request error. Verify GEMINI_API_KEY in Settings > Secrets.',
      status
    );
  }
  if (status === 429) return new GeminiError('Gemini API rate limit / quota reached.', 429);
  return new GeminiError(errorObj?.message || 'Unable to reach Gemini API.', status && status >= 500 ? status : 502);
}

// ---------------------------------------------------------------- rate-limit cooldown

let geminiCooldownUntil = 0;

export function geminiCoolingDown(now = Date.now()): boolean {
  return now < geminiCooldownUntil;
}

/** For tests and the health route. */
export function resetGeminiCooldown(): void {
  geminiCooldownUntil = 0;
}

function startCooldown(): void {
  geminiCooldownUntil = Date.now() + RATE_LIMIT_COOLDOWN_MS;
}

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new GeminiError(`Gemini timed out after ${ms / 1000}s.`, 504)), ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

// ------------------------------------------------------------------- telemetry context

function isMicless(signal: EdgeSignalPayload): boolean {
  return signal.camera_mode === 'cctv_vision_only' || signal.audio_pitch_hz === 0;
}

export function buildTelemetryContext(input: {
  signal: EdgeSignalPayload;
  tier: TriageTier;
  triggeredSignals: string[];
  bedId: string;
}): string {
  const { signal, tier, triggeredSignals, bedId } = input;
  const lines = [`Bed: ${bedId}`, `Tier: ${tier}`, `Camera mode: ${signal.camera_mode ?? 'webcam_with_mic'}`];
  if (signal.anomaly_type && signal.anomaly_type !== 'NORMAL') {
    lines.push(`Detected event: ${signal.anomaly_type}`);
  }
  if (signal.posture_anomaly && signal.posture_anomaly !== 'NORMAL') lines.push(`Posture: ${signal.posture_anomaly}`);
  lines.push(`movement_velocity: ${signal.movement_velocity} (0.0-1.0 upper-body movement speed; < 0.3 is calm, > 0.75 sustained is agitation)`);
  lines.push(`duration_sec: ${signal.duration_sec} seconds sustained`);
  if (typeof signal.vertical_drop === 'number') {
    lines.push(`vertical_drop: ${signal.vertical_drop} (fraction of frame height in 1 s; > 0.25 = slump or fall)`);
  }
  if (typeof signal.in_bed_zone === 'boolean') lines.push(`in_bed_zone: ${signal.in_bed_zone}`);
  if (typeof signal.stillness_sec === 'number') {
    lines.push(`stillness_sec: ${signal.stillness_sec} seconds without movement`);
  }
  if (typeof signal.respiration_bpm === 'number') {
    lines.push(
      `Breathing motion (camera estimate): ${signal.respiration_bpm} breaths/min` +
        (typeof signal.breathing_confidence === 'number'
          ? `, confidence ${Math.round(signal.breathing_confidence * 100)}%`
          : '')
    );
  } else if (signal.breathing_detected === false) {
    lines.push('Breathing motion: NOT detected by the camera (low confidence; verify at bedside).');
  }
  if (typeof signal.event_confidence === 'number') {
    lines.push(`Detection confidence: ${Math.round(signal.event_confidence * 100)}%`);
  }
  if (signal.stimulus_result) lines.push(`Active Stimulus Check result: ${signal.stimulus_result}`);
  if (signal.is_speaking === true) lines.push('Speech: Patient is actively speaking (conscious and responsive).');
  if (isMicless(signal)) {
    lines.push(
      'Audio: NOT AVAILABLE (mic-less camera). Do not infer vocalization; PAINAD negativeVocalization must be 0 and noted as not observable.'
    );
  } else {
    lines.push(`audio_pitch_hz: ${signal.audio_pitch_hz} Hz (baseline ~85-180 Hz; distress >= 300 Hz; acute >= 400 Hz)`);
  }
  if (signal.grimace_score > 0) {
    lines.push(`grimace_score: ${signal.grimace_score} (0.0-1.0 facial tension estimate)`);
  } else if (isMicless(signal)) {
    lines.push('Face: not observable at CCTV distance.');
  }
  lines.push(`Local trigger cues: ${triggeredSignals.length > 0 ? triggeredSignals.join('; ') : 'None'}`);
  return lines.join('\n');
}

const NON_DIAGNOSTIC =
  'Never diagnose. Give calm, concise, observable, non-diagnostic caregiver guidance only. The tier was already decided by local rules; do not change it. Never state or imply a vital sign (breathing rate or quality, pulse, oxygen, blood pressure, temperature) unless it appears in the telemetry above; if breathing is not given, say it must be checked at the bedside.';

// ------------------------------------------------------------------ result normalizers

function str(v: unknown, max = 400): string | null {
  return typeof v === 'string' && v.trim() ? v.trim().slice(0, max) : null;
}

function int(v: unknown, lo: number, hi: number): number | null {
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : NaN;
  return Number.isFinite(n) ? Math.max(lo, Math.min(hi, Math.round(n))) : null;
}

const VERDICTS = ['MONITOR_CLOSELY', 'LIKELY_FALSE_POSITIVE', 'ESCALATE_TO_CAREGIVER'] as const;

function normalizeMedium(raw: Record<string, unknown>) {
  const verdict = str(raw.verdict)?.toUpperCase();
  const out = {
    verdict: VERDICTS.includes(verdict as (typeof VERDICTS)[number]) ? verdict : 'MONITOR_CLOSELY',
    confidenceLabel: str(raw.confidenceLabel, 60),
    clinicalAssessment: str(raw.clinicalAssessment),
    recommendedObservation: str(raw.recommendedObservation),
  };
  return out.confidenceLabel && out.clinicalAssessment && out.recommendedObservation ? out : null;
}

function normalizeBreakdown(raw: unknown) {
  const b = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  return {
    breathing: int(b.breathing, 0, 2) ?? 0,
    negativeVocalization: int(b.negativeVocalization, 0, 2) ?? 0,
    facialExpression: int(b.facialExpression, 0, 2) ?? 0,
    bodyLanguage: int(b.bodyLanguage, 0, 2) ?? 0,
    consolability: int(b.consolability, 0, 2) ?? 0,
  };
}

function normalizeHigh(raw: Record<string, unknown>) {
  const evidence = Array.isArray(raw.triggerEvidence)
    ? raw.triggerEvidence.map((e) => str(e, 160)).filter((e): e is string => Boolean(e)).slice(0, 5)
    : [];
  const out = {
    severityLabel: str(raw.severityLabel, 80),
    painadScore: int(raw.painadScore, 0, 10),
    triggerEvidence: evidence,
    suggestedFirstCheck: str(raw.suggestedFirstCheck),
    voiceSummary: str(raw.voiceSummary, 240),
    painadBreakdown: normalizeBreakdown(raw.painadBreakdown),
  };
  return out.severityLabel && out.painadScore !== null && out.suggestedFirstCheck && out.voiceSummary ? out : null;
}

function normalizeCritical(raw: Record<string, unknown>) {
  const out = {
    severityLabel: str(raw.severityLabel, 80),
    painadScore: int(raw.painadScore, 0, 10),
    incidentSummary: str(raw.incidentSummary),
    immediateCaregiverSteps: str(raw.immediateCaregiverSteps, 600),
    voiceSummary: str(raw.voiceSummary, 200),
  };
  return out.severityLabel && out.painadScore !== null && out.incidentSummary && out.immediateCaregiverSteps && out.voiceSummary
    ? out
    : null;
}

// --------------------------------------------------------------------- local templates

function bedSpoken(bedId: string): string {
  const m = bedId.match(/(\d+)/);
  return m ? `Bed ${m[1]}` : bedId;
}

function eventPhrase(signal: EdgeSignalPayload): string {
  switch (signal.anomaly_type) {
    case 'BED_FALL':
      return 'possible fall out of bed';
    case 'UNRESPONSIVE':
      return 'no response to the check-in prompt';
    case 'AGITATION':
      return 'sustained agitation';
    case 'SILENT_SLUMP':
      return 'sudden slump followed by stillness';
    case 'BED_EXIT_ATTEMPT':
      return 'patient may be getting out of bed';
    default:
      return 'signs of distress';
  }
}

/** Observable-only PAINAD-informed estimate from the numbers (no audio => vocalization 0). */
function localBreakdown(signal: EdgeSignalPayload) {
  const v = signal.movement_velocity;
  return {
    breathing: signal.breathing_detected === false ? 1 : 0,
    negativeVocalization: isMicless(signal) ? 0 : signal.audio_pitch_hz >= 400 ? 2 : signal.audio_pitch_hz >= 300 ? 1 : 0,
    facialExpression: signal.grimace_score >= 0.7 ? 2 : signal.grimace_score >= 0.35 ? 1 : 0,
    bodyLanguage: v >= 0.75 || signal.anomaly_type === 'AGITATION' ? 2 : v >= 0.3 || signal.posture_anomaly === 'RESTRICTED_GUARDING' ? 1 : 0,
    consolability: 0,
  };
}

function localResult(tier: Exclude<TriageTier, 'LOW'>, input: { signal: EdgeSignalPayload; triggeredSignals: string[]; bedId: string }) {
  const { signal, triggeredSignals, bedId } = input;
  const bed = bedSpoken(bedId);
  const what = eventPhrase(signal);
  const evidence = triggeredSignals.slice(0, 4);
  if (tier === 'MEDIUM') {
    return {
      verdict: 'MONITOR_CLOSELY',
      confidenceLabel: 'Rule-based (AI unavailable)',
      clinicalAssessment: `Ambiguous cues on ${bed}: ${evidence.join('; ') || what}.`,
      recommendedObservation: 'Look in on the patient and check comfort and position.',
    };
  }
  const breakdown = localBreakdown(signal);
  const painad = Object.values(breakdown).reduce((a, b) => a + b, 0);
  if (tier === 'HIGH') {
    return {
      severityLabel: signal.anomaly_type === 'BED_EXIT_ATTEMPT' ? 'Fall Risk: Bed Exit Attempt' : 'Distress Detected',
      painadScore: painad,
      triggerEvidence: evidence.length ? evidence : [what],
      suggestedFirstCheck:
        signal.anomaly_type === 'BED_EXIT_ATTEMPT'
          ? 'Go to the bedside now and help the patient before they stand.'
          : 'Check position, comfort, lines and tubes; reassure the patient.',
      voiceSummary:
        signal.anomaly_type === 'BED_EXIT_ATTEMPT'
          ? `${bed}, ${what}. Please go to the bedside now.`
          : `${bed}, ${what}. Please check on the patient.`,
      painadBreakdown: breakdown,
    };
  }
  return {
    severityLabel: `Critical: ${what}`,
    painadScore: painad,
    incidentSummary: `${bed}: ${what}. Evidence: ${evidence.join('; ') || 'local rules'}.`,
    immediateCaregiverSteps:
      signal.anomaly_type === 'BED_FALL'
        ? 'Go now. Do not lift the patient until checked for injury; call for help per local fall protocol.'
        : signal.anomaly_type === 'UNRESPONSIVE'
          ? 'Go now. Check responsiveness and breathing; call the rapid response team per local protocol.'
          : 'Go now. Ensure the patient is safe and call for help per local protocol.',
    voiceSummary: `Emergency. ${bed}, ${what}. Check now.`,
  };
}

// ------------------------------------------------------------------------ triage calls

export type GeminiTriageResult = (
  | { tier: 'MEDIUM'; mediumOpinion: unknown }
  | { tier: 'HIGH'; highAlert: unknown }
  | { tier: 'CRITICAL'; criticalLog: unknown }
) & {
  provider: AlertProvider;
  model: string;
  /** Why the earlier provider(s) were skipped, when this is a fallback. */
  fallbackReason?: string;
};

export interface TriageDeps {
  /** Override the Gemini call (tests). Must resolve to the JSON text. */
  gemini?: (req: { contents: string; systemInstruction: string; schema: unknown }) => Promise<string>;
  gemmaOptions?: GemmaCallOptions;
  geminiTimeoutMs?: number;
}

interface TierSpec {
  contents: string;
  systemInstruction: string;
  schema: unknown;
  gemmaShape: string;
  normalize: (raw: Record<string, unknown>) => Record<string, unknown> | null;
}

const BREAKDOWN_SHAPE =
  '"painadBreakdown": {"breathing": 0-2, "negativeVocalization": 0-2, "facialExpression": 0-2, "bodyLanguage": 0-2, "consolability": 0-2}';

function buildSpec(tier: Exclude<TriageTier, 'LOW'>, ctx: string): TierSpec {
  if (tier === 'MEDIUM') {
    return {
      contents: `Review this ambiguous non-verbal patient telemetry and provide a concise non-diagnostic caregiver second opinion.\n\n${ctx}`,
      systemInstruction: `You are a clinical decision-support assistant for nurses monitoring non-verbal stroke, dementia, and ICU patients. ${NON_DIAGNOSTIC}`,
      schema: {
        type: Type.OBJECT,
        properties: {
          verdict: { type: Type.STRING, enum: [...VERDICTS] },
          confidenceLabel: { type: Type.STRING, description: 'Short confidence label such as Moderate Confidence (74%).' },
          clinicalAssessment: { type: Type.STRING, description: '1-2 concise sentences on whether these cues suggest transient artifact or emerging discomfort.' },
          recommendedObservation: { type: Type.STRING, description: '1 concise non-diagnostic bedside observation step for the nurse.' },
        },
        required: ['verdict', 'confidenceLabel', 'clinicalAssessment', 'recommendedObservation'],
      },
      gemmaShape:
        '{"verdict": "MONITOR_CLOSELY" | "LIKELY_FALSE_POSITIVE" | "ESCALATE_TO_CAREGIVER", "confidenceLabel": "short label", "clinicalAssessment": "1-2 sentences", "recommendedObservation": "1 bedside step"}',
      normalize: normalizeMedium,
    };
  }
  if (tier === 'HIGH') {
    return {
      contents: `Generate a structured PAINAD-informed caregiver alert for this clear distress event in a non-verbal patient.\n\n${ctx}`,
      systemInstruction: `You are a caregiver alert generator using the PAINAD observational scale (0-10) as a screening guide, not a diagnosis. Score only items that are observable in the telemetry; unobservable items are 0. Suggest strictly non-diagnostic bedside checks (repositioning, airway/IV line check, comfort check, alerting the bedside nurse). voiceSummary is spoken aloud to the nurse by a human-sounding voice: exactly 1 natural sentence under 25 words, the way a calm, experienced colleague would say it on the ward. Start with the bed (e.g. 'Bed 4'), say what you see in plain words (e.g. 'looks like she's in a lot of pain'), then the ask. No scores, numbers, jargon or the word PAINAD. ${NON_DIAGNOSTIC}`,
      schema: {
        type: Type.OBJECT,
        properties: {
          severityLabel: { type: Type.STRING, description: 'e.g. Moderate-Severe Distress.' },
          painadScore: { type: Type.INTEGER, description: 'PAINAD-informed estimate from 0 to 10.' },
          triggerEvidence: { type: Type.ARRAY, items: { type: Type.STRING }, description: '2-4 concise phrases stating the exact cues that fired.' },
          suggestedFirstCheck: { type: Type.STRING, description: 'Clear, actionable, non-diagnostic first bedside check.' },
          voiceSummary: { type: Type.STRING, description: 'One natural spoken sentence to the nurse, like a calm colleague: bed, what is happening in plain words, the ask. No scores or jargon.' },
          painadBreakdown: {
            type: Type.OBJECT,
            properties: {
              breathing: { type: Type.INTEGER },
              negativeVocalization: { type: Type.INTEGER },
              facialExpression: { type: Type.INTEGER },
              bodyLanguage: { type: Type.INTEGER },
              consolability: { type: Type.INTEGER },
            },
            required: ['breathing', 'negativeVocalization', 'facialExpression', 'bodyLanguage', 'consolability'],
          },
        },
        required: ['severityLabel', 'painadScore', 'triggerEvidence', 'suggestedFirstCheck', 'voiceSummary', 'painadBreakdown'],
      },
      gemmaShape: `{"severityLabel": "short label", "painadScore": 0-10, "triggerEvidence": ["2-4 short phrases"], "suggestedFirstCheck": "1 bedside step", "voiceSummary": "1 spoken sentence under 25 words", ${BREAKDOWN_SHAPE}}`,
      normalize: normalizeHigh,
    };
  }
  return {
    contents: `Log this CRITICAL emergency event (the local alarm has already fired) for clinical handoff and chart documentation.\n\n${ctx}`,
    systemInstruction: `You are a clinical incident logger. The local emergency alarm has already fired. Produce a concise incident log entry and an immediate non-diagnostic caregiver safety checklist. For BED_FALL focus on safe assessment before moving the patient; for UNRESPONSIVE tell the nurse to check responsiveness and whether the patient is breathing, and to call the rapid response team per local protocol (the camera has NOT confirmed breathing). ${NON_DIAGNOSTIC}`,
    schema: {
      type: Type.OBJECT,
      properties: {
        severityLabel: { type: Type.STRING, description: 'e.g. Critical: Bed Fall' },
        painadScore: { type: Type.INTEGER, description: 'PAINAD-informed estimate 0-10 from observable items only.' },
        incidentSummary: { type: Type.STRING, description: 'Concise 1-2 sentence clinical handoff summary of what was observed.' },
        immediateCaregiverSteps: { type: Type.STRING, description: 'Immediate non-diagnostic bedside safety checks.' },
        voiceSummary: { type: Type.STRING, description: 'One urgent but human spoken sentence under 20 words, like a colleague calling for help: bed, what happened in plain words, go now. No scores or jargon.' },
      },
      required: ['severityLabel', 'painadScore', 'incidentSummary', 'immediateCaregiverSteps', 'voiceSummary'],
    },
    gemmaShape:
      '{"severityLabel": "short label", "painadScore": 0-10, "incidentSummary": "1-2 sentences", "immediateCaregiverSteps": "short checklist", "voiceSummary": "1 urgent sentence under 20 words"}',
    normalize: normalizeCritical,
  };
}

function wrap(tier: Exclude<TriageTier, 'LOW'>, data: Record<string, unknown>) {
  if (tier === 'MEDIUM') return { tier, mediumOpinion: data } as const;
  if (tier === 'HIGH') return { tier, highAlert: data } as const;
  return { tier, criticalLog: data } as const;
}

/** Runs one prompt through Gemini -> Gemma -> local. Never throws. */
async function runChain(
  spec: TierSpec,
  local: () => Record<string, unknown>,
  deps: TriageDeps
): Promise<{ data: Record<string, unknown>; provider: AlertProvider; model: string; fallbackReason?: string }> {
  const reasons: string[] = [];

  if (geminiCoolingDown()) {
    reasons.push('Gemini rate-limited recently (cooling down 60 s)');
  } else {
    const ai = deps.gemini ? null : getGeminiClient();
    if (!deps.gemini && !ai) {
      reasons.push('GEMINI_API_KEY not configured');
    } else {
      try {
        let usedModel = GEMINI_MODEL;
        const text = deps.gemini
          ? await withTimeout(deps.gemini(spec), deps.geminiTimeoutMs ?? GEMINI_TIMEOUT_MS)
          : await (async () => {
              // The main model is sometimes "experiencing high demand" (503): try the
              // lighter Gemini models before leaving Gemini for Gemma.
              let lastErr: unknown;
              for (const model of geminiModels()) {
                try {
                  usedModel = model;
                  return await withTimeout(
                    ai!.models
                      .generateContent({
                        model,
                        contents: spec.contents,
                        config: {
                          systemInstruction: spec.systemInstruction,
                          ...(model === GEMINI_MODEL ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } } : {}),
                          responseMimeType: 'application/json',
                          responseSchema: spec.schema as never,
                        },
                      })
                      .then((r) => r.text ?? ''),
                    deps.geminiTimeoutMs ?? GEMINI_TIMEOUT_MS
                  );
                } catch (err) {
                  lastErr = err;
                  const status = toGeminiError(err).status;
                  if (status === 429 || (status >= 400 && status < 500 && status !== 404)) break;
                }
              }
              throw lastErr;
            })();
        const parsed = spec.normalize(JSON.parse(text.trim() || '{}'));
        if (parsed) return { data: parsed, provider: 'gemini', model: usedModel };
        reasons.push('Gemini reply was incomplete');
      } catch (err) {
        const e = err instanceof SyntaxError ? new GeminiError('Gemini reply was not valid JSON.', 502) : toGeminiError(err);
        if (e.status === 429) startCooldown();
        reasons.push(e.message);
      }
    }
  }

  if (gemmaAvailable()) {
    try {
      const raw = await callGemmaJson(spec.systemInstruction, spec.contents, spec.gemmaShape, deps.gemmaOptions);
      const parsed = spec.normalize(raw);
      if (parsed) return { data: parsed, provider: 'gemma', model: gemmaModel(), fallbackReason: reasons.join('; ') };
      reasons.push('Gemma reply was incomplete');
    } catch (err) {
      reasons.push(err instanceof Error ? err.message : 'Gemma failed');
    }
  } else {
    reasons.push('Gemma fallback not configured');
  }

  return { data: local(), provider: 'local', model: 'local-template', fallbackReason: reasons.join('; ') };
}

export async function runGeminiTriage(
  input: {
    signal: EdgeSignalPayload;
    tier: Exclude<TriageTier, 'LOW'>;
    triggeredSignals: string[];
    bedId: string;
  },
  deps: TriageDeps = {}
): Promise<GeminiTriageResult> {
  const spec = buildSpec(input.tier, buildTelemetryContext(input));
  const result = await runChain(spec, () => localResult(input.tier, input), deps);
  return {
    ...wrap(input.tier, result.data),
    provider: result.provider,
    model: result.model,
    ...(result.fallbackReason ? { fallbackReason: result.fallbackReason } : {}),
  };
}

// ------------------------------------------------------------------------- handover

export interface HandoverNote {
  bedId: string;
  generatedAt: string;
  source: 'gemini' | 'gemma' | 'local-fallback';
  periodHours: number;
  situation: string;
  background: string;
  assessment: string;
  recommendation: string;
  eventCount: number;
  fallbackReason?: string;
}

function describeDecision(d: PipelineDecision): string {
  const time = new Date(d.at).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
  const label = d.anomalyType ?? 'signal';
  const ack = d.acknowledgedAt
    ? `, acknowledged after ${Math.round((Date.parse(d.acknowledgedAt) - Date.parse(d.at)) / 1000)}s`
    : '';
  return `${time} ${d.tier} ${label} (${d.outcome})${ack}: ${d.summaryReason}`;
}

/** Deterministic SBAR from the event log: works offline and when every model is down. */
export function buildLocalHandover(bedId: string, log: PipelineDecision[], periodHours: number): HandoverNote {
  const alerts = log.filter((d) => d.outcome === 'ALERTED');
  const critical = alerts.filter((d) => d.tier === 'CRITICAL');
  const resolved = log.filter((d) => d.outcome === 'RESOLVED_RESPONDED').length;
  const suppressed = log.filter((d) => d.outcome === 'SUPPRESSED_BEDTIME').length;
  const unacked = alerts.filter((d) => !d.acknowledgedAt).length;
  const last = log[log.length - 1];

  return {
    bedId,
    generatedAt: new Date().toISOString(),
    source: 'local-fallback',
    periodHours,
    eventCount: log.length,
    situation:
      log.length === 0
        ? `No events recorded for ${bedId} in the last ${periodHours} h.`
        : `${alerts.length} nurse alert(s) for ${bedId} in the last ${periodHours} h, ${critical.length} critical. Most recent: ${describeDecision(last)}.`,
    background: `${resolved} stillness episode(s) resolved by the check-in prompt (patient responded); ${suppressed} suppressed as sleep during Bedtime Mode.`,
    assessment: critical.length > 0 ? `Critical events: ${critical.map(describeDecision).join(' | ')}` : 'No critical events this period.',
    recommendation:
      unacked > 0
        ? `${unacked} alert(s) were never acknowledged; review the bedside. Continue monitoring.`
        : 'All alerts acknowledged. Continue routine monitoring.',
  };
}

export async function runHandoverSummary(
  bedId: string,
  log: PipelineDecision[],
  periodHours: number,
  deps: TriageDeps = {}
): Promise<HandoverNote> {
  const fallback = buildLocalHandover(bedId, log, periodHours);
  if (log.length === 0) return fallback;

  const eventLines = log.slice(-60).map(describeDecision).join('\n');
  const spec: TierSpec = {
    contents: `Write an SBAR nursing shift-handover note for ${bedId} covering the last ${periodHours} hours, using ONLY these monitoring events:\n\n${eventLines}\n\nCounts: ${fallback.background}`,
    systemInstruction: `You write SBAR handover notes for nurses from camera-monitoring event logs. Use only facts in the log; never invent vitals, medications or diagnoses. Each field 1-2 short sentences. ${NON_DIAGNOSTIC}`,
    schema: {
      type: Type.OBJECT,
      properties: {
        situation: { type: Type.STRING },
        background: { type: Type.STRING },
        assessment: { type: Type.STRING },
        recommendation: { type: Type.STRING },
      },
      required: ['situation', 'background', 'assessment', 'recommendation'],
    },
    gemmaShape: '{"situation": "...", "background": "...", "assessment": "...", "recommendation": "..."}',
    normalize: (raw) => {
      const out = {
        situation: str(raw.situation, 600),
        background: str(raw.background, 600),
        assessment: str(raw.assessment, 600),
        recommendation: str(raw.recommendation, 600),
      };
      return out.situation && out.background && out.assessment && out.recommendation ? out : null;
    },
  };
  const result = await runChain(spec, () => ({ ...fallback }), deps);
  if (result.provider === 'local') return { ...fallback, fallbackReason: result.fallbackReason };
  return {
    ...fallback,
    ...(result.data as Pick<HandoverNote, 'situation' | 'background' | 'assessment' | 'recommendation'>),
    source: result.provider,
    ...(result.fallbackReason ? { fallbackReason: result.fallbackReason } : {}),
  };
}
