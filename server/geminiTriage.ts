/**
 * Gemini calls for the pipeline: MEDIUM second opinion, HIGH PAINAD-informed alert,
 * CRITICAL background incident log, and the SBAR shift-handover note.
 *
 * Used by both POST /api/triage/gemini and the PipelineEngine, so the wording of every
 * alert comes from one place. Gemini never decides the tier: local rules already did.
 */

import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type { EdgeSignalPayload, TriageTier } from '../src/types/telemetry';
import type { PipelineDecision } from './pipelineEngine';

export const GEMINI_MODEL = 'gemini-4-hydrogen';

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
      if (status && status >= 400 && status < 500 && status !== 429) throw err;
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
  if (status === 429) return new GeminiError('Gemini API rate limit reached. Retry shortly.', 429);
  return new GeminiError(errorObj?.message || 'Unable to reach Gemini API for triage assessment.', 502);
}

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
  const lines = [
    `Bed: ${bedId}`,
    `Tier: ${tier}`,
    `Camera mode: ${signal.camera_mode ?? 'webcam_with_mic'}`,
  ];
  if (signal.anomaly_type && signal.anomaly_type !== 'NORMAL') {
    lines.push(`Detected event: ${signal.anomaly_type}`);
  }
  lines.push(`movement_velocity: ${signal.movement_velocity} (0.0-1.0 upper-body agitation scale)`);
  lines.push(`duration_sec: ${signal.duration_sec} seconds sustained`);
  if (typeof signal.vertical_drop === 'number') {
    lines.push(`vertical_drop: ${signal.vertical_drop} (fraction of frame height in 1 s; > 0.25 = slump or fall)`);
  }
  if (typeof signal.in_bed_zone === 'boolean') {
    lines.push(`in_bed_zone: ${signal.in_bed_zone}`);
  }
  if (typeof signal.stillness_sec === 'number') {
    lines.push(`stillness_sec: ${signal.stillness_sec} seconds without movement`);
  }
  if (signal.stimulus_result) {
    lines.push(`Active Stimulus Check result: ${signal.stimulus_result}`);
  }
  if (isMicless(signal)) {
    lines.push(
      'Audio: NOT AVAILABLE (mic-less camera). Do not infer vocalization; PAINAD negativeVocalization must be 0 and noted as not observable.'
    );
  } else {
    lines.push(
      `audio_pitch_hz: ${signal.audio_pitch_hz} Hz (baseline ~85-180 Hz; distress >= 300 Hz; acute >= 400 Hz)`
    );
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
  'Never diagnose. Give calm, concise, observable, non-diagnostic caregiver guidance only. The tier was already decided by local rules; do not change it.';

export type GeminiTriageResult =
  | { tier: 'MEDIUM'; mediumOpinion: unknown }
  | { tier: 'HIGH'; highAlert: unknown }
  | { tier: 'CRITICAL'; criticalLog: unknown };

export async function runGeminiTriage(input: {
  signal: EdgeSignalPayload;
  tier: Exclude<TriageTier, 'LOW'>;
  triggeredSignals: string[];
  bedId: string;
}): Promise<GeminiTriageResult> {
  const ai = getGeminiClient();
  if (!ai) {
    throw new GeminiError(
      'GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets to enable Gemini clinical verification and PAINAD alerts.',
      503
    );
  }
  const telemetryContext = buildTelemetryContext(input);

  try {
    if (input.tier === 'MEDIUM') {
      const response = await generateWithRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: `Review this ambiguous non-verbal patient telemetry and provide a concise non-diagnostic caregiver second opinion.\n\n${telemetryContext}`,
          config: {
            systemInstruction: `You are a clinical decision-support assistant for nurses monitoring non-verbal stroke, dementia, and ICU patients. ${NON_DIAGNOSTIC}`,
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                verdict: {
                  type: Type.STRING,
                  enum: ['MONITOR_CLOSELY', 'LIKELY_FALSE_POSITIVE', 'ESCALATE_TO_CAREGIVER'],
                },
                confidenceLabel: {
                  type: Type.STRING,
                  description: 'Short confidence label such as Moderate Confidence (74%).',
                },
                clinicalAssessment: {
                  type: Type.STRING,
                  description:
                    '1-2 concise sentences on whether these cues suggest transient artifact or emerging discomfort.',
                },
                recommendedObservation: {
                  type: Type.STRING,
                  description: '1 concise non-diagnostic bedside observation step for the nurse.',
                },
              },
              required: ['verdict', 'confidenceLabel', 'clinicalAssessment', 'recommendedObservation'],
            },
          },
        })
      );
      return { tier: 'MEDIUM', mediumOpinion: JSON.parse((response.text ?? '{}').trim()) };
    }

    if (input.tier === 'HIGH') {
      const response = await generateWithRetry(() =>
        ai.models.generateContent({
          model: GEMINI_MODEL,
          contents: `Generate a structured PAINAD-informed caregiver alert for this clear distress event in a non-verbal patient.\n\n${telemetryContext}`,
          config: {
            systemInstruction: `You are a caregiver alert generator using the PAINAD observational scale (0-10) as a screening guide, not a diagnosis. Score only items that are observable in the telemetry; unobservable items are 0. Suggest strictly non-diagnostic bedside checks (repositioning, airway/IV line check, comfort check, alerting the bedside nurse). Keep voiceSummary to exactly 1 spoken sentence under 25 words. ${NON_DIAGNOSTIC}`,
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                severityLabel: { type: Type.STRING, description: 'e.g. Moderate-Severe Distress.' },
                painadScore: { type: Type.INTEGER, description: 'PAINAD-informed estimate from 0 to 10.' },
                triggerEvidence: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                  description: '2-4 concise phrases stating the exact cues that fired.',
                },
                suggestedFirstCheck: {
                  type: Type.STRING,
                  description: 'Clear, actionable, non-diagnostic first bedside check.',
                },
                voiceSummary: {
                  type: Type.STRING,
                  description: 'Exactly 1 spoken sentence announcing bed, severity and the immediate check.',
                },
                painadBreakdown: {
                  type: Type.OBJECT,
                  properties: {
                    breathing: { type: Type.INTEGER },
                    negativeVocalization: { type: Type.INTEGER },
                    facialExpression: { type: Type.INTEGER },
                    bodyLanguage: { type: Type.INTEGER },
                    consolability: { type: Type.INTEGER },
                  },
                  required: [
                    'breathing',
                    'negativeVocalization',
                    'facialExpression',
                    'bodyLanguage',
                    'consolability',
                  ],
                },
              },
              required: [
                'severityLabel',
                'painadScore',
                'triggerEvidence',
                'suggestedFirstCheck',
                'voiceSummary',
                'painadBreakdown',
              ],
            },
          },
        })
      );
      return { tier: 'HIGH', highAlert: JSON.parse((response.text ?? '{}').trim()) };
    }

    const response = await generateWithRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: `Log this CRITICAL emergency event (the local alarm has already fired) for clinical handoff and chart documentation.\n\n${telemetryContext}`,
        config: {
          systemInstruction: `You are a clinical incident logger. The local emergency alarm has already fired. Produce a concise incident log entry and an immediate non-diagnostic caregiver safety checklist. For BED_FALL focus on safe assessment before moving the patient; for UNRESPONSIVE focus on checking responsiveness and breathing and calling the rapid response team per local protocol. ${NON_DIAGNOSTIC}`,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              severityLabel: { type: Type.STRING, description: 'e.g. Critical: Bed Fall' },
              painadScore: {
                type: Type.INTEGER,
                description: 'PAINAD-informed estimate 0-10 from observable items only.',
              },
              incidentSummary: {
                type: Type.STRING,
                description: 'Concise 1-2 sentence clinical handoff summary of what was observed.',
              },
              immediateCaregiverSteps: {
                type: Type.STRING,
                description: 'Immediate non-diagnostic bedside safety checks.',
              },
              voiceSummary: {
                type: Type.STRING,
                description: '1 urgent spoken sentence under 20 words for hands-free alert.',
              },
            },
            required: [
              'severityLabel',
              'painadScore',
              'incidentSummary',
              'immediateCaregiverSteps',
              'voiceSummary',
            ],
          },
        },
      })
    );
    return { tier: 'CRITICAL', criticalLog: JSON.parse((response.text ?? '{}').trim()) };
  } catch (err) {
    throw toGeminiError(err);
  }
}

// ------------------------------------------------------------------ handover

export interface HandoverNote {
  bedId: string;
  generatedAt: string;
  source: 'gemini' | 'local-fallback';
  periodHours: number;
  situation: string;
  background: string;
  assessment: string;
  recommendation: string;
  eventCount: number;
}

function describeDecision(d: PipelineDecision): string {
  const time = new Date(d.at).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
  const label = d.anomalyType ?? 'signal';
  const ack = d.acknowledgedAt
    ? `, acknowledged after ${Math.round((Date.parse(d.acknowledgedAt) - Date.parse(d.at)) / 1000)}s`
    : '';
  return `${time} ${d.tier} ${label} (${d.outcome})${ack}: ${d.summaryReason}`;
}

/** Deterministic SBAR from the event log: works offline and when Gemini is down. */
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
    assessment:
      critical.length > 0
        ? `Critical events: ${critical.map(describeDecision).join(' | ')}`
        : 'No critical events this period.',
    recommendation:
      unacked > 0
        ? `${unacked} alert(s) were never acknowledged; review the bedside. Continue monitoring.`
        : 'All alerts acknowledged. Continue routine monitoring.',
  };
}

export async function runHandoverSummary(
  bedId: string,
  log: PipelineDecision[],
  periodHours: number
): Promise<HandoverNote> {
  const fallback = buildLocalHandover(bedId, log, periodHours);
  const ai = getGeminiClient();
  if (!ai || log.length === 0) return fallback;

  const eventLines = log.slice(-60).map(describeDecision).join('\n');
  try {
    const response = await generateWithRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: `Write an SBAR nursing shift-handover note for ${bedId} covering the last ${periodHours} hours, using ONLY these monitoring events:\n\n${eventLines}\n\nCounts: ${fallback.background}`,
        config: {
          systemInstruction: `You write SBAR handover notes for nurses from camera-monitoring event logs. Use only facts in the log; never invent vitals, medications or diagnoses. Each field 1-2 short sentences. ${NON_DIAGNOSTIC}`,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              situation: { type: Type.STRING },
              background: { type: Type.STRING },
              assessment: { type: Type.STRING },
              recommendation: { type: Type.STRING },
            },
            required: ['situation', 'background', 'assessment', 'recommendation'],
          },
        },
      })
    );
    const parsed = JSON.parse((response.text ?? '{}').trim()) as Partial<HandoverNote>;
    return {
      ...fallback,
      source: 'gemini',
      situation: parsed.situation || fallback.situation,
      background: parsed.background || fallback.background,
      assessment: parsed.assessment || fallback.assessment,
      recommendation: parsed.recommendation || fallback.recommendation,
    };
  } catch {
    return fallback;
  }
}
