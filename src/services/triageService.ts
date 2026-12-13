import { apiFetch } from './remoteClient';
import type {
  AudioPitchAssessment,
  ClassifierResult,
  CriticalBackgroundLog,
  DemoScenario,
  EdgeSignalPayload,
  HighPainadAlert,
  MediumGeminiOpinion,
  TriageTier,
} from '../types/telemetry';

/**
 * ============================================================================
 * NEUROPULSE CARE — MODULAR 4-TIER TRIAGE CLASSIFIER SERVICE
 * ============================================================================
 *
 * ADAPTION API PLUG-IN ARCHITECTURE:
 * This service isolates local rule-based classification behind a clean adapter
 * interface (`TriageClassifierAdapter`). When your Adaption model endpoint is
 * ready, implement an `adaptionClassifierAdapter` that POSTs the locked
 * `EdgeSignalPayload` JSON to your endpoint and maps the response into a
 * `ClassifierResult`, then swap `activeClassifierAdapter` below.
 *
 * Locked Edge JSON Input Contract (Python MediaPipe + Audio Edge Script):
 * {
 *   "grimace_score": 0.0,      // 0.0 to 1.0 facial AU grimace intensity
 *   "movement_velocity": 0.0,  // 0.0 to 1.0 limb/torso agitation velocity
 *   "audio_pitch_hz": 0,       // Fundamental vocalization pitch in Hz
 *   "duration_sec": 0          // Sustained anomaly duration in seconds
 * }
 */

export const ALERT_THRESHOLD_SCORE = 45;

export const CLINICAL_THRESHOLDS = {
  // Tier 4 — CRITICAL (Local zero-latency emergency bypass)
  criticalMovementVelocity: 0.85,
  criticalAudioPitchHz: 400,
  criticalDurationSec: 10,

  // Tier 3 — HIGH (Multi-signal clear discomfort -> Gemini PAINAD + Voice)
  highGrimaceScore: 0.70,
  highMovementVelocity: 0.55,
  highAudioPitchHz: 300,
  highDurationSec: 8,

  // Tier 2 — MEDIUM (Ambiguous cues -> Gemini second opinion)
  mediumGrimaceScore: 0.35,
  mediumMovementVelocity: 0.30,
  mediumAudioPitchHz: 210,
  mediumDurationSec: 5,
} as const;

export const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: 'low-resting',
    tier: 'LOW',
    buttonLabel: 'Simulate Low (Resting)',
    shortDesc: 'Calm baseline · logged quietly',
    payload: {
      grimace_score: 0.12,
      movement_velocity: 0.08,
      audio_pitch_hz: 110,
      duration_sec: 3,
    },
  },
  {
    id: 'medium-possible',
    tier: 'MEDIUM',
    buttonLabel: 'Simulate Medium (Possible Discomfort)',
    shortDesc: 'Ambiguous cues · Gemini verification',
    payload: {
      grimace_score: 0.55,
      movement_velocity: 0.35,
      audio_pitch_hz: 240,
      duration_sec: 6,
    },
  },
  {
    id: 'high-clear-pain',
    tier: 'HIGH',
    buttonLabel: 'Simulate High (Clear Pain)',
    shortDesc: 'Multi-signal · PAINAD + voice alert',
    payload: {
      grimace_score: 0.84,
      movement_velocity: 0.62,
      audio_pitch_hz: 360,
      duration_sec: 12,
    },
  },
  {
    id: 'critical-distress',
    tier: 'CRITICAL',
    buttonLabel: 'Simulate Critical (Extreme Distress)',
    shortDesc: 'Zero-latency alarm + background log',
    payload: {
      grimace_score: 0.92,
      movement_velocity: 0.94,
      audio_pitch_hz: 490,
      duration_sec: 15,
    },
  },
];

export interface PayloadValidationResult {
  valid: boolean;
  payload?: EdgeSignalPayload;
  error?: string;
}

/**
 * Strictly validates the locked edge JSON contract before entering the triage pipeline.
 */
export function validateEdgePayload(input: unknown): PayloadValidationResult {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return {
      valid: false,
      error: 'Payload must be a JSON object with grimace_score, movement_velocity, audio_pitch_hz, and duration_sec.',
    };
  }

  const obj = input as Record<string, unknown>;
  const requiredKeys: (keyof EdgeSignalPayload)[] = [
    'grimace_score',
    'movement_velocity',
    'audio_pitch_hz',
    'duration_sec',
  ];

  for (const key of requiredKeys) {
    if (!(key in obj)) {
      return { valid: false, error: `Missing required field "${key}".` };
    }
    const value = obj[key];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      return { valid: false, error: `Field "${key}" must be a finite number.` };
    }
  }

  const grimace = obj.grimace_score as number;
  const movement = obj.movement_velocity as number;
  const pitch = obj.audio_pitch_hz as number;
  const duration = obj.duration_sec as number;

  if (grimace < 0 || grimace > 1) {
    return { valid: false, error: 'grimace_score must be between 0.0 and 1.0.' };
  }
  if (movement < 0 || movement > 1) {
    return { valid: false, error: 'movement_velocity must be between 0.0 and 1.0.' };
  }
  if (pitch < 0 || pitch > 5000) {
    return { valid: false, error: 'audio_pitch_hz must be between 0 and 5000 Hz.' };
  }
  if (duration < 0 || duration > 86400) {
    return { valid: false, error: 'duration_sec must be between 0 and 86400 seconds.' };
  }

  return {
    valid: true,
    payload: {
      grimace_score: Number(grimace.toFixed(3)),
      movement_velocity: Number(movement.toFixed(3)),
      audio_pitch_hz: Math.round(pitch),
      duration_sec: Number(duration.toFixed(1)),
    },
  };
}

/**
 * Classifies vocalization pitch (Hz) into clinical acoustic bands for ICU display.
 */
export function classifyAudioPitch(audioPitchHz: number): AudioPitchAssessment {
  const clamped = Math.max(0, audioPitchHz);
  const normalized = Math.min(1, clamped / 550);

  if (clamped >= CLINICAL_THRESHOLDS.criticalAudioPitchHz) {
    return {
      level: 'ACUTE',
      label: 'Acute Vocal Distress',
      normalized,
    };
  }
  if (clamped >= CLINICAL_THRESHOLDS.highAudioPitchHz) {
    return {
      level: 'ANOMALY',
      label: 'High-Pitch Anomaly',
      normalized,
    };
  }
  if (clamped >= CLINICAL_THRESHOLDS.mediumAudioPitchHz) {
    return {
      level: 'ELEVATED',
      label: 'Elevated Vocalization',
      normalized,
    };
  }
  return {
    level: 'NORMAL',
    label: clamped === 0 ? 'Silent / Ambient' : 'Baseline Vocal Range',
    normalized,
  };
}

/**
 * Computes a normalized 0-100 composite discomfort index for the live timeline chart.
 * Weighted across facial grimace (40%), movement agitation (30%), vocal pitch anomaly (20%),
 * and sustained duration factor (10%).
 */
export function computeDiscomfortIndex(signal: EdgeSignalPayload): number {
  const grimaceComponent = Math.min(1, Math.max(0, signal.grimace_score)) * 40;
  const movementComponent = Math.min(1, Math.max(0, signal.movement_velocity)) * 30;
  const pitchRatio = Math.min(1, Math.max(0, (signal.audio_pitch_hz - 95) / 405));
  const pitchComponent = pitchRatio * 20;
  const durationRatio = Math.min(1, Math.max(0, signal.duration_sec / 15));
  const durationComponent = durationRatio * 10;

  return Math.round(
    Math.min(100, Math.max(0, grimaceComponent + movementComponent + pitchComponent + durationComponent))
  );
}

/**
 * Builds human-readable trigger evidence strings from the locked edge signal payload.
 */
export function extractTriggerEvidence(signal: EdgeSignalPayload): string[] {
  const evidence: string[] = [];

  if (signal.grimace_score >= CLINICAL_THRESHOLDS.highGrimaceScore) {
    evidence.push(`Face: Strong grimace (${signal.grimace_score.toFixed(2)})`);
  } else if (signal.grimace_score >= CLINICAL_THRESHOLDS.mediumGrimaceScore) {
    evidence.push(`Face: Moderate grimace (${signal.grimace_score.toFixed(2)})`);
  }

  if (signal.movement_velocity > CLINICAL_THRESHOLDS.criticalMovementVelocity) {
    evidence.push(`Movement: Severe agitation (${signal.movement_velocity.toFixed(2)})`);
  } else if (signal.movement_velocity >= CLINICAL_THRESHOLDS.highMovementVelocity) {
    evidence.push(`Movement: Elevated restlessness (${signal.movement_velocity.toFixed(2)})`);
  } else if (signal.movement_velocity >= CLINICAL_THRESHOLDS.mediumMovementVelocity) {
    evidence.push(`Movement: Moderate activity (${signal.movement_velocity.toFixed(2)})`);
  }

  if (signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.criticalAudioPitchHz) {
    evidence.push(`Sound: Acute pitch spike (${signal.audio_pitch_hz} Hz)`);
  } else if (signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.highAudioPitchHz) {
    evidence.push(`Sound: Distress vocalization (${signal.audio_pitch_hz} Hz)`);
  } else if (signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz) {
    evidence.push(`Sound: Elevated pitch (${signal.audio_pitch_hz} Hz)`);
  }

  if (signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec) {
    evidence.push(`Duration: Sustained ${signal.duration_sec}s`);
  } else if (signal.duration_sec >= CLINICAL_THRESHOLDS.mediumDurationSec) {
    evidence.push(`Duration: Persistent ${signal.duration_sec}s`);
  }

  return evidence;
}

/**
 * Core deterministic 4-tier local classifier.
 *
 * Tier 4 (CRITICAL): Sustained movement_velocity > 0.85 + high audio_pitch_hz (>= 400 Hz)
 *                    for >= 10s -> Bypass cloud latency immediately.
 * Tier 3 (HIGH):     Clear multi-signal discomfort (>= 2 high cues for >= 8s, or extreme
 *                    grimace >= 0.80 paired with another elevated cue for >= 10s).
 * Tier 2 (MEDIUM):   Ambiguous single/moderate cues -> Escalate to Gemini second opinion.
 * Tier 1 (LOW):      Normal baseline -> Ignore alert, log quietly to save compute & privacy.
 */
export function classifyEdgeSignal(signal: EdgeSignalPayload): ClassifierResult {
  const discomfortIndex = computeDiscomfortIndex(signal);
  const triggeredSignals = extractTriggerEvidence(signal);

  const isCritical =
    signal.movement_velocity > CLINICAL_THRESHOLDS.criticalMovementVelocity &&
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.criticalAudioPitchHz &&
    signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec;

  if (isCritical) {
    return {
      tier: 'CRITICAL',
      discomfortIndex,
      triggeredSignals,
      summaryReason:
        'Sustained extreme agitation (>0.85) with acute vocal pitch (>=400 Hz) for >=10s. Cloud latency bypassed.',
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: true,
    };
  }

  const highCueCount = [
    signal.grimace_score >= CLINICAL_THRESHOLDS.highGrimaceScore,
    signal.movement_velocity >= CLINICAL_THRESHOLDS.highMovementVelocity,
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.highAudioPitchHz,
  ].filter(Boolean).length;

  const isHigh =
    (highCueCount >= 2 && signal.duration_sec >= CLINICAL_THRESHOLDS.highDurationSec) ||
    (signal.grimace_score >= 0.8 &&
      (signal.movement_velocity >= CLINICAL_THRESHOLDS.mediumMovementVelocity ||
        signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz) &&
      signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec);

  if (isHigh) {
    return {
      tier: 'HIGH',
      discomfortIndex,
      triggeredSignals,
      summaryReason:
        'Multi-signal discomfort detected across facial, movement, and/or acoustic channels. Escalating for PAINAD clinical alert.',
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: false,
    };
  }

  const isMedium =
    signal.grimace_score >= CLINICAL_THRESHOLDS.mediumGrimaceScore ||
    signal.movement_velocity >= CLINICAL_THRESHOLDS.mediumMovementVelocity ||
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz ||
    discomfortIndex >= ALERT_THRESHOLD_SCORE;

  if (isMedium) {
    return {
      tier: 'MEDIUM',
      discomfortIndex,
      triggeredSignals,
      summaryReason:
        'Ambiguous or moderate discomfort indicators detected. Requesting Gemini clinical verification.',
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: false,
    };
  }

  return {
    tier: 'LOW',
    discomfortIndex,
    triggeredSignals: [],
    summaryReason:
      'Normal resting baseline within tolerance. Logged quietly locally to preserve privacy and compute.',
    classifierSource: 'local-rules-v1',
    requiresGemini: false,
    bypassCloudLatency: false,
  };
}

export const ADAPTION_RESPONSES_ENDPOINT = 'https://api.prod.adaptionlabs.ai/api/v1/responses';
const ADAPTION_UNCONFIGURED_CACHE_MS = 30_000;
const ADAPTION_TRANSIENT_BACKOFF_MS = 5_000;

export interface ClassifyWithAdaptionOptions {
  timeoutMs?: number;
  apiKey?: string;
  modelId?: string;
  endpointUrl?: string;
}

let browserAdaptionSkipUntil = 0;

export function markAdaptionUnconfigured(ttlMs = ADAPTION_UNCONFIGURED_CACHE_MS): void {
  browserAdaptionSkipUntil = Date.now() + Math.max(0, ttlMs);
}

export function resetAdaptionClassifierCache(): void {
  browserAdaptionSkipUntil = 0;
}

export function syncAdaptionHealthStatus(
  health?: { adaptionConfigured?: unknown } | null
): void {
  if (!health || typeof health.adaptionConfigured !== 'boolean') return;
  if (health.adaptionConfigured) {
    resetAdaptionClassifierCache();
  } else {
    markAdaptionUnconfigured(ADAPTION_UNCONFIGURED_CACHE_MS);
  }
}

function readEnvVar(name: string): string | undefined {
  if (typeof process === 'undefined' || !process.env) return undefined;
  const val = process.env[name];
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : undefined;
}

function normalizeTierLabel(value: unknown): TriageTier | null {
  if (typeof value !== 'string') return null;
  const upper = value.trim().toUpperCase();
  if (upper === 'LOW' || upper === 'MEDIUM' || upper === 'HIGH' || upper === 'CRITICAL') {
    return upper;
  }
  return null;
}

function parseAdaptionTierFromText(raw: string): TriageTier | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  const direct = normalizeTierLabel(trimmed);
  if (direct) return direct;

  // Attempt JSON extraction (full object or embedded JSON block)
  const jsonCandidate =
    trimmed.startsWith('{') && trimmed.endsWith('}')
      ? trimmed
      : trimmed.match(/\{[\s\S]*?\}/)?.[0];
  if (jsonCandidate) {
    try {
      const parsed = JSON.parse(jsonCandidate) as Record<string, unknown>;
      const fromJson = normalizeTierLabel(parsed.tier ?? parsed.label ?? parsed.severity);
      if (fromJson) return fromJson;
    } catch {
      // Fall through to regex matching
    }
  }

  const wordMatch = trimmed.match(/\b(CRITICAL|HIGH|MEDIUM|LOW)\b/i);
  return wordMatch ? normalizeTierLabel(wordMatch[1]) : null;
}

function extractAdaptionTier(data: unknown): TriageTier | null {
  if (!data) return null;
  if (typeof data === 'string') {
    return parseAdaptionTierFromText(data);
  }
  if (typeof data !== 'object') return null;

  const obj = data as Record<string, unknown>;
  const directTier = normalizeTierLabel(obj.tier);
  if (directTier) return directTier;

  if (typeof obj.output_text === 'string') {
    const parsed = parseAdaptionTierFromText(obj.output_text);
    if (parsed) return parsed;
  }

  if (typeof obj.rawOutput === 'string') {
    const parsed = parseAdaptionTierFromText(obj.rawOutput);
    if (parsed) return parsed;
  }

  if (Array.isArray(obj.output)) {
    for (const item of obj.output) {
      if (!item || typeof item !== 'object') continue;
      const itemObj = item as Record<string, unknown>;
      if (typeof itemObj.text === 'string') {
        const parsed = parseAdaptionTierFromText(itemObj.text);
        if (parsed) return parsed;
      }
      if (Array.isArray(itemObj.content)) {
        for (const part of itemObj.content) {
          if (!part || typeof part !== 'object') continue;
          const partObj = part as Record<string, unknown>;
          const candidateText = partObj.text ?? partObj.output_text;
          if (typeof candidateText === 'string') {
            const parsed = parseAdaptionTierFromText(candidateText);
            if (parsed) return parsed;
          }
        }
      }
    }
  }

  if (Array.isArray(obj.choices) && obj.choices.length > 0) {
    const first = obj.choices[0] as { message?: { content?: unknown }; text?: unknown };
    if (typeof first?.message?.content === 'string') {
      const parsed = parseAdaptionTierFromText(first.message.content);
      if (parsed) return parsed;
    }
    if (typeof first?.text === 'string') {
      const parsed = parseAdaptionTierFromText(first.text);
      if (parsed) return parsed;
    }
  }

  return null;
}

function buildAdaptionSummaryReason(tier: TriageTier): string {
  switch (tier) {
    case 'CRITICAL':
      return 'Adaption model detected sustained extreme distress. Cloud latency bypassed.';
    case 'HIGH':
      return 'Adaption model detected multi-signal discomfort across facial, movement, and/or vocal channels. Escalating for PAINAD clinical alert.';
    case 'MEDIUM':
      return 'Adaption model flagged moderate or ambiguous discomfort indicators. Requesting Gemini clinical verification.';
    default:
      return 'Adaption model confirmed normal resting baseline within tolerance.';
  }
}

export function buildClassifierResultFromTier(
  tier: TriageTier,
  signal: EdgeSignalPayload,
  classifierSource: ClassifierResult['classifierSource']
): ClassifierResult {
  return {
    tier,
    discomfortIndex: computeDiscomfortIndex(signal),
    triggeredSignals: tier === 'LOW' ? [] : extractTriggerEvidence(signal),
    summaryReason: buildAdaptionSummaryReason(tier),
    classifierSource,
    requiresGemini: tier !== 'LOW',
    bypassCloudLatency: tier === 'CRITICAL',
  };
}

/**
 * Classifies the locked 4-field EdgeSignalPayload using Adaption Labs Responses API
 * (in Node/server environments or when direct options are supplied) or the server proxy
 * `/api/adaption/classify` (in browser environments so API keys stay server-side).
 * Automatically falls back to deterministic `classifyEdgeSignal` on missing config,
 * timeout, error, or unparseable response.
 */
export async function classifyWithAdaption(
  signal: EdgeSignalPayload,
  options: ClassifyWithAdaptionOptions = {}
): Promise<ClassifierResult> {
  const timeoutMs = options.timeoutMs ?? 3000;
  const hasDirectOverrides = Boolean(
    options.apiKey !== undefined ||
      options.modelId !== undefined ||
      options.endpointUrl !== undefined
  );
  const useBrowserProxy = typeof window !== 'undefined' && !hasDirectOverrides;

  if (useBrowserProxy) {
    if (Date.now() < browserAdaptionSkipUntil) {
      return classifyEdgeSignal(signal);
    }

    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await apiFetch('/api/adaption/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(signal),
        signal: controller.signal,
      });
      const data = (await response.json().catch(() => ({}))) as {
        fallback?: boolean;
        reason?: string;
        tier?: unknown;
        rawOutput?: unknown;
      };

      if (!response.ok || data.fallback) {
        const isUnconfigured =
          typeof data.reason === 'string' &&
          /not configured|ADAPTION_MODEL_ID|ADAPTION_API_KEY/i.test(data.reason);
        markAdaptionUnconfigured(
          isUnconfigured ? ADAPTION_UNCONFIGURED_CACHE_MS : ADAPTION_TRANSIENT_BACKOFF_MS
        );
        return classifyEdgeSignal(signal);
      }

      const tier = extractAdaptionTier(data);
      if (!tier) {
        return classifyEdgeSignal(signal);
      }
      return buildClassifierResultFromTier(tier, signal, 'adaption-api');
    } catch {
      markAdaptionUnconfigured(ADAPTION_TRANSIENT_BACKOFF_MS);
      return classifyEdgeSignal(signal);
    } finally {
      window.clearTimeout(timer);
    }
  }

  const apiKey = (options.apiKey ?? readEnvVar('ADAPTION_API_KEY'))?.trim();
  const modelId = (options.modelId ?? readEnvVar('ADAPTION_MODEL_ID'))?.trim();
  const endpointUrl = (
    options.endpointUrl ??
    readEnvVar('ADAPTION_RESPONSES_URL') ??
    ADAPTION_RESPONSES_ENDPOINT
  ).trim();

  if (!apiKey || !modelId) {
    return classifyEdgeSignal(signal);
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(endpointUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: modelId,
        input: [
          'Classify this non-verbal ICU patient telemetry into exactly one PAINAD-aligned triage tier: LOW, MEDIUM, HIGH, or CRITICAL.',
          'Respond with JSON only: {"tier":"LOW|MEDIUM|HIGH|CRITICAL"}.',
          JSON.stringify(signal),
        ].join('\n'),
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      return classifyEdgeSignal(signal);
    }

    const data: unknown = await response.json().catch(() => null);
    const tier = extractAdaptionTier(data);
    if (!tier) {
      return classifyEdgeSignal(signal);
    }
    return buildClassifierResultFromTier(tier, signal, 'adaption-api');
  } catch {
    return classifyEdgeSignal(signal);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Plug-in Adapter Interface for swapping between Adaption Labs API and local rules.
 */
export interface TriageClassifierAdapter {
  name: 'local-rules-v1' | 'adaption-api';
  classify: (signal: EdgeSignalPayload) => Promise<ClassifierResult>;
}

export const localRuleClassifierAdapter: TriageClassifierAdapter = {
  name: 'local-rules-v1',
  async classify(signal: EdgeSignalPayload): Promise<ClassifierResult> {
    return classifyEdgeSignal(signal);
  },
};

export const adaptionClassifierAdapter: TriageClassifierAdapter = {
  name: 'adaption-api',
  async classify(signal: EdgeSignalPayload): Promise<ClassifierResult> {
    return classifyWithAdaption(signal);
  },
};

export let activeClassifierAdapter: TriageClassifierAdapter = adaptionClassifierAdapter;

export function setClassifierAdapter(adapter: TriageClassifierAdapter): void {
  activeClassifierAdapter = adapter;
}

export async function runClassifier(signal: EdgeSignalPayload): Promise<ClassifierResult> {
  return activeClassifierAdapter.classify(signal);
}

export interface GeminiTriageApiResponse {
  tier: Exclude<TriageTier, 'LOW'>;
  mediumOpinion?: MediumGeminiOpinion;
  highAlert?: HighPainadAlert;
  criticalLog?: CriticalBackgroundLog;
}

/**
 * Calls the server-side Gemini triage route (/api/triage/gemini).
 * Never exposes GEMINI_API_KEY to the browser.
 */
export async function requestGeminiTriage(params: {
  signal: EdgeSignalPayload;
  tier: Exclude<TriageTier, 'LOW'>;
  triggeredSignals: string[];
  bedId: string;
}): Promise<GeminiTriageApiResponse> {
  const response = await apiFetch('/api/triage/gemini', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });

  const data = (await response.json().catch(() => ({}))) as {
    error?: string;
  } & Partial<GeminiTriageApiResponse>;

  if (!response.ok) {
    throw new Error(data.error || `Gemini triage request failed (HTTP ${response.status}).`);
  }

  return data as GeminiTriageApiResponse;
}
