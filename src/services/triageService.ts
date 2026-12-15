import { apiFetch } from './remoteClient';
import type { AdaptiveThresholds } from './mediaTelemetryService';
import type {
  AnomalyType,
  AudioPitchAssessment,
  CameraMode,
  PostureLabel,
  ClassifierResult,
  StimulusResult,
  CriticalBackgroundLog,
  DemoScenario,
  EdgeSignalPayload,
  HighPainadAlert,
  MediumGeminiOpinion,
  TriageTier,
  VisionLevel,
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

  const v2 = validateV2Fields(obj);
  if (typeof v2 === 'string') {
    return { valid: false, error: v2 };
  }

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
      ...v2,
    },
  };
}

const VALID_ANOMALY_TYPES = new Set<AnomalyType>([
  'NORMAL',
  'BED_FALL',
  'SILENT_SLUMP',
  'AGITATION',
  'UNRESPONSIVE',
  'BED_EXIT_ATTEMPT',
]);
const VALID_POSTURES = new Set<PostureLabel>([
  'NORMAL',
  'BED_EXIT',
  'THRASHING',
  'RESTRICTED_GUARDING',
  'SLUMP',
  'LYING_ON_FLOOR',
  'SITTING_UP',
  'EDGE_OF_BED',
]);
const VALID_CAMERA_MODES = new Set<CameraMode>(['cctv_vision_only', 'webcam_with_mic']);
const VALID_STIMULUS_RESULTS = new Set<StimulusResult>(['PENDING', 'RESPONDED', 'NO_RESPONSE']);
const VALID_VISION_LEVELS = new Set<VisionLevel>(['none', 'mild', 'moderate', 'severe', 'critical']);

/**
 * Validates the optional V2 fields. Returns only the fields that were sent (so V1 payloads
 * stay exactly 4 fields), or an error string. Unknown extra keys are dropped.
 */
function validateV2Fields(obj: Record<string, unknown>): Partial<EdgeSignalPayload> | string {
  const out: Partial<EdgeSignalPayload> = {};

  if (obj.timestamp !== undefined) {
    if (typeof obj.timestamp !== 'string' || Number.isNaN(Date.parse(obj.timestamp))) {
      return 'timestamp must be an ISO 8601 date string.';
    }
    out.timestamp = obj.timestamp;
  }
  if (obj.camera_mode !== undefined) {
    if (!VALID_CAMERA_MODES.has(obj.camera_mode as CameraMode)) {
      return 'camera_mode must be "cctv_vision_only" or "webcam_with_mic".';
    }
    out.camera_mode = obj.camera_mode as CameraMode;
  }
  if (obj.vertical_drop !== undefined) {
    const v = obj.vertical_drop;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < -1 || v > 1) {
      return 'vertical_drop must be a number between -1.0 and 1.0 (fraction of frame height).';
    }
    out.vertical_drop = Number(v.toFixed(3));
  }
  if (obj.in_bed_zone !== undefined) {
    if (typeof obj.in_bed_zone !== 'boolean') {
      return 'in_bed_zone must be true or false.';
    }
    out.in_bed_zone = obj.in_bed_zone;
  }
  if (obj.stillness_sec !== undefined) {
    const v = obj.stillness_sec;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 86400) {
      return 'stillness_sec must be between 0 and 86400 seconds.';
    }
    out.stillness_sec = Number(v.toFixed(1));
  }
  if (obj.anomaly_type !== undefined) {
    const label = typeof obj.anomaly_type === 'string' ? obj.anomaly_type.trim().toUpperCase() : '';
    if (!VALID_ANOMALY_TYPES.has(label as AnomalyType)) {
      return 'anomaly_type must be one of NORMAL, BED_FALL, SILENT_SLUMP, AGITATION, UNRESPONSIVE.';
    }
    out.anomaly_type = label as AnomalyType;
  }
  if (obj.stimulus_result !== undefined) {
    const label =
      typeof obj.stimulus_result === 'string' ? obj.stimulus_result.trim().toUpperCase() : '';
    if (!VALID_STIMULUS_RESULTS.has(label as StimulusResult)) {
      return 'stimulus_result must be PENDING, RESPONDED, or NO_RESPONSE.';
    }
    out.stimulus_result = label as StimulusResult;
  }
  if (obj.posture_anomaly !== undefined && obj.posture_anomaly !== null) {
    const label =
      typeof obj.posture_anomaly === 'string' ? obj.posture_anomaly.trim().toUpperCase() : '';
    // Unknown posture labels are ignored rather than rejecting the whole reading.
    if (VALID_POSTURES.has(label as PostureLabel)) out.posture_anomaly = label as PostureLabel;
  }
  for (const key of ['breathing_confidence', 'event_confidence'] as const) {
    const v = obj[key];
    if (v !== undefined && v !== null) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) {
        return `${key} must be a number between 0.0 and 1.0.`;
      }
      out[key] = Number(v.toFixed(2));
    }
  }
  if (obj.respiration_bpm !== undefined && obj.respiration_bpm !== null) {
    const v = obj.respiration_bpm;
    if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 80) {
      return 'respiration_bpm must be between 0 and 80 breaths per minute.';
    }
    out.respiration_bpm = Number(v.toFixed(1));
  }
  if (obj.breathing_detected !== undefined && obj.breathing_detected !== null) {
    if (typeof obj.breathing_detected !== 'boolean') return 'breathing_detected must be true or false.';
    out.breathing_detected = obj.breathing_detected;
  }
  for (const key of ['extreme_motion_sec', 'multi_cue_sec'] as const) {
    const v = obj[key];
    if (v !== undefined && v !== null) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 86400) {
        return `${key} must be between 0 and 86400 seconds.`;
      }
      out[key] = Number(v.toFixed(1));
    }
  }
  if (obj.vision_level !== undefined && obj.vision_level !== null) {
    const level = typeof obj.vision_level === 'string' ? obj.vision_level.trim().toLowerCase() : '';
    if (VALID_VISION_LEVELS.has(level as VisionLevel)) out.vision_level = level as VisionLevel;
  }
  if (typeof obj.vision_summary === 'string' && obj.vision_summary.trim()) {
    out.vision_summary = obj.vision_summary.trim().slice(0, 200);
  }
  if (obj.is_speaking !== undefined && obj.is_speaking !== null) {
    if (typeof obj.is_speaking !== 'boolean') return 'is_speaking must be true or false.';
    out.is_speaking = obj.is_speaking;
  }
  if (obj.bed_id !== undefined) {
    if (typeof obj.bed_id !== 'string' || obj.bed_id.trim().length === 0) {
      return 'bed_id must be a non-empty string.';
    }
    out.bed_id = obj.bed_id.trim().slice(0, 60);
  }

  return out;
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
export function extractTriggerEvidence(
  signal: EdgeSignalPayload,
  thresholds?: Partial<AdaptiveThresholds>
): string[] {
  const medGrimace = thresholds?.mediumGrimaceScore ?? CLINICAL_THRESHOLDS.mediumGrimaceScore;
  const highGrimace = thresholds?.highGrimaceScore ?? CLINICAL_THRESHOLDS.highGrimaceScore;
  const medMove = thresholds?.mediumMovementVelocity ?? CLINICAL_THRESHOLDS.mediumMovementVelocity;
  const highMove = thresholds?.highMovementVelocity ?? CLINICAL_THRESHOLDS.highMovementVelocity;
  const critMove = thresholds?.criticalMovementVelocity ?? CLINICAL_THRESHOLDS.criticalMovementVelocity;

  const evidence: string[] = [];

  if (signal.grimace_score >= highGrimace) {
    evidence.push(`Face: Strong grimace (${signal.grimace_score.toFixed(2)})`);
  } else if (signal.grimace_score >= medGrimace) {
    evidence.push(`Face: Moderate grimace (${signal.grimace_score.toFixed(2)})`);
  }

  if (signal.movement_velocity > critMove) {
    evidence.push(`Movement: Severe agitation (${signal.movement_velocity.toFixed(2)})`);
  } else if (signal.movement_velocity >= highMove) {
    evidence.push(`Movement: Elevated restlessness (${signal.movement_velocity.toFixed(2)})`);
  } else if (signal.movement_velocity >= medMove) {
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
 * V2 event rules (spec section 2 table + section 4 tiers):
 *   BED_FALL, UNRESPONSIVE (or stimulus_result NO_RESPONSE) -> CRITICAL, local bypass
 *   AGITATION -> HIGH (CRITICAL when it also meets the >0.85 for >=10s rule)
 *   SILENT_SLUMP -> MEDIUM + requiresStimulusCheck (the pipeline runs the check, or
 *                   suppresses it in Bedtime Mode; Gemini waits for the check's outcome)
 * Returns null for NORMAL / unlabelled payloads so the raw-number rules apply.
 */
export function classifyAnomalyEvent(
  signal: EdgeSignalPayload,
  discomfortIndex = computeDiscomfortIndex(signal),
  triggeredSignals = extractTriggerEvidence(signal)
): ClassifierResult | null {
  const anomaly: AnomalyType | undefined =
    signal.stimulus_result === 'NO_RESPONSE' ? 'UNRESPONSIVE' : signal.anomaly_type;
  if (!anomaly || anomaly === 'NORMAL') return null;

  const evidence = [...describeV2Evidence(signal), ...triggeredSignals];
  const base = {
    discomfortIndex,
    triggeredSignals: evidence,
    classifierSource: 'local-rules-v1' as const,
    anomalyType: anomaly,
  };

  switch (anomaly) {
    case 'BED_FALL':
      return {
        ...base,
        tier: 'CRITICAL',
        discomfortIndex: Math.max(discomfortIndex, 95),
        summaryReason:
          'Bed fall: sudden vertical drop, patient outside the bed zone and still afterwards. Cloud latency bypassed.',
        requiresGemini: true,
        bypassCloudLatency: true,
      };
    case 'UNRESPONSIVE':
      // A person actively speaking is conscious and responsive, never UNRESPONSIVE.
      if (signal.is_speaking === true) return null;
      return {
        ...base,
        tier: 'CRITICAL',
        discomfortIndex: Math.max(discomfortIndex, 98),
        summaryReason:
          'Unresponsive: no movement during the 8-second Active Stimulus Check. Cloud latency bypassed.',
        requiresGemini: true,
        bypassCloudLatency: true,
      };
    case 'AGITATION': {
      const sustainedExtreme =
        signal.movement_velocity > CLINICAL_THRESHOLDS.criticalMovementVelocity &&
        signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec;
      return {
        ...base,
        tier: sustainedExtreme ? 'CRITICAL' : 'HIGH',
        discomfortIndex: Math.max(discomfortIndex, sustainedExtreme ? 90 : 70),
        summaryReason: sustainedExtreme
          ? 'Severe sustained agitation (>0.85 for >=10s). Cloud latency bypassed.'
          : 'Sustained agitation (>0.75 for >=8s). Escalating for PAINAD-informed caregiver alert.',
        requiresGemini: true,
        bypassCloudLatency: sustainedExtreme,
      };
    }
    case 'BED_EXIT_ATTEMPT':
      return {
        ...base,
        tier: 'HIGH',
        discomfortIndex: Math.max(discomfortIndex, 65),
        summaryReason:
          'Bed-exit attempt: patient sitting up at the bed edge. Fall risk; go to the bedside before they stand.',
        requiresGemini: true,
        bypassCloudLatency: false,
      };
    case 'SILENT_SLUMP':
      // A person actively speaking is conscious and communicating, never in a silent slump.
      if (signal.is_speaking === true) return null;
      return {
        ...base,
        tier: 'MEDIUM',
        discomfortIndex: Math.max(discomfortIndex, 50),
        summaryReason:
          'Silent slump: sudden head drop then stillness inside the bed zone. Asking the patient to respond before alerting the nurse.',
        requiresGemini: false,
        bypassCloudLatency: false,
        requiresStimulusCheck: true,
      };
    default:
      return null;
  }
}

function describeV2Evidence(signal: EdgeSignalPayload): string[] {
  const out: string[] = [];
  if (typeof signal.vertical_drop === 'number' && signal.vertical_drop > 0.1) {
    out.push(`Posture: Vertical drop ${(signal.vertical_drop * 100).toFixed(0)}% of frame`);
  }
  if (signal.in_bed_zone === false) {
    out.push('Position: Outside bed zone');
  }
  if (typeof signal.stillness_sec === 'number' && signal.stillness_sec >= 3) {
    out.push(`Stillness: ${signal.stillness_sec}s without movement`);
  }
  if (signal.stimulus_result === 'NO_RESPONSE') {
    out.push('Stimulus check: no response in 8s');
  }
  if (signal.posture_anomaly === 'LYING_ON_FLOOR') {
    out.push('Posture: Lying flat outside the bed');
  } else if (signal.posture_anomaly === 'EDGE_OF_BED' || signal.posture_anomaly === 'SITTING_UP') {
    out.push('Posture: Sitting up at the bed edge');
  }
  if (signal.vision_level && signal.vision_level !== 'none' && signal.vision_level !== 'mild') {
    out.push(`AI vision (${signal.vision_level}): ${signal.vision_summary ?? 'distress visible'}`);
  }
  if (typeof signal.respiration_bpm === 'number' && (signal.breathing_confidence ?? 1) >= 0.5) {
    out.push(`Breathing motion: ~${Math.round(signal.respiration_bpm)}/min`);
  } else if (signal.breathing_detected === false) {
    out.push('Breathing motion: not detected (verify at bedside)');
  }
  return out;
}

/**
 * Core deterministic 4-tier local classifier.
 *
 * Tier 4 (CRITICAL): Sustained movement_velocity > 0.85 (audio optional, spec V2)
 *                    for >= 10s -> Bypass cloud latency immediately.
 * Tier 3 (HIGH):     Clear multi-signal discomfort (>= 2 high cues for >= 8s, or extreme
 *                    grimace >= 0.80 paired with another elevated cue for >= 10s).
 * Tier 2 (MEDIUM):   Ambiguous single/moderate cues -> Escalate to Gemini second opinion.
 * Tier 1 (LOW):      Normal baseline -> Ignore alert, log quietly to save compute & privacy.
 */
export function classifyEdgeSignal(
  signal: EdgeSignalPayload,
  thresholds?: Partial<AdaptiveThresholds>
): ClassifierResult {
  const medGrimace = thresholds?.mediumGrimaceScore ?? CLINICAL_THRESHOLDS.mediumGrimaceScore;
  const highGrimace = thresholds?.highGrimaceScore ?? CLINICAL_THRESHOLDS.highGrimaceScore;
  const medMove = thresholds?.mediumMovementVelocity ?? CLINICAL_THRESHOLDS.mediumMovementVelocity;
  const highMove = thresholds?.highMovementVelocity ?? CLINICAL_THRESHOLDS.highMovementVelocity;
  const critMove = thresholds?.criticalMovementVelocity ?? CLINICAL_THRESHOLDS.criticalMovementVelocity;

  const discomfortIndex = computeDiscomfortIndex(signal);
  const triggeredSignals = extractTriggerEvidence(signal, thresholds);

  // V2 labelled events from the sensing layer take priority over the raw-number rules.
  const eventResult = classifyAnomalyEvent(signal, discomfortIndex, triggeredSignals);
  if (eventResult) {
    return eventResult;
  }

  // Active conversational speech (with no fall / bed-exit / agitation event above)
  // confirms the person is conscious and communicating, not in silent distress.
  if (signal.is_speaking === true) {
    return {
      tier: 'LOW',
      discomfortIndex: Math.min(discomfortIndex, 25),
      triggeredSignals: [],
      summaryReason: 'Patient is actively speaking (conscious and responsive). Logged quietly.',
      classifierSource: 'local-rules-v1',
      requiresGemini: false,
      bypassCloudLatency: false,
    };
  }

  // Pain guarding (vision dataset rule 2): arms held tight to the body with little
  // movement, sustained. Worth a nurse's look, not an alarm.
  if (signal.posture_anomaly === 'RESTRICTED_GUARDING' && signal.duration_sec >= 10) {
    return {
      tier: 'MEDIUM',
      discomfortIndex: Math.max(discomfortIndex, 45),
      triggeredSignals: [
        `Posture: Guarding (arms held to the body) for ${signal.duration_sec}s`,
        ...describeV2Evidence(signal),
        ...triggeredSignals,
      ],
      summaryReason: 'Possible pain guarding: arms held tightly to the body with little movement.',
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: false,
    };
  }

  // A V2 sensor that explicitly says NORMAL has already judged the posture. A brief
  // movement spike (rolling over, the instant of a fall before stillness confirms it)
  // must not become a MEDIUM alert + Gemini call on its own; it has to be sustained.
  // Face and voice cues, and the CRITICAL rule below, are unaffected.
  if (
    signal.anomaly_type === 'NORMAL' &&
    signal.duration_sec < CLINICAL_THRESHOLDS.mediumDurationSec &&
    signal.grimace_score < medGrimace &&
    signal.audio_pitch_hz < CLINICAL_THRESHOLDS.mediumAudioPitchHz
  ) {
    return {
      tier: 'LOW',
      discomfortIndex,
      triggeredSignals: [],
      summaryReason: 'Brief movement with normal posture (sensor-labelled NORMAL). Logged quietly.',
      classifierSource: 'local-rules-v1',
      requiresGemini: false,
      bypassCloudLatency: false,
    };
  }

  // Spec V2: velocity > critical threshold sustained >= 10s is CRITICAL on its own. Audio is NOT required,
  // so mic-less CCTV feeds (audio_pitch_hz = 0) can still reach the emergency tier.
  // Its own timer when the sensor provides one: a single spike after 10 s of mild
  // cues is not "10 s of extreme agitation" (live test: false CRITICALs at a desk).
  const extremeSec = signal.extreme_motion_sec ?? signal.duration_sec;
  const isCritical =
    signal.movement_velocity > critMove && extremeSec >= CLINICAL_THRESHOLDS.criticalDurationSec;

  if (isCritical) {
    const withAudio = signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.criticalAudioPitchHz;
    return {
      tier: 'CRITICAL',
      discomfortIndex,
      triggeredSignals,
      summaryReason: withAudio
        ? `Sustained extreme agitation (>${critMove.toFixed(2)}) with acute vocal pitch (>=400 Hz) for >=10s. Cloud latency bypassed.`
        : `Sustained extreme agitation (>${critMove.toFixed(2)}) for >=10s. Cloud latency bypassed.`,
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: true,
    };
  }

  // AI vision second opinion (confirmed on 2 frames by the sensor): raises the floor,
  // never lowers a tier and never makes CRITICAL by itself (that needs the patient to
  // fail the Active Stimulus Check, or a fall).
  const visionFloor: TriageTier | null =
    signal.vision_level === 'severe' || signal.vision_level === 'critical'
      ? 'HIGH'
      : signal.vision_level === 'moderate'
        ? 'MEDIUM'
        : null;

  const highCueCount = [
    signal.grimace_score >= highGrimace,
    signal.movement_velocity >= highMove,
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.highAudioPitchHz,
  ].filter(Boolean).length;

  const multiCueSec = signal.multi_cue_sec ?? signal.duration_sec;
  const isHigh =
    (highCueCount >= 2 && multiCueSec >= CLINICAL_THRESHOLDS.highDurationSec) ||
    (signal.grimace_score >= 0.8 &&
      (signal.movement_velocity >= medMove ||
        signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz) &&
      signal.duration_sec >= CLINICAL_THRESHOLDS.criticalDurationSec);

  if (isHigh || visionFloor === 'HIGH') {
    return {
      tier: 'HIGH',
      discomfortIndex: Math.max(discomfortIndex, isHigh ? 0 : 70),
      triggeredSignals: isHigh ? triggeredSignals : [...describeV2Evidence(signal), ...triggeredSignals],
      summaryReason: isHigh
        ? 'Multi-signal discomfort detected across facial, movement, and/or acoustic channels. Escalating for PAINAD clinical alert.'
        : `AI vision sees ${signal.vision_level} distress: ${signal.vision_summary ?? 'check the patient'}`,
      classifierSource: 'local-rules-v1',
      requiresGemini: true,
      bypassCloudLatency: false,
    };
  }

  const isMedium =
    visionFloor === 'MEDIUM' ||
    signal.grimace_score >= medGrimace ||
    signal.movement_velocity >= medMove ||
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz ||
    discomfortIndex >= ALERT_THRESHOLD_SCORE;

  if (isMedium) {
    return {
      tier: 'MEDIUM',
      discomfortIndex: Math.max(discomfortIndex, visionFloor === 'MEDIUM' ? 50 : 0),
      triggeredSignals: visionFloor ? [...describeV2Evidence(signal), ...triggeredSignals] : triggeredSignals,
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
  thresholds?: Partial<AdaptiveThresholds>;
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
  const fallback = () => classifyEdgeSignal(signal, options.thresholds);
  const hasDirectOverrides = Boolean(
    options.apiKey !== undefined ||
      options.modelId !== undefined ||
      options.endpointUrl !== undefined
  );
  const useBrowserProxy = typeof window !== 'undefined' && !hasDirectOverrides;

  if (useBrowserProxy) {
    if (Date.now() < browserAdaptionSkipUntil) {
      return fallback();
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
        return fallback();
      }

      const tier = extractAdaptionTier(data);
      if (!tier) {
        return fallback();
      }
      return buildClassifierResultFromTier(tier, signal, 'adaption-api');
    } catch {
      markAdaptionUnconfigured(ADAPTION_TRANSIENT_BACKOFF_MS);
      return fallback();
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
    return fallback();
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
      return fallback();
    }

    const data: unknown = await response.json().catch(() => null);
    const tier = extractAdaptionTier(data);
    if (!tier) {
      return fallback();
    }
    return buildClassifierResultFromTier(tier, signal, 'adaption-api');
  } catch {
    return fallback();
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Plug-in Adapter Interface for swapping between Adaption Labs API and local rules.
 */
export interface TriageClassifierAdapter {
  name: 'local-rules-v1' | 'adaption-api';
  classify: (
    signal: EdgeSignalPayload,
    thresholds?: Partial<AdaptiveThresholds>
  ) => Promise<ClassifierResult>;
}

export const localRuleClassifierAdapter: TriageClassifierAdapter = {
  name: 'local-rules-v1',
  async classify(
    signal: EdgeSignalPayload,
    thresholds?: Partial<AdaptiveThresholds>
  ): Promise<ClassifierResult> {
    return classifyEdgeSignal(signal, thresholds);
  },
};

export const adaptionClassifierAdapter: TriageClassifierAdapter = {
  name: 'adaption-api',
  async classify(
    signal: EdgeSignalPayload,
    thresholds?: Partial<AdaptiveThresholds>
  ): Promise<ClassifierResult> {
    return classifyWithAdaption(signal, { thresholds });
  },
};

export let activeClassifierAdapter: TriageClassifierAdapter = adaptionClassifierAdapter;

export function setClassifierAdapter(adapter: TriageClassifierAdapter): void {
  activeClassifierAdapter = adapter;
}

const TIER_ORDER: TriageTier[] = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'];
const ADAPTION_REUSE_MS = 5000;
let lastAdaptionOpinion: { at: number; tier: TriageTier } | null = null;

/**
 * Local rules DECIDE the tier. The Adaption model is only a second opinion:
 *  - it is asked only when the rules already see something (MEDIUM/HIGH), at most
 *    once every 5 s (not on every 2 Hz frame);
 *  - it may raise MEDIUM to HIGH, never lower a tier, never declare CRITICAL.
 * Before this, the model's answer REPLACED the rules on every frame: tested live
 * (15 Dec) it called a strong 15 s grimace "LOW" and the extreme-distress demo reading
 * only "HIGH", while slow replies fell back to the rules - so the dashboard flipped
 * between "fine" and "critical" for the same patient.
 */
export async function runClassifier(
  signal: EdgeSignalPayload,
  thresholds?: Partial<AdaptiveThresholds>
): Promise<ClassifierResult> {
  const local = classifyEdgeSignal(signal, thresholds);
  if (local.tier === 'LOW' || local.tier === 'CRITICAL' || local.anomalyType) return local;
  if (activeClassifierAdapter.name !== 'adaption-api') return local;

  let opinion: TriageTier | null = null;
  const now = Date.now();
  if (lastAdaptionOpinion && now - lastAdaptionOpinion.at < ADAPTION_REUSE_MS) {
    opinion = lastAdaptionOpinion.tier;
  } else {
    try {
      const model = await activeClassifierAdapter.classify(signal, thresholds);
      if (model.classifierSource === 'adaption-api') {
        opinion = model.tier;
        lastAdaptionOpinion = { at: now, tier: model.tier };
      }
    } catch {
      opinion = null;
    }
  }
  if (opinion === 'HIGH' && local.tier === 'MEDIUM') {
    return {
      ...local,
      tier: 'HIGH',
      classifierSource: 'adaption-api',
      summaryReason: `${local.summaryReason} Adaption model raised this to HIGH.`,
    };
  }
  return opinion ? { ...local, classifierSource: 'adaption-api' } : local;
}

/** Test hook: forget the cached Adaption opinion. */
export function resetAdaptionOpinionCache(): void {
  lastAdaptionOpinion = null;
}

export function tierRank(tier: TriageTier): number {
  return TIER_ORDER.indexOf(tier);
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
