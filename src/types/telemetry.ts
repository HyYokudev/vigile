/**
 * Locked JSON input contract emitted by local Python MediaPipe / audio edge scripts.
 */
export interface EdgeSignalPayload {
  grimace_score: number;
  movement_velocity: number;
  audio_pitch_hz: number;
  duration_sec: number;
}

export type TriageTier = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';

export type AudioAnomalyLevel = 'NORMAL' | 'ELEVATED' | 'ANOMALY' | 'ACUTE';

export interface AudioPitchAssessment {
  level: AudioAnomalyLevel;
  label: string;
  normalized: number; // 0.0 to 1.0 meter proportion
}

export interface ClassifierResult {
  tier: TriageTier;
  discomfortIndex: number; // 0 to 100 composite timeline score
  triggeredSignals: string[];
  summaryReason: string;
  classifierSource: 'local-rules-v1' | 'adaption-api';
  requiresGemini: boolean;
  bypassCloudLatency: boolean;
}

export interface MediumGeminiOpinion {
  verdict: 'MONITOR_CLOSELY' | 'LIKELY_FALSE_POSITIVE' | 'ESCALATE_TO_CAREGIVER';
  confidenceLabel: string;
  clinicalAssessment: string;
  recommendedObservation: string;
}

export interface PainadBreakdown {
  breathing: number; // 0-2
  negativeVocalization: number; // 0-2
  facialExpression: number; // 0-2
  bodyLanguage: number; // 0-2
  consolability: number; // 0-2
}

export interface HighPainadAlert {
  severityLabel: string; // e.g., "Moderate-Severe Distress"
  painadScore: number; // 0 to 10
  triggerEvidence: string[];
  suggestedFirstCheck: string;
  voiceSummary: string; // 1-sentence hands-free summary
  painadBreakdown?: PainadBreakdown;
}

export interface CriticalBackgroundLog {
  severityLabel: string;
  painadScore: number;
  incidentSummary: string;
  immediateCaregiverSteps: string;
  voiceSummary: string;
}

export type GeminiStatus =
  | 'NOT_REQUIRED'
  | 'VERIFYING'
  | 'LOGGING_BACKGROUND'
  | 'COMPLETED'
  | 'ERROR';

export interface TriageAlert {
  id: string;
  timestamp: string; // ISO string
  bedId: string;
  tier: TriageTier;
  signal: EdgeSignalPayload;
  discomfortIndex: number;
  triggeredSignals: string[];
  summaryReason: string;
  geminiStatus: GeminiStatus;
  geminiError?: string;
  mediumOpinion?: MediumGeminiOpinion;
  highAlert?: HighPainadAlert;
  criticalLog?: CriticalBackgroundLog;
  checked: boolean;
  checkedAt?: string;
  voicePlayed?: boolean;
  voiceProvider?: 'elevenlabs' | 'web-speech' | 'muted' | 'none';
  source: 'simulator' | 'custom-json' | 'edge-stream' | 'baseline';
}

export interface TimelinePoint {
  id: string;
  timestamp: string;
  label: string; // HH:MM:SS
  discomfortIndex: number;
  tier: TriageTier;
  signal: EdgeSignalPayload;
  isEvent?: boolean;
}

export interface QuietLowLogEntry {
  id: string;
  timestamp: string;
  signal: EdgeSignalPayload;
  discomfortIndex: number;
}

export interface DemoScenario {
  id: string;
  tier: TriageTier;
  buttonLabel: string;
  shortDesc: string;
  payload: EdgeSignalPayload;
}
