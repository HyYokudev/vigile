/** V2 edge anomaly labels (Track 03 spec V2.0, section 2). */
export type AnomalyType =
  | 'NORMAL'
  | 'BED_FALL'
  | 'SILENT_SLUMP'
  | 'AGITATION'
  | 'UNRESPONSIVE'
  /** Early warning: sitting up / at the bed edge, about to stand. Fires BEFORE a fall. */
  | 'BED_EXIT_ATTEMPT';

/** Posture from the vision engine (matches the vision triage dataset's posture_anomaly). */
export type PostureLabel =
  | 'NORMAL'
  | 'BED_EXIT'
  | 'THRASHING'
  | 'RESTRICTED_GUARDING'
  | 'SLUMP'
  | 'LYING_ON_FLOOR'
  | 'SITTING_UP'
  | 'EDGE_OF_BED';

export type CameraMode = 'cctv_vision_only' | 'webcam_with_mic';

/** Result the sensing side reports for an Active Stimulus Check window. */
export type StimulusResult = 'PENDING' | 'RESPONDED' | 'NO_RESPONSE';

/**
 * Locked JSON input contract emitted by the sensing layer.
 * The first 4 fields are required (V1). Everything after them is the V2 payload and is
 * optional, so a V1 sender (webcam + mic, 4 numbers) and a V2 sender (mic-less CCTV with
 * pose) both pass validation.
 */
export interface EdgeSignalPayload {
  grimace_score: number;
  movement_velocity: number;
  audio_pitch_hz: number;
  duration_sec: number;
  timestamp?: string;
  camera_mode?: CameraMode;
  vertical_drop?: number;
  in_bed_zone?: boolean;
  stillness_sec?: number;
  anomaly_type?: AnomalyType;
  stimulus_result?: StimulusResult;
  bed_id?: string;
  posture_anomaly?: PostureLabel;
  /** Contactless breathing-rate estimate from chest/shoulder motion (breaths/min). */
  respiration_bpm?: number;
  /** 0-1 confidence of the breathing estimate. */
  breathing_confidence?: number;
  /** false = no breathing motion found with enough confidence to say so. */
  breathing_detected?: boolean;
  /** 0-1 confidence of the current anomaly label. */
  event_confidence?: number;
  /**
   * Seconds movement has stayed above the CRITICAL agitation line, on its OWN timer.
   * (duration_sec counts any raised cue, so one spike after 10 s of mild cues must not
   * read as "10 s of extreme agitation".) Falls back to duration_sec when absent.
   */
  extreme_motion_sec?: number;
  /** Seconds that 2+ HIGH-level cues have been present together (own timer). */
  multi_cue_sec?: number;
  /** AI vision second opinion on a still frame, confirmed on 2 frames in a row. */
  vision_level?: VisionLevel;
  /** One-line description from the AI vision check. */
  vision_summary?: string;
  /** True when on-device face/speech tracking detects active speaking (conscious communication). */
  is_speaking?: boolean;
}

export type VisionLevel = 'none' | 'mild' | 'moderate' | 'severe' | 'critical';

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
  /** V2: the event that drove this decision, when the sensing side labelled one. */
  anomalyType?: AnomalyType;
  /** V2: SILENT_SLUMP outside Bedtime Mode must be confirmed with an Active Stimulus Check. */
  requiresStimulusCheck?: boolean;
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

export type FeedSourceKind =
  | 'local-sensors'
  | 'remote-mobile'
  | 'cctv-rtsp'
  | 'cctv-http'
  | 'cctv-hls'
  | 'edge-stream';

export type FeedStatus = 'connecting' | 'live' | 'reconnecting' | 'stopped' | 'error';

export interface FeedSourceInfo {
  id: string;
  bedId: string;
  name: string;
  kind: FeedSourceKind;
  status: FeedStatus;
  maskedUrl?: string;
  transport?: 'tcp' | 'udp';
  audioEnabled?: boolean;
  hasVideo: boolean;
  hasAudio: boolean;
  fps?: number;
  width?: number;
  height?: number;
  lastFrameAt?: string;
  lastTelemetryAt?: string;
  lastSignal?: EdgeSignalPayload;
  motionBands?: number[];
  waveform?: number[];
  micRms?: number;
  error?: string;
  createdAt: string;
  snapshotUrl?: string;
  mjpegUrl?: string;
}

export interface TunnelStatus {
  state: 'stopped' | 'starting' | 'running' | 'error';
  publicUrl: string | null;
  mode: 'none' | 'cloudflared' | 'manual';
  binaryAvailable: boolean;
  binaryPath?: string | null;
  error?: string | null;
  instructions?: string;
  startedAt?: string | null;
}

export interface RemoteConnectInfo {
  token: string;
  port: number;
  localUrls: string[];
  publicUrl: string | null;
  preferredBaseUrl: string;
  tunnel: TunnelStatus;
  mobileCameraUrl: string;
  mobileMonitorUrl: string;
  mobileCameraQrDataUrl: string;
  mobileMonitorQrDataUrl: string;
}

export interface ServerConfig {
  serverUrl: string;
  pairToken: string;
  bedId: string;
  appMode: 'monitor' | 'camera';
}

export interface CctvFeedCreateInput {
  bedId: string;
  name: string;
  url: string;
  transport?: 'tcp' | 'udp';
  audioEnabled?: boolean;
}

export interface FeedFrameMessage {
  type: 'frame';
  feedId?: string;
  bedId: string;
  sourceKind?: FeedSourceKind;
  label?: string;
  jpegBase64: string;
  width?: number;
  height?: number;
  ts: number;
}

export interface FeedTelemetryMessage {
  type: 'telemetry';
  feedId?: string;
  bedId: string;
  sourceKind?: FeedSourceKind;
  label?: string;
  payload: EdgeSignalPayload;
  motionBands?: number[];
  waveform?: number[];
  micRms?: number;
  ts?: number;
}
