/**
 * ============================================================================
 * REAL-TIME ON-DEVICE CAMERA & MICROPHONE SIGNAL EXTRACTOR
 * ============================================================================
 * Extracts the exact locked JSON telemetry contract directly in the browser
 * (zero raw patient video or audio ever leaves the device):
 *   - grimace_score (0.0 - 1.0): Facial ROI edge tension & micro-expression delta
 *   - movement_velocity (0.0 - 1.0): Frame-to-frame optical luminance motion flux
 *   - audio_pitch_hz (Hz): Autocorrelation fundamental pitch estimation via Web Audio
 *   - duration_sec (s): Sustained anomaly timer while cues exceed watch thresholds
 */

import { CLINICAL_THRESHOLDS } from './triageService';

export interface AudioFrameMetrics {
  pitchHz: number;
  rms: number;
  isVocalizing: boolean;
}

export interface AdaptiveThresholds {
  mediumGrimaceScore: number;
  highGrimaceScore: number;
  mediumMovementVelocity: number;
  highMovementVelocity: number;
  criticalMovementVelocity: number;
  audioRmsFloor: number;
  ambientMotionFloor: number;
  avgFacialEdgeEnergy: number | null;
  samples: number;
}

function clampVal(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/**
 * Tracks slow calm-frame baselines for surrounding movement noise, ambient audio
 * noise, and average resting facial expression so clinical alert thresholds adapt
 * to the room without drifting during genuine distress events.
 */
export class AdaptiveBaselineTracker {
  private ambientMotionMean = 0;
  private ambientMotionVar = 0;
  private motionSamples = 0;

  private ambientAudioRms = 0.008;
  private audioSamples = 0;

  private avgFacialEdgeEnergy: number | null = null;
  private avgGrimaceEma = 0.12;
  private avgGrimaceVar = 0;
  private faceSamples = 0;

  updateVision(rawMotionVelocity: number, rawEdgeEnergy: number, grimaceScore: number): void {
    // Only adapt movement noise floor on calm/ambient frames (< 0.35)
    if (Number.isFinite(rawMotionVelocity) && rawMotionVelocity >= 0 && rawMotionVelocity < 0.35) {
      if (this.motionSamples === 0) {
        this.ambientMotionMean = rawMotionVelocity;
        this.ambientMotionVar = 0;
      } else {
        const alpha = 0.05;
        const delta = rawMotionVelocity - this.ambientMotionMean;
        this.ambientMotionMean += alpha * delta;
        this.ambientMotionVar = (1 - alpha) * this.ambientMotionVar + alpha * delta * delta;
      }
      this.motionSamples += 1;
    }

    // Only adapt resting facial expression on calm frames
    if (
      Number.isFinite(rawEdgeEnergy) &&
      rawEdgeEnergy > 3 &&
      grimaceScore < 0.32 &&
      rawMotionVelocity < 0.25
    ) {
      if (this.avgFacialEdgeEnergy === null) {
        this.avgFacialEdgeEnergy = rawEdgeEnergy;
        this.avgGrimaceEma = grimaceScore;
        this.avgGrimaceVar = 0;
      } else {
        const faceAlpha = 0.03;
        this.avgFacialEdgeEnergy =
          this.avgFacialEdgeEnergy * (1 - faceAlpha) + rawEdgeEnergy * faceAlpha;
        const gAlpha = 0.04;
        const gDelta = grimaceScore - this.avgGrimaceEma;
        this.avgGrimaceEma += gAlpha * gDelta;
        this.avgGrimaceVar = (1 - gAlpha) * this.avgGrimaceVar + gAlpha * gDelta * gDelta;
      }
      this.faceSamples += 1;
    }
  }

  updateAudio(rms: number, isVocalizing: boolean): void {
    if (!Number.isFinite(rms) || rms < 0) return;
    // Adapt ambient room audio noise floor during non-vocal or quiet intervals
    if (!isVocalizing || rms < this.ambientAudioRms * 1.5) {
      if (this.audioSamples === 0) {
        this.ambientAudioRms = rms;
      } else {
        const alpha = 0.08;
        this.ambientAudioRms = this.ambientAudioRms * (1 - alpha) + rms * alpha;
      }
      this.audioSamples += 1;
    }
  }

  adjustMovement(rawMotionVelocity: number): number {
    const floor = this.getAmbientMotionFloor();
    return Number(clampVal(rawMotionVelocity - floor * 0.65, 0, 1).toFixed(3));
  }

  resetFacialBaseline(rawEdgeEnergy: number): void {
    if (Number.isFinite(rawEdgeEnergy) && rawEdgeEnergy > 2) {
      this.avgFacialEdgeEnergy = rawEdgeEnergy;
      this.avgGrimaceEma = 0.1;
      this.avgGrimaceVar = 0;
      this.faceSamples = Math.max(1, this.faceSamples);
    }
  }

  reset(): void {
    this.ambientMotionMean = 0;
    this.ambientMotionVar = 0;
    this.motionSamples = 0;
    this.ambientAudioRms = 0.008;
    this.audioSamples = 0;
    this.avgFacialEdgeEnergy = null;
    this.avgGrimaceEma = 0.12;
    this.avgGrimaceVar = 0;
    this.faceSamples = 0;
  }

  private getAmbientMotionFloor(): number {
    if (this.motionSamples < 3) return 0;
    const std = Math.sqrt(Math.max(0, this.ambientMotionVar));
    return Number(clampVal(this.ambientMotionMean + 1.2 * std, 0, 0.25).toFixed(3));
  }

  getThresholds(): AdaptiveThresholds {
    const ambientMotionFloor = this.getAmbientMotionFloor();
    const motionShift = clampVal(ambientMotionFloor * 0.85, 0, 0.25);

    const grimaceStd = Math.sqrt(Math.max(0, this.avgGrimaceVar));
    const faceLift =
      this.faceSamples >= 3
        ? clampVal(Math.max(0, this.avgGrimaceEma - 0.12) * 0.7 + grimaceStd * 0.9, 0, 0.23)
        : 0;

    const audioRmsFloor =
      this.audioSamples >= 2
        ? Number(clampVal(Math.max(0.015, this.ambientAudioRms * 2.2), 0.015, 0.12).toFixed(4))
        : 0.015;

    return {
      mediumGrimaceScore: Number(
        clampVal(CLINICAL_THRESHOLDS.mediumGrimaceScore + faceLift, 0.35, 0.58).toFixed(3)
      ),
      highGrimaceScore: Number(
        clampVal(CLINICAL_THRESHOLDS.highGrimaceScore + faceLift * 0.65, 0.7, 0.85).toFixed(3)
      ),
      mediumMovementVelocity: Number(
        clampVal(CLINICAL_THRESHOLDS.mediumMovementVelocity + motionShift, 0.3, 0.55).toFixed(3)
      ),
      highMovementVelocity: Number(
        clampVal(CLINICAL_THRESHOLDS.highMovementVelocity + motionShift * 0.8, 0.55, 0.75).toFixed(3)
      ),
      criticalMovementVelocity: Number(
        clampVal(CLINICAL_THRESHOLDS.criticalMovementVelocity + motionShift * 0.28, 0.85, 0.92).toFixed(3)
      ),
      audioRmsFloor,
      ambientMotionFloor,
      avgFacialEdgeEnergy:
        this.avgFacialEdgeEnergy !== null ? Number(this.avgFacialEdgeEnergy.toFixed(2)) : null,
      samples: this.motionSamples + this.audioSamples + this.faceSamples,
    };
  }
}

export interface VisionFrameMetrics {
  movementVelocity: number;
  grimaceScore: number;
  rawEdgeEnergy: number;
  motionBands: number[]; // 12 spatial activity bars (0..1) for real-time visualizer
}

/**
 * Estimates fundamental vocalization pitch (Hz) from a time-domain Web Audio buffer
 * using normalized autocorrelation over human distress vocal range (80 - 950 Hz).
 */
export function detectPitchAutocorrelation(
  buffer: Float32Array,
  sampleRate: number,
  options?: { noiseFloorRms?: number }
): AudioFrameMetrics {
  const size = buffer.length;
  if (size < 64 || sampleRate <= 0) {
    return { pitchHz: 0, rms: 0, isVocalizing: false };
  }

  let sumSquares = 0;
  for (let i = 0; i < size; i++) {
    const sample = buffer[i];
    sumSquares += sample * sample;
  }
  const rms = Math.sqrt(sumSquares / size);
  const rmsFloor = Math.max(0.015, options?.noiseFloorRms ?? 0.015);

  // Noise floor gate prevents ambient room hiss from generating false pitch anomalies
  if (rms < rmsFloor) {
    return { pitchHz: 0, rms: Number(rms.toFixed(4)), isVocalizing: false };
  }

  const minLag = Math.max(2, Math.floor(sampleRate / 950));
  const maxLag = Math.min(Math.floor(size / 2), Math.floor(sampleRate / 80));
  const correlations = new Float32Array(maxLag + 2);

  // Compute normalized autocorrelation across human vocalization range (80 - 950 Hz)
  let globalMaxCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let cross = 0;
    let normA = 0;
    let normB = 0;
    const limit = size - lag;
    for (let i = 0; i < limit; i++) {
      const a = buffer[i];
      const b = buffer[i + lag];
      cross += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const corr = denom > 1e-8 ? cross / denom : 0;
    correlations[lag] = corr;
    if (corr > globalMaxCorr) {
      globalMaxCorr = corr;
    }
  }

  // Require periodic harmonic structure to distinguish vocalization from broadband clatter
  if (globalMaxCorr < 0.35) {
    const broadbandThreshold = options?.noiseFloorRms
      ? Math.max(0.08, rmsFloor * 3.0)
      : 0.08;
    const broadbandEstimate =
      rms > broadbandThreshold ? Math.round(180 + Math.min(1, rms) * 160) : 0;
    return {
      pitchHz: broadbandEstimate,
      rms: Number(rms.toFixed(4)),
      isVocalizing: broadbandEstimate > 0,
    };
  }

  // Pick the FIRST strong local peak (prevents locking onto 2T/3T sub-harmonics)
  const peakThreshold = Math.max(0.4, globalMaxCorr * 0.88);
  let bestLag = -1;
  let passedDip = false;
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    if (correlations[lag] < 0.2) {
      passedDip = true;
    }
    if (
      passedDip &&
      correlations[lag] >= peakThreshold &&
      correlations[lag] >= correlations[lag - 1] &&
      correlations[lag] >= correlations[lag + 1]
    ) {
      bestLag = lag;
      break;
    }
  }

  // Fallback to global peak if signal stayed above dip threshold within minLag..maxLag
  if (bestLag === -1) {
    let maxVal = -1;
    for (let lag = minLag; lag <= maxLag; lag++) {
      if (correlations[lag] > maxVal) {
        maxVal = correlations[lag];
        bestLag = lag;
      }
    }
  }

  // Parabolic interpolation around peak lag for sub-sample accuracy
  let refinedLag = bestLag;
  if (bestLag > minLag && bestLag < maxLag) {
    const prev = correlations[bestLag - 1];
    const curr = correlations[bestLag];
    const next = correlations[bestLag + 1];
    const denom = prev - 2 * curr + next;
    if (Math.abs(denom) > 1e-6) {
      refinedLag = bestLag + (0.5 * (prev - next)) / denom;
    }
  }

  const pitchHz = Math.round(Math.min(1200, Math.max(70, sampleRate / refinedLag)));
  return {
    pitchHz,
    rms: Number(rms.toFixed(4)),
    isVocalizing: true,
  };
}

/**
 * Extracts normalized luminance grayscale array from RGBA ImageData.
 */
export function extractGrayscale(rgba: Uint8ClampedArray, pixelCount: number): Uint8Array {
  const gray = new Uint8Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 4;
    gray[i] = Math.round(0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]);
  }
  return gray;
}

/**
 * Computes frame-to-frame optical motion velocity (0.0-1.0) and facial ROI grimace tension
 * (0.0-1.0) relative to an optional calibrated resting baseline.
 */
export function computeFrameMotionAndGrimace(
  prevGray: Uint8Array | null,
  currGray: Uint8Array,
  width: number,
  height: number,
  baselineEdgeEnergy: number | null = null
): VisionFrameMetrics {
  const totalPixels = width * height;
  if (totalPixels === 0 || currGray.length < totalPixels) {
    return {
      movementVelocity: 0,
      grimaceScore: 0,
      rawEdgeEnergy: 0,
      motionBands: Array(12).fill(0),
    };
  }

  // 1. Optical frame-differencing movement velocity across full frame & 12 spatial columns
  const bandCount = 12;
  const bandTotals = new Float32Array(bandCount);
  const bandCounts = new Float32Array(bandCount);
  let activeDiffSum = 0;

  if (prevGray && prevGray.length === currGray.length) {
    for (let y = 0; y < height; y++) {
      const rowOffset = y * width;
      for (let x = 0; x < width; x++) {
        const diff = Math.abs(currGray[rowOffset + x] - prevGray[rowOffset + x]);
        // Gate out low-level webcam sensor grain (< 14/255)
        const gated = diff > 14 ? diff - 14 : 0;
        activeDiffSum += gated;

        const band = Math.min(bandCount - 1, Math.floor((x / width) * bandCount));
        bandTotals[band] += gated;
        bandCounts[band] += 1;
      }
    }
  }

  const meanDiff = activeDiffSum / totalPixels;
  // Calibrated so calm posture reads ~0.04-0.12, restlessness ~0.45-0.68, extreme agitation >0.85
  const movementVelocity = Number(Math.min(1, meanDiff / 22).toFixed(3));

  const motionBands = Array.from({ length: bandCount }, (_, idx) => {
    const avg = bandCounts[idx] > 0 ? bandTotals[idx] / bandCounts[idx] : 0;
    return Number(Math.min(1, avg / 26).toFixed(3));
  });

  // 2. Central facial ROI (brow/eyes + nose/mouth furrow tension gradient energy)
  const roiX0 = Math.floor(width * 0.28);
  const roiX1 = Math.floor(width * 0.72);
  const roiY0 = Math.floor(height * 0.18);
  const roiY1 = Math.floor(height * 0.78);

  let gradientSum = 0;
  let roiMotionSum = 0;
  let roiPixels = 0;

  for (let y = roiY0; y < roiY1 - 1; y++) {
    const row = y * width;
    for (let x = roiX0; x < roiX1 - 1; x++) {
      const c = currGray[row + x];
      const gx = Math.abs(currGray[row + x + 1] - c);
      const gy = Math.abs(currGray[row + x + width] - c);
      gradientSum += gx + gy;
      if (prevGray && prevGray.length === currGray.length) {
        const d = Math.abs(c - prevGray[row + x]);
        if (d > 12) roiMotionSum += d - 12;
      }
      roiPixels++;
    }
  }

  const rawEdgeEnergy = roiPixels > 0 ? gradientSum / roiPixels : 0;
  const roiFlux = roiPixels > 0 ? roiMotionSum / roiPixels : 0;

  let grimaceScore: number;
  if (baselineEdgeEnergy !== null && baselineEdgeEnergy > 2) {
    // Relative tension rise over calibrated calm face + facial micro-movement contraction
    const tensionDelta = Math.max(
      0,
      (rawEdgeEnergy - baselineEdgeEnergy) / (baselineEdgeEnergy * 0.65)
    );
    const contractionFlux = Math.min(1, roiFlux / 20);
    grimaceScore = Math.min(1, Math.max(0.06, 0.1 + tensionDelta * 0.68 + contractionFlux * 0.32));
  } else {
    // Uncalibrated heuristic combining facial contrast tension and central facial contraction flux
    const normalizedEdge = Math.min(1, Math.max(0, (rawEdgeEnergy - 10) / 48));
    const contractionFlux = Math.min(1, roiFlux / 22);
    grimaceScore = Math.min(1, Math.max(0.05, normalizedEdge * 0.55 + contractionFlux * 0.45));
  }

  return {
    movementVelocity,
    grimaceScore: Number(grimaceScore.toFixed(3)),
    rawEdgeEnergy: Number(rawEdgeEnergy.toFixed(2)),
    motionBands,
  };
}

/**
 * Updates sustained anomaly duration (duration_sec) from live sensor frames.
 */
export function updateSustainedDuration(
  prevDurationSec: number,
  signal: { grimace_score: number; movement_velocity: number; audio_pitch_hz: number },
  dtSec: number,
  thresholds?: Pick<AdaptiveThresholds, 'mediumGrimaceScore' | 'mediumMovementVelocity'>
): number {
  const medGrimace = thresholds?.mediumGrimaceScore ?? CLINICAL_THRESHOLDS.mediumGrimaceScore;
  const medMove = thresholds?.mediumMovementVelocity ?? CLINICAL_THRESHOLDS.mediumMovementVelocity;

  const isAnomalous =
    signal.grimace_score >= medGrimace ||
    signal.movement_velocity >= medMove ||
    signal.audio_pitch_hz >= CLINICAL_THRESHOLDS.mediumAudioPitchHz;

  if (isAnomalous) {
    return Number(Math.min(3600, prevDurationSec + Math.max(0, dtSec)).toFixed(1));
  }

  // Decay smoothly back to 0 when patient returns to calm resting state
  return Number(Math.max(0, prevDurationSec - Math.max(0, dtSec) * 1.5).toFixed(1));
}
