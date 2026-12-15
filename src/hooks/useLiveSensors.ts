import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AdaptiveBaselineTracker,
  type AdaptiveThresholds,
  computeFrameMotionAndGrimace,
  detectPitchAutocorrelation,
  extractGrayscale,
  updateSustainedDuration,
} from '../services/mediaTelemetryService';
import type { EdgeSignalPayload } from '../types/telemetry';

interface UseLiveSensorsOptions {
  onLivePayload: (payload: EdgeSignalPayload) => void;
}

export interface LiveSensorsState {
  cameraActive: boolean;
  micActive: boolean;
  cameraStarting: boolean;
  micStarting: boolean;
  cameraError: string | null;
  micError: string | null;
  videoStream: MediaStream | null;
  motionBands: number[];
  waveform: number[];
  micRms: number;
  isCalibrated: boolean;
  adaptiveThresholds: AdaptiveThresholds;
  privacyBlur: boolean;
  togglePrivacyBlur: () => void;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  startMic: () => Promise<void>;
  stopMic: () => void;
  startBoth: () => Promise<void>;
  stopAll: () => void;
  calibrateNeutralFace: () => void;
}

const PROCESS_WIDTH = 96;
const PROCESS_HEIGHT = 72;
const DEFAULT_BANDS = Array<number>(12).fill(0.06);
const DEFAULT_WAVEFORM = Array<number>(48).fill(0);

function describeMediaError(err: unknown, kind: 'camera' | 'microphone'): string {
  const domErr = err as { name?: string; message?: string };
  if (domErr?.name === 'NotAllowedError' || domErr?.name === 'PermissionDeniedError') {
    return `${kind === 'camera' ? 'Camera' : 'Microphone'} permission denied. Allow access in your browser bar or use the Edge Simulator below.`;
  }
  if (domErr?.name === 'NotFoundError' || domErr?.name === 'DevicesNotFoundError') {
    return `No ${kind} device detected on this machine. Use the Edge Simulator below to test telemetry.`;
  }
  if (domErr?.name === 'NotReadableError') {
    return `${kind === 'camera' ? 'Camera' : 'Microphone'} is busy in another application.`;
  }
  return domErr?.message || `Unable to start ${kind} stream.`;
}

export function useLiveSensors({ onLivePayload }: UseLiveSensorsOptions): LiveSensorsState {
  const [cameraActive, setCameraActive] = useState(false);
  const [micActive, setMicActive] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [micError, setMicError] = useState<string | null>(null);
  const [videoStream, setVideoStream] = useState<MediaStream | null>(null);
  const [motionBands, setMotionBands] = useState<number[]>(DEFAULT_BANDS);
  const [waveform, setWaveform] = useState<number[]>(DEFAULT_WAVEFORM);
  const [micRms, setMicRms] = useState(0);
  const [isCalibrated, setIsCalibrated] = useState(false);
  const [privacyBlur, setPrivacyBlur] = useState(false);

  const onLivePayloadRef = useRef(onLivePayload);
  onLivePayloadRef.current = onLivePayload;

  // Media streams & Web Audio refs
  const videoStreamRef = useRef<MediaStream | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const hiddenVideoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const prevGrayRef = useRef<Uint8Array | null>(null);
  const baselineEdgeRef = useRef<number | null>(null);
  const latestRawEdgeRef = useRef<number>(0);
  const trackerRef = useRef<AdaptiveBaselineTracker | null>(null);
  if (!trackerRef.current) {
    trackerRef.current = new AdaptiveBaselineTracker();
  }
  const [adaptiveThresholds, setAdaptiveThresholds] = useState<AdaptiveThresholds>(() =>
    trackerRef.current!.getThresholds()
  );

  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioBufferRef = useRef<Float32Array<ArrayBuffer> | null>(null);

  // Smoothed signal state
  const smoothedGrimaceRef = useRef(0.11);
  const smoothedMovementRef = useRef(0.07);
  const smoothedPitchRef = useRef(105);
  const sustainedDurationRef = useRef(0);
  const lastEmitAtRef = useRef(0);

  const stopCamera = useCallback(() => {
    if (videoStreamRef.current) {
      videoStreamRef.current.getTracks().forEach((t) => t.stop());
      videoStreamRef.current = null;
    }
    if (hiddenVideoRef.current) {
      hiddenVideoRef.current.srcObject = null;
      hiddenVideoRef.current = null;
    }
    prevGrayRef.current = null;
    baselineEdgeRef.current = null;
    if (!micStreamRef.current && trackerRef.current) {
      trackerRef.current.reset();
      setAdaptiveThresholds(trackerRef.current.getThresholds());
    }
    setIsCalibrated(false);
    setVideoStream(null);
    setCameraActive(false);
    setCameraStarting(false);
    setMotionBands(DEFAULT_BANDS);
  }, []);

  const stopMic = useCallback(() => {
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    analyserRef.current = null;
    audioBufferRef.current = null;
    setMicActive(false);
    setMicStarting(false);
    setMicRms(0);
    setWaveform(DEFAULT_WAVEFORM);
  }, []);

  const startCamera = useCallback(async () => {
    if (videoStreamRef.current) return;
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setCameraError('Browser camera API is unavailable in this environment.');
      return;
    }

    setCameraStarting(true);
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
        audio: false,
      });

      const videoEl = document.createElement('video');
      videoEl.srcObject = stream;
      videoEl.muted = true;
      videoEl.playsInline = true;
      await videoEl.play();

      const canvas = document.createElement('canvas');
      canvas.width = PROCESS_WIDTH;
      canvas.height = PROCESS_HEIGHT;

      videoStreamRef.current = stream;
      hiddenVideoRef.current = videoEl;
      canvasRef.current = canvas;
      prevGrayRef.current = null;
      baselineEdgeRef.current = null;
      setIsCalibrated(false);
      setVideoStream(stream);
      setCameraActive(true);
    } catch (err) {
      setCameraError(describeMediaError(err, 'camera'));
    } finally {
      setCameraStarting(false);
    }
  }, []);

  const startMic = useCallback(async () => {
    if (micStreamRef.current) return;
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setMicError('Browser microphone API is unavailable in this environment.');
      return;
    }

    setMicStarting(true);
    setMicError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
        video: false,
      });

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) {
        stream.getTracks().forEach((t) => t.stop());
        throw new Error('Web Audio API is unavailable.');
      }

      const audioCtx = new AudioCtx();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.25;
      source.connect(analyser);

      micStreamRef.current = stream;
      audioCtxRef.current = audioCtx;
      analyserRef.current = analyser;
      audioBufferRef.current = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
      setMicActive(true);
    } catch (err) {
      setMicError(describeMediaError(err, 'microphone'));
    } finally {
      setMicStarting(false);
    }
  }, []);

  const startBoth = useCallback(async () => {
    await Promise.all([startCamera(), startMic()]);
  }, [startCamera, startMic]);

  const stopAll = useCallback(() => {
    stopCamera();
    stopMic();
    sustainedDurationRef.current = 0;
    if (trackerRef.current) {
      trackerRef.current.reset();
      setAdaptiveThresholds(trackerRef.current.getThresholds());
    }
  }, [stopCamera, stopMic]);

  const calibrateNeutralFace = useCallback(() => {
    if (latestRawEdgeRef.current > 2) {
      baselineEdgeRef.current = latestRawEdgeRef.current;
      if (trackerRef.current) {
        trackerRef.current.resetFacialBaseline(latestRawEdgeRef.current);
        setAdaptiveThresholds(trackerRef.current.getThresholds());
      }
      smoothedGrimaceRef.current = 0.1;
      sustainedDurationRef.current = 0;
      setIsCalibrated(true);
    }
  }, []);

  const togglePrivacyBlur = useCallback(() => {
    setPrivacyBlur((prev) => !prev);
  }, []);

  // Processing loop while camera OR mic is active
  useEffect(() => {
    if (!cameraActive && !micActive) return;

    let lastTick = performance.now();
    const intervalId = window.setInterval(() => {
      const now = performance.now();
      const dtSec = Math.min(1, Math.max(0.05, (now - lastTick) / 1000));
      lastTick = now;

      const tracker = trackerRef.current!;

      // 1. Process camera frame for facial grimace & optical motion velocity
      if (cameraActive && hiddenVideoRef.current && canvasRef.current) {
        const video = hiddenVideoRef.current;
        if (video.readyState >= 2) {
          const ctx = canvasRef.current.getContext('2d', { willReadFrequently: true });
          if (ctx) {
            ctx.drawImage(video, 0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
            const imgData = ctx.getImageData(0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
            const gray = extractGrayscale(imgData.data, PROCESS_WIDTH * PROCESS_HEIGHT);
            const currentThresholds = tracker.getThresholds();
            const vision = computeFrameMotionAndGrimace(
              prevGrayRef.current,
              gray,
              PROCESS_WIDTH,
              PROCESS_HEIGHT,
              currentThresholds.avgFacialEdgeEnergy ?? baselineEdgeRef.current
            );
            prevGrayRef.current = gray;
            latestRawEdgeRef.current = vision.rawEdgeEnergy;

            // Auto-capture initial neutral baseline after warm-up frames
            if (baselineEdgeRef.current === null && vision.rawEdgeEnergy > 3) {
              baselineEdgeRef.current = vision.rawEdgeEnergy;
              tracker.resetFacialBaseline(vision.rawEdgeEnergy);
              setIsCalibrated(true);
            }

            tracker.updateVision(
              vision.movementVelocity,
              vision.rawEdgeEnergy,
              vision.grimaceScore
            );
            const adaptedMovement = tracker.adjustMovement(vision.movementVelocity);

            // Smooth readings via exponential moving average to avoid jitter
            smoothedMovementRef.current =
              smoothedMovementRef.current * 0.55 + adaptedMovement * 0.45;
            smoothedGrimaceRef.current =
              smoothedGrimaceRef.current * 0.65 + vision.grimaceScore * 0.35;
            setMotionBands(vision.motionBands);
          }
        }
      }

      // 2. Process microphone buffer for waveform & fundamental pitch (Hz)
      if (micActive && analyserRef.current && audioBufferRef.current && audioCtxRef.current) {
        analyserRef.current.getFloatTimeDomainData(audioBufferRef.current);
        const currentThresholds = tracker.getThresholds();
        const audioMetrics = detectPitchAutocorrelation(
          audioBufferRef.current,
          audioCtxRef.current.sampleRate,
          { noiseFloorRms: currentThresholds.audioRmsFloor }
        );
        tracker.updateAudio(audioMetrics.rms, audioMetrics.isVocalizing);

        setMicRms(audioMetrics.rms);

        // Downsample waveform into 48 crisp points for the oscilloscope
        const buf = audioBufferRef.current;
        const step = Math.floor(buf.length / 48);
        const wave: number[] = [];
        for (let i = 0; i < 48; i++) {
          wave.push(Number((buf[i * step] || 0).toFixed(4)));
        }
        setWaveform(wave);

        if (audioMetrics.isVocalizing) {
          smoothedPitchRef.current = smoothedPitchRef.current * 0.45 + audioMetrics.pitchHz * 0.55;
        } else {
          // Decay pitch gently back toward ambient quiet range (~95 Hz or 0)
          smoothedPitchRef.current = Math.max(0, smoothedPitchRef.current * 0.72);
        }
      }

      // 3. Emit locked EdgeSignalPayload at ~2Hz into the triage dashboard
      if (now - lastEmitAtRef.current >= 500) {
        const emitDt = lastEmitAtRef.current === 0 ? 0.5 : (now - lastEmitAtRef.current) / 1000;
        lastEmitAtRef.current = now;

        const grimace = cameraActive ? Number(smoothedGrimaceRef.current.toFixed(2)) : 0.11;
        const movement = cameraActive ? Number(smoothedMovementRef.current.toFixed(2)) : 0.07;
        const pitch = micActive ? Math.round(smoothedPitchRef.current) : 108;
        const liveThresholds = tracker.getThresholds();
        setAdaptiveThresholds(liveThresholds);

        sustainedDurationRef.current = updateSustainedDuration(
          sustainedDurationRef.current,
          {
            grimace_score: grimace,
            movement_velocity: movement,
            audio_pitch_hz: pitch,
          },
          emitDt,
          liveThresholds
        );

        onLivePayloadRef.current({
          grimace_score: grimace,
          movement_velocity: movement,
          audio_pitch_hz: pitch,
          duration_sec: sustainedDurationRef.current,
        });
      }
    }, 110);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [cameraActive, micActive]);

  // Cleanup media streams on unmount
  useEffect(() => {
    return () => {
      stopCamera();
      stopMic();
    };
  }, [stopCamera, stopMic]);

  return {
    cameraActive,
    micActive,
    cameraStarting,
    micStarting,
    cameraError,
    micError,
    videoStream,
    motionBands,
    waveform,
    micRms,
    isCalibrated,
    adaptiveThresholds,
    privacyBlur,
    togglePrivacyBlur,
    startCamera,
    stopCamera,
    startMic,
    stopMic,
    startBoth,
    stopAll,
    calibrateNeutralFace,
  };
}
