import { useCallback, useEffect, useRef, useState } from 'react';
import type { FaceLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { FaceStatus } from '../services/faceMetrics';
import { detectFace, loadFaceLandmarker } from '../services/faceLandmarker';
import { detectPose, loadPoseLandmarker } from '../services/poseLandmarker';
import type { PoseStatus } from '../services/poseMetrics';
import type { ResponsivenessStatus } from '../services/responsiveness';
import {
  PATIENT_PHRASES,
  SPEECH_LANG,
  patientClipUrl,
  type PatientPhrase,
  type PromptLanguage,
} from '../services/voiceBank';
import { playVoiceAlert } from '../services/voiceService';
import { apiFetch } from '../services/remoteClient';
import {
  type AdaptiveThresholds,
  type FaceSource,
  type VisionOpinion,
  LiveSignalProcessor,
  computeFrameMotionAndGrimace,
  detectPitchAutocorrelation,
  extractGrayscale,
} from '../services/mediaTelemetryService';
import type { EdgeSignalPayload } from '../types/telemetry';

interface UseLiveSensorsOptions {
  onLivePayload: (payload: EdgeSignalPayload) => void;
  /** Speak face-monitor prompts (ElevenLabs, browser fallback) to the patient. */
  voiceEnabled?: boolean;
  voiceLanguage?: PromptLanguage;
  /** Send a small still frame to Gemini every few seconds for a second opinion. */
  visionEnabled?: boolean;
}

export type LiveFaceStatus = FaceStatus & { source: FaceSource; landmarkerReady: boolean };

export interface LiveVisionStatus {
  enabled: boolean;
  pending: boolean;
  /** Latest opinion and how old it is. */
  latest: (VisionOpinion & { ageSec: number }) | null;
  /** Level confirmed on 2 frames in a row (feeds the tier). */
  confirmed: VisionOpinion['level'] | null;
  error: string | null;
}

/** Seconds between AI vision snapshots while someone is in view. */
const VISION_INTERVAL_MS = 8000;
const VISION_RETRY_MS = 20000;
const SNAPSHOT_WIDTH = 320;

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
  faceStatus: LiveFaceStatus;
  poseStatus: PoseStatus & { ready: boolean };
  lifeStatus: ResponsivenessStatus;
  visionStatus: LiveVisionStatus;
  /** Nurse checked the patient: clear latched alarms (unresponsive, fall). */
  acknowledgePatient: () => void;
  privacyBlur: boolean;
  togglePrivacyBlur: () => void;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  startMic: () => Promise<void>;
  stopMic: () => void;
  startBoth: () => Promise<void>;
  stopAll: () => void;
  calibrateNeutralFace: () => void;
  /** Forget the learned room noise (e.g. after moving the camera). */
  relearnRoom: () => void;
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

export function useLiveSensors({
  onLivePayload,
  voiceEnabled = false,
  voiceLanguage = 'en',
  visionEnabled = true,
}: UseLiveSensorsOptions): LiveSensorsState {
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
  const voiceRef = useRef({ enabled: voiceEnabled, lang: voiceLanguage });
  voiceRef.current = { enabled: voiceEnabled, lang: voiceLanguage };
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const poseLandmarkerRef = useRef<PoseLandmarker | null>(null);
  const visionEnabledRef = useRef(visionEnabled);
  visionEnabledRef.current = visionEnabled;
  const snapshotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const visionRef = useRef({ inFlight: false, nextAt: 0, error: null as string | null });
  const tickCountRef = useRef(0);

  // Media streams & Web Audio refs
  const videoStreamRef = useRef<MediaStream | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const hiddenVideoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const prevGrayRef = useRef<Uint8Array | null>(null);
  // All per-tick signal processing (adaptive baselines, smoothing, sustained duration)
  // lives in LiveSignalProcessor so it is unit-tested and simulated (adaptiveSim.ts).
  const processorRef = useRef<LiveSignalProcessor | null>(null);
  if (!processorRef.current) {
    processorRef.current = new LiveSignalProcessor();
  }
  const [adaptiveThresholds, setAdaptiveThresholds] = useState<AdaptiveThresholds>(() =>
    processorRef.current!.thresholds()
  );
  const [faceStatus, setFaceStatus] = useState<LiveFaceStatus>(() => ({
    ...processorRef.current!.faceStatus(),
    landmarkerReady: false,
  }));
  const [poseStatus, setPoseStatus] = useState<PoseStatus & { ready: boolean }>(() => ({
    ...processorRef.current!.poseStatus(),
    ready: false,
  }));
  const [lifeStatus, setLifeStatus] = useState<ResponsivenessStatus>(() => processorRef.current!.lifeStatus());
  const [visionStatus, setVisionStatus] = useState<LiveVisionStatus>({
    enabled: visionEnabled,
    pending: false,
    latest: null,
    confirmed: null,
    error: null,
  });

  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioBufferRef = useRef<Float32Array<ArrayBuffer> | null>(null);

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
    if (processorRef.current) {
      if (micStreamRef.current) processorRef.current.resetCamera();
      else processorRef.current.reset();
      setAdaptiveThresholds(processorRef.current.thresholds());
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

      // Face monitor (MediaPipe Face Landmarker, local files). Loads once; if it can't
      // run here the dashboard keeps the edge-energy grimace as a fallback.
      void loadFaceLandmarker().then((lm) => {
        landmarkerRef.current = lm;
      });
      // Body (posture, falls, limb movement for the signs-of-life check).
      void loadPoseLandmarker().then((pl) => {
        poseLandmarkerRef.current = pl;
      });

      videoStreamRef.current = stream;
      hiddenVideoRef.current = videoEl;
      canvasRef.current = canvas;
      prevGrayRef.current = null;
      processorRef.current?.resetCamera();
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
          // Off: browser noise suppression treats a long, steady moan like background
          // noise and fades it out. The adaptive mic floor handles room noise instead.
          noiseSuppression: false,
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
    if (processorRef.current) {
      processorRef.current.reset();
      setAdaptiveThresholds(processorRef.current.thresholds());
    }
  }, [stopCamera, stopMic]);

  const calibrateNeutralFace = useCallback(() => {
    const proc = processorRef.current;
    if (proc && proc.calibrateNeutralFace()) {
      setAdaptiveThresholds(proc.thresholds());
      setIsCalibrated(true);
    }
  }, []);

  const relearnRoom = useCallback(() => {
    const proc = processorRef.current;
    if (proc) {
      proc.tracker.relearnRoom();
      setAdaptiveThresholds(proc.thresholds());
    }
  }, []);

  const acknowledgePatient = useCallback(() => {
    const proc = processorRef.current;
    if (proc) {
      proc.acknowledge(performance.now() / 1000);
      setLifeStatus(proc.lifeStatus());
    }
  }, []);

  const togglePrivacyBlur = useCallback(() => {
    setPrivacyBlur((prev) => !prev);
  }, []);

  // Processing loop while camera OR mic is active
  useEffect(() => {
    if (!cameraActive && !micActive) return;

    let lastTick = performance.now();

    const speakToPatient = (phrase: PatientPhrase) => {
      const voice = voiceRef.current;
      void playVoiceAlert(PATIENT_PHRASES[phrase][voice.lang], voice.enabled, {
        lang: SPEECH_LANG[voice.lang],
        clips: [patientClipUrl(phrase, voice.lang)],
      });
    };

    const handleLifeEvents = (events: ReturnType<LiveSignalProcessor['updateLife']>) => {
      for (const ev of events) {
        if (ev.type === 'check-started') {
          speakToPatient('stimulus');
          // Ask the AI vision check for a look right now as well.
          visionRef.current.nextAt = Math.min(visionRef.current.nextAt, performance.now());
        } else if (ev.type === 'responded') {
          speakToPatient('responded');
        }
      }
    };

    const requestVision = (video: HTMLVideoElement, nowMs: number) => {
      const proc = processorRef.current!;
      if (!snapshotCanvasRef.current) snapshotCanvasRef.current = document.createElement('canvas');
      const c = snapshotCanvasRef.current;
      const w = SNAPSHOT_WIDTH;
      const h = Math.round((SNAPSHOT_WIDTH * (video.videoHeight || 480)) / (video.videoWidth || 640));
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, w, h);
      const image = c.toDataURL('image/jpeg', 0.62);
      const capturedWhileSpeaking = proc.faceStatus().speaking;
      visionRef.current.inFlight = true;
      visionRef.current.nextAt = nowMs + VISION_INTERVAL_MS;
      void apiFetch('/api/vision/assess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image }),
        timeoutMs: 15000,
      })
        .then((r) => r.json())
        .then((data: { ok?: boolean; provider?: string; reason?: string; assessment?: {
          personVisible: boolean; distressLevel: VisionOpinion['level']; summary: string;
          appearsUnresponsive: boolean; painExpression: boolean; } }) => {
          if (!data?.ok || !data.assessment) {
            visionRef.current.error = data?.reason ?? 'AI vision unavailable';
            visionRef.current.nextAt = performance.now() + VISION_RETRY_MS;
            return;
          }
          visionRef.current.error = null;
          const a = data.assessment;
          const t = performance.now() / 1000;
          const { requestCheck } = proc.processVisionOpinion(
            {
              level: a.distressLevel,
              summary: a.summary,
              appearsUnresponsive: a.appearsUnresponsive,
              painExpression: a.painExpression,
              personVisible: a.personVisible,
              provider: data.provider,
            },
            t,
            { capturedWhileSpeaking }
          );
          if (requestCheck) handleLifeEvents(proc.responsiveness.requestCheck(requestCheck, t));
        })
        .catch(() => {
          visionRef.current.error = 'AI vision unreachable';
          visionRef.current.nextAt = performance.now() + VISION_RETRY_MS;
        })
        .finally(() => {
          visionRef.current.inFlight = false;
        });
    };
    const intervalId = window.setInterval(() => {
      const now = performance.now();
      const dtSec = Math.min(1, Math.max(0.05, (now - lastTick) / 1000));
      lastTick = now;

      const proc = processorRef.current!;
      const nowSec = now / 1000;

      // 1. Process microphone buffer first so same-tick audio cues inform face speech detection
      if (micActive && analyserRef.current && audioBufferRef.current && audioCtxRef.current) {
        analyserRef.current.getFloatTimeDomainData(audioBufferRef.current);
        const audioMetrics = detectPitchAutocorrelation(
          audioBufferRef.current,
          audioCtxRef.current.sampleRate,
          { noiseFloorRms: proc.thresholds().audioRmsFloor }
        );
        proc.processAudio(audioMetrics, nowSec);

        setMicRms(audioMetrics.rms);

        // Downsample waveform into 48 crisp points for the oscilloscope
        const buf = audioBufferRef.current;
        const step = Math.floor(buf.length / 48);
        const wave: number[] = [];
        for (let i = 0; i < 48; i++) {
          wave.push(Number((buf[i * step] || 0).toFixed(4)));
        }
        setWaveform(wave);
      }

      // 2. Process camera frame for facial grimace & optical motion velocity
      if (cameraActive && hiddenVideoRef.current && canvasRef.current) {
        const video = hiddenVideoRef.current;
        if (video.readyState >= 2) {
          const ctx = canvasRef.current.getContext('2d', { willReadFrequently: true });
          if (ctx) {
            ctx.drawImage(video, 0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
            const imgData = ctx.getImageData(0, 0, PROCESS_WIDTH, PROCESS_HEIGHT);
            const gray = extractGrayscale(imgData.data, PROCESS_WIDTH * PROCESS_HEIGHT);
            const vision = computeFrameMotionAndGrimace(
              prevGrayRef.current,
              gray,
              PROCESS_WIDTH,
              PROCESS_HEIGHT,
              proc.tracker.faceReference()
            );
            prevGrayRef.current = gray;

            // Face landmarks -> pain units (expression, not motion), ~9 fps.
            if (landmarkerRef.current) {
              const events = proc.processFace(detectFace(landmarkerRef.current, video, now), nowSec);
              for (const ev of events) {
                if (ev === 'calibration-started') speakToPatient('calibrate');
                else if (ev === 'sustained-pain') speakToPatient('pain');
              }
            }
            // Body pose, every other frame (~4.5 fps is plenty for posture and falls).
            tickCountRef.current++;
            if (poseLandmarkerRef.current && tickCountRef.current % 2 === 0) {
              const aspect = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 4 / 3;
              proc.processPose(detectPose(poseLandmarkerRef.current, video, now), nowSec, aspect);
            }
            // Signs of life -> Active Stimulus Check (spoken) -> unresponsive.
            handleLifeEvents(proc.updateLife(nowSec));

            // AI vision second opinion on a small still frame while someone is in view.
            const someoneInView = proc.lifeStatus().personVisible;
            if (visionEnabledRef.current && someoneInView && now >= visionRef.current.nextAt && !visionRef.current.inFlight) {
              requestVision(video, now);
            }

            const wasCalibrated = proc.calibrated;
            // Adaptive baselines + smoothing (grimace re-scored vs the learned face).
            proc.processVision(vision, nowSec);
            if (!wasCalibrated && proc.calibrated) setIsCalibrated(true);
            setMotionBands(vision.motionBands);
          }
        }
      }

      // 3. Emit locked EdgeSignalPayload at ~2Hz into the triage dashboard
      if (now - lastEmitAtRef.current >= 500) {
        const emitDt = lastEmitAtRef.current === 0 ? 0.5 : (now - lastEmitAtRef.current) / 1000;
        lastEmitAtRef.current = now;

        const { payload, thresholds } = proc.emit(emitDt, { camera: cameraActive, mic: micActive });
        setAdaptiveThresholds(thresholds);
        setFaceStatus({ ...proc.faceStatus(), landmarkerReady: landmarkerRef.current !== null });
        setPoseStatus({ ...proc.poseStatus(), ready: poseLandmarkerRef.current !== null });
        setLifeStatus(proc.lifeStatus());
        const vs = proc.visionState(nowSec);
        setVisionStatus({
          enabled: visionEnabledRef.current,
          pending: visionRef.current.inFlight,
          latest: vs.latest ? { ...vs.latest, ageSec: Math.max(0, Math.round(nowSec - vs.latest.at)) } : null,
          confirmed: vs.confirmed,
          error: visionRef.current.error,
        });
        onLivePayloadRef.current(payload);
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
    faceStatus,
    poseStatus,
    lifeStatus,
    visionStatus,
    acknowledgePatient,
    privacyBlur,
    togglePrivacyBlur,
    startCamera,
    stopCamera,
    startMic,
    stopMic,
    startBoth,
    stopAll,
    calibrateNeutralFace,
    relearnRoom,
  };
}
