/**
 * Browser loader for MediaPipe Pose Landmarker Lite, fully local:
 *   model: /models/pose_landmarker_lite.task (same model the Python edge engine uses)
 *   wasm:  /mediapipe/wasm/ (shared with the Face Landmarker)
 * GPU first, CPU fallback; resolves to null when the device can't run it (the
 * dashboard then works from the face and frame motion only).
 */

import type { PoseLandmarker } from '@mediapipe/tasks-vision';
import type { PosePoint } from './poseMetrics';

let loading: Promise<PoseLandmarker | null> | null = null;

export function loadPoseLandmarker(): Promise<PoseLandmarker | null> {
  if (loading) return loading;
  loading = (async () => {
    try {
      const { PoseLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = (import.meta.env?.BASE_URL ?? '/').replace(/\/$/, '');
      const fileset = await FilesetResolver.forVisionTasks(`${base}/mediapipe/wasm`);
      const make = (delegate: 'GPU' | 'CPU') =>
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: `${base}/models/pose_landmarker_lite.task`, delegate },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.4,
          minPosePresenceConfidence: 0.4,
          minTrackingConfidence: 0.4,
        });
      try {
        return await make('GPU');
      } catch {
        return await make('CPU');
      }
    } catch (err) {
      console.warn('[pose] Pose Landmarker unavailable:', err instanceof Error ? err.message : err);
      return null;
    }
  })();
  return loading;
}

let lastTs = 0;

/** Pose points for the current video frame, or null when no person. Never throws. */
export function detectPose(landmarker: PoseLandmarker, video: HTMLVideoElement, nowMs: number): PosePoint[] | null {
  try {
    const ts = Math.max(lastTs + 1, Math.round(nowMs));
    lastTs = ts;
    const result = landmarker.detectForVideo(video, ts);
    const pts = result.landmarks?.[0];
    if (!pts || pts.length < 25) return null;
    return pts.map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility }));
  } catch {
    return null;
  }
}
