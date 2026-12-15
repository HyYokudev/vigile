/**
 * Browser loader for MediaPipe Face Landmarker (blendshapes + head pose), fully local:
 *   model: /models/face_landmarker.task   (committed, 3.7 MB)
 *   wasm:  /mediapipe/wasm/                (copied from node_modules by
 *                                           scripts/copy-mediapipe-wasm.mjs before dev/build)
 * No network needed at runtime. GPU first, CPU fallback; resolves to null when the
 * device can't run it, and the dashboard falls back to the old edge-energy grimace.
 */

import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { Blendshapes, FaceObservation } from './faceMetrics';

let loading: Promise<FaceLandmarker | null> | null = null;
let lastError: string | null = null;

export function faceLandmarkerError(): string | null {
  return lastError;
}

export function loadFaceLandmarker(): Promise<FaceLandmarker | null> {
  if (loading) return loading;
  loading = (async () => {
    try {
      const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = (import.meta.env?.BASE_URL ?? '/').replace(/\/$/, '');
      const fileset = await FilesetResolver.forVisionTasks(`${base}/mediapipe/wasm`);
      const make = (delegate: 'GPU' | 'CPU') =>
        FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: `${base}/models/face_landmarker.task`, delegate },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      try {
        return await make('GPU');
      } catch {
        return await make('CPU');
      }
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      console.warn('[face] Face Landmarker unavailable, using the edge-energy fallback:', lastError);
      return null;
    }
  })();
  return loading;
}

let lastTs = 0;

/** Runs the landmarker on the current video frame. Never throws. */
export function detectFace(landmarker: FaceLandmarker, video: HTMLVideoElement, nowMs: number): FaceObservation {
  try {
    const ts = Math.max(lastTs + 1, Math.round(nowMs)); // must strictly increase
    lastTs = ts;
    const result = landmarker.detectForVideo(video, ts);
    const cats = result.faceBlendshapes?.[0]?.categories;
    if (!cats || cats.length === 0) return { blendshapes: null };
    const blendshapes: Blendshapes = {};
    for (const c of cats) blendshapes[c.categoryName] = c.score;
    const matrix = result.facialTransformationMatrixes?.[0]?.data ?? null;
    return { blendshapes, matrix: matrix ? Array.from(matrix) : null };
  } catch {
    return { blendshapes: null };
  }
}
