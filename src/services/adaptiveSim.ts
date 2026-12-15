/**
 * Simulation harness for the browser webcam/mic adaptive thresholds.
 *
 * Feeds synthetic sessions (room noise, real movement, slow grimace, moaning...) through
 * the SAME per-tick logic the dashboard uses (LiveSignalProcessor, 110 ms ticks, 2 Hz
 * readings) and scores every reading with the dashboard's own classifier. Used by
 * adaptiveThresholds.test.ts and runnable directly:
 *
 *     npx tsx src/services/adaptiveSim.ts
 *
 * Synthetic data: it checks the logic, not real-camera accuracy.
 */

import { classifyEdgeSignal } from './triageService';
import { LiveSignalProcessor, detectPitchAutocorrelation } from './mediaTelemetryService';
import type { TriageTier } from '../types/telemetry';

export interface SimFrame {
  motion: number; // raw frame-difference motion (0..1) before any adaptation
  /** Part of `motion` that is room-wide (fan, flicker, exposure, camera noise): spread
   *  evenly over the 12 strips. The rest is the patient, concentrated in 4 strips.
   *  Default: only normal camera noise (<= 0.07) is room-wide. */
  room?: number;
  edge: number; // raw facial edge energy
  flux: number; // facial ROI contraction flux
  audio: { rms: number; periodic: boolean; pitchHz: number };
}

export interface SimScenario {
  name: string;
  seconds: number;
  frame: (t: number, rnd: () => number) => SimFrame;
  /** Seconds where at least MEDIUM is expected (anything else must stay LOW). */
  alertWindow?: [number, number];
  /** Ignore readings before this time when counting false alerts (calibration). */
  settleSec?: number;
}

export interface SimResult {
  name: string;
  falseAlertRate: number; // share of readings outside alertWindow (after settle) that were >= MEDIUM
  sensitivity: number | null; // share of readings inside alertWindow that were >= MEDIUM
  firstAlertDelay: number | null; // seconds from window start to first >= MEDIUM
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rnd: () => number): number {
  const u = Math.max(1e-9, rnd());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd());
}

const SAMPLE_RATE = 48000;

function audioBuffer(a: SimFrame['audio'], rnd: () => number): Float32Array {
  const buf = new Float32Array(2048);
  const voiceRms = a.periodic ? a.rms : 0;
  const noiseRms = a.periodic ? Math.max(0.004, a.rms * 0.25) : a.rms;
  for (let i = 0; i < buf.length; i++) {
    const t = i / SAMPLE_RATE;
    let v = 0;
    if (voiceRms > 0) {
      // voiced sound: fundamental + 2 harmonics, normalised to the target rms
      v =
        (Math.sin(2 * Math.PI * a.pitchHz * t) +
          0.5 * Math.sin(2 * Math.PI * 2 * a.pitchHz * t) +
          0.25 * Math.sin(2 * Math.PI * 3 * a.pitchHz * t)) *
        (voiceRms / 0.81);
    }
    buf[i] = v + gauss(rnd) * noiseRms;
  }
  return buf;
}

const RANK: Record<TriageTier, number> = { LOW: 0, MEDIUM: 1, HIGH: 2, CRITICAL: 3 };

export function runSimScenario(sc: SimScenario, seed = 1, adaptive = true, mic = true): SimResult {
  const rnd = mulberry32(seed);
  const proc = new LiveSignalProcessor({ adaptive });
  const tick = 0.11;
  let nextEmit = 0.5;
  let outside = 0;
  let outsideAlerts = 0;
  let inside = 0;
  let insideAlerts = 0;
  let first: number | null = null;

  for (let t = 0; t <= sc.seconds; t += tick) {
    const f = sc.frame(t, rnd);
    const motion = Math.min(1, Math.max(0, f.motion));
    const room = Math.min(motion, f.room ?? 0.07);
    const patient = Math.max(0, motion - room);
    const motionBands = Array.from({ length: 12 }, (_, i) =>
      Math.max(0, room * (1 + gauss(rnd) * 0.1) + (i >= 4 && i < 8 ? patient * 3 : 0))
    );
    proc.processVision({ movementVelocity: motion, rawEdgeEnergy: f.edge, roiFlux: f.flux, motionBands }, t);
    if (mic) {
      const pitch = detectPitchAutocorrelation(audioBuffer(f.audio, rnd), SAMPLE_RATE, {
        noiseFloorRms: proc.thresholds().audioRmsFloor,
      });
      proc.processAudio(pitch, t);
    }

    if (t >= nextEmit) {
      nextEmit += 0.5;
      const { payload, thresholds } = proc.emit(0.5, { camera: true, mic });
      const tier = classifyEdgeSignal(payload, thresholds).tier;
      const alert = RANK[tier] >= RANK.MEDIUM;
      const w = sc.alertWindow;
      if (w && t >= w[0] && t <= w[1]) {
        inside++;
        if (alert) {
          insideAlerts++;
          if (first === null) first = t - w[0];
        }
      } else if (t >= (sc.settleSec ?? 0) && !(w && t > w[1] && t < w[1] + 6)) {
        // (the first 6 s after an episode may still show its tail: not counted)
        outside++;
        if (alert) outsideAlerts++;
      }
    }
  }
  return {
    name: sc.name,
    falseAlertRate: outside ? outsideAlerts / outside : 0,
    sensitivity: inside ? insideAlerts / inside : null,
    firstAlertDelay: first,
  };
}

// ------------------------------------------------------------------------ scenarios

const QUIET = (rnd: () => number) => ({ rms: 0.006 + Math.abs(gauss(rnd)) * 0.002, periodic: false, pitchHz: 0 });
const restFace = (rnd: () => number) => 20 + gauss(rnd) * 0.6;
const restFlux = (rnd: () => number) => Math.abs(gauss(rnd)) * 1.5;

export const SIM_SCENARIOS: SimScenario[] = [
  {
    name: 'quiet room, still patient',
    seconds: 120,
    frame: (_t, r) => ({ motion: 0.05 + gauss(r) * 0.015, edge: restFace(r), flux: restFlux(r), audio: QUIET(r) }),
  },
  {
    name: 'noisy room (fan/flicker), still',
    seconds: 120,
    settleSec: 15,
    frame: (_t, r) => {
      const room = 0.2 + gauss(r) * 0.05;
      return { motion: room, room, edge: restFace(r), flux: restFlux(r), audio: QUIET(r) };
    },
  },
  {
    name: 'noisy room + real restlessness',
    seconds: 120,
    settleSec: 15,
    alertWindow: [60, 90],
    frame: (t, r) => ({
      room: 0.2,
      motion: 0.2 + gauss(r) * 0.05 + (t >= 60 && t <= 90 ? 0.35 + gauss(r) * 0.08 : 0),
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'quiet room, 60 s moderate restlessness',
    seconds: 120,
    alertWindow: [30, 90],
    frame: (t, r) => ({
      motion: t >= 30 && t <= 90 ? 0.36 + gauss(r) * 0.06 : 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'very noisy room (fan+flicker), still',
    seconds: 150,
    settleSec: 15,
    frame: (_t, r) => {
      const room = 0.3 + gauss(r) * 0.06;
      return { motion: room, room, edge: restFace(r), flux: restFlux(r), audio: QUIET(r) };
    },
  },
  {
    name: 'very noisy room + real restlessness',
    seconds: 150,
    settleSec: 15,
    alertWindow: [80, 110],
    frame: (t, r) => ({
      room: 0.3,
      motion: 0.3 + gauss(r) * 0.06 + (t >= 80 && t <= 110 ? 0.4 + gauss(r) * 0.1 : 0),
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'fan switched on at 40 s (room changes)',
    seconds: 300,
    settleSec: 200, // after the 2-min relearn it must be quiet again
    frame: (t, r) => ({
      room: t < 40 ? 0.07 : 0.36, // ceiling fan: the whole picture flickers
      motion: (t < 40 ? 0.05 : 0.32) + gauss(r) * 0.04,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'soft moan in a humming room',
    seconds: 90,
    settleSec: 10,
    alertWindow: [40, 55],
    frame: (t, r) => ({
      motion: 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: t >= 40 && t <= 55 ? { rms: 0.05, periodic: true, pitchHz: 250 } : { rms: 0.03, periodic: false, pitchHz: 0 },
    }),
  },
  {
    name: 'grimace building slowly (30 s)',
    seconds: 120,
    alertWindow: [36, 120],
    frame: (t, r) => {
      const k = t < 30 ? 0 : Math.min(1, (t - 30) / 30);
      return { motion: 0.05 + gauss(r) * 0.015, edge: 20 + 14 * k + gauss(r) * 0.6, flux: restFlux(r) + 4 * k, audio: QUIET(r) };
    },
  },
  {
    name: 'resting face +15% (light change)',
    seconds: 150,
    settleSec: 60,
    frame: (t, r) => ({ motion: 0.05 + gauss(r) * 0.015, edge: (t < 30 ? 20 : 23) + gauss(r) * 0.6, flux: restFlux(r), audio: QUIET(r) }),
  },
  {
    name: 'humming room, then moaning',
    seconds: 90,
    settleSec: 10,
    alertWindow: [40, 55],
    frame: (t, r) => ({
      motion: 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: t >= 40 && t <= 55 ? { rms: 0.07, periodic: true, pitchHz: 260 } : { rms: 0.03, periodic: false, pitchHz: 0 },
    }),
  },
  {
    name: 'loud TV room, then a scream',
    seconds: 90,
    settleSec: 10,
    alertWindow: [40, 50],
    frame: (t, r) => ({
      motion: 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: t >= 40 && t <= 50 ? { rms: 0.18, periodic: true, pitchHz: 340 } : { rms: 0.05, periodic: false, pitchHz: 0 },
    }),
  },
];

/**
 * HELD-OUT scenarios: written after the v3 tuning and never used to tune it.
 * `npx tsx src/services/adaptiveSim.ts --heldout`
 */
export const HELDOUT_SCENARIOS: SimScenario[] = [
  {
    name: 'bursty restlessness (2-4 s bursts)',
    seconds: 120,
    alertWindow: [30, 90],
    frame: (t, r) => {
      // bursts of movement with short rests, like a patient in pain shifting around
      const phase = (t - 30) % 5;
      const moving = t >= 30 && t <= 90 && phase < 3.2;
      return { motion: (moving ? 0.5 : 0.05) + gauss(r) * 0.04, edge: restFace(r), flux: restFlux(r), audio: QUIET(r) };
    },
  },
  {
    name: '3-min sustained agitation',
    seconds: 260,
    alertWindow: [40, 220],
    frame: (t, r) => ({
      motion: t >= 40 && t <= 220 ? 0.42 + gauss(r) * 0.08 : 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'already moving when camera starts',
    seconds: 120,
    alertWindow: [60, 80],
    frame: (t, r) => ({
      motion: (t < 15 || (t >= 60 && t <= 80) ? 0.42 : 0.05) + gauss(r) * 0.04,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'door slam (one loud bang)',
    seconds: 60,
    settleSec: 5,
    frame: (t, r) => ({
      motion: 0.05 + gauss(r) * 0.015,
      edge: restFace(r),
      flux: restFlux(r),
      audio: t >= 30 && t <= 30.3 ? { rms: 0.35, periodic: false, pitchHz: 0 } : QUIET(r),
    }),
  },
  {
    name: 'auto-exposure flicker spikes',
    seconds: 120,
    settleSec: 5,
    frame: (t, r) => ({
      motion: (t % 5 < 0.25 ? 0.55 : 0.07) + gauss(r) * 0.02, // brief whole-frame jumps
      room: 1,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'sunlight drift (noise 0.05 -> 0.28)',
    seconds: 360,
    settleSec: 5,
    frame: (t, r) => ({
      motion: 0.05 + 0.23 * Math.min(1, t / 300) + gauss(r) * 0.04,
      room: 1,
      edge: restFace(r),
      flux: restFlux(r),
      audio: QUIET(r),
    }),
  },
  {
    name: 'grimace in a very noisy room',
    seconds: 130,
    settleSec: 15,
    alertWindow: [66, 130],
    frame: (t, r) => {
      const k = t < 60 ? 0 : Math.min(1, (t - 60) / 20);
      return { motion: 0.3 + gauss(r) * 0.06, room: 1, edge: 20 + 14 * k + gauss(r) * 0.6, flux: restFlux(r) + 4 * k, audio: QUIET(r) };
    },
  },
];

function fmt(n: number | null, pct = true): string {
  if (n === null) return '   -';
  return pct ? `${Math.round(n * 100)}%`.padStart(4) : `${n.toFixed(1)}s`.padStart(6);
}

if (process.argv[1] && /adaptiveSim\.ts$/.test(process.argv[1])) {
  console.log(`${'scenario'.padEnd(40)} false-alerts  caught   first-alert`);
  const heldout = process.argv.includes('--heldout');
  const seeds = heldout ? [1, 2, 3, 4, 5] : [1, 2, 3];
  for (const sc of heldout ? HELDOUT_SCENARIOS : SIM_SCENARIOS) {
    const usesMic = /moan|scream|slam|humming|TV/i.test(sc.name);
    const runs = seeds.map((s) => runSimScenario(sc, s, process.env.ADAPTIVE !== 'off', usesMic));
    const avg = (xs: (number | null)[]) => {
      const v = xs.filter((x): x is number => x !== null);
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    console.log(
      `${sc.name.padEnd(40)} ${fmt(avg(runs.map((r) => r.falseAlertRate))).padStart(8)}     ${fmt(avg(runs.map((r) => r.sensitivity)))}   ${fmt(avg(runs.map((r) => r.firstAlertDelay)), false)}`
    );
  }
}
