import { spawn, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import jpeg from 'jpeg-js';
import {
  computeFrameMotionAndGrimace,
  detectPitchAutocorrelation,
  extractGrayscale,
  updateSustainedDuration,
} from '../src/services/mediaTelemetryService';
import type {
  CctvFeedCreateInput,
  EdgeSignalPayload,
  FeedSourceInfo,
  FeedSourceKind,
} from '../src/types/telemetry';
import type { LiveRelay } from './liveRelay';

const ALLOWED_PROTOCOLS = new Set(['rtsp:', 'rtsps:', 'http:', 'https:']);
const JPEG_SOI = Buffer.from([0xff, 0xd8]);
const JPEG_EOI = Buffer.from([0xff, 0xd9]);
const MAX_VIDEO_BUFFER_BYTES = 4 * 1024 * 1024;
const AUDIO_SAMPLE_RATE = 16000;
const AUDIO_WINDOW_SAMPLES = 2048;
const AUDIO_WINDOW_BYTES = AUDIO_WINDOW_SAMPLES * 2;
const DEFAULT_WAVEFORM = Array<number>(48).fill(0);

interface CctvFeedRecord {
  id: string;
  rawUrl: string;
  maskedUrl: string;
  secretPassword: string;
  info: FeedSourceInfo;
  videoProc: ChildProcess | null;
  audioProc: ChildProcess | null;
  stopping: boolean;
  prevGray: Uint8Array | null;
  baselineEdgeEnergy: number | null;
  frameCount: number;
  smoothedMovement: number;
  smoothedGrimace: number;
  smoothedPitchHz: number;
  sustainedDurationSec: number;
  latestMotionBands: number[];
  latestWaveform: number[];
  latestMicRms: number;
  lastAudioAt: number;
  lastTelemetryEmitAt: number;
  lastTelemetryTickAt: number;
  stderrTail: string[];
}

function killChildProcess(child: ChildProcess | null): void {
  if (!child || !child.pid) return;
  try {
    child.kill('SIGTERM');
  } catch {
    // Ignore errors if already exited
  }
  if (process.platform === 'win32') {
    try {
      const killer = spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
        stdio: 'ignore',
        windowsHide: true,
      });
      killer.unref();
    } catch {
      // Ignore taskkill errors
    }
  }
}

export function detectCctvKind(rawUrl: string): FeedSourceKind {
  const parsed = new URL(rawUrl);
  if (parsed.protocol === 'rtsp:' || parsed.protocol === 'rtsps:') {
    return 'cctv-rtsp';
  }
  if (
    parsed.pathname.toLowerCase().endsWith('.m3u8') ||
    rawUrl.toLowerCase().includes('.m3u8')
  ) {
    return 'cctv-hls';
  }
  return 'cctv-http';
}

export function maskUrlCredentials(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.password) {
      parsed.password = '***';
    }
    if (parsed.username && !parsed.password) {
      // Keep username visible while avoiding leaking any embedded token-like password
      return parsed.toString();
    }
    return parsed.toString();
  } catch {
    return rawUrl.replace(/\/\/([^:@/]+):([^@/]+)@/g, '//$1:***@');
  }
}

export function validateCctvUrl(rawUrl: unknown): {
  valid: boolean;
  url?: string;
  kind?: FeedSourceKind;
  maskedUrl?: string;
  error?: string;
} {
  if (typeof rawUrl !== 'string' || rawUrl.trim().length === 0) {
    return { valid: false, error: 'Camera stream URL is required.' };
  }
  const trimmed = rawUrl.trim();
  if (/[\r\n\0]/.test(trimmed)) {
    return { valid: false, error: 'Camera stream URL contains invalid control characters.' };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      error: 'Invalid camera URL. Use rtsp://, rtsps://, http://, or https://.',
    };
  }

  if (!ALLOWED_PROTOCOLS.has(parsed.protocol)) {
    return {
      valid: false,
      error: `Unsupported stream protocol "${parsed.protocol}". Allowed: rtsp://, rtsps://, http://, https://.`,
    };
  }

  return {
    valid: true,
    url: trimmed,
    kind: detectCctvKind(trimmed),
    maskedUrl: maskUrlCredentials(trimmed),
  };
}

export function extractJpegFramesFromBuffer(buffer: Buffer): {
  frames: Buffer[];
  remainder: Buffer;
} {
  const frames: Buffer[] = [];
  let offset = 0;

  while (offset < buffer.length) {
    const soi = buffer.indexOf(JPEG_SOI, offset);
    if (soi === -1) {
      // No JPEG start marker left; drop leading noise
      return { frames, remainder: Buffer.alloc(0) };
    }

    const eoi = buffer.indexOf(JPEG_EOI, soi + 2);
    if (eoi === -1) {
      // Partial frame; keep from SOI onward
      return { frames, remainder: buffer.subarray(soi) };
    }

    frames.push(Buffer.from(buffer.subarray(soi, eoi + 2)));
    offset = eoi + 2;
  }

  return { frames, remainder: Buffer.alloc(0) };
}

function scrubCredentials(text: string, rawUrl: string, maskedUrl: string, password: string): string {
  let cleaned = text.split(rawUrl).join(maskedUrl);
  if (password.length >= 2) {
    cleaned = cleaned.split(password).join('***');
  }
  return cleaned.replace(/\/\/([^:@/\s]+):([^@/\s]+)@/g, '//$1:***@');
}

export class CctvIngestor {
  private readonly liveRelay: LiveRelay;
  private readonly records = new Map<string, CctvFeedRecord>();

  constructor(liveRelay: LiveRelay) {
    this.liveRelay = liveRelay;
  }

  getFfmpegPath(): string {
    return process.env.FFMPEG_PATH?.trim() || 'ffmpeg';
  }

  startFeed(input: CctvFeedCreateInput): {
    ok: boolean;
    feed?: FeedSourceInfo;
    error?: string;
  } {
    const urlCheck = validateCctvUrl(input?.url);
    if (!urlCheck.valid || !urlCheck.url || !urlCheck.kind || !urlCheck.maskedUrl) {
      return { ok: false, error: urlCheck.error || 'Invalid camera URL.' };
    }

    const parsed = new URL(urlCheck.url);
    const bedId =
      typeof input.bedId === 'string' && input.bedId.trim().length > 0
        ? input.bedId.trim().slice(0, 60)
        : 'BED-04';
    const name =
      typeof input.name === 'string' && input.name.trim().length > 0
        ? input.name.trim().slice(0, 80)
        : `CCTV (${parsed.hostname || bedId})`;
    const transport: 'tcp' | 'udp' = input.transport === 'udp' ? 'udp' : 'tcp';
    const audioEnabled = input.audioEnabled !== false;

    const id = `cctv-${crypto.randomBytes(4).toString('hex')}`;
    const info: FeedSourceInfo = {
      id,
      bedId,
      name,
      kind: urlCheck.kind,
      status: 'connecting',
      maskedUrl: urlCheck.maskedUrl,
      transport: urlCheck.kind === 'cctv-rtsp' ? transport : undefined,
      audioEnabled,
      hasVideo: false,
      hasAudio: false,
      fps: 4,
      width: 160,
      height: 120,
      createdAt: new Date().toISOString(),
    };

    const record: CctvFeedRecord = {
      id,
      rawUrl: urlCheck.url,
      maskedUrl: urlCheck.maskedUrl,
      secretPassword: parsed.password || '',
      info,
      videoProc: null,
      audioProc: null,
      stopping: false,
      prevGray: null,
      baselineEdgeEnergy: null,
      frameCount: 0,
      smoothedMovement: 0.05,
      smoothedGrimace: 0.1,
      smoothedPitchHz: 0,
      sustainedDurationSec: 0,
      latestMotionBands: Array<number>(12).fill(0),
      latestWaveform: [...DEFAULT_WAVEFORM],
      latestMicRms: 0,
      lastAudioAt: 0,
      lastTelemetryEmitAt: 0,
      lastTelemetryTickAt: Date.now(),
      stderrTail: [],
    };

    this.records.set(id, record);
    this.liveRelay.upsertFeed(info);

    this.spawnVideoProcess(record);
    if (audioEnabled) {
      this.spawnAudioProcess(record);
    }

    return { ok: true, feed: this.liveRelay.getFeed(id) ?? info };
  }

  private buildInputArgs(record: CctvFeedRecord): string[] {
    const args: string[] = ['-hide_banner', '-loglevel', 'warning'];
    if (record.info.kind === 'cctv-rtsp') {
      args.push('-rtsp_transport', record.info.transport === 'udp' ? 'udp' : 'tcp');
    }
    args.push('-fflags', 'nobuffer', '-flags', 'low_delay', '-i', record.rawUrl);
    return args;
  }

  private spawnVideoProcess(record: CctvFeedRecord): void {
    const ffmpegBin = this.getFfmpegPath();
    const args = [
      ...this.buildInputArgs(record),
      '-an',
      '-vf',
      'scale=160:120,fps=4',
      '-f',
      'image2pipe',
      '-vcodec',
      'mjpeg',
      '-q:v',
      '5',
      'pipe:1',
    ];

    const proc = spawn(ffmpegBin, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: false,
      windowsHide: true,
    });
    record.videoProc = proc;

    let videoBuffer = Buffer.alloc(0);

    proc.stdout?.on('data', (chunk: Buffer) => {
      if (record.stopping) return;
      videoBuffer =
        videoBuffer.length > 0 ? Buffer.concat([videoBuffer, chunk]) : Buffer.from(chunk);
      if (videoBuffer.length > MAX_VIDEO_BUFFER_BYTES) {
        videoBuffer = videoBuffer.subarray(videoBuffer.length - 512 * 1024);
      }

      const { frames, remainder } = extractJpegFramesFromBuffer(videoBuffer);
      videoBuffer = Buffer.from(remainder);

      for (const frameBuf of frames) {
        this.processVideoFrame(record, frameBuf);
      }
    });

    proc.stderr?.on('data', (chunk: Buffer) => {
      const text = scrubCredentials(
        chunk.toString('utf8'),
        record.rawUrl,
        record.maskedUrl,
        record.secretPassword
      );
      for (const line of text.split(/\r?\n/)) {
        const clean = line.trim();
        if (clean) {
          record.stderrTail.push(clean);
          if (record.stderrTail.length > 8) record.stderrTail.shift();
        }
      }
    });

    proc.on('error', (err) => {
      if (record.stopping) return;
      record.videoProc = null;
      this.liveRelay.updateFeedStatus(record.id, {
        status: 'error',
        error: `Failed to spawn ffmpeg (${ffmpegBin}): ${err.message}`,
      });
    });

    proc.on('close', (code) => {
      record.videoProc = null;
      if (record.stopping) return;
      if (code !== 0) {
        const detail =
          record.stderrTail.slice(-2).join(' | ') || `ffmpeg exited with code ${code ?? 'unknown'}`;
        this.liveRelay.updateFeedStatus(record.id, {
          status: 'error',
          error: detail,
        });
      } else {
        this.liveRelay.updateFeedStatus(record.id, {
          status: 'stopped',
        });
      }
    });
  }

  private spawnAudioProcess(record: CctvFeedRecord): void {
    const ffmpegBin = this.getFfmpegPath();
    const args = [
      '-hide_banner',
      '-loglevel',
      'warning',
      ...(record.info.kind === 'cctv-rtsp'
        ? ['-rtsp_transport', record.info.transport === 'udp' ? 'udp' : 'tcp']
        : []),
      '-analyzeduration',
      '2000000',
      '-probesize',
      '500000',
      '-i',
      record.rawUrl,
      '-vn',
      '-f',
      's16le',
      '-ac',
      '1',
      '-ar',
      String(AUDIO_SAMPLE_RATE),
      'pipe:1',
    ];

    const proc = spawn(ffmpegBin, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: false,
      windowsHide: true,
    });
    record.audioProc = proc;

    let pcmBuffer = Buffer.alloc(0);

    proc.stdout?.on('data', (chunk: Buffer) => {
      if (record.stopping) return;
      pcmBuffer = pcmBuffer.length > 0 ? Buffer.concat([pcmBuffer, chunk]) : Buffer.from(chunk);

      while (pcmBuffer.length >= AUDIO_WINDOW_BYTES) {
        const slice = pcmBuffer.subarray(0, AUDIO_WINDOW_BYTES);
        pcmBuffer = pcmBuffer.subarray(AUDIO_WINDOW_BYTES);
        this.processAudioWindow(record, slice);
      }
    });

    proc.stderr?.on('data', () => {
      // Audio stream absence on video-only CCTV feeds is handled gracefully on close
    });

    proc.on('error', () => {
      record.audioProc = null;
      if (!record.stopping) {
        this.liveRelay.updateFeedStatus(record.id, { hasAudio: false });
      }
    });

    proc.on('close', () => {
      record.audioProc = null;
      if (!record.stopping && !record.lastAudioAt) {
        this.liveRelay.updateFeedStatus(record.id, { hasAudio: false });
      }
    });
  }

  private processVideoFrame(record: CctvFeedRecord, frameBuf: Buffer): void {
    let width = 160;
    let height = 120;

    try {
      const decoded = jpeg.decode(frameBuf, { useTArray: true, formatAsRGBA: true });
      width = decoded.width;
      height = decoded.height;
      const rgba = new Uint8ClampedArray(
        decoded.data.buffer,
        decoded.data.byteOffset,
        decoded.data.byteLength
      );
      const currGray = extractGrayscale(rgba, width * height);
      const prevGray =
        record.prevGray && record.prevGray.length === currGray.length ? record.prevGray : null;

      const vision = computeFrameMotionAndGrimace(
        prevGray,
        currGray,
        width,
        height,
        record.baselineEdgeEnergy
      );
      record.prevGray = currGray;
      record.frameCount += 1;

      if (
        record.baselineEdgeEnergy === null &&
        record.frameCount >= 2 &&
        vision.rawEdgeEnergy > 3 &&
        vision.movementVelocity < 0.25
      ) {
        record.baselineEdgeEnergy = vision.rawEdgeEnergy;
      }

      if (record.frameCount === 1) {
        record.smoothedMovement = vision.movementVelocity;
        record.smoothedGrimace = vision.grimaceScore;
      } else {
        record.smoothedMovement = record.smoothedMovement * 0.55 + vision.movementVelocity * 0.45;
        record.smoothedGrimace = record.smoothedGrimace * 0.65 + vision.grimaceScore * 0.35;
      }
      record.latestMotionBands = vision.motionBands;
    } catch {
      // Skip malformed JPEG frames gracefully while still forwarding valid frames
      return;
    }

    const now = Date.now();
    this.liveRelay.publishFrame(record.id, frameBuf, width, height, now);

    // Emit telemetry immediately on the first two frames, then at ~2Hz (450ms)
    if (record.frameCount <= 2 || now - record.lastTelemetryEmitAt >= 450) {
      const dtSec = Math.min(2, Math.max(0.1, (now - record.lastTelemetryTickAt) / 1000));
      record.lastTelemetryTickAt = now;
      record.lastTelemetryEmitAt = now;

      const hasRecentAudio = record.lastAudioAt > 0 && now - record.lastAudioAt <= 2500;
      const audioPitchHz = hasRecentAudio ? Math.round(record.smoothedPitchHz) : 0;
      const grimaceScore = Number(Math.min(1, Math.max(0, record.smoothedGrimace)).toFixed(3));
      const movementVelocity = Number(Math.min(1, Math.max(0, record.smoothedMovement)).toFixed(3));

      record.sustainedDurationSec = updateSustainedDuration(
        record.sustainedDurationSec,
        {
          grimace_score: grimaceScore,
          movement_velocity: movementVelocity,
          audio_pitch_hz: audioPitchHz,
        },
        dtSec
      );

      const payload: EdgeSignalPayload = {
        grimace_score: grimaceScore,
        movement_velocity: movementVelocity,
        audio_pitch_hz: audioPitchHz,
        duration_sec: record.sustainedDurationSec,
      };

      this.liveRelay.publishTelemetry(record.id, payload, {
        motionBands: record.latestMotionBands,
        waveform: record.latestWaveform,
        micRms: record.latestMicRms,
        ts: now,
      });
    }
  }

  private processAudioWindow(record: CctvFeedRecord, pcmSlice: Buffer): void {
    const samples = new Float32Array(AUDIO_WINDOW_SAMPLES);
    for (let i = 0; i < AUDIO_WINDOW_SAMPLES; i++) {
      samples[i] = pcmSlice.readInt16LE(i * 2) / 32768;
    }

    const metrics = detectPitchAutocorrelation(samples, AUDIO_SAMPLE_RATE);
    record.latestMicRms = metrics.rms;
    record.lastAudioAt = Date.now();

    const step = Math.floor(samples.length / 48);
    const wave: number[] = [];
    for (let i = 0; i < 48; i++) {
      wave.push(Number((samples[i * step] || 0).toFixed(4)));
    }
    record.latestWaveform = wave;

    if (metrics.isVocalizing) {
      record.smoothedPitchHz =
        record.smoothedPitchHz > 0
          ? record.smoothedPitchHz * 0.45 + metrics.pitchHz * 0.55
          : metrics.pitchHz;
    } else {
      record.smoothedPitchHz = Math.max(0, record.smoothedPitchHz * 0.72);
    }

    if (!record.info.hasAudio) {
      record.info.hasAudio = true;
      this.liveRelay.updateFeedStatus(record.id, { hasAudio: true });
    }
  }

  stopFeed(feedId: string): boolean {
    const record = this.records.get(feedId);
    if (!record) return false;

    record.stopping = true;
    killChildProcess(record.videoProc);
    killChildProcess(record.audioProc);
    record.videoProc = null;
    record.audioProc = null;

    this.records.delete(feedId);
    this.liveRelay.removeFeed(feedId);
    return true;
  }

  dispose(): void {
    for (const feedId of Array.from(this.records.keys())) {
      this.stopFeed(feedId);
    }
  }
}
