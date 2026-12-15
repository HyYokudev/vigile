/**
 * Offline local siren.
 *
 * CRITICAL must be heard even when the dashboard tab is closed, muted, or blocked by
 * browser autoplay rules. The server writes a two-tone alarm WAV once and plays it with
 * the operating system's own player (PowerShell SoundPlayer on Windows, afplay on macOS,
 * aplay on Linux). No network, no browser, no extra npm packages.
 *
 * Turn off with LOCAL_SIREN=off in .env.
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const SAMPLE_RATE = 22050;

/** Builds a mono 16-bit PCM WAV: three pulses of the 880 / 1046 / 880 Hz medical cadence. */
export function buildSirenWav(pulses = 3): Buffer {
  const tones = [880, 1046.5, 880];
  const toneSec = 0.13;
  const gapSec = 0.03;
  const pulseGapSec = 0.5;
  const samples: number[] = [];

  for (let p = 0; p < pulses; p++) {
    for (const freq of tones) {
      const n = Math.floor(toneSec * SAMPLE_RATE);
      for (let i = 0; i < n; i++) {
        // Short attack/decay envelope so the tone does not click.
        const env = Math.min(1, i / 200, (n - i) / 200);
        samples.push(Math.sin((2 * Math.PI * freq * i) / SAMPLE_RATE) * env * 0.6);
      }
      for (let i = 0; i < gapSec * SAMPLE_RATE; i++) samples.push(0);
    }
    for (let i = 0; i < pulseGapSec * SAMPLE_RATE; i++) samples.push(0);
  }

  const dataSize = samples.length * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16); // PCM chunk size
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(SAMPLE_RATE, 24);
  buf.writeUInt32LE(SAMPLE_RATE * 2, 28); // byte rate
  buf.writeUInt16LE(2, 32); // block align
  buf.writeUInt16LE(16, 34); // bits per sample
  buf.write('data', 36);
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  return buf;
}

export interface LocalSirenOptions {
  dir: string;
  enabled: boolean;
  /** Minimum gap between two sirens, so a burst of CRITICAL frames plays once. */
  cooldownMs?: number;
  /** Injected for tests. */
  spawnImpl?: typeof spawn;
}

export class LocalSiren {
  readonly file: string;
  private enabled: boolean;
  private readonly cooldownMs: number;
  private readonly spawnImpl: typeof spawn;
  private lastPlayedAt = 0;

  constructor(options: LocalSirenOptions) {
    this.file = path.join(options.dir, 'vigile-siren.wav');
    this.enabled = options.enabled;
    this.cooldownMs = options.cooldownMs ?? 8000;
    this.spawnImpl = options.spawnImpl ?? spawn;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  /** Writes the WAV if missing and returns its path. */
  ensureFile(): string {
    if (!fs.existsSync(this.file)) {
      fs.mkdirSync(path.dirname(this.file), { recursive: true });
      fs.writeFileSync(this.file, buildSirenWav());
    }
    return this.file;
  }

  /** Plays the siren on this machine's speakers. Returns false when skipped. */
  play(options: { force?: boolean } = {}): boolean {
    if (!this.enabled && !options.force) return false;
    const now = Date.now();
    if (!options.force && now - this.lastPlayedAt < this.cooldownMs) return false;
    this.lastPlayedAt = now;

    let file: string;
    try {
      file = this.ensureFile();
    } catch {
      return false;
    }

    const command = sirenCommand(file);
    if (!command) return false;
    try {
      const child = this.spawnImpl(command.cmd, command.args, {
        stdio: 'ignore',
        windowsHide: true,
        detached: false,
      });
      child.on('error', () => {
        // No audio player on this machine; the dashboard alarm still runs.
      });
      child.unref?.();
      return true;
    } catch {
      return false;
    }
  }
}

function sirenCommand(file: string): { cmd: string; args: string[] } | null {
  if (process.platform === 'win32') {
    const escaped = file.replace(/'/g, "''");
    return {
      cmd: 'powershell.exe',
      args: [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        `(New-Object System.Media.SoundPlayer '${escaped}').PlaySync()`,
      ],
    };
  }
  if (process.platform === 'darwin') return { cmd: 'afplay', args: [file] };
  if (process.platform === 'linux') return { cmd: 'aplay', args: ['-q', file] };
  return null;
}
