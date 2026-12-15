/**
 * Offline-first ElevenLabs voice cache.
 *
 * Every clip ElevenLabs returns is saved to disk under a hash of (model, voice, text).
 * After one successful call (or a /api/voice/prewarm while online), the same phrase
 * plays with no network at all. Stimulus-check prompts and nurse alert lines are fixed
 * phrases, so prewarming them makes the demo independent of venue Wi-Fi.
 */

import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

import { NURSE_ALERTS, PATIENT_PHRASES, RECORDED_BEDS, type NurseAlert } from '../src/services/voiceBank';

/**
 * Live (free-text) speech: eleven_multilingual_v2 is ElevenLabs' most natural,
 * human-sounding stable model (flash/turbo trade naturalness for speed); the voice
 * settings below keep some expressiveness instead of a flat read-out.
 */
export const ELEVENLABS_MODEL_ID = 'eleven_multilingual_v2';
/** Same warm Indian-English voice as the recorded clips ("Jyothi"). */
const DEFAULT_VOICE_ID = 'QCzL5yD6UcwZgNMhRj6G';
const VOICE_SETTINGS = { stability: 0.42, similarity_boost: 0.8, style: 0.3, use_speaker_boost: true };
const CLIP_NAME = /^[a-f0-9]{40}\.mp3$/;

export type VoiceFetchResult =
  | { ok: true; file: string; fileName: string; cached: boolean }
  | { ok: false; reason: string };

export interface VoiceCacheOptions {
  dir: string;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  /** Folder of recorded clips (public/voice). Their lines play with no API key at all. */
  bankDir?: string | null;
}

/** Folder with the recorded ElevenLabs clips, in dev (public/) or a build (dist/). */
export function findVoiceBankDir(roots: string[] = [process.cwd()]): string | null {
  for (const root of roots) {
    for (const rel of ['public/voice', 'dist/voice', 'voice']) {
      const dir = path.join(root, rel);
      if (fs.existsSync(path.join(dir, 'stimulus-en.mp3'))) return dir;
    }
  }
  return null;
}

function normalizeText(text: string): string {
  return text.trim().replace(/\s+/g, ' ');
}

/** Drops a leading ID3v2 tag so two MP3 clips can be joined into one playable file. */
function stripId3(buf: Buffer): Buffer {
  if (buf.length > 10 && buf.toString('latin1', 0, 3) === 'ID3') {
    const size = ((buf[6] & 0x7f) << 21) | ((buf[7] & 0x7f) << 14) | ((buf[8] & 0x7f) << 7) | (buf[9] & 0x7f);
    return buf.subarray(Math.min(buf.length, 10 + size));
  }
  return buf;
}

/** text -> list of clip files that say it (joined when more than one). */
export function buildVoiceBank(bankDir: string | null | undefined): Map<string, string[]> {
  const bank = new Map<string, string[]>();
  if (!bankDir) return bank;
  const add = (text: string, files: string[]) => {
    const full = files.map((f) => path.join(bankDir, f));
    if (full.every((f) => fs.existsSync(f))) bank.set(normalizeText(text), full);
  };
  for (const [phrase, langs] of Object.entries(PATIENT_PHRASES)) {
    for (const [lang, text] of Object.entries(langs)) add(text, [`${phrase}-${lang}.mp3`]);
  }
  for (const [alert, text] of Object.entries(NURSE_ALERTS) as [NurseAlert, string][]) {
    add(text, [`alert-${alert}.mp3`]);
    for (const n of RECORDED_BEDS) add(`Bed ${n}. ${text}`, [`bed-${n}.mp3`, `alert-${alert}.mp3`]);
  }
  return bank;
}

export class VoiceCache {
  readonly dir: string;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;
  private readonly inFlight = new Map<string, Promise<VoiceFetchResult>>();
  private readonly bank: Map<string, string[]>;

  constructor(options: VoiceCacheOptions) {
    this.dir = options.dir;
    this.fetchImpl = options.fetchImpl ?? fetch;
    this.timeoutMs = options.timeoutMs ?? 8000;
    this.bank = buildVoiceBank(options.bankDir);
  }

  /** Number of lines available from recorded clips. */
  bankSize(): number {
    return this.bank.size;
  }

  /** Copies a recorded line into the cache under its normal name. Returns it, or null. */
  private fromBank(text: string): string | null {
    const files = this.bank.get(normalizeText(text));
    if (!files) return null;
    const name = this.fileNameFor(text);
    const target = path.join(this.dir, name);
    if (fs.existsSync(target)) return name;
    try {
      const parts = files.map((f, i) => (i === 0 ? fs.readFileSync(f) : stripId3(fs.readFileSync(f))));
      fs.mkdirSync(this.dir, { recursive: true });
      const tmp = `${target}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, Buffer.concat(parts));
      fs.renameSync(tmp, target);
      return name;
    } catch {
      return null;
    }
  }

  voiceId(): string {
    const configured = process.env.ELEVENLABS_VOICE_ID?.trim() || DEFAULT_VOICE_ID;
    return /^[A-Za-z0-9_-]{8,40}$/.test(configured) ? configured : DEFAULT_VOICE_ID;
  }

  fileNameFor(text: string): string {
    const hash = createHash('sha1')
      .update(`${ELEVENLABS_MODEL_ID}|${this.voiceId()}|${text.trim()}`)
      .digest('hex');
    return `${hash}.mp3`;
  }

  /** Returns the cached file name if this exact phrase is on disk, else null. */
  cachedFileName(text: string): string | null {
    const name = this.fileNameFor(text);
    if (fs.existsSync(path.join(this.dir, name))) return name;
    return this.fromBank(text);
  }

  /** Resolves a clip name from /api/voice/clip/:name to a safe absolute path, or null. */
  resolveClip(name: string): string | null {
    if (!CLIP_NAME.test(name)) return null;
    const full = path.join(this.dir, name);
    return fs.existsSync(full) ? full : null;
  }

  /** Cached clip if present; otherwise ElevenLabs (when a key is set), saved for next time. */
  async getOrFetch(text: string): Promise<VoiceFetchResult> {
    const clean = text.trim();
    if (!clean) return { ok: false, reason: 'Empty text.' };
    const fileName = this.fileNameFor(clean);
    const file = path.join(this.dir, fileName);
    if (fs.existsSync(file)) return { ok: true, file, fileName, cached: true };
    if (this.fromBank(clean)) return { ok: true, file, fileName, cached: true };

    const running = this.inFlight.get(fileName);
    if (running) return running;
    const task = this.fetchAndSave(clean, file, fileName).finally(() => this.inFlight.delete(fileName));
    this.inFlight.set(fileName, task);
    return task;
  }

  private async fetchAndSave(text: string, file: string, fileName: string): Promise<VoiceFetchResult> {
    const apiKey = process.env.ELEVENLABS_API_KEY?.trim();
    if (!apiKey) return { ok: false, reason: 'ELEVENLABS_API_KEY not configured on server.' };
    const keyProblem = elevenLabsKeyProblem(apiKey);
    if (keyProblem) return { ok: false, reason: keyProblem };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const upstream = await this.fetchImpl(
        `https://api.elevenlabs.io/v1/text-to-speech/${encodeURIComponent(this.voiceId())}`,
        {
          method: 'POST',
          headers: {
            'xi-api-key': apiKey,
            'Content-Type': 'application/json',
            Accept: 'audio/mpeg',
          },
          body: JSON.stringify({
            text,
            model_id: ELEVENLABS_MODEL_ID,
            voice_settings: VOICE_SETTINGS,
          }),
          signal: controller.signal,
        }
      );
      if (!upstream.ok) {
        // Say WHY (e.g. "invalid_api_key: API key ID used as API key") instead of a bare code.
        let detail = '';
        try {
          const body = (await upstream.json()) as { detail?: { code?: string; message?: string } | string };
          if (typeof body.detail === 'string') detail = body.detail;
          else if (body.detail) detail = [body.detail.code, body.detail.message].filter(Boolean).join(': ');
        } catch {
          // not JSON
        }
        return { ok: false, reason: `ElevenLabs returned HTTP ${upstream.status}${detail ? ` (${detail.slice(0, 200)})` : ''}.` };
      }
      const audio = Buffer.from(await upstream.arrayBuffer());
      if (audio.length < 100) return { ok: false, reason: 'ElevenLabs returned an empty clip.' };
      fs.mkdirSync(this.dir, { recursive: true });
      const tmp = `${file}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, audio);
      fs.renameSync(tmp, file);
      return { ok: true, file, fileName, cached: false };
    } catch (err) {
      const aborted = (err as { name?: string })?.name === 'AbortError';
      return { ok: false, reason: aborted ? 'ElevenLabs timed out.' : 'ElevenLabs unreachable.' };
    } finally {
      clearTimeout(timer);
    }
  }
}

/**
 * Spots the most common setup mistake: pasting the key's ID instead of the secret key.
 * ElevenLabs secret keys start with "sk_" and are shown once, when created or rotated.
 */
export function elevenLabsKeyProblem(apiKey: string | undefined): string | null {
  const key = apiKey?.trim();
  if (!key) return null;
  if (!key.startsWith('sk_')) {
    return 'ELEVENLABS_API_KEY looks like a key ID, not the secret key. Secret keys start with "sk_": create or rotate a key in ElevenLabs and paste the sk_ value into .env.';
  }
  return null;
}
