/**
 * Voice Alert & Local Critical Alarm Audio Service
 * - Fixed lines (patient prompts, nurse alerts) play from recorded ElevenLabs clips
 *   (public/voice, see voiceBank.ts): human voice, instant, offline.
 * - Free text (Gemini's alert sentence) goes to /api/voice/speak (live ElevenLabs);
 *   if that is unavailable the matching recorded line plays, and only then the
 *   browser's most natural installed voice.
 * - Tier 4 (CRITICAL): Triggers an immediate zero-latency local Web Audio API clinical
 *   alarm tone without waiting on any network round-trip.
 */

import { apiFetch } from './remoteClient';

let activeAudioElement: HTMLAudioElement | null = null;
let activeAudioUrl: string | null = null;
/** Bumped by every new message / stop, so a queued clip sequence knows to give up. */
let clipToken = 0;

export interface VoicePlaybackResult {
  played: boolean;
  provider: 'elevenlabs' | 'web-speech' | 'muted' | 'none';
  detail?: string;
}

export function stopVoiceAlert(): void {
  clipToken++;
  if (activeAudioElement) {
    try {
      activeAudioElement.pause();
      activeAudioElement.currentTime = 0;
    } catch {
      // Ignore cleanup errors
    }
    activeAudioElement = null;
  }
  if (activeAudioUrl) {
    URL.revokeObjectURL(activeAudioUrl);
    activeAudioUrl = null;
  }
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore speechSynthesis cancel errors in restricted environments
    }
  }
}

let cachedVoices: SpeechSynthesisVoice[] = [];
if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
  const load = () => {
    try {
      cachedVoices = window.speechSynthesis.getVoices();
    } catch {
      cachedVoices = [];
    }
  };
  load();
  try {
    window.speechSynthesis.addEventListener?.('voiceschanged', load);
  } catch {
    // older browsers
  }
}

/**
 * Most human-sounding installed voice for a language. Edge/Windows "Natural" and
 * "Online" voices and Google's voices are neural; the old SAPI voices sound robotic.
 */
export function pickNaturalVoice(voices: SpeechSynthesisVoice[], lang = 'en-IN'): SpeechSynthesisVoice | null {
  const want = lang.toLowerCase();
  const family = want.split('-')[0];
  const score = (v: SpeechSynthesisVoice) => {
    const name = v.name.toLowerCase();
    const vl = v.lang.toLowerCase().replace('_', '-');
    let s = 0;
    if (vl === want) s += 40;
    else if (vl.startsWith(family)) s += 20;
    else return -1;
    if (/natural|neural/.test(name)) s += 30;
    if (/online/.test(name)) s += 15;
    if (/google/.test(name)) s += 12;
    if (/female|neerja|swara|pallavi|aria|jenny|sonia|libby|heera/.test(name)) s += 3;
    if (/desktop|espeak|robot/.test(name)) s -= 20;
    return s;
  };
  let best: SpeechSynthesisVoice | null = null;
  let bestScore = -1;
  for (const v of voices) {
    const sc = score(v);
    if (sc > bestScore) {
      bestScore = sc;
      best = v;
    }
  }
  return bestScore >= 0 ? best : null;
}

function speakWithWebSpeech(text: string, lang?: string): VoicePlaybackResult {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    return { played: false, provider: 'none', detail: 'Speech synthesis unavailable' };
  }
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text.replace(/…/g, ', '));
    const target = lang ?? 'en-IN';
    utterance.lang = target; // so Tamil/Hindi prompts get a matching voice
    const voice = pickNaturalVoice(cachedVoices.length ? cachedVoices : window.speechSynthesis.getVoices(), target);
    if (voice) utterance.voice = voice;
    utterance.rate = 0.96; // a touch slower than default sounds calmer and less synthetic
    utterance.pitch = 1.0;
    utterance.volume = 1.0;
    window.speechSynthesis.speak(utterance);
    return { played: true, provider: 'web-speech', detail: voice?.name };
  } catch {
    return { played: false, provider: 'none', detail: 'Web Speech playback blocked' };
  }
}

/** Plays recorded clips one after another (e.g. "Bed 4." then the alert line). */
export async function playClips(urls: string[], voiceEnabled: boolean): Promise<VoicePlaybackResult> {
  if (!voiceEnabled) return { played: false, provider: 'muted' };
  if (typeof Audio === 'undefined' || urls.length === 0) return { played: false, provider: 'none' };
  stopVoiceAlert();
  const token = ++clipToken;
  try {
    for (let i = 0; i < urls.length; i++) {
      if (token !== clipToken) break; // a newer message took over
      const audio = new Audio(urls[i]);
      activeAudioElement = audio;
      await new Promise<void>((resolve, reject) => {
        audio.onended = () => resolve();
        audio.onerror = () => reject(new Error(`clip failed: ${urls[i]}`));
        audio.play().catch(reject);
      });
      if (i < urls.length - 1) await new Promise((r) => setTimeout(r, 120));
    }
    return { played: true, provider: 'elevenlabs', detail: 'recorded' };
  } catch (err) {
    return { played: false, provider: 'none', detail: err instanceof Error ? err.message : 'clip failed' };
  }
}

/**
 * Speak a message, most human option first:
 *   1. recorded ElevenLabs clips (`options.clips`), when given: instant, offline
 *   2. live ElevenLabs via the server (/api/voice/speak; also serves recorded lines)
 *   3. recorded clips given as `options.fallbackClips`
 *   4. the browser's most natural installed voice
 */
export async function playVoiceAlert(
  text: string,
  voiceEnabled: boolean,
  options: { lang?: string; clips?: string[]; fallbackClips?: string[] } = {}
): Promise<VoicePlaybackResult> {
  if (!voiceEnabled) {
    return { played: false, provider: 'muted' };
  }
  const cleanText = text.trim();
  if (!cleanText && !options.clips?.length) {
    return { played: false, provider: 'none' };
  }

  if (options.clips?.length) {
    const recorded = await playClips(options.clips, true);
    if (recorded.played) return recorded;
  }

  stopVoiceAlert();
  const token = ++clipToken;

  try {
    const response = await apiFetch('/api/voice/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: cleanText }),
      timeoutMs: 6000,
    });

    const contentType = response.headers.get('content-type') || '';
    if (response.ok && contentType.includes('audio/') && token === clipToken) {
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      activeAudioUrl = url;
      const audio = new Audio(url);
      activeAudioElement = audio;
      audio.onended = () => {
        if (activeAudioUrl === url) {
          URL.revokeObjectURL(url);
          activeAudioUrl = null;
          activeAudioElement = null;
        }
      };
      await audio.play();
      return { played: true, provider: 'elevenlabs' };
    }
  } catch {
    // server unreachable: fall through
  }
  if (token !== clipToken) return { played: false, provider: 'none', detail: 'superseded' };
  if (options.fallbackClips?.length) {
    const recorded = await playClips(options.fallbackClips, true);
    if (recorded.played) return recorded;
  }
  return speakWithWebSpeech(cleanText, options.lang);
}

/**
 * Local zero-latency ICU clinical emergency alarm using Web Audio API.
 * Emits a standardized two-tone medical urgent pulse until silenced.
 */
class CriticalAlarmSynthesizer {
  private audioCtx: AudioContext | null = null;
  private intervalId: number | null = null;
  private active = false;

  start(): void {
    if (typeof window === 'undefined' || this.active) return;
    const AudioContextClass =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioContextClass) return;

    try {
      if (!this.audioCtx) {
        this.audioCtx = new AudioContextClass();
      }
      if (this.audioCtx.state === 'suspended') {
        void this.audioCtx.resume();
      }
      this.active = true;
      this.playPulse();
      this.intervalId = window.setInterval(() => {
        if (this.active) {
          this.playPulse();
        }
      }, 1400);
    } catch {
      // Autoplay policies may restrict sound prior to user gesture; ignore gracefully
    }
  }

  private playPulse(): void {
    if (!this.audioCtx) return;
    const now = this.audioCtx.currentTime;
    const tones = [880, 1046.5, 880]; // Crisp medical high-priority cadence

    tones.forEach((freq, idx) => {
      if (!this.audioCtx) return;
      const osc = this.audioCtx.createOscillator();
      const gain = this.audioCtx.createGain();
      const startTime = now + idx * 0.16;

      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, startTime);

      gain.gain.setValueAtTime(0.0001, startTime);
      gain.gain.exponentialRampToValueAtTime(0.14, startTime + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, startTime + 0.12);

      osc.connect(gain);
      gain.connect(this.audioCtx.destination);
      osc.start(startTime);
      osc.stop(startTime + 0.13);
    });
  }

  stop(): void {
    this.active = false;
    if (this.intervalId !== null) {
      window.clearInterval(this.intervalId);
      this.intervalId = null;
    }
  }

  isRunning(): boolean {
    return this.active;
  }
}

export const criticalAlarm = new CriticalAlarmSynthesizer();
