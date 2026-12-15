/**
 * Voice Alert & Local Critical Alarm Audio Service
 * - Tier 3 (HIGH): Calls server-side /api/voice/speak (ElevenLabs) and falls back
 *   seamlessly to the browser Web Speech API when ELEVENLABS_API_KEY is not configured.
 * - Tier 4 (CRITICAL): Triggers an immediate zero-latency local Web Audio API clinical
 *   alarm tone without waiting on any network round-trip.
 */

import { apiFetch } from './remoteClient';

let activeAudioElement: HTMLAudioElement | null = null;
let activeAudioUrl: string | null = null;

export interface VoicePlaybackResult {
  played: boolean;
  provider: 'elevenlabs' | 'web-speech' | 'muted' | 'none';
  detail?: string;
}

export function stopVoiceAlert(): void {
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

function speakWithWebSpeech(text: string, lang?: string): VoicePlaybackResult {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    return { played: false, provider: 'none', detail: 'Speech synthesis unavailable' };
  }
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    if (lang) utterance.lang = lang; // so Tamil/Hindi prompts get a matching voice
    utterance.rate = 1.02;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;
    window.speechSynthesis.speak(utterance);
    return { played: true, provider: 'web-speech' };
  } catch {
    return { played: false, provider: 'none', detail: 'Web Speech playback blocked' };
  }
}

export async function playVoiceAlert(
  text: string,
  voiceEnabled: boolean,
  options: { lang?: string } = {}
): Promise<VoicePlaybackResult> {
  if (!voiceEnabled) {
    return { played: false, provider: 'muted' };
  }
  const cleanText = text.trim();
  if (!cleanText) {
    return { played: false, provider: 'none' };
  }

  stopVoiceAlert();

  try {
    const response = await apiFetch('/api/voice/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: cleanText }),
    });

    const contentType = response.headers.get('content-type') || '';
    if (response.ok && contentType.includes('audio/')) {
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

    // ElevenLabs not configured or unavailable -> fallback to Web Speech API
    return speakWithWebSpeech(cleanText, options.lang);
  } catch {
    return speakWithWebSpeech(cleanText, options.lang);
  }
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
