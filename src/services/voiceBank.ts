/**
 * Pre-recorded ElevenLabs voice lines (public/voice/*.mp3), so every fixed thing Vigile
 * says sounds like a person, plays instantly and works with no network or API key.
 *
 * Recorded with ElevenLabs eleven_v4, voice "Jyothi - Warm, Clear Indian English"
 * (QCzL5yD6UcwZgNMhRj6G), delivery tags such as [warmly] / [urgent] in the prompt.
 * The text here is exactly what each clip says (without the tags): the server's voice
 * cache matches on it, and the browser speaks the same words if a clip is missing.
 * Tamil and Hindi lines should be checked by a native speaker.
 */

import type { AnomalyType, TriageTier } from '../types/telemetry';

export type PromptLanguage = 'en' | 'ta' | 'hi';
export type PatientPhrase = 'calibrate' | 'pain' | 'stimulus' | 'responded';
export type NurseAlert =
  | 'unresponsive-critical'
  | 'fall-critical'
  | 'agitation-critical'
  | 'generic-critical'
  | 'agitation-high'
  | 'exit-high'
  | 'pain-high'
  | 'generic-high';

export const PATIENT_PHRASES: Record<PatientPhrase, Record<PromptLanguage, string>> = {
  calibrate: {
    en: "Hi there. I'm just going to get to know your face for a moment… please look towards the camera and relax.",
    ta: 'வணக்கம். தயவுசெய்து கேமராவைப் பார்த்து, சிறிது நேரம் உங்கள் முகத்தைத் தளர்வாக வைத்திருங்கள்.',
    hi: 'नमस्ते। कृपया कैमरे की ओर देखिए और एक पल के लिए अपना चेहरा ढीला छोड़ दीजिए।',
  },
  pain: {
    en: "It looks like you might be in some pain. You're not alone… I've already let your nurse know, and help is on the way.",
    ta: 'உங்களுக்கு வலி இருப்பது போல் தெரிகிறது. கவலைப்படாதீர்கள், செவிலியரிடம் சொல்லிவிட்டேன், உதவி வருகிறது.',
    hi: 'लगता है आपको दर्द हो रहा है। घबराइए मत, मैंने नर्स को बता दिया है, मदद आ रही है।',
  },
  stimulus: {
    en: 'Hello? Can you hear me? If you can, please move your hand… or open your eyes.',
    ta: 'வணக்கம். நான் சொல்வது உங்களுக்குக் கேட்கிறதா? கேட்டால், உங்கள் கையை அசையுங்கள், அல்லது கண்களைத் திறங்கள்.',
    hi: 'नमस्ते, क्या आप मुझे सुन सकते हैं? अगर सुन पा रहे हैं, तो अपना हाथ हिलाइए, या आँखें खोलिए।',
  },
  responded: {
    en: 'Thank you, I can see you. Just rest now… your nurse will check on you soon.',
    ta: 'நன்றி, உங்களைப் பார்க்க முடிகிறது. ஓய்வெடுங்கள், செவிலியர் விரைவில் வருவார்.',
    hi: 'धन्यवाद, मैं आपको देख पा रही हूँ। आराम कीजिए, नर्स जल्दी ही आपके पास आएँगी।',
  },
};

export const NURSE_ALERTS: Record<NurseAlert, string> = {
  'unresponsive-critical': "Urgent… the patient isn't responding. Please go to the bedside right now.",
  'fall-critical': 'Urgent… it looks like the patient has fallen. Please go to them right now.',
  'agitation-critical': 'Urgent… the patient is in severe distress. Please go to the bedside right now.',
  'generic-critical': 'Urgent… the patient needs help right now. Please go to the bedside.',
  'agitation-high': 'The patient has been very restless for a while. Could you please check on them?',
  'exit-high': 'The patient seems to be getting out of bed. Please go over before they stand up.',
  'pain-high': "The patient looks like they're in a lot of pain. Please check on them soon.",
  'generic-high': 'The patient is showing signs of distress. Please check on them soon.',
};

/** Bed numbers with a recorded "Bed N." clip. */
export const RECORDED_BEDS = [1, 2, 3, 4, 5, 6];

export const SPEECH_LANG: Record<PromptLanguage, string> = { en: 'en-IN', ta: 'ta-IN', hi: 'hi-IN' };

function base(): string {
  const b = typeof import.meta !== 'undefined' ? (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL : undefined;
  return (b ?? '/').replace(/\/$/, '');
}

export function patientClipUrl(phrase: PatientPhrase, lang: PromptLanguage): string {
  return `${base()}/voice/${phrase}-${lang}.mp3`;
}

export function nurseAlertClipUrl(alert: NurseAlert): string {
  return `${base()}/voice/alert-${alert}.mp3`;
}

/** "BED-04" / "Bed 4 · Non-verbal" -> 4, or null. */
export function bedNumber(bedId: string | undefined | null): number | null {
  const m = String(bedId ?? '').match(/(\d+)/);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) && n > 0 ? n : null;
}

export function bedClipUrl(bedId: string | undefined | null): string | null {
  const n = bedNumber(bedId);
  return n !== null && RECORDED_BEDS.includes(n) ? `${base()}/voice/bed-${n}.mp3` : null;
}

/** Which nurse line fits an alert. */
export function nurseAlertFor(
  tier: TriageTier,
  anomaly: AnomalyType | null | undefined,
  evidence: string[] = []
): NurseAlert | null {
  if (tier === 'CRITICAL') {
    if (anomaly === 'BED_FALL') return 'fall-critical';
    if (anomaly === 'UNRESPONSIVE') return 'unresponsive-critical';
    if (anomaly === 'AGITATION' || evidence.some((e) => /agitation/i.test(e))) return 'agitation-critical';
    return 'generic-critical';
  }
  if (tier === 'HIGH') {
    if (anomaly === 'BED_EXIT_ATTEMPT') return 'exit-high';
    if (anomaly === 'AGITATION') return 'agitation-high';
    if (evidence.some((e) => /face|grimace|pain|vision/i.test(e))) return 'pain-high';
    if (evidence.some((e) => /restless|agitation|movement/i.test(e))) return 'agitation-high';
    return 'generic-high';
  }
  return null;
}

/** Spoken text of a nurse alert ("Bed 4. Urgent… the patient isn't responding. …"). */
export function nurseAlertText(bedId: string | null | undefined, alert: NurseAlert): string {
  const n = bedNumber(bedId);
  return n !== null ? `Bed ${n}. ${NURSE_ALERTS[alert]}` : NURSE_ALERTS[alert];
}

/** Clip sequence for a nurse alert: the bed number (when recorded), then the line. */
export function nurseAlertClips(bedId: string | null | undefined, alert: NurseAlert): string[] {
  const bed = bedClipUrl(bedId);
  return bed ? [bed, nurseAlertClipUrl(alert)] : [nurseAlertClipUrl(alert)];
}
