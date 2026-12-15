/**
 * Patient-facing spoken prompts for the face monitor. The words live in voiceBank.ts,
 * next to the recorded ElevenLabs clips that say them (public/voice).
 */

import { PATIENT_PHRASES } from './voiceBank';

export { SPEECH_LANG, type PromptLanguage } from './voiceBank';

export const FACE_PROMPTS = {
  // Spoken when the camera starts learning the patient's relaxed face.
  calibrate: PATIENT_PHRASES.calibrate,
  // Spoken to the patient when a pain expression has lasted 5 s (at most once a minute).
  painCheck: PATIENT_PHRASES.pain,
};
