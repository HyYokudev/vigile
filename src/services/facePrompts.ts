/**
 * Patient-facing spoken prompts for the face monitor (ElevenLabs via /api/voice/speak,
 * cached on disk for offline use; browser speech as fallback). Shared by the dashboard
 * and the server's voice prewarm list. A native speaker should check the Tamil/Hindi.
 */

export type PromptLanguage = 'en' | 'ta' | 'hi';

export const FACE_PROMPTS: Record<'calibrate' | 'painCheck', Record<PromptLanguage, string>> = {
  // Spoken when the camera starts learning the patient's relaxed face (3 s).
  calibrate: {
    en: 'Hello. Please look towards the camera and relax your face for a moment.',
    ta: 'வணக்கம். தயவுசெய்து கேமராவைப் பார்த்து, சிறிது நேரம் உங்கள் முகத்தைத் தளர்வாக வைத்திருங்கள்.',
    hi: 'नमस्ते। कृपया कैमरे की ओर देखिए और एक पल के लिए अपना चेहरा ढीला छोड़ दीजिए।',
  },
  // Spoken to the patient when a pain expression has lasted 5 s (at most once a minute).
  painCheck: {
    en: 'I can see you may be in pain. A nurse is on the way.',
    ta: 'உங்களுக்கு வலி இருப்பது போல் தெரிகிறது. செவிலியர் வந்துகொண்டிருக்கிறார்.',
    hi: 'लगता है आपको दर्द हो रहा है। नर्स आ रही हैं।',
  },
};

export const SPEECH_LANG: Record<PromptLanguage, string> = { en: 'en-IN', ta: 'ta-IN', hi: 'hi-IN' };
