/**
 * AI vision second opinion on ONE still frame (small JPEG) from the bedside camera.
 *
 * Why: the on-device rules read faces, motion and posture, but some emergencies are
 * only obvious from the whole scene - a patient slumped with tubes, someone holding
 * their head in their hands, a person on the floor. A still frame every few seconds
 * lets Gemini describe what a nurse would see. It never decides the alarm by itself:
 * the dashboard uses it to start the Active Stimulus Check sooner and to add evidence.
 *
 * Fallback chain (first that answers wins):
 *   Gemini  VISION_MODEL (default gemini-3.5-flash-lite, ~2 s) -> gemini-3.8-flash ->
 *           gemini-2.5-flash   (503 "high demand" moves to the next model; 429 pauses
 *           Gemini for 60 s)
 *   Gemma 4 via Adaption Labs with the same image
 * Frames are not stored anywhere.
 */

import { Type } from '@google/genai';
import { getGeminiClient } from './geminiTriage';
import { extractJsonObject, gemmaAvailable, gemmaModel, responsesOutputText } from './gemmaFallback';

export type DistressLevel = 'none' | 'mild' | 'moderate' | 'severe' | 'critical';
export type VisionPosture = 'upright' | 'reclined_in_bed' | 'lying_flat' | 'on_floor' | 'slumped' | 'not_visible';

export interface VisionAssessment {
  personVisible: boolean;
  distressLevel: DistressLevel;
  painExpression: boolean;
  eyes: 'open' | 'closed' | 'not_visible';
  posture: VisionPosture;
  appearsUnresponsive: boolean;
  signs: string[];
  summary: string;
}

export interface VisionResult {
  ok: boolean;
  provider?: 'gemini' | 'gemma';
  model?: string;
  latencyMs?: number;
  assessment?: VisionAssessment;
  reason?: string;
}

const LEVELS: DistressLevel[] = ['none', 'mild', 'moderate', 'severe', 'critical'];
const POSTURES: VisionPosture[] = ['upright', 'reclined_in_bed', 'lying_flat', 'on_floor', 'slumped', 'not_visible'];
const TIMEOUT_MS = 7000;
const RATE_LIMIT_COOLDOWN_MS = 60_000;
let geminiPausedUntil = 0;

export function visionModels(): string[] {
  const first = process.env.VISION_MODEL?.trim() || 'gemini-3.5-flash-lite';
  return [...new Set([first, 'gemini-3.8-flash', 'gemini-2.5-flash'])];
}

const SYSTEM = [
  'You are the patient-safety camera assistant on a hospital ward.',
  'You get ONE still frame from a bedside camera. It may also show a photo or screen held up to the camera: then assess the person shown in it as if they were the patient.',
  'Judge only what is visible. Never diagnose.',
  'distress_level: none = calm or normal activity (sitting, talking, speaking with an open mouth or animated expression, smiling, laughing, reading, using a phone, sleeping in a normal position);',
  'An open mouth, expressive brows, or blinking captured mid-sentence while talking/smiling is NOT pain (set distress_level: none, pain_expression: false, appears_unresponsive: false).',
  'mild = some discomfort; moderate = clear discomfort or pain behaviour (holding the head, grimacing, guarding a body part, crying);',
  'severe = strong pain or distress (intense grimace, clutching the chest, struggling, very distressed);',
  'critical = a possible emergency (collapsed, lying on the floor, slumped and limp, looks unconscious, seizure, choking, blood).',
  'appears_unresponsive is true only if the person looks collapsed or unconscious, not merely asleep in a normal sleeping position.',
  'signs: up to 4 short visible observations. summary: one plain sentence, max 18 words, the way a nurse would say it.',
].join(' ');

const PROMPT = 'Assess the patient in this bedside camera frame. Reply with JSON only.';

const GEMMA_SHAPE =
  '{"person_visible": true|false, "distress_level": "none|mild|moderate|severe|critical", "pain_expression": true|false, "eyes": "open|closed|not_visible", "posture": "upright|reclined_in_bed|lying_flat|on_floor|slumped|not_visible", "appears_unresponsive": true|false, "signs": ["..."], "summary": "..."}';

export function normalizeAssessment(raw: Record<string, unknown> | null): VisionAssessment | null {
  if (!raw) return null;
  const level = String(raw.distress_level ?? '').toLowerCase().trim() as DistressLevel;
  if (!LEVELS.includes(level)) return null;
  const postureRaw = String(raw.posture ?? '').toLowerCase().trim().replace(/[\s-]+/g, '_') as VisionPosture;
  const eyesRaw = String(raw.eyes ?? '').toLowerCase().trim();
  const summary = typeof raw.summary === 'string' ? raw.summary.trim().slice(0, 200) : '';
  return {
    personVisible: raw.person_visible !== false,
    distressLevel: level,
    painExpression: raw.pain_expression === true,
    eyes: eyesRaw === 'open' || eyesRaw === 'closed' ? eyesRaw : 'not_visible',
    posture: POSTURES.includes(postureRaw) ? postureRaw : 'not_visible',
    appearsUnresponsive: raw.appears_unresponsive === true,
    signs: Array.isArray(raw.signs)
      ? raw.signs.filter((s): s is string => typeof s === 'string').map((s) => s.slice(0, 80)).slice(0, 4)
      : [],
    summary: summary || 'No description.',
  };
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Object.assign(new Error('timed out'), { status: 504 })), ms);
    p.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

/** Accepts a data URL or bare base64 JPEG/PNG. */
export function parseImage(input: unknown): { mimeType: string; data: string } | null {
  if (typeof input !== 'string' || input.length < 100) return null;
  const m = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/.exec(input.trim());
  if (m) return { mimeType: m[1], data: m[2] };
  if (/^[A-Za-z0-9+/=]+$/.test(input.trim())) return { mimeType: 'image/jpeg', data: input.trim() };
  return null;
}

export async function assessFrame(image: { mimeType: string; data: string }): Promise<VisionResult> {
  const reasons: string[] = [];
  const ai = getGeminiClient();
  if (!ai) reasons.push('GEMINI_API_KEY not configured');
  else if (Date.now() < geminiPausedUntil) reasons.push('Gemini rate-limited recently');
  else {
    for (const model of visionModels()) {
      const t0 = Date.now();
      try {
        const r = await withTimeout(
          ai.models.generateContent({
            model,
            contents: [{ role: 'user', parts: [{ inlineData: image }, { text: PROMPT }] }],
            config: {
              systemInstruction: SYSTEM,
              responseMimeType: 'application/json',
              responseSchema: {
                type: Type.OBJECT,
                properties: {
                  person_visible: { type: Type.BOOLEAN },
                  distress_level: { type: Type.STRING, enum: LEVELS },
                  pain_expression: { type: Type.BOOLEAN },
                  eyes: { type: Type.STRING, enum: ['open', 'closed', 'not_visible'] },
                  posture: { type: Type.STRING, enum: POSTURES },
                  appears_unresponsive: { type: Type.BOOLEAN },
                  signs: { type: Type.ARRAY, items: { type: Type.STRING } },
                  summary: { type: Type.STRING },
                },
                required: ['person_visible', 'distress_level', 'appears_unresponsive', 'summary'],
              } as never,
            },
          }),
          TIMEOUT_MS
        );
        const assessment = normalizeAssessment(extractJsonObject(r.text ?? ''));
        if (assessment) return { ok: true, provider: 'gemini', model, latencyMs: Date.now() - t0, assessment };
        reasons.push(`${model}: unreadable reply`);
      } catch (err) {
        const status = (err as { status?: number })?.status;
        reasons.push(`${model}: ${status ?? ''} ${(err as Error)?.message?.slice(0, 80) ?? 'failed'}`.trim());
        if (status === 429) {
          geminiPausedUntil = Date.now() + RATE_LIMIT_COOLDOWN_MS;
          break;
        }
        if (status && status >= 400 && status < 500 && status !== 404) break; // bad key/request: don't hammer
      }
    }
  }

  if (gemmaAvailable()) {
    const t0 = Date.now();
    try {
      const url = process.env.ADAPTION_RESPONSES_URL?.trim() || 'https://api.prod.adaptionlabs.ai/api/v1/responses';
      const res = await fetch(url, {
        method: 'POST',
        headers: { Authorization: `Bearer ${process.env.ADAPTION_API_KEY?.trim()}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: gemmaModel(),
          instructions: `${SYSTEM} Reply with exactly this JSON shape: ${GEMMA_SHAPE}`,
          input: [
            {
              role: 'user',
              content: [
                { type: 'input_text', text: PROMPT },
                { type: 'input_image', image_url: `data:${image.mimeType};base64,${image.data}` },
              ],
            },
          ],
          max_output_tokens: 300,
          temperature: 0,
          store: false,
        }),
        signal: AbortSignal.timeout(TIMEOUT_MS + 2000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const assessment = normalizeAssessment(extractJsonObject(responsesOutputText(await res.json())));
      if (assessment) return { ok: true, provider: 'gemma', model: gemmaModel(), latencyMs: Date.now() - t0, assessment };
      reasons.push('Gemma: unreadable reply');
    } catch (err) {
      reasons.push(`Gemma: ${(err as Error)?.message ?? 'failed'}`);
    }
  }
  return { ok: false, reason: reasons.join('; ') || 'No vision model available.' };
}
