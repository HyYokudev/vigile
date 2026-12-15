/**
 * Gemma 4 fallback via Adaption Labs (OpenAI-style Responses API).
 *
 * Used when Gemini is rate-limited, overloaded, slow, unreachable or not configured.
 * Gemma has no structured-output schema here, so the prompt spells out the exact JSON
 * keys and the reply is parsed leniently (code fences / prose around the JSON are fine).
 *
 * Env:
 *   ADAPTION_API_KEY        required (same key as the Adaption classifier)
 *   GEMMA_MODEL             default gemma-4-26b-a4b-it (fast MoE); or gemma-4-31b-it
 *   GEMMA_FALLBACK=off      disable
 *   ADAPTION_RESPONSES_URL  default https://api.prod.adaptionlabs.ai/api/v1/responses
 */

export const DEFAULT_GEMMA_MODEL = 'gemma-4-26b-a4b-it';
const DEFAULT_RESPONSES_URL = 'https://api.prod.adaptionlabs.ai/api/v1/responses';

export class GemmaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GemmaError';
  }
}

export function gemmaModel(): string {
  return process.env.GEMMA_MODEL?.trim() || DEFAULT_GEMMA_MODEL;
}

export function gemmaAvailable(): boolean {
  if (process.env.GEMMA_FALLBACK?.trim().toLowerCase() === 'off') return false;
  return Boolean(process.env.ADAPTION_API_KEY?.trim());
}

/** Pulls the assistant text out of a Responses API reply. */
export function responsesOutputText(data: unknown): string {
  if (!data || typeof data !== 'object') return '';
  const record = data as Record<string, unknown>;
  if (typeof record.output_text === 'string' && record.output_text.trim()) return record.output_text.trim();
  const parts: string[] = [];
  if (Array.isArray(record.output)) {
    for (const item of record.output) {
      const content = (item as { content?: unknown })?.content;
      if (!Array.isArray(content)) continue;
      for (const c of content) {
        const text = (c as { text?: unknown })?.text;
        if (typeof text === 'string') parts.push(text);
      }
    }
  }
  return parts.join('\n').trim();
}

/** Finds the first complete JSON object in model text (handles ```json fences and prose). */
export function extractJsonObject(text: string): Record<string, unknown> | null {
  const unfenced = text.replace(/```(?:json)?/gi, '').trim();
  const start = unfenced.indexOf('{');
  if (start < 0) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < unfenced.length; i++) {
    const ch = unfenced[i];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === '\\') escaped = true;
      else if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') inString = true;
    else if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) {
        try {
          const parsed = JSON.parse(unfenced.slice(start, i + 1));
          return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
            ? (parsed as Record<string, unknown>)
            : null;
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

export interface GemmaCallOptions {
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  maxOutputTokens?: number;
}

/** Asks Gemma for a JSON object. Throws GemmaError on any failure. */
export async function callGemmaJson(
  systemInstruction: string,
  prompt: string,
  jsonShape: string,
  options: GemmaCallOptions = {}
): Promise<Record<string, unknown>> {
  const apiKey = process.env.ADAPTION_API_KEY?.trim();
  if (!apiKey) throw new GemmaError('ADAPTION_API_KEY not configured.');
  const fetchImpl = options.fetchImpl ?? fetch;
  const url = process.env.ADAPTION_RESPONSES_URL?.trim() || DEFAULT_RESPONSES_URL;

  let response: Response;
  try {
    response = await fetchImpl(url, {
      method: 'POST',
      headers: { Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: gemmaModel(),
        instructions: `${systemInstruction}\n\nReply with ONE JSON object only. No prose, no markdown, no code fences. Use exactly these keys:\n${jsonShape}`,
        input: prompt,
        temperature: 0.2,
        max_output_tokens: options.maxOutputTokens ?? 700,
        store: false,
      }),
      signal: AbortSignal.timeout(options.timeoutMs ?? 12_000),
    });
  } catch (err) {
    const aborted = (err as { name?: string })?.name === 'TimeoutError' || (err as { name?: string })?.name === 'AbortError';
    throw new GemmaError(aborted ? 'Gemma (Adaption) timed out.' : 'Gemma (Adaption) unreachable.');
  }
  if (!response.ok) throw new GemmaError(`Gemma (Adaption) returned HTTP ${response.status}.`);

  const data = (await response.json().catch(() => null)) as unknown;
  const text = responsesOutputText(data);
  const parsed = extractJsonObject(text);
  if (!parsed) throw new GemmaError('Gemma reply was not valid JSON.');
  return parsed;
}
