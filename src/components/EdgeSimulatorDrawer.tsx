import { useState } from 'react';
import { ChevronDown, ChevronUp, Code2, Copy, Check, Send } from 'lucide-react';
import { apiUrl } from '../services/remoteClient';
import { DEMO_SCENARIOS, validateEdgePayload } from '../services/triageService';
import type { EdgeSignalPayload, TriageTier } from '../types/telemetry';

interface EdgeSimulatorDrawerProps {
  onInjectSignal: (payload: EdgeSignalPayload, source: 'simulator' | 'custom-json') => void;
}

const SCENARIO_BUTTON_STYLE: Record<TriageTier, string> = {
  LOW: 'border-emerald-200 bg-emerald-50/45 hover:bg-emerald-50 text-slate-900',
  MEDIUM: 'border-amber-200 bg-amber-50/45 hover:bg-amber-50 text-slate-900',
  HIGH: 'border-orange-200 bg-orange-50/50 hover:bg-orange-50 text-slate-900',
  CRITICAL: 'border-red-200 bg-red-50/55 hover:bg-red-50 text-slate-900',
};

const SCENARIO_TAG_STYLE: Record<TriageTier, string> = {
  LOW: 'text-emerald-700',
  MEDIUM: 'text-amber-700',
  HIGH: 'text-orange-700',
  CRITICAL: 'text-red-700',
};

const DEFAULT_JSON = JSON.stringify(
  {
    grimace_score: 0.84,
    movement_velocity: 0.62,
    audio_pitch_hz: 360,
    duration_sec: 12,
  },
  null,
  2
);

export function EdgeSimulatorDrawer({ onInjectSignal }: EdgeSimulatorDrawerProps) {
  const [expanded, setExpanded] = useState(true);
  const [rawJson, setRawJson] = useState(DEFAULT_JSON);
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [lastSentLabel, setLastSentLabel] = useState<string | null>(null);
  const [copiedEndpoint, setCopiedEndpoint] = useState(false);

  const handleScenarioClick = (payload: EdgeSignalPayload, label: string) => {
    setRawJson(JSON.stringify(payload, null, 2));
    setJsonError(null);
    setLastSentLabel(`Injected: ${label}`);
    onInjectSignal(payload, 'simulator');
  };

  const handleSendCustomJson = () => {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawJson);
    } catch {
      setJsonError('Invalid JSON syntax. Please check braces, quotes, and commas.');
      return;
    }

    const validation = validateEdgePayload(parsed);
    if (!validation.valid || !validation.payload) {
      setJsonError(validation.error || 'Payload does not match the locked edge JSON contract.');
      return;
    }

    setJsonError(null);
    setLastSentLabel('Injected: Custom JSON Payload');
    onInjectSignal(validation.payload, 'custom-json');
  };

  const handleCopyEndpoint = async () => {
    const resolved = apiUrl('/api/edge/signal');
    const endpoint = resolved.startsWith('http')
      ? resolved
      : `${window.location.origin}${resolved}`;
    try {
      await navigator.clipboard.writeText(endpoint);
      setCopiedEndpoint(true);
      window.setTimeout(() => setCopiedEndpoint(false), 1800);
    } catch {
      // Clipboard may be restricted in headless contexts
    }
  };

  return (
    <section
      aria-labelledby="simulator-heading"
      className="overflow-hidden rounded-2xl border border-[#E5E8EF] bg-white"
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        aria-controls="edge-simulator-content"
        className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition-colors hover:bg-[#FAFBFD] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-indigo-500"
      >
        <div className="flex flex-wrap items-center gap-2.5">
          <Code2 className="h-4 w-4 text-indigo-600" aria-hidden="true" />
          <h2 id="simulator-heading" className="text-sm font-semibold text-slate-900">
            Simulate Edge Input
          </h2>
          <span aria-hidden="true" className="text-slate-300">
            ·
          </span>
          <span className="text-xs text-slate-500">
            4-tier pitch scenarios &amp; locked Python MediaPipe JSON contract
          </span>
          {lastSentLabel && (
            <>
              <span aria-hidden="true" className="hidden text-slate-300 sm:inline">
                ·
              </span>
              <span className="hidden font-mono text-xs font-medium text-indigo-600 sm:inline">
                {lastSentLabel}
              </span>
            </>
          )}
        </div>

        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 whitespace-nowrap shrink-0">
          <span>{expanded ? 'Collapse' : 'Expand'}</span>
          {expanded ? (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronUp className="h-4 w-4" aria-hidden="true" />
          )}
        </span>
      </button>

      {expanded && (
        <div id="edge-simulator-content" className="border-t border-[#EEF0F5] p-5">
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            {/* Left: 4 One-Click Scenario Buttons */}
            <div className="lg:col-span-7">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-xs font-semibold tracking-wide text-slate-700">
                  ONE-CLICK CLINICAL SCENARIOS
                </h3>
                <span className="font-mono text-[11px] text-slate-400">
                  Injects locked JSON directly into triageService
                </span>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {DEMO_SCENARIOS.map((scenario) => (
                  <button
                    key={scenario.id}
                    type="button"
                    onClick={() => handleScenarioClick(scenario.payload, scenario.buttonLabel)}
                    className={`flex min-h-[68px] flex-col items-start justify-between rounded-xl border px-3.5 py-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500 ${SCENARIO_BUTTON_STYLE[scenario.tier]}`}
                  >
                    <div className="flex w-full items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-900">
                        {scenario.buttonLabel}
                      </span>
                      <span
                        className={`font-mono text-[10px] font-bold tracking-wider ${SCENARIO_TAG_STYLE[scenario.tier]}`}
                      >
                        {scenario.tier}
                      </span>
                    </div>
                    <span className="mt-1 text-[11px] text-slate-600">{scenario.shortDesc}</span>
                    <span className="mt-1 font-mono text-[10px] text-slate-500 tabular-nums">
                      F:{scenario.payload.grimace_score} · M:{scenario.payload.movement_velocity} ·
                      S:{scenario.payload.audio_pitch_hz}Hz · {scenario.payload.duration_sec}s
                    </span>
                  </button>
                ))}
              </div>

              {/* Python Edge Script Live Ingestion Info */}
              <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAEDF3] bg-[#FAFBFD] px-3.5 py-2.5 text-xs text-slate-600">
                <div className="min-w-0">
                  <span className="font-medium text-slate-800">Local Edge Webhook: </span>
                  <code className="font-mono text-[11px] font-medium text-indigo-700">
                    POST /api/edge/signal
                  </code>
                </div>
                <button
                  type="button"
                  onClick={handleCopyEndpoint}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 transition-colors hover:border-indigo-300 hover:text-indigo-700 whitespace-nowrap"
                >
                  {copiedEndpoint ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                      <span>Copied URL</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Copy Endpoint</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Right: Raw JSON Custom Payload Editor */}
            <div className="flex flex-col lg:col-span-5">
              <div className="flex items-baseline justify-between gap-2">
                <label
                  htmlFor="raw-edge-json"
                  className="text-xs font-semibold tracking-wide text-slate-700"
                >
                  RAW JSON PAYLOAD (LOCKED SCHEMA)
                </label>
                <span className="font-mono text-[11px] text-slate-400">application/json</span>
              </div>

              <textarea
                id="raw-edge-json"
                value={rawJson}
                onChange={(e) => {
                  setRawJson(e.target.value);
                  if (jsonError) setJsonError(null);
                }}
                rows={6}
                spellCheck={false}
                className="mt-2.5 w-full flex-1 rounded-xl border border-[#DCE1EC] bg-[#FAFBFD] p-3 font-mono text-xs leading-relaxed text-slate-800 placeholder:text-slate-400 focus:border-indigo-400 focus:bg-white focus:outline-none"
                placeholder='{"grimace_score": 0.55, "movement_velocity": 0.35, "audio_pitch_hz": 240, "duration_sec": 6}'
              />

              {jsonError && (
                <p
                  role="alert"
                  data-testid="raw-json-error"
                  className="mt-2 text-xs font-medium text-red-600"
                >
                  {jsonError}
                </p>
              )}

              <div className="mt-3 flex items-center justify-end gap-2">
                <button
                  type="button"
                  onClick={handleSendCustomJson}
                  className="inline-flex min-h-[40px] items-center gap-2 rounded-xl border border-slate-900 bg-slate-900 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-slate-800 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500"
                >
                  <Send className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Send JSON Payload</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
