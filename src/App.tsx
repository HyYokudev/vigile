import { useCallback, useEffect, useRef, useState } from 'react';
import { MonitorHeader } from './components/MonitorHeader';
import { CriticalEmergencyBanner } from './components/CriticalEmergencyBanner';
import { AdaptiveSensorGrid } from './components/AdaptiveSensorGrid';
import { DiscomfortTimelineChart } from './components/DiscomfortTimelineChart';
import { AlertTriageFeed } from './components/AlertTriageFeed';
import { EdgeSimulatorDrawer } from './components/EdgeSimulatorDrawer';
import { useLiveSensors } from './hooks/useLiveSensors';
import {
  computeDiscomfortIndex,
  requestGeminiTriage,
  runClassifier,
  validateEdgePayload,
} from './services/triageService';
import { criticalAlarm, playVoiceAlert, stopVoiceAlert } from './services/voiceService';
import type {
  EdgeSignalPayload,
  QuietLowLogEntry,
  TimelinePoint,
  TriageAlert,
  TriageTier,
} from './types/telemetry';

const BED_ID = 'BED 04 · NON-VERBAL PATIENT';
const VOICE_PREF_STORAGE_KEY = 'neuropulse_voice_alerts_enabled';
const LIVE_SENSOR_ESCALATION_COOLDOWN_MS = 9000;

const INITIAL_BASELINE_SIGNAL: EdgeSignalPayload = {
  grimace_score: 0.11,
  movement_velocity: 0.07,
  audio_pitch_hz: 108,
  duration_sec: 2,
};

function formatClock(date: Date): string {
  return date.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function createSeedTimeline(): TimelinePoint[] {
  const now = Date.now();
  const baseScores = [0.09, 0.11, 0.1, 0.13, 0.12, 0.1, 0.14, 0.11, 0.09, 0.12, 0.11, 0.11];
  return baseScores.map((grimace, idx) => {
    const ts = new Date(now - (baseScores.length - 1 - idx) * 3000);
    const sig: EdgeSignalPayload = {
      grimace_score: grimace,
      movement_velocity: Number((0.06 + (idx % 3) * 0.015).toFixed(3)),
      audio_pitch_hz: 104 + (idx % 4) * 4,
      duration_sec: 2,
    };
    return {
      id: `seed-${idx}`,
      timestamp: ts.toISOString(),
      label: formatClock(ts),
      discomfortIndex: computeDiscomfortIndex(sig),
      tier: 'LOW',
      signal: sig,
      isEvent: false,
    };
  });
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

export default function App() {
  const [currentSignal, setCurrentSignal] = useState<EdgeSignalPayload>(INITIAL_BASELINE_SIGNAL);
  const [currentTier, setCurrentTier] = useState<TriageTier>('LOW');
  const [discomfortIndex, setDiscomfortIndex] = useState<number>(() =>
    computeDiscomfortIndex(INITIAL_BASELINE_SIGNAL)
  );
  const [timeline, setTimeline] = useState<TimelinePoint[]>(() => createSeedTimeline());
  const [alerts, setAlerts] = useState<TriageAlert[]>([]);
  const [quietLogs, setQuietLogs] = useState<QuietLowLogEntry[]>([]);
  const [activeCriticalAlertId, setActiveCriticalAlertId] = useState<string | null>(null);
  const [alarmAudible, setAlarmAudible] = useState(false);
  const [edgeStreamConnected, setEdgeStreamConnected] = useState(false);
  const [clockText, setClockText] = useState(() => formatClock(new Date()));
  const [lastUpdatedLabel, setLastUpdatedLabel] = useState(() => formatClock(new Date()));

  const [voiceEnabled, setVoiceEnabled] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem(VOICE_PREF_STORAGE_KEY);
      return saved === null ? true : saved === 'true';
    } catch {
      return true;
    }
  });

  const voiceEnabledRef = useRef(voiceEnabled);
  voiceEnabledRef.current = voiceEnabled;

  // Holds manual/event reading steady for 20s before idle baseline heartbeat resumes
  const holdUntilRef = useRef<number>(0);
  // Throttles automatic Gemini escalations from continuous 2Hz camera/mic frames
  const lastAutoEscalationRef = useRef<number>(0);
  const lastQuietLogRef = useRef<number>(0);

  const handleToggleVoice = useCallback(() => {
    setVoiceEnabled((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(VOICE_PREF_STORAGE_KEY, String(next));
      } catch {
        // Ignore storage errors
      }
      if (!next) {
        stopVoiceAlert();
      }
      return next;
    });
  }, []);

  const handleReplayVoice = useCallback((text: string) => {
    void playVoiceAlert(text, true);
  }, []);

  const ingestEdgeSignal = useCallback(
    async (
      payload: EdgeSignalPayload,
      source: 'simulator' | 'custom-json' | 'edge-stream' | 'live-sensors'
    ) => {
      const now = new Date();
      const nowMs = now.getTime();
      const nowIso = now.toISOString();
      const nowLabel = formatClock(now);

      // Pause ambient idle ticker briefly so injected or live frames stay clean
      holdUntilRef.current = nowMs + (source === 'live-sensors' ? 4000 : 20000);

      const classification = await runClassifier(payload);

      setCurrentSignal(payload);
      setCurrentTier(classification.tier);
      setDiscomfortIndex(classification.discomfortIndex);
      setLastUpdatedLabel(nowLabel);

      setTimeline((prev) => [
        ...prev.slice(-23),
        {
          id: makeId('pt'),
          timestamp: nowIso,
          label: nowLabel,
          discomfortIndex: classification.discomfortIndex,
          tier: classification.tier,
          signal: payload,
          isEvent: source !== 'live-sensors' || classification.tier !== 'LOW',
        },
      ]);

      // TIER 1: LOW — Ignore alert, log quietly to save compute & protect privacy
      if (classification.tier === 'LOW') {
        if (source !== 'live-sensors' || nowMs - lastQuietLogRef.current >= 5000) {
          lastQuietLogRef.current = nowMs;
          setQuietLogs((prev) => [
            {
              id: makeId('low'),
              timestamp: nowIso,
              signal: payload,
              discomfortIndex: classification.discomfortIndex,
            },
            ...prev.slice(0, 49),
          ]);
        }
        return;
      }

      // Prevent continuous 2Hz camera/mic frames from flooding Gemini API every 500ms
      if (
        source === 'live-sensors' &&
        nowMs - lastAutoEscalationRef.current < LIVE_SENSOR_ESCALATION_COOLDOWN_MS
      ) {
        return;
      }
      if (source === 'live-sensors') {
        lastAutoEscalationRef.current = nowMs;
      }

      const alertId = makeId('alert');
      const alertSource = source === 'live-sensors' ? 'edge-stream' : source;

      // TIER 4: CRITICAL — Bypass cloud latency immediately!
      if (classification.tier === 'CRITICAL') {
        const criticalAlert: TriageAlert = {
          id: alertId,
          timestamp: nowIso,
          bedId: BED_ID,
          tier: 'CRITICAL',
          signal: payload,
          discomfortIndex: classification.discomfortIndex,
          triggeredSignals: classification.triggeredSignals,
          summaryReason: classification.summaryReason,
          geminiStatus: 'LOGGING_BACKGROUND',
          checked: false,
          source: alertSource,
        };

        setAlerts((prev) => [criticalAlert, ...prev.slice(0, 39)]);
        setActiveCriticalAlertId(alertId);

        if (voiceEnabledRef.current) {
          criticalAlarm.start();
          setAlarmAudible(true);
        }

        // Log event with Gemini in the background without blocking local alarm
        requestGeminiTriage({
          signal: payload,
          tier: 'CRITICAL',
          triggeredSignals: classification.triggeredSignals,
          bedId: BED_ID,
        })
          .then((result) => {
            setAlerts((prev) =>
              prev.map((item) =>
                item.id === alertId
                  ? {
                      ...item,
                      geminiStatus: 'COMPLETED',
                      criticalLog: result.criticalLog,
                    }
                  : item
              )
            );
          })
          .catch((err: unknown) => {
            const msg = err instanceof Error ? err.message : 'Background Gemini logging error.';
            setAlerts((prev) =>
              prev.map((item) =>
                item.id === alertId
                  ? {
                      ...item,
                      geminiStatus: 'ERROR',
                      geminiError: msg,
                    }
                  : item
              )
            );
          });

        return;
      }

      // TIER 2 (MEDIUM) & TIER 3 (HIGH) — Insert verifying card, then invoke Gemini API
      const pendingAlert: TriageAlert = {
        id: alertId,
        timestamp: nowIso,
        bedId: BED_ID,
        tier: classification.tier,
        signal: payload,
        discomfortIndex: classification.discomfortIndex,
        triggeredSignals: classification.triggeredSignals,
        summaryReason: classification.summaryReason,
        geminiStatus: 'VERIFYING',
        checked: false,
        source: alertSource,
      };

      setAlerts((prev) => [pendingAlert, ...prev.slice(0, 39)]);

      try {
        const result = await requestGeminiTriage({
          signal: payload,
          tier: classification.tier,
          triggeredSignals: classification.triggeredSignals,
          bedId: BED_ID,
        });

        let voiceProvider: TriageAlert['voiceProvider'] = 'none';
        let voicePlayed = false;

        if (classification.tier === 'HIGH' && result.highAlert?.voiceSummary) {
          const playback = await playVoiceAlert(
            result.highAlert.voiceSummary,
            voiceEnabledRef.current
          );
          voicePlayed = playback.played;
          voiceProvider = playback.provider;
        }

        setAlerts((prev) =>
          prev.map((item) =>
            item.id === alertId
              ? {
                  ...item,
                  geminiStatus: 'COMPLETED',
                  mediumOpinion: result.mediumOpinion,
                  highAlert: result.highAlert,
                  voicePlayed,
                  voiceProvider,
                }
              : item
          )
        );
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Gemini clinical verification failed.';
        setAlerts((prev) =>
          prev.map((item) =>
            item.id === alertId
              ? {
                  ...item,
                  geminiStatus: 'ERROR',
                  geminiError: msg,
                }
              : item
          )
        );
      }
    },
    []
  );

  // Real-time browser camera & microphone telemetry hook
  const sensors = useLiveSensors({
    onLivePayload: useCallback(
      (payload: EdgeSignalPayload) => {
        void ingestEdgeSignal(payload, 'live-sensors');
      },
      [ingestEdgeSignal]
    ),
  });

  const sensorsActive = sensors.cameraActive || sensors.micActive;
  const sensorsActiveRef = useRef(sensorsActive);
  sensorsActiveRef.current = sensorsActive;

  const handleToggleSensors = useCallback(() => {
    if (sensorsActive) {
      sensors.stopAll();
    } else {
      void sensors.startBoth();
    }
  }, [sensors, sensorsActive]);

  const handleMarkChecked = useCallback((alertId: string) => {
    const checkedIso = new Date().toISOString();
    setAlerts((prev) =>
      prev.map((item) =>
        item.id === alertId ? { ...item, checked: true, checkedAt: checkedIso } : item
      )
    );
    setActiveCriticalAlertId((prevActive) => {
      if (prevActive === alertId) {
        criticalAlarm.stop();
        setAlarmAudible(false);
        return null;
      }
      return prevActive;
    });
  }, []);

  const handleSilenceAlarm = useCallback(() => {
    criticalAlarm.stop();
    setAlarmAudible(false);
    stopVoiceAlert();
  }, []);

  // Live ICU clock & calm ambient telemetry heartbeat when live sensors are idle
  useEffect(() => {
    const clockInterval = window.setInterval(() => {
      setClockText(formatClock(new Date()));
    }, 1000);

    const baselineInterval = window.setInterval(() => {
      if (sensorsActiveRef.current || Date.now() < holdUntilRef.current) return;

      const now = new Date();
      const grimace = Number((0.09 + Math.random() * 0.05).toFixed(2));
      const movement = Number((0.05 + Math.random() * 0.05).toFixed(2));
      const pitch = Math.round(102 + Math.random() * 14);
      const nextSig: EdgeSignalPayload = {
        grimace_score: grimace,
        movement_velocity: movement,
        audio_pitch_hz: pitch,
        duration_sec: 2,
      };
      const score = computeDiscomfortIndex(nextSig);
      const label = formatClock(now);

      setCurrentSignal(nextSig);
      setCurrentTier('LOW');
      setDiscomfortIndex(score);
      setLastUpdatedLabel(label);
      setTimeline((prev) => [
        ...prev.slice(-23),
        {
          id: makeId('tick'),
          timestamp: now.toISOString(),
          label,
          discomfortIndex: score,
          tier: 'LOW',
          signal: nextSig,
          isEvent: false,
        },
      ]);
    }, 3500);

    return () => {
      window.clearInterval(clockInterval);
      window.clearInterval(baselineInterval);
    };
  }, []);

  // Live SSE subscription so local Python edge scripts pushing to /api/edge/signal update the UI instantly
  useEffect(() => {
    if (typeof EventSource === 'undefined') return;
    const source = new EventSource('/api/edge/stream');

    source.onopen = () => {
      setEdgeStreamConnected(true);
    };

    source.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as { type?: string; payload?: unknown };
        if (parsed.type === 'edge-signal') {
          const check = validateEdgePayload(parsed.payload);
          if (check.valid && check.payload) {
            void ingestEdgeSignal(check.payload, 'edge-stream');
          }
        }
      } catch {
        // Ignore malformed SSE frames
      }
    };

    source.onerror = () => {
      setEdgeStreamConnected(false);
    };

    return () => {
      source.close();
      criticalAlarm.stop();
      stopVoiceAlert();
    };
  }, [ingestEdgeSignal]);

  const activeCriticalAlert =
    activeCriticalAlertId !== null
      ? alerts.find((a) => a.id === activeCriticalAlertId && !a.checked) ?? null
      : null;

  return (
    <div className="min-h-screen bg-[#F8F9FC] text-[#111827]">
      <MonitorHeader
        bedId={BED_ID}
        currentTier={currentTier}
        edgeStreamConnected={edgeStreamConnected}
        sensorsActive={sensorsActive}
        voiceEnabled={voiceEnabled}
        onToggleVoice={handleToggleVoice}
        onToggleSensors={handleToggleSensors}
        clockText={clockText}
      />

      {activeCriticalAlert && (
        <CriticalEmergencyBanner
          alert={activeCriticalAlert}
          alarmAudible={alarmAudible}
          onSilenceAlarm={handleSilenceAlarm}
          onAcknowledgeCritical={handleMarkChecked}
        />
      )}

      <main className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-6">
        {/* Row 1: 3-Column Adaptive Live Sensor & Signal Cards (Camera + Movement + Mic) */}
        <AdaptiveSensorGrid
          signal={currentSignal}
          discomfortIndex={discomfortIndex}
          tier={currentTier}
          lastUpdatedLabel={lastUpdatedLabel}
          sensors={sensors}
        />

        {/* Row 2: Clinical Intelligence Workspace (Timeline + Alert & Triage Feed) */}
        <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <DiscomfortTimelineChart points={timeline} />
          </div>

          <div className="lg:relative lg:col-span-5">
            <AlertTriageFeed
              alerts={alerts}
              quietLogs={quietLogs}
              onMarkChecked={handleMarkChecked}
              onReplayVoice={handleReplayVoice}
            />
          </div>
        </div>

        {/* Row 3: Collapsible Edge Input Simulator at Bottom */}
        <EdgeSimulatorDrawer
          onInjectSignal={(payload, source) => {
            void ingestEdgeSignal(payload, source);
          }}
        />
      </main>
    </div>
  );
}
