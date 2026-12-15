import { useCallback, useEffect, useRef, useState } from 'react';
import { MonitorHeader } from './components/MonitorHeader';
import { CriticalEmergencyBanner } from './components/CriticalEmergencyBanner';
import { AdaptiveSensorGrid } from './components/AdaptiveSensorGrid';
import { DiscomfortTimelineChart } from './components/DiscomfortTimelineChart';
import { AlertTriageFeed } from './components/AlertTriageFeed';
import { EdgeSimulatorDrawer } from './components/EdgeSimulatorDrawer';
import { FeedSourceModal, type FeedModalTab } from './components/FeedSourceModal';
import { MobileCameraNode } from './components/MobileCameraNode';
import { useLiveSensors } from './hooks/useLiveSensors';
import { useRemoteFeeds } from './hooks/useRemoteFeeds';
import {
  apiFetch,
  authedApiUrl,
  getRemoteConfig,
  isNativeMobileApp,
  resetRemoteServerConfig,
  subscribeRemoteConfig,
  updateRemoteConfig,
} from './services/remoteClient';
import {
  computeDiscomfortIndex,
  requestGeminiTriage,
  runClassifier,
  syncAdaptionHealthStatus,
  validateEdgePayload,
} from './services/triageService';
import type { AdaptiveThresholds } from './services/mediaTelemetryService';
import { criticalAlarm, playVoiceAlert, stopVoiceAlert } from './services/voiceService';
import { nurseAlertClips, nurseAlertFor, nurseAlertText } from './services/voiceBank';
import type {
  EdgeSignalPayload,
  QuietLowLogEntry,
  ServerConfig,
  TimelinePoint,
  TriageAlert,
  TriageTier,
} from './types/telemetry';

const VOICE_PREF_STORAGE_KEY = 'neuropulse_voice_alerts_enabled';
const VISION_PREF_STORAGE_KEY = 'vigile_ai_vision_enabled';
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
  const [remoteConfig, setRemoteConfig] = useState<ServerConfig>(() => getRemoteConfig());
  const [feedModalOpen, setFeedModalOpen] = useState(false);
  const [feedModalTab, setFeedModalTab] = useState<FeedModalTab>('cctv');

  const [currentSignal, setCurrentSignal] = useState<EdgeSignalPayload>(INITIAL_BASELINE_SIGNAL);
  const [currentTier, setCurrentTier] = useState<TriageTier>('LOW');
  const [classifierSource, setClassifierSource] = useState<'local-rules-v1' | 'adaption-api'>(
    'local-rules-v1'
  );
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

  const [visionEnabled, setVisionEnabled] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(VISION_PREF_STORAGE_KEY) !== 'false';
    } catch {
      return true;
    }
  });
  const handleToggleVision = useCallback(() => {
    setVisionEnabled((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(VISION_PREF_STORAGE_KEY, String(next));
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  }, []);

  useEffect(() => {
    return subscribeRemoteConfig((next) => {
      setRemoteConfig(next);
    });
  }, []);

  // Sync Adaption server capability once per server target so 2Hz streams don't probe unnecessarily when unconfigured
  useEffect(() => {
    if (remoteConfig.appMode !== 'monitor') return;
    let cancelled = false;
    void apiFetch('/api/health', { timeoutMs: 5000 })
      .then((res) => (res.ok ? res.json() : null))
      .then((health: { adaptionConfigured?: unknown } | null) => {
        if (cancelled || !health) return;
        syncAdaptionHealthStatus(health);
        if (typeof health.adaptionConfigured === 'boolean') {
          setClassifierSource(health.adaptionConfigured ? 'adaption-api' : 'local-rules-v1');
        }
      })
      .catch(() => {
        // Ignore offline/initial startup check errors
      });
    return () => {
      cancelled = true;
    };
  }, [remoteConfig.appMode, remoteConfig.serverUrl, remoteConfig.pairToken]);

  const voiceEnabledRef = useRef(voiceEnabled);
  voiceEnabledRef.current = voiceEnabled;

  // Holds manual/event reading steady for 20s before idle baseline heartbeat resumes
  const holdUntilRef = useRef<number>(0);
  // Throttles automatic Gemini escalations from continuous 2Hz camera/mic frames
  const lastAutoEscalationRef = useRef<number>(0);
  const lastQuietLogRef = useRef<number>(0);

  const activeBedLabelRef = useRef<string>(`${remoteConfig.bedId} · NON-VERBAL PATIENT`);
  // The CRITICAL alarm that is ringing and not yet acknowledged (one card per event,
  // not a new card every 9 s while the same emergency continues).
  const openCriticalRef = useRef<{ id: string; key: string } | null>(null);
  // Same for HIGH: the same situation is announced once, then again after 60 s.
  const lastHighRef = useRef<{ key: string; at: number } | null>(null);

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

  const sensorsAdaptiveThresholdsRef = useRef<AdaptiveThresholds | undefined>(undefined);

  const handleReplayVoice = useCallback((text: string) => {
    void playVoiceAlert(text, true);
  }, []);

  const ingestEdgeSignal = useCallback(
    async (
      payload: EdgeSignalPayload,
      source: 'simulator' | 'custom-json' | 'edge-stream' | 'live-sensors' | 'remote-feed',
      bedOverride?: string
    ) => {
      const now = new Date();
      const nowMs = now.getTime();
      const nowIso = now.toISOString();
      const nowLabel = formatClock(now);
      const isContinuousStream = source === 'live-sensors' || source === 'remote-feed';
      const targetBedId = bedOverride || activeBedLabelRef.current;

      // Pause ambient idle ticker briefly so injected or live frames stay clean
      holdUntilRef.current = nowMs + (isContinuousStream ? 4000 : 20000);

      const classification = await runClassifier(
        payload,
        source === 'live-sensors' ? sensorsAdaptiveThresholdsRef.current : undefined
      );

      setCurrentSignal(payload);
      setCurrentTier(classification.tier);
      setClassifierSource(classification.classifierSource);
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
          isEvent: !isContinuousStream || classification.tier !== 'LOW',
        },
      ]);

      // TIER 1: LOW — Ignore alert, log quietly to save compute & protect privacy
      if (classification.tier === 'LOW') {
        if (!isContinuousStream || nowMs - lastQuietLogRef.current >= 5000) {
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
        isContinuousStream &&
        nowMs - lastAutoEscalationRef.current < LIVE_SENSOR_ESCALATION_COOLDOWN_MS
      ) {
        return;
      }
      if (isContinuousStream) {
        lastAutoEscalationRef.current = nowMs;
      }

      const alertId = makeId('alert');
      const alertSource = isContinuousStream ? 'edge-stream' : source;

      // TIER 4: CRITICAL — Bypass cloud latency immediately!
      if (classification.tier === 'CRITICAL') {
        const criticalKey = `${targetBedId}|${classification.anomalyType ?? 'CRITICAL'}`;
        if (isContinuousStream && openCriticalRef.current?.key === criticalKey) {
          return; // this emergency is already ringing; wait for the nurse
        }
        openCriticalRef.current = { id: alertId, key: criticalKey };
        const criticalAlert: TriageAlert = {
          id: alertId,
          timestamp: nowIso,
          bedId: targetBedId,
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
          // Human voice over the alarm: "Bed 4. Urgent… the patient isn't responding…"
          const line = nurseAlertFor('CRITICAL', classification.anomalyType, classification.triggeredSignals);
          if (line) {
            void playVoiceAlert(nurseAlertText(targetBedId, line), true, {
              clips: nurseAlertClips(targetBedId, line),
            });
          }
        }

        // Log event with Gemini in the background without blocking local alarm
        requestGeminiTriage({
          signal: payload,
          tier: 'CRITICAL',
          triggeredSignals: classification.triggeredSignals,
          bedId: targetBedId,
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
      let spokeHigh: Promise<{ played: boolean; provider: TriageAlert['voiceProvider'] }> | null = null;
      if (classification.tier === 'HIGH') {
        const highKey = `${targetBedId}|${classification.anomalyType ?? classification.summaryReason.slice(0, 40)}`;
        const last = lastHighRef.current;
        if (isContinuousStream && last && last.key === highKey && nowMs - last.at < 60_000) {
          return; // already announced this situation in the last minute
        }
        lastHighRef.current = { key: highKey, at: nowMs };
        // Speak at once in the recorded human voice; Gemini's wording goes on the card.
        const line = nurseAlertFor('HIGH', classification.anomalyType, classification.triggeredSignals);
        if (line) {
          spokeHigh = playVoiceAlert(nurseAlertText(targetBedId, line), voiceEnabledRef.current, {
            clips: nurseAlertClips(targetBedId, line),
          }).then((r) => ({ played: r.played, provider: r.provider }));
        }
      }
      const pendingAlert: TriageAlert = {
        id: alertId,
        timestamp: nowIso,
        bedId: targetBedId,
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
          bedId: targetBedId,
        });

        let voiceProvider: TriageAlert['voiceProvider'] = 'none';
        let voicePlayed = false;

        if (spokeHigh) {
          const playback = await spokeHigh;
          voicePlayed = playback.played;
          voiceProvider = playback.provider;
        } else if (classification.tier === 'HIGH' && result.highAlert?.voiceSummary) {
          const playback = await playVoiceAlert(result.highAlert.voiceSummary, voiceEnabledRef.current);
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
    // Face monitor speaks to the patient (calibration, pain check-in, "can you hear
    // me?") in the recorded ElevenLabs voice, only when Voice Alerts are on.
    voiceEnabled,
    visionEnabled,
  });
  const acknowledgePatientRef = useRef(sensors.acknowledgePatient);
  acknowledgePatientRef.current = sensors.acknowledgePatient;
  sensorsAdaptiveThresholdsRef.current = sensors.cameraActive
    ? sensors.adaptiveThresholds
    : undefined;

  // Remote mobile & CCTV feeds hook
  const remoteFeeds = useRemoteFeeds({
    config: remoteConfig,
    enabled: remoteConfig.appMode === 'monitor',
    onRemotePayload: useCallback(
      (payload: EdgeSignalPayload, meta: { feedId: string; bedId: string }) => {
        void ingestEdgeSignal(payload, 'remote-feed', `${meta.bedId} · NON-VERBAL PATIENT`);
      },
      [ingestEdgeSignal]
    ),
  });

  const remoteSourceModeRef = useRef(remoteFeeds.sourceMode);
  remoteSourceModeRef.current = remoteFeeds.sourceMode;

  const displayBedId =
    remoteFeeds.sourceMode === 'remote' && remoteFeeds.activeFeed
      ? `${remoteFeeds.activeFeed.bedId} · ${remoteFeeds.activeFeed.name}`
      : `${remoteConfig.bedId || 'BED-04'} · NON-VERBAL PATIENT`;
  activeBedLabelRef.current = displayBedId;

  const sensorsActive = sensors.cameraActive || sensors.micActive;
  const sensorsActiveRef = useRef(sensorsActive);
  sensorsActiveRef.current = sensorsActive;

  // Stop local sensors automatically when switching to a remote feed or Camera Node mode
  useEffect(() => {
    if ((remoteFeeds.sourceMode === 'remote' || remoteConfig.appMode === 'camera') && sensorsActive) {
      sensors.stopAll();
    }
  }, [remoteFeeds.sourceMode, remoteConfig.appMode, sensorsActive, sensors]);

  const handleToggleSensors = useCallback(() => {
    if (sensorsActive) {
      sensors.stopAll();
    } else {
      remoteFeeds.selectLocalSource();
      void sensors.startBoth();
    }
  }, [sensors, sensorsActive, remoteFeeds]);

  const handleSwitchMode = useCallback(
    (nextMode: ServerConfig['appMode']) => {
      if (nextMode === 'camera') {
        sensors.stopAll();
      }
      updateRemoteConfig({ appMode: nextMode });
    },
    [sensors]
  );

  const handleOpenFeedModal = useCallback((tab: FeedModalTab = 'cctv') => {
    setFeedModalTab(tab);
    setFeedModalOpen(true);
  }, []);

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
    if (openCriticalRef.current?.id === alertId) openCriticalRef.current = null;
    // The nurse has seen the patient: clear the camera's latched "unresponsive"/"fall".
    acknowledgePatientRef.current();
    stopVoiceAlert();
  }, []);

  const handleSilenceAlarm = useCallback(() => {
    criticalAlarm.stop();
    setAlarmAudible(false);
    stopVoiceAlert();
  }, []);

  // Live ICU clock & calm ambient telemetry heartbeat when live sensors & remote feeds are idle
  useEffect(() => {
    if (remoteConfig.appMode !== 'monitor') return;

    const clockInterval = window.setInterval(() => {
      setClockText(formatClock(new Date()));
    }, 1000);

    const baselineInterval = window.setInterval(() => {
      if (
        sensorsActiveRef.current ||
        remoteSourceModeRef.current === 'remote' ||
        Date.now() < holdUntilRef.current
      ) {
        return;
      }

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
  }, [remoteConfig.appMode]);

  // Live SSE subscription so local Python edge scripts pushing to /api/edge/signal update the UI instantly
  useEffect(() => {
    if (remoteConfig.appMode !== 'monitor' || typeof EventSource === 'undefined') return;
    const streamUrl = authedApiUrl(
      '/api/edge/stream',
      remoteConfig.serverUrl,
      remoteConfig.pairToken
    );
    const source = new EventSource(streamUrl);

    source.onopen = () => {
      setEdgeStreamConnected(true);
    };

    source.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data) as {
          type?: string;
          payload?: unknown;
          feedId?: string;
          bedId?: string;
        };
        if (parsed.type === 'edge-signal') {
          // Avoid duplicate ingestion if remote WS feed is active or local sensors are running
          if (parsed.feedId) {
            if (remoteSourceModeRef.current === 'remote' || sensorsActiveRef.current) {
              return;
            }
          }
          const check = validateEdgePayload(parsed.payload);
          if (check.valid && check.payload) {
            void ingestEdgeSignal(
              check.payload,
              parsed.feedId ? 'remote-feed' : 'edge-stream',
              parsed.bedId ? `${parsed.bedId} · NON-VERBAL PATIENT` : undefined
            );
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
  }, [
    ingestEdgeSignal,
    remoteConfig.appMode,
    remoteConfig.serverUrl,
    remoteConfig.pairToken,
  ]);

  if (remoteConfig.appMode === 'camera') {
    return (
      <MobileCameraNode
        config={remoteConfig}
        onUpdateConfig={(patch) => updateRemoteConfig(patch)}
        onSwitchToMonitor={() => handleSwitchMode('monitor')}
      />
    );
  }

  const activeCriticalAlert =
    activeCriticalAlertId !== null
      ? alerts.find((a) => a.id === activeCriticalAlertId && !a.checked) ?? null
      : null;

  const needsNativeServerSetup = isNativeMobileApp() && !remoteConfig.serverUrl;

  return (
    <div className="min-h-screen bg-[#F8F9FC] text-[#111827]">
      <MonitorHeader
        bedId={displayBedId}
        currentTier={currentTier}
        edgeStreamConnected={edgeStreamConnected}
        sensorsActive={sensorsActive}
        voiceEnabled={voiceEnabled}
        appMode={remoteConfig.appMode}
        feedSourceMode={remoteFeeds.sourceMode}
        activeFeedName={remoteFeeds.activeFeed?.name ?? null}
        remoteFeedCount={remoteFeeds.feeds.length}
        remoteServerUrl={remoteConfig.serverUrl}
        onToggleVoice={handleToggleVoice}
        onToggleSensors={handleToggleSensors}
        onSwitchMode={handleSwitchMode}
        onOpenFeedModal={handleOpenFeedModal}
        onSelectLocalSource={remoteFeeds.selectLocalSource}
        clockText={clockText}
      />

      {needsNativeServerSetup && (
        <div className="border-b border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900 sm:px-6">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2">
            <span>
              <strong>Mobile APK Setup:</strong> Connect to your Caregiver Desktop LAN or Cloudflare Tunnel URL to receive live feeds and Gemini triage alerts.
            </span>
            <button
              type="button"
              onClick={() => handleOpenFeedModal('server')}
              className="rounded-lg border border-amber-300 bg-white px-3 py-1 font-semibold text-amber-900 hover:bg-amber-100"
            >
              Configure Remote Server
            </button>
          </div>
        </div>
      )}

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
          classifierSource={classifierSource}
          lastUpdatedLabel={lastUpdatedLabel}
          sensors={sensors}
          feedSourceMode={remoteFeeds.sourceMode}
          activeFeed={remoteFeeds.activeFeed}
          remoteFrameDataUrl={remoteFeeds.remoteFrameDataUrl}
          remoteMotionBands={remoteFeeds.remoteMotionBands}
          remoteWaveform={remoteFeeds.remoteWaveform}
          remoteMicRms={remoteFeeds.remoteMicRms}
          onOpenFeedModal={handleOpenFeedModal}
          onSwitchToLocal={remoteFeeds.selectLocalSource}
          visionEnabled={visionEnabled}
          onToggleVision={handleToggleVision}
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

      <FeedSourceModal
        isOpen={feedModalOpen}
        initialTab={feedModalTab}
        onClose={() => setFeedModalOpen(false)}
        feeds={remoteFeeds.feeds}
        feedsLoading={remoteFeeds.feedsLoading}
        feedsError={remoteFeeds.feedsError}
        activeSourceMode={remoteFeeds.sourceMode}
        activeFeedId={remoteFeeds.activeFeedId}
        config={remoteConfig}
        onSelectLocal={remoteFeeds.selectLocalSource}
        onSelectRemoteFeed={remoteFeeds.selectRemoteFeed}
        onRefreshFeeds={remoteFeeds.refreshFeeds}
        onAddCctvFeed={remoteFeeds.addCctvFeed}
        onDeleteCctvFeed={remoteFeeds.deleteCctvFeed}
        onSaveConfig={(patch) => updateRemoteConfig(patch)}
        onResetLocalServer={() => resetRemoteServerConfig()}
        onSwitchToCameraMode={() => handleSwitchMode('camera')}
      />
    </div>
  );
}
