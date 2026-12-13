import { useState } from 'react';
import { ALERT_THRESHOLD_SCORE } from '../services/triageService';
import type { TimelinePoint, TriageTier } from '../types/telemetry';

interface DiscomfortTimelineChartProps {
  points: TimelinePoint[];
}

const TIER_DOT_COLOR: Record<TriageTier, string> = {
  LOW: '#10B981',
  MEDIUM: '#D97706',
  HIGH: '#EA580C',
  CRITICAL: '#DC2626',
};

export function DiscomfortTimelineChart({ points }: DiscomfortTimelineChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const width = 720;
  const height = 224;
  const padLeft = 38;
  const padRight = 18;
  const padTop = 16;
  const padBottom = 28;
  const chartW = width - padLeft - padRight;
  const chartH = height - padTop - padBottom;

  const visiblePoints = points.slice(-24);
  const count = visiblePoints.length;

  // Pick up to 5 evenly spaced non-overlapping X-axis label indices
  const xLabelIndices = new Set<number>();
  if (count > 0) {
    xLabelIndices.add(0);
    xLabelIndices.add(count - 1);
    if (count >= 5) {
      const candidates = [
        Math.round((count - 1) * 0.25),
        Math.round((count - 1) * 0.5),
        Math.round((count - 1) * 0.75),
      ];
      for (const idx of candidates) {
        if (idx >= 2 && idx <= count - 3) {
          xLabelIndices.add(idx);
        }
      }
    }
  }

  const xForIndex = (idx: number) => {
    if (count <= 1) return padLeft + chartW;
    return padLeft + (idx / (count - 1)) * chartW;
  };

  const yForScore = (score: number) => {
    const clamped = Math.min(100, Math.max(0, score));
    return padTop + chartH - (clamped / 100) * chartH;
  };

  const thresholdY = yForScore(ALERT_THRESHOLD_SCORE);

  const linePath = visiblePoints
    .map(
      (pt, i) =>
        `${i === 0 ? 'M' : 'L'} ${xForIndex(i).toFixed(1)} ${yForScore(pt.discomfortIndex).toFixed(1)}`
    )
    .join(' ');

  const areaPath =
    count > 1
      ? `${linePath} L ${xForIndex(count - 1).toFixed(1)} ${(padTop + chartH).toFixed(1)} L ${xForIndex(0).toFixed(1)} ${(padTop + chartH).toFixed(1)} Z`
      : '';

  const activeIndex = hoveredIdx !== null && hoveredIdx < count ? hoveredIdx : count - 1;
  const inspectedPoint = activeIndex >= 0 ? visiblePoints[activeIndex] : null;
  const latestTier = visiblePoints[count - 1]?.tier ?? 'LOW';
  const strokeColor = TIER_DOT_COLOR[latestTier];

  const yTicks = [0, 25, 50, 75, 100];

  return (
    <section
      aria-labelledby="discomfort-timeline-heading"
      className="flex h-full flex-col justify-between rounded-2xl border border-[#E5E8EF] bg-white p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#EEF0F5] pb-3.5">
        <div>
          <h2 id="discomfort-timeline-heading" className="text-base font-semibold text-slate-900">
            Discomfort Timeline
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Rolling composite discomfort trajectory · Dashed alert threshold at{' '}
            <span className="font-mono font-semibold text-amber-600">
              {ALERT_THRESHOLD_SCORE}/100
            </span>
          </p>
        </div>

        {inspectedPoint && (
          <div
            className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono text-xs text-slate-600 tabular-nums"
            data-testid="timeline-readout"
          >
            <span className="text-slate-400">{inspectedPoint.label}</span>
            <span style={{ color: TIER_DOT_COLOR[inspectedPoint.tier] }} className="font-semibold">
              {inspectedPoint.tier} ({inspectedPoint.discomfortIndex})
            </span>
            <span className="text-slate-500">
              F:{inspectedPoint.signal.grimace_score.toFixed(2)} · M:
              {inspectedPoint.signal.movement_velocity.toFixed(2)} · S:
              {inspectedPoint.signal.audio_pitch_hz}Hz
            </span>
          </div>
        )}
      </div>

      <div className="mt-3 w-full overflow-hidden rounded-xl border border-[#EEF0F5] bg-[#FAFBFD] p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full select-none cursor-crosshair"
          role="img"
          aria-label="Live line chart of patient discomfort index over time with horizontal alert threshold line"
          onMouseLeave={() => setHoveredIdx(null)}
        >
          <defs>
            <linearGradient id="discomfortAreaFillLight" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={strokeColor} stopOpacity="0.18" />
              <stop offset="100%" stopColor={strokeColor} stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Subtle upper alert zone tint */}
          <rect
            x={padLeft}
            y={padTop}
            width={chartW}
            height={Math.max(0, thresholdY - padTop)}
            fill="#F97316"
            fillOpacity="0.045"
          />

          {/* Horizontal grid lines & Y axis labels */}
          {yTicks.map((tick) => {
            const y = yForScore(tick);
            return (
              <g key={tick}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={padLeft + chartW}
                  y2={y}
                  stroke="#E8ECF4"
                  strokeWidth="1"
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  fill="#94A3B8"
                  fontSize="10"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {tick}
                </text>
              </g>
            );
          })}

          {/* Dashed horizontal ALERT THRESHOLD line */}
          <line
            x1={padLeft}
            y1={thresholdY}
            x2={padLeft + chartW}
            y2={thresholdY}
            stroke="#D97706"
            strokeWidth="1.5"
            strokeDasharray="6 4"
          />
          <text
            x={padLeft + chartW - 4}
            y={thresholdY - 6}
            textAnchor="end"
            fill="#B45309"
            fontSize="10"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            ALERT THRESHOLD ({ALERT_THRESHOLD_SCORE})
          </text>

          {/* Area fill & live curve */}
          {areaPath && <path d={areaPath} fill="url(#discomfortAreaFillLight)" />}
          {linePath && (
            <path
              d={linePath}
              fill="none"
              stroke={strokeColor}
              strokeWidth="2.4"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )}

          {/* Crosshair guide */}
          {hoveredIdx !== null && hoveredIdx < count && (
            <line
              x1={xForIndex(hoveredIdx)}
              y1={padTop}
              x2={xForIndex(hoveredIdx)}
              y2={padTop + chartH}
              stroke="#94A3B8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
          )}

          {/* Nodes & hover targets */}
          {visiblePoints.map((pt, i) => {
            const cx = xForIndex(i);
            const cy = yForScore(pt.discomfortIndex);
            const isHovered = hoveredIdx === i;
            const isLatest = i === count - 1;
            const showXLabel = xLabelIndices.has(i);
            const hitW = count > 1 ? chartW / (count - 1) : chartW;

            return (
              <g key={pt.id}>
                {(pt.isEvent || isHovered || isLatest) && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHovered || isLatest ? 4.5 : 3.4}
                    fill={TIER_DOT_COLOR[pt.tier]}
                    stroke="#FFFFFF"
                    strokeWidth="1.75"
                  />
                )}
                {showXLabel && (
                  <text
                    x={cx}
                    y={height - 7}
                    textAnchor={i === 0 ? 'start' : i === count - 1 ? 'end' : 'middle'}
                    fill="#64748B"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {pt.label}
                  </text>
                )}
                <rect
                  x={cx - hitW / 2}
                  y={padTop}
                  width={hitW}
                  height={chartH}
                  fill="transparent"
                  onMouseEnter={() => setHoveredIdx(i)}
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Compact color-coded legend */}
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-slate-500">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-xs bg-emerald-500" aria-hidden="true" />
          Low (Baseline)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-xs bg-amber-500" aria-hidden="true" />
          Medium (Gemini Check)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-xs bg-orange-500" aria-hidden="true" />
          High (PAINAD + Voice)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-xs bg-red-500" aria-hidden="true" />
          Critical (Local Bypass)
        </span>
      </div>
    </section>
  );
}
