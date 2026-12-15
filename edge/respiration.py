"""Contactless breathing-rate estimate from chest motion (CPU only, numpy).

Input: one scalar per frame that rises and falls with breathing. edge_monitor feeds the
mean vertical optical flow of a chest patch just below the shoulders, integrated into a
position signal; when no frame is available the engine falls back to the raw
shoulder-midpoint height.

Method: keep the last ~20 s while the patient is STILL (gross movement swamps breathing,
so any movement clears the buffer), resample to 10 Hz, remove the trend, Hann window,
FFT, and take the strongest peak in 6-40 breaths/min. Confidence is how far that
peak stands above the band's median power (noise can't fake a sharp, tall peak).

What it can honestly say:
  respiration_bpm + confidence  - "breathing motion ~14/min"
  breathing_detected = False    - ONLY when the patient has been still for a full window,
                                  the signal is clean enough to trust, and there is no
                                  rhythm at all. Otherwise None ("can't tell").
It is a screening cue for the nurse, not a vital-sign monitor.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

RESAMPLE_HZ = 10.0
MIN_BPM = 6.0
MAX_BPM = 40.0


@dataclass
class BreathingEstimate:
    respiration_bpm: float | None
    confidence: float  # 0..1
    breathing_detected: bool | None  # None = not enough evidence either way
    window_sec: float


class RespirationEstimator:
    def __init__(
        self,
        window_sec: float = 20.0,
        min_window_sec: float = 10.0,
        min_confidence: float = 0.35,
        absent_max_confidence: float = 0.18,
        absent_window_sec: float = 15.0,
    ) -> None:
        self.window_sec = window_sec
        self.min_window_sec = min_window_sec
        self.min_confidence = min_confidence
        self.absent_max_confidence = absent_max_confidence
        self.absent_window_sec = absent_window_sec
        self._samples: deque[tuple[float, float]] = deque()
        self._last: BreathingEstimate = BreathingEstimate(None, 0.0, None, 0.0)

    def reset(self) -> None:
        self._samples.clear()
        self._last = BreathingEstimate(None, 0.0, None, 0.0)

    def add(self, timestamp_sec: float, value: float) -> None:
        if not np.isfinite(value):
            return
        if self._samples and timestamp_sec <= self._samples[-1][0]:
            return
        self._samples.append((timestamp_sec, float(value)))
        cutoff = timestamp_sec - self.window_sec
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    @property
    def span_sec(self) -> float:
        return self._samples[-1][0] - self._samples[0][0] if len(self._samples) >= 2 else 0.0

    def estimate(self) -> BreathingEstimate:
        span = self.span_sec
        if span < self.min_window_sec or len(self._samples) < 20:
            self._last = BreathingEstimate(None, 0.0, None, span)
            return self._last

        t = np.fromiter((s[0] for s in self._samples), dtype=float)
        y = np.fromiter((s[1] for s in self._samples), dtype=float)
        grid = np.arange(t[0], t[-1], 1.0 / RESAMPLE_HZ)
        if grid.size < 32:
            self._last = BreathingEstimate(None, 0.0, None, span)
            return self._last
        sig = np.interp(grid, t, y)
        # Linear detrend (slow drift from posture settling / lighting).
        sig = sig - np.polyval(np.polyfit(grid - grid[0], sig, 1), grid - grid[0])
        sig = sig * np.hanning(sig.size)

        n = int(2 ** np.ceil(np.log2(sig.size * 4)))  # zero-pad for finer bpm resolution
        power = np.abs(np.fft.rfft(sig, n=n)) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / RESAMPLE_HZ)
        band = (freqs >= MIN_BPM / 60.0) & (freqs <= MAX_BPM / 60.0)
        band_power = power[band]
        total = float(band_power.sum())
        if total <= 1e-18:
            self._last = BreathingEstimate(None, 0.0, self._absent_verdict(span, 0.0), span)
            return self._last

        peak_idx = int(np.argmax(band_power))
        peak_hz = float(freqs[band][peak_idx])
        # Peak power vs the band's median power. For noise the periodogram bins are
        # roughly exponential, so the biggest of ~a dozen independent bins is only
        # ~5-15x the median; a real breathing rhythm is 30x-1000x. Map log10(ratio)
        # 1.0 .. 2.2  ->  confidence 0 .. 1.
        median = float(np.median(band_power))
        ratio = float(band_power[peak_idx]) / max(median, 1e-30)
        confidence = float(np.clip((np.log10(max(ratio, 1e-9)) - 1.0) / 1.2, 0.0, 1.0))

        if confidence >= self.min_confidence:
            self._last = BreathingEstimate(round(peak_hz * 60.0, 1), round(confidence, 2), True, span)
        else:
            self._last = BreathingEstimate(None, round(confidence, 2), self._absent_verdict(span, confidence), span)
        return self._last

    def _absent_verdict(self, span: float, confidence: float) -> bool | None:
        # Only claim "no breathing motion" on a long, clean, rhythm-free window.
        if span >= self.absent_window_sec and confidence <= self.absent_max_confidence:
            return False
        return None

    @property
    def last(self) -> BreathingEstimate:
        return self._last
