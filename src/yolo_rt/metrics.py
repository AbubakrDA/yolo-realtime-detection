"""Latency and rolling-throughput metrics."""

from collections import deque
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

import numpy as np


class FPSMeter:
    """Thread-safe-enough rolling FPS estimator for a single video worker."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least one")
        self._timestamps: deque[float] = deque(maxlen=window_size + 1)

    def update(self, timestamp: float | None = None) -> float:
        """Record a frame timestamp and return FPS over the active window."""
        self._timestamps.append(timestamp if timestamp is not None else perf_counter())
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0

    @property
    def fps(self) -> float:
        """Return the most recently measurable rolling FPS."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        """Discard recorded timestamps."""
        self._timestamps.clear()


@dataclass(frozen=True)
class LatencySummary:
    """Descriptive latency statistics in milliseconds."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


def summarize_latencies(latencies_ms: list[float]) -> LatencySummary:
    """Compute mean, median, p95, minimum, and maximum latency."""
    if not latencies_ms:
        raise ValueError("At least one latency sample is required")
    values = np.asarray(latencies_ms, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Latency samples must be finite and non-negative")
    return LatencySummary(
        count=int(values.size),
        mean_ms=mean(latencies_ms),
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
        min_ms=float(min(latencies_ms)),
        max_ms=float(max(latencies_ms)),
    )
