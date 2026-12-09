"""Rolling stage latency profiler (p50 / p95 ms)."""

from collections import deque
from contextlib import contextmanager
import time
from typing import Iterator
import numpy as np


class StageProfiler:
    """Tracks per-stage durations in a 120-frame ring buffer."""

    def __init__(self, window: int = 120) -> None:
        self._window = window
        self._samples: dict[str, deque[int]] = {}

    def record_ns(self, stage: str, elapsed_ns: int) -> None:
        """Record a duration in nanoseconds for the named stage."""
        buf = self._samples.get(stage)
        if buf is None:
            buf = deque(maxlen=self._window)
            self._samples[stage] = buf
        buf.append(elapsed_ns)

    @contextmanager
    def track(self, stage: str) -> Iterator[None]:
        """Context manager that records elapsed perf_counter_ns for a stage."""
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self.record_ns(stage, time.perf_counter_ns() - t0)

    def percentiles_ms(self, stage: str) -> tuple[float, float]:
        """Return (p50_ms, p95_ms) for a stage, or (0.0, 0.0) if empty."""
        buf = self._samples.get(stage)
        if not buf:
            return 0.0, 0.0
        arr = np.fromiter(buf, dtype=np.float64) / 1_000_000.0
        return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))

    def hud_lines(self, dropped_frames: int = 0) -> list[str]:
        """Format compact profiler lines for HUD overlay."""
        lines: list[str] = []
        for stage in ("capture", "detect", "depth", "geometry", "render"):
            if stage in self._samples:
                p50, p95 = self.percentiles_ms(stage)
                lines.append(f"{stage:8s} p50:{p50:5.1f}ms p95:{p95:5.1f}ms")
        lines.append(f"dropped: {dropped_frames}")
        return lines
