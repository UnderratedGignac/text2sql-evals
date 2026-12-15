"""Wall-clock source for latency measurements."""

from __future__ import annotations

import time


class SystemClock:
    def now(self) -> float:
        return time.perf_counter()
