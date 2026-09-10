"""Reference strategy: simple moving-average crossover.

This exists to show the shape of a Strategy and to give the test suite something
concrete to drive. It is a demonstration, not a recommendation -- swap in your
own logic in :meth:`on_bar`.
"""

from __future__ import annotations

from collections import deque

from ..models import Bar
from ..strategy import Strategy, StrategyContext


class MACrossover(Strategy):
    """Long when the fast SMA is above the slow SMA, short when below.

    Stays flat until both windows are full, so the first ``slow`` bars after
    startup never trade on a partially warmed-up average.
    """

    def __init__(self, fast: int = 10, slow: int = 30, size: int = 1) -> None:
        if fast >= slow:
            raise ValueError("fast window must be shorter than slow window")
        if size <= 0:
            raise ValueError("size must be positive")

        self.name = f"ma_crossover({fast}/{slow})"
        self.fast_window = fast
        self.slow_window = slow
        self.size = size

        self._fast: deque[float] = deque(maxlen=fast)
        self._slow: deque[float] = deque(maxlen=slow)
        self._fast_sum = 0.0
        self._slow_sum = 0.0

    @property
    def warmed_up(self) -> bool:
        return len(self._slow) == self.slow_window

    def on_bar(self, bar: Bar, ctx: StrategyContext) -> int:
        self._push(bar.close)

        if not self.warmed_up:
            return 0

        fast_avg = self._fast_sum / self.fast_window
        slow_avg = self._slow_sum / self.slow_window

        if fast_avg > slow_avg:
            return self.size
        if fast_avg < slow_avg:
            return -self.size
        return ctx.position  # Exactly equal: hold whatever we have.

    def _push(self, close: float) -> None:
        # Maintain running sums so each bar is O(1) rather than O(window).
        if len(self._fast) == self.fast_window:
            self._fast_sum -= self._fast[0]
        self._fast.append(close)
        self._fast_sum += close

        if len(self._slow) == self.slow_window:
            self._slow_sum -= self._slow[0]
        self._slow.append(close)
        self._slow_sum += close
