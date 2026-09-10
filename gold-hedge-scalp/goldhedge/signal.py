"""Mean-reversion scalp signal computed on the hedged residual.

The tradable series is the *residual index*: a cumulative sum of gold's returns
after the hedge-explained component is removed. Raw gold trends and gaps on
macro news; the residual is far closer to stationary, which is what a
mean-reversion scalp needs.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List

from .config import SignalConfig


class Direction(Enum):
    LONG = 1
    SHORT = -1

    @property
    def sign(self) -> int:
        return self.value


class ExitReason(Enum):
    """Why a position was closed. Worth tracking -- the mix is diagnostic.

    Healthy runs are dominated by TARGET. A pile of TIME exits means the holding
    window is too short for the reversion speed; a pile of STOP_Z means the
    residual is trending, not reverting.
    """

    TARGET = "target"
    STOP_Z = "stop_z"
    TIME = "time_stop"
    HARD_STOP = "hard_stop"
    STOP_OUT = "broker_stop_out"
    HEDGE_INVALID = "hedge_invalid"
    SESSION_CLOSE = "session_close"
    DAILY_LOSS = "daily_loss_limit"
    DRAWDOWN_STOP = "drawdown_stop"
    END_OF_DATA = "end_of_data"


@dataclass(frozen=True)
class SignalState:
    """The signal's view of one bar."""

    residual_index: float
    z: float
    # Standard deviation of the residual index over the z-window, in log units.
    # Position sizing converts this into a stop distance.
    index_sd: float
    vol_ratio: float
    ready: bool
    reason: str = ""

    def entry_direction(self, config: SignalConfig) -> Direction | None:
        """Direction to open, or ``None`` if this bar is not a setup."""
        if not self.ready:
            return None
        if not config.min_vol_ratio <= self.vol_ratio <= config.max_vol_ratio:
            return None
        if self.z <= -config.entry_z:
            return Direction.LONG
        if self.z >= config.entry_z:
            return Direction.SHORT
        return None

    def exit_reason(self, direction: Direction, bars_held: int, config: SignalConfig) -> ExitReason | None:
        """Signal-driven exit for an open position, if any."""
        signed_z = self.z * direction.sign
        # Entry is at signed_z <= -entry_z; the trade works as signed_z rises.
        if signed_z <= -config.stop_z:
            return ExitReason.STOP_Z
        if signed_z >= -config.exit_z:
            return ExitReason.TARGET
        if bars_held >= config.max_hold_bars:
            return ExitReason.TIME
        return None


def _stdev(values: List[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return math.sqrt(max(variance, 0.0))


class SignalEngine:
    """Streaming residual index and z-score.

    Windows are recomputed rather than carried as running sums: they are a few
    hundred elements at most, and recomputation avoids the floating-point drift
    that accumulates in incremental variance over a long backtest.
    """

    def __init__(self, config: SignalConfig) -> None:
        self.config = config
        self.residual_index = 0.0
        self._index_window: Deque[float] = deque(maxlen=config.z_window)
        self._return_window: Deque[float] = deque(maxlen=config.vol_ratio_window)

    def warmup_bars(self) -> int:
        """Bars of residual returns needed before the signal is usable."""
        return max(self.config.z_window, self.config.vol_ratio_window)

    def reset(self) -> None:
        self.residual_index = 0.0
        self._index_window.clear()
        self._return_window.clear()

    def update(self, residual_return: float) -> SignalState:
        """Advance one bar and return the resulting signal state."""
        if not math.isfinite(residual_return):
            residual_return = 0.0
        self.residual_index += residual_return
        self._index_window.append(self.residual_index)
        self._return_window.append(residual_return)

        cfg = self.config
        if len(self._index_window) < cfg.z_window:
            return SignalState(
                residual_index=self.residual_index,
                z=0.0,
                index_sd=0.0,
                vol_ratio=0.0,
                ready=False,
                reason="z-window warming up",
            )

        window = list(self._index_window)
        mean = sum(window) / len(window)
        index_sd = _stdev(window)
        if index_sd <= 0.0:
            return SignalState(
                residual_index=self.residual_index,
                z=0.0,
                index_sd=0.0,
                vol_ratio=0.0,
                ready=False,
                reason="residual index is flat",
            )

        z = (self.residual_index - mean) / index_sd

        # Current residual volatility against its own longer-run norm.
        returns = list(self._return_window)
        vol_ratio = 0.0
        ready = True
        reason = ""
        if len(returns) < cfg.vol_ratio_window:
            ready = False
            reason = "vol-window warming up"
        else:
            long_vol = _stdev(returns)
            short_vol = _stdev(returns[-cfg.z_window :])
            if long_vol <= 0.0:
                ready = False
                reason = "residual volatility is zero"
            else:
                vol_ratio = short_vol / long_vol

        return SignalState(
            residual_index=self.residual_index,
            z=z,
            index_sd=index_sd,
            vol_ratio=vol_ratio,
            ready=ready,
            reason=reason,
        )


def stop_distance_fraction(entry_z: float, config: SignalConfig, index_sd: float) -> float:
    """Expected adverse move from entry to the z-stop, as a fraction of price.

    ``index_sd`` is the residual index's standard deviation in log units, so
    ``delta_z * index_sd`` approximates the log move to the stop. This is an
    estimate: the rolling mean drifts while the trade is open, which is exactly
    why :class:`~goldhedge.config.RiskConfig` also carries a hard USD stop.
    """
    delta_z = config.stop_z - abs(entry_z)
    # An entry already past the stop level would imply a non-positive distance;
    # floor it at a quarter-sigma so sizing stays finite and conservative.
    delta_z = max(delta_z, 0.25)
    return max(delta_z * index_sd, 1e-9)
