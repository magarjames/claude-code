"""Pre-trade risk controls.

The strategy proposes a target position; the risk manager disposes. Every order
the engine sends has passed through :meth:`RiskManager.clamp`, so a strategy bug
cannot bypass position or loss limits.

Once a hard limit trips the runner *halts*: the target is forced to flat and
stays there for the rest of the session. Re-entering after a daily-loss stop is
a decision for a human, not for the loop that just lost the money.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from .portfolio import Portfolio


@dataclass(slots=True)
class RiskLimits:
    max_position: int = 1
    """Maximum absolute net position, in contracts."""

    max_daily_loss: float = 500.0
    """Total P&L (realized + unrealized) at which the runner halts and flattens."""

    max_orders_per_minute: int = 10
    """Throttle on order submissions; a strategy that flip-flops gets muzzled."""

    session_start: time | None = None
    session_end: time | None = None
    """Optional trading window, evaluated in the timestamps' own timezone."""

    flatten_before_close: timedelta = timedelta(minutes=5)
    """Force flat this long before ``session_end``."""

    kill_switch_file: Path | None = None
    """If this file exists, halt and flatten. A ``touch`` from anywhere stops it."""


@dataclass(slots=True)
class RiskDecision:
    target: int
    halted: bool = False
    reason: str | None = None


class RiskManager:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.halted = False
        self.halt_reason: str | None = None
        self._order_times: list[datetime] = []

    def clamp(self, target: int, portfolio: Portfolio, now: datetime) -> RiskDecision:
        """Return the target position the engine is actually allowed to hold."""
        if self.halted:
            return RiskDecision(0, halted=True, reason=self.halt_reason)

        if (reason := self._halt_reason(portfolio, now)) is not None:
            self.halted = True
            self.halt_reason = reason
            return RiskDecision(0, halted=True, reason=reason)

        if not self._within_session(now):
            return RiskDecision(0, reason="outside trading session")

        limit = abs(self.limits.max_position)
        if abs(target) > limit:
            clamped = limit if target > 0 else -limit
            return RiskDecision(clamped, reason=f"position clamped to {limit}")

        return RiskDecision(target)

    def allow_order(self, now: datetime) -> bool:
        """Rate-limit order submissions. Call once per order actually sent."""
        cutoff = now - timedelta(minutes=1)
        self._order_times = [t for t in self._order_times if t > cutoff]
        if len(self._order_times) >= self.limits.max_orders_per_minute:
            return False
        self._order_times.append(now)
        return True

    def _halt_reason(self, portfolio: Portfolio, now: datetime) -> str | None:
        ks = self.limits.kill_switch_file
        if ks is not None and ks.exists():
            return f"kill switch present at {ks}"

        if portfolio.total_pnl <= -abs(self.limits.max_daily_loss):
            return (
                f"daily loss limit hit: {portfolio.total_pnl:.2f} "
                f"<= -{abs(self.limits.max_daily_loss):.2f}"
            )

        return None

    def _within_session(self, now: datetime) -> bool:
        start, end = self.limits.session_start, self.limits.session_end
        if start is None or end is None:
            return True

        hard_stop = (
            datetime.combine(now.date(), end, tzinfo=now.tzinfo)
            - self.limits.flatten_before_close
        )
        session_open = datetime.combine(now.date(), start, tzinfo=now.tzinfo)

        if session_open <= hard_stop:
            return session_open <= now < hard_stop
        # Session wraps midnight (e.g. 18:00 -> 16:00 next day).
        return now >= session_open or now < hard_stop
