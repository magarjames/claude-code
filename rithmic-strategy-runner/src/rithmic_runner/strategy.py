"""Strategy interface.

Strategies return a *target position*, not buy/sell orders. The engine diffs the
target against the actual position and emits whatever order closes the gap.

This matters for automation: target positions are idempotent. If a bar is
processed twice, if the runner restarts mid-session, or if a fill notification
arrives late, the strategy still expresses "I want to be long 1" rather than
"buy 1 more" -- so duplicate signals cannot compound into an oversized position.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .models import Bar


@dataclass(frozen=True, slots=True)
class StrategyContext:
    """Read-only account state handed to the strategy alongside each bar."""

    position: int
    realized_pnl: float
    unrealized_pnl: float
    avg_price: float


class Strategy(ABC):
    """Base class for strategies.

    Subclasses implement :meth:`on_bar` and return the position they want to
    hold, in contracts: positive is long, negative is short, 0 is flat.
    """

    name: str = "unnamed"

    def on_start(self) -> None:
        """Called once before the first bar."""

    @abstractmethod
    def on_bar(self, bar: Bar, ctx: StrategyContext) -> int:
        """Return the desired net position after this bar."""

    def on_stop(self) -> None:
        """Called once at shutdown."""
