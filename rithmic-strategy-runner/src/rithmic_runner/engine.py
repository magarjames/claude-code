"""The event loop that ties feed, strategy, risk and execution together."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from itertools import count

from .bars import TimeBarAggregator
from .broker import Broker
from .models import Fill, Instrument, OrderIntent, Side, Tick
from .portfolio import Portfolio
from .risk import RiskManager
from .strategy import Strategy, StrategyContext

logger = logging.getLogger(__name__)


class Engine:
    """Drives one strategy against one instrument.

    Reconciliation is the core of this class. The strategy names a target
    position; the engine compares it against ``position + in-flight quantity``
    and sends the difference. Counting in-flight quantity is what stops the
    engine from re-sending the same order on every bar while a fill is still
    travelling back from the exchange.
    """

    def __init__(
        self,
        broker: Broker,
        strategy: Strategy,
        instrument: Instrument,
        risk: RiskManager,
        bar_seconds: int = 60,
    ) -> None:
        self.broker = broker
        self.strategy = strategy
        self.instrument = instrument
        self.risk = risk
        self.portfolio = Portfolio(instrument)
        self.aggregator = TimeBarAggregator(bar_seconds)

        self._in_flight = 0
        self._order_ids = count(1)
        self._halted_logged = False

        broker.on_tick = self._on_tick
        broker.on_fill = self._on_fill

    async def run(self) -> None:
        await self.broker.connect()
        await self.broker.subscribe(self.instrument)
        self.strategy.on_start()
        try:
            await self.broker.run()
        finally:
            self.strategy.on_stop()

    async def _on_tick(self, tick: Tick) -> None:
        self.portfolio.mark(tick.price)
        bar = self.aggregator.add(tick)
        if bar is not None:
            await self._on_bar(bar)

    async def _on_bar(self, bar) -> None:
        ctx = StrategyContext(
            position=self.portfolio.position,
            realized_pnl=self.portfolio.realized_pnl,
            unrealized_pnl=self.portfolio.unrealized_pnl,
            avg_price=self.portfolio.avg_price,
        )
        target = self.strategy.on_bar(bar, ctx)
        decision = self.risk.clamp(target, self.portfolio, bar.end)

        if decision.halted and not self._halted_logged:
            logger.error("RISK HALT: %s -- flattening", decision.reason)
            self._halted_logged = True
        elif decision.reason and decision.target != target:
            logger.warning("risk adjusted target %s -> %s (%s)", target, decision.target, decision.reason)

        await self._reconcile(decision.target, bar.end, decision.reason or self.strategy.name)

    async def _reconcile(self, target: int, now: datetime, reason: str) -> None:
        delta = target - (self.portfolio.position + self._in_flight)
        if delta == 0:
            return

        if not self.risk.allow_order(now):
            logger.warning("order rate limit reached; skipping %+d", delta)
            return

        intent = OrderIntent(
            order_id=f"{self.strategy.name}-{next(self._order_ids)}",
            symbol=self.instrument.symbol,
            exchange=self.instrument.exchange,
            side=Side.for_delta(delta),
            qty=abs(delta),
            reason=reason,
        )
        self._in_flight += delta
        logger.info(
            "submit %s %d %s (position %d -> %d): %s",
            intent.side.value, intent.qty, intent.symbol,
            self.portfolio.position, target, reason,
        )
        try:
            await self.broker.submit(intent)
        except Exception:
            # The order never reached the exchange, so it is not in flight.
            self._in_flight -= delta
            logger.exception("order submission failed: %s", intent.order_id)

    async def _on_fill(self, fill: Fill) -> None:
        signed = fill.side.sign * fill.qty
        # Unwind the in-flight counter toward zero without overshooting, so a
        # partial fill leaves the remainder still counted as working.
        if self._in_flight > 0:
            self._in_flight = max(0, self._in_flight - max(signed, 0))
        elif self._in_flight < 0:
            self._in_flight = min(0, self._in_flight - min(signed, 0))

        self.portfolio.apply(fill)
        logger.info(
            "fill %s %d @ %.4f -> position %d, realized %.2f",
            fill.side.value, fill.qty, fill.price,
            self.portfolio.position, self.portfolio.realized_pnl,
        )
