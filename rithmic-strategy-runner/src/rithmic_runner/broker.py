"""Broker interface plus an in-process simulator.

The engine talks only to :class:`Broker`, so the identical strategy, bar
aggregator and risk manager run against recorded ticks in a backtest and against
a live Rithmic connection in production.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime

from .models import Fill, Instrument, OrderIntent, Side, Tick

TickHandler = Callable[[Tick], Awaitable[None]]
FillHandler = Callable[[Fill], Awaitable[None]]


class Broker(ABC):
    """Market data in, orders out."""

    on_tick: TickHandler | None = None
    on_fill: FillHandler | None = None

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def subscribe(self, instrument: Instrument) -> None: ...

    @abstractmethod
    async def submit(self, intent: OrderIntent) -> None: ...

    @abstractmethod
    async def run(self) -> None:
        """Pump events until the feed ends or :meth:`stop` is called."""

    @abstractmethod
    async def stop(self) -> None: ...

    async def disconnect(self) -> None:
        return None

    async def _emit_tick(self, tick: Tick) -> None:
        if self.on_tick is not None:
            await self.on_tick(tick)

    async def _emit_fill(self, fill: Fill) -> None:
        if self.on_fill is not None:
            await self.on_fill(fill)


class SimulatedBroker(Broker):
    """Replays a tick sequence and fills market orders on the *next* tick.

    Filling on the next tick rather than the current one is deliberate: filling
    at the price that triggered the signal is look-ahead bias, and it is the
    single easiest way to build a backtest that cannot be reproduced live.
    Slippage is applied against you, in ticks.
    """

    def __init__(
        self,
        ticks: Iterable[Tick],
        instrument: Instrument,
        slippage_ticks: float = 1.0,
    ) -> None:
        self._ticks = list(ticks)
        self.instrument = instrument
        self.slippage_ticks = slippage_ticks
        self.fills: list[Fill] = []
        self._pending: list[OrderIntent] = []
        self._stopped = False

    async def connect(self) -> None:
        return None

    async def subscribe(self, instrument: Instrument) -> None:
        return None

    async def submit(self, intent: OrderIntent) -> None:
        self._pending.append(intent)

    async def run(self) -> None:
        for tick in self._ticks:
            if self._stopped:
                break
            await self._fill_pending(tick)
            await self._emit_tick(tick)
        # Anything still working at the end of the feed fills on the last tick.
        if self._ticks and not self._stopped:
            await self._fill_pending(self._ticks[-1])

    async def stop(self) -> None:
        self._stopped = True

    async def _fill_pending(self, tick: Tick) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        for intent in pending:
            price = self._fill_price(intent.side, tick.price)
            fill = Fill(
                order_id=intent.order_id,
                symbol=intent.symbol,
                side=intent.side,
                qty=intent.qty,
                price=price,
                timestamp=tick.timestamp,
            )
            self.fills.append(fill)
            await self._emit_fill(fill)

    def _fill_price(self, side: Side, price: float) -> float:
        slip = self.slippage_ticks * self.instrument.tick_size * side.sign
        return self.instrument.round_to_tick(price + slip)


def ticks_from_rows(
    rows: Iterable[tuple[datetime, float, int]],
    instrument: Instrument,
) -> list[Tick]:
    """Build ticks from ``(timestamp, price, size)`` rows, e.g. a recorded CSV."""
    return [
        Tick(
            symbol=instrument.symbol,
            exchange=instrument.exchange,
            price=price,
            size=size,
            timestamp=ts,
        )
        for ts, price, size in rows
    ]
