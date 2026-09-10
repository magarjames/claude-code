"""Position and P&L tracking driven entirely by fills."""

from __future__ import annotations

from .models import Fill, Instrument


class Portfolio:
    """Tracks net position, average entry and realized/unrealized P&L.

    P&L is expressed in account currency using the instrument's point value.
    Position flips (e.g. +1 -> -1 on a single 2-lot fill) realize the closed
    portion and re-base the average price on the remainder.
    """

    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument
        self.position = 0
        self.avg_price = 0.0
        self.realized_pnl = 0.0
        self.last_price = 0.0

    def apply(self, fill: Fill) -> None:
        signed = fill.side.sign * fill.qty
        if signed == 0:
            return

        pos = self.position
        if pos == 0 or (pos > 0) == (signed > 0):
            # Opening or adding to the position.
            new_pos = pos + signed
            self.avg_price = (
                self.avg_price * abs(pos) + fill.price * abs(signed)
            ) / abs(new_pos)
            self.position = new_pos
        else:
            # Reducing, closing or flipping.
            closed = min(abs(signed), abs(pos))
            direction = 1 if pos > 0 else -1
            self.realized_pnl += (
                direction
                * (fill.price - self.avg_price)
                * closed
                * self.instrument.point_value
            )
            new_pos = pos + signed
            if new_pos == 0:
                self.avg_price = 0.0
            elif (new_pos > 0) != (pos > 0):
                self.avg_price = fill.price
            self.position = new_pos

        self.last_price = fill.price

    def mark(self, price: float) -> None:
        self.last_price = price

    @property
    def unrealized_pnl(self) -> float:
        if self.position == 0 or self.last_price == 0.0:
            return 0.0
        return (
            (self.last_price - self.avg_price)
            * self.position
            * self.instrument.point_value
        )

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl
