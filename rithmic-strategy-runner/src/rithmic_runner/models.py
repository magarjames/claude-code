"""Core value types shared by the feed, strategy, risk and execution layers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @classmethod
    def for_delta(cls, delta: int) -> "Side":
        return cls.BUY if delta > 0 else cls.SELL


@dataclass(frozen=True, slots=True)
class Instrument:
    """A tradable contract plus the multipliers needed to value it."""

    symbol: str
    exchange: str
    tick_size: float = 0.25
    point_value: float = 50.0

    def round_to_tick(self, price: float) -> float:
        return round(price / self.tick_size) * self.tick_size


@dataclass(frozen=True, slots=True)
class Tick:
    symbol: str
    exchange: str
    price: float
    size: int
    timestamp: datetime


@dataclass(frozen=True, slots=True)
class Bar:
    symbol: str
    exchange: str
    start: datetime
    end: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """A market order the engine wants filled to reach its target position."""

    order_id: str
    symbol: str
    exchange: str
    side: Side
    qty: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Fill:
    order_id: str
    symbol: str
    side: Side
    qty: int
    price: float
    timestamp: datetime
