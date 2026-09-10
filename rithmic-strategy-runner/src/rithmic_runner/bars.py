"""Tick -> time bar aggregation.

Rithmic can stream its own time bars off the history plant, but the runner builds
bars from ticks so that live trading and backtesting go through identical code.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .models import Bar, Tick


class TimeBarAggregator:
    """Aggregates ticks into fixed-width time bars aligned to the epoch.

    A bar is emitted only once a tick belonging to a *later* bucket arrives, so
    every bar handed to a strategy is closed. That matters: acting on a partially
    formed bar is the most common source of backtest/live divergence.
    """

    def __init__(self, period_seconds: int = 60) -> None:
        if period_seconds <= 0:
            raise ValueError("period_seconds must be positive")
        self.period_seconds = period_seconds
        self._bucket: datetime | None = None
        self._open = self._high = self._low = self._close = 0.0
        self._volume = 0
        self._symbol = ""
        self._exchange = ""

    def _bucket_start(self, ts: datetime) -> datetime:
        epoch_seconds = int(ts.timestamp())
        floored = epoch_seconds - (epoch_seconds % self.period_seconds)
        return datetime.fromtimestamp(floored, tz=timezone.utc)

    def add(self, tick: Tick) -> Bar | None:
        """Feed a tick. Returns the previous bar if this tick closed it."""
        bucket = self._bucket_start(tick.timestamp)
        completed: Bar | None = None

        if self._bucket is None:
            self._start(bucket, tick)
            return None

        if bucket > self._bucket:
            completed = self._close_bar()
            self._start(bucket, tick)
            return completed

        if bucket < self._bucket:
            # Out-of-order tick from a bucket we already closed: drop it rather
            # than silently corrupting a bar that a strategy has already seen.
            return None

        self._high = max(self._high, tick.price)
        self._low = min(self._low, tick.price)
        self._close = tick.price
        self._volume += tick.size
        return None

    def flush(self) -> Bar | None:
        """Close the in-progress bar, e.g. at shutdown or session end."""
        if self._bucket is None:
            return None
        bar = self._close_bar()
        self._bucket = None
        return bar

    def _start(self, bucket: datetime, tick: Tick) -> None:
        self._bucket = bucket
        self._open = self._high = self._low = self._close = tick.price
        self._volume = tick.size
        self._symbol = tick.symbol
        self._exchange = tick.exchange

    def _close_bar(self) -> Bar:
        assert self._bucket is not None
        return Bar(
            symbol=self._symbol,
            exchange=self._exchange,
            start=self._bucket,
            end=self._bucket + timedelta(seconds=self.period_seconds),
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._volume,
        )
