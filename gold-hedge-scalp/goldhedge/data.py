"""Bar data: loading, multi-symbol alignment, and a synthetic feed for testing."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Mapping, Sequence

_TS_FIELDS = ("timestamp", "time", "datetime", "date", "ts")
_PRICE_FIELDS = {
    "open": ("open", "o"),
    "high": ("high", "h"),
    "low": ("low", "l"),
    "close": ("close", "c", "price", "last"),
    "volume": ("volume", "vol", "v", "tickvol", "tick_volume"),
}


@dataclass(frozen=True)
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class Series:
    """An ordered, de-duplicated bar series for one symbol."""

    symbol: str
    bars: List[Bar]

    def __len__(self) -> int:
        return len(self.bars)

    def timestamps(self) -> List[datetime]:
        return [bar.ts for bar in self.bars]


@dataclass
class AlignedData:
    """Bars for every symbol on a shared timestamp grid.

    Alignment is an inner join: only timestamps present in *every* symbol
    survive. A hedge ratio estimated across mismatched timestamps is meaningless,
    so dropping is the correct failure mode.
    """

    timestamps: List[datetime]
    opens: Dict[str, List[float]]
    highs: Dict[str, List[float]]
    lows: Dict[str, List[float]]
    closes: Dict[str, List[float]]
    symbols: List[str]

    def __len__(self) -> int:
        return len(self.timestamps)

    def close(self, symbol: str, index: int) -> float:
        return self.closes[symbol][index]

    def open(self, symbol: str, index: int) -> float:
        return self.opens[symbol][index]

    def log_returns(self, symbol: str) -> List[float]:
        """Bar-over-bar log returns, with a leading 0.0 so indices line up."""
        closes = self.closes[symbol]
        returns = [0.0]
        for i in range(1, len(closes)):
            prev, curr = closes[i - 1], closes[i]
            returns.append(math.log(curr / prev) if prev > 0 and curr > 0 else 0.0)
        return returns

    def median_bar_seconds(self) -> float:
        """Median spacing between bars, used to annualize risk statistics."""
        if len(self.timestamps) < 2:
            return 0.0
        gaps = sorted(
            (self.timestamps[i] - self.timestamps[i - 1]).total_seconds()
            for i in range(1, len(self.timestamps))
        )
        return gaps[len(gaps) // 2]


def _parse_timestamp(raw: str) -> datetime:
    text = raw.strip()
    if not text:
        raise ValueError("empty timestamp")
    # Epoch seconds or milliseconds.
    if text.replace(".", "", 1).isdigit() and ":" not in text and "-" not in text:
        value = float(text)
        if value > 1e11:  # milliseconds
            value /= 1000.0
        return datetime.fromtimestamp(value, tz=timezone.utc)
    normalized = text.replace("/", "-")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y%m%d %H:%M:%S"):
            try:
                parsed = datetime.strptime(normalized, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"unrecognized timestamp format: {raw!r}") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _resolve_column(header: Sequence[str], candidates: Iterable[str]) -> str | None:
    lowered = {name.strip().lower(): name for name in header}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def load_csv(path: str, symbol: str) -> Series:
    """Load OHLC bars from a CSV with a header row.

    Recognizes common column spellings (``timestamp``/``time``/``date``,
    ``open``/``o``, ...). Missing OHL columns fall back to the close, which is
    what tick-derived or close-only exports usually need.
    """
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV has no header row")
        ts_col = _resolve_column(reader.fieldnames, _TS_FIELDS)
        if ts_col is None:
            raise ValueError(
                f"{path}: no timestamp column found (looked for {list(_TS_FIELDS)})"
            )
        close_col = _resolve_column(reader.fieldnames, _PRICE_FIELDS["close"])
        if close_col is None:
            raise ValueError(f"{path}: no close/price column found")
        cols = {
            key: _resolve_column(reader.fieldnames, names)
            for key, names in _PRICE_FIELDS.items()
        }

        bars: List[Bar] = []
        for lineno, row in enumerate(reader, start=2):
            raw_ts = row.get(ts_col)
            raw_close = row.get(close_col)
            if raw_ts is None or raw_close in (None, ""):
                continue
            try:
                ts = _parse_timestamp(raw_ts)
                close = float(raw_close)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from None
            if not math.isfinite(close) or close <= 0:
                continue

            def pick(key: str, default: float) -> float:
                col = cols[key]
                if col is None:
                    return default
                raw = row.get(col)
                if raw in (None, ""):
                    return default
                try:
                    value = float(raw)
                except ValueError:
                    return default
                return value if math.isfinite(value) and value > 0 else default

            bars.append(
                Bar(
                    ts=ts,
                    open=pick("open", close),
                    high=pick("high", close),
                    low=pick("low", close),
                    close=close,
                    volume=max(pick("volume", 0.0), 0.0),
                )
            )

    return normalize_series(Series(symbol=symbol, bars=bars))


def normalize_series(series: Series) -> Series:
    """Sort by time and drop duplicate timestamps, keeping the last occurrence."""
    deduped: Dict[datetime, Bar] = {}
    for bar in series.bars:
        deduped[bar.ts] = bar
    ordered = [deduped[ts] for ts in sorted(deduped)]
    return Series(symbol=series.symbol, bars=ordered)


def align(series_map: Mapping[str, Series], symbols: Sequence[str]) -> AlignedData:
    """Inner-join bar series onto a common timestamp grid."""
    missing = [symbol for symbol in symbols if symbol not in series_map]
    if missing:
        raise KeyError(f"no data supplied for: {', '.join(missing)}")

    indexed = {
        symbol: {bar.ts: bar for bar in normalize_series(series_map[symbol]).bars}
        for symbol in symbols
    }
    common: set | None = None
    for symbol in symbols:
        stamps = set(indexed[symbol])
        common = stamps if common is None else (common & stamps)
    timestamps = sorted(common or set())
    if not timestamps:
        raise ValueError(
            "no overlapping timestamps across symbols; check timezones and bar sizes"
        )

    opens: Dict[str, List[float]] = {}
    highs: Dict[str, List[float]] = {}
    lows: Dict[str, List[float]] = {}
    closes: Dict[str, List[float]] = {}
    for symbol in symbols:
        by_ts = indexed[symbol]
        opens[symbol] = [by_ts[ts].open for ts in timestamps]
        highs[symbol] = [by_ts[ts].high for ts in timestamps]
        lows[symbol] = [by_ts[ts].low for ts in timestamps]
        closes[symbol] = [by_ts[ts].close for ts in timestamps]

    return AlignedData(
        timestamps=timestamps,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        symbols=list(symbols),
    )


def generate_synthetic(
    n_bars: int = 6000,
    bar_minutes: int = 5,
    seed: int = 7,
    start: datetime | None = None,
    common_vol: float = 0.0009,
    gold_loading: float = 1.0,
    silver_loading: float = 1.6,
    gold_idio_vol: float = 0.00035,
    silver_idio_vol: float = 0.0006,
    reversion_half_life: float = 40.0,
    gold_start: float = 2400.0,
    silver_start: float = 28.0,
    include_dxy: bool = True,
    dxy_loading: float = -0.35,
    dxy_idio_vol: float = 0.00025,
    dxy_start: float = 104.0,
) -> Dict[str, Series]:
    """Build a correlated XAUUSD/XAGUSD feed with a mean-reverting gold residual.

    All symbols load on a shared random-walk factor (stand-in for the dollar),
    so they co-move the way metals actually do; DXY loads negatively, as it
    should. Gold additionally carries an Ornstein-Uhlenbeck idiosyncratic
    component -- the dislocation this strategy is built to harvest.

    This exists to exercise the plumbing end to end, **not** to validate edge:
    the reversion the strategy finds here was put there on purpose. Treat a good
    result on synthetic data as evidence the code works, nothing more.
    """
    if n_bars < 2:
        raise ValueError("n_bars must be >= 2")
    if reversion_half_life <= 0:
        raise ValueError("reversion_half_life must be positive")

    rng = random.Random(seed)
    if start is None:
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    # Land on a Monday so the weekday filter sees a normal week.
    start -= timedelta(days=start.weekday())

    phi = 0.5 ** (1.0 / reversion_half_life)
    # Scale OU noise so the stationary sd stays near gold_idio_vol * 12 in log
    # terms -- large enough to clear costs, small enough to look like gold.
    ou_sigma = gold_idio_vol * 12.0 * math.sqrt(1.0 - phi * phi)

    factor = 0.0
    ou = 0.0
    silver_idio = 0.0
    dxy_idio = 0.0

    gold_bars: List[Bar] = []
    silver_bars: List[Bar] = []
    dxy_bars: List[Bar] = []
    ts = start
    step = timedelta(minutes=bar_minutes)
    prev_gold: float | None = None
    prev_silver: float | None = None
    prev_dxy: float | None = None

    for _ in range(n_bars):
        while ts.weekday() >= 5:  # skip the weekend gap
            ts += step

        factor += rng.gauss(0.0, common_vol)
        ou = phi * ou + rng.gauss(0.0, ou_sigma)
        silver_idio += rng.gauss(0.0, silver_idio_vol)
        dxy_idio += rng.gauss(0.0, dxy_idio_vol)

        gold_close = gold_start * math.exp(gold_loading * factor + ou)
        silver_close = silver_start * math.exp(silver_loading * factor + silver_idio)
        dxy_close = dxy_start * math.exp(dxy_loading * factor + dxy_idio)

        def make_bar(close: float, prev: float | None, wiggle: float) -> Bar:
            open_ = prev if prev is not None else close
            noise = abs(rng.gauss(0.0, wiggle)) * close
            high = max(open_, close) + noise
            low = min(open_, close) - noise
            return Bar(ts=ts, open=open_, high=high, low=max(low, 1e-9), close=close,
                       volume=float(rng.randint(50, 500)))

        gold_bars.append(make_bar(gold_close, prev_gold, gold_idio_vol))
        silver_bars.append(make_bar(silver_close, prev_silver, silver_idio_vol))
        prev_gold, prev_silver = gold_close, silver_close
        if include_dxy:
            dxy_bars.append(make_bar(dxy_close, prev_dxy, dxy_idio_vol))
            prev_dxy = dxy_close
        ts += step

    series = {
        "XAUUSD": Series("XAUUSD", gold_bars),
        "XAGUSD": Series("XAGUSD", silver_bars),
    }
    if include_dxy:
        series["DXY"] = Series("DXY", dxy_bars)
    return series


def write_csv(series: Series, path: str) -> None:
    """Write a series back out in the format :func:`load_csv` reads."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for bar in series.bars:
            writer.writerow(
                [
                    bar.ts.isoformat(),
                    f"{bar.open:.6f}",
                    f"{bar.high:.6f}",
                    f"{bar.low:.6f}",
                    f"{bar.close:.6f}",
                    f"{bar.volume:.0f}",
                ]
            )
