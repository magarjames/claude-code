"""Market panels and the train / validation / holdout split.

The loop is only honest if the last slice of data is never touched until the
out-of-sample gate runs, so splitting lives here and every consumer takes a
:class:`Panel` rather than raw arrays.

``synthetic_market`` builds a universe with three deliberate properties:

* a **durable edge** (low-volatility names outperform) that pays in every regime;
* a **regime-flipping edge** (momentum works, then reverses) that only survives
  if a strategy is scored on consistency rather than total return;
* a **decay trap** — a violent 1-day reversal effect that is present in the
  research window and gone in the holdout. Fitting it looks spectacular
  in-sample, which is exactly what the half-life and out-of-sample gates exist
  to catch.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np


WARMUP = 120  # rows consumed by the longest lookback before signals are usable


@dataclass(frozen=True)
class Panel:
    """A daily price/return panel plus the regime label for each row."""

    dates: list[date]
    tickers: list[str]
    prices: np.ndarray  # (T, N)
    returns: np.ndarray  # (T, N), returns[t] is the move *into* row t
    regimes: np.ndarray  # (T,) integer regime id
    label: str = "panel"

    def __len__(self) -> int:
        return self.prices.shape[0]

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]

    def slice(self, start: int, stop: int, label: str) -> "Panel":
        """Sub-panel ``[start, stop)`` with ``WARMUP`` rows of history prepended.

        The warmup rows are needed to compute lookback features at ``start`` but
        are excluded from scoring by :attr:`score_from`.
        """
        lo = max(0, start - WARMUP)
        return Panel(
            dates=self.dates[lo:stop],
            tickers=list(self.tickers),
            prices=self.prices[lo:stop],
            returns=self.returns[lo:stop],
            regimes=self.regimes[lo:stop],
            label=label,
        )

    @property
    def score_from(self) -> int:
        """First row that may be scored (skips the warmup)."""
        return min(WARMUP, max(len(self) - 1, 0))

    def span(self) -> str:
        """The *scored* date range — warmup history is excluded on purpose.

        Sub-panels carry the preceding ``WARMUP`` rows so lookback features are
        warm on their first scored day; reporting those rows would make adjacent
        splits look like they overlap.
        """
        if not self.dates:
            return "-"
        return f"{self.dates[self.score_from]:%Y-%m-%d} → {self.dates[-1]:%Y-%m-%d}"


@dataclass(frozen=True)
class Splits:
    """Research data the loop may see, and the holdout it may not."""

    train: Panel
    validation: Panel
    holdout: Panel

    def as_dict(self) -> dict[str, Panel]:
        return {
            "train": self.train,
            "validation": self.validation,
            "holdout": self.holdout,
        }


def split_panel(
    panel: Panel, train_frac: float = 0.55, validation_frac: float = 0.25
) -> Splits:
    """Chronological split. The holdout is whatever is left at the end."""
    if not 0 < train_frac < 1 or not 0 < validation_frac < 1:
        raise ValueError("fractions must be in (0, 1)")
    if train_frac + validation_frac >= 1:
        raise ValueError("train + validation must leave room for a holdout")
    total = len(panel)
    train_end = int(total * train_frac)
    val_end = train_end + int(total * validation_frac)
    return Splits(
        train=panel.slice(0, train_end, "train"),
        validation=panel.slice(train_end, val_end, "validation"),
        holdout=panel.slice(val_end, total, "holdout"),
    )


def _business_days(start: date, count: int) -> list[date]:
    out: list[date] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def synthetic_market(
    n_days: int = 2600,
    n_assets: int = 48,
    seed: int = 7,
    start: date = date(2015, 1, 1),
    regime_length: int = 260,
    trap_ends_at: float = 0.80,
) -> Panel:
    """Generate a universe that rewards consistency and punishes noise-fitting.

    ``trap_ends_at`` is the fraction of the sample after which the 1-day
    reversal trap switches off — set just past the validation window so the
    trap is live for the whole research period and dead in the holdout.
    """
    rng = np.random.default_rng(seed)
    dates = _business_days(start, n_days)
    tickers = [f"SYN{i:03d}" for i in range(n_assets)]

    market = rng.normal(0.0002, 0.009, size=n_days)
    beta = rng.normal(1.0, 0.25, size=n_assets)
    idio_vol = rng.uniform(0.008, 0.022, size=n_assets)

    regimes = (np.arange(n_days) // regime_length) % 2
    mom_alpha = np.where(regimes == 0, 0.0012, -0.0009)  # flips with the regime
    lowvol_alpha = np.full(n_days, 0.0009)  # the durable edge
    trap_alpha = np.where(np.arange(n_days) < int(n_days * trap_ends_at), 0.0030, 0.0)

    def _z(vec: np.ndarray) -> np.ndarray:
        sd = vec.std()
        return (vec - vec.mean()) / sd if sd > 1e-12 else np.zeros_like(vec)

    returns = np.zeros((n_days, n_assets))
    for t in range(n_days):
        alpha = np.zeros(n_assets)
        if t > WARMUP:
            mom = _z(returns[t - 20 : t].sum(axis=0))
            lowvol = _z(-returns[t - 60 : t].std(axis=0))
            trap = _z(-returns[t - 1])
            alpha = (
                mom_alpha[t] * mom + lowvol_alpha[t] * lowvol + trap_alpha[t] * trap
            )
        noise = rng.normal(0.0, 1.0, size=n_assets) * idio_vol
        returns[t] = beta * market[t] + alpha + noise

    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    return Panel(
        dates=dates,
        tickers=tickers,
        prices=prices,
        returns=returns,
        regimes=regimes,
        label="synthetic",
    )


def load_csv(path: str | Path) -> Panel:
    """Load a long-format CSV with ``date,ticker,close`` columns.

    Missing (date, ticker) pairs are forward-filled; tickers that never trade in
    the first row are back-filled from their first observation.
    """
    path = Path(path)
    rows: list[tuple[str, str, float]] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"date", "ticker", "close"}
        if not required.issubset({c.lower() for c in reader.fieldnames or []}):
            raise ValueError(f"{path} must have columns: date, ticker, close")
        lookup = {c.lower(): c for c in reader.fieldnames or []}
        for row in reader:
            rows.append(
                (
                    row[lookup["date"]].strip(),
                    row[lookup["ticker"]].strip(),
                    float(row[lookup["close"]]),
                )
            )
    if not rows:
        raise ValueError(f"{path} has no data rows")

    date_strs = sorted({r[0] for r in rows})
    tickers = sorted({r[1] for r in rows})
    d_index = {d: i for i, d in enumerate(date_strs)}
    t_index = {t: i for i, t in enumerate(tickers)}

    prices = np.full((len(date_strs), len(tickers)), np.nan)
    for d, t, close in rows:
        prices[d_index[d], t_index[t]] = close

    for j in range(prices.shape[1]):
        col = prices[:, j]
        last = np.nan
        for i in range(col.shape[0]):
            if np.isnan(col[i]):
                col[i] = last
            else:
                last = col[i]
        first = next((v for v in col if not np.isnan(v)), np.nan)
        col[np.isnan(col)] = first
        prices[:, j] = col
    if np.isnan(prices).any():
        raise ValueError("could not fill all prices; check the input file")

    returns = np.zeros_like(prices)
    returns[1:] = prices[1:] / prices[:-1] - 1.0
    return Panel(
        dates=[date.fromisoformat(d) for d in date_strs],
        tickers=tickers,
        prices=prices,
        returns=returns,
        regimes=np.zeros(len(date_strs), dtype=int),
        label=path.stem,
    )
