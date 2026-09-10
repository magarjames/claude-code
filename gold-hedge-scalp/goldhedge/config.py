"""Configuration objects for the correlated-hedge gold scalper.

Everything the strategy needs to run is expressed here as plain dataclasses so a
configuration can be built in code, loaded from JSON, or swept over by the CLI.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Mapping


@dataclass(frozen=True)
class InstrumentSpec:
    """Contract and cost specification for one tradable symbol.

    Sizes are expressed in *units of the underlying* (troy ounces for metals,
    index points for an index CFD) rather than broker lots, so the engine can do
    arithmetic in USD notional. ``units_per_lot`` converts back at the end.
    """

    symbol: str
    units_per_lot: float
    tick_size: float
    # Full bid/ask spread quoted in price units. A round turn crosses it once.
    spread: float
    # Round-turn commission in USD per lot.
    commission_per_lot: float = 0.0
    # Expected adverse fill beyond the quote, per side, in ticks.
    slippage_ticks: float = 0.0
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 100.0

    def half_spread(self) -> float:
        return self.spread / 2.0

    def slippage(self) -> float:
        return self.slippage_ticks * self.tick_size

    def cost_per_unit_per_side(self) -> float:
        """Price-unit cost of crossing the book once, per unit of the underlying."""
        return self.half_spread() + self.slippage()

    def units_to_lots(self, units: float) -> float:
        return units / self.units_per_lot

    def round_lots(self, lots: float) -> float:
        """Snap an unconstrained lot size onto the broker's tradable grid."""
        sign = -1.0 if lots < 0 else 1.0
        magnitude = abs(lots)
        if magnitude < self.min_lot:
            return 0.0
        # Snap down to the lot grid. The epsilon matters: 0.29 / 0.01 evaluates
        # to 28.999999999999996 in binary floating point, so a bare int() would
        # silently drop an exact lot size by one step.
        steps = math.floor(magnitude / self.lot_step + 1e-9)
        stepped = min(steps * self.lot_step, self.max_lot)
        if stepped < self.min_lot:
            return 0.0
        return sign * round(stepped, 8)


# Retail spot defaults. Override these to match your broker before trusting any
# result -- costs dominate scalping P&L more than the signal does.
XAUUSD = InstrumentSpec(
    symbol="XAUUSD",
    units_per_lot=100.0,        # 100 troy oz
    tick_size=0.01,
    spread=0.25,                # ~25 points on a decent ECN feed
    commission_per_lot=7.0,
    slippage_ticks=2.0,
)

XAGUSD = InstrumentSpec(
    symbol="XAGUSD",
    units_per_lot=5000.0,       # 5000 troy oz
    tick_size=0.001,
    spread=0.025,
    commission_per_lot=7.0,
    slippage_ticks=3.0,
)

DXY = InstrumentSpec(
    symbol="DXY",
    units_per_lot=100.0,        # index CFD, $100 per index point per lot
    tick_size=0.001,
    spread=0.030,
    commission_per_lot=0.0,
    slippage_ticks=2.0,
)

DEFAULT_SPECS: Dict[str, InstrumentSpec] = {
    spec.symbol: spec for spec in (XAUUSD, XAGUSD, DXY)
}


def micro_lot_specs(
    specs: Dict[str, InstrumentSpec] | None = None,
    min_lot: float = 0.001,
) -> Dict[str, InstrumentSpec]:
    """Same instruments on a finer lot grid, as micro-lot brokers offer.

    Lot granularity is what locks a small account out of a two-legged basket, so
    this is the single change that moves the minimum viable equity the most.
    Spreads are usually a touch wider on such accounts -- adjust ``specs`` too if
    yours are.
    """
    source = specs if specs is not None else DEFAULT_SPECS
    return {
        name: replace(spec, min_lot=min_lot, lot_step=min_lot)
        for name, spec in source.items()
    }


@dataclass(frozen=True)
class HedgeConfig:
    """Rolling hedge-ratio estimation.

    The hedge ratio is a weighted least-squares regression of gold returns on the
    hedge instruments' returns. Both series are demeaned inside the window, which
    is equivalent to fitting an intercept and keeps beta at the textbook
    cov/var ratio.
    """

    # Bars used to estimate beta. Long enough to be stable, short enough to track
    # a regime change.
    lookback: int = 240
    # Exponential decay half-life in bars. ``None`` gives an equal-weighted fit.
    half_life: float | None = 60.0
    # Ridge term as a fraction of the mean hedge variance. Keeps the normal
    # equations solvable when two hedge instruments are near-collinear.
    ridge: float = 1e-4
    # Below this multiple correlation the hedge is judged uninformative and beta
    # is forced to zero -- an uncorrelated hedge only adds spread and noise.
    min_abs_corr: float = 0.35
    # Hard clamp on any single beta, in units of gold notional per hedge notional.
    max_abs_beta: float = 3.0


@dataclass(frozen=True)
class SignalConfig:
    """Mean-reversion scalp on the hedged residual.

    The tradable series is the residual index: the cumulative sum of gold returns
    with the hedge-explained component removed. Scalping that instead of raw gold
    is the whole point -- it strips out the common dollar/real-rate factor and
    leaves gold-specific dislocation.
    """

    # Bars in the rolling mean/std used to z-score the residual index.
    z_window: int = 96
    # |z| needed to open. Set wide on purpose: the hedge leg's round-trip spread
    # is several times gold's, so only large dislocations clear the cost floor.
    entry_z: float = 2.5
    # |z| at or below which an open trade is closed at target. Full reversion to
    # the mean, not a partial take -- see the cost analysis in the README.
    exit_z: float = 0.0
    # |z| beyond which the residual is judged to have broken, not reverting.
    stop_z: float = 4.0
    # Give up on a trade that has not reverted within this many bars. On 5-minute
    # bars the session flatten usually binds first; this is the backstop.
    max_hold_bars: int = 150
    # Skip entries when residual volatility is outside this band, measured as a
    # ratio to its own longer-run average. Dead tape has no reversion to capture;
    # exploding tape means the relationship is breaking.
    min_vol_ratio: float = 0.5
    max_vol_ratio: float = 2.5
    vol_ratio_window: int = 480
    # Refuse a setup whose expected move to target is not at least this multiple
    # of the basket's round-turn cost. Without it the z-score -- which is scale
    # free -- happily signals on a residual far too small to pay for two spreads.
    min_edge_ratio: float = 2.0


@dataclass(frozen=True)
class RiskConfig:
    """Position sizing and the circuit breakers around it."""

    starting_equity: float = 100_000.0
    # Fraction of equity risked between entry and the z-stop on one trade.
    risk_per_trade: float = 0.0025
    # Absolute cap on the loss of a single trade, as a multiple of the risk
    # budget. Backstops the case where the residual stop is jumped through.
    hard_stop_multiple: float = 2.0
    # Cap on gold-leg notional as a multiple of equity.
    max_gross_leverage: float = 5.0
    # Stop opening for the rest of the day after losing this fraction of the
    # equity the day started with.
    daily_loss_limit: float = 0.02
    # Flatten and stop trading entirely below this fraction of peak equity.
    max_drawdown_stop: float = 0.20
    # One position at a time keeps the hedge accounting unambiguous.
    max_concurrent_positions: int = 1


@dataclass(frozen=True)
class SessionConfig:
    """When the strategy is allowed to open new positions (UTC)."""

    # London open through the NY afternoon: where gold liquidity actually is.
    start_hour: int = 7
    end_hour: int = 20
    # Weekday numbers (Mon=0) that are tradable.
    weekdays: tuple = (0, 1, 2, 3, 4)
    # Broker rollover, when spreads widen to multiples of normal. Never open here.
    rollover_start_hour: int = 20
    rollover_end_hour: int = 22
    # Close anything still open once the bar falls outside the tradable window.
    # Carrying a hedged basket through rollover means paying a spread that can be
    # several times normal on both legs.
    flatten_outside_session: bool = True


@dataclass(frozen=True)
class StrategyConfig:
    """Complete strategy definition."""

    primary: str = "XAUUSD"
    hedges: List[str] = field(default_factory=lambda: ["XAGUSD"])
    hedge: HedgeConfig = field(default_factory=HedgeConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    specs: Dict[str, InstrumentSpec] = field(
        default_factory=lambda: dict(DEFAULT_SPECS)
    )

    def spec(self, symbol: str) -> InstrumentSpec:
        try:
            return self.specs[symbol]
        except KeyError:
            raise KeyError(
                f"no InstrumentSpec for {symbol!r}; add one to StrategyConfig.specs"
            ) from None

    def symbols(self) -> List[str]:
        return [self.primary] + list(self.hedges)

    def validate(self) -> None:
        """Reject configurations that would silently misbehave."""
        if not self.hedges:
            raise ValueError("at least one hedge instrument is required")
        if self.primary in self.hedges:
            raise ValueError("primary instrument cannot also be a hedge")
        if len(set(self.hedges)) != len(self.hedges):
            raise ValueError("duplicate hedge instruments")
        for symbol in self.symbols():
            self.spec(symbol)

        h = self.hedge
        if h.lookback < 30:
            raise ValueError("hedge.lookback must be >= 30 bars to estimate beta")
        if h.half_life is not None and h.half_life <= 0:
            raise ValueError("hedge.half_life must be positive or None")
        if h.ridge < 0:
            raise ValueError("hedge.ridge must be non-negative")
        if not 0.0 <= h.min_abs_corr < 1.0:
            raise ValueError("hedge.min_abs_corr must be in [0, 1)")
        if h.max_abs_beta <= 0:
            raise ValueError("hedge.max_abs_beta must be positive")

        s = self.signal
        if s.z_window < 10:
            raise ValueError("signal.z_window must be >= 10 bars")
        if s.entry_z <= s.exit_z:
            raise ValueError("signal.entry_z must exceed signal.exit_z")
        if s.stop_z <= s.entry_z:
            raise ValueError("signal.stop_z must exceed signal.entry_z")
        if s.max_hold_bars < 1:
            raise ValueError("signal.max_hold_bars must be >= 1")
        if not 0 <= s.min_vol_ratio < s.max_vol_ratio:
            raise ValueError("signal vol ratio band must satisfy 0 <= min < max")
        if s.min_edge_ratio < 0:
            raise ValueError("signal.min_edge_ratio must be non-negative")

        r = self.risk
        if r.starting_equity <= 0:
            raise ValueError("risk.starting_equity must be positive")
        if not 0 < r.risk_per_trade < 1:
            raise ValueError("risk.risk_per_trade must be in (0, 1)")
        if r.hard_stop_multiple < 1:
            raise ValueError("risk.hard_stop_multiple must be >= 1")
        if r.max_gross_leverage <= 0:
            raise ValueError("risk.max_gross_leverage must be positive")
        if not 0 < r.daily_loss_limit <= 1:
            raise ValueError("risk.daily_loss_limit must be in (0, 1]")
        if not 0 < r.max_drawdown_stop <= 1:
            raise ValueError("risk.max_drawdown_stop must be in (0, 1]")
        if r.max_concurrent_positions < 1:
            raise ValueError("risk.max_concurrent_positions must be >= 1")

        sess = self.session
        for hour in (
            sess.start_hour,
            sess.end_hour,
            sess.rollover_start_hour,
            sess.rollover_end_hour,
        ):
            if not 0 <= hour <= 24:
                raise ValueError("session hours must be in [0, 24]")
        if not sess.weekdays:
            raise ValueError("session.weekdays cannot be empty")

    def with_overrides(self, **overrides: Any) -> "StrategyConfig":
        """Return a copy with dotted-path overrides applied, e.g. ``signal.entry_z``."""
        nested: Dict[str, Dict[str, Any]] = {}
        top: Dict[str, Any] = {}
        for key, value in overrides.items():
            if "." in key:
                group, attr = key.split(".", 1)
                nested.setdefault(group, {})[attr] = value
            else:
                top[key] = value
        for group, attrs in nested.items():
            if not hasattr(self, group):
                raise KeyError(f"unknown config group {group!r}")
            current = getattr(self, group)
            for attr in attrs:
                if not hasattr(current, attr):
                    raise KeyError(f"unknown config key {group}.{attr}")
            top[group] = replace(current, **attrs)
        return replace(self, **top)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["specs"] = {name: asdict(spec) for name, spec in self.specs.items()}
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StrategyConfig":
        payload = dict(data)
        specs = payload.pop("specs", None)
        groups = {
            "hedge": HedgeConfig,
            "signal": SignalConfig,
            "risk": RiskConfig,
            "session": SessionConfig,
        }
        for name, factory in groups.items():
            if name in payload and isinstance(payload[name], Mapping):
                payload[name] = factory(**payload[name])
        if "session" in payload and isinstance(payload["session"], SessionConfig):
            payload["session"] = replace(
                payload["session"], weekdays=tuple(payload["session"].weekdays)
            )
        if specs is not None:
            payload["specs"] = {
                name: InstrumentSpec(**spec) if isinstance(spec, Mapping) else spec
                for name, spec in specs.items()
            }
        if "hedges" in payload:
            payload["hedges"] = list(payload["hedges"])
        config = cls(**payload)
        config.validate()
        return config
