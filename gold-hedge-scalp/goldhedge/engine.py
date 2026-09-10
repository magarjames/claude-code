"""Event-driven backtest for the correlated-hedge gold scalper.

Timing contract, which is where most backtests quietly cheat:

* Bar ``i``'s signal is computed from bar ``i``'s **close** and everything before it.
* The resulting order is filled at bar ``i+1``'s **open**.
* Hedge ratios are lagged one bar, so the beta used to build bar ``i``'s residual
  was estimable at bar ``i-1``.

Known limitation: stops are evaluated on bar closes, not intrabar. A move that
pierces the stop and recovers before the close is not registered here, which
flatters results in fast markets. Bar highs/lows are carried in the data for
callers who want to extend this.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

from .config import StrategyConfig
from .costs import (
    Fill,
    close_fill,
    commission_usd,
    execute,
    hedge_units,
    size_position,
)
from .data import AlignedData
from .hedge import HedgeEstimate, HedgeModel, residual_return
from .signal import Direction, ExitReason, SignalEngine, SignalState, stop_distance_fraction


@dataclass
class Leg:
    """One instrument's exposure inside an open basket."""

    symbol: str
    units: float
    entry_fill: float
    entry_mid: float

    def unrealized(self, mid: float) -> float:
        return self.units * (mid - self.entry_fill)


@dataclass
class Position:
    direction: Direction
    entry_index: int
    entry_ts: datetime
    entry_z: float
    betas: Dict[str, float]
    legs: Dict[str, Leg]
    gold_notional: float
    risk_budget: float
    hard_stop_usd: float
    commission: float
    entry_cost: float
    bars_held: int = 0

    def unrealized(self, mids: Dict[str, float]) -> float:
        """Mark-to-market at mid, before exit costs and commission."""
        return sum(leg.unrealized(mids[symbol]) for symbol, leg in self.legs.items())

    def open_pnl(self, mids: Dict[str, float]) -> float:
        """Mark-to-market including the commission already committed."""
        return self.unrealized(mids) - self.commission


@dataclass
class Trade:
    """A completed round turn across both legs."""

    direction: Direction
    entry_ts: datetime
    exit_ts: datetime
    entry_index: int
    exit_index: int
    bars_held: int
    entry_z: float
    exit_z: float
    betas: Dict[str, float]
    gold_notional: float
    leg_pnl: Dict[str, float]
    gross_pnl: float       # at mid prices, before any cost
    cost: float            # spread + slippage, both legs, both sides
    commission: float
    net_pnl: float
    equity_after: float
    exit_reason: ExitReason

    @property
    def is_win(self) -> bool:
        return self.net_pnl > 0

    @property
    def return_on_notional(self) -> float:
        if self.gold_notional == 0:
            return 0.0
        return self.net_pnl / abs(self.gold_notional)


@dataclass
class BacktestResult:
    config: StrategyConfig
    trades: List[Trade]
    equity_curve: List[Tuple[datetime, float]]
    starting_equity: float
    ending_equity: float
    bars: int
    bar_seconds: float
    blocked: Counter = field(default_factory=Counter)
    hedge_samples: List[float] = field(default_factory=list)
    residual_returns: List[float] = field(default_factory=list)
    primary_returns: List[float] = field(default_factory=list)
    halted: bool = False

    def mean_hedge_effectiveness(self) -> float:
        """Average variance reduction reported by the rolling hedge fits."""
        if not self.hedge_samples:
            return 0.0
        return sum(self.hedge_samples) / len(self.hedge_samples)

    def realized_hedge_effectiveness(self) -> float:
        """Variance reduction actually realized: 1 - var(residual)/var(gold)."""
        if len(self.residual_returns) < 2:
            return 0.0

        def variance(values: List[float]) -> float:
            n = len(values)
            mean = sum(values) / n
            return sum((v - mean) ** 2 for v in values) / (n - 1)

        primary_var = variance(self.primary_returns)
        if primary_var <= 0:
            return 0.0
        return 1.0 - variance(self.residual_returns) / primary_var


def _in_session(ts: datetime, config: StrategyConfig) -> bool:
    session = config.session
    if ts.weekday() not in session.weekdays:
        return False
    hour = ts.hour
    if session.rollover_start_hour <= hour < session.rollover_end_hour:
        return False
    if session.start_hour <= session.end_hour:
        return session.start_hour <= hour < session.end_hour
    # Window wraps past midnight (e.g. 22:00 -> 06:00).
    return hour >= session.start_hour or hour < session.end_hour


class Backtester:
    """Runs the strategy over aligned multi-symbol bars."""

    def __init__(self, config: StrategyConfig) -> None:
        config.validate()
        self.config = config
        self.hedge_model = HedgeModel(config.hedge, config.hedges)
        self.signal = SignalEngine(config.signal)

    def warmup_bars(self) -> int:
        return self.hedge_model.warmup_bars() + self.signal.warmup_bars()

    def run(self, data: AlignedData) -> BacktestResult:
        config = self.config
        primary = config.primary
        missing = [s for s in config.symbols() if s not in data.closes]
        if missing:
            raise KeyError(f"aligned data is missing: {', '.join(missing)}")

        n = len(data)
        required = self.warmup_bars() + 10
        if n < required:
            raise ValueError(
                f"need at least {required} aligned bars to warm up "
                f"(hedge lookback + z/vol windows); got {n}"
            )

        primary_returns = data.log_returns(primary)
        hedge_returns = {symbol: data.log_returns(symbol) for symbol in config.hedges}

        self.signal.reset()
        risk = config.risk
        cash = risk.starting_equity
        equity = cash
        peak_equity = cash
        halted = False
        current_day: Optional[date] = None
        day_start_equity = cash

        position: Optional[Position] = None
        # (kind, payload) decided at bar i-1's close, filled at bar i's open.
        pending: Optional[Tuple[str, object]] = None
        last_betas: Dict[str, float] = {}
        prev_estimate: Optional[HedgeEstimate] = None

        trades: List[Trade] = []
        equity_curve: List[Tuple[datetime, float]] = []
        blocked: Counter = Counter()
        hedge_samples: List[float] = []
        residual_series: List[float] = []
        primary_series: List[float] = []

        for i in range(n):
            ts = data.timestamps[i]
            mids_open = {symbol: data.open(symbol, i) for symbol in config.symbols()}
            mids_close = {symbol: data.close(symbol, i) for symbol in config.symbols()}

            # --- 1. Fill whatever last bar decided, at this bar's open ----------
            if pending is not None:
                kind, payload = pending
                pending = None
                if kind == "close" and position is not None:
                    trade, cash = self._close_position(
                        position, mids_open, i, ts, cash, payload  # type: ignore[arg-type]
                    )
                    trades.append(trade)
                    position = None
                elif kind == "open" and position is None:
                    direction, state, betas = payload  # type: ignore[misc]
                    position = self._open_position(
                        direction=direction,
                        state=state,
                        betas=betas,
                        mids=mids_open,
                        equity=equity,
                        index=i,
                        ts=ts,
                        blocked=blocked,
                    )

            # --- 2. Roll the day boundary --------------------------------------
            bar_day = ts.date()
            if current_day is None or bar_day != current_day:
                current_day = bar_day
                day_start_equity = cash + (
                    position.open_pnl(mids_close) if position else 0.0
                )

            # --- 3. Hedge ratios, lagged one bar to stay causal -----------------
            estimate = self.hedge_model.estimate(primary_returns, hedge_returns, i)
            if estimate.valid:
                hedge_samples.append(estimate.hedge_effectiveness())

            betas_for_bar = last_betas
            bar_hedge_returns = {s: hedge_returns[s][i] for s in config.hedges}
            resid = residual_return(primary_returns[i], bar_hedge_returns, betas_for_bar)
            if i > 0:
                residual_series.append(resid)
                primary_series.append(primary_returns[i])

            state = self.signal.update(resid)

            # --- 4. Mark to market ---------------------------------------------
            if position is not None:
                position.bars_held += 1
                equity = cash + position.open_pnl(mids_close)
            else:
                equity = cash
            peak_equity = max(peak_equity, equity)
            equity_curve.append((ts, equity))

            # --- 5. Decide what to do at the next open --------------------------
            in_session = _in_session(ts, config)
            drawdown_breached = equity <= peak_equity * (1.0 - risk.max_drawdown_stop)
            daily_breached = equity <= day_start_equity * (1.0 - risk.daily_loss_limit)
            if drawdown_breached:
                halted = True

            if position is not None:
                reason = self._exit_reason(
                    position=position,
                    state=state,
                    estimate=estimate,
                    mids=mids_close,
                    in_session=in_session,
                    drawdown_breached=drawdown_breached,
                    daily_breached=daily_breached,
                )
                if reason is not None:
                    if i == n - 1:
                        trade, cash = self._close_position(
                            position, mids_close, i, ts, cash, reason
                        )
                        trades.append(trade)
                        position = None
                        equity = cash
                    else:
                        pending = ("close", reason)
            elif not halted:
                direction = state.entry_direction(config.signal)
                if direction is None:
                    if state.ready:
                        blocked["no setup"] += 1
                    else:
                        blocked["warmup"] += 1
                elif not estimate.valid:
                    blocked[f"hedge invalid: {estimate.reason or 'unknown'}"] += 1
                elif not in_session:
                    blocked["out of session"] += 1
                elif daily_breached:
                    blocked["daily loss limit"] += 1
                elif i >= n - 2:
                    blocked["end of data"] += 1
                else:
                    pending = ("open", (direction, state, dict(estimate.betas)))

            # Carry forward the newest trustworthy hedge ratios.
            if estimate.valid:
                last_betas = dict(estimate.betas)

        # Anything still open at the end is closed on the final bar's close.
        if position is not None:
            ts = data.timestamps[n - 1]
            mids = {symbol: data.close(symbol, n - 1) for symbol in config.symbols()}
            trade, cash = self._close_position(
                position, mids, n - 1, ts, cash, ExitReason.END_OF_DATA
            )
            trades.append(trade)
            position = None
            equity = cash
            if equity_curve:
                equity_curve[-1] = (equity_curve[-1][0], equity)

        return BacktestResult(
            config=config,
            trades=trades,
            equity_curve=equity_curve,
            starting_equity=risk.starting_equity,
            ending_equity=equity,
            bars=n,
            bar_seconds=data.median_bar_seconds(),
            blocked=blocked,
            hedge_samples=hedge_samples,
            residual_returns=residual_series,
            primary_returns=primary_series,
            halted=halted,
        )

    # ------------------------------------------------------------------ helpers

    def _exit_reason(
        self,
        position: Position,
        state: SignalState,
        estimate: HedgeEstimate,
        mids: Dict[str, float],
        in_session: bool,
        drawdown_breached: bool,
        daily_breached: bool,
    ) -> Optional[ExitReason]:
        """Most severe applicable exit wins."""
        if drawdown_breached:
            return ExitReason.DRAWDOWN_STOP
        if daily_breached:
            return ExitReason.DAILY_LOSS
        if position.open_pnl(mids) <= -position.hard_stop_usd:
            return ExitReason.HARD_STOP
        if not estimate.valid:
            # The hedge stopped neutralizing; what is left is a naked gold
            # position that was never sized as one.
            return ExitReason.HEDGE_INVALID
        if not in_session and self.config.session.flatten_outside_session:
            return ExitReason.SESSION_CLOSE
        return state.exit_reason(position.direction, position.bars_held, self.config.signal)

    def _open_position(
        self,
        direction: Direction,
        state: SignalState,
        betas: Dict[str, float],
        mids: Dict[str, float],
        equity: float,
        index: int,
        ts: datetime,
        blocked: Counter,
    ) -> Optional[Position]:
        config = self.config
        primary = config.primary
        gold_spec = config.spec(primary)
        gold_mid = mids[primary]

        stop_fraction = stop_distance_fraction(state.z, config.signal, state.index_sd)
        sizing = size_position(equity, gold_mid, stop_fraction, config.risk, direction.sign)
        gold_fill = execute(gold_spec, sizing.gold_units, gold_mid)
        if gold_fill is None:
            blocked["gold size below min lot"] += 1
            return None

        # Size the hedge off the *filled* gold notional, not the requested one:
        # lot rounding can move it by several percent on a small account.
        filled_notional = gold_fill.units * gold_mid
        wanted = hedge_units(filled_notional, betas, mids)

        legs: Dict[str, Leg] = {
            primary: Leg(primary, gold_fill.units, gold_fill.fill_price, gold_mid)
        }
        commission = commission_usd(gold_spec, gold_fill.units)
        entry_cost = gold_fill.slippage_cost

        for symbol, units in wanted.items():
            spec = config.spec(symbol)
            hedge_fill = execute(spec, units, mids[symbol])
            if hedge_fill is None:
                # Rounding to zero lots would leave the gold leg naked. Refuse the
                # trade rather than silently running an unhedged scalp.
                blocked["hedge size below min lot"] += 1
                return None
            legs[symbol] = Leg(symbol, hedge_fill.units, hedge_fill.fill_price, mids[symbol])
            commission += commission_usd(spec, hedge_fill.units)
            entry_cost += hedge_fill.slippage_cost

        # Does the expected move actually pay for two round turns? The z-score is
        # scale free, so a textbook-looking 2.5-sigma setup on a residual worth a
        # few basis points is a guaranteed donation to the spread.
        expected_move = max(abs(state.z) - config.signal.exit_z, 0.0) * state.index_sd
        expected_gross = abs(filled_notional) * expected_move
        round_turn_cost = 2.0 * entry_cost + commission
        if expected_gross < config.signal.min_edge_ratio * round_turn_cost:
            blocked["edge below cost floor"] += 1
            return None

        return Position(
            direction=direction,
            entry_index=index,
            entry_ts=ts,
            entry_z=state.z,
            betas=dict(betas),
            legs=legs,
            gold_notional=filled_notional,
            risk_budget=sizing.risk_budget,
            hard_stop_usd=sizing.hard_stop_usd,
            commission=commission,
            entry_cost=entry_cost,
            bars_held=0,
        )

    def _close_position(
        self,
        position: Position,
        mids: Dict[str, float],
        index: int,
        ts: datetime,
        cash: float,
        reason: ExitReason,
    ) -> Tuple[Trade, float]:
        config = self.config
        leg_pnl: Dict[str, float] = {}
        gross_pnl = 0.0
        exit_cost = 0.0

        for symbol, leg in position.legs.items():
            spec = config.spec(symbol)
            mid = mids[symbol]
            fill = close_fill(spec, leg.units, mid)
            leg_pnl[symbol] = leg.units * (fill.fill_price - leg.entry_fill)
            gross_pnl += leg.units * (mid - leg.entry_mid)
            exit_cost += fill.slippage_cost

        cost = position.entry_cost + exit_cost
        net_pnl = gross_pnl - cost - position.commission
        cash += net_pnl

        trade = Trade(
            direction=position.direction,
            entry_ts=position.entry_ts,
            exit_ts=ts,
            entry_index=position.entry_index,
            exit_index=index,
            bars_held=position.bars_held,
            entry_z=position.entry_z,
            exit_z=0.0,
            betas=position.betas,
            gold_notional=position.gold_notional,
            leg_pnl=leg_pnl,
            gross_pnl=gross_pnl,
            cost=cost,
            commission=position.commission,
            net_pnl=net_pnl,
            equity_after=cash,
            exit_reason=reason,
        )
        return trade, cash
