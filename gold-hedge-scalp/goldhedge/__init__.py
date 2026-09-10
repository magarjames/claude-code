"""Correlated-instrument hedged scalper for gold (XAUUSD).

Scalps the *residual* of gold after regressing out one or more correlated
instruments (silver, the dollar index), so the position is neutral to the common
factor and exposed only to gold-specific dislocation.

    from goldhedge import Backtester, StrategyConfig, align, generate_synthetic
    from goldhedge.metrics import format_report

    config = StrategyConfig()
    data = align(generate_synthetic(), config.symbols())
    print(format_report(Backtester(config).run(data)))
"""

from .config import (
    DEFAULT_SPECS,
    HedgeConfig,
    InstrumentSpec,
    RiskConfig,
    SessionConfig,
    SignalConfig,
    StrategyConfig,
)
from .data import AlignedData, Bar, Series, align, generate_synthetic, load_csv, write_csv
from .engine import Backtester, BacktestResult, Position, Trade
from .hedge import HedgeEstimate, HedgeModel, residual_return
from .metrics import CostAnalysis, Performance, evaluate, format_report
from .signal import Direction, ExitReason, SignalEngine, SignalState

__version__ = "0.1.0"

__all__ = [
    "AlignedData",
    "BacktestResult",
    "Backtester",
    "Bar",
    "CostAnalysis",
    "DEFAULT_SPECS",
    "Direction",
    "ExitReason",
    "HedgeConfig",
    "HedgeEstimate",
    "HedgeModel",
    "InstrumentSpec",
    "Performance",
    "Position",
    "RiskConfig",
    "Series",
    "SessionConfig",
    "SignalConfig",
    "SignalEngine",
    "SignalState",
    "StrategyConfig",
    "Trade",
    "align",
    "evaluate",
    "format_report",
    "generate_synthetic",
    "load_csv",
    "residual_return",
    "write_csv",
]
