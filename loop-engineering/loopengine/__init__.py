"""Loop-engineered quant research.

Generate a strategy, backtest it, score it on consistency (ICIR), read why it
failed, feed that back in, and repeat — then verify the survivor on data the
loop has never seen.
"""

from .backtest import BacktestResult, backtest
from .data import Panel, Splits, load_csv, split_panel, synthetic_market
from .decay import DecayProfile, analyse_decay
from .diagnose import Diagnosis, Thresholds, diagnose
from .gate import GateVerdict, out_of_sample_gate, run_gate
from .genome import Genome, Term, random_genome, refine
from .loop import LoopConfig, LoopResult, Variant, run_loop
from .report import render_console, render_html, render_json

__all__ = [
    "BacktestResult",
    "DecayProfile",
    "Diagnosis",
    "GateVerdict",
    "Genome",
    "LoopConfig",
    "LoopResult",
    "Panel",
    "Splits",
    "Term",
    "Thresholds",
    "Variant",
    "analyse_decay",
    "backtest",
    "diagnose",
    "load_csv",
    "out_of_sample_gate",
    "random_genome",
    "refine",
    "render_console",
    "render_html",
    "render_json",
    "run_gate",
    "run_loop",
    "split_panel",
    "synthetic_market",
]
__version__ = "0.1.0"
