# Gold hedge scalp

A correlated-instrument hedged scalper for gold (XAUUSD), with a backtest engine
and cost analysis. Pure Python standard library — no numpy, no pandas, no install
step.

## The idea

Most of gold's minute-to-minute variance is a factor it shares with the rest of
the dollar/metals complex. A naked gold scalp is mostly a bet on that factor.

This strategy regresses gold's returns on one or more correlated instruments
(silver, the dollar index), subtracts the explained part, and scalps what's left
— the **residual**: gold-specific dislocation, with the common factor hedged out.

```
residual_return = gold_return - Σ βᵢ · hedgeᵢ_return
residual_index  = cumulative sum of residual_return
signal          = z-score of residual_index over a rolling window
```

Enter when the residual index is stretched (|z| ≥ 2.5), exit when it reverts to
its mean. Every gold position carries hedge legs sized at `-βᵢ × gold_notional`,
so the basket is neutral to the factor and exposed only to the residual.

β is re-estimated every bar by weighted least squares over a trailing window
(240 bars, 60-bar EWMA half-life by default), and **lagged one bar** so the
residual at bar *t* only uses information available at *t-1*.

## The finding that shapes everything

**A correlated hedge on gold is an execution-cost problem before it is a signal
problem.** Round-turn cost as basis points of notional, at typical retail spreads:

| Instrument | Spread | Round-turn cost |
|---|---|---|
| XAUUSD | 0.25 | **1.21 bps** |
| DXY | 0.030 | **3.27 bps** |
| XAGUSD | 0.025 | **11.07 bps** |

Silver's *relative* spread is ~9× gold's. Hedging $100k of gold with ~$50k of
silver costs several times what the gold leg costs. On the synthetic feed the
hedge leg's net P&L is consistently and heavily negative — it is a cost centre
that has to earn its keep in variance reduction alone.

That single fact drives most of the design:

- **Wide entry threshold** (`entry_z = 2.5`) — only large dislocations clear the
  cost floor.
- **Full reversion target** (`exit_z = 0.0`) — partial takes don't pay for two
  round turns.
- **Patient holds** (`max_hold_bars = 150`) — cost is paid on entry, so exiting
  early is pure loss.
- **A hard edge floor** (`min_edge_ratio = 2.0`) — a setup must expect at least
  2× its own round-turn cost in gross profit, or it is refused. The z-score is
  scale-free; without this, a textbook 2.5σ setup on a residual worth three basis
  points is a guaranteed donation to the spread.

Run `python3 -m goldhedge.cli costs` to see how sharply this binds:

```
  x costs  trades      gross      costs        net  return% cost/gross
     0.25      36      5,485       -873      4,612     4.61        16%
     0.50      36      5,580     -1,739      3,841     3.84        31%
     1.00      37      4,962     -3,673      1,289     1.29        74%
     2.00      38      4,017     -7,431     -3,414    -3.41       185%
```

Same signal throughout. Execution quality alone decides whether it makes or
loses money. **Get a quote on your real spreads before anything else.**

## Quick start

```bash
cd gold-hedge-scalp

python3 -m goldhedge.cli specs      # instrument cost table
python3 -m goldhedge.cli demo       # end-to-end run on generated data
python3 -m goldhedge.cli costs      # execution-cost sensitivity
```

Run it on your own bars:

```bash
# See the expected CSV format
python3 -m goldhedge.cli write-synthetic --out data

python3 -m goldhedge.cli backtest \
    --data XAUUSD=data/XAUUSD.csv \
    --data XAGUSD=data/XAGUSD.csv \
    --trades
```

CSVs need a header and a timestamp plus close column; `open/high/low/volume` are
optional and common spellings are recognized (`time`/`date`, `o`/`h`/`l`/`c`).
Timestamps may be ISO-8601 or epoch seconds/millis; naive ones are read as UTC.

Hedge with a basket, and override any config field:

```bash
python3 -m goldhedge.cli demo --hedge XAGUSD,DXY \
    --set signal.entry_z=3.0 --set hedge.lookback=480

python3 -m goldhedge.cli sweep \
    --param signal.entry_z=2.0,2.5,3.0 \
    --param signal.max_hold_bars=48,150
```

As a library:

```python
from goldhedge import Backtester, StrategyConfig, align, generate_synthetic
from goldhedge.metrics import format_report

config = StrategyConfig().with_overrides(**{"signal.entry_z": 2.75})
data = align(generate_synthetic(), config.symbols())
print(format_report(Backtester(config).run(data)))
```

## CFD mechanics

Spot metals at a retail broker *are* CFDs, so the engine models what that
actually implies: overnight financing, margin, and the broker's stop-out.

```bash
python3 -m goldhedge.cli financing
```

**Financing is not hedged.** This is the part that surprises people. A broker
quotes a spread around the benchmark rate — gold long −6.5%/yr, short +0.5%/yr —
so whichever way the basket points, one leg pays the borrow while the other
receives almost nothing back:

| Basket | Per night on $100k gold, β 0.5 |
|---|---|
| Long residual (long gold / short silver) | **−$17.36** (XAUUSD −18.06, XAGUSD +0.69) |
| Short residual (short gold / long silver) | **−$7.64** (XAUUSD +1.39, XAGUSD −9.03) |

Being market-neutral in *price* buys nothing in *financing*. Note the asymmetry:
short-residual baskets are less than half the carry of long-residual ones.

**Breakeven holding period: ~2.9 nights.** One round turn of spread and
commission on that basket is ~$49.60; financing is ~$17.36/night. Below three
nights the spread dominates and swap is a rounding error; beyond it, swap is the
trade's main cost.

**The default config pays zero financing**, and that is deliberate — the session
ends at 20:00 UTC and rollover is at 21:00, so nothing is carried. Widening the
session changes that:

| Scenario | Trades | Nights | Gross | Spread | Swap | Net |
|---|---|---|---|---|---|---|
| Default: flat before rollover | 56 | 0 | 8,136 | −5,003 | 0 | **2,747** |
| 24h session, holds overnight | 89 | 13 | 13,467 | −8,006 | −120 | **4,724** |

For a scalper, spread outweighs financing ~65:1. It only becomes the dominant
cost if you hold for days.

### Margin and stop-out

Margin is held on **both legs and is additive** — a silver short does not release
margin against a gold long, because they are different products. At ESMA retail
caps (gold 20:1, silver 10:1) a β-0.5 basket ties up ~10% of gold notional:

| Gross leverage | Margin level | |
|---|---|---|
| 5× (the strategy's own cap) | 2.00 | comfortable |
| 10× | 1.00 | margin call — no new positions |
| 20× | 0.50 | broker stop-out |

Two gates enforce this: an entry is refused if it would open below
`margin_call_level`, and an open position is force-closed at `stop_out_level`
via `ExitReason.STOP_OUT`, which outranks every other exit — it is not a choice.
At the default 5× cap neither ever fires; at 25× the entry gate blocks
essentially everything.

## Account size: the other hard floor

Cost is one constraint; **lot granularity is a second, and it bites small
accounts before any signal question arises.** Check before anything else:

```bash
python3 -m goldhedge.cli minsize --set risk.starting_equity=1000
```

A two-legged basket has to clear a minimum lot on *both* legs, and the hedge has
to land near `beta x gold_notional` or it is not a hedge. At standard lots
(0.01 min) and gold near 3,600/oz:

| | Standard lots | Micro lots (0.001) |
|---|---|---|
| Smallest gold position | 1 oz = $3,600 | 0.1 oz = $360 |
| Silver hedge wanted (beta 0.5) | $1,800 | $180 |
| One minimum silver lot | $2,045 | $205 |
| Hedge reachable? | **no** | **no** |
| Minimum viable equity | **$32,700** | **$3,270** |

The silver minimum lot is *larger than the hedge you need*, so the smallest gold
position cannot be hedged at all. Gold notional has to rise to roughly $41,000
before the hedge lands within 10% of its target — and carrying that at 0.25%
risk per trade needs about $32,700 of equity.

**On $1,000 the engine opens nothing** and reports `gold size below min lot`. It
refuses rather than running the gold leg naked, which is correct: an unhedged
gold position was never what was sized.

What actually makes a small account work:

- **Micro-lot account** (`--micro`) — the single biggest lever, ~10x lower floor.
- **Accept more risk per trade** — $1,000 on micro lots needs roughly **0.8%**
  per trade rather than 0.25%, because the minimum position is already ~3.8x
  equity. That is a deliberate trade, not a free one.
- **A cheaper, finer-grained hedge** — DXY quotes in smaller notional steps than
  a 5,000 oz silver lot.

## Judging a short window

One week of 5-minute bars is ~1,440 bars, and warmup alone eats 361 of them at
the shortened windows. What is left produces **4-12 trades**. That is not a
sample you can conclude anything from:

```bash
python3 -m goldhedge.cli samples --samples 40 --bars 1440 --micro \
    --set risk.starting_equity=1000 --set risk.risk_per_trade=0.008
```

40 independent one-week windows on the synthetic feed:

```
  trades per window   min 4  median 8  max 12
  return %            mean -0.25   sd 3.60
  winning windows     19/40
    p0      -8.69%
    p50     -0.27%
    p100    +5.87%
```

A single week lands anywhere in a ±3.6% band. Judge this on the distribution,
never on one week — including a week that looks great.

## Running it on real bars

This repo ships no market data and the session that built it had no network
access to fetch any. Export your own from MT5 (right-click chart -> Save As), a
TradingView export, or any broker API, then:

```bash
python3 -m goldhedge.cli backtest \
    --data XAUUSD=xau_5m.csv --data XAGUSD=xag_5m.csv --trades
```

Both symbols must cover the same period at the same bar size; alignment is an
inner join and silently drops timestamps missing from either series.

## Layout

| Module | Purpose |
|---|---|
| `config.py` | Strategy/risk/session/instrument configuration + validation |
| `data.py` | Bar loading, multi-symbol alignment, synthetic feed |
| `hedge.py` | Rolling weighted-least-squares hedge ratios, correlation gate |
| `signal.py` | Residual index, z-score, entry/exit rules |
| `costs.py` | Fills, spread/slippage/commission, sizing, margin |
| `engine.py` | Event-driven backtest, position and trade accounting |
| `metrics.py` | Performance stats, cost attribution, reporting |
| `cli.py` | Command-line interface |

Commands: `specs`, `minsize`, `financing`, `demo`, `backtest`, `costs`, `sweep`,
`samples`, `write-synthetic`.

## Risk controls

Each is enforced in the engine and covered by tests:

- **Per-trade risk** — size so a move to the z-stop costs `risk_per_trade` of equity.
- **Hard USD stop** — backstop at `hard_stop_multiple` × the risk budget, for when
  the residual stop gets jumped.
- **Gross leverage cap** on gold notional.
- **Daily loss limit** — stop opening for the rest of the day after a set drawdown
  from the day's starting equity.
- **Max drawdown stop** — flatten and halt permanently.
- **Correlation gate** — if the hedge's multiple correlation drops below
  `min_abs_corr`, β is forced to zero and no new position is opened. An open
  position exits on `HEDGE_INVALID`: once the hedge stops neutralizing, what's
  left is a naked gold position that was never sized as one.
- **Session filter** — London through NY only, with the broker rollover window
  (20:00–22:00 UTC) excluded, where spreads widen to multiples of normal.
- **Both-legs-or-nothing** — if the hedge leg rounds to zero lots, the trade is
  refused rather than run unhedged.

## Honest limitations

Read these before trusting a number this produces.

1. **The synthetic feed has the answer baked in.** `generate_synthetic` puts an
   Ornstein-Uhlenbeck mean-reverting component into gold's residual on purpose.
   A good result on it proves the pipeline works and nothing else. Real gold may
   have no such residual reversion at 5-minute horizons — that is the question
   your own data has to answer.
2. **Stops are evaluated on bar closes, not intrabar.** A move that pierces the
   stop and recovers before the close is never registered. This flatters results
   in fast markets. Bar highs/lows are carried in `AlignedData` if you want to
   extend it.
3. **Fills are modelled, not real.** Spread, slippage and commission come from
   `StrategyConfig.specs`. The defaults are plausible retail ECN numbers, not
   your broker's. Gold spreads widen hard around NFP, CPI and FOMC; a fixed
   spread does not capture that.
4. **Financing is modelled, but the rates are assumptions.** Swap is charged at
   rollover with the triple-swap convention, and the defaults are plausible retail
   numbers (gold −6.5%/+0.5% annual). Your broker's are on its contract-specs
   page and can be several points worse. `swap_points_to_annual()` converts an
   MT5 points quote.
5. **Parameters were tuned on synthetic data.** They express the cost logic above
   (wide entries, full targets, patient holds), which transfers; the specific
   numbers do not. Re-fit on your own bars, out of sample.
6. **A hedging account is not required here** — the two legs are different
   instruments, so this works on netting and FIFO accounts. But your broker must
   quote both symbols with sane spreads, and margin is required on both legs.
7. **Single position at a time.** `max_concurrent_positions` exists but the engine
   holds one basket; overlapping baskets would make the hedge accounting ambiguous.

## Tests

```bash
pip install pytest
python3 -m pytest tests/ -q     # 322 tests
```

Coverage worth knowing about:

- **No look-ahead** — perturbing all bars after a cut point must leave every trade
  that closed before it bit-identical.
- **Accounting identity** — `net = gross − spread/slippage − commission` for every
  trade, and ending equity equals starting equity plus the sum of trade P&L.
- **Hedge neutrality** — gold P&L plus hedge P&L equals notional × residual return.
- **Beta recovery** — known betas are recovered from constructed data, including
  multivariate and near-collinear cases.
- **Long/short symmetry** — every exit rule mirrors exactly.
- **CFD mechanics** — rollover night counting including triple swap and the
  weekend, financing sign conventions, margin levels, and stop-out priority.

## A note on what this is

This is research and backtesting tooling. It is not financial advice, it does not
place orders, and a backtest is not a forecast. Costs, slippage and regime change
are what separate a good equity curve on historical bars from a live account.
