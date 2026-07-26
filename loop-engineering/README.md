# Loop engineering — a trading strategy research loop

Most people build a strategy the linear way: come up with an idea, backtest it
once, see a nice curve, go live, and two weeks later find out the edge was
noise. This is the other way to do it — the loop:

```
GENERATE → BACKTEST → SCORE → DIAGNOSE → REFINE ─┐
    ▲                                            │
    └──────── failure reasons feed back ─────────┘
```

Each round keeps the variants that score well and refines the ones that don't.
Then, and only then, the survivors are tested once on data the loop has never
seen. Three rules make the difference between iteration and self-deception:

| Rule | Why | Code |
| --- | --- | --- |
| Score on **ICIR**, not total return | Consistency is the thing that persists. A strategy that makes a little every week beats one that makes a lot in one week and gives it back in the next. | [`backtest.py`](loopengine/backtest.py) |
| Reject signals with **no shelf life** | If the edge is gone two days out you're paying fees to chase noise. A 50-day half-life is a traceable edge. | [`decay.py`](loopengine/decay.py) |
| Gate on **out-of-sample data** | A loop optimised on the data it was built on doesn't find better strategies faster — it finds prettier noise faster. Every extra iteration is another chance to fit the past. | [`gate.py`](loopengine/gate.py) |

## Run it

```bash
pip install -r requirements.txt
python -m loopengine run --html dashboard.html
```

That generates a synthetic universe, runs 6 generations × 16 variants, and
prints the loop console, the variant population, the decay analysis and the
out-of-sample verdict. Exit code is `0` if at least one edge was verified,
`1` if nothing survived — so it drops straight into CI or a cron job.

Useful flags:

```bash
python -m loopengine run \
  --csv prices.csv \          # your own data: date,ticker,close (long format)
  --generations 10 \
  --population 24 \
  --cost-bps 2 \              # round-trip trading cost charged on turnover
  --min-icir 0.25 \           # the consistency bar
  --min-half-life 5 \         # minimum shelf life, in days
  --html dashboard.html \     # self-contained dark dashboard
  --json run.json             # every variant, score, diagnosis and verdict
```

Or drive it from Python:

```python
from loopengine import synthetic_market, split_panel, run_loop, run_gate, LoopConfig

splits = split_panel(synthetic_market(seed=7))
result = run_loop(splits, LoopConfig(generations=8, population=20, seed=7))
verdicts = run_gate(result.survivors, splits.holdout)

print(result.best.genome.describe())      # +0.48·lowvol(60) +0.33·mom(40) …
print(verdicts[0].passed, verdicts[0].retention)
```

## The loop, step by step

**1. Generate.** A variant is a small readable recipe — a few weighted
cross-sectional features, a smoothing span that controls turnover, and a
volatility filter ([`genome.py`](loopengine/genome.py)). Keeping it readable is
what makes step 4 possible.

**2. Backtest.** The signal is turned into a dollar-neutral long/short book and
replayed with costs charged on turnover ([`strategy.py`](loopengine/strategy.py),
[`backtest.py`](loopengine/backtest.py)). Features on day *t* use data through
day *t* and are traded into day *t+1*; there is a test asserting that a future
row cannot change a past feature.

**3. Score.** The metric is **ICIR**: per day, the rank correlation between the
signal and the next day's returns (the *information coefficient*); ICIR is the
mean of the weekly ICs divided by their standard deviation. It asks how
*reliably* a strategy ranks the universe, which is a much harder question than
how much it made. ICIR is also computed per market regime — a strategy that only
works in one kind of weather is not consistent.

**4. Diagnose.** Metrics are turned into named reasons
([`diagnose.py`](loopengine/diagnose.py)): `fast_decay`, `high_turnover`,
`unstable_ic`, `low_ic`, `regime_fragile`, `drawdown` — each with a line you can
read: *"IC swings 0.041 around a mean of 0.012 — right on average, wrong week to
week."*

**5. Refine.** Each reason maps to a specific mutation
([`genome.refine`](loopengine/genome.py)): `fast_decay` stretches lookbacks and
drops structurally short-lived features, `high_turnover` doubles the smoothing,
`unstable_ic` shrinks the biggest bet, `regime_fragile` adds a slow regime-agnostic
anchor. This is the part that makes the next generation *better* rather than
merely different. Elites carry forward untouched, the middle is refined, the tail
is culled and replaced by crossovers and fresh random variants.

**6. Gate.** Survivors are replayed once on the sealed holdout. A candidate has
to clear the ICIR bar on fresh data, retain at least half its research ICIR,
keep its shelf life, and stay positive in a majority of weeks. Otherwise it is
thrown out no matter how good the research numbers looked. The number of
candidates that reach the gate is capped — each one is another lottery ticket
against the same fresh data.

## Where the data comes from

`--csv` takes a long-format file (`date,ticker,close`) and forward-fills gaps.
With no `--csv`, `synthetic_market()` builds a universe deliberately seeded with
three things:

* a **durable edge** — low-volatility names outperform, in every regime;
* a **regime-flipping edge** — momentum works, then reverses, so anything scored
  on total return gets fooled;
* a **decay trap** — a violent 1-day reversal effect that is live during the
  research window and switched off in the holdout.

The trap is the point. It is exactly the kind of signal a naive optimiser falls
in love with, and there are tests asserting that the half-life analysis rejects
it *before* the gate, and that the gate rejects it if it gets that far.

## Tests

```bash
python -m unittest discover -s tests -v
```

26 tests, ~11 seconds, numpy only. The ones worth reading are the negative
controls in `TestDecay`, `TestOutOfSampleGate` and
`TestFeatures.test_features_never_see_the_future` — a loop that never rejects
anything is the failure mode this whole design exists to prevent.

## What this is not

A backtest is not a broker. There is no order routing, no borrow/short
availability, no market impact model beyond a flat per-unit-turnover cost, and
the synthetic universe is a simulation with an edge planted in it by
construction. Point it at real data before you believe any number it prints —
and note that surviving one holdout is evidence, not proof: the honest next step
is walk-forward re-verification as new data arrives.
