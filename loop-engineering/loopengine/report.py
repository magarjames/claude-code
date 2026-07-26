"""Rendering: a console view of the run and a self-contained HTML dashboard."""

from __future__ import annotations

import html
import json
from datetime import datetime

import numpy as np

from .gate import GateVerdict
from .loop import LoopResult, Variant

STAGES = ("GENERATE", "BACKTEST", "SCORE", "DIAGNOSE", "REFINE")


# --------------------------------------------------------------------------
# console
# --------------------------------------------------------------------------


def render_console(result: LoopResult, verdicts: list[GateVerdict]) -> str:
    out: list[str] = []
    rule = "─" * 72
    out.append(rule)
    out.append("  STRATEGY LOOP   " + "  →  ".join(STAGES))
    out.append("  generate → score → seed the next round with the failures")
    out.append(rule)
    for line in result.log:
        out.append(f"  {line}")

    out.append("")
    out.append("  VARIANT POPULATION — final generation")
    out.append("  each round keeps the variants that score well and refines the rest")
    last = result.generations[-1]
    ranked = sorted(last.variants, key=lambda v: v.fitness, reverse=True)
    out.append(
        f"  {'variant':<8}{'ICIR(val)':>10}{'ICIR(train)':>12}{'half-life':>11}"
        f"{'turnover':>10}{'win wks':>9}  recipe"
    )
    for v in ranked:
        out.append(
            f"  {v.genome.name:<8}{v.validation.icir:>10.2f}{v.train.icir:>12.2f}"
            f"{v.decay.half_life:>10.0f}d{v.validation.turnover:>10.2f}"
            f"{v.validation.win_weeks:>8.0%}  {v.genome.describe()}"
        )

    out.append("")
    out.append("  DECAY ANALYSIS — a signal with no shelf life is a fee generator")
    for v in ranked[:3]:
        marks = " ".join(
            f"{h}d:{ic:+.3f}" for h, ic in zip(v.decay.horizons[:5], v.decay.ic_by_horizon[:5])
        )
        verdict = "traceable edge" if v.decay.survives else "noise floor — rejected"
        out.append(
            f"  {v.genome.name:<6} half-life {v.decay.half_life:>5.1f}d  "
            f"floor {v.decay.noise_floor:.3f}  {verdict}"
        )
        out.append(f"         IC by horizon  {marks}")

    out.append("")
    out.append("  OUT-OF-SAMPLE GATE — fresh data the loop has never seen")
    if not verdicts:
        out.append("  no candidate cleared the research gates; nothing to test")
    for verdict in verdicts:
        badge = "PASS · edge verified" if verdict.passed else "REJECTED"
        out.append(
            f"  {verdict.genome_name:<6} research ICIR {verdict.research_icir:>5.2f} → "
            f"holdout {verdict.holdout_icir:>5.2f}  ({verdict.retention:>4.0%} retained)   {badge}"
        )
        for reason in verdict.reasons:
            out.append(f"         · {reason}")

    passed = [v for v in verdicts if v.passed]
    out.append("")
    out.append(rule)
    out.append(
        f"  {len(passed)} edge verified"
        if passed
        else "  0 edges verified — the loop found nothing that survived fresh data"
    )
    out.append(rule)
    return "\n".join(out)


# --------------------------------------------------------------------------
# html dashboard
# --------------------------------------------------------------------------


def _svg_bars(values: np.ndarray, width: int = 420, height: int = 120) -> str:
    """Weekly PnL bars — green up, red down."""
    if values.size == 0:
        return ""
    scale = float(np.max(np.abs(values))) or 1.0
    bar_w = max(width / max(values.size, 1) - 2, 1.5)
    mid = height / 2
    bars = []
    for i, v in enumerate(values):
        h = abs(v) / scale * (mid - 6)
        x = i * (bar_w + 2)
        y = mid - h if v >= 0 else mid
        colour = "#34d399" if v >= 0 else "#f87171"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(h, 0.8):.1f}" fill="{colour}" rx="1"/>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" class="chart">'
        f'<line x1="0" y1="{mid}" x2="{width}" y2="{mid}" stroke="#2b3340" stroke-width="1"/>'
        + "".join(bars)
        + "</svg>"
    )


def _svg_decay(variants: list[Variant]) -> str:
    """IC vs holding horizon for the best and worst candidate, with noise floor."""
    if not variants:
        return ""
    width, height, pad = 460, 190, 26
    series = []
    palette = ["#34d399", "#f87171", "#60a5fa"]
    horizons = np.array(variants[0].decay.horizons, dtype=float)
    peak = max(
        float(np.max(np.abs(v.decay.ic_by_horizon))) for v in variants[:3]
    ) or 1.0
    floor = max(v.decay.noise_floor for v in variants[:3])
    peak = max(peak, floor * 1.2)

    def _pt(h: float, ic: float) -> tuple[float, float]:
        x = pad + (h - horizons[0]) / (horizons[-1] - horizons[0]) * (width - 2 * pad)
        y = height - pad - (ic / peak) * (height - 2 * pad)
        return x, y

    for i, v in enumerate(variants[:3]):
        pts = " ".join(
            f"{x:.1f},{y:.1f}"
            for x, y in (_pt(h, ic) for h, ic in zip(horizons, v.decay.ic_by_horizon))
        )
        series.append(
            f'<polyline points="{pts}" fill="none" stroke="{palette[i % 3]}" stroke-width="2"/>'
        )
    _, fy = _pt(horizons[0], floor)
    series.append(
        f'<line x1="{pad}" y1="{fy:.1f}" x2="{width - pad}" y2="{fy:.1f}" stroke="#d9a441" '
        'stroke-dasharray="6 5" stroke-width="1.5"/>'
        f'<text x="{pad + 4}" y="{fy - 6:.1f}" fill="#d9a441" font-size="11">noise floor</text>'
    )
    labels = "".join(
        f'<text x="{_pt(h, 0)[0]:.1f}" y="{height - 6}" fill="#6b7684" font-size="10" '
        f'text-anchor="middle">{int(h)}d</text>'
        for h in (horizons[0], horizons[len(horizons) // 2], horizons[-1])
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart tall">' + "".join(series) + labels + "</svg>"
    )


def _svg_progress(result: LoopResult) -> str:
    """Best validation ICIR per generation — is the loop actually learning?"""
    best = [g.best.validation.icir for g in result.generations]
    if len(best) < 2:
        return ""
    width, height, pad = 460, 150, 26
    lo, hi = min(best + [0.0]), max(best)
    rng = (hi - lo) or 1.0
    pts = " ".join(
        f"{pad + i / (len(best) - 1) * (width - 2 * pad):.1f},"
        f"{height - pad - (v - lo) / rng * (height - 2 * pad):.1f}"
        for i, v in enumerate(best)
    )
    dots = "".join(
        f'<circle cx="{pad + i / (len(best) - 1) * (width - 2 * pad):.1f}" '
        f'cy="{height - pad - (v - lo) / rng * (height - 2 * pad):.1f}" r="3.5" fill="#34d399"/>'
        for i, v in enumerate(best)
    )
    labels = "".join(
        f'<text x="{pad + i / (len(best) - 1) * (width - 2 * pad):.1f}" y="{height - 6}" '
        f'fill="#6b7684" font-size="10" text-anchor="middle">g{i + 1}</text>'
        for i in range(len(best))
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart tall">'
        f'<polyline points="{pts}" fill="none" stroke="#34d399" stroke-width="2"/>{dots}{labels}</svg>'
    )


_CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #0b0e13; color: #e6e9ef;
  font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", Roboto, sans-serif; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 32px 20px 72px; }
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: .3px; }
h2 { font-size: 15px; margin: 0 0 4px; letter-spacing: .4px; }
.sub { color: #8a94a6; font-size: 13px; margin: 0 0 20px; }
.card { background: #11151d; border: 1px solid #1e2531; border-radius: 12px;
  padding: 18px 20px; margin-bottom: 18px; }
.stages { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
.stage { border: 1px solid #24304a; background: #131a26; color: #9fb3d9;
  border-radius: 999px; padding: 6px 14px; font: 12px ui-monospace, Menlo, monospace;
  letter-spacing: .08em; }
.arrow { color: #3a465c; }
.loop-back { color: #34d399; font: 12px ui-monospace, monospace; margin-top: 10px; }
pre.log { background: #0a0d12; border: 1px solid #1b2330; border-radius: 10px;
  padding: 14px 16px; overflow-x: auto; font: 12px/1.7 ui-monospace, Menlo, monospace;
  color: #8fd6b4; margin: 12px 0 0; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; margin-top: 14px; }
.chip { border-radius: 10px; padding: 12px; background: #141922; border: 1px solid #222b3a; }
.chip .name { font: 11px ui-monospace, monospace; color: #6b7684; }
.chip .val { font-size: 22px; font-weight: 600; margin-top: 4px; }
.chip .rec { font: 10px ui-monospace, monospace; color: #5d6878; margin-top: 6px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.chip.elite { border-color: #1f7a52; box-shadow: inset 0 0 0 1px #1f7a5233; }
.chip.elite .val { color: #34d399; }
.chip.kept { border-color: #2a4a6b; }
.chip.kept .val { color: #7fc4ff; }
.chip.culled { border-color: #6b2a2a; opacity: .72; }
.chip.culled .val { color: #f87171; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; color: #8a94a6; font-size: 12px; margin-top: 10px; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
.panel { background: #0f141c; border: 1px solid #1c2431; border-radius: 10px; padding: 14px; }
.panel .hd { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.tag { font: 10px ui-monospace, monospace; letter-spacing: .08em; padding: 3px 8px;
  border-radius: 999px; border: 1px solid #2a3446; color: #9aa7bb; }
.metric { font-size: 26px; font-weight: 600; margin-top: 10px; }
.metric.good { color: #34d399; } .metric.bad { color: #f87171; }
.chart { width: 100%; height: 120px; margin-top: 10px; }
.chart.tall { height: 190px; }
table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
th { text-align: right; color: #6b7684; font-weight: 500; padding: 6px 8px;
  border-bottom: 1px solid #1e2531; font-size: 11px; letter-spacing: .05em; }
th:first-child, td:first-child { text-align: left; }
td { padding: 7px 8px; border-bottom: 1px solid #161d28; text-align: right; }
td.recipe { font: 11px ui-monospace, monospace; color: #8a94a6; text-align: left; }
.verdict { border-radius: 10px; padding: 16px; border: 1px solid; margin-top: 12px; }
.verdict.pass { border-color: #1f7a52; background: #0d1f18; }
.verdict.fail { border-color: #7a2f2f; background: #1d1010; }
.verdict .hd { font: 13px ui-monospace, monospace; letter-spacing: .06em; }
.verdict.pass .hd { color: #34d399; } .verdict.fail .hd { color: #f87171; }
.verdict ul { margin: 8px 0 0; padding-left: 18px; color: #b8c1d1; font-size: 13px; }
footer { color: #5d6878; font-size: 12px; margin-top: 26px; }
"""


def render_html(result: LoopResult, verdicts: list[GateVerdict], title: str = "Strategy loop") -> str:
    """Self-contained dashboard for one loop run."""
    esc = html.escape
    last = result.generations[-1]
    ranked = sorted(last.variants, key=lambda v: v.fitness, reverse=True)
    best = ranked[0]
    # The instructive contrast is not the lowest score but the lumpiest book:
    # the one that wins big and gives it back is what ICIR is built to catch.
    lumpy = min(ranked, key=lambda v: v.validation.win_weeks)
    if lumpy is best and len(ranked) > 1:
        lumpy = ranked[-1]
    passed = [v for v in verdicts if v.passed]

    stages = f'<span class="arrow">→</span>'.join(
        f'<span class="stage">{s}</span>' for s in STAGES
    )

    chips = "".join(
        f'<div class="chip {v.status if v.status in ("elite", "kept", "culled") else "kept"}">'
        f'<div class="name">{v.genome.name}</div>'
        f'<div class="val">{v.validation.icir:.2f}</div>'
        f'<div class="rec">{esc(v.genome.describe())}</div></div>'
        for v in ranked
    )

    rows = "".join(
        f"<tr><td>{v.genome.name}</td><td>{v.validation.icir:.2f}</td>"
        f"<td>{v.train.icir:.2f}</td><td>{v.overfit_gap:+.2f}</td>"
        f"<td>{v.decay.half_life:.0f}d</td><td>{v.validation.turnover:.2f}</td>"
        f"<td>{v.validation.win_weeks:.0%}</td>"
        f'<td class="recipe">{esc(v.genome.describe())}</td></tr>'
        for v in ranked
    )

    failed = [v for v in ranked if v.diagnosis.reasons][:10]
    diagnoses = "".join(
        f"<li><b>{v.genome.name}</b> — {esc(v.diagnosis.lines[0])} "
        f'<span class="tag">{esc(", ".join(v.diagnosis.reasons))}</span></li>'
        for v in failed
    ) or (
        "<li>no variant in the final generation shows a material weakness on "
        "research data — which is exactly when the out-of-sample gate matters most</li>"
    )

    verdict_blocks = "".join(
        f'<div class="verdict {"pass" if verdict.passed else "fail"}">'
        f'<div class="hd">{verdict.genome_name} · '
        f'{"EDGE VERIFIED ON FRESH DATA" if verdict.passed else "THROWN OUT"} · '
        f"research {verdict.research_icir:.2f} → holdout {verdict.holdout_icir:.2f} "
        f"({verdict.retention:.0%} retained)</div>"
        + "<ul>" + "".join(f"<li>{esc(r)}</li>" for r in verdict.reasons) + "</ul></div>"
        for verdict in verdicts
    ) or '<div class="verdict fail"><div class="hd">NO CANDIDATE REACHED THE GATE</div>'\
         '<ul><li>nothing cleared the research gates, so the holdout stays sealed</li></ul></div>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title><style>{_CSS}</style></head>
<body><div class="wrap">
<h1>{esc(title)}</h1>
<p class="sub">generate → score → read the failures → refine → repeat. Scored on ICIR
(consistency), gated on shelf life, verified on data the loop never saw.</p>

<div class="card">
  <h2>LOOP</h2>
  <div class="stages">{stages}</div>
  <div class="loop-back">↺ feedback · failure reasons seed the next generation</div>
  <pre class="log">{esc(chr(10).join(result.log))}</pre>
</div>

<div class="card">
  <h2>Variant population — generation {last.index}</h2>
  <p class="sub">Each round keeps the variants that score well and refines the ones that don't.
  The edge is in the iteration.</p>
  <div class="grid">{chips}</div>
  <div class="legend">
    <span><span class="dot" style="background:#34d399"></span>elite · carried forward</span>
    <span><span class="dot" style="background:#7fc4ff"></span>kept · refined next gen</span>
    <span><span class="dot" style="background:#f87171"></span>culled</span>
  </div>
  <table><thead><tr><th>variant</th><th>ICIR val</th><th>ICIR train</th><th>gap</th>
  <th>half-life</th><th>turnover</th><th>win weeks</th><th>recipe</th></tr></thead>
  <tbody>{rows}</tbody></table>
</div>

<div class="card">
  <h2>The scoring metric — ICIR</h2>
  <p class="sub">ICIR measures how consistently a strategy ranks the universe over time.
  A little every week beats a lot once.</p>
  <div class="cols">
    <div class="panel">
      <div class="hd"><b>{best.genome.name}</b><span class="tag">steady</span></div>
      <div class="sub">small, repeatable weekly P&amp;L</div>
      {_svg_bars(best.validation.weekly_pnl)}
      <div class="metric good">{best.validation.icir:.2f}</div>
      <div class="sub">ICIR · {best.validation.win_weeks:.0%} positive weeks ·
      total return {best.validation.total_return:+.1%}</div>
    </div>
    <div class="panel">
      <div class="hd"><b>{lumpy.genome.name}</b><span class="tag">boom / bust</span></div>
      <div class="sub">big win, then gives it back</div>
      {_svg_bars(lumpy.validation.weekly_pnl)}
      <div class="metric bad">{lumpy.validation.icir:.2f}</div>
      <div class="sub">ICIR · {lumpy.validation.win_weeks:.0%} positive weeks ·
      total return {lumpy.validation.total_return:+.1%}</div>
    </div>
  </div>
</div>

<div class="card">
  <h2>Decay analysis — shelf life</h2>
  <p class="sub">If the edge decays in two days you are paying fees to chase noise.
  If it is still there fifty days out, you have a traceable edge.</p>
  <div class="cols">
    <div class="panel">
      <div class="hd"><b>IC by holding horizon</b><span class="tag">top 3 variants</span></div>
      {_svg_decay(ranked)}
      <div class="sub">half-life {best.genome.name}: <b>{best.decay.half_life:.1f}d</b> ·
      noise floor {best.decay.noise_floor:.3f}</div>
    </div>
    <div class="panel">
      <div class="hd"><b>Is the loop learning?</b><span class="tag">best ICIR per generation</span></div>
      {_svg_progress(result)}
      <div class="sub">rising means the feedback is working, not that the search got lucky</div>
    </div>
  </div>
</div>

<div class="card">
  <h2>Diagnosis — why variants failed</h2>
  <p class="sub">These reasons are what the refiner acts on. Without them the next
  generation would be different rather than better.</p>
  <ul>{diagnoses}</ul>
</div>

<div class="card">
  <h2>Out-of-sample gate</h2>
  <p class="sub">Test survivors on data they have never seen. A loop that optimises the
  same data it was built on does not find better strategies faster — it finds prettier
  noise faster.</p>
  {verdict_blocks}
  <div class="loop-back">● {len(passed)} edge verified · fresh data
  {esc(verdicts[0].holdout.panel) if verdicts else "sealed"}</div>
</div>

<footer>Generated {datetime.now():%Y-%m-%d %H:%M} · seed {result.config.seed} ·
{result.config.generations} generations × {result.config.population} variants ·
research data only until the gate.</footer>
</div></body></html>"""


def render_json(result: LoopResult, verdicts: list[GateVerdict]) -> str:
    return json.dumps(
        {"loop": result.to_dict(), "gate": [v.to_dict() for v in verdicts]}, indent=2
    )
