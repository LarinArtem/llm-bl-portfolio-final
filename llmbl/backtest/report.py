"""Write the backtest outputs: data files, a chart and a plain-language summary."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..report.charts import growth_chart
from .engine import BacktestResult

LABELS = {"llm_views": "LLM views", "keyword_views": "Keyword views", "no_views": "No views",
          "equal_weight": "Equal weight", "benchmark": "Benchmark"}


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x * 100:.2f}%"


def _num(x: float) -> str:
    return "n/a" if x != x else f"{x:.2f}"


def write_backtest(res: BacktestResult, s: Settings, out: Path, arms_llm: dict[str, str]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    res.nav.to_csv(out / "nav.csv")
    res.metrics.to_csv(out / "metrics.csv")
    res.ic.to_csv(out / "ic.csv", index=False)
    res.turnover.to_csv(out / "turnover.csv", index=False)
    for n, w in res.weights.items():
        w.rename_axis("date").to_csv(out / f"weights_{n}.csv")
    (out / "tests.json").write_text(json.dumps(res.tests, indent=1))
    cols = [c for c in ("llm_views", "keyword_views", "no_views", "equal_weight", "benchmark") if c in res.nav]
    plot_cols = cols if len(cols) <= 4 else [c for c in cols if c != "keyword_views"]  # three colours + grey
    growth_chart(res.nav, {c: LABELS.get(c, c) for c in plot_cols}, out / "growth.png",
                 "Paper portfolios, growth of 1",
                 f"{res.tests['start']} to {res.tests['end']}. {s.data_label or 'Net of trading costs.'}")

    m = res.metrics
    table = pd.DataFrame({
        "Portfolio": [LABELS.get(i, i) for i in m.index], "Return p.a.": m.ann_return.map(_pct),
        "Volatility": m.ann_vol.map(_pct), "Sharpe": m.sharpe.map(_num), "Max drawdown": m.max_drawdown.map(_pct),
        "Tracking error": m.tracking_error.map(_pct), "Information ratio": m.info_ratio.map(_num),
        "Turnover p.a.": m.annual_turnover.map(_pct), "Total cost": m.total_cost.map(_pct)})
    L = [f"# Backtest summary: {res.tests['start']} to {res.tests['end']}"]
    if s.data_label:
        L.append(f"\n> **{s.data_label}**")
    schedule = (f"after each batch of new filings, {s.backtest.batch_days}-day window"
                if s.backtest.rebalance == "filings" else s.backtest.rebalance)
    L.append(f"\n{res.tests['decisions']} decision dates ({schedule}), trades executed "
             f"{s.backtest.trade_lag_days} day(s) later at {s.optimizer.cost_bps:.0f} bps one-way. "
             f"IC setting: {s.views.ic} ({s.views.ic_mode}).")
    for a, name in arms_llm.items():
        L.append(f"- `{a}` research model: {name}")
    L.append("\n![Growth of 1](growth.png)\n")
    head = "| " + " | ".join(table.columns) + " |\n|" + "|".join(" --- " for _ in table.columns) + "|"
    L.append(head)
    L += ["| " + " | ".join(r) + " |" for r in table.itertuples(index=False)]

    L.append("\n## Did the views add value?\n")
    for a in arms_llm:
        t = res.tests.get(f"{a}_minus_no_views")
        if not t:
            continue
        lo, hi = t["bootstrap_95ci"]
        verdict = ("the interval excludes zero" if lo == lo and (lo > 0 or hi < 0)
                   else "the interval includes zero, so this sample does not distinguish the two")
        L.append(f"- **{LABELS.get(a, a)} minus No views:** {_pct(t['annualised_difference'])} per year "
                 f"(t = {_num(t['t_stat'])}; block-bootstrap 95% interval {_pct(lo)} to {_pct(hi)}; {verdict}).")
    L.append("\n`No views` is the same optimiser, limits, costs and dates with the views switched off, so this "
             "difference isolates what the views contributed after the trading they caused. `No views` is not "
             "identical to the benchmark: the cash floor, the restricted list and the 5%/25% rule still apply to it.")
    L.append("\n## Signal quality (information coefficient)\n")
    L.append("Rank correlation between each name's score on a decision date and its beta-adjusted return afterwards.\n")
    any_ic = False
    for k, t in res.tests.items():
        if k.startswith("ic_") and isinstance(t, dict):
            any_ic = True
            L.append(f"- {k[3:-1]}-day horizon: mean IC {t['mean']:.3f} over {t['observations']} dates "
                     f"(positive on {t['share_positive'] * 100:.0f}%; t = {_num(t['t_stat_overlap_adjusted'])} "
                     f"after adjusting for overlapping windows).")
    if not any_ic:
        L.append("- Not enough history to measure.")
    L.append(f"\nThe mapping assumes IC = {s.views.ic}. If the measured IC is not reliably above zero, the views "
             "are not earning their active risk and the assumption should be lowered (or `ic_mode: calibrated` "
             "used, which shrinks toward the measured value and floors it at zero).")
    f = res.findings
    L.append("\n## Research pipeline statistics\n")
    L.append(f"- Findings that passed verification: {f['verified']}; discarded: {f['dropped']}")
    L += [f"  - {r}: {n}" for r, n in sorted(f["reasons"].items(), key=lambda x: -x[1])]
    for a, v in res.tests.get("llm_failures", {}).items():
        L.append(f"- **LLM calls failed** in `{a}` for {v['filings']} filing(s), on {v['filing_dates']} filing-date(s): "
                 "those names had no view from what failed on those dates (see Events)" if v["filing_dates"]
                 else f"- LLM calls that failed in `{a}`: none")
    skipped = {k: n for k, n in res.tests.get("no_proposal", {}).items() if n}
    if skipped:
        L.append("- Dates on which no portfolio could be optimised (held as it was): "
                 + ", ".join(f"`{k}` {n}" for k, n in skipped.items()))
    L.append("\n## Events\n")
    L += [f"- {x}" for x in res.log[:40]] or ["- None: every proposal passed compliance without relaxed limits."]
    if len(res.log) > 40:
        L.append(f"- ... and {len(res.log) - 40} more (see log.txt)")
    L.append("\n## How to read this\n")
    L.append("- The universe is the current list of names, so companies that failed or were acquired are missing "
             "(survivorship bias).\n- An LLM may have been trained on text written after these filings. Point-in-time "
             "data handling cannot remove that; `research.anonymize: true` reduces it, and only periods after the "
             "model's training cutoff are clean.\n- One backtest is one sample path; treat the interval above, not "
             "the point estimate, as the result.")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "log.txt").write_text("\n".join(res.log) + "\n")
    return out
