"""Stage 6: the rebalance memo and the audit trail.

Every run writes one folder that contains everything needed to review the
proposal and to reconstruct how each number was produced (pain points P3 and
P4): the memo, the trades, the views with their evidence, every finding with
the result of each check, the compliance results and a manifest of inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .. import __version__
from ..config import Settings
from ..pipeline import Proposal
from ..research.llm import LLMClient
from ..research.prompts import PROMPT_VERSION, prompt_fingerprint
from .charts import trades_chart
from .narrative import write_narrative

STATUS_TEXT = {
    "PENDING_APPROVAL": "PENDING APPROVAL - no trade may be placed until a human approves this proposal",
    "PENDING_APPROVAL_WAIVER_REQUIRED": "PENDING APPROVAL, WAIVER REQUIRED - an IPS limit had to be relaxed; "
                                        "the PM must sign off the relaxation explicitly",
    "ESCALATE_COMPLIANCE_BREACH": "COMPLIANCE BREACH - could not be cured by re-running; escalate to the CCO",
    "NO_PROPOSAL": "NO PROPOSAL - no feasible portfolio was found; current holdings are shown unchanged",
}


def _pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "|".join(" --- " for _ in df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False))


def build_facts(p: Proposal, cost_bps: float) -> dict:
    tr = p.trades(cost_bps)
    findings = [f for r in p.research.values() for f in r.findings]
    by_id = {f.finding_id: f for f in findings}
    drivers = []
    for v in sorted(p.views, key=lambda v: -abs(v.alpha))[:3]:
        fs = sorted((by_id[i] for i in v.finding_ids if i in by_id), key=lambda f: -f.materiality)
        drivers.append({"ticker": v.ticker, "alpha": f"{v.alpha * 100:+.2f}%", "confidence": f"{v.confidence:.2f}",
                        "evidence": fs[0].summary if fs else f"{v.source} view"})
    attention = []
    fails = [c.rule for c in p.compliance if c.status != "PASS"]
    if fails:
        attention.append("compliance items not passing: " + ", ".join(fails))
    attention += p.relaxations
    inj = sum(len([x for x in r.passages.values() if x.injection]) for r in p.research.values())
    if inj:
        attention.append(f"{inj} filing passage(s) withheld from the LLM as possible prompt injection")
    if p.excluded:
        attention.append(f"{len(p.excluded)} universe name(s) excluded by the eligibility filter")
    if p.outside_holdings:
        attention.append(f"{len(p.outside_holdings)} holding(s) outside the model need a manual decision")
    if p.human_overrides:
        attention.append(f"{len(p.human_overrides)} reviewer override(s) applied")
    return {
        "as_of": p.as_of.isoformat(), "information_cutoff": p.cutoff.isoformat(), "status": p.status,
        "names_reviewed": len(p.research), "views": len(p.views),
        "findings_verified": sum(f.status == "verified" for f in findings),
        "findings_dropped": sum(f.status == "dropped" and f.drop_reason != "duplicate" for f in findings),
        "top_buys": [{"ticker": t, "trade": f"{r.trade * 100:+.2f}%"} for t, r in
                     tr[tr.trade > 1e-6].sort_values("trade", ascending=False).head(3).iterrows()],
        "top_sells": [{"ticker": t, "trade": f"{r.trade * 100:+.2f}%"} for t, r in
                      tr[tr.trade < -1e-6].sort_values("trade").head(3).iterrows()],
        "view_drivers": drivers,
        "turnover": _pct(0.5 * (tr.trade.abs().sum() + abs(p.target_cash - p.current_cash))),
        "estimated_cost": f"${tr.est_cost_usd.sum():,.0f}",
        "tracking_error_before": _pct(p.risk_before["tracking_error"]),
        "tracking_error_after": _pct(p.risk_after["tracking_error"]),
        "volatility_before": _pct(p.risk_before["volatility"]), "volatility_after": _pct(p.risk_after["volatility"]),
        "beta_after": f"{p.risk_after['beta']:.2f}",
        "compliance": "all rules pass" if not fails else "not all rules pass",
        "attention": attention,
    }


def render_memo(p: Proposal, s: Settings, narrative: str, narrative_source: str) -> str:
    tr = p.trades(s.optimizer.cost_bps)
    L: list[str] = []
    L.append(f"# Rebalance proposal - {p.as_of}")
    if s.data_label:
        L.append(f"\n> **{s.data_label}**")
    L.append(f"\n**Status: {STATUS_TEXT[p.status]}**\n")
    L.append(f"- Decision date: {p.as_of}  |  Information cutoff (filings public by): {p.cutoff}")
    L.append(f"- Run id: {p.run_id}  |  Research model: {p.meta['llm']}  |  Prompt version: {PROMPT_VERSION}")
    L.append(f"- Portfolio value (modelled sleeve): ${p.nav:,.0f}  |  Eligible names: {len(p.tickers)}")

    L.append("\n## 1. Summary\n")
    L.append(narrative)
    L.append(f"\n*Narrative: {narrative_source}. The tables below are computed directly and are authoritative.*")

    L.append("\n## 2. What needs your attention\n")
    items = [f"**{c.rule}**: {c.status} (limit {c.limit}, value {c.value})" for c in p.compliance if c.status != "PASS"]
    items += [f"Limit relaxed: {r}" for r in p.relaxations]
    items += [f"Repair applied: {r}" for r in p.repairs]
    items += [f"Reviewer override: {o}" for o in p.human_overrides]
    items += [f"Held outside the model, not part of this proposal: {t} (${v:,.0f})" for t, v in p.outside_holdings.items()]
    L += [f"- {i}" for i in items] or ["- Nothing: all compliance rules pass and no limits were relaxed."]

    L.append("\n## 3. Proposed trades\n")
    L.append("![Proposed change in weight](trades.png)\n")
    show = tr.assign(_abs=tr.trade.abs()).sort_values("_abs", ascending=False)
    rows = pd.DataFrame({
        "Ticker": show.index, "Sector": show.sector, "Action": show.action,
        "Current": show.current.map(_pct), "Proposed": show.target.map(_pct), "Benchmark": show.benchmark.map(_pct),
        "Trade": show.trade.map(lambda x: f"{x * 100:+.2f}%"),
        "Active after": show.active_after.map(lambda x: f"{x * 100:+.2f}%"),
        "Trade $": show.trade_usd.map(lambda x: f"{x:+,.0f}"), "Shares": show.shares.map(lambda x: f"{x:+,.0f}"),
    })
    if "due_to_views" in show:
        rows["Of which views"] = show.due_to_views.map(lambda x: f"{x * 100:+.2f}%").values
        rows["Main driver"] = show.driver.values
    L.append(_table(rows))
    if "due_to_views" in show:
        L.append("\n*Of which views* is this proposal minus the proposal the same optimiser makes with the views "
                 "switched off: it isolates what the LLM-derived views changed. The remainder comes from curing "
                 "limits, the restricted list and moving an inherited portfolio toward the benchmark.")
    L.append(f"\nCash: {_pct(p.current_cash)} -> {_pct(p.target_cash)}. One-way turnover "
             f"{_pct(0.5 * (tr.trade.abs().sum() + abs(p.target_cash - p.current_cash)))}; estimated trading cost "
             f"${tr.est_cost_usd.sum():,.0f} at {s.optimizer.cost_bps:.0f} bps.")

    L.append("\n## 4. Effect on portfolio risk (ex-ante, annualised)\n")
    b, a = p.risk_before, p.risk_after
    risk = pd.DataFrame([
        ("Volatility", _pct(b["volatility"]), _pct(a["volatility"])),
        ("Tracking error vs benchmark", _pct(b["tracking_error"]), _pct(a["tracking_error"])),
        ("Beta vs benchmark", f"{b['beta']:.2f}", f"{a['beta']:.2f}"),
        ("Expected excess return (model)", _pct(b["expected_excess_return"]), _pct(a["expected_excess_return"])),
        ("Active share", _pct(b["active_share"]), _pct(a["active_share"])),
        ("Top-5 concentration", _pct(b["top5_weight"]), _pct(a["top5_weight"])),
        ("Holdings", b["holdings"], a["holdings"]), ("Cash", _pct(b["cash"]), _pct(a["cash"])),
    ], columns=["Measure", "Current", "Proposed"])
    L.append(_table(risk))
    sec = pd.Series(p.sectors)
    sa = pd.DataFrame({"Current": p.current.groupby(sec).sum(), "Proposed": p.target.groupby(sec).sum(),
                       "Benchmark": p.bench.groupby(sec).sum()})
    sa["Active after"] = sa["Proposed"] - sa["Benchmark"]
    sa = sa.reset_index(names="Sector")
    for c in ("Current", "Proposed", "Benchmark"):
        sa[c] = sa[c].map(_pct)
    sa["Active after"] = sa["Active after"].map(lambda x: f"{x * 100:+.2f}%")
    L.append("\n" + _table(sa))

    L.append("\n## 5. Views entering Black-Litterman\n")
    if p.views:
        vt = pd.DataFrame([{
            "Ticker": v.ticker, "Source": v.source, "Score (z)": f"{v.z:+.2f}",
            "Alpha vs prior": f"{v.alpha * 100:+.2f}%", "Confidence": f"{v.confidence:.2f}",
            "Prior -> posterior": f"{_pct(p.pi[v.ticker])} -> {_pct(p.mu[v.ticker])}",
            "Filing age (d)": v.age_days, "Priced-in haircut": _pct(v.priced_in_haircut, 0),
            "Findings kept / dropped": f"{v.n_verified} / {v.n_dropped}"} for v in sorted(p.views, key=lambda v: -v.alpha)])
        L.append(_table(vt))
        L.append(f"\nMapping: alpha = IC ({p.meta['ic']:.3f}) x residual volatility x score x age decay x "
                 f"(1 - priced-in haircut), capped at +/-{_pct(s.views.alpha_cap, 0)}. Names with |score| below "
                 f"{s.views.z_min} carry no view. tau = {p.meta['tau']}, risk aversion = {p.meta['risk_aversion']}.")
    else:
        L.append("No views: posterior returns equal the benchmark-implied prior.")

    L.append("\n## 6. Evidence behind each view\n")
    by_id = {f.finding_id: f for r in p.research.values() for f in r.findings}
    for v in sorted(p.views, key=lambda v: -abs(v.alpha)):
        if v.source != "llm":
            continue
        L.append(f"### {v.ticker} ({v.alpha * 100:+.2f}%)\n")
        L.append(f"Source: {v.filing}  \n{v.source_url}\n")
        ranked = sorted((by_id[i] for i in v.finding_ids), key=lambda f: -f.materiality)
        for f in ranked[:3]:
            fid = f.finding_id
            L.append(f"- **{f.direction}, materiality {f.materiality}/5, {f.category.replace('_', ' ')}** "
                     f"(`{fid}`, {f.change_type}): {f.summary}")
            for ev in f.evidence:
                L.append(f"  - [{ev['passage_id']}] \"{ev['quote']}\"")
            if f.checks.get("metric"):
                L.append(f"  - XBRL check on {f.metric_claim['metric']} {f.metric_claim['direction']}: {f.checks['metric']}")
        if len(ranked) > 3:
            L.append(f"- ... and {len(ranked) - 3} more verified finding(s) in `findings.jsonl`")
        L.append("")
    if not any(v.source == "llm" for v in p.views):
        L.append("None.")

    dropped = [f for f in by_id.values() if f.status in ("dropped", "rejected_by_reviewer") and f.drop_reason != "duplicate"]
    L.append("\n## 7. Findings discarded by the checks\n")
    if dropped:
        L.append(_table(pd.DataFrame([{"Finding": f.finding_id, "Claimed": f"{f.direction}, {f.category}",
                                        "Reason": f.drop_reason} for f in dropped])))
        L.append("\nDiscarded findings had no effect on any view. Full details are in `findings.jsonl`.")
    else:
        L.append("None.")

    L.append("\n## 8. Pre-trade compliance (independent check)\n")
    L.append(_table(pd.DataFrame([{"Rule": c.rule, "Limit": c.limit, "Value": c.value, "Result": c.status}
                                  for c in p.compliance])))

    L.append("\n## 9. Exceptions and data notes\n")
    grouped: dict[str, list[str]] = {}
    for e in p.exceptions:  # "TICKER: issue" lines are grouped by issue so a common problem reads as one line
        head, sep, rest = e.partition(": ")
        if sep and head.isupper() and len(head) <= 6 and " " not in head:
            grouped.setdefault(rest, []).append(head)
        else:
            grouped.setdefault(e, [])
    L += [f"- {issue}" + (f" - {', '.join(ts)}" if ts else "") for issue, ts in grouped.items()] or ["- None."]

    L.append("\n## 10. Approval\n")
    L.append("This document is a proposal. Record a decision with:\n")
    L.append("```\npython -m llmbl approve --run <this folder> --reviewer \"<name>\" --decision approve|reject --comment \"...\"\n```")
    L.append("\nOrders are written only after an approval is recorded. Steps 1, 7, 9 and 10 of the workflow "
             "(mandate, PM review, compliance sign-off, final approval) remain human decisions.")
    return "\n".join(L) + "\n"


def write_run(p: Proposal, s: Settings, llm: LLMClient | None, out_dir: Path) -> Path:
    """Write the memo and the audit trail; returns the run folder."""
    run = out_dir / f"{p.as_of}_{p.run_id}"
    run.mkdir(parents=True, exist_ok=True)
    tr = p.trades(s.optimizer.cost_bps)
    tr.round(8).to_csv(run / "proposal.csv")
    trades_chart(tr, run / "trades.png", "Proposed change in weight by name",
                 f"Decision date {p.as_of}. Bars show proposed minus current weight.")
    facts = build_facts(p, s.optimizer.cost_bps)
    narrative, source = write_narrative(facts, llm)
    (run / "rebalance_memo.md").write_text(render_memo(p, s, narrative, source))
    with (run / "findings.jsonl").open("w") as fh:
        for r in p.research.values():
            for f in r.findings:
                fh.write(json.dumps(f.to_dict()) + "\n")
    (run / "research.json").write_text(json.dumps({t: r.to_dict() for t, r in p.research.items()}, indent=1))
    pd.DataFrame([v.to_dict() for v in p.views]).to_csv(run / "views.csv", index=False)
    if len(p.scores):
        p.scores.round(6).to_csv(run / "scores.csv")
    (run / "compliance.json").write_text(json.dumps([c.to_dict() for c in p.compliance], indent=1))
    (run / "fact_sheet.json").write_text(json.dumps(facts, indent=1))
    inputs = {}
    for label, rel in (("ips", s.ips_file), ("universe", s.universe_file), ("holdings", s.holdings_file),
                       ("overrides", s.overrides_file)):
        path = s.path(rel)
        if path and path.exists():
            inputs[label] = {"file": str(rel), "sha256": _sha(path)}
    manifest = {
        "run_id": p.run_id, "as_of": p.as_of.isoformat(), "information_cutoff": p.cutoff.isoformat(),
        "status": p.status, "package_version": __version__, "prompt_version": PROMPT_VERSION,
        "prompt_fingerprint": prompt_fingerprint(), "narrative_source": source, **p.meta,
        "inputs": inputs, "proposal_sha256": _sha(run / "proposal.csv"),
        "filings_used": {t: {"new": r.filing.accession, "prior": r.prior.accession, "url": r.filing.url}
                         for t, r in p.research.items()},
        "exceptions": p.exceptions, "relaxations": p.relaxations, "repairs": p.repairs,
        "human_overrides": p.human_overrides,
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return run
