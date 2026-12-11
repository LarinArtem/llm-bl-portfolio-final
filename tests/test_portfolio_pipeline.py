"""Stages 5-7: optimiser, independent compliance, end-to-end pipeline,
look-ahead protection, approval gate and backtest accounting."""
from __future__ import annotations

import json
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest

from llmbl.approval import ApprovalError, record_decision
from llmbl.backtest.engine import batch_close, filing_batch_dates, run_backtest, usable_day
from llmbl.cli import _llm, _setup, run_once
from llmbl.config import IPS, BacktestCfg, OptCfg, load_settings
from llmbl.pipeline import Pipeline
from llmbl.portfolio import compliance
from llmbl.portfolio.optimizer import OptProblem, optimize
from llmbl.risk import cap_weights
from llmbl.views.mapping import raw_scores


def _problem(n=24, seed=1, w0=None, tilt=0.0, cap=0.05):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, 3)) * 0.12
    cov = f @ f.T + np.diag(rng.uniform(0.03, 0.08, n))
    bench = cap_weights(pd.Series(rng.uniform(1, 10, n)), cap).values
    mu = 2.5 * cov @ bench + tilt * rng.normal(size=n)
    tickers = [f"T{i:02d}" for i in range(n)]
    sectors = [f"S{i % 5}" for i in range(n)]
    w0 = bench * 0.99 if w0 is None else w0
    return OptProblem(tickers, sectors, mu, cov * 1.05, cov, bench, w0, 1 - w0.sum(), 2.5)


def _check(p, res, ips, waived=()):
    return compliance.check(res.weights, res.cash, pd.Series(p.w0, index=p.tickers), p.cash0,
                            pd.Series(p.bench, index=p.tickers), dict(zip(p.tickers, p.sectors)), p.cov, ips, waived)


def test_no_views_means_no_trades():
    ips = IPS(diversified_fund_rule=False)
    p = _problem()
    res = optimize(p, ips, OptCfg())
    assert np.abs(res.weights.values - p.w0).sum() < 1e-6, "prior returns + holding the benchmark = nothing to do"
    assert compliance.summarize(_check(p, res, ips)) == "PASS"


@pytest.mark.parametrize("seed", range(6))
def test_optimiser_output_passes_the_independent_check(seed):
    ips = IPS(restricted=["T03"])
    p = _problem(seed=seed, tilt=0.03)
    res = optimize(p, ips, OptCfg())
    checks = _check(p, res, ips)
    assert compliance.summarize(checks) == "PASS", [c for c in checks if c.status != "PASS"]
    assert res.weights["T03"] == 0.0
    assert np.abs(res.weights.values - p.w0).sum() > 0.02, "views move the portfolio"


def test_5_25_rule_is_repaired():
    ips = IPS(max_weight=0.09, max_active_weight=0.04, max_sector_active=0.12, max_turnover=1.0)
    p = _problem(tilt=0.05, seed=3, cap=0.07)
    assert p.bench[p.bench > 0.05].sum() > 0.25, "the benchmark itself would breach the rule"
    res = optimize(p, ips, OptCfg())
    w = res.weights.values
    assert w[w > 0.05 + 1e-6].sum() <= 0.25 + 1e-6 and res.repairs
    assert compliance.summarize(_check(p, res, ips)) == "PASS"


def test_unachievable_repair_is_escalated_not_hidden():
    ips = IPS(max_weight=0.09, max_active_weight=0.015, max_turnover=1.0)  # band too tight to leave a 7% benchmark name
    p = _problem(tilt=0.05, seed=3, cap=0.07)
    res = optimize(p, ips, OptCfg())
    assert "NOT ACHIEVABLE" in res.repairs[-1]
    failed = {c.rule for c in _check(p, res, ips) if c.status == "FAIL"}
    assert failed == {"diversification_5_25"}


def test_infeasible_turnover_is_relaxed_and_needs_a_waiver():
    ips = IPS(max_turnover=0.02, diversified_fund_rule=False)
    n = 24
    w0 = np.zeros(n)
    w0[:4] = 0.24  # four 24% positions: far outside every limit
    p = _problem(w0=w0)
    res = optimize(p, ips, OptCfg())
    assert res.relax_level >= 1 and res.relaxations
    strict = compliance.summarize(_check(p, res, ips))
    waived = compliance.summarize(_check(p, res, ips, waived=("turnover",)))
    assert strict == "FAIL" and waived == "WAIVER_REQUIRED"


def test_compliance_catches_each_breach():
    ips = IPS(restricted=["T01"])
    p = _problem()
    base = pd.Series(p.bench * 0.99, index=p.tickers)

    def failed(w, cash=None):
        cash = 1 - w.sum() if cash is None else cash
        res = compliance.check(w, cash, base, 0.01, pd.Series(p.bench, index=p.tickers),
                               dict(zip(p.tickers, p.sectors)), p.cov, ips)
        return {c.rule for c in res if c.status == "FAIL"}

    assert "restricted_list" in failed(base)                      # T01 is held
    w = base.copy(); w["T01"] = 0.0; w["T00"] += 0.15
    assert {"single_name_limit", "active_weight_limit", "tracking_error"} <= failed(w)
    w = base.copy(); w["T01"] = 0.0; w.iloc[2:] *= 0.5
    assert {"cash_band", "turnover"} <= failed(w)
    w = base.copy(); w["T01"] = 0.0; w["T05"] = -0.01
    assert "long_only" in failed(w)
    assert "fully_allocated" in failed(base, cash=0.2)
    conc = pd.Series(0.0, index=p.tickers); conc.iloc[:11] = 0.09
    assert {"min_holdings", "diversification_5_25"} <= failed(conc)


# ------------------------------------------------------------------ end to end
def test_pipeline_end_to_end_and_audit_trail(env):
    prop, run = run_once(env["s"], env["ips"], env["universe"], env["store"], env["last_day"], env["llm"])
    assert prop.status == "PENDING_APPROVAL" and len(prop.views) >= 3
    assert abs(prop.target.sum() + prop.target_cash - 1) < 1e-6
    assert all(c.status == "PASS" for c in prop.compliance)
    assert prop.target[env["ips"].restricted[0]] == 0.0
    for name in ("rebalance_memo.md", "proposal.csv", "findings.jsonl", "views.csv", "compliance.json",
                 "manifest.json", "research.json", "trades.png"):
        assert (run / name).exists(), name
    # traceability (P3): every view -> verified findings -> filing + quote that is really in the filing text
    by_id = {f.finding_id: f for r in prop.research.values() for f in r.findings}
    for v in prop.views:
        assert v.finding_ids and v.source_url.startswith("https://www.sec.gov/Archives/edgar/data/")
        for fid in v.finding_ids:
            f = by_id[fid]
            res = prop.research[f.ticker]
            assert f.status == "verified" and res.filing.filing_date <= prop.cutoff
            sec = env["store"].sections(res.filing), env["store"].sections(res.prior)
            text = " ".join(" ".join(s.values()) for s in sec)
            assert f.evidence[0]["quote"][:60] in text
    manifest = json.loads((run / "manifest.json").read_text())
    assert set(manifest["inputs"]) >= {"ips", "universe", "holdings"} and manifest["information_cutoff"]
    # the planted injection in the newest filing of one company was withheld and reported
    inj = [t for t, r in prop.research.items() if any(p.injection for p in r.passages.values())]
    assert len(inj) == 1 and "possible prompt injection" in (run / "rebalance_memo.md").read_text()
    r = prop.research[inj[0]]
    assert not set(r.sent_ids) & {p.pid for p in r.passages.values() if p.injection}


def test_scores_recover_the_planted_news(env):
    """Text -> findings -> score reproduces the news that was written into the filings."""
    pipe, store = env["pipe"], env["store"]
    truth = pd.read_csv(env["path"] / "data" / "synthetic_truth.csv")
    rows = []
    for d in pd.date_range("2024-03-31", env["last_day"], freq="QE"):
        ts = store.adj.loc[:d].index[-1]
        res, _ = pipe.research(store.tickers, ts.date(), pipe.cutoff(ts))
        sc = raw_scores(res)
        for t, r in res.items():
            news = truth[(truth.ticker == t) & (truth.filing_date == r.filing.filing_date.isoformat())].news.iloc[0]
            rows.append((sc.loc[t, "raw"], news))
    df = pd.DataFrame(rows, columns=["score", "news"])
    assert len(df) > 100 and df.score.corr(df.news, method="spearman") > 0.6


def test_no_look_ahead(env, tmp_path):
    """Deleting everything after the decision date must not change the proposal."""
    as_of = date(2025, 6, 30)
    full = env["pipe"].propose(as_of, pd.Series(dtype=float), 1.0, 1.0)
    ws2 = tmp_path / "pruned"
    shutil.copytree(env["path"], ws2, ignore=shutil.ignore_patterns("runs", "sections", "llm"))
    cache = ws2 / "data" / "cache"
    for f in (cache / "prices").glob("*.csv"):
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        df[df.index <= pd.Timestamp(as_of)].to_csv(f)
    removed = 0
    for f in (cache / "edgar" / "submissions").glob("*.json"):
        sub = json.loads(f.read_text())
        rec = sub["filings"]["recent"]
        keep = [i for i, d in enumerate(rec["filingDate"]) if d <= as_of.isoformat()]
        removed += len(rec["filingDate"]) - len(keep)
        sub["filings"]["recent"] = {k: [v[i] for i in keep] for k, v in rec.items()}
        f.write_text(json.dumps(sub))
    for f in (cache / "edgar" / "companyfacts").glob("*.json"):
        facts = json.loads(f.read_text())
        for tax in facts["facts"].values():
            for concept in tax.values():
                for unit, items in concept["units"].items():
                    concept["units"][unit] = [x for x in items if x["filed"] <= as_of.isoformat()]
        f.write_text(json.dumps(facts))
    assert removed > 20
    s, ips, universe, store = _setup(str(ws2 / "config" / "settings.yaml"))
    s.research.mock_hallucination_rate = 0.0
    store.load_prices(as_of)
    pruned = Pipeline(s, ips, universe, store, _llm(s)).propose(as_of, pd.Series(dtype=float), 1.0, 1.0)
    assert pruned.cutoff == full.cutoff and len(pruned.views) == len(full.views) > 0
    assert np.allclose(pruned.target.values, full.target.values, atol=1e-7)
    assert np.allclose(pruned.mu.values, full.mu.values, atol=1e-10)


def test_reviewer_overrides_are_applied_and_logged(env):
    base = env["pipe"].propose(env["last_day"], pd.Series(dtype=float), 1.0, 1.0)
    v = max(base.views, key=lambda v: abs(v.alpha))
    other = next(t for t in base.tickers if t not in {x.ticker for x in base.views} and t not in env["ips"].restricted)
    pipe = Pipeline(env["s"], env["ips"], env["universe"], env["store"], env["llm"], {
        "rejected_findings": [base.views[-1].finding_ids[0]],
        "view_overrides": {v.ticker: {"remove": True, "reason": "test"}, other: {"alpha": 0.03, "confidence": 0.6}}})
    p2 = pipe.propose(env["last_day"], pd.Series(dtype=float), 1.0, 1.0)
    assert v.ticker not in {x.ticker for x in p2.views if x.source == "llm"}
    assert any(x.ticker == other and x.source == "override" for x in p2.views)
    assert len(p2.human_overrides) == 2 and p2.mu[other] > p2.pi[other]
    statuses = {f.status for r in p2.research.values() for f in r.findings}
    assert "rejected_by_reviewer" in statuses


def test_approval_gate(env):
    _, run = run_once(env["s"], env["ips"], env["universe"], env["store"], env["last_day"], env["llm"])
    assert not (run / "approved_orders.csv").exists(), "no orders before a human decision"
    with pytest.raises(ApprovalError):
        record_decision(run, "", "approve")
    original = (run / "proposal.csv").read_text()
    (run / "proposal.csv").write_text(original.replace("BUY", "SELL", 1))
    with pytest.raises(ApprovalError, match="modified"):
        record_decision(run, "PM", "approve")
    (run / "proposal.csv").write_text(original)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest.update(status="PENDING_APPROVAL_WAIVER_REQUIRED", relaxations=["turnover limit doubled"])
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ApprovalError, match="relaxed"):
        record_decision(run, "PM", "approve")
    rec = record_decision(run, "PM", "approve", "ok", acknowledge_waivers=True)
    assert rec["orders"] > 0 and (run / "approved_orders.csv").exists()
    with pytest.raises(ApprovalError, match="already"):
        record_decision(run, "PM", "reject")


# ---------------------------------------------------------------------- backtest
def test_backtest_accounting_and_arms(env):
    s = env["s"]
    res = run_backtest(s, env["ips"], env["universe"], env["store"], {"keyword_views": env["llm"]},
                       start="2024-07-01", end="2025-06-30", progress=lambda *_: None)
    nav = res.nav
    assert set(nav.columns) == {"keyword_views", "no_views", "equal_weight", "benchmark"}
    assert np.allclose(nav.iloc[0], 1.0)
    # re-derive the equal-weight NAV independently from its executed weights and raw prices
    w_hist = res.weights["equal_weight"]
    rets = env["store"].adj.pct_change(fill_method=None).reindex(nav.index).fillna(0.0)
    to = res.turnover[res.turnover.strategy == "equal_weight"].set_index("date")
    w, cash, value, out = pd.Series(0.0, index=rets.columns), 1.0, 1.0, []
    for i, d in enumerate(nav.index):
        if i > 0:
            g = 1 + float((w * rets.loc[d]).sum()) + cash * s.risk.risk_free / 252
            w, cash, value = w * (1 + rets.loc[d]) / g, cash * (1 + s.risk.risk_free / 252) / g, value * g
        if d in w_hist.index:
            tgt = w_hist.loc[d].reindex(rets.columns).fillna(0.0)
            if not to.loc[d, "initial"]:
                value *= 1 - s.optimizer.cost_bps / 1e4 * float((tgt - w).abs().sum())
            w, cash = tgt, 1 - tgt.sum()
        out.append(value)
    assert np.allclose(out, nav["equal_weight"].values, rtol=1e-9)
    # trades happen the day after the decision, and the benchmark pays no costs
    assert (res.turnover[res.turnover.strategy == "benchmark"].cost == 0).all()
    assert res.metrics.loc["keyword_views", "annual_turnover"] > res.metrics.loc["no_views", "annual_turnover"]
    assert "keyword_views_minus_no_views" in res.tests and len(res.ic) >= 10
    assert res.findings["verified"] > 50


def test_calibrated_ic_is_shrunk_and_never_negative(env):
    import copy
    s = copy.deepcopy(env["s"])
    s.views.ic_mode, s.views.ic_shrink_obs = "calibrated", 2
    res = run_backtest(s, env["ips"], env["universe"], env["store"], {"keyword_views": env["llm"]},
                       start="2024-07-01", end="2025-06-30", progress=lambda *_: None)
    used = res.ic["ic_used"]
    assert (used >= 0).all() and used.iloc[0] == s.views.ic and used.nunique() > 1


def test_filing_schedule_is_point_in_time(env):
    """`rebalance: filings`: each rebalance answers filings that were already public and comes at most
    `batch_days` after the first of them, every filing is acted on within `batch_days`, and dropping
    later filings leaves earlier decision dates unchanged."""
    store, pipe, k = env["store"], env["pipe"], 7
    lag = env["s"].data.filing_lag_days
    days_all = store.trading_days()
    days = days_all[(days_all >= "2024-07-01") & (days_all <= "2025-06-30")]
    filed = [f.filing_date for t in store.tickers for f in store.filings(t)]
    usable = {f: usable_day(days_all, f, lag) for f in set(filed)}
    sched = filing_batch_dates(days_all, days, filed, k, lag)
    assert len(sched) >= 4
    prev = days[0]
    for d in sched:
        cut = pipe.cutoff(d)  # usable_day agrees exactly with the pipeline's own information cutoff
        assert all((u <= d) == (f <= cut) for f, u in usable.items())
        first = min(u for u in usable.values() if prev < u <= d)
        assert (d - first).days <= k
        prev = d
    for u in usable.values():
        if days[0] < u and batch_close(days_all, u, k) <= days[-1]:
            assert (min(d for d in sched if d >= u) - u).days <= k
    x = sched[len(sched) // 2]
    trunc = filing_batch_dates(days_all, days, [f for f in filed if f <= x.date()], k, lag)
    assert [d for d in trunc if d <= x] == [d for d in sched if d <= x]
    with pytest.raises(ValueError, match="rebalance"):
        BacktestCfg(rebalance="weekly")


def test_backtest_follows_the_filing_schedule(env):
    import copy
    s = copy.deepcopy(env["s"])
    s.backtest.rebalance, s.backtest.batch_days = "filings", 7
    res = run_backtest(s, env["ips"], env["universe"], env["store"], {"keyword_views": env["llm"]},
                       start="2024-07-01", end="2025-06-30", progress=lambda *_: None)
    store, days = env["store"], res.nav.index
    filed = [f.filing_date for t in store.tickers for f in store.filings(t)]
    sched = [d for d in filing_batch_dates(store.trading_days(), days, filed, 7, s.data.filing_lag_days)
             if d < days[-1]]
    expected = [days[0]] + [d for d in sched if d != days[0]]
    assert res.tests["rebalance"] == "filings"
    assert res.tests["decision_dates"] == [str(d.date()) for d in expected]
    # trades execute on the trading day after each decision
    traded = set(res.turnover[(res.turnover.strategy == "no_views") & ~res.turnover.initial].date)
    assert traded and traded <= {days[days.get_loc(d) + 1] for d in expected}


# ------------------------------------------------------------------------ config
def test_local_settings_are_merged_over_the_shared_file(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "settings.yaml").write_text("data:\n  sec_user_agent: ''\n  history_start: '2020-01-01'\n"
                                       "backtest:\n  rebalance: filings\n")
    (cfg / "settings.local.yaml").write_text("data:\n  sec_user_agent: 'Jane Doe jane@example.edu'\n")
    s = load_settings(cfg / "settings.yaml")
    assert s.data.sec_user_agent == "Jane Doe jane@example.edu"
    assert s.data.history_start == "2020-01-01" and s.backtest.rebalance == "filings"
    assert s.root == tmp_path.resolve()
