"""Stage 7: walk-forward paper portfolio.

Three portfolios are run side by side through history with identical data,
risk model, optimiser, limits and costs:

    llm_views     the full pipeline
    no_views      the same pipeline with views switched off (prior only)
    equal_weight  1/N, rebalanced on the same dates

plus the benchmark itself as a reference. Because `no_views` differs from
`llm_views` in exactly one thing, the gap between them is the measured
contribution of the LLM-derived views, net of the trading they cause.

Decision dates are month-ends, calendar quarter-ends, or (`rebalance:
filings`) the close of each batch of new 10-K/10-Q filings: a batch opens
when a filing not yet acted on becomes usable and stays open `batch_days`
calendar days, so companies that file close together are handled in one
rebalance. The whole portfolio is re-optimised each time; the trading-cost
penalty keeps the trades mostly to the names whose views changed.

On each decision date the pipeline sees only prices up to that day and filings
public before the cutoff; trades execute `trade_lag_days` later at the close,
and pay the configured cost. Paper trades are auto-approved; proposals that a
human would have had to escalate are not traded.

Known limits: the universe is today's list (survivorship bias); a general-
purpose LLM may have read about later events in training (look-ahead that no
point-in-time data handling can remove - see README); costs are a flat rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..config import IPS, Security, Settings
from ..data.store import DataStore
from ..pipeline import Pipeline
from ..portfolio.optimizer import OptimizationError
from ..research.llm import LLMClient

TD = 252


@dataclass
class BacktestResult:
    nav: pd.DataFrame
    metrics: pd.DataFrame
    ic: pd.DataFrame
    turnover: pd.DataFrame
    weights: dict[str, pd.DataFrame]
    tests: dict
    log: list[str] = field(default_factory=list)
    findings: dict = field(default_factory=dict)


def decision_dates(days: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """Last trading day of each month (or calendar quarter)."""
    s = pd.Series(days, index=days)
    key = [days.year, days.month if freq == "monthly" else (days.month - 1) // 3]
    return list(s.groupby(key).last().sort_values())


def usable_day(days: pd.DatetimeIndex, filed: date, lag: int) -> pd.Timestamp:
    """First trading day on which a filing dated `filed` passes the pipeline's
    information cutoff (`Pipeline.cutoff`): `lag` trading days after the first
    trading day on or after the filing date. Past the last loaded day, business
    days stand in for trading days."""
    i = int(days.searchsorted(pd.Timestamp(filed), side="left")) + lag
    if i < len(days):
        return days[i]
    return days[-1] + pd.offsets.BDay(i - len(days) + 1)


def batch_close(days: pd.DatetimeIndex, opened: pd.Timestamp, batch_days: int) -> pd.Timestamp:
    """Last trading day of a filing batch that opened on `opened`."""
    end = opened + pd.Timedelta(days=batch_days)
    if end <= days[-1]:
        return days[days <= end][-1]
    return pd.offsets.BDay().rollback(end)


def filing_batch_dates(days_all: pd.DatetimeIndex, days: pd.DatetimeIndex, filed: list[date],
                       batch_days: int, lag: int) -> list[pd.Timestamp]:
    """Decision dates for `rebalance: filings` within the trading days `days`.

    A batch opens on the first trading day a filing not yet acted on becomes
    usable and closes `batch_days` calendar days later; the decision is the
    last trading day of the batch and sees every filing usable by then. Each
    decision is triggered by a filing that was already public, so the schedule
    carries no look-ahead: dropping later filings leaves earlier dates unchanged."""
    out: list[pd.Timestamp] = []
    last = days[0]  # day one is always a decision, and acts on everything usable by then
    for u in sorted({usable_day(days_all, f, lag) for f in filed}):
        if u <= last or u > days[-1]:
            continue
        last = batch_close(days_all, u, batch_days)
        out.append(last)
    return out


def perf_metrics(nav: pd.Series, bench: pd.Series, rf: float) -> dict:
    r, rb = nav.pct_change().dropna(), bench.pct_change().dropna()
    years = len(r) / TD
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    vol = r.std() * np.sqrt(TD)
    act = (r - rb).dropna()
    te = act.std() * np.sqrt(TD)
    return {"ann_return": ann, "ann_vol": vol, "sharpe": (r.mean() * TD - rf) / vol if vol > 0 else np.nan,
            "max_drawdown": float((nav / nav.cummax() - 1).min()), "tracking_error": te,
            "info_ratio": act.mean() * TD / te if te > 1e-9 else np.nan}


def block_bootstrap_mean(x: np.ndarray, draws: int, block: int = 21, seed: int = 0) -> tuple[float, float, float]:
    """Circular block bootstrap of an annualised mean daily difference.
    Returns (2.5th percentile, 97.5th percentile, share of draws <= 0)."""
    n = len(x)
    if n < 2 * block or draws <= 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(draws, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = x[idx.reshape(draws, -1)[:, :n]].mean(axis=1) * TD
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0).mean())


def realised_ic(rec: dict, returns: pd.DataFrame, pos: int, h: int) -> float | None:
    """Rank correlation between the scores set on a decision date and the
    residual (beta-adjusted) returns over the following `h` trading days."""
    if pos + h >= len(returns) or rec["z"].std() == 0:
        return None
    fwd = returns.iloc[pos + 1:pos + h + 1]
    tick = list(rec["z"].index)
    mkt = float((fwd[rec["bench"].index] * rec["bench"]).sum(axis=1).sum())
    resid = fwd[tick].sum() - rec["beta"][tick] * mkt
    return float(rec["z"].rank().corr(resid.rank()))


def backtest_schedule(settings: Settings, store: DataStore, start: str | None = None,
                      end: str | None = None) -> tuple[pd.DatetimeIndex, list[pd.Timestamp]]:
    """Trading days and decision dates of a backtest window. `prefetch` and
    `pilot` plan with the same dates, so what is planned (and paid for in
    advance) is exactly what the backtest asks for."""
    bt = settings.backtest
    days_all = store.trading_days()
    if len(days_all) == 0:
        raise ValueError("no price data loaded")
    first_ok = days_all[min(settings.risk.min_days + 5, len(days_all) - 1)]
    t0 = max(pd.Timestamp(start or bt.start or first_ok), first_ok)
    t1 = min(pd.Timestamp(end or bt.end or days_all[-1]), days_all[-1])
    days = days_all[(days_all >= t0) & (days_all <= t1)]
    if len(days) < 60:
        raise ValueError("backtest window is too short (need at least ~3 months after the risk-model warm-up)")
    if bt.rebalance == "filings":
        filed = [f.filing_date for t in store.tickers for f in store.filings(t)]
        schedule = filing_batch_dates(days_all, days, filed, bt.batch_days, settings.data.filing_lag_days)
    else:
        schedule = decision_dates(days, bt.rebalance)
    decisions = [d for d in schedule if d < days[-1]]
    if not decisions or decisions[0] != days[0]:
        decisions = [days[0]] + decisions  # invest on day one
    return days, decisions


def run_backtest(settings: Settings, ips: IPS, universe: list[Security], store: DataStore,
                 arms: dict[str, LLMClient], start: str | None = None, end: str | None = None,
                 progress=print) -> BacktestResult:
    """`arms` maps a name to the LLM client that drives it, e.g.
    {"llm_views": claude, "keyword_views": MockLLM()}; `no_views`,
    `equal_weight` and `benchmark` are always added."""
    bt, rf = settings.backtest, settings.risk.risk_free
    days, decisions = backtest_schedule(settings, store, start, end)
    tickers_all = [u.ticker for u in universe]
    dec_set = set(decisions)
    returns = store.adj.pct_change(fill_method=None).reindex(days).fillna(0.0)
    shared: dict = {}  # per-date eligibility, risk model and benchmark, computed once for all portfolios
    pipes = {name: Pipeline(settings, ips, universe, store, llm, shared=shared) for name, llm in arms.items()}
    pipes["no_views"] = Pipeline(settings, ips, universe, store, None, shared=shared)
    names = list(arms) + ["no_views", "equal_weight", "benchmark"]
    cost_rate = settings.optimizer.cost_bps / 1e4

    state = {n: {"w": pd.Series(0.0, index=tickers_all), "cash": 1.0, "nav": 1.0, "started": False} for n in names}
    pending: dict[str, tuple[pd.Timestamp, pd.Series, float]] = {}
    nav_rows, to_rows, ic_rows, log = [], [], [], []
    weights_hist: dict[str, list] = {n: [] for n in names}
    ic_history: list[tuple[pd.Timestamp, float]] = []   # (date the forward window closed, realised IC)
    open_scores: list[dict] = []
    day_pos = {d: i for i, d in enumerate(days)}
    n_findings = {"verified": 0, "dropped": 0, "reasons": {}}
    seen_findings: set[str] = set()
    failed_research = {name: [0, set()] for name in arms}  # per arm: [filing-dates with a failed call, filings]
    no_proposal = {name: 0 for name in ["no_views", *arms]}

    def execute(name: str, d: pd.Timestamp, target: pd.Series, cash: float, free: bool) -> None:
        st = state[name]
        tgt = target.reindex(tickers_all).fillna(0.0)
        traded = float((tgt - st["w"]).abs().sum())
        cost = 0.0 if (free or not st["started"]) else cost_rate * traded
        st["nav"] *= 1 - cost
        to_rows.append({"date": d, "strategy": name, "turnover": 0.5 * (traded + abs(cash - st["cash"])),
                        "cost": cost, "initial": not st["started"]})
        st["w"], st["cash"], st["started"] = tgt, cash, True
        weights_hist[name].append(tgt.rename(d))

    for i, d in enumerate(days):
        # 1. mark to market
        if i > 0:
            r = returns.loc[d]
            for st in state.values():
                growth = 1 + float((st["w"] * r).sum()) + st["cash"] * rf / TD
                st["w"] = st["w"] * (1 + r) / growth
                st["cash"] = st["cash"] * (1 + rf / TD) / growth
                st["nav"] *= growth
        # 2. execute trades decided earlier
        for name in list(pending):
            when, tgt, cash = pending[name]
            if when <= d:
                execute(name, d, tgt, cash, free=name == "benchmark")
                del pending[name]
        # 3. decide
        if d in dec_set:
            when = days[min(i + bt.trade_lag_days, len(days) - 1)]
            ic_used = settings.views.ic
            for rec in open_scores:  # close out forward windows that have now fully elapsed
                p0 = day_pos[rec["date"]]
                if "ic_cal" not in rec and p0 + bt.ic_horizon_days <= i:
                    rec["ic_cal"] = realised_ic(rec, returns, p0, bt.ic_horizon_days)
                    if rec["ic_cal"] is not None:
                        ic_history.append((d, rec["ic_cal"]))
            if settings.views.ic_mode == "calibrated":
                done = [x for t, x in ic_history if t <= d]
                scale = np.sqrt(bt.ic_horizon_days / TD)
                k = settings.views.ic_shrink_obs
                ic_used = max(0.0, (sum(done) * scale + k * settings.views.ic) / (len(done) + k))
            bench = None
            if i == 0:
                # day one: every portfolio starts invested (optimised arms at the benchmark) at no cost,
                # so the first rebalance is not a 100%-turnover event that the limit would have to waive
                b0 = pipes["no_views"].benchmark_at(d)
                for name in names:
                    if name == "equal_weight":
                        execute(name, d, pd.Series(1.0 / len(b0), index=b0.index), 0.0, free=True)
                    elif name == "benchmark":
                        execute(name, d, b0, 0.0, free=True)
                    else:
                        execute(name, d, b0 * (1 - ips.cash_min), ips.cash_min, free=True)
            for name in ["no_views"] + list(arms):
                st = state[name]
                try:  # anything other than "no feasible portfolio on this date" is a bug or a stop: it propagates
                    prop = pipes[name].propose(d, st["w"][st["w"] > 0], st["cash"], st["nav"],
                                               use_views=name != "no_views", ic=ic_used)
                except OptimizationError as e:
                    no_proposal[name] += 1
                    log.append(f"{d.date()} {name}: no proposal ({e})")
                    continue
                if name == "no_views":
                    bench = prop.bench
                failed = sorted(t for t, r in prop.research.items() if r.llm_failed)
                if name in arms and failed:
                    failed_research[name][0] += len(failed)
                    failed_research[name][1].update(prop.research[t].filing.accession for t in failed)
                    log.append(f"{d.date()} {name}: LLM call failed for {', '.join(failed)}, so no view from "
                               f"what failed on this date (asked again on the next one)")
                if prop.status in ("NO_PROPOSAL", "ESCALATE_COMPLIANCE_BREACH"):
                    failed = ", ".join(f"{c.rule} {c.value}" for c in prop.compliance if c.status == "FAIL")
                    log.append(f"{d.date()} {name}: {prop.status}, not traded ({failed or 'no feasible portfolio'})")
                    continue
                if prop.relaxations:
                    log.append(f"{d.date()} {name}: limits relaxed ({'; '.join(prop.relaxations)})")
                pending[name] = (when, prop.target, prop.target_cash)
                if name in arms and name == next(iter(arms)) and len(prop.scores):
                    beta = pd.Series(prop.cov @ prop.bench.values / float(prop.bench.values @ prop.cov @ prop.bench.values),
                                     index=prop.tickers)
                    open_scores.append({"date": d, "z": prop.scores["z"].copy(), "beta": beta, "bench": prop.bench,
                                        "ic_used": ic_used, "views": len(prop.views)})
                    for res in prop.research.values():
                        for f in res.findings:
                            if f.finding_id in seen_findings:
                                continue
                            seen_findings.add(f.finding_id)
                            if f.status == "verified":
                                n_findings["verified"] += 1
                            elif f.drop_reason != "duplicate":
                                n_findings["dropped"] += 1
                                n_findings["reasons"][f.drop_reason] = n_findings["reasons"].get(f.drop_reason, 0) + 1
            if bench is None:  # no_views made no proposal: the benchmark and 1/N still rebalance
                try:
                    bench = pipes["no_views"].benchmark_at(d)
                except OptimizationError as e:
                    log.append(f"{d.date()} benchmark: not rebalanced ({e})")
            if bench is not None:
                pending["benchmark"] = (when, bench, 0.0)
                eq = pd.Series(1.0 / len(bench), index=bench.index)
                pending["equal_weight"] = (when, eq, 0.0)
            if bt.trade_lag_days == 0:
                for name in list(pending):
                    _, tgt, cash = pending.pop(name)
                    execute(name, d, tgt, cash, free=name == "benchmark")
            progress(f"{d.date()}  decided ({len(pending)} portfolios to trade on {when.date()})")
        nav_rows.append({"date": d, **{n: state[n]["nav"] for n in names}})

    # ---- signal quality: does the score rank later residual returns?
    for rec in open_scores:
        p0 = day_pos[rec["date"]]
        row = {"date": rec["date"], "ic_used": rec["ic_used"], "views": rec["views"], "names": int(len(rec["z"]))}
        for h in sorted({21, bt.ic_horizon_days}):
            val = realised_ic(rec, returns, p0, h)
            if val is not None:
                row[f"ic_{h}d"] = val
        ic_rows.append(row)

    nav = pd.DataFrame(nav_rows).set_index("date")
    live = nav.loc[nav.index >= decisions[0]]
    to = pd.DataFrame(to_rows)
    rows = {}
    per_year = TD / max(np.mean(np.diff([day_pos[x] for x in decisions])), 1) if len(decisions) > 1 else 12
    for n in names:
        m = perf_metrics(live[n], live["benchmark"], rf)
        t = to[(to.strategy == n) & ~to.initial]
        m["avg_turnover_per_rebalance"] = float(t.turnover.mean()) if len(t) else 0.0
        m["annual_turnover"] = m["avg_turnover_per_rebalance"] * per_year
        m["total_cost"] = float(t.cost.sum()) if len(t) else 0.0
        rows[n] = m
    metrics = pd.DataFrame(rows).T
    ic = pd.DataFrame(ic_rows)

    tests: dict = {"decisions": len(decisions), "rebalance": bt.rebalance,
                   "decision_dates": [str(d.date()) for d in decisions],
                   "start": str(live.index[0].date()), "end": str(live.index[-1].date()), "findings": n_findings,
                   # research in which an LLM call failed: those names had no view (from what failed) that date
                   "llm_failures": {n: {"filing_dates": v[0], "filings": len(v[1])} for n, v in failed_research.items()},
                   "no_proposal": no_proposal}  # decision dates on which a portfolio could not be optimised
    rets = live.pct_change().dropna()
    for name in arms:
        diff = (rets[name] - rets["no_views"]).values
        lo, hi, p_le0 = block_bootstrap_mean(diff, bt.bootstrap_draws)
        tests[f"{name}_minus_no_views"] = {
            "annualised_difference": float(diff.mean() * TD),
            "t_stat": float(diff.mean() / diff.std() * np.sqrt(len(diff))) if diff.std() > 0 else np.nan,
            "bootstrap_95ci": [lo, hi], "bootstrap_share_not_positive": p_le0}
    for col in [c for c in ic.columns if c.startswith("ic_") and c != "ic_used"]:
        x = ic[col].dropna()
        if len(x) > 1:
            h = int(col[3:-1])
            step = max(np.mean(np.diff([day_pos[x_] for x_ in decisions])), 1) if len(decisions) > 1 else 21
            eff_n = len(x) / max(1.0, h / step)  # overlapping forward windows are not independent
            tests[col] = {"mean": float(x.mean()), "std": float(x.std()), "observations": int(len(x)),
                          "t_stat_overlap_adjusted": float(x.mean() / x.std() * np.sqrt(eff_n)) if x.std() > 0 else np.nan,
                          "share_positive": float((x > 0).mean())}
    return BacktestResult(nav=live, metrics=metrics, ic=ic, turnover=to,
                          weights={n: pd.DataFrame(v) for n, v in weights_hist.items()}, tests=tests, log=log,
                          findings=n_findings)
