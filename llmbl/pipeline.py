"""The pipeline: Stages 1-5 for one decision date.

    eligibility filter -> research (LLM proposes) -> verification -> views ->
    Black-Litterman -> optimiser -> independent compliance check -> Proposal

`Pipeline.propose` is the single entry point used by both the live run and
the backtest, so what is tested historically is exactly what runs today. It
only ever looks at data that was public at the information cutoff.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import IPS, Security, Settings
from .data.store import DataStore
from .portfolio import compliance
from .portfolio.optimizer import OptimizationError, OptProblem, OptResult, optimize
from .research.extract import ResearchResult, research_pair
from .research.llm import AnthropicLLM, LLMClient
from .risk import RiskModel, benchmark_weights, estimate_risk, portfolio_stats
from .views.black_litterman import implied_returns, omega_from_confidence, posterior
from .views.mapping import View, build_views, momentum_views
from .views.verify import verify_findings

REPAIR_MARGINS = [0.0, 0.02, 0.05]
WAIVABLE = {0: (), 1: ("turnover",), 2: ("turnover", "tracking_error"), 3: ("turnover", "tracking_error")}


@dataclass
class Proposal:
    as_of: date
    cutoff: date                      # filings public on or before this date were used
    run_id: str
    status: str                       # PENDING_APPROVAL | PENDING_APPROVAL_WAIVER_REQUIRED | ESCALATE_COMPLIANCE_BREACH | NO_PROPOSAL
    tickers: list[str]
    sectors: dict[str, str]
    excluded: dict[str, str]
    nav: float
    prices: pd.Series
    current: pd.Series
    current_cash: float
    bench: pd.Series
    target: pd.Series
    target_cash: float
    pi: pd.Series
    mu: pd.Series
    views: list[View]
    scores: pd.DataFrame
    research: dict[str, ResearchResult]
    compliance: list[compliance.RuleResult]
    risk_before: dict
    risk_after: dict
    cov: np.ndarray
    exceptions: list[str] = field(default_factory=list)
    relaxations: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    human_overrides: list[str] = field(default_factory=list)
    outside_holdings: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    target_no_views: pd.Series | None = None   # same optimisation with views switched off (attribution)
    view_alpha: dict[str, float] = field(default_factory=dict)
    restricted: list[str] = field(default_factory=list)

    def trades(self, cost_bps: float = 0.0) -> pd.DataFrame:
        df = pd.DataFrame({"sector": pd.Series(self.sectors), "current": self.current, "target": self.target,
                           "benchmark": self.bench}).loc[self.tickers]
        df["trade"] = df["target"] - df["current"]
        df["active_after"] = df["target"] - df["benchmark"]
        df["trade_usd"] = df["trade"] * self.nav
        df["price"] = self.prices.reindex(df.index)
        df["shares"] = np.trunc(df["trade_usd"] / df["price"])
        df["action"] = np.where(df["trade"] > 1e-6, "BUY", np.where(df["trade"] < -1e-6, "SELL", "HOLD"))
        df["prior_return"] = self.pi
        df["posterior_return"] = self.mu
        df["est_cost_usd"] = df["trade_usd"].abs() * cost_bps / 1e4
        if self.target_no_views is not None:
            # what the views changed: this proposal minus the proposal the optimiser makes without them
            df["due_to_views"] = df["target"] - self.target_no_views.reindex(df.index)
            df["driver"] = [self._driver(t, r) for t, r in df.iterrows()]
        return df.rename_axis("ticker")

    def _driver(self, t: str, r: pd.Series) -> str:
        if abs(r["trade"]) <= 1e-6:
            return ""
        if t in self.restricted:
            return "restricted list"
        if abs(r["due_to_views"]) >= 0.5 * abs(r["trade"]) and r["due_to_views"] * r["trade"] > 0:
            return "own view" if t in self.view_alpha else "funding / hedging other views"
        return "limits and benchmark alignment"


class Pipeline:
    def __init__(self, settings: Settings, ips: IPS, universe: list[Security], store: DataStore,
                 llm: LLMClient | None, overrides: dict | None = None, shared: dict | None = None):
        self.s, self.ips, self.universe, self.store, self.llm = settings, ips, universe, store, llm
        self.sec = {u.ticker: u for u in universe}
        self.overrides = overrides or {}
        # per-date inputs that do not depend on the portfolio (eligibility, risk model, benchmark); the
        # backtest passes one dict to all its pipelines so they are computed once per date, not per portfolio
        self._shared = shared if shared is not None else {}
        self._research_cache: dict[tuple[str, str], ResearchResult] = {}
        self._bench_file: pd.Series | None = None
        if ips.benchmark == "file" and ips.benchmark_file:
            bf = pd.read_csv(settings.path(ips.benchmark_file))
            bf.columns = [c.strip().lower() for c in bf.columns]
            self._bench_file = bf.set_index(bf["ticker"].str.upper())["weight"].astype(float)

    # --------------------------------------------------------- stage 1b: filter
    def eligible(self, as_of: pd.Timestamp) -> tuple[list[str], dict[str, str]]:
        """Rules-based filter over the predefined universe."""
        key = pd.Timestamp(as_of)
        if self._shared.get("eligible_key") != key:
            self._shared["eligible_key"], self._shared["eligible"] = key, self._eligible(key)
        ok, out = self._shared["eligible"]
        return list(ok), dict(out)

    def _eligible(self, as_of: pd.Timestamp) -> tuple[list[str], dict[str, str]]:
        e, adj, close, vol = self.s.eligibility, self.store.adj.loc[:as_of], self.store.close.loc[:as_of], \
            self.store.volume.loc[:as_of]
        ok, out = [], {}
        for u in self.universe:
            t = u.ticker
            if t not in adj.columns or adj[t].notna().sum() == 0:
                out[t] = "no price data"
                continue
            px = adj[t].dropna()
            if (as_of - px.index[-1]).days > self.s.data.max_price_staleness_days:
                out[t] = f"stale price (last {px.index[-1].date()})"
            elif adj[t].iloc[-self.s.risk.lookback_days:].notna().sum() < max(e.min_history_days, self.s.risk.min_days) + 1:
                out[t] = "insufficient price history"
            elif close[t].dropna().iloc[-1] < e.min_price:
                out[t] = f"price below {e.min_price}"
            else:
                dv = (close[t] * vol[t]).iloc[-60:].dropna()
                if len(dv) and dv.median() < e.min_adv_usd:
                    out[t] = "insufficient liquidity"
                else:
                    ok.append(t)
        return ok, out

    def cutoff(self, as_of: pd.Timestamp) -> date:
        """Latest filing date usable on `as_of` (the filing lag guards against
        using a filing that hit EDGAR after the close)."""
        days = self.store.trading_days()
        pos = days.searchsorted(as_of, side="right") - 1
        return days[max(pos - self.s.data.filing_lag_days, 0)].date()

    def benchmark_at(self, as_of: pd.Timestamp) -> pd.Series:
        """The benchmark a proposal on `as_of` would use (shared with it through `_market`)."""
        adj = self.store.adj.loc[:pd.Timestamp(as_of)]
        ts = adj.index[-1]
        tickers, _ = self.eligible(ts)
        return self._market(ts, adj, tickers)[2]

    # ------------------------------------------------------- stage 3: research
    def _research_pair(self, t: str, new, old) -> ResearchResult:
        snap = self.store.fundamentals(t).snapshot(new.report_date, new.filing_date, annual=new.form == "10-K")
        return research_pair(new, old, self.store.sections(new), self.store.sections(old), snap,
                             self.sec[t].name, self.llm, self.s.research)

    def _run_research(self, todo: dict[tuple[str, str], tuple]) -> dict[tuple[str, str], ResearchResult]:
        """Research the filing pairs in `todo`. API calls are slow and independent across companies, so
        several companies are researched at once; callers use the results in ticker order, so the
        outcome does not depend on timing.

        A result in which an LLM call failed is used for this date but not kept, so the next date asks
        again (the calls that worked come back from the LLM cache). If a job raises (LLMAccessError,
        CacheMiss, a bug), the jobs already running finish and keep their results, none start, and the
        error is raised."""
        done: dict[tuple[str, str], ResearchResult] = {}
        errors: list[Exception] = []
        workers = min(self.s.research.concurrency, len(todo))
        try:
            if workers > 1 and isinstance(getattr(self.llm, "inner", self.llm), AnthropicLLM):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(self._research_pair, *job): key for key, job in todo.items()}
                    for fut in as_completed(futures):
                        if fut.cancelled():
                            continue
                        try:
                            done[futures[fut]] = fut.result()
                        except Exception as e:  # noqa: BLE001 - raised below, once the running jobs are done
                            errors.append(e)
                            for f in futures:
                                f.cancel()
            else:
                for key, job in todo.items():
                    done[key] = self._research_pair(*job)
        finally:
            self._research_cache.update({k: r for k, r in done.items() if not r.llm_failed})
        if errors:
            raise errors[0]
        return done

    def research(self, tickers: list[str], as_of: date, cutoff: date) -> tuple[dict[str, ResearchResult], list[str]]:
        results, notes, todo = {}, [], {}
        plan: list[tuple[str, tuple | None, str]] = []  # per ticker: (ticker, cache key or None, note)
        for t in tickers:
            pair = self.store.latest_pair(t, cutoff)
            if pair is None:
                plan.append((t, None, f"{t}: no pair of comparable filings before {cutoff}; no view"))
                continue
            new, old = pair
            if (as_of - new.filing_date).days > self.s.data.max_filing_age_days:
                plan.append((t, None, f"{t}: newest filing is {(as_of - new.filing_date).days} days old "
                                      f"(stale); no view"))
                continue
            key = (new.accession, old.accession)
            if key not in self._research_cache:
                todo[key] = (t, new, old)
            plan.append((t, key, ""))
        done = self._run_research(todo)
        for t, key, note in plan:
            if key is None:
                notes.append(note)
                continue
            res = done[key] if key in done else self._research_cache[key]
            verify_findings(res, self.store.fundamentals(t), cutoff)
            for f in res.findings:  # analyst review: findings a human struck out stay out
                if f.finding_id in set(self.overrides.get("rejected_findings") or []):
                    f.status, f.drop_reason = "rejected_by_reviewer", "analyst override"
            results[t] = res
            for issue in res.issues:
                notes.append(f"{t}: {issue}")
        return results, notes

    # ------------------------------------------------------------ stages 4 + 5
    def propose(self, as_of: date | pd.Timestamp, current: pd.Series, current_cash: float, nav: float,
                use_views: bool = True, ic: float | None = None,
                outside: dict[str, float] | None = None, attribution: bool = False) -> Proposal:
        ts = pd.Timestamp(as_of)
        adj = self.store.adj.loc[:ts]
        ts = adj.index[-1]  # snap to the last trading day on or before as_of
        cutoff = self.cutoff(ts)
        tickers, excluded = self.eligible(ts)
        exceptions = [f"{t}: excluded ({why})" for t, why in excluded.items()]
        gap = (pd.Timestamp(as_of) - ts).days
        if gap > self.s.data.max_price_staleness_days:
            exceptions.append(f"STALE MARKET DATA: latest prices are from {ts.date()}, {gap} days before the "
                              f"requested decision date")
        if len(tickers) < max(self.ips.min_holdings, 5):
            raise OptimizationError(f"only {len(tickers)} eligible names; cannot build a compliant portfolio")
        sectors = {t: self.sec[t].sector for t in tickers}
        returns, risk, bench, notes, pi = self._market(ts, adj, tickers)
        exceptions += notes
        b = bench.values

        # carried-over weight in names that are no longer eligible cannot be modelled: flag it
        w0 = current.reindex(tickers).fillna(0.0)
        dropped = current.drop(labels=tickers, errors="ignore")
        dropped = dropped[dropped > 1e-9]
        cash0 = float(current_cash + dropped.sum())
        if len(dropped):
            exceptions.append(f"holdings in ineligible names treated as cash for this proposal: "
                              f"{', '.join(f'{t} {w:.2%}' for t, w in dropped.items())}")

        research: dict[str, ResearchResult] = {}
        views: list[View] = []
        scores = pd.DataFrame()
        overrides_applied: list[str] = []
        ic_used = self.s.views.ic if ic is None else ic
        if use_views:
            if self.llm is None:
                raise ValueError("an LLM client is required when use_views=True")
            research, notes = self.research(tickers, ts.date(), cutoff)
            exceptions += notes
            resid, beta = risk.resid_vol(b), risk.beta(b)
            bench_ret = (returns.iloc[-self.s.risk.lookback_days:].fillna(0.0) * b).sum(axis=1)
            views, scores = build_views(research, resid, beta, returns, bench_ret, ts.date(), self.s.views, ic_used)
            if self.s.views.momentum_view:
                views += momentum_views(adj, tickers, resid, self.s.views)
            views, overrides_applied = self._apply_view_overrides(views, tickers)
        elif self.s.views.momentum_view:
            views = momentum_views(adj, tickers, risk.resid_vol(b), self.s.views)
        # data problems, read after research so a filing that could not be downloaded today is listed today
        for t, errs in self.store.errors.items():
            exceptions += [f"{t}: {e}" for e in errs]

        P = Q = omega = None
        if views:
            pos = {t: i for i, t in enumerate(tickers)}
            P = np.zeros((len(views), len(tickers)))
            for k, v in enumerate(views):
                P[k, pos[v.ticker]] = 1.0
            Q = P @ pi + np.array([v.alpha for v in views])
            omega = omega_from_confidence(P, risk.cov, self.s.risk.tau, np.array([v.confidence for v in views]))
        mu, cov_post = posterior(pi, risk.cov, self.s.risk.tau, P, Q, omega)
        # the prior is implied with the sample covariance, so the same covariance in the risk term makes the
        # no-view optimum the benchmark; the posterior one (Sigma + M) would hold benchmark / (1 + tau), the rest cash
        sample = self.s.risk.optimizer_cov == "sample"

        prob = OptProblem(tickers, [sectors[t] for t in tickers], mu, risk.cov if sample else cov_post, risk.cov, b,
                          w0.values, cash0, self.s.risk.risk_aversion)
        result: OptResult | None = None
        checks: list[compliance.RuleResult] = []
        status = "NO_PROPOSAL"
        for rnd, margin in enumerate(REPAIR_MARGINS[: self.s.optimizer.max_repair_rounds]):
            try:
                result = optimize(prob, self.ips, self.s.optimizer, margin)
            except OptimizationError as e:
                exceptions.append(f"optimiser: {e}")
                break
            checks = compliance.check(result.weights, result.cash, w0, cash0, bench, sectors, risk.cov, self.ips,
                                      waived=WAIVABLE[result.relax_level])
            verdict = compliance.summarize(checks)
            if verdict != "FAIL":
                status = "PENDING_APPROVAL" if verdict == "PASS" else "PENDING_APPROVAL_WAIVER_REQUIRED"
                break
            failed = [c.rule for c in checks if c.status == "FAIL"]
            result.repairs.append(f"compliance re-run {rnd + 1}: {', '.join(failed)} failed; limits tightened by "
                                  f"{REPAIR_MARGINS[min(rnd + 1, len(REPAIR_MARGINS) - 1)]:.0%}")
            status = "ESCALATE_COMPLIANCE_BREACH"
        if result is None:  # nothing feasible: propose no trades and say so
            target, target_cash = w0.copy(), cash0
            checks = compliance.check(target, target_cash, w0, cash0, bench, sectors, risk.cov, self.ips)
            relax, repairs = [], []
        else:
            target, target_cash, relax, repairs = result.weights, result.cash, result.relaxations, result.repairs
        if relax:
            exceptions.append("IPS limits relaxed to reach a feasible portfolio (PM sign-off required): " + "; ".join(relax))

        target_nv = None
        if attribution and result is not None:
            if views:
                try:
                    nv_cov = risk.cov if sample else risk.cov * (1 + self.s.risk.tau)  # the no-view posterior
                    nv = optimize(OptProblem(tickers, prob.sectors, pi, nv_cov, risk.cov, b,
                                             w0.values, cash0, self.s.risk.risk_aversion), self.ips, self.s.optimizer)
                    target_nv = nv.weights
                except OptimizationError:
                    pass
            else:
                target_nv = target.copy()

        px = self.store.close.loc[:ts, tickers].ffill().iloc[-1]
        stats = lambda w: {**portfolio_stats(np.asarray(w, float), b, risk.cov),  # noqa: E731
                           "expected_excess_return": float(mu @ np.asarray(w, float))}
        return Proposal(
            as_of=ts.date(), cutoff=cutoff, run_id=datetime.now().strftime("%Y%m%d-%H%M%S"), status=status,
            tickers=tickers, sectors=sectors, excluded=excluded, nav=nav, prices=px, current=w0,
            current_cash=cash0, bench=bench, target=target, target_cash=float(target_cash),
            pi=pd.Series(pi, index=tickers), mu=pd.Series(mu, index=tickers), views=views, scores=scores,
            research=research, compliance=checks, risk_before=stats(w0.values), risk_after=stats(target.values),
            cov=risk.cov, exceptions=exceptions, relaxations=relax, repairs=repairs,
            human_overrides=overrides_applied, outside_holdings=outside or {}, target_no_views=target_nv,
            view_alpha={v.ticker: v.alpha for v in views}, restricted=[t for t in tickers if t in self.ips.restricted],
            meta={"llm": getattr(self.llm, "name", "none") if use_views else "none (views disabled)",
                  "ic": ic_used, "risk_obs": risk.n_obs, "shrinkage": round(risk.shrinkage, 4),
                  "settings_fingerprint": self.s.fingerprint(), "tau": self.s.risk.tau,
                  "risk_aversion": self.s.risk.risk_aversion, "views_enabled": use_views})

    def _market(self, ts: pd.Timestamp, adj: pd.DataFrame, tickers: list[str]):
        """Returns, risk model, benchmark (with its notes) and implied returns for a date.
        None of them depends on the portfolio, so pipelines sharing `shared` compute them
        once per date. Only the latest date is kept; callers do not modify these objects."""
        key = (ts, tuple(tickers))
        if self._shared.get("market_key") != key:
            returns = adj[tickers].pct_change(fill_method=None)
            caps = (self.store.market_caps(ts, tickers, known=self.cutoff(ts)) if "cap" in self.ips.benchmark
                    else pd.Series(dtype=float))
            try:  # too little history or too few names for the benchmark cap: no proposal on this date
                risk: RiskModel = estimate_risk(returns, tickers, self.s.risk)
                bench, notes = benchmark_weights(self.ips, caps, tickers, self._bench_file)
            except ValueError as e:
                raise OptimizationError(str(e)) from e
            pi = implied_returns(self.s.risk.risk_aversion, risk.cov, bench.values)
            self._shared["market_key"], self._shared["market"] = key, (returns, risk, bench, notes, pi)
        returns, risk, bench, notes, pi = self._shared["market"]
        return returns, risk, bench, list(notes), pi

    def _apply_view_overrides(self, views: list[View], tickers: list[str]) -> tuple[list[View], list[str]]:
        """PM overrides of views, from the overrides file. Logged, never silent."""
        log = []
        for t, o in (self.overrides.get("view_overrides") or {}).items():
            t = t.upper()
            if t not in tickers:
                log.append(f"{t}: override ignored (not eligible)")
                continue
            why = o.get("reason", "no reason given")
            views = [v for v in views if not (v.ticker == t and v.source == "llm")]
            if o.get("remove"):
                log.append(f"{t}: LLM view removed by reviewer ({why})")
                continue
            alpha = float(np.clip(o["alpha"], -self.s.views.alpha_cap, self.s.views.alpha_cap))
            conf = float(np.clip(o.get("confidence", self.s.views.base_confidence), 0.01, 0.99))
            views.append(View(t, "override", 0.0, alpha, conf, alpha_before_adjustments=alpha))
            log.append(f"{t}: view set by reviewer to alpha {alpha:+.2%}, confidence {conf:.2f} ({why})")
        return views, log


def load_overrides(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}
