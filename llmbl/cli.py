"""Command line entry point:  python -m llmbl <command>

    demo       build a synthetic workspace and run everything offline
    fetch      Stage 2: download filings, XBRL facts and prices into the cache
    run        Stages 1-6: produce a rebalance proposal for approval
    approve    record the human decision on a proposal
    backtest   Stage 7: walk-forward paper portfolios and signal diagnostics
    monitor    Stage 7: what changed since the last proposal? is a rebalance due?
    pilot      try research settings on a few filings; measure tokens, project the backtest cost
    prefetch   send a backtest's LLM requests as one Message Batch (half price) into the cache
    dashboard  one-page GUI that walks through a proposal stage by stage
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .config import Settings, holdings_to_weights, load_holdings, load_ips, load_settings, load_universe
from .data.store import DataStore
from .pipeline import Pipeline, load_overrides
from .research.llm import EFFORTS, CacheMiss, LLMAccessError, LLMError, MockLLM, make_llm


def _setup(config: str, provider: str | None = None, offline: bool = False, flags=None):
    s: Settings = load_settings(config)
    if provider:
        s.research.provider = provider
    if offline:
        s.data.offline = True
    if flags is not None:
        _research_flags(s, flags)
    ips = load_ips(s.path(s.ips_file))
    universe = load_universe(s.path(s.universe_file))
    return s, ips, universe, DataStore(s, universe)


def _preflight(s: Settings) -> None:
    """Fail early, with instructions, on missing credentials for a live run."""
    import os
    if not s.data.offline and "@" not in (s.data.sec_user_agent or os.environ.get("SEC_USER_AGENT", "")):
        raise SystemExit("Error: SEC EDGAR requires a contact User-Agent. Set data.sec_user_agent in the settings "
                         "file (\"Your Name you@university.edu\") or the SEC_USER_AGENT environment variable, "
                         "or pass --offline to use cached data only.")


def _llm(s: Settings, cache_only: bool = False):
    r = s.research
    return make_llm(r.provider, r.model, s.path(s.data.cache_dir), r.mock_hallucination_rate,
                    effort=r.effort, structured=r.structured_output, cache_only=cache_only)


def _research_flags(s: Settings, a) -> None:
    """Command-line overrides of the research settings (each also has a settings-file key)."""
    r = s.research
    if getattr(a, "model", None):
        r.model = a.model
    if getattr(a, "effort", None):
        r.effort = None if a.effort == "default" else a.effort
    if getattr(a, "structured", False):
        r.structured_output = True
    if getattr(a, "max_calls", None) is not None:
        if a.max_calls < 1:
            raise ValueError("--max-calls must be at least 1")
        r.max_calls_per_filing = a.max_calls
    if getattr(a, "concurrency", None) is not None:
        if a.concurrency < 1:
            raise ValueError("--concurrency must be at least 1")
        r.concurrency = a.concurrency


def _same_flags(a) -> str:
    """The research flags of this command, to repeat on the next one (same settings = same cache)."""
    parts = [f"{flag} {val}" for flag, val in (("--llm", a.llm), ("--model", a.model), ("--effort", a.effort),
                                                ("--max-calls", a.max_calls), ("--start", getattr(a, "start", None)),
                                                ("--end", getattr(a, "end", None))) if val is not None]
    if a.structured:
        parts.append("--structured")
    if a.offline:
        parts.append("--offline")
    if a.config != "config/settings.yaml":
        parts.append(f'--config "{a.config}"')
    return "".join(" " + p for p in parts)


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:  # no terminal to ask: do not spend
        return False


def _usage(s: Settings, llm) -> tuple[str, dict]:
    """A terminal line and a JSON record of what this command's LLM calls used and cost."""
    from .research.usage import describe, summarize
    override = (s.research.price_input_per_mtok, s.research.price_output_per_mtok)
    new = summarize(llm.new_usage(), override)
    cached = summarize([u for u in llm.log if u["cached"]], override)
    return describe(new, llm.hits), {"llm": llm.name, "new_calls": new, "cached_calls": cached}


def cmd_fetch(a) -> int:
    s, _, _, store = _setup(a.config)
    _preflight(s)
    end = date.fromisoformat(a.as_of) if a.as_of else date.today()
    cov = store.fetch_all(end, history=a.history)
    out = s.path(s.data.cache_dir) / "coverage.csv"
    cov.to_csv(out, index=False)
    bad = cov[(cov.filings < 2) | (cov.price_days < s.risk.min_days) | (cov.filings_with_sections < cov.filings)]
    print(f"\nChecked {int(cov.filings.sum())} filings for {len(cov)} names "
          f"({store.edgar.requests_made} SEC requests). Coverage written to {out}")
    if len(bad):
        print(f"{len(bad)} name(s) with gaps (they will be excluded or carry no view):")
        print(bad[["ticker", "filings", "filings_with_sections", "price_days", "issues"]].to_string(index=False))
    return 0


def run_once(s: Settings, ips, universe, store: DataStore, as_of: date, llm):
    from .report.memo import write_run
    store.load_prices(as_of)
    if store.adj.empty:
        raise SystemExit("No price data could be loaded; see data errors: " + json.dumps(store.errors)[:500])
    pipe = Pipeline(s, ips, universe, store, llm, load_overrides(s.path(s.overrides_file)))
    ts = store.adj.loc[:pd.Timestamp(as_of)].index[-1]
    tickers, _ = pipe.eligible(ts)
    px = store.close.loc[:ts].ffill().iloc[-1]
    w0, cash0, nav, outside = holdings_to_weights(load_holdings(s.path(s.holdings_file)), px, tickers,
                                                  s.portfolio_value)
    prop = pipe.propose(as_of, w0, cash0, nav, outside=outside, attribution=True)
    run = write_run(prop, s, llm, s.path(s.output_dir))
    return prop, run


def cmd_run(a) -> int:
    s, ips, universe, store = _setup(a.config, a.llm, a.offline, a)
    _preflight(s)
    as_of = date.fromisoformat(a.as_of) if a.as_of else date.today()
    try:
        llm = _llm(s, a.cache_only)
    except LLMError as e:
        print(f"LLM not available: {e}", file=sys.stderr)
        return 2
    prop, run = run_once(s, ips, universe, store, as_of, llm)
    tr = prop.trades()
    print(f"Status: {prop.status}")
    print(f"Views: {len(prop.views)}   trades: {(tr.action != 'HOLD').sum()}   "
          f"tracking error {prop.risk_before['tracking_error']:.2%} -> {prop.risk_after['tracking_error']:.2%}")
    print(_usage(s, llm)[0])
    print(f"Memo and audit trail: {run}/rebalance_memo.md")
    return 0


def cmd_approve(a) -> int:
    from .approval import ApprovalError, record_decision
    try:
        rec = record_decision(a.run, a.reviewer, a.decision, a.comment, a.acknowledge_waivers, a.exception_approver)
    except ApprovalError as e:
        print(f"Not recorded: {e}", file=sys.stderr)
        return 2
    print(f"Recorded: {rec['decision']} by {rec['reviewer']} at {rec['decided_at']}"
          + (f"; {rec['orders']} orders written to approved_orders.csv" if "orders" in rec else ""))
    return 0


def cmd_backtest(a) -> int:
    from .backtest.engine import run_backtest
    from .backtest.report import write_backtest
    s, ips, universe, store = _setup(a.config, a.llm, a.offline, a)
    _preflight(s)
    end = date.fromisoformat(a.end or s.backtest.end) if (a.end or s.backtest.end) else date.today()
    store.load_prices(end)
    try:
        main = _llm(s, a.cache_only)
    except LLMError as e:
        print(f"LLM not available: {e}", file=sys.stderr)
        return 2
    arms = {"llm_views": main} if s.research.provider != "mock" else {"keyword_views": main}
    if s.research.provider != "mock" and not a.no_keyword_baseline:
        arms["keyword_views"] = MockLLM()  # a no-LLM text baseline: is the model better than counting words?
    try:
        res = run_backtest(s, ips, universe, store, arms, a.start, a.end)
    except (LLMAccessError, CacheMiss):
        print(f"Backtest stopped. {_usage(s, main)[0]} (replies received so far are cached)", file=sys.stderr)
        raise
    out = write_backtest(res, s, s.path(s.output_dir) / "backtest", {k: v.name for k, v in arms.items()})
    line, usage = _usage(s, main)
    (out / "llm_usage.json").write_text(json.dumps(usage, indent=1))
    print(res.metrics[["ann_return", "ann_vol", "sharpe", "tracking_error", "info_ratio", "annual_turnover"]].round(4))
    print(line)
    for arm, v in res.tests["llm_failures"].items():
        if v["filing_dates"]:
            print(f"WARNING: LLM calls failed in {arm} for {v['filings']} filing(s) on {v['filing_dates']} "
                  f"filing-date(s); those names had no view there. See log.txt.")
    print(f"\nSummary: {out}/summary.md")
    return 0


def cmd_pilot(a) -> int:
    from .research.pilot import run_pilot
    s, ips, universe, store = _setup(a.config, a.llm, a.offline, a)
    _preflight(s)
    as_of = date.fromisoformat(a.as_of) if a.as_of else date.today()
    bt_end = a.end or s.backtest.end
    store.load_prices(max([as_of, date.today()] + ([date.fromisoformat(bt_end)] if bt_end else [])))
    models = [m.strip() for m in a.models.split(",") if m.strip()] if a.models else [s.research.model]
    efforts = [e.strip() for e in a.efforts.split(",") if e.strip()] if a.efforts else [s.research.effort or "default"]
    bad = [e for e in efforts if e != "default" and e not in EFFORTS]
    if bad:
        print(f"Unknown effort(s) {bad}: use default, {', '.join(EFFORTS)}", file=sys.stderr)
        return 2
    variants = [(m, None if e == "default" else e) for m in models for e in efforts]
    r = s.research

    def factory(model: str, effort: str | None):
        return make_llm(r.provider, model, s.path(s.data.cache_dir), r.mock_hallucination_rate, effort=effort,
                        structured=r.structured_output, cache_only=a.cache_only)

    try:
        df, out = run_pilot(s, ips, universe, store, variants, a.filings, as_of, factory,
                            window=None if a.no_projection else (a.start, a.end),
                            confirm=None if a.yes else _confirm)
    except LLMError as e:
        print(f"LLM not available: {e}", file=sys.stderr)
        return 2
    if df is None:
        print("Pilot cancelled; nothing was sent.")
        return 0
    show = [c for c in ("setting", "calls", "from_cache", "output_per_call", "cut_off", "cost_usd", "verified",
                        "dropped", "failed_filings", "rank_corr_with_first", "backtest_usd", "backtest_batch_usd")
            if c in df]
    print(df[show].to_string(index=False))
    spent = df["spent_now_usd"].dropna().sum()
    print(f"\nSpent on new calls in this pilot: about ${spent:.2f}. Details: {out}/pilot.md")
    return 0


def cmd_prefetch(a) -> int:
    from .backtest.engine import backtest_schedule
    from .research.batch import plan_calls, prefetch
    from .research.usage import summarize
    s, ips, universe, store = _setup(a.config, a.llm, a.offline, a)
    _preflight(s)
    last = a.as_of or a.end or s.backtest.end
    store.load_prices(date.fromisoformat(last) if last else date.today())
    try:
        llm = _llm(s)
    except LLMError as e:
        print(f"LLM not available: {e}", file=sys.stderr)
        return 2
    if a.as_of:
        dates = [store.adj.loc[:pd.Timestamp(a.as_of)].index[-1]]
        what = f"a live run on {dates[0].date()}"
    else:
        _, dates = backtest_schedule(s, store, a.start, a.end)
        what = f"a backtest with {len(dates)} decision dates ({s.backtest.rebalance} schedule)"
    print(f"Planning the LLM requests of {what} for {llm.name} (nothing is sent while planning)")
    override = (s.research.price_input_per_mtok, s.research.price_output_per_mtok)
    try:
        rep = prefetch(llm, lambda: plan_calls(s, ips, universe, store, dates, cache=llm), poll_seconds=a.poll,
                       wait=not a.no_wait, confirm=None if a.yes else _confirm, override=override)
    except KeyboardInterrupt:
        print("\nStopped waiting. Submitted batches keep running; run the same command again to collect them.")
        return 130
    if rep["local"]:
        print(f"The keyword reader is free: {rep['local']} replies were produced locally and cached.")
    if rep["succeeded"] or rep["failed"]:
        cost = summarize(rep["usage"], override)["cost_usd"]
        print(f"Collected {rep['succeeded']} replies at batch price ("
              + (f"est. ${cost:.2f}" if cost is not None else "cost unknown") + ")"
              + (f"; {rep['failed']} failed (a later run sends them live, or run prefetch again)" if rep["failed"]
                 else ""))
    if rep["pending"]:
        print(f"Still running: {', '.join(rep['pending'])}. Run the same command again later to collect.")
    elif rep["cancelled"]:
        print("Nothing was submitted.")
    else:
        flags = _same_flags(a)
        nxt = f"python -m llmbl run --as-of {a.as_of}{flags}" if a.as_of else \
            f"python -m llmbl backtest --cache-only{flags}"
        print(f"Every request this needs is cached. Next, with the same settings: {nxt}")
    return 0


def _filing_batch_status(new: list, days: pd.DatetimeIndex, as_of: date, s: Settings) -> str:
    """`rebalance: filings`: is the current batch of new filings still open, or is a rebalance due?
    Uses the same window rule as the backtest."""
    from .backtest.engine import batch_close, usable_day
    if not new:
        return "Filing schedule: no new 10-K or 10-Q since the last proposal; no rebalance due."
    k = s.backtest.batch_days
    opened = min(usable_day(days, f.filing_date, s.data.filing_lag_days) for f in new)
    close = batch_close(days, opened, k)
    if pd.Timestamp(as_of) >= close:
        head = (f"Filing batch complete: {len(new)} new filing(s) since the last proposal; the {k}-day window "
                f"opened {opened.date()} and closed {close.date()}. Rebalance now (`python -m llmbl run`).")
    else:
        head = (f"Filing batch open: {len(new)} new filing(s) so far; the {k}-day window closes {close.date()}. "
                f"Run `python -m llmbl run` on that date so that filings arriving meanwhile are included.")
    return "\n".join([head] + [f"  - {f.ref}" for f in new])


def cmd_monitor(a) -> int:
    """Refresh check between scheduled rebalances (ad hoc triggers)."""
    s, ips, universe, store = _setup(a.config, offline=a.offline)
    as_of = date.fromisoformat(a.as_of) if a.as_of else date.today()
    store.load_prices(as_of)
    runs = sorted(p for p in s.path(s.output_dir).glob("*/manifest.json"))
    if not runs:
        print("No previous proposal found; run `python -m llmbl run` first.")
        return 0
    last = json.loads(runs[-1].read_text())
    cutoff = date.fromisoformat(last["information_cutoff"])
    new = sorted((f for u in universe for f in store.filings(u.ticker) if cutoff < f.filing_date <= as_of),
                 key=lambda f: f.filing_date)
    by_filings = s.backtest.rebalance == "filings"
    triggers = [] if by_filings else [f"new filing: {f.ref}" for f in new]
    approved = runs[-1].parent / "approved_target_weights.csv"
    ts = store.adj.loc[:pd.Timestamp(as_of)].index[-1]
    rets = store.adj.pct_change(fill_method=None)
    since = rets.loc[pd.Timestamp(last["as_of"]):ts].iloc[1:]
    vol = rets.loc[:pd.Timestamp(last["as_of"])].iloc[-252:].std()
    if len(since):
        move = since.sum() - since.mean(axis=1).sum()  # move relative to the universe average
        z = move / (vol * len(since) ** 0.5)
        triggers += [f"large relative move since last proposal: {t} {move[t]:+.1%} ({z[t]:+.1f} sigma)"
                     for t in z.index if abs(z[t]) > a.sigma]
    if approved.exists() and len(since):
        tgt = pd.read_csv(approved, index_col=0)["weight"]
        drift = (tgt * (1 + since.sum().reindex(tgt.index).fillna(0)))
        drift = drift / (drift.sum() + (1 - tgt.sum())) - tgt
        worst = drift.abs().idxmax()
        if abs(drift[worst]) > a.drift:
            triggers.append(f"weight drift: {worst} is {drift[worst]:+.2%} from its approved target")
    print(f"Last proposal: {last['as_of']} (run {last['run_id']}, status {last['status']}); checked through {ts.date()}")
    if by_filings:
        print(_filing_batch_status(new, store.trading_days(), as_of, s))
    if triggers:
        print(f"{len(triggers)} trigger(s) - consider an ad hoc rebalance (`python -m llmbl run`):")
        for t in triggers:
            print("  -", t)
    elif not by_filings:
        print("No triggers: nothing new since the last proposal; wait for the scheduled rebalance.")
    return 0


def cmd_demo(a) -> int:
    from .backtest.engine import run_backtest
    from .backtest.report import write_backtest
    from .data.synthetic import generate
    info = generate(a.workspace, seed=a.seed, signal_strength=a.signal_strength)
    print(f"Synthetic workspace: {info['names']} fictional companies, {info['filings']} filings, "
          f"{info['days']} trading days, planted signal strength {info['signal_strength']}")
    cfg = str(Path(a.workspace) / "config" / "settings.yaml")
    s, ips, universe, store = _setup(cfg)
    llm = _llm(s)
    prop, run = run_once(s, ips, universe, store, date.fromisoformat(info["last_day"]), llm)
    print(f"Proposal: {prop.status}, {len(prop.views)} views -> {run}/rebalance_memo.md")
    if not a.skip_backtest:
        res = run_backtest(s, ips, universe, store, {"keyword_views": llm}, progress=lambda *_: None)
        out = write_backtest(res, s, s.path(s.output_dir) / "backtest", {"keyword_views": llm.name})
        print(res.metrics[["ann_return", "ann_vol", "sharpe", "tracking_error", "info_ratio"]].round(4))
        print(f"Backtest: {out}/summary.md")
    return 0


def cmd_dashboard(a) -> int:
    """Demonstration GUI: one self-contained HTML page for a run folder."""
    import webbrowser

    from .report.dashboard import write_dashboard
    s = load_settings(a.config)
    if a.run:
        run = Path(a.run)
    else:
        runs = sorted(s.path(s.output_dir).glob("*/manifest.json"))
        if not runs:
            print("No proposal found; run `python -m llmbl run` (or `demo`) first.", file=sys.stderr)
            return 2
        run = runs[-1].parent
    try:
        names = {u.ticker: u.name for u in load_universe(s.path(s.universe_file))}
    except (OSError, KeyError, TypeError):
        names = {}  # company names are a nicety; the page falls back to tickers
    backtest = Path(a.backtest) if a.backtest else run.parent / "backtest"
    out = write_dashboard(run, backtest=backtest, names=names)
    print(f"Dashboard: {out}")
    if not a.no_open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llmbl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, llm=False):
        p.add_argument("--config", default="config/settings.yaml")
        p.add_argument("--offline", action="store_true", help="use cached data only")
        if llm:
            p.add_argument("--llm", choices=["anthropic", "mock"], help="override research.provider")
            p.add_argument("--model", help="override research.model, e.g. claude-haiku-5-5")
            p.add_argument("--effort", choices=["default", *EFFORTS], help="override research.effort")
            p.add_argument("--structured", action="store_true",
                           help="the API enforces the findings JSON schema (research.structured_output)")
            p.add_argument("--max-calls", type=int, help="override research.max_calls_per_filing (1 is cheapest)")
            p.add_argument("--cache-only", action="store_true",
                           help="never make a new (paid) LLM call: stop if a reply is not cached")
            p.add_argument("--concurrency", type=int,
                           help="companies researched at once with the API (research.concurrency, default 4)")

    p = sub.add_parser("demo", help="synthetic end-to-end run, no network or API key")
    p.add_argument("--workspace", default="demo_workspace")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--signal-strength", type=float, default=0.5)
    p.add_argument("--skip-backtest", action="store_true")
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("fetch", help="download data into the cache")
    common(p)
    p.add_argument("--as-of")
    p.add_argument("--history", action="store_true", help="download every filing since history_start (for backtests)")
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("run", help="produce a rebalance proposal")
    common(p, llm=True)
    p.add_argument("--as-of", help="decision date YYYY-MM-DD (default today)")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("approve", help="record the human decision")
    p.add_argument("--run", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--decision", required=True, choices=["approve", "reject"])
    p.add_argument("--comment", default="")
    p.add_argument("--acknowledge-waivers", action="store_true")
    p.add_argument("--exception-approver", default="")
    p.set_defaults(fn=cmd_approve)
    p = sub.add_parser("backtest", help="walk-forward paper portfolios")
    common(p, llm=True)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--no-keyword-baseline", action="store_true")
    p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("pilot", help="try research settings on a few filings; measure tokens, project the backtest cost")
    common(p, llm=True)
    p.add_argument("--filings", type=int, default=10, help="how many companies' newest filings to research")
    p.add_argument("--models", help="comma-separated models to compare (default: research.model)")
    p.add_argument("--efforts", help="comma-separated efforts to compare, e.g. default,low")
    p.add_argument("--as-of", help="use the newest filings public on this date (default today)")
    p.add_argument("--start", help="backtest start, for the cost projection")
    p.add_argument("--end", help="backtest end, for the cost projection")
    p.add_argument("--no-projection", action="store_true", help="skip projecting the backtest cost")
    p.add_argument("--yes", action="store_true", help="do not ask before spending")
    p.set_defaults(fn=cmd_pilot)
    p = sub.add_parser("prefetch", help="send a backtest's LLM requests as one Message Batch (half price)")
    common(p, llm=True)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--as-of", help="plan one live run on this date instead of a backtest")
    p.add_argument("--poll", type=float, default=60, help="seconds between batch status checks")
    p.add_argument("--no-wait", action="store_true", help="submit and exit; run prefetch again to collect")
    p.add_argument("--yes", action="store_true", help="do not ask before submitting")
    p.set_defaults(fn=cmd_prefetch)
    p = sub.add_parser("monitor", help="check for rebalance triggers")
    common(p)
    p.add_argument("--as-of")
    p.add_argument("--sigma", type=float, default=3.0)
    p.add_argument("--drift", type=float, default=0.015)
    p.set_defaults(fn=cmd_monitor)
    p = sub.add_parser("dashboard", help="open a one-page GUI of a proposal (demonstration)")
    p.add_argument("--config", default="config/settings.yaml")
    p.add_argument("--run", help="run folder (default: the newest proposal in the output folder)")
    p.add_argument("--backtest", help="backtest folder (default: <output folder>/backtest, if present)")
    p.add_argument("--no-open", action="store_true", help="write the page without opening a browser")
    p.set_defaults(fn=cmd_dashboard)
    a = ap.parse_args(argv)
    from .data.edgar import DataUnavailable
    from .portfolio.optimizer import OptimizationError
    try:
        return a.fn(a)
    except (DataUnavailable, OptimizationError, FileNotFoundError, ValueError, LLMError, LLMAccessError,
            CacheMiss) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
