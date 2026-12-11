"""`pilot`: try research settings on a handful of filings before paying for a backtest.

For each setting (model x effort) it researches the same filings and reports
what the calls used and cost, how much of what the model said survived the
checks, how far its scores agree with the first setting, and what the whole
backtest would cost at that setting, with and without the batch discount.
Replies are cached, so re-running a pilot, or later the backtest, does not pay
for the same requests again.
"""
from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from typing import Callable

import numpy as np
import pandas as pd

from ..pipeline import Pipeline
from ..views.mapping import raw_scores
from .batch import plan_calls
from .extract import retry_max_tokens
from .llm import AnthropicLLM, CachedLLM
from .usage import project, summarize

MONEY = {"cost_usd", "spent_now_usd", "cost_per_filing", "backtest_usd", "backtest_batch_usd"}


def choose_filings(pipe: Pipeline, store, ts: pd.Timestamp, cutoff: date, n: int, max_age: int) -> list[str]:
    """Up to `n` eligible companies with a recent comparable pair of filings,
    taken one sector at a time so the sample is not all banks or all tech."""
    tickers, _ = pipe.eligible(ts)
    by_sector: dict[str, list[str]] = {}
    for t in tickers:
        by_sector.setdefault(pipe.sec[t].sector, []).append(t)
    queues = [v for _, v in sorted(by_sector.items())]
    order = [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]
    out = []
    for t in order:
        pair = store.latest_pair(t, cutoff)
        if pair and (ts.date() - pair[0].filing_date).days <= max_age:
            out.append(t)
        if len(out) == n:
            break
    return out


def _agreement(a: pd.Series, b: pd.Series) -> dict:
    """How far a setting's company scores agree with the first setting's."""
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return {"same_sign_as_first": None, "rank_corr_with_first": None}
    x, y = a[common], b[common]
    same = float((np.sign(x) == np.sign(y)).mean())
    rc = float(x.corr(y, method="spearman")) if x.std() > 0 and y.std() > 0 else float("nan")
    return {"same_sign_as_first": round(same, 2), "rank_corr_with_first": None if rc != rc else round(rc, 2)}


def run_pilot(s, ips, universe, store, variants: list[tuple[str, str | None]], n_filings: int, as_of: date,
              llm_factory: Callable[[str, str | None], CachedLLM], window: tuple | None = (None, None),
              confirm: Callable[[str], bool] | None = None, progress=print):
    """`variants` are (model, effort) pairs; `llm_factory(model, effort)` builds the
    cached client for one. `window` is the backtest (start, end) whose cost is
    projected, or None to skip that. Returns (table, folder), or (None, None)
    if the pilot was not confirmed."""
    from ..backtest.engine import backtest_schedule
    ts = store.adj.loc[:pd.Timestamp(as_of)].index[-1]
    base = Pipeline(s, ips, universe, store, None)
    cutoff = base.cutoff(ts)
    chosen = choose_filings(base, store, ts, cutoff, n_filings, s.data.max_filing_age_days)
    if not chosen:
        raise ValueError(f"no eligible company has a recent comparable pair of filings at {ts.date()}; "
                         f"run `fetch` first")
    progress(f"Pilot as of {ts.date()}: {len(chosen)} filings ({', '.join(chosen)}), {len(variants)} setting(s)")
    override = (s.research.price_input_per_mtok, s.research.price_output_per_mtok)
    llms, seen = [], set()
    for m, e in variants:  # settings that build the same client (the keyword reader ignores model and effort)
        llm = llm_factory(m, e)
        if llm.name not in seen:
            seen.add(llm.name)
            llms.append((m, e, llm))
    if len(llms) < len(variants):
        progress(f"  {len(variants) - len(llms)} setting(s) dropped as identical to another "
                 f"(comparing settings needs the anthropic provider)")

    paid = [(m, l) for m, _, l in llms if isinstance(l.inner, AnthropicLLM)]
    if paid:  # say what the pilot may cost before anything is sent
        n_new, upper, unknown = 0, 0.0, False
        retry = retry_max_tokens(s.research.max_tokens)
        for m, l in paid:
            todo = plan_calls(s, ips, universe, store, [ts], cache=l, tickers=chosen)
            est = project([c.chars for c in todo], s.research.max_tokens, m, [], override, retry_max_tokens=retry)
            n_new += len(todo)
            unknown |= est["upper_usd"] is None
            upper += est["upper_usd"] or 0.0
        progress(f"The pilot sends {n_new} new request(s): at most ${upper:.2f}, even if every reply used all "
                 f"{s.research.max_tokens} output tokens and had to be asked again (with up to {retry})"
                 + (" (some models have no price; see usage.py)" if unknown else "") + ".")
        if n_new and confirm is not None and not confirm("Run the pilot?"):
            return None, None

    bt_chars = None
    if window is not None:
        progress("Planning the backtest's requests to project its cost (no LLM calls; reads every filing "
                 "in the window, so run `fetch --history` first)")
        try:
            _, dates = backtest_schedule(s, store, *window)
            bt_chars = [c.chars for c in plan_calls(s, ips, universe, store, dates)]
        except ValueError as e:
            progress(f"  no projection: {e}")

    rows, scores, first = [], {}, None
    for m, e, llm in llms:
        label = f"{m} / effort {e or 'default'}" if isinstance(llm.inner, AnthropicLLM) else llm.name
        progress(f"Researching with {label}")
        res, _ = Pipeline(s, ips, universe, store, llm).research(chosen, ts.date(), cutoff)
        fs = [f for r in res.values() for f in r.findings]
        dropped = Counter(f.drop_reason for f in fs if f.status == "dropped" and f.drop_reason != "duplicate")
        used, new = summarize(llm.log, override), summarize(llm.new_usage(), override)
        scores[label] = raw_scores(res, s.views.min_materiality)["raw"] if res else pd.Series(dtype=float)
        row = {"setting": label, "filings": len(res), "calls": used["calls"], "from_cache": llm.hits,
               "input_tokens": used["input_tokens"], "output_tokens": used["output_tokens"],
               "output_per_call": round(used["output_tokens"] / used["metered_calls"]) if used["metered_calls"] else None,
               "cut_off": used["max_tokens_stops"], "cost_usd": used["cost_usd"], "spent_now_usd": new["cost_usd"],
               "cost_per_filing": used["cost_usd"] / len(res) if used["cost_usd"] is not None and res else None,
               "verified": sum(f.status == "verified" for f in fs), "dropped": sum(dropped.values()),
               "drop_reasons": "; ".join(f"{k} {v}" for k, v in dropped.most_common()),
               "failed_filings": sum(r.status == "llm_failed" for r in res.values()),
               "schema_rejects": sum(i.startswith("finding_rejected_schema") for r in res.values() for i in r.issues)}
        if first is None:
            first = label
        else:
            row.update(_agreement(scores[first], scores[label]))
        if bt_chars is not None:
            measured = [u for u in llm.log if u.get("model")]
            row["backtest_calls"] = len(bt_chars)
            for col, batch in (("backtest_usd", False), ("backtest_batch_usd", True)):
                if not isinstance(llm.inner, AnthropicLLM):
                    row[col] = 0.0
                    continue
                est = project(bt_chars, s.research.max_tokens, m, measured, override, batch)
                row[col] = est["typical_usd"] if est["typical_usd"] is not None else est["upper_usd"]
        rows.append(row)

    df = pd.DataFrame(rows)
    out = s.path(s.output_dir) / f"pilot_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pilot.csv", index=False)
    (out / "pilot.md").write_text(_markdown(df, chosen, store, cutoff, ts, bt_chars))
    return df, out


def _cell(col: str, v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    if col in MONEY:
        return f"${v:,.2f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


def _markdown(df: pd.DataFrame, chosen: list[str], store, cutoff: date, ts: pd.Timestamp,
              bt_chars: list[int] | None) -> str:
    cols = [("Setting", "setting"), ("Calls", "calls"), ("Input tokens", "input_tokens"),
            ("Output tokens", "output_tokens"), ("Output per call", "output_per_call"),
            ("Cut off at max_tokens", "cut_off"), ("Cost of these calls", "cost_usd"),
            ("Per filing", "cost_per_filing"), ("Verified findings", "verified"), ("Dropped", "dropped"),
            ("Failed filings", "failed_filings")]
    if "same_sign_as_first" in df:
        cols += [("Same sign as first", "same_sign_as_first"), ("Rank corr. with first", "rank_corr_with_first")]
    if "backtest_usd" in df:
        cols += [("Backtest", "backtest_usd"), ("Backtest with batch", "backtest_batch_usd")]
    pairs = {t: store.latest_pair(t, cutoff) for t in chosen}
    L = [f"# Pilot: research settings on {len(chosen)} filings (as of {ts.date()})", "",
         "Filings: " + "; ".join(f"{t} {p[0].form} filed {p[0].filing_date}" for t, p in pairs.items() if p), "",
         "| " + " | ".join(h for h, _ in cols) + " |", "|" + "|".join(" --- " for _ in cols) + "|"]
    for r in df.to_dict("records"):
        L.append("| " + " | ".join(_cell(c, r.get(c)) for _, c in cols) + " |")
    L += ["", "## How to read this", "",
          "- *Cost of these calls* prices every call at list price, including any answered from the cache "
          "(those cost nothing this time). Estimates from token counts; the Claude Console is authoritative.",
          "- A cheaper setting is safe for the backtest if it keeps about as many verified findings, adds no "
          "failed filings or cut-off replies, and its company scores rank like the first setting's "
          "(*Rank corr. with first* near 1).",
          "- *Cut off at max_tokens*: replies truncated before the JSON was complete. Lower the effort or raise "
          "`research.max_tokens`.",
          "- Dropped findings by reason are in pilot.csv (`drop_reasons`)."]
    if bt_chars is not None:
        L.append(f"- *Backtest*: the {len(bt_chars)} requests the backtest will send (planned without calling the "
                 "model), with input tokens scaled by the tokens-per-character ratio measured here and output "
                 "tokens by the measured mean per call. Replies already cached would cost nothing.")
    return "\n".join(L) + "\n"
