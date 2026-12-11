"""Message Batches: pay half price for the LLM calls a backtest (or a live run) will make.

    python -m llmbl prefetch                   # plan, submit, wait, store the replies
    python -m llmbl backtest --cache-only      # same settings: every reply comes from the cache

1. plan     run the research stage over the run's decision dates with a planning
            client that returns cached replies where there are any and records
            every other request. It is the run's own code path, so the prompts
            and cache keys are identical, and nothing is sent.
2. submit   the recorded requests as one Message Batch (half the list price).
3. collect  the results into the LLM cache, each marked as batch-priced.

Planning again after collecting finds the few follow-up requests a run would
make (a reply that did not parse is retried with a reminder); they go in a
second, small batch. A batch keeps running on Anthropic's side if this command
is interrupted; running it again collects that batch instead of submitting the
same requests twice.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from ..fileio import write_atomic
from ..pipeline import Pipeline
from .llm import AnthropicLLM, CachedLLM, LLMAccessError, LLMError, MockLLM, cache_key, text_of, usage_of
from .usage import Override, project

MAX_BATCH_REQUESTS = 100_000
EMPTY_REPLY = '{"findings": []}'


@dataclass
class PlannedCall:
    key: str
    system: str
    user: str
    max_tokens: int

    @property
    def chars(self) -> int:
        return len(self.system) + len(self.user)


class PlanningLLM:
    """Stands in for the real client while planning. Cached replies are
    returned as they are; any other request is recorded and answered with an
    empty findings list, so research moves on without sending anything."""

    def __init__(self, name: str, cache: CachedLLM | None = None):
        self.name, self.cache = name, cache
        self.calls: dict[str, PlannedCall] = {}

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> str:
        key = cache_key(self.name, system, user, max_tokens)
        cached = self.cache.get(key) if self.cache is not None else None
        if cached is not None:
            return cached
        self.calls.setdefault(key, PlannedCall(key, system, user, max_tokens))
        return EMPTY_REPLY


def plan_calls(s, ips, universe, store, dates, cache: CachedLLM | None = None, name: str = "plan",
               tickers: list[str] | None = None) -> list[PlannedCall]:
    """The research requests a run over `dates` will make that are not cached yet.

    With `cache`, the keys are that client's cache keys. Without it, only the
    prompts matter (for sizing a cost estimate). `tickers` restricts the
    research to those names (the pilot); by default every eligible name is
    researched on each date, as the backtest does."""
    llm = PlanningLLM(cache.name if cache is not None else name, cache)
    pipe = Pipeline(s, ips, universe, store, llm)
    for d in dates:
        ts = store.adj.loc[:pd.Timestamp(d)].index[-1]
        names = tickers if tickers is not None else pipe.eligible(ts)[0]
        pipe.research(names, ts.date(), pipe.cutoff(ts))
    return list(llm.calls.values())


class _Pending:
    """Submitted batches not yet collected, so an interrupted prefetch resumes."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.data: dict = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError) as e:  # never guess: an empty list would submit (and pay for) them again
            raise LLMError(f"{path} cannot be read ({e}). It lists batches submitted earlier: repair it, or "
                           f"delete it if those batches were already collected") from e

    def _save(self) -> None:
        write_atomic(self.path, json.dumps(self.data, indent=1))

    def add(self, batch_id: str, name: str, calls: list[PlannedCall]) -> None:
        self.data[batch_id] = {"name": name, "submitted": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "chars": {c.key: c.chars for c in calls}}
        self._save()

    def remove(self, batch_id: str) -> None:
        self.data.pop(batch_id, None)
        self._save()

    def batches(self, name: str) -> list[str]:
        return [b for b, v in self.data.items() if v["name"] == name]

    def keys(self, name: str) -> set[str]:
        return {k for v in self.data.values() if v["name"] == name for k in v["chars"]}


def _estimate_line(todo: list[PlannedCall], est: dict, follow_up: bool) -> str:
    what = "follow-up requests (replies that did not parse are asked again)" if follow_up else "requests"
    if est["typical_usd"] is not None:
        cost = (f"about ${est['typical_usd']:.2f} at batch price (output measured on {est['measured_calls']} "
                f"earlier calls; at most ${est['upper_usd']:.2f})")
    elif est["upper_usd"] is not None:
        cost = (f"at most ${est['upper_usd']:.2f} at batch price, if every reply used all of max_tokens "
                f"(run `pilot` first for a typical figure)")
    else:
        cost = "cost unknown for this model (set research.price_input_per_mtok / price_output_per_mtok)"
    return f"{len(todo)} {what}, about {est['input_tokens']:,} input tokens: {cost}"


def _submit(client, inner: AnthropicLLM, calls: list[PlannedCall]) -> str:
    if len(calls) > MAX_BATCH_REQUESTS:
        raise LLMError(f"{len(calls)} requests exceed one batch ({MAX_BATCH_REQUESTS}); shorten the window")
    requests = [{"custom_id": c.key, "params": inner.request(c.system, c.user, c.max_tokens)} for c in calls]
    try:
        return client.messages.batches.create(requests=requests).id
    except inner._errors as e:
        err = inner.error_for(e)
        raise (err if isinstance(err, LLMAccessError) else LLMError(f"could not submit the batch: {e}")) from e


def _collect(client, llm: CachedLLM, inner: AnthropicLLM, batch_id: str, pending: _Pending, report: dict,
             poll_seconds: float, progress, sleep, block: bool) -> bool:
    """Wait for a batch (if `block`) and store its replies. False if it is still running."""
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        done = rc.succeeded + rc.errored + rc.canceled + rc.expired
        if not block:
            progress(f"Batch {batch_id} is still running ({done} of {done + rc.processing} done); "
                     f"run `prefetch` again later to collect it.")
            return False
        progress(f"Batch {batch_id}: {done} of {done + rc.processing} done; checking again in "
                 f"{poll_seconds:.0f}s (Ctrl+C is safe: the batch keeps running, run prefetch again to collect)")
        sleep(poll_seconds)
    chars = pending.data.get(batch_id, {}).get("chars", {})
    for r in client.messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            msg = r.result.message
            usage = {**usage_of(msg, inner.model, batch=True), "prompt_chars": chars.get(r.custom_id)}
            llm.put(r.custom_id, text_of(msg), usage)
            report["succeeded"] += 1
            report["usage"].append(usage)
        else:
            report["failed"] += 1  # errored / canceled / expired: a later run sends it live, or prefetch again
    pending.remove(batch_id)
    return True


def prefetch(llm: CachedLLM, plan: Callable[[], list[PlannedCall]], *, client=None, poll_seconds: float = 60,
             wait: bool = True, confirm: Callable[[str], bool] | None = None, override: Override = (None, None),
             progress=print, sleep=time.sleep, max_rounds: int = 3) -> dict:
    """Fill `llm`'s cache with every reply `plan()` says a run needs, via Message Batches.

    `confirm`, if given, is asked before each batch is submitted (with a cost
    estimate already printed). The keyword reader is free, so for it the
    replies are produced locally instead."""
    report = {"batches": [], "submitted": 0, "succeeded": 0, "failed": 0, "local": 0, "usage": [],
              "pending": [], "cancelled": False}
    inner = llm.inner
    if isinstance(inner, MockLLM):
        for _ in range(max_rounds):
            todo = plan()
            if not todo:
                break
            for c in todo:
                llm.complete(c.system, c.user, c.max_tokens)
            report["local"] += len(todo)
        return report
    if not isinstance(inner, AnthropicLLM):
        raise LLMError(f"prefetch needs the anthropic provider, not {llm.name}")
    client = client or inner.client
    pending = _Pending(llm.dir / "batches.json")
    for bid in pending.batches(llm.name):  # collect what an earlier, interrupted prefetch submitted
        progress(f"Found batch {bid}, submitted earlier with these settings")
        if not _collect(client, llm, inner, bid, pending, report, poll_seconds, progress, sleep, block=wait):
            report["pending"].append(bid)
    if report["pending"]:
        return report
    for rnd in range(max_rounds):
        busy = pending.keys(llm.name)
        todo = [c for c in plan() if c.key not in busy]
        if not todo:
            break
        est = project([c.chars for c in todo], max(c.max_tokens for c in todo), inner.model, llm.stored_usage(),
                      override, batch=True)
        progress(_estimate_line(todo, est, follow_up=rnd > 0))
        if confirm is not None and not confirm("Submit this batch?"):
            report["cancelled"] = True
            break
        bid = _submit(client, inner, todo)
        pending.add(bid, llm.name, todo)
        report["batches"].append(bid)
        report["submitted"] += len(todo)
        progress(f"Submitted batch {bid} ({len(todo)} requests). Most batches finish within an hour; "
                 f"the limit is 24 hours.")
        if not _collect(client, llm, inner, bid, pending, report, poll_seconds, progress, sleep, block=wait):
            report["pending"].append(bid)
            break
    return report
