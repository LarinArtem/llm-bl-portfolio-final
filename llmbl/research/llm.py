"""LLM clients. The pipeline needs exactly one capability from a model:
text in, text out. No tools are ever passed, so a model that is talked into
misbehaving by a filing can do nothing except write text that then fails the
schema or the verification checks.

* ``AnthropicLLM``  the Claude API (needs ANTHROPIC_API_KEY); optional effort
                    level and API-enforced JSON schema, and it records the
                    token usage of every call
* ``MockLLM``       a deterministic keyword reader: offline runs, tests, and a
                    'no-LLM' text baseline for the backtest
* ``CachedLLM``     wraps either; identical prompts are answered from disk, so
                    re-runs and backtests are reproducible and free. Each cache
                    entry keeps the usage of the call that produced it, and a
                    cache-only mode refuses to make new (paid) calls
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Protocol

from ..fileio import write_atomic
from .diff import MARK_CLOSE, MARK_OPEN, SENTENCE
from .prompts import COMPACT_NOTE, TASK_EXTRACT, TASK_NARRATIVE

EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_FAILURES_IN_A_ROW = 8  # API calls that failed (each after the SDK's own retries) before a run gives up


class LLMError(RuntimeError):
    """One call failed. Research records it and carries on without that call's findings."""


class LLMAccessError(RuntimeError):
    """No later call can succeed: the API refused the key, the account (no
    credit) or the model, or calls kept failing. Deliberately not an LLMError:
    it stops the run instead of filling it with empty research."""


class CacheMiss(RuntimeError):
    """A cache-only run needed a reply that is not cached. Deliberately not an
    LLMError: it stops the run instead of being recorded as a failed call."""


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> str: ...


def cache_key(name: str, system: str, user: str, max_tokens: int) -> str:
    return hashlib.sha256("\x1e".join([name, system, user, str(max_tokens)]).encode()).hexdigest()


def text_of(msg) -> str:
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def usage_of(msg, model: str, batch: bool = False) -> dict:
    """Usage record of one API reply (the fields usage.py prices)."""
    u = getattr(msg, "usage", None)

    def get(k: str) -> int:
        return int(getattr(u, k, 0) or 0)

    return {"model": getattr(msg, "model", None) or model, "input_tokens": get("input_tokens"),
            "output_tokens": get("output_tokens"), "cache_read_input_tokens": get("cache_read_input_tokens"),
            "cache_creation_input_tokens": get("cache_creation_input_tokens"),
            "stop_reason": getattr(msg, "stop_reason", None), "batch": batch}


_FINDINGS_SCHEMA: dict | None = None


def findings_schema() -> dict:
    """JSON schema for structured outputs: the Finding template the pipeline
    validates, converted by the SDK to the subset the API enforces (range and
    length limits become descriptions; Pydantic still checks them afterwards)."""
    global _FINDINGS_SCHEMA
    if _FINDINGS_SCHEMA is None:
        from anthropic import transform_schema

        from .schema import FindingsReply
        _FINDINGS_SCHEMA = transform_schema(FindingsReply)
    return _FINDINGS_SCHEMA


class AnthropicLLM:
    def __init__(self, model: str, api_key: str | None = None, effort: str | None = None,
                 structured: bool = False, client=None):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise LLMError("pip install anthropic") from e
        if effort is not None and effort not in EFFORTS:
            raise LLMError(f"unknown effort {effort!r}; use one of {', '.join(EFFORTS)}")
        if client is None:
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise LLMError("ANTHROPIC_API_KEY is not set (or use research.provider: mock)")
            client = anthropic.Anthropic(api_key=key, max_retries=4, timeout=600.0)  # room for 16k-token replies
        self.client = client
        self._errors = (anthropic.APIError,)
        self._fatal = (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError)
        self.model, self.effort, self.structured = model, effort, structured
        # every setting that changes the request is part of the name, so cached replies never mix settings
        self.name = f"anthropic:{model}" + (f"@{effort}" if effort else "") + ("+schema" if structured else "")
        self.last_usage: dict | None = None
        self.failures_in_a_row = 0
        self._lock = threading.Lock()  # research calls from several threads at once

    def error_for(self, e: Exception) -> Exception:
        """What to raise for an API error: LLMAccessError when no later call can succeed
        (401/403/404, or a 400 saying the account has no credit), else LLMError."""
        if isinstance(e, self._fatal) or "credit balance" in str(e).lower():
            return LLMAccessError(f"the Anthropic API refused the request ({type(e).__name__}: {str(e)[:200]}). "
                                  "Every later call would fail the same way, so the run stops: check the API key, "
                                  "the account's credit and the model name.")
        return LLMError(f"Anthropic API error: {e}")

    def request(self, system: str, user: str, max_tokens: int) -> dict:
        """Messages API parameters of one call; the batch path sends exactly these."""
        params: dict = {"model": self.model, "max_tokens": max_tokens, "system": system,
                        "messages": [{"role": "user", "content": user}]}  # deliberately no `tools`
        config: dict = {}
        if self.effort:
            config["effort"] = self.effort
        if self.structured and system.startswith(TASK_EXTRACT):
            config["format"] = {"type": "json_schema", "schema": findings_schema()}
        if config:
            params["output_config"] = config
        return params

    def complete_with_usage(self, system: str, user: str, max_tokens: int = 4000) -> tuple[str, dict]:
        """The reply and its usage record together, so parallel calls cannot mix them up."""
        try:
            msg = self.client.messages.create(**self.request(system, user, max_tokens))
        except self._errors as e:
            err = self.error_for(e)
            with self._lock:
                self.failures_in_a_row += 1
                n = self.failures_in_a_row
            if isinstance(err, LLMError) and n >= MAX_FAILURES_IN_A_ROW:
                err = LLMAccessError(f"{n} API calls in a row failed, each after the SDK's own retries (last: "
                                     f"{str(e)[:200]}). Stopping rather than filling the run with empty research; "
                                     "the replies received so far are cached.")
            raise err from e
        with self._lock:
            self.failures_in_a_row = 0
        return text_of(msg), usage_of(msg, self.model)

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> str:
        text, self.last_usage = self.complete_with_usage(system, user, max_tokens)
        return text


class CachedLLM:
    def __init__(self, inner: LLMClient, cache_dir: str | Path, cache_only: bool = False):
        self.inner = inner
        self.name = inner.name
        self.dir = Path(cache_dir) / "llm"
        self.cache_only = cache_only
        self.hits = self.misses = 0
        self.log: list[dict] = []  # one record per call: its usage, plus `cached` and `prompt_chars`
        self._lock = threading.Lock()  # research may call from several threads at once

    def key(self, system: str, user: str, max_tokens: int) -> str:
        return cache_key(self.name, system, user, max_tokens)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def _load(self, key: str) -> dict | None:
        """The cached record, or None if there is none or it cannot be read (a
        damaged file counts as missing, so the call is made again and rewritten)."""
        try:
            rec = json.loads(self._path(key).read_text())
        except (OSError, ValueError):
            return None
        return rec if isinstance(rec, dict) and isinstance(rec.get("response"), str) else None

    def has(self, key: str) -> bool:
        return self._load(key) is not None

    def get(self, key: str) -> str | None:
        """The cached reply, or None."""
        rec = self._load(key)
        return None if rec is None else rec["response"]

    def put(self, key: str, response: str, usage: dict | None = None) -> None:
        write_atomic(self._path(key), json.dumps({"model": self.name, "response": response, "usage": usage}))

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> str:
        key = self.key(system, user, max_tokens)
        rec = self._load(key)
        if rec is not None:
            with self._lock:
                self.hits += 1
                self.log.append({**(rec.get("usage") or {}), "cached": True})
            return rec["response"]
        if self.cache_only:
            raise CacheMiss(f"{self.name}: a reply is not in the cache and --cache-only forbids new calls. "
                            "Run `prefetch` with the same settings first, or drop --cache-only.")
        with_usage = getattr(self.inner, "complete_with_usage", None)
        out, usage = with_usage(system, user, max_tokens) if with_usage else \
            (self.inner.complete(system, user, max_tokens), None)
        usage = {**usage, "prompt_chars": len(system) + len(user)} if usage else None
        self.put(key, out, usage)
        with self._lock:
            self.misses += 1
            self.log.append({**(usage or {}), "cached": False})
        return out

    def new_usage(self) -> list[dict]:
        return [u for u in self.log if not u["cached"]]

    def stored_usage(self) -> list[dict]:
        """Usage of every cached reply made with this client's settings (for cost projections)."""
        out = []
        for p in self.dir.glob("*/*.json"):
            try:
                rec = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if rec.get("model") == self.name and rec.get("usage"):
                out.append(rec["usage"])
        return out


# ------------------------------------------------------------------ mock reader
# (phrase, weight, category). Deliberately small and generic; it is a stand-in
# and a baseline, not a model of language.
_NEG = [
    ("weaker demand", 1.5, "demand_revenue"), ("order cancellations", 1.0, "demand_revenue"),
    ("inventory reductions", 0.5, "demand_revenue"), ("softer order", 1.0, "demand_revenue"),
    ("lowered our", 1.5, "guidance_outlook"), ("under pressure", 1.0, "guidance_outlook"),
    ("pricing pressure", 1.0, "margins_costs"), ("higher input costs", 1.0, "margins_costs"),
    ("unfavorable", 0.5, "margins_costs"), ("subpoena", 2.0, "legal_regulatory"),
    ("investigation", 1.0, "legal_regulatory"), ("fines", 0.5, "legal_regulatory"),
    ("waiver of", 1.5, "liquidity_leverage"), ("accelerate repayment", 1.5, "liquidity_leverage"),
    ("increased our total debt", 1.0, "liquidity_leverage"), ("substantial doubt", 3.0, "liquidity_leverage"),
    ("going concern", 3.0, "liquidity_leverage"), ("material weakness", 2.0, "accounting_controls"),
    ("restatement", 2.0, "accounting_controls"), ("impairment", 1.5, "accounting_controls"),
    ("restructuring", 1.0, "operations_supply_chain"), ("workforce reduction", 1.0, "operations_supply_chain"),
    ("recall", 1.0, "operations_supply_chain"), ("material adverse effect", 0.5, "other"),
    ("default", 1.0, "liquidity_leverage"), ("downgrade", 1.5, "liquidity_leverage"),
    ("loss of a significant customer", 2.0, "demand_revenue"), ("decline in", 0.5, "demand_revenue"),
]
_POS = [
    ("strong customer demand", 1.5, "demand_revenue"), ("higher unit volumes", 1.0, "demand_revenue"),
    ("raised our", 1.5, "guidance_outlook"), ("growth in backlog", 1.0, "guidance_outlook"),
    ("improved profitability", 0.5, "guidance_outlook"), ("productivity improvements", 1.0, "margins_costs"),
    ("favorable pricing", 1.0, "margins_costs"), ("upgraded", 1.5, "liquidity_leverage"),
    ("ahead of schedule", 1.0, "liquidity_leverage"), ("strengthened", 0.5, "liquidity_leverage"),
    ("closed without", 2.0, "legal_regulatory"), ("settled", 0.5, "legal_regulatory"),
    ("record revenue", 1.5, "demand_revenue"), ("market share gains", 1.0, "competition"),
]
_METRIC_PATTERNS = [
    (re.compile(r"(net sales|revenues?) (increased|decreased)", re.I), "revenue"),
    (re.compile(r"operating margin (expanded|contracted)", re.I), "operating_margin"),
]
_PASSAGE = re.compile(r'<passage id="([^"]+)" section="([^"]+)" change="([^"]+)">\n(.*?)\n</passage>', re.S)
_SENT = SENTENCE  # the same sentence split the compact prompts use
_MARKED = re.compile(f"{MARK_OPEN}(.*?){MARK_CLOSE}")


def _score(sentence: str) -> tuple[float, str]:
    low, total, best_w, cat = sentence.lower(), 0.0, 0.0, "other"
    for lex, sign in ((_NEG, -1), (_POS, 1)):
        for phrase, w, c in lex:
            if phrase in low:
                total += sign * w
                if w > best_w:
                    best_w, cat = w, c
    return total, cat


class MockLLM:
    """Keyword reader that speaks the same JSON as the real model."""

    def __init__(self, hallucination_rate: float = 0.0):
        self.rate = hallucination_rate
        self.name = "mock:lexicon-v1" + (f"+h{hallucination_rate}" if hallucination_rate else "")

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> str:
        if TASK_NARRATIVE in system:
            from ..report.narrative import template_narrative
            facts = json.loads(user.split("<facts>")[1].split("</facts>")[0])
            return template_narrative(facts)
        findings = []
        compact = COMPACT_NOTE in user
        for pid, _section, kind, body in _PASSAGE.findall(user):
            new = old = ""
            for line in body.split("\n"):
                if line.startswith("NEW: "):
                    new = line[5:]
                elif line.startswith("OLD: "):
                    old = line[5:]
            marked = _MARKED.findall(new)
            new = new.replace(MARK_OPEN, "").replace(MARK_CLOSE, "")
            # score only what actually changed: sentences present on one side and not the other (in a compact
            # prompt the changed new sentences are marked, and OLD already holds only the removed ones)
            new_s, old_s = _SENT.split(new) if new else [], _SENT.split(old) if old else []
            fresh = marked if compact and kind == "modified" else [s for s in new_s if s not in old_s]
            gone = [s for s in old_s if s not in new_s]
            scored = [(sc, cat, s, "new") for s in fresh for sc, cat in [_score(s)] if sc]
            scored += [(-0.5 * sc, cat, s, "old") for s in gone for sc, cat in [_score(s)] if sc]
            net = sum(x[0] for x in scored)
            if abs(net) < 1.0 or not scored:
                continue
            _, cat, sent, side = max(scored, key=lambda x: abs(x[0]) if x[0] * net > 0 else -1)
            claim = None
            for pat, metric in _METRIC_PATTERNS:
                m = pat.search(sent) if side == "new" else None  # old wording describes the prior period
                if m:
                    claim = {"metric": metric,
                             "direction": "up" if m.group(m.lastindex).lower() in ("increased", "expanded") else "down"}
            quote = sent[:380]
            h = int(hashlib.sha256((pid + new + old).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if h < self.rate:  # simulate the two failure modes the checks exist for
                if claim and h < self.rate / 2:
                    claim["direction"] = "down" if claim["direction"] == "up" else "up"
                else:
                    quote = "Management stated that results exceeded all expectations and guidance was raised substantially."
            findings.append({
                "category": cat, "change_type": kind, "direction": "positive" if net > 0 else "negative",
                "materiality": int(min(5, max(1, round(abs(net) + 0.5)))), "horizon": "medium",
                "confidence": round(min(0.9, 0.45 + 0.1 * abs(net)), 2),
                "summary": f"{'Favourable' if net > 0 else 'Adverse'} change in {cat.replace('_', ' ')} disclosure ({kind}).",
                "evidence": [{"passage_id": pid, "quote": quote}], "metric_claim": claim})
        findings.sort(key=lambda f: -f["materiality"])
        return json.dumps({"findings": findings[:10]})


def make_llm(provider: str, model: str, cache_dir: str | Path, hallucination_rate: float = 0.0,
             effort: str | None = None, structured: bool = False, cache_only: bool = False) -> CachedLLM:
    if provider == "mock":
        inner: LLMClient = MockLLM(hallucination_rate)
    elif provider == "anthropic":
        inner = AnthropicLLM(model, effort=effort, structured=structured)
    else:
        raise LLMError(f"unknown research.provider {provider!r} (use 'anthropic' or 'mock')")
    return CachedLLM(inner, cache_dir, cache_only=cache_only)
