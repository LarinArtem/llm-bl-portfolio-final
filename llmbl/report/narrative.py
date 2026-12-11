"""Stage 6: the narrative paragraph of the rebalance memo.

The LLM is given a fact sheet of already-computed, already-formatted values
and asked to write prose around them. Its draft is accepted only if every
number in it appears in the fact sheet; otherwise the deterministic template
below is used and the memo says so. The model explains the proposal; it
cannot change it.
"""
from __future__ import annotations

import json
import re

from ..research.llm import CacheMiss, LLMAccessError, LLMClient, LLMError
from ..research.prompts import NARRATIVE_SYSTEM, build_narrative_prompt

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {m.group().replace(",", "").rstrip(".") for m in _NUM.finditer(text)}


def numbers_grounded(narrative: str, facts: dict) -> list[str]:
    """Numbers in the narrative that are not in the fact sheet (empty = pass)."""
    allowed = _numbers(json.dumps(facts, default=str)) | {"10"}  # "10-K" / "10-Q" are not figures
    return sorted(n for n in _numbers(narrative) if n not in allowed)


def template_narrative(f: dict) -> str:
    parts = [f"As of {f['as_of']}, using filings public by {f['information_cutoff']}, the pipeline reviewed "
             f"{f['names_reviewed']} companies and formed {f['views']} views from {f['findings_verified']} verified "
             f"findings; findings that failed verification and were discarded: {f['findings_dropped']}."]
    if f["views"] == 0:
        parts.append("With no views, expected returns equal the benchmark-implied prior and trading only moves "
                     "the portfolio toward the benchmark and inside its limits.")
    if f["top_buys"]:
        parts.append("Largest increases: " + ", ".join(f"{x['ticker']} ({x['trade']})" for x in f["top_buys"]) + ".")
    if f["top_sells"]:
        parts.append("Largest reductions: " + ", ".join(f"{x['ticker']} ({x['trade']})" for x in f["top_sells"]) + ".")
    if f["view_drivers"]:
        d = f["view_drivers"][0]
        parts.append(f"The strongest view is {d['ticker']} ({d['alpha']} alpha versus prior): {d['evidence']}")
    parts.append(f"One-way turnover is {f['turnover']} at an estimated cost of {f['estimated_cost']}. Ex-ante "
                 f"tracking error moves from {f['tracking_error_before']} to {f['tracking_error_after']} and "
                 f"portfolio volatility from {f['volatility_before']} to {f['volatility_after']}.")
    parts.append(f"Pre-trade compliance result: {f['compliance']}.")
    if f["attention"]:
        parts.append("Items needing the reviewer's attention: " + "; ".join(f["attention"]) + ".")
    return " ".join(parts)


def write_narrative(facts: dict, llm: LLMClient | None) -> tuple[str, str]:
    """Returns (text, provenance label)."""
    if llm is not None:
        try:
            text = llm.complete(NARRATIVE_SYSTEM, build_narrative_prompt(facts), 700).strip()
            bad = numbers_grounded(text, facts)
            if text and not bad:
                return text, f"drafted by {llm.name}; all figures matched to the fact sheet"
            reason = f"draft contained figures not in the fact sheet ({', '.join(bad[:5])})" if bad else "empty draft"
        except (LLMError, LLMAccessError, CacheMiss, KeyError, IndexError, ValueError) as e:  # CacheMiss: --cache-only
            reason = f"LLM unavailable ({type(e).__name__})"
        return template_narrative(facts), f"template text ({reason})"
    return template_narrative(facts), "template text (no LLM configured)"
