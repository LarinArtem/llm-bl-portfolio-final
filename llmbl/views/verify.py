"""Stage 4a: deterministic checks on every LLM finding.

A finding only reaches the portfolio model if code, not a model, can confirm:

1. it cites at least one passage that was really shown to the LLM;
2. the quoted text really appears in that passage (verbatim, or with at most
   10% of its words differing, which tolerates a dropped comma, not a paraphrase);
3. the cited passage was not flagged as a possible prompt injection;
4. its source filing was public before the information cutoff;
5. any claim about a reported figure agrees with the company's XBRL data;
6. it is not a duplicate of a stronger finding on the same passage.

Failures are dropped and kept in the audit trail with the reason.
"""
from __future__ import annotations

import re
from datetime import date
from difflib import SequenceMatcher

from ..data.fundamentals import Fundamentals
from ..research.extract import ResearchResult
from ..research.schema import FindingRecord

MIN_QUOTE_TOKENS = 5
FUZZY_THRESHOLD = 0.90
_NORM = re.compile(r"[^a-z0-9]+")
_INNER = re.compile(r"(?<=[A-Za-z0-9])[.,'\u2019](?=[A-Za-z0-9])")


def normalize(text: str) -> str:
    """Lower-case words only. Punctuation inside a token is removed first so
    that 'U.S.' and 'US', or '1,200.5' and '1200.5', compare equal."""
    return _NORM.sub(" ", _INNER.sub("", text).lower()).strip()


def quote_supported(quote: str, source: str) -> tuple[bool, float]:
    """Is `quote` present in `source`? Returns (supported, share of the quote's
    words found as one contiguous run)."""
    q, s = normalize(quote), normalize(source)
    qt = q.split()
    if len(qt) < MIN_QUOTE_TOKENS:
        return False, 0.0
    if q in s:
        return True, 1.0
    st = s.split()
    m = SequenceMatcher(None, qt, st, autojunk=False).find_longest_match(0, len(qt), 0, len(st))
    share = m.size / len(qt)
    return share >= FUZZY_THRESHOLD, round(share, 3)


def verify_findings(res: ResearchResult, fundamentals: Fundamentals, cutoff: date) -> list[FindingRecord]:
    """Set status / drop_reason / checks on each finding of `res` (in place)."""
    sent = set(res.sent_ids)
    seen: dict[tuple, FindingRecord] = {}
    for f in res.findings:
        f.checks = {}
        f.status, f.drop_reason = "verified", ""

        def drop(reason: str) -> None:
            f.status, f.drop_reason = "dropped", reason

        # 4. information cutoff
        f.checks["filed_before_cutoff"] = res.filing.filing_date <= cutoff
        if not f.checks["filed_before_cutoff"]:
            drop("source_after_information_cutoff")
            continue
        # 1-3. evidence
        if not f.evidence:
            f.checks["evidence"] = "none"
            drop("no_supporting_passage")
            continue
        good, detail, injected = [], [], False
        for ev in f.evidence:
            p = res.passages.get(ev["passage_id"])
            if p is None or ev["passage_id"] not in sent:
                detail.append({"passage_id": ev["passage_id"], "result": "passage_not_shown_to_llm"})
                continue
            if p.injection:
                injected = True
                detail.append({"passage_id": p.pid, "result": "passage_flagged_injection"})
                continue
            ok, share = quote_supported(ev["quote"], p.text + "\n" + p.old_text)
            detail.append({"passage_id": p.pid, "result": "quote_found" if ok else "quote_not_found",
                           "match": share})
            if ok:
                good.append(ev)
        f.checks["evidence"] = detail
        if not good:
            drop("cites_flagged_passage" if injected else "quote_not_found_in_source")
            continue
        f.evidence = good  # keep only evidence that checks out
        # 5. numbers
        if f.metric_claim:
            actual = fundamentals.direction(f.metric_claim["metric"], res.filing.report_date, cutoff,
                                            annual=res.filing.form == "10-K")
            claimed = f.metric_claim["direction"]
            if actual is None:
                f.checks["metric"] = "data_unavailable"
            elif actual == "flat" or actual == claimed:
                f.checks["metric"] = "consistent" if actual == claimed else "flat_in_data"
            else:
                f.checks["metric"] = f"contradicted (data: {actual}, claim: {claimed})"
                drop("contradicts_financial_data")
                continue
        # 6. duplicates: one finding per (first passage, direction)
        key = (f.evidence[0]["passage_id"], f.direction)
        if key in seen:
            keep = seen[key]
            if f.materiality > keep.materiality:
                keep.status, keep.drop_reason = "dropped", "duplicate"
                seen[key] = f
            else:
                drop("duplicate")
            continue
        seen[key] = f
    return res.findings
