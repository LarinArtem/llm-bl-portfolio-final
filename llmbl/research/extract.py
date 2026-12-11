"""Stage 3: the fixed research pipeline for one company.

    retrieve sections by rule -> diff against prior filing -> withhold
    suspicious passages -> one or more tool-less LLM calls -> schema validation

The output is a list of *unverified* findings; Stage 4 decides which survive.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from ..config import ResearchCfg
from ..data.edgar import Filing
from .diff import Passage, diff_section, select_within_budget
from .llm import LLMClient, LLMError
from .prompts import EXTRACT_SYSTEM, build_extract_prompt
from .schema import Finding, FindingRecord

RETRY_NOTE = "\nYour previous reply could not be parsed. Reply with valid JSON only."
RETRY_MAX_TOKENS = 21_000  # ~10 minutes of output: the most a non-streaming request should ask for


def retry_max_tokens(max_tokens: int) -> int:
    """Output budget of the retry after a reply that did not parse (usually one cut off at
    max_tokens): twice the first, up to RETRY_MAX_TOKENS, and never less than the first."""
    return max(max_tokens, min(2 * max_tokens, RETRY_MAX_TOKENS))


@dataclass
class ResearchResult:
    ticker: str
    filing: Filing
    prior: Filing
    status: str = "ok"                       # ok | no_sections | llm_failed
    passages: dict[str, Passage] = field(default_factory=dict)   # everything that changed
    sent_ids: list[str] = field(default_factory=list)            # what the LLM actually saw
    findings: list[FindingRecord] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    fundamentals: dict = field(default_factory=dict)
    llm_calls: int = 0
    skipped_date_only: int = 0  # changed passages not sent: only dates rolled forward (not an issue)

    @property
    def llm_failed(self) -> bool:
        """True if any call for this filing failed, even when other calls gave findings."""
        return any(i.startswith("llm_failed") for i in self.issues)

    def to_dict(self) -> dict:
        return {"ticker": self.ticker, "status": self.status, "filing": self.filing.ref, "prior": self.prior.ref,
                "source_url": self.filing.url, "issues": self.issues, "llm_calls": self.llm_calls,
                "passages_changed": len(self.passages), "passages_sent": len(self.sent_ids),
                "passages_skipped_date_only": self.skipped_date_only,
                "passages_withheld_injection": sorted(p.pid for p in self.passages.values() if p.injection),
                "findings": [f.to_dict() for f in self.findings]}


def parse_json_object(text: str) -> dict:
    """Pull the JSON object out of a model reply (tolerates code fences and
    stray prose around it). Raises ValueError if there is none."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in reply")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def _anonymize(text: str, company: str, ticker: str) -> str:
    core = re.sub(r"\b(inc|corp|corporation|co|company|ltd|plc|group|holdings)\.?$", "", company, flags=re.I).strip(" ,")
    for name in sorted({company, core}, key=len, reverse=True):
        if len(name) >= 3:
            text = re.sub(re.escape(name), "the Company", text, flags=re.I)
    return re.sub(rf"\b{re.escape(ticker)}\b", "TICKER", text)


def research_pair(new: Filing, old: Filing, sec_new: dict[str, str], sec_old: dict[str, str],
                  fundamentals: dict, company: str, llm: LLMClient, cfg: ResearchCfg) -> ResearchResult:
    res = ResearchResult(new.ticker, new, old, fundamentals=fundamentals)
    passages: list[Passage] = []
    sections_found = 0
    for section in cfg.sections:
        a, b = sec_new.get(section, ""), sec_old.get(section, "")
        if not a or not b:
            res.issues.append(f"section_not_found:{section}:{'new' if not a else 'prior'}_filing")
            continue
        sections_found += 1
        passages += diff_section(section, a, b, cfg.max_passage_chars)
    if cfg.anonymize:
        for p in passages:
            p.text, p.old_text = _anonymize(p.text, company, new.ticker), _anonymize(p.old_text, company, new.ticker)
    res.passages = {p.pid: p for p in passages}
    if sections_found == 0:
        res.status = "no_sections"  # nothing could be read: no view, and the memo says so
        return res
    flagged = [p for p in passages if p.injection]
    if flagged:
        res.issues.append(f"possible_prompt_injection:{','.join(p.pid for p in flagged)}")
    clean = [p for p in passages if not p.injection]
    if cfg.skip_date_only_changes:  # "as of June 30" -> "as of September 30": nothing for the model to judge
        res.skipped_date_only = sum(p.routine for p in clean)
        clean = [p for p in clean if not p.routine]
    clean, dropped = select_within_budget(clean, cfg.max_chars_per_call * cfg.max_calls_per_filing, cfg.compact_diff)
    if dropped:
        res.issues.append(f"passages_dropped_for_budget:{dropped}")
    res.sent_ids = [p.pid for p in clean]
    if not clean:
        return res  # nothing changed: a legitimate, empty result

    # split into calls
    chunks, cur, size = [], [], 0
    for p in clean:
        s = p.prompt_chars(cfg.compact_diff)
        if cur and size + s > cfg.max_chars_per_call:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += s
    chunks.append(cur)

    shown_company = "the Company (name withheld)" if cfg.anonymize else f"{company} ({new.ticker})"
    n = 0
    for chunk in chunks:
        nonce = hashlib.sha256((new.accession + chunk[0].pid).encode()).hexdigest()[:10]
        user = build_extract_prompt(shown_company, new.form, new.report_date.isoformat(),
                                    old.report_date.isoformat(), chunk, fundamentals, nonce, compact=cfg.compact_diff)
        raw_findings = None
        for attempt in range(2):
            try:
                res.llm_calls += 1
                # a reply that does not parse was usually cut off at max_tokens (thinking counts toward it), so
                # the retry gets twice the room, up to what a non-streaming request can use in 10 minutes.
                # LLMAccessError and CacheMiss are not caught: they stop the run
                reply = llm.complete(EXTRACT_SYSTEM, user if attempt == 0 else user + RETRY_NOTE,
                                     cfg.max_tokens if attempt == 0 else retry_max_tokens(cfg.max_tokens))
                raw_findings = parse_json_object(reply).get("findings", [])
                if not isinstance(raw_findings, list):
                    raise ValueError("'findings' is not a list")
                break
            except (ValueError, LLMError) as e:
                raw_findings = None
                last = f"{type(e).__name__}: {str(e)[:120]}"
        if raw_findings is None:
            res.issues.append(f"llm_failed:{last}")
            res.status = "llm_failed"
            continue
        for raw in raw_findings[:12]:
            n += 1
            fid = f"{new.ticker}-{new.accession[-9:]}-F{n:02d}"
            try:
                f = Finding.model_validate(raw)
            except ValidationError as e:
                res.issues.append(f"finding_rejected_schema:{fid}:{e.errors()[0]['loc']}")
                continue
            res.findings.append(FindingRecord(
                finding_id=fid, ticker=new.ticker, accession=new.accession, prior_accession=old.accession,
                form=new.form, filing_date=new.filing_date.isoformat(), report_date=new.report_date.isoformat(),
                source_url=new.url, category=f.category, change_type=f.change_type, direction=f.direction,
                materiality=f.materiality, horizon=f.horizon, confidence=f.confidence, summary=f.summary,
                evidence=[e.model_dump() for e in f.evidence],
                metric_claim=f.metric_claim.model_dump() if f.metric_claim else None, llm=llm.name))
    if res.status == "llm_failed" and res.findings:
        res.status = "ok"  # some chunks succeeded; the failure stays listed under issues
    return res
