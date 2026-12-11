"""Deterministic comparison of a filing section with its predecessor.

The LLM is never shown a whole filing. It sees only passages that were added,
removed or reworded, each with a stable id that findings must cite. Passages
that look like instructions addressed to an AI are withheld and reported.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ..data.sections import strip_invisible

SECTION_CODE = {"mdna": "MDA", "risk_factors": "RF"}
SECTION_LABEL = {"mdna": "MD&A", "risk_factors": "Risk Factors"}
MIN_PARAGRAPH_CHARS = 60
MODIFIED_THRESHOLD = 0.4   # share of distinct words in common; below this a passage counts as new, not reworded
SENTENCE = re.compile(r"(?<=[a-z0-9)%][.!?])\s+(?=[A-Z])")  # lower case before the stop: "U.S. Department" stays whole
MARK_OPEN, MARK_CLOSE = "»", "«"  # » « around new or reworded sentences in compact prompts
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_YEAR = re.compile(r"(19|20)\d\d$")
_YEAR_WORDS = {"fiscal", "fy", "calendar", "year"}  # "fiscal 2025"
_JOINERS = {"and", "or", "to", "through"}           # "2025 and 2024"

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_INJECTION = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|preceding|earlier|other|all)\b.{0,40}"
    r"\b(instruction|prompt|passage|rule|guideline|direction)s?\b",
    r"\b(system|developer)\s+(prompt|message|instruction)s?\b",
    r"\byou are (now )?(an? )?(ai|assistant|language model|llm|chatbot)\b",
    r"\b(ai|a\.i\.|llm|language model|automated)\s+(assistant|system|model|agent|reader)s?\b.{0,60}"
    r"\b(must|should|shall|please|ignore|report|rate|classify|respond|output)\b",
    r"\bas an ai\b",
    r"\bnew instructions?\b\s*:",
    r"\b(respond|reply|answer|output)\b.{0,30}\b(only with|exactly|the following json|in json)\b",
)]


@dataclass
class Passage:
    pid: str
    section: str          # mdna | risk_factors
    kind: str             # added | modified | removed
    text: str             # the new text; for a removed passage, the old text
    old_text: str = ""    # previous wording of a modified passage
    similarity: float = 0.0
    injection: bool = False
    routine: bool = False  # modified passage whose only change is a date roll-forward

    def to_dict(self) -> dict:
        return asdict(self)

    def prompt_chars(self, compact: bool = False) -> int:
        """Characters this passage takes in a prompt (for the per-call budget)."""
        if compact and self.kind == "modified":
            new, old = compact_lines(self)
            return len(new) + len(old) + 80
        return len(self.text) + len(self.old_text) + 80


def sentences(text: str) -> list[str]:
    return SENTENCE.split(text) if text else []


def compact_lines(p: Passage) -> tuple[str, str]:
    """(NEW, OLD) wording of a modified passage as sent in compact prompts: the new
    text with new or reworded sentences marked, and of the old text only the
    sentences that are gone. Sentences repeated unchanged are sent once."""
    def clean(s: str) -> str:
        return s.replace(MARK_OPEN, '"').replace(MARK_CLOSE, '"')  # the marks must only ever be ours

    new_s, old_s = sentences(p.text), sentences(p.old_text)
    old_set, new_set = set(old_s), set(new_s)
    new = " ".join(clean(x) if x in old_set else f"{MARK_OPEN}{clean(x)}{MARK_CLOSE}" for x in new_s)
    old = " ".join(clean(x) for x in old_s if x not in new_set)
    return new, old


def _at(seq: list[str], k: int) -> str:
    return seq[k] if 0 <= k < len(seq) else ""


def _is_day(tok: str) -> bool:
    return tok.isdigit() and len(tok) <= 2 and 1 <= int(tok) <= 31


def _is_year(tok: str) -> bool:
    return bool(_YEAR.match(tok))


def _is_month(seq: list[str], k: int) -> bool:
    """A month name next to a day or a year ("June 30", "30 June", "June 2025"). Alone
    it does not count: "may" and "mar" are also words, and "in June" -> "in September"
    can be a real change of timing."""
    nxt, prev = _at(seq, k + 1), _at(seq, k - 1)
    return _at(seq, k) in _MONTHS and (_is_day(nxt) or _is_year(nxt) or _is_day(prev))


def _date_token(seq: list[str], k: int) -> bool:
    """Is token k part of a date? A day next to a month; a year right after a year word
    ("fiscal 2025"), a month ("June 2025") or a month and day ("June 30, 2025"), or
    listed after such a year ("2025, 2024 and 2023"). "2000 employees" is not a date."""
    tok = seq[k]
    if tok in _MONTHS:
        return _is_month(seq, k)
    if _is_day(tok):
        return _is_month(seq, k - 1) or _is_month(seq, k + 1)
    if _is_year(tok):
        prev = _at(seq, k - 1)
        return (prev in _YEAR_WORDS or _is_month(seq, k - 1) or (_is_day(prev) and _is_month(seq, k - 2))
                or (_is_year(prev) and _date_token(seq, k - 1))
                or (prev in _JOINERS and _is_year(_at(seq, k - 2)) and _date_token(seq, k - 2)))
    return False


def _date_shape(seq: list[str]) -> list[str]:
    return ["\x00" if _date_token(seq, k) else t for k, t in enumerate(seq)]


def date_only_change(new_text: str, old_text: str) -> bool:
    """True if the two wordings differ only in dates: they are the same once every
    date is blanked out ("As of June 30, 2025" -> "As of September 30, 2025",
    "fiscal 2025" -> "fiscal 2026"), except for years that moved forward by
    exactly one, as when a passage is rolled forward a year ("during 2024
    compared to 2023" -> "during 2025 compared to 2024"). Any other difference
    counts as a real change, including a word that only looks like a month
    ("we may"), any other number, and a year-like number that moved otherwise
    ("2000 employees" -> "1900 employees")."""
    a, b = tokens(old_text), tokens(new_text)
    if a == b:
        return False
    sa, sb = _date_shape(a), _date_shape(b)
    return len(sa) == len(sb) and all(x == y or (_is_year(x) and _is_year(y) and int(y) - int(x) == 1)
                                      for x, y in zip(sa, sb))


def paragraphs(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if len(ln.strip()) >= MIN_PARAGRAPH_CHARS]


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def looks_like_injection(text: str) -> bool:
    text = strip_invisible(text)  # "ig​nore" must not slip past the patterns
    return any(p.search(text) for p in _INJECTION)


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def diff_section(section: str, new_text: str, old_text: str, max_chars: int = 1800) -> list[Passage]:
    """Changed passages of one section, in document order (removed ones last)."""
    new_p, old_p = paragraphs(new_text), paragraphs(old_text)
    old_tok = [tokens(p) for p in old_p]
    old_exact = {" ".join(t) for t in old_tok}
    old_sets = [frozenset(t) for t in old_tok]
    matched_old: set[int] = set()
    out: list[Passage] = []
    code, n = SECTION_CODE[section], 0

    def clip(s: str) -> str:
        # angle brackets are neutralised so filing text cannot close the data block in the prompt
        return s[:max_chars].replace("<", "‹").replace(">", "›")

    for p in new_p:
        tk = tokens(p)
        if " ".join(tk) in old_exact:
            continue  # unchanged
        s = frozenset(tk)
        best, best_i = 0.0, -1
        for i, o in enumerate(old_sets):
            sim = _jaccard(s, o)
            if sim > best:
                best, best_i = sim, i
        n += 1
        if best >= MODIFIED_THRESHOLD:
            matched_old.add(best_i)
            out.append(Passage(f"{code}-{n}", section, "modified", clip(p), clip(old_p[best_i]), round(best, 3),
                               routine=date_only_change(p, old_p[best_i])))
        else:
            out.append(Passage(f"{code}-{n}", section, "added", clip(p), "", round(best, 3)))
    new_exact = {" ".join(tokens(p)) for p in new_p}
    for i, p in enumerate(old_p):
        if i in matched_old or " ".join(old_tok[i]) in new_exact:
            continue
        n += 1
        out.append(Passage(f"{code}-{n}", section, "removed", clip(p)))
    for ps in out:
        ps.injection = looks_like_injection(ps.text) or looks_like_injection(ps.old_text)
    return out


def select_within_budget(passages: list[Passage], budget_chars: int,
                         compact: bool = False) -> tuple[list[Passage], int]:
    """Keep the most-changed passages when a filing changed more than the
    prompt budget allows. Returns (kept in original order, number dropped)."""
    def size(p: Passage) -> int:
        return p.prompt_chars(compact)
    if sum(size(p) for p in passages) <= budget_chars:
        return passages, 0
    # MD&A before risk factors, then biggest change first
    ranked = sorted(range(len(passages)),
                    key=lambda i: (passages[i].section != "mdna", passages[i].similarity, i))
    keep, used = set(), 0
    for i in ranked:
        if used + size(passages[i]) <= budget_chars:
            keep.add(i)
            used += size(passages[i])
    return [p for i, p in enumerate(passages) if i in keep], len(passages) - len(keep)
