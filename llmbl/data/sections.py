"""Rule-based retrieval of the fixed filing sections the LLM is allowed to see.

No model is involved in deciding *what* is read: sections are located by the
item headings that Regulation S-K prescribes.

* 10-K: Item 1A (Risk Factors), Item 7 (MD&A)
* 10-Q: Part I Item 2 (MD&A), Part II Item 1A (Risk Factors)

Formatting varies by filer, so extraction can fail (for example when MD&A is
incorporated by reference to an exhibit). A failed extraction returns no text
and the caller records a 'section not found' exception; nothing is guessed.
"""
from __future__ import annotations

import re
import unicodedata
import warnings

from bs4 import BeautifulSoup, NavigableString

try:  # filings are XHTML with inline XBRL; lxml's HTML parser handles them fine
    from bs4 import XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:  # older bs4
    pass

_BLOCK = ["p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "br", "hr", "title"]
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)
_PAGE_NO = re.compile(r"^\s*(page\s+)?\d{1,3}\s*$|^\s*table of contents\s*$", re.I)

# title keywords that identify each section, and the item number it lives under
SECTION_RULES = {
    "risk_factors": {"item": "1A", "title": re.compile(r"risk\s+factors", re.I), "label": "Risk Factors"},
    "mdna": {"item": {"10-K": "7", "10-Q": "2"},
             "title": re.compile(r"management.{0,3}s?\s+discussion", re.I), "label": "MD&A"},
}
# "Item 7. Title", and the combined form some filers use: "Items 7. and 7A. Title" (FCX) counts as Item 7
_HEADING = re.compile(r"^\s*(?:part\s+[iv]+\s*[\.,:\-–—]?\s*)?items?\s*(\d{1,2}[abc]?)"
                      r"(?:\s*\.?\s*(?:and|&)\s*\d{1,2}[abc]?)?\s*[\.:\-–—]*\s*(.*)$", re.I)
MIN_SECTION_CHARS = 1500
# 2: fallbacks for filers that do not head their sections with the Item number
# 3: "Items 7. and 7A." headings; a title line led by its item number alone ("2. MANAGEMENT'S DISCUSSION ...")
EXTRACTOR_VERSION = 3

# a line that is exactly a section's title, without the word Item (fallback 1); Moderna writes the number alone
_NUMBER = r"^(?:\d{1,2}[abc]?\s*[\.:\-–—]?\s+)?"
TITLE_LINE = {
    "risk_factors": re.compile(_NUMBER + r"risk factors(\s+and other key information)?\.?$", re.I),
    "mdna": re.compile(_NUMBER + r"(md&a\s+)?management.{0,3}s?\s+discussion and analysis"
                       r"(\s+of financial condition and results of operations)?(\s*\(md&a\))?\.?$", re.I),
}
# a heading that starts another part of the filing (ends a section found by fallback 1)
_STOP = re.compile(r"^(item\s*\d|part\s+i|quantitative and qualitative disclosures|controls and procedures|"
                   r"(condensed\s+)?(consolidated\s+)?financial statements|notes to .{0,40}financial statements|"
                   r"legal proceedings|exhibits|signatures|report of independent|unregistered sales|risk factors|"
                   r"management.{0,3}s?\s+discussion)", re.I)
LONG_LINE = 200  # a paragraph, not a heading or a contents entry

# invisible format characters (Unicode category Cf: zero-width spaces and joiners, soft hyphens, direction
# marks, the "tag" characters): a reader sees nothing, but one inside a word splits it, which would let an
# instruction aimed at the model slip past the injection patterns
_INVISIBLE = re.compile("[" + "".join(chr(c) for c in range(0x10000) if unicodedata.category(chr(c)) == "Cf")
                        + "\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
                        "\U000e0001\U000e0020-\U000e007f]")


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)


def html_to_text(html: str) -> str:
    """Flatten filing HTML to text with one paragraph (or table row) per line."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN):
        if not getattr(tag, "decomposed", False):  # a hidden parent may already be gone
            tag.decompose()
    for tag in soup.find_all(["td", "th"]):
        tag.append(NavigableString(" "))
    for tag in soup.find_all(_BLOCK):
        tag.insert_before(NavigableString("\n"))
        tag.insert_after(NavigableString("\n"))
    text = strip_invisible(unicodedata.normalize("NFKC", soup.get_text()))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if line and not _PAGE_NO.match(line):
            lines.append(line)
    return "\n".join(lines)


def _headings(lines: list[str]) -> list[tuple[int, str, str]]:
    """(line index, item number, title text) for every line that looks like an
    item heading. The title may sit on the following line."""
    out = []
    for i, line in enumerate(lines):
        if len(line) > 250:  # a paragraph that merely starts with "Item 7 ..." is not a heading
            continue
        m = _HEADING.match(line)
        if not m:
            continue
        title = m.group(2).strip()
        if not title and i + 1 < len(lines) and len(lines[i + 1]) < 200:
            title = lines[i + 1]
        out.append((i, m.group(1).upper(), title))
    return out


def _norm(line: str) -> str:
    """A heading for comparison: lower case, words only, no parenthetical such as '(unaudited)'."""
    return " ".join(re.sub(r"[^a-z0-9&]+", " ", re.sub(r"\([^)]*\)", " ", line.lower())).split())


def _by_item(lines: list[str], heads: list, item: str, rule: dict) -> str:
    """The standard layout: the section follows its 'Item N. Title' heading. Each
    item usually appears at least twice (table of contents, then the body) and
    10-Q item numbers repeat across Part I and Part II, so candidates are matched
    on item number *and* title, and the longest candidate wins."""
    best = ""
    for pos, (i, num, title) in enumerate(heads):
        if num != item or not rule["title"].search(title):
            continue
        end = len(lines)
        for j, num2, _ in heads[pos + 1:]:
            if num2 != item:
                end = j
                break
        body = "\n".join(lines[i + 1:end])
        if len(body) > len(best):
            best = body
    return best


def _by_title(lines: list[str], key: str) -> str:
    """Fallback 1 (e.g. Intel): a line that is exactly the section's title, without
    an Item number, followed within ten lines by a paragraph (so a contents entry
    does not count); the section runs to the next heading of another part."""
    title, best = TITLE_LINE[key], ""
    for i, line in enumerate(lines):
        if not title.match(line.strip()) or not any(len(x) >= LONG_LINE for x in lines[i + 1:i + 11]):
            continue
        end = next((j for j in range(i + 1, len(lines))
                    if len(lines[j]) <= 120 and _STOP.match(lines[j].strip()) and not title.match(lines[j].strip())),
                   len(lines))
        body = "\n".join(lines[i + 1:end])
        if len(body) > len(best):
            best = body
    return best


def _by_contents(lines: list[str], heads: list, item: str, rule: dict) -> str:
    """Fallback 2 (e.g. JPMorgan): the table of contents lists the section's
    sub-headings under its Item entry, but the body never repeats the Item
    heading. The section starts at the first of those sub-headings after the
    contents and ends at the first line the contents list under another Item."""
    def first_sub(i: int) -> int:  # the line after the entry's title (same line as "Item N." or the next)
        m = _HEADING.match(lines[i])
        return i + 1 if m and m.group(2).strip() else i + 2

    entries: dict[int, list[str]] = {}  # contents entry (position in heads) -> its sub-headings
    for pos, (i, _, _) in enumerate(heads):
        nxt = heads[pos + 1][0] if pos + 1 < len(heads) else len(lines)
        if nxt - i <= 60:  # a contents entry is followed closely by the next one
            entries[pos] = [n for n in (_norm(x) for x in lines[first_sub(i):nxt] if len(x) < 150)
                            if len(n.split()) >= 2]
    for pos, (i, num, title) in enumerate(heads):
        own = entries.get(pos, [])
        if num != item or not rule["title"].search(title) or len(own) < 3:
            continue
        last = pos  # heads[last] becomes the final entry of the contents, the one followed by the body
        while last in entries and last + 1 < len(heads):
            last += 1
        body_from = first_sub(heads[last][0])
        first = pos  # the contents block runs from heads[first] to heads[last]; only its entries mark an end
        while first - 1 in entries:
            first -= 1
        others = {n for p in range(first, last + 1) if p != pos for n in entries.get(p, [])} - set(own)

        def is_other(n: str) -> bool:  # a heading of another part; table captions carry numbers, headings do not
            if len(n.split()) < 3 or any(c.isdigit() for c in n):
                return False
            return n in others or any(o.startswith(n + " ") for o in others)

        start = next((j for j in range(body_from, len(lines)) if len(lines[j]) < 150 and _norm(lines[j]) in own), None)
        if start is None:
            continue
        end = next((j for j in range(start + 1, len(lines)) if len(lines[j]) < 150 and len(_norm(lines[j]).split()) >= 2
                    and _norm(lines[j]) not in own and (is_other(_norm(lines[j])) or _HEADING.match(lines[j]))),
                   len(lines))
        return "\n".join(lines[start:end])
    return ""


def extract_sections(html: str, form: str) -> dict[str, str]:
    """Return {'mdna': text, 'risk_factors': text}; a missing section is ''.

    The section is found after its 'Item N. Title' heading. Only when that
    yields nothing usable are the two fallbacks tried, so filings in the
    standard layout are read exactly as before."""
    lines = html_to_text(html).split("\n")
    heads = _headings(lines)
    result = {}
    for key, rule in SECTION_RULES.items():
        item = rule["item"] if isinstance(rule["item"], str) else rule["item"].get(form, "7")
        best = _by_item(lines, heads, item, rule)
        if len(best) < MIN_SECTION_CHARS:
            best = max(_by_title(lines, key), _by_contents(lines, heads, item, rule), key=len)
        result[key] = best if len(best) >= MIN_SECTION_CHARS else ""
    return result
