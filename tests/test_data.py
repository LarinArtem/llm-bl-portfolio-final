"""Stage 2: retrieval and parsing. Network calls are replaced by a fake session
that returns payloads shaped like the real SEC / Yahoo responses."""
from __future__ import annotations

import json
from datetime import date

import pytest

from llmbl.data.edgar import DataUnavailable, EdgarClient
from llmbl.data.fundamentals import Fundamentals
from llmbl.data.prices import PriceProvider, parse_yahoo_chart
from llmbl.data.sections import extract_sections, html_to_text

PARA = ("This paragraph discusses the business in enough words to count as a real paragraph of disclosure text, "
        "and it continues for a second clause so that a section of a dozen of them is clearly not a stub. ")


def _body(tag: str, n: int = 12) -> str:
    return "".join(f"<p>{tag} {i}. {PARA}</p>" for i in range(n))


TEN_K = f"""<html><head><title>x</title></head><body>
<ix:header><ix:hidden>Item 7. Management's Discussion hidden junk</ix:hidden></ix:header>
<p>Table of Contents</p>
<table><tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>
<tr><td>Item 7.</td><td>Management's Discussion and Analysis of Financial Condition</td><td>30</td></tr>
<tr><td>Item 7A.</td><td>Quantitative and Qualitative Disclosures About Market Risk</td><td>45</td></tr></table>
<div><span style="font-weight:bold">Item 1. Business</span></div><p>We sell things. See Item 1A. Risk Factors for more.</p>
<div><b>ITEM&#160;1A.&#160;&#160;RISK FACTORS</b></div>{_body("RISK")}
<div><b>Item 1B. Unresolved Staff Comments</b></div><p>None.</p>
<div><b>Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations</b></div>
{_body("MDNA")}<p>12</p>
<div><b>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</b></div>{_body("MARKETRISK", 3)}
<div><b>Item 8. Financial Statements</b></div><p>See pages F-1.</p></body></html>"""

TEN_Q = f"""<html><body><p>PART I</p>
<div>Item 1. Financial Statements</div><p>Statements here.</p>
<div>Item 2.</div><div>Management's Discussion and Analysis of Financial Condition and Results of Operations</div>
{_body("MDNA")}
<div>Item 3. Quantitative and Qualitative Disclosures About Market Risk</div><p>No change.</p>
<p>PART II</p><div>Item 1. Legal Proceedings</div><p>None.</p>
<div>Item 1A. Risk Factors</div>{_body("RISK")}
<div>Item 2. Unregistered Sales of Equity Securities and Use of Proceeds</div>{_body("BUYBACK", 20)}
<div>Item 6. Exhibits</div></body></html>"""


def test_10k_sections_skip_toc_and_stop_at_next_item():
    sec = extract_sections(TEN_K, "10-K")
    assert sec["risk_factors"].count("RISK ") == 12 and "MDNA" not in sec["risk_factors"]
    assert sec["mdna"].count("MDNA ") == 12
    assert "MARKETRISK" not in sec["mdna"], "Item 7A must not leak into Item 7"
    assert "hidden junk" not in html_to_text(TEN_K)
    assert "\n12\n" not in "\n" + sec["mdna"] + "\n", "bare page numbers are dropped"


def test_10q_sections_use_title_to_disambiguate_repeated_item_numbers():
    sec = extract_sections(TEN_Q, "10-Q")
    assert sec["mdna"].count("MDNA ") == 12 and "BUYBACK" not in sec["mdna"]  # Part II Item 2 is longer but is not MD&A
    assert sec["risk_factors"].count("RISK ") == 12


def test_section_incorporated_by_reference_is_reported_missing():
    html = ("<html><body><div>Item 7. Management's Discussion and Analysis</div>"
            "<p>The information is incorporated by reference to the Annual Report to Shareholders.</p>"
            "<div>Item 8. Financial Statements</div></body></html>")
    assert extract_sections(html, "10-K")["mdna"] == ""


# ------------------------------------------------------------------ EDGAR client
class FakeResp:
    def __init__(self, status, payload=b""):
        self.status_code, self.content = status, payload


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, headers=None, timeout=None, params=None):
        self.calls.append((url, headers))
        out = self.routes[url]
        if isinstance(out, list):
            out = out.pop(0)
        return out


SUBMISSIONS = {"cik": "320193", "filings": {"files": [], "recent": {
    "accessionNumber": ["0000320193-25-000079", "0000320193-25-000050", "0000320193-25-000011", "0000320193-24-000123"],
    "filingDate": ["2025-08-01", "2025-07-15", "2025-05-02", "2024-11-01"],
    "reportDate": ["2025-06-28", "2025-03-29", "2025-03-29", "2024-09-28"],
    "form": ["10-Q", "10-Q/A", "10-Q", "10-K"],
    "primaryDocument": ["aapl-20250628.htm", "amend.htm", "aapl-20250329.htm", "aapl-20240928.htm"]}}}
ROUTES = {
    "https://www.sec.gov/files/company_tickers.json":
        FakeResp(200, json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                                  "1": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire"}}).encode()),
    "https://data.sec.gov/submissions/CIK0000320193.json": FakeResp(200, json.dumps(SUBMISSIONS).encode()),
    "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250628.htm": FakeResp(200, b"<html>doc</html>"),
}


def test_edgar_index_urls_cache_and_headers(tmp_path):
    sess = FakeSession(dict(ROUTES))
    c = EdgarClient(tmp_path, "Test User test@example.edu", session=sess, max_requests_per_sec=1000)
    fl = c.filings("AAPL")
    assert [f.form for f in fl] == ["10-K", "10-Q", "10-Q"], "oldest first, amendment excluded"
    assert fl[-1].url == "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250628.htm"
    assert c.filing_html(fl[-1]) == "<html>doc</html>"
    assert all(h["User-Agent"] == "Test User test@example.edu" for _, h in sess.calls)
    n = len(sess.calls)
    c.filing_html(fl[-1])
    c.filings("AAPL")
    assert len(sess.calls) == n, "second read comes from the cache"
    assert c.cik("BRK.B") == 1067983, "share-class tickers resolve"
    # a second client in offline mode can read everything that was cached, and nothing else
    off = EdgarClient(tmp_path, offline=True, session=FakeSession({}))
    assert len(off.filings("AAPL", start=date(2025, 1, 1))) == 2
    with pytest.raises(DataUnavailable):
        off.company_facts("AAPL")


def test_edgar_requires_contact_user_agent_and_retries_throttling(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    with pytest.raises(DataUnavailable, match="User-Agent"):
        EdgarClient(tmp_path / "a", "", session=FakeSession(dict(ROUTES))).cik("AAPL")
    url = "https://www.sec.gov/files/company_tickers.json"
    sess = FakeSession({url: [FakeResp(429), FakeResp(503), ROUTES[url]]})
    assert EdgarClient(tmp_path / "b", "T t@e.edu", session=sess).cik("AAPL") == 320193
    assert len(sess.calls) == 3


# ------------------------------------------------------------------ fundamentals
def _fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fy": 2025, "fp": "Q2", "accn": "x"}


FACTS = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [
        _fact("2024-04-01", "2024-06-30", 100.0, "2024-08-01"),
        _fact("2024-01-01", "2024-06-30", 190.0, "2024-08-01"),
        _fact("2025-04-01", "2025-06-30", 120.0, "2025-08-01"),
        _fact("2025-01-01", "2025-06-30", 205.0, "2025-08-01"),
        _fact("2024-04-01", "2024-06-30", 130.0, "2025-08-01"),   # prior year restated upward, filed later
    ]}},
    "OperatingIncomeLoss": {"units": {"USD": [
        _fact("2024-04-01", "2024-06-30", 20.0, "2024-08-01"), _fact("2025-04-01", "2025-06-30", 18.0, "2025-08-01")]}},
    "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
        _fact("2024-01-01", "2024-06-30", 50.0, "2024-08-01"), _fact("2025-01-01", "2025-06-30", 40.0, "2025-08-01")]}},
    "LongTermDebt": {"units": {"USD": [
        {"end": "2024-06-30", "val": 500.0, "filed": "2024-08-01", "form": "10-Q"},
        {"end": "2025-06-30", "val": 650.0, "filed": "2025-08-01", "form": "10-Q"}]}}},
    "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2024-07-20", "val": 1000.0, "filed": "2024-08-01", "form": "10-Q"},
        {"end": "2025-07-20", "val": 950.0, "filed": "2025-08-01", "form": "10-Q"}]}}}}}


def test_fundamentals_are_point_in_time_and_use_first_reported_values():
    f = Fundamentals("X", FACTS)
    rd = date(2025, 6, 30)
    r = f.yoy("revenue", rd, date(2025, 8, 5), annual=False)
    assert r["current"] == 120.0 and r["prior"] == 100.0, "quarter (not YTD) and the originally reported prior year"
    assert f.direction("revenue", rd, date(2025, 8, 5), annual=False) == "up"
    assert f.yoy("revenue", rd, date(2025, 7, 31), annual=False) is None, "not yet filed on that date"
    assert f.direction("operating_margin", rd, date(2025, 8, 5), annual=False) == "down"   # 15% vs 20%
    assert f.direction("operating_cash_flow", rd, date(2025, 8, 5), annual=False) == "down"  # year-to-date only
    assert f.direction("debt", rd, date(2025, 8, 5), annual=False) == "up"
    assert f.direction("eps", rd, date(2025, 8, 5), annual=False) is None
    assert f.shares_outstanding(date(2025, 1, 1)) == 1000.0 and f.shares_outstanding(date(2025, 9, 1)) == 950.0


# ------------------------------------------------------------------------ prices
def test_yahoo_chart_payload_parsing_and_csv_source(tmp_path):
    payload = {"chart": {"error": None, "result": [{
        "timestamp": [1735828200, 1735914600, 1736173800],
        "indicators": {"quote": [{"close": [243.85, None, 245.0], "volume": [55e6, 0, 45e6]}],
                       "adjclose": [{"adjclose": [243.1, None, 244.3]}]}}]}}
    df = parse_yahoo_chart(payload)
    assert list(df["adj_close"]) == [243.1, 244.3] and str(df.index[0].date()) == "2025-01-02"
    with pytest.raises(DataUnavailable):
        parse_yahoo_chart({"chart": {"error": {"code": "Not Found"}, "result": None}})
    (tmp_path / "ABC.csv").write_text("Date,Adj Close,Volume\n2025-01-02,10,100\n2025-01-03,11,120\n")
    pp = PriceProvider(tmp_path / "cache", source="csv", csv_dir=tmp_path)
    panel, errors = pp.panel(["ABC", "MISSING"], date(2025, 1, 1), date(2025, 1, 31))
    assert panel["adj_close"]["ABC"].iloc[-1] == 11 and "MISSING" in errors
