"""Section finder fallbacks for filers that do not head MD&A / Risk Factors with
the Item number (Intel's layout, JPMorgan's layout). Filings in the standard
layout are covered by the existing tests and are read exactly as before."""
from __future__ import annotations

from llmbl.data.sections import extract_sections

PARA = ("Demand for our products remained strong across regions, and we continued to invest in capacity, "
        "research and development, and the systems that support our customers, while managing costs carefully "
        "and returning capital to shareholders through dividends and repurchases.")


def _html(lines: list[str]) -> str:
    return "<html><body>" + "".join(f"<p>{x}</p>" for x in lines) + "</body></html>"


def _paras(tag: str, n: int) -> list[str]:
    return [f"{tag} paragraph {k}. {PARA}" for k in range(n)]


def test_title_heading_without_item_number_intel_layout():
    html = _html(
        ["Management's Discussion and Analysis (MD&A)", "Risk Factors and Other Key Information", "Risk Factors"]
        + ["Financial Statements and Supplemental Details"] + _paras("Statements", 70)
        + ["MD&A Management's Discussion and Analysis"] + _paras("MDA", 40)
        + ["Risk Factors and Other Key Information", "Risk Factors"] + _paras("Risk", 30)
        + ["Item 1. Financial Statements 3", "Item 2. Management's Discussion and Analysis 74",
           "Item 1A. Risk Factors 98"])
    sec = extract_sections(html, "10-Q")
    assert sec["mdna"].startswith("MDA paragraph 0.") and sec["mdna"].count("MDA paragraph") == 40
    assert "Risk paragraph" not in sec["mdna"] and "Statements paragraph" not in sec["mdna"]
    assert sec["risk_factors"].count("Risk paragraph") == 30
    assert "MDA paragraph" not in sec["risk_factors"] and "Statements paragraph" not in sec["risk_factors"]


def test_contents_guided_jpmorgan_layout():
    contents = ["Item 1.", "Financial Statements", "Consolidated statements of income (unaudited) for the three months",
                "Notes to consolidated financial statements (unaudited)",
                "Item 2.", "Management's Discussion and Analysis of Financial Condition and Results of Operations.",
                "Executive Overview", "Consolidated Results of Operations", "Liquidity Risk Management",
                "Item 3.", "Quantitative and Qualitative Disclosures About Market Risk.",
                "Item 4.", "Controls and Procedures"]
    body = (["EXECUTIVE OVERVIEW"] + _paras("Overview", 30) + ["CONSOLIDATED RESULTS OF OPERATIONS"]
            + _paras("Results", 20) + ["(in millions) Three months ended September 30,"]  # a caption, not an end
            + ["LIQUIDITY RISK MANAGEMENT"] + _paras("Liquidity", 20)
            + ["Consolidated statements of income (unaudited)"] + _paras("Statement", 20)
            + ["Item 3. Quantitative and Qualitative Disclosures About Market Risk."] + _paras("Market", 5))
    sec = extract_sections(_html(contents + body), "10-Q")
    mdna = sec["mdna"]
    assert mdna.startswith("EXECUTIVE OVERVIEW") and mdna.count("Liquidity paragraph") == 20
    assert "Statement paragraph" not in mdna and "Market paragraph" not in mdna
    assert sec["risk_factors"] == "", "no risk factors in this filing: nothing is invented"


def test_combined_items_heading_fcx_layout():
    title = "Management's Discussion and Analysis of Financial Condition and Results of Operations"
    html = _html(["Part I", "Items 1. and 2. Business and Properties", "Item 1A. Risk Factors",
                  f"Items 7. and 7A. {title}", "Item 8. Financial Statements and Supplementary Data"]
                 + ["Items 1. and 2. Business and Properties."] + _paras("Business", 10)
                 + ["Item 1A. Risk Factors."] + _paras("Risk", 20)
                 + [f"Items 7. and 7A. {title} and Quantitative and Qualitative Disclosures About Market Risk."]
                 + _paras("MDA", 30) + ["Item 8. Financial Statements and Supplementary Data."] + _paras("Statement", 10))
    sec = extract_sections(html, "10-K")
    assert sec["mdna"].count("MDA paragraph") == 30 and "Statement paragraph" not in sec["mdna"]
    assert sec["risk_factors"].count("Risk paragraph") == 20 and "MDA paragraph" not in sec["risk_factors"]


def test_numbered_title_without_the_word_item_moderna_layout():
    contents = ["PART I.", "Item 1.", "Financial Statements", "Item 2.",
                "Management's Discussion and Analysis of Financial Condition and Results of Operations",
                "Item 3.", "Quantitative and Qualitative Disclosures About Market Risk", "Item 4.", "Controls and Procedures"]
    body = (["Item 1. Financial Statements"] + _paras("Statement", 20)
            + ["2. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS"]
            + _paras("MDA", 25) + ["Item 3. Quantitative and Qualitative Disclosures about Market Risk"] + _paras("Market", 5))
    mdna = extract_sections(_html(contents + body), "10-Q")["mdna"]
    assert mdna.startswith("MDA paragraph 0.") and mdna.count("MDA paragraph") == 25
    assert "Statement paragraph" not in mdna and "Market paragraph" not in mdna
