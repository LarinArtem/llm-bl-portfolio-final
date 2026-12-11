"""The demonstration dashboard: built from run files only, and safe against hostile filing text."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

from llmbl.report.dashboard import MAX_NAV_POINTS, build_data, render, write_dashboard

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "sample_run"   # synthetic run, fictional companies


def _payload(html: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_dashboard_matches_the_run_files():
    data = build_data(EXAMPLE, names={"ALDR": "Alder Example Co"})
    manifest = json.loads((EXAMPLE / "manifest.json").read_text())
    proposal = pd.read_csv(EXAMPLE / "proposal.csv")
    findings = [json.loads(ln) for ln in (EXAMPLE / "findings.jsonl").read_text().splitlines() if ln.strip()]
    f = data["funnel"]
    assert data["meta"]["status"] == manifest["status"] and data["meta"]["as_of"] == manifest["as_of"]
    assert f["names"] == len(proposal) == len(data["trades"])
    assert f["findings"] == len(findings)
    assert f["verified"] == sum(x["status"] == "verified" for x in findings)
    assert f["verified"] + f["discarded"] + f["duplicates"] == f["findings"]
    assert f["views"] == len(pd.read_csv(EXAMPLE / "views.csv")) > 0
    assert f["rules_pass"] <= f["rules"] == len(data["compliance"])
    assert data["approval"]["decision"] == "approve"          # the sample run carries a recorded decision
    assert data["backtest"] is None                           # none was passed
    assert next(t for t in data["trades"] if t["ticker"] == "ALDR")["name"] == "Alder Example Co"
    dropped = next(x for fs in data["findings"].values() for x in fs if x["status"] != "verified")
    assert dropped["reason"] and dropped["evidence"][0]["result"] == "quote_not_found"


def test_filing_text_cannot_break_out_of_the_page(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(EXAMPLE, run)
    hostile = '</script><script>alert(1)</script><!-- <img src=x onerror=alert(2)>'
    first = json.loads((run / "findings.jsonl").read_text().splitlines()[0])
    first.update(finding_id="HOSTILE-F01", summary=hostile, evidence=[{"passage_id": "MDA-1", "quote": hostile}])
    with (run / "findings.jsonl").open("a") as fh:
        fh.write(json.dumps(first) + "\n")
    out = write_dashboard(run)
    html = out.read_text(encoding="utf-8")
    assert out == run / "dashboard.html"
    assert html.count("</script>") == 2 and "<script>alert" not in html and "<img" not in html
    assert any(x["summary"] == hostile for fs in _payload(html)["findings"].values() for x in fs)   # intact as data
    assert "innerHTML" not in html                            # the page builds DOM with text nodes only


def test_backtest_series_are_thinned_and_rebased(tmp_path):
    days = pd.bdate_range("2021-01-04", periods=3 * MAX_NAV_POINTS)
    nav = pd.DataFrame({"no_views": 2.0 + 0.001 * pd.RangeIndex(len(days)), "benchmark": 2.0}, index=days)
    nav.rename_axis("date").to_csv(tmp_path / "nav.csv")
    bt = build_data(EXAMPLE, backtest=tmp_path)["backtest"]
    assert len(bt["dates"]) <= MAX_NAV_POINTS + 1
    assert bt["dates"][0] == "2021-01-04" and bt["dates"][-1] == str(days[-1].date())   # both ends kept
    assert bt["series"]["no_views"][0] == 1.0 and bt["series"]["benchmark"][-1] == 1.0
    assert bt["metrics"] == [] and bt["tests"] == {}
    assert "__DATA__" not in render(build_data(EXAMPLE, backtest=tmp_path))
