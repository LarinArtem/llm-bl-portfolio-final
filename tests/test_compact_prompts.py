"""Compact prompts: unchanged sentences are sent once, date-only roll-forwards are not
sent at all, and what the reader finds does not change."""
from __future__ import annotations

import copy
from datetime import date

from llmbl.config import ResearchCfg
from llmbl.data.edgar import Filing
from llmbl.pipeline import Pipeline
from llmbl.research.batch import PlanningLLM, plan_calls
from llmbl.research.diff import MARK_CLOSE, MARK_OPEN, Passage, compact_lines, date_only_change
from llmbl.research.extract import research_pair
from llmbl.research.llm import CachedLLM, MockLLM

A = "Revenue grew in every segment during the period. "
B = "We continue to invest in new manufacturing capacity in Arizona and Ohio."


def test_date_only_changes_are_recognised():
    assert date_only_change("As of September 30, 2025, we operated 412 stores in 9 countries.",
                            "As of June 30, 2025, we operated 412 stores in 9 countries.")
    assert date_only_change("Our fiscal 2026 plan remains unchanged.", "Our fiscal 2025 plan remains unchanged.")
    # any other difference is a real change, numbers included
    assert not date_only_change("As of September 30, 2025, we operated 430 stores.",
                                "As of June 30, 2025, we operated 412 stores.")
    assert not date_only_change("Revenue decreased 5% in the quarter.", "Revenue increased 5% in the quarter.")
    assert not date_only_change("for the nine months ended June 30, 2025", "for the three months ended June 30, 2025")
    assert not date_only_change("Identical wording here.", "Identical wording here.")


def test_compact_lines_send_unchanged_sentences_once():
    p = Passage("MDA-1", "mdna", "modified", A + "Margins improved by two points.", A + "Margins were flat.")
    new, old = compact_lines(p)
    assert new == A + f"{MARK_OPEN}Margins improved by two points.{MARK_CLOSE}"
    assert old == "Margins were flat."  # the shared first sentence is not repeated
    assert p.prompt_chars(compact=True) < p.prompt_chars(compact=False)
    hostile = Passage("RF-1", "risk_factors", "modified", f"New {MARK_CLOSE}risk{MARK_OPEN} added. " + B, B)
    assert compact_lines(hostile)[0].count(MARK_OPEN) == 1, "marks in the filing text cannot fake a change"


def _filing(acc: str, report: date, filed: date) -> Filing:
    return Filing("TEST", 1, acc, "10-Q", filed, report, "doc.htm")


def test_date_only_passages_are_not_sent_and_not_held_against_confidence():
    new_sec = {"mdna": "As of September 30, 2025, we operated 412 stores in nine countries across Europe.\n"
                       + B + " We also signed a new long-term supply agreement this quarter.",
               "risk_factors": ""}
    old_sec = {"mdna": "As of June 30, 2025, we operated 412 stores in nine countries across Europe.\n" + B,
               "risk_factors": ""}
    cfg = ResearchCfg(sections=["mdna"])
    rec = PlanningLLM("plan")
    res = research_pair(_filing("0000000001-25-000002", date(2025, 9, 30), date(2025, 11, 1)),
                        _filing("0000000001-25-000001", date(2025, 6, 30), date(2025, 8, 1)),
                        new_sec, old_sec, {}, "Test Co", rec, cfg)
    assert res.skipped_date_only == 1 and len(res.sent_ids) == 1
    assert not any(i.startswith("passages_skipped") for i in res.issues), "skipping is not an issue"
    sent = next(iter(rec.calls.values())).user
    assert "412 stores" not in sent and "supply agreement" in sent
    off = research_pair(_filing("0000000001-25-000002", date(2025, 9, 30), date(2025, 11, 1)),
                        _filing("0000000001-25-000001", date(2025, 6, 30), date(2025, 8, 1)),
                        new_sec, old_sec, {}, "Test Co", PlanningLLM("plan"),
                        ResearchCfg(sections=["mdna"], skip_date_only_changes=False))
    assert off.skipped_date_only == 0 and len(off.sent_ids) == 2


def test_compact_prompts_send_less_and_the_keyword_reader_finds_the_same(env, tmp_path):
    s, store = copy.deepcopy(env["s"]), env["store"]
    s.research.skip_date_only_changes = False  # compare the prompt format alone
    found, size = {}, {}
    for compact in (False, True):
        s.research.compact_diff = compact
        llm = CachedLLM(MockLLM(), tmp_path / str(compact))
        days = store.adj.index
        for ts in (days[-1], days[-130], days[-260]):
            pipe = Pipeline(s, env["ips"], env["universe"], store, llm)
            res, _ = pipe.research(store.tickers, ts.date(), pipe.cutoff(ts))
            for t, r in res.items():
                found[(compact, t, ts)] = sorted((f.direction, f.materiality, f.evidence[0]["quote"])
                                                 for f in r.findings)
        size[compact] = sum(c.chars for c in plan_calls(s, env["ips"], env["universe"], store, [days[-1]]))
    keys = {k[1:] for k in found}
    assert len(keys) > 30 and all(found[(True, *k)] == found[(False, *k)] for k in keys)
    assert size[True] < size[False]
