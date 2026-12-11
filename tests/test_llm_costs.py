"""Cost controls: token-usage logging, effort and structured-output requests,
cache-only runs, the pilot, and Message Batch prefetch. A fake API client
stands in for Anthropic, so these tests send nothing and cost nothing."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from llmbl.backtest.engine import backtest_schedule, run_backtest
from llmbl.config import ResearchCfg
from llmbl.research.batch import plan_calls, prefetch
from llmbl.research.llm import AnthropicLLM, CachedLLM, CacheMiss, MockLLM, findings_schema
from llmbl.research.pilot import run_pilot
from llmbl.research.prompts import EXTRACT_SYSTEM, NARRATIVE_SYSTEM
from llmbl.research.usage import describe, summarize

MODEL = "claude-sonnet-5-5"
IN_TOK, OUT_TOK = 1000, 200
LIST_PRICE = (IN_TOK * 2.0 + OUT_TOK * 10.0) / 1e6  # one fake call at Sonnet 5.5 list prices
WINDOW = ("2025-01-01", "2025-06-30")
_reader = MockLLM()


def mock_reply(params: dict) -> str:
    return _reader.complete(params["system"], params["messages"][0]["content"], params["max_tokens"])


def _message(text: str):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], model=MODEL, stop_reason="end_turn",
                           usage=SimpleNamespace(input_tokens=IN_TOK, output_tokens=OUT_TOK,
                                                 cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeBatches:
    """Message Batches look-alike: each batch reports 'in progress' once, then 'ended'."""

    def __init__(self, reply):
        self.reply, self.batches, self.checks = reply, {}, 0

    def create(self, requests):
        bid = f"msgbatch_{len(self.batches)}"
        self.batches[bid] = list(requests)
        return SimpleNamespace(id=bid)

    def retrieve(self, bid):
        self.checks += 1
        n, ended = len(self.batches[bid]), self.checks % 2 == 0
        return SimpleNamespace(processing_status="ended" if ended else "in_progress",
                               request_counts=SimpleNamespace(processing=0 if ended else n, succeeded=n if ended else 0,
                                                              errored=0, canceled=0, expired=0))

    def results(self, bid):
        for r in self.batches[bid]:
            yield SimpleNamespace(custom_id=r["custom_id"],
                                  result=SimpleNamespace(type="succeeded", message=_message(self.reply(r["params"]))))


class FakeClient:
    """Answers like the Messages API; `live` records every call made outside a batch."""

    def __init__(self, reply=mock_reply):
        self.live: list[dict] = []
        self._reply = reply
        self.messages = SimpleNamespace(create=self._create, batches=FakeBatches(reply))

    def _create(self, **params):
        self.live.append(params)
        return _message(self._reply(params))


def test_requests_carry_effort_and_schema_but_never_tools():
    client = FakeClient()
    llm = AnthropicLLM(MODEL, effort="low", structured=True, client=client)
    p = llm.request(EXTRACT_SYSTEM, "passages", 4000)
    assert p["output_config"]["effort"] == "low" and "tools" not in p
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert "format" not in llm.request(NARRATIVE_SYSTEM, "facts", 700)["output_config"]  # the memo prose stays prose
    assert llm.name == f"anthropic:{MODEL}@low+schema"  # settings are part of the cache key
    plain = AnthropicLLM(MODEL, client=client)
    assert "output_config" not in plain.request(EXTRACT_SYSTEM, "passages", 4000)
    assert plain.name == f"anthropic:{MODEL}"  # default settings keep existing cache entries valid
    schema = findings_schema()
    finding = schema["$defs"]["Finding"]
    assert schema["properties"]["findings"]["type"] == "array" and finding["additionalProperties"] is False
    assert set(finding["properties"]["direction"]["enum"]) == {"positive", "negative", "neutral"}
    with pytest.raises(ValueError, match="effort"):
        ResearchCfg(effort="extreme")


def test_usage_is_logged_and_priced_and_cache_only_refuses_new_calls(tmp_path):
    client = FakeClient(lambda p: '{"findings": []}')
    llm = CachedLLM(AnthropicLLM(MODEL, client=client), tmp_path)
    llm.complete("system", "user", 100)
    llm.complete("system", "user", 100)
    assert (llm.misses, llm.hits, len(client.live)) == (1, 1, 1)
    new = summarize(llm.new_usage())
    assert new["input_tokens"] == IN_TOK and new["cost_usd"] == pytest.approx(LIST_PRICE)
    line = describe(new, llm.hits)
    assert "1 new LLM call," in line and "1 answered from cache" in line
    assert llm.stored_usage()[0]["prompt_chars"] == len("system") + len("user")
    assert summarize([{**llm.new_usage()[0], "batch": True}])["cost_usd"] == pytest.approx(LIST_PRICE / 2)
    assert summarize([{"model": "a-model-without-a-price", "input_tokens": 5}])["cost_usd"] is None
    strict = CachedLLM(llm.inner, tmp_path, cache_only=True)
    assert strict.complete("system", "user", 100) == '{"findings": []}'
    with pytest.raises(CacheMiss):
        strict.complete("system", "something else", 100)
    assert len(client.live) == 1, "cache-only never reaches the API"


def test_prefetch_covers_every_call_the_backtest_makes(env, tmp_path):
    s, store = copy.deepcopy(env["s"]), env["store"]
    client = FakeClient()
    llm = CachedLLM(AnthropicLLM(MODEL, client=client), tmp_path)
    _, dates = backtest_schedule(s, store, *WINDOW)
    rep = prefetch(llm, lambda: plan_calls(s, env["ips"], env["universe"], store, dates, cache=llm),
                   poll_seconds=0, sleep=lambda _: None, progress=lambda *_: None)
    assert rep["submitted"] == rep["succeeded"] > 20 and not rep["pending"] and not client.live
    assert len(client.messages.batches.batches) == 1, "every reply parsed, so no follow-up batch"
    assert json.loads((llm.dir / "batches.json").read_text()) == {}, "nothing left pending"
    # the backtest, with the same settings and forbidden to call the API, finds every reply in the cache
    strict = CachedLLM(llm.inner, tmp_path, cache_only=True)
    run_backtest(s, env["ips"], env["universe"], store, {"llm_views": strict}, *WINDOW, progress=lambda *_: None)
    assert strict.misses == 0 and strict.hits >= rep["submitted"] and not client.live
    paid = summarize(strict.log)
    assert paid["batch_calls"] == paid["calls"]
    assert paid["cost_usd"] == pytest.approx(paid["calls"] * LIST_PRICE / 2), "batch replies cost half"


def test_pilot_compares_settings_and_projects_the_backtest(env, tmp_path):
    s = copy.deepcopy(env["s"])
    s.output_dir = str(tmp_path / "runs")
    client = FakeClient()

    def factory(model, effort):
        return CachedLLM(AnthropicLLM(model, effort=effort, client=client), tmp_path)

    asked: list[str] = []
    df, out = run_pilot(s, env["ips"], env["universe"], env["store"], [(MODEL, None), (MODEL, "low")], 6,
                        env["last_day"], factory, window=WINDOW, confirm=lambda q: asked.append(q) or True,
                        progress=lambda *_: None)
    assert asked, "asked before spending"
    assert len(df) == 2 and (df.filings == 6).all() and (df.cost_usd > 0).all()
    assert "effort low" in df.loc[1, "setting"] and df.loc[1, "rank_corr_with_first"] == 1.0  # same replies
    assert (df.backtest_calls > 20).all()
    assert df.backtest_batch_usd.tolist() == pytest.approx((df.backtest_usd / 2).tolist(), abs=0.011)
    assert (out / "pilot.md").exists() and (out / "pilot.csv").exists()
    n_live = len(client.live)
    run_pilot(s, env["ips"], env["universe"], env["store"], [(MODEL, None), (MODEL, "low")], 6, env["last_day"],
              factory, window=None, confirm=lambda q: pytest.fail("nothing new to pay for"),
              progress=lambda *_: None)
    assert len(client.live) == n_live, "a second pilot is answered from the cache"


def test_api_research_runs_in_parallel_with_the_same_results(env, tmp_path):
    import threading
    import time

    from llmbl.pipeline import Pipeline

    active, peak, lock = [0], [0], threading.Lock()

    def slow_reply(params):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return mock_reply(params)

    s, store = copy.deepcopy(env["s"]), env["store"]
    ts = store.adj.index[-1]

    def research(concurrency: int, folder: str):
        s.research.concurrency = concurrency
        llm = CachedLLM(AnthropicLLM(MODEL, client=FakeClient(slow_reply)), tmp_path / folder)
        pipe = Pipeline(s, env["ips"], env["universe"], store, llm)
        res, notes = pipe.research(store.tickers, ts.date(), pipe.cutoff(ts))
        return {t: [f.to_dict() for f in r.findings] for t, r in res.items()}, notes, llm

    serial, notes1, _ = research(1, "serial")
    assert peak[0] == 1
    peak[0] = 0
    parallel, notes4, llm = research(4, "parallel")
    assert 1 < peak[0] <= 4, "several companies at once, never more than asked"
    assert parallel == serial and notes4 == notes1, "same findings and notes, in the same order"
    assert llm.misses == len(llm.new_usage()) == len(llm.log) and all(u.get("model") for u in llm.log)


def test_cut_off_reply_is_retried_with_a_larger_budget(tmp_path):
    from datetime import date

    from llmbl.data.edgar import Filing
    from llmbl.research.extract import RETRY_MAX_TOKENS, research_pair

    budgets: list[int] = []

    def reply(params):  # the first reply is cut off mid-JSON, as when thinking uses up max_tokens
        budgets.append(params["max_tokens"])
        return '{"findings": [{"category": "demand_rev' if len(budgets) == 1 else '{"findings": []}'

    llm = CachedLLM(AnthropicLLM(MODEL, client=FakeClient(reply)), tmp_path)
    para = "We continue to invest in new manufacturing capacity in Arizona and Ohio for the coming years."
    new = Filing("TEST", 1, "0000000001-25-000002", "10-Q", date(2025, 11, 1), date(2025, 9, 30), "d.htm")
    old = Filing("TEST", 1, "0000000001-25-000001", "10-Q", date(2025, 8, 1), date(2025, 6, 30), "d.htm")
    res = research_pair(new, old, {"mdna": para + " Demand weakened sharply this quarter."}, {"mdna": para}, {},
                        "Test Co", llm, ResearchCfg(sections=["mdna"]))
    assert budgets == [ResearchCfg().max_tokens, RETRY_MAX_TOKENS] == [16000, 21000]
    assert res.status == "ok" and not any(i.startswith("llm_failed") for i in res.issues)


def test_mock_prefetch_fills_the_cache_locally(env, tmp_path):
    s = copy.deepcopy(env["s"])
    llm = CachedLLM(MockLLM(), tmp_path)
    ts = env["store"].adj.index[-1]

    def plan():
        return plan_calls(s, env["ips"], env["universe"], env["store"], [ts], cache=llm)

    rep = prefetch(llm, plan, progress=lambda *_: None)
    assert rep["local"] > 0 and not rep["batches"]
    assert plan() == [], "nothing left to send"
