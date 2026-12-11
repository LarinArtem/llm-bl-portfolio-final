"""A demonstration GUI: one self-contained HTML page for one run folder.

    python -m llmbl dashboard            # newest run in the output folder
    python -m llmbl dashboard --run runs/<date>_<id>

The page walks through the pipeline stage by stage using only the files a run
already writes (proposal.csv, views.csv, findings.jsonl, research.json,
compliance.json, fact_sheet.json, manifest.json, and approval.json if a
decision was recorded). It is read-only, like the memo: nothing here can
change a proposal or record an approval.

Filing text is untrusted, so it is embedded as JSON with every `<` escaped and
the page inserts it with `textContent` only.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("dashboard.html")
MAX_NAV_POINTS = 400


def _num(x, nd: int = 6):
    """JSON-safe number: NaN/inf/missing become null."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def _text(path: Path) -> str:
    """Run files are written with the platform's default encoding; read either."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _json(path: Path, default=None):
    return json.loads(_text(path)) if path.exists() else default


def _csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:  # a run with no views writes an empty views.csv
        return pd.DataFrame()


def _banner(text: str) -> str:
    """The data label a report prints near its top as `> **...**` (e.g. for synthetic data)."""
    return next((ln.strip("> *").strip() for ln in text.splitlines()[:6] if ln.startswith("> **")), "")


def _shown_path(run: Path) -> str:
    """The run folder as the user would type it: relative to the working folder when it is inside it."""
    try:
        return run.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return run.resolve().as_posix()


def _memo_parts(run: Path) -> tuple[str, str]:
    """The narrative summary and the data banner (if any) from the memo."""
    path = run / "rebalance_memo.md"
    if not path.exists():
        return "", ""
    text = _text(path)
    body = text.partition("## 1. Summary")[2].partition("\n## 2.")[0]
    narrative = "\n".join(ln for ln in body.strip().splitlines() if not ln.startswith("*Narrative:")).strip()
    return narrative, _banner(text)


def _group_exceptions(exceptions: list[str]) -> list[dict]:
    """'TICKER: issue' lines grouped by issue, as the memo does."""
    grouped: dict[str, list[str]] = {}
    for e in exceptions:
        head, sep, rest = e.partition(": ")
        if sep and head.isupper() and len(head) <= 6 and " " not in head:
            grouped.setdefault(rest, []).append(head)
        else:
            grouped.setdefault(e, [])
    return [{"issue": k, "tickers": v} for k, v in grouped.items()]


def _finding(f: dict) -> dict:
    checks = f.get("checks") or {}
    evidence, checked = f.get("evidence") or [], checks.get("evidence") or []
    if not isinstance(checked, list) or len(checked) != len(evidence):  # one result per quote, in order
        checked = [{}] * len(evidence)
    claim = f.get("metric_claim")
    return {
        "id": f["finding_id"], "category": f.get("category", ""), "change": f.get("change_type", ""),
        "direction": f.get("direction", ""), "materiality": f.get("materiality"), "horizon": f.get("horizon", ""),
        "confidence": _num(f.get("confidence"), 2), "summary": f.get("summary", ""),
        "evidence": [{"passage": e.get("passage_id", ""), "quote": e.get("quote", ""),
                      "result": c.get("result", ""), "match": _num(c.get("match"), 3)}
                     for e, c in zip(evidence, checked)],
        "metric": {"name": claim.get("metric", ""), "direction": claim.get("direction", ""),
                   "check": checks.get("metric", "")} if claim else None,
        "status": f.get("status", ""), "reason": f.get("drop_reason", ""),
    }


def _backtest(folder: Path) -> dict | None:
    if not (folder / "nav.csv").exists():
        return None
    nav = pd.read_csv(folder / "nav.csv", index_col=0)
    step = max(1, math.ceil(len(nav) / MAX_NAV_POINTS))
    nav = nav.iloc[sorted(set(range(0, len(nav), step)) | {len(nav) - 1})]
    metrics = pd.read_csv(folder / "metrics.csv", index_col=0) if (folder / "metrics.csv").exists() else pd.DataFrame()
    summary = folder / "summary.md"
    return {
        "label": _banner(_text(summary)) if summary.exists() else "",
        "dates": [str(d)[:10] for d in nav.index],
        "series": {c: [_num(v, 5) for v in (nav[c] / nav[c].iloc[0])] for c in nav.columns},
        "metrics": [{"name": str(i), **{k: _num(v) for k, v in r.items()}} for i, r in metrics.iterrows()],
        "tests": _json(folder / "tests.json", {}),
    }


def build_data(run: Path, backtest: Path | None = None, names: dict[str, str] | None = None) -> dict:
    """Everything the page shows, as one JSON-serialisable dict."""
    run, names = Path(run), names or {}
    manifest = _json(run / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"{run} is not a run folder (no manifest.json)")
    research = _json(run / "research.json", {})
    prop, views = _csv(run / "proposal.csv"), _csv(run / "views.csv")
    narrative, label = _memo_parts(run)

    findings: dict[str, list[dict]] = {}
    if (run / "findings.jsonl").exists():
        for line in _text(run / "findings.jsonl").splitlines():
            if line.strip():
                f = json.loads(line)
                findings.setdefault(f["ticker"], []).append(_finding(f))
    flat = [f for fs in findings.values() for f in fs]

    trades = []
    for r in prop.to_dict("records"):
        trades.append({
            "ticker": r["ticker"], "name": names.get(r["ticker"], ""), "sector": r.get("sector", ""),
            "action": r.get("action", ""), **{k: _num(r.get(k)) for k in (
                "current", "target", "benchmark", "trade", "active_after", "prior_return", "posterior_return",
                "due_to_views")},
            "trade_usd": _num(r.get("trade_usd"), 0), "shares": _num(r.get("shares"), 0),
            "driver": r.get("driver") if isinstance(r.get("driver"), str) else "",
        })
    big = [t for t in trades if t["trade"] and abs(t["trade"]) > 1e-4 and t["trade_usd"]]
    nav = sorted(t["trade_usd"] / t["trade"] for t in big)[len(big) // 2] if big else None

    sectors: dict[str, dict] = {}
    for t in trades:
        s = sectors.setdefault(t["sector"], {"sector": t["sector"], "current": 0.0, "target": 0.0, "benchmark": 0.0})
        for k in ("current", "target", "benchmark"):
            s[k] += t[k] or 0.0

    returns = {t["ticker"]: t for t in trades}
    view_rows = [{
        "ticker": v["ticker"], "source": v.get("source", ""), **{k: _num(v.get(k)) for k in (
            "z", "alpha", "confidence", "alpha_before_adjustments", "decay", "priced_in_haircut")},
        "age_days": _num(v.get("age_days"), 0), "n_verified": _num(v.get("n_verified"), 0),
        "n_dropped": _num(v.get("n_dropped"), 0),
        "prior": (returns.get(v["ticker"]) or {}).get("prior_return"),
        "posterior": (returns.get(v["ticker"]) or {}).get("posterior_return"),
    } for v in views.to_dict("records")]
    alpha = {v["ticker"]: v["alpha"] for v in view_rows}

    companies = [{
        "ticker": t, "name": names.get(t, ""), "sector": (returns.get(t) or {}).get("sector", ""),
        "status": r.get("status", ""), "filing": r.get("filing", ""), "prior": r.get("prior", ""),
        "url": r.get("source_url", ""), "issues": r.get("issues") or [], "llm_calls": r.get("llm_calls", 0),
        "passages_changed": r.get("passages_changed", 0), "passages_sent": r.get("passages_sent", 0),
        "withheld": r.get("passages_withheld_injection") or [], "alpha": alpha.get(t),
    } for t, r in research.items()]

    compliance = _json(run / "compliance.json", [])
    return {
        "meta": {
            "as_of": manifest.get("as_of"), "cutoff": manifest.get("information_cutoff"),
            "run_id": manifest.get("run_id"), "status": manifest.get("status"), "llm": manifest.get("llm"),
            "prompt_version": manifest.get("prompt_version"), "ic": manifest.get("ic"), "tau": manifest.get("tau"),
            "risk_aversion": manifest.get("risk_aversion"), "narrative": narrative,
            "narrative_source": manifest.get("narrative_source", ""), "label": label, "nav": _num(nav, 0),
            "run_dir": _shown_path(run), "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "cash_before": _num(1 - sum(t["current"] or 0 for t in trades), 4) if trades else None,
            "cash_after": _num(1 - sum(t["target"] or 0 for t in trades), 4) if trades else None,
        },
        "facts": _json(run / "fact_sheet.json", {}),
        "funnel": {
            "names": len(trades), "filings": len(research),
            "passages_changed": sum(c["passages_changed"] for c in companies),
            "passages_sent": sum(c["passages_sent"] for c in companies),
            "llm_calls": sum(c["llm_calls"] for c in companies),
            "withheld": sum(len(c["withheld"]) for c in companies),
            "findings": len(flat), "verified": sum(f["status"] == "verified" for f in flat),
            "discarded": sum(f["status"] != "verified" and f["reason"] != "duplicate" for f in flat),
            "duplicates": sum(f["reason"] == "duplicate" for f in flat),
            "views": len(view_rows),
            # a "trade" that rounds to 0.00% of the portfolio is not counted
            "trades": sum(t["action"] not in ("HOLD", "") and abs(t["trade"] or 0) >= 5e-5 for t in trades),
            "rules": len(compliance), "rules_pass": sum(c.get("status") == "PASS" for c in compliance),
        },
        "companies": companies, "findings": findings, "views": view_rows, "trades": trades,
        "sectors": [{**s, **{k: _num(s[k]) for k in ("current", "target", "benchmark")}} for s in sectors.values()],
        "compliance": compliance,
        "exceptions": _group_exceptions(manifest.get("exceptions") or []),
        "attention": (manifest.get("relaxations") or []) + (manifest.get("repairs") or [])
                     + (manifest.get("human_overrides") or []),
        "approval": _json(run / "approval.json"),
        "backtest": _backtest(Path(backtest)) if backtest else None,
    }


def render(data: dict) -> str:
    # `<` never appears raw in the payload, so no filing text can close the script element
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)


def write_dashboard(run: str | Path, out: str | Path | None = None, backtest: str | Path | None = None,
                    names: dict[str, str] | None = None) -> Path:
    """Write `<run>/dashboard.html` (or `out`) and return its path."""
    run = Path(run)
    out = Path(out) if out else run / "dashboard.html"
    out.write_text(render(build_data(run, backtest, names)), encoding="utf-8")
    return out
