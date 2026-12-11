"""Stage 4b: the transparent, statistical mapping from verified findings to
Black-Litterman views (pain point P2).

    findings --score, averaged per company--> raw_i --cross-section--> z_i
    alpha_i = IC * residual_vol_i * z_i * decay(age) * (1 - priced_in_haircut)     [Grinold & Kahn]
    view:   E[r_i] = pi_i + alpha_i,   uncertainty from confidence c_i

Nothing here is learned from the LLM: the model supplies direction,
materiality and confidence inside fixed ranges; every coefficient that turns
those into a return number is a setting a human can read, change and test.
The information coefficient (IC) in particular is an *assumption* until the
backtest's IC diagnostics support it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..config import ViewCfg
from ..research.extract import ResearchResult
from ..research.schema import FindingRecord

HORIZON_WEIGHT = {"short": 1.0, "medium": 1.0, "long": 0.5}
DIRECTION = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}


@dataclass
class View:
    ticker: str
    source: str                 # llm | momentum | override
    z: float
    alpha: float                # annualised, after decay / haircut / cap
    confidence: float
    raw_score: float = 0.0
    alpha_before_adjustments: float = 0.0
    decay: float = 1.0
    priced_in_haircut: float = 0.0
    abnormal_return_since_filing: float = 0.0
    age_days: int = 0
    n_verified: int = 0
    n_dropped: int = 0
    finding_ids: list[str] = field(default_factory=list)
    filing: str = ""
    source_url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def finding_score(f: FindingRecord) -> float:
    w = DIRECTION[f.direction] * (f.materiality / 5.0) * HORIZON_WEIGHT[f.horizon] * float(np.clip(f.confidence, 0.2, 1.0))
    if f.checks.get("metric") == "consistent":
        w *= 1.25  # the numbers back the narrative
    return w


def scored(f: FindingRecord, min_materiality: int = 1) -> bool:
    """A verified finding rated at least `min_materiality` (1-5) counts in the score;
    the others stay in the audit trail."""
    return f.status == "verified" and f.materiality >= min_materiality


def raw_scores(research: dict[str, ResearchResult], min_materiality: int = 1) -> pd.DataFrame:
    """A company's raw score is the average score of its verified findings rated
    at least `min_materiality` (minor changes, which most findings are, add noise).

    An average, not a sum, so a long filing that yields many findings does not
    score more extreme than a short one with the same news. Neutral findings
    count in the average (they score 0 and pull it toward zero); a company with
    no such findings scores 0. How much evidence there is enters the view's
    confidence instead (`breadth` in build_views)."""
    rows = []
    for t, r in research.items():
        if r.status != "ok":
            continue  # nothing could be read for this name: it gets no score and no view
        ver = [f for f in r.findings if scored(f, min_materiality)]
        bad = [f for f in r.findings if f.status == "dropped" and f.drop_reason != "duplicate"]
        raw = sum(finding_score(f) for f in ver) / len(ver) if ver else 0.0
        rows.append({"ticker": t, "raw": raw, "n_verified": len(ver),
                     "n_dropped": len(bad), "issues": len([i for i in r.issues if not i.startswith("section_not_found")])})
    return pd.DataFrame(rows, columns=["ticker", "raw", "n_verified", "n_dropped", "issues"]).set_index("ticker")


def zscores(raw: pd.Series, winsor: float) -> pd.Series:
    sd = raw.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-9:
        return raw * 0.0
    return ((raw - raw.mean()) / sd).clip(-winsor, winsor)


def build_views(research: dict[str, ResearchResult], resid_vol: pd.Series, beta: pd.Series,
                returns: pd.DataFrame, bench_returns: pd.Series, as_of: date, cfg: ViewCfg,
                ic: float | None = None) -> tuple[list[View], pd.DataFrame]:
    """Returns (views, per-ticker diagnostics for every scored name)."""
    ic = cfg.ic if ic is None else ic
    sc = raw_scores(research, cfg.min_materiality)
    sc = sc[sc.index.isin(resid_vol.index)]
    if len(sc) < cfg.min_names_scored:
        sc["z"] = 0.0
        return [], sc
    sc["z"] = zscores(sc["raw"], cfg.z_winsor)
    for col in ("alpha", "confidence", "decay", "haircut", "abnormal_return", "age_days"):
        sc[col] = np.nan
    views: list[View] = []
    for t, row in sc.iterrows():
        r = research[t]
        age = (as_of - r.filing.filing_date).days
        decay = 0.5 ** (age / cfg.half_life_days)
        gross = ic * resid_vol[t] * row["z"]
        # --- already in the price? compare the view with the stock's move since the filing
        win = returns.loc[pd.Timestamp(r.filing.filing_date):pd.Timestamp(as_of), t].dropna()
        mkt = bench_returns.reindex(win.index).fillna(0.0)
        ar = float((win - beta[t] * mkt).sum())
        haircut = 0.0
        if cfg.priced_in_enabled and len(win) and gross != 0:
            sd = resid_vol[t] * np.sqrt(len(win) / 252)
            haircut = cfg.priced_in_max_haircut * float(np.clip(np.sign(gross) * ar / (cfg.priced_in_sigmas * sd), 0, 1))
        alpha = float(np.clip(gross * decay * (1 - haircut), -cfg.alpha_cap, cfg.alpha_cap))
        # --- confidence: how much of what the LLM said survived the checks, and how much there is
        n_v, n_d = int(row["n_verified"]), int(row["n_dropped"])
        survive = n_v / (n_v + n_d) if n_v + n_d else 1.0
        breadth = min(1.0, n_v / 3)
        conf = cfg.base_confidence * (0.5 + 0.5 * survive) * (0.7 + 0.3 * breadth) * (0.85 if row["issues"] else 1.0)
        conf = float(np.clip(conf, cfg.min_confidence, cfg.max_confidence))
        sc.loc[t, ["alpha", "confidence", "decay", "haircut", "abnormal_return", "age_days"]] = [
            alpha, conf, decay, haircut, ar, age]
        if abs(row["z"]) < cfg.z_min or abs(alpha) < 1e-6:
            continue  # no news is not a view
        views.append(View(
            ticker=t, source="llm", z=float(row["z"]), alpha=alpha, confidence=conf, raw_score=float(row["raw"]),
            alpha_before_adjustments=float(gross), decay=float(decay), priced_in_haircut=haircut,
            abnormal_return_since_filing=ar, age_days=age, n_verified=n_v, n_dropped=n_d,
            finding_ids=[f.finding_id for f in r.findings if scored(f, cfg.min_materiality)],
            filing=r.filing.ref, source_url=r.filing.url))
    return views, sc


def momentum_views(adj: pd.DataFrame, tickers: list[str], resid_vol: pd.Series, cfg: ViewCfg) -> list[View]:
    """Optional price-only view (12-month return skipping the latest month)."""
    if len(adj) < 253:
        return []
    mom = (adj[tickers].iloc[-22] / adj[tickers].iloc[-253] - 1).dropna()
    z = zscores(mom, cfg.z_winsor)
    out = []
    for t in z.index:
        if abs(z[t]) < cfg.z_min:
            continue
        alpha = float(np.clip(cfg.momentum_ic * resid_vol[t] * z[t], -cfg.alpha_cap, cfg.alpha_cap))
        out.append(View(t, "momentum", float(z[t]), alpha, cfg.base_confidence, raw_score=float(mom[t]),
                        alpha_before_adjustments=alpha))
    return out
