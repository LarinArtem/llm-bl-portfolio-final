"""Independent pre-trade check of proposed weights against the IPS.

This module shares no code with the optimiser on purpose: it recomputes every
limit from the weights alone, so an optimiser bug, a solver tolerance or a
post-processing step cannot approve itself. It runs before a human sees the
proposal; a hard failure sends the proposal back for a re-run, and what cannot
be cured is escalated.

Not checked (needs data this project does not have): the 10%-of-voting-
securities limb of the Investment Company Act s.5(b)(1) test, issuer
aggregation across share classes, and any client-specific exclusions beyond
the restricted list.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..config import IPS

TOL = 1e-5


@dataclass
class RuleResult:
    rule: str
    limit: str
    value: str
    status: str       # PASS | FAIL | WAIVER_REQUIRED
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def check(weights: pd.Series, cash: float, current: pd.Series, current_cash: float, bench: pd.Series,
          sectors: dict[str, str], cov: np.ndarray, ips: IPS, waived: tuple[str, ...] = ()) -> list[RuleResult]:
    """`waived` lists rules the optimiser had to relax; a breach of those is
    reported as WAIVER_REQUIRED (PM sign-off) instead of FAIL."""
    t = list(weights.index)
    w, b, w0 = weights.values.astype(float), bench.reindex(t).values.astype(float), current.reindex(t).values.astype(float)
    out: list[RuleResult] = []

    def add(rule: str, limit: str, value: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else ("WAIVER_REQUIRED" if rule in waived else "FAIL")
        out.append(RuleResult(rule, limit, value, status, detail))

    total = float(w.sum() + cash)
    add("fully_allocated", "weights + cash = 100%", f"{total:.4%}", abs(total - 1) < 1e-4)
    add("long_only", "no short positions", f"min {w.min():.4%}", w.min() >= -TOL)
    add("cash_band", f"{ips.cash_min:.2%} to {ips.cash_max:.2%}", f"{cash:.2%}",
        ips.cash_min - TOL <= cash <= ips.cash_max + TOL)

    i = int(np.argmax(w))
    add("single_name_limit", f"<= {ips.max_weight:.2%}", f"{w[i]:.2%} ({t[i]})", w[i] <= ips.max_weight + TOL)

    restricted = np.array([x in ips.restricted for x in t])
    act = np.where(restricted, 0.0, np.abs(w - b))  # a restricted name is at zero by rule, not by choice
    j = int(np.argmax(act))
    add("active_weight_limit", f"|w - b| <= {ips.max_active_weight:.2%}", f"{act[j]:.2%} ({t[j]})",
        act[j] <= ips.max_active_weight + TOL, "restricted names exempt")

    held = [x for x, r, wi in zip(t, restricted, w) if r and wi > TOL]
    add("restricted_list", "no holdings", ", ".join(held) or "none held", not held)

    sec = pd.Series([sectors[x] for x in t], index=t)
    sw, sb = weights.groupby(sec).sum(), bench.reindex(t).groupby(sec).sum()
    s_max = sw.idxmax()
    add("sector_limit", f"<= {ips.max_sector_weight:.2%}", f"{sw[s_max]:.2%} ({s_max})",
        sw[s_max] <= ips.max_sector_weight + TOL)
    sa = (sw - sb).abs()
    s_act = sa.idxmax()
    add("sector_active_limit", f"|active| <= {ips.max_sector_active:.2%}", f"{sa[s_act]:.2%} ({s_act})",
        sa[s_act] <= ips.max_sector_active + TOL)

    te = float(np.sqrt(max((w - b) @ cov @ (w - b), 0.0)))
    add("tracking_error", f"<= {ips.max_tracking_error:.2%}", f"{te:.2%}", te <= ips.max_tracking_error + 1e-4)

    turnover = 0.5 * float(np.abs(w - w0).sum() + abs(cash - current_cash))
    add("turnover", f"<= {ips.max_turnover:.2%} one-way", f"{turnover:.2%}", turnover <= ips.max_turnover + 1e-4)

    n_held = int((w > TOL).sum())
    add("min_holdings", f">= {ips.min_holdings}", str(n_held), n_held >= ips.min_holdings)

    if ips.diversified_fund_rule:
        big = w > ips.issuer_threshold + 1e-6
        agg = float(w[big].sum())
        add("diversification_5_25", f"positions > {ips.issuer_threshold:.0%} total <= {ips.issuer_aggregate:.0%}",
            f"{agg:.2%} in {int(big.sum())} names", agg <= ips.issuer_aggregate + TOL)
    return out


def summarize(results: list[RuleResult]) -> str:
    if any(r.status == "FAIL" for r in results):
        return "FAIL"
    if any(r.status == "WAIVER_REQUIRED" for r in results):
        return "WAIVER_REQUIRED"
    return "PASS"
