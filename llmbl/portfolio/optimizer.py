"""Stage 5: constrained portfolio optimisation (proposes only).

    maximise   mu'w - (delta/2) w' Sigma_post w - cost * |w - w_current|_1
    subject to the IPS: budget and cash band, long-only, single-name cap,
               active-weight band, sector caps and bands, ex-ante tracking
               error, one-way turnover, restricted list

The problem is convex (a second-order cone programme), so the answer is the
global optimum and is reproducible. The 5%/25% diversification rule is not
convex; it is handled by a repair step that caps all but the largest few
positions at 5% and re-solves.

If the IPS cannot be met from the current portfolio (for example the turnover
budget is too small to cure an inherited breach), limits are relaxed in a
fixed order and only as far as needed: turnover is raised to the smallest
value that satisfies the other limits, then tracking error is loosened. Every
relaxation is recorded so the PM must sign it off.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

from ..config import IPS, OptCfg


class OptimizationError(RuntimeError):
    pass


@dataclass
class OptProblem:
    tickers: list[str]
    sectors: list[str]
    mu: np.ndarray             # posterior expected excess returns
    cov_post: np.ndarray       # for the utility (includes estimation risk)
    cov: np.ndarray            # for tracking error
    bench: np.ndarray
    w0: np.ndarray             # current stock weights
    cash0: float
    delta: float


@dataclass
class OptResult:
    weights: pd.Series
    cash: float
    relaxations: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    solver_status: str = ""
    expected_excess_return: float = 0.0
    relax_level: int = 0


# relaxation ladder: (tracking-error multiple or None = no limit, relax turnover?)
LADDER = [(1.0, False), (1.0, True), (1.5, True), (None, True)]


def _solve(p: OptProblem, ips: IPS, cfg: OptCfg, margin: float, extra_caps: dict[int, float],
           te_mult: float | None, to_limit: float | None, minimise_turnover: bool = False):
    """One convex solve. Returns (weights, cash, status, lb, ub, one-way turnover) or None if infeasible.
    With `minimise_turnover` the objective is the smallest trade that satisfies the other limits."""
    n = len(p.tickers)
    w, cash = cp.Variable(n), cp.Variable()
    restricted = np.array([t in ips.restricted for t in p.tickers])
    ub = np.minimum(ips.max_weight, p.bench + ips.max_active_weight) * (1 - margin)
    lb = np.maximum(0.0, p.bench - ips.max_active_weight * (1 - margin))
    for i, c in extra_caps.items():
        ub[i] = min(ub[i], c)
    ub[restricted], lb[restricted] = 0.0, 0.0  # restricted names are sold; the active band cannot apply to them
    if np.any(lb > ub + 1e-12):
        return None  # a cap contradicts the active-weight band: infeasible, never silently overridden
    cons = [cp.sum(w) + cash == 1, cash >= ips.cash_min, cash <= ips.cash_max, w >= lb, w <= ub]
    for s in sorted(set(p.sectors)):
        idx = [i for i, x in enumerate(p.sectors) if x == s]
        sb = float(p.bench[idx].sum())
        cons += [cp.sum(w[idx]) <= ips.max_sector_weight * (1 - margin),
                 cp.sum(w[idx]) <= sb + ips.max_sector_active * (1 - margin),
                 cp.sum(w[idx]) >= sb - ips.max_sector_active * (1 - margin)]
    if te_mult is not None:
        L = np.linalg.cholesky(p.cov + 1e-10 * np.eye(n))
        cons.append(cp.norm(L.T @ (w - p.bench), 2) <= ips.max_tracking_error * te_mult * (1 - margin))
    traded = cp.norm1(w - p.w0) + cp.abs(cash - p.cash0)   # two-way
    if to_limit is not None:
        cons.append(traded <= 2 * to_limit)
    if minimise_turnover:
        obj = cp.Minimize(traded)
    else:
        cost = cfg.cost_bps / 1e4 / cfg.cost_horizon_years
        obj = cp.Maximize(p.mu @ w - 0.5 * p.delta * cp.quad_form(w, cp.psd_wrap(p.cov_post))
                          - cost * cp.norm1(w - p.w0))
    prob = cp.Problem(obj, cons)
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver)
        except (cp.SolverError, ValueError):
            continue
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
            wv = np.asarray(w.value).ravel()
            return wv, float(cash.value), f"{prob.status} ({solver})", lb, ub, 0.5 * float(traded.value)
        if prob.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
            return None
    return None


def _solve_ladder(p: OptProblem, ips: IPS, cfg: OptCfg, margin: float, extra: dict[int, float]):
    """Try the IPS as written, then relax only as far as needed. When turnover
    is the obstacle, the limit is raised to the *minimum* turnover that
    satisfies the remaining limits (plus 2%), not removed."""
    for level, (te_mult, relax_to) in enumerate(LADDER):
        if not relax_to:
            sol = _solve(p, ips, cfg, margin, extra, te_mult, ips.max_turnover * (1 - margin))
            if sol is not None:
                return sol, level, ips.max_turnover, ""
            continue
        least = _solve(p, ips, cfg, margin, extra, te_mult, None, minimise_turnover=True)
        if least is None:
            continue
        needed = max(least[5] * 1.02 + 1e-5, ips.max_turnover * (1 - margin))
        sol = _solve(p, ips, cfg, margin, extra, te_mult, needed)
        if sol is None:
            continue
        notes = []
        if needed > ips.max_turnover + 1e-9:
            notes.append(f"turnover limit raised from {ips.max_turnover:.1%} to {needed:.1%}, the least that "
                         f"satisfies the other limits")
        if te_mult is None:
            notes.append("tracking-error limit removed")
        elif te_mult != 1.0:
            notes.append(f"tracking-error limit raised from {ips.max_tracking_error:.1%} to "
                         f"{ips.max_tracking_error * te_mult:.1%}")
        return sol, level, needed, "; ".join(notes)
    return None, 0, ips.max_turnover, ""


def _within_aggregate_limits(w: np.ndarray, p: OptProblem, ips: IPS, te_mult: float | None,
                             to_limit: float) -> bool:
    """Sector, tracking-error, turnover and cash limits in force for this solve."""
    for sec in set(p.sectors):
        idx = [i for i, x in enumerate(p.sectors) if x == sec]
        sw, sb = w[idx].sum(), p.bench[idx].sum()
        if sw > ips.max_sector_weight + 1e-7 or abs(sw - sb) > ips.max_sector_active + 1e-7:
            return False
    if te_mult is not None and np.sqrt(max((w - p.bench) @ p.cov @ (w - p.bench), 0)) > ips.max_tracking_error * te_mult + 1e-7:
        return False
    cash = 1 - w.sum()
    if 0.5 * (np.abs(w - p.w0).sum() + abs(cash - p.cash0)) > to_limit + 1e-7:
        return False
    return ips.cash_min - 1e-9 <= cash <= ips.cash_max + 1e-9


def _clean(w: np.ndarray, p: OptProblem, ips: IPS, cfg: OptCfg, lb: np.ndarray, ub: np.ndarray,
           te_mult: float | None, to_limit: float) -> np.ndarray:
    """Drop dust: tiny trades are not worth a ticket, tiny positions are not holdings.
    A tiny trade is only cancelled if the current weight already satisfies the
    bounds the solve used (otherwise the trade is what cures a breach), and the
    cleaned portfolio is only used if it still meets the aggregate limits."""
    out = np.clip(w, 0.0, None)
    out[out < 1e-5] = 0.0
    small = (np.abs(out - p.w0) < cfg.min_trade) & (p.w0 >= lb - 1e-9) & (p.w0 <= ub + 1e-9)
    cand = np.where(small, p.w0, out)
    return cand if _within_aggregate_limits(cand, p, ips, te_mult, to_limit) else out


def diversification_breach(w: np.ndarray, ips: IPS) -> float:
    """Total weight in positions above the issuer threshold, minus the allowance (positive = breach)."""
    big = w[w > ips.issuer_threshold + 1e-6]
    return float(big.sum() - ips.issuer_aggregate)


def optimize(p: OptProblem, ips: IPS, cfg: OptCfg, margin: float = 0.0) -> OptResult:
    """Solve, relaxing limits only if needed, then repair the 5%/25% rule."""
    extra: dict[int, float] = {}
    repairs: list[str] = []
    best: tuple[np.ndarray, str, int, str] | None = None
    for _round in range(3):
        sol, level, to_limit, note = _solve_ladder(p, ips, cfg, margin, extra)
        if sol is None:
            if best is None:
                raise OptimizationError("no portfolio satisfies the position, sector and cash limits "
                                        "even with turnover and tracking-error limits relaxed")
            # the repair itself is infeasible (typically a benchmark that concentrates more than the
            # rule allows, combined with tight active bands): return the unrepaired portfolio and
            # let the compliance check report the breach for escalation
            repairs[-1] += " - NOT ACHIEVABLE together with the other limits; breach left for escalation"
            break
        w = _clean(sol[0], p, ips, cfg, sol[3], sol[4], LADDER[level][0], to_limit)
        best = (w, sol[2], level, note)
        if not ips.diversified_fund_rule or diversification_breach(w, ips) <= 1e-6:
            break
        # keep the largest k positions above 5% (k chosen so they cannot exceed 25% in total)
        k = int(ips.issuer_aggregate // ips.max_weight)
        order = np.argsort(-w)
        allowed = set(order[:k].tolist())
        extra = {i: ips.issuer_threshold - 1e-5 for i in range(len(w)) if i not in allowed}
        repairs.append(f"5%/25% rule: all but the {k} largest positions capped at {ips.issuer_threshold:.0%}")
    w, status, level, note = best
    res = OptResult(pd.Series(w, index=p.tickers), float(1 - w.sum()), repairs=repairs, solver_status=status,
                    expected_excess_return=float(p.mu @ w))
    if note:
        res.relax_level = level
        res.relaxations.append(note)
    return res
