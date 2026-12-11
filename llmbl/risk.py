"""Risk model and benchmark construction (the 'quantitative signals and risk
estimates' box of the design): covariance, volatility, beta, residual risk."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .config import IPS, RiskCfg

TRADING_DAYS = 252


@dataclass
class RiskModel:
    tickers: list[str]
    cov: np.ndarray            # annualised covariance of excess returns
    n_obs: int
    shrinkage: float

    @property
    def vol(self) -> pd.Series:
        return pd.Series(np.sqrt(np.diag(self.cov)), index=self.tickers)

    def beta(self, bench: np.ndarray) -> pd.Series:
        return pd.Series(self.cov @ bench / float(bench @ self.cov @ bench), index=self.tickers)

    def resid_vol(self, bench: np.ndarray) -> pd.Series:
        b = self.beta(bench).values
        var = np.diag(self.cov) - b ** 2 * float(bench @ self.cov @ bench)
        return pd.Series(np.sqrt(np.clip(var, 1e-8, None)), index=self.tickers)


def estimate_risk(returns: pd.DataFrame, tickers: list[str], cfg: RiskCfg) -> RiskModel:
    """Ledoit-Wolf shrinkage covariance on the trailing window. Sample
    covariances of ~30 names over ~500 days are noisy enough to mislead an
    optimiser; shrinkage toward a scaled identity is the standard remedy."""
    window = returns[tickers].iloc[-cfg.lookback_days:].dropna(how="any")
    if len(window) < cfg.min_days:
        raise ValueError(f"only {len(window)} complete return days for the risk model, need {cfg.min_days}")
    lw = LedoitWolf().fit(window.values)
    return RiskModel(tickers, lw.covariance_ * TRADING_DAYS, len(window), float(lw.shrinkage_))


def cap_weights(w: pd.Series, cap: float) -> pd.Series:
    """Cap each weight at `cap`, redistributing the excess pro rata."""
    w = w / w.sum()
    if cap * len(w) < 1 - 1e-9:
        raise ValueError(f"benchmark cap {cap:.1%} is infeasible for {len(w)} names")
    capped = pd.Series(False, index=w.index)
    for _ in range(len(w)):
        over = (w > cap + 1e-12) & ~capped
        if not over.any():
            break
        capped |= over
        w[capped] = cap
        free = ~capped
        w[free] *= (1 - cap * capped.sum()) / w[free].sum()
    return w


def benchmark_weights(ips: IPS, caps: pd.Series, tickers: list[str],
                      file_weights: pd.Series | None = None) -> tuple[pd.Series, list[str]]:
    """Benchmark over the eligible names. Returns (weights, notes)."""
    notes: list[str] = []
    if ips.benchmark == "file":
        if file_weights is None:
            raise ValueError("IPS benchmark is 'file' but benchmark_file could not be read")
        w = file_weights.reindex(tickers).fillna(0.0)
        if w.sum() <= 0:
            raise ValueError("benchmark file has no weight in the eligible universe")
        return w / w.sum(), notes
    if ips.benchmark == "equal_weighted":
        return pd.Series(1.0 / len(tickers), index=tickers), notes
    c = caps.reindex(tickers).astype(float)
    if c.isna().all():
        notes.append("no market capitalisations available: benchmark falls back to equal weights")
        return pd.Series(1.0 / len(tickers), index=tickers), notes
    if c.isna().any():
        missing = list(c.index[c.isna()])
        notes.append(f"market cap unknown for {missing}: median cap assumed in the benchmark")
        c = c.fillna(c.median())
    w = c / c.sum()
    return (cap_weights(w, ips.benchmark_cap) if ips.benchmark == "capped_cap_weighted" else w), notes


def portfolio_stats(w: np.ndarray, bench: np.ndarray, cov: np.ndarray) -> dict:
    """Ex-ante risk numbers for a weight vector (cash is whatever is missing from 1)."""
    act = w - bench
    var_b = float(bench @ cov @ bench)
    return {
        "volatility": float(np.sqrt(w @ cov @ w)),
        "tracking_error": float(np.sqrt(max(act @ cov @ act, 0.0))),
        "beta": float(w @ cov @ bench / var_b),
        "cash": float(1 - w.sum()),
        "holdings": int((w > 1e-6).sum()),
        "top5_weight": float(np.sort(w)[-5:].sum()),
        "effective_names": float(1 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0,
        "active_share": float(0.5 * (np.abs(act).sum() + abs(1 - w.sum()))),
    }
