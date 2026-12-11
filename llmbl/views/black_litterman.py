"""Black-Litterman (Black & Litterman 1992; He & Litterman 1999).

Prior:      pi = delta * Sigma * w_benchmark      (returns that make the benchmark optimal)
Views:      P mu = Q + eps,  eps ~ N(0, Omega)
Posterior:  mu  = pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (Q - P pi)
            M   = tau Sigma - tau Sigma P' (P tau Sigma P' + Omega)^-1 P tau Sigma
            Sigma_post = Sigma + M                 (He-Litterman: adds estimation risk of the mean)

With no views the posterior mean equals the prior, so the optimiser is pulled
to the benchmark: every active position must be paid for by a view.
"""
from __future__ import annotations

import numpy as np


def implied_returns(delta: float, cov: np.ndarray, w_bench: np.ndarray) -> np.ndarray:
    return delta * cov @ w_bench


def omega_from_confidence(P: np.ndarray, cov: np.ndarray, tau: float, confidence: np.ndarray) -> np.ndarray:
    """View uncertainty from a confidence in (0, 1).

    Omega_k = tau * (p_k' Sigma p_k) * (1 - c_k) / c_k

    c = 0.5 reproduces He & Litterman's default (view as uncertain as the
    prior, so the posterior moves halfway); c -> 1 is certainty; c -> 0
    switches the view off. This keeps one interpretable dial per view.
    """
    c = np.clip(np.asarray(confidence, dtype=float), 1e-4, 1 - 1e-4)
    base = tau * np.einsum("ki,ij,kj->k", P, cov, P)
    return np.diag(base * (1 - c) / c)


def posterior(pi: np.ndarray, cov: np.ndarray, tau: float, P: np.ndarray | None = None,
              Q: np.ndarray | None = None, omega: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and the covariance to hand to the optimiser."""
    ts = tau * cov
    if P is None or len(P) == 0:
        return pi.copy(), cov + ts
    A = P @ ts @ P.T + omega
    K = ts @ P.T @ np.linalg.inv(A)
    mu = pi + K @ (Q - P @ pi)
    M = ts - K @ P @ ts
    M = (M + M.T) / 2
    return mu, cov + M
