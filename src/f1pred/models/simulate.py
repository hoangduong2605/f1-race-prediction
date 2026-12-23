"""Monte Carlo race simulation: ranking scores -> finishing-position probabilities.

Each run (plan, "Mô phỏng Monte Carlo"):
    1. performance_i = score_i + sigma * noise_i   (score: ensemble, z within the event)
    2. a safety car happens with the global SC rate; then sigma *= (1 + sc_boost)
    3. driver i retires with P(DNF)_i and is sent behind all finishers
    4. order by performance -> finishing positions
After N runs: P(win), P(podium), P(top 10) and the full position distribution.
sigma and sc_boost are fitted on validation seasons (maximum likelihood of the real
results), then probabilities are calibrated with isotonic regression.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_SIMS = 10_000


def simulate(score: np.ndarray, p_dnf: np.ndarray, sc_rate: float, sigma: float, sc_boost: float,
             n: int = N_SIMS, seed: int = 0, gamma: float = 0.0) -> np.ndarray:
    """Return an (n_drivers, n_drivers) matrix: P[i, k] = P(driver i finishes k+1-th)."""
    return position_matrix(positions(score, p_dnf, sc_rate, sigma, sc_boost, n, seed, gamma))


def position_matrix(pos: np.ndarray) -> np.ndarray:
    d = pos.shape[1]
    P = np.zeros((d, d))
    for k in range(d):
        P[:, k] = (pos == k).mean(axis=0)
    return P


def positions(score: np.ndarray, p_dnf: np.ndarray, sc_rate: float, sigma: float, sc_boost: float,
              n: int = N_SIMS, seed: int = 0, gamma: float = 0.0) -> np.ndarray:
    """(n, n_drivers) simulated finishing positions, 0 = winner.

    gamma > 0: drivers rated higher get less noise, sigma_i = sigma * exp(-gamma * z_i)
    (z = score standardised within the race). gamma = 0 is one noise level for all."""
    rng = np.random.default_rng(seed)
    d = len(score)
    sc = rng.random(n) < sc_rate
    z = (score - score.mean()) / (score.std() or 1.0)
    s = np.where(sc, sigma * (1 + sc_boost), sigma)[:, None] * np.exp(-gamma * z)[None, :]
    perf = score[None, :] + s * rng.standard_normal((n, d))
    dnf = rng.random((n, d)) < p_dnf[None, :]
    perf = np.where(dnf, -1e6 + perf, perf)  # retired cars behind every finisher
    order = np.argsort(-perf, axis=1)
    pos = np.empty_like(order)
    np.put_along_axis(pos, order, np.arange(d)[None, :], axis=1)
    return pos


def summarize(P: np.ndarray) -> pd.DataFrame:
    d = P.shape[0]
    return pd.DataFrame({
        "p_win": P[:, 0], "p_podium": P[:, :3].sum(axis=1), "p_top10": P[:, :min(10, d)].sum(axis=1),
        "exp_position": (P * np.arange(1, d + 1)[None, :]).sum(axis=1)})


def log_likelihood(events: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]], sigma: float,
                   sc_boost: float, n: int = 2000, gamma: float = 0.0) -> float:
    """Mean log P(actual winner, podium and top-10 membership) over events."""
    ll = []
    for score, p_dnf, sc_rate, actual_pos in events:
        P = simulate(score, p_dnf, sc_rate, sigma, sc_boost, n=n, seed=1, gamma=gamma)
        S = summarize(P)
        eps = 1e-3
        for col, k in (("p_win", 1), ("p_podium", 3), ("p_top10", 10)):
            y = (actual_pos <= k).astype(float)
            p = np.clip(S[col].to_numpy(), eps, 1 - eps)
            ll.append(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return float(np.mean(ll))


def fit_noise(events, sigmas=(0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5), boosts=(0.0, 0.25, 0.5, 1.0),
              gammas=(0.0, 0.1, 0.2, 0.3, 0.45, 0.6)) -> tuple[float, float, float]:
    """sigma, sc_boost and gamma maximising the validation log-likelihood (ties: smallest gamma)."""
    best = max(((log_likelihood(events, s, b, gamma=g), -g, s, b) for s in sigmas for b in boosts for g in gammas))
    return best[2], best[3], -best[1]
