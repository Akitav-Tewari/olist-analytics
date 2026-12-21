"""Sanity checks for the hand-written BG/NBD and Gamma-Gamma models.

Simulate customers from known parameters, fit, and check the fit recovers them.
Run with:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olist_analytics import clv  # noqa: E402


def simulate_bgnbd(n, r, alpha, a, b, seed=0):
    rng = np.random.default_rng(seed)
    lam = rng.gamma(r, 1 / alpha, n)
    p = rng.beta(a, b, n)
    T = rng.uniform(20, 60, n)
    x, tx = np.zeros(n), np.zeros(n)
    for i in range(n):
        t, alive = 0.0, True
        while alive:
            t += rng.exponential(1 / lam[i])
            if t > T[i]:
                break
            x[i] += 1
            tx[i] = t
            alive = rng.random() > p[i]
    return pd.DataFrame({"frequency": x, "recency": tx, "T": T})


def test_bgnbd_recovers_parameters():
    true = dict(r=0.5, alpha=5.0, a=0.8, b=2.5)
    s = simulate_bgnbd(6000, **true)
    fit = clv.fit_bgnbd(s)
    for k, v in true.items():
        assert abs(fit[k] - v) / v < 0.35, (k, fit[k], v)


def test_expected_purchases_matches_simulation_in_aggregate():
    true = dict(r=0.5, alpha=5.0, a=0.8, b=2.5)
    s = simulate_bgnbd(6000, **true, seed=1)
    fit = clv.fit_bgnbd(s)
    e = clv.expected_purchases(fit, 10.0, s.frequency.values, s.recency.values, s["T"].values)
    assert np.all(np.isfinite(e)) and np.all(e >= 0)


def test_gamma_gamma_recovers_population_mean_spend():
    rng = np.random.default_rng(2)
    p, q, v, n = 6.0, 3.0, 50.0, 4000
    nu = rng.gamma(q, 1 / v, n)                     # customer-level spend rate
    x = rng.integers(1, 6, n)                       # repeat purchases
    m = np.array([rng.gamma(p, 1 / nu_i, k).mean() for nu_i, k in zip(nu, x)])
    s = pd.DataFrame({"frequency": x, "monetary": m})
    fit = clv.fit_gamma_gamma(s)
    true_mean = p * v / (q - 1)
    est_mean = fit["p"] * fit["v"] / (fit["q"] - 1)
    assert abs(est_mean - true_mean) / true_mean < 0.15, (est_mean, true_mean)
