"""Customer lifetime value with BG/NBD (purchase count) and Gamma-Gamma (spend).

Both models are implemented directly from the papers with scipy, so every step
is visible and there is no fragile dependency:
  Fader, Hardie and Lee (2005), "Counting Your Customers the Easy Way"
  Fader and Hardie (2013), "The Gamma-Gamma Model of Monetary Value"

Time unit: weeks. A purchase means a customer-day, so split baskets placed on
the same day count once.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

from . import charts

DAYS_SQL = """
SELECT customer_unique_id,
       CAST(purchased_at AS DATE) AS d,
       sum(order_value)           AS value
FROM purchases GROUP BY 1, 2
"""


# ---------- data prep ----------
def summarise(days: pd.DataFrame, cal_end: str, obs_end: str | None = None) -> pd.DataFrame:
    """Recency-frequency-monetary summary in the BG/NBD convention."""
    cal_end, d = pd.Timestamp(cal_end), days.copy()
    d["d"] = pd.to_datetime(d["d"])
    cal = d[d.d <= cal_end]
    first = cal.groupby("customer_unique_id").d.min()
    last = cal.groupby("customer_unique_id").d.max()
    n = cal.groupby("customer_unique_id").d.nunique()
    out = pd.DataFrame({
        "frequency": n - 1,
        "recency": (last - first).dt.days / 7,
        "T": (cal_end - first).dt.days / 7,
    })
    first_map = cal.customer_unique_id.map(first)
    repeat = cal[cal.d > first_map]
    out["monetary"] = repeat.groupby("customer_unique_id").value.mean().reindex(out.index).fillna(0)
    out["first_value"] = cal[cal.d == first_map].groupby("customer_unique_id").value.sum()
    if obs_end is not None:
        hold = d[(d.d > cal_end) & (d.d <= pd.Timestamp(obs_end))]
        out["holdout_purchases"] = hold.groupby("customer_unique_id").d.nunique().reindex(out.index).fillna(0)
        out["holdout_value"] = hold.groupby("customer_unique_id").value.sum().reindex(out.index).fillna(0)
    return out


def _best_fit(nll, starts, bounds):
    """Fit on the log scale from several starts and keep the best finite result."""
    best = None
    for st in starts:
        res = minimize(nll, np.log(st), method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    return best


# ---------- BG/NBD ----------
def bgnbd_ll(params, x, tx, T):
    r, alpha, a, b = params
    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)
    with np.errstate(divide="ignore", invalid="ignore"):
        a4 = np.where(x > 0, np.log(a) - np.log(b + x - 1) - (r + x) * np.log(alpha + tx), -np.inf)
    return a1 + a2 + np.logaddexp(a3, a4)


def fit_bgnbd(s: pd.DataFrame) -> dict:
    x, tx, T = s.frequency.values, s.recency.values, s["T"].values
    nll = lambda lp: -bgnbd_ll(np.exp(lp), x, tx, T).sum()
    res = _best_fit(nll, [[0.1, 10.0, 1.0, 1.0], [0.5, 5.0, 0.5, 2.0], [0.02, 10.0, 2.0, 0.3]],
                    bounds=[(-10, 5), (-5, 8), (-8, 6), (-8, 6)])
    r, alpha, a, b = np.exp(res.x)
    return {"r": r, "alpha": alpha, "a": a, "b": b, "converged": bool(res.success), "neg_log_lik": res.fun}


def expected_purchases(p: dict, t, x, tx, T):
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    return num / (1 + (x > 0) * a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x))


def prob_alive(p: dict, x, tx, T):
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    return 1 / (1 + (x > 0) * a / (b + np.maximum(x, 1) - 1) * ((alpha + T) / (alpha + tx)) ** (r + x))


# ---------- Gamma-Gamma ----------
def fit_gamma_gamma(s: pd.DataFrame) -> dict:
    rep = s[s.frequency > 0]
    x, m = rep.frequency.values, rep.monetary.values

    def nll(lp):
        p, q, v = np.exp(lp)
        ll = (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
              + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))
        return -ll.sum()

    # q is bounded below 1e4: a huge q drives gammaln into precision loss and a
    # spurious "better" likelihood. Several starts guard against local optima.
    res = _best_fit(nll, [[5.0, 3.0, 50.0], [1.0, 2.0, 100.0], [2.0, 10.0, 1000.0]],
                    bounds=[(-5, 6), (np.log(1.01), np.log(1e4)), (-5, 12)])
    p, q, v = np.exp(res.x)
    return {"p": p, "q": q, "v": v, "converged": bool(res.success),
            "freq_spend_corr": float(np.corrcoef(x, m)[0, 1]), "n_repeat_customers": int(len(rep))}


def expected_spend(g: dict, x, m):
    p, q, v = g["p"], g["q"], g["v"]
    return np.where(x > 0, p * (v + x * m) / (p * x + q - 1), p * v / (q - 1))


# ---------- pipeline ----------
def validate(con, cal_end="2018-02-28", obs_end="2018-08-31") -> tuple[pd.DataFrame, dict]:
    days = con.execute(DAYS_SQL).df()
    s = summarise(days, cal_end, obs_end)
    p = fit_bgnbd(s)
    horizon = (pd.Timestamp(obs_end) - pd.Timestamp(cal_end)).days / 7
    s["predicted"] = expected_purchases(p, horizon, s.frequency.values, s.recency.values, s["T"].values)
    s["freq_group"] = s.frequency.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    by = (s.groupby("freq_group")
            .agg(customers=("predicted", "size"), predicted=("predicted", "mean"), actual=("holdout_purchases", "mean"))
            .reset_index())
    top = s.sort_values("predicted", ascending=False)
    k = int(len(top) * 0.10)
    stats = {
        "calibration_end": cal_end, "holdout_end": obs_end, "holdout_weeks": round(horizon, 1),
        "customers": int(len(s)),
        "predicted_total": float(s.predicted.sum()), "actual_total": float(s.holdout_purchases.sum()),
        "top10pct_share_of_actual": float(top.holdout_purchases.iloc[:k].sum() / s.holdout_purchases.sum()),
        "params": p,
    }
    return by, stats


def score(con, end="2018-08-31", horizon_weeks=52) -> tuple[pd.DataFrame, dict]:
    days = con.execute(DAYS_SQL).df()
    s = summarise(days, end)
    p = fit_bgnbd(s)
    g = fit_gamma_gamma(s)
    x, tx, T = s.frequency.values, s.recency.values, s["T"].values
    s["p_alive"] = prob_alive(p, x, tx, T)
    s["exp_purchases_12m"] = expected_purchases(p, horizon_weeks, x, tx, T)
    s["exp_spend_per_purchase"] = expected_spend(g, x, s.monetary.values)
    s["clv_12m_brl"] = s.exp_purchases_12m * s.exp_spend_per_purchase
    last12 = days[pd.to_datetime(days.d) > pd.Timestamp(end) - pd.Timedelta(days=365)].value.sum()
    stats = {
        "bgnbd": p, "gamma_gamma": g,
        "expected_repeat_purchases_12m": float(s.exp_purchases_12m.sum()),
        "expected_repeat_revenue_12m_brl": float(s.clv_12m_brl.sum()),
        "revenue_last_12m_brl": float(last12),
    }
    stats["repeat_revenue_as_pct_of_last_12m"] = stats["expected_repeat_revenue_12m_brl"] / last12 * 100
    return s, stats


def plot_validation(by: pd.DataFrame, stats: dict):
    fig, ax = charts.plt.subplots(figsize=(7, 3.6))
    xs = np.arange(len(by))
    ax.bar(xs - 0.2, by.actual, width=0.38, color=charts.BLUE, label="Actual (holdout)")
    ax.bar(xs + 0.2, by.predicted, width=0.38, color=charts.ORANGE, label="Predicted by BG/NBD")
    for i, (a, p) in enumerate(zip(by.actual, by.predicted)):
        ax.text(i - 0.2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=7.5, color=charts.TEXT)
        ax.text(i + 0.2, p, f"{p:.3f}", ha="center", va="bottom", fontsize=7.5, color=charts.TEXT)
    ax.set_xticks(xs, [f"{g} repeat days\n(n={n:,})" for g, n in zip(by.freq_group, by.customers)])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Purchases per customer in holdout")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("BG/NBD check: predicted vs actual purchases in a 26-week holdout")
    charts.subtitle(ax, f"Trained to {stats['calibration_end']}; total predicted {stats['predicted_total']:,.0f} vs actual {stats['actual_total']:,.0f}")
    return charts.save(fig, "clv_validation")


def to_json(obj) -> str:
    """JSON with floats rounded to 6 decimals, so reruns give identical files."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (bool, np.bool_)):
            return bool(o)
        if isinstance(o, (int, np.integer)):
            return int(o)
        if isinstance(o, (float, np.floating)):
            return round(float(o), 6)
        return o
    return json.dumps(clean(obj), indent=2, default=str)
