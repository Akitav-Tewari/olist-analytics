"""Predict whether a first-time customer buys again within 180 days.

Features describe only the first purchase day: what was bought, how it was paid,
how delivery went and the review left. Review and delivery features are known a
few weeks after the first order, so the model is meant to score customers once
the first order has been delivered and reviewed, which is when a retention offer
would be sent.

Split by time, not at random: train on first purchases Jan to Oct 2017, test on
Nov 2017 to Feb 2018. Every test customer has at least 180 days of follow-up.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import charts

FEATURES_SQL = """
WITH days AS (
    SELECT customer_unique_id, CAST(purchased_at AS DATE) AS d
    FROM purchases GROUP BY 1, 2
),
first_day AS (
    SELECT customer_unique_id, min(d) AS first_d FROM days GROUP BY 1
),
nxt AS (
    SELECT f.customer_unique_id, f.first_d, min(d.d) AS second_d
    FROM first_day f LEFT JOIN days d
      ON d.customer_unique_id = f.customer_unique_id AND d.d > f.first_d
    GROUP BY 1, 2
),
first_orders AS (
    SELECT p.* FROM purchases p JOIN first_day f
      ON p.customer_unique_id = f.customer_unique_id AND CAST(p.purchased_at AS DATE) = f.first_d
)
SELECT
    n.customer_unique_id,
    n.first_d,
    (n.second_d IS NOT NULL AND date_diff('day', n.first_d, n.second_d) <= 180)::INT AS repeat_180d,
    count(*)                                             AS orders_first_day,
    sum(o.order_value)                                   AS order_value,
    sum(o.freight_value) / nullif(sum(o.order_value), 0) AS freight_share,
    sum(o.n_items)                                       AS n_items,
    max(o.n_sellers)                                     AS n_sellers,
    first(o.main_category ORDER BY o.order_value DESC, o.order_id) AS category,
    first(o.payment_type ORDER BY o.order_value DESC, o.order_id) AS payment_type,
    max(o.installments)                                  AS installments,
    first(o.state ORDER BY o.order_value DESC, o.order_id) AS state,
    max(o.delivery_days)                                 AS delivery_days,
    max(o.delay_days)                                    AS delay_days,
    max(o.is_late::INT)                                  AS is_late,
    min((o.order_status = 'delivered')::INT)             AS fully_delivered,
    min(o.review_score)                                  AS review_score,
    max(o.has_comment::INT)                              AS left_comment,
    month(n.first_d)                                     AS purchase_month,
    dayofweek(n.first_d)                                 AS purchase_weekday
FROM nxt n JOIN first_orders o USING (customer_unique_id)
WHERE n.first_d BETWEEN DATE '2017-01-01' AND DATE '2018-02-28'
GROUP BY n.customer_unique_id, n.first_d, n.second_d
"""

NUM = ["orders_first_day", "order_value", "freight_share", "n_items", "n_sellers", "installments",
       "delivery_days", "delay_days", "is_late", "fully_delivered", "review_score", "left_comment",
       "purchase_month", "purchase_weekday"]
CAT = ["category", "payment_type", "state"]


def load(con) -> pd.DataFrame:
    # Sort so results do not depend on the row order DuckDB happens to return.
    df = con.execute(FEATURES_SQL).df().sort_values("customer_unique_id", ignore_index=True)
    df["first_d"] = pd.to_datetime(df.first_d)
    # Keep the 20 largest categories and 10 largest states; fold the rest into "other".
    for col, k in [("category", 20), ("state", 10)]:
        top = df[col].value_counts().index[:k]
        df[col] = df[col].where(df[col].isin(top), "other").fillna("other")
    df["payment_type"] = df.payment_type.fillna("unknown")
    df[NUM] = df[NUM].astype("float64")  # nullable Int64 -> float with NaN for scikit-learn
    return df


def split(df):
    train = df[df.first_d < "2017-11-01"]
    test = df[df.first_d >= "2017-11-01"]
    return train, test


def models():
    logit = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ]),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    gbm = make_pipeline(
        ColumnTransformer([
            ("num", "passthrough", NUM),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
        ]),
        HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=1.0, categorical_features=list(range(len(NUM), len(NUM) + len(CAT))),
            random_state=42),
    )
    return {"Logistic regression": logit, "Gradient boosting": gbm}


def deciles(y, p) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = np.arange(len(d)) * 10 // len(d) + 1
    out = d.groupby("decile").agg(customers=("y", "size"), repeaters=("y", "sum"), repeat_rate=("y", "mean"))
    out["lift"] = out.repeat_rate / d.y.mean()
    out["cum_capture_pct"] = out.repeaters.cumsum() / d.y.sum() * 100
    return out


def run(con) -> dict:
    df = load(con)
    train, test = split(df)
    X_tr, y_tr, X_te, y_te = train[NUM + CAT], train.repeat_180d, test[NUM + CAT], test.repeat_180d
    results, fitted = [], {}
    for name, m in models().items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        dec = deciles(y_te.values, p)
        results.append({"model": name, "roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
                        "top_decile_lift": dec.loc[1, "lift"], "top_decile_capture_pct": dec.loc[1, "cum_capture_pct"]})
        fitted[name] = (m, p, dec)
    res = pd.DataFrame(results)
    # Prefer the simpler, explainable model unless boosting is clearly better.
    gain = res.set_index("model").loc["Gradient boosting", "pr_auc"] - res.set_index("model").loc["Logistic regression", "pr_auc"]
    best = "Gradient boosting" if gain > 0.005 else "Logistic regression"
    m, p, dec = fitted[best]
    imp = permutation_importance(m, X_te, y_te, scoring="average_precision", n_repeats=5, random_state=42)
    importance = (pd.DataFrame({"feature": NUM + CAT, "importance": imp.importances_mean, "std": imp.importances_std})
                    .sort_values("importance", ascending=False))
    by_category = (df.groupby("category").repeat_180d.agg(customers="size", repeat_rate="mean")
                     .query("customers >= 500").sort_values("repeat_rate", ascending=False))
    by_category["repeat_rate_pct"] = by_category.pop("repeat_rate") * 100
    return {
        "metrics": res, "best_model": best, "by_category": by_category.reset_index(), "deciles": dec.reset_index(), "importance": importance,
        "summary": {"train_customers": int(len(train)), "test_customers": int(len(test)),
                    "train_repeat_rate_pct": float(y_tr.mean() * 100), "test_repeat_rate_pct": float(y_te.mean() * 100)},
    }


def plot_deciles(dec: pd.DataFrame, model_name: str, base_rate: float):
    fig, ax = charts.plt.subplots(figsize=(7, 3.4))
    ax.bar(dec.decile, dec.lift, color=charts.BLUE, width=0.65)
    ax.axhline(1, color=charts.MUTED, lw=1, ls="--")
    ax.text(10.4, 1.03, "average", fontsize=7.5, color=charts.MUTED, ha="right", va="bottom")
    for x, v in zip(dec.decile, dec.lift):
        ax.text(x, v + 0.04, f"{v:.1f}x", ha="center", fontsize=8, color=charts.TEXT)
    ax.set_xticks(dec.decile, [f"D{d}" for d in dec.decile])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Customers ranked by predicted repeat probability (D1 = highest)")
    ax.set_ylabel("Lift vs average")
    ax.set_title(f"Repeat purchase model ({model_name.lower()}): lift by decile")
    charts.subtitle(ax, f"Test set: first purchases Nov 2017 to Feb 2018; average 180-day repeat rate {base_rate:.1f}%")
    return charts.save(fig, "repeat_model_lift")
