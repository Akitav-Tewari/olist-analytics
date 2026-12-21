"""Run the whole analysis: build the database, run every analysis, write outputs and charts.

Usage:  python run_pipeline.py
Needs the raw CSVs in data/raw (see data/README.md). Takes about a minute.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from olist_analytics import clv, cohorts, repeat_model, reviews, rfm  # noqa: E402
from olist_analytics.db import build  # noqa: E402

OUT = ROOT / "outputs"
PROCESSED = ROOT / "data" / "processed"

MONTHLY_SQL = """
SELECT
    strftime(purchased_at, '%Y-%m')                     AS month,
    count(*)                                            AS orders,
    count(DISTINCT customer_unique_id) FILTER (WHERE purchase_seq = 1) AS new_customers,
    sum(order_value)                                    AS revenue_brl,
    avg(order_value)                                    AS avg_order_value_brl,
    100.0 * avg(is_late::INT) FILTER (WHERE delivered_at IS NOT NULL) AS late_pct,
    avg(review_score)                                   AS avg_review
FROM purchases GROUP BY 1 ORDER BY 1
"""


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    print("1/6 building DuckDB database from data/raw ...")
    con = build()
    save(con.execute("SELECT * FROM dq_checks").df(), "data_quality")
    monthly = con.execute(MONTHLY_SQL).df().round(4)
    save(monthly, "monthly_kpis")

    print("2/6 cohorts and repeat behaviour ...")
    mat = cohorts.retention_matrix(con)
    mat.reset_index(names="cohort").to_csv(OUT / "cohort_retention.csv", index=False)
    curve = cohorts.repeat_curve(con)
    save(curve, "repeat_curve")
    split = cohorts.basket_split_summary(con)
    cohorts.plot_heatmap(mat)
    cohorts.plot_repeat_curve(curve)

    print("3/6 RFM segments ...")
    r = rfm.build(con)
    seg = rfm.summary(r)
    seg.reset_index().to_csv(OUT / "rfm_segments.csv", index=False)
    rfm.plot(seg)

    print("4/6 CLV: BG/NBD and Gamma-Gamma ...")
    by, val = clv.validate(con)
    save(by, "clv_validation")
    clv.plot_validation(by, val)
    scores, clv_stats = clv.score(con)
    scores = scores.join(r.set_index("customer_unique_id")[["segment"]])
    scores.to_parquet(PROCESSED / "customer_scores.parquet")
    clv_by_seg = (scores.groupby("segment")
                  .agg(customers=("clv_12m_brl", "size"), exp_purchases_12m=("exp_purchases_12m", "sum"),
                       exp_repeat_revenue_12m_brl=("clv_12m_brl", "sum"), avg_clv_12m_brl=("clv_12m_brl", "mean"))
                  .reindex(rfm.ORDER).reset_index())
    save(clv_by_seg.round(2), "clv_by_segment")

    print("5/6 one-star review root cause ...")
    rv = reviews.build(con)
    for k in ["by_outcome", "by_delay", "on_time_drivers", "on_time_categories"]:
        save(rv[k].round(3), f"reviews_{k}")
    reviews.plot_delay(rv["by_delay"])
    reviews.plot_drivers(rv["on_time_drivers"])

    print("6/6 repeat purchase model ...")
    rm = repeat_model.run(con)
    save(rm["metrics"].round(4), "repeat_model_metrics")
    save(rm["deciles"].round(4), "repeat_model_deciles")
    save(rm["importance"].round(5), "repeat_model_importance")
    save(rm["by_category"].round(2), "repeat_by_category")
    repeat_model.plot_deciles(rm["deciles"], rm["best_model"], rm["summary"]["test_repeat_rate_pct"])

    customers = int(r.shape[0])
    metrics = {
        "orders_in_window": int(monthly.orders.sum()),
        "customers": customers,
        "revenue_brl": float(monthly.revenue_brl.sum()),
        "avg_order_value_brl": float(monthly.revenue_brl.sum() / monthly.orders.sum()),
        "basket_split": split,
        "repeat_customers_pct": split["true_repeat_customers"] / customers * 100,
        "repeat_within_180d_pct": float(curve.set_index("days").loc[180, "repeat_rate_pct"]),
        "repeat_within_365d_pct": float(curve.set_index("days").loc[365, "repeat_rate_pct"]),
        "clv_validation": val,
        "clv": clv_stats,
        "reviews": rv["headline"],
        "repeat_model": {**rm["summary"], "best_model": rm["best_model"],
                         **rm["metrics"].set_index("model").loc[rm["best_model"]].to_dict()},
    }
    (OUT / "metrics.json").write_text(clv.to_json(metrics))
    print("Done. Outputs in outputs/, charts in reports/figures/.")
    print(json.dumps({k: metrics[k] for k in ["orders_in_window", "customers", "repeat_customers_pct"]}, indent=2))


if __name__ == "__main__":
    main()
