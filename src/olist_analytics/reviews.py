"""Root cause of one-star reviews.

Late is defined on calendar dates: delivered after the promised date. Olist's
promised dates carry no time of day, so comparing raw timestamps would wrongly
mark orders delivered on the promised day as late. Uses all orders, not only
the customer analysis window, because every review is informative here.
"""
import pandas as pd

from . import charts

OUTCOME_SQL = """
SELECT
    CASE WHEN order_status <> 'delivered' OR delivered_at IS NULL THEN 'Not delivered'
         WHEN is_late THEN 'Delivered late'
         ELSE 'Delivered on time' END                                AS outcome,
    count(*)                                                         AS orders,
    count(*) FILTER (WHERE review_score = 1)                         AS one_star,
    avg(review_score)                                                AS avg_score
FROM fct_orders WHERE review_score IS NOT NULL
GROUP BY 1
"""

DELAY_SQL = """
SELECT
    CASE WHEN delay_days <= -15 THEN '15+ days early'
         WHEN delay_days <= -8  THEN '8-14 days early'
         WHEN delay_days <= -1  THEN '1-7 days early'
         WHEN delay_days = 0    THEN 'On promised day'
         WHEN delay_days <= 3   THEN '1-3 days late'
         WHEN delay_days <= 7   THEN '4-7 days late'
         WHEN delay_days <= 14  THEN '8-14 days late'
         ELSE '15+ days late' END                                    AS delay_bucket,
    min(delay_days)                                                  AS sort_key,
    count(*)                                                         AS orders,
    avg(review_score)                                                AS avg_score,
    100.0 * avg((review_score = 1)::INT)                             AS one_star_pct
FROM fct_orders
WHERE order_status = 'delivered' AND delivered_at IS NOT NULL AND review_score IS NOT NULL
GROUP BY 1 ORDER BY sort_key
"""

ONTIME_DRIVERS_SQL = """
SELECT
    CASE WHEN n_sellers > 1 THEN 'Several sellers (split shipments)'
         WHEN n_items > 1   THEN 'One seller, several items'
         ELSE 'One seller, one item' END                             AS order_type,
    count(*)                                                         AS orders,
    count(*) FILTER (WHERE review_score = 1)                         AS one_star,
    100.0 * avg((review_score = 1)::INT)                             AS one_star_pct
FROM fct_orders
WHERE order_status = 'delivered' AND delivered_at IS NOT NULL AND NOT is_late AND review_score IS NOT NULL
GROUP BY 1 ORDER BY one_star_pct DESC
"""

CATEGORY_SQL = """
SELECT main_category AS category,
       count(*) AS orders,
       100.0 * avg((review_score = 1)::INT) AS one_star_pct_on_time
FROM fct_orders
WHERE order_status = 'delivered' AND delivered_at IS NOT NULL AND NOT is_late
  AND review_score IS NOT NULL AND n_items = 1
GROUP BY 1 HAVING count(*) >= 500 ORDER BY one_star_pct_on_time DESC
"""


def build(con) -> dict:
    out = {
        "by_outcome": con.execute(OUTCOME_SQL).df(),
        "by_delay": con.execute(DELAY_SQL).df().drop(columns="sort_key"),
        "on_time_drivers": con.execute(ONTIME_DRIVERS_SQL).df(),
        "on_time_categories": con.execute(CATEGORY_SQL).df(),
    }
    o = out["by_outcome"].set_index("outcome")
    total = o.one_star.sum()
    delivered = o.loc[["Delivered on time", "Delivered late"], "one_star"].sum()
    out["headline"] = {
        "one_star_reviews": int(total),
        "share_of_all_one_star_on_time_pct": float(o.loc["Delivered on time", "one_star"] / total * 100),
        "share_of_all_one_star_late_pct": float(o.loc["Delivered late", "one_star"] / total * 100),
        "share_of_all_one_star_not_delivered_pct": float(o.loc["Not delivered", "one_star"] / total * 100),
        "share_of_delivered_one_star_on_time_pct": float(o.loc["Delivered on time", "one_star"] / delivered * 100),
        "one_star_rate_on_time_pct": float(o.loc["Delivered on time", "one_star"] / o.loc["Delivered on time", "orders"] * 100),
        "one_star_rate_late_pct": float(o.loc["Delivered late", "one_star"] / o.loc["Delivered late", "orders"] * 100),
    }
    return out


def plot_delay(by_delay: pd.DataFrame):
    fig, ax = charts.plt.subplots(figsize=(7.5, 3.6))
    late = by_delay.delay_bucket.str.contains("late")
    colors = [charts.ORANGE if l else charts.BLUE for l in late]
    ax.bar(range(len(by_delay)), by_delay.one_star_pct, color=colors, width=0.65)
    for i, (v, n) in enumerate(zip(by_delay.one_star_pct, by_delay.orders)):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=charts.TEXT)
        ax.text(i, -6, f"n={n:,}", ha="center", fontsize=6.5, color=charts.MUTED)
    ax.set_xticks(range(len(by_delay)), by_delay.delay_bucket, rotation=25, ha="right")
    ax.set_ylim(-9, max(by_delay.one_star_pct) * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% of reviews that are one star")
    ax.set_title("One-star rate by delivery timing")
    charts.subtitle(ax, "Blue: on time or early. Orange: late. Delivered orders only")
    return charts.save(fig, "one_star_by_delay")


def plot_drivers(drivers: pd.DataFrame):
    fig, ax = charts.plt.subplots(figsize=(7.5, 2.6))
    d = drivers.iloc[::-1]
    ax.barh(range(len(d)), d.one_star_pct, color=charts.BLUE, height=0.55)
    for i, (v, n) in enumerate(zip(d.one_star_pct, d.orders)):
        ax.text(v + 0.5, i, f"{v:.1f}%  (n={n:,})", va="center", fontsize=8, color=charts.TEXT)
    ax.set_yticks(range(len(d)), d.order_type)
    ax.set_xlim(0, max(d.one_star_pct) * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% one-star, on-time deliveries only")
    ax.set_title("On-time orders: one-star rate by order type")
    charts.subtitle(ax, "Orders from several sellers ship separately and often arrive incomplete")
    return charts.save(fig, "one_star_on_time_drivers")
