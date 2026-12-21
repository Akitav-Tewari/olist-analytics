"""Monthly acquisition cohorts and time to second purchase."""
import numpy as np
import pandas as pd

from . import charts

COHORT_SQL = """
WITH firsts AS (
    SELECT customer_unique_id, min(purchased_at) AS first_at
    FROM purchases GROUP BY 1
)
SELECT
    p.customer_unique_id,
    date_trunc('month', f.first_at)                                   AS cohort,
    date_diff('month', date_trunc('month', f.first_at),
                       date_trunc('month', p.purchased_at))           AS month_offset
FROM purchases p JOIN firsts f USING (customer_unique_id)
"""

# A second order placed on the same day as the first is almost always a split
# basket (807 of 867 same-day "repeats" come within an hour), so a repeat
# purchase here means a purchase on a later calendar day.
SECOND_SQL = """
WITH days AS (
    SELECT customer_unique_id, CAST(purchased_at AS DATE) AS d
    FROM purchases GROUP BY 1, 2
),
ranked AS (
    SELECT *, row_number() OVER (PARTITION BY customer_unique_id ORDER BY d) AS k FROM days
)
SELECT
    customer_unique_id,
    CAST(max(CASE WHEN k = 1 THEN d END) AS TIMESTAMP) AS first_at,
    CAST(max(CASE WHEN k = 2 THEN d END) AS TIMESTAMP) AS second_at
FROM ranked GROUP BY 1
"""

SPLIT_SQL = """
WITH s AS (
    SELECT customer_unique_id,
           max(CASE WHEN purchase_seq = 1 THEN purchased_at END) AS f,
           max(CASE WHEN purchase_seq = 2 THEN purchased_at END) AS s
    FROM purchases GROUP BY 1
)
SELECT
    count(*)                                                  AS customers,
    count(*) FILTER (WHERE s IS NOT NULL)                     AS with_second_order,
    count(*) FILTER (WHERE date_diff('day', f, s) = 0)        AS second_order_same_day,
    count(*) FILTER (WHERE date_diff('hour', f, s) < 1)       AS second_order_within_hour,
    count(*) FILTER (WHERE date_diff('day', f, s) >= 1)       AS true_repeat_customers
FROM s
"""


def basket_split_summary(con) -> dict:
    return con.execute(SPLIT_SQL).df().iloc[0].astype(int).to_dict()

END_OF_DATA = pd.Timestamp("2018-09-01")


def retention_matrix(con) -> pd.DataFrame:
    df = con.execute(COHORT_SQL).df()
    size = df[df.month_offset == 0].groupby("cohort").customer_unique_id.nunique()
    active = df[df.month_offset > 0].groupby(["cohort", "month_offset"]).customer_unique_id.nunique()
    mat = (active.unstack(fill_value=0).div(size, axis=0) * 100).reindex(columns=range(1, 13))
    # Blank out months that have not happened yet for a cohort.
    for cohort in mat.index:
        months_observed = (END_OF_DATA.year - cohort.year) * 12 + END_OF_DATA.month - cohort.month - 1
        mat.loc[cohort, mat.columns > months_observed] = np.nan
    mat.insert(0, "cohort_size", size)
    mat.index = mat.index.strftime("%Y-%m")
    return mat


def repeat_curve(con) -> pd.DataFrame:
    """Share of customers who made a second purchase within N days, using only
    customers observed for at least N days (so late cohorts do not drag it down)."""
    df = con.execute(SECOND_SQL).df()
    df["days_to_second"] = (df.second_at - df.first_at).dt.days
    df["observed_days"] = (END_OF_DATA - df.first_at).dt.days
    rows = []
    for n in [7, 30, 60, 90, 180, 270, 365]:
        eligible = df[df.observed_days >= n]
        rate = (eligible.days_to_second <= n).mean() * 100
        rows.append({"days": n, "repeat_rate_pct": rate, "customers_observed": len(eligible)})
    return pd.DataFrame(rows)


def plot_heatmap(mat: pd.DataFrame):
    data = mat.drop(columns="cohort_size")
    fig, ax = charts.plt.subplots(figsize=(8, 6))
    ax.grid(False)
    vmax = np.nanpercentile(data.values, 98)
    im = ax.imshow(data.values, cmap=charts.BLUES, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(data.shape[1]), [str(c) for c in data.columns])
    ax.set_yticks(range(data.shape[0]), [f"{i}  (n={int(n):,})" for i, n in zip(data.index, mat.cohort_size)])
    ax.set_xlabel("Months after first purchase")
    for (i, j), v in np.ndenumerate(data.values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > vmax * 0.6 else charts.TEXT)
    ax.set_title("Monthly cohort retention (% of cohort buying again)")
    charts.subtitle(ax, "Fewer than 1% of any cohort buys again in a given month")
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("% of cohort", color=charts.MUTED)
    cb.outline.set_visible(False)
    return charts.save(fig, "cohort_retention")


def plot_repeat_curve(curve: pd.DataFrame):
    fig, ax = charts.plt.subplots(figsize=(7, 3.6))
    ax.plot(curve.days, curve.repeat_rate_pct, color=charts.BLUE, lw=2, marker="o", ms=5)
    for _, r in curve.iterrows():
        ax.annotate(f"{r.repeat_rate_pct:.1f}%", (r.days, r.repeat_rate_pct), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color=charts.TEXT)
    ax.set_ylim(0, max(curve.repeat_rate_pct) * 1.3)
    ax.set_xlabel("Days since first purchase")
    ax.set_ylabel("% who bought a second time")
    ax.set_title("Cumulative repeat purchase rate")
    charts.subtitle(ax, "Each point uses only customers observed for at least that many days")
    return charts.save(fig, "repeat_curve")
