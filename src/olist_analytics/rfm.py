"""RFM scoring and rule-based segments.

With 97% of customers buying once, frequency barely varies, so segments are
built from recency and spend first, and repeat buyers are separated out.
"""
import pandas as pd

from . import charts

SNAPSHOT = pd.Timestamp("2018-09-01")

RFM_SQL = """
SELECT
    customer_unique_id,
    max(purchased_at)                         AS last_at,
    count(DISTINCT CAST(purchased_at AS DATE)) AS frequency,
    sum(order_value)                          AS monetary,
    first(state ORDER BY purchased_at, order_id) AS state
FROM purchases GROUP BY 1
"""

ORDER = ["Repeat, recent", "Repeat, lapsing", "New, high value", "New, standard",
         "Lapsed, high value", "Lapsed, standard"]


def segment(row) -> str:
    recent = row.recency_days <= 180
    high = row.m_score >= 4
    if row.frequency > 1:
        return "Repeat, recent" if recent else "Repeat, lapsing"
    if recent:
        return "New, high value" if high else "New, standard"
    return "Lapsed, high value" if high else "Lapsed, standard"


def build(con) -> pd.DataFrame:
    df = con.execute(RFM_SQL).df().sort_values("customer_unique_id", ignore_index=True)
    df["recency_days"] = (SNAPSHOT - df.last_at).dt.days
    df["r_score"] = pd.qcut(df.recency_days, 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["m_score"] = pd.qcut(df.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["segment"] = df.apply(segment, axis=1)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    total_rev = df.monetary.sum()
    out = (df.groupby("segment")
             .agg(customers=("customer_unique_id", "count"),
                  avg_recency_days=("recency_days", "mean"),
                  avg_orders=("frequency", "mean"),
                  avg_spend_brl=("monetary", "mean"),
                  revenue_brl=("monetary", "sum"))
             .reindex(ORDER))
    out["share_customers_pct"] = out.customers / out.customers.sum() * 100
    out["share_revenue_pct"] = out.revenue_brl / total_rev * 100
    return out.round(2)


def plot(summ: pd.DataFrame):
    fig, ax = charts.plt.subplots(figsize=(7.5, 3.6))
    y = range(len(summ))[::-1]
    ax.barh(list(y), summ.share_customers_pct, height=0.38, color=charts.BLUE, label="Share of customers")
    ax.barh([v - 0.4 for v in y], summ.share_revenue_pct, height=0.38, color=charts.ORANGE, label="Share of revenue")
    for yi, c, r in zip(y, summ.share_customers_pct, summ.share_revenue_pct):
        ax.text(c + 0.5, yi, f"{c:.1f}%", va="center", fontsize=7.5, color=charts.TEXT)
        ax.text(r + 0.5, yi - 0.4, f"{r:.1f}%", va="center", fontsize=7.5, color=charts.TEXT)
    ax.set_yticks([v - 0.2 for v in y], summ.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("%")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Customer segments: share of customers vs share of revenue")
    charts.subtitle(ax, "Recent = bought in the last 180 days; high value = top two spend quintiles")
    return charts.save(fig, "rfm_segments")
