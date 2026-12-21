"""Olist customer analytics dashboard.

Reads only the aggregated files in outputs/ and the charts in reports/figures/,
so it runs without the raw data.  Run locally with:
    streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "reports" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"

st.set_page_config(page_title="Olist customer analytics", layout="wide")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


m = json.loads((OUT / "metrics.json").read_text())

st.title("Olist customer analytics")
st.caption("Brazilian e-commerce marketplace, Jan 2017 to Aug 2018. "
           "Data: Olist public dataset (CC BY-NC-SA 4.0). Analysis by Akitav Tewari, akitavtewari.com")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Orders", f"{m['orders_in_window']:,}")
c2.metric("Customers", f"{m['customers']:,}")
c3.metric("Revenue", f"BRL {m['revenue_brl'] / 1e6:.1f}M")
c4.metric("Repeat customers", f"{m['repeat_customers_pct']:.1f}%")
c5.metric("One-star reviews", f"{m['reviews']['one_star_reviews']:,}")

tabs = st.tabs(["Growth", "Retention", "Customer value", "Reviews", "Repeat model", "Data quality"])

with tabs[0]:
    monthly = load("monthly_kpis")
    st.subheader("Monthly orders and new customers")
    long = monthly.melt("month", ["orders", "new_customers"], var_name="measure", value_name="count")
    long["measure"] = long.measure.map({"orders": "Orders", "new_customers": "New customers"})
    st.altair_chart(
        alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("month:N", title=None), y=alt.Y("count:Q", title=None),
            color=alt.Color("measure:N", scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["month", "measure", alt.Tooltip("count:Q", format=",")]),
        width="stretch")
    st.markdown("New customers track orders almost one for one: growth came from acquisition, not from repeat buying.")
    st.dataframe(monthly.round(2), hide_index=True, width="stretch")

with tabs[1]:
    s = m["basket_split"]
    st.subheader("Hardly anyone comes back")
    st.markdown(
        f"Only **{m['repeat_customers_pct']:.1f}%** of customers bought on more than one day. "
        f"Of the {s['with_second_order']:,} customers with a second order, {s['second_order_same_day']:,} placed it the same day "
        f"({s['second_order_within_hour']:,} within an hour), which is a split basket rather than loyalty.")
    col_a, col_b = st.columns(2)
    col_a.image(str(FIG / "repeat_curve.png"), width="stretch")
    col_b.image(str(FIG / "cohort_retention.png"), width="stretch")
    st.dataframe(load("cohort_retention").round(2), hide_index=True, width="stretch")

with tabs[2]:
    st.subheader("Segments and 12-month customer value")
    seg = load("rfm_segments")
    clv_seg = load("clv_by_segment")
    st.image(str(FIG / "rfm_segments.png"), width="stretch")
    st.markdown(
        f"BG/NBD expects **{m['clv']['expected_repeat_purchases_12m']:,.0f}** repeat purchases in the next 12 months, worth "
        f"**BRL {m['clv']['expected_repeat_revenue_12m_brl'] / 1e3:,.0f}k**, about "
        f"**{m['clv']['repeat_revenue_as_pct_of_last_12m']:.1f}%** of the last 12 months' revenue.")
    st.dataframe(seg.merge(clv_seg, on=["segment", "customers"]).round(2), hide_index=True, width="stretch")
    v = m["clv_validation"]
    st.markdown(f"**Model check.** Trained to {v['calibration_end']}, BG/NBD predicted {v['predicted_total']:,.0f} purchases "
                f"in the next {v['holdout_weeks']:.0f} weeks against {v['actual_total']:,.0f} actual. The top 10% of customers "
                f"by prediction made {v['top10pct_share_of_actual'] * 100:.0f}% of the actual repeat purchases.")
    st.image(str(FIG / "clv_validation.png"), width="stretch")

with tabs[3]:
    r = m["reviews"]
    st.subheader("What drives one-star reviews")
    st.markdown(
        f"Late delivery is the clearest driver: **{r['one_star_rate_late_pct']:.0f}%** of late orders get one star against "
        f"**{r['one_star_rate_on_time_pct']:.1f}%** of on-time orders. But late orders are rare, so "
        f"**{r['share_of_delivered_one_star_on_time_pct']:.0f}%** of one-star reviews on delivered orders still come from "
        f"on-time deliveries. Most are single-item orders, pointing to product or seller quality, while orders with several "
        f"items are 10% of on-time orders but 29% of their one-star reviews.")
    col_a, col_b = st.columns(2)
    col_a.image(str(FIG / "one_star_by_delay.png"), width="stretch")
    col_b.image(str(FIG / "one_star_on_time_drivers.png"), width="stretch")
    st.dataframe(load("reviews_by_outcome").round(2), hide_index=True, width="stretch")
    st.markdown("**On-time, single-item orders: one-star rate by category** (categories with 500+ orders)")
    cat = load("reviews_on_time_categories")
    st.altair_chart(
        alt.Chart(cat).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
            x=alt.X("one_star_pct_on_time:Q", title="% one star"), y=alt.Y("category:N", sort="-x", title=None),
            tooltip=["category", alt.Tooltip("orders:Q", format=","), alt.Tooltip("one_star_pct_on_time:Q", format=".1f")]),
        width="stretch")

with tabs[4]:
    rm = m["repeat_model"]
    st.subheader("Can the first order predict a second?")
    st.markdown(
        f"Only weakly. The {rm['best_model'].lower()} reaches ROC AUC **{rm['roc_auc']:.2f}** on a later time period, and the "
        f"top 10% of scored customers repeat at **{rm['top_decile_lift']:.1f}x** the average rate. That is enough to target a "
        f"cheap email, not an expensive incentive. Product category carries most of the signal.")
    st.image(str(FIG / "repeat_model_lift.png"), width="stretch")
    col_a, col_b = st.columns(2)
    col_a.markdown("**Model comparison (test set)**")
    col_a.dataframe(load("repeat_model_metrics").round(3), hide_index=True, width="stretch")
    col_b.markdown("**180-day repeat rate by first-order category**")
    col_b.dataframe(load("repeat_by_category").round(2), hide_index=True, width="stretch")

with tabs[5]:
    st.subheader("Data quality checks")
    st.dataframe(load("data_quality"), hide_index=True, width="stretch")
