# Olist customer analytics: retention, lifetime value and what drives one-star reviews

An end-to-end analysis of 97,905 orders from 94,703 customers on Olist, a Brazilian e-commerce marketplace, covering January 2017 to August 2018. It answers three business questions:

1. Do customers come back, and how much future revenue do existing customers represent?
2. What drives one-star reviews, and how much of the problem is late delivery?
3. Can the first order tell us who will buy again?

The work runs from raw CSV files to a SQL data model in DuckDB, cohort and RFM analysis, customer lifetime value models (BG/NBD and Gamma-Gamma, written from the original papers and tested on simulated data), a repeat purchase classifier and an interactive Streamlit dashboard.

**Live dashboard:** [akitav-olist-analytics.streamlit.app](https://akitav-olist-analytics.streamlit.app)

## Key findings

**1. Growth is bought, not kept.** Only 2.1% of customers bought on more than one day. Of the 2,874 customers who placed a second order, 867 placed it on the same day as the first (807 within an hour), which is a split basket rather than loyalty. Counting a repeat as a purchase on a later day, 2.0% of customers return within 180 days and 3.3% within a year. In every month, new customers account for 96 to 98% of orders.

**2. Existing customers are worth little in future revenue.** The BG/NBD model expects about 1,550 repeat purchases in the next 12 months, worth about BRL 237,000 or 2.0% of the last 12 months' revenue (BRL 12.1M). Before relying on it, the model was trained on data up to February 2018 and tested on the following 26 weeks: it predicted 751 repeat purchases against 716 actual (5% over), and the top 10% of customers it ranked highest made 21% of the actual repeat purchases.

**3. Late delivery triggers one-star reviews, but most one-star reviews follow on-time deliveries.** 54% of late orders receive one star, against 6.8% of on-time orders, and the rate jumps once an order is four or more days late. Because late orders are rare, 64% of one-star reviews on delivered orders still come from on-time deliveries. Most of those (71%) are simple single-item orders, which points to product or seller quality rather than logistics. Orders with several items punch above their weight: they are 10% of on-time orders but 29% of their one-star reviews, and orders from several sellers, which ship as separate parcels, get one star 35.7% of the time against 5.4% for a single item. A further 18% of all one-star reviews come from orders that were never delivered.

**4. The first order barely predicts a second.** A logistic regression trained on 2017 first orders and tested on later ones reaches ROC AUC 0.58; the top decile repeats at 1.5 times the average rate. Product category carries most of the signal: 3.1% of first-time fashion accessory buyers and 3.0% of pet shop buyers return within 180 days, against 1.0% for the "cool stuff" gift category. A bad first experience matters less than expected: 1.6% of customers whose first order arrived late came back, against 2.0% when it arrived on time, and 1.7% of one-star reviewers against 2.2% of five-star reviewers.

## What this means for the business

* **Look at product and seller quality before spending on loyalty.** Most one-star reviews on on-time orders are single-item orders, so the next step is to rank sellers and products by one-star rate and act on the worst.
* **Make multi-item orders less painful.** Tell customers when an order will arrive in several parcels, or consolidate shipments. These orders get one star three times as often as single items.
* **Treat late delivery as a service recovery moment.** Orders running four or more days late are where one-star rates pass 50%; a proactive message or voucher is cheaper than the review.
* **Keep retention spend small and targeted.** With 2% of customers returning, retention offers have little to work on. Low-cost nudges to first-time buyers in the categories that repeat most are the sensible test, measured with a holdout group.

## Charts

![Monthly cohort retention](reports/figures/cohort_retention.png)

![Cumulative repeat purchase rate](reports/figures/repeat_curve.png)

![Customer segments](reports/figures/rfm_segments.png)

![BG/NBD validation](reports/figures/clv_validation.png)

![One-star rate by delivery timing](reports/figures/one_star_by_delay.png)

![On-time one-star drivers](reports/figures/one_star_on_time_drivers.png)

![Repeat purchase model lift](reports/figures/repeat_model_lift.png)

## Method

**Data model.** `sql/01_staging.sql` loads the raw files with explicit types and keeps the latest review where an order has several. `sql/02_marts.sql` builds one row per order (`fct_orders`) with order value, freight share, delivery timing, payment and review, then a `purchases` table of realised orders inside the analysis window. Data quality checks are written to `outputs/data_quality.csv`.

**Definitions.**
* Customer: `customer_unique_id`. Olist issues a new `customer_id` for every order, so the unique ID is the only way to see repeat behaviour.
* Purchase: an order not cancelled or unavailable, placed between 1 January 2017 and 31 August 2018. The 349 orders outside that window are sparse months at either end.
* Repeat purchase: a purchase on a later calendar day than the first. Same-day second orders are split baskets.
* Late: delivered on a later date than promised. Olist's promised dates have no time of day, so comparing raw timestamps would wrongly mark orders delivered on the promised day as late.

**Lifetime value.** BG/NBD (Fader, Hardie and Lee, 2005) models how often a customer buys and when they stop; Gamma-Gamma (Fader and Hardie, 2013) models how much they spend per purchase. Both are implemented in `src/olist_analytics/clv.py` with SciPy, fitted by maximum likelihood from several starting points. `tests/test_models.py` simulates customers from known parameters and checks the fitting code recovers them. Value is revenue based because the dataset has no margins.

**Repeat model.** Features describe only the first purchase day: basket, payment, delivery and review. The split is by time (train January to October 2017, test November 2017 to February 2018), so the model is judged on customers it has never seen, as it would be in use. Logistic regression is compared with gradient boosting; the simpler model is kept because boosting did not do better.

## Limitations

* Revenue, not profit: no cost or margin data.
* Two years of history limits what can be said about long-run loyalty.
* BG/NBD treats customers with no repeat purchase as still active, so its "probability alive" is not useful for one-time buyers; it is not used here.
* Review and delivery features are only known after the first order arrives, so the repeat model scores customers then, not at checkout.

## Run it yourself

```bash
git clone https://github.com/Akitav-Tewari/olist-analytics.git
cd olist-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the data into data/raw (see data/README.md)
python run_pipeline.py                  # about a minute; writes outputs/ and reports/figures/
python -m pytest -q                     # model tests
streamlit run app/streamlit_app.py      # dashboard
```

The dashboard reads only the aggregated files in `outputs/`, so it also runs without the raw data.

## Project structure

```
sql/                      staging and mart SQL for DuckDB
src/olist_analytics/      cohorts, RFM, CLV models, review analysis, repeat model, chart style
run_pipeline.py           runs everything end to end
app/streamlit_app.py      dashboard
outputs/                  aggregated results (CSV and metrics.json)
reports/figures/          charts used here and in the dashboard
tests/                    checks for the CLV model code
data/                     raw data goes here (not committed)
```

## Data and licence

Data: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), released by Olist under CC BY-NC-SA 4.0. The raw data is not included in this repository. Code is released under the MIT licence.

Author: Akitav Tewari | [akitavtewari.com](https://akitavtewari.com) | [LinkedIn](https://www.linkedin.com/in/akitav-tewari)
