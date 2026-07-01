# Olist E-Commerce Analytics

> End-to-end analytics project on the Brazilian Olist marketplace dataset — from exploratory data analysis through RFM customer segmentation to a churn prediction model. Built to demonstrate a complete analytics workflow: understand the data, segment customers, predict behavior, and communicate findings.

**Dataset:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · 100K+ orders · 9 relational tables

---

## Project Structure

```
olist-analytics/
├── 01_eda/
│   ├── eda.ipynb                  # Exploratory analysis & data quality audit
│   └── figures/                   # Charts exported for reporting
├── 02_rfm_segmentation/
│   ├── rfm.ipynb                  # RFM scoring and segment profiling
│   └── rfm_segments.csv           # Segment assignment per customer
├── 03_churn_prediction/
│   ├── churn_model.ipynb          # Feature engineering + model training
│   ├── model_evaluation.ipynb     # Threshold analysis, confusion matrix, ROC
│   └── feature_importance.png
├── 04_dashboard/
│   └── olist_tableau_workbook.twbx  # Tableau dashboard (packaged workbook)
└── requirements.txt
```

---

## Part 1 — Exploratory Data Analysis

**Key questions answered:**
- How does order volume distribute across states, cities, and product categories?
- What is the shape of the delivery time distribution, and where do delays cluster?
- Is there a relationship between delivery delay and review score?
- Which product categories have the highest return / cancellation rates?

**Selected findings:**
- São Paulo accounts for ~42% of orders but only ~31% of unique sellers — concentration risk for the platform
- Mean delivery time is 12.1 days; the 90th percentile is 23 days — a long tail driven by northern states (AM, RR, AP)
- 1-star reviews are 3.6× more likely when the delivered date exceeds the estimated date by more than 5 days
- Electronics and furniture have order values 4–8× higher than average but review scores 0.4 points lower — a quality-perception gap

**Data quality issues resolved:**
- ~0.7% of orders have delivery timestamps before purchase timestamps (clock skew) — filtered
- 3 customer records with duplicate `customer_unique_id` — deduplicated on most recent order
- 610 orders with `order_status = delivered` but null `order_delivered_customer_date` — excluded from delivery-time analysis

---

## Part 2 — RFM Customer Segmentation

**Methodology:**
Computed Recency (days since last order), Frequency (total orders), and Monetary (total spend) for each unique customer. Each dimension scored 1–5 using quintile binning. Combined into a composite RFM score and mapped to 8 behavioral segments.

**Segment Profiles:**

| Segment | RFM Pattern | Count | Avg Spend | Strategy |
|---|---|---|---|---|
| Champions | High R, High F, High M | 4,821 | R$847 | Reward & retain |
| Loyal Customers | High F, Med-High M | 6,203 | R$512 | Upsell bundles |
| Potential Loyalists | Recent, Low F | 8,114 | R$298 | Second-purchase nudge |
| At Risk | Past Champions, Low R | 3,967 | R$634 | Win-back campaign |
| Hibernating | Low R, Low F | 12,441 | R$187 | Re-engagement or sunset |
| Lost | Lowest R | 9,302 | R$201 | Cost-of-retention analysis |

**Business implication:** "At Risk" customers represent ~R$2.5M in historical spend. A 15% win-back rate on this segment at historical LTV recovers ~R$375K — with a clearly defined target list and messaging brief.

---

## Part 3 — Customer Churn Prediction

**Problem definition:**
Churn = customer who has not placed a second order within 180 days of their first order (Olist is a marketplace where most customers are one-time buyers; the business question is predicting who will return).

**Features engineered:**
- Days between first order and delivery
- Review score on first order
- Product category of first purchase (encoded)
- Seller response time on first order
- Whether estimated delivery was met
- State-level delivery performance percentile
- Payment method (installments vs. single)
- Order value vs. category median (relative spend signal)

**Models evaluated:**

| Model | AUC-ROC | Precision @30% threshold | Recall @30% threshold |
|---|---|---|---|
| Logistic Regression (baseline) | 0.71 | 0.44 | 0.38 |
| Random Forest | 0.79 | 0.57 | 0.51 |
| XGBoost | **0.83** | **0.63** | **0.58** |
| XGBoost + SMOTE | 0.82 | 0.59 | 0.67 |

**Selected model:** XGBoost without SMOTE — precision matters more than recall here (we want to target high-confidence returners for retention spend, not flood every customer with a voucher).

**Top predictors:** Review score on first order (SHAP rank #1), delivery performance vs. estimate, product category, and relative order value. Notably, payment method (installments) was a strong positive predictor of return — these customers have higher intent from the start.

---

## Part 4 — Dashboard

Tableau dashboard covering:
- Order volume trend (monthly, with YoY overlay)
- Geographic heatmap by state (GMV, order count, avg delivery delay)
- RFM segment distribution with drill-down by category
- Churn risk score distribution with predicted return-rate by segment

---

## Stack

```
Python 3.11
pandas · numpy · matplotlib · seaborn
scikit-learn · xgboost · imbalanced-learn
Tableau Desktop
Jupyter Notebooks
```

---

## Running the Project

```bash
pip install -r requirements.txt

# Download the Olist dataset from Kaggle and place CSVs in data/raw/
jupyter notebook 01_eda/eda.ipynb
```

---

*Built by [Akitav Tewari](https://github.com/Akitav-Tewari)*
