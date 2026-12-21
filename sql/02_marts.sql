-- Mart layer: one row per order, plus the purchase history used by every analysis.

-- Item level, enriched with category.
CREATE OR REPLACE TABLE int_items AS
SELECT i.*, p.category
FROM stg_order_items i
LEFT JOIN stg_products p USING (product_id);

-- Order level facts.
CREATE OR REPLACE TABLE fct_orders AS
WITH items AS (
    SELECT
        order_id,
        sum(price)                 AS items_value,
        sum(freight)               AS freight_value,
        count(*)                   AS n_items,
        count(DISTINCT seller_id)  AS n_sellers,
        first(category ORDER BY price DESC, product_id) AS main_category
    FROM int_items
    GROUP BY order_id
),
pay AS (
    SELECT
        order_id,
        first(payment_type ORDER BY payment_value DESC, payment_sequential) AS payment_type,
        max(installments)                    AS installments,
        sum(payment_value)                   AS paid_value
    FROM stg_payments
    GROUP BY order_id
)
SELECT
    o.order_id,
    c.customer_unique_id,
    c.state,
    o.order_status,
    o.purchased_at,
    o.delivered_at,
    o.estimated_delivery_at,
    date_diff('day', o.purchased_at, o.delivered_at)                 AS delivery_days,
    date_diff('day', o.estimated_delivery_at, o.delivered_at)        AS delay_days,
    o.delivered_at > o.estimated_delivery_at + INTERVAL 1 DAY        AS is_late,
    i.items_value,
    i.freight_value,
    i.items_value + i.freight_value                                  AS order_value,
    i.freight_value / nullif(i.items_value + i.freight_value, 0)    AS freight_share,
    i.n_items,
    i.n_sellers,
    i.main_category,
    p.payment_type,
    p.installments,
    p.paid_value,
    r.review_score,
    r.review_created_at,
    r.has_comment,
    o.order_status NOT IN ('canceled', 'unavailable')                AS is_purchase,
    o.purchased_at >= DATE '2017-01-01'
        AND o.purchased_at < DATE '2018-09-01'                       AS in_window
FROM stg_orders o
JOIN stg_customers c USING (customer_id)
LEFT JOIN items i USING (order_id)
LEFT JOIN pay p USING (order_id)
LEFT JOIN stg_reviews r USING (order_id);

-- Realised purchases inside the analysis window (Jan 2017 to Aug 2018).
-- 2016 and Sep to Oct 2018 hold under 400 orders in total and are excluded.
CREATE OR REPLACE TABLE purchases AS
SELECT
    *,
    row_number() OVER (PARTITION BY customer_unique_id ORDER BY purchased_at, order_id) AS purchase_seq
FROM fct_orders
WHERE is_purchase AND in_window AND order_value IS NOT NULL;

-- Data quality checks, written to outputs/data_quality.csv.
CREATE OR REPLACE TABLE dq_checks AS
SELECT 'orders in raw file' AS check_name, count(*)::DOUBLE AS value FROM stg_orders
UNION ALL SELECT 'unique customers (customer_unique_id)', count(DISTINCT customer_unique_id) FROM stg_customers
UNION ALL SELECT 'orders without items', count(*) FROM fct_orders WHERE n_items IS NULL
UNION ALL SELECT 'orders without a review', count(*) FROM fct_orders WHERE review_score IS NULL
UNION ALL SELECT 'orders with more than one review (raw)', (SELECT count(*) FROM (SELECT order_id FROM read_csv_auto(getvariable('raw_dir') || '/olist_order_reviews_dataset.csv') GROUP BY order_id HAVING count(*) > 1))
UNION ALL SELECT 'delivered orders missing a delivery date', count(*) FROM fct_orders WHERE order_status = 'delivered' AND delivered_at IS NULL
UNION ALL SELECT 'payment total differs from items plus freight by more than 1 BRL', count(*) FROM fct_orders WHERE abs(paid_value - order_value) > 1
UNION ALL SELECT 'orders outside the analysis window', count(*) FROM fct_orders WHERE NOT in_window
UNION ALL SELECT 'purchases used in analysis', count(*) FROM purchases;
