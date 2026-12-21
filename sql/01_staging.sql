-- Staging layer: load the raw Olist CSVs with explicit, typed columns.
-- Run by src/olist_analytics/db.py, which sets the variable raw_dir.

CREATE OR REPLACE TABLE stg_orders AS
SELECT
    order_id,
    customer_id,
    order_status,
    CAST(order_purchase_timestamp AS TIMESTAMP)       AS purchased_at,
    CAST(order_approved_at AS TIMESTAMP)              AS approved_at,
    CAST(order_delivered_carrier_date AS TIMESTAMP)   AS handed_to_carrier_at,
    CAST(order_delivered_customer_date AS TIMESTAMP)  AS delivered_at,
    CAST(order_estimated_delivery_date AS TIMESTAMP)  AS estimated_delivery_at
FROM read_csv_auto(getvariable('raw_dir') || '/olist_orders_dataset.csv');

CREATE OR REPLACE TABLE stg_customers AS
SELECT
    customer_id,
    customer_unique_id,
    customer_city   AS city,
    customer_state  AS state
FROM read_csv_auto(getvariable('raw_dir') || '/olist_customers_dataset.csv');

CREATE OR REPLACE TABLE stg_order_items AS
SELECT
    order_id,
    order_item_id,
    product_id,
    seller_id,
    CAST(price AS DOUBLE)          AS price,
    CAST(freight_value AS DOUBLE)  AS freight
FROM read_csv_auto(getvariable('raw_dir') || '/olist_order_items_dataset.csv');

CREATE OR REPLACE TABLE stg_payments AS
SELECT
    order_id,
    payment_sequential,
    payment_type,
    payment_installments AS installments,
    CAST(payment_value AS DOUBLE) AS payment_value
FROM read_csv_auto(getvariable('raw_dir') || '/olist_order_payments_dataset.csv');

-- Some orders carry more than one review. Keep the most recent answer per order.
CREATE OR REPLACE TABLE stg_reviews AS
SELECT order_id, review_score, review_created_at, has_comment
FROM (
    SELECT
        order_id,
        review_score,
        CAST(review_creation_date AS TIMESTAMP) AS review_created_at,
        review_comment_message IS NOT NULL AND length(trim(review_comment_message)) > 0 AS has_comment,
        row_number() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp DESC, review_id) AS rn
    FROM read_csv_auto(getvariable('raw_dir') || '/olist_order_reviews_dataset.csv')
)
WHERE rn = 1;

CREATE OR REPLACE TABLE stg_products AS
SELECT
    p.product_id,
    coalesce(t.product_category_name_english, p.product_category_name, 'unknown') AS category
FROM read_csv_auto(getvariable('raw_dir') || '/olist_products_dataset.csv') p
LEFT JOIN read_csv_auto(getvariable('raw_dir') || '/product_category_name_translation.csv') t
    USING (product_category_name);
