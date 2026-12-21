# Data

The analysis uses the Brazilian E-Commerce Public Dataset by Olist, published on Kaggle under CC BY-NC-SA 4.0. It is not committed to this repository.

## Option 1: Kaggle command line

```bash
pip install kaggle            # needs an API token in ~/.kaggle/kaggle.json
mkdir -p data/raw
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

## Option 2: manual download

Download the zip from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce, create a `data/raw/` folder and unzip the CSV files into it.

## Files used

| File | Rows |
|---|---|
| olist_orders_dataset.csv | 99,441 |
| olist_customers_dataset.csv | 99,441 |
| olist_order_items_dataset.csv | 112,650 |
| olist_order_payments_dataset.csv | 103,886 |
| olist_order_reviews_dataset.csv | 100,000 |
| olist_products_dataset.csv | 32,951 |
| product_category_name_translation.csv | 71 |

The sellers and geolocation files are not needed. `python run_pipeline.py` checks the files are present and tells you if any are missing.
