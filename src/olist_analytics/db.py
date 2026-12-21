"""Build the DuckDB database from the raw Olist CSVs using the SQL files in sql/."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "olist.duckdb"
SQL_FILES = ["01_staging.sql", "02_marts.sql"]

REQUIRED = [
    "olist_orders_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
]


def build(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    missing = [f for f in REQUIRED if not (RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw files in data/raw: " + ", ".join(missing)
            + ". See data/README.md for how to download the dataset."
        )
    con = duckdb.connect(str(db_path))
    con.execute(f"SET VARIABLE raw_dir = '{RAW_DIR.as_posix()}'")
    for name in SQL_FILES:
        con.execute((ROOT / "sql" / name).read_text())
    return con


def connect(db_path: Path = DB_PATH) -> duckdb.DuckDBPyConnection:
    if not db_path.exists():
        return build(db_path)
    con = duckdb.connect(str(db_path))
    con.execute(f"SET VARIABLE raw_dir = '{RAW_DIR.as_posix()}'")
    return con
