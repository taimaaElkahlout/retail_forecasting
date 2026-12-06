"""
Build the SQLite retail warehouse from the Kaggle CSV and the forecasting pipeline outputs.

Usage
  python src/warehouse.py --data data/retail_store_inventory.csv --db warehouse/retail.db --outputs outputs
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import retail_pipeline as rp

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "schema" / "schema.sql"


def connect(db_path: str | Path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def create_schema(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA.read_text())


def _mode(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else None


def build_dimensions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    dates = pd.DataFrame({"date": sorted(df["date"].unique())})
    dates["date"] = pd.to_datetime(dates["date"])
    dim_date = pd.DataFrame({
        "date_key": dates["date"].dt.strftime("%Y%m%d").astype(int),
        "date": dates["date"].dt.strftime("%Y-%m-%d"),
        "year": dates["date"].dt.year, "quarter": dates["date"].dt.quarter,
        "month": dates["date"].dt.month, "month_name": dates["date"].dt.strftime("%B"),
        "week_of_year": dates["date"].dt.isocalendar().week.astype(int).values,
        "day_of_month": dates["date"].dt.day, "day_of_week": dates["date"].dt.dayofweek,
        "day_name": dates["date"].dt.strftime("%A"),
        "is_weekend": (dates["date"].dt.dayofweek >= 5).astype(int),
    })
    st = df.groupby("store_id", observed=True).agg(primary_region=("region", _mode), opened=("date", "min")).reset_index()
    dim_store = pd.DataFrame({
        "store_id": st["store_id"].astype(str), "store_name": "Store " + st["store_id"].astype(str),
        "primary_region": st["primary_region"].astype(str), "opened_date": st["opened"].dt.strftime("%Y-%m-%d"),
        "is_active": 1})
    pr = df.groupby("product_id", observed=True).agg(primary_category=("category", _mode),
                                                     avg_list_price=("price", "mean")).reset_index()
    dim_product = pd.DataFrame({
        "product_id": pr["product_id"].astype(str), "product_name": "Product " + pr["product_id"].astype(str),
        "primary_category": pr["primary_category"].astype(str), "avg_list_price": pr["avg_list_price"].round(2),
        "is_active": 1})
    return {"dim_date": dim_date, "dim_store": dim_store, "dim_product": dim_product}


def build_fact(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({
        "date_key": df["date"].dt.strftime("%Y%m%d").astype(int),
        "store_id": df["store_id"].astype(str), "product_id": df["product_id"].astype(str),
        "category": df["category"].astype(str), "region": df["region"].astype(str),
        "weather": df["weather"].astype(str), "season": df["season"].astype(str),
        "holiday_promo": df["holiday_promo"].astype(int),
        "inventory_level": df["inventory_level"].astype(int), "units_sold": df["units_sold"].astype(int),
        "units_ordered": df["units_ordered"].astype(int),
        "vendor_demand_forecast": df["demand_forecast"].round(2),
        "price": df["price"].round(2), "discount_pct": df["discount"].astype(float),
        "competitor_price": df["competitor_price"].round(2),
        "effective_price": df["effective_price"].round(4), "revenue": df["revenue"].round(4),
        "price_gap_pct": df["price_gap_pct"].round(4), "stockout_flag": df["stockout"].astype(int),
    })
    return f


def load_demand_model(con: sqlite3.Connection, outputs: Path) -> int:
    """Register the LightGBM demand model and load its hold-out forecasts (if the pipeline has been run)."""
    summ_p, fc_p = outputs / "summary.json", outputs / "test_forecasts.csv"
    if not (summ_p.exists() and fc_p.exists()):
        return 0
    S = json.loads(summ_p.read_text())
    acc = pd.read_csv(outputs / "forecast_accuracy.csv", index_col=0).loc["LightGBM"].to_dict()
    p = S["periods"]
    con.execute("DELETE FROM ml_demand_forecasts WHERE model_id = 'demand_lgbm_v1'")
    con.execute("DELETE FROM ml_model_registry WHERE model_id = 'demand_lgbm_v1'")
    con.execute("""INSERT INTO ml_model_registry VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
        "demand_lgbm_v1", "LightGBM global demand model", "demand_forecast", "1.0",
        datetime.now(timezone.utc).isoformat(timespec="seconds"), S["data_quality"]["date_min"],
        str((pd.Timestamp(p["test_start"]) - pd.Timedelta(days=1)).date()),
        p["test_start"], p["end"], json.dumps({k: round(v, 4) for k, v in acc.items()}),
        json.dumps({"objective": "regression", "n_estimators": 600, "learning_rate": 0.03}),
        json.dumps(S["features"]), "outputs/", 1))
    fc = pd.read_csv(fc_p, parse_dates=["date"])
    rows = pd.DataFrame({
        "model_id": "demand_lgbm_v1", "date_key": fc["date"].dt.strftime("%Y%m%d").astype(int),
        "store_id": fc["store_id"], "product_id": fc["product_id"], "horizon_days": 1,
        "forecast_units": fc["forecast_lgbm"], "actual_units": fc["units_sold"]})
    rows.to_sql("ml_demand_forecasts", con, if_exists="append", index=False)
    return len(rows)


def build_warehouse(data_path: str, db_path: str, outputs: str = "outputs", rebuild: bool = True,
                    verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    if rebuild and Path(db_path).exists():
        Path(db_path).unlink()
    con = connect(db_path)
    create_schema(con)
    df, dq = rp.clean_data(rp.load_data(data_path))
    dims = build_dimensions(df)
    for name, t in dims.items():
        con.execute(f"DELETE FROM {name}")
        t.to_sql(name, con, if_exists="append", index=False)
    fact = build_fact(df)
    con.execute("DELETE FROM fact_daily_store_product")
    fact.to_sql("fact_daily_store_product", con, if_exists="append", index=False, chunksize=10_000)
    n_fc = load_demand_model(con, Path(outputs))
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ["dim_date", "dim_store", "dim_product", "fact_daily_store_product", "ml_demand_forecasts"]}
    con.close()
    log(f"Warehouse built at {db_path}: {counts}")
    return {"counts": counts, "data_quality": dq, "demand_forecasts_loaded": n_fc}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the SQLite retail warehouse")
    ap.add_argument("--data", default=str(ROOT / "data" / "retail_store_inventory.csv"))
    ap.add_argument("--db", default=str(ROOT / "warehouse" / "retail.db"))
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    build_warehouse(args.data, args.db, args.outputs)


if __name__ == "__main__":
    main()
