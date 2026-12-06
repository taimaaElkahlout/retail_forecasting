"""
Retail Store Inventory & Demand Forecasting - end-to-end pipeline.

Dataset: Kaggle "Retail Store Inventory Forecasting Dataset"
         https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset
         File: retail_store_inventory.csv (73,100 rows, 5 stores x 20 products x 731 days)

Stages
  1. Data loading & cleaning
  2. Exploratory data analysis (matplotlib / seaborn figures)
  3. Feature engineering + time-series forecasting models
       - Naive (t-1), Seasonal naive (t-7), 28-day moving average
       - LightGBM global model with lag / rolling / exogenous features
       - Holt-Winters exponential smoothing on chain-level daily demand (90-day horizon)
  4. Forecast accuracy metrics (MAE, RMSE, WAPE, bias, sMAPE)
  5. Business evaluation: inventory simulation (fill rate, lost revenue,
     holding cost, inventory reduction) vs. the status-quo inventory in the data
  6. Data-driven recommendations, all artefacts saved to outputs/

Usage
  python src/retail_pipeline.py --data data/retail_store_inventory.csv --out outputs
  python src/retail_pipeline.py --data data/retail_store_inventory.csv --out outputs --pdf
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import seaborn as sns  # noqa: E402

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    data_path: str = "data/retail_store_inventory.csv"
    out_dir: str = "outputs"
    test_days: int = 90            # final hold-out window
    val_days: int = 60             # window used to estimate forecast-error spread (safety stock)
    service_z: float = 1.65        # ~95% cycle service level (used for the fixed-z simulation)
    target_fill_rate: float = 98.0 # fill-rate target used to compare policies on equal footing
    lead_time_days: int = 1        # order placed end of day t arrives start of day t+1
    holding_rate_annual: float = 0.25   # holding cost as % of unit price per year
    gross_margin: float = 0.30          # margin lost on each unit of unmet demand
    random_state: int = 42
    horizon_future_days: int = 30       # chain-level outlook beyond the last date

    @property
    def fig_dir(self) -> Path:
        return Path(self.out_dir) / "figures"


PALETTE = ["#1F4E79", "#2E86AB", "#F18F01", "#C73E1D", "#3B8B5A", "#6C757D", "#8E5572"]


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    })


def _save(fig, cfg: Config, name: str) -> str:
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.fig_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------------------
# 1. Loading & cleaning
# --------------------------------------------------------------------------------------
RENAME = {
    "Date": "date", "Store ID": "store_id", "Product ID": "product_id", "Category": "category",
    "Region": "region", "Inventory Level": "inventory_level", "Units Sold": "units_sold",
    "Units Ordered": "units_ordered", "Demand Forecast": "demand_forecast", "Price": "price",
    "Discount": "discount", "Weather Condition": "weather", "Holiday/Promotion": "holiday_promo",
    "Competitor Pricing": "competitor_price", "Seasonality": "season",
}
NUMERIC = ["inventory_level", "units_sold", "units_ordered", "demand_forecast", "price",
           "discount", "holiday_promo", "competitor_price"]
CATEGORICAL = ["store_id", "product_id", "category", "region", "weather", "season"]


def load_data(path: str) -> pd.DataFrame:
    """Read the raw Kaggle CSV and standardise column names."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = set(RENAME) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing)}")
    return df.rename(columns=RENAME)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Type casting, validation, de-duplication, imputation and derived fields.

    Returns the cleaned frame and a data-quality report (dict)."""
    report: dict = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    report["unparseable_dates"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    report["missing_values"] = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    key = ["date", "store_id", "product_id"]
    report["duplicate_keys"] = int(df.duplicated(key).sum())
    df = df.drop_duplicates(key, keep="last")

    # Impute any numeric gaps per series (forward fill, then series median)
    df = df.sort_values(key).reset_index(drop=True)
    for c in NUMERIC:
        if df[c].isna().any():
            g = df.groupby(["store_id", "product_id"])[c]
            df[c] = g.ffill().fillna(g.transform("median"))

    # Business-rule validation
    neg = {c: int((df[c] < 0).sum()) for c in ["inventory_level", "units_sold", "units_ordered", "price"]}
    report["negative_values"] = {k: v for k, v in neg.items() if v}
    for c in ["inventory_level", "units_sold", "units_ordered", "price"]:
        df[c] = df[c].clip(lower=0)
    df["discount"] = df["discount"].clip(0, 100)
    df["holiday_promo"] = (df["holiday_promo"] > 0).astype(int)
    report["sales_exceed_inventory"] = int((df["units_sold"] > df["inventory_level"]).sum())

    # Outliers flagged (not removed) with IQR rule per series
    q1 = df.groupby(["store_id", "product_id"])["units_sold"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby(["store_id", "product_id"])["units_sold"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    df["is_outlier"] = ((df["units_sold"] < q1 - 1.5 * iqr) | (df["units_sold"] > q3 + 1.5 * iqr)).astype(int)
    report["outliers_flagged"] = int(df["is_outlier"].sum())

    # Known dataset quirk: category/region are not stable for a given store-product
    cat_per_series = df.groupby(["store_id", "product_id"])["category"].nunique()
    report["series_with_multiple_categories"] = int((cat_per_series > 1).sum())

    # Completeness of the daily calendar
    n_days = df["date"].nunique()
    expected = n_days * df["store_id"].nunique() * df["product_id"].nunique()
    report["calendar_completeness"] = round(len(df) / expected, 4)

    # Derived business fields
    df["effective_price"] = df["price"] * (1 - df["discount"] / 100)
    df["revenue"] = df["units_sold"] * df["effective_price"]
    df["price_gap_pct"] = (df["price"] - df["competitor_price"]) / df["competitor_price"] * 100
    df["stockout"] = (df["units_sold"] >= df["inventory_level"]).astype(int)
    df["sell_through"] = np.where(df["inventory_level"] > 0, df["units_sold"] / df["inventory_level"], np.nan)
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["series_id"] = df["store_id"] + "_" + df["product_id"]
    for c in CATEGORICAL + ["series_id"]:
        df[c] = df[c].astype("category")

    report.update({
        "clean_rows": int(len(df)),
        "date_min": str(df["date"].min().date()), "date_max": str(df["date"].max().date()),
        "n_days": int(n_days), "n_stores": int(df["store_id"].nunique()),
        "n_products": int(df["product_id"].nunique()), "n_series": int(df["series_id"].nunique()),
    })
    return df, report


# --------------------------------------------------------------------------------------
# 2. Exploratory data analysis
# --------------------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> dict:
    daily = df.groupby("date")["units_sold"].sum()
    promo = df.groupby("holiday_promo")["units_sold"].mean()
    avg_inv = df["inventory_level"].mean()
    avg_sales = df["units_sold"].mean()
    days = df["date"].nunique()
    return {
        "total_units_sold": int(df["units_sold"].sum()),
        "total_revenue": float(df["revenue"].sum()),
        "avg_daily_units_chain": float(daily.mean()),
        "daily_units_cv": float(daily.std() / daily.mean()),
        "avg_inventory_per_series_day": float(avg_inv),
        "avg_units_sold_per_series_day": float(avg_sales),
        "days_of_supply": float(avg_inv / avg_sales),
        "inventory_turnover_annual": float(df["units_sold"].sum() / (days / 365) / (avg_inv * df["series_id"].nunique())),
        "stockout_rate": float(df["stockout"].mean()),
        "avg_sell_through": float(df["sell_through"].mean()),
        "promo_lift_pct": float((promo.get(1, np.nan) / promo.get(0, np.nan) - 1) * 100),
        "avg_discount_pct": float(df["discount"].mean()),
        "avg_price_gap_pct": float(df["price_gap_pct"].mean()),
        "inventory_sales_corr": float(df["inventory_level"].corr(df["units_sold"])),
        "provided_forecast_wape": float(np.abs(df["units_sold"] - df["demand_forecast"]).sum() / df["units_sold"].sum()),
    }


def run_eda(df: pd.DataFrame, cfg: Config) -> dict[str, str]:
    """Generate all EDA figures; returns {name: path}."""
    set_style()
    figs: dict[str, str] = {}

    # 1. Chain-level daily demand with rolling means
    daily = df.groupby("date")["units_sold"].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, color="#B8C4D0", lw=0.8, label="Daily units")
    ax.plot(daily.index, daily.rolling(7).mean(), color=PALETTE[1], lw=1.6, label="7-day mean")
    ax.plot(daily.index, daily.rolling(30).mean(), color=PALETTE[2], lw=2.2, label="30-day mean")
    ax.set_title("Chain-level daily units sold")
    ax.set_ylabel("Units"); ax.legend(loc="upper left", ncol=3, frameon=False)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    figs["eda_daily_demand"] = _save(fig, cfg, "eda_daily_demand")

    # 2. Monthly demand by category
    monthly = (df.groupby([pd.Grouper(key="date", freq="MS"), "category"], observed=True)["units_sold"]
                 .sum().unstack())
    days_in = df.groupby(pd.Grouper(key="date", freq="MS"))["date"].nunique()
    monthly = monthly[days_in.reindex(monthly.index).values >= 28]   # drop partial months
    fig, ax = plt.subplots(figsize=(11, 4))
    monthly.plot(ax=ax, lw=2, marker="o", ms=3)
    ax.set_title("Monthly units sold by category"); ax.set_xlabel(""); ax.set_ylabel("Units")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(title="", ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    figs["eda_monthly_category"] = _save(fig, cfg, "eda_monthly_category")

    # 3. Seasonality: day-of-week and month
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    dow = df.groupby("dow")["units_sold"].mean()
    axes[0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values, color=PALETTE[0])
    axes[0].set_ylim(dow.min() * 0.95, dow.max() * 1.03)
    axes[0].set_title("Avg units per series-day by weekday")
    mon = df.groupby("month")["units_sold"].mean()
    axes[1].bar([pd.Timestamp(2023, m, 1).strftime("%b") for m in mon.index], mon.values, color=PALETTE[1])
    axes[1].set_ylim(mon.min() * 0.95, mon.max() * 1.03)
    axes[1].set_title("Avg units per series-day by month"); axes[1].tick_params(axis="x", labelsize=8)
    figs["eda_seasonality"] = _save(fig, cfg, "eda_seasonality")

    # 4. Distribution of demand
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.histplot(df["units_sold"], bins=60, ax=axes[0], color=PALETTE[0])
    axes[0].set_title("Distribution of daily units sold (series level)"); axes[0].set_xlabel("Units sold")
    sns.boxplot(data=df, x="category", y="units_sold", ax=axes[1], palette=PALETTE[:5], showfliers=False)
    axes[1].set_title("Units sold by category"); axes[1].set_xlabel(""); axes[1].set_ylabel("Units sold")
    figs["eda_distribution"] = _save(fig, cfg, "eda_distribution")

    # 5. Revenue heatmap store x category
    pivot = df.pivot_table(index="store_id", columns="category", values="revenue", aggfunc="sum", observed=True) / 1e6
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", cbar_kws={"label": "Revenue ($M)"}, ax=ax)
    ax.set_title("Revenue by store and category ($M)"); ax.set_xlabel(""); ax.set_ylabel("")
    figs["eda_revenue_heatmap"] = _save(fig, cfg, "eda_revenue_heatmap")

    # 6. Drivers: promotion, weather, season, region
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, col, title in zip(axes, ["holiday_promo", "weather", "season", "region"],
                              ["Holiday / promotion", "Weather", "Season", "Region"]):
        m = df.groupby(col, observed=True)["units_sold"].mean().sort_values()
        labels = ["No", "Yes"] if col == "holiday_promo" else m.index.astype(str)
        ax.barh(labels, m.values, color=PALETTE[1])
        ax.set_title(title); ax.set_xlim(m.min() * 0.95, m.max() * 1.03)
        for i, v in enumerate(m.values):
            ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
    axes[0].set_ylabel("")
    fig.suptitle("Average units sold per series-day by driver", fontweight="bold", y=1.03)
    figs["eda_drivers"] = _save(fig, cfg, "eda_drivers")

    # 7. Price & discount effects
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    d = df.copy()
    d["gap_bin"] = pd.cut(d["price_gap_pct"], [-100, -10, -5, 0, 5, 10, 1000],
                          labels=["<-10%", "-10..-5%", "-5..0%", "0..5%", "5..10%", ">10%"])
    g = d.groupby("gap_bin", observed=True)["units_sold"].mean()
    axes[0].bar(g.index.astype(str), g.values, color=PALETTE[0])
    axes[0].set_ylim(g.min() * 0.95, g.max() * 1.03)
    axes[0].set_title("Units sold vs price gap to competitor"); axes[0].set_xlabel("Our price vs competitor")
    g = df.groupby("discount")["units_sold"].mean()
    axes[1].bar(g.index.astype(str) + "%", g.values, color=PALETTE[2])
    axes[1].set_ylim(g.min() * 0.95, g.max() * 1.03)
    axes[1].set_title("Units sold by discount level"); axes[1].set_xlabel("Discount")
    figs["eda_price_discount"] = _save(fig, cfg, "eda_price_discount")

    # 8. Correlation matrix
    cols = ["units_sold", "demand_forecast", "inventory_level", "units_ordered", "price",
            "discount", "holiday_promo", "competitor_price", "price_gap_pct"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
    ax.set_title("Correlation matrix (numeric fields)")
    figs["eda_correlation"] = _save(fig, cfg, "eda_correlation")

    # 9. Inventory health: inventory vs sales and stockout / overstock by store
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    inv = df.groupby("date")[["inventory_level", "units_sold"]].sum()
    axes[0].plot(inv.index, inv["inventory_level"].rolling(7).mean(), label="Inventory on hand (7d mean)", lw=1.8)
    axes[0].plot(inv.index, inv["units_sold"].rolling(7).mean(), label="Units sold (7d mean)", lw=1.8)
    axes[0].set_title("Inventory vs demand (chain)"); axes[0].legend(frameon=False, fontsize=8)
    axes[0].xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=4))
    axes[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    s = df.groupby("store_id", observed=True).agg(dos=("inventory_level", "sum"), sold=("units_sold", "sum"),
                                                  so=("stockout", "mean"))
    s["dos"] = s["dos"] / s["sold"]
    ax2 = axes[1]
    ax2.bar(s.index.astype(str), s["dos"], color=PALETTE[0], label="Days of supply")
    ax2.set_ylabel("Days of supply"); ax2.set_title("Days of supply & stockout rate by store")
    ax3 = ax2.twinx()
    ax3.plot(s.index.astype(str), s["so"] * 100, color=PALETTE[3], marker="o", lw=2, label="Stockout rate")
    ax3.set_ylabel("Stockout rate (%)"); ax3.grid(False); ax3.set_ylim(0, max(1, s["so"].max() * 150))
    figs["eda_inventory_health"] = _save(fig, cfg, "eda_inventory_health")

    # 10. STL decomposition of chain demand
    from statsmodels.tsa.seasonal import STL
    stl = STL(daily.asfreq("D").interpolate(), period=7, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True)
    for ax, comp, name in zip(axes, [stl.observed, stl.trend, stl.seasonal, stl.resid],
                              ["Observed", "Trend", "Weekly seasonal", "Residual"]):
        ax.plot(comp, lw=0.9, color=PALETTE[0]); ax.set_ylabel(name, fontsize=9)
    axes[0].set_title("STL decomposition of chain-level daily demand")
    figs["eda_stl"] = _save(fig, cfg, "eda_stl")
    return figs


def eda_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cat = df.groupby("category", observed=True).agg(
        units=("units_sold", "sum"), revenue=("revenue", "sum"), avg_price=("price", "mean"),
        avg_inventory=("inventory_level", "mean"), stockout_rate=("stockout", "mean")).sort_values("revenue", ascending=False)
    store = df.groupby("store_id", observed=True).agg(
        units=("units_sold", "sum"), revenue=("revenue", "sum"),
        avg_inventory=("inventory_level", "mean"), stockout_rate=("stockout", "mean")).sort_values("revenue", ascending=False)
    return {"category_summary": cat, "store_summary": store}


# --------------------------------------------------------------------------------------
# 3. Feature engineering & models
# --------------------------------------------------------------------------------------
LAGS = [1, 2, 3, 7, 14, 21, 28]
WINDOWS = [7, 14, 28]
# Features intentionally EXCLUDED (leakage / unavailable at forecast time):
#   demand_forecast (precomputed, corr ~0.997 with target), inventory_level, units_ordered, revenue, stockout
EXOG = ["price", "discount", "holiday_promo", "competitor_price", "price_gap_pct"]
CAT_FEATS = ["store_id", "product_id", "category", "region", "weather", "season"]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-day-ahead feature set: everything known at the end of day t-1 plus planned
    day-t price/promo/discount and the day-t weather forecast."""
    d = df.sort_values(["series_id", "date"]).copy()
    g = d.groupby("series_id", observed=True)["units_sold"]
    for L in LAGS:
        d[f"lag_{L}"] = g.shift(L)
    shifted = g.shift(1)
    sg = shifted.groupby(d["series_id"], observed=True)
    for w in WINDOWS:
        d[f"roll_mean_{w}"] = sg.transform(lambda s: s.rolling(w, min_periods=w).mean())
        d[f"roll_std_{w}"] = sg.transform(lambda s: s.rolling(w, min_periods=w).std())
    d["ewm_7"] = sg.transform(lambda s: s.ewm(span=7, adjust=False).mean())
    d["same_dow_mean_4w"] = (d["lag_7"] + d["lag_14"] + d["lag_21"] + d["lag_28"]) / 4
    d["dayofyear"] = d["date"].dt.dayofyear
    d["weekofyear"] = d["date"].dt.isocalendar().week.astype(int)
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["dom"] = d["date"].dt.day
    feats = ([f"lag_{L}" for L in LAGS] + [f"roll_mean_{w}" for w in WINDOWS] + [f"roll_std_{w}" for w in WINDOWS]
             + ["ewm_7", "same_dow_mean_4w", "dow", "month", "dom", "dayofyear", "weekofyear", "is_weekend"]
             + EXOG + CAT_FEATS)
    d = d.dropna(subset=[f"lag_{max(LAGS)}", f"roll_std_{max(WINDOWS)}"]).reset_index(drop=True)
    return d, feats


def split_periods(d: pd.DataFrame, cfg: Config) -> dict[str, pd.Timestamp]:
    end = d["date"].max()
    test_start = end - pd.Timedelta(days=cfg.test_days - 1)
    val_start = test_start - pd.Timedelta(days=cfg.val_days)
    return {"val_start": val_start, "test_start": test_start, "end": end}


def _lgbm():
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        objective="regression", random_state=42, verbose=-1)


def baseline_predictions(d: pd.DataFrame, train_units: pd.Series | None = None) -> pd.DataFrame:
    """Benchmarks every model must beat. `train_units` (units_sold of the fitting window) adds the
    constant forecasts: on noisy data a flat mean/median is the honest floor, not the naive t-1 forecast."""
    out = pd.DataFrame({
        "Naive (t-1)": d["lag_1"].values,
        "Seasonal naive (t-7)": d["lag_7"].values,
        "Moving avg (28d)": d["roll_mean_28"].values,
        "Same-weekday avg (4w)": d["same_dow_mean_4w"].values,
    }, index=d.index)
    if train_units is not None:
        out["Constant (train mean)"] = float(train_units.mean())
        out["Constant (train median)"] = float(train_units.median())
    return out


def train_models(d: pd.DataFrame, feats: list[str], cfg: Config) -> dict:
    """Fit on train -> predict validation (error spread); refit on train+val -> predict test."""
    p = split_periods(d, cfg)
    train = d[d["date"] < p["val_start"]]
    val = d[(d["date"] >= p["val_start"]) & (d["date"] < p["test_start"])]
    trval = d[d["date"] < p["test_start"]]
    test = d[d["date"] >= p["test_start"]]

    m_val = _lgbm().fit(train[feats], train["units_sold"])
    val_pred = baseline_predictions(val, train["units_sold"])
    val_pred["LightGBM"] = m_val.predict(val[feats])

    model = _lgbm().fit(trval[feats], trval["units_sold"])
    test_pred = baseline_predictions(test, trval["units_sold"])
    test_pred["LightGBM"] = model.predict(test[feats])
    test_pred["Kaggle 'Demand Forecast' (leaky ref.)"] = test["demand_forecast"].values

    imp = (pd.Series(model.booster_.feature_importance("gain"), index=feats)
             .sort_values(ascending=False))
    imp = imp / imp.sum()
    return {"periods": p, "train": train, "val": val, "test": test, "model": model,
            "val_pred": val_pred.clip(lower=0), "test_pred": test_pred.clip(lower=0),
            "importance": imp}


def chain_level_forecast(df: pd.DataFrame, cfg: Config) -> dict:
    """Holt-Winters (additive trend + weekly seasonality) on chain-level daily demand.
    Evaluated as a true multi-step 90-day forecast, then refit for a forward outlook."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = df.groupby("date")["units_sold"].sum().asfreq("D").interpolate()
    train, test = y.iloc[:-cfg.test_days], y.iloc[-cfg.test_days:]
    hw = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add",
                              seasonal_periods=7, initialization_method="estimated").fit()
    fc = pd.Series(hw.forecast(cfg.test_days).values, index=test.index)
    snaive = pd.Series(np.tile(train.iloc[-7:].values, int(np.ceil(cfg.test_days / 7)))[:cfg.test_days], index=test.index)
    mean28 = pd.Series(train.iloc[-28:].mean(), index=test.index)

    full = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                                initialization_method="estimated").fit()
    fut_idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=cfg.horizon_future_days, freq="D")
    fut = pd.Series(full.forecast(cfg.horizon_future_days).values, index=fut_idx)
    resid_sd = float(np.std(full.resid))
    return {"y": y, "test": test, "hw": fc, "snaive": snaive, "mean28": mean28,
            "future": fut, "future_lo": fut - 1.96 * resid_sd, "future_hi": fut + 1.96 * resid_sd}


# --------------------------------------------------------------------------------------
# 4. Accuracy metrics
# --------------------------------------------------------------------------------------
def accuracy(y: np.ndarray, yhat: np.ndarray) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    denom = np.abs(y) + np.abs(yhat)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE_%": float(np.abs(err).sum() / np.abs(y).sum() * 100),
        "Bias_%": float(err.sum() / y.sum() * 100),
        "sMAPE_%": float(np.mean(np.where(denom > 0, 2 * np.abs(err) / denom, 0)) * 100),
    }


def accuracy_table(y: pd.Series, preds: pd.DataFrame) -> pd.DataFrame:
    rows = {name: accuracy(y.values, preds[name].values) for name in preds.columns}
    t = pd.DataFrame(rows).T
    naive_mae = t.loc["Naive (t-1)", "MAE"]
    t["MAE_skill_vs_naive_%"] = (1 - t["MAE"] / naive_mae) * 100
    return t.sort_values("WAPE_%")


def segment_accuracy(test: pd.DataFrame, pred: np.ndarray, by: str) -> pd.DataFrame:
    t = test[[by, "units_sold"]].copy()
    t["pred"] = pred
    t["abs_err"] = (t["pred"] - t["units_sold"]).abs()
    g = t.groupby(by, observed=True).agg(units=("units_sold", "sum"), abs_err=("abs_err", "sum"),
                                         err=("pred", "sum"))
    g["WAPE_%"] = g["abs_err"] / g["units"] * 100
    g["Bias_%"] = (g["err"] - g["units"]) / g["units"] * 100
    return g[["units", "WAPE_%", "Bias_%"]].sort_values("WAPE_%")


# --------------------------------------------------------------------------------------
# 5. Business evaluation: inventory simulation
# --------------------------------------------------------------------------------------
def simulate_inventory(test: pd.DataFrame, forecast: np.ndarray, sigma: pd.Series, cfg: Config,
                       z: float | None = None) -> dict:
    """Daily periodic-review order-up-to policy per series over the test window.

    Start of day t: on-hand = carry-over + order placed at end of t-1.
    Order at end of t-1 brings stock up to  forecast_t + z * sigma_series * sqrt(L).
    Sales = min(demand, on-hand). Unmet demand is lost. Leftovers carry over and incur holding cost.
    """
    z = cfg.service_z if z is None else z
    t = test[["series_id", "date", "units_sold", "effective_price", "price"]].copy()
    t["fc"] = forecast
    t = t.sort_values(["series_id", "date"])
    t["ss"] = z * t["series_id"].astype(str).map(sigma).astype(float).fillna(sigma.median()) * np.sqrt(cfg.lead_time_days)
    target = (t["fc"] + t["ss"]).clip(lower=0).values
    demand = t["units_sold"].values
    sid = t["series_id"].cat.codes.values if hasattr(t["series_id"], "cat") else pd.factorize(t["series_id"])[0]

    on_hand_start = np.empty(len(t)); sold = np.empty(len(t)); lost = np.empty(len(t)); left = np.empty(len(t))
    carry, prev = 0.0, None
    for i in range(len(t)):
        if sid[i] != prev:          # new series -> initialise at its first target level
            carry, prev = 0.0, sid[i]
        order = max(target[i] - carry, 0.0)
        oh = carry + order
        s = min(demand[i], oh)
        on_hand_start[i], sold[i], lost[i] = oh, s, demand[i] - s
        carry = oh - s
        left[i] = carry
    t["on_hand"], t["sold"], t["lost"], t["left"] = on_hand_start, sold, lost, left
    holding_per_unit_day = t["price"] * cfg.holding_rate_annual / 365
    return {
        "fill_rate_%": float(t["sold"].sum() / t["units_sold"].sum() * 100),
        "stockout_days_%": float((t["lost"] > 0).mean() * 100),
        "lost_units": float(t["lost"].sum()),
        "lost_revenue": float((t["lost"] * t["effective_price"]).sum()),
        "lost_margin": float((t["lost"] * t["effective_price"]).sum() * cfg.gross_margin),
        "avg_on_hand_units": float(t["on_hand"].mean()),
        "avg_leftover_units": float(t["left"].mean()),
        "holding_cost": float((t["left"] * holding_per_unit_day).sum()),
        "total_cost": float((t["left"] * holding_per_unit_day).sum() + (t["lost"] * t["effective_price"]).sum() * cfg.gross_margin),
        "inventory_value_avg": float((t["on_hand"] * t["price"]).groupby(t["date"]).sum().mean()),
    }


def status_quo_inventory(test: pd.DataFrame, cfg: Config) -> dict:
    """The inventory actually recorded in the dataset over the same window."""
    left = (test["inventory_level"] - test["units_sold"]).clip(lower=0)
    lost_proxy = test["stockout"]  # sold == inventory -> demand may have been censored
    hold = (left * test["price"] * cfg.holding_rate_annual / 365).sum()
    return {
        "fill_rate_%": float("nan"),  # true demand is censored in the recorded data -> not observable
        "stockout_days_%": float(lost_proxy.mean() * 100),
        "lost_units": float("nan"), "lost_revenue": float("nan"), "lost_margin": float("nan"),
        "avg_on_hand_units": float(test["inventory_level"].mean()),
        "avg_leftover_units": float(left.mean()),
        "holding_cost": float(hold),
        "total_cost": float(hold),
        "inventory_value_avg": float((test["inventory_level"] * test["price"]).groupby(test["date"]).sum().mean()),
    }


def _sigma_for(val: pd.DataFrame, pred: np.ndarray) -> pd.Series:
    resid = val["units_sold"].values - pred
    return pd.Series(resid, index=val["series_id"].astype(str).values).groupby(level=0).std()


def z_for_fill_rate(test, forecast, sigma, cfg: Config, target: float, lo=-1.0, hi=6.0, iters=18) -> float:
    """Bisection on the safety factor z to reach a target fill rate (fill rate is monotone in z)."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        if simulate_inventory(test, forecast, sigma, cfg, z=mid)["fill_rate_%"] >= target:
            hi = mid
        else:
            lo = mid
    return hi


def business_evaluation(res: dict, cfg: Config) -> dict:
    """Two views:
      fixed_z   - every method uses the same safety factor z (cfg.service_z)
      matched   - z is tuned per method so each reaches cfg.target_fill_rate; the policy that
                  needs the least inventory for the same service is the most valuable forecast.

    CAVEAT: the matched z is found by bisection on the *test* window itself (an oracle). The result is a
    like-for-like comparison between forecasts, but it is an optimistic bound on what a planner could achieve
    with a z chosen in advance. Gains between forecasts of near-equal accuracy are therefore small by design.
    """
    test, val = res["test"], res["val"]
    methods = ["LightGBM", "Moving avg (28d)", "Same-weekday avg (4w)", "Seasonal naive (t-7)", "Naive (t-1)"]
    sq = status_quo_inventory(test, cfg)
    fixed, matched, sigmas = {"Status quo (recorded inventory)": sq}, {"Status quo (recorded inventory)": {**sq, "z": np.nan}}, {}
    for m in methods:
        sig = _sigma_for(val, res["val_pred"][m].values)
        sigmas[m] = sig
        fc = res["test_pred"][m].values
        fixed[m] = simulate_inventory(test, fc, sig, cfg)
        z = z_for_fill_rate(test, fc, sig, cfg, cfg.target_fill_rate)
        matched[m] = {**simulate_inventory(test, fc, sig, cfg, z=z), "z": z}
    fixed, matched = pd.DataFrame(fixed).T, pd.DataFrame(matched).T

    zs = np.round(np.arange(0.0, 3.01, 0.25), 2)
    curve = []
    for m in ["LightGBM", "Moving avg (28d)", "Naive (t-1)"]:
        for z in zs:
            curve.append({"method": m, "z": z, **simulate_inventory(test, res["test_pred"][m].values, sigmas[m], cfg, z=z)})
    curve = pd.DataFrame(curve)

    sqr, best, nv = matched.loc["Status quo (recorded inventory)"], matched.loc["LightGBM"], matched.loc["Naive (t-1)"]
    summary = {
        "target_fill_rate_%": cfg.target_fill_rate,
        "lgbm_z_at_target": float(best["z"]),
        "lgbm_avg_on_hand_at_target": float(best["avg_on_hand_units"]),
        "status_quo_avg_on_hand": float(sqr["avg_on_hand_units"]),
        "naive_avg_on_hand_at_target": float(nv["avg_on_hand_units"]),
        "inventory_reduction_vs_status_quo_%": float((1 - best["avg_on_hand_units"] / sqr["avg_on_hand_units"]) * 100),
        "inventory_reduction_vs_naive_%": float((1 - best["avg_on_hand_units"] / nv["avg_on_hand_units"]) * 100),
        "inventory_value_release_vs_status_quo": float(sqr["inventory_value_avg"] - best["inventory_value_avg"]),
        "inventory_value_release_vs_naive": float(nv["inventory_value_avg"] - best["inventory_value_avg"]),
        "holding_cost_saving_vs_naive_test_window": float(nv["holding_cost"] - best["holding_cost"]),
        "total_cost_saving_vs_naive_%": float((1 - best["total_cost"] / nv["total_cost"]) * 100),
        "lgbm_lost_revenue_at_target": float(best["lost_revenue"]),
        "test_window_days": cfg.test_days,
    }
    return {"table": matched, "fixed_z_table": fixed, "curve": curve, "summary": summary, "sigmas": sigmas}


# --------------------------------------------------------------------------------------
# Model / business figures
# --------------------------------------------------------------------------------------
def model_figures(res: dict, acc: pd.DataFrame, chain: dict, biz: dict, cfg: Config) -> dict[str, str]:
    set_style()
    figs: dict[str, str] = {}
    test, preds = res["test"], res["test_pred"]

    # Model comparison
    a = acc.drop(index=[i for i in acc.index if "leaky" in i]).sort_values("WAPE_%", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [PALETTE[2] if i == "LightGBM" else PALETTE[0] for i in a.index]
    ax.barh(a.index, a["WAPE_%"], color=colors)
    for i, v in enumerate(a["WAPE_%"]):
        ax.text(v, i, f" {v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("WAPE (%) - lower is better"); ax.set_title(f"Forecast accuracy on {cfg.test_days}-day hold-out (series level)")
    ax.set_xlim(0, a["WAPE_%"].max() * 1.15)
    figs["model_comparison"] = _save(fig, cfg, "model_comparison")

    # Actual vs forecast (chain aggregate of one-step forecasts)
    agg = test[["date", "units_sold"]].copy()
    for m in ["LightGBM", "Naive (t-1)"]:
        agg[m] = preds[m].values
    agg = agg.groupby("date").sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(agg.index, agg["units_sold"], color="black", lw=1.6, label="Actual")
    ax.plot(agg.index, agg["LightGBM"], color=PALETTE[2], lw=1.8, label="LightGBM")
    ax.plot(agg.index, agg["Naive (t-1)"], color=PALETTE[5], lw=1, ls="--", label="Naive (t-1)")
    ax.set_title("Hold-out period: actual vs one-day-ahead forecast (summed over 100 series)")
    ax.legend(frameon=False, ncol=3); ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    figs["model_actual_vs_forecast"] = _save(fig, cfg, "model_actual_vs_forecast")

    # Example series
    sids = test.groupby("series_id", observed=True)["units_sold"].sum().sort_values().index[[0, -1]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, s in zip(axes, sids):
        msk = (test["series_id"] == s).values
        ax.plot(test.loc[msk, "date"], test.loc[msk, "units_sold"], color="black", lw=1.2, label="Actual")
        ax.plot(test.loc[msk, "date"], preds.loc[msk, "LightGBM"], color=PALETTE[2], lw=1.6, label="LightGBM")
        ax.set_title(f"Series {s}"); ax.tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    figs["model_example_series"] = _save(fig, cfg, "model_example_series")

    # Feature importance
    imp = res["importance"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(imp.index, imp.values * 100, color=PALETTE[1])
    ax.set_xlabel("Share of total gain (%)"); ax.set_title("LightGBM feature importance (top 15)")
    figs["model_feature_importance"] = _save(fig, cfg, "model_feature_importance")

    # Residuals
    r = test["units_sold"].values - preds["LightGBM"].values
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    sns.histplot(r, bins=60, ax=axes[0], color=PALETTE[0], kde=True)
    axes[0].axvline(0, color="black", lw=1); axes[0].set_title("LightGBM residuals (actual - forecast)")
    axes[1].scatter(preds["LightGBM"], test["units_sold"], s=3, alpha=0.25, color=PALETTE[1])
    lim = [0, max(test["units_sold"].max(), preds["LightGBM"].max())]
    axes[1].plot(lim, lim, color=PALETTE[3], lw=1.2)
    axes[1].set_xlabel("Forecast"); axes[1].set_ylabel("Actual"); axes[1].set_title("Forecast vs actual")
    figs["model_residuals"] = _save(fig, cfg, "model_residuals")

    # Chain-level Holt-Winters
    y = chain["y"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y.index[-200:], y.iloc[-200:], color="#9AA9B8", lw=1, label="Actual")
    ax.plot(chain["hw"].index, chain["hw"], color=PALETTE[2], lw=2, label="Holt-Winters (90-day multi-step)")
    ax.plot(chain["future"].index, chain["future"], color=PALETTE[4], lw=2, label=f"Outlook next {cfg.horizon_future_days} days")
    ax.fill_between(chain["future"].index, chain["future_lo"], chain["future_hi"], color=PALETTE[4], alpha=0.15,
                    label="95% interval")
    ax.axvline(chain["test"].index[0], color="black", ls=":", lw=1)
    ax.set_title("Chain-level demand: Holt-Winters forecast and forward outlook")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    figs["model_chain_holtwinters"] = _save(fig, cfg, "model_chain_holtwinters")

    # Business: policy comparison at equal fill rate
    t = biz["table"]
    order = list(t.index)
    cols = [PALETTE[3] if "Status" in i else (PALETTE[2] if i == "LightGBM" else PALETTE[0]) for i in order]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    axes[0].barh(order, t["avg_on_hand_units"], color=cols)
    axes[0].invert_yaxis(); axes[0].set_title("Avg units on hand per series-day")
    for i, v in enumerate(t["avg_on_hand_units"]):
        axes[0].text(v, i, f" {v:.0f}", va="center", fontsize=8)
    axes[0].set_xlim(0, t["avg_on_hand_units"].max() * 1.18)
    axes[1].barh(order, t["inventory_value_avg"] / 1e6, color=cols)
    axes[1].invert_yaxis(); axes[1].set_yticklabels([]); axes[1].set_title("Avg inventory value on hand ($M)")
    for i, v in enumerate(t["inventory_value_avg"] / 1e6):
        axes[1].text(v, i, f" ${v:.2f}M", va="center", fontsize=8)
    axes[1].set_xlim(0, t["inventory_value_avg"].max() / 1e6 * 1.22)
    fig.suptitle(f"Inventory required to reach a {cfg.target_fill_rate:.0f}% fill rate ({cfg.test_days}-day hold-out simulation)",
                 fontweight="bold", y=1.02)
    figs["biz_policy_comparison"] = _save(fig, cfg, "biz_policy_comparison")

    # Business: service-level trade-off
    c = biz["curve"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m, col in [("LightGBM", PALETTE[2]), ("Moving avg (28d)", PALETTE[1]), ("Naive (t-1)", PALETTE[0])]:
        s_ = c[c["method"] == m]
        ax.plot(s_["avg_on_hand_units"], s_["fill_rate_%"], marker="o", ms=4, color=col, lw=2, label=m)
    sq = biz["table"].loc["Status quo (recorded inventory)", "avg_on_hand_units"]
    ax.axvline(sq, color=PALETTE[3], ls="--", lw=1.2, label="Status-quo inventory")
    ax.axhline(cfg.target_fill_rate, color="grey", ls=":", lw=1, label=f"{cfg.target_fill_rate:.0f}% target")
    ax.set_xlabel("Average units on hand per series-day"); ax.set_ylabel("Fill rate (%)")
    ax.set_title("Service level vs inventory investment (safety factor z = 0 ... 3)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    figs["biz_tradeoff"] = _save(fig, cfg, "biz_tradeoff")
    return figs


# --------------------------------------------------------------------------------------
# 6. Recommendations
# --------------------------------------------------------------------------------------
def build_recommendations(kpis: dict, acc: pd.DataFrame, biz: dict, seg_cat: pd.DataFrame,
                          res: dict, chain_acc: pd.DataFrame, cfg: Config) -> list[dict]:
    s = biz["summary"]
    lg, nv = acc.loc["LightGBM"], acc.loc["Naive (t-1)"]
    ma = acc.loc["Moving avg (28d)"]
    cm = acc.loc["Constant (train mean)"] if "Constant (train mean)" in acc.index else None
    top_feats = ", ".join(res["importance"].head(3).index)
    worst_cat = seg_cat.index[-1]
    sq = s["inventory_reduction_vs_status_quo_%"]
    sq_txt = (f"{abs(sq):.0f}% {'more' if sq < 0 else 'less'} stock than the recorded inventory")
    const_txt = (f" and {cm['WAPE_%']:.1f}% for a constant training-mean forecast" if cm is not None else "")
    chain_flat = (f" A flat 28-day mean scores {chain_acc.loc['Flat 28-day mean', 'WAPE_%']:.1f}%, i.e. the same."
                  if "Flat 28-day mean" in chain_acc.index else "")
    rec = [
        {"title": "Replace fixed stocking levels with forecast-driven replenishment (pilot first)",
         "detail": (f"Recorded stock averages {kpis['avg_inventory_per_series_day']:.0f} units per series-day against "
                    f"{kpis['avg_units_sold_per_series_day']:.0f} units sold ({kpis['days_of_supply']:.1f} days of supply). "
                    f"To reach a {s['target_fill_rate_%']:.0f}% fill rate, a daily order-up-to policy driven by LightGBM needs "
                    f"{s['lgbm_avg_on_hand_at_target']:.0f} units on hand vs {s['naive_avg_on_hand_at_target']:.0f} with a naive "
                    f"forecast ({s['inventory_reduction_vs_naive_%']:.0f}% less stock, about ${s['inventory_value_release_vs_naive']:,.0f} "
                    f"of working capital), but {sq_txt}. The recorded inventory is not a fair benchmark either way: it moves "
                    f"with same-day sales (correlation {kpis['inventory_sales_corr']:.2f}), so it already embeds knowledge "
                    "of demand that no real planner has. The safety factor was tuned on the test window, so these figures are "
                    "an optimistic bound. Validate in a live store pilot.")},
        {"title": "Set safety stock from forecast error, not rules of thumb",
         "detail": (f"Size safety stock as z x per-series forecast-error std. With LightGBM, z = {s['lgbm_z_at_target']:.2f} meets the "
                    f"{s['target_fill_rate_%']:.0f}% target. Differentiate z by margin and criticality: higher for top-revenue "
                    "categories, lower for slow or low-margin lines, and review it monthly as errors change.")},
        {"title": "Treat the model as validated tooling, not a proven forecasting gain",
         "detail": (f"LightGBM achieved {lg['WAPE_%']:.1f}% WAPE vs {nv['WAPE_%']:.1f}% for naive, but {ma['WAPE_%']:.1f}% for a "
                    f"28-day moving average{const_txt}. Beating naive is easy because naive carries all of the day-to-day noise; "
                    "the honest benchmark is a flat level, and the model does not clearly beat it on this synthetic data "
                    f"(strongest signals: {top_feats}; {worst_cat} shows the highest error). On real retail data re-run the "
                    "comparison against these baselines before adopting any model, and track WAPE and bias per category.")},
        {"title": "Do not rely on the provided 'Demand Forecast' column",
         "detail": (f"It tracks actual sales almost perfectly (WAPE {kpis['provided_forecast_wape']*100:.1f}%), which indicates "
                    "it was generated from the outcome itself. It is useful only as an upper-bound reference and must not be "
                    "used as a model feature or planning input.")},
        {"title": "Re-evaluate promotion and discount spend",
         "detail": (f"Promotion days change average units by just {kpis['promo_lift_pct']:+.1f}% and discount tiers show "
                    "little volume response in this data, while discounts average "
                    f"{kpis['avg_discount_pct']:.1f}%. Run controlled A/B tests before renewing blanket discounts.")},
        {"title": "Use the chain-level outlook for capacity and purchasing",
         "detail": (f"Holt-Winters gives a 90-day multi-step chain forecast at {chain_acc.loc['Holt-Winters', 'WAPE_%']:.1f}% WAPE."
                    f"{chain_flat} Chain totals are stable because series noise averages out, so a flat run-rate is a "
                    f"sufficient planning baseline here. Use the {cfg.horizon_future_days}-day outlook and 95% band for supplier "
                    "commitments, labour and warehouse planning.")},
    ]
    return rec


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return str(o)


def run_pipeline(cfg: Config, verbose: bool = True) -> dict:
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    log("[1/6] Loading & cleaning data ...")
    raw = load_data(cfg.data_path)
    df, dq = clean_data(raw)

    log("[2/6] Exploratory analysis ...")
    kpis = compute_kpis(df)
    figs = run_eda(df, cfg)
    tables = eda_tables(df)

    log("[3/6] Feature engineering & model training ...")
    d, feats = build_features(df)
    res = train_models(d, feats, cfg)
    chain = chain_level_forecast(df, cfg)

    log("[4/6] Forecast evaluation ...")
    acc = accuracy_table(res["test"]["units_sold"], res["test_pred"])
    seg_cat = segment_accuracy(res["test"], res["test_pred"]["LightGBM"].values, "category")
    seg_store = segment_accuracy(res["test"], res["test_pred"]["LightGBM"].values, "store_id")
    chain_acc = pd.DataFrame({
        "Holt-Winters": accuracy(chain["test"], chain["hw"]),
        "Seasonal naive (repeat last week)": accuracy(chain["test"], chain["snaive"]),
        "Flat 28-day mean": accuracy(chain["test"], chain["mean28"]),
    }).T

    log("[5/6] Business evaluation (inventory simulation) ...")
    biz = business_evaluation(res, cfg)
    figs.update(model_figures(res, acc, chain, biz, cfg))

    log("[6/6] Recommendations & saving artefacts ...")
    recs = build_recommendations(kpis, acc, biz, seg_cat, res, chain_acc, cfg)

    acc.to_csv(out / "forecast_accuracy.csv")
    chain_acc.to_csv(out / "chain_forecast_accuracy.csv")
    seg_cat.to_csv(out / "accuracy_by_category.csv")
    seg_store.to_csv(out / "accuracy_by_store.csv")
    biz["table"].to_csv(out / "inventory_simulation.csv")
    biz["curve"].to_csv(out / "service_level_tradeoff.csv", index=False)
    for k, v in tables.items():
        v.to_csv(out / f"{k}.csv")
    res["importance"].rename("gain_share").to_csv(out / "feature_importance.csv")
    fc_out = res["test"][["date", "store_id", "product_id", "category", "units_sold"]].copy()
    fc_out["forecast_lgbm"] = res["test_pred"]["LightGBM"].values.round(1)
    fc_out.to_csv(out / "test_forecasts.csv", index=False)
    fut = pd.DataFrame({"forecast": chain["future"], "lo95": chain["future_lo"], "hi95": chain["future_hi"]}).round(0)
    fut.index.name = "date"; fut.to_csv(out / "chain_outlook.csv")

    p = res["periods"]
    summary = {
        "config": asdict(cfg), "data_quality": dq, "kpis": kpis, "figures": figs,
        "periods": {k: str(v.date()) for k, v in p.items()},
        "n_features": len(feats), "features": feats,
        "business_summary": biz["summary"], "recommendations": recs,
        "future_outlook_total_units": float(chain["future"].sum()),
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    log(f"Done. Artefacts written to {out.resolve()}")
    return {"df": df, "features_df": d, "features": feats, "results": res, "chain": chain,
            "accuracy": acc, "chain_accuracy": chain_acc, "seg_category": seg_cat, "seg_store": seg_store,
            "business": biz, "kpis": kpis, "data_quality": dq, "figures": figs,
            "tables": tables, "recommendations": recs, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description="Retail inventory & demand forecasting pipeline")
    ap.add_argument("--data", default=Config.data_path, help="Path to retail_store_inventory.csv")
    ap.add_argument("--out", default=Config.out_dir, help="Output directory")
    ap.add_argument("--test-days", type=int, default=Config.test_days)
    ap.add_argument("--service-z", type=float, default=Config.service_z)
    ap.add_argument("--pdf", action="store_true", help="Also build the PDF report")
    args = ap.parse_args()
    cfg = Config(data_path=args.data, out_dir=args.out, test_days=args.test_days, service_z=args.service_z)
    run_pipeline(cfg)
    if args.pdf:
        from build_report import build_pdf
        path = build_pdf(cfg.out_dir)
        print(f"PDF report: {path}")


if __name__ == "__main__":
    main()
