"""
Dataset diagnostics: how much real structure is in this data?
=============================================================
Runs in seconds with pandas + scikit-learn only (no LightGBM needed) and writes outputs/diagnostics/.

It answers the questions a reviewer should ask before trusting any model score:
  1. Do category / region / season labels mean anything?            (structure.csv)
  2. Is daily demand autocorrelated, weekly-seasonal, series-specific? (structure.csv)
  3. What WAPE does a *constant* forecast reach on the 90-day hold-out? (constant_baselines.csv)
  4. What AUC does one mean-reversion feature reach on the sell-signal task? (sell_baselines.csv)

Usage:  python src/diagnostics.py [--data data/retail_store_inventory.csv] [--out outputs/diagnostics]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import retail_pipeline as rp
import sell_model as sm

ROOT = Path(__file__).resolve().parents[1]


def structure_checks(df: pd.DataFrame) -> pd.DataFrame:
    g = df.sort_values(["series_id", "date"]).groupby("series_id", observed=True)["units_sold"]
    modal = df.groupby("product_id", observed=True)["category"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).mean()
    season_by_month = pd.crosstab(df["month"], df["season"], normalize="index").max(axis=1).mean()
    dow = df.groupby("dow")["units_sold"].mean()
    series_sd = df.groupby("series_id", observed=True)["units_sold"].mean().std()
    noise_sd = df["units_sold"].std() / np.sqrt(df["date"].nunique())
    rows = [
        ("categories per product_id (max 5)", float(df.groupby("product_id", observed=True)["category"].nunique().min()),
         "every product carries all 5 categories"),
        ("share of rows with a product's most common category", float(modal), "0.20 = pure chance"),
        ("share of rows in the most common season per calendar month", float(season_by_month),
         "0.25 = pure chance; season label ignores the calendar"),
        ("mean lag-1 autocorrelation of units_sold", float(g.apply(lambda s: s.autocorr(1)).mean()), "0 = independent days"),
        ("mean lag-7 autocorrelation of units_sold", float(g.apply(lambda s: s.autocorr(7)).mean()), "0 = no weekly pattern"),
        ("day-of-week mean range (units)", float(dow.max() - dow.min()), "tiny vs a mean of ~136"),
        ("sd of the 100 series means", float(series_sd), "compare with the next row"),
        ("sd expected from sampling noise alone", float(noise_sd), "close to the row above = series are the same"),
    ]
    return pd.DataFrame(rows, columns=["check", "value", "reading"])


def constant_baselines(df: pd.DataFrame, cfg: rp.Config) -> pd.DataFrame:
    d, _ = rp.build_features(df)
    p = rp.split_periods(d, cfg)
    trval, test = d[d["date"] < p["test_start"]], d[d["date"] >= p["test_start"]]
    bp = rp.baseline_predictions(test, trval["units_sold"]).clip(lower=0)
    bp["Per-series train mean"] = test["series_id"].map(trval.groupby("series_id", observed=True)["units_sold"].mean()).astype(float).values
    return rp.accuracy_table(test["units_sold"], bp)


def simulated_noise_auc(n_series: int = 100, n_days: int = 731, seed: int = 0) -> float:
    """AUC of the '-trailing-28-day-mean' rule on i.i.d. random demand with no structure at all.
    If this matches the real-data AUC, the sell-signal 'edge' is just regression to the mean."""
    y = np.random.default_rng(seed).gamma(2.0, 68.0, (n_series, n_days))   # mean ~136, like the real data
    c = np.cumsum(np.pad(y, ((0, 0), (1, 0))), axis=1)
    lab, sc = [], []
    for t in range(60, n_days - 7):
        m28 = (c[:, t] - c[:, t - 28]) / 28
        lab.append((c[:, t + 7] - c[:, t]) >= 7 * m28)
        sc.append(-m28)
    return float(roc_auc_score(np.concatenate(lab), np.concatenate(sc)))


def sell_baselines(df: pd.DataFrame) -> pd.DataFrame:
    cfg = sm.SellConfig()
    d, feats = sm.build_dataset(df, cfg)
    sp = sm.time_splits(d, cfg)
    train, test = sp["train"], sp["test"]
    y = test["label"].astype(int).values
    num = [f for f in feats if f not in rp.CAT_FEATS]
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, random_state=0).fit(
        train[num], train["label"].astype(int))
    rng = np.random.default_rng(0)
    rows = {
        "Single feature: -roll_mean_28 (mean reversion)": roc_auc_score(y, -test["roll_mean_28"]),
        "Momentum: -z_7_vs_28": roc_auc_score(y, -test["z_7_vs_28"]),
        "Momentum: -lag1_vs_run_rate": roc_auc_score(y, -test["lag1_vs_rr"]),
        "scikit-learn HistGradientBoosting (numeric features)": roc_auc_score(y, hgb.predict_proba(test[num])[:, 1]),
        "Shuffled labels (sanity check, should be 0.5)": roc_auc_score(rng.permutation(y), -test["roll_mean_28"]),
        "SIMULATED pure-noise demand, same -roll_mean_28 rule": simulated_noise_auc(),
    }
    return pd.DataFrame({"roc_auc": rows})


def main() -> None:
    ap = argparse.ArgumentParser(description="Dataset diagnostics")
    ap.add_argument("--data", default=str(ROOT / "data" / "retail_store_inventory.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "diagnostics"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, _ = rp.clean_data(rp.load_data(a.data))
    s, c, b = structure_checks(df), constant_baselines(df, rp.Config()), sell_baselines(df)
    s.to_csv(out / "structure.csv", index=False)
    c.to_csv(out / "constant_baselines.csv")
    b.to_csv(out / "sell_baselines.csv")
    print(s.to_string(index=False)); print(); print(c[["WAPE_%", "Bias_%"]].round(2)); print(); print(b.round(3))
    (out / "diagnostics_summary.json").write_text(json.dumps({
        "constant_mean_wape": float(c.loc["Constant (train mean)", "WAPE_%"]),
        "moving_avg_28_wape": float(c.loc["Moving avg (28d)", "WAPE_%"]),
        "single_feature_sell_auc": float(b.iloc[0, 0])}, indent=2))


if __name__ == "__main__":
    main()
