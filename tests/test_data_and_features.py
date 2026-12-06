"""Data quality, leakage and label-construction tests (no LightGBM needed)."""
import json

import numpy as np
import pandas as pd
import pytest

import retail_pipeline as rp
import sell_model as sm
from conftest import ROOT

CSV = ROOT / "data" / "retail_store_inventory.csv"


@pytest.fixture(scope="module")
def clean():
    return rp.clean_data(rp.load_data(str(CSV)))


@pytest.fixture(scope="module")
def feats(clean):
    return rp.build_features(clean[0])


def test_dataset_shape_and_quality(clean):
    df, dq = clean
    assert len(df) == 73_100 and dq["n_series"] == 100 and dq["n_days"] == 731
    assert dq["missing_values"] == {} and dq["duplicate_keys"] == 0 and dq["calendar_completeness"] == 1.0
    assert (df["units_sold"] >= 0).all() and (df["units_sold"] <= df["inventory_level"]).all()


def test_shipped_kpis_match_the_csv(clean):
    shipped = json.loads((ROOT / "outputs" / "summary.json").read_text())["kpis"]
    fresh = rp.compute_kpis(clean[0])
    for k, v in shipped.items():
        assert fresh[k] == pytest.approx(v, rel=1e-6), k


def test_leaky_columns_never_used_as_features(feats):
    _, cols = feats
    for bad in ("demand_forecast", "inventory_level", "units_ordered", "units_sold", "revenue", "stockout"):
        assert bad not in cols


def test_lags_and_rolling_windows_use_only_the_past(clean, feats):
    d, _ = feats
    sid = d["series_id"].iloc[0]
    full = clean[0][clean[0]["series_id"] == sid].sort_values("date").set_index("date")["units_sold"]
    s = d[d["series_id"] == sid].sort_values("date").set_index("date")
    # build_features drops the warm-up rows, so compare on the dates it kept
    assert np.allclose(s["lag_1"], full.shift(1).loc[s.index])
    assert np.allclose(s["roll_mean_28"], full.shift(1).rolling(28).mean().loc[s.index])   # window excludes day t
    assert not np.allclose(s["roll_mean_28"], full.rolling(28).mean().loc[s.index])        # including day t would differ


def test_sell_label_is_next_7_days_vs_run_rate(clean):
    d, _ = sm.build_dataset(clean[0], sm.SellConfig())
    s = d[d["series_id"] == d["series_id"].iloc[0]].sort_values("date").reset_index(drop=True)
    i = 100
    nxt = s["units_sold"].iloc[i:i + 7].sum()
    assert s["next_units"].iloc[i] == nxt
    assert s["label"].iloc[i] == float(nxt >= 7 * s["roll_mean_28"].iloc[i])
    assert s["label"].iloc[-6:].isna().all()                       # no label without a full future week


def test_time_splits_do_not_overlap_and_leave_label_gaps(clean):
    cfg = sm.SellConfig()
    d, _ = sm.build_dataset(clean[0], cfg)
    sp = sm.time_splits(d, cfg)
    gap = pd.Timedelta(days=cfg.horizon)
    assert sp["train"]["date"].max() + gap <= sp["cal"]["date"].min()
    assert sp["cal"]["date"].max() + gap <= sp["test"]["date"].min()
    assert len(sp["test"]) == 9000


def test_baseline_accuracy_reproduces_shipped_table(feats):
    d, _ = feats
    cfg = rp.Config()
    p = rp.split_periods(d, cfg)
    trval, test = d[d["date"] < p["test_start"]], d[d["date"] >= p["test_start"]]
    bp = rp.baseline_predictions(test, trval["units_sold"]).clip(lower=0)
    shipped = pd.read_csv(ROOT / "outputs" / "forecast_accuracy.csv", index_col=0)
    for m in bp.columns:
        got = rp.accuracy(test["units_sold"].values, bp[m].values)["WAPE_%"]
        assert got == pytest.approx(shipped.loc[m, "WAPE_%"], abs=1e-6), m


def test_accuracy_metrics_on_known_values():
    r = rp.accuracy(np.array([10, 20, 30]), np.array([10, 10, 40]))
    assert r["MAE"] == pytest.approx(20 / 3) and r["WAPE_%"] == pytest.approx(20 / 60 * 100)
    assert r["Bias_%"] == pytest.approx(0.0)


def test_single_feature_baseline_matches_shipped(clean):
    from sklearn.metrics import roc_auc_score
    cfg = sm.SellConfig()
    d, _ = sm.build_dataset(clean[0], cfg)
    t = sm.time_splits(d, cfg)["test"]
    auc = roc_auc_score(t["label"].astype(int), -t["roll_mean_28"])
    shipped = pd.read_csv(ROOT / "outputs" / "sell_model" / "classification_metrics.csv", index_col=0)
    assert auc == pytest.approx(shipped.loc["Single feature (-roll_mean_28)", "roc_auc"], abs=1e-6)
