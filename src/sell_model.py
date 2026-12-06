"""
"Will it sell?" model - Sell-Signal Classifier
=============================================

Why not a literal "sells / doesn't sell" label?
  Only ~0.5% of store-product-days have zero sales, so a yes/no "will it sell" target is trivial
  (always answer "yes" -> 99.5% accuracy) and carries no decision value.

What we predict instead (decision-ready target)
  At the end of day t-1, for every store-product:
      y = 1  if  units sold over the next 7 days (t .. t+6)  >=  run-rate
      run-rate = 7 x trailing 28-day average daily sales (known at t-1)
  i.e. "Will this product sell MORE than we would normally buy for next week?"
  The calibrated probability becomes a signal:
      HOT    p >= 0.60  -> buy above run-rate
      COLD   p <= 0.40  -> buy below run-rate / consider promotion
      NORMAL otherwise  -> buy at run-rate

Models: momentum rule baseline, logistic regression, LightGBM (+ Platt calibration)
Business evaluation: weekly buy decisions with asymmetric under/over-stock costs.

Usage
  python src/sell_model.py --data data/retail_store_inventory.csv --db warehouse/retail.db
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,  # noqa: E402
                             precision_score, recall_score, roc_auc_score, roc_curve, accuracy_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import retail_pipeline as rp

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "sell_signal_lgbm_v1"


@dataclass
class SellConfig:
    data_path: str = str(ROOT / "data" / "retail_store_inventory.csv")
    db_path: str = str(ROOT / "warehouse" / "retail.db")
    out_dir: str = str(ROOT / "outputs" / "sell_model")
    model_dir: str = str(ROOT / "models")
    horizon: int = 7
    test_days: int = 90
    cal_days: int = 60
    hot_threshold: float = 0.60
    cold_threshold: float = 0.40
    underage_cost_rate: float = 0.30   # lost gross margin per unit short (x effective price)
    overage_cost_rate: float = 0.10    # holding + markdown risk per unit left over (x price)


EXTRA_FEATS = ["run_rate", "momentum_7_28", "momentum_14_28", "z_7_vs_28", "lag1_vs_rr", "cv_28", "promo_today"]


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
def add_sell_features(d: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    d = d.sort_values(["series_id", "date"]).copy()
    d["run_rate"] = horizon * d["roll_mean_28"]
    d["momentum_7_28"] = d["roll_mean_7"] / d["roll_mean_28"]
    d["momentum_14_28"] = d["roll_mean_14"] / d["roll_mean_28"]
    d["z_7_vs_28"] = (d["roll_mean_7"] - d["roll_mean_28"]) / (d["roll_std_28"] / np.sqrt(7))
    d["lag1_vs_rr"] = d["lag_1"] / d["roll_mean_28"]
    d["cv_28"] = d["roll_std_28"] / d["roll_mean_28"]
    d["promo_today"] = d["holiday_promo"]
    # label: sales over t .. t+horizon-1  (features are as of end of t-1)
    g = d.groupby("series_id", observed=True)["units_sold"]
    d["next_units"] = g.transform(lambda s: s[::-1].rolling(horizon, min_periods=horizon).sum()[::-1])
    d["label"] = np.where(d["next_units"].notna(), (d["next_units"] >= d["run_rate"]).astype(float), np.nan)
    return d


def build_dataset(df: pd.DataFrame, cfg: SellConfig) -> tuple[pd.DataFrame, list[str]]:
    d, feats = rp.build_features(df)
    d = add_sell_features(d, cfg.horizon)
    return d, feats + EXTRA_FEATS


def build_live_rows(df: pd.DataFrame, cfg: SellConfig) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Feature rows for the next decision (as of the last date in the data). Planned price,
    discount and promotion are carried forward from the last observed day."""
    last = df["date"].max()
    nxt = df[df["date"] == last].copy()
    nxt["date"] = last + pd.Timedelta(days=1)
    nxt["units_sold"] = np.nan
    nxt["dow"], nxt["month"] = nxt["date"].dt.dayofweek, nxt["date"].dt.month
    full = pd.concat([df, nxt], ignore_index=True)
    for c in rp.CATEGORICAL + ["series_id"]:
        full[c] = pd.Categorical(full[c].astype(str), categories=df[c].cat.categories)
    d, _ = rp.build_features(full)
    d = add_sell_features(d, cfg.horizon)
    return d[d["date"] == nxt["date"].iloc[0]].copy(), last


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _lgbm_clf():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                              random_state=42, verbose=-1)


NUMERIC_FOR_LR = ["z_7_vs_28", "momentum_7_28", "momentum_14_28", "lag1_vs_rr", "cv_28", "price_gap_pct",
                  "discount", "promo_today", "is_weekend"]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class CalibratedModel:
    """LightGBM + Platt scaling (logistic on the raw logit). Smoother than isotonic at the tails,
    so probabilities never collapse to 0% / 100% from a handful of calibration samples."""
    model: object
    calibrator: LogisticRegression
    features: list

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X[self.features])[:, 1]
        return self.calibrator.predict_proba(_logit(raw))[:, 1]


def fit_calibrated(train: pd.DataFrame, cal: pd.DataFrame, feats: list[str]) -> CalibratedModel:
    m = _lgbm_clf().fit(train[feats], train["label"].astype(int))
    platt = LogisticRegression(C=1.0).fit(_logit(m.predict_proba(cal[feats])[:, 1]), cal["label"].astype(int))
    return CalibratedModel(m, platt, feats)


def time_splits(d: pd.DataFrame, cfg: SellConfig, end: pd.Timestamp | None = None) -> dict:
    """train | gap | calibration | gap | test  (gaps = horizon-1 days so labels never overlap)."""
    lab = d[d["label"].notna()]
    end = lab["date"].max() if end is None else end
    test_start = end - pd.Timedelta(days=cfg.test_days - 1)
    cal_end = test_start - pd.Timedelta(days=cfg.horizon)
    cal_start = cal_end - pd.Timedelta(days=cfg.cal_days - 1)
    train_end = cal_start - pd.Timedelta(days=cfg.horizon)
    return {
        "train": lab[lab["date"] <= train_end], "cal": lab[(lab["date"] >= cal_start) & (lab["date"] <= cal_end)],
        "test": lab[lab["date"] >= test_start],
        "dates": {"train_end": train_end, "cal_start": cal_start, "cal_end": cal_end, "test_start": test_start, "end": end},
    }


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def clf_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    pred = (p >= thr).astype(int)
    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
        "top_decile_precision": float(y[top].mean()), "top_decile_lift": float(y[top].mean() / y.mean()),
        "base_rate": float(y.mean()),
    }


def signal_of(p: np.ndarray, cfg: SellConfig) -> np.ndarray:
    return np.where(p >= cfg.hot_threshold, "HOT", np.where(p <= cfg.cold_threshold, "COLD", "NORMAL"))


# --------------------------------------------------------------------------------------
# Business evaluation: weekly buy decisions
# --------------------------------------------------------------------------------------
def buy_cost(D, Q, eff_price, price, cfg: SellConfig) -> dict:
    short, over = np.maximum(D - Q, 0), np.maximum(Q - D, 0)
    cost = cfg.underage_cost_rate * eff_price * short + cfg.overage_cost_rate * price * over
    return {"cost": float(cost.sum()), "short_units": float(short.sum()), "over_units": float(over.sum()),
            "fill_rate_%": float((np.minimum(D, Q)).sum() / D.sum() * 100)}


def tune_policy(df: pd.DataFrame, p: np.ndarray | None, cfg: SellConfig) -> tuple[float, float]:
    """Grid-search order multiplier m (and signal sensitivity k) on calibration data.
    Q = run_rate * (m + k * (p - 0.5)); k = 0 for the run-rate policy."""
    best = (np.inf, 1.0, 0.0)
    ks = [0.0] if p is None else np.round(np.arange(0.0, 2.01, 0.1), 2)
    for m in np.round(np.arange(0.8, 1.61, 0.02), 2):
        for k in ks:
            adj = m + (k * (p - 0.5) if p is not None else 0)
            c = buy_cost(df["next_units"].values, df["run_rate"].values * adj, df["effective_price"].values,
                         df["price"].values, cfg)["cost"]
            if c < best[0]:
                best = (c, m, k)
    return best[1], best[2]


def weekly(df: pd.DataFrame, start: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Non-overlapping weekly decision points."""
    return df[((df["date"] - start).dt.days % horizon) == 0]


def business_eval(cal: pd.DataFrame, p_cal: np.ndarray, test: pd.DataFrame, p_test: np.ndarray,
                  cfg: SellConfig, dates: dict) -> dict:
    cw = weekly(cal.assign(p=p_cal), dates["cal_start"], cfg.horizon)
    tw = weekly(test.assign(p=p_test), dates["test_start"], cfg.horizon)
    m0, _ = tune_policy(cw, None, cfg)
    m1, k1 = tune_policy(cw, cw["p"].values, cfg)
    D, rr, ep, pr = tw["next_units"].values, tw["run_rate"].values, tw["effective_price"].values, tw["price"].values
    res = {
        "Run-rate x 1.00 (naive buy)": buy_cost(D, rr, ep, pr, cfg),
        f"Run-rate x {m0:.2f} (tuned buffer)": buy_cost(D, rr * m0, ep, pr, cfg),
        "Sell-signal adjusted": buy_cost(D, rr * (m1 + k1 * (tw["p"].values - 0.5)), ep, pr, cfg),
    }
    t = pd.DataFrame(res).T
    base = t.iloc[1]["cost"]
    t["cost_vs_tuned_buffer_%"] = (t["cost"] / base - 1) * 100
    return {"table": t, "m_runrate": m0, "m_signal": m1, "k_signal": k1, "n_decisions": int(len(tw)),
            "weeks": int(tw["date"].nunique()),
            "saving_vs_tuned_%": float(-(t.iloc[2]["cost"] / base - 1) * 100),
            "saving_vs_naive_%": float(-(t.iloc[2]["cost"] / t.iloc[0]["cost"] - 1) * 100),
            "saving_vs_tuned_abs": float(base - t.iloc[2]["cost"])}


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def make_figures(y, scores: dict, p_lgbm, imp: pd.Series, biz: dict, test: pd.DataFrame, cfg: SellConfig) -> dict:
    rp.set_style()
    fd = Path(cfg.out_dir) / "figures"; fd.mkdir(parents=True, exist_ok=True)
    out = {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (name, s), col in zip(scores.items(), [rp.PALETTE[2], rp.PALETTE[1], rp.PALETTE[5]]):
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
    axes[0].plot([0, 1], [0, 1], ls=":", color="grey")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC - will next week beat run-rate?"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    bins = pd.qcut(p_lgbm, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p_lgbm, "y": y}).groupby(bins, observed=True).mean()
    axes[1].plot([0, 1], [0, 1], ls=":", color="grey", label="Perfect calibration")
    axes[1].plot(cal["p"], cal["y"], marker="o", lw=2, color=rp.PALETTE[2], label="LightGBM (calibrated)")
    axes[1].set_xlabel("Predicted probability"); axes[1].set_ylabel("Observed frequency")
    axes[1].set_title("Calibration (test)"); axes[1].legend(frameon=False, fontsize=8)
    lo, hi = min(cal["p"].min(), cal["y"].min()) - 0.05, max(cal["p"].max(), cal["y"].max()) + 0.05
    axes[1].set_xlim(lo, hi); axes[1].set_ylim(lo, hi)
    p = fd / "sell_roc_calibration.png"; fig.savefig(p); plt.close(fig); out["sell_roc_calibration"] = str(p)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    dec = pd.DataFrame({"p": p_lgbm, "y": y})
    dec["decile"] = pd.qcut(dec["p"].rank(method="first"), 10, labels=range(1, 11))
    g = dec.groupby("decile", observed=True)["y"].mean() * 100
    axes[0].bar(g.index.astype(str), g.values, color=[rp.PALETTE[0]] * 9 + [rp.PALETTE[2]])
    axes[0].axhline(y.mean() * 100, color=rp.PALETTE[3], ls="--", lw=1.2, label=f"Base rate {y.mean():.0%}")
    axes[0].set_xlabel("Predicted-probability decile (10 = highest)"); axes[0].set_ylabel("% that beat run-rate")
    axes[0].set_title("Hit rate by prediction decile"); axes[0].legend(frameon=False, fontsize=8)
    sig = pd.DataFrame({"signal": signal_of(p_lgbm, cfg), "y": y}).groupby("signal").agg(n=("y", "size"), hit=("y", "mean"))
    sig = sig.reindex(["COLD", "NORMAL", "HOT"]).dropna()
    bars = axes[1].bar(sig.index, sig["hit"] * 100, color=[rp.PALETTE[1], rp.PALETTE[5], rp.PALETTE[3]][:len(sig)])
    for b_, (n, h) in zip(bars, sig.values):
        axes[1].text(b_.get_x() + b_.get_width() / 2, h * 100 + 1, f"{h:.0%}\nn={int(n):,}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 100); axes[1].set_ylabel("% that beat run-rate"); axes[1].set_title("Outcome by signal (test)")
    p = fd / "sell_deciles_signals.png"; fig.savefig(p); plt.close(fig); out["sell_deciles_signals"] = str(p)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    top = imp.head(15)[::-1]
    ax.barh(top.index, top.values * 100, color=rp.PALETTE[1])
    ax.set_xlabel("Share of total gain (%)"); ax.set_title("Sell-signal model: top 15 features")
    p = fd / "sell_feature_importance.png"; fig.savefig(p); plt.close(fig); out["sell_feature_importance"] = str(p)

    t = biz["table"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    cols = [rp.PALETTE[5], rp.PALETTE[0], rp.PALETTE[2]]
    ax.barh(t.index, t["cost"] / 1e3, color=cols)
    for i, v in enumerate(t["cost"] / 1e3):
        ax.text(v, i, f" ${v:,.0f}K", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, t["cost"].max() / 1e3 * 1.18)
    ax.set_xlabel("Shortage + overstock cost over test weeks ($K)")
    ax.set_title(f"Weekly buy decisions: cost by policy ({biz['weeks']} weeks x 100 series)")
    p = fd / "sell_business_cost.png"; fig.savefig(p); plt.close(fig); out["sell_business_cost"] = str(p)
    return out


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------
def write_predictions(con: sqlite3.Connection, rows: pd.DataFrame) -> None:
    rows.to_sql("ml_sell_predictions", con, if_exists="append", index=False)


def _pred_rows(frame: pd.DataFrame, p: np.ndarray, cfg: SellConfig, m: float, k: float, live: bool,
               as_of: pd.Series | None = None) -> pd.DataFrame:
    sig = signal_of(p, cfg)
    rec = frame["run_rate"].values * (m + k * (p - 0.5))
    action = np.select([sig == "HOT", sig == "COLD"],
                       ["Buy above run-rate; protect availability", "Buy below run-rate; consider promotion or transfer"],
                       "Buy at run-rate")
    asof = (frame["date"] - pd.Timedelta(days=1)) if as_of is None else as_of
    return pd.DataFrame({
        "model_id": MODEL_ID, "as_of_date_key": asof.dt.strftime("%Y%m%d").astype(int).values,
        "store_id": frame["store_id"].astype(str).values, "product_id": frame["product_id"].astype(str).values,
        "horizon_days": cfg.horizon, "run_rate_units": frame["run_rate"].round(2).values,
        "prob_beat_run_rate": np.round(p, 4), "signal": sig, "recommended_units": np.round(rec, 1),
        "recommended_action": action,
        "actual_units": None if live else frame["next_units"].values,
        "actual_label": None if live else frame["label"].astype(int).values, "is_live": int(live)})


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def run(cfg: SellConfig, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)

    log("[1/5] Building sell-signal dataset ...")
    df, _ = rp.clean_data(rp.load_data(cfg.data_path))
    d, feats = build_dataset(df, cfg)
    sp = time_splits(d, cfg)
    train, cal, test = sp["train"], sp["cal"], sp["test"]
    y = test["label"].astype(int).values
    log(f"      train {len(train):,} | calibration {len(cal):,} | test {len(test):,} | base rate {y.mean():.3f}")

    log("[2/5] Training models ...")
    cm = fit_calibrated(train, cal, feats)
    p_lgbm = cm.predict_proba(test)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        train[NUMERIC_FOR_LR], train["label"].astype(int))
    p_lr = lr.predict_proba(test[NUMERIC_FOR_LR])[:, 1]
    rule = -test["z_7_vs_28"].values  # mean-reversion rule: weak recent week -> likely rebound
    metrics = {"LightGBM (calibrated)": clf_metrics(y, p_lgbm), "Logistic regression": clf_metrics(y, p_lr),
               "Momentum rule (-z score)": {"roc_auc": float(roc_auc_score(y, rule))},
               # honest floor: a single mean-reversion feature. If the model cannot beat this, it adds nothing.
               "Single feature (-roll_mean_28)": {"roc_auc": float(roc_auc_score(y, -test["roll_mean_28"].values))}}
    imp = pd.Series(cm.model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    imp = imp / imp.sum()

    log("[3/5] Business evaluation ...")
    p_cal = cm.predict_proba(cal)
    biz = business_eval(cal, p_cal, test, p_lgbm, cfg, sp["dates"])
    sig_tab = (pd.DataFrame({"signal": signal_of(p_lgbm, cfg), "y": y})
               .groupby("signal").agg(n=("y", "size"), hit_rate=("y", "mean")).reindex(["HOT", "NORMAL", "COLD"]))

    log("[4/5] Production refit & live scoring ...")
    lab = d[d["label"].notna()]
    prod_end = lab["date"].max()
    pc_end, pc_start = prod_end, prod_end - pd.Timedelta(days=cfg.cal_days - 1)
    p_train = lab[lab["date"] <= pc_start - pd.Timedelta(days=cfg.horizon)]
    p_cal_df = lab[lab["date"] >= pc_start]
    prod = fit_calibrated(p_train, p_cal_df, feats)
    live, last_date = build_live_rows(df, cfg)
    p_live = prod.predict_proba(live)
    joblib.dump(prod, Path(cfg.model_dir) / "sell_signal_model.joblib")

    figs = make_figures(y, {"LightGBM (calibrated)": p_lgbm, "Logistic regression": p_lr,
                            "Momentum rule": rule}, p_lgbm, imp, biz, test, cfg)

    log("[5/5] Writing to warehouse & outputs ...")
    con = sqlite3.connect(cfg.db_path)
    con.execute("DELETE FROM ml_sell_predictions WHERE model_id = ?", (MODEL_ID,))
    con.execute("DELETE FROM ml_model_registry WHERE model_id = ?", (MODEL_ID,))
    dts = sp["dates"]
    con.execute("INSERT INTO ml_model_registry VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        MODEL_ID, "Sell-signal classifier (beat 7-day run-rate)", "sell_classification", "1.0",
        datetime.now(timezone.utc).isoformat(timespec="seconds"), str(train["date"].min().date()),
        str(dts["train_end"].date()), str(dts["test_start"].date()), str(dts["end"].date()),
        json.dumps({k: round(v, 4) for k, v in metrics["LightGBM (calibrated)"].items()}),
        json.dumps({**asdict(cfg), "m_signal": biz["m_signal"], "k_signal": biz["k_signal"]}, default=str),
        json.dumps(feats), "models/sell_signal_model.joblib", 1))
    write_predictions(con, _pred_rows(test, p_lgbm, cfg, biz["m_signal"], biz["k_signal"], live=False))
    write_predictions(con, _pred_rows(live, p_live, cfg, biz["m_signal"], biz["k_signal"], live=True,
                                      as_of=pd.Series([last_date] * len(live))))
    con.commit(); con.close()

    live_out = _pred_rows(live, p_live, cfg, biz["m_signal"], biz["k_signal"], True,
                          as_of=pd.Series([last_date] * len(live)))
    live_out.drop(columns=["actual_units", "actual_label", "is_live"]).sort_values(
        "prob_beat_run_rate", ascending=False).to_csv(out / "live_sell_signals.csv", index=False)
    pd.DataFrame(metrics).T.to_csv(out / "classification_metrics.csv")
    biz["table"].to_csv(out / "business_policy_costs.csv")
    sig_tab.to_csv(out / "signal_hit_rates.csv")
    imp.rename("gain_share").to_csv(out / "feature_importance.csv")
    summary = {
        "model_id": MODEL_ID, "target": f"next {cfg.horizon}-day units >= {cfg.horizon} x trailing 28-day mean",
        "splits": {k: str(v.date()) for k, v in dts.items()},
        "rows": {"train": len(train), "calibration": len(cal), "test": len(test)},
        "metrics": metrics, "signal_hit_rates": sig_tab.reset_index().to_dict(orient="records"),
        "business": {k: v for k, v in biz.items() if k != "table"},
        "business_table": biz["table"].reset_index().to_dict(orient="records"),
        "live_as_of": str(last_date.date()),
        "live_signal_counts": pd.Series(signal_of(p_live, cfg)).value_counts().to_dict(),
        "top_features": imp.head(10).round(4).to_dict(), "figures": figs, "config": asdict(cfg),
    }
    (out / "sell_model_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"      Test AUC {metrics['LightGBM (calibrated)']['roc_auc']:.3f} | cost saving vs tuned buffer "
        f"{biz['saving_vs_tuned_%']:.1f}% | live signals {summary['live_signal_counts']}")
    return {"summary": summary, "model": prod, "test": test, "p_test": p_lgbm, "biz": biz, "live": live_out,
            "metrics": metrics, "importance": imp, "dataset": d, "features": feats}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the sell-signal classifier")
    ap.add_argument("--data", default=SellConfig.data_path)
    ap.add_argument("--db", default=SellConfig.db_path)
    ap.add_argument("--out", default=SellConfig.out_dir)
    a = ap.parse_args()
    run(SellConfig(data_path=a.data, db_path=a.db, out_dir=a.out))


if __name__ == "__main__":
    main()
