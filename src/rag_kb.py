"""
Build the RAG knowledge base: documents -> chunks -> embeddings, stored in the warehouse
(kb_documents, kb_chunks, kb_embeddings).

Document families
  data_dictionary   column definitions & derived fields
  report            findings from the forecasting pipeline (summary.json)
  recommendation    each business recommendation
  model_card        demand model + sell-signal model
  playbook          how to act on signals, safety stock, promotions, metric glossary
  *_profile         generated fact cards for every store, product, category and store-product series

Usage
  python src/rag_kb.py --db warehouse/retail.db
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


# --------------------------------------------------------------------------------------
# Embeddings (optional dense layer; BM25 works without it)
# --------------------------------------------------------------------------------------
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name, self._m = model_name, None
        try:
            from fastembed import TextEmbedding
            self._m = TextEmbedding(model_name)
        except Exception as e:  # pragma: no cover - environment dependent
            print(f"[rag] dense embeddings disabled ({e.__class__.__name__}); BM25 only")

    @property
    def available(self) -> bool:
        return self._m is not None

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if not self.available:
            raise RuntimeError("Embedding model unavailable")
        if query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        v = np.array(list(self._m.embed(texts)), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def money(x: float) -> str:
    return f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else (f"${x / 1e3:,.1f}K" if abs(x) >= 1e3 else f"${x:,.0f}")


def chunk_text(text: str, max_words: int = 170) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        words = p.split()
        if cur and len(" ".join(cur).split()) + len(words) > max_words:
            chunks.append(" ".join(cur)); cur = []
        cur.append(p)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def doc(doc_id, doc_type, title, text, source, entity_type=None, entity_id=None, store=None, product=None,
        category=None, meta=None) -> dict:
    return dict(doc_id=doc_id, doc_type=doc_type, title=title, text=text.strip(), source=source,
                entity_type=entity_type, entity_id=entity_id, store_id=store, product_id=product,
                category=category, meta=meta or {})


# --------------------------------------------------------------------------------------
# Static knowledge
# --------------------------------------------------------------------------------------
DATA_DICTIONARY = {
    "Identifiers": "date: calendar day of the record (daily grain, 2022-01-01 to 2024-01-01). store_id: store code "
                   "S001-S005. product_id: product code P0001-P0020. A series is one store x product pair, e.g. "
                   "S001_P0005; there are 100 series.",
    "Inventory and demand fields": "inventory_level: units in stock at the start of the day. units_sold: units sold "
                                   "during the day (the forecasting target). units_ordered: units ordered for restocking. "
                                   "vendor_demand_forecast: the dataset's own 'Demand Forecast' column; it correlates "
                                   "0.997 with units sold, so it is leaked from the outcome and is never used as a model "
                                   "input. stockout_flag: 1 when units sold reached the available inventory.",
    "Price and promotion fields": "price: list price per unit. discount_pct: discount applied (0, 5, 10, 15 or 20%). "
                                  "effective_price = price x (1 - discount). revenue = units_sold x effective_price. "
                                  "competitor_price: price of a comparable competitor product. price_gap_pct = (price - "
                                  "competitor_price) / competitor_price x 100. holiday_promo: 1 on holiday or promotion days.",
    "Context fields": "category: Groceries, Toys, Electronics, Furniture or Clothing. region: North, South, East, West. "
                      "weather: Sunny, Cloudy, Rainy, Snowy. season: Spring, Summer, Autumn, Winter. In this synthetic "
                      "dataset category and region labels change from day to day for the same series, so they are "
                      "treated as daily attributes; dim_product.primary_category holds the most frequent label.",
    "Warehouse tables": "fact_daily_store_product holds one row per store x product x day. dim_date, dim_store and "
                        "dim_product are the dimensions. ml_demand_forecasts stores one-day-ahead unit forecasts; "
                        "ml_sell_predictions stores the sell-signal probabilities, signals and recommended buy "
                        "quantities; ml_model_registry stores model versions and metrics. kb_documents, kb_chunks and "
                        "kb_embeddings hold this knowledge base, and rag_query_log records assistant questions.",
}

PLAYBOOK = {
    "playbook:sell_signal": ("Sell-signal playbook: how to act on HOT, NORMAL and COLD", """
The sell-signal model answers one question for every store-product each week: will sales over the next 7 days beat
the run-rate, where run-rate = 7 x the trailing 28-day average daily sales? The output is a calibrated probability.

HOT (probability 0.60 or higher): expect demand above the run-rate. Buy above the run-rate (use recommended_units),
check that the supplier can deliver, avoid discounts that are not needed, and protect availability on the shelf.

NORMAL (probability between 0.40 and 0.60): buy at the run-rate plus the standard buffer. No special action.

COLD (probability 0.40 or lower): expect demand below the run-rate. Buy below the run-rate, transfer surplus stock to
stores where the same product is HOT, and consider a targeted promotion only if stock is already high.

Recommended weekly buy quantity = run_rate x (m + k x (p - 0.5)), where m is the base buffer and k the signal
sensitivity, both tuned on the calibration window to minimise shortage plus overstock cost."""),
    "playbook:safety_stock": ("Safety stock and replenishment policy", """
Daily replenishment uses an order-up-to policy. Each evening the store orders up to tomorrow's demand forecast plus
safety stock. Safety stock = z x sigma x sqrt(lead time), where sigma is the standard deviation of that series'
forecast errors measured on a validation window and z is the safety factor (z = 1.65 is about a 95% cycle service
level; z of about 2 reached a 98% fill rate in simulation). Lead time is one day in the simulation.

Set z by category margin and criticality: higher z for high-margin or traffic-driving products, lower z for slow or
low-margin products. Review sigma and z monthly because forecast errors change over time."""),
    "playbook:promotions": ("Promotion and discount guidance", """
In this dataset promotion days change average units sold by about -0.1% and discount tiers from 0% to 20% show
almost no volume response. Blanket discounts therefore give away margin without lifting demand. Use controlled A/B
tests (promotion in some stores, not in comparable stores) before renewing discount programmes, and use promotions
mainly to clear COLD products that already carry excess stock."""),
    "playbook:metrics_glossary": ("Metric glossary: WAPE, bias, AUC, fill rate", """
WAPE (weighted absolute percentage error) = sum of absolute forecast errors / sum of actual units; lower is better.
Bias = sum of (forecast - actual) / sum of actual; negative means under-forecasting. MAE skill compares a model's mean
absolute error with the naive forecast. ROC AUC measures how well the sell-signal model ranks products that beat the
run-rate above those that do not (0.5 = random, 1.0 = perfect). Brier score measures probability accuracy (lower is
better). Fill rate = units sold from stock / units demanded. Days of supply = average inventory / average daily sales."""),
}


# --------------------------------------------------------------------------------------
# Generated documents
# --------------------------------------------------------------------------------------
def report_docs(S: dict, SM: dict) -> list[dict]:
    k, dq, b = S["kpis"], S["data_quality"], S["business_summary"]
    acc = pd.read_csv(ROOT / "outputs" / "forecast_accuracy.csv", index_col=0)
    chain = pd.read_csv(ROOT / "outputs" / "chain_forecast_accuracy.csv", index_col=0)
    lg, nv, ma = acc.loc["LightGBM"], acc.loc["Naive (t-1)"], acc.loc["Moving avg (28d)"]
    const_txt = (f" A constant forecast equal to the training mean scores {acc.loc['Constant (train mean)', 'WAPE_%']:.1f}%, "
                 "so LightGBM is not distinguishable from a flat level." if "Constant (train mean)" in acc.index else "")
    src = "outputs/summary.json"
    docs = [
        doc("report:overview", "report", "Executive overview of the retail dataset", f"""
The dataset covers {dq['clean_rows']:,} daily records for {dq['n_stores']} stores and {dq['n_products']} products
({dq['n_series']} series) from {dq['date_min']} to {dq['date_max']}. Total units sold were {k['total_units_sold']:,}
and net revenue was {money(k['total_revenue'])}. The chain sells about {k['avg_daily_units_chain']:,.0f} units per
day with a day-to-day coefficient of variation of {k['daily_units_cv']:.1%}.

Inventory averages {k['avg_inventory_per_series_day']:.0f} units per series-day against {k['avg_units_sold_per_series_day']:.0f}
units sold, which is {k['days_of_supply']:.1f} days of supply. Stock-outs occur on {k['stockout_rate']:.1%} of
series-days. Data quality is high: no missing values, no duplicate keys and a complete daily calendar.""", src),
        doc("report:drivers", "report", "Demand drivers: promotion, weather, season, price", f"""
Promotion days change average units by {k['promo_lift_pct']:+.1f}%. Weather, season, region, discount level and
price gap to competitors (average {k['avg_price_gap_pct']:+.1f}%) each move average daily units by only a few units.
Apart from inventory level (sales are capped by stock) and the leaked vendor forecast, numeric fields are almost
uncorrelated with sales. Demand at series level is dominated by each product's own level plus large random noise. Category, region,
weather and season labels are essentially random in this dataset (every series shows all five categories, and the
season label does not follow the calendar), so category-level comparisons carry no real business meaning.""", src),
        doc("report:demand_accuracy", "report", "Demand forecast accuracy results", f"""
On the {S['config']['test_days']}-day hold-out ({S['periods']['test_start']} to {S['periods']['end']}) the LightGBM
global model reached WAPE {lg['WAPE_%']:.1f}% with bias {lg['Bias_%']:+.1f}%, compared with {ma['WAPE_%']:.1f}% for a
28-day moving average and {nv['WAPE_%']:.1f}% for the naive forecast (MAE skill {lg['MAE_skill_vs_naive_%']:.0f}%).{const_txt}
At chain level, Holt-Winters exponential smoothing reached {chain.loc['Holt-Winters', 'WAPE_%']:.1f}% WAPE over a
90-day multi-step horizon. The 30-day outlook projects {S['future_outlook_total_units']:,.0f} units in total.""", src),
        doc("report:inventory_value", "report", "Inventory simulation and business value", f"""
Forecasts were turned into a daily order-up-to policy and simulated over the hold-out. To reach a
{b['target_fill_rate_%']:.0f}% fill rate, LightGBM-driven replenishment needs {b['lgbm_avg_on_hand_at_target']:.0f} units on
hand per series-day versus {b['naive_avg_on_hand_at_target']:.0f} with a naive forecast:
{b['inventory_reduction_vs_naive_%']:.0f}% less stock and about {money(b['inventory_value_release_vs_naive'])} of average
inventory value released. Against the recorded inventory the same policy needs
{abs(b['inventory_reduction_vs_status_quo_%']):.0f}% {'more' if b['inventory_reduction_vs_status_quo_%'] < 0 else 'less'} stock; that
record co-moves with same-day sales (correlation {k['inventory_sales_corr']:.2f}), so it is an optimistic benchmark rather
than a realistic policy. The safety factor is tuned on the test window itself, so all figures are optimistic bounds.""", src),
    ]
    m = SM["metrics"]["LightGBM (calibrated)"]
    hr = {r["signal"]: r for r in SM["signal_hit_rates"]}
    bz = SM["business"]
    docs.append(doc("report:sell_signal_results", "report", "Sell-signal model results (will it sell above run-rate?)", f"""
The sell-signal classifier predicts whether next-7-day sales will beat the run-rate. On the test window
({SM['splits']['test_start']} to {SM['splits']['end']}, {SM['rows']['test']:,} predictions) it reached ROC AUC
{m['roc_auc']:.3f}, Brier score {m['brier']:.3f} and top-decile precision {m['top_decile_precision']:.0%} versus a base
rate of {m['base_rate']:.0%} (lift {m['top_decile_lift']:.2f}x). HOT signals beat the run-rate {hr['HOT']['hit_rate']:.0%}
of the time, NORMAL {hr['NORMAL']['hit_rate']:.0%} and COLD {hr['COLD']['hit_rate']:.0%}.

In weekly buy simulations over {bz['weeks']} weeks, signal-adjusted buying cut shortage plus overstock cost by
{bz['saving_vs_tuned_%']:.1f}% versus the best fixed buffer on run-rate and by {bz['saving_vs_naive_%']:.1f}% versus
buying exactly the run-rate, saving about {money(bz['saving_vs_tuned_abs'])} over the test weeks.""",
                    "outputs/sell_model/sell_model_summary.json"))
    for i, r in enumerate(S["recommendations"], 1):
        docs.append(doc(f"recommendation:{i}", "recommendation", r["title"], r["detail"], src))
    docs.append(doc("recommendation:sell_signal", "recommendation", "Use the weekly sell signal for buying decisions", f"""
Adopt the sell signal in the weekly buying meeting: buy above run-rate for HOT products, at run-rate for NORMAL and
below run-rate for COLD, and move surplus from COLD to HOT stores for the same product. In simulation this lowered
cost by {bz['saving_vs_tuned_%']:.1f}% versus a fixed buffer. Track the HOT and COLD hit rates weekly; retrain if the gap
between them narrows below 20 percentage points.""", "src/sell_model.py"))
    return docs


def model_card_docs(S: dict, SM: dict) -> list[dict]:
    m = SM["metrics"]["LightGBM (calibrated)"]
    top = ", ".join(list(SM["top_features"].keys())[:6])
    return [
        doc("model_card:demand_lgbm_v1", "model_card", "Model card: LightGBM demand forecast (demand_lgbm_v1)", f"""
Task: one-day-ahead forecast of units sold per store-product. Algorithm: LightGBM gradient boosting, one global model
across 100 series, squared-error objective. Features ({S['n_features']}): lags 1-28 days, rolling means and standard
deviations (7, 14, 28 days), exponentially weighted mean, calendar fields, planned price, discount, promotion,
competitor price, price gap, weather and categorical IDs. Excluded for leakage: vendor Demand Forecast, inventory level,
units ordered. Validation: time-based split with a 60-day validation window and a {S['config']['test_days']}-day test.

Limitations: series-level demand is very noisy so WAPE stays high; the dataset is synthetic.""", "src/retail_pipeline.py"),
        doc("model_card:sell_signal_lgbm_v1", "model_card", "Model card: sell-signal classifier (sell_signal_lgbm_v1)", f"""
Task: binary classification. Target = 1 if units sold over the next 7 days are at least the run-rate (7 x trailing
28-day mean). Why this target: only about 0.5% of store-product-days have zero sales, so a literal "will it sell or
not" label is trivially "yes" and has no decision value. Beating the run-rate directly drives how much to buy.

Algorithm: LightGBM classifier with Platt-scaling probability calibration on a separate 60-day window; label-overlap gaps
of 7 days between train, calibration and test. Baselines: logistic regression (AUC {SM['metrics']['Logistic regression']['roc_auc']:.3f})
and a momentum rule (AUC {SM['metrics']['Momentum rule (-z score)']['roc_auc']:.3f}). LightGBM test AUC {m['roc_auc']:.3f}{(", while the single feature -roll_mean_28 alone reaches " + format(SM['metrics']['Single feature (-roll_mean_28)']['roc_auc'], '.3f')) if 'Single feature (-roll_mean_28)' in SM['metrics'] else ''}.
Most important features: {top}. The model mostly learns that a product whose last 28 days ran above its long-run
level tends to fall back, and vice versa (mean reversion around each product's own level).

Limitations: the signal is mean reversion on a series whose daily sales behave like independent noise, so it may not
transfer to real retail data; synthetic data; day-of-year effects are learned from only two years of history; planned prices are
assumed known for the decision day.""", "src/sell_model.py"),
    ]


def profile_docs(con: sqlite3.Connection) -> list[dict]:
    docs = []
    fact_last = con.execute("SELECT MAX(date_key) FROM fact_daily_store_product").fetchone()[0]
    last_dt = pd.to_datetime(str(fact_last))
    k28 = int((last_dt - pd.Timedelta(days=27)).strftime("%Y%m%d"))

    series = pd.read_sql("SELECT * FROM v_series_kpis", con)
    recent = pd.read_sql(f"""SELECT store_id, product_id, AVG(units_sold) AS avg_28d, AVG(inventory_level) AS inv_28d
                             FROM fact_daily_store_product WHERE date_key >= {k28} GROUP BY store_id, product_id""", con)
    live = pd.read_sql("SELECT * FROM v_latest_sell_signals", con)
    fc = pd.read_sql("""SELECT store_id, product_id, SUM(ABS(forecast_units - actual_units)) / SUM(actual_units) * 100 AS wape,
                               (SUM(forecast_units) - SUM(actual_units)) / SUM(actual_units) * 100 AS bias
                        FROM ml_demand_forecasts GROUP BY store_id, product_id""", con)
    hist = pd.read_sql("""SELECT store_id, product_id, AVG(CASE WHEN signal='HOT' THEN actual_label END) AS hot_hit,
                                 AVG(CASE WHEN signal='COLD' THEN actual_label END) AS cold_hit
                          FROM ml_sell_predictions WHERE is_live = 0 GROUP BY store_id, product_id""", con)
    prod = pd.read_sql("SELECT * FROM dim_product", con)
    s = (series.merge(recent, on=["store_id", "product_id"]).merge(live, on=["store_id", "product_id"], how="left")
               .merge(fc, on=["store_id", "product_id"], how="left").merge(hist, on=["store_id", "product_id"], how="left")
               .merge(prod[["product_id", "primary_category"]], on="product_id"))
    as_of = str(last_dt.date())

    for r in s.itertuples():
        sid = f"{r.store_id}_{r.product_id}"
        trend = (r.avg_28d / r.avg_daily_units - 1) * 100
        sig_txt = (f"Latest sell signal (as of {as_of}, next 7 days): {r.signal}, probability {r.prob_beat_run_rate:.0%} "
                   f"that sales beat the run-rate of {r.run_rate_units:,.0f} units. Recommended 7-day buy: "
                   f"{r.recommended_units:,.0f} units. Action: {r.recommended_action}." if pd.notna(r.signal) else "")
        text = f"""
Series {sid}: product {r.product_id} (mostly {r.primary_category}) in store {r.store_id}. Over {r.n_days} days it sold
{r.units_sold:,.0f} units ({r.avg_daily_units:.1f} per day) for {money(r.revenue)} revenue, average price ${r.avg_price:.2f},
average discount {r.avg_discount_pct:.1f}%. Average inventory {r.avg_inventory:.0f} units ({r.days_of_supply:.2f} days of supply),
stock-out rate {r.stockout_rate:.2%}. Last 28 days: {r.avg_28d:.1f} units per day ({trend:+.1f}% vs its long-run average).
{sig_txt} Demand forecast accuracy on the hold-out: WAPE {r.wape:.1f}%, bias {r.bias:+.1f}%. Past HOT signals for this
series beat the run-rate {0 if pd.isna(r.hot_hit) else r.hot_hit:.0%} of the time and COLD signals {0 if pd.isna(r.cold_hit) else r.cold_hit:.0%}."""
        docs.append(doc(f"series:{sid}", "series_profile", f"Series profile {sid} (store {r.store_id}, product {r.product_id})",
                        text, "warehouse views", "series", sid, r.store_id, r.product_id, r.primary_category))

    def group_profile(key, label, doc_type, entity_type):
        g = s.groupby(key).agg(units=("units_sold", "sum"), revenue=("revenue", "sum"), avg_inv=("avg_inventory", "mean"),
                               dos=("days_of_supply", "mean"), so=("stockout_rate", "mean"), wape=("wape", "mean"),
                               a28=("avg_28d", "sum"), adu=("avg_daily_units", "sum")).reset_index()
        rank = g.sort_values("revenue", ascending=False)[key].tolist()
        for r in g.itertuples():
            ent = getattr(r, key)
            sub = s[s[key] == ent]
            sub = sub.assign(series=sub["store_id"] + "_" + sub["product_id"])
            hot = sub[sub["signal"] == "HOT"].sort_values("prob_beat_run_rate", ascending=False)
            cold = sub[sub["signal"] == "COLD"].sort_values("prob_beat_run_rate")
            other = {"store_id": "product_id", "product_id": "store_id"}.get(key, "series")
            text = f"""
{label} {ent}: {r.units:,.0f} units sold and {money(r.revenue)} revenue (rank {rank.index(ent) + 1} of {len(rank)} by revenue).
Average inventory {r.avg_inv:.0f} units per series-day, {r.dos:.2f} days of supply, stock-out rate {r.so:.2%}. Last 28 days
ran {(r.a28 / r.adu - 1) * 100:+.1f}% versus the long-run daily average. Mean demand-forecast WAPE across its series:
{r.wape:.1f}%. Live sell signals (as of {as_of}): {len(hot)} HOT, {len(sub) - len(hot) - len(cold)} NORMAL, {len(cold)} COLD.
HOT: {', '.join(f"{getattr(x, other)} ({x.prob_beat_run_rate:.0%})" for x in hot.head(6).itertuples()) or 'none'}.
COLD: {', '.join(f"{getattr(x, other)} ({x.prob_beat_run_rate:.0%})" for x in cold.head(6).itertuples()) or 'none'}."""
            kw = {"store": ent} if key == "store_id" else ({"product": ent} if key == "product_id" else {"category": ent})
            docs.append(doc(f"{entity_type}:{ent}", doc_type, f"{label} profile {ent}", text, "warehouse views",
                            entity_type, ent, **kw))

    group_profile("store_id", "Store", "store_profile", "store")
    group_profile("product_id", "Product", "product_profile", "product")
    group_profile("primary_category", "Category", "category_profile", "category")
    return docs


# --------------------------------------------------------------------------------------
# Build & persist
# --------------------------------------------------------------------------------------
def build_documents(con: sqlite3.Connection) -> list[dict]:
    S = json.loads((ROOT / "outputs" / "summary.json").read_text())
    SM = json.loads((ROOT / "outputs" / "sell_model" / "sell_model_summary.json").read_text())
    docs = [doc("data_dictionary:" + re.sub(r"\W+", "_", t.lower()).strip("_"), "data_dictionary",
                f"Data dictionary: {t}", body, "src/rag_kb.py") for t, body in DATA_DICTIONARY.items()]
    docs += [doc(i, "playbook", t, body, "src/rag_kb.py") for i, (t, body) in PLAYBOOK.items()]
    docs += report_docs(S, SM) + model_card_docs(S, SM) + profile_docs(con)
    return docs


def build_kb(db_path: str, use_dense: bool = True, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    docs = build_documents(con)
    for t in ["kb_embeddings", "kb_chunks", "kb_documents"]:
        con.execute(f"DELETE FROM {t}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chunks = []
    for d in docs:
        con.execute("INSERT INTO kb_documents VALUES (?,?,?,?,?,?,?,?)",
                    (d["doc_id"], d["doc_type"], d["title"], d["source"], d["entity_type"], d["entity_id"], now,
                     json.dumps(d["meta"])))
        for i, c in enumerate(chunk_text(d["text"])):
            text = f"{d['title']}. {' '.join(c.split())}"
            chunks.append((f"{d['doc_id']}#{i}", d["doc_id"], i, text, len(text.split()),
                           d["store_id"], d["product_id"], d["category"]))
    con.executemany("INSERT INTO kb_chunks VALUES (?,?,?,?,?,?,?,?)", chunks)
    n_emb = 0
    if use_dense:
        emb = Embedder()
        if emb.available:
            vecs = emb.embed([c[3] for c in chunks])
            con.executemany("INSERT INTO kb_embeddings VALUES (?,?,?,?)",
                            [(c[0], emb.model_name, vecs.shape[1], v.tobytes()) for c, v in zip(chunks, vecs)])
            n_emb = len(vecs)
    con.commit(); con.close()
    stats = {"documents": len(docs), "chunks": len(chunks), "embeddings": n_emb,
             "by_type": pd.Series([d["doc_type"] for d in docs]).value_counts().to_dict()}
    log(f"Knowledge base built: {stats}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the RAG knowledge base")
    ap.add_argument("--db", default=str(ROOT / "warehouse" / "retail.db"))
    ap.add_argument("--no-dense", action="store_true", help="Skip dense embeddings (BM25 only)")
    a = ap.parse_args()
    build_kb(a.db, use_dense=not a.no_dense)


if __name__ == "__main__":
    main()
