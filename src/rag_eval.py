"""
Retrieval + routing evaluation for the retail RAG assistant
==========================================================

Builds a labelled evaluation set automatically from the warehouse:
  * entity questions  - series / store / product / category questions in several phrasings
                         (gold = the matching profile document)
  * concept questions - hand-written business questions with gold knowledge documents
                         (playbooks, report sections, recommendations, model cards)

For each retrieval mode it reports hit@1, hit@3, hit@5 and MRR:
  bm25 | dense | hybrid (BM25 + dense, reciprocal-rank fusion) | hybrid + entity boost/filter

It also checks the query router (intent accuracy) on a labelled set of questions.

Run:  python src/rag_eval.py
Outputs: outputs/rag_eval/{retrieval_metrics.csv, retrieval_by_type.csv, per_question.csv,
                           intent_eval.csv, rag_eval_summary.json, figures/rag_retrieval_eval.png}
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_assistant import DB, HybridRetriever, parse_query  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rag_eval"

CONCEPT_QUESTIONS = [
    ("How should I calculate safety stock?", {"playbook:safety_stock", "recommendation:2"}),
    ("How much buffer stock do we need to hit a 98% fill rate?", {"playbook:safety_stock", "recommendation:2", "report:inventory_value"}),
    ("Can I trust the Demand Forecast column in the dataset?", {"recommendation:4", "data_dictionary:inventory_and_demand_fields"}),
    ("Is the vendor demand forecast leaking the answer?", {"recommendation:4", "data_dictionary:inventory_and_demand_fields"}),
    ("Do promotions and discounts actually increase sales?", {"report:drivers", "playbook:promotions", "recommendation:5"}),
    ("Does weather or seasonality affect demand?", {"report:drivers"}),
    ("What does WAPE mean?", {"playbook:metrics_glossary"}),
    ("What is the difference between AUC and fill rate?", {"playbook:metrics_glossary"}),
    ("How accurate is the demand forecasting model?", {"report:demand_accuracy", "model_card:demand_lgbm_v1", "recommendation:3"}),
    ("Which forecasting model should we use in production?", {"recommendation:3", "model_card:demand_lgbm_v1", "report:demand_accuracy"}),
    ("How does the sell-signal model work and what features does it use?", {"model_card:sell_signal_lgbm_v1", "report:sell_signal_results"}),
    ("How good is the HOT / COLD prediction?", {"report:sell_signal_results", "model_card:sell_signal_lgbm_v1", "playbook:sell_signal"}),
    ("What should a buyer do when a product is flagged COLD?", {"playbook:sell_signal", "recommendation:sell_signal"}),
    ("How much money does the inventory policy save?", {"report:inventory_value", "recommendation:1", "report:sell_signal_results"}),
    ("What columns are in the dataset?", {"data_dictionary:identifiers", "data_dictionary:inventory_and_demand_fields",
                                          "data_dictionary:price_and_promotion_fields", "data_dictionary:context_fields"}),
    ("Which tables exist in the warehouse?", {"data_dictionary:warehouse_tables"}),
    ("What is the chain-level outlook for purchasing?", {"recommendation:6"}),
    ("Give me an overview of the dataset", {"report:overview"}),
]

INTENT_QUESTIONS = [
    ("Will S003_P0001 sell next week?", "series_status"),
    ("How is store 2 product 7 doing?", "series_status"),
    ("Should I order more of P0005 in store S001?", "series_status"),
    ("Which products will sell best next week?", "ranking_hot"),
    ("Top 3 hot products in S005", "ranking_hot"),
    ("What should I stock up on in Electronics?", "ranking_hot"),
    ("Which Toys products are slowest?", "ranking_cold"),
    ("List the products that won't sell in store 4", "ranking_cold"),
    ("Which items are overstocked or weak right now?", "ranking_cold"),
    ("How is store S002 performing?", "entity_status"),
    ("Tell me about product P0012", "entity_status"),
    ("Groceries category summary", "entity_status"),
    ("Do promotions increase sales?", "knowledge"),
    ("What is safety stock?", "knowledge"),
    ("How accurate is the forecast?", "knowledge"),
    ("Can I trust the Demand Forecast column?", "knowledge"),
]


def entity_questions(con: sqlite3.Connection, seed: int = 7) -> list[tuple[str, set, str]]:
    rnd = random.Random(seed)
    series = pd.read_sql("SELECT DISTINCT store_id, product_id FROM fact_daily_store_product", con)
    picks = series.sample(12, random_state=seed)
    forms = ["Will {s}_{p} sell next week?", "How is product {p} doing in store {s}?",
             "Should I buy more {p} for {s}?", "store {sn} product {pn} outlook"]
    qs = []
    for i, r in enumerate(picks.itertuples()):
        f = forms[i % len(forms)]
        q = f.format(s=r.store_id, p=r.product_id, sn=int(r.store_id[1:]), pn=int(r.product_id[1:]))
        qs.append((q, {f"series:{r.store_id}_{r.product_id}"}, "series"))
    for s in sorted(series["store_id"].unique()):
        q = rnd.choice(["How is store {s} performing?", "Summary of {s}", "What is the revenue of store {s}?"]).format(s=s)
        qs.append((q, {f"store:{s}"}, "store"))
    for p in sorted(series["product_id"].unique())[::2]:
        q = rnd.choice(["Tell me about product {p}", "How does {p} sell across stores?", "{p} stock-out rate"]).format(p=p)
        qs.append((q, {f"product:{p}"}, "product"))
    for c in pd.read_sql("SELECT DISTINCT primary_category AS c FROM dim_product", con)["c"]:
        q = rnd.choice(["How is the {c} category doing?", "{c} category summary", "Revenue of {c}"]).format(c=c)
        qs.append((q, {f"category:{c}"}, "category"))
    return qs


MODES = {"bm25": dict(mode="bm25", entity_boost=False), "dense": dict(mode="dense", entity_boost=False),
         "hybrid": dict(mode="hybrid", entity_boost=False), "hybrid+entity": dict(mode="hybrid", entity_boost=True)}


def evaluate(db_path: Path = DB, k: int = 5) -> dict:
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
    con = sqlite3.connect(db_path)
    retr = HybridRetriever(con)
    evalset = entity_questions(con) + [(q, g, "concept") for q, g in CONCEPT_QUESTIONS]

    rows = []
    for q, gold, qtype in evalset:
        pq = parse_query(q)
        for name, kw in MODES.items():
            hits = [h["doc_id"] for h in retr.search(q, k=k, pq=pq, **kw)]
            rank = next((i + 1 for i, d in enumerate(hits) if d in gold), None)
            rows.append({"question": q, "type": qtype, "mode": name, "gold": "|".join(sorted(gold)),
                         "top1": hits[0], "rank": rank, "hit@1": rank == 1, "hit@3": bool(rank and rank <= 3),
                         "hit@5": bool(rank and rank <= 5), "rr": 1 / rank if rank else 0.0})
    per = pd.DataFrame(rows)
    agg = {"hit@1": "mean", "hit@3": "mean", "hit@5": "mean", "rr": "mean"}
    metrics = per.groupby("mode", sort=False).agg(agg).rename(columns={"rr": "MRR"}).round(3)
    by_type = per.groupby(["type", "mode"], sort=False).agg(agg).rename(columns={"rr": "MRR"}).round(3)

    intents = pd.DataFrame([{"question": q, "expected": e, "predicted": parse_query(q).intent} for q, e in INTENT_QUESTIONS])
    intents["correct"] = intents["expected"] == intents["predicted"]

    per.to_csv(OUT / "per_question.csv", index=False)
    metrics.to_csv(OUT / "retrieval_metrics.csv")
    by_type.to_csv(OUT / "retrieval_by_type.csv")
    intents.to_csv(OUT / "intent_eval.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    m = metrics[["hit@1", "hit@3", "MRR"]]
    m.plot.bar(ax=ax, rot=0, color=["#1f4e79", "#5b9bd5", "#a5a5a5"], width=0.75)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8, padding=1)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score"); ax.set_xlabel("")
    ax.set_title(f"RAG retrieval quality ({per['question'].nunique()} labelled questions)")
    ax.legend(loc="upper left", ncol=3, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "rag_retrieval_eval.png"); plt.close(fig)

    summary = {"n_questions": int(per["question"].nunique()),
               "n_by_type": per.drop_duplicates("question")["type"].value_counts().to_dict(),
               "retrieval": metrics.to_dict(orient="index"),
               "intent_accuracy": float(intents["correct"].mean()), "n_intent_questions": len(intents),
               "intent_errors": intents.loc[~intents["correct"]].to_dict(orient="records")}
    (OUT / "rag_eval_summary.json").write_text(json.dumps(summary, indent=2))
    con.close()
    return summary


if __name__ == "__main__":
    s = evaluate()
    print(pd.DataFrame(s["retrieval"]).T.to_string())
    print(f"Intent accuracy: {s['intent_accuracy']:.0%} on {s['n_intent_questions']} questions; errors: {s['intent_errors']}")
    print(pd.read_csv(OUT / "retrieval_by_type.csv").to_string(index=False))
