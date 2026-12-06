"""
Retail RAG assistant - hybrid retrieval + SQL tools + grounded generation.

Pipeline for every question
  1. Parse entities (store S00x, product P00xx, category, top-N) and detect intent
  2. Structured tool: exact numbers from the warehouse (live sell signals, KPIs) when the intent needs them
  3. Hybrid retrieval over kb_chunks: BM25 + dense embeddings fused with Reciprocal Rank Fusion,
     boosted by entity metadata (store / product / category)
  4. Generation
       - LLM mode: any OpenAI-compatible endpoint (set RAG_LLM_API_KEY or OPENAI_API_KEY, optional
         RAG_LLM_BASE_URL and RAG_LLM_MODEL). The prompt contains only retrieved passages + SQL facts,
         and the model must cite sources.
       - Extractive mode (default, offline): templated answer from SQL facts + the most relevant
         retrieved sentences, with citations.
  5. Log question, retrieved chunks, answer and latency to rag_query_log

Usage
  python src/rag_assistant.py "Which products should I order more of next week in store S003?"
  python src/rag_assistant.py -i        # interactive chat
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "warehouse" / "retail.db"
CATEGORIES = ["Groceries", "Toys", "Electronics", "Furniture", "Clothing"]

HOT_WORDS = r"\b(order more|buy more|best|top|hot\w*|will sell|sells? well|selling well|highest|strong\w*|stock up|fast\w*)\b"
COLD_WORDS = (r"\b(slow\w*|cold\w*|order less|buy less|won'?t sell|not sell\w*|not going to sell|aren'?t going to sell|"
              r"least likely|overstock\w*|worst|weak\w*|lowest|clear\w*|badly|poor\w*|underperform\w*|hurting)\b")
# questions about other metrics (not the sell signal) must not be routed to the HOT/COLD ranking tool
METRIC_WORDS = r"\b(stock-?outs?|accuracy|error|wape|mae|bias|revenue|margin|price|discount\w*|inventory|forecast\w*)\b"
RANK_CUE = r"\b(which|what|top|list|show|rank\w*|products|items|skus?)\b"
STOP = set("the a an of in on for to and or is are was were be will what which how why when does do did i we my our "
           "it this that with at by from me you should can could next week".split())


# --------------------------------------------------------------------------------------
# Query understanding
# --------------------------------------------------------------------------------------
@dataclass
class Query:
    text: str
    stores: list = field(default_factory=list)
    products: list = field(default_factory=list)
    categories: list = field(default_factory=list)
    top_n: int = 5
    intent: str = "knowledge"


def parse_query(q: str) -> Query:
    t = q.lower()
    # "S003" / "store 3" (not "what's 3": the id letter must not follow a letter, digit or apostrophe)
    stores = sorted({f"S{int(a or b):03d}" for a, b in
                     re.findall(r"(?<![a-z0-9'\u2019])s0*(\d{1,3})(?![0-9])|\bstore[\s#-]*0*(\d{1,3})(?![0-9])", t)})
    products = sorted({f"P{int(a or b):04d}" for a, b in
                       re.findall(r"(?<![a-z0-9'\u2019])p0*(\d{1,4})(?![0-9])|\bproduct[\s#-]*0*(\d{1,4})(?![0-9])", t)})
    cats = [c for c in CATEGORIES if re.search(rf"\b{c.lower()}\b", t)]
    m = re.search(r"\btop\s+(\d+)\b", t)
    top_n = min(max(int(m.group(1)), 1), 100) if m else 5   # clamp: avoids SQLite overflow / empty LIMIT 0
    pq = Query(q, stores, products, cats, top_n)
    if stores and products:
        pq.intent = "series_status"
    elif re.search(METRIC_WORDS, t) and not (stores or products or cats):
        pq.intent = "knowledge"
    elif re.search(RANK_CUE, t) and re.search(COLD_WORDS, t):
        pq.intent = "ranking_cold"
    elif re.search(RANK_CUE, t) and re.search(HOT_WORDS, t):
        pq.intent = "ranking_hot"
    elif stores or products or cats:
        pq.intent = "entity_status"
    return pq


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    out = []
    for tk in toks:
        if tk in STOP:
            continue
        out.append(tk)
        if "_" in tk:
            out.extend(tk.split("_"))
    return out


class HybridRetriever:
    def __init__(self, con: sqlite3.Connection):
        from rank_bm25 import BM25Okapi
        self.chunks = pd.read_sql("""SELECT c.chunk_id, c.doc_id, c.text, c.store_id, c.product_id, c.category,
                                            d.title, d.doc_type FROM kb_chunks c JOIN kb_documents d USING (doc_id)
                                     ORDER BY c.chunk_id""", con)
        if self.chunks.empty:
            raise RuntimeError("Knowledge base is empty - run src/rag_kb.py first")
        self.bm25 = BM25Okapi([tokenize(t) for t in self.chunks["text"]])
        emb = pd.read_sql("SELECT chunk_id, model, dim, vector FROM kb_embeddings", con)
        self.E, self.embedder = None, None
        if len(emb) == len(self.chunks):
            emb = emb.set_index("chunk_id").loc[self.chunks["chunk_id"]]
            self.E = np.vstack([np.frombuffer(v, dtype=np.float32) for v in emb["vector"]])
            self.embed_model = emb["model"].iloc[0]

    def _dense_scores(self, q: str) -> np.ndarray | None:
        if self.E is None:
            return None
        if self.embedder is None:
            from rag_kb import Embedder
            self.embedder = Embedder(self.embed_model)
            if not self.embedder.available:
                self.E = None
                return None
        return self.E @ self.embedder.embed([q], query=True)[0]

    def search(self, q: str, k: int = 5, pq: Query | None = None, mode: str = "hybrid",
               entity_boost: bool = True, rrf_k: int = 60) -> list[dict]:
        n = len(self.chunks)
        fused = np.zeros(n)
        if mode in ("hybrid", "bm25"):
            s = self.bm25.get_scores(tokenize(q))
            fused += 1.0 / (rrf_k + np.argsort(np.argsort(-s)) + 1)
        if mode in ("hybrid", "dense"):
            s = self._dense_scores(q)
            if s is not None:
                fused += 1.0 / (rrf_k + np.argsort(np.argsort(-s)) + 1)
        if entity_boost and pq is not None:
            c = self.chunks
            bonus = 1.0 / (rrf_k + 1)
            if pq.stores and pq.products:
                ids = {f"series:{s}_{p}" for s in pq.stores for p in pq.products}
                fused += 3 * bonus * c["doc_id"].isin(ids).values
            for s_ in pq.stores:
                fused += bonus * (c["doc_id"] == f"store:{s_}").values
            for p_ in pq.products:
                fused += bonus * (c["doc_id"] == f"product:{p_}").values
            for ct in pq.categories:
                fused += bonus * (c["doc_id"] == f"category:{ct}").values
        if entity_boost and pq is not None:
            # metadata filter: drop profiles of *other* stores / products / categories the user did not ask about
            c = self.chunks
            bad = np.zeros(n, dtype=bool)
            if pq.stores:
                bad |= (c["store_id"].notna() & ~c["store_id"].isin(pq.stores)).values
            if pq.products:
                bad |= (c["product_id"].notna() & ~c["product_id"].isin(pq.products)).values
            if pq.categories:
                prof = c["doc_type"].isin(["series_profile", "product_profile", "category_profile"])
                bad |= (prof & c["category"].notna() & ~c["category"].isin(pq.categories)).values
            fused[bad] = -1.0
        top = np.argsort(-fused)[:k]
        return [{**self.chunks.iloc[i][["chunk_id", "doc_id", "title", "doc_type", "text"]].to_dict(),
                 "score": float(fused[i])} for i in top]


# --------------------------------------------------------------------------------------
# Structured tools (SQL)
# --------------------------------------------------------------------------------------
def tool_rank_signals(con, pq: Query, hot: bool) -> pd.DataFrame:
    where, args = ["1=1"], []
    if pq.stores:
        where.append(f"store_id IN ({','.join('?' * len(pq.stores))})"); args += pq.stores
    if pq.products:
        where.append(f"product_id IN ({','.join('?' * len(pq.products))})"); args += pq.products
    if pq.categories:
        where.append(f"category IN ({','.join('?' * len(pq.categories))})"); args += pq.categories
    order = "DESC" if hot else "ASC"
    return pd.read_sql(f"""SELECT store_id, product_id, category, signal, ROUND(prob_beat_run_rate, 3) AS probability,
                                  ROUND(run_rate_units) AS run_rate_7d, ROUND(recommended_units) AS recommended_7d,
                                  recommended_action
                           FROM v_latest_sell_signals WHERE {' AND '.join(where)}
                           ORDER BY prob_beat_run_rate {order} LIMIT ?""", con, params=args + [pq.top_n])


def tool_series_status(con, store: str, product: str) -> dict | None:
    r = pd.read_sql("""SELECT s.*, k.avg_daily_units, k.avg_inventory, k.stockout_rate, k.revenue
                       FROM v_latest_sell_signals s JOIN v_series_kpis k USING (store_id, product_id)
                       WHERE s.store_id = ? AND s.product_id = ?""", con, params=[store, product])
    return None if r.empty else r.iloc[0].to_dict()


def as_of_date(con) -> str:
    v = con.execute("SELECT MAX(as_of_date_key) FROM v_latest_sell_signals").fetchone()[0]
    return str(pd.to_datetime(str(v)).date()) if v else "n/a"


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a retail inventory analyst assistant. Answer ONLY from the CONTEXT passages and FACTS
provided. Cite passages inline as [n]. If the context does not contain the answer, say so. Be concise and give a
concrete recommendation when the user asks what to do. Do not invent numbers."""


def llm_config() -> dict | None:
    key = os.getenv("RAG_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    return {"key": key, "base": os.getenv("RAG_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            "model": os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")}


def generate_llm(cfg: dict, question: str, facts: str, passages: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, 1))
    body = {"model": cfg["model"], "temperature": 0.1, "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"FACTS (from SQL):\n{facts or 'none'}\n\nCONTEXT:\n{ctx}\n\nQUESTION: {question}"}]}
    req = urllib.request.Request(f"{cfg['base']}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def _best_sentences(question: str, passages: list[dict], n: int = 3) -> list[tuple[str, int]]:
    qt = set(tokenize(question))
    cands = []
    for rank, p in enumerate(passages):
        body = p["text"].split(". ", 1)[-1] if p["text"].startswith(p["title"]) else p["text"]
        for s in re.split(r"(?<=[.!?])\s+", body):
            st = set(tokenize(s))
            if len(st) < 4 or re.match(r"^Series \S+: product \S+ \(mostly", s):
                continue
            score = len(qt & st) / (len(qt) ** 0.5 + 1e-9) + 0.6 / (rank + 1)
            cands.append((score, s.strip(), rank + 1))
    cands.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for _, s, r in cands:
        if s not in seen:
            out.append((s, r)); seen.add(s)
        if len(out) == n:
            break
    return out


def generate_extractive(pq: Query, facts_df: pd.DataFrame | None, series: dict | None, passages: list[dict],
                        as_of: str) -> str:
    lines = []
    if pq.intent == "series_status" and series:
        s = series
        lines.append(f"**{s['store_id']} / {s['product_id']}** (as of {as_of}, next 7 days): signal **{s['signal']}**, "
                     f"{s['prob_beat_run_rate']:.0%} probability that sales beat the run-rate of {s['run_rate_units']:,.0f} units. "
                     f"Recommended 7-day buy: **{s['recommended_units']:,.0f} units** - {s['recommended_action'].lower()}. "
                     f"History: {s['avg_daily_units']:.1f} units/day, average inventory {s['avg_inventory']:.0f}, "
                     f"stock-out rate {s['stockout_rate']:.2%}.")
    elif pq.intent in ("ranking_hot", "ranking_cold") and facts_df is not None and not facts_df.empty:
        scope = " / ".join(pq.stores + pq.categories + pq.products) or "all stores"
        word = "most likely to beat" if pq.intent == "ranking_hot" else "least likely to reach"
        lines.append(f"Products {word} their 7-day run-rate ({scope}, as of {as_of}):")
        for r in facts_df.itertuples():
            lines.append(f"- {r.store_id} {r.product_id} ({r.category}): {r.signal}, p = {r.probability:.0%}, "
                         f"run-rate {r.run_rate_7d:,.0f} -> buy {r.recommended_7d:,.0f} units")
    sents = _best_sentences(pq.text, passages, n=3 if lines else 4)
    if sents:
        lines.append("" if lines else "From the knowledge base:")
        if lines[-1] == "":
            lines[-1] = "Context:"
        lines += [f"- {s} [{r}]" for s, r in sents]
    lines.append("\nSources: " + "; ".join(f"[{i}] {p['title']}" for i, p in enumerate(passages, 1)))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Assistant
# --------------------------------------------------------------------------------------
class RetailAssistant:
    def __init__(self, db_path: str | Path = DB, k: int = 5, use_llm: bool = True):
        self.con = sqlite3.connect(db_path)
        self.retriever = HybridRetriever(self.con)
        self.k = k
        self.llm = llm_config() if use_llm else None
        self.known = {"stores": [r[0] for r in self.con.execute("SELECT store_id FROM dim_store ORDER BY 1")],
                      "products": [r[0] for r in self.con.execute("SELECT product_id FROM dim_product ORDER BY 1")]}

    def _unknown_entities(self, pq: Query) -> list[str]:
        bad = [s for s in pq.stores if s not in self.known["stores"]] + \
              [p for p in pq.products if p not in self.known["products"]]
        if pq.intent == "series_status" and not bad and not self.con.execute(
                "SELECT 1 FROM v_latest_sell_signals WHERE store_id=? AND product_id=?",
                (pq.stores[0], pq.products[0])).fetchone():
            bad.append(f"{pq.stores[0]}/{pq.products[0]}")
        return bad

    def ask(self, question: str, log: bool = True) -> dict:
        t0 = time.time()
        pq = parse_query(question)
        unknown = self._unknown_entities(pq)
        if unknown:
            ms = int((time.time() - t0) * 1000)
            return {"question": question, "intent": pq.intent, "passages": [], "facts": None, "series": None,
                    "generator": "validation", "latency_ms": ms,
                    "answer": "No data for " + ", ".join(unknown) + ". Known stores: "
                              + ", ".join(self.known["stores"]) + "; products: " + self.known["products"][0] + " to "
                              + self.known["products"][-1] + "."}
        facts_df, series = None, None
        if pq.intent == "series_status":
            series = tool_series_status(self.con, pq.stores[0], pq.products[0])
        elif pq.intent in ("ranking_hot", "ranking_cold"):
            facts_df = tool_rank_signals(self.con, pq, hot=pq.intent == "ranking_hot")
        passages = self.retriever.search(question, k=self.k, pq=pq)
        as_of = as_of_date(self.con)
        generator = "extractive"
        if self.llm:
            facts = (json.dumps(series, default=str) if series else
                     (facts_df.to_csv(index=False) if facts_df is not None else ""))
            try:
                answer = generate_llm(self.llm, question, facts, passages)
                answer += "\n\nSources: " + "; ".join(f"[{i}] {p['title']}" for i, p in enumerate(passages, 1))
                generator = self.llm["model"]
            except Exception as e:  # fall back gracefully
                answer = generate_extractive(pq, facts_df, series, passages, as_of) + f"\n(LLM unavailable: {e})"
        else:
            answer = generate_extractive(pq, facts_df, series, passages, as_of)
        ms = int((time.time() - t0) * 1000)
        if log:
            self.con.execute(
                "INSERT INTO rag_query_log (asked_at, question, intent, entities_json, retrieved_json, answer, generator, latency_ms) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, pq.intent,
                 json.dumps({"stores": pq.stores, "products": pq.products, "categories": pq.categories}),
                 json.dumps([{"chunk_id": p["chunk_id"], "score": round(p["score"], 5)} for p in passages]),
                 answer, generator, ms))
            self.con.commit()
        return {"question": question, "intent": pq.intent, "answer": answer, "passages": passages,
                "facts": facts_df, "series": series, "generator": generator, "latency_ms": ms}


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the retail RAG assistant")
    ap.add_argument("question", nargs="*")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--show-context", action="store_true")
    a = ap.parse_args()
    bot = RetailAssistant(a.db, use_llm=not a.no_llm)

    def answer(q):
        r = bot.ask(q)
        print(f"\n[{r['intent']} | {r['generator']} | {r['latency_ms']} ms]\n{r['answer']}\n")
        if a.show_context:
            for p in r["passages"]:
                print(f"  - {p['chunk_id']} ({p['score']:.4f})")

    if a.interactive:
        print("Retail assistant - type a question, or 'exit'.")
        while True:
            q = input("> ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            answer(q)
    else:
        answer(" ".join(a.question) or "Which products should I order more of next week?")


if __name__ == "__main__":
    main()
