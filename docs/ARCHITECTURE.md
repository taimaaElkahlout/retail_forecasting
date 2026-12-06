# Architecture: Data Schema, Sell-Signal Model and RAG Assistant

This extends the demand-forecasting project with three layers:

1. **Data schema**: a star-schema warehouse (`schema/schema.sql` for SQLite, `schema/schema_postgres.sql` for Postgres + pgvector) that stores the raw facts, every model's predictions, and the RAG knowledge base in one database.
2. **AI model**: a classifier that predicts, for every store-product each week, whether the product will sell above its normal level. It outputs a calibrated probability, a HOT / NORMAL / COLD signal and a recommended buy quantity.
3. **RAG assistant**: answers questions in plain English. It combines SQL tools (live numbers) with hybrid retrieval over a knowledge base (reports, playbooks, model cards, entity profiles). An LLM is optional.

---

## 1. Why not a plain "will it sell or not?" model

The literal question doesn't make a useful target on this dataset:

| Candidate target | Problem |
|---|---|
| "Will it sell at all (units > 0)?" | Only **0.5%** of store-product-days have zero sales. A model that always says "yes" is 99.5% accurate and has no value. |
| "Will it sell more than X units?" (fixed threshold) | Mostly measures how big the product is. Signal beyond that is weak (AUC about 0.52). |
| **"Will next-7-day sales beat this product's run-rate?"** (chosen) | Balanced (48.5% positive). It is relative to each product's own level and maps directly to a buying decision: buy more, buy normal, or buy less. |

**Target:** `label = 1 if units(next 7 days) >= 7 x mean(units, trailing 28 days)`

**Output:** `p = P(beat run-rate)`, then a signal and a buy quantity:

- `HOT` if p >= 0.60, `COLD` if p <= 0.40, otherwise `NORMAL`
- `recommended_units = run_rate x (m + k x (p - 0.5))`, with `m = 1.2` and `k = 0.9` tuned on the calibration window to minimise shortage + overstock cost

---

## 2. Data schema

```mermaid
erDiagram
    dim_date ||--o{ fact_daily_store_product : date_key
    dim_store ||--o{ fact_daily_store_product : store_id
    dim_product ||--o{ fact_daily_store_product : product_id
    ml_model_registry ||--o{ ml_demand_forecasts : model_id
    ml_model_registry ||--o{ ml_sell_predictions : model_id
    dim_store ||--o{ ml_sell_predictions : store_id
    dim_product ||--o{ ml_sell_predictions : product_id
    kb_documents ||--o{ kb_chunks : doc_id
    kb_chunks ||--|| kb_embeddings : chunk_id

    dim_date { int date_key PK  text date  int year  int month  int week_of_year  int day_of_week  int is_weekend }
    dim_store { text store_id PK  text store_name  text primary_region }
    dim_product { text product_id PK  text product_name  text primary_category  real avg_list_price }
    fact_daily_store_product { int date_key PK  text store_id PK  text product_id PK  text category  text region  text weather  text season  int holiday_promo  int inventory_level  int units_sold  int units_ordered  real vendor_demand_forecast  real price  real discount_pct  real competitor_price  real effective_price  real revenue  int stockout_flag }
    ml_model_registry { text model_id PK  text task  text version  text metrics_json  text features_json  text artifact_path  int is_champion }
    ml_demand_forecasts { text model_id PK  int date_key PK  text store_id PK  text product_id PK  real forecast_units  real actual_units }
    ml_sell_predictions { text model_id PK  int as_of_date_key PK  text store_id PK  text product_id PK  real run_rate_units  real prob_beat_run_rate  text signal  real recommended_units  int actual_label  int is_live }
    kb_documents { text doc_id PK  text doc_type  text title  text source  text entity_type  text entity_id }
    kb_chunks { text chunk_id PK  text doc_id FK  text text  text store_id  text product_id  text category }
    kb_embeddings { text chunk_id PK  text model  int dim  blob vector }
    rag_query_log { int query_id PK  text question  text intent  text retrieved_json  text answer  text generator  int latency_ms  int feedback }
```

| Layer | Tables / views | Purpose |
|---|---|---|
| Dimensions | `dim_date`, `dim_store`, `dim_product` | Conformed keys for filters and joins |
| Fact | `fact_daily_store_product` (grain: date x store x product, 73,100 rows) | Cleaned source data plus derived fields (effective price, revenue, stock-out) |
| ML | `ml_model_registry`, `ml_demand_forecasts`, `ml_sell_predictions` | Every model version, its metrics, and all back-test and live predictions. Actuals are filled in later, so model monitoring is a SQL query. |
| RAG | `kb_documents`, `kb_chunks`, `kb_embeddings`, `rag_query_log` | Knowledge base with entity metadata for filtering, vectors, and a query/feedback log for evaluation |
| Views | `v_series_kpis`, `v_category_weekly`, `v_latest_sell_signals` | Ready-made aggregates used by the assistant's SQL tools |

**Postgres version** (`schema/schema_postgres.sql`): monthly-partitioned fact table, JSONB metrics, `VECTOR(384)` with an HNSW index (pgvector), a `tsvector` GIN index for keyword search, and an example hybrid reciprocal-rank-fusion query that runs entirely in SQL.

---

## 3. Data, ML and RAG flow

```mermaid
flowchart LR
    A[Kaggle CSV] --> B[retail_pipeline.py<br/>clean, EDA, demand forecast, PDF]
    B --> C[warehouse.py<br/>star schema + demand forecasts]
    A --> D[sell_model.py<br/>LightGBM + Platt calibration]
    C --> D
    D -->|ml_sell_predictions<br/>back-test + live| C
    C --> E[rag_kb.py<br/>153 docs: reports, playbooks,<br/>model cards, entity profiles<br/>+ bge-small embeddings]
    E --> C
    U[User question] --> F[rag_assistant.py]
    F -->|1 parse intent + entities| F
    F -->|2 SQL tools| C
    F -->|3 hybrid retrieval<br/>BM25 + dense, RRF, entity filter| C
    F -->|4 answer| G{LLM key set?}
    G -->|yes| H[LLM answer grounded on facts + passages, cited]
    G -->|no| I[Extractive answer with citations]
    F --> L[rag_query_log]
```

### Assistant pipeline

1. **Query understanding** (`parse_query`). Extracts stores (`S003`, `store 3`), products (`P0001`, `product 1`, `S003_P0001`), categories and `top N`, then routes the question to one of five intents: `series_status`, `ranking_hot`, `ranking_cold`, `entity_status` or `knowledge`.
2. **SQL tools**. `tool_series_status` and `tool_rank_signals` read the live signals and KPIs, so numbers always come from the database and are never made up.
3. **Hybrid retrieval**. BM25 and dense cosine similarity (`BAAI/bge-small-en-v1.5`, 384-dim) are combined with reciprocal-rank fusion (k = 60). Documents for the entities you name get a boost, and profiles of other stores, products or categories are filtered out.
4. **Generation**. With an API key, an OpenAI-compatible LLM writes the answer from the SQL facts and passages and cites them `[n]`. Without a key, a deterministic extractive answer is used. Both paths are logged.

---

## 4. Results

### Sell-signal model (test 2023-09-28 to 2023-12-26, 9,000 decisions, base rate 48.5%)

| Model | ROC-AUC | PR-AUC | Brier | Top-decile precision |
|---|---|---|---|---|
| **LightGBM + Platt calibration** | **0.686** | **0.669** | **0.223** | **78% (1.62x lift)** |
| Logistic regression | 0.606 | 0.588 | 0.241 | 68% |
| Momentum rule (7-day vs 28-day z-score) | 0.505 | - | - | - |

| Signal | Decisions | Actually beat run-rate |
|---|---|---|
| HOT | 1,862 | 71% |
| NORMAL | 3,999 | 52% |
| COLD | 3,139 | 31% |

**Business value (13 weekly buy decisions x 100 series; shortage cost = lost margin, overstock cost = holding + markdown):**

| Buying policy | Cost | Fill rate | vs tuned buffer |
|---|---|---|---|
| Run-rate x 1.00 (naive) | $3.37M | 86.6% | +13.7% |
| Run-rate x 1.14 (best fixed buffer) | $2.96M | 91.9% | baseline |
| **Sell-signal adjusted** | **$2.63M** | **93.5%** | **-11.4% (about $339K saved)** |

Main drivers: `roll_mean_28`, `product_id`, `dayofyear` and `run_rate`. The model mostly learns mean reversion: when a product's last 28 days were above its own long-run level, next week tends to fall back, and the reverse. Simple momentum rules miss this (AUC 0.51), **but a single feature, `-roll_mean_28`, reaches AUC 0.707, higher than the LightGBM model (0.686)**. See "Reality check" below.

### RAG retrieval (50 labelled questions: 32 entity questions plus 18 concept questions)

| Mode | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25 only | 0.42 | 0.62 | 0.52 |
| Dense only | 0.62 | 0.88 | 0.74 |
| Hybrid (RRF) | 0.58 | 0.74 | 0.66 |
| **Hybrid + entity boost/filter** | **0.92** | **1.00** | **0.95** |

The query router picks the right intent on all 16 labelled routing questions. Caveats: those 16 questions were written while building the router (a development set, not a held-out one), and 32 of the 50 retrieval questions name the entity ID directly, so "hybrid + entity" mostly measures a metadata lookup. On the 18 concept questions, dense search (hit@1 0.78) matches hybrid and beats BM25 (0.61). Lesson: on this data, entity-aware metadata filtering matters far more than the choice of retriever. Plain BM25 and dense search both confuse `S003_P0001` with the 99 other near-identical series profiles. On concept questions, dense search and hybrid score about the same (hit@3 = 1.00 for both).

---

## 5. Plugging in an LLM (optional)

The assistant calls any OpenAI-compatible `/chat/completions` endpoint using only the Python standard library:

```bash
export RAG_LLM_API_KEY=sk-...                  # or OPENAI_API_KEY
export RAG_LLM_BASE_URL=https://api.openai.com/v1   # or Azure / Groq / Together / local Ollama (http://localhost:11434/v1)
export RAG_LLM_MODEL=gpt-4o-mini               # default
python src/rag_assistant.py -i
```

The prompt tells the model to answer only from the supplied SQL facts and passages, cite them as `[n]`, and say when information is missing. If the call fails, the assistant falls back to the extractive answer.

## 6. Production notes

- **Weekly cycle**: append new facts, then run `sell_model.py` (refit + score) and `rag_kb.py` (refresh profiles). Actuals land in `ml_sell_predictions` a week later, so hit rates by signal give drift monitoring.
- **Scaling**: move to `schema_postgres.sql`. Keep the same tables and swap NumPy cosine for a pgvector HNSW index, and BM25 for `ts_rank` or ParadeDB.
- **Feedback**: `rag_query_log.feedback` (+1 / -1) can grow the evaluation set over time.

## 7. Reality check: what the data actually contains

`python src/diagnostics.py` (seconds, no LightGBM needed) shows that this Kaggle dataset is close to independent random noise around one constant level, so no model can show a real forecasting gain on it:

| Finding | Evidence |
|---|---|
| Daily sales have no memory or weekly pattern | lag-1 autocorrelation -0.002, lag-7 0.000, day-of-week means within 2 units of 136 |
| All series are the same | sd of the 100 series means 4.60 vs 4.03 expected from sampling noise alone |
| Category / region / season are random labels | every product carries all 5 categories (modal share 0.21, chance 0.20); season ignores the calendar |
| LightGBM equals a constant | hold-out WAPE: LightGBM 64.63, constant training mean 64.58, constant median 62.86, 28-day moving average 65.44 |
| Sell-signal AUC is a mean-reversion artifact | one feature (`-roll_mean_28`) 0.707 vs LightGBM 0.686; on simulated pure-noise demand the same rule reaches 0.706 (`diagnostics.py`) |
| Chain-level Holt-Winters adds nothing | WAPE 5.92 vs 5.86 for a flat 28-day mean (series noise averages out) |

Consequences for how the results should be read:

- The pipeline, schema, leakage controls, simulator and RAG assistant are the deliverable; the *model scores* are not evidence of forecasting skill. Re-run the comparison against the constant and moving-average baselines on real data.
- The 13% inventory saving is versus a naive t-1 forecast, which carries all the noise. Against the recorded inventory the same 98% fill-rate policy needs **27% more** stock, and the safety factor `z` is tuned on the test window itself (an oracle), so the figures are optimistic bounds.
- The sell-signal "edge" is regression to the mean in a stationary random series. The weekly cost saving (-11.4%) is real in the simulation but would not be expected to transfer to real demand with trends.
- Category-level outputs (category summaries, "Electronics products" queries) describe random labels.
