-- =====================================================================================
-- Retail Intelligence Warehouse - SQLite schema
-- (PostgreSQL + pgvector version: schema/schema_postgres.sql)
--
-- Layers
--   1. Core star schema      dim_date, dim_store, dim_product, fact_daily_store_product
--   2. ML layer              ml_model_registry, ml_demand_forecasts, ml_sell_predictions
--   3. RAG knowledge layer   kb_documents, kb_chunks, kb_embeddings, rag_query_log
--   4. Analytical views      v_series_kpis, v_category_weekly, v_latest_sell_signals
-- =====================================================================================
PRAGMA foreign_keys = ON;

-- -------------------------------------------------------------------------------------
-- 1. CORE STAR SCHEMA
-- -------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_date (
    date_key        INTEGER PRIMARY KEY,          -- yyyymmdd
    date            TEXT    NOT NULL UNIQUE,      -- ISO yyyy-mm-dd
    year            INTEGER NOT NULL,
    quarter         INTEGER NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    month           INTEGER NOT NULL CHECK (month BETWEEN 1 AND 12),
    month_name      TEXT    NOT NULL,
    week_of_year    INTEGER NOT NULL,
    day_of_month    INTEGER NOT NULL,
    day_of_week     INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),  -- 0 = Monday
    day_name        TEXT    NOT NULL,
    is_weekend      INTEGER NOT NULL CHECK (is_weekend IN (0, 1))
);

CREATE TABLE IF NOT EXISTS dim_store (
    store_id        TEXT PRIMARY KEY,             -- e.g. S001
    store_name      TEXT NOT NULL,
    primary_region  TEXT,                         -- most frequent region observed
    opened_date     TEXT,
    is_active       INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS dim_product (
    product_id        TEXT PRIMARY KEY,           -- e.g. P0001
    product_name      TEXT NOT NULL,
    primary_category  TEXT,                       -- most frequent category observed
    avg_list_price    REAL,
    is_active         INTEGER NOT NULL DEFAULT 1
);

-- Grain: one row per store x product x day
CREATE TABLE IF NOT EXISTS fact_daily_store_product (
    date_key                INTEGER NOT NULL REFERENCES dim_date(date_key),
    store_id                TEXT    NOT NULL REFERENCES dim_store(store_id),
    product_id              TEXT    NOT NULL REFERENCES dim_product(product_id),
    -- observed attributes (vary by day in the source data)
    category                TEXT    NOT NULL,
    region                  TEXT    NOT NULL,
    weather                 TEXT,
    season                  TEXT,
    holiday_promo           INTEGER NOT NULL DEFAULT 0 CHECK (holiday_promo IN (0, 1)),
    -- inventory & demand measures
    inventory_level         INTEGER NOT NULL CHECK (inventory_level >= 0),   -- start-of-day stock
    units_sold              INTEGER NOT NULL CHECK (units_sold >= 0),
    units_ordered           INTEGER NOT NULL CHECK (units_ordered >= 0),
    vendor_demand_forecast  REAL,                 -- source 'Demand Forecast' (leaky; reference only)
    -- price measures
    price                   REAL    NOT NULL CHECK (price >= 0),
    discount_pct            REAL    NOT NULL CHECK (discount_pct BETWEEN 0 AND 100),
    competitor_price        REAL,
    -- derived measures
    effective_price         REAL    NOT NULL,     -- price * (1 - discount)
    revenue                 REAL    NOT NULL,     -- units_sold * effective_price
    price_gap_pct           REAL,                 -- (price - competitor) / competitor * 100
    stockout_flag           INTEGER NOT NULL CHECK (stockout_flag IN (0, 1)),
    PRIMARY KEY (date_key, store_id, product_id)
);
CREATE INDEX IF NOT EXISTS ix_fact_series   ON fact_daily_store_product (store_id, product_id, date_key);
CREATE INDEX IF NOT EXISTS ix_fact_category ON fact_daily_store_product (category, date_key);

-- -------------------------------------------------------------------------------------
-- 2. ML LAYER
-- -------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ml_model_registry (
    model_id        TEXT PRIMARY KEY,             -- e.g. demand_lgbm_v1, sell_signal_lgbm_v1
    model_name      TEXT NOT NULL,
    task            TEXT NOT NULL CHECK (task IN ('demand_forecast', 'sell_classification', 'other')),
    version         TEXT NOT NULL,
    trained_at      TEXT NOT NULL,
    train_start     TEXT, train_end TEXT,
    test_start      TEXT, test_end  TEXT,
    metrics_json    TEXT,                         -- JSON: {"auc":..., "wape":...}
    params_json     TEXT,
    features_json   TEXT,
    artifact_path   TEXT,
    is_champion     INTEGER NOT NULL DEFAULT 0
);

-- Point forecasts of units (series level)
CREATE TABLE IF NOT EXISTS ml_demand_forecasts (
    model_id        TEXT    NOT NULL REFERENCES ml_model_registry(model_id),
    date_key        INTEGER NOT NULL,             -- target date being forecast
    store_id        TEXT    NOT NULL REFERENCES dim_store(store_id),
    product_id      TEXT    NOT NULL REFERENCES dim_product(product_id),
    horizon_days    INTEGER NOT NULL DEFAULT 1,
    forecast_units  REAL    NOT NULL,
    actual_units    REAL,                         -- filled once known
    PRIMARY KEY (model_id, date_key, store_id, product_id, horizon_days)
);

-- "Will it sell?" signal: probability that next-7-day sales beat the product's run-rate
CREATE TABLE IF NOT EXISTS ml_sell_predictions (
    model_id            TEXT    NOT NULL REFERENCES ml_model_registry(model_id),
    as_of_date_key      INTEGER NOT NULL,         -- decision made at end of this day
    store_id            TEXT    NOT NULL REFERENCES dim_store(store_id),
    product_id          TEXT    NOT NULL REFERENCES dim_product(product_id),
    horizon_days        INTEGER NOT NULL DEFAULT 7,
    run_rate_units      REAL    NOT NULL,         -- 7 x trailing 28-day mean
    prob_beat_run_rate  REAL    NOT NULL CHECK (prob_beat_run_rate BETWEEN 0 AND 1),
    signal              TEXT    NOT NULL CHECK (signal IN ('HOT', 'NORMAL', 'COLD')),
    recommended_units   REAL,                     -- suggested 7-day buy quantity
    recommended_action  TEXT,
    actual_units        REAL,                     -- realised 7-day sales (NULL for live scores)
    actual_label        INTEGER,                  -- 1 if actual >= run-rate
    is_live             INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (model_id, as_of_date_key, store_id, product_id)
);
CREATE INDEX IF NOT EXISTS ix_sell_live ON ml_sell_predictions (is_live, signal, prob_beat_run_rate);

-- -------------------------------------------------------------------------------------
-- 3. RAG KNOWLEDGE LAYER
-- -------------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id          TEXT PRIMARY KEY,             -- e.g. series:S001_P0005, report:exec_summary
    doc_type        TEXT NOT NULL CHECK (doc_type IN
                    ('data_dictionary', 'report', 'recommendation', 'model_card', 'playbook',
                     'store_profile', 'product_profile', 'category_profile', 'series_profile')),
    title           TEXT NOT NULL,
    source          TEXT NOT NULL,                -- generating script / file
    entity_type     TEXT,                         -- store | product | category | series | NULL
    entity_id       TEXT,
    created_at      TEXT NOT NULL,
    metadata_json   TEXT
);

CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id        TEXT PRIMARY KEY,             -- doc_id#n
    doc_id          TEXT NOT NULL REFERENCES kb_documents(doc_id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    n_tokens        INTEGER NOT NULL,
    store_id        TEXT,                         -- metadata filters for retrieval
    product_id      TEXT,
    category        TEXT
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc    ON kb_chunks (doc_id);
CREATE INDEX IF NOT EXISTS ix_chunks_entity ON kb_chunks (store_id, product_id);

CREATE TABLE IF NOT EXISTS kb_embeddings (
    chunk_id        TEXT PRIMARY KEY REFERENCES kb_chunks(chunk_id) ON DELETE CASCADE,
    model           TEXT NOT NULL,                -- e.g. BAAI/bge-small-en-v1.5
    dim             INTEGER NOT NULL,
    vector          BLOB NOT NULL                 -- float32 little-endian, L2-normalised
);

CREATE TABLE IF NOT EXISTS rag_query_log (
    query_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at        TEXT NOT NULL,
    question        TEXT NOT NULL,
    intent          TEXT,
    entities_json   TEXT,
    retrieved_json  TEXT,                         -- [{"chunk_id":..., "score":...}]
    answer          TEXT,
    generator       TEXT,                         -- llm model name or 'extractive'
    latency_ms      INTEGER,
    feedback        INTEGER                       -- +1 / -1 from user
);

-- -------------------------------------------------------------------------------------
-- 4. ANALYTICAL VIEWS
-- -------------------------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS v_series_kpis AS
SELECT  f.store_id, f.product_id,
        COUNT(*)                                       AS n_days,
        SUM(f.units_sold)                              AS units_sold,
        ROUND(AVG(f.units_sold), 2)                    AS avg_daily_units,
        ROUND(SUM(f.revenue), 2)                       AS revenue,
        ROUND(AVG(f.inventory_level), 2)               AS avg_inventory,
        ROUND(1.0 * SUM(f.inventory_level) / NULLIF(SUM(f.units_sold), 0), 2) AS days_of_supply,
        ROUND(AVG(f.stockout_flag), 4)                 AS stockout_rate,
        ROUND(AVG(f.price), 2)                         AS avg_price,
        ROUND(AVG(f.discount_pct), 2)                  AS avg_discount_pct
FROM fact_daily_store_product f
GROUP BY f.store_id, f.product_id;

CREATE VIEW IF NOT EXISTS v_category_weekly AS
SELECT  d.year, d.week_of_year, f.category,
        SUM(f.units_sold) AS units_sold, ROUND(SUM(f.revenue), 2) AS revenue,
        ROUND(AVG(f.inventory_level), 2) AS avg_inventory
FROM fact_daily_store_product f JOIN dim_date d USING (date_key)
GROUP BY d.year, d.week_of_year, f.category;

CREATE VIEW IF NOT EXISTS v_latest_sell_signals AS
SELECT  p.store_id, p.product_id, dp.primary_category AS category, p.as_of_date_key,
        p.run_rate_units, p.prob_beat_run_rate, p.signal, p.recommended_units, p.recommended_action
FROM ml_sell_predictions p
JOIN dim_product dp USING (product_id)
WHERE p.is_live = 1;
