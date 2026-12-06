-- =====================================================================================
-- Retail Intelligence Warehouse - PostgreSQL 15+ with pgvector (production variant)
-- Same logical model as schema.sql; differences: native types, partitioning, vector index.
-- =====================================================================================
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS retail;
SET search_path = retail, public;

CREATE TABLE dim_date (
    date_key      INTEGER PRIMARY KEY,
    date          DATE    NOT NULL UNIQUE,
    year          SMALLINT NOT NULL,
    quarter       SMALLINT NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    month         SMALLINT NOT NULL CHECK (month BETWEEN 1 AND 12),
    month_name    TEXT NOT NULL,
    week_of_year  SMALLINT NOT NULL,
    day_of_month  SMALLINT NOT NULL,
    day_of_week   SMALLINT NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),
    day_name      TEXT NOT NULL,
    is_weekend    BOOLEAN NOT NULL
);

CREATE TABLE dim_store (
    store_id        TEXT PRIMARY KEY,
    store_name      TEXT NOT NULL,
    primary_region  TEXT,
    opened_date     DATE,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE dim_product (
    product_id        TEXT PRIMARY KEY,
    product_name      TEXT NOT NULL,
    primary_category  TEXT,
    avg_list_price    NUMERIC(10, 2),
    is_active         BOOLEAN NOT NULL DEFAULT TRUE
);

-- Range-partitioned by date for fast time-window scans
CREATE TABLE fact_daily_store_product (
    date_key                INTEGER NOT NULL REFERENCES dim_date(date_key),
    store_id                TEXT    NOT NULL REFERENCES dim_store(store_id),
    product_id              TEXT    NOT NULL REFERENCES dim_product(product_id),
    category                TEXT    NOT NULL,
    region                  TEXT    NOT NULL,
    weather                 TEXT,
    season                  TEXT,
    holiday_promo           BOOLEAN NOT NULL DEFAULT FALSE,
    inventory_level         INTEGER NOT NULL CHECK (inventory_level >= 0),
    units_sold              INTEGER NOT NULL CHECK (units_sold >= 0),
    units_ordered           INTEGER NOT NULL CHECK (units_ordered >= 0),
    vendor_demand_forecast  NUMERIC(10, 2),
    price                   NUMERIC(10, 2) NOT NULL,
    discount_pct            NUMERIC(5, 2)  NOT NULL CHECK (discount_pct BETWEEN 0 AND 100),
    competitor_price        NUMERIC(10, 2),
    effective_price         NUMERIC(10, 2) NOT NULL,
    revenue                 NUMERIC(14, 2) NOT NULL,
    price_gap_pct           NUMERIC(8, 3),
    stockout_flag           BOOLEAN NOT NULL,
    PRIMARY KEY (date_key, store_id, product_id)
) PARTITION BY RANGE (date_key);
CREATE TABLE fact_dsp_2022 PARTITION OF fact_daily_store_product FOR VALUES FROM (20220101) TO (20230101);
CREATE TABLE fact_dsp_2023 PARTITION OF fact_daily_store_product FOR VALUES FROM (20230101) TO (20240101);
CREATE TABLE fact_dsp_2024 PARTITION OF fact_daily_store_product FOR VALUES FROM (20240101) TO (20250101);
CREATE INDEX ix_fact_series ON fact_daily_store_product (store_id, product_id, date_key);

CREATE TABLE ml_model_registry (
    model_id      TEXT PRIMARY KEY,
    model_name    TEXT NOT NULL,
    task          TEXT NOT NULL CHECK (task IN ('demand_forecast', 'sell_classification', 'other')),
    version       TEXT NOT NULL,
    trained_at    TIMESTAMPTZ NOT NULL,
    train_start   DATE, train_end DATE, test_start DATE, test_end DATE,
    metrics       JSONB, params JSONB, features JSONB,
    artifact_path TEXT,
    is_champion   BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE ml_demand_forecasts (
    model_id        TEXT NOT NULL REFERENCES ml_model_registry(model_id),
    date_key        INTEGER NOT NULL,
    store_id        TEXT NOT NULL REFERENCES dim_store(store_id),
    product_id      TEXT NOT NULL REFERENCES dim_product(product_id),
    horizon_days    SMALLINT NOT NULL DEFAULT 1,
    forecast_units  NUMERIC(10, 2) NOT NULL,
    actual_units    NUMERIC(10, 2),
    PRIMARY KEY (model_id, date_key, store_id, product_id, horizon_days)
);

CREATE TABLE ml_sell_predictions (
    model_id            TEXT NOT NULL REFERENCES ml_model_registry(model_id),
    as_of_date_key      INTEGER NOT NULL,
    store_id            TEXT NOT NULL REFERENCES dim_store(store_id),
    product_id          TEXT NOT NULL REFERENCES dim_product(product_id),
    horizon_days        SMALLINT NOT NULL DEFAULT 7,
    run_rate_units      NUMERIC(10, 2) NOT NULL,
    prob_beat_run_rate  REAL NOT NULL CHECK (prob_beat_run_rate BETWEEN 0 AND 1),
    signal              TEXT NOT NULL CHECK (signal IN ('HOT', 'NORMAL', 'COLD')),
    recommended_units   NUMERIC(10, 2),
    recommended_action  TEXT,
    actual_units        NUMERIC(10, 2),
    actual_label        SMALLINT,
    is_live             BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (model_id, as_of_date_key, store_id, product_id)
);

CREATE TABLE kb_documents (
    doc_id       TEXT PRIMARY KEY,
    doc_type     TEXT NOT NULL,
    title        TEXT NOT NULL,
    source       TEXT NOT NULL,
    entity_type  TEXT,
    entity_id    TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata     JSONB
);

CREATE TABLE kb_chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES kb_documents(doc_id) ON DELETE CASCADE,
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    n_tokens     INTEGER NOT NULL,
    store_id     TEXT, product_id TEXT, category TEXT,
    tsv          TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,  -- keyword search
    embedding    VECTOR(384)                                                          -- dense search
);
CREATE INDEX ix_chunks_tsv   ON kb_chunks USING GIN (tsv);
CREATE INDEX ix_chunks_hnsw  ON kb_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ix_chunks_ent   ON kb_chunks (store_id, product_id);

CREATE TABLE rag_query_log (
    query_id     BIGSERIAL PRIMARY KEY,
    asked_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    question     TEXT NOT NULL,
    intent       TEXT,
    entities     JSONB,
    retrieved    JSONB,
    answer       TEXT,
    generator    TEXT,
    latency_ms   INTEGER,
    feedback     SMALLINT
);

-- Hybrid retrieval in one query (keyword rank + vector rank fused with RRF):
--   WITH kw AS (SELECT chunk_id, row_number() OVER (ORDER BY ts_rank(tsv, q) DESC) r
--               FROM kb_chunks, plainto_tsquery('english', :question) q WHERE tsv @@ q LIMIT 50),
--        vec AS (SELECT chunk_id, row_number() OVER (ORDER BY embedding <=> :qvec) r
--               FROM kb_chunks ORDER BY embedding <=> :qvec LIMIT 50)
--   SELECT chunk_id, SUM(1.0 / (60 + r)) AS rrf FROM (SELECT * FROM kw UNION ALL SELECT * FROM vec) u
--   GROUP BY chunk_id ORDER BY rrf DESC LIMIT 6;
