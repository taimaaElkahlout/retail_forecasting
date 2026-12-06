"""Query router, SQL tool safety and schema tests."""
import sqlite3

import pytest

import rag_assistant as ra
from conftest import ROOT


@pytest.mark.parametrize("q,intent", [
    ("Will S003_P0001 sell next week?", "series_status"),
    ("How is store 2 product 7 doing?", "series_status"),
    ("Which products will sell best next week?", "ranking_hot"),
    ("Top 3 hot products in S005", "ranking_hot"),
    ("Which Toys products are slowest?", "ranking_cold"),
    ("List the products that won't sell in store 4", "ranking_cold"),
    ("Which products are NOT going to sell in S002?", "ranking_cold"),
    ("Which products are least likely to sell?", "ranking_cold"),
    ("Which products are doing badly?", "ranking_cold"),
    ("How is store S002 performing?", "entity_status"),
    ("Tell me about product P0012", "entity_status"),
    ("Do promotions increase sales?", "knowledge"),
    ("How accurate is the forecast?", "knowledge"),
    ("Which products have the highest stockout rate?", "knowledge"),   # metric question, not a sell signal
    ("What was the worst forecast accuracy?", "knowledge"),
    ("", "knowledge"),
])
def test_intent_routing(q, intent):
    assert ra.parse_query(q).intent == intent


def test_apostrophe_s_is_not_a_store():
    assert ra.parse_query("What's 3 plus 4?").stores == []


def test_entity_extraction_formats():
    pq = ra.parse_query("store 2 product 7 and S003_P0001")
    assert pq.stores == ["S002", "S003"] and pq.products == ["P0001", "P0007"]


@pytest.mark.parametrize("q,n", [("top 0 products", 1), ("top 99999999999999999999 products", 100), ("top 7 products", 7)])
def test_top_n_is_clamped(q, n):
    assert ra.parse_query(q).top_n == n


def _signals_db():
    con = sqlite3.connect(":memory:")
    con.execute("""CREATE TABLE v_latest_sell_signals (store_id, product_id, category, signal, prob_beat_run_rate,
                   run_rate_units, recommended_units, recommended_action, as_of_date_key)""")
    con.executemany("INSERT INTO v_latest_sell_signals VALUES (?,?,?,?,?,?,?,?,?)",
                    [("S001", f"P{i:04d}", "Toys", "HOT", i / 20, 100, 110, "buy", 20240101) for i in range(1, 21)])
    return con


def test_rank_tool_survives_huge_top_n_and_returns_ordered_rows():
    con = _signals_db()
    df = ra.tool_rank_signals(con, ra.parse_query("top 99999999999999999999 best products"), hot=True)
    assert len(df) == 20 and df["probability"].is_monotonic_decreasing


def test_rank_tool_is_injection_safe():
    con = _signals_db()
    pq = ra.parse_query("best products in store 1; DROP TABLE v_latest_sell_signals;--")
    ra.tool_rank_signals(con, pq, hot=True)
    assert con.execute("SELECT COUNT(*) FROM v_latest_sell_signals").fetchone()[0] == 20


def test_sqlite_schema_loads_and_has_core_tables():
    con = sqlite3.connect(":memory:")
    con.executescript((ROOT / "schema" / "schema.sql").read_text())
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    assert {"fact_daily_store_product", "ml_sell_predictions", "kb_chunks", "v_latest_sell_signals"} <= names
