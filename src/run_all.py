"""
Run the full project end-to-end
===============================
  1. retail_pipeline.py   cleaning, EDA, demand forecasting, business evaluation (+ PDF)
  2. warehouse.py         star-schema SQLite warehouse + demand forecasts
  3. sell_model.py        "will it beat the run-rate?" classifier + live HOT/NORMAL/COLD signals
  4. rag_kb.py            knowledge base (documents, chunks, embeddings) inside the warehouse
  5. rag_eval.py          retrieval + routing evaluation

Usage:  python src/run_all.py [--data data/retail_store_inventory.csv] [--no-pdf] [--no-dense]
Then:   python src/rag_assistant.py -i
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def step(name: str, args: list[str]) -> None:
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"--- {name} done in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the whole retail forecasting + RAG project")
    ap.add_argument("--data", default=str(ROOT / "data" / "retail_store_inventory.csv"))
    ap.add_argument("--no-pdf", action="store_true", help="Skip the PDF report")
    ap.add_argument("--no-dense", action="store_true", help="BM25-only knowledge base (no embedding download)")
    a = ap.parse_args()
    if not Path(a.data).exists():
        sys.exit(f"Dataset not found at {a.data}. Download it from Kaggle first (see README).")

    step("1/5 Demand forecasting pipeline",
         [str(SRC / "retail_pipeline.py"), "--data", a.data, "--out", str(ROOT / "outputs")] + ([] if a.no_pdf else ["--pdf"]))
    step("2/5 Warehouse", [str(SRC / "warehouse.py"), "--data", a.data])
    step("3/5 Sell-signal model", [str(SRC / "sell_model.py"), "--data", a.data])
    step("4/5 RAG knowledge base", [str(SRC / "rag_kb.py")] + (["--no-dense"] if a.no_dense else []))
    step("5/5 RAG evaluation", [str(SRC / "rag_eval.py")])
    print("\nAll done. Try:  python src/rag_assistant.py \"Which products will sell best next week in S001?\"")


if __name__ == "__main__":
    main()
