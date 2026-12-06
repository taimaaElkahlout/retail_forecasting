"""The repo must not make claims its own outputs contradict, and must be portable."""
import json
import re

import pandas as pd
import pytest

from conftest import ROOT

OUT = ROOT / "outputs"


def test_no_machine_specific_paths_in_shipped_files():
    for f in [OUT / "summary.json", OUT / "sell_model" / "sell_model_summary.json",
              *(ROOT / "notebooks").glob("*.ipynb"), ROOT / "README.md", ROOT / "docs" / "ARCHITECTURE.md"]:
        assert "/home/user" not in f.read_text(), f


def test_summary_figure_paths_exist():
    S = json.loads((OUT / "summary.json").read_text())
    for name, path in S["figures"].items():
        assert (OUT / "figures" / path.split("/")[-1]).exists(), name


def test_readme_headline_numbers_match_outputs():
    readme = (ROOT / "README.md").read_text()
    acc = pd.read_csv(OUT / "forecast_accuracy.csv", index_col=0)["WAPE_%"]
    for m in ("LightGBM", "Constant (train mean)", "Constant (train median)", "Moving avg (28d)", "Naive (t-1)"):
        assert f"{acc[m]:.2f}%" in readme, m
    cm = pd.read_csv(OUT / "sell_model" / "classification_metrics.csv", index_col=0)["roc_auc"]
    assert f"{cm['Single feature (-roll_mean_28)']:.3f}" in readme and f"{cm['LightGBM (calibrated)']:.3f}" in readme


def test_lightgbm_is_not_claimed_to_beat_a_constant():
    acc = pd.read_csv(OUT / "forecast_accuracy.csv", index_col=0)["WAPE_%"]
    assert acc["LightGBM"] > acc["Constant (train median)"]      # documented finding; fails loudly if data/model change
    text = (ROOT / "README.md").read_text()
    assert "indistinguishable from predicting a constant" in text


def test_status_quo_comparison_is_disclosed():
    b = json.loads((OUT / "summary.json").read_text())["business_summary"]
    assert b["inventory_reduction_vs_status_quo_%"] < 0
    assert "more than the recorded inventory" in (ROOT / "README.md").read_text() + (ROOT / "docs" / "ARCHITECTURE.md").read_text() \
        or "27% more" in (ROOT / "README.md").read_text()


def test_data_licence_note_present():
    assert "Licence" in (ROOT / "DATA.md").read_text()
    assert (ROOT / "LICENSE").exists() and (ROOT / ".gitignore").exists()


def test_diagnostics_confirm_data_is_noise():
    d = json.loads((OUT / "diagnostics" / "diagnostics_summary.json").read_text())
    assert abs(d["constant_mean_wape"] - d["moving_avg_28_wape"]) < 1.5
    s = pd.read_csv(OUT / "diagnostics" / "structure.csv").set_index("check")["value"]
    assert abs(s["mean lag-1 autocorrelation of units_sold"]) < 0.01
