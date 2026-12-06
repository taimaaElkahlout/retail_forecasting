"""Inventory simulator and buy-cost invariants."""
import numpy as np
import pandas as pd
import pytest

import retail_pipeline as rp
import sell_model as sm


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({"series_id": pd.Categorical(["A"] * n), "date": pd.date_range("2023-01-01", periods=n),
                      "units_sold": rng.integers(50, 150, n).astype(float), "effective_price": 10.0, "price": 12.0})
    return t


def test_fill_rate_is_monotone_in_safety_factor():
    t, cfg = _frame(), rp.Config()
    sigma = pd.Series({"A": 30.0})
    fc = np.full(len(t), 100.0)
    rates = [rp.simulate_inventory(t, fc, sigma, cfg, z=z)["fill_rate_%"] for z in (0, 0.5, 1, 2, 3)]
    assert rates == sorted(rates) and 0 <= rates[0] <= rates[-1] <= 100


def test_huge_safety_stock_gives_full_fill_and_no_lost_sales():
    r = rp.simulate_inventory(_frame(), np.full(60, 100.0), pd.Series({"A": 30.0}), rp.Config(), z=50)
    assert r["fill_rate_%"] == pytest.approx(100.0) and r["lost_units"] == 0


def test_z_for_fill_rate_hits_target():
    t, cfg, sigma, fc = _frame(), rp.Config(), pd.Series({"A": 30.0}), np.full(60, 100.0)
    z = rp.z_for_fill_rate(t, fc, sigma, cfg, 95.0)
    assert rp.simulate_inventory(t, fc, sigma, cfg, z=z)["fill_rate_%"] >= 95.0


def test_buy_cost_asymmetry():
    cfg = sm.SellConfig()
    D, ep, pr = np.array([100.0]), np.array([10.0]), np.array([10.0])
    short = sm.buy_cost(D, np.array([80.0]), ep, pr, cfg)
    over = sm.buy_cost(D, np.array([120.0]), ep, pr, cfg)
    assert short["cost"] == pytest.approx(0.30 * 10 * 20) and over["cost"] == pytest.approx(0.10 * 10 * 20)
    assert short["fill_rate_%"] == pytest.approx(80.0) and over["fill_rate_%"] == pytest.approx(100.0)


def test_signal_thresholds():
    cfg = sm.SellConfig()
    assert list(sm.signal_of(np.array([0.7, 0.5, 0.2, 0.6, 0.4]), cfg)) == ["HOT", "NORMAL", "COLD", "HOT", "COLD"]
