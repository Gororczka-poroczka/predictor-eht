import numpy as np
import pandas as pd
import pytest

from pnl_recon.generate import generate
from pnl_recon.reconcile import aggregate_fills, reconcile, summarize


@pytest.fixture(scope="module")
def result():
    sim, fills, truth = generate(n_orders=400, seed=7)
    return reconcile(sim, fills), truth


@pytest.mark.parametrize("status,key", [
    ("MISSING_ON_EXCHANGE", "missing_on_exchange"),
    ("UNEXPECTED_FILL", "unexpected_fill"),
    ("PARTIAL_FILL", "partial_fill"),
    ("HIGH_SLIPPAGE", "high_slippage"),
    ("FEE_MISMATCH", "fee_mismatch"),
])
def test_every_injected_break_is_found_and_nothing_else(result, status, key):
    recon, truth = result
    found = set(recon.loc[recon["status"] == status, "order_id"])
    assert found == set(truth[key])


def test_pnl_attribution_adds_up_exactly(result):
    recon, _ = result
    parts = recon["price_effect"] + recon["qty_effect"] + recon["fee_effect"]
    np.testing.assert_allclose(parts, recon["total_diff"], atol=1e-6)


def test_summary_total_equals_sum_of_orders(result):
    recon, _ = result
    s = summarize(recon)
    assert s.loc["TOTAL", "orders"] == len(recon)
    assert s.loc["TOTAL", "total_diff"] == pytest.approx(recon["total_diff"].sum(), abs=0.05)


def test_partial_fills_are_volume_weighted():
    fills = pd.DataFrame({
        "order_id": ["A", "A"], "fill_id": ["A1", "A2"],
        "timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"]),
        "symbol": ["X", "X"], "side": ["BUY", "BUY"],
        "qty": [1.0, 3.0], "price": [100.0, 104.0], "fee": [0.1, 0.3],
    })
    agg = aggregate_fills(fills).iloc[0]
    assert agg["qty"] == 4.0
    assert agg["price"] == pytest.approx(103.0)
    assert agg["fee"] == pytest.approx(0.4)


def test_sell_slippage_sign():
    """Selling below the simulated price is a loss: positive slippage, negative P&L effect."""
    sim = pd.DataFrame([dict(order_id="S", timestamp=pd.Timestamp("2026-01-01"), symbol="X",
                             side="SELL", qty=1.0, price=100.0, fee=0.0)])
    fills = pd.DataFrame([dict(order_id="S", fill_id="S1", timestamp=pd.Timestamp("2026-01-01"),
                               symbol="X", side="SELL", qty=1.0, price=99.0, fee=0.0)])
    r = reconcile(sim, fills).iloc[0]
    assert r["slippage_bps"] == pytest.approx(100.0)
    assert r["price_effect"] == pytest.approx(-1.0)
    assert r["status"] == "HIGH_SLIPPAGE"
