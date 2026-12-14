import pandas as pd
import pytest

from generate_data import generate
from reconcile import combine_fills, reconcile, summary_by_status


@pytest.fixture(scope="module")
def data():
    sim, fills, truth = generate()
    result = reconcile(sim, fills)
    return result, truth


@pytest.mark.parametrize("status", [
    "MISSING_ON_EXCHANGE", "UNEXPECTED_FILL", "PARTIAL_FILL", "HIGH_SLIPPAGE", "FEE_MISMATCH",
])
def test_finds_all_problems(data, status):
    result, truth = data
    found = result[result["status"] == status]["order_id"]
    assert set(found) == set(truth[status])


def test_effects_add_up_to_total(data):
    result, truth = data
    parts = result["price_effect"] + result["qty_effect"] + result["fee_effect"]
    assert (parts - result["total_diff"]).abs().max() < 0.000001


def test_summary_total(data):
    result, truth = data
    summary = summary_by_status(result)
    assert summary.loc["TOTAL", "orders"] == len(result)


def test_vwap_of_partial_fills():
    fills = pd.DataFrame({
        "order_id": ["A", "A"],
        "fill_id": ["A1", "A2"],
        "timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"]),
        "symbol": ["X", "X"],
        "side": ["BUY", "BUY"],
        "qty": [1.0, 3.0],
        "price": [100.0, 104.0],
        "fee": [0.1, 0.3],
    })
    order = combine_fills(fills).iloc[0]
    assert order["qty"] == 4.0
    assert order["price"] == pytest.approx(103.0)


def test_sell_below_sim_price_is_a_loss():
    sim = pd.DataFrame([{
        "order_id": "S", "timestamp": pd.Timestamp("2026-01-01"), "symbol": "X",
        "side": "SELL", "qty": 1.0, "price": 100.0, "fee": 0.1,
    }])
    fills = pd.DataFrame([{
        "order_id": "S", "fill_id": "S1", "timestamp": pd.Timestamp("2026-01-01"), "symbol": "X",
        "side": "SELL", "qty": 1.0, "price": 99.0, "fee": 0.1,
    }])
    row = reconcile(sim, fills).iloc[0]
    assert row["slippage_bps"] == pytest.approx(100.0)
    assert row["price_effect"] == pytest.approx(-1.0)
    assert row["status"] == "HIGH_SLIPPAGE"
