import numpy as np
import pandas as pd
import pytest

from wfbt import data, gates, regimes
from wfbt.metrics import max_drawdown, sharpe
from wfbt.strategy import positions, strategy_returns
from wfbt.walkforward import walk_forward


@pytest.fixture(scope="module")
def prices():
    return data.synthetic(n_days=1500, seed=1)[0]


def test_no_lookahead_in_positions(prices):
    """Changing the future must not change any position up to and including tomorrow."""
    cut = 900
    future_shock = prices.copy()
    future_shock.iloc[cut + 1:] *= np.linspace(0.3, 3.0, len(prices) - cut - 1)
    a = positions(prices, 10, 50)
    b = positions(future_shock, 10, 50)
    pd.testing.assert_series_equal(a.iloc[: cut + 2], b.iloc[: cut + 2])


def test_position_is_applied_next_bar():
    p = pd.Series([1, 1, 1, 1, 2, 3, 4, 5], dtype=float)
    pos = positions(p, 1, 3)
    raw = (p.rolling(1).mean() > p.rolling(3).mean()).astype(float)
    assert pos.iloc[5] == raw.iloc[4]


def test_costs_charged_on_turnover():
    p = pd.Series([100.0] * 5)
    pos = pd.Series([0, 1, 1, 0, 0], dtype=float)
    r = strategy_returns(p, pos, cost_bps=10)
    assert r.sum() == pytest.approx(-0.002)   # enter + exit, 10 bps each


def test_test_windows_never_overlap_train(prices):
    wf = walk_forward(prices, train=500, test=100)
    w = wf.windows
    assert (w["test_start"] > w["train_start"]).all()
    assert w["test_start"].is_monotonic_increasing
    assert not wf.oos_returns.index.duplicated().any()
    assert len(wf.oos_returns) == 100 * len(w)


def test_metrics_basic():
    r = pd.Series([0.1, -0.5, 0.2])
    assert max_drawdown(r) == pytest.approx(-0.5)
    assert sharpe(pd.Series([0.01] * 10)) == 0.0


def test_regime_label_uses_only_past():
    p = pd.Series(np.r_[np.full(100, 100.0), np.full(10, 200.0)],
                  index=pd.date_range("2020", periods=110))
    lab = regimes.label(p, lookback=90, threshold=0.15)
    assert lab.iloc[100] == "sideways"   # jump happens today; not yet known
    assert lab.iloc[101] == "bull"


def test_gates():
    ok, res = gates.evaluate([{"metric": "x", "op": ">=", "threshold": 1}], {"x": 0.5})
    assert not ok and res[0]["passed"] is False
