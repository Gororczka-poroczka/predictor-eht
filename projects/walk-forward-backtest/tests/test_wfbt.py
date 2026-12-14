import numpy as np
import pandas as pd
import pytest

from data import make_fake_prices
from main import check_gates
from strategy import get_positions, get_returns, max_drawdown, sharpe
from walk_forward import label_regimes, walk_forward


@pytest.fixture(scope="module")
def prices():
    return make_fake_prices(n_days=1500, seed=1)


def test_no_lookahead(prices):
    cut = 900
    changed = prices.copy()
    changed.iloc[cut + 1:] = changed.iloc[cut + 1:] * 3
    a = get_positions(prices, 10, 50)
    b = get_positions(changed, 10, 50)
    assert a.iloc[:cut + 2].equals(b.iloc[:cut + 2])


def test_trade_happens_next_day():
    p = pd.Series([1, 1, 1, 1, 2, 3, 4, 5], dtype=float)
    position = get_positions(p, 1, 3)
    signal = (p.rolling(1).mean() > p.rolling(3).mean()).astype(float)
    assert position.iloc[5] == signal.iloc[4]


def test_costs():
    p = pd.Series([100.0] * 5)
    position = pd.Series([0, 1, 1, 0, 0], dtype=float)
    r = get_returns(p, position, cost_bps=10)
    assert r.sum() == pytest.approx(-0.002)


def test_test_periods_do_not_overlap(prices):
    result = walk_forward(prices, train_days=500, test_days=100)
    windows = result["windows"]
    assert (windows["test_start"] > windows["train_start"]).all()
    assert not result["returns"].index.duplicated().any()
    assert len(result["returns"]) == 100 * len(windows)


def test_metrics():
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert sharpe(pd.Series([0.01] * 10)) == 0.0


def test_regime_uses_only_past():
    p = pd.Series(np.r_[np.full(100, 100.0), np.full(10, 200.0)],
                  index=pd.date_range("2020-01-01", periods=110))
    regime = label_regimes(p)
    assert regime.iloc[100] == "sideways"
    assert regime.iloc[101] == "bull"


def test_gates():
    passed, results = check_gates([{"metric": "x", "op": ">=", "threshold": 1}], {"x": 0.5})
    assert passed is False
