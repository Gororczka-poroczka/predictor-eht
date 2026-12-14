"""A deliberately simple, explainable strategy: long when the fast moving average
is above the slow one, otherwise in cash.

No look-ahead: the signal is computed on the close of day t and the position
is held from day t+1. Trading costs are charged on every change of position.
"""
from __future__ import annotations

import pandas as pd


def positions(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    signal[slow_ma.isna()] = 0.0
    return signal.shift(1).fillna(0.0).rename("position")   # trade on the NEXT bar


def strategy_returns(prices: pd.Series, pos: pd.Series, cost_bps: float = 10.0) -> pd.Series:
    """Daily net returns. cost_bps = fee + slippage per unit of turnover."""
    asset_ret = prices.pct_change().fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return (pos * asset_ret - turnover * cost_bps / 10_000).rename("strategy")
