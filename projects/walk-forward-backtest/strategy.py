import numpy as np
import pandas as pd


def get_positions(prices, fast, slow):
    fast_ma = prices.rolling(fast).mean()
    slow_ma = prices.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    position = signal.shift(1).fillna(0.0)
    return position


def get_returns(prices, position, cost_bps=10):
    price_change = prices.pct_change().fillna(0.0)
    trades = position.diff().abs()
    trades.iloc[0] = position.iloc[0]
    costs = trades * cost_bps / 10000
    return position * price_change - costs


def sharpe(returns, days_per_year=365):
    if returns.std() < 1e-12:
        return 0.0
    return returns.mean() / returns.std() * np.sqrt(days_per_year)


def max_drawdown(returns):
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1
    return drawdown.min()


def stats(returns, days_per_year=365):
    total = (1 + returns).prod()
    years = len(returns) / days_per_year
    return {
        "total_return": total - 1,
        "cagr": total ** (1 / years) - 1,
        "sharpe": sharpe(returns, days_per_year),
        "max_drawdown": max_drawdown(returns),
        "volatility": returns.std() * np.sqrt(days_per_year),
    }
