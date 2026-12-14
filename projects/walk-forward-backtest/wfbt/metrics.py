from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe(r: pd.Series, periods: int = 365) -> float:
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0


def max_drawdown(r: pd.Series) -> float:
    equity = (1 + r).cumprod()
    return float((equity / equity.cummax() - 1).min())


def cagr(r: pd.Series, periods: int = 365) -> float:
    if len(r) == 0:
        return 0.0
    total = float((1 + r).prod())
    return total ** (periods / len(r)) - 1 if total > 0 else -1.0


def summary(r: pd.Series, periods: int = 365, pos: pd.Series | None = None) -> dict:
    out = {
        "total_return": float((1 + r).prod() - 1),
        "cagr": cagr(r, periods),
        "sharpe": sharpe(r, periods),
        "max_drawdown": max_drawdown(r),
        "volatility": float(r.std() * np.sqrt(periods)),
    }
    if pos is not None:
        out["time_in_market"] = float(pos.mean())
        out["trades_per_year"] = float(pos.diff().abs().sum() / len(pos) * periods)
    return out
