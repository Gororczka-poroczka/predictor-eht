"""Label each day with a market regime using only past data, then measure the
strategy separately in each regime. A strategy that only works in bull markets
should be known as such *before* going live."""
from __future__ import annotations

import pandas as pd

from .metrics import summary


def label(prices: pd.Series, lookback: int = 90, threshold: float = 0.15) -> pd.Series:
    trailing = prices / prices.shift(lookback) - 1
    reg = pd.Series("sideways", index=prices.index, name="regime")
    reg[trailing > threshold] = "bull"
    reg[trailing < -threshold] = "bear"
    reg[trailing.isna()] = "unknown"
    return reg.shift(1).fillna("unknown")   # known at the start of the day


def by_regime(strategy_r: pd.Series, asset_r: pd.Series, regime: pd.Series,
              periods: int = 365) -> pd.DataFrame:
    rows = []
    for name, idx in strategy_r.groupby(regime.reindex(strategy_r.index)).groups.items():
        s = summary(strategy_r.loc[idx], periods)
        b = summary(asset_r.loc[idx], periods)
        rows.append({"regime": name, "days": len(idx),
                     "strategy_sharpe": s["sharpe"], "buyhold_sharpe": b["sharpe"],
                     "strategy_return": s["total_return"], "buyhold_return": b["total_return"]})
    return pd.DataFrame(rows).set_index("regime").sort_index()
