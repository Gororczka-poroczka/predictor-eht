"""Walk-forward optimisation.

    |---- train ----|-- test --|
              |---- train ----|-- test --|
                        |---- train ----|-- test --|

In every train window the parameter grid is searched and the best set (by Sharpe)
is frozen. It is then traded on the *following*, unseen test window. Stitching
all the test windows together gives an out-of-sample equity curve: the honest
estimate of what the strategy would have done in real time.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from .metrics import sharpe
from .strategy import positions, strategy_returns


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series        # stitched out-of-sample strategy returns
    oos_positions: pd.Series
    windows: pd.DataFrame         # one row per window: chosen params, IS vs OOS Sharpe
    grid_full_period: pd.DataFrame  # Sharpe of every parameter set on the full history (hindsight)


def param_grid(fast=(5, 10, 20, 30), slow=(50, 100, 150, 200)):
    return [(f, s) for f, s in product(fast, slow) if f < s]


def precompute(prices: pd.Series, grid, cost_bps: float):
    """Indicators only look backwards, so each parameter set can be computed once on
    the full series and then sliced: no information from the future leaks in."""
    pos = {p: positions(prices, *p) for p in grid}
    ret = {p: strategy_returns(prices, pos[p], cost_bps) for p in grid}
    return pos, ret


def walk_forward(prices: pd.Series, grid=None, train: int = 730, test: int = 182,
                 cost_bps: float = 10.0, periods: int = 365) -> WalkForwardResult:
    grid = grid or param_grid()
    pos, ret = precompute(prices, grid, cost_bps)
    warmup = max(s for _, s in grid)

    rows, oos_r, oos_p = [], [], []
    start = warmup
    while start + train + test <= len(prices):
        tr = slice(start, start + train)
        te = slice(start + train, start + train + test)
        is_scores = {p: sharpe(ret[p].iloc[tr], periods) for p in grid}
        best = max(is_scores, key=is_scores.get)
        r_test = ret[best].iloc[te]
        oos_r.append(r_test)
        oos_p.append(pos[best].iloc[te])
        rows.append({
            "train_start": prices.index[tr.start], "test_start": prices.index[te.start],
            "test_end": prices.index[te.stop - 1], "fast": best[0], "slow": best[1],
            "is_sharpe": is_scores[best], "oos_sharpe": sharpe(r_test, periods),
            "oos_return": float((1 + r_test).prod() - 1),
            "buyhold_return": float(prices.iloc[te].iloc[-1] / prices.iloc[te.start - 1] - 1),
        })
        start += test

    if not rows:
        raise ValueError("Not enough data for a single train+test window")

    full = pd.DataFrame(
        [{"fast": f, "slow": s, "sharpe": sharpe(ret[(f, s)].iloc[warmup:], periods)} for f, s in grid])
    return WalkForwardResult(pd.concat(oos_r), pd.concat(oos_p), pd.DataFrame(rows), full)
