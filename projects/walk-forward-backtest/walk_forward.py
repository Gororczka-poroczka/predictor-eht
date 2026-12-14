import pandas as pd

from strategy import get_positions, get_returns, sharpe

FAST_VALUES = [5, 10, 20, 30]
SLOW_VALUES = [50, 100, 150, 200]


def make_param_grid():
    grid = []
    for fast in FAST_VALUES:
        for slow in SLOW_VALUES:
            grid.append((fast, slow))
    return grid


def walk_forward(prices, train_days=730, test_days=182, cost_bps=10, days_per_year=365):
    grid = make_param_grid()

    all_returns = {}
    all_positions = {}
    for fast, slow in grid:
        position = get_positions(prices, fast, slow)
        all_positions[(fast, slow)] = position
        all_returns[(fast, slow)] = get_returns(prices, position, cost_bps)

    start = max(SLOW_VALUES)
    windows = []
    test_returns = []
    test_positions = []

    while start + train_days + test_days <= len(prices):
        train_end = start + train_days
        test_end = train_end + test_days

        best_params = None
        best_sharpe = -999
        for params in grid:
            s = sharpe(all_returns[params].iloc[start:train_end], days_per_year)
            if s > best_sharpe:
                best_sharpe = s
                best_params = params

        r = all_returns[best_params].iloc[train_end:test_end]
        test_returns.append(r)
        test_positions.append(all_positions[best_params].iloc[train_end:test_end])

        buy_hold = prices.iloc[test_end - 1] / prices.iloc[train_end - 1] - 1
        windows.append({
            "train_start": prices.index[start],
            "test_start": prices.index[train_end],
            "test_end": prices.index[test_end - 1],
            "fast": best_params[0],
            "slow": best_params[1],
            "train_sharpe": best_sharpe,
            "test_sharpe": sharpe(r, days_per_year),
            "test_return": (1 + r).prod() - 1,
            "buyhold_return": buy_hold,
        })

        start = start + test_days

    sweep = []
    for fast, slow in grid:
        s = sharpe(all_returns[(fast, slow)].iloc[max(SLOW_VALUES):], days_per_year)
        sweep.append({"fast": fast, "slow": slow, "sharpe": s})

    return {
        "returns": pd.concat(test_returns),
        "positions": pd.concat(test_positions),
        "windows": pd.DataFrame(windows),
        "sweep": pd.DataFrame(sweep),
    }


def label_regimes(prices, lookback=90, threshold=0.15):
    past_return = prices / prices.shift(lookback) - 1
    regime = pd.Series("sideways", index=prices.index)
    regime[past_return > threshold] = "bull"
    regime[past_return < -threshold] = "bear"
    regime[past_return.isna()] = "unknown"
    return regime.shift(1).fillna("unknown")


def results_by_regime(strategy_returns, prices, days_per_year=365):
    regime = label_regimes(prices).loc[strategy_returns.index]
    market_returns = prices.pct_change().loc[strategy_returns.index]

    rows = []
    for name in sorted(regime.unique()):
        mask = regime == name
        rows.append({
            "regime": name,
            "days": mask.sum(),
            "strategy_sharpe": sharpe(strategy_returns[mask], days_per_year),
            "buyhold_sharpe": sharpe(market_returns[mask], days_per_year),
            "strategy_return": (1 + strategy_returns[mask]).prod() - 1,
            "buyhold_return": (1 + market_returns[mask]).prod() - 1,
        })
    return pd.DataFrame(rows).set_index("regime")
