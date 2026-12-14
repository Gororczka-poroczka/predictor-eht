"""Price data: from a CSV, from Yahoo Finance, or synthetic (for tests and offline demos)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# daily drift / volatility of each synthetic regime
REGIMES = {
    "bull":     (0.0015, 0.025),
    "bear":     (-0.0020, 0.040),
    "sideways": (0.0000, 0.020),
}


def load_csv(path: str, date_col: str = "Date", price_col: str = "Close") -> pd.Series:
    df = pd.read_csv(path, parse_dates=[date_col]).set_index(date_col).sort_index()
    return df[price_col].astype(float).rename("price")


def fetch_yahoo(ticker: str = "ETH-USD", period: str = "max") -> pd.Series:
    import yfinance as yf  # optional dependency
    close = yf.download(ticker, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna().rename("price")


def synthetic(n_days: int = 365 * 6, seed: int = 42, mean_regime_days: int = 120,
              start: str = "2020-01-01") -> tuple[pd.Series, pd.Series]:
    """Regime-switching random walk. Returns (prices, true_regime)."""
    rng = np.random.default_rng(seed)
    names = list(REGIMES)
    regime = rng.choice(names)
    regimes, rets = [], []
    for _ in range(n_days):
        if rng.random() < 1 / mean_regime_days:
            regime = rng.choice([r for r in names if r != regime])
        mu, sigma = REGIMES[regime]
        rets.append(rng.normal(mu, sigma))
        regimes.append(regime)
    idx = pd.date_range(start, periods=n_days, freq="D")
    prices = pd.Series(100 * np.exp(np.cumsum(rets)), index=idx, name="price")
    return prices, pd.Series(regimes, index=idx, name="true_regime")
