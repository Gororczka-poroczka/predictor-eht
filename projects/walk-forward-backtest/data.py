import numpy as np
import pandas as pd

REGIMES = {
    "bull": (0.0015, 0.025),
    "bear": (-0.0020, 0.040),
    "sideways": (0.0, 0.020),
}


def load_csv(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()
    return df["Close"].astype(float)


def load_yahoo(ticker):
    import yfinance as yf

    df = yf.download(ticker, period="max", auto_adjust=True, progress=False)
    prices = df["Close"]
    if isinstance(prices, pd.DataFrame):
        prices = prices.iloc[:, 0]
    return prices.dropna()


def make_fake_prices(n_days=365 * 6, seed=42):
    rng = np.random.default_rng(seed)
    regime = "bull"
    returns = []

    for day in range(n_days):
        if rng.random() < 1 / 120:
            regime = rng.choice(["bull", "bear", "sideways"])
        mean, vol = REGIMES[regime]
        returns.append(rng.normal(mean, vol))

    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    prices = 100 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates)
