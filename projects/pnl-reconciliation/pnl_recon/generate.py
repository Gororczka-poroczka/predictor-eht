"""Generate a realistic pair of files: what the backtest *thought* happened,
and what the exchange *actually* reported.

Known discrepancies are injected on purpose so the reconciliation can be
checked against a ground truth (see tests/).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SYMBOLS = {"BTCUSDT": 60_000.0, "ETHUSDT": 3_000.0, "SOLUSDT": 150.0}
SIM_FEE_RATE = 0.0010   # what the backtest assumes (0.10%)
REAL_FEE_RATE = 0.0010  # what the exchange charges normally


def generate(n_orders: int = 400, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-06-01")

    sim_rows, real_rows = [], []
    truth = {"missing_on_exchange": [], "unexpected_fill": [], "partial_fill": [],
             "high_slippage": [], "fee_mismatch": []}

    for i in range(n_orders):
        order_id = f"ORD-{i:05d}"
        symbol = rng.choice(list(SYMBOLS))
        side = rng.choice(["BUY", "SELL"])
        ts = start + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 30)))
        ref_price = SYMBOLS[symbol] * float(np.exp(rng.normal(0, 0.05)))
        notional = float(rng.uniform(200, 5_000))
        qty = round(notional / ref_price, 6)
        sim_price = round(ref_price, 2)
        sim_fee = round(qty * sim_price * SIM_FEE_RATE, 6)
        sim_rows.append(dict(order_id=order_id, timestamp=ts, symbol=symbol, side=side,
                             qty=qty, price=sim_price, fee=sim_fee))

        roll = rng.random()
        if roll < 0.02:                         # order never reached the exchange
            truth["missing_on_exchange"].append(order_id)
            continue

        fill_qty = qty
        if 0.02 <= roll < 0.05:                 # partially filled
            fill_qty = round(qty * float(rng.uniform(0.3, 0.9)), 6)
            truth["partial_fill"].append(order_id)

        # normal slippage: a few bps against us; sometimes a big one
        direction = 1 if side == "BUY" else -1
        slip_bps = abs(rng.normal(0, 2.0))
        if 0.05 <= roll < 0.09:
            slip_bps = float(rng.uniform(25, 80))
            truth["high_slippage"].append(order_id)
        real_avg = sim_price * (1 + direction * slip_bps / 10_000)

        fee_rate = REAL_FEE_RATE
        if 0.09 <= roll < 0.11:                 # wrong fee tier applied
            fee_rate = 0.0020
            truth["fee_mismatch"].append(order_id)

        # split into 1-3 partial fills around the average price
        n_fills = int(rng.integers(1, 4))
        weights = rng.dirichlet(np.ones(n_fills))
        remaining = fill_qty
        for k, w in enumerate(weights):
            q = round(fill_qty * w, 6) if k < n_fills - 1 else round(remaining, 6)
            remaining -= q
            p = round(real_avg, 2)
            real_rows.append(dict(order_id=order_id, fill_id=f"{order_id}-F{k}",
                                  timestamp=ts + pd.Timedelta(seconds=int(rng.integers(0, 5)) + k),
                                  symbol=symbol, side=side, qty=q, price=p,
                                  fee=round(q * p * fee_rate, 6)))

    # fills the strategy never asked for (manual trade, duplicate bot instance...)
    for j in range(3):
        oid = f"EXT-{j:03d}"
        truth["unexpected_fill"].append(oid)
        real_rows.append(dict(order_id=oid, fill_id=f"{oid}-F0",
                              timestamp=start + pd.Timedelta(days=5 + j), symbol="ETHUSDT",
                              side="BUY", qty=0.25, price=3_010.0, fee=round(0.25 * 3010 * REAL_FEE_RATE, 6)))

    return pd.DataFrame(sim_rows), pd.DataFrame(real_rows), truth


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    sim, real, _ = generate()
    sim.to_csv(out / "simulated_trades.csv", index=False)
    real.to_csv(out / "exchange_fills.csv", index=False)
    print(f"Wrote {len(sim)} simulated orders and {len(real)} exchange fills to {out}")
