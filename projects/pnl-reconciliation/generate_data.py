import random

import pandas as pd

PRICES = {"BTCUSDT": 60000.0, "ETHUSDT": 3000.0, "SOLUSDT": 150.0}
FEE_RATE = 0.001


def generate(n_orders=400, seed=7):
    random.seed(seed)
    start = pd.Timestamp("2026-06-01")

    sim_rows = []
    real_rows = []
    truth = {
        "MISSING_ON_EXCHANGE": [],
        "UNEXPECTED_FILL": [],
        "PARTIAL_FILL": [],
        "HIGH_SLIPPAGE": [],
        "FEE_MISMATCH": [],
    }

    for i in range(n_orders):
        order_id = f"ORD-{i:05d}"
        symbol = random.choice(list(PRICES.keys()))
        side = random.choice(["BUY", "SELL"])
        time = start + pd.Timedelta(minutes=random.randint(0, 60 * 24 * 30))
        price = round(PRICES[symbol] * random.uniform(0.9, 1.1), 2)
        qty = round(random.uniform(200, 5000) / price, 6)
        fee = round(qty * price * FEE_RATE, 6)

        sim_rows.append({
            "order_id": order_id, "timestamp": time, "symbol": symbol,
            "side": side, "qty": qty, "price": price, "fee": fee,
        })

        problem = random.random()

        if problem < 0.02:
            truth["MISSING_ON_EXCHANGE"].append(order_id)
            continue

        real_qty = qty
        if problem < 0.05:
            real_qty = round(qty * random.uniform(0.3, 0.9), 6)
            truth["PARTIAL_FILL"].append(order_id)

        slippage_bps = random.uniform(0, 5)
        if 0.05 <= problem < 0.09:
            slippage_bps = random.uniform(25, 80)
            truth["HIGH_SLIPPAGE"].append(order_id)

        if side == "BUY":
            real_price = round(price * (1 + slippage_bps / 10000), 2)
        else:
            real_price = round(price * (1 - slippage_bps / 10000), 2)

        fee_rate = FEE_RATE
        if 0.09 <= problem < 0.11:
            fee_rate = 0.002
            truth["FEE_MISMATCH"].append(order_id)

        if random.random() < 0.5:
            fill_sizes = [real_qty]
        else:
            first = round(real_qty * 0.4, 6)
            fill_sizes = [first, round(real_qty - first, 6)]

        for k, fill_qty in enumerate(fill_sizes):
            real_rows.append({
                "order_id": order_id,
                "fill_id": f"{order_id}-F{k}",
                "timestamp": time + pd.Timedelta(seconds=k + 1),
                "symbol": symbol,
                "side": side,
                "qty": fill_qty,
                "price": real_price,
                "fee": round(fill_qty * real_price * fee_rate, 6),
            })

    for j in range(3):
        order_id = f"EXT-{j:03d}"
        truth["UNEXPECTED_FILL"].append(order_id)
        real_rows.append({
            "order_id": order_id, "fill_id": f"{order_id}-F0",
            "timestamp": start + pd.Timedelta(days=5 + j), "symbol": "ETHUSDT",
            "side": "BUY", "qty": 0.25, "price": 3010.0, "fee": round(0.25 * 3010.0 * FEE_RATE, 6),
        })

    return pd.DataFrame(sim_rows), pd.DataFrame(real_rows), truth


if __name__ == "__main__":
    sim, real, truth = generate()
    sim.to_csv("data/simulated_trades.csv", index=False)
    real.to_csv("data/exchange_fills.csv", index=False)
    print(f"Saved {len(sim)} simulated orders and {len(real)} exchange fills to data/")
