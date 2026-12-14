import pandas as pd


def combine_fills(fills):
    fills = fills.copy()
    fills["notional"] = fills["qty"] * fills["price"]

    orders = fills.groupby("order_id").agg(
        symbol=("symbol", "first"),
        side=("side", "first"),
        first_fill=("timestamp", "min"),
        n_fills=("fill_id", "count"),
        qty=("qty", "sum"),
        notional=("notional", "sum"),
        fee=("fee", "sum"),
    )
    orders["price"] = orders["notional"] / orders["qty"]
    orders = orders.drop(columns="notional")
    return orders.reset_index()


def get_status(row, max_slippage_bps, max_fee_diff):
    if row["_merge"] == "left_only":
        return "MISSING_ON_EXCHANGE"
    if row["_merge"] == "right_only":
        return "UNEXPECTED_FILL"
    if abs(row["qty_real"] - row["qty_sim"]) > 0.0001 * row["qty_sim"]:
        return "PARTIAL_FILL"
    if row["slippage_bps"] > max_slippage_bps:
        return "HIGH_SLIPPAGE"
    if abs(row["fee_real"] / row["fee_sim"] - 1) > max_fee_diff:
        return "FEE_MISMATCH"
    return "MATCHED"


def reconcile(sim, fills, max_slippage_bps=10, max_fee_diff=0.05):
    real = combine_fills(fills)
    df = sim.merge(real, on="order_id", how="outer", suffixes=("_sim", "_real"), indicator=True)

    df["symbol"] = df["symbol_sim"].fillna(df["symbol_real"])
    df["side"] = df["side_sim"].fillna(df["side_real"])
    df["timestamp"] = df["timestamp"].fillna(df["first_fill"])
    df["n_fills"] = df["n_fills"].fillna(0).astype(int)

    for col in ["qty_sim", "price_sim", "fee_sim", "qty_real", "price_real", "fee_real"]:
        df[col] = df[col].fillna(0.0)

    df["sign"] = 1.0
    df.loc[df["side"] == "SELL", "sign"] = -1.0

    df["sim_cash"] = -df["sign"] * df["qty_sim"] * df["price_sim"] - df["fee_sim"]
    df["real_cash"] = -df["sign"] * df["qty_real"] * df["price_real"] - df["fee_real"]
    df["total_diff"] = df["real_cash"] - df["sim_cash"]

    both = df["_merge"] == "both"
    ref_price = df["price_sim"].where(df["price_sim"] > 0, df["price_real"])

    df["price_effect"] = 0.0
    df.loc[both, "price_effect"] = -df["sign"] * df["qty_real"] * (df["price_real"] - df["price_sim"])
    df["qty_effect"] = -df["sign"] * (df["qty_real"] - df["qty_sim"]) * ref_price
    df["fee_effect"] = -(df["fee_real"] - df["fee_sim"])

    df["slippage_bps"] = None
    df.loc[both, "slippage_bps"] = (
        df["sign"] * (df["price_real"] - df["price_sim"]) / df["price_sim"] * 10000
    )
    df["slippage_bps"] = df["slippage_bps"].astype(float)

    df["status"] = df.apply(get_status, axis=1, args=(max_slippage_bps, max_fee_diff))

    columns = [
        "order_id", "symbol", "side", "status", "timestamp", "n_fills",
        "qty_sim", "qty_real", "price_sim", "price_real", "slippage_bps",
        "fee_sim", "fee_real", "sim_cash", "real_cash", "total_diff",
        "price_effect", "qty_effect", "fee_effect",
    ]
    return df[columns].sort_values("order_id").reset_index(drop=True)


def summary_by_status(result):
    summary = result.groupby("status").agg(
        orders=("order_id", "count"),
        total_diff=("total_diff", "sum"),
        price_effect=("price_effect", "sum"),
        qty_effect=("qty_effect", "sum"),
        fee_effect=("fee_effect", "sum"),
    )
    summary.loc["TOTAL"] = summary.sum()
    return summary.round(2)


def position_breaks(result):
    sign = result["side"].map({"BUY": 1.0, "SELL": -1.0})
    positions = pd.DataFrame({
        "symbol": result["symbol"],
        "position_sim": sign * result["qty_sim"],
        "position_real": sign * result["qty_real"],
    })
    positions = positions.groupby("symbol").sum()
    positions["break"] = positions["position_real"] - positions["position_sim"]
    return positions.round(6)
