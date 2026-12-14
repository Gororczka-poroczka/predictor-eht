"""Reconcile simulated trades against real exchange fills.

Every order ends up with one status, and the cash difference between
"what we expected" and "what happened" is split exactly into three parts:

    total_diff = price_effect + qty_effect + fee_effect

    price_effect = -sign * real_qty * (real_price - sim_price)   # slippage
    qty_effect   = -sign * (real_qty - sim_qty) * sim_price      # partial / missing fills
    fee_effect   = -(real_fee - sim_fee)                         # fee differences

where sign = +1 for BUY and -1 for SELL (buying spends cash).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Tolerances:
    slippage_bps: float = 10.0     # flag fills worse than this vs. simulated price
    fee_rel: float = 0.05          # flag fees >5% different from expected
    qty_rel: float = 1e-6          # quantities must match (allowing for rounding)


def aggregate_fills(fills: pd.DataFrame) -> pd.DataFrame:
    """Collapse partial fills into one row per order (VWAP price, total qty and fee)."""
    f = fills.assign(notional=fills["qty"] * fills["price"])
    agg = f.groupby("order_id").agg(
        symbol=("symbol", "first"), side=("side", "first"),
        first_fill=("timestamp", "min"), n_fills=("fill_id", "count"),
        qty=("qty", "sum"), notional=("notional", "sum"), fee=("fee", "sum"),
    )
    agg["price"] = agg["notional"] / agg["qty"]
    return agg.drop(columns="notional").reset_index()


def reconcile(sim: pd.DataFrame, fills: pd.DataFrame, tol: Tolerances = Tolerances()) -> pd.DataFrame:
    real = aggregate_fills(fills)
    df = sim.merge(real, on="order_id", how="outer", suffixes=("_sim", "_real"), indicator=True)

    # columns that exist on both sides: take whichever is present
    for col in ("symbol", "side"):
        df[col] = df[f"{col}_sim"].fillna(df[f"{col}_real"])
    df["timestamp"] = df["timestamp"].fillna(df["first_fill"])
    df["n_fills"] = df["n_fills"].fillna(0).astype(int)
    for col in ("qty", "price", "fee"):
        df[f"{col}_sim"] = df[f"{col}_sim"].fillna(0.0)
        df[f"{col}_real"] = df[f"{col}_real"].fillna(0.0)

    sign = np.where(df["side"] == "BUY", 1.0, -1.0)
    df["sim_cash"] = -sign * df["qty_sim"] * df["price_sim"] - df["fee_sim"]
    df["real_cash"] = -sign * df["qty_real"] * df["price_real"] - df["fee_real"]
    df["total_diff"] = df["real_cash"] - df["sim_cash"]

    ref_price = np.where(df["price_sim"] > 0, df["price_sim"], df["price_real"])
    df["price_effect"] = np.where(df["_merge"] == "both",
                                  -sign * df["qty_real"] * (df["price_real"] - df["price_sim"]), 0.0)
    df["qty_effect"] = -sign * (df["qty_real"] - df["qty_sim"]) * ref_price
    df["fee_effect"] = -(df["fee_real"] - df["fee_sim"])

    # slippage in bps, positive = worse for us
    with np.errstate(divide="ignore", invalid="ignore"):
        df["slippage_bps"] = np.where(
            df["_merge"] == "both",
            sign * (df["price_real"] - df["price_sim"]) / df["price_sim"] * 10_000, np.nan)
        expected_fee = df["fee_sim"] * np.where(df["qty_sim"] > 0, df["qty_real"] / df["qty_sim"], 0)
        df["fee_rel_diff"] = np.where(expected_fee > 0, df["fee_real"] / expected_fee - 1, np.nan)

    df["status"] = df.apply(lambda r: _classify(r, tol), axis=1)
    cols = ["order_id", "symbol", "side", "status", "timestamp", "n_fills",
            "qty_sim", "qty_real", "price_sim", "price_real", "slippage_bps",
            "fee_sim", "fee_real", "sim_cash", "real_cash", "total_diff",
            "price_effect", "qty_effect", "fee_effect"]
    return df[cols].sort_values("order_id").reset_index(drop=True)


def _classify(r: pd.Series, tol: Tolerances) -> str:
    if r["_merge"] == "left_only":
        return "MISSING_ON_EXCHANGE"
    if r["_merge"] == "right_only":
        return "UNEXPECTED_FILL"
    if abs(r["qty_real"] - r["qty_sim"]) > tol.qty_rel * max(r["qty_sim"], 1e-12) + 1e-6:
        return "PARTIAL_FILL"
    if r["slippage_bps"] > tol.slippage_bps:
        return "HIGH_SLIPPAGE"
    if abs(r["fee_rel_diff"]) > tol.fee_rel:
        return "FEE_MISMATCH"
    return "MATCHED"


def summarize(recon: pd.DataFrame) -> pd.DataFrame:
    by_status = recon.groupby("status").agg(
        orders=("order_id", "count"),
        total_diff=("total_diff", "sum"),
        price_effect=("price_effect", "sum"),
        qty_effect=("qty_effect", "sum"),
        fee_effect=("fee_effect", "sum"),
    )
    by_status.loc["TOTAL"] = by_status.sum()
    return by_status.round(2)


def position_breaks(recon: pd.DataFrame) -> pd.DataFrame:
    """Net position per symbol on each side: any difference is an open break."""
    sign = np.where(recon["side"] == "BUY", 1.0, -1.0)
    pos = pd.DataFrame({"symbol": recon["symbol"],
                        "position_sim": sign * recon["qty_sim"],
                        "position_real": sign * recon["qty_real"]})
    out = pos.groupby("symbol").sum()
    out["break"] = out["position_real"] - out["position_sim"]
    return out.round(6)
