"""Command line entry point.

    python -m pnl_recon --sim data/simulated_trades.csv --fills data/exchange_fills.csv --out report.xlsx
"""
from __future__ import annotations

import argparse

import pandas as pd

from .reconcile import Tolerances, position_breaks, reconcile, summarize


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Reconcile simulated trades vs exchange fills")
    ap.add_argument("--sim", required=True, help="CSV of simulated/backtest orders")
    ap.add_argument("--fills", required=True, help="CSV of exchange fills")
    ap.add_argument("--out", default="reconciliation_report.xlsx")
    ap.add_argument("--slippage-bps", type=float, default=10.0)
    ap.add_argument("--fee-tolerance", type=float, default=0.05)
    args = ap.parse_args(argv)

    sim = pd.read_csv(args.sim, parse_dates=["timestamp"])
    fills = pd.read_csv(args.fills, parse_dates=["timestamp"])
    recon = reconcile(sim, fills, Tolerances(args.slippage_bps, args.fee_tolerance))
    summary = summarize(recon)
    breaks = position_breaks(recon)
    exceptions = recon[recon["status"] != "MATCHED"]

    with pd.ExcelWriter(args.out) as xl:
        summary.to_excel(xl, sheet_name="Summary")
        exceptions.to_excel(xl, sheet_name="Exceptions", index=False)
        breaks.to_excel(xl, sheet_name="Position breaks")
        recon.to_excel(xl, sheet_name="All orders", index=False)

    pd.set_option("display.width", 140)
    print("P&L difference (real - simulated), USDT, by status:\n")
    print(summary.to_string())
    print(f"\nPosition breaks:\n{breaks.to_string()}")
    print(f"\n{len(exceptions)} exceptions out of {len(recon)} orders -> {args.out}")


if __name__ == "__main__":
    main()
