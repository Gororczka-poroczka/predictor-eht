import argparse

import pandas as pd

from reconcile import position_breaks, reconcile, summary_by_status


def main():
    parser = argparse.ArgumentParser(description="Reconcile simulated trades vs exchange fills")
    parser.add_argument("--sim", default="data/simulated_trades.csv")
    parser.add_argument("--fills", default="data/exchange_fills.csv")
    parser.add_argument("--out", default="reconciliation_report.xlsx")
    parser.add_argument("--slippage-bps", type=float, default=10)
    parser.add_argument("--fee-tolerance", type=float, default=0.05)
    args = parser.parse_args()

    sim = pd.read_csv(args.sim, parse_dates=["timestamp"])
    fills = pd.read_csv(args.fills, parse_dates=["timestamp"])

    result = reconcile(sim, fills, args.slippage_bps, args.fee_tolerance)
    summary = summary_by_status(result)
    breaks = position_breaks(result)
    exceptions = result[result["status"] != "MATCHED"]

    with pd.ExcelWriter(args.out) as writer:
        summary.to_excel(writer, sheet_name="Summary")
        exceptions.to_excel(writer, sheet_name="Exceptions", index=False)
        breaks.to_excel(writer, sheet_name="Position breaks")
        result.to_excel(writer, sheet_name="All orders", index=False)

    pd.set_option("display.width", 140)
    print("P&L difference (real - simulated), USDT, by status:\n")
    print(summary)
    print("\nPosition breaks:")
    print(breaks)
    print(f"\n{len(exceptions)} exceptions out of {len(result)} orders -> {args.out}")


if __name__ == "__main__":
    main()
