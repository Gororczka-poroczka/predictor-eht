import argparse
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from data import load_csv, load_yahoo, make_fake_prices
from strategy import stats
from walk_forward import results_by_regime, walk_forward

matplotlib.use("Agg")


def check_gates(gates, values):
    results = []
    all_passed = True
    for gate in gates:
        value = values[gate["metric"]]
        if gate["op"] == ">=":
            passed = value >= gate["threshold"]
        elif gate["op"] == ">":
            passed = value > gate["threshold"]
        elif gate["op"] == "<=":
            passed = value <= gate["threshold"]
        else:
            passed = value < gate["threshold"]
        if not passed:
            all_passed = False
        results.append({**gate, "value": value, "passed": passed})
    return all_passed, results


def save_charts(result, prices, folder):
    strategy_equity = (1 + result["returns"]).cumprod()
    market_equity = prices.loc[strategy_equity.index] / prices.loc[strategy_equity.index].iloc[0]

    plt.figure(figsize=(11, 4.5))
    plt.plot(strategy_equity, label="Strategy (walk-forward, out-of-sample)", linewidth=2)
    plt.plot(market_equity, label="Buy & hold", alpha=0.6)
    for date in result["windows"]["test_start"]:
        plt.axvline(date, color="grey", linewidth=0.5, linestyle=":")
    plt.title("Out-of-sample equity (dotted lines = new parameters chosen)")
    plt.ylabel("Equity (start = 1.0)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{folder}/equity_oos.png", dpi=120)
    plt.close()

    table = result["sweep"].pivot(index="fast", columns="slow", values="sharpe")
    plt.figure(figsize=(6, 4))
    plt.imshow(table.values, cmap="RdYlGn")
    plt.xticks(range(len(table.columns)), table.columns)
    plt.yticks(range(len(table.index)), table.index)
    for i in range(len(table.index)):
        for j in range(len(table.columns)):
            plt.text(j, i, f"{table.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.xlabel("slow MA")
    plt.ylabel("fast MA")
    plt.title("Parameter sweep: Sharpe on full history")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(f"{folder}/param_sweep.png", dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Walk-forward backtest with decision gates")
    parser.add_argument("--ticker", help="Yahoo Finance ticker, for example ETH-USD")
    parser.add_argument("--csv", help="CSV file with Date and Close columns")
    parser.add_argument("--train", type=int, default=730)
    parser.add_argument("--test", type=int, default=182)
    parser.add_argument("--cost-bps", type=float, default=10)
    parser.add_argument("--days-per-year", type=int, default=365)
    parser.add_argument("--gates", default="gates.json")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    if args.ticker:
        prices = load_yahoo(args.ticker)
        name = args.ticker
    elif args.csv:
        prices = load_csv(args.csv)
        name = args.csv
    else:
        prices = make_fake_prices()
        name = "generated prices with bull/bear/sideways regimes"

    days = args.days_per_year
    result = walk_forward(prices, args.train, args.test, args.cost_bps, days)
    windows = result["windows"]
    oos_returns = result["returns"]
    market_returns = prices.pct_change().loc[oos_returns.index]

    strategy_stats = stats(oos_returns, days)
    strategy_stats["time_in_market"] = result["positions"].mean()
    market_stats = stats(market_returns, days)

    mean_train_sharpe = windows["train_sharpe"].mean()
    if mean_train_sharpe > 0:
        keep_ratio = strategy_stats["sharpe"] / mean_train_sharpe
    else:
        keep_ratio = -1.0

    values = {
        "oos_sharpe": strategy_stats["sharpe"],
        "oos_max_drawdown": strategy_stats["max_drawdown"],
        "pct_windows_positive": (windows["test_return"] > 0).mean(),
        "sharpe_kept_out_of_sample": keep_ratio,
        "sharpe_vs_buyhold": strategy_stats["sharpe"] - market_stats["sharpe"],
    }

    with open(args.gates) as f:
        gates = json.load(f)["gates"]
    passed, gate_results = check_gates(gates, values)
    regimes = results_by_regime(oos_returns, prices, days)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", "{:,.3f}".format)

    print(f"Data: {name}, {prices.index[0].date()} to {prices.index[-1].date()} ({len(prices)} days)")
    print(f"Train {args.train} days, test {args.test} days, {len(windows)} windows, costs {args.cost_bps} bps\n")
    print("Out-of-sample result vs buy & hold (same period):")
    print(pd.DataFrame({"strategy": strategy_stats, "buy & hold": market_stats}), "\n")
    print("Windows (parameters chosen on train, tested on the next unseen period):")
    print(windows[["test_start", "fast", "slow", "train_sharpe", "test_sharpe",
                   "test_return", "buyhold_return"]].to_string(index=False), "\n")
    print("By market regime (out-of-sample):")
    print(regimes, "\n")
    print("Decision gates (fixed before the test):")
    for g in gate_results:
        mark = "PASS" if g["passed"] else "FAIL"
        print(f"  [{mark}] {g['metric']:<26} {g['value']:>7.3f} {g['op']} {g['threshold']:<6} {g['why']}")

    if passed:
        print("\nVERDICT: PASS, go to paper trading")
    else:
        print("\nVERDICT: REJECT, do not trade this")

    os.makedirs(args.out, exist_ok=True)
    windows.to_csv(f"{args.out}/windows.csv", index=False)
    regimes.to_csv(f"{args.out}/regimes.csv")
    save_charts(result, prices, args.out)
    print(f"Charts and tables saved to {args.out}/")


if __name__ == "__main__":
    main()
