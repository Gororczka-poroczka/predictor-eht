"""python -m wfbt [--synthetic | --ticker ETH-USD | --csv prices.csv] [--out results/]"""
from __future__ import annotations

import argparse
import json
import pathlib

import pandas as pd

from . import data, gates, regimes
from .metrics import summary
from .walkforward import walk_forward


def main(argv=None):
    ap = argparse.ArgumentParser(description="Walk-forward backtest with pre-registered gates")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--ticker", help="Yahoo Finance ticker, e.g. ETH-USD (needs yfinance)")
    src.add_argument("--csv", help="CSV with Date and Close columns")
    ap.add_argument("--train", type=int, default=730, help="train window, bars")
    ap.add_argument("--test", type=int, default=182, help="test window, bars")
    ap.add_argument("--cost-bps", type=float, default=10.0, help="fee + slippage per trade")
    ap.add_argument("--periods", type=int, default=365, help="bars per year (365 crypto, 252 stocks)")
    ap.add_argument("--gates", default=str(pathlib.Path(__file__).parents[1] / "gates.json"))
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    if a.ticker:
        prices, name = data.fetch_yahoo(a.ticker), a.ticker
    elif a.csv:
        prices, name = data.load_csv(a.csv), a.csv
    else:
        prices, _ = data.synthetic()
        name = "synthetic regime-switching series (seed 42)"

    wf = walk_forward(prices, train=a.train, test=a.test, cost_bps=a.cost_bps, periods=a.periods)
    asset_r = prices.pct_change().fillna(0.0)
    oos = summary(wf.oos_returns, a.periods, wf.oos_positions)
    bh = summary(asset_r.loc[wf.oos_returns.index], a.periods)
    best_hindsight = wf.grid_full_period.sort_values("sharpe").iloc[-1]

    stats = {
        "oos_sharpe": oos["sharpe"],
        "oos_max_drawdown": oos["max_drawdown"],
        "pct_windows_positive": float((wf.windows["oos_return"] > 0).mean()),
        # ratio is meaningless if in-sample Sharpe was not positive -> counts as a fail
        "sharpe_degradation": (oos["sharpe"] / mean_is) if (mean_is := wf.windows["is_sharpe"].mean()) > 0
                              else float("-inf"),
        "sharpe_vs_buyhold": oos["sharpe"] - bh["sharpe"],
    }
    passed, gate_rows = gates.evaluate(gates.load(a.gates), stats)
    reg = regimes.by_regime(wf.oos_returns, asset_r, regimes.label(prices), a.periods)

    # ---------- report ----------
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"Data: {name}  |  {prices.index[0].date()} -> {prices.index[-1].date()}  ({len(prices)} bars)")
    print(f"Walk-forward: train {a.train}, test {a.test}, {len(wf.windows)} windows, cost {a.cost_bps} bps\n")
    print("Out-of-sample vs buy & hold (same period):")
    print(pd.DataFrame({"strategy (OOS)": oos, "buy & hold": bh}).to_string(), "\n")
    print("Windows (params chosen on train, scored on the next unseen test window):")
    print(wf.windows[["test_start", "fast", "slow", "is_sharpe", "oos_sharpe",
                      "oos_return", "buyhold_return"]].to_string(index=False), "\n")
    print(f"Hindsight check: best params on full history = {int(best_hindsight.fast)}/"
          f"{int(best_hindsight.slow)} with Sharpe {best_hindsight.sharpe:.2f}, "
          f"walk-forward OOS Sharpe = {oos['sharpe']:.2f}\n")
    print("By market regime (OOS):")
    print(reg.to_string(), "\n")
    print("Pre-registered decision gates:")
    for g in gate_rows:
        mark = "PASS" if g["passed"] else "FAIL"
        print(f"  [{mark}] {g['metric']:<22} {g['value']:>7.3f} {g['op']} {g['threshold']:<6}  {g['why']}")
    print(f"\nVERDICT: {'PROCEED to paper trading' if passed else 'REJECT: do not deploy'}")

    # ---------- files ----------
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wf.windows.to_csv(out / "windows.csv", index=False)
    reg.to_csv(out / "regimes.csv")
    (out / "gates_result.json").write_text(json.dumps(
        {"passed": passed, "stats": stats, "gates": gate_rows}, indent=2, default=str))
    _charts(wf, asset_r, out)
    print(f"Charts and tables written to {out}/")


def _charts(wf, asset_r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.5))
    (1 + wf.oos_returns).cumprod().plot(ax=ax, label="Strategy (walk-forward OOS)", lw=2)
    (1 + asset_r.loc[wf.oos_returns.index]).cumprod().plot(ax=ax, label="Buy & hold", alpha=.6)
    for d in wf.windows["test_start"]:
        ax.axvline(d, color="grey", lw=.5, ls=":")
    ax.set_yscale("log"); ax.set_ylabel("Equity (log)"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("Out-of-sample equity: dotted lines = re-optimisation dates")
    fig.tight_layout(); fig.savefig(out / "equity_oos.png", dpi=120); plt.close(fig)

    heat = wf.grid_full_period.pivot(index="fast", columns="slow", values="sharpe")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(heat.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(heat.columns)), heat.columns); ax.set_yticks(range(len(heat.index)), heat.index)
    ax.set_xlabel("slow MA"); ax.set_ylabel("fast MA"); ax.set_title("Parameter sweep: full-period Sharpe")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            if pd.notna(heat.values[i, j]):
                ax.text(j, i, f"{heat.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "param_sweep.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
