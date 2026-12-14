# Walk-Forward Backtester with Pre-Registered Decision Gates

Most backtests lie: they pick the parameters that worked best on the whole
history and then report how well those parameters worked on that same history.
This project tests a trading strategy the way it would actually be run:

* **Walk-forward, out-of-sample.** Parameters are chosen on a training window and then traded on the *next, unseen* window. Then the window rolls forward and the process repeats.
* **Pre-registered decision gates.** The pass/fail criteria live in [`gates.json`](gates.json) and are written *before* the run. The strategy either clears them or it is rejected. No moving the goalposts.
* **Regime analysis.** Results are split into bull / bear / sideways markets, so it is clear *where* the strategy earns and loses money.
* **Parameter sweep.** A heatmap of every parameter combination shows whether performance is a stable plateau or a single lucky spike.
* **Costs included.** Fees and slippage are charged on every position change (10 bps default).

The strategy itself is intentionally simple (a moving-average crossover, long or cash),
because the point of the project is the **testing methodology**, not the signal.
Any strategy that turns prices into positions can be plugged in.

## Example run

```
$ python -m wfbt
Walk-forward: train 730, test 182, 6 windows, cost 10.0 bps

Out-of-sample vs buy & hold (same period):
                 strategy (OOS)  buy & hold
total_return              0.200      -0.176
sharpe                    0.359       0.241
max_drawdown             -0.472      -0.715
time_in_market            0.518

Windows (params chosen on train, scored on the next unseen test window):
test_start  fast  slow  is_sharpe  oos_sharpe  oos_return  buyhold_return
2022-07-19    10   200     -0.614       0.000       0.000          -0.609
2023-01-17    10   200     -0.452       0.460       0.050           0.259
2023-07-18    10   200      0.097       1.137       0.254           0.254
2024-01-16    10   200      0.602      -0.860      -0.206          -0.071
2024-07-16     5    50      0.530       0.625       0.095           0.049
2025-01-14     5    50      1.035       0.435       0.049           0.372

By market regime (OOS):
          days  strategy_sharpe  buyhold_sharpe
bear       396            0.845           0.185
bull       360            0.701           0.988
sideways   336           -0.615          -0.635

Pre-registered decision gates:
  [FAIL] oos_sharpe               0.359 >= 0.5     Worth the operational risk of running it
  [FAIL] oos_max_drawdown        -0.472 >= -0.35   Drawdown we could sit through
  [PASS] pct_windows_positive     0.667 >= 0.5     Edge is not concentrated in one lucky window
  [PASS] sharpe_degradation       1.800 >= 0.4     OOS keeps >= 40% of in-sample Sharpe
  [PASS] sharpe_vs_buyhold        0.118 > 0.0      Better risk-adjusted than buy & hold

VERDICT: REJECT: do not deploy
```

![Out-of-sample equity](results/equity_oos.png)
![Parameter sweep](results/param_sweep.png)

### Reading the result

The strategy **beat buy & hold** (+20% vs −18%, and a smaller drawdown), and a naive
backtest would have stopped there. The pre-registered gates still **reject** it:

* A Sharpe of 0.36 is below the bar set in advance.
* A 47% drawdown is more than we said we could tolerate.
* The regime table explains why. The strategy protects capital in bear markets
  (Sharpe 0.85 vs 0.19) but **lags in bull markets** and **loses in sideways
  markets**, where crossovers whipsaw and pay costs.
* The parameter heatmap is flat and low, with no robust plateau. Tuning the
  parameters harder would only be overfitting.

The useful conclusion is that this rule is a downside-protection overlay, not a
stand-alone strategy. Getting that kind of conclusion is what the framework is for.

## Design decisions that prevent false results

| Risk | How it's handled | Test |
|---|---|---|
| Look-ahead bias | Signal on close *t*, position from *t+1* | `test_no_lookahead_in_positions` changes future prices and asserts past positions are identical |
| Train/test leakage | Test window always starts after its train window ends; OOS periods never overlap | `test_test_windows_never_overlap_train` |
| Ignoring costs | Cost charged on every unit of turnover | `test_costs_charged_on_turnover` |
| Regime label uses future | Trailing return, shifted one day | `test_regime_label_uses_only_past` |
| Moving the goalposts | Gates in a file, written before the run | |

## Run it

```bash
pip install -r requirements.txt
python -m wfbt                         # synthetic regime-switching data (offline, reproducible)
python -m wfbt --ticker ETH-USD        # real data from Yahoo Finance
python -m wfbt --csv prices.csv        # any CSV with Date, Close
python -m wfbt --ticker SPY --periods 252 --train 504 --test 126   # stocks: 252 bars/year
python -m pytest -q                    # 7 tests
```

Outputs go to `results/`: `windows.csv`, `regimes.csv`, `gates_result.json`, `equity_oos.png`, `param_sweep.png`.

## Structure

```
wfbt/
  data.py         CSV / Yahoo / synthetic regime-switching prices
  strategy.py     positions (shifted 1 bar) and net returns after costs
  walkforward.py  rolling train -> test optimisation, OOS stitching
  regimes.py      bull / bear / sideways labels from past data only
  gates.py        pre-registered pass/fail criteria
  metrics.py      Sharpe, CAGR, max drawdown, volatility
gates.json        the criteria, fixed before running
```

## Stack
Python · pandas · NumPy · matplotlib · pytest
