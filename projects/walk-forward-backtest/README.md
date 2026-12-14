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
$ python main.py
Train 730 days, test 182 days, 6 windows, costs 10 bps

Out-of-sample result vs buy & hold (same period):
                strategy  buy & hold
total_return       0.406       2.300
sharpe             0.487       1.050
max_drawdown      -0.353      -0.363
time_in_market     0.636

Windows (parameters chosen on train, tested on the next unseen period):
test_start  fast  slow  train_sharpe  test_sharpe  test_return  buyhold_return
2022-07-19    30   100        -0.534       -1.274       -0.117          -0.250
2023-01-17     5   100        -0.547        1.219        0.211           0.346
2023-07-18     5    50         0.304        0.398        0.039           0.218
2024-01-16     5   200         0.762        1.239        0.233           0.405
2024-07-16     5   200         0.981        0.179       -0.021           0.393
2025-01-14     5    50         0.997        0.435        0.049           0.372

By market regime (out-of-sample):
          days  strategy_sharpe  buyhold_sharpe  strategy_return  buyhold_return
bear       112            0.000           0.590            0.000           0.052
bull       407            0.455           0.683            0.123           0.279
sideways   573            0.587           1.404            0.252           1.453

Decision gates (fixed before the test):
  [FAIL] oos_sharpe                   0.487 >= 0.5    Worth the risk of running it
  [FAIL] oos_max_drawdown            -0.353 >= -0.35  Drawdown I could accept
  [PASS] pct_windows_positive         0.667 >= 0.5    Profit is not from one lucky period
  [PASS] sharpe_kept_out_of_sample    1.488 >= 0.4    Keeps at least 40% of train Sharpe
  [FAIL] sharpe_vs_buyhold           -0.563 > 0.0     Better risk-adjusted than buy & hold

VERDICT: REJECT, do not trade this
```

![Out-of-sample equity](results/equity_oos.png)
![Parameter sweep](results/param_sweep.png)

### What the result means

The strategy made money out-of-sample (+41%), and 4 of 6 test periods were
positive. A simple backtest would call that a success. The gates fixed before
the test still **reject** it:

* Buy & hold made +230% in the same period with a similar drawdown, so the strategy
  added risk management but **lost most of the upside**.
* The regime table shows where: in sideways markets the moving averages cross
  back and forth, the strategy pays costs and misses rebounds (Sharpe 0.59 vs 1.40).
* In the first window the parameters chosen on train had a **negative** train
  Sharpe. Choosing "the least bad" parameters still lost money, so a better rule
  would be to stay in cash when nothing works on train.
* The sweep heatmap has no stable area of good parameters, so tuning more would
  only be overfitting.

## Design decisions that prevent false results

| Risk | How it's handled | Test |
|---|---|---|
| Look-ahead bias | Signal on close *t*, position from *t+1* | `test_no_lookahead` changes future prices and asserts past positions are identical |
| Train/test leakage | Test window always starts after its train window ends; OOS periods never overlap | `test_test_periods_do_not_overlap` |
| Ignoring costs | Cost charged on every unit of turnover | `test_costs` |
| Regime label uses future | Past 90-day return, shifted one day | `test_regime_uses_only_past` |
| Moving the goalposts | Gates in a file, written before the run | |

## Run it

```bash
pip install -r requirements.txt
python main.py                         # generated prices (works offline, same result every time)
python main.py --ticker ETH-USD        # real data from Yahoo Finance
python main.py --csv prices.csv        # any CSV with Date, Close
python main.py --ticker SPY --days-per-year 252 --train 504 --test 126
python -m pytest -q                    # 7 tests
```

Outputs go to `results/`: `windows.csv`, `regimes.csv`, `equity_oos.png`, `param_sweep.png`.

## Files

```
data.py           load prices from CSV / Yahoo, or generate them
strategy.py       positions, returns after costs, Sharpe, drawdown
walk_forward.py   train -> test loop, parameter sweep, market regimes
main.py           command line, decision gates, report and charts
gates.json        pass/fail rules, written before running the test
tests/            pytest tests
```

## Stack
Python · pandas · NumPy · matplotlib · pytest
