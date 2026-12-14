# Trade & P&L Reconciliation: backtest vs. exchange

A backtest says a strategy made money. The exchange statement says something else.
This tool finds out **which orders** differ, **why** (missing order, partial fill,
slippage, fee tier), and **how much each cause costs**.

I built it while running automated strategies live: simulated and real results
were different, and I needed to know if the reason was the strategy or the
execution.

## What it does

1. Collapses the exchange's partial fills into one row per order (volume-weighted average price, total qty and fee).
2. Matches simulated orders to real ones on `order_id` with a full outer join, so nothing is dropped.
3. Gives every order exactly one status:

| Status | Meaning |
|---|---|
| `MATCHED` | Qty equal, slippage and fee within tolerance |
| `MISSING_ON_EXCHANGE` | Backtest traded, exchange has nothing (rejected or never sent) |
| `UNEXPECTED_FILL` | Exchange has a fill the strategy never placed (manual trade, duplicate bot) |
| `PARTIAL_FILL` | Filled quantity ≠ intended quantity |
| `HIGH_SLIPPAGE` | Average price worse than simulated by more than N bps |
| `FEE_MISMATCH` | Fee differs from the expected rate (wrong fee tier, BNB discount off, etc.) |

4. **Attributes the cash difference exactly** (it adds up to the cent, and a test checks this):

```
total_diff   = price_effect + qty_effect + fee_effect
price_effect = -sign · real_qty · (real_price − sim_price)     # slippage
qty_effect   = -sign · (real_qty − sim_qty) · sim_price        # missing / partial fills
fee_effect   = −(real_fee − sim_fee)
sign = +1 BUY, −1 SELL
```

5. Shows **position breaks** per symbol: the inventory the strategy *thinks* it has vs. what it really holds.
6. Writes an Excel report with four sheets: Summary, Exceptions, Position breaks, All orders.

## Example output

Run on the sample data (400 orders, 580 fills, with known problems added on purpose):

```
P&L difference (real - simulated), USDT, by status:

                     orders  total_diff  price_effect  qty_effect  fee_effect
FEE_MISMATCH            8.0      -29.97         -6.17        0.00      -23.80
HIGH_SLIPPAGE          15.0     -181.30       -181.23       -0.00       -0.07
MATCHED               357.0     -226.45       -226.41        0.00       -0.04
MISSING_ON_EXCHANGE     8.0     1982.21          0.00     1964.96       17.25
PARTIAL_FILL           12.0    -7824.05         -2.89    -7833.09       11.93
UNEXPECTED_FILL         3.0    -2259.76          0.00    -2257.50       -2.26
TOTAL                 403.0    -8539.32       -416.70    -8125.64        3.01

46 exceptions out of 403 orders
```

How to read it:
* **Execution cost** of matched orders: −226 USDT of normal slippage, which is the realistic cost the backtest ignored.
* **15 orders with high slippage** cost almost as much as all 357 normal orders together, so they are worth checking first.
* A **wrong fee tier** on 8 orders cost 23.8 USDT in extra fees.
* Quantity breaks (missing or partial fills, unexpected trades) show up as cash differences **and** as position breaks. Their P&L impact depends on where the position is closed, so they go to an operations follow-up rather than being "booked" as a loss.

## Run it

```bash
pip install -r requirements.txt
python generate_data.py                 # writes sample CSVs to data/
python main.py --sim data/simulated_trades.csv --fills data/exchange_fills.csv --out report.xlsx
python -m pytest -q                     # 9 tests
```

Options: `--slippage-bps 10` (threshold), `--fee-tolerance 0.05` (5% relative).

### Input format

`simulated_trades.csv`: `order_id, timestamp, symbol, side, qty, price, fee`
`exchange_fills.csv`: `order_id, fill_id, timestamp, symbol, side, qty, price, fee`

Most exchange APIs can export these columns directly (e.g. Binance `myTrades`).

## Tests

The data generator adds each type of problem to known orders. The tests check that:
* every added problem is found **and nothing else is flagged** (no false positives),
* the three effects add up exactly to the total difference,
* partial fills are volume-weighted correctly,
* sign conventions are right for sells (selling below the simulated price is a loss).

## Stack
Python · pandas · NumPy · openpyxl · pytest

## Files

```
generate_data.py   creates sample data with known problems
reconcile.py       matching, statuses, P&L split, position breaks
main.py            command line + Excel report
tests/             pytest tests
```
