# Trade & P&L Reconciliation: backtest vs. exchange

A backtest says a strategy made money. The exchange statement says something else.
This tool finds out **which orders** differ, **why** (missing order, partial fill,
slippage, fee tier), and **how much each cause costs**.

I built it while running automated strategies live: simulated and real results
drifted apart, and I needed to know whether the cause was the strategy or the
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

Run on the bundled sample data (400 orders, 780 fills, with known breaks injected):

```
P&L difference (real - simulated), USDT, by status:

                     orders  total_diff  price_effect  qty_effect  fee_effect
FEE_MISMATCH            9.0      -28.16         -2.61        0.00      -25.56
HIGH_SLIPPAGE          17.0     -188.18       -188.16        0.00       -0.02
MATCHED               354.0     -152.36       -152.35       -0.00       -0.01
MISSING_ON_EXCHANGE     9.0   -16138.05          0.00   -16163.90       25.85
PARTIAL_FILL           11.0     4155.37         -3.34     4144.33       14.38
UNEXPECTED_FILL         3.0    -2259.76          0.00    -2257.50       -2.26
TOTAL                 403.0   -14611.15       -346.46   -14277.07       12.38

49 exceptions out of 403 orders
```

How to read it:
* **Execution cost** of matched orders: −152 USDT of normal slippage, which is the realistic cost the backtest ignored.
* **17 orders with high slippage** cost more than all 354 normal orders together, so they are worth investigating first.
* A **wrong fee tier** on 9 orders cost 25.6 USDT in fees.
* Quantity breaks (missing or partial fills, unexpected trades) show up as cash differences **and** as position breaks. Their P&L impact depends on where the position is closed, so they go to an operations follow-up rather than being "booked" as a loss.

## Run it

```bash
pip install -r requirements.txt
python -m pnl_recon.generate            # writes sample CSVs to data/
python -m pnl_recon --sim data/simulated_trades.csv --fills data/exchange_fills.csv --out report.xlsx
python -m pytest -q                     # 9 tests
```

Options: `--slippage-bps 10` (threshold), `--fee-tolerance 0.05` (5% relative).

### Input format

`simulated_trades.csv`: `order_id, timestamp, symbol, side, qty, price, fee`
`exchange_fills.csv`: `order_id, fill_id, timestamp, symbol, side, qty, price, fee`

Most exchange APIs can export these columns directly (e.g. Binance `myTrades`).

## Tests

The generator plants each type of break on known orders. The tests check that:
* every planted break is found **and nothing else is flagged** (no false positives),
* the three effects add up exactly to the total difference,
* partial fills are volume-weighted correctly,
* sign conventions are right for sells (selling below the simulated price is a loss).

## Stack
Python · pandas · NumPy · openpyxl · pytest
