# Finance & Trading Analytics Portfolio

Three self-contained Python projects. Each has its own README, sample data, CLI and tests.

| Project | What it shows | Relevant for |
|---|---|---|
| [pnl-reconciliation](pnl-reconciliation/) | Reconciles backtest trades vs. real exchange fills; splits the P&L gap exactly into slippage, fill and fee effects | Trading ops, middle office, P&L control |
| [walk-forward-backtest](walk-forward-backtest/) | Walk-forward out-of-sample testing, pre-registered pass/fail gates, regime analysis, parameter sweep | Quant / algo-trading analyst, risk |
| [month-end-close](month-end-close/) | Bank reconciliation with proposed adjusting entries + SQL ledger controls (trial balance, duplicates, suspense) | R2R / GL accounting, banking operations |

Common approach: every sample-data generator **adds known problems on purpose**, and the
tests check that each one is found and nothing else is flagged.

```bash
cd <project> && pip install -r requirements.txt && python -m pytest -q
```
