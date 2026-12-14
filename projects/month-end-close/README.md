# Month-End Close Toolkit: Bank Reconciliation + SQL Ledger Controls

A small **Record-to-Report** toolkit that does two jobs every accounting team does
at month-end:

1. **Bank reconciliation.** It matches every cash line in the general ledger to the bank
   statement, classifies every difference, proposes the adjusting journal entries,
   and proves that the adjusted bank and book balances agree to the cent.
2. **Ledger control checks in SQL.** It builds the trial balance and flags unbalanced journals,
   duplicate supplier invoices, weekend manual postings, an open suspense
   balance, and entries dated outside the period.

Output: a console summary and an Excel **close pack** (one sheet per check).

## Example: closing November 2026

```
=== BANK RECONCILIATION 2026-11 ===
             Balance per bank statement  73894.42
                  + Deposits in transit   6400.00
                 - Outstanding payments  -3155.40
                = Adjusted bank balance  77139.02

            Balance per books (GL 1000)  76171.65
          +/- Bank items not yet booked    -32.63
+/- Booking errors    180.00
           + Reverse duplicate postings    820.00
                = Adjusted book balance  77139.02
                 Unexplained difference      0.00
Status: RECONCILED

Reconciling items:
BOOK 2026-11-30 RCPT-DIT  Customer receipt   6400.00 DEPOSIT_IN_TRANSIT
BOOK 2026-11-28 PAY-OS1   Supplier payment  -2180.40 OUTSTANDING_PAYMENT
BOOK 2026-11-30 PAY-OS2   Supplier payment   -975.00 OUTSTANDING_PAYMENT
BOOK 2026-11-12 RCPT-TRP  Customer receipt   1350.00 AMOUNT_DIFFERENCE  book 1,350.00 vs bank 1,530.00 (transposition error)
BOOK 2026-11-16 PAY-DUP   Payment Comarch    -820.00 DUPLICATE_IN_BOOKS
BANK 2026-11-30 FEE-11    Account maint. fee  -45.00 NOT_IN_BOOKS
BANK 2026-11-30 INT-11    Interest credit      12.37 NOT_IN_BOOKS

Proposed adjusting journal entries:              Dr    Cr   amount
  Account maintenance fee                       5200  1000    45.00
  Interest credit                               1000  4100    12.37
  Correct RCPT-TRP (transposition error)        1000  1100   180.00
  Reverse duplicate PAY-DUP                     1000  2000   820.00

=== LEDGER CHECKS (SQL) ===
Trial balance: debits 280,962.08, credits 280,952.08, difference 10.00
!!  unbalanced journals: 1      JE-0061 Accrual consulting  Dr 1000.00 / Cr 990.00
!! duplicate supplier invoices: 1   UPC Polska FV/77/11/2026 booked twice (JE-0063, JE-0064)
!! weekend manual postings: 1   JE-0062 on Sunday 2026-11-22
!! suspense balance: 1          640.00 unidentified, to investigate
!! out of period: 1             JE-0066 dated 2026-12-01
```

## How the bank matching works

| Pass | Rule | Result |
|---|---|---|
| 1 | Same reference, same amount | `MATCHED` |
| 2 | Same reference, different amount | `AMOUNT_DIFFERENCE`, also tested for a **transposition error** (same digits, difference divisible by 9) |
| 2 | Second book line with a reference that is already matched | `DUPLICATE_IN_BOOKS` |
| 3 | No reference: same amount, dates within ±3 days | `MATCHED_BY_AMOUNT_DATE` |
| | Book receipt left over | `DEPOSIT_IN_TRANSIT` (timing, no entry needed) |
| | Book payment left over | `OUTSTANDING_PAYMENT` (timing, no entry needed) |
| | Bank line left over | `NOT_IN_BOOKS` (journal needed: fee, interest) |

Timing differences adjust the **bank** side. Errors and unbooked items adjust the
**book** side, and those become the proposed journal entries. A test checks that
posting those entries moves the GL exactly onto the adjusted balance.

## SQL checks

All checks are plain SQL files in [`sql/`](sql/). They run on SQLite here, and the same
queries work on PostgreSQL or SQL Server with minimal changes:

| File | Control |
|---|---|
| `01_trial_balance.sql` | Debits = credits per account and in total |
| `02_unbalanced_journals.sql` | Every journal entry balances on its own |
| `03_duplicate_supplier_invoices.sql` | Same supplier + invoice number booked twice (risk of double payment) |
| `04_weekend_manual_postings.sql` | Manual entries posted on weekends (approval review) |
| `05_suspense_balance.sql` | Suspense account must be zero at close |
| `06_out_of_period.sql` | Entries dated outside the period being closed |

## Run it

```bash
pip install -r requirements.txt
python generate_data.py            # sample books for November 2026 -> data/
python main.py --period 2026-11 --out close_pack.xlsx
python -m pytest -q                # 9 tests
```

Your own data: `--gl`, `--bank`, `--accounts` CSVs with the same columns as the files in `data/`.

## Tests

The sample data generator adds every problem on purpose and saves the correct
answer. The tests assert that each problem is found, that nothing else is flagged,
that the reconciliation leaves **0.00 unexplained**, and that the trial balance
difference equals the unbalanced journal.

## Files

```
generate_data.py   creates one month of sample books with known problems
bank_rec.py        matching, reconciliation statement, adjusting entries
sql_checks.py      loads the ledger into SQLite and runs the queries in sql/
sql/               the control checks, one SQL file each
main.py            command line + Excel close pack
tests/             pytest tests
```

## Stack
Python · pandas · SQL (SQLite) · openpyxl · pytest
