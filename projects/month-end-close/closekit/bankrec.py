"""Bank reconciliation: match cash lines in the general ledger to the bank statement,
explain every difference, and prove that the adjusted balances agree.

Matching passes (each line can be matched once):
  1. same reference and same amount                 -> MATCHED
  2. same reference, different amount               -> AMOUNT_DIFFERENCE (booking error)
     a second book line with an already-matched ref  -> DUPLICATE_IN_BOOKS
  3. no/unknown reference: same amount, dates within N days -> MATCHED_BY_AMOUNT_DATE
Whatever is left over:
  book receipts  -> DEPOSIT_IN_TRANSIT   (bank will show it next month)
  book payments  -> OUTSTANDING_PAYMENT  (not yet cleared by the bank)
  bank lines     -> NOT_IN_BOOKS         (fees, interest... need a journal)
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

CASH_ACCOUNT = 1000


@dataclass
class BankRec:
    items: pd.DataFrame        # one row per book or bank line with its status
    statement: pd.DataFrame    # the reconciliation statement
    adjustments: pd.DataFrame  # proposed adjusting journal entries
    reconciled: bool


def is_transposition(a: float, b: float) -> bool:
    """1350 vs 1530: same digits, difference divisible by 9, a classic keying error."""
    da, db = f"{abs(a):.2f}".replace(".", ""), f"{abs(b):.2f}".replace(".", "")
    return sorted(da) == sorted(db) and round(abs(a - b) * 100) % 9 == 0 and a != b


def reconcile(gl: pd.DataFrame, bank: pd.DataFrame, period_end, date_window: int = 3) -> BankRec:
    period_end = pd.Timestamp(period_end)
    cash = gl[(gl["account"] == CASH_ACCOUNT) & (pd.to_datetime(gl["date"]) <= period_end)].copy()
    cash["date"] = pd.to_datetime(cash["date"])
    cash["amount"] = (cash["debit"] - cash["credit"]).round(2)
    opening_book = cash.loc[cash["reference"] == "OPEN", "amount"].sum()
    book = cash[cash["reference"] != "OPEN"].reset_index(drop=True)
    bank = bank.copy()
    bank["date"] = pd.to_datetime(bank["date"])
    bank["reference"] = bank["reference"].fillna("")

    book["status"], book["bank_idx"] = None, pd.NA
    bank["status"], bank["book_idx"] = None, pd.NA
    book["note"], bank["note"] = "", ""

    # pass 1 + 2: by reference
    for i, b in book.iterrows():
        cand = bank[(bank["reference"] == b["reference"]) & (b["reference"] != "")]
        free = cand[cand["status"].isna()]
        if not cand.empty and free.empty:
            book.loc[i, ["status", "note"]] = ["DUPLICATE_IN_BOOKS",
                                               f"{b['reference']} already matched to a bank line"]
            continue
        if free.empty:
            continue
        j = free.index[0]
        if abs(free.loc[j, "amount"] - b["amount"]) < 0.005:
            book.loc[i, "status"] = bank.loc[j, "status"] = "MATCHED"
        else:
            note = f"book {b['amount']:,.2f} vs bank {free.loc[j, 'amount']:,.2f}"
            if is_transposition(b["amount"], free.loc[j, "amount"]):
                note += " (transposition error)"
            book.loc[i, ["status", "note"]] = ["AMOUNT_DIFFERENCE", note]
            bank.loc[j, ["status", "note"]] = ["AMOUNT_DIFFERENCE", note]
        book.loc[i, "bank_idx"], bank.loc[j, "book_idx"] = j, i

    # pass 3: amount + date window for whatever is left
    for i, b in book[book["status"].isna()].iterrows():
        free = bank[bank["status"].isna() & ((bank["amount"] - b["amount"]).abs() < 0.005)
                    & ((bank["date"] - b["date"]).dt.days.abs() <= date_window)]
        if not free.empty:
            j = (free["date"] - b["date"]).abs().idxmin()
            book.loc[i, "status"] = bank.loc[j, "status"] = "MATCHED_BY_AMOUNT_DATE"
            book.loc[i, "bank_idx"], bank.loc[j, "book_idx"] = j, i

    left = book["status"].isna()
    book.loc[left & (book["amount"] > 0), "status"] = "DEPOSIT_IN_TRANSIT"
    book.loc[left & (book["amount"] < 0), "status"] = "OUTSTANDING_PAYMENT"
    bank.loc[bank["status"].isna(), "status"] = "NOT_IN_BOOKS"

    items = pd.concat([
        book.assign(side="BOOK")[["side", "date", "reference", "description", "amount", "status", "note"]],
        bank.assign(side="BANK")[["side", "date", "reference", "description", "amount", "status", "note"]],
    ], ignore_index=True)

    statement, adjustments, ok = _statement(book, bank, opening_book)
    return BankRec(items, statement, adjustments, ok)


def _statement(book, bank, opening_book):
    bank_closing = float(bank["balance"].iloc[-1])
    book_closing = round(opening_book + book["amount"].sum(), 2)

    dit = book.loc[book["status"] == "DEPOSIT_IN_TRANSIT", "amount"].sum()
    osp = book.loc[book["status"] == "OUTSTANDING_PAYMENT", "amount"].sum()   # negative
    not_in_books = bank[bank["status"] == "NOT_IN_BOOKS"]
    diffs = book[book["status"] == "AMOUNT_DIFFERENCE"]
    diff_adj = sum(bank.loc[int(r.bank_idx), "amount"] - r.amount for r in diffs.itertuples())
    dups = book[book["status"] == "DUPLICATE_IN_BOOKS"]
    dup_adj = -dups["amount"].sum()

    rows = [
        ("Balance per bank statement", bank_closing),
        ("+ Deposits in transit", dit),
        ("- Outstanding payments", osp),
        ("= Adjusted bank balance", bank_closing + dit + osp),
        ("", None),
        ("Balance per books (GL 1000)", book_closing),
        ("+/- Bank items not yet booked", not_in_books["amount"].sum()),
        ("+/- Booking errors (amount differences)", diff_adj),
        ("+ Reverse duplicate postings", dup_adj),
        ("= Adjusted book balance", book_closing + not_in_books["amount"].sum() + diff_adj + dup_adj),
    ]
    st = pd.DataFrame(rows, columns=["line", "amount"])
    st["amount"] = st["amount"].astype(float).round(2)
    adj_bank, adj_book = st.loc[3, "amount"], st.loc[9, "amount"]
    st.loc[len(st)] = ["Unexplained difference", round(adj_bank - adj_book, 2)]

    # proposed adjusting journal entries (debit account, credit account, amount)
    aje = []
    for r in not_in_books.itertuples():
        if r.amount < 0:
            aje.append((r.description, 5200, 1000, -r.amount))
        else:
            aje.append((r.description, 1000, 4100, r.amount))
    for r in diffs.itertuples():
        d = bank.loc[int(r.bank_idx), "amount"] - r.amount
        aje.append((f"Correct {r.reference}: {r.note}", *((1000, 1100) if d > 0 else (1100, 1000)), abs(d)))
    for r in dups.itertuples():
        aje.append((f"Reverse duplicate {r.reference}", 1000, 2000, -r.amount))
    adjustments = pd.DataFrame(aje, columns=["description", "debit_account", "credit_account", "amount"]).round(2)
    return st, adjustments, abs(adj_bank - adj_book) < 0.005
