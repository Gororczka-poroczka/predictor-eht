"""Generate one month of a small company's books (general ledger) and its bank
statement, with typical month-end problems planted on purpose:

  * timing differences: deposit in transit, outstanding (uncleared) payments
  * items the bank knows about but the books don't: bank fee, interest
  * booking errors: transposed amount (1,350 booked as 1,530), duplicated payment
  * general-ledger hygiene issues: unbalanced journal, weekend manual posting,
    duplicate supplier invoice, balance left on the suspense account, a posting
    dated outside the period
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIOD_START, PERIOD_END = pd.Timestamp("2026-11-01"), pd.Timestamp("2026-11-30")
OPENING_CASH = 50_000.00

ACCOUNTS = pd.DataFrame([
    (1000, "Cash at bank", "Asset"), (1100, "Accounts receivable", "Asset"),
    (2000, "Accounts payable", "Liability"), (2100, "Accrued expenses", "Liability"),
    (3000, "Equity", "Equity"), (4000, "Revenue", "Income"), (4100, "Interest income", "Income"),
    (5000, "Salaries", "Expense"), (5100, "Rent", "Expense"), (5200, "Bank charges", "Expense"),
    (5300, "Services purchased", "Expense"), (9999, "Suspense", "Suspense"),
], columns=["account", "name", "type"])

SUPPLIERS = ["Orlen Sp. z o.o.", "Comarch S.A.", "Biuro Rachunkowe Nowak", "Kraków Office Rent",
             "Allegro Business", "TAURON", "UPC Polska"]


class _Books:
    def __init__(self):
        self.gl, self.bank, self.n = [], [], 0

    def je(self, date, lines, ref="", source="AUTO", desc="", supplier=None, invoice_no=None):
        self.n += 1
        jid = f"JE-{self.n:04d}"
        for k, (acct, dr, cr) in enumerate(lines, 1):
            self.gl.append(dict(entry_id=jid, line_no=k, date=date, account=acct, debit=round(dr, 2),
                                credit=round(cr, 2), reference=ref, source=source, description=desc,
                                supplier=supplier, invoice_no=invoice_no))
        return jid

    def bank_line(self, date, amount, ref, desc):
        self.bank.append(dict(date=date, amount=round(amount, 2), reference=ref, description=desc))


def generate(seed: int = 11):
    rng = np.random.default_rng(seed)
    b = _Books()
    truth = {}
    day = lambda d: PERIOD_START + pd.Timedelta(days=d - 1)

    # opening balance
    b.je(PERIOD_START, [(1000, OPENING_CASH, 0), (3000, 0, OPENING_CASH)], "OPEN", "SYS", "Opening balance")

    # customer receipts: book date = bank date or 1-2 days earlier
    for i in range(22):
        amt = float(np.round(rng.uniform(800, 9_000), 2))
        d = int(rng.integers(1, 27))
        ref = f"RCPT-{i:03d}"
        b.je(day(d), [(1000, amt, 0), (1100, 0, amt)], ref, "AR", "Customer receipt")
        b.bank_line(day(d + int(rng.integers(0, 3))), amt, ref, f"Incoming transfer {ref}")

    # supplier invoices (accrual) and payments
    for i in range(14):
        sup = SUPPLIERS[i % len(SUPPLIERS)]
        amt = float(np.round(rng.uniform(300, 6_000), 2))
        inv = f"FV/{i + 101}/11/2026"
        d = int(rng.integers(1, 20))
        b.je(day(d), [(5300, amt, 0), (2000, 0, amt)], inv, "AP", "Supplier invoice", sup, inv)
        ref = f"PAY-{i:03d}"
        pd_ = d + int(rng.integers(1, 6))
        b.je(day(pd_), [(2000, amt, 0), (1000, 0, amt)], ref, "AP", f"Payment {inv}", sup)
        b.bank_line(day(pd_ + int(rng.integers(1, 3))), -amt, ref, f"Outgoing transfer {sup}")

    # rent and payroll
    b.je(day(2), [(5100, 4_500, 0), (1000, 0, 4_500)], "RENT-11", "AP", "Office rent November")
    b.bank_line(day(2), -4_500, "RENT-11", "Kraków Office Rent")
    b.je(day(27), [(5000, 18_250, 0), (1000, 0, 18_250)], "PAYROLL-11", "PAY", "Salaries November")
    b.bank_line(day(27), -18_250, "PAYROLL-11", "Payroll batch")

    # ---- planted reconciling items ----
    b.je(day(30), [(1000, 6_400, 0), (1100, 0, 6_400)], "RCPT-DIT", "AR", "Customer receipt")   # arrives Dec 1
    truth["deposit_in_transit"] = 6_400.00

    for ref, amt, d in [("PAY-OS1", 2_180.40, 28), ("PAY-OS2", 975.00, 30)]:              # clear in December
        b.je(day(d), [(2000, amt, 0), (1000, 0, amt)], ref, "AP", "Supplier payment")
    truth["outstanding_payments"] = 2_180.40 + 975.00

    b.bank_line(day(30), -45.00, "FEE-11", "Account maintenance fee")
    b.bank_line(day(30), 12.37, "INT-11", "Interest credit")
    truth["bank_only"] = {"FEE-11": -45.00, "INT-11": 12.37}

    b.je(day(12), [(1000, 1_350.00, 0), (1100, 0, 1_350.00)], "RCPT-TRP", "AR", "Customer receipt")
    b.bank_line(day(12), 1_530.00, "RCPT-TRP", "Incoming transfer RCPT-TRP")              # bank is right
    truth["transposition"] = ("RCPT-TRP", 180.00)

    b.je(day(15), [(2000, 820.00, 0), (1000, 0, 820.00)], "PAY-DUP", "AP", "Payment Comarch")
    b.je(day(16), [(2000, 820.00, 0), (1000, 0, 820.00)], "PAY-DUP", "AP", "Payment Comarch")  # booked twice
    b.bank_line(day(16), -820.00, "PAY-DUP", "Outgoing transfer Comarch S.A.")
    truth["duplicate_in_books"] = ("PAY-DUP", -820.00)

    # receipt where the customer forgot the reference: must be matched on amount + date
    b.je(day(9), [(1000, 2_222.22, 0), (1100, 0, 2_222.22)], "RCPT-NOREF", "AR", "Customer receipt")
    b.bank_line(day(10), 2_222.22, "", "Incoming transfer (no reference)")

    # ---- general-ledger hygiene issues (not cash) ----
    truth["unbalanced_je"] = b.je(day(20), [(5300, 1_000, 0), (2100, 0, 990)], "ACR-01", "MAN", "Accrual consulting")
    truth["weekend_manual"] = b.je(day(22), [(5300, 300, 0), (2100, 0, 300)], "ACR-02", "MAN", "Manual adj")   # Sunday
    b.je(day(5), [(5300, 1_200, 0), (2000, 0, 1_200)], "FV/77/11/2026", "AP", "Supplier invoice",
         "UPC Polska", "FV/77/11/2026")
    b.je(day(18), [(5300, 1_200, 0), (2000, 0, 1_200)], "FV/77/11/2026", "AP", "Supplier invoice",
         "UPC Polska", "FV/77/11/2026")
    truth["duplicate_invoice"] = ("UPC Polska", "FV/77/11/2026")
    b.je(day(24), [(9999, 640, 0), (1100, 0, 640)], "UNK-01", "MAN", "Unidentified - to investigate")
    truth["suspense"] = 640.00
    truth["out_of_period"] = b.je(pd.Timestamp("2026-12-01"), [(5100, 200, 0), (2100, 0, 200)],
                                  "ACR-03", "MAN", "Accrual dated next period")

    gl = pd.DataFrame(b.gl)
    bank = pd.DataFrame(b.bank)
    bank = bank[bank["date"] <= PERIOD_END].sort_values("date", kind="stable").reset_index(drop=True)
    bank["balance"] = (OPENING_CASH + bank["amount"].cumsum()).round(2)
    return gl, bank, truth


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    gl, bank, _ = generate()
    gl.to_csv(out / "general_ledger.csv", index=False)
    bank.to_csv(out / "bank_statement.csv", index=False)
    ACCOUNTS.to_csv(out / "chart_of_accounts.csv", index=False)
    print(f"Wrote {len(gl)} GL lines and {len(bank)} bank lines to {out}")
