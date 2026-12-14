import random

import pandas as pd

OPENING_CASH = 50000.00

ACCOUNTS = pd.DataFrame([
    (1000, "Cash at bank", "Asset"),
    (1100, "Accounts receivable", "Asset"),
    (2000, "Accounts payable", "Liability"),
    (2100, "Accrued expenses", "Liability"),
    (3000, "Equity", "Equity"),
    (4000, "Revenue", "Income"),
    (4100, "Interest income", "Income"),
    (5000, "Salaries", "Expense"),
    (5100, "Rent", "Expense"),
    (5200, "Bank charges", "Expense"),
    (5300, "Services purchased", "Expense"),
    (9999, "Suspense", "Suspense"),
], columns=["account", "name", "type"])

SUPPLIERS = ["Orlen", "Comarch", "Biuro Rachunkowe Nowak", "Office Rent",
             "Allegro Business", "TAURON", "UPC Polska"]

gl_rows = []
bank_rows = []
entry_count = 0


def nov(day):
    return pd.Timestamp(2026, 11, day)


def add_journal(date, lines, reference, source, description, supplier=None, invoice_no=None):
    global entry_count
    entry_count += 1
    entry_id = f"JE-{entry_count:04d}"
    line_no = 1
    for account, debit, credit in lines:
        gl_rows.append({
            "entry_id": entry_id, "line_no": line_no, "date": date, "account": account,
            "debit": round(debit, 2), "credit": round(credit, 2), "reference": reference,
            "source": source, "description": description,
            "supplier": supplier, "invoice_no": invoice_no,
        })
        line_no += 1
    return entry_id


def add_bank(date, amount, reference, description):
    bank_rows.append({"date": date, "amount": round(amount, 2),
                      "reference": reference, "description": description})


def generate(seed=11):
    global gl_rows, bank_rows, entry_count
    gl_rows = []
    bank_rows = []
    entry_count = 0
    random.seed(seed)
    truth = {}

    add_journal(nov(1), [(1000, OPENING_CASH, 0), (3000, 0, OPENING_CASH)], "OPEN", "SYS", "Opening balance")

    for i in range(22):
        amount = round(random.uniform(800, 9000), 2)
        day = random.randint(1, 26)
        ref = f"RCPT-{i:03d}"
        add_journal(nov(day), [(1000, amount, 0), (1100, 0, amount)], ref, "AR", "Customer receipt")
        add_bank(nov(day + random.randint(0, 2)), amount, ref, f"Incoming transfer {ref}")

    for i in range(14):
        supplier = SUPPLIERS[i % len(SUPPLIERS)]
        amount = round(random.uniform(300, 6000), 2)
        invoice = f"FV/{i + 101}/11/2026"
        day = random.randint(1, 19)
        add_journal(nov(day), [(5300, amount, 0), (2000, 0, amount)], invoice, "AP",
                    "Supplier invoice", supplier, invoice)
        pay_day = day + random.randint(1, 5)
        ref = f"PAY-{i:03d}"
        add_journal(nov(pay_day), [(2000, amount, 0), (1000, 0, amount)], ref, "AP",
                    f"Payment {invoice}", supplier)
        add_bank(nov(pay_day + random.randint(1, 2)), -amount, ref, f"Outgoing transfer {supplier}")

    add_journal(nov(2), [(5100, 4500, 0), (1000, 0, 4500)], "RENT-11", "AP", "Office rent November")
    add_bank(nov(2), -4500, "RENT-11", "Office rent")
    add_journal(nov(27), [(5000, 18250, 0), (1000, 0, 18250)], "PAYROLL-11", "PAY", "Salaries November")
    add_bank(nov(27), -18250, "PAYROLL-11", "Payroll")

    add_journal(nov(30), [(1000, 6400, 0), (1100, 0, 6400)], "RCPT-DIT", "AR", "Customer receipt")
    truth["deposit_in_transit"] = 6400.00

    add_journal(nov(28), [(2000, 2180.40, 0), (1000, 0, 2180.40)], "PAY-OS1", "AP", "Supplier payment")
    add_journal(nov(30), [(2000, 975.00, 0), (1000, 0, 975.00)], "PAY-OS2", "AP", "Supplier payment")
    truth["outstanding_payments"] = 2180.40 + 975.00

    add_bank(nov(30), -45.00, "FEE-11", "Account maintenance fee")
    add_bank(nov(30), 12.37, "INT-11", "Interest credit")
    truth["bank_only"] = {"FEE-11": -45.00, "INT-11": 12.37}

    add_journal(nov(12), [(1000, 1350, 0), (1100, 0, 1350)], "RCPT-TRP", "AR", "Customer receipt")
    add_bank(nov(12), 1530, "RCPT-TRP", "Incoming transfer RCPT-TRP")

    add_journal(nov(15), [(2000, 820, 0), (1000, 0, 820)], "PAY-DUP", "AP", "Payment Comarch")
    add_journal(nov(16), [(2000, 820, 0), (1000, 0, 820)], "PAY-DUP", "AP", "Payment Comarch")
    add_bank(nov(16), -820, "PAY-DUP", "Outgoing transfer Comarch")

    add_journal(nov(9), [(1000, 2222.22, 0), (1100, 0, 2222.22)], "RCPT-NOREF", "AR", "Customer receipt")
    add_bank(nov(10), 2222.22, "", "Incoming transfer (no reference)")

    truth["unbalanced_je"] = add_journal(nov(20), [(5300, 1000, 0), (2100, 0, 990)], "ACR-01", "MAN",
                                         "Accrual consulting")
    truth["weekend_manual"] = add_journal(nov(22), [(5300, 300, 0), (2100, 0, 300)], "ACR-02", "MAN",
                                          "Manual adjustment")
    add_journal(nov(5), [(5300, 1200, 0), (2000, 0, 1200)], "FV/77/11/2026", "AP", "Supplier invoice",
                "UPC Polska", "FV/77/11/2026")
    add_journal(nov(18), [(5300, 1200, 0), (2000, 0, 1200)], "FV/77/11/2026", "AP", "Supplier invoice",
                "UPC Polska", "FV/77/11/2026")
    truth["duplicate_invoice"] = ("UPC Polska", "FV/77/11/2026")
    add_journal(nov(24), [(9999, 640, 0), (1100, 0, 640)], "UNK-01", "MAN", "Unidentified payment")
    truth["suspense"] = 640.00
    truth["out_of_period"] = add_journal(pd.Timestamp(2026, 12, 1), [(5100, 200, 0), (2100, 0, 200)],
                                         "ACR-03", "MAN", "Accrual dated next month")

    gl = pd.DataFrame(gl_rows)
    bank = pd.DataFrame(bank_rows)
    bank = bank.sort_values("date", kind="stable").reset_index(drop=True)
    bank["balance"] = (OPENING_CASH + bank["amount"].cumsum()).round(2)
    return gl, bank, truth


if __name__ == "__main__":
    gl, bank, truth = generate()
    gl.to_csv("data/general_ledger.csv", index=False)
    bank.to_csv("data/bank_statement.csv", index=False)
    ACCOUNTS.to_csv("data/chart_of_accounts.csv", index=False)
    print(f"Saved {len(gl)} ledger lines and {len(bank)} bank lines to data/")
