import pandas as pd


def is_transposition(a, b):
    digits_a = sorted(f"{abs(a):.2f}".replace(".", ""))
    digits_b = sorted(f"{abs(b):.2f}".replace(".", ""))
    diff_in_cents = round(abs(a - b) * 100)
    return a != b and digits_a == digits_b and diff_in_cents % 9 == 0


def get_cash_lines(gl, period_end):
    cash = gl[(gl["account"] == 1000) & (gl["date"] <= period_end)].copy()
    cash["amount"] = (cash["debit"] - cash["credit"]).round(2)
    return cash


def match_lines(book, bank, date_window=3):
    book = book.to_dict("records")
    bank = bank.to_dict("records")
    for row in book + bank:
        row["status"] = None
        row["note"] = ""
        row["match"] = None

    for i, b in enumerate(book):
        if b["reference"] == "":
            continue
        same_ref = [j for j, x in enumerate(bank) if x["reference"] == b["reference"]]
        free = [j for j in same_ref if bank[j]["status"] is None]

        if same_ref and not free:
            b["status"] = "DUPLICATE_IN_BOOKS"
            b["note"] = f"{b['reference']} is already matched"
            continue
        if not free:
            continue

        j = free[0]
        b["match"] = j
        bank[j]["match"] = i
        if abs(bank[j]["amount"] - b["amount"]) < 0.005:
            b["status"] = "MATCHED"
            bank[j]["status"] = "MATCHED"
        else:
            note = f"book {b['amount']:,.2f} vs bank {bank[j]['amount']:,.2f}"
            if is_transposition(b["amount"], bank[j]["amount"]):
                note = note + " (transposition error)"
            b["status"] = "AMOUNT_DIFFERENCE"
            bank[j]["status"] = "AMOUNT_DIFFERENCE"
            b["note"] = note
            bank[j]["note"] = note

    for i, b in enumerate(book):
        if b["status"] is not None:
            continue
        for j, x in enumerate(bank):
            same_amount = abs(x["amount"] - b["amount"]) < 0.005
            close_date = abs((x["date"] - b["date"]).days) <= date_window
            if x["status"] is None and same_amount and close_date:
                b["status"] = "MATCHED_BY_AMOUNT_DATE"
                x["status"] = "MATCHED_BY_AMOUNT_DATE"
                b["match"] = j
                x["match"] = i
                break

    for b in book:
        if b["status"] is None and b["amount"] > 0:
            b["status"] = "DEPOSIT_IN_TRANSIT"
        elif b["status"] is None:
            b["status"] = "OUTSTANDING_PAYMENT"
    for x in bank:
        if x["status"] is None:
            x["status"] = "NOT_IN_BOOKS"

    return pd.DataFrame(book), pd.DataFrame(bank)


def make_statement(book, bank, opening_book):
    bank_balance = bank["balance"].iloc[-1]
    book_balance = round(opening_book + book["amount"].sum(), 2)

    in_transit = book[book["status"] == "DEPOSIT_IN_TRANSIT"]["amount"].sum()
    outstanding = book[book["status"] == "OUTSTANDING_PAYMENT"]["amount"].sum()
    not_in_books = bank[bank["status"] == "NOT_IN_BOOKS"]["amount"].sum()

    errors = 0.0
    for _, row in book[book["status"] == "AMOUNT_DIFFERENCE"].iterrows():
        errors += bank.loc[int(row["match"]), "amount"] - row["amount"]
    duplicates = -book[book["status"] == "DUPLICATE_IN_BOOKS"]["amount"].sum()

    adjusted_bank = bank_balance + in_transit + outstanding
    adjusted_book = book_balance + not_in_books + errors + duplicates

    statement = pd.DataFrame([
        ("Balance per bank statement", bank_balance),
        ("+ Deposits in transit", in_transit),
        ("- Outstanding payments", outstanding),
        ("= Adjusted bank balance", adjusted_bank),
        ("", None),
        ("Balance per books (GL 1000)", book_balance),
        ("+/- Bank items not yet booked", not_in_books),
        ("+/- Booking errors", errors),
        ("+ Reverse duplicate postings", duplicates),
        ("= Adjusted book balance", adjusted_book),
        ("Unexplained difference", adjusted_bank - adjusted_book),
    ], columns=["line", "amount"])
    statement["amount"] = statement["amount"].astype(float).round(2)
    return statement


def make_adjustments(book, bank):
    rows = []
    for _, row in bank[bank["status"] == "NOT_IN_BOOKS"].iterrows():
        if row["amount"] < 0:
            rows.append((row["description"], 5200, 1000, -row["amount"]))
        else:
            rows.append((row["description"], 1000, 4100, row["amount"]))

    for _, row in book[book["status"] == "AMOUNT_DIFFERENCE"].iterrows():
        diff = bank.loc[int(row["match"]), "amount"] - row["amount"]
        text = f"Correct {row['reference']}: {row['note']}"
        if diff > 0:
            rows.append((text, 1000, 1100, diff))
        else:
            rows.append((text, 1100, 1000, -diff))

    for _, row in book[book["status"] == "DUPLICATE_IN_BOOKS"].iterrows():
        rows.append((f"Reverse duplicate {row['reference']}", 1000, 2000, -row["amount"]))

    adjustments = pd.DataFrame(rows, columns=["description", "debit_account", "credit_account", "amount"])
    return adjustments.round(2)


def bank_reconciliation(gl, bank, period_end):
    cash = get_cash_lines(gl, period_end)
    opening_book = cash[cash["reference"] == "OPEN"]["amount"].sum()
    book = cash[cash["reference"] != "OPEN"].reset_index(drop=True)
    bank = bank.copy()
    bank["reference"] = bank["reference"].fillna("")

    book, bank = match_lines(book, bank)
    statement = make_statement(book, bank, opening_book)
    adjustments = make_adjustments(book, bank)

    columns = ["side", "date", "reference", "description", "amount", "status", "note"]
    book["side"] = "BOOK"
    bank["side"] = "BANK"
    all_lines = pd.concat([book[columns], bank[columns]], ignore_index=True)

    reconciled = abs(statement["amount"].iloc[-1]) < 0.005
    return all_lines, statement, adjustments, reconciled
