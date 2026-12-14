import pandas as pd
import pytest

from bank_rec import bank_reconciliation, is_transposition
from generate_data import ACCOUNTS, generate
from sql_checks import load_database, run_checks

START = pd.Timestamp("2026-11-01")
END = pd.Timestamp("2026-11-30")


@pytest.fixture(scope="module")
def books():
    return generate()


@pytest.fixture(scope="module")
def rec(books):
    gl, bank, truth = books
    return bank_reconciliation(gl, bank, END)


@pytest.fixture(scope="module")
def checks(books):
    gl, bank, truth = books
    return run_checks(load_database(gl, ACCOUNTS), START, END)


def total(lines, status, side="BOOK"):
    rows = lines[(lines["status"] == status) & (lines["side"] == side)]
    return round(rows["amount"].sum(), 2)


def test_reconciled(rec):
    lines, statement, adjustments, reconciled = rec
    assert reconciled
    assert statement["amount"].iloc[-1] == 0.0


def test_timing_differences(rec, books):
    lines = rec[0]
    truth = books[2]
    assert total(lines, "DEPOSIT_IN_TRANSIT") == truth["deposit_in_transit"]
    assert total(lines, "OUTSTANDING_PAYMENT") == -round(truth["outstanding_payments"], 2)


def test_bank_items_not_in_books(rec, books):
    lines = rec[0]
    found = lines[lines["status"] == "NOT_IN_BOOKS"]
    assert dict(zip(found["reference"], found["amount"])) == books[2]["bank_only"]


def test_booking_errors(rec):
    lines = rec[0]
    diff = lines[(lines["status"] == "AMOUNT_DIFFERENCE") & (lines["side"] == "BOOK")]
    assert list(diff["reference"]) == ["RCPT-TRP"]
    assert "transposition" in diff["note"].iloc[0]
    dup = lines[lines["status"] == "DUPLICATE_IN_BOOKS"]
    assert list(dup["reference"]) == ["PAY-DUP"]


def test_match_without_reference(rec):
    lines = rec[0]
    row = lines[lines["reference"] == "RCPT-NOREF"]
    assert (row["status"] == "MATCHED_BY_AMOUNT_DATE").all()


def test_adjustments_fix_the_books(rec):
    lines, statement, adjustments, reconciled = rec
    cash_in = adjustments[adjustments["debit_account"] == 1000]["amount"].sum()
    cash_out = adjustments[adjustments["credit_account"] == 1000]["amount"].sum()
    book_balance = statement["amount"].iloc[5]
    adjusted_book = statement["amount"].iloc[9]
    assert book_balance + cash_in - cash_out == pytest.approx(adjusted_book)


def test_transposition():
    assert is_transposition(1350, 1530)
    assert is_transposition(1234.5, 1243.5)
    assert not is_transposition(100, 101)


def test_sql_checks(checks, books):
    truth = books[2]
    assert list(checks["unbalanced_journals"]["entry_id"]) == [truth["unbalanced_je"]]
    assert list(checks["weekend_manual_postings"]["entry_id"]) == [truth["weekend_manual"]]
    assert list(checks["out_of_period"]["entry_id"]) == [truth["out_of_period"]]
    dup = checks["duplicate_supplier_invoices"]
    assert (dup["supplier"].iloc[0], dup["invoice_no"].iloc[0]) == truth["duplicate_invoice"]
    assert checks["suspense_balance"]["amount"].sum() == truth["suspense"]


def test_trial_balance_difference(checks):
    tb = checks["trial_balance"]
    diff = round(tb["total_debit"].sum() - tb["total_credit"].sum(), 2)
    assert diff == checks["unbalanced_journals"]["difference"].sum()
