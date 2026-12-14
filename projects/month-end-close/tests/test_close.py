import pandas as pd
import pytest

from closekit import bankrec, checks
from closekit.generate import ACCOUNTS, PERIOD_END, PERIOD_START, generate


@pytest.fixture(scope="module")
def books():
    return generate()


@pytest.fixture(scope="module")
def rec(books):
    gl, bank, _ = books
    return bankrec.reconcile(gl, bank, PERIOD_END)


@pytest.fixture(scope="module")
def sql(books):
    gl, _, _ = books
    return checks.run_checks(checks.load_db(gl, ACCOUNTS), PERIOD_START, PERIOD_END)


def _amount(rec, status, side="BOOK"):
    i = rec.items
    return round(i.loc[(i["status"] == status) & (i["side"] == side), "amount"].sum(), 2)


def test_bank_rec_fully_explained(rec):
    assert rec.reconciled
    assert rec.statement["amount"].iloc[-1] == 0.0


def test_timing_differences(rec, books):
    truth = books[2]
    assert _amount(rec, "DEPOSIT_IN_TRANSIT") == truth["deposit_in_transit"]
    assert _amount(rec, "OUTSTANDING_PAYMENT") == -round(truth["outstanding_payments"], 2)


def test_bank_only_items(rec, books):
    found = rec.items[(rec.items["status"] == "NOT_IN_BOOKS")]
    assert dict(zip(found["reference"], found["amount"])) == books[2]["bank_only"]


def test_booking_errors(rec):
    diff = rec.items[(rec.items["status"] == "AMOUNT_DIFFERENCE") & (rec.items["side"] == "BOOK")]
    assert list(diff["reference"]) == ["RCPT-TRP"]
    assert "transposition" in diff["note"].iloc[0]
    dup = rec.items[rec.items["status"] == "DUPLICATE_IN_BOOKS"]
    assert list(dup["reference"]) == ["PAY-DUP"]


def test_missing_reference_matched_on_amount_and_date(rec):
    i = rec.items
    assert (i.loc[i["reference"] == "RCPT-NOREF", "status"] == "MATCHED_BY_AMOUNT_DATE").all()


def test_adjusting_entries_close_the_gap(rec):
    """Posting the proposed entries must move the book balance onto the adjusted balance."""
    a = rec.adjustments
    cash_effect = a.loc[a["debit_account"] == 1000, "amount"].sum() - a.loc[a["credit_account"] == 1000, "amount"].sum()
    st = rec.statement.set_index("line")["amount"]
    assert st["Balance per books (GL 1000)"] + cash_effect == pytest.approx(st["= Adjusted book balance"])


@pytest.mark.parametrize("a,b,expected", [(1350, 1530, True), (1234.5, 1243.5, True), (100, 101, False)])
def test_transposition_detector(a, b, expected):
    assert bankrec.is_transposition(a, b) is expected


def test_sql_checks_find_planted_issues(sql, books):
    truth = books[2]
    assert list(sql["unbalanced_journals"]["entry_id"]) == [truth["unbalanced_je"]]
    assert list(sql["weekend_manual_postings"]["entry_id"]) == [truth["weekend_manual"]]
    assert list(sql["out_of_period"]["entry_id"]) == [truth["out_of_period"]]
    dup = sql["duplicate_supplier_invoices"]
    assert list(zip(dup["supplier"], dup["invoice_no"])) == [truth["duplicate_invoice"]]
    assert sql["suspense_balance"]["amount"].sum() == truth["suspense"]


def test_trial_balance_difference_equals_unbalanced_journal(sql):
    tb = sql["trial_balance"]
    diff = round(tb["total_debit"].sum() - tb["total_credit"].sum(), 2)
    assert diff == sql["unbalanced_journals"]["difference"].sum()
