import argparse

import pandas as pd

from bank_rec import bank_reconciliation
from sql_checks import load_database, run_checks


def main():
    parser = argparse.ArgumentParser(description="Month-end close: bank reconciliation + ledger checks")
    parser.add_argument("--gl", default="data/general_ledger.csv")
    parser.add_argument("--bank", default="data/bank_statement.csv")
    parser.add_argument("--accounts", default="data/chart_of_accounts.csv")
    parser.add_argument("--period", default="2026-11", help="YYYY-MM")
    parser.add_argument("--out", default="close_pack.xlsx")
    args = parser.parse_args()

    period_start = pd.Timestamp(args.period + "-01")
    period_end = period_start + pd.offsets.MonthEnd(0)

    gl = pd.read_csv(args.gl, parse_dates=["date"])
    bank = pd.read_csv(args.bank, parse_dates=["date"])
    accounts = pd.read_csv(args.accounts)

    lines, statement, adjustments, reconciled = bank_reconciliation(gl, bank, period_end)
    checks = run_checks(load_database(gl, accounts), period_start, period_end)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    print(f"=== BANK RECONCILIATION {args.period} ===\n")
    print(statement.to_string(index=False, na_rep=""))
    print("\nStatus:", "RECONCILED" if reconciled else "NOT RECONCILED")

    ok_statuses = ["MATCHED", "MATCHED_BY_AMOUNT_DATE"]
    items = lines[~lines["status"].isin(ok_statuses)].copy()
    items["date"] = items["date"].dt.date
    print("\nReconciling items:")
    print(items.to_string(index=False))
    print("\nProposed adjusting entries:")
    print(adjustments.to_string(index=False))

    print("\n=== LEDGER CHECKS (SQL) ===")
    tb = checks.pop("trial_balance")
    debits = tb["total_debit"].sum()
    credits = tb["total_credit"].sum()
    print(f"\nTrial balance: debits {debits:,.2f}, credits {credits:,.2f}, difference {debits - credits:,.2f}")

    for name, df in checks.items():
        title = name.replace("_", " ")
        if df.empty:
            print(f"\nOK  {title}")
        else:
            print(f"\n!!  {title}: {len(df)} issue(s)")
            print(df.to_string(index=False))

    with pd.ExcelWriter(args.out) as writer:
        statement.to_excel(writer, sheet_name="Bank rec", index=False)
        items.to_excel(writer, sheet_name="Reconciling items", index=False)
        adjustments.to_excel(writer, sheet_name="Adjusting entries", index=False)
        lines.to_excel(writer, sheet_name="All cash lines", index=False)
        tb.to_excel(writer, sheet_name="Trial balance", index=False)
        for name, df in checks.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    print(f"\nClose pack saved to {args.out}")


if __name__ == "__main__":
    main()
