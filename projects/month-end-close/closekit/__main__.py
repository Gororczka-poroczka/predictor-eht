"""python -m closekit --gl data/general_ledger.csv --bank data/bank_statement.csv
                     --accounts data/chart_of_accounts.csv --period 2026-11 --out close_pack.xlsx"""
from __future__ import annotations

import argparse

import pandas as pd

from . import bankrec, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description="Month-end close pack: bank rec + GL control checks")
    ap.add_argument("--gl", default="data/general_ledger.csv")
    ap.add_argument("--bank", default="data/bank_statement.csv")
    ap.add_argument("--accounts", default="data/chart_of_accounts.csv")
    ap.add_argument("--period", default="2026-11", help="YYYY-MM")
    ap.add_argument("--out", default="close_pack.xlsx")
    a = ap.parse_args(argv)

    start = pd.Period(a.period, "M").start_time
    end = pd.Period(a.period, "M").end_time.normalize()
    gl = pd.read_csv(a.gl, parse_dates=["date"])
    bank = pd.read_csv(a.bank, parse_dates=["date"])
    accounts = pd.read_csv(a.accounts)

    rec = bankrec.reconcile(gl, bank, end)
    results = checks.run_checks(checks.load_db(gl, accounts), start, end)

    pd.set_option("display.width", 150)
    pd.set_option("display.max_colwidth", 60)
    print(f"=== BANK RECONCILIATION, {a.period} ===\n")
    print(rec.statement.to_string(index=False, na_rep=""))
    print(f"\nStatus: {'RECONCILED' if rec.reconciled else 'NOT RECONCILED'}\n")
    exc = rec.items[~rec.items["status"].isin(["MATCHED", "MATCHED_BY_AMOUNT_DATE"])]
    print("Reconciling items:")
    print(exc.assign(date=exc["date"].dt.date).to_string(index=False))
    print("\nProposed adjusting journal entries:")
    print(rec.adjustments.to_string(index=False))

    print(f"\n=== GENERAL LEDGER CONTROL CHECKS (SQL) ===")
    tb = results.pop("trial_balance")
    diff = round(tb["total_debit"].sum() - tb["total_credit"].sum(), 2)
    print(f"\nTrial balance: debits {tb['total_debit'].sum():,.2f} / credits "
          f"{tb['total_credit'].sum():,.2f} -> difference {diff:,.2f}"
          f"{'  <-- ledger does not balance' if diff else ''}")
    for name, df in results.items():
        flag = "OK " if df.empty else "!! "
        print(f"\n{flag}{name.replace('_', ' ')}: {len(df)} issue(s)")
        if not df.empty:
            print(df.to_string(index=False))

    with pd.ExcelWriter(a.out) as xl:
        rec.statement.to_excel(xl, sheet_name="Bank rec", index=False)
        exc.to_excel(xl, sheet_name="Reconciling items", index=False)
        rec.adjustments.to_excel(xl, sheet_name="Adjusting entries", index=False)
        rec.items.to_excel(xl, sheet_name="All cash lines", index=False)
        tb.to_excel(xl, sheet_name="Trial balance", index=False)
        for name, df in results.items():
            df.to_excel(xl, sheet_name=name[:31], index=False)
    print(f"\nClose pack written to {a.out}")


if __name__ == "__main__":
    main()
