"""Load the ledger into SQLite and run the SQL control checks in sql/."""
from __future__ import annotations

import pathlib
import sqlite3

import pandas as pd

SQL_DIR = pathlib.Path(__file__).resolve().parents[1] / "sql"


def load_db(gl: pd.DataFrame, accounts: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    g = gl.copy()
    g["date"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")
    g.to_sql("gl", con, index=False)
    accounts.to_sql("accounts", con, index=False)
    return con


def run_checks(con: sqlite3.Connection, period_start, period_end) -> dict[str, pd.DataFrame]:
    params = {"period_start": pd.Timestamp(period_start).strftime("%Y-%m-%d"),
              "period_end": pd.Timestamp(period_end).strftime("%Y-%m-%d")}
    results = {}
    for f in sorted(SQL_DIR.glob("*.sql")):
        sql = f.read_text()
        used = {k: v for k, v in params.items() if f":{k}" in sql}
        results[f.stem[3:]] = pd.read_sql_query(sql, con, params=used)
    return results
