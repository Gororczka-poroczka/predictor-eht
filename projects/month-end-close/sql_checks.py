import glob
import os
import sqlite3

import pandas as pd


def load_database(gl, accounts):
    con = sqlite3.connect(":memory:")
    gl = gl.copy()
    gl["date"] = gl["date"].dt.strftime("%Y-%m-%d")
    gl.to_sql("gl", con, index=False)
    accounts.to_sql("accounts", con, index=False)
    return con


def run_checks(con, period_start, period_end, sql_folder="sql"):
    params = {
        "period_start": period_start.strftime("%Y-%m-%d"),
        "period_end": period_end.strftime("%Y-%m-%d"),
    }
    results = {}
    for path in sorted(glob.glob(f"{sql_folder}/*.sql")):
        with open(path) as f:
            query = f.read()
        name = os.path.basename(path)[3:-4]
        query_params = {}
        for key in params:
            if ":" + key in query:
                query_params[key] = params[key]
        results[name] = pd.read_sql_query(query, con, params=query_params)
    return results
