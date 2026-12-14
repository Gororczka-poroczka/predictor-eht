"""Pre-registered decision gates.

The pass/fail criteria are written in gates.json *before* the backtest is run,
and are not changed afterwards. This stops the classic mistake of looking at
the results first and then choosing the bar the strategy happens to clear.
"""
from __future__ import annotations

import json
import operator

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def load(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)["gates"]


def evaluate(gates: list[dict], stats: dict) -> tuple[bool, list[dict]]:
    results = []
    for g in gates:
        value = stats[g["metric"]]
        ok = OPS[g["op"]](value, g["threshold"])
        results.append({**g, "value": value, "passed": bool(ok)})
    return all(r["passed"] for r in results), results
