"""
Tests import your code from `problems/` by default.
To run the same tests against the reference solutions:

    USE_SOLUTIONS=1 pytest
"""

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load(module_name: str):
    package = "solutions" if os.environ.get("USE_SOLUTIONS") else "problems"
    return importlib.import_module(f"{package}.{module_name}")


# ---------- helpers for the SQL problems ----------

def run_sql(query: str, tables: dict):
    """
    Create the given tables in a fresh in-memory SQLite database, run `query`,
    and return (column_names, rows).

    tables = {"name": ("col1 INTEGER, col2 TEXT", [(1, "a"), (2, "b")]), ...}
    """
    import sqlite3

    conn = sqlite3.connect(":memory:")
    try:
        for name, (schema, rows) in tables.items():
            conn.execute(f"CREATE TABLE {name} ({schema})")
            if rows:
                marks = ", ".join("?" * len(rows[0]))
                conn.executemany(f"INSERT INTO {name} VALUES ({marks})", rows)
        cur = conn.execute(query)
        if cur.description is None:
            raise AssertionError("the query did not return a result set (is QUERY empty?)")
        columns = [d[0] for d in cur.description]
        return columns, cur.fetchall()
    finally:
        conn.close()


def _sort_key(row):
    # None sorts first; mixed types compare by (type name, value)
    return tuple((v is not None, type(v).__name__ if v is not None else "", v if v is not None else 0) for v in row)


def assert_rows(got, expected, ordered=True, abs_tol=1e-6):
    """Compare result rows, with float tolerance. If not `ordered`, compare as multisets."""
    got, expected = [tuple(r) for r in got], [tuple(r) for r in expected]
    if not ordered:
        got, expected = sorted(got, key=_sort_key), sorted(expected, key=_sort_key)
    assert len(got) == len(expected), f"expected {len(expected)} rows, got {len(got)}:\n{got[:10]}"
    for i, (g, e) in enumerate(zip(got, expected)):
        assert len(g) == len(e), f"row {i}: expected {len(e)} columns, got {len(g)}"
        for gv, ev in zip(g, e):
            if isinstance(ev, float) or isinstance(gv, float):
                ok = gv is not None and ev is not None and abs(gv - ev) <= abs_tol
            else:
                ok = gv == ev
            assert ok, f"row {i}: expected {e}, got {g}"
