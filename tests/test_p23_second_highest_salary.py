import random

from conftest import assert_rows, load, run_sql

m = load("p23_second_highest_salary")

SCHEMA = "id INTEGER, name TEXT, department TEXT, salary INTEGER"


def run(rows):
    return run_sql(m.QUERY, {"employees": (SCHEMA, rows)})


def brute(rows):
    out = []
    for dept in sorted({r[2] for r in rows}):
        distinct = sorted({r[3] for r in rows if r[2] == dept}, reverse=True)
        if len(distinct) >= 2:
            out.append((dept, distinct[1]))
    return out


def test_columns_and_basic():
    rows = [(1, "a", "eng", 100), (2, "b", "eng", 90), (3, "c", "eng", 80), (4, "d", "ops", 50), (5, "e", "ops", 70)]
    cols, got = run(rows)
    assert cols == ["department", "second_salary"]
    assert_rows(got, [("eng", 90), ("ops", 50)])


def test_ties_at_the_top_use_distinct_values():
    rows = [(1, "a", "eng", 100), (2, "b", "eng", 100), (3, "c", "eng", 80), (4, "d", "eng", 80)]
    assert_rows(run(rows)[1], [("eng", 80)])


def test_department_with_one_distinct_salary_is_excluded():
    rows = [(1, "a", "solo", 10), (2, "b", "flat", 50), (3, "c", "flat", 50), (4, "d", "pair", 1), (5, "e", "pair", 2)]
    assert_rows(run(rows)[1], [("pair", 1)])


def test_matches_brute_force():
    rng = random.Random(0)
    rows = [(i, f"n{i}", rng.choice("abcdefg"), rng.choice([10, 20, 20, 30, 40, 40, 50])) for i in range(200)]
    rows += [(999, "lonely", "zzz", 5)]
    assert_rows(run(rows)[1], brute(rows))
