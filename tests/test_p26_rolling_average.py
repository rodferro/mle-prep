import datetime as dt
import random

from conftest import assert_rows, load, run_sql

m = load("p26_rolling_average")

SCHEMA = "sale_id INTEGER, sale_date TEXT, amount REAL"
D0 = dt.date(2026, 3, 1)
TOL = 0.0051  # Python's round() and SQLite's ROUND() differ on exact .xx5 ties


def d(n):
    return (D0 + dt.timedelta(days=n)).isoformat()


def run(rows):
    return run_sql(m.QUERY, {"sales": (SCHEMA, rows)})


def brute(rows):
    daily = {}
    for _, day, amt in rows:
        daily[day] = daily.get(day, 0.0) + amt
    out, running = [], 0.0
    for day in sorted(daily):
        running += daily[day]
        t = dt.date.fromisoformat(day)
        window = sum(v for k, v in daily.items() if 0 <= (t - dt.date.fromisoformat(k)).days <= 6)
        out.append((day, round(daily[day], 2), round(running, 2), round(window / 7, 2)))
    return out


def test_columns_and_dense_week():
    rows = [(i, d(i), 7.0 * (i + 1)) for i in range(8)]
    cols, got = run(rows)
    assert cols == ["sale_date", "daily_total", "running_total", "rolling_7d_avg"]
    assert_rows(got, brute(rows), abs_tol=TOL)
    assert got[6][3] == 28.0     # days 0..6: 7+14+...+49 = 196 / 7


def test_missing_days_count_as_zero():
    # sales only on days 0, 1 and 10: day 10's window is days 4..10 -> only day 10 itself
    rows = [(1, d(0), 70.0), (2, d(1), 70.0), (3, d(10), 14.0), (4, d(10), 7.0)]
    got = run(rows)[1]
    assert_rows(got, [(d(0), 70.0, 70.0, 10.0), (d(1), 70.0, 140.0, 20.0), (d(10), 21.0, 161.0, 3.0)], abs_tol=TOL)


def test_matches_brute_force():
    rng = random.Random(3)
    rows = [(i, d(rng.randrange(0, 60)), round(rng.uniform(1, 300), 2)) for i in range(300)]
    assert_rows(run(rows)[1], brute(rows), abs_tol=TOL)
