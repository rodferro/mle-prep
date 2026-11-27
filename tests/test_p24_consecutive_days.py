import datetime as dt
import random

from conftest import assert_rows, load, run_sql

m = load("p24_consecutive_days")

SCHEMA = "user_id INTEGER, login_date TEXT"
D0 = dt.date(2026, 2, 20)


def d(n):
    return (D0 + dt.timedelta(days=n)).isoformat()


def run(rows):
    return run_sql(m.QUERY, {"logins": (SCHEMA, rows)})


def brute(rows):
    out = []
    for u in sorted({r[0] for r in rows}):
        days = sorted({dt.date.fromisoformat(r[1]) for r in rows if r[0] == u})
        start = prev = days[0]
        for day in days[1:] + [None]:
            if day is not None and (day - prev).days == 1:
                prev = day
                continue
            n = (prev - start).days + 1
            if n >= 3:
                out.append((u, start.isoformat(), prev.isoformat(), n))
            if day is not None:
                start = prev = day
    return out


def test_columns_and_basic():
    rows = [(1, d(0)), (1, d(1)), (1, d(2)), (1, d(4)), (1, d(5))]
    cols, got = run(rows)
    assert cols == ["user_id", "streak_start", "streak_end", "streak_days"]
    assert_rows(got, [(1, d(0), d(2), 3)])


def test_duplicate_logins_same_day():
    rows = [(1, d(0)), (1, d(0)), (1, d(1)), (1, d(1)), (1, d(1)), (1, d(2))]
    assert_rows(run(rows)[1], [(1, d(0), d(2), 3)])


def test_month_boundary_and_multiple_streaks():
    # D0 is Feb 20, 2026 -> d(8), d(9), d(10) cross into March
    rows = [(2, d(i)) for i in range(7, 12)] + [(2, d(i)) for i in range(20, 23)] + [(3, d(0)), (3, d(1))]
    assert_rows(run(rows)[1], [(2, d(7), d(11), 5), (2, d(20), d(22), 3)])


def test_matches_brute_force():
    rng = random.Random(1)
    rows = [(rng.randrange(1, 8), d(rng.randrange(0, 40))) for _ in range(250)]
    assert_rows(run(rows)[1], brute(rows))
