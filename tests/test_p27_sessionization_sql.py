import datetime as dt
import random

from conftest import assert_rows, load, run_sql

m = load("p27_sessionization_sql")

SCHEMA = "user_id INTEGER, ts TEXT"
T0 = dt.datetime(2026, 4, 1, 23, 0, 0)


def t(sec):
    return (T0 + dt.timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S")


def run(rows):
    return run_sql(m.QUERY, {"page_views": (SCHEMA, rows)})


def brute(rows):
    out = []
    for u in sorted({r[0] for r in rows}):
        times = sorted(r[1] for r in rows if r[0] == u)
        sid, start, prev, n = 0, None, None, 0
        for ts in times:
            cur = dt.datetime.fromisoformat(ts)
            if prev is None or (cur - prev).total_seconds() > 1800:
                if prev is not None:
                    out.append((u, sid, start, prev_s, n))
                sid, start, n = sid + 1, ts, 0
            n += 1
            prev, prev_s = cur, ts
        out.append((u, sid, start, prev_s, n))
    return out


def test_columns_and_boundary():
    rows = [(1, t(0)), (1, t(600)), (1, t(2400)), (1, t(4201)), (1, t(6001))]
    # 600 -> 2400 is exactly 1800 s (same session); 2400 -> 4201 is 1801 s (new); 4201 -> 6001 is 1800 (same)
    cols, got = run(rows)
    assert cols == ["user_id", "session_id", "session_start", "session_end", "n_views"]
    assert_rows(got, [(1, 1, t(0), t(2400), 3), (1, 2, t(4201), t(6001), 2)])


def test_exactly_30_minutes_with_float_rounding_trap():
    # Exactly 1800 s apart, but (julianday(b) - julianday(a)) * 86400 = 1800.0000134 here
    rows = [(7, "2026-05-30 14:44:47"), (7, "2026-05-30 15:14:47"), (8, "2026-06-13 08:00:40"), (8, "2026-06-13 08:30:40")]
    assert_rows(run(rows)[1], [(7, 1, "2026-05-30 14:44:47", "2026-05-30 15:14:47", 2),
                               (8, 1, "2026-06-13 08:00:40", "2026-06-13 08:30:40", 2)])


def test_crosses_midnight_and_identical_timestamps():
    rows = [(5, t(3500)), (5, t(3500)), (5, t(3700)), (2, t(0)), (2, t(0))]
    assert_rows(run(rows)[1], [(2, 1, t(0), t(0), 2), (5, 1, t(3500), t(3700), 3)])


def test_matches_brute_force():
    rng = random.Random(4)
    rows = [(rng.randrange(1, 10), t(rng.choice([0, 1800, 1801, 3600]) * rng.randrange(0, 6) + rng.randrange(0, 4000)))
            for _ in range(400)]
    assert_rows(run(rows)[1], brute(rows))
