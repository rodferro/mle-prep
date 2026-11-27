import datetime as dt
import random

from conftest import assert_rows, load, run_sql

m = load("p29_funnel")

SCHEMA = "user_id INTEGER, event_type TEXT, ts TEXT"
T0 = dt.datetime(2026, 5, 1, 12, 0, 0)
DAY = 86400
TOL = 0.0011  # Python round() is half-to-even; SQLite ROUND() is half-away-from-zero


def t(sec):
    return (T0 + dt.timedelta(seconds=sec)).strftime("%Y-%m-%d %H:%M:%S")


def run(rows):
    return run_sql(m.QUERY, {"events": (SCHEMA, rows)})


def brute(rows):
    sec = lambda ts: int((dt.datetime.fromisoformat(ts) - dt.datetime(1970, 1, 1)).total_seconds())
    by_user = {}
    for u, typ, ts in rows:
        by_user.setdefault(u, []).append((typ, sec(ts)))
    s = a = p = 0
    for evs in by_user.values():
        signs = [x for typ, x in evs if typ == "signup"]
        if not signs:
            continue
        s += 1
        su = min(signs)
        acts = [x for typ, x in evs if typ == "activate" and su <= x <= su + 7 * DAY]
        if not acts:
            continue
        a += 1
        ac = min(acts)
        if any(typ == "purchase" and ac <= x <= su + 7 * DAY for typ, x in evs):
            p += 1
    rate = lambda k: round(k / s, 3) if s else 0.0
    return [(s, a, p, rate(a), rate(p))]


def test_columns_and_traps():
    rows = [
        # user 1: full funnel
        (1, "signup", t(0)), (1, "activate", t(DAY)), (1, "purchase", t(2 * DAY)),
        # user 2: purchase BEFORE activation only -> activated, not purchased
        (2, "signup", t(0)), (2, "purchase", t(100)), (2, "activate", t(200)),
        # user 3: activation after 7 days -> not activated
        (3, "signup", t(0)), (3, "activate", t(7 * DAY + 1)), (3, "purchase", t(7 * DAY + 2)),
        # user 4: activation before signup only -> not activated
        (4, "activate", t(-10)), (4, "signup", t(0)),
        # user 5: no signup at all -> ignored
        (5, "activate", t(0)), (5, "purchase", t(1)),
        # user 6: repeated steps; exactly at the 7-day edge counts
        (6, "signup", t(0)), (6, "signup", t(50)), (6, "activate", t(10)), (6, "activate", t(20)),
        (6, "purchase", t(7 * DAY)),
    ]
    cols, got = run(rows)
    assert cols == ["signups", "activated", "purchased", "activation_rate", "purchase_rate"]
    assert_rows(got, [(5, 3, 2, 0.6, 0.4)])


def test_no_signups():
    assert_rows(run([(1, "purchase", t(0))])[1], [(0, 0, 0, 0.0, 0.0)])


def test_matches_brute_force():
    rng = random.Random(6)
    rows = [(rng.randrange(0, 60), rng.choice(["signup", "activate", "activate", "purchase"]),
             t(rng.randrange(-2 * DAY, 10 * DAY))) for _ in range(500)]
    assert_rows(run(rows)[1], brute(rows), abs_tol=TOL)
