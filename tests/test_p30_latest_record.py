import random

from conftest import assert_rows, load, run_sql

m = load("p30_latest_record")

SCHEMA = "update_id INTEGER, customer_id INTEGER, email TEXT, plan TEXT, updated_at TEXT"


def run(rows):
    return run_sql(m.QUERY, {"customer_updates": (SCHEMA, rows)})


def brute(rows):
    best = {}
    for r in rows:
        key = (r[4], r[0])
        if r[1] not in best or key > (best[r[1]][4], best[r[1]][0]):
            best[r[1]] = r
    return [(c, best[c][2], best[c][3], best[c][4]) for c in sorted(best)]


def test_columns_ties_and_nulls():
    rows = [
        (1, 10, "a@x.io", "free", "2026-01-01 10:00:00"),
        (2, 10, "a2@x.io", "pro", "2026-02-01 09:00:00"),
        (3, 20, "b@x.io", "free", "2026-03-01 08:00:00"),
        (5, 20, "b3@x.io", None, "2026-03-01 08:00:00"),   # tie on time -> higher update_id wins
        (4, 20, "b2@x.io", "pro", "2026-03-01 08:00:00"),
        (6, 30, None, "team", "2025-12-31 23:59:59"),
    ]
    cols, got = run(rows)
    assert cols == ["customer_id", "email", "plan", "updated_at"]
    assert_rows(got, [(10, "a2@x.io", "pro", "2026-02-01 09:00:00"),
                      (20, "b3@x.io", None, "2026-03-01 08:00:00"),
                      (30, None, "team", "2025-12-31 23:59:59")])


def test_matches_brute_force():
    rng = random.Random(7)
    ids = rng.sample(range(10_000), 400)
    rows = [(uid, rng.randrange(1, 60), f"e{uid}@x.io", rng.choice(["free", "pro", None]),
             f"2026-0{rng.randrange(1, 4)}-0{rng.randrange(1, 4)} 1{rng.randrange(0, 3)}:00:00") for uid in ids]
    assert_rows(run(rows)[1], brute(rows))
