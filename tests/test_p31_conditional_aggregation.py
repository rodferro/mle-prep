import random

from conftest import assert_rows, load, run_sql

m = load("p31_conditional_aggregation")

SCHEMA = "order_id INTEGER, region TEXT, order_date TEXT, amount REAL, status TEXT"
TOL = 0.0051


def run(rows):
    return run_sql(m.QUERY, {"orders": (SCHEMA, rows)})


def brute(rows):
    out = []
    for reg in sorted({r[1] for r in rows}):
        rr = [r for r in rows if r[1] == reg and r[2].startswith("2026")]
        q = [0.0] * 4
        for _, _, day, amt, st in rr:
            if st == "paid":
                q[(int(day[5:7]) - 1) // 3] += amt
        paid = sum(1 for r in rr if r[4] == "paid")
        refunded = sum(1 for r in rr if r[4] == "refunded")
        rate = round(refunded / (paid + refunded), 3) if paid + refunded else None
        out.append((reg, *(round(x, 2) for x in q), round(sum(q), 2), rate))
    return out


def test_columns_and_traps():
    rows = [
        (1, "north", "2026-01-15", 100.0, "paid"),
        (2, "north", "2026-03-31", 50.0, "paid"),      # last day of Q1
        (3, "north", "2026-04-01", 25.0, "paid"),      # first day of Q2
        (4, "north", "2026-05-01", 999.0, "refunded"),
        (5, "north", "2026-06-01", 999.0, "pending"),
        (6, "north", "2025-12-31", 999.0, "paid"),     # other year
        (7, "south", "2025-06-01", 10.0, "paid"),      # region with no 2026 orders
        (8, "west", "2026-12-31", 40.0, "pending"),    # only pending in 2026
    ]
    cols, got = run(rows)
    assert cols == ["region", "q1", "q2", "q3", "q4", "total_paid", "refund_rate"]
    assert_rows(got, [
        ("north", 150.0, 25.0, 0.0, 0.0, 175.0, 0.25),
        ("south", 0.0, 0.0, 0.0, 0.0, 0.0, None),
        ("west", 0.0, 0.0, 0.0, 0.0, 0.0, None),
    ], abs_tol=TOL)
    assert all(v is not None for row in got for v in row[1:6])   # quarters are 0, never NULL


def test_matches_brute_force():
    rng = random.Random(8)
    rows = [(i, rng.choice(["n", "s", "e", "w", "c"]),
             f"{rng.choice([2025, 2026, 2026, 2027])}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
             round(rng.uniform(5, 500), 2), rng.choice(["paid", "paid", "refunded", "pending"])) for i in range(400)]
    assert_rows(run(rows)[1], brute(rows), abs_tol=TOL)
