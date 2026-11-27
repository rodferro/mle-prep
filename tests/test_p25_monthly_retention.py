import random

from conftest import assert_rows, load, run_sql

m = load("p25_monthly_retention")

USERS = "user_id INTEGER, signup_date TEXT"
TOL = 0.0011  # Python round() is half-to-even; SQLite ROUND() is half-away-from-zero
EVENTS = "user_id INTEGER, event_date TEXT"


def run(users, events):
    return run_sql(m.QUERY, {"users": (USERS, users), "events": (EVENTS, events)})


def next_month(ym):
    y, mth = int(ym[:4]), int(ym[5:7])
    return f"{y + (mth == 12)}-{(mth % 12) + 1:02d}"


def brute(users, events):
    cohorts = {}
    for u, s in users:
        cohorts.setdefault(s[:7], []).append(u)
    out = []
    for c in sorted(cohorts):
        nm = next_month(c)
        retained = {u for u in cohorts[c] if any(e[0] == u and e[1][:7] == nm for e in events)}
        out.append((c, len(cohorts[c]), len(retained), round(len(retained) / len(cohorts[c]), 3)))
    return out


def test_columns_and_basic():
    users = [(1, "2026-01-05"), (2, "2026-01-20"), (3, "2026-01-31"), (4, "2026-02-01")]
    events = [
        (1, "2026-02-01"), (1, "2026-02-15"),   # retained (counted once)
        (2, "2026-01-25"),                       # same month: not retained
        (3, "2026-03-01"),                       # two months later: not retained
        (4, "2026-03-31"),                       # retained
        (99, "2026-02-03"),                      # unknown user: ignored
    ]
    cols, got = run(users, events)
    assert cols == ["cohort_month", "cohort_size", "retained", "retention_rate"]
    assert_rows(got, [("2026-01", 3, 1, 0.333), ("2026-02", 1, 1, 1.0)])


def test_december_rolls_into_january_and_zero_cohorts_kept():
    users = [(1, "2025-12-10"), (2, "2026-03-03")]
    events = [(1, "2026-01-02")]
    assert_rows(run(users, events)[1], [("2025-12", 1, 1, 1.0), ("2026-03", 1, 0, 0.0)])


def test_matches_brute_force():
    rng = random.Random(2)
    users = [(i, f"2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}") for i in range(150)]
    events = [
        (rng.randrange(0, 170), f"{rng.choice([2026, 2027])}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}")
        for _ in range(600)
    ]
    assert_rows(run(users, events)[1], brute(users, events), abs_tol=TOL)
