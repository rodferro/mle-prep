import random

from conftest import assert_rows, load, run_sql

m = load("p32_anti_join")

CUSTOMERS = "customer_id INTEGER, name TEXT"
ORDERS = "order_id INTEGER, customer_id INTEGER, order_date TEXT"


def run(customers, orders):
    return run_sql(m.QUERY, {"customers": (CUSTOMERS, customers), "orders": (ORDERS, orders)})


def brute(customers, orders):
    active = {o[1] for o in orders if o[1] is not None and o[2].startswith("2026")}
    return [c for c in sorted(customers) if c[0] not in active]


CUSTOMERS_ROWS = [(1, "Ana"), (2, "Bo"), (3, "Cy"), (4, "Di")]


def test_columns_and_basic():
    orders = [(10, 1, "2026-02-01"), (11, 2, "2025-11-30"), (12, 2, "2027-01-01")]
    cols, got = run(CUSTOMERS_ROWS, orders)
    assert cols == ["customer_id", "name"]
    # 2: orders only outside 2026 ; 3 and 4: no orders
    assert_rows(got, [(2, "Bo"), (3, "Cy"), (4, "Di")])


def test_guest_orders_with_null_customer_id():
    # A NOT IN (SELECT customer_id ...) solution returns nothing here
    orders = [(10, 1, "2026-02-01"), (11, None, "2026-03-01")]
    assert_rows(run(CUSTOMERS_ROWS, orders)[1], [(2, "Bo"), (3, "Cy"), (4, "Di")])


def test_old_orders_only_still_count():
    # A LEFT JOIN with the date filter in WHERE drops customer 3
    orders = [(10, 3, "2024-05-05"), (11, 1, "2026-12-31"), (12, 2, "2026-01-01")]
    assert_rows(run(CUSTOMERS_ROWS, orders)[1], [(3, "Cy"), (4, "Di")])


def test_matches_brute_force():
    rng = random.Random(9)
    customers = [(i, f"c{i}") for i in range(80)]
    orders = [(o, rng.choice([None] + list(range(90))), f"{rng.choice([2025, 2026, 2027])}-0{rng.randrange(1, 10)}-15")
              for o in range(150)]
    assert_rows(run(customers, orders)[1], brute(customers, orders))
