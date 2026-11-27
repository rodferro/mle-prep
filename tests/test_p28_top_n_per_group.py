import random

from conftest import assert_rows, load, run_sql

m = load("p28_top_n_per_group")

PRODUCTS = "product_id INTEGER, category TEXT, name TEXT"
ITEMS = "order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL"


def run(products, items):
    return run_sql(m.QUERY, {"products": (PRODUCTS, products), "order_items": (ITEMS, items)})


def brute(products, items):
    rev = {}
    for _, pid, q, price in items:
        rev[pid] = rev.get(pid, 0.0) + q * price
    out = []
    for cat in sorted({p[1] for p in products}):
        ranked = sorted(((pid, name) for pid, c, name in products if c == cat and pid in rev),
                        key=lambda x: (-rev[x[0]], x[0]))[:3]
        out += [(cat, pid, name, round(rev[pid], 2), i + 1) for i, (pid, name) in enumerate(ranked)]
    return out


def test_columns_ties_and_unsold():
    products = [(1, "books", "A"), (2, "books", "B"), (3, "books", "C"), (4, "books", "D"), (5, "books", "E"),
                (6, "toys", "F"), (7, "toys", "G")]
    items = [
        (1, 1, 2, 10.0),   # A: 20
        (2, 2, 1, 20.0),   # B: 20 (ties with A -> lower id first)
        (3, 3, 1, 50.0),   # C: 50
        (4, 4, 3, 5.0),    # D: 15
        (5, 6, 1, 9.99),   # F: 9.99 ; G never sold ; E never sold
        (6, 3, 1, 0.5),    # C: 50.5
    ]
    cols, got = run(products, items)
    assert cols == ["category", "product_id", "name", "revenue", "rank_in_category"]
    assert_rows(got, [("books", 3, "C", 50.5, 1), ("books", 1, "A", 20.0, 2), ("books", 2, "B", 20.0, 3),
                      ("toys", 6, "F", 9.99, 1)])


def test_matches_brute_force():
    rng = random.Random(5)
    products = [(i, rng.choice(["a", "b", "c", "d"]), f"p{i}") for i in range(40)]
    items = [(o, rng.randrange(0, 45), rng.randrange(1, 4), rng.choice([5.0, 10.0, 12.5, 20.0])) for o in range(250)]
    assert_rows(run(products, items)[1], brute(products, items))
