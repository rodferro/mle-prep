"""
Problem 32 — Customers with no orders in 2026 (SQL, anti-joins)

Tables
    customers(customer_id INTEGER, name TEXT)
    orders(order_id INTEGER, customer_id INTEGER, order_date TEXT)
        customer_id is NULL for guest checkouts; order_date is 'YYYY-MM-DD'

Return the customers who placed NO order dated in 2026 (customers with older orders
only, or with no orders at all, both count).

Output columns:
    customer_id, name
Sorted by customer_id.

There are two classic traps here; the tests hit both:
    1. NOT IN (SELECT customer_id FROM orders ...) returns NO rows at all if the
       subquery contains a NULL (x NOT IN (1, NULL) is NULL, never true).
    2. LEFT JOIN orders o ON ... WHERE o.order_date >= '2026-01-01' AND o.order_id IS NULL
       can never be true; the date condition must go in the ON clause (or use
       NOT EXISTS).

Follow-ups to discuss: NOT EXISTS vs LEFT JOIN ... IS NULL vs EXCEPT, how query
planners treat each, and semi-joins (EXISTS) for "customers who did order".
"""

QUERY = """
-- write your query here
"""
