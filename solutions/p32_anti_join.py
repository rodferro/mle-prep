"""
Reference solution — Problem 32 (anti-join).

NOT EXISTS is the safest anti-join:
- NULL customer_ids in orders can't match anything, so they are simply ignored.
  NOT IN breaks: c.customer_id NOT IN (1, 2, NULL) is NULL (unknown) for every row,
  so the query returns nothing.
- The 2026 condition sits inside the subquery, so "has an order, but not in 2026"
  still qualifies.

Equivalent LEFT JOIN form (the date filter must be in ON, not WHERE):
    SELECT c.customer_id, c.name
    FROM customers c
    LEFT JOIN orders o
      ON o.customer_id = c.customer_id
     AND o.order_date >= '2026-01-01' AND o.order_date < '2027-01-01'
    WHERE o.order_id IS NULL
"""

QUERY = """
SELECT c.customer_id, c.name
FROM customers c
WHERE NOT EXISTS (
    SELECT 1
    FROM orders o
    WHERE o.customer_id = c.customer_id
      AND o.order_date >= '2026-01-01'
      AND o.order_date <  '2027-01-01'
)
ORDER BY c.customer_id
"""
