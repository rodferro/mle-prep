"""
Problem 31 — Quarterly pivot with conditional aggregation (SQL)

Table
    orders(order_id INTEGER, region TEXT, order_date TEXT, amount REAL, status TEXT)
        order_date 'YYYY-MM-DD'; status is 'paid', 'refunded' or 'pending'

Build a report of 2026 orders, one row per region. Every region that appears in
`orders` (in any year) gets a row, even with no 2026 orders.

Output columns:
    region
    q1, q2, q3, q4    total amount of PAID orders in each 2026 quarter
                      (Jan–Mar, Apr–Jun, Jul–Sep, Oct–Dec); 0 when there are none,
                      never NULL; ROUND(..., 2)
    total_paid        q1 + q2 + q3 + q4, ROUND(..., 2)
    refund_rate       2026 refunded orders / (2026 paid + 2026 refunded orders),
                      ROUND(..., 3); NULL if the region had no paid or refunded orders
                      in 2026. Pending orders count nowhere.
Sorted by region.

Hint: SUM(CASE WHEN ... THEN amount ELSE 0 END). Watch out: putting the year filter in
WHERE drops regions that only have orders in other years.

Follow-ups to discuss: PIVOT syntax in other databases, generating the columns
dynamically, and why the report should come from one pass over the table.
"""

QUERY = """
-- write your query here
"""
