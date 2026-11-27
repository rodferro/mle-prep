"""
Reference solution — Problem 28 (top N per group).

1. Revenue per product (inner join, so products without sales drop out).
2. ROW_NUMBER per category ordered by revenue DESC, product_id: a total order, so
   exactly N rows per category even with ties.
3. Filter rn <= 3 in an outer query: window results can't be used in WHERE at the same
   level (that's what QUALIFY solves in other databases).

Rank on the unrounded revenue and round only for output; rounding first can create
ties that weren't there.
"""

QUERY = """
WITH revenue AS (
    SELECT p.category, p.product_id, p.name,
           SUM(oi.quantity * oi.unit_price) AS revenue
    FROM products p
    JOIN order_items oi ON oi.product_id = p.product_id
    GROUP BY p.category, p.product_id, p.name
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY category ORDER BY revenue DESC, product_id
           ) AS rn
    FROM revenue
)
SELECT category, product_id, name,
       ROUND(revenue, 2) AS revenue,
       rn AS rank_in_category
FROM ranked
WHERE rn <= 3
ORDER BY category, rank_in_category
"""
