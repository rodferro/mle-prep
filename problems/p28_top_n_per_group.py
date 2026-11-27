"""
Problem 28 — Top 3 products by revenue per category (SQL)

Tables
    products(product_id INTEGER, category TEXT, name TEXT)
    order_items(order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL)

Revenue of a product = Σ quantity * unit_price over its order items.

For each category, return the 3 products with the highest revenue.
    - Products with no order items are not included.
    - Ties: higher revenue first; equal revenue -> lower product_id first. Exactly
      3 rows per category (fewer if the category has fewer products with sales).

Output columns:
    category, product_id, name, revenue, rank_in_category
    (revenue ROUND(..., 2); rank_in_category 1, 2, 3)
Sorted by category, rank_in_category.

Follow-ups to discuss: what changes with RANK() or DENSE_RANK() instead of ROW_NUMBER()
(more than 3 rows when tied), QUALIFY in Snowflake/BigQuery/DuckDB, and doing this
without window functions.
"""

QUERY = """
-- write your query here
"""
