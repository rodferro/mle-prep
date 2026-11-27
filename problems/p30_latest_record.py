"""
Problem 30 — Deduplicate to the latest record per customer (SQL)

Table
    customer_updates(update_id INTEGER, customer_id INTEGER, email TEXT, plan TEXT,
                     updated_at TEXT)            -- 'YYYY-MM-DD HH:MM:SS'

A CDC (change data capture) feed writes a new row every time a customer changes.
Return each customer's current state: their most recent row.
    - Most recent = latest updated_at. If several rows share the latest updated_at,
      take the one with the HIGHEST update_id.
    - email and plan can be NULL; return them as stored (NULL stays NULL).

Output columns:
    customer_id, email, plan, updated_at
Sorted by customer_id.

Follow-ups to discuss: why "GROUP BY customer_id with MAX(updated_at)" plus a join back
returns duplicates on ties, soft deletes (an 'is_deleted' flag on the latest row), and
building this incrementally (MERGE into a current-state table).
"""

QUERY = """
-- write your query here
"""
