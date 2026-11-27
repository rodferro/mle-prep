"""
Reference solution — Problem 30 (latest record per key).

ROW_NUMBER over (customer_id ORDER BY updated_at DESC, update_id DESC) gives each
customer's rows a total order; rn = 1 is the current state. The update_id tie-breaker
makes the result deterministic when two updates share a timestamp.

The common alternative,
    JOIN (SELECT customer_id, MAX(updated_at) ...) USING (customer_id, updated_at)
returns two rows for a customer whose latest timestamp is duplicated.

ISO 8601 text ('YYYY-MM-DD HH:MM:SS') sorts correctly as text, which is why ORDER BY
on the string works here.
"""

QUERY = """
SELECT customer_id, email, plan, updated_at
FROM (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY customer_id
               ORDER BY updated_at DESC, update_id DESC
           ) AS rn
    FROM customer_updates
)
WHERE rn = 1
ORDER BY customer_id
"""
