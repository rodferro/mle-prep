"""
Reference solution — Problem 25 (next-month retention).

1. Per user: cohort month and the month that counts as "next".
2. Retained users: a JOIN to events on user and event month = next month. DISTINCT,
   because one user with many events must count once.
3. LEFT JOIN users to retained users and aggregate per cohort, so cohorts with nobody
   retained still show up with 0.

1.0 * x / y forces real division; SQLite's integer division would give 0.
'start of month', '+1 month' handles the December -> January rollover.
"""

QUERY = """
WITH cohorts AS (
    SELECT user_id,
           strftime('%Y-%m', signup_date) AS cohort_month,
           strftime('%Y-%m', date(signup_date, 'start of month', '+1 month')) AS next_month
    FROM users
),
retained AS (
    SELECT DISTINCT c.user_id
    FROM cohorts c
    JOIN events e
      ON e.user_id = c.user_id
     AND strftime('%Y-%m', e.event_date) = c.next_month
)
SELECT c.cohort_month,
       COUNT(*)                                       AS cohort_size,
       COUNT(r.user_id)                               AS retained,
       ROUND(1.0 * COUNT(r.user_id) / COUNT(*), 3)    AS retention_rate
FROM cohorts c
LEFT JOIN retained r ON r.user_id = c.user_id
GROUP BY c.cohort_month
ORDER BY c.cohort_month
"""
