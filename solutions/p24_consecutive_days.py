"""
Reference solution — Problem 24 (gaps and islands).

Within one user's distinct login days sorted ascending, ROW_NUMBER increases by 1 per
row and the date increases by 1 per day inside a streak. So date - row_number is
constant inside a streak and jumps at every gap: it works as a streak id.

julianday() gives a number for a date, so the subtraction is exact arithmetic.
Equivalent: date(login_date, '-' || rn || ' days').

Deduplicating days first matters: two logins on the same day would get two row
numbers and break the identity.
"""

QUERY = """
WITH days AS (
    SELECT DISTINCT user_id, login_date
    FROM logins
),
grouped AS (
    SELECT user_id,
           login_date,
           julianday(login_date)
             - ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_date) AS streak_key
    FROM days
)
SELECT user_id,
       MIN(login_date) AS streak_start,
       MAX(login_date) AS streak_end,
       COUNT(*)        AS streak_days
FROM grouped
GROUP BY user_id, streak_key
HAVING COUNT(*) >= 3
ORDER BY user_id, streak_start
"""
