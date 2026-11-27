"""
Reference solution — Problem 29 (ordered funnel with a time window).

Build the funnel one step at a time, each step anchored to the previous one:
    signups    first signup per user
    activated  earliest activate in [signup, signup + 7d]  (joins only to signups)
    purchased  any purchase in [activation, signup + 7d]   (joins only to activated)
Each step's table has at most one row per user, so COUNT(*) counts users.

NULLIF(x, 0) avoids division by zero; COALESCE turns the resulting NULL into 0.0.
Scalar subqueries keep the output to exactly one row even with no data at all.
"""

QUERY = """
WITH ev AS (
    SELECT user_id, event_type, CAST(strftime('%s', ts) AS INTEGER) AS sec
    FROM events
),
signups AS (
    SELECT user_id, MIN(sec) AS signup_sec
    FROM ev
    WHERE event_type = 'signup'
    GROUP BY user_id
),
activated AS (
    SELECT s.user_id, s.signup_sec, MIN(e.sec) AS activate_sec
    FROM signups s
    JOIN ev e
      ON e.user_id = s.user_id
     AND e.event_type = 'activate'
     AND e.sec BETWEEN s.signup_sec AND s.signup_sec + 604800
    GROUP BY s.user_id, s.signup_sec
),
purchased AS (
    SELECT DISTINCT a.user_id
    FROM activated a
    JOIN ev e
      ON e.user_id = a.user_id
     AND e.event_type = 'purchase'
     AND e.sec BETWEEN a.activate_sec AND a.signup_sec + 604800
),
counts AS (
    SELECT (SELECT COUNT(*) FROM signups)   AS signups,
           (SELECT COUNT(*) FROM activated) AS activated,
           (SELECT COUNT(*) FROM purchased) AS purchased
)
SELECT signups,
       activated,
       purchased,
       COALESCE(ROUND(1.0 * activated / NULLIF(signups, 0), 3), 0.0) AS activation_rate,
       COALESCE(ROUND(1.0 * purchased / NULLIF(signups, 0), 3), 0.0) AS purchase_rate
FROM counts
"""
