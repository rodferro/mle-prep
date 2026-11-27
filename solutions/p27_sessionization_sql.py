"""
Reference solution — Problem 27 (sessionization in SQL).

1. Seconds since epoch with CAST(strftime('%s', ts) AS INTEGER): integer math, so
   "exactly 1800 seconds" compares exactly.
2. new_session = 1 for the first view (LAG is NULL) or a gap > 1800 s.
3. A running SUM of new_session per user numbers the sessions 1, 2, 3, ...
4. Group by (user, session) for start, end and count.

Both windows order by (seconds, rowid). The rowid tie-breaker makes the order of
identical timestamps the same in the LAG step and the running-sum step; otherwise the
row flagged as "new session" could sort after its twin and leave the twin in session 0.
"""

QUERY = """
WITH views AS (
    SELECT rowid AS rid, user_id, ts, CAST(strftime('%s', ts) AS INTEGER) AS sec
    FROM page_views
),
flagged AS (
    SELECT user_id, ts, rid, sec,
           CASE
               WHEN LAG(sec) OVER w IS NULL OR sec - LAG(sec) OVER w > 1800 THEN 1
               ELSE 0
           END AS new_session
    FROM views
    WINDOW w AS (PARTITION BY user_id ORDER BY sec, rid)
),
numbered AS (
    SELECT user_id, ts,
           SUM(new_session) OVER (
               PARTITION BY user_id ORDER BY sec, rid
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS session_id
    FROM flagged
)
SELECT user_id,
       session_id,
       MIN(ts)  AS session_start,
       MAX(ts)  AS session_end,
       COUNT(*) AS n_views
FROM numbered
GROUP BY user_id, session_id
ORDER BY user_id, session_id
"""
