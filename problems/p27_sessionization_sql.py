"""
Problem 27 — Sessionization in SQL

The SQL version of P06.

Table
    page_views(user_id INTEGER, ts TEXT)     -- 'YYYY-MM-DD HH:MM:SS'

A new session starts at a user's first page view, and whenever more than 30 minutes
(strictly more than 1800 seconds) have passed since that user's previous page view.
Identical timestamps belong to the same session.

Output one row per session:
    user_id
    session_id       1, 2, 3, ... per user, in time order
    session_start    first ts of the session (text, as stored)
    session_end      last ts of the session
    n_views          number of page views in the session
Sorted by user_id, session_id.

Hint: LAG(...) OVER (PARTITION BY user_id ORDER BY ts), then a running SUM of a
"new session" flag. Convert timestamps to seconds with CAST(strftime('%s', ts) AS
INTEGER). Avoid julianday() differences here: floating-point rounding can make
exactly 30 minutes look like 30.0000001.

Follow-ups to discuss: doing this incrementally on a stream, and the cost of window
functions on billions of rows (partitioning and sort keys).
"""

QUERY = """
-- write your query here
"""
