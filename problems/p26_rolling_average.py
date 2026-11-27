"""
Problem 26 — Running total and 7-day rolling average (SQL, window frames)

Table
    sales(sale_id INTEGER, sale_date TEXT, amount REAL)    -- 'YYYY-MM-DD'
Several sales can happen on the same day, and some days have no sales at all.

Output one row per day that HAS sales, with columns:
    sale_date        'YYYY-MM-DD'
    daily_total      sum of that day's amounts
    running_total    sum of daily totals from the first day up to this day
    rolling_7d_avg   average daily total over the 7 CALENDAR days ending on this day
                     (this day and the 6 before it). Days without sales count as 0, so
                     this is (sum of daily totals in that window) / 7.0
Round daily_total, running_total and rolling_7d_avg with ROUND(..., 2).
Sorted by sale_date.

The trap: a frame like ROWS BETWEEN 6 PRECEDING AND CURRENT ROW counts the previous 6
ROWS, which spans more than 7 days when some days are missing. You need a frame over
the date VALUES. SQLite supports RANGE frames with a numeric ORDER BY, e.g.
ORDER BY julianday(sale_date) RANGE BETWEEN 6 PRECEDING AND CURRENT ROW.

Follow-ups to discuss: generating a calendar table (recursive CTE) to output every day,
including empty ones, and why "average of the last 7 rows" is a common reporting bug.
"""

QUERY = """
-- write your query here
"""
