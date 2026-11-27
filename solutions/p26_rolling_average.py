"""
Reference solution — Problem 26 (running total and 7-day rolling average).

1. Aggregate to one row per day first. Window functions over the raw sales rows would
   count individual sales, not days.
2. Running total: SUM over ROWS UNBOUNDED PRECEDING ordered by date.
3. Rolling 7 days: a RANGE frame over julianday(sale_date) covers the date VALUES
   [d - 6, d], however many rows (days with sales) fall in it. Divide by 7.0, not by
   COUNT(*), because missing days count as zero.

ROWS BETWEEN 6 PRECEDING would look at the previous 6 days WITH SALES, which can reach
back weeks when data is sparse.

To output every calendar day (including empty ones), generate dates with a recursive CTE
and LEFT JOIN the daily totals onto it.
"""

QUERY = """
WITH daily AS (
    SELECT sale_date, SUM(amount) AS daily_total
    FROM sales
    GROUP BY sale_date
)
SELECT sale_date,
       ROUND(daily_total, 2) AS daily_total,
       ROUND(SUM(daily_total) OVER (
           ORDER BY sale_date
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ), 2) AS running_total,
       ROUND(SUM(daily_total) OVER (
           ORDER BY julianday(sale_date)
           RANGE BETWEEN 6 PRECEDING AND CURRENT ROW
       ) / 7.0, 2) AS rolling_7d_avg
FROM daily
ORDER BY sale_date
"""
