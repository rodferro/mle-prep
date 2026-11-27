"""
Reference solution — Problem 31 (pivot with conditional aggregation).

One pass over orders, grouped by region; every output column is a SUM over a CASE that
picks the rows it cares about. Because the 2026 filter lives inside each CASE (not in
WHERE), regions with orders only in other years still get a row, with zeros.

ELSE 0 (not ELSE NULL / no ELSE) makes an empty quarter 0 instead of NULL.
Date ranges as half-open string comparisons ('2026-04-01' <= d < '2026-07-01') work
because ISO dates sort as text.

refund_rate: NULLIF on the denominator turns "no paid or refunded orders" into NULL
instead of a division error.
"""

QUERY = """
SELECT region,
       ROUND(SUM(CASE WHEN status = 'paid' AND order_date >= '2026-01-01' AND order_date < '2026-04-01'
                      THEN amount ELSE 0 END), 2) AS q1,
       ROUND(SUM(CASE WHEN status = 'paid' AND order_date >= '2026-04-01' AND order_date < '2026-07-01'
                      THEN amount ELSE 0 END), 2) AS q2,
       ROUND(SUM(CASE WHEN status = 'paid' AND order_date >= '2026-07-01' AND order_date < '2026-10-01'
                      THEN amount ELSE 0 END), 2) AS q3,
       ROUND(SUM(CASE WHEN status = 'paid' AND order_date >= '2026-10-01' AND order_date < '2027-01-01'
                      THEN amount ELSE 0 END), 2) AS q4,
       ROUND(SUM(CASE WHEN status = 'paid' AND order_date >= '2026-01-01' AND order_date < '2027-01-01'
                      THEN amount ELSE 0 END), 2) AS total_paid,
       ROUND(1.0 * SUM(CASE WHEN status = 'refunded' AND order_date >= '2026-01-01' AND order_date < '2027-01-01'
                            THEN 1 ELSE 0 END)
             / NULLIF(SUM(CASE WHEN status IN ('paid', 'refunded')
                                AND order_date >= '2026-01-01' AND order_date < '2027-01-01'
                               THEN 1 ELSE 0 END), 0), 3) AS refund_rate
FROM orders
GROUP BY region
ORDER BY region
"""
