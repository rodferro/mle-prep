"""
Problem 25 — Next-month retention by signup cohort (SQL)

Tables
    users(user_id INTEGER, signup_date TEXT)     -- 'YYYY-MM-DD', one row per user
    events(user_id INTEGER, event_date TEXT)     -- 'YYYY-MM-DD', many rows per user

A user's cohort is their signup month ('YYYY-MM'). A user is RETAINED if they have at
least one event in the calendar month right after their signup month (signup in
2026-01 -> any event in 2026-02; signup in 2026-12 -> any event in 2027-01).

Output columns:
    cohort_month          'YYYY-MM'
    cohort_size           number of users who signed up that month
    retained              number of those users retained
    retention_rate        retained / cohort_size, ROUND(..., 3)
One row per cohort that has at least one signup, including cohorts where nobody was
retained (retained = 0, retention_rate = 0.0). Sorted by cohort_month.

Events from users not in `users` are ignored.

Hint: strftime('%Y-%m', d) and date(d, 'start of month', '+1 month').
Careful: integer division in SQLite truncates (1 / 3 = 0); multiply by 1.0 first.

Follow-ups to discuss: a full retention triangle (month 1, 2, 3, ...), 30-day windows
vs calendar months, and right-censoring for the latest cohort.
"""

QUERY = """
-- write your query here
"""
