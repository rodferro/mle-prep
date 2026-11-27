"""
Problem 24 — Login streaks: consecutive days (SQL, gaps and islands)

Table
    logins(user_id INTEGER, login_date TEXT)     -- 'YYYY-MM-DD'; a user can log in
                                                 -- several times on the same day

A streak is a maximal run of consecutive calendar days on which the user logged in at
least once. Return every streak of 3 or more days.

Output columns:
    user_id, streak_start, streak_end, streak_days
    (streak_start / streak_end as 'YYYY-MM-DD' text, streak_days an integer)
Sorted by user_id, then streak_start.

Hint: after removing duplicate days, (date - row_number) is constant within a streak.
In SQLite, julianday(d) turns a date into a number, and date(x, '-N days') shifts it.

Follow-ups to discuss: allowing one missing day inside a streak, the user's longest
streak only, and time zones (which "day" a login at 23:30 UTC belongs to).
"""

QUERY = """
-- write your query here
"""
