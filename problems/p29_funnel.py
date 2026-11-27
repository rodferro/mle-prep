"""
Problem 29 — Funnel conversion: signup -> activate -> purchase (SQL)

Table
    events(user_id INTEGER, event_type TEXT, ts TEXT)
        event_type is 'signup', 'activate' or 'purchase'; ts is 'YYYY-MM-DD HH:MM:SS'.
        Users can have repeated events of any type, and events can be out of order.

Definitions (all times in seconds; use CAST(strftime('%s', ts) AS INTEGER))
    signup time      = the user's FIRST 'signup' event. Users without one are ignored.
    activated        = the user has an 'activate' event with
                       signup_time <= activate_ts <= signup_time + 7 days (604800 s).
    activation time  = the EARLIEST such qualifying 'activate' event.
    purchased        = the user is activated AND has a 'purchase' event with
                       activation_time <= purchase_ts <= signup_time + 7 days.

Output exactly one row:
    signups, activated, purchased, activation_rate, purchase_rate
    activation_rate = activated / signups, purchase_rate = purchased / signups,
    both ROUND(..., 3); 0.0 if there are no signups.

The traps: events before signup, steps out of order (purchase before activation),
events after the 7-day window, and users who repeat steps.

Follow-ups to discuss: step-to-step conversion vs overall, the funnel by signup week,
and why "any order" funnels overstate conversion.
"""

QUERY = """
-- write your query here
"""
