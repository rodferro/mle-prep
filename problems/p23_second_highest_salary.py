"""
Problem 23 — Second-highest salary per department (SQL)

Table
    employees(id INTEGER, name TEXT, department TEXT, salary INTEGER)

Write a query that returns, for every department, the second-highest DISTINCT salary.

    - "Distinct": if the top two employees both earn 100, the second-highest salary is
      the next value below 100, not 100 again.
    - Leave out departments with fewer than two distinct salaries.
    - salary is never NULL.

Output columns (exactly these names, in this order):
    department, second_salary
Sorted by department.

Write the query in QUERY below. The tests run it on SQLite (window functions and CTEs
are supported).

Follow-ups to discuss: RANK vs DENSE_RANK vs ROW_NUMBER, the classic correlated-subquery
version (SELECT MAX(salary) WHERE salary < (SELECT MAX ...)), and how you'd get the Nth
highest.
"""

QUERY = """
-- write your query here
"""
