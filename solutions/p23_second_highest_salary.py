"""
Reference solution — Problem 23 (second-highest distinct salary per department).

- Deduplicate (department, salary) first, then DENSE_RANK by salary descending:
  rank 2 is exactly the second-highest distinct value, and departments with one
  distinct salary simply have no rank-2 row.
- With DENSE_RANK you could even skip the DISTINCT, but then a department where two
  people share the second-highest salary returns two identical rows.
- ROW_NUMBER would be wrong (ties at the top would make the duplicate "second").
- RANK would skip numbers after a tie at the top (1, 1, 3), so rank 2 may not exist.

Without window functions:
    SELECT department, MAX(salary) FROM employees e
    WHERE salary < (SELECT MAX(salary) FROM employees WHERE department = e.department)
    GROUP BY department
"""

QUERY = """
WITH distinct_salaries AS (
    SELECT DISTINCT department, salary
    FROM employees
),
ranked AS (
    SELECT department,
           salary,
           DENSE_RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS rk
    FROM distinct_salaries
)
SELECT department, salary AS second_salary
FROM ranked
WHERE rk = 2
ORDER BY department
"""
