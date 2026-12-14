-- The suspense account must be cleared to zero before the period is closed.
SELECT g.entry_id, g.date, g.description, g.reference,
       ROUND(g.debit - g.credit, 2) AS amount
FROM gl g
JOIN accounts c ON c.account = g.account
WHERE c.type = 'Suspense'
  AND g.date BETWEEN :period_start AND :period_end
  AND ABS(g.debit - g.credit) > 0.005;
