-- Trial balance: debit/credit totals and closing balance per account for the period.
-- If total debits <> total credits, the ledger itself is broken.
SELECT g.account,
       c.name,
       c.type,
       ROUND(SUM(g.debit), 2)             AS total_debit,
       ROUND(SUM(g.credit), 2)            AS total_credit,
       ROUND(SUM(g.debit - g.credit), 2)  AS balance
FROM gl g
JOIN accounts c ON c.account = g.account
WHERE g.date BETWEEN :period_start AND :period_end
GROUP BY g.account, c.name, c.type
ORDER BY g.account;
