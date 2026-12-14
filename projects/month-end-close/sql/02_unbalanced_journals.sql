-- Every journal entry must balance on its own (debits = credits).
SELECT entry_id,
       MIN(date)                           AS date,
       MIN(description)                    AS description,
       ROUND(SUM(debit), 2)                AS total_debit,
       ROUND(SUM(credit), 2)               AS total_credit,
       ROUND(SUM(debit) - SUM(credit), 2)  AS difference
FROM gl
GROUP BY entry_id
HAVING ABS(SUM(debit) - SUM(credit)) > 0.005
ORDER BY entry_id;
