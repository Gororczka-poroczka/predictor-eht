-- Same supplier + same invoice number booked more than once = risk of paying twice.
SELECT supplier,
       invoice_no,
       COUNT(DISTINCT entry_id)          AS times_booked,
       GROUP_CONCAT(DISTINCT entry_id)   AS entries,
       ROUND(SUM(credit), 2)             AS total_booked_to_ap
FROM gl
WHERE account = 2000 AND invoice_no IS NOT NULL AND credit > 0
GROUP BY supplier, invoice_no
HAVING COUNT(DISTINCT entry_id) > 1;
