-- Manual journals posted on a Saturday/Sunday: not wrong by itself, but a standard
-- internal-control flag that should be reviewed and approved.
SELECT DISTINCT entry_id, date, description, reference,
       CASE strftime('%w', date) WHEN '0' THEN 'Sunday' ELSE 'Saturday' END AS weekday
FROM gl
WHERE source = 'MAN'
  AND strftime('%w', date) IN ('0', '6')
ORDER BY date;
