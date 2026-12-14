SELECT DISTINCT entry_id, date, description, reference,
       CASE strftime('%w', date) WHEN '0' THEN 'Sunday' ELSE 'Saturday' END AS weekday
FROM gl
WHERE source = 'MAN'
  AND strftime('%w', date) IN ('0', '6')
ORDER BY date;
