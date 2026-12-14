SELECT DISTINCT entry_id, date, description, reference
FROM gl
WHERE date < :period_start OR date > :period_end
ORDER BY date;
