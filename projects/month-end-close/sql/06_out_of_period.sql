-- Entries in this month's batch whose date falls outside the period being closed.
SELECT DISTINCT entry_id, date, description, reference
FROM gl
WHERE date < :period_start OR date > :period_end
ORDER BY date;
