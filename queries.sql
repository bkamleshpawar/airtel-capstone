sql
-- name: q01_filter
-- Delhi or Pune, charges 600 to 900, name starts with A, rows 6 to 15
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
-- Per plan: subscribers, average charges, churn rate in percent
SELECT s.plan_id,
       COUNT(*) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(*), 2) AS churn_rate_pct
FROM subscribers s
INNER JOIN plans p ON p.plan_id = s.plan_id
GROUP BY s.plan_id
ORDER BY s.plan_id;

-- name: q03_plan_leftjoin
-- Same plans, but including the plan nobody uses (P08 must show 0)
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
-- Agents with no ticket at all
SELECT a.agent_id, a.agent_name
FROM agents a
LEFT JOIN tickets t ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
-- Subscribers with a billing ticket or a router ticket, counted four ways
SELECT
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      UNION ALL
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_union_all,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      UNION
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_union,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      INTERSECT
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_intersect,
  (SELECT COUNT(*) FROM (
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
      EXCEPT
      SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router')) AS n_billing_only;

-- name: q06_slow_billing_subscribers
-- Two chained CTEs and a single-value subquery
WITH billing_closed AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
),
per_subscriber AS (
    SELECT subscriber_id, COUNT(*) AS n_tickets, AVG(resolution_hours) AS avg_hours
    FROM billing_closed
    GROUP BY subscriber_id
)
SELECT subscriber_id, n_tickets, ROUND(avg_hours, 2) AS avg_hours
FROM per_subscriber
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM billing_closed)
ORDER BY avg_hours DESC, subscriber_id
LIMIT 5;

-- name: q07_top_per_city
-- Top 3 charges per city with the three ranking functions and the city average
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city
                              ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK()       OVER (PARTITION BY city
                              ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city
                              ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
-- October vs September usage, percent change, 3-month moving average
WITH monthly AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
    FROM monthly_usage
)
SELECT subscriber_id,
       data_gb AS usage_oct_gb,
       prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM monthly
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
-- The feature table for Part D: one row per subscriber
WITH ticket_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_oct AS (
    SELECT subscriber_id, month,
           ROUND(100.0 * (data_gb - LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month))
                 / LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month), 2) AS usage_change_pct,
           ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                 ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT s.subscriber_id, p.line, s.contract, s.tenure_months, s.monthly_charges_inr,
       s.support_calls_30d, s.autopay,
       t.tickets_90d, t.avg_resolution_hours, h.high_priority_tickets,
       u.usage_change_pct, u.usage_3m_avg_gb,
       s.cancellation_reason, s.retention_offer_declined, s.churned
FROM subscribers s
INNER JOIN plans p ON p.plan_id = s.plan_id
INNER JOIN usage_oct u ON u.subscriber_id = s.subscriber_id AND u.month = '2026-10'
LEFT JOIN ticket_stats t ON t.subscriber_id = s.subscriber_id
LEFT JOIN high_priority h ON h.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
