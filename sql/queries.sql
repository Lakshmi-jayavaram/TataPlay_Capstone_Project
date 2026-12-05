-- =====================================================
-- Q1 REVENUE BY PLAN
-- =====================================================

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_revenue,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- =====================================================
-- Q2 SUBSCRIBERS WHO NEVER SUCCESSFULLY RECHARGED
-- =====================================================

SELECT
    s.*
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- =====================================================
-- Q2 TENURE MONTHS = 0 AMONG THOSE SUBSCRIBERS
-- =====================================================

SELECT
    COUNT(*) AS tenure_zero_count
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE
    r.recharge_id IS NULL
    AND s.tenure_months = 0;

-- =====================================================
-- Q3 RANKING WITHIN CITY
-- =====================================================

WITH subscriber_totals AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.city,
        s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_value,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_value,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_number_value

FROM subscriber_totals;

-- =====================================================
-- Q3 COUNT OF RANK = 1 PER CITY
-- =====================================================

WITH subscriber_totals AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.city,
        s.subscriber_id
),
ranked AS
(
    SELECT
        city,
        subscriber_id,
        total_amount,
        RANK() OVER
        (
            PARTITION BY city
            ORDER BY total_amount DESC
        ) AS rank_value
    FROM subscriber_totals
)

SELECT
    city,
    COUNT(*) AS rank_1_count
FROM ranked
WHERE rank_value = 1
GROUP BY city
ORDER BY city;

-- =====================================================
-- Q3 KOLKATA TOP 4 ROWS
-- =====================================================

WITH subscriber_totals AS
(
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.city,
        s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_value,

    DENSE_RANK() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_value,

    ROW_NUMBER() OVER
    (
        PARTITION BY city
        ORDER BY total_amount DESC,
                 subscriber_id
    ) AS row_number_value
FROM subscriber_totals
WHERE city = 'Kolkata'
ORDER BY
    total_amount DESC,
    subscriber_id
LIMIT 4;

-- =====================================================
-- Q4 RUNNING TOTAL FOR TP00010
-- =====================================================

SELECT
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER
    (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total

FROM recharges
WHERE
    subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY
    recharge_date,
    recharge_id;