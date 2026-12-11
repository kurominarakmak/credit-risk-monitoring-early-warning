-- DuckDB monitoring queries for the normalized Freddie Mac monthly panel.
-- Run with read_parquet views named performance and origination.

-- Monthly portfolio health, active exposure, and severe delinquency.
SELECT
    report_month,
    COUNT(DISTINCT loan_id) FILTER (WHERE current_upb > 0) AS active_loans,
    SUM(current_upb) FILTER (WHERE current_upb > 0) AS active_upb,
    COUNT(DISTINCT loan_id) FILTER (WHERE current_upb > 0 AND delinq_bucket = 1) AS dpd_30_59,
    COUNT(DISTINCT loan_id) FILTER (WHERE current_upb > 0 AND delinq_bucket = 2) AS dpd_60_89,
    COUNT(DISTINCT loan_id) FILTER (
        WHERE delinq_bucket >= 3 OR delinq_status = 'RA'
           OR zero_balance_code IN ('02', '03', '09')
    ) AS severe_credit_events,
    SUM(current_upb) FILTER (
        WHERE current_upb > 0 AND (delinq_bucket >= 3 OR delinq_status = 'RA')
    ) AS severe_delinquency_upb
FROM performance
GROUP BY report_month
ORDER BY report_month;

-- Consecutive-month transition matrix; transition rates use the row count in the from-state.
WITH states AS (
    SELECT
        loan_id,
        report_month,
        CASE
            WHEN delinq_status = 'RA' THEN 'REO'
            WHEN delinq_bucket = 0 THEN 'Current'
            WHEN delinq_bucket = 1 THEN '30-59 DPD'
            WHEN delinq_bucket = 2 THEN '60-89 DPD'
            WHEN delinq_bucket >= 3 THEN '90+ DPD'
            ELSE 'Unknown'
        END AS from_state,
        LEAD(report_month) OVER (PARTITION BY loan_id ORDER BY report_month) AS next_month,
        LEAD(
            CASE
                WHEN zero_balance_code IN ('02', '03', '09') THEN 'Credit-event close'
                WHEN zero_balance_code IN ('01', '15', '16', '96') THEN 'Closed'
                WHEN delinq_status = 'RA' THEN 'REO'
                WHEN delinq_bucket = 0 THEN 'Current'
                WHEN delinq_bucket = 1 THEN '30-59 DPD'
                WHEN delinq_bucket = 2 THEN '60-89 DPD'
                WHEN delinq_bucket >= 3 THEN '90+ DPD'
                ELSE 'Unknown'
            END
        ) OVER (PARTITION BY loan_id ORDER BY report_month) AS to_state
    FROM performance
)
SELECT
    from_state,
    to_state,
    COUNT(*) AS loan_month_transitions,
    COUNT(*) * 1.0 / SUM(COUNT(*)) OVER (PARTITION BY from_state) AS transition_rate
FROM states
WHERE next_month = report_month + INTERVAL '1 month'
GROUP BY from_state, to_state
ORDER BY from_state, to_state;

-- Vintage and loan-age delinquency rates. These are sampled-cohort rates, not whole-market rates.
SELECT
    o.origination_vintage,
    p.loan_age_months,
    COUNT(DISTINCT p.loan_id) FILTER (WHERE p.current_upb > 0) AS active_loans,
    COUNT(DISTINCT p.loan_id) FILTER (
        WHERE p.current_upb > 0 AND p.delinq_bucket BETWEEN 1 AND 2
    ) AS dpd_30_89_loans,
    COUNT(DISTINCT p.loan_id) FILTER (
        WHERE p.delinq_bucket >= 3 OR p.delinq_status = 'RA'
           OR p.zero_balance_code IN ('02', '03', '09')
    ) AS severe_event_loans,
    SUM(p.current_upb) FILTER (WHERE p.current_upb > 0) AS active_upb
FROM performance p
JOIN origination o USING (loan_id)
WHERE p.loan_age_months IS NOT NULL
GROUP BY o.origination_vintage, p.loan_age_months
ORDER BY o.origination_vintage, p.loan_age_months;
