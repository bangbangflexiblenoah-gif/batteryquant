-- Run from repository root using DuckDB. One delivery date per model and battery.
-- Independent replication of the headline comparison. Positive x and y are improvements.
WITH scored AS (
    SELECT delivery_date, forecast, mae, net
    FROM read_csv_auto('results/GB/errors.csv') AS errors
    JOIN read_csv_auto('results/GB/backtest.csv') AS bt USING (delivery_date, forecast)
    WHERE battery = '2h_deg10' AND forecast IN ('ridge', 'ridge_exo')
), paired AS (
    SELECT delivery_date,
           round(base.mae - wind.mae, 5) AS x,
           round(wind.net - base.net, 5) AS y
    FROM scored base JOIN scored wind USING (delivery_date)
    WHERE base.forecast = 'ridge' AND wind.forecast = 'ridge_exo'
)
SELECT year(delivery_date) AS delivery_year,
       count(*) AS days, count(DISTINCT delivery_date) AS unique_days,
       count(*) FILTER (WHERE x > 0.01) AS lower_mae,
       count(*) FILTER (WHERE x > 0.01 AND y < -0.01) AS lower_mae_lower_net,
       round(sum(y), 2) AS net_change_gbp, round(avg(y), 2) AS mean_change_gbp_day,
       round(median(y), 2) AS median_change_gbp_day
FROM paired
GROUP BY delivery_year ORDER BY delivery_year;
