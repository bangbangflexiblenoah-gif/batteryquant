-- Daily price spread (max - min) and negative-price hours per year and market.
-- The spread is what a battery can arbitrage; negative hours are paid charging.
SELECT market,
       year(delivery_date)                          AS year,
       round(avg(day_max - day_min), 1)             AS mean_daily_spread,
       round(quantile_cont(day_max - day_min, 0.9), 1) AS p90_daily_spread,
       sum(neg_hours)                               AS negative_price_hours
FROM (
    SELECT market, delivery_date,
           max(price) AS day_max, min(price) AS day_min,
           sum(CASE WHEN price < 0 THEN 1 ELSE 0 END) AS neg_hours
    FROM prices
    GROUP BY market, delivery_date
)
WHERE year(delivery_date) >= 2023
GROUP BY market, year
ORDER BY market, year;
