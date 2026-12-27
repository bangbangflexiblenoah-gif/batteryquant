# Methods and data provenance

This file records what the pipeline does and why, in enough detail to rebuild every number. Results are in `results/`; the narrative is in the README.

## 1. Research question

Does a more accurate day-ahead price forecast earn a battery more money? The experiment fixes the battery, the market rules and the days, changes only the forecast, and scores each forecast twice: by its error (MAE and other measures) and by the net revenue of the schedule it produces.

Related work: Wilson, Barbour, Ketelaer and Kuckshinrichs (2018) estimate GB and German time-shifting revenues ([doi:10.1016/j.est.2018.04.005](https://doi.org/10.1016/j.est.2018.04.005)). Sbaraglia, Mahmoudvand and Zedda (2025) link forecasting methods to battery profit on the Italian market ([Energies 18(13) 3309](https://www.mdpi.com/1996-1073/18/13/3309)). Maciejowska, Lipiecki and Uniejewski evaluate electricity price forecasts by economic value beyond RMSE and MAE ([arXiv:2511.13616](https://arxiv.org/abs/2511.13616)). This project is a replication-style study on GB data with a controlled error-structure experiment; it does not claim a new method.

## 2. Data

| File | What | Publisher, licence | Time convention |
|---|---|---|---|
| `data/raw/gb_imrp_actuals.csv` | GB Intermittent Market Reference Price, hourly, 2016-06-30 to 2026-12-21 | Low Carbon Contracts Company, Open Government Licence v3.0 | see 2.1 |
| `data/raw/de_lu_day_ahead.csv` | DE-LU day-ahead auction price, 2022-01-01 onward | Bundesnetzagentur / SMARD.de via Fraunhofer ISE Energy-Charts, CC BY 4.0 | UTC start; 15-minute from 2025-10-01, averaged to hourly |
| `data/raw/gb_elexon_forecasts_d1_0800utc.csv` | Elexon national wind generation forecast (WINDFOR) as published at or before 08:00 UTC on D-1 | Elexon BMRS | explicit UTC start and publish time |

Every raw file has a `.manifest.json` with source URL, retrieval time, row count and SHA-256. Raw files are produced only by `scripts/fetch_prices.py` and never edited by hand.

The IMRP is "the GB Day Ahead Hourly Price published by the Intermittent Day Ahead Indices", a weighted average across the GB day-ahead indices (LCCC dataset description). It is a reference price used to settle Contracts for Difference. It is not a single exchange's clearing price, and it is unrelated to the Elexon imbalance (system) price used in GridScope GB. A battery that trades in one day-ahead auction would see a similar but not identical price.

### 2.1 IMRP time anchor

LCCC gives `IMRP_Date` and an hourly `Settlement_Period` (1-24, with 23 and 25 on clock-change Sundays) but does not state when period 1 starts. Two readings are plausible: UK local midnight, or 23:00 UK on the previous day (the CET delivery-day convention of some auctions). We tested both against the Elexon system price for 2024-2025, which carries UTC start times (taken from the GridScope GB snapshot, hourly means of half-hours). With period 1 at UK local midnight, the Spearman correlation between the two price series is 0.628 at zero offset and lower at ±1 h and ±2 h (0.596, 0.590, 0.513, 0.502). The 23:00-anchor reading peaks at a one-hour offset, which is the same alignment. We therefore use local midnight. This is an inference from data, not a publisher statement.

### 2.2 Wind forecast and the leakage we found

The first version used NESO's "Historic Day Ahead Wind Forecasts". Checking each row's `Forecast_Timestamp` against its settlement date showed that from September 2025 many days, and from 2026-05-30 every day, only had a forecast issued on the delivery day itself, and a few earlier rows were stamped weeks after delivery. In that first version (NESO wind plus NESO demand forecasts), LightGBM reached a mean daily MAE of 8.5 £/MWh on 2025 with those rows included and 12.0 after dropping every forecast issued on or after the delivery date. Much of the apparent gain was information a trader would not have had, so the NESO wind archive was dropped.

The replacement asks Elexon's WINDFOR history endpoint, for every delivery day D, for the latest publication at or before 08:00 UTC on D-1 (08:00 or 09:00 UK time, before both GB day-ahead auctions close at about 09:20 and 09:50 UK time). `load_gb_exogenous` refuses to load any row published after that cutoff. Day-ahead demand forecasts were also checked, but publications before the cutoff cover only about 10 of the 48 half-hours of D, so demand is not used.

## 3. Forecasting

Information set for day D: all prices up to and including delivery day D-1 (that auction was published on D-2), the calendar, and the wind forecast described above. Nothing observed on day D is used; `tests/test_features_and_data.py` changes every price on a target day and checks that no feature row moves.

Features: same-hour price on D-1, D-2 and D-7; mean of the previous 7 days at that hour; median of the same hour 1-4 weeks back; mean, max, min and standard deviation of D-1; 7-day mean; hour, day of week, month, weekend flag; for the `_exo` models, the hourly wind forecast for D, its daily mean, max and min, and the change in daily mean wind versus the forecast for D-1.

Models:

- `naive_d1` copies yesterday, `naive_d7` copies the same day last week, `median4w` takes the median of the same hour over the last four weeks.
- `ridge`: 24 ridge regressions, one per clock hour, on standardised inputs with day-of-week dummies.
- `lgbm`: one LightGBM model for all hours.
- `ridge_exo`, `lgbm_exo`: the same with the wind features (GB only).

Learned models are refitted at the start of every month on the previous 730 days that end before that month. Clock-change days are handled on a 24-column local-hour grid (the doubled 01:00 is averaged, the missing hour is interpolated), and forecasts are mapped back to the real 23 or 25 hours.

Model settings were chosen on 2025 only, by lowest mean daily MAE, and frozen in `config/frozen_<market>.json` before 2026 was scored. The candidate grid was deliberately small (four ridge penalties, four LightGBM settings).

## 4. Battery model

A daily mixed-integer linear programme (`src/batteryquant/battery.py`) chooses hourly charge and discharge to maximise revenue minus a degradation cost per MWh discharged, subject to power and energy limits, a round-trip efficiency of 88% split evenly between charging and discharging, no simultaneous charging and discharging (one binary per hour), and an end-of-day state of charge equal to the start (50%). It is solved with HiGHS through SciPy. The main case is 1 MW / 2 MWh with a wear cost of 10 per MWh discharged; the sweep covers 0, 5, 10, 20 and 40, and 1-hour and 4-hour units at 10.

Scoring: the schedule optimised on the forecast is settled on actual prices. Perfect foresight (optimising on actual prices) gives the upper bound for the same day. Regret = upper bound - realised net. Capture = realised net / upper bound, summed over the period.

Assumptions: price-taker, every bid clears at the reference price, no fees, network charges, imbalance exposure or ancillary-service revenue, independent days. Real GB batteries earn much of their income from balancing and frequency services and intraday trading, so the revenue figures are a day-ahead arbitrage component only and should not be read as a project's income.

## 5. Evaluation

- Periods: development 2025-01-01 to 2025-12-31; test 2026-01-01 to the last complete day in the snapshot. Only days on which every model has a full forecast are compared.
- Error measures per day: MAE, RMSE, bias, Spearman rank correlation of the hours, spread error (forecast max-min minus actual max-min), and shape MAE (MAE after removing each day's mean from both series).
- A1 adds an exact permutation p-value for the rank correlation of MAE with capture across models, and a partial rank correlation that holds the within-day hour-rank correlation fixed. With five to seven models these are descriptive.
- A2 asks which daily error measure best explains daily regret (R² of a linear fit). The headline uses fits within each model (median over models), because pooling across models adds a between-model component. Regret is fitted both divided by the day's spread and in pounds, with all days and without the lowest-spread 10%, and with rank correlation plus shape MAE together.
- A3 (`scripts/run_synthetic.py`) builds controlled forecasts from actual prices with five error structures (level, independent noise, AR(1) noise with rho 0.8, damped, timing), each calibrated by bisection to the same MAE, and compares their capture. Random structures use seeds 1-5; the figure shows the range. Damped and timing have a ceiling (GB: 18.5 and 7.9; DE: above 20 and 14.2), so comparisons above it are missing for those structures. The level structure leaves the hour order unchanged and works as a sanity check. These are examples of error structures at specified MAE on the 24-column grid. They do not bound the value of a real forecast. Only the perfect-foresight optimum under the same constraints serves as an upper benchmark.
- Uncertainty: paired moving-block bootstrap over days (7-day blocks, 4,000 resamples, percentile 95% interval) for differences in daily net revenue between models.
- Volatile days: the top 10% of days by actual daily spread, with the threshold set separately in 2025 and 2026. 2025 was used to choose model settings, so 2026 is the figure to quote.

## 6. Known limits

- The IMRP time anchor is inferred (2.1).
- One battery, one market product, no intraday re-optimisation, no ancillary services.
- The degradation cost is a single linear number; real ageing depends on depth of discharge, temperature and calendar time.
- Hourly resolution. GB settlement is half-hourly and Germany moved to 15-minute day-ahead products in October 2025.
- Germany has no exogenous features in this version, so the German run is a check of the lag-based models only.
- Two years of evaluation is short for statements about rare events, and the 2025 to 2026 comparison of model types is one train/test transition; a rolling-origin evaluation would test whether it repeats.
- Reviews of methods and code are in `docs/reviews/`, and the response to each point is in `docs/reviews/RESPONSE.md`.

## 7. Matched-day analysis

The [wind value study](WIND-VALUE.md) compares existing model pairs over matching days. The loader now derives the local delivery date from UTC, rejects a conflicting date label, missing timestamps and duplicate wind starts, then applies the D−1 08:00 UTC cutoff. The original snapshot passed unchanged. Each ledger independently checks energy conservation and reconciliation against day-level results. Raw input files and frozen settings are untouched.

## 8. Attribution

Contains public sector information licensed under the Open Government Licence v3.0. Source: Low Carbon Contracts Company, IMRP actuals.
Contains BMRS data © Elexon Limited copyright and database right.
Day-ahead prices for DE-LU: Bundesnetzagentur | SMARD.de, CC BY 4.0, via Energy-Charts (Fraunhofer ISE).
