# BatteryQuant: does a better price forecast earn a battery more money?

A reproducible study of day-ahead electricity price forecasting and battery arbitrage in Great Britain, with Germany as a transfer check. It forecasts next-day hourly prices with simple baselines, ridge regression and LightGBM, schedules a 1 MW battery with a mixed-integer linear programme, scores each schedule on its historical price series, and asks which forecast errors cost money.

Status: working research prototype (December 2026). All numbers below come from `results/` and can be regenerated with the commands at the end. Revenues are for day-ahead arbitrage only, under idealised assumptions (section 4 of [docs/METHODS.md](docs/METHODS.md)); they are not estimates of what a real battery project earns.

## Explore a forecast that got more accurate and lost money

On 1 January 2026, adding wind features to the GB ridge pipeline lowered its price MAE from £28.22 to £16.28/MWh. Simulated battery net fell from £75.18 to −£22.38. The [worked example](docs/WIND-VALUE.md) reconciles all 24 hours and puts this deliberately selected day in the context of 355 days. Across the period the difference was positive. The model versions were tuned separately, so this compares pipelines without isolating the causal effect of wind.

[Download or open locally · EN / 中文](docs/wind-value.html) · [Python exercise](notebooks/wind-value.ipynb) · [DuckDB query](sql/wind_value.sql) · [28 comparisons](results/GB/wind_value.csv)

![Wind features and battery net on matched GB dates](docs/wind-value.png)

## Question

Forecasting papers rank models by MAE or RMSE. The order of cheap and expensive hours matters for storage. With conversion losses, the absolute price level also affects the margin on a cycle.

- **A. Accuracy vs value.** Does lower MAE mean more revenue, across models and day by day? At the same MAE, does the shape of the error matter?
- **B. Degradation.** How does a wear cost per MWh change cycling, revenue and the value of a good forecast?
- **C. Volatile days.** Do the forecasts hold up on the days with the largest price spreads?

## Data

| Series | Source | Licence |
|---|---|---|
| GB day-ahead hourly reference price (IMRP), 2016-2026 | Low Carbon Contracts Company | Open Government Licence v3.0 |
| GB national wind forecast, latest issue before 08:00 UTC on D-1 | Elexon BMRS (WINDFOR) | BMRS data licence |
| DE-LU day-ahead price, 2022-2026 | Bundesnetzagentur / SMARD.de via Energy-Charts | CC BY 4.0 |

Development year 2025 (model settings chosen here), test period 2026-01-01 to 2026-12-21 (scored once, after the settings were committed). 720 GB days and 722 DE days.

Two data checks changed the design. The IMRP's hour numbering has no stated time anchor, so it was inferred by correlating against UTC-stamped Elexon prices (period 1 = UK local midnight). And NESO's historic day-ahead wind archive turned out to hold forecasts issued on or after the delivery day for many recent dates; using it made the forecasts look far better than a trader could have achieved. It was replaced by Elexon forecasts selected by their publish time. Details in [docs/METHODS.md](docs/METHODS.md).

## Main results (GB, 1 MW / 2 MWh, 88% round trip, £10/MWh wear cost)

Test period 2026 (355 days):

| Forecast | MAE £/MWh | Hour-rank correlation | Net £/MW-year | Share of perfect-foresight revenue |
|---|---:|---:|---:|---:|
| Same hour last week | 30.9 | 0.77 | 25,200 | 69% |
| Median of last 4 weeks | 26.8 | 0.81 | 26,400 | 72% |
| Yesterday's price | 22.7 | 0.74 | 25,600 | 70% |
| Ridge, one model per hour | 19.9 | 0.83 | 28,300 | 78% |
| LightGBM | 22.4 | 0.82 | 27,300 | 75% |
| Ridge + wind forecast | 16.4 | 0.86 | 29,600 | 81% |
| LightGBM + wind forecast | 18.1 | 0.86 | 28,500 | 78% |
| Perfect foresight | 0 | 1 | 36,400 | 100% |

What the experiment shows so far:

1. **Across models, accuracy and value mostly agree in GB.** The rank correlation between MAE and revenue share is -0.89 (2025) and -0.96 (2026) over seven models (exact permutation p = 0.012 and 0.003), and the most accurate model was also the most profitable in both years. With seven models this is a small sample, and in Germany (five models) the same correlation is -0.70 and -0.20, not significant. The exception is among the simple baselines: yesterday's price has the lowest baseline MAE but in 2025 earned the least, about £2,200/MW-year below the four-week median (block-bootstrap 95% interval for the mean daily difference: £1.9 to £10.7 per day). Yesterday's price copies yesterday's noise, so it ranks the hours worse.
2. **Day by day, MAE says little about the share of the spread that is lost.** On the held-out 2026 days, fitted separately for each model (median over models), the within-day rank correlation of hours explains 40% of the variance in lost revenue divided by the day's spread in GB and 37% in Germany; MAE explains 2% and 4%. Adding a level-free shape error adds almost nothing. In absolute money the picture is less one-sided: MAE explains 14% (GB) and 22% (DE) of lost revenue, against 31% and 13% for rank correlation. The 2025 figures point the same way (`a2_within_model.csv`).
3. **At equal MAE, the error's shape decides the value.** Synthetic forecasts built from actual GB prices with an MAE of £15/MWh (2h battery, £10/MWh wear, five random seeds where the error is random): shifting every hour of a day by the same amount keeps 99.9% of the value, which is close to a sanity check since the hour order is unchanged; noise that is correlated from hour to hour (AR(1), rho 0.8) keeps 59-62%; flattening peaks toward the daily mean keeps 29%; independent hourly noise keeps 2-7%. Independent noise is the least realistic case, so the AR(1) row is the better guide. These constructed errors illustrate specific cases. They provide no bound for another forecast with the same MAE. The timing structure only reaches an MAE of 7.9 in GB.
4. **Wear cost makes forecasts matter more.** In 2026, as the cost rises from £0 to £40/MWh, the ridge + wind forecast's share of the perfect-foresight revenue falls from 86% to 62% (84% to 52% in 2025). At £10/MWh the ridge models cycle more than perfect foresight (1.42 against 1.30 cycles a day in 2026), so they pay wear on trades that do not work out. This is not true of every model: LightGBM cycles about as much as perfect foresight.
5. **Volatile days.** In GB in 2026 the top 10% of days by spread hold 27% of the perfect-foresight value, and every forecast captures a higher share on them (77-89%) than on other days (66-79%). 2025 shows the same (28% of value; 71-91% against 62-80%). It does not carry over fully to Germany, where in 2026 some models did worse on the volatile days. An earlier version pooled the two years.
6. **Germany**: ridge earns most and has the lowest MAE in both years. In the synthetic test, level errors cost nothing and independent noise costs most (65% kept at MAE 15), while flattened peaks cost far less than in GB (97% kept), probably because German daily spreads are larger (mean €111-156 in 2024-2026) relative to an error of 15. LightGBM lost more ground than ridge from 2025 to 2026 in both markets: in Germany its 2026 revenue was no better than yesterday's price, and in GB its 2026 MAE (22.4) was close to yesterday's (22.7). The next section explains why.

## Why LightGBM fell behind in 2026

GB prices averaged about £120/MWh in 2026 against £73-81 in 2024-2025. LightGBM was given prices as absolute levels, and the rules it learned at £70-80 did not carry over to £130-200, even though almost none of the 2026 prices were outside the range it had been trained on. The first guess recorded here, that trees cannot predict beyond their training range, was wrong: no GB hour in 2026 was above the training maximum, and in Germany 0.2% of hours were, in one month.

Mean absolute error against ridge (negative is better than ridge):

| LightGBM version | GB 2025 | GB 2026 | GB + wind 2025 | GB + wind 2026 | DE 2025 | DE 2026 |
|---|---:|---:|---:|---:|---:|---:|
| As frozen | -5% | +13% | -15% | +10% | +3% | +11% |
| Only the target relative to yesterday's mean | -2% | +13% | -15% | +7% | +5% | +10% |
| **Inputs and target relative to yesterday's mean** | -4% | -1% | -15% | -9% | +6% | +2% |
| The same, divided by yesterday's standard deviation | -5% | -7% | -14% | -13% | +8% | +4% |
| Absolute-error loss | -9% | -1% | -17% | +3% | -3% | +5% |
| Refit every week | -4% | +9% | -17% | +2% | +3% | +9% |

- **Changing the inputs is what matters.** Making only the target relative does almost nothing. With relative inputs as well, the loss against ridge disappears in GB and mostly disappears in Germany.
- **A controlled test shows the same.** Adding £40/MWh to every 2025 price at forecast time, with training data unchanged, raises the frozen model's error from 14.2 to 16.6 (10.7 to 17.8 with wind) and ridge's from 15.0 to 15.8 (12.6 to 13.4). The relative model is unaffected by construction.
- **Part of the loss has other sources.** Absolute-error loss also removes much of it, so a few extreme hours pull the squared-error model. Weekly refitting helps a little in most cases and clearly with wind.
- **Little or no effect:** random seed, dropping the month input, one year of training data. Three years, smaller trees, and trees fitted to ridge residuals recover a small part, or more of it in the wind version for the residual model.
- **Battery revenue moves too.** In 2026 the share of perfect-foresight revenue goes from 75% to 78-80% in GB, 78% to 84-85% with wind, and 81% to 86-87% in Germany. In GB without wind the smaller gain is not clear of zero (95% interval -£0.2 to £6.7 a day).

These versions were designed after the 2026 scores had been seen, so this explains 2026 and is not a fair test of a better model. On 2025 alone the relative and frozen versions score almost the same, so 2025 would not have revealed the problem. The frozen models and all results above are unchanged. Normalising prices before modelling is standard advice in the forecasting literature (for example Uniejewski, Weron and Ziel 2018); the point here is what ignoring it costs. Run `scripts/diagnose_lgbm.py`; tables are in `results/<market>/diagnosis*.csv`.

Figures: `results/GB/figures/` and `results/DE/figures/`. Full tables: `results/<market>/table_models_*.csv`, `summary.json`.

## What this is not

It is not a trading system and not a new forecasting method. The forecast-then-optimise setup and the gap between statistical and economic accuracy have been studied before (Wilson et al. 2018 for GB and Germany; Sbaraglia et al. 2025 for Italy; Maciejowska, Lipiecki and Uniejewski, [arXiv 2511.13616](https://arxiv.org/abs/2511.13616), who show on 192 German forecasts that association measures track battery income better than MAE; Mukherjee and Panda, [arXiv 2611.14030](https://arxiv.org/abs/2611.14030), who explain why a common price shift barely changes a battery schedule). Findings 2 and 3 therefore confirm known results on GB data. The contribution here is a transparent GB replication with a strict information set and a controlled error-structure experiment. Independent reviews by another AI model (DeepSeek: one on methods, one on code and reproducibility, which recomputed table values from the raw backtest) are in `docs/reviews/`, with what was changed in response in `docs/reviews/RESPONSE.md`.

## Repository

```
scripts/fetch_prices.py   download raw data with provenance manifests
scripts/select_dev.py     choose model settings on 2025 only, write config/frozen_<market>.json
scripts/run_experiment.py forecasts and battery backtest -> results/<market>/
scripts/run_synthetic.py  equal-MAE synthetic experiment over several seeds
scripts/analyse.py        tables, bootstrap, figures, summary.json
scripts/diagnose_lgbm.py  why LightGBM lost ground in 2026 (exploratory)
scripts/build_db.py       optional DuckDB copy for SQL exploration (sql/daily_spreads.sql)
src/batteryquant/         data, features, forecast, battery (MILP), backtest, synthetic
tests/                    39 Python checks including leakage, financial reconciliation and matched-day tests
docs/METHODS.md           data provenance, assumptions, limits
docs/GUIDE-ZH.md          Chinese walk-through of every method
```

## Reproduce

Python 3.13 on Windows was used; any recent Python should work.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/run_experiment.py GB     # about 15 minutes on 6 cores
.venv/Scripts/python scripts/run_synthetic.py GB     # equal-MAE experiment, 5 seeds
.venv/Scripts/python scripts/analyse.py GB
```

`scripts/fetch_prices.py all` refreshes the raw data; new snapshots will differ from the committed ones because the sources update daily.

## Licence

Code: MIT (see `LICENSE`). Data files in `data/raw/` and derived results remain under their sources' licences below.

## Attribution

Contains public sector information licensed under the Open Government Licence v3.0. Source: Low Carbon Contracts Company, IMRP actuals. Contains BMRS data © Elexon Limited copyright and database right. DE-LU day-ahead prices: Bundesnetzagentur | SMARD.de (CC BY 4.0), via Energy-Charts (Fraunhofer ISE).

Author: Yinuo (Noah) Huang. Code and analysis were developed with AI assistance (Claude and Codex, with review by DeepSeek); the author is responsible for the content.
