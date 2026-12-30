# What changes when a GB price model receives a wind forecast?

**The 2026 ridge comparison earned £1,251.14 more in the simulation. On 84 days the price forecast improved but the battery earned less.** Both statements use the same 1 MW / 2 MWh battery and £10 per MWh discharged for wear. The sample covers 355 delivery days from 1 January through 21 December. No annual extrapolation is applied.

[Open the offline explorer after downloading the repo](wind-value.html) · [Notebook in Chinese](../notebooks/wind-value.ipynb) · [SQL replication](../sql/wind_value.sql) · [Scenario table](../results/GB/wind_value.csv)

![Paired changes in daily price MAE and simulated net income](wind-value.png)

## How to read a point

Each point compares two already scored pipelines on the same local day, including clock-change days. Its horizontal coordinate is the reduction in daily MAE (base minus wind, £/MWh). Its vertical coordinate is the change in simulated net income (wind minus base, £ per day for this unit). The upper right is good on both measures. The lower right is the interesting disagreement. The axes use asinh scaling for legibility. Distances on the screen are nonlinear.

For counts, a day is near a tie if either difference is at most 0.01 in magnitude in its respective unit. Differences use the archived five-decimal CSV outputs. All days enter the monetary totals, means and intervals. **234** days have an MAE reduction above £0.01/MWh. Of those, 133 gained more than a penny, 84 lost more than a penny and 17 were within a penny. The denominator for the conditional count is 234, not 355.

| GB 2026 family | Mean daily MAE, base → wind | Change in net over 355 days | Mean daily change | Median daily change | 95% interval for mean, 7-day blocks |
|---|---:|---:|---:|---:|---:|
| Ridge | 19.88 → 16.44 £/MWh | +£1,251.14 | +£3.52 | +£0.20 | £1.59 to £6.07 |
| LightGBM | 22.39 → 18.11 £/MWh | +£1,129.07 | +£3.18 | £0.00 | £0.47 to £6.21 |

The difference between the median and mean matters. Applying a hypothetical fixed charge of £4 per day to the ridge wind pipeline changes its cumulative advantage to **−£168.86**. That exercise leaves all schedules unchanged. No supplier price or future commercial return is assumed.

## Work through 1 January 2026

This is the largest net shortfall among days where the ridge wind pipeline lowered MAE in the main 2026 setting. It was selected after seeing the results.

| Quantity | Base | With wind features |
|---|---:|---:|
| Daily price MAE | £28.22/MWh | £16.28/MWh |
| Discharged energy | 1.818 MWh | 3.578 MWh |
| Gross arbitrage income | £93.36 | £13.40 |
| Wear | £18.18 | £35.78 |
| Simulated net | £75.18 | −£22.38 |

At **17:00 UK time**, the base schedule discharged 1 MWh at a reference price of £85.49/MWh. Subtract £10 for wear to obtain £75.49 for that hour. The wind schedule stayed full, then discharged at lower prices at 20:00 and 21:00. Across all hours, gross income fell by £79.96 and extra wear cost £17.60. Together they explain the **£97.56** gap. The schedules both start and finish with 1 MWh. Changing one hour in isolation could violate energy balance.

The [hourly ledger](../results/GB/replay_2026-01-01.csv) uses archived price forecasts rounded to four decimals. The script optimises on the forecast alone, settles against IMRP, checks the physical balance, and requires each daily net to match the original within a penny. Rounding or a different solver might produce another tied schedule. A match in daily net does not prove unique hourly decisions.

## Evidence and limitations

- The baseline and wind pipelines were tuned separately on 2025. The ridge penalty differs. The comparison cannot isolate a causal wind effect. The 2026 scores had already been inspected when this analysis was designed. These are retrospective diagnostics. No new model was selected.
- The 95% percentile interval resamples paired daily differences using 4,000 sets of overlapping, non-circular seven-day blocks sampled with replacement, truncating each sample to the original length. Seed 5. Fourteen-day blocks give £1.40 to £6.33 for ridge. Dependence beyond a block and shifts in market conditions may affect the interval. It describes the mean under this resampling scheme, without adjustment for multiple scenarios.
- Net deducts the modelled discharge cost only. GB IMRP is a reference index. Orders are assumed to clear in full. Fees, other markets, network costs and actual trading frictions are excluded. See [data sources and methods](METHODS.md).
- Only the perfect-foresight optimum with the same objective and physical constraints is used as a bound. The two-hour teaching example is synthetic. In a buy-then-sell cycle, shifting both prices by £15/MWh changes net by £15 × (0.88 − 1) = −£1.80 per input MWh, enough to change the sign of a £1.44 margin.

## Reproduce from the archived tables

```sh
python scripts/wind_value.py --check
python scripts/replay_day.py --day 2026-01-01
python scripts/replay_day.py --day 2025-10-26 --out replay-autumn.csv
python -c "import duckdb,pathlib; print(duckdb.sql(pathlib.Path('sql/wind_value.sql').read_text()).fetchall())"
python -m pytest -q
```

The explorer reports SHA-256 digests for three text inputs after converting CRLF to LF. This matches the Git checkout on Windows and Linux. Other byte changes remain visible. The ledger export protects existing files. Run the first command without `--check` to rebuild the HTML and 28-row summary. Browser tests are optional and require `playwright-core` plus installed Chrome or Edge. Use `node tests/browser.cjs` and set `TEST_BROWSER=msedge` to select Edge.

Contains public sector information licensed under the Open Government Licence v3.0. Source: Low Carbon Contracts Company, IMRP actuals. Contains BMRS data © Elexon Limited copyright and database right. AI-assisted analysis.
