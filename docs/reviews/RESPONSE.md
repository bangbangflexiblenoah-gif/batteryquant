# Response to the reviews

Two reviews were run by DeepSeek through Orca: `deepseek-review.md` (methods and statistics, written as a hostile examiner) and `deepseek-code-review.md` (code, leakage and reproducibility; it reran the tests and recomputed table values from `backtest.csv` and `errors.csv` with its own script, and they matched). A Codex code review was planned but its quota ran out before it started.

## Methods review

| Point | Response |
|---|---|
| (a) MAE-capture rank correlation rests on 7 models, GB only | Kept, with an exact permutation p-value (GB 0.012 and 0.003; DE 0.23 and 0.78) and the sample size stated in README. The partial correlation holding hour-rank fixed is reported in `summary.json` (`a1_extra`) but with 5-7 models it is not informative: in GB 2025 hour-rank and capture have identical ranks, so the partial is undefined in practice. |
| (b) Pooled R² inflated by between-model variation; normalisation by spread | Headline changed to the median of within-model fits (GB 0.37 vs 0.02 for MAE; DE 0.35 vs 0.05). Added fits on regret in pounds, where MAE does better (GB 0.14 vs rank 0.29; DE 0.22 vs 0.11), and this is now stated in README. Excluding the lowest-spread 10% of days changes little. Rank plus shape MAE adds nothing over rank alone. No holdout for metric selection; noted as a limit. |
| (c) Level structure is a tautology | Agreed; it is now described as a sanity check. |
| (c) Independent noise is the least realistic case | Added AR(1) noise (rho 0.8). At MAE 15 in GB it keeps about 60% of the value against 2-7% for independent noise. README now points to the AR(1) result. |
| (c) Single seed | Random structures now run over seeds 1-5 (`scripts/run_synthetic.py`); the figure shows the range. The spread across seeds is small (a few percentage points). |
| (c) Equal-MAE only within reachable range | Ceilings stated in METHODS and README (timing 7.9 in GB). |
| (c) Synthetic captures are upper bounds | Stated in README, METHODS and `synthetic.py`. |
| (d) LightGBM vs ridge is one transition | Agreed and stated in METHODS limits. Rolling-origin evaluation is on the to-do list; not done yet. |
| Leakage: wind path untested | Added two tests: the loader rejects a forecast published after 08:00 UTC on D-1, and changing later days' wind forecasts does not change features for day D. |
| Leakage: IMRP anchor inferred | Already disclosed in METHODS 2.1; kept as the first known limit. |
| Leakage: refit boundary | The code reviewer confirmed training uses days strictly before the scored month, and `test_monthly_models_never_train_on_the_scored_month` checks it. |

## Code review

| Point | Response |
|---|---|
| Synthetic experiment used one seed | Fixed (above). The synthetic step moved out of `run_experiment.py` into `run_synthetic.py`. |
| Equal-MAE ceilings | Documented (above). |
| Ridge filled missing inputs with 0 | Now fills with the training mean. The reviewer verified no scored day has a missing input, so results are unchanged. |
| Docstring said expanding window | Corrected to a fixed 730-day rolling window. |
| `backtest.summarise` unused | Removed. |
| Bootstrap is a percentile interval | Stated in code and METHODS. |
