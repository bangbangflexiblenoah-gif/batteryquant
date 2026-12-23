# Independent code and reproducibility review

Reviewer: DeepSeek (independent). Scope: `src/batteryquant/*.py`, `scripts/*.py`,
`tests/*.py`, `config/*.json`, `results/*/summary.json` and the derived CSVs.
No files were modified; no commits, pushes or branches were created.

Reproducibility first: `.venv/Scripts/python.exe -m pytest -q` passes **21/21** in
~22 s. I recomputed three numbers in `results/GB/table_models_test_2026.csv` directly
from `results/GB/backtest.csv` and `results/GB/errors.csv` with my own script (not
`analyse.py`) and they match to the printed precision: `lgbm_exo` capture 0.7817,
`net_per_mw_year` 28454.18, `cycles_per_day` 1.2712, `losing_days` 15; `ridge` MAE
19.8788, RMSE 29.4482, Spearman 0.8284. A DE spot-check (`lgbm` capture 0.8128,
`net_per_mw_year` 72799.35) also matches. The pipeline is reproducible.

---

## Critical

None found. The core numerical claims (battery model, leakage discipline, error
metrics, annualisation) hold up under inspection.

## Important

### 1. Synthetic A3 experiment uses a single RNG seed, contradicting the documented claim
- `scripts/run_experiment.py:92` calls `calibrated(actual_grid, kind, m)` with no `seed`,
  so every structure and every MAE level uses the default `seed=11`.
- `src/batteryquant/synthetic.py:22-23` states "random structures depend on the seed, so
  they are run over several seeds", and `synthetic.py:61` hard-codes `seed: int = 11`.
- Failure scenario: the `noise`, `ar1` and (sign of) `level` structures each produce a
  *single* random realisation. The A3 capture differences for `noise`/`ar1` are one draw,
  not an average over seeds, so the conclusion "same MAE, different error shape, different
  revenue" is not demonstrated to be robust for the random structures. A single lucky or
  unlucky draw could move a capture by a non-trivial amount.
- Suggested fix: loop over several seeds in `run_experiment.py` (e.g. `for seed in (11, 22, 33, …)`)
  and average the per-(structure, MAE) captures, or at minimum drop the "several seeds" claim
  from the docstring if the single-seed design is intended.

### 2. A3 "equal-MAE" comparison is not like-for-like for `timing` and `damped`
- `src/batteryquant/synthetic.py:64` sets `hi = 1.0` for `timing`/`damped`, and
  `synthetic.py:70-71` returns `None` when the target MAE is unreachable.
- Consequence visible in `results/GB/run_info.json`: `timing` saturates at achieved MAE
  ≈ 7.92 £/MWh (so target MAE 10/15/20/30 produce no forecast), and `damped` saturates at
  ≈ 18.53 (so 20/30 produce no forecast). `timing` therefore has exactly one usable point
  (MAE 5) in the A3 figure, and `damped` stops at 15. The claim that structures are compared
  "at equal MAE" is only true over a narrow, structure-specific range.
- Suggested fix: state the achievable-MAE ceiling explicitly in METHODS.md/synthetic.py and
  either restrict the comparison to MAE levels all structures can reach, or acknowledge that
  `timing` is compared at a single MAE point.

## Minor

### 3. `RidgePerHour._predict` silently imputes NaN features with 0.0
- `src/batteryquant/forecast.py:103` (`filled = np.nan_to_num(A, nan=0.0)`), while training
  drops any row with a NaN in a numeric feature (`forecast.py:66`), and LightGBM handles NaN
  natively (`forecast.py:130-131`). The three models therefore treat a missing feature value
  inconsistently, and ridge's substitution of 0.0 is arbitrary.
- Not currently exercised: after `wind` pivoting/`interpolate(axis=1, limit=3)` in
  `features.py:58-59` the GB wind grid has no NaN on scored days (verified against
  `gb_elexon_forecasts_d1_0800utc.csv`). It is a latent inconsistency if the loader ever
  returns a gap wider than the interpolation limit.

### 4. Docstring/implementation mismatch on the training window
- `src/batteryquant/forecast.py:8-11` says "an expanding-then-rolling window", but
  `_Monthly.predict_days` (`forecast.py:65-66`) is a fixed rolling window of `train_days=730`
  days ending the day before the month. There is no expanding component.
- Suggested fix: correct the docstring to "a fixed 730-day rolling window".

### 5. `backtest.summarise` is dead code
- `src/batteryquant/backtest.py:97-108` is never called by `scripts/analyse.py`, which
  re-implements the same aggregation (`analyse.py:75-97`). Not a bug, but the two
  definitions of `capture`/`rmse` could drift. Consider deleting or routing `analyse.py`
  through it.

### 6. Bootstrap interval is a plain percentile interval
- `scripts/analyse.py:39-48` reports a 95% percentile interval from a moving-block bootstrap
  (7-day blocks, 4 000 resamples). It is not bias-corrected or studentised, and the resampled
  series is truncated to length `T` (`[:, :T]`). This is a reasonable choice but worth stating
  as a percentile interval (as the code comments already do).

---

## What checked out fine

- **Information leakage (question 1): none found.** `features.py` uses only `shift(1/2/7)`,
  a trailing 7-day same-hour mean (`grid.shift(1).rolling(7)`), and `med4w_samehour`
  (median of shifts 7/14/21/28, i.e. D-7..D-28 — all before D). `wind_vs_d1`
  (`features.py:64`) is the D forecast (published D-1) minus the D-1 forecast (published D-2),
  both known on D-1. `load_gb_exogenous` re-checks `publish_utc <= D-1 08:00 UTC`
  (`data.py:113-115`); verified `(pub > cutoff).any() == False` on the committed file. The
  monthly refit (`forecast.py:64-66`) trains strictly on days `<` the month being scored. The
  tests `test_no_feature_uses_the_target_day` and `test_monthly_models_never_train_on_the_scored_month`
  enforce this and pass.
- **Clock-change handling:** `complete_days` (`data.py:81-91`) correctly expects 23/24/25-hour
  days; the autumn 01:00 duplicate is averaged by `to_grid`'s pivot, the spring missing hour is
  interpolated within the day, and `grid_to_periods` maps the 24-column grid back to the real
  hours. Tests confirm 23 h on 2025-03-30 and 25 h on 2025-10-26 with `local_hour` `[0,1,1,…]`.
- **Battery MILP (question 2): correct.** Energy balance `s_t = s_{t-1} + η·c_t − d_t/η`
  with `η = √0.88` (even efficiency split), the binary `u_t` forbids simultaneous
  charge/discharge, `s_T = s_0`, degradation cost `k·Σd_t` is in the objective and in
  `settle`, units are consistent (£/MWh × MWh = £). Verified against the hand example and the
  bound/upper-bound tests.
- **Settlement & evaluation:** `run_backtest` optimises on the forecast and settles on actual
  prices; `regret = pf_net − net ≥ 0`; `capture = Σnet/Σpf_net`; `net_per_mw_year = Σnet/days×365`
  (correct per MW since `power_mw=1`). `forecast_errors` MAE/RMSE/bias/Spearman/spread/shape-MAE
  definitions are as documented and reproduce.
- **Data provenance:** raw files carry SHA-256 manifests; `load_gb`/`load_de` local-time anchoring
  matches the METHODS.md inference (local midnight for GB, UTC for DE).

## Notes on the existing `docs/reviews/deepseek-review.md`

That file already records caveats that match several findings here (the `level` structure being
near a sanity check, synthetic captures as upper bounds, seed dependence). This review
independently confirms the seed-dependence caveat and pinpoints the concrete code site
(`run_experiment.py:92`), which is still a single seed and not "several seeds".
