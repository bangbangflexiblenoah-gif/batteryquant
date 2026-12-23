# Adversarial review: does forecast accuracy earn a battery more money?

Reviewer: model "deepseek" (hostile PhD examiner). Scope: statistics, experimental
design, and leakage. Sources read: `docs/METHODS.md`, `results/GB/summary.json`,
`results/GB/table_models_*.csv`, `results/GB/a2_metric_vs_regret.csv`,
`results/GB/a3_synthetic_capture.csv`, `results/GB/bootstrap_vs_yesterday.csv`,
the matching `results/DE/*` files, and `src/batteryquant/*` plus
`scripts/analyse.py`. Nothing was modified; nothing committed.

---

## (a) Across models MAE ranks revenue well; but among simple baselines the ordering inverts

**Verdict: holds with caveat (and is materially overstated as a general claim).**

The headline number is real but narrow. In GB the Spearman correlation between a
model's mean daily MAE and its revenue capture is −0.893 (dev 2025) and −0.964
(test 2026), over only **7 models** (perfect foresight excluded). That sample size
is the first problem: a rank correlation over n=7 points is a fragile statistic
dominated by a couple of points. The `_exo` models sit at the good end of *both*
axes (best MAE and best capture), and the two naive models sit at the bad end;
moving any one model can flip the sign and magnitude.

Three specific weaknesses:

1. **It does not generalise to DE.** The same statistic in DE is −0.70 (2025) and
   **−0.20 (2026)**. In DE 2026 `lgbm` has the second-worst MAE (33.5) but a
   capture indistinguishable from `naive_d1`/`naive_d7` (~0.81), and `median4w`
   has the second-worst MAE yet the second-best capture. So "across models MAE
   ranks revenue well" is a GB-2025/2026 property, not a general result.

2. **The "inversion" is the tell that the cross-model correlation is not causal.**
   `naive_d1` has the best baseline MAE (17.2 GB 2025) but the lowest revenue
   (20.1 k£/MW-yr), while `naive_d7` has the *worst* baseline MAE (21.9) but earns
   *more* (21.6). The reason is visible in the table: `naive_d1` has the lowest
   within-day Spearman (0.712) and the highest `shape_mae` (13.6) of any GB 2025
   model. MAE and within-day rank correlation are themselves collinear across this
   model set, so the cross-model MAE→revenue slope is confounded by error *shape*.
   A single-number "MAE ranks revenue" claim cannot separate "lower MAE is good"
   from "models that order the hours correctly also happen to have low MAE."

3. **Multiple-comparison / cherry-pick risk.** A1 is reported as many pairings
   (MAE vs capture, per period, per market) and the narrative selects the strongest
   (GB, ≈−0.9). No permutation/CI is attached to any Spearman value, and no
   correction for the implicit selection over markets and periods.

**Recommended check.** Report the Spearman with a permutation test over the model
set (and its 95% interval), and — decisively — report the *partial* correlation of
MAE with capture controlling for within-day Spearman (rank correlation). If the
partial correlation collapses, the honest statement is "MAE correlates with revenue
only through its correlation with hour-ordering accuracy," which is exactly what
(b) and (c) already imply. Re-run the DE table with a larger/different model set to
test whether the −0.9/−0.2 gap is a sample-size artefact.

---

## (b) Day by day, lost revenue / spread is explained by within-day rank correlation, not MAE (R² ≈ 0.4 vs 0.03)

**Verdict: holds with caveat (direction is right; the 0.4 is inflated by pooling).**

The numbers are as claimed and consistent across markets. GB pooled ("all"): R² of
`regret/actual_spread` on `1 − spearman` is 0.405 vs 0.031 on MAE. DE pooled: 0.370
vs 0.057. The *ranking* of predictors is robust — `1−spearman` (relative) beats MAE,
RMSE, shape-MAE and absolute-spread error in every market and in most individual
models. Note that even the level-free `shape_mae` is weak (GB 0.046), which is
evidence the effect is genuinely about *ordering*, not merely "level vs shape."

Caveats that keep this from being a clean claim:

1. **Pooling inflates the R².** The headline 0.40 is the "all" (pooled) row. The
   per-model `r2rel_one_minus_spearman` values are lower and spread wide (GB: 0.28
   for `lgbm_exo` to 0.46 for `naive_d1`). Pooling across models with very
   different error structures adds a *between-model* component (a model that
   systematically mis-orders hours also systematically under-earns) that is not a
   day-to-day effect. The within-model effect is real but more modest (~0.3–0.4).

2. **Regret is mechanically bounded by the spread.** `regret = pf_net − net`, and
   both terms are bounded by what the day's spread can pay. Dividing by
   `actual_spread` (clipped at 1) normalises that, but the normalisation itself
   injects structure: on low-spread days both numerator and denominator are small,
   and on high-spread days there is more "room" for both larger regret and larger
   rank deficits. The R² ≈ 0.4 is a genuine association, but it is partly a
   scale/volatility confound, not pure "ordering explains regret."

3. **A near-tautology in disguise.** For a one-cycle-per-day MILP whose objective is
   linear in prices, realised value is determined almost entirely by *which* hours
   are selected as the min and max, i.e. by the forecast's hour ordering. That
   `1−spearman` is the best per-day predictor is therefore close to definitional;
   the more interesting claim is how large the gap to MAE is (0.4 vs 0.03), and
   that gap is partly a statement about MAE being a bad per-day regressor rather
   than about rank correlation being a great one.

4. **Metric-selection over 5 metrics × 2 scalings × 8 models.** The "winner"
   (`1−spearman`, relative) is chosen after inspecting 10 candidate regressions per
   model; no holdout or correction. The consistency with A3 makes this unlikely to
   be spurious, but it should be acknowledged.

**Recommended check.** Drop the pooling: report the within-model R² distribution
only, and add a two-variable regression `regret/spread ~ (1−spearman) + shape_mae`
to show the incremental R² of ordering over level-free magnitude. Report the same
fit on *unscaled* regret (not divided by spread) and with near-zero-spread days
excluded, to show the 0.4 is not an artefact of the normalisation. A holdout split
(years or blocks) for the A2 metric selection would close the multiple-comparison
objection.

---

## (c) At equal MAE, error structure changes revenue enormously; level offset loses almost nothing, flattened peaks / noise lose most, worse with degradation cost

**Verdict: holds with caveat (qualitatively correct; two artefacts inflate the contrast).**

The direction is unambiguous and consistent in both markets. At MAE 10 (GB, 2h):
capture is 0.999 for `level`, 0.57 (`deg0`) / 0.49 (`deg10`) / 0.44 (`deg20`) for
`noise`, and 0.93 (`deg0`) / 0.78 (`deg10`) for `damped`. At MAE 15 with `deg10`,
`damped` drops to 0.29 and `noise` to 0.05 — nearly total value destruction. The
degradation-cost amplification is real: `noise` at MAE 30 goes from −0.17 (`deg0`)
to −0.83 (`deg10`) to −1.71 (`deg20`) capture in GB.

But three design artefacts exaggerate the headline:

1. **"Level loses nothing" is a tautology, not a finding.** Adding a constant to a
   forecast does not change the argmax of a linear-objective MILP, so the schedule
   is identical and realised revenue is (up to solver tolerance) unchanged. The test
   `test_level_error_keeps_hour_ranking` literally asserts this. The `level`
   structure preserves the exact hour ranking by construction; its capture ≈ 1 even
   at MAE 30 is therefore a property of the optimiser, not evidence about real
   forecasters. It does not generalise to a trader with imbalance exposure, a
   non-linear objective, or a bias that correlates with other features. The level
   arm should be presented as a sanity check, not a "structure that loses little."

2. **The noise is maximally white and thus maximally damaging.** `noise` is i.i.d.
   Gaussian per hour, which creates the maximum number of spurious local
   peaks/troughs in the daily profile — the worst possible case for a MILP that
   selects a single min and single max hour. Real forecast errors are autocorrelated
   and conditionally heteroskedastic, so a genuine forecaster sits between the
   `noise` and `damped` extremes. The "noise loses most" ranking is partly an
   artefact of choosing the least realistic error process as the most extreme case.

3. **Single seed, and unequal achievability.** The synthetic experiment uses one
   RNG seed (11). For `noise`, capture is a deterministic function of one random
   draw with no variance estimate; a different seed changes the quantitative capture
   (the sign of the negative-capture cells especially). More subtly, the equal-MAE
   framing breaks at high MAE: `damped` saturates at achieved MAE ≈ 18.5 and
   `timing` at ≈ 7.9 in GB (strength capped at 1.0), so the most dramatic
   "noise loses everything" cells (MAE 20–30) have no matching `damped`/`timing`
   cell at the *same* MAE. The clean comparison exists only for MAE ≤ ~15 (GB) /
   ≤ ~15 (DE for damped, ~14 for timing). The high-MAE contrast is asymmetric.

**Recommended check.** Re-run `noise` (and `level`'s random sign) over ~20 seeds and
report mean ± CI of capture. Add an AR(1) or block-correlated error structure at the
same MAE to see how much of the `noise` damage survives realistic smoothing. Plot
capture against *achieved* MAE (not target) and restrict the equal-MAE comparison to
the commonly achievable range (MAE ≤ 15). Present the `level` arm explicitly as the
identity/sanity baseline.

---

## (d) LightGBM degraded more than ridge from 2025 to 2026 in both markets

**Verdict: holds (in MAE and capture terms), but is one train/test split, not evidence about the methods.**

The numbers support the statement. MAE, 2025 → 2026:
- GB non-exo: `lgbm` 14.2 → 22.4 (+8.2) vs `ridge` 14.9 → 19.9 (+4.9).
- GB exo: `lgbm_exo` 10.7 → 18.1 (+7.4) vs `ridge_exo` 12.6 → 16.4 (+3.9).
- DE: `lgbm` 22.2 → 33.5 (+11.3) vs `ridge` 21.5 → 30.1 (+8.5).

Capture moves the same way: GB `ridge` capture actually *rises* (0.737 → 0.778)
while `lgbm` falls (0.769 → 0.750); DE `ridge` 0.893 → 0.886 vs `lgbm` 0.881 → 0.813.
So "degraded more" is true on both accuracy and value in both markets.

Caveats:

1. **This is one transition between one train year and one test year.** "Degraded
   more from 2025 to 2026" is a single delta per model per market — two observations.
   It is confounded with the test year's own character (Germany moved to 15-minute
   day-ahead products in Oct 2025; GB 2026 prices/volatility differ), which may
   penalise the more flexible model independently of any "robustness" property. A
   flexible model tuned on one year degrading more out-of-sample is the expected
   behaviour of *any* overfitted nonlinear learner, not a finding about LightGBM per
   se.

2. **Hyperparameters were selected on 2025 only and frozen** (`config/frozen_*.json`).
   The comparison is therefore "ridge-with-2025-tuned-α vs LightGBM-with-2025-tuned
   hyperparameters," and the ridge regularisation differs across markets (GB α=0.1,
   DE α=10). DE's heavy α=10 is likely a large part of why DE ridge is so stable;
   the cross-market "in both markets" claim partly reflects two different ridge
   configs. The DE grid was deliberately tiny (four ridge penalties, four LightGBM
   settings), so no claim about optimality should be attached.

3. **No uncertainty on the year-over-year gap.** The paired block bootstrap is only
   used for *cross-model* revenue differences vs `naive_d1` (A1), not for the
   model's own 2025→2026 degradation. There are no error bars on the "+8.2 vs +4.9"
   MAE deltas.

**Recommended check.** Replace the single split with a rolling-origin (or
multiple train/test-year) evaluation to see whether "lgbm degrades more than ridge"
repeats across many transitions, and add a paired block bootstrap on the
year-over-year MAE/revenue gap per model. Re-tune LightGBM on 2026 (or on a rolling
basis) to separate "the 2025-frozen hyperparameters degrade" from "LightGBM is
inherently less robust." Equalise the ridge regularisation across markets before
claiming a cross-market effect.

---

## Leakage risks

The project has clearly worked hard on leakage and documents it well. What remains:

1. **IMRP time anchor is an inference, not a publisher statement (METHODS 2.1).**
   The local-midnight anchor was chosen by maximising the zero-offset Spearman
   against the Elexon system price (0.628). The text also notes the 23:00 reading
   "peaks at a one-hour offset, which is the same alignment" — that is a soft
   equivalence. A one-hour misalignment would systematically shift every
   day-ahead feature by an hour and change which hour the battery buys and sells.
   The consequence would be a material (if not catastrophic) bias in *all* A1–A3
   numbers. The authors disclose this honestly; it is the single largest residual
   data risk and should be carried as an explicit caveat on every conclusion.

2. **The leakage test covers price features but not the wind path.** The only
   feature-leakage test (`tests/test_features_and_data.py::test_no_feature_uses_the_target_day`)
   perturbs target-day *prices* and checks no feature row for that day moves. It
   does not exercise `load_gb_exogenous`. The wind-cutoff guard is a
   `raise ValueError` in `data.py` (publish ≤ 08:00 UTC on D−1), which is strong but
   is a different mechanism than the price-side test. If a future change altered the
   cutoff arithmetic, no test would catch it. The earlier NESO leak (documented in
   2.2) is exactly the kind of silent, large effect this guard exists for, so it
   deserves a regression test.

3. **Monthly refit boundary.** Models are refit on the previous 730 days "that end
   before that month." The day-ahead auction for D−1 clears on D−2, so the last
   fully-available price at month start is roughly D−2. Whether the 730-day window
   is cut at end-of-previous-month inclusive or exclusive is a one- to two-day
   boundary detail; given the D−2 publication lag it is very unlikely to leak, but
   it is worth one line of confirmation that the last training row's price was
   published before the first scored day.

4. **Synthetic experiment uses actual prices by design.** All four synthetic
   structures are built from the *actual* daily profile (`synthetic.py`), so the
   controlled experiment gives the battery information a real forecaster would not
   have (the true daily mean for `damped`, the true adjacent hour for `timing`).
   This is not leakage in the A1 sense — it is the intended design — but it makes
   the synthetic captures *optimistic upper bounds* on how well a real forecaster
   with the same MAE would do. The "equal MAE → different revenue" contrast is
   real; the absolute captures are not achievable by a real model.

5. **DE hourly averaging vs 15-minute products.** Germany moved to 15-minute
   day-ahead products in Oct 2025; the data are averaged to hourly. This is a
   representativeness mismatch (documented in METHODS 6), not leakage, but it means
   the DE 2026 results describe a synthetic hourly contract the battery would not
   actually trade, which interacts with (d)'s 2025→2026 comparison.

---

## Bottom line

All four conclusions are directionally defensible and the project's honesty about
its own limits is above average. The two that should be softened most in any
write-up are (a) — the "MAE ranks revenue ≈ −0.9" is GB-only, n=7, and confounded
by error shape, and (c) — whose "level loses nothing" arm is a tautology and whose
"noise loses most" arm is inflated by maximally-white synthetic noise. The highest
value single addition across the whole study is a multi-seed + autocorrelated-noise
version of A3 and a partial-correlation version of A1, because together they would
pin down how much of the MAE→revenue story is really a "hour-ordering" story.
