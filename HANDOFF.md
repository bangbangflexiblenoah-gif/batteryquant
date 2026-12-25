# Handoff

State on 2026-12-25. Owner: Yinuo (Noah) Huang. Repository made public on 2026-12-23 at the owner's request; code under MIT, data under source licences.

## Done
- Data snapshots with manifests (GB IMRP, DE-LU day-ahead, Elexon D-1 wind forecasts). NESO wind archive dropped for leakage.
- Models, battery MILP, backtest; settings frozen on 2025 (`config/frozen_*.json`) before 2026 was scored.
- Analysis A1-A3, B, C for GB and DE in `results/`.
- Methods and code reviews (DeepSeek) and responses in `docs/reviews/`.
- Model scores split by year (2025 development, 2026 held out).
- LightGBM's 2026 loss diagnosed (`scripts/diagnose_lgbm.py`, README section): absolute price inputs. Exploratory; frozen models unchanged.
- 22 tests pass.

## Next
1. Rolling-origin evaluation over several years, including the 2021-2022 price rise, to test the relative-input model fairly.
2. Score the relative-input model on 2027 data without changing it.
3. More exogenous inputs (demand, solar, gas); DE wind/solar forecasts.
4. Cold-spell case study (Jan 2025) linking to the electric-thermal storage research proposal.

## Rules
- Raw data only via `scripts/fetch_prices.py`; never edit `data/raw/` by hand.
- Anything changing models or features must be chosen on 2025 only.
- Run `pytest`, `run_experiment.py`, `run_synthetic.py`, `analyse.py` after changes, and keep README numbers in step with `results/*/summary.json`.
