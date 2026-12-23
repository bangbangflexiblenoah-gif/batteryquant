# Handoff

State on 2026-12-23. Owner: Yinuo (Noah) Huang. Repository made public on 2026-12-23 at the owner's request; code under MIT, data under source licences.

## Done
- Data snapshots with manifests (GB IMRP, DE-LU day-ahead, Elexon D-1 wind forecasts). NESO wind archive dropped for leakage.
- Models, battery MILP, backtest; settings frozen on 2025 (`config/frozen_*.json`) before 2026 was scored.
- Analysis A1-A3, B, C for GB and DE in `results/`.
- Methods and code reviews (DeepSeek) and responses in `docs/reviews/`.
- Model scores split by year (2025 development, 2026 held out).
- 21 tests pass.

## Next
1. Diagnose LightGBM's 2026 degradation (errors by price level; predict change from yesterday).
2. Rolling-origin evaluation instead of a single 2025/2026 split.
3. More exogenous inputs (demand, solar, gas); DE wind/solar forecasts.
4. Cold-spell case study (Jan 2025) linking to the electric-thermal storage research proposal.

## Rules
- Raw data only via `scripts/fetch_prices.py`; never edit `data/raw/` by hand.
- Anything changing models or features must be chosen on 2025 only.
- Run `pytest`, `run_experiment.py`, `run_synthetic.py`, `analyse.py` after changes, and keep README numbers in step with `results/*/summary.json`.
