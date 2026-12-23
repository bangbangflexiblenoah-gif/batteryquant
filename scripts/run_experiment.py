"""Step 2: run the frozen forecasters and the battery backtest, save tidy results.

    python scripts/run_experiment.py GB
    python scripts/run_experiment.py DE

Reads config/frozen_<market>.json (written by select_dev.py and committed first).
Writes results/<market>/:
    forecasts.parquet   every forecast, day x hour, all models
    errors.csv          per-day forecast error metrics
    backtest.csv        per-day battery outcome for every forecast x battery setting
    synthetic.csv       per-day outcome for the controlled-error forecasts
    run_info.json       periods, day counts, versions, timings
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batteryquant.backtest import forecast_errors, run_backtest  # noqa: E402
from batteryquant.battery import Battery  # noqa: E402
from batteryquant.data import complete_days, load_gb_exogenous, load_market  # noqa: E402
from batteryquant.features import build_features, to_grid  # noqa: E402
from batteryquant.forecast import make_forecaster  # noqa: E402
from batteryquant.synthetic import STRUCTURES, calibrated  # noqa: E402

PERIODS = {"dev_2025": ("2025-01-01", "2025-12-31"), "test_2026": ("2026-01-01", "2026-12-31")}

# 1 MW battery; the 2-hour unit is the main case, as most GB merchant batteries
# built 2023-2025 are 1-2 h. Degradation cost is swept because nobody knows it well.
BATTERIES = {f"2h_deg{k}": Battery(power_mw=1, energy_mwh=2, degradation_per_mwh=k) for k in (0, 5, 10, 20, 40)}
BATTERIES.update({"1h_deg10": Battery(power_mw=1, energy_mwh=1, degradation_per_mwh=10),
                  "4h_deg10": Battery(power_mw=1, energy_mwh=4, degradation_per_mwh=10)})
SYN_BATTERIES = {k: BATTERIES[k] for k in ("2h_deg0", "2h_deg10", "2h_deg20")}
SYN_MAE = (5, 10, 15, 20, 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["GB", "DE"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-synthetic", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = ROOT / "results" / a.market
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ROOT / "config" / f"frozen_{a.market}.json").read_text(encoding="utf-8"))

    prices = complete_days(load_market(a.market))
    exog = load_gb_exogenous() if a.market == "GB" else None
    grid = to_grid(prices)
    X = build_features(grid, exog)
    have = set(prices["delivery_date"].unique())
    all_days = pd.DatetimeIndex([d for p in PERIODS.values() for d in pd.date_range(*p, freq="D") if d in have])

    names = ["naive_d1", "naive_d7", "median4w", "ridge", "lgbm"] + (["ridge_exo", "lgbm_exo"] if exog is not None else [])
    forecasts = {}
    for n in names:
        t = time.time()
        forecasts[n] = make_forecaster(n, **frozen["models"].get(n, {})).predict_days(X, all_days)
        print(f"{n}: {time.time() - t:.1f}s, days with full forecast {int(forecasts[n].notna().all(axis=1).sum())}", flush=True)
    long = pd.concat({k: v for k, v in forecasts.items()}, names=["forecast", "delivery_date"]).reset_index()
    long.columns = [str(c) for c in long.columns]
    long.to_csv(out / "forecasts.csv.gz", index=False, float_format="%.4f")

    # common days: every model has a full forecast, so comparisons are like for like
    ok = np.logical_and.reduce([forecasts[n].notna().all(axis=1).to_numpy() for n in names])
    common = all_days[ok]
    print("common days:", len(common), "of", len(all_days))

    err = forecast_errors(prices, forecasts, common)
    err.to_csv(out / "errors.csv", index=False, float_format="%.5f")
    bt = run_backtest(prices, forecasts, common, BATTERIES, workers=a.workers)
    bt.to_csv(out / "backtest.csv", index=False, float_format="%.5f")
    print(f"backtest done {time.time() - t0:.0f}s", flush=True)

    syn_info = []
    if not a.skip_synthetic:
        rows = []
        actual_grid = grid.reindex(common)
        for kind in STRUCTURES:
            for m in SYN_MAE:
                F, strength, achieved = calibrated(actual_grid, kind, m)
                syn_info.append({"structure": kind, "target_mae": m, "strength": strength, "achieved_mae": achieved})
                if F is None:
                    continue
                r = run_backtest(prices, {f"{kind}@{m}": F}, common, SYN_BATTERIES, workers=a.workers)
                r = r[r["forecast"] != "perfect"].copy()
                r["structure"], r["target_mae"] = kind, m
                rows.append(r)
                print(f"synthetic {kind}@{m}: strength {strength:.3f}", flush=True)
        pd.concat(rows).to_csv(out / "synthetic.csv", index=False, float_format="%.5f")

    info = {
        "market": a.market, "periods": PERIODS, "common_days": len(common), "candidate_days": len(all_days),
        "first_day": str(common.min().date()), "last_day": str(common.max().date()),
        "days_by_period": {k: int(((common >= v[0]) & (common <= v[1])).sum()) for k, v in PERIODS.items()},
        "models": names, "frozen": frozen["models"],
        "batteries": {k: vars(b) for k, b in BATTERIES.items()}, "synthetic": syn_info,
        "python": platform.python_version(), "seconds": round(time.time() - t0, 1),
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
    print("done", info["seconds"], "s")


if __name__ == "__main__":
    main()
