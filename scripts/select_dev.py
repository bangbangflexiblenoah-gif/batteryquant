"""Step 1: choose model settings on the development year only, then freeze them.

Development year: 2025 (delivery dates 2025-01-01..2025-12-31).
Test period:      2026-01-01 onward. This script never touches it.

Selection rule: lowest mean daily MAE on the development year. That is the usual
practice in price forecasting; question A asks whether it also picks the most
profitable model, so we deliberately do not select on revenue.

Writes config/frozen_<market>.json. Commit that file before running run_experiment.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batteryquant.backtest import forecast_errors  # noqa: E402
from batteryquant.data import complete_days, load_gb_exogenous, load_market  # noqa: E402
from batteryquant.features import build_features, to_grid  # noqa: E402
from batteryquant.forecast import make_forecaster  # noqa: E402

DEV = ("2025-01-01", "2025-12-31")

RIDGE = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)]
LGBM = [{"num_leaves": nl, "learning_rate": lr, "n_estimators": ne, "min_child_samples": 40}
        for nl, (lr, ne) in itertools.product((15, 31), ((0.05, 400), (0.03, 800)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["GB", "DE"])
    a = ap.parse_args()
    prices = complete_days(load_market(a.market))
    exog = load_gb_exogenous() if a.market == "GB" else None
    X = build_features(to_grid(prices), exog)
    days = pd.date_range(*DEV, freq="D")
    days = days[days.isin(prices["delivery_date"].unique())]
    GRID = {"ridge": RIDGE, "lgbm": LGBM}
    if exog is not None:
        GRID.update({"ridge_exo": RIDGE, "lgbm_exo": LGBM})
    rows = []
    for name in ("naive_d1", "naive_d7", "median4w"):
        e = forecast_errors(prices, {name: make_forecaster(name).predict_days(X, days)}, days)
        rows.append({"model": name, "params": {}, "mae": e["mae"].mean(), "seconds": 0})
        print(rows[-1], flush=True)
    for model, grid in GRID.items():
        for params in grid:
            t = time.time()
            fc = make_forecaster(model, **params).predict_days(X, days)
            e = forecast_errors(prices, {model: fc}, days)
            rows.append({"model": model, "params": params, "mae": e["mae"].mean(), "seconds": round(time.time() - t, 1)})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    frozen = {"market": a.market, "dev_period": DEV, "selection_rule": "lowest mean daily MAE on dev period",
              "models": {}, "candidates": [{**r, "params": r["params"]} for r in rows]}
    for model in GRID:
        best = res[res["model"] == model].sort_values("mae").iloc[0]
        frozen["models"][model] = best["params"]
    out = ROOT / "config" / f"frozen_{a.market}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(frozen, indent=2, default=float) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
