"""Why did LightGBM lose ground to ridge in 2026? Exploratory, run after the 2026 scores were known.

    python scripts/diagnose_lgbm.py GB        (also GB --wind, and DE; a few minutes each)

Writes results/<market>/diagnosis[_wind]_*.csv:
    range     how often 2026 prices were outside the range each model was trained on
    variants  one change at a time: daily mean absolute error, relative to ridge
    shift     prices raised on purpose in 2025, models trained on unchanged prices
    value     battery revenue of the frozen and the two relative models
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batteryquant.backtest import run_backtest  # noqa: E402
from batteryquant.battery import Battery  # noqa: E402
from batteryquant.data import complete_days, load_gb_exogenous, load_market  # noqa: E402
from batteryquant.diagnose import PRICE_COLS, Variant  # noqa: E402
from batteryquant.features import build_features, to_grid  # noqa: E402
from batteryquant.forecast import RidgePerHour  # noqa: E402

VARIANTS = {
    "frozen": {}, "frozen, seed 1": {"seed": 1}, "frozen, seed 2": {"seed": 2},
    "refit every week": {"refit": "W-SUN"}, "train on 1 year": {"train_days": 365}, "train on 3 years": {"train_days": 1095},
    "no month input": {"drop": ("month",)}, "smaller trees": {"params": {"num_leaves": 7, "n_estimators": 300}},
    "absolute-error loss": {"params": {"objective": "l1"}}, "trees on ridge residuals": {"kind": "residual"},
    "relative target only": {"kind": "target"}, "relative inputs and target": {"kind": "relative"},
    "relative, seed 1": {"kind": "relative", "seed": 1}, "relative and scaled": {"kind": "scaled"},
}


def block_ci(d: np.ndarray, block=7, n=4000):
    rng = np.random.default_rng(5)
    k = int(np.ceil(len(d) / block))
    i = (rng.integers(0, len(d) - block + 1, (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(d)]
    return np.percentile(d[i].mean(axis=1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["GB", "DE"])
    ap.add_argument("--wind", action="store_true")
    a = ap.parse_args()
    out, tag = ROOT / "results" / a.market, "diagnosis_wind" if a.wind else "diagnosis"
    prices = complete_days(load_market(a.market))
    grid = to_grid(prices)
    X = build_features(grid, load_gb_exogenous() if a.market == "GB" else None)
    scored = pd.DatetimeIndex(pd.read_csv(out / "errors.csv", usecols=["delivery_date"], parse_dates=[0])["delivery_date"].unique())
    days = pd.date_range("2025-01-01", scored.max())
    frozen = json.loads((ROOT / "config" / f"frozen_{a.market}.json").read_text(encoding="utf-8"))["models"]
    ridge_model = RidgePerHour(use_exog=a.wind, **frozen["ridge_exo" if a.wind else "ridge"])
    dev, test = scored[scored.year == 2025], scored[scored.year == 2026]

    if not a.wind:
        rows = []
        for m in days.to_period("M").unique():
            train = grid[(grid.index >= m.start_time - pd.Timedelta(days=730)) & (grid.index < m.start_time)].to_numpy()
            now = grid[grid.index.to_period("M") == m].to_numpy()
            rows.append({"month": str(m), "mean_price": np.nanmean(now), "training_mean": np.nanmean(train),
                         "above_training_max_pct": 100 * np.mean(now > np.nanmax(train)), "below_training_min_pct": 100 * np.mean(now < np.nanmin(train)),
                         "above_training_p99_pct": 100 * np.mean(now > np.nanquantile(train, .99))})
        pd.DataFrame(rows).round(2).to_csv(out / f"{tag}_range.csv", index=False)

    fc = {"ridge": ridge_model.predict_days(X, days)}
    for name, kw in VARIANTS.items():
        fc[name] = Variant(exog=a.wind, **kw).predict(X, days)
        print(name, flush=True)
    mae = {k: (v - grid.reindex(v.index)).abs().mean(axis=1).reindex(scored) for k, v in fc.items()}
    rows = []
    for k in fc:
        lo, hi = block_ci((mae[k] - mae["ridge"])[test].to_numpy())
        rows.append({"model": k, "mae_2025": mae[k][dev].mean(), "mae_2026": mae[k][test].mean(),
                     "vs_ridge_2025_pct": 100 * (mae[k][dev].mean() / mae["ridge"][dev].mean() - 1),
                     "vs_ridge_2026_pct": 100 * (mae[k][test].mean() / mae["ridge"][test].mean() - 1),
                     "minus_ridge_2026_low": lo, "minus_ridge_2026_high": hi})
    v = pd.DataFrame(rows).round(2)
    v.to_csv(out / f"{tag}_variants.csv", index=False)
    print(v.to_string(index=False))

    # Controlled change: the days being forecast get higher prices, the training days do not.
    d25 = pd.date_range("2025-01-01", "2025-12-31")
    rows = []
    for label, mult, add in (("unchanged", 1, 0), ("+40 per MWh", 1, 40), ("x 1.5", 1.5, 0)):
        T = X.copy()
        for c in PRICE_COLS + ["y"]:
            T[c] = X[c] * mult + (0 if c == "d1_std" else add)
        truth = T.pivot(index="delivery_date", columns="hour", values="y")
        for name, kw in {"frozen": {}, "relative inputs and target": {"kind": "relative"}, "relative and scaled": {"kind": "scaled"}}.items():
            p = Variant(exog=a.wind, **kw).predict(X, d25, T)
            rows.append({"change": label, "model": name, "mae": (p - truth).abs().mean(axis=1).reindex(dev).mean() / mult})
        # ridge: fit on unchanged months, predict changed rows
        preds = []
        for m in d25.to_period("M").unique():
            s = m.start_time
            fit = ridge_model._fit(X[(X["delivery_date"] >= s - pd.Timedelta(days=730)) & (X["delivery_date"] < s)].dropna(subset=ridge_model.numeric + ["y"]))
            r = T[T["delivery_date"].dt.to_period("M") == m]
            preds.append(r[["delivery_date", "hour"]].assign(p=ridge_model._predict(fit, r)))
        p = pd.concat(preds).pivot(index="delivery_date", columns="hour", values="p")
        rows.append({"change": label, "model": "ridge", "mae": (p - truth).abs().mean(axis=1).reindex(dev).mean() / mult})
    s = pd.DataFrame(rows).pivot(index="model", columns="change", values="mae")[["unchanged", "+40 per MWh", "x 1.5"]].round(2)
    s.to_csv(out / f"{tag}_shift.csv")
    print(s.to_string())

    keep = {k: fc[k] for k in ("ridge", "frozen", "relative inputs and target", "relative and scaled")}
    bt = run_backtest(prices, keep, scored, {"2h_deg10": Battery(power_mw=1, energy_mwh=2, degradation_per_mwh=10)}, workers=2)
    bt["year"] = pd.to_datetime(bt["delivery_date"]).dt.year
    g = bt.groupby(["forecast", "year"])[["net", "pf_net"]].sum()
    val = (100 * g["net"] / g["pf_net"]).unstack().round(1).add_prefix("share_of_perfect_pct_")
    w = bt[bt["year"] == 2026].pivot(index="delivery_date", columns="forecast", values="net")
    for k in ("relative inputs and target", "relative and scaled"):
        val.loc[k, ["net_minus_frozen_2026_per_day", "low", "high"]] = [(w[k] - w["frozen"]).mean(), *block_ci((w[k] - w["frozen"]).to_numpy())]
    val.round(2).to_csv(out / f"{tag}_value.csv")
    print(val.round(2).to_string())


if __name__ == "__main__":
    main()
