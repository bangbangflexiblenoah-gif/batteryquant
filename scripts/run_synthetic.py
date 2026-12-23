"""Controlled equal-MAE experiment (question A3), run over several random seeds.

    python scripts/run_synthetic.py GB

Uses the same days as results/<market>/backtest.csv. Random structures (level sign,
independent noise, AR(1) noise) are drawn with seeds 1..N; damped and timing are
deterministic. Writes results/<market>/synthetic.csv.gz (one row per day x battery x
structure x MAE x seed).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batteryquant.backtest import run_backtest  # noqa: E402
from batteryquant.battery import Battery  # noqa: E402
from batteryquant.data import complete_days, load_market  # noqa: E402
from batteryquant.features import to_grid  # noqa: E402
from batteryquant.synthetic import RANDOM, STRUCTURES, calibrated  # noqa: E402

BATTERIES = {f"2h_deg{k}": Battery(power_mw=1, energy_mwh=2, degradation_per_mwh=k) for k in (0, 10, 20)}
TARGETS = (5, 10, 15, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["GB", "DE"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    res = ROOT / "results" / a.market
    days = pd.DatetimeIndex(sorted(pd.read_csv(res / "backtest.csv", usecols=["delivery_date"], parse_dates=["delivery_date"])["delivery_date"].unique()))
    prices = complete_days(load_market(a.market))
    A = to_grid(prices).reindex(days)
    rows = []
    for kind in STRUCTURES:
        seeds = range(1, a.seeds + 1) if kind in RANDOM else [0]
        for m in TARGETS:
            for seed in seeds:
                F, strength, achieved = calibrated(A, kind, m, seed=seed)
                if F is None:
                    print(f"{kind}@{m}: unreachable (max MAE {achieved:.1f})", flush=True)
                    break
                r = run_backtest(prices, {"syn": F}, days, BATTERIES, workers=a.workers)
                r = r[r["forecast"] != "perfect"].copy()
                r["structure"], r["target_mae"], r["seed"], r["achieved_mae"], r["strength"] = kind, m, seed, achieved, strength
                rows.append(r.drop(columns=["forecast"]))
                print(f"{kind}@{m} seed {seed}: strength {strength:.3f}", flush=True)
    pd.concat(rows).to_csv(res / "synthetic.csv.gz", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
