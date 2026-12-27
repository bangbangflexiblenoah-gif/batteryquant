"""Re-optimise two archived forecasts and reconcile the daily net difference hour by hour."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batteryquant.battery import Battery, optimise_day, settle  # noqa: E402
from batteryquant.data import complete_days, load_gb  # noqa: E402
from batteryquant.features import grid_to_periods  # noqa: E402
from batteryquant.wind_value import FAMILIES  # noqa: E402


def replay(day, model, battery, folder=ROOT / "results/GB"):
    """Only compare a matched day. Never silently use an alternative tied solution."""
    info = json.loads((folder / "run_info.json").read_text(encoding="utf8"))
    if model not in FAMILIES or battery not in info["batteries"]:
        raise ValueError("unknown model or battery")
    bat = Battery(**info["batteries"][battery])
    prices = complete_days(load_gb())
    df = prices[prices.delivery_date == pd.Timestamp(day)].copy().reset_index(drop=True)
    fc = pd.read_csv(folder / "forecasts.csv.gz")
    scores = pd.read_csv(folder / "backtest.csv")
    if not len(df) or day not in set(scores.delivery_date):
        raise ValueError("select an archived GB delivery date, e.g. 2026-01-01")
    ledger = df[["delivery_date", "period", "start_utc", "local_hour"]].copy()
    ledger["actual_gbp_mwh"] = actual = df.price.to_numpy()
    for name, side in [(model, "base"), (model + "_exo", "wind")]:
        selected = fc[(fc.delivery_date == day) & (fc.forecast == name)]
        if len(selected) != 1:
            raise ValueError(f"missing or duplicate forecast for {name}")
        hourly = selected[[str(h) for h in range(24)]].to_numpy()[0]
        pred = grid_to_periods(df, hourly)
        # Freeze the decision before settlement. The actual price only enters below.
        plan = optimise_day(pred, bat)
        cash = actual * plan.net - bat.degradation_per_mwh * plan.discharge
        saved = scores.loc[(scores.delivery_date == day) & (scores.battery == battery)
                           & (scores.forecast == name), "net"].item()
        if abs(cash.sum() - saved) > 0.01:
            raise ValueError(f"{name} differs from archive by more than £0.01. "
                             "Check forecast rounding, solver version and tied optima.")
        if abs(cash.sum() - settle(plan, actual, bat)["net"]) > 1e-6:
            raise ValueError("hourly totals disagree with settlement")
        balance = bat.s0 + np.cumsum(bat.eta * plan.charge - plan.discharge / bat.eta)
        if not np.allclose(balance, plan.soc, atol=1e-6, rtol=0) or abs(plan.soc[-1] - bat.s0) > 1e-6:
            raise ValueError("energy audit failed")
        for key, values in [("forecast_gbp_mwh", pred), ("charge_mwh", plan.charge),
                            ("discharge_mwh", plan.discharge), ("end_soc_mwh", plan.soc),
                            ("net_gbp", cash)]:
            ledger[f"{side}_{key}"] = np.asarray(values).round(8)
    ledger["difference_gbp"] = (ledger.wind_net_gbp - ledger.base_net_gbp).round(8)
    return ledger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", default="2026-01-01")
    parser.add_argument("--model", choices=FAMILIES, default="ridge")
    parser.add_argument("--battery", default="2h_deg10")
    parser.add_argument("--out", type=Path, help="new CSV path (existing files are protected)")
    args = parser.parse_args()
    ledger = replay(args.day, args.model, args.battery)
    cols = ["period", "start_utc", "base_net_gbp", "wind_net_gbp", "difference_gbp"]
    print(ledger[cols].to_string(index=False, float_format="{:.2f}".format))
    print(ledger[cols[2:]].sum().round(2).to_string())
    if args.out:
        ledger.to_csv(args.out, mode="x", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
