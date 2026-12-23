"""Forecast -> schedule -> settle, one delivery day at a time.

For every day D and every forecast:
  1. optimise the battery on the *forecast* prices for D (decision fixed before delivery);
  2. settle that schedule on the *actual* prices for D;
  3. separately optimise on the actual prices (perfect foresight) to get the best
     achievable net revenue for that day.

regret = perfect-foresight net - realised net (>= 0 up to solver tolerance).
capture = sum(realised net) / sum(perfect-foresight net) over a period.

Assumptions (also in docs/METHODS.md): the battery is a price-taker, every order clears
at the reference price, there are no fees, imbalance or network charges, and each day
starts and ends at the same state of charge.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .battery import Battery, optimise_day, settle
from .features import grid_to_periods


def _day_jobs(prices: pd.DataFrame, forecasts: dict[str, pd.DataFrame], days):
    by_day = {d: g for d, g in prices.groupby("delivery_date")}
    for d in days:
        g = by_day.get(d)
        if g is None:
            continue
        actual = g["price"].to_numpy()
        fcs = {}
        for name, fc in forecasts.items():
            if d not in fc.index or fc.loc[d].isna().any():
                continue
            fcs[name] = grid_to_periods(g, fc.loc[d].to_numpy())
        yield d, actual, fcs


def _run_day(args):
    d, actual, fcs, batteries = args
    out = []
    for bname, bat in batteries.items():
        pf = settle(optimise_day(actual, bat), actual, bat)
        out.append({"delivery_date": d, "battery": bname, "forecast": "perfect", **pf, "pf_net": pf["net"]})
        for name, f in fcs.items():
            r = settle(optimise_day(f, bat), actual, bat)
            out.append({"delivery_date": d, "battery": bname, "forecast": name, **r, "pf_net": pf["net"]})
    return out


def run_backtest(prices: pd.DataFrame, forecasts: dict[str, pd.DataFrame], days,
                 batteries: dict[str, Battery], workers: int = 6) -> pd.DataFrame:
    jobs = [(d, a, f, batteries) for d, a, f in _day_jobs(prices, forecasts, days)]
    rows = []
    if workers <= 1:
        for j in jobs:
            rows += _run_day(j)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_run_day, jobs, chunksize=8):
                rows += r
    df = pd.DataFrame(rows)
    df["regret"] = df["pf_net"] - df["net"]
    return df


def forecast_errors(prices: pd.DataFrame, forecasts: dict[str, pd.DataFrame], days) -> pd.DataFrame:
    """Per-day error metrics on the real hours of each day.

    mae, rmse      usual accuracy metrics (currency/MWh)
    bias           mean(forecast - actual)
    spearman       rank correlation of the hours within the day (does it order the hours right?)
    spread_err     (forecast max-min) - (actual max-min): is the daily spread under/over-stated?
    shape_mae      MAE after removing each day's mean from both series (level-free error)
    """
    rows = []
    for d, actual, fcs in _day_jobs(prices, forecasts, days):
        ra = pd.Series(actual).rank().to_numpy()
        for name, f in fcs.items():
            e = f - actual
            rf = pd.Series(f).rank().to_numpy()
            sp = np.corrcoef(ra, rf)[0, 1] if np.std(rf) > 0 and np.std(ra) > 0 else np.nan
            rows.append({
                "delivery_date": d, "forecast": name,
                "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
                "bias": float(np.mean(e)), "spearman": float(sp),
                "spread_err": float((f.max() - f.min()) - (actual.max() - actual.min())),
                "shape_mae": float(np.mean(np.abs((f - f.mean()) - (actual - actual.mean())))),
                "actual_spread": float(actual.max() - actual.min()),
            })
    return pd.DataFrame(rows)


def summarise(bt: pd.DataFrame, err: pd.DataFrame | None = None) -> pd.DataFrame:
    g = bt.groupby(["battery", "forecast"])
    s = g.agg(net=("net", "sum"), pf_net=("pf_net", "sum"), cycles=("cycles", "sum"),
              days=("net", "size"), losing_days=("net", lambda x: int((x < -1e-6).sum())))
    s["capture"] = s["net"] / s["pf_net"]
    s["cycles_per_day"] = s["cycles"] / s["days"]
    if err is not None:
        e = err.groupby("forecast").agg(mae=("mae", "mean"), rmse=("rmse", lambda x: float(np.sqrt(np.mean(x ** 2)))),
                                        spearman=("spearman", "mean"), spread_err=("spread_err", "mean"),
                                        shape_mae=("shape_mae", "mean"))
        s = s.join(e, on="forecast")
    return s.reset_index()
