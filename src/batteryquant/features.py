"""Features for forecasting day D's 24 hourly prices, using only what is known on D-1.

Information set. A day-ahead forecast for delivery day D must be ready before the
auction on D-1 (GB auctions close around 09:20-09:50 UK time, the DE-LU auction at
12:00 CET). By then the auction for D-1 itself (held on D-2) has been published, so
every price up to and including delivery day D-1 is fair to use. Nothing from day D
is used. :func:`check_no_leakage` in the tests enforces this.

Clock changes. Features are built on a "day x local clock hour" grid (24 columns).
On the 25-hour autumn day the two 01:00 hours are averaged; on the 23-hour spring day
the missing hour is filled by linear interpolation along the day. Forecasts made on
the grid are mapped back to the real hours with :func:`grid_to_periods`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = (1, 2, 7)


def to_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Rows = delivery_date, columns = local hour 0..23."""
    g = df.pivot_table(index="delivery_date", columns="local_hour", values="price", aggfunc="mean")
    g = g.reindex(columns=range(24))
    g = g.interpolate(axis=1, limit_direction="both")
    full = pd.date_range(g.index.min(), g.index.max(), freq="D")
    return g.reindex(full)


def grid_to_periods(df_day: pd.DataFrame, grid_row: pd.Series | np.ndarray) -> np.ndarray:
    """Map a 24-value grid forecast onto the actual periods of one delivery day."""
    row = np.asarray(grid_row, dtype=float)
    return row[df_day["local_hour"].to_numpy()]


def build_features(grid: pd.DataFrame, exog: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long table: one row per (delivery_date, hour) with target and D-1-safe features.

    ``exog`` (optional) holds forecasts *for day D* that were published on D-1 morning:
    the Elexon national wind forecast (columns delivery_date, local_hour, wind_fc). It
    enters as the same-hour value plus daily summaries.
    """
    long_target = grid.stack(future_stack=True).rename("y")
    feats = {}
    for k in LAG_DAYS:
        feats[f"lag{k}"] = grid.shift(k).stack(future_stack=True)
    # rolling statistics over the previous 7 days, same hour (days D-7..D-1)
    roll7 = grid.shift(1).rolling(7, min_periods=5)
    feats["mean7_samehour"] = roll7.mean().stack(future_stack=True)
    feats["med4w_samehour"] = pd.concat([grid.shift(7 * i) for i in range(1, 5)]).groupby(level=0).median().reindex(grid.index).stack(future_stack=True)
    # whole-day summaries of D-1, broadcast to every hour of D
    d1 = grid.shift(1)
    for name, s in {"d1_mean": d1.mean(axis=1), "d1_max": d1.max(axis=1), "d1_min": d1.min(axis=1), "d1_std": d1.std(axis=1),
                    "d7_mean": grid.shift(1).rolling(7, min_periods=5).mean().mean(axis=1)}.items():
        feats[name] = pd.DataFrame(np.repeat(s.to_numpy()[:, None], 24, axis=1), index=grid.index, columns=grid.columns).stack(future_stack=True)
    if exog is not None:
        wind = (exog.pivot_table(index="delivery_date", columns="local_hour", values="wind_fc", aggfunc="mean")
                .reindex(index=grid.index, columns=range(24)).interpolate(axis=1, limit_direction="both", limit=3))
        feats["wind_fc"] = wind.stack(future_stack=True)
        for name, srs in {"wind_day_mean": wind.mean(axis=1, skipna=False), "wind_day_max": wind.max(axis=1, skipna=False),
                          "wind_day_min": wind.min(axis=1, skipna=False),
                          # change vs the forecast for D-1 (published on D-2): a level-shift signal
                          "wind_vs_d1": wind.mean(axis=1, skipna=False) - wind.shift(1).mean(axis=1, skipna=False)}.items():
            feats[name] = pd.DataFrame(np.repeat(srs.to_numpy()[:, None], 24, axis=1), index=grid.index, columns=grid.columns).stack(future_stack=True)
    X = pd.DataFrame(feats)
    X["y"] = long_target
    X.index.names = ["delivery_date", "hour"]
    X = X.reset_index()
    X["dow"] = X["delivery_date"].dt.day_of_week
    X["month"] = X["delivery_date"].dt.month
    X["is_weekend"] = (X["dow"] >= 5).astype(int)
    return X


EXO_COLS = ["wind_fc", "wind_day_mean", "wind_day_max", "wind_day_min", "wind_vs_d1"]

FEATURE_COLS = ["lag1", "lag2", "lag7", "mean7_samehour", "med4w_samehour",
                "d1_mean", "d1_max", "d1_min", "d1_std", "d7_mean", "hour", "dow", "month", "is_weekend"]
