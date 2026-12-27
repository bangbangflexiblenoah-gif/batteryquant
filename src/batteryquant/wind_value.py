"""Matched comparisons of two frozen GB pipelines, one day and battery at a time."""
from __future__ import annotations

import numpy as np
import pandas as pd

FAMILIES = ("ridge", "lgbm")
# Differences at or below a penny are neutral in the daily sign counts only.
TOL = 0.01
BANDS = ("both_better", "accuracy_only", "value_only", "both_worse", "neutral")


def day_pairs(errors, backtest, days, family, battery):
    """Join by delivery date. No inner joins silently discarding a bad or missing forecast."""
    if family not in FAMILIES:
        raise ValueError("unknown model family")
    dates = pd.DatetimeIndex(days, name="delivery_date")
    if not len(dates) or not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("expected contiguous local delivery dates")

    def series(frame, model, field):
        rows = frame.loc[frame["forecast"] == model].set_index("delivery_date")[field]
        if not rows.index.is_unique:
            raise ValueError(f"duplicate day for {model}")
        aligned = rows.reindex(dates)
        if not np.isfinite(aligned).all():
            raise ValueError(f"missing or invalid {field} for {model}")
        return aligned

    asset = backtest.loc[backtest["battery"] == battery]
    panel = pd.DataFrame(index=dates)
    for side, model in (("base", family), ("wind", family + "_exo")):
        panel["mae_" + side] = series(errors, model, "mae")
        panel["net_" + side] = series(asset, model, "net")
    panel["perfect"] = series(asset, "perfect", "net")
    if (panel[["mae_base", "mae_wind"]] < 0).any().any():
        raise ValueError("negative MAE")
    if (panel[["net_base", "net_wind"]].max(axis=1) - panel.perfect > TOL).any():
        raise ValueError("schedule exceeds perfect foresight")
    # Positive x means lower forecast error. Positive y means higher simulated income.
    x = panel["mae_improvement"] = (panel.mae_base - panel.mae_wind).round(5)
    y = panel["net_change"] = (panel.net_wind - panel.net_base).round(5)
    panel["outcome"] = np.select(
        [(x > TOL) & (y > TOL), (x > TOL) & (y < -TOL),
         (x < -TOL) & (y > TOL), (x < -TOL) & (y < -TOL)],
        BANDS[:4], default="neutral")
    return panel


def block_interval(delta, block=7, n=4000, seed=5):
    """Paired series, moving (non-circular) blocks, truncated back to original length."""
    d = np.asarray(delta, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or not 1 <= block <= len(d) or n <= 0:
        raise ValueError("invalid daily sample or block size")
    size = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, size - block + 1, size=(n, int(np.ceil(size / block))))
    indices = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :size]
    return np.percentile(d[indices].mean(axis=1), [2.5, 97.5])


def summarise(panel):
    """Daily means give every complete delivery day equal weight, including clock changes."""
    d = panel.net_change
    lo, hi = block_interval(d)
    lo14, hi14 = block_interval(d, block=14)
    return {
        "days": len(panel), "mae_base": panel.mae_base.mean(), "mae_wind": panel.mae_wind.mean(),
        "mean_gbp_day": d.mean(), "median_gbp_day": d.median(), "sum_gbp": d.sum(),
        "ci_low_gbp_day": lo, "ci_high_gbp_day": hi,
        "block14_low": lo14, "block14_high": hi14,
        "days_lower_mae": int((panel.mae_improvement > TOL).sum()),
        **{k: int((panel.outcome == k).sum()) for k in BANDS},
    }
