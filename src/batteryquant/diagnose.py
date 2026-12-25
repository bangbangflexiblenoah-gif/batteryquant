"""LightGBM variants used only to find out why the frozen model lost ground in 2026.

They were designed after the 2026 scores were seen, so their 2026 results explain what
happened and are not a held-out test. The frozen models in forecast.py are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import EXO_COLS, FEATURE_COLS
from .forecast import RidgePerHour

PRICE_COLS = ["lag1", "lag2", "lag7", "mean7_samehour", "med4w_samehour", "d1_mean", "d1_max", "d1_min", "d1_std", "d7_mean"]
CALENDAR = ("hour", "dow", "month", "is_weekend")
MIN_STD = 5.0  # avoids dividing by almost zero after a flat day


def relative(X: pd.DataFrame, inputs: bool, scale: bool):
    """Prices measured from yesterday's mean, optionally in units of yesterday's standard deviation.

    Returns the inputs, the target, and the offset and unit that turn a prediction back into a price.
    With ``inputs=False`` only the target is changed.
    """
    offset = X["d1_mean"]
    unit = X["d1_std"].clip(lower=MIN_STD) if scale else pd.Series(1.0, index=X.index)
    F = X.copy()
    if inputs:
        for c in PRICE_COLS:
            if c not in ("d1_mean", "d1_std"):
                F[c] = (X[c] - offset) / unit
        F = F.drop(columns="d1_mean")
    return F, (X["y"] - offset) / unit, offset, unit


@dataclass
class Variant:
    kind: str = "frozen"            # frozen | target | relative | scaled | residual
    exog: bool = False
    train_days: int = 730
    refit: str = "M"                # pandas period: month or week
    drop: tuple = ()
    seed: int = 7
    params: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame, days: pd.DatetimeIndex, test_rows: pd.DataFrame | None = None) -> pd.DataFrame:
        """Rolling forecasts. ``test_rows`` replaces the rows being forecast (for the price-change test)."""
        import lightgbm as lgb
        numeric = [c for c in FEATURE_COLS if c not in CALENDAR] + (EXO_COLS if self.exog else [])
        T = X if test_rows is None else test_rows
        if self.kind in ("target", "relative", "scaled"):
            how = dict(inputs=self.kind != "target", scale=self.kind == "scaled")
            F, y, _, _ = relative(X, **how)
            G, _, offset, unit = relative(T, **how)
        else:
            F, y, G, offset, unit = X, X["y"], T, 0.0, 1.0
        cols = [c for c in FEATURE_COLS + (EXO_COLS if self.exog else []) if c in F and c not in self.drop]
        good = X[numeric + ["y"]].notna().all(axis=1)
        period = pd.Series(days).dt.to_period(self.refit)
        out = []
        for p in period.unique():
            start = max(p.start_time, days[0])
            tr = good & (X["delivery_date"] >= start - pd.Timedelta(days=self.train_days)) & (X["delivery_date"] < start)
            te = T["delivery_date"].isin(days[(period == p).to_numpy()])
            base, target = 0.0, y[tr]
            if self.kind == "residual":
                ridge = RidgePerHour(alpha=1.0, use_exog=self.exog)
                fit = ridge._fit(X[tr])
                target, base = target - ridge._predict(fit, X[tr]), ridge._predict(fit, T[te])
            kw = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40) | self.params
            model = lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=self.seed,
                                      verbose=-1, n_jobs=3, **kw).fit(F.loc[tr, cols], target)
            pred = model.predict(G.loc[te, cols]) + base
            if not np.isscalar(offset):
                pred = pred * unit[te].to_numpy() + offset[te].to_numpy()
            out.append(T.loc[te, ["delivery_date", "hour"]].assign(pred=pred))
        return pd.concat(out).pivot(index="delivery_date", columns="hour", values="pred")
