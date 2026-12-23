"""Day-ahead price forecasters, from simple baselines to gradient boosting.

All forecasters share one interface:

    fc = make_forecaster(name, **params)
    pred = fc.predict_days(feature_table, target_days)   # DataFrame: rows=days, cols=hours 0..23

Learned models are re-fitted at the start of every calendar month on the previous
``train_days`` days that end the day before that month starts (a fixed 730-day
rolling window). That is stricter than the information set allows, but it keeps the
experiment cheap and avoids any chance of fitting on the month being scored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import EXO_COLS, FEATURE_COLS

NUMERIC = [c for c in FEATURE_COLS if c not in ("hour", "dow", "month", "is_weekend")]


def _wide(long: pd.DataFrame, col: str) -> pd.DataFrame:
    return long.pivot(index="delivery_date", columns="hour", values=col)


@dataclass
class Baseline:
    """Copy a lag column: 'lag1' (yesterday), 'lag7' (same day last week), 'med4w_samehour'."""
    column: str
    name: str = ""

    def predict_days(self, X: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        return _wide(X[X["delivery_date"].isin(days)], self.column).reindex(days)


@dataclass
class _Monthly:
    train_days: int = 730
    name: str = ""
    use_exog: bool = False
    models: dict = field(default_factory=dict, repr=False)

    @property
    def numeric(self) -> list[str]:
        return NUMERIC + (EXO_COLS if self.use_exog else [])

    @property
    def tree_cols(self) -> list[str]:
        return FEATURE_COLS + (EXO_COLS if self.use_exog else [])

    def _fit(self, train: pd.DataFrame):  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict(self, model, rows: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def predict_days(self, X: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
        out = []
        months = pd.DatetimeIndex(days).to_period("M").unique()
        for m in months:
            start = m.start_time
            lo = start - pd.Timedelta(days=self.train_days)
            train = X[(X["delivery_date"] >= lo) & (X["delivery_date"] < start)].dropna(subset=self.numeric + ["y"])
            model = self._fit(train)
            self.models[str(m)] = model
            mdays = days[pd.DatetimeIndex(days).to_period("M") == m]
            rows = X[X["delivery_date"].isin(mdays)].copy()
            rows["pred"] = self._predict(model, rows)
            out.append(rows[["delivery_date", "hour", "pred"]])
        res = pd.concat(out)
        return res.pivot(index="delivery_date", columns="hour", values="pred").reindex(days)


@dataclass
class RidgePerHour(_Monthly):
    """24 separate ridge regressions (one per clock hour), the classic EPF baseline.

    Inputs are standardised with training-set statistics; day-of-week enters as dummies.
    """
    alpha: float = 1.0

    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        dow = np.eye(7)[rows["dow"].to_numpy()]
        return np.hstack([rows[self.numeric].to_numpy(dtype=float), dow])

    def _fit(self, train):
        from sklearn.linear_model import Ridge
        models = {}
        for h, grp in train.groupby("hour"):
            A = self._design(grp)
            mu, sd = A.mean(0), A.std(0)
            sd[sd == 0] = 1
            r = Ridge(alpha=self.alpha).fit((A - mu) / sd, grp["y"].to_numpy())
            models[h] = (r, mu, sd)
        return models

    def _predict(self, models, rows):
        pred = np.full(len(rows), np.nan)
        A = self._design(rows)
        for h, (r, mu, sd) in models.items():
            m = rows["hour"].to_numpy() == h
            if m.any():
                # a missing input is set to its training mean (standardised value 0)
                Ah = np.where(np.isnan(A[m]), mu, A[m])
                pred[m] = r.predict((Ah - mu) / sd)
        return pred


@dataclass
class LightGBMGlobal(_Monthly):
    """One gradient-boosted tree model for all hours; hour/dow/month are features."""
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 40
    objective: str = "l2"
    seed: int = 7

    def _fit(self, train):
        import lightgbm as lgb
        model = lgb.LGBMRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                  num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
                                  objective=self.objective, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=self.seed, verbose=-1, n_jobs=4)
        model.fit(train[self.tree_cols], train["y"])
        return model

    def _predict(self, model, rows):
        return model.predict(rows[self.tree_cols])


def make_forecaster(name: str, **params):
    if name == "naive_d1":
        return Baseline("lag1", name)
    if name == "naive_d7":
        return Baseline("lag7", name)
    if name == "median4w":
        return Baseline("med4w_samehour", name)
    if name in ("ridge", "ridge_exo"):
        return RidgePerHour(name=name, use_exog=name.endswith("_exo"), **params)
    if name in ("lgbm", "lgbm_exo"):
        return LightGBMGlobal(name=name, use_exog=name.endswith("_exo"), **params)
    raise ValueError(name)
