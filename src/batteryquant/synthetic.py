"""Controlled forecasts: same average error (MAE), different error *structure*.

Starting from the actual price grid A (days x 24 hours), build forecasts F = A + E where
E has one of four shapes. Each shape has one strength parameter, calibrated by bisection
so the forecast's overall MAE equals a target value. If two forecasts have the same MAE
but give the battery very different revenue, MAE is not measuring what matters for
the decision. This is the core of research question A.

level   every hour of a day is off by the same amount (+m or -m, random sign per day).
        The ordering of hours and the spreads are untouched.
noise   independent Gaussian error on each hour (scaled).
damped  the daily profile is flattened toward its daily mean: F = mean + lam*(A - mean),
        lam < 1. This mimics regression models that under-predict peaks and troughs.
timing  the profile is partly shifted by one hour: F = A + a*(A_shifted - A).
        Peaks arrive at the wrong time.
ar1     Gaussian error that is autocorrelated across the hours of a day (AR(1),
        rho = 0.8), closer to real forecast errors than independent noise.

Caveats (raised in the methods review, docs/reviews/deepseek-review.md): 'level'
is close to a sanity check, because a constant shift leaves the hour ranking intact
and only changes the effective efficiency hurdle; the forecasts are built from the
actual prices, so their captures are upper bounds for a real forecaster with the
same MAE; random structures depend on the seed, so they are run over several seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRUCTURES = ("level", "noise", "ar1", "damped", "timing")
RANDOM = ("level", "noise", "ar1")
AR_RHO = 0.8


def _build(A: np.ndarray, kind: str, strength: float, rng_seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    if kind == "level":
        sign = rng.choice([-1.0, 1.0], size=(A.shape[0], 1))
        return A + strength * sign
    if kind == "noise":
        return A + strength * rng.standard_normal(A.shape)
    if kind == "ar1":
        z = rng.standard_normal(A.shape)
        e = np.empty_like(z)
        e[:, 0] = z[:, 0]
        for t in range(1, A.shape[1]):
            e[:, t] = AR_RHO * e[:, t - 1] + np.sqrt(1 - AR_RHO ** 2) * z[:, t]
        return A + strength * e
    if kind == "damped":
        mu = A.mean(axis=1, keepdims=True)
        lam = max(0.0, 1.0 - strength)
        return mu + lam * (A - mu)
    if kind == "timing":
        shifted = np.roll(A, 1, axis=1)
        shifted[:, 0] = A[:, 0]
        a = min(1.0, strength)
        return A + a * (shifted - A)
    raise ValueError(kind)


def calibrated(A_grid: pd.DataFrame, kind: str, target_mae: float, seed: int = 11):
    """Return (forecast grid, strength, achieved MAE). NaN if target is unreachable."""
    A = A_grid.to_numpy(dtype=float)
    hi = {"level": target_mae * 1.01, "noise": target_mae * 3, "ar1": target_mae * 3, "damped": 1.0, "timing": 1.0}[kind]
    lo = 0.0

    def mae(s):
        return float(np.nanmean(np.abs(_build(A, kind, s, seed) - A)))

    if mae(hi) < target_mae:
        return None, np.nan, mae(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mae(mid) < target_mae:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    F = _build(A, kind, s, seed)
    return pd.DataFrame(F, index=A_grid.index, columns=A_grid.columns), s, mae(s)
