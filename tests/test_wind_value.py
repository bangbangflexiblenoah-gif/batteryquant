"""Exercises for matching, physical costs, information timing and archive reproduction."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from batteryquant.battery import Battery, optimise_day, settle
from batteryquant.data import load_gb_exogenous
from batteryquant.wind_value import BANDS, block_interval, day_pairs, summarise


def toy():
    dates = pd.date_range("2025-01-01", periods=5)
    base = pd.DataFrame({"delivery_date": dates, "forecast": "ridge", "battery": "toy",
                         "net": 10, "mae": 2})
    wind = base.assign(forecast="ridge_exo", net=[11, 9, 11, 9, 10.01], mae=[1, 1, 3, 3, 1])
    pf = base.assign(forecast="perfect", net=11)
    return dates, pd.concat([wind.iloc[::-1], base, pf], ignore_index=True)


def test_join_by_day_and_exclusive_quadrants():
    dates, t = toy()
    panel = day_pairs(t, t, dates, "ridge", "toy")
    assert list(panel.outcome) == list(BANDS)
    assert panel.net_change.sum() == pytest.approx(0.01)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "infinite", "infeasible", "date_gap"])
def test_invalid_pairs_are_not_dropped(bad):
    dates, t = toy()
    if bad == "missing":
        t = t.iloc[1:]
    elif bad == "duplicate":
        t = pd.concat([t, t.iloc[[0]]])
    elif bad == "infinite":
        t["mae"] = np.inf
    elif bad == "infeasible":
        t.loc[0, "net"] = 15
    else:
        dates = dates.delete(2)
    with pytest.raises(ValueError):
        day_pairs(t, t, dates, "ridge", "toy")


def test_blocks():
    np.testing.assert_allclose(block_interval([2]*18, n=25), [2, 2])
    np.testing.assert_allclose(block_interval(np.arange(14), block=14, n=20), [6.5, 6.5])
    with pytest.raises(ValueError):
        block_interval([1, 2])


def test_same_mae_can_reverse_trade():
    bat = Battery(degradation_per_mwh=10)
    actual = np.array([10, 23])
    results = []
    for forecast in ([25, 38], [0, 43]):
        assert np.abs(actual - forecast).mean() == 15
        results.append(settle(optimise_day(forecast, bat), actual, bat)["net"])
    assert results == pytest.approx([0, 1.44])


@pytest.mark.parametrize("bad", ["late_day", "missing", "dup", "missing_start"])
def test_invalid_wind_snapshot_is_rejected(tmp_path, bad):
    row = dict(series="wind", mw=900, start_utc="2025-07-02T23:00:00Z",
               publish_utc="2025-07-02T08:00:00Z", delivery_date="2025-07-03")
    f = tmp_path / "gb_elexon_forecasts_d1_0800utc.csv"
    pd.DataFrame([row]).to_csv(f, index=False)
    assert load_gb_exogenous(tmp_path).local_hour.item() == 0
    if bad == "late_day":
        row.update(delivery_date="2025-07-04", publish_utc="2025-07-02T08:01:00Z")
    if bad == "missing":
        row.update(publish_utc=None)
    if bad == "missing_start":
        row.update(start_utc=None)
    pd.DataFrame([row] * (2 if bad == "dup" else 1)).to_csv(f, index=False)
    with pytest.raises(ValueError):
        load_gb_exogenous(tmp_path)


def test_main_case_matches_frozen_snapshot():
    root = Path(__file__).resolve().parents[1] / "results/GB"
    errors, bt = (pd.read_csv(root / f"{k}.csv", parse_dates=["delivery_date"])
                  for k in ("errors", "backtest"))
    days = pd.date_range("2026-01-01", "2026-12-21")
    s = summarise(day_pairs(errors, bt, days, "ridge", "2h_deg10"))
    assert sum(s[k] for k in BANDS) == 355
    assert (s["days_lower_mae"], s["accuracy_only"]) == (234, 84)
    assert s["sum_gbp"] == pytest.approx(1251.135, abs=0.001)
    assert len(load_gb_exogenous()) == 36312
