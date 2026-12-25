import numpy as np
import pandas as pd
import pytest

from batteryquant.data import complete_days, load_gb, load_market
from batteryquant.features import build_features, grid_to_periods, to_grid
from batteryquant.forecast import make_forecaster
from batteryquant.synthetic import STRUCTURES, calibrated


def _toy_prices(days=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="h", tz="UTC")
    p = 60 + 30 * np.sin(2 * np.pi * (idx.hour - 6) / 24) + rng.normal(0, 5, len(idx))
    df = pd.DataFrame({"start_utc": idx, "price": p})
    df["delivery_date"] = df["start_utc"].dt.tz_localize(None).dt.normalize()
    df["local_hour"] = df["start_utc"].dt.hour
    df["period"] = df.groupby("delivery_date").cumcount() + 1
    df["market"] = "GB"
    return df


def test_no_feature_uses_the_target_day():
    """Changing every price on day D must not change any feature row for day D."""
    df = _toy_prices()
    X1 = build_features(to_grid(df))
    D = pd.Timestamp("2025-02-10")
    df2 = df.copy()
    df2.loc[df2["delivery_date"] == D, "price"] += 1000
    X2 = build_features(to_grid(df2))
    cols = [c for c in X1.columns if c not in ("y",)]
    a = X1[X1["delivery_date"] == D][cols].reset_index(drop=True)
    b = X2[X2["delivery_date"] == D][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # and the target does change, so the test is not vacuous
    assert not np.allclose(X1[X1["delivery_date"] == D]["y"], X2[X2["delivery_date"] == D]["y"])


def test_monthly_models_never_train_on_the_scored_month():
    df = _toy_prices(days=120)
    X = build_features(to_grid(df))
    days = pd.date_range("2025-04-01", "2025-04-20")
    fc = make_forecaster("ridge", alpha=1.0, train_days=60)
    a = fc.predict_days(X, days)
    X2 = X.copy()
    X2.loc[X2["delivery_date"] >= "2025-04-01", "y"] += 500   # poison April targets
    b = make_forecaster("ridge", alpha=1.0, train_days=60).predict_days(X2, days)
    pd.testing.assert_frame_equal(a, b)


def test_grid_mapping_on_clock_change_days():
    gb = complete_days(load_gb())
    for day, n in (("2025-03-30", 23), ("2025-10-26", 25)):
        g = gb[gb["delivery_date"] == day]
        assert len(g) == n
        mapped = grid_to_periods(g, np.arange(24))
        assert len(mapped) == n
    autumn = gb[gb["delivery_date"] == "2025-10-26"]
    assert list(autumn["local_hour"])[:3] == [0, 1, 1]  # 01:00 occurs twice


def test_gb_raw_snapshot_is_clean():
    gb = load_gb()
    assert not gb.duplicated(["delivery_date", "period"]).any()
    assert gb["price"].notna().all()
    assert gb["start_utc"].is_unique
    for y, n in ((2024, 8784), (2025, 8760)):
        assert (gb["delivery_date"].dt.year == y).sum() == n


def test_de_hourly_index_unique():
    de = load_market("DE")
    assert de["start_utc"].is_unique
    assert set(de.groupby("delivery_date").size().unique()) <= {23, 24, 25} | set(range(1, 23))


@pytest.mark.parametrize("kind", STRUCTURES)
def test_synthetic_hits_target_mae(kind):
    A = to_grid(_toy_prices())
    F, s, mae = calibrated(A, kind, 4.0)
    assert F is not None
    assert mae == pytest.approx(4.0, rel=1e-3)


def test_level_error_keeps_hour_ranking():
    A = to_grid(_toy_prices())
    F, _, _ = calibrated(A, "level", 10.0)
    for d in A.index[:10]:
        assert (A.loc[d].rank().to_numpy() == F.loc[d].rank().to_numpy()).all()


def test_wind_loader_rejects_forecasts_published_after_cutoff(tmp_path):
    """The exogenous path has its own guard: a row published after 08:00 UTC on D-1 must fail."""
    from batteryquant.data import load_gb_exogenous
    good = ("delivery_date,settlement_period,start_utc,series,mw,publish_utc\n"
            "2025-06-15,1,2025-06-14T23:00:00Z,wind,8000,2025-06-14T07:30:00Z\n")
    (tmp_path / "gb_elexon_forecasts_d1_0800utc.csv").write_text(good)
    assert len(load_gb_exogenous(tmp_path)) == 1
    bad = good + "2025-06-16,1,2025-06-15T23:00:00Z,wind,8000,2025-06-15T08:30:00Z\n"
    (tmp_path / "gb_elexon_forecasts_d1_0800utc.csv").write_text(bad)
    with pytest.raises(ValueError):
        load_gb_exogenous(tmp_path)


def test_wind_features_for_day_d_do_not_change_when_later_days_change():
    """Changing the wind forecast for D+1 must not change any feature row for D."""
    df = _toy_prices()
    days = df["delivery_date"].unique()
    exog = pd.DataFrame({"delivery_date": df["delivery_date"], "local_hour": df["local_hour"],
                         "wind_fc": np.linspace(1000, 9000, len(df))})
    D = pd.Timestamp("2025-02-10")
    X1 = build_features(to_grid(df), exog)
    exog2 = exog.copy()
    exog2.loc[exog2["delivery_date"] > D, "wind_fc"] += 5000
    X2 = build_features(to_grid(df), exog2)
    a = X1[X1["delivery_date"] == D].reset_index(drop=True)
    b = X2[X2["delivery_date"] == D].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert len(days) > 30


def test_relative_forecast_follows_a_price_shift():
    """Raising every price by the same amount must raise the relative model's forecast by that amount."""
    from batteryquant.diagnose import Variant
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=150)
    grid = pd.DataFrame(80 + 20 * np.sin(np.arange(24) / 4) + rng.normal(0, 10, (150, 24)), index=days, columns=range(24))
    X, up = build_features(grid), build_features(grid + 50)
    target = pd.date_range("2024-05-01", periods=5)
    v = Variant(kind="relative", train_days=100, params={"n_estimators": 20})
    assert np.allclose(v.predict(X, target, up), v.predict(X, target) + 50)
    frozen = Variant(train_days=100, params={"n_estimators": 20})
    assert not np.allclose(frozen.predict(X, target, up), frozen.predict(X, target) + 50, atol=5)
