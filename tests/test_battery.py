import numpy as np
import pytest

from batteryquant.battery import Battery, optimise_day, settle


def test_hand_example_lossless():
    # 1 MW / 2 MWh, empty at start and end, lossless: buy 2 MWh at 10, sell at 100
    b = Battery(power_mw=1, energy_mwh=2, round_trip_eff=1.0, soc_start_frac=0.0)
    s = optimise_day([10, 10, 100, 100], b)
    r = settle(s, [10, 10, 100, 100], b)
    assert np.allclose(s.charge, [1, 1, 0, 0])
    assert np.allclose(s.discharge, [0, 0, 1, 1])
    assert r["revenue"] == pytest.approx(180.0)
    assert r["cycles"] == pytest.approx(1.0)


def test_energy_balance_and_bounds_hold():
    rng = np.random.default_rng(1)
    b = Battery(round_trip_eff=0.85, degradation_per_mwh=5)
    p = rng.normal(80, 40, 24)
    s = optimise_day(p, b)
    soc = np.concatenate([[b.s0], s.soc])
    implied = soc[:-1] + b.eta * s.charge - s.discharge / b.eta
    assert np.allclose(implied, soc[1:], atol=1e-6)
    assert soc.min() >= b.e_min - 1e-6 and soc.max() <= b.e_max + 1e-6
    assert s.soc[-1] == pytest.approx(b.s0, abs=1e-6)
    assert (s.charge <= b.power_mw + 1e-9).all() and (s.discharge <= b.power_mw + 1e-9).all()


def test_never_charges_and_discharges_in_same_hour_even_with_negative_prices():
    b = Battery(round_trip_eff=0.8)
    s = optimise_day([-60, -60, -60, -60, 30, 40], b)
    assert not np.any((s.charge > 1e-9) & (s.discharge > 1e-9))


def test_flat_prices_mean_no_trading():
    b = Battery(round_trip_eff=0.9)
    s = optimise_day([50.0] * 24, b)
    assert s.charge.sum() == pytest.approx(0) and s.discharge.sum() == pytest.approx(0)


def test_degradation_cost_blocks_small_spreads():
    # spread 20 cannot pay for 88% efficiency losses + 15/MWh wear; spread 200 can
    p_small = [50] * 12 + [70] * 12
    p_big = [50] * 12 + [250] * 12
    b = Battery(degradation_per_mwh=15)
    assert optimise_day(p_small, b).discharge.sum() == pytest.approx(0)
    assert optimise_day(p_big, b).discharge.sum() > 0


def test_perfect_foresight_is_an_upper_bound():
    rng = np.random.default_rng(3)
    b = Battery(degradation_per_mwh=10)
    for _ in range(20):
        actual = rng.normal(90, 35, 24)
        forecast = actual + rng.normal(0, 25, 24)
        best = settle(optimise_day(actual, b), actual, b)["net"]
        got = settle(optimise_day(forecast, b), actual, b)["net"]
        assert got <= best + 1e-6


def test_handles_23_and_25_hour_days():
    b = Battery()
    for T in (23, 25):
        s = optimise_day(np.linspace(20, 120, T), b)
        assert len(s.charge) == T


def test_cycle_cap():
    b = Battery(power_mw=1, energy_mwh=1, round_trip_eff=1.0, max_cycles_per_day=1)
    p = [0, 100] * 12
    s = optimise_day(p, b)
    assert s.discharge.sum() <= 1.0 + 1e-6
