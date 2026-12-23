"""Daily battery arbitrage as a small mixed-integer linear programme (MILP).

For one delivery day with T hourly prices p_t (T = 23, 24 or 25) choose

    c_t >= 0   charging power drawn from the grid  [MW]
    d_t >= 0   discharging power sent to the grid  [MW]
    s_t        energy stored at the end of hour t   [MWh]
    u_t in {0,1}  1 if the battery may charge in hour t, 0 if it may discharge

to maximise    sum_t p_t (d_t - c_t)  -  k * sum_t d_t

subject to
    s_t = s_{t-1} + eta_c c_t - d_t / eta_d          (energy balance, 1-hour steps)
    c_t <= P u_t,   d_t <= P (1 - u_t)               (no simultaneous charge and discharge)
    E_min <= s_t <= E_max
    s_T = s_0                                         (end the day where it started)
    sum_t d_t <= max_cycles * (E_max - E_min)         (optional daily throughput cap)

k is a degradation cost in currency per MWh discharged. It is the simplest way to
make the optimiser "pay" for wear: a cycle only happens if the price spread beats
the losses plus k. Without the binary u_t, the LP would charge and discharge at the
same time when prices are negative (burning energy through losses to earn money),
which a real battery controller would not do.

Solved with SciPy's interface to the open-source HiGHS solver; no licence needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0          # nameplate energy
    soc_min_frac: float = 0.0
    soc_max_frac: float = 1.0
    soc_start_frac: float = 0.5
    round_trip_eff: float = 0.88
    degradation_per_mwh: float = 0.0  # currency per MWh discharged
    max_cycles_per_day: float | None = None

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.round_trip_eff))

    @property
    def e_min(self) -> float:
        return self.energy_mwh * self.soc_min_frac

    @property
    def e_max(self) -> float:
        return self.energy_mwh * self.soc_max_frac

    @property
    def s0(self) -> float:
        return self.energy_mwh * self.soc_start_frac


@dataclass
class Schedule:
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray

    @property
    def net(self) -> np.ndarray:
        return self.discharge - self.charge


def optimise_day(prices, bat: Battery) -> Schedule:
    p = np.asarray(prices, dtype=float)
    T = len(p)
    # variable layout: [c(0..T-1), d(0..T-1), s(0..T-1), u(0..T-1)]
    ic, id_, is_, iu = 0, T, 2 * T, 3 * T
    n = 4 * T
    obj = np.zeros(n)
    obj[ic:ic + T] = p                       # minimise  -revenue  =  p*c - p*d + k*d
    obj[id_:id_ + T] = -p + bat.degradation_per_mwh

    rows = 3 * T + 1 + (1 if bat.max_cycles_per_day is not None else 0)
    A = lil_matrix((rows, n))
    lo = np.empty(rows)
    hi = np.empty(rows)
    r = 0
    eta = bat.eta
    for t in range(T):                       # energy balance
        A[r, is_ + t] = 1.0
        if t > 0:
            A[r, is_ + t - 1] = -1.0
        A[r, ic + t] = -eta
        A[r, id_ + t] = 1.0 / eta
        lo[r] = hi[r] = bat.s0 if t == 0 else 0.0
        r += 1
    for t in range(T):                       # c_t - P u_t <= 0
        A[r, ic + t] = 1.0
        A[r, iu + t] = -bat.power_mw
        lo[r], hi[r] = -np.inf, 0.0
        r += 1
    for t in range(T):                       # d_t + P u_t <= P
        A[r, id_ + t] = 1.0
        A[r, iu + t] = bat.power_mw
        lo[r], hi[r] = -np.inf, bat.power_mw
        r += 1
    A[r, is_ + T - 1] = 1.0                  # s_T = s_0
    lo[r] = hi[r] = bat.s0
    r += 1
    if bat.max_cycles_per_day is not None:
        A[r, id_:id_ + T] = 1.0
        lo[r], hi[r] = 0.0, bat.max_cycles_per_day * (bat.e_max - bat.e_min)
        r += 1

    lb = np.zeros(n)
    ub = np.empty(n)
    ub[ic:ic + T] = bat.power_mw
    ub[id_:id_ + T] = bat.power_mw
    lb[is_:is_ + T] = bat.e_min
    ub[is_:is_ + T] = bat.e_max
    ub[iu:iu + T] = 1.0
    integrality = np.zeros(n)
    integrality[iu:iu + T] = 1

    res = milp(obj, constraints=LinearConstraint(A.tocsr(), lo, hi), bounds=Bounds(lb, ub),
               integrality=integrality, options={"disp": False, "mip_rel_gap": 1e-7})
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = res.x
    c = np.clip(x[ic:ic + T], 0, None)
    d = np.clip(x[id_:id_ + T], 0, None)
    # tidy solver noise so tiny values do not count as cycles
    c[c < 1e-7] = 0.0
    d[d < 1e-7] = 0.0
    return Schedule(charge=c, discharge=d, soc=x[is_:is_ + T])


def settle(schedule: Schedule, actual_prices, bat: Battery) -> dict:
    """Score a fixed schedule against the prices that actually cleared."""
    p = np.asarray(actual_prices, dtype=float)
    revenue = float(np.dot(p, schedule.net))
    discharged = float(schedule.discharge.sum())
    usable = bat.e_max - bat.e_min
    return {
        "revenue": revenue,
        "degradation_cost": bat.degradation_per_mwh * discharged,
        "net": revenue - bat.degradation_per_mwh * discharged,
        "mwh_discharged": discharged,
        "mwh_charged": float(schedule.charge.sum()),
        "cycles": discharged / usable if usable > 0 else 0.0,
    }
