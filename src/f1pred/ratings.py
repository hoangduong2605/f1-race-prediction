"""Elo-style ratings for drivers and cars (plan: "Bước 4: Sức mạnh xe", baseline 2).

Performance of an entry = driver rating + car rating. After every race, each pair of
classified finishers is a game: expected score E_ij = 1 / (1 + 10^((R_j - R_i)/400)).
A driver's update is K_DRIVER * (S_i - E_i) with S_i, E_i averaged over opponents;
the car (team lineage) gets K_CAR times the mean surprise of its drivers.

Between seasons the car rating keeps CAR_CARRY of its value (development, new car),
and at a major rules change (2022, 2026) only CAR_CARRY_REG. Driver ratings carry
over with DRIVER_CARRY. Constants are starting values; Phase 3 tunes them by
walk-forward backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_DRIVER = 12.0
K_CAR = 24.0
CAR_CARRY = 0.7
CAR_CARRY_REG = 0.3
DRIVER_CARRY = 0.9
REG_CHANGE_YEARS = (2022, 2026)


def _update(order: list[tuple[str, str]], drv: dict, car: dict) -> None:
    """order: (driver, lineage) of classified finishers, winner first."""
    n = len(order)
    if n < 2:
        return
    r = np.array([drv.get(d, 0.0) + car.get(c, 0.0) for d, c in order])
    E = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))  # E[i, j]: i beats j
    np.fill_diagonal(E, 0)
    e = E.sum(axis=1) / (n - 1)
    s = (n - 1 - np.arange(n)) / (n - 1)
    surprise = s - e
    by_car: dict[str, list[float]] = {}
    for (d, c), x in zip(order, surprise):
        drv[d] = drv.get(d, 0.0) + K_DRIVER * x
        by_car.setdefault(c, []).append(x)
    for c, xs in by_car.items():
        car[c] = car.get(c, 0.0) + K_CAR * float(np.mean(xs))


def run(results: pd.DataFrame, upto_event_idx: int) -> tuple[dict, dict]:
    """Ratings before event `upto_event_idx`, from race results of earlier events.

    results: summaries 'results' rows of kind 'race' with columns event_idx, year,
    Driver, lineage, Position, classified. Only rows with event_idx < upto are used.
    """
    drv: dict[str, float] = {}
    car: dict[str, float] = {}
    R = results[(results.event_idx < upto_event_idx) & results.classified].sort_values(["event_idx", "Position"])
    year = None
    for (idx, y), g in R.groupby(["event_idx", "year"], sort=True):
        if year is not None and y != year:
            carry = CAR_CARRY_REG if y in REG_CHANGE_YEARS else CAR_CARRY
            car = {k: v * carry for k, v in car.items()}
            drv = {k: v * DRIVER_CARRY for k, v in drv.items()}
        year = y
        _update(list(zip(g.Driver, g.lineage)), drv, car)
    return drv, car


def season_carry(drv: dict, car: dict, last_year: int | None, year: int) -> tuple[dict, dict]:
    """Apply the between-season carry when the predicted event opens a new season."""
    if last_year is None or year == last_year:
        return drv, car
    carry = CAR_CARRY_REG if year in REG_CHANGE_YEARS else CAR_CARRY
    return ({k: v * DRIVER_CARRY for k, v in drv.items()}, {k: v * carry for k, v in car.items()})
