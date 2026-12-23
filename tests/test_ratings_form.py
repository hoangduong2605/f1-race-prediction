"""Ratings and EWMA helpers on toy data."""
import numpy as np
import pandas as pd

from f1pred import features, ratings


def test_elo_winner_gains():
    res = pd.DataFrame({"event_idx": [0, 0, 0], "year": 2026, "Driver": ["A", "B", "C"],
                        "lineage": ["x", "y", "z"], "Position": [1, 2, 3], "classified": True})
    drv, car = ratings.run(res, 1)
    assert drv["A"] > 0 > drv["C"] and car["x"] > 0 > car["z"]
    assert abs(sum(drv.values())) < 1e-9  # zero-sum


def test_reg_change_pulls_car_ratings_to_zero():
    res = pd.DataFrame({"event_idx": [0, 0, 1, 1], "year": [2025, 2025, 2026, 2026],
                        "Driver": ["A", "B", "A", "B"], "lineage": ["x", "y", "x", "y"],
                        "Position": [1, 2, 1, 2], "classified": True})
    _, car_before = ratings.run(res, 1)
    drv, car = ratings.season_carry(*ratings.run(res, 1), 2025, 2026)
    assert np.isclose(car["x"], car_before["x"] * ratings.CAR_CARRY_REG)


def test_ewm_half_life_and_shrinkage():
    df = pd.DataFrame({"event_idx": [0, 6], "d": ["A", "A"], "v": [0.0, 1.0]})
    out = features.ewm(df, "d", "v", now_idx=6, h=6)
    # weights 0.5 (6 events back) and 1.0 -> (0.5*0 + 1*1) / 1.5
    assert np.isclose(out.loc["A", "v_ewm"], 1 / 1.5)
    shrunk = features.ewm(df, "d", "v", now_idx=6, h=6, m=1.5, prior=0.0)
    assert np.isclose(shrunk.loc["A", "v_ewm"], 1 / 3.0)
