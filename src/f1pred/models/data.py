"""Training data for one checkpoint: feature matrix, ranking labels, groups, weights."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from f1pred import timeline
from f1pred.paths import FEATURES

ID_COLS = ("year", "round", "checkpoint", "Driver", "DriverNumber", "Team", "lineage", "pu", "cutoff_utc", "event_idx",
           "provisional")
TARGET_COLS = ("finish_position", "classified", "dnf", "dns", "points", "status_class")
MAX_REL = 20


@lru_cache(maxsize=None)
def load(checkpoint: str) -> pd.DataFrame:
    X = pd.read_parquet(FEATURES / f"features_{checkpoint}.parquet")
    ev = timeline.events()[["year", "round", "event_idx"]]
    X = X.merge(ev, on=["year", "round"], how="left")
    for c in ("dnf", "dns", "classified"):
        X[c] = X[c].astype(object).fillna(False).astype(bool)
    return X.sort_values(["event_idx", "Driver"]).reset_index(drop=True)


def feature_cols(X: pd.DataFrame) -> list[str]:
    drop = set(ID_COLS) | set(TARGET_COLS)
    return [c for c in X.columns if c not in drop and pd.api.types.is_numeric_dtype(X[c])]


def ranking_rows(X: pd.DataFrame) -> pd.DataFrame:
    """Rows that teach race pace: classified finishers (DNF and DNS are modelled by the
    DNF model and the simulation, not by the ranker), ordered by finish position."""
    R = X[X.classified & ~X.dns & X.finish_position.notna()].copy()
    R["finish_rank"] = R.groupby("event_idx").finish_position.rank(method="first")
    R["rel"] = np.clip(MAX_REL + 1 - R.finish_rank, 0, MAX_REL).astype(int)
    return R.sort_values(["event_idx", "finish_rank"])


def season_weights(years: pd.Series, test_year: int, decay: float, reg_bonus: float) -> np.ndarray:
    """Recent seasons count more; seasons under the current rules (2026+) get reg_bonus."""
    w = decay ** (test_year - years.to_numpy())
    w = np.where(years.to_numpy() >= 2026, w * reg_bonus, w) if test_year >= 2026 else w
    return w


def groups(df: pd.DataFrame) -> np.ndarray:
    return df.groupby("event_idx", sort=False).size().to_numpy()
