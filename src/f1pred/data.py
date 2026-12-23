"""Readers for data/processed (written by scripts/build_processed.py)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from f1pred.paths import PROCESSED

SLICKS = ("SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT", "SUPERHARD")
WET = ("INTERMEDIATE", "WET")


def _numpy_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """pyarrow-backed bool/str columns do not support arithmetic: use numpy types."""
    for c in df.columns:
        d = str(df[c].dtype)
        if d == "boolean":
            df[c] = df[c].astype(bool) if not df[c].isna().any() else df[c].astype(object)
        elif d in ("Int64", "Float64"):
            df[c] = df[c].astype("float64")
        elif d in ("string", "str"):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    """A processed table. Cached: callers must not modify the result in place."""
    df = pd.read_parquet(PROCESSED / f"{name}.parquet", dtype_backend="numpy_nullable")
    return _numpy_dtypes(df)


def laps(keys=None) -> pd.DataFrame:
    """Laps with seconds columns, kind of session and the clean-lap flag."""
    from f1pred.timeline import session_kind

    df = table("laps")
    if keys is not None:
        df = df[df.key.isin(set(keys))]
    df = df.copy()
    df["lap_s"] = df.LapTime.dt.total_seconds()
    for i in (1, 2, 3):
        df[f"s{i}"] = df[f"Sector{i}Time"].dt.total_seconds()
    kinds = {(y, s): session_kind(y, s) for y, s in df[["year", "session"]].drop_duplicates().itertuples(index=False)}
    df["kind"] = [kinds[(y, s)] for y, s in zip(df.year, df.session)]
    df["is_race"] = df.kind.isin(["race", "sprint"])
    df["clean"] = clean_lap_mask(df)
    return df


def clean_lap_mask(df: pd.DataFrame, pct107: float = 1.07) -> pd.Series:
    """Rules 1-5 of the plan (approved at Gate 1: rule 6, traffic, is a correction).

    1. not lap 1 of a race        2. not an in/out lap        3. track status green ("1")
    4. accurate and not deleted   5. <= 107% of the driver's stint median
    """
    lap1 = df["is_race"] & (df["LapNumber"] == 1)
    pit = df["PitInTime"].notna() | df["PitOutTime"].notna()
    not_green = df["TrackStatus"].fillna("").astype(str).str.strip().ne("1")
    acc = df["IsAccurate"].astype(object).fillna(False).astype(bool)
    deleted = df["Deleted"].astype(object).fillna(False).astype(bool)
    no_time = df["lap_s"].isna()
    stint_median = df.groupby(["key", "Driver", "Stint"])["lap_s"].transform("median")
    slow = df["lap_s"] > pct107 * stint_median
    return ~(lap1 | pit | not_green | ~acc | deleted | no_time | slow)


def telemetry_fastest(key: str) -> pd.DataFrame | None:
    """Fastest-lap telemetry (car + position merged) of every driver in one session."""
    _, year, rnd, session = key.split("/", 3)
    f = PROCESSED / "telemetry_fastest" / f"year={year}" / f"fastf1_{year}_{rnd}_{session.replace(' ', '')}.parquet"
    if not f.exists():
        return None
    return pd.read_parquet(f)


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)).rank(), pd.Series(np.asarray(b, float)).rank()
    if len(a) < 3:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])
