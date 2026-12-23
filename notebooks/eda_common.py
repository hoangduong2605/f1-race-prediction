"""Shared helpers for the Phase 1 EDA notebooks.

Reads the tables written by scripts/build_processed.py. EDA only: these helpers
exist to check the formulas in the plan on real data, they are not the feature
pipeline (that comes after Gate 1).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "notebooks" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
EDA = PROC / "eda"  # intermediate results shared between notebooks
EDA.mkdir(parents=True, exist_ok=True)

RACE_SESSIONS = ("Race", "Sprint")
QUALI_SESSIONS = ("Qualifying", "Sprint Qualifying", "Sprint Shootout")
PRACTICE_SESSIONS = ("Practice 1", "Practice 2", "Practice 3")
# 2021 sprints were named "Sprint Qualifying" but were races; FastF1 keeps that name
SPRINT_2021_IS_RACE = True

TRACK_STATUS = {"1": "green", "2": "yellow", "4": "SC", "5": "red", "6": "VSC", "7": "VSC ending"}


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    # numpy-backed dtypes: pyarrow-backed bool columns do not support arithmetic
    df = pd.read_parquet(PROC / f"{name}.parquet", dtype_backend="numpy_nullable")
    for c in df.columns:
        if str(df[c].dtype) == "boolean" and not df[c].isna().any():
            df[c] = df[c].astype(bool)
        elif str(df[c].dtype) in ("Int64", "Float64"):
            df[c] = df[c].astype("float64")
        elif str(df[c].dtype) in ("string", "str"):
            # plain Python objects: comparisons then give numpy bool, not bool[pyarrow]
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df


def laps() -> pd.DataFrame:
    df = table("laps").copy()
    for c in ("LapTime", "Sector1Time", "Sector2Time", "Sector3Time"):
        df[c.replace("Time", "_s") if c != "LapTime" else "lap_s"] = df[c].dt.total_seconds()
    df["is_race"] = df["session"].isin(RACE_SESSIONS) | (
        (df["session"] == "Sprint Qualifying") & (df["year"] == 2021))
    return df


def circuits() -> pd.DataFrame:
    """year, round -> circuit_id, coordinates (Jolpica)."""
    s = table("jolpica_schedule")
    return s.rename(columns={"season": "year"})[
        ["year", "round", "race_name", "circuit_id", "circuit_name", "lat", "lon", "race_date"]]


def with_circuit(df: pd.DataFrame) -> pd.DataFrame:
    return df.merge(circuits()[["year", "round", "circuit_id"]], on=["year", "round"], how="left")


def clean_lap_mask(df: pd.DataFrame, pct107: float = 1.07, gap_ahead_s: float | None = None,
                   return_reasons: bool = False):
    """The 6 rules from the plan ("Quy tắc lọc vòng sạch").

    1. not lap 1 of a race       2. not an in/out lap        3. TrackStatus only "1"
    4. IsAccurate and not Deleted 5. <= 107% of the driver's stint median
    6. optional: >= gap_ahead_s behind the car ahead (needs a 'gap_ahead_s' column)
    """
    r = pd.DataFrame(index=df.index)
    r["lap1"] = df["is_race"] & (df["LapNumber"] == 1)
    r["pit"] = df["PitInTime"].notna() | df["PitOutTime"].notna()
    r["not_green"] = df["TrackStatus"].fillna("").str.strip().ne("1")
    r["inaccurate"] = ~df["IsAccurate"].fillna(False).astype(bool) | df["Deleted"].fillna(False).astype(bool)
    r["no_time"] = df["lap_s"].isna()
    stint_median = df.groupby(["key", "Driver", "Stint"])["lap_s"].transform("median")
    r["slow_107"] = df["lap_s"] > pct107 * stint_median
    if gap_ahead_s is not None and "gap_ahead_s" in df:
        r["traffic"] = df["gap_ahead_s"] < gap_ahead_s
    mask = ~r.any(axis=1)
    return (mask, r) if return_reasons else mask


def telemetry_fastest(sessions=("Qualifying",), years=None) -> pd.DataFrame:
    """Fastest-lap telemetry of every driver for the given session names."""
    tags = tuple("_" + s.replace(" ", "") + ".parquet" for s in sessions)
    files = sorted(f for f in (PROC / "telemetry_fastest").glob("year=*/*.parquet")
                   if f.name.endswith(tags) and (years is None or int(f.parent.name[5:]) in years))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def savefig(fig, name: str):
    fig.savefig(FIG / f"{name}.png", dpi=110, bbox_inches="tight")


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1])
