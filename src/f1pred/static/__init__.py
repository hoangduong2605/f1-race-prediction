"""Hand-maintained reference tables: team lineage and power units."""
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


@lru_cache(maxsize=1)
def teams() -> pd.DataFrame:
    return pd.read_csv(HERE / "teams.csv")


@lru_cache(maxsize=1)
def power_units() -> pd.DataFrame:
    return pd.read_csv(HERE / "power_units.csv", dtype={"aduo_from_round": "Int64"})


@lru_cache(maxsize=1)
def pu_limits() -> pd.DataFrame:
    """year, element, limit: power unit elements allowed per season before a grid penalty."""
    return pd.read_csv(HERE / "pu_limits.csv", comment="#")


def entry_overrides() -> pd.DataFrame:
    """Known line-up changes for weekends without an official entry list yet.
    action: add (driver joins Team) or remove (driver leaves). round empty = whole season."""
    return pd.read_csv(HERE / "entry_overrides.csv", dtype={"round": "Int64", "DriverNumber": str})


def lineage(team: pd.Series) -> pd.Series:
    m = teams().set_index("team").lineage
    out = team.map(m)
    if out.isna().any():
        missing = sorted(set(team[out.isna()].dropna()))
        if missing:
            raise KeyError(f"team(s) without lineage in static/teams.csv: {missing}")
    return out
