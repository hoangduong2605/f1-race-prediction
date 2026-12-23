"""When is each piece of data known? Event calendar, session times, checkpoints.

Three prediction checkpoints per race weekend (plan: "3 mốc dự đoán"):

    pre_weekend    before FP1 starts: 1 h before FP1, or 00:00 UTC of the FP1 day
                   when the start time is unknown (Jolpica has no times before 2021),
                   and never later than 1 h before the first practice in our data
    post_practice  30 min after the weekend's practice session in our data ends
                   (FP2 at conventional weekends, FP1 at sprint weekends)
    post_quali     1 h before the race start: qualifying, sprint and starting grid known

Every stored record carries `available_utc`, the first moment it is known. Session
data is known when the session is finalised (FastF1 session status), so a feature
built for a checkpoint may only use records with available_utc <= cutoff.
All times are timezone-aware UTC pandas Timestamps.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from f1pred.paths import PROCESSED

FALLBACK_CALENDAR = Path(__file__).parent / "static" / "calendar_fallback.csv"

CHECKPOINTS = ("pre_weekend", "post_practice", "post_quali")
PRACTICE = ("Practice 1", "Practice 2", "Practice 3")
QUALI = ("Qualifying",)
SPRINT_QUALI = ("Sprint Qualifying", "Sprint Shootout")
# conservative upper bounds when a session has no status messages
MAX_DURATION = {"Practice 1": "1h45min", "Practice 2": "1h45min", "Practice 3": "1h45min",
                "Qualifying": "2h", "Sprint Qualifying": "1h30min", "Sprint Shootout": "1h30min",
                "Sprint": "1h30min", "Race": "4h"}
GRID_LEAD = pd.Timedelta("75min")  # starting grid is published before the race


def _utc(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    return s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")


def session_kind(year: int, session: str) -> str:
    """practice / sprint_quali / quali / sprint / race / testing."""
    if session.startswith("Test"):
        return "testing"
    if session in PRACTICE:
        return "practice"
    if session == "Sprint Qualifying" and year == 2021:
        return "sprint"  # the 2021 Saturday sprint race was named "Sprint Qualifying"
    if session in SPRINT_QUALI:
        return "sprint_quali"
    if session == "Sprint":
        return "sprint"
    if session == "Qualifying":
        return "quali"
    if session == "Race":
        return "race"
    raise ValueError(session)


@lru_cache(maxsize=1)
def sessions() -> pd.DataFrame:
    """One row per downloaded FastF1 session: start and end (= available) in UTC."""
    s = pd.read_parquet(PROCESSED / "sessions.parquet")
    st = pd.read_parquet(PROCESSED / "session_status.parquet")
    last = st.groupby("key").Time.max()
    out = s[["key", "year", "round", "event", "session", "is_testing", "event_format"]].copy()
    out["kind"] = [session_kind(y, n) for y, n in zip(out.year, out.session)]
    out["start_utc"] = _utc(s.session_date)
    t0 = _utc(s.t0_date)
    end = t0 + s.key.map(last)
    bound = out.start_utc + out.session.map(MAX_DURATION).fillna("4h").map(pd.Timedelta)
    # status feeds sometimes run on into the next day (Baku 2018 qualifying)
    out["end_utc"] = end.where(end.notna() & (end < bound), bound)
    out["available_utc"] = out.end_utc
    return out.reset_index(drop=True)


def _jolpica_time(date: pd.Series, time: pd.Series) -> pd.Series:
    t = time.fillna("").astype(str).str.replace("Z", "", regex=False)
    stamp = pd.to_datetime(date.astype(str) + " " + t.where(t != "", "00:00:00"), errors="coerce")
    return stamp.dt.tz_localize("UTC")


def schedule() -> pd.DataFrame:
    """Jolpica calendar, plus fallback rows (static/calendar_fallback.csv) for seasons
    Jolpica does not list yet. `calendar_estimated` marks the fallback rows."""
    j = pd.read_parquet(PROCESSED / "jolpica_schedule.parquet")
    j["calendar_estimated"] = False
    if FALLBACK_CALENDAR.exists():
        f = pd.read_csv(FALLBACK_CALENDAR).drop(columns=["source"])
        f = f[~f.season.isin(j.season.unique())]
        if len(f):
            j = pd.concat([j, f.assign(calendar_estimated=True)], ignore_index=True)
    for c in ("SecondPractice_date", "SecondPractice_time", "Sprint_date", "SprintQualifying_date",
              "SprintQualifying_time", "SprintShootout_date", "SprintShootout_time"):
        if c not in j:
            j[c] = np.nan
    return j


def _scheduled(j: pd.DataFrame, name: str) -> pd.Series:
    if f"{name}_date" not in j:
        return pd.Series(pd.NaT, index=j.index, dtype="datetime64[ns, UTC]")
    t = _jolpica_time(j[f"{name}_date"], j[f"{name}_time"])
    return t.where(j[f"{name}_time"].notna().to_numpy())


@lru_cache(maxsize=1)
def events() -> pd.DataFrame:
    """Race weekends (no testing): calendar, circuit and the sessions in our data.

    Weekends without a downloaded race session yet (upcoming) take their session
    times from the calendar; a session ends at start + MAX_DURATION (conservative)."""
    j = schedule().rename(columns={"season": "year"})
    ev = j[["year", "round", "race_name", "circuit_id", "lat", "lon", "locality", "country",
            "calendar_estimated"]].copy()
    ev["fp1_start"] = _jolpica_time(j.FirstPractice_date, j.FirstPractice_time)
    ev["fp1_time_known"] = j.FirstPractice_time.notna().to_numpy()
    ev["race_start"] = _jolpica_time(j.race_date, j.race_time)
    ev["is_sprint"] = (j.Sprint_date.notna()).to_numpy()
    s = sessions()
    s = s[~s.is_testing]
    for kind in ("practice", "sprint_quali", "quali", "sprint", "race"):
        k = s[s.kind == kind].sort_values("start_utc").groupby(["year", "round"]).agg(
            **{f"{kind}_key": ("key", "first"), f"{kind}_start": ("start_utc", "first"),
               f"{kind}_end": ("end_utc", "first")}).reset_index()
        ev = ev.merge(k, on=["year", "round"], how="left")
    # FastF1 race start is more precise than the Jolpica schedule
    ev["race_start"] = ev.race_start_y.fillna(ev.race_start_x) if "race_start_y" in ev else ev.race_start
    ev = ev.drop(columns=[c for c in ("race_start_x", "race_start_y") if c in ev])
    # upcoming weekends: scheduled session times where nothing is downloaded yet
    up = ev.race_key.isna().to_numpy()
    if up.any():
        sprint_q = _scheduled(j, "SprintQualifying").fillna(_scheduled(j, "SprintShootout"))
        practice = _scheduled(j, "FirstPractice").where(ev.is_sprint.to_numpy(), _scheduled(j, "SecondPractice"))
        planned = {"practice": (practice, "Practice 1"), "sprint_quali": (sprint_q, "Sprint Qualifying"),
                   "quali": (_scheduled(j, "Qualifying"), "Qualifying"), "sprint": (_scheduled(j, "Sprint"), "Sprint")}
        for kind, (start, sess) in planned.items():
            start = pd.Series(start.to_numpy(), index=ev.index)
            fill = up & ev[f"{kind}_start"].isna().to_numpy() & start.notna().to_numpy()
            ev.loc[fill, f"{kind}_start"] = start[fill]
            ev.loc[fill, f"{kind}_end"] = start[fill] + pd.Timedelta(MAX_DURATION[sess])
        fill = up & ev.race_end.isna().to_numpy()
        ev.loc[fill, "race_end"] = ev.race_start[fill] + pd.Timedelta(MAX_DURATION["Race"])
    ev["upcoming"] = up
    ev = ev.sort_values(["year", "round"]).reset_index(drop=True)
    ev["event_idx"] = np.arange(len(ev))  # global chronological order
    return ev


@lru_cache(maxsize=1)
def checkpoints() -> pd.DataFrame:
    """year, round, checkpoint, cutoff_utc (one row per event and checkpoint)."""
    ev = events()
    pre = ev.fp1_start - pd.Timedelta("1h")
    pre = pre.where(ev.fp1_time_known, ev.fp1_start.dt.normalize())
    # Jolpica dates the Monaco Thursday practice as Friday (2021): never after our practice
    pre = pd.concat([pre, ev.practice_start - pd.Timedelta("1h")], axis=1).min(axis=1)
    post_practice = ev.practice_end + pd.Timedelta("30min")
    # weekends without a practice session in our data: fall back to quali start - 1 h
    first_quali = ev[["sprint_quali_start", "quali_start"]].min(axis=1)
    post_practice = post_practice.fillna(first_quali - pd.Timedelta("1h"))
    post_quali = ev.race_start - pd.Timedelta("1h")
    rows = []
    for name, cut in zip(CHECKPOINTS, (pre, post_practice, post_quali)):
        rows.append(ev[["year", "round", "event_idx"]].assign(checkpoint=name, cutoff_utc=cut))
    out = pd.concat(rows, ignore_index=True)
    out["checkpoint"] = pd.Categorical(out.checkpoint, CHECKPOINTS, ordered=True)
    return out.sort_values(["event_idx", "checkpoint"]).reset_index(drop=True)


def cutoff(year: int, rnd: int, checkpoint: str) -> pd.Timestamp:
    c = checkpoints()
    row = c[(c.year == year) & (c["round"] == rnd) & (c.checkpoint == checkpoint)]
    if row.empty:
        raise KeyError((year, rnd, checkpoint))
    return row.cutoff_utc.iloc[0]
