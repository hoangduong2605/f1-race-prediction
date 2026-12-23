"""Leak tests for the feature pipeline (plan: "Test rò rỉ dữ liệu", steps 1-3).

1. Truncate by time. Independently of the `available_utc` stamps, decide from the
   lap timestamps themselves which sessions had finished at the cutoff; sessions
   still running are recomputed from the laps that had ended. Forecasts are cut by
   their issue time, FIA documents by their publication time.
2. Compare every value: features from the truncated world must equal the production
   features for the same event and checkpoint. Any difference is reported per column.
3. Perturb the future: shuffle results, shift lap times and weather of every session
   that starts after the cutoff (the predicted event and all later ones), rebuild the
   summaries and features: the features must not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred import data, features, summaries, timeline

SKIP_COLS = ("cutoff_utc",)


def lap_end_utc() -> pd.Series:
    """Wall-clock end of every lap, by laps.parquet index.

    Primary clock: the session's t0 + the lap's session time at the line (`Time`);
    fallback: LapStartDate + LapTime. Both come from the timing feed itself, not from
    the session status that the available_utc stamps use.
    """
    L = data.table("laps")
    s = data.table("sessions").set_index("key")
    t0 = pd.to_datetime(L.key.map(s.t0_date))
    t0 = t0.dt.tz_localize("UTC") if t0.dt.tz is None else t0.dt.tz_convert("UTC")
    end = t0 + L.Time
    start = pd.to_datetime(L.LapStartDate)
    start = start.dt.tz_localize("UTC") if start.dt.tz is None else start.dt.tz_convert("UTC")
    return end.fillna(start + L.LapTime.fillna(pd.Timedelta(0)))


def sessions_by_laps(cutoff: pd.Timestamp) -> tuple[set[str], set[str]]:
    """(finished, running) session keys at `cutoff`, judged from lap end times only.

    A session without any timed lap (e.g. 2020 Nürburgring FP2, cancelled for fog)
    counts as finished once its scheduled start + the maximum duration has passed.
    """
    L = data.table("laps")
    end = lap_end_utc()
    last = end.groupby(L.key).max()
    first = end.groupby(L.key).min()
    finished = set(last.index[last <= cutoff])
    running = set(first.index[(first <= cutoff) & (last > cutoff)])
    sess = timeline.sessions()
    no_laps = sess[~sess.key.isin(last.dropna().index)]
    bound = no_laps.start_utc + no_laps.session.map(timeline.MAX_DURATION).fillna("4h").map(pd.Timedelta)
    finished |= set(no_laps.key[bound <= cutoff])
    return finished, running


def truncated_store(full: features.Store, cutoff: pd.Timestamp) -> features.Store:
    finished, running = sessions_by_laps(cutoff)
    t = {}
    for name, df in full.tables.items():
        if "key" in df.columns and name in summaries.TABLES:
            t[name] = df[df.key.isin(finished)]
        elif name == "grid":
            # the published starting grid: its own publication rule
            t[name] = df[df.available_utc <= cutoff]
        elif name == "weather_fc":
            t[name] = df[df.available_utc <= cutoff]
        elif name.startswith("fia_"):
            t[name] = df[df.available_utc <= cutoff]
        else:
            t[name] = df
    if running:
        L = data.table("laps")
        keep = lap_end_utc() <= cutoff
        for key in running:
            # recompute the running session from its finished laps only
            part = summaries.summarize_partial(key, L.index[(L.key == key) & keep])
            for name, df in part.items():
                df = features._add_event_cols(df)
                t[name] = pd.concat([t.get(name, pd.DataFrame()), df], ignore_index=True)
    # nothing in this store needs the stamps any more
    return features.Store({k: v.assign(available_utc=pd.Timestamp.min.tz_localize("UTC")) for k, v in t.items()})


def compare(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-9) -> pd.DataFrame:
    """Columns that differ between two feature tables for the same rows."""
    a = a.set_index("Driver").sort_index()
    b = b.set_index("Driver").sort_index()
    rows = []
    for c in sorted(set(a.columns) | set(b.columns)):
        if c in SKIP_COLS:
            continue
        if c not in a or c not in b:
            rows.append(dict(column=c, n_diff=len(a), example="column missing on one side"))
            continue
        x, y = a[c], b[c].reindex(a.index)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            diff = ~(np.isclose(xv, yv, atol=atol, rtol=1e-9) | (np.isnan(xv) & np.isnan(yv)))
        else:
            diff = ~((x == y) | (x.isna() & y.isna())).to_numpy()
        if diff.any():
            i = np.flatnonzero(diff)[0]
            rows.append(dict(column=c, n_diff=int(diff.sum()),
                             example=f"{a.index[i]}: {x.iloc[i]!r} vs {y.iloc[i]!r}"))
    return pd.DataFrame(rows, columns=["column", "n_diff", "example"])


def build_from(store: features.Store, year: int, rnd: int, checkpoint: str) -> pd.DataFrame:
    """features.build on a store that is already cut (its asof keeps everything)."""
    return features.build(store, year, rnd, checkpoint)


def perturbed_store(full: features.Store, cutoff: pd.Timestamp, seed: int = 0) -> features.Store:
    """Change everything that starts after the cutoff; leave the past untouched."""
    rng = np.random.default_rng(seed)
    sess = timeline.sessions()
    future = set(sess.key[sess.start_utc > cutoff])
    t = {}
    for name, df in full.tables.items():
        df = df.copy()
        fut = df.key.isin(future) if "key" in df.columns else df.available_utc > cutoff
        if fut.any():
            num = [c for c in df.select_dtypes("number").columns
                   if c not in ("year", "round", "event_idx", "Position", "GridPosition", "Number", "run", "Stint")]
            noise = rng.normal(0, 1, size=(int(fut.sum()), len(num)))
            df[num] = df[num].astype(float)
            df.loc[fut, num] = df.loc[fut, num].to_numpy(float) * (1 + 0.5 * noise) + noise
            for c in ("Position", "GridPosition"):
                if c in df:
                    df.loc[fut, c] = rng.permutation(df.loc[fut, c].to_numpy())
            for c in ("dnf", "classified", "sc", "vsc", "red", "wet"):
                if c in df:
                    df.loc[fut, c] = ~df.loc[fut, c].astype(bool)
        t[name] = df
    return features.Store(t)
