"""Race-window weather forecasts as they were known at each checkpoint.

Real forecasts: Open-Meteo previous-runs (`<var>_previous_dayN` = run issued N days
before the hour). A run counts as available `ISSUE_MARGIN` after its nominal issue time
(hour − N days), which is conservative.

Seasons without a complete forecast archive (all before 2024, approved at Gate 1):
the ERA5 race-window value plus a forecast error resampled from 2024–2026, for the
same lead time N:
    continuous variables   forecast = ERA5 + (forecast − ERA5) of a random 2024–26 race
    rain                   precipitation forecast of a random 2024–26 race whose
                           ERA5 rain state (wet / dry) matches this race's ERA5 state
The draw is seeded by (year, round, N) so features are reproducible. The error pool
comes from later seasons: this is a fixed assumption about forecast skill and carries
no information about the outcome of the race being predicted. `synthetic` marks rows.
"""
from __future__ import annotations

import json
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd

from f1pred import timeline
from f1pred.paths import RAW

OM = RAW / "openmeteo"
# precipitation_probability is missing in ~90% of archived runs: not used
VARS = ("temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation",
        "wind_speed_10m", "cloud_cover")
CONTINUOUS = ("temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "cloud_cover")
LEADS = (1, 2, 3, 4, 5)
ISSUE_MARGIN = pd.Timedelta("12h")
REAL_FROM = 2024
WINDOW = pd.Timedelta("2h")
RAIN_MM = 0.1


def _load(year: int, rnd: int, kind: str) -> pd.DataFrame | None:
    f = OM / str(year) / f"{rnd:02d}_{kind}.json"
    if not f.exists():
        return None
    h = pd.DataFrame(json.loads(f.read_text())["hourly"])
    h["time"] = pd.to_datetime(h["time"]).dt.tz_localize("UTC")
    for c in h.columns.drop("time"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    return h


def _window(h: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return h[(h.time >= start.floor("h")) & (h.time < start + WINDOW)]


@lru_cache(maxsize=1)
def race_windows() -> pd.DataFrame:
    """Per event: ERA5 race-window means and, where present, the real forecasts per lead."""
    rows = []
    for ev in timeline.events().itertuples():
        a = _load(ev.year, ev.round, "archive")
        p = _load(ev.year, ev.round, "previousruns")
        row = dict(year=ev.year, round=ev.round, race_start=ev.race_start)
        if a is not None:
            w = _window(a, ev.race_start)
            for v in VARS:
                if v in w:
                    row[f"era5_{v}"] = w[v].mean() if v != "precipitation" else w[v].max()
        if p is not None and ev.year >= REAL_FROM:
            w = _window(p, ev.race_start)
            for n in LEADS:
                for v in VARS:
                    c = f"{v}_previous_day{n}"
                    if c in w:
                        row[f"fc{n}_{v}"] = w[c].mean() if v != "precipitation" else w[c].max()
        rows.append(row)
    return pd.DataFrame(rows)


def _seed(*parts) -> int:
    return zlib.crc32("/".join(map(str, parts)).encode())


@lru_cache(maxsize=1)
def forecasts() -> pd.DataFrame:
    """One row per event and lead N: forecast race-window weather + available_utc."""
    W = race_windows()
    pool = W[W.year >= REAL_FROM]
    out = []
    for r in W.itertuples(index=False):
        r = r._asdict()
        for n in LEADS:
            row = dict(year=r["year"], round=r["round"], lead_days=n,
                       available_utc=r["race_start"] - pd.Timedelta(days=n) + ISSUE_MARGIN)
            real = r["year"] >= REAL_FROM and pd.notna(r.get(f"fc{n}_temperature_2m"))
            if real:
                for v in VARS:
                    row[v] = r.get(f"fc{n}_{v}", np.nan)
                row["synthetic"] = False
            else:
                rng = np.random.default_rng(_seed(r["year"], r["round"], n))
                cand = pool.dropna(subset=[f"fc{n}_temperature_2m", "era5_temperature_2m"])
                if cand.empty or pd.isna(r.get("era5_temperature_2m")):
                    continue
                d = cand.iloc[rng.integers(len(cand))]
                for v in CONTINUOUS:
                    row[v] = r.get(f"era5_{v}", np.nan) + (d.get(f"fc{n}_{v}", np.nan) - d.get(f"era5_{v}", np.nan))
                wet = r.get("era5_precipitation", 0) > RAIN_MM
                same = cand[(cand.era5_precipitation > RAIN_MM) == wet]
                e = (same if len(same) else cand).iloc[rng.integers(len(same) if len(same) else len(cand))]
                row["precipitation"] = e.get(f"fc{n}_precipitation", np.nan)
                row["synthetic"] = True
                for v, hi in (("wind_speed_10m", None), ("relative_humidity_2m", 100), ("cloud_cover", 100)):
                    row[v] = float(np.clip(row[v], 0, hi))
            out.append(row)
    out = pd.DataFrame(out)
    live = live_forecasts()
    return pd.concat([out, live], ignore_index=True) if len(live) else out


def live_forecasts() -> pd.DataFrame:
    """Forecasts fetched before upcoming races (download_season --sources forecast):
    race-window means, available from the issue time; lead = whole days to the race."""
    rows = []
    ev = timeline.events().set_index(["year", "round"]).race_start
    for f in sorted((OM / "live").glob("*.json")):
        body = json.loads(f.read_text())
        year, rnd = (int(x) for x in f.stem.split("_")[:2])
        if (year, rnd) not in ev.index:
            continue
        issued = pd.Timestamp(body["_request"]["issued_utc"])
        h = pd.DataFrame(body["hourly"])
        h["time"] = pd.to_datetime(h["time"]).dt.tz_localize("UTC")
        w = _window(h, ev.loc[(year, rnd)])
        if w.empty:
            continue
        row = dict(year=year, round=rnd, available_utc=issued, synthetic=False, live=True,
                   lead_days=max(1, int(np.ceil((ev.loc[(year, rnd)] - issued) / pd.Timedelta(days=1)))))
        for v in VARS:
            x = pd.to_numeric(w[v], errors="coerce") if v in w else pd.Series(dtype=float)
            row[v] = x.max() if v == "precipitation" else x.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def air_density(temp_c, pressure_hpa, rh_pct):
    """kg/m^3 for moist air (Tetens saturation pressure)."""
    t = np.asarray(temp_c, float)
    p = np.asarray(pressure_hpa, float) * 100
    es = 610.78 * np.exp(17.27 * t / (t + 237.3))
    pv = np.asarray(rh_pct, float) / 100 * es
    return (p - pv) / (287.05 * (t + 273.15)) + pv / (461.5 * (t + 273.15))
