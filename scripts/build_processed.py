"""Turn the raw caches into analysis tables (Parquet) in data/processed/.

Reads only local data: the FastF1 cache in offline mode and the Jolpica JSON in
data/raw/jolpica. No network requests. Raw caches are never modified.

Per FastF1 session (race weekends and pre-season testing) it writes
data/processed/_sessions/<key>/<table>.parquet, then combines them:

    laps.parquet            every lap, all FastF1 lap columns
    results.parquet         FastF1 session results (grid, position, status, Q1-Q3)
    weather.parquet         on-site weather, one row per minute
    race_control.parquet    race control messages
    track_status.parquet    track status changes (green, yellow, SC, VSC, red)
    session_status.parquet  session status changes (started, aborted, finished)
    sessions.parquet        one row per session: times, event format, circuit rotation
    corners.parquet         circuit corner positions (from FastF1 circuit info)
    telemetry_fastest/      fastest lap of each driver in each session: car + position
                            data merged, with Distance (partitioned by year)
    jolpica_*.parquet       results, qualifying, sprint, pitstops, schedule

Resumable: a session whose folder already has _done is skipped (use --force to
rebuild). Sessions are processed in parallel worker processes.

Usage:
    python scripts/build_processed.py [--workers 4] [--years 2026 2025] [--force]
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import shutil
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CACHE_DIR = ROOT / "data" / "cache" / "fastf1"
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
PER_SESSION = OUT / "_sessions"
LOG_DIR = ROOT / "logs"

TABLES = ["laps", "results", "weather", "race_control", "track_status",
          "session_status", "sessions", "corners"]
TEL_COLS = {"SessionTime": "timedelta64[us]", "Distance": "float64", "Speed": "float64",
            "RPM": "float64", "nGear": "float64", "Throttle": "float64", "Brake": "bool",
            "DRS": "float64", "X": "float64", "Y": "float64", "Z": "float64", "Status": "str"}

log = logging.getLogger("build")


# --------------------------------------------------------------------------
# FastF1 setup (inside each worker)
# --------------------------------------------------------------------------
def _patch_fix_tyre_info(fastf1):
    """FastF1 3.10: Session.__fix_tyre_info raises IndexError when a driver has more
    stints than pit stops recorded (2018 R14 Italy race), and then no laps at all
    are built. Keep that driver's tyre timestamps uncorrected instead."""
    core = fastf1.core
    orig = core.Session._Session__fix_tyre_info
    if getattr(orig, "_f1_patched", False):
        return

    def patched(self, df, stint_split_times):
        df0 = df.copy()
        try:
            return orig(self, df, stint_split_times)
        except IndexError:
            # Retry on the untouched copy without the start-of-race timestamp fixes
            # (the part that fails; FastF1 applies them only to race-like session names).
            logging.getLogger("build").warning(
                "fix_tyre_info IndexError in %s %s - retrying without start-time fixes",
                self.event.get("EventName"), self.name)
            name = self.name
            self.name = "Practice 1"
            try:
                return orig(self, df0, stint_split_times)
            finally:
                self.name = name

    patched._f1_patched = True
    core.Session._Session__fix_tyre_info = patched


def _setup():
    warnings.filterwarnings("ignore")
    import download_season as ds  # applies nothing on import except the requests hook
    import fastf1
    ds._patch_fastf1_nat_laps()
    _patch_fix_tyre_info(fastf1)
    logging.getLogger("fastf1").setLevel(logging.ERROR)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    fastf1.Cache.offline_mode(True)
    return fastf1


# --------------------------------------------------------------------------
def session_keys(years: set[str] | None) -> list[str]:
    ck = json.loads((RAW_DIR / "checkpoint.json").read_text())
    keys = [k for k, v in ck.items()
            if k.startswith(("fastf1/", "fastf1test/")) and v.get("status") in ("done", "partial")]
    if years:
        keys = [k for k in keys if k.split("/")[1] in years]
    return sorted(keys)


def _safe_name(key: str) -> str:
    return key.replace("/", "_").replace(" ", "")


def _tidy(df: pd.DataFrame | None, keys: dict) -> pd.DataFrame | None:
    if df is None or len(df) == 0:
        return None
    df = pd.DataFrame(df).reset_index(drop=True).copy()
    for c in df.columns:  # object columns with mixed types do not round-trip to Parquet
        if df[c].dtype == object:
            vals = df[c].dropna()
            if len(vals) and all(isinstance(v, (bool, np.bool_)) for v in vals):
                df[c] = df[c].astype("boolean")  # bool column with missing values
                continue
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v))
                              else str(v)).astype("string")
        elif df[c].dtype == bool:
            df[c] = df[c].astype("boolean")  # same dtype whether or not values are missing
    for k, v in reversed(list(keys.items())):
        df.insert(0, k, v)
    return df


def process_session(key: str, force: bool = False) -> dict:
    out = PER_SESSION / _safe_name(key)
    if (out / "_done").exists() and not force:
        return {"key": key, "status": "skipped"}
    if out.exists():
        shutil.rmtree(out)  # our own derived output only, rebuilt below
    out.mkdir(parents=True)
    t0 = time.time()
    fastf1 = _setup()
    parts = key.split("/")
    year = int(parts[1])
    if parts[0] == "fastf1test":
        t_idx, d_idx = int(parts[2][1:]), int(parts[3][1:])
        s = fastf1.get_testing_session(year, t_idx, d_idx)
        rnd, sess_label, is_test = 0, f"Test {t_idx} Day {d_idx}", True
    else:
        rnd, sess_label, is_test = int(parts[2]), parts[3], False
        s = fastf1.get_session(year, rnd, sess_label)
    s.load(laps=True, telemetry=True, weather=True, messages=True)
    keys = dict(key=key, year=year, round=rnd, event=str(s.event["EventName"]),
                session=sess_label, is_testing=is_test)
    notes = []

    def save(name, df):
        df = _tidy(df, keys)
        if df is not None:
            df.to_parquet(out / f"{name}.parquet", index=False)

    def grab(attr):
        try:
            return getattr(s, attr)
        except Exception as e:  # noqa: BLE001  (FastF1 raises DataNotLoadedError)
            notes.append(f"{attr}: {type(e).__name__}")
            return None

    laps = grab("laps")
    save("laps", laps)
    save("results", grab("results"))
    save("weather", grab("weather_data"))
    save("race_control", grab("race_control_messages"))
    save("track_status", grab("track_status"))
    save("session_status", grab("session_status"))

    rotation = np.nan
    try:
        ci = s.get_circuit_info()
        if ci is not None:
            rotation = float(ci.rotation)
            save("corners", ci.corners.assign(kind="corner"))
    except Exception as e:  # noqa: BLE001
        notes.append(f"circuit_info: {type(e).__name__}")

    ev = s.event
    info = pd.DataFrame([dict(
        event_format=str(ev.get("EventFormat")), country=str(ev.get("Country")),
        location=str(ev.get("Location")), session_date=s.date, t0_date=getattr(s, "t0_date", None),
        session_start_time=getattr(s, "session_start_time", None),
        total_laps=getattr(s, "total_laps", None), circuit_rotation=rotation,
        n_laps=0 if laps is None else len(laps), n_drivers=len(s.drivers))])
    save("sessions", info)

    # fastest lap telemetry per driver (car + position merged, with distance)
    n_tel = 0
    if laps is not None and len(laps):
        tel_dir = OUT / "telemetry_fastest" / f"year={year}"
        tel_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for drv in laps["DriverNumber"].dropna().unique():
            try:
                lap = laps.pick_drivers(drv).pick_fastest()
                if lap is None or pd.isna(lap.get("LapTime")):
                    continue
                car = lap.get_car_data()
                try:
                    tel = car.merge_channels(lap.get_pos_data(), frequency="original")
                except Exception:  # noqa: BLE001  (no position data)
                    tel = car
                tel = tel.add_distance()
                df = pd.DataFrame({c: tel[c] if c in tel.columns else np.nan for c in TEL_COLS})
                for c, t in TEL_COLS.items():
                    df[c] = df[c].astype(t)
                df.insert(0, "LapNumber", float(lap["LapNumber"]))
                df.insert(0, "Driver", str(lap["Driver"]))
                df.insert(0, "DriverNumber", str(drv))
                frames.append(df)
            except Exception as e:  # noqa: BLE001
                notes.append(f"telemetry {drv}: {type(e).__name__}")
        if frames:
            tel = _tidy(pd.concat(frames, ignore_index=True), keys)
            tel.to_parquet(tel_dir / f"{_safe_name(key)}.parquet", index=False)
            n_tel = len(tel)

    (out / "_done").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1),
                                               notes=notes, telemetry_rows=n_tel)))
    return {"key": key, "status": "done", "seconds": round(time.time() - t0, 1),
            "laps": 0 if laps is None else len(laps), "tel": n_tel, "notes": notes}


def _worker(key: str, force: bool) -> dict:
    import gc
    try:
        return process_session(key, force)
    except Exception as e:  # noqa: BLE001
        return {"key": key, "status": "failed", "error": repr(e)[:300],
                "trace": traceback.format_exc()[-1500:]}
    finally:
        gc.collect()


# --------------------------------------------------------------------------
def combine():
    for t in TABLES:
        files = sorted(PER_SESSION.glob(f"*/{t}.parquet"))
        if not files:
            continue
        frames = [pd.read_parquet(f) for f in files]
        frames = [f.dropna(axis=1, how="all") if len(f) else f for f in frames]
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(OUT / f"{t}.parquet", index=False)
        log.info("combined %-15s %8d rows from %d sessions", t, len(df), len(files))


def jolpica_tables():
    rows = {"results": [], "qualifying": [], "sprint": [], "pitstops": [], "schedule": []}
    for ydir in sorted((RAW_DIR / "jolpica").iterdir()):
        if not ydir.is_dir():
            continue
        for f in sorted(ydir.glob("*.json")):
            pages = json.loads(f.read_text())
            races = [r for p in pages for r in p["MRData"].get("RaceTable", {}).get("Races", [])]
            kind = "schedule" if f.stem == "schedule" else f.stem.split("_", 1)[1]
            for race in races:
                base = dict(season=int(race["season"]), round=int(race["round"]),
                            race_name=race["raceName"], circuit_id=race["Circuit"]["circuitId"],
                            race_date=race["date"], race_time=race.get("time"))
                if kind == "schedule":
                    loc = race["Circuit"]["Location"]
                    row = dict(base, circuit_name=race["Circuit"]["circuitName"],
                               lat=float(loc["lat"]), lon=float(loc["long"]),
                               locality=loc["locality"], country=loc["country"])
                    for k, v in race.items():
                        if isinstance(v, dict) and "date" in v:
                            row[f"{k}_date"] = v["date"]
                            row[f"{k}_time"] = v.get("time")
                    rows["schedule"].append(row)
                    continue
                items = {"results": "Results", "qualifying": "QualifyingResults",
                         "sprint": "SprintResults", "pitstops": "PitStops"}[kind]
                for it in race.get(items, []):
                    row = dict(base)
                    if kind == "pitstops":
                        row.update(driver_id=it["driverId"], lap=int(it["lap"]), stop=int(it["stop"]),
                                   time_of_day=it.get("time"), duration=it.get("duration"))
                    else:
                        drv, con = it["Driver"], it["Constructor"]
                        row.update(driver_id=drv["driverId"], code=drv.get("code"),
                                   number=it.get("number"), constructor_id=con["constructorId"],
                                   position=it.get("position"))
                        if kind == "qualifying":
                            row.update(q1=it.get("Q1"), q2=it.get("Q2"), q3=it.get("Q3"))
                        else:
                            row.update(grid=it.get("grid"), position_text=it.get("positionText"),
                                       points=float(it.get("points", 0)), laps=it.get("laps"),
                                       status=it.get("status"),
                                       time_millis=(it.get("Time") or {}).get("millis"),
                                       fastest_lap_rank=(it.get("FastestLap") or {}).get("rank"),
                                       fastest_lap_time=((it.get("FastestLap") or {}).get("Time") or {}).get("time"))
                    rows[kind].append(row)
    for kind, r in rows.items():
        df = pd.DataFrame(r)
        for c in ("position", "grid", "laps", "number", "time_millis", "fastest_lap_rank"):
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "duration" in df:  # "1:02.345" for very long stops
            df["duration_s"] = df["duration"].map(_to_seconds)
        df.to_parquet(OUT / f"jolpica_{kind}.parquet", index=False)
        log.info("jolpica %-10s %6d rows", kind, len(df))


def _to_seconds(v):
    if v is None or v != v:
        return np.nan
    try:
        parts = str(v).split(":")
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
    except ValueError:
        return np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--years", nargs="*")
    ap.add_argument("--keys", nargs="*", help="only these checkpoint keys")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jolpica-only", action="store_true", help="only rebuild the jolpica_*.parquet tables")
    args = ap.parse_args()
    if args.jolpica_only:
        jolpica_tables()
        return

    LOG_DIR.mkdir(exist_ok=True)
    PER_SESSION.mkdir(parents=True, exist_ok=True)
    logfile = LOG_DIR / f"build_processed_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    keys = args.keys or session_keys(set(args.years) if args.years else None)
    log.info("start: %d sessions, %d workers, log=%s", len(keys), args.workers, logfile)

    t0, failed = time.time(), []
    # No max_tasks_per_child: on Python 3.12 the pool hung once the first workers
    # retired (seen 2026-12-20, with fork and with spawn). Workers free memory after
    # every session instead (gc in _worker).
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futs = {pool.submit(_worker, k, args.force): k for k in keys}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["status"] == "failed":
                failed.append(r)
                log.error("[%d/%d] %s FAILED %s\n%s", i, len(keys), r["key"], r["error"], r["trace"])
            elif r["status"] == "done":
                log.info("[%d/%d] %-34s %5.1fs laps=%5d tel=%6d %s", i, len(keys), r["key"],
                         r["seconds"], r["laps"], r["tel"], "; ".join(r["notes"])[:200])
    log.info("sessions finished in %.1f min, %d failed", (time.time() - t0) / 60, len(failed))
    combine()
    jolpica_tables()
    (OUT / "BUILD_INFO.json").write_text(json.dumps(dict(
        finished=datetime.now().isoformat(timespec="seconds"), sessions=len(keys),
        failed=[f["key"] for f in failed]), indent=1))
    log.info("done")


if __name__ == "__main__":
    main()
