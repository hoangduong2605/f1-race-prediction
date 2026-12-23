"""Download raw F1 data (Jolpica + FastF1) for one or more seasons.

Resumable: every unit of work (a Jolpica endpoint for a round, or a FastF1
session) has an entry in data/raw/checkpoint.json with status
done / partial / failed / pending. Re-running skips `done` entries and retries
the rest. Raw caches are never deleted.

Metrics for every attempt (seconds, network requests, bytes added to the
cache) are appended to data/raw/metrics.csv.

Sources (--sources, comma separated):
    jolpica   results, qualifying, sprint, pit stops, schedule
    fastf1    race-weekend sessions with laps + telemetry + weather + messages
    testing   pre-season testing days (FastF1), same content as fastf1
    circuits  corner positions and track rotation (MultiViewer API via FastF1)
    weather   Open-Meteo per race weekend: ERA5 archive (all years), stitched
              historical forecast and previous-runs forecasts (2021+)

Usage:
    python scripts/download_season.py --years 2026
    python scripts/download_season.py --years 2025 2024 ... --sources jolpica
    python scripts/download_season.py --years 2026 ... 2018 --sources weather,testing
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import json
import logging
import os
import sys
import threading
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
import requests.adapters

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "fastf1"
RAW_DIR = ROOT / "data" / "raw"
JOLPICA_DIR = RAW_DIR / "jolpica"
CHECKPOINT = RAW_DIR / "checkpoint.json"
METRICS = RAW_DIR / "metrics.csv"
JOLPICA_RL_STATE = RAW_DIR / ".jolpica_ratelimit.json"
LOG_DIR = ROOT / "logs"

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
JOLPICA_PER_SEC = 4
JOLPICA_PER_HOUR = 480  # official limit 500/h; keep a safety margin
USER_AGENT = "f1-race-prediction-research/0.1 (student project; python-requests)"

TARGET_SESSIONS = {"Sprint Qualifying", "Sprint Shootout", "Sprint", "Qualifying", "Race"}
# 2021 called the Saturday sprint "Sprint Qualifying" while it was a sprint race;
# FastF1 maps that correctly through the event format, we just take session names.

log = logging.getLogger("download")

# --------------------------------------------------------------------------
# Network request counter (counts real network sends only, not cache hits)
# --------------------------------------------------------------------------
_REQ_COUNTER: collections.Counter = collections.Counter()
_REQ_LOCK = threading.Lock()
_orig_send = requests.adapters.HTTPAdapter.send


HTTP_TIMEOUT = (15, 180)  # (connect, read) seconds

# Rolling one-hour budget over all hosts, persisted on disk. FastF1's own 500/h
# limiter lives in memory, so every restart reset it (731 requests in one hour
# were seen on 2026-12-16). This one survives restarts and reboots.
REQ_PER_HOUR = 490
REQ_RL_STATE = RAW_DIR / ".request_window.json"
_REQ_STAMPS: collections.deque | None = None


def hourly_gate():
    global _REQ_STAMPS
    if _REQ_STAMPS is None:
        try:
            _REQ_STAMPS = collections.deque(json.loads(REQ_RL_STATE.read_text()))
        except (OSError, ValueError):
            _REQ_STAMPS = collections.deque()
    while True:
        now = time.time()
        while _REQ_STAMPS and _REQ_STAMPS[0] <= now - 3600:
            _REQ_STAMPS.popleft()
        if len(_REQ_STAMPS) < REQ_PER_HOUR:
            break
        wait = _REQ_STAMPS[0] + 3600 - now + 1
        log.info("hourly budget used (%d requests/60 min) - waiting %.0f min",
                 len(_REQ_STAMPS), wait / 60)
        # Log at least every 10 min (autoresume stall check). Short sleeps compared
        # with the wall clock: one long sleep does not count time spent suspended.
        until = now + min(wait, 600)
        while time.time() < until:
            time.sleep(min(30, max(0.1, until - time.time())))
    _REQ_STAMPS.append(time.time())
    tmp = REQ_RL_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(_REQ_STAMPS)))
    os.replace(tmp, REQ_RL_STATE)



def _counting_send(self, request, *args, **kwargs):
    # FastF1 sends without a timeout; a stalled CDN connection then hangs forever
    # (seen 2026-12-12). Force a timeout so the session fails and is retried.
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = HTTP_TIMEOUT
    host = urlparse(request.url).hostname or "?"
    if not host.endswith("open-meteo.com"):  # Open-Meteo has its own, much larger limits
        hourly_gate()
    with _REQ_LOCK:
        _REQ_COUNTER[host] += 1
    return _orig_send(self, request, *args, **kwargs)


requests.adapters.HTTPAdapter.send = _counting_send


def req_snapshot() -> collections.Counter:
    with _REQ_LOCK:
        return collections.Counter(_REQ_COUNTER)


# --------------------------------------------------------------------------
# Checkpoint + metrics
# --------------------------------------------------------------------------
class Checkpoint:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {}
        if path.exists():
            self.data = json.loads(path.read_text())

    def status(self, key: str) -> str:
        return self.data.get(key, {}).get("status", "pending")

    def set(self, key: str, status: str, **info):
        entry = self.data.get(key, {})
        entry.update(info)
        entry["status"] = status
        entry["attempts"] = entry.get("attempts", 0) + (status != "pending")
        entry["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.data[key] = entry
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True))
        os.replace(tmp, self.path)


METRIC_FIELDS = ["timestamp", "source", "year", "round", "event", "session",
                 "status", "seconds", "requests_total", "requests_livetiming",
                 "requests_jolpica", "bytes_added", "missing", "error"]


def write_metric(row: dict):
    new = not METRICS.exists()
    with METRICS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        if new:
            w.writeheader()
        row = {k: row.get(k, "") for k in METRIC_FIELDS}
        row["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        w.writerow(row)


def dir_size(path: Path) -> int:
    total = 0
    for dp, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


# --------------------------------------------------------------------------
# Jolpica
# --------------------------------------------------------------------------
class JolpicaLimiter:
    """4 req/s and JOLPICA_PER_HOUR req/h, persisted across restarts."""

    def __init__(self):
        self.stamps: collections.deque = collections.deque()
        if JOLPICA_RL_STATE.exists():
            cutoff = time.time() - 3600
            self.stamps.extend(t for t in json.loads(JOLPICA_RL_STATE.read_text()) if t > cutoff)
        self.last = 0.0

    def acquire(self):
        now = time.time()
        while self.stamps and self.stamps[0] < now - 3600:
            self.stamps.popleft()
        if len(self.stamps) >= JOLPICA_PER_HOUR:
            wait = self.stamps[0] + 3600 - now + 1
            log.warning("Jolpica hourly limit reached (%d/h) - waiting %.0f min",
                        JOLPICA_PER_HOUR, wait / 60)
            time.sleep(wait)
            return self.acquire()
        gap = 1.0 / JOLPICA_PER_SEC + 0.05
        if now - self.last < gap:
            time.sleep(gap - (now - self.last))
        self.last = time.time()
        self.stamps.append(self.last)
        JOLPICA_RL_STATE.write_text(json.dumps(list(self.stamps)))


class Jolpica:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self.lim = JolpicaLimiter()

    def get(self, path: str, offset: int = 0, limit: int = 100) -> dict:
        url = f"{JOLPICA_BASE}/{path}.json"
        for attempt in range(8):
            self.lim.acquire()
            try:
                r = self.s.get(url, params={"limit": limit, "offset": offset}, timeout=30)
            except requests.RequestException as e:
                log.warning("Jolpica %s network error %s (attempt %d)", path, e, attempt + 1)
                time.sleep(min(300, 10 * 2 ** attempt))
                continue
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 60))
                log.warning("Jolpica 429 on %s - waiting %ds", path, wait)
                time.sleep(wait + 1)
                continue
            if r.status_code >= 500:
                time.sleep(min(300, 10 * 2 ** attempt))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Jolpica {path}: gave up after retries")

    def get_all(self, path: str) -> list[dict]:
        pages, offset = [], 0
        while True:
            page = self.get(path, offset=offset)
            pages.append(page)
            mr = page["MRData"]
            total, limit = int(mr["total"]), int(mr["limit"])
            offset += limit
            if offset >= total:
                return pages


def download_jolpica(year: int, ck: Checkpoint):
    jp = Jolpica()
    ydir = JOLPICA_DIR / str(year)
    ydir.mkdir(parents=True, exist_ok=True)

    key = f"jolpica/{year}/schedule"
    sched_file = ydir / "schedule.json"
    # the calendar of the current or a coming season can still change (or be empty
    # before it is published): refresh it once a day
    stale = (year >= datetime.now(timezone.utc).year and sched_file.exists()
             and time.time() - sched_file.stat().st_mtime > 86400)
    if ck.status(key) != "done" or not sched_file.exists() or stale:
        pages = jp.get_all(f"{year}/races")
        sched_file.write_text(json.dumps(pages))
        ck.set(key, "done")
    races = [r for p in json.loads(sched_file.read_text()) for r in p["MRData"]["RaceTable"]["Races"]]
    now = datetime.now(timezone.utc)

    for race in races:
        rnd = int(race["round"])
        race_dt = datetime.fromisoformat(f"{race['date']}T{race.get('time', '23:59:00Z').replace('Z', '+00:00')}")
        if race_dt > now:
            continue
        endpoints = ["results", "qualifying", "pitstops"]
        if "Sprint" in race:
            endpoints.append("sprint")
        for ep in endpoints:
            key = f"jolpica/{year}/{rnd:02d}/{ep}"
            if ck.status(key) == "done":
                continue
            t0, r0 = time.time(), req_snapshot()
            try:
                pages = jp.get_all(f"{year}/{rnd}/{ep}")
                out = ydir / f"{rnd:02d}_{ep}.json"
                out.write_text(json.dumps(pages))
                n_rows = sum(len(t.get("Races", [])) for p in pages for t in [p["MRData"].get("RaceTable", {})])
                status = "done" if n_rows else "partial"
                missing = "" if n_rows else "empty response"
                err = ""
            except Exception as e:  # noqa: BLE001
                status, missing, err, out = "failed", "", repr(e)[:300], None
            dr = req_snapshot() - r0
            ck.set(key, status, error=err)
            write_metric(dict(source="jolpica", year=year, round=rnd, event=race["raceName"],
                              session=ep, status=status, seconds=round(time.time() - t0, 2),
                              requests_total=sum(dr.values()), requests_jolpica=dr.get("api.jolpi.ca", 0),
                              bytes_added=out.stat().st_size if out and out.exists() else 0,
                              missing=missing, error=err))
            log.info("jolpica %d R%02d %-10s %s", year, rnd, ep, status)


# --------------------------------------------------------------------------
# FastF1
# --------------------------------------------------------------------------
def _patch_fastf1_nat_laps():
    """Work around FastF1 3.10 + pandas 3: in sessions where a lap-time column is
    entirely NaT (e.g. a sprint with no pit stops -> PitInTime/PitOutTime), pandas
    infers datetime64 and FastF1's astype('timedelta64[us]') raises, so no laps
    are loaded. Make those NaT values timedelta-typed. No effect elsewhere."""
    import numpy as np
    import pandas as pd
    import fastf1._api as api
    if getattr(api, "_nat_patch_applied", False):
        return
    time_keys = [k for k, v in api.EMPTY_LAPS.items() if v is pd.NaT]
    orig = api._laps_data_driver

    def patched(*a, **kw):
        laps, split = orig(*a, **kw)
        if laps is not None:
            for k in time_keys:
                laps[k] = [np.timedelta64("NaT", "us") if (x is pd.NaT or x is None) else x
                           for x in laps[k]]
        return laps, split

    api._laps_data_driver = patched
    api._nat_patch_applied = True


def fastf1_setup():
    import fastf1
    _patch_fastf1_nat_laps()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fastf1.Cache.enable_cache(str(CACHE_DIR))
    fastf1.set_log_level("WARNING")
    return fastf1


def fastf1_authenticated() -> tuple[bool, str]:
    from fastf1.internals.f1account import token_manager
    tok = token_manager.get_stored()
    if tok is None:
        return False, "not authenticated (run: .venv/bin/python -m fastf1 auth f1tv --authenticate)"
    if not tok.is_valid():
        return False, "F1TV token expired (re-run fastf1 auth f1tv --authenticate)"
    return True, f"subscription={tok.claims.get('SubscriptionStatus')}"


def notify(title: str, body: str):
    """Best-effort desktop notification (no-op without a desktop session)."""
    import shutil
    import subprocess
    if shutil.which("notify-send"):
        try:
            subprocess.run(["notify-send", "-u", "critical", title, body], timeout=10, check=False)
        except Exception:  # noqa: BLE001
            pass


def wait_for_token():
    """Pause (not stop) while the F1TV token is missing/expired, so that we never
    write empty sessions; resumes once the user re-authenticates."""
    warned = False
    while True:
        ok, msg = fastf1_authenticated()
        if ok:
            if warned:
                log.info("F1TV token valid again (%s) - resuming", msg)
            return
        if not warned:
            log.error("PAUSED: %s. Waiting; re-check every 5 min.", msg)
            notify("F1 download PAUSED", "F1TV token expired. Run: .venv/bin/python -m fastf1 auth f1tv --authenticate")
            warned = True
        time.sleep(300)


def wait_for_power(min_percent: int = 10):
    """On battery at or below min_percent, stop starting new sessions until mains
    power returns, so that a sudden power loss cannot hit a half-written cache."""
    ps = Path("/sys/class/power_supply")
    warned = False
    while True:
        try:
            on_ac = any(p.read_text().strip() == "1" for p in ps.glob("A*/online"))
            levels = [int(p.read_text()) for p in ps.glob("BAT*/capacity")]
        except (OSError, ValueError):
            return
        if on_ac or not levels or min(levels) > min_percent:
            return
        if not warned:
            notify("F1 download waiting", f"Battery {min(levels)}%. Plug in the charger to continue.")
            warned = True
        log.warning("battery %d%% and no charger - waiting for mains power", min(levels))
        for _ in range(20):  # re-check every 30 s, log every 10 min
            time.sleep(30)
            if any(p.read_text().strip() == "1" for p in ps.glob("A*/online")):
                break


def sessions_for_event(ev) -> list[str]:
    names = [ev.get(f"Session{i}") for i in range(1, 6)]
    names = [n for n in names if isinstance(n, str) and n]
    fmt = str(ev.get("EventFormat", ""))
    practice = "Practice 2" if fmt == "conventional" else "Practice 1"
    out = [practice] if practice in names else []
    out += [n for n in names if n in TARGET_SESSIONS]
    return out


def check_session(s, need_results: bool = True) -> list[str]:
    missing = []
    try:
        if s.laps is None or len(s.laps) == 0:
            missing.append("laps")
    except Exception:  # noqa: BLE001
        missing.append("laps")
    for attr, name in (("car_data", "car_data"), ("pos_data", "pos_data")):
        try:
            d = getattr(s, attr)
            if not d or all(len(v) == 0 for v in d.values()):
                missing.append(name)
        except Exception:  # noqa: BLE001
            missing.append(name)
    for attr in ("weather_data", "race_control_messages"):
        try:
            d = getattr(s, attr)
            if d is None or len(d) == 0:
                missing.append(attr)
        except Exception:  # noqa: BLE001
            missing.append(attr)
    if need_results:
        try:
            if s.results is None or len(s.results) == 0:
                missing.append("results")
        except Exception:  # noqa: BLE001
            missing.append("results")
    return missing


def load_with_retry(fastf1, year: int, rnd, name: str, make=None):
    """make: optional zero-argument function returning the Session (testing days)."""
    from fastf1.exceptions import RateLimitExceededError
    attempt = 0
    while True:
        try:
            s = make() if make else fastf1.get_session(year, rnd, name)
            s.load(laps=True, telemetry=True, weather=True, messages=True)
            return s
        except RateLimitExceededError as e:
            log.warning("FastF1 rate limit (%s) - sleeping 10 min then continuing", e)
            time.sleep(600)
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt >= 3:
                raise
            log.warning("FastF1 %d %s %s error %r - retry %d", year, rnd, name, e, attempt)
            time.sleep(30 * attempt)


def download_fastf1(year: int, ck: Checkpoint, allow_unauth: bool = False):
    ok, msg = fastf1_authenticated()
    log.info("FastF1 auth: %s", msg)
    if not ok and not allow_unauth:
        wait_for_token()  # pause until the user re-authenticates, then continue
    fastf1 = fastf1_setup()
    sched = fastf1.get_event_schedule(year, include_testing=False)
    now = datetime.now(timezone.utc)
    for _, ev in sched.iterrows():
        rnd = int(ev["RoundNumber"])
        for name in sessions_for_event(ev):
            key = f"fastf1/{year}/{rnd:02d}/{name}"
            if ck.status(key) == "done":
                continue
            idx = [ev.get(f"Session{i}") for i in range(1, 6)].index(name) + 1
            sdate = ev.get(f"Session{idx}DateUtc")
            if sdate is not None and str(sdate) != "NaT" and sdate.tz_localize("UTC") > now:
                continue
            if not allow_unauth:
                wait_for_token()
            wait_for_power()
            t0, r0, b0 = time.time(), req_snapshot(), dir_size(CACHE_DIR)
            err, missing = "", []
            try:
                s = load_with_retry(fastf1, year, rnd, name)
                missing = check_session(s)
                status = "done" if not missing else "partial"
                del s
            except Exception as e:  # noqa: BLE001
                status, err = "failed", repr(e)[:300]
            gc.collect()
            dr = req_snapshot() - r0
            secs = round(time.time() - t0, 1)
            added = dir_size(CACHE_DIR) - b0
            ck.set(key, status, missing=missing, error=err)
            write_metric(dict(source="fastf1", year=year, round=rnd, event=ev["EventName"],
                              session=name, status=status, seconds=secs,
                              requests_total=sum(dr.values()),
                              requests_livetiming=dr.get("livetiming.formula1.com", 0),
                              requests_jolpica=dr.get("api.jolpi.ca", 0),
                              bytes_added=added, missing=";".join(missing), error=err))
            log.info("fastf1 %d R%02d %-18s %-7s %6.1fs %3d req %7.1f MB %s",
                     year, rnd, name, status, secs, sum(dr.values()), added / 1e6,
                     ("missing=" + ",".join(missing)) if missing else err)


def download_testing(year: int, ck: Checkpoint, allow_unauth: bool = False):
    """Pre-season testing days. Key: fastf1test/<year>/T<test>/D<day>."""
    if not allow_unauth:
        wait_for_token()
    fastf1 = fastf1_setup()
    sched = fastf1.get_event_schedule(year, include_testing=True)
    tests = sched[sched["EventFormat"].astype(str) == "testing"]
    now = datetime.now(timezone.utc)
    for t_idx, (_, ev) in enumerate(tests.iterrows(), start=1):
        for d_idx in range(1, 6):
            name = ev.get(f"Session{d_idx}")
            if not isinstance(name, str) or not name:
                continue
            key = f"fastf1test/{year}/T{t_idx}/D{d_idx}"
            if ck.status(key) == "done":
                continue
            sdate = ev.get(f"Session{d_idx}DateUtc")
            if sdate is not None and str(sdate) != "NaT" and sdate.tz_localize("UTC") > now:
                continue
            if not allow_unauth:
                wait_for_token()
            wait_for_power()
            t0, r0, b0 = time.time(), req_snapshot(), dir_size(CACHE_DIR)
            err, missing = "", []
            try:
                s = load_with_retry(fastf1, year, f"T{t_idx}", f"Day {d_idx}",
                                    make=lambda: fastf1.get_testing_session(year, t_idx, d_idx))
                missing = check_session(s, need_results=False)
                status = "done" if not missing else "partial"
                del s
            except Exception as e:  # noqa: BLE001
                status, err = "failed", repr(e)[:300]
            gc.collect()
            dr = req_snapshot() - r0
            secs = round(time.time() - t0, 1)
            added = dir_size(CACHE_DIR) - b0
            ck.set(key, status, missing=missing, error=err)
            write_metric(dict(source="testing", year=year, round=f"T{t_idx}", event=ev["EventName"],
                              session=f"Day {d_idx}", status=status, seconds=secs,
                              requests_total=sum(dr.values()),
                              requests_livetiming=dr.get("livetiming.formula1.com", 0),
                              requests_jolpica=dr.get("api.jolpi.ca", 0),
                              bytes_added=added, missing=";".join(missing), error=err))
            log.info("testing %d T%d Day %d %-7s %6.1fs %3d req %7.1f MB %s",
                     year, t_idx, d_idx, status, secs, sum(dr.values()), added / 1e6,
                     ("missing=" + ",".join(missing)) if missing else err)


def download_circuits(year: int, ck: Checkpoint):
    """Circuit info (corner positions, track rotation) from the MultiViewer API via
    FastF1, one request per race weekend; cached so offline readers can use it."""
    fastf1 = fastf1_setup()
    sched = fastf1.get_event_schedule(year, include_testing=False)
    now = datetime.now(timezone.utc)
    for _, ev in sched.iterrows():
        rnd = int(ev["RoundNumber"])
        key = f"circuits/{year}/{rnd:02d}"
        if ck.status(key) == "done":
            continue
        names = [n for n in ("Qualifying", "Race") if ck.status(f"fastf1/{year}/{rnd:02d}/{n}") != "pending"]
        if not names or (ev["EventDate"].tz_localize("UTC") if ev["EventDate"].tzinfo is None
                         else ev["EventDate"]) > now:
            continue
        t0, r0 = time.time(), req_snapshot()
        err, status, n = "", "failed", 0
        try:
            s = fastf1.get_session(year, rnd, names[0])
            # corner distances are computed from the fastest lap: needs laps + telemetry
            # (both already cached, so only the circuit request goes to the network)
            s.load(laps=True, telemetry=True, weather=False, messages=False)
            ci = s.get_circuit_info()
            n = 0 if ci is None else len(ci.corners)
            status = "done" if n else "partial"
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
        dr = req_snapshot() - r0
        ck.set(key, status, error=err)
        write_metric(dict(source="circuits", year=year, round=rnd, event=ev["EventName"],
                          session=names[0], status=status, seconds=round(time.time() - t0, 1),
                          requests_total=sum(dr.values()), error=err))
        log.info("circuits %d R%02d %-28s %-7s %d corners %s", year, rnd, ev["EventName"], status, n, err)


# --------------------------------------------------------------------------
# Open-Meteo weather per race weekend
# --------------------------------------------------------------------------
OM_DIR = RAW_DIR / "openmeteo"
OM_VARS = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation", "rain",
           "precipitation_probability", "wind_speed_10m", "wind_direction_10m", "cloud_cover"]
OM_PREV_DAYS = (1, 2, 3, 4, 5)
OM_ENDPOINTS = {
    # ERA5 reanalysis: what actually happened (grid), every year
    "archive": ("https://archive-api.open-meteo.com/v1/archive", 2018),
    # stitched from the first hours of every model run: close to observed, NOT leak-free
    "histforecast": ("https://historical-forecast-api.open-meteo.com/v1/forecast", 2021),
    # what the forecast said N days before each hour: leak-free training inputs
    "previousruns": ("https://previous-runs-api.open-meteo.com/v1/forecast", 2021),
}


class OpenMeteo:
    """Polite client: 1 request/s; on HTTP 429 wait and continue."""

    def __init__(self):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT
        self.last = 0.0

    def get(self, url: str, params: dict) -> requests.Response:
        attempt = 0
        while True:
            wait = self.last + 1.0 - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(url, params=params, timeout=(15, 60))
            except requests.RequestException as e:
                r, err = None, e
            if r is not None and r.status_code == 429:
                log.info("Open-Meteo rate limit (429) - waiting 10 min then continuing")
                time.sleep(600)
                continue
            if r is not None and r.status_code < 500:
                return r
            attempt += 1
            if attempt >= 3:
                if r is None:
                    raise err
                return r
            time.sleep(30 * attempt)


def download_weather(year: int, ck: Checkpoint):
    sched_file = JOLPICA_DIR / str(year) / "schedule.json"
    if not sched_file.exists():
        log.warning("weather %d: no Jolpica schedule, run --sources jolpica first", year)
        return
    races = [r for p in json.loads(sched_file.read_text()) for r in p["MRData"]["RaceTable"]["Races"]]
    om = OpenMeteo()
    ydir = OM_DIR / str(year)
    ydir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    for race in races:
        rnd = int(race["round"])
        race_date = datetime.fromisoformat(race["date"]).date()
        if race_date >= today:
            continue
        dates = [datetime.fromisoformat(v["date"]).date() for v in race.values()
                 if isinstance(v, dict) and "date" in v]
        start = min(dates + [race_date - timedelta(days=3)])  # Thursday covers old Monaco FP
        loc = race["Circuit"]["Location"]
        for kind, (url, first_year) in OM_ENDPOINTS.items():
            if year < first_year:
                continue
            key = f"weather/{year}/{rnd:02d}/{kind}"
            if ck.status(key) == "done":
                continue
            hourly = list(OM_VARS)
            if kind == "archive":
                hourly.remove("precipitation_probability")
            if kind == "previousruns":
                hourly += [f"{v}_previous_day{d}" for v in OM_VARS for d in OM_PREV_DAYS]
            params = dict(latitude=loc["lat"], longitude=loc["long"], start_date=start.isoformat(),
                          end_date=race_date.isoformat(), hourly=",".join(hourly), timezone="UTC")
            t0 = time.time()
            err, missing = "", []
            try:
                r = om.get(url, params)
                body = r.json()
                if r.status_code != 200 or "hourly" not in body:
                    raise RuntimeError(f"HTTP {r.status_code}: {body.get('reason', '')[:200]}")
                body["_request"] = dict(url=url, params=params, circuit=race["Circuit"]["circuitId"],
                                        race=race["raceName"], race_time_utc=race.get("time"))
                out = ydir / f"{rnd:02d}_{kind}.json"
                out.write_text(json.dumps(body))
                h = body["hourly"]
                missing = [v for v in hourly if not any(x is not None for x in h.get(v, []))]
                status = "done" if any(x is not None for x in h.get("temperature_2m", [])) else "partial"
                size = out.stat().st_size
            except Exception as e:  # noqa: BLE001
                status, err, size = "failed", repr(e)[:300], 0
            # empty variables are a property of the archive (e.g. previous-day forecasts
            # before 2024), not a download failure: keep them as information only
            ck.set(key, status, missing=missing, error=err)
            write_metric(dict(source="weather", year=year, round=rnd, event=race["raceName"],
                              session=kind, status=status, seconds=round(time.time() - t0, 2),
                              requests_total=1, bytes_added=size,
                              missing=f"{len(missing)} empty vars" if missing else "", error=err))
            log.info("weather %d R%02d %-12s %-7s %s", year, rnd, kind, status,
                     err or (f"{len(missing)}/{len(hourly)} variables empty" if missing else ""))


OM_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OM_FORECAST_DAYS = 16


def download_forecast(year: int, ck: Checkpoint):
    """Live forecast for the race window of upcoming weekends (within 16 days). One
    file per issue hour: data/raw/openmeteo/live/<year>_<round>_<issued>.json. Every
    run adds a new file (a forecast is information as of its issue time)."""
    import pandas as pd

    from f1pred import timeline  # calendar incl. the fallback rows for unlisted seasons
    ev = timeline.events()
    now = pd.Timestamp.now(tz="UTC")
    up = ev[(ev.year == year) & (ev.race_start > now) & (ev.race_start - now < pd.Timedelta(days=OM_FORECAST_DAYS))]
    live = OM_DIR / "live"
    live.mkdir(parents=True, exist_ok=True)
    om = OpenMeteo()
    for e in up.itertuples():
        out = live / f"{e.year}_{e.round:02d}_{now:%Y%m%dT%H}.json"
        recent = [f for f in live.glob(f"{e.year}_{e.round:02d}_*.json") if time.time() - f.stat().st_mtime < 6 * 3600]
        if out.exists() or recent:  # forecast models update a few times a day: at most every 6 h
            continue
        start = (e.race_start - pd.Timedelta(days=3)).date()
        params = dict(latitude=e.lat, longitude=e.lon, start_date=start.isoformat(),
                      end_date=e.race_start.date().isoformat(), timezone="UTC",
                      hourly=",".join(v for v in OM_VARS if v != "rain"))
        try:
            r = om.get(OM_FORECAST_URL, params)
            body = r.json()
            if r.status_code != 200 or "hourly" not in body:
                raise RuntimeError(f"HTTP {r.status_code}: {str(body)[:200]}")
            body["_request"] = dict(url=OM_FORECAST_URL, params=params, issued_utc=now.isoformat(),
                                    race=e.race_name, race_start_utc=e.race_start.isoformat())
            out.write_text(json.dumps(body))
            status, err = "done", ""
        except Exception as ex:  # noqa: BLE001
            status, err = "failed", repr(ex)[:300]
        ck.set(f"forecast/{e.year}/{e.round:02d}/{now:%Y%m%dT%H}", status, error=err)
        log.info("forecast %d R%02d issued %s %s %s", e.year, e.round, f"{now:%Y-%m-%d %H}h", status, err)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", required=True,
                    help="seasons, processed in the order given (e.g. 2025 2024 ... 2018)")
    ap.add_argument("--sources", default="jolpica,fastf1")
    ap.add_argument("--done-marker", default="DOWNLOAD_COMPLETE",
                    help="file written in data/raw when every item is done (autoresume stops)")
    ap.add_argument("--allow-unauth", action="store_true",
                    help="run FastF1 without an F1TV token (results only, no laps/telemetry)")
    args = ap.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logfile = LOG_DIR / f"download_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    log.info("start years=%s sources=%s log=%s", args.years, args.sources, logfile)
    ck = Checkpoint(CHECKPOINT)
    sources = args.sources.split(",")
    # Sources in the order given, each over all years: a source that does not need
    # the F1TV token (weather) is not held up by one that waits for it.
    jobs = {"jolpica": lambda y: download_jolpica(y, ck),
            "fastf1": lambda y: download_fastf1(y, ck, allow_unauth=args.allow_unauth),
            "weather": lambda y: download_weather(y, ck),
            "testing": lambda y: download_testing(y, ck, allow_unauth=args.allow_unauth),
            "circuits": lambda y: download_circuits(y, ck),
            "forecast": lambda y: download_forecast(y, ck)}
    for src in sources:
        for year in args.years:
            jobs[src](year)
    counts = collections.Counter(v["status"] for v in ck.data.values())
    log.info("finished. checkpoint status counts: %s", dict(counts))

    # Mark the job complete when every item of these sources and years is done, or
    # gave up after 3 attempts (genuinely missing data). autoresume.sh stops then.
    # The marker name comes from --done-marker (default DOWNLOAD_COMPLETE).
    if args.done_marker == "-":  # live updates: no completion marker
        return
    prefixes = tuple(p for src, p in (("fastf1", "fastf1/"), ("testing", "fastf1test/"),
                                      ("weather", "weather/"), ("jolpica", "jolpica/"),
                                      ("circuits", "circuits/"))
                     if src in sources)
    years = {str(y) for y in args.years}
    mine = {k: v for k, v in ck.data.items()
            if k.startswith(prefixes) and k.split("/")[1] in years}
    open_items = [k for k, v in mine.items() if v["status"] != "done" and v.get("attempts", 0) < 3]
    if open_items:
        log.info("%d items still open (will retry): %s", len(open_items), open_items[:10])
    else:
        gave_up = sorted(k for k, v in mine.items() if v["status"] != "done")
        (RAW_DIR / args.done_marker).write_text(json.dumps(
            {"years": sorted(years), "sources": sources,
             "finished": datetime.now().isoformat(timespec="seconds"),
             "not_done_after_3_attempts": gave_up}, indent=1))
        log.info("ALL DONE for %s %s; %d items incomplete after 3 attempts",
                 sources, sorted(years), len(gave_up))
        notify("F1 download finished", f"{','.join(sources)} {min(years)}-{max(years)} done. "
               f"{len(gave_up)} items incomplete after 3 attempts.")

if __name__ == "__main__":
    main()
