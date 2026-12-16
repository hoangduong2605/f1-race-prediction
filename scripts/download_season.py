"""Download raw F1 data (Jolpica + FastF1) for one or more seasons.

Resumable: every unit of work (a Jolpica endpoint for a round, or a FastF1
session) has an entry in data/raw/checkpoint.json with status
done / partial / failed / pending. Re-running skips `done` entries and retries
the rest. Raw caches are never deleted.

Metrics for every attempt (seconds, network requests, bytes added to the
cache) are appended to data/raw/metrics.csv.

Usage:
    python scripts/download_season.py --years 2026
    python scripts/download_season.py --years 2025 2024 ... --sources jolpica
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
from datetime import datetime, timezone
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


def _counting_send(self, request, *args, **kwargs):
    # FastF1 sends without a timeout; a stalled CDN connection then hangs forever
    # (seen 2026-12-12). Force a timeout so the session fails and is retried.
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = HTTP_TIMEOUT
    host = urlparse(request.url).hostname or "?"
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
    if ck.status(key) != "done" or not sched_file.exists():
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
def fastf1_setup():
    import fastf1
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


def sessions_for_event(ev) -> list[str]:
    names = [ev.get(f"Session{i}") for i in range(1, 6)]
    names = [n for n in names if isinstance(n, str) and n]
    fmt = str(ev.get("EventFormat", ""))
    practice = "Practice 2" if fmt == "conventional" else "Practice 1"
    out = [practice] if practice in names else []
    out += [n for n in names if n in TARGET_SESSIONS]
    return out


def check_session(s) -> list[str]:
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
    try:
        if s.results is None or len(s.results) == 0:
            missing.append("results")
    except Exception:  # noqa: BLE001
        missing.append("results")
    return missing


def load_with_retry(fastf1, year: int, rnd: int, name: str):
    from fastf1.exceptions import RateLimitExceededError
    attempt = 0
    while True:
        try:
            s = fastf1.get_session(year, rnd, name)
            s.load(laps=True, telemetry=True, weather=True, messages=True)
            return s
        except RateLimitExceededError as e:
            log.warning("FastF1 rate limit (%s) - sleeping 10 min then continuing", e)
            time.sleep(600)
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt >= 3:
                raise
            log.warning("FastF1 %d R%02d %s error %r - retry %d", year, rnd, name, e, attempt)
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


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", required=True,
                    help="seasons, processed in the order given (e.g. 2025 2024 ... 2018)")
    ap.add_argument("--sources", default="jolpica,fastf1")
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
    for year in args.years:
        if "jolpica" in sources:
            download_jolpica(year, ck)
        if "fastf1" in sources:
            download_fastf1(year, ck, allow_unauth=args.allow_unauth)
    counts = collections.Counter(v["status"] for v in ck.data.values())
    log.info("finished. checkpoint status counts: %s", dict(counts))

    # Mark the download complete when every FastF1 session of these years is done,
    # or gave up after 3 attempts (genuinely missing data). autoresume.sh stops then.
    if "fastf1" in sources:
        years = {str(y) for y in args.years}
        open_items = [k for k, v in ck.data.items()
                      if k.startswith("fastf1/") and k.split("/")[1] in years
                      and v["status"] != "done" and v.get("attempts", 0) < 3]
        if open_items:
            log.info("%d sessions still open (will retry): %s", len(open_items), open_items[:10])
        else:
            gave_up = [k for k, v in ck.data.items() if k.startswith("fastf1/")
                       and k.split("/")[1] in years and v["status"] != "done"]
            (RAW_DIR / "DOWNLOAD_COMPLETE").write_text(json.dumps(
                {"years": sorted(years), "finished": datetime.now().isoformat(timespec="seconds"),
                 "not_done_after_3_attempts": gave_up}, indent=1))
            log.info("ALL DONE for %s; %d sessions incomplete after 3 attempts", sorted(years), len(gave_up))
            notify("F1 download finished", f"FastF1 {min(years)}-{max(years)} done. "
                   f"{len(gave_up)} sessions incomplete after 3 attempts.")


if __name__ == "__main__":
    main()
