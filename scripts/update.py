"""Live update: new data -> processed tables -> features -> predictions -> app files.

Runs every step that has something new to do and exits quickly otherwise, so a
scheduler can call it often (deploy/f1-update.timer: every 30 min).

    1. download (current season, and the next from November): Jolpica calendar and
       results, live weather forecast, then FastF1 sessions and pre-season testing (only
       with a valid F1TV token; without one it notifies and skips them instead of
       waiting), and around race weekends the FIA upgrade documents
    2. process new sessions (sessions finished partial are processed again once complete)
    3. session summaries; full feature rebuild when a new race result arrived (training data)
    4. predict the next race weekend at the latest checkpoint reached (post_quali as
       soon as qualifying is in), again whenever new input arrived, until the race starts
    5. score the prediction log, refresh the app files
    6. optional (--push): commit predictions/ and push

Usage:
    python -I scripts/update.py [--year 2027] [--no-download] [--push]
    (default seasons: see seasons(); a December final race is still downloaded)
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")
RAW = ROOT / "data" / "raw"
STATE = RAW / "update_state.json"
log = logging.getLogger("update")


def run(*args: str, check: bool = True) -> int:
    log.info("$ %s", " ".join(args))
    # no stdin: a library asking for input (e.g. an F1 account prompt) fails at once
    # instead of holding the update lock forever
    r = subprocess.run([PY, "-I", *args], cwd=ROOT, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise SystemExit(f"step failed ({r.returncode}): {' '.join(args)}")
    return r.returncode


def token_ok() -> tuple[bool, str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from download_season import fastf1_authenticated  # noqa: E402
    return fastf1_authenticated()


def notify(title: str, body: str) -> None:
    subprocess.run(["notify-send", "-u", "normal", title, body], check=False, capture_output=True)


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"processed_partial": [], "inputs": {}}


def checkpoint_status(year: int) -> dict[str, str]:
    ck = json.loads((RAW / "checkpoint.json").read_text())
    return {k: v["status"] for k, v in ck.items()
            if k.startswith(("fastf1/", "fastf1test/")) and k.split("/")[1] == str(year)}


def process(year: int, state: dict) -> bool:
    """Process new sessions; re-process those processed while partial and now done."""
    st = checkpoint_status(year)
    per = ROOT / "data" / "processed" / "_sessions"
    name = lambda k: k.replace("/", "_").replace(" ", "")  # noqa: E731
    new = [k for k, s in st.items() if s in ("done", "partial") and not (per / name(k) / "_done").exists()]
    upgraded = [k for k in state["processed_partial"] if st.get(k) == "done"]
    if upgraded:
        run("scripts/build_processed.py", "--keys", *upgraded, "--force")
    if new:
        run("scripts/build_processed.py", "--keys", *new)
    state["processed_partial"] = sorted(
        {k for k in state["processed_partial"] if k not in upgraded} | {k for k in new if st[k] == "partial"})
    return bool(new or upgraded)


def seasons(now: pd.Timestamp) -> list[int]:
    """Seasons to update: this year while it still has a race in the last 7 days or
    ahead (a final race in December included), next year from November on (calendar,
    testing), and next year alone once this one is over."""
    years = []
    sched = ROOT / "data" / "processed" / "jolpica_schedule.parquet"
    j = pd.read_parquet(sched, columns=["season", "race_date"]) if sched.exists() else pd.DataFrame()
    this = j[j.season == now.year] if len(j) else j
    if this.empty or (pd.to_datetime(this.race_date).dt.tz_localize("UTC") >= now - pd.Timedelta("7D")).any():
        years.append(now.year)
    if now.month >= 11 or not years:
        years.append(now.year + 1)
    return years


def fia_window(now: pd.Timestamp) -> bool:
    """True around a race weekend: from 5 days before a race to 2 days after it."""
    from f1pred import timeline  # noqa: E402
    rs = timeline.events().race_start
    return bool(((rs - pd.Timedelta("5D") <= now) & (now <= rs + pd.Timedelta("2D"))).any())


def fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha1()
    for p in paths:
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file():
                h.update(f.name.encode())
                h.update(f.read_bytes())  # content, not mtime: some files are rewritten unchanged
    return h.hexdigest()[:12]


def main() -> int:
    lock = open(RAW / ".update.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another update is running")
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=None, help="season (default: the next race's season)")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--push", action="store_true", help="git commit + push predictions/")
    a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(ROOT / "logs" / f"update_{datetime.now():%Y%m%d}.log")])
    now = pd.Timestamp.now(tz="UTC")
    years = [a.year] if a.year else seasons(now)
    ys = [str(y) for y in years]
    log.info("seasons: %s", ", ".join(ys))
    state = load_state()

    # 1. download
    if not a.no_download:
        # a failed download (source down, calendar not published) must not stop the
        # rest: predictions are then made from the data already there
        run("scripts/download_season.py", "--years", *ys, "--sources", "jolpica,forecast", "--done-marker", "-",
            check=False)
        ok, msg = token_ok()
        if ok:
            run("scripts/download_season.py", "--years", *ys, "--sources", "testing,fastf1", "--done-marker", "-",
                check=False)
        # FIA Car Presentation Submissions (upgrade features): the latest event's
        # document list is fetched again, only around race weekends (Crawl-delay 10 s)
        if fia_window(now):
            run("scripts/download_fia.py", "--years", *ys, "--refresh-latest", "1", "--done-marker", "-",
                check=False)
        if not ok:
            log.warning("FastF1 sessions skipped: %s", msg)
            if not state.get("token_warned"):
                notify("F1 update: F1TV token needed", "Run: .venv/bin/python -m fastf1 auth f1tv --authenticate")
                state["token_warned"] = True
        if ok:
            state["token_warned"] = False

    # 2-3. processed tables, summaries, features
    new_sessions = any([process(y, state) for y in years])
    run("scripts/build_processed.py", "--jolpica-only")  # calendar and Jolpica results (cheap, always)
    if new_sessions:
        run("scripts/build_features.py", "--summaries")
    from f1pred import summaries  # noqa: E402  (after the rebuild)
    res = summaries.load("results")
    done_races = res[res.kind == "race"][["year", "round"]].drop_duplicates()
    feats = pd.read_parquet(ROOT / "data" / "features" / "features_post_quali.parquet", columns=["year", "round"])
    if len(done_races.merge(feats.drop_duplicates(), how="left", indicator=True).query("_merge == 'left_only'")):
        log.info("new race result: rebuilding the feature tables (about 4 min)")
        run("scripts/build_features.py", "--features")

    # 4. predict the next weekend when its inputs changed
    sys.path.insert(0, str(ROOT / "scripts"))
    from predict import next_event  # noqa: E402
    try:
        y, r, reached = next_event()
    except SystemExit as e:
        log.info("%s", e)
        y = None
    if y is not None:
        cp = reached[-1]
        inputs = fingerprint([ROOT / "data" / "features" / "summaries", RAW / "openmeteo" / "live",
                              ROOT / "data" / "processed" / "jolpica_schedule.parquet",
                              ROOT / "src" / "f1pred" / "static", RAW / "fia" / str(y)])
        key = f"{y}/{r}/{cp}"
        if state["inputs"].get(key) != inputs:
            run("scripts/predict.py", "--year", str(y), "--round", str(r), "--checkpoints", cp)
            state["inputs"][key] = inputs
        else:
            log.info("%s: no new input since the last prediction", key)

    # 5. scores and app files
    run("scripts/predict.py", "--score")
    run("-m", "f1pred.app_data")
    STATE.write_text(json.dumps(state, indent=1))

    # 6. publish
    if a.push:
        subprocess.run(["git", "add", "predictions"], cwd=ROOT, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode:
            subprocess.run(["git", "commit", "-m", f"Update predictions ({datetime.now():%Y-%m-%d %H:%M})"],
                           cwd=ROOT, check=True)
            subprocess.run(["git", "push"], cwd=ROOT, check=True)
    log.info("update finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
