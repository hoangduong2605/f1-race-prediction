"""Predict race weekends and write predictions/<year>/<round>-<race>/.

Usage:
    python -I scripts/predict.py --next                   # next weekend, latest checkpoint reached
    python -I scripts/predict.py --year 2026 --round 23 --checkpoints all
    python -I scripts/predict.py --score                  # compare the log with real results
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings

import pandas as pd

from f1pred import predict, timeline


def next_event() -> tuple[int, int, list[str]]:
    """The next weekend whose race has not started, and the checkpoints already reached."""
    now = pd.Timestamp.now(tz="UTC")
    ev = timeline.events()
    up = ev[ev.race_start > now - pd.Timedelta("3h")].sort_values("race_start")
    if up.empty:
        raise SystemExit("no upcoming race in the calendar")
    e = up.iloc[0]
    c = timeline.checkpoints()
    c = c[(c.year == e.year) & (c["round"] == e["round"])]
    reached = [str(x) for x in c[c.cutoff_utc <= now].checkpoint]
    return int(e.year), int(e["round"]), reached or ["pre_weekend"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--next", action="store_true")
    ap.add_argument("--year", type=int)
    ap.add_argument("--round", type=int)
    ap.add_argument("--checkpoints", nargs="+", default=["all"])
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    warnings.filterwarnings("ignore", category=UserWarning)
    if a.next:
        y, r, cps = next_event()
        cps = cps[-1:]  # the latest checkpoint reached
    elif a.year and a.round:
        y, r = a.year, a.round
        cps = list(timeline.CHECKPOINTS) if a.checkpoints == ["all"] else a.checkpoints
    else:
        cps = []
    for cp in cps:
        P = predict.predict(y, r, cp)
        d = predict.save(P)
        top = P.drivers.head(3)
        logging.info("%d R%02d %s -> %s | top 3: %s", y, r, cp, d,
                     ", ".join(f"{x.Driver} {x.p_win:.0%}" for x in top.itertuples()))
    if a.score or cps:
        S = predict.score_log()
        if len(S):
            logging.info("scored %d event-checkpoints", len(S))
    return 0


if __name__ == "__main__":
    sys.exit(main())
