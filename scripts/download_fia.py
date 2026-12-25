"""Index FIA F1 decision documents and download selected PDFs.

--kind car_presentation (default): Car Presentation Submissions.
--kind pu: power unit usage documents (elements used per driver, new elements).

Resumable (data/raw/fia/checkpoint.json); Crawl-delay 10 s per robots.txt.
Usage: python -I scripts/download_fia.py --years 2026 2025 ... 2019
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from f1pred.paths import LOGS
from f1pred.sources import fia


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--no-pdfs", action="store_true")
    ap.add_argument("--kind", choices=sorted(fia.SELECTORS), default="car_presentation")
    ap.add_argument("--refresh-latest", type=int, default=0,
                    help="fetch the document lists of the N latest events again (live weekends)")
    ap.add_argument("--done-marker", default="FIA_COMPLETE", help="'-' to skip the completion marker")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(LOGS / f"download_fia_{datetime.now():%Y%m%d_%H%M%S}.log")])
    f = fia.Fetcher()
    ck = fia.Checkpoint()
    seasons = fia.season_urls(f)
    for y in args.years:
        if y not in seasons:
            logging.warning("season %d not on the FIA site", y)
            continue
        idx = fia.index_season(f, ck, y, seasons[y], refresh_latest=args.refresh_latest)
        if not args.no_pdfs:
            fia.download_pdfs(f, ck, idx, select=fia.SELECTORS[args.kind])
    bad = {k: v for k, v in ck.state.items() if v["status"] != "done"}
    logging.info("finished: %d requests, %d units, %d not done", f.requests, len(ck.state), len(bad))
    if not bad and args.done_marker != "-":
        (fia.FIA_DIR / args.done_marker).write_text(datetime.now().isoformat())
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
