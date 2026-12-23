"""Build layer A (per-session summaries) and layer B (checkpoint features).

Usage: python -I scripts/build_features.py [--summaries] [--features] [--workers 4]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", action="store_true")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    t = time.time()
    if a.summaries or not a.features:
        from f1pred import summaries
        out = summaries.build_all(workers=a.workers)
        logging.info("summaries: %s (%.0fs)", {k: len(v) for k, v in out.items()}, time.time() - t)
    if a.features or not a.summaries:
        from f1pred import features
        out = features.build_all()
        logging.info("features: %d rows (%.0fs)", len(out), time.time() - t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
