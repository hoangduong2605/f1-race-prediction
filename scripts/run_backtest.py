"""Phase 3: tune, walk-forward, simulate and evaluate the three checkpoint models.

Usage:
    python -I scripts/run_backtest.py --tune 40      # Optuna on 2023-2024 (validation)
    python -I scripts/run_backtest.py --walk --sim   # walk-forward + Monte Carlo
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

import optuna

from f1pred import timeline
from f1pred.models import backtest as B
from f1pred.paths import LOGS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", type=int, default=0, help="Optuna trials per checkpoint")
    ap.add_argument("--walk", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--checkpoints", nargs="+", default=list(timeline.CHECKPOINTS))
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(LOGS / f"backtest_{datetime.now():%Y%m%d_%H%M%S}.log")])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for cp in a.checkpoints:
        if a.tune:
            B.tune(cp, a.tune)
        if a.walk:
            P = B.walk(cp)
            logging.info("%s walk-forward done: %d rows", cp, len(P))
        if a.sim:
            _, info = B.simulate_all(cp)
            logging.info("%s simulation: %s", cp, info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
