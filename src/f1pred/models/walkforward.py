"""Walk-forward evaluation: to predict event k, train only on events before k.

Features are already leak-free per checkpoint (Phase 2). Here every model is trained
on rows whose event happened before the predicted event, so its targets were known
at prediction time. Hyperparameters are tuned on 2023-2024 only; 2025-2026 is the
test period and is never used for any choice.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from f1pred.models import data, dnf, rankers

log = logging.getLogger("walkforward")
VALID_YEARS = (2023, 2024)
TEST_YEARS = (2025, 2026)


def baselines(E: pd.DataFrame) -> pd.DataFrame:
    """Predicted positions of the simple baselines (1 = best)."""
    out = pd.DataFrame(index=E.index)
    out["base_elo"] = (-E.elo).rank(method="first")
    if "grid" in E and E.grid.notna().any():
        out["base_grid"] = E.grid.rank(method="first")
    if "q_position" in E and E.q_position.notna().any():
        out["base_quali"] = E.q_position.rank(method="first")
    return out


def test_events(years) -> list[int]:
    X = data.load("pre_weekend")
    return sorted(X[X.year.isin(years) & X.finish_position.notna()].event_idx.unique())


def run(checkpoint: str, events: list[int], cfg: rankers.Config | None = None,
        dnf_kinds=("logistic", "lgb"), refit_every: int = 1, X: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = cfg or rankers.Config()
    X = data.load(checkpoint) if X is None else X
    cols = data.feature_cols(X)
    preds = []
    model = dnf_models = None
    for i, e in enumerate(events):
        if model is None or i % refit_every == 0:
            train = X[X.event_idx < e]
            year = int(X[X.event_idx == e].year.iat[0])
            model = rankers.fit(train, cols, year, cfg)
            dnf_models = {k: dnf.fit(train, cols, k) for k in dnf_kinds}
        # non-starters stay in: who will not start is only known on race day
        E = X[X.event_idx == e].copy()
        E["score"] = model.score(E)
        a, b = model.score_parts(E)
        E["score_lgb"], E["score_xgb"] = a, b
        E["pred_rank"] = (-E.score).rank(method="first")
        for k, m in dnf_models.items():
            E[f"p_dnf_{k}"] = m.predict(E)
        E = E.join(baselines(E))
        keep = ["year", "round", "event_idx", "Driver", "Team", "lineage", "finish_position", "dnf", "classified",
                "score", "score_lgb", "score_xgb", "pred_rank", "sc_rate"] + \
            [c for c in E.columns if c.startswith(("p_dnf_", "base_"))]
        preds.append(E[keep].assign(checkpoint=checkpoint))
        if i % 10 == 0:
            log.info("%s %d/%d events", checkpoint, i + 1, len(events))
    return pd.concat(preds, ignore_index=True)
