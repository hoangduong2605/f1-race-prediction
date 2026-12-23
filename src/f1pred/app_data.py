"""Small precomputed files the app reads (the app itself never runs a model or FastF1).

    predictions/backtest/event_metrics.csv   walk-forward metrics per event, checkpoint
                                             and method (model and baselines), 2023-2026
    predictions/backtest/summary.csv         the same, averaged per period
    predictions/form_history.csv             form index per driver and event (2024-)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from f1pred import timeline
from f1pred.models import backtest, data, metrics, walkforward
from f1pred.predict import OUT

FORM_FROM = 2024


def backtest_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    names = timeline.events().set_index(["year", "round"]).race_name
    for cp in timeline.CHECKPOINTS:
        P = pd.read_parquet(backtest.MODELS / f"mc_{cp}.parquet")
        P = P[P.year >= 2023]
        for (y, r), g in P.groupby(["year", "round"]):
            for col in ["pred_rank"] + [c for c in g.columns if c.startswith("base_")]:
                if g[col].isna().all():
                    continue
                m = metrics.event_metrics(g[col], g.finish_position)
                rows.append(dict(year=y, round=r, race_name=names.loc[(y, r)], checkpoint=cp,
                                 method="model" if col == "pred_rank" else col.replace("base_", ""), **m))
    E = pd.DataFrame(rows)
    E["period"] = np.where(E.year.isin(walkforward.TEST_YEARS), "test 2025-2026", "validation 2023-2024")
    S = (E.groupby(["period", "checkpoint", "method"])
         .agg(events=("spearman", "size"), spearman=("spearman", "mean"), ndcg10=("ndcg10", "mean"),
              winner=("winner", "mean"), podium_hits=("podium_hits", "mean"), top10_hits=("top10_hits", "mean"),
              mae=("mae", "mean")).round(3).reset_index())
    return E.round(3), S


def form_history() -> pd.DataFrame:
    X = data.load("pre_weekend")
    ref = np.sort(X.S_ewm.dropna().to_numpy())
    F = X[X.year >= FORM_FROM][["year", "round", "event_idx", "Driver", "Team", "S_ewm"]].dropna(subset=["S_ewm"]).copy()
    F["form_index"] = (np.searchsorted(ref, F.S_ewm.to_numpy()) / len(ref) * 100).round(1)
    names = timeline.events().set_index(["year", "round"]).race_name
    F["race_name"] = [names.loc[(y, r)] for y, r in zip(F.year, F["round"])]
    return F.drop(columns="S_ewm")


def write() -> None:
    (OUT / "backtest").mkdir(parents=True, exist_ok=True)
    E, S = backtest_tables()
    E.to_csv(OUT / "backtest" / "event_metrics.csv", index=False)
    S.to_csv(OUT / "backtest" / "summary.csv", index=False)
    form_history().to_csv(OUT / "form_history.csv", index=False)


if __name__ == "__main__":
    write()
