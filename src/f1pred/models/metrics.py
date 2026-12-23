"""Evaluation metrics of the plan ("Cách đánh giá mô hình"), per event then averaged."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def ndcg_at_k(pred_rank: np.ndarray, true_pos: np.ndarray, k: int = 10) -> float:
    """NDCG@k with relevance = max(0, 21 - finish position)."""
    rel = np.clip(21 - true_pos, 0, None).astype(float)
    order = np.argsort(pred_rank)[:k]
    dcg = np.sum(rel[order] / np.log2(np.arange(2, len(order) + 2)))
    ideal = np.sort(rel)[::-1][:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / idcg) if idcg > 0 else np.nan


def event_metrics(pred_rank: np.ndarray, true_pos: np.ndarray) -> dict:
    """pred_rank: predicted position (1 = winner). true_pos: real finishing position."""
    pr, tp = np.asarray(pred_rank, float), np.asarray(true_pos, float)
    ok = np.isfinite(pr) & np.isfinite(tp)
    pr, tp = pr[ok], tp[ok]
    top = lambda r, k: set(np.argsort(r)[:k])  # noqa: E731
    return dict(
        spearman=float(spearmanr(pr, tp).statistic),
        ndcg10=ndcg_at_k(pr, tp),
        winner=float(np.argmin(pr) == np.argmin(tp)),
        podium_hits=len(top(pr, 3) & top(tp, 3)),
        top10_hits=len(top(pr, 10) & top(tp, 10)),
        mae=float(np.mean(np.abs(pd.Series(pr).rank().to_numpy() - pd.Series(tp).rank().to_numpy()))),
    )


def prob_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return dict(brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def calibration_table(p: np.ndarray, y: np.ndarray, bins=(0, .05, .1, .2, .3, .5, .7, 1.0)) -> pd.DataFrame:
    b = pd.cut(p, bins, include_lowest=True)
    return pd.DataFrame({"p": p, "y": y, "bin": b}).groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).round(3)
