"""LightGBM LambdaRank (main model) and XGBoost rank:ndcg (second model)."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from f1pred.models import data

LGB_DEFAULT = dict(objective="lambdarank", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                   lambdarank_truncation_level=20, verbose=-1, num_threads=4, seed=7)
XGB_DEFAULT = dict(objective="rank:ndcg", learning_rate=0.03, max_depth=4, min_child_weight=10,
                   subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, nthread=4, seed=7,
                   lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=20)


@dataclass
class Config:
    lgb: dict = field(default_factory=lambda: dict(LGB_DEFAULT))
    xgb: dict = field(default_factory=lambda: dict(XGB_DEFAULT))
    n_trees: int = 400
    decay: float = 0.8        # season weight per year back
    reg_bonus: float = 2.0    # extra weight for seasons under the current rules
    w_lgb: float = 0.5        # ensemble weight of LightGBM (rest: XGBoost)


def _zscore_by(score: np.ndarray, ev: np.ndarray) -> np.ndarray:
    s = pd.Series(score)
    g = s.groupby(ev)
    sd = g.transform("std").replace(0, 1).fillna(1)
    return ((s - g.transform("mean")) / sd).to_numpy()


@dataclass
class Ensemble:
    cols: list[str]
    lgb_model: lgb.Booster
    xgb_model: xgb.Booster
    cfg: Config

    def score_parts(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        M = X.reindex(columns=self.cols).astype(float)
        a = self.lgb_model.predict(M.to_numpy())
        b = self.xgb_model.predict(xgb.DMatrix(M.to_numpy(), feature_names=self.cols, missing=np.nan))
        return a, b

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = better expected finish. Each model's score is z-scored within the
        event before averaging, so the two scales do not matter."""
        a, b = self.score_parts(X)
        ev = X.event_idx.to_numpy()
        return self.cfg.w_lgb * _zscore_by(a, ev) + (1 - self.cfg.w_lgb) * _zscore_by(b, ev)


def fit(train: pd.DataFrame, cols: list[str], test_year: int, cfg: Config) -> Ensemble:
    R = data.ranking_rows(train)
    Xm = R[cols].astype(float).to_numpy()
    y = R.rel.to_numpy()
    g = data.groups(R)
    w = data.season_weights(R.year, test_year, cfg.decay, cfg.reg_bonus)
    params = dict(cfg.lgb, label_gain=list(range(data.MAX_REL + 1)))
    ds = lgb.Dataset(Xm, y, group=g, weight=w, feature_name=cols, free_raw_data=False)
    m1 = lgb.train(params, ds, num_boost_round=cfg.n_trees)
    d = xgb.DMatrix(Xm, y, feature_names=cols, missing=np.nan)
    d.set_group(g)
    # XGBoost ranking weights are per group: the season weight of each event
    d.set_weight(R.groupby("event_idx", sort=False).year.first().pipe(
        lambda ys: data.season_weights(ys, test_year, cfg.decay, cfg.reg_bonus)))
    m2 = xgb.train(cfg.xgb, d, num_boost_round=cfg.n_trees)
    return Ensemble(cols, m1, m2, cfg)
