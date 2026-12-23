"""P(DNF) per driver: logistic regression (plan) against a LightGBM binary model.

Few events (about 1 in 10 starts), so the logistic model uses a short list of inputs
and strong L2 regularisation; the walk-forward comparison decides which one is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LR_COLS = ("team_dnf_f_ewm", "sc_rate", "wx_rain", "wx_precipitation", "elo", "elo_car", "starts",
           "gain_rel_ewm", "grid", "q_position", "pit_lane_start", "sprint_dnf", "season_round")
LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=80,
                  feature_fraction=0.7, lambda_l2=10.0, verbose=-1, num_threads=4, seed=7)


def rows(X: pd.DataFrame) -> pd.DataFrame:
    return X[~X.dns & X.finish_position.notna()]


@dataclass
class DNFModel:
    kind: str
    cols: list[str]
    model: object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        M = X.reindex(columns=self.cols).astype(float)
        if self.kind == "logistic":
            return self.model.predict_proba(M)[:, 1]
        return self.model.predict(M.to_numpy())


def fit(train: pd.DataFrame, all_cols: list[str], kind: str = "logistic") -> DNFModel:
    R = rows(train)
    y = R.dnf.astype(int).to_numpy()
    if kind == "logistic":
        cols = [c for c in LR_COLS if c in R.columns and R[c].notna().any()]
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=2000))
        m.fit(R[cols].astype(float), y)
        return DNFModel("logistic", cols, m)
    m = lgb.train(LGB_PARAMS, lgb.Dataset(R[all_cols].astype(float).to_numpy(), y), num_boost_round=200)
    return DNFModel("lgb", all_cols, m)
