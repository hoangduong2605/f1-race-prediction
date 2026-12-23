"""Phase 3 pipeline: tune (2023-24) -> walk-forward (2022 R1-5, 2023-26) -> simulate ->
calibrate (fitted on 2023-24) -> evaluate (2025-26 test, with baselines)."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np
import optuna
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from f1pred import timeline
from f1pred.models import metrics, rankers, simulate, walkforward as W
from f1pred.paths import DATA

MODELS = DATA / "models"
log = logging.getLogger("backtest")
PROBS = (("p_win", 1), ("p_podium", 3), ("p_top10", 10))


# --------------------------------------------------------------------------- tuning
def _objective(P: pd.DataFrame) -> float:
    m = [metrics.event_metrics(g.pred_rank, g.finish_position) for _, g in P.groupby("event_idx")]
    m = pd.DataFrame(m)
    return float(m.spearman.mean() + m.ndcg10.mean())


def tune(checkpoint: str, n_trials: int, seed: int = 0) -> rankers.Config:
    events = W.test_events(W.VALID_YEARS)

    def trial_cfg(t: optuna.Trial) -> rankers.Config:
        cfg = rankers.Config()
        cfg.lgb.update(learning_rate=t.suggest_float("lr", 0.01, 0.1, log=True),
                       num_leaves=t.suggest_int("num_leaves", 4, 31),
                       min_data_in_leaf=t.suggest_int("min_data_in_leaf", 10, 150),
                       feature_fraction=t.suggest_float("feature_fraction", 0.3, 1.0),
                       lambda_l2=t.suggest_float("lambda_l2", 0.0, 30.0))
        cfg.xgb.update(learning_rate=cfg.lgb["learning_rate"],
                       max_depth=t.suggest_int("max_depth", 2, 6),
                       min_child_weight=t.suggest_float("min_child_weight", 1, 40, log=True),
                       colsample_bytree=cfg.lgb["feature_fraction"], reg_lambda=cfg.lgb["lambda_l2"])
        cfg.n_trees = t.suggest_int("n_trees", 100, 800, step=50)
        cfg.decay = t.suggest_float("decay", 0.4, 1.0)
        cfg.reg_bonus = t.suggest_float("reg_bonus", 1.0, 4.0)
        cfg.w_lgb = t.suggest_float("w_lgb", 0.0, 1.0)
        return cfg

    def obj(t):
        return _objective(W.run(checkpoint, events, trial_cfg(t), dnf_kinds=(), refit_every=4))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(dict(lr=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.7, lambda_l2=5.0,
                             max_depth=4, min_child_weight=10, n_trees=400, decay=0.8, reg_bonus=2.0, w_lgb=0.5))
    study.optimize(obj, n_trials=n_trials)
    best = trial_cfg(optuna.trial.FixedTrial(study.best_params))
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / f"config_{checkpoint}.json").write_text(json.dumps(
        dict(config=asdict(best), best_value=study.best_value, default_value=study.trials[0].value,
             n_trials=n_trials), indent=1))
    log.info("%s tuned: %.4f (default %.4f)", checkpoint, study.best_value, study.trials[0].value)
    return best


def load_config(checkpoint: str) -> rankers.Config:
    f = MODELS / f"config_{checkpoint}.json"
    if not f.exists():
        return rankers.Config()
    return rankers.Config(**json.loads(f.read_text())["config"])


# --------------------------------------------------------------------------- walk-forward
def eval_events() -> list[int]:
    ev = timeline.events()
    first5_2022 = ev[(ev.year == 2022) & (ev["round"] <= 5)].event_idx.tolist()
    return sorted(set(first5_2022) | set(W.test_events(W.VALID_YEARS + W.TEST_YEARS)))


def walk(checkpoint: str) -> pd.DataFrame:
    P = W.run(checkpoint, eval_events(), load_config(checkpoint))
    MODELS.mkdir(parents=True, exist_ok=True)
    P.to_parquet(MODELS / f"wf_{checkpoint}.parquet", index=False)
    return P


# --------------------------------------------------------------------------- simulation
def choose_dnf(P: pd.DataFrame) -> str:
    v = P[P.year.isin(W.VALID_YEARS)]
    ll = {k: metrics.prob_metrics(v[f"p_dnf_{k}"], v.dnf.astype(float))["logloss"]
          for k in ("logistic", "lgb") if f"p_dnf_{k}" in v}
    return min(ll, key=ll.get), ll


def _events(P: pd.DataFrame, dnf_col: str):
    out = []
    for e, g in P.groupby("event_idx"):
        out.append((e, g.index.to_numpy(), g.score.to_numpy(), g[dnf_col].to_numpy(),
                    float(g.sc_rate.iat[0]) if g.sc_rate.notna().any() else 0.75, g.finish_position.to_numpy()))
    return out


def simulate_all(checkpoint: str) -> tuple[pd.DataFrame, dict]:
    P = pd.read_parquet(MODELS / f"wf_{checkpoint}.parquet")
    kind, ll = choose_dnf(P)
    col = f"p_dnf_{kind}"
    evs = _events(P, col)
    valid = [(s, d, r, y) for e, i, s, d, r, y in evs if P.loc[i[0], "year"] in W.VALID_YEARS]
    sigma, boost, gamma = simulate.fit_noise(valid)
    rows = []
    for e, idx, s, d, r, y in evs:
        S = simulate.summarize(simulate.simulate(s, d, r, sigma, boost, seed=int(e), gamma=gamma))
        S.index = idx
        rows.append(S)
    P = P.join(pd.concat(rows))
    # isotonic calibration, fitted on the validation seasons only
    v = P.year.isin(W.VALID_YEARS)
    for col_p, k in PROBS:
        y = (P.finish_position <= k).astype(float)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(P.loc[v, col_p], y[v])
        P[f"{col_p}_cal"] = iso.predict(P[col_p])
        # renormalise within the event so the calibrated values still add up
        P[f"{col_p}_cal"] *= k / P.groupby("event_idx")[f"{col_p}_cal"].transform("sum").replace(0, np.nan)
        P[f"{col_p}_cal"] = P[f"{col_p}_cal"].clip(0, 1)
    info = dict(dnf_model=kind, dnf_logloss_valid=ll, sigma=sigma, sc_boost=boost, gamma=gamma)
    P.to_parquet(MODELS / f"mc_{checkpoint}.parquet", index=False)
    (MODELS / f"mc_{checkpoint}.json").write_text(json.dumps(info, indent=1))
    return P, info


# --------------------------------------------------------------------------- evaluation
def evaluate(P: pd.DataFrame, years) -> pd.DataFrame:
    """Mean per-event metrics of the model and each baseline over the given years."""
    P = P[P.year.isin(years)]
    rows = []
    for name in ["pred_rank"] + [c for c in P.columns if c.startswith("base_")]:
        if P[name].isna().all():
            continue
        m = pd.DataFrame([metrics.event_metrics(g[name], g.finish_position) for _, g in P.groupby("event_idx")])
        rows.append(dict(method="model" if name == "pred_rank" else name.replace("base_", ""),
                         events=len(m), **m.mean().round(3).to_dict()))
    return pd.DataFrame(rows)


def prob_eval(P: pd.DataFrame, years) -> pd.DataFrame:
    P = P[P.year.isin(years)]
    rows = []
    for col, k in PROBS:
        y = (P.finish_position <= k).astype(float)
        for suffix in ("", "_cal"):
            rows.append(dict(target=col, calibrated=bool(suffix), **metrics.prob_metrics(P[col + suffix], y)))
        # reference: the base rate (k / field size)
        rows.append(dict(target=col, calibrated="base rate",
                         **metrics.prob_metrics(np.full(len(P), y.mean()), y)))
    return pd.DataFrame(rows).round(4)
