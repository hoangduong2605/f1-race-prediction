"""Explanation, prediction log and live-update rules."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from f1pred import explain
from f1pred.models import rankers

ROOT = Path(__file__).resolve().parent.parent


def _toy_ensemble(w_lgb=0.3):
    rng = np.random.default_rng(0)
    rows = []
    for e in range(12):
        for d in range(10):
            a, b = rng.normal(), rng.normal()
            rows.append(dict(event_idx=e, year=2024, Driver=f"D{d}", Team=f"T{d // 2}", f_a=a, f_b=b,
                             finish_position=None, classified=True, dns=False, _s=2 * a - b + rng.normal(0, .3)))
    X = pd.DataFrame(rows)
    X["finish_position"] = X.groupby("event_idx")._s.rank(ascending=False)
    cfg = rankers.Config(n_trees=30, w_lgb=w_lgb)
    return rankers.fit(X, ["f_a", "f_b"], 2025, cfg), X


def test_contributions_add_up_to_the_blended_score():
    ens, X = _toy_ensemble()
    E = X[X.event_idx == 11].reset_index(drop=True)
    C = explain.contributions(ens, E)
    assert np.allclose(C.sum(axis=1).to_numpy(), ens.score(E), atol=1e-5)


def test_explanation_rows_are_readable():
    ens, X = _toy_ensemble()
    E = X[X.event_idx == 11].reset_index(drop=True)
    score = ens.score(E)
    W = explain.explain(ens, E, score, 5.5 - 2 * score)
    assert {"label", "group", "value_text", "compare", "places"} <= set(W.columns)
    assert len(W) == len(E) * 2
    # a driver with a better score gets more places from the factors
    tot = W.groupby("Driver").places.sum()
    assert tot.idxmax() == E.Driver[np.argmax(score)]


def test_every_model_feature_has_a_label():
    import pytest
    from f1pred.models import data
    feats = set()
    for cp in ("pre_weekend", "post_practice", "post_quali"):
        try:
            feats |= set(data.feature_cols(data.load(cp)))
        except FileNotFoundError:
            pytest.skip("no feature tables")
    assert feats <= set(explain.FEATURES), sorted(feats - set(explain.FEATURES))


def test_value_text():
    assert explain.value_text("q_position", 3.0) == "P3"
    assert explain.value_text("q_best_pct", 0.0) == "pole position pace"
    assert "slower than the teammate" in explain.value_text("q_tm_best_pct", 0.3)
    assert explain.value_text("grid", np.nan) == "not known yet"


def test_backfill_never_replaces_a_published_prediction(tmp_path, monkeypatch):
    from f1pred import predict

    monkeypatch.setattr(predict, "event_dir", lambda y, r: tmp_path / "ev")
    monkeypatch.setattr(predict, "LOG_FILE", tmp_path / "log.csv")
    meta = dict(year=2027, round=1, race_name="Test GP", checkpoint="post_quali", backfill=False,
                cutoff_utc="2027-03-14T14:00:00+00:00", generated_utc="2027-03-14T14:05:00+00:00",
                calendar_estimated=False, provisional_entry_list=False)
    D = pd.DataFrame(dict(Driver=["AAA"], Team=["T"], pred_rank=[1], p_win=[1.0], p_podium=[1.0], p_top10=[1.0],
                          p_dnf=[0.0], exp_position=[1.0], range_low=[1], range_high=[1], form_index=[50.0],
                          p_beat_teammate=[0.5]))
    W = pd.DataFrame(dict(Driver=["AAA"], feature=["grid"], places=[0.0]))
    assert predict.save(predict.Prediction(D, {}, W, dict(meta))) is not None
    late = predict.Prediction(D, {}, W, dict(meta, backfill=True))
    assert predict.save(late) is None
    assert not json.loads((tmp_path / "ev" / "post_quali.json").read_text())["meta"]["backfill"]
    assert predict.save(late, force=True) is not None


def test_seasons_keep_a_december_final():
    sys.path.insert(0, str(ROOT / "scripts"))
    import update

    sched = pd.read_parquet(ROOT / "data" / "processed" / "jolpica_schedule.parquet", columns=["season", "race_date"])
    last = pd.to_datetime(sched[sched.season == 2026].race_date).max().tz_localize("UTC")
    assert update.seasons(last - pd.Timedelta("1D")) == [2026, 2027]
    assert update.seasons(last + pd.Timedelta("10D")) == [2027]
    assert update.seasons(pd.Timestamp("2026-06-01", tz="UTC")) == [2026]
