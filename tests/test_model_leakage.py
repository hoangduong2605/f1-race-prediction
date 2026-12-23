"""Model level: predictions for an event must not depend on its own or later results."""
import numpy as np
import pytest

from f1pred.models import data, walkforward as W

CASES = [(2026, 22, "pre_weekend"), (2026, 23, "post_quali")]


@pytest.mark.parametrize("year,rnd,cp", CASES)
def test_future_targets_do_not_change_predictions(year, rnd, cp):
    X = data.load(cp)
    e = int(X[(X.year == year) & (X["round"] == rnd)].event_idx.iat[0])
    base = W.run(cp, [e], dnf_kinds=("logistic",))
    Y = X.copy()
    fut = Y.event_idx >= e
    rng = np.random.default_rng(0)
    for _, g in Y[fut].groupby("event_idx"):
        Y.loc[g.index, "finish_position"] = rng.permutation(g.finish_position.to_numpy())
        Y.loc[g.index, "dnf"] = ~g.dnf.to_numpy()
    pert = W.run(cp, [e], dnf_kinds=("logistic",), X=Y)
    assert np.allclose(base.score, pert.score)
    assert np.allclose(base.p_dnf_logistic, pert.p_dnf_logistic)


def test_positive_control_past_targets_matter():
    X = data.load("post_quali")
    e = int(X[(X.year == 2026) & (X["round"] == 23)].event_idx.iat[0])
    base = W.run("post_quali", [e], dnf_kinds=())
    Y = X.copy()
    past = (Y.event_idx < e) & (Y.year == 2026)
    rng = np.random.default_rng(0)
    for _, g in Y[past].groupby("event_idx"):
        Y.loc[g.index, "finish_position"] = rng.permutation(g.finish_position.to_numpy())
    pert = W.run("post_quali", [e], dnf_kinds=(), X=Y)
    assert not np.allclose(base.score, pert.score)
