"""Metrics and simulation on toy inputs."""
import numpy as np

from f1pred.models import metrics, simulate


def test_perfect_prediction_metrics():
    pos = np.arange(1, 21, dtype=float)
    m = metrics.event_metrics(pos, pos)
    assert m["spearman"] == 1 and m["winner"] == 1 and m["podium_hits"] == 3 and m["top10_hits"] == 10
    assert np.isclose(m["ndcg10"], 1) and m["mae"] == 0


def test_simulation_probabilities_add_up():
    score = np.linspace(2, -2, 20)
    P = simulate.simulate(score, np.full(20, 0.1), sc_rate=0.7, sigma=0.5, sc_boost=0.5, n=4000)
    assert np.allclose(P.sum(axis=0), 1) and np.allclose(P.sum(axis=1), 1)
    S = simulate.summarize(P)
    assert np.isclose(S.p_win.sum(), 1) and np.isclose(S.p_podium.sum(), 3) and np.isclose(S.p_top10.sum(), 10)
    assert S.p_win.iloc[0] > S.p_win.iloc[-1]


def test_certain_dnf_never_wins():
    p = np.zeros(5); p[0] = 1.0
    S = simulate.summarize(simulate.simulate(np.array([5.0, 0, 0, 0, 0]), p, 0.0, 0.3, 0.0, n=2000))
    assert S.p_win.iloc[0] == 0 and np.isclose(S.exp_position.iloc[0], 5)
