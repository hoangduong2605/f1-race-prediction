"""Leak tests on the last 4 events of 2026 at all 3 checkpoints (plan, steps 1-3).

Run: .venv/bin/python -m pytest tests/test_leakage.py
"""
import pandas as pd
import pytest

from f1pred import data, features, leakage, summaries, timeline

LAST4 = [(2026, r) for r in (20, 21, 22, 23)]
CASES = [(y, r, c) for y, r in LAST4 for c in timeline.CHECKPOINTS]


@pytest.fixture(scope="module")
def store():
    return features.load_store()


@pytest.fixture
def no_disk(monkeypatch):
    """features.build must read nothing but the store it is given."""
    timeline.events(), timeline.checkpoints(), timeline.sessions()  # calendar: cached before

    def boom(*a, **k):
        raise AssertionError("features.build read data outside the store")
    monkeypatch.setattr(summaries, "load", boom)
    monkeypatch.setattr(data, "table", boom)
    monkeypatch.setattr(pd, "read_parquet", boom)


@pytest.mark.parametrize("year,rnd,cp", CASES)
def test_truncation_matches(store, year, rnd, cp):
    cut = timeline.cutoff(year, rnd, cp)
    finished, running = leakage.sessions_by_laps(cut)
    s = timeline.sessions()
    stamped = set(s.key[s.available_utc <= cut])
    assert stamped == finished, f"stamp-only {sorted(stamped - finished)}, laps-only {sorted(finished - stamped)}"
    prod = features.build(store, year, rnd, cp)
    trunc = leakage.build_from(leakage.truncated_store(store, cut), year, rnd, cp)
    diff = leakage.compare(prod, trunc)
    assert diff.empty, diff.to_string()


@pytest.mark.parametrize("year,rnd,cp", CASES)
def test_future_perturbation_has_no_effect(store, year, rnd, cp, no_disk):
    cut = timeline.cutoff(year, rnd, cp)
    prod = features.build(store, year, rnd, cp)
    pert = features.build(leakage.perturbed_store(store, cut), year, rnd, cp)
    diff = leakage.compare(prod, pert)
    assert diff.empty, diff.to_string()


def test_positive_control_detects_a_leak(store):
    """The perturbation test is not vacuous: perturbing data from BEFORE the cutoff
    (as a leak would) changes the features."""
    year, rnd, cp = 2026, 22, "post_quali"
    cut = timeline.cutoff(year, rnd, cp)
    prod = features.build(store, year, rnd, cp)
    leaky = features.build(leakage.perturbed_store(store, cut - pd.Timedelta("10D")), year, rnd, cp)
    diff = leakage.compare(prod, leaky)
    assert len(diff) >= 10, "perturbing the past should change many features"


def test_checkpoints_add_information(store):
    """Later checkpoints see more: practice columns appear after practice, grid after quali."""
    a = features.build(store, 2026, 21, "pre_weekend")
    b = features.build(store, 2026, 21, "post_practice")
    c = features.build(store, 2026, 21, "post_quali")
    assert "fp_best_pct" not in a and "fp_best_pct" in b
    assert "grid" not in b and "grid" in c
    assert "q_best_pct" not in b and "q_best_pct" in c
