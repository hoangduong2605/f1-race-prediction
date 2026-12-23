"""Checkpoint order: every cutoff sits between the sessions it separates."""
import pandas as pd

from f1pred import timeline as t
from f1pred import timeline


def _merged():
    c = t.checkpoints().pivot(index=["year", "round"], columns="checkpoint",
                              values="cutoff_utc").reset_index()
    return t.events().merge(c, on=["year", "round"])


def test_three_checkpoints_per_event():
    c = t.checkpoints()
    assert (c.groupby(["year", "round"]).size() == 3).all()
    assert c.cutoff_utc.notna().all()


def _ok(cond, *maybe_missing):
    """NaT comparisons are False; a missing session cannot violate the order."""
    for col in maybe_missing:
        cond = cond | col.isna()
    return bool(cond.all())


def test_checkpoint_order():
    m = _merged()
    first_q = m[["sprint_quali_start", "quali_start"]].min(axis=1)
    assert _ok(m.pre_weekend < m.practice_start, m.practice_start)
    assert _ok(m.practice_end < m.post_practice, m.practice_end)
    assert _ok(m.post_practice < first_q)
    assert _ok(m.post_practice < m.sprint_start, m.sprint_start)
    assert _ok(m.quali_end < m.post_quali)
    assert _ok(m.sprint_end < m.post_quali, m.sprint_end)
    assert _ok(m.post_quali < m.race_start)
    assert _ok(m.race_end > m.race_start)


def test_sessions_end_after_start():
    s = t.sessions()
    assert (s.end_utc > s.start_utc).all()
    assert ((s.end_utc - s.start_utc) <= pd.Timedelta("4h")).all()


def test_lineup_from_preseason_testing():
    """Before the entry list is out, the line-up comes from this season's testing."""
    from f1pred import features as F
    st = F.load_store()
    for y in (2024, 2025, 2026):
        S = st.asof(timeline.cutoff(y, 1, "pre_weekend"))
        S.tables["entry_list"] = S["entry_list"][S["entry_list"].year < y]
        P = F.provisional_entries(S, y, 1)
        A = st["entry_list"].query("year == @y and round == 1")
        assert set(zip(P.Driver, P.lineage)) == set(zip(A.Driver, A.lineage))


def test_upcoming_weekend_uses_scheduled_times():
    ev = timeline.events()
    up = ev[ev.upcoming]
    assert len(up) >= 1 and up.practice_start.notna().all() and up.race_start.notna().all()
    past = ev[~ev.upcoming]
    assert past.race_key.notna().all()
