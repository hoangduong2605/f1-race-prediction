"""FIA Car Presentation parser on a downloaded document (skipped without raw data)."""
import pytest

from f1pred.sources import fia

PDF = fia.FIA_DIR / "2026" / "2026_abu_dhabi_grand_prix_-_car_presentation_submissions.pdf"


@pytest.mark.skipif(not PDF.exists(), reason="raw FIA PDF not downloaded")
def test_abu_dhabi_2026():
    updates, teams = fia.parse_car_presentation(PDF)
    assert len(teams) == 11
    assert teams["McLaren Mastercard F1 Team"] is False  # "No updates submitted"
    rw = [u for u in updates if u.team.startswith("Mercedes")]
    assert rw and rw[0].component == "Rear Wing" and fia.classify_region(rw[0].component) == "rear_wing"
    assert fia.classify_reason(rw[0].reason) == "performance"
    assert all(fia.team_lineage(t) for t in teams)


def test_published_time_is_read_as_utc_plus_one():
    ts = fia.parse_published("Published on 04.12.26 08:00 CET")
    assert ts.isoformat() == "2026-12-04T07:00:00+00:00"


@pytest.mark.parametrize("name,lineage", [
    ("Visa Cash App Racing Bulls", "racing_bulls"), ("Oracle Red Bull Racing", "red_bull"),
    ("Stake F1 Team Kick Sauber", "sauber_audi"), ("MoneyGram Haas F1 Team", "haas"),
    ("BWT Alpine F1 Team", "alpine"), ("Visa Cash App RB F1 Team", "racing_bulls")])
def test_team_lineage(name, lineage):
    assert fia.team_lineage(name) == lineage
