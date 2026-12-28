"""Goal tapes: kept once, small, the newest stay, starred ones for good, damaged ones refused."""
import pickle
from types import SimpleNamespace as NS

import pytest

from services import goal_tapes as g


def _body(k=0, **meta):
    fr = [{"t": i / 10, "p": [[f"P{j}", 10.0 + i * 0.3 + j, j * 3.0, 90, 1] for j in range(12)], "pk": [20.0 + i, 5.0], "pz": 0, "c": "P1"} for i in range(95)]
    return {"do": "tape", "frames": fr, "key": 80, "spot": [85, 3], "mark": "P1", "roster": {"P1": {"side": "home", "number": 9}}, "colors": {"home": {"kit": "#111"}}, "teams": {"home": {"abbr": "NJD"}},
            "meta": {"scorer": "A. Man", "scorer_id": "P1", "clock": f"10:{k:02d}", "period": 1, "home": "NJD", "away": "FLA", "home_score": 1, "away_score": 0, "assists": ["B", "C", "D"], **meta}}


@pytest.fixture
def s():
    return NS(season_calendar_year=2028, calendar_cursor=5, phase="regular")


def test_a_goal_is_kept_once_and_comes_back_whole(s):
    g.act(s, _body())
    g.act(s, _body())
    rows = g.payload(s)["rows"]
    assert len(rows) == 1 and rows[0]["assists"] == ["B", "C"] and "z" not in rows[0]
    t = g.act(s, {"do": "load", "id": rows[0]["id"]})
    assert len(t["clip"]["frames"]) == 95 and t["clip"]["key"] == 80 and t["roster"]["P1"]["number"] == 9
    assert len(s.goal_tapes["rows"][0]["z"]) < 25_000
    pickle.loads(pickle.dumps(s))


def test_the_newest_stay_and_the_stars_for_good(s):
    g.act(s, _body(0))
    g.act(s, {"do": "star", "id": 1})
    for k in range(1, g.ROLL + 6):
        g.act(s, _body(k))
    ids = [r["id"] for r in g.payload(s)["rows"]]
    assert len(ids) == g.ROLL + 1 and 1 in ids and 2 not in ids
    g.act(s, {"do": "drop", "id": 1})
    with pytest.raises(ValueError):
        g.act(s, {"do": "load", "id": 1})


def test_damaged_tapes_are_refused(s):
    for bad in ({"frames": []}, {"frames": [{"t": 1}] * 30}, {"spot": None}, {"roster": {"x": "y" * g.MAX_BYTES}}):
        with pytest.raises(ValueError):
            g.act(s, {**_body(), **bad})
    assert not g.payload(s)["rows"]
