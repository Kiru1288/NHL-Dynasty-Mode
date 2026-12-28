"""Your club is for sale: one bluffer, meetings are limited, backing helps, and the winner really becomes the owner."""
from types import SimpleNamespace as NS

import pytest

from services import club_sale as C


@pytest.fixture
def s(monkeypatch):
    clubs = {str(i): NS(team_id=str(i), name=f"Club {i}", ownership=NS(patience=0.5, ambition=0.5, budget_willingness=0.5, meddling=0.5)) for i in range(1, 5)}
    job = {"trust": 60.0, "years": 2, "status": "ok"}
    moves = []
    gc = NS(trust=lambda s: job["trust"], ensure=lambda s: job, owner=lambda s, t: {"name": getattr(clubs[t], "_owner_name", "The Old family"), "traits": []}, _move=lambda st, d, text, s: moves.append((d, text)),
            _wire=lambda *a: None, _abbr=lambda t: t.team_id, _name=lambda t: t.name, _label=str, LADDER=[(k, k) for k in "abcdefg"])
    monkeypatch.setattr(C, "_gc", lambda: gc)
    monkeypatch.setattr(C, "_worth", lambda s, t: 1.5)
    monkeypatch.setattr(C, "_pop", lambda *a: None)
    return NS(user_team_id="1", team_by_id=clubs, season_calendar_year=2030, calendar_cursor=50, phase="regular", session_id="x", job=job, moves=moves, _franchise_first_season_year=2026)


def test_exactly_one_bidder_bluffs(s):
    for k in range(60):
        s.session_id, s.club_sale = str(k), None
        men = C.start(s)["bidders"]
        assert sum(any(C._say(b["truth"][x]) != b["says"][x] for x in C.WORDS) for b in men) == 1


def test_meetings_are_limited_and_backing_helps(s):
    C.start(s)
    assert C.act(s, {"do": "meet", "i": 0})["ok"] and not C.act(s, {"do": "meet", "i": 1})["ok"]
    before = C.chances(s)[2]
    assert C.act(s, {"do": "back", "i": 2})["ok"] and not C.act(s, {"do": "back", "i": 1})["ok"]
    assert C.chances(s)[2] > before + 0.15


@pytest.mark.parametrize("mine", (True, False))
def test_the_winner_is_the_new_owner(s, mine):
    C.start(s)
    win = C._rng(s, "winner", "1").choices(range(3), C.chances(s))[0]
    s.club_sale["backed"] = None
    for i in range(3):  # back somebody and see who wins with that
        s.club_sale["backed"] = i
        won = C._rng(s, "winner", "1").choices(range(3), C.chances(s))[0]
        if (won == i) == mine:
            break
    else:
        pytest.skip(f"this draw always gives {win}")
    s.calendar_cursor += C.WEEKS4
    C.tick(s)
    b = s.club_sale["bidders"][s.club_sale["winner"]]
    own = s.team_by_id["1"].ownership
    assert own.budget_willingness == b["truth"]["spend"] and own.patience == b["truth"]["patience"]
    assert s.job["years"] == (4 if mine else 1)


def test_the_plan_is_judged_once_and_only_when_due(s):
    C.state(s)["plan"] = {"idx": 3, "by": 2031, "best": -1, "over": None, "from": 2030}
    C.judge(s, 1)
    assert not s.moves
    s.season_calendar_year = 2031
    C.judge(s, 2)
    C.judge(s, 2)
    assert [m[0] for m in s.moves] == [-12.0]


def test_not_in_the_first_season(s):
    s.season_calendar_year = 2026
    C.tick(s)
    assert s.club_sale["on"] is None
