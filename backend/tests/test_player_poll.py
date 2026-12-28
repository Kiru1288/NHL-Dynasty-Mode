"""The players' poll: the votes come from the season, the ranks move free agents, and both answers can backfire."""
from types import SimpleNamespace as NS

import pytest

from services import contract_economy as ce
from services import player_poll as P


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr(ce, "_player_pos", lambda p: "C")
    monkeypatch.setattr(ce, "_contract_cap_hit_m", lambda p: p.pay)
    monkeypatch.setattr(P, "_wire", lambda *a: None)
    fans, lifts = [], []
    monkeypatch.setattr(P, "_fans", lambda s, by: fans.append(by))
    monkeypatch.setattr(P, "_lift", lambda p, n, g, why, key: lifts.append((p.id, n, g)))
    teams, stats = {}, {}
    for k in range(32):
        t = str(k)
        men = [NS(id=f"{t}-{i}", ovr_=75 + i, pay=1.0 + i, identity=NS(name=f"Man {t}-{i}", age=25), psych=NS(morale=0.3 + k / 60)) for i in range(10)]
        teams[t] = NS(team_id=t, name=f"Club {t}", abbreviation=t, roster=men, coach_rating=60 + k)
        for i, p in enumerate(men):
            stats[p.id] = {"gp": 40, "pts": 4 * i + k // 8, "hit": 20, "blk": 10}
    stats["31-9"]["pts"] = 2                                          # the best paid man of your club scores nothing
    monkeypatch.setattr(P, "_scores", lambda s: {q: {t: teams[t].coach_rating for t in teams} for q in P.CLUBS})
    return NS(user_team_id="31", team_by_id=teams, player_season_stats=stats, calendar_cursor=P.DAY, season_calendar_year=2026, phase="regular", session_id="x",
              pending_ui_popups=[], shown_event_keys=set(), fans=fans, lifts=lifts)


def test_the_vote_reads_the_season(s):
    s.calendar_cursor = P.DAY - 1
    P.tick(s)
    assert not P.payload(s)["out"]
    s.calendar_cursor = P.DAY
    P.tick(s)
    d = P.payload(s)
    assert d["men"][2]["rows"][0]["pid"] == "31-9" and d["over"]["pid"] == "31-9"
    assert d["men"][0]["rows"][0]["pid"] != "31-9"
    assert [c["rank"] for c in d["clubs"]] == [1, 1, 1, 1]
    assert P.fa_points(s.team_by_id["31"]) == 6.0 and P.fa_points(s.team_by_id["0"]) == -6.0 and P.fa_points(s.team_by_id["15"]) == 0.0
    assert set(P.waiting(s)) == {"wall", "over"}


def test_defending_him_is_judged_ten_games_later(s):
    P.tick(s)
    assert P.act(s, {"about": "over", "what": "defend"})["ok"]
    assert not P.act(s, {"about": "over", "what": "sting"})["ok"]
    s.player_season_stats["31-9"] = {"gp": 49, "pts": 9}
    P.tick(s)
    assert s.fans == []
    s.player_season_stats["31-9"] = {"gp": 50, "pts": 9}
    P.tick(s)
    P.tick(s)
    assert s.fans == [1.5] and s.player_poll["log"][-1]["good"] is True


@pytest.mark.parametrize("odds,lifts,mood", [(100, 1, 0), (0, 0, -0.15)])
def test_letting_it_sting(s, monkeypatch, odds, lifts, mood):
    P.tick(s)
    s.player_poll["over"]["odds"] = odds
    p = s.team_by_id["31"].roster[9]
    was = p.psych.morale
    P.act(s, {"about": "over", "what": "sting"})
    assert len(s.lifts) == lifts and p.psych.morale == pytest.approx(was + mood)


def test_the_wall_and_the_clock(s, monkeypatch):
    P.tick(s)
    monkeypatch.setattr(P, "_wall_odds", lambda s: 100)
    assert P.act(s, {"about": "wall", "what": "worst"})["ok"] and len(s.lifts) == 10
    assert "wall" not in P.waiting(s)
    s.calendar_cursor = P.DAY + P.ANSWER + 1
    assert P.waiting(s) == [] and not P.act(s, {"about": "over", "what": "defend"})["ok"]
    s.user_team_id = "3"                                              # a new job: that poll was about somebody else
    assert not P.payload(s)["out"]
