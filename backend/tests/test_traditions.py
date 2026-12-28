"""Traditions: born from real games, fed by home wins, fair across the league, heard in live games."""
from types import SimpleNamespace as NS

import pytest

from services import traditions as t


@pytest.fixture
def s(monkeypatch):
    from services import club_building, contract_economy as ce, gm_powers, user_season_alerts

    teams = {str(i): NS(name=f"Club{i}", roster=[NS(id=f"p{i}", name="Ole Berg")]) for i in range(1, 9)}
    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, phase="regular", team_by_id=teams, game_results=[], clubs={k: {"fund": 5.0} for k in teams}, pops=[], mood=[],
           standings=NS(records={"1": NS(abbr="XXX"), "2": NS(abbr="DET"), "3": NS(abbr="NSH")}))
    monkeypatch.setattr(ce, "_player_name", lambda p: p.name)
    monkeypatch.setattr(club_building, "ensure", lambda s: {"clubs": s.clubs})
    monkeypatch.setattr(club_building, "_index", lambda s: 1.0)
    monkeypatch.setattr(gm_powers, "_effects", lambda s, a, b, e: s.mood.append(e["fan_confidence"]))
    monkeypatch.setattr(user_season_alerts, "_popup", lambda s, key, card: s.pops.append(card["headline"]))
    t.ensure(x)["clubs"]["1"] = []
    return x


def _game(s, home="1", won=True, **k):
    n = len(s.game_results)
    s.game_results.append({"game_id": f"g{n}", "day": n, "season_calendar_year": s.season_calendar_year, "stat_scope": "regular_season", "home_id": home, "away_id": "4", "winner_id": home if won else "4", "home_score": 3, "away_score": 2, "scoring_events": [], **k})


def test_known_clubs_have_their_own(s):
    assert s.traditions["clubs"]["2"][0]["name"] == "The octopus" and s.traditions["clubs"]["3"][0]["name"] == "The catfish"


def test_the_league_as_a_whole_gets_nothing(s):
    assert abs(sum(t.home_edge(s, x) for x in s.team_by_id)) < 1e-9
    assert t.home_edge(s, "2") > 0 > t.home_edge(s, "1")


def test_a_hat_trick_starts_something_and_you_decide(s):
    ev = [{"for_team_id": "1", "scorer_id": "p1"}] * 3
    for _ in range(12):
        _game(s, scoring_events=ev)
        t.tick(s)
    x = s.traditions["ideas"][0]
    assert x["fine"] and "Ole Berg" in x["text"] and len(s.pops) == 1
    t.act(s, {"do": "keep"})
    assert t.payload(s)["mine"][0]["name"] == x["name"] and not s.traditions["ideas"]


def test_home_wins_feed_it_and_each_game_counts_once(s):
    t.act(s, {"do": "write", "words": "Never sleep"})
    r = s.traditions["clubs"]["1"][0]
    _game(s)
    t.tick(s)
    one = r["grip"]
    t.tick(s)
    assert one == r["grip"] > 8
    _game(s, won=False)
    t.tick(s)
    assert r["grip"] < one
    for _ in range(400):
        _game(s)
    t.tick(s)
    assert 80 < r["grip"] <= 100


def test_written_chants_are_checked_and_paid(s):
    with pytest.raises(ValueError):
        t.act(s, {"do": "write", "words": "<b>x"})
    t.act(s, {"do": "write", "words": "  Go <Devils> go "})
    assert s.traditions["clubs"]["1"][0]["chant"] == "Go Devils go!" and s.clubs["1"]["fund"] == 4.5
    with pytest.raises(ValueError):
        t.act(s, {"do": "write", "words": "Again please"})


def test_summer_fades_and_small_ones_die(s):
    s.traditions["clubs"]["1"] = [t._row("a", "Small", "x", "crowd:lights", "", 6.2, 2026), t._row("b", "Big", "x", "crowd:lights", "", 90, 2026)]
    s.season_calendar_year = 2028
    t.tick(s)
    assert [r["name"] for r in s.traditions["clubs"]["1"]] == ["Big"] and s.pops == ["The fans forgot it: Small"]


def test_stopping_a_loved_one_costs_more(s):
    s.traditions["clubs"]["1"] = [t._row("a", "Small", "x", "crowd:lights", "", 10, 2026), t._row("b", "Big", "x", "crowd:lights", "", 90, 2026)]
    t.act(s, {"do": "stop", "key": "a"})
    t.act(s, {"do": "stop", "key": "b"})
    assert s.mood[1] < s.mood[0] < 0


def test_the_live_game_hears_it(s):
    s.traditions["clubs"]["1"] = [t._row("a", "Ducks", "x", "prop:many-duck", "", 60, 2026), t._row("b", "New", "x", "crowd:signs", "Hey!", 4, 2026)]
    assert [x["name"] for x in t.for_live(s, "1")] == ["Ducks"]
