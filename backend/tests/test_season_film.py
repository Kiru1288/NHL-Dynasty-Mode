"""The season film only says things the save can back up."""
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SimEngine"))

from services import season_film as sf


def _line(tid, g=0, a=0):
    row = [tid] + [0] * 30
    row[sf._I["gp"]], row[sf._I["g"]], row[sf._I["a"]] = 1, g, a
    return row


@pytest.fixture
def league():
    """84 games: 30 losses, then 54 wins. The last win is a comeback from three down."""
    games = {}
    for i in range(84):
        win = i >= 30
        hp, ap = ([1, 1, 2], [1, 0, 1]) if win else ([0, 1, 0], [2, 1, 1])
        if i == 83:
            hp, ap = [0, 1, 4], [3, 0, 0]
        games[f"g{i:03d}"] = {"id": f"g{i:03d}", "season": 2026, "day": i + 1, "iso": str(date(2026, 10, 7) + timedelta(days=2 * i)), "scope": "regular_season",
                              "home": "0", "away": str(1 + i % 3), "hg": sum(hp), "ag": sum(ap), "periods": [hp, ap], "ot": False, "so": False,
                              "lines": {"star": _line("0", 2 if win else 0, 1), "foe": _line(str(1 + i % 3), 1, 0)}}
    teams = {str(i): NS(team_id=str(i), abbreviation=ab, name=nm, city=nm, conference="East", roster=[], ahl_roster=[]) for i, (ab, nm) in enumerate([("OTT", "Senators"), ("BOS", "Bruins"), ("BUF", "Sabres"), ("MTL", "Canadiens")])}
    return NS(user_team_id="0", team_by_id=teams, season_calendar_year=2026, phase="offseason", offseason_stage="retirements", champion_id="1",
              box_score_book={"seasons": {"2026": {"games": games, "people": {"star": ["Sam Star", "C"], "foe": ["Fred Foe", "C"]}}}},
              player_season_stats={"star": {"player_id": "star", "name": "Sam Star", "team_id": "0", "position": "C", "gp": 84, "g": 108, "a": 84, "pts": 192}},
              pending_ui_popups=[], notifications=[], playoff_payload={}, playoff_live={}, awards_payload={}, injury_log_major=[], legacy={})


def _scene(film, kind):
    return next(x for x in film["scenes"] if x["kind"] == kind)


def test_the_record_and_the_turn_are_real(league):
    f = sf.make(league)
    assert f["record"] == "54-30-0" and f["pts"] == 108
    turn = _scene(f, "turn")
    assert turn["at"] == 30 and "0-30-0" in turn["text"] and "54-0-0" in turn["text"]


def test_the_best_night_is_the_comeback(league):
    best = _scene(sf.make(league), "game")
    assert best["head"] == "Down 3, won it" and "Sam Star" in best["text"]
    assert best["score"]["periods"] == [[0, 1, 4], [3, 0, 0]]


def test_a_mid_season_firing_is_named_as_the_cause(league):
    iso = league.box_score_book["seasons"]["2026"]["games"]["g029"]["iso"]
    league.coaching = {"log": [{"team_id": "0", "iso": iso, "title": "OTT fire Bob Bench"}]}
    assert "OTT fire Bob Bench" in _scene(sf.make(league), "turn")["text"]


def test_awards_are_not_given_away_before_awards_night(league):
    league.awards_payload = {"season": 2026, "official_results": [{"name": "Hart Memorial Trophy", "winner_team_id": "0", "winner_player_id": "star", "winner_name": "Sam Star"}]}
    assert _scene(sf.make(league), "credits")["awards"] == [{"award": "Hart Memorial Trophy", "who": "Sam Star"}]
    league.offseason_stage = "awards"
    credits = _scene(sf.make(league), "credits")
    assert credits["awards"] == [] and "still to come" in credits["text"]


def test_films_are_kept_on_the_shelf(league):
    sf.store(league)
    league.films["2025"] = dict(league.films["2026"], season=2025)
    assert [r["season"] for r in sf.shelf(league)["films"]] == [2026, 2025]
    with pytest.raises(KeyError):
        sf.film(league, 1999)
