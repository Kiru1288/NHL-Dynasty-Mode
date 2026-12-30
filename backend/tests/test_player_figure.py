"""The 3D scenes only stop the game for news that is big enough."""
from types import SimpleNamespace as N

import pytest

from services import player_figure as pf


def _man(pid, ovr, cap=False):
    return N(id=pid, ovr=ovr, is_captain=cap, identity=N(age=25, nationality="Canada"))


@pytest.fixture
def s(monkeypatch):
    men = [_man("a", 72, True), _man("b", 88)]
    club = N(city="Ottawa", roster=men)
    monkeypatch.setattr("services.lineup_integrity.user_team", lambda _s: club)
    monkeypatch.setattr("services.player_search.find_player_entry", lambda _s, i: next(((m, None) for m in men if m.id == i), None))
    monkeypatch.setattr("services.contract_economy._contract_years_remaining", lambda p: 1)
    monkeypatch.setattr("services.contract_economy._contract_cap_hit_m", lambda p: 1.0)
    monkeypatch.setattr("app.sim_engine.generation.player_headshots.merge_headshot_into_row", lambda row, p: row)
    monkeypatch.setattr(pf, "figure", lambda _s, i, c=None: {"found": True, "name": i, "pos": "C", "letter": "", "moves": [{"key": "arms", "label": "Celebrate"}]})
    return N(champion_id="", user_team_id="5", entry_draft={"completed_picks": [{"prospect_id": "a", "overall_pick": 21}]}, playoff_live=None)


def test_small_deals_do_not_stop_the_game(s):
    assert not pf.moment(s, "sign", ["a"])["show"]
    assert not pf.moment(s, "trade", ["a"])["show"]
    assert not pf.moment(s, "trade", [])["show"]
    assert not pf.moment(s, "nonsense", ["b"])["show"]


def test_big_ones_do(s):
    assert pf.moment(s, "sign", ["a"], 7, 8.25)["line"] == "7 years, $8.25M a year"
    assert pf.moment(s, "trade", ["a", "b"])["player"]["id"] == "b"
    assert pf.moment(s, "draft", ["a"])["line"] == "21st overall pick"
    assert pf.moment(s, "captain", ["a"])["figure"]["letter"] == "C"


def test_only_the_champion_lifts_the_cup(s):
    assert not pf.moment(s, "cup", [])["show"]
    s.champion_id = "5"
    d = pf.moment(s, "cup", [])
    assert d["player"]["id"] == "a" and d["move"] == "cup"


def test_only_your_own_man_lifts_an_award(s):
    d = pf.moment(s, "award", ["a"])
    assert d["show"] and d["move"] == "cup"
    from services import lineup_integrity

    lineup_integrity.user_team(s).roster.pop(0)
    assert not pf.moment(s, "award", ["a"])["show"]
