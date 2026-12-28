"""The rival GM: score, honest odds, bets that are paid in real picks."""
from types import SimpleNamespace as NS

import pytest

from services import rival_gm as r


@pytest.fixture
def s(monkeypatch):
    from app.sim_engine.trades import trade_pick_registry as reg
    from services import contract_economy as ce, espionage, legacy_hall, user_season_alerts

    def men(t, o):
        return [NS(id=f"{t}{i}", name=f"P{t}{i}", ovr=o + i * 0.1, position="C") for i in range(20)]

    teams = {t: NS(team_id=t, name=f"Club{t}", division="A" if t != "3" else "B", roster=men(t, 85.0), gm_name=f"GM {t}", owned_pick_ids=[]) for t in ("1", "2", "3")}
    picks = {}
    for t in teams:
        for y in (2028, 2029):
            for n in range(1, 8):
                pid = f"{y}-{n}-{t}"
                picks[pid] = {"pick_id": pid, "year": y, "round": n, "original_team_id": t, "current_owner_team_id": t, "resolved": False, "conditions": None, "protection": None}
                teams[t].owned_pick_ids.append(pid)
    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, calendar_cursor=5, phase="regular", games_per_team_schedule=82, team_by_id=teams, sim=NS(league=NS(draft_pick_registry=picks, teams=list(teams.values()))),
           standings=NS(records={t: NS(points=10, gp=10, wins=5, losses=5, otl=0) for t in teams}), schedule=[NS(day=9, home_id="1", away_id="2")], game_results=[], player_season_stats={}, gm_job={"trust": 50.0}, book={}, pops=[])
    monkeypatch.setattr(reg, "ensure_draft_pick_registry", lambda lg: None)
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "_player_pos", lambda p: p.position)
    monkeypatch.setattr(ce, "_player_name", lambda p: p.name)
    monkeypatch.setattr(espionage, "gm_name", lambda s, t: t.gm_name)
    monkeypatch.setattr(legacy_hall, "ensure_legacy", lambda s: {"seasons": s.book})
    monkeypatch.setattr(user_season_alerts, "_popup", lambda s, key, card: s.pops.append(card["headline"]))
    return x


def _game(s, day, won):
    s.game_results.append({"season_calendar_year": 2027, "stat_scope": "regular_season", "day": day, "home_id": "1", "away_id": "2", "winner_id": "1" if won else "2", "home_score": 4 if won else 1, "away_score": 2})
    s.calendar_cursor = day + 1


def _owner(s, pid):
    return s.sim.league.draft_pick_registry[pid]["current_owner_team_id"]


def test_he_is_from_your_division(s):
    r.tick(s)
    assert s.rival["team"] == "2" and "GM 2 is your rival" in s.pops


@pytest.mark.parametrize("won", (True, False))
def test_a_game_bet_moves_a_real_pick_once(s, won):
    r.tick(s)
    s.rival["offer"] = None
    d = r.payload(s)["bets"][0]["deals"][0]
    r.act(s, {"do": "bet", "kind": "game", "round": d["his_round"]})
    with pytest.raises(ValueError):
        r.act(s, {"do": "bet", "kind": "game", "round": d["his_round"]})
    _game(s, 9, won)
    r.tick(s)
    r.tick(s)
    b = s.rival["bets"][0]
    assert b["state"] == ("won" if won else "lost")
    assert _owner(s, b["his"]) == ("1" if won else "2") and _owner(s, b["mine"]) == ("1" if won else "2")
    assert (s.rival["you"], s.rival["him"]) == ((3, 0) if won else (0, 3))


def test_you_cannot_dodge_by_trading_the_pick_away(s):
    from app.sim_engine.trades.trade_pick_registry import transfer_pick

    r.tick(s)
    s.rival["offer"] = None
    r.act(s, {"do": "bet", "kind": "game", "round": 5})
    b = s.rival["bets"][0]
    transfer_pick(s.sim.league, b["mine"], "3")
    _game(s, 9, False)
    r.tick(s)
    got = [p for p in s.team_by_id["2"].owned_pick_ids if p.endswith("-1")]
    assert len(got) == 1 and int(got[0].split("-")[1]) <= b["my_round"]


def test_a_favourite_must_put_up_more(s):
    r.tick(s)
    st = s.rival
    for x in r.deals(s, st, "season", 0.75):
        assert x["my_round"] < x["his_round"]
    for x in r.deals(s, st, "season", 0.25):
        assert x["my_round"] >= x["his_round"]


def test_season_bet_and_year_end(s):
    r.tick(s)
    s.rival["offer"] = None
    r.act(s, {"do": "bet", "kind": "season", "round": r.payload(s)["bets"][1]["deals"][0]["his_round"]})
    s.standings.records["1"].points = 100
    s.phase = "playoffs"
    r.tick(s)
    assert s.rival["bets"][0]["state"] == "won" and s.rival["you"] == 2
    s.book["2027"] = {"standings": {"1": {"pts": 100, "playoff_round_reached": 4}, "2": {"pts": 90, "playoff_round_reached": 0}}, "champion_id": "1"}
    s.season_calendar_year, s.phase = 2028, "preseason"
    r.tick(s)
    r.tick(s)
    assert s.rival["you"] == 2 + 3 + 3 + 5 and s.gm_job["trust"] == 53.0


def test_a_fired_rival_is_replaced(s):
    r.tick(s)
    s.rival["you"] = 7
    s.team_by_id["2"].gm_name = "New Man"
    r.tick(s)
    assert s.rival["gm"] == "New Man" and s.rival["past"][0]["you"] == 7 and "GM 2 was fired" in s.pops
