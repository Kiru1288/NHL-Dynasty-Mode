"""The everyday jobs on the hub screens: each must change something real, once, and say so."""
from types import SimpleNamespace as NS

import pytest

from services import gm_desks as d
from services import gm_desks_more as m

ME = "1"


def _p(pid, pos="C", ovr=80.0, age=25, **kw):
    return NS(id=pid, name=pid.title(), pos=pos, ovr=ovr, age=age, **kw)


@pytest.fixture
def s(monkeypatch):
    def club(i):
        men = [_p(f"f{i}{k}", ovr=90.0 - k) for k in range(13)] + [_p(f"d{i}{k}", "D", 85.0 - k - i) for k in range(7)] + [_p(f"g{i}{k}", "G", 88.0 - 6 * k) for k in range(2)]
        return NS(name=f"T{i}", abbreviation=f"T{i}", team_id=str(i), roster=men, ahl_roster=[], echl_roster=[])

    T = {str(i): club(i) for i in range(1, 33)}
    x = NS(session_id="t", user_team_id=ME, season_calendar_year=2026, calendar_cursor=100, phase="regular", standings=None, team_by_id=T, season_complete=False,
           nhl_calendar=[], game_results=[], _completed_game_keys=set(), player_season_stats={}, injury_log_all=[],
           schedule=[NS(day=100 + 2 * k, home_id=ME if k % 2 == 0 else str(2 + k), away_id=str(2 + k) if k % 2 == 0 else ME, is_playoff=False) for k in range(20)])
    x.sim = NS(league=NS(free_agents=[]), _injury_sidelined=lambda p: getattr(p, "hurt", False))
    ce = NS(_player_ovr=lambda p: p.ovr, _player_name=lambda p: p.name, _player_pos=lambda p: p.pos)
    monkeypatch.setattr(d, "_ce", lambda: ce)
    monkeypatch.setattr(d, "_row", lambda p, **kw: {"id": p.id, "name": p.name, "ovr": p.ovr, "pos": p.pos, "age": p.age, "face": {}, **kw})
    monkeypatch.setattr(d, "_table", lambda s: {str(i): {"team_id": str(i), "name": f"T{i}", "gp": 40, "w": 20, "l": 15, "otl": 5, "pts": 45, "gf": 100 + 3 * i, "ga": 110, "pk_pct": 0.75 + 0.004 * i, "rank": i} for i in range(1, 33)})
    x.fans, x.told = [], []
    monkeypatch.setattr(d, "_fans", lambda s, by: x.fans.append(by))
    monkeypatch.setattr(d, "_tell", lambda s, k, h, b, *a: x.told.append(h))
    return x


def test_a_right_read_helps_whichever_side_you_are_on(s):
    day, foe = 100, "2"
    right = d._read(s, foe)["right"][0]
    d.act(s, "plan", {"day": day, "plan": right})
    assert d.plan_edge(s, ME, foe, day) == d.EDGE_RIGHT
    away = next(g for g in s.schedule if g.away_id == ME)
    d.act(s, "plan", {"day": away.day, "plan": d._read(s, away.home_id)["right"][0]})
    assert d.plan_edge(s, away.home_id, ME, away.day) == -d.EDGE_RIGHT
    assert d.plan_edge(s, "7", "8", day) == 0.0


def test_the_wrong_plan_costs_and_no_plan_costs_nothing(s):
    r = d._read(s, "2")
    assert d.plan_edge(s, ME, "2", 100) == 0.0
    d.act(s, "plan", {"day": 100, "plan": r["wrong"][0]})
    assert d.plan_edge(s, ME, "2", 100) == d.EDGE_WRONG


def test_a_plan_is_reviewed_after_the_game(s):
    d.act(s, "plan", {"day": 100, "plan": "slow"})
    s.game_results = [{"day": 100, "home_id": ME, "away_id": "2", "home_goals": 4, "away_goals": 1}]
    s.calendar_cursor = 101
    d.tick(s)
    assert d._st(s)["plan_log"][0]["score"] == "Won 4-1" and not d._st(s)["plans"]


def test_goalie_dates_are_kept_and_cleaned_up(s):
    d.act(s, "nets", {"day": 100, "player_id": "g11"})
    assert s.team_by_id[ME]._gm_goalie_days == {100: "g11"}
    with pytest.raises(ValueError):
        d.act(s, "nets", {"day": 100, "player_id": "f10"})
    s.calendar_cursor = 102
    d.tick(s)
    assert s.team_by_id[ME]._gm_goalie_days == {}


def test_a_loan_needs_a_reason_and_cover(s, monkeypatch):
    with pytest.raises(ValueError):
        s.player_season_stats = {"f10": {"gp": 40}}
        d.act(s, "stint", {"player_id": "f10"})
    d.act(s, "stint", {"player_id": "f112"})
    p = next(p for p in s.team_by_id[ME].roster if p.id == "f112")
    assert p._world_conduct_games_remaining == d.STINT_GAMES
    with pytest.raises(ValueError):                                  # only twelve forwards would be left, minus one
        d.act(s, "stint", {"player_id": "f111"})
    got = []
    monkeypatch.setattr("app.sim_engine.franchise.storyline_conduct.apply_temporary_ovr_modifier", lambda p, **kw: got.append(kw["amount"]))
    p._world_conduct_games_remaining = 0
    d.tick(s)
    d.tick(s)
    assert got == [2] and s.told == ["F112 is back"]


def test_the_letter_is_judged_once(s):
    s.calendar_cursor = 10
    s.schedule[0].day = 10
    st = d._st(s)
    st["letter"] = {"key": "star", "name": "F10 is not going anywhere", "season": 2026, "date": "", "pid": "f10", "aim": 0}
    d.tick(s)
    assert "result" not in st["letter"]
    s.team_by_id[ME].roster = [p for p in s.team_by_id[ME].roster if p.id != "f10"]
    d.tick(s)
    d.tick(s)
    assert st["letter"]["result"] == "broken" and s.fans == [d.LETTERS["star"]["broken"]] and len(s.gm_letters) == 1


def test_price_watch_tells_once(s, monkeypatch):
    p, ask = _p("fa"), [3.0]
    s.sim.league.free_agents = [p]
    monkeypatch.setattr(d, "_ask", lambda s, p: ask[0])
    d.act(s, "watch", {"player_id": "fa", "price": 2.0})
    d.tick(s)
    assert not s.told
    ask[0] = 1.9
    d.tick(s)
    d.tick(s)
    assert s.told == ["Fa has come down to your price"]


def test_an_appeal_is_heard_once_and_never_adds_games(s, monkeypatch):
    from app.sim_engine.franchise import conduct_incidents as ci

    inc = {"team_id": ME, "player_id": "f10", "games_initial": 6, "games_remaining": 5, "repeat_count": 0, "reason_id": "boarding", "league_status": "suspended", "history": []}
    monkeypatch.setattr(ci, "get_incident", lambda s, i: inc)
    monkeypatch.setattr(ci, "list_league_suspensions", lambda s, team_by_id=None: [])
    monkeypatch.setattr(ci, "_sync_player_flags", lambda p, i: None)
    d.act(s, "appeal", {"incident": "x", "argument": "long"})
    assert 0 <= inc["games_remaining"] <= 5
    with pytest.raises(ValueError):
        d.act(s, "appeal", {"incident": "x", "argument": "clean"})


def test_your_rules_fire_on_the_change_only(s):
    lose = {"home_id": ME, "away_id": "2", "home_goals": 1, "away_goals": 3}
    s.standings = NS(records={ME: NS(gp=2)}, playoff_status_map=lambda: {})
    s.game_results = [lose, lose]
    m._stops_do(s, {"key": "slide"})
    assert m.stop_now(s) == ""
    s.game_results.append(lose)
    s.standings.records[ME].gp = 3
    assert m.stop_now(s) == "You have lost three in a row"
    assert m.stop_now(s) == ""


def test_call_ups_follow_the_list(s, monkeypatch):
    t = s.team_by_id[ME]
    t.ahl_roster = [_p("kid", ovr=70.0), _p("vet", ovr=78.0)]
    asked = []
    from services import roster_transactions as rt

    def recall(s, team, bucket, player_id=""):
        asked.append(player_id)
        return {"ok": player_id == "vet", "name": "Vet"}

    monkeypatch.setattr(rt, "recall", recall)
    assert m.next_up(s, t, "F") == {}
    m._keep(s)["ladder"]["F"] = ["kid", "vet"]
    assert m.next_up(s, t, "F")["name"] == "Vet" and asked == ["kid", "vet"]
    assert m.next_up(s, s.team_by_id["2"], "F") == {}


def test_a_visited_player_asks_for_less_from_you_only(s):
    p = _p("euro", _courted={ME: 2})
    assert m.ask_multiplier(p, s.team_by_id[ME]) == pytest.approx(0.92)
    assert m.ask_multiplier(p, s.team_by_id["2"]) == 1.0


def test_practice_partners_learn_on_days_without_a_game(s, monkeypatch):
    know = {}
    chem = NS(_bump_pair_familiarity=lambda a, b, by: know.__setitem__((a.id, b.id), know.get((a.id, b.id), 0) + by), bump_team_familiarity_version=lambda t: None)
    monkeypatch.setattr(m, "_chem", lambda: chem)
    monkeypatch.setattr(m, "_bucket", lambda p: "G" if p.pos == "G" else "D" if p.pos == "D" else "F")
    d.act(s, "pairs", {"a": "f10", "b": "f15"})
    with pytest.raises(ValueError):
        d.act(s, "pairs", {"a": "f10", "b": "f16"})          # one partner each
    with pytest.raises(ValueError):
        d.act(s, "pairs", {"a": "f11", "b": "d11"})          # forwards with forwards
    s.calendar_cursor = 104                                    # games on 100 and 102, so two days of practice
    d.tick(s)
    assert know == {("f10", "f15"): 2 * m.PAIR_GAIN}
    d.tick(s)
    assert know == {("f10", "f15"): 2 * m.PAIR_GAIN}          # the same day never counts twice
    d.act(s, "pairs", {"do": "stop", "a": "f10", "b": "f15"})
    assert d.desk(s, "pairs")["pairs"] == []


def test_the_shopping_list_only_shows_men_who_help_and_fit(s, monkeypatch):
    ce = d._ce()
    ce.get_team_cap_snapshot_full = lambda *a, **k: {"usable_cap_space_m": 5.0}
    ce._contract_cap_hit_m = lambda p: 20.0 if p.id == "g20" else 4.0
    ce._contract_years_remaining = lambda p: 2
    monkeypatch.setattr(m, "_bucket", lambda p: "G" if p.pos == "G" else "D" if p.pos == "D" else "F")
    monkeypatch.setattr(m, "_can_come", lambda s, p, t: p.id != "g30")
    monkeypatch.setattr(m, "_worth", lambda s, p, t: p.ovr)
    s.team_by_id[ME].roster[-2].ovr = 80.0                    # your starter is worse than all of theirs
    r = d.desk(s, "shop")
    assert r["spot"] == "G" and next(x for x in r["spots"] if x["key"] == "G")["rank"] == 32
    assert r["men"] and all(x["ovr"] >= 82 and x["fits"] for x in r["men"]) and not {"g20", "g30"} & {x["id"] for x in r["men"]}


def test_the_call_log_keeps_every_offer(s):
    offer = {ME: [{"type": "player", "id": "g20", "team": "2"}], "2": [{"type": "player", "id": "f10", "team": ME}, {"type": "pick", "year": 2027, "round": 2, "team": ME}]}
    m.note_offer(s, offer, {"accepted": False, "rejection_reasons": ["Blues: Package net value (-9.5) is too unfavorable"]})
    m.note_offer(s, offer, {"accepted": True})
    m.note_offer(s, offer, done=True)                          # the same offer, now signed: one line, not two
    r = d.desk(s, "calls")
    assert (r["made"], r["done"], r["no"]) == (2, 1, 1)
    assert r["rows"][0]["how"] == "done" and r["rows"][1]["why"] == "You asked for more than you gave."
    assert r["rows"][0]["give"][1] == "2027 2nd-round pick" and len(r["rows"][0]["get"]) == 1
    m.note_offer(s, {}, {"accepted": False})
    assert d.desk(s, "calls")["made"] == 2


def test_the_four_faces_of_the_club(s, monkeypatch):
    from services import legacy_hall

    rows = [{"player_id": f"p{i}", "name": f"P{i}", "position": "C", "value": 100 - i, "gp": 50} for i in range(9)]
    monkeypatch.setattr(legacy_hall, "ensure_legacy", lambda s: {"retired_numbers": {ME: {"9": {"player_id": "p8"}}}})
    monkeypatch.setattr(legacy_hall, "leaders", lambda s, stat, team_id, limit: {"rows": rows if stat == "pts" else []})
    monkeypatch.setattr("services.player_search.find_player_entry", lambda s, i: None)
    fans = []
    monkeypatch.setattr(d, "_fans", lambda s, by: fans.append(by))
    r = d.desk(s, "four")
    assert r["men"][0]["id"] == "p8" and r["men"][0]["hung"] and not r["locked"] and r["fans"] == []      # a retired number counts for more
    with pytest.raises(ValueError):
        d.act(s, "four", {"ids": ["p1", "p1", "p2", "p3"]})
    d.act(s, "four", {"ids": ["p8", "p0", "p1", "p7"]})
    r = d.desk(s, "four")
    assert r["locked"] and r["agree"] == 3 and fans == [2]
    with pytest.raises(ValueError):
        d.act(s, "four", {"ids": ["p8", "p0", "p1", "p2"]})


def test_two_players_side_by_side(s, monkeypatch):
    from services import player_card

    ce = d._ce()
    ce._contract_cap_hit_m, ce._contract_years_remaining = lambda p: 4.0, lambda p: 2
    monkeypatch.setattr(m, "_bucket", lambda p: "G" if p.pos == "G" else "D" if p.pos == "D" else "F")
    num = lambda pct, flat=False: {"key": "g", "label": "Goals", "as": "2", "value": pct / 10, "pct": pct, "flat": flat}  # noqa: E731
    monkeypatch.setattr(player_card, "card", lambda s, k: {"views": {"now": {"numbers": [num(90 if k == "f10" else 40), {**num(50 if k == "f10" else 60, True), "key": "x"}]}}})
    r = d.desk(s, "versus")
    assert r["a"]["id"] == "f10" and r["b"]["id"] != "f10" and r["at"][1] != ME
    assert r["wins"] == [1, 0] and r["of"] == 1 and len(r["rows"]) == 2      # a flat line is shown, never counted
    with pytest.raises(ValueError):
        d.act(s, "versus", {"a": "f10", "b": "g20"})
