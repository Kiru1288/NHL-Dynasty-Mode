"""Your people, the college race and "Was I right?": the rules that must not break."""
from types import SimpleNamespace as NS

import pytest

from services import college_race as cr
from services import contract_economy as ce
from services import front_office as fo
from services import gm_powers
from services import hindsight as hs


def _p(pid, ovr=80.0, age=27, pos="C", pot=85.0):
    return NS(id=pid, name=pid, ovr=ovr, age=age, pos=pos, potential=pot, psych=NS(morale=0.6), contract=None)


@pytest.fixture
def s(monkeypatch):
    for k, f in {"_player_ovr": lambda p: p.ovr, "_player_age": lambda p, *a: p.age, "_player_name": lambda p: p.name, "_player_pos": lambda p: p.pos, "_position_bucket": lambda p: p.pos,
                 "_team_abbrev": lambda t: t.name, "is_elc_eligible": lambda p: True, "validate_contract_slots": lambda t, l, **k: {"ok": True, "contract_slots_used": 40, "contract_slots_limit": 50}}.items():
        monkeypatch.setattr(ce, k, f)
    pops = []
    for m in (fo, cr):
        monkeypatch.setattr(m, "_popup", lambda x, key, *a, **k: pops.append((key, a[0])))
    teams = {str(i): NS(team_id=str(i), name=f"T{i}", roster=[_p(f"{i}-{n}", 74 + (n * 3 + i) % 16, 20 + (n * 7 + i) % 17, "CDG"[n % 3]) for n in range(20)], ahl_roster=[_p(f"{i}-a{n}", 65 + n, 20) for n in range(5)],
                        injured_reserve=[], echl_roster=[], prospect_pool=[]) for i in range(1, 9)}
    college = {"league_code": "NCAA", "teams": [{"name": "State", "players": [_p(f"c{i}", 72 - i, 21) for i in range(8)]}]}
    monkeypatch.setattr(gm_powers, "_standing_rows", lambda x: {t: {"gp": 40, "points": 30 + int(t) * 5, "pct": int(t) / 9} for t in teams})
    x = NS(session_id="t", season_calendar_year=2027, calendar_cursor=5, phase="regular", user_team_id="1", team_by_id=teams, player_season_stats={}, pops=pops,
           sim=NS(league=NS(teams=list(teams.values()), development_leagues=[college], free_agents=[], trade_history=[])),
           building={"clubs": {"1": {"fund": 3.0}}})
    from services import club_building

    monkeypatch.setattr(club_building, "ensure", lambda q: q.building)
    return x


def _run(s, a, b):
    for d in range(a, b):
        s.calendar_cursor = d
        fo.tick(s)


def test_growth_calls_are_judged_next_season(s):
    _run(s, 5, 120)
    calls = [c for c in s.front_office["calls"] if c["kind"] == "growth"]
    assert calls and all(c["right"] is None for c in calls)
    for t in s.team_by_id.values():
        for p in t.roster + t.ahl_roster:
            p.ovr += 2
    s.season_calendar_year, s.calendar_cursor = 2028, 0
    fo.tick(s)
    for c in s.front_office["calls"]:
        if c["kind"] == "growth":
            assert c["right"] is (c["way"] == "up")
    st = s.front_office["staff"]
    assert sum(x["right"] + x["wrong"] for x in st.values()) == len(calls)


def test_a_backed_call_moves_the_owner_and_hiring_costs_money(s, monkeypatch):
    from services import gm_career

    moved = []
    monkeypatch.setattr(gm_career, "ensure", lambda q: {})
    monkeypatch.setattr(gm_career, "_move", lambda st, d, text, q: moved.append(d))
    _run(s, 5, 20)
    c = s.front_office["calls"][0]
    assert fo.act(s, {"do": "back", "id": c["id"]})["ok"] and not fo.act(s, {"do": "back", "id": c["id"]})["ok"]
    s.season_calendar_year, s.calendar_cursor = 2028, 0
    fo.tick(s)
    assert len(moved) == 1
    row = fo.payload(s)["people"][0]
    assert "sharp" not in row and all("sharp" not in y for y in row["pool"])           # how good they are stays hidden
    assert fo.act(s, {"do": "hire", "role": row["role"], "name": row["pool"][0]["name"]})["ok"]
    assert s.building["clubs"]["1"]["fund"] == 2.5 and s.front_office["staff"][row["role"]]["name"] == row["pool"][0]["name"]
    assert not fo.act(s, {"do": "hire", "role": row["role"], "name": row["pool"][1]["name"]})["ok"]


def _race(s, monkeypatch, signed):
    monkeypatch.setattr(cr, "_sign", lambda q, p, t: signed.append((p.id, t.team_id)) or True)
    s.calendar_cursor = cr.OPENS
    cr.tick(s)
    return s.college_race


def test_the_right_pitch_wins_him_and_calls_run_out(s, monkeypatch):
    signed = []
    st = _race(s, monkeypatch, signed)
    assert len(st["men"]) == cr.MEN
    m = st["men"][0]
    before = m["bars"]["1"]
    m["wants"] = ["play", "grow", "win"]
    assert cr.act(s, {"do": "play", "player_id": m["id"]})["ok"] and m["bars"]["1"] == before + 29
    at = m["bars"]["1"]
    cr.act(s, {"do": "win", "player_id": m["id"]})
    assert m["bars"]["1"] < at                                                    # the thing he hates
    for x in st["men"][1:]:
        for k in cr.WISHES:
            cr.act(s, {"do": k, "player_id": x["id"]})
    assert st["calls"] == 0 and not cr.act(s, {"do": "ask", "player_id": m["id"]})["ok"]
    m["bars"]["1"] = 500
    for d in range(cr.OPENS + 1, cr.OPENS + cr.DAYS + 1):
        s.calendar_cursor = d
        cr.tick(s)
    assert st["status"] == "done" and (m["id"], "1") in signed and len(signed) == cr.MEN
    assert cr.payload(s)["men"][0]["mine"] and st["promise"][0]["name"] == m["name"]


def test_a_broken_promise_hurts(s, monkeypatch):
    signed = []
    st = _race(s, monkeypatch, signed)
    p = s.sim.league.development_leagues[0]["teams"][0]["players"][0]
    s.team_by_id["1"].ahl_roster.append(p)
    st.update(status="done", promise=[{"id": p.id, "name": p.name, "gp": 0}])
    s.phase = "playoff_ready"
    cr.tick(s)
    assert st["promise"] is None and p.psych.morale < 0.4 and any(k.startswith("broken") for k, _ in s.pops)


def test_a_refused_trade_is_judged_by_what_came_next(s):
    def offer(status):
        return {"offer_id": "x", "partner_team_id": "2", "status": status, "user_gives": [{"type": "player", "id": "1-0", "name": "1-0", "ovr": 80}], "user_gets": [{"type": "player", "id": "2-0", "name": "2-0", "ovr": 80}]}

    s.cpu_inbound_trade_offers = [offer("open")]
    hs.tick(s)
    s.cpu_inbound_trade_offers = [offer("declined")]
    hs.tick(s)
    assert [x["kind"] for x in s.hindsight["items"]] == ["refused"]
    assert hs.payload(s)["items"][0]["verdict"] == "soon"
    s.player_season_stats = {"2-0": {"gp": 70, "g": 40, "a": 50, "team_id": "2"}, "1-0": {"gp": 70, "g": 3, "a": 5, "team_id": "1"}}
    s.calendar_cursor = 100
    got = hs.payload(s)
    assert got["items"][0]["verdict"] == "wrong" and got["wrong"] == 1


def test_an_accepted_offer_is_not_a_refusal(s):
    o = {"offer_id": "x", "partner_team_id": "2", "status": "open", "user_gives": [{"type": "player", "id": "1-0", "ovr": 90}], "user_gets": [{"type": "player", "id": "2-0", "ovr": 90}]}
    s.cpu_inbound_trade_offers = [o]
    hs.tick(s)
    a, b = s.team_by_id["1"], s.team_by_id["2"]
    a.roster[0], b.roster[0] = b.roster[0], a.roster[0]
    s.cpu_inbound_trade_offers = []
    s.sim.league.trade_history.append({"participating_teams": ["1", "2"], "moved_players": [
        {"asset_type": "player", "asset_id": "1-0", "player_name": "1-0", "source_team_id": "1", "acquiring_team_id": "2", "ovr": 90},
        {"asset_type": "player", "asset_id": "2-0", "player_name": "2-0", "source_team_id": "2", "acquiring_team_id": "1", "ovr": 90}]})
    hs.tick(s)
    assert [x["kind"] for x in s.hindsight["items"]] == ["trade"]
