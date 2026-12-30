import sys
from pathlib import Path
from types import SimpleNamespace as NS
import random

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "SimEngine")]
from app.sim_engine.franchise import serialization as ser, special_teams_roles as roles, storyline_engine as stories
from services.contract_economy import _mind_extension_reluctance
from services.roster_moves import _record_move


def session():
    def player(pid, rating):
        return NS(id=pid, name=pid, position="C", overall=rating, archetype="two_way",
                  ratings={"def_stick_checking": rating, "off_finishing": rating}, psych=NS(morale=.55))
    team = NS(team_id="A", name="Alpha", roster=[player("star", 91), player("extra", 71)])
    return NS(team_by_id={"A": team}, user_team_id="A", season_calendar_year=2026,
              calendar_cursor=1, nhl_calendar=[{"iso": "2026-10-01"}]*10,
              universe_players={"star": {"player_id":"star", "player_name":"Star", "team_id":"A",
                                        "state":{"morale":55}, "personality":{"ambition":80}}},
              universe_promises=[], lines={name: {"lines":[{"id":k+"1","slots":{"C":"extra"}}]}
                                         for k,name in roles.KINDS.items()})


def game(s, day, pp=0, pk=0, other=120, club="A"):
    def line(pp, pk):
        data = dict(gp=1, g=1, sog=3, toi_sec=1050, pp_toi_sec=pp, pk_toi_sec=pk)
        return [club]+[data.get(k, 0) for k in ser.BOX_LINE_KEYS]
    return ser.store_compact_box_score(s, dict(game_id=str(day), home_id=club, away_id="Z", home_goals=2,
              calendar_iso=f"2026-10-{day:02}", home_ppo=int(bool(other)), away_ppo=int(bool(other))),
              {"star":line(pp,pk),"extra":line(other,other)})


def test_fairness_pressure_requests_recovery_and_no_duplicate():
    s = session()
    original = _mind_extension_reluctance(s,"star")
    game(s,1,other=0)
    assert s.universe_players["star"]["state"]["morale"] == 55
    for day in range(2,9):
        game(s,day)
    rec = roles.book(s)["star"]
    assert rec["roles"]["pp"]["passed_over"]
    assert roles.request_for(s,"star") in ("pp","pk")
    assert roles.pressure(s,"star") > 0
    assert _mind_extension_reluctance(s,"star") > original
    for key, name in roles.KINDS.items():
        m = stories._u_make_extended_interaction(s,"A","request_"+key+"_time","star","",random.Random(1),95)
        assert ("first power play" if key == "pp" else "first penalty kill") in m["title"]
        assert m["choices"][1]["outcome"]["promise"]["type"] == name+"_opportunity"
    before = s.universe_players["star"]["state"]["morale"]
    game(s,8)
    assert s.universe_players["star"]["state"]["morale"] == before < 55
    for day in range(9,14):
        game(s,day,pp=120,pk=0)
    assert rec["roles"]["pp"]["satisfaction"] > rec["roles"]["pk"]["satisfaction"]
    assert roles.request_for(s,"star") == "pk"


def test_promises_use_played_seconds_and_unit():
    s = session()
    promise = stories.create_universe_promise(s,dict(type="penalty_kill_opportunity",player_id="star",due_games=5,target_unit=1))
    game(s,1,pk=90)
    assert promise["progress"] == 0
    s.lines["penalty_kill"]["lines"][0]["slots"]["C"]="star"
    game(s,2,other=0)
    assert promise["games_remaining"] == 4
    game(s,3,pk=15)
    assert promise["progress"] == 0
    game(s,4,pk=70)
    assert promise["progress"] == 1 and promise["games_remaining"] == 0


def test_second_unit_requests_and_persistence():
    import pickle
    s = session()
    p = s.team_by_id["A"].roster[0]
    p.overall = 77
    p.ratings = {}
    p.archetype = "balanced"
    for day in range(1, 6):
        game(s,day)
    s = pickle.loads(pickle.dumps(s))
    for k in roles.KINDS:
        assert roles.book(s)["star"]["roles"][k]["expected"] == 2
        m = stories._u_make_extended_interaction(s,"A","request_"+k+"_time","star","",random.Random(1),95)
        assert ("second power play" if k == "pp" else "second penalty kill") in m["title"]
    s.universe_players["star"]["team_id"] = "B"
    assert not roles.pressure(s,"star")


def test_club_history():
    s = session()
    game(s,1)
    game(s,2,club="B")
    _record_move(s,"star","recall",{"moved":"nhl"})
    s.league = NS(trade_history=[dict(trade_id="t",moved_players=[dict(player_id="star",source_team_id="A",acquiring_team_id="B")])])
    report = ser.get_player_game_log_payload(s,"star")["record"]
    assert [(r["team_id"],r["g"]) for r in report["team_splits"]]==[("A",1),("B",1)]
    assert report["trade_history"][0]["from"] == "Alpha"
    assert report["roster_history"][0]["action"]=="recall"
    assert len(report["morale_history"])==1

