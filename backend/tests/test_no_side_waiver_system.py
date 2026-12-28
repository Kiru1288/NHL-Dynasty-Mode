"""Franchise mode has one waiver system; the engine's old one must not move CPU players."""
import random
from types import SimpleNamespace

from app.sim_engine.engine import SimEngine


def _p(name):
    return SimpleNamespace(id=name, name=name, identity=SimpleNamespace(name=name, position="C", age=25), ovr=lambda: 0.8)


def test_old_wire_is_emptied_back_to_the_club():
    lost, new = _p("Lost"), {"player_ref": _p("Wire"), "player_id": "Wire"}
    clubs = [SimpleNamespace(team_id=str(i), roster=[_p(f"{i}-{n}") for n in range(20)], ahl_roster=[], echl_roster=[]) for i in range(3)]
    league = SimpleNamespace(teams=clubs, free_agents=[], waiver_wire=[{"player": lost, "from_team": "2"}, new], _franchise_user_team_id="0")
    eng = SimpleNamespace(league=league, _standings_sync_team_metrics=lambda *a: None)
    eng._return_old_wire_players = lambda t: SimEngine._return_old_wire_players(eng, t)
    counters, news = {}, []
    SimEngine._daily_roster_maintenance(eng, random.Random(1), 5, None, clubs, news, counters)
    assert lost in clubs[2].roster and league.waiver_wire == [new]
    assert not news and not counters and len(clubs[1].roster) == 20
