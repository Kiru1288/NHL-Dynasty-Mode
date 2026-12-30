"""Three stars: goals decide it, and the club that won always has one."""
from types import SimpleNamespace as NS

from services import live_analytics as la


def _game(rows, gf, nets=()):
    a = object.__new__(la.LiveAnalytics)
    a.players, a.goalies = {}, {}
    blank = dict(g=0, a1=0, a2=0, sog=2, att=3, cf=10, ca=10, xgf=0, xga=0, gf=0, ga=0, blocks=0, fo_w=0, fo_l=0)
    for pid, side, kw in rows:
        a.players[pid] = {**blank, **kw}
    for gid, side, sa, ga in nets:
        a.goalies[gid] = {"side": side, "sa": sa, "ga": ga, "xga": ga}
    a.team = {s: {"gf": gf[s]} for s in ("home", "away")}
    side = {p: s for p, s, _k in rows}
    a.loop = NS(book=NS(side=side, pos=lambda p: "G" if p.startswith("net") else "C", name=lambda p: p, number=lambda p: 9), headshot_fields=lambda p: {})
    return [x["player_id"] for x in a.stars()]


def test_two_goals_beat_two_assists_and_a_pile_of_shots():
    rows = [("scorer", "away", {"g": 2, "cf": 8, "ca": 28}), ("busy", "home", {"a1": 2, "cf": 34, "ca": 6, "sog": 5}),
            ("busy2", "home", {"a1": 2, "cf": 34, "ca": 8}), ("one", "home", {"g": 1, "cf": 33, "ca": 7})]
    out = _game(rows, {"home": 4, "away": 6})
    assert out[0] == "scorer"


def test_the_winner_always_gets_a_star():
    rows = [(f"h{i}", "home", {"g": 2, "a1": 1}) for i in range(3)] + [(f"a{i}", "away", {"g": 1}) for i in range(7)]
    out = _game(rows, {"home": 6, "away": 7})
    assert out[2].startswith("a") and out[0].startswith("h")


def test_a_big_shutout_is_first_star():
    out = _game([("x", "home", {"g": 1, "a1": 1}), ("y", "away", {})], {"home": 2, "away": 0}, nets=[("net", "home", 38, 0), ("net2", "away", 20, 2)])
    assert out[0] == "net"
