"""Your own plays: possible skating, honest odds, learned over games, read by the others, and run on the ice."""
from types import SimpleNamespace as NS

import pytest

from services import own_plays as o


def draw(rows):
    p = {r: list(v) for r, v in o.START["pos"].items()}
    out = []
    for who, k in rows:
        p = {**p, **k}
        out.append({"who": who, "pos": {a: list(b) for a, b in p.items()}})
    return out


GOOD = draw([("LD", {"LW": [144, 14], "C": [179, 53], "LD": [152, 36], "RD": [140, 37]}), ("LW", {"LW": [168, 20], "C": [189, 32], "RW": [149, 60], "LD": [142, 31], "RD": [140, 44]}),
             ("RW", {"LW": [153, 15], "C": [176, 26], "RW": [172, 52], "LD": [140, 28], "RD": [140, 58]})])
BAD = draw([("LD", {}), ("LD", {})])


@pytest.fixture
def s():
    return NS(user_team_id="1", standings=NS(records={"1": NS(gp=10)}))


def _play(s, n):
    for _ in range(n):
        s.standings.records["1"].gp += 1
        o.tick(s)


def test_nobody_flies_and_the_puck_is_always_somewhere():
    far = draw([("LD", {"LW": [130, 5]}), ("LW", {"LW": [190, 80]})])
    st = o.clean(far)
    a, b = st[0]["pos"]["LW"], st[1]["pos"]["LW"]
    assert ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= o.REACH + 0.2
    p = o.build(o.clean(GOOD))
    n = len(p["puck"])
    assert all(len(t) == n for t in [*p["home"].values(), *p["away"].values(), p["carrier"]])
    assert [e["type"] for e in p["events"]] == ["pass", "pass", "shot"] and p["carrier"][-1] is None
    for t in p["home"].values():
        assert max(((x - u) ** 2 + (y - v) ** 2) ** 0.5 for (x, y), (u, v) in zip(t, t[1:])) < 4.5
    for bad in ([], [GOOD[0]], [{"who": "X", "pos": {}}] * 2, [{"who": "C", "pos": {r: ["a", 1] for r in o.ROLES}}] * 2, [{"who": "C", "pos": {r: [float("nan"), 1] for r in o.ROLES}}] * 2):
        with pytest.raises(ValueError):
            o.clean(bad)


def test_moving_the_puck_beats_a_shot_through_five_men():
    g, b = (o.build(o.clean(x))["odds"]["all"] for x in (GOOD, BAD))
    assert g > 0.15 > 0.03 > b and o.worth(g) > 0.75 and o.worth(b) == 0 and o.tips(o.build(o.clean(BAD))["odds"])


def test_it_helps_once_learned_and_less_when_everybody_has_seen_it(s):
    o.act(s, {"do": "save", "name": "Royal", "steps": GOOD})
    assert o.edge(s, "1", "2") == 0
    _play(s, o.LEARN)
    first = o.edge(s, "1", "2")
    assert 0.03 < first <= o.FULL and o.edge(s, "2", "1") == -first and o.edge(s, "2", "3") == 0
    _play(s, 60)
    assert o.edge(s, "1", "2") < first * 0.5
    o.act(s, {"do": "rest", "id": "MY-1"})
    assert o.edge(s, "1", "2") == 0
    seen = s.own_plays["plays"][0]["seen"]
    _play(s, 10)
    assert s.own_plays["plays"][0]["seen"] < seen


def test_three_plays_with_names_of_their_own(s):
    with pytest.raises(ValueError):
        o.act(s, {"do": "save", "name": " ", "steps": GOOD})
    for n in "abc":
        o.act(s, {"do": "save", "name": n, "steps": GOOD})
    for n in ("d", "a"):
        with pytest.raises(ValueError):
            o.act(s, {"do": "save", "name": n, "steps": GOOD})
    o.act(s, {"do": "drop", "id": "MY-2"})
    o.act(s, {"do": "save", "name": "d", "steps": GOOD})
    assert [p["id"] for p in o.payload(s)["plays"]] == ["MY-1", "MY-3", "MY-4"]


def test_the_live_book_takes_it_for_your_side_only(s):
    from services.live_plays import Drawn

    o.act(s, {"do": "save", "name": "Royal", "steps": GOOD})
    assert o.for_live(s, {"home": "2", "away": "1"}) == ("away", [])          # still learning
    _play(s, o.LEARN)
    side, ps = o.for_live(s, {"home": "2", "away": "1"})
    d = Drawn(ps[0])
    assert side == "away" and d.with_puck and d.cat == "oz_trick" and d.end == d.n - 1
    assert o.for_live(s, {"home": "2", "away": "3"}) == (None, [])
    o.ran(s, "MY-1", True)
    assert o.payload(s)["plays"][0]["goals"] == 1
