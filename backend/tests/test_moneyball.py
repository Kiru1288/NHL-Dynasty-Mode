"""Moneyball: the GM's own stat, its honest test, and the bargains it finds."""
import random
from types import SimpleNamespace as NS

import pytest

from services import moneyball as m


def _row(i, good, gp=60, d=False):
    """A man whose worth shows in the chances his line controls, while his points are mostly luck."""
    r = random.Random(i)
    return {"position": "D" if d else "C", "gp": gp, "g": r.randint(3, 30), "a": 20, "pts": r.randint(10, 60), "sog": 120, "pim": 20, "hit": r.randint(10, 200), "blk": 30, "toi_sec": gp * 1000,
            "ppg": 2, "ppa": 3, "cf": 1000 + 200 * good, "ca": 1000 - 200 * good, "xgf": 50 + 15 * good, "xga": 50 - 15 * good, "ixg": 10, "xa": 8, "gf_on": 50 + 14 * good, "ga_on": 50 - 14 * good, "primary_assists": 10}


@pytest.fixture
def s(monkeypatch):
    rng = random.Random(3)
    good = {f"p{i}": rng.uniform(-1, 1) for i in range(330)}
    x = NS(user_team_id="1", season_calendar_year=2028, phase="regular", standings=NS(records={"1": NS(gp=60)}), team_by_id={}, good=good,
           player_season_stats={k: _row(i, g, d=i % 3 == 0) for i, (k, g) in enumerate(good.items())})
    monkeypatch.setattr(m, "_limit", lambda s: (5, 3))
    return x


def test_the_test_rewards_what_wins_and_not_hits(s):
    m.close_season(s, 2027)
    live = m._live(s)
    control, hits = m._test(s, {"tilt": 5}, live), m._test(s, {"hits": 5}, live)
    assert control["better"] and control["mine"] > 58 > hits["mine"]
    assert control["when"] == "last season"


def test_half_a_season_is_enough(s):
    assert m._test(s, {"tilt": 5}, m._live(s)) is None
    m.tick(s)
    first = {k: dict(v) for k, v in s.moneyball["half"]["lines"].items()}
    for r in s.player_season_stats.values():
        for k in ("gp", "toi_sec", "gf_on", "ga_on"):
            r[k] = int(r[k] * 1.4)
    m.tick(s)                                             # the copy is taken once
    assert s.moneyball["half"]["lines"] == first
    t = m._test(s, {"tilt": 5}, m._live(s))
    assert t["when"] == "the first half of this season" and t["better"]


def test_only_two_seasons_are_kept(s):
    for y in (2025, 2026, 2027):
        m.close_season(s, y)
    assert sorted(m.state(s)["book"]) == ["2026", "2027"]


def test_forwards_and_defenders_are_compared_with_their_own(s):
    sc = m._score(m._live(s), {"blocks": 1, "tilt": 1})
    d = [v for i, (k, v) in enumerate(sc.items()) if m._live(s)[k]["d"]]
    assert 47 < sum(d) / len(d) < 53 and 1 <= min(sc.values()) <= max(sc.values()) <= 99


def test_the_room_limits_the_mix(s):
    with pytest.raises(ValueError):
        m.act(s, {"mix": {k: 1 for k in list(m.STATS)[:6]}})
    with pytest.raises(ValueError):
        m.act(s, {"mix": {}})
    m.act(s, {"mix": {"tilt": 9, "nonsense": 4}, "name": "x" * 60})
    assert s.moneyball["mix"] == {"tilt": 5} and len(s.moneyball["name"]) == 22
