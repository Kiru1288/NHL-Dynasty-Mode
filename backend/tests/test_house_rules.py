"""House rules: opinions come from character, and the room punishes a GM with two sets of rules."""
from types import SimpleNamespace as NS

import pytest

from services import house_rules as H


def man(i, age=26, ovr=80, **t):
    traits = {k: 0.5 for k in ("ego", "volatility", "coachability", "work_ethic", "leadership", "media_comfort", "introversion", "family_priority")}
    return NS(id=str(i), name=f"Man {i}", identity=NS(name=f"Man {i}", age=age), traits=NS(**{**traits, **t}), psych=NS(morale=0.7), ovr=lambda: ovr)


@pytest.fixture
def s():
    men = [man(i, ovr=95 - i) for i in range(20)]
    teams = {str(i): NS(team_id=str(i), roster=men if i == 1 else [man(100 + i)]) for i in range(1, 33)}
    return NS(user_team_id="1", team_by_id=teams, session_id="x", season_calendar_year=2026, calendar_cursor=40, phase="regular")


def case(s, pid, tier):
    H.state(s)["open"] = {"season": 2026, "day": 40, "pid": str(pid), "name": f"Man {pid}", "rule": "suits", "tier": tier, "text": ""}


def test_opinions_follow_character():
    assert H.view(man(1, ego=1.0, volatility=1.0, coachability=0.1, work_ethic=0.2), "curfew") == -1
    assert H.view(man(2, 33, ego=0.1, volatility=0.1, work_ethic=0.9, coachability=0.9), "curfew") == 1
    assert H.view(man(3, family_priority=1.0), "family") == 1


def test_every_club_has_its_own_rules(s):
    st = H.state(s)
    assert st["clubs"]["1"] == H.START and len({tuple(v) for v in st["clubs"].values()}) > 8
    assert all(1 <= len(v) <= 5 for v in st["clubs"].values())


def test_star_let_off_after_a_kid_sat_costs_the_room(s):
    case(s, 18, 1)
    assert H.act(s, {"do": "answer", "what": "sit"})["ok"]
    up = H.state(s)["respect"]
    assert up > 60 and s.team_by_id["1"].roster[18]._world_conduct_games_remaining == 1
    case(s, 0, 3)
    told = H.preview(H.state(s), "drop")
    before = s.team_by_id["1"].roster[15].psych.morale
    H.act(s, {"do": "answer", "what": "drop"})
    assert told["unfair"] and H.state(s)["respect"] == up + told["respect"] < up - 20
    assert s.team_by_id["1"].roster[15].psych.morale < before


def test_same_answer_for_everybody_is_fair(s):
    case(s, 18, 1)
    H.act(s, {"do": "answer", "what": "fine"})
    case(s, 0, 3)
    assert not H.preview(H.state(s), "fine")["unfair"]


def test_rules_stay_for_a_month_and_silence_means_a_fine(s):
    assert H.act(s, {"do": "set", "rules": ["beer", "nonsense"]})["ok"] and H.state(s)["clubs"]["1"] == ["beer"]
    assert not H.act(s, {"do": "set", "rules": []})["ok"]
    assert H.trouble(s, "1") > 1
    case(s, 3, 3)
    s.calendar_cursor = 46
    H.tick(s)
    assert H.state(s)["open"] is None and H.state(s)["log"][-1]["act"] == "fine" and H.state(s)["log"][-1]["coach"]
    s.calendar_cursor = 71
    assert H.act(s, {"do": "set", "rules": ["curfew"]})["ok"]


def test_free_agents_care(s):
    H.state(s)
    t = s.team_by_id["1"]
    hater = man(9, ego=1.0, volatility=1.0, coachability=0.0, work_ethic=0.1, leadership=0.1)
    assert H.ask_multiplier(hater, t) > 1 and "Hates" in H.pull(hater, t)[0]
