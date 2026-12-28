"""The arbitration hearing: a good case is worth money, a bad one costs, and he remembers what you said."""

from __future__ import annotations

import copy

import pytest

from services import arbitration_room as ar, contract_economy as ce
from services.franchise_sim import start_franchise


@pytest.fixture(scope="module")
def base():
    s = start_franchise(team_query="Boston Bruins", head_coach_name="X", coach_archetype="balanced", seed=31, warm_draft_cache=False)
    team = ar._team(s)
    p = max((p for p in team.roster if 22 <= ce._player_age(p) <= 26 and ce._position_bucket(p) != "G"), key=ce._player_ovr)
    s.player_season_stats = {str(p.id): {"gp": 60, "g": 6, "pts": 18, "plus_minus": -20, "sog": 80, "pim": 60, "ppa": 8}}
    p.age_at_signing, p.pro_seasons = 19, 5
    team.rfa_rights = [{"player_id": str(p.id), "name": p.identity.name, "qualified": True, "player_ref": p, "previous_aav_m": 1.0, "qualifying_offer_aav_m": 1.0}]
    team.roster = [q for q in team.roster if q is not p]
    assert ce.execute_arbitration_file(team, str(p.id), 0, league=s.sim.league)["ok"]
    return s, str(p.id)


@pytest.fixture()
def case(base):
    return copy.deepcopy(base)


def _best_and_worst(s, pid):
    c = ar._case(s, pid)
    comps = sorted(c["comps"], key=lambda x: (x["fit"] < 0.55, x["pay"]))
    pts = sorted(c["points"], key=lambda x: -x["s"])
    return ([x["id"] for x in comps[:2]], [x["key"] for x in pts[:2]]), ([x["id"] for x in comps[-2:]], [x["key"] for x in pts[-2:]])


def test_a_good_case_beats_a_bad_one_and_stays_between_the_numbers(case):
    s, pid = case
    good, bad = _best_and_worst(s, pid)
    a, b = ar.rule(s, pid, "fair", *good), ar.rule(s, pid, "low", *bad)
    assert a["award"] < b["award"]
    for r in (a, b):
        assert r["club"] <= r["award"] <= r["ask"]


def test_the_hearing_then_paying_him_puts_him_on_the_team(case):
    s, pid = case
    good, _ = _best_and_worst(s, pid)
    r = ar.act(s, {"do": "argue", "player_id": pid, "number": "fair", "comps": good[0], "points": ["games", "defence"]})
    award = r["result"]["award"]
    with pytest.raises(ValueError):
        ar.act(s, {"do": "argue", "player_id": pid, "number": "low"})
    assert ar.act(s, {"do": "pay", "player_id": pid})["done"]
    p = next(q for q in ar._team(s).roster if str(q.id) == pid)
    assert abs(float(ce.player_cap_hit_millions(p)) - award) < 0.01
    now = ar._season(s)
    assert ar.scar(p, now) == 6 and 0 < ar.scar(p, now + 1) < 6 and ar.scar(p, now + 3) == 0


def test_praise_leaves_no_scar_and_settling_skips_the_hearing(case):
    s, pid = case
    price = ar.payload(s, pid)["settle"]
    assert ar.act(s, {"do": "settle", "player_id": pid})["done"]
    p = next(q for q in ar._team(s).roster if str(q.id) == pid)
    assert abs(float(ce.player_cap_hit_millions(p)) - price) < 0.01 and ar.scar(p, ar._season(s)) == 0


def test_a_case_you_ignore_is_decided_by_the_end_of_summer(case):
    s, pid = case
    assert len(ar.close_open_cases(s)) == 1
    assert any(str(q.id) == pid for q in ar._team(s).roster) and not ar._team(s).rfa_rights
