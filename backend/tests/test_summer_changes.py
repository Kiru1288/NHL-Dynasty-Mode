"""The June and July changes: kids on the open market, Europe's calendar, the depth chart, summer swings, draft grades."""
import datetime as dt
import random
from types import SimpleNamespace as NS

import pytest

from app.sim_engine.progression import season_swing as sw
from services import draft_grades as dg
from services import euro_leagues as eu
from services import lineup_integrity as li
from services import summer_kids as sk


def test_europe_is_open_on_market_day():
    s = NS(phase="offseason", offseason_stage="free_agency", season_calendar_year=2026)
    assert eu._today(s) == dt.date(2027, 6, 30)
    man = NS(_euro_club="x", _euro_contract={"years_left": 2, "out_clause": True})
    if eu._contract(man).get("out_clause"):
        assert eu.signability(s, man)[0]


def test_strong_and_weak_seasons_move_a_player():
    rng = random.Random(4)
    many = lambda *a: [sw.swing_points(*a, rng) for _ in range(400)]  # noqa: E731
    best, worst = list(sw.STEPS)[0], "bad"
    assert max(many(best, 24, 10.0)) > 0 and min(many(best, 24, 10.0)) >= 0
    assert max(many(best, 24, 1.0)) <= 1.0          # never past his potential
    assert min(many(worst, 25, 10.0)) < 0 and max(many(worst, 25, 10.0)) <= 0
    assert max(many(best, 34, 10.0)) == 0.0
    assert many("", 24, 10.0) == [0.0] * 400


def _row(team, slot, rank, pot, pos="C"):
    return {"team_id": team, "team_name": team, "overall_pick": slot, "prospect_id": f"{team}{slot}", "prospect_name": f"{team}{slot}", "position": pos,
            "final_rank": rank, "public_rank_at_pick": rank, "drafted_overall": pot - 15, "drafted_potential": pot, "risk": "low"}


def test_draft_grades_reward_the_better_class_and_show_the_swap():
    rows = [_row(f"T{i % 8}", i + 1, i + 1, 92 - i // 4) for i in range(32)]
    rows[0].update(drafted_potential=80, drafted_overall=65, final_rank=30, public_rank_at_pick=30)      # T0 reached at one
    rows[9].update(drafted_potential=97, final_rank=2, public_rank_at_pick=2)                            # T1 stole one at ten
    g = dg.DraftGrades(rows, {}, lambda r: False)
    assert g.rank["T1"] == 1 and g.rank["T0"] == 8 and g.score("T1") > g.score("T0") + 15
    assert g.pick(rows[9])["score"] > g.pick(rows[0])["score"]
    swaps = g.instead(rows[0])
    assert swaps and swaps[0]["change"] > 0 and all(x["team_id"] != "T0" for x in swaps)
    assert "you" not in g.pick(rows[9])["why"]


def test_a_free_agent_who_signs_again_gets_his_slot_back(monkeypatch):
    men = [NS(id=f"p{i}") for i in range(3)]
    s = NS(phase="offseason", _summer_slots=None)
    li._hold_summer_slots(s, [{"reason": "not_on_roster", "player_id": "p1", "group": "forwards", "unit_id": "L1", "slot": "C", "label": "x"},
                              {"reason": "injured", "player_id": "p2", "group": "forwards", "unit_id": "L1", "slot": "LW", "label": "x"}])
    assert list(s._summer_slots) == [li.canonical_id("p1")]
    s.phase = "regular"
    li._hold_summer_slots(s, [{"reason": "not_on_roster", "player_id": "p0", "group": "f", "unit_id": "a", "slot": "b", "label": "x"}])
    assert len(s._summer_slots) == 1
    assert li._return_summer_slots(s, {"a": 1}) == {"a": 1} and s._summer_slots == {}      # the season has started: forgotten
    assert men


@pytest.fixture
def market(monkeypatch):
    kid = NS(id="k1", name="Kid", position="C")
    L = NS(free_agents=[], teams=[])
    s = NS(sim=NS(league=L), season_calendar_year=2026, user_team_id="1", team_by_id={"1": NS()}, fa_market_day=0, timeline=[])
    monkeypatch.setattr(sk, "_undrafted", lambda _s: {"college": [(80.0, "Denver", kid)], "undrafted": []})
    monkeypatch.setattr(sk, "_offers", lambda _s: {"1": {}})
    return s, L, kid


def test_college_players_reach_the_market_once(market, monkeypatch):
    s, L, kid = market
    assert sk.open_market(s) == 1 and L.free_agents == [kid] and sk.is_kid(L, kid)
    assert sk.open_market(s) == 0 and len(L.free_agents) == 1
    monkeypatch.setattr(sk, "_fits", lambda *a: {"1": 0.1})
    assert sk.answer(s, kid)["yes"] is False and "said no" in sk.sign_user(s, "k1")["reason"]
    s.fa_market_day = sk.SETTLES_ON
    assert sk.answer(s, kid)["yes"] is True
