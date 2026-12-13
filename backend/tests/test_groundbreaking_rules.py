"""A few times a decade the Board can vote on a rule that rewrites the league."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "SimEngine"))

from app.sim_engine.league.game_rules import rules_for
from services.league_governance import (
    EFFECT_SPECS,
    GROUNDBREAKING_CHANCE,
    _draw_rules,
    compute_modifiers,
)
from services.league_rule_catalog import RULES
from services.league_rule_groundbreaking import GROUNDBREAKING


def _session(year: int) -> SimpleNamespace:
    return SimpleNamespace(
        season_calendar_year=year,
        league_governance={"rulebook": {}, "proposed_log": {}, "spent_rules": []},
        sim=None,
    )


def test_there_are_twenty_five_and_they_are_not_in_the_routine_catalog():
    assert len(GROUNDBREAKING) == 25
    ids = [r["id"] for r in GROUNDBREAKING]
    assert len(set(ids)) == 25
    routine = {r["id"] for r in RULES}
    assert routine.isdisjoint(ids)
    for rule in GROUNDBREAKING:
        assert rule["groundbreaking"] is True
        assert rule["effects"]
        for key in rule["effects"]:
            assert key in EFFECT_SPECS


def test_a_passed_groundbreaking_rule_changes_the_game():
    by_id = {r["id"]: r for r in GROUNDBREAKING}
    mods = compute_modifiers({"rulebook": {
        "GB01": {"season": 2030, "effects": by_id["GB01"]["effects"]},
        "GB06": {"season": 2030, "effects": by_id["GB06"]["effects"]},
    }})
    played = rules_for(SimpleNamespace(governance_modifiers=mods))
    assert played["pts_otl"] == 0
    assert played["pts_reg_win"] == 2
    assert played["scoring_mult"] > 1.3

    tied = compute_modifiers({"rulebook": {
        "GB03": {"season": 2031, "effects": by_id["GB03"]["effects"]},
    }})
    overtime = rules_for(SimpleNamespace(governance_modifiers=tied))
    assert overtime["ties_allowed"] is True
    assert overtime["ot_minutes"] == 10
    assert overtime["pts_tie"] == 1

    money = compute_modifiers({"rulebook": {
        "GB13": {"season": 2030, "effects": by_id["GB13"]["effects"]},
        "GB21": {"season": 2030, "effects": by_id["GB21"]["effects"]},
    }})
    assert money["cap_growth"] == 2.2
    assert "cap_adjust_m" not in money
    assert money["trade_volume"] > 100


def test_most_meetings_stay_routine():
    hits = 0
    years = range(2026, 2226)
    for year in years:
        picked = _draw_rules(_session(year), 5)
        gb = [r for r in picked if r.get("groundbreaking")]
        assert len(picked) == 5
        assert len(gb) <= 1
        hits += int(bool(gb))
    rate = hits / len(list(years))
    assert abs(rate - GROUNDBREAKING_CHANCE) < 0.08
