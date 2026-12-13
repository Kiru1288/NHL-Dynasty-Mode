"""A transcendent is not a 99. The caps that flatten stars do not apply to him."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "SimEngine"))

from app.sim_engine.progression.transcendent_gravity import (  # noqa: E402
    ASSIST_WEIGHT,
    FEAR_MORALE,
    FINISH_MULT,
    HART_BONUS,
    LINEMATE_GROWTH,
    LINDSAY_BONUS,
    PLAYOFF_OFFENSE,
    PLAYOFF_SUPPRESS,
    ROOM_MORALE,
    SHOT_WEIGHT,
    TEAM_OFFENSE,
    TEAM_SUPPRESS,
    TRADE_PREMIUM,
    assist_weight,
    aura_morale_delta,
    award_bonus,
    deploy_value,
    finish_mult,
    fresh_milestones,
    game_goal_factors,
    is_transcendent,
    line_attempt,
    linemate_growth,
    shot_weight,
    stamp_linemates,
)


def test_a_99_is_ordinary_and_the_myth_is_not():
    star = SimpleNamespace(is_transcendent=False, pipeline_tier="franchise")
    myth = SimpleNamespace(is_transcendent=True)
    assert is_transcendent(star) is False
    assert is_transcendent(myth) is True
    assert shot_weight(star) == 1.0
    assert shot_weight(myth) == SHOT_WEIGHT > 1.5
    assert finish_mult(myth) == FINISH_MULT > 1.1
    assert assist_weight(myth) == ASSIST_WEIGHT > 1.5
    assert line_attempt([star, myth]) > 1.0
    home, away = game_goal_factors(True, False)
    assert home == TEAM_OFFENSE
    assert away == TEAM_SUPPRESS
    assert home > 1.2
    assert away < 0.9
    # Both sides carrying one does not hand either club a free blowout.
    both_home, both_away = game_goal_factors(True, True)
    assert abs(both_home - both_away) < 1e-9
    assert TRADE_PREMIUM > 1.5
    playoff_home, playoff_away = game_goal_factors(True, False, playoff=True)
    assert playoff_home == PLAYOFF_OFFENSE > TEAM_OFFENSE
    assert playoff_away == PLAYOFF_SUPPRESS < TEAM_SUPPRESS


def test_awards_only_move_for_a_real_season():
    quiet = {"is_transcendent": True, "gp": 12, "g": 8, "pts": 14}
    historic = {"is_transcendent": True, "gp": 80, "g": 62, "pts": 148}
    ordinary = {"gp": 82, "g": 55, "pts": 130}
    assert award_bonus(quiet, kind="hart") == 0.0
    assert award_bonus(ordinary, kind="hart") == 0.0
    assert award_bonus(historic, kind="hart") == HART_BONUS
    assert award_bonus(historic, kind="lindsay") == LINDSAY_BONUS
    assert award_bonus({"is_transcendent": True, "gp": 70, "pts": 48, "g": 12}, kind="norris") > 0
    assert award_bonus({"is_transcendent": True, "gp": 16, "pts": 10, "g": 4}, kind="smythe") == 0.0
    assert award_bonus({"is_transcendent": True, "gp": 22, "pts": 28, "g": 12}, kind="smythe") > 20


def test_he_is_deployed_first_and_his_linemates_grow():
    myth = SimpleNamespace(is_transcendent=True)
    winger = SimpleNamespace(is_transcendent=False)
    centre = SimpleNamespace(is_transcendent=False)
    assert deploy_value(myth, 99) >= 129
    assert deploy_value(winger, 90) == 90
    stamp_linemates((winger, myth, centre))
    assert getattr(winger, "_transcendent_linemate") is True
    assert getattr(centre, "_transcendent_linemate") is True
    assert not getattr(myth, "_transcendent_linemate", False)
    assert linemate_growth(winger, games=19) == 0.0
    assert linemate_growth(winger, games=40) == LINEMATE_GROWTH
    assert linemate_growth(myth, games=80) == 0.0


def test_the_room_and_the_record_book():
    myth = SimpleNamespace(is_transcendent=True)
    mate = SimpleNamespace(is_transcendent=False)
    other = SimpleNamespace(is_transcendent=False)
    assert aura_morale_delta(mate, team_has=True, opponent_has=False, team_won=True, on_his_line=True) == ROOM_MORALE
    assert aura_morale_delta(mate, team_has=True, opponent_has=False, team_won=True, on_his_line=False) == 0.0
    assert aura_morale_delta(other, team_has=False, opponent_has=True, team_won=False) == FEAR_MORALE
    assert aura_morale_delta(myth, team_has=True, opponent_has=False, team_won=False) > 0
    first = fresh_milestones("p1", 70, 140, [])
    labels = [label for _key, label in first]
    assert "50 goals" in labels and "70 goals" in labels and "100 points" in labels
    again = fresh_milestones("p1", 70, 140, [key for key, _label in first])
    assert again == []


def test_his_ask_is_the_max_and_other_stars_move():
    from services.contract_economy import compute_market_value

    kid = SimpleNamespace(ovr=99, age=19, is_transcendent=False, identity=SimpleNamespace(age=19, position="C"))
    myth = SimpleNamespace(ovr=99, age=19, is_transcendent=True, identity=SimpleNamespace(age=19, position="C"))
    star = SimpleNamespace(ovr=90, age=28, identity=SimpleNamespace(age=28, position="C"))
    quiet_league = SimpleNamespace(teams=[SimpleNamespace(roster=[star])], season_year=2026)
    loud_league = SimpleNamespace(teams=[SimpleNamespace(roster=[star, myth])], season_year=2026)
    kid_val = compute_market_value(kid)
    myth_val = compute_market_value(myth)
    assert myth_val >= 20.0
    assert kid_val < myth_val - 4.0
    assert compute_market_value(star, loud_league) > compute_market_value(star, quiet_league) * 1.04
