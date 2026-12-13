"""League Operations payload contract tests (regular + preseason + slim)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.league_operations import (
    build_cap_forecast_series,
    build_league_operations_payload,
    calculate_escrow_progress,
    calculate_team_revenue,
    get_cached_league_operations_payload,
    slim_league_operations_for_state,
)


def _fake_team(tid: str, abbr: str, *, market: str = "medium"):
    return SimpleNamespace(
        team_id=tid,
        id=tid,
        abbreviation=abbr,
        abbrev=abbr,
        name=abbr,
        city=abbr,
        market_size=market,
        payroll_m=70.0,
        roster=[],
        ahl_roster=[],
        echl_roster=[],
        ownership=SimpleNamespace(patience=0.55),
        arena_quality=0.6,
    )


def _fake_session(*, phase: str = "regular", salary_cap_m: float = 88.0):
    teams = {
        "1": _fake_team("1", "TOR", market="large"),
        "5": _fake_team("5", "OTT", market="small"),
        "9": _fake_team("9", "CBJ", market="small"),
    }
    league = SimpleNamespace(
        salary_cap_m=salary_cap_m,
        salary_cap=salary_cap_m,
        economics=SimpleNamespace(salary_cap=salary_cap_m, cap_floor=65.0),
        season_year=2025,
        teams=list(teams.values()),
    )
    sim = SimpleNamespace(league=league)
    session = SimpleNamespace(
        user_team_id="5",
        season_calendar_year=2025,
        calendar_cursor=0,
        phase=phase,
        season_phase=phase,
        offseason_stage=None,
        sim=sim,
        team_by_id=teams,
        nhl_calendar=[{"segment": "preseason" if phase == "preseason" else "regular"}],
        market_revenue_history={},
        escrow_ledger={},
        _stats_revision=0,
        standings=None,
        fan_profiles={},
        trade_heat_by_team={},
    )
    return session


def test_payload_stamps_95_5_cap_when_league_stuck_at_88():
    session = _fake_session(phase="regular", salary_cap_m=88.0)
    ops = build_league_operations_payload(session)
    assert abs(float(ops["salary_cap"]) - 95.5) < 1e-6
    assert len(ops["cap_forecast"]) >= 3
    assert ops["cap_forecast"][0]["cap"] == pytest.approx(95.5, abs=0.05)
    assert ops["cba"]["display_only"] is True
    assert ops["cba"]["expiry_date"] == "2026-09-15"
    assert "teams" in ops and len(ops["teams"]) == 3
    assert all("id" in t and "abbreviation" in t for t in ops["teams"])
    assert all("relocation_risk" in t for t in ops["teams"])
    assert "watchlist" in ops["relocation"]


def test_preseason_team_rows_have_full_schema():
    session = _fake_session(phase="preseason", salary_cap_m=95.5)
    row = calculate_team_revenue(session, session.team_by_id["5"], "5", is_user=True)
    for key in (
        "id",
        "abbreviation",
        "team_id",
        "abbr",
        "relocation_risk",
        "relocation_risk_label",
        "revenue_yoy_delta",
        "revenue_yoy_direction",
        "market_pressure",
    ):
        assert key in row, key
    # Summer ticket books and older save histories are not annual comparisons.
    session.market_revenue_history["5"] = {"2024": 42.0}
    row2 = calculate_team_revenue(session, session.team_by_id["5"], "5", is_user=True)
    assert row2["revenue_yoy_delta"] is None
    assert row2["revenue_yoy_direction"] is None
    assert row2["revenue_prior_m"] is None


def test_escrow_ledger_persists_on_session():
    session = _fake_session()
    first = calculate_escrow_progress(5000.0, 0.7, session=session)
    second = calculate_escrow_progress(5100.0, 0.72, session=session)
    assert first["escrow_ledger_active"] is True
    assert "2025" in session.escrow_ledger
    assert second["escrow_collected"] > 0


def test_slim_payload_keeps_user_only_teams():
    session = _fake_session(salary_cap_m=95.5)
    full = build_league_operations_payload(session)
    slim = slim_league_operations_for_state(full)
    assert slim.get("_slim") is True
    assert len(slim.get("teams") or []) <= 1
    assert "cap_forecast" in slim or "salary_cap" in slim


def test_cap_forecast_series_sources():
    session = _fake_session(salary_cap_m=95.5)
    cap = {"salary_cap": 95.5, "projected_salary_cap": 105.25, "cap_projection_source": "board_adjusted"}
    series = build_cap_forecast_series(session, cap)
    assert series[0]["source"] == "current"
    assert series[1]["source"] == "board_adjusted"
    assert series[1]["cap"] == 105.25
    assert series[1]["label"] == "2026–27"
    assert series[2]["source"] == "announced"
    assert series[3]["source"] == "league_estimate"
    assert all("low" not in point and "high" not in point for point in series)


def test_annual_totals_and_loss_flags_use_the_same_post_sharing_rows(monkeypatch):
    from services import league_operations as ops_service

    session = _fake_session()
    profits = {"1": 55.0, "5": -0.5, "9": 0.0}
    original = ops_service.calculate_team_revenue

    def book(session, team, team_id, **kwargs):
        row = original(session, team, team_id, **kwargs)
        return {**row, "profit": profits[team_id], "revenue": 200 + int(team_id)}

    monkeypatch.setattr(ops_service, "calculate_team_revenue", book)
    ops = build_league_operations_payload(session)
    assert [t["id"] for t in ops["teams"]] == ["9", "5", "1"]
    assert [t["id"] for t in ops["teams"] if t["losing_money"]] == ["5"]
    assert ops["teams_count"] == 3
    assert ops["losing_teams_count"] == 1
    assert ops["league_revenue"] == 615
    assert ops["league_average_revenue"] == 205
    assert ops["league_profit"] == 54.5


def test_annual_history_uses_only_recorded_team_ids_and_represents_flat_as_zero():
    session = _fake_session()
    before = build_league_operations_payload(session)
    team = before["user_team"]
    assert team["revenue_yoy_delta"] is None
    session.league_governance["annual_revenue_history"] = {
        "2024": {"5": team["revenue"], "9": 1.0}
    }
    after = build_league_operations_payload(session)
    rows = {row["id"]: row for row in after["teams"]}
    assert rows["5"]["revenue_yoy_delta"] == 0
    assert rows["5"]["revenue_yoy_direction"] == "flat"
    assert rows["9"]["revenue_yoy_direction"] == "up"
    assert rows["1"]["revenue_prior_m"] is None


def test_financial_snapshot_refreshes_on_calendar_change():
    session = _fake_session()
    first = get_cached_league_operations_payload(session)
    assert get_cached_league_operations_payload(session) is first
    session.calendar_cursor += 1
    assert get_cached_league_operations_payload(session) is not first


def test_board_and_league_operations_share_post_transfer_risk():
    from services.league_governance import _team_rows
    from services.league_operations import _relocation_label, calculate_relocation_risk

    session = _fake_session()
    session.sim.league.governance_modifiers = {"revenue_share": 8.0}
    league_rows = {row["id"]: row for row in build_league_operations_payload(session)["teams"]}
    board_rows = _team_rows(session)
    for tid, row in league_rows.items():
        assert row["revenue"] == board_rows[tid]["revenue"]
        assert row["profit"] == board_rows[tid]["profit"]
        assert row["relocation_risk"] == board_rows[tid]["relocation_risk"]
        if "revenue_sharing_m" in row:
            expected_risk = calculate_relocation_risk(
                session.team_by_id[tid], row["revenue"], row["profit"], row["fan_sentiment"],
                row["win_pct"], row["market_tier_key"],
            )
            assert row["relocation_risk"] == pytest.approx(expected_risk, abs=0.001)
            assert row["relocation_risk_label"] == _relocation_label(expected_risk)
    assert league_rows["1"]["revenue_sharing_m"] < 0
    assert league_rows["5"]["revenue_sharing_m"] > 0


def test_bargaining_scores_are_bounded_and_use_the_current_term():
    from services.league_operations import _build_cba_block

    session = _fake_session()
    session.season_calendar_year = 2029
    cba = _build_cba_block(session, 0.95)
    assert cba["start_year"] == 2026
    assert cba["expiry_date"] == "2030-09-15"
    for issue in cba["potential_changes"]:
        assert 10 <= issue["owner_support"] <= 95
        assert 10 <= issue["player_support"] <= 95
    assert any(issue["owner_support"] + issue["player_support"] == 115 for issue in cba["potential_changes"])


def test_board_points_breakdown_matches_applied_rules():
    from services.league_governance import _on_ice_summary

    session = _fake_session()
    session.sim.league.governance_modifiers = {"pts_reg_win": 3, "ties_allowed": 1}
    assert _on_ice_summary(session)["points_breakdown"] == {
        "regulation_win": 3, "extra_time_win": 2, "extra_time_loss": 1, "regulation_loss": 0, "tie": 1,
    }


def test_board_effect_notes_follow_the_tone():
    from services.league_governance import _effect_tone

    assert _effect_tone("opex", 0.3) == ("con", "Higher operating costs eat profit")
    assert _effect_tone("opex", -0.3) == ("pro", "Cheaper to run a club")
    assert _effect_tone("injury_rate", -6.0) == ("pro", "Fewer injuries")
    assert _effect_tone("injury_rate", 6.0) == ("con", "More injuries")
    assert _effect_tone("rev_all", 2.0)[0] == "pro"


def test_live_market_tier_is_written_back_to_the_team():
    from types import SimpleNamespace

    from services.league_operations import _sync_team_market_size

    team = SimpleNamespace(market=SimpleNamespace(market_size="small"))
    _sync_team_market_size(team, "large")
    assert team.market.market_size == "large"


def test_fan_confidence_curves():
    from services.franchise_paths import ensure_simengine_path

    ensure_simengine_path()
    from services.contract_economy import fan_fa_interest_points
    from services.league_governance import fan_lobby_mult, fan_tier
    from app.sim_engine.league.game_rules import fan_home_ice_share

    assert fan_fa_interest_points(100) == 40.0
    assert fan_fa_interest_points(70) == 15.0
    assert fan_fa_interest_points(55) == 0.0
    assert fan_fa_interest_points(20) == -10.0
    assert fan_home_ice_share(95) == 0.25 and fan_home_ice_share(20) == -0.25
    assert fan_lobby_mult(90) == pytest.approx(1.2) and fan_lobby_mult(30) == pytest.approx(0.8)
    assert fan_tier(90) == "Electric" and fan_tier(30) == "Hostile"
