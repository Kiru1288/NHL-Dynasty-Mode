"""Desperate offers come from a real hole, and the overpay is capped."""

from __future__ import annotations

from types import SimpleNamespace

from services.desperation import (
    CLEAR_BELOW_OVR,
    compose_reason,
    detect_desperation,
    needs_for_team,
    package_sane,
    player_fits_need,
    premium_pct,
    whole_round_upgrade_allowed,
)
from services.franchise_paths import ensure_simengine_path
from services.trade_finder import _pick_sweetener

ensure_simengine_path()


def _skater(pid, name, pos, ovr, *, games=0, ltir=False, cap=1.2, shoots="L"):
    p = SimpleNamespace(
        id=pid,
        name=name,
        retired=False,
        on_ltir=ltir,
        _world_injury_games_remaining=games,
        cap_hit_m=cap,
        aav_m=cap,
        contract={"cap_hit_m": cap, "aav_m": cap, "years_remaining": 3},
        identity=SimpleNamespace(name=name, position=pos, shoots=shoots, age=28),
    )
    p.ovr = lambda ovr=ovr: ovr
    return p


def _team(tid, roster, *, cap=4.0, name="Boston Bruins"):
    return SimpleNamespace(
        team_id=tid,
        id=tid,
        name=name,
        roster=roster,
        injured_reserve=[],
        prospect_pool=[],
        ahl_roster=[],
        cap_space_m=cap,
        rfa_rights=[],
    )


def _ctx(**over):
    ctx = {
        "day": 100,
        "days_left": 40,
        "in_playoff": {},
        "pts_back": {},
        "playoff_label": {},
        "slot_median": {},
        "standings_ok": True,
        "draft_live": False,
    }
    ctx.update(over)
    return ctx


def test_premium_never_clears_twenty_percent():
    assert premium_pct(0) == 0.04
    assert abs(premium_pct(1) - 0.20) < 1e-9
    assert premium_pct(2) == 0.20
    assert package_sane(120, 100, 1.0)
    assert not package_sane(130, 100, 1.0)


def test_november_pick_swap_is_not_justified():
    assert not whole_round_upgrade_allowed(
        cpu_round=1, user_round=2, cpu_slot=None, user_slot=None, severity=1.0,
    )


def test_draft_chart_allows_only_a_close_slot_jump():
    from app.sim_engine.trades.trade_value import slot_curve_value

    late_first = slot_curve_value(32)
    early_second = slot_curve_value(33)
    assert late_first <= early_second * 1.20 + 0.5
    assert whole_round_upgrade_allowed(
        cpu_round=1, user_round=2, cpu_slot=32, user_slot=33, severity=0.4,
    )
    assert not whole_round_upgrade_allowed(
        cpu_round=1, user_round=2, cpu_slot=12, user_slot=45, severity=1.0,
    )


def test_injury_hole_is_a_long_absence_and_a_real_drop():
    starter = _skater("g1", "Ullmark", "G", 88, games=20)
    backup = _skater("g2", "Swayman", "G", 80)
    team = _team("BOS", [starter, backup])
    needs = needs_for_team(team, SimpleNamespace(), _ctx())
    holes = [n for n in needs if n["kind"] == "INJURY_HOLE"]
    assert len(holes) == 1
    assert holes[0]["position"] == "G"
    assert "Ullmark" in holes[0]["reason_text"]
    assert holes[0]["lineup_gain"] >= 4

    short = _skater("g1", "Ullmark", "G", 88, games=4)
    assert not any(
        n["kind"] == "INJURY_HOLE"
        for n in needs_for_team(_team("BOS", [short, backup]), SimpleNamespace(), _ctx())
    )
    close = _skater("g2", "Swayman", "G", 86)
    assert not any(
        n["kind"] == "INJURY_HOLE"
        for n in needs_for_team(_team("BOS", [starter, close]), SimpleNamespace(), _ctx())
    )


def test_deadline_goalie_fits_and_the_sweetener_is_the_smallest():
    """Contender loses its starter at the deadline. A 1B goalie fits. A 3rd covers the premium. A 1st does not."""
    starter = _skater("g1", "Ullmark", "G", 88, ltir=True, games=20)
    backup = _skater("g2", "Backup", "G", 80)
    cpu = _team("BOS", [starter, backup])
    ctx = _ctx(
        days_left=9,
        in_playoff={"BOS": True},
        pts_back={"BOS": 1},
        slot_median={"G": 86, "C": 84, "W": 82, "LD": 83, "RD": 83},
    )
    needs = needs_for_team(cpu, SimpleNamespace(), ctx)
    hole = next(n for n in needs if n["kind"] == "INJURY_HOLE" and n["position"] == "G")
    user_g = _skater("ug", "Smith", "G", 86)
    user = _team("TOR", [user_g], name="Toronto Maple Leafs")
    fit = player_fits_need(hole, user_g, cpu, user)
    assert fit is not None and fit["lineup_gain"] >= CLEAR_BELOW_OVR
    reason = compose_reason(hole, extra=f"your Smith becomes their {fit['role']} (+{fit['lineup_gain']:.1f} lineup)")
    assert "Why" not in reason
    assert "Smith" in reason and "Ullmark" in reason
    assert "1 point out of a playoff spot" in reason or "playoff" in reason
    assert "9 day" in reason

    # Fair return sits under the goalie's value. Premium gap is about 15% of 50.
    received = 50.0
    fair = [{"id": "fair", "type": "player", "value": 44.0}]
    pool = [
        {"id": "first", "type": "pick", "value": 40.0, "round": 1, "name": "2027 1st"},
        {"id": "third", "type": "pick", "value": 8.0, "round": 3, "name": "2027 3rd"},
        {"id": "seventh", "type": "pick", "value": 2.0, "round": 7, "name": "2027 7th"},
    ]
    sweet = _pick_sweetener(
        fair, pool, received=received, severity=hole["severity"],
        untouchable=set(), top_prospects={"prospect"}, allow_first=False, acquired_round=None,
    )
    assert sweet is not None and sweet["id"] == "third"
    assert fair[0]["value"] + sweet["value"] <= received * (1.0 + premium_pct(hole["severity"])) + 0.5


def test_cap_crisis_pays_to_dump_a_depth_contract():
    stars = [_skater(f"f{i}", f"Star {i}", "C" if i < 2 else "LW", 90 - i, cap=8) for i in range(6)]
    depth = _skater("depth", "Plug", "LW", 76, cap=4.0)
    team = _team("BUF", stars + [depth], cap=-3.4, name="Buffalo Sabres")
    needs = needs_for_team(team, SimpleNamespace(), _ctx(days_left=12, in_playoff={"BUF": False}, pts_back={"BUF": 8}))
    caps = [n for n in needs if n["kind"] == "CAP_CRISIS"]
    assert len(caps) == 1
    assert "Over the cap by $3.4M" in caps[0]["reason_text"]
    assert any(row["id"] == "depth" and abs(row["cap_m"] - 4.0) < 0.05 for row in caps[0]["shed"])
    assert all(row["id"] != "f0" for row in caps[0]["shed"])

    relief = 10.0
    ceiling = relief * (1.0 + premium_pct(caps[0]["severity"]))
    pool = [
        {"id": "second", "type": "pick", "value": round(ceiling - 0.15, 2), "round": 2, "name": "2027 2nd"},
        {"id": "third", "type": "pick", "value": 6.0, "round": 3, "name": "2027 3rd"},
        {"id": "first", "type": "pick", "value": 36.0, "round": 1, "name": "2027 1st"},
    ]
    sweet = _pick_sweetener(
        [], pool, received=relief, severity=caps[0]["severity"], gap=relief,
        untouchable={"f0"}, top_prospects=set(), allow_first=False, acquired_round=None,
    )
    assert sweet is not None and sweet["id"] == "second"
    assert sweet["value"] <= relief * (1.0 + premium_pct(caps[0]["severity"])) + 0.5


def test_contender_gap_needs_the_deadline_and_a_real_slot_hole():
    goalie = _skater("g", "Average", "G", 78)
    skaters = [_skater(f"s{i}", f"Skater {i}", pos, 84) for i, pos in enumerate(("C", "C", "LW", "LW", "LW", "RW", "LD", "LD", "RD", "RD"))]
    team = _team("CAR", [goalie, *skaters])
    far = _ctx(days_left=80, in_playoff={"CAR": True}, pts_back={"CAR": 0}, slot_median={"G": 86})
    assert not any(n["kind"] == "CONTENDER_GAP" for n in needs_for_team(team, SimpleNamespace(), far))
    close = _ctx(days_left=12, in_playoff={"CAR": True}, pts_back={"CAR": 0}, slot_median={"G": 86, "C": 80, "W": 80, "LD": 80, "RD": 80})
    gaps = [n for n in needs_for_team(team, SimpleNamespace(), close) if n["kind"] == "CONTENDER_GAP"]
    assert len(gaps) == 1 and gaps[0]["position"] == "G"
    assert "playoff teams" in gaps[0]["reason_text"]
    assert "12 day" in gaps[0]["reason_text"]


def test_detect_desperation_reads_the_session_cache():
    starter = _skater("g1", "Ullmark", "G", 88, games=18)
    backup = _skater("g2", "Backup", "G", 79)
    team = _team("BOS", [starter, backup])
    session = SimpleNamespace(
        calendar_cursor=40,
        season_calendar_year=2026,
        user_team_id="TOR",
        standings=None,
        sim=SimpleNamespace(league=SimpleNamespace(teams=[team])),
        nhl_regular_season_last_index=186,
        draft_state={},
        draft_completed=True,
    )
    first = detect_desperation(team, session)
    assert any(n["kind"] == "INJURY_HOLE" for n in first)
    again = detect_desperation(team, session)
    assert [n["reason_text"] for n in again] == [n["reason_text"] for n in first]
