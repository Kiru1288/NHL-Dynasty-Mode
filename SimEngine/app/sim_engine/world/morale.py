# app/sim_engine/world/morale.py
"""Player morale on 0–100 scale; bridges psych.morale [0,1] and game effects."""

from __future__ import annotations

from typing import Any

KEY = "_world_morale_100"

# Healthy NHL room resting point. Midpoint-50 made every roster look "meh" and
# fought the season-reset / storyline baselines that also centered on 50.
BASE_MORALE_100 = 80.0
BASE_MORALE_01 = BASE_MORALE_100 / 100.0
# Soft ceiling: hot streaks still lift, but winners live in the high 70s–low 90s.
SOFT_CEILING_100 = 94.0


def sync_from_psych(player: Any) -> float:
    psych = getattr(player, "psych", None)
    if psych is not None and hasattr(psych, "morale"):
        m01 = float(psych.morale)
        setattr(player, KEY, max(0.0, min(100.0, m01 * 100.0)))
        return float(getattr(player, KEY))
    v = getattr(player, KEY, None)
    if v is None:
        setattr(player, KEY, float(BASE_MORALE_100))
    return float(getattr(player, KEY, BASE_MORALE_100))


def get_morale_100(player: Any) -> float:
    return sync_from_psych(player)


def push_to_psych(player: Any, value_100: float) -> None:
    setattr(player, KEY, max(0.0, min(100.0, float(value_100))))
    psych = getattr(player, "psych", None)
    if psych is not None and hasattr(psych, "morale"):
        psych.morale = max(0.0, min(1.0, float(value_100) / 100.0))


def performance_factor(player: Any) -> float:
    m = get_morale_100(player)
    # Base morale → 1.0; high → small lift; low → small hit.
    return max(0.982, min(1.018, 1.0 + 0.00032 * (m - BASE_MORALE_100)))


def development_penalty_factor(player: Any) -> float:
    """Sub-55 morale slightly hurts implicit growth hooks."""
    m = get_morale_100(player)
    if m >= 55.0:
        return 1.0
    return max(0.94, 0.98 - 0.001 * (55.0 - m))


def update_after_team_result(
    player: Any,
    team_won: bool,
    goal_diff_for_team: int,
    rng: Any,
    role_satisfaction_proxy: float = 0.5,
) -> None:
    m = get_morale_100(player)
    delta = 0.0
    if team_won:
        delta += 1.1 + 0.35 * max(0, min(4, goal_diff_for_team))
    else:
        delta -= 1.0 + 0.3 * max(0, min(4, -goal_diff_for_team))
    # Accepted his role in a GM meeting: depth minutes stop eating at him game to game.
    _pact_floor = getattr(player, "_role_accept_sat_floor", None)
    if _pact_floor is not None:
        try:
            role_satisfaction_proxy = max(float(role_satisfaction_proxy), float(_pact_floor) / 100.0)
        except (TypeError, ValueError):
            pass
    delta += (float(role_satisfaction_proxy) - 0.5) * 0.4
    delta *= 0.9 + 0.12 * rng.random()
    # On an open rebuild a loss is expected: players who bought in (mostly the kids getting
    # the minutes) feel it far less. The stability pass stamps _rebuild_acceptance daily.
    if delta < 0:
        try:
            delta *= 1.0 - 0.65 * max(0.0, min(0.95, float(getattr(player, "_rebuild_acceptance", 0.0) or 0.0)))
        except (TypeError, ValueError):
            pass
    # A respected captain (and his As) takes some of the sting out of a loss
    # (services/legacy_hall.apply_brand_week stamps the buffer weekly).
    if delta < 0:
        try:
            delta *= 1.0 - max(0.0, min(0.3, float(getattr(player, "_room_leader_buffer", 0.0) or 0.0)))
        except (TypeError, ValueError):
            pass
    # Diminishing returns around the healthy resting point: hot streaks lift a content
    # room less and less, and a slump weighs less on a player who is already down.
    if delta > 0:
        delta *= max(0.0, (SOFT_CEILING_100 - m) / 28.0) if m > (BASE_MORALE_100 - 8.0) else 1.0
    elif delta < 0:
        delta *= max(0.0, (m - 20.0) / 40.0) if m < (BASE_MORALE_100 - 5.0) else 1.0
    push_to_psych(player, m + delta * morale_swing())


def morale_swing() -> float:
    """Franchise Command "Mood Swings": 1 = normal, 0 = results never move morale."""
    try:
        from app.sim_engine.tuning.command_knobs import knob

        return max(0.0, min(4.0, float(knob("morale_volatility", 1.0))))
    except Exception:
        return 1.0


def team_avg_morale(team: Any) -> float:
    roster = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    if not roster:
        return float(BASE_MORALE_100)
    return sum(get_morale_100(p) for p in roster) / len(roster)


def team_morale_strength_factor(team: Any) -> float:
    avg = team_avg_morale(team)
    # Halved: morale follows results, so a steep slope fed winning streaks back into strength.
    return max(0.978, min(1.022, 1.0 + 0.00045 * (avg - BASE_MORALE_100)))


def is_flat_midpoint_morale(value_100: float) -> bool:
    """True when a value still looks like the old unset / season-reset midpoint of 50."""
    try:
        m = float(value_100)
    except (TypeError, ValueError):
        return False
    return 47.0 <= m <= 53.0


def heal_flat_baseline_morale(player: Any, *, jitter: float = 0.0) -> bool:
    """Lift players stuck on the old ~50 default up to the healthy resting point."""
    m = get_morale_100(player)
    if not is_flat_midpoint_morale(m):
        return False
    target = BASE_MORALE_100 + max(-4.0, min(4.0, float(jitter or 0.0)))
    push_to_psych(player, target)
    return True
