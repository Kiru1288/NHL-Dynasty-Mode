# app/sim_engine/progression/development.py
"""
Young player growth based on potential, morale, games played, development rate, team role.
Under-24 get most growth; low ice time = slower development.

Career arc: phase from age (prospect → declining), yearly trend (hot / stable / declining).

Extended systems (franchise-friendly, all self-contained in this module):
  - career stage detection
  - NHL readiness scoring
  - development fit scoring
  - targeted attribute growth by position/playstyle
  - prime refinement (small polish for 25–31)
  - veteran decline profile metadata
  - structured development reports for UI
"""

from typing import Any, Dict, List, Optional, Tuple

import math
import random
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


# --- Career arc phases (age bands; assigned each year on player.career_phase) ---
PHASE_PROSPECT = "prospect"
PHASE_EMERGING = "emerging"
PHASE_PRIME = "prime"
PHASE_VETERAN = "veteran"
PHASE_DECLINING = "declining"

# --- Franchise career-stage labels (richer than career_phase) ---
STAGE_PROSPECT = "prospect"
STAGE_YOUNG_NHL = "young_nhl_player"
STAGE_EMERGING_CORE = "emerging_core"
STAGE_PRIME = "prime"
STAGE_VETERAN = "veteran"
STAGE_DECLINING = "declining"
STAGE_LATE_CAREER = "late_career"


# ---------------------------------------------------------------------------
# Safe helpers — never crash on partial player objects
# ---------------------------------------------------------------------------

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _get_player_position(player: Any) -> str:
    pos = getattr(player, "position", None)
    if pos is not None:
        v = getattr(pos, "value", None)
        if v is not None:
            return str(v).upper()
        return str(pos).upper()
    ident = getattr(player, "identity", None)
    if ident is not None:
        ip = getattr(ident, "position", None)
        if ip is not None:
            return str(getattr(ip, "value", ip)).upper()
    return str(getattr(player, "pos", "") or "F").upper()


def _is_goalie(player: Any) -> bool:
    return _get_player_position(player) in ("G", "GOALIE", "GOALTENDER")


def _is_defense(player: Any) -> bool:
    return _get_player_position(player) in ("D", "LD", "RD", "DEF", "DEFENSE")


def _get_player_age(player: Any) -> int:
    identity = getattr(player, "identity", None)
    if identity is not None and hasattr(identity, "age"):
        return _safe_int(identity.age, 26)
    return _safe_int(getattr(player, "age", 26), 26)


def _get_player_ovr(player: Any) -> float:
    try:
        from app.sim_engine.entities.player import player_current_ovr_01

        return float(player_current_ovr_01(player))
    except Exception:
        ovr_fn = getattr(player, "ovr", None)
        if callable(ovr_fn):
            try:
                from app.sim_engine.entities.player import normalize_rating

                return float(normalize_rating(ovr_fn()))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        from app.sim_engine.entities.player import normalize_rating

        return float(normalize_rating(getattr(player, "ovr", 0.5)))


def _get_player_ovr_0_100(player: Any) -> float:
    from app.sim_engine.entities.player import display_rating

    return float(display_rating(_get_player_ovr(player)))


def _get_player_potential(player: Any) -> float:
    from app.sim_engine.entities.player import normalize_rating

    profile = getattr(player, "development_profile", None)
    if isinstance(profile, dict) and profile.get("expected_ceiling") is not None:
        return float(normalize_rating(profile.get("expected_ceiling")))
    p = getattr(player, "potential", None)
    if p is not None:
        return float(normalize_rating(p))
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        for key in ("dev_potential", "potential", "dev_ceiling"):
            if ratings.get(key) is not None:
                return float(normalize_rating(ratings.get(key)))
    return _clamp(_get_player_ovr(player) * 1.05, 0.2, 0.99)


def _get_player_archetype(player: Any) -> str:
    return str(
        getattr(player, "_dev_archetype", "")
        or getattr(player, "archetype", "")
        or ""
    ).strip()


def _get_player_dev_type(player: Any) -> str:
    return str(getattr(player, "dev_type", "standard") or "standard").lower()


def _get_player_role(player: Any) -> str:
    return str(getattr(player, "role", "") or "").lower()


def _get_player_morale(player: Any) -> float:
    psych = getattr(player, "psych", None)
    if psych is not None and hasattr(psych, "morale"):
        m = _safe_float(psych.morale, 0.80)
        if m > 1.5:
            m = m / 100.0
        return _clamp(m, 0.0, 1.0)
    m = _safe_float(getattr(player, "morale", 0.80), 0.80)
    if m > 1.5:
        m = m / 100.0
    return _clamp(m, 0.0, 1.0)


def _get_games_played(player: Any) -> int:
    return _safe_int(getattr(player, "games_played", 0), 0)


def _safe_setattr(player: Any, key: str, value: Any) -> None:
    try:
        setattr(player, key, value)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


# Anchor points (display OVR, typical season PPG for a skater of that rating).
# Used only to build an expected production_score that is on the SAME scale as
# the real production_score computed in _dev_stamp_season_production
# (score = 0.32 + PPG*0.55, floored at high-PPG tiers) — see
# _expected_production_score_for_ovr below and PLAYER_DEVELOPMENT_SYSTEM_REPORT.md §9.2.
_EXPECTED_PPG_ANCHORS: Tuple[Tuple[float, float], ...] = (
    (50.0, 0.10),
    (60.0, 0.20),
    (65.0, 0.28),
    (70.0, 0.35),
    (75.0, 0.45),
    (80.0, 0.58),
    (85.0, 0.70),
    (90.0, 0.86),
    (95.0, 1.00),
    (99.0, 1.18),
)


def _expected_ppg_for_ovr(ovr100: float) -> float:
    """Piecewise-linear interpolation of typical PPG for a skater's display OVR."""
    ovr = _clamp(float(ovr100), 30.0, 99.0)
    anchors = _EXPECTED_PPG_ANCHORS
    if ovr <= anchors[0][0]:
        return anchors[0][1]
    if ovr >= anchors[-1][0]:
        return anchors[-1][1]
    for (o0, p0), (o1, p1) in zip(anchors, anchors[1:]):
        if o0 <= ovr <= o1:
            t = (ovr - o0) / (o1 - o0) if o1 > o0 else 0.0
            return p0 + (p1 - p0) * t
    return anchors[-1][1]


def _expected_production_score_for_ovr(ovr100: float) -> float:
    """
    Expected production_score for a player of this OVR, computed on the exact
    same scale as the real production_score (see
    backend/services/franchise_offseason.py::_dev_stamp_season_production):
    score = 0.32 + PPG*0.55, floored at high-PPG tiers.

    Comparing a player's actual production_score against THIS — instead of the
    old bare `0.28 + (ovr-70)*0.012` affine formula, which lived on a different
    scale and made "meeting expectations" mathematically impossible below
    ~78 OVR and trivial above it — keeps "overperformance" honest: it means
    outscoring what a player of this rating typically posts, not merely
    playing hockey at all.
    """
    ppg = _expected_ppg_for_ovr(ovr100)
    score = 0.32 + ppg * 0.55
    if ppg >= 0.85:
        score = max(score, 0.82)
    if ppg >= 0.95:
        score = max(score, 0.90)
    if ppg >= 1.10:
        score = max(score, 0.95)
    return _clamp(score, 0.30, 0.92)


def _deployment_usage_factor(player: Any) -> float:
    """toi / slot average, already stamped from this year's line. 1.0 when ice time is unknown."""
    try:
        usage = float(getattr(player, "_dev_usage_factor", 1.0) or 1.0)
    except (TypeError, ValueError):
        usage = 1.0
    return _clamp(usage, 0.40, 1.25)


def _expected_production_score_for_deployment(player: Any, ovr100: float) -> float:
    """What this overall should score in the minutes he actually played."""
    ppg = _expected_ppg_for_ovr(ovr100) * _deployment_usage_factor(player)
    if _is_defense(player):
        ppg *= float(_DEFENSE_PPG_PERF_SCALE)
    ppg *= _scoring_env_for(player)
    score = 0.32 + ppg * 0.55
    if ppg >= 0.85:
        score = max(score, 0.82)
    if ppg >= 0.95:
        score = max(score, 0.90)
    if ppg >= 1.10:
        score = max(score, 0.95)
    return _clamp(score, 0.22, 0.92)


# FLAG (proposed): NHL defencemen score ~72% of forward PPG at the same quality tier.
# Anchors are forward PPG; scale D production up before inverting to perf OVR.
_DEFENSE_PPG_PERF_SCALE = 0.72


def _cmd_knob(name: str, default: float = 1.0) -> float:
    """Franchise Command slider (1.0 = default). Never raises."""
    try:
        from app.sim_engine.tuning.command_knobs import knob

        return float(knob(name, default))
    except Exception:
        return float(default)


def _scoring_env_for(player: Any) -> float:
    """League scoring level the sliders set. Expected lines scale with it, actual
    lines are divided by it, so the same raw points are worth less in a run-and-gun
    league than in a dead-puck one."""
    try:
        from app.sim_engine.tuning.command_knobs import scoring_env

        return float(scoring_env(_is_defense(player)))
    except Exception:
        return 1.0

_PERF_CHECKPOINT_GP = (20, 41, 61)
_PERF_CHECKPOINT_CAPS = {20: 1.0, 41: 2.0, 61: 3.0}
_PERF_CHECKPOINT_NEG_FLOOR = -1.5

# NHL in-season growth: one path (plan pulses + perf caps at these GP marks).
_NHL_CHECKPOINT_BASE_GP = (20, 41, 61)
_NHL_CHECKPOINT_PULSE_WEIGHTS = (0.26, 0.34, 0.40)
_IN_SEASON_BUDGET_CARRY_KEY = "_in_season_budget_carry_01"
_MIN_GP_FOR_NHL_CHECKPOINT_PAY = 8


def _nhl_checkpoint_seed(player: Any, season_year: int) -> int:
    import zlib

    raw = str(
        getattr(player, "id", None)
        or getattr(player, "player_id", None)
        or getattr(getattr(player, "identity", None), "name", "")
        or id(player)
    )
    return zlib.crc32(f"nhl_ck|{raw}|{int(season_year)}".encode()) & 0xFFFFFFFF


def ensure_nhl_checkpoint_marks(player: Any, season_year: int) -> Tuple[int, int, int]:
    """Per-player GP marks (base 20/41/61 ±4) so the league does not move in one wave."""
    cached = getattr(player, "_nhl_checkpoint_marks", None)
    if isinstance(cached, dict) and int(cached.get("season") or 0) == int(season_year):
        marks = cached.get("marks")
        if isinstance(marks, (list, tuple)) and len(marks) == 3:
            return tuple(int(x) for x in marks)
    rng = random.Random(_nhl_checkpoint_seed(player, season_year))
    marks = tuple(
        max(_MIN_GP_FOR_NHL_CHECKPOINT_PAY, int(b) + rng.randint(-4, 4))
        for b in _NHL_CHECKPOINT_BASE_GP
    )
    try:
        setattr(player, "_nhl_checkpoint_marks", {"season": int(season_year), "marks": list(marks)})
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return marks


def nhl_checkpoint_done_set(player: Any) -> set:
    return {int(x) for x in (getattr(player, "_nhl_checkpoint_done", None) or [])}


def player_nhl_checkpoints_due(player: Any, season_year: int) -> List[int]:
    gp = _get_games_played(player)
    marks = ensure_nhl_checkpoint_marks(player, season_year)
    done = nhl_checkpoint_done_set(player)
    return [int(m) for m in marks if gp >= int(m) and int(m) not in done]


def any_nhl_roster_checkpoint_due(players: List[Any], season_year: int) -> bool:
    for p in players:
        if p is None or getattr(p, "retired", False):
            continue
        if player_nhl_checkpoints_due(p, season_year):
            return True
    return False


def _checkpoint_pulse_fraction(player: Any, checkpoint_gp: int, marks: Tuple[int, ...]) -> float:
    """Uneven slice of the in-season pool; strong windows pay more."""
    try:
        idx = list(marks).index(int(checkpoint_gp))
    except ValueError:
        return 0.12
    base = float(_NHL_CHECKPOINT_PULSE_WEIGHTS[min(idx, len(_NHL_CHECKPOINT_PULSE_WEIGHTS) - 1)])
    prod = _safe_attr_float(
        player,
        ["production_score", "recent_performance_score", "points_signal", "production"],
        0.5,
    )
    ovr100 = _get_player_ovr_0_100(player)
    expected = _expected_production_score_for_deployment(player, ovr100)
    perf_gap = float(prod) - float(expected)
    gp = max(1, _get_games_played(player))
    rel = gp / (gp + 15.0)
    perf_mult = _clamp(1.0 + 1.4 * perf_gap * rel, 0.45, 1.55)
    if _runway_kid(player) and _sheltered_depth_role(player):
        # Depth minutes do not produce a scorer's line; don't starve the kid for it.
        perf_mult = max(perf_mult, 0.95)
    return base * perf_mult


def _checkpoint_form_weight(checkpoint_gp: int, marks: Tuple[int, ...]) -> float:
    try:
        idx = list(marks).index(int(checkpoint_gp))
    except ValueError:
        idx = 0
    return float(_NHL_CHECKPOINT_PULSE_WEIGHTS[min(idx, len(_NHL_CHECKPOINT_PULSE_WEIGHTS) - 1)])


def _goalie_form_perf_z(player: Any) -> Optional[float]:
    """SV% or GSAx already stored on the player. None when neither is present.

    Expected SV% is the engine's .905 league anchor. Real seasons barely move with the
    rating (three simmed years: under 0.0002 a point), so a big per-overall shift read
    every star goalie as slumping.
    """
    gsax = getattr(player, "_dev_gsax", None)
    if gsax is None:
        gsax = getattr(player, "gsax", None)
    if gsax is not None:
        try:
            return float(gsax) / 8.0
        except (TypeError, ValueError):
            pass
    sv = getattr(player, "_dev_save_pct", None)
    if sv is None:
        sv = getattr(player, "save_pct", None)
    if sv is None:
        sv = getattr(player, "sv_pct", None)
    if sv is None:
        return None
    try:
        sv_f = float(sv)
    except (TypeError, ValueError):
        return None
    if sv_f <= 0:
        return None
    if sv_f > 1.5:
        sv_f = sv_f / 100.0
    ovr = _get_player_ovr_0_100(player)
    expected = 0.905 + (float(ovr) - 82.0) * 0.0002
    expected = _clamp(expected, 0.880, 0.935)
    return (sv_f - expected) / 0.010


# League scoring baseline for form, by group ("F"/"D"). The points line per
# overall is a fixed table; real scoring drifts with the save, so form is read
# against how the whole league is doing versus that table. Set by the franchise
# tick before checkpoints pay; empty means no adjustment.
_FORM_BASELINE: Dict[str, float] = {}


def set_form_baseline(baseline: Dict[str, float]) -> None:
    _FORM_BASELINE.clear()
    _FORM_BASELINE.update({str(k): float(v) for k, v in (baseline or {}).items()})


def raw_skater_form_perf_z(player: Any) -> Optional[float]:
    """Unadjusted form versus the table line for his overall.

    Forwards are still mostly points. Defencemen are mostly the defensive
    results that make the rating: plus-minus, blocks, low goals against,
    and positive possession.
    """
    gp = _get_games_played(player)
    if gp <= 0:
        return None
    pts = float(getattr(player, "_dev_season_points", 0) or 0)
    gap = season_points_surplus_vs_expectation(player, int(round(pts)), gp)
    toi = getattr(player, "_dev_toi_sec", None)
    if toi is None:
        toi = getattr(player, "toi_sec", None)
    try:
        toi_f = float(toi or 0)
    except (TypeError, ValueError):
        toi_f = 0.0
    if toi_f >= 60.0:
        return gap * 3600.0 / toi_f
    return gap / float(gp)


def _skater_form_perf_z(player: Any) -> Optional[float]:
    """Points per 60 versus his overall's line, measured against the league's own scoring."""
    z = raw_skater_form_perf_z(player)
    if z is None:
        return None
    return z - _FORM_BASELINE.get("D" if _is_defense(player) else "F", 0.0)


def _apply_veteran_form_pulse(
    player: Any,
    rng: Any,
    marks: Tuple[int, ...],
    checkpoint_gp: int,
) -> float:
    """Zero-mean form for age 25+, including goalies. Does not move the ceiling.

    Form may sit at most +1.0 overall above ``_dev_real_ceiling`` during the
    season. The offseason drops half of ``form_offset`` and keeps the rest.
    """
    from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01

    if player is None or getattr(player, "retired", False):
        return 0.0
    age = _get_player_age(player)
    if age < 25:
        return 0.0
    if _is_goalie(player):
        perf_z = _goalie_form_perf_z(player)
        if perf_z is None:
            try:
                setattr(player, "_goalie_form_skipped", "no_sv_or_gsax")
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return 0.0
    else:
        perf_z = _skater_form_perf_z(player)
        if perf_z is None:
            return 0.0
    k = _checkpoint_form_weight(checkpoint_gp, marks)
    form = _clamp(k * float(perf_z), -0.6, 0.6)
    if age >= 31 and form < 0:
        form *= 0.75
    if form > 0:
        form = min(form, max(0.0, _season_gain_room(player)))
    ceiling = _growth_ceiling99(player)
    if ceiling is not None and form > 0:
        # A veteran putting up big numbers can play past his listed potential.
        room = (float(ceiling) + 3.0) - _player_ovr99(player)
        form = min(form, max(0.0, room))
    profile = getattr(player, "development_profile", None)
    if not isinstance(profile, dict):
        profile = {}
    prev = float(profile.get("form_offset") or 0.0)
    new_off = _clamp(prev + form, -1.2, 1.2)
    applied = new_off - prev
    profile["form_offset"] = float(new_off)
    try:
        setattr(player, "development_profile", profile)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if abs(applied) < 0.02:
        return 0.0
    if not isinstance(rng, random.Random):
        rng = random.Random()
    ovr_before_01 = float(player_current_ovr_01(player))
    ensure_displayed_ovr_delta(
        player,
        ovr_before_01=ovr_before_01,
        target_display_delta=float(applied),
        rng=rng,
        phase="NORMAL" if applied >= 0 else "REGRESSION",
        tolerance=0.05,
        max_iters=4,
        min_abs_target=0.02,
    )
    ovr_after_01 = float(persist_recomputed_ovr(player))
    delta_disp = (ovr_after_01 - ovr_before_01) * 99.0
    if delta_disp > 0:
        try:
            from app.sim_engine.progression.potential import lift_potential_with_growth

            lift_potential_with_growth(player, ovr_before_01, ovr_after_01)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        accum = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
        setattr(player, "_in_season_ovr_delta_accum", accum + delta_disp)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(delta_disp)


def _revert_checkpoint_tails(player: Any, budget: float) -> float:
    """Drop half of in-season form. Unpaid pulse dust is already inside budget.

    Offseason budget is the yearly number minus what checkpoints already applied
    (``_in_season_growth_net_01``). ``pulse_carry`` was never added to that
    spent total, so folding it again would pay the same dust twice. Zero it.
    """
    profile = getattr(player, "development_profile", None)
    if not isinstance(profile, dict):
        return float(budget)
    profile["pulse_carry"] = 0.0
    form_off = float(profile.get("form_offset") or 0.0)
    profile["form_offset"] = 0.0
    try:
        setattr(player, "development_profile", profile)
        setattr(player, _IN_SEASON_BUDGET_CARRY_KEY, 0.0)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if abs(form_off) < 0.02:
        return float(budget)
    return float(budget) - (0.5 * form_off) / 99.0


def apply_nhl_in_season_checkpoint(
    player: Any,
    rng: Any,
    *,
    season_year: int,
    checkpoint_gp: int,
) -> float:
    """
    Single NHL in-season pay event: season-plan pulse (40% pool) + performance cap bump.
    """
    marks = ensure_nhl_checkpoint_marks(player, season_year)
    if int(checkpoint_gp) not in marks:
        return 0.0
    done = nhl_checkpoint_done_set(player)
    if int(checkpoint_gp) in done:
        return 0.0
    gp = _get_games_played(player)
    if gp < _MIN_GP_FOR_NHL_CHECKPOINT_PAY:
        return 0.0

    frac = _checkpoint_pulse_fraction(player, checkpoint_gp, marks)
    delta = float(
        apply_in_season_development_pulse(player, rng, pulse_fraction=frac, checkpoint_gp=int(checkpoint_gp))
        or 0.0
    )
    delta += float(_apply_veteran_form_pulse(player, rng, marks, int(checkpoint_gp)) or 0.0)
    try:
        perf_idx = list(marks).index(int(checkpoint_gp))
        perf_ck = int(_PERF_CHECKPOINT_GP[perf_idx])
    except (ValueError, IndexError):
        perf_ck = None
    if perf_ck is not None:
        delta += float(
            apply_in_season_performance_checkpoints(player, rng, perf_checkpoint_gp=perf_ck) or 0.0
        )

    if delta > 0.0:
        try:
            from app.sim_engine.progression.league_level import shift_overall, star_gain_keep

            _keep = star_gain_keep(player)
            if _keep < 1.0:
                _back = float(shift_overall(player, -delta * (1.0 - _keep), seed=f"ck{checkpoint_gp}"))
                delta += _back
                setattr(
                    player,
                    "_in_season_ovr_delta_accum",
                    float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0) + _back,
                )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    done.add(int(checkpoint_gp))
    try:
        setattr(player, "_nhl_checkpoint_done", sorted(done))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return delta


def invert_ppg_to_display_ovr(ppg: float) -> float:
    """Inverse of _expected_ppg_for_ovr (piecewise-linear)."""
    ppg = float(ppg)
    anchors = _EXPECTED_PPG_ANCHORS
    if ppg <= anchors[0][1]:
        return float(anchors[0][0])
    if ppg >= anchors[-1][1]:
        return float(anchors[-1][0])
    for (o0, p0), (o1, p1) in zip(anchors, anchors[1:]):
        if p0 <= ppg <= p1 or (p0 > p1 and p1 <= ppg <= p0):
            lo_p, hi_p = (p0, p1) if p0 <= p1 else (p1, p0)
            lo_o, hi_o = (o0, o1) if p0 <= p1 else (o1, o0)
            t = (ppg - lo_p) / (hi_p - lo_p) if hi_p > lo_p else 0.0
            return float(lo_o + (hi_o - lo_o) * t)
    return float(anchors[-1][0])


def _ledger_skater_row(player: Any, league: Any) -> Optional[Dict[str, Any]]:
    if league is None:
        return None
    reg = getattr(league, "player_season_stats", None)
    if not isinstance(reg, dict):
        return None
    row = reg.get(str(getattr(player, "id", "") or ""))
    return row if isinstance(row, dict) else None


def perf_display_ovr_from_production(
    player: Any,
    league: Any,
    *,
    display_ovr: Optional[float] = None,
) -> Optional[float]:
    """
    Performance-implied display OVR from the live season ledger (skaters + goalies).
    """
    row = _ledger_skater_row(player, league)
    if not row:
        return None
    gp = max(0, int(row.get("gp") or 0))
    if gp <= 0:
        return None
    if _is_goalie(player):
        ga = float(row.get("ga") or 0)
        sa = float(row.get("sa") or row.get("shots_against") or 0)
        if sa > 0:
            sv = 1.0 - ga / sa
        else:
            sv = 0.903 + (3.0 - ga / gp) * 0.011
        prod = _clamp((sv - 0.88) * 120.0, 0.0, 18.0)
        # Map goalie production score (~0–18) onto the skater OVR band (~70–92).
        return _clamp(70.0 + prod * 1.25, 68.0, 94.0)

    g = float(row.get("g") or 0)
    a = float(row.get("a") or 0)
    sog = row.get("sog")
    if sog is not None:
        try:
            sog_f = float(sog)
        except (TypeError, ValueError):
            sog_f = 0.0
        if sog_f > 0:
            sh_pct = g / sog_f
            blend = sog_f / (sog_f + 120.0)
            reg_sh = 0.105
            goals_adj = sog_f * (sh_pct * (1.0 - blend) + reg_sh * blend)
            pts_eff = goals_adj + a
            ppg = pts_eff / gp
        else:
            ppg = float(row.get("pts") or (g + a)) / gp
    else:
        ppg = float(row.get("pts") or (g + a)) / gp

    if _is_defense(player):
        ppg = ppg / max(0.55, float(_DEFENSE_PPG_PERF_SCALE))
    ppg = ppg / max(0.15, _scoring_env_for(player))
    return float(invert_ppg_to_display_ovr(ppg))


def market_ovr_from_performance(
    player: Any,
    league: Any,
    *,
    display_ovr: float,
) -> Tuple[float, float, float]:
    """
    Returns (market_ovr, perf_ovr, reliability_w). Caches on the player object.
    """
    row = _ledger_skater_row(player, league)
    gp = int(row.get("gp") or 0) if row else 0
    pts = int(row.get("pts") or 0) if row else 0
    sog = int(row.get("sog") or 0) if row else 0
    season_key = getattr(league, "season_year", None) if league is not None else None
    cache = getattr(player, "_market_ovr_cache", None)
    if (
        isinstance(cache, dict)
        and cache.get("season") == season_key
        and cache.get("gp") == gp
        and cache.get("pts") == pts
        and cache.get("sog") == sog
        and cache.get("ovr") == round(float(display_ovr), 2)
    ):
        return (
            float(cache["market"]),
            float(cache["perf"]),
            float(cache["w"]),
        )

    perf = perf_display_ovr_from_production(player, league, display_ovr=display_ovr)
    if perf is None:
        market = float(display_ovr)
        w = 0.0
        perf_out = float(display_ovr)
    else:
        w = gp / (gp + 15.0) if gp > 0 else 0.0
        delta = max(-4.0, min(6.0, float(perf) - float(display_ovr)))
        market = float(display_ovr) + w * delta
        perf_out = float(perf)
    try:
        setattr(
            player,
            "_market_ovr_cache",
            {
                "season": season_key,
                "gp": gp,
                "pts": pts,
                "sog": sog,
                "ovr": round(float(display_ovr), 2),
                "market": market,
                "perf": perf_out,
                "w": w,
            },
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return market, perf_out, w


def clear_in_season_performance_state(player: Any) -> None:
    """Reset checkpoint markers and in-season performance bump ledger at season start."""
    try:
        setattr(player, "_perf_checkpoint_gp_done", [])
        setattr(player, "_in_season_perf_bump_total", 0.0)
        setattr(player, "_market_ovr_cache", None)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def apply_in_season_performance_checkpoints(
    player: Any,
    rng: Any,
    *,
    perf_checkpoint_gp: Optional[int] = None,
) -> float:
    """
    GP-keyed Q1 / half / 3-quarter OVR bumps from season points surplus.
    Returns display OVR delta applied (0 if none).
    """
    from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01

    if player is None or getattr(player, "retired", False) or _is_goalie(player):
        return 0.0
    if not isinstance(rng, random.Random):
        rng = random.Random()

    gp = _get_games_played(player)
    pts = int(getattr(player, "_dev_season_points", 0) or 0)
    if gp <= 0:
        return 0.0

    done = set(int(x) for x in (getattr(player, "_perf_checkpoint_gp_done", None) or []))
    bump_total = float(getattr(player, "_in_season_perf_bump_total", 0.0) or 0.0)
    age = _get_player_age(player)
    # Great numbers earn the bump at any age; only the downside eases with age.
    pos_rate = 1.0
    neg_rate = 0.75 if age >= 31 else 1.0
    if _runway_kid(player):
        # A producing kid with room to grow earns more; a slow stretch costs less.
        pos_rate, neg_rate = 1.35, 0.5
    per_game_base = _FORM_BASELINE.get("D_pg" if _is_defense(player) else "F_pg", 0.0)
    applied_total = 0.0

    ck_iter = (
        [int(perf_checkpoint_gp)]
        if perf_checkpoint_gp is not None
        else list(_PERF_CHECKPOINT_GP)
    )
    for ck_gp in ck_iter:
        if gp < ck_gp or ck_gp in done:
            continue
        cap = float(_PERF_CHECKPOINT_CAPS[ck_gp])
        # Measured against how the whole league scores versus the table.
        surplus = season_points_surplus_vs_expectation(player, pts, gp) - per_game_base * gp
        threshold = 6.0 * float(ck_gp) / 82.0
        remaining_cap = max(0.0, cap - bump_total)
        if remaining_cap <= 0.001:
            done.add(ck_gp)
            continue

        ovr_before_01 = float(player_current_ovr_01(player))
        delta_disp = 0.0
        if surplus > threshold:
            raw = min(
                remaining_cap,
                (surplus - threshold) * 0.12 * pos_rate,
                max(0.0, _season_gain_room(player)),
            )
            if raw > 0.02:
                budget = raw / 99.0
                deltas = allocate_growth_to_attributes(
                    player,
                    budget,
                    role=str(getattr(player, "role", "") or ""),
                    archetype=str(getattr(player, "_dev_archetype", "") or None),
                    phase="NORMAL",
                )
                if deltas:
                    apply_attribute_deltas(player, deltas)
                    persist_recomputed_ovr(player)
                    ensure_displayed_ovr_delta(
                        player,
                        ovr_before_01=ovr_before_01,
                        target_display_delta=raw,
                        rng=rng,
                        phase="NORMAL",
                        tolerance=0.35,
                        max_iters=5,
                    )
                    ovr_after_01 = float(persist_recomputed_ovr(player))
                    delta_disp = (ovr_after_01 - ovr_before_01) * 99.0
                    try:
                        from app.sim_engine.progression.potential import lift_potential_with_growth

                        lift_potential_with_growth(player, ovr_before_01, ovr_after_01)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
        elif surplus < -threshold:
            raw = -min(remaining_cap, (abs(surplus) - threshold) * 0.06 * neg_rate)
            floor = _PERF_CHECKPOINT_NEG_FLOOR - bump_total
            if raw < floor:
                raw = max(raw, floor - bump_total)
            if raw < -0.02:
                budget = raw / 99.0
                deltas = allocate_growth_to_attributes(
                    player,
                    budget,
                    role=str(getattr(player, "role", "") or ""),
                    archetype=str(getattr(player, "_dev_archetype", "") or None),
                    phase="STALL",
                )
                if deltas:
                    apply_attribute_deltas(player, deltas)
                    persist_recomputed_ovr(player)
                    ensure_displayed_ovr_delta(
                        player,
                        ovr_before_01=ovr_before_01,
                        target_display_delta=raw,
                        rng=rng,
                        phase="STALL",
                        tolerance=0.35,
                        max_iters=5,
                    )
                    ovr_after_01 = float(persist_recomputed_ovr(player))
                    delta_disp = (ovr_after_01 - ovr_before_01) * 99.0

        if abs(delta_disp) >= 0.05:
            bump_total += delta_disp
            applied_total += delta_disp
        done.add(ck_gp)

    try:
        setattr(player, "_perf_checkpoint_gp_done", sorted(done))
        setattr(player, "_in_season_perf_bump_total", round(bump_total, 3))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(applied_total)


# Beat this many points above OVR/potential expectation (prorated by GP) → OVR surge.
_SEASON_SURPLUS_POINTS_BUFFER = 20.0


def expected_season_points_for_player(player: Any, gp: int) -> float:
    """Points a player should have in this many games.

    Overall times deployment (minutes and power-play share) at every age.
    Potential stays in the growth budget, not the points expectation line.
    """
    if _is_goalie(player):
        return 0.0
    gp_i = max(1, int(gp))
    ovr100 = _get_player_ovr_0_100(player)
    ppg = _expected_ppg_for_ovr(ovr100) * _deployment_usage_factor(player)
    if _is_defense(player):
        ppg *= float(_DEFENSE_PPG_PERF_SCALE)
    # The other team's best is on the ice against the top six and the top pair.
    if _hard_matchup_role(player):
        ppg *= 0.88
    ppg *= _scoring_env_for(player)
    return float(ppg * gp_i)


def _defense_point_weight(player: Any) -> float:
    """How much of a defenceman's rating is scoring. Shutdown work is the rest."""
    blob = " ".join(
        str(getattr(player, key, "") or "")
        for key in ("player_type", "archetype", "role", "_dev_archetype")
    ).lower()
    if "offensive" in blob or "puck" in blob:
        return 0.28
    if "shutdown" in blob or "defensive" in blob or "stay" in blob:
        return 0.10
    return 0.16


def _stamped_float(player: Any, name: str) -> Optional[float]:
    raw = getattr(player, name, None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def defense_impact_point_credit(player: Any, gp: int) -> float:
    """Point-equivalent credit from the results that make a defenceman's overall.

    Plus-minus, blocked shots, a low expected-goals-against rate, a low
    actual goals-against rate, and a positive possession share. Scoring is
    not in this number.
    """
    gp_i = max(1, int(gp))
    pm = _stamped_float(player, "_dev_plus_minus")
    blk = _stamped_float(player, "_dev_blocks")
    xgf_pct = _stamped_float(player, "_dev_xgf_pct")
    gf_on = _stamped_float(player, "_dev_gf_on")
    ga_on = _stamped_float(player, "_dev_ga_on")
    xga = _stamped_float(player, "_dev_xga")
    toi = _stamped_float(player, "_dev_toi_sec")
    if all(v is None for v in (pm, blk, xgf_pct, gf_on, ga_on, xga)):
        return 0.0
    credit = 0.0
    if pm is not None:
        credit += pm * 0.40
    if blk is not None:
        credit += max(0.0, blk - 1.15 * gp_i) * 0.12
    if xgf_pct is not None:
        credit += (xgf_pct - 0.50) * 90.0
    if gf_on is not None and ga_on is not None and (gf_on + ga_on) > 0.0:
        share = gf_on / (gf_on + ga_on)
        credit += (share - 0.50) * gp_i * 0.35
    minutes = float(toi or 0.0)
    if minutes > 60.0:
        per60 = minutes / 3600.0
        # Some lines carry on-ice goals against as a per-game rate, not a season total.
        # Read as a total, 0.5 a game over a 60-game AHL year came out at 0.02 per 60
        # and handed every defenceman about +33 points of "credit". A real season total
        # can't sit under a quarter of a goal a game, so treat that as a rate.
        def _total(v: Optional[float]) -> Optional[float]:
            if v is None:
                return None
            return v * gp_i if (gp_i >= 10 and 0.0 < v < 0.25 * gp_i) else v

        xga_t, ga_t = _total(xga), _total(ga_on)
        if xga_t is not None and xga_t > 0.0:
            credit += max(-12.0, min(12.0, (2.40 - (xga_t / per60)) * (gp_i / 82.0) * 14.0))
        elif ga_t is not None and ga_t > 0.0:
            credit += max(-12.0, min(12.0, (2.50 - (ga_t / per60)) * (gp_i / 82.0) * 12.0))
    return float(credit)


def forward_impact_point_credit(player: Any, gp: int) -> float:
    """The part of a forward's season that is not the scoresheet.

    Plus-minus, possession, on-ice goal share, expected-goal share, and a
    real power-play or penalty-kill role. A great year can be any of these.
    """
    gp_i = max(1, int(gp))
    pm = _stamped_float(player, "_dev_plus_minus")
    xgf_pct = _stamped_float(player, "_dev_xgf_pct")
    gf_on = _stamped_float(player, "_dev_gf_on")
    ga_on = _stamped_float(player, "_dev_ga_on")
    cf = _stamped_float(player, "_dev_cf")
    ca = _stamped_float(player, "_dev_ca")
    pp_share = _stamped_float(player, "_dev_pp_share")
    pk_share = _stamped_float(player, "_dev_pk_share")
    pp_points = _stamped_float(player, "_dev_pp_points")
    if all(v is None for v in (pm, xgf_pct, gf_on, ga_on, cf, ca, pp_share, pk_share, pp_points)):
        return 0.0
    credit = 0.0
    if pm is not None:
        credit += pm * 0.22
    if xgf_pct is not None:
        credit += (xgf_pct - 0.50) * 80.0
    if cf is not None and ca is not None and (cf + ca) > 0.0:
        credit += (cf / (cf + ca) - 0.50) * 70.0
    if gf_on is not None and ga_on is not None and (gf_on + ga_on) > 0.0:
        share = gf_on / (gf_on + ga_on)
        credit += (share - 0.50) * gp_i * 0.28
    if pp_share is not None and pp_share > 0.08:
        credit += (pp_share - 0.08) * gp_i * 0.16
    if pk_share is not None and pk_share > 0.06:
        credit += (pk_share - 0.06) * gp_i * 0.12
    if pp_points is not None:
        credit += pp_points * 0.12
    return float(credit)


def _sheltered_depth_role(player: Any) -> bool:
    """Third pair, bottom six, fourth line, or the minutes that go with them."""
    blob = " ".join(
        str(getattr(player, key, "") or "")
        for key in ("role", "_dev_off_position_note", "player_type", "_dev_role")
    ).lower().replace("-", " ").replace("_", " ")
    if any(
        token in blob
        for token in ("third pair", "bottom six", "bottom 6", "fourth", "depth", "middle six", "pair 3", "line 3", "line 4")
    ):
        return True
    return _deployment_usage_factor(player) <= 0.72


def _hard_matchup_role(player: Any) -> bool:
    """Top six and top pair. Those minutes are against the other team's best."""
    blob = " ".join(
        str(getattr(player, key, "") or "")
        for key in ("role", "_dev_off_position_note", "player_type", "_dev_role")
    ).lower().replace("-", " ").replace("_", " ")
    if any(
        token in blob
        for token in (
            "top six", "top 6", "top line", "first line", "top pair",
            "top four", "top 4", "1st line", "1st pair", "line 1", "pair 1",
        )
    ):
        return True
    return _deployment_usage_factor(player) >= 1.08


def _goalie_save_fraction(player: Any) -> Optional[float]:
    for key in ("_dev_save_pct", "save_pct", "sv_pct"):
        raw = getattr(player, key, None)
        if raw is None:
            continue
        try:
            sv = float(raw)
        except (TypeError, ValueError):
            continue
        if sv <= 0:
            continue
        if sv > 1.5:
            sv = sv / 100.0
        return sv
    return None


_CHL_STAR_PPG_MID = 1.21


def _junior_league_code(player: Any) -> str:
    for key in ("current_league_id", "development_path", "post_draft_league"):
        raw = str(getattr(player, key, "") or "").strip()
        if raw:
            return raw
    assignment = getattr(player, "_franchise_assignment", None)
    if isinstance(assignment, dict):
        return str(assignment.get("league_code") or "")
    return ""


def _junior_ppg_equivalent(player: Any, ppg: float) -> Tuple[float, float]:
    """(CHL-equivalent points per game, league difficulty 0-1) for a non-NHL season line.

    Each league's own scoring profile (star production band) sets the exchange rate,
    so SHL / Liiga juniors playing men, NCAA and USHL lines are graded on the same
    ladder as a CHL line. CHL leagues are unchanged.
    """
    try:
        from app.sim_engine.generation.prospect_league_scoring import get_league_scoring_profile

        prof = get_league_scoring_profile(_junior_league_code(player))
    except Exception:
        return float(ppg), 0.62
    try:
        difficulty = float(prof.get("difficulty") or 0.62)
        lo, hi = prof.get("star_ppg_target") or (1.0, 1.4)
        mid = (float(lo) + float(hi)) / 2.0
    except (TypeError, ValueError):
        return float(ppg), 0.62
    if difficulty <= 0.66 or mid <= 0.05:
        return float(ppg), difficulty
    scale = max(1.0, min(2.4, _CHL_STAR_PPG_MID / mid))
    return float(ppg) * scale, difficulty


def _development_level(player: Any, bucket: str = "") -> str:
    """Where this season is being played: the NHL, the AHL, or a rights-held league."""
    name = str(bucket or "").lower()
    if name == "ahl":
        return "ahl"
    if name == "echl":
        return "echl"
    if name == "prospect":
        return "rights"
    if name == "nhl":
        return "nhl"
    parts = [
        str(getattr(player, key, "") or "")
        for key in ("_dev_growth_league", "development_path", "current_league_id", "post_draft_league")
    ]
    assignment = getattr(player, "_franchise_assignment", None)
    if isinstance(assignment, dict):
        parts.append(str(assignment.get("league_code") or assignment.get("level") or ""))
    blob = " ".join(parts).upper()
    if "ECHL" in blob:
        return "echl"
    if "AHL" in blob:
        return "ahl"
    if any(token in blob for token in ("JUNIOR", "OHL", "WHL", "QMJHL", "NCAA", "USHL", "CHL", "EURO", "SHL", "LIIGA", "KHL", "RIGHTS")):
        return "rights"
    return "nhl"


def _season_counting_line(player: Any) -> Tuple[int, Optional[float], Optional[float]]:
    """Games, points per game, and save percentage from this year's line."""
    stats = getattr(player, "_prospect_season_stats", None)
    gp = 0
    pts: Optional[float] = None
    sv: Optional[float] = None
    if isinstance(stats, dict):
        try:
            gp = int(stats.get("gp") or stats.get("games_played") or 0)
        except (TypeError, ValueError):
            gp = 0
        if stats.get("points") is not None:
            pts = _safe_float(stats.get("points"), 0.0)
        elif stats.get("pts") is not None:
            pts = _safe_float(stats.get("pts"), 0.0)
        elif stats.get("goals") is not None or stats.get("assists") is not None:
            pts = _safe_float(stats.get("goals"), 0.0) + _safe_float(stats.get("assists"), 0.0)
        raw_sv = stats.get("save_pct", stats.get("sv_pct"))
        if raw_sv is not None:
            sv = _safe_float(raw_sv, 0.0)
            if sv > 1.5:
                sv = sv / 100.0
    if gp <= 0:
        gp = _get_games_played(player)
        raw_pts = getattr(player, "_dev_season_points", None)
        if raw_pts is not None:
            pts = _safe_float(raw_pts, 0.0)
        if sv is None:
            sv = _goalie_save_fraction(player)
    ppg = (float(pts) / float(gp)) if gp > 0 and pts is not None else None
    if ppg is not None and not isinstance(stats, dict):
        # NHL line: judge it against the scoring level the sliders set.
        ppg = ppg / max(0.15, _scoring_env_for(player))
    return gp, ppg, sv


def _open_ceiling_for_breakout(player: Any, *, big: bool) -> None:
    """A real breakout may open the ceiling by a point, or two. Once a season.

    The old lift added the whole gap between the season and the listed
    potential, then did it again whenever that gap changed. A good junior
    year walked the ceiling to 99 while overall barely moved.
    """
    if getattr(player, "_dev_outlook_probe", False):
        return
    token = str(getattr(player, "_active_dev_season", None) or "season")
    if str(getattr(player, "_context_lift_token", "")) == token:
        return
    step = 2.0 if big else 1.0
    pot = _scout_potential99(player)
    if pot >= 99.0:
        return
    new = min(99.0, float(pot) + step)
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        ratings["dev_potential"] = new
    try:
        setattr(player, "potential", new / 99.0)
        setattr(player, "_context_lift_token", token)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _player_is_happy(player: Any) -> bool:
    """High morale, and nothing off the ice that says otherwise."""
    if getattr(player, "_trade_demand_active", False):
        return False
    if getattr(player, "_conduct_incident_id", None):
        return False
    happy = getattr(player, "happiness", None)
    psych = getattr(player, "psych", None)
    if happy is None and psych is not None:
        happy = getattr(psych, "happiness", None)
    if happy is not None:
        try:
            value = float(happy)
        except (TypeError, ValueError):
            value = 0.5
        if value > 1.5:
            value = value / 100.0
        if value >= 0.72:
            return True
    return _get_player_morale(player) >= 0.72


def _flexible_surplus(player: Any, surplus: float) -> float:
    """The points line bends for the job, the team, the on-ice results, and morale.

    A fourth liner is not judged like a first liner. The same points mean more
    on a bad team and a little less on a great one. Happiness eases the line.
    A miserable year makes it harder.
    """
    adjusted = float(surplus)
    morale = _get_player_morale(player)
    if _player_is_happy(player):
        adjusted += 6.0
    elif morale < 0.35:
        adjusted -= 8.0
    role = str(getattr(player, "role", "") or "").lower()
    if any(token in role for token in ("fourth", "bottom", "depth", "third_pair", "press", "scratch")):
        adjusted += 4.0
    elif any(token in role for token in ("elite", "top_line", "top_4", "first")):
        adjusted -= 2.0
    try:
        pct = getattr(player, "_season_team_points_pct", None)
        if pct is not None:
            pct_f = float(pct)
            if pct_f >= 0.60:
                adjusted -= 3.0
            elif pct_f <= 0.40:
                adjusted += 3.0
    except (TypeError, ValueError):
        pass
    pm = getattr(player, "_dev_plus_minus", None)
    if pm is not None:
        try:
            adjusted += max(-6.0, min(6.0, float(pm) / 8.0))
        except (TypeError, ValueError):
            pass
    return adjusted


def player_is_transcendent(player: Any) -> bool:
    """The 1-in-10,000 draft talent. He arrives at 99 and stays there."""
    if bool(getattr(player, "is_transcendent", False) or getattr(player, "transcendent_talent", False)):
        return True
    return str(getattr(player, "pipeline_tier", "") or "").lower() == "transcendent"


def lock_transcendent_overall(player: Any) -> None:
    """Force every skill and the ceiling to 99. Career drops do not stick."""
    if player is None or not player_is_transcendent(player):
        return
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict):
        ratings = {}
        try:
            setattr(player, "ratings", ratings)
        except Exception:
            return
    for key, value in list(ratings.items()):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        name = str(key).lower()
        if "potential" in name or "ceiling" in name:
            continue
        ratings[key] = 99
    ratings["dev_potential"] = 99
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        inval()
    try:
        setattr(player, "potential", 1.0)
        setattr(player, "is_transcendent", True)
        setattr(player, "transcendent_talent", True)
        setattr(player, "pipeline_tier", "transcendent")
        setattr(player, "cant_miss", True)
        setattr(player, "character_concerns", False)
        setattr(player, "pipeline_bust", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    psych = getattr(player, "psych", None) or getattr(player, "psychology", None)
    if psych is not None:
        try:
            setattr(psych, "coachability", 0.99)
            setattr(psych, "anxiety", 0.05)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        try:
            inval()
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.entities.player import persist_recomputed_ovr

        persist_recomputed_ovr(player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _runway_development_floor(player: Any, age: int, gap: float, gp: int, level: str) -> float:
    """Overall a young player with real room earns from simply playing the year.

    Points are not the only way a kid gets better. Practice, coaching, NHL pace
    and a full season of games move a 20-year-old with a 90 ceiling even on the
    third pair or the AHL's second line. Without this a depth kid with a quiet
    scoresheet earned 0 and the development tick held his card flat all year.
    Scales with games played, so it builds through the season and a healthy
    scratch earns less.
    """
    goalie = _is_goalie(player)
    if goalie and level not in ("ahl", "echl"):
        return 0.0
    if gap < 5.0 or age > (25 if goalie else 23) or gp < (8 if goalie else 10):
        return 0.0
    # Soft runway only pads an already-graded alright year. Meh seasons stay at 0;
    # boom/good years come from the season grade table, not this floor.
    if level == "ahl":
        per_gap, cap, full_gp = 0.08, 0.75, 45.0
    elif level == "echl":
        per_gap, cap, full_gp = 0.06, 0.6, 45.0
    else:
        per_gap, cap, full_gp = 0.06, 0.6, 50.0
    if goalie:
        # Goalies develop later and need starts: a starter's 30 games is a full year.
        full_gp = 30.0
        age = max(18, age - 2)
    age_w = 1.0 if age <= 20 else (0.9 if age == 21 else (0.8 if age == 22 else 0.65))
    share = max(0.0, min(1.0, float(gp) / full_gp))
    usage = 1.0
    if level in ("ahl", "echl"):
        # Top-six / top-four minor-league minutes develop a kid faster than the fourth line.
        stats = getattr(player, "_prospect_season_stats", None)
        if isinstance(stats, dict):
            try:
                toi_pg = float(stats.get("toi_sec") or 0.0) / 60.0 / max(1, int(stats.get("gp") or gp))
            except (TypeError, ValueError):
                toi_pg = 0.0
            if toi_pg > 0:
                usage = 0.75 + 0.30 * min(1.0, toi_pg / 17.0)
    return float(min(cap, gap * per_gap) * age_w * share * usage)


# Season grade ladder (overall points a whole year is worth). A player needs four to six
# good years to become what he will be, not two: 17-year-olds were gaining ten points by
# November and a teenager on an NHL roster averaged almost three in the first twenty games.
BOOM_BASE, BOOM_EXTRA = 4.0, 1.5  # boom season: +4 to +5.5
GOOD_BASE, GOOD_EXTRA = 2.0, 1.0  # good season: +2 to +3
FAIR_BASE, FAIR_EXTRA = 0.6, 0.6  # alright season: about +1
PROSPECT_SEASON_CAP = 6.0
GOALIE_SEASON_CAP_MINORS = 5.0
GOALIE_SEASON_CAP_NHL = 2.5
NHL_SEASON_CAP = 4.5
NHL_BREAKOUT_CAP = 6.5  # 22 and under only


def _season_share(player: Any, gp: int, level: str, difficulty: float = 0.62) -> float:
    """How much of the year this many games is. A ten-game heater is not a season."""
    if level in ("ahl", "echl"):
        full = 60.0
    elif level == "rights":
        full = 30.0 if difficulty > 0.70 else 55.0  # college and Europe play about half as often
    else:
        full = 70.0
    return max(0.0, min(1.0, float(gp or 0) / full))


def season_growth_context(player: Any, *, bucket: str = "") -> Dict[str, Any]:
    """How much overall this season has earned.

    There is no separate ceiling. A league-average year earns a league-average
    bump. A historic year earns as many points as that year is worth. The same
    number is what the tick, the in-season pulse, and the year-end budget all
    aim at, so they cannot stack on top of each other.
    """
    level = _development_level(player, bucket)
    if player_is_transcendent(player):
        lock_transcendent_overall(player)
        try:
            setattr(player, "_season_growth_context", {
                "level": level,
                "gain": 0.0,
                "reason": "transcendent overall stays at 99",
            })
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return {
            "level": level,
            "gain": 0.0,
            "reason": "transcendent overall stays at 99",
            "has_line": False,
        }
    age = _get_player_age(player)
    ovr = _get_player_ovr_0_100(player)
    try:
        pot = _scout_potential99(player)
    except Exception:
        pot = ovr
    gap = max(0.0, float(pot) - float(ovr))
    gp, ppg, sv = _season_counting_line(player)
    reason = "ordinary season"
    gain = 0.0

    if level == "rights":
        # No counting line, no jump. Room under the ceiling is not a season.
        if gp < 10 or (ppg is None and not (_is_goalie(player) and sv is not None)):
            gain = 0.0
            reason = "rights-held, season has not produced a line yet"
        elif _is_goalie(player) and sv is not None:
            if getattr(player, "_dev_goalie_modest", False):
                gain = 1.0
                reason = "save percentage is ordinary once it is read as an NHL number"
            else:
                # Junior/European save percentages swing a lot on small samples: a full
                # season counts in full, half a season half. Boom years still pay ~+3.
                gain = max(0.2, min(3.2, (sv - 0.910) / 0.026)) * min(1.0, gp / 30.0)
                reason = f"rights-held goalie, {sv:.3f} save percentage"
        else:
            # The ladder below is a CHL scoresheet. A 17-year-old on 0.45 points a game
            # in a men's league (or 0.9 in college) is having the same year as a 1.2
            # CHL kid: read every line as its CHL equivalent first, then let the
            # tougher league count a little extra.
            raw_ppg = ppg
            ppg, _difficulty = _junior_ppg_equivalent(player, ppg)
            # Affiliated prospects need real season grades or a 65 never climbs to
            # potential: boom +4–5.5, good +2–3, alright about +1, meh 0. (Booms were
            # +10–15 a year: a prospect could go 65 -> 90 in two seasons.)
            if ppg >= 1.55:
                gain = BOOM_BASE + min(BOOM_EXTRA, (ppg - 1.55) * 5.0)
                reason = f"rights-held boom season, {ppg:.2f} points per game"
            elif ppg >= 1.15:
                gain = GOOD_BASE + min(GOOD_EXTRA, (ppg - 1.15) * 4.0)
                reason = f"rights-held good season, {ppg:.2f} points per game"
            elif ppg >= 0.75:
                gain = FAIR_BASE + min(FAIR_EXTRA, (ppg - 0.75) * 1.5)
                reason = f"rights-held alright season, {ppg:.2f} points per game"
            else:
                gain = 0.0
                reason = f"meh junior year, {ppg:.2f} points per game"
            if gap < 4:
                gain = min(gain, 1.5)
            gain *= _junior_age_ppg_factor(age) * _season_share(player, gp, level, _difficulty)
            if _difficulty > 0.70 and age <= 21:
                # Men's leagues and college: harder minutes are development of their own.
                # A full season there is worth up to ~+1 more than the same CHL line, and
                # a teenager who simply holds his place against adults still improves.
                share = min(1.0, gp / 30.0)
                gain *= 1.0 + 0.6 * (_difficulty - 0.62)
                if gap >= 4 and ppg >= 0.70:
                    gain = max(gain, (0.4 + 1.5 * (_difficulty - 0.70)) * share)
                if gain > 0.0:
                    reason += f" ({raw_ppg:.2f} raw in a {'pro' if _difficulty >= 0.84 else 'tougher'} league)"
        gain = max(-1.0, min(PROSPECT_SEASON_CAP, gain))
    elif level in ("ahl", "echl"):
        # Same boom / good / alright / meh ladder for NHL-affiliated minor-league kids.
        # ECHL: one level down, so the same overall should score more there.
        expected = 0.35 + max(0.0, ovr - 65.0) * 0.018
        if level == "echl":
            expected = 0.45 + max(0.0, ovr - 56.0) * 0.022
        if _is_defense(player):
            expected *= 0.62
        developing = age <= 24 and gap >= 6.0
        journeyman = age >= 25
        if gp < 12 or ppg is None:
            gain = 0.0
            reason = "AHL season still early"
        else:
            beat = ppg - expected
            # Affiliated AHL ladder: boom +4–5.5, good +2–3, alright about +1, meh 0.
            if ppg >= 1.05 or beat >= 0.58:
                gain = BOOM_BASE + min(BOOM_EXTRA, max(0.0, beat) * 3.5 + max(0.0, ppg - 1.05) * 3.0)
                if journeyman and gap < 4.0:
                    gain = min(gain, 2.5)
                reason = f"AHL boom season, {ppg:.2f} points per game against a {expected:.2f} pace"
            elif ppg >= 0.78 or beat >= 0.28:
                gain = GOOD_BASE + min(GOOD_EXTRA, max(0.0, beat) * 3.0)
                if journeyman and gap < 4.0:
                    gain = min(gain, 1.5)
                reason = f"AHL good season, {ppg:.2f} points per game"
            elif ppg >= 0.55 or beat >= 0.08:
                gain = FAIR_BASE + min(FAIR_EXTRA, max(0.0, beat) * 1.2 + max(0.0, ppg - 0.55) * 1.2)
                reason = f"AHL alright season, {ppg:.2f} points per game"
            elif developing and ppg >= 0.48:
                gain = 0.9 if gap >= 10.0 else 0.6
                reason = f"AHL alright development year, {ppg:.2f} points per game"
            else:
                gain = 0.0
                reason = f"meh AHL year, {ppg:.2f} points per game"
            gain *= _season_share(player, gp, level)
        # Runway floor only softens an already-alright year — never invents growth on meh.
        if gain > 0.0:
            _floor = _runway_development_floor(player, age, gap, gp, level)
            if _floor > gain:
                gain = _floor
                reason = f"young AHL season with room to grow, {gp} games of development"
        # Journeymen: the AHL rarely makes a 27-year-old better. Taper growth with
        # age (a true breakout still pays something) and let 30+ slip on a quiet year.
        if journeyman and gain > 0.0:
            breakout = "boom" in reason or reason.startswith("AHL boom")
            if age >= 31:
                taper = 0.35 if breakout else 0.0
            elif age >= 29:
                taper = 0.5 if breakout else 0.25
            elif age >= 27:
                taper = 0.7 if breakout else 0.45
            else:
                taper = 0.85 if breakout else 0.75
            gain *= taper
            if taper < 1.0:
                reason += f" (age {age} slows AHL growth)"
        # Age decline for minor-leaguers is applied once at year end
        # (_apply_minor_and_fa_aging_decline), not by the in-season tick.
        gain = max(0.0, min(PROSPECT_SEASON_CAP, gain))
        if _is_goalie(player) and sv is not None and gp >= 8:
            if getattr(player, "_dev_goalie_modest", False):
                # Ordinary NHL-eq SV% is an alright development year, not a boom and not zero.
                gain = (0.8 if developing else 0.4) * min(1.0, gp / 30.0)
                reason = "AHL save percentage is ordinary once it is read as an NHL number"
            else:
                # Goalie boom years still pay (+3.5–5), but an AHL .930 over 10 games is
                # not a +15 season. The sample counts: 30+ games in full, fewer in part.
                sv_gain = (sv - 0.905) / 0.020
                if sv >= 0.930:
                    sv_gain = max(sv_gain, 3.5 + min(1.5, (sv - 0.930) / 0.004 * 1.5))
                elif sv >= 0.920:
                    sv_gain = max(sv_gain, 1.8 + min(1.0, (sv - 0.920) / 0.005))
                elif sv >= 0.910:
                    sv_gain = max(sv_gain, 0.6)
                else:
                    sv_gain = 0.0
                sv_gain = min(GOALIE_SEASON_CAP_MINORS, sv_gain) * min(1.0, 0.10 + gp / 40.0)
                gain = max(gain * 0.7, sv_gain)
                reason = f"AHL goalie, {sv:.3f} save percentage"
    else:
        surplus = getattr(player, "_dev_season_points_surplus", None)
        try:
            surplus_f = float(surplus) if surplus is not None else 0.0
        except (TypeError, ValueError):
            surplus_f = 0.0
        if _is_goalie(player):
            save = sv if sv is not None else _goalie_save_fraction(player)
            if save is None:
                gain = 0.0
                reason = "goalie season without a save percentage yet"
            else:
                # .905 is the league. Each chunk above it is a real year.
                # Goalies were climbing several overall a season on an ordinary
                # .915; the same save percentage now moves them less.
                # .905 is the league. A save percentage over a handful of starts is noise:
                # the season counts in full at 25+ games. Young goalies with a big year
                # still boom (up to ~+4); veterans don't climb on one hot stretch.
                weight = min(1.0, max(0.25, gp / 25.0))
                gain = (save - 0.905) / 0.022
                if age <= 26 and save >= 0.925 and gp >= 15:
                    gain = max(gain, 1.2 + (save - 0.925) / 0.012)
                gain *= weight
                if age >= 34:
                    gain = min(gain, 0.5 if save < 0.925 else 1.0)
                elif age >= 31:
                    gain = min(gain, 1.5)
                gain = min(gain, GOALIE_SEASON_CAP_NHL)
                reason = f"goalie save percentage {save:.3f} over {gp} games"
        else:
            # The line moves with the job, the team, the on-ice results and
            # how the player feels. Points are still the main number.
            no_line = surplus is None or (gp < 8 and abs(surplus_f) < 1.0)
            if no_line:
                if _player_is_happy(player):
                    gain = 0.8
                    reason = "no games yet, morale is high"
                elif _get_player_morale(player) < 0.35:
                    gain = -0.8
                    reason = "no games yet, morale is low"
                else:
                    gain = 0.0
                    reason = "NHL season has no line to judge yet"
            else:
                judged = _flexible_surplus(player, surplus_f)
                gain = judged / 16.0
                if age <= 22 and judged > 16.0:
                    # A kid who runs far past his role has a true breakout; few seasons get here.
                    gain += (judged - 16.0) / 8.0
                reason = f"NHL season, {surplus_f:+.0f} points versus a line that fits the role"
            if age <= 25 and sheltered_positive_season(player) and ovr < 86 and surplus_f >= -4:
                gain = max(gain, (1.2 if age <= 21 else 0.7) * _season_share(player, gp, "nhl"))
                reason = "positive year in a depth role"
            if not no_line and surplus_f > -20.0:
                _floor = _runway_development_floor(player, age, gap, gp, "nhl")
                if _floor > gain:
                    gain = _floor
                    reason = "young player with room, developing through NHL games"
            if (not no_line) and surplus_f > -1.0 and surplus_f < 8.0 and _player_is_happy(player) and gain < 0.8:
                # Being content does not make a 30-year-old better every year.
                gain = max(gain, 0.6 if age <= 25 else 0.2)
                reason = "flat year, morale is high"
            form, form_n = rolling_form_score(player)
            really_bad = (not no_line) and surplus_f <= -28.0
            continuous_bad = form_n >= 2 and form < -0.15 and surplus_f < -8.0
            if really_bad:
                gain = min(gain, -2.0)
                reason = "one really bad season"
            elif continuous_bad:
                gain = min(gain, -1.0)
                reason = "another bad season in a row"
            great_year = (not no_line) and (surplus_f >= 12.0 or gain >= 1.0)
            if age >= 36 and great_year:
                gain = max(gain, 0.0)
                reason = "great year cancels the age drop, " + reason
            elif age >= 36 and gain > -0.5:
                gain = min(gain, -0.5)
                reason = "age raises the drop, the season did not buy it off"
            elif age >= 34 and surplus_f < 12 and not great_year:
                gain = min(gain, 0.6)
            gain = max(-6.0, min(NHL_BREAKOUT_CAP if age <= 22 else NHL_SEASON_CAP, gain))

    if _is_goalie(player) and gain < 0.0:
        gain = 0.0
        reason = "a poor save percentage does not lower the goalie"

    # Franchise Command sliders: growth speed, slump penalty, aging, prospects, goalies.
    if gain > 0.0:
        if _is_goalie(player):
            gain *= _cmd_knob("goalie_growth", 1.0)
        elif level in ("rights", "ahl", "echl"):
            gain *= _cmd_knob("prospect_growth", 1.0)
        else:
            gain *= _cmd_knob("prog_growth", 1.0)
    elif gain < 0.0:
        gain *= _cmd_knob("prog_decline", 1.0)
        if age >= 31:
            gain *= _cmd_knob("aging_curve", 1.0)
    # A full year beside him is its own development. It does not replace a boom.
    try:
        from app.sim_engine.progression.transcendent_gravity import linemate_growth

        _beside = int(getattr(player, "_games_beside_transcendent", 0) or 0)
        _aura = linemate_growth(player, games=_beside)
    except Exception:
        _aura = 0.0
    if _aura and gain < 4.0:
        gain += _aura
        reason = f"{reason}; the year beside him counted"
    # Prospects can still boom; NHL roster stays tighter.
    if level in ("rights", "ahl", "echl"):
        gain = max(-2.0, min(PROSPECT_SEASON_CAP, gain))
    else:
        gain = max(-8.0, min(8.0, gain))

    if gain > 0.0:
        from app.sim_engine.progression.league_level import soften_gain

        # From where he began the season, so the target does not move as he climbs.
        _mark = _season_start_display(player)
        _worth = soften_gain(_mark if _mark is not None else float(ovr), float(gain), age)
        if _worth < gain - 0.5:
            reason = f"{reason}; growth slows this high at {age}"
        gain = _worth

    try:
        setattr(player, "_season_growth_context", {
            "level": level,
            "gain": round(float(gain), 2),
            "reason": reason,
        })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"level": level, "gain": float(gain), "reason": reason, "has_line": gp >= 8}


def offseason_growth_points(player: Any) -> float:
    """Overall the summer adds, on top of whatever the season already paid.

    A good year is worth another point or two once the games stop. A flat
    year for a young player is worth a point of summer work. A bad year
    and a 36-year-old do not get a second raise.
    """
    age = _get_player_age(player)
    season_id = getattr(player, "_active_dev_season", None)
    if season_id is not None and getattr(player, "_offseason_growth_season", None) == season_id:
        return 0.0
    gain = float(season_growth_context(player).get("gain") or 0.0)
    gp, _, _ = _season_counting_line(player)
    if gain < 0.0:
        return 0.0
    extra = 0.0
    if gain >= BOOM_BASE:
        # Boom seasons already paid the boom; summer does not stack another raise.
        extra = 0.0
    elif gain >= 0.5 and age <= 28:
        # Good / alright years still get a summer bump, capped so the year stays honest.
        extra = max(0.5, min(1.0, gain * 0.35))
    elif gain >= 0.0 and gp >= 25 and age <= 23:
        extra = 0.5
    if _is_goalie(player):
        extra *= 0.5  # goalie years are noisier; the summer doesn't double down on one
    return float(extra) * max(0.0, _cmd_knob("offseason_growth", 1.0))


def season_gain_cap_points(player: Any) -> float:
    """Overall this season has earned. Kept as the number the other systems share."""
    return max(0.0, float(season_growth_context(player).get("gain") or 0.0))


def _season_start_display(player: Any) -> Optional[float]:
    """The overall he carried into this season, or None when it was not marked."""
    for name in ("season_start_ovr", "_season_start_ovr"):
        raw = getattr(player, name, None)
        if raw is not None:
            try:
                return float(raw) if float(raw) > 1.5 else float(raw) * 99.0
            except (TypeError, ValueError):
                continue
    return None


def _season_ovr_gained(player: Any) -> float:
    """Overall already added this season, from the October mark when we have one."""
    start = getattr(player, "season_start_ovr", None)
    if start is None:
        start = getattr(player, "_season_start_ovr", None)
    if start is not None:
        try:
            from app.sim_engine.entities.player import display_rating, player_current_ovr_01

            now = int(round(display_rating(player_current_ovr_01(player))))
            return float(now - int(start))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)


def _season_gain_room(player: Any) -> float:
    return float(season_gain_cap_points(player) - _season_ovr_gained(player))


def sheltered_positive_season(player: Any) -> bool:
    """A young depth player who is helping without a scorer's points.

    Third-pair and bottom-six jobs do not produce a top-line scoresheet.
    Plus-minus, possession, expected goals and on-ice goal share are the
    evidence that the year was a good one.
    """
    if _get_player_age(player) > 24:
        return False
    if _get_games_played(player) < 20:
        return False
    if not _sheltered_depth_role(player):
        return False
    gp = _get_games_played(player)
    credit = (
        defense_impact_point_credit(player, gp)
        if _is_defense(player)
        else forward_impact_point_credit(player, gp)
    )
    pm = _stamped_float(player, "_dev_plus_minus")
    xgf = _stamped_float(player, "_dev_xgf_pct")
    gf_on = _stamped_float(player, "_dev_gf_on")
    ga_on = _stamped_float(player, "_dev_ga_on")
    share = None
    if gf_on is not None and ga_on is not None and (gf_on + ga_on) > 0:
        share = gf_on / (gf_on + ga_on)
    if pm is None and xgf is None and share is None and credit == 0.0:
        return False
    if pm is not None and pm >= 0:
        return True
    if xgf is not None and xgf >= 0.50:
        return True
    if share is not None and share >= 0.50:
        return True
    return credit >= 2.0


def _lift_sheltered_potential(player: Any) -> int:
    """Depth seasons move overall. They do not hand out potential."""
    del player
    return 0


def prime_age_great_season(player: Any) -> bool:
    """A 28-to-35-year-old who is clearly above the line for his overall.

    Twelve points clear of the expectation, or a production score that far
    above the deployment line, is the same bar the year-end pass calls a
    career year. Ordinary seasons do not qualify.
    """
    age = _get_player_age(player)
    if age < 28 or age > 35:
        return False
    gp = _get_games_played(player)
    if gp < 20:
        return False
    pts = getattr(player, "_dev_season_points", None)
    if pts is not None:
        try:
            if season_points_surplus_vs_expectation(player, int(pts), gp) >= 12.0:
                return True
        except (TypeError, ValueError):
            pass
    stamped = getattr(player, "_dev_season_points_surplus", None)
    if stamped is not None:
        try:
            if float(stamped) >= 12.0:
                return True
        except (TypeError, ValueError):
            pass
    prod = _safe_attr_float(
        player,
        ["production_score", "recent_performance_score", "points_signal", "production"],
        -1.0,
    )
    if prod >= 0.0:
        expected = _expected_production_score_for_deployment(player, _get_player_ovr_0_100(player))
        if prod - expected >= 0.08:
            return True
    return False


def season_points_surplus_vs_expectation(
    player: Any, actual_pts: int, gp: int, *, expected: Optional[float] = None
) -> float:
    """``expected`` is ``expected_season_points_for_player`` when the caller already has it."""
    if expected is None:
        expected = expected_season_points_for_player(player, gp)
    raw = float(actual_pts) - expected
    if _is_goalie(player):
        return raw
    if _is_defense(player):
        # Scoring is a small slice of a defenceman's rating. The rest is the
        # defensive result: plus-minus, blocks, goals against, possession.
        pw = _cmd_knob("production_weight", 1.0)
        result = raw * _defense_point_weight(player) * _cmd_knob("defense_point_credit", 1.0) * pw + defense_impact_point_credit(player, gp)
        if result < 0.0 and _hard_matchup_role(player):
            result *= 0.50
        return result
    credit = forward_impact_point_credit(player, gp)
    # Points are one part of a forward's year. A strong two-way, power-play,
    # or penalty-kill season covers the rest, so the miss is not the whole story.
    point_weight = (0.45 if credit >= 8.0 else 0.75) * _cmd_knob("production_weight", 1.0)
    result = raw * point_weight + credit
    # A modest miss against the hardest matchups is not a bad year.
    if result < 0.0 and _hard_matchup_role(player):
        result *= 0.50
    return result


# ---------------------------------------------------------------------------
# Career stage — franchise-readable lifecycle bucket
# ---------------------------------------------------------------------------

def determine_development_career_stage(player: Any) -> str:
    """
    Return one of: prospect, young_nhl_player, emerging_core, prime,
    veteran, declining, late_career.
    Goalies mature slightly later; uses NHL GP when available.
    """
    age = _get_player_age(player)
    gp = _get_games_played(player)
    ovr = _get_player_ovr_0_100(player)
    pot = _get_player_potential(player) * 100.0
    goalie = _is_goalie(player)
    defense = _is_defense(player)

    late_threshold = 24 if goalie else (23 if defense else 22)
    young_cutoff = 22 if goalie else 21

    if age >= 38:
        return STAGE_LATE_CAREER
    if age >= 35:
        return STAGE_DECLINING
    if age >= 32:
        return STAGE_VETERAN
    if 25 <= age <= 31:
        if ovr >= 78 and pot >= 80:
            return STAGE_EMERGING_CORE if age <= 27 else STAGE_PRIME
        return STAGE_PRIME
    if age <= young_cutoff:
        if gp >= 10:
            return STAGE_YOUNG_NHL
        return STAGE_PROSPECT
    if age <= late_threshold + 2:
        return STAGE_YOUNG_NHL
    if age <= 24:
        return STAGE_YOUNG_NHL
    if ovr >= 76 and pot >= 78:
        return STAGE_EMERGING_CORE
    return STAGE_YOUNG_NHL


# ---------------------------------------------------------------------------
# NHL readiness — 0–100 call-up readiness estimate
# ---------------------------------------------------------------------------

def calculate_nhl_readiness_score(player: Any, context: Optional[Any] = None) -> float:
    """
    0–100 NHL readiness. Goalies face stricter gates; D mature slightly later.
  Attaches player.nhl_readiness when possible.
    """
    age = _get_player_age(player)
    ovr = _get_player_ovr_0_100(player)
    pot = _get_player_potential(player) * 100.0
    morale = _get_player_morale(player)
    gp = _get_games_played(player)
    role = _get_player_role(player)
    dev_type = _get_player_dev_type(player)
    goalie = _is_goalie(player)
    defense = _is_defense(player)

    score = ovr * 0.62 + (pot - ovr) * 0.18 + morale * 12.0
    score += min(8.0, gp * 0.12)

    if role and any(k in role for k in ("elite", "top_line", "top_4", "starter")):
        score += 6.0
    elif role and any(k in role for k in ("depth", "scratch", "press", "prospect")):
        score -= 4.0

    if dev_type in ("elite", "steal"):
        score += 4.0
    elif dev_type == "late_bloomer" and age >= 22:
        score += 3.0
    elif dev_type == "bust":
        score -= 6.0

    # Age curves — goalies get grace under 23; D slightly later
    if goalie:
        if age < 21:
            score -= 8.0
        elif age < 23:
            score -= 3.0
        elif age >= 30:
            score += 2.0
    elif defense:
        if age < 20:
            score -= 6.0
        elif age < 22:
            score -= 2.0
    else:
        if age < 19:
            score -= 7.0
        elif age < 20:
            score -= 3.0

    if context is not None:
        ctx_bonus = _safe_float(getattr(context, "readiness_bonus", 0), 0)
        score += ctx_bonus

    score = _clamp(score, 0.0, 100.0)
    _safe_setattr(player, "nhl_readiness", round(score, 1))
    return score


def update_player_nhl_eta(player: Any) -> int:
    """Recompute years-to-NHL-arrival from current readiness/ability.

    Distinct from potential (ceiling) and from nhl_readiness (0–100 now-score).
    Shortens when development accelerates; lengthens on stalls / young goalies.
    Established NHL players are stamped as 0 with a status label.
    """
    readiness = _safe_float(getattr(player, "nhl_readiness", 0), 0.0)
    if 0.0 < readiness <= 1.5:
        readiness *= 100.0
    age = _get_player_age(player)
    ovr = _get_player_ovr_0_100(player)
    gp = _get_games_played(player)
    goalie = _is_goalie(player)
    status = str(getattr(player, "status", "") or getattr(player, "prospect_status", "") or "").lower()

    if status in ("nhl", "active") and gp >= 40:
        years, label = 0, "NHL regular"
    elif status in ("nhl", "active") and gp >= 10:
        years, label = 0, "NHL depth"
    elif readiness >= 78 and age >= 18 and ovr >= 74:
        years, label = 0, "Now"
    elif readiness >= 70 or (ovr >= 72 and age >= 19):
        years, label = 1, "1Y"
    elif readiness >= 58 or ovr >= 66:
        years, label = 2, "2Y"
    elif readiness >= 48 or ovr >= 60:
        years, label = 3, "3Y"
    else:
        years, label = 4, "4Y+"

    if goalie and years < 4 and label not in ("NHL regular", "NHL depth"):
        years = min(4, int(years) + 1)
        label = {0: "Now", 1: "1Y", 2: "2Y", 3: "3Y"}.get(years, "4Y+")

    if age <= 17 and years < 2:
        years, label = 2, "2Y"
    if age <= 16:
        years, label = max(years, 3), "3Y"

    prev = getattr(player, "nhl_eta", None)
    try:
        prev_i = int(prev) if prev is not None else None
    except (TypeError, ValueError):
        prev_i = None
    # One-step drift per season so ETA does not teleport after a single pulse.
    if prev_i is not None and label not in ("NHL regular", "NHL depth"):
        if years < prev_i:
            years = max(years, prev_i - 1)
        elif years > prev_i:
            years = min(years, prev_i + 1)
        label = {0: "Now", 1: "1Y", 2: "2Y", 3: "3Y"}.get(years, "4Y+")

    _safe_setattr(player, "nhl_eta", int(years))
    _safe_setattr(player, "nhl_eta_label", str(label))
    return int(years)


# ---------------------------------------------------------------------------
# Development fit — environment / role match
# ---------------------------------------------------------------------------

def _development_fit_label(
    score: float,
    player: Any,
    career_stage: str,
    readiness: float,
) -> str:
    age = _get_player_age(player)
    gp = _get_games_played(player)
    role = _get_player_role(player)

    if score >= 85:
        return "Perfect Fit"
    if score >= 70:
        return "Good Fit"
    if age <= 22 and gp >= 40 and readiness < 55:
        return "Being Rushed"
    if career_stage == STAGE_PROSPECT and readiness < 45 and gp > 5:
        return "Wrong Level"
    if any(k in role for k in ("fourth", "depth", "scratch", "press")) and career_stage in (
        STAGE_YOUNG_NHL,
        STAGE_EMERGING_CORE,
    ):
        return "Needs Bigger Role"
    if str(getattr(player, "_dev_last_phase", "") or "") == "STALL":
        return "Stalled Risk"
    if score < 40:
        return "Wrong Level"
    if score < 55:
        return "Needs Bigger Role"
    return "Good Fit"


def calculate_development_fit_score(player: Any, context: Optional[Any] = None) -> float:
    """
    0–100 estimate of whether the player is in the right development environment.
    Attaches development_fit_score and development_fit_label.
    """
    _get_player_age(player)
    gp = _get_games_played(player)
    morale = _get_player_morale(player)
    role = _get_player_role(player)
    ovr = _get_player_ovr_0_100(player)
    pot = _get_player_potential(player) * 100.0
    headroom = max(0.0, pot - ovr)
    career_stage = str(
        getattr(player, "development_career_stage", "")
        or determine_development_career_stage(player)
    )
    dev_type = _get_player_dev_type(player)
    adj = _safe_int(getattr(player, "_nhl_adjustment_years_remaining", 0), 0)
    env_g = _safe_float(getattr(player, "_dev_env_growth_mult", 1.0), 1.0)

    score = 52.0
    score += headroom * 0.22
    score += morale * 18.0
    score += (env_g - 1.0) * 22.0

    if any(k in role for k in ("elite", "top_line", "top_4", "starter")):
        score += 12.0
    elif any(k in role for k in ("middle", "middle_6")):
        score += 6.0
    elif any(k in role for k in ("fourth", "depth", "scratch")):
        score -= 10.0

    if gp >= 55:
        score += 5.0
    elif gp < 15 and career_stage in (STAGE_YOUNG_NHL, STAGE_EMERGING_CORE):
        score -= 4.0

    if adj > 0:
        score -= adj * 4.0
    if dev_type == "bust":
        score -= 8.0
    elif dev_type in ("elite", "steal"):
        score += 4.0

    if career_stage == STAGE_PROSPECT and gp > 20:
        score -= 6.0
    if career_stage == STAGE_PRIME and gp < 30:
        score -= 3.0

    if context is not None:
        score += _safe_float(getattr(context, "fit_bonus", 0), 0)

    score = _clamp(score, 0.0, 100.0)
    readiness = _safe_float(getattr(player, "nhl_readiness", 0), 0)
    if readiness <= 0:
        readiness = calculate_nhl_readiness_score(player, context)

    label = _development_fit_label(score, player, career_stage, readiness)
    _safe_setattr(player, "development_fit_score", round(score, 1))
    _safe_setattr(player, "development_fit_label", label)
    return score


# ---------------------------------------------------------------------------
# Targeted attribute growth — position / playstyle aware
# ---------------------------------------------------------------------------

def _key_matches_any(key: str, patterns: Tuple[str, ...]) -> bool:
    kl = key.lower()
    return any(p in kl for p in patterns)


# Pattern groups → relative weight (group order matters: weights are summed in this order).
_GROWTH_PATTERN_GROUPS: Dict[str, Tuple[str, ...]] = {
    "shooting": ("shot", "shoot", "accuracy", "wrist", "slap", "release"),
    "passing": ("pass", "vision", "playmak"),
    "off_aware": ("offensive_aware", "off_aware", "offense_iq", "creativity"),
    "puck": ("puck_control", "handling", "deke", "dangle"),
    "physical": ("strength", "balance", "physical", "body", "fight", "hit"),
    "defense": ("defensive_aware", "def_aware", "stick_check", "block", "poke"),
    "skating": ("speed", "accel", "skating", "agility", "edge"),
    "faceoff": ("faceoff", "draw"),
    "stamina": ("stamina", "endurance", "condition"),
    "discipline": ("disciplin", "penalty"),
    "consistency": ("consist", "poise", "clutch", "pressure"),
    "iq": ("iq", "awareness", "anticipation", "read"),
    "glove": ("glove", "catch"),
    "blocker": ("blocker", "pad"),
    "rebound": ("rebound", "recovery"),
    "positioning": ("position", "angle", "depth"),
}

# rating key -> matching group names, in _GROWTH_PATTERN_GROUPS order. Keys come from a
# fixed schema, so this stays small; it replaces ~16 substring scans per key per call.
_GROWTH_KEY_GROUPS_CACHE: Dict[str, Tuple[str, ...]] = {}


def _growth_key_groups(key: str) -> Tuple[str, ...]:
    hit = _GROWTH_KEY_GROUPS_CACHE.get(key)
    if hit is None:
        hit = tuple(g for g, pats in _GROWTH_PATTERN_GROUPS.items() if _key_matches_any(key, pats))
        _GROWTH_KEY_GROUPS_CACHE[key] = hit
    return hit


def _playstyle_bucket(player: Any) -> str:
    style = str(
        getattr(player, "playstyle", "")
        or getattr(player, "archetype", "")
        or getattr(player, "_generated_profile", "")
        or getattr(player, "player_type", "")
        or ""
    ).lower().replace(" ", "_").replace("-", "_")
    if not style:
        if _is_goalie(player):
            return "goalie"
        if _is_defense(player):
            return "two_way_defenseman"
        return "two_way"
    return style


def distribute_growth_by_player_type(
    player: Any,
    total_growth: float,
    phase: str = "NORMAL",
) -> Dict[str, float]:
    """
    Return rating-key → delta map. Fuzzy-matches keys; uniform fallback if no keys match.
    """
    ratings = getattr(player, "ratings", None)
    if not ratings or not isinstance(ratings, dict) or not ratings:
        return {}

    style = _playstyle_bucket(player)
    goalie = _is_goalie(player)
    defense = _is_defense(player)

    # Style → group weights (higher = more growth share). Archetype beats position bucket.
    weight_map: Dict[str, float] = {}
    if goalie:
        weight_map = {
            "rebound": 1.25, "glove": 1.2, "blocker": 1.15, "positioning": 1.2,
            "consistency": 1.1, "iq": 0.9, "skating": 0.5,
        }
    elif "sniper" in style or "shooter" in style:
        weight_map = {"shooting": 1.3, "off_aware": 1.05, "puck": 0.95, "skating": 0.9}
        if defense:
            weight_map["defense"] = 0.75
    elif "playmaker" in style or "play_maker" in style:
        weight_map = {"passing": 1.3, "off_aware": 1.15, "puck": 1.1, "shooting": 0.85}
        if defense:
            weight_map["defense"] = 0.82
    elif "power" in style:
        weight_map = {"physical": 1.25, "puck": 1.05, "shooting": 0.95, "skating": 1.1}
    elif "grinder" in style or "enforcer" in style:
        weight_map = {
            "physical": 1.2, "defense": 1.1, "stamina": 1.1, "discipline": 1.05,
            "shooting": 0.8,
        }
    elif defense:
        if "offensive" in style:
            weight_map = {
                "passing": 1.2, "off_aware": 1.15, "skating": 1.1, "puck": 1.05,
                "shooting": 0.95, "defense": 0.85,
            }
        elif "defensive" in style or "stay_at_home" in style:
            weight_map = {
                "defense": 1.25, "physical": 1.1, "discipline": 1.05,
                "skating": 0.9, "shooting": 0.7,
            }
        else:
            weight_map = {
                "defense": 1.1, "skating": 1.05, "passing": 1.0, "off_aware": 0.95,
                "physical": 0.95,
            }
    else:
        weight_map = {
            "defense": 1.05, "off_aware": 1.05, "faceoff": 1.0, "skating": 1.0,
            "passing": 0.95,
        }

    key_weights: Dict[str, float] = {}
    try:
        from app.sim_engine.entities.ratings_model import skill_keys as _skill_keys

        _growable = set(_skill_keys(ratings, getattr(getattr(player, "identity", None), "position", None) or getattr(player, "position", "")))
    except Exception:
        _growable = set(ratings.keys())
    for k in ratings.keys():
        # Ratings model v2: character, durability and other traits do not grow with skill.
        if k not in _growable:
            continue
        w = 0.35  # baseline so every attribute gets some growth
        for group in _growth_key_groups(k):
            w += weight_map.get(group, 0.65)
        key_weights[k] = w

    total_w = sum(key_weights.values()) or 1.0
    phase_up = str(phase or "NORMAL").upper()
    sign = -1.0 if phase_up == "REGRESSION" or total_growth < 0 else 1.0
    magnitude = abs(total_growth)

    if phase_up == "STALL":
        magnitude *= 0.12
    elif phase_up == "SPIKE":
        magnitude *= 1.0  # already baked into total_growth
    elif phase_up == "REGRESSION":
        magnitude = max(magnitude, 0.05)

    deltas: Dict[str, float] = {}
    for k, w in key_weights.items():
        share = w / total_w
        # Spread over the keys that actually grow (traits are excluded above).
        deltas[k] = sign * magnitude * share * len(key_weights)

    if not deltas:
        per = total_growth / max(1, len(ratings))
        for k in ratings:
            deltas[k] = per

    return deltas


def _apply_rating_deltas(player: Any, deltas: Dict[str, float]) -> float:
    """Apply deltas to player.ratings; return net OVR-scale movement estimate."""
    ratings = getattr(player, "ratings", None)
    if not ratings or not isinstance(ratings, dict):
        return 0.0
    applied = 0.0
    for k, d in deltas.items():
        if k not in ratings:
            continue
        before = _safe_float(ratings[k], 50)
        after = _clamp_rating(before + d)
        ratings[k] = after
        applied += after - before
    return applied / max(1, len(deltas))


# ---------------------------------------------------------------------------
# Prime refinement — small polish for established players
# ---------------------------------------------------------------------------

def apply_prime_refinement(player: Any, context: Optional[Any] = None) -> None:
    """
    Ages ~25–31: tiny consistency / awareness / poise bumps — not prospect-level growth.
    """
    stage = str(
        getattr(player, "development_career_stage", "")
        or determine_development_career_stage(player)
    )
    age = _get_player_age(player)
    if stage not in (STAGE_PRIME, STAGE_EMERGING_CORE) and not (25 <= age <= 31):
        return

    ratings = getattr(player, "ratings", None)
    if not ratings or not isinstance(ratings, dict):
        return

    polish_patterns = (
        "consist", "poise", "aware", "disciplin", "leadership",
        "iqm", "clutch", "pressure", "composure",
    )
    bump = 0.035 + 0.015 * _get_player_morale(player)
    touched = 0
    for k in list(ratings.keys()):
        if _key_matches_any(k, polish_patterns):
            ratings[k] = _clamp_rating(_safe_float(ratings[k], 50) + bump)
            touched += 1
    if touched:
        _safe_setattr(player, "_prime_refinement_applied", True)


# ---------------------------------------------------------------------------
# Veteran decline profile — metadata for UI / narrative (does not replace regression.py)
# ---------------------------------------------------------------------------

def calculate_age_decline_profile(player: Any) -> str:
    """
    Classify likely decline style for veterans. Attaches player.decline_profile.
    """
    age = _get_player_age(player)
    if age < 30:
        profile = "graceful_aging"
    else:
        wear = 0.0
        health = getattr(player, "health", None)
        if health is not None:
            wear = _safe_float(getattr(health, "wear_and_tear", 0), 0)
        morale = _get_player_morale(player)
        gp = _get_games_played(player)
        chem = getattr(player, "chemistry_profile", None)
        leadership = 0.5
        if isinstance(chem, dict):
            leadership = _safe_float(chem.get("leadership", 50), 50) / 100.0

        inj_hist = []
        if health is not None and hasattr(health, "injury_history"):
            inj_hist = getattr(health, "injury_history", []) or []

        if age >= 36 and wear > 0.45:
            profile = "hard_decline"
        elif len(inj_hist) >= 3 or wear > 0.55:
            profile = "injury_decline"
        elif _is_goalie(player) and age >= 33:
            profile = "graceful_aging"
        elif leadership >= 0.72 and morale >= 0.55 and age >= 34:
            profile = "mentor_veteran"
        elif wear > 0.35 or gp > 75:
            profile = "physical_decline"
        elif age >= 33:
            profile = "skating_decline"
        else:
            profile = "graceful_aging"

    _safe_setattr(player, "decline_profile", profile)
    return profile


# ---------------------------------------------------------------------------
# Trend labels & recommendations
# ---------------------------------------------------------------------------

def _compute_development_trend(
    player: Any,
    dev_phase: str,
    net_growth: float,
    career_stage: str,
    dev_type: str,
) -> str:
    phase = str(dev_phase or "NORMAL").upper()
    bust_p = _safe_float(getattr(player, "_bust_pressure", 0), 0)
    if phase == "SPIKE" or net_growth >= 1.2:
        return "Breakout"
    if phase == "REGRESSION" or net_growth <= -0.8:
        return "Declining"
    if phase == "STALL":
        return "Stalled"
    if net_growth >= 0.35:
        return "Rising"
    if dev_type == "late_bloomer" and career_stage in (STAGE_YOUNG_NHL, STAGE_PROSPECT):
        return "Rising"
    if bust_p >= 0.5:
        return "Regression Risk"
    return "Stable"


def generate_development_recommendation(
    player: Any,
    career_stage: str,
    readiness: float,
    fit_score: float,
    trend: str,
    decline_profile: Optional[str] = None,
) -> str:
    age = _get_player_age(player)
    gp = _get_games_played(player)
    _get_player_role(player)
    fit_label = str(getattr(player, "development_fit_label", "") or "")
    goalie = _is_goalie(player)

    if trend in ("Declining", "Regression Risk"):
        return "Monitor regression risk"
    if fit_label == "Being Rushed" or (age <= 21 and gp >= 35 and readiness < 50):
        return "Sheltered NHL minutes recommended"
    if fit_label in ("Needs Bigger Role", "Stalled Risk"):
        return "Needs bigger role"
    if career_stage == STAGE_PROSPECT and readiness < 55:
        return "Keep in AHL top role"
    if readiness >= 72 and trend in ("Rising", "Breakout"):
        return "Ready for NHL call-up"
    if career_stage in (STAGE_PRIME, STAGE_EMERGING_CORE) and "power" in _playstyle_bucket(player):
        return "Increase special teams usage"
    if decline_profile in ("physical_decline", "injury_decline", "hard_decline") and age >= 32:
        return "Reduce veteran workload"
    if decline_profile == "mentor_veteran":
        return "Assign mentor role"
    if goalie and age < 23 and readiness < 60:
        return "Do not rush"
    if fit_label == "Wrong Level":
        return "Keep in AHL top role"
    return "Monitor progression"


def _report_headline(
    dev_phase: str,
    trend: str,
    career_stage: str,
    fit_label: str,
    readiness: float,
) -> str:
    phase = str(dev_phase or "NORMAL").upper()
    if phase == "SPIKE" or trend == "Breakout":
        return "AHL breakout has improved NHL readiness."
    if fit_label == "Being Rushed":
        return "Being rushed into NHL minutes too early."
    if fit_label == "Needs Bigger Role":
        return "Strong fit, but needs bigger offensive role."
    if trend == "Stalled" or phase == "STALL":
        return "Development stalled this cycle."
    if career_stage in (STAGE_PRIME, STAGE_EMERGING_CORE) and phase == "NORMAL":
        return "Prime player refined two-way details."
    if trend == "Declining":
        return "Veteran skating decline risk increasing."
    if readiness >= 70:
        return "NHL readiness trending up."
    return "Steady development year."


def _attach_structured_dev_report(
    player: Any,
    *,
    report_type: str,
    dev_phase: str,
    trend: str,
    career_stage: str,
    readiness: float,
    fit_score: float,
    fit_label: str,
    decline_profile: Optional[str],
    reason: str,
    recommendation: str,
) -> None:
    headline = _report_headline(dev_phase, trend, career_stage, fit_label, readiness)
    report = {
        "type": report_type,
        "headline": headline,
        "trend": trend,
        "career_stage": career_stage,
        "nhl_readiness": round(readiness, 1),
        "development_fit_score": round(fit_score, 1),
        "development_fit_label": fit_label,
        "decline_profile": decline_profile,
        "reason": reason,
        "recommendation": recommendation,
    }
    _safe_setattr(player, "_dev_report_pending", report)
    _safe_setattr(player, "development_trend", trend)
    _safe_setattr(player, "career_stage", career_stage)
    _safe_setattr(player, "recommendation", recommendation)

    pname = (
        getattr(player, "name", None)
        or getattr(getattr(player, "identity", None), "name", None)
        or "Player"
    )
    line = (
        f"PROSPECT DEVELOPMENT REPORT: {pname} trend={trend} stage={career_stage} "
        f"readiness={readiness:.0f} fit={fit_label} phase={dev_phase} — {headline}"
    )
    _safe_setattr(player, "_dev_report_pending_line", line)


# ---------------------------------------------------------------------------
# Legacy helpers (preserved for existing callers)
# ---------------------------------------------------------------------------

def career_phase_for_age(age: int) -> str:
    if age <= 22:
        return PHASE_PROSPECT
    if age <= 25:
        return PHASE_EMERGING
    if age <= 30:
        return PHASE_PRIME
    if age <= 35:
        return PHASE_VETERAN
    return PHASE_DECLINING


def assign_career_phase_from_age(player: Any) -> str:
    ph = career_phase_for_age(_get_player_age(player))
    setattr(player, "career_phase", ph)
    if getattr(player, "trend", None) is None:
        setattr(player, "trend", "stable")
    if getattr(player, "_trend_remaining", None) is None:
        setattr(player, "_trend_remaining", 0)
    return ph


def tick_career_trend(player: Any) -> None:
    tr = int(getattr(player, "_trend_remaining", 0) or 0)
    if tr > 0:
        tr -= 1
        setattr(player, "_trend_remaining", tr)
    if tr <= 0:
        setattr(player, "trend", "stable")


def set_player_trend(player: Any, trend: str, seasons: int, rng: Any) -> None:
    setattr(player, "trend", str(trend).lower())
    if not isinstance(rng, random.Random):
        rng = random.Random()
    s = int(seasons) if seasons else int(rng.randint(1, 2))
    s = max(1, min(3, s))
    setattr(player, "_trend_remaining", s)


def career_arc_development_multiplier(phase: str) -> float:
    p = str(phase or "").lower()
    if p == PHASE_PROSPECT:
        return 1.22
    if p == PHASE_EMERGING:
        return 1.08
    if p == PHASE_PRIME:
        return 0.52
    if p == PHASE_VETERAN:
        return 0.32
    if p == PHASE_DECLINING:
        return 0.18
    return 1.0


def career_arc_decline_probability_multiplier(phase: str) -> float:
    p = str(phase or "").lower()
    if p == PHASE_EMERGING:
        return 0.2
    if p == PHASE_PRIME:
        return 0.45
    if p == PHASE_VETERAN:
        return 1.05
    if p == PHASE_DECLINING:
        return 1.42
    return 1.0


def _clamp_rating(x: float, lo: int = 20, hi: int = 99) -> int:
    return int(max(lo, min(hi, round(x))))


def _ovr(player: Any) -> float:
    return _get_player_ovr(player)


def _age(player: Any) -> int:
    return _get_player_age(player)


def _morale(player: Any) -> float:
    return _get_player_morale(player)


def _potential(player: Any) -> float:
    return _get_player_potential(player)


def _development_rate(player: Any) -> float:
    rate = getattr(player, "development_rate", None)
    if rate is not None:
        return float(rate)
    career = getattr(player, "career", None)
    if career is not None and hasattr(career, "breakout_probability"):
        return 0.4 + 0.3 * float(career.breakout_probability)
    return 0.5


def _games_played(player: Any) -> int:
    return _get_games_played(player)


def _safe_attr_float(player: Any, keys: List[str], default: float = 0.0) -> float:
    for k in keys:
        try:
            v = getattr(player, k, None)
        except Exception:
            v = None
        if v is None:
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    # ``None`` is a legitimate "not available" default (callers test for it). float(None)
    # raised here and the exception was swallowed upstream, so every prospect without a
    # stamped points surplus silently got zero development.
    return None if default is None else float(default)


def _safe_attr_int(player: Any, keys: List[str], default: int = 0) -> int:
    for k in keys:
        try:
            v = getattr(player, k, None)
        except Exception:
            v = None
        if v is None:
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return int(default)


def _assign_development_window(player: Any, rng: random.Random) -> str:
    cur = str(getattr(player, "_dev_window_type", "") or "").strip().lower()
    if cur:
        return cur
    dt = _get_player_dev_type(player)
    p = _potential(player)
    if dt == "late_bloomer":
        window = "late_bloomer"
    elif dt in ("elite", "steal") and p >= 0.86:
        window = rng.choices(["early_developer", "flash_prospect", "normal_developer"], [0.42, 0.22, 0.36], k=1)[0]
    elif dt == "slow":
        window = rng.choices(["long_project", "late_bloomer", "normal_developer"], [0.48, 0.30, 0.22], k=1)[0]
    else:
        window = rng.choices(
            ["early_developer", "normal_developer", "late_bloomer", "long_project", "raw_talent"],
            [0.20, 0.37, 0.22, 0.14, 0.07],
            k=1,
        )[0]
    setattr(player, "_dev_window_type", window)
    return window


def _development_window_multiplier(age: int, window: str) -> float:
    w = str(window or "").lower()
    if w == "early_developer":
        if age <= 21:
            return 1.18
        if age <= 24:
            return 1.0
        return 0.84
    if w == "normal_developer":
        if age <= 19:
            return 0.9
        if age <= 24:
            return 1.08
        return 0.92
    if w == "late_bloomer":
        if age <= 21:
            return 0.82
        if age <= 27:
            return 1.16
        return 0.94
    if w == "long_project":
        if age <= 20:
            return 0.88
        if age <= 28:
            return 1.07
        return 0.92
    if w == "flash_prospect":
        if age <= 21:
            return 1.22
        if age <= 24:
            return 0.96
        return 0.78
    if w == "raw_talent":
        if age <= 21:
            return 0.74
        if age <= 26:
            return 1.13
        return 0.94
    return 1.0


def _update_career_momentum(player: Any, *, net_growth: float, dev_phase: str) -> float:
    cur = float(getattr(player, "_career_momentum", 0.0) or 0.0)
    gp = _games_played(player)
    role = str(getattr(player, "role", "") or "").lower()
    injury_days = _safe_attr_int(player, ["injury_days", "injured_days", "_injury_days"], 0)
    role_stability = _safe_attr_float(player, ["role_stability", "_role_stability"], 0.5)
    toi_q = _safe_attr_float(player, ["toi_quality", "_toi_quality"], 0.5)
    scratches = _safe_attr_int(player, ["healthy_scratches", "_healthy_scratches"], 0)
    perf = _safe_attr_float(player, ["recent_performance_score", "points_signal", "production"], 0.5)

    delta = 0.0
    delta += max(-6.0, min(6.0, net_growth * 7.0))
    if dev_phase == "SPIKE":
        delta += 8.0
    elif dev_phase == "REGRESSION":
        delta -= 7.0
    elif dev_phase == "STALL":
        delta -= 3.0
    delta += max(-4.0, min(4.0, (perf - 0.5) * 12.0))
    delta += max(-3.0, min(3.0, (toi_q - 0.5) * 8.0))
    delta += max(-3.0, min(3.0, (role_stability - 0.5) * 8.0))
    if gp >= 70:
        delta += 1.6
    elif gp < 28:
        delta -= 2.6
    if scratches >= 15 and _get_player_age(player) <= 25:
        delta -= 3.0
    if injury_days >= 35:
        delta -= 3.5
    if any(x in role for x in ("top_line", "top_4", "elite", "starter")):
        delta += 1.8
    elif any(x in role for x in ("depth", "scratch", "press", "fourth")):
        delta -= 1.6

    nxt = max(-100.0, min(100.0, cur * 0.92 + delta))
    setattr(player, "_career_momentum", nxt)
    return nxt


def _infer_team_dev_window(team: Any) -> str:
    blob = " ".join(
        str(getattr(team, a, "") or "") for a in ("window", "gm_window", "strategy", "status", "archetype")
    ).lower()
    if any(x in blob for x in ("rebuild", "tank", "lottery")):
        return "rebuild"
    if any(x in blob for x in ("contend", "win_now", "powerhouse", "championship")):
        return "contender"
    return "neutral"


def prime_development_environment_for_rosters(teams: Optional[List[Any]], rng: Any) -> None:
    """
    Per-season: tag each roster player with team development environment multipliers.
    Called from run_sim before progression (same year as narrative apply).
    """
    if not teams or not isinstance(teams, list):
        return
    n_teams = max(1, len(teams))
    players: List[Any] = []
    pos_counts = {"C": 0, "D": 0, "G": 0}
    tier_counts = {"85+": 0, "80+": 0, "75+": 0}
    for tm in teams:
        for p in getattr(tm, "roster", None) or []:
            if getattr(p, "retired", False):
                continue
            players.append(p)
            ovr100 = _get_player_ovr_0_100(p)
            if ovr100 >= 85.0:
                tier_counts["85+"] += 1
            if ovr100 >= 80.0:
                tier_counts["80+"] += 1
            if ovr100 >= 75.0:
                tier_counts["75+"] += 1
            pos = _get_player_position(p)
            if pos in ("C",):
                pos_counts["C"] += 1
            elif pos in ("D", "LD", "RD"):
                pos_counts["D"] += 1
            elif pos in ("G",):
                pos_counts["G"] += 1

    # Soft ecosystem correction (not forced balancing).
    # If the league is talent-starved, increase growth opportunity slightly.
    # If overloaded, tighten growth conversion and raise congestion.
    t85 = 2.0 * n_teams
    t80 = 11.0 * n_teams
    t75 = 20.0 * n_teams
    d85 = (t85 - float(tier_counts["85+"])) / max(1.0, t85)
    d80 = (t80 - float(tier_counts["80+"])) / max(1.0, t80)
    d75 = (t75 - float(tier_counts["75+"])) / max(1.0, t75)
    scarcity_index = 0.42 * d85 + 0.38 * d80 + 0.20 * d75
    scarcity_index = max(-0.35, min(0.35, scarcity_index))
    # Stronger overload damping — prevents decade-long mean-OVR inflation when
    # the league already has too many 80+ skaters (soak OVR_DRIFT).
    league_growth_mult = max(0.82, min(1.08, 1.0 + 0.24 * scarcity_index))
    league_var_mult = max(0.88, min(1.10, 1.0 + 0.14 * scarcity_index))

    # Positional opportunity pressure (scarcity -> easier NHL runway).
    targets = {
        "C": 4.1 * n_teams,
        "D": 7.4 * n_teams,
        "G": 2.4 * n_teams,
    }
    pos_opportunity_mult = {}
    for k, tgt in targets.items():
        gap = (tgt - float(pos_counts.get(k, 0))) / max(1.0, tgt)
        gap = max(-0.45, min(0.45, gap))
        pos_opportunity_mult[k] = max(0.90, min(1.12, 1.0 + 0.14 * gap))

    for team in teams:
        tid_v = getattr(team, "team_id", None)
        if tid_v is None:
            tid_v = getattr(team, "id", None)
        tid = str(tid_v) if tid_v is not None else ""
        if tid == "":
            continue
        window = _infer_team_dev_window(team)
        pscore = float(getattr(team, "prospect_pipeline_score", 0.5) or 0.5)
        pscore = max(0.0, min(1.0, pscore))
        g_mult = 1.0
        v_mult = 1.0
        if window == "rebuild":
            g_mult *= 1.075
            v_mult *= 1.055
        elif window == "contender":
            # Contenders can still develop young players (coaching/linemates).
            # Opportunity vs environment is handled per-player below — do not
            # globally tax every rostered prospect with 0.925.
            g_mult *= 1.0
            v_mult *= 1.06
        g_mult *= 0.76 + 0.48 * pscore
        g_mult *= league_growth_mult
        v_mult *= league_var_mult
        g_mult = max(0.72, min(1.36, g_mult))
        v_mult = max(0.78, min(1.34, v_mult))
        roster = getattr(team, "roster", None) or []
        org_profile = "balanced"
        if window == "rebuild" and pscore >= 0.55:
            org_profile = "opportunity_driven"
        elif window == "contender" and pscore < 0.52:
            org_profile = "win_now_congested"
        elif pscore >= 0.62:
            org_profile = "development_strong"
        setattr(team, "org_development_profile", org_profile)
        top_sk = sorted(
            [x for x in roster if not getattr(x, "retired", False)],
            key=lambda x: _get_player_ovr_0_100(x),
            reverse=True,
        )[:5]
        star_count = sum(1 for x in top_sk if _get_player_ovr_0_100(x) >= 90.0)
        superstar_factor = max(0.0, min(1.0, star_count / 2.0))
        for p in roster:
            if getattr(p, "retired", False):
                continue
            ctx = getattr(p, "context", None)
            cid = str(getattr(ctx, "current_team_id", "") or "") if ctx is not None else ""
            if cid != tid:
                continue
            pos = _get_player_position(p)
            pos_key = "C" if pos == "C" else ("D" if pos in ("D", "LD", "RD") else ("G" if pos == "G" else ""))
            pos_mult = float(pos_opportunity_mult.get(pos_key, 1.0))
            teammate_boost = 1.0
            if pos_key in ("C", "D") and superstar_factor > 0:
                teammate_boost += 0.03 * superstar_factor
            elif pos_key not in ("G",) and superstar_factor > 0:
                teammate_boost += 0.05 * superstar_factor
            # Young players on contenders: coaching/linemates help, not hurt.
            age_p = _get_player_age(p)
            young_contender = 1.0
            if window == "contender" and age_p <= 23:
                young_contender = 1.06
            elif window == "contender" and age_p <= 26:
                young_contender = 1.02
            # Opportunity proxy from ice-time / role (separate from org environment).
            opp = _clamp(_ice_time_modifier(p), 0.70, 1.20)
            # Staff (backend league_operations): development coach for <=24, goalie coach for G.
            staff_mult = 1.0
            if age_p <= 24:
                staff_mult *= float(getattr(team, "_staff_dev_mult", 1.0) or 1.0)
            if pos_key == "G":
                staff_mult *= float(getattr(team, "_staff_goalie_dev_mult", 1.0) or 1.0)
            setattr(p, "_dev_env_team_window", window)
            setattr(p, "_dev_opportunity_score", round(float(opp), 3))
            setattr(
                p,
                "_dev_env_growth_mult",
                max(0.70, min(1.42, g_mult * pos_mult * teammate_boost * young_contender * (0.92 + 0.10 * (opp - 0.85)) * staff_mult)),
            )
            setattr(p, "_dev_env_variance_mult", max(0.76, min(1.38, v_mult * (1.0 + (pos_mult - 1.0) * 0.55))))
            setattr(p, "_org_development_profile", org_profile)


def _diminishing_stack(*factors: float) -> float:
    out = 1.0
    for x in factors:
        try:
            xf = float(x)
        except (TypeError, ValueError):
            xf = 1.0
        out *= max(0.52, min(1.52, xf))
    if out > 1.31:
        excess = out - 1.31
        out = 1.31 + (excess**0.78)
    return max(0.58, min(1.45, out))


def _dev_archetype_phase_roll(archetype: str, age: int, curve_hint: str, rng: random.Random) -> str:
    arch = (str(archetype or "").upper() or "SAFE_LOW_CEILING").strip()
    if not arch:
        arch = "SAFE_LOW_CEILING"
    ch = str(curve_hint or "").lower()
    stall = spike = reg = 0.09
    if arch == "FAST_RISER":
        stall, spike, reg = 0.085, 0.095, 0.028
        if age >= 21:
            stall, spike = 0.145, 0.055
    elif arch == "LATE_BLOOMER":
        stall, spike, reg = 0.155, 0.05, 0.038
        if 20 <= age <= 24:
            stall, spike = 0.105, 0.135
    elif arch == "HIGH_VARIANCE":
        stall, spike, reg = 0.115, 0.155, 0.075
    elif arch == "SAFE_LOW_CEILING":
        stall, spike, reg = 0.098, 0.048, 0.024
    elif arch == "ELITE_CEILING_VOLATILE":
        stall, spike, reg = 0.105, 0.125, 0.085
    elif arch == "STALLED_DEVELOPER":
        stall, spike, reg = 0.215, 0.035, 0.045
    else:
        stall, spike, reg = 0.11, 0.055, 0.03
    if ch == "slow":
        stall += 0.045
        spike = max(0.02, spike - 0.02)
    if ch == "boom_bust":
        spike += 0.045
        reg += 0.035
    # Goalies: higher variance in development phases
    if age >= 18 and arch in ("HIGH_VARIANCE", "ELITE_CEILING_VOLATILE", "LATE_BLOOMER"):
        spike += 0.012
        reg += 0.008
    stall = max(0.05, min(0.36, stall))
    spike = max(0.025, min(0.30, spike))
    reg = max(0.015, min(0.20, reg))
    u = rng.random()
    b1, b2, b3 = stall, stall + spike, stall + spike + reg
    if u < b1:
        return "STALL"
    if u < b2:
        return "SPIKE"
    if u < b3:
        return "REGRESSION"
    return "NORMAL"


def _lazy_assign_dev_archetype(player: Any, potential: float, rng: random.Random) -> str:
    """One-time spread when roster players never got engine pipeline archetypes (avoids all SAFE_LOW_CEILING)."""
    p = float(potential)
    if p >= 0.84:
        opts = [
            ("ELITE_CEILING_VOLATILE", 0.24),
            ("HIGH_VARIANCE", 0.18),
            ("FAST_RISER", 0.20),
            ("LATE_BLOOMER", 0.14),
            ("STALLED_DEVELOPER", 0.16),
            ("SAFE_LOW_CEILING", 0.08),
        ]
    elif p >= 0.72:
        opts = [
            ("HIGH_VARIANCE", 0.18),
            ("FAST_RISER", 0.17),
            ("LATE_BLOOMER", 0.17),
            ("STALLED_DEVELOPER", 0.15),
            ("ELITE_CEILING_VOLATILE", 0.14),
            ("SAFE_LOW_CEILING", 0.10),
        ]
    elif p >= 0.58:
        opts = [
            ("LATE_BLOOMER", 0.20),
            ("HIGH_VARIANCE", 0.18),
            ("FAST_RISER", 0.15),
            ("STALLED_DEVELOPER", 0.16),
            ("SAFE_LOW_CEILING", 0.12),
            ("ELITE_CEILING_VOLATILE", 0.10),
        ]
    else:
        opts = [
            ("LATE_BLOOMER", 0.22),
            ("HIGH_VARIANCE", 0.18),
            ("STALLED_DEVELOPER", 0.18),
            ("SAFE_LOW_CEILING", 0.14),
            ("FAST_RISER", 0.12),
            ("ELITE_CEILING_VOLATILE", 0.09),
        ]
    names = [n for n, _ in opts]
    weights = [w for _, w in opts]
    s = sum(weights) or 1.0
    wn = [x / s for x in weights]
    return str(rng.choices(names, weights=wn, k=1)[0])


def _ice_time_modifier(player: Any, *, full_season: bool = False) -> float:
    """Higher role / opportunity = higher development runway.

    full_season=True scores the role as if the season were complete (the
    dossier outlook): the games-played tiers below are a season-end weight,
    and mid-season they made every top-liner read 0.55x.
    """
    gp = _games_played(player)
    role = getattr(player, "role", None) or ""
    # Roles arrive as "Top Line" / "Top Pair" as well as top_line: normalise.
    role_low = str(role).lower().replace(" ", "_").replace("-", "_")
    if any(tag in role_low for tag in ("elite", "top_line", "top_4", "top_pair", "first_line", "first_pair", "starter", "1st")):
        base = 1.2
    elif "middle" in role_low:
        base = 1.0
    else:
        base = 0.85
    toi_q = _safe_attr_float(player, ["toi_quality", "_toi_quality", "avg_toi_quality"], 0.5)
    pp_u = _safe_attr_float(player, ["pp_usage", "_pp_usage"], 0.0)
    pk_u = _safe_attr_float(player, ["pk_usage", "_pk_usage"], 0.0)
    scratches = _safe_attr_int(player, ["healthy_scratches", "_healthy_scratches"], 0)
    role_stability = _safe_attr_float(player, ["role_stability", "_role_stability"], 0.5)
    base *= max(0.78, min(1.24, 0.82 + toi_q * 0.36))
    base *= max(0.86, min(1.16, 0.92 + (pp_u * 0.16 + pk_u * 0.08)))
    base *= max(0.80, min(1.12, 0.88 + role_stability * 0.24))
    if _get_player_age(player) <= 25:
        if scratches >= 10:
            base *= 0.90
        if scratches >= 20:
            base *= 0.84
    if full_season or gp >= 70:
        return base * 1.0
    if gp >= 50:
        return base * 0.9
    if gp >= 30:
        return base * 0.75
    return base * 0.6


def _finalize_development_metadata(
    player: Any,
    *,
    dev_phase: str,
    net_growth: float,
    archetype: str,
    report_type: str,
    reason: str,
) -> None:
    """Attach scores, trend, structured report — safe even when no rating growth occurred."""
    career_stage = determine_development_career_stage(player)
    _safe_setattr(player, "development_career_stage", career_stage)
    readiness = calculate_nhl_readiness_score(player)
    fit_score = calculate_development_fit_score(player)
    fit_label = str(getattr(player, "development_fit_label", "") or "Good Fit")
    decline_profile = calculate_age_decline_profile(player)
    dev_type = _get_player_dev_type(player)
    trend = _compute_development_trend(player, dev_phase, net_growth, career_stage, dev_type)
    recommendation = generate_development_recommendation(
        player, career_stage, readiness, fit_score, trend, decline_profile
    )
    fail_reason = str(getattr(player, "_development_failure_reason", "") or "")
    if not fail_reason and dev_type == "bust":
        fail_reason = "translation_risk_bust_path"
    if fail_reason:
        reason = f"{reason} fail_reason={fail_reason}"
    _attach_structured_dev_report(
        player,
        report_type=report_type,
        dev_phase=dev_phase,
        trend=trend,
        career_stage=career_stage,
        readiness=readiness,
        fit_score=fit_score,
        fit_label=fit_label,
        decline_profile=decline_profile if career_stage in (STAGE_VETERAN, STAGE_DECLINING, STAGE_LATE_CAREER) else None,
        reason=reason,
        recommendation=recommendation,
    )


# --- Authoritative development profile + bounded seasonal growth ---------------

def resolve_development_profile(player: Any, context: Optional[Any] = None) -> Dict[str, Any]:
    """
    Resolve a backward-compatible development profile (0–1 scale).

    Priority: existing profile → explicit true/ceiling fields →
    tools/production/age/archetype → controlled fallback gap → safe default.
    Aliases player.potential to expected_ceiling.
    """
    from app.sim_engine.entities.player import (
        clamp01,
        normalize_rating,
        player_current_ovr_01,
    )

    current_ovr = clamp01(float(player_current_ovr_01(player)))
    age = _get_player_age(player)
    goalie = _is_goalie(player)
    arch = str(
        getattr(player, "_dev_archetype", "")
        or getattr(player, "archetype", "")
        or ""
    ).upper()
    dev_type = _get_player_dev_type(player)

    def _finalize(
        expected: float,
        maximum: float,
        *,
        development_rate: float,
        volatility: float,
        bust_risk: float,
        breakout_chance: float,
        decline_state: str,
        source: str,
        base: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        expected = clamp01(float(expected))
        maximum = clamp01(max(float(maximum), expected))
        if expected < current_ovr:
            expected = current_ovr
            maximum = max(maximum, expected)
        # Never let a sticky/inferred profile erase a higher true potential on the player.
        ratings = getattr(player, "ratings", None)
        # The rated ceiling lives in several places; a stale copy (true_potential
        # from before a lift) must not win just because it is read first.
        chapter_pot = None
        try:
            chapter_pot = ((getattr(player, "attribute_profile", None) or {}).get("chapters") or {}).get("potential")
        except Exception:
            chapter_pot = None
        best_pot = None
        for raw_pot in (
            chapter_pot,
            getattr(player, "potential", None),
            (ratings.get("dev_potential") if isinstance(ratings, dict) else None),
            getattr(player, "true_potential", None),
            getattr(player, "true_potential_score", None),
            (ratings.get("true_potential") if isinstance(ratings, dict) else None),
        ):
            if raw_pot is None:
                continue
            try:
                pot01 = normalize_rating(raw_pot)
            except Exception:
                continue
            if best_pot is None or pot01 > best_pot:
                best_pot = pot01
        if best_pot is not None and best_pot > expected + 0.005:
            expected = best_pot
            maximum = max(maximum, clamp01(min(0.99, expected + 0.03)))
        # Pipeline tags are applied when the player is created. Re-applying
        # the floor on every resolve walked ordinary prospects back up to
        # 89, 93, and 99 after a correction.
        profile: Dict[str, Any] = dict(base or {})
        profile.update(
            {
                "current_ovr": current_ovr,
                "expected_ceiling": expected,
                "maximum_ceiling": maximum,
                "development_rate": _clamp(float(development_rate), 0.15, 0.95),
                "volatility": _clamp(float(volatility), 0.05, 0.95),
                "bust_risk": _clamp(float(bust_risk), 0.0, 0.95),
                "breakout_chance": _clamp(float(breakout_chance), 0.0, 0.85),
                "decline_state": str(decline_state or "none"),
                "source": source,
            }
        )
        try:
            setattr(player, "development_profile", profile)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            setattr(player, "potential", float(expected))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if isinstance(ratings, dict):
            from app.sim_engine.entities.player import display_rating

            ratings["dev_potential"] = float(display_rating(expected))
            if ratings.get("dev_ceiling") is None:
                ratings["dev_ceiling"] = float(display_rating(maximum))
        return profile

    def _decline_state_for(age_v: int) -> str:
        if age_v >= 36:
            return "late_decline"
        if age_v >= 33:
            return "early_decline"
        if age_v >= 30:
            return "aging"
        return "none"

    # 1) Existing valid profile
    existing = getattr(player, "development_profile", None)
    if isinstance(existing, dict) and existing.get("expected_ceiling") is not None:
        expected = normalize_rating(existing.get("expected_ceiling"))
        maximum = normalize_rating(
            existing.get("maximum_ceiling", max(expected, current_ovr + 0.03))
        )
        return _finalize(
            expected,
            maximum,
            development_rate=_safe_float(
                existing.get("development_rate"), _development_rate(player)
            ),
            volatility=_safe_float(existing.get("volatility"), 0.35),
            bust_risk=_safe_float(
                existing.get("bust_risk"),
                _safe_float(getattr(player, "_bust_pressure", 0.12), 0.12),
            ),
            breakout_chance=_safe_float(
                existing.get("breakout_chance"),
                _safe_float(getattr(player, "_steal_momentum", 0.08), 0.08),
            ),
            decline_state=_decline_state_for(age),
            source="existing_profile",
            base=existing,
        )

    # 2) Explicit true / ceiling fields on player or ratings
    explicit_expected = None
    explicit_maximum = None
    for key in (
        "expected_ceiling",
        "true_potential",
        "true_potential_score",
        "potential",
        "dev_potential",
    ):
        raw = getattr(player, key, None)
        if raw is None and isinstance(getattr(player, "ratings", None), dict):
            raw = player.ratings.get(key)
        if raw is not None:
            try:
                explicit_expected = normalize_rating(raw)
                break
            except Exception:
                continue
    for key in ("maximum_ceiling", "dev_ceiling", "true_ceiling", "ceiling"):
        raw = getattr(player, key, None)
        if raw is None and isinstance(getattr(player, "ratings", None), dict):
            raw = player.ratings.get(key)
        if raw is not None:
            try:
                explicit_maximum = normalize_rating(raw)
                break
            except Exception:
                continue
    if explicit_expected is not None:
        maximum = (
            explicit_maximum
            if explicit_maximum is not None
            else clamp01(min(0.98, explicit_expected + 0.04))
        )
        return _finalize(
            explicit_expected,
            maximum,
            development_rate=_development_rate(player),
            volatility=0.38 if arch in ("HIGH_VARIANCE", "ELITE_CEILING_VOLATILE") else 0.28,
            bust_risk=0.22 if dev_type == "bust" else _safe_float(getattr(player, "_bust_pressure", 0.12), 0.12),
            breakout_chance=0.18 if dev_type in ("elite", "steal") else 0.08,
            decline_state=_decline_state_for(age),
            source="explicit_fields",
        )

    # 3) Infer from tools / production / age / archetype (bounded gaps)
    tools = _safe_attr_float(
        player,
        ["tools_score", "tool_score", "athletic_tools", "raw_tools", "_tools_score"],
        -1.0,
    )
    production = _safe_attr_float(
        player,
        ["recent_performance_score", "points_signal", "production", "production_score"],
        0.5,
    )
    headroom = 0.055
    if tools >= 0.0:
        headroom += _clamp((tools - 0.5) * 0.08, -0.02, 0.05)
    headroom += _clamp((production - 0.5) * 0.04, -0.02, 0.03)
    if goalie:
        if age <= 21:
            headroom += 0.035
        elif age <= 24:
            headroom += 0.025
        elif age <= 27:
            headroom += 0.012
        else:
            headroom *= 0.35
    else:
        if age <= 19:
            headroom += 0.04
        elif age <= 21:
            headroom += 0.03
        elif age <= 24:
            headroom += 0.018
        elif age <= 26:
            headroom += 0.008
        else:
            headroom *= 0.3

    if arch in ("ELITE_CEILING_VOLATILE", "HIGH_VARIANCE"):
        headroom += 0.025
    elif arch == "FAST_RISER":
        headroom += 0.015
    elif arch == "SAFE_LOW_CEILING":
        headroom -= 0.015
    elif arch == "STALLED_DEVELOPER":
        headroom -= 0.02
    elif arch == "LATE_BLOOMER" and age >= 22:
        headroom += 0.02

    if dev_type == "bust":
        headroom *= 0.55
    elif dev_type in ("elite", "steal"):
        headroom *= 1.12
    elif dev_type == "slow":
        headroom *= 0.78

    # Allow real NHL-scale runway (up to ~18 OVR) when tools/age support it.
    # Higher ceilings still come from explicit potential / profile fields.
    headroom = _clamp(headroom, 0.015, 0.18)
    expected = clamp01(current_ovr + headroom)
    maximum = clamp01(min(0.98, expected + _clamp(0.02 + 0.03 * max(0.0, tools if tools >= 0 else 0.35), 0.015, 0.06)))
    vol = 0.42 if arch in ("HIGH_VARIANCE", "ELITE_CEILING_VOLATILE") else 0.30
    if tools >= 0.7:
        vol += 0.08
    return _finalize(
        expected,
        maximum,
        development_rate=_development_rate(player),
        volatility=vol,
        bust_risk=0.28 if dev_type == "bust" else 0.12 + (0.08 if arch == "STALLED_DEVELOPER" else 0.0),
        breakout_chance=0.16 if tools >= 0.65 or dev_type in ("elite", "steal") else 0.07,
        decline_state=_decline_state_for(age),
        source="inferred_tools_production",
    )


def _elite_growth_scale(ovr99: float) -> float:
    """The last few points above 84 take several strong years."""
    try:
        ovr = float(ovr99)
    except (TypeError, ValueError):
        return 1.0
    # Was exp(-0.25*(ovr-84)): an 88 kept 37% of his growth and a 90 only 22%, so young
    # players with real headroom stalled in the mid-80s. Stars still slow near the top.
    if ovr <= 86.0:
        return 1.0
    # (progression/league_level.py keeps the league-wide count of stars level.)
    return float(math.exp(-0.11 * (ovr - 86.0)))


def _scout_potential99(player: Any) -> float:
    """The potential the user is shown. Not the hidden ceiling."""
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict) and ratings.get("dev_potential") is not None:
        try:
            val = float(ratings.get("dev_potential"))
            if val > 1.5:
                return val
            if val > 0:
                return val * 99.0
        except (TypeError, ValueError):
            pass
    pot01 = _get_player_potential(player)
    return pot01 * 99.0 if pot01 <= 1.5 else float(pot01)


def _player_ovr99(player: Any) -> float:
    ovr01 = _get_player_ovr(player)
    return ovr01 * 99.0 if ovr01 <= 1.5 else float(ovr01)


# ---------------------------------------------------------------------------
# The card and the hidden ceiling.
#
# From draft day the potential on his card never changes. What moves is the hidden
# ceiling: every season after the draft (D+1, D+2, ... junior, AHL, his first NHL
# years) pushes it up or down on how he actually played. The user never sees it;
# he only sees a player outgrow or stall short of his card.

CEILING_SHIFT_MIN = -12.0
CEILING_SHIFT_MAX = 10.0
# Depth picks swing harder than blue chips (their ceilings were always the unknown).
CEILING_BAND_SWING = {"blue_chip": 0.70, "first": 0.85, "middle": 1.0, "depth": 1.30}
# How much a season counts, by seasons since his draft (D+1 = 1).
CEILING_SEASON_WEIGHT = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.7, 5: 0.5}
def season_analytics_score(player: Any) -> Optional[float]:
    """On-ice analytics vs. even, in percentage points: xGF% and shot share (CF%).

    +8 is a play-driver, -8 is getting buried. None when he has no NHL/AHL on-ice data.
    """
    parts: List[float] = []
    xgf = getattr(player, "_dev_xgf_pct", None)
    try:
        if xgf is not None and float(xgf) > 0:
            x = float(xgf)
            x = x / 100.0 if x > 1.5 else x
            parts.append((x - 0.5) * 100.0)
    except (TypeError, ValueError):
        pass
    try:
        cf = float(getattr(player, "_dev_cf", 0) or 0)
        ca = float(getattr(player, "_dev_ca", 0) or 0)
        if cf + ca >= 60:
            parts.append((cf / (cf + ca) - 0.5) * 100.0)
    except (TypeError, ValueError):
        pass
    if not parts:
        return None
    return float(sum(parts) / len(parts))


def underuse_factor(player: Any, gp: int) -> float:
    """0.3 for a regular, up to 0.75 for a player buried in the lineup (low minutes)."""
    try:
        toi = float(getattr(player, "_dev_toi_sec", 0) or 0)
    except (TypeError, ValueError):
        toi = 0.0
    if toi <= 0 or gp <= 0:
        return 0.3
    per_game = toi / float(gp) / 60.0
    full = 20.0 if _is_defense(player) else 17.0
    low = 11.0 if _is_defense(player) else 9.0
    if per_game >= full:
        return 0.3
    if per_game <= low:
        return 0.75
    return 0.3 + 0.45 * (full - per_game) / (full - low)


def CEILING_AGE_WEIGHT(age: int) -> float:
    """How much a season moves the ceiling outside the D+1..D+5 window, by age."""
    if age <= 23:
        return 1.0
    if age <= 26:
        return 0.7
    if age <= 29:
        return 0.45
    if age <= 32:
        return 0.3
    return 0.2


# Any other system that tries to move the card (reviews, tournaments, camps) is read
# as a weak hint toward the hidden ceiling instead.
CARD_WRITE_SIGNAL_SHARE = 0.35


def _is_drafted(player: Any) -> bool:
    try:
        if int(getattr(player, "draft_overall_pick", 0) or 0) > 0:
            return True
    except (TypeError, ValueError):
        pass
    if bool(getattr(player, "drafted", False)) and bool(getattr(player, "draft_year", None)):
        return True
    # Imported real prospects: an NHL club holds his rights, but no draft record came with him.
    if getattr(player, "nhl_rights_team_id", None) or getattr(player, "rights_team_id", None):
        return True
    # Everyone else past draft age (undrafted pros, Europeans, free agents) has a fixed
    # card too. Only undrafted draft-eligible kids keep a moving scouting estimate.
    return _get_player_age(player) >= 21


def card_potential99(player: Any) -> Optional[float]:
    raw = getattr(player, "_card_potential", None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


# The card reads a little higher than the talent behind it, so a first-rounder never
# shows a discouraging 83. Half of the bump is real (it feeds the hidden ceiling roll),
# half is the optimism every draft card carries.
CARD_BUMP = 0.0
CARD_FLOOR_BY_PICK = ((15, 86.0), (32, 83.0), (96, 78.0))
CARD_BUMP_VERSION = 2  # v1 was +3 with 88/85/80 floors: read a little too high
CARD_BUMP_REAL_SHARE = 0.5


def card_bump_for_pick(pick: int, pot99: float) -> float:
    """Points added to a draft card: +3, and a floor for the early rounds."""
    card = float(pot99) + CARD_BUMP
    for last, floor in CARD_FLOOR_BY_PICK:
        if 1 <= int(pick or 0) <= last:
            card = max(card, floor)
            break
    return max(0.0, min(99.0, card) - float(pot99))


def _ceiling_basis99(player: Any) -> float:
    """The potential his hidden ceiling is rolled from: the card minus the optimism."""
    pot = float(_scout_potential99(player))
    bonus = _safe_float(getattr(player, "_card_bonus", 0.0), 0.0)
    return pot - CARD_BUMP_REAL_SHARE * max(0.0, bonus)


def _rebase_card_bump(player: Any, card: float) -> float:
    """One-time correction: a card bumped under the old (+3) rule drops to the new bump."""
    try:
        setattr(player, "_card_bump_v", CARD_BUMP_VERSION)
    except Exception:
        return card
    old = _safe_float(getattr(player, "_card_bonus", 0.0), 0.0)
    if old <= 0.0:
        return card
    base = card - old
    try:
        pick = int(getattr(player, "draft_overall_pick", 0) or 0)
    except (TypeError, ValueError):
        pick = 0
    new = card_bump_for_pick(pick, base)
    if new >= old - 0.05:
        return card
    card = round(min(99.0, base + new), 2)
    try:
        setattr(player, "_card_bonus", round(new, 2))
        if getattr(player, "_card_potential", None) is not None:
            setattr(player, "_card_potential", card)
        from app.sim_engine.progression.potential import write_player_potential99

        setattr(player, "_card_write_bypass", True)
        write_player_potential99(player, card)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    finally:
        try:
            setattr(player, "_card_write_bypass", False)
        except Exception:
            pass
    return card


def stamp_card_potential(player: Any, *, force: bool = False) -> Optional[float]:
    """Freeze the potential on his card (drafted players). Returns the card value.

    A young drafted player without a card bump yet (classes built before the bump, or
    an existing save) gets it once here, then the card never moves again.
    """
    if player is None or not _is_drafted(player):
        return None
    existing = card_potential99(player)
    if getattr(player, "_card_bonus", None) is not None and int(getattr(player, "_card_bump_v", 1) or 1) < CARD_BUMP_VERSION:
        rebased = _rebase_card_bump(player, existing if existing is not None else float(_scout_potential99(player)))
        if existing is not None:
            existing = rebased
    if existing is not None and not force:
        return existing
    pot = float(_scout_potential99(player))
    if pot <= 40.0:
        return None
    if getattr(player, "_card_bonus", None) is None and _get_player_age(player) <= 24:
        try:
            pick = int(getattr(player, "draft_overall_pick", 0) or 0)
        except (TypeError, ValueError):
            pick = 0
        bonus = card_bump_for_pick(pick, pot)
        try:
            setattr(player, "_card_bonus", round(bonus, 2))
        except Exception:
            bonus = 0.0
        if bonus > 0.0:
            pot = min(99.0, pot + bonus)
            try:
                from app.sim_engine.progression.potential import write_player_potential99

                setattr(player, "_card_write_bypass", True)
                write_player_potential99(player, pot)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            finally:
                try:
                    setattr(player, "_card_write_bypass", False)
                except Exception:
                    pass
    try:
        setattr(player, "_card_potential", round(pot, 2))
        setattr(player, "_card_bump_v", CARD_BUMP_VERSION)
    except Exception:
        return None
    return pot


def add_ceiling_shift(player: Any, delta: float, *, season: Any = None, reason: str = "") -> float:
    """Move the hidden ceiling. Returns what actually moved after the bounds."""
    cur = _safe_float(getattr(player, "_dev_ceiling_shift", 0.0), 0.0)
    new = max(CEILING_SHIFT_MIN, min(CEILING_SHIFT_MAX, cur + float(delta)))
    moved = new - cur
    if abs(moved) < 1e-6:
        return 0.0
    try:
        setattr(player, "_dev_ceiling_shift", round(new, 3))
        log = list(getattr(player, "_dev_ceiling_log", None) or [])
        log.append({"season": str(season or getattr(player, "_active_dev_season", "") or ""), "delta": round(moved, 2), "why": reason})
        setattr(player, "_dev_ceiling_log", log[-10:])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return moved


def ensure_hidden_ceiling(player: Any) -> Optional[float]:
    """Every player has a hidden ceiling, not only draft picks. Rolled once, seeded by id.

    23 and under use the prospect roll. 24-28 land a few points either side of the card
    (some still have a gear left, some are already done). Veterans mostly sit at their
    level with a little late-bloom room. It never starts below today's overall; seasons
    move it from there.
    """
    if player is None or getattr(player, "retired", False):
        return None
    if getattr(player, "_dev_real_ceiling", None) is not None:
        return _growth_ceiling99(player)
    age = _get_player_age(player)
    if age <= 23:
        try:
            assign_prospect_realization(player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if getattr(player, "_dev_real_ceiling", None) is not None:
            return _growth_ceiling99(player)
    try:
        ovr99 = _player_ovr99(player)
        basis = _ceiling_basis99(player)
    except Exception:
        return None
    if ovr99 <= 0:
        return None
    r = _realization_rng(player)
    r.random()
    if age <= 28:
        room = max(0.0, basis - ovr99)
        ceiling = ovr99 + room * r.uniform(0.35, 1.0) + r.gauss(0.0, 1.6)
    else:
        ceiling = ovr99 + max(0.0, r.gauss(0.2, 1.1))
    ceiling = max(ovr99, min(99.0, ceiling))
    try:
        setattr(player, "_dev_real_ceiling", round(float(ceiling), 2))
        setattr(player, "_dev_realization_base_ovr", round(float(ovr99), 2))
        setattr(player, "_dev_realization_pot", round(float(max(basis, ovr99)), 2))
        if getattr(player, "_dev_realization", None) is None:
            span = max(0.5, basis - ovr99)
            setattr(player, "_dev_realization", round(max(0.05, min(0.98, (ceiling - ovr99) / span)), 4))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return _growth_ceiling99(player)


HIDDEN_EDGE_PER_POINT = 0.40
HIDDEN_EDGE_MAX = 3.5


def refresh_hidden_edge(player: Any) -> float:
    """How much better than his overall a player actually plays (game engine only).

    0.4 per point of room under his hidden ceiling, up to +3.5, through age 27. A kid
    the scouts undersold out-drives his rating on the ice; a stalled one gets nothing.
    Never shown; the user can only see it in the analytics.
    """
    edge = 0.0
    try:
        age = _get_player_age(player)
        ceiling = _growth_ceiling99(player)
        if ceiling is not None and age <= 27:
            room = float(ceiling) - _player_ovr99(player)
            taper = 1.0 if age <= 24 else 0.6
            edge = max(0.0, min(HIDDEN_EDGE_MAX, room * HIDDEN_EDGE_PER_POINT * taper))
    except Exception:
        edge = 0.0
    try:
        setattr(player, "_hidden_edge", round(edge, 2))
        cache = getattr(player, "_gm_runtime_cache", None)
        if isinstance(cache, dict):
            cache.clear()
    except Exception:
        pass
    return edge


def card_write_signal(player: Any, attempted99: float, card99: float) -> float:
    """Another system tried to move the card: a small hint for the hidden ceiling.

    Capped at +/-2 per season, ignored past 26, and a "floor potential to overall"
    write carries no information (it fires daily), so it never moves anything.
    """
    diff = float(attempted99) - float(card99)
    if abs(diff) < 0.5:
        return 0.0
    if diff > 0 and float(attempted99) <= _player_ovr99(player) + 0.6:
        return 0.0
    key = str(getattr(player, "_active_dev_season", None) or "season")
    if str(getattr(player, "_dev_signal_season", "")) != key:
        try:
            setattr(player, "_dev_signal_season", key)
            setattr(player, "_dev_signal_sum", 0.0)
        except Exception:
            return 0.0
    used = _safe_float(getattr(player, "_dev_signal_sum", 0.0), 0.0)
    want = max(-2.0, min(2.0, diff * CARD_WRITE_SIGNAL_SHARE))
    room = (2.0 - used) if want > 0 else (-2.0 - used)
    step = min(want, room) if want > 0 else max(want, room)
    if abs(step) < 0.05:
        return 0.0
    moved = add_ceiling_shift(player, step, season=key, reason="signal")
    try:
        setattr(player, "_dev_signal_sum", round(used + moved, 3))
    except Exception:
        pass
    return moved


def enforce_card_potential(player: Any) -> float:
    """Put the card back if anything moved it; the move becomes a hidden-ceiling hint."""
    card = stamp_card_potential(player)
    try:
        ensure_hidden_ceiling(player)
        refresh_hidden_edge(player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if card is None:
        return 0.0
    now = float(_scout_potential99(player))
    diff = now - card
    if abs(diff) < 0.5:
        return 0.0
    card_write_signal(player, now, card)
    try:
        from app.sim_engine.progression.potential import write_player_potential99

        setattr(player, "_card_write_bypass", True)
        write_player_potential99(player, card)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    finally:
        try:
            setattr(player, "_card_write_bypass", False)
        except Exception:
            pass
    return diff


def _seasons_since_draft(player: Any, season: Any) -> int:
    try:
        dy = int(getattr(player, "draft_year", 0) or 0)
        if dy <= 0:
            # No draft record (imported rights): assume he was drafted at 18.
            dy = int(season) - max(0, _get_player_age(player) - 18)
        return int(season) - dy
    except (TypeError, ValueError):
        return 0


# How far the hidden ceiling may sit above the potential on his card, by draft slot.
# Top picks are scouted to death: what you see is close to what you get. Depth picks
# are where the hidden ceiling matters: wider misses, but the real gems live there.
CEILING_FREE_OVER_POT = 4.0  # default / middle rounds
CEILING_EXCESS_SHARE = 0.35
CEILING_BAND_ALLOWANCE = {
    "blue_chip": (1.5, 0.15),  # picks 1-15
    "first": (2.5, 0.25),  # 16-32
    "middle": (4.0, 0.35),  # rounds 2-3
    "depth": (6.5, 0.55),  # rounds 4-7
}
# (within 2 of potential, 3-7 short; the rest bust 9-14) and (gem chance, gem size)
REALIZATION_BY_BAND = {
    "blue_chip": ((0.52, 0.94), (0.0, (0.0, 0.0))),
    "first": ((0.43, 0.90), (0.03, (1.0, 4.0))),
    # Gems trimmed (were 7% / +2-6 and 14% / +3-9): late-round steals were turning up
    # in nearly every class's top 32. Still there, just rarer.
    "middle": ((0.36, 0.87), (0.045, (2.0, 5.0))),
    "depth": ((0.30, 0.82), (0.08, (2.5, 7.0))),
}


def draft_band(player: Any) -> str:
    """blue_chip / first / middle / depth from his draft slot ("" if unknown)."""
    try:
        pick = int(getattr(player, "draft_overall_pick", 0) or 0)
    except (TypeError, ValueError):
        pick = 0
    if 1 <= pick <= 15:
        return "blue_chip"
    if 16 <= pick <= 32:
        return "first"
    if 33 <= pick <= 96:
        return "middle"
    if pick >= 97:
        return "depth"
    return ""  # undrafted / unknown slot: the original roll and allowance


def _growth_ceiling99(player: Any) -> Optional[float]:
    raw = getattr(player, "_dev_real_ceiling", None)
    if raw is None:
        if abs(_safe_float(getattr(player, "_dev_ceiling_shift", 0.0), 0.0)) > 0.01 and _get_player_age(player) <= 26:
            if card_potential99(player) is not None:
                return _apply_ceiling_shift(player, _ceiling_basis99(player))
        return None
    try:
        ceiling = float(raw)
    except (TypeError, ValueError):
        return None
    # The ceiling is rolled once, from draft-day potential. Scouting reviews then cut
    # many cards by 10-16 points while the ceiling stayed put, so a #168 pick showing
    # 75 potential still grew toward 91. Up to 4 points over the card is a real hidden
    # gem; past that only a third of the old roll survives.
    try:
        pot = float(_ceiling_basis99(player))
    except Exception:
        pot = 0.0
    # Damp against the potential he was first rolled from (or a lower card after a
    # review), never against a card that grew with him. Year-end floors potential to
    # OVR; measured against that, every good year loosened the damping until a #180
    # pick reached his full raw roll (76/82 → 81/84 → 87/87 → 90/90 → 93/93).
    if pot > 40.0:
        # The potential the hidden ceiling was rolled from; else the first card we damped against.
        anchor = getattr(player, "_dev_realization_pot", None) or getattr(player, "_ceiling_pot_anchor", None)
        try:
            anchor = float(anchor) if anchor is not None else None
        except (TypeError, ValueError):
            anchor = None
        if anchor is None or anchor <= 40.0:
            try:
                setattr(player, "_ceiling_pot_anchor", round(pot, 2))
            except Exception:
                pass
        else:
            pot = min(pot, anchor)
    free, share = CEILING_BAND_ALLOWANCE.get(draft_band(player), (CEILING_FREE_OVER_POT, CEILING_EXCESS_SHARE))
    if pot > 40.0 and ceiling > pot + free:
        ceiling = pot + free + share * (ceiling - pot - free)
    return _apply_ceiling_shift(player, ceiling)


def _apply_ceiling_shift(player: Any, ceiling: float) -> float:
    """Rolled ceiling + what his seasons since the draft have done to it (hidden)."""
    shift = _safe_float(getattr(player, "_dev_ceiling_shift", 0.0), 0.0)
    out = float(ceiling) + shift
    # A bad year takes away future growth, not the player he already is.
    if _get_player_age(player) <= 26:
        out = max(out, _player_ovr99(player))
    return float(max(40.0, min(99.0, out)))


def _realization_room99(player: Any) -> Optional[float]:
    ceiling = _growth_ceiling99(player)
    if ceiling is None:
        return None
    return float(ceiling) - _player_ovr99(player)


def roll_prospect_realization(rng: random.Random, gap_points: float, band: str = "") -> float:
    """Hidden share of (potential − overall) he actually reaches.

    Mean is about 0.75 on a normal prospect gap. About 37% finish within 2 of
    the scouted potential, most finish 3–8 short, and some bust. With a draft
    ``band`` the split moves: top picks are surer things, depth picks swing more.
    """
    gap = max(1.0, float(gap_points))
    if gap <= 3.0:
        return float(rng.uniform(0.70, 0.98))
    near, mid = (0.37, 0.88)
    if band in REALIZATION_BY_BAND:
        near, mid = REALIZATION_BY_BAND[band][0]
    roll = rng.random()
    if roll < near:
        short = rng.uniform(0.0, 2.0)
    elif roll < mid:
        short = rng.uniform(3.0, 7.0)
    else:
        short = rng.uniform(9.0, 14.0)
    short = min(short, gap)
    return float(max(0.05, min(0.98, 1.0 - short / gap)))


def _realization_rng(player: Any) -> random.Random:
    pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
    if not pid:
        pid = str(id(player))
    n = 2166136261
    for ch in pid:
        n ^= ord(ch)
        n = (n * 16777619) & 0xFFFFFFFF
    return random.Random(n)


def assign_prospect_realization(player: Any, rng: Any = None, *, force: bool = False) -> Optional[float]:
    """Roll the hidden ceiling once. The shown potential is left alone."""
    existing = getattr(player, "_dev_realization", None)
    if existing is not None and not force:
        try:
            realization = float(existing)
        except (TypeError, ValueError):
            realization = None
        if realization is not None and player is not None and _get_player_age(player) <= 26:
            pot99 = _scout_potential99(player)
            ovr99 = _player_ovr99(player)
            ceiling = _growth_ceiling99(player)
            # Rolled before potential was on the card. The hidden ceiling sat on
            # today's overall, so a 78/90 never moved again.
            # Only a roll that sat on his overall at the time is broken. A player who
            # grew INTO a real ceiling (and then had his card raised) has reached it;
            # re-rolling him lifted a #164 pick's hidden ceiling 83.5 -> 91.5 -> 97.
            _raw_c = _safe_float(getattr(player, "_dev_real_ceiling", None), 0.0)
            _base_c = _safe_float(getattr(player, "_dev_realization_base_ovr", None), _raw_c)
            _legacy_roll = _raw_c <= _base_c + 1.5
            if (
                ceiling is not None
                and _legacy_roll
                and pot99 - ovr99 >= 4.0
                and float(ceiling) <= ovr99 + 1.5
            ):
                share = max(0.70, min(0.92, realization if realization > 0.2 else 0.78))
                new_ceiling = min(float(pot99), ovr99 + share * (pot99 - ovr99))
                try:
                    setattr(player, "_dev_real_ceiling", round(float(new_ceiling), 2))
                    setattr(player, "_dev_realization_base_ovr", round(float(ovr99), 2))
                    setattr(player, "_dev_realization_pot", round(float(pot99), 2))
                    setattr(player, "_dev_realization", round(float(share), 4))
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            return float(existing)
        except (TypeError, ValueError):
            pass
    if player is None:
        return None
    if not force and _get_player_age(player) > 23:
        return None
    ovr99 = _player_ovr99(player)
    pot99 = _ceiling_basis99(player)
    gap = pot99 - ovr99
    if gap <= 0.5:
        realization = 1.0
        ceiling = pot99
    else:
        roller = rng if isinstance(rng, random.Random) else _realization_rng(player)
        band = draft_band(player) if _get_player_age(player) <= 21 else ""
        realization = roll_prospect_realization(roller, gap, band)
        ceiling = ovr99 + realization * gap
    ceiling = min(float(pot99), max(float(ovr99), float(ceiling)))
    # The hidden gem: a depth pick the scouts undersold. His real ceiling is above the
    # card. Much likelier late than early; never on a blue-chip pick.
    if gap > 0.5 and _get_player_age(player) <= 21:
        gem_p, (g_lo, g_hi) = REALIZATION_BY_BAND.get(draft_band(player), (None, (0.0, (0.0, 0.0))))[1]
        gem_rng = _realization_rng(player)
        gem_rng.random()
        if gem_p and gem_rng.random() < gem_p:
            ceiling = min(99.0, float(pot99) + gem_rng.uniform(g_lo, g_hi))
            realization = max(float(realization), 1.0)
    # Character risk: a red-flag prospect's outcome is wider. Some never put it
    # together, most land near a normal path, a few mature and use all of it.
    if gap > 0.5 and bool(getattr(player, "character_concerns", False)) and not getattr(player, "cant_miss", False):
        outcome, realization, ceiling = _character_outcome(player, ovr99, pot99, realization, ceiling)
        try:
            setattr(player, "_character_outcome", outcome)
        except Exception:
            pass
    try:
        setattr(player, "_dev_realization", round(float(realization), 4))
        setattr(player, "_dev_realization_base_ovr", round(float(ovr99), 2))
        setattr(player, "_dev_realization_pot", round(float(pot99), 2))
        setattr(player, "_dev_real_ceiling", round(float(ceiling), 2))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(realization)


# Hidden outcome for a prospect with character concerns, rolled once and seeded.
# (share, realization multiplier range or floor). Shown to the user only as odds.
CHARACTER_OUTCOMES = (
    ("washout", 0.30, (0.20, 0.50)),   # never puts it together: a fraction of the gap
    ("uneven", 0.45, (0.80, 1.00)),    # a normal-ish path with rough patches
    ("matures", 0.25, None),           # grows up: reaches (nearly) all of it
)


def _character_outcome(player: Any, ovr99: float, pot99: float, realization: float, ceiling: float) -> Tuple[str, float, float]:
    r = _realization_rng(player)
    r.seed(f"character|{r.random()}")
    u = r.random()
    acc = 0.0
    gap = max(0.0, float(pot99) - float(ovr99))
    for name, share, rng_mult in CHARACTER_OUTCOMES:
        acc += share
        if u < acc:
            if rng_mult is None:
                real = max(float(realization), r.uniform(0.92, 1.0))
            else:
                real = float(realization) * r.uniform(*rng_mult)
            new_ceiling = float(ovr99) + max(0.0, real) * gap
            return name, round(real, 4), max(float(ovr99), min(float(pot99), new_ceiling))
    return "uneven", float(realization), float(ceiling)


def nudge_prospect_realization(player: Any, season: Any = None) -> float:
    """One season moves his hidden ceiling (once per season, D+1 through about D+5).

    The signal is production against what his rating and minutes should produce, at
    whatever level he played: junior and Europe (NHL-equivalent), the AHL, or his first
    NHL years. A big year lifts the ceiling, a bad one lowers it. Depth picks swing more.
    The card never changes. Returns the points moved.
    """
    key = str(season if season not in (None, "") else getattr(player, "_active_dev_season", None) or "year")
    if str(getattr(player, "_dev_realization_nudged_season", "")) == key:
        return 0.0
    stamp_card_potential(player)
    if card_potential99(player) is None:
        return 0.0
    ensure_hidden_ceiling(player)
    age = _get_player_age(player)
    d_n = _seasons_since_draft(player, key)
    weight = CEILING_SEASON_WEIGHT.get(d_n, 0.0) if d_n >= 1 else 0.0
    # Past the draft window the ceiling still breathes, less with age.
    weight = max(weight, CEILING_AGE_WEIGHT(age))
    if weight <= 0.0:
        return 0.0
    gp = _get_games_played(player)
    try:
        setattr(player, "_dev_realization_nudged_season", key)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if gp < 15:
        return 0.0  # hurt or buried all year: no read on him either way
    if _is_goalie(player):
        prod = _safe_attr_float(
            player,
            ["production_score", "recent_performance_score", "points_signal", "production"],
            0.5,
        )
        raw = (prod - 0.56) * 14.0
    else:
        surplus = float(getattr(player, "_dev_season_points_surplus", 0.0) or 0.0)
        # Points above/below what he should have scored, as a 60-game pace. Junior and
        # European lines run about +0.065 a game over their NHL-equivalent expectation
        # for everyone, so that much is a normal year there, not a good one.
        level = str(getattr(player, "_dev_growth_league", "") or "").upper()
        bias = 0.0 if level in ("", "NHL", "AHL", "ECHL") else 0.065
        pace = (surplus / max(1, gp) - bias) * 60.0
        raw = pace * 0.15  # +20 over a 60-game pace is a monster year (+3)
        if abs(pace) < 3.0:
            raw *= 0.4  # an ordinary year barely moves it
        # Analytics are half the read, and most of it for a player the coach under-used:
        # a fourth-liner with a 58% xGF and real possession numbers is telling you something
        # his points can't.
        a_gap = getattr(player, "_analytics_gap", None)
        a_score = season_analytics_score(player)
        if a_gap is not None or a_score is not None:
            u = underuse_factor(player, gp)
            if a_gap is not None:
                # Team-relative, league-normed read: "plays like overall + X".
                a_raw = max(-3.0, min(3.0, float(a_gap) * 0.6))
            else:
                a_raw = max(-3.0, min(3.0, float(a_score) * 0.22))
            raw = raw * (1.0 - u) + a_raw * u
    raw = max(-3.0, min(3.0, raw))
    delta = raw * weight * CEILING_BAND_SWING.get(draft_band(player), 1.0)
    # Not everything shows up in the box score: a hidden wobble every year, and now and
    # then something clicks (or a step is gone). This is what keeps careers from being
    # a straight line. Seeded per player and season, so a reload doesn't reroll it.
    hr = _realization_rng(player)
    hr.seed(f"{hr.random()}|{key}")
    youth = 1.0 if age <= 23 else 0.75 if age <= 27 else 0.45
    delta += hr.gauss(0.0, 0.8) * youth
    event = ""
    roll = hr.random()
    if age <= 27 and roll < 0.06:
        delta += hr.uniform(2.0, 4.0)
        event = " +clicked"
    elif age >= 24 and roll > 0.94:
        delta -= hr.uniform(2.0, 4.0) * (0.6 if age <= 26 else 1.0)
        event = " -lost a step"
    if abs(delta) < 0.05:
        return 0.0
    level = str(getattr(player, "_dev_growth_league", "") or "").upper() or "season"
    tag = f"D+{d_n}" if 1 <= d_n <= 5 else f"age {age}"
    moved = float(add_ceiling_shift(player, delta, season=key, reason=f"{tag} {level.lower()} {'up' if delta > 0 else 'down'}{event}"))
    refresh_hidden_edge(player)
    return moved


#: A goalie's form never reaches this floor. Older saves hold exactly this value for
#: goalies whose save percentage went missing; those rows are not real bad seasons.
_GOALIE_FORM_MISSING = -0.25


def goalie_season_form(player: Any) -> float:
    """Season form from save percentage. .887 two years running is a trend; .905 is neutral."""
    sv = _goalie_save_fraction(player)
    if sv is None:
        return 0.0
    weight = min(1.0, max(0.0, _get_games_played(player) / 25.0))
    return _clamp((float(sv) - 0.905) * 10.0 * weight, _GOALIE_FORM_MISSING + 0.01, 0.45)


def record_season_form(player: Any, overperf: float, ovr99: float) -> None:
    """Store one offseason's form (production vs. what his rating and minutes should
    produce) once per development season. Keeps the last four."""
    season = str(getattr(player, "_active_dev_season", None) or "")
    hist = getattr(player, "_dev_form_history", None)
    if not isinstance(hist, list):
        hist = []
    if season and hist and str(hist[-1].get("season")) == season:
        hist[-1] = {"season": season, "form": round(float(overperf), 4)}
    else:
        hist.append({"season": season, "form": round(float(overperf), 4)})
    try:
        setattr(player, "_dev_form_history", hist[-4:])
        peak = float(getattr(player, "_dev_peak_ovr99", 0.0) or 0.0)
        if ovr99 > peak:
            setattr(player, "_dev_peak_ovr99", float(ovr99))
    except Exception:
        pass


def rolling_form_score(player: Any, current: Optional[float] = None) -> Tuple[float, int]:
    """Weighted multi-season form: this season 0.5, last 0.3, the one before 0.2.

    ``current`` is this season's form when it is not stored yet. Returns (score, seasons).
    One season is shrunk toward neutral, so a single bad year never reads as a trend.
    """
    hist = getattr(player, "_dev_form_history", None)
    vals: List[float] = []
    if isinstance(hist, list):
        season = str(getattr(player, "_active_dev_season", None) or "")
        for row in hist:
            if current is not None and season and str(row.get("season")) == season:
                continue
            try:
                past = float(row.get("form", 0.0))
                if past <= _GOALIE_FORM_MISSING and _is_goalie(player):
                    past = 0.0
                vals.append(past)
            except (TypeError, ValueError, AttributeError):
                continue
    if current is not None:
        vals.append(float(current))
    vals = vals[-3:]
    if not vals:
        return 0.0, 0
    weights = (0.2, 0.3, 0.5)[-len(vals):]
    score = sum(w * v for w, v in zip(weights, vals)) / sum(weights)
    if len(vals) == 1:
        score *= 0.55
    elif len(vals) == 2:
        score *= 0.85
    return float(score), len(vals)


def development_outlook(player: Any, context: Optional[Any] = None) -> Dict[str, Any]:
    """F15: expected OVR change next season (range) plus the levers that move it.

    Runs the real offseason budget three times without side effects: a stalled year,
    a normal year and a spike year. The levers are the deterministic inputs the GM
    can influence (ice time, level, role, morale, development focus, form).
    """
    out: Dict[str, Any] = {"ok": True}
    try:
        setattr(player, "_dev_outlook_probe", True)
        vals = {}
        for ph in ("STALL", "NORMAL", "SPIKE"):
            vals[ph] = calculate_season_growth_budget(player, context, rng=random.Random(7), dev_phase=ph) * 99.0
    finally:
        try:
            setattr(player, "_dev_outlook_probe", False)
        except Exception:
            pass
    lo, mid, hi = sorted(vals.values())
    age = _get_player_age(player)
    # The age roll starts at 36. Before that the outlook is the development budget.
    if age >= 36:
        try:
            from app.sim_engine.engine import _aging_v3_base_decline_chance  # noqa: WPS433

            p_dec = float(_aging_v3_base_decline_chance(age))
            amt = 0.7 if age <= 30 else (1.0 if age <= 33 else (1.9 if age <= 36 else 2.7))
            mid -= p_dec * amt
            lo -= amt
        except Exception:
            pass
    ovr = _player_ovr99(player)
    pot = _scout_potential99(player)
    morale = _get_player_morale(player)
    ice = _clamp(_ice_time_modifier(player, full_season=True), 0.55, 1.22)
    league = str(getattr(player, "_dev_growth_league", "") or "NHL").upper() or "NHL"
    form, n_form = rolling_form_score(player)
    role_mult = getattr(player, "_role_accept_growth_mult", None)
    focus = []
    try:
        from app.sim_engine.franchise.player_directives import active_directives  # noqa: WPS433

        focus = [str((r or {}).get("label") or (r or {}).get("id") or "") for r in (active_directives(player) or {}).values()
                 if isinstance(r, dict) and str(r.get("id") or "").startswith("habit_develop")]
    except Exception:
        focus = []

    def lever(key: str, label: str, value: str, effect: str, tone: str) -> Dict[str, str]:
        return {"key": key, "label": label, "value": value, "effect": effect, "tone": tone}

    levers = [
        lever("runway", "Room to potential", f"{max(0.0, pot - ovr):.0f} OVR (pot {pot:.0f})",
              "More room = faster growth; growth slows near the ceiling.", "good" if pot - ovr >= 6 else "neutral"),
        lever("age", "Age", str(age),
              "Biggest gains 18-23, steady to 26, holds through ~29, gentle slide after 30.",
              "good" if age <= 23 else ("neutral" if age <= 29 else "bad")),
        lever("ice_time", "Ice time", f"{ice:.2f}x",
              "Real minutes speed growth. 23-and-under NHL depth minutes are not penalised.",
              "good" if ice >= 1.0 else ("bad" if ice < 0.85 else "neutral")),
        lever("level", "Level", league,
              "NHL or a top AHL role both develop; production is judged at NHL-equivalent rates.", "neutral"),
        lever("production", "Production vs. his rating", f"{form:+.2f} (rolling, {n_form} seasons)",
              "Out-producing his rating earns growth even past potential (any level, 26 and under); "
              "a 3-season slump is what drives regression, not one bad year.",
              "good" if form > 0.03 else ("bad" if form < -0.03 else "neutral")),
        lever("morale", "Morale", f"{morale * 100:.0f}/100", "Low morale slows growth and can speed decline.",
              "good" if morale >= 0.65 else ("bad" if morale < 0.4 else "neutral")),
        lever("role", "Role acceptance",
              "accepted" if role_mult else "none", "An accepted role removes the usage penalty on growth.",
              "good" if role_mult else "neutral"),
        lever("focus", "Development focus", ", ".join(f for f in focus if f) or "none set",
              "A focus steers which attributes the year's growth goes into.", "good" if focus else "neutral"),
    ]
    out.update({
        "age": age, "overall": round(ovr, 1), "potential": round(pot, 1),
        "expected": round(mid, 1), "range_low": round(lo, 1), "range_high": round(hi, 1),
        "summary": (f"Expect {mid:+.1f} OVR next season (range {lo:+.1f} to {hi:+.1f})."),
        "levers": levers,
    })
    return out


def calculate_season_growth_budget(
    player: Any,
    context: Optional[Any] = None,
    profile: Optional[Dict[str, Any]] = None,
    *,
    rng: Any = None,
    dev_phase: str = "NORMAL",
    for_in_season: bool = False,
) -> float:
    """
    Bounded seasonal growth on the 0–1 OVR scale.

    Budgets are intended display-OVR targets (budget * 99 ≈ ΔOVR). Downstream
    ensure_displayed_ovr_delta corrects attribute dilution so the visible result
    lands near this target.
    """
    from app.sim_engine.entities.player import normalize_rating_gap

    if not isinstance(profile, dict):
        profile = resolve_development_profile(player, context)
    if not isinstance(rng, random.Random):
        rng = random.Random()

    current = float(profile.get("current_ovr", _get_player_ovr(player)))
    expected = float(profile.get("expected_ceiling", current))
    maximum = float(profile.get("maximum_ceiling", max(expected, current)))
    # The number on the card is the scout's potential. Growth heads for the
    # hidden ceiling when this prospect has one.
    ceiling99 = _growth_ceiling99(player)
    if ceiling99 is not None:
        expected = float(ceiling99) / 99.0
    age_for_ceiling = _get_player_age(player)
    ovr99_now = current * 99.0 if current <= 1.5 else current
    scout_pot = _scout_potential99(player)
    if (
        age_for_ceiling <= 25
        and scout_pot - ovr99_now >= 6.0
        and (ceiling99 is None or float(ceiling99) <= ovr99_now + 1.5)
        and _safe_float(getattr(player, "_dev_ceiling_shift", 0.0), 0.0) > -0.5
    ):
        # Displayed potential is the destination when the hidden ceiling is stuck.
        expected = max(
            expected,
            min(scout_pot, ovr99_now + 0.55 * (scout_pot - ovr99_now)) / 99.0,
        )
    gap_exp = float(normalize_rating_gap(current, expected))
    gap_max = float(normalize_rating_gap(current, maximum))

    # Meaningful season jumps for runway kids (display OVR ≈ budget * 99).
    # Age 18–20 with 10+ OVR gap: approach toward +4–6 before phase/noise.
    # Young players with room were landing +1/+2 a year; a real runway year is +3 to +6.
    approach = min(0.080, gap_exp * 0.50 + 0.030)
    if gap_exp <= 0.012:
        approach = min(0.028, max(0.010, gap_max * 0.10 + 0.008))

    age = _get_player_age(player)
    morale = _get_player_morale(player)
    ice_mod = _ice_time_modifier(player)
    ice_mod = _clamp(ice_mod, 0.55, 1.22)
    gp = _games_played(player)
    pot01 = _potential(player)
    runway_pts = max(0.0, (pot01 - current) * 99.0)
    scratches = _safe_attr_int(player, ["healthy_scratches", "_healthy_scratches"], 0)
    if age <= 25:
        if scratches >= 20:
            ice_mod *= 0.55
        elif scratches >= 10:
            ice_mod *= 0.78
    # A full year in a sheltered role is normal at 23 and under. The old ice
    # factor (about 0.70) stacked with the scoring benchmark and wiped the year.
    # A five-game sample does not get that floor.
    growth_league = str(getattr(player, "_dev_growth_league", "") or "").upper()
    played_a_year = gp >= 40 or (growth_league not in ("", "NHL"))
    if age <= 23 and scratches < 10 and played_a_year:
        ice_mod = max(float(ice_mod), 0.95)
    # F14: NHL games are development. A 23-and-under regular in a bottom-six or
    # third-pair role is not docked for usage (depth minutes still beat the AHL).
    if age <= 23 and growth_league in ("", "NHL") and gp >= 10 and scratches < 20:
        ice_mod = max(float(ice_mod), 1.0)

    rate = _clamp(float(profile.get("development_rate", _development_rate(player))), 0.15, 0.95)
    vol = _clamp(float(profile.get("volatility", 0.3)), 0.05, 0.95)
    env_g = _clamp(_safe_float(getattr(player, "_dev_env_growth_mult", 1.0), 1.0), 0.72, 1.28)
    nar = _clamp(_safe_float(getattr(player, "_narrative_prog_growth_mult", 1.0), 1.0), 0.75, 1.25)
    momentum = _clamp(_safe_float(getattr(player, "_dev_breakout_momentum", 0.0), 0.0), 0.0, 1.0)

    mod = 1.0
    if for_in_season:
        if age >= 25 and morale <= 0.22:
            mod *= 0.97
        elif age >= 25 and morale >= 0.88:
            mod *= 1.02
    else:
        mod *= 0.78 + 0.48 * morale
    mod *= ice_mod
    mod *= 0.70 + 0.70 * rate
    mod *= env_g
    mod *= nar
    season_surplus = float(getattr(player, "_dev_season_points_surplus", 0.0) or 0.0)
    mod *= 1.0 + _clamp(season_surplus * 0.0035, -0.10, 0.20)
    if age <= 23 and runway_pts >= 8.0 and gp >= 40:
        # High-ceiling kids still gain when buried (3rd pair) — production alone was freezing them.
        mod *= 1.0 + min(0.18, runway_pts * 0.012)

    if age < 20:
        mod *= 1.04 if not _is_goalie(player) else 1.03
    elif age < 22:
        mod *= 1.03 if not _is_goalie(player) else 1.02
    elif age < 24:
        mod *= 1.02
    elif age <= 26:
        mod *= 1.0
    elif age <= 28:
        mod *= 0.88 if not _is_goalie(player) else 0.96
    elif age <= 31:
        mod *= 0.62
    else:
        mod *= 0.34

    # A good year for a teenager is a point or two, not a new tier.
    young_boost = 1.0
    if age <= 23 and gp >= 15:
        young_boost = 1.06 if age <= 21 else 1.03
    elif age <= 23:
        young_boost = 1.02
    mod *= young_boost

    if age <= 20 and gap_exp >= 0.10:
        mod *= 1.06
    elif age <= 23 and gap_exp >= 0.07:
        mod *= 1.04
    elif age <= 24 and gap_exp >= 0.06:
        mod *= 1.02
    elif age <= 26 and gap_exp >= 0.08:
        mod *= 1.02

    role = str(
        getattr(context, "role", None)
        if context is not None and getattr(context, "role", None) is not None
        else getattr(player, "role", "")
        or ""
    ).lower()
    if any(k in role for k in ("elite", "top_line", "top_4", "starter", "first")):
        mod *= 1.05
    elif any(k in role for k in ("second", "line2", "top_6")):
        mod *= 1.03
    elif any(k in role for k in ("fourth", "depth", "scratch", "press")):
        # Sheltered usage is normal through 23. The cut stays from 24 up, including 26+.
        if age >= 24:
            mod *= 0.88

    production = _safe_attr_float(
        player,
        ["recent_performance_score", "points_signal", "production", "production_score"],
        0.5,
    )
    # Overperformance vs what his minutes should produce. Veterans stay on overall alone.
    ovr100 = current * 99.0 if current <= 1.5 else current
    expected_prod = _expected_production_score_for_deployment(player, ovr100)
    overperf = _clamp((production - expected_prod) * 1.35, -0.25, 0.45)
    if _is_goalie(player):
        # The production score is points. A goalie's year is his save percentage, and a
        # missing one is a neutral year: reading it as points marked every goalie down.
        overperf = goalie_season_form(player)
    # A harder chair that still produces is a development rep: wrong position,
    # bottom six putting up real offense, or a defenseman holding a top pair.
    hard_chair = str(getattr(player, "_dev_off_position_note", "") or "")
    hard_games = int(getattr(player, "_dev_off_position_games", 0) or 0)
    produced = overperf > 0.04 and age <= 28 and hard_games >= 10
    if produced and hard_chair in ("bottom_six", "top_pair", "center", "defense"):
        mod *= 1.0 + min(0.22, overperf * 0.55)
    # Production vs. what his rating usually produces is the main lever after age:
    # a big year can ~1.5x the budget, a bad one roughly halves it.
    mod *= _clamp(0.85 + overperf * 1.1 + (production - 0.5) * 0.10, 0.55, 1.28)

    injury_days = _safe_attr_int(player, ["injury_days", "injured_days", "_injury_days"], 0)
    if injury_days >= 40:
        mod *= 0.62
    elif injury_days >= 20:
        mod *= 0.78

    phase = str(dev_phase or "NORMAL").upper()
    # F15: less dice, more cause. (Was -0.08..+0.10 x volatility.)
    noise = 1.0 + rng.uniform(-0.04, 0.05) * vol
    # Potential is the destination. Performance, morale, and fit decide how much
    # of the remaining gap closes this season. There is no age ceiling.
    fit_raw = getattr(player, "development_fit_score", None)
    if fit_raw is None:
        try:
            fit_raw = calculate_development_fit_score(player, context)
        except Exception:
            fit_raw = 55.0
    # Each factor is 1.0 in a normal year. A good one speeds the close; a bad one slows it.
    fit_f = _clamp(1.0 + (float(fit_raw) - 55.0) / 100.0, 0.55, 1.35)
    if for_in_season:
        morale_f = 1.0
    else:
        morale_f = _clamp(0.55 + float(morale) * 0.70, 0.55, 1.30)
    perf_f = _clamp(1.0 + float(overperf) * 1.10, 0.55, 1.45)
    coeff = perf_f * morale_f * fit_f * _clamp(ice_mod, 0.70, 1.20) * noise
    # Share of the gap to potential one season closes. 22-26 used to close 15%
    # (an 8-point runway was +1 a year), so growth died after a player's 2nd season.
    if age <= 21:
        close = 0.40
    elif age <= 23:
        close = 0.36
    elif age <= 26:
        close = 0.27
    elif age <= 29:
        close = 0.12
    else:
        close = 0.04
    # A random "regression" roll is not a reason for a young player to drop:
    # under 28 it only stalls growth; real drops need a cause (production, morale, age).
    # Drops need a cause. Before 33 a "regression" roll only bites after a poor year
    # (production, morale, environment); a solid season turns it into a stall.
    # Regression is cumulative: one poor season inside a good run is not a trend.
    # A "bad year" needs this season under par AND a weak 3-season rolling form.
    _form, _form_n = rolling_form_score(player, None if for_in_season else float(overperf))
    if not for_in_season:
        if not getattr(player, "_dev_outlook_probe", False):
            record_season_form(player, float(overperf), float(current * 99.0 if current <= 1.5 else current))
    _bad_year = coeff < 0.90 and (_form < -0.02 or _form_n <= 1 and coeff < 0.80)
    if phase == "REGRESSION" and (age < 28 or (age < 33 and not _bad_year)):
        phase = "STALL"
    if phase == "SPIKE":
        # A dice roll shades a season. What he did with it decides the season.
        close *= 1.15
    elif phase == "REGRESSION":
        close = 0.0

    # In-season, a drop has to be earned: missing his production line, low morale,
    # or a poor development environment. Age only scales how big the drop is.
    # The offseason keeps its age curve.
    under = 1.0
    if for_in_season:
        under = _clamp(
            -float(overperf) / 0.15 + (0.5 - float(morale)) * 0.5 + (1.0 - float(env_g)) * 1.0,
            0.0,
            1.0,
        )

    over_pot = current - expected
    if over_pot > 0.008 and age < 33 and not _bad_year:
        # Playing above his ceiling and producing like it: he keeps the rating.
        budget = 0.0
    elif over_pot > 0.008:
        # Overall ran past potential. It comes back a couple of points a year.
        # A good year slows that; a bad year does not dump a whole tier at once.
        hold = _clamp(coeff, 0.75, 1.40)
        step = 0.018 if coeff >= 0.90 else 0.026
        budget = -min(over_pot * 0.22, step) * (1.0 / hold) * under
    elif phase == "REGRESSION":
        budget = -min(0.030, 0.008 + gap_exp * 0.15) * under
    elif gap_exp <= 0.008:
        # At his ceiling: holds through his prime, only a poor year costs a little after 28.
        budget = 0.0 if age < 28 else -0.006 * max(0.0, 0.85 - coeff) * (0.0 if _form > 0.02 else 1.0)
    else:
        # STALL slows a rise. It does not shrink a decline budget.
        used_close = close * (0.72 if phase == "STALL" else 1.0)
        budget = gap_exp * used_close * coeff
        # One season closes a slice of the gap. The ceiling itself is potential, not an age wall.
        step_cap = 0.068 if age <= 25 else 0.038
        budget = min(budget, gap_exp * (0.60 if phase == "SPIKE" else 0.48), step_cap)

    # F13: out-producing his rating is growth for a young player at any level (AHL,
    # ECHL, junior included: production is the NHL-equivalent line), even at or past
    # the ceiling the scouts gave him. The ceiling then follows (ensure_potential_floor).
    if not for_in_season and age <= 26 and overperf > 0.04 and _form > -0.02:
        earned = min(0.026 if age <= 23 else 0.018, float(overperf) * (0.055 if age <= 23 else 0.04))
        budget = max(budget, earned * _clamp(fit_f, 0.8, 1.15))

    if not for_in_season and sheltered_positive_season(player) and gap_exp > 0.008:
        # The points line is the wrong test for a third-pair or bottom-six kid.
        # A positive year in that role is worth about two overall, and the
        # ceiling moves with it.
        earned_depth = 0.013 if age <= 21 else 0.009
        budget = max(float(budget), min(float(gap_exp), earned_depth))
        if budget > 0:
            _lift_sheltered_potential(player)

    if injury_days >= 40 and budget > 0:
        budget *= 0.62
    elif injury_days >= 20 and budget > 0:
        budget *= 0.78

    # Bounce-back: a player who has slid from his peak and has strung together strong
    # form earns rating back, even past the "expected" ceiling, until about 33.
    peak99 = float(getattr(player, "_dev_peak_ovr99", 0.0) or 0.0)
    now99 = current * 99.0 if current <= 1.5 else current
    if _form > 0.04 and age <= 33 and not for_in_season:
        slid = max(0.0, peak99 - now99) / 99.0
        if slid > 0.008:
            budget = max(budget, min(slid * 0.55, 0.010 + _form * 0.10))
        elif age >= 24:
            budget = max(budget, min(0.008, _form * 0.06))

    decline = str(profile.get("decline_state") or "none")
    # Age-driven forced decline starts at 36. A strong year does not cancel it.
    if age >= 36:
        decline = "late_decline" if age >= 39 else "early_decline"
    elif decline in ("early_decline", "late_decline"):
        decline = "aging"
    _form_soft = _clamp(1.0 - _form * 4.0, 0.45, 1.25)
    if decline == "late_decline":
        budget = min(budget, -0.012 * under * _form_soft)
    elif decline == "early_decline":
        budget = min(budget, -0.006 * under * _form_soft)
    elif decline == "aging" and budget > 0.004:
        budget = min(budget, 0.004)
    elif decline != "none" and budget > 0:
        budget *= 0.70

    if for_in_season and under <= 0.0 and overperf > 0.04:
        # Out-producing his rating is growth at any age, even at or past potential.
        earned = float(overperf) * 0.03 * _clamp(env_g, 0.85, 1.15) * (0.9 + 0.2 * float(morale))
        budget = max(budget, earned)

    if budget > 0 and _young_ahl_development_opportunity(player):
        # A top AHL job is a development role. It is not "failed to make the NHL."
        budget *= 1.10

    if budget > 0:
        ovr99 = current * 99.0 if current <= 1.5 else current
        budget *= _elite_growth_scale(ovr99)
        # Accepted his role in a GM meeting (franchise/role_acceptance.py): no growth
        # penalty from it and a development boost while he's in it.
        _role_mult = getattr(player, "_role_accept_growth_mult", None)
        if _role_mult:
            budget *= max(1.0, min(1.30, float(_role_mult)))
        budget = min(budget, max(0.0, _season_gain_room(player)) / 99.0)

    return float(budget)


def _young_ahl_development_opportunity(player: Any) -> bool:
    """AHL top-line or top power-play usage at 23 or under."""
    if _get_player_age(player) > 23:
        return False
    league = str(getattr(player, "_dev_growth_league", "") or "").upper()
    if "AHL" not in league:
        return False
    role = _get_player_role(player)
    toi_q = _safe_attr_float(player, ["toi_quality", "_toi_quality"], 0.5)
    pp = _safe_attr_float(player, ["_dev_pp_share", "pp_usage", "_pp_usage"], 0.0)
    usage = _safe_attr_float(player, ["_dev_usage_factor"], 1.0)
    if any(k in role for k in ("top", "first", "elite", "pp1", "power")):
        return True
    return bool(toi_q >= 0.75 or pp >= 0.35 or usage >= 1.02)


# Separate mid-season vs season-end pools (design §11).
_IN_SEASON_POOL_SHARE = 0.40  # share of ONE annual budget spent in-season (year-end pays the rest)
_SEASON_END_POOL_SHARE = 0.58


def _runway_kid(player: Any) -> bool:
    """23 or under with at least five points of potential left to grow into."""
    if _get_player_age(player) > 23:
        return False
    return (_potential(player) - _get_player_ovr(player)) * 99.0 >= 5.0


def _in_season_share(player: Any) -> float:
    """Share of the ONE yearly budget paid during the season.

    High-potential kids grow while they play: more of their year lands at the
    checkpoints and less at the summer pass. The year's total is unchanged,
    because the summer pass pays only what in-season growth did not.
    """
    if _runway_kid(player):
        return 0.60 if _get_player_age(player) <= 21 else 0.52
    return float(_IN_SEASON_POOL_SHARE)


_META_RATING_KEYS = frozenset(
    {
        "dev_potential",
        "dev_ceiling",
        "potential",
        "overall",
        "ovr",
        "true_potential",
        "true_ceiling",
        "_generated_profile",
        "generated_profile",
    }
)


def allocate_growth_to_attributes(
    player: Any,
    growth_budget: float,
    role: Any = None,
    archetype: Any = None,
    phase: str = "NORMAL",
) -> Dict[str, float]:
    """Distribute seasonal growth budget (0–1 OVR scale) across attribute keys."""
    ratings = getattr(player, "ratings", None)
    if not ratings or not isinstance(ratings, dict) or not ratings:
        return {}

    _ = role

    skill_keys = [k for k in ratings.keys() if str(k).lower() not in _META_RATING_KEYS]
    if not skill_keys:
        return {}

    full_ratings = ratings
    prev_arch = getattr(player, "archetype", None)
    try:
        if archetype is not None:
            setattr(player, "archetype", archetype)
        setattr(player, "ratings", {k: full_ratings[k] for k in skill_keys})
        n = max(1, len(skill_keys))
        total_growth_scale = float(growth_budget) * 99.0
        phase_up = str(phase or "NORMAL").upper()
        if phase_up == "REGRESSION":
            total_growth_scale = max(-0.55 * n, min(-0.06 * n, total_growth_scale))
        else:
            # Allow larger concentrated sprays so display OVR can move.
            total_growth_scale = min(float(total_growth_scale), max(10.0, 0.45 * n))

        seed = distribute_growth_by_player_type(
            player, 1.0 if total_growth_scale >= 0 else -1.0, phase=phase_up
        )
        if not seed:
            seed = {k: 1.0 for k in skill_keys}
        if total_growth_scale >= 0 and phase_up != "REGRESSION":
            # GM development focus from a player meeting (e.g. Develop Playmaking).
            try:
                from app.sim_engine.franchise.player_directives import dev_focus_seed_bias  # noqa: WPS433

                seed = dev_focus_seed_bias(player, seed, skill_keys)
            except Exception:
                pass

        # Concentrate on fewer archetype-weighted skills (design §7).
        ranked = sorted(seed.items(), key=lambda kv: abs(float(kv[1])), reverse=True)
        focus_n = max(4, min(8, len(ranked)))
        focus = dict(ranked[:focus_n])
        weight_sum = sum(abs(float(v)) for v in focus.values()) or float(focus_n)
        target = abs(float(total_growth_scale))
        sign = -1.0 if total_growth_scale < 0 or phase_up == "REGRESSION" else 1.0
        deltas = {
            k: sign * target * (abs(float(v)) / weight_sum) for k, v in focus.items()
        }

        if phase_up == "REGRESSION":
            for k in list(deltas.keys()):
                deltas[k] = max(-5.0, min(-0.5, float(deltas[k])))
        else:
            for k in list(deltas.keys()):
                deltas[k] = min(9.0, max(0.8 if sign > 0 else -1.5, float(deltas[k])))
        return deltas
    finally:
        setattr(player, "ratings", full_ratings)
        if archetype is not None:
            if prev_arch is None:
                try:
                    delattr(player, "archetype")
                except Exception:
                    setattr(player, "archetype", prev_arch)
            else:
                setattr(player, "archetype", prev_arch)


def ensure_displayed_ovr_delta(
    player: Any,
    *,
    ovr_before_01: float,
    target_display_delta: float,
    rng: Any,
    phase: str = "NORMAL",
    archetype: Any = None,
    tolerance: float = 0.55,
    max_iters: int = 10,
    min_abs_target: float = 0.35,
) -> Dict[str, float]:
    """
    After attribute spray, correct toward the intended displayed OVR change.

    Preserves attribute-based OVR while ensuring budgets mean visible growth.
    """
    from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01

    if not isinstance(rng, random.Random):
        rng = random.Random()
    target = float(target_display_delta)
    if abs(target) < float(min_abs_target):
        return {}

    corrective: Dict[str, float] = {}
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict) or not ratings:
        return {}

    for _ in range(max(1, int(max_iters))):
        cur = float(player_current_ovr_01(player))
        actual = (cur - float(ovr_before_01)) * 99.0
        shortfall = target - actual
        if target >= 0 and shortfall <= tolerance:
            break
        if target < 0 and shortfall >= -tolerance:
            break
        chunk_disp = min(abs(shortfall), 3.2)
        chunk_01 = (chunk_disp / 99.0) * (1.0 if shortfall > 0 else -1.0)
        chunk_01 *= 1.55 if shortfall > 0 else 1.20
        phase_use = phase if shortfall > 0 else "REGRESSION"
        deltas = allocate_growth_to_attributes(
            player,
            chunk_01,
            role=str(getattr(player, "role", "") or ""),
            archetype=archetype,
            phase=phase_use,
        )
        if not deltas:
            break
        ranked = sorted(deltas.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:5]
        if not ranked:
            break
        wsum = sum(abs(float(v)) for _, v in ranked) or 1.0
        scale = abs(float(chunk_01)) * 99.0
        sign = 1.0 if shortfall > 0 else -1.0
        focused = {k: sign * scale * (abs(float(v)) / wsum) for k, v in ranked}
        applied = apply_attribute_deltas(player, focused)
        for k, v in applied.items():
            corrective[k] = float(corrective.get(k, 0.0)) + float(v)
        persist_recomputed_ovr(player)
        if not applied:
            break

    # Last resort: category-wide bump so display OVR actually lands near target.
    # Raising all skill attrs by ~S moves category averages (and OVR) by ~S.
    cur = float(player_current_ovr_01(player))
    actual = (cur - float(ovr_before_01)) * 99.0
    shortfall = target - actual
    if (target >= 0 and shortfall > tolerance) or (target < 0 and shortfall < -tolerance):
        skill_keys = [k for k in ratings.keys() if str(k).lower() not in _META_RATING_KEYS]
        if skill_keys:
            bump = min(abs(shortfall) * 1.08, 9.0) * (1.0 if shortfall > 0 else -1.0)
            flat = {k: bump for k in skill_keys}
            applied = apply_attribute_deltas(player, flat)
            for k, v in applied.items():
                corrective[k] = float(corrective.get(k, 0.0)) + float(v)
            persist_recomputed_ovr(player)
            # Fine-tune once more if still short (diminishing).
            cur2 = float(player_current_ovr_01(player))
            actual2 = (cur2 - float(ovr_before_01)) * 99.0
            short2 = target - actual2
            if abs(short2) > tolerance and skill_keys:
                bump2 = min(abs(short2) * 1.05, 5.0) * (1.0 if short2 > 0 else -1.0)
                applied2 = apply_attribute_deltas(player, {k: bump2 for k in skill_keys})
                for k, v in applied2.items():
                    corrective[k] = float(corrective.get(k, 0.0)) + float(v)
                persist_recomputed_ovr(player)

    return corrective


def settle_season_displayed_ovr(
    player: Any,
    rng: Any,
    *,
    earned_display: float,
    start_01: float,
    phase: str = "NORMAL",
    archetype: Any = None,
    finalize: bool = False,
) -> float:
    """Land the year on the points earned, floored. Never round a fraction up.

    +1.4 shows as +1. The leftover 0.4 is kept on ``_dev_ovr_carry`` when the
    year closes, and the next year adds it before flooring again.
    """
    from app.sim_engine.entities.player import display_rating, persist_recomputed_ovr, player_current_ovr_01

    if not getattr(player, "_dev_carry_locked", False):
        try:
            setattr(player, "_dev_carry_for_season", float(getattr(player, "_dev_ovr_carry", 0.0) or 0.0))
            setattr(player, "_dev_carry_locked", True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    carry_in = float(getattr(player, "_dev_carry_for_season", 0.0) or 0.0)
    earned = float(earned_display) + carry_in
    shown = int(math.floor(earned + 1e-9))
    if finalize:
        try:
            setattr(player, "_dev_ovr_carry", max(0.0, earned - float(max(shown, 0))))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if shown < 1:
        return 0.0
    target = float(shown)
    cur = float(player_current_ovr_01(player))
    actual = (cur - float(start_01)) * 99.0
    # Settling rounds a year's growth; it never carries him through his hidden ceiling.
    # (A stale season-start reading made every year look "owed" and pushed players
    # past it by about a point a year.)
    try:
        _ceil = _growth_ceiling99(player)
    except Exception:
        _ceil = None
    if _ceil is not None:
        target = min(target, max(actual, float(_ceil) - float(start_01) * 99.0))
    if actual + 0.30 < target:
        ensure_displayed_ovr_delta(
            player,
            ovr_before_01=float(start_01),
            target_display_delta=target,
            rng=rng,
            phase=phase,
            archetype=archetype,
            tolerance=0.30,
            max_iters=8,
        )
    # The card rounds. Stop once it shows the floored point, and pull back a
    # spray that crossed into the next one.
    ratings = getattr(player, "ratings", None)
    start_disp = int(display_rating(start_01))
    # Only pull back a spray this call made. Points he already had when settling began
    # (a World Juniors boost, a camp bump) are not "overshoot": cutting them walked junior
    # goalies down 3-5 overall in the middle of a season.
    allowed = max(shown, int(display_rating(cur)) - start_disp)
    if isinstance(ratings, dict) and ratings:
        for _ in range(5):
            shown_now = int(display_rating(player_current_ovr_01(player))) - start_disp
            if shown_now <= allowed:
                break
            skill_keys = [k for k in ratings.keys() if str(k).lower() not in _META_RATING_KEYS]
            if not skill_keys:
                break
            apply_attribute_deltas(player, {k: -0.6 for k in skill_keys})
            persist_recomputed_ovr(player)
    after = float(player_current_ovr_01(player))
    return (after - cur) * 99.0


def reevaluate_ceilings_from_performance(player: Any, rng: Any) -> Dict[str, Any]:
    """
    Raise projected / active / maximum ceilings when overperformance evidence is strong.

    Potential is an evolving evaluation — not a fixed destination (design §3–5, §13).
    """
    from app.sim_engine.entities.player import clamp01, display_rating

    if not isinstance(rng, random.Random):
        rng = random.Random()

    profile = resolve_development_profile(player)
    age = _get_player_age(player)
    if age > 35:
        return {"applied": False, "reason": "outside_window"}

    current = float(profile.get("current_ovr", _get_player_ovr(player)))
    expected = float(profile.get("expected_ceiling", current))
    maximum = float(profile.get("maximum_ceiling", max(expected, current + 0.03)))
    prod = _safe_attr_float(
        player,
        ["production_score", "recent_performance_score", "points_signal", "production"],
        0.5,
    )
    morale = _get_player_morale(player)
    ovr100 = current * 99.0 if current <= 1.5 else current
    expected_prod = _expected_production_score_for_ovr(ovr100)
    overperf = prod - expected_prod
    momentum = _clamp(_safe_float(getattr(player, "_dev_breakout_momentum", 0.0), 0.0), 0.0, 1.0)

    # Store multi-season momentum from this season's evidence.
    mom_delta = 0.0
    if overperf >= 0.12 and morale >= 0.55:
        mom_delta = 0.18 + min(0.22, overperf * 0.55)
    elif overperf >= 0.05:
        mom_delta = 0.08
    elif overperf <= -0.12:
        mom_delta = -0.14
    new_mom = _clamp(momentum + mom_delta, 0.0, 1.0)
    try:
        setattr(player, "_dev_breakout_momentum", new_mom)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if overperf < 0.08 and new_mom < 0.35:
        return {"applied": False, "reason": "insufficient_evidence", "momentum": new_mom}

    # Projected potential moves more than maximum (design §13 / §19).
    proj_delta = 0.0
    active_delta = 0.0
    max_delta = 0.0
    if overperf >= 0.22 and new_mom >= 0.45 and age <= 24:
        proj_delta = rng.uniform(0.008, 0.016)  # ~+0.8–1.6 pot
        active_delta = proj_delta + rng.uniform(0.0, 0.006)
        max_delta = rng.uniform(0.0, 0.008)
        label = "breakout"
    elif overperf >= 0.14 or new_mom >= 0.55:
        proj_delta = rng.uniform(0.005, 0.012)
        active_delta = proj_delta
        max_delta = rng.uniform(0.0, 0.005) if new_mom >= 0.5 else 0.0
        label = "strong"
    elif overperf >= 0.08:
        proj_delta = rng.uniform(0.003, 0.008)
        active_delta = proj_delta * 0.85
        max_delta = 0.0
        label = "solid"
    else:
        return {"applied": False, "reason": "borderline", "momentum": new_mom}

    if age >= 30:
        proj_delta *= 0.65
        active_delta *= 0.65
        max_delta *= 0.50

    # Low-pot stars: allow climbing toward maximum even when near expected.
    new_expected = clamp01(min(0.99, expected + proj_delta))
    new_active = clamp01(min(0.99, max(new_expected, expected + active_delta)))
    new_max = clamp01(min(0.99, maximum + max_delta))
    new_max = max(new_max, new_active)

    profile["expected_ceiling"] = new_expected
    profile["maximum_ceiling"] = new_max
    profile["active_development_ceiling"] = new_active
    profile["breakout_chance"] = _clamp(
        float(profile.get("breakout_chance", 0.08)) + (0.04 if label == "breakout" else 0.015),
        0.05,
        0.55,
    )
    try:
        setattr(player, "development_profile", profile)
        setattr(player, "potential", float(new_expected))
        ratings = getattr(player, "ratings", None)
        if isinstance(ratings, dict):
            ratings["dev_potential"] = float(display_rating(new_expected))
            ratings["dev_ceiling"] = float(display_rating(new_max))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Soft profile reclassification signal for UI / storylines.
    try:
        if label == "breakout" and new_mom >= 0.5:
            setattr(player, "_dev_profile_reclass_pending", True)
            setattr(
                player,
                "_dev_profile_reclass_note",
                f"Overperformance raised projected potential "
                f"{display_rating(expected):.0f}→{display_rating(new_expected):.0f}",
            )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "applied": True,
        "label": label,
        "expected_before": expected,
        "expected_after": new_expected,
        "maximum_before": maximum,
        "maximum_after": new_max,
        "momentum": new_mom,
        "overperformance": round(overperf, 3),
    }


def apply_attribute_deltas(player: Any, attribute_deltas: Dict[str, float]) -> Dict[str, float]:
    """Apply attribute deltas in-place; return {key: applied_delta} on display scale."""
    ratings = getattr(player, "ratings", None)
    applied: Dict[str, float] = {}
    if not ratings or not isinstance(ratings, dict) or not attribute_deltas:
        return applied
    for k, d in attribute_deltas.items():
        if k not in ratings or str(k).lower() in _META_RATING_KEYS:
            continue
        before = _safe_float(ratings[k], 50)
        # Keep sub-point precision so small seasonal budgets accumulate.
        after = _clamp(before + float(d), 20.0, 99.0)
        delta = after - before
        if abs(delta) < 1e-9:
            continue
        ratings[k] = after
        applied[k] = round(delta, 4)
    if applied:
        inval = getattr(player, "_invalidate_ovr_memo", None)
        if callable(inval):
            try:
                inval()
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    return applied


def apply_player_development(player: Any, rng: Any) -> None:
    """
    Apply young-player growth via bounded attribute budgets and seasonal ledger.
    Does not mutate overall/ovr except through persist_recomputed_ovr.
    """
    from app.sim_engine.entities.player import (
        normalize_rating_gap,
        persist_recomputed_ovr,
        player_current_ovr_01,
    )
    from app.sim_engine.progression.potential import ensure_development_ledger

    if player_is_transcendent(player):
        lock_transcendent_overall(player)
        return
    if not isinstance(rng, random.Random):
        rng = random.Random()

    season_id = getattr(player, "_active_dev_season", None) or "default"
    ledger = ensure_development_ledger(player, season_id)
    if ledger.get("development_applied"):
        return

    def _mark_ledger(
        *,
        ovr_before: float,
        ovr_after: float,
        attribute_deltas: Optional[Dict[str, float]] = None,
        source_path: str = "apply_player_development",
    ) -> None:
        ledger["ovr_before"] = round(float(ovr_before), 6)
        ledger["ovr_after"] = round(float(ovr_after), 6)
        ledger["attribute_deltas"] = dict(attribute_deltas or {})
        ledger["source_path"] = source_path
        ledger["development_applied"] = True
        try:
            setattr(player, "development_ledger", ledger)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    ovr_before = float(player_current_ovr_01(player))
    profile = resolve_development_profile(player)
    potential = float(profile.get("expected_ceiling", ovr_before))
    archetype = str(getattr(player, "_dev_archetype", "") or "").strip()
    if not archetype:
        archetype = _lazy_assign_dev_archetype(player, potential, rng)
        setattr(player, "_dev_archetype", archetype)

    dev_type = str(getattr(player, "dev_type", "standard") or "standard").lower()
    age = _get_player_age(player)
    surplus_now = float(getattr(player, "_dev_season_points_surplus", 0.0) or 0.0)
    gp_dev = int(getattr(player, "gp", 0) or getattr(player, "games_played", 0) or 0)
    career_year = gp_dev >= 40 and surplus_now >= 12.0
    if career_year:
        # A season well above his projection has to open the ceiling. Otherwise
        # the year-end pass sees gap ≈ 0 and throws the surplus away.
        cur = float(profile.get("current_ovr", ovr_before) or ovr_before)
        exp = float(profile.get("expected_ceiling", potential) or potential)
        lift = 0.012 if surplus_now < 25.0 else (0.018 if surplus_now < 40.0 else 0.024)
        if surplus_now >= 20.0 and gp_dev >= 40 and age > 23:
            ovr_disp = ovr_before * 99.0 if ovr_before <= 1.5 else float(ovr_before)
            lift = max(lift, (ovr_disp + 1.0) / 99.0 - exp)
        # A big young year can open the ceiling by a point. It does not chase overall.
        if age <= 23:
            lift = min(lift, 1.0 / 99.0)
        if age >= 36:
            lift *= 0.70
        # A big year nudges the ceiling he already had. It does not adopt his overall as the new potential.
        new_exp = min(0.99, exp + lift)
        profile["expected_ceiling"] = new_exp
        profile["maximum_ceiling"] = min(
            0.99,
            max(float(profile.get("maximum_ceiling", new_exp) or new_exp), new_exp),
        )
        profile["active_development_ceiling"] = max(
            float(profile.get("active_development_ceiling", new_exp) or new_exp),
            new_exp,
        )
        potential = new_exp
        try:
            setattr(player, "development_profile", profile)
            setattr(player, "potential", float(new_exp))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    career_stage = determine_development_career_stage(player)
    _safe_setattr(player, "development_career_stage", career_stage)
    calculate_nhl_readiness_score(player)
    update_player_nhl_eta(player)
    calculate_development_fit_score(player)
    calculate_age_decline_profile(player)
    apply_prime_refinement(player)

    growth_eligible = age <= 35 or (career_year and age <= 38)
    if not growth_eligible:
        if _is_goalie(player) and 24 <= age <= 33 and (dev_type == "late_bloomer" or rng.random() <= 0.28):
            growth_eligible = True
        elif 31 < age <= 33 and rng.random() <= 0.22:
            growth_eligible = True

    if not growth_eligible:
        revert_budget = _revert_checkpoint_tails(player, 0.0)
        if abs(revert_budget) >= 0.0002:
            ensure_displayed_ovr_delta(
                player,
                ovr_before_01=ovr_before,
                target_display_delta=float(revert_budget) * 99.0,
                rng=rng,
                phase="REGRESSION" if revert_budget < 0 else "NORMAL",
                tolerance=0.05,
                max_iters=4,
                min_abs_target=0.02,
            )
        ovr_after = float(persist_recomputed_ovr(player))
        _mark_ledger(
            ovr_before=ovr_before,
            ovr_after=ovr_after,
            attribute_deltas={},
            source_path="apply_player_development:outside_window",
        )
        _finalize_development_metadata(
            player,
            dev_phase=str(getattr(player, "_dev_last_phase", "NORMAL") or "NORMAL"),
            net_growth=0.0,
            archetype=archetype,
            report_type="decline"
            if career_stage in (STAGE_VETERAN, STAGE_DECLINING, STAGE_LATE_CAREER)
            else "prime_refinement",
            reason="Outside primary development window.",
        )
        return

    curve_hint = str(
        getattr(player, "_pipeline_dev_curve", "")
        or getattr(player, "_dev_curve_hint", "")
        or "normal"
    ).lower()
    dev_phase = _dev_archetype_phase_roll(archetype, age, curve_hint, rng)

    # Established real-NHL / dynasty-txt identities should not yo-yo on random REGRESSION
    # years when they met reasonable production for their rating band.
    pinned_identity = bool(
        getattr(player, "dynasty_ratings_import", False)
        or str(getattr(player, "real_nhl_rating_note", "") or "") in ("dynasty_txt", "real_nhl")
    )
    try:
        pin_ovr = float(getattr(player, "real_nhl_target_ovr", 0) or 0)
    except (TypeError, ValueError):
        pin_ovr = 0.0
    if pin_ovr >= 0.84:
        pinned_identity = True
    if pinned_identity and dev_phase == "REGRESSION" and 25 <= age <= 32:
        prod_early = _safe_attr_float(
            player,
            ["production_score", "recent_performance_score", "points_signal", "production"],
            0.5,
        )
        ovr100_pin = ovr_before * 99.0 if ovr_before <= 1.5 else float(ovr_before)
        expected_pin = _expected_production_score_for_ovr(ovr100_pin)
        if prod_early >= expected_pin - 0.11:
            dev_phase = "NORMAL" if rng.random() < 0.62 else "STALL"

    adj = int(getattr(player, "_nhl_adjustment_years_remaining", 0) or 0)
    if adj > 0:
        u = rng.random()
        if u < 0.16:
            dev_phase = "STALL"
        elif u < 0.29:
            dev_phase = "SPIKE" if rng.random() < 0.52 else "REGRESSION"
        elif u < 0.40:
            dev_phase = "REGRESSION"

    prev_momentum = float(getattr(player, "_career_momentum", 0.0) or 0.0)
    role = str(getattr(player, "role", "") or "").lower()
    if prev_momentum >= 70.0 and dev_phase != "REGRESSION" and rng.random() < 0.22:
        dev_phase = "SPIKE"
    elif prev_momentum <= -70.0 and dev_phase != "SPIKE" and rng.random() < 0.24:
        dev_phase = "STALL"

    # Strong NHL seasons should not roll a dead-stall year when runway remains.
    prod = _safe_attr_float(
        player,
        ["production_score", "recent_performance_score", "points_signal", "production"],
        0.5,
    )
    _ceil_now = _growth_ceiling99(player)
    if _ceil_now is not None:
        gap_now = float(normalize_rating_gap(ovr_before, float(_ceil_now) / 99.0))
    else:
        gap_now = float(normalize_rating_gap(ovr_before, potential))
    if age <= 26 and gap_now >= 0.04 and prod >= 0.78:
        if dev_phase == "STALL":
            dev_phase = "SPIKE" if prod >= 0.88 and rng.random() < 0.55 else "NORMAL"
        elif dev_phase == "NORMAL" and prod >= 0.88 and rng.random() < 0.42:
            dev_phase = "SPIKE"
    if age <= 24 and gap_now >= 0.08 and prod >= 0.85 and dev_phase == "REGRESSION":
        # Elite young producers rarely take a full regression year.
        if rng.random() < 0.65:
            dev_phase = "NORMAL"

    if dev_phase in ("NORMAL", "SPIKE") and age <= 27:
        breakout_p = float(profile.get("breakout_chance", 0.08)) * 0.35
        if any(k in role for k in ("top_line", "top_4", "second", "line2")):
            breakout_p += 0.01
        if prev_momentum >= 35.0:
            breakout_p += 0.01
        if rng.random() < min(0.08, breakout_p):
            dev_phase = "SPIKE"
            setattr(player, "_development_breakout_event", True)

    setattr(player, "_dev_last_phase", dev_phase)
    if adj > 0:
        setattr(player, "_nhl_adjustment_years_remaining", max(0, adj - 1))

    bp = float(getattr(player, "_bust_pressure", 0.08) or 0.08)
    sm = float(getattr(player, "_steal_momentum", 0.06) or 0.06)
    if dev_phase == "REGRESSION":
        bp += rng.uniform(0.045, 0.11)
    elif dev_phase == "SPIKE":
        sm += rng.uniform(0.055, 0.13)
    elif dev_phase == "STALL" and age < 24:
        bp += rng.uniform(0.025, 0.07)
    setattr(player, "_bust_pressure", max(0.0, min(0.96, bp)))
    setattr(player, "_steal_momentum", max(0.0, min(0.96, sm)))

    ratings = getattr(player, "ratings", None)
    if not ratings or not isinstance(ratings, dict) or not ratings:
        ovr_after = float(persist_recomputed_ovr(player))
        _mark_ledger(
            ovr_before=ovr_before,
            ovr_after=ovr_after,
            attribute_deltas={},
            source_path="apply_player_development:no_ratings",
        )
        _finalize_development_metadata(
            player,
            dev_phase=dev_phase,
            net_growth=0.0,
            archetype=archetype,
            report_type="growth",
            reason="No ratings container on player.",
        )
        return

    assign_prospect_realization(player)
    nudge_prospect_realization(player, season_id)
    budget = calculate_season_growth_budget(
        player, None, profile, rng=rng, dev_phase=dev_phase
    )
    surplus_final = float(getattr(player, "_dev_season_points_surplus", 0.0) or 0.0)
    gp_final = int(getattr(player, "gp", 0) or getattr(player, "games_played", 0) or gp_dev or 0)
    target_perf_total = _clamp(surplus_final * 0.14, 0.0, 6.5)
    bump_so_far = float(getattr(player, "_in_season_perf_bump_total", 0.0) or 0.0)
    year_end_perf = max(0.0, target_perf_total - bump_so_far)
    if year_end_perf > 0.05 and dev_phase != "REGRESSION":
        budget += year_end_perf / 99.0
    if budget > 0:
        budget = min(budget, max(0.0, _season_gain_room(player)) / 99.0)
    # Winning clubs grow. Losing clubs slide, including players who were flat.
    try:
        _pts = getattr(player, "_season_team_points_pct", None)
        _pts_f = float(_pts) if _pts is not None else None
    except (TypeError, ValueError):
        _pts_f = None
    if _pts_f is not None:
        if _pts_f >= 0.575:
            budget = budget * 1.03 if budget > 0 else budget * 0.97
        elif _pts_f <= 0.425:
            budget = budget * 0.97 if budget > 0 else budget
            budget -= 0.001
    elif surplus_final < 0.0 and gp_final >= 20:
        under = abs(surplus_final)
        threshold_end = 6.0 * min(84, gp_final) / 84.0
        if under > threshold_end and age < 32:
            budget += -min(0.035, (under - threshold_end) * 0.06 / 99.0)
    # Soft stall when already at expected — still allow a small real step unless
    # the player is truly capped (gap ~0). A capped player (gap_now <= 0.004) must
    # NOT get a forced positive floor here: resolve_development_profile's
    # `expected < current_ovr` safety net would then ratchet potential up to match
    # the forced growth every season, producing unbounded climb with zero runway
    # (see PLAYER_DEVELOPMENT_SYSTEM_REPORT.md §9.3). Only players with real,
    # if small, remaining gap (0.004 < gap <= 0.02) get a floor.
    _ceil_now = _growth_ceiling99(player)
    if _ceil_now is not None:
        gap_now = float(normalize_rating_gap(ovr_before, float(_ceil_now) / 99.0))
    else:
        gap_now = float(normalize_rating_gap(ovr_before, potential))
    if gap_now <= 0.004 and dev_phase not in ("REGRESSION", "SPIKE") and not career_year:
        budget = min(max(budget, 0.0), 0.006)
    # ONE annual budget: the year-end pass pays only what in-season pulses did not
    # already spend (it used to add its own 65-75% pool on top of a 45% in-season
    # pool, plus the ice-time boost: ~1.5x a year's growth).
    _net_in = float(getattr(player, "_in_season_growth_net_01", 0.0) or 0.0)
    intended_year = float(budget)
    growth_league = str(getattr(player, "_dev_growth_league", "") or "").upper()
    young_minors = age <= 23 and growth_league not in ("", "NHL")
    if budget > 0 and not young_minors:
        budget = max(0.0, float(budget) - max(0.0, _net_in))
    if (
        career_year
        and budget >= 0
        and dev_phase != "REGRESSION"
        and not young_minors
        and _net_in >= max(0.004, intended_year * 0.40)
    ):
        # The three in-season checkpoints already paid most of this year.
        # The offseason keeps only what is still unpaid.
        budget = min(budget, max(0.0, intended_year - _net_in))
    elif budget < 0 and not young_minors:
        budget = min(0.0, float(budget) - min(0.0, _net_in))
        # The engine's age roll already takes the yearly aging loss; this budget only
        # adds a little for the oldest players so the two don't stack into -4 at 31.
        _age_now = _get_player_age(player)
        budget *= 1.5 if _age_now >= 38 else (1.2 if _age_now >= 36 else 0.8)
    budget = _revert_checkpoint_tails(player, budget)

    # Prospects already received their in-season pulses: only pay what is still owed.
    # AHL and junior seasons use the gap-scaled year, not the NHL close rate.
    _owed = prospect_offseason_leftover(player)
    if young_minors:
        if _owed is not None:
            budget = max(0.0, float(_owed))
            intended_year = max(float(intended_year), float(budget) + max(0.0, _net_in))
        else:
            # No in-season plan paid the ratings. The year is the gap to potential.
            phase_for_cap = "STALL" if dev_phase == "REGRESSION" else dev_phase
            cap = prospect_year_payment(player, phase_for_cap)
            budget = float(cap) * (0.45 if phase_for_cap == "STALL" else 1.0)
            intended_year = float(budget)
    elif _owed is not None and budget > 0:
        budget = min(float(budget), float(_owed))

    # The offseason is its own period. It adds to the overall the season
    # already produced. It does not replace that growth or give it back.
    extra = offseason_growth_points(player)
    if extra >= 0.5 and age < 36:
        budget = max(0.0, float(budget)) + extra / 99.0
        intended_year = (_season_ovr_gained(player) + float(budget) * 99.0) / 99.0
        try:
            setattr(player, "_offseason_growth_season", getattr(player, "_active_dev_season", None))
            setattr(player, "_offseason_growth_points", round(extra, 2))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # One season does not walk through the hidden ceiling.
    _room = _realization_room99(player)
    if _room is not None and budget > 0:
        budget = min(float(budget), max(0.0, float(_room)) / 99.0)

    # Live OVR before this pass (for displayed-target correction). Mid-season gains
    # already accrued; season-end targets additional movement from the end pool.
    live_before = float(player_current_ovr_01(player))

    # Ledger "before" should reflect season-start OVR when available (cumulative report).
    try:
        start_disp = getattr(player, "season_start_ovr", None)
        if start_disp is not None:
            ovr_before = float(start_disp) / 99.0 if float(start_disp) > 1.5 else float(start_disp)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    target_display = float(budget) * 99.0
    deltas = allocate_growth_to_attributes(
        player,
        budget,
        role=role,
        archetype=archetype,
        phase=dev_phase,
    )
    applied = apply_attribute_deltas(player, deltas)
    persist_recomputed_ovr(player)
    corrective = ensure_displayed_ovr_delta(
        player,
        ovr_before_01=live_before,
        target_display_delta=target_display,
        rng=rng,
        phase=dev_phase,
        archetype=archetype,
    )
    for k, v in corrective.items():
        applied[k] = float(applied.get(k, 0.0)) + float(v)

    # Round the year's earned overall once. A stack of sub-point pulses does not
    # have to land on a whole number by itself.
    try:
        earned_disp = max(float(intended_year), float(budget) + max(0.0, _net_in)) * 99.0
        settle_extra = settle_season_displayed_ovr(
            player,
            rng,
            earned_display=earned_disp,
            start_01=float(ovr_before),
            phase=dev_phase,
            archetype=archetype,
            finalize=True,
        )
        if settle_extra:
            applied["season_display_settle"] = float(settle_extra)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Performance can raise projected / active / max ceilings (design §4–5).
    try:
        reevaluate_ceilings_from_performance(player, rng)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    ovr_after = float(persist_recomputed_ovr(player))
    _mark_ledger(
        ovr_before=ovr_before,
        ovr_after=ovr_after,
        attribute_deltas=applied,
        source_path="apply_player_development",
    )
    try:
        from app.sim_engine.progression.potential import lift_potential_with_growth

        lift_potential_with_growth(player, ovr_before, ovr_after)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    net_growth = (ovr_after - ovr_before) * 99.0
    report_type = "growth"
    if dev_phase == "SPIKE":
        report_type = "breakout"
    elif abs(target_display) >= 5.0 and net_growth >= 4.5:
        report_type = "breakout"
    elif dev_phase == "STALL":
        report_type = "stall"
    elif dev_phase == "REGRESSION":
        report_type = "regression"

    env_g = float(getattr(player, "_dev_env_growth_mult", 1.0) or 1.0)
    tw = str(getattr(player, "_dev_env_team_window", "") or "")
    reason = (
        f"archetype={archetype} growth_phase={dev_phase} age={age} "
        f"budget_01={budget:.4f} target_dOVR={target_display:.1f} "
        f"env_window={tw or 'n/a'} env_growth_x={env_g:.2f}"
    )
    _finalize_development_metadata(
        player,
        dev_phase=dev_phase,
        net_growth=net_growth,
        archetype=archetype,
        report_type=report_type,
        reason=reason,
    )
    # Refresh readiness/ETA from post-growth ability so timelines move with evidence.
    calculate_nhl_readiness_score(player)
    update_player_nhl_eta(player)
    mom = _update_career_momentum(player, net_growth=net_growth, dev_phase=dev_phase)
    setattr(player, "career_momentum", round(mom, 1))

    if dev_phase in ("STALL", "REGRESSION") and float(getattr(player, "_bust_pressure", 0.0) or 0.0) >= 0.42:
        if not getattr(player, "_development_failure_reason", None):
            setattr(
                player,
                "_development_failure_reason",
                rng.choice(
                    [
                        "skating_never_translated",
                        "nhl_pace_processing_limit",
                        "injury_disruption",
                        "offense_did_not_translate",
                        "confidence_collapse",
                        "poor_role_opportunity",
                        "defensive_reads_stalled",
                    ]
                ),
            )

    pname = (
        getattr(player, "name", None)
        or getattr(getattr(player, "identity", None), "name", None)
        or "Player"
    )
    if float(getattr(player, "_bust_pressure", 0) or 0) >= 0.5 and rng.random() < 0.22:
        setattr(
            player,
            "_bust_steal_pending_line",
            (
                f"BUST/STEAL TRACKING: {pname} trending_bust_pressure="
                f"{float(getattr(player, '_bust_pressure', 0) or 0):.2f} steal_momentum="
                f"{float(getattr(player, '_steal_momentum', 0) or 0):.2f}"
            ),
        )
    elif float(getattr(player, "_steal_momentum", 0) or 0) >= 0.55 and rng.random() < 0.2:
        setattr(
            player,
            "_bust_steal_pending_line",
            (
                f"BUST/STEAL TRACKING: {pname} emerging_steal_signal momentum="
                f"{float(getattr(player, '_steal_momentum', 0) or 0):.2f}"
            ),
        )

    try:
        setattr(player, "_in_season_growth_spent_01", 0.0)
        setattr(player, "_in_season_growth_net_01", 0.0)
        setattr(player, "_pot_checkpoint_moved", 0.0)
        setattr(player, "_season_checkpoint_budget_01", None)
        setattr(player, "_nhl_season_plan", None)
        setattr(player, "_nhl_checkpoint_marks", None)
        setattr(player, "_nhl_checkpoint_done", [])
        setattr(player, _IN_SEASON_BUDGET_CARRY_KEY, 0.0)
        # Next season reads the carry this year just stored.
        setattr(player, "_dev_carry_locked", False)
        clear_in_season_performance_state(player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _sync_in_season_remaining(player: Any, plan: Dict[str, Any]) -> None:
    """In-season room left is this target's share minus what the pulses already paid."""
    annual = float(plan.get("annual") or 0.0)
    if annual < 0:
        net = float(getattr(player, "_in_season_growth_net_01", 0.0) or 0.0)
        plan["in_season_remaining"] = min(0.0, annual * _in_season_share(player) - min(0.0, net))
        return
    spent = float(getattr(player, "_in_season_growth_spent_01", 0.0) or 0.0)
    plan["in_season_remaining"] = max(0.0, annual * _in_season_share(player) - spent)


def _refresh_nhl_plan_annual(player: Any, plan: Dict[str, Any], rng: Any, phase: str) -> None:
    """Replace the day-8 budget once the season line is real: 20, 41, and 61 games.

    The new number is the year's target. Pulses keep only what that target's
    in-season share has not already paid. A fresh 40% on top of the old spend
    would pay the player again at every checkpoint.
    """
    gp = _get_games_played(player)
    done = [int(x) for x in (plan.get("annual_at_gp") or [])]
    due = [ck for ck in (20, 41, 61) if gp >= ck and ck not in done]
    if not due:
        return
    profile = resolve_development_profile(player)
    plan["annual"] = float(
        calculate_season_growth_budget(
            player, None, profile, rng=rng, dev_phase=phase, for_in_season=True
        )
    )
    plan["annual_at_gp"] = sorted(set(done).union(due))
    _sync_in_season_remaining(player, plan)


def apply_in_season_development_pulse(
    player: Any,
    rng: Any,
    *,
    pulse_fraction: float = 0.12,
    checkpoint_gp: Optional[int] = None,
) -> float:
    """
    Mid-season growth from the dedicated in-season pool (~30% of annual).

    Does not consume the season-end pool / year-end ledger.
    Returns display-OVR delta applied this pulse.
    """
    from app.sim_engine.entities.player import (
        normalize_rating_gap,
        persist_recomputed_ovr,
        player_current_ovr_01,
    )

    if player is None or getattr(player, "retired", False):
        return 0.0
    if not isinstance(rng, random.Random):
        rng = random.Random()

    age = _get_player_age(player)
    assign_prospect_realization(player)
    ovr_before_01 = float(player_current_ovr_01(player))
    profile = resolve_development_profile(player)
    potential = float(profile.get("expected_ceiling", ovr_before_01))
    gap = float(normalize_rating_gap(ovr_before_01, potential))
    prod = _safe_attr_float(
        player,
        ["production_score", "recent_performance_score", "points_signal", "production"],
        0.5,
    )
    ovr100_pulse = _get_player_ovr_0_100(player)
    gp_pulse = _get_games_played(player)
    perf_gap = float(prod) - float(_expected_production_score_for_deployment(player, ovr100_pulse))
    rel_pulse = gp_pulse / (gp_pulse + 15.0) if gp_pulse > 0 else 0.0
    perf_mult = _clamp(1.0 + 2.2 * perf_gap * rel_pulse, 0.55, 1.85)
    if _runway_kid(player) and _sheltered_depth_role(player):
        perf_mult = max(perf_mult, 0.95)

    # ONE plan per player per season (phase + annual budget), rolled on the first
    # pulse and reset at season start. Re-rolling the phase every pulse (SPIKE
    # 1.55-2.2x) moved the in-season cap around and scattered same-age players
    # from +1 to +16. The archetype now picks the phase, as for prospects.
    decline_now = str(profile.get("decline_state") or "none")
    if age >= 39:
        decline_now = "late_decline"
    elif age >= 36:
        decline_now = "early_decline"
    elif decline_now in ("early_decline", "late_decline"):
        decline_now = "aging"
    # A declining veteran keeps a negative pulse only while he is under his
    # production line AND his multi-season form is weak. Producing holds him (STALL).
    _rf, _rn = rolling_form_score(player)
    must_decline = (age >= 36 or decline_now in ("early_decline", "late_decline")) and (
        rel_pulse < 0.35 or (perf_gap < 0.0 and _rf < 0.02)
    )
    plan = getattr(player, "_nhl_season_plan", None)
    if not isinstance(plan, dict):
        if (not must_decline) and age >= 36 and gap <= 0.015:
            phase = "STALL"
        else:
            archetype_p = str(getattr(player, "_dev_archetype", "") or "")
            curve_p = str(getattr(player, "_pipeline_dev_curve", "normal") or "normal")
            try:
                phase = _dev_archetype_phase_roll(archetype_p, age, curve_p, rng)
            except Exception:
                phase = "NORMAL"
            if phase == "REGRESSION" and age <= 27:
                phase = "STALL"
            if phase == "STALL" and age <= 22 and gap >= 0.08:
                # A 20-year-old with a big ceiling doesn't sit dead still for a whole year.
                phase = "NORMAL"
        gp_now = _get_games_played(player)
        plan = {
            "phase": phase,
            "annual": float(
                calculate_season_growth_budget(
                    player, None, profile, rng=rng, dev_phase=phase, for_in_season=True
                )
            ),
            # Checkpoints already passed are baked into this first roll.
            "annual_at_gp": [ck for ck in (20, 41, 61) if gp_now >= ck],
        }
        _sync_in_season_remaining(player, plan)
        _safe_setattr(player, "_nhl_season_plan", plan)
    phase = str(plan.get("phase") or "NORMAL")
    if phase == "REGRESSION" and rel_pulse >= 0.35 and perf_gap >= 0.0:
        # Rolled as a decline year, but he is producing: this pulse holds.
        phase = "STALL"
    # A regression roll stays a regression once decline has started.
    # Younger rolls still become a stall so a bad archetype year does not dump them.
    if phase == "REGRESSION" and not must_decline:
        phase = "STALL"
        plan["phase"] = phase
    if checkpoint_gp is not None:
        _refresh_nhl_plan_annual(player, plan, rng, phase)
    frac = pulse_fraction * rng.uniform(0.85, 1.15)
    annual = float(plan.get("annual") or 0.0)
    # Pulses draw only from the in-season share of the annual budget.
    season_pool = abs(float(annual)) * _in_season_share(player)
    prev_carry = float(profile.get("pulse_carry") or 0.0)
    pulse_slice = season_pool * float(frac) * (1.0 if annual >= 0 else -1.0)
    pulse_slice *= float(perf_mult)
    raw = pulse_slice + prev_carry
    spent_now = float(getattr(player, "_in_season_growth_spent_01", 0.0) or 0.0)
    # Carry is part of the 40% share, not an extra on top of the year.
    if annual >= 0:
        room = max(0.0, season_pool - spent_now)
        if raw > room:
            raw = room
    else:
        room = -max(0.0, season_pool - spent_now)
        if raw < room:
            raw = room
    if abs(raw) < 0.0005:
        if age <= 24 and gap >= 0.06 and annual >= 0:
            pulse_budget = 0.0024 if phase == "SPIKE" else 0.0018
            profile["pulse_carry"] = 0.0
        else:
            profile["pulse_carry"] = float(raw)
            try:
                setattr(player, "development_profile", profile)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return 0.0
    else:
        pulse_budget = float(raw)
        profile["pulse_carry"] = 0.0
    try:
        setattr(player, "development_profile", profile)
        setattr(player, _IN_SEASON_BUDGET_CARRY_KEY, float(profile.get("pulse_carry") or 0.0))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    spent = float(getattr(player, "_in_season_growth_spent_01", 0.0) or 0.0)
    # The in-season share of the CURRENT target, minus what earlier pulses paid.
    # A 0.012 floor used to reopen that share every time the plan was re-rolled.
    if "in_season_remaining" not in plan:
        _sync_in_season_remaining(player, plan)
    if annual >= 0:
        left = max(0.0, float(plan.get("in_season_remaining") or 0.0))
        if pulse_budget > 0:
            pulse_budget = min(pulse_budget, left)
    else:
        pool_cap = abs(float(annual)) * _in_season_share(player)
        if pulse_budget < 0 and spent + abs(pulse_budget) > pool_cap:
            pulse_budget = -max(0.0, pool_cap - spent)
    if pulse_budget == 0.0:
        return 0.0
    _room = _realization_room99(player)
    if _room is not None and perf_gap > 0.04 and rel_pulse >= 0.35:
        # Production can carry a player a few points past his hidden ceiling.
        _room += 3.0
    if _room is not None and pulse_budget > 0:
        pulse_budget = min(float(pulse_budget), max(0.0, float(_room)) / 99.0)
    if pulse_budget == 0.0:
        return 0.0

    archetype = str(getattr(player, "_dev_archetype", "") or getattr(player, "archetype", "") or "")
    deltas = allocate_growth_to_attributes(
        player,
        pulse_budget,
        role=str(getattr(player, "role", "") or ""),
        archetype=archetype or None,
        phase=phase,
    )
    if not deltas:
        return 0.0
    apply_attribute_deltas(player, deltas)
    persist_recomputed_ovr(player)
    ensure_displayed_ovr_delta(
        player,
        ovr_before_01=ovr_before_01,
        target_display_delta=float(pulse_budget) * 99.0,
        rng=rng,
        phase=phase,
        archetype=archetype or None,
        tolerance=0.4,
        max_iters=6,
        min_abs_target=0.04,
    )
    ovr_after_01 = float(persist_recomputed_ovr(player))
    delta_disp = (ovr_after_01 - ovr_before_01) * 99.0
    try:
        from app.sim_engine.progression.potential import lift_potential_with_growth

        lift_potential_with_growth(player, ovr_before_01, ovr_after_01)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "_in_season_growth_spent_01", spent + abs(float(pulse_budget)))
        if annual >= 0 and "in_season_remaining" in plan:
            plan["in_season_remaining"] = max(
                0.0, float(plan.get("in_season_remaining") or 0.0) - abs(float(pulse_budget))
            )
        setattr(
            player,
            "_in_season_growth_net_01",
            float(getattr(player, "_in_season_growth_net_01", 0.0) or 0.0) + float(pulse_budget),
        )
        accum = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
        setattr(player, "_in_season_ovr_delta_accum", accum + delta_disp)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(delta_disp)


def apply_season_growth_checkpoint(player: Any, rng: Any, *, share: float = 0.25) -> float:
    """Deprecated: franchise mode uses apply_nhl_in_season_checkpoint at 20/41/61 GP."""
    del share
    season_year = int(getattr(player, "_active_dev_season", 0) or getattr(player, "last_development_year", 0) or 0)
    due = player_nhl_checkpoints_due(player, season_year or 2026)
    if not due:
        return 0.0
    return float(apply_nhl_in_season_checkpoint(player, rng, season_year=season_year or 2026, checkpoint_gp=due[0]))


# ---------------------------------------------------------------------------
# Prospect in-season growth: OVR and potential move on separate tracks.
# ---------------------------------------------------------------------------
# Prospects earn most of their annual growth *during* the season, spread over many
# small pulses. The remainder is left for the offseason pass.
_PROSPECT_IN_SEASON_SHARE = 0.85
_PROSPECT_PULSES_PER_SEASON = 22
_PROSPECT_POT_SEASON_CAP = 1.0  # display points; a big year is +1, not a new ceiling
_POOL_RANGE_SEASON_CAP = 2.0  # value-band ceiling, kept wider so a hot year still separates
_PROSPECT_POT_SEASON_CAP_TRANSCENDENT = 3.0
_PROSPECT_POT_REVIEW_EVERY = 4  # pulses (~monthly at one pulse per 8 calendar days)
_PROSPECT_POT_MIN_GP = 12


def prospect_year_cap(player: Any, phase: str = "NORMAL") -> float:
    """One season of prospect OVR growth, on the 0–1 scale, scaled by the gap to potential.

    Boom seasons pay up to PROSPECT_SEASON_CAP when the stats grade that high
    (via prospect_year_payment). The gap-scaled baseline here covers ordinary
    runway years so a 65 with a 90 ceiling can still climb without a boxcar.
    """
    profile = resolve_development_profile(player)
    pot = float(profile.get("expected_ceiling", 0.5) or 0.5)
    cur = float(profile.get("current_ovr", 0.5) or 0.5)
    pot99 = pot * 99.0 if pot <= 1.5 else pot
    ovr99 = cur * 99.0 if cur <= 1.5 else cur
    realized = _growth_ceiling99(player)
    if realized is not None:
        pot99 = float(realized)
    gap = max(0.0, pot99 - ovr99)
    share = 0.45
    age = _get_player_age(player)
    if 18 <= age <= 22 and gap > 0.0:
        # 18-22: spread the remaining gap over the years left to ~23 instead of a flat
        # share a year. Still lets a big gap pay a real season without dumping it all
        # into year one.
        years_left = max(1.25, 23.5 - float(age))
        share = max(0.38, min(0.62, 1.85 / years_left))
    if realized is not None:
        # Pay toward the hidden ceiling, and do not step past it.
        cap = min(PROSPECT_SEASON_CAP / 99.0, share * gap / 99.0, gap / 99.0)
    else:
        cap = max(0.015, min(PROSPECT_SEASON_CAP / 99.0, share * gap / 99.0))
    pick = 99
    ident = getattr(player, "identity", None)
    sources = (
        getattr(player, "draft_overall_pick", None),
        getattr(player, "overall_pick", None),
        getattr(ident, "draft_pick", None) if ident is not None else None,
    )
    for raw in sources:
        try:
            if raw is not None and int(raw) > 0:
                pick = int(raw)
                break
        except (TypeError, ValueError):
            continue
    curve = str(getattr(player, "_pipeline_dev_curve", "") or "").lower()
    tier = str(getattr(player, "_pipeline_potential_tier", "") or "").lower()
    elite = (
        0 < pick <= 10
        or curve in ("fast", "elite", "star")
        or tier == "elite"
        or bool(getattr(player, "_pipeline_franchise_flag", False))
    )
    if elite:
        cap = min(PROSPECT_SEASON_CAP / 99.0 + 0.01, cap + 0.01)
    if str(phase or "").upper() == "SPIKE":
        cap = min(PROSPECT_SEASON_CAP / 99.0 + 0.015, cap + 0.01)
    cap *= _elite_growth_scale(ovr99)
    if realized is not None:
        cap = min(float(cap), gap / 99.0)
    return float(max(0.0, cap))


def _junior_age_ppg_factor(age: int) -> float:
    """Same weights as the junior conversion: 17 → 1.25, 20 → 0.85."""
    try:
        age_i = int(age)
    except (TypeError, ValueError):
        age_i = 20
    if age_i <= 17:
        return 1.25
    if age_i >= 20:
        return max(0.70, 0.85 - 0.05 * (age_i - 20))
    return 1.25 + (age_i - 17) * (0.85 - 1.25) / 3.0


def _prospect_payment_multiplier(player: Any) -> float:
    """Age weight for a junior skater, or a cut when a goalie's save percentage is ordinary."""
    mult = 1.0
    if _is_goalie(player):
        if getattr(player, "_dev_goalie_modest", False):
            mult *= 0.45
    else:
        raw = getattr(player, "_dev_age_ppg_factor", None)
        if raw is None:
            league = str(getattr(player, "_dev_growth_league", "") or "").upper()
            if league and not (league in ("", "NHL") or ("NHL" in league and "AHL" not in league)):
                raw = _junior_age_ppg_factor(_get_player_age(player))
            else:
                raw = 1.0
        try:
            raw_f = float(raw or 1.0)
        except (TypeError, ValueError):
            raw_f = 1.0
        # The 20-22 junior weight (0.85 -> 0.75) is a stat-conversion weight; as a pay
        # cut it stacked on the age-scaled year in prospect_year_cap.
        if 18 <= _get_player_age(player) <= 22:
            raw_f = max(raw_f, 0.92)
        mult *= raw_f
    return max(0.35, min(1.35, mult))


def prospect_year_payment(player: Any, phase: str = "NORMAL") -> float:
    """Gap-scaled prospect year, after the age weight or the modest-goalie cut.

    Once an AHL/junior counting line exists, the season grade is the year:
    boom +4–5.5, good +2–3, alright about +1, meh 0. Gap runway only fills in
    before enough games have been played.
    """
    paid = float(prospect_year_cap(player, phase)) * _prospect_payment_multiplier(player)
    ctx = season_growth_context(player)
    if ctx.get("level") in ("ahl", "echl", "rights") and ctx.get("has_line"):
        paid = float(ctx.get("gain") or 0.0) / 99.0
    # Never pay more overall than the remaining gap to potential.
    try:
        pot99 = float(_scout_potential99(player))
        ovr99 = float(_get_player_ovr_0_100(player))
        paid = min(paid, max(0.0, (pot99 - ovr99) / 99.0))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return float(paid)


def _sync_prospect_plan_payment(player: Any, plan: Dict[str, Any]) -> None:
    base = plan.get("base_annual")
    if base is None:
        plan["base_annual"] = float(plan.get("annual") or 0.0)
        base = plan["base_annual"]
    base_f = float(base or 0.0)
    annual = base_f * _prospect_payment_multiplier(player) if base_f > 0 else base_f
    if annual > 0:
        # Producing prospects grow faster, slumping ones slower (once a few GP of evidence;
        # junior lines only reach ~12 GP by season's end).
        try:
            evidence, gp = prospect_performance_evidence(player)
            if gp >= 4:
                annual *= max(0.80, min(1.35, 1.0 + 0.45 * float(evidence) * min(1.0, gp / 12.0)))
                room = _realization_room99(player)
                if room is not None:
                    annual = min(annual, max(base_f, max(0.0, room) / 99.0))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    plan["annual"] = annual
    plan["total"] = annual * _PROSPECT_IN_SEASON_SHARE


def _prospect_season_plan(player: Any, rng: Any, season_id: Any) -> Dict[str, Any]:
    """Roll (once per season) the annual growth target + phase this prospect follows."""
    assign_prospect_realization(player)
    plan = getattr(player, "_prospect_season_plan", None)
    if isinstance(plan, dict) and plan.get("season") == season_id:
        _sync_prospect_plan_payment(player, plan)
        return plan

    profile = resolve_development_profile(player)
    potential = float(profile.get("expected_ceiling", 0.5))
    archetype = str(getattr(player, "_dev_archetype", "") or "").strip()
    if not archetype:
        archetype = _lazy_assign_dev_archetype(player, potential, rng)
        _safe_setattr(player, "_dev_archetype", archetype)
    age = _get_player_age(player)
    curve = str(getattr(player, "_pipeline_dev_curve", "normal") or "normal")
    phase = _dev_archetype_phase_roll(archetype, age, curve, rng)
    if phase == "STALL" and 17 <= age <= 21 and rng.random() < 0.30:
        phase = "NORMAL"
    # Prospects do not "regress" season-long here; a bad year is a stall.
    if phase == "REGRESSION":
        phase = "STALL"
    annual = float(calculate_season_growth_budget(player, None, profile, rng=rng, dev_phase=phase))
    # The raw budget sits near +1 overall. The gap to potential is the year's
    # target: a 78 with 92 potential is paid about +5 to +7, a short gap stays
    # near +1.5. A stall year pays less than half of that, not a second hard cap.
    year_cap = prospect_year_cap(player, phase)
    if annual > 0:
        annual = year_cap * (0.45 if phase == "STALL" else 1.0)
    else:
        annual = max(annual, -0.018)
    plan = {
        "season": season_id,
        "phase": phase,
        "base_annual": annual,
        "annual": annual,
        "total": annual * _PROSPECT_IN_SEASON_SHARE,
        "pulses": 0,
        "spent": 0.0,
        "pot_gain": 0.0,
    }
    _sync_prospect_plan_payment(player, plan)
    _safe_setattr(player, "_prospect_season_plan", plan)
    return plan


def prospect_offseason_leftover(player: Any, *, consume: bool = True) -> Optional[float]:
    """
    Growth (0-1 OVR scale) still owed to this prospect after in-season pulses, or None when
    the prospect has no unconsumed in-season plan (caller then uses its normal full budget).
    Prevents pulses + the offseason pass from stacking past one annual budget.
    """
    plan = getattr(player, "_prospect_season_plan", None)
    if not isinstance(plan, dict) or plan.get("consumed"):
        return None
    spent = float(plan.get("spent", 0.0) or 0.0)
    pulses = int(plan.get("pulses") or 0)
    # A pulse count that never moved the ratings did not pay the year. The
    # offseason then uses a full budget instead of the unpaid 15%.
    if pulses <= 0 or spent < 0.004:
        if consume:
            plan["consumed"] = True
        return None
    left = max(0.0, float(plan.get("annual", 0.0) or 0.0) - spent)
    if consume:
        plan["consumed"] = True
    return left


def _finish_prospect_pulse(player: Any, plan: Dict[str, Any], rng: Any, ovr_before_01: float) -> float:
    """Count this pulse, and round the season onto the ratings once a full point is earned."""
    from app.sim_engine.entities.player import player_current_ovr_01

    start = float(plan.get("start_ovr01") or ovr_before_01)
    progress = float(plan.get("pulses") or 0) / float(_PROSPECT_PULSES_PER_SEASON)
    earned_01 = float(plan.get("total") or 0.0) * min(1.0, max(0.0, progress))
    if earned_01 * 99.0 >= 1.0:
        settle_season_displayed_ovr(
            player,
            rng,
            earned_display=earned_01 * 99.0,
            start_01=start,
            phase=str(plan.get("phase") or "NORMAL"),
            archetype=str(getattr(player, "_dev_archetype", "") or "") or None,
        )
    after = float(player_current_ovr_01(player))
    moved = after - start
    plan["spent"] = moved
    try:
        setattr(player, "_in_season_growth_net_01", max(0.0, moved))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return (after - float(ovr_before_01)) * 99.0


def apply_prospect_in_season_pulse(player: Any, rng: Any, season_id: Any) -> float:
    """
    One small OVR step toward this season's prospect growth target.

    Spreads ~85% of the annual budget over ``_PROSPECT_PULSES_PER_SEASON`` pulses so overall
    rises gradually. Never touches the once-per-season ledger. Returns display-OVR delta.
    """
    from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01

    if player is None or getattr(player, "retired", False):
        return 0.0
    if not isinstance(rng, random.Random):
        rng = random.Random()

    plan = _prospect_season_plan(player, rng, season_id)
    if plan["pulses"] >= _PROSPECT_PULSES_PER_SEASON:
        return 0.0
    plan["pulses"] += 1

    total = float(plan["total"])
    ovr_before_01 = float(player_current_ovr_01(player))
    if "start_ovr01" not in plan:
        plan["start_ovr01"] = ovr_before_01
    # Follow a steady schedule: cumulative target grows linearly with the pulse count, so
    # shortfalls from attribute dilution are made up next pulse instead of piling up late.
    progress = float(plan["pulses"]) / float(_PROSPECT_PULSES_PER_SEASON)
    cum_target = total * min(1.0, progress * rng.uniform(0.9, 1.1))
    achieved = ovr_before_01 - float(plan["start_ovr01"])
    step = cum_target - achieved
    # Boom years (~+15 OVR) need a wider pulse so catch-up can finish the schedule.
    step = max(-0.016, min(0.016, float(step)))
    if (total > 0 and step <= 0.0004) or (total < 0 and step >= -0.0004) or total == 0:
        return _finish_prospect_pulse(player, plan, rng, ovr_before_01)
    archetype = str(getattr(player, "_dev_archetype", "") or "") or None
    deltas = allocate_growth_to_attributes(
        player,
        step,
        role=str(getattr(player, "role", "") or ""),
        archetype=archetype,
        phase=str(plan["phase"]),
    )
    if not deltas:
        try:
            from services.real_nhl_roster_importer import align_attribute_ovr_to_target

            target = min(0.99, max(0.40, ovr_before_01 + float(step)))
            align_attribute_ovr_to_target(player, target, rounds=12)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        persist_recomputed_ovr(player)
        ovr_mid = float(player_current_ovr_01(player))
        gained = ovr_mid - ovr_before_01
        if abs(gained) < 0.0004:
            # Bank the planned step. A full overall is applied only once it is earned,
            # so a prospect cannot gain a point on every pulse.
            bank = float(plan.get("unspent_display") or 0.0) + float(step) * 99.0
            if abs(bank) < 1.0:
                plan["unspent_display"] = bank
                return _finish_prospect_pulse(player, plan, rng, ovr_before_01)
            bump = 1 if bank > 0 else -1
            plan["unspent_display"] = bank - bump
            cur = int(round(ovr_before_01 * 99.0))
            nxt = max(40, min(99, cur + bump))
            if nxt == cur:
                return _finish_prospect_pulse(player, plan, rng, ovr_before_01)
            try:
                setattr(player, "overall", float(nxt))
                existing = getattr(player, "ovr", None)
                if existing is not None and not callable(existing):
                    setattr(player, "ovr", float(nxt) / 99.0)
            except Exception:
                return _finish_prospect_pulse(player, plan, rng, ovr_before_01)
            ovr_mid = float(nxt) / 99.0
        elif abs(gained) > abs(float(step)) + 0.004:
            ovr_mid = ovr_before_01 + float(step)
        ovr_after_01 = ovr_mid
        delta_01 = ovr_after_01 - ovr_before_01
        plan["spent"] = ovr_after_01 - float(plan["start_ovr01"])
        try:
            from app.sim_engine.progression.potential import lift_potential_with_growth

            lift_potential_with_growth(player, ovr_before_01, ovr_after_01)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            accum = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
            setattr(player, "_in_season_ovr_delta_accum", accum + delta_01 * 99.0)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return _finish_prospect_pulse(player, plan, rng, ovr_before_01)
    apply_attribute_deltas(player, deltas)
    persist_recomputed_ovr(player)
    # Spreading a small budget over ~100 attributes dilutes OVR; correct toward the intended step.
    ensure_displayed_ovr_delta(
        player,
        ovr_before_01=ovr_before_01,
        target_display_delta=float(step) * 99.0,
        rng=rng,
        phase=str(plan["phase"]),
        archetype=archetype,
        tolerance=0.15,
        max_iters=6,
    )
    ovr_after_01 = float(persist_recomputed_ovr(player))
    delta_01 = ovr_after_01 - ovr_before_01
    try:
        from app.sim_engine.progression.potential import lift_potential_with_growth

        lift_potential_with_growth(player, ovr_before_01, ovr_after_01)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        accum = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
        setattr(player, "_in_season_ovr_delta_accum", accum + delta_01 * 99.0)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return _finish_prospect_pulse(player, plan, rng, ovr_before_01)


def prospect_performance_evidence(player: Any) -> Tuple[float, int]:
    """(evidence -1..1, games played) from this season's real prospect stat line."""
    stats = getattr(player, "_prospect_season_stats", None)
    projected = getattr(player, "_prospect_projected_stats", None)
    if not isinstance(stats, dict) or not isinstance(projected, dict):
        return 0.0, 0
    try:
        gp = int(stats.get("gp") or 0)
    except (TypeError, ValueError):
        gp = 0
    if gp <= 0:
        return 0.0, 0
    try:
        from app.sim_engine.generation.prospect_league_scoring import (
            _analytics_process_score,
            _production_vs_projection,
        )

        prod = float(_production_vs_projection(stats, projected, player))
        proc = float(_analytics_process_score(player, stats, projected))
    except Exception:
        prod = _safe_float(stats.get("production_score"), 0.0)
        proc = _safe_float(stats.get("analytics_score"), 0.0)
    return _clamp(prod * 0.7 + proc * 0.3, -1.0, 1.0), gp


def apply_prospect_potential_review(player: Any, rng: Any, season_id: Any) -> Dict[str, Any]:
    """
    Independent of the OVR pulses: nudge potential from on-ice evidence.

    Overperformers gain potential even if their OVR stalled; a prospect can also grow OVR
    with no potential change. Raises are bounded by maximum_ceiling (a strong-enough
    year may edge past it) and by a per-season cap.
    """
    from app.sim_engine.entities.player import clamp01
    from app.sim_engine.progression.potential import apply_potential_drift

    if player is None or getattr(player, "retired", False):
        return {"applied": False, "reason": "no_player"}
    if not isinstance(rng, random.Random):
        rng = random.Random()
    plan = _prospect_season_plan(player, rng, season_id)

    evidence, gp = prospect_performance_evidence(player)
    if gp < _PROSPECT_POT_MIN_GP:
        return {"applied": False, "reason": "small_sample", "gp": gp}

    age = _get_player_age(player)
    cap = (
        _PROSPECT_POT_SEASON_CAP_TRANSCENDENT
        if bool(getattr(player, "_pipeline_franchise_flag", False) or getattr(player, "is_transcendent", False))
        else _PROSPECT_POT_SEASON_CAP
    )
    gained = float(plan.get("pot_gain", 0.0) or 0.0)

    age_mult = 1.2 if age <= 19 else (1.0 if age <= 20 else (0.8 if age <= 21 else 0.6))
    sample = min(1.0, gp / 30.0)
    display_delta = 0.0
    shown_pot = _scout_potential99(player)
    if shown_pot >= 90 and evidence > -0.6:
        return {"applied": False, "reason": "ceiling_already_high", "evidence": round(evidence, 3)}
    if evidence >= 0.70:
        display_delta = rng.uniform(0.4, 1.0)
    # Symmetric with the upside: prospects who keep under-producing lose ceiling
    # (busts). Previously only extreme evidence could move potential down at all.
    elif evidence <= -0.6:
        display_delta = -rng.uniform(1.0, 2.5)
    elif evidence <= -0.35:
        display_delta = -rng.uniform(0.5, 1.5)
    elif evidence <= -0.2 and rng.random() < 0.5:
        display_delta = -rng.uniform(0.3, 0.8)
    display_delta *= age_mult * sample
    if display_delta > 0:
        display_delta = min(display_delta, max(0.0, cap - gained))
    if display_delta > 0 and _development_level(player) == "rights":
        return {
            "applied": False,
            "reason": "potential_waits_for_ahl_or_nhl",
            "evidence": round(evidence, 3),
        }
    if abs(display_delta) < 0.25:
        return {"applied": False, "reason": "no_change", "evidence": round(evidence, 3)}

    profile = resolve_development_profile(player)
    expected = float(profile.get("expected_ceiling", 0.5))
    maximum = float(profile.get("maximum_ceiling", expected + 0.03))
    delta_01 = display_delta / 99.0
    if delta_01 > 0:
        room = maximum - expected
        if room < delta_01:
            # Potential stays inside the ceiling already on the card.
            # A breakout opens that ceiling by a point or two, not by walking it to 99.
            delta_01 = max(0.0, room)
        if delta_01 < 0.0025:
            return {"applied": False, "reason": "at_maximum", "evidence": round(evidence, 3)}
        display_delta = delta_01 * 99.0

    event = "breakout" if delta_01 >= 0.02 else ("bust" if delta_01 <= -0.02 else "in_season_review")
    res = apply_potential_drift(
        player,
        event,
        {"season": season_id},
        rng=rng,
        delta_01=clamp01(abs(delta_01)) * (1.0 if delta_01 > 0 else -1.0),
        force=True,
    )
    if res.get("applied") and delta_01 > 0:
        plan["pot_gain"] = gained + display_delta
    try:
        setattr(player, "_last_potential_review", {
            "season": season_id,
            "evidence": round(evidence, 3),
            "delta": round(display_delta, 2),
        })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    res["evidence"] = round(evidence, 3)
    res["display_delta"] = round(display_delta, 2)
    return res


_LIVE_OVR_SEASON_CAP = {"nhl": 4, "ahl": 5, "echl": 5, "prospect": 6}


def apply_live_overall_step(player: Any, *, season_id: Any, bucket: str, day: int = 0) -> int:
    """Move displayed overall by one point, up or down.

    A development tick used to leave most of the league unchanged. Every NHL,
    AHL, and prospect or rights-held player now moves on every tick. The season
    cap keeps a hot streak from running away: once the cap is hit, the next
    tick goes the other way, so the rating is never frozen.
    """
    if player_is_transcendent(player):
        lock_transcendent_overall(player)
        return 0
    from app.sim_engine.entities.player import display_rating, player_current_ovr_01, persist_recomputed_ovr
    from app.sim_engine.engine import _nudge_player_ovr_toward

    if player is None or getattr(player, "retired", False):
        return 0
    if not isinstance(getattr(player, "ratings", None), dict):
        return 0
    try:
        before = int(round(display_rating(player_current_ovr_01(player))))
    except Exception:
        return 0
    if before <= 0:
        return 0

    book = getattr(player, "_live_ovr_step", None)
    if not isinstance(book, dict) or book.get("season") != season_id:
        book = {"season": season_id, "net": 0}
    net = int(book.get("net") or 0)
    ctx = season_growth_context(player, bucket=bucket)
    target = float(ctx.get("gain") or 0.0)
    gained = _season_ovr_gained(player)
    # One whole point is the smallest step. Once the card is within a point of
    # the season, stop. An older player with a small decline used to be forced
    # down on every tick, which walked a 38-year-old down 25 overall.
    if gained <= -6.0 and target < 0:
        return 0
    # Prospects can bank boom seasons up to the prospect cap; NHL live ticks stay near +6.
    live_cap = PROSPECT_SEASON_CAP if str(ctx.get("level") or "") in ("rights", "ahl", "echl") else (NHL_BREAKOUT_CAP if _get_player_age(player) <= 22 else NHL_SEASON_CAP)
    if gained >= live_cap and target > 0:
        return 0
    # Only a graded season moves the card. Before, a player below his October mark
    # (summer age decline, an early slump) with a 0 target was ticked back UP to it,
    # which quietly undid aging: 36-38-year-old goalies gained +3 to +4 by February.
    # Goalies are never walked down by the tick (a cold run is not a lost skill).
    has_line = bool(ctx.get("has_line"))
    drop_at = 1.0 if target <= -1.0 else 1.5  # a poor NHL year shows on the card during the season
    if gained > target + drop_at and (has_line or target < 0.0) and not _is_goalie(player):
        direction = -1
    elif gained < target - 0.5 and target >= 1.0:
        # An established star does not climb a point because he scored like one.
        if before >= 87 and _get_player_age(player) >= 25 and gained >= target * 0.25:
            return 0
        direction = 1
    else:
        return 0

    target = max(40, min(99, before + direction))
    target01 = target / 99.0
    for strength in (1.35, 1.8, 2.4):
        try:
            _nudge_player_ovr_toward(player, target01, strength=strength)
            persist_recomputed_ovr(player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            now = int(round(display_rating(player_current_ovr_01(player))))
        except Exception:
            now = before
        if now != before:
            book["net"] = net + (1 if now > before else -1)
            try:
                setattr(player, "_live_ovr_step", book)
                setattr(player, "_last_ovr_change_reason", "development tick")
                spent = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
                setattr(player, "_in_season_ovr_delta_accum", spent + float(now - before))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return now - before

    ratings = player.ratings
    bumped = False
    try:
        from app.sim_engine.entities.ratings_model import TRAIT_KEYS as _TK
    except Exception:  # pragma: no cover
        _TK = frozenset()
    for key, raw in list(ratings.items()):
        if key in ("dev_potential", "dev_ceiling", "true_potential") or key in _TK or str(key).startswith("_"):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if val <= 1.5:
            ratings[key] = max(0.2, min(0.98, val + direction * 0.03))
        else:
            ratings[key] = int(max(20, min(99, round(val + direction * 3))))
        bumped = True
        break
    if bumped:
        try:
            inval = getattr(player, "_invalidate_ovr_memo", None)
            if callable(inval):
                inval()
            persist_recomputed_ovr(player)
            now = int(round(display_rating(player_current_ovr_01(player))))
        except Exception:
            now = before
        if now != before:
            book["net"] = net + (1 if now > before else -1)
            try:
                setattr(player, "_live_ovr_step", book)
                spent = float(getattr(player, "_in_season_ovr_delta_accum", 0.0) or 0.0)
                setattr(player, "_in_season_ovr_delta_accum", spent + float(now - before))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return now - before
    return 0
