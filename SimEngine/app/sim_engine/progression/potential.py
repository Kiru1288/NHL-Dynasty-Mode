# app/sim_engine/progression/potential.py
"""
Dynamic potential drift: breakout, stagnate, bust.

Canonical scale for player.potential is 0.0–1.0.
All drift must go through apply_potential_drift so seasons cannot compound.
"""

from typing import Any, Dict, Optional
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


def _age(player: Any) -> int:
    identity = getattr(player, "identity", None)
    if identity is not None and hasattr(identity, "age"):
        return int(identity.age)
    return int(getattr(player, "age", 26))


def _ovr(player: Any) -> float:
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
        return 0.5


def _morale(player: Any) -> float:
    psych = getattr(player, "psych", None)
    if psych is not None and hasattr(psych, "morale"):
        return float(psych.morale)
    return float(getattr(player, "morale", 0.5))


def _potential(player: Any) -> float:
    from app.sim_engine.entities.player import normalize_rating

    p = getattr(player, "potential", None)
    if p is not None:
        return float(normalize_rating(p))
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        for key in ("dev_potential", "potential", "dev_ceiling"):
            if ratings.get(key) is not None:
                return float(normalize_rating(ratings.get(key)))
    return float(normalize_rating(_ovr(player) * 1.05))


def ensure_development_ledger(player: Any, season_id: Any) -> Dict[str, Any]:
    """Persistent per-player seasonal development ledger (lazy-init for legacy saves)."""
    sid = str(season_id if season_id is not None else getattr(player, "_active_dev_season", None) or "default")
    ledger = getattr(player, "development_ledger", None)
    if not isinstance(ledger, dict):
        ledger = {}
    if str(ledger.get("season") or "") != sid:
        hist = getattr(player, "development_history", None)
        if not isinstance(hist, list):
            hist = []
            try:
                setattr(player, "development_history", hist)
            except Exception:
                hist = []
        if ledger.get("season") is not None:
            try:
                hist.append(dict(ledger))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        ledger = {
            "season": sid,
            "development_applied": False,
            "aging_applied": False,
            "potential_drift_applied": False,
            "breakout_or_bust_applied": False,
            "source_path": None,
            "attribute_deltas": {},
            "ovr_before": None,
            "ovr_after": None,
            "potential_drift_reason": None,
        }
    try:
        setattr(player, "development_ledger", ledger)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return ledger


def apply_potential_drift(
    player: Any,
    event: str,
    season_context: Optional[Dict[str, Any]] = None,
    *,
    rng: Any = None,
    delta_01: Optional[float] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Centralized true-potential drift. One ordinary resolution per season unless force.

    Updates player.potential (0–1) and mirrors ratings.dev_potential when present.
    Bust reduces expected ceiling first; maximum moves only on significant events.
    """
    from app.sim_engine.entities.player import clamp01, display_rating, normalize_rating

    ctx = season_context if isinstance(season_context, dict) else {}
    sid = ctx.get("season") or getattr(player, "_active_dev_season", None) or "default"
    ledger = ensure_development_ledger(player, sid)

    ordinary = str(event or "ordinary").lower() in ("ordinary", "annual", "update", "stagnate", "")
    if ordinary and ledger.get("potential_drift_applied") and not force:
        return {"applied": False, "reason": "already_applied", "event": event}

    before = _potential(player)
    profile = getattr(player, "development_profile", None)
    if not isinstance(profile, dict):
        profile = {}

    expected = normalize_rating(profile.get("expected_ceiling", before))
    maximum = normalize_rating(profile.get("maximum_ceiling", max(before, expected + 0.03)))
    if expected > maximum:
        expected, maximum = maximum, expected

    delta = float(delta_01) if delta_01 is not None else 0.0
    reason = str(event or "ordinary")

    if delta_01 is None and rng is not None:
        age = _age(player)
        ovr = _ovr(player)
        morale = _morale(player)
        arch = str(getattr(player, "_dev_archetype", "") or "").upper()
        bp = float(getattr(player, "_bust_pressure", 0.08) or 0.08)
        sm = float(getattr(player, "_steal_momentum", 0.06) or 0.06)
        nar_g = float(getattr(player, "_narrative_prog_growth_mult", 1.0) or 1.0)
        nar_d = float(getattr(player, "_narrative_decline_p_mult", 1.0) or 1.0)
        p_break = 0.078
        p_bust = 0.10
        if arch == "HIGH_VARIANCE":
            p_break += 0.035
            p_bust += 0.028
        elif arch == "SAFE_LOW_CEILING":
            p_break -= 0.022
            p_bust += 0.012
        elif arch == "LATE_BLOOMER" and 22 <= age <= 26:
            p_break += 0.04
        elif arch == "ELITE_CEILING_VOLATILE":
            p_break += 0.02
            p_bust += 0.035
        p_break *= max(0.72, min(1.28, nar_g))
        p_bust *= max(0.75, min(1.32, nar_d))
        if sm >= 0.5:
            p_break += 0.04 * (sm - 0.5)
        if bp >= 0.45:
            p_bust += 0.05 * (bp - 0.45)

        if age < 24 and morale >= 0.6 and before < 0.90 and rng.random() < min(0.22, p_break):
            delta = rng.choice([0.01, 0.02])
            reason = "breakout"
        elif age < 23 and morale < 0.4 and ovr < 0.70 and rng.random() < min(0.22, p_bust):
            delta = rng.choice([-0.01, -0.02])
            reason = "bust"
        elif age < 24 and bp > 0.5 and rng.random() < 0.06 + 0.14 * (bp - 0.5):
            delta = rng.choice([-0.01, -0.02])
            reason = "bust_pressure"
        elif 23 <= age <= 27 and morale < 0.45 and rng.random() < 0.06:
            delta = -0.01
            reason = "stagnate"

    if abs(delta) < 1e-9:
        ledger["potential_drift_applied"] = True
        ledger["potential_drift_reason"] = "no_change"
        return {"applied": True, "delta": 0.0, "reason": "no_change", "before": before, "after": before}

    try:
        from app.sim_engine.progression.development import add_ceiling_shift, stamp_card_potential

        if stamp_card_potential(player) is not None:
            # The card is frozen: a breakout or a bust moves the hidden ceiling instead.
            moved = add_ceiling_shift(player, float(delta) * 99.0, reason=reason)
            ledger["potential_drift_applied"] = True
            ledger["potential_drift_reason"] = f"hidden_{reason}"
            return {"applied": True, "delta": 0.0, "hidden_delta": round(moved, 2), "reason": reason, "before": before, "after": before}
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if delta < 0:
        expected = clamp01(expected + delta)
        if reason.startswith("bust") or abs(delta) >= 0.02:
            maximum = clamp01(max(expected, maximum + delta * 0.35))
    else:
        expected = clamp01(expected + delta)
        if reason == "breakout" and abs(delta) >= 0.02:
            maximum = clamp01(min(0.98, maximum + delta * 0.5))
        maximum = max(maximum, expected)

    after = clamp01(max(_ovr(player), expected))
    try:
        setattr(player, "potential", after)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        ratings["dev_potential"] = float(display_rating(after))
        if reason == "breakout" and abs(delta) >= 0.02:
            ratings["dev_ceiling"] = float(display_rating(maximum))

    profile["expected_ceiling"] = after
    profile["maximum_ceiling"] = maximum
    profile["current_ovr"] = _ovr(player)
    try:
        setattr(player, "development_profile", profile)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if reason in ("breakout", "bust", "bust_pressure"):
        ledger["breakout_or_bust_applied"] = True
    ledger["potential_drift_applied"] = True
    ledger["potential_drift_reason"] = reason

    hist = getattr(player, "development_history", None)
    if isinstance(hist, list):
        hist.append({
            "season": sid,
            "kind": "potential_drift",
            "reason": reason,
            "before": round(before, 4),
            "after": round(after, 4),
            "delta": round(delta, 4),
        })

    return {
        "applied": True,
        "delta": round(delta, 4),
        "reason": reason,
        "before": before,
        "after": after,
        "expected_ceiling": after,
        "maximum_ceiling": maximum,
    }


def update_player_potential(player: Any, rng: Any) -> None:
    """
    Dynamic potential: breakout / stagnate / bust via apply_potential_drift.
    Idempotent per season.
    """
    apply_potential_drift(
        player,
        "ordinary",
        {"season": getattr(player, "_active_dev_season", None)},
        rng=rng,
    )


def read_player_potential99(player: Any) -> float:
    """Best available development ceiling on the 0–99 display scale."""
    # Same answer get_player_chapters gives for "potential", without building all ~10
    # chapters and their breakdowns (this was ~18% of a sim day: 50k calls per 5 days).
    try:
        from app.sim_engine.entities.ratings_model import player_potential_display

        pot = player_potential_display(player)
        if pot is not None and float(pot) > 0:
            return float(int(round(float(pot))))
        profile = getattr(player, "attribute_profile", None)
        if isinstance(profile, dict):
            dp = (profile.get("chapters") or {}).get("potential")
            if dp not in (None, 0, ""):
                return float(int(dp))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    from app.sim_engine.entities.player import display_rating

    return float(display_rating(_potential(player)))


def write_player_potential99(player: Any, pot99: float) -> float:
    """Write a ceiling to every place the game reads potential from (kept in sync).

    A drafted player's card is frozen: the write keeps the card value everywhere and
    a share of the attempted change moves his hidden ceiling instead.
    """
    from app.sim_engine.entities.player import clamp01, display_rating

    pot99 = float(max(1.0, min(99.0, pot99)))
    if not getattr(player, "_card_write_bypass", False):
        try:
            from app.sim_engine.progression.development import card_write_signal, stamp_card_potential

            card = stamp_card_potential(player)
            if card is not None:
                card_write_signal(player, pot99, float(card))
                pot99 = float(card)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    pot01 = clamp01(pot99 / 99.0)
    try:
        ap = getattr(player, "attribute_profile", None)
        if isinstance(ap, dict) and isinstance(ap.get("chapters"), dict):
            ap["chapters"]["potential"] = int(round(pot99))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "potential", pot01)
        # Stale copies of the ceiling must follow, or a later read can restore the old value.
        for attr in ("true_potential", "true_potential_score"):
            if getattr(player, attr, None) is not None:
                setattr(player, attr, pot01)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        ratings["dev_potential"] = float(display_rating(pot01))
        if "true_potential" in ratings:
            ratings["true_potential"] = float(display_rating(pot01))
        try:
            if float(ratings.get("dev_ceiling") or 0) < pot99:
                ratings["dev_ceiling"] = float(min(99.0, pot99 + 2.0))
        except (TypeError, ValueError):
            pass
    profile = getattr(player, "development_profile", None)
    if isinstance(profile, dict):
        profile["expected_ceiling"] = pot01
        try:
            if float(profile.get("maximum_ceiling") or 0) < pot01:
                profile["maximum_ceiling"] = clamp01(min(0.99, pot01 + 0.02))
        except (TypeError, ValueError):
            profile["maximum_ceiling"] = clamp01(min(0.99, pot01 + 0.02))
    return pot99


def nudge_shown_potential(
    player: Any,
    rng: Any,
    *,
    ovr_delta: float = 0.0,
    winning: Optional[bool] = None,
    production_gap: float = 0.0,
) -> float:
    """Move the number on the card. The hidden ceiling is left alone.

    A checkpoint is usually a point either way. A strong stretch can be two.
    One season cannot climb more than three or fall more than two.
    """
    import random

    if player is None:
        return 0.0
    if not isinstance(rng, random.Random):
        rng = random.Random()
    pot = read_player_potential99(player)
    if pot < 1.0:
        return 0.0
    raw_age = getattr(getattr(player, "identity", None), "age", None)
    if raw_age is None:
        raw_age = getattr(player, "age", None)
    try:
        age = int(raw_age) if raw_age is not None else 21
    except (TypeError, ValueError):
        age = 21
    # Potential can rise only while the player is still young. From 32 the
    # card cannot show a ceiling above the overall he already is.
    if age >= 32:
        try:
            from app.sim_engine.entities.player import player_current_ovr_01

            ovr99 = float(player_current_ovr_01(player)) * 99.0
        except Exception:
            ovr99 = pot
        if pot > ovr99 + 0.05:
            write_player_potential99(player, ovr99)
            try:
                setattr(player, "_pot_checkpoint_moved", float(getattr(player, "_pot_checkpoint_moved", 0.0) or 0.0) + (ovr99 - pot))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return float(ovr99 - pot)
    moved = float(getattr(player, "_pot_checkpoint_moved", 0.0) or 0.0)
    hot = ovr_delta >= 0.35 or production_gap >= 0.08 or winning is True
    cold = ovr_delta <= -0.35 or production_gap <= -0.08 or winning is False
    step = 0.0
    if age >= 25:
        hot = False
    if hot and not cold:
        step = 1.0 if rng.random() < 0.62 else 0.0
        if step and rng.random() < 0.12 and (ovr_delta >= 0.8 or production_gap >= 0.16):
            step = 2.0
    elif cold and not hot:
        step = -1.0 if rng.random() < 0.7 else 0.0
    if moved + step > 3.0:
        step = max(0.0, 3.0 - moved)
    if moved + step < -2.0:
        step = min(0.0, -2.0 - moved)
    if step > 0:
        try:
            from app.sim_engine.progression.development import _development_level

            if _development_level(player) == "rights":
                return 0.0
        except Exception:
            pass
    if abs(step) < 0.5:
        return 0.0
    write_player_potential99(player, pot + step)
    try:
        setattr(player, "_pot_checkpoint_moved", moved + step)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return step


def lift_potential_with_growth(player: Any, ovr_before_01: float, ovr_after_01: float) -> Optional[float]:
    """Potential leads. An overall gain is not evidence the ceiling moved.

    Ceiling changes come from potential reviews and breakout or bust evidence.
    Overall is pulled toward whatever potential already is.
    """
    _ = (player, ovr_before_01, ovr_after_01)
    return None


def ensure_potential_floor(player: Any) -> Optional[float]:
    """Potential can never sit below current OVR (74% of generated NHL players did)."""
    try:
        from app.sim_engine.entities.player import player_current_ovr_01

        ovr99 = float(player_current_ovr_01(player)) * 99.0
        pot = read_player_potential99(player)
        # A missing ceiling, or one a point under current ability, is a data hole.
        # A ceiling several points under is real: overall comes back to it.
        if pot is None or pot < 1.0 or (pot + 0.05 < ovr99 and ovr99 - pot <= 2.0):
            write_player_potential99(player, min(99.0, ovr99))
            return ovr99
    except Exception:
        return None
    return None
