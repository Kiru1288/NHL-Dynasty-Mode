# app/sim_engine/progression/retirement.py
"""
Career-ending logic: age thresholds (35/37/39/41+) and modifiers (OVR, injuries, cup wins).
"""

from typing import Any
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


def _age(player: Any) -> int:
    identity = getattr(player, "identity", None)
    if identity is not None and hasattr(identity, "age"):
        return int(identity.age)
    return int(getattr(player, "age", 27))


def _ovr(player: Any) -> float:
    ovr_fn = getattr(player, "ovr", None)
    if callable(ovr_fn):
        try:
            return float(ovr_fn())
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return getattr(player, "ovr", 0.5)


def _injury_history(player: Any) -> list:
    health = getattr(player, "health", None)
    if health is not None and hasattr(health, "injury_history"):
        h = getattr(health, "injury_history", [])
        return h if isinstance(h, list) else []
    return getattr(player, "injury_history", []) or []


def _cup_wins(player: Any) -> int:
    return int(getattr(player, "cup_wins", 0))


def should_player_retire(player: Any, rng: Any) -> bool:
    """
    Retirement rises with age, and rises further when the player is no longer an NHL talent.
    A useful player under 35 stays. A bad one in his 30s, an old one, or both, leaves more often.
    Returns True if the player should retire this year. Caller sets player.retired and removes from league.
    """
    age = _age(player)
    ovr = _ovr(player)
    if ovr > 1.0:
        ovr = ovr / 99.0

    # Still an NHL player. Age has to do the work.
    if age < 31 and ovr >= 0.55:
        return False
    if age < 29:
        return False

    if age >= 41:
        base = 0.88
    elif age >= 39:
        base = 0.60
    elif age >= 37:
        base = 0.30
    elif age >= 35:
        base = 0.11
    elif age >= 33 and ovr < 0.58:
        # Early 30s and clearly below an NHL lineup.
        base = 0.08 if ovr < 0.52 else 0.05
    elif age >= 31 and ovr < 0.52:
        base = 0.06
    elif age >= 29 and ovr < 0.48:
        base = 0.04
    else:
        return False

    # Being both old and bad is the case that used to hang on for years.
    if age >= 36 and ovr < 0.62:
        base += 0.08
    elif age >= 34 and ovr < 0.55:
        base += 0.06
    if ovr < 0.50:
        base += 0.10
    elif ovr < 0.58:
        base += 0.05

    # A star in his late 30s is not pushed out by the depth rate.
    if ovr >= 0.82 and age < 39:
        base *= 0.55

    injuries = _injury_history(player)
    base += min(0.12, 0.02 * len(injuries))

    cup_wins = _cup_wins(player)
    base -= min(0.12, 0.04 * cup_wins)

    chance = max(0.02, min(0.98, base))
    return rng.random() < chance
