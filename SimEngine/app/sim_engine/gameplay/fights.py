"""Fights. Both men get a fighting major and sit five minutes; nobody gets a power play.

Who fights comes from ratings: aggression, physicality and strength make a fighter, discipline and skill keep a man
out of it. About one game in four has a fight: every second or third one between division rivals, few others, and far
fewer in the playoffs.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

FIGHT_RATE = 0.17
RIVAL_BONUS = 0.30
PLAYOFF_MULT = 0.30
MAJOR_MIN = 5
#: Hands fighters rarely settle it in one game: a second fight is this likely once there was a first.
SECOND_FIGHT = 0.13


def willingness(rating: Callable[[Any, str], float], p: Any) -> float:
    """How likely this man is to drop the gloves, relative to his teammates. Stars and Lady Byng types almost never do."""
    agg, phys, strong = rating(p, "phy_aggression"), rating(p, "phy_physicality"), rating(p, "phy_strength")
    disc, skill = rating(p, "iqm_discipline"), rating(p, "off_finishing")
    score = 0.50 * agg + 0.25 * phys + 0.15 * strong - 0.25 * disc - 0.35 * max(0.0, skill - 70.0)
    return max(0.004, (max(0.0, score - 22.0) / 30.0) ** 3)


def roll_fights(
    rng: Any, home_sk: Sequence[Any], away_sk: Sequence[Any], rating: Callable[[Any, str], float], *,
    rivals: bool = False, playoff: bool = False, mult: float = 1.0, planned: Optional[tuple] = None,
) -> List[Dict[str, Any]]:
    """[{t, home, away, winner}] with the players themselves; ``t`` is seconds into regulation.

    ``planned`` is a (home man, away man) pair with a score to settle: they fight for certain, early in the game."""
    out: List[Dict[str, Any]] = []
    if not home_sk or not away_sk:
        return out
    wh, wa = [willingness(rating, p) for p in home_sk], [willingness(rating, p) for p in away_sk]
    # Two rough teams find each other more often than two skilled ones.
    mood = max(0.55, min(1.7, ((sum(wh) / len(wh)) * (sum(wa) / len(wa))) ** 0.25 / 0.70))
    p_fight = (FIGHT_RATE + (RIVAL_BONUS if rivals else 0.0)) * (PLAYOFF_MULT if playoff else 1.0) * mood * max(0.0, float(mult))
    done: set = set()
    while (planned or rng.random() < p_fight) and len(out) < 3:
        early, (h, a) = bool(planned), planned or (_pick(rng, home_sk, wh, done), _pick(rng, away_sk, wa, done))
        planned = None
        if h is None or a is None:
            break
        done.update((id(h), id(a)))
        edge = (rating(h, "phy_strength") + rating(h, "phy_balance") - rating(a, "phy_strength") - rating(a, "phy_balance")) / 60.0
        r = rng.random()
        winner = "draw" if r < 0.30 else ("home" if rng.random() < max(0.1, min(0.9, 0.5 + edge)) else "away")
        out.append({"t": float(rng.uniform(60.0, 900.0 if early else 3300.0)), "home": h, "away": a, "winner": winner})
        p_fight = SECOND_FIGHT
    out.sort(key=lambda f: f["t"])
    return out


def _pick(rng: Any, pool: Sequence[Any], weights: Sequence[float], done: set) -> Optional[Any]:
    left = [(p, w) for p, w in zip(pool, weights) if id(p) not in done]
    if not left:
        return None
    return rng.choices([p for p, _ in left], weights=[w for _, w in left], k=1)[0]
