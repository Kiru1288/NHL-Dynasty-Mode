"""Keeps the league's talent level where a new franchise starts.

Growth is decided one player at a time, and stars gained a little every year while
almost nobody over 27 gave any back. Three years in, 69 players were rated 95+
instead of 15. Scoring is shared out by rating, so every extra star made a 90 worth
less: defencemen and depth lines lost a third of their points without losing a point
of overall.

Once a summer, after everyone has developed, the league is compared with the opening
day curve below. Where a rank is stronger than it was on day one, the players there
give some of it back, veterans first. The order of players barely changes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

#: (rank in the league at the position, overall) on opening day of a new franchise.
OPENING_CURVE: Dict[str, Tuple[Tuple[int, float], ...]] = {
    "F": ((0, 97.0), (4, 96.3), (9, 95.0), (19, 93.0), (29, 91.8), (49, 90.0), (74, 88.0), (99, 86.7),
          (149, 85.1), (199, 83.7), (249, 82.2), (299, 81.0), (349, 79.6), (399, 78.1), (449, 76.5)),
    "D": ((0, 97.0), (4, 95.0), (9, 92.3), (19, 89.6), (29, 88.2), (49, 86.6), (74, 84.9), (99, 83.2),
          (149, 80.1), (199, 77.0), (249, 74.6)),
    "G": ((0, 95.7), (4, 92.5), (9, 88.0), (19, 85.0), (29, 83.0), (49, 81.0), (74, 78.0)),
}

#: How much of the excess an age gives back in a summer, and the most it can cost him.
_AGE_SHARE = ((23, 0.30, 1.0), (26, 0.50, 1.6), (29, 0.75, 2.4), (32, 0.95, 3.2), (99, 1.05, 4.0))


def curve_at(group: str, rank: int) -> Optional[float]:
    pts = OPENING_CURVE.get(group) or ()
    if not pts or rank > pts[-1][0]:
        return None
    for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
        if r0 <= rank <= r1:
            return v0 + (v1 - v0) * (rank - r0) / float(r1 - r0)
    return pts[0][1]


def _group(player: Any) -> str:
    raw = getattr(getattr(player, "identity", None), "position", None) or getattr(player, "position", "")
    pos = str(getattr(raw, "value", raw) or "").upper()
    return "G" if pos == "G" else ("D" if pos in ("D", "LD", "RD") else "F")


def _overall(player: Any) -> float:
    from app.sim_engine.entities.player import player_current_ovr_01

    return float(player_current_ovr_01(player)) * 99.0


def _age(player: Any) -> int:
    try:
        return int(getattr(getattr(player, "identity", None), "age", None) or getattr(player, "age", 26) or 26)
    except (TypeError, ValueError):
        return 26


def shift_overall(player: Any, delta99: float, *, seed: str = "") -> float:
    """Move his overall by ``delta99`` through his skills. Returns what it really moved."""
    from app.sim_engine.entities.player import persist_recomputed_ovr
    from app.sim_engine.entities.ratings_model import apply_ovr_delta

    before = _overall(player)
    for i in range(3):
        left = float(delta99) - (_overall(player) - before)
        if abs(left) < 0.15:
            break
        apply_ovr_delta(player, left, seed=f"{getattr(player, 'id', '')}|{seed}|{i}")
        inval = getattr(player, "_invalidate_ovr_memo", None)
        if callable(inval):
            inval()
        persist_recomputed_ovr(player)
    return _overall(player) - before


def league_players(teams: Sequence[Any]) -> List[Any]:
    seen: Dict[int, Any] = {}
    for team in teams or []:
        for name in ("roster", "ahl_roster"):
            for p in getattr(team, name, None) or []:
                if not getattr(p, "retired", False):
                    seen[id(p)] = p
    return list(seen.values())


def settle_league_level(league: Any, season_id: int, extra: Sequence[Any] = ()) -> Dict[str, Any]:
    """The summer correction. Runs once per season. Returns what it did."""
    if league is None or int(getattr(league, "_level_settled_season", 0) or 0) == int(season_id):
        return {"moved": 0}
    from app.sim_engine.progression.development import player_is_transcendent

    pool = league_players(list(getattr(league, "teams", None) or []))
    known = {id(p) for p in pool}
    pool += [p for p in extra if id(p) not in known and not getattr(p, "retired", False)]
    groups: Dict[str, List[Tuple[float, Any]]] = {}
    for p in pool:
        try:
            groups.setdefault(_group(p), []).append((_overall(p), p))
        except Exception:
            log.debug("league level read failed", exc_info=True)
    moved, total = 0, 0.0
    for group, rows in groups.items():
        rows.sort(key=lambda r: -r[0])
        for rank, (ovr, p) in enumerate(rows):
            target = curve_at(group, rank)
            if target is None:
                break
            excess = ovr - target
            if excess <= 0.4 or player_is_transcendent(p):
                continue
            age = _age(p)
            share, cap = next((s, c) for top, s, c in _AGE_SHARE if age <= top)
            pull = min(cap, excess * share)
            if pull < 0.25:
                continue
            try:
                got = shift_overall(p, -pull, seed=f"level{season_id}")
                ledger = getattr(p, "development_ledger", None)
                if isinstance(ledger, dict):
                    for key in ("current_ovr", "ovr_after", "end_ovr"):
                        if isinstance(ledger.get(key), (int, float)):
                            scale = 1.0 if float(ledger[key]) > 1.5 else 1.0 / 99.0
                            ledger[key] = float(ledger[key]) + got * scale
                moved += 1
                total += got
            except Exception:
                log.debug("league level shift failed", exc_info=True)
    try:
        setattr(league, "_level_settled_season", int(season_id))
    except Exception:
        log.debug("league level stamp failed", exc_info=True)
    return {"moved": moved, "points": round(total, 1)}


#: Overall where growth starts to cost more, by age. Past it a point earned is worth less
#: than half a point, and six above it almost nothing. Without this a teenager already at
#: 88 still gained 8 for a big junior year, and the world filled up with 18-year-old 95s.
_AGE_LINE = {17: 79.0, 18: 82.0, 19: 84.0, 20: 86.0, 21: 88.0, 22: 89.0, 23: 90.0, 24: 91.0}


def age_line(age: int) -> float:
    return _AGE_LINE.get(max(17, int(age)), 88.0)


def soften_gain(start: float, gain: float, age: int) -> float:
    """What a season's gain is really worth from ``start`` at this age."""
    if gain <= 0.0:
        return gain
    line = age_line(age)
    if start + gain <= line:
        return gain

    def worth(x: float) -> float:
        over = x - line
        if over <= 0.0:
            return x
        return line + 0.45 * min(over, 6.0) + 0.15 * max(0.0, over - 6.0)

    return max(0.0, worth(start + gain) - worth(start))


def star_gain_keep(player: Any) -> float:
    """Share of an in-season gain an established star keeps (1.0 for everyone else).

    A good year from a 90 is a 90 playing like a 90. He is not a 92 for it.
    """
    age = _age(player)
    if age <= 24:
        return min(1.0, soften_gain(_overall(player), 1.0, age))
    over = _overall(player) - 85.0
    if over <= 0:
        return 1.0
    return max(0.15, 1.0 - 0.14 * over)
