"""A little more movement at the end of a season, up and down, at every level.

Growth is earned in season_growth_context, but a poor year in the AHL, the ECHL or junior
cost nothing, and most NHL cards came back in October exactly as they left in April. Once
a summer every player's year is graded here: a good one pays a little extra, a poor one
takes a little back, and a few players surprise everybody. The step that holds the league's
level steady runs right after, so the league as a whole does not drift.
"""

from __future__ import annotations

import logging
from random import Random
from typing import Any, Dict, Iterable, Iterator, Tuple

log = logging.getLogger(__name__)

#: How often each grade moves a card, and by how many points of overall.
STEPS = {
    "great": (0.80, 0.8, 2.0),
    "good": (0.65, 0.7, 1.5),
    "poor": (0.55, -1.5, -0.6),
    "bad": (0.80, -2.4, -1.0),
}
#: An ordinary year: small chance of a summer nobody saw coming.
SURPRISE_UP, SURPRISE_DOWN = 0.17, 0.08
MIN_GAMES = 20
MOST_UP, MOST_DOWN = 5.0, -3.0  # a year that already moved this far is left alone
KID_AGE, KID_LOSS = 21, 0.6  # teenagers and 20-21s lose less: a slow year is not a career


def grade_season(player: Any, level: str) -> str:
    """great / good / plain / poor / bad for the season he just played. "" = barely played."""
    from app.sim_engine.progression import development as dev

    ctx = dev.season_growth_context(player, bucket=level)
    gp, ppg, sv = dev._season_counting_line(player)
    level = str(ctx.get("level") or level)
    if int(gp or 0) < MIN_GAMES:
        return ""
    gain = float(ctx.get("gain") or 0.0)
    if gain >= 3.0:
        return "great"
    if gain >= 1.5:
        return "good"
    if dev._is_goalie(player):
        if sv is None:
            return "plain"
        low = 0.893 if level == "nhl" else 0.890
        return "bad" if sv < low - 0.012 else ("poor" if sv < low else "plain")
    if level == "nhl":
        return "bad" if gain <= -1.5 else ("poor" if gain <= -0.7 else "plain")
    if ppg is None or gain > 0.3:
        return "plain"
    if level == "rights":
        try:
            ppg = dev._junior_ppg_equivalent(player, ppg)[0]
        except Exception:
            log.debug("junior line not translated", exc_info=True)
        return "bad" if ppg < 0.35 else ("poor" if ppg < 0.62 else "plain")
    ovr = float(dev._get_player_ovr_0_100(player))
    pace = 0.45 + max(0.0, ovr - 56.0) * 0.022 if level == "echl" else 0.35 + max(0.0, ovr - 65.0) * 0.018
    if dev._is_defense(player):
        pace *= 0.62
    return "bad" if ppg < pace * 0.40 else ("poor" if ppg < pace * 0.65 else "plain")


def swing_points(grade: str, age: int, room: float, rng: Random) -> float:
    """What the grade is worth this summer. ``room`` is the gap up to his potential."""
    if not grade:
        return 0.0
    if grade == "plain":
        roll = rng.random()
        if roll < SURPRISE_UP and age <= 31:
            pts = rng.uniform(0.7, 1.6)
        elif roll > 1.0 - SURPRISE_DOWN and age >= 20:
            pts = -rng.uniform(0.7, 1.6)
        else:
            return 0.0
    else:
        chance, lo, hi = STEPS[grade]
        if rng.random() >= chance:
            return 0.0
        pts = rng.uniform(lo, hi)
    if pts > 0:
        if age >= 32:
            return 0.0
        if age >= 28:
            pts *= 0.6
        return min(pts, max(0.0, room))
    if age <= KID_AGE:
        pts *= KID_LOSS
    return pts


def _players(league: Any) -> Iterator[Tuple[Any, str]]:
    seen = set()

    def once(rows: Iterable[Any], level: str) -> Iterator[Tuple[Any, str]]:
        for p in rows or []:
            if p is not None and id(p) not in seen and not getattr(p, "retired", False):
                seen.add(id(p))
                yield p, level

    for team in getattr(league, "teams", None) or []:
        for attr, level in (("roster", "nhl"), ("ahl_roster", "ahl"), ("echl_roster", "echl"), ("prospect_pool", "rights")):
            yield from once(getattr(team, attr, None), level)
    for block in getattr(league, "development_leagues", None) or []:
        for club in (block.get("teams") or []) if isinstance(block, dict) else []:
            held = (p for p in club.get("players") or [] if getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None))
            yield from once(held, "rights")


def run_season_swing(league: Any, season_id: int, rng: Random) -> Dict[str, int]:
    """Once per season, for every player a club holds. Returns how many went up and down."""
    out = {"up": 0, "down": 0}
    if league is None or int(getattr(league, "_season_swing_year", 0) or 0) == int(season_id):
        return out
    from app.sim_engine.progression.development import _get_player_age, _get_player_ovr_0_100, _season_start_display, player_is_transcendent
    from app.sim_engine.progression.league_level import shift_overall
    from app.sim_engine.progression.potential import read_player_potential99

    setattr(league, "_season_swing_year", int(season_id))
    for p, level in _players(league):
        try:
            if player_is_transcendent(p):
                continue
            room = float(read_player_potential99(p)) - float(_get_player_ovr_0_100(p))
            pts = swing_points(grade_season(p, level), int(_get_player_age(p)), room, rng)
            start = _season_start_display(p)
            moved = float(_get_player_ovr_0_100(p)) - start if start else 0.0
            if abs(pts) < 0.4 or (pts > 0 and moved >= MOST_UP) or (pts < 0 and moved <= MOST_DOWN):
                continue
            got = shift_overall(p, pts, seed=f"swing{season_id}")
            ledger = getattr(p, "development_ledger", None)
            if isinstance(ledger, dict):
                for key in ("current_ovr", "ovr_after", "end_ovr"):
                    if isinstance(ledger.get(key), (int, float)):
                        ledger[key] = float(ledger[key]) + got * (1.0 if float(ledger[key]) > 1.5 else 1.0 / 99.0)
            out["up" if got > 0 else "down"] += 1
        except Exception:
            log.debug("season swing failed", exc_info=True)
    return out
