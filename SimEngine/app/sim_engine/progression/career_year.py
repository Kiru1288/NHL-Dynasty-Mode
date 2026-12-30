"""Career years: why a player scores far above (or below) his rating for one season.

Three things do it, and they add up:

* luck      some seasons everything goes in, some seasons nothing does. Drawn fresh every year.
* the spot  a depth player on the right line in the right system gets more of the puck.
* the deal  a player in the last year of his contract with nothing signed plays for his money.

services/career_years works out the spot and the deal during the season and leaves the result on
the player. The game engine only reads it. Goals are shared out inside a fixed team total, so one
man's career year never raises league scoring.
"""

from __future__ import annotations

import math
import random
import zlib
from typing import Any, Dict

ATTR = "_career_year"
HOT, COLD = 0.055, 0.055      # how often a season is a real outlier
LUCK_LO, LUCK_HI = 0.55, 1.80


def seeded(*parts: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(str(x) for x in parts).encode("utf-8")))


def room(ovr: float) -> float:
    """How far one season can carry him past his rating. A star already is what he is."""
    return max(0.22, min(1.0, (92.0 - float(ovr)) / 11.0))


def season_luck(pid: str, year: int, ovr: float) -> float:
    """Share of his chances that go in this season, next to a normal year (1.0)."""
    rng = seeded("cyluck", pid, year)
    luck = math.exp(rng.gauss(-0.0085, 0.13))
    roll, much = rng.random(), room(ovr)
    if roll < HOT:
        luck *= 1.0 + rng.uniform(0.28, 0.62) * much
    elif roll > 1.0 - COLD:
        luck *= 1.0 - rng.uniform(0.20, 0.38) * much
    return max(LUCK_LO, min(LUCK_HI, luck))


def state(player: Any, year: Any = None) -> Dict[str, Any]:
    """What services/career_years left on him, or {} when there is nothing for this season."""
    st = getattr(player, ATTR, None)
    if not isinstance(st, dict) or (year is not None and int(st.get("year") or 0) != int(year or 0)):
        return {}
    return st


def involve_mult(player: Any, year: Any = None) -> float:
    """More (or less) of his line's attack goes through him."""
    return max(0.80, min(1.45, float(state(player, year).get("inv") or 1.0)))


def finish_mult(player: Any, year: Any = None) -> float:
    return max(0.85, min(1.30, float(state(player, year).get("fin") or 1.0)))


def lasting_share(player: Any) -> float:
    """How much of last season's extra scoring says something about the player himself (0.35-1).

    Luck says nothing, playing for a contract says a little, the right spot says most."""
    st = state(player)
    if not st:
        return 1.0
    ln = lambda k: math.log(max(0.5, float(st.get(k) or 1.0)))  # noqa: E731
    luck = ln("luck")
    fake = 0.9 * luck if luck > 0 else 0.0
    fake += 0.6 * max(0.0, ln("deal_mult")) + 0.25 * max(0.0, ln("spot_mult"))
    return max(0.35, min(1.0, 1.0 - fake / 0.6))


# ------------------------------------------------------------------------- what other clubs make of it
def club_read(team: Any) -> float:
    """How well a front office tells a real step forward from a career year. 0 falls for it, 1 never does."""
    tid = str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")
    boss = getattr(team, "gm_name", None) or getattr(team, "general_manager", None) or ""
    boss = getattr(boss, "name", None) or boss
    return seeded("cyread", tid, boss if isinstance(boss, str) else "").random()


def club_worth(team: Any, player: Any) -> float:
    """What a club thinks he is worth next to his numbers: 0.75-1.10."""
    st = state(player)
    doubt = float(st.get("doubt") or 0.0)
    if doubt <= 0.05 or team is None:
        return 1.0
    read = club_read(team)
    if read < 0.25:          # pays for the goals he just scored
        return 1.0 + 0.10 * doubt
    return 1.0 - 0.25 * doubt * min(1.0, read + 0.15)


def club_term(team: Any, player: Any, years: int) -> int:
    """A careful club does not give a career year a long contract."""
    doubt = float(state(player).get("doubt") or 0.0)
    if doubt >= 0.35 and club_read(team) >= 0.45:
        return max(1, min(int(years), 2 if doubt >= 0.6 else 3))
    return int(years)
