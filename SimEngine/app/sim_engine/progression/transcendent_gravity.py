"""What a 99 cannot do.

The rest of the sim flattens a superstar on purpose: team scoring stops at
about 1.10×, finishing stops at 1.14, a junior year stops near 2.45 points a
game. A 1-in-10,000 player is past that ceiling. These factors are the part
a rating is not allowed to be.

He is on the ice for the damage. His club scores more after every talent cap,
the other club scores less, he takes the shot and the pass, juniors cannot
hold him, the building sells out, and no fair trade exists.
"""

from __future__ import annotations

from typing import Any, Tuple

# After the fast-sim talent ceiling. One dressed transcendent.
TEAM_OFFENSE = 1.28
TEAM_SUPPRESS = 0.86
# Share of the goals his line creates.
SHOT_WEIGHT = 1.90
FINISH_MULT = 1.18
ASSIST_WEIGHT = 1.75
LINE_ATTEMPT = 1.16
# What the other 31 clubs would have to send.
TRADE_PREMIUM = 1.85
# Gate and merch while he is on the NHL roster.
GATE_MULT = 1.08
# Playoffs are where a 99 gets "solved." He does not.
PLAYOFF_OFFENSE = 1.42
PLAYOFF_SUPPRESS = 0.78
# Writers flatten 150 points toward 120. This is the gap they are not allowed to close
# when he actually played and actually produced.
HART_BONUS = 22.0
LINDSAY_BONUS = 14.0
# Overall his wingers gain on top of the year they earned. Not a boom by itself.
LINEMATE_GROWTH = 1.6
# Other stars' agents point at his deal. The very top of the league moves more.
AGENT_INFLATION = 1.07
AGENT_INFLATION_ELITE = 1.10
NORRIS_BONUS = 12.0
# Coach's chart: always the first line or the first pair.
DEPLOY_BONUS = 30.0
# He can get hurt. He does not live in the trainer's room.
INJURY_MULT = 0.40
# A loss to him, a few times a year. His linemates get a small lift that still
# fades as the room gets happy, so a 50-win season does not pin anyone at 100.
FEAR_MORALE = -2.4
ROOM_MORALE = 0.25

MILESTONES = (
    ("g", 50, "50 goals"),
    ("g", 60, "60 goals"),
    ("g", 70, "70 goals"),
    ("pts", 100, "100 points"),
    ("pts", 120, "120 points"),
    ("pts", 150, "150 points"),
    ("pts", 180, "180 points"),
)


def is_transcendent(player: Any) -> bool:
    if player is None:
        return False
    d = getattr(player, "__dict__", None)
    if type(d) is dict and not isinstance(player, dict):
        if d.get("is_transcendent") or d.get("transcendent_talent"):
            return True
        return str(d.get("pipeline_tier") or "").lower() == "transcendent"
    if bool(getattr(player, "is_transcendent", False) or getattr(player, "transcendent_talent", False)):
        return True
    return str(getattr(player, "pipeline_tier", "") or "").lower() == "transcendent"


def roster_has_transcendent(players: Any) -> bool:
    for player in players or []:
        d = getattr(player, "__dict__", None)
        if type(d) is dict:
            if d.get("is_transcendent") or d.get("transcendent_talent"):
                return True
            tier = d.get("pipeline_tier")
            if not tier:
                continue
        if is_transcendent(player):
            return True
    return False


def game_goal_factors(home_has: bool, away_has: bool, *, playoff: bool = False) -> Tuple[float, float]:
    """Multipliers for (home expected goals, away expected goals)."""
    offense = PLAYOFF_OFFENSE if playoff else TEAM_OFFENSE
    suppress = PLAYOFF_SUPPRESS if playoff else TEAM_SUPPRESS
    home = 1.0
    away = 1.0
    if home_has:
        home *= offense
        away *= suppress
    if away_has:
        away *= offense
        home *= suppress
    return home, away


def _counting(row: Any, key: str) -> int:
    try:
        if key == "pts":
            goals = int(row.get("g") or row.get("goals") or 0)
            assists = int(row.get("a") or row.get("assists") or 0)
            pts = int(row.get("pts") or 0)
            return pts if pts > 0 else goals + assists
        if key == "gp":
            return int(row.get("gp") or row.get("games") or 0)
        if key == "g":
            return int(row.get("g") or row.get("goals") or 0)
        return int(row.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def award_bonus(row: Any, *, kind: str) -> float:
    """Hart and Lindsay flatten a historic year. Only a real season gets the push."""
    if not isinstance(row, dict) and not hasattr(row, "get"):
        return 0.0
    if not bool(row.get("is_transcendent") or row.get("transcendent_talent")):
        return 0.0
    gp = _counting(row, "gp")
    pts = _counting(row, "pts")
    if kind == "smythe":
        return pts * 0.9 if pts >= 16 else 0.0
    if kind == "norris":
        return NORRIS_BONUS if gp >= 50 and pts >= 40 else 0.0
    if gp < 40 or pts / max(1, gp) < 1.15:
        return 0.0
    if kind == "lindsay":
        return LINDSAY_BONUS
    if kind == "hart":
        return HART_BONUS
    return 0.0


def linemate_growth(player: Any, *, games: int) -> float:
    if is_transcendent(player) or games < 20:
        return 0.0
    if not bool(getattr(player, "_transcendent_linemate", False)):
        return 0.0
    return LINEMATE_GROWTH


def stamp_linemates(unit: Any) -> None:
    """The other two skaters on his line are in his gravity for the year."""
    players = [p for p in (unit or []) if p is not None]
    if not roster_has_transcendent(players):
        return
    for player in players:
        if not is_transcendent(player):
            try:
                setattr(player, "_transcendent_linemate", True)
            except Exception:
                pass


def deploy_value(player: Any, chart_value: float) -> float:
    if is_transcendent(player):
        return float(chart_value) + DEPLOY_BONUS
    return float(chart_value)


def league_has_transcendent(league: Any) -> bool:
    if league is None:
        return False
    for team in getattr(league, "teams", None) or []:
        if roster_has_transcendent(getattr(team, "roster", None)):
            return True
    return False


def aura_morale_delta(
    player: Any,
    *,
    team_has: bool,
    opponent_has: bool,
    team_won: bool,
    on_his_line: bool = False,
) -> float:
    if not team_has and not opponent_has:
        return 0.0
    if is_transcendent(player):
        # Wins barely move him. Losses do not bury him.
        return 0.15 if team_won else 0.8
    if on_his_line and team_won:
        return ROOM_MORALE
    if opponent_has and not team_won:
        return FEAR_MORALE
    return 0.0


def fresh_milestones(player_id: str, goals: int, points: int, already: Any) -> list:
    """Marks he has crossed that this save has not already announced."""
    seen = set(already or [])
    out = []
    for kind, mark, label in MILESTONES:
        key = f"{player_id}:{kind}:{mark}"
        value = goals if kind == "g" else points
        if value >= mark and key not in seen:
            out.append((key, label))
    return out


def shot_weight(player: Any) -> float:
    return SHOT_WEIGHT if is_transcendent(player) else 1.0


def finish_mult(player: Any) -> float:
    return FINISH_MULT if is_transcendent(player) else 1.0


def assist_weight(player: Any) -> float:
    return ASSIST_WEIGHT if is_transcendent(player) else 1.0


def line_attempt(members: Any) -> float:
    return LINE_ATTEMPT if roster_has_transcendent(members) else 1.0
