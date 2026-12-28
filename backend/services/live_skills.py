"""Who each player is on the ice: separate skills measured against the whole league, a style, and a mood.

* Ratings are read by exact name (never by pieces of words).
* Every skill is the player's percentile among all NHL skaters, so a superstar stands out in any game and a weak
  team looks weak. The ends are stretched: the middle of the league stays close together.
* A player's own strongest skills (compared with his other skills) choose his style, so two players with the same
  overall rating do not play alike.
"""
from __future__ import annotations

import random
import zlib
from bisect import bisect_left, bisect_right
from typing import Any, Dict, List, Optional

SKILLS: Dict[str, tuple] = {
    "spd": ("skg_speed", "skg_transition_speed"), "acc": ("skg_acceleration", "skg_explosiveness"),
    "agi": ("skg_agility", "skg_edge_work", "skg_pivot_speed"), "ctl": ("pc_puck_control", "pc_puck_protection", "pc_control_under_pressure"),
    "dek": ("pc_deking", "pc_stickhandling", "pc_creativity_puck"), "pas": ("pm_passing_accuracy", "pm_passing_speed"),
    "vis": ("pm_passing_vision", "pm_offensive_read", "pm_playmaking_creativity"),
    "spw": ("off_slap_shot_power", "off_wrist_shot_power"), "sac": ("off_wrist_shot_accuracy", "off_finishing", "off_puck_placement"),
    "one": ("off_one_timer",), "iq": ("iqm_hockey_iq", "iqm_game_sense", "pm_decision_making"),
    "dfr": ("def_defensive_reads", "def_gap_control", "def_defensive_awareness"),
    "stk": ("def_stick_checking", "def_interception_skill"), "str": ("phy_strength", "phy_balance"),
    "chk": ("phy_checking", "phy_physicality"), "agg": ("phy_aggression",), "sta": ("phy_stamina", "phy_endurance"),
    "fo": ("def_faceoffs",), "net": ("off_net_front_presence", "off_tip_deflection"), "brd": ("def_board_battles",),
    "blk": ("def_shot_blocking",), "cmp": ("iqm_composure", "iqm_clutch_factor", "st_pressure_handling"),
    "led": ("per_leadership", "st_big_game_performance"), "wrk": ("dev_work_ethic", "def_backchecking_effort"),
    "calm": ("per_emotional_stability", "iqm_discipline"),
}
GOALIE_SKILLS: Dict[str, tuple] = {
    "ref": ("g_reflexes", "g_glove", "g_blocker"), "lat": ("g_lateral_movement", "g_athleticism"), "posn": ("g_positioning",),
    "reb": ("g_rebound_control_g",), "hnd": ("g_stick_handling",), "scr": ("g_screen_tracking",),
}
STYLES_F: Dict[str, tuple] = {
    "sniper": ("sac", "one", "spw"), "playmaker": ("pas", "vis"), "dangler": ("dek", "ctl"), "power": ("str", "net", "chk"),
    "speedster": ("spd", "acc"), "grinder": ("chk", "brd", "wrk"), "two_way": ("dfr", "stk", "iq"),
}
STYLES_D: Dict[str, tuple] = {"mover": ("pas", "vis", "ctl", "spd"), "shutdown": ("dfr", "stk", "str"), "bomber": ("spw", "one")}
# Style shifts the odds of every choice; nobody is locked out of a normal play.
BIAS: Dict[str, Dict[str, float]] = {
    "sniper": {"shoot": 0.30, "pass": -0.14, "carry": 0.02, "deke": 0.05, "dump": -0.05, "hit": -0.2, "net": -0.1, "risk": 0.05},
    "playmaker": {"shoot": -0.25, "pass": 0.20, "carry": 0.02, "deke": 0.05, "dump": -0.10, "hit": -0.2, "net": -0.2, "risk": 0.10},
    "dangler": {"shoot": 0.0, "pass": -0.08, "carry": 0.16, "deke": 0.45, "dump": -0.18, "hit": -0.2, "net": -0.1, "risk": 0.15},
    "power": {"shoot": 0.10, "pass": -0.05, "carry": 0.06, "deke": -0.05, "dump": 0.02, "hit": 0.3, "net": 0.5, "risk": 0.0},
    "speedster": {"shoot": 0.0, "pass": -0.05, "carry": 0.18, "deke": 0.15, "dump": 0.0, "hit": -0.1, "net": 0.0, "risk": 0.05},
    "grinder": {"shoot": 0.0, "pass": -0.04, "carry": -0.10, "deke": -0.25, "dump": 0.20, "hit": 0.5, "net": 0.3, "risk": -0.15},
    "two_way": {"shoot": 0.0, "pass": 0.05, "carry": -0.02, "deke": -0.1, "dump": 0.03, "hit": 0.0, "net": 0.0, "risk": -0.12},
    "mover": {"shoot": 0.0, "pass": 0.10, "carry": 0.12, "deke": 0.05, "dump": -0.12, "hit": -0.2, "net": 0.0, "risk": 0.10},
    "shutdown": {"shoot": -0.1, "pass": 0.0, "carry": -0.12, "deke": -0.3, "dump": 0.12, "hit": 0.3, "net": 0.0, "risk": -0.18},
    "bomber": {"shoot": 0.25, "pass": 0.0, "carry": 0.0, "deke": -0.1, "dump": 0.0, "hit": 0.1, "net": 0.0, "risk": 0.0},
}


def _raw(r: Dict[str, Any], keys: tuple) -> Optional[float]:
    vals = []
    for k in keys:
        try:
            v = float(r[k])
        except (KeyError, TypeError, ValueError):
            continue
        vals.append(v)
    if not vals:
        return None
    return (vals[0] * 2.0 + sum(vals[1:])) / (len(vals) + 1.0)


def _is_goalie(p: Any) -> bool:
    pos = getattr(getattr(p, "identity", None), "position", None) or getattr(p, "position", None)
    return str(getattr(pos, "value", pos) or "").upper().split(".")[-1].startswith("G")


def _league_tables(session: Any, extra: List[Any]) -> Dict[str, List[float]]:
    teams = list((getattr(session, "team_by_id", None) or {}).values())
    skaters, goalies = list(extra), []
    for t in teams:
        for p in (getattr(t, "roster", None) or []):
            (goalies if _is_goalie(p) else skaters).append(p)
    out: Dict[str, List[float]] = {}
    for table, pool in ((SKILLS, [p for p in skaters if not _is_goalie(p)]), (GOALIE_SKILLS, goalies + [p for p in extra if _is_goalie(p)])):
        for sk, keys in table.items():
            out[sk] = sorted(v for v in (_raw(getattr(p, "ratings", None) or {}, keys) for p in pool) if v is not None)
    return out


def _pct(table: List[float], v: Optional[float]) -> float:
    if v is None or len(table) < 2:
        return 0.5
    return (bisect_left(table, v) + bisect_right(table, v)) / (2.0 * len(table))


def _stretch(q: float) -> float:
    """Average players stay close, the top and bottom few per cent stand out."""
    x = 2.0 * q - 1.0
    return 0.5 + 0.5 * (0.55 * x + 0.45 * x * x * x)


class Skills:
    """pid -> {skill: 0..1, style, star, bias, hand}."""

    def __init__(self, loop: Any) -> None:
        self.loop = loop
        self._t: Dict[str, Dict[str, Any]] = {}
        self._tables: Optional[Dict[str, List[float]]] = None
        self._objs: Dict[str, Any] = {}
        self.conf: Dict[str, float] = {}      # tonight's confidence, -1..1

    def _find(self, pid: str) -> Any:
        if not self._objs:
            cap = getattr(self.loop, "_cap", None)
            ctx = getattr(cap, "ctx", None) or {}
            pool = [p for s in ("home", "away") for k in ("dressed", "gl") for p in (ctx.get(f"{s}_{k}") or [])]
            pool += [ctx.get("home_starter"), ctx.get("away_starter")]
            self._objs = {str(getattr(p, "id", "") or ""): p for p in pool if p is not None}
        return self._objs.get(pid) or self._objs.get(pid.replace("PLAYER_", ""))

    def get(self, pid: str) -> Dict[str, Any]:
        t = self._t.get(pid)
        if t is None:
            t = self._t[pid] = self._build(pid)
        return t

    def _build(self, pid: str) -> Dict[str, Any]:
        p = self._find(pid)
        if self._tables is None:
            self._tables = _league_tables(getattr(self.loop, "session", None), list(self._objs.values()))
        rng = random.Random(zlib.crc32(f"sk|{pid}".encode()))
        r = getattr(p, "ratings", None) or {}
        goalie = self.loop.book.pos(pid) == "G"
        q: Dict[str, float] = {}
        for sk, keys in (GOALIE_SKILLS if goalie else SKILLS).items():
            v = _raw(r, keys)
            q[sk] = _pct(self._tables.get(sk) or [], v) if v is not None else 0.5 + rng.uniform(-0.15, 0.15)
        t: Dict[str, Any] = {k: round(_stretch(v), 4) for k, v in q.items()}
        shoots = str(getattr(getattr(getattr(p, "identity", None), "shoots", None), "value", None) or getattr(p, "shoots", "L"))
        t["hand"] = "R" if shoots.upper().endswith("R") else "L"
        if goalie:
            t.update(style="goalie", star=0.0, bias=BIAS["two_way"], build="big")
            return t
        isd = self.loop.book.pos(pid) == "D"
        mean = sum(q.values()) / len(q)
        table = STYLES_D if isd else STYLES_F
        t["style"] = max(table, key=lambda s: sum(q[k] for k in table[s]) / len(table[s]) - mean + rng.uniform(0.0, 0.04))
        t["bias"] = BIAS[t["style"]]
        comp = (q["ctl"] + q["dek"] + q["vis"] + q["sac"] + q["iq"] + q["spd"]) / 6.0 if not isd else (q["ctl"] + q["vis"] + q["iq"] + q["dfr"] + q["spd"]) / 5.0
        t["star"] = 1.0 if comp >= 0.86 else 0.0
        t["elite_hands"] = q["dek"] >= 0.96
        kg = getattr(getattr(p, "identity", None), "weight_kg", None)
        try:
            t["build"] = "big" if float(kg) >= 96 else ("small" if float(kg) <= 84 else "mid")
        except (TypeError, ValueError):
            t["build"] = "big" if q["str"] > 0.8 else ("small" if q["str"] < 0.25 else "mid")
        # personal numbers used by the physics
        t["vtop"] = 28.4 + 5.6 * t["spd"] + (1.6 * max(0.0, q["spd"] - 0.9) / 0.1)     # 19.4 to 24.3 mph
        t["a0"] = 17.5 + 6.0 * t["acc"]
        t["turn"] = 17.0 + 5.5 * t["agi"]
        t["notice"] = 0.60 - 0.45 * t["iq"]
        t["habit_v"] = rng.choice((-1.0, 1.0))       # the side he likes to attack from
        t["phase"] = rng.uniform(0.0, 6.283)
        return t

    # ── mood
    def confidence(self, pid: str) -> float:
        return self.conf.get(pid, 0.0)

    def feel(self, pid: Optional[str], d: float) -> None:
        if pid:
            self.conf[pid] = max(-1.0, min(1.0, self.conf.get(pid, 0.0) + d))

    def fade(self, dt: float) -> None:
        k = 0.5 ** (dt / 420.0)
        for p in list(self.conf):
            self.conf[p] *= k


def team_urgency(diff: int, gc: float, playoff: bool, ot: bool) -> float:
    """0 = relaxed, 1 = desperate. Built from score and time left; a lead late pulls it below the normal 0.35."""
    if ot:
        return 0.6
    left = max(0.0, 3600.0 - gc)
    u = 0.35 + (0.08 if playoff else 0.0)
    if diff < 0:
        late = max(0.0, min(1.0, (1500.0 - left) / 1380.0))
        depth = {1: 1.0, 2: 0.95, 3: 0.7}.get(-diff, 0.45)
        u += 0.08 + 0.57 * late * depth
    elif diff > 0:
        u -= 0.05 * min(3, diff) + (0.10 if left < 900.0 and diff >= 1 else 0.0)
        if diff == 1 and left < 180.0:
            u += 0.25                                     # protecting a one-goal lead is not relaxed at all
    elif left < 120.0:
        u += 0.10
    return max(0.05, min(1.0, u))
