"""The hockey itself: ten skaters who read the play, a real puck, and a quiet director.

The engine has already decided every shot, goal and penalty. This module plays the hockey in between:

* Everyone has a job every fifth of a second (first man on the puck, support, cover a man, hold the point...),
  taken from the play library and from what the other nine are doing, and skates to it with real momentum.
* The man with the puck looks at his options (carry, pass, dump, fake, deke) and picks by value, skill, style and mood.
* Passes, bounces, races, stick checks, hits and battles along the wall are played out physically.
* The director never moves a player or the puck. When a scheduled shot is near it tilts the odds of contests toward
  the team that is due, sets up a play that suits the chance, and lets the shot go when the look is there; the shot
  time may slide by a few seconds so nobody has to stand and wait.
"""
from __future__ import annotations

import logging
import math
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

try:
    from services import live_moves as MV
    from services import live_plays as LP
    from services import live_refs as REFS
    from services.live_motion import (ANCHOR_TYPES, BENCH_DOOR, BLUE, BOX_DOOR, BOX_SEAT, DEAD_KINDS, DOT_V, NET_X, NZ_DOT_U, SHOT_LIFT, SHOT_V,
                                      SIDES, TERMINAL_PT, ZONE_DOT_U, MotionV2, _dead, _seg, assign_roles, bench_spot, clampxy, opp)
    from services.live_physics import keep_out, seg_dist, steer, step_puck, through_net, turn_to, wall
    from services.live_skills import BIAS, Skills, team_urgency
except ImportError:  # pragma: no cover - run from the services folder
    import live_moves as MV
    import live_plays as LP
    import live_refs as REFS
    from live_motion import (ANCHOR_TYPES, BENCH_DOOR, BLUE, BOX_DOOR, BOX_SEAT, DEAD_KINDS, DOT_V, NET_X, NZ_DOT_U, SHOT_LIFT, SHOT_V,
                             SIDES, TERMINAL_PT, ZONE_DOT_U, MotionV2, _dead, _seg, assign_roles, bench_spot, clampxy, opp)
    from live_physics import keep_out, seg_dist, steer, step_puck, through_net, turn_to, wall
    from live_skills import BIAS, Skills, team_urgency

logger = logging.getLogger(__name__)

TICK, FRAME = 0.05, 0.1
P_STRIDE, P_GLIDE, P_BACK, P_STOP, P_SHOOT, P_PASS, P_BATTLE, P_FALL, P_CELLY, P_POKE, P_FACEOFF = range(11)
G_READY, G_SLIDE, G_BUTTERFLY, G_GLOVE, G_COVER = 20, 21, 22, 23, 24
SLIDE, EARLY = 32.0, 20.0   # a scheduled shot may come this much later, or this much earlier when a good look opens up
def u_of(hk: Any, T: str) -> float:
    """How far up the ice the puck is, seen from T."""
    return hk.rel(T, *hk.puck)[0]


REGION = {"slot": (62.0, 80.0, 0.0, 14.0), "high_danger": (75.0, 84.0, 0.0, 9.0), "rebound": (74.0, 85.0, 0.0, 10.0), "breakaway": (68.0, 83.0, 0.0, 10.0),
          "point": (28.0, 46.0, 0.0, 34.0), "hash": (52.0, 72.0, 8.0, 27.0), "dot": (60.0, 76.0, 15.0, 28.0), "perimeter": (46.0, 80.0, 16.0, 36.0)}


SAID = ("abuse_official", "unsportsmanlike")
OFF_PUCK = ("interference", "delay", "delay_of_game", "delay_game", "too_many_men")      # the only ones that are not on the man with the puck
SAVERS = ("tripping", "hooking", "holding", "slashing")      # what a beaten man does to stop a goal
DOWN = ("kneeing", "charging", "tripping", "high_sticking", "boarding", "cross_checking", "interference")
SHOT_POSE = {"slap": MV.SLAP, "one_timer": MV.ONE_T, "snap": MV.SNAP, "wrist": P_SHOOT, "backhand": MV.BACKHAND, "tip": MV.TIP, "between_legs": MV.BETWEEN, "deke": MV.DEKE_ACROSS}


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def clamp(x: float, a: float, b: float) -> float:
    return a if x < a else (b if x > b else x)


def danger(u: float, v: float) -> float:
    """How good it is to have the puck here (attacking +u)."""
    if u > BLUE:
        return 0.05 + 0.25 * math.exp(-((86.0 - u) ** 2 + 1.5 * v * v) / 700.0) - (0.04 if u > 90 else 0.0)
    return 0.012 + 0.00055 * (u + 60.0)


def shot_xg(u: float, v: float, near: float = 6.0, lane: float = 5.0, one: bool = False, alone: bool = False, screen: bool = False) -> float:
    """Expected goals of an unblocked shot from here (attacking +u): distance, angle, room, what the goalie sees."""
    if u >= NET_X - 0.5:
        return 0.012                                           # from behind the goal line there is nothing to hit
    d = math.hypot(NET_X - u, v)
    if alone:
        return clamp(0.36 - 0.0045 * max(0.0, d - 12.0), 0.10, 0.36)      # nobody but the goalie: the best chance there is
    face = (NET_X - u) / max(1.0, d)                           # 1 straight on, 0 from the goal line
    x = (0.012 + 0.20 * math.exp(-max(0.0, d - 7.0) / 17.0)) * (0.35 + 0.65 * face)
    x *= 1.0 + 0.045 * clamp(near - 5.0, -5.0, 9.0)
    x *= (1.35 if one else 1.0) * (1.6 if screen and d > 30.0 else 1.0)
    return x * clamp((lane - 0.6) / 2.4, 0.15, 1.0)


def near_far(hk: Any, T: str, own: str) -> bool:
    return hk.near(opp(T), *hk.mt.pos[own][:2])[0] > 5.0 and hk.shooting_lane(T) > 3.0


FINISH = 0.065       # how often a man skating at the passer finishes his check


class Hockey:
    def __init__(self, mt: "MotionV3") -> None:
        self.mt = mt
        self.seg: Optional[Dict[str, Any]] = None
        self.puck, self.pv, self.pz = [0.0, 0.0], [0.0, 0.0], 0.0
        self.gc = 0.0
        self.pt = 0.0
        self.owner: Optional[str] = None
        self.mode, self.side = "loose", None
        self.pass_: Optional[Dict[str, Any]] = None
        self.loose_info: Dict[str, Any] = {}
        self.last_touch: Optional[str] = None
        self.changing: Optional[str] = None
        self.moves: List[Dict[str, Any]] = []
        self._bwait: Dict[Any, float] = {}
        self.crew = REFS.Crew(mt.loop.lg.seed)               # tonight's two referees
        self.later: List[Tuple[float, str, int, float]] = []      # a move that follows another: down, then up again
        self.shield: Optional[str] = None
        self.rng = random.Random(1)
        self.done, self.release, self.reset_req = False, None, None
        self.offender: Optional[str] = None                    # whose icing or offside the whistle is for
        self.arm: Optional[str] = None                      # the side with a call coming against it
        self.after: Optional[Tuple[str, str]] = None        # (guilty man, the man he is about to foul)
        self.one_t = -99.0                                  # when somebody last hit one first time
        self._sx_: Optional[str] = None                     # who had it last
        self.keep: Dict[str, int] = {"home": 0, "away": 0}  # passes in a row in their end
        self.pin: Dict[str, int] = {"home": 0, "away": 0}   # how long they were hemmed in before they won it back
        self.fin: Optional[Dict[str, Any]] = None
        self.job: Dict[str, Tuple[float, float, float, str]] = {}   # pid -> (x, y, share of top speed, how)
        self.jv: Dict[str, Tuple[float, float]] = {}         # pid -> how fast his spot is moving (rink feet a second)
        self.mark: Dict[str, str] = {}
        self.spot: Dict[str, Tuple[int, float]] = {}
        self.cool: Dict[str, float] = {}
        self.slow: Dict[str, float] = {}
        self.curl_t = -99.0
        self.fk: Optional[Dict[str, Any]] = None      # the move he is making right now
        self.no_hit: Dict[str, float] = {}
        self.tried: set = set()
        self.battle: Optional[Dict[str, Any]] = None
        self.strong = {"home": 1.0, "away": 1.0}
        self.play_: Dict[str, Tuple[str, float]] = {}
        self.brk: Dict[str, Tuple[str, float]] = {}
        self.hunt: Tuple[Optional[str], float] = (None, -99.0)      # who threw it in, and until when two men go after it
        self.team: Dict[str, Dict[str, Any]] = {"home": {}, "away": {}}
        self.held = 0.0
        self.think = 0.0
        self.aim: Optional[Tuple[float, float]] = None
        self.poss_t = 0.0
        self.jug = self.bring = -1.0                          # a puck that will not lie flat; being pulled to the forehand
        self.last_passer: Optional[str] = None
        self.alone_t: Optional[Tuple[str, float]] = None       # since when he has had nobody but the goalie in front of him
        self.trail: List[str] = []                            # who has had it since his side won it back, latest last
        self.st = {k: 0 for k in ("pass", "done", "pick", "touch", "hold", "hit", "poke", "battle", "deke", "beat", "dump", "entry", "forced", "release", "slid",
                                  "faceoff", "offside", "icing", "freeze", "out", "trick", "fumble")}
        self.clock = {"carry": 0.0, "pass": 0.0, "loose": 0.0}
        self._t_sync = self._t_shape = self._t_team = -1.0
        self.wall_t: Dict[str, float] = {}
        self.shadow: Dict[str, float] = {}        # how long a checker has been alongside the carrier
        self.gg: Optional[Dict[str, Any]] = None             # a give-and-go that is on
        self.pp_job: Dict[str, Any] = {}                     # who owns which power-play spot
        self.used: Dict[str, int] = {}                       # trick plays tried tonight, by name
        self.window = (0.0, 0.0)
        self.entry_t = -99.0
        self.rush: Optional[Dict[str, Any]] = None           # who is up ice and who is back, while a rush is on
        self.stage: Optional[str] = None                     # how the next chance is meant to open up
        self.solo: Optional[Dict[str, Any]] = None             # a man being sent in alone
        self.caught: Dict[str, float] = {}                   # men who are a step behind the play until this time
        self.flag: Optional[Dict[str, Any]] = None           # a linesman's arm is up: {k: offside | icing, s: side, t}
        self.one = False                                     # he was wound up before the pass got there
        self.missed: Optional[Dict[str, Any]] = None         # what the officials did not see
        self._bank: Tuple[int, Dict[str, List[Dict[str, Any]]]] = (-1, {})
        self.dry = False
        self.cut: Dict[str, Tuple[float, float, float]] = {}      # where each forward is cutting to, and until when
        self.look_t = -99.0                                  # the last shot nobody had to wait for
        self.way: Dict[str, Tuple[str, float]] = {}          # how this team means to get into the zone, and when it decided
        self._side: Dict[str, float] = {}                    # when they last slid it sideways at the line
        self._sl: Tuple[Optional[str], float] = (None, 0.0)  # who has it in front of the net, and since when
        self.book = LP.Runner(self)                          # the drawn plays, and who is in one

    # ── set-up
    def begin(self, seg: Dict[str, Any], state: Dict[str, Any], pt0: float) -> None:
        self.seg, self.gc, self.pt = seg, float(seg["g0"]), pt0
        p = state.get("puck") or (0.0, 0.0)
        self.puck, self.pv, self.pz = [float(p[0]), float(p[1])], [float(z) for z in (state.get("pv") or (0.0, 0.0))], 0.0
        self.done, self.release, self.reset_req, self.offender, self.fin, self.battle, self.changing = False, None, None, None, None, None, None
        self.arm, self.after, self.flag = None, None, None
        self._inz: Dict[str, Optional[bool]] = {}            # is the puck in their end, for each side
        self._off: Dict[str, float] = {}                     # sides with a man in ahead of the puck, and since when
        car = state.get("car")
        self.pass_, self.moves = None, []
        self.loose_info = {"to": state.get("to"), "src": state.get("src") or "start"}
        if state.get("for"):
            self.loose_info["for"] = state["for"]
        self.stage = self.pick_stage(seg.get("B") or {})
        self.missed = None
        self.rush = None
        self.draw_t = self.gc if state.get("src") == "draw" else -99.0
        B = seg.get("B") or {}
        self.rng = random.Random(zlib.crc32(f"{self.mt.loop.lg.seed}|hk|{B.get('key')}|{round(self.gc, 1)}".encode()))
        self.owner, self.mode, self.side = None, "loose", None
        self._t_sync = self._t_shape = self._t_team = -1.0
        self.window = self.mt.window(B, self.gc) if B else (self.gc, self.gc + 1e9)
        if state.get("src") == "draw" and state.get("wpid"):
            self.last_touch = state["wpid"]                   # he won it, so his side is on the puck first
            self.loose_info["until"] = pt0 + 3.0
            tie_ = math.hypot(*self.pv) < 10.0
            lost_ = self.sideof(state.get("lpid"))
            if lost_ in SIDES and self.rel(lost_, *self.puck)[0] > 40.0:
                self.hunt = (lost_, pt0 + 5.0)
            self.mt._pt_now = pt0
            for c, w_ in ((state["wpid"], True), (state.get("lpid"), False)):
                if c in self.mt.pos:
                    self.mt.pose(c, MV.DRAW_TIE if tie_ or not w_ else MV.DRAW_WIN, 0.6)
            if math.hypot(*self.pv) > 14.0:
                for c in (state["wpid"], state.get("lpid")):
                    if c:
                        self.cool[c] = pt0 + 0.9
        if state.get("call") and state.get("to") in SIDES:   # a set play off the draw
            self.play_[state["to"]] = (state["call"], self.gc)
        if car and car in self.mt.pos:
            self.gain(car, "start")

    def rel(self, side: str, x: float, y: float) -> Tuple[float, float]:
        d = self.mt.dir(side, self.gc)
        return x * d, y * d

    def ab(self, side: str, u: float, v: float) -> Tuple[float, float]:
        d = self.mt.dir(side, self.gc)
        return u * d, v * d

    def sk(self, pid: Optional[str]) -> Dict[str, Any]:
        return self.mt.skills.get(pid) if pid else {}

    def ice(self, side: str) -> List[str]:
        w = self.mt.waiting
        return [p for p in self.mt.onice.get(side) or [] if p in self.mt.pos and p not in w and p not in self.mt.boxed]

    def sideof(self, pid: Optional[str]) -> Optional[str]:
        return self.mt.loop.book.side.get(pid) if pid else None

    @property
    def B(self) -> Optional[Dict[str, Any]]:
        return (self.seg or {}).get("B")

    def due(self) -> Tuple[Optional[str], Optional[str]]:
        B = self.B
        if B is None or B.get("type") not in ("attempt", "goal"):
            return None, None
        a = B.get("att") or {}
        return (a.get("side") if a.get("side") in SIDES else None), a.get("shooter_id")

    def left(self) -> float:
        return float(self.B["t"]) - self.gc if self.B is not None else 1e9

    # ── the director: odds, never bodies
    def helpers(self) -> List[str]:
        """The men the goal sheet credits with an assist, in the order they still have to touch the puck. Empty when it can go in:
        the last man before the scorer is the first assist, the man before him the second."""
        a = (self.B or {}).get("att") or {}
        S, X = a.get("shooter_id"), a.get("side")
        if a.get("outcome") != "GOAL" or X not in SIDES:
            return []
        ids = [p for p in (a.get("assist_ids") or [])[:2] if p != S and p in self.mt.pos and p in self.ice(X)]
        if not ids:
            return []
        full = ids[::-1]
        if self.side != X and not (self.trail and self.sideof(self.trail[-1]) == X and self.mode == "loose"):
            return full
        tr = [p for p in self.trail if p != S]
        own = self.owner or (self.trail[-1] if self.trail else None)
        if tr and tr[-1] == ids[0] and (len(ids) < 2 or tr[-2:-1] == [ids[1]]):
            return []
        if len(ids) > 1 and tr and tr[-1] == ids[1] and own == ids[1]:
            return [ids[0]]
        return full

    def absent(self) -> bool:
        """An assist man of the goal to come is still on the bench: it has to wait for him, as long as it was not due yet."""
        B = self.B or {}
        a = B.get("att") or {}
        X = a.get("side")
        if a.get("outcome") != "GOAL" or X not in SIDES or self.gc > float(B.get("t_eng", B.get("t") or 0.0)) - 0.4:
            return False
        return any(p != a.get("shooter_id") and p not in self.ice(X) for p in (a.get("assist_ids") or [])[:2])

    def need(self, X: str) -> float:
        """Seconds X needs from here to a good shot."""
        pu = self.rel(X, *self.puck)[0]
        go = 2.4 + max(0.0, 56.0 - pu) / 15.0 + 2.2 * len(self.helpers())
        return go if self.side == X and self.mode != "loose" else go + 2.8

    def pick_stage(self, B: Dict[str, Any]) -> Optional[str]:
        """How a chance off the rush opens up. The best chances of the night should look like it: clean breakaways and two on
        ones mostly belong to the shots that are worth the most."""
        a = B.get("att") or {}
        if B.get("type") not in ("attempt", "goal") or a.get("strength_engine") not in (None, "EV", "ev", "5v5") or a.get("empty_net"):
            return None
        r = random.Random(zlib.crc32(f"{self.mt.loop.lg.seed}|stage|{B.get('key')}".encode())).random()
        raw = str(a.get("chance_raw") or "").upper()
        goal, near = a.get("outcome") == "GOAL", a.get("chance") not in ("point", "perimeter")
        xg = float(a.get("xg") or 0.0)
        if xg >= 0.09 and near and len(a.get("assist_ids") or []) < 2 and r < (0.42 if a.get("outcome") == "SAVED" else 0.34 if goal else 0.10):
            return "solo"
        if xg >= 0.075 and near and r < 0.60:
            return "two"
        if xg < 0.045 and not goal:
            return None                                        # a chance worth that little was never a rush on the goalie
        if goal and near and len(a.get("assist_ids") or []) < 2 and r < 0.30:
            return "solo"
        if goal and near and r < 0.62:
            return "two"
        if "RUSH" in raw and a.get("outcome") != "BLOCKED":
            return "solo" if r < 0.30 else ("two" if r < 0.68 else None)
        return None

    def open_ice(self, s: str) -> None:
        """The puck turns over and somebody on the other side is caught a step up ice."""
        X, S = self.due()
        if self.stage in (None, "solo") or X != s or not 2.5 < self.left() < 15.0 or len(self.ice(s)) != 5:
            return
        pu = self.rel(s, *self.puck)[0]
        if not -70.0 < pu < 12.0:
            return
        back = sorted(self.ice(opp(s)), key=lambda q: -self.rel(s, *self.mt.pos[q][:2])[0])
        keep = 0 if self.stage == "solo" else 1
        for q in back[keep:]:
            self.caught[q] = self.pt + 3.6
        self.stage = None

    def alone(self, T: str, pid: str) -> bool:
        """Nobody but the goalie is in front of him."""
        if pid not in self.mt.pos or self.open_net(T):
            return False
        a, b = self.rel(T, *self.mt.pos[pid][:2])
        if a < 6.0 or a > 86.0 or abs(b) > 36.0 or a > BLUE and self.flag is not None:
            return False
        return not any(x > a + 1.0 or x > a - 3.0 and abs(y - b) < 6.0 for q in self.ice(opp(T)) for x, y in [self.rel(T, *self.mt.pos[q][:2])])

    def break_free(self, own: str, T: str, pt: float) -> bool:
        """One man gets behind all of them: he leaves early, the long pass finds him, and nobody catches him."""
        X, S = self.due()
        z = self.solo
        if z is None:
            if self.stage != "solo" or X != T or S not in self.ice(T) or not 3.4 < self.left() < 11.0 or len(self.ice(T)) != 5 or len(self.ice(opp(T))) != 5:
                return False
            u = self.rel(T, *self.puck)[0]
            if self.helpers() or self.absent():
                return False                                   # the pass that springs him comes from the man who gets the assist
            su, sv = self.rel(T, *self.mt.pos[S][:2])
            if not -80.0 < u < 14.0 or self.isd(S) and su < u + 5.0 or su > BLUE:
                return False
            z = self.solo = {"T": T, "S": S, "t": pt, "v": 9.0 if sv >= 0 else -9.0}
            self.stage = None
            self.st["solo"] = self.st.get("solo", 0) + 1
            for q in self.ice(opp(T)):
                self.caught[q] = pt + 7.0
        if z["T"] != T or z["S"] not in self.mt.pos or pt - z["t"] > 9.0:
            self.solo = None
            return False
        S = z["S"]
        if own == S:                                           # his: straight at the net
            if "got" not in z:
                z["got"] = pt
                self.fin = {**self.fin, "chain": []} if self.fin is not None else None
                self.mt.fx.append(["alone", S])
                if self.mt._hints is not None:
                    self.mt.hint("alone", pt, self.gc, T, S, None, tuple(self.puck), tuple(self.puck))
            return False
        a, b = self.rel(T, *self.mt.pos[S][:2])
        behind = sum(1 for q in self.ice(opp(T)) if self.rel(T, *self.mt.pos[q][:2])[0] > a + 2.0)
        lane = self.lane_clear(T, *self.mt.pos[S][:2])
        u = self.rel(T, *self.puck)[0]
        if behind == 0 and lane > 1.6 and a > u + 8.0 and pt - self.held > 0.2 or pt - z["t"] > 2.6 and behind <= 1 and lane > 1.6:
            self.send(own, S, lane, True)
            return True
        return pt - z["t"] < 2.6                               # he waits for him to get there

    def rush_due(self) -> bool:
        return self.stage is not None

    def tilt(self, side: str) -> float:
        """Log-odds added to `side` in a contest."""
        B = self.B
        if B is None:
            return 0.0
        X, _s = self.due()
        R = self.left()
        if X is None:
            if B.get("type") == "penalty" and R < 14.0:
                X = opp((B.get("pen") or {}).get("side") or "home")
                k = 3.2 if self.arm is not None or self.last_man() else 2.2
                return k if side == X else -k
            m = self.team[side].get("mom", 0.0)
            return 0.35 * m + self.extra(side) + self.stand(side)
        N = self.need(X)
        if self.rush_due() and R > N + 3.0 and self.rel(X, *self.puck)[0] > 5.0:
            b = -1.6                       # the engine wants a rush: the puck has to come out of there first
        else:
            b = 3.4 * clamp((N + (10.5 if self.side != X else 7.0) - R) / 4.0, 0.0, 1.0)
        return (b if side == X else -b) + 0.35 * self.team[side].get("mom", 0.0) + self.extra(side) + self.stand(side)

    def stand(self, side: str) -> float:
        """Coming in alone or with numbers and nothing on: the men back break it up."""
        T = self.side
        if T is None or self.mode == "loose" or self.look_on(T) or len(self.ice(T)) != len(self.ice(opp(T))):
            return 0.0
        u, v = self.rel(T, *self.puck)
        k = 1.4 if self.odd(T) and u > 10.0 or u > 56.0 and abs(v) < 18.0 else 0.0
        if not self.odd(T) and -12.0 < u < 62.0:          # one man into a set defence: he does not come out of it with the puck
            k = max(k, {0: 0.0, 1: 0.2, 2: 0.9}.get(self.wall_of(T, u, v), 1.5) * (1.0 if u < BLUE + 14.0 or abs(v) < 22.0 else 0.35))
            if u > BLUE + 4.0 and abs(v) < 22.0 and self.gc - self.entry_t < 5.0 and self.wall_of(T, u, v) >= 1:
                k = max(k, 1.6)                            # and he does not stroll into the slot off the rush
        return -k if side == T else k

    def wall_of(self, T: str, u: float, v: float, far: float = 32.0, wide: float = 26.0) -> int:
        """How many of them are set between the puck and where he wants to go."""
        n = 0
        for q in self.ice(opp(T)):
            if q in self.mt.pos and self.cool.get(q, 0.0) < self.pt + 0.5:
                a, b = self.rel(T, *self.mt.pos[q][:2])
                n += 1.0 < a - u < far and abs(b - 0.85 * v) < wide
        return n

    def level(self, T: str, own: str, u: float) -> int:
        """Mates close enough to help him: level with the puck or just behind it, and moving."""
        return sum(1 for z in self.ice(T) if z != own and z in self.mt.pos and self.rel(T, *self.mt.pos[z][:2])[0] > u - 13.0)

    def nurse(self, T: Optional[str]) -> bool:
        """The puck is worth more than a chance: a man down, or a lead to protect late."""
        if T not in SIDES:
            return False
        return self.short(T) or self.gc > 3000.0 and self.gc < 3600.0 and self.team[T].get("diff", 0) > 0

    def extra(self, side: str) -> float:
        """A man up (or three on three, where nobody forces anything) the puck is easier to keep."""
        if self.side is None:
            return 0.0
        n, m = len(self.ice(self.side)), len(self.ice(opp(self.side)))
        k = 2.3 if n > m else (0.8 if n == m == 3 else 0.0)
        return k if side == self.side else -k

    def read_teams(self) -> None:
        lp = self.mt.loop
        sc = {"home": int(lp.lg.score_home), "away": int(lp.lg.score_away)}
        mom = float(getattr(lp.momentum, "value", 0.0) or 0.0)
        for s in SIDES:
            diff = sc[s] - sc[opp(s)]
            urg = team_urgency(diff, self.gc, bool(lp.lg.is_playoff), self.gc >= 3600.0)
            tac = self.mt.tactics(s, diff)
            m = mom if s == "home" else -mom
            fc = str(tac.get("forecheck") or "balanced")
            if urg > 0.72:
                fc = "aggressive"
            elif diff > 0 and self.gc > 3000.0 and fc != "aggressive":
                fc = "passive"
            self.team[s] = {"diff": diff, "urg": urg, "tac": tac, "mom": m, "fc": fc, "dz": str(tac.get("defense") or "balanced"),
                            "pep": 1.0 + 0.06 * (urg - 0.35) + 0.03 * m, "n": len(self.ice(s))}

    # ── one tick
    def tick(self, pt: float, dt: float, live: bool = True) -> None:
        self.pt = pt
        mt = self.mt
        if self.owner is not None and self.owner not in mt.pos:      # he has just stepped off with it
            self.drop(None, "change")
        if live:
            self.gc += dt
            self.clock[self.mode] += dt
        mt._pt_now = pt
        if pt >= self._t_sync:
            self._t_sync = pt + 0.2
            if live:
                mt._sync(self.gc, {"k": "carry", "live": True, "side": self.side, "delayed": (self.seg or {}).get("delayed")}, False)
                self.check_owner()
            mt.traffic(pt, self.gc, False)
        if pt >= self._t_team:
            self._t_team = pt + 1.5
            self.read_teams()
        if pt >= self._t_shape:
            self._t_shape = pt + 0.2
            self.shape()
        if live and self.mode == "carry" and self.battle is None:
            self.carrier(pt)
            if self.done:
                return
        if live:
            self.foul(pt)
            self.touch_up()
        self.move(dt)
        if live:
            self.puck_step(pt, dt)
            self.contests(pt, dt)
            self.rules(pt)
            self.watch(pt)
        for z in [z for z in self.later if pt >= z[0]]:
            self.later.remove(z)
            if z[1] in mt.pos:
                mt.pose(z[1], z[2], z[3])
        mt._goalies(self.gc, (self.puck[0], self.puck[1]), dt, self.seg or {})

    def infraction(self, kind: str, q: str, own: str) -> bool:
        """q does something to ``own`` that is against the rules, and there is no whistle. True when it happened."""
        S = self.sideof(q)
        B = self.B or {}
        if S not in SIDES or q not in self.mt.pos or own not in self.mt.pos:
            return False
        act = self.crew.happens(kind, self.gc, B.get("type") == "penalty" or self.left() < 6.0 or self.arm is not None or self.flag is not None)
        if act is None:
            return False
        sq, so = self.mt.pos[q], self.mt.pos[own]
        e = 1.0 if self.puck[0] > 0 else -1.0
        wall_ = 1.0 if self.puck[1] < 0 else -1.0
        refs = ((e * 92.0, wall_ * 32.0), (e * 22.0 + (self.puck[0] - e * 40.0) * 0.25, -wall_ * 38.0))      # one deep, one trailing
        far, eye = min((math.hypot(r[0] - so[0], r[1] - so[1]), r) for r in refs)
        thick = sum(1 for s in SIDES for p in self.ice(s) if p not in (q, own) and seg_dist(eye[0], eye[1], so[0], so[1], *self.mt.pos[p][:2])[0] < 2.6)
        lg = self.mt.loop.lg
        why = self.crew.ruling(kind, act, S, self.gc, int(lg.score_home) - int(lg.score_away), far, thick)
        self.st["ref_miss"] = self.st.get("ref_miss", 0) + 1
        self.act_out(q, own, act)
        self.mt.fx.append(["nocall", q, own, act, why])
        self.mt.fx.append(["yell", opp(S)])
        self.later.append((self.pt + (1.9 if act in ("tripping", "boarding", "interference", "high_sticking") else 0.8), own, MV.COMPLAIN, 1.1))
        self.mt._events.append({"type": "ref_error", "t": self.gc, "pt": round(self.pt + 0.5, 2),
                                "meta": {"side": opp(S), "kind": "no_call", "player_id": q, "victim_id": own, "infraction": act, "why": why, "why_text": REFS.WHY[why]}})
        if self.owner == own and act in ("tripping", "boarding", "interference", "cross_checking"):
            self.last_touch = q
            self.drop(None, "poke", (0.6 * so[2] + self.rng.uniform(-8.0, 8.0), 0.6 * so[3] + self.rng.uniform(-8.0, 8.0)))
        return True

    def act_out(self, by: str, v: str, act: str) -> None:
        """What it looks like: one man does it, the other feels it, and gets up again."""
        st, me = self.mt.pos[v], self.mt.pos[by]
        a = self.mt.agent(by)
        a["face"] = math.atan2(st[1] - me[1], st[0] - me[0])
        down = act in DOWN
        self.mt.pose(by, MV.FOUL.get(act, P_POKE), 0.75)
        self.mt.pose(v, MV.HURT.get(act, P_BATTLE), 1.25 if down else 0.7)
        self.mt.agent(v)["down"] = self.pt + (1.7 if down else 0.5)
        if down:
            self.later.append((self.pt + 1.25, v, MV.GET_UP, 0.5))
        st[2], st[3] = st[2] * 0.45, st[3] * 0.45

    def bad_blood(self, B: Dict[str, Any], pen: Dict[str, Any], pt: float) -> None:
        """What a fight starts with. A dirty hit: one of them runs the other. Staged: they find each other and talk about it."""
        plan = B.get("_plan") or B.setdefault("_plan", self.mt.fight_plan(pen))
        h, a = pen.get("player_id"), pen.get("rival_id")
        if h not in self.mt.pos or a not in self.mt.pos or h not in self.ice("home") or a not in self.ice("away"):
            return
        by, v = (h, a) if plan["dirty_by"] == "home" else (a, h)
        if by == self.owner:
            by, v = v, by
        self.after = (by, v)
        me, him = self.mt.pos[by], self.mt.pos[v]
        d = math.hypot(me[0] - him[0], me[1] - him[1])
        if plan["style"] != "dirty" or B.get("_ran") or not (d < 6.5 or self.left() < 0.35 and d < 12.0):
            return
        B["_ran"] = True
        self.after = None
        self.act_out(by, v, "boarding" if wall(him[0], him[1], 7.0) is not None else "cross_checking")
        self.mt.fx.append(["bighit", by, v])
        self.mt._events.append({"type": "fight_beat", "t": self.gc, "pt": round(pt, 2), "meta": {"kind": "dirty", "side": self.sideof(by), "player_id": by, "victim_id": v}})
        if self.owner == v:
            self.last_touch = by
            self.drop(None, "poke", (0.5 * him[2], 0.5 * him[3]))

    def foul(self, pt: float) -> None:
        """The penalty happens on the ice before it is called: the guilty man goes at the nearest opponent, does it, and the
        referee's arm goes up."""
        B = self.B
        pen = (B or {}).get("pen") or {}
        by = pen.get("player_id")
        if B is not None and pen.get("rival_id") and self.left() < 5.0:
            self.bad_blood(B, pen, pt)
            return
        if B is None or B.get("type") != "penalty" or pen.get("rival_id") or self.arm is not None or self.left() > 14.0:
            return
        S = pen.get("side")
        if pen.get("bench") and pen.get("infraction") != "too_many_men" or pen.get("infraction") in SAID:
            return                                         # words, not deeds: the whistle is the first anybody sees of it
        if (S in SIDES and by is not None and by == self.owner and self.mode == "carry" and self.left() < 0.45 and pen.get("mins") == 2
                and self.rel(S, *self.puck)[0] < -25.0 and pen.get("infraction") not in ("embellishment",)):
            pen["infraction"] = "puck_over_glass"          # he is under pressure in his own end and puts it over the glass
            self.crew.calls.append(S)
            self.arm, self.after = S, None
            self.mt.pose(by, MV.SAUCER, 0.5)
            return
        if pen.get("infraction") == "embellishment" and by in self.mt.pos and self.left() < 0.9:
            self.mt.pose(by, MV.TRIPPED, 1.2)              # nobody touched him
            self.mt.agent(by)["down"] = pt + 1.4
            self.later.append((pt + 1.25, by, MV.GET_UP, 0.5))
            self.mt.fx.append(["foul", by, None, "embellishment", 0, self.owner])
            self.crew.calls.append(S)
            self.arm, self.after = S, None
            return
        if pen.get("infraction") == "embellishment":
            return
        if pen.get("infraction") == "too_many_men" and S in SIDES:
            self.sixth_man(B, S, by, pt)
            return
        if S not in SIDES or by not in self.mt.pos or by not in self.ice(S):
            self.after = None
            return
        V = opp(S)
        foes = self.ice(V)
        if not foes:
            return
        act = str(pen.get("infraction") or "")
        me = self.mt.pos[by]
        def far(q: str) -> float:
            return math.hypot(self.mt.pos[q][0] - me[0], self.mt.pos[q][1] - me[1])
        theirs = self.side == V and self.mode in ("carry", "pass")
        saved = False
        if act in OFF_PUCK:                                # these two are on a man without it, that is what they are
            if self.left() > 9.0:
                return
            if self.after is None or self.after[1] not in foes:
                self.after = (by, min((q for q in foes if q != self.owner), key=far, default=foes[0]))
            v = self.after[1]
            d = far(v)
            if by == self.owner or not (d < 5.5 and (theirs or self.left() < 3.0) or d < 12.0 and self.left() < 0.9):
                return
        else:                                              # everything else is done to the man who has the puck
            u, w = self.rel(V, *self.puck)
            save = self.saver(B, act)
            has = self.owner if self.side == V and self.mode == "carry" else None
            v = has or ((self.pass_ or {}).get("rcv") if self.side == V and self.mode == "pass" else None)
            if v is None and self.left() < 7.0:            # nobody has it: he gets close to whoever is going to
                v_ = min(foes, key=lambda q: math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]))
                self.after = (by, v_) if by != self.owner else None
            else:
                self.after = (by, v) if v in self.mt.pos and by != v else None
            if self.side == S and self.mode == "carry":
                B["_open"] = False
            if save and has and has != by and not B.get("_open") and -70.0 < u < 24.0 and self.left() > 1.5:
                B["_open"] = True                          # everybody but him is caught up ice: he is the last one who can stop it
                for q in self.ice(S):
                    if q != by:
                        self.caught[q] = pt + 5.0
            if self.left() < (12.0 if save and not B.get("_open") and -60.0 < u < 30.0 else 6.0) and self.side != V:
                self.turn_over(S, V, by)                   # his side loses it first: beaten, then he grabs him
            wait = self.left() > 2.2                       # still time for the real thing
            chance = u > 55.0 and abs(w) < 22.0
            ok = has is not None and pt - self.held > 0.2 and (save or self.left() < 11.0)
            if not (ok and far(has) < (8.0 if save and chance or self.left() < 2.2 else 6.8 if self.left() < 5.0 else 5.5) and (chance or not save or not wait)):
                if self.left() > 0.9:
                    return
                if has is None and self.battle is None and by != self.owner:      # last moment: whoever of them is on the puck has it now
                    q = min(foes, key=lambda z: math.hypot(self.mt.pos[z][0] - self.puck[0], self.mt.pos[z][1] - self.puck[1]))
                    if math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]) < 9.0 and far(q) < 18.0:
                        self.gain(q, "steal")
                        v = q
                if v is None or far(v) > 18.0:
                    v = min(foes, key=lambda q: far(q) + 0.6 * math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]))
                if far(v) > 18.0 or by == self.owner:
                    return
            block = sum(1 for q in self.ice(S) if q != by and seg_dist(u, w, NET_X, 0.0, *self.rel(V, *self.mt.pos[q][:2]))[0] < 4.5)
            saved = act in SAVERS and v == has and (u > 46.0 and abs(w) < 26.0 and block == 0 or 56.0 < u < NET_X - 1.0 and abs(w) < 18.0 and block <= 1)
        self.act_out(by, v, act)
        self.mt.fx.append(["foul", by, v, act, 0, self.owner])
        if saved:
            self.st["foul_save"] = self.st.get("foul_save", 0) + 1
        if v == self.owner and act in DOWN:                # hauled down: the puck runs away from him, his side gets the first look at it
            st = self.mt.pos[v]
            self.last_touch = v
            self.drop(None, "poke", (0.5 * st[2] + self.rng.uniform(-6.0, 6.0), 0.5 * st[3] + self.rng.uniform(-6.0, 6.0)))
            self.loose_info["to"] = V
        self.crew.calls.append(S)
        self.st["foul"] = self.st.get("foul", 0) + 1
        pen["victim_id"] = v
        self.arm, self.after = S, None
        if not saved and self.rng.random() < 0.14:
            self.st["ref_bad"] = self.st.get("ref_bad", 0) + 1
            pen["soft"] = True
            self.mt._events.append({"type": "ref_error", "t": self.gc, "pt": round(pt + 1.4, 2), "meta": {"side": S, "kind": "soft_penalty", "player_id": by, "victim_id": v}})
        if theirs and self.left() > 1.5:                   # they have it: play goes on, their goalie leaves for a sixth attacker
            self.seg["delayed"] = opp(S)
            self.mt._events.append({"type": "delayed_penalty", "t": self.gc, "pt": round(pt, 2), "meta": {"side": S, "beneficiary": opp(S), "delayed": True, "player_id": by}})

    def sixth_man(self, B: Dict[str, Any], S: str, by: Optional[str], pt: float) -> None:
        """A change gone wrong: one man jumps before the other is off, and there are six of them. Then the arm goes up."""
        mt = self.mt
        if "_six" not in B:
            if self.left() > 4.2:
                return
            busy = set(mt.pos) | set(mt.boxed) | set(mt.waiting)
            pool = [p for p in [by, *(q for q, s in mt.loop.book.side.items() if s == S)] if p and p not in busy and mt.loop.book.pos(p) != "G"]
            B["_six"] = pool[0] if pool else None
            if pool:
                p = pool[0]
                mt.pos[p] = [*BENCH_DOOR[S], 0.0, -6.0]
                mt.agent(p)["face"] = -math.pi / 2
                mt.leaving[p] = {"side": S, "since": pt, "jump": pt + self.left() + 0.6}
                late = [q for q in self.ice(S) if q in mt.pos and q != self.owner and q != by and (mt._book_pos(q) == "D") == (mt._book_pos(p) == "D")]
                if late:                                   # he goes for this man, who is on his way but is nowhere near the door yet
                    mt.late_off = (min(late, key=lambda q: 39.0 - mt.pos[q][1]), self.gc + self.left() + 1.0)
                mt.fx.append(["sixth", p, S])
            return
        if self.left() < 1.5 and self.arm is None:
            self.arm = S
            self.crew.calls.append(S)
            self.st["tmm"] = self.st.get("tmm", 0) + 1
            mt.fx.append(["foul", B["_six"] or by, None, "too_many_men", 0, self.owner])

    def turn_over(self, S: str, V: str, by: str) -> None:
        """A penalty on the man with the puck needs a man with the puck. The nearest one takes it off them."""
        if self.battle is not None or self.pt - self.held < 0.4 and self.mode == "carry":
            return
        me = self.mt.pos[by]
        if self.mode == "carry" and self.owner in self.mt.pos:
            d, q = self.near(V, *self.puck)
            if q is not None and d < 9.0 and self.rng.random() < 0.14:
                self.mt.pose(q, MV.STICK_LIFT if d < 4.6 else P_POKE, 0.32)
                self.mt.fx.append(["poke", q])
                self.cool[self.owner] = self.pt + 0.6
                self.gain(q, "steal")
            elif self.left() < 5.0 and self.rng.random() < 0.05:
                self.cough(self.owner, S, self.rel(S, *self.puck)[0])
        elif self.mode == "loose" and self.loose_info.get("src") != "look":
            d, q = min(((math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]) + 0.2 * math.hypot(self.mt.pos[q][0] - me[0], self.mt.pos[q][1] - me[1]), q)
                        for q in self.ice(V) if self.mt.agent(q)["down"] < self.pt), default=(99.0, None))
            if q is not None and math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]) < 4.5 and self.rng.random() < 0.3:
                self.gain(q, "loose")

    def saver(self, B: Optional[Dict[str, Any]], act: str) -> bool:
        """Is this the kind of penalty a man takes because the other choice is a goal? More than half of the trips and hooks are."""
        if act not in SAVERS or B is None:
            return False
        if "_save" not in B:
            B["_save"] = random.Random(zlib.crc32(f"{self.mt.loop.lg.seed}|save|{B.get('key')}|{B.get('t')}".encode())).random() < 0.62
        return bool(B["_save"])

    def last_man(self) -> bool:
        """A man is on his way in and the penalty that stops him is a second away."""
        B = self.B or {}
        return B.get("type") == "penalty" and self.arm is None and self.left() < 14.0 and bool(B.get("_save")) and bool(B.get("_open"))

    def touch_up(self) -> None:
        """The guilty side gets a stick on it, and that is what brings the whistle."""
        if self.arm is None or self.left() > 0.7 or self.side != opp(self.arm) or self.owner is None or self.B is None or self.B.get("type") != "penalty":
            return
        d, q = self.near(self.arm, *self.puck)
        if q is not None and d < 11.0:
            self.mt.pose(q, P_POKE, 0.4)
            self.mt.fx.append(["poke", q])
            self.gain(q, "steal")

    def check_owner(self) -> None:
        if self.owner is not None and self.owner not in self.ice(self.side or "home"):
            self.drop(self.mt.pos.get(self.owner), "change")
        if self.mode == "pass" and self.pass_ and self.pass_["rcv"] not in self.mt.pos:
            self.pass_["rcv"] = None

    def drop(self, st: Optional[List[float]], src: str, v: Optional[Tuple[float, float]] = None) -> None:
        self.owner, self.mode, self.side, self.battle, self.aim = None, "loose", None, None, None
        self.pv = list(v) if v is not None else ([st[2] * 0.7, st[3] * 0.7] if st else [0.0, 0.0])
        self.loose_info = {"src": src}
        self.changing = None
        self._t_shape = -1.0

    def gain(self, pid: str, how: str) -> None:
        s = self.sideof(pid)
        if s not in SIDES:
            return
        prev = self.last_touch
        self.one = how == "pass" and bool((self.pass_ or {}).get("one"))
        if how == "pass":
            self.st["done"] += 1
        if self.sideof(prev) != s or how != "pass":
            self.poss_t = self.gc if self.sideof(prev) != s else self.poss_t
        if self.sideof(prev) != s:
            self.pin[s] = self.keep[opp(s)]                # how long they had been running around before they got it back
        self.keep[opp(s)] = 0
        self._sx_ = s
        if self.rel(s, *self.puck)[0] < BLUE:
            self.keep[s] = 0
        elif how == "pass":                                # their end, and they keep it away from them: the defenders start to chase
            self.keep[s] += 1
            if self.keep[s] in (5, 9, 14):
                self.mt.fx.append(["keep", pid, self.keep[s]])
                self.st["keep"] = self.st.get("keep", 0) + 1
        if self.sideof(prev) != s:
            self.way.pop(s, None)
            self.last_passer = None
            self.trail = []
            self.brk.pop(s, None)
            self.play_.pop(s, None)
        t = self.sk(pid)
        hop_, sp_ = bool((self.pass_ or {}).get("hop")), math.hypot(*self.pv)
        self.owner, self.mode, self.side, self.pass_, self.last_touch = pid, "carry", s, None, pid
        self.held, self.aim, self.battle, self.pz = self.pt, None, None, 0.0
        self.jug = -1.0
        if how in ("pass", "loose", "pick") and self.rng.random() < clamp(0.02 + 0.17 * (1.0 - t.get("ctl", 0.5)) + 0.003 * max(0.0, sp_ - 55.0) + (0.35 if hop_ else 0.0), 0.02, 0.6) * (0.35 if self.one else 1.0):
            self.jug = self.pt + self.rng.uniform(0.35, 0.75)      # it will not sit down for him
            self.one = False
            self.st["bobble"] = self.st.get("bobble", 0) + 1
            self.mt.fx.append(["bounce", pid])
        if how == "pass" and pid in self.mt.pos and self.rng.random() < 0.6:
            self.mt.pose(pid, MV.CUSHION, 0.22)
        self.st["touch"] += 1
        calm = 0.15 * (1.0 - t.get("cmp", 0.5)) * self.team[s].get("urg", 0.35)
        self.think = self.pt + clamp(self.rng.gauss(0.50 + 0.40 * (1.0 - t.get("iq", 0.5)) - calm - (0.14 if self.near(opp(s), *self.puck)[0] < 10.0 else 0.0), 0.12), 0.15, 1.0)
        if self.rel(s, *self.puck)[0] < -BLUE:            # own end: he has looked over his shoulder already and knows where it goes
            room = self.near(opp(s), *self.puck)[0]
            self.think = min(self.think, self.pt + 0.30 + 0.35 * (1.0 - t.get("iq", 0.5))) if room < 20.0 else self.pt + self.rng.uniform(0.8, 1.4)      # nobody coming: he walks it out
        self.think = max(self.think, self.jug)
        if self.trail and self.sideof(self.trail[-1]) != s:
            self.trail = []
        if pid in self.trail:
            self.trail.remove(pid)
        self.trail = (self.trail + [pid])[-6:]
        self.moves.append({"pt": self.pt, "pid": pid, "kind": "recv", "how": how, "at": (self.puck[0], self.puck[1])})
        self.moves = self.moves[-24:]
        u, v = self.rel(s, *self.puck)
        if abs(v) > 5.0:
            self.strong[s] = 1.0 if v > 0 else -1.0
        self._t_shape = -1.0
        if self.stage is not None:
            self.open_ice(s)
        self.mt.hint("carry", self.pt, self.gc, s, pid, None, tuple(self.puck), tuple(self.puck), entry=False)
        if self.mt._hints:
            self.mt._hints[-1]["room"] = 0.0 if how == "battle" else round(self.near(opp(s), *self.puck)[0], 1)

    def rushed(self) -> bool:
        """Did this chance come straight off the rush?"""
        return self.gc - self.entry_t < 5.0

    # ── jobs
    def near(self, side: str, x: float, y: float) -> Tuple[float, Optional[str]]:
        best, who = 99.0, None
        for q in self.ice(side):
            st = self.mt.pos[q]
            d = math.hypot(st[0] - x, st[1] - y)
            if d < best:
                best, who = d, q
        return best, who

    def isd(self, p: str) -> bool:
        return self.mt.loop.book.pos(p) == "D"

    def fit(self, T: str, pids: List[str], F: List[Tuple[float, float]], D: List[Tuple[float, float]], tag: int) -> Dict[str, Tuple[float, float]]:
        """Nearest-man assignment that keeps a man on the job he already has."""
        spots = [(u, v, 0) for u, v in F] + [(u, v, 1) for u, v in D]
        pairs = []
        for p in pids:
            st = self.mt.pos[p]
            u, v = self.rel(T, st[0], st[1])
            k = 1 if self.isd(p) else 0
            old = self.spot.get(p)
            for i, (a, b, c) in enumerate(spots):
                pairs.append((math.hypot(a - u, b - v) + (30.0 if c != k else 0.0) - (14.0 if old == (tag, i) else 0.0), p, i))
        pairs.sort()
        out: Dict[str, Tuple[float, float]] = {}
        used = set()
        for _c, p, i in pairs:
            if p in out or i in used:
                continue
            out[p] = (spots[i][0], spots[i][1])
            self.spot[p] = (tag, i)
            used.add(i)
        return out

    def pp_fit(self, T: str, ids: List[str], own: Optional[str], row: List[Tuple[float, float]], s: float, sp: List[Tuple[float, float]]) -> Dict[str, Tuple[float, float]]:
        """Power play: each spot belongs to the man who suits it (best one-timer on his off side, biggest body at the
        net, best passer up top). Whoever carries the puck leaves his spot open and the rest keep theirs."""
        def suits(p: str, u: float, v: float) -> float:
            t = self.sk(p)
            if u > 76.0 and abs(v) < 9.0:
                return 1.0 * t.get("str", 0.5) - (0.8 if self.isd(p) else 0.0)
            if u < 45.0:
                return 0.7 * t.get("vis", 0.5) + 0.4 * t.get("spw", 0.5) + (0.8 if self.isd(p) else 0.0)
            hand = 1.0 if t.get("hand") == "R" else -1.0
            return (1.5 * t.get("one", 0.5) + (0.35 if v * hand < -6.0 else 0.0)) if abs(v) > 20.0 else 0.6 * t.get("sac", 0.5)

        rk = tuple(sorted(ids))
        if self.pp_job.get("ids") != rk or len(self.pp_job["at"]) != len(row):
            order = sorted(range(len(row)), key=lambda i: 0 if 45.0 <= row[i][0] <= 75.0 and abs(row[i][1]) > 20.0 else (1 if row[i][0] < 45.0 else 2))
            left, at = list(ids), {}
            for i in order:                              # the one-timer spot picks first
                if not left:
                    break
                p = max(left, key=lambda q: suits(q, *row[i]))
                left.remove(p)
                at[p] = i
            self.pp_job = {"ids": rk, "at": {p: at.get(p, len(row) - 1) for p in ids}}
        if int(self.gc / 13.0) % 3 == 1:                   # for a spell the man up top and a flank change places
            at_ = self.pp_job["at"]
            top = min((p for p in at_ if p != own), key=lambda p: row[at_[p]][0], default=None)
            side_ = min((p for p in at_ if p != own and p != top and 48.0 < row[at_[p]][0] < 75.0 and abs(row[at_[p]][1]) > 18.0), key=lambda p: self.sk(p).get("one", 0.5), default=None)
            if top is not None and side_ is not None and row[at_[top]][0] < 48.0:
                at_ = dict(at_)
                at_[top], at_[side_] = at_[side_], at_[top]
                if self.mt.agent(top).get("rot") != int(self.gc / 13.0):
                    self.mt.agent(top)["rot"] = int(self.gc / 13.0)
                    self.st["rotate"] = self.st.get("rotate", 0) + 1
        else:
            at_ = self.pp_job["at"]
        full = [(u, v * s) for u, v in row]
        # the flanks do not swap sides because the puck did
        mine = {p: (row[i][0], row[i][1]) for p, i in at_.items()}
        out = {p: uv for p, uv in mine.items() if p != own}
        if own is not None and own in mine and len(sp) == len(full) - 1:
            pu, pv = self.rel(T, *self.puck)
            near = min(out, key=lambda q: math.hypot(out[q][0] - pu, out[q][1] - pv), default=None)
            if near is not None and math.hypot(out[near][0] - pu, out[near][1] - pv) < 11.0:
                out[near] = mine[own]                    # the carrier is standing in his spot: they switch
        return out

    def open_up(self, T: str, pid: str, u: float, v: float, r: float) -> Tuple[float, float]:
        """Shade a spot toward daylight: away from checkers, with a clean line to the puck."""
        opps = [self.rel(T, *self.mt.pos[q][:2]) for q in self.ice(opp(T))]
        pu, pv = self.rel(T, *self.puck)
        best, at = -1e9, (u, v)
        for du, dv in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            a, b = u + du, v + dv
            if abs(b) > 38.0 or a > 95.0 or (abs(a - NET_X) < 5.0 and abs(b) < 6.0):
                continue
            free = min((math.hypot(a - x, b - y) for x, y in opps), default=20.0)
            lane = min((seg_dist(pu, pv, a, b, x, y)[0] for x, y in opps), default=20.0)
            sc = min(free, 14.0) + 0.9 * min(lane, 7.0) - (0.0 if du == dv == 0 else 1.0)
            if sc > best:
                best, at = sc, (a, b)
        return at

    def get_open(self, T: str, p: str, own: Optional[str], taken: List[Tuple[float, float]]) -> Tuple[float, float]:
        """A forward without the puck in their end: he picks the best hole he can get to and goes there hard. He keeps going
        until he is there or the hole has closed, then he looks for the next one."""
        a, b = self.rel(T, *self.mt.pos[p][:2])
        foes = [(x + 0.35 * c, y + 0.35 * d) for q in self.ice(opp(T)) for x, y in [self.rel(T, *self.mt.pos[q][:2])] for c, d in [self.rel(T, *self.mt.pos[q][2:4])]]
        pu, pv = self.rel(T, *self.puck)

        def worth(u: float, v: float) -> float:
            free = min((math.hypot(u - x, v - y) for x, y in foes), default=20.0)
            lane = min((seg_dist(pu, pv, u, v, x, y)[0] for x, y in foes), default=20.0)
            c = min(free, 13.0) + 0.9 * min(lane, 7.0) + 46.0 * min(danger(u, v), 0.16) - 0.13 * math.hypot(u - a, v - b)
            c -= sum(max(0.0, 15.0 - math.hypot(u - x, v - y)) * 0.8 for x, y in taken)
            c -= 6.0 if math.hypot(u - pu, v - pv) < 13.0 else 0.0
            return c

        old = self.cut.get(p)
        spots = [(72.0, 0.0), (66.0, 9.0), (66.0, -9.0), (74.0, 12.0), (74.0, -12.0), (62.0, 21.0), (62.0, -21.0), (80.0, 9.0), (80.0, -9.0), (55.0, 6.0), (55.0, -6.0),
                 (72.0, 25.0), (72.0, -25.0), (94.0, 8.0 if pv < 0 else -8.0)]
        best = max(spots, key=lambda z: worth(*z))
        if old is not None and self.pt < old[2] and worth(old[0], old[1]) > worth(*best) - 5.0:
            return old[0], old[1]
        self.cut[p] = (best[0], best[1], self.pt + 1.8)
        self.st["cuts"] = self.st.get("cuts", 0) + 1
        return best

    def shape(self) -> None:
        self.job, self.jv = {}, {}
        s = self.side
        if s is None:                                   # nobody has it: guess who gets there
            dh, da = self.eta_side("home"), self.eta_side("away")
            s = "home" if dh - 0.2 * self.tilt("home") <= da else "away"
            if self.loose_info.get("to") in SIDES:
                s = self.loose_info["to"]
        self.likely = s
        o = opp(s)
        self.rush = self.read_rush(s)
        self.book.step(0.2)
        self.book.look()
        if self.odd(s) and self.fin is None and self.mode == "carry":
            self.aim = None                                # read the rush again every fifth of a second
        elif self.mode == "carry" and self.fin is None and self.aim is not None and self.aim[0] > 74.0 and abs(self.aim[1]) < 10.0 and not self.last_man():
            u, v = self.rel(s, *self.puck)
            if BLUE < u < 78.0 and self.crowd(s, u, v) >= 2:
                self.aim = None                            # the door is shut: he pulls up and keeps it
                self.think = min(self.think, self.pt + 0.15)
                self.mt.agent(self.owner)["head"] = None
        if self.mode == "carry" and self.fin is None and self.aim is not None and not self.odd(s) and not self.last_man() and self.gc - self.entry_t < 4.0:
            u, v = self.rel(s, *self.puck)
            if BLUE - 4.0 < u < 60.0 and abs(self.aim[1]) < 18.0 and self.wall_of(s, u, v) >= 1:
                self.aim = (62.0, math.copysign(26.0, v if abs(v) > 2.0 else self.aim[1] or 1.0))      # the middle is taken: he goes round, and looks for the late man
        if self.ice(s):
            self.attack(s)
        if self.ice(o):
            self.defend(o)
        for side in SIDES:
            self.room(side)
        for side in SIDES:
            for p in self.ice(side):                    # nobody is without a job: whoever was left over trails the play
                if p not in self.job and p != self.owner and p in self.mt.pos:
                    _u, v = self.rel(side, *self.mt.pos[p][:2])
                    pu, pv = self.rel(side, *self.puck)
                    self.job[p] = (*self.ab(side, clamp(pu - 14.0, -80.0, 40.0), clamp(v * 0.8 - pv * 0.2, -30.0, 30.0)), 0.85, "att" if side == s else "zone")
        for side in SIDES:                              # beaten at the line, or caught up ice: a defenceman turns and skates for the front of his net
            if self.sideof(self.owner) == side if self.owner else self.mode != "loose" and self.side == side:
                continue
            if self.rel(side, *self.puck)[0] < -60.0:
                for p in self.ice(side):
                    if self.isd(p) and p in self.job and p in self.mt.pos and self.job[p][3] not in ("race", "chase", "press", "recv") and self.rel(side, *self.mt.pos[p][:2])[0] > -46.0:
                        self.job[p] = (*self.ab(side, -79.0, math.copysign(5.0, -self.rel(side, *self.puck)[1])), 1.08, "zone")
        for side in SIDES:
            self.apart(side)
        spot_ = self.battle["at"] if self.battle is not None else self.mt.pos.get(self.owner or "") if self.mode == "carry" and self.fin is None else None
        if spot_ is not None:
            in_ = list(self.battle["who"]) + list(self.battle.get("call") or ()) if self.battle is not None else [self.owner]
            for p, (x, y, f, how) in list(self.job.items()):
                mate = self.sideof(p) == s
                if p in in_ or self.battle is None and (not mate or how in ("fin", "recv", "race", "play")) or p in self.mt.heading:
                    continue
                d = math.hypot(x - spot_[0], y - spot_[1])
                need = 17.0 if self.battle is not None else 13.0
                if d < need:                               # give him room: a man standing next to him helps nobody
                    me_ = self.mt.pos.get(p) or (x, y)
                    ax, ay = (x - spot_[0], y - spot_[1]) if d > 2.0 else (me_[0] - spot_[0], me_[1] - spot_[1])
                    if spot_[1] * ay > 0.0 and abs(spot_[1]) > 26.0:
                        ay = -ay                           # off the wall, toward the middle
                    q_ = math.hypot(ax, ay) or 1.0
                    self.job[p] = (*clampxy(spot_[0] + ax / q_ * need, spot_[1] + ay / q_ * need), f, "att" if mate else "zone")
        for p in self.mt.heading:
            if p != self.owner and p in self.mt.pos:
                x, y = bench_spot(self.sideof(p) or "home", p)
                self.job[p] = (x, y, 0.92 if math.hypot(self.mt.pos[p][0] - x, self.mt.pos[p][1] - y) > 30.0 else 0.62, "chase")
        for Y in list(self._off):                       # tag up: out over the line, and nobody goes in before that
            if self.side == Y and self.mode != "loose":
                continue
            for p in self.ice(Y):
                if p in self.mt.pos and p not in self.mt.heading:
                    u, v = self.rel(Y, *self.mt.pos[p][:2])
                    a, b = self.rel(Y, *self.job[p][:2]) if p in self.job else (0.0, v)
                    self.job[p] = (*self.ab(Y, BLUE - 5.0, v), 1.05, "back") if u > BLUE - 3.0 else (*self.ab(Y, min(a, BLUE - 3.0), b), 0.9, "back")
        if self.mode == "loose":
            self.race()
            Y = self.loose_info.get("side")
            if Y in SIDES and self.loose_info.get("src") in ("dump", "clear", "pass", "bank"):
                wait = self.flag is not None and self.flag["k"] == "offside" and self.flag["s"] == Y
                pu = self.rel(Y, *self.puck)[0]
                for p in self.ice(Y):
                    u, v = self.rel(Y, *self.mt.pos[p][:2])
                    if wait and u > BLUE - 3.0:                # tag up
                        self.job[p] = (*self.ab(Y, BLUE - 5.0, v), 1.0, "back")
                    elif wait and p in self.job:
                        x, y, f, how = self.job[p]
                        a, b = self.rel(Y, x, y)
                        self.job[p] = (*self.ab(Y, min(a, BLUE - 3.0), b), f, how)
                    elif not wait and pu < BLUE - 4.0 and p in self.job and u > BLUE - 13.0 and self.mt.loose_line.get(p, -1.0) <= self.gc:
                        x, y, f, how = self.job[p]
                        a, b = self.rel(Y, x, y)
                        if a > BLUE:
                            self.job[p] = (*self.ab(Y, BLUE - 1.0, v + clamp(b - v, -6.0, 6.0)), 0.9, "att")
            for T_ in SIDES:
                if self.short(opp(T_)) and self.rel(T_, *self.puck)[0] > 40.0:
                    two = sorted((math.hypot(self.mt.pos[p][0] - self.puck[0], self.mt.pos[p][1] - self.puck[1]), p) for p in self.ice(T_) if p not in self.mt.heading)[:2]
                    if len(two) == 2 and two[1][0] < 38.0:
                        self.job[two[1][1]] = (self.puck[0] + 0.3 * self.pv[0], self.puck[1] + 0.3 * self.pv[1], 1.0, "chase")
        elif self.mode == "pass" and self.pass_ and self.pass_["rcv"] in self.mt.pos:
            r = self.pass_["rcv"]
            x, y = self.meet(r)
            a_, b_ = self.rel(s, x, y)
            if a_ > BLUE - 1.0 and self.rel(s, *self.puck)[0] < BLUE - 1.0 and self.rel(s, *self.mt.pos[r][:2])[0] < BLUE:
                x, y = self.ab(s, BLUE - 2.0, b_)              # he waits for it at the line
            self.job[r] = (x, y, 1.0, "recv")
            self.read_pass(o)

    def apart(self, side: str) -> None:
        """Five men, five jobs: two of a kind never stand on the same piece of ice. The man on the puck, or on his check in
        front, keeps his place; the other one gives way."""
        fixed = {"press": 3, "race": 3, "chase": 3, "go": 2, "cover": 2, "fin": 3, "recv": 3, "puck": 4}
        ids = [p for p in self.ice(side) if p in self.job and p != self.owner and p not in self.mt.heading]
        need = 13.0 if side == self.likely else 11.0
        for i, p in enumerate(ids):
            for q in ids[i + 1:]:
                a, b = self.job[p], self.job[q]
                if a[3] == b[3] == "play":
                    continue
                dx, dy = b[0] - a[0], b[1] - a[1]
                d = math.hypot(dx, dy)
                if d >= need:
                    continue
                if d < 0.5:
                    dx, dy, d = 0.0, (1.0 if b[1] > 0 else -1.0), 1.0
                ka, kb = fixed.get(a[3], 1), fixed.get(b[3], 1)
                if min(ka, kb) >= 3:
                    continue
                gap = need - d
                sa = 0.0 if ka > kb else (1.0 if ka < kb else 0.5)
                if ka == kb == 2:
                    gap *= 0.4
                xa, ya = clampxy(a[0] - dx / d * gap * sa, a[1] - dy / d * gap * sa)
                xb, yb = clampxy(b[0] + dx / d * gap * (1.0 - sa), b[1] + dy / d * gap * (1.0 - sa))
                self.job[p] = (xa, ya, a[2], a[3])
                self.job[q] = (xb, yb, b[2], b[3])

    def read_pass(self, side: str) -> None:
        """The puck is on its way past somebody: whoever sees it in time steps into the lane."""
        P = self.pass_
        if not P or P["true"] or P["type"] == "saucer":
            return
        sp, best = math.hypot(*self.pv), None
        if sp < 20.0:
            return
        for q in self.ice(side):
            if self.cool.get(q, 0.0) > self.pt or self.mt.agent(q)["down"] > self.pt:
                continue
            st, t = self.mt.pos[q], self.sk(q)
            wait = (0.10 + 0.22 * (1.0 - t.get("iq", 0.5))) * (0.35 if q == self.book.thief(side) else 1.0)
            for i in range(1, 11):
                h = 0.1 * i
                if self.pt + h > P["eta"] - 0.05:
                    break
                x, y = self.puck[0] + self.pv[0] * h, self.puck[1] + self.pv[1] * h
                d = math.hypot(x - st[0] - st[2] * 0.3 * h, y - st[1] - st[3] * 0.3 * h)
                if d - 3.4 <= 17.0 * max(0.0, h - wait):
                    if best is None or d < best[0]:
                        best = (d, q, x, y)
                    break
        if best is not None:
            self.job[best[1]] = (best[2], best[3], 1.0, "race")
            self.jv.pop(best[1], None)

    def room(self, side: str) -> None:
        """Two men never stand on one spot: whoever has the less pressing job slides over."""
        keep = {"press": 0, "race": 0, "fin": 0, "cover": 1, "gap": 2, "box": 2, "att": 3, "zone": 3, "back": 4, "chase": 1}
        ids = [p for p in self.ice(side) if p in self.job and p != self.owner]
        ids.sort(key=lambda p: keep.get(self.job[p][3], 3))
        for i, p in enumerate(ids):
            x, y, f, how = self.job[p]
            for q in ids[:i]:
                a, b, _f, hq = self.job[q]
                if how == hq == "play":
                    continue
                need = 7.0 if "cover" in (how, hq) or "press" in (how, hq) else 12.0
                d = math.hypot(x - a, y - b)
                if d >= need:
                    continue
                me, him = self.mt.pos[p], self.mt.pos[q]
                s = 1.0 if (y - b if abs(y - b) > 1.0 else me[1] - him[1]) >= 0 else -1.0
                if abs(b + s * need) > 38.0:
                    s = -s
                y = b + s * math.sqrt(max(4.0, need * need - (x - a) ** 2))
            self.job[p] = (*clampxy(x, y), f, how)

    def read_rush(self, s: str) -> Optional[Dict[str, Any]]:
        """Count the numbers: who is up with the puck, and who is still between it and the net."""
        if self.mode == "loose" or self.side != s or len(self.ice(s)) != len(self.ice(opp(s))) and len(self.ice(s)) == 5:
            return None
        own = self.owner if self.mode == "carry" else (self.pass_ or {}).get("rcv")
        if own not in self.mt.pos:
            return None
        pu = self.rel(s, *self.puck)[0]
        cu, cv = self.rel(s, *self.mt.pos[own][:2])
        cu = max(cu, pu)
        if cu < -22.0 or cu > 88.0 or (pu > BLUE and self.gc - self.entry_t > 5.5):
            return None
        back, up = [], [own]
        for q in self.ice(opp(s)):
            u, v = self.rel(s, *self.mt.pos[q][:2])
            if u > cu - 3.0 or math.hypot(u - cu, v - cv) < 7.0:
                back.append(q)
        for p in self.ice(s):
            if p == own:
                continue
            st = self.mt.pos[p]
            u, _v = self.rel(s, st[0], st[1])
            if u > cu - (24.0 if cu < BLUE else 18.0) and (u > cu - 6.0 or self.rel(s, st[2], st[3])[0] > 8.0) and not (self.isd(p) and u < cu - 10.0):
                up.append(p)
        if len(back) > 3 or len(up) < len(back):
            return None
        up = [own] + sorted(up[1:], key=lambda p: -self.rel(s, *self.mt.pos[p][:2])[0])
        return {"side": s, "own": own, "up": up, "back": back, "a": len(up), "d": len(back)}

    def odd(self, T: Optional[str]) -> bool:
        """Does T have more men in this rush than there are defenders back?"""
        r = self.rush
        return r is not None and r["side"] == T and r["a"] > r["d"]

    def look_on(self, T: Optional[str]) -> bool:
        """Is a shot of T's close enough that a good look now would be taken?"""
        return T is not None and T == self.due()[0] and self.gc >= self.window[0]

    def meet(self, pid: str, share: float = 0.95) -> Tuple[float, float]:
        """Where he can meet a moving puck."""
        st = self.mt.pos[pid]
        vm = self.sk(pid).get("vtop", 30.0) * share
        p, v = [self.puck[0], self.puck[1]], [self.pv[0], self.pv[1]]
        junk: List[str] = []
        t = 0.0
        while t < 3.0:
            if math.hypot(p[0] - st[0] - st[2] * 0.25, p[1] - st[1] - st[3] * 0.25) - 3.0 <= vm * 0.8 * t:
                break
            step_puck(p, v, 0.1, junk)
            t += 0.1
        return p[0], p[1]

    def eta_side(self, side: str) -> float:
        best = 99.0
        for p in self.ice(side):
            if self.cool.get(p, 0.0) > self.pt + 0.4:
                continue
            st = self.mt.pos[p]
            best = min(best, math.hypot(st[0] + st[2] * 0.3 - self.puck[0] - self.pv[0] * 0.3, st[1] + st[3] * 0.3 - self.puck[1] - self.pv[1] * 0.3))
        return best / 24.0

    def tired_(self, p: str) -> bool:
        return self.mt.tired(p, self.gc) > 0.55

    def race(self) -> None:
        for side in SIDES:
            rank = []
            pl_, pw_ = self.rel(side, *self.puck)
            home = None
            if (pl_ < -62.0 and abs(pw_) > 13.0 or pl_ < -NET_X) and len(self.ice(side)) >= 4:      # in a corner or behind the net: one man never leaves the front
                home = min((p for p in self.ice(side) if p not in self.mt.heading), key=lambda p: (0.0 if self.isd(p) else 8.0) + math.hypot(self.rel(side, *self.mt.pos[p][:2])[0] + 80.0, self.mt.pos[p][1]), default=None)
            for p in self.ice(side):
                if p in self.mt.heading and math.hypot(self.mt.pos[p][0] - self.puck[0], self.mt.pos[p][1] - self.puck[1]) > 10.0:
                    continue
                x, y = self.meet(p)
                st = self.mt.pos[p]
                last = 0.0
                if self.isd(p):                          # the last man back does not gamble on a loose puck
                    pl, mu = self.rel(side, *self.puck)[0], self.rel(side, st[0], st[1])[0]
                    if mu < pl and pl > -30.0 and not any(self.rel(side, *self.mt.pos[z][:2])[0] < pl - 8.0 for z in self.ice(side) if z != p):
                        last = 16.0
                last += 26.0 if p == home else 0.0
                rank.append((math.hypot(x - st[0], y - st[1]) - 8.0 * self.sk(p).get("spd", 0.5) + last + (0.0 if p != self.loose_info.get("not") else 25.0), p, x, y))
            rank.sort()
            if pl_ > 56.0 and len(self.ice(side)) > 3:         # deep in their end it is the forwards' puck, unless a defenceman is right next to it
                rank = [r for r in rank if not self.isd(r[1]) or math.hypot(self.mt.pos[r[1]][0] - self.puck[0], self.mt.pos[r[1]][1] - self.puck[1]) < 13.0]
            chase = self.loose_info.get("src") in ("dump", "cycle") and self.loose_info.get("side") == side      # two men in on the puck they threw in
            home_ = self.loose_info.get("src") in ("dump", "cycle") and self.loose_info.get("side") == opp(side) and self.rel(side, *self.puck)[0] < -25.0
            hot = self.team[side].get("urg", 0.35) > 0.6 or chase or home_      # thrown in behind them: they bust it back for it, one on the puck, one to talk to
            if chase:                                    # the forwards hunt it, the defence stays behind them
                fw = [r for r in rank if not self.isd(r[1])]
                rank = fw if len(fw) >= 2 else rank
            if home is not None and rank and rank[0][1] != home:      # until somebody has it, he stands in front of his net, whoever is likely to get it
                rank = [r for r in rank if r[1] != home]
                self.job[home] = (*self.ab(side, -81.0, clamp(0.10 * pw_, -4.0, 4.0)), 1.0, "zone")
                self.jv.pop(home, None)
            if self.short(side) and pl_ > 18.0:                # a man down only one goes after it at the far end, the others wait in the middle
                rank = ([r for r in rank if not self.isd(r[1])] or rank)[:1]
                for z in self.ice(side):
                    if z in self.job and (not rank or z != rank[0][1]) and z not in self.mt.heading:
                        a_, b_ = self.rel(side, *self.job[z][:2])
                        self.job[z] = (*self.ab(side, min(a_, -4.0 if self.isd(z) else 14.0), clamp(b_, -20.0, 20.0)), self.job[z][2], self.job[z][3])
            for i, (d, p, x, y) in enumerate(rank[:2]):
                if i == 0 or (d < rank[0][0] + (60.0 if chase else 22.0 if home_ else 9.0) and (hot or math.hypot(*self.pv) < 12.0)):
                    if i == 1 and chase:                 # the second man takes away the way out: a step inside and above the puck
                        a_, b_ = self.rel(side, x, y)
                        x, y = self.ab(side, a_ - 7.0, b_ * 0.74)
                    elif i == 1:                         # support man: a stick length behind, on his own side
                        dd = self.mt.dir(side, self.gc)
                        x, y = x - 7.0 * dd, y * 0.9
                    self.job[p] = (x, y, (0.88 if self.tired_(p) else 0.93) if chase else 1.10 if home_ else 1.0, "race" if i == 0 else "go")

    def by_the_book(self, T: str) -> bool:
        """They are in a drawn play: every man skates his route, at the pace of the route."""
        P = self.book.on[T]
        if P is None or not P["off"]:
            return False
        pu, _pv = self.rel(T, *self.puck)
        for p, (u, v, du, dv, _r) in self.book.spots(T).items():
            if p == self.owner:
                continue
            a, b = self.rel(T, *self.mt.pos[p][:2])
            gap, pace = math.hypot(u - a, v - b), math.hypot(du, dv)
            if pu < BLUE - 2.0 and u > BLUE - 5.0 and self.pass_ is None:
                u, du = min(u, BLUE - 4.0), min(du, 0.0)       # the page is a step ahead of the puck: he holds the line for it
            self.put(T, p, u, v, clamp((pace + 0.9 * gap) / 27.0, 0.30, 1.06), "play", pu)
            self.jv[p] = self.ab(T, du, dv)
        return True

    def attack(self, T: str) -> None:
        if self.by_the_book(T):
            return
        ids = [p for p in self.ice(T) if p not in self.mt.heading]
        own = self.owner if self.side == T and self.mode == "carry" else (self.pass_ or {}).get("rcv") if self.mode == "pass" and self.side == T else None
        rest = [p for p in ids if p != own]
        pu, pv = self.rel(T, *self.puck)
        s = self.strong[T]
        n, m = len(self.ice(T)), len(self.ice(opp(T)))
        info = self.team[T]
        urg = info.get("urg", 0.35)
        spots: Dict[str, Tuple[float, float]] = {}
        tag, vf, loose_r = 0, 0.80, 6.0
        cutting: set = set()
        carrier_d = own is not None and self.isd(own)
        if pu > BLUE:
            tag = 100
            if n > m and m <= 4 or n == 3:
                key = "3" if n == 3 else ("4" if n == 4 and m == 3 and self.gc < 3600 else ("4v3" if n == 4 else ("5v3" if m == 3 else str(info["tac"].get("pp_shape") or "131"))))
                ph = LP.PP_SHAPES[key]
                row = ph[int(self.gc / 5.0) % len(ph)]
                sp = [(u, v * s) for u, v in row]
                if own is not None:
                    sp.remove(min(sp, key=lambda q: math.hypot(q[0] - pu, q[1] - pv)))
                spots = self.pp_fit(T, ids, own, row, s, sp)
                loose_r = 5.0
            else:
                name, t0 = self.play_.get(T) or (None, 0.0)
                if name is None or self.gc - t0 > 11.0:
                    name, t0 = self.pick_play(T), self.gc
                    self.play_[T] = (name, t0)
                ph = LP.OZ_PLAYS[name]
                i = int((self.gc - t0) / 3.0) % len(ph)
                F, D = [(u, v * s) for u, v in ph[i]["F"]], [(u, v * s) for u, v in ph[i]["D"]]
                L = D if carrier_d else F
                if own is not None and L:                # whoever has it gives up a spot, but never the one at the net
                    L.remove(min(L, key=lambda q: math.hypot(q[0] - pu, q[1] - pv) + (40.0 if q[0] > 76.0 and abs(q[1]) < 7.0 and len(L) > 1 else 0.0)))
                if len(F) > 1 and not any(u > 75.0 and abs(v) < 8.0 for u, v in F):
                    # somebody is always at the net: the deepest forward who is not next to the puck
                    j = max(range(len(F)), key=lambda k: F[k][0] - abs(F[k][1]) * 0.8 + min(20.0, math.hypot(F[k][0] - pu, F[k][1] - pv)))
                    F[j] = (82.0, -3.0 * s)
                if info["dz"] == "passive" or (info["diff"] > 0 and urg < 0.3):
                    D = [(min(u, 34.0), v) for u, v in D]      # a careful team keeps its points home
                deep_d = sum(1 for z in D if z[0] > 52.0) + (1 if carrier_d and pu > 52.0 else 0)
                if deep_d and len(F) > 1:
                    j = max((k for k in range(len(F)) if not (F[k][0] > 75.0 and abs(F[k][1]) < 8.0)), key=lambda k: -F[k][0], default=None)
                    if j is not None:
                        F[j] = (34.0, -14.0 * s if F[j][1] * s <= 0 else 14.0 * s)
                if pu > 58.0 and len(F) > 1 and not deep_d:       # the third forward is the first one back
                    j = min((k for k in range(len(F)) if not (F[k][0] > 75.0 and abs(F[k][1]) < 8.0)), key=lambda k: F[k][0], default=None)
                    if j is not None:
                        F[j] = (min(F[j][0], 53.0), clamp(F[j][1], -18.0, 18.0))
                spots = self.fit(T, rest, F, D, tag + (zlib.crc32(name.encode()) % 40) * 4 + i)
                fresh = self.gc - self.entry_t < 5.0
                vf = 1.0 if fresh else 0.92
                if own is not None and not (self.nurse(T) and not fresh):
                    # one man owns the net, one stays above the puck, and everybody else works to get open for a shot
                    up_ = [p for p in spots if not self.isd(p)]
                    net = max(up_, key=lambda p: spots[p][0] - abs(spots[p][1]) * 1.5 - 0.3 * math.hypot(spots[p][0] - self.rel(T, *self.mt.pos[p][:2])[0], spots[p][1] - self.rel(T, *self.mt.pos[p][:2])[1]), default=None)
                    taken = [(82.0, 0.0)]
                    if net is not None and len(up_) > 1 or carrier_d and net is not None:
                        spots[net] = (82.0, clamp(-0.1 * pv, -3.0, 3.0))
                    movers = [p for p in up_ if p != net or not (len(up_) > 1 or carrier_d)]
                    has = self.banked()
                    movers.sort(key=lambda p: (p not in has, -self.rel(T, *self.mt.pos[p][:2])[0]))
                    for p in movers:
                        spots[p] = self.get_open(T, p, own, taken)
                        taken.append(spots[p])
                        cutting.add(p)
        elif pu < -BLUE and not (pu > -66.0 and own in self.mt.pos and self.mode == "carry" and self.rel(T, *self.mt.pos[own][2:4])[0] > 9.0):
            tag = 20
            name, _t = self.brk.get(T) or (None, 0.0)
            if name is None:
                name = self.pick_breakout(T, own)
                self.brk[T] = (name, self.gc)
            t0 = self.brk[T][1]
            steps = LP.BREAKOUTS[name]
            b = steps[min(len(steps) - 1, int(max(0.0, self.gc - t0) / 1.4))]
            F, D = [(b[k][0], b[k][1] * s) for k in ("C", "S", "W")], [(b["D"][0], b["D"][1] * s)]
            if own is not None and not carrier_d:
                F.remove(min(F, key=lambda q: math.hypot(q[0] - pu, q[1] - pv)))
                D.append((-74.0, 16.0 * s))
            spots = self.fit(T, rest, F, D, tag + zlib.crc32(name.encode()) % 50)
            vf = 0.95
            if own is not None and pu < -66.0 and (self.battle is not None or self.near(opp(T), *self.puck)[0] < 7.0) and spots:
                up_ = [p for p in spots if not self.isd(p)] or list(spots)      # he is stuck back there: one man comes low to give him a pass
                p = min(up_, key=lambda p: math.hypot(self.rel(T, *self.mt.pos[p][:2])[0] + 76.0, self.rel(T, *self.mt.pos[p][:2])[1] - 0.4 * pv))
                spots[p] = (-74.0, clamp(0.55 * pv, -24.0, 24.0) if abs(pv) > 10.0 else -13.0 * s)
            if pu < -58.0 and spots:                           # it is still down there: one winger may stretch to the line, the others stay in reach
                up_ = sorted((p for p in spots if not self.isd(p)), key=lambda p: -spots[p][0])
                for i, p in enumerate(up_):
                    spots[p] = (min(spots[p][0], -22.0 if i == 0 else -40.0), spots[p][1])
        else:
            tag = 10
            F = [(min(pu + 9.0, BLUE - 1.5), 29.0 * s), (min(max(pu + 25.0, 4.0), BLUE - 1.5), -27.0 * s), (min(pu + 1.0, BLUE - 3.0), -5.0 * s)]
            D = [(pu - 17.0, 13.0 * s), (pu - 23.0, -10.0 * s)]
            if pu < -BLUE:                                    # out of their own end all together
                F = [(pu + 24.0, 32.0 * s), (pu + 17.0, -24.0 * s), (pu + 9.0, -3.0 * s)]
                D = [(pu - 9.0, 14.0 * s), (pu - 16.0, -9.0 * s)]
            if n > m and n >= 4:                             # a man up: two wide at the line, one trailer coming with speed for the drop
                F = [(BLUE - 1.5, 33.0 * s), (BLUE - 1.5, -33.0 * s), (pu - 17.0, pv * 0.6 - 4.0 * s)]
                D = [(min(pu + 4.0, BLUE - 3.0), 0.0) if abs(pv) > 15.0 else (pu - 12.0, -15.0 * s), (pu - 27.0, 9.0 * s)]
            if own is not None:
                L = D if carrier_d else F
                L.remove(min(L, key=lambda q: abs(q[1] - pv)))
            spots = self.fit(T, rest, F, D, tag)
            vf = 0.98
            loose_r = 4.0
            lead_ = self.mt.pos.get(own or "")
            if lead_ is not None:
                for p, (u, _v) in spots.items():
                    if u < BLUE - 8.0:
                        self.jv[p] = (lead_[2], 0.0)           # north, at the puck carrier's pace
        if self.rush is not None and self.rush["side"] == T:
            spots.update(self.rush_lanes(T, own, pu, pv, s))
            vf = 1.0
            loose_r = 0.0
        X, S = self.due()
        g = self.gg
        if g is not None and g["side"] == T and self.pt < g["until"] and g["pid"] in spots:      # gives it and goes: a hard cut past his man
            gu, gv = self.rel(T, *self.mt.pos[g["pid"]][:2])
            spots[g["pid"]] = (min(gu + 22.0, 80.0 if pu > BLUE else BLUE - 1.5), gv * 0.55)
            vf = max(vf, 0.94)
        fin = self.fin if self.fin is not None and X == T else None
        for p, (u, v) in spots.items():
            if p in cutting:
                a, b = self.rel(T, *self.mt.pos[p][:2])
                self.put(T, p, u, v, 1.0 if math.hypot(a - u, b - v) > 9.0 else 0.85, "att", pu)
                continue
            if not (u > 77.0 and abs(v) < 7.0):           # the net-front man holds his ice
                u, v = self.open_up(T, p, u, v, loose_r) if loose_r > 0.0 else (u, v)
            if tag == 100 or tag > 100:
                if n <= m and not (u > 76.0 and abs(v) < 9.0):   # nobody stands and waits: forwards loop through their area, the points walk the line
                    w_ = self.gc * (1.25 + 0.35 * (self.sk(p).get("phase", 0.0) % 1.0)) + 2.1 * self.sk(p).get("phase", 0.0)
                    if self.isd(p) and u < 50.0:
                        u, v = max(29.0, u + 1.5 * math.cos(w_)), clamp(v + 5.0 * math.sin(0.6 * w_), -34.0, 34.0)
                    else:
                        u, v = clamp(u + 3.4 * math.cos(0.7 * w_), 34.0, 95.0), clamp(v + 3.8 * math.sin(0.7 * w_), -37.0, 37.0)
                    if abs(u - NET_X) < 5.0 and abs(v) < 7.0:
                        u = 82.0
                    a, b = self.rel(T, *self.mt.pos[p][:2])
                    if not self.isd(p) and 58.0 < a < 77.0 and abs(b) < 15.0 and self.near(opp(T), *self.mt.pos[p][:2])[0] > 7.5 and pu > 50.0:
                        u, v = a, b                            # the soft spot: he stays in it and shows his stick
            f = vf
            if pu > BLUE and abs(u - 81.0) < 6.0 and abs(v) < 7.0:
                a, b = self.rel(T, *self.mt.pos[p][:2])
                f = 1.0 if math.hypot(a - u, b - v) > 6.0 else 0.7      # drive there, then plant
                if BLUE + 4.0 < pu < 74.0 and abs(v) < 5.0:      # and plant in the goalie's eyes: on the line from the puck to the net
                    v = clamp(0.5 * v + 0.5 * pv * (NET_X - u) / max(8.0, NET_X - pu), -5.0, 5.0)
            self.put(T, p, u, v, f, "att", pu)
        if fin is not None:
            nxt = fin["chain"][0] if fin["chain"] else S
            for q, (u, v) in fin["spots"].items():
                if q in self.job and q != own and (pu > -12.0 or self.left() < 3.0):      # not while it is still in their own end
                    if q == S:                           # he arrives with the puck, not before it
                        st = self.mt.pos[q]
                        a, b = self.rel(T, st[0], st[1])
                        if nxt != S and math.hypot(a - u, b - v) < 16.0:
                            u, v = u - 7.0, v + (6.0 if v < 0 else -6.0) * (1.0 if abs(v) > 4 else 0.5)
                    self.put(T, q, u, v, 0.98, "fin", pu)
        elif X == T and S in self.job and S != own and self.left() < 10.0 and self.rush_due() and -40.0 < pu < BLUE:
            self.put(T, S, min(pu + 20.0, BLUE - 1.5), 9.0 * self.sk(S).get("habit_v", 1.0), 1.0, "stretch", pu)
        if self.solo is not None and self.solo["T"] == T and self.solo["S"] in self.job and self.solo["S"] != own and pu < BLUE:
            self.put(T, self.solo["S"], BLUE - 3.0, self.solo["v"], 1.08, "stretch", pu)

    def rush_lanes(self, T: str, own: Optional[str], pu: float, pv: float, s: float) -> Dict[str, Tuple[float, float]]:
        """Jobs on a rush: one man wide and level for the back door, one through the middle to the net, a late man high."""
        r = self.rush or {}
        out: Dict[str, Tuple[float, float]] = {}
        w = 1.0 if pv > 0 else -1.0
        if abs(pv) < 4.0:
            w = s
        mates = [p for p in r.get("up") or [] if p != own]
        at = {p: self.rel(T, *self.mt.pos[p][:2]) for p in self.ice(T)}
        far = max(mates, key=lambda p: -w * at[p][1] + 0.4 * at[p][0], default=None)
        if far is not None:                               # the back-door man
            if pu < BLUE:
                out[far] = (min(pu + 12.0, BLUE - 1.5), -w * clamp(26.0 - abs(pv) * 0.25, 13.0, 24.0))
            else:
                k = clamp((NET_X - pu) / 64.0, 0.0, 1.0)
                out[far] = (min(84.0, pu + 12.0), -w * (5.5 + 17.0 * k))
        rest = [p for p in mates if p != far]
        if rest:
            p = rest[0]
            if len(r["up"]) >= 3 and r["d"] >= 2:          # drives the middle and takes a defender with him
                out[p] = (min(pu + 14.0, BLUE - 1.5), -2.0 * w) if pu < BLUE else (min(82.0, pu + 20.0), -2.0 * w)
            else:
                out[p] = (min(pu - 4.0, BLUE - 2.0), 3.0 * w) if pu < BLUE else (min(70.0, pu - 6.0), -4.0 * w)
            for q in rest[1:]:
                out[q] = (pu - 14.0, -7.0 * w)
        lead = self.mt.pos.get(own or "")
        if lead is not None:
            for p in out:
                if pu > BLUE or out[p][0] < BLUE - 6.0:      # never carried over the line ahead of the puck
                    self.jv[p] = (lead[2], 0.0)
        late = sorted((p for p in self.ice(T) if p != own and p not in out), key=lambda p: -at[p][0])
        for i, p in enumerate(late):                      # the late man high, then somebody who stays back
            out[p] = ((pu - 18.0, 6.0 * w), (pu - 30.0, -10.0 * w), (pu - 36.0, 6.0 * w))[min(i, 2)]
        return out

    def put(self, T: str, p: str, u: float, v: float, f: float, how: str, pu: float) -> None:
        if pu < BLUE and how != "def":
            st = self.mt.pos[p]
            mine = self.rel(T, st[0], st[1])[0]
            lazy = self.mt.loose_line.get(p, -1.0) > self.gc and pu > 8.0      # a stride early, never half a rink early
            if not lazy:
                u = min(u, BLUE - 1.5)
            if mine > BLUE and not lazy:
                u, f = 20.0, 1.0                         # get back onside
            elif not lazy and mine > BLUE - 12.0 and pu < BLUE - 16.0 and not self.isd(p) and self.mode != "loose" and how not in ("fin", "race"):
                # waiting for it at their line: he never stands there, he curls back toward the puck and comes again with speed
                k_ = 1.5 * self.pt + zlib.crc32(p.encode()) % 7
                s_ = -1.0 if v > 0.0 else 1.0
                u, v, f = BLUE - 17.0 + 8.0 * math.sin(k_), v + s_ * (6.0 + 9.0 * math.cos(k_)), max(f, 0.78)
        if pu > BLUE + 8.0 and how != "def":
            u = max(u, BLUE + 7.0)                         # high is the top of the circles, never outside
        if pu > BLUE + 3.0 and u > BLUE and p in self.mt.pos and self.rel(T, *self.mt.pos[p][:2])[0] < BLUE + 3.0 and len(self.ice(T)) > len(self.ice(opp(T))):
            f = max(f, 1.05)                               # a man up: the last two get in and take the line
        if how not in ("def", "fin") and self.isd(p) and self.short(T):
            u = min(u, 12.0)                               # a man down the defence stays out of their end
        if how not in ("def", "fin", "race") and p != self.owner and 81.0 < u < NET_X + 1.0 and abs(v) < 5.0:
            u = 80.5                                       # in the goalie's eyes, but outside his paint: inside it the goal comes back
        x, y = self.ab(T, u, v)
        x, y = clampxy(x, y)
        self.job[p] = (x, y, f, how)

    def pick_play(self, T: str) -> str:
        X, _S = self.due()
        ch = ((self.B or {}).get("att") or {}).get("chance") if X == T and self.left() < 14.0 else None
        w = {k: 1.0 for k in LP.OZ_PLAYS}
        if ch in LP.FOR_CHANCE:
            w = {k: 0.25 + LP.FOR_CHANCE[ch].get(k, 0.0) for k in w}
        info = self.team[T]
        w["cycle"] *= 2.0
        w["overload"] *= 1.3
        w["d_activation"] *= {"aggressive": 1.8, "passive": 0.2}.get(info["dz"], 1.0) * (0.5 + info["urg"])
        for p in self.ice(T):
            sty = self.sk(p).get("style")
            if sty == "playmaker":
                w["behind_net"] *= 1.35
                w["cross_seam"] *= 1.25
            elif sty in ("power", "grinder"):
                w["cycle"] *= 1.25
                w["net_drive"] *= 1.3
            elif sty == "sniper":
                w["cross_seam"] *= 1.3
            elif sty == "bomber":
                w["low_to_high"] *= 1.5
        old = self.mt.recent_plays.setdefault(T, [])
        for k in old[-2:]:
            w[k] *= 0.3
        pick = self.rng.choices(list(w), weights=list(w.values()), k=1)[0]
        old.append(pick)
        del old[:-6]
        return pick

    def pick_breakout(self, T: str, own: Optional[str]) -> str:
        t = self.sk(own)
        d, _q = self.near(opp(T), *self.puck)
        w = {"up": 1.4, "over": 1.0, "wheel": 0.3 + 1.2 * t.get("spd", 0.5) * (1.0 if d > 12 else 0.4), "reverse": 0.9 if d < 14 else 0.3,
             "stretch": 0.3 + 0.9 * t.get("vis", 0.5) + (0.8 if self.team[T].get("urg", 0.3) > 0.6 else 0.0), "middle": 0.8}
        lean = LP.BREAKOUT_SYSTEM.get(str(self.team[T]["tac"].get("breakout") or "balanced"), {})
        w = {k: x * lean.get(k, 1.0) for k, x in w.items()}
        return self.rng.choices(list(w), weights=list(w.values()), k=1)[0]

    # ── defending
    def defend(self, T: str) -> None:
        ids, them = [p for p in self.ice(T) if p not in self.mt.heading], self.ice(opp(T))
        if not ids:
            return
        pu, pv = self.rel(T, *self.puck)
        pos = self.mt.pos
        info = self.team[T]
        me = {p: self.rel(T, pos[p][0], pos[p][1]) for p in ids}
        foe = {q: (*self.rel(T, pos[q][0], pos[q][1]), *self.rel(T, pos[q][2], pos[q][3])) for q in them}
        own = self.owner if self.owner in foe else (self.pass_ or {}).get("rcv") if self.mode == "pass" else None
        s = 1.0 if pv >= 0 else -1.0
        n, m = len(self.ice(T)), len(them)
        out: Dict[str, Tuple[float, float, float, str]] = {}
        self.out_ = out
        Ds = [p for p in ids if self.isd(p)]
        Fs = [p for p in ids if p not in Ds]
        cu, cv = (foe[own][0], foe[own][1]) if own in foe else (pu, pv)
        if own in foe:
            cu, cv = cu + foe[own][2] * 0.35, cv + foe[own][3] * 0.35

        def press(p: str, f: float = 1.0) -> None:
            """Go at the puck from the goal side, stick in the lane."""
            du, dv = -NET_X - cu, -cv
            d = math.hypot(du, dv) or 1.0
            gap = math.hypot(me[p][0] - cu, me[p][1] - cv)
            k = min(gap * 0.35, 5.0) if gap > 6.0 else 1.0
            out[p] = (cu + du / d * k, cv + dv / d * k, f, "press")

        def cover(p: str, q: str, share: float, f: float = 0.95) -> None:
            qu, qv = foe[q][0] + foe[q][2] * 0.4, foe[q][1] + foe[q][3] * 0.4
            du, dv = -NET_X + 3.0 - qu, -qv
            out[p] = (qu + du * share, qv + dv * share, f, "cover")
            self.mark[p] = q
            self.jv[p] = tuple(pos[q][2:4])

        page = self.book.on[T]
        if page is not None and not page["off"] and own in foe:
            # a drawn answer to what they are doing: each man to his part, and the nearest one still takes the man with the puck
            hit = self.book.thief(T)
            for p, (u, v, du, dv, _r) in self.book.spots(T).items():
                if p in me:
                    out[p] = (u, v, clamp((math.hypot(du, dv) + 0.9 * math.hypot(u - me[p][0], v - me[p][1])) / 27.0, 0.35, 1.05), "play")
                    self.jv[p] = self.ab(T, du, dv)
            p = hit if hit in me and math.hypot(me[hit][0] - cu, me[hit][1] - cv) < 24.0 else min(me, key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv))
            if p == hit or math.hypot(me[p][0] - cu, me[p][1] - cv) < 13.0:
                press(p)
                self.jv.pop(p, None)
        elif self.gc - self.draw_t < 2.2 and n >= m and pu < -BLUE and self.mode != "carry":
            self.man(ids, me, foe, own, cover, press, 0.10)      # off a draw every man ties up the man beside him
        elif n < m and pu < 30.0 or (n == 3 and m > 3):
            self.kill(T, ids, me, pu, pv, cu, cv, s, m, out, press)
        elif n == 3 and m == 3:                          # three on three: man on man, inside position
            self.man(ids, me, foe, own, cover, press, 0.16)
        elif pu > 28.0:
            sh = LP.FORECHECK[info["fc"] if info["fc"] in LP.FORECHECK else "balanced"]
            first = min(Fs or ids, key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv) - (10.0 if self.spot.get(p) == (77, 0) else 0.0))
            self.spot[first] = (77, 0)
            hunt = self.hunt[0] == T and self.pt < self.hunt[1]
            if info["fc"] == "passive" and pu > 70.0 and not hunt:
                out[first] = (46.0, cv * 0.45, 0.75, "zone")
            else:
                press(first)
            sF, sD = [(u, v * s) for u, v in sh["F"]], [(u, v * s) for u, v in sh["D"]]
            got = self.fit(T, [q for q in ids if q != first], sF, sD, 60)
            held = own in foe
            run = max(0.0, -foe[own][2]) if held else 0.0          # how fast he is coming at us
            deep = min((z[0] for z in foe.values()), default=0.0)
            high = any(not self.isd(p) and me[p][0] < cu - 20.0 for p in got)
            for p, (u, v) in got.items():
                f, how = 0.85, "zone"
                if self.isd(p):                                    # last men back: never let the puck or a stretch man get behind them
                    lim = cu - 18.0 - 0.55 * run
                    if u > 24.0 and not high:                      # nobody covers for a pinch: stay home
                        lim = min(lim, 20.0)
                    u = min(u, lim, deep - 3.0 if deep < 20.0 else 99.0)
                    if held and run > 5.0:
                        v = 0.6 * v + 0.4 * clamp(cv, -20.0, 20.0)
                        f, how = 1.0, "gap"
                        if u >= lim - 0.1:
                            self.jv[p] = tuple(z * 0.95 for z in pos[own][2:4])
                elif held and me[p][0] > cu + 3.0 and run > 5.0:      # beaten forechecker: turn and come back through the middle
                    u, v, f, how = min(cu - 14.0, 20.0), v * 0.35, 1.04, "back"
                elif held and run > 5.0:                              # they are coming: everybody goes
                    f = 1.0
                out[p] = (u, v, f, how)
            two = [p for p in got if not self.isd(p) and me[p][0] < cu + 6.0]
            if two and pu > 52.0 and (hunt or info["fc"] == "aggressive"):      # second man in: he cuts off the wall pass
                p = min(two, key=lambda q: math.hypot(me[q][0] - cu, me[q][1] - cv))
                out[p] = (cu - 9.0, cv * 0.78 if abs(cv) > 8.0 else cv + 9.0 * s, 1.0, "press")
        elif pu > -BLUE and self.rush is None and own in foe and sum(1 for p in ids if me[p][0] < cu - 1.0) >= 4 and len(ids) >= 5:
            self.line_up(T, ids, me, foe, own, cu, cv, press, out)
        elif pu > -BLUE or (self.rush is not None and self.rush["side"] == opp(T)):
            self.retreat(T, ids, me, foe, own, pu, pv, cu, cv, out)
        else:
            low = {"passive": 0.34, "aggressive": 0.12}.get(info["dz"], 0.2)
            if len(ids) >= 5 and own in foe:
                self.layers(T, ids, me, foe, own, cu, cv, press, out)
            else:
                self.man(ids, me, foe, own, cover, press, low, zone=True)
        if n >= 3:
            self.guard(T, ids, me, foe, own, cu, cv, pu, pv, out)
        if n > m and pu > BLUE + 6.0 and not (own in foe and foe[own][2] < -9.0) and (self.battle is not None or self.mode != "carry" or min((math.hypot(z[0] - cu, z[1] - cv) for z in me.values()), default=99.0) < 7.0):
            # a man up and the puck is still being fought for in their end: the points hold the line, they do not back out
            pts = sorted((p for p in ids if p in out and out[p][3] != "press"), key=lambda p: (not self.isd(p), me[p][0]))[:2]
            pts.sort(key=lambda p: me[p][1])
            for p, v_ in zip(pts, (-15.0, 15.0) if len(pts) > 1 else (0.0,)):
                out[p] = (31.0, v_ + 0.25 * cv, 1.05, "zone")
                self.jv.pop(p, None)
        if n > m and pu > BLUE + 14.0 and own in foe and foe[own][2] > -14.0:      # a man up and they have it deep: two go in, not one
            fw = sorted((p for p in ids if not self.isd(p) and p in out and out[p][3] != "press"), key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv))
            if fw and math.hypot(me[fw[0]][0] - cu, me[fw[0]][1] - cv) < 45.0:
                out[fw[0]] = (cu - 8.0, cv * 0.76 if abs(cv) > 8.0 else cv + 9.0 * s, 1.0, "press")
        if self.fin is not None and self.due()[0] == opp(T):
            a = (self.B or {}).get("att") or {}
            b, S = a.get("blocker_id"), a.get("shooter_id")
            if a.get("outcome") == "BLOCKED" and b in me and S in foe:
                su, sv = self.fin["spots"].get(S) or (NET_X, 0.0)
                su, sv = -su, -sv
                if own == S:
                    su, sv = foe[S][0], foe[S][1]
                dn = math.hypot(su + NET_X, sv) or 1.0
                k = clamp(10.0 / dn, 0.12, 0.5)
                out[b] = (su + (-NET_X - su) * k, sv - sv * k, 1.0, "gap")
                self.jv.pop(b, None)
        for p in ids:
            if p in out:
                u, v, f, how = out[p]
                if pu > 2.0 - NET_X and how != "press":
                    u = max(u, 4.0 - NET_X)
                if pu > -62.0 and how != "press" and abs(v) < 6.5:      # the puck is out high: he fronts his man, he does not stand in his goalie's paint
                    u = max(u, 9.5 - NET_X)
                self.put(T, p, u, v, f, "def", 99.0)
                x, y, _f, _h = self.job[p]
                self.job[p] = (x, y, f, how)
            else:
                self.put(T, p, clamp(pu - 20.0, -80.0, 20.0), me[p][1] * 0.6, 0.95, "def", 99.0)

    def guard(self, T, ids, me, foe, own, cu, cv, pu, pv, out) -> None:
        """Nobody chases a man without the puck behind the net, and one man is always between the puck and the goal."""
        for p in ids:
            q = self.mark.get(p)
            if p in out and q in foe and q != own and foe[q][0] < 3.0 - NET_X and out[p][3] != "press":
                out[p] = (-83.5, clamp(foe[q][1], -8.0, 8.0), 1.0, "cover")      # he waits for him at the post
                self.jv.pop(p, None)
        if pu > 34.0:
            return
        if own in foe and math.hypot(foe[own][0] + NET_X, foe[own][1]) < 19.0 and foe[own][0] > -NET_X:
            for i, p in enumerate(sorted((p for p in ids if self.cool.get(p, 0.0) < self.pt), key=lambda p: math.hypot(me[p][0] - foe[own][0], me[p][1] - foe[own][1]))[:2]):
                if math.hypot(me[p][0] - foe[own][0], me[p][1] - foe[own][1]) < 24.0:      # the first takes his body, the second his stick
                    out[p] = (foe[own][0] - (1.5 if i == 0 else 0.0), foe[own][1] + (0.0 if i == 0 else 2.5 if me[p][1] > foe[own][1] else -2.5), 1.08, "press")
                    self.mark[p] = own
                    self.jv.pop(p, None)
            return
        free = [p for p in ids if p in out and out[p][3] != "press" and self.mark.get(p) != own]
        if not free:
            return
        if pu > -60.0:                                    # on the rush: the lane from the puck to the net
            def shuts(p: str, u: float, v: float) -> bool:
                k = (cu - u) / max(6.0, cu + NET_X)
                return u < cu - 5.0 and abs(v - cv * (1.0 - k)) < 9.0
            if any(p in out and shuts(p, *out[p][:2]) and me[p][0] < cu + 1.0 for p in ids if p in free):
                return
            p = min(free, key=lambda p: (0.0 if self.isd(p) else 9.0) + max(0.0, me[p][0] - cu + 8.0) * 1.5 + abs(me[p][1] - 0.4 * cv))
            u = max(min(cu - 15.0, out[p][0]), -80.0)
            k = (cu - u) / max(6.0, cu + NET_X)
            out[p] = (u, clamp(cv * (1.0 - k) * 0.8, -14.0, 14.0), 1.04, "back" if me[p][0] > cu - 4.0 else "gap")
            return
        if pu > -86.0 and abs(pv) < 12.0:
            return                                         # it is in the slot already: everybody plays the puck and the man
        if any(out[p][0] < -74.0 and abs(out[p][1]) < 8.0 and math.hypot(me[p][0] - out[p][0], me[p][1] - out[p][1]) < 14.0 for p in free):
            return
        p = min(free, key=lambda p: (0.0 if self.isd(p) else 7.0) + math.hypot(me[p][0] + 80.0, me[p][1]))
        out[p] = (-81.0, clamp(0.10 * pv, -4.0, 4.0), 1.0, "zone")
        self.jv.pop(p, None)

    def cushion(self, T: str, p: str, run: float) -> float:
        """The room a man needs to pick up the speed of somebody coming at him before he is level: the slower he is moving
        back himself, the more ice he must leave."""
        vd = max(0.0, -self.rel(T, *self.mt.pos[p][2:4])[0])
        if self.isd(p) and run > 4.0:
            run = max(run, 22.0)                          # he knows how fast that man will be coming in a second
        dv = max(0.0, run - vd)
        return min(26.0, 3.6 + 0.34 * dv + dv * dv / 13.0)

    def retreat(self, T, ids, me, foe, own, pu, pv, cu, cv, out) -> None:
        """Defending the rush. Men back hold a gap skating backward and stay inside; outnumbered, they give the shot to the
        goalie and take the pass. Everybody else comes back hard through the middle and finds a man."""
        info = self.team[T]
        aggr = {"aggressive": 0.8, "passive": 1.2}.get(info["dz"], 1.0)
        att = sorted((q for q in foe if q != own), key=lambda q: foe[q][0] - (0.0 if foe[q][0] < cu + 16.0 else -40.0))
        in_play = [q for q in att if foe[q][0] < cu + 18.0]
        run = max(0.0, -foe[own][2]) if own in foe else 0.0
        at = foe[own][0] if own in foe else pu            # where he is, not where he will be: a man still goal-side is not beaten
        back = sorted((p for p in ids if me[p][0] < at - (0.5 if self.isd(p) else 1.5)), key=lambda p: (not self.isd(p), abs(me[p][1] - cv)))
        gap = clamp(5.0 + 0.06 * (cu + 25.0) + 0.10 * max(0.0, run - 16.0), 3.8, 11.0) * aggr
        if len(back) > len(in_play) and cu < 14.0:        # as many back as are coming: stand up at the line, then stay on him
            gap = min(gap, 4.2 if cu > -40.0 else 3.0)
        base = max(at - 0.15 * run - gap, -80.0)
        taken = set()
        line = base                                       # the men back come down the ice as one line, not one after another
        pace = lambda q: (self.mt.pos[q][2], self.mt.pos[q][3] * 0.85) if q in self.mt.pos else (0.0, 0.0)  # noqa: E731
        if len(back) == 1 and in_play:                    # two on one, three on one: middle of the ice, stick in the lane
            p = back[0]
            q = min(in_play, key=lambda q: foe[q][0])
            key = (own, int(self.entry_t * 10))
            if getattr(self, "_two", (None,))[0] != key:      # he makes up his mind once: take the pass away and leave the shot, or step at the shooter
                self._two = (key, self.rng.random() < 0.55 + 0.35 * self.sk(p).get("dfr", 0.5))
                self.st["two_pass" if self._two[1] else "two_shot"] = self.st.get("two_pass" if self._two[1] else "two_shot", 0) + 1
            k = (0.42 if cu > -58.0 else 0.62) if self._two[1] else (0.36 if cu > -48.0 else 0.10)
            out[p] = (max(min(base, foe[q][0] + 4.0), -81.0) if self._two[1] or cu > -48.0 else max(at - 4.0, -81.0), clamp(cv + k * (foe[q][1] - cv), -15.0, 15.0), 1.0, "gap")
            self.mark[p] = q
            self.jv[p] = (pace(own)[0], 0.5 * pace(own)[1])
        elif back:
            p = min(back, key=lambda p: math.hypot(me[p][0] - base, me[p][1] - cv * 0.85) + (0.0 if self.isd(p) else 7.0))
            hold = me[p][0] + (1.5 if run < 9.0 else -0.4)                         # he lets the rush come to him; skating at it is how you get beaten
            base = max(min(base, at - self.cushion(T, p, run)), -80.0)
            out[p] = (min(base, hold) if at - me[p][0] < 26.0 and run > 8.0 else base, clamp(cv * 0.86, -31.0, 31.0), 1.0, "gap")      # inside shoulder: steer him wide
            self.mark[p] = own
            self.jv[p] = pace(own)
            back.remove(p)
            for p in back:
                q = min((q for q in in_play if q not in taken), key=lambda q: foe[q][0] + 0.5 * abs(foe[q][1] - me[p][1]), default=None)
                if q is None:
                    out[p] = (max(min(cu - 12.0 - 0.4 * run, -24.0), -78.0), clamp(-cv * 0.15, -8.0, 8.0), 0.95, "gap")
                    self.jv[p] = (pace(own)[0] if cu > -10.0 else 0.0, 0.0)
                    continue
                taken.add(q)
                qu, qv = foe[q][0] + 0.4 * foe[q][2], foe[q][1] + 0.4 * foe[q][3]
                lim = 21.0 if self.isd(p) else 30.0
                deep_ = min(qu - 4.0, cu - 3.0)
                if self.isd(p) and cu > -52.0 and deep_ > line - 9.0:
                    deep_ = min(deep_, line + 1.0) if qu > line - 3.0 else deep_
                deep_ = min(deep_, at - self.cushion(T, p, run))
                if self.isd(p) and at - me[p][0] < 24.0 and run > 9.0:
                    deep_ = min(deep_, me[p][0] - 0.4)          # he keeps his feet going back as long as they are coming
                out[p] = (max(deep_, -82.0), clamp(qv * 0.84, -lim, lim), 1.0, "gap")
                self.mark[p] = q
                self.jv[p] = pace(q)
        # the men behind the play
        late = sorted((p for p in ids if p not in out), key=lambda p: (not self.isd(p)) * 6.0 + math.hypot(me[p][0] - cu, me[p][1] - cv))
        free = [q for q in in_play if q not in taken and q not in [self.mark.get(p) for p in out]]
        nd = 0
        for i, p in enumerate(late):
            if self.isd(p) and (len(back) + (1 if out else 0) < 2 or not free):      # a defenceman gets back between the puck and his net first
                out[p] = (max(cu - 15.0 - 0.3 * run, -78.0), clamp(cv * 0.45 + (7.0 if nd else -7.0) * (1.0 if cv > 0 else -1.0), -16.0, 16.0), 1.04, "back")
                self.jv[p] = pace(own)
                nd += 1
            elif i == 0 and (not back and len(out) < 2 or math.hypot(me[p][0] - cu, me[p][1] - cv) < 14.0):
                out[p] = (max(cu - 5.0 - 0.25 * run, -86.0), cv * 0.88, 1.03, "chase")        # get to his inside shoulder from behind
            elif free:
                q = min(free, key=lambda q: math.hypot(foe[q][0] - me[p][0], foe[q][1] - me[p][1]) + 0.3 * foe[q][0])
                free.remove(q)
                out[p] = (max(foe[q][0] + 0.5 * foe[q][2] - 3.0, -80.0), (foe[q][1] + 0.4 * foe[q][3]) * 0.8, 1.0, "back")
                self.mark[p] = q
            else:                                          # nobody left to pick up: fill the middle in front of the net
                out[p] = (max(cu - 12.0 - 0.25 * run, -72.0), clamp(cv * 0.2, -6.0, 6.0), 1.0, "back")

    def line_up(self, T, ids, me, foe, own, cu, cv, press, out) -> None:
        """Everybody is back and they are coming through the middle zone: three layers. One forward steers the puck to a
        wall, two more shut the middle behind him, and the defencemen hold their own blue line."""
        w = 1.0 if cv >= 0 else -1.0
        Fs = [p for p in ids if not self.isd(p)] or ids
        first = min(Fs, key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv * 0.7) - (8.0 if self.spot.get(p) == (91, 0) else 0.0))
        self.spot[first] = (91, 0)
        press(first)
        u, v, f, how = out[first]
        out[first] = (u, v - 2.5 * w * (1.0 if abs(cv) < 30.0 else 0.0), f, how)      # from the inside: he can only go wide
        nz = str(info_.get("tac", {}).get("nz_scheme") or "hybrid") if (info_ := self.team[T]) else "hybrid"
        if nz == "trap":                                  # one man angles, four wait in the middle
            out[first] = (cu - 10.0, cv * 0.62, 0.95, "gap")
        mid = max(cu - {"trap": 21.0, "pressure": 10.0}.get(nz, 15.0), -46.0)
        hold = max(cu - {"trap": 33.0, "pressure": 22.0}.get(nz, 29.0), -BLUE - 1.0) if cu > -14.0 else max(cu - 9.0, -48.0)      # the line is theirs until he is on it
        F = [(mid, clamp(cv * 0.45 + 7.0 * w, -30.0, 30.0)), (mid - 3.0, clamp(cv * 0.30 - 13.0 * w, -24.0, 24.0))]
        D = [(hold, clamp(cv * 0.62 + 3.0 * w, -27.0, 27.0)), (hold - 3.0, clamp(cv * 0.25 - 13.0 * w, -20.0, 20.0))]
        rest = [p for p in ids if p != first]
        for p, (a, b) in self.fit(T, rest, F, D, 92).items():
            deep = min((foe[q][0] for q in foe if q != own and abs(foe[q][1] - b) < 16.0), default=99.0)
            if self.isd(p):
                if foe[own][0] - me[p][0] < 24.0 and foe[own][2] < -11.0:
                    a = min(a, me[p][0] - 0.4)
                    b = 0.5 * b + 0.5 * me[p][1]
                a = min(a, deep - 2.0) if deep > -60.0 else a      # nobody gets behind the defence
                a = min(a, foe[own][0] - 2.0 - self.cushion(T, p, max(0.0, -foe[own][2])))      # and nobody goes by it at full speed while it stands there
            out[p] = (a, b, 1.0, "gap")
            if cu > -10.0 or self.isd(p):
                self.jv[p] = ((1.0 if self.isd(p) and foe[own][0] - me[p][0] < 26.0 else 0.7) * self.mt.pos[own][2], 0.0) if (a - me[p][0]) * self.mt.dir(T, self.gc) * self.mt.pos[own][2] > 0.0 else (0.0, 0.0)
        near = min((p for p in rest if self.isd(p) and p in out), key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv), default=None)
        if near is not None and cu < -8.0 and math.hypot(me[near][0] - cu, me[near][1] - cv) < 20.0:      # steps up at the line
            out[near] = (min(cu - 4.0, foe[own][0] - self.cushion(T, near, max(0.0, -foe[own][2]))), cv * 0.93, 1.0, "gap")
            self.mark[near] = own
            self.jv[near] = tuple(z * 0.9 for z in self.mt.pos[own][2:4])

    def layers(self, T, ids, me, foe, own, cu, cv, press, out) -> None:
        """Own zone, five men in three layers: one on the puck, one behind him on the inside, one who never leaves the
        net front, and two in the slot who take the high men and the lanes. Every spot then slides onto the nearest attacker
        in its area, on the goal side, with the stick toward the puck."""
        w = 1.0 if cv >= 0 else -1.0
        d2 = {p: math.hypot(me[p][0] - cu, me[p][1] - cv) for p in ids}
        low = cu < -60.0
        slot = cu < -52.0 and abs(cv) < 18.0
        def cost(p: str) -> float:
            return d2[p] - (8.0 if self.mark.get(p) == own else 0.0) + ((0.0 if self.isd(p) else 5.0) if low else (14.0 if self.isd(p) and not slot else 0.0))
        first = min(ids, key=cost)
        press(first)
        self.mark = {p: q for p, q in self.mark.items() if p not in ids}
        self.mark[first] = own
        rest = [p for p in ids if p != first]
        if low:
            F = [(-69.0 + 0.25 * (cu + 80.0), cv * 0.62), (-66.0, -9.0 * w), (-50.0, 19.0 * w)]      # support, slot, strong-side point lane
            D = [(-82.0, clamp(cv * 0.06, -2.0, 2.0)), (-84.0, 15.0 * w)]
        else:
            F = [(-66.0, 5.0 * w), (-55.0, -15.0 * w), (-54.0, 16.0 * w)]
            D = [(-81.0, 6.5 * w), (-80.0, -7.5 * w)]
        if self.isd(first):
            D = D[:1]
        else:
            F = F[:2]
        how_ = str(self.team[T]["tac"].get("dz_struct") or "box+1")
        if how_ == "collapse":                            # everybody within reach of the net, the points are left alone
            F = [(u - 6.0, v * 0.72) for u, v in F]
        got = self.fit(T, rest, F, D, 93 if low else 94)
        free = [q for q in foe if q != own]
        free.sort(key=lambda q: math.hypot(foe[q][0] + NET_X, foe[q][1]))      # the most dangerous man is picked up first
        open_ = dict(got)
        for q in free:
            if not open_:
                break
            qu, qv = foe[q][0] + 0.35 * foe[q][2], foe[q][1] + 0.35 * foe[q][3]
            far = math.hypot(qu + NET_X, qv)
            p = min(open_, key=lambda p: math.hypot(open_[p][0] - qu, open_[p][1] - qv) + 0.35 * math.hypot(me[p][0] - qu, me[p][1] - qv))
            su, sv = open_[p]
            reach = math.hypot(su - qu, sv - qv)
            if reach > {"man": 36.0, "collapse": 20.0 if far < 30.0 else 9.0}.get(how_, 26.0 if far < 30.0 else 19.0):
                continue
            del open_[p]
            dn = max(far, 1.0)
            gs = 3.8 if far < 16.0 else 2.9 if far < 34.0 else (4.5 if how_ == "man" else 7.0)                  # body between him and the net, close
            tu, tv = qu + (-NET_X - qu) / dn * gs, qv - qv / dn * gs
            pd = math.hypot(cu - qu, cv - qv) or 1.0
            hs = 0.5 if far < 16.0 else 1.6
            tu, tv = tu + (cu - qu) / pd * hs, tv + (cv - qv) / pd * hs      # half a step into the passing lane
            k = 1.0 if far < 34.0 or how_ == "man" else 0.6
            out[p] = (su + (tu - su) * k, sv + (tv - sv) * k, 1.0, "cover")
            self.mark[p] = q
            if k == 1.0:
                self.jv[p] = tuple(self.mt.pos[q][2:4])
        for p, (u, v) in open_.items():
            out[p] = (u, v, 0.95, "zone")

    def man(self, ids, me, foe, own, cover, press, low, zone: bool = False) -> None:
        """Own zone: one man on the puck, everybody else picks up a man from the goal side; the net front is never empty."""
        todo = list(ids)
        att = sorted(foe, key=lambda q: math.hypot(foe[q][0] + NET_X, foe[q][1]))
        if own in foe:
            def cost(p):
                d = math.hypot(me[p][0] - foe[own][0], me[p][1] - foe[own][1])
                return d - (7.0 if self.mark.get(p) == own else 0.0) + (12.0 if zone and self.isd(p) and foe[own][0] > -52.0 else 0.0)
            p = min(todo, key=cost)
            press(p)
            self.mark[p] = own
            todo.remove(p)
            att.remove(own)
        pairs: List[Tuple[str, str, float]] = []
        for q in att:
            if not todo:
                break
            far = math.hypot(foe[q][0] + NET_X, foe[q][1])
            p = min(todo, key=lambda p: math.hypot(me[p][0] - foe[q][0], me[p][1] - foe[q][1]) - (9.0 if self.mark.get(p) == q else 0.0)
                    + (16.0 if zone and self.isd(p) and far > 45.0 else 0.0) + (8.0 if zone and not self.isd(p) and far < 15.0 else 0.0))
            todo.remove(p)
            pairs.append((p, q, far))
        gap_ = lambda p, q: math.hypot(me[p][0] - foe[q][0], me[p][1] - foe[q][1])      # noqa: E731
        for i in range(len(pairs)):                       # their men cross: they swap instead of chasing through each other
            for j in range(i + 1, len(pairs)):
                (p1, q1, f1), (p2, q2, f2) = pairs[i], pairs[j]
                if self.isd(p1) == self.isd(p2) and gap_(p1, q2) + gap_(p2, q1) + 4.0 < gap_(p1, q1) + gap_(p2, q2):
                    pairs[i], pairs[j] = (p2, q1, f1), (p1, q2, f2)
                    self.st["switch"] = self.st.get("switch", 0) + 1
        for p, q, far in pairs:
            cover(p, q, 0.12 if far < 22.0 else (low if far < 42.0 else low + 0.24), 1.0 if far < 34.0 else 0.92)
        if zone and own in foe:
            pick = {p: q for p, q in self.mark.items() if p in ids and q in foe and q != own}
            lone = [p for p in ids if self.mark.get(p) != own]
            house = [p for p in lone if p in pick and foe[pick[p]][0] < -62.0 and abs(foe[pick[p]][1]) < 13.0]
            if not house and lone:                       # nobody to cover in front: the man with the least to do guards the slot
                p = max(lone, key=lambda p: (math.hypot(foe[pick[p]][0] + NET_X, foe[pick[p]][1]) if p in pick else 99.0) - (18.0 if self.isd(p) else 0.0))
                d = min((q for q in lone if self.isd(q)), key=lambda q: abs(me[q][1]) + abs(me[q][0] + 78.0), default=p)
                if foe[own][0] < -62.0 and abs(foe[own][1]) > 14.0:
                    p = d                                # puck in a corner: a defenceman stays at the net
                self.job.pop(p, None)
                self.out_[p] = (-79.0 if p == d and self.isd(p) else -70.0, clamp(foe[own][1] * 0.14, -5.0, 5.0), 0.95, "zone")
                self.jv.pop(p, None)
            paint = sorted((p for p in lone if p in self.out_ and self.out_[p][0] < -77.0 and abs(self.out_[p][1]) < 9.0), key=lambda p: (not self.isd(p), abs(me[p][0] + 82.0) + abs(me[p][1])))
            for i, p in enumerate(paint[2:]):             # two in the paint is enough: the others stay in the lanes above it
                w = (1.0 if foe[own][1] >= 0 else -1.0) * (1.0 if i % 2 == 0 else -1.0)
                self.out_[p] = (-66.0, 9.0 * w, 0.95, "zone")
                self.jv.pop(p, None)

    def kill(self, T, ids, me, pu, pv, cu, cv, s, m, out, press) -> None:
        tac = str(self.team[T]["tac"].get("pk_style") or "balanced")
        if pu > -BLUE:                                   # puck outside: line up at the blue line, one man steers
            first = min(ids, key=lambda p: math.hypot(me[p][0] - cu, me[p][1] - cv) + (12.0 if self.isd(p) else 0.0))
            rest = [p for p in ids if p != first]
            if tac == "passive" and pu > 30.0:
                out[first] = (12.0, cv * 0.5, 0.8, "zone")
            else:
                press(first)
            row = [(min(pu - 22.0, -20.0), 18.0), (min(pu - 24.0, -22.0), -2.0), (min(pu - 22.0, -20.0), -20.0)][: len(rest)]
            for p, (u, v) in self.fit(T, rest, [], row, 62).items():
                out[p] = (u, v, 0.95, "gap")
            return
        sh = LP.PK_SHAPES["tri" if len(ids) == 3 else ("diamond" if self.team[opp(T)]["tac"].get("pp_shape") == "umbrella" else "box")]
        spots = [(u + clamp((pu + 60.0) * 0.10, -4.0, 4.0), v + clamp(pv * 0.42, -13.0, 13.0)) for u, v in sh]
        got = self.fit(T, ids, [q for q in spots if q[0] > -72.0], [q for q in spots if q[0] <= -72.0], 63)
        for p, (u, v) in got.items():
            out[p] = (u, v, 1.0, "box")
        d, p = min((math.hypot(got[q][0] - cu, got[q][1] - cv), q) for q in got)
        if d < {"aggressive": 26.0, "passive": 13.0}.get(tac, 19.0):
            # the nearest corner of the box steps out at him, no further than a stick length past his spot's leash, and drops back in
            u, v = got[p]
            k = min(1.0, {"aggressive": 15.0, "passive": 6.0}.get(tac, 10.0) / max(d, 1.0))
            gx, gy = cu + (-NET_X - cu) * 0.12, cv * 0.88
            out[p] = (u + (gx - u) * k, v + (gy - v) * k, 1.0, "box")

    def body_up(self, pid: str, st: List[float], t: Dict[str, Any]) -> None:
        """A defender standing in his way is really in his way: he is stopped or steered off, he does not skate through him."""
        for q in self.ice(opp(self.side or "home")):
            if self.cool.get(q, 0.0) > self.pt + 0.35 or self.mt.agent(q)["down"] > self.pt:
                continue                                       # beaten a moment ago
            b = self.mt.pos[q]
            dx, dy = b[0] - st[0], b[1] - st[1]
            d = math.hypot(dx, dy)
            if d > 4.6 or d < 0.01:
                continue
            nx, ny = dx / d, dy / d
            vn = st[2] * nx + st[3] * ny
            rel_ = vn - (b[2] * nx + b[3] * ny)
            if vn > 0.0 and rel_ > 0.0:
                k = clamp((4.6 - d) / 1.6, 0.0, 1.0) * clamp(0.85 + 0.5 * (self.sk(q).get("str", 0.5) - t.get("str", 0.5)), 0.5, 1.0)
                st[2] -= nx * rel_ * k
                st[3] -= ny * rel_ * k
                b[2] += nx * rel_ * k * 0.25
                b[3] += ny * rel_ * k * 0.25

    # ── skating
    def move(self, dt: float) -> None:
        mt = self.mt
        pt = self.pt
        hurry_back = opp(self.rush["side"]) if self.rush is not None and self.rush["a"] > self.rush["d"] and self.due()[0] != self.rush["side"] else None
        for side in SIDES:
            pep = self.team[side].get("pep", 1.0)
            if self.ice(side):
                mt.onice_for(self.ice(side)[0], self.gc)
            for pid in self.ice(side):
                st, a, t = mt.pos[pid], mt.agent(pid), self.sk(pid)
                if self.battle and pid in self.battle["who"]:
                    self.grind(pid, st, a, pt, dt)
                    continue
                if a["down"] > pt:
                    st[2] *= 1.0 - 2.2 * dt
                    st[3] *= 1.0 - 2.2 * dt
                    steer(st, st[0] + st[2], st[1] + st[3], dt, 6.0, 4.0, 4.0)
                    continue
                x, y, f, how = self.job.get(pid) or (st[0], st[1], 0.5, "idle")
                if self.battle and pid in (self.battle.get("call") or ()):
                    x, y, f, how = self.battle["at"][0], self.battle["at"][1], 1.0, "race"
                if self.after is not None and pid == self.after[0] and self.after[1] in mt.pos:
                    v_ = mt.pos[self.after[1]]
                    k_ = -0.12 if self.last_man() else 0.25    # he is beaten and coming from behind, or he steps into him
                    x, y, f, how = v_[0] + k_ * v_[2], v_[1] + k_ * v_[3], 1.12 if self.last_man() and math.hypot(v_[0] - st[0], v_[1] - st[1]) > 9.0 else 1.0, "chase"
                if self.keep[opp(side)] >= 4 and how != "chase":      # run around in their own end: the legs go
                    f *= 0.95 if self.keep[opp(side)] < 8 else 0.90
                if pid == self.owner:
                    x, y, f = self.lane_of(pid)
                    how = "puck"
                    if max(self.shadow.values(), default=0.0) > 0.5:      # a man on his hip costs him a stride
                        f *= 0.80 + 0.12 * t.get("str", 0.5)
                ph_ = t.get("phase", 0.0)
                far_ = math.hypot(self.puck[0] - st[0], self.puck[1] - st[1])
                if how in ("att", "zone", "gap", "cover", "back", "puck"):      # no two men skate at the same pace, and nobody at one pace
                    f *= 1.0 + 0.07 * math.sin(pt * (0.7 + 0.12 * (ph_ % 3.0)) + ph_ * 2.3)
                    if far_ > 48.0 and how in ("att", "zone"):
                        f *= 0.86                              # away from it he coasts and reads
                if pid == self.owner and self.fk is None and far_ < 8.0 and self.battle is None:
                    sp_ = math.hypot(st[2], st[3])
                    if sp_ > 12.0:                             # carves his way up the ice, he does not run on rails
                        n_ = self.near(opp(side), st[0], st[1])[0]
                        am = (4.6 if n_ > 14.0 else 2.6) * (0.6 + 0.8 * t.get("agi", 0.5)) * math.sin(pt * 2.1 + ph_ * 3.0)
                        x, y = clampxy(x - st[3] / sp_ * am, y + st[2] / sp_ * am)
                elif how in ("att", "back") and far_ > 14.0 and math.hypot(x - st[0], y - st[1]) > 14.0:
                    sp_ = math.hypot(st[2], st[3])
                    if sp_ > 13.0:                             # everybody else comes in on a curve as well
                        am = 3.4 * math.sin(pt * 0.8 + ph_ * 5.0)
                        x, y = clampxy(x - st[3] / sp_ * am, y + st[2] / sp_ * am)
                if how in ("zone", "gap", "back", "att", "cover") and pid != self.owner:      # feels where his mates are and gives them room
                    px_ = py_ = 0.0
                    for z in self.ice(side):
                        if z == pid or z == self.owner or z not in mt.pos:
                            continue
                        zx, zy = st[0] - mt.pos[z][0], st[1] - mt.pos[z][1]
                        dz_ = math.hypot(zx, zy)
                        r_ = 20.0 if far_ > 34.0 and how in ("att", "back") else 12.0      # far from the puck they come in lanes
                        if 0.1 < dz_ < r_:
                            k_ = (r_ - dz_) * (0.5 if how == "cover" else 1.1)
                            px_ += zx / dz_ * k_
                            py_ += zy / dz_ * k_
                    if px_ or py_:
                        x, y = clampxy(x + px_, y + py_)
                d = math.hypot(x - st[0], y - st[1])
                net_ = how == "att" and abs(self.rel(side, st[0], st[1])[0] - 81.0) < 7.0 and abs(st[1]) < 9.0
                if (how == "zone" or net_) and d < 6.0:   # sets his feet, then slides a few feet to a better spot every couple of seconds
                    n = int(pt / (1.7 + 0.5 * (t.get("phase", 0.0) % 1.0)) + t.get("phase", 0.0))
                    h = (n * 2.399 + t.get("phase", 0.0)) % 6.283
                    x, y = clampxy(x + 2.6 * math.cos(h), y + 3.0 * math.sin(h))
                    f = min(f, 0.45)
                elif how == "att" and d < 8.0:
                    f = min(f, 0.8)
                if how == "gap" and side != self.side and self.owner in mt.pos and self.isd(pid) and self.rel(side, st[0], st[1])[0] > self.rel(side, *mt.pos[self.owner][:2])[0] - 6.0:
                    f *= 1.10                              # nearly level with him: he turns and runs
                elif hurry_back == side and how in ("back", "chase", "gap"):
                    f *= 1.05
                elif how == "back":
                    f *= 1.12
                dig = 1.35 if how == "back" and side != self.side else 1.0      # the turnaround: hard crossovers, not a wide loop
                vtop = t.get("vtop", 30.0) * pep * (1.0 - 0.11 * mt.tired(pid, self.gc))
                back = how == "gap" and d < 16.0 or (how in ("cover", "zone") and d < 13.0)
                if side != self.side and self.isd(pid) and how in ("gap", "zone", "cover", "def"):
                    # last men back: chest to the play, skating backward, until somebody is past him or he is far out of position
                    ru, rv = self.rel(side, st[0], st[1])
                    cu = self.rel(side, *self.puck)[0]
                    was = a.get("bk", False)
                    a["bk"] = back = cu - ru > (-1.0 if was else 3.0) and d < (30.0 if was else 24.0) and abs(rv) < 39.0
                v = vtop * f * (0.96 if back and how == "gap" else 1.0) * (0.72 if self.caught.get(pid, 0.0) > pt else 1.0) * (0.55 if self.slow.get(pid, 0.0) > pt else 1.0)
                wind = 0.62 if pid == self.owner and self.rel(side, st[0], st[1])[0] < BLUE and self.near(opp(side), st[0], st[1])[0] > 14.0 and self.fk is None else 1.0      # nobody on him: he builds his speed up the ice
                hard = steer(st, x, y, dt, max(5.0, v), t.get("a0", 20.0) * dig * wind, t.get("turn", 20.0) * dig, arrive=how not in ("race", "press", "chase", "back", "recv", "puck", "fin"), tv=self.jv.get(pid))
                fk = self.fk
                if fk is not None and pid == fk["pid"]:
                    if pid != self.owner or pt - fk["t0"] > 0.75:
                        self.fk = None
                    elif fk["beat"] and pt - fk["t0"] > 0.22 and not fk.get("go"):      # and now the other way, past him
                        fk["go"] = True
                        mt.pose(pid, {"toe_drag": MV.TOE_DRAG, "between_legs": MV.BETWEEN, "spin": MV.SPIN}.get(fk.get("name"), MV.DEKE_ACROSS), 0.42)
                        st[2], st[3] = 0.25 * st[2] + 0.80 * fk["sp"] * math.cos(fk["a"]), 0.25 * st[3] + 0.80 * fk["sp"] * math.sin(fk["a"])
                        hard = True
                elif fk is not None and pid == fk["q"] and fk["beat"] and pt - fk["t0"] < 0.30:      # he bites
                    own_ = mt.pos.get(fk["pid"])
                    if own_ is not None:
                        h_ = math.atan2(st[1] - own_[1], st[0] - own_[0]) + fk["s"] * 1.5
                        st[2] += 34.0 * dt * math.cos(h_)
                        st[3] += 34.0 * dt * math.sin(h_)
                if pid == self.owner:
                    self.body_up(pid, st, t)
                spd = math.hypot(st[2], st[3])
                if hard:
                    mt.snow(pid)
                look = math.atan2(self.puck[1] - st[1], self.puck[0] - st[0])
                if (back or spd < 6.0) and pid != self.owner:
                    want = look
                elif how == "recv" and self.mode == "pass":    # opens up: shoulders and stick turn to the passer while he keeps going
                    go_ = math.atan2(st[3], st[2])
                    want = go_ + clamp((look - go_ + math.pi) % (2.0 * math.pi) - math.pi, -1.25, 1.25)
                else:
                    want = math.atan2(st[3], st[2]) if spd > 1.0 else a["face"]
                a["face"] = turn_to(a["face"], want, 7.0, dt)
                bw = spd > 4.0 and math.cos(a["face"]) * st[2] + math.sin(a["face"]) * st[3] < -0.3 * spd
                push = spd > 11.0 and (how in ("race", "chase", "press") or spd < v * 0.86 or (pt * 0.62 + ph_) % 1.0 < 0.62)      # a few strides, then he rides it
                mt.pose(pid, P_BACK if bw else (P_STOP if hard else (P_STRIDE if push else P_GLIDE)), 0.0)
                self.manner(pid, side, st, spd, how, d, bw, far_, a, t)
        mt.spread([p for s in SIDES for p in self.ice(s)], self.owner)

    def manner(self, pid: str, side: str, st: List[float], spd: float, how: str, d: float, bw: bool, far: float, a: Dict[str, Any], t: Dict[str, Any]) -> None:
        """The small things: shielding the puck, tying a man up, a stick in the lane, a look over the shoulder, asking for it."""
        mt, pt = self.mt, self.pt
        if a["until"] > pt:
            return
        mine = side == self.side
        beat = (pt * 0.5 + t.get("phase", 0.0)) % 1.0
        code = None
        if pid == self.owner:
            nr, nq = self.near(opp(side), st[0], st[1])
            if nr < 5.5 and spd < 14.0:
                code = MV.SHIELD
            elif nr < 7.5 and spd > 17.0:
                code = MV.ONE_HAND
        else:
            nr, nq = self.near(opp(side), st[0], st[1])
            u, v = self.rel(side, st[0], st[1])
            if spd < 9.0 and mine and 76.0 < u < 87.0 and abs(v) < 8.0:
                code = MV.SCREEN
            elif spd < 9.0 and not mine and nr < 4.8 and u < -68.0 and abs(v) < 14.0:
                code = MV.BOX_OUT
                if pt - getattr(self, "_crease", -99.0) > 8.0:
                    self._crease = pt
                    if self.infraction("crease", pid, nq):
                        return
            elif spd < 10.0 and not mine and how in ("cover", "zone", "box", "gap") and far < 32.0 and beat < 0.62:
                code = MV.LANE_STICK
            elif mine and self.mode == "carry" and u > BLUE and nr > 9.0 and spd < 12.0 and far < 48.0 and beat < 0.28:
                code = MV.CALL
            elif self.mode == "loose" and spd > 15.0 and far > 7.0 and how in ("race", "chase", "recv") and self.isd(pid) and beat < 0.4 and u < 0.0:
                code = MV.SHOULDER_CHECK
            elif how == "press" and far < 9.0 and spd > 8.0:
                code = MV.REACH
        if code is not None:
            mt.pose(pid, code, 0.28)

    def grind(self, pid: str, st: List[float], a: Dict[str, Any], pt: float, dt: float) -> None:
        """Two men on the wall. One is against the glass with the puck in his feet, the other leans, shoves and digs for it."""
        b = self.battle
        k = pt - b["t0"]
        i = b["who"].index(pid)
        nx, ny, tx, ty = b["n"][0], b["n"][1], b["tx"], b["ty"]
        if i == 0:                                             # the pair works its way along the boards
            b["at"] = clampxy(b["at"][0] + tx * b["drift"] * dt, b["at"][1] + ty * b["drift"] * dt)
        bx, by = b["at"]
        push = max(0.0, math.sin(k * 5.2)) ** 3
        sway = math.sin(k * 3.1 + i * 1.7)
        off = (1.1 - 0.5 * push) if i == 0 else (4.6 - 1.7 * push)
        side = (0.8 if i == 0 else -0.9) * sway
        if i > 1:                                              # the men who came to help: one on each side, digging
            off, side = 3.0 - 1.2 * push, (4.6 if i == 2 else -4.8) + 0.6 * sway
        steer(st, bx - nx * off + tx * side, by - ny * off + ty * side, dt, 11.0, 34.0, 30.0)
        toward = math.atan2(ny, nx)
        a["face"] = turn_to(a["face"], toward + (0.55 * sway if i == 0 else 0.25 * sway), 9.0, dt)
        beat = int(k / 0.55) % 4
        self.mt.pose(pid, (MV.PINNED, MV.SHIELD, MV.KICK, MV.DIG)[beat] if i == 0 else (MV.LEAN, MV.SHOVE, MV.DIG, MV.STICK_LIFT)[beat], 0.12)
        if i == 1 and pt >= b["bang"]:                              # into the glass
            b["bang"] = pt + self.rng.uniform(0.7, 1.2)
            self.mt.fx.append(["thump", pid, b["who"][0]])

    def lane_of(self, pid: str) -> Tuple[float, float, float]:
        """The carrier's line: toward where he wants to go, around whoever is in the way."""
        T = self.side or "home"
        st = self.mt.pos[pid]
        u, v = self.rel(T, st[0], st[1])
        if self.aim is None:
            self.aim = self.plan_aim(T, pid, u, v)
        au, av = self.aim
        if math.hypot(au - u, av - v) < 6.0:
            self.aim = None if not (self.fin and pid == self.due()[1]) else self.aim
        base = math.atan2(av - v, au - u)
        opps = [(*self.rel(T, *self.mt.pos[q][:2]), self.cool.get(q, 0.0) > self.pt) for q in self.ice(opp(T))]
        old = self.mt.agent(pid).get("head")
        best, ang = -1e9, base
        reach = clamp(math.hypot(au - u, av - v), 5.0, 14.0)
        keep_out = not self.look_on(T)
        wall_of = sum(1 for q in self.ice(opp(T)) for a_, b_ in [self.rel(T, *self.mt.pos[q][:2])] if a_ > u + 1.0 and abs(b_) < 20.0)
        funnel = u > 5.0 and wall_of >= 1 and not (self.odd(T) and self.look_on(T))      # somebody holds the middle: the way in is outside
        for off in (0.0, 0.38, -0.38, 0.8, -0.8, 1.35, -1.35):
            a = base + off
            x, y = u + reach * math.cos(a), v + reach * math.sin(a)
            if abs(y) > 39.5 or abs(x) > 97.5:
                continue
            free = min((seg_dist(u, v, x, y, ox, oy)[0] + (4.0 if beat else 0.0) for ox, oy, beat in opps), default=12.0)
            sc = 1.15 * math.cos(off) + 0.95 * min(free, 9.0) / 9.0
            if old is not None:
                sc += 0.35 * math.cos(a - old)
            if keep_out and x > 54.0 and abs(y) < 19.0 and x < 88.0 and abs(y) <= abs(v) + 3.0:
                sc -= 0.1 if free > 5.0 else 0.9          # inside when it is open, never through a man
            elif funnel and x > 30.0 and x < 88.0 and abs(y) < min(20.0, 8.0 + 0.4 * (x - 30.0)) and abs(y) <= abs(v) + 1.0:
                sc -= 0.1 if free > 6.0 else (0.8 if keep_out else 0.45)
            if sc > best:
                best, ang = sc, a
        self.mt.agent(pid)["head"] = ang
        x, y = u + reach * math.cos(ang), v + reach * math.sin(ang)
        pu = self.rel(T, *self.puck)[0]
        if pu < BLUE and x > BLUE - 8.0 and self.ahead(T, pid):     # wait for the tag-up: hold the line
            x = min(BLUE - 9.0, u - 2.0) if u > BLUE - 12.0 else BLUE - 9.0
            y = v + math.copysign(10.0, v if abs(v) > 1 else 1.0) * (-1.0 if abs(v) > 30 else 1.0)
            if self.short(opp(T)):
                x = u - 9.0                                    # a man up: he turns back, lets them all come out and starts again
        elif pu >= BLUE and x < BLUE + 3.0:
            x = BLUE + 4.0
        if self.solo is not None and self.solo["S"] == pid and self.solo["T"] == T or self.alone(T, pid) and not self.last_man() and pu > -5.0 and not (pu < BLUE and self.ahead(T, pid)):      # all alone: full speed until he shoots
            return (*self.ab(T, min(88.0, u + 24.0), v * 0.55), 1.08)
        d, _q = self.near(opp(T), st[0], st[1])
        if self.last_man() and T != (self.B["pen"] or {}).get("side"):
            return (*self.ab(T, x, y), 1.0 if u < 34.0 else 0.90)      # he settles it down to shoot, and that is when he is caught
        f = 0.88 if -30.0 < u < 40.0 else (0.74 if u > 40 else 0.78)      # nobody is as fast with the puck as without it
        if self.rush is not None and self.rush["side"] == T:
            f = 1.04 if self.rush["d"] == 0 else (0.90 if u < 58.0 else 0.88) if self.odd(T) else 0.84 if u < 58.0 else 0.78
        if d < 8.0:
            f = min(1.0, f + 0.14)
        if self.changing == pid:
            f = 0.8
        elif 4.0 < u < BLUE - 1.0 and self.way.get(T, ("",))[0] == "dump" and d > 7.0 and not self.odd(T) and not self.runner(T, pid, u):
            f *= 0.62                                      # he holds up until somebody is level with him to chase it
        elif -45.0 < u < BLUE - 4.0 and not self.odd(T) and d > 12.0:      # nobody with him: he waits a stride for the others
            with_ = sum(1 for q in self.ice(T) if q != pid and self.rel(T, *self.mt.pos[q][:2])[0] > u - 14.0)
            if with_ < 2:
                f *= 0.72
        X, Y = self.ab(T, x, y)
        return X, Y, f

    def ahead(self, T: str, own: Optional[str]) -> bool:
        return any(p != own and self.rel(T, *self.mt.pos[p][:2])[0] > BLUE + 0.5 and self.mt.loose_line.get(p, -1.0) <= self.gc for p in self.ice(T))

    def plan_aim(self, T: str, pid: str, u: float, v: float) -> Tuple[float, float]:
        t = self.sk(pid)
        fin = self.fin
        if fin is not None and T == self.due()[0]:
            if pid in fin["spots"]:
                return fin["spots"][pid]
        s = 1.0 if v >= 0 else -1.0
        r = self.rng
        if u < -BLUE:
            if u < -80.0:
                d_, q_ = self.near(opp(T), *self.mt.pos[pid][:2])
                if q_ is not None and d_ < 40.0 and abs(v) < 24.0:      # away from the first man, behind the net when he comes down this side
                    fu, fv = self.rel(T, *self.mt.pos[q_][:2])
                    if fv * s > abs(v) - 2.0 or fu > u + 4.0 and fv * s > 0.0:
                        self.st["wheel"] = self.st.get("wheel", 0) + 1
                        return (-95.0, 0.0) if abs(v) > 7.0 else (-84.0, -s * 28.0)
                return (-84.0, s * 30.0) if abs(v) > 8 or r.random() < 0.6 else (-84.0, -s * 26.0)
            return self.open_lane(T, u, v, -10.0, 33.0)
        if self.last_man() and self.side != (self.B["pen"] or {}).get("side"):      # alone, and somebody is about to haul him down
            return (84.0, t.get("habit_v", 1.0) * 3.0) if u > 20.0 else (62.0, s * min(abs(v), 12.0))
        if self.odd(T) and self.look_on(T):               # numbers: go at the net, and stay wide enough to make them choose
            d = (self.rush or {}).get("d", 1)
            if d == 0:
                return (84.0, t.get("habit_v", 1.0) * 3.0) if u > 30.0 else (62.0, s * min(abs(v), 12.0))
            return (max(u + 12.0, 72.0), s * (13.0 if u < 50.0 else 9.0))
        if u < BLUE:
            return self.open_lane(T, u, v, min(54.0, u + 34.0), 31.0)
        if u < 66.0 and not self.odd(T) and not self.alone(T, pid) and self.lonely(T, pid):
            self.st["wait_up"] = self.st.get("wait_up", 0) + 1
            return (clamp(u + 3.0, 36.0, 60.0), s * 34.0)      # nobody with him: to the wall, and he holds it until somebody is
        if self.isd(pid) and u < 50.0:
            return (r.uniform(30.0, 38.0), clamp(v + r.uniform(-20.0, 20.0), -30.0, 30.0))
        foes = [self.rel(T, *self.mt.pos[q][:2]) for q in self.ice(opp(T)) if self.cool.get(q, 0.0) < self.pt + 0.4]
        crowd = self.crowd(T, u, v)
        mates = sum(1 for q in self.ice(T) if q != pid and self.rel(T, *self.mt.pos[q][:2])[0] > u - 6.0)
        if len(self.ice(T)) > len(self.ice(opp(T))) and 44.0 < u < 86.0 and abs(v) > 11.0 and not self.odd(T):
            return (clamp(67.0 + r.uniform(-5.0, 5.0), 58.0, 74.0), s * r.uniform(19.0, 26.0))      # a man up he stays at the dot, where the shot is
        if self.nurse(T):
            return r.choice([(80.0, s * 34.0), (95.5, s * 6.0), (64.0, s * 35.0), (50.0, s * 33.0)])      # the clock is his friend: corners and walls
        if u < 86.0 and (self.odd(T) or pid in self.banked() or r.random() < 0.4) and crowd <= (1 if mates and u > 70.0 and (self.odd(T) or t.get("dek", 0.5) > 0.78 or r.random() < 0.3) else 0):      # one man to beat and help coming: take it to the net. Never one against three
            for gv in (s * 6.0, -s * 4.0):
                gap = min((seg_dist(u, v, 80.0, gv, *self.rel(T, *self.mt.pos[q][:2]))[0] for q in self.ice(opp(T)) if self.cool.get(q, 0.0) < self.pt + 0.4), default=12.0)
                if gap > 4.6 - 0.8 * t.get("dek", 0.5):
                    self.st["drive"] = self.st.get("drive", 0) + 1
                    return (80.0, gv)
        if u < 80.0 and abs(v) > 20.0 and pid in self.banked() and min((math.hypot(a - 67.0, b - s * 15.0) for a, b in foes), default=20.0) > 10.0:      # the dot is empty: off the wall to it
            return (clamp(u + 5.0, 50.0, 72.0), s * 15.0)
        # nothing there: hold it on the outside and make them chase. Half wall, corner, behind the net, back up top
        self.st["outside"] = self.st.get("outside", 0) + 1
        opts = [((80.0, s * 33.0), 0.9), ((95.5, s * 4.0), 0.5 + 0.7 * t.get("vis", 0.5)), ((62.0, s * 33.0), 1.1), ((48.0, s * 20.0), 0.3 + 0.5 * t.get("ctl", 0.5)),
                ((70.0, s * 29.0), 0.8 + 0.4 * t.get("dek", 0.5))]
        opts = [(q, w * (0.15 if math.hypot(q[0] - u, q[1] - v) < 12.0 else 1.0)) for q, w in opts]
        return r.choices([q for q, _w in opts], weights=[w for _q, w in opts], k=1)[0]

    def lonely(self, T: str, pid: str) -> bool:
        """He is in their end and none of his mates is, with two or more of them back."""
        if sum(1 for q in self.ice(opp(T)) if q in self.mt.pos and self.rel(T, *self.mt.pos[q][:2])[0] > BLUE) < 2:
            return False
        return not any(q != pid and q in self.mt.pos and self.rel(T, *self.mt.pos[q][:2])[0] > BLUE + 1.0 for q in self.ice(T))

    def crowd(self, T: str, u: float, v: float) -> int:
        """How many of them stand between here and the net."""
        n = 0
        for q in self.ice(opp(T)):
            if self.cool.get(q, 0.0) >= self.pt + 0.4 or q not in self.mt.pos:
                continue
            a, b = self.rel(T, *self.mt.pos[q][:2])
            n += u - 1.0 < a < NET_X + 1.0 and abs(b - v * (NET_X - a) / max(6.0, NET_X - u)) < 9.0
        return n

    def open_lane(self, T: str, u: float, v: float, to: float, lim: float) -> Tuple[float, float]:
        """The emptiest way up the ice: looks at five lanes and takes the one with the fewest men in it."""
        foes = [(a + 0.3 * c, b + 0.3 * d) for q in self.ice(opp(T)) for a, b in [self.rel(T, *self.mt.pos[q][:2])] for c, d in [self.rel(T, *self.mt.pos[q][2:4])]]
        best = None
        for w in (-lim, -lim * 0.5, 0.0, lim * 0.5, lim):
            free = min((seg_dist(u, v, to, w, a, b)[0] for a, b in foes if a > u - 3.0), default=20.0)
            c = min(free, 16.0) - 0.16 * abs(w - v) - (2.0 if w == 0.0 else 0.0) + self.rng.uniform(0.0, 1.5)
            if u < 0.0 and abs(w) < 20.0:                  # bodies in the middle of the rink in front of him: up the boards
                c -= 5.0 * sum(1 for a, b in foes if u < a < u + 36.0 and abs(b - w * 0.6) < 15.0)
            if best is None or c > best[0]:
                best = (c, w)
        return to, best[1]

    # ── the puck carrier
    def lane_clear(self, T: str, x: float, y: float, late: float = 0.15) -> float:
        best = 30.0
        for q in self.ice(opp(T)):
            st = self.mt.pos[q]
            d, a = seg_dist(self.puck[0], self.puck[1], x, y, st[0] + st[2] * late, st[1] + st[3] * late)
            if a > 0.04:
                best = min(best, d)
        return best

    def lead(self, q: str, pw: float) -> Tuple[float, float, float]:
        """Pass to where he is going, not where he is."""
        st = self.mt.pos[q]
        t = 0.0
        x, y = st[0], st[1]
        for _ in range(3):
            d = math.hypot(x - self.puck[0], y - self.puck[1])
            t = d / pw
            x, y = st[0] + st[2] * t * 0.9, st[1] + st[3] * t * 0.9
        w = wall(x, y, 3.0)
        if w is not None:
            x, y = w[0], w[1]
        return x, y, t

    def options(self, T: str) -> List[Tuple[float, str, float, float]]:
        """(value, mate, chance it gets there, lane) for every teammate."""
        own = self.owner
        me = self.sk(own)
        pu, pv = self.rel(T, *self.puck)
        X, _S = self.due()
        hot = T == X and self.left() < 9.0
        out = []
        face = self.mt.agent(own)["face"]
        near_me = self.near(opp(T), *self.mt.pos[own][:2])[0]
        n_up = len(self.ice(T)) > len(self.ice(opp(T)))
        front = self.net_front(T, own) is not None
        held_ = self.pt - self.held
        nurse = self.nurse(T)
        bank_ = self.banked() if pu > BLUE else {}
        ready = {q for q, rows in bank_.items() if any((r.get("att") or {}).get("outcome") in ("SAVED", "MISSED") for r in rows)}      # a shot of his own to come, and it gets through
        todo = self.helpers()
        for q in self.ice(T):
            if q == own or self.mt.agent(q)["down"] > self.pt:
                continue
            st = self.mt.pos[q]
            d = math.hypot(st[0] - self.puck[0], st[1] - self.puck[1])
            if d < (11.5 if pu > BLUE else 9.0) or d > (64.0 if pu < 0.0 and self.short(opp(T)) else 110.0):
                continue                                       # with a man more nobody throws it the length of the ice
            x, y, _t = self.lead(q, 62.0)
            qu, qv = self.rel(T, x, y)
            if pu < BLUE and (self.rel(T, st[0], st[1])[0] > BLUE - 0.5 or qu > BLUE and self.ahead(T, q)):
                continue
            if pu >= BLUE and qu < BLUE + 2.0:
                continue
            if through_net(self.puck[0], self.puck[1], x, y):
                continue
            if qu > 54.0 and qu < NET_X and abs(qv) < 18.5 and not (q == _S and T == X) and q not in ready and q not in todo and not (n_up and self.rng.random() < 0.03) and not (self.gc - self.entry_t < 5.0 and self.odd(T)):
                continue                                       # that is a pass for a shot, and it is not his to take: work it on the outside until it is
            free, _w = self.near(opp(T), x, y)
            lane = self.lane_clear(T, x, y)
            su_ = self.rel(T, st[0], st[1])[0]
            if pu < BLUE and qu > BLUE - 1.0:
                rq_ = self.rel(T, st[2], st[3])[0]
                share_ = clamp((BLUE - pu) / max(1.0, qu - pu), 0.0, 1.0)      # how far along its way the puck is when it crosses
                if su_ + rq_ * share_ * d / 62.0 > BLUE - 1.5:
                    continue
            if pu < BLUE and qu < pu - 10.0:               # back only to a man who is coming, or who is all alone, and never into his own end
                run_ = self.rel(T, st[2], st[3])[0]
                deep_ = pu < -58.0 and self.isd(q)         # over to his partner behind the goal line
                if not deep_ and not (run_ > 6.0 and pu - su_ < 30.0 and lane > 3.0 and pu > -BLUE) and not (free > 15.0 and lane > 6.0 and pu - qu < 24.0 and qu > (-BLUE - 4.0 if pu > -BLUE else pu - 14.0) and not self.short(T)):
                    continue
            if -4.0 < pu < BLUE and qu < pu - 8.0 and d > 40.0:
                continue                                       # from the front of the rush nobody throws it back across the ice
            if pu >= BLUE and su_ < BLUE + 0.5:
                continue                                       # he is standing outside: that pass takes it out of the zone
            home = pu < -BLUE and not hot
            if home:                                           # out of his own end: where their sticks will be, not where they are now
                lane = min(lane, self.lane_clear(T, x, y, 0.5))
            behind = math.cos(math.atan2(y - self.puck[1], x - self.puck[0]) - face)
            sees = 1.0 if behind > -0.2 else 0.35 + 0.6 * me.get("vis", 0.5)
            wide = abs(qv - pv) > 25.0 and abs(qu - pu) < 30.0
            p = sig(-1.25 + 0.60 * min(lane, 7.0) + 0.16 * min(free, 12.0) + 2.6 * (me.get("pas", 0.5) - 0.5) - 0.021 * max(0.0, d - 20.0) - (0.7 if wide else 0.0))
            if pu < 4.0 and qu < 12.0 and free < 9.0 and not hot and d > 12.0:
                continue                                       # on the way out nobody passes to a covered man
            if home:                                           # a breakout pass is a safe one or it is not made
                if lane < (3.0 if near_me < 8.0 else 4.6) or p < (0.60 if near_me < 8.0 else 0.70):
                    continue
                if abs(qv) < 15.0 and qu < -42.0 and (lane < 7.0 or free < 11.0) or pu < -60.0 and qu < -60.0 and qv * pv < 0.0 and lane < 7.5:
                    continue                                   # never through the middle in front of his own net unless it is wide open
                if qv * pv < 0.0 and abs(qv) > 4.0 and abs(pv) > 4.0:
                    cross = pu + (qu - pu) * abs(pv) / (abs(pv) + abs(qv))
                    if -89.0 < cross < -54.0 and (lane < 12.0 or free < 16.0 or near_me < 12.0):
                        continue                               # across the front of his own net: he keeps it, or goes up the wall, or behind the net
                if abs(qv) < 15.0 and qu < -28.0 and (free < 15.0 or lane < 8.0):
                    continue
                if d > 58.0 and lane < 8.0:
                    continue
                if pu < -72.0 and abs(qv) < 20.0 and qu > -64.0 and (lane < 9.0 or free < 13.0):
                    continue                                   # from behind the net: the wall or his partner, the middle only when it is empty
            val = danger(qu, qv) if hot or pu < BLUE else min(danger(qu, qv), 0.115 if abs(qv) > 16.0 or qu < 56.0 or qu > NET_X else 0.045)
            if hot and pu < BLUE:
                val += 0.022 * clamp((qu - pu) / 40.0, -1.0, 1.0)      # his team is coming: play it forward
            if pu > BLUE and self.gc - self.entry_t < 5.0 and qu < pu - 6.0 and near_me > 5.0 and not n_up and (self.rush is not None or self.crowd(T, pu, pv) <= 1):
                continue                                       # off the rush with ice in front of him: the puck goes to the net, never back
            val += 0.012 * min(free, 12.0) / 12.0 + 0.015 * (self.sk(q).get("star", 0.0))
            if pu > BLUE and q in bank_ and free > 6.0 and (qu > 56.0 and abs(qv) < 24.0 or self.isd(q) and qu < 50.0 and front):
                val += 0.045 if abs(qv) < 17.0 else 0.022      # he is open and he can shoot it
            gain_ = qu - pu if pu < BLUE else math.hypot(NET_X - pu, pv) - math.hypot(NET_X - qu, qv)
            if nurse and pu > -BLUE and not hot:
                val = 0.050 + 0.0012 * min(free, 20.0) + 0.002 * min(lane, 8.0)      # up a goal late, or a man down with it: the safest stick on the ice
            elif -BLUE < pu < BLUE and min(gain_, self.rel(T, st[0], st[1])[0] - pu + 3.0) < -6.0 and not self.short(opp(T)) and len(self.ice(T)) > 3:
                continue                                       # between the lines the puck goes north
            if gain_ < -5.0 and not self.short(opp(T)) and not (nurse and not hot):       # going backward has to buy something
                val -= (0.030 + 0.0010 * min(40.0, -gain_)) if pu < BLUE else (0.046 if qu < 46.0 and abs(qv) < 26.0 and pu > 66.0 else 0.068)
            elif pu < BLUE and gain_ > 5.0:
                val += 0.0005 * min(40.0, gain_)               # up the ice
            if pu > BLUE + 8.0 and qu > 56.0 and free > 7.0 and lane > 3.5:
                val += 0.014                                   # keep it alive down low: wall, behind the net, far side
            if pu > 54.0 and qu > 58.0 and abs(qv) > 18.0 and qv * pv > 0.0 and d < 34.0:
                val += 0.016                                   # down the wall and around: the cycle
            if len(self.ice(T)) > len(self.ice(opp(T))) and pu > 34.0 and 48.0 < qu < 80.0 and abs(qv) > 17.0 and abs(qv - pv) > 17.0:
                val += 0.044                                   # a man up: the flank is loaded, give it to him to hit
            if -8.0 < pu < BLUE and abs(pv) < 14.0 and abs(qv) > 16.0 and qu > pu - 4.0 and lane > 4.0 and free > 8.0:
                ahead_ = sum(1 for z in self.ice(opp(T)) if pu < self.rel(T, *self.mt.pos[z][:2])[0] < pu + 30.0 and abs(self.rel(T, *self.mt.pos[z][:2])[1]) < 18.0)
                if ahead_ >= 2:
                    val += 0.030                               # bodies in the middle: the outside man takes it in
            if n_up and pu > 48.0 and qv * pv < 0.0 and abs(qv) > 13.0 and abs(pv) > 13.0 and 48.0 < qu < 82.0:
                val += 0.018 if self.moves and self.moves[-1].get("how") == "pass" and self.pt - self.held < 1.3 else -0.022      # through the box once it has moved, not from a standstill
            if pu > BLUE and lane < 4.0 and not hot:
                val -= 0.024 * (4.0 - lane)                    # settled in their zone: no hurry, do not thread it through a stick
            elif pu <= BLUE and lane < 3.0:
                val -= 0.012 * (3.0 - lane)                    # a man is standing in the way: look for somebody else
            back = danger(-0.5 * (pu + qu), 0.0)
            if 58.0 < qu < 86.0 and abs(qv) < 16.0 and not (q == _S and self.look_on(T)) and q not in bank_:
                val = min(val, (0.078 if n_up and lane > 4.0 and free > 7.0 else 0.012) if lane > 3.0 and free > 5.0 else 0.004)      # a man alone in front gets it, a covered one does not
            if pu > BLUE and qu < 50.0 and not hot:            # back to the point only when it opens something
                val -= (0.012 if front and not n_up else 0.028) if lane > 5.0 and free > 11.0 else 0.066
            if pu > BLUE and not hot and lane > 4.5 and free > 6.5 and p > 0.80:
                val += 0.020 + 0.012 * min(1.0, held_ / 1.5)   # keep-away: an easy pass moves them and costs nothing
            if pu < -BLUE and near_me > 12.0 and lane < 5.0:
                val -= 0.010 * (5.0 - lane)                    # nobody on him: he waits for the clean one
            if pu < -BLUE and qu > pu + 8.0 and lane > 5.0 and free > 9.0:
                val += 0.012                                   # the easy ten-footer up the ice comes first
            if pu < -58.0 and self.isd(own) and self.isd(q) and lane > 5.0 and free > 13.0 and (not self.moves or self.moves[-1].get("how") != "pass"):
                val += 0.026                                   # over to his partner first, then up
            if self.B is not None and self.left() < 16.0 and X == T and q in self.helpers()[:1]:
                val += 0.05                                    # the play runs through the man who is going to set it up
            util = p * val * sees - (1.0 - p) * (0.055 + back) * (1.0 - 0.4 * me["bias"]["risk"] - 0.3 * (self.team[T]["urg"] - 0.35))
            if pu > BLUE and held_ > 2.0 and lane > 3.5 and free > 5.0:
                util += 0.034 * min(2.0, held_ - 2.0)          # long enough on his stick: somebody else's turn
            if self.gg is not None and self.gg["pid"] == q and self.gg["rcv"] == own and self.pt < self.gg["until"]:
                util += 0.045                                  # the give-and-go: he is gone, hit him in stride
            elif q == self.last_passer:
                util -= 0.010 if pu > BLUE and lane > 5.0 and self.pt - self.held > 0.5 else 0.034      # straight back to where it came from is a wasted pass
            out.append((util, q, p, lane))
        out.sort(reverse=True)
        return out

    def in_close(self, u: float, v: float) -> bool:
        """Ten feet from the net and in front of it: nobody passes from here."""
        return u < NET_X and math.hypot(NET_X - u, v) < 10.0

    def shooting_lane(self, T: str) -> float:
        """Room between the puck and the net, the goalie left out."""
        return self.lane_clear(T, *self.ab(T, NET_X - 1.0, 0.0))

    def banked(self) -> Dict[str, List[Dict[str, Any]]]:
        """Shots still to come on the engine's sheet that could just as well be taken now: same period, same manpower, nothing
        that matters in between. By shooter."""
        k = int(self.gc * 2.0)
        if self._bank[0] == k:
            return self._bank[1]
        out: Dict[str, List[Dict[str, Any]]] = {}
        self._bank = (k, out)
        self.dry = False
        gc, lp = self.gc, self.mt.loop
        if gc > 3270.0 or lp._cap is None or self.arm is not None:
            return out                                         # late in the third the benches need the sheet as it is
        short = self.mt._manpower(gc).get("short")
        n, end = 0, gc + 280.0
        for r in lp._timeline[lp._timeline_idx:]:
            t, typ = float(r["t"]), r.get("type")
            if t > end:
                break
            if typ in ("goal", "period_end", "period_start", "penalty_shot", "shootout_attempt", "final"):
                end = t
                break
            if typ != "attempt" or t <= gc:
                continue
            n += 1
            a = r.get("att") or {}
            s, st = a.get("side"), str(a.get("strength_engine") or "EV")
            if s not in SIDES or a.get("seg") != "reg" or a.get("empty_net") or r.get("ps") or r.get("reb") or r.get("aidx") is None:
                continue
            if st != ("EV" if short is None else "SH" if short == s else "PP"):
                continue
            if a.get("goalie_id") and self.mt.goalie_on.get(opp(s)) != a.get("goalie_id"):
                continue
            out.setdefault(str(a.get("shooter_id")), []).append(r)
        self.dry = n < (end - gc) / 42.0                       # few left for the time there is: only the best looks may use one
        return out

    def ticket(self, own: str, T: str, room: float, open_: bool, only: Any = None) -> Optional[Dict[str, Any]]:
        """The shot of his that fits what he has in front of him: an open man hits the net."""
        best = None
        for r in self.banked().get(own, ()):
            a = r.get("att") or {}
            oc = a.get("outcome")
            if a.get("side") != T or only and oc not in only:
                continue
            if oc == "BLOCKED":
                w = self.in_the_way(T, a.get("blocker_id"))
                if open_ or a.get("blocker_id") not in self.mt.pos or w is None or w[0] > 3.6 or w[2] != a.get("blocker_id"):
                    continue
            c = {"SAVED": 0.0, "MISSED": 5.0 if open_ else 1.0, "BLOCKED": -1.0}.get(str(oc), 9.0) + 0.004 * (float(r["t"]) - self.gc)
            if best is None or c < best[0]:
                best = (c, r)
        return best[1] if best else None

    def pull_in(self, r: Dict[str, Any], own: str, T: str) -> None:
        """He is open, so he shoots now, and it is a real shot with a real result."""
        mt = self.mt
        mt.loop.bring_forward(r, self.gc + 0.02, {s: list(self.ice(s)) for s in SIDES})
        mt._tl_key = None
        mt._refresh_anchors()
        mt._rebuild_after_change()
        self._bank = (-1, {})
        self.window = mt.window(r, self.gc)
        u, v = self.rel(T, *self.puck)
        self.stage = None
        self.fin = {"chain": [], "spots": {own: (u, v)}, "reg": (u - 8.0, u + 9.0, max(0.0, abs(v) - 9.0), abs(v) + 9.0), "t0": self.gc, "goal": False, "solo": False,
                    "ch": "point" if u < 46.0 else "slot", "look": True}
        self.aim = None
        self.st["pulled"] = self.st.get("pulled", 0) + 1

    def best_pass(self, T: str, own: str) -> float:
        """Expected goals of the best shot a pass from here could set up, less the ones that never arrive."""
        k = (own, int(self.pt * 4.0))
        if getattr(self, "_bp", (None, 0.0))[0] == k:
            return self._bp[1]
        best = 0.0
        for _val, q, p, lane in self.options(T)[:3]:
            a, b = self.rel(T, *self.mt.pos[q][:2])
            x, y = self.mt.pos[q][:2]
            if a > BLUE:
                free = self.near(opp(T), x, y)[0]
                best = max(best, p * shot_xg(a, b, free, self.lane_from(T, x, y), self.across(q, T, tuple(self.puck), (x, y))))
        self._bp = (k, best)
        return best

    def lane_from(self, T: str, x: float, y: float) -> float:
        """Room between another man's stick and the net."""
        gx, gy = self.ab(T, NET_X - 1.0, 0.0)
        return min((d for q in self.ice(opp(T)) for d, k in [seg_dist(x, y, gx, gy, *self.mt.pos[q][:2])] if 0.04 < k < 0.9), default=12.0)

    def look(self, own: str, T: str, pt: float) -> bool:
        """An open man shoots. This one is not on the game sheet, so it is blocked, or goes wide, high or off the iron."""
        X, S = self.due()
        R = self.left()
        if own == S and X == T and self.gc >= self.window[0] - 0.6 or self.arm is not None or R < 1.1 or pt - self.held < 0.06 or self.B is None:
            return False
        u, v = self.rel(T, *self.puck)
        if u < 34.0 and self.open_net(T) and u > -70.0 and near_far(self, T, own) and pt - self.look_t > 14.0 and self.team[T].get("diff", 0) > 0 and X != T:
            self.look_t = pt                                   # nobody in the net: he does not skate it up, he shoots it from here, and it can miss
            if self.rng.random() < 0.6:
                self.st["en_try"] = self.st.get("en_try", 0) + 1
                self.fire(own, *self.ab(T, 97.0, math.copysign(self.rng.uniform(4.6, 9.0), self.rng.random() - 0.5)), self.rng.uniform(84.0, 98.0), "clear")
                self.mt.pose(own, MV.SNAP, 0.45)
                self.mt.fx.append(["shot", own, "snap"])
                self.mt.fx.append(["enmiss", own])
                return True
            return False
        close, slot = self.in_close(u, v), 57.0 < u and abs(v) < 17.0
        if (close or slot) and self.jug > pt + 0.12:
            self.jug = pt + 0.12                               # in front of the net he hits it before it settles
        if not 34.0 < u < NET_X - 1.5 or self.jug > pt or u > 76.0 and abs(v) > 1.6 * (NET_X - u) + 8.0:
            return False                                       # and never from a place with no angle
        near_opp = self.near(opp(T), *self.mt.pos[own][:2])[0]
        rush_in = slot and near_opp < 8.0                      # no time: off the backhand, or whatever side it is on
        if not close and not rush_in and not self.on_forehand(own):
            self.bring = max(self.bring, pt + 0.2)
            return False                                       # he brings it to his good side first
        if self.last_man():
            return False
        near, _q = self.near(opp(T), *self.mt.pos[own][:2])
        real = self.ticket(own, T, near, near > 7.0) if R > 2.0 or X == T and (self.B or {}).get("type") == "attempt" else None
        if real is not None and self.dry and not (slot or close):
            real = None
        if self.pt - self.look_t < (1.0 if close or slot else 2.0 if real is not None else 10.0):
            return False                                       # one shot at a time: the rebound is fought for first
        lane = self.shooting_lane(T)
        got = self.moves[-1] if self.moves else {}
        quick = got.get("how") == "pass" and pt - self.held < 0.4
        flank = 48.0 < u < 80.0 and abs(v) < 33.0
        if not close:
            screen = self.net_front(T, own) is not None
            one_ = quick and self.across(own, T, self._from(own)) and pt - self.one_t > (9.0 if len(self.ice(T)) > len(self.ice(opp(T))) else 22.0)
            if quick and not one_ and pt - self.held < (0.12 if slot else 0.36):
                return False                                   # he takes it first, then he shoots
            if slot:
                if lane < 1.5 and pt - self.held < 0.45:
                    return False                               # a body right in the lane: half a second to pull it around him, then it goes anyway
                want = 1.0 if near > 3.5 or lane > 2.4 or real is not None else 0.7      # in the slot he shoots. Whoever else is open can have the rebound
                key = (int(self.held * 100), int((pt - self.held) / 0.7))
                if getattr(self, "_wk", None) != key:
                    self._wk, self._wd = key, self.rng.random()
                if self._wd > want:
                    return False
            else:
                up = len(self.ice(T)) > len(self.ice(opp(T)))
                sty = str(self.team[T]["tac"].get("shot_selection") or "balanced")
                rush = self.gc - self.entry_t < 4.5
                if up:
                    dot = 56.0 < u < 77.0 and 13.0 < abs(v) < 29.0      # his office
                    want = (0.88 if one_ else (0.46 if dot else 0.15) if near > 8.0 else 0.14 if dot else 0.03) if flank and lane > 2.6 else ((0.16 if screen else 0.01) if lane > 2.6 and u < 50.0 else 0.0)
                elif u < 50.0:
                    # a point shot needs eyes in front of the goalie. Without them it is a wasted puck
                    want = ((0.62 if self.isd(own) else 0.16) if screen else 0.015) if lane > 2.4 else 0.0
                else:                                          # from the flank only when he is really open. Otherwise they keep it
                    want = ((0.40 if abs(v) < 23.0 else 0.12) if near > 9.0 else 0.20 if rush and near > 6.0 else 0.04) if flank and lane > 3.0 else 0.0
                    want *= 1.25 if screen else 0.8
                if self.nurse(T) and not one_:
                    want *= 0.3                                # he would sooner keep it
                if real is not None and lane > 2.6:            # a shot from here is a good play: it gets through and it is on the net
                    want = max(want, (0.80 if self.isd(own) else 0.35) if screen and u < 50.0 else 0.30 if u < 50.0 else
                               (0.85 if near > 8.0 else 0.45 if rush else 0.25) if flank else 0.0)
                want *= 1.0 if up else {"passive": 0.55, "aggressive": 1.5}.get(sty, 1.0)
                if self.lonely(T, own):
                    want = 0.0                                 # one against five from there is giving it away
                here = shot_xg(u, v, near, lane, bool(one_), False, screen)
                best = self.best_pass(T, own)                  # expected goals of the best thing he could do with it instead
                want *= clamp((here / max(0.012, best)) ** 0.8, 0.45, 1.7)
                key = (int(self.held * 100), int((pt - self.held) / 0.7))
                if getattr(self, "_wk", None) != key:          # one decision a touch, not one a tick
                    self._wk, self._wd = key, self.rng.random()
                if self._wd > want or pt - self.look_t < (2.0 if real is not None else 10.0 if up else {"passive": 30.0, "aggressive": 15.0}.get(sty, 21.0)):
                    return False
        if real is None:                                   # these never reach the score sheet, so most of the time he keeps it: a night has about 120 attempts, not 230
            if pt < getattr(self, "_no_look", -1.0):
                return False
            if self.rng.random() > (0.40 if close or slot else 0.22):
                self._no_look = pt + 3.0
                return False
        self.look_t = pt
        if real is not None:
            self.pull_in(real, own, T)
            self.one = quick and pt - self.held < 0.36 and self.across(own, T, self._from(own))
            self.let_go(pt, own, False)
            return True
        self.st["look"] = self.st.get("look", 0) + 1
        came = next((m for m in reversed(self.moves) if m["kind"] == "pass" and m.get("rcv") == own), None)
        fore = came is None or self.forehand(own, T, came["from"])
        one = quick and not close and pt - self.held < 0.36 and self.across(own, T, came["from"] if came else None)
        soft = close and not fore and quick or close and not self.on_forehand(own)      # no time to bring it to his good side
        g = self.rng
        blk = None
        for q in self.ice(opp(T)):                         # the nearest body in the lane goes down for it
            st = self.mt.pos[q]
            d, k = seg_dist(self.puck[0], self.puck[1], *self.ab(T, NET_X, 0.0), st[0], st[1])
            if d < (4.6 if close else 3.4) and 0.05 < k < 0.72 and math.hypot(st[0] - self.ab(T, NET_X, 0.0)[0], st[1]) > (5.0 if close else 11.0) and (blk is None or d < blk[0]):
                blk = (d, q)
        gol = self.mt.goalie_on.get(opp(T))
        side = 1.0 if g.random() < 0.5 else -1.0
        kind = "one_timer" if one else ("tip" if close and quick else ("wrist" if slot and near < 7.0 else ("snap" if slot or flank else "slap")))
        if soft and kind != "tip":
            kind = "backhand"
        pw = {"one_timer": 88.0, "slap": 102.0, "snap": 92.0, "wrist": 82.0, "tip": 62.0, "backhand": 42.0}[kind]
        if blk is None and near < 8.0 and _q in self.mt.pos and g.random() < 0.72:      # the man on him gets a stick or a shin in front of it
            st = self.mt.pos[_q]
            if self.rel(T, st[0], st[1])[0] > u - 2.0:
                blk = (near, _q)
        post = blk is None and g.random() < (0.05 if slot or close else 0.03)
        aim = self.ab(T, NET_X, side * (3.1 if post else g.uniform(3.7, 5.4)))
        if blk is not None:
            aim = tuple(self.mt.pos[blk[1]][:2])
            self.mt.pose(blk[1], MV.SLIDE_BLOCK if near > 7.0 and g.random() < 0.6 else MV.STAND_BLOCK, 0.7)      # down in the lane
        tip = self.net_front(T, own) if blk is None and u < 66.0 and not one else None
        if tip is not None and g.random() < 0.94:          # he shoots for the stick in front, not for the net
            aim = self.blade(tip)
        else:
            tip = None
        self.fire(own, aim[0], aim[1], pw, "look")
        stop = False                                       # a save is a shot on goal and goes on the sheet. This one is not on it, so it never gets that far
        if stop and tip is None:                           # it is on its way past the post, and the goalie gets a glove or a pad to it
            aim = self.ab(T, NET_X, side * g.uniform(3.2, 3.9))
            self.pv = [pw * z / max(1.0, math.hypot(aim[0] - self.puck[0], aim[1] - self.puck[1])) for z in (aim[0] - self.puck[0], aim[1] - self.puck[1])]
        self.loose_info.update({"gl": gol if stop else None, "tip": tip, "blk": blk[1] if blk else None, "post": post, "side": T, "t": pt, "by": own, "over": blk is None and not post and g.random() < 0.3})
        self.mt.pose(own, SHOT_POSE.get(kind, P_SHOOT), 0.45)
        self.in_front(T, own, self.rel(T, *self.puck)[0])
        self.mt.fx = [f for f in self.mt.fx if f[0] != "dump"]
        self.mt.fx.append(["shot", own, kind])
        if gol and blk is None:
            self.mt.pose(gol, G_BUTTERFLY if g.random() < 0.6 else MV.G_KICK, 0.6)
        if one:
            self.one_t = pt
            self.st["one_look"] = self.st.get("one_look", 0) + 1
        if self.mt._hints is not None:
            self.mt.hint("look", self.pt, self.gc, T, own, None, tuple(self.puck), aim)
            self.mt._hints[-1]["blocked"] = blk[1] if blk else None
            self.mt._hints[-1]["post"] = bool(self.loose_info.get("post")) and not blk
            self.mt._hints[-1]["stop"] = gol if stop and tip is None and not blk else None
        return True

    def goalie_plays(self, s: str, g: str) -> bool:
        """He has it under his glove and a mate is standing all alone: he gives it to him before anybody blows a whistle."""
        me = self.mt.pos.get(g)
        if me is None or self.near(opp(s), me[0], me[1])[0] < 6.0:
            return False
        best = None
        for q in self.ice(s):
            x, y = self.mt.pos[q][:2]
            d = math.hypot(x - me[0], y - me[1])
            free = self.near(opp(s), x, y)[0]
            lane = min((seg_dist(me[0], me[1], x, y, *self.mt.pos[z][:2])[0] for z in self.ice(opp(s))), default=20.0)
            if 10.0 < d < 75.0 and free > 14.0 and lane > 5.5 and not through_net(me[0], me[1], x, y):
                c = free - 0.2 * d + (6.0 if abs(y) > 12.0 else 0.0)
                if best is None or c > best[0]:
                    best = (c, q, d)
        if best is None:
            return False
        q, d = best[1], best[2]
        st = self.mt.pos[q]
        sp = clamp(30.0 + 0.55 * d, 34.0, 66.0)
        a = math.atan2(st[1] + st[3] * d / sp - self.puck[1], st[0] + st[2] * d / sp - self.puck[0])
        self.pv = [math.cos(a) * sp, math.sin(a) * sp]
        self.mt.pose(g, MV.G_PLAY, 0.5)
        self.mt.fx.append(["gset", g])
        self.st["gplay"] = self.st.get("gplay", 0) + 1
        self.last_touch = g
        self.cool[g] = self.pt + 1.2
        self.owner, self.mode, self.side = None, "loose", None
        self.loose_info = {"src": "set", "to": s, "for": q, "side": s, "u0": -80.0}
        self._t_shape = -1.0
        return True

    def _from(self, pid: str) -> Any:
        return next((m["from"] for m in reversed(self.moves) if m["kind"] == "pass" and m.get("rcv") == pid), None)

    def net_front(self, T: str, own: Optional[str]) -> Optional[str]:
        """The man in the goalie's eyes: on the line from the puck to the net, close enough to get a stick on it."""
        best = None
        for z in self.ice(T):
            if z == own or z not in self.mt.pos or self.mt.agent(z)["down"] > self.pt:
                continue
            a, b = self.rel(T, *self.mt.pos[z][:2])
            if not 69.0 < a < NET_X or abs(b) > 9.5:
                continue
            d, _k = seg_dist(self.puck[0], self.puck[1], *self.ab(T, NET_X, 0.0), *self.mt.pos[z][:2])
            if d < 6.0 and (best is None or d < best[0]):
                best = (d, z)
        return best[1] if best else None

    def across(self, pid: str, T: str, frm: Any, at: Any = None) -> bool:
        """A real one-timer: the puck comes over the ice to his stick, from well off to the side. A short one from the side he is
        standing on, or one from behind him, he has to take first."""
        if frm is None:
            return False
        st = at or self.mt.pos[pid]
        gx, gy = self.ab(T, NET_X, 0.0)
        ax, ay, bx, by = gx - st[0], gy - st[1], frm[0] - st[0], frm[1] - st[1]
        L = math.hypot(bx, by)
        if L < 20.0 or abs(by) < 17.0:
            return False
        n = math.hypot(ax, ay) * L + 1e-6
        turn = math.degrees(math.acos(clamp((ax * bx + ay * by) / n, -1.0, 1.0)))
        side = (ax * by - ay * bx) / n
        _u, v0 = self.rel(T, *frm)
        _u, v1 = self.rel(T, st[0], st[1])
        return (side if self.sk(pid).get("hand") == "R" else -side) > 0.35 and 40.0 < turn < 120.0 and (v0 * v1 < 0.0 or abs(v1) < 9.0)

    def in_front(self, T: str, own: str, u: float) -> None:
        """A shot from out high: whoever is standing in front gets his stick on the line of it."""
        if u > 64.0:
            return
        for z in self.ice(T):
            a, b = self.rel(T, *self.mt.pos[z][:2])
            if z != own and a > 70.0 and abs(b) < 9.0:
                self.mt.agent(z)["face"] = math.atan2(self.puck[1] - self.mt.pos[z][1], self.puck[0] - self.mt.pos[z][0])
                self.mt.pose(z, MV.TIP, 0.55)

    def look_flight(self, pt: float, ox: float, oy: float) -> None:
        """What happens to that shot on its way: a body, the iron, or past the net."""
        info = self.loose_info
        T, b = info["side"], info.get("blk")
        if b in self.mt.pos:
            st = self.mt.pos[b]
            d, _k = seg_dist(ox, oy, self.puck[0], self.puck[1], st[0], st[1])
            if d >= 3.0 and pt - info["t"] > 0.45:
                info["blk"] = None                             # it got past him: nobody touched it, so nobody blocked it
            elif d < 3.0:
                a = math.copysign(self.rng.uniform(0.9, 2.3), self.puck[1] + self.rng.uniform(-6.0, 6.0))
                sp = self.rng.uniform(18.0, 38.0)
                self.mt.fx.append(["block", info.get("by")])
                self.last_touch = b
                self.pv = [math.cos(a) * sp, math.sin(a) * sp]
                self.loose_info = {"src": "block", "reb": pt}
                self.hunt = (T, pt + 2.5)
                self.cool[b] = pt + 0.5
                self._t_shape = -1.0
            return
        z = info.get("tip")
        if z in self.mt.pos:
            bx, by = self.blade(z)
            d, _k = seg_dist(ox, oy, self.puck[0], self.puck[1], bx, by)
            if d < 3.2:                                        # he gets a piece of it, and it changes direction
                x, y = self.ab(T, NET_X + 1.0, (1.0 if self.rng.random() < 0.5 else -1.0) * (3.1 if info.get("post") else self.rng.uniform(5.0, 11.0)))
                a, sp = math.atan2(y - self.puck[1], x - self.puck[0]), 0.78 * math.hypot(*self.pv)
                self.pv = [math.cos(a) * sp, math.sin(a) * sp]
                self.last_touch = z
                self.mt.pose(z, MV.TIP, 0.5)
                self.mt.fx.append(["defl", z])
                self.st["deflect"] = self.st.get("deflect", 0) + 1
                info["tip"] = None
                return
        u, _v = self.rel(T, *self.puck)
        gl = info.get("gl")
        if gl in self.mt.pos and u >= self.rel(T, *self.mt.pos[gl][:2])[0] - 1.0 and u > 70.0 and abs(_v) < 6.5:
            st = self.mt.pos[gl]
            self.puck[0], self.puck[1] = st[0] - 1.6 * self.mt.dir(T, self.gc), 0.5 * (st[1] + self.puck[1])
            high = self.rng.random() < 0.5
            self.mt.pose(gl, G_GLOVE if high else MV.G_KICK, 0.6)
            self.mt.fx.append(["gstop", gl])
            self.st["gstop"] = self.st.get("gstop", 0) + 1
            self.last_touch = gl
            D = opp(T)
            if high and self.rng.random() < 0.45 and self.near(T, *self.puck)[0] < 16.0 and not self.goalie_plays(D, gl) and self.make_room(5.0 if self.due()[0] in (None, T) else 11.5):
                self.st["freeze"] += 1
                self.mt.pose(gl, G_COVER, 2.0)
                self.reset_req, self.freezer = "freeze", D
                return
            if self.mode != "loose" or self.loose_info.get("src") == "set":
                return                                         # he has already moved it to somebody
            second = self.rng.random() < 0.22                  # now and then it comes right back out. Mostly he steers it to the corner
            a, sp = self.rng.choice((-1.0, 1.0)) * (self.rng.uniform(0.5, 0.95) if second else self.rng.uniform(1.15, 1.6)), self.rng.uniform(16.0, 26.0) if second else self.rng.uniform(30.0, 46.0)
            self.pv = [-self.mt.dir(T, self.gc) * sp * math.cos(a), sp * math.sin(a)]
            self.loose_info = {"src": "rebound", "reb": pt}
            self.cool[gl] = pt + 0.8
            self.hunt = (T, pt + 2.5)
            self._t_shape = -1.0
            return
        if u >= NET_X - 1.2 or pt - info["t"] > 1.6:
            self.mt.fx.append(["post" if info.get("post") else ("over" if info.get("over") else "wide"), info.get("by")])
            if info.get("post"):
                d = self.mt.dir(T, self.gc)
                self.pv = [-d * self.rng.uniform(18.0, 34.0), self.rng.uniform(-22.0, 22.0)]
                self.puck[0] = d * (NET_X - 1.4)
            else:
                self.pv = [self.pv[0] * 0.62, self.pv[1] * 0.62]
            self.loose_info = {"src": "wide", "reb": pt}
            self.hunt = (T, pt + 4.0)                      # off the end boards: two men go and get it back
            self._t_shape = -1.0

    def carrier(self, pt: float) -> None:
        own, T = self.owner, self.side
        if own is None or T is None:
            return
        if (self.solo is not None or self.stage == "solo") and self.break_free(own, T, pt):
            return
        if self.solo is not None and own == self.solo["S"] and u_of(self, T) < 63.0:
            return                                         # nothing to think about: go
        if self.alone(T, own):
            if self.alone_t is None or self.alone_t[0] != own:
                self.alone_t = (own, pt)
        elif self.alone_t is not None and self.alone_t[0] != own:
            self.alone_t = None
        if self.fin is None and self.alone(T, own) and not self.last_man():
            if u_of(self, T) > 64.0:
                self.look_t = min(self.look_t, pt - 60.0)
                self.look(own, T, pt)
            if self.owner != own or u_of(self, T) < 80.0:
                return                                     # he goes in and he shoots, whatever else is on
        if self.last_man() and T != (self.B["pen"] or {}).get("side"):
            return                                         # nobody but one man between him and the goalie: he goes
        X, S = self.due()
        if X == T and self.fin is None and not (self.book.on[T] is not None and self.book.on[T]["off"] and (self.book.on[T]["final"] and self.gc < self.window[1] - 1.0 or self.left() > 4.0)):
            self.start_final(X, S)
            if self.fin is None:
                self.seize(X, S)
        if self.book.on[T] is not None and self.book.on[T]["off"]:
            if self.pt - self.held > 0.05 and self.in_close(*self.rel(T, *self.puck)) and not self.book.on[T]["final"] and self.look(own, T, pt):
                return
            if self.book.carry(pt):
                return
        cu_, cv_ = self.rel(T, *self.puck)
        if 60.0 < cu_ < NET_X and abs(cv_) < 14.0:
            if self._sl[0] != own:
                self._sl = (own, pt)
            elif pt - self._sl[1] > 0.6 and self.battle is None:      # nobody carries it around in front of the net: it goes at it, or to the open man, now
                self.look_t = min(self.look_t, pt - 60.0)
                if not (own == S and X == T and self.left() < 1.2) and self.look(own, T, pt):
                    return
                if pt - self._sl[1] > 1.0 and not (own == S and X == T and self.gc >= self.window[0] - 1.5):
                    out_ = [o for o in self.options(T) if o[3] > 2.0 and o[2] > 0.5]
                    if out_:
                        o = max(out_, key=lambda o: o[2])
                        self.send(own, o[1], o[3])
                        return
        else:
            self._sl = (None, 0.0)
        if own != S and self.fin is not None and T == X and (self.in_close(cu_, cv_) or cu_ > 58.0 and abs(cv_) < 16.0 and self.left() > (4.5 if self.fin["goal"] else 2.6)) and self.look(own, T, pt):
            return                                         # on the doorstep nobody looks for a pass, whatever was planned
        if self.fin is not None and T == X and self.finish(pt, own, T, S):
            return
        if not (own == S and X == T) and (T != X or self.left() > 3.0 or self.in_close(cu_, cv_)) and self.look(own, T, pt):
            return
        if -24.0 < cu_ < BLUE and self.battle is None and self.go_in(T, own, cu_, cv_, self.near(opp(T), *self.mt.pos[own][:2])[0], pt - self.held, []):
            return
        if 59.0 < cu_ < NET_X - 1.5 and abs(cv_) < 16.0 and self.battle is None and pt - self.held < 0.75 and self.left() > 1.2 and self.arm is None and not (self.fin is not None and T == X and self.fin["goal"]):
            if self.best_pass(T, own) < 1.7 * shot_xg(cu_, cv_, self.near(opp(T), *self.mt.pos[own][:2])[0], max(1.6, self.shooting_lane(T))):
                return                                     # he is in the slot with it: the only thing on his mind is the net
        if self.think - pt > 0.25 and self.rel(T, *self.puck)[0] > 58.0 and abs(self.rel(T, *self.puck)[1]) < 16.0:
            self.think = pt + 0.15                         # nobody admires it in the slot
        if pt < self.think or self.fin is not None and T == X and self.rel(T, *self.puck)[0] > BLUE:
            return
        t = self.sk(own)
        st = self.mt.pos[own]
        u, v = self.rel(T, *self.puck)
        near, q = self.near(opp(T), st[0], st[1])
        self.think = pt + clamp(self.rng.gauss((0.32 if near < (15.0 if u < -BLUE else 9.0) else 0.46 if self.short(opp(T)) else 0.50 if u > BLUE else 0.68) + 0.22 * (1.0 - t["iq"]), 0.09), 0.15, 1.0)
        held = pt - self.held
        b = t["bias"]
        conf = self.mt.skills.confidence(own)
        if self.changing == own and held > 0.4 and u > 1.5 and self.runner(T, own, u) and self.may("dump_change", 1, 0.35):
            self.dump(T, own, u, v)
            return
        opts = [] if self.in_close(u, v) else self.options(T)
        if q is not None and 3.0 < near < 10.0 and abs(v) > 27.0 and -20.0 < u < 62.0 and abs(u - BLUE) > 6.0:
            qu = self.rel(T, *self.mt.pos[q][:2])[0]
            if qu > u + 1.0 and self.may("bank", 2, 0.04 + 0.10 * t["spd"]):
                self.off_boards(T, own, q, u, v)
                return
        if u > 48.0 and 12.0 < abs(v) < 34.0 and held < 0.9 and t["one"] > 0.6 and len(self.ice(T)) > len(self.ice(opp(T))) and self.may("fake_one_timer", 1, 0.10):
            if self.fake_across(own, T, q, opts, v):
                return
        keep = sig(-0.8 + 0.42 * min(near, 10.0) + 2.0 * (t["ctl"] - 0.5) + 0.3 * conf)
        here = danger(min(u + 9.0, 78.0) if u < 70 else u, v)
        idle = not (T == X and self.left() < 9.0)          # no shot of ours is close
        if u > BLUE:
            here = min(here, 0.085)
            if idle and u > 56.0 and abs(v) < 18.0:
                here *= 0.35                               # nothing on from here: move it, do not stand in the slot
        carry = keep * here - (1.0 - keep) * (0.045 + danger(-u, 0.0)) + 0.05 * b["carry"] + 0.018 * (t["ctl"] - 0.5) + (0.036 if near > 7.0 else 0.022) - (0.070 * max(0.0, held - 0.7) if u > BLUE and not self.nurse(T) else 0.034 * max(0.0, held - 1.6) if u > BLUE else 0.026 * max(0.0, held - (3.0 if near > 12.0 else 1.3)))      # the longer he has it, the more it has to go
        alone = 0
        if -15.0 < u < BLUE + 2.0:                         # two or more waiting and nobody level with him
            wait = sum(1 for z in self.ice(opp(T)) for a, c in [self.rel(T, *self.mt.pos[z][:2])] if 0.0 < a - u < 30.0 and abs(c - v) < 22.0)
            help_ = sum(1 for z in self.ice(T) if z != own and self.rel(T, *self.mt.pos[z][:2])[0] > u - 12.0)
            alone = max(0, wait - 1 - help_)
            carry -= 0.022 * alone
        choice = [("carry", None, carry)]
        for util, r, p, lane in opts[:3]:
            choice.append(("pass", (r, lane), util + 0.03 * b["pass"] + (0.014 if near < (15.0 if u < -BLUE else 9.0) else -0.004)))
        press = near < 9.0
        if u < -BLUE and near < (6.5 if held < 1.2 else 9.0) and not self.short(opp(T)) and (not opts or opts[0][2] < 0.62):
            choice.append(("clear", None, 0.030 + 0.02 * min(1.0, self.pin.get(T, 0) / 4.0) + (0.012 if near < 5.0 else 0.0) + (0.018 if self.short(T) else 0.0)))
        if self.short(T) and u < BLUE and held > 0.12 and not self.odd(T):      # a man down: off the stick and down the ice, unless he is all alone with it
            choice.append(("clear" if u < 4.0 else "dump", None, 0.05 if near > 22.0 and u > -BLUE else 0.13))
        if 2.0 < u < BLUE + 3.0 and not (self.short(opp(T)) and (near > 4.5 or held < 0.8 or any(o[2] > 0.55 for o in opts[:3]))):
            wall_up = sum(1 for z in self.ice(opp(T)) if 2.0 < self.rel(T, *self.mt.pos[z][:2])[0] - u < 28.0)
            info = self.team[T]
            choice.append(("dump", None, (-0.030 if self.level(T, own, u) >= 1 and wall_up < 4 else 0.0) + (-0.05 if self.nurse(T) and near > 13.0 and not self.short(T) else 0.0) + (0.0 if self.runner(T, own, u) else -0.030) - 0.060 + 0.011 * wall_up + 0.02 * alone + 0.012 * (0.5 - t["ctl"]) + 0.05 * b["dump"] + (0.02 if info["diff"] > 0 and info["urg"] < 0.35 else 0.0)
                           - (0.03 if X == T and self.left() < 9.0 else 0.0) - (0.05 if len(self.ice(T)) == 3 or len(self.ice(T)) == 4 == len(self.ice(opp(T))) or self.short(opp(T)) else 0.0)))
        if -30.0 < u < BLUE + 1.0 and near < 11.0 and held > 0.2 and pt - getattr(self, "_chip", -99.0) > 14.0 and not self.short(opp(T)):
            to_ = self.space(T, own, u)
            if to_ is not None:
                choice.append(("chip", to_, 0.036 + 0.014 * (near < 6.0)))
        if u > 52.0 and abs(v) > 19.0 and near < 9.0 and held > 0.25 and len(self.ice(T)) <= len(self.ice(opp(T))) and not (X == T and self.left() < 3.0) and self.next_man(T, own, u, v):
            choice.append(("cycle", None, 0.052 + (0.018 if near < 6.0 else 0.0)))
        if self.short(T) and 26.0 < u < 80.0 and held > 0.2 and not self.odd(T) and not (X == T and self.left() < 5.0) and (near < 14.0 or self.isd(own)):
            choice.append(("cycle", None, 0.16))               # behind the net with it: every second down there is off the clock
        if q is not None and press and self.cool.get(own, 0.0) < pt:
            qu, qv = self.rel(T, *self.mt.pos[q][:2])
            if qu > u - 2.0 and near > 3.5:
                choice.append(("deke", q, 0.018 + 0.05 * (t["dek"] - 0.5) + 0.04 * b["deke"] + 0.012 * conf))
        if q is not None and 46.0 < u < 80.0 and 16.0 < abs(v) < 38.0 and near < 11.0 and held > 0.3 and pt - self.curl_t > 26.0 and not any(o[0] > 0.02 for o in opts[:2]) and self.cool.get(own, 0.0) < pt:
            choice.append(("curl", q, max(carry, 0.030) + 0.006 + 0.02 * (t["ctl"] - 0.5)))      # pulls up at the half wall and lets him go by
        # a clear mind picks the best option; a poor decision maker often does not
        temp = 0.006 + 0.020 * (1.0 - t["iq"]) * (1.25 if press else 1.0)
        top = max(c[2] for c in choice)
        w = [math.exp((c[2] - top) / temp) for c in choice]
        kind, arg, _val = self.rng.choices(choice, weights=w, k=1)[0]
        if self.B is not None and self.gc > self.window[1] - 4.0 and self.due()[1] == own:
            return                                             # his shot is due: he keeps it
        yb = -self.tilt(T)
        if self.short(T):                                  # a man down he may kill a few seconds up there, but five of them close in on him
            if u < BLUE:
                self.pk_in = pt
            elif pt - getattr(self, "pk_in", pt) > 3.0:
                yb = 3.0
        elif self.short(opp(T)) and yb < 1.6:
            yb = 0.0
        if yb > 1.0 and held > 0.35 and near < 15.0 and self.rng.random() < 0.55 * min(yb, 3.0) / 3.0:   # under the cosh: he forces it into traffic
            if self.cough(own, T, u):
                return
        if kind == "pass":
            self.send(own, arg[0], arg[1])
        elif kind == "dump":
            self.dump(T, own, u, v)
        elif kind == "clear":
            self.clear(T, own, u, v)
        elif kind == "cycle":
            self.cycle(T, own, u, v)
        elif kind == "deke":
            self.deke(own, arg)
        elif kind == "chip":
            self._chip = pt
            self.st["chip"] = self.st.get("chip", 0) + 1
            d_ = math.hypot(arg[0] - self.puck[0], arg[1] - self.puck[1])
            self.fire(own, arg[0], arg[1], clamp(18.0 + 0.62 * d_, 30.0, 52.0), "chip")
            self.mt.pose(own, MV.SAUCER, 0.35)
            self.loose_info["air"] = pt + 0.5
            self.hunt = (T, pt + 4.0)
        elif kind == "curl":
            self.curl_t = pt
            self.st["curl"] = self.st.get("curl", 0) + 1
            self.mt.snow(own)
            self.mt.pose(own, MV.PIVOT, 0.45)
            st[2], st[3] = st[2] * 0.35, st[3] * 0.35
            self.aim = (clamp(u - 17.0, BLUE + 6.0, 70.0), clamp(v * 0.72, -30.0, 30.0))
            self.mt.agent(own)["head"] = None
            self.slow[arg] = pt + 0.55
            self.think = pt + 0.9
        elif u > BLUE and self.rng.random() < 0.05 + 0.10 * t["dek"] and near < 16.0 and u < 80.0:
            self.mt.pose(own, MV.FAKE_SHOT if self.rng.random() < 0.6 else MV.SHOULDER_FAKE, 0.4)      # sells the shot, keeps it
            self.mt.fx.append(["fake", own])
            if q is not None and self.rng.random() < 0.3 + 0.5 * t["dek"]:
                self.slow[q] = pt + 0.6

    def cough(self, own: str, T: str, u: float) -> bool:
        """A forced play: a blind pass through the nearest checker who can read it."""
        d0, q0 = self.near(opp(T), *self.puck)
        if q0 is not None and d0 < 8.0:                   # stripped of it
            self.mt.pose(q0, P_POKE, 0.3)
            self.cool[q0] = self.pt + 0.5
            self.knock(q0, own)
            return True
        if 2.0 < u < BLUE + 2.0:                          # nothing there: he throws it in and they get it first
            if self.keep_it(T, own, u, self.rel(T, *self.puck)[1], d0):
                return True
            if d0 > 9.0 or d0 > 4.5 and self.pt - self.held < 0.5 or self.level(T, own, u) >= 2 and self.pt - self.held < 1.6:
                return False                                   # there is room, or there is help: no need yet
            self.dump(T, own, u, self.rel(T, *self.puck)[1])
            return True
        if self.tilt(T) > -2.4 or self.rng.random() < 0.35:   # only when the other side really needs it now
            return False
        if d0 > 15.0:
            return False                                   # nobody near him: he does not just give it away
        if u > 48.0 and self.rng.random() < 0.6:          # pinned in their end: round the boards it goes, and they are there first
            self.cycle(T, own, u, self.rel(T, *self.puck)[1])
            self.loose_info["to"] = opp(T)
            return True
        if u > BLUE + 2.0 and u < 48.0 and d0 < 8.0 and self.rng.random() < 0.6:      # up high with a man on him: it trickles out off the wall
            a = math.atan2(math.copysign(41.0, self.puck[1] or 1.0) - self.puck[1], -math.copysign(14.0, self.ab(T, 1.0, 0.0)[0]))
            self.mt.pose(own, P_PASS, 0.3)
            self.last_touch = own
            self.cool[own] = self.pt + 0.8
            sp_ = clamp(0.62 * (u - BLUE) + 8.0, 18.0, 36.0)      # it comes out to about the line, not down the ice
            self.drop(None, "chip", (sp_ * math.cos(a), sp_ * math.sin(a)))
            self.loose_info["to"] = opp(T)
            return True
        best = None
        for q in self.ice(opp(T)):
            st = self.mt.pos[q]
            d = math.hypot(st[0] - self.puck[0], st[1] - self.puck[1])
            if 6.0 < d < 60.0 and self.mt.agent(q)["down"] < self.pt:
                back = self.rel(opp(T), st[0], st[1])[0] - self.rel(opp(T), *self.puck)[0]
                if back > (8.0 if u > -BLUE else 4.0):
                    continue                                   # nobody throws it blind back at his own net
                c = d - 0.4 * clamp(back, -30.0, 30.0)
                if best is None or c < best[0]:
                    best = (c, q)
        if best is None:
            if u < BLUE:                                   # nothing ahead of him: up the glass, and they get to it first
                self.clear(T, own, u, self.rel(T, *self.puck)[1])
                self.loose_info["to"] = opp(T)
                return True
            return False
        x, y, _t = self.lead(best[1], 52.0)
        a = math.atan2(y - self.puck[1], x - self.puck[0])
        reach_ = math.hypot(x - self.puck[0], y - self.puck[1])
        mates = [p for p in self.ice(T) if p != own and math.hypot(self.mt.pos[p][0] - self.puck[0], self.mt.pos[p][1] - self.puck[1]) > reach_ + 5.0]
        rcv = min(mates, key=lambda p: abs((math.atan2(self.mt.pos[p][1] - self.puck[1], self.mt.pos[p][0] - self.puck[0]) - a + math.pi) % 6.2832 - math.pi), default=None)
        off_ = 9.0 if rcv is None else abs((math.atan2(self.mt.pos[rcv][1] - self.puck[1], self.mt.pos[rcv][0] - self.puck[0]) - a + math.pi) % 6.2832 - math.pi)
        if rcv is None or off_ > 0.42 or self.near(opp(T), *self.mt.pos[rcv][:2])[0] < 8.0:      # nobody open to aim at: he does not throw it at a covered man
            if u < 0.0 and d0 < 11.0:
                self.clear(T, own, u, self.rel(T, *self.puck)[1])
                self.loose_info["to"] = opp(T)
                return True
            return False
        self.send(own, rcv, 9.0)
        self.pv = [52.0 * math.cos(a), 52.0 * math.sin(a)]
        self.pass_["eta"] = self.pt + 1.6
        return True

    def space(self, T: str, own: str, u: float) -> Optional[Tuple[float, float]]:
        """Open ice behind their defence that one of ours, already moving, gets to first. Where to put the puck, or None."""
        best = None
        for q in self.ice(T):
            if q == own or self.isd(q) or q in self.mt.heading:
                continue
            a, b = self.rel(T, *self.mt.pos[q][:2])
            c, _d = self.rel(T, *self.mt.pos[q][2:4])
            if c < 11.0 or not u - 6.0 < a < BLUE - 1.0:
                continue
            for ahead in (22.0, 32.0):
                x, y = a + ahead, clamp(b * 1.05, -36.0, 36.0)
                X, Y = self.ab(T, x, y)
                mine = math.hypot(x - a, y - b) / max(20.0, c + 4.0)
                foe = self.near(opp(T), X, Y)[0]
                if foe / 27.0 > mine - 0.35 and foe > 13.0 and self.lane_clear(T, X, Y) > 2.5 and (best is None or foe > best[0]):
                    best = (foe, (X, Y))
        return best[1] if best else None

    def short(self, T: str) -> bool:
        return len(self.ice(T)) < len(self.ice(opp(T))) and self.mt._manpower(self.gc).get("short") == T

    def send(self, own: str, rcv: str, lane: float, true: bool = False) -> None:
        T = self.side
        t = self.sk(own)
        st = self.mt.pos[rcv]
        d = math.hypot(st[0] - self.puck[0], st[1] - self.puck[1])
        up = self.short(opp(T))
        pw = clamp(44.0 + 0.42 * d + 12.0 * (t["pas"] - 0.5) + (7.0 if up else 0.0), 42.0, 86.0)
        hard = self.fin is not None and self.fin.get("tipin") and T == self.due()[0] and rcv == self.due()[1] and self.rel(T, *self.puck)[0] < 56.0
        if hard:
            pw = 90.0
            self.fin["tipped"] = True
        x, y, eta = self.lead(rcv, pw)
        near, _q = self.near(opp(T), *self.puck)
        wide = abs(y - self.puck[1]) > 25.0 and abs(x - self.puck[0]) < 30.0
        err = max(0.004, 0.090 - 0.094 * t["pas"]) * (1.15 if wide else 1.0) * (0.55 if up else 1.0) * (1.9 if near < 6.0 else (1.1 if near < 11.0 else 0.5)) * (0.25 if true else 1.0) * (0.6 if self.tilt(T) > 1.5 else 1.0)
        ang = math.atan2(y - self.puck[1], x - self.puck[0]) + self.rng.gauss(0.0, err)
        behind = math.cos(ang - self.mt.agent(own)["face"])
        u0, qv0 = self.rel(T, *self.puck)
        u1 = self.rel(T, x, y)[0]
        kind = "saucer" if lane < 3.5 and d > 14.0 and self.rng.random() < 0.35 + 0.6 * t["vis"] else ("stretch" if d > 62.0 else "line")
        if kind == "line" and behind < -0.55 and d < 26.0:
            kind = "drop" if u1 < u0 else "line"
        trick = None
        if behind < -0.2 and t["elite_hands"] and self.may("behind_back", 2, 0.05):
            trick = "behind_back"
        elif kind == "line" and t["vis"] > 0.8 and self.may("no_look", 2, 0.006 + 0.01 * self.mt.skills.confidence(own)):
            trick = "no_look"
        elif near < 7.0 and _q is not None and not true and u1 > u0 and t["vis"] > 0.6 and self.may("slip", 1, 0.03 * t["vis"]):
            trick = "slip"                                     # through the triangle: stick, skate, skate
        going = (near < 11.0 and not true and not self.isd(own) and u0 > -10.0 and u1 > u0 - 8.0 and 9.0 < d < 45.0
                 and min(t["vis"], self.sk(rcv)["vis"]) > 0.45 and trick is None and self.may("give_go", 2, 0.035))
        self.pass_ = {"rcv": rcv, "pid": own, "from": tuple(self.puck), "eta": self.pt + eta, "t0": self.pt, "type": kind, "len": max(1.0, d), "true": true, "wide": wide, "seen": {_q} if trick == "slip" else set(),
                      "one": self.wants_one(T, rcv, x, y)}
        self.gg = {"pid": own, "rcv": rcv, "side": T, "until": self.pt + eta + 2.2} if going else (None if self.gg and own == self.gg["rcv"] and rcv == self.gg["pid"] else self.gg)
        if going:
            trick = "give_go"
        self.pv = [math.cos(ang) * pw, math.sin(ang) * pw]
        # bad ice or a weak pass: the puck stands up on edge and hops, and is much harder to take
        self.pass_["hop"] = not true and kind in ("line", "stretch") and self.rng.random() < (0.01 + 0.07 * (1.0 - t["pas"])) * (0.4 if up else 1.0)
        if self.pass_["hop"]:
            self.mt.fx.append(["bounce", own])
        self.owner, self.mode, self.aim = None, "pass", None
        self.st["pass"] += 1
        self.st["hold"] += int((self.pt - self.held) * 100)
        self.mt.agent(own)["face"] = turn_to(self.mt.agent(own)["face"], math.atan2(y - self.puck[1], x - self.puck[0]), 12.0, 0.1)
        f_, so_ = self.mt.agent(own)["face"], self.mt.pos[own]
        right_ = -(x - so_[0]) * math.sin(f_) + (y - so_[1]) * math.cos(f_)
        back_ = (right_ if t.get("hand") == "R" else -right_) < -6.0      # off the back of the blade
        self.mt.pose(own, MV.SAUCER if kind == "saucer" else MV.DROP if kind == "drop" else MV.PASS_BACKHAND if back_ else P_PASS, 0.32)
        if hard:
            self.mt.pose(own, MV.SLAP, 0.45)
        self.mt.agent(own)["head"] = None
        self.last_passer = own
        self.cool[own] = self.pt + 0.35
        self.ride(own)
        self.changing = None
        self.moves.append({"pt": self.pt, "pid": own, "kind": "pass", "rcv": rcv, "from": tuple(self.puck), "ptype": None if kind == "line" else kind})
        self.mt.fx.append(["pass", own])
        self.mt.hint("pass", self.pt, self.gc, T, own, rcv, tuple(self.puck), (x, y), ptype=None if kind == "line" else kind)
        if trick:
            self.trick(own, trick)
        self._t_shape = -1.0

    def wants_one(self, T: str, rcv: str, x: float, y: float) -> bool:
        """Is this pass meant to be hit first time?"""
        X, S = self.due()
        u, v = self.rel(T, x, y)
        if self.fin is not None and self.fin.get("tipin") and rcv == S and X == T:
            return True                                        # a point shot he only has to get a stick on
        if not self.across(rcv, T, tuple(self.puck), (x, y)):
            return False                                       # it has to come over the ice to him, on his stick side
        if not (56.0 < u < 86.0 and abs(v) < 17.0 or 46.0 < u < 80.0 and abs(v) < 33.0):
            return False
        if rcv == S and X == T:
            if self.gc < self.window[0] - 0.95 or (self.B.get("att") or {}).get("empty_net"):
                return False
            hand = 1.0 if self.sk(rcv).get("hand") == "R" else -1.0
            return self.rng.random() < 0.52 + 0.33 * self.sk(rcv).get("one", 0.5) + (0.10 if v * hand < -4.0 else 0.0) + (0.15 if len(self.ice(T)) > len(self.ice(opp(T))) else 0.0)
        return self.pt - self.one_t > 14.0 and (u > 57.0 and abs(v) < 17.0 or len(self.ice(T)) > len(self.ice(opp(T))))

    def forehand(self, pid: str, T: str, frm: Any, at: Any = None) -> bool:
        """Does a puck from there reach him on the side of the stick he can hit it with? A right shot needs it from his right."""
        st = at or self.mt.pos[pid]
        gx, gy = self.ab(T, NET_X, 0.0)
        ax, ay, bx, by = gx - st[0], gy - st[1], frm[0] - st[0], frm[1] - st[1]
        side = (ax * by - ay * bx) / (math.hypot(ax, ay) * math.hypot(bx, by) + 1e-6)
        return (side if self.sk(pid).get("hand") == "R" else -side) > -0.12

    def open_net(self, T: str) -> bool:
        """Have they pulled their goalie?"""
        g = self.mt.goalie_on.get(opp(T))
        return g is None or g not in self.mt.pos or len([p for p in self.ice(opp(T)) if p != g]) >= 6

    def on_forehand(self, pid: str) -> bool:
        """Is the puck he is carrying on the forehand side of his body?"""
        st, f = self.mt.pos[pid], self.mt.agent(pid)["face"]
        off = -(self.puck[0] - st[0]) * math.sin(f) + (self.puck[1] - st[1]) * math.cos(f)      # + = his right
        return (off if self.sk(pid).get("hand") == "R" else -off) > -1.3

    def may(self, name: str, cap: int, p: float) -> bool:
        """Trick plays stay special: a limit for the night on each one, and no two close together."""
        if self.used.get(name, 0) >= cap or self.pt - self.used.get("_t", -99.0) < 330.0:
            return False
        return self.rng.random() < p

    def trick(self, pid: str, name: str) -> None:
        self.st["trick"] += 1
        self.used[name] = self.used.get(name, 0) + 1
        self.used["_t"] = self.pt  # type: ignore[assignment]
        self.mt.trick(pid, name, self.pt, self.gc)

    def fire(self, own: str, x: float, y: float, pw: float, src: str) -> None:
        T = self.side
        a = math.atan2(y - self.puck[1], x - self.puck[0])
        self.st["hold"] += int((self.pt - self.held) * 100)
        self.owner, self.mode, self.side, self.aim, self.changing = None, "loose", None, None, None
        self.pv = [math.cos(a) * pw, math.sin(a) * pw]
        self.loose_info = {"src": src, "side": T, "u0": self.rel(T, *self.puck)[0], "not": own}
        self.cool[own] = self.pt + 0.7
        self.mt.pose(own, P_PASS, 0.3)
        self.mt.fx.append(["dump", own])
        self._t_shape = -1.0

    def off_boards(self, T: str, own: str, q: str, u: float, v: float) -> None:
        """Chips it off the boards past a flat-footed man and goes around him to get it back."""
        self.trick(own, "bank")
        x, y = self.ab(T, u + 13.0, math.copysign(42.4, v))
        self.fire(own, x, y, self.rng.uniform(38.0, 46.0), "bank")
        self.loose_info["not"] = None
        self.cool[own], self.slow[q] = self.pt + 0.25, self.pt + 0.8

    def fake_across(self, own: str, T: str, q: Optional[str], opts: List[Tuple[float, str, float, float]], v: float) -> bool:
        """Winds up for the one-timer, freezes his man, and slides it across."""
        far = next((o for o in opts if self.rel(T, *self.mt.pos[o[1]][:2])[1] * v < 0 and o[3] > 2.5), None)
        if far is None:
            return False
        self.mt.fx.append(["fake", own])
        if q is not None:
            self.slow[q] = self.pt + 0.7
        self.send(own, far[1], far[3])
        self.mt.pose(own, P_SHOOT, 0.35)
        self.trick(own, "fake_one_timer")
        return True

    def runner(self, T: str, own: str, u: float) -> bool:
        """A forward level with the puck and moving, ready to go after it when it is thrown in."""
        return any(z != own and not self.isd(z) and z not in self.mt.heading and self.rel(T, *self.mt.pos[z][:2])[0] > u - 11.0
                   and self.mt.pos[z][2] * self.mt.dir(T, self.gc) > 6.0 for z in self.ice(T))

    def go_in(self, T: str, own: str, u: float, v: float, near: float, held: float, opts: List[Tuple[float, str, float, float]]) -> bool:
        """Getting into their end. Somebody holding the line means the puck goes in deep and the forwards go after it. It is
        carried in only with room, with numbers, or by a man who can really handle it."""
        n, m = len(self.ice(T)), len(self.ice(opp(T)))
        if BLUE - 13.0 < u < BLUE and held > (1.1 if near > 8.0 else 0.35) and n > 3 and self.arm is None and self.caught_in(T, own) and not (n > m and near > 4.0) and not (T == self.due()[0] and self.left() < 6.0):
            self.st["dump_off"] = self.st.get("dump_off", 0) + 1
            self.dump(T, own, u, v)                            # a mate is offside: in it goes, and he comes back out and tags up
            return True
        if not -24.0 < u < BLUE + 2.0:
            if u <= -24.0:
                self.way.pop(T, None)
            return False
        if n > m and m >= 3 and n >= 4:                    # a man up: back to the trailer, who comes through at full speed
            w = self.way.get(T)
            if w is None:
                w = self.way[T] = ("drop" if self.rng.random() < 0.72 else "carry", self.pt)
            if w[0] == "drop" and u < 8.0 and held > 0.3:
                best = None
                for _val, q, p, lane in self.options(T):
                    st = self.mt.pos[q]
                    a, b = self.rel(T, st[0], st[1])
                    if 7.0 < u - a < 34.0 and abs(b - v) < 20.0 and lane > 2.5 and self.rel(T, st[2], st[3])[0] > 6.0 and (best is None or a > best[0]):
                        best = (a, q, lane)
                if best is not None:
                    self.way[T] = ("carry", self.pt)
                    self.st["drop"] = self.st.get("drop", 0) + 1
                    self.send(own, best[1], best[2], true=True)
                    self.pass_["type"] = "drop"
                    self.moves[-1]["ptype"] = "drop"
                    return True
            return False
        if n == 3 or n < m:
            return False
        t = self.sk(own)
        ahead = [self.rel(T, *self.mt.pos[z][:2]) for z in self.ice(opp(T))]
        wall_up = sum(1 for a, b in ahead if 0.0 < a - u < 34.0 and abs(b - v) < 30.0)
        w = self.way.get(T)
        if self.arm is None and u > -2.0 and held > 0.15:
            # he reads the line in front of him every stride: how many are set, how tight, who is with him, what is left in his legs
            shut, help_ = self.wall_of(T, u, v), self.level(T, own, u)
            gone = self.mt.tired(own, self.gc)
            if self.odd(T) or shut <= 1 or shut == 2 and help_ >= 2 and near > 11.0:
                w = self.way[T] = ("carry", self.pt)
            elif u > 8.0 and (shut >= 3 and help_ <= 1 or shut >= 4 or shut == 2 and help_ == 0 or gone > 0.8) and near < 17.0:
                w = self.way[T] = ("dump", self.pt)
        if w is None or self.pt - w[1] > 9.0:
            X, _S = self.due()
            k = 0.92 + 0.40 * max(0.0, t["ctl"] - 0.5) + (0.20 if wall_up <= 1 else (0.0 if wall_up <= 2 else -0.12)) - {"aggressive": 0.10}.get(str(self.team[T]["fc"]), 0.0) + (0.06 if X == T and 2.0 < self.left() < 9.0 else 0.0)
            w = self.way[T] = ("carry" if self.odd(T) or u < 0.0 or self.rng.random() < k else "dump", self.pt)
        if w[0] == "carry" or self.odd(T):
            return False
        if n == 4 and m == 4 and self.level(T, own, u) >= 1:      # four on four there is room: they keep it, and come back with it if they must
            return self.keep_it(T, own, u, v, near)
        if u > 1.5 and (near < 8.0 or u > 14.0) and held > (0.12 if near < 4.5 else 0.5) and (self.runner(T, own, u) or u > 21.0 or near < 4.5):      # somebody has to be there to go after it
            if self.keep_it(T, own, u, v, near):              # there is still somebody to give it to
                return True
            self.dump(T, own, u, v)
            return True
        return False

    def caught_in(self, T: str, own: str) -> bool:
        """Somebody of ours is already over their line. Now and then the man with the puck does not see him."""
        for p in self.ice(T):
            a = self.rel(T, *self.mt.pos[p][:2])[0]
            if p == own or a <= BLUE + 2.4 or a < BLUE + 5.0 and self.rel(T, *self.mt.pos[p][2:4])[0] < -5.0:
                continue
            jump = self.mt.loose_line.get(p, -1.0)
            if jump <= self.gc or zlib.crc32(f"{p}|{jump:.1f}".encode()) % 100 < 60:
                return True
        return False

    def keep_it(self, T: str, own: str, u: float, v: float, near: float) -> bool:
        """At their line with the way closed: a man level or ahead who is open, or back to a defenceman to go again."""
        if near > 5.0 and self.pt - self.held < 0.45:
            return False                                       # he has a look first
        again = self.pt - self._side.get(T, -99.0) < 6.0       # once across the line is a play, five times is hot potato
        for _val, q, p, lane in self.options(T):
            a, _b = self.rel(T, *self.mt.pos[q][:2])
            if p > 0.58 and lane > 3.0 and a > u - 8.0 and (not again or a > u + 6.0):
                self._side[T] = self.pt
                self.send(own, q, lane)
                return True
        if self.pt - getattr(self, "_regroup", -99.0) > 9.0 and self.left() > 7.0 and near > 4.5 and self.rng.random() < 0.55:
            best = None
            for q in self.ice(T):
                if q == own or not self.isd(q) or q in self.mt.heading:
                    continue
                x, y = self.mt.pos[q][:2]
                a, _b = self.rel(T, x, y)
                free, lane = self.near(opp(T), x, y)[0], self.lane_clear(T, x, y)
                if max(-4.0, u - 26.0) < a < u - 6.0 and abs(_b - v) < 34.0 and free > 13.0 and lane > 5.0 and (best is None or free > best[0]):
                    best = (free, q, lane)
            if best is not None:
                self._regroup = self.pt
                self.st["regroup"] = self.st.get("regroup", 0) + 1
                self.way.pop(T, None)
                self.send(own, best[1], best[2])
                return True
        return False

    def next_man(self, T: str, own: str, u: float, v: float) -> bool:
        """Is there a mate who gets to the corner first? The cycle is a play to somebody, not a chip to nobody."""
        x, y = self.ab(T, 90.0, (1.0 if v >= 0 else -1.0) * 31.0)
        mine = min((math.hypot(self.mt.pos[q][0] - x, self.mt.pos[q][1] - y) for q in self.ice(T) if q != own), default=99.0)
        return mine < 30.0 and mine < self.near(opp(T), x, y)[0] + 2.0

    def cycle(self, T: str, own: str, u: float, v: float) -> None:
        """A man on him against the wall: he leaves it low for the next man in and rolls away."""
        s = 1.0 if v >= 0 else -1.0
        self.st["cycle"] = self.st.get("cycle", 0) + 1
        self.hunt = (T, self.pt + 3.0)
        if u < 78.0:
            x, y, pw = 92.0, s * 33.0, 26.0 + 0.55 * max(0.0, 84.0 - u)
        elif self.rng.random() < 0.25:
            x, y, pw = 97.0, -s * 8.0, 52.0                     # behind the net to the other side
        else:
            x, y, pw = 58.0, s * 40.5, 40.0                     # back up the wall
        self.fire(own, *self.ab(T, x, y), pw, "cycle")
        self.loose_info["to"] = T
        self.cool[own] = self.pt + 0.9

    def dump(self, T: str, own: str, u: float, v: float) -> None:
        s = 1.0 if v >= 0 else -1.0
        self.st["dump"] += 1
        self.ride(own)
        self.hunt = (T, self.pt + 7.5)
        for z in self.ice(opp(T)):                          # they read it early: one step to turn, then they are gone
            if self.isd(z) and self.rel(T, *self.mt.pos[z][:2])[0] > u:
                self.slow[z] = self.pt + 0.55
        r = self.rng.random()
        flip = self.pt + self.rng.uniform(0.75, 1.0) if self.rng.random() < 0.86 else 0.0      # up and over the sticks at the line
        if r < 0.10:                                       # chipped past the defenceman: he skates onto it himself
            x, y = self.ab(T, 90.0, s * 36.0)
            self.mt.hint("dump", self.pt, self.gc, T, None, None, tuple(self.puck), (x, y), dump=True)
            self.fire(own, x, y, self.rng.uniform(46.0, 53.0), "dump")
            self.loose_info["air"] = flip
            self.cool[own] = self.pt + 0.4
            return
        cross = r < 0.72
        x, y = self.ab(T, 99.0, (-s if cross else s) * self.rng.uniform(24.0, 33.0))
        self.mt.hint("dump", self.pt, self.gc, T, None, None, tuple(self.puck), (x, y), dump=True, ptype="rim" if cross else None)
        self.fire(own, x, y, self.rng.uniform(52.0, 61.0), "dump")
        self.loose_info["air"] = flip

    def clear(self, T: str, own: str, u: float, v: float) -> None:
        s = 1.0 if v >= 0 else -1.0
        d_, _q = self.near(opp(T), *self.puck)
        stuck = self.pin.get(T, 0) >= 3 or self.mt.tired(own, self.gc) > 0.6
        self.st["clear"] = self.st.get("clear", 0) + 1
        panic = not self.short(T) and d_ < 9.0 and self.rng.random() < (0.60 if stuck else 0.22) * (1.25 - 0.5 * self.sk(own).get("cmp", 0.5))
        self.st["panic"] = self.st.get("panic", 0) + int(panic)
        hard = self.short(T) or panic                      # a man down it goes all the way. At even strength it is off the glass and out, unless he panics
        if self.short(T) and u < -BLUE - 8.0 and self.rng.random() < 0.16:
            pts = [q for q in self.ice(opp(T)) if self.isd(q) or self.rel(T, *self.mt.pos[q][:2])[0] > -52.0]
            pts = [q for q in pts if -56.0 < self.rel(T, *self.mt.pos[q][:2])[0] < -BLUE + 1.0 and math.hypot(self.mt.pos[q][0] - self.puck[0], self.mt.pos[q][1] - self.puck[1]) > 14.0]
            if pts:                                        # he gets it off his stick, and the man at the point keeps it in
                q = min(pts, key=lambda q: abs(self.rel(T, *self.mt.pos[q][:2])[1] - s * 30.0))
                st = self.mt.pos[q]
                self.st["kept"] = self.st.get("kept", 0) + 1
                self.fire(own, st[0], st[1], self.rng.uniform(46.0, 58.0), "clear")
                self.loose_info["to"] = opp(T)
                self.loose_info["for"] = q
                return
        there = any(-62.0 < a < -12.0 and s * b > 20.0 for q in self.ice(opp(T)) for a, b in [self.rel(T, *self.mt.pos[q][:2])])      # he looks up: the point man is waiting on this wall
        if there and u < -66.0 and abs(v) < 22.0:
            s, there = -s, any(-62.0 < a < -12.0 and -s * b > 20.0 for q in self.ice(opp(T)) for a, b in [self.rel(T, *self.mt.pos[q][:2])])
        x, y = self.ab(T, 60.0 if hard else 12.0 if there else -4.0, s * (37.0 if hard else 40.0))
        d = math.hypot(x - self.puck[0], y - self.puck[1])
        if panic:
            x, y = self.ab(T, 97.0, s * self.rng.uniform(8.0, 30.0))
        self.fire(own, x, y, self.rng.uniform(96.0, 112.0) if panic else self.rng.uniform(72.0, 88.0) if hard else clamp(20.0 + 0.55 * d + self.rng.uniform(-3.0, 4.0), 34.0, 56.0), "clear")
        if there:                                          # high off the glass, over his head
            self.loose_info["air"] = self.pt + clamp((-14.0 - u) / (0.8 * max(20.0, math.hypot(*self.pv))), 0.45, 1.15)
        elif not hard:
            self.loose_info["air"] = self.pt + 0.45

    def deke(self, own: str, q: str) -> None:
        t, d = self.sk(own), self.sk(q)
        self.st["deke"] += 1
        self.cool[own] = self.pt + 3.0
        self.fk = {"pid": own, "q": q, "t0": self.pt, "s": 1.0 if self.rng.random() < 0.5 else -1.0, "beat": False}
        T = self.side
        p = sig(-0.25 + 3.0 * (0.7 * t["dek"] + 0.3 * t["agi"] - 0.65 * d["dfr"] - 0.35 * d["agi"]) + 0.5 * self.tilt(T) + 0.35 * self.mt.skills.confidence(own))
        st, sq = self.mt.pos[own], self.mt.pos[q]
        if self.rng.random() < p:
            self.st["beat"] += 1
            self.cool[q] = self.pt + 1.2
            self.slow[q] = self.pt + 1.0
            h = math.atan2(sq[1] - st[1], sq[0] - st[0])
            side = -self.fk["s"]                               # the way he really goes
            self.fk["beat"] = True
            sp = math.hypot(st[2], st[3])
            a = h + side * 0.9
            k = sp * 0.34                                       # one stride the wrong way first: that is the lie
            st[2], st[3] = st[2] * 0.85 + k * math.cos(h + self.fk["s"] * 1.5), st[3] * 0.85 + k * math.sin(h + self.fk["s"] * 1.5)
            self.fk["a"], self.fk["sp"] = a, max(sp, 15.0)
            self.mt.pose(own, MV.DEKE_OPEN, 0.24)
            self.mt.agent(own)["head"] = a if T and self.mt.dir(T, self.gc) > 0 else a + math.pi
            self.mt.skills.feel(own, 0.06)
            name = None
            if t["dek"] > 0.72 and self.rng.random() < 0.03 + 0.06 * t["dek"]:
                name = self.rng.choice(("toe_drag", "between_legs", "spin") if t["elite_hands"] else ("toe_drag", "spin"))
            self.fk["name"] = name or ("toe_drag" if t["dek"] > 0.55 and self.rng.random() < 0.25 else "spin" if self.rng.random() < 0.08 else None)
            self.mt.fx.append(["deke", own])
            if name:
                self.trick(own, name)
        else:
            self.cool[q] = self.pt + 0.5
            self.mt.pose(own, MV.SHOULDER_FAKE, 0.35)
            if self.rng.random() < 0.55:
                self.fk = None
                self.mt.pose(q, P_POKE, 0.3)
                self.knock(q, own)

    # ── the scheduled shot
    def start_final(self, X: str, S: Optional[str]) -> None:
        a = (self.B or {}).get("att") or {}
        if S is None or S not in self.ice(X) or self.absent():
            return
        ast = [p for p in reversed(a.get("assist_ids") or []) if p in self.ice(X) and p != S]
        pu, _pv = self.rel(X, *self.puck)
        R = self.left()
        up_ = len(self.ice(X)) > len(self.ice(opp(X))) and a.get("outcome") != "GOAL" and not a.get("empty_net")
        lead = 5.4 + (2.6 if a.get("outcome") == "GOAL" else 1.8) * (len(ast) or (1 if up_ else 0)) + max(0.0, 45.0 - pu) / 14.0
        if R > lead:
            return
        ch = str(a.get("chance") or "")
        if ch in ("slot", "high_danger", "perimeter", "rebound", "") and not a.get("empty_net"):
            # where this team likes to shoot from: some throw it at the net from anywhere, some work for the good one
            d = random.Random(zlib.crc32(f"{self.mt.loop.lg.seed}|from|{(self.B or {}).get('key')}".encode())).random()
            k = {"passive": 0.10, "aggressive": 0.50}.get(str(self.team[X]["tac"].get("shot_selection")), 0.27) * (0.4 if a.get("outcome") == "GOAL" else 1.0)
            man_up = len(self.ice(X)) > len(self.ice(opp(X)))
            xg = float(a.get("xg") or 0.0)
            if xg > 0.0:                                       # expected goals say where from: the good ones come from in front, the poor ones from outside
                good, fair = xg >= 0.105, xg >= 0.06
                lean = {"passive": -0.08, "aggressive": 0.12}.get(str(self.team[X]["tac"].get("shot_selection")), 0.0)
                d = clamp(d + lean, 0.0, 0.999)
                if good:
                    ch = "high_danger" if d < 0.52 else "slot" if d < 0.90 or not man_up else "dot"
                elif fair:
                    ch = ("dot" if d < 0.55 else "slot" if d < 0.85 else "high_danger") if man_up else ("slot" if d < 0.72 else "high_danger" if d < 0.80 else "hash")
                elif xg >= 0.03:
                    ch = ("point" if self.isd(S) and d < 0.6 else "dot") if man_up else "point" if self.isd(S) and d < 0.75 else ("slot" if d < 0.28 else "hash" if d < 0.62 else "perimeter")
                else:
                    ch = "point" if self.isd(S) or d > 0.75 else ("dot" if man_up else "perimeter" if d < 0.45 else "hash")
            elif man_up:                                       # the power play is built for three shots: the dot, the bumper, and the stuff at the net
                ch = ("point" if d < 0.42 else "dot" if d < 0.85 else "slot") if self.isd(S) else ("dot" if d < 0.58 else "slot" if d < 0.78 else "high_danger" if d < 0.96 else "point")
            elif self.isd(S) and d < k * 2.7:
                ch = "point"
            elif ch == "perimeter" and d > 0.55:
                ch = "slot"
            elif d < k:
                ch = "hash"
        reg = REGION.get(ch, (58.0, 80.0, 0.0, 22.0))
        if a.get("empty_net"):
            reg = (-86.0, 74.0, 0.0, 41.0)                     # the net is empty: from wherever he gets it
        tipin = bool(ast) and self.isd(ast[-1]) and not self.isd(S) and ch in ("slot", "high_danger", "rebound", "") and not a.get("empty_net") and random.Random(
            zlib.crc32(f"{self.mt.loop.lg.seed}|tipin|{(self.B or {}).get('key')}".encode())).random() < 0.62
        if tipin:
            reg = (75.0, 84.0, 0.0, 6.0)
        su, sv = self.rel(X, *self.mt.pos[S][:2])
        r = self.rng
        best = None
        for _ in range(8):
            u, av = r.uniform(reg[0] + 1.5, reg[1] - 1.5), r.uniform(reg[2] + 1.0, reg[3] - 1.0)
            v = av * (1.0 if r.random() < 0.5 else -1.0)
            if ast and r.random() < 0.88:                      # the side where the pass comes to his forehand
                v = av * (-1.0 if self.sk(S).get("hand") == "R" else 1.0)
            free, _q = self.near(opp(X), *self.ab(X, u, v))
            c = math.hypot(u - su, v - sv) * 0.6 - min(free, 12.0)
            if best is None or c < best[0]:
                best = (c, u, v)
        L = (best[1], best[2]) if not a.get("empty_net") else (clamp(su + 14.0, -70.0, 60.0), clamp(sv, -34.0, 34.0))
        spots = {S: L}
        side = -1.0 if L[1] > 0 else 1.0
        pas = [(74.0, side * 27.0), (94.5, side * 6.0), (60.0, side * 30.0)] if ch != "point" else [(76.0, -side * 32.0), (62.0, side * 34.0), (84.0, side * 26.0)]
        if ch == "dot":
            pas = [(37.0, side * 3.0), (68.0, side * 24.0), (88.0, side * 9.0)]
        soft = False
        if up_ and not ast and ch in ("dot", "slot"):          # the power play works for the pass across: somebody has to be there to make it
            cand = [p for p in self.ice(X) if p != S and self.rel(X, *self.mt.pos[p][:2])[0] < 80.0]
            if cand:
                ast = [min(cand, key=lambda p: min(math.hypot(q[0] - uu, q[1] - vv) for q in pas for uu, vv in [self.rel(X, *self.mt.pos[p][:2])]) - (6.0 if p == self.owner else 0.0))]
                soft = True
        for i, p in enumerate(reversed(ast)):
            uu, vv = self.rel(X, *self.mt.pos[p][:2])
            pick = min(pas, key=lambda q: math.hypot(q[0] - uu, q[1] - vv)) if i == 0 else (36.0, -side * 12.0)
            spots[p] = pick
            if tipin and i == 0:
                spots[p] = (37.0, clamp(vv, -20.0, 20.0))      # the last pass is his shot from the point
        if a.get("screened") or ch in ("point", "hash"):       # a shot from out there is meant for the stick in front
            for p in self.ice(X):
                if p not in spots and not self.isd(p):
                    spots[p] = (83.0, clamp(L[1] * 0.12, -2.5, 2.5))
                    break
        self.fin = {"chain": ast, "spots": spots, "reg": reg, "t0": self.gc, "goal": a.get("outcome") == "GOAL", "solo": a.get("outcome") == "GOAL" and not (a.get("assist_ids") or []),
                    "ch": ch, "tipin": tipin, "soft": soft}
        self.aim = None

    def seize(self, X: str, S: Optional[str]) -> None:
        """A real look, right now, for the man whose chance is coming: take it instead of waiting for the clock."""
        if S is None or self.gc < self.window[0] or S not in self.ice(X) or self.owner is None:
            return
        a = (self.B or {}).get("att") or {}
        pu, pv = self.rel(X, *self.puck)
        if pu < BLUE + 6.0:
            return
        ast = list(a.get("assist_ids") or [])
        own = self.owner
        if a.get("outcome") == "GOAL":                   # the helpers on the sheet have to be the men who made the play
            if self.helpers() or self.absent() or own != S and (not ast or own != ast[0]) or own == S and not ast and self.last_passer is not None:
                return
        su, sv = self.rel(X, *self.mt.pos[S][:2])
        free, _q = self.near(opp(X), *self.mt.pos[S][:2])
        ch = str(a.get("chance") or "")
        reg = REGION.get(ch, (58.0, 80.0, 0.0, 22.0))
        L = None
        if self.odd(X) and S in (self.rush or {}).get("up", ()) and ch not in ("point", "perimeter"):
            w = -1.0 if sv < 0 else 1.0
            L = (76.0, clamp(sv, -5.0, 5.0)) if own == S else (80.0, w * 6.5)
        elif own == S and reg[0] - 3.0 < pu < reg[1] + 3.0 and reg[2] - 2.0 <= abs(pv) <= reg[3] + 2.0 and (free > 7.0 or self.lane_clear(X, *self.ab(X, NET_X, 0.0)) > 4.0):
            L = (pu, pv)
        elif own == S and 58.0 < pu < 84.0 and abs(pv) < 17.0 and free > 6.0:
            L = (pu, pv)
        elif own != S and ch not in ("point",) and su > 60.0 and abs(sv) < 17.0 and free > 7.0 and self.lane_clear(X, *self.mt.pos[S][:2]) > 3.6:
            L = (su, sv)
        sty = str(self.team[X]["tac"].get("shot_selection") or "balanced")
        if L is None and own == S and a.get("outcome") != "GOAL" and sty != "passive" and pu > (28.0 if self.isd(S) else 44.0) and abs(pv) < 34.0 and pu < 80.0:
            quick = self.gc - self.entry_t < 4.5                 # off the rush, or from the point: the lane is there, so he lets it go
            if self.shooting_lane(X) > ((2.2 if sty == "aggressive" else 3.0) if quick or self.isd(S) else (2.8 if sty == "aggressive" else 4.0)):
                L = (pu, pv)
                reg = (pu - 7.0, pu + 9.0, max(0.0, abs(pv) - 8.0), abs(pv) + 8.0)
        if L is not None:
            self.fin = {"chain": [], "spots": {S: L}, "reg": reg, "t0": self.gc, "goal": a.get("outcome") == "GOAL", "solo": False, "ch": ch, "look": True}
            self.aim = None

    def finish(self, pt: float, own: str, T: str, S: Optional[str]) -> bool:
        """The play before the shot. True when this tick's decision is made."""
        fin = self.fin
        while fin["chain"] and fin["chain"][0] not in self.mt.pos:      # the man who was to feed him has gone off for a change
            fin["chain"].pop(0)
        if S not in self.mt.pos:
            return False
        lo, hi = self.window
        gc = self.gc
        late = clamp((gc - float(self.B["t"]) + 1.5) / 5.0, 0.0, 1.0)
        if S not in self.ice(T):
            return False
        if fin.get("soft") and own == S and fin["chain"] and gc > lo - 1.6:
            fin["chain"] = []                                  # no time to work it round again: his to shoot
        if fin["goal"]:                                        # nobody gets an assist without having had the puck
            todo = self.helpers()
            if todo != fin["chain"]:
                fin["chain"], self.aim = todo, None
                for i, p in enumerate(todo):
                    if p not in fin["spots"]:
                        a_, b_ = self.rel(T, *self.mt.pos[p][:2])
                        fin["spots"][p] = (clamp(a_, 40.0, 82.0), clamp(b_, -30.0, 30.0))
        while own in fin["chain"] and not fin["goal"]:
            fin["chain"] = fin["chain"][fin["chain"].index(own) + 1:]
            self.aim = None
        st = self.mt.pos[own]
        held = pt - self.held
        u, v = self.rel(T, *self.puck)
        reg = fin["reg"]
        if own == S and not fin["chain"]:
            near, _q = self.near(opp(T), st[0], st[1])
            sl = 2.5 + 10.0 * late
            inside = reg[0] - sl <= u <= reg[1] + sl * 0.4 and reg[2] - sl <= abs(v) <= reg[3] + sl
            frm_ = self._from(S) if self.moves and self.moves[-1].get("how") == "pass" else None
            good = frm_ is None or self.forehand(S, T, frm_)
            wind = 0.05 if good and held < 0.4 and fin["ch"] in ("slot", "high_danger", "rebound", "point", "dot") and self.rng.random() < 0.25 else 0.35 - 0.12 * self.sk(S)["one"]
            if not good and u < 78.0:
                wind = 0.30 if self.odd(T) and near < 6.0 else 0.62      # it came to the wrong side: he takes it across his body first
            if self.jug > pt and gc < hi - 0.5:
                return True                                    # it is jumping on his stick: get it flat first
            if self.B is not None and (self.B.get("att") or {}).get("empty_net") and gc >= lo and held > 0.25 and u > -88.0:
                if self.lane_clear(T, *self.ab(T, NET_X, 0.0)) > 2.6 or late > 0.4:
                    self.let_go(pt, own, False)
                    return True
            inside = inside or (u > 58.0 and abs(v) < 17.0 and near > 6.0)      # wide open in the slot: shoot
            early = float(self.B.get("t_eng", self.B["t"])) - gc
            if (fin["ch"] == "breakaway" or self.rush is not None and self.rush.get("d") == 0) and u > 63.0 and near > 5.0 and gc < hi - 1.4:
                if "across" not in fin:
                    fin["across"], fin["from"] = pt, (1.0 if v >= 0 else -1.0)
                    self.st["across"] = self.st.get("across", 0) + 1
                    self.mt.pose(own, MV.DEKE_ACROSS, 0.5)
                if pt - fin["across"] < 0.45 and u < 80.0:
                    self.aim = (86.0, -fin["from"] * 7.0)
                    return True
            if self.one and held < 0.35 and gc >= lo - 0.12 and u > 46.0:      # first time, straight off the pass
                self.let_go(pt, own, False)
                return True
            if inside and u < 62.0 and near > 6.0 and held < wind and held > 0.08 and fin["ch"] in ("point", "hash", "dot", "perimeter", "slot"):
                self.mt.pose(own, MV.SLAP_WIND, 0.16)
            front = u > 58.0 and abs(v) < 17.0 and u < NET_X - 1.0
            if front and gc >= lo and self.jug <= pt and held >= (0.05 if good else 0.22):
                lane = self.lane_clear(T, *self.ab(T, NET_X, 0.0))
                if lane > 1.5 or near > 5.0 or held > 0.45:
                    self.let_go(pt, own, False)                # he has it in front of the net: it goes, whoever else is open
                    return True
            if early > 3.0 and near < 9.0 and held < 1.0 and not (fin.get("look") and (inside or self.odd(T))):
                return False                               # time to work for a better one
            if gc >= lo and u > BLUE and held >= wind and inside:
                lane = self.lane_clear(T, *self.ab(T, NET_X, 0.0))
                if near > 4.0 or lane > 2.5 or late > 0.1 or held > 1.1:
                    self.let_go(pt, own, False)
                    return True
            if gc >= hi - 1.2 and not (self.B.get("att") or {}).get("empty_net") and (u > NET_X - 3.0 or u > 78.0 and abs(v) > 2.0 * (NET_X - u) + 7.0):
                self.aim = (76.0 if abs(v) > 8.0 else 84.0, math.copysign(7.0 if u < NET_X else 13.0, v if abs(v) > 1.0 else 1.0))      # no angle from here: out in front with it first
                if gc < hi - 0.3 or self.more_time():
                    return True
            if gc >= hi - 0.3 and u < BLUE + 3.0 and not (self.B.get("att") or {}).get("empty_net") and self.more_time():
                return False
            if gc >= hi - 0.3:
                self.let_go(pt, own, u < BLUE)
                return True
            if u > BLUE and self.aim is None:
                self.aim = fin["spots"][S]
            return u > BLUE
        if u < BLUE - 2.0 and late < 0.6:
            tgt = fin["chain"][0] if fin["chain"] else S
            if held > 0.5 and pt >= self.think:
                o = next((o for o in self.options(T) if o[1] == tgt), None)
                if o is not None and o[2] > 0.7 and self.rng.random() < 0.6:
                    self.send(own, tgt, o[3])
                    return True
            return False
        tgt = fin["chain"][0] if fin["chain"] else S
        if fin["solo"] and own != S:                    # an unassisted goal: the puck comes loose and he pounces
            d, q = self.near(opp(T), *self.puck)
            if (d < 8.0 or late > 0.0) and held > 0.3:
                x, y = self.mt.pos[S][:2]
                a = math.atan2(y - self.puck[1], x - self.puck[0])
                if q is not None:
                    self.mt.pose(q, P_POKE, 0.3)
                    self.last_touch = q
                self.drop(None, "poke", (math.cos(a) * 30.0, math.sin(a) * 30.0))
                self.loose_info.update({"to": T, "for": S})
                return True
            return False
        lane = self.lane_clear(T, *self.mt.pos[tgt][:2])
        tu, tv = self.rel(T, *self.mt.pos[tgt][:2])
        home = math.hypot(tu - fin["spots"].get(tgt, (tu, tv))[0], tv - fin["spots"].get(tgt, (tu, tv))[1])
        early = gc < lo - (0.5 if tgt == S and self.across(S, T, tuple(self.puck)) else 1.2) and tgt == S or fin.get("look") and self.odd(T) and u < 50.0 and lane < 9.0
        if held > 0.35 and not early and tu > BLUE - 1.0 and ((lane > 3.2 and home < 15.0) or held > 1.5 and lane > 2.4 or held > 3.0 or late > 0.5):
            self.send(own, tgt, lane, true=True)
            return True
        if held > 0.9 and lane <= 3.2 and u > BLUE and pt >= self.think:      # no lane yet: the carrier walks the puck, the other man slides open
            self.think = pt + 0.4
            if tgt in fin["spots"] and (tgt != S or fin["ch"] in ("point", "perimeter")):
                fin["spots"][tgt] = self.open_up(T, tgt, *fin["spots"][tgt], 7.0)
            if own != S:
                here = [(clamp(u + du, 30.0, 94.0), clamp(v + dv, -36.0, 36.0)) for du, dv in ((0.0, 9.0), (0.0, -9.0), (8.0, 0.0), (-8.0, 0.0))]
                tx, ty = self.mt.pos[tgt][:2]
                opps = [self.mt.pos[q][:2] for q in self.ice(opp(T))]

                def open_(p):
                    a, b = self.ab(T, *p)
                    return min((seg_dist(a, b, tx, ty, x, y)[0] for x, y in opps), default=9.0)
                self.aim = max(here, key=open_)
        if u > BLUE and self.aim is None and own not in fin["spots"]:
            self.aim = (clamp(u + self.rng.uniform(-10, 14), 34.0, 84.0), clamp(v + self.rng.uniform(-6, 6), -34.0, 34.0))
        return u > BLUE

    def in_the_way(self, T: str, want: Optional[str]) -> Optional[Tuple[float, float, str]]:
        """(distance off the line, how far down it, who) for the man who can really get in front of this shot."""
        gx, gy = self.ab(T, NET_X, 0.0)
        best = None
        for q in self.ice(opp(T)):
            if self.mt.agent(q)["down"] > self.pt:
                continue
            st = self.mt.pos[q]
            d, k = seg_dist(self.puck[0], self.puck[1], gx, gy, st[0], st[1])
            if 0.04 < k < 0.72 and math.hypot(gx - st[0], gy - st[1]) > 11.0:
                c = d - (2.0 if q == want else 0.0)
                if best is None or c < best[0]:
                    best = (c, d, k, q)
        return best[1:] if best else None

    def let_go(self, pt: float, S: str, forced: bool) -> None:
        T_ = self.sideof(S)
        att_ = (self.B or {}).get("att") or {}
        if not forced and not self.one and T_ in SIDES and self.gc < self.window[1] - 0.45 and not self.on_forehand(S) and self.rel(T_, *self.puck)[0] < 79.0 and not (
                self.rel(T_, *self.puck)[0] > 60.0 and abs(self.rel(T_, *self.puck)[1]) < 16.0 and self.near(opp(T_), *self.mt.pos[S][:2])[0] < 8.0):
            self.bring = pt + 0.35                             # onto the forehand first
            return
        self.shield = None
        if att_.get("outcome") == "BLOCKED" and T_ in SIDES:
            w_ = self.in_the_way(T_, att_.get("blocker_id"))
            if (w_ is None or w_[0] > 3.4) and self.gc < min(self.window[1], self.mt.next_real(self.B)) - 0.35 and not forced and self.gc < self._bwait.setdefault(self.B.get("key"), self.gc) + 3.0:
                if pt - self.held < 0.6 or self.rng.random() < 0.04:
                    self.mt.pose(S, MV.FAKE_SHOT, 0.35)
                return                                         # the lane is still empty: he waits for the traffic, he does not hit thin air
            if w_ is not None:
                self.shield = w_[2]
        if T_ in SIDES and self.robbed(T_) == "interference":      # a teammate is in the crease and on top of the goalie
            g = self.mt.goalie_on.get(opp(T_))
            near_ = min((p for p in self.ice(T_) if p != S), key=lambda p: math.hypot(*(a - b for a, b in zip(self.mt.pos[p][:2], self.mt.pos.get(g, [0, 0])[:2]))), default=None)
            if g in self.mt.pos and near_ is not None:
                self.mt.pose(near_, P_BATTLE, 0.8)
                self.mt.fx.append(["gint", near_, g])
                self.missed = {"k": "interference", "pid": near_, "t": self.gc}
        self.st["release"] += 1
        self.st["forced"] += int(forced)
        self.st["hold"] += int((pt - self.held) * 100)
        if T_ in SIDES:
            self.in_front(T_, S, self.rel(T_, *self.puck)[0])
        self.release = {"loc": (self.puck[0], self.puck[1]), "forced": forced}
        self.done = True

    def more_time(self) -> bool:
        """The shooter is not in the zone yet: hold the shot back, and whatever comes after it, if anything can wait."""
        B, (lo, hi) = self.B, self.window
        if self.gc > float(B["t"]) + (8.0 if not self.helpers() else 20.0):
            return False
        if not self.mt.push_next(B, 3.0):
            return False
        self.window = self.mt.window(B, self.gc)
        return self.window[1] > hi + 0.3

    def watch(self, pt: float) -> None:
        """Clock housekeeping for the next real event."""
        B = self.B
        if B is None or self.done:
            return
        X, S = self.due()
        t, (lo, hi) = float(B["t"]), self.window
        if X is None:
            if B.get("type") == "penalty_shot" and self.gc >= t - 0.12:
                # nobody is hauled down on a breakaway in his own end: the call waits until his team is on its way up the ice
                ps = B.get("ps") or {}
                A_, S_ = ps.get("side"), ps.get("shooter_id")
                going = A_ in SIDES and self.side == A_ and self.owner is not None and self.rel(A_, *self.puck)[0] > (0.0 if self.owner == S_ else BLUE)
                if not going and t < float(B.setdefault("t_eng", t)) + 14.0 and t + 0.25 < self.mt.next_real(B) - 1.5:
                    self.mt.slide(B, t + 0.2)
                    return
            if self.gc >= t - 1e-6:
                self.gc = t
                self.done = True
            return
        todo = self.helpers() if S in self.mt.pos and self.gc > hi - 6.0 else []
        if self.gc > hi - (0.6 + 2.0 * len(todo)) and S in self.mt.pos and (todo or not (self.owner == S and self.rel(X, *self.puck)[0] > BLUE + 4.0)) and self.mt.push_next(B, 4.0):
            self.window = (lo, hi) = self.mt.window(B, self.gc)
        if self.gc > t - 0.12:                           # not ready yet: the shot slides a little later
            if self.gc < hi:
                self.mt.slide(B, min(hi, self.gc + 0.2))
            elif S in self.mt.pos:
                st = self.mt.pos[S]
                a_, b_ = self.rel(X, *self.puck)
                if a_ > NET_X - 1.0 and abs(b_) > 5.0 and not ((B.get("att") or {}).get("empty_net")) and self.more_time():
                    return                                     # he is behind the goal line: nobody scores from there
                if self.owner == S:
                    self.let_go(pt, S, self.rel(X, *self.puck)[0] < BLUE)
                elif math.hypot(st[0] - self.puck[0], st[1] - self.puck[1]) < 6.0 or self.gc > min(hi + 0.9, self.mt.next_real(B) - 0.12):
                    self.owner, self.mode, self.side = S, "carry", X
                    self.let_go(pt, S, True)
            else:
                self.done = True
        if self.done or S not in self.mt.pos or self.gc < hi - 2.4 - 1.8 * len(todo) or self.mode == "pass" and (self.pass_ or {}).get("rcv") in ([S] + todo):
            return
        F = todo[0] if todo else S                       # the men who get the assists touch it first, as quickly as it takes
        # last call: whoever has it gives it up toward the shooter
        if self.mode == "carry" and self.owner != F and pt - self.held > 0.2:
            if self.side == X:
                self.send(self.owner, F, 9.0, true=True)
            else:
                d, q = self.near(X, *self.puck)
                x, y = self.mt.pos[F][:2]
                a = math.atan2(y - self.puck[1], x - self.puck[0])
                if q is not None:
                    self.mt.pose(q, P_POKE, 0.3)
                self.drop(None, "poke", (math.cos(a) * 34.0, math.sin(a) * 34.0))
                self.loose_info.update({"to": X, "for": F})

    # ── puck in motion
    def puck_step(self, pt: float, dt: float) -> None:
        mt = self.mt
        if self.mode == "carry" and self.owner in mt.pos:
            st, a, t = mt.pos[self.owner], mt.agent(self.owner), self.sk(self.owner)
            hand = -1.0 if t.get("hand") == "L" else 1.0
            f = a["face"]
            nr, nq = self.near(opp(self.side or "home"), st[0], st[1])
            busy = clamp((17.0 - nr) / 9.0, 0.25, 1.0)          # dusts it off with a man on him, quiet hands with room
            wob = math.sin(pt * (6.0 + 3.0 * t.get("dek", 0.5))) * (0.6 + 1.5 * t.get("dek", 0.5)) * busy
            side = hand * 0.9 + wob
            if nq is not None and nr < 6.5 and self.fk is None:  # his body between the man and the puck
                sq = mt.pos[nq]
                off = -(sq[0] - st[0]) * math.sin(f) + (sq[1] - st[1]) * math.cos(f)
                if abs(off) > 1.2:
                    side = -math.copysign(1.9, off) + 0.4 * wob
            fk = self.fk
            if fk is not None and fk["pid"] == self.owner:       # shows it on one side, pulls it to the other
                k_ = pt - fk["t0"]
                side = fk["s"] * (2.9 if k_ < 0.28 else -3.1)
            # with open ice he pushes it ahead and skates onto it
            sp_ = math.hypot(st[2], st[3])
            out_ = 4.6 * max(0.0, math.sin(pt * 2.9 + 2.0 * t.get("phase", 0.0))) * clamp((nr - 12.0) / 6.0, 0.0, 1.0) * clamp((sp_ - 14.0) / 6.0, 0.0, 1.0) if self.fk is None else 0.0
            if out_ > 1.0:
                side *= 0.45
            if pt < self.bring and self.fk is None:
                side = hand * 2.1
            elif pt < self.jug:                                  # off the heel, off the toe
                side = hand * 0.6 + 2.6 * math.sin(pt * 15.0)
                out_ += 1.2 + 1.2 * math.sin(pt * 9.0)
            self.pz = 0.9 * abs(math.sin(pt * 11.0)) if pt < self.jug else 0.0
            # screen-style axes: +90 degrees from the facing is his right hand side
            x, y = st[0] + (3.0 + out_) * math.cos(f) - side * math.sin(f), st[1] + (3.0 + out_) * math.sin(f) + side * math.cos(f)
            if self.battle is not None:                          # in the skates, kicked along the wall
                b_ = self.battle
                k_ = pt - b_["t0"]
                x, y = b_["at"][0] + b_["tx"] * 1.5 * math.sin(k_ * 7.0), b_["at"][1] + b_["ty"] * 1.5 * math.sin(k_ * 7.0)
            w = wall(x, y, 0.5)
            if w is not None:
                x, y = w[0], w[1]
            k = min(1.0, dt * 14.0)
            ox, oy = self.puck
            dx, dy = x - ox, y - oy
            mx, my = dx * k + st[2] * dt * (1 - k), dy * k + st[3] * dt * (1 - k)
            far = math.hypot(mx, my)
            if far > 3.4:                                      # it slides to him, it never appears on his stick
                mx, my = mx * 3.4 / far, my * 3.4 / far
            self.puck[0] += mx
            self.puck[1] += my
            keep_out(self.puck, ox, oy)
            self.pv = [st[2], st[3]]
            if math.hypot(self.puck[0] - st[0], self.puck[1] - st[1]) > 11.0 and pt - self.held > 0.5 and self.battle is None and self.fin is None:
                self.drop(None, "bobble", (st[2] * 0.5, st[3] * 0.5))      # it caught on the net and he left it behind
            return
        ox, oy = self.puck
        fx: List[str] = []
        step_puck(self.puck, self.pv, dt, fx)
        for k in fx:
            mt.fx.append(["cage" if k == "post" else k])       # the outside of the net is not the post
        if self.mode == "pass":
            P = self.pass_
            a = clamp(math.hypot(self.puck[0] - P["from"][0], self.puck[1] - P["from"][1]) / P["len"], 0.0, 1.0)
            self.pz = 2.2 * math.sin(math.pi * a) if P["type"] == "saucer" else (0.7 * abs(math.sin(pt * 13.0)) if P.get("hop") else 0.0)
            near_him = P["rcv"] in mt.pos and math.hypot(mt.pos[P["rcv"]][0] - self.puck[0], mt.pos[P["rcv"]][1] - self.puck[1]) < 15.0
            if "board" in fx and near_him and not P.get("kick"):      # off the wall right beside him: he still plays it
                P["kick"] = True
                P["eta"] = max(P["eta"], pt + 0.35)
            elif "board" in fx or pt > P["eta"] + (1.0 if near_him else 0.55):
                self.st["miss"] = self.st.get("miss", 0) + 1
                self.pv = [self.pv[0] * 0.84, self.pv[1] * 0.84]      # off a skate or a heel: it dies instead of running the length of the ice
                self.pass_, self.mode, self.side, self.pz = None, "loose", None, 0.0
                self.loose_info = {"src": "pass", "not": P["pid"], "side": self.sideof(P["pid"]), "u0": self.rel(self.sideof(P["pid"]) or "home", *P["from"])[0]}
                self._t_shape = -1.0
        if self.mode == "loose" and self.loose_info.get("src") == "look":
            self.pz = 3.0 if self.loose_info.get("over") else 0.6
            self.look_flight(pt, ox, oy)
            return
        if self.mode == "loose":
            up = float(self.loose_info.get("air") or 0.0) - pt
            self.pz = 5.5 * math.sin(math.pi * clamp(up / 0.9, 0.0, 1.0)) if up > 0.0 else 0.0
            if up > 0.0:
                self.loose_info["flew"] = True
                return
            if self.loose_info.pop("flew", None):              # comes down flat and loses most of its pace
                self.pv = [self.pv[0] * 0.66, self.pv[1] * 0.66]
        P = self.pass_ if self.mode == "pass" else None
        if P and P.get("one") and P["rcv"] in mt.pos and pt > P["eta"] - 0.32 and not P.get("up"):
            P["up"] = True
            mt.pose(P["rcv"], MV.ONE_T_READY, 0.5)             # the stick is already back when it gets there
        self.sticks(pt, dt, ox, oy)

    def hasty(self, side: str) -> bool:
        """One time in four somebody forgets, plays it anyway, and the whistle goes."""
        t = self._off.get(side)
        if getattr(self, "_hst", (None, False))[0] != t:
            self._hst = (t, self.rng.random() < 0.25 and self.left() > 7.0)
        return self._hst[1]

    def blade(self, pid: str) -> Tuple[float, float]:
        st, a = self.mt.pos[pid], self.mt.agent(pid)
        d = math.hypot(self.puck[0] - st[0], self.puck[1] - st[1])
        k = min(2.4, d) / max(d, 1e-6)
        return st[0] + (self.puck[0] - st[0]) * k, st[1] + (self.puck[1] - st[1]) * k

    def sticks(self, pt: float, dt: float, ox: float, oy: float) -> None:
        """Whoever's stick is really there plays the puck."""
        P = self.pass_ if self.mode == "pass" else None
        speed = math.hypot(*self.pv)
        close = []
        for side in SIDES:
            for q in self.ice(side):
                if self.mt.agent(q)["down"] > pt or (self.cool.get(q, 0.0) > pt and not (P and q == P["rcv"])):
                    continue
                bx, by = self.blade(q)
                d, _a = seg_dist(ox, oy, self.puck[0], self.puck[1], bx, by)
                if P is None and side in self._off and not self.hasty(side):
                    continue                                   # a mate is offside: hands off until they are all back out
                if d < 3.0:
                    close.append((d, q, side))
        if not close:
            return
        close.sort()
        if P is not None:
            for d, q, side in close:
                if q == P["rcv"] and self.pz < 0.8:
                    t = self.sk(q)
                    ok = 0.845 + 0.14 * t["ctl"] + (0.07 if self.short(opp(side)) else 0.0) - (0.015 if P.get("wide") else 0.0) - (0.16 if P.get("hop") else 0.0) - 0.0022 * max(0.0, speed - 50.0) - (0.06 if self.near(opp(side), *self.puck)[0] < 4.0 else 0.0)
                    if P["true"] or self.tilt(side) > 1.5:
                        ok = max(ok, 0.985)
                    if self.rng.random() < ok:
                        self.gain(q, "pass")
                    else:
                        a = self.rng.uniform(-math.pi, math.pi)
                        self.pass_ = None
                        if self.rng.random() < 0.6:              # knocks it down in front of himself and has it a moment later
                            self.drop(None, "bobble", (self.mt.pos[q][2] + 5 * math.cos(a), self.mt.pos[q][3] + 5 * math.sin(a)))
                            self.last_touch = q
                        else:
                            self.drop(None, "bobble", (self.pv[0] * 0.2 + 9 * math.cos(a), self.pv[1] * 0.2 + 9 * math.sin(a)))
                    return
                if side == self.sideof(P["pid"]) or q in P["seen"] or self.pz > 0.8 or d > 2.4 or pt - P["t0"] < 0.08:
                    continue
                P["seen"].add(q)
                t = self.sk(q)
                p = sig((-1.30 if self.rel(opp(side), *self.puck)[0] < -BLUE else -0.18) + (1.05 if P.get("wide") else 0.0) - 1.2 * (self.sk(P["pid"]).get("pas", 0.5) - 0.5) + 2.6 * (0.5 * t["stk"] + 0.5 * t["dfr"] - 0.5) - 0.02 * (speed - 55.0) + 0.55 * self.tilt(side) - (2.5 if P["true"] else 0.0))
                if self.rng.random() < p:
                    self.st["pick"] += 1
                    if self.rel(opp(side), *self.puck)[0] < -25.0:      # a pass given away in his own end
                        self.mt.turnovers[opp(side)]["give"] += 1
                    self.mt.fx.append(["tip", q])
                    if self.rng.random() < 0.5:
                        self.gain(q, "pick")
                    else:
                        a = math.atan2(self.pv[1], self.pv[0]) + self.rng.uniform(-1.3, 1.3)
                        self.pass_ = None
                        self.drop(None, "tip", (math.cos(a) * speed * 0.35, math.sin(a) * speed * 0.35))
                        self.last_touch = q
                    return
            return
        want = self.loose_info.get("for")
        if want is not None and pt - self.loose_info.setdefault("ft", pt) > 1.7:
            self.loose_info.pop("for", None)                    # it went past him: anybody's puck now
            want = None
        for d, q, side in close:
            t = self.sk(q)
            both = len({s for _d, _q, s in close}) > 1
            rate = 14.0 / (1.0 + max(0.0, speed - 20.0) / 14.0) * (0.35 if both else 1.0)
            rate *= math.exp(clamp(self.tilt(side), -2.2, 1.0) * (0.5 if both else 0.25)) * (0.7 + 0.6 * t["brd"])
            if want is not None and q != want:
                rate *= 0.12
            elif q == want and self.loose_info.get("src") in ("gpass", "set"):
                rate *= 7.0                                    # it was played to him, and he is looking at it
            lu, lv = self.rel(side, *self.puck)
            if both and 60.0 < lu < 89.0 and abs(lv) < 16.0 and not self.look_on(side):
                rate *= 0.12                                   # loose in front: the men with inside position sweep it away
            if lu > BLUE + 4.0 and self._sx_ == side and self.tilt(side) > -1.0 and self.loose_info.get("src") not in ("draw", "clear"):
                rate *= 1.5 if self.loose_info.get("src") != "dump" else 0.5      # it is their attack: they are facing it, and they want it back more
            if self.loose_info.get("src") == "draw" and side != self.loose_info.get("to") and pt < self.loose_info.get("until", 0.0):
                rate *= 0.02
            if self.loose_info.get("src") == "hit" and side != self.loose_info.get("to") and pt < self.loose_info.get("until", 0.0):
                rate *= 0.5
            if self.rng.random() < 1.0 - math.exp(-rate * dt):
                foe_ = self.near(opp(side), *self.puck)[0]
                n_ = int(self.loose_info.get("n") or 0)
                if want is None and n_ < 3 and self.left() > 2.5 and self.loose_info.get("src") not in ("draw", "set") and self.rng.random() < (0.28 if foe_ < 5.0 else 0.08 if foe_ < 10.0 else 0.03):
                    a = self.rng.uniform(-math.pi, math.pi)      # gets a piece of it, and it squirts free
                    if foe_ >= 5.0:
                        a = math.atan2(self.mt.pos[q][3], self.mt.pos[q][2]) + self.rng.uniform(-0.7, 0.7)
                    sp = self.rng.uniform(9.0, 24.0)
                    self.st["squirt"] = self.st.get("squirt", 0) + 1
                    self.mt.pose(q, MV.DIG if foe_ < 5.0 else MV.REACH, 0.35)
                    self.pv = [sp * math.cos(a), sp * math.sin(a)]
                    self.loose_info = {**self.loose_info, "n": n_ + 1, "src": "scrum"}
                    self.last_touch, self.cool[q] = q, pt + 0.35
                    self.mt.fx.append(["poke", q])
                    return
                self.gain(q, "loose")
                return

    # ── contact
    def knock(self, q: str, own: str) -> None:
        """q gets a stick on it."""
        self.st["poke"] += 1
        self.mt.fx.append(["poke", q])
        if self.infraction("poke", q, own):
            return
        if self.rng.random() < 0.35:
            if self.pt - self.held > 1.2 and self.near(self.sideof(q) or "home", *self.puck)[0] < 6.0:
                self.mt.turnovers[self.sideof(q) or "home"]["take"] += 1
            self.gain(q, "steal")
            return
        st = self.mt.pos[q]
        a = math.atan2(self.puck[1] - st[1], self.puck[0] - st[0]) + self.rng.uniform(-1.1, 1.1)
        sp = self.rng.uniform(12.0, 30.0)
        self.drop(None, "poke", (math.cos(a) * sp, math.sin(a) * sp))
        self.cool[own] = self.pt + 0.35
        self.last_touch = q

    def contests(self, pt: float, dt: float) -> None:
        if self.battle is not None:
            b = self.battle
            if "call" not in b and pt - b["t0"] > 0.3:         # nobody leaves a mate alone on the wall: the nearest man comes in
                near_ = sorted((math.hypot(self.mt.pos[p][0] - b["at"][0], self.mt.pos[p][1] - b["at"][1]), p) for s in SIDES for p in self.ice(s)
                               if p not in b["who"] and p not in self.mt.heading and self.cool.get(p, 0.0) < pt and self.mt.agent(p)["down"] < pt)
                own_ = self.sideof(b["who"][0]) or "home"
                near_ = [z for z in near_ if not (self.isd(z[1]) and self.rel(self.sideof(z[1]) or "home", *b["at"])[0] > -BLUE)] or near_      # in their end the points hold the line
                first_ = [next((z for z in near_ if self.sideof(z[1]) == s and z[0] < 42.0), None) for s in SIDES]      # never more than one more from each side
                first_ = sorted(z for z in first_ if z is not None)
                call_ = [p for d_, p in first_[:2 if self.rng.random() < 0.3 else 1]]
                if self.rel(own_, *b["at"])[0] < -BLUE and not any(self.sideof(p) == own_ for p in call_):      # the man in trouble gets the nearest of his own
                    call_ += [p for d_, p in near_ if self.sideof(p) == own_ and d_ < 80.0][:1]
                if call_ or pt - b["t0"] > 1.2:
                    b["call"] = call_
                if b.get("call"):
                    b["until"] = max(b["until"], pt + min(1.8, near_[0][0] / 24.0) + 0.9) if self.left() > 5.0 else b["until"]
            for p in list(b.get("call") or ()):
                if p in self.mt.pos and math.hypot(self.mt.pos[p][0] - b["at"][0], self.mt.pos[p][1] - b["at"][1]) < 7.5:
                    b["call"].remove(p)
                    b["who"].append(p)
                    b["until"] = max(b["until"], pt + self.rng.uniform(0.8, 1.6)) if self.left() > 3.0 else b["until"]
                    self.st["two_on"] = self.st.get("two_on", 0) + 1
                    self.mt.fx.append(["battle2", p])
            if pt >= min(b["until"], b["t0"] + 4.5):
                a, d = b["who"][:2]
                more = {s: [p for p in b["who"][2:] if self.sideof(p) == s] for s in SIDES}
                ta, td = self.sk(a), self.sk(d)
                p = sig(2.4 * (0.5 * ta["brd"] + 0.5 * ta["str"] - 0.5 * td["brd"] - 0.5 * td["str"]) + self.tilt(self.sideof(a) or "home") + 1.1 * (len(more[self.sideof(a) or "home"]) - len(more[self.sideof(d) or "away"])))
                win, lose = (a, d) if self.rng.random() < p else (d, a)
                if more[self.sideof(win) or "home"] and self.rng.random() < 0.6:      # his mate digs it out and is gone with it
                    win = more[self.sideof(win) or "home"][0]
                self.battle = None
                self.mt.pose(win, MV.ROLL_OFF, 0.4)
                self.mt.pose(lose, MV.HIT_BACK, 0.45)
                if self.rng.random() < 0.36 and self.left() > 3.0:      # nobody wins it: it comes out along the wall
                    k = self.rng.choice((-1.0, 1.0)) * self.rng.uniform(18.0, 32.0)
                    self.st["squirt"] = self.st.get("squirt", 0) + 1
                    self.last_touch = win
                    self.cool[a], self.cool[d] = pt + 0.5, pt + 0.5
                    self.drop(None, "scrum", (b["tx"] * k - b["n"][0] * 5.0, b["ty"] * k - b["n"][1] * 5.0))
                    return
                self.cool[lose] = pt + 0.8
                self.slow[lose] = pt + 0.5
                self.gain(win, "battle")
            return
        if self.mode != "carry" or self.owner is None:
            self.shadow.clear()
            return
        own, T = self.owner, self.side
        so, to = self.mt.pos[own], self.sk(own)
        g = self.mt.goalie_on.get(opp(T))
        gp = self.mt.pos.get(g) if g else None
        if gp is not None and self.cool.get(g, 0.0) < pt and math.hypot(gp[0] - self.puck[0], gp[1] - self.puck[1]) < 7.0 and self.rel(T, *self.puck)[0] < NET_X - 1.0:
            if self.due()[1] != own and self.rng.random() < 3.0 * dt:
                self.cool[g], self.cool[own] = pt + 2.0, pt + 0.5
                self.mt.pose(g, MV.G_POKE, 0.45)
                self.mt.fx.append(["poke", g])
                a = math.atan2(self.puck[1] or 0.1, 0.0) + self.rng.uniform(-0.5, 0.5)
                self.last_touch = g
                self.drop(None, "poke", (30.0 * math.cos(a), 30.0 * math.sin(a)))
                return
        # once in a hundred games the referee cannot get out of the way of a man coming through the neutral zone
        if self.gc > 60.0 and not self.mt.__dict__.get("_ref_way") and abs(so[0]) < BLUE + 6.0 and abs(so[1]) < 32.0 and pt - self.held > 0.3 and math.hypot(so[2], so[3]) > 12.0 and self.left() > 6.0 and self.fin is None and self.mt.loop.odd("ref") and self.rng.random() < 0.25 * dt:
            self.mt._ref_way = True
            self.mt.fx.append(["ref_way", own])
            self.mt._events.append({"type": "ref_way", "t": self.gc, "pt": round(pt, 2), "meta": {"side": T, "player_id": own}})
            self.mt.pose(own, MV.HIT_BACK, 0.45)
            self.cool[own], self.slow[own] = pt + 0.9, pt + 0.7
            a = self.rng.uniform(-math.pi, math.pi)
            self.drop(None, "bobble", (so[2] * 0.3 + 12 * math.cos(a), so[3] * 0.3 + 12 * math.sin(a)))
            return
        # hands: a weak puck handler with a man on him loses it by himself now and then, a good one hardly ever
        if pt - self.held > 0.3 and self.tilt(T) < 2.0 and self.near(opp(T), so[0], so[1])[0] < 9.0 and self.rng.random() < (0.34 if self.rel(T, *self.puck)[0] > -BLUE else 0.16) * (1.0 - to["ctl"]) ** 2 * dt:
            a = self.rng.uniform(-math.pi, math.pi)
            self.st["fumble"] += 1
            self.cool[own] = pt + 0.5
            self.mt.fx.append(["fumble", own])
            self.drop(None, "bobble", (so[2] * 0.5 + 11 * math.cos(a), so[3] * 0.5 + 11 * math.sin(a)))
            return
        deep = self.rel(T, *self.puck)[0] > BLUE + 4.0          # settled in their end he keeps his body between the man and the puck
        for q in self.ice(opp(T)):
            if self.cool.get(q, 0.0) > pt or self.mt.agent(q)["down"] > pt:
                continue
            sq = self.mt.pos[q]
            d = math.hypot(sq[0] - so[0], sq[1] - so[1])
            if d > 7.5:
                continue
            t = self.sk(q)
            dp = math.hypot(sq[0] - self.puck[0], sq[1] - self.puck[1])
            was_ = self.shadow.get(q, 0.0)
            on = self.shadow[q] = min(3.0, was_ + dt) if d < 6.0 else 0.0
            if was_ < 1.0 <= on and math.hypot(so[2], so[3]) > 12.0 and self.infraction("chase", q, own):
                return
            # the body
            close = ((sq[2] - so[2]) * (so[0] - sq[0]) + (sq[3] - so[3]) * (so[1] - sq[1])) / max(d, 0.5)
            if d < 4.4 and close > 7.0 and pt - self.held > 0.15 and self.no_hit.get(q, 0.0) < pt:
                go = (0.10 if self.job.get(q, (0, 0, 0, ""))[3] == "gap" else 0.0) + 0.01 + 0.05 * t["agg"] + 0.02 * t["chk"] + t["bias"]["hit"] * 0.04 + 0.08 * (self.team[opp(T)]["urg"] - 0.35)
                self.no_hit[q] = pt + 1.5
                if self.rng.random() < go:
                    self.cool[q] = pt + 0.9
                    self.hit(q, own, close)
                    return
            # the wall
            if d < 5.4 and wall(so[0], so[1], 7.0) is not None:
                w = self.wall_t.get(q, 0.0) + dt
                self.wall_t[q] = w
                if w > 0.25 and self.rng.random() < (1.5 if deep else 2.6) * dt:
                    self.wall_t[q] = 0.0
                    self.st["battle"] += 1
                    X, _S = self.due()
                    wx, wy = wall(so[0], so[1], 7.0)[:2]
                    nx, ny = so[0] - wx, so[1] - wy             # from the ice to the boards
                    nn = math.hypot(nx, ny) or 1.0
                    nx, ny = nx / nn, ny / nn
                    bx, by = so[0] + nx * 1.2, so[1] + ny * 1.2
                    w_ = wall(bx, by, 2.4)
                    if w_ is not None:
                        bx, by = w_[0], w_[1]
                    self.battle = {"who": [own, q], "at": (bx, by), "t0": pt, "n": (nx, ny), "tx": -ny, "ty": nx, "drift": self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.8, 2.6), "bang": pt + 0.15,
                                   "until": pt + self.rng.uniform(1.4, 3.2) * (0.5 if X and self.left() < 5 else 1.0)}
                    self.infraction("wall", q, own)
                    self.mt.fx.append(["battle", q])
                    return
            else:
                self.wall_t[q] = 0.0
            # the stick
            if dp < 7.4:
                rate = (0.95 if dp < 5.4 else 0.55) * (0.6 + 0.8 * t["stk"]) * (1.0 + 0.8 * on)
                if self.rel(T, *self.puck)[0] < -BLUE:           # his back to the man, the wall or the net beside him
                    rate *= 0.42 if pt - self.held < 0.8 else 0.56
                elif deep and self.tilt(T) > -1.2:
                    rate *= 0.55
                if self.last_man() and T != (self.B["pen"] or {}).get("side"):
                    rate = 0.0                                 # he is a step behind and cannot reach the puck. That is why he takes the man
                if self.rel(T, *self.puck)[0] > 70.0 and abs(self.rel(T, *self.puck)[1]) < 14.0:
                    rate *= 2.2                                # in front of the net nobody waits for a better moment
                if self.rng.random() < rate * dt:
                    self.cool[q] = pt + 0.9
                    self.mt.pose(q, MV.DIVE_POKE if dp > 6.4 and self.rng.random() < 0.10 else MV.STICK_LIFT if d < 4.6 and self.rng.random() < 0.5 else MV.REACH if dp > 5.6 else P_POKE, 0.32)
                    prot = 0.6 * to["ctl"] + 0.25 * to["str"] + 0.15 * to["agi"]
                    p = sig(-0.95 + 3.2 * (0.7 * t["stk"] + 0.3 * t["dfr"] - prot) + self.tilt(opp(T)) + 0.4 * self.mt.tired(own, self.gc) + 0.3 * on - (0.45 if deep and self.tilt(T) > -1.2 else 0.0))
                    if self.rng.random() < p:
                        self.shadow[q] = 0.0
                        self.knock(q, own)
                        return
                    if self.rng.random() < 0.4:
                        self.slow[q] = pt + 0.7

    def hit(self, q: str, own: str, close: float) -> None:
        tq, to = self.sk(q), self.sk(own)
        self.st["hit"] += 1
        T = self.side
        force = close * (0.7 + 0.6 * tq["str"]) / (0.7 + 0.6 * to["str"])
        so, sq = self.mt.pos[own], self.mt.pos[q]
        n = math.hypot(so[0] - sq[0], so[1] - sq[1]) or 1.0
        nx, ny = (so[0] - sq[0]) / n, (so[1] - sq[1]) / n
        so[2], so[3] = so[2] * 0.35 + nx * force * 0.5, so[3] * 0.35 + ny * force * 0.5
        sq[2], sq[3] = sq[2] * 0.3, sq[3] * 0.3
        big = force > 21.0 or self.rng.random() < 0.18
        self.mt.agent(own)["down"] = self.pt + (1.5 if big else 0.45)
        near_wall = wall(so[0], so[1], 5.0) is not None
        self.mt.pose(own, (MV.HIT_FLAT if self.rng.random() < 0.5 else P_FALL) if big else (MV.PINNED if near_wall else MV.HIT_BACK), 1.05 if big else 0.45)
        if big:
            self.later.append((self.pt + 1.05, own, MV.GET_UP, 0.45))
        self.mt.agent(q)["face"] = math.atan2(ny, nx)
        self.mt.pose(q, MV.HIP_CHECK if big and self.rng.random() < 0.25 else MV.CHECK, 0.45)
        self.mt.fx.append(["bighit" if big else "hit", q, own])
        self.mt.skills.feel(q, 0.05)
        self.mt.skills.feel(own, -0.03)
        self.mt.on_hit(opp(T), q, own, self.pt, self.gc, big)
        if self.infraction("hit", q, own):
            return
        if self.rng.random() < sig(0.9 + 1.8 * (tq["chk"] - to["ctl"]) + self.tilt(opp(T))):
            self.drop(None, "hit", (0.4 * so[2] + self.rng.uniform(-7, 7), 0.4 * so[3] + self.rng.uniform(-7, 7)))
            self.last_touch = q
            self.cool[own] = max(self.cool.get(own, 0.0), self.pt + 1.1)
            self.cool[q] = min(self.cool.get(q, 0.0), self.pt + 0.25)
            self.loose_info.update({"to": opp(T), "until": self.pt + 0.9})

    def ride(self, own: str) -> None:
        """He got rid of it a moment before the contact, and takes the check anyway. Half the hits in a real game are these."""
        so = self.mt.pos[own]
        X, _S = self.due()
        if self.mt.agent(own)["down"] > self.pt or (X is not None and self.left() < 4.0):
            return
        for q in self.ice(opp(self.mt.loop.book.side.get(own))):
            sq = self.mt.pos[q]
            d = math.hypot(sq[0] - so[0], sq[1] - so[1])
            if d > 7.0 or self.cool.get(q, 0.0) > self.pt or self.mt.agent(q)["down"] > self.pt:
                continue
            close = ((sq[2] - so[2]) * (so[0] - sq[0]) + (sq[3] - so[3]) * (so[1] - sq[1])) / max(d, 0.5)
            t = self.sk(q)
            if close < 3.0 or self.rng.random() > FINISH * (0.4 + 0.8 * t["agg"] + 0.4 * t["chk"] + t["bias"]["hit"]) * (1.5 if wall(so[0], so[1], 7.0) is not None else 1.0):
                continue
            nx, ny = (so[0] - sq[0]) / max(d, 0.5), (so[1] - sq[1]) / max(d, 0.5)
            self.st["hit"] += 1
            self.cool[q] = self.pt + 0.7
            so[2], so[3] = so[2] * 0.6 + nx * close * 0.35, so[3] * 0.6 + ny * close * 0.35
            sq[2], sq[3] = sq[2] * 0.45, sq[3] * 0.45
            self.mt.agent(own)["down"] = self.pt + 0.35
            self.mt.agent(q)["face"] = math.atan2(ny, nx)
            self.mt.pose(own, MV.PINNED if wall(so[0], so[1], 5.0) is not None else MV.HIT_BACK, 0.4)
            self.mt.pose(q, MV.CHECK, 0.4)
            self.mt.fx.append(["hit", q, own])
            self.mt.on_hit(self.mt.loop.book.side.get(q), q, own, self.pt, self.gc, False)
            return

    # ── the officials
    def robbed(self, T: str) -> Optional[str]:
        """T is about to score a goal that should not count: which rule the officials are going to miss."""
        B = self.B or {}
        if B.get("type") != "goal" or self.due()[0] != T:
            return None
        if "_rv" not in B:
            try:
                rv = self.mt.loop._review(B.get("att") or {})
            except Exception:
                rv = None
            B["_rv"] = rv["why"] if rv and rv.get("bad") else ""
        return B["_rv"] or None

    def over_line(self, Y: str) -> List[str]:
        """Y's men who are over the line, the one with the puck left out."""
        return [p for p in self.ice(Y) if p != self.owner and p in self.mt.pos and self.rel(Y, *self.mt.pos[p][:2])[0] > BLUE + 0.7]

    def blue_line(self, pt: float) -> Dict[str, bool]:
        """Watches the puck over both blue lines however it gets there: carried, passed, poked or bouncing. Says whose attack just crossed."""
        came: Dict[str, bool] = {}
        for Y in SIDES:
            u = self.rel(Y, *self.puck)[0]
            was = self._inz.get(Y)
            now = True if u >= BLUE else False if u < BLUE - 1.0 else was      # all of it has to be over the line, in or out
            self._inz[Y] = now
            came[Y] = was is False and bool(now)
            if not now:
                self._off.pop(Y, None)
            elif came[Y] and getattr(self, "_sx_", None) == Y and self.mode == "loose" and self.over_line(Y):
                if self.left() < 3.0 and not self.make_room(5.0):      # no time for any of it: it catches a skate at the line and stays out
                    x, y = self.ab(Y, BLUE - 1.2, self.rel(Y, *self.puck)[1])
                    self.puck[0], self.puck[1] = x, y
                    self.pv = [-0.15 * self.pv[0], 0.5 * self.pv[1]]
                    self._inz[Y], came[Y] = False, False
                    continue
                self._off[Y] = pt
                self.st["delay_off"] = self.st.get("delay_off", 0) + 1
                self._t_shape = -1.0
            if Y in self._off:
                if not any(self.rel(Y, *self.mt.pos[p][:2])[0] > BLUE - 0.2 for p in self.ice(Y) if p in self.mt.pos):
                    self._off.pop(Y)                           # everybody has been back out: they may go again
                elif self.flag is None:
                    self.flag = {"k": "offside", "s": Y, "t": pt}
        return came

    def killing(self, Y: str) -> bool:
        """A man down by the penalty clock, whoever happens to be on the ice. That side may send it the length."""
        return self.short(Y) or self.mt._manpower(self.gc).get("short") == Y

    def linesman(self, Y: str, u: float, info: Dict[str, Any], room: Any) -> None:
        """A puck sent down the ice: the arm goes up as soon as it is going to be icing, or when somebody is in ahead of it."""
        was = info.get("_u", u)
        info["_u"] = u
        if info.get("u0", 0.0) >= 0.0 or self.killing(Y) or info.get("src") == "look":
            return
        if u > 6.0 and self.flag is None and not info.get("seen_ice"):
            info["seen_ice"] = True
            p, v, junk = [self.puck[0], self.puck[1]], [self.pv[0], self.pv[1]], []
            for _ in range(60):
                step_puck(p, v, 0.1, junk)
                if self.rel(Y, *p)[0] > NET_X:
                    if info.get("soft") or self.rng.random() < 0.60 or not self.make_room(11.5 if self.due()[0] not in (None, opp(Y)) else 6.0) or self.robbed(Y):
                        self.pv = [self.pv[0] * 0.74, self.pv[1] * 0.74]      # taken off it: it dies before the goal line
                        info["soft"] = True                    # decided once
                        info["seen_ice"] = False
                        break
                    self.flag = {"k": "icing", "s": Y, "t": self.pt}
                    self.st["delay_ice"] = self.st.get("delay_ice", 0) + 1
                    break

    def linesman_holds(self, pt: float, room: Any) -> bool:
        """The arm is up. True when it turns into a whistle."""
        f = self.flag or {}
        Y = f["s"]
        u = self.rel(Y, *self.puck)[0]
        at = lambda s: max((self.rel(Y, *self.mt.pos[p][:2])[0] for p in self.ice(s)), default=-99.0)      # noqa: E731
        end = None
        if f["k"] == "icing" and self.killing(Y):
            end = "waved"
        elif f["k"] == "icing":
            if self.mode != "loose" or self.loose_info.get("side") != Y or self.loose_info.get("src") not in ("clear", "dump", "pass"):
                if f.get("in") and self.side == opp(Y) and room(opp(Y)):      # a defender is back on it first: that is the icing
                    self.st["icing"] += 1
                    self.mt.fx.append(["flag", "icing", "won", Y])
                    self.reset_req, self.offender, self.flag = "icing", Y, None
                    return True
                end = "waved" if f.get("in") and self.side == Y else "played"     # somebody who could have played it did
            elif u > NET_X or f.get("in"):
                if not f.get("in"):
                    self.mt.fx.append(["flag", "icing", "race", Y])
                f["in"] = True                                 # it is over the goal line: first man to the dots decides
                a, d = at(Y), at(opp(Y))
                if max(a, d) >= 69.0 or pt - f["t"] > 5.0:
                    first = "waved" if a > d + 0.5 else "icing"
                    if first == "icing" and room(opp(Y)):
                        self.st["icing"] += 1
                        self.mt.fx.append(["flag", "icing", "won", Y])
                        self.reset_req, self.offender, self.flag = "icing", Y, None
                        return True
                    end = "waved"
        else:
            if Y not in self._off:
                end = "clear"                                  # it is out, or everybody has been back out
            elif self.side == Y and self.mode in ("carry", "pass"):
                if self.make_room(6.5) or self.make_room(3.0):
                    self.st["offside"] += 1
                    self._off.pop(Y, None)
                    self.reset_req, self.offender, self.flag = "offside", Y, None
                    return True
        if end is not None:
            self.mt.fx.append(["flag", f["k"], end, Y])
            self.flag = None
            self._t_shape = -1.0
        return False

    def make_room(self, secs: float) -> bool:
        """Time for a whistle and a draw before the next thing on the sheet. Shots can wait a few seconds, a penalty or the horn cannot."""
        if self.left() >= secs:
            return True
        B = self.B or {}
        if B.get("type") not in ("attempt", "goal"):
            return False
        t = self.gc + secs
        if self.window[1] < t:
            self.mt.push_next(B, t - self.window[1] + 0.6)
            self.window = self.mt.window(B, self.gc)
        if self.window[1] < t:
            return False
        self.mt.slide(B, t)
        self.fin = None
        return True

    # ── whistles that come from the play
    def rules(self, pt: float) -> None:
        R = self.left()
        X, _S = self.due()
        mt = self.mt
        def room(f: Optional[str]) -> bool:
            """Time for a whistle: a draw in the shooter's end of the rink needs a few seconds, a draw at the wrong end many more."""
            return self.make_room(5.0 if X is None or f == X else 11.5)
        came = self.blue_line(pt)
        if self.mode == "loose":
            info = self.loose_info
            Y = info.get("side")
            if Y in SIDES and info.get("src") in ("clear", "dump", "pass"):
                u, _v = self.rel(Y, *self.puck)
                self.linesman(Y, u, info, room)
                if self.reset_req:
                    return
            for s in SIDES if info.get("src") != "look" else ():       # the goalie deals with a puck that dies in front of him
                g = mt.goalie_on.get(s)
                st = mt.pos.get(g) if g else None
                if st is not None and math.hypot(st[0] - self.puck[0], st[1] - self.puck[1]) < 4.2 and info.get("for") is None and pt > self.cool.get(g, 0.0):
                    d, _q = self.near(opp(s), *self.puck)
                    self.cool[g] = pt + 1.0
                    if d > 6.0 and self.rng.random() < 0.35 and self.goalie_plays(s, g):
                        return
                    if d < 9.0 and self.rng.random() < 0.4 and room(opp(s)):
                        self.st["freeze"] += 1
                        mt.pose(g, G_COVER, 2.0)
                        self.reset_req = "freeze"
                        self.freezer = s
                        return
                    if X != opp(s) or R > 3.5:
                        a = self.rng.choice((-1.0, 1.0))
                        x, y = self.ab(s, -84.0, 36.0 * a)
                        ang = math.atan2(y - self.puck[1], x - self.puck[0])
                        self.pv = [34.0 * math.cos(ang), 34.0 * math.sin(ang)]
                        mt.pose(g, G_SLIDE, 0.4)
        T = self.side
        if self.flag is not None and self.linesman_holds(pt, room):
            return
        if self.mode in ("carry", "pass") and T in SIDES:
            u = self.rel(T, *self.puck)[0]
            was = getattr(self, "_u", {}).get(T, u)
            if came[T]:
                self.st["entry"] += 1
                self.entry_t = self.gc
                self.mt.hint("carry", pt, self.gc, T, self.owner or (self.pass_ or {}).get("pid"), None, tuple(self.puck), tuple(self.puck), entry=True)
                over = self.over_line(T)
                far_ = max((self.rel(T, *mt.pos[p][:2])[0] for p in over), default=0.0)
                if over and (self.robbed(T) == "offside" or far_ < BLUE + 3.0 and self.rng.random() < 0.004 and not (T == X and (self.B or {}).get("type") == "goal")):
                    self.st["ref_miss"] = self.st.get("ref_miss", 0) + 1      # he was over the line and nobody saw it
                    self.missed = {"k": "offside", "pid": over[0], "t": self.gc}
                    mt._events.append({"type": "ref_error", "t": self.gc, "pt": round(pt + 0.8, 2), "meta": {"side": opp(T), "kind": "missed_offside", "player_id": over[0]}})
                elif over and (self.mode != "carry" or self.rng.random() < 0.22) and self.make_room(6.5 if T != X else 8.5):
                    self.st["offside"] += 1
                    self.reset_req, self.offender = "offside", T
                elif over and self.mode == "pass":             # no time to blow it down: it is off his man's stick at the line, and it stays out
                    v_ = self.rel(T, *self.puck)[1]
                    self.puck[0], self.puck[1] = self.ab(T, BLUE - 1.4, v_)
                    self.pass_ = None
                    self.drop(None, "bobble", (-0.12 * self.pv[0], 0.3 * self.pv[1]))
                    self._inz[T], self.entry_t = False, -99.0
                    self.st["held_line"] = self.st.get("held_line", 0) + 1
                    return
                elif over and self.mode == "carry" and self.owner in mt.pos:      # no time to blow it down: he drags his feet at the line until they are back out
                    st = mt.pos[self.owner]
                    back = (u - BLUE + 1.6) * mt.dir(T, self.gc)
                    self.puck[0] -= back
                    st[0] -= back
                    st[2] *= 0.15
                    self._inz[T] = False
                    self.st["held_line"] = self.st.get("held_line", 0) + 1
                    self.entry_t = -99.0
                    for p in over:
                        mt.loose_line.pop(p, None)
                    return
                elif not over and R > 18.0 and self.rng.random() < 0.006:      # the linesman gets it wrong: he was onside
                    self.st["ref_bad"] = self.st.get("ref_bad", 0) + 1
                    mt._events.append({"type": "ref_error", "t": self.gc, "pt": round(pt + 1.2, 2), "meta": {"side": T, "kind": "wrong_offside", "player_id": self.owner}})
                    self.reset_req, self.offender = "offside", T
            elif 5.0 < u < 12.0 and was < 5.0 and (self.robbed(T) == "offside" and self.missed is None or R > 16.0 and self.rng.random() < 0.015):    # somebody mistimes his jump at the line
                cand = [p for p in self.ice(T) if p != self.owner and not self.isd(p)]
                if cand:
                    mt.loose_line[max(cand, key=lambda p: self.rel(T, *mt.pos[p][:2])[0])] = self.gc + 2.5
            self._u = {T: u}
        else:
            self._u = {}
        if self.fin is not None and self.gc - self.fin["t0"] > 14.0:
            self.fin = None


# ═══ the motion track that drives it
class MotionV3(MotionV2):
    """MotionV2's clocks and whistles with real play in between. Frames come every 0.1 s:
    ``p`` rows are [player, x, y, facing in degrees, pose]; ``fx`` lists what was heard or seen in that tenth."""

    def __init__(self, loop: Any) -> None:
        super().__init__(loop)
        self.skills = Skills(loop)
        self.hk = Hockey(self)
        self.ag: Dict[str, Dict[str, Any]] = {}
        self.waiting: Dict[str, Tuple[Optional[str], float]] = {}
        self.loose_line: Dict[str, float] = {}
        self.heading: Dict[str, float] = {}
        self.stay: Dict[str, float] = {}
        self.late_off: Tuple[Optional[str], float] = (None, 0.0)
        self._since: Dict[str, Tuple[bool, float]] = {}     # who is on, who is off, and since when
        self.on_since: Dict[str, float] = {}                 # when each man on the ice came on
        self.recent_plays: Dict[str, List[str]] = {}
        self.fx: List[List[Any]] = []
        self._pt_now = 0.0
        self._tired: Dict[str, Tuple[float, float]] = {}
        self.turnovers = {"home": {"give": 0, "take": 0}, "away": {"give": 0, "take": 0}}
        self._snow: List[str] = []
        self._sp_t: Dict[str, float] = {}
        self._pos_t = -1.0
        self._look: Dict[str, float] = {"home": 0.0, "away": 0.0}
        self.puck_now: Optional[Tuple[float, float]] = None
        self.hits: Dict[str, Dict[str, int]] = {}
        self.tricks: List[Dict[str, Any]] = []
        self.celly = 0
        self.zone_t = {"home": 0.0, "away": 0.0}
        self.slid: List[float] = []

    # ── small state
    def agent(self, pid: str) -> Dict[str, Any]:
        a = self.ag.get(pid)
        if a is None:
            a = self.ag[pid] = {"face": 0.0, "pose": P_GLIDE, "until": -1.0, "down": -1.0, "head": None}
        return a

    def pose(self, pid: str, pose: int, hold: float) -> None:
        a = self.agent(pid)
        if hold <= 0.0 and a["until"] > self._pt_now:
            return
        a["pose"], a["until"] = pose, self._pt_now + hold

    def onice_for(self, pid: str, gc: float) -> float:
        """Seconds since he came on."""
        on = set(self.onice["home"]) | set(self.onice["away"])
        for p in [p for p in self.on_since if p not in on]:
            self.on_since.pop(p)
        for p in on:
            self.on_since.setdefault(p, gc)
        return gc - self.on_since.get(pid, gc)

    def snow(self, pid: str) -> None:
        if self._pt_now - self._sp_t.get(pid, -9.0) > 2.0:
            self._sp_t[pid] = self._pt_now
            self._snow.append(pid)

    def tired(self, pid: str, gc: float) -> float:
        c = self._tired.get(pid)
        if c is None or gc - c[0] > 2.0 or gc < c[0]:
            try:
                f = float(self.loop.shifts.fatigue(pid, gc)) * (1.25 - 0.5 * self.skills.get(pid).get("sta", 0.5))
            except Exception:
                f = 0.3
            c = self._tired[pid] = (gc, max(0.0, min(1.0, f)))
        return c[1]

    def tactics(self, side: str, diff: int) -> Dict[str, Any]:
        lp = self.loop
        base = dict(lp.coach_style(side)) if hasattr(lp, "coach_style") else {}
        if side == lp.lg.user_side:
            base.update(lp.tactics or {})
        elif hasattr(lp, "cpu_plan"):
            base.update(lp.cpu_plan(side, self.hk.gc, diff))
        return base

    def hint(self, kind: str, pt: float, gc: float, side: str, pid: Optional[str], rcv: Optional[str], p0: Any, p1: Any, *, entry: bool = False, dump: bool = False,
             ptype: Optional[str] = None) -> None:
        self._hints.append({"pt": round(pt, 2), "t": gc, "kind": "dump" if dump else kind, "side": side, "pid": pid, "rcv": rcv, "from": p0, "to": p1, "rush": False,
                            "entry": entry, "dump": dump, "ptype": ptype})
        if len(self._hints) > 400:
            del self._hints[:200]

    def trick(self, pid: str, name: str, pt: float, gc: float) -> None:
        self.fx.append(["trick", pid, name])
        side = self.loop.book.side.get(pid)
        self.tricks.append({"pid": pid, "name": name, "t": gc, "side": side})
        self.skills.feel(pid, 0.1)
        self._events.append({"type": "trick", "t": gc, "pt": round(pt, 2), "meta": {"side": side, "player_id": pid, "move": name}})

    def on_hit(self, side: str, q: str, own: str, pt: float, gc: float, big: bool) -> None:
        self.hits.setdefault(q, {"hits": 0})["hits"] += 1
        self._events.append({"type": "hit", "t": gc, "pt": round(pt, 2), "meta": {"side": side, "hitter_id": q, "victim_id": own, "big": big}})

    def spread(self, ids: List[str], owner: Optional[str]) -> None:
        """Bodies take up room."""
        side = self.loop.book.side
        for i, p in enumerate(ids):
            a = self.pos[p]
            for q in ids[i + 1:]:
                b = self.pos[q]
                dx, dy = b[0] - a[0], b[1] - a[1]
                if abs(dx) > 4.5 or abs(dy) > 4.5:
                    continue
                gap = 4.6 if side.get(p) == side.get(q) else 3.5
                d = math.hypot(dx, dy)
                if d >= gap:
                    continue
                if d < 0.01:
                    dx, dy, d = 0.01, 0.0, 0.01
                k = min(0.35, (gap - d) * 0.5)
                a[0] -= dx / d * k
                a[1] -= dy / d * k
                b[0] += dx / d * k
                b[1] += dy / d * k

    def _sync(self, gc: float, seg: Dict[str, Any], dead: bool) -> None:
        was = {p for s in SIDES for p in self.onice[s]}
        super()._sync(gc, seg, dead)
        now = {p for s in SIDES for p in self.onice[s]}
        for p in was ^ now:
            self._since[p] = (p in now, gc if not dead else gc - 6.0)      # a whistle is a rest as well

    def _desired(self, gc: float, seg: Dict[str, Any]) -> Dict[str, List[str]]:
        """On the fly nobody leaves together: at most two men are ever between the ice and the bench, the ones
        nearest the door and away from the puck go first, and the man with the puck never does."""
        if seg["k"] in DEAD_KINDS and seg.get("fo") is not None and not seg.get("fight"):
            # a change due just after the drop is made now, at the whistle, not while the puck is falling
            a_, b_ = self.lineup_at(gc), self.lineup_at(gc + 1.6)
            early = self.__dict__.setdefault("_early_chg", {})
            for side in SIDES:
                if side not in early and len(a_[side]) == len(b_[side]) and set(a_[side]) != set(b_[side]):
                    early[side] = {"from": set(a_[side]), "to": set(b_[side]), "want": list(b_[side]), "until": gc + 1.7}
        want = super()._desired(gc, seg)
        if not seg.get("live") or seg["k"] in DEAD_KINDS:
            return want
        nt = self._next_att_t(gc)
        if self.late_off[0] and gc < self.late_off[1] and self.late_off[0] in self.onice["home"] + self.onice["away"]:
            self.heading.setdefault(self.late_off[0], gc)
        for side in SIDES:
            cur = list(self.onice[side])
            guilty = (self.culprit(side, gc) or {}).get("player_id")
            nxs = self._next_shooter(gc)
            if not guilty and nt is not None and nt - gc < 2.0 and self.loop.book.side.get(nxs) == side and nxs not in cur and nxs not in self.boxed:
                guilty = nxs
            if guilty and guilty not in want[side] and cur:    # the bench may be waiting for a better moment: not for him
                isd_ = self._book_pos(guilty) == "D"
                off = [p for p in want[side] if p != self.hk.owner and p in cur and p != self._next_shooter(gc)]
                off = [p for p in off if (self._book_pos(p) == "D") == isd_] or off
                if off:
                    far = max(off, key=lambda p: math.hypot((self.pos.get(p) or [0, 0])[0] - self.hk.puck[0], (self.pos.get(p) or [0, 0])[1] - self.hk.puck[1]))
                    want[side] = [guilty if p == far else p for p in want[side]]
            self._spell_men(side, want, gc, nt)
            leave = [p for p in cur if p not in want[side]]
            enter = [p for p in want[side] if p not in cur]
            for p in [p for p in self.heading if p in cur and p not in leave and not (p == self.late_off[0] and gc < self.late_off[1])]:
                self.heading.pop(p)                        # the change is off: back into the play, not left at the boards
            if len(leave) != len(enter) or not leave:
                continue
            busy = sum(1 for p in self.waiting if p in cur)
            room = (3 if nt is not None and nt - gc < 5.0 else 2) - busy
            isd = self._book_pos
            pairs = []
            for p in leave:
                q = next((e for e in enter if (isd(e) == "D") == (isd(p) == "D")), enter[0])
                enter.remove(q)
                st = self.pos.get(p) or [0.0, 39.0]
                near = math.hypot(st[0] - self.hk.puck[0], st[1] - self.hk.puck[1])
                pairs.append(((39.0 - st[1]) + (60.0 if near < 18.0 else 0.0) + (90.0 if p == self.hk.owner else 0.0), p, q))
            pairs.sort()
            asked_ = {m for e in self._live_orders("next_line", gc) if e.get("side") == side for g in ("F", "D") if e.get(g) is not None
                      for m in (self.loop.lines[side].get(g) or [])[int(e[g]):int(e[g]) + 1] for m in m}
            if asked_:                                    # the men the coach called for go first
                pairs.sort(key=lambda z: z[2] not in asked_)
            if nt is None or nt - gc > 9.0:               # a change, once made, stays made: nobody goes back over the boards after ten seconds
                on_, off_ = (lambda p: gc - self._since.get(p, (True, -99.0))[1]), (lambda q: gc - self._since.get(q, (False, -99.0))[1])
                due_ = set(((self.hk.B or {}).get("att") or {}).get("assist_ids") or ()) | {self._next_shooter(gc)}
                keep_ = [z for z in pairs if (on_(z[1]) < 14.0 or off_(z[2]) < 22.0) and z[2] not in due_]
                pairs = [z for z in pairs if z not in keep_]
                for z in keep_:
                    self.heading.pop(z[1], None)
            new = list(cur)
            hurry = nt is not None and nt - gc < 2.0
            must = {self._next_shooter(gc)} if hurry else set()
            must |= {q for q in ((self.hk.B or {}).get("att") or {}).get("assist_ids") or () if nt is not None and nt - gc < 12.0}      # he has a pass to make
            pen = self.culprit(side, gc)
            if pen is not None:
                must.add(pen["player_id"])
                pairs.sort(key=lambda z: z[2] not in must)
            going = [z for z in pairs if z[1] in self.heading]
            going += [z for z in pairs if z[1] not in self.heading][: max(0, room - len(going))]
            hk = self.hk
            pz_ = self.rel(side, gc, *hk.puck)[0]
            fight_ = hk.battle is not None or hk.near(side, *hk.puck)[0] < 13.0
            pp_in = len(cur) > len(self.onice[opp(side)]) and pz_ > BLUE - 2.0 and not (hk.side == opp(side) and pz_ > 80.0 and not fight_)      # a power play stays out until it is cleared
            away_ = hk.mode == "loose" and hk.pv[0] * self.dir(side, gc) < -12.0 and pz_ < 74.0      # it is on its way to our end
            in_ = hk.side == side and hk.mode in ("carry", "pass") and pz_ > 2.0 or pz_ > BLUE and hk.loose_info.get("side") == side and hk.loose_info.get("src") != "dump" and hk.mode == "loose"      # we are going in with it: nobody turns his back on that
            page_ = hk.book.on.get(side)
            in_ = in_ or page_ is not None and page_["off"]      # in the middle of a play nobody goes anywhere
            coming = pp_in or away_ or hk.side == opp(side) and hk.mode in ("carry", "pass") and self.rel(side, gc, *hk.puck)[0] < BLUE + 20.0
            home_ = pz_ < -BLUE and hk.side != side and hk.mode != "pass"      # it is loose, or theirs, in our end: nobody leaves
            called = any(e.get("side") == side for e in self._live_orders("next_line", gc))      # the coach called for a line: they get off at the first chance
            old_ = any(e.get("side") == side and gc - float(e["t0"]) > 15.0 for e in self._live_orders("next_line", gc))
            for _c, p, q in going:
                st = self.pos.get(p)
                if pz_ < -BLUE and st is not None and st[1] < 30.0 and math.hypot(st[0] - hk.puck[0], st[1] - hk.puck[1]) < 14.0 and (nt is None or nt - gc > 1.5):
                    self.heading.pop(p, None)             # he is fighting for it
                    continue
                # half of the pair the coach called for has been waiting on the bench too long: this man goes as soon as the puck is out of our end
                force_ = (q in asked_ and pz_ > -8.0 and p != self.hk.owner and p != (self.hk.pass_ or {}).get("rcv") and st is not None and math.hypot(st[0] - hk.puck[0], st[1] - hk.puck[1]) > 14.0
                          and any(e.get("side") == side and gc - float(e["t0"]) > 26.0 for e in self._live_orders("next_line", gc)))
                long_ = gc - self.on_since.get(p, gc)      # a tired man still finds his moment: over the red line with the puck, or when it is quiet in our end
                if not force_ and q not in must and (st is None or st[1] < 28.0) and (in_ and long_ < (20.0 if called else 38.0 if pz_ < BLUE - 2.0 and not self.hk.odd(side) else 65.0) or home_ and long_ < (35.0 if called else 55.0)):
                    self.heading.pop(p, None)
                    continue
                theirs_ = isd(p) == "D" and hk.side == opp(side) and hk.mode in ("carry", "pass") and pz_ < 86.0      # they have made their first pass: a defenceman stays
                if not force_ and (coming or theirs_ and (st is None or st[1] < 24.0)) and q not in must and (st is None or st[1] < (36.0 if isd(p) == "D" else 26.0)):
                    self.heading.pop(p, None)             # they turned it over: back into the play
                    continue
                if p == self.hk.owner or p == (self.hk.pass_ or {}).get("rcv"):
                    continue
                if not force_ and p not in self.heading and q not in must and (pp_in or away_ or in_ or hk.side == opp(side) and hk.mode in ("carry", "pass") and pz_ < 78.0) and gc - self.stay.get(p, gc) < (30.0 if pp_in else 0.0 if old_ and q in asked_ else 4.0 if called else 15.0 if in_ else 9.0):
                    self.stay.setdefault(p, gc)           # they have it and they are coming out: nobody leaves now
                    continue
                if not force_ and p not in self.heading and theirs_ and q not in must:
                    continue
                self.stay.pop(p, None)
                if not force_ and isd(p) == "D" and q not in must and p not in self.heading:
                    # one defenceman at a time, and only while the puck is far from his net and not coming back
                    safe = self.rel(side, gc, *hk.puck)[0] > (0.0 if hk.side == side else 40.0) and not (hk.side == side and self.rel(side, gc, *hk.puck)[0] > BLUE)
                    calls = [e for e in self._live_orders("next_line", gc) + self._live_orders("rest", gc) if e.get("side") == side]
                    asked = bool(calls)
                    if not safe and any(gc - float(e["t0"]) > 20.0 for e in calls) and hk.side == side and hk.mode in ("carry", "pass"):
                        safe = pz_ > -30.0                # the call is getting old: he goes as soon as we have it
                    tired = getattr(self, "_dwait", {})
                    self._dwait = tired
                    if gc - tired.get(p, (gc, gc))[1] > 3.0 or p not in tired:
                        tired[p] = (gc, gc)
                    tired[p] = (tired[p][0], gc)
                    if not safe and (asked or gc - tired[p][0] > 15.0):     # the bench called for it, or he has waited long enough: any calm moment will do
                        safe = self.rel(side, gc, *hk.puck)[0] > (-20.0 if hk.side == side else 25.0)
                    if not safe or any(isd(z) == "D" for z in self.heading if z in cur):
                        continue
                t0 = self.heading.setdefault(p, gc)       # he peels off for the bench; his man goes over the boards as he gets there
                st = self.pos.get(p)
                if st is None or (st[1] > 22.0 and abs(st[0]) < 45.0) or gc - t0 > 9.0 or q in must and (hurry or gc - t0 > 2.5 or pen is not None and float(pen["start"]) - gc < 3.0) or q == self._next_shooter(gc) and gc - t0 > 1.0:
                    self.heading.pop(p, None)
                    new[new.index(p)] = q
            want[side] = new
        for p in [p for p in self.heading if p not in self.onice["home"] and p not in self.onice["away"]]:
            self.heading.pop(p)
        return want

    def _spell_men(self, side: str, want: Dict[str, List[str]], gc: float, nt: Optional[float]) -> None:
        """A change held up so long that his next shift came round: a rested man takes that one, he does not play two in a row."""
        S = self.__dict__.setdefault("_spelled", {})
        att = (self.hk.B or {}).get("att") or {}
        if any(e.get("side") == side for e in self._live_orders("next_line", gc) + self._live_orders("rest", gc)) or gc - self.__dict__.setdefault("_told", {}).get(side, -99.0) < 60.0:
            if self._live_orders("next_line", gc) + self._live_orders("rest", gc):
                self._told[side] = gc
            for z in [z for z in S if self.loop.book.side.get(z) == side]:
                S.pop(z)                                       # the coach has said who goes: nobody takes a turn from anybody
            return
        need = {self._next_shooter(gc), *(att.get("assist_ids") or ())}
        up = len(self.onice[side]) > len(self.onice[opp(side)])
        for p in list(want[side]):
            rec = S.get(p)
            if rec is not None and (gc > rec[1] or gc < rec[2] or p in need or rec[0] in want[side] or rec[0] in self.boxed):
                S.pop(p)
                rec = None
            if rec is None:
                if p not in self.onice[side] or p in need or not 58.0 < gc - self.on_since.get(p, gc) or up or nt is not None and nt - gc < 6.0 or self.rel(side, gc, *self.hk.puck)[0] < -BLUE:
                    continue
                d = self._book_pos(p) == "D"
                rest = []
                for unit in self.loop.lines[side]["D" if d else "F"]:
                    for q in unit:
                        on, t0 = self._since.get(q, (False, -999.0))
                        if q not in want[side] and q not in self.onice[side] and q not in self.boxed and not on and 40.0 < gc - t0 < 260.0 and q not in [z[0] for z in S.values()]:
                            rest.append((gc - t0, q))
                if not rest:
                    continue
                rec = S[p] = (max(rest)[1], gc + 45.0, gc)
            want[side] = [rec[0] if z == p else z for z in want[side]]

    # ── a scheduled shot may slide a few seconds; the order of events, the period and the manpower never change
    def window(self, B: Dict[str, Any], gc: float) -> Tuple[float, float]:
        t = float(B["t"])
        if B.get("type") not in ("attempt", "goal"):
            return t, t
        t0 = float(B.setdefault("t_eng", t))
        lo, hi = max(gc, t0 - EARLY), t0 + SLIDE
        tl = self.loop._timeline
        aid = B.get("aidx")
        seen, wall_t = False, 1e9
        for r in tl[max(0, self.loop._timeline_idx - 3):]:
            if r is B:
                seen = True
                continue
            if r.get("aidx") == aid and aid is not None or r.get("type") == "coach" and r.get("aidx") == aid:
                continue
            rt = float(r["t"])
            if abs(rt - t) < 0.02 and r.get("type") in ("penalty_end", "period_end", "final"):
                continue                                  # a power play that this very goal ends, or the overtime winner's own horn
            if not seen:
                lo = max(lo, rt + 0.6)
            else:
                gap = 0.7 if r.get("type") not in ("attempt", "goal") else 1.2
                hi = min(hi, rt - gap)
                wall_t = rt - 0.03                        # never past the next real event: a shot after the horn stops the clock for good
                break
        return min(lo, t), min(wall_t, max(hi, min(t + 0.05, hi + 0.7), gc + 0.05 if hi <= gc else hi))

    def next_real(self, B: Dict[str, Any]) -> float:
        """When the engine's next event after ``B`` is due: a late shot never slips past it."""
        tl, aid = self.loop._timeline, B.get("aidx")
        for i in range(max(0, self.loop._timeline_idx - 3), len(tl)):
            if tl[i] is B:
                return next((float(r["t"]) for r in tl[i + 1:] if (aid is None or r.get("aidx") != aid)
                             and not (r.get("type") in ("penalty_end", "period_end", "final") and abs(float(r["t"]) - float(B["t"])) < 0.02)), 1e9)
        return 1e9

    def push_next(self, B: Dict[str, Any], secs: float, depth: int = 0) -> bool:
        """The play needs a few more seconds: the attempts after this one wait too, as long as nothing else is due."""
        tl, aid = self.loop._timeline, B.get("aidx")
        i = next((k for k in range(max(0, self.loop._timeline_idx - 3), len(tl)) if tl[k] is B), None)
        if i is None or depth > 3 or float(B["t"]) - float(B.get("t_eng", B["t"])) > SLIDE - 1.0 and depth == 0:
            return False
        nx = next((r for r in tl[i + 1:] if aid is None or r.get("aidx") != aid), None)
        if nx is None or nx.get("type") not in ("attempt", "goal"):
            return False
        t = float(nx["t"])
        nx.setdefault("t_eng", t)
        def room() -> float:
            r2 = next((float(r["t"]) - (1.4 if r.get("type") in ("attempt", "goal") else 0.9) for r in self.loop._timeline if float(r["t"]) >= t and r is not nx and r.get("aidx") != nx.get("aidx")), t)
            return r2 - t
        if room() < secs:
            self.push_next(nx, secs, depth + 1)
        k = min(secs, room())
        if k < 0.6:
            return False
        self.slide(nx, t + k)
        return True

    def slide(self, B: Dict[str, Any], t: float) -> None:
        old = float(B["t"])
        if abs(t - old) > 1e-6:
            self.loop.retime(B, t)

    # ── faceoffs: the draw is a battle at the dot, then the puck goes back to a teammate
    def _faceoff(self, g, dot, prefer, rng, reason, set_d=2.4, offender=None, force=None):
        ch, ca = self._center("home", g + 0.01), self._center("away", g + 0.01)
        fo = lambda p: self.skills.get(p).get("fo", 0.5) if p else 0.5  # noqa: E731
        p_home = 0.5 + 0.30 * (fo(ch) - fo(ca))
        if prefer in SIDES:
            p_home += 0.06 if prefer == "home" else -0.06
        win = force if force in SIDES else ("home" if rng.random() < max(0.25, min(0.75, p_home)) else "away")
        wpid, lpid = (ch, ca) if win == "home" else (ca, ch)
        d1 = self._role_pid(win, g + 0.01, "D1")
        segs = [_dead(g, set_d, dot, dot, k="faceoff", ph="faceoff", fo=dot)]
        dt = rng.uniform(0.25, 0.7)
        drop = _seg("hold", g, g + dt, dot, dot, side=None, car=None, fo=dot, draw=True)
        drop["ev"].append({"type": "faceoff", "meta": {"reason": reason, "winner": win, "winner_side": win, "winner_id": wpid, "loser_id": lpid,
                                                       "location": self._dot_name(dot, g), "dot": [round(dot[0], 1), round(dot[1], 1)], "offender": offender}})
        drop["fo_drop"] = {"dot": [round(dot[0], 1), round(dot[1], 1)], "win": win}
        segs.append(drop)
        du, dv = self.rel(win, g + 0.01, *dot)
        w = rng.choice((-1.0, 1.0))
        tu, tv = du - rng.uniform(14.0, 22.0), dv + w * rng.uniform(3.0, 12.0)
        a = math.atan2(tv - dv, tu - du)
        d = self.dir(win, g + 0.01)
        sp = rng.uniform(26.0, 38.0)
        # the draw is a play too: back to the point, a winger jumping in, or a tie-up that somebody has to dig out
        inside, call = (-1.0 if dv > 0 else 1.0), None
        x = rng.random()
        if x < 0.20:                                      # tied up: it dies at their feet
            a, sp = rng.uniform(-math.pi, math.pi), rng.uniform(4.0, 9.0)
            call = "net_drive" if du > 40.0 else None
        elif du > 40.0:
            if x < 0.45:                                  # the inside winger jumps on it for a quick look
                a, sp = math.atan2(inside * 12.0, -2.0), rng.uniform(20.0, 27.0)
                call = "cross_seam"
            else:                                         # back to the point, traffic at the net
                a = math.atan2(clamp(dv * 0.5 - dv, -10.0, 10.0), -26.0)
                call = "low_to_high"
        elif du < -40.0:
            if x < 0.75:                                  # behind him into the corner, and up the boards
                a, sp = math.atan2(-inside * 7.0, -15.0), rng.uniform(24.0, 32.0)
            else:                                         # to the winger on the wall
                a, sp = math.atan2(-inside * 13.0, -1.0), rng.uniform(20.0, 26.0)
        return segs, {"call": call, "wpid": wpid, "lpid": lpid, "g": g + dt, "puck": dot, "side": win, "car": None, "to": win, "src": "draw", "pv": (sp * math.cos(a) * d, sp * math.sin(a) * d), "want": d1}

    def _faceoff_spots(self, side, gc, dot, ids, period=None):
        """Real alignments, on the right sides: a left winger lines up on his team's left."""
        du, dv = self.rel(side, gc, dot[0], dot[1], period)
        inside = -1.0 if dv > 0 else 1.0
        roles = assign_roles(ids, self._book_pos)
        by = {r: p for p, r in roles}
        out: Dict[str, Tuple[float, float]] = {}
        own_end, att_end = du < -40.0, du > 40.0
        centre = by.get("C") or (ids[0] if ids else None)
        if centre:
            out[centre] = (du - 2.6, dv)
        for r, s in (("LW", -1.0), ("RW", 1.0)):
            if r in by:
                out[by[r]] = (du - 2.8, dv + s * 16.5)
        if own_end:
            D = {"LD": (du - 6.0 if inside < 0 else du - 15.0, dv - 9.0), "RD": (du - 6.0 if inside > 0 else du - 15.0, dv + 9.0)}
        elif att_end:
            D = {"LD": (32.0, dv * 0.6 - 13.0), "RD": (32.0, dv * 0.6 + 13.0)}
        else:
            D = {"LD": (du - 19.0, dv - 11.0), "RD": (du - 19.0, dv + 11.0)}
        for r, q in D.items():
            if r in by:
                out[by[r]] = q
        for i, p in enumerate([p for p in ids if p not in out]):
            out[p] = (du - 19.0, dv + (0.0 if i == 0 else 14.0 * inside))
        return {p: clampxy(*self.ab(side, gc, u, v, period)) for p, (u, v) in out.items()}

    # ── what happens right after a shot
    def _aftermath(self, A, gB, nxt, rng, state):
        if A["type"] == "penalty" and (A.get("pen") or {}).get("rival_id"):
            return self._fight(A, nxt, rng, state)
        if A["type"] == "penalty" and (A.get("pen") or {}).get("infraction") == "puck_over_glass":
            g0, p0 = float(A["t"]), state.get("puck") or (0.0, 0.0)
            gone = (clamp(p0[0] + (8.0 if p0[0] < 0 else -8.0), -92.0, 92.0), 50.0 if p0[1] > 0 else -50.0)
            fly = _dead(g0, 0.8, p0, gone, reason="out", lift=17.0)
            segs, st = super()._aftermath(A, gB, nxt, rng, {**state, "puck": gone})
            return [fly] + segs, st
        if A["type"] not in ("attempt", "goal"):
            return super()._aftermath(A, gB, nxt, rng, state)
        if A.get("ps"):
            return self._penalty_shot(A, nxt, rng)
        if (A.get("att") or {}).get("kicked"):
            return self._kicked(A, nxt, rng)
        g = float(A["t"])
        a = A.get("att") or {}
        X = a.get("side") if a.get("side") in SIDES else "home"
        loc = A.get("shot_loc") or {}
        L = (float(loc.get("x", 0.0)), float(loc.get("y", 0.0)))
        lu, lv = self.rel(X, g, *L)
        oc, shooter = a.get("outcome"), a.get("shooter_id")
        si = self._shot.get(A.get("key")) or {}
        stype = si.get("shot_type") or "wrist"
        t = self.skills.get(shooter) if shooter else {}
        speed = SHOT_V.get(stype, 95.0) * (0.92 + 0.16 * t.get("spw", 0.5))
        pulled = self.pull_ahead(A, nxt, X, rng)
        if pulled is not None:
            gB = float(nxt["t"])
        avail = gB - g
        prefer = (nxt.get("att") or {}).get("side") if nxt is not None else None
        soon = nxt is not None and nxt.get("type") in ("attempt", "goal") and avail < 5.0
        segs: List[Dict[str, Any]] = []

        def shot(p1: Tuple[float, float], **kw: Any) -> None:
            nonlocal g
            poly = None
            if stype in ("wraparound", "lacrosse") and lu > 86.0:
                e = 1.0 if p1[0] > 0 else -1.0
                poly = [L, (e * 91.5, math.copysign(4.4, L[1])), (e * 87.8, math.copysign(4.2, L[1])), p1]      # out from behind, around the post
                if oc != "GOAL" and abs(p1[0]) > NET_X - 0.5 and p1[1] * L[1] < 0.0:
                    poly.insert(3, (e * 87.8, math.copysign(4.2, p1[1])))
            elif si.get("deflected") and not kw.get("blocked"):
                mid = (L[0] + (p1[0] - L[0]) * 0.84, L[1] + (p1[1] - L[1]) * 0.84 + rng.choice((-1.6, 1.6)))
                z = si.get("tipper")
                if z in self.pos and seg_dist(L[0], L[1], p1[0], p1[1], *self.hk.blade(z))[0] < 5.0:
                    mid = self.hk.blade(z)                     # off the stick of the man in front
                poly = [L, mid, p1]
            pts = poly or [L, p1]
            ln = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
            sg = _seg("shot", g, g + max(0.1, ln / speed), L, p1, side=X, car=shooter, ptype=stype, lift=SHOT_LIFT.get(stype, 1.0), result=oc, **kw)
            if poly:
                sg["poly"] = poly
                sg["redir"] = bool(si.get("deflected"))
                sg["tipper"] = si.get("tipper")
                sg["bend"] = math.hypot(poly[1][0] - L[0], poly[1][1] - L[1]) / max(1.0, ln)
            elif stype in ("slap", "one_timer", "snap") and lu < 62.0 and rng.random() < 0.14:
                sg["jit"] = 0.8                       # it never spins: the shot flutters on its way
            segs.append(sg)
            g = sg["g1"]

        if oc == "GOAL":
            gp = self.pos.get(self.goalie_on.get(opp(X)) or "")
            sidey = rng.choice((-1.0, 1.0))
            if gp is not None and not a.get("empty_net"):   # the side the goalie has left open, seen from the shooter
                gu, gv = self.rel(X, g, gp[0], gp[1])
                k_ = (NET_X - lu) / max(4.0, gu - lu)
                seen = lv + (gv - lv) * k_
                sidey = -1.0 if seen > 0.25 else (1.0 if seen < -0.25 else sidey)
            net = self.ab(X, g, 91.2, sidey * rng.uniform(1.2, 2.5))
            shot(net)
            ot = a.get("seg") != "reg"
            big = ot or (g > 3000.0 and abs(int(self.loop.lg.score_home) - int(self.loop.lg.score_away)) <= 1)
            kind = rng.choice(("fist", "glass", "slide") if big or t.get("star") else ("fist", "point", "glass"))
            segs.append(_dead(g, 9.0 if not big else 12.0, net, net, ph="goal", why=("goal", {"player_id": shooter}), scorer=shooter, scorer_side=X, celly=kind, term=ot))
            if ot:
                return segs, {"g": g, "puck": net, "side": None, "car": None}
            segs.append(_dead(g, 7.0, net, (0.0, 0.0), fo=(0.0, 0.0), ph="stoppage", reason="goal"))
            fos, st = self._faceoff(g, (0.0, 0.0), prefer, rng, "after_goal")
            return segs + fos, st
        gol = a.get("goalie_id")
        gk = self.skills.get(gol) if gol else {}
        if oc == "SAVED" and not a.get("empty_net"):
            gp = self.pos.get(self.goalie_on.get(opp(X)) or "") or [*self.ab(X, g, 85.5, 0.0)]
            aim = (gp[0], max(-3.0, min(3.0, gp[1] + rng.uniform(-1.4, 1.4))))
            if si.get("pad"):
                aim = (gp[0], math.copysign(2.4, -L[1] or 1.0))
            hold = 0.02 + 0.34 * gk.get("reb", 0.5)          # with the scrambles, about 19 covers a night
            shot(aim)
            if avail >= 11.0 and not soon and rng.random() < 0.13:      # off the shoulder or the blocker, up and over the glass
                gone = (clamp(aim[0] + self.dir(X, g) * 6.0, -99.0, 99.0), rng.choice((-1.0, 1.0)) * 50.0) if rng.random() < 0.5 else (112.0 * self.dir(X, g), rng.uniform(-14.0, 14.0))
                dot = self.ab(X, g, ZONE_DOT_U, DOT_V if lv >= 0 else -DOT_V)
                fly = _dead(g, 0.8, aim, gone, reason="out", lift=20.0)
                wh = _dead(g, rng.uniform(7.0, 9.0), gone, dot, fo=dot, why=("out", {}), reason="out")
                wh["ev"].append({"type": "stoppage", "meta": {"reason": "out", "side": X}})
                fos, st = self._faceoff(g, dot, prefer, rng, "out", offender=X)
                return segs + [fly, wh] + fos, st
            if avail >= 11.0 and rng.random() < hold + 0.12:
                dot = self.ab(X, g, ZONE_DOT_U, DOT_V if lv >= 0 else -DOT_V)
                wh = _dead(g, rng.uniform(7.0, 9.0), aim, dot, fo=dot, why=("freeze", {"goalie_id": gol}), reason="freeze", scrum=X, cover=opp(X))
                wh["ev"].append({"type": "stoppage", "meta": {"reason": "freeze", "side": opp(X), "player_id": gol}})
                segs.append(wh)
                fos, st = self._faceoff(g, dot, prefer, rng, "freeze", offender=X)
                return segs + fos, st
            reb = soon and prefer == X
            pad = si.get("pad") if si.get("pad") in self.pos else None
            if pad and pulled is None:                    # low, off the far pad, to the man at the net: that was the idea
                q = self.pos[pad]
                dx, dy = q[0] - aim[0], q[1] - aim[1]
                m = math.hypot(dx, dy) or 1.0
                return segs, {"g": g, "puck": (aim[0] - 1.6 * self.dir(X, g), aim[1]), "side": None, "car": None, "pv": (dx / m * (15.0 + m) + rng.uniform(-5.0, 5.0), dy / m * (15.0 + m) + rng.uniform(-5.0, 5.0)),
                              "to": None, "src": "rebound"}
            if reb or rng.random() < 0.34 - 0.24 * gk.get("reb", 0.5):      # a rebound out in front
                ang, sp = rng.uniform(-0.9, 0.9), rng.uniform(16.0, 27.0)
            else:                                         # a good goalie steers it to the corner
                ang = rng.choice((-1.0, 1.0)) * rng.uniform(1.0 if rng.random() < 0.4 + 0.5 * gk.get("reb", 0.5) else 0.3, 1.45)
                sp = rng.uniform(20.0, 38.0)
            d = self.dir(X, g)
            return segs, {"g": g, "puck": (aim[0] - 1.6 * d, aim[1]), "side": None, "car": None, "pv": (-d * sp * math.cos(ang), sp * math.sin(ang)),
                          "to": X if reb else None, "src": "rebound", **(pulled or {})}
        if oc == "BLOCKED":
            who = self.hk.shield if self.hk.shield in self.pos else a.get("blocker_id")
            b = self.pos.get(who or "")
            net = self.ab(X, g, NET_X, 0.0)
            _d, k = seg_dist(L[0], L[1], net[0], net[1], b[0], b[1]) if b else (99.0, 0.2)
            if _d > 5.0:                                  # he is nowhere near it: whoever is really in the lane takes it
                near = [(seg_dist(L[0], L[1], net[0], net[1], *self.pos[q][:2]), q) for q in self.hk.ice(opp(X)) if q in self.pos]
                near = [(z, q) for z, q in near if 0.03 < z[1] < 0.8]
                if near and min(near)[0][0] < _d:
                    (_d, k), who = min(near)
                    b = self.pos[who]
            k = max(0.05, min(0.62, k))
            bp = (L[0] + k * (net[0] - L[0]), L[1] + k * (net[1] - L[1]))
            if b:                                             # the puck finds him, he gets as much of himself in front of it as he can
                pull = min(1.0, 2.2 / max(0.1, _d))
                go = min(1.0, 26.0 / max(0.1, 4.0 * math.hypot(bp[0] - b[0], bp[1] - b[1])))      # no faster than a man can skate
                b[2], b[3] = (bp[0] - b[0]) * 4.0 * go, (bp[1] - b[1]) * 4.0 * go
                bp = (bp[0] + (b[0] - bp[0]) * (1.0 - pull), bp[1] + (b[1] - bp[1]) * (1.0 - pull))
            shot(bp, blocked=True, blocker=who)
            ang, sp = rng.uniform(-math.pi, math.pi), rng.uniform(7.0, 22.0)
            return segs, {"g": g, "puck": bp, "side": None, "car": None, "pv": (sp * math.cos(ang), sp * math.sin(ang)), "to": prefer if soon else None, "src": "block", **(pulled or {})}
        # wide: past the post, off the end boards and back into play
        sgn = rng.choice((-1.0, 1.0)) if abs(lv) < 12 else (1.0 if lv < 0 else -1.0) * (1.0 if rng.random() < 0.6 else -1.0)
        v1 = sgn * rng.uniform(3.8, 9.0)
        post = stype not in ("wraparound",) and rng.random() < (0.16 if lu > 58.0 and abs(lv) < 18.0 else 0.05)
        gk_ = self.pos.get(self.goalie_on.get(opp(X)) or "")
        if post:
            v1 = sgn * 3.1
            a["how"] = "post"
        wide = self.ab(X, g, 88.6 if post else 90.0, v1)
        shot(wide, post=post)
        d = self.dir(X, g)
        if avail >= 14.0 and not post and rng.random() < 0.26:
            dot = self.ab(X, g, ZONE_DOT_U, DOT_V * sgn)
            gone = self.ab(X, g, 108.0, v1 + sgn * rng.uniform(2.0, 8.0))
            segs.append(_seg("loose", g, g + 0.7, wide, gone, side=X, lift=16.0, out=True))
            g += 0.7
            wh = _dead(g, rng.uniform(7.0, 9.0), gone, dot, fo=dot, why=("out", {}), reason="out")
            wh["ev"].append({"type": "stoppage", "meta": {"reason": "out", "side": X}})
            segs.append(wh)
            fos, st = self._faceoff(g, dot, prefer, rng, "out", offender=X)
            return segs + fos, st
        h = math.hypot(wide[0] - L[0], wide[1] - L[1]) or 1.0
        k = 0.75 * speed / h
        pv = (-d * 24.0, sgn * 16.0) if post else ((wide[0] - L[0]) * k, (wide[1] - L[1]) * k)
        return segs, {"g": g, "puck": wide, "side": None, "car": None, "pv": pv, "to": prefer if soon else None, "src": "wide"}

    # ── fights. The box score has two majors; how it looks is decided here, and is the same on every replay
    def fight_plan(self, pen: Dict[str, Any]) -> Dict[str, Any]:
        """Staged, after a dirty hit, or out of a scrum; and whether everybody else joins in."""
        lp = self.loop
        r = random.Random(zlib.crc32(f"{lp.lg.seed}|fight|{pen.get('key')}".encode()))
        tier = int((getattr(lp, "rivalry", None) or {}).get("tier") or 0)
        x = r.random()
        style = "staged" if x < 0.40 else "dirty" if x < 0.80 else "scrum"
        goalies = lp.odd("gfight")
        brawl = goalies or lp.odd("brawl") or r.random() < (0.0 if lp.lg.is_playoff and tier < 2 else {0: 0.05, 1: 0.38, 2: 0.55, 3: 0.70}.get(tier, 0.4))
        return {"style": style, "brawl": brawl, "bench": lp.odd("bench") and "bench_done" not in lp.lg.scratch and not goalies, "goalies": goalies, "dirty_by": "home" if r.random() < 0.5 else "away"}

    def _fight(self, A, nxt, rng, state):
        g, pen = float(A["t"]), A["pen"]
        a, b = pen.get("player_id"), pen.get("rival_id")
        plan = self.fight_plan(pen)
        p0 = state.get("puck") or (0.0, 0.0)
        d = rng.uniform(17.0, 23.0)
        if plan["brawl"]:
            d = rng.uniform(46.0, 60.0) + (14.0 if plan["goalies"] else 0.0)
        ft = {"a": a, "b": b, "win": {"home": a, "away": b}.get(str(pen.get("winner") or "")), "brawl": plan["brawl"], "bench": plan.get("bench"), "goalies": plan["goalies"], "style": plan["style"]}
        dot = (0.0, 0.0) if plan["brawl"] else ((NZ_DOT_U if p0[0] > 0 else -NZ_DOT_U), DOT_V if p0[1] > 0 else -DOT_V)
        segs = [_dead(g, d, p0, p0, ph="fight", fight=ft, why=("penalty", {"player_id": a}), reason="penalty"),
                _dead(g, 13.0, p0, dot, fo=dot, why=("penalty", {"player_id": a}), reason="penalty", to_box=a, box_side="home", rival_box=b)]
        fos, st = self._faceoff(g, dot, None, rng, "penalty")
        return segs + fos, st

    def _beat(self, kind: str, pt: float, gc: float, who: Any = None, hurt: Any = None) -> None:
        self._events.append({"type": "fight_beat", "t": gc, "pt": round(pt, 2), "meta": {"kind": kind, "side": self.loop.book.side.get(who), "player_id": who, "victim_id": hurt}})

    def _brawl(self, pt: float, dt: float, seg: Dict[str, Any], gc: float, puck: Tuple[float, float]) -> None:
        """Two men with their gloves off, or ten. They circle, grab hold, throw, and go down; the linesmen take them apart."""
        F, el, T = seg["fight"], pt - seg["pt0"], seg["pt1"] - seg["pt0"]
        rng = self.hk.rng
        if "pairs" not in F:
            for s, p in (("home", F["a"]), ("away", F["b"])):      # both are out there for it
                if p and p not in self.onice[s] and self.onice[s]:
                    near = min((q for q in self.onice[s] if q in self.pos), key=lambda q: math.hypot(self.pos[q][0] - puck[0], self.pos[q][1] - puck[1]), default=None)
                    if near is not None:
                        self.onice[s][self.onice[s].index(near)] = p
                        self.pos[p] = [*self.pos[near][:2], 0.0, 0.0]
                self.waiting.pop(p, None)
            A_, B_ = self.pos.get(F["a"]) or [0.0, 0.0], self.pos.get(F["b"]) or [0.0, 0.0]
            c = (clamp((A_[0] + B_[0]) / 2, -58.0, 58.0), clamp((A_[1] + B_[1]) / 2, -20.0, 20.0))
            F["c"] = c
            F["pairs"] = [{"a": F["a"], "b": F["b"], "c": c, "t": 0.0, "end": T - (4.0 if not F["brawl"] else 9.0), "win": F["win"], "main": True}]
            if F["brawl"]:
                hs, as_ = [[p for p in self.onice[s] if p not in (F["a"], F["b"]) and p in self.pos] for s in SIDES]
                for i, p in enumerate(hs[:len(as_)]):
                    q = min(as_, key=lambda z: math.hypot(self.pos[z][0] - self.pos[p][0], self.pos[z][1] - self.pos[p][1]))
                    as_.remove(q)
                    an = 0.8 + i * math.pi / 2
                    spot = (clamp(c[0] + 21.0 * math.cos(an), -80.0, 80.0), clamp(c[1] + 16.0 * math.sin(an), -33.0, 33.0))
                    F["pairs"].append({"a": p, "b": q, "c": spot, "t": 2.6 + 0.8 * i, "end": T - 12.0 + 1.6 * i, "win": p if rng.random() < 0.4 else q if rng.random() < 0.6 else None})
            if F["goalies"] and all(self.goalie_on.get(s) in self.pos for s in SIDES):
                gh, ga = self.goalie_on["home"], self.goalie_on["away"]
                F["pairs"].append({"a": gh, "b": ga, "c": (0.0, 0.0 if math.hypot(*c) > 18.0 else (24.0 if c[1] < 0 else -24.0)), "t": 9.0, "end": T - 5.0, "win": gh if rng.random() < 0.5 else ga, "g": True})
            for q in F["pairs"]:
                q.update({"th": rng.uniform(0.0, 6.28), "next": 0.0, "off": False})
        busy = set()
        for i, q in enumerate(F["pairs"]):
            if el < q["t"]:
                continue
            busy.update((q["a"], q["b"]))
            self._pair(q, el, pt, dt, gc, F)
        if F.get("bench") and el > 5.5 and not F.get("_l"):
            F["_l"] = True
            self._off_the_bench(F, el, T, pt, gc)
        if F["brawl"] and el > 5.0 and not F.get("_b"):
            F["_b"] = True
            self.fx.append(["brawl"])
            self._beat("brawl", pt, gc, F["a"], F["b"])
        for k in (17.0, 30.0):
            if F["brawl"] and el > k and el < T - 13.0 and not F.get(k):
                F[k] = True
                self._beat("brawl_on", pt, gc)
        if F["goalies"] and el > 12.0 and not F.get("_g"):
            F["_g"] = True
            self.fx.append(["goalie_fight"])
            self._beat("goalie_fight", pt, gc, self.goalie_on.get("home"), self.goalie_on.get("away"))
        c = F["c"]
        for s in SIDES:                                        # everybody else gives them room and watches
            for i, p in enumerate(self.onice[s]):
                st = self.pos.get(p)
                if st is None or p in busy or p in self.waiting:
                    continue
                an = math.atan2(st[1] - c[1], st[0] - c[0])
                x, y = clampxy(c[0] + 23.0 * math.cos(an), c[1] + 20.0 * math.sin(an))
                steer(st, x, y, dt, 13.0, 14.0, 18.0)
                ag = self.agent(p)
                ag["face"] = turn_to(ag["face"], math.atan2(c[1] - st[1], c[0] - st[0]), 6.0, dt)
                self.pose(p, P_GLIDE, 0.0)
        self.spread([p for s in SIDES for p in self.onice[s] if p in self.pos and p not in busy], None)
        self._goers(pt, dt)
        if not F["goalies"]:
            self._goalies(gc, puck, dt, seg)

    def _off_the_bench(self, F: Dict[str, Any], el: float, T: float, pt: float, gc: float) -> None:
        """Somebody cannot watch it any more. He goes over the boards, and that is ten games."""
        side = "home" if self.hk.rng.random() < 0.5 else "away"
        busy = set(self.pos) | set(self.boxed) | set(self.waiting)
        book, tough = self.loop.book, lambda p: self.skills.get(p).get("chk", 0.5)
        pool = [p for p, s in book.side.items() if s == side and p not in busy and book.pos(p) not in ("G", "")]
        fighting = {x for q in F["pairs"] for x in (q["a"], q["b"])}
        foes = [p for p in self.onice[opp(side)] if p in self.pos and p not in fighting]
        if not pool or not foes:
            return
        self.loop.lg.scratch["bench_done"] = True
        p, foe = max(pool, key=tough), min(foes, key=lambda z: math.hypot(self.pos[z][0] - BENCH_DOOR[side][0], self.pos[z][1] - BENCH_DOOR[side][1]))
        self.pos[p] = [*BENCH_DOOR[side], 0.0, -8.0]
        self.leaving[p] = {"side": side, "since": pt, "fight": pt + (T - el) - 3.0}
        c = (clamp(F["c"][0] + (22.0 if F["c"][0] < 20.0 else -22.0), -70.0, 70.0), clamp(F["c"][1] + 8.0, -20.0, 24.0))
        F["pairs"].append({"a": p, "b": foe, "c": c, "t": el + 1.2, "end": T - 6.0, "win": None, "th": 0.0, "next": 0.0, "off": False})
        self.fx.append(["off_bench", p])
        self._beat("left_bench", pt, gc, p, foe)

    def _pair(self, q: Dict[str, Any], el: float, pt: float, dt: float, gc: float, F: Dict[str, Any]) -> None:
        a, b = q["a"], q["b"]
        if a not in self.pos or b not in self.pos:
            return
        A, B, k, end, g = self.pos[a], self.pos[b], el - q["t"], q["end"] - q["t"], bool(q.get("g"))
        rng, c = self.hk.rng, q["c"]
        go = 3.4 if g else 1.6                                  # when they are close enough and the gloves are off
        sq, hold = go + (1.8 if q.get("main") or g else 0.5), go + (4.2 if q.get("main") or g else 1.6)
        done = el >= q["end"]
        R = 5.0 if k < sq else 3.4 if k < hold else 2.5
        if done:
            R = 2.6 if k < end + 1.6 else 11.0
        q["th"] += dt * (0.75 if go < k < hold else 0.35 if not done else 0.0)
        cx, cy = c[0] + 1.2 * math.sin(k * 0.7), c[1] + 1.0 * math.cos(k * 0.5)
        if "t0" not in q:                                       # they come in from where they are
            q["t0"], q["th"] = True, math.atan2(A[1] - B[1], A[0] - B[0])
        for p, st, sg in ((a, A, 1.0), (b, B, -1.0)):
            x, y = cx + sg * R * math.cos(q["th"]), cy + sg * R * math.sin(q["th"])
            if p != q.get("down"):
                steer(st, *clampxy(x, y), dt, 28.0 if g and k < go else 21.0 if k < go else 9.0, 26.0, 30.0)
            else:
                st[2] = st[3] = 0.0
            o = B if p == a else A
            ag = self.agent(p)
            ag["face"] = turn_to(ag["face"], math.atan2(o[1] - st[1], o[0] - st[0]), 9.0, dt)
            ag["down"] = -1.0
        if not q["off"] and k > go * 0.55:
            q["off"] = True
            for p, st in ((a, A), (b, B)):
                self.pose(p, MV.G_SQUARE if g else MV.GLOVES_OFF, 0.7)
                self.fx.append(["gloves", p])
        near = math.hypot(A[0] - B[0], A[1] - B[1]) < R + 3.5
        if done:
            if "fin" not in q:
                q["fin"] = pt
                w = q["win"]
                lose = b if w == a else a if w == b else None
                if lose and not g:
                    q["down"] = lose
                    self.pose(lose, MV.FIGHT_DOWN, 2.6)
                    self.pose(w, MV.ON_TOP, 1.7)
                    self.fx.append(["takedown", w, lose])
                    if q.get("main"):
                        self._beat("down", pt, gc, w, lose)
                elif q.get("main"):
                    self._beat("tie", pt, gc, a, b)
            late = pt - q["fin"]
            for p in (a, b):
                if late > 2.6 and q.get("down") == p:
                    q["down"] = None
                    self.pose(p, MV.GET_UP, 0.5)
                elif late > 1.7 and p != q.get("down"):
                    self.pose(p, MV.G_SQUARE if g else MV.ARMS_UP if p == q["win"] and q.get("main") else MV.HELD_BACK, 0.12)
                elif not q["win"]:
                    self.pose(p, MV.G_SQUARE if g else MV.GRAB, 0.12)
            return
        if k < go * 0.55:
            for p, st in ((a, A), (b, B)):
                self.pose(p, P_STRIDE if not g else G_SLIDE, 0.0)
        elif k < sq or not near:
            for p in (a, b):
                self.pose(p, MV.G_SQUARE if g else MV.SQUARE, 0.0)
        elif pt >= q["next"]:
            main = q.get("main") or g
            w = q["win"]
            up = 0.5 if w is None else 0.5 + (0.12 + 0.18 * min(1.0, k / max(1.0, end))) * (1.0 if w == a else -1.0)
            h, v = (a, b) if rng.random() < up else (b, a)
            if k < hold and rng.random() < 0.6 or not main and rng.random() < 0.55:      # they have each other by the sweater
                q["next"] = pt + rng.uniform(0.5, 0.9)
                for p in (a, b):
                    self.pose(p, MV.G_SQUARE if g else MV.GRAB, 0.9)
            else:
                q["next"] = pt + (rng.uniform(0.30, 0.55) if rng.random() < 0.75 else rng.uniform(0.9, 1.5))
                hit = rng.random() < 0.62
                self.pose(h, MV.G_PUNCH if g else MV.PUNCH_R if rng.random() < 0.65 else MV.PUNCH_L, 0.34)
                if hit:
                    self.pose(v, MV.G_PUNCHED if g else MV.JERSEYED if v != w and k > 0.6 * end and rng.random() < 0.4 else MV.PUNCHED, 0.32)
                    if main and v != w and k > 0.45 * end and not q.get("big"):
                        q["big"] = True
                        self._beat("landed", pt, gc, h, v)
                else:
                    self.pose(v, MV.G_SQUARE if g else MV.GRAB, 0.3)
                self.fx.append(["punch", h, v, int(hit)])

    def _kicked(self, A, nxt, rng):
        """It goes in off a skate that was swung at it. The referee is waving before it stops, and the league has a look."""
        g, a = float(A["t"]), A["att"]
        X = a["side"]
        loc = A.get("shot_loc") or {}
        L = (float(loc.get("x", 0.0)), float(loc.get("y", 0.0)))
        net, mouth = self.ab(X, g, 91.0, rng.uniform(-2.0, 2.0)), self.ab(X, g, 83.0, 0.0)
        near = lambda p: math.hypot(self.pos[p][0] - mouth[0], self.pos[p][1] - mouth[1])
        mates = [p for p in self.onice[X] if p in self.pos and p != a.get("shooter_id")]
        who = min(mates, key=near, default=a.get("shooter_id"))
        out = math.hypot(L[0] - net[0], L[1] - net[1])
        if who not in self.pos or out < 12.0 and a.get("shooter_id") in self.pos:
            who = a.get("shooter_id")                          # he is on top of it himself
        spot, T = L, 0.12
        if who in self.pos and who != a.get("shooter_id"):    # the shot comes through to the man at the net
            q, d = self.pos[who], near(who)
            k = max(0.0, 1.0 - 6.0 / max(6.0, d))
            spot = (q[0] + (mouth[0] - q[0]) * k, q[1] + (mouth[1] - q[1]) * k)
            T = max(0.12, math.hypot(spot[0] - L[0], spot[1] - L[1]) / 85.0, math.hypot(spot[0] - q[0], spot[1] - q[1]) / 27.0)
            q[2], q[3] = (spot[0] - q[0]) / T, (spot[1] - q[1]) / T
            a["kick_at"], a["kick_t"] = [round(spot[0], 1), round(spot[1], 1)], round(T, 2)
        a["kicker"] = who
        if who in self.pos:
            self.pose(who, MV.KICK, 0.6 + T)
        t1 = max(0.12, math.hypot(net[0] - spot[0], net[1] - spot[1]) / 55.0)
        fly = _seg("shot", g, g + T + t1, L, net, side=X, car=who, ptype="kick", lift=0.0, result="KICKED")
        if spot is not L:
            fly["poly"] = [L, spot, net]
        dot = self.ab(X, g, NZ_DOT_U, rng.choice((-DOT_V, DOT_V)))
        g = fly["g1"]
        wh = _dead(g, 9.0, net, net, why=("kicked", {"player_id": who}), reason="kicked")
        wh["ev"].append({"type": "stoppage", "meta": {"reason": "kicked", "side": X, "player_id": who}})
        fos, st = self._faceoff(g, dot, (nxt.get("att") or {}).get("side") if nxt is not None else None, rng, "kicked")
        return [fly, wh, _dead(g, 7.0, net, dot, fo=dot, reason="kicked")] + fos, st

    def _penalty_shot(self, A, nxt, rng):
        """One man, one goalie. The engine has already settled how it ends."""
        g, r = float(A["t"]), A["ps"]
        X = r["side"]
        near = self.ab(X, g, 72.0, rng.uniform(-6.0, 6.0))
        net = self.ab(X, g, 90.6 if r.get("goal") else 86.0, rng.uniform(-2.0, 2.0) if r.get("outcome") != "MISSED" else rng.choice((-5.0, 5.0)))
        kw = {"k": "dead", "ph": "pshot", "so": r}
        segs = [_dead(g, 6.0, (0.0, 0.0), near, carry_by=r.get("shooter_id"), **kw), _dead(g, 0.5, near, net, **kw), _dead(g, 2.4, net, net, **kw)]
        segs[1]["shot_dead"] = True
        prefer = (nxt.get("att") or {}).get("side") if nxt is not None else None
        dot = (0.0, 0.0) if r.get("goal") else self.ab(X, g, ZONE_DOT_U, rng.choice((-DOT_V, DOT_V)))
        segs.append(_dead(g, 9.0, net, dot, fo=dot, ph="stoppage", reason="goal" if r.get("goal") else "after_penalty_shot"))
        fos, st = self._faceoff(g, dot, prefer, rng, "after_goal" if r.get("goal") else "penalty_shot")
        return segs + fos, st

    def pull_ahead(self, A, nxt, X, rng) -> Optional[Dict[str, Any]]:
        """The same team's next shot sometimes comes right now, off the rebound, when its shooter is standing there."""
        a, b = A.get("att") or {}, (nxt or {}).get("att") or {}
        if nxt is None or nxt.get("type") not in ("attempt", "goal") or b.get("side") != X or a.get("outcome") not in ("SAVED", "BLOCKED") or a.get("empty_net") or b.get("empty_net"):
            return None
        S = b.get("shooter_id")
        if S not in (self.onice.get(X) or []) or S in self.waiting or S not in self.pos or b.get("strength_engine") != a.get("strength_engine"):
            return None
        g = float(A["t"])
        u, v = self.rel(X, g, *self.pos[S][:2])
        if u < 58.0 or abs(v) > 24.0:
            return None
        ast = b.get("assist_ids") or []
        if nxt["type"] == "goal" and ast and a.get("shooter_id") not in ast and rng.random() < 0.7:
            return None
        for r in self.loop._timeline[max(0, self.loop._timeline_idx - 3):]:
            if g < float(r["t"]) < float(nxt["t"]) - 1e-6 and r.get("aidx") not in (A.get("aidx"), nxt.get("aidx")):
                return None
        if rng.random() > 0.85:
            return None
        t = g + rng.uniform(1.2, 2.3)
        if t > float(nxt["t"]):
            return None
        nxt["t_eng"] = t
        nxt["reb"] = True
        self.slide(nxt, t)
        gp = self.pos.get(self.goalie_on.get(opp(X)) or "") or [*self.ab(X, g, 85.0, 0.0)]
        dx, dy = self.pos[S][0] - gp[0], self.pos[S][1] - gp[1]
        d = math.hypot(dx, dy) or 1.0
        sp = 14.0 + 0.9 * d
        return {"for": S, "to": X, "src": "rebound", "pv": (dx / d * sp + rng.uniform(-4, 4), dy / d * sp + rng.uniform(-4, 4))}

    def _min_gap(self, A, B, gend: float, gB: float, last: Optional[Dict[str, Any]]) -> float:
        """Give the play after a draw or a shot a moment before the next scheduled shot, when the clock allows it."""
        if B is None or B.get("type") not in ("attempt", "goal"):
            return gB
        gB = float(B["t"])
        if A.get("type") == "penalty_shot":               # the shot follows its own whistle: no play in between
            return gB
        if B.get("reb"):
            return gB
        want = gend + (2.8 if last is not None and last.get("draw") else (0.8 if (B.get("att") or {}).get("chance") == "rebound" else 1.6))
        if gB >= want:
            return gB
        _lo, hi = self.window(B, gend)
        self.slide(B, max(gB, min(hi, want)))
        return float(B["t"])

    # ── live interval
    def _live_substep(self, sg: Dict[str, Any], pp: float) -> None:
        if self.play is None or self.play.seg is not sg:
            self.play = self.hk
            self.hk.begin(sg, sg.get("state") or {}, sg["pt0"])
            sg["hist_pt"], sg["hist_g"] = [sg["pt0"]], [sg["g0"]]
            sg["_last_pp"] = sg["pt0"]
        dt = pp - sg.get("_last_pp", sg["pt0"])
        if dt <= 1e-6:
            return
        sg["_last_pp"] = pp
        self._cur_seg = sg
        self.hk.tick(pp, dt)
        if pp - sg["hist_pt"][-1] >= 0.45 or self.hk.done or self.hk.reset_req:
            sg["hist_pt"].append(pp)
            sg["hist_g"].append(self.hk.gc)
        if self.hk.reset_req:
            self._live_reset(sg, pp, self.hk.reset_req)
        elif self.hk.done:
            if self.hk.release is not None and sg.get("B") is not None:
                eng = float(sg["B"].get("t_eng", sg["B"]["t"]))
                self.slide(sg["B"], self.hk.gc)
                self.slid.append(self.hk.gc - eng)
            self._live_finish(sg, pp)

    def _choose_shot(self, B, X, L, rng, avail):
        a = B.get("att") or {}
        S = a.get("shooter_id")
        t = self.skills.get(S) if S else {}
        ch = "breakaway" if self.hk.solo is not None and self.hk.solo["S"] == S and "got" in self.hk.solo else a.get("chance")
        lu, lv = self.rel(X, float(B["t"]), *L)
        hand = 1.0 if t.get("hand") == "R" else -1.0
        off_wing = lv * hand < -6.0                       # a one-timer needs the puck on his forehand side
        dek, spw, one = t.get("dek", 0.5), t.get("spw", 0.5), t.get("one", 0.5)
        if ch == "breakaway":
            w = {"wrist": 3.2, "deke": 0.4 + 1.8 * dek, "snap": 3.4, "backhand": 0.1 + 0.5 * dek}
        elif ch == "point" or lu < 42.0:
            w = {"slap": 1.0 + 3.0 * spw, "wrist": 2.2, "snap": 1.2, "one_timer": 0.6 + one}
        elif lu >= 84.0 and abs(lv) >= 3.0:
            w = {"wraparound": 3.0, "backhand": 1.0, "wrist": 0.8}
            if t.get("elite_hands") and lu > 88.0:
                w["lacrosse"] = 0.35
        elif ch == "rebound":
            w = {"backhand": 0.5, "wrist": 2.4, "snap": 1.8, "tip": 0.6}
        elif ch == "high_danger":
            w = {"wrist": 2.0, "tip": 1.6, "backhand": 0.3, "one_timer": 0.8 + one, "snap": 1.6}
        elif ch == "slot":
            w = {"one_timer": 1.0 + 2.6 * one * (1.0 if off_wing or abs(lv) < 8 else 0.5), "snap": 2.4, "wrist": 2.0, "slap": 0.3 + 0.6 * spw}
        else:
            w = {"wrist": 2.0, "snap": 2.0, "slap": 0.3 + 0.9 * spw, "one_timer": 0.8 * one}
        if t.get("elite_hands") and ch in ("high_danger", "breakaway", "rebound"):
            w["between_legs"] = 0.12
        pick = rng.choices(list(w), weights=list(w.values()), k=1)[0]
        defl = pick not in ("tip", "wraparound", "deke", "lacrosse", "between_legs") and a.get("outcome") in ("SAVED", "MISSED") and lu < 66.0 and rng.random() < (0.95 if lu < 52.0 else 0.62)
        return pick, defl

    def _live_finish(self, sg: Dict[str, Any], pp: float) -> None:
        """The puck leaves his stick (or a whistle goes): remember how the chance came about and line up what follows."""
        hk, B = self.hk, sg["B"]
        self._close_live(sg, pp)
        X, S = hk.due()
        end = {"g": hk.gc, "puck": (hk.puck[0], hk.puck[1]), "side": hk.side if hk.mode == "carry" else None, "car": hk.owner if hk.mode == "carry" else None}
        if hk.release is not None and B is not None and X is not None:
            loc = hk.release["loc"]
            B["shot_loc"] = {"x": round(loc[0], 1), "y": round(loc[1], 1), "est": True, "from_motion": True}
            rng = self._rng("shot", B.get("key"))
            shot, defl = self._choose_shot(B, X, loc, rng, 99.0)
            ps = next((m for m in reversed(hk.moves) if m["kind"] == "pass" and m.get("rcv") == S), None)
            got = next((m for m in reversed(hk.moves) if m["kind"] == "recv" and m.get("pid") == S), None)
            fore = ps is None or hk.forehand(S, X, ps["from"], loc)
            over = ps is not None and hk.across(S, X, ps["from"], loc)
            hit_first = hk.one and got is not None and pp - got["pt"] < 0.4 and over
            fresh = got is not None and got.get("how") == "pass" and pp - got["pt"] < 0.55 and fore
            tipin = bool((hk.fin or {}).get("tipped")) and got is not None and pp - got["pt"] < 0.5
            if tipin:
                shot, defl = "tip", False
                self.fx.append(["defl", S])
                hk.st["deflect"] = hk.st.get("deflect", 0) + 1
            elif hit_first and shot not in ("tip", "deke", "wraparound"):
                shot = "one_timer"
                hk.one_t = pp
            elif shot == "one_timer" and not over or shot == "tip" and not fresh:
                shot = "snap" if shot == "one_timer" else "wrist"
            pad = None
            tipper = hk.net_front(X, S) if defl else None
            defl = tipper is not None
            u_, v_ = self.rel(X, hk.gc, *loc)
            if shot in ("wrist", "snap", "slap") and u_ > 68.0 and S in self.pos and not hk.on_forehand(S):
                shot = "backhand"                             # in tight there is no time to bring it across
            elif shot == "backhand" and u_ < 62.0:
                shot = "wrist"
            if (B.get("att") or {}).get("outcome") == "SAVED" and shot in ("wrist", "snap", "slap") and not defl and not (B.get("att") or {}).get("empty_net") and (u_ < 60.0 or abs(v_) > 13.0):
                front = [p for p in hk.ice(X) if p != S and self.rel(X, hk.gc, *self.pos[p][:2])[0] > 74.0 and abs(self.rel(X, hk.gc, *self.pos[p][:2])[1]) < 10.0]
                if front and rng.random() < 0.55:
                    pad = front[0]
                    self._play_stats["pads"] = self._play_stats.get("pads", 0) + 1
                    self.fx.append(["pad", S])
            self._shot[B["key"]] = {"shot_type": shot, "deflected": bool(defl), "tipper": tipper, "pad": pad}
            if S in self.pos:
                self.pose(S, SHOT_POSE.get(shot, P_SHOOT), 0.5)
                if shot not in ("wraparound", "between_legs", "deke"):
                    n_ = self.ab(X, hk.gc, NET_X, 0.0)
                    self.agent(S)["face"] = turn_to(self.agent(S)["face"], math.atan2(n_[1] - self.pos[S][1], n_[0] - self.pos[S][0]), 9.0, 0.1)
            self._true_label(B, X, S, loc, hk.gc)
            p0 = got["at"] if got is not None and got.get("at") else loc
            mv = ps if ps is not None and pp - ps["pt"] < 4.0 else None
            first = next((m for m in hk.moves if pp - m["pt"] <= 5.0), None)
            t0 = first["pt"] if first else pp
            self._bu[B["key"]] = {"shooter": S, "kind": "pass" if mv else "carry", "passer": mv["pid"] if mv else None, "from_xy": mv["from"] if mv else None,
                                  "rush": hk.rushed(), "ptype": mv.get("ptype") if mv else None, "shot_type": shot, "seg": {"p1": loc, "p0": p0},
                                  "start_seg": {"pt0": t0}, "pt": t0, "forced": bool(hk.release.get("forced"))}
            end = {"g": hk.gc, "puck": loc, "side": X, "car": S}
            if shot in ("between_legs", "lacrosse"):
                self.trick(S, shot, pp, hk.gc)
        if self.plans:
            self.plans[-1]["end"] = end
        self.play = None
        self._build_next_plan()

    def _true_label(self, B: Dict[str, Any], X: str, S: Optional[str], loc: Tuple[float, float], gc: float) -> None:
        """"Breakaway", "rebound" and "screened" are only said when the picture shows one."""
        a = B.get("att") or {}
        a.setdefault("booked_as", (a.get("chance"), a.get("rebound"), a.get("screened")))      # what the engine called it, for rulings that must not depend on watching
        u, v = self.rel(X, gc, *loc)
        foe = [self.rel(X, gc, *self.pos[q][:2]) for q in self.hk.ice(opp(X))]
        alone = u > 50.0 and not any(z[0] > u - 2.0 and abs(z[1]) < 26.0 or math.hypot(z[0] - u, z[1] - v) < 6.0 for z in foe)
        dist = math.hypot(NET_X - u, v)
        plain = "point" if u < 46.0 else ("high_danger" if dist < 15.0 and abs(v) < 12.0 else ("slot" if u < NET_X and abs(v) < 17.0 else "perimeter"))
        since = self.hk.alone_t
        was_alone = since is not None and since[0] == S and self.hk.pt - since[1] > 0.45 and self.hk.gc - self.hk.entry_t < 6.0
        last = self.__dict__.get("_last_rel")
        quick = last is not None and last[0] == X and 0.0 < gc - last[1] < 4.0
        ch = "rebound" if quick and dist < 30.0 else ("breakaway" if alone and self.hk.solo is not None and "got" in self.hk.solo or alone and (self.hk.rush is not None and self.hk.rush["d"] == 0 or was_alone) else plain)
        a["chance"], a["rebound"] = ch, ch == "rebound"
        if a.get("empty_net"):
            a["look"] = {"xg": 0.9, "danger": "high"}
        else:                                                  # how good a chance it was, from what everybody just saw
            lane = min((z for z in (seg_dist(u, v, NET_X, 0.0, *p)[0] for p in foe)), default=12.0)
            room = min((math.hypot(z[0] - u, z[1] - v) for z in foe), default=20.0)
            xg = shot_xg(u, v, room, max(lane, 2.0) if a.get("outcome") != "BLOCKED" else lane, bool(self.hk.one), ch == "breakaway") * (1.5 if ch == "rebound" else 1.0)
            a["look"] = {"xg": round(min(xg, 0.6), 3), "danger": "high" if xg >= 0.13 else "medium" if xg >= 0.06 else "low"}
        self.hk.solo = None
        a["screened"] = any(p != S and self.rel(X, gc, *self.pos[p][:2])[0] > max(u, 74.0) and abs(self.rel(X, gc, *self.pos[p][:2])[1]) < 9.0 for p in self.hk.ice(X))
        self._last_rel = (X, gc)

    def _live_reset(self, sg: Dict[str, Any], pp: float, reason: str) -> None:
        hk = self.hk
        self._close_live(sg, pp)
        B, g = sg["B"], hk.gc
        rng = self._rng("reset", B.get("key") if B else None, round(g, 1))
        puck = (hk.puck[0], hk.puck[1])
        self._play_stats["resets"] += 1
        T = hk.offender or hk.side or hk.loose_info.get("side") or "home"      # the team that did it, not the one that touched it last
        hk.offender = None
        sgn = 1.0 if puck[1] >= 0 else -1.0
        meta: Dict[str, Any] = {"reason": reason, "side": T}
        if reason == "icing":
            self._play_stats["icings"] += 1
            u, off = -ZONE_DOT_U, T
            self._freeze[T].append((g, g + 6.0))          # the team that iced it may not change
        elif reason == "offside":
            u, off = NZ_DOT_U, T
        else:
            T = getattr(hk, "freezer", "home")
            u, off = -ZONE_DOT_U, opp(T)
            meta = {"reason": "freeze", "side": T, "player_id": self.goalie_on.get(T)}
        d = self.dir(T, g)
        dot = (u * d, DOT_V * sgn)
        wh = _dead(g, rng.uniform(6.0, 8.0), puck, dot, why=(reason, {"side": T, "goalie_id": meta.get("player_id")}), fo=dot, reason=reason)
        if reason == "freeze":
            wh["cover"], wh["scrum"] = T, opp(T)
        wh["ev"].append({"type": "stoppage", "meta": meta})
        fos, st = self._faceoff(g, dot, None, rng, reason, offender=off)
        self._append_segs([wh] + fos)
        self.play = None
        st = dict(st)
        live = {"k": "live", "g0": self.flat[-1]["g1"], "g1": float(B["t"]) if B else g + 99999.0, "B": B, "ph": "play", "state": st, "side": st.get("side"),
                "car": None, "rcv": None, "fo": None, "why": None, "ev": [], "p0": st.get("puck"), "p1": st.get("puck")}
        live["pt0"], live["pt1"] = self.flat[-1]["pt1"], 1e18
        if self.plans:
            self.plans[-1]["segs"].append(live)
        self.flat.append(live)
        self.flat_g.append(live["g0"])

    # ── benches, box and goalies
    def traffic(self, pt: float, gc: float, dead: bool) -> None:
        """Who is stepping on. A new man goes over the boards as the man he replaces gets to the bench."""
        hold = self.__dict__.setdefault("_enter_hold", {})
        pair = self.__dict__.setdefault("_enter_pair", {})
        for p in list(hold):
            if p not in self.waiting and p in self.pos:
                self.waiting[p] = (pair.get(p), pt + (0.5 * len(self.waiting) if dead else 3.2))
            hold.pop(p, None)
            pair.pop(p, None)
        need = {self.hk.owner, (self.hk.pass_ or {}).get("rcv")}
        for p, (mate, t1) in list(self.waiting.items()):
            m = self.pos.get(mate) if mate in self.leaving else None
            if p not in self.pos or pt >= t1 or p in need or (m is None and not dead) or (m is not None and BENCH_DOOR["home"][1] - m[1] < 24.0 and abs(m[0]) < 48.0):
                self.waiting.pop(p, None)
        for p in list(self.waiting):
            if p not in self.onice["home"] and p not in self.onice["away"]:
                self.waiting.pop(p, None)
        for pid, b in list(self.boxed.items()):
            if gc >= b["until"] - 1e-6 and not dead:
                self.boxed.pop(pid)
                self.pos[pid] = [*BOX_DOOR[b["side"]], 0.0, 0.0]
                self.agent(pid)["face"] = math.pi / 2
                if pid not in self.onice[b["side"]]:
                    self._send_off(pid, b["side"])

    def _goers(self, pt: float, dt: float) -> None:
        """Men skating off (or to the box)."""
        on = {p for s in SIDES for p in self.onice[s]} | {g for g in self.goalie_on.values() if g}
        for pid in list(self.leaving):
            if pid in on:
                self.leaving.pop(pid)
                continue
            st, info = self.pos.get(pid), self.leaving[pid]
            if st is None:
                self.leaving.pop(pid)
                continue
            x, y = bench_spot(info["side"], pid)
            t = self.skills.get(pid)
            if info.get("fight", 0.0) > pt:                    # he came off the bench to fight: _pair moves him
                info["since"] = pt
                continue
            if info.get("jump", 0.0) > pt:                     # the sixth man: he thinks he is on, and goes for the puck
                p_ = self.hk.puck
                steer(st, p_[0] * 0.8, clamp(p_[1], -20.0, 26.0), dt, t.get("vtop", 26.0) * 0.9, t.get("a0", 20.0), t.get("turn", 20.0))
                a = self.agent(pid)
                a["face"] = turn_to(a["face"], math.atan2(st[3], st[2]), 7.0, dt)
                self.pose(pid, P_STRIDE, 0.0)
                info["since"] = pt
                continue
            steer(st, x, y + 2.0, dt, t.get("vtop", 26.0) * 0.86, t.get("a0", 20.0), t.get("turn", 20.0), arrive=False)
            a = self.agent(pid)
            a["face"] = turn_to(a["face"], math.atan2(st[3], st[2]), 7.0, dt)
            self.pose(pid, P_STRIDE, 0.0)
            if (st[1] > 36.0 and abs(st[0] - x) < 9.0) or pt - info["since"] > 14.0:
                self.leaving.pop(pid)
                self.pos.pop(pid, None)
        for pid, b in self.boxed.items():
            st = self.pos.get(pid)
            if b.get("walk") and st is not None:
                steer(st, *BOX_DOOR[b["side"]], dt, 15.0, 14.0, 18.0)
                a = self.agent(pid)
                a["face"] = turn_to(a["face"], math.atan2(st[3], st[2]), 7.0, dt)
                if math.hypot(st[0] - BOX_DOOR[b["side"]][0], st[1] - BOX_DOOR[b["side"]][1]) < 2.5:
                    b["walk"] = False
                    self.pos.pop(pid, None)
            elif b.get("walk"):
                b["walk"] = False

    @staticmethod
    def _puck(s: Dict[str, Any], pt: float, deke: bool = True) -> Tuple[float, float]:
        """A shot from beside or behind the net comes around the post, and one that misses goes past it: never through the netting."""
        if s.get("k") == "shot" and s.get("p0") and s.get("p1") and s.get("_ng") != (tuple(s["p0"]), tuple(s["p1"])):
            if s.get("_ng"):
                s["poly"] = None
            a, b = s["p0"], s["p1"]
            goal = s.get("result") == "GOAL"
            if not s.get("poly") and through_net(a[0], a[1], b[0], b[1], 0.2) and not (goal and abs(a[0]) < NET_X):
                sx = 1.0 if (a[0] if abs(a[0]) > 60.0 else b[0]) > 0 else -1.0
                way = [tuple(a)]
                if abs(a[0]) >= NET_X - 0.3:
                    ya = math.copysign(max(3.9, abs(a[1])), a[1])
                    way += [(a[0], ya), (sx * (NET_X - 1.2), math.copysign(3.9, a[1]))]
                    if not goal and abs(b[0]) >= NET_X - 0.3 and b[1] * a[1] < 0.0:
                        way.append((sx * (NET_X - 1.2), math.copysign(3.9, b[1])))
                else:
                    way.append((sx * (NET_X - 1.2), math.copysign(3.9, b[1] or a[1] or 1.0)))
                    if abs(b[1]) < 3.9:
                        b = (b[0], math.copysign(4.0, b[1] or a[1] or 1.0))
                        s["p1"] = b
                s["poly"] = way + [tuple(b)]
            s["_ng"] = (tuple(s["p0"]), tuple(s["p1"]))
        return MotionV2._puck(s, pt, deke)

    def _goalie_reach(self, side: str, st: List[float], nx: float, od: float) -> Optional[Tuple[float, float]]:
        """Where he can stop the puck behind his net before it is past him and before anybody gets there, or None."""
        hk = self.hk
        p, v, t = [hk.puck[0], hk.puck[1]], [hk.pv[0], hk.pv[1]], 0.0
        junk: List[str] = []
        inside = (st[0] - nx) * od > 0.5
        while t < 3.2:
            b = (p[0] - nx) * od
            if -11.0 < b < 6.0 and abs(p[1]) < (24.0 if b < 2.0 else 9.0):
                way = math.hypot(p[0] - st[0], p[1] - st[1])
                if inside and b < 0.0:                         # round the post
                    py = math.copysign(6.0, p[1] or 1.0)
                    way = math.hypot(nx - st[0], py - st[1]) + math.hypot(p[0] - nx, p[1] - py)
                if way - 4.0 <= 18.0 * max(0.0, t - 0.1) and hk.near(opp(side), p[0], p[1])[0] > 25.0 * t + 6.0:
                    return p[0], p[1]
            step_puck(p, v, 0.1, junk)
            t += 0.1
        return None

    def _goalie_out(self, side: str, g: str, st: List[float], nx: float, od: float, dt: float) -> bool:
        """Leaves the net to stop a dump-in behind it and set the puck for a defenceman, when nobody is close."""
        hk = self.hk
        on = self.__dict__.setdefault("_g_out", {})
        busy = hk.mode == "loose" and hk.loose_info.get("src") in ("dump", "clear", "set") and hk.loose_info.get("for") is None and self.play is hk
        px, py = hk.puck
        behind = (px - nx) * od
        ok = busy and -14.0 < behind < (45.0 if g not in on else 8.0) and (g not in on or abs(py) < 40.0) and hk.near(opp(side), px, py)[0] > (14.0 if g not in on else 9.0) and g not in self.leaving
        if ok and g not in on and not any(p in self.pos and math.hypot(self.pos[p][0] - px, self.pos[p][1] - py) < 58.0 for p in hk.ice(side)):
            ok = False                                       # nobody near enough to give it to: he stays home
        a = self.agent(g)
        long_ = float(hk.loose_info.get("u0") or 0.0) < 0.0 and hk.loose_info.get("src") in ("clear", "dump") and not hk.short(opp(side))
        if ok and g not in on and (long_ or hk.loose_info.setdefault("gk", hk.rng.random()) > 0.20 + 0.45 * self.skills.get(g).get("posn", 0.5)):      # an icing is left alone
            ok = False                                       # some of them stay home
        spot = self._goalie_reach(side, st, nx, od) if ok and (g not in on or math.hypot(*hk.pv) > 6.0) else None
        if ok and g not in on and spot is None:
            ok = False                                       # he would not get there in time: he stays in his net
        if not ok:
            if g in on:                                      # back to the net, round the post
                tx, ty = nx + od * 3.0, 0.0
                if (st[0] - nx) * od < 0.5:
                    tx, ty = nx + od * 3.0, math.copysign(6.0, st[1] or 1.0)
                steer(st, tx, ty, dt, 21.0, 24.0, 26.0, arrive=False)
                a["face"] = turn_to(a["face"], math.atan2(hk.puck[1] - st[1], hk.puck[0] - st[0]), 7.0, dt)
                self.pose(g, G_SLIDE, 0.0)
                if math.hypot(st[0] - nx - od * 3.0, st[1]) < 3.0 or math.hypot(st[0] - nx, st[1]) < 3.5 and (st[0] - nx) * od > 0.5:
                    on.pop(g, None)
                    st[2] = st[3] = 0.0
                return True
            return False
        if g not in on:
            on[g] = self._pt_now
            st[2] = st[3] = 0.0
        tx, ty = spot or (px + hk.pv[0] * 0.3, py + hk.pv[1] * 0.3)
        if (st[0] - nx) * od > 0.5 and (tx - nx) * od < 0.0:          # out past the post first
            tx, ty = nx - od * 1.0, math.copysign(6.5, py or 1.0)
        steer(st, tx, ty, dt, 19.0, 26.0, 26.0, arrive=False)
        a["face"] = turn_to(a["face"], math.atan2(py - st[1], px - st[0]), 7.0, dt)
        self.pose(g, G_READY, 0.0)
        if math.hypot(px - st[0], py - st[1]) < 5.0 and math.hypot(*hk.pv) > 6.0:
            hk.st["gset"] = hk.st.get("gset", 0) + 1
            self.pose(g, MV.G_PLAY, 0.45)
            self.fx.append(["gset", g])
            out = None                                         # moves it to the open man if there is one, or leaves it for his defenceman
            for q in hk.ice(side):
                sq = self.pos[q]
                u, v = hk.rel(side, sq[0], sq[1])
                d = math.hypot(sq[0] - px, sq[1] - py)
                free = hk.near(opp(side), sq[0], sq[1])[0]
                if 12.0 < d < 75.0 and free > 12.0 and hk.lane_clear(side, sq[0], sq[1]) > 5.0 and abs(v) > 8.0 and (out is None or free + 0.2 * (u + 89.0) > out[0]):
                    out = (free + 0.2 * (u + 89.0), q)
            if out is not None and hk.rng.random() < 0.6:
                sp_ = clamp(28.0 + 0.45 * math.hypot(self.pos[out[1]][0] - px, self.pos[out[1]][1] - py), 34.0, 52.0)
                x, y, _t = hk.lead(out[1], sp_)
                k = math.atan2(y - py, x - px)
                hk.pv = [sp_ * math.cos(k), sp_ * math.sin(k)]
                hk.loose_info = {"src": "gpass", "to": side, "for": out[1]}
            else:
                hk.pv = [0.0, 0.0]                             # stops it dead and leaves it
                hk.loose_info = {"src": "set", "to": side}
            hk._t_shape = -1.0
            self._hints.append({"pt": round(self._pt_now, 2), "t": hk.gc, "kind": "gset", "side": side, "pid": g, "rcv": out[1] if out and hk.loose_info["src"] == "gpass" else None,
                                "from": (px, py), "to": (px, py), "rush": False, "entry": False, "dump": False, "ptype": None})
        return True

    def _goalies(self, gc: float, puck: Tuple[float, float], dt: float, seg: Dict[str, Any]) -> None:
        """Square to the puck, out to cut the angle, post to post with the pass, down when it is shot low."""
        hk = self.hk
        for side in SIDES:
            g = self.goalie_on.get(side)
            if not g:
                continue
            per = seg.get("per") if (seg.get("warmup") or seg.get("k") == "faceoff") and seg.get("per") else None
            od = self.dir(side, gc, per)
            nx = -NET_X * od
            st = self.pos.get(g)
            if st is None:
                st = self.pos[g] = [nx + od * 3.0, 0.0, 0.0, 0.0]
            a, t = self.agent(g), self.skills.get(g)
            if self._goalie_out(side, g, st, nx, od, dt):
                continue
            if math.hypot(st[0] - nx, st[1]) > 13.0 or g in self.leaving:
                steer(st, nx + od * 3.0, 0.0, dt, 20.0, 18.0, 24.0)
                a["face"] = turn_to(a["face"], math.atan2(st[3], st[2]), 7.0, dt)
                self.pose(g, G_READY, 0.0)
                continue
            vx, vy = (puck[0] - nx) * od, puck[1]
            d = math.hypot(vx, vy)
            low = seg.get("k") == "shot" and seg.get("side") == opp(side)
            slowed = 1.0
            if vx < 1.5:                                    # behind the goal line: seal the post
                tx, ty = 1.0, max(-2.7, min(2.7, vy))
            else:
                bold = 0.8 * (t.get("ref", 0.5) - 0.5) + 0.7 * math.sin(7.0 * t.get("posn", 0.5) + 3.0 * t.get("lat", 0.5))      # some play deep, some challenge
                depth = max(2.4, min(5.6, 2.2 + 0.06 * d + 0.6 * t.get("posn", 0.5) + bold)) if d < 70 else 5.0
                ru = hk.rush
                if ru is not None and ru["side"] == opp(side) and ru["a"] > ru["d"] and d < 90.0:      # out to meet the rush, back in with it
                    depth = max(2.6, min(9.2 + bold, 1.4 + 0.17 * d))
                elif hk.mode != "loose" and hk.side == opp(side) and 38.0 < d < 66.0 and abs(vy) < 34.0:
                    depth = 6.6 + bold                       # a point shot: on top of the paint
                err = (1.0 - t.get("posn", 0.5)) * 0.7 * math.sin(self._pt_now * 0.9 + t.get("ref", 0.5) * 9.0)
                if hk.mode == "pass" and hk.side == opp(side) and hk.pass_ and hk.pass_.get("rcv") in self.pos and d < 60:
                    r = self.pos[hk.pass_["rcv"]]            # reads the pass and starts across
                    k = 0.05 + 0.24 * t.get("lat", 0.5)      # nobody beats a pass across the ice: he is late, and that is the point of it
                    if hk.fin is not None and hk.fin.get("goal"):
                        slowed = 0.45
                        k = 0.0                              # this one fools him
                    vx, vy = vx + ((r[0] - nx) * od - vx) * k, vy + (r[1] - vy) * k
                m = math.hypot(vx, vy) or 1.0
                tx, ty = vx / m * depth, vy / m * depth + err
                if 30.0 < d < 70.0 and hk.side == opp(side):     # a body in his eyes: he leans out to find the puck, one side and then the other
                    for q in hk.ice("home") + hk.ice("away"):
                        sq = self.pos.get(q)
                        if sq is None:
                            continue
                        k_ = (sq[0] - nx) * od
                        if depth + 1.5 < k_ < 17.0 and abs(sq[1] - vy * k_ / max(1.0, vx)) < 1.8:
                            ty += 1.3 * (1.0 if math.sin(self._pt_now * 2.4) > 0.0 else -1.0)
                            self.pose(g, MV.G_LOOK, 0.12)
                            break
            v = (9.0 + 9.0 * t.get("lat", 0.5)) * slowed
            if low and seg.get("result") == "GOAL":
                v *= 0.30                                    # beaten: he gets there late
            elif hk.fin is not None and hk.fin.get("goal") and hk.side == opp(side) and d < 60.0:
                v *= 0.55
            gx, gy = nx + tx * od, ty
            dx, dy = gx - st[0], gy - st[1]
            dd = math.hypot(dx, dy)
            step = min(dd, v * dt)
            if dd > 1e-6:
                st[0] += dx / dd * step
                st[1] += dy / dd * step
            st[2] = st[3] = 0.0
            a["face"] = turn_to(a["face"], math.atan2(puck[1] - st[1], puck[0] - st[0]), 6.0, dt)
            right_ = lambda x, y: -(x - st[0]) * math.sin(a["face"]) + (y - st[1]) * math.cos(a["face"])      # noqa: E731
            hand_ = -1.0 if t.get("hand") == "R" else 1.0
            if seg.get("cover") == side:
                self.pose(g, G_COVER if self._pt_now - seg.get("pt0", 0.0) < 2.4 else MV.G_SHOW, 0.2)
            elif low:
                if "_gp" not in seg:                          # how he makes this save
                    p1 = seg.get("p1") or puck
                    off = right_(p1[0], p1[1]) * hand_
                    x_ = zlib.crc32(f"{seg.get('car')}|{round(seg.get('g0', 0.0), 1)}".encode()) % 100
                    high = seg.get("lift", 1.0) > 1.3
                    seg["_gp"] = (MV.G_STACK if x_ < 6 and d < 25.0 else (MV.G_BLOCKER if off > 0.4 or x_ > 70 else G_GLOVE) if high else (MV.G_KICK if x_ > 62 else G_BUTTERFLY))
                    hk.later.append((self._pt_now + 0.75, g, MV.G_KNEE_UP, 0.35))
                self.pose(g, seg["_gp"], 0.7)
            elif vx < 1.5 and d < 45.0:
                self.pose(g, MV.G_POST_R if right_(st[0], puck[1] * 2.0 + st[1]) > 0.0 else MV.G_POST_L, 0.12)
            elif dd > 1.6 and d < 60:
                self.pose(g, MV.G_PUSH_R if right_(gx, gy) > 0.0 else MV.G_PUSH_L, 0.14)
            elif d < 16.0 and vx > 0:
                self.pose(g, G_BUTTERFLY, 0.12)
            else:
                self.pose(g, G_READY, 0.0)

    # ── whistles, celebrations, faceoffs
    def _step(self, pt, gc, dt, seg, puck_override=None):
        dead = seg["k"] in DEAD_KINDS
        self._pt_now = pt
        puck = self._puck(seg, pt)
        hk = self.hk
        if not dead:                                          # a shot in the air: everyone keeps playing
            if seg["k"] == "shot" and not seg.get("_s"):
                seg["_s"] = True
                self.fx.append(["shot", seg.get("car"), seg.get("ptype")])
                if seg.get("jit"):
                    self.fx.append(["knuckle", seg.get("car")])
                if seg.get("blocker") in self.pos:
                    self.pose(seg["blocker"], MV.SLIDE_BLOCK if seg.get("ptype") in ("slap", "one_timer", "snap") else MV.STAND_BLOCK, 0.8)
            if seg.get("redir") and pt >= seg["pt0"] + float(seg.get("bend") or 0.8) * (seg["pt1"] - seg["pt0"]) and not seg.get("_r"):
                seg["_r"] = True
                z = seg.get("tipper")
                self.fx.append(["defl", z or seg.get("car")])
                hk.st["deflect"] = hk.st.get("deflect", 0) + 1
                if z in self.pos:
                    self.pose(z, MV.TIP, 0.5)
            if seg["k"] == "shot" and pt >= seg["pt1"] - dt and not seg.get("_e"):
                seg["_e"] = True
                oc = seg.get("result")
                self.fx.append([{"SAVED": "save", "GOAL": "goal", "BLOCKED": "block"}.get(oc, "post" if seg.get("post") else "gstop" if seg.get("off") else "wide"), seg.get("car")])
            hk.gc = gc
            hk.puck = [puck[0], puck[1]]
            if seg["k"] == "shot":
                hk.owner, hk.mode, hk.pass_ = None, "loose", None
                hk.pv = [0.0, 0.0]
            if seg.get("draw"):                               # the ten men at the dots take it: nobody changes on the drop
                self.traffic(pt, gc, True)
                self._still(pt, dt, seg, gc, puck)
            else:
                hk.loose_info = {"to": seg.get("side")}
                hk.seg = {**(hk.seg or {}), "k": "shot", "side": seg.get("side"), "lift": seg.get("lift", 1.0)}
                hk.tick(pt, dt, live=False)
                self._goers(pt, dt)
            self.puck_now = puck
            return puck
        if seg.get("fight"):                                  # nobody changes and nobody sits down until it is over
            self.fight_now = seg["fight"]
            self._brawl(pt, dt, seg, gc, puck)
            self.puck_now = puck
            return puck
        self.fight_now = None
        self._sync(gc, seg, True)
        if seg.get("to_box"):
            self._box(seg["to_box"], seg.get("box_side") or "home", gc)
            if seg.get("rival_box"):
                self._box(seg["rival_box"], opp(seg.get("box_side") or "home"), gc)
        self.traffic(pt, gc, True)
        self._still(pt, dt, seg, gc, puck)
        self.puck_now = puck
        return puck

    def _still(self, pt: float, dt: float, seg: Dict[str, Any], gc: float, puck: Tuple[float, float]) -> None:
        ph, fo = seg.get("ph"), seg.get("fo")
        el = pt - seg["pt0"]
        for side in SIDES:
            ids = self.onice[side]
            spots: Dict[str, Tuple[float, float]] = {}
            v = 13.0
            if ph == "goal":
                sc = seg.get("scorer")
                sp = self.pos.get(sc) or [puck[0], puck[1], 0, 0]
                if side == seg.get("scorer_side"):
                    e = 1.0 if puck[0] > 0 else -1.0
                    kind = seg.get("celly")
                    if kind == "glass":
                        end = (e * 88.0, math.copysign(33.0, sp[1] or 1.0))
                    elif kind == "slide":
                        end = (e * 40.0, math.copysign(24.0, sp[1] or 1.0))
                    else:
                        end = (e * 66.0, math.copysign(30.0, sp[1] or 1.0))
                    for i, p in enumerate(ids):
                        if p == sc:
                            spots[p] = end
                        else:
                            a = i * 1.35
                            spots[p] = (sp[0] + 3.4 * math.cos(a), sp[1] + 3.4 * math.sin(a)) if el > 1.0 else (sp[0], sp[1])
                        self.pose(p, {"fist": MV.FIST_PUMP, "glass": MV.GLASS_JUMP if el > 1.6 else P_CELLY, "slide": MV.KNEE_SLIDE if el < 2.6 else P_CELLY}.get(kind, P_CELLY) if p == sc
                                  else (MV.HUG if el > 2.2 and math.hypot(self.pos[p][0] - sp[0], self.pos[p][1] - sp[1]) < 7.0 else P_CELLY) if p in self.pos else P_CELLY, 0.0 if p != sc and el < 1.0 else 0.3)
                    v = 20.0 if el < 3.0 else 12.0
                else:
                    for i, p in enumerate(ids):
                        s0 = self.pos.get(p) or [0, 0]
                        spots[p] = (s0[0] * 0.55, s0[1] * 0.8 + (i - 2) * 2.0) if el > 1.2 else (s0[0], s0[1])
                        if el > 0.5 and i % 2 == 0:
                            self.pose(p, MV.HEAD_DOWN, 0.2)
                    v = 7.0
            elif ph in ("shootout", "pshot"):
                self._solo(pt, dt, seg, side)
                continue
            elif fo is not None and (seg["k"] in ("faceoff", "hold") or el > (2.2 if seg.get("scrum") else 0.8)):
                per = seg.get("per")
                spots = self._faceoff_spots(side, gc + (0.05 if per else 0.0), tuple(fo), ids, period=per if per and (seg.get("warmup") or seg["k"] == "faceoff") else None)
                v = 17.0
            elif seg.get("scrum"):
                e = 1.0 if puck[0] > 0 else -1.0
                for i, p in enumerate(ids[:3]):
                    spots[p] = (puck[0] - e * (4.0 + 2.0 * i), puck[1] + (i - 1) * 4.0)
                    if el > 0.8:
                        self.pose(p, P_BATTLE, 0.2)
                v = 9.0
            for p in ids:
                st = self.pos.get(p)
                if st is None or p in self.waiting or p in self.boxed:
                    continue
                a = self.agent(p)
                if a["down"] > pt:
                    st[2] *= 0.9
                    st[3] *= 0.9
                    continue
                t = self.skills.get(p)
                q = spots.get(p)
                if q is None:                                  # glide to a stop
                    q = (st[0] + st[2] * 0.6, st[1] + st[3] * 0.6)
                far = math.hypot(q[0] - st[0], q[1] - st[1])
                steer(st, q[0], q[1], dt, max(v, 24.0 if far > 45.0 else v), t.get("a0", 18.0) * 0.8, t.get("turn", 20.0))
                spd = math.hypot(st[2], st[3])
                if fo is not None and far < 6.0:
                    want = math.atan2(fo[1] - st[1], fo[0] - st[0]) if far < 40 else a["face"]
                    if seg["k"] in ("faceoff", "hold"):
                        self.pose(p, P_FACEOFF, 0.0)
                else:
                    want = math.atan2(st[3], st[2]) if spd > 2.0 else math.atan2(puck[1] - st[1], puck[0] - st[0])
                a["face"] = turn_to(a["face"], want, 6.0, dt)
                if ph != "goal" and not (fo is not None and far < 6.0 and seg["k"] in ("faceoff", "hold")):
                    self.pose(p, P_STRIDE if spd > 11.0 else (MV.TIRED if spd < 3.0 and self.onice_for(p, gc) > 32.0 else P_GLIDE), 0.0)
        self.spread([p for s in SIDES for p in self.onice[s] if p in self.pos and p not in self.waiting and p not in self.boxed], None)
        self._goers(pt, dt)
        self._goalies(gc, puck, dt, seg)
        # the linesman waits until both centres are at the dot
        if seg["k"] == "faceoff" and pt >= seg["pt1"] - dt * 1.5 and seg.get("_ext", 0) < 48:
            ok = True
            for side in SIDES:
                for p, q in self._faceoff_spots(side, gc + (0.05 if seg.get("per") else 0.0), tuple(fo), self.onice[side], period=seg.get("per")).items():
                    st = self.pos.get(p)
                    if st is not None and p not in self.boxed and math.hypot(st[0] - q[0], st[1] - q[1]) > 4.5:
                        ok = False
            if not ok:
                seg["_ext"] = seg.get("_ext", 0) + 1
                self._stretch(seg, 0.25)

    def _stretch(self, seg: Dict[str, Any], d: float) -> None:
        on = False
        for s in reversed(self.flat):
            if s is seg:
                on = True
                break
        if not on:
            return
        i = next(j for j in range(len(self.flat) - 1, -1, -1) if self.flat[j] is seg)
        seg["d"] += d
        seg["pt1"] += d
        for s in self.flat[i + 1:]:
            s["pt0"] += d
            if s["pt1"] < 1e17:
                s["pt1"] += d

    def _solo(self, pt: float, dt: float, seg: Dict[str, Any], side: str) -> None:
        """Shootout: each shooter has his own way in, read from his hands and his shot."""
        r = seg.get("so") or {}
        p = r.get("shooter_id") or seg.get("carry_by")
        if not p or p not in self.pos or self.loop.book.side.get(p) != side:
            return
        t, st, a = self.skills.get(p), self.pos[p], self.agent(p)
        d = self.dir(side, seg["g0"]) if seg.get("ph") == "pshot" else self.dir(side, 0.0, 5)
        if seg.get("carry_by"):
            k = max(0.0, min(1.0, (pt - seg["pt0"]) / max(0.1, seg["d"])))
            move = seg.setdefault("_mv", "deke" if t.get("dek", 0.5) > t.get("sac", 0.5) else "shoot")
            arc = t.get("habit_v", 1.0) * (15.0 if move == "deke" else 8.0)
            u = -4.0 + 84.0 * (k ** 1.15 if move == "shoot" else k ** 1.35 * (1.0 - 0.0 * k))
            v = arc * math.sin(math.pi * k) + (4.5 * math.sin(16.0 * k) * max(0.0, k - 0.45) * 2 if move == "deke" else 0.0)
            if move == "shoot":
                u = min(u, 70.0 + 6.0 * t.get("dek", 0.5))
            nx, ny = u * d, v * d
            st[2], st[3] = (nx - st[0]) / dt * 0.5, (ny - st[1]) / dt * 0.5
            st[0], st[1] = nx, ny
            a["face"] = turn_to(a["face"], math.atan2(st[3], st[2]) if math.hypot(st[2], st[3]) > 1 else (0.0 if d > 0 else math.pi), 8.0, dt)
            w = math.sin(pt * 9.0) * (0.8 + 1.6 * t.get("dek", 0.5))
            q = (st[0] + 3.0 * math.cos(a["face"]) - w * math.sin(a["face"]), st[1] + 3.0 * math.sin(a["face"]) + w * math.cos(a["face"]))
            seg["_pk"] = q
            seg["p1"] = q
            i = next((j for j in range(len(self.flat) - 1) if self.flat[j] is seg), None)
            if i is not None and self.flat[i + 1].get("shot_dead"):
                self.flat[i + 1]["p0"] = q
            self.pose(p, P_STRIDE if k < 0.7 else P_GLIDE, 0.0)
        else:
            if seg.get("shot_dead") and not seg.get("_s"):
                seg["_s"] = True
                self.fx.append(["shot", p, "wrist"])
                self.pose(p, P_SHOOT, 0.5)
            elif not seg.get("shot_dead") and not seg.get("_e") and r:
                seg["_e"] = True
                self.fx.append(["goal" if r.get("goal") else "save", p])
                self.pose(p, P_CELLY if r.get("goal") else P_GLIDE, 1.8)
            steer(st, st[0] + st[2], st[1] + st[3] + 8.0, dt, 14.0, 10.0, 16.0)

    # ── frames
    def frame_at(self, pt: float) -> Optional[Dict[str, Any]]:
        seg = self._seg_for_pt(pt)
        if seg is None:
            return None
        self.fx, self._snow = [], []
        n = int(round(FRAME / TICK))
        for i in range(1, n + 1):
            pp = pt - FRAME + i * TICK
            sg = self._seg_for_pt(pp) or seg
            if sg["k"] == "live" and not sg.get("done"):
                self._live_substep(sg, pp)
                self._goers(pp, TICK)
                continue
            gg = self.gc_at(pp) if sg["k"] == "live" else (sg["g0"] if sg["k"] in DEAD_KINDS else sg["g0"] + max(0.0, min(sg["g1"] - sg["g0"], pp - sg["pt0"])))
            self._cur_seg = sg
            self._emit_seg_events(sg)
            self._step(pp, gg, TICK, sg)
        seg = self._seg_for_pt(pt) or seg
        self._cur_seg = seg
        live = seg["k"] == "live"
        hk = self.hk
        if live:
            gc = self.gc_at(pt) if seg.get("done") else (hk.gc if hk.seg is seg else seg["g0"])
            puck, c = tuple(hk.puck), (hk.owner if hk.mode == "carry" else None)
            side = hk.side if hk.mode in ("carry", "pass") else None
            pz = hk.pz
        else:
            gc = seg["g0"] if seg["k"] in DEAD_KINDS else seg["g0"] + max(0.0, min(seg["g1"] - seg["g0"], pt - seg["pt0"]))
            puck, c, side = seg.get("_pk") or self._puck(seg, pt), seg.get("carry_by"), seg.get("side")
            pz = self._puck_z(seg, pt)
        if seg.get("why") is not None and seg["k"] in DEAD_KINDS:
            self.last_whistle = seg["why"]
        players, lv, bx = [], [], []

        def row(pid: str) -> None:
            st, a = self.pos.get(pid), self.agent(pid)
            if st is not None:
                players.append([pid, round(st[0], 1), round(st[1], 1), int(math.degrees(a["face"])) % 360, a["pose"]])

        for s in SIDES:
            for pid in self.onice[s]:
                if pid not in self.waiting and pid not in self.boxed:
                    row(pid)
            if self.goalie_on.get(s):
                row(self.goalie_on[s])
        shown = {r[0] for r in players}
        for pid in list(self.leaving):
            if pid not in shown:
                row(pid)
                lv.append(pid)
        for pid, b in self.boxed.items():
            if b.get("walk") and pid in self.pos:
                row(pid)
                lv.append(pid)
            else:
                bx.append([pid, BOX_SEAT[b["side"]][0] + len(bx) * 2.5, BOX_SEAT[b["side"]][1]])
        hx = puck[0] * self.dir("home", gc)
        f: Dict[str, Any] = {"t": round(pt, 2), "pt": round(pt, 2), "gc": round(gc, 2), "ph": seg.get("ph") or "play", "pk": [round(puck[0], 1), round(puck[1], 1)],
                             "c": c, "pos": side if side in SIDES else None, "p": players, "z": "h" if hx < -BLUE else ("a" if hx > BLUE else "n"), "mp": self._mp_code(gc)}
        if lv:
            f["lv"] = lv
        ft = seg.get("fight")
        if ft and ft.get("pairs"):
            f["ft"] = [[round(q["c"][0], 1), round(q["c"][1], 1), int(pt - seg["pt0"] >= q["end"] - 1.0)] for q in ft["pairs"] if pt - seg["pt0"] >= q["t"]]
        if self._snow:
            f["sp"] = list(self._snow)
        if pz and pz > 0.3:
            f["pz"] = round(pz, 1)
        if seg["k"] == "shot":
            f["pp"] = seg.get("ptype")
        hk_ = getattr(self, "hk", None)
        if live and hk_ is not None and hk_.arm:
            f["dp"] = hk_.arm
        sk = {s: len(self.onice[s]) - sum(1 for p in self.onice[s] if p in self.boxed) for s in SIDES}
        if hk_ is not None and f["mp"] != "EV" and sk["home"] != sk["away"] and max(sk.values()) < 6:
            up = "home" if sk["home"] > sk["away"] else "away"
            shape = str((hk_.team.get(up) or {}).get("tac", {}).get("pp_shape") or "131")
            f["sh"] = {up: "PP " + ("5 on 3" if sk[opp(up)] == 3 and sk[up] == 5 else {"131": "1-3-1", "umbrella": "Umbrella", "overload": "Overload"}.get(shape, "") if sk[up] == 5 else ""),
                       opp(up): "PK " + ("Triangle" if sk[opp(up)] == 3 else "Diamond" if shape == "umbrella" else "Box")}
        elif hk_ is not None and f["mp"] == "EV":          # how each side plays, in two or three words
            f["sh"] = {s: {"aggressive": "Shoots on sight", "passive": "Picks its shots"}.get(str((hk_.team.get(s) or {}).get("tac", {}).get("shot_selection")), "")
                       or {"aggressive": "Sends two in", "passive": "Sits back"}.get(str((hk_.team.get(s) or {}).get("tac", {}).get("forecheck")), "")
                       or {"aggressive": "Long passes out", "passive": "Off the boards"}.get(str((hk_.team.get(s) or {}).get("tac", {}).get("breakout")), "") for s in SIDES}
        if live and hk_ is not None and hk_.flag:
            f["dl"] = [hk_.flag["k"], hk_.flag["s"]]
        if bx:
            f["bx"] = bx
        if self.fx:
            f["fx"] = list(self.fx)
        if seg.get("fo_drop") and not seg.get("_fo"):
            seg["_fo"] = True
            f["fo"] = seg["fo_drop"]
        if seg["k"] in DEAD_KINDS and seg.get("why") and not seg.get("_wh"):
            seg["_wh"] = True
            f["wh"] = seg["why"][0]
        self.last_frame = f
        if pt - self._pos_t >= 0.45:
            if live and self._pos_t >= 0 and side in SIDES and hx and self.rel(side, gc, *puck)[0] > BLUE:
                self.zone_t[side] += pt - self._pos_t
                self.skills.fade(pt - self._pos_t)
                if hasattr(self.loop.momentum, "zone_time"):
                    self.loop.momentum.zone_time(side, gc, pt - self._pos_t)
            self._pos_t = pt
            try:
                self._presence(gc)
            except Exception:
                logger.debug("presence accounting failed", exc_info=True)
        self.gc_last = gc
        return f

    def jump_to_horn(self, gc: float) -> bool:
        """The rest of this period was not animated. Pick the picture up at its horn: what follows (the intermission, the
        next draw) is planned from the period-end anchor exactly as if the period had been skated."""
        self._ensure(gc)
        ai = next((i for i, r in enumerate(self._anchors) if r.get("type") == "period_end" and abs(float(r["t"]) - gc) < 1e-6), None)
        if ai is None or not self.flat:
            return False
        sg = self.flat[-1]
        pt = max(float(self.t_last or 0.0), float(sg["pt0"]))
        if sg["k"] == "live" and not sg.get("done"):
            sg["done"], sg["pt1"] = True, pt
            sg["g1"] = min(gc, float(self.hk.gc) if self.play is not None and self.hk.seg is sg else float(sg["g0"]))
        else:
            pt = float(sg["pt1"])
        g0 = min(gc, float(sg["g1"]))
        if gc - g0 > 1e-6:
            s = _seg("hold", g0, gc, (0.0, 0.0), (0.0, 0.0), side=None, car=None)
            s["pt0"], s["pt1"] = pt, pt + (gc - g0)
            self.flat.append(s)
            self.flat_g.append(g0)
            pt = s["pt1"]
        self.plans.append({"ai": ai - 1, "A": None, "B": self._anchors[ai].get("key"), "segs": [self.flat[-1]],
                           "end": {"g": gc, "puck": (0.0, 0.0), "side": None, "car": None, "_live": False}})
        self.t_last, self.gc_last, self.play = round(math.floor(pt / FRAME) * FRAME, 2), float(gc), None
        self.pos, self.leaving, self.boxed = {}, {}, {}
        self.onice, self.goalie_on = {"home": [], "away": []}, {"home": None, "away": None}
        self._emitted_ev |= {id(s) for s in self.flat}
        self._events, self._hints, self.fx = [], [], []
        return True

    def generate_to(self, gc_end: float, *, skip: bool = False) -> Dict[str, Any]:
        if skip:
            return super().generate_to(gc_end, skip=True)
        self._ensure(gc_end)
        n = 0 if self.t_last is None else int(round(self.t_last / FRAME)) + 1
        frames: List[Dict[str, Any]] = []
        int_per = self.loop._int_period if self.loop.intermission else None
        if int_per is None and hasattr(self.loop, "_pending_intermission_t"):
            pend = self.loop._pending_intermission_t()
            if pend is not None and pend <= gc_end + 1e-9:
                int_per = self.loop.clock_at(max(0.0, pend - 1e-6))[0]
        guard = 0
        wait = self.loop.hold_t() if hasattr(self.loop, "hold_t") else None
        while guard < 330.0:
            guard += 1
            pt = round(n * FRAME, 2)
            seg = self._seg_for_pt(pt)
            if seg is None:
                break
            if seg["k"] in DEAD_KINDS and not seg.get("_w") and hasattr(self.loop, "hold_t"):
                seg["_w"] = True
                wait = self.loop.hold_t()     # the shot may have come sooner than it was booked
            if wait is not None and seg["k"] in DEAD_KINDS and seg["g0"] >= wait - 1e-6 and (
                    seg.get("so") or seg.get("ph") not in ("goal", "shootout") and not seg.get("to_bench")):
                break                     # the user has something to decide first
            if seg["k"] == "live" and not seg.get("done"):
                gnow = self.hk.gc if self.play is not None and self.hk.seg is seg else seg["g0"]
                t_next = float(seg["B"]["t"]) if seg.get("B") else 1e18
                if gnow + FRAME > gc_end + 1e-9 and t_next > gc_end + 1e-9:
                    break
                gc = gnow
            else:
                gc = seg["g0"] if seg["k"] in DEAD_KINDS else seg["g0"] + max(0.0, min(seg["g1"] - seg["g0"], pt - seg["pt0"]))
            if seg["k"] not in DEAD_KINDS and seg["k"] != "live" and gc > gc_end + 1e-9:
                if (seg["g0"] <= gc_end + 1e-9 or self.gc_last >= gc_end - 1.0) and self.gc_last < gc_end - 1e-9 and any(
                        r.get("type") in ("period_end", "final") and abs(float(r["t"]) - gc_end) < 1e-6 for r in self._anchors):
                    self.gc_last = float(gc_end)
                break
            if seg["k"] in DEAD_KINDS and seg["g0"] > gc_end + 1e-9:
                break
            if seg.get("term") and pt - seg["pt0"] > TERMINAL_PT:
                break
            if int_per is not None and seg.get("per") is not None and int(seg["per"]) > int(int_per) and seg.get("ph") != "intermission":
                break
            if seg["pt1"] <= pt and seg is self.flat[-1] and not seg.get("term"):
                self._ensure(seg["g1"] + 0.5)
                if self.flat[-1] is seg:
                    break
                continue
            try:
                f = self.frame_at(pt)
            except Exception:
                logger.warning("live hockey frame failed at pt=%.1f", pt, exc_info=True)
                f = dict(self.last_frame, t=pt, pt=pt) if self.last_frame else None
                self.errors = getattr(self, "errors", 0) + 1
            if f is not None:
                frames.append(f)
            self.t_last = pt
            n += 1
        a = frames[0]["pt"] if frames else (self.t_last or 0.0)
        b = frames[-1]["pt"] if frames else a
        return {"from_t": a, "to_t": b, "from_pt": a, "to_pt": b, "step": FRAME, "frames": frames, "authority": "model_estimated", "skipped": False,
                "clock": "frames carry pt (presentation, contiguous) and gc (game clock, frozen in stoppages)"}
