"""The play library, as data. Spots are (u, v): u runs toward the net being attacked (own net -89, theirs +89) and
+v is the strong side (the side the puck is on). Each play has phases; players take the nearest spot of their kind."""
from __future__ import annotations

import itertools
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

Spots = List[Tuple[float, float]]

# F: three forwards, D: two defencemen. The carrier takes one spot out of play.
OZ_PLAYS: Dict[str, List[Dict[str, Spots]]] = {
    "cycle": [{"F": [(80, 34), (86, 19), (79, -3)], "D": [(33, 24), (31, -10)]},
              {"F": [(64, 36), (82, 31), (80, 2)], "D": [(31, 14), (34, -20)]},
              {"F": [(84, 24), (68, 33), (72, -8)], "D": [(34, 26), (31, -8)]}],
    "low_to_high": [{"F": [(84, 28), (80, 2), (64, -10)], "D": [(31, 24), (31, -6)]},
                    {"F": [(74, 24), (82, 3), (78, -5)], "D": [(33, 14), (36, -24)]}],
    "behind_net": [{"F": [(95, 5), (79, 12), (77, -11)], "D": [(38, 22), (44, -20)]},
                   {"F": [(95, -5), (80, -10), (74, 9)], "D": [(36, 12), (40, -24)]}],
    "overload": [{"F": [(82, 33), (64, 27), (79, 1)], "D": [(32, 22), (46, -22)]},
                 {"F": [(72, 35), (84, 18), (70, 2)], "D": [(34, 20), (58, -24)]}],
    "d_activation": [{"F": [(82, 32), (80, -1), (44, 6)], "D": [(32, 20), (62, -26)]},
                     {"F": [(66, 34), (81, 3), (38, -10)], "D": [(33, 22), (78, -20)]}],
    "cross_seam": [{"F": [(70, 32), (72, -27), (81, 1)], "D": [(33, 12), (33, -14)]},
                   {"F": [(62, 30), (78, -20), (76, 3)], "D": [(34, 18), (40, -22)]}],
    "net_drive": [{"F": [(76, 34), (81, 3), (80, -6)], "D": [(33, 24), (33, -8)]}],
}
# which plays lead to which chance (used to pick the set-up before a shot)
FOR_CHANCE: Dict[str, Dict[str, float]] = {
    "point": {"low_to_high": 3.0, "net_drive": 1.5, "cycle": 0.6}, "slot": {"cross_seam": 2.0, "behind_net": 1.6, "overload": 1.4, "cycle": 1.0},
    "high_danger": {"behind_net": 2.0, "net_drive": 1.6, "cross_seam": 1.4, "d_activation": 1.0},
    "perimeter": {"cycle": 1.4, "overload": 1.4, "cross_seam": 1.0, "d_activation": 0.8},
}
# breakouts, in steps of about a second and a half: nobody waits on a spot, they swing low, show, then go up ice.
# "D" partner, "C" centre, "S" strong-side wing, "W" weak-side wing.
BREAKOUTS: Dict[str, List[Dict[str, Tuple[float, float]]]] = {
    "up": [{"D": (-86, -14), "C": (-70, -4), "S": (-62, 37), "W": (-48, -22)}, {"D": (-80, -8), "C": (-58, 14), "S": (-50, 38), "W": (-30, -8)}, {"D": (-66, -6), "C": (-34, 20), "S": (-28, 36), "W": (-8, 2)}],
    "over": [{"D": (-84, -28), "C": (-74, 6), "S": (-54, 34), "W": (-64, -37)}, {"D": (-76, -32), "C": (-60, -14), "S": (-34, 24), "W": (-50, -37)}, {"D": (-60, -26), "C": (-34, -14), "S": (-12, 16), "W": (-24, -35)}],
    "wheel": [{"D": (-82, 2), "C": (-66, -8), "S": (-46, 36), "W": (-44, -24)}, {"D": (-78, 0), "C": (-50, 4), "S": (-24, 34), "W": (-24, -20)}, {"D": (-62, 0), "C": (-26, 6), "S": (-2, 32), "W": (-4, -22)}],
    "reverse": [{"D": (-91, 22), "C": (-74, 14), "S": (-62, 37), "W": (-50, -20)}, {"D": (-82, 26), "C": (-60, 20), "S": (-44, 36), "W": (-26, -6)}, {"D": (-66, 20), "C": (-34, 16), "S": (-20, 35), "W": (-4, -10)}],
    "stretch": [{"D": (-84, -18), "C": (-66, 0), "S": (-52, 36), "W": (-20, -26)}, {"D": (-78, -14), "C": (-48, 8), "S": (-34, 36), "W": (10, -14)}, {"D": (-62, -8), "C": (-24, 4), "S": (-8, 34), "W": (20, 10)}],
    "middle": [{"D": (-82, -18), "C": (-76, -2), "S": (-58, 36), "W": (-46, -30)}, {"D": (-76, -14), "C": (-56, 0), "S": (-40, 35), "W": (-28, -28)}, {"D": (-60, -10), "C": (-28, 2), "S": (-14, 32), "W": (-6, -28)}],
}
# what each way of coming out leans on
BREAKOUT_SYSTEM: Dict[str, Dict[str, float]] = {
    "passive": {"up": 3.0, "reverse": 1.2, "over": 0.5, "wheel": 0.3, "stretch": 0.2, "middle": 0.3},       # off the wall, nothing through the middle
    "balanced": {"up": 1.0, "over": 1.5, "middle": 1.6, "reverse": 0.9, "wheel": 0.7, "stretch": 0.4},       # short passes, five men together
    "aggressive": {"stretch": 2.2, "wheel": 1.4, "middle": 1.0, "up": 0.7, "over": 0.6, "reverse": 0.4},     # long and fast behind their forecheck
}
PP_SHAPES: Dict[str, List[Spots]] = {
    "131": [[(35, 0), (62, 30), (62, -30), (66, 0), (82, 3)], [(36, 6), (70, 32), (58, -27), (70, -4), (83, 0)]],
    "umbrella": [[(33, 0), (48, 27), (48, -27), (80, 6), (78, -6)], [(34, -4), (54, 30), (44, -24), (82, 2), (70, -8)]],
    "overload": [[(35, 10), (64, 34), (88, 20), (79, 0), (54, -14)], [(36, 4), (70, 33), (82, 14), (76, -6), (50, -20)]],
    "5v3": [[(37, 14), (37, -14), (72, 27), (72, -27), (81, 0)]],
    "4v3": [[(38, 0), (62, 28), (62, -28), (81, 2)]],
    "4": [[(36, 14), (36, -14), (72, 24), (80, -4)]],
    "3": [[(72, 26), (58, -22), (38, 4)], [(84, 18), (66, -14), (44, -16)]],
}
PK_SHAPES: Dict[str, Spots] = {"box": [(-59, 11), (-59, -11), (-79, 8), (-79, -8)], "diamond": [(-50, 2), (-66, 13), (-66, -13), (-81, 0)],
                               "tri": [(-61, 0), (-79, 8), (-79, -8)]}
# forecheck shapes in the attacking zone: spots behind the first man on the puck
FORECHECK: Dict[str, Dict[str, Spots]] = {
    "aggressive": {"F": [(74, 28), (52, 2)], "D": [(30, 26), (20, -10)]},     # 2-1-2: two men in, the strong point pinches
    "balanced": {"F": [(62, 20), (50, -8)], "D": [(22, 16), (18, -13)]},      # 1-2-2
    "passive": {"F": [(22, 22), (22, -16)], "D": [(-4, 14), (-8, -14)]},       # everyone back, trap in the middle
}


# ───────────────────────────────────────────── the playbook: 400 drawn plays, run by whoever finds himself in the picture
_LIB: Any = None
FWD, DEF = ("LW", "C", "RW"), ("LD", "RD")
FWD_A, DEF_A = ("F1", "F2", "F3"), ("D1", "D2")


class Drawn:
    """One play, turned round so that the team it belongs to attacks +u. ``us`` runs it, ``them`` is how the other side was drawn."""
    __slots__ = ("id", "name", "cat", "group", "fc", "us", "them", "puck", "car", "ev", "n", "with_puck", "goal", "end")

    def __init__(self, p: Dict[str, Any]) -> None:
        f = lambda t: [(x - 100.0, y - 42.5) for x, y in t]  # noqa: E731
        self.id, self.name, self.cat, self.group, self.fc = p["id"], p["name"], p["category"], p["group"], p.get("forecheck")
        self.us, self.them = {k: f(t) for k, t in p["home"].items()}, {k: f(t) for k, t in p["away"].items()}
        self.puck, self.car, self.n, self.goal = f(p["puck"]), p["carrier"], len(p["puck"]), p.get("goal_time")
        self.with_puck = p["carrier"][0] in p["home"] if p["carrier"][0] else next((c for c in p["carrier"] if c), "") in p["home"]
        self.ev = []
        for e in sorted(p["events"], key=lambda e: e["t"]):
            e = dict(e, f=min(self.n - 1, int(round(e["t"] * 10))))
            to = e.get("to")
            if isinstance(to, list):
                e["at"], e["to"] = (to[0] - 100.0, to[1] - 42.5), None
            e["via"] = f(e.get("via") or [])
            self.ev.append(e)
        self.end = next((e["f"] for e in self.ev if e["type"] == "steal" or e.get("stopped_by")), self.n - 1)      # where the puck changes hands


def playbook() -> Dict[str, List[Drawn]]:
    """The drawn plays, read once. An empty book just means everybody plays by feel."""
    global _LIB
    if _LIB is None:
        try:
            try:
                from services.play_library import PlayLibrary
            except ImportError:  # pragma: no cover - run from the services folder
                from play_library import PlayLibrary
            ds = [Drawn(p) for p in PlayLibrary(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plays.json")).plays]
        except (OSError, ValueError, KeyError):
            logging.getLogger(__name__).exception("the playbook could not be read")
            ds = []
        _LIB = {"bo": [d for d in ds if d.cat == "breakout"], "nz": [d for d in ds if d.cat == "neutral_zone" and d.with_puck],
                "oz": [d for d in ds if d.cat == "oz_trick"], "df": [d for d in ds if d.cat == "defense" or d.cat == "neutral_zone" and not d.with_puck]}
    return _LIB


def _at(track: List[Tuple[float, float]], f: float, m: float) -> Tuple[float, float]:
    i = max(0, min(len(track) - 1, int(f)))
    j, k = min(i + 1, len(track) - 1), max(0.0, min(1.0, f - i))
    a, b = track[i], track[j]
    return a[0] + (b[0] - a[0]) * k, (a[1] + (b[1] - a[1]) * k) * m


class Runner:
    """Picks the play that looks like what is on the ice and keeps five men in it.

    The team with the puck reads where the other five stand before it chooses. A pass in the play is only made when the
    lane is really there, otherwise the man waits a beat, looks for another play from where they are now, or just plays on.
    The team without it does the same with its own half of the book and stays in step with what the puck really does. Skill
    decides every pass, steal and block, exactly as in the rest of the game: a drawn play is a plan, not a result."""

    def __init__(self, hk: Any) -> None:
        self.hk = hk
        self.on: Dict[str, Optional[Dict[str, Any]]] = {"home": None, "away": None}
        self.next_look = {"home": 0.0, "away": 0.0}
        self.last: List[str] = []                              # what has been run lately, by anybody
        self.seen: Dict[Tuple[str, str], int] = {}             # how often a side has shown a play tonight
        self.st = {"off": 0, "df": 0, "pass": 0, "wait": 0, "audible": 0, "broken": 0, "done": 0, "turned": 0, "final": 0}
        self.names: Dict[str, int] = {}
        self._own: Optional[Tuple[Optional[str], List[Drawn]]] = None      # the plays the user drew himself

    def own(self, T: str) -> List[Drawn]:
        """The user's own pages (services/own_plays.py), for his side only."""
        if self._own is None:
            self._own = (None, [])
            try:
                try:
                    from services.own_plays import for_live
                except ImportError:  # pragma: no cover - run from the services folder
                    from own_plays import for_live
                loop = self.hk.mt.loop
                side, ps = for_live(getattr(loop, "session", None), {"home": loop.lg.home_id, "away": loop.lg.away_id})
                self._own = (side, [Drawn(p) for p in ps])
            except Exception:
                logging.getLogger(__name__).warning("own plays failed", exc_info=True)
        return self._own[1] if self._own[0] == T else []

    def tell(self, d: Drawn, final: Optional[Dict[str, Any]]) -> None:
        """Count it for the playbook page, unless this is only a rehearsal of the game."""
        loop = self.hk.mt.loop
        if getattr(loop, "silent", False):
            return
        try:
            from services.own_plays import ran

            ran(loop.session, d.id, bool(final and final["goal"]))
        except Exception:
            logging.getLogger(__name__).debug("own play not counted", exc_info=True)

    # ── choosing
    def men(self, T: str) -> Tuple[List[str], List[str]]:
        hk = self.hk
        ids = [p for p in hk.ice(T) if p not in hk.mt.heading]
        return [p for p in ids if not hk.isd(p)], [p for p in ids if hk.isd(p)]

    def cast(self, tracks: Dict[str, Any], F: Tuple[str, ...], D: Tuple[str, ...], fw: List[str], df: List[str], f: int, m: float, at: Dict[str, Tuple[float, float]],
             fixed: Dict[str, str]) -> Tuple[float, Dict[str, str]]:
        """Who plays which part: the men closest to where the parts start, forwards as forwards and defencemen as defencemen."""
        cost, out = 0.0, {}
        for roles, men in ((F, fw), (D, df)):
            best = None
            pts = [_at(tracks[r], f, m) for r in roles]
            for perm in itertools.permutations(men, len(roles)):
                if any(fixed.get(r) not in (None, p) for r, p in zip(roles, perm)) or any(p in fixed.values() and fixed.get(r) != p for r, p in zip(roles, perm)):
                    continue
                c = 0.0
                for (a, b), p in zip(pts, perm):
                    d = math.hypot(at[p][0] - a, at[p][1] - b)
                    c += d + (0.12 * max(0.0, d - 18.0) ** 1.5)
                if best is None or c < best[0]:
                    best = (c, perm)
            if best is None:
                return 1e9, {}
            cost += best[0]
            out.update(zip(roles, best[1]))
        return cost, out

    def ready(self, T: str) -> bool:
        hk = self.hk
        a, b = self.men(T), self.men("away" if T == "home" else "home")
        return len(a[0]) == 3 and len(a[1]) == 2 and len(b[0]) == 3 and len(b[1]) == 2 and hk.battle is None

    def choose(self, T: str, kind: str, own: Optional[str], final: Optional[Dict[str, Any]] = None) -> bool:
        """Look at the picture on the ice and find the page it belongs to."""
        hk = self.hk
        if not self.ready(T):
            return False
        O = "away" if T == "home" else "home"
        fw, df = self.men(T)
        ofw, odf = self.men(O)
        pos = hk.mt.pos
        me = {p: hk.rel(T, *pos[p][:2]) for p in fw + df}
        him = {p: hk.rel(T, *pos[p][:2]) for p in ofw + odf}
        pu, pv = hk.rel(T, *hk.puck)
        rough = []
        mine = self.own(T) if kind == "oz" else []
        for d in mine + playbook()[kind]:
            seen = self.seen.get((T, d.id), 0)
            if d.id in self.last[-10:] or d in mine and seen >= 6:
                continue
            for m in (1.0, -1.0):
                best = None
                for f in range(0, int(d.n * (0.62 if kind != "df" else 0.55)), 3):
                    c = d.car[f]
                    if c is None or (c in d.us) != (kind != "df"):
                        continue
                    if own is not None and (c in DEF or c in DEF_A) != hk.isd(own) or c == "G":
                        continue
                    if kind == "df" and f > d.end - 14:
                        continue                               # too late in it to be worth joining
                    if kind != "df" and not any(e["f"] >= f and e["type"] in ("pass", "chip") for e in d.ev):
                        continue
                    if final is not None:                      # the shot in the play has to fall when the shot on the sheet does
                        sh = next((e for e in d.ev if e["type"] == "shot"), None)
                        if sh is None or not final["lo"] - 0.3 <= (sh["f"] - f) / 10.0 <= final["hi"] - 0.8:
                            continue
                    a, b = _at(d.puck, f, m)
                    q = math.hypot(a - pu, b - pv)
                    if q < 15.0 and (best is None or q < best[0]):
                        best = (q, d, m, f, seen)
                if best is not None:
                    rough.append(best)
        rough.sort(key=lambda z: z[0] - (15.0 if z[1] in mine else 0.0))
        good = []
        iq = hk.sk(own).get("iq", 0.5) if own else 0.6
        for q, d, m, f, seen in rough[:26]:
            fixed = {}
            c = d.car[f]
            if kind != "df":
                fixed[c] = own
                if final is not None:
                    fx = self.sheet(d, f, own, final)
                    if fx is None:
                        continue
                    fixed.update(fx)
            c1, parts = self.cast(d.us, FWD, DEF, fw, df, f, m, me, fixed)
            if c1 > 1e8:
                continue
            c2, foes = self.cast(d.them, FWD_A, DEF_A, ofw, odf, f, m, him, {c: own} if kind == "df" and own else {})
            if c2 > 1e8:
                continue
            # what the other side is doing counts for as much as he can read of it
            tot = 1.4 * q + c1 / 5.0 + c2 / 5.0 * (0.35 + 0.6 * iq) + 2.5 * seen
            if d in mine:                                      # they practised this one: they look for it
                tot = tot * 0.7 - 8.0
            good.append((tot, d, m, f, parts, foes, c1 / 5.0))
        lim = {"bo": 30.0, "nz": 30.0, "oz": 32.0, "df": 30.0}[kind] + (6.0 if final is not None else 0.0)
        good = [g for g in good if g[0] < lim and g[6] < 19.0]
        if not good:
            return False
        good.sort(key=lambda g: g[0])
        good = good[:6]
        w = [math.exp((good[0][0] - g[0]) / 3.0) for g in good]
        _t, d, m, f, parts, foes, _c = hk.rng.choices(good, weights=w, k=1)[0]
        self.on[T] = {"d": d, "m": m, "f": float(f), "f0": f, "parts": parts, "who": {p: r for r, p in parts.items()}, "foes": foes, "kind": kind, "t": hk.pt, "late": 0.0,
                      "i": next((i for i, e in enumerate(d.ev) if e["f"] >= f), len(d.ev)), "off": kind != "df", "final": final is not None, "lost": 0.0}
        self.last = (self.last + [d.id])[-24:]
        self.seen[(T, d.id)] = self.seen.get((T, d.id), 0) + 1
        self.st["off" if kind != "df" else "df"] += 1
        self.st["final"] += final is not None
        self.names[d.id] = self.names.get(d.id, 0) + 1
        if d in mine:
            self.tell(d, final)
        if kind != "df" and own:
            hk.mt.fx.append(["play", own, ("\u2605 " if d in mine else "") + d.name])             # the page shows what they are running
        return True

    def sheet(self, d: Drawn, f: int, own: str, final: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """The parts that are already taken: whoever the game sheet has shooting it, and the men it credits with the assists."""
        touch = [e["by"] for e in d.ev if e["f"] >= f and e["type"] == "pass" and not e["via"]]
        sh = next(e for e in d.ev if e["type"] == "shot")
        if any(e["type"] == "chip" for e in d.ev if e["f"] >= f):
            return None
        want = list(final["ast"])                              # first assist first
        out = {sh["by"]: final["S"]}
        for k, p in enumerate(want):
            if k == 1 and (p in self.hk.trail or p == own):
                continue                                       # he has already had his touch
            if k >= len(touch) or out.get(touch[-1 - k], p) != p:
                return None
            out[touch[-1 - k]] = p
        if final["goal"] and not want:
            return None                                        # nobody set it up, so it does not come off a passing play
        if out.get(d.car[f], own) != own or own in out.values() and out.get(d.car[f]) != own:
            return None
        return out

    # ── running
    def stop(self, T: str, why: str) -> None:
        P = self.on.get(T)
        if P is None:
            return
        self.on[T] = None
        self.st["done" if why == "done" else "turned" if why == "turned" else "broken"] += 1
        self.next_look[T] = self.hk.pt + (0.2 if why == "done" else 0.5)

    def step(self, dt: float) -> None:
        """Every fifth of a second: is the play still what is happening?"""
        hk = self.hk
        side = hk.side if hk.mode in ("carry", "pass") else None
        for T in ("home", "away"):
            P = self.on[T]
            if P is None:
                continue
            O = "away" if T == "home" else "home"
            ids = hk.ice(T)
            if hk.battle is not None:
                self.stop(T, "battle")
                continue
            if any(p not in ids or p in hk.mt.heading for p in P["parts"].values()) or not self.ready(T):
                self.stop(T, "change")
                continue
            if hk.arm is not None or hk.flag is not None:
                self.stop(T, "whistle")
                continue
            d = P["d"]
            if P["off"]:
                loose = side is None and hk.loose_info.get("play") == d.id
                if side == O or side is None and not loose:
                    P["lost"] += dt
                    if side == O or P["lost"] > 0.5:
                        self.stop(T, "lost")
                    continue
                P["lost"] = 0.0
                # the picture moves on with the puck: it waits for a man who is behind his spot, and never runs past the next pass
                own = hk.owner
                nxt = d.ev[P["i"]]["f"] if P["i"] < len(d.ev) else d.n - 1
                go = 10.0 * dt
                if own in P["who"]:
                    a, b = _at(d.us[P["who"][own]], P["f"], P["m"])
                    u, v = hk.rel(T, *hk.mt.pos[own][:2])
                    gap = math.hypot(a - u, b - v)
                    go *= 0.35 if gap > 14.0 else 0.7 if gap > 8.0 else 1.0
                    if gap > 30.0:
                        self.stop(T, "drift")
                        continue
                    if P["i"] < len(d.ev) and d.ev[P["i"]]["by"] != P["who"][own] and P["f"] > nxt - 2 and d.ev[P["i"]]["type"] != "pickup":
                        self.stop(T, "drift")
                        continue
                P["f"] = min(P["f"] + go, float(nxt) if hk.mode == "carry" else float(min(d.n - 1, nxt)))
                if P["i"] >= len(d.ev) and P["f"] >= d.n - 2:
                    self.stop(T, "done")
            else:
                if side == T:                                  # they have won it: the page goes on, and now it is theirs to run
                    who = hk.owner if hk.owner in P["who"] else None
                    r = P["who"].get(who or "")
                    f = next((k for k in range(int(P["f"]), d.n) if d.car[k] == r), None) if r else None
                    if f is not None and any(e["f"] >= f and e["type"] == "pass" for e in d.ev):
                        a, b = _at(d.us[r], f, P["m"])
                        u, v = hk.rel(T, *hk.mt.pos[who][:2])
                        if math.hypot(a - u, b - v) < 22.0:
                            P.update({"off": True, "f": float(f), "i": next(i for i, e in enumerate(d.ev) if e["f"] >= f), "kind": "turn", "late": 0.0})
                            self.st["turned"] += 1
                            continue
                    self.stop(T, "done")
                    continue
                # their puck does what it wants. Find where on the page we are now
                pu, pv = hk.rel(T, *hk.puck)
                last = d.end
                lo, hi = int(P["f"]), min(last + 3, int(P["f"]) + 8, d.n - 1)
                k = min(range(lo, max(lo, hi) + 1), key=lambda k: math.hypot(*(z - w for z, w in zip(_at(d.puck, k, P["m"]), (pu, pv)))) - 0.04 * (k - lo))
                a, b = _at(d.puck, k, P["m"])
                P["f"] = max(P["f"] + 1.0 * dt, min(float(k), P["f"] + 12.0 * dt))
                if math.hypot(a - pu, b - pv) > 21.0:
                    P["lost"] += dt
                else:
                    P["lost"] = 0.0
                if P["lost"] > 0.7 or hk.pt - P["t"] > 9.0 or P["f"] >= last + 3:
                    self.stop(T, "done" if P["f"] >= last else "drift")

    def look(self) -> None:
        """Nobody is in a play yet: does this look like one?"""
        hk = self.hk
        if hk.mode != "carry" or hk.owner is None or hk.side not in self.on or hk.arm is not None or hk.flag is not None or hk.last_man() or hk.solo is not None:
            return
        T, own = hk.side, hk.owner
        O = "away" if T == "home" else "home"
        pu, _v = hk.rel(T, *hk.puck)
        X, S = hk.due()
        if self.on[T] is None and hk.pt >= self.next_look[T] and not hk.odd(T) and hk.changing is None:
            self.next_look[T] = hk.pt + 0.4
            kind = "bo" if pu < -27.0 else "nz" if pu < 22.0 else "oz" if pu > 28.0 else None
            if kind and X == T and hk.fin is None and S in hk.ice(T) and kind == "oz" and 1.4 < hk.window[1] - hk.gc and hk.left() < 15.0 and not hk.absent():
                a = (hk.B or {}).get("att") or {}
                if not a.get("empty_net") and a.get("outcome") != "BLOCKED":
                    goal = a.get("outcome") == "GOAL"
                    self.choose(T, kind, own, {"lo": max(0.0, hk.window[0] - hk.gc), "hi": hk.window[1] - hk.gc, "S": S, "goal": goal, "ast": [p for p in (a.get("assist_ids") or [])[:2]] if goal else []})
            if self.on[T] is None and kind and hk.fin is None and not (X == T and hk.left() < 7.0):
                self.choose(T, kind, own)
        if self.on[O] is None and hk.pt >= self.next_look[O]:
            self.next_look[O] = hk.pt + 0.4
            self.choose(O, "df", own)

    # ── what everybody does about it
    def spots(self, T: str) -> Dict[str, Tuple[float, float, float, float, str]]:
        """Where each man should be going, and how fast that spot is moving: {pid: (u, v, du, dv, part)}."""
        P = self.on[T]
        out = {}
        for r, p in P["parts"].items():
            t = P["d"].us[r]
            f = P["f"]
            a, b = _at(t, f + 4.0, P["m"])
            c, d = _at(t, f + 1.0, P["m"])
            e, g = _at(t, f + 7.0, P["m"])
            hold = P["off"] and P["late"] > 0.0
            if hold and P["i"] < len(P["d"].ev) and P["d"].ev[P["i"]]["to"] == r and "to" in P["d"].ev[P["i"]]:
                a, b = self.hk.open_up(T, p, a, b, 9.0)        # the lane to him is shut: he slides until it opens
            out[p] = (a, b, 0.0 if hold else (e - c) / 0.6, 0.0 if hold else (g - d) / 0.6, r)
        return out

    def thief(self, T: str) -> Optional[str]:
        """The man the page has winning it, once that moment is close."""
        P = self.on[T]
        if P is None or P["off"]:
            return None
        for e in P["d"].ev:
            r = e.get("stopped_by") or (e["by"] if e["type"] == "steal" else None)
            if r and e["f"] >= P["f"] - 2:
                return P["parts"].get(r) if e["f"] - P["f"] < 9 else None
        return None

    def carry(self, pt: float) -> bool:
        """The man with the puck in a play: skates his route and moves it when it is time and there is room. True when he is busy."""
        hk = self.hk
        T, own = hk.side, hk.owner
        P = self.on.get(T or "")
        if P is None or not P["off"] or own not in P["who"]:
            return False
        d, r, m = P["d"], P["who"][own], P["m"]
        O = "away" if T == "home" else "home"
        near, q = hk.near(O, *hk.mt.pos[own][:2])
        u, v = hk.rel(T, *hk.puck)
        if hk.tilt(T) < -2.2 and near < 7.0 and hk.rng.random() < 0.025:
            self.stop(T, "forced")
            return False
        if P["i"] >= len(d.ev):
            if P["f"] >= d.n - 4 or u > 26.0 and not P["final"]:
                self.stop(T, "done")
                return False
            hk.aim = _at(d.us[r], P["f"] + 9.0, m)
            return True
        e = d.ev[P["i"]]
        if e["type"] == "shot":
            if P["f"] >= e["f"] - 2 or u > 60.0 and abs(v) < 18.0:
                self.stop(T, "done")                           # and now it is up to him
                hk.look_t = min(hk.look_t, pt - 9.0)
                return False
            hk.aim = _at(d.us[r], P["f"] + 8.0, m)
            return True
        if e["type"] == "pickup":
            P["i"] += 1
            P["f"] = max(P["f"], float(e["f"]))
            return True
        hk.aim = _at(d.us[r], min(P["f"] + 9.0, e["f"] + 3.0), m)
        soon = e["f"] - P["f"]
        if e["type"] == "fake":
            if soon <= 1.0:
                self.act(own, d, "fake")
                P["i"] += 1
                if q is not None and near < 15.0 and hk.rng.random() < 0.30 + 0.5 * hk.sk(own).get("dek", 0.5) - 0.45 * (hk.sk(q).get("iq", 0.5) - 0.5):
                    hk.slow[q] = pt + 0.6                      # he bites
            return True
        if e["type"] == "chip":
            if soon <= 0.5:
                a, b = e["at"]
                far = a > 89.0 and u < 0.0
                x = e["via"][0] if e["via"] else (a, b)
                if far or a > 25.0 and hk.caught_in(T, own) or pt - hk.held < 0.12:
                    self.stop(T, "drift")
                    return False
                get = next((z["by"] for z in d.ev[P["i"] + 1:] if z["type"] == "pickup"), None)
                dist = math.hypot(x[0] - u, x[1] * m - v)
                hk.fire(own, *hk.ab(T, x[0], x[1] * m), max(30.0, min(62.0, 22.0 + 0.62 * (dist + (math.hypot(a - x[0], b - x[1]) if e["via"] else 0.0)))), "dump" if a > 55.0 else "chip")
                hk.loose_info.update({"play": d.id, "to": T, "side": T})
                if get and get in P["parts"]:
                    hk.loose_info["for"] = P["parts"][get]
                P["i"] += 1
                self.st["pass"] += 1
            return True
        # a pass
        rcv = P["parts"].get(e["to"] or "")
        if rcv is None or rcv == own or rcv not in hk.mt.pos:
            self.stop(T, "drift")
            return False
        st = hk.mt.pos[rcv]
        a, b = hk.rel(T, st[0], st[1])
        if 1.0 < soon < 7.0 and pt - hk.mt.agent(rcv)["until"] > 0.0 and not P.get("asked") == P["i"]:
            P["asked"] = P["i"]
            hk.mt.pose(rcv, 66, 0.5)                           # shows him his stick
        lane = hk.lane_clear(T, st[0], st[1])
        dist = math.hypot(st[0] - hk.puck[0], st[1] - hk.puck[1])
        rush = near < 7.5 and soon < 12.0 and pt - hk.held > 0.30      # somebody is on him: it goes a little early or not at all
        if soon > 0.6 and not rush:
            return True
        c, g = _at(d.us[e["to"]], e["f"], m)
        there = math.hypot(a - c, b - g) < 15.0
        onside = not (a > 24.0 and u < 24.0)
        need = 1.7 + 0.022 * dist - 1.0 * (hk.sk(own).get("pas", 0.5) - 0.5)
        if dist > 15.0 and hk.sk(own).get("vis", 0.5) > 0.55:
            need = min(need, 1.5)                              # over the stick
        free = hk.near(O, st[0], st[1])[0]
        if a < u - 8.0 and dist > 42.0 and u > -20.0:
            need = 9.0                                         # a long one back: only when it is wide open
        cross = u < -45.0 and abs(b) < 17.0 and a < -62.0 and free < 11.0      # never across his own crease with a man there
        if e["via"] or lane > need and free > 2.8 and dist > 5.0 and onside and there and not cross:
            if e["via"]:
                x = e["via"][0]
                wx, wy = hk.ab(T, x[0], x[1] * m * 1.02)
                if free < 7.0 or not onside or not there:
                    P["late"] += 0.05
                    if P["late"] > 0.8:
                        self.stop(T, "drift")
                        return False
                    return True
                hk.fire(own, wx, wy, max(36.0, min(70.0, 34.0 + 0.5 * dist)), "bank")
                hk.loose_info.update({"play": d.id, "to": T, "for": rcv, "side": T})
            else:
                hk.send(own, rcv, lane, true=P["final"] and lane > need + 1.0)
            self.act(own, d, "pass")
            P["i"] += 1
            P["late"] = 0.0
            P["f"] = max(P["f"], float(e["f"]))
            self.st["pass"] += 1
            return True
        # it is not there. He holds it a moment, then they go to something else
        P["late"] += 0.05
        self.st["wait"] += P["late"] <= 0.051
        if P["late"] > (0.45 if near < 6.0 else 1.3):
            was = P
            self.stop(T, "covered")
            if not was["final"] and u < 22.0 and near > 7.0 and self.choose(T, was["kind"] if was["kind"] in ("bo", "nz") else "bo" if u < -27.0 else "nz", own):
                self.st["audible"] += 1
                return True
            return False
        return True

    def act(self, pid: str, d: Drawn, what: str) -> None:
        """How it looks: the name of the play says what he does with his hands."""
        n = d.name.lower()
        mt = self.hk.mt
        if what == "fake":
            k = next((c for w, c in (("toe", 46), ("spin", 51), ("wrap", 48), ("shot", 61), ("slap", 61), ("one-timer", 61), ("shoulder", 49), ("pass", 49)) if w in n), 61 if d.cat == "oz_trick" else 49)
            mt.pose(pid, k, 0.5)
            mt.fx.append(["fake", pid])
        else:
            k = next((c for w, c in (("slap-pass", 55), ("slap pass", 55), ("backhand", 62), ("through-the-legs", 53), ("between", 53), ("saucer", 63), ("spin", 51), ("drop", 64), ("leave", 64)) if w in n), None)
            if k is not None and self.hk.rng.random() < 0.8:
                mt.pose(pid, k, 0.45)

    def now(self) -> Optional[Dict[str, Any]]:
        """The play that is on, for whoever wants to say or show it."""
        for T in ("home", "away"):
            P = self.on[T]
            if P is not None and P["off"]:
                return {"side": T, "name": P["d"].name, "group": P["d"].group, "id": P["d"].id}
        return None
