"""The replay room. When a goal is looked at, the last minute of the picture is cut into the few seconds that matter and
handed to the screen, so the bench (or the league) can run it back, slow it down and step through it.

The picture tells the truth. A man who was offside is over the line on the tape, one who was not is on it. When the video
coach says "too close to call" the answer is still there for anybody who steps through the frames."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

LINE, NET = 25.0, 89.0
KICK, TIP = 74, 60                      # live_moves: a skate swung at the puck, a stick turned on it
OVER = {("clear", True): 4.6, ("close", True): 1.5, ("close", False): -0.4, ("fine", False): -2.0}      # feet his skate is past the line
AWAY = {("clear", True): 1.8, ("close", True): 2.7, ("close", False): 5.0, ("fine", False): 6.0}        # feet between him and the goalie


def _copy(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"t": f["t"], "pk": list(f["pk"]), "pz": f.get("pz") or 0, "c": f.get("c"), "gc": f.get("gc"), "p": [list(r) for r in f["p"]]} for f in frames]


def _row(f: Dict[str, Any], pid: Optional[str]) -> Optional[List[Any]]:
    return next((r for r in f["p"] if r[0] == pid), None)


def _ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _in_net(tape: List[Dict[str, Any]], d: float) -> Optional[int]:
    """The frame the puck crosses the goal line in, looking back from now."""
    for i in range(len(tape) - 1, 0, -1):
        if tape[i]["pk"][0] * d >= NET and tape[i - 1]["pk"][0] * d < NET and abs(tape[i]["pk"][1]) < 6.5:
            return i
    from_ = max(1, len(tape) - 30)                         # it never quite reaches the line between two frames: the closest one will do
    i = min(range(from_, len(tape)), key=lambda k: math.hypot(tape[k]["pk"][0] - 91.0 * d, tape[k]["pk"][1]), default=None)
    return i if i is not None and math.hypot(tape[i]["pk"][0] - 91.0 * d, tape[i]["pk"][1]) < 14.0 else None


def offside(tape, side, d, sideof: Callable[[Any], Any], pos: Callable[[Any], str], bad: bool, look: str) -> Optional[Dict[str, Any]]:
    end = _in_net(tape, d) or len(tape) - 1
    cut = next((i for i in range(end, 0, -1) if tape[i - 1]["pk"][0] * d <= LINE < tape[i]["pk"][0] * d), None)
    if cut is None or cut < 8 or any(f.get("ph") != "play" for f in tape[cut - 8:cut + 1]):
        return None                                        # no entry on the tape: they never left the zone
    want = LINE + OVER.get((look, bad), 0.0)
    own = tape[cut].get("c")
    men = [r for r in tape[cut]["p"] if sideof(r[0]) == side and r[0] != own and pos(r[0]) != "G"]
    who = min(men, key=lambda r: abs(want - r[1] * d), default=None)
    if who is None or abs(want - who[1] * d) > 16.0:
        return None
    a, b = max(0, cut - 24), min(len(tape), cut + 13)
    out, gap = _copy(tape[a:b]), want - who[1] * d
    for k, f in enumerate(out):
        w = _ease(1.0 - abs(k + a - cut) / 26.0)
        for r in f["p"]:
            if sideof(r[0]) != side or pos(r[0]) == "G":
                continue
            if r[0] == who[0]:
                r[1] = round(r[1] + gap * w * d, 1)
            elif k + a <= cut and r[0] != own and r[1] * d > LINE - 0.6:
                r[1] = round((LINE - 0.6) * d, 1)          # nobody else is part of the question
    return {"frames": out, "mark": who[0], "key": cut - a, "line": LINE * d, "spot": [LINE * d, round(who[2], 1)]}


def crease(tape, side, d, sideof, pos, bad: bool, look: str, scorer: Optional[str]) -> Optional[Dict[str, Any]]:
    end = _in_net(tape, d)
    if end is None or end < 16:
        return None
    g = next((r for r in tape[end]["p"] if pos(r[0]) == "G" and sideof(r[0]) not in (side, None)), None)
    men = [r for r in tape[end]["p"] if sideof(r[0]) == side and r[0] != scorer and pos(r[0]) != "G"]
    if g is None or not men:
        return None
    who = min(men, key=lambda r: math.hypot(r[1] - g[1], r[2] - g[2]))
    a, b = max(0, end - 26), min(len(tape), end + 5)
    out, s = _copy(tape[a:b]), 1.0 if who[2] >= g[2] else -1.0
    room = AWAY.get((look, bad), 4.0)
    if math.hypot(who[1] - g[1], who[2] - g[2]) > 34.0:
        return None
    for k, f in enumerate(out):
        r, q = _row(f, who[0]), _row(f, g[0])
        if r is None or q is None:
            continue
        w = _ease((k + a - (end - 20)) / 12.0)
        x, y = q[1] - d * room * 0.72, q[2] + s * room * 0.70
        r[1], r[2] = round(r[1] + (x - r[1]) * w, 1), round(r[2] + (y - r[2]) * w, 1)
        if w > 0.9:
            r[3] = int(math.degrees(math.atan2(q[2] - r[2], q[1] - r[1]))) % 360 if bad else 0 if d < 0 else 180
    return {"frames": out, "mark": who[0], "key": end - a - 3, "line": None, "spot": [round(g[1], 1), round(g[2], 1)], "goalie": g[0]}


def kick(tape, side, d, sideof, pos, bad: bool, look: str, scorer: Optional[str], at=None) -> Optional[Dict[str, Any]]:
    end = _in_net(tape, d)
    if end is None or end < 14:
        return None
    a, b = max(0, end - 24), min(len(tape), end + 5)
    out = _copy(tape[a:b])
    hit = next((k for k in range(end - a - 1, 0, -1) if (r := _row(out[k], scorer)) and math.hypot(r[1] - out[k]["pk"][0], r[2] - out[k]["pk"][1]) < 5.5), max(0, end - a - 3))
    if at:                                                 # we know where he got a skate to it: he glides there, and it is there with him
        hit = min(range(max(0, end - a - 8), min(len(out), end - a + 1)), key=lambda k: math.hypot(out[k]["pk"][0] - at[0], out[k]["pk"][1] - at[1]))
        for k in range(max(0, hit - 7), len(out)):
            r = _row(out[k], scorer)
            if r is not None:
                w = _ease((k - hit + 7) / 7.0)
                r[1], r[2] = round(r[1] + (at[0] + 1.6 * d * -1 - r[1]) * w, 1), round(r[2] + (at[1] - r[2]) * w, 1)
        out[hit]["pk"] = [at[0], at[1]]
    if math.hypot(NET - out[hit]["pk"][0] * d, out[hit]["pk"][1]) > 18.0:
        return None                                        # from that far out it was a shot
    for k in range(max(0, hit - 3), min(len(out), hit + 3)):
        r = _row(out[k], scorer)
        if r is not None:
            r[4] = KICK if bad else TIP
    return {"frames": out, "mark": scorer, "key": hit, "line": None, "spot": [round(out[hit]["pk"][0], 1), round(out[hit]["pk"][1], 1)]}


def clip(tape: List[Dict[str, Any]], h: Dict[str, Any], d: float, sideof, pos) -> Optional[Dict[str, Any]]:
    """The seconds to look at, and what for. Changes ``h['why']`` when the tape has no zone entry on it."""
    a = h["att"]
    side, who, bad, look = a["side"], a.get("shooter_id"), bool(h["bad"]), h["look"]
    out = None
    if h["why"] == "offside":
        out = offside(tape, side, d, sideof, pos, bad, look)
        if out is None:
            h["why"] = "interference"
    if h["why"] == "interference":
        out = crease(tape, side, d, sideof, pos, bad, look, who)
    elif h["why"] == "kick":
        out = kick(tape, side, d, sideof, pos, bad, look, a.get("kicker") or who, a.get("kick_at"))
    if out is not None:
        t0 = out["frames"][0]["t"]
        for f in out["frames"]:
            f["t"] = round(f["t"] - t0, 2)
    return out
