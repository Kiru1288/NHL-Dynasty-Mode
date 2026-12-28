"""The series room: one plan for each playoff game, against a coach who has a plan too.

A plan moves what the engine already uses for a club's systems (shots for and against, chance
quality, penalties, hits) through ``team._series_fx``. How much depends on:
  fit      0-100, from the two real teams (their goalie, their stars, your speed ...)
  use      the same plan two games running is worth 60%, three times 25%: they have seen it
  counter  each plan beats one other and loses to one other
Both benches use the same rules. If you pick nothing, your coach does.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# key: name, what your team does, plan it beats
PLANS: Dict[str, Tuple[str, str, str]] = {
    "shadow": ("Shadow their star", "Your best defenders follow him all night.", "pace"),
    "shoot": ("Shoot on sight", "Every puck goes at the net.", "trap"),
    "clean": ("Stay out of the box", "No risks. Keep their power play on the bench.", "hunt"),
    "hunt": ("Hit their defence", "Heavy forecheck. Make their defenders rush.", "shoot"),
    "trap": ("Close the middle", "Slow the game down. Few chances for anyone.", "shadow"),
    "pace": ("Run them down", "Four fast lines, no time to breathe.", "clean"),
}
BEATS = {k: v[2] for k, v in PLANS.items()}
STALE = (1.0, 0.6, 0.25)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _r(p: Any, *keys: str) -> float:
    rt = getattr(p, "ratings", None) or {}
    return sum(float(rt.get(k, 75) or 75) for k in keys) / len(keys)


def _mean(xs: List[float], none: float = 75.0) -> float:
    return sum(xs) / len(xs) if xs else none


def _clamp(v: float, a: float, b: float) -> float:
    return max(a, min(b, v))


# ------------------------------------------------------------------ the two teams
def _facts(s: Any, tid: str) -> Dict[str, Any]:
    from services.contract_economy import _player_ovr
    from services.practice_plan import _healthy, _pos, energy

    t = _teams(s)[tid]
    men = [p for p in list(getattr(t, "roster", None) or []) if _healthy(p)]
    f = sorted((p for p in men if _pos(p) == "F"), key=lambda p: -_player_ovr(p))[:12]
    d = sorted((p for p in men if _pos(p) == "D"), key=lambda p: -_player_ovr(p))[:6]
    g = sorted((p for p in men if _pos(p) == "G"), key=lambda p: -_player_ovr(p))[:1]
    st = getattr(s, "player_season_stats", None) or {}
    pts = {str(p.id): int((st.get(str(p.id)) or {}).get("pts") or 0) for p in f + d}
    star = max(f + d, key=lambda p: (pts[str(p.id)], _player_ovr(p)), default=None)
    gp = ppg = ppo = pen = hit = 0
    for x in list(getattr(s, "game_results", None) or []):
        if not isinstance(x, dict) or str(x.get("stat_scope") or "regular_season") != "regular_season":
            continue
        side, other = ("home", "away") if str(x.get("home_id") or x.get("home_team_id")) == tid else ("away", "home") if str(x.get("away_id") or x.get("away_team_id")) == tid else ("", "")
        if side:
            gp += 1
            ppg += int(x.get(f"{side}_pp_goals") or 0)
            ppo += int(x.get(f"{side}_ppo") or 0)
            pen += int(x.get(f"{other}_ppo") or 0)
    hit = sum(int((st.get(str(p.id)) or {}).get("hit") or 0) for p in f + d)
    gl = g[0] if g else None
    gr = st.get(str(getattr(gl, "id", ""))) or {}
    sa = int(gr.get("goalie_shots_against") or gr.get("shots_against") or 0)
    sv = 1.0 - int(gr.get("goalie_ga") or gr.get("ga") or 0) / sa if sa >= 200 else None
    return {
        "star": {"id": str(star.id), "name": star.identity.name, "ovr": round(_player_ovr(star)), "pts": pts[str(star.id)]} if star else None,
        "share": pts[str(star.id)] / max(1, sum(pts.values())) if star else 0.1,
        "goalie": gl.identity.name if gl else "", "gov": _player_ovr(gl) if gl else 75.0, "sv": sv,
        "pp": ppg / ppo if ppo >= 60 else 0.21, "pen": pen / gp if gp else 3.2, "hits": hit / max(1, gp),
        "d": _mean([_player_ovr(p) for p in d]), "dpuck": _mean([_r(p, "pm_passing_accuracy", "skg_agility") for p in d]),
        "check": _mean([_r(p, "def_defensive_awareness", "def_gap_control", "def_stick_checking") for p in d[:2]]),
        "body": _mean([_r(p, "phy_strength", "phy_checking") for p in f]), "speed": _mean([_r(p, "skg_speed", "skg_acceleration") for p in f + d]),
        "depth": _mean([_player_ovr(p) for p in f[6:]]), "shot": _mean([_r(p, "off_wrist_shot_accuracy", "off_finishing") for p in f]),
        "energy": energy(t), "level": _mean([_player_ovr(p) for p in f + d]),
    }


def _why(key: str, me: Dict[str, Any], op: Dict[str, Any]) -> Tuple[int, str]:
    """How well a plan suits these two teams, and the one fact that decides it."""
    if key == "shadow":
        star = op["star"] or {"ovr": 80, "name": "Nobody", "pts": 0}
        fit = 40 + (op["share"] - 0.130) * 700 + (star["ovr"] - 88) * 1.2 + (me["check"] - op["shot"]) * 0.8
        return fit, f"{star['name']} had {star['pts']} points, {op['share'] * 100:.0f}% of their total"
    if key == "shoot":
        fit = 46 + ((0.902 - op["sv"]) * 1300 if op["sv"] else 0) + (86 - op["gov"]) * 1.5 + (me["shot"] - 80) * 0.6
        return fit, f"{op['goalie']} stopped {op['sv']:.3f}".replace("0.", ".", 1) if op["sv"] else f"{op['goalie']} is rated {op['gov']:.0f}"
    if key == "clean":
        return 46 + (op["pp"] - 0.21) * 380 + (me["pen"] - 3.3) * 14, f"Their power play scores {op['pp'] * 100:.0f}% of the time. You take {me['pen']:.1f} penalties a game"
    if key == "hunt":
        return 58 + (me["body"] - op["body"]) * 3.0 + (82 - op["dpuck"]) * 2.4, f"Your forwards are {_cmp(me['body'], op['body'], 'stronger', 'lighter')}. Their defence moves the puck {_cmp(op['dpuck'], 80, 'well', 'badly', 'all right')}"
    if key == "trap":
        return 50 + (op["level"] - me["level"]) * 7 + (op["speed"] - me["speed"]) * 1.5, f"Their team is {_cmp(op['level'], me['level'], 'better', 'weaker', 'as good', 0.4)}, and {_cmp(op['speed'], me['speed'], 'faster', 'slower', 'as fast')}"
    return 50 + (me["speed"] - op["speed"]) * 2.4 + (me["depth"] - op["depth"]) * 2.4 + (me["energy"] - op["energy"]) * 0.7, f"You are {_cmp(me['speed'], op['speed'], 'faster', 'slower', 'as fast')}. Your lower lines are {_cmp(me['depth'], op['depth'], 'better', 'weaker', 'as good', 0.6)}"


def _cmp(a: float, b: float, more: str, less: str, same: str = "about as strong", gap: float = 1.0) -> str:
    return more if a - b > gap else less if b - a > gap else same


def _use(log: List[Dict[str, Any]], side: str, key: str) -> int:
    n = 0
    for g in reversed(log):
        if g[side] != key:
            break
        n += 1
    return n


def _power(fit: float, used: int, mine: str, theirs: str) -> float:
    """1.0 = a plan that suits you fairly well, used for the first time."""
    k = _clamp(fit / 65.0, 0.1, 1.4) * STALE[min(used, 2)]
    return k * (1.3 if BEATS[mine] == theirs else 0.55 if BEATS[theirs] == mine else 1.0)


def _fx(key: str, k: float) -> Dict[str, float]:
    """What the plan does to your own club's numbers. The price is paid in full even when it fails."""
    return {
        "shadow": {"allow": 1 - 0.050 * k, "vol": 0.99},
        "shoot": {"vol": 1 + 0.085 * k, "xg": 0.990},
        "clean": {"pen": 1 - 0.22 * k, "hits": 0.88, "allow": 1 - 0.012 * k},
        "hunt": {"vol": 1 + 0.070 * k, "xg": 1 + 0.024 * k, "hits": 1.22, "pen": 1.06},
        "trap": {"allow": 1 - 0.105 * k, "vol": 0.945, "hits": 0.95},
        "pace": {"vol": 1 + 0.085 * k, "allow": 1.03, "pen": 1.02},
    }[key]


# ------------------------------------------------------------------ the room
def _row(s: Any) -> Optional[Dict[str, Any]]:
    live = getattr(s, "playoff_live", None)
    uid = _uid(s)
    if not isinstance(live, dict) or live.get("completed"):
        return None
    return next((r for r in live.get("series") or [] if r.get("status") == "active" and uid in (str(r.get("team_high_id")), str(r.get("team_low_id"))) and r.get("team_high_id") and r.get("team_low_id")), None)


def _room(s: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    key = f"{getattr(s, 'season_calendar_year', '')}|{row.get('series_id')}"
    rm = getattr(s, "series_room", None)
    if not isinstance(rm, dict) or rm.get("key") != key:
        rm = {"key": key, "log": [], "pick": None}
        s.series_room = rm
    return rm


def _table(s: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    uid = _uid(s)
    oid = str(row["team_low_id"] if str(row["team_high_id"]) == uid else row["team_high_id"])
    rm = _room(s, row)
    game = len(row.get("game_log") or []) + 1
    me, op = _facts(s, uid), _facts(s, oid)
    log = rm["log"]
    fits = {}
    for side, a, b in (("me", me, op), ("op", op, me)):
        fits[side] = {}
        for k in PLANS:
            fit, why = _why(k, a, b)
            fits[side][k] = (int(round(_clamp(fit, 5, 95))), why)
    last_me, last_op = (log[-1]["me"], log[-1]["op"]) if log else ("", "")

    def best(side: str, saw: str, rng: Optional[random.Random]) -> str:
        """A coach goes by fit, how stale it is, and what beat him last time."""
        return max(PLANS, key=lambda k: _power(fits[side][k][0], _use(log, side, k), k, saw or "none") + (rng.gauss(0, 0.13) if rng else 0.0))

    BEATS.setdefault("none", "none?")
    rng = random.Random(f"{getattr(s, 'session_id', '')}|{rm['key']}|{game}")
    theirs = best("op", last_me, rng)
    from services.front_office import sharp

    knows = rng.random() < sharp(s, "numbers") * 0.8     # your numbers expert has seen this coach before
    return {"rm": rm, "uid": uid, "oid": oid, "game": game, "me": me, "op": op, "fits": fits,
            "coach": best("me", last_op, None), "likely": theirs if knows else best("op", last_me, None), "theirs": theirs, "row": row}


def arm(s: Any, row: Dict[str, Any]) -> None:
    """Just before one of your games: put both plans on the ice."""
    if _uid(s) not in (str(row.get("team_high_id")), str(row.get("team_low_id"))):
        return
    try:
        t = _table(s, row)
        clear(s)
        mine, theirs = t["rm"].get("pick") or t["coach"], t["theirs"]
        now = {"game": t["game"], "me": mine, "op": theirs, "own": bool(t["rm"].get("pick"))}
        for side, tid, a, b in (("me", t["uid"], mine, theirs), ("op", t["oid"], theirs, mine)):
            k = _power(t["fits"][side][a][0], _use(t["rm"]["log"], side, a), a, b)
            _teams(s)[tid]._series_fx = _fx(a, k)
            star = t["op" if side == "me" else "me"]["star"]
            if a == "shadow" and star:
                for p in _teams(s)[t["oid"] if side == "me" else t["uid"]].roster:
                    if str(p.id) == star["id"]:
                        p._shadowed = round(1.0 - 0.40 * min(1.3, k), 3)
            now[f"{side}_star"] = {**star, "before": _po_pts(s, star["id"])} if star else None
        t["rm"]["now"] = now
    except Exception:
        _log.exception("series plans failed")


def clear(s: Any) -> None:
    for t in _teams(s).values():
        if getattr(t, "_series_fx", None):
            t._series_fx = None
        for p in list(getattr(t, "roster", None) or []):
            if getattr(p, "_shadowed", None):
                p._shadowed = None


def _po_pts(s: Any, pid: str) -> int:
    from services.franchise_sim import _ensure_playoff_player_stats

    return int((_ensure_playoff_player_stats(s).get(pid) or {}).get("pts") or 0)


def after(s: Any, row: Dict[str, Any], entry: Dict[str, Any], box: Any) -> None:
    rm = getattr(s, "series_room", None)
    now = (rm or {}).pop("now", None) if isinstance(rm, dict) else None
    if not now or now["game"] != int(entry.get("game") or 0):
        return
    try:
        uid = _uid(s)
        home = str(entry["home_id"]) == uid
        a, b = ("home", "away") if home else ("away", "home")
        box = box if isinstance(box, dict) else {}
        gf, ga = int(entry[f"{a}_score"]), int(entry[f"{b}_score"])
        sf, sa = int(box.get(f"{a}_sog") or box.get(f"{a}_shots") or 0), int(box.get(f"{b}_sog") or box.get(f"{b}_shots") or 0)
        his = now.get("me_star")  # the man your shadow followed is stored on your side
        got = _po_pts(s, his["id"]) - his["before"] if his else 0
        text = {
            "shadow": f"{his['name']} had {got} point{'' if got == 1 else 's'}" if his else "",
            "shoot": f"{sf} shots, {gf} goal{'' if gf == 1 else 's'}",
            "clean": f"They got {int(box.get(f'{b}_ppo') or 0)} power plays",
            "hunt": f"{sf} shots to their {sa}",
            "trap": f"You held them to {sa} shots",
            "pace": f"{sf} shots to their {sa}",
        }[now["me"]]
        rm["log"].append({"game": now["game"], "me": now["me"], "op": now["op"], "own": now["own"], "won": str(entry.get("winner_id")) == uid, "score": f"{gf}-{ga}", "text": text,
                          "beat": 1 if BEATS[now["me"]] == now["op"] else -1 if BEATS[now["op"]] == now["me"] else 0})
        rm["pick"] = None
    except Exception:
        _log.exception("series room report failed")
    finally:
        clear(s)


# ------------------------------------------------------------------ what the user sees and does
def payload(s: Any) -> Optional[Dict[str, Any]]:
    row = _row(s)
    if row is None:
        return None
    t = _table(s, row)
    log = t["rm"]["log"]
    pick = t["rm"].get("pick") or t["coach"]
    cards = []
    for k, (name, does, beats) in PLANS.items():
        fit, why = t["fits"]["me"][k]
        used = _use(log, "me", k)
        cards.append({"key": k, "name": name, "does": does, "fit": fit, "worth": int(round(min(100, fit * STALE[min(used, 2)]))), "why": why, "used": used, "beats": PLANS[beats][0],
                      "loses": next(PLANS[x][0] for x in PLANS if BEATS[x] == k), "vs": 1 if beats == t["likely"] else -1 if BEATS[t["likely"]] == k else 0, "coach": k == t["coach"]})
    cards.sort(key=lambda c: (-c["worth"], c["name"]))
    lk = t["likely"]
    return {"series_id": row.get("series_id"), "game": t["game"], "opponent": _abbr(_teams(s)[t["oid"]]), "pick": pick, "own": bool(t["rm"].get("pick")), "plans": cards,
            "likely": {"key": lk, "name": PLANS[lk][0],
                       "beaten_by": next(PLANS[x][0] for x in PLANS if BEATS[x] == lk)},
            "log": [{**g, "me": PLANS[g["me"]][0], "op": PLANS[g["op"]][0]} for g in log]}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    row = _row(s)
    key = str((body or {}).get("plan") or "")
    if row is None:
        raise ValueError("Your team has no series to plan.")
    if key and key not in PLANS:
        raise ValueError("Pick one of the six plans.")
    _room(s, row)["pick"] = key or None
    return {"ok": True, "room": payload(s)}
