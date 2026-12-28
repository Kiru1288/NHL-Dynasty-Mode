"""The shootout list: five names on a card in the coach's pocket, and what you know about each of them.

Hands are easy to see. Nerve is not: some great scorers freeze alone in front of 18,000 people, and some fourth-liners
never do. Nerve is fixed per player and hidden. You learn it at a practice (three men a week) or the hard way, from his
attempts. Your list counts in every shootout, in simulated games (engine ``_gm_shootout_home_win_p``) and in the live one.
Other clubs send their best hands and know no better.

State: ``session.shootout`` = {"list": [ids], "known": {id: day}, "rec": {id: [goals, shots]}, "log": [...], "at", "seen"}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

SIZE = 5
TEST = 3                  # men per practice
EVERY = 7                 # days between practices
TELLS = 8                 # attempts after which everybody knows
KEYS = ("off_wrist_shot_accuracy", "off_finishing", "off_puck_placement", "pc_deking", "pc_stickhandling", "pc_puck_control")
WORDS = ((1.12, "Ice cold"), (0.92, "Steady"), (0.0, "Freezes up"))


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return getattr(s, "team_by_id", None) or {}


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _pos(p: Any) -> str:
    from services.contract_economy import _player_pos

    return str(_player_pos(p) or "").upper()


def _fit(p: Any) -> bool:
    from app.sim_engine.world import injuries as inj

    return inj.injury_games_remaining(p) <= 0 and int(getattr(p, "_world_conduct_games_remaining", 0) or 0) <= 0


def hands(p: Any) -> float:
    """What a coach sees: shot and hands, 0 to 99."""
    rt = getattr(p, "ratings", None) or {}
    v = [float(rt[k]) for k in KEYS if k in rt]
    return sum(v) / len(v) if v else 50.0


def nerve(p: Any) -> float:
    """0.78 to 1.24, the same all his life."""
    r = random.Random(zlib.crc32(f"nerve|{getattr(p, 'id', '')}".encode()))
    return max(0.78, min(1.24, r.gauss(1.0, 0.12)))


def word(p: Any) -> str:
    return next(w for at, w in WORDS if nerve(p) >= at)


def chance(p: Any, known: bool = True) -> float:
    """Against an average goalie."""
    return max(0.12, min(0.6, (0.31 + 0.008 * (hands(p) - 85.0)) * (nerve(p) if known else 1.0)))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "shootout", None)
    if not isinstance(st, dict):
        st = s.shootout = {"list": [], "known": {}, "rec": {}, "log": [], "at": -99, "season": _season(s), "seen": [], "club": _uid(s)}
    return st


def _men(s: Any) -> List[Any]:
    return [p for p in getattr(_teams(s).get(_uid(s)), "roster", None) or [] if not _pos(p).startswith("G")]


def _knows(st: Dict[str, Any], pid: str) -> bool:
    return pid in st["known"] or (st["rec"].get(pid) or [0, 0])[1] >= TELLS


def order(s: Any) -> List[Any]:
    """Who goes, in order: your list, minus the men who are out, then the best hands (and nobody you know to freeze)."""
    st = state(s)
    men = {str(p.id): p for p in _men(s) if _fit(p)}
    first = [men.pop(q) for q in st["list"] if q in men]
    return first + sorted(men.values(), key=lambda p: chance(p, _knows(st, str(p.id))), reverse=True)


def live_order(s: Any) -> List[str]:
    """For the live game: empty as long as you never wrote a list (the coach picks)."""
    st = getattr(s, "shootout", None)
    return list(st["list"]) if isinstance(st, dict) and st.get("club") == _uid(s) else []


def stamp(s: Any) -> None:
    """The engine reads plain numbers off the team: how good its first three shooters really are."""
    for tid, t in _teams(s).items():
        if tid == _uid(s):
            top = order(s)[:3]
        else:
            top = sorted((p for p in getattr(t, "roster", None) or [] if not _pos(p).startswith("G")), key=hands, reverse=True)[:3]
        t._so_edge = round(sum(chance(p) for p in top) / len(top), 4) if top else None


# ------------------------------------------------------------------ after the game
def _rounds(s: Any, won: bool, them: Any, seed: str) -> List[Dict[str, Any]]:
    """A simulated shootout shown round by round, ending the way the score says."""
    mine = order(s)
    others = sorted((p for p in getattr(them, "roster", None) or [] if not _pos(p).startswith("G")), key=hands, reverse=True)
    if not mine or not others:
        return []
    rng = random.Random(zlib.crc32(f"so|{seed}".encode()))
    out: List[Dict[str, Any]] = []
    for _ in range(400):
        out, us, op, k = [], 0, 0, 0
        while k < 15 and (k < 3 or us == op):
            a, b = mine[k % len(mine)], others[k % len(others)]
            ga, gb = rng.random() < chance(a), rng.random() < chance(b)
            out.append({"pid": str(a.id), "name": _name(a), "goal": ga, "them": _name(b), "against": gb})
            us, op, k = us + ga, op + gb, k + 1
            if k < 3 and abs(us - op) > 3 - k:
                break
        if (us > op) == won and us != op:
            return out
    return out


def _book(s: Any, st: Dict[str, Any], rounds: List[Dict[str, Any]], won: bool, club: str, day: int) -> None:
    for r in rounds:
        rec = st["rec"].setdefault(r["pid"], [0, 0])
        rec[0] += int(r["goal"])
        rec[1] += 1
    st["log"] = (st["log"] + [{"season": _season(s), "day": day, "club": club, "won": won, "rounds": rounds[:8]}])[-10:]


def _live_rounds(s: Any, gid: str) -> Optional[List[Dict[str, Any]]]:
    w = getattr(s, "_so_watched", None)
    return w["rounds"] if isinstance(w, dict) and w.get("game") == gid else None


def watched(s: Any, lg: Any, rounds: List[Dict[str, Any]], names: Dict[str, str]) -> None:
    """The live game hands over the attempts you just saw."""
    mine = [r for r in rounds if str(r.get("team_id")) == _uid(s)]
    theirs = [r for r in rounds if str(r.get("team_id")) != _uid(s)]
    s._so_watched = {"game": f"{lg.home_id}|{lg.away_id}", "rounds": [
        {"pid": str(a.get("shooter_id") or ""), "name": names.get(str(a.get("shooter_id")), ""), "goal": bool(a["goal"]),
         "them": names.get(str(b.get("shooter_id")), "") if b else "", "against": bool(b and b["goal"])}
        for a, b in ((a, theirs[i] if i < len(theirs) else None) for i, a in enumerate(mine))]}


def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    st = state(s)
    if st.get("club") != _uid(s):                 # a new job: a new card, but you still know what you know
        st.update(club=_uid(s), list=[])
    if st["season"] != _season(s):
        st.update(season=_season(s), at=-99, seen=[])
    here = {str(p.id) for p in _men(s)}
    st["list"] = [q for q in st["list"] if q in here]
    for g in (getattr(s, "game_results", None) or [])[-60:]:
        if not isinstance(g, dict) or not g.get("shootout") or _uid(s) not in (str(g.get("home_id")), str(g.get("away_id"))):
            continue
        gid = str(g.get("game_id") or g.get("id") or "")
        if gid in st["seen"]:
            continue
        st["seen"] = (st["seen"] + [gid])[-30:]
        home = str(g.get("home_id")) == _uid(s)
        won = bool(g.get("shootout_home_win")) == home
        them = _teams(s).get(str(g.get("away_id") if home else g.get("home_id")))
        seen = _live_rounds(s, f"{g.get('home_id')}|{g.get('away_id')}")
        s._so_watched = None
        rounds = seen or _rounds(s, won, them, gid)
        _book(s, st, rounds, won, str(getattr(them, "name", "") or ""), _day(s))
    stamp(s)


# ------------------------------------------------------------------ what you do
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, what = state(s), str(body.get("what") or "")
    men = {str(p.id): p for p in _men(s)}
    ids = [str(x) for x in body.get("ids") or []]
    ids = [q for i, q in enumerate(ids) if q in men and q not in ids[:i]]
    if what == "list":
        st["list"] = ids[:SIZE]
        stamp(s)
        return {"ok": True, "message": f"{_name(men[ids[0]])} goes first." if ids else "The coach picks: best hands first."}
    if what == "test":
        if _day(s) - st["at"] < EVERY:
            return {"ok": False, "message": f"The next shootout practice is in {EVERY - _day(s) + st['at']} days."}
        ids = [q for q in ids if not _knows(st, q) and _fit(men[q])][:TEST]
        if not ids:
            return {"ok": False, "message": "Pick somebody you do not know yet, and who is fit."}
        st["at"] = _day(s)
        for q in ids:
            st["known"][q] = _day(s)
        return {"ok": True, "message": ". ".join(f"{_name(men[q])}: {word(men[q]).lower()}" for q in ids) + "."}
    return {"ok": False, "message": "Choose one."}


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    rows = []
    for p in sorted(_men(s), key=lambda p: -chance(p, _knows(st, str(p.id)))):
        pid = str(p.id)
        k = _knows(st, pid)
        rows.append({"id": pid, "pid": pid, "name": _name(p), "pos": _pos(p), "hands": round(hands(p)), "nerve": word(p) if k else None, "chance": round(100 * chance(p, k)),
                     "rec": st["rec"].get(pid), "out": not _fit(p), "spot": st["list"].index(pid) + 1 if pid in st["list"] else None})
    card: List[Tuple[Any, bool]] = [(p, str(p.id) in st["list"]) for p in order(s)[:SIZE]]
    this = [x for x in st["log"] if x["season"] == _season(s)]
    return {"men": rows, "mine": bool(st["list"]), "card": [{"id": str(p.id), "pid": str(p.id), "name": _name(p), "pos": _pos(p), "yours": y} for p, y in card],
            "wait": max(0, EVERY - _day(s) + st["at"]), "test": TEST, "size": SIZE, "won": sum(x["won"] for x in this), "lost": sum(not x["won"] for x in this), "log": st["log"][::-1][:4]}
