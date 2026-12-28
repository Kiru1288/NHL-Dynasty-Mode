"""The players' poll: once a winter every player in the league answers in secret.

Who is the best, who is overrated, who is a nightmare to play against. And four questions about the clubs: the best rink,
who looks after his men, the coach you would play for, the GM you would trust. The answers come from what really happened
in this save, so your own ranks say what the league thinks of you, and why.

What it does:
  * the four ranks pull or push free agents until the next poll (``fa_points``, every club by the same rule)
  * one of your men is called overrated: you defend him in the press, or let it sting
  * you pin a result on the dressing-room wall, the best one or the worst one

State: ``session.player_poll`` = {"season", "day", "men", "clubs", "over", "wall", "log"}.
"""
from __future__ import annotations

import logging
import math
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

DAY = 122                 # the vote is counted: late January
ANSWER = 7
WATCH = 10                # club games after which you see whether he proved them wrong
CLUBS = {"rink": "Best rink to play in", "care": "Looks after its players", "coach": "Coach I would play for", "gm": "GM I would trust"}
MEN = {"best": "Best player", "tough": "Hardest to play against", "over": "Most overrated"}
FIX = {
    "rink": ("Loud, full buildings win this one.", "Win at home and keep ticket prices fair.", "box"),
    "care": ("The mood in your room and your players' wing.", "Build the players' wing and keep your promises.", "building"),
    "coach": ("How good he is, and whether his men are happy.", "A better coach, or a calmer room.", "coaches"),
    "gm": ("What agents and your own men say about you.", "Do agents a favour, keep promises.", "agents"),
}


def _ce():
    from services import contract_economy

    return contract_economy


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return getattr(s, "team_by_id", None) or {}


def _club(t: Any) -> str:
    return str(getattr(t, "name", "") or getattr(t, "abbreviation", "") or "")


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _pos(p: Any) -> str:
    return str(_ce()._player_pos(p) or "").upper()


def _mood(p: Any) -> float:
    return float(getattr(getattr(p, "psych", None), "morale", 0.6) or 0.6)


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None and hasattr(ps, "morale"):
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|poll|{k}".encode()))


def _find(s: Any, pid: str) -> Tuple[Any, str]:
    for tid, t in _teams(s).items():
        for p in getattr(t, "roster", None) or []:
            if str(getattr(p, "id", "")) == pid:
                return p, tid
    return None, ""


def _line(s: Any, pid: str) -> Tuple[int, int]:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    return int(r.get("gp") or 0), int(r.get("pts") or 0)


def _lift(p: Any, n: int, games: int, why: str, key: str) -> None:
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier as lift

    lift(p, source="PLAYER_POLL", amount=n, reason=why, duration_games=games, storyline_id=key, cause_type="PLAYER_POLL", modifier_type="player_poll")


def _fans(s: Any, by: float) -> None:
    from services.allstar import _fans as f

    f(s, _uid(s), by)


def _wire(s: Any, title: str, text: str) -> None:
    try:
        from services.gm_career import _wire as w

        w(s, title, text, _uid(s))
    except Exception:
        _log.debug("poll wire failed", exc_info=True)


def _pop(s: Any, key: str, head: str, body: str, button: str, p: Any = None, stop: bool = False, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"poll:{key}", {"headline": head, "summary": body, "body": body, "source_label": "The players' poll", "theme": tone, "event_type": "player_poll", "interrupt_sim": stop,
                                  **({"player_id": str(p.id), "player_name": _name(p)} if p is not None else {}), "actions": [{"id": "open_poll", "label": button, "primary": True}]})
    except Exception:
        _log.debug("poll popup failed", exc_info=True)


# ------------------------------------------------------------------ the vote
def _shares(rows: List[Tuple[float, Any]], heat: float) -> List[Tuple[int, Any]]:
    """Votes in per cent, best first. The rest of the league shares what is left."""
    rows = sorted(rows, key=lambda r: -r[0])[:12]
    if not rows:
        return []
    top = rows[0][0]
    w = [math.exp((v - top) / heat) for v, _ in rows]
    return [(max(1, round(88 * x / sum(w))), who) for x, (_, who) in zip(w, rows)]


def _men(s: Any) -> Dict[str, List[Dict[str, Any]]]:
    """The three questions about players, from this season's numbers."""
    ce = _ce()
    rows = []
    for tid, t in _teams(s).items():
        for p in getattr(t, "roster", None) or []:
            r = (getattr(s, "player_season_stats", None) or {}).get(str(p.id)) or {}
            gp = int(r.get("gp") or 0)
            if gp >= 20 and not _pos(p).startswith("G"):
                rows.append({"p": p, "tid": tid, "d": "D" in _pos(p), "ovr": float(ce._player_ovr(p)), "pay": float(ce._contract_cap_hit_m(p) or 0), "ppg": int(r.get("pts") or 0) / gp,
                             "hard": (int(r.get("hit") or 0) + 0.7 * int(r.get("blk") or 0)) / gp})
    if not rows:
        return {}
    for d in (False, True):                       # where his pay and his points rank among forwards, or among defencemen
        group = [r for r in rows if r["d"] == d]
        for key in ("pay", "ppg"):
            for i, r in enumerate(sorted(group, key=lambda r: r[key])):
                r[f"{key}_at"] = i / max(1, len(group) - 1)
    card = lambda n, r: {"pid": str(r["p"].id), "id": str(r["p"].id), "name": _name(r["p"]), "pos": _pos(r["p"]), "tid": r["tid"], "club": _club(_teams(s)[r["tid"]]), "votes": n}  # noqa: E731
    ask = {
        "best": ([(r["ovr"] + 9 * r["ppg"], r) for r in rows], 2.2),
        "tough": ([(r["ovr"] / 8 + 1.4 * r["hard"], r) for r in rows if r["ovr"] >= 80], 0.6),
        "over": ([(r["pay_at"] - r["ppg_at"] + 0.3 * r["pay_at"], r) for r in rows if r["pay_at"] >= 0.82 and r["ppg_at"] < r["pay_at"] - 0.15], 0.12),
    }
    return {k: [card(n, r) for n, r in _shares(v, heat)[:5]] for k, (v, heat) in ask.items()}


def _scores(s: Any) -> Dict[str, Dict[str, float]]:
    """Every club on the four questions, each on its own scale: only the order counts."""
    from app.sim_engine.league.game_rules import team_fan_confidence
    from services import agent_desk
    from services.club_building import fx

    out: Dict[str, Dict[str, float]] = {k: {} for k in CLUBS}
    for tid, t in _teams(s).items():
        men = [_mood(p) for p in getattr(t, "roster", None) or []]
        room = sum(men) / max(1, len(men))
        # A small taste of its own per club, the same every year: some rinks are simply loved.
        own = lambda k: _rng(s, k, tid).uniform(-1, 1)  # noqa: E731
        out["rink"][tid] = float(team_fan_confidence(t)) + 6 * own("rink")
        out["care"][tid] = 60 * room + 3.0 * float(fx(t, "wing", 0.0)) + 2 * own("care")
        out["coach"][tid] = float(getattr(t, "coach_rating", 75) or 75) + 25 * room + 2 * own("coach")
        out["gm"][tid] = 60 * room + 10 * own("gm")
    st = agent_desk.state(s)
    known = [agent_desk.trust(s, a) for a in _agents(s)]
    if known and st is not None:                  # yours is what you did: agents remember
        room = out["gm"][_uid(s)] - 10 * _rng(s, "gm", _uid(s)).uniform(-1, 1)
        out["gm"][_uid(s)] = room + 80 * (sum(known) / len(known) - agent_desk.START)
    return out


def _agents(s: Any) -> List[str]:
    rel = getattr(s, "agent_relationships", None)
    return [str(k) for k in rel] if isinstance(rel, dict) else []


def _pts(rank: int, n: int) -> float:
    return 1.5 if rank <= 5 else 0.7 if rank <= 10 else -1.5 if rank > n - 5 else -0.7 if rank > n - 10 else 0.0


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "player_poll", None)
    if not isinstance(st, dict):
        st = s.player_poll = {"season": 0, "day": 0, "men": {}, "clubs": {}, "over": None, "wall": None, "log": []}
    return st


def _count(s: Any, st: Dict[str, Any]) -> None:
    men = _men(s)
    if not men:
        return
    was = {k: v["rank"] for k, v in (st.get("clubs") or {}).items()} if st.get("club") == _uid(s) else {}
    clubs: Dict[str, Any] = {}
    fa = {tid: 0.0 for tid in _teams(s)}
    for k, row in _scores(s).items():
        order = sorted(row, key=lambda t: -row[t])
        for i, tid in enumerate(order):
            fa[tid] += _pts(i + 1, len(order))
        clubs[k] = {"rank": order.index(_uid(s)) + 1, "of": len(order), "was": was.get(k), "top": [_club(_teams(s)[t]) for t in order[:3]]}
    for tid, t in _teams(s).items():
        t._poll_fa = round(fa[tid], 1)
    mine = next((m for m in men["over"] if m["tid"] == _uid(s)), None)
    p, _ = _find(s, mine["pid"]) if mine else (None, "")
    st.update(season=_season(s), day=_day(s), club=_uid(s), men=men, clubs=clubs, fa=round(fa.get(_uid(s), 0.0), 1), wall=None, tried=None,
              over={**mine, "what": None, "odds": _sting_odds(p), "at": None, "done": None} if p is not None else None)
    best, worst = _ends(st)
    head = f"The league calls {mine['name']} overrated" if p is not None else f"The players' poll is out: you are {_nth(best['rank'])} for \"{CLUBS[best['key']].lower()}\""
    body = f"Your best result: {_nth(best['rank'])}, {CLUBS[best['key']]}. Your worst: {_nth(worst['rank'])}, {CLUBS[worst['key']]}. Your room has read it too. What do you do?"
    _pop(s, f"out:{_season(s)}", head, body, "See the poll", p, stop=True, tone="warning" if p is not None else "info")
    if men["best"]:
        _wire(s, f"Players' poll: {men['best'][0]['name']} is the best in the world", f"{men['best'][0]['votes']} per cent of the players voted for him." + (f" Most overrated: {men['over'][0]['name']}." if men["over"] else ""))


def _nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _ends(st: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rows = [{"key": k, **v} for k, v in st["clubs"].items()]
    return min(rows, key=lambda r: r["rank"]), max(rows, key=lambda r: r["rank"])


# ------------------------------------------------------------------ what you do with it
def _sting_odds(p: Any) -> int:
    """How often an angry answer comes out of him: a settled man fights back, an unhappy one sulks."""
    return round(100 * max(0.2, min(0.85, 0.15 + 0.8 * _mood(p)))) if p is not None else 0


def _wall_odds(s: Any) -> int:
    """The worst result on the wall only works for a coach the room respects."""
    return round(100 * max(0.2, min(0.85, (float(getattr(_teams(s)[_uid(s)], "coach_rating", 75) or 75) - 58) / 36)))


def _open(s: Any, st: Dict[str, Any]) -> bool:
    return st["season"] == _season(s) and st.get("club") == _uid(s) and str(getattr(s, "phase", "")) == "regular" and _day(s) <= st["day"] + ANSWER


def waiting(s: Any) -> List[str]:
    st = getattr(s, "player_poll", None)
    if not isinstance(st, dict) or not st.get("clubs") or not _open(s, st):
        return []
    return ([] if st["wall"] else ["wall"]) + (["over"] if st["over"] and not st["over"]["what"] and _find(s, st["over"]["pid"])[1] == _uid(s) else [])


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, about, what = state(s), str(body.get("about") or ""), str(body.get("what") or "")
    if about not in waiting(s):
        return {"ok": False, "message": "That is decided."}
    rng = _rng(s, st["season"], about)
    men = list(getattr(_teams(s)[_uid(s)], "roster", None) or [])
    if about == "wall":
        best, worst = _ends(st)
        if what == "best":
            text = f"\"{_nth(best['rank'])}: {CLUBS[best['key']]}\" hangs next to the door. The room likes itself today."
            for p in men:
                _feel(p, 0.02)
            good: Optional[bool] = True
        elif what == "worst":
            good = rng.random() * 100 < _wall_odds(s)
            for p in men:
                if good:
                    _lift(p, 1, 6, "The poll on the wall", f"poll_wall_{st['season']}")
                else:
                    _feel(p, -0.04)
            text = f"\"{_nth(worst['rank'])}: {CLUBS[worst['key']]}\" hangs next to the door. " + ("Nobody says a word, and practice is the hardest of the year." if good else "Somebody tears it down before lunch.")
        elif what == "none":
            good, text = None, "Nothing on the wall. It is a poll."
        else:
            return {"ok": False, "message": "Choose one."}
        st["wall"] = what
        _note(st, good, text)
        return {"ok": True, "message": text}
    o = st["over"]
    p, _ = _find(s, o["pid"])
    if what not in ("defend", "sting"):
        return {"ok": False, "message": "Choose one."}
    gp, pts = _line(s, o["pid"])
    o.update(what=what, at=[gp, pts])
    if what == "defend":
        _feel(p, 0.1)
        text = f"You tell the press they are wrong about {o['name']}. He heard it. Now he has {WATCH} games to prove you right."
        _wire(s, f"\"They are wrong about {o['name']}\"", f"Your answer to the players' poll. He has {pts} points in {gp} games.")
        _note(st, None, text)
        return {"ok": True, "message": text}
    good = rng.random() * 100 < o["odds"]
    if good:
        _lift(p, 3, WATCH, "Called overrated", f"poll_over_{st['season']}")
        text = f"{o['name']} cut the page out and taped it in his stall. He has never skated this hard."
    else:
        _feel(p, -0.15)
        text = f"You said nothing. {o['name']} noticed that as well, and he is hurt."
    o["done"] = True
    _note(st, good, text)
    return {"ok": True, "message": text}


def _note(st: Dict[str, Any], good: Optional[bool], text: str) -> None:
    st["log"] = (st["log"] + [{"season": st["season"], "good": good, "text": text}])[-14:]


# ------------------------------------------------------------------ the year
def tick(s: Any) -> None:
    if str(getattr(s, "phase", "")) != "regular" or _uid(s) not in _teams(s):
        return
    st = state(s)
    if st["season"] != _season(s):
        if DAY <= _day(s) <= DAY + 40:
            _count(s, st)
        return
    o = st["over"]
    if not o or o["what"] != "defend" or o["done"] or st.get("club") != _uid(s):
        return
    p, tid = _find(s, o["pid"])
    if p is None or tid != _uid(s):
        o["done"] = True
        return
    gp, pts = _line(s, o["pid"])
    g0, p0 = o["at"]
    if gp - g0 < WATCH:
        return
    o["done"] = True
    now, old = (pts - p0) / max(1, gp - g0), p0 / max(1, g0)
    good = now > old
    _fans(s, 1.5 if good else -1.5)
    _feel(p, 0.05 if good else -0.05)
    text = f"{o['name']}: {pts - p0} points in {gp - g0} games since you defended him. " + ("You were right, and the league knows it." if good else "The poll was right, and people remind you of it.")
    _note(st, good, text)
    _pop(s, f"proof:{st['season']}", f"{o['name']} proved {'you' if good else 'them'} right", text, "See the poll", p, tone="positive" if good else "warning")


def fa_points(t: Any) -> float:
    """What the last poll does to a free agent's interest in this club."""
    try:
        return float(getattr(t, "_poll_fa", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    if not st.get("clubs") or st.get("club") != _uid(s):
        return {"out": False, "days": max(0, DAY - _day(s)) if str(getattr(s, "phase", "")) in ("preseason", "regular") else None, "log": st["log"][::-1]}
    todo, (best, worst), o = waiting(s), _ends(st), st["over"]
    return {
        "out": True, "season": st["season"], "fresh": st["season"] == _season(s), "days": max(0, st["day"] + ANSWER - _day(s)), "fa": st["fa"],
        "clubs": [{"key": k, "title": CLUBS[k], **st["clubs"][k], "why": FIX[k][0], "fix": FIX[k][1], "tab": FIX[k][2]} for k in CLUBS],
        "men": [{"key": k, "title": MEN[k], "rows": [{**m, "mine": m["tid"] == _uid(s)} for m in st["men"].get(k, [])]} for k in MEN],
        "wall": {"best": {"rank": best["rank"], "title": CLUBS[best["key"]]}, "worst": {"rank": worst["rank"], "title": CLUBS[worst["key"]]}, "odds": _wall_odds(s)} if "wall" in todo else None,
        "over": {**o, "watch": WATCH} if "over" in todo else None,
        "log": st["log"][::-1],
    }
