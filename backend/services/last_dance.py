"""One last year: an old star says in September that this is his final season.

A few men in the league do it every autumn: 36 or older, a real career behind them, a contract that runs out in June.
When he is yours, you choose how he goes:

  tour      a farewell night in every rink. More people come. But he must play every night he can.
  teach     he sits next to one of your kids for a year, and the kid learns
  chase     he wants the Cup and has never been this old: three clubs he would go to, no clause in the way
  quiet     no fuss

When he belongs to somebody else, he comes to your rink one last time and you decide whether you honour him.
At the end of the season he retires, whatever his form (franchise_retirement asks ``leaving``). A new contract signed in
the meantime means he changed his mind.

State: ``session.last_dance`` = {"season", "men": [...], "log": [...]}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

SAYS = 12                 # day of the season on which they talk
ANSWER = 10
MOST = 4
WANTS = {36: 0.25, 37: 0.35, 38: 0.5, 39: 0.6}
LAST_HOME = 10            # the farewell nights that sell out: his last home games
PLANS = {"tour": "Give him a farewell tour", "teach": "Let him teach a kid", "chase": "Find him a Cup team", "quiet": "No fuss"}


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


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _last(n: str) -> str:
    return n.split(" ")[-1]


def _club(t: Any) -> str:
    return str(getattr(t, "name", "") or getattr(t, "abbreviation", "") or "")


def _age(p: Any) -> int:
    return int(getattr(getattr(p, "identity", None), "age", 0) or 0)


def _ovr(p: Any) -> float:
    return float(_ce()._player_ovr(p))


def _pos(p: Any) -> str:
    return str(_ce()._player_pos(p) or "").upper()


def _goalie(p: Any) -> bool:
    return _pos(p).startswith("G")


def _group(p: Any) -> str:
    return "G" if _goalie(p) else "D" if "D" in _pos(p) else "F"


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|last|{k}".encode()))


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None and hasattr(ps, "morale"):
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _fans(s: Any, tid: str, by: float) -> None:
    from services.allstar import _fans as f

    f(s, tid, by)


def _find(s: Any, pid: str) -> Tuple[Any, str]:
    for tid, t in _teams(s).items():
        for lvl in ("roster", "ahl_roster", "injured_reserve"):
            for p in getattr(t, lvl, None) or []:
                if str(getattr(p, "id", "")) == pid:
                    return p, tid
    return None, ""


def _fit(p: Any) -> bool:
    from app.sim_engine.world import injuries as inj

    return inj.injury_games_remaining(p) <= 0 and int(getattr(p, "_world_conduct_games_remaining", 0) or 0) <= 0


def _career(s: Any, p: Any) -> Dict[str, Any]:
    from services.career_outlook import career_outlook

    try:
        o = career_outlook(s, str(p.id))
        return {"totals": o["totals"], "seasons": o["seasons"], "next": next(iter(o.get("milestones") or []), None)}
    except Exception:
        _log.debug("career not read", exc_info=True)
        return {"totals": {}, "seasons": 0, "next": None}


def _worth(s: Any, p: Any) -> float:
    """How big a career it was; under 1.0 nobody holds a press conference."""
    t = _career(s, p)["totals"]
    if not t.get("gp"):                           # his old seasons are not on file (yet): go by the player he still is
        return 1.0 + (_ovr(p) - 83.0) / 100.0
    return t.get("w", 0) / 300.0 if _goalie(p) else max(t.get("gp", 0) / 1000.0, t.get("pts", 0) / (450.0 if _group(p) == "D" else 650.0))


# ------------------------------------------------------------------ the calendar
def _games(s: Any, tid: str) -> List[Any]:
    return [g for g in getattr(s, "schedule", None) or [] if not getattr(g, "is_playoff", False) and tid in (str(g.home_id), str(g.away_id))]


def _last_home(s: Any, tid: str) -> List[int]:
    return sorted(int(g.day) for g in _games(s, tid) if str(g.home_id) == tid)[-LAST_HOME:]


def _last_visit(s: Any, tid: str) -> int:
    """The last time his club plays in your building (0: it does not any more)."""
    return max((int(g.day) for g in _games(s, tid) if str(g.home_id) == _uid(s)), default=0)


# ------------------------------------------------------------------ September
def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "last_dance", None)
    if not isinstance(st, dict):
        st = s.last_dance = {"season": 0, "men": [], "log": []}
    return st


def _begin(s: Any, st: Dict[str, Any]) -> None:
    sy = _season(s)
    st.update(season=sy, men=[], club=_uid(s))
    rows = []
    for tid, t in _teams(s).items():
        for p in getattr(t, "roster", None) or []:
            if _age(p) < 36 or _ovr(p) < 78 or _ce()._contract_expiry_year(p) != sy + 1 or getattr(p, "retired", False):
                continue
            if _rng(s, sy, str(p.id)).random() < WANTS.get(_age(p), 0.75) and (w := _worth(s, p)) >= 1.0:
                rows.append((w, tid, p))
    rows.sort(key=lambda r: -r[0])
    mine = [r for r in rows if r[1] == _uid(s)][:1]
    for _, tid, p in (mine + [r for r in rows if r[1] != _uid(s)])[:MOST]:
        c = _career(s, p)
        m = {"pid": str(p.id), "name": _name(p), "age": _age(p), "pos": _pos(p), "tid": tid, "first": tid, "mine": tid == _uid(s), "plan": None, "clubs": [], "kid": None, "sat": 0,
             "gp0": 0, "honour": None, "asked": False, "over": False, "totals": c["totals"], "seasons": c["seasons"]}
        st["men"].append(m)
        if m["mine"]:
            best = [t for _, t in sorted(((_strength(s, x), x) for x in _teams(s)), reverse=True)][:4]
            m["clubs"] = [] if _uid(s) in best[:3] else [x for x in best if x != _uid(s)][:3]
            m["kid"] = _kid(s, p)
            _pop(s, f"says:{sy}:{m['pid']}", f"{m['name']}: this is my last year", f"He is {m['age']}, and he told you first. {ANSWER} days until he tells the press. How does he go?", "Decide with him", p, True)
        else:
            _wire(s, f"{m['name']} says this is his last season", f"{m['age']} years old{_years(m)}. The {_club(_teams(s)[tid])} will say goodbye in the spring.", tid)


def _years(m: Dict[str, Any]) -> str:
    return f", {m['seasons']} seasons" if m["seasons"] > 1 else ""


def _strength(s: Any, tid: str) -> float:
    men = sorted((_ovr(p) for p in getattr(_teams(s)[tid], "roster", None) or [] if not _goalie(p)), reverse=True)[:14]
    goal = max((_ovr(p) for p in getattr(_teams(s)[tid], "roster", None) or [] if _goalie(p)), default=70.0)
    return (sum(men) / max(1, len(men))) * 0.8 + goal * 0.2


def _kid(s: Any, p: Any) -> Optional[Dict[str, Any]]:
    t = _teams(s).get(_uid(s))
    kids = [x for x in getattr(t, "roster", None) or [] if _age(x) <= 23 and _group(x) == _group(p)]
    k = max(kids, key=lambda x: _ovr(x) + 2 * (23 - _age(x)), default=None)
    return {"id": str(k.id), "name": _name(k)} if k is not None else None


def _wire(s: Any, title: str, text: str, tid: str = "") -> None:
    try:
        from services.gm_career import _wire as w

        w(s, title, text, tid)
    except Exception:
        _log.debug("last dance wire failed", exc_info=True)


def _pop(s: Any, key: str, head: str, body: str, button: str, p: Any = None, stop: bool = False, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"last:{key}", {"headline": head, "summary": body, "body": body, "source_label": "One last year", "theme": tone, "event_type": "last_dance", "interrupt_sim": stop,
                                  **({"player_id": str(p.id), "player_name": _name(p)} if p is not None else {}), "actions": [{"id": "open_last", "label": button, "primary": True}]})
    except Exception:
        _log.debug("last dance popup failed", exc_info=True)


# ------------------------------------------------------------------ what you say
def choices(s: Any, m: Dict[str, Any]) -> List[Dict[str, str]]:
    out = [{"key": "tour", "does": f"His last {LAST_HOME} home games draw bigger crowds. Leave him out once when he is fit, and it goes sour."}]
    if m["kid"]:
        out.append({"key": "teach", "does": f"{_last(m['kid']['name'])} sits next to him all year and is better for it in the spring."})
    if m["clubs"]:
        out.append({"key": "chase", "does": f"He says yes to the {', '.join(_club(_teams(s)[c]) for c in m['clubs'][:-1])} or the {_club(_teams(s)[m['clubs'][-1]])}. Trade him by the deadline, or he feels let down."})
    out.append({"key": "quiet", "does": "He likes that. Nothing else happens."})
    return [{**c, "label": PLANS[c["key"]]} for c in out]


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, what = state(s), str(body.get("what") or "")
    m = next((x for x in st["men"] if x["pid"] == str(body.get("pid") or "") and not x["over"]), None)
    p, tid = _find(s, m["pid"]) if m else (None, "")
    if p is None:
        return {"ok": False, "message": "He is not there any more."}
    if m["mine"]:
        if m["plan"] or tid != _uid(s) or what not in [c["key"] for c in choices(s, m)]:
            return {"ok": False, "message": "That is decided."}
        return {"ok": True, "message": _choose(s, m, p, what)}
    if not m["asked"] or m["honour"] is not None:
        return {"ok": False, "message": "That night is over."}
    m["honour"] = what == "yes"
    if not m["honour"]:
        return {"ok": True, "message": "No ceremony. Two points are two points."}
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier as lift

    lift(p, source="LAST_DANCE", amount=2, reason="A standing ovation on his last visit", duration_games=1, storyline_id=f"last_{m['pid']}_{st['season']}", cause_type="LAST_DANCE", modifier_type="last_dance")
    _fans(s, _uid(s), 1.5)
    from services.bad_blood import _like

    _like(s, tid, 5, f"You honoured {m['name']}")
    return {"ok": True, "message": f"18,000 people will stand up for {m['name']}."}


def _choose(s: Any, m: Dict[str, Any], p: Any, what: str) -> str:
    m["plan"], n = what, m["name"]
    _wire(s, f"{n} says this is his last season", f"{m['age']} years old{_years(m)}." + (" A farewell night in every rink." if what == "tour" else ""), _uid(s))
    if what == "tour":
        _feel(p, 0.12)
        _fans(s, _uid(s), 1.5)
        m["gp0"] = _played(s, m["pid"])
        return f"{n} laughs. \"Don't make me cry in Winnipeg.\" The last {LAST_HOME} home games go on sale."
    if what == "teach":
        _feel(p, 0.06)
        return f"{m['kid']['name']} gets the stall next to {_last(n)}."
    if what == "chase":
        p._last_wish = list(m["clubs"])
        _feel(p, 0.08)
        return f"{n} shakes your hand. \"Get me there by March.\""
    _feel(p, 0.05)
    return f"{n} nods. That is how he wanted it."


# ------------------------------------------------------------------ the year
def _played(s: Any, pid: str) -> int:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    return int(r.get("gp") or 0)


def _done(s: Any, tid: str) -> int:
    return sum(1 for g in _games(s, tid) if int(g.day) < _day(s))


def draw(s: Any, g: Any) -> float:
    """A farewell sells tickets (box_office)."""
    st = getattr(s, "last_dance", None)
    if not isinstance(st, dict) or st.get("season") != _season(s) or str(g.home_id) != _uid(s):
        return 1.0
    for m in st["men"]:
        if m["mine"] and m["plan"] == "tour" and not m["over"] and m["tid"] == _uid(s) and int(g.day) in _last_home(s, _uid(s)):
            return 1.12
        if not m["mine"] and m["honour"] and str(g.away_id) == m["tid"] and int(g.day) == _last_visit(s, m["tid"]):
            return 1.10
    return 1.0


def tick(s: Any) -> None:
    phase = str(getattr(s, "phase", ""))
    if phase not in ("preseason", "regular", "playoffs") or _uid(s) not in _teams(s):
        return
    st = state(s)
    if st["season"] != _season(s):
        if SAYS <= _day(s) <= 60:
            _begin(s, st)
        return
    if st.get("club") != _uid(s):                 # you took another job: he is not your man any more
        for m in st["men"]:
            m["over"] = m["over"] or m["mine"]
        st["club"] = _uid(s)
    for m in st["men"]:
        if m["over"]:
            continue
        p, tid = _find(s, m["pid"])
        if p is None:
            m["over"] = True
            continue
        m["tid"] = tid
        (_my_man if m["mine"] else _their_man)(s, st, m, p, tid)


def _note(s: Any, st: Dict[str, Any], m: Dict[str, Any], good: Optional[bool], text: str) -> None:
    st["log"] = (st["log"] + [{"season": st["season"], "pid": m["pid"], "name": m["name"], "good": good, "text": text}])[-20:]


def _my_man(s: Any, st: Dict[str, Any], m: Dict[str, Any], p: Any, tid: str) -> None:
    from services.gm_career import _days_to_deadline

    if m["plan"] is None:
        if tid != _uid(s):
            m["over"] = True
        elif _day(s) >= SAYS + ANSWER:
            _choose(s, m, p, "quiet")
        return
    if m["plan"] == "chase":
        if tid != _uid(s) and not m.get("sent"):
            m["sent"], p._last_wish = tid, None
            good = tid in m["clubs"]
            _feel(p, 0.25 if good else -0.2)
            if good:
                for x in getattr(_teams(s)[_uid(s)], "roster", None) or []:
                    _feel(x, 0.03)
                _agents(s, 0.04, f"You sent {m['name']} where he wanted to go")
            _note(s, st, m, good, f"You sent {m['name']} to the {_club(_teams(s)[tid])}" + (", as he asked. Agents noticed." if good else ". He had not asked for that."))
        elif tid == _uid(s) and not m.get("late") and _days_to_deadline(s) < 0:
            m["late"], p._last_wish = True, None
            _feel(p, -0.25)
            _agents(s, -0.03, f"You kept {m['name']} from his last chance")
            text = f"The deadline is gone and {m['name']} is still here. He will finish his career without a real chance at the Cup, and he blames you."
            _note(s, st, m, False, text)
            _pop(s, f"late:{st['season']}", f"You did not find {m['name']} a Cup team", text, "See it", p, tone="warning")
        return
    if tid != _uid(s):
        if not m.get("sent"):
            m["sent"] = tid
            if m["plan"] == "tour":
                _fans(s, _uid(s), -4.0)
                _note(s, st, m, False, f"You traded {m['name']} in the middle of his farewell. The fans have not forgiven you.")
        return
    if str(getattr(s, "phase", "")) != "regular":
        return
    if m["plan"] == "tour" and not m["sat"]:
        # He is fit, the club played, and he was not in the line-up.
        gp, done = _played(s, m["pid"]), _done(s, tid)
        if done > m.get("done", done) and gp == m.get("gp", gp) and m.get("fit"):
            m["sat"] = 1
            _feel(p, -0.2)
            _fans(s, tid, -3.0)
            text = f"{m['name']} was fit, and he sat. On his farewell tour. The building booed."
            _note(s, st, m, False, text)
            _pop(s, f"sat:{st['season']}", f"{m['name']} sat out a farewell game", text, "See it", p, tone="warning")
        m["gp"], m["done"], m["fit"] = gp, done, _fit(p)
    nights = _last_home(s, tid)
    if nights and not m.get("eve") and nights[-1] - 1 <= _day(s) <= nights[-1]:
        m["eve"] = True
        c = _career(s, p)
        nxt = c["next"]
        _pop(s, f"eve:{st['season']}", f"{m['name']} plays his last home game", "One more time in front of your fans." + (f" He needs {nxt['left']} more for {nxt['target']} {nxt['stat']}." if nxt and nxt["left"] <= 5 else ""), "See his season", p, True)
    if nights and _day(s) > nights[-1] and not m.get("bye"):
        m["bye"] = True
        gone = _played(s, m["pid"])
        if m["plan"] == "tour" and not m["sat"]:
            _fans(s, tid, 2.0)
            for x in getattr(_teams(s)[tid], "roster", None) or []:
                _feel(x, 0.04)
            _note(s, st, m, True, f"{m['name']} skated one last lap with his stick in the air. {gone} games this year. Nobody left early.")
        elif m["plan"] == "teach":
            _note(s, st, m, True, _taught(s, m))
        else:
            _note(s, st, m, True, f"{m['name']} waved once and walked down the tunnel.")
        row = st["log"][-1]
        _pop(s, f"bye:{st['season']}", f"{m['name']} has played his last home game", row["text"], "See it", p, tone="positive")


def _taught(s: Any, m: Dict[str, Any]) -> str:
    k, tid = _find(s, m["kid"]["id"])
    if k is None or tid != _uid(s):
        return f"{m['name']} taught {m['kid']['name']} all year, and then you let the kid go."
    from app.sim_engine.franchise.meeting_plans import raise_ratings

    got = raise_ratings(k, ("iqm_",), 0.6)
    _feel(k, 0.06)
    return f"{m['kid']['name']} learned a trade from {m['name']}. He reads the game better." + (f" Overall +{got:.1f}." if got >= 0.05 else "")


def _their_man(s: Any, st: Dict[str, Any], m: Dict[str, Any], p: Any, tid: str) -> None:
    if tid == _uid(s):
        return                                    # he came to you: his last year is in your room now
    v = _last_visit(s, tid)
    if v and not m["asked"] and v - 1 <= _day(s) <= v and _fit(p):
        m["asked"] = True
        _pop(s, f"visit:{st['season']}:{m['pid']}", f"{m['name']} plays in your rink for the last time", "Stop the game for a minute and let the building stand up for him? He will play better for it.", "Decide", p, True)
    elif m["asked"] and not m.get("left") and _day(s) > v:
        m["left"] = True
        if m["honour"]:
            _note(s, st, m, True, f"Your fans stood up for {m['name']} of the {_club(_teams(s)[tid])}. His club will remember it.")
        else:
            m["honour"] = False


def _agents(s: Any, by: float, why: str) -> None:
    try:
        from services import agent_desk as a

        for aid in a._pa().AGENT_IDS:
            a.move(s, aid, by, why)
    except Exception:
        _log.debug("agents not told", exc_info=True)


# ------------------------------------------------------------------ June
def leaving(s: Any, p: Any) -> bool:
    """The retirement round asks: did he say it was his last year, and did nobody talk him out of it?"""
    st = getattr(s, "last_dance", None)
    if not isinstance(st, dict) or abs(_season(s) - int(st.get("season") or 0)) > 1:
        return False
    m = next((x for x in st["men"] if x["pid"] == str(getattr(p, "id", ""))), None)
    return m is not None and _ce()._contract_expiry_year(p) <= st["season"] + 1


# ------------------------------------------------------------------ the desk
def waiting(s: Any) -> List[Dict[str, Any]]:
    st = getattr(s, "last_dance", None)
    if not isinstance(st, dict) or st.get("season") != _season(s):
        return []
    return [m for m in st["men"] if not m["over"] and ((m["mine"] and not m["plan"]) or (not m["mine"] and m["asked"] and m["honour"] is None and _day(s) <= _last_visit(s, m["tid"])))]


def payload(s: Any) -> Dict[str, Any]:
    from services.trade_trees import _face

    st, rows, wait = state(s), [], {m["pid"] for m in waiting(s)}
    now = st["season"] == _season(s)
    for m in st["men"] if now else []:
        p, tid = _find(s, m["pid"])
        if p is None:
            continue
        r = (getattr(s, "player_season_stats", None) or {}).get(m["pid"]) or {}
        c = _career(s, p)
        v, nights = _last_visit(s, tid), _last_home(s, tid)
        rows.append({**{k: m[k] for k in ("pid", "name", "age", "pos", "mine", "plan", "honour")}, "seasons": c["seasons"], **_face(p), "name": m["name"], "ovr": round(_ovr(p)), "club": _club(_teams(s).get(tid)), "tid": tid,
                     "abbr": str(getattr(_teams(s).get(tid), "abbreviation", "") or ""), "here": tid == _uid(s), "wait": m["pid"] in wait, "choices": choices(s, m) if m["mine"] and not m["plan"] else [],
                     "plan_label": PLANS.get(m["plan"] or "", ""), "wish": [_club(_teams(s)[x]) for x in m["clubs"]] if m["plan"] == "chase" else [], "kid": (m["kid"] or {}).get("name") if m["plan"] == "teach" else "",
                     "line": {"gp": int(r.get("gp") or 0), "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "w": int(r.get("w") or 0)}, "goalie": _goalie(p),
                     "totals": c["totals"], "next": c["next"], "visit": v - _day(s) if v >= _day(s) else None, "home": sum(1 for d in nights if d >= _day(s)) if tid == _uid(s) else None,
                     "days": max(0, SAYS + ANSWER - _day(s)) if m["mine"] and not m["plan"] else None})
    rows.sort(key=lambda r: (not r["wait"], not r["here"], -(r["totals"].get("pts") or r["totals"].get("w") or 0)))
    return {"men": rows, "log": list(reversed(st["log"])), "early": not now}
