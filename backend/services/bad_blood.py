"""Bad blood: somebody hurts your man, and you choose what happens the next time the two clubs meet.

It starts with something that really happened: a dirty hit the league punished, or an injury from a hit, a slash or a
knee. Before the next meeting you choose. A fight you order is a real fight in that game (gameplay/fights.py): it is in the
box score and in the live game, five minutes each. It also works the other way: when your man hurts one of theirs, they come.

Every club keeps a temperature with you, 0 to 100. Every feud heats it, peace and time cool it. A hot opponent fills
your building.

State: ``session.bad_blood`` = {"for", "season", "seen", "cases", "heat", "open", "log", "n"}.
"""
from __future__ import annotations

import logging
import math
import random
import re
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

DIRTY = re.compile(r"hit|slash|knee on knee|high stick|run into|leg fallen", re.I)
MOST = 5                  # new feuds a season
WAIT = 80                 # days to the next meeting; after that nobody remembers
HOT = 60                  # from here it is bad blood, and the building is full
UP = {"them": 30, "us": 25}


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
    return str(getattr(t, "name", "") or getattr(t, "abbreviation", "") or "them")


def _ovr(p: Any) -> float:
    return float(_ce()._player_ovr(p))


def _goalie(p: Any) -> bool:
    return str(_ce()._player_pos(p) or "").upper().startswith("G")


def _rate(p: Any, *keys: str) -> float:
    from app.sim_engine.franchise.conduct_incidents import _rating_100

    return sum(_rating_100(p, (k,), 50.0) for k in keys) / len(keys)


def _mean(p: Any) -> float:
    """How much he likes the rough stuff."""
    return _rate(p, "phy_aggression", "phy_aggression", "phy_checking")


def _arms(p: Any) -> float:
    return _rate(p, "phy_strength", "phy_balance", "phy_aggression")


def _odds(a: Any, b: Any) -> int:
    """Chance that ``a`` wins the fight, as the fight itself is decided (3 in 10 have no winner)."""
    edge = (_rate(a, "phy_strength") + _rate(a, "phy_balance") - _rate(b, "phy_strength") - _rate(b, "phy_balance")) / 60.0
    return int(round(70 * max(0.1, min(0.9, 0.5 + edge))))


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None and hasattr(ps, "morale"):
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|blood|{k}".encode()))


def _fit(p: Any) -> bool:
    from app.sim_engine.world import injuries as inj

    return not getattr(p, "retired", False) and inj.injury_games_remaining(p) <= 0 and int(getattr(p, "_world_conduct_games_remaining", 0) or 0) <= 0


def _men(t: Any) -> List[Any]:
    return [p for p in getattr(t, "roster", None) or [] if p is not None]


def _find(s: Any, pid: str) -> Tuple[Any, str]:
    for tid, t in _teams(s).items():
        for lvl in ("roster", "ahl_roster", "injured_reserve", "ir"):
            for p in getattr(t, lvl, None) or []:
                if str(getattr(p, "id", "")) == pid:
                    return p, tid
    return None, ""


# ------------------------------------------------------------------ the calendar
def _games(s: Any, tid: str = "") -> List[Any]:
    me = _uid(s)
    return [g for g in getattr(s, "schedule", None) or [] if not getattr(g, "is_playoff", False) and me in (str(g.home_id), str(g.away_id)) and (not tid or tid in (str(g.home_id), str(g.away_id)))]


def _meet(s: Any, tid: str, after: int) -> Optional[Any]:
    g = min((g for g in _games(s, tid) if int(g.day) > after), key=lambda g: int(g.day), default=None)
    return g if g is not None and int(g.day) - after <= WAIT else None


def _last_opponent(s: Any) -> str:
    g = max((g for g in _games(s) if int(g.day) <= _day(s)), key=lambda g: int(g.day), default=None)
    return "" if g is None or _day(s) - int(g.day) > 2 else str(g.away_id if str(g.home_id) == _uid(s) else g.home_id)


# ------------------------------------------------------------------ state
def _count(p: Any) -> int:
    return int(getattr(p, "_world_injury_event_count", 0) or 0)


def _cases(s: Any) -> List[Dict[str, Any]]:
    from app.sim_engine.franchise.conduct_incidents import _get_registry

    return [r for r in (_get_registry(s) or {}).values() if isinstance(r, dict) and r.get("victim")]


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "bad_blood", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        # A new club has its own enemies. What happened before today is not our business.
        st = s.bad_blood = {"for": _uid(s), "season": _season(s), "seen": {str(p.id): _count(p) for p in _men(_teams(s).get(_uid(s)))},
                            "cases": [r["incident_id"] for r in _cases(s)], "heat": {}, "open": [], "log": [], "n": 0}
    if st["season"] != _season(s):
        st.update(season=_season(s), n=0, open=[], heat={t: h * 0.6 for t, h in st["heat"].items() if h * 0.6 >= 5})
    return st


def heat(s: Any, tid: str) -> float:
    st = getattr(s, "bad_blood", None)
    return float(st["heat"].get(str(tid), 0.0)) if isinstance(st, dict) and st.get("for") == _uid(s) else 0.0


def draw(s: Any, g: Any) -> float:
    """What it does to the demand for a home game of yours (box_office)."""
    return 1.0 + 0.10 * heat(s, str(g.away_id)) / 100.0 if str(g.home_id) == _uid(s) else 1.0


def _warm(st: Dict[str, Any], tid: str, by: float) -> None:
    st["heat"][tid] = max(0.0, min(100.0, st["heat"].get(tid, 0.0) + by))


# ------------------------------------------------------------------ it starts
def _open(s: Any, st: Dict[str, Any], side: str, tid: str, villain: Any, victim: Any, text: str, banned: int = 0) -> bool:
    if st["n"] >= MOST or len(st["open"]) >= 2 or any(f["tid"] == tid for f in st["open"]):
        return False
    g = _meet(s, tid, _day(s) + 1)
    if g is None:
        return False
    st["n"] += 1
    _warm(st, tid, UP[side])
    f = {"id": f"{_season(s)}-{st['n']}-{tid}", "side": side, "tid": tid, "club": _club(_teams(s)[tid]), "villain": str(villain.id), "villain_name": _name(villain),
         "victim": str(victim.id), "victim_name": _name(victim), "text": text, "day": _day(s), "meet": int(g.day), "home": str(g.home_id) == _uid(s),
         "home_id": str(g.home_id), "away_id": str(g.away_id), "iso": "", "banned": banned, "plan": None, "man": "", "late": 0}
    st["open"].append(f)
    days = f["meet"] - _day(s)
    if side == "them":
        _pop(s, f["id"], f"{f['villain_name']} hurt {f['victim_name']}", f"{text} You play the {f['club']} again in {days} days. Your men look at you.", "Decide what happens", villain, True)
    else:
        _pop(s, f["id"], f"The {f['club']} want {f['villain_name']}", f"{text} You play them again in {days} days, and they will come for him.", "Decide what happens", villain, True)
    return True


def _pop(s: Any, key: str, head: str, body: str, button: str, p: Any = None, stop: bool = False, tone: str = "warning") -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"blood:{key}", {"headline": head, "summary": body, "body": body, "source_label": "Bad blood", "theme": tone, "event_type": "bad_blood", "interrupt_sim": stop,
                                   **({"player_id": str(p.id), "player_name": _name(p)} if p is not None else {}),
                                   "actions": [{"id": "open_blood", "label": button, "primary": True}]})
    except Exception:
        _log.debug("bad blood popup failed", exc_info=True)


def _look(s: Any, st: Dict[str, Any]) -> None:
    """Did somebody get hurt who should not have been?"""
    me = _teams(s).get(_uid(s))
    mine = {str(p.id): p for p in _men(me)}
    by_name = {_name(p): p for p in mine.values()}
    known = set(st["cases"])
    for r in _cases(s):
        if r["incident_id"] in known:
            continue
        st["cases"] = (st["cases"] + [r["incident_id"]])[-120:]
        villain, tid = _find(s, str(r.get("player_id") or ""))
        if villain is None:
            continue
        ban = int(r.get("games_initial") or 0)
        if tid == _uid(s):
            other = next((t for t in _teams(s).values() if _club(t) == r.get("opponent")), None)
            victim = next((p for p in _men(other) if _name(p) == r["victim"]), None)
            if victim is not None:
                _open(s, st, "us", str(other.team_id), villain, victim, str(r.get("detail") or ""), ban)
        elif r["victim"] in by_name:
            _open(s, st, "them", tid, villain, by_name[r["victim"]], str(r.get("detail") or ""), ban)
    order = sorted(mine.values(), key=_ovr, reverse=True)
    for pid, p in mine.items():
        was, now = st["seen"].get(pid), _count(p)
        st["seen"][pid] = now
        cause = str(getattr(p, "_world_injury_cause", "") or "")
        if was is None or now <= was or not DIRTY.search(cause):
            continue
        tid = _last_opponent(s)
        r = _rng(s, _season(s), pid, now)
        if not tid or r.random() > (0.7 if order.index(p) < 10 else 0.3):
            continue
        rough = [x for x in _men(_teams(s).get(tid)) if not _goalie(x) and _fit(x)]
        if rough:
            villain = r.choices(rough, weights=[max(1.0, _mean(x) - 35.0) ** 2 for x in rough], k=1)[0]
            _open(s, st, "them", tid, villain, p, f"{_name(p)} {cause}. It was {_name(villain)}, and nobody got a penalty.")


# ------------------------------------------------------------------ what you can do
def _fighters(s: Any, villain: Any) -> List[Any]:
    me = [p for p in _men(_teams(s).get(_uid(s))) if not _goalie(p) and _fit(p)]
    tough = sorted(me, key=lambda p: -(_arms(p) - max(0.0, _ovr(p) - 82.0) * 1.5))[:3]
    return sorted(tough, key=lambda p: -_odds(p, villain)) if villain is not None else tough


def choices(s: Any, f: Dict[str, Any]) -> List[Dict[str, Any]]:
    club, v, w = f["club"], _last(f["villain_name"]), _last(f["victim_name"])
    if f["side"] == "them":
        out = [{"key": "fight", "label": "Make him answer for it", "does": "Your man fights him. Win, and the whole team plays better for two games. Lose, and he can be hurt."},
               {"key": "score", "label": "Beat them on the scoreboard", "does": "Your five best skaters are better that night. Lose the game, and the room is let down."},
               {"key": "film", "label": "Send the film to the league", "does": "About an even chance that he is banned for 3 games. If not, they laugh at you."},
               {"key": "peace", "label": "Call their GM", "does": f"He is friendlier when you trade. {w} hates it."}]
        return [c for c in out if c["key"] != "film" or not f["banned"]]
    return [{"key": "stand", "label": f"{v} fights, and it is over", "does": "One fight. Win or lose, they respect him after it. He can be hurt."},
            {"key": "sorry", "label": f"{v} calls and says sorry", "does": f"They let it go. Your tough men roll their eyes, and the {club} are friendlier when you trade."},
            {"key": "sit", "label": "Leave him out that night", "does": "He is safe. He is unhappy, and you play without him."}]


NOBODY = {"them": "Nobody did a thing. Your men will remember that.", "us": "They are free to hunt him."}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    f = next((x for x in st["open"] if x["id"] == str(body.get("id") or "") and not x["plan"]), None)
    key = str(body.get("what") or "")
    if f is None or key not in [c["key"] for c in choices(s, f)]:
        return {"ok": False, "message": "That is over."}
    villain, vt = _find(s, f["villain"])
    if key == "fight":
        man = next((p for p in _fighters(s, villain) if str(p.id) == str(body.get("man") or "")), None)
        if man is None:
            return {"ok": False, "message": "Choose who fights him."}
        f["man"], f["man_name"] = str(man.id), _name(man)
    f["plan"] = key
    v, w, tid = f["villain_name"], f["victim_name"], f["tid"]
    if key == "film":
        if _rng(s, "film", f["id"]).random() < 0.5 and villain is not None:
            from app.sim_engine.franchise.conduct_incidents import create_on_ice_discipline_incident as ban

            inc = ban(s, player=villain, team_id=vt, reason_id="illegal_check_to_head", reason_label="Illegal hit", games=3)
            text = f"Hurt {w} of the {_club(_teams(s)[_uid(s)])}. The league saw it on film."
            row = next((r for r in _cases(s) if r["incident_id"] == inc["incident_id"]), None)
            if row is not None:
                row.update(detail=text, victim=w, opponent=_club(_teams(s)[_uid(s)]))
            st["cases"].append(inc["incident_id"])
            for p in _men(_teams(s)[_uid(s)]):
                _feel(p, 0.02)
            return _close(s, st, f, True, f"The league watched it twice. {v} is banned for 3 games.")
        _warm(st, tid, 10)
        for p in _men(_teams(s)[_uid(s)]):
            _feel(p, -0.02)
        return _close(s, st, f, False, f"The league says it was a hockey play. {v} laughs about it in the papers.")
    if key in ("peace", "sorry"):
        _warm(st, tid, -30)
        _like(s, tid, 8 if key == "peace" else 5, "You ended the bad blood")
        hurt = [_find(s, f["victim"])[0]] if key == "peace" else []
        for p in [x for x in hurt if x is not None]:
            _feel(p, -0.08)
        for p in _men(_teams(s)[_uid(s)]):
            if not _goalie(p) and _mean(p) >= 68:
                _feel(p, -0.03)
        return _close(s, st, f, True, f"You and the GM of the {f['club']} agree: it stops here." + (f" {_last(w)} walks out of your office without a word." if key == "peace" else ""))
    say = {"fight": f"{f.get('man_name')} nods. He has been waiting for you to ask.", "score": "It goes on the board: win this one.",
           "stand": f"{v} says he will be ready.", "sit": f"{v} does not play that night. He hates it."}[key]
    return {"ok": True, "message": say}


def _like(s: Any, tid: str, by: float, why: str) -> None:
    try:
        from services import gm_powers as g

        g._adjust_relation(s, g.state(s), tid, by, why)
    except Exception:
        _log.debug("gm relation not moved", exc_info=True)


def _close(s: Any, st: Dict[str, Any], f: Dict[str, Any], good: Optional[bool], text: str) -> Dict[str, Any]:
    st["open"] = [x for x in st["open"] if x is not f]
    st["log"] = (st["log"] + [{"season": _season(s), "tid": f["tid"], "club": f["club"], "side": f["side"], "villain": f["villain_name"], "victim": f["victim_name"], "good": good, "text": text}])[-20:]
    return {"ok": True, "message": text}


# ------------------------------------------------------------------ the night
def tick(s: Any) -> None:
    if str(getattr(s, "phase", "")) != "regular" or _uid(s) not in _teams(s):
        return
    st = state(s)
    for f in list(st["open"]):
        if _day(s) > f["meet"]:
            _after(s, st, f)
        elif _day(s) >= f["meet"] - 1 and not f.get("ready"):
            _before(s, st, f)
    _look(s, st)


def _before(s: Any, st: Dict[str, Any], f: Dict[str, Any]) -> None:
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier as lift

    f["ready"] = True
    me = _teams(s)[_uid(s)]
    villain, vt = _find(s, f["villain"])
    if f["plan"] == "score":
        for p in sorted((p for p in _men(me) if not _goalie(p) and _fit(p)), key=_ovr, reverse=True)[:5]:
            lift(p, source="BAD_BLOOD", amount=2, reason=f"Wants this one badly against the {f['club']}", duration_games=1, storyline_id=f"blood_{f['id']}", cause_type="BAD_BLOOD", modifier_type="bad_blood")
    elif f["plan"] == "fight" and villain is not None:
        man, mt = _find(s, f["man"])
        if man is not None and mt == _uid(s):
            man._answer_to = f["villain"]
    elif f["side"] == "us" and villain is not None and vt == _uid(s):
        if f["plan"] == "sit":
            villain._world_conduct_games_remaining = max(1, int(getattr(villain, "_world_conduct_games_remaining", 0) or 0))
            villain._house_sit = True
            _feel(villain, -0.05)
        else:                                     # he stands up himself, or they find him anyway
            them = [p for p in _men(_teams(s).get(f["tid"])) if not _goalie(p) and _fit(p)]
            if them and (f["plan"] == "stand" or _rng(s, "hunt", f["id"]).random() < 0.6):
                man = max(them, key=lambda p: _arms(p) - max(0.0, _ovr(p) - 82.0) * 1.5)
                f["man"], f["man_name"] = str(man.id), _name(man)
                man._answer_to = f["villain"]
    if f["plan"] is None:
        _pop(s, f"{f['id']}:eve", f"The {f['club']} are next", (f"{f['villain_name']} is on the other bench, and you have said nothing." if f["side"] == "them" else f"They want {f['villain_name']}, and you have said nothing."), "Last chance to decide", villain, True)
        f["ready"] = False if _day(s) < f["meet"] - 1 else True


def _after(s: Any, st: Dict[str, Any], f: Dict[str, Any]) -> None:
    from services.outdoor_games import _find_result

    g = _find_result(s, {"home_id": f["home_id"], "away_id": f["away_id"], "iso": "?", "day": f["meet"]})
    man, mt = _find(s, f["man"]) if f["man"] else (None, "")
    if g is None:
        if _day(s) - f["meet"] > 3:
            if man is not None:
                man._answer_to = None
            _close(s, st, f, None, "The game was never played.")
        return
    me = _men(_teams(s)[_uid(s)])
    hg, ag = int(g.get("home_score", g.get("home_goals", 0)) or 0), int(g.get("away_score", g.get("away_goals", 0)) or 0)
    won = (hg > ag) == f["home"]
    score = f"You {'won' if won else 'lost'} {max(hg, ag)}-{min(hg, ag)}."
    v, w, club = f["villain_name"], f["victim_name"], f["club"]
    bout = next((b for b in g.get("fights") or [] if f["man"] and {str(b.get("home_player_id")), str(b.get("away_player_id"))} == {f["man"], f["villain"]}), None)
    if man is not None:
        man._answer_to = None
    if f["man"] and bout is None:
        # One of the two did not dress. It waits for the next meeting, once.
        nxt = _meet(s, f["tid"], _day(s))
        if nxt is not None and not f["late"] and f["plan"]:
            f.update(meet=int(nxt.day), home=str(nxt.home_id) == _uid(s), home_id=str(nxt.home_id), away_id=str(nxt.away_id), late=1, ready=False)
            _pop(s, f"{f['id']}:late", f"{v} was not there", f"There was no fight. It waits until you meet the {club} again.", "See it")
            return
        _close(s, st, f, None, f"{v} and {f.get('man_name') or 'your man'} never met on the ice. It fizzled out.")
        return
    good: Optional[bool]
    if f["side"] == "them" and f["plan"] == "fight":
        mine = "home" if f["home"] else "away"
        res = str(bout.get("winner"))
        good = True if res == mine else None if res == "draw" else False
        word = {True: "beat", None: "fought", False: "lost to"}[good]
        text = f"{f['man_name']} {word} {v}. {score}"
        for p in me:
            _feel(p, {True: 0.05, None: 0.02, False: -0.02}[good])
        victim = _find(s, f["victim"])[0]
        if victim is not None:
            _feel(victim, 0.08 if good is not False else 0.03)
        if good:
            from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier as lift

            for p in me:
                if not _goalie(p):
                    lift(p, source="BAD_BLOOD", amount=1, reason=f"{_last(f['man_name'])} stood up for the team", duration_games=2, storyline_id=f"blood_{f['id']}_after", cause_type="BAD_BLOOD", modifier_type="bad_blood")
            text += " Your team plays better for two games."
        elif good is False:
            text += _bruise(s, man, f, 0.4)
        _warm(st, f["tid"], -10)
    elif f["side"] == "them" and f["plan"] == "score":
        good = won
        for p in me:
            _feel(p, 0.05 if won else -0.04)
        text = f"{score} " + (f"{v} goes home with nothing. {_last(w)} kept the puck." if won else f"{v} waved at your bench on the way off.")
        _warm(st, f["tid"], -10 if won else 10)
    elif f["side"] == "them":
        good = False
        for p in me:
            _feel(p, -0.04)
        victim = _find(s, f["victim"])[0]
        if victim is not None:
            _feel(victim, -0.08)
        text = f"{score} {NOBODY['them']}"
    elif bout is not None:
        villain = _find(s, f["villain"])[0]
        res, mine = str(bout.get("winner")), "home" if f["home"] else "away"
        good = True if res == mine else None if res == "draw" else False
        text = f"{v} {({True: 'beat', None: 'fought', False: 'lost to'})[good]} {f['man_name']}. {score}"
        if good is False and villain is not None:
            text += _bruise(s, villain, f, 0.35 if f["plan"] == "stand" else 0.6)
        if f["plan"] == "stand":
            text += " It is over."
            _warm(st, f["tid"], -35)
            for p in me:
                _feel(p, 0.02)
    else:
        good = True
        text = f"{score} " + (f"{v} watched from the stands." if f["plan"] == "sit" else f"They let {v} be.")
        _warm(st, f["tid"], -15 if f["plan"] == "sit" else -5)
    _close(s, st, f, good, text)
    _pop(s, f"{f['id']}:done", text.split(". ")[0] + ("" if text.split(". ")[0].endswith(".") else "."), text, "See your enemies", man if f["side"] == "them" else None, tone="positive" if good else "info" if good is None else "warning")


def _bruise(s: Any, p: Any, f: Dict[str, Any], odds: float) -> str:
    """The man who lost the fight can be out for a while."""
    if p is None or not _fit(p):
        return ""
    r = _rng(s, "hurt", f["id"])
    if r.random() >= odds:
        return ""
    from app.sim_engine.world import injuries as inj

    n = r.randint(2, 7)
    inj.force_injury(p, "minor" if n <= 4 else "moderate", n, source="fight", label="Broken hand" if n > 4 else "Bruised hand")
    st = state(s)
    if str(p.id) in st["seen"]:
        st["seen"][str(p.id)] = _count(p)
    return f" {_last(_name(p))} hurt his hand and misses {n} games."


# ------------------------------------------------------------------ the desk
def waiting(s: Any) -> List[Dict[str, Any]]:
    st = getattr(s, "bad_blood", None)
    return [f for f in st["open"] if not f["plan"]] if isinstance(st, dict) and st.get("for") == _uid(s) else []


def _card(s: Any, pid: str, name: str) -> Dict[str, Any]:
    from services.trade_trees import _face

    p, _ = _find(s, pid)
    return {"id": pid, "name": name, **(_face(p) if p is not None else {}), "ovr": round(_ovr(p)) if p is not None else None, "pos": str(_ce()._player_pos(p) or "") if p is not None else ""}


def payload(s: Any) -> Dict[str, Any]:
    st, rows = state(s), []
    for f in st["open"]:
        villain, _ = _find(s, f["villain"])
        men = _fighters(s, villain) if f["side"] == "them" and villain is not None and not f["plan"] else []
        plan = next((c["label"] for c in choices(s, f) if c["key"] == f["plan"]), "")
        rows.append({**f, "in": max(0, f["meet"] - _day(s)), "villain_card": _card(s, f["villain"], f["villain_name"]), "victim_card": _card(s, f["victim"], f["victim_name"]),
                     "choices": choices(s, f), "plan_label": plan, "nobody": NOBODY[f["side"]],
                     "fighters": [{**_card(s, str(p.id), _name(p)), "odds": _odds(p, villain)} for p in men]})
    foes = [{"tid": t, "name": _club(_teams(s)[t]), "abbr": str(getattr(_teams(s)[t], "abbreviation", "") or ""), "heat": round(h), "next": int(g.day) - _day(s) if (g := _meet(s, t, _day(s))) else None}
            for t, h in sorted(st["heat"].items(), key=lambda r: -r[1]) if t in _teams(s) and h >= 5]
    return {"open": rows, "foes": foes[:8], "hot": HOT, "log": list(reversed(st["log"]))}
