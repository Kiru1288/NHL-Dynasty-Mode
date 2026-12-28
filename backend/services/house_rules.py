"""House rules: what a club asks of its players away from the puck, and what happens when a star breaks one.

Eight rules, each on or off. Every player has his own view of each one, from his real character. A rule does something
small on the ice, costs or wins morale, and free agents know about it before they sign. Every club has rules.
Sooner or later somebody breaks one. The room watches what you do, and above all whether the star gets the same as the kid.

State: ``session.house_rules`` {"clubs": {team: [rule]}, "respect", "changed", "open", "log", "tick", "seen"}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# key: name, what it does in one line, what a player does when he breaks it, (trouble, team play, kids' growth)
RULES: Dict[str, Tuple[str, str, str, Tuple[float, float, float]]] = {
    "curfew": ("Curfew on the road", "A quarter less trouble off the ice", "came back to the hotel two hours after curfew", (0.75, 1.0, 1.0)),
    "phones": ("No phones in the room", "Slightly better team play", "was on his phone during the coach's talk", (1.0, 1.003, 1.0)),
    "suits": ("Suits on game day", "A little less trouble off the ice", "came to the rink in a tracksuit", (0.9, 1.0, 1.0)),
    "beards": ("Clean-shaven until the playoffs", "A fifth less trouble off the ice", "turned up with a beard and said it is staying", (0.8, 1.0, 1.0)),
    "billets": ("Rookies live with a veteran", "Players 24 and under grow 2% faster", "moved out of the veteran's house without telling anyone", (0.95, 1.0, 1.02)),
    "skate": ("Morning skate is optional", "Fresher legs, slightly worse team play", "skipped a team meeting and called it his optional day", (1.0, 0.998, 1.0)),
    "beer": ("Beer on the flight home", "Good for morale, a quarter more trouble", "went much too far on the flight home", (1.25, 1.0, 1.0)),
    "family": ("Families on one trip a month", "Good for morale, slightly worse team play", "brought six friends on the family trip", (1.0, 0.999, 1.0)),
}
PERKS = ("skate", "beer", "family")
START = ["suits", "curfew"]
WAIT = 30                    # days between two changes
ANSWER = 5                   # days to deal with a man who broke a rule
ACTS = {"sit": ("Sit him one game", 2), "fine": ("Fine him", 1), "drop": ("Let it go", 0)}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _team(s: Any, tid: Optional[str] = None) -> Any:
    return (getattr(s, "team_by_id", None) or {}).get(tid or _uid(s))


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or getattr(p, "name", "") or "Player")


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or 27)
    except (TypeError, ValueError):
        return 27


def _t(p: Any, key: str) -> float:
    try:
        return float(getattr(getattr(p, "traits", None), key, 0.5))
    except (TypeError, ValueError):
        return 0.5


def view(p: Any, rule: str) -> int:
    """1 he likes it, -1 he hates it, 0 he does not mind."""
    age, ego, coach, work = _age(p), _t(p, "ego"), _t(p, "coachability"), _t(p, "work_ethic")
    v = {
        "curfew": 0.9 * (_t(p, "volatility") + ego) - coach - work + (0.15 if age <= 27 else -0.2),
        "phones": 0.7 * _t(p, "media_comfort") + 0.5 * ego - 0.8 * _t(p, "leadership") - 0.4 * work + (0.25 if age <= 24 else 0.0 if age <= 30 else -0.3),
        "suits": 0.9 * ego - 0.7 * coach - 0.4 * _t(p, "leadership") + (0.2 if age <= 24 else -0.05),
        "beards": 0.9 * ego - 0.6 * coach + (-0.05 if age <= 22 else 0.08),
        "billets": (0.6 * _t(p, "introversion") + 0.4 * ego - 0.9 * coach) if age <= 22 else (0.8 * _t(p, "introversion") - 0.9 * _t(p, "leadership") if age >= 30 else 0.0),
        "skate": 0.8 * work + 0.3 * coach - 0.65 + (0.25 if age <= 22 else -0.3 if age >= 30 else 0.0),
        "beer": 0.9 * work + 0.4 * _t(p, "introversion") - 0.75 - (0.25 if age >= 27 else 0.0),
        "family": 0.35 - 0.95 * _t(p, "family_priority") - (0.1 if age >= 28 else -0.05),
    }[rule]
    return -1 if v > 0.34 else 1 if v < -0.34 else 0


def score(p: Any, rules: List[str]) -> int:
    return sum(view(p, r) for r in rules)


def _cpu(s: Any, tid: str) -> List[str]:
    """Every club has its own ways, and they last."""
    r = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|house|{tid}".encode()))
    strict = [k for k in RULES if k not in PERKS]
    return sorted(r.sample(strict, r.choice((1, 2, 2, 3))) + r.sample(list(PERKS), r.choice((0, 1, 1, 2))))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "house_rules", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        clubs = (st or {}).get("clubs") if isinstance(st, dict) else None
        st = {"for": _uid(s), "clubs": clubs or {t: _cpu(s, t) for t in getattr(s, "team_by_id", None) or {}},
              "respect": 60, "changed": None, "open": None, "log": [], "tick": None, "last": None}
        st["clubs"].setdefault(_uid(s), list(START))
        if clubs is None:
            st["clubs"][_uid(s)] = list(START)
        s.house_rules = st
        _stamp(s, st)
    for t in getattr(s, "team_by_id", None) or {}:
        if t not in st["clubs"]:
            st["clubs"][t] = _cpu(s, t)
            _stamp(s, st)
    return st


def _stamp(s: Any, st: Dict[str, Any]) -> None:
    for tid, t in (getattr(s, "team_by_id", None) or {}).items():
        t._house_rules = list(st["clubs"].get(tid) or [])


# ------------------------------------------------------------------ what other systems read
def boosts(s: Any, tid: str) -> Dict[str, float]:
    """For ``coaching_staff.sync_team``. A rule nobody takes seriously does half as much."""
    st = getattr(s, "house_rules", None)
    if not isinstance(st, dict):
        return {"team": 1.0, "kids": 1.0}
    hold = 0.5 + st["respect"] / 100 * 0.5 if tid == _uid(s) else 0.85
    out = {"team": 1.0, "kids": 1.0}
    for r in st["clubs"].get(tid) or []:
        fx = RULES[r][3]
        for key, v in (("team", fx[1]), ("kids", fx[2])):
            out[key] *= 1 + (v - 1) * (hold if v > 1 else 1.0)
    return out


def trouble(s: Any, tid: str) -> float:
    """How often things go wrong off the ice, against a club with no rules (read by drama_events)."""
    st = getattr(s, "house_rules", None)
    if not isinstance(st, dict):
        return 1.0
    hold = st["respect"] / 100 if tid == _uid(s) else 0.7
    out = 1.0
    for r in st["clubs"].get(tid) or []:
        v = RULES[r][3][0]
        out *= 1 + (v - 1) * (hold if v < 1 else 1.0)
    return out


def ask_multiplier(player: Any, team: Any) -> float:
    """A man who likes how you run things takes a little less; one who hates it wants a little more."""
    rules = getattr(team, "_house_rules", None)
    return 1.0 - 0.01 * max(-3, min(3, score(player, rules))) if rules else 1.0


def pull(player: Any, team: Any) -> Tuple[str, float]:
    """One line for his list of reasons, for every club."""
    rules = getattr(team, "_house_rules", None) or []
    n = score(player, rules)
    if abs(n) < 2:
        return "", 0.0
    worst = [RULES[r][0].lower() for r in rules if view(player, r) == (1 if n > 0 else -1)]
    return (f"Likes the house rules: {worst[0]}" if n > 0 else f"Hates the house rules: {worst[0]}"), max(-4.0, min(4.0, 1.5 * n))


# ------------------------------------------------------------------ the season
def _feel(p: Any, d: float) -> None:
    from services.the_room import _feel as feel

    feel(p, d, 0.2, 0.95)


def _tier(p: Any, team: Any) -> int:
    """3 star, 2 regular, 1 kid or spare part: where he stands in this room."""
    men = sorted((x for x in getattr(team, "roster", None) or []), key=_value, reverse=True)
    at = next((i for i, x in enumerate(men) if x is p), 99)
    return 3 if at < 6 else 2 if at < 15 else 1


def _value(p: Any) -> float:
    try:
        return float(p.ovr())
    except Exception:
        return float(getattr(p, "overall", 0) or 0)


def tick(s: Any) -> None:
    st = state(s)
    key = [_season(s), _day(s)]
    if st["tick"] == key:
        return
    st["tick"] = key
    team = _team(s)
    if team is None:
        return
    if st["open"] and (st["open"]["season"] != key[0] or key[1] - st["open"]["day"] >= ANSWER):
        if st["open"]["season"] == key[0]:
            _answer(s, st, "fine", coach=True)
        st["open"] = None
    if str(getattr(s, "phase", "")) != "regular":
        return
    if key[1] % 14 == 0:
        _stamp(s, st)
        for tid, t in (getattr(s, "team_by_id", None) or {}).items():
            rules = st["clubs"].get(tid) or []
            for p in getattr(t, "roster", None) or []:
                n = score(p, rules)
                if n:
                    _feel(p, 0.004 * max(-3, min(3, n)))
    if not st["open"]:
        _maybe_broken(s, st, team, key)


def _maybe_broken(s: Any, st: Dict[str, Any], team: Any, key: List[int]) -> None:
    rules = st["clubs"][_uid(s)]
    if not rules or (st["last"] and st["last"][0] == key[0] and key[1] - st["last"][1] < 21) or key[1] < 10:
        return
    r = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|broken|{key}".encode()))
    if r.random() > 0.012 * len(rules) * (1.6 - st["respect"] / 100):
        return
    from services.lineup_integrity import is_available

    men, w = [], []
    for p in getattr(team, "roster", None) or []:
        if not is_available(p):
            continue
        for rule in rules:
            if rule == "billets" and _age(p) > 22:
                continue
            hate = view(p, rule) < 0 or (rule in PERKS and view(p, rule) > 0)       # a perk is abused by the man who loves it
            men.append((p, rule))
            w.append((3.0 if hate else 0.15) * (0.4 + _t(p, "volatility") + _t(p, "ego")) * (2.0 if _tier(p, team) == 3 else 1.0))
    if not men:
        return
    p, rule = r.choices(men, w)[0]
    tier = _tier(p, team)
    st["last"] = key
    st["open"] = {"season": key[0], "day": key[1], "pid": str(p.id), "name": _name(p), "rule": rule, "tier": tier,
                  "text": f"{_name(p)} {RULES[rule][2]}."}
    who = {3: "He is one of your best players.", 2: "He plays every night.", 1: "He is at the bottom of the line-up."}[tier]
    past = _before(st, key[0])
    _pop(s, f"{key}", f"{_name(p)} broke a house rule", f"{st['open']['text']} {who} {_compare(past, tier)}".strip(), p)


def _before(st: Dict[str, Any], season: int) -> Optional[Dict[str, Any]]:
    return next((x for x in reversed(st["log"]) if x["season"] >= season - 1), None)


def _compare(past: Optional[Dict[str, Any]], tier: int) -> str:
    if past is None:
        return "The room is watching, because this is the first time."
    did = {"sit": "sat out a game", "fine": "was fined", "drop": "got away with it"}[past["act"]]
    return f"Last time, {past['name']} {did}."


def _pop(s: Any, key: str, head: str, body: str, p: Any) -> None:
    try:
        from services.trade_trees import _face
        from services.user_season_alerts import _popup

        _popup(s, f"house:{key}", {"headline": head, "summary": body, "body": body, "source_label": "House rules", "theme": "warning", "event_type": "house_rules", "interrupt_sim": True,
                                   "player_id": str(p.id), "player_name": _name(p), **_face(p), "actions": [{"id": "open_rules", "label": "Decide", "primary": True}]})
    except Exception:
        _log.debug("house rules popup failed", exc_info=True)


def _find(team: Any, pid: str) -> Any:
    return next((p for p in getattr(team, "roster", None) or [] if str(p.id) == pid), None)


def preview(st: Dict[str, Any], what: str) -> Dict[str, Any]:
    """What an answer does, before you give it: the same sums ``_answer`` uses."""
    o, sev = st["open"], ACTS[what][1]
    past = _before(st, o["season"])
    unfair = ""
    if past and past["tier"] < o["tier"] and sev < past["sev"]:
        unfair = f"{past['name']} got it worse, and he matters less to you. The room will notice."
    elif past and past["tier"] > o["tier"] and sev > past["sev"]:
        unfair = f"{past['name']} is a bigger name and got off lighter. The room will notice."
    move = {2: 10, 1: 3, 0: -12}[sev] - (12 if unfair else 0)
    return {"respect": max(0, min(100, st["respect"] + move)) - st["respect"], "unfair": unfair,
            "him": {2: "He is angry", 1: "He shrugs", 0: "He is happy"}[sev]}


def _answer(s: Any, st: Dict[str, Any], what: str, coach: bool = False) -> str:
    o, team = st["open"], _team(s)
    pre, p = preview(st, what), _find(team, o["pid"])
    st["respect"] += pre["respect"]
    if p is not None:
        _feel(p, {"sit": -0.06, "fine": -0.02, "drop": 0.02}[what])
        if what == "sit":
            p._world_conduct_games_remaining = max(1, int(getattr(p, "_world_conduct_games_remaining", 0) or 0))
            p._house_sit = True
    if pre["unfair"]:
        for x in getattr(team, "roster", None) or []:
            if _tier(x, team) < 3:
                _feel(x, -0.02)
    st["log"] = (st["log"] + [{"season": o["season"], "day": o["day"], "name": o["name"], "pid": o["pid"], "rule": o["rule"], "tier": o["tier"], "act": what,
                               "sev": ACTS[what][1], "coach": coach, "unfair": bool(pre["unfair"])}])[-20:]
    st["open"] = None
    done = {"sit": f"{o['name']} sits out the next game.", "fine": f"{o['name']} was fined.", "drop": f"You let {o['name']} off."}[what]
    return done + (" The room says there are two sets of rules." if pre["unfair"] else "")


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if do == "answer":
        if not st["open"] or body.get("what") not in ACTS:
            return {"ok": False, "message": "Nobody is waiting for an answer."}
        return {"ok": True, "message": _answer(s, st, body["what"])}
    if do == "set":
        want = [r for r in RULES if r in set(body.get("rules") or [])]
        old = st["clubs"][_uid(s)]
        if set(want) == set(old):
            return {"ok": False, "message": "Nothing changed."}
        if wait(s, st):
            return {"ok": False, "message": f"The room just learned the last ones. Change them again in {wait(s, st)} days."}
        for p in getattr(_team(s), "roster", None) or []:
            d = score(p, want) - score(p, old)
            if d:
                _feel(p, max(-0.08, min(0.06, 0.025 * d)))
        st["clubs"][_uid(s)], st["changed"] = want, [_season(s), _day(s)]
        _stamp(s, st)
        return {"ok": True, "message": "The new rules are on the wall."}
    return {"ok": False, "message": "Pick a rule first."}


def wait(s: Any, st: Dict[str, Any]) -> int:
    c = st["changed"]
    return max(0, WAIT - (_day(s) - c[1])) if c and c[0] == _season(s) and str(getattr(s, "phase", "")) in ("regular", "playoffs") else 0


def payload(s: Any) -> Dict[str, Any]:
    from services.trade_trees import _face

    st, team = state(s), _team(s)
    men = sorted(getattr(team, "roster", None) or [], key=_value, reverse=True)
    on = st["clubs"][_uid(s)]
    who = {str(p.id): {"id": str(p.id), "name": _name(p), "age": _age(p), **_face(p)} for p in men}
    views = {k: [[str(p.id) for p in men if view(p, k) == v] for v in (1, -1)] for k in RULES}
    o = st["open"]
    return {
        "rules": [{"key": k, "name": r[0], "does": r[1], "on": k in on, "perk": k in PERKS, "likes": views[k][0], "hates": views[k][1]} for k, r in RULES.items()],
        "players": who, "respect": st["respect"], "wait": wait(s, st),
        "open": {**o, "left": max(0, ANSWER - (_day(s) - o["day"])), "acts": [{"key": k, "label": a[0], **preview(st, k)} for k, a in ACTS.items()],
                 "past": _compare(_before(st, o["season"]), o["tier"])} if o else None,
        "log": [{**x, "rule": RULES[x["rule"]][0]} for x in reversed(st["log"][-6:])],
    }
