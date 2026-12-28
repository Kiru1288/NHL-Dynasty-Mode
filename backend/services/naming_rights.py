"""The name on the building: three companies a year want it. Money for the building fund against what your fans think of the sign.

* ``safe``: a dull, honest name for steady money.   * ``loud``: the most money, a silly name, and a company that may go broke.
* ``proud``: little money, and your fans love it.
The name is used everywhere the live game says or shows the building. One deal at a time; walking out early costs a year's pay.

State: ``session.naming`` = {"for", "season", "offers", "deal": {"kind", "name", "money", "years", "left", "paid", "risk"} | None, "past"}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List

_log = logging.getLogger(__name__)

NAMES = {
    "safe": ("Northline Insurance Arena", "Harbour & Hale Centre", "Evergrain Place", "Calloway Steel Arena", "Brightmoor Trust Arena", "Lakeshore Mutual Centre", "Pinnock Freight Arena", "Oakhurst Savings Centre"),
    "loud": ("Big Dill Pickle Dome", "Crumbly's Biscuit Barn", "ZoomZap Energy Cage", "Mister Mattress Arena", "Wobbly Jelly Bowl", "Uncle Gordo's Taco Fort", "Sock Bonanza Centre", "Fizzpop Freeze Palace"),
    "proud": ("{city} Memorial Arena", "{city} Veterans Gardens", "Old Rink Road Arena", "{city} Founders Hall", "Pond Hockey Hall", "{city} Community Gardens"),
}
KIND = {"safe": {"money": 1.2, "years": (6, 10), "fans": 0.0, "risk": 0.01}, "loud": {"money": 2.4, "years": (3, 6), "fans": -4.0, "risk": 0.12}, "proud": {"money": 0.4, "years": (5, 10), "fans": 3.0, "risk": 0.0}}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _team(s: Any) -> Any:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}.get(_uid(s))


def _index(s: Any) -> float:
    try:
        from services.league_operations import _cap_index

        return max(0.5, float(_cap_index(s) or 1.0))
    except Exception:
        return 1.0


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "naming", _uid(s), *salt))))


def _old_name(s: Any) -> str:
    try:
        from services import legacy_hall as lh

        name = str(((lh.current_identity(s, _uid(s)) or {}).get("arena") or {}).get("name") or "")
    except Exception:
        name = ""
    return name or f"{getattr(_team(s), 'city', '') or 'Home'} Arena"


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "naming", None)
    if not isinstance(st, dict) or st["for"] != _uid(s):         # a new job is a new building
        st = s.naming = {"for": _uid(s), "season": 0, "offers": [], "deal": None, "past": []}
    return st


def _offers(s: Any, st: Dict[str, Any]) -> List[Dict[str, Any]]:
    rng, city, idx, out = _rng(s, _season(s)), str(getattr(_team(s), "city", "") or "City"), _index(s), []
    used = {p["name"] for p in st["past"]}
    for k, K in KIND.items():
        pool = [n.format(city=city) for n in NAMES[k]]
        name = rng.choice([n for n in pool if n not in used] or pool)
        out.append({"id": k, "kind": k, "name": name, "money": round(K["money"] * idx * rng.uniform(0.85, 1.2), 1), "years": rng.randint(*K["years"]), "fans": K["fans"], "shaky": K["risk"] > 0.05})
    return out


def _fund(s: Any, by: float = 0.0) -> float:
    from services import club_building as cb

    c = cb.ensure(s)["clubs"].get(_uid(s))
    if c is None:
        return 0.0
    c["fund"] = round(max(0.0, c["fund"] + by), 2)
    return c["fund"]


def _fans(s: Any, by: float) -> None:
    try:
        from services.gm_powers import _effects

        if by:
            _effects(s, _uid(s), "", {"fan_confidence": by})
    except Exception:
        _log.debug("naming fans failed", exc_info=True)


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"naming:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Arena name", "theme": "success" if good else "info", "event_type": "naming",
                                                 "actions": [{"id": "open_naming", "label": "See the offers"}]})
    except Exception:
        _log.debug("naming popup failed", exc_info=True)


def _end(st: Dict[str, Any], season: int, why: str) -> None:
    d = st["deal"]
    st["past"] = [{"name": d["name"], "from": d["since"], "to": season, "why": why}, *st["past"]][:10]
    st["deal"] = None


def tick(s: Any) -> None:
    if _team(s) is None or str(getattr(s, "phase", "")) not in ("preseason", "regular"):
        return
    st = _state(s)
    if st["season"] == _season(s):
        return
    first, st["season"], d = st["season"] == 0, _season(s), st["deal"]
    if d and d["paid"] != _season(s):
        if d["left"] <= 0:
            _end(st, _season(s), "It ran out")
            _pop(s, "out", f"{d['name']} needs a new name", "The deal has run out. Three companies want the sign.", True)
        elif _rng(s, _season(s), "broke").random() < KIND[d["kind"]]["risk"]:
            _end(st, _season(s), "The company went broke")
            _pop(s, "broke", f"The company behind {d['name']} is broke", "The money stops and the sign comes down. Other companies are calling.", False)
        else:
            d["left"], d["paid"] = d["left"] - 1, _season(s)
            _fund(s, d["money"])
    st["offers"] = _offers(s, st)
    if first and st["deal"] is None:
        _pop(s, "first", "Companies want to name your arena", "Three offers are on your desk. The money goes into your building fund.", True)


def name_for(s: Any, tid: str) -> str:
    """The sponsor's name when this club has sold it, else ''."""
    st = getattr(s, "naming", None)
    return st["deal"]["name"] if isinstance(st, dict) and st["for"] == str(tid) and st["deal"] else ""


def payload(s: Any) -> Dict[str, Any]:
    st = _state(s)
    return {"open": bool(st["offers"]), "name": name_for(s, _uid(s)) or _old_name(s), "old": _old_name(s), "deal": st["deal"], "offers": st["offers"], "past": st["past"], "fund": round(_fund(s), 1), "season": _season(s)}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = _state(s), str(body.get("do") or "")
    if do == "sign":
        o = next((o for o in st["offers"] if o["id"] == str(body.get("id") or "")), None)
        if o is None:
            raise ValueError("That offer is gone.")
        if st["deal"]:
            raise ValueError("Your building already has a name for sale. End that deal first.")
        st["deal"] = {"kind": o["kind"], "name": o["name"], "money": o["money"], "years": o["years"], "left": o["years"] - 1, "paid": _season(s), "since": _season(s), "shaky": o["shaky"]}
        st["offers"] = [x for x in st["offers"] if x is not o]
        _fund(s, o["money"])
        _fans(s, o["fans"])
        return {"ok": True, "message": f"Welcome to {o['name']}. ${o['money']}M is in the building fund."}
    if do == "leave":
        d = st["deal"]
        if not d:
            raise ValueError("There is no deal to end.")
        if d["left"] > 0 and _fund(s) < d["money"]:
            raise ValueError(f"Leaving early costs ${d['money']}M, and the building fund does not have it.")
        if d["left"] > 0:
            _fund(s, -d["money"])
        _end(st, _season(s), "You ended it")
        return {"ok": True, "message": f"The sign is down. It is {_old_name(s)} again."}
    raise ValueError("Unknown action.")
