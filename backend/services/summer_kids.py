"""College and undrafted players in the July market.

The best players nobody drafted become free agents on opening day. An entry-level deal pays everybody the
same, so there is no bidding: a player says yes to a club that gives him what he wants, and rivals sign a few of
them every market day. Whoever is left when camp opens takes an AHL deal.

State: ``league._summer_kids`` {"season", "men": {player id: {"group", "from", "wish"}}}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

PER_GROUP = 14
PER_DAY = 2
FIRST_CPU_DAY = 2
SETTLES_ON = 5              # after this many market days he stops being picky
WISHES = ("spot", "win", "grow")
SAYS = {"spot": "Wants a club with room in the lineup", "win": "Wants to win", "grow": "Wants a club that develops young players"}
GROUPS = {"college": "College", "undrafted": "Undrafted"}


def _ce():
    from services import contract_economy as ce

    return ce


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random("|".join([str(getattr(s, "session_id", "")), "summer-kids", str(_season(s)), *map(str, k)]))


def book(league: Any) -> Dict[str, Dict[str, Any]]:
    return dict((getattr(league, "_summer_kids", None) or {}).get("men") or {})


def is_kid(league: Any, player: Any) -> bool:
    return str(getattr(player, "id", "") or "") in ((getattr(league, "_summer_kids", None) or {}).get("men") or {})


def _score(p: Any) -> float:
    from services.junior_age_rule import _pot

    return 0.5 * _ce()._player_ovr(p) + 0.5 * _pot(p)


def _undrafted(s: Any) -> Dict[str, List[Tuple[float, str, Any]]]:
    """Everybody past the draft whom no club owns: 20 in North America, 22 in Europe."""
    from services.junior_age_rule import _owner_index

    ce, L = _ce(), s.sim.league
    own = _owner_index(L)
    out: Dict[str, List[Tuple[float, str, Any]]] = {"college": [], "undrafted": []}

    def add(p: Any, code: str, club: str) -> None:
        if id(p) in own or getattr(p, "retired", False) or getattr(p, "drafted", False):
            return
        if getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None):
            return
        age = ce._player_age(p)
        if not ((22 if code.startswith("EU_") else 20) <= age <= 24) or not ce.is_elc_eligible(p):
            return
        out["college" if code == "NCAA" else "undrafted"].append((_score(p), club, p))

    for b in getattr(L, "development_leagues", None) or []:
        for tm in b.get("teams") or []:
            for p in tm.get("players") or []:
                add(p, str(b.get("league_code") or ""), str(tm.get("name") or ""))
    for p in list(getattr(L, "free_agents", None) or []):
        if (getattr(p, "_fa_wire_tags", None) or {}).get("origin") == "undrafted":
            add(p, "CHL", str(getattr(p, "_left_junior", "") or "Junior"))
    for rows in out.values():
        rows.sort(key=lambda r: -r[0])
    return out


def open_market(s: Any) -> int:
    """Opening day: move them onto the free agent list. Once per summer."""
    L = s.sim.league
    if int((getattr(L, "_summer_kids", None) or {}).get("season") or 0) == _season(s):
        return 0
    ce = _ce()
    men: Dict[str, Dict[str, Any]] = {}
    for group, rows in _undrafted(s).items():
        for _, club, p in rows[:PER_GROUP]:
            ce._remove_from_unsigned_pools(L, p)
            L.free_agents = [*(getattr(L, "free_agents", None) or []), p]
            p.undrafted, p.ufa_exclusive, p.current_league_id = True, False, "FA"
            p._fa_wire_tags = {"origin": group, "preferred_deals": ["elc"]}
            meta = dict(getattr(p, "_franchise_assignment", None) or {})
            meta.update({"overseas": False, "level": "ufa", "fa_origin": group, "club": club})
            p._franchise_assignment = meta
            men[str(p.id)] = {"group": group, "from": club, "wish": _rng(s, p.id).choice(WISHES)}
    L._summer_kids = {"season": _season(s), "men": men}
    return len(men)


def _fits(s: Any, p: Any, rec: Dict[str, Any], offers: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    from services.college_race import _bucket, _fit

    b = _bucket(p)
    return {t: 0.8 * _fit(o, rec["wish"], b) + 0.2 * _rng(s, p.id, t).random() for t, o in offers.items()}


def _offers(s: Any) -> Dict[str, Dict[str, float]]:
    """What each club can show a young player. Kept for the market day: every row on the board asks."""
    from services.college_race import _offers as every_club

    key = (_season(s), int(getattr(s, "fa_market_day", 0) or 0))
    kept = getattr(s, "_kid_offers", None)
    if not kept or kept[0] != key:
        kept = s._kid_offers = (key, every_club(s))
    return kept[1]


def answer(s: Any, p: Any) -> Optional[Dict[str, Any]]:
    """What he tells the user today, and what the deal is."""
    rec = book(s.sim.league).get(str(getattr(p, "id", "") or ""))
    if rec is None:
        return None
    day, uid = int(getattr(s, "fa_market_day", 0) or 0), str(s.user_team_id)
    try:
        yes = day >= SETTLES_ON or _fits(s, p, rec, _offers(s)).get(uid, 0.0) >= 0.40
    except Exception:
        _log.debug("fit failed", exc_info=True)
        yes = True
    deal = _ce().build_elc_contract(_season(s))
    return {"yes": yes, "wish": SAYS[rec["wish"]], "aav_m": round(float(deal.get("aav_m") or 0), 3), "years": int(deal.get("years") or 3),
            "from": rec["from"], "group": rec["group"]}


def _find(L: Any, pid: str) -> Any:
    return next((p for p in getattr(L, "free_agents", None) or [] if str(getattr(p, "id", "")) == pid), None)


def _sign(s: Any, p: Any, team: Any) -> bool:
    from services.college_race import _sign as sign

    if not sign(s, p, team):
        return False
    (s.sim.league._summer_kids["men"]).pop(str(p.id), None)
    return True


def sign_user(s: Any, pid: str) -> Dict[str, Any]:
    p = _find(s.sim.league, str(pid))
    a = answer(s, p) if p is not None else None
    if a is None:
        return {"ok": False, "reason": "This player already signed somewhere else."}
    name = _ce()._player_name(p)
    if not a["yes"]:
        return {"ok": False, "reason": f"{name} said no for now. {a['wish']}. Ask again in a few days."}
    team = (getattr(s, "team_by_id", None) or {}).get(str(s.user_team_id))
    slots = _ce().validate_contract_slots(team, s.sim.league, additional=1)
    if not slots.get("ok"):
        return {"ok": False, "reason": "You have no contract spots left."}
    if not _sign(s, p, team):
        return {"ok": False, "reason": "The deal could not be filed."}
    s.timeline.append(f"SIGNING: {name} ({a['from']}) signs an entry-level deal with you and reports to the AHL.")
    return {"ok": True, "name": name, "text": f"{name} signs for {a['years']} years and starts in the AHL.", **a}


def tick(s: Any, days: int = 1) -> List[Dict[str, Any]]:
    """Rivals sign a few a day, best players first. Returns rows shaped like the market's own signings."""
    L, ce = s.sim.league, _ce()
    if not book(L):
        return []
    today, uid = int(getattr(s, "fa_market_day", 0) or 0), str(s.user_team_id)
    out: List[Dict[str, Any]] = []
    offers = _offers(s)
    for day in range(max(FIRST_CPU_DAY, today - days + 1), today + 1):
        rng = _rng(s, "day", day)
        men = [(p, r) for p, r in ((_find(L, pid), r) for pid, r in book(L).items()) if p is not None]
        men.sort(key=lambda x: -(_score(x[0]) + rng.uniform(0, 14)))
        for p, rec in men[:PER_DAY]:
            fits = _fits(s, p, rec, offers)
            for t in sorted((t for t in fits if t != uid), key=lambda t: -(fits[t] + rng.uniform(0, 0.5))):
                team = s.team_by_id.get(t)
                deal = answer(s, p) or {}
                if team is None or not _sign(s, p, team):
                    continue
                out.append({"team_id": t, "team_name": str(getattr(team, "name", "") or t), "team_abbrev": ce._team_abbrev(team), "player_id": str(p.id),
                            "name": ce._player_name(p), "position": ce._player_pos(p), "overall": round(ce._player_ovr(p)), "aav_m": deal.get("aav_m") or 0.9,
                            "years": deal.get("years") or 3, "day": day, "source": "entry_level"})
                break
    if out:
        log = getattr(s, "cpu_fa_signings", None)
        if not isinstance(log, dict):
            log = s.cpu_fa_signings = {"signings": []}
        log.setdefault("signings", []).extend(out)
    return out


def close_market(s: Any) -> int:
    """Camp opens: whoever is left takes an AHL deal with the club that has room."""
    from services.junior_age_rule import _pick_org_for, _sign_minor

    L, n = s.sim.league, 0
    rng = _rng(s, "close")
    for pid in book(L):
        p = _find(L, pid)
        if p is None:
            continue
        team = _pick_org_for(L, "ahl", rng)
        if team is not None and _sign_minor(p, team, L, _season(s), "ahl", 2):
            n += 1
        else:
            p._fa_wire_tags = {"origin": "junior_aged_out", "preferred_deals": ["ahl", "echl"]}
    if getattr(L, "_summer_kids", None):
        L._summer_kids["men"] = {}
    return n
