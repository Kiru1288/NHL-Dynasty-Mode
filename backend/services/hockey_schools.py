"""Hockey schools: a club builds one somewhere in the world, and its kids grow up with the club's sweater on.

Every season a school puts one to three kids into that year's draft class. They are a bit better than they would have
been (a lot, where hockey is small), their own club knows their real ceiling, and for the rest of their career they
like that club: they want to play there and ask for less. Computer clubs open schools too, with the same rules and money.

State: ``session.schools`` = {"season", "all": [{"team", "place", "since", "kids": [{"id", "name", "year"}]}]}.
A kid carries ``player._school`` = {"team_id", "city"}. Money comes from the building fund (club_building).
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

# key: city, country as players carry it, how big hockey is there (3 big, 2 middle, 1 small)
PLACES = {
    "brandon": ("Brandon", "Canada", 3), "duluth": ("Duluth", "USA", 3), "ornskoldsvik": ("Örnsköldsvik", "Sweden", 3), "tampere": ("Tampere", "Finland", 3),
    "pardubice": ("Pardubice", "Czechia", 3), "trencin": ("Trenčín", "Slovakia", 2), "zug": ("Zug", "Switzerland", 2), "cologne": ("Cologne", "Germany", 2),
    "riga": ("Riga", "Latvia", 2), "herning": ("Herning", "Denmark", 2), "oslo": ("Oslo", "Norway", 2), "villach": ("Villach", "Austria", 2),
    "tomakomai": ("Tomakomai", "Japan", 1), "sheffield": ("Sheffield", "UK", 1), "seoul": ("Seoul", "South Korea", 1), "harbin": ("Harbin", "China", 1),
}
COST = {3: 6.0, 2: 4.5, 1: 3.0}                 # $M before the cap index
LIFT = {3: 2.0, 2: 5.0, 1: 10.0}                # points on a kid's ceiling
FLOOR = {3: (78, 84), 2: (76, 84), 1: (74, 86)} # a school never sends a kid with less than this ceiling
READY = (62, 66)                                # and he can play: at least this overall in his draft year
KIDS = {3: 3, 2: 3, 1: 2}                       # most kids a season, reached after that many seasons
MAX_SCHOOLS, CPU_START, CPU_MOST = 2, 6, 16
WANT, ASK = 7.0, 0.94


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "school", *salt))))


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "schools", None)
    if not isinstance(st, dict):
        st = s.schools = {"season": None, "all": []}
    return st


def _cost(s: Any, place: str) -> float:
    from services.club_building import _index

    return round(COST[PLACES[place][2]] * _index(s), 1)


def _club(s: Any, tid: str) -> Optional[Dict[str, Any]]:
    from services.club_building import ensure

    return ensure(s)["clubs"].get(tid)


# ------------------------------------------------------------------ the kids
def _pool(s: Any, land: str) -> List[Any]:
    """Kids from one country who can be drafted for the first time next summer (a season's draft carries the next year), best ceiling first."""
    from services.families import _class

    out = []
    for p in _class(s):
        if int(getattr(p, "first_draft_eligible_year", 0) or 0) != _season(s) + 1 or getattr(p, "_school", None) or getattr(p, "nhl_rights_team_id", None):
            continue
        if str(getattr(p.identity, "birth_country", "") or "") == land and _ce()._player_age(p) <= 19:
            out.append(p)
    return sorted(out, key=lambda p: (-_pot(p), str(p.id)))


def _pot(p: Any) -> float:
    from app.sim_engine.progression.potential import read_player_potential99

    return float(read_player_potential99(p) or 0.0)


def _raise(p: Any, by: float, floor: float, ready: float) -> None:
    from app.sim_engine.entities.player import persist_recomputed_ovr
    from app.sim_engine.progression.potential import write_player_potential99

    from services.real_nhl_roster_importer import align_attribute_ovr_to_target

    if _ce()._player_ovr(p) < ready:
        align_attribute_ovr_to_target(p, ready / 99.0)
        persist_recomputed_ovr(p)
        now = _ce()._player_ovr(p)
        p.season_start_ovr = p._season_start_ovr = int(round(now))
        p.overall = float(round(now))
        for stale in ("_prospect_cached_ovr_0_1", "_prospect_season_plan"):
            if hasattr(p, stale):
                setattr(p, stale, None)
    new = min(97.0, max(_pot(p) + by, floor))
    write_player_potential99(p, round(new))
    prof, r = getattr(p, "development_profile", None), getattr(p, "ratings", None)
    if isinstance(prof, dict):
        prof["expected_ceiling"] = new / 99.0
        prof["maximum_ceiling"] = max(float(prof.get("maximum_ceiling") or 0), min(0.99, new / 99.0 + 0.02))
    if isinstance(r, dict) and r.get("dev_ceiling") is not None:
        r["dev_ceiling"] = float(max(float(r["dev_ceiling"]), min(99.0, new + 2.0)))
    p.season_start_potential = int(round(new))


def _enrol(s: Any, x: Dict[str, Any], n: int) -> List[Any]:
    """The school's kids of this season: real prospects, but not always the very best of the country."""
    city, land, size = PLACES[x["place"]]
    pool = [p for p in _pool(s, land)]
    rng = _rng(s, x["team"], x["place"], _season(s), len(x["kids"]))
    good = pool[: max(n, min(len(pool), 6 + len(pool) // 3))]
    got = rng.sample(good, min(n, len(good)))
    for p in got:
        _raise(p, LIFT[size] + rng.uniform(-1.0, 1.5), rng.uniform(*FLOOR[size]), rng.uniform(*READY))
        p._school = {"team_id": x["team"], "city": city}
        x["kids"].append({"id": str(p.id), "name": _ce()._player_name(p), "year": _season(s)})
    x["kids"] = x["kids"][-40:]
    if got:
        try:
            from services.franchise_sim import _bump_draft_board_revision

            _bump_draft_board_revision(s)
        except Exception:
            _log.debug("draft board not refreshed", exc_info=True)
    return got


def _open(s: Any, tid: str, place: str) -> Dict[str, Any]:
    x = {"team": tid, "place": place, "since": _season(s), "kids": []}
    _state(s)["all"].append(x)
    _enrol(s, x, 1)
    return x


def tick(s: Any) -> None:
    """Once a season, on the first day of the regular season: new kids, and computer clubs build."""
    if str(getattr(s, "phase", "")) != "regular" or int(getattr(s, "calendar_cursor", 0) or 0) < 1:
        return
    st, T = _state(s), _teams(s)
    if st["season"] == _season(s):
        return
    first = st["season"] is None
    st["season"] = _season(s)
    me = _uid(s)
    new = []
    for x in st["all"]:
        if x["team"] not in T or x["since"] >= _season(s):
            continue
        got = _enrol(s, x, min(KIDS[PLACES[x["place"]][2]], 1 + _season(s) - x["since"]))
        if x["team"] == me:
            new += [(p, PLACES[x["place"]][0]) for p in got]
    rng = _rng(s, "cpu", _season(s))
    clubs = [t for t in sorted(T) if t != me and not any(x["team"] == t for x in st["all"])]
    rng.shuffle(clubs)
    n = CPU_START if first else 2
    for tid in clubs:
        if n <= 0 or sum(x["team"] != me for x in st["all"]) >= CPU_MOST:
            break
        c = _club(s, tid)
        free = [p for p in PLACES if not any(x["place"] == p for x in st["all"]) or rng.random() < 0.15]
        place = rng.choice(free or list(PLACES))
        if c is None or (not first and c["fund"] < _cost(s, place)):
            continue
        if not first:
            c["fund"] = round(c["fund"] - _cost(s, place), 1)
        _open(s, tid, place)
        n -= 1
    if new:
        try:
            from services.user_season_alerts import _popup

            names = [_ce()._player_name(p) for p, _ in new]
            who = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
            body = f"{who} {'is' if len(names) == 1 else 'are'} in this year's draft class. You know their real ceiling, and they already like your club."
            _popup(s, f"school:{_season(s)}", {"headline": f"{len(names)} kid{'s' * (len(names) != 1)} from your school in the draft", "summary": body, "body": body, "source_label": "Hockey schools", "theme": "success",
                                               "event_type": "school", "actions": [{"id": "open_school", "label": "Open Hockey schools"}]})
        except Exception:
            _log.debug("school popup failed", exc_info=True)


# ------------------------------------------------------------------ what it means later
def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def pull(player: Any, team: Any) -> tuple:
    """Read by player_destination_factors."""
    x = getattr(player, "_school", None)
    return (f"He learned hockey at your school in {x['city']}", WANT) if isinstance(x, dict) and x["team_id"] == _tid(team) else ("", 0.0)


def shift(s: Any, team_id: Any, pid: Any) -> float:
    """A club takes its own school's kid about a third sooner than the list says: it has watched him for years."""
    return 0.4 if any(x["team"] == str(team_id) and any(k["id"] == str(pid) for k in x["kids"]) for x in (getattr(s, "schools", None) or {}).get("all", ())) else 0.0


def ask_multiplier(player: Any, team: Any) -> float:
    x = getattr(player, "_school", None)
    return ASK if isinstance(x, dict) and x["team_id"] == _tid(team) else 1.0


def draft_notes(s: Any) -> Dict[str, str]:
    """Prospect id -> one line for the draft screens. Only the club that runs the school knows the ceiling."""
    out: Dict[str, str] = {}
    T, me = _teams(s), _uid(s)
    from services.families import _class

    ids = {k["id"]: x for x in _state(s)["all"] for k in x["kids"]}
    if not ids:
        return out
    for p in _class(s):
        x = ids.get(str(p.id))
        if x:
            city = PLACES[x["place"]][0]
            out[str(p.id)] = f"Your school in {city}. Real ceiling {round(_pot(p))}" if x["team"] == me else f"{getattr(T.get(x['team']), 'name', '')} school in {city}"
    return out


# ------------------------------------------------------------------ the desk
def _find(s: Any) -> Dict[str, Any]:
    from services.families import _class

    out = {str(p.id): (p, "", "Prospect") for p in _class(s)}
    for p in getattr(getattr(s.sim, "league", None), "free_agents", None) or []:
        out[str(p.id)] = (p, "", "Free agent")
    for tid, t in _teams(s).items():
        for a, name in (("prospect_pool", "Prospect"), ("echl_roster", "ECHL"), ("ahl_roster", "AHL"), ("roster", "NHL")):
            for p in getattr(t, a, None) or []:
                out[str(p.id)] = (p, tid, name)
    return out


def payload(s: Any) -> Dict[str, Any]:
    from services.trade_trees import _face as photo

    st, T, me, ce = _state(s), _teams(s), _uid(s), _ce()
    c = _club(s, me) or {}
    fund = float(c.get("fund") or 0.0)
    at = _find(s) if any(x["team"] == me for x in st["all"]) else {}

    def kid(k: Dict[str, Any]) -> Dict[str, Any]:
        got = at.get(k["id"])
        if not got:
            return {**k, "where": "Out of hockey"}
        p, tid, level = got
        club = getattr(T.get(tid), "name", "")
        where = f"In this year's draft" if k["year"] == _season(s) and not tid else f"{club}, {level}" if tid else "Not drafted" if level == "Prospect" else level
        return {**k, "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "pot": round(_pot(p)), "where": where, "mine": tid == me, "face": photo(p)}

    mine = [x for x in st["all"] if x["team"] == me]
    taken = {x["place"] for x in mine}
    left = MAX_SCHOOLS - len(mine)
    sizes = {3: "Big hockey country", 2: "Middle hockey country", 1: "Small hockey country"}
    return {
        "fund": fund, "left": left, "max": MAX_SCHOOLS,
        "mine": [{"place": x["place"], "city": PLACES[x["place"]][0], "land": PLACES[x["place"]][1], "since": x["since"], "next": min(KIDS[PLACES[x["place"]][2]], 2 + _season(s) - x["since"]),
                  "kids": [kid(k) for k in reversed(x["kids"])]} for x in mine],
        "groups": [{"name": sizes[z], "lift": round(LIFT[z]), "kids": KIDS[z], "cost": round(_cost(s, next(k for k, v in PLACES.items() if v[2] == z)), 1),
                    "places": [{"key": k, "city": v[0], "land": v[1]} for k, v in PLACES.items() if v[2] == z and k not in taken]} for z in (3, 2, 1)],
        "rivals": sorted(({"club": getattr(T.get(x["team"]), "name", ""), "city": PLACES[x["place"]][0], "land": PLACES[x["place"]][1], "kids": len(x["kids"])} for x in st["all"] if x["team"] != me), key=lambda r: r["club"]),
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, me, do, place = _state(s), _uid(s), str(body.get("do") or ""), str(body.get("place") or "")
    if place not in PLACES:
        raise ValueError("Pick a place first.")
    city = PLACES[place][0]
    mine = [x for x in st["all"] if x["team"] == me]
    if do == "close":
        if not any(x["place"] == place for x in mine):
            raise ValueError("You have no school there.")
        st["all"] = [x for x in st["all"] if not (x["team"] == me and x["place"] == place)]
        return {"ok": True, "message": f"The school in {city} is closed. Its old pupils still like you."}
    if do != "open":
        raise ValueError("Unknown action.")
    if any(x["place"] == place for x in mine):
        raise ValueError("You already have a school there.")
    if len(mine) >= MAX_SCHOOLS:
        raise ValueError(f"You can run {MAX_SCHOOLS} schools. Close one first.")
    c, cost = _club(s, me), _cost(s, place)
    if c is None or c["fund"] < cost:
        raise ValueError(f"The building fund has ${(c or {}).get('fund', 0):.1f}M, and this costs ${cost:.1f}M.")
    c["fund"] = round(c["fund"] - cost, 1)
    x = _open(s, me, place)
    k = f" The first pupil, {x['kids'][0]['name']}, is in this year's draft class." if x["kids"] else ""
    return {"ok": True, "message": f"Your school in {city} is open.{k}"}
