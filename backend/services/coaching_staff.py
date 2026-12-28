"""Behind the bench: head coaches and their staffs, for all clubs.

Every club carries a head coach and three assistants (power play, penalty kill, goalies). They
are hired, get results, end up on the hot seat, get fired and turn up somewhere else.

What a staff changes, and nothing else:
  head coach   bench       -> club strength, about a third of what one good summer of roster work does
               develop     -> how fast players 24 and under grow
               motivate    -> how much a change of coach lifts the room, and morale each month
  assistants   pp / pk     -> power-play and penalty-kill chances
               goalies     -> goalie form and young goalies' growth
A new voice helps for 25 games and fades out. CPU clubs play by the same rules as the user.

State: ``session.coaching``. The engine reads plain numbers off the team (``_coach_edge``,
``_staff_*_mult``); ``sync_team`` is the only place that writes them.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

VERSION = 1
SEATS = ("head", "pp", "pk", "gk")
SEAT_LABEL = {"head": "Head coach", "pp": "Power-play coach", "pk": "Penalty-kill coach", "gk": "Goalie coach"}
STYLES = {
    "attack": ("Attack", "Pushes the pace and lets his defence join the rush."),
    "structure": ("Structure", "Protects the middle first. Low-event hockey."),
    "teacher": ("Teacher", "Plays the kids and lives with their mistakes."),
    "motivator": ("Motivator", "The room will skate through a wall for him."),
    "balanced": ("Balanced", "Matches the plan to the roster he has."),
}
BUMP_GAMES = 25
MAX_INTERVIEWS = 6           # a season
POOL_MIN = 14

# Who stood behind each bench when the 2026-27 season opened: (name, age, bench, develop, motivate, style)
OPENING = {
    "ANA": ("Joel Quenneville", 68, 88, 76, 80, "balanced"), "BOS": ("Marco Sturm", 48, 79, 80, 79, "structure"),
    "BUF": ("Lindy Ruff", 66, 82, 76, 80, "attack"), "CGY": ("Ryan Huska", 51, 77, 82, 77, "teacher"),
    "CAR": ("Rod Brind'Amour", 56, 92, 82, 94, "structure"), "CHI": ("Jeff Blashill", 53, 73, 82, 74, "teacher"),
    "COL": ("Jared Bednar", 54, 91, 80, 85, "attack"), "CBJ": ("Rick Bowness", 71, 82, 75, 88, "structure"),
    "DAL": ("Glen Gulutzan", 55, 83, 77, 78, "attack"), "DET": ("Todd McLellan", 59, 82, 77, 78, "balanced"),
    "EDM": ("Mike Babcock", 63, 84, 72, 66, "structure"), "FLA": ("Paul Maurice", 59, 92, 77, 93, "structure"),
    "LAK": ("Peter Laviolette", 62, 84, 74, 84, "attack"), "MIN": ("John Hynes", 51, 83, 80, 80, "structure"),
    "MTL": ("Martin St. Louis", 51, 82, 91, 90, "teacher"), "NSH": ("Andrew Brunette", 53, 77, 78, 78, "attack"),
    "NJD": ("Sheldon Keefe", 46, 83, 78, 76, "balanced"), "NYI": ("Peter DeBoer", 58, 88, 74, 78, "structure"),
    "NYR": ("Mike Sullivan", 58, 88, 75, 84, "attack"), "OTT": ("Travis Green", 56, 80, 81, 82, "structure"),
    "PHI": ("Rick Tocchet", 62, 82, 78, 85, "structure"), "PIT": ("Dan Muse", 44, 79, 86, 81, "teacher"),
    "SJS": ("Ryan Warsofsky", 39, 78, 87, 81, "teacher"), "SEA": ("Lane Lambert", 62, 76, 75, 75, "structure"),
    "STL": ("Jim Montgomery", 57, 86, 80, 84, "attack"), "TBL": ("Jon Cooper", 59, 95, 83, 92, "balanced"),
    "TOR": ("Jim Hiller", 57, 79, 76, 77, "structure"), "UTA": ("Andre Tourigny", 52, 80, 85, 86, "motivator"),
    "VAN": ("Manny Malhotra", 46, 77, 87, 83, "teacher"), "VGK": ("Ryan Craig", 44, 79, 81, 82, "balanced"),
    "WSH": ("Spencer Carbery", 45, 90, 87, 88, "attack"), "WPG": ("Scott Arniel", 64, 84, 77, 80, "structure"),
}
FREE_2026 = (
    ("Bruce Cassidy", 61, 90, 78, 78, "structure"), ("Craig Berube", 61, 83, 73, 86, "motivator"),
    ("Kris Knoblauch", 48, 85, 80, 80, "balanced"), ("John Tortorella", 68, 82, 78, 84, "motivator"),
    ("Patrick Roy", 61, 79, 78, 86, "motivator"), ("Dean Evason", 62, 80, 78, 84, "structure"),
    ("Adam Foote", 55, 74, 76, 78, "structure"), ("D.J. Smith", 49, 76, 80, 84, "motivator"),
)
_FIRST = ("Marc", "Joakim", "Tyler", "Derek", "Pascal", "Mikko", "Brent", "Anders", "Cody", "Luc", "Trevor", "Petr", "Grant", "Neil",
          "Stefan", "Wade", "Colin", "Jarmo", "Kirk", "Benoit", "Shawn", "Lars", "Darcy", "Milan", "Owen", "Rene", "Curtis", "Vince")
_LAST = ("Lachance", "Berglund", "Hargrove", "Pelletier", "Rautio", "Stanton", "Kowalchuk", "Lindqvist", "Desrosiers", "Maddock", "Novotny",
         "Whitlock", "Gagne", "Farrell", "Halonen", "Brandvold", "Cormier", "Tomasek", "Rourke", "Vasko", "Ellingson", "Thibault", "McAdam",
         "Sandvik", "Prentice", "Laframboise", "Yaremko", "Dahlgren", "Beaudry", "Kettler", "Osterman", "Vanek", "Marchetti", "Holloway",
         "Kivela", "Rasmussen", "Trudel", "Bergeron", "Pollard", "Sorokin", "Hartwell", "Nyman", "Gauthier", "Duchene", "Macklem", "Ruzicka",
         "Tremblay", "Ostrow", "Lindholm", "Carver", "Weller", "Zelenka", "Fraser", "Aucoin")
_FROM = ("AHL head coach", "AHL head coach", "junior head coach", "NHL assistant", "college head coach", "head coach in Sweden", "head coach in Switzerland")


# ------------------------------------------------------------------ small helpers
def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _tname(t: Any) -> str:
    return str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}").strip()


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _rng(s: Any, *salt: Any) -> random.Random:
    key = "|".join(str(x) for x in (getattr(s, "session_id", "") or _uid(s), _season(s), *salt))
    return random.Random(zlib.crc32(key.encode()))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _poss(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _iso(s: Any) -> str:
    cal = getattr(s, "nhl_calendar", None) or []
    i = min(max(0, _day(s)), len(cal) - 1) if cal else -1
    return str((cal[i] or {}).get("iso") or "") if i >= 0 else ""


def _say(s: Any, title: str, text: str, team_id: str = "") -> None:
    from services import gm_powers

    gm_powers._wire(s, title, text, team_id)
    st = s.coaching
    st["log"] = ([{"season": _season(s), "day": _day(s), "iso": _iso(s), "title": title, "text": text, "team_id": team_id}] + st["log"])[:60]


def _popup(s: Any, key: str, headline: str, body: str, tone: str = "warning") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"coach:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Behind the bench", "theme": tone,
                                              "event_type": "coaching", "summer": str(getattr(s, "phase", "")) != "regular",
                                              "actions": [{"id": "open_coaches", "label": "Open Coaches"}]})
    except Exception:
        _log.debug("coach popup failed", exc_info=True)


# ------------------------------------------------------------------ people
def overall(c: Dict[str, Any], seat: Optional[str] = None) -> int:
    """How good he is in the chair he sits in."""
    r = c["r"]
    if (seat or c.get("seat") or "head") == "head":
        return round(0.55 * r["bench"] + 0.20 * r["develop"] + 0.25 * r["motivate"])
    return round(0.75 * r[seat or c["seat"]] + 0.25 * r["develop"])


def market_salary(c: Dict[str, Any], seat: str) -> float:
    o = overall(c, seat)
    if seat == "head":
        return round(1.2 + max(0, o - 68) * 0.16 + (0.5 if c.get("cups") else 0), 1)
    return round(0.35 + max(0, o - 68) * 0.03, 2)


def _person(st: Dict[str, Any], rng: random.Random, seat: str, *, name: str = "", age: int = 0, level: float = 74.0,
            ratings: Optional[Tuple[int, int, int]] = None, style: str = "", origin: str = "", used: Optional[set] = None) -> Dict[str, Any]:
    st["next_id"] += 1
    if not name:
        used = used if used is not None else _names(st)
        for _ in range(40):
            name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
            if name not in used:
                break
        used.add(name)
    g = lambda m, sd=5.0: int(round(_clamp(rng.gauss(m, sd), 52, 95)))
    r = {"bench": g(level), "develop": g(level + 1), "motivate": g(level), "pp": g(level - 4), "pk": g(level - 4), "gk": g(level - 12)}
    if ratings:
        r["bench"], r["develop"], r["motivate"] = ratings
    if seat != "head":
        r[seat] = g(level + 4)
        r["bench"] = g(level - 5)
    c = {"id": f"C{st['next_id']}", "name": name, "age": age or rng.randint(38, 61), "seat": seat, "r": r,
         "style": style or rng.choice(tuple(STYLES)), "origin": origin, "salary": 0.0, "years": 0, "w": 0, "l": 0, "otl": 0,
         "base": [0, 0, 0], "career": [0, 0, 0], "cups": 0, "jobs": [], "interim": False, "since": None, "games_at_hire": 0, "notes": []}
    c["salary"] = market_salary(c, seat)
    return c


def _names(st: Dict[str, Any]) -> set:
    out = {c["name"] for c in st["pool"]}
    for club in st["clubs"].values():
        out |= {c["name"] for c in club.values() if c}
    return out


def ensure(s: Any) -> Dict[str, Any]:
    st = getattr(s, "coaching", None)
    if isinstance(st, dict) and st.get("v") == VERSION and st.get("clubs"):
        for tid, t in _teams(s).items():
            if tid not in st["clubs"]:
                _new_club(s, st, tid, t)  # expansion
        return st
    st = {"v": VERSION, "clubs": {}, "pool": [], "log": [], "requests": [], "next_id": 0, "interviews": {}, "dead": [], "fired_by_user": 0,
          "reviewed": None, "last_review_day": -99}
    s.coaching = st
    real = str(getattr(s, "player_universe", "") or ("real_nhl" if any(str(getattr(p, "id", "")).startswith("NHL_") for t in _teams(s).values() for p in getattr(t, "roster", None) or []) else "")) == "real_nhl"
    for tid, t in _teams(s).items():
        _new_club(s, st, tid, t, real=real)
    taken = _names(st)
    rng = _rng(s, "pool")
    if real and _season(s) <= 2026:
        for nm, age, b, d, m, sty in FREE_2026:
            if nm not in taken:
                st["pool"].append(_person(st, rng, "head", name=nm, age=age, ratings=(b, d, m), style=sty, origin="former NHL head coach"))
    _fill_pool(s, st, rng)
    for tid, t in _teams(s).items():
        sync_team(s, tid)
    return st


def _new_club(s: Any, st: Dict[str, Any], tid: str, t: Any, real: bool = False) -> None:
    rng = _rng(s, "club", tid)
    used = _names(st)
    live = getattr(t, "coach", None)
    first = _season(s) <= 2026
    if tid == _uid(s):
        rating = int(_clamp(float(getattr(t, "coach_rating", 78) or 78), 66, 84))
        arch = str(getattr(s, "coach_archetype", "") or "").lower()
        style = ("teacher" if "dev" in arch or "teach" in arch else "structure" if "def" in arch or "struct" in arch
                 else "attack" if "agg" in arch or "att" in arch or "off" in arch else "motivator" if "cult" in arch or "lead" in arch or "play" in arch else "balanced")
        head = _person(st, rng, "head", name=str(getattr(s, "head_coach_name", "") or "Head Coach"), level=rating, style=style,
                       ratings=(rating, rating + (6 if style == "teacher" else 0), rating + (6 if style == "motivator" else 0)))
    elif real and first and _abbr(t) in OPENING:
        nm, age, b, d, m, sty = OPENING[_abbr(t)]
        if nm in used or nm == str(getattr(s, "head_coach_name", "") or ""):
            nm = ""
        head = _person(st, rng, "head", name=nm, age=age, ratings=(b, d, m), style=sty)
    else:
        nm = str(getattr(live, "name", "") or "")
        head = _person(st, rng, "head", name="" if nm in used else nm, level=float(getattr(t, "coach_rating", 78) or 78) * 0.6 + 32)
    club = {"head": head}
    st["clubs"][tid] = club
    for seat in ("pp", "pk", "gk"):
        club[seat] = _person(st, rng, seat, level=73, origin="NHL assistant")
    for seat, c in club.items():
        c["years"] = rng.randint(2, 4) if seat == "head" else rng.randint(1, 3)
        c["since"] = _season(s)


def _fill_pool(s: Any, st: Dict[str, Any], rng: random.Random) -> None:
    used = _names(st)
    while len([c for c in st["pool"] if c["seat"] == "head"]) < POOL_MIN:
        st["pool"].append(_person(st, rng, "head", level=rng.choice((70, 73, 76, 79)), origin=rng.choice(_FROM), used=used))
    for seat in ("pp", "pk", "gk"):
        while len([c for c in st["pool"] if c["seat"] == seat]) < 4:
            st["pool"].append(_person(st, rng, seat, level=rng.choice((68, 73, 78)), origin=rng.choice(_FROM), used=used))


# ------------------------------------------------------------------ what the engine reads
def _record(s: Any) -> Dict[str, Dict[str, Any]]:
    from services import bench_buzz_features as bb

    return bb._team_records(s, bb._regular_games(s))


def bump_left(c: Dict[str, Any], gp: int) -> float:
    if c.get("games_at_hire") is None or not c.get("midseason"):
        return 0.0
    return _clamp(1.0 - (gp - int(c["games_at_hire"])) / float(BUMP_GAMES), 0.0, 1.0)


def effects(club: Dict[str, Any], gp: int = 0) -> Dict[str, float]:
    h = club["head"]
    lift = bump_left(h, gp) * (0.0045 + 0.00012 * (h["r"]["motivate"] - 75))
    edge = _clamp((h["r"]["bench"] - 80) * 0.0006, -0.009, 0.009)
    return {
        "edge": round(1.0 + edge + max(0.0, lift), 5),
        "dev": round(1.0 + _clamp((h["r"]["develop"] - 79) * 0.004, -0.06, 0.06), 4),
        "pp": round(1.0 + _clamp((club["pp"]["r"]["pp"] - 77) * 0.0025, -0.045, 0.045), 4),
        "pk": round(1.0 - _clamp((club["pk"]["r"]["pk"] - 77) * 0.0025, -0.045, 0.045), 4),  # opponents' power play
        "gk_form": round(1.0 - _clamp((club["gk"]["r"]["gk"] - 77) * 0.0006, -0.010, 0.010), 5),  # goals against
        "gk_dev": round(1.0 + _clamp((club["gk"]["r"]["gk"] - 77) * 0.004, -0.06, 0.06), 4),
    }


def sync_team(s: Any, tid: str, gp: Optional[int] = None) -> None:
    st = s.coaching
    t = _teams(s).get(tid)
    club = st["clubs"].get(tid)
    if t is None or not club:
        return
    h = club["head"]
    fx = effects(club, int(gp if gp is not None else st.get("gp", {}).get(tid, 0)))
    from services.practice_plan import boosts

    b = boosts(s, tid)
    from services.house_rules import boosts as house

    hr = house(s, tid)
    b = {**b, "team": b["team"] * hr["team"], "kids": b["kids"] * hr["kids"]}
    from services.club_building import fx as room

    fx.update(edge=fx["edge"] * b["team"] * room(t, "edge"), pp=fx["pp"] * b["pp"], pk=fx["pk"] * b["pk"], dev=fx["dev"] * b["kids"] * room(t, "skills"))
    t._coach_edge, t._staff_dev_mult, t._staff_pp_mult = fx["edge"], fx["dev"], fx["pp"]
    t._staff_pk_mult, t._staff_goalie_form_mult, t._staff_goalie_dev_mult = fx["pk"], fx["gk_form"], fx["gk_dev"]
    # The old random 60-95 roll is replaced by the man himself.
    t.coach_rating = overall(h, "head")
    t.coach_type = "elite" if t.coach_rating > 87 else "strong" if t.coach_rating > 79 else "average" if t.coach_rating > 70 else "poor"
    c = getattr(t, "coach", None)
    if c is None:
        return
    if getattr(c, "coach_id", "") != h["id"]:
        _dress(c, h)
    c.contract_years_remaining = int(h["years"])
    if tid == _uid(s):
        s.head_coach_name = h["name"]


def _dress(c: Any, h: Dict[str, Any]) -> None:
    """Give the engine's coach object this man's name and habits, so a live game looks like his hockey."""
    from app.sim_engine.entities.coach import DefensiveStructure, NeutralZoneScheme, PacePreference

    first = getattr(c, "coach_id", "").startswith(("COACH_", "HIRE_"))
    c.coach_id, c.name, c.age = h["id"], h["name"], int(h["age"])
    c.job_security = _clamp(0.45 + (overall(h, "head") - 72) * 0.012 + (0.10 if first else 0.18) * min(3, h["years"]) / 3, 0.35, 0.9)
    c.lost_room, c.hot_seat, c.room_temperature = False, False, 0.6
    c.gm_trust = 0.6
    t = c.tactics
    lead = {"attack": (0.72, 0.75, 0.70, PacePreference.HIGH_TEMPO, NeutralZoneScheme.PRESSURE, DefensiveStructure.MAN),
            "structure": (0.40, 0.32, 0.28, PacePreference.SLOW_CONTROLLED, NeutralZoneScheme.TRAP, DefensiveStructure.COLLAPSE),
            "teacher": (0.60, 0.58, 0.52, PacePreference.BALANCED, NeutralZoneScheme.HYBRID, DefensiveStructure.BOX_1),
            "motivator": (0.74, 0.48, 0.50, PacePreference.BALANCED, NeutralZoneScheme.PRESSURE, DefensiveStructure.BOX_1)}.get(h["style"])
    if lead:
        t.forecheck_style, t.offensive_activation, t.risk_tolerance, t.pace_preference, t.neutral_zone_scheme, t.defensive_structure = lead
    c.usage.trust_youth = 0.7 if h["style"] == "teacher" else 0.45
    c.usage.trust_veterans = 0.4 if h["style"] == "teacher" else 0.58


# ------------------------------------------------------------------ results
def current(s: Any, tid: str, recs: Dict[str, Dict[str, Any]]) -> List[int]:
    """This coach's record with this club this season."""
    r = recs.get(tid) or {}
    b = s.coaching["clubs"][tid]["head"]["base"]
    return [max(0, int(r.get(k) or 0) - int(b[i])) for i, k in enumerate(("w", "l", "otl"))]


def _bank(s: Any, tid: str, recs: Dict[str, Dict[str, Any]], c: Dict[str, Any]) -> None:
    now = current(s, tid, recs)
    c["career"] = [a + b for a, b in zip(c["career"], now)]
    r = recs.get(tid) or {}
    c["base"] = [int(r.get(k) or 0) for k in ("w", "l", "otl")]


def _seat_heat(s: Any, recs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    from services import bench_buzz_features as bb

    return {str(r["team_id"]): r for r in bb._hot_seat(s, recs)["coaches"]}


# ------------------------------------------------------------------ hiring and firing
def _take(st: Dict[str, Any], c: Dict[str, Any]) -> None:
    st["pool"] = [x for x in st["pool"] if x["id"] != c["id"]]
    for club in st["clubs"].values():
        for seat, x in club.items():
            if x and x["id"] == c["id"]:
                club[seat] = None


def _seat_man(s: Any, tid: str, seat: str, c: Dict[str, Any], *, years: int, salary: float, interim: bool = False, gp: int = 0,
              recs: Optional[Dict[str, Any]] = None) -> None:
    st = s.coaching
    _take(st, c)
    r = (recs or {}).get(tid) or {}
    c.update(seat=seat, years=int(years), salary=round(float(salary), 2), interim=interim, since=_season(s), games_at_hire=int(gp),
             midseason=str(getattr(s, "phase", "")) == "regular", base=[int(r.get(k) or 0) for k in ("w", "l", "otl")])
    if seat == "head":
        c["jobs"] = (c["jobs"] + [{"team": _abbr(_teams(s).get(tid)), "from": _season(s), "to": None}])[-8:]
    st["clubs"][tid][seat] = c
    # Every chair is filled, including one an assistant just left at another club.
    for k, club in st["clubs"].items():
        for sk in SEATS:
            if club.get(sk) is None and sk != "head":
                _fill_assistant(s, k, sk)
    sync_team(s, tid, gp)


def _fill_assistant(s: Any, tid: str, seat: str) -> None:
    st = s.coaching
    opts = sorted((c for c in st["pool"] if c["seat"] == seat), key=lambda c: -overall(c, seat))
    if not opts:
        _fill_pool(s, st, _rng(s, "fill", tid, seat, st["next_id"]))
        opts = sorted((c for c in st["pool"] if c["seat"] == seat), key=lambda c: -overall(c, seat))
    c = opts[0] if tid != _uid(s) else opts[len(opts) // 2]   # the user's own search beats the default one
    _seat_man(s, tid, seat, c, years=2, salary=market_salary(c, seat))


def fire_head(s: Any, tid: str, why: str, *, recs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Out he goes; the best assistant steps up until somebody is hired."""
    st = ensure(s)
    recs = recs if recs is not None else _record(s)
    t = _teams(s)[tid]
    club = st["clubs"][tid]
    old = club["head"]
    now = current(s, tid, recs)
    gp = int((recs.get(tid) or {}).get("gp") or 0)
    _bank(s, tid, recs, old)
    if old["jobs"]:
        old["jobs"][-1]["to"] = _season(s)
    old["out"] = {"team_id": tid, "season": _season(s), "why": why}
    if old["years"] > 0 and not old["interim"]:
        st["dead"].append({"team_id": tid, "name": old["name"], "salary": old["salary"], "years": int(old["years"])})
    old["interim"] = False
    old["midseason"] = False
    best = max(("pp", "pk", "gk"), key=lambda k: overall(club[k], "head"))
    step = club[best]
    step["from_seat"] = best
    club["head"], club[best] = step, None
    st["pool"].append(old)
    _seat_man(s, tid, "head", step, years=max(1, step["years"]), salary=step["salary"], interim=True, gp=gp, recs=recs)
    rec = f"{now[0]}-{now[1]}-{now[2]}"
    over = sum(now) == 0 and bool((old.get("last") or {}).get("record"))      # summer: his year is already in the books
    if over:
        rec = str(old["last"]["record"])
    title = f"{_abbr(t)} fire {old['name']}" if why != "contract" else f"{_abbr(t)} and {old['name']} part ways"
    _say(s, title, (f"{_tname(t)} finished {rec}. " if over else f"{_tname(t)} went {rec} under {old['name']} this season. " if sum(now) else "") + f"{step['name']} takes over for now.", tid)
    return {"old": old, "interim": step, "record": rec}


def _candidates(s: Any, tid: str) -> List[Dict[str, Any]]:
    st = s.coaching
    out = [c for c in st["pool"] if c["seat"] == "head" and (c.get("out") or {}).get("team_id") != tid]
    for k, club in st["clubs"].items():
        if k == tid:
            continue
        out += [c for sk, c in club.items() if sk in ("pp", "pk") and c and c["r"]["bench"] >= 72 and not (k == _uid(s) and c["id"] in st.get("denied", []))]
    h = st["clubs"][tid]["head"]
    if h["interim"]:
        out.append(h)
    return out


def _step_back(s: Any, tid: str, man: Dict[str, Any]) -> None:
    """The interim goes back to his old chair; whoever was keeping it warm is let go."""
    st = s.coaching
    man["interim"], seat = False, man.pop("from_seat", None) or max(("pp", "pk", "gk"), key=lambda k: man["r"][k])
    if man["jobs"]:
        man["jobs"][-1]["to"] = _season(s)
    man["seat"] = seat
    temp = st["clubs"][tid].get(seat)
    st["clubs"][tid][seat] = man
    if temp and temp["id"] != man["id"]:
        st["pool"].append(temp)
    sync_team(s, tid)


def hire_head_cpu(s: Any, tid: str, *, recs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    st = s.coaching
    rng = _rng(s, "hire", tid, _day(s), st["next_id"])
    t = _teams(s)[tid]
    young = _young_club(t)

    def score(c: Dict[str, Any]) -> float:
        v = overall(c, "head") + rng.gauss(0, 4.0)                       # nobody hires off a perfect list
        v += 4 if young and c["r"]["develop"] >= 82 else 0
        v += 3 if c["interim"] else 0                                     # he already has the room
        return v - (5 if c["age"] >= 66 else 0)

    c = max(_candidates(s, tid), key=score)
    promoted = next((k for k, club in st["clubs"].items() if any(x and x["id"] == c["id"] for x in club.values())), "")
    kept = c["interim"] and promoted == tid
    gp = int(((recs or {}).get(tid) or {}).get("gp") or 0)
    base, hired_at = list(c["base"]), c["games_at_hire"]
    interim = st["clubs"][tid]["head"]
    if not kept:
        _bank(s, tid, recs or {}, interim)
        st["clubs"][tid]["head"] = None
    _seat_man(s, tid, "head", c, years=rng.choice((2, 3, 3, 4)), salary=market_salary(c, "head"), gp=gp, recs=recs)
    if kept:
        c["base"], c["games_at_hire"] = base, hired_at
        c.pop("from_seat", None)
    else:
        _step_back(s, tid, interim)
    if promoted == _uid(s) and promoted != tid:
        _popup(s, f"lost:{c['id']}", f"{_abbr(t)} hire your assistant", f"{c['name']} leaves your bench to be head coach of the {_tname(t)}. A replacement is in place; you can pick your own in GM Office, Coaches.")
    who = "drops the interim tag" if kept else f"was {'an' if c['origin'][:1] in 'AN' else 'a'} {c['origin']}" if c.get("origin") and not c["jobs"][:-1] else "is back behind an NHL bench"
    _say(s, f"{_abbr(t)} hire {c['name']}", f"The {_tname(t)} name {c['name']} head coach. He {who}.", tid)
    return c


def _young_club(t: Any) -> bool:
    ages = [int(getattr(getattr(p, "identity", None), "age", 27) or 27) for p in getattr(t, "roster", None) or []]
    return bool(ages) and sum(ages) / len(ages) < 26.3


# ------------------------------------------------------------------ the calendar
def tick(s: Any) -> None:
    """Once a day. The weekly look at every bench happens in the regular season only."""
    st = ensure(s)
    if str(getattr(s, "phase", "") or "") != "regular" or bool(getattr(s, "regular_season_complete", False)):
        return
    day = _day(s)
    if 0 <= day - int(st["last_review_day"]) < 7:
        return
    st["last_review_day"] = day
    recs = _record(s)
    st["gp"] = {k: int(r.get("gp") or 0) for k, r in recs.items()}
    heat = _seat_heat(s, recs)
    uid = _uid(s)
    st["heat"] = {k: float(r["heat"]) for k, r in heat.items()}
    for tid in list(st["clubs"]):
        sync_team(s, tid, st["gp"].get(tid, 0))
        row = heat.get(tid)
        if not row:
            continue
        h = st["clubs"][tid]["head"]
        gp = int(row["gp"] or 0)
        hot = float(row["heat"])
        if tid == uid:
            _user_review(s, row, h, gp)
            continue
        if h["interim"]:
            if gp - int(h["games_at_hire"]) >= 14 and _rng(s, "drop", tid, day).random() < 0.18:
                hire_head_cpu(s, tid, recs=recs)
            continue
        if 16 <= gp <= 68 and gp - (int(h["games_at_hire"]) if h.get("midseason") else -20) >= 25 and hot > 56:
            if _rng(s, "axe", tid, day).random() < (hot - 52) * 0.012:
                fire_head(s, tid, "results", recs=recs)
                if _rng(s, "now", tid, day).random() < 0.45:     # some clubs have the next man ready
                    hire_head_cpu(s, tid, recs=recs)


def _user_review(s: Any, row: Dict[str, Any], h: Dict[str, Any], gp: int) -> None:
    st = s.coaching
    if gp and gp % 4 == 0:
        try:
            from services import gm_powers

            lift = 1 if h["r"]["motivate"] >= 84 else -1 if h["r"]["motivate"] < 70 else 0
            if lift:
                gm_powers._effects(s, _uid(s), "", {"team_morale": lift})
        except Exception:
            _log.debug("coach morale failed", exc_info=True)
    if float(row["heat"]) >= 76 and gp >= 16 and not h["interim"] and st.get("warned") != [_season(s), h["id"]]:
        st["warned"] = [_season(s), h["id"]]
        why = row["reasons"][0]["text"] if row.get("reasons") else row.get("record")
        _popup(s, f"hot:{h['id']}", f"{h['name']} is on the hot seat", f"{why}. The decision is yours: keep him or make a change in GM Office, Coaches.")


def season_review(s: Any) -> None:
    """The day after the season: records banked, contracts tick down, coaches let go. Runs once a year."""
    st = ensure(s)
    if st.get("reviewed") == _season(s):
        return
    st["reviewed"] = _season(s)
    recs = _record(s)
    heat = _seat_heat(s, recs)
    uid = _uid(s)
    champ = str(getattr(s, "champion_id", "") or "")
    rng = _rng(s, "summer")
    st["dead"] = [dict(d, years=d["years"] - 1) for d in st["dead"] if d["years"] > 1]
    for tid, club in list(st["clubs"].items()):
        h = club["head"]
        _bank(s, tid, recs, h)
        if tid == champ:
            h["cups"] += 1
        for c in club.values():
            c["age"] += 1
            if c["years"] > 0:
                c["years"] -= 1
        hot = float((heat.get(tid) or {}).get("heat") or 0)
        live = getattr(_teams(s).get(tid), "coach", None)
        if live is not None:                                    # losing wears a coach's standing down, winning builds it
            live.job_security = _clamp(float(getattr(live, "job_security", 0.6) or 0.6) + (34 - hot) * 0.005, 0.2, 0.95)
        h["last"] = {"season": _season(s), "record": (heat.get(tid) or {}).get("record"), "heat": round(hot)}
        if tid == uid:
            if h["years"] <= 0 and not h["interim"]:
                _popup(s, "expiring", f"{_poss(h['name'])} contract is up", "Extend him or let him go before the draft. If you do nothing he stays on a one-year deal.")
            continue
        old_man = h["age"] >= 67 and rng.random() < 0.18 + 0.05 * (h["age"] - 67)
        if h["interim"]:
            pass
        elif old_man and tid != champ:
            fire_head(s, tid, "retired", recs=recs)
            st["pool"] = [c for c in st["pool"] if c["id"] != h["id"]]
            st["log"][0].update(title=f"{h['name']} retires", text=f"He leaves with {h['career'][0]} wins in this league's books. {_tname(_teams(s)[tid])} are looking for a new head coach.")
        elif tid != champ and (rng.random() < max(0.0, (hot - 38) * 0.026) or (h["years"] <= 0 and hot > 38 and rng.random() < 0.5)):
            fire_head(s, tid, "contract" if h["years"] <= 0 else "results", recs=recs)
        elif h["years"] <= 1 and hot < 50:
            h["years"], h["salary"] = h["years"] + rng.choice((2, 3)), market_salary(h, "head")
        for seat in ("pp", "pk", "gk"):
            c = club.get(seat)
            if c and c["years"] <= 0:
                c["years"] = 2
    for c in st["pool"]:
        c["age"] += 1
        c["idle"] = int(c.get("idle") or 0) + 1
    st["pool"] = [c for c in st["pool"] if c["age"] < 73 and not (c["idle"] >= 4 and rng.random() < 0.5)]
    _former_players(s, st, rng)
    _fill_pool(s, st, rng)
    _ask_permission(s, st)


def _former_players(s: Any, st: Dict[str, Any], rng: random.Random) -> None:
    """Players who just retired in this save can go behind a bench."""
    rows = ((getattr(s, "retirements_payload", None) or {}).get("all") or []) if isinstance(getattr(s, "retirements_payload", None), dict) else []
    names, n = _names(st), 0
    for r in rows:
        nm = str(r.get("name") or "")
        gp = int(r.get("games_played") or 0)
        if not nm or nm in names or gp < 500 or n >= 2 or rng.random() > 0.25:
            continue
        pos = str(r.get("position") or "").upper()
        seat = "gk" if pos == "G" else "pk" if "D" in pos else "pp"
        c = _person(st, rng, seat, name=nm, age=int(r.get("age") or 38), level=74, origin=f"former player, {gp} NHL games")
        c["r"]["motivate"] = int(_clamp(c["r"]["motivate"] + 8, 60, 95))
        c["former_player"] = str(r.get("player_id") or "")
        st["pool"].append(c)
        names.add(nm)
        n += 1
        _say(s, f"{nm} wants to coach", f"He has just retired after {gp} NHL games and is looking for a job behind a bench.")


def _ask_permission(s: Any, st: Dict[str, Any]) -> None:
    """A club without a head coach wants to talk to your best assistant."""
    uid = _uid(s)
    st["requests"], st["denied"] = [], []
    looking = [k for k, club in st["clubs"].items() if k != uid and club["head"]["interim"]]
    mine = [c for sk, c in st["clubs"].get(uid, {}).items() if sk in ("pp", "pk") and c and c["r"]["bench"] >= 76]
    if looking and mine:
        c = max(mine, key=lambda x: x["r"]["bench"])
        tid = _rng(s, "ask").choice(sorted(looking))
        st["requests"] = [{"id": f"R{_season(s)}", "coach_id": c["id"], "coach": c["name"], "team_id": tid, "team": _tname(_teams(s)[tid])}]
        _popup(s, "ask", f"{_abbr(_teams(s)[tid])} want to interview {c['name']}", f"They would make your {SEAT_LABEL[c['seat']].lower()} a head coach. With no answer by the draft, he may go.")


def summer_hires(s: Any) -> None:
    """Every empty chair is filled by draft day, so the user has the weeks before it to get there first."""
    st = ensure(s)
    if st.get("hired") == _season(s):
        return
    st["hired"] = _season(s)
    uid = _uid(s)
    recs = _record(s)
    for tid in sorted(st["clubs"], key=lambda k: _rng(s, "order", k).random()):
        h = st["clubs"][tid]["head"]
        if tid != uid and h["interim"]:
            hire_head_cpu(s, tid, recs=recs)
        elif tid == uid and h["years"] <= 0:
            h["years"], h["salary"] = 1, max(h["salary"], market_salary(h, h["seat"]))
    for seat in ("pp", "pk", "gk"):
        c = st["clubs"].get(uid, {}).get(seat)
        if c and c["years"] <= 0:
            c["years"] = 1
    st["requests"], st["denied"] = [], []


def new_season(s: Any) -> None:
    st = ensure(s)
    season_done = st.get("season_opened") == _season(s)
    if season_done:
        return
    st["season_opened"] = _season(s)
    st["interviews"], st["gp"], st["last_review_day"], st["heat"] = {}, {}, -99, {}
    for tid, club in st["clubs"].items():
        for c in club.values():
            c["base"], c["games_at_hire"], c["midseason"] = [0, 0, 0], 0, False
        sync_team(s, tid, 0)


def on_offseason_stage(s: Any, stage: str) -> None:
    """Called as each summer stage opens."""
    order = ("awards", "retirements", "board_of_governors", "salary_cap", "development_report", "draft_lottery", "draft_combine", "draft",
             "draft_review", "prospect_rights", "re_sign", "free_agency", "next_season_reveal")
    i = order.index(stage) if stage in order else -1
    if i >= order.index("retirements"):
        season_review(s)
    if i >= order.index("draft"):
        summer_hires(s)


# ------------------------------------------------------------------ the user's side
def _find(st: Dict[str, Any], cid: str) -> Tuple[Dict[str, Any], str]:
    for c in st["pool"]:
        if c["id"] == cid:
            return c, ""
    for tid, club in st["clubs"].items():
        for c in club.values():
            if c and c["id"] == cid:
                return c, tid
    raise ValueError("That coach has already taken another job.")


def interest(s: Any, c: Dict[str, Any], seat: str, salary: float, years: int) -> Dict[str, Any]:
    """Will he come? Every part is shown, so a refusal is never a mystery."""
    st = s.coaching
    uid = _uid(s)
    why: List[Dict[str, Any]] = []

    def add(text: str, d: float) -> float:
        if abs(d) >= 1:
            why.append({"text": text, "delta": round(d)})
        return d

    ask = market_salary(c, seat)
    v = 45.0
    v += add(f"${salary:.2f}M against the ${ask:.2f}M he wants", _clamp((salary / max(0.1, ask) - 1.0) * 110, -45, 25))
    want = 3 if seat == "head" else 2
    v += add(f"{years} year{'s' if years != 1 else ''}, he wants {want}", _clamp((years - want) * 7, -16, 8))
    if seat == "head" and c["seat"] != "head":
        v += add("His first NHL head coaching job", 18)
    rec = (_record(s).get(uid) or {})
    if int(rec.get("gp") or 0) >= 10:
        v += add(f"Your club is {rec.get('record')}", _clamp((float(rec["pts_pct"]) - 0.53) * 110, -15, 15))
    v += add("You have fired coaches here", -4 * min(4, int(st.get("fired_by_user") or 0)))
    if (c.get("out") or {}).get("team_id") == uid:
        v += add("You fired him", -60)
    if c.get("interim") and c["seat"] == "head":
        v += add("He already has the job", 20)
    return {"score": round(_clamp(v, 0, 100)), "yes": v >= 50, "ask": ask, "years": want, "why": why}


def _spend_interview(s: Any, cid: str) -> None:
    st = s.coaching
    st["interviews"].setdefault(cid, _day(s))


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = ensure(s)
    uid = _uid(s)
    do = str(body.get("do") or "")
    club = st["clubs"][uid]
    cid = str(body.get("coach_id") or "")
    if do == "interview":
        c, _ = _find(st, cid)
        if cid not in st["interviews"] and len(st["interviews"]) >= MAX_INTERVIEWS:
            raise ValueError(f"You have used all {MAX_INTERVIEWS} interviews this season.")
        _spend_interview(s, cid)
        return {"ok": True, "message": f"You sat down with {c['name']}. His exact ratings are open."}
    if do == "fire":
        h = club["head"]
        if h["interim"]:
            raise ValueError(f"{h['name']} is only filling in. Hire a head coach instead.")
        owed = round(h["salary"] * max(0, h["years"]), 1)
        out = fire_head(s, uid, "results")
        st["fired_by_user"] = int(st.get("fired_by_user") or 0) + 1
        from services import gm_powers

        loved = h["r"]["motivate"] >= 84
        gm_powers._effects(s, uid, "", {"team_morale": -4 if loved else 2, "fan_confidence": -2 if loved else 1})
        tail = f" You still owe him ${owed}M." if owed else ""
        return {"ok": True, "message": f"{h['name']} is out. {out['interim']['name']} runs the bench until you hire someone.{tail}"}
    if do == "extend" and cid == club["head"]["id"] and club["head"]["interim"]:
        do = "hire"                                             # keeping the interim is giving him the job
    if do == "ask":
        c, _ = _find(st, cid)
        return {"ok": True, "interest": interest(s, c, str(body.get("seat") or "head"), float(body.get("salary") or 0), int(body.get("years") or 3))}
    if do in ("hire", "extend"):
        seat = str(body.get("seat") or "head")
        if seat not in SEATS:
            raise ValueError("Pick a job first.")
        years, salary = int(_clamp(int(body.get("years") or 3), 1, 5)), round(_clamp(float(body.get("salary") or 0), 0.2, 9.0), 2)
        c, at = _find(st, cid)
        if do == "extend" and (at != uid or club[seat]["id"] != cid):
            raise ValueError("He does not work for you.")
        if do == "hire":
            if at and at != uid and seat != "head":
                raise ValueError(f"The {_tname(_teams(s)[at])} will only let him go for a head coaching job.")
            if at and at != uid and c["seat"] == "head":
                raise ValueError("He is under contract as a head coach elsewhere.")
            if at == uid and c["seat"] == seat and not c["interim"]:
                raise ValueError("He already has that job.")
            if seat == "head" and not club["head"]["interim"]:
                raise ValueError(f"Let {club['head']['name']} go first.")
        i = interest(s, c, seat, salary, years)
        if not i["yes"]:
            worst = min(i["why"], key=lambda r: r["delta"])["text"] if i["why"] else ""
            return {"ok": False, "message": f"{c['name']} says no. Biggest problem: {worst}. He wants ${i['ask']:.2f}M a year for {i['years']} years."}
        if do == "extend":
            c["years"], c["salary"] = years, salary
            sync_team(s, uid)
            return {"ok": True, "message": f"{c['name']} signs for {years} more year{'s' if years != 1 else ''} at ${salary:.2f}M."}
        recs = _record(s)
        gp = int((recs.get(uid) or {}).get("gp") or 0)
        kept = c["interim"] and at == uid and seat == "head"
        old = club[seat]
        base, hired_at = list(c["base"]), c["games_at_hire"]
        if not kept:
            if seat == "head":
                _bank(s, uid, recs, old)
            else:
                st["pool"].append(old)
                if old["years"] > 0:
                    st["dead"].append({"team_id": uid, "name": old["name"], "salary": old["salary"], "years": int(old["years"])})
            club[seat] = None
        _seat_man(s, uid, seat, c, years=years, salary=salary, gp=gp, recs=recs)
        if kept:
            c["base"], c["games_at_hire"] = base, hired_at
            c.pop("from_seat", None)
        elif seat == "head":
            _step_back(s, uid, old)
        _say(s, f"{_abbr(_teams(s)[uid])} hire {c['name']}", f"{SEAT_LABEL[seat]}, {years} year{'s' if years != 1 else ''}.", uid)
        return {"ok": True, "message": f"{c['name']} is your new {SEAT_LABEL[seat].lower()}."}
    if do in ("allow", "deny"):
        req = next((r for r in st["requests"] if r["id"] == str(body.get("request_id") or "")), None)
        if req is None:
            raise ValueError("That request has closed.")
        st["requests"] = [r for r in st["requests"] if r is not req]
        if do == "deny":
            st["denied"] = st.get("denied", []) + [req["coach_id"]]
            return {"ok": True, "message": f"You said no. {req['coach']} stays this summer."}
        return {"ok": True, "message": f"{req['coach']} will talk to the {req['team']}."}
    raise ValueError("Unknown coaching move.")


# ------------------------------------------------------------------ the screen
def _card(s: Any, c: Dict[str, Any], seat: str, known: bool) -> Dict[str, Any]:
    keys = ("bench", "develop", "motivate") if seat == "head" else (seat, "develop", "bench")
    label = {"bench": "Bench coaching", "develop": "Developing players", "motivate": "Motivating", "pp": "Power play", "pk": "Penalty kill", "gk": "Goalies"}
    rng = random.Random(zlib.crc32(c["id"].encode()))
    rows = []
    for k in keys:
        v = int(c["r"][k])
        lo = v - rng.randint(1, 9)
        rows.append({"key": k, "label": label[k], "value": v if known else None, "low": v if known else max(45, lo), "high": v if known else min(99, lo + 10)})
    o = overall(c, seat)
    return {"id": c["id"], "name": c["name"], "age": c["age"], "seat": c["seat"], "job": SEAT_LABEL[c["seat"]], "style": STYLES[c["style"]][0],
            "style_note": STYLES[c["style"]][1], "ratings": rows, "known": known, "overall": o if known else None,
            "band": None if known else [rows[0]["low"], rows[0]["high"]], "origin": c.get("origin") or "", "salary": c["salary"], "years": c["years"],
            "ask": market_salary(c, seat), "career": "-".join(str(x) for x in c["career"]), "wins": c["career"][0], "cups": c["cups"], "interim": c["interim"],
            "jobs": [j["team"] for j in c["jobs"]], "former_player": bool(c.get("former_player"))}


def payload(s: Any) -> Dict[str, Any]:
    st = ensure(s)
    uid = _uid(s)
    teams = _teams(s)
    recs = _record(s)
    heat = _seat_heat(s, recs)
    club = st["clubs"][uid]
    gp = int((recs.get(uid) or {}).get("gp") or 0)
    fx = effects(club, gp)
    pc = lambda v: round((v - 1.0) * 100, 1)
    does = {
        "head": [{"text": "Club strength", "value": pc(fx["edge"])}, {"text": "Growth, age 24 and under", "value": pc(fx["dev"])}],
        "pp": [{"text": "Your power-play chances", "value": pc(fx["pp"])}],
        "pk": [{"text": "Their power-play chances", "value": pc(fx["pk"]), "low_is_good": True}],
        "gk": [{"text": "Goals against", "value": pc(fx["gk_form"]), "low_is_good": True}, {"text": "Young goalies' growth", "value": pc(fx["gk_dev"])}],
    }
    staff = []
    for seat in SEATS:
        c = club[seat]
        staff.append(dict(_card(s, c, seat, True), seat_key=seat, seat_label=SEAT_LABEL[seat], does=does[seat]))
    now = current(s, uid, recs)
    staff[0]["record"] = "-".join(str(x) for x in now)
    last = club["head"].get("last") or {}
    if not sum(now) and last.get("season") == _season(s) and last.get("record"):
        staff[0]["record"] = last["record"]                     # the season is over and in the books
    staff[0]["bump_games"] = max(0, BUMP_GAMES - (gp - int(club["head"]["games_at_hire"]))) if club["head"].get("midseason") else 0
    mine = heat.get(uid) or {}
    market = []
    for c in st["pool"]:
        if (c.get("out") or {}).get("team_id") == uid and c["seat"] == "head":
            continue
        k = c["id"] in st["interviews"] or (c.get("out") or {}).get("team_id") == uid
        market.append(_card(s, c, c["seat"], k))
    for tid, cl in st["clubs"].items():
        if tid == uid:
            continue
        for sk in ("pp", "pk"):
            c = cl.get(sk)
            if c and c["r"]["bench"] >= 78:
                market.append(dict(_card(s, c, "head", c["id"] in st["interviews"]), job=f"{SEAT_LABEL[sk]}, {_abbr(teams[tid])}", hire_as="head", from_team=tid))
    market.sort(key=lambda r: -(r["overall"] or sum(r["band"]) / 2))
    seats = [{"team_id": k, "abbr": _abbr(teams[k]), "coach": st["clubs"][k]["head"]["name"], "heat": round(float(r["heat"])), "label": r["label"],
              "record": r["record"], "interim": st["clubs"][k]["head"]["interim"], "is_you": k == uid, "why": (r["reasons"][0]["text"] if r.get("reasons") else "")}
             for k, r in heat.items() if k in st["clubs"]]
    seats.sort(key=lambda r: -r["heat"])
    dead = [d for d in st["dead"] if d["team_id"] == uid]
    return {
        "coaches": {
            "staff": staff, "market": market, "requests": list(st["requests"]),
            "seat": {"heat": round(float(mine.get("heat") or 0)), "label": mine.get("label") or "", "reasons": mine.get("reasons") or [], "early": gp < 10},
            "league": seats, "log": st["log"][:14], "interviews_left": MAX_INTERVIEWS - len(st["interviews"]),
            "owed": round(sum(d["salary"] for d in dead), 1), "owed_names": [d["name"] for d in dead],
            "bill": round(sum(club[k]["salary"] for k in SEATS), 1),
        }
    }
