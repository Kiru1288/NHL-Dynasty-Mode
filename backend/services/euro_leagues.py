"""European men's leagues: KHL, SHL, Liiga, NL, DEL, Czech Extraliga.

The overseas free-agent pool (league.overseas_free_agents) is the European
population. Every player in it either belongs to a club (``_euro_club``) or is
a European free agent. Clubs play a real schedule on the NHL calendar
(Sept 15 -> early March), standings use each league's points system, and a
stat ledger records every notable player's line. Club depth beyond the
tracked players is a strength rating, so ~90 clubs cost ~15 games a day.

What the season does:
  * Production vs. what his overall should score in that league moves his
    overall at season close (late April). A breakout can open a late bloomer's
    ceiling. Aging is left to the year-end aging pass that already covers the pool.
  * European contracts run 1-3 years; some carry an NHL out-clause. An NHL club
    can sign him only when he is a European free agent, his deal has run out
    (after the season closes), or his out-clause window is open (May 1 - Jun 30).
  * September rollover: expired deals re-sign or get raided by richer leagues,
    unsigned NHL free agents head overseas, old players retire, empty roster
    spots are filled from the pool.
"""
from __future__ import annotations

import datetime as _dt
import math
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

import logging as _logging_swallow

_swallowed_log = _logging_swallow.getLogger(__name__)

STATE_VERSION = 1
SEASON_START = (9, 15)
SEASON_CLOSE = (4, 22)          # playoffs done, awards + development + contracts
OUT_CLAUSE_OPEN = (5, 1)
OUT_CLAUSE_CLOSE = (6, 30)
MARKET_DAY = (6, 30)
CORE_F_TOI = 17.5
CORE_D_TOI = 21.5
SKATER_TOI_PER_GAME = 300.0      # five skaters x 60 minutes
FORM_SD = 2.2
NEWS_CAP = 80
# A "Panarin": an undrafted European nobody rated who explodes in one season.
SENSATION_CHECKPOINTS = [((11, 15), 0.25), ((1, 10), 0.35), ((2, 20), 0.20)]  # the last 20% lands at season close
SENSATION_DECISION = (6, 1)     # if nobody has signed him by June 1, the best NHL suitor does
SENSATION_LEAGUE_WEIGHT = {"KHL": 3.0, "SHL": 2.0, "LIIGA": 1.5, "NL": 1.2, "CZE": 1.0, "DEL": 0.6}
CAREER_CAP = 8

# code -> league definition. ``core`` is (F, D, G) tracked players per club.
LEAGUES: Dict[str, Dict[str, Any]] = {
    "KHL": {
        "code": "KHL", "name": "KHL", "full": "Kontinental Hockey League", "country": "Russia", "flag": "RU",
        "teams_attr": "KHL_TEAMS", "limit": 22, "gp": 68, "end": (2, 28), "core": (5, 3, 1),
        "center": 72.0, "band": (66.0, 80.0), "nhle": 0.77, "gpg": 2.55, "points": "2pt",
        "trophy": "Gagarin Cup", "playoff_teams": 16, "pay": 1.0,
        "nat": [("Russia", 0.70), ("Belarus", 0.05), ("Kazakhstan", 0.05), ("Canada", 0.07), ("USA", 0.04),
                ("Finland", 0.03), ("Sweden", 0.02), ("Czechia", 0.02), ("Slovakia", 0.02)],
    },
    "SHL": {
        "code": "SHL", "name": "SHL", "full": "Swedish Hockey League", "country": "Sweden", "flag": "SE",
        "teams_attr": "SHL_TEAMS", "limit": 14, "gp": 52, "end": (3, 8), "core": (5, 2, 1),
        "center": 69.0, "band": (63.0, 77.0), "nhle": 0.57, "gpg": 2.7, "points": "3pt",
        "trophy": "Le Mat Trophy", "playoff_teams": 8, "pay": 0.75,
        "nat": [("Sweden", 0.78), ("Finland", 0.05), ("Canada", 0.06), ("USA", 0.04), ("Norway", 0.02),
                ("Denmark", 0.02), ("Czechia", 0.02), ("Slovakia", 0.01)],
    },
    "LIIGA": {
        "code": "LIIGA", "name": "Liiga", "full": "Liiga (Finland)", "country": "Finland", "flag": "FI",
        "teams_attr": "LIIGA_TEAMS", "limit": 16, "gp": 60, "end": (3, 8), "core": (4, 2, 1),
        "center": 67.0, "band": (61.0, 74.0), "nhle": 0.45, "gpg": 2.8, "points": "3pt",
        "trophy": "Kanada-malja", "playoff_teams": 8, "pay": 0.6,
        "nat": [("Finland", 0.82), ("Sweden", 0.04), ("Canada", 0.05), ("USA", 0.03), ("Czechia", 0.02),
                ("Slovakia", 0.02), ("Latvia", 0.02)],
    },
    "NL": {
        "code": "NL", "name": "NL", "full": "National League (Switzerland)", "country": "Switzerland", "flag": "CH",
        "teams_attr": "SWISS_TEAMS", "limit": 14, "gp": 52, "end": (3, 8), "core": (5, 2, 1),
        "center": 69.0, "band": (63.0, 77.0), "nhle": 0.50, "gpg": 3.0, "points": "3pt",
        "trophy": "NL Championship", "playoff_teams": 8, "pay": 0.9,
        "nat": [("Switzerland", 0.66), ("Canada", 0.10), ("Sweden", 0.06), ("Finland", 0.06), ("USA", 0.05),
                ("Czechia", 0.03), ("Slovakia", 0.02), ("Austria", 0.02)],
    },
    "DEL": {
        "code": "DEL", "name": "DEL", "full": "Deutsche Eishockey Liga", "country": "Germany", "flag": "DE",
        "teams_attr": "DEL_TEAMS", "limit": 14, "gp": 52, "end": (3, 8), "core": (4, 2, 1),
        "center": 65.0, "band": (59.0, 72.0), "nhle": 0.38, "gpg": 3.0, "points": "3pt",
        "trophy": "German Championship", "playoff_teams": 8, "pay": 0.55,
        "nat": [("Germany", 0.60), ("Canada", 0.16), ("USA", 0.10), ("Czechia", 0.04), ("Sweden", 0.03),
                ("Finland", 0.03), ("Austria", 0.02), ("Slovakia", 0.02)],
    },
    "CZE": {
        "code": "CZE", "name": "Extraliga", "full": "Czech Extraliga", "country": "Czechia", "flag": "CZ",
        "teams_attr": "CZECH_TEAMS", "limit": 14, "gp": 52, "end": (3, 8), "core": (4, 2, 1),
        "center": 66.0, "band": (60.0, 73.0), "nhle": 0.42, "gpg": 2.8, "points": "3pt",
        "trophy": "Czech Championship", "playoff_teams": 8, "pay": 0.45,
        "nat": [("Czechia", 0.80), ("Slovakia", 0.12), ("Canada", 0.03), ("USA", 0.02), ("Finland", 0.02),
                ("Latvia", 0.01)],
    },
}
LEAGUE_ORDER = ["KHL", "SHL", "NL", "LIIGA", "CZE", "DEL"]  # strongest first
_HOME_LEAGUE = {
    "Russia": "KHL", "Belarus": "KHL", "Kazakhstan": "KHL", "Sweden": "SHL", "Norway": "SHL", "Denmark": "SHL",
    "Finland": "LIIGA", "Switzerland": "NL", "Germany": "DEL", "Austria": "DEL", "Czechia": "CZE",
    "Slovakia": "CZE", "Latvia": "KHL",
}
_POWERHOUSES = {
    "ska saint petersburg": 2.5, "cska moscow": 2.5, "metallurg magnitogorsk": 2.0, "ak bars kazan": 2.0,
    "avangard omsk": 1.5, "lokomotiv yaroslavl": 1.5, "frolunda hc": 1.5, "skelleftea aik": 1.5,
    "farjestad bk": 1.0, "lulea hf": 1.0, "zsc lions": 2.0, "hc davos": 1.0, "ev zug": 1.5,
    "eisbaren berlin": 1.5, "red bull munchen": 1.5, "tappara": 1.5, "ilves": 0.5, "hc ocelari trinec": 1.5,
}


# ----------------------------------------------------------------- small helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(str(p) for p in parts).encode()) & 0xFFFFFFFF)


def _league_obj(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _pool(session: Any) -> List[Any]:
    lg = _league_obj(session)
    return [p for p in list(getattr(lg, "overseas_free_agents", None) or []) if not getattr(p, "retired", False)]


def _pk(p: Any) -> str:
    from services.lineup_integrity import player_key

    return str(player_key(p))


def _pid_fa(p: Any) -> str:
    try:
        from services.contract_economy import _player_id

        return str(_player_id(p))
    except Exception:
        return _pk(p)


def _name(p: Any) -> str:
    from services.lineup_integrity import player_name

    return str(player_name(p))


def _ovr(p: Any) -> float:
    from services.lineup_integrity import player_ovr

    return float(player_ovr(p))


def _bucket(p: Any) -> str:
    from services.lineup_integrity import position_bucket

    return str(position_bucket(p))


def _pos_label(p: Any) -> str:
    ident = getattr(p, "identity", None)
    raw = getattr(getattr(ident, "position", None), "value", getattr(ident, "position", "")) if ident is not None else ""
    return str(raw or getattr(p, "position", "") or _bucket(p)).upper().split(".")[-1]


def _age(p: Any) -> int:
    ident = getattr(p, "identity", None)
    try:
        return int(getattr(ident, "age", 0) or getattr(p, "age", 0) or 27)
    except (TypeError, ValueError):
        return 27


def _nationality(p: Any) -> str:
    ident = getattr(p, "identity", None)
    for src in (ident, p):
        if src is None:
            continue
        for k in ("nationality", "country", "birth_country"):
            v = getattr(src, k, None)
            if v:
                return str(v)
    return ""


def _pot(p: Any) -> float:
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        v = float(read_player_potential99(p) or 0.0)
        if v > 0:
            return v
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return _ovr(p)


def _set_pot(p: Any, pot: float) -> None:
    pot = int(round(max(40.0, min(99.0, pot))))
    ratings = getattr(p, "ratings", None)
    if isinstance(ratings, dict):
        ratings["dev_potential"] = pot
    try:
        p.potential = pot
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _today(session: Any) -> Optional[_dt.date]:
    """The date in Europe. The calendar stands still on the last playoff day all summer, so
    while the NHL market is open it is June 30 here: seasons over, expired deals and NHL
    clauses open. Without this nobody but ten 50-overall men could ever be signed in July."""
    if str(getattr(session, "phase", "") or "") == "offseason" and str(getattr(session, "offseason_stage", "") or "") == "free_agency":
        return _dt.date(int(getattr(session, "season_calendar_year", 2025) or 2025) + 1, *MARKET_DAY)
    iso = ""
    try:
        from services.franchise_sim import _today_iso

        iso = _today_iso(session)
    except Exception:
        iso = ""
    if not iso:
        try:
            from services.franchise_sim import _scouting_calendar_iso

            iso = _scouting_calendar_iso(session)
        except Exception:
            iso = ""
    try:
        return _dt.date.fromisoformat(str(iso)[:10])
    except Exception:
        return None


def euro_season_for(d: _dt.date) -> int:
    return d.year if d.month >= 7 else d.year - 1


def _popup(session: Any, key: str, payload: Dict[str, Any]) -> None:
    try:
        from services.franchise_sim import _append_showcase_popup

        _append_showcase_popup(session, key, payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _poisson(lam: float, rng: random.Random) -> int:
    lam = max(0.05, float(lam))
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1
        if k > 14:
            return k


def _pick(rng: random.Random, items: List[Tuple[Any, float]]) -> Any:
    total = sum(max(0.0, w) for _, w in items)
    if total <= 0:
        return None
    r = rng.random() * total
    for it, w in items:
        r -= max(0.0, w)
        if r <= 0:
            return it
    return items[-1][0]


def _weighted_choice(rng: random.Random, table: List[Tuple[str, float]]) -> str:
    return str(_pick(rng, [(k, w) for k, w in table]) or table[0][0])


# ----------------------------------------------------------------- clubs
_CLUB_CACHE: Dict[str, Dict[str, Any]] = {}


def clubs() -> Dict[str, Dict[str, Any]]:
    if _CLUB_CACHE:
        return _CLUB_CACHE
    from app.sim_engine.generation import prospect_league_teams as plt

    for code in LEAGUE_ORDER:
        L = LEAGUES[code]
        rows = list(getattr(plt, L["teams_attr"], None) or [])[: int(L["limit"])]
        for row in rows:
            key = str(row.get("key") or row.get("name") or "").strip()
            cid = f"{code}:{key.replace(' ', '_')}"
            base = (zlib.crc32(cid.encode()) % 7) - 3
            depth = float(L["center"]) - 3.0 + base * 0.8 + float(_POWERHOUSES.get(key, 0.0))
            _CLUB_CACHE[cid] = {
                "id": cid, "league": code, "name": str(row.get("name") or key), "city": str(row.get("city") or ""),
                "depth": round(depth, 1),
            }
    return _CLUB_CACHE


def league_clubs(code: str) -> List[Dict[str, Any]]:
    return [c for c in clubs().values() if c["league"] == code]


def club_label(cid: str) -> str:
    c = clubs().get(str(cid or ""))
    return c["name"] if c else ""


# ----------------------------------------------------------------- player euro data
def _contract(p: Any) -> Dict[str, Any]:
    c = getattr(p, "_euro_contract", None)
    return c if isinstance(c, dict) else {}


def _set_club(p: Any, cid: Optional[str], *, years: int = 0, out_clause: bool = False) -> None:
    c = clubs().get(str(cid or "")) if cid else None
    try:
        p._euro_club = c["id"] if c else None
        if c:
            p._euro_contract = {"years_left": int(years), "out_clause": bool(out_clause)}
        else:
            p._euro_contract = {}
        meta = dict(getattr(p, "_franchise_assignment", None) or {})
        meta["overseas"] = True
        meta["overseas_league"] = LEAGUES[c["league"]]["name"] if c else "Europe"
        meta["club"] = c["name"] if c else "Unsigned (Europe)"
        meta["level"] = "overseas"
        p._franchise_assignment = meta
        p.context.current_team_id = "OVERSEAS"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _clear_euro(p: Any) -> None:
    for k in ("_euro_club", "_euro_contract", "_euro_signable_flag", "_euro_block_reason"):
        try:
            if hasattr(p, k):
                delattr(p, k)
        except Exception:
            try:
                setattr(p, k, None)
            except Exception:
                pass


def _out_clause_roll(rng: random.Random, code: str, p: Any) -> bool:
    nhl_calibre = _ovr(p) >= 68 and _age(p) <= 30
    base = 0.10 if code == "KHL" else 0.30
    return rng.random() < (base if nhl_calibre else base * 0.45)


def _contract_years_roll(rng: random.Random, p: Any) -> int:
    age = _age(p)
    if age >= 32:
        return 1
    return rng.choice([1, 2, 2, 3, 3]) if age <= 27 else rng.choice([1, 1, 2])


def signability(session: Any, p: Any, today: Optional[_dt.date] = None, season: Optional[int] = None) -> Tuple[bool, str]:
    """Can an NHL club sign him right now, and why (not)."""
    cid = getattr(p, "_euro_club", None)
    if not cid:
        return True, "European free agent"
    c = _contract(p)
    yrs = int(c.get("years_left") or 0)
    club = club_label(cid)
    code = clubs().get(cid, {}).get("league", "")
    lg = LEAGUES.get(code, {}).get("name", code)
    if yrs <= 0:
        return True, f"Contract with {club} expired"
    today = today or _today(session)
    if today is None:
        return False, f"Under contract with {club} ({lg})"
    s = season if season is not None else euro_season_for(today)
    if c.get("out_clause"):
        lo = _dt.date(s + 1, *OUT_CLAUSE_OPEN)
        hi = _dt.date(s + 1, *OUT_CLAUSE_CLOSE)
        if lo <= today <= hi:
            return True, f"NHL out-clause open until Jun 30 ({club})"
        return False, f"Under contract with {club} ({lg}) · NHL out-clause opens May 1"
    end_year = s + yrs
    return False, f"Under contract with {club} ({lg}) through {end_year}"


def refresh_signability_flags(session: Any, today: Optional[_dt.date] = None) -> None:
    today = today or _today(session)
    season = euro_season_for(today) if today else None
    for p in _pool(session):
        ok, why = signability(session, p, today, season)
        try:
            p._euro_signable_flag = bool(ok)
            p._euro_block_reason = "" if ok else why
        except Exception:
            pass


def euro_block_reason(p: Any) -> str:
    """Non-empty when an NHL club cannot sign this overseas player today."""
    if getattr(p, "_euro_signable_flag", True) is False:
        return str(getattr(p, "_euro_block_reason", "") or "Under contract in Europe")
    return ""


# ----------------------------------------------------------------- state
def _fresh_season_state(season: int) -> Dict[str, Any]:
    return {
        "season": int(season), "last_iso": "", "standings": {}, "players": {}, "playoffs": {}, "awards": {},
        "closed": False, "dev_report": [], "revealed": {},
    }


def ensure_state(session: Any, today: Optional[_dt.date] = None) -> Dict[str, Any]:
    st = getattr(session, "euro_leagues", None)
    today = today or _today(session)
    season = euro_season_for(today) if today else int(getattr(session, "season_calendar_year", 2026) or 2026)
    if not isinstance(st, dict) or st.get("version") != STATE_VERSION:
        st = {"version": STATE_VERSION, "bootstrapped": False, "news": [], "champions": {}, "careers": {},
              "archive": {}, "club_of": {}, "transfers": [], **_fresh_season_state(season)}
        session.euro_leagues = st
    if not st.get("bootstrapped"):
        _bootstrap(session, st)
    if today is not None and season > int(st.get("season") or season):
        _rollover(session, st, season)
    return st


def _news(st: Dict[str, Any], iso: str, kind: str, text: str, **extra: Any) -> None:
    rows = list(st.get("news") or [])
    rows.append({"iso": iso, "kind": kind, "text": text, **extra})
    st["news"] = rows[-NEWS_CAP:]


# ----------------------------------------------------------------- population
def _rosters(session: Any) -> Dict[str, List[Any]]:
    out: Dict[str, List[Any]] = {cid: [] for cid in clubs()}
    for p in _pool(session):
        cid = getattr(p, "_euro_club", None)
        if cid in out:
            out[cid].append(p)
    return out


def _open_slots(roster: List[Any], code: str) -> Dict[str, int]:
    f, d, g = LEAGUES[code]["core"]
    have = {"F": 0, "D": 0, "G": 0}
    for p in roster:
        b = _bucket(p)
        if b in have:
            have[b] += 1
    return {"F": max(0, f - have["F"]), "D": max(0, d - have["D"]), "G": max(0, g - have["G"])}


def _fit_score(p: Any, code: str) -> float:
    L = LEAGUES[code]
    lo, hi = L["band"]
    o = _ovr(p)
    miss = 0.0 if lo <= o <= hi else (lo - o if o < lo else (o - hi) * 0.5)
    home = 3.0 if _HOME_LEAGUE.get(_nationality(p)) == code else 0.0
    return home - miss * 1.5 + o * 0.05


def _spawn(session: Any, rng: random.Random, code: str, bucket: str) -> Optional[Any]:
    try:
        from app.sim_engine.league_hierarchy_bootstrap import Position, _spawn_player
    except Exception:
        return None
    lg = _league_obj(session)
    L = LEAGUES[code]
    lo, hi = L["band"]
    pos = Position.G if bucket == "G" else (Position.D if bucket == "D" else rng.choice([Position.C, Position.LW, Position.RW]))
    used = getattr(session, "_euro_used_names", None)
    if not isinstance(used, set):
        used = set()
        for q in list(getattr(lg, "players", None) or []) + _pool(session) + list(getattr(lg, "free_agents", None) or []):
            nm = str(getattr(getattr(q, "identity", None), "name", "") or "")
            if nm:
                used.add(nm)
        session._euro_used_names = used
    try:
        p = _spawn_player(
            rng, pos=pos, ovr_lo=(lo - 1) / 99.0, ovr_hi=(hi - 2) / 99.0, age_lo=21, age_hi=33,
            used_names=used, league_players=list(getattr(lg, "players", None) or []),
            pool_context="overseas", nationality=_weighted_choice(rng, L["nat"]),
        )
    except Exception:
        _swallowed_log.debug("euro spawn failed", exc_info=True)
        return None
    # The spawner overshoots outside junior; pin him into this league's band.
    try:
        from services.real_nhl_roster_importer import align_attribute_ovr_to_target
        from app.sim_engine.entities.player import persist_recomputed_ovr

        align_attribute_ovr_to_target(p, rng.triangular(lo - 1.0, hi - 1.0, (lo + hi) / 2.0 - 1.0) / 99.0, rounds=30)
        persist_recomputed_ovr(p)
        if hasattr(p, "_invalidate_ovr_memo"):
            p._invalidate_ovr_memo()
    except Exception:
        _swallowed_log.debug("euro ovr pin failed", exc_info=True)
    o = int(round(_ovr(p)))
    roll = rng.random()
    if roll < 0.03:
        pot = rng.randint(84, 92)
    elif roll < 0.15:
        pot = rng.randint(77, 84)
    else:
        pot = rng.randint(max(50, o - 3), o + rng.randint(0, 5))
    if _age(p) >= 29:
        pot = min(pot, o + 2)
    _set_pot(p, max(pot, o))
    aav = 0.85 if rng.random() > 0.2 else round(rng.uniform(0.75, 0.84), 2)
    try:
        p.contract = {"type": "STANDARD", "contract_type": "STANDARD", "years": 1, "years_remaining": 1,
                      "aav_m": aav, "cap_hit_m": aav, "salary_m": aav, "rights_status": "UFA", "source": "european_league"}
        p.aav_m = aav
        p.cap_hit_m = aav
    except Exception:
        pass
    pool = list(getattr(lg, "overseas_free_agents", None) or [])
    pool.append(p)
    lg.overseas_free_agents = pool
    return p


def _fill_clubs(session: Any, st: Dict[str, Any], rng: random.Random, *, spawn: bool = True, iso: str = "") -> int:
    """Put club-less pool players on clubs with open spots, strongest leagues first; spawn the rest."""
    rosters = _rosters(session)
    free = [p for p in _pool(session) if not getattr(p, "_euro_club", None)]
    placed = 0
    for code in LEAGUE_ORDER:
        cl = sorted(league_clubs(code), key=lambda c: -c["depth"])
        for bucket in ("G", "D", "F"):
            need: List[str] = []
            opens = {c["id"]: _open_slots(rosters[c["id"]], code)[bucket] for c in cl}
            for rnd in range(max(opens.values() or [0])):
                order = cl if rnd % 2 == 0 else list(reversed(cl))
                need.extend(c["id"] for c in order if opens[c["id"]] > rnd)
            if not need:
                continue
            cands = [p for p in free if _bucket(p) == bucket and _fit_score(p, code) > -4.0]
            cands.sort(key=lambda p: -_fit_score(p, code))
            take = cands[: len(need)]
            take.sort(key=lambda p: -_ovr(p))
            for cid, p in zip(need, take):
                _set_club(p, cid, years=_contract_years_roll(rng, p), out_clause=_out_clause_roll(rng, code, p))
                rosters[cid].append(p)
                free.remove(p)
                placed += 1
            if spawn:
                for cid in need[len(take):]:
                    p = _spawn(session, rng, code, bucket)
                    if p is None:
                        continue
                    _set_club(p, cid, years=_contract_years_roll(rng, p), out_clause=_out_clause_roll(rng, code, p))
                    rosters[cid].append(p)
                    placed += 1
    st["club_of"] = {_pk(p): getattr(p, "_euro_club", None) for p in _pool(session) if getattr(p, "_euro_club", None)}
    return placed


def _bootstrap(session: Any, st: Dict[str, Any]) -> None:
    if _league_obj(session) is None:
        return
    rng = _rng("euro-boot", getattr(session, "session_id", ""), st.get("season"))
    _fill_clubs(session, st, rng, spawn=True)
    for p in _pool(session):
        if not getattr(p, "_euro_club", None):
            _set_club(p, None)
    st["bootstrapped"] = True
    _pick_sensations(session, st, rng)
    _pick_imports(session, st, rng)
    refresh_signability_flags(session)


# ----------------------------------------------------------------- game sim
def _form(st: Dict[str, Any], pid: str) -> float:
    return _rng("euroform", st.get("season"), pid).gauss(0.0, FORM_SD)


def _play_level(st: Dict[str, Any], p: Any) -> float:
    """Ice level: overall, plus hidden upside a young player shows before his overall does, plus form."""
    o = _ovr(p)
    gap = max(0.0, min(15.0, _pot(p) - o))
    age = _age(p)
    youth = 0.35 if age <= 22 else (0.25 if age <= 25 else (0.12 if age <= 27 else 0.0))
    sens = getattr(p, "_euro_sensation", None)
    if isinstance(sens, dict) and int(sens.get("season") or 0) == int(st.get("season") or 0):
        # He plays like the best player in his league from October on, whatever the card
        # says, and no further: a league-leading year, not a video-game one.
        code = clubs().get(getattr(p, "_euro_club", None) or "", {}).get("league", "SHL")
        center = float(LEAGUES.get(code, LEAGUES["SHL"])["center"])
        lvl = min(max(o + 2.0, center + 9.0), center + 11.5)
        return lvl + _form(st, _pk(p)) * 0.4
    return o + gap * youth + _form(st, _pk(p))


def _side(st: Dict[str, Any], club: Dict[str, Any], roster: List[Any], rng: random.Random) -> Dict[str, Any]:
    sk = [p for p in roster if _bucket(p) in ("F", "D")]
    gk = [p for p in roster if _bucket(p) == "G"]
    lv = {_pk(p): _play_level(st, p) for p in roster}
    core_toi = sum(CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI for p in sk)
    depth_toi = max(60.0, SKATER_TOI_PER_GAME - core_toi)
    core_sum = sum(lv[_pk(p)] * (CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI) for p in sk)
    strength = (core_sum + club["depth"] * depth_toi) / (core_toi + depth_toi)
    goalie = None
    if gk and rng.random() < 0.72:
        goalie = gk[0]
    g_level = lv[_pk(goalie)] if goalie is not None else club["depth"] - 2.0
    return {"club": club, "skaters": sk, "goalie": goalie, "g_level": g_level, "lv": lv,
            "strength": strength, "depth_toi": depth_toi}


def _row(st: Dict[str, Any], p: Any, club: Dict[str, Any]) -> Dict[str, Any]:
    pid = _pk(p)
    r = st["players"].get(pid)
    if not isinstance(r, dict):
        r = {"pid": pid, "fa_id": _pid_fa(p), "name": _name(p), "pos": _pos_label(p), "bucket": _bucket(p),
             "age": _age(p), "nat": _nationality(p), "ovr_start": round(_ovr(p)), "club": club["id"],
             "league": club["league"], "gp": 0, "g": 0, "a": 0, "p": 0, "pm": 0, "pim": 0, "shots": 0,
             "toi_sec": 0, "gwg": 0, "w": 0, "l": 0, "otl": 0, "sa": 0, "ga": 0, "so": 0}
        st["players"][pid] = r
    r["club"] = club["id"]
    r["league"] = club["league"]
    return r


def _standing(st: Dict[str, Any], club: Dict[str, Any]) -> Dict[str, Any]:
    tbl = st["standings"].setdefault(club["league"], {})
    r = tbl.get(club["id"])
    if not isinstance(r, dict):
        r = {"club": club["id"], "name": club["name"], "gp": 0, "w": 0, "otw": 0, "otl": 0, "l": 0, "pts": 0,
             "gf": 0, "ga": 0, "last10": []}
        tbl[club["id"]] = r
    return r


def _play_game(st: Dict[str, Any], home: Dict[str, Any], away: Dict[str, Any], rosters: Dict[str, List[Any]], iso: str) -> None:
    code = home["league"]
    L = LEAGUES[code]
    rng = _rng("eurogame", st["season"], iso, home["id"], away["id"])
    sides = [_side(st, home, rosters.get(home["id"], []), rng), _side(st, away, rosters.get(away["id"], []), rng)]
    for i, me in enumerate(sides):
        opp = sides[1 - i]
        lam = L["gpg"] * math.exp((me["strength"] - opp["strength"]) / 22.0)
        lam *= math.exp(-(opp["g_level"] - L["center"]) / 55.0) * (1.03 if i == 0 else 1.0)
        lam *= math.exp(rng.gauss(0.0, 0.12))
        me["goals"] = _poisson(lam, rng)
        me["shots"] = max(me["goals"] + 8, int(round(rng.gauss(29.0 * math.exp((me["strength"] - opp["strength"]) / 40.0), 4.0))))
    ot = sides[0]["goals"] == sides[1]["goals"]
    ot_goal = False
    if ot:
        p_home = 1.0 / (1.0 + math.exp(-(sides[0]["strength"] - sides[1]["strength"]) / 10.0))
        win = 0 if rng.random() < p_home else 1
        ot_goal = rng.random() < 0.6
        sides[win]["goals"] += 1
        sides[win]["_ot_goal"] = ot_goal
    winner = sides[0] if sides[0]["goals"] > sides[1]["goals"] else sides[1]
    loser = sides[1] if winner is sides[0] else sides[0]

    # standings
    for s in sides:
        r = _standing(st, s["club"])
        opp = sides[1] if s is sides[0] else sides[0]
        r["gp"] += 1
        stat_goals = s["goals"] - (1 if (ot and s is winner and not ot_goal) else 0)
        opp_stat = opp["goals"] - (1 if (ot and opp is winner and not ot_goal) else 0)
        r["gf"] += stat_goals
        r["ga"] += opp_stat
        r["sf"] = int(r.get("sf") or 0) + int(s.get("shots") or 0)
        r["sa"] = int(r.get("sa") or 0) + int(opp.get("shots") or 0)
        if s is winner:
            if ot:
                r["otw"] += 1
                r["pts"] += 2
            else:
                r["w"] += 1
                r["pts"] += 2 if L["points"] == "2pt" else 3
            r["last10"] = (r.get("last10") or [])[-9:] + ["W"]
        else:
            if ot:
                r["otl"] += 1
                r["pts"] += 1
                r["last10"] = (r.get("last10") or [])[-9:] + ["O"]
            else:
                r["l"] += 1
                r["last10"] = (r.get("last10") or [])[-9:] + ["L"]

    # player ledger
    for s in sides:
        opp = sides[1] if s is sides[0] else sides[0]
        club = s["club"]
        rows = {_pk(p): _row(st, p, club) for p in s["skaters"]}
        for p in s["skaters"]:
            r = rows[_pk(p)]
            r["gp"] += 1
            r["toi_sec"] += int((CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI) * 60)
        depth_lv = club["depth"]
        score_w: List[Tuple[Any, float]] = []
        assist_w: List[Tuple[Any, float]] = []
        for p in s["skaters"]:
            toi = CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI
            fin = math.exp((s["lv"][_pk(p)] - 70.0) / 12.0)
            score_w.append((p, toi * fin * (0.26 if _bucket(p) == "D" else 1.0)))
            assist_w.append((p, toi * fin * (0.5 if _bucket(p) == "D" else 1.0)))
        depth_fin = math.exp((depth_lv - 70.0) / 12.0)
        score_w.append(("DEPTH", s["depth_toi"] * depth_fin * 0.78))
        assist_w.append(("DEPTH", s["depth_toi"] * depth_fin * 0.86))
        n_goals = s["goals"] - (1 if s.get("_ot_goal") is False and s is winner and ot else 0)
        for gi in range(max(0, n_goals)):
            sc = _pick(rng, score_w)
            involved = []
            if sc != "DEPTH" and sc is not None:
                r = rows[_pk(sc)]
                r["g"] += 1
                involved.append(_pk(sc))
                if s is winner and gi == loser["goals"]:
                    r["gwg"] += 1
            if rng.random() < 0.93:
                pool = [(p, w) for p, w in assist_w if p == "DEPTH" or _pk(p) not in involved]
                for k in range(2 if rng.random() < 0.7 else 1):
                    a = _pick(rng, pool)
                    if a is None:
                        break
                    if a != "DEPTH":
                        rows[_pk(a)]["a"] += 1
                        involved.append(_pk(a))
                        pool = [(p, w) for p, w in pool if p == "DEPTH" or _pk(p) != _pk(a)]
            if rng.random() < 0.78:  # even strength: plus/minus
                for p in s["skaters"]:
                    toi = CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI
                    if _pk(p) in involved or rng.random() < toi / 60.0 * 1.1:
                        rows[_pk(p)]["pm"] += 1
                for p in opp["skaters"]:
                    toi = CORE_D_TOI if _bucket(p) == "D" else CORE_F_TOI
                    if rng.random() < toi / 60.0:
                        _row(st, p, opp["club"])["pm"] -= 1
        tot_w = sum(w for _, w in score_w) or 1.0
        for p, w in score_w:
            if p == "DEPTH":
                continue
            r = rows[_pk(p)]
            r["shots"] += max(0, int(round(s["shots"] * w / tot_w + rng.gauss(0, 0.8))))
            if r["shots"] < r["g"]:
                r["shots"] = r["g"]
            if rng.random() < 0.17:
                r["pim"] += 2
        for r in rows.values():
            r["p"] = r["g"] + r["a"]
        g = s["goalie"]
        if g is not None:
            gr = _row(st, g, club)
            gr["gp"] += 1
            gr["toi_sec"] += 3600 + (300 if ot else 0)
            gr["sa"] += opp["shots"]
            ga = opp["goals"] - (1 if (ot and opp is winner and not ot_goal) else 0)
            gr["ga"] += max(0, ga)
            if s is winner:
                gr["w"] += 1
                if ga == 0:
                    gr["so"] += 1
            elif ot:
                gr["otl"] += 1
            else:
                gr["l"] += 1


# ----------------------------------------------------------------- daily sync
def _season_window(code: str, season: int) -> Tuple[_dt.date, _dt.date]:
    L = LEAGUES[code]
    return _dt.date(season, *SEASON_START), _dt.date(season + 1, *L["end"])


def sync_euro_to_date(session: Any, iso: Optional[str] = None, max_days: int = 400) -> int:
    """Play every European game day through ``iso`` (default: today). Returns games played."""
    if _league_obj(session) is None:
        return 0
    try:
        target = _dt.date.fromisoformat(str(iso)[:10]) if iso else _today(session)
    except Exception:
        target = _today(session)
    if target is None:
        return 0
    st = ensure_state(session, target)
    season = int(st["season"])
    if int(st.get("expired_resolved") or 0) != season and "expired_pending_from" in st and target >= _dt.date(season, *EXPIRED_RESOLVE_MD):
        try:
            _resolve_expired(session, st, season)
        except Exception:
            _swallowed_log.debug("expired resolve failed", exc_info=True)
    start = _dt.date(season, *SEASON_START)
    try:
        cur = _dt.date.fromisoformat(st["last_iso"]) + _dt.timedelta(days=1) if st.get("last_iso") else start
    except Exception:
        cur = start
    cur = max(cur, start)
    last_end = max(_season_window(c, season)[1] for c in LEAGUE_ORDER)
    end = min(target, last_end)
    games = 0
    if cur <= end:
        rosters = _rosters(session)
        by_league = {c: sorted(league_clubs(c), key=lambda x: x["id"]) for c in LEAGUE_ORDER}
        days = 0
        while cur <= end and days < max_days:
            d_iso = cur.isoformat()
            for code in LEAGUE_ORDER:
                lo, hi = _season_window(code, season)
                if not (lo <= cur <= hi):
                    continue
                cl = by_league[code]
                gp_target = int(LEAGUES[code]["gp"])
                span = float((hi - lo).days + 1)
                p_play = gp_target / span
                rng = _rng("euroday", season, d_iso, code)
                tbl = (st.get("standings") or {}).get(code, {})
                pace = gp_target * ((cur - lo).days + 1) / span
                gp_of = {c["id"]: int((tbl.get(c["id"]) or {}).get("gp") or 0) for c in cl}
                open_cl = [c for c in cl if gp_of[c["id"]] < gp_target]
                owed = sum(gp_target - gp_of[c["id"]] for c in open_cl)
                days_left = max(1, (hi - cur).days + 1)
                k = int(round(owed / days_left + rng.gauss(0.0, 0.8)))
                k = max(0, min(len(open_cl), k))
                if cur == hi:
                    k = len(open_cl)  # last day: everyone behind plays
                k -= k % 2
                ranked = sorted(open_cl, key=lambda c: (gp_of[c["id"]] - pace) + rng.random() * 1.5)
                playing = ranked[:k]
                rng.shuffle(playing)
                for i in range(0, len(playing) - 1, 2):
                    _play_game(st, playing[i], playing[i + 1], rosters, d_iso)
                    games += 1
            st["last_iso"] = d_iso
            cur += _dt.timedelta(days=1)
            days += 1
        _install_season_lines(session, st)
    _track_departures(session, st, target)
    _advance_sensations(session, st, target)
    _advance_playoffs(session, st, target)
    if not st.get("closed") and target >= _dt.date(season + 1, *SEASON_CLOSE):
        _close_season(session, st, target)
    if st.get("closed"):
        _resolve_sensation_market(session, st, target)
    refresh_signability_flags(session, target)
    return games


def _install_season_lines(session: Any, st: Dict[str, Any]) -> None:
    """Free-agent boards and dossiers read ``season_stats``: give them the real European line."""
    rows = st.get("players") or {}
    for p in _pool(session):
        r = rows.get(_pk(p))
        if not r:
            continue
        code = r.get("league")
        lg = LEAGUES.get(code, {}).get("name", code)
        line = {"gp": r["gp"], "g": r["g"], "a": r["a"], "pts": r["p"], "league": lg, "team": club_label(r.get("club"))}
        if r.get("bucket") == "G" and r.get("sa"):
            line.update({"w": r["w"], "l": r["l"], "otl": r["otl"],
                         "sv_pct": round(1.0 - r["ga"] / max(1, r["sa"]), 3),
                         "gaa": round(r["ga"] * 3600.0 / max(1, r["toi_sec"]), 2), "so": r["so"]})
        try:
            p.season_stats = line
            p.games_played = r["gp"]
        except Exception:
            pass


def _nhl_team_index(session: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for t in list(getattr(_league_obj(session), "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster"):
            for p in list(getattr(t, attr, None) or []):
                out[_pk(p)] = (t, p)
    return out


def _track_departures(session: Any, st: Dict[str, Any], today: _dt.date) -> None:
    """A club player who left the pool signed in the NHL: post it and clear his European tags."""
    club_of = dict(st.get("club_of") or {})
    if not club_of:
        st["club_of"] = {_pk(p): getattr(p, "_euro_club", None) for p in _pool(session) if getattr(p, "_euro_club", None)}
        return
    in_pool = {_pk(p) for p in _pool(session)}
    gone = [pid for pid in club_of if pid not in in_pool]
    if gone:
        idx = _nhl_team_index(session)
        user_tid = str(getattr(session, "user_team_id", "") or "")
        for pid in gone:
            cid = club_of.pop(pid, None)
            hit = idx.get(pid)
            if hit is None:
                continue
            team, p = hit
            _clear_euro(p)
            tname = str(getattr(team, "name", "") or getattr(team, "abbreviation", "") or "an NHL club")
            nm = _name(p)
            yours = str(getattr(team, "team_id", "")) == user_tid
            _news(st, today.isoformat(), "to_nhl", f"{nm} leaves {club_label(cid)} for the {tname}.",
                  pid=pid, club=cid, team=tname, yours=yours)
            st.setdefault("transfers", []).append({"iso": today.isoformat(), "pid": pid, "name": nm,
                                                   "from": club_label(cid), "to": tname, "kind": "to_nhl"})
            st["transfers"] = st["transfers"][-60:]
    for p in _pool(session):
        cid = getattr(p, "_euro_club", None)
        if cid:
            club_of[_pk(p)] = cid
    st["club_of"] = club_of


# ----------------------------------------------------------------- standings / playoffs
def _sorted_table(st: Dict[str, Any], code: str) -> List[Dict[str, Any]]:
    tbl = list((st.get("standings") or {}).get(code, {}).values())
    for c in league_clubs(code):
        if not any(r["club"] == c["id"] for r in tbl):
            tbl.append({"club": c["id"], "name": c["name"], "gp": 0, "w": 0, "otw": 0, "otl": 0, "l": 0, "pts": 0,
                        "gf": 0, "ga": 0, "last10": []})
    tbl.sort(key=lambda r: (-r["pts"], -(r["w"]), -(r["gf"] - r["ga"]), -r["gf"], r["name"]))
    return tbl


def _club_strength(session: Any, st: Dict[str, Any], cid: str, rosters: Dict[str, List[Any]]) -> float:
    club = clubs()[cid]
    s = _side(st, club, rosters.get(cid, []), _rng("eurostr", cid))
    g = s["g_level"] if s["goalie"] is not None else club["depth"]
    return s["strength"] * 0.8 + g * 0.2


def _advance_playoffs(session: Any, st: Dict[str, Any], today: _dt.date) -> None:
    """Brackets are drawn when a league's regular season ends; one round is revealed every ten days."""
    season = int(st["season"])
    rosters = None
    for code in LEAGUE_ORDER:
        lo, hi = _season_window(code, season)
        if today <= hi:
            continue
        po = st["playoffs"].get(code)
        if not isinstance(po, dict):
            rosters = rosters if rosters is not None else _rosters(session)
            n = int(LEAGUES[code]["playoff_teams"])
            seeds = [r["club"] for r in _sorted_table(st, code)[:n]]
            rng = _rng("europo", season, code)
            rounds: List[List[Dict[str, Any]]] = []
            alive = list(seeds)
            while len(alive) > 1:
                series = []
                nxt = []
                for i in range(len(alive) // 2):
                    a, b = alive[i], alive[-(i + 1)]
                    sa = _club_strength(session, st, a, rosters)
                    sb = _club_strength(session, st, b, rosters)
                    p_game = 1.0 / (1.0 + math.exp(-((sa - sb) + 0.6) / 6.0))
                    wa = wb = 0
                    while wa < 4 and wb < 4:
                        if rng.random() < p_game:
                            wa += 1
                        else:
                            wb += 1
                    w = a if wa == 4 else b
                    series.append({"high": a, "low": b, "high_wins": wa, "low_wins": wb, "winner": w})
                    nxt.append(w)
                rounds.append(series)
                alive = nxt
            po = {"seeds": seeds, "rounds": rounds, "champion": alive[0] if alive else None,
                  "start_iso": (hi + _dt.timedelta(days=3)).isoformat()}
            st["playoffs"][code] = po
        start = _dt.date.fromisoformat(po["start_iso"])
        revealed = max(0, min(len(po["rounds"]), (today - start).days // 10 + (1 if today >= start else 0)))
        prev = int(st["revealed"].get(code) or 0)
        if revealed > prev:
            st["revealed"][code] = revealed
            if revealed == len(po["rounds"]) and po.get("champion"):
                champ = po["champion"]
                final = po["rounds"][-1][0] if po["rounds"] else {}
                runner = final.get("low") if final.get("winner") == final.get("high") else final.get("high")
                hist = st["champions"].setdefault(code, [])
                if not any(h.get("season") == season for h in hist):
                    hist.append({"season": season, "club": champ, "name": club_label(champ),
                                 "runner_up": club_label(runner), "trophy": LEAGUES[code]["trophy"]})
                    st["champions"][code] = hist[-12:]
                    _news(st, today.isoformat(), "champion",
                          f"{club_label(champ)} win the {LEAGUES[code]['trophy']} ({LEAGUES[code]['name']}), beating {club_label(runner)}.",
                          league=code)


# ----------------------------------------------------------------- sensations ("Panarin")
def _sensation_of(p: Any, season: int) -> Optional[Dict[str, Any]]:
    sens = getattr(p, "_euro_sensation", None)
    if isinstance(sens, dict) and int(sens.get("season") or 0) == int(season):
        return sens
    return None


def _pick_sensations(session: Any, st: Dict[str, Any], rng: random.Random) -> List[Any]:
    """Most seasons, one undrafted European nobody rated is about to explode.

    He looks like an ordinary 64-74 import on a cheap deal that ends this spring.
    By January he leads his league; by April he is an NHL top-six talent and
    every club wants him."""
    season = int(st["season"])
    if any(_sensation_of(p, season) for p in _pool(session)):
        return []
    roll = rng.random()
    n = 0 if roll < 0.15 else (1 if roll < 0.85 else 2)
    cands = []
    for p in _pool(session):
        cid = getattr(p, "_euro_club", None)
        if not cid or getattr(p, "_euro_ex_nhl", False) or getattr(p, "_euro_sensation", None):
            continue
        age, o = _age(p), _ovr(p)
        if not (21 <= age <= 25 and 63.0 <= o <= 74.0) or _bucket(p) == "G":
            continue
        code = clubs()[cid]["league"]
        w = SENSATION_LEAGUE_WEIGHT.get(code, 1.0) * (1.4 if age <= 23 else 1.0)
        cands.append((p, w))
    picked: List[Any] = []
    for _ in range(n):
        p = _pick(rng, [(q, w) for q, w in cands if q not in picked])
        if p is None:
            break
        o = _ovr(p)
        target = min(89.0, o + rng.uniform(10.0, 16.0))
        p._euro_sensation = {
            "season": season, "start_ovr": round(o), "start_pot": round(_pot(p)), "target_ovr": round(target, 1),
            "target_pot": round(min(93.0, target + rng.uniform(2.0, 5.0)), 1), "done": [], "revealed": False,
        }
        # His deal runs out this spring, like Panarin's did: whoever spots him first can sign him.
        c = _contract(p)
        c["years_left"] = 1
        c["out_clause"] = True
        p._euro_contract = c
        picked.append(p)
        hist = list(st.get("sensations") or [])
        hist.append({"season": season, "pid": _pk(p), "name": _name(p), "club": club_label(p._euro_club),
                     "league": clubs()[p._euro_club]["league"], "start_ovr": round(o)})
        st["sensations"] = hist[-20:]
    return picked


# NHL-ready imports: the ordinary European free agents NHL clubs sign every summer.
# Below the once-a-year sensation, but real: 3-5 a season reach a 74-80 level while
# on a deal that ends that spring (out-clause included). The 5-season test save had
# 754 European players and only 6 at 75+, so nobody from Europe was worth a contract.
IMPORT_COUNT_RANGE = (3, 5)
IMPORT_TARGET_RANGE = (74.0, 80.0)


def _pick_imports(session: Any, st: Dict[str, Any], rng: random.Random) -> List[Any]:
    season = int(st["season"])
    if any(isinstance(getattr(p, "_euro_import", None), dict) and getattr(p, "_euro_import", {}).get("season") == season
           for p in _pool(session)):
        return []
    cands = []
    for p in _pool(session):
        cid = getattr(p, "_euro_club", None)
        if not cid or getattr(p, "_euro_ex_nhl", False) or _sensation_of(p, season):
            continue
        age, o = _age(p), _ovr(p)
        if not (22 <= age <= 28 and 67.0 <= o <= 76.0):
            continue
        code = clubs()[cid]["league"]
        w = SENSATION_LEAGUE_WEIGHT.get(code, 1.0) * (0.5 if _bucket(p) == "G" else 1.0) * (1.0 + (o - 67.0) / 9.0)
        cands.append((p, w))
    n = rng.randint(*IMPORT_COUNT_RANGE)
    picked: List[Any] = []
    for _ in range(n):
        p = _pick(rng, [(q, w) for q, w in cands if q not in picked])
        if p is None:
            break
        o = _ovr(p)
        target = max(o + 3.0, rng.uniform(*IMPORT_TARGET_RANGE))
        target = min(IMPORT_TARGET_RANGE[1] + 1.0, target)
        _raise(p, target - o)
        after = _ovr(p)
        _set_pot(p, max(_pot(p), after + rng.uniform(1.0, 3.0)))
        p._euro_import = {"season": season, "start_ovr": round(o), "ovr": round(after, 1)}
        c = _contract(p)
        c["years_left"] = 1
        c["out_clause"] = True
        p._euro_contract = c
        picked.append(p)
        _news(st, f"{season}-09-15", "import",
              f"NHL scouts circle {_name(p)} ({_age(p)}, {club_label(p._euro_club)}): {round(after)} overall, deal ends this spring with an NHL out-clause.",
              pid=_pk(p))
    return picked


def _sensation_line(st: Dict[str, Any], p: Any) -> str:
    r = (st.get("players") or {}).get(_pk(p)) or {}
    if not r.get("gp"):
        return ""
    return f"{r['g']}-{r['a']}-{r['p']} in {r['gp']} GP"


def _league_rank_points(st: Dict[str, Any], p: Any) -> int:
    r = (st.get("players") or {}).get(_pk(p)) or {}
    code = r.get("league")
    pts = sorted((x["p"] for x in (st.get("players") or {}).values() if x.get("league") == code and x.get("bucket") != "G"), reverse=True)
    try:
        return pts.index(r.get("p")) + 1
    except ValueError:
        return 0


def _advance_sensations(session: Any, st: Dict[str, Any], today: _dt.date) -> None:
    season = int(st["season"])
    for p in _pool(session):
        sens = _sensation_of(p, season)
        if not sens:
            continue
        start = float(sens["start_ovr"])
        total = float(sens["target_ovr"]) - start
        done = list(sens.get("done") or [])
        for (m, d), share in SENSATION_CHECKPOINTS:
            key = f"{m:02d}-{d:02d}"
            when = _dt.date(season + (1 if m < 7 else 0), m, d)
            if today < when or key in done:
                continue
            before = _ovr(p)
            _raise(p, total * share)
            after = _ovr(p)
            _set_pot(p, max(_pot(p), after + 4.0))
            done.append(key)
            sens["done"] = done
            nm, club = _name(p), club_label(getattr(p, "_euro_club", None))
            code = clubs().get(getattr(p, "_euro_club", None) or "", {}).get("league", "")
            lg = LEAGUES.get(code, {}).get("name", code)
            line = _sensation_line(st, p)
            rank = _league_rank_points(st, p)
            iso = when.isoformat()
            if len(done) == 1:
                _news(st, iso, "sensation", f"Who is {nm}? The {club} forward has {line} and sits {('#' + str(rank)) if rank else 'near the top'} in {lg} scoring.", pid=_pk(p))
            elif len(done) == 2:
                sens["revealed"] = True
                _news(st, iso, "sensation", f"{nm} is the story of the {lg}: {line}, #{rank} in scoring. Overall {sens['start_ovr']} → {round(after)}. His contract ends this spring.", pid=_pk(p))
                _popup(session, f"euro_sensation:{season}:{_pk(p)}", {
                    "kind": "euro_report", "gm_alert": True, "theme": "positive", "source_label": "European Scouting",
                    "headline": f"Nobody drafted him. Now {nm} is tearing up the {lg}",
                    "summary": (f"{nm} ({_age(p)}, {club}) has {line} and sits #{rank} in {lg} scoring. Your scouts now grade him "
                                f"{round(after)} overall with a ceiling near {round(_pot(p))}, up from {sens['start_ovr']} in September. "
                                "His deal ends this spring and he has an NHL out-clause. Every club will be calling."),
                    "actions": [{"id": "open_europe", "label": "Scout him", "primary": True}],
                })
            else:
                _news(st, iso, "sensation", f"{nm} keeps rolling: {line}. NHL scouts are at every {club} game.", pid=_pk(p))


def _finish_sensation(session: Any, st: Dict[str, Any], p: Any, report: List[Dict[str, Any]]) -> None:
    season = int(st["season"])
    sens = _sensation_of(p, season)
    if not sens:
        return
    before = _ovr(p)
    _raise(p, max(0.0, float(sens["target_ovr"]) - before))
    after = _ovr(p)
    _set_pot(p, max(_pot(p), float(sens["target_pot"])))
    p._euro_breakout = season
    p._euro_sensation_hot = season
    sens["final_ovr"] = round(after)
    r = (st.get("players") or {}).get(_pk(p)) or {}
    report.append({"pid": _pk(p), "fa_id": _pid_fa(p), "name": _name(p), "league": r.get("league"),
                   "club": club_label(getattr(p, "_euro_club", None)), "age": _age(p), "before": int(sens["start_ovr"]),
                   "after": round(after), "gain": round(after - float(sens["start_ovr"]), 1),
                   "line": _sensation_line(st, p) or "a breakout season", "sensation": True})
    code = r.get("league")
    _news(st, _dt.date(season + 1, *SEASON_CLOSE).isoformat(), "sensation",
          f"{_name(p)} finishes {_sensation_line(st, p)} in the {LEAGUES.get(code, {}).get('name', code)}. "
          f"Overall {sens['start_ovr']} → {round(after)}. He's a free agent, and NHL clubs are lining up. He decides by June 1.", pid=_pk(p))


def _sensation_ask(p: Any) -> Tuple[float, int]:
    o = _ovr(p)
    return round(max(1.5, min(9.5, 1.5 + (o - 74.0) * 0.55)), 2), 2


def _resolve_sensation_market(session: Any, st: Dict[str, Any], today: _dt.date) -> None:
    """June 1: a hot European nobody signed picks the best NHL suitor that can fit him."""
    season = int(st["season"])
    deadline = _dt.date(season + 1, *SENSATION_DECISION)
    if today < deadline:
        return
    lg = _league_obj(session)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    for p in list(_pool(session)):
        if int(getattr(p, "_euro_sensation_hot", 0) or 0) != season or getattr(p, "_euro_market_done", 0) == season:
            continue
        p._euro_market_done = season
        aav, years = _sensation_ask(p)
        rivals = []
        try:
            from services.contract_economy import evaluate_team_position_needs  # type: ignore
        except Exception:
            evaluate_team_position_needs = None  # type: ignore
        scored = []
        for t in list(getattr(lg, "teams", None) or []):
            tid = str(getattr(t, "team_id", "") or "")
            if not tid or tid == user_tid:
                continue
            room = 0.0
            if evaluate_team_position_needs is not None:
                try:
                    ctx = evaluate_team_position_needs(t, lg, getattr(session, "sim", None), season_year=season)
                    room = max(float(ctx.get("cap_space_m", 0) or 0), float(ctx.get("spendable_cap_space_m", 0) or 0))
                except Exception:
                    room = 0.0
            if room >= aav:
                scored.append((room + _rng("suitor", season, tid).uniform(0, 4), tid))
        scored.sort(reverse=True)
        suitors = len(scored)
        for _room, tid in scored[:4]:
            rivals.append({"team_id": tid, "aav_m": aav, "years": years})
        row = None
        if rivals:
            try:
                from services.fa_market_engine import sign_with_best_cpu_rival

                row = sign_with_best_cpu_rival(session, p, rivals)
            except Exception:
                _swallowed_log.debug("sensation signing failed", exc_info=True)
        if row:
            _news(st, today.isoformat(), "to_nhl",
                  f"{_name(p)} picks the {row.get('team_name')} over {max(1, suitors - 1)} other suitors: ${aav}M × {years}.", pid=_pk(p))
            _popup(session, f"euro_sensation_signed:{season}:{_pk(p)}", {
                "kind": "breaking_news", "theme": "info", "source_label": "European Scouting",
                "headline": f"{_name(p)} signs with the {row.get('team_name')}",
                "summary": f"The European breakout of the year chose the {row.get('team_name')} (${aav}M × {years}).",
            })


# ----------------------------------------------------------------- season close
def _expected_ppg(code: str, bucket: str, ovr: float, calib: Optional[Dict[str, Any]] = None) -> float:
    c = (calib or {}).get(f"{code}:{bucket}")
    if c:
        base, center = c["ppg"], c["ovr"]
    else:
        base, center = (0.32 if bucket == "D" else 0.58), LEAGUES[code]["center"]
    return max(0.10, base * (1.0 + (ovr - center) * 0.045))


def calibration(st: Dict[str, Any]) -> Dict[str, Any]:
    """League-wide mean production and overall for each league and position.

    Expectations come from the season itself, so 'above expectation' always means
    above what players of his overall are actually scoring in that league."""
    out: Dict[str, Any] = {}
    sums: Dict[str, List[float]] = {}
    for r in (st.get("players") or {}).values():
        if r.get("bucket") not in ("F", "D") or int(r.get("gp") or 0) < 15:
            continue
        k = f"{r['league']}:{r['bucket']}"
        a = sums.setdefault(k, [0.0, 0.0, 0.0])
        a[0] += r["p"] / r["gp"]
        a[1] += float(r.get("ovr_start") or 65)
        a[2] += 1
    for k, (ppg, ovr, n) in sums.items():
        if n >= 6:
            out[k] = {"ppg": ppg / n, "ovr": ovr / n}
    return out


def performance_index(r: Dict[str, Any], calib: Optional[Dict[str, Any]] = None) -> Optional[float]:
    code = r.get("league")
    if code not in LEAGUES or int(r.get("gp") or 0) < 10:
        return None
    if r.get("bucket") == "G":
        if int(r.get("sa") or 0) < 200:
            return None
        sv = 1.0 - r["ga"] / max(1, r["sa"])
        return max(-0.6, min(1.2, (sv - 0.912) / 0.010 * 0.3))
    exp = _expected_ppg(code, r.get("bucket") or "F", float(r.get("ovr_start") or 65), calib)
    ppg = r["p"] / max(1, r["gp"])
    return max(-0.6, min(1.2, (ppg - exp) / exp))


def nhle_per82(r: Dict[str, Any]) -> Optional[float]:
    code = r.get("league")
    if code not in LEAGUES or r.get("bucket") == "G" or int(r.get("gp") or 0) <= 0:
        return None
    return round(r["p"] / r["gp"] * LEAGUES[code]["nhle"] * 84.0, 1)


def _raise(p: Any, gain: float) -> float:
    try:
        from app.sim_engine.entities.player import persist_recomputed_ovr
        from services.real_nhl_roster_importer import align_attribute_ovr_to_target

        before = _ovr(p)
        align_attribute_ovr_to_target(p, max(0.40, min(0.97, (before + gain) / 99.0)), rounds=30)
        try:
            persist_recomputed_ovr(p)
            if hasattr(p, "_invalidate_ovr_memo"):
                p._invalidate_ovr_memo()
        except Exception:
            pass
        return _ovr(p) - before
    except Exception:
        _swallowed_log.debug("euro development failed", exc_info=True)
        return 0.0


def _age_mult(age: int, gain: float) -> float:
    if gain < 0:
        return 1.0 if age >= 27 else 0.6
    if age <= 23:
        return 1.15
    if age <= 26:
        return 1.0
    if age <= 29:
        return 0.8
    if age <= 32:
        return 0.45
    return 0.25


def _close_season(session: Any, st: Dict[str, Any], today: _dt.date) -> None:
    season = int(st["season"])
    rows = st.get("players") or {}
    by_pid = {_pk(p): p for p in _pool(session)}
    report: List[Dict[str, Any]] = []
    calib = calibration(st)
    st["calib"] = calib
    for pid, r in rows.items():
        p = by_pid.get(pid)
        if p is None:
            continue
        if _sensation_of(p, season):
            _finish_sensation(session, st, p, report)
            continue
        perf = performance_index(r, calib)
        if perf is None:
            continue
        rel = min(1.0, r["gp"] / 40.0)
        gain = max(-2.5, min(4.5, perf * rel * 4.0))
        gain *= _age_mult(_age(p), gain)
        if abs(gain) < 0.5:
            continue
        before = _ovr(p)
        real = _raise(p, gain)
        if abs(real) < 0.3:
            continue
        after = _ovr(p)
        pot = _pot(p)
        if real > 0 and after >= pot - 1.0:
            # Late bloomer: the season showed a ceiling nobody had on him.
            _set_pot(p, after + _rng("eurobloom", season, pid).uniform(1.0, 3.0))
        if real >= 3.0:
            p._euro_breakout = season
        report.append({"pid": pid, "fa_id": r.get("fa_id"), "name": r["name"], "league": r["league"],
                       "club": club_label(r.get("club")), "age": _age(p), "before": round(before), "after": round(after),
                       "gain": round(real, 1), "line": f"{r['g']}-{r['a']}-{r['p']} in {r['gp']} GP" if r.get("bucket") != "G"
                       else f".{int(round((1 - r['ga'] / max(1, r['sa'])) * 1000)):03d} SV% in {r['gp']} GP"})
    report.sort(key=lambda x: -abs(x["gain"]))
    st["dev_report"] = report[:60]

    # awards
    awards: Dict[str, Any] = {}
    for code in LEAGUE_ORDER:
        lrows = [r for r in rows.values() if r.get("league") == code]
        sk = [r for r in lrows if r.get("bucket") != "G" and r["gp"] >= 20]
        gk = [r for r in lrows if r.get("bucket") == "G" and r["gp"] >= 20 and r["sa"] > 0]
        a: Dict[str, Any] = {}
        if sk:
            mvp = max(sk, key=lambda r: (r["p"], r["g"]))
            sniper = max(sk, key=lambda r: (r["g"], r["p"]))
            d = [r for r in sk if r.get("bucket") == "D"]
            a["mvp"] = {"pid": mvp["pid"], "name": mvp["name"], "club": club_label(mvp["club"]), "line": f"{mvp['g']}-{mvp['a']}-{mvp['p']}"}
            a["top_goals"] = {"pid": sniper["pid"], "name": sniper["name"], "club": club_label(sniper["club"]), "line": f"{sniper['g']} goals"}
            if d:
                bd = max(d, key=lambda r: (r["p"], r["pm"]))
                a["best_d"] = {"pid": bd["pid"], "name": bd["name"], "club": club_label(bd["club"]), "line": f"{bd['p']} pts, {bd['pm']:+d}"}
        if gk:
            bg = max(gk, key=lambda r: 1.0 - r["ga"] / max(1, r["sa"]))
            a["best_g"] = {"pid": bg["pid"], "name": bg["name"], "club": club_label(bg["club"]),
                           "line": f".{int(round((1 - bg['ga'] / max(1, bg['sa'])) * 1000)):03d} SV%"}
        awards[code] = a
    st["awards"] = awards

    # contracts tick down; expiring players are European free agents until September
    expiring = 0
    for p in _pool(session):
        if not getattr(p, "_euro_club", None):
            continue
        c = _contract(p)
        c["years_left"] = max(0, int(c.get("years_left") or 0) - 1)
        p._euro_contract = c
        if c["years_left"] == 0:
            expiring += 1
    st["closed"] = True
    iso = today.isoformat()
    _news(st, iso, "season_close", f"European seasons are over. {expiring} players' contracts have expired, and NHL clubs can sign them now. NHL out-clauses open May 1.")
    top = sorted([x for x in report if x["gain"] > 0], key=lambda x: (not x.get("sensation"), -x["gain"]))[:3]
    if top or expiring:
        _popup(session, f"euro_close:{season}", {
            "kind": "euro_report", "gm_alert": True, "theme": "info", "source_label": "European Scouting",
            "headline": "European seasons wrap up: free agents available",
            "summary": (f"{expiring} players' European contracts have expired. NHL out-clauses open May 1 and close Jun 30. "
                        + ("Breakouts: " + "; ".join(f"{x['name']} ({x['club']}) {x['before']}→{x['after']}" for x in top) if top else "")),
            "actions": [{"id": "open_europe", "label": "European leagues", "primary": True}],
        })


# ----------------------------------------------------------------- rollover (September)
def _archive_line(st: Dict[str, Any], r: Dict[str, Any]) -> None:
    if int(r.get("gp") or 0) <= 0:
        return
    car = st.setdefault("careers", {})
    lines = list(car.get(r["pid"]) or [])
    line = {k: r.get(k) for k in ("gp", "g", "a", "p", "pm", "pim", "w", "l", "otl", "sa", "ga", "so", "toi_sec", "bucket")}
    line.update({"season": int(st["season"]), "league": r.get("league"), "club": club_label(r.get("club")),
                 "ovr": r.get("ovr_start")})
    lines = [x for x in lines if x.get("season") != line["season"]] + [line]
    car[r["pid"]] = lines[-CAREER_CAP:]


def _choose_league_for(p: Any, rng: random.Random) -> str:
    o = _ovr(p)
    home = _HOME_LEAGUE.get(_nationality(p))
    fits = [c for c in LEAGUE_ORDER if LEAGUES[c]["band"][0] - 2 <= o <= LEAGUES[c]["band"][1] + 4]
    if home in fits and rng.random() < 0.6:
        return home
    if not fits:
        return "KHL" if o >= 72 else "DEL"
    # The money is in the KHL and Switzerland.
    weights = [(c, LEAGUES[c]["pay"] * (1.4 if c == home else 1.0)) for c in fits]
    return _weighted_choice(rng, weights)


def _club_with_room(session: Any, code: str, bucket: str, rng: random.Random) -> Optional[str]:
    rosters = _rosters(session)
    opts = [c["id"] for c in league_clubs(code) if _open_slots(rosters[c["id"]], code)[bucket] > 0]
    if not opts:
        # Bump the weakest tracked player at a random club back to the free list.
        c = rng.choice(league_clubs(code))
        same = [q for q in rosters[c["id"]] if _bucket(q) == bucket]
        if same:
            worst = min(same, key=_ovr)
            _set_club(worst, None)
        return c["id"]
    return rng.choice(opts)


EXPIRED_RESOLVE_MD = (8, 15)


def _resolve_expired(session: Any, st: Dict[str, Any], season: int) -> int:
    """Aug 15: European clubs re-sign their unsigned free agents, or a richer league raids them."""
    old = int(st.get("expired_pending_from") or (season - 1))
    rng = _rng("euro-expired", getattr(session, "session_id", ""), season)
    iso = _dt.date(season, *EXPIRED_RESOLVE_MD).isoformat()
    moved = 0
    for p in list(_pool(session)):
        cid = getattr(p, "_euro_club", None)
        if not cid or int(_contract(p).get("years_left") or 0) > 0:
            continue
        code = clubs()[cid]["league"]
        breakout = int(getattr(p, "_euro_breakout", 0) or 0) == old
        if breakout and code not in ("KHL", "NL") and rng.random() < 0.55:
            dest = "KHL" if _ovr(p) >= 72 else "NL"
            ncid = _club_with_room(session, dest, _bucket(p), rng)
            _set_club(p, ncid, years=_contract_years_roll(rng, p), out_clause=_out_clause_roll(rng, dest, p))
            _news(st, iso, "transfer", f"{_name(p)} leaves {club_label(cid)} for {club_label(ncid)} ({LEAGUES[dest]['name']}) after a breakout year.")
            moved += 1
        elif rng.random() < 0.78:
            _set_club(p, cid, years=_contract_years_roll(rng, p), out_clause=_out_clause_roll(rng, code, p))
        else:
            dest = _choose_league_for(p, rng)
            ncid = _club_with_room(session, dest, _bucket(p), rng)
            _set_club(p, ncid, years=_contract_years_roll(rng, p), out_clause=_out_clause_roll(rng, dest, p))
            if _ovr(p) >= 70:
                _news(st, iso, "transfer", f"{_name(p)} moves from {club_label(cid)} to {club_label(ncid)}.")
            moved += 1

    st["expired_resolved"] = int(season)
    st.pop("expired_pending_from", None)
    refresh_signability_flags(session)
    return moved


RELEASE_ODDS = {"KHL": 0.15, "NL": 0.35, "SHL": 0.55, "LIIGA": 0.6, "DEL": 0.6, "CZE": 0.65}


def request_release(session: Any, pid: str) -> Dict[str, Any]:
    """Ask a European club to release a player under contract so an NHL club can sign him."""
    st = ensure_state(session)
    p = next((x for x in _pool(session) if _pk(x) == str(pid)), None)
    if p is None:
        return {"ok": False, "reason": "He isn't in Europe."}
    ok, why = signability(session, p)
    if ok:
        return {"ok": True, "released": True, "reason": "He's already free to sign."}
    cid = getattr(p, "_euro_club", None)
    if not cid:
        return {"ok": False, "reason": why}
    season = int(st.get("season") or 0)
    asks = st.setdefault("release_asks", {})
    key = f"{season}:{pid}"
    if key in asks:
        return {"ok": False, "reason": f"{club_label(cid)} already answered this season: {asks[key]}."}
    code = clubs().get(cid, {}).get("league", "")
    chance = RELEASE_ODDS.get(code, 0.45)
    if _ovr(p) >= 76:
        chance -= 0.15  # a club's star is harder to pry loose
    if _age(p) <= 27 and _ovr(p) >= 68:
        chance += 0.15  # he wants his NHL shot and pushes for it
    today = _today(session)
    if today is not None and (today.month in (5, 6) or today.month >= 7 and today.month <= 8):
        chance += 0.1  # offseason releases are easier than mid-season ones
    chance = max(0.05, min(0.9, chance))
    roll = _rng("release", getattr(session, "session_id", ""), pid, season).random()
    iso = (today or _dt.date(season, 9, 1)).isoformat()
    if roll < chance:
        c = _contract(p)
        c["years_left"] = 0
        c["out_clause"] = False
        p._euro_contract = c
        asks[key] = "released"
        refresh_signability_flags(session)
        _news(st, iso, "release", f"{club_label(cid)} release {_name(p)} from his contract so he can sign in the NHL.")
        return {"ok": True, "released": True, "chance": round(chance, 2),
                "reason": f"{club_label(cid)} agreed to release him. He's a free agent now."}
    asks[key] = "refused"
    return {"ok": True, "released": False, "chance": round(chance, 2),
            "reason": f"{club_label(cid)} refused to release him. He stays under contract."}


def _rollover(session: Any, st: Dict[str, Any], new_season: int) -> None:
    old = int(st["season"])
    rng = _rng("euro-roll", getattr(session, "session_id", ""), new_season)
    iso = _dt.date(new_season, *SEASON_START).isoformat()
    lg = _league_obj(session)
    if not st.get("closed"):
        st["closed"] = True  # season never reached April (fresh save mid-summer)
    for r in (st.get("players") or {}).values():
        _archive_line(st, r)
    arch = st.setdefault("archive", {})
    arch[str(old)] = {
        "tables": {c: [{k: r[k] for k in ("club", "name", "gp", "w", "otw", "otl", "l", "pts", "gf", "ga")} for r in _sorted_table(st, c)]
                   for c in LEAGUE_ORDER},
        "awards": st.get("awards") or {},
        "dev_report": (st.get("dev_report") or [])[:20],
    }
    for k in sorted(arch.keys())[:-5]:
        arch.pop(k, None)

    # retirements
    pool = list(getattr(lg, "overseas_free_agents", None) or [])
    keep = []
    for p in pool:
        age, o = _age(p), _ovr(p)
        if getattr(p, "retired", False):
            continue
        chance = 0.55 if age >= 37 else (0.35 if age >= 35 and o < 66 else (0.15 if age >= 34 and o < 62 else 0.0))
        if chance and rng.random() < chance:
            try:
                p.retired = True
            except Exception:
                pass
            if o >= 70 and getattr(p, "_euro_club", None):
                _news(st, iso, "retire", f"{_name(p)} retires after a career that ended at {club_label(p._euro_club)}.")
            continue
        keep.append(p)
    lg.overseas_free_agents = keep

    # Expired deals stay open through NHL free agency (July 1 → Aug 14); clubs re-sign or
    # lose them on Aug 15 (_resolve_expired). Resolving here, on July 1, made every expired
    # European unsignable the day NHL free agency opened.
    st["expired_pending_from"] = old
    moved = 0
    # NHL free agents nobody signed by camp go overseas
    fas = list(getattr(lg, "free_agents", None) or [])
    cands = [p for p in fas if not getattr(p, "retired", False) and 22 <= _age(p) <= 34 and 60.0 <= _ovr(p) <= 80.0
             and not getattr(p, "ufa_exclusive", False)]
    cands.sort(key=lambda p: -_ovr(p))
    room = max(0, len(fas) - 60)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    went = 0
    for p in cands:
        if went >= room:
            break
        if rng.random() > (0.55 if _ovr(p) >= 66 else 0.35):
            continue
        dest = _choose_league_for(p, rng)
        ncid = _club_with_room(session, dest, _bucket(p), rng)
        fas = [q for q in fas if q is not p]
        overseas = list(getattr(lg, "overseas_free_agents", None) or [])
        overseas.append(p)
        lg.overseas_free_agents = overseas
        _set_club(p, ncid, years=1 if _age(p) >= 29 else rng.choice([1, 2]), out_clause=rng.random() < 0.6)
        p._euro_ex_nhl = True
        went += 1
        prev = str(getattr(p, "ufa_from_team_id", "") or getattr(p, "previous_nhl_team_id", "") or "")
        if _ovr(p) >= 70 or prev == user_tid:
            _news(st, iso, "from_nhl", f"Unsigned NHL free agent {_name(p)} signs with {club_label(ncid)} ({LEAGUES[dest]['name']}).",
                  yours=prev == user_tid)
    lg.free_agents = fas

    # new season
    st.update(_fresh_season_state(new_season))
    _fill_clubs(session, st, rng, spawn=True, iso=iso)
    for p in _pool(session):
        if not getattr(p, "_euro_club", None):
            _set_club(p, None)
    _pick_sensations(session, st, rng)
    _pick_imports(session, st, rng)
    if moved or went:
        _news(st, iso, "window", f"Summer transfer window: {moved} European moves, {went} unsigned NHL free agents signed overseas.")


# ----------------------------------------------------------------- payloads
def _player_row_out(session: Any, st: Dict[str, Any], p: Any, today: Optional[_dt.date], calib: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pid = _pk(p)
    r = (st.get("players") or {}).get(pid) or {}
    cid = getattr(p, "_euro_club", None)
    code = clubs().get(cid, {}).get("league") if cid else None
    ok, why = signability(session, p, today)
    c = _contract(p)
    car = (st.get("careers") or {}).get(pid) or []
    last = car[-1] if car else None
    out = {
        "pid": pid, "player_id": _pid_fa(p), "name": _name(p), "age": _age(p), "pos": _pos_label(p), "bucket": _bucket(p),
        "nat": _nationality(p), "ovr": round(_ovr(p)), "pot": round(_pot(p)),
        "club": club_label(cid) if cid else "Unsigned", "club_id": cid, "league": code,
        "league_name": LEAGUES[code]["name"] if code else "Free agent",
        "years_left": int(c.get("years_left") or 0) if cid else 0, "out_clause": bool(c.get("out_clause")) if cid else False,
        "signable": ok, "status": why, "ex_nhl": bool(getattr(p, "_euro_ex_nhl", False)),
        "sensation": bool((_sensation_of(p, int(st.get("season") or 0)) or {}).get("revealed"))
        or int(getattr(p, "_euro_sensation_hot", 0) or 0) in (int(st.get("season") or 0), int(st.get("season") or 0) - 1),
        "breakout": int(getattr(p, "_euro_breakout", 0) or 0) in (int(st.get("season") or 0), int(st.get("season") or 0) - 1)
        and int(getattr(p, "_euro_breakout", 0) or 0) > 0,
        "gp": r.get("gp", 0), "g": r.get("g", 0), "a": r.get("a", 0), "p": r.get("p", 0), "pm": r.get("pm", 0),
        "nhle82": nhle_per82(r) if r else None, "perf": (round(performance_index(r, calib), 2) if r and performance_index(r, calib) is not None else None),
        "ask_m": float(getattr(p, "aav_m", 0.0) or 0.0),
    }
    if out["bucket"] == "G" and r.get("sa"):
        out.update({"sv": round(1.0 - r["ga"] / max(1, r["sa"]), 3), "gaa": round(r["ga"] * 3600.0 / max(1, r["toi_sec"]), 2),
                    "w": r.get("w", 0), "so": r.get("so", 0)})
    if last and not r.get("gp"):
        out["last_season"] = last
    return out


def _phase_label(st: Dict[str, Any], today: Optional[_dt.date]) -> Dict[str, str]:
    if today is None:
        return {"key": "off", "label": "Offseason"}
    s = int(st["season"])
    if today < _dt.date(s, *SEASON_START):
        return {"key": "summer", "label": "Summer transfer window"}
    if today <= _dt.date(s + 1, 3, 8):
        start = _dt.date(s, *SEASON_START)
        return {"key": "regular", "label": f"Regular season · week {max(1, (today - start).days // 7 + 1)}"}
    if not st.get("closed"):
        return {"key": "playoffs", "label": "Playoffs"}
    lo, hi = _dt.date(s + 1, *OUT_CLAUSE_OPEN), _dt.date(s + 1, *OUT_CLAUSE_CLOSE)
    if lo <= today <= hi:
        return {"key": "outclause", "label": "NHL out-clause window open · closes Jun 30"}
    if today < lo:
        return {"key": "fa", "label": "Season over · European free agents available"}
    return {"key": "summer", "label": "Summer · expired deals are free agents"}


def build_europe_payload(session: Any, league: str = "KHL", watch: str = "signable") -> Dict[str, Any]:
    today = _today(session)
    try:
        sync_euro_to_date(session, today.isoformat() if today else None)
    except Exception:
        _swallowed_log.warning("euro sync failed", exc_info=True)
    st = ensure_state(session, today)
    code = str(league or "KHL").upper()
    if code not in LEAGUES:
        code = "KHL"
    L = LEAGUES[code]
    rosters = _rosters(session)
    rows = st.get("players") or {}
    calib = calibration(st)

    table = []
    for i, r in enumerate(_sorted_table(st, code)):
        club = clubs()[r["club"]]
        table.append({**{k: r.get(k) for k in ("club", "name", "gp", "w", "otw", "otl", "l", "pts", "gf", "ga")},
                      "rank": i + 1, "city": club["city"], "last10": "".join(r.get("last10") or []),
                      "playoff_line": i + 1 == int(L["playoff_teams"]),
                      "tracked": len(rosters.get(r["club"], []))})

    lrows = [r for r in rows.values() if r.get("league") == code]
    sk = [r for r in lrows if r.get("bucket") != "G" and r["gp"] > 0]
    gk = [r for r in lrows if r.get("bucket") == "G" and r["gp"] >= 3 and r["sa"] > 0]
    by_pid = {_pk(p): p for p in _pool(session)}

    def lead(r: Dict[str, Any], val: Any) -> Dict[str, Any]:
        p = by_pid.get(r["pid"])
        ok, _why = signability(session, p, today) if p is not None else (False, "")
        return {"pid": r["pid"], "player_id": r.get("fa_id"), "name": r["name"], "pos": r["pos"], "age": r["age"],
                "club": club_label(r["club"]), "gp": r["gp"], "value": val, "signable": ok, "in_europe": p is not None,
                "ovr": round(_ovr(p)) if p is not None else r.get("ovr_start")}

    leaders = {
        "points": [lead(r, r["p"]) for r in sorted(sk, key=lambda r: (-r["p"], -r["g"]))[:10]],
        "goals": [lead(r, r["g"]) for r in sorted(sk, key=lambda r: (-r["g"], -r["p"]))[:10]],
        "defense": [lead(r, r["p"]) for r in sorted([r for r in sk if r.get("bucket") == "D"], key=lambda r: (-r["p"], -r["pm"]))[:10]],
        "nhle": [lead(r, nhle_per82(r)) for r in sorted([r for r in sk if r["gp"] >= 10], key=lambda r: -(nhle_per82(r) or 0))[:10]],
        "goalies": [lead(r, round(1.0 - r["ga"] / max(1, r["sa"]), 3)) for r in sorted(gk, key=lambda r: -(1.0 - r["ga"] / max(1, r["sa"])))[:10]],
    }

    po = st["playoffs"].get(code)
    playoffs = None
    if isinstance(po, dict):
        shown = int(st["revealed"].get(code) or 0)
        playoffs = {
            "rounds": [[{"high": club_label(s["high"]), "low": club_label(s["low"]), "high_wins": s["high_wins"],
                         "low_wins": s["low_wins"], "winner": club_label(s["winner"])} for s in rnd] for rnd in po["rounds"][:shown]],
            "total_rounds": len(po["rounds"]), "start_iso": po["start_iso"],
            "champion": club_label(po["champion"]) if shown >= len(po["rounds"]) else None,
        }

    # NHL watch list across every league
    watch_key = str(watch or "signable")
    pool_rows = [_player_row_out(session, st, p, today, calib) for p in _pool(session)]
    def keep(x: Dict[str, Any]) -> bool:
        if watch_key == "signable":
            return x["signable"] and x["ovr"] >= 62
        if watch_key == "outclause":
            return x["out_clause"] and x["years_left"] > 0
        if watch_key == "expiring":
            return x["club_id"] is not None and x["years_left"] <= 1
        if watch_key == "breakouts":
            return bool(x["breakout"]) or (x["perf"] or 0) >= 0.35
        if watch_key == "ex_nhl":
            return x["ex_nhl"]
        if watch_key == "sensation":
            return x["sensation"]
        if watch_key == "young":
            return x["age"] <= 24 and x["pot"] >= 72
        if watch_key == "league":
            return x["league"] == code
        return True
    watch_rows = [x for x in pool_rows if keep(x)]
    watch_rows.sort(key=lambda x: (0 if x["signable"] else 1, -(x["ovr"] + (x["nhle82"] or 0) * 0.15)))

    counts = {
        "signable": sum(1 for x in pool_rows if x["signable"] and x["ovr"] >= 62),
        "outclause": sum(1 for x in pool_rows if x["out_clause"] and x["years_left"] > 0),
        "expiring": sum(1 for x in pool_rows if x["club_id"] is not None and x["years_left"] <= 1),
        "ex_nhl": sum(1 for x in pool_rows if x["ex_nhl"]),
        "sensation": sum(1 for x in pool_rows if x["sensation"]),
        "players": len(pool_rows),
    }
    return {
        "ok": True,
        "season": int(st["season"]),
        "season_label": f"{st['season']}-{str(int(st['season']) + 1)[-2:]}",
        "today": today.isoformat() if today else None,
        "phase": _phase_label(st, today),
        "leagues": [{"code": c, "name": LEAGUES[c]["name"], "full": LEAGUES[c]["full"], "flag": LEAGUES[c]["flag"],
                     "country": LEAGUES[c]["country"], "nhle": LEAGUES[c]["nhle"], "trophy": LEAGUES[c]["trophy"],
                     "clubs": len(league_clubs(c)), "gp": LEAGUES[c]["gp"], "points": LEAGUES[c]["points"],
                     "champion": (st["champions"].get(c) or [{}])[-1].get("name")} for c in LEAGUE_ORDER],
        "league": {"code": code, **{k: L[k] for k in ("name", "full", "country", "flag", "nhle", "trophy", "gp", "points", "playoff_teams")},
                   "table": table, "leaders": leaders, "playoffs": playoffs, "awards": (st.get("awards") or {}).get(code) or {},
                   "champions": list(reversed(st["champions"].get(code) or []))[:8]},
        "watch": {"filter": watch_key, "rows": watch_rows[:160], "counts": counts},
        "news": list(reversed(st.get("news") or []))[:30],
        "dev_report": (st.get("dev_report") or [])[:20],
    }


def build_euro_ledger_payload(session: Any, league: str = "KHL") -> Dict[str, Any]:
    """Stats Central: the AHL ledger shape (teams / skaters / goalies) for one European league."""
    today = _today(session)
    try:
        sync_euro_to_date(session, today.isoformat() if today else None)
    except Exception:
        _swallowed_log.warning("euro sync failed", exc_info=True)
    st = ensure_state(session, today)
    code = str(league or "KHL").upper()
    if code not in LEAGUES:
        code = "KHL"
    L = LEAGUES[code]
    max_pts = 2.0 if L["points"] == "2pt" else 3.0
    trows = []
    for r in _sorted_table(st, code):
        gp = max(1, int(r.get("gp") or 0))
        last = list(r.get("last10") or [])
        streak = ""
        if last:
            k = last[-1]
            n = 0
            for x in reversed(last):
                if x != k:
                    break
                n += 1
            streak = f"{'W' if k == 'W' else ('OT' if k == 'O' else 'L')}{n}"
        sf, sa = int(r.get("sf") or 0), int(r.get("sa") or 0)
        trows.append({
            "team_id": r["club"], "name": r["name"], "parent_abbr": L["name"], "gp": r["gp"],
            "w": r["w"] + r["otw"], "l": r["l"], "otl": r["otl"], "pts": r["pts"],
            "pts_pct": round(r["pts"] / (max_pts * gp), 3), "gf": r["gf"], "ga": r["ga"], "diff": r["gf"] - r["ga"],
            "shots": sf, "shots_against": sa,
            "sh_pct": round(r["gf"] / max(1, sf) * 100, 1) if sf else 0.0,
            "sv_pct": round(1 - r["ga"] / max(1, sa), 3) if sa else 0.0,
            "last10": f"{last.count('W')}-{last.count('L')}-{last.count('O')}", "streak": streak, "user": False,
        })
    by_pid = {_pk(p): p for p in _pool(session)}
    skaters, goalies = [], []
    for r in (st.get("players") or {}).values():
        if r.get("league") != code or not r.get("gp"):
            continue
        gp = max(1, r["gp"])
        p = by_pid.get(r["pid"])
        ok = bool(getattr(p, "_euro_signable_flag", False)) if p is not None else False
        base = {"player_id": r.get("fa_id") or r["pid"], "name": r["name"], "team": club_label(r.get("club")),
                "team_id": r.get("club"), "parent_abbr": L["name"], "age": r.get("age"),
                "ovr": round(_ovr(p)) if p is not None else r.get("ovr_start"), "pot": round(_pot(p)) if p is not None else None,
                "gp": r["gp"], "user_org": False, "signable": ok, "in_europe": p is not None}
        if r.get("bucket") == "G":
            sa = r.get("sa") or 0
            goalies.append({**base, "pos": "G", "w": r["w"], "l": r["l"], "otl": r["otl"], "so": r["so"],
                            "sv_pct": round(1 - r["ga"] / sa, 3) if sa else None,
                            "gaa": round(r["ga"] * 3600 / max(1, r["toi_sec"]), 2)})
        else:
            skaters.append({**base, "pos": "D" if r.get("bucket") == "D" else "F", "g": r["g"], "a": r["a"], "p": r["p"],
                            "pm": r["pm"], "pim": r["pim"], "sog": r["shots"], "toi": round(r["toi_sec"] / 60.0 / gp, 1),
                            "ppg": round(r["p"] / gp, 2), "nhle82": nhle_per82(r)})
    skaters.sort(key=lambda r: (r["p"], r["g"]), reverse=True)
    goalies.sort(key=lambda r: (r["w"], r["sv_pct"] or 0), reverse=True)
    return {"season": int(st["season"]), "league": code, "league_name": L["name"], "league_full": L["full"],
            "leagues": [{"code": c, "name": LEAGUES[c]["name"]} for c in LEAGUE_ORDER],
            "points_system": L["points"], "last_game_date": st.get("last_iso") or None,
            "teams": trows, "skaters": skaters, "goalies": goalies}


def build_europe_player_payload(session: Any, pid: str) -> Dict[str, Any]:
    today = _today(session)
    st = ensure_state(session, today)
    p = next((q for q in _pool(session) if _pk(q) == str(pid) or _pid_fa(q) == str(pid)), None)
    if p is None:
        return {"ok": False, "reason": "Player is no longer in Europe"}
    row = _player_row_out(session, st, p, today, calibration(st))
    k = _pk(p)
    car = list((st.get("careers") or {}).get(k) or [])
    cur = (st.get("players") or {}).get(k)
    lines = []
    for x in car:
        lines.append({**x, "nhle82": round(x["p"] / x["gp"] * LEAGUES.get(x.get("league"), {}).get("nhle", 0.5) * 84, 1)
                      if x.get("gp") and x.get("bucket") != "G" else None})
    if cur and cur.get("gp"):
        lines.append({"season": int(st["season"]), "league": cur["league"], "club": club_label(cur["club"]), "current": True,
                      **{kk: cur.get(kk) for kk in ("gp", "g", "a", "p", "pm", "pim", "w", "l", "otl", "sa", "ga", "so", "bucket")},
                      "nhle82": nhle_per82(cur)})
    dev = [d for arch in (st.get("archive") or {}).values() for d in (arch.get("dev_report") or []) if d.get("pid") == k]
    dev += [d for d in (st.get("dev_report") or []) if d.get("pid") == k]
    story = None
    sens = getattr(p, "_euro_sensation", None)
    if isinstance(sens, dict) and (sens.get("revealed") or sens.get("final_ovr")):
        story = (f"Undrafted. {sens['start_ovr']} overall in September {sens['season']}, "
                 + (f"{sens['final_ovr']} by April." if sens.get("final_ovr") else f"{row['ovr']} and climbing.")
                 + (f" NHL clubs are lining up; he picks a team by June 1." if int(getattr(p, "_euro_sensation_hot", 0) or 0) else ""))
    return {"ok": True, "player": row, "lines": lines, "development": dev[-6:], "story": story}
