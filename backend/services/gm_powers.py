"""
GM Office — the front-office powers a real NHL GM has beyond "propose a trade".

Everything lives in ``session.gm_powers`` and plugs into the existing trade engine
through four hooks (all wired from ``services.trade_service``):

* ``strip_package``      — removes non-engine assets (future considerations) and keeps
                            pick terms on the pick dicts so the evaluator prices them.
* ``package_mults``      — merges relationship, leverage, rival, shopping, leak, injury,
                            draftee-deadline, LTIR and reunion effects into the
                            ``espionage_mults`` the trade value function already applies.
* ``extra_rule_check``   — CBA rules the validator didn't know: holiday freeze,
                            offer-sheet ban, retention re-acquire ban, owner budget.
* ``after_trade``        — registers pick protection/conditions, the FC ledger, the
                            retention broker, acquire-and-extend, coach/fan/room reaction,
                            relationship drift and the trade-tree log.

``tick`` runs once per sim day (pro-scout reports, auctions, dated trades, loans,
holds, leaks, rival bids, deadline AHL eligibility). ``build_payload`` feeds the
GM Office screen; ``run_action`` handles its buttons.

The 50 powers are numbered as in the design doc (claude/trade-hub-50-gm-powers).
"""

from __future__ import annotations

import logging
import random
import re
import zlib
from typing import Any, Dict, List, Optional, Tuple

from services.franchise_paths import ensure_simengine_path

ensure_simengine_path()

_log = logging.getLogger(__name__)

STATE_VERSION = 1
PRO_SCOUT_SLOTS = 3
PRO_SCOUT_DAYS = 4


def _pro_scout_days(session: Any) -> int:
    """A sharp pro scout (services/front_office.py) reports sooner."""
    from services.front_office import sharp

    return max(2, int(round(PRO_SCOUT_DAYS * (1.42 - 0.70 * sharp(session, "pros")))))
AUCTION_MAX_DAYS = 3
HOLD_MAX_DAYS = 10
LOAN_DAYS = 45
RIVAL_ALERT_DAYS = 7
BLUFF_DAYS = 5
FREEZE_START = (12, 19)
FREEZE_END = (12, 27)
OWNER_APPROVAL_DAYS = 10
RENTAL_PEAK_PREMIUM = 0.10

FRENZY_HOURS = list(range(9, 16))  # 9:00 → 15:00 ET deadline

TRIGGERS = {
    "playoffs": "if {team} makes the playoffs",
    "conf_final": "if {team} reaches the conference final",
    "resign": "if {player} re-signs with {team}",
    "games": "if {player} plays {n}+ games for {team}",
    "points": "if {player} scores {n}+ points for {team}",
}


# =============================================================== small helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(str(p) for p in parts).encode()) & 0xFFFFFFFF)


def _cur(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 2025) or 2025)


def _iso(session: Any) -> str:
    from services.contract_economy import summer_iso

    summer = summer_iso(session)
    if summer:
        return summer
    cal = getattr(session, "nhl_calendar", None) or []
    c = _cur(session)
    if 0 <= c < len(cal):
        return str((cal[c] or {}).get("iso") or "")
    return ""


def _md(session: Any) -> Tuple[int, int]:
    iso = _iso(session)
    try:
        return int(iso[5:7]), int(iso[8:10])
    except (TypeError, ValueError):
        return 0, 0


def _uid(session: Any) -> str:
    return str(getattr(session, "user_team_id", "") or "")


def _teams(session: Any) -> Dict[str, Any]:
    return dict(getattr(session, "team_by_id", None) or {})


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def _pid(p: Any) -> str:
    return str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")


def _abbr(team: Any) -> str:
    return str(getattr(team, "abbr", None) or getattr(team, "abbreviation", None) or getattr(team, "name", "") or "")


def _tname(team: Any) -> str:
    city = str(getattr(team, "city", "") or "")
    name = str(getattr(team, "name", "") or "")
    return (city + " " + name).strip() if city and city not in name else name or _abbr(team)


def _name(p: Any) -> str:
    try:
        from services.lineup_integrity import player_name

        return str(player_name(p))
    except Exception:
        return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _ovr(p: Any) -> float:
    try:
        from services.lineup_integrity import player_ovr

        return float(player_ovr(p))
    except Exception:
        return 60.0


def _pot(p: Any) -> float:
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        v = float(read_player_potential99(p) or 0.0)
        if v > 0:
            return v
    except Exception:
        pass
    return _ovr(p)


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or 27)
    except (TypeError, ValueError):
        return 27


def _pos(p: Any) -> str:
    ident = getattr(p, "identity", None)
    raw = getattr(ident, "position", "") if ident is not None else ""
    raw = getattr(raw, "value", raw)
    return str(raw or "").upper().split(".")[-1] or "F"


def _shoots(p: Any) -> str:
    raw = getattr(getattr(p, "identity", None), "shoots", "") or ""
    raw = getattr(raw, "value", raw)
    return str(raw or "").upper()[:1]


def _bucket(p: Any) -> str:
    pos = _pos(p)
    if pos == "G":
        return "G"
    if pos in ("D", "LD", "RD"):
        return "D"
    return "F"


def _contract(p: Any) -> Dict[str, Any]:
    c = getattr(p, "contract", None)
    if isinstance(c, dict):
        return c
    if c is None:
        return {}
    # Generated players carry a contract object. Reading it as "no contract" left their deals
    # out of every club's future cap.
    from services.contract_economy import normalize_contract_payload

    return normalize_contract_payload(p) or {}


def _cap_hit(p: Any) -> float:
    c = _contract(p)
    try:
        return float(c.get("cap_hit_m") or c.get("aav_m") or getattr(p, "cap_hit_m", 0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _years(p: Any) -> int:
    c = _contract(p)
    try:
        return int(c.get("years_remaining") if c.get("years_remaining") is not None else c.get("years") or 0)
    except (TypeError, ValueError):
        return 0


def _is_nhl_contract(p: Any) -> bool:
    c = _contract(p)
    if not c:
        return False
    return bool(c.get("is_nhl_spc", c.get("nhl_spc", True)))


def _injured(p: Any) -> bool:
    try:
        from services.lineup_integrity import is_injured

        return bool(is_injured(p))
    except Exception:
        return False


def _injury_games_left(p: Any) -> int:
    hist = list(getattr(getattr(p, "health", None), "injury_history", None) or [])
    if not hist:
        return 0
    try:
        return int((hist[-1] or {}).get("games_remaining") or 0)
    except (TypeError, ValueError, AttributeError):
        return 0


def _psych(p: Any, key: str, default: float = 0.5) -> float:
    ps = getattr(p, "psych", None)
    try:
        v = getattr(ps, key, None) if not isinstance(ps, dict) else ps.get(key)
        return float(default if v is None else v)
    except (TypeError, ValueError):
        return default


def _org(team: Any) -> List[Tuple[Any, str]]:
    out: List[Tuple[Any, str]] = []
    for attr, loc in (("roster", "NHL"), ("injured_reserve", "IR"), ("ahl_roster", "AHL"),
                      ("echl_roster", "ECHL"), ("prospect_pool", "Prospect")):
        for p in list(getattr(team, attr, None) or []):
            if p is not None and not getattr(p, "retired", False):
                out.append((p, loc))
    seen, uniq = set(), []
    for p, loc in out:
        k = _pid(p)
        if k and k not in seen:
            seen.add(k)
            uniq.append((p, loc))
    return uniq


def _find(session: Any, pid: str) -> Tuple[Any, Any, str]:
    pid = str(pid or "")
    for team in _teams(session).values():
        for p, loc in _org(team):
            if _pid(p) == pid:
                return p, team, loc
    return None, None, ""


def _stats(session: Any, pid: str) -> Dict[str, Any]:
    pss = getattr(session, "player_season_stats", None) or {}
    row = pss.get(str(pid)) if isinstance(pss, dict) else None
    return row if isinstance(row, dict) else {}


def _notify(session: Any, title: str, text: str, kind: str = "gm_office") -> None:
    notes = list(getattr(session, "notifications", None) or [])
    notes.append({
        "title": title,
        "headline": title,
        "text": text,
        "body": text,
        "source": kind,
        "calendar_iso": _iso(session),
        "day": _cur(session),
    })
    session.notifications = notes[-180:]


def _wire(session: Any, title: str, text: str, team_id: str = "") -> None:
    wire = list(getattr(session, "storyline_wire", None) or [])
    wire.append({"type": "gm_office", "headline": title, "body": text, "team_id": team_id,
                 "calendar_iso": _iso(session), "day": _cur(session)})
    session.storyline_wire = wire[-300:]


def _effects(session: Any, team_id: str, player_id: str, effects: Dict[str, Any]) -> None:
    try:
        from app.sim_engine.franchise.storyline_engine import _apply_storyline_effects

        _apply_storyline_effects(session, team_id, player_id, effects)
    except Exception:
        _log.debug("storyline effects failed", exc_info=True)


def _trade_ctx(session: Any) -> Dict[str, Any]:
    from services.trade_service import _ensure_trade_infrastructure

    return _ensure_trade_infrastructure(session)


def _days_left(dl: Dict[str, Any]) -> int:
    """0 is deadline day. ``or 99`` turned it into "no deadline": the frenzy clock could never start."""
    v = dl.get("days_to_deadline")
    return 99 if v is None else int(v)


def _deadline(session: Any) -> Dict[str, Any]:
    try:
        from services.franchise_sim import publish_trade_deadline_state

        return dict(publish_trade_deadline_state(session) or {})
    except Exception:
        return {"days_to_deadline": 99, "deadline_phase": 0.0, "freeze_active": False}


def _direction(session: Any, tid: str) -> str:
    try:
        from services.trade_finder import _direction_bucket

        return _direction_bucket(_league(session), _teams(session).get(tid), tid)
    except Exception:
        return "middle"


def _market(team: Any) -> str:
    try:
        from services.league_operations import _team_market_tier

        return str(_team_market_tier(team)[0])
    except Exception:
        return str(getattr(getattr(team, "market", None), "market_size", "medium") or "medium")


def _standing_rows(session: Any) -> Dict[str, Dict[str, Any]]:
    st = getattr(session, "standings", None)
    out: Dict[str, Dict[str, Any]] = {}
    try:
        recs = getattr(st, "records", None) or {}
        for tid, r in recs.items():
            d = vars(r) if hasattr(r, "__dict__") else dict(r)
            gp = max(1, int(d.get("gp") or 0))
            out[str(tid)] = {"gp": int(d.get("gp") or 0), "points": int(d.get("points") or 0),
                             "pct": round(int(d.get("points") or 0) / (2.0 * gp), 3),
                             "last_10": list(d.get("last_10") or [])}
    except Exception:
        _log.debug("standings read failed", exc_info=True)
    try:
        status = st.playoff_status_map() if st is not None else {}
        for tid, s in (status or {}).items():
            out.setdefault(str(tid), {})["in_playoffs"] = bool((s or {}).get("is_playoff_team"))
            out[str(tid)]["league_rank"] = (s or {}).get("league_rank")
            out[str(tid)]["bubble"] = bool((s or {}).get("is_bubble"))
    except Exception:
        _log.debug("playoff map failed", exc_info=True)
    return out


def _cap_limit(team: Any, league: Any = None, season_year: Optional[int] = None) -> float:
    try:
        from app.sim_engine.economy.cap_engine import _league_cap_schedule

        sched = _league_cap_schedule(league) if league is not None else {}
        if season_year and sched.get(int(season_year)):
            return float(sched[int(season_year)])
    except Exception:
        pass
    try:
        return float(getattr(team, "salary_cap_m", 0) or getattr(team, "cap_limit", 0) or 88.0)
    except (TypeError, ValueError):
        return 88.0


def _cap_floor(cap: float) -> float:
    return round(cap * 0.74, 2)


def _team_payroll(team: Any) -> float:
    total = 0.0
    for p in list(getattr(team, "roster", None) or []) + list(getattr(team, "injured_reserve", None) or []):
        if _is_nhl_contract(p):
            total += _cap_hit(p) * (1.0 - min(75.0, float(getattr(p, "retained_share_pct", 0) or 0)) / 100.0)
    for rec in list(getattr(team, "retained_salary_records", None) or []):
        try:
            total += float((rec or {}).get("cap_hit_m") or (rec or {}).get("amount_m") or 0)
        except (TypeError, ValueError, AttributeError):
            pass
    return round(total, 3)


def _real_dollars(p: Any, session: Any) -> float:
    """Money still owed this season (base + unpaid signing bonus), $M."""
    c = _contract(p)
    try:
        base = float(c.get("base_salary_m") or c.get("salary_m") or c.get("cap_hit_m") or 0.0)
        bonus = float(c.get("signing_bonus_m") or 0.0)
    except (TypeError, ValueError):
        base, bonus = _cap_hit(p), 0.0
    m, _ = _md(session)
    # #23 Signing bonuses are paid July 1. Acquire a player in May/June and your club
    # writes next season's bonus cheque; acquire him in July and the old club already paid.
    bonus_due = bonus if (m in (5, 6) and _years(p) >= 2) else 0.0
    season_left = _season_left_fraction(session)
    return round(base * season_left + bonus_due, 3)


def _season_left_fraction(session: Any) -> float:
    last = max(40, int(getattr(session, "nhl_regular_season_last_index", 192) or 192))
    cur = _cur(session)
    if cur <= 0 or cur >= last:
        # Preseason / offseason: the whole of next season's money is ahead of you.
        return 1.0
    return max(0.05, min(1.0, (last - cur) / float(last)))


# ===================================================================== state
def state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "gm_powers", None)
    if not isinstance(st, dict) or int(st.get("v") or 0) != STATE_VERSION:
        st = {
            "v": STATE_VERSION,
            "rev": 0,
            "relations": {},
            "fc_ledger": [],
            "favors": {},
            "pick_terms": {},
            "scheduled": [],
            "auctions": {},
            "pro_scouting": {"assignments": {}, "reports": {}},
            "permissions": {},
            "holds": {},
            "loans": [],
            "shopping": {},
            "leverage": {},
            "rivals": {},
            "leaks": {},
            "owner": {"approvals": {}, "asks": []},
            "trade_log": [],
            "retention_log": [],
            "coach": {"requests": [], "history": []},
            "acquired": {},
            "expansion": {"protected": [], "side_deals": []},
            "frenzy": {"day": -1, "hour": 9, "calls": []},
            "ahl_playoff": {"season": 0, "eligible": [], "paper": []},
            "events": [],
            "last_tick": -1,
        }
        session.gm_powers = st
    return st


def _bump(st: Dict[str, Any]) -> None:
    st["rev"] = int(st.get("rev") or 0) + 1


def _event(session: Any, st: Dict[str, Any], kind: str, text: str, team_id: str = "") -> None:
    st.setdefault("events", []).append({"kind": kind, "text": text, "team_id": team_id,
                                        "day": _cur(session), "iso": _iso(session)})
    st["events"] = st["events"][-80:]


# ======================================================= #21 relationships
def _relation(session: Any, st: Dict[str, Any], tid: str) -> Dict[str, Any]:
    rels = st.setdefault("relations", {})
    row = rels.get(tid)
    if not isinstance(row, dict):
        r = _rng("rel", getattr(session, "save_seed", ""), _uid(session), tid)
        score = 50 + r.randint(-9, 9)
        team = _teams(session).get(tid)
        # GMs in the same division start a little cooler: they see you 4 times a year.
        me = _teams(session).get(_uid(session))
        if team is not None and me is not None and getattr(team, "division", None) == getattr(me, "division", None):
            score -= 6
        row = {"score": int(max(15, min(85, score))), "history": [], "deals": 0}
        rels[tid] = row
    return row


def relation_tier(score: float) -> str:
    if score >= 78:
        return "Trusted ally"
    if score >= 62:
        return "Friendly"
    if score >= 42:
        return "Neutral"
    if score >= 26:
        return "Cold"
    return "Hostile"


def _adjust_relation(session: Any, st: Dict[str, Any], tid: str, delta: float, why: str) -> None:
    if not tid or tid == _uid(session):
        return
    row = _relation(session, st, tid)
    row["score"] = int(max(0, min(100, round(float(row["score"]) + delta))))
    row.setdefault("history", []).append({"day": _cur(session), "iso": _iso(session), "delta": round(delta, 1), "why": why})
    row["history"] = row["history"][-12:]


def relation_mult(score: float) -> float:
    """What a CPU GM charges you: ±7% from hostile to trusted."""
    return round(1.0 + (50.0 - float(score)) / 50.0 * 0.07, 4)


# ================================================== package hooks (engine)
EXTRA_TYPES = ("future_considerations", "fc")


def strip_package(assets_by_team: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """Engine-ready copy: future considerations drop out (nothing moves), the rest stays."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for tid, assets in (assets_by_team or {}).items():
        keep = []
        for a in assets or []:
            if isinstance(a, dict) and str(a.get("type") or "").lower() in EXTRA_TYPES:
                continue
            keep.append(a)
        out[str(tid)] = keep
    return out


def package_has_extras(assets_by_team: Dict[str, List[Dict[str, Any]]]) -> bool:
    for assets in (assets_by_team or {}).values():
        for a in assets or []:
            if isinstance(a, dict) and str(a.get("type") or "").lower() in EXTRA_TYPES:
                return True
    return False


def _unsigned_draftee_days_left(session: Any, p: Any) -> Optional[int]:
    """Days until the signing deadline (June 1, two years after the draft) for an unsigned pick."""
    if _contract(p):
        return None
    try:
        dy = int(getattr(p, "draft_year", 0) or getattr(getattr(p, "identity", None), "draft_year", 0) or 0)
    except (TypeError, ValueError):
        dy = 0
    if dy <= 0:
        return None
    deadline_year = dy + 2
    iso = _iso(session)
    try:
        from datetime import date

        today = date(int(iso[:4]), int(iso[5:7]), int(iso[8:10]))
        return (date(deadline_year, 6, 1) - today).days
    except Exception:
        return None


def package_mults(session: Any, ctx: Dict[str, Any], assets_by_team: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Merge every GM-Office effect into the multiplier book the value function reads."""
    st = state(session)
    uid = _uid(session)
    base = dict(ctx.get("espionage_mults") or {})
    out = dict(base.get("out") or {})
    inn = dict(base.get("in") or {})
    teams = _teams(session)
    if uid not in (assets_by_team or {}):
        return base
    cur = _cur(session)
    notes: List[str] = []
    cpu_ids = [t for t in assets_by_team.keys() if str(t) != uid]
    for tid in cpu_ids:
        tid = str(tid)
        m_out = relation_mult(_relation(session, st, tid)["score"])
        m_in = 1.0
        lv = (st.get("leverage") or {}).get(tid)
        if lv and int(lv.get("until") or 0) >= cur:
            m_out *= float(lv.get("mult") or 1.0)
            notes.append(f"Bluff {'worked' if float(lv.get('mult') or 1) < 1 else 'backfired'} with {_abbr(teams.get(tid))}")
        if int((st.get("favors") or {}).get(tid, 0) or 0) > 0:
            m_out *= 0.95
            notes.append(f"{_abbr(teams.get(tid))} owes you a favour (future considerations)")
        # What the CPU club receives from you / gives to you in this package.
        receives = [a for a in (assets_by_team.get(tid) or []) if isinstance(a, dict) and str(a.get("team") or "") == uid]
        gives = [a for a in (assets_by_team.get(uid) or []) if isinstance(a, dict) and str(a.get("team") or "") == tid]
        n_recv = max(1, len(receives))
        n_give = max(1, len(gives))
        recv_adj = 0.0
        for a in receives:
            if str(a.get("type") or "") not in ("player", "prospect"):
                continue
            p, _, loc = _find(session, str(a.get("id") or ""))
            if p is None:
                continue
            pid = _pid(p)
            shop = (st.get("shopping") or {}).get(pid) or {}
            if shop.get("mode") == "public":
                recv_adj -= 0.06                                     # #19
            try:
                from services.trade_demand_engine import active_demand_for_player

                dem = active_demand_for_player(session, pid)
            except Exception:
                dem = None
            if dem and (st.get("leaks") or {}).get(pid, {}).get("demand_public"):
                m_out *= 1.04                                        # #30 they know you must move him
                notes.append(f"{_name(p)}'s trade demand is public — buyers are lowballing")
            if _injured(p):
                gl = _injury_games_left(p)
                if gl >= 20:
                    recv_adj -= 0.20                                 # #34
                elif gl >= 5:
                    recv_adj -= 0.08
            days = _unsigned_draftee_days_left(session, p)
            if days is not None and days <= 120:
                recv_adj -= 0.18                                     # #8
                notes.append(f"{_name(p)} is close to his signing deadline — discounted")
            if loc == "IR" and _injury_games_left(p) >= 40:
                team = teams.get(tid)
                cap = _cap_limit(team, _league(session))
                if team is not None and _team_payroll(team) < _cap_floor(cap):
                    recv_adj += 0.30                                 # #9 floor team wants the hit
                    notes.append(f"{_abbr(team)} is under the cap floor and values {_name(p)}'s LTIR contract")
            acq = (st.get("acquired") or {}).get(pid) or {}
            if str(acq.get("from") or "") == tid:
                recv_adj += 0.04                                     # #48 reunion
            if _years(p) <= 1 and _direction(session, tid) == "contend":
                dl = _deadline(session)
                curve = rental_premium(_days_left(dl))
                if curve > 0:
                    recv_adj += curve * 0.5                          # #44 (engine already prices part of it)
        # Trade talk: players you sold (or showcased) to this club, and what they charge.
        talk = (st.get("talks") or {}).get(tid) or {}
        for a in receives:
            boost = float((talk.get("boosts") or {}).get(str(a.get("id") or ""), 0.0) or 0.0)
            if boost:
                recv_adj += boost
        if talk and abs(float(talk.get("out_adj") or 0.0)) > 1e-4 and cur - int(talk.get("start", -999) or -999) < TALK_WINDOW_DAYS:
            m_out *= max(0.85, 1.0 + float(talk.get("out_adj") or 0.0))
            notes.append(f"Your talk with {_abbr(teams.get(tid))}'s GM moved their prices")
        if recv_adj:
            m_in *= max(0.6, 1.0 + recv_adj / n_recv)
        give_adj = 0.0
        for a in gives:
            if str(a.get("type") or "") not in ("player", "prospect"):
                continue
            p, _, _ = _find(session, str(a.get("id") or ""))
            if p is None:
                continue
            rv = (st.get("rivals") or {}).get(_pid(p))
            if rv and int(rv.get("until") or 0) >= cur:
                give_adj += 0.035 * len(rv.get("teams") or [])     # #42 bidding war
                notes.append(f"{len(rv.get('teams') or [])} rival club(s) are bidding on {_name(p)}")
            days = _unsigned_draftee_days_left(session, p)
            if days is not None and days <= 120:
                give_adj -= 0.15                                     # #8 buying a deadline draftee
            if _injured(p) and _injury_games_left(p) >= 20:
                give_adj -= 0.15
        if give_adj:
            m_out *= max(0.7, 1.0 + give_adj / n_give)
        if abs(m_out - 1.0) > 1e-4:
            out[tid] = round(float(out.get(tid, 1.0)) * m_out, 4)
        if abs(m_in - 1.0) > 1e-4:
            inn[tid] = round(float(inn.get(tid, 1.0)) * m_in, 4)
    ctx["gm_power_notes"] = notes[:6]
    if not out and not inn:
        return {}
    return {"out": out, "in": inn, "rev": int(base.get("rev") or 0) * 1000 + int(st.get("rev") or 0)}


def rental_premium(days_to_deadline: int) -> float:
    """#44 — how much more a contender pays for an expiring player as the deadline nears."""
    d = int(days_to_deadline)
    if d < 0 or d > 60:
        return 0.0
    return round(RENTAL_PEAK_PREMIUM * (1.0 - d / 60.0) ** 1.6, 4)


def extra_rule_check(package: Any, league: Any, team_by_id: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """CBA and front-office rules the core validator didn't model."""
    session = ctx.get("session")
    blocking: List[str] = []
    warnings: List[str] = []
    if session is None:
        return blocking, warnings
    st = state(session)
    uid = _uid(session)
    parts = [str(t) for t in (getattr(package, "participating_team_ids", None) or [])]
    phase = str(getattr(session, "phase", "") or "").lower()
    m, d = _md(session)
    # #13 holiday roster freeze (Dec 19 – Dec 27).
    if phase in ("regular", "regular_season", "season") and m == 12 and FREEZE_START[1] <= d <= FREEZE_END[1]:
        blocking.append("Holiday roster freeze: no trades from Dec 19 to Dec 27. Deals reopen Dec 28.")
    season_y = int(ctx.get("season_year") or _season(session))
    cur = _cur(session)
    try:
        from app.sim_engine.trades.trade_asset import PlayerTradeAsset
    except Exception:
        PlayerTradeAsset = None
    incoming_cap: Dict[str, float] = {}
    for asset in list(getattr(package, "normalized_assets", None) or []):
        if PlayerTradeAsset is None or not isinstance(asset, PlayerTradeAsset):
            continue
        p, _, _ = _find(session, asset.player_id)
        if p is None:
            continue
        c = _contract(p)
        # #12 offer-sheet signings can't be traded for a year.
        if str(c.get("source") or "").lower() == "offer_sheet":
            try:
                eff = int(c.get("effective_season") or 0)
            except (TypeError, ValueError):
                eff = 0
            if eff >= season_y:
                blocking.append(f"{_name(p)} signed an offer sheet — he can't be traded until a year after signing.")
        # #11 a club that retained on a player can't re-acquire him for a year.
        acq_team = team_by_id.get(asset.acquiring_team_id)
        for rec in list(getattr(acq_team, "retained_salary_records", None) or []):
            try:
                if str(rec.get("player_id")) != asset.player_id:
                    continue
                rday = int(rec.get("retained_day") if rec.get("retained_day") is not None else -9999)
            except (TypeError, ValueError, AttributeError):
                continue
            if cur - rday < 365 and rday > -9999:
                blocking.append(f"{_abbr(acq_team)} retained salary on {_name(p)} — it can't re-acquire him within a year.")
        # A farm player stays on the farm: his pay is not NHL payroll.
        if asset.acquiring_team_id == uid and _on_nhl_roster(team_by_id.get(asset.source_team_id), p):
            share = 1.0 - float(asset.retained_pct or 0) / 100.0
            incoming_cap[asset.player_id] = _real_dollars(p, session) * share
        # #24 a player on a trade hold can still be moved: nothing to block.
    # #22 / #46 owner budget and blockbuster approval (user's club only).
    if uid in parts and uid in team_by_id:
        me = team_by_id[uid]
        owner = getattr(me, "ownership", None)
        budget = owner_budget(session, me)
        out_dollars = 0.0
        for asset in list(getattr(package, "normalized_assets", None) or []):
            if PlayerTradeAsset is not None and isinstance(asset, PlayerTradeAsset) and asset.source_team_id == uid:
                p, _, _ = _find(session, asset.player_id)
                if p is not None and _on_nhl_roster(me, p):
                    out_dollars += _real_dollars(p, session) * (1.0 - float(asset.retained_pct or 0) / 100.0)
        in_dollars = sum(incoming_cap.values())
        projected = payroll_dollars(session, me) + in_dollars - out_dollars
        approved = _owner_approved(st, cur)
        if in_dollars - out_dollars > OWNER_SLACK_M and projected > budget and not approved:
            blocking.append(
                f"Ownership budget: this adds ${in_dollars - out_dollars:.1f}M in real dollars and takes payroll to "
                f"${projected:.1f}M against a ${budget:.1f}M budget. Ask ownership in the GM Office."
            )
        meddling = float(getattr(owner, "meddling", 0.3) or 0.3)
        big_star = any(
            (PlayerTradeAsset is not None and isinstance(a, PlayerTradeAsset) and a.acquiring_team_id == uid
             and _find(session, a.player_id)[0] is not None and _ovr(_find(session, a.player_id)[0]) >= 88)
            for a in list(getattr(package, "normalized_assets", None) or [])
        )
        from services.gm_career import free_hand

        if meddling >= 0.4 and not free_hand(session) and (big_star or in_dollars - out_dollars >= 6.0) and not approved:
            blocking.append("Ownership wants to sign off on a deal this size. Ask for approval in the GM Office.")
    return blocking, warnings


#: A fourth-liner's pay is not worth a call to the owner.
OWNER_SLACK_M = 1.0


def _on_nhl_roster(team: Any, player: Any) -> bool:
    return any(q is player for q in list(getattr(team, "roster", None) or []) + list(getattr(team, "injured_reserve", None) or []))


def owner_trade_room(session: Any) -> float:
    """How much payroll ($M, real dollars) a trade may add before the owner says no."""
    team = _teams(session).get(_uid(session))
    if team is None or _owner_approved(state(session), _cur(session)):
        return float("inf")
    return max(OWNER_SLACK_M, owner_budget(session, team) - payroll_dollars(session, team))


def owner_budget(session: Any, team: Any) -> float:
    cap = _cap_limit(team, _league(session))
    owner = getattr(team, "ownership", None)
    will = float(getattr(owner, "budget_willingness", 0.5) or 0.5)
    tier = _market(team)
    base = {"large": 1.0, "medium": 0.95, "small": 0.89}.get(tier, 0.95)
    budget_full = cap * (base + (will - 0.5) * 0.16)
    # Compared against money still owed this season, so scale with what's left of it.
    try:
        from services.gm_career import budget_mult

        budget_full *= budget_mult(session, str(getattr(team, "team_id", "") if getattr(team, "team_id", None) is not None else ""))
    except Exception:
        _log.debug("budget trust factor failed", exc_info=True)
    # The owner signed off on the payroll you were handed: in your first season the budget is never below it.
    st = state(session)
    if str(getattr(team, "team_id", "")) == _uid(session):
        if "opening_payroll" not in st:
            first = str(getattr(session, "phase", "") or "") == "preseason" and _cur(session) <= 0
            st["opening_payroll"] = {"season": _season(session), "team": _uid(session), "m": payroll_dollars(session, team) if first else 0.0}
        op = st["opening_payroll"]
        if op["season"] == _season(session) and op["team"] == _uid(session):
            budget_full = max(budget_full, float(op["m"]))
    return round(budget_full * _season_left_fraction(session), 2)


def payroll_dollars(session: Any, team: Any) -> float:
    total = 0.0
    for p in list(getattr(team, "roster", None) or []) + list(getattr(team, "injured_reserve", None) or []):
        if _is_nhl_contract(p):
            total += _real_dollars(p, session) * (1.0 - min(75.0, float(getattr(p, "retained_share_pct", 0) or 0)) / 100.0)
    frac = _season_left_fraction(session)
    for rec in list(getattr(team, "retained_salary_records", None) or []):
        try:
            total += float((rec or {}).get("cap_hit_m") or 0) * frac
        except (TypeError, ValueError, AttributeError):
            pass
    return round(total, 2)


def _owner_approved(st: Dict[str, Any], cur: int) -> bool:
    ap = (st.get("owner") or {}).get("approvals") or {}
    return any(int(v.get("until") or -1) >= cur for v in ap.values() if isinstance(v, dict))


# ================================================================ after trade
def after_trade(session: Any, raw_assets: Dict[str, List[Dict[str, Any]]], exec_result: Dict[str, Any],
                evaluation: Optional[Dict[str, Any]] = None, extras: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    st = state(session)
    uid = _uid(session)
    teams = _teams(session)
    league = _league(session)
    cur = _cur(session)
    report: Dict[str, Any] = {"pick_terms": [], "fc": [], "reactions": []}
    history = (exec_result or {}).get("history_record") or {}
    parts = [str(t) for t in (raw_assets or {}).keys()]
    user_in = uid in parts
    # ---- #1 / #2 pick protection and conditions onto the registry
    try:
        from app.sim_engine.trades.trade_asset import resolve_pick_id
        from app.sim_engine.trades.trade_pick_registry import get_pick_by_id
    except Exception:
        resolve_pick_id = None
        get_pick_by_id = None
    for acq, assets in (raw_assets or {}).items():
        for a in assets or []:
            if not isinstance(a, dict):
                continue
            typ = str(a.get("type") or "").lower()
            if typ == "pick" and (a.get("protection") or a.get("conditions")) and resolve_pick_id and get_pick_by_id:
                pick_id = resolve_pick_id(str(a.get("id") or ""), str(a.get("team") or ""))
                # get_pick_by_id hands back a copy: write terms onto the live registry row.
                row = (getattr(league, "draft_pick_registry", None) or {}).get(str(pick_id))
                if not isinstance(row, dict):
                    continue
                prot = (str(a.get("protection") or "") or None) if int(row.get("round") or 0) == 1 else None
                if prot:
                    row["protection"] = prot
                    try:
                        row["protection_converts_to"] = {"year": int(row.get("year") or 0) + 1, "round": int(row.get("round") or 1)}
                    except (TypeError, ValueError):
                        pass
                conds = []
                for c in (a.get("conditions") if isinstance(a.get("conditions"), list) else [a.get("conditions")]):
                    if isinstance(c, dict) and c.get("trigger") and int(row.get("round") or 1) >= 2:
                        conds.append({
                            # Our own type: the engine's round_upgrade re-keys the row onto the
                            # club's higher pick and swallows it. We swap ownership instead.
                            "type": "gm_upgrade",
                            "giver": str(a.get("team") or ""),
                            "trigger": str(c.get("trigger")),
                            "team_id": str(c.get("team_id") or a.get("team") or ""),
                            "player_id": str(c.get("player_id") or ""),
                            "n": int(c.get("n") or 0),
                            "upgrade_to_round": max(1, int(row.get("round") or 2) - 1),
                            "met": False,
                            "games_at_trade": _player_games_for(session, str(c.get("player_id") or ""), str(c.get("team_id") or "")),
                        })
                if conds:
                    row["conditions"] = conds
                st.setdefault("pick_terms", {})[str(pick_id)] = {
                    "protection": prot, "conditions": conds, "day": cur, "iso": _iso(session),
                    "from": str(a.get("team") or ""), "to": str(acq),
                    "label": pick_label(session, row),
                }
                report["pick_terms"].append(st["pick_terms"][str(pick_id)])
            elif typ in EXTRA_TYPES:
                # ---- #3 future considerations ledger
                entry = {"id": f"fc{cur}_{len(st.setdefault('fc_ledger', []))}", "owed_by": str(a.get("team") or ""),
                         "owed_to": str(acq), "day": cur, "iso": _iso(session), "status": "owed",
                         "note": str(a.get("note") or "Future considerations")}
                st["fc_ledger"].append(entry)
                report["fc"].append(entry)
                if entry["owed_by"] != uid and entry["owed_to"] == uid:
                    favs = st.setdefault("favors", {})
                    favs[entry["owed_by"]] = int(favs.get(entry["owed_by"], 0) or 0) + 1
    if user_in:
        partners = [p for p in parts if p != uid]
        # ---- consume one favour / leverage use with each partner
        for p in partners:
            if int((st.get("favors") or {}).get(p, 0) or 0) > 0 and not any(
                str(e.get("owed_by")) == p and e.get("day") == cur for e in st.get("fc_ledger") or []
            ):
                st["favors"][p] = int(st["favors"][p]) - 1
                for e in st.get("fc_ledger") or []:
                    if e.get("owed_by") == p and e.get("owed_to") == uid and e.get("status") == "owed":
                        e["status"] = "repaid"
                        e["repaid_day"] = cur
                        break
            (st.get("leverage") or {}).pop(p, None)
        # ---- #21 relationship drift from how lopsided the deal was
        delta = float((evaluation or {}).get("value_delta") or 0.0)
        for p in partners:
            row = _relation(session, st, p)
            row["deals"] = int(row.get("deals") or 0) + 1
            if delta > 12:
                _adjust_relation(session, st, p, -min(12.0, delta * 0.35), "Felt fleeced in a trade")
            elif delta < -8:
                _adjust_relation(session, st, p, min(8.0, -delta * 0.25), "You overpaid them")
            else:
                _adjust_relation(session, st, p, 3.0, "Fair deal")
        # ---- player moves: tree log, acquisitions, reactions
        moved = list(history.get("moved_players") or [])
        incoming = [mv for mv in moved if str(mv.get("acquiring_team_id")) == uid]
        outgoing = [mv for mv in moved if str(mv.get("source_team_id")) == uid]
        log_row = {
            "trade_id": history.get("trade_id") or f"t{cur}",
            "day": cur, "iso": _iso(session), "season": _season(session),
            "partners": partners,
            "value_delta": round(delta, 1),
            "in": [], "out": [],
            "picks_in": [mp.get("display_name") for mp in history.get("moved_picks") or [] if str(mp.get("acquiring_team_id")) == uid],
            "picks_out": [mp.get("display_name") for mp in history.get("moved_picks") or [] if str(mp.get("source_team_id")) == uid],
        }
        for mv in incoming + outgoing:
            p, _, _ = _find(session, str(mv.get("asset_id") or ""))
            if p is None:
                continue
            row = {"id": _pid(p), "name": _name(p), "ovr": round(_ovr(p)), "age": _age(p),
                   "pts": int(_stats(session, _pid(p)).get("pts") or 0), "gp": int(_stats(session, _pid(p)).get("gp") or 0)}
            (log_row["in"] if mv in incoming else log_row["out"]).append(row)
        st.setdefault("trade_log", []).append(log_row)
        st["trade_log"] = st["trade_log"][-60:]
        for mv in incoming:
            pid = str(mv.get("asset_id") or "")
            p, team, _ = _find(session, pid)
            if p is None:
                continue
            prev = (st.get("acquired") or {}).get(pid) or {}
            # #48 reunion: he played for you before and you traded him away.
            if str(prev.get("left_to") or "") and str(prev.get("was_ours") or "") == "1":
                _effects(session, uid, pid, {"player_morale": 6, "team_morale": 2})
                report["reactions"].append(f"Reunion: {_name(p)} is back — the room loves it.")
                _wire(session, f"{_name(p)} returns home", f"{_name(p)} is back with the club after being traded away.", uid)
            st.setdefault("acquired", {})[pid] = {"from": str(mv.get("source_team_id") or ""), "day": cur,
                                                   "season": _season(session), "ovr_at_trade": round(_ovr(p))}
            # #26 / #27 acquire-and-extend
            perm = (st.get("permissions") or {}).get(pid)
            if isinstance(perm, dict) and perm.get("status") == "agreed":
                c = _contract(p)
                if c:
                    c["pending_extension"] = {
                        "years": int(perm.get("years") or 0),
                        "aav_m": float(perm.get("aav_m") or 0),
                        "cap_hit_m": float(perm.get("aav_m") or 0),
                        "contract_type": "STANDARD",
                        "source": "acquire_and_extend",
                    }
                    perm["status"] = "signed"
                    report["reactions"].append(
                        f"{_name(p)} signs his pre-agreed extension: {perm['years']} yrs × ${float(perm['aav_m']):.2f}M."
                    )
                    _effects(session, uid, pid, {"player_morale": 5})
            (st.get("holds") or {}).pop(pid, None)
            try:
                setattr(p, "_gm_trade_hold", False)
            except Exception:
                pass
        for mv in outgoing:
            pid = str(mv.get("asset_id") or "")
            p, _, _ = _find(session, pid)
            st.setdefault("acquired", {}).setdefault(pid, {})
            st["acquired"][pid].update({"left_to": str(mv.get("acquiring_team_id") or ""), "was_ours": "1", "left_day": cur})
            (st.get("shopping") or {}).pop(pid, None)
            (st.get("holds") or {}).pop(pid, None)
            (st.get("auctions") or {}).pop(pid, None)
            if p is not None:
                try:
                    setattr(p, "_gm_trade_hold", False)
                except Exception:
                    pass
        report["reactions"].extend(_coach_reaction(session, st, incoming, outgoing))
        report["reactions"].extend(_fan_reaction(session, st, incoming, outgoing))
        # ---- #5 retention broker (third club takes a second slice)
        broker = (extras or {}).get("broker") if extras else None
        if isinstance(broker, dict):
            report["broker"] = _apply_broker(session, broker)
    _bump(st)
    st["last_trade_report"] = report
    return report


def _player_games_for(session: Any, pid: str, tid: str) -> int:
    row = _stats(session, pid)
    try:
        return int(row.get("gp") or 0)
    except (TypeError, ValueError):
        return 0


def pick_label(session: Any, row: Dict[str, Any]) -> str:
    teams = _teams(session)
    orig = teams.get(str(row.get("original_team_id") or ""))
    rnd = int(row.get("round") or 0)
    suf = {1: "st", 2: "nd", 3: "rd"}.get(rnd, "th")
    return f"{row.get('year')} {_abbr(orig) or row.get('original_team_id')} {rnd}{suf}"


def _coach_reaction(session: Any, st: Dict[str, Any], incoming: List[Dict[str, Any]], outgoing: List[Dict[str, Any]]) -> List[str]:
    """#45 — the coach's asks are met (trust up) or his trusted guys leave (trust down)."""
    uid = _uid(session)
    team = _teams(session).get(uid)
    coach = getattr(team, "coach", None)
    if team is None or coach is None:
        return []
    reqs = coach_requests(session)
    msgs: List[str] = []
    delta = 0.0
    for mv in incoming:
        p, _, _ = _find(session, str(mv.get("asset_id") or ""))
        if p is None:
            continue
        for r in reqs:
            if r.get("met"):
                continue
            if _req_satisfied(r, p):
                r["met"] = True
                delta += 0.05
                msgs.append(f"Coach {getattr(coach, 'name', '')}: \"That's the {r['label']} I asked for.\"")
    for mv in outgoing:
        p, _, _ = _find(session, str(mv.get("asset_id") or ""))
        if p is None:
            continue
        toi = int(_stats(session, _pid(p)).get("toi_sec") or 0)
        gp = max(1, int(_stats(session, _pid(p)).get("gp") or 1))
        if toi / gp >= 19 * 60 or _ovr(p) >= 85:
            delta -= 0.04
            msgs.append(f"Coach {getattr(coach, 'name', '')} isn't happy losing {_name(p)}, one of his go-to players.")
    if delta:
        try:
            coach.gm_trust = max(0.0, min(1.0, float(getattr(coach, "gm_trust", 0.5) or 0.5) + delta))
        except Exception:
            pass
        st.setdefault("coach", {}).setdefault("history", []).append({"day": _cur(session), "delta": round(delta, 3)})
        _effects(session, uid, "", {"team_morale": 2 if delta > 0 else -2})
    st["coach"]["requests"] = reqs
    return msgs


def _req_satisfied(req: Dict[str, Any], p: Any) -> bool:
    kind = req.get("kind")
    if kind == "rhd":
        return _bucket(p) == "D" and _shoots(p) == "R" and _ovr(p) >= 72
    if kind == "top_d":
        return _bucket(p) == "D" and _ovr(p) >= 78
    if kind == "center":
        return _pos(p) == "C" and _ovr(p) >= 74
    if kind == "scorer":
        return _bucket(p) == "F" and _ovr(p) >= 80
    if kind == "goalie":
        return _bucket(p) == "G" and _ovr(p) >= 76
    if kind == "grit":
        return _bucket(p) == "F" and _ovr(p) >= 68
    return False


def coach_requests(session: Any) -> List[Dict[str, Any]]:
    st = state(session)
    team = _teams(session).get(_uid(session))
    if team is None:
        return []
    season = _season(session)
    old = [r for r in (st.get("coach") or {}).get("requests") or [] if int(r.get("season") or 0) == season]
    if old:
        return old
    roster = [p for p in list(getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    d = [p for p in roster if _bucket(p) == "D"]
    rhd = [p for p in d if _shoots(p) == "R" and _ovr(p) >= 72]
    centers = [p for p in roster if _pos(p) == "C" and _ovr(p) >= 74]
    goalies = sorted([_ovr(p) for p in roster if _bucket(p) == "G"], reverse=True)
    fwd80 = [p for p in roster if _bucket(p) == "F" and _ovr(p) >= 80]
    reqs = []
    if len(rhd) < 2:
        reqs.append({"kind": "rhd", "label": "right-shot defenceman", "why": f"Only {len(rhd)} right-shot D he trusts."})
    if len([p for p in d if _ovr(p) >= 78]) < 2:
        reqs.append({"kind": "top_d", "label": "top-four defenceman", "why": "The top pair is carrying the load."})
    if len(centers) < 3:
        reqs.append({"kind": "center", "label": "centre", "why": f"{len(centers)} NHL-calibre centres; he wants three."})
    if not goalies or goalies[0] < 78:
        reqs.append({"kind": "goalie", "label": "starting goalie", "why": "He doesn't trust the crease."})
    if len(fwd80) < 3:
        reqs.append({"kind": "scorer", "label": "top-six scorer", "why": "The power play needs a finisher."})
    if not reqs:
        reqs.append({"kind": "grit", "label": "depth forward with bite", "why": "Wants a bottom-six body for the playoffs."})
    for r in reqs:
        r["season"] = season
        r["met"] = False
    st.setdefault("coach", {})["requests"] = reqs[:3]
    return reqs[:3]


def _fan_reaction(session: Any, st: Dict[str, Any], incoming: List[Dict[str, Any]], outgoing: List[Dict[str, Any]]) -> List[str]:
    """#47 — fans react to who came and who left."""
    uid = _uid(session)
    score = 0.0
    lines: List[str] = []
    for mv in outgoing:
        p, _, _ = _find(session, str(mv.get("asset_id") or ""))
        if p is None:
            continue
        o = _ovr(p)
        if o >= 86 or (o >= 80 and _age(p) <= 25):
            score -= 6
            lines.append(f"Fans are furious {_name(p)} is gone.")
        elif o >= 80:
            score -= 2
    for mv in incoming:
        p, _, _ = _find(session, str(mv.get("asset_id") or ""))
        if p is None:
            continue
        o = _ovr(p)
        if o >= 86:
            score += 6
            lines.append(f"The city is buzzing about {_name(p)}.")
        elif o >= 80:
            score += 2
    if score:
        _effects(session, uid, "", {"fan_confidence": score, "media_pressure": -score * 0.5})
        team = _teams(session).get(uid)
        try:
            cur_fc = float(getattr(team, "_fan_confidence", 0.5) or 0.5)
            if cur_fc > 1.5:  # stored on a 0-100 scale
                team._fan_confidence = max(0.0, min(100.0, cur_fc + score))
            else:
                team._fan_confidence = max(0.0, min(1.0, cur_fc + score / 100.0))
        except Exception:
            pass
    if lines:
        _wire(session, "Fan reaction", " ".join(lines[:2]), uid)
    return lines[:2]


def _apply_broker(session: Any, broker: Dict[str, Any]) -> Dict[str, Any]:
    from app.sim_engine.trades.trade_asset import RetainedSalaryRecord
    from app.sim_engine.trades.trade_executor import _append_retained_record

    p, owner, _ = _find(session, str(broker.get("player_id") or ""))
    bteam = _teams(session).get(str(broker.get("team_id") or ""))
    if p is None or bteam is None:
        return {"ok": False}
    pct = float(broker.get("pct") or 0)
    prior = float(getattr(p, "retained_share_pct", 0) or 0)
    full = _cap_hit(p)
    remaining = max(0.0, 100.0 - prior)
    take = remaining * pct / 100.0
    p.retained_share_pct = min(75.0, prior + take)
    c = _contract(p)
    p.retained_share_expiry = c.get("expiry_year")
    p.retention_count = int(getattr(p, "retention_count", 0) or 0) + 1
    rec = RetainedSalaryRecord(
        player_id=_pid(p), player_name=_name(p), retaining_team_id=_tid(bteam),
        benefiting_team_id=_tid(owner) if owner is not None else "",
        original_cap_hit_m=full, retained_pct=round(take, 2),
        retained_cap_hit_m=round(full * take / 100.0, 3), seasons_remaining=max(1, _years(p)),
    )
    _append_retained_record(bteam, rec, None)
    try:
        bteam.retained_salary_records[-1]["retained_day"] = _cur(session)
        bteam.retained_salary_records[-1]["broker"] = True
    except Exception:
        pass
    st = state(session)
    st.setdefault("retention_log", []).append({"player_id": _pid(p), "name": _name(p), "broker": _tid(bteam),
                                               "pct_of_full": round(take, 1), "day": _cur(session)})
    return {"ok": True, "broker": _abbr(bteam), "player": _name(p), "share_now": round(100 - p.retained_share_pct, 1)}


# ======================================================= pick conditions (#1)
def evaluate_pick_conditions(session: Any, draft_year: int) -> List[Dict[str, Any]]:
    """Mark conditional-pick triggers met/unmet before the draft order is finalized."""
    league = _league(session)
    reg = getattr(league, "draft_pick_registry", None) if league is not None else None
    if not isinstance(reg, dict):
        return []
    rows = _standing_rows(session)
    playoff_teams = {t for t, r in rows.items() if r.get("in_playoffs")}
    pp = getattr(session, "playoff_payload", None) or {}
    conf_final = set(str(t) for t in (pp.get("conference_finalists") or pp.get("final_four") or []))
    out = []
    for pick_id, row in reg.items():
        if not isinstance(row, dict) or row.get("resolved") or int(row.get("year") or 0) != int(draft_year):
            continue
        conds = row.get("conditions")
        if not isinstance(conds, list):
            continue
        for c in conds:
            if not isinstance(c, dict) or not c.get("trigger") or c.get("evaluated"):
                continue
            trig = str(c.get("trigger"))
            team_id = str(c.get("team_id") or "")
            pid = str(c.get("player_id") or "")
            met = False
            if trig == "playoffs":
                met = team_id in playoff_teams
            elif trig == "conf_final":
                met = team_id in conf_final
            elif trig == "resign":
                p, team, _ = _find(session, pid)
                met = bool(p is not None and team is not None and _tid(team) == team_id and
                           (isinstance(_contract(p).get("pending_extension"), dict) or _years(p) >= 2))
            elif trig in ("games", "points"):
                p, team, _ = _find(session, pid)
                row_s = _stats(session, pid)
                if p is not None and team is not None and _tid(team) == team_id:
                    if trig == "games":
                        met = int(row_s.get("gp") or 0) - int(c.get("games_at_trade") or 0) >= int(c.get("n") or 0)
                    else:
                        met = int(row_s.get("pts") or 0) >= int(c.get("n") or 0)
            c["met"] = bool(met)
            c["evaluated"] = True
            outcome = "not met"
            if met:
                outcome = _upgrade_pick(session, reg, str(pick_id), row, str(c.get("giver") or row.get("original_team_id") or ""))
            c["outcome"] = outcome
            out.append({"pick_id": pick_id, "trigger": trig, "met": bool(met), "outcome": outcome})
            st = state(session)
            term = (st.get("pick_terms") or {}).get(str(pick_id))
            if term is not None:
                term["resolved"] = outcome
    if out:
        met_n = sum(1 for e in out if e["met"])
        _notify(session, "Conditional picks resolved",
                f"{len(out)} conditional pick term(s) checked before the draft: {met_n} upgraded.")
    return out


def _upgrade_pick(session: Any, reg: Dict[str, Any], pick_id: str, row: Dict[str, Any], giver: str) -> str:
    """Condition met: the receiver gets the giver's pick one round higher (same year if the
    giver still owns it, else next year's), and the giver takes back the lower pick."""
    from app.sim_engine.trades.trade_pick_registry import transfer_pick

    league = _league(session)
    receiver = str(row.get("current_owner_team_id") or "")
    rnd = int(row.get("round") or 2)
    year = int(row.get("year") or 0)
    if rnd <= 1 or not giver or not receiver or giver == receiver:
        return "no upgrade possible"
    for y in (year, year + 1):
        cands = [(pid2, r2) for pid2, r2 in reg.items()
                 if isinstance(r2, dict) and not r2.get("resolved") and int(r2.get("year") or 0) == y
                 and int(r2.get("round") or 0) == rnd - 1 and str(r2.get("current_owner_team_id")) == giver]
        # The giver's own pick first, then any other he holds.
        cands.sort(key=lambda kv: 0 if str(kv[1].get("original_team_id")) == giver else 1)
        for pid2, r2 in cands[:1]:
                try:
                    transfer_pick(league, str(pid2), receiver)
                    if y == year:
                        transfer_pick(league, pick_id, giver)
                except Exception:
                    # Owned-list drift: set the registry owners directly and resync the lists.
                    r2["current_owner_team_id"] = receiver
                    if y == year:
                        row["current_owner_team_id"] = giver
                    try:
                        from app.sim_engine.trades.trade_pick_registry import sync_owned_pick_ids_from_registry

                        sync_owned_pick_ids_from_registry(league)
                    except Exception:
                        _log.debug("pick resync failed", exc_info=True)
                return f"upgraded to {pick_label(session, r2)}"
    return "giver had no higher pick — stays as is"


# =================================================================== tick
def tick(session: Any) -> None:
    st = state(session)
    cur = _cur(session)
    if int(st.get("last_tick") or -1) == cur:
        return
    st["last_tick"] = cur
    teams = _teams(session)
    uid = _uid(session)
    # #35 pro-scout reports land
    ps = st.setdefault("pro_scouting", {"assignments": {}, "reports": {}})
    for pid, asg in list((ps.get("assignments") or {}).items()):
        if cur >= int(asg.get("ready_day") or 0):
            p, team, _ = _find(session, pid)
            ps["assignments"].pop(pid, None)
            if p is None:
                continue
            ps.setdefault("reports", {})[pid] = _scout_report(session, p, team)
            _notify(session, f"Pro scout report: {_name(p)}", f"Your pro scout filed a full report on {_name(p)} ({_abbr(team)}).")
    # #17 auctions close
    for pid, auc in list((st.get("auctions") or {}).items()):
        if auc.get("status") == "open" and cur >= int(auc.get("closes_day") or 0):
            _close_auction(session, st, pid, auc)
    # #15 dated trades
    for row in list(st.get("scheduled") or []):
        if row.get("status") == "pending" and cur >= int(row.get("execute_day") or 0):
            _run_scheduled(session, st, row)
    # #33 loans return
    for loan in list(st.get("loans") or []):
        if loan.get("status") == "active" and cur >= int(loan.get("return_day") or 0):
            _return_loan(session, st, loan)
    # #24 holds expire
    for pid, h in list((st.get("holds") or {}).items()):
        if cur > int(h.get("until") or 0):
            p, _, _ = _find(session, pid)
            if p is not None:
                p._gm_trade_hold = False
            st["holds"].pop(pid, None)
    # #42 rival interest expires
    for pid, rv in list((st.get("rivals") or {}).items()):
        if cur > int(rv.get("until") or 0):
            st["rivals"].pop(pid, None)
    for tid, lv in list((st.get("leverage") or {}).items()):
        if cur > int(lv.get("until") or 0):
            st["leverage"].pop(tid, None)
    # #30 quiet trade demands leak over time
    try:
        book = getattr(session, "trade_demands", None) or {}
        for pid, dem in book.items():
            if not isinstance(dem, dict) or str(dem.get("status") or "") != "open":
                continue
            lk = st.setdefault("leaks", {}).setdefault(str(pid), {})
            if lk.get("demand_public"):
                continue
            if _rng("dleak", pid, cur).random() < 0.025:
                lk["demand_public"] = True
                lk["day"] = cur
                p, _, _ = _find(session, pid)
                if p is not None:
                    _notify(session, "Trade demand leaked", f"{_name(p)}'s trade request is out in the media. Buyers know you have to move him.")
    except Exception:
        _log.debug("demand leak tick failed", exc_info=True)
    # #32 AHL playoff eligibility snapshot on deadline day
    dl = _deadline(session)
    if _days_left(dl) == 0:
        me = teams.get(uid)
        ap = st.setdefault("ahl_playoff", {"season": 0, "eligible": [], "paper": []})
        if me is not None and int(ap.get("season") or 0) != _season(session):
            ap["season"] = _season(session)
            ap["eligible"] = sorted({_pid(p) for p in list(getattr(me, "ahl_roster", None) or [])} | set(ap.get("paper") or []))
            _notify(session, "AHL playoff roster set", f"{len(ap['eligible'])} players are eligible for the AHL playoffs.")
    # #21 relationships cool/heal toward neutral each week
    if cur % 7 == 0:
        for tid, row in (st.get("relations") or {}).items():
            s = float(row.get("score") or 50)
            row["score"] = int(round(s + (50 - s) * 0.03))
    _bump(st)


# ============================================================ actions
def run_action(session: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(session)
    act = str((body or {}).get("action") or "")
    fn = _ACTIONS.get(act)
    if fn is None:
        raise ValueError(f"Unknown GM Office action: {act}")
    res = fn(session, st, body or {})
    _bump(st)
    return res if isinstance(res, dict) else {"ok": True}


# ---- #1–#5, #14, #15 deal builder
def _act_propose(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.trade_service import execute_franchise_trade, evaluate_franchise_trade

    raw = body.get("assets_by_team") or {}
    if not isinstance(raw, dict) or len(raw) < 2:
        raise ValueError("A deal needs at least two clubs.")
    if len(raw) > 6:
        raise ValueError("Six clubs is the most a trade call can handle.")
    raw = {str(k): [dict(a) for a in (v or []) if isinstance(a, dict)] for k, v in raw.items()}
    reg = getattr(_league(session), "draft_pick_registry", None) or {}
    for assets in raw.values():
        for a in assets:
            if str(a.get("type") or "") == "pick":
                live = reg.get(str(a.get("id") or "")) or {}
                if live.get("round"):
                    a["round"] = int(live["round"])
            if str(a.get("type") or "") == "pick" and a.get("conditions") and int(a.get("round") or 0) == 1:
                raise ValueError("A 1st-round pick can't be upgraded — use protection instead.")
            if a.get("protection") and int(a.get("round") or 1) != 1:
                raise ValueError("Protection only applies to 1st-round picks.")
    broker = body.get("broker") if isinstance(body.get("broker"), dict) else None
    if broker:
        q = broker_quote(session, str(broker.get("player_id") or ""), str(broker.get("team_id") or ""), float(broker.get("pct") or 50))
        if not q.get("ok"):
            raise ValueError(q.get("reason") or "Broker can't take the salary.")
        # The broker's fee travels with the deal: the user's pick goes to the broker club.
        fee = broker.get("fee_pick")
        if fee:
            raw.setdefault(str(broker["team_id"]), []).append({"type": "pick", "id": str(fee), "team": _uid(session)})
    mode = str(body.get("mode") or "execute")
    if mode == "preview":
        ev = evaluate_franchise_trade(session, assets_by_team=raw)
        return {"ok": True, "evaluation": _slim_eval(ev), "notes": list(ev.get("gm_power_notes") or [])}
    # #14 physicals before anything moves
    if body.get("physical"):
        phys = _physicals(session, raw)
        if not phys["passed"]:
            return {"ok": False, "physical": phys, "message": phys["message"]}
    # #15 a dated trade: agreed now, executed later
    when = str(body.get("execute_on") or "")
    if when:
        ev = evaluate_franchise_trade(session, assets_by_team=raw)
        if not ev.get("accepted"):
            return {"ok": False, "evaluation": _slim_eval(ev), "message": "They won't agree to that deal."}
        day = _resolve_when(session, when)
        row = {"id": f"sched{_cur(session)}_{len(st.get('scheduled') or [])}", "assets_by_team": raw, "broker": broker,
               "execute_day": day, "label": when, "status": "pending", "agreed_day": _cur(session),
               "partners": [t for t in raw if t != _uid(session)], "summary": _summarize(session, raw)}
        st.setdefault("scheduled", []).append(row)
        return {"ok": True, "scheduled": row, "message": f"Deal agreed — it will be filed on {row['label']}."}
    res = execute_franchise_trade(session, assets_by_team=raw, gm_extras={"broker": broker})
    return {"ok": True, "result": _slim_exec(res), "report": st.get("last_trade_report")}


def _slim_eval(ev: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("accepted", "verdict", "value_delta", "user_value", "opposing_value", "rejection_reasons",
            "warnings", "interest_level", "explanation", "gm_power_notes", "cap_impact")
    return {k: ev.get(k) for k in keys if k in ev}


def _slim_exec(res: Dict[str, Any]) -> Dict[str, Any]:
    h = (res or {}).get("history_record") or {}
    return {"headline": h.get("headline") or (res or {}).get("headline"), "trade_id": h.get("trade_id")}


def _summarize(session: Any, raw: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    teams = _teams(session)
    lines = []
    for acq, assets in raw.items():
        for a in assets:
            src = teams.get(str(a.get("team") or ""))
            label = str(a.get("label") or a.get("name") or "")
            if not label:
                if str(a.get("type")) == "pick":
                    label = str(a.get("id"))
                elif str(a.get("type")) in EXTRA_TYPES:
                    label = "Future considerations"
                else:
                    p, _, _ = _find(session, str(a.get("id") or ""))
                    label = _name(p) if p is not None else str(a.get("id"))
            lines.append(f"{label}: {_abbr(src)} → {_abbr(teams.get(str(acq)))}")
    return lines


def _resolve_when(session: Any, when: str) -> int:
    """Calendar index for a dated trade: 'days:N', 'after_draft', 'july_1' or 'season_end'."""
    from datetime import date

    cal = getattr(session, "nhl_calendar", None) or []
    cur = _cur(session)
    if when.startswith("days:"):
        try:
            return min(len(cal) - 1 if cal else cur + 365, cur + max(1, int(when.split(":", 1)[1])))
        except ValueError:
            return cur + 1
    target_md = {"after_draft": (6, 29), "july_1": (7, 1), "season_end": (4, 20)}.get(when)
    if not target_md:
        return cur + 7
    iso = _iso(session)
    try:
        today = date(int(iso[:4]), int(iso[5:7]), int(iso[8:10]))
        target = date(today.year, *target_md)
        if target <= today:
            target = date(today.year + 1, *target_md)
    except Exception:
        return cur + 30
    for i in range(cur + 1, len(cal)):
        ci = str((cal[i] or {}).get("iso") or "")
        try:
            if date(int(ci[:4]), int(ci[5:7]), int(ci[8:10])) >= target:
                return i
        except ValueError:
            continue
    return (len(cal) - 1) if cal else cur + 30


def _run_scheduled(session: Any, st: Dict[str, Any], row: Dict[str, Any]) -> None:
    from services.cpu_inbound_offers import remember_agreed_packages
    from services.trade_service import execute_franchise_trade

    uid = _uid(session)
    raw = row.get("assets_by_team") or {}
    partners = [t for t in raw if t != uid]
    try:
        if len(partners) == 1:
            p = partners[0]
            remember_agreed_packages(session, [{
                "partner_team_id": p,
                "user_gives": [a for a in raw.get(p) or [] if str(a.get("type") or "") not in EXTRA_TYPES],
                "user_gets": [a for a in raw.get(uid) or [] if str(a.get("type") or "") not in EXTRA_TYPES],
            }], ttl_days=2)
        execute_franchise_trade(session, assets_by_team=raw, gm_extras={"broker": row.get("broker")})
        row["status"] = "done"
        _notify(session, "Dated trade filed", "The pre-agreed deal went through: " + "; ".join(row.get("summary") or [])[:300])
    except Exception as e:  # noqa: BLE001
        row["status"] = "voided"
        row["reason"] = str(e)
        for p in partners:
            _adjust_relation(session, st, p, -4, "A pre-agreed deal fell through")
        _notify(session, "Dated trade voided", f"The pre-agreed deal couldn't be filed: {e}")


def _physicals(session: Any, raw: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """#14 — every player coming to the user's club takes a physical."""
    uid = _uid(session)
    rows = []
    passed = True
    for a in raw.get(uid) or []:
        if str(a.get("type") or "") not in ("player", "prospect"):
            continue
        p, _, _ = _find(session, str(a.get("id") or ""))
        if p is None:
            continue
        med = medical_report(session, p)
        r = _rng("phys", _pid(p), _cur(session))
        fail_p = {"A": 0.0, "B": 0.02, "C": 0.07, "D": 0.16, "F": 0.32}.get(med["grade"], 0.05)
        if _injured(p):
            fail_p += 0.25
        ok = r.random() >= fail_p
        rows.append({"player_id": _pid(p), "name": _name(p), "grade": med["grade"], "fail_chance": round(fail_p, 2), "passed": ok})
        passed = passed and ok
    msg = "All players passed their physicals." if passed else (
        "Failed physical: " + ", ".join(r["name"] for r in rows if not r["passed"]) + ". The deal is off.")
    return {"passed": passed, "players": rows, "message": msg}


# ---- #3 future considerations: call in a favour
def _act_call_favor(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    fc_id = str(body.get("fc_id") or "")
    for e in st.get("fc_ledger") or []:
        if e.get("id") == fc_id and e.get("status") == "owed" and e.get("owed_to") == _uid(session):
            team = _teams(session).get(str(e.get("owed_by")))
            e["status"] = "called"
            favs = st.setdefault("favors", {})
            favs[str(e["owed_by"])] = max(1, int(favs.get(str(e["owed_by"]), 0) or 0))
            _adjust_relation(session, st, str(e["owed_by"]), 2, "Settled future considerations")
            return {"ok": True, "message": f"{_abbr(team)} will give you a friendlier price on your next deal."}
    raise ValueError("No open future considerations with that id.")


# ---- #5 retention broker
def broker_quote(session: Any, player_id: str, team_id: str = "", pct: float = 50.0) -> Dict[str, Any]:
    p, owner, _ = _find(session, player_id)
    if p is None:
        return {"ok": False, "reason": "Player not found."}
    full = _cap_hit(p)
    if full <= 1.0:
        return {"ok": False, "reason": "Not enough salary to broker."}
    pct = max(10.0, min(50.0, float(pct or 50)))
    prior = float(getattr(p, "retained_share_pct", 0) or 0)
    take_m = full * (100 - prior) / 100.0 * pct / 100.0
    league = _league(session)
    try:
        from app.sim_engine.economy.cap_engine import max_retained_slots

        slots = max_retained_slots(league)
    except Exception:
        slots = 3
    cands = []
    for tid, t in _teams(session).items():
        if tid in (_uid(session), _tid(owner) if owner is not None else ""):
            continue
        if team_id and tid != team_id:
            continue
        used = len([r for r in list(getattr(t, "retained_salary_records", None) or []) if isinstance(r, dict)])
        space = _cap_limit(t, league) - _team_payroll(t)
        if used >= slots or space < take_m + 0.5:
            continue
        rel = _relation(session, state(session), tid)["score"]
        fee_round = 2 if take_m >= 4 else 3 if take_m >= 2 else 4
        if rel >= 70:
            fee_round += 1
        if _direction(session, tid) == "rebuild":
            fee_round = max(2, fee_round)
        cands.append({"team_id": tid, "abbr": _abbr(t), "cap_space": round(space, 2), "slots_used": used,
                      "fee_round": min(7, fee_round), "relation": rel})
    cands.sort(key=lambda c: (c["fee_round"] * -1, -c["cap_space"]))
    if team_id and not cands:
        return {"ok": False, "reason": "That club has no cap room or retention slots for this."}
    return {"ok": bool(cands), "player": _name(p), "full_cap": round(full, 3), "retain_m": round(take_m, 3),
            "pct": pct, "candidates": cands[:6], "reason": "" if cands else "No club can absorb that salary right now.",
            "after_cap": round(full * (100 - prior) / 100.0 - take_m, 3)}


# ---- #16 what would it take
def _act_wwit(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.trade_finder import find_trade_offers

    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) == _uid(session):
        raise ValueError("Pick a player on another club.")
    res = find_trade_offers(session, asset_type="player", asset_id=pid, mode="buy", target_team_id=_tid(team), limit=3)
    offers = list(res.get("offers") or [])
    _maybe_rivals(session, st, p, team)
    rel = _relation(session, st, _tid(team))
    gm = str(getattr(team, "gm_name", "") or "Their GM")
    if offers:
        msg = f"{gm}: \"Here's what gets it done.\""
    else:
        msg = f"{gm}: \"Nothing you have moves the needle for {_name(p).split()[-1]}.\""
        if rel["score"] < 30:
            msg = f"{gm} won't even name a price. ({relation_tier(rel['score'])})"
    return {"ok": True, "message": msg, "offers": offers, "near_misses": res.get("near_misses") or [],
            "rivals": (st.get("rivals") or {}).get(pid)}


def _maybe_rivals(session: Any, st: Dict[str, Any], p: Any, team: Any) -> None:
    """#42 — once you show interest, other contenders may jump in."""
    pid = _pid(p)
    cur = _cur(session)
    if (st.get("rivals") or {}).get(pid):
        return
    r = _rng("rival", pid, cur // 3)
    if _ovr(p) < 76 or r.random() > 0.55:
        return
    contenders = [tid for tid in _teams(session) if tid not in (_uid(session), _tid(team)) and _direction(session, tid) == "contend"]
    r.shuffle(contenders)
    picked = contenders[: r.choice([1, 1, 2, 2, 3])]
    if not picked:
        return
    st.setdefault("rivals", {})[pid] = {"teams": picked, "until": cur + RIVAL_ALERT_DAYS, "since": cur}
    names = ", ".join(_abbr(_teams(session).get(t)) for t in picked)
    _notify(session, f"Rival interest: {_name(p)}", f"{names} {'are' if len(picked) > 1 else 'is'} also calling on {_name(p)}. The price just went up.")


# ---- #17 auctions
def _act_auction_start(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) != _uid(session):
        raise ValueError("You can only auction your own players.")
    days = max(1, min(AUCTION_MAX_DAYS, int(body.get("days") or 2)))
    st.setdefault("auctions", {})[pid] = {"status": "open", "opened_day": _cur(session),
                                          "closes_day": _cur(session) + days, "bids": [], "name": _name(p)}
    st.setdefault("shopping", {})[pid] = {"mode": "public", "since": _cur(session)}
    _effects(session, _uid(session), pid, {"player_morale": -4})
    return {"ok": True, "message": f"Bids for {_name(p)} close in {days} day(s). Every club has been told."}


def _close_auction(session: Any, st: Dict[str, Any], pid: str, auc: Dict[str, Any]) -> None:
    from services.trade_finder import find_trade_offers

    try:
        res = find_trade_offers(session, asset_type="player", asset_id=pid, mode="sell", limit=6, eager=True)
        bids = list(res.get("offers") or [])
    except Exception as e:  # noqa: BLE001
        bids = []
        auc["error"] = str(e)
    auc["bids"] = bids
    auc["status"] = "closed"
    p, _, _ = _find(session, pid)
    if bids:
        _notify(session, f"Auction closed: {_name(p)}", f"{len(bids)} club(s) put in a bid. Pick a winner in the GM Office.")
    else:
        _notify(session, f"Auction closed: {_name(p)}", "No club met your price. Public shopping cost him some morale.")


def _act_auction_close_now(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    auc = (st.get("auctions") or {}).get(pid)
    if not auc:
        raise ValueError("No auction for that player.")
    _close_auction(session, st, pid, auc)
    return {"ok": True, "auction": auc}


def _act_auction_accept(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.trade_service import execute_franchise_trade

    pid = str(body.get("player_id") or "")
    auc = (st.get("auctions") or {}).get(pid) or {}
    bids = list(auc.get("bids") or [])
    i = int(body.get("index") or 0)
    if not (0 <= i < len(bids)):
        raise ValueError("Pick one of the bids.")
    bid = bids[i]
    abt = bid.get("assets_by_team")
    if not isinstance(abt, dict):
        uid = _uid(session)
        partner = str(bid.get("partner_team_id") or "")
        abt = {partner: [dict(a, team=uid) for a in bid.get("user_gives") or []],
               uid: [dict(a, team=partner) for a in bid.get("user_gets") or []]}
    res = execute_franchise_trade(session, assets_by_team=abt)
    st["auctions"].pop(pid, None)
    for j, other in enumerate(bids):
        if j != i and other.get("partner_team_id"):
            _adjust_relation(session, st, str(other["partner_team_id"]), -1, "Lost your auction")
    return {"ok": True, "result": _slim_exec(res), "report": st.get("last_trade_report")}


# ---- #18 bluff
def _act_bluff(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    tid = str(body.get("team_id") or "")
    team = _teams(session).get(tid)
    if team is None or tid == _uid(session):
        raise ValueError("Pick a club to bluff.")
    cur = _cur(session)
    if (st.get("leverage") or {}).get(tid):
        raise ValueError("You already played that card with them this week.")
    pid = str(body.get("player_id") or "")
    # Truth matters: an open auction with bids, rival interest, or a live block listing.
    truthful = bool(pid and (((st.get("auctions") or {}).get(pid) or {}).get("bids")
                             or (st.get("rivals") or {}).get(pid)
                             or ((st.get("shopping") or {}).get(pid) or {}).get("mode") == "public"))
    rel = _relation(session, st, tid)["score"]
    risk = float(getattr(team, "risk_tolerance", 0.5) or 0.5) if not hasattr(getattr(team, "risk_tolerance", None), "__dict__") else 0.5
    chance = 0.38 + (0.30 if truthful else 0.0) + (rel - 50) / 250.0 - (risk - 0.5) * 0.2
    chance = max(0.1, min(0.9, chance))
    worked = _rng("bluff", tid, cur, pid).random() < chance
    if worked:
        st.setdefault("leverage", {})[tid] = {"mult": 0.93, "until": cur + BLUFF_DAYS, "worked": True}
        msg = f"{_abbr(team)} bought it — they'll sweeten their side by about 7% for the next {BLUFF_DAYS} days."
    else:
        st.setdefault("leverage", {})[tid] = {"mult": 1.07, "until": cur + BLUFF_DAYS + 2, "worked": False}
        _adjust_relation(session, st, tid, -7, "Caught you bluffing")
        msg = f"{_abbr(team)} called your bluff. Prices with them are up ~7% and the relationship took a hit."
    return {"ok": True, "worked": worked, "chance": round(chance, 2), "truthful": truthful, "message": msg}


# ---- #19 quiet vs public shopping
def _act_shop(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    mode = str(body.get("mode") or "off")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) != _uid(session):
        raise ValueError("You can only shop your own players.")
    if mode == "off":
        (st.get("shopping") or {}).pop(pid, None)
        return {"ok": True, "message": f"{_name(p)} is off the market."}
    if mode not in ("quiet", "public"):
        raise ValueError("Mode must be quiet, public or off.")
    st.setdefault("shopping", {})[pid] = {"mode": mode, "since": _cur(session)}
    if mode == "public":
        sens = _psych(p, "trade_rumor_sensitivity", 0.5)
        hit = -round(3 + 6 * sens)
        _effects(session, _uid(session), pid, {"player_morale": hit, "media_pressure": 3})
        try:
            from services.trade_block import add_to_block  # optional

            add_to_block(session, pid)
        except Exception:
            pass
        return {"ok": True, "message": f"{_name(p)} is publicly on the block. More calls, but he's rattled (morale {hit}) and buyers pay ~6% less."}
    return {"ok": True, "message": f"Quietly shopping {_name(p)}: only your closest contacts know. Fewer calls, no damage."}


# ---- #24 hold out
def _act_hold(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) != _uid(session):
        raise ValueError("You can only hold out your own players.")
    on = bool(body.get("on", True))
    if not on:
        (st.get("holds") or {}).pop(pid, None)
        p._gm_trade_hold = False
        return {"ok": True, "message": f"{_name(p)} is back in the lineup."}
    days = max(1, min(HOLD_MAX_DAYS, int(body.get("days") or 3)))
    st.setdefault("holds", {})[pid] = {"until": _cur(session) + days, "since": _cur(session)}
    p._gm_trade_hold = True
    _effects(session, _uid(session), pid, {"player_morale": -3, "media_pressure": 4})
    _wire(session, f"{_name(p)} scratched for 'trade-related reasons'", "Reporters read the tea leaves: a deal is close.", _uid(session))
    return {"ok": True, "message": f"{_name(p)} is held out for up to {days} days. Everyone now knows a deal is close."}


def is_on_trade_hold(player: Any) -> bool:
    return bool(getattr(player, "_gm_trade_hold", False))


# ---- #25 media leak
def _act_leak(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    kind = str(body.get("kind") or "ntc")
    p, team, _ = _find(session, pid)
    if p is None or team is None:
        raise ValueError("Player not found.")
    lk = st.setdefault("leaks", {}).setdefault(pid, {})
    if int(lk.get("day") or -99) >= _cur(session) - 5 and lk.get("kind") == kind:
        raise ValueError("You already leaked about him this week.")
    lk.update({"kind": kind, "day": _cur(session)})
    if kind == "ntc":
        if _tid(team) != _uid(session):
            raise ValueError("NTC pressure works on your own players.")
        lk["ntc_pressure"] = 0.15
        _effects(session, _uid(session), pid, {"player_morale": -5, "media_pressure": 6})
        _wire(session, f"Sources: {_name(p)} 'not in the plans'", "The leak is meant to push him to waive.", _uid(session))
        return {"ok": True, "message": f"Leaked. {_name(p)} is far more likely to waive (+15%), but his morale dropped."}
    if kind == "pressure":
        if _tid(team) == _uid(session):
            raise ValueError("Pressure leaks target another club's player.")
        tid = _tid(team)
        st.setdefault("leverage", {})[tid] = {"mult": 0.96, "until": _cur(session) + 6, "worked": True}
        _adjust_relation(session, st, tid, -5, "Leaked your interest to the media")
        _wire(session, f"League buzz: {_name(p)} on the move?", f"Insiders say {_abbr(team)} are listening.", tid)
        return {"ok": True, "message": f"The story is out. {_abbr(team)} feel the heat (~4% cheaper for 6 days) but their GM is annoyed."}
    raise ValueError("Leak kind must be ntc or pressure.")


def ntc_leak_bonus(session: Any, player_id: str) -> float:
    st = state(session)
    lk = (st.get("leaks") or {}).get(str(player_id)) or {}
    if lk.get("kind") == "ntc" and _cur(session) - int(lk.get("day") or -99) <= 14:
        return float(lk.get("ntc_pressure") or 0.0)
    return 0.0


# ---- #26 permission to talk
def _act_permission(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) == _uid(session):
        raise ValueError("Permission to talk is for another club's player.")
    if _years(p) > 1:
        raise ValueError(f"{_name(p)} has {_years(p)} years left — no need to extend before acquiring him.")
    tid = _tid(team)
    rel = _relation(session, st, tid)["score"]
    perm = (st.get("permissions") or {}).get(pid) or {}
    if not perm:
        granted = _rng("perm", pid, _cur(session) // 7).random() < 0.45 + (rel - 50) / 120.0
        perm = {"status": "granted" if granted else "refused", "team_id": tid, "day": _cur(session),
                "ask": _extension_ask(session, p)}
        st.setdefault("permissions", {})[pid] = perm
        if not granted:
            return {"ok": False, "permission": perm, "message": f"{_abbr(team)} won't let you talk to {_name(p)}'s camp."}
    if perm.get("status") == "refused":
        return {"ok": False, "permission": perm, "message": "They already said no this week."}
    if body.get("aav_m") is None:
        return {"ok": True, "permission": perm, "message": f"You may talk to {_name(p)}'s agent. His ask: {perm['ask']['years']} yrs × ${perm['ask']['aav_m']:.2f}M."}
    aav = float(body.get("aav_m") or 0)
    years = int(body.get("years") or 0)
    ask = perm["ask"]
    years = max(1, min(8, years))
    gap = (ask["aav_m"] - aav) / max(0.5, ask["aav_m"])
    term_fit = 1.0 - abs(years - ask["years"]) * 0.06
    accept_p = max(0.0, min(0.97, 0.9 - gap * 3.2)) * term_fit
    ok = _rng("permdeal", pid, aav, years, _cur(session)).random() < accept_p
    if ok:
        perm.update({"status": "agreed", "aav_m": round(aav, 3), "years": years})
        return {"ok": True, "permission": perm, "message": f"Handshake: {_name(p)} signs {years} × ${aav:.2f}M as soon as the trade is done."}
    perm["last_offer"] = {"aav_m": aav, "years": years}
    return {"ok": False, "permission": perm, "message": f"The agent passed on {years} × ${aav:.2f}M."}


def _extension_ask(session: Any, p: Any) -> Dict[str, Any]:
    try:
        from services.contract_economy import compute_market_value

        aav = float(compute_market_value(p, _league(session)) or 0.0)
    except Exception:
        aav = 0.0
    if aav <= 0:
        aav = max(0.9, (_ovr(p) - 60) * 0.32)
    age = _age(p)
    years = 8 if age <= 26 else 6 if age <= 29 else 4 if age <= 32 else 2
    return {"aav_m": round(aav * 1.04, 2), "years": years}


# ---- #33 AHL loans
def _act_loan(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    tid = str(body.get("team_id") or "")
    p, team, loc = _find(session, pid)
    dest = _teams(session).get(tid)
    if p is None or team is None or _tid(team) != _uid(session):
        raise ValueError("You can only loan your own players.")
    if dest is None or tid == _uid(session):
        raise ValueError("Pick another organization's AHL club.")
    if loc != "AHL" or _is_nhl_contract(p):
        raise ValueError("Only AHL-contract players on your farm can be loaned.")
    rel = _relation(session, st, tid)["score"]
    if rel < 30:
        raise ValueError(f"{_abbr(dest)} won't take your players right now ({relation_tier(rel)}).")
    team.ahl_roster = [x for x in list(team.ahl_roster or []) if _pid(x) != pid]
    dest.ahl_roster = list(getattr(dest, "ahl_roster", None) or []) + [p]
    loan = {"id": f"loan{_cur(session)}_{pid}", "player_id": pid, "name": _name(p), "to": tid,
            "day": _cur(session), "return_day": _cur(session) + LOAN_DAYS, "status": "active", "ovr_start": round(_ovr(p))}
    st.setdefault("loans", []).append(loan)
    _adjust_relation(session, st, tid, 2, "Loaned them a player")
    return {"ok": True, "loan": loan, "message": f"{_name(p)} joins {_abbr(dest)}'s farm for {LOAN_DAYS} days of ice time."}


def _return_loan(session: Any, st: Dict[str, Any], loan: Dict[str, Any]) -> None:
    dest = _teams(session).get(str(loan.get("to")))
    home = _teams(session).get(_uid(session))
    pid = str(loan.get("player_id"))
    p = None
    if dest is not None:
        for x in list(getattr(dest, "ahl_roster", None) or []):
            if _pid(x) == pid:
                p = x
        dest.ahl_roster = [x for x in list(getattr(dest, "ahl_roster", None) or []) if _pid(x) != pid]
    if p is not None and home is not None:
        home.ahl_roster = list(getattr(home, "ahl_roster", None) or []) + [p]
        loan["ovr_end"] = round(_ovr(p))
    loan["status"] = "returned"
    _notify(session, "Loan over", f"{loan.get('name')} is back on your farm after his loan.")


def _act_loan_recall(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    lid = str(body.get("loan_id") or "")
    for loan in st.get("loans") or []:
        if loan.get("id") == lid and loan.get("status") == "active":
            _return_loan(session, st, loan)
            _adjust_relation(session, st, str(loan.get("to")), -2, "Recalled a loan early")
            return {"ok": True, "message": f"{loan.get('name')} recalled."}
    raise ValueError("No active loan with that id.")


# ---- #31 paper transactions
def _act_paper(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    p, team, loc = _find(session, pid)
    if p is None or team is None or _tid(team) != _uid(session) or loc != "NHL":
        raise ValueError("Pick an NHL player on your roster.")
    dl = _deadline(session)
    if _days_left(dl) > 3 or _days_left(dl) < 0:
        raise ValueError("Paper transactions happen in the last three days before the deadline.")
    if not _waiver_exempt(p):
        raise ValueError(f"{_name(p)} would need waivers — paper moves only work for waiver-exempt players.")
    ap = st.setdefault("ahl_playoff", {"season": 0, "eligible": [], "paper": []})
    if pid not in ap.setdefault("paper", []):
        ap["paper"].append(pid)
    return {"ok": True, "message": f"Paper move filed: {_name(p)} is AHL-playoff eligible and stays with the big club."}


def _waiver_exempt(p: Any) -> bool:
    try:
        from services.contract_economy import is_waiver_exempt  # type: ignore

        return bool(is_waiver_exempt(p))
    except Exception:
        pass
    return _age(p) <= 22 and bool(_contract(p).get("is_entry_level"))


# ---- #35 pro scouting
def _act_pro_scout(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None or _tid(team) == _uid(session):
        raise ValueError("Pro scouts cover other clubs' players.")
    ps = st.setdefault("pro_scouting", {"assignments": {}, "reports": {}})
    if body.get("recall"):
        ps["assignments"].pop(pid, None)
        return {"ok": True, "message": "Scout recalled."}
    if pid in ps["assignments"]:
        raise ValueError("A scout is already on him.")
    if len(ps["assignments"]) >= PRO_SCOUT_SLOTS:
        raise ValueError(f"All {PRO_SCOUT_SLOTS} pro scouts are on assignment.")
    ps["assignments"][pid] = {"team_id": _tid(team), "day": _cur(session), "ready_day": _cur(session) + _pro_scout_days(session), "name": _name(p)}
    return {"ok": True, "message": f"A pro scout is watching {_name(p)}. Report in {_pro_scout_days(session)} days."}


def _scout_report(session: Any, p: Any, team: Any) -> Dict[str, Any]:
    s = _stats(session, _pid(p))
    gp = max(1, int(s.get("gp") or 0))
    pts = int(s.get("pts") or 0)
    med = medical_report(session, p)
    room = locker_report(session, p)
    consistency = 1.0 - _psych(p, "consistency_dampener", 0.5) * 0 - _psych(p, "randomness_amplification", 0.5) * 0.5
    r = _rng("verdict", _pid(p))
    pot = _pot(p)
    ovr = _ovr(p)
    verdict = ("Franchise piece" if ovr >= 88 else "Core player" if ovr >= 82 else
               "Middle-six / top-four" if ovr >= 76 else "Depth piece" if ovr >= 70 else "Fringe")
    upside = "Still climbing" if pot - ovr >= 5 and _age(p) <= 24 else "What you see is what you get" if _age(p) < 31 else "On the back nine"
    return {
        "player_id": _pid(p), "name": _name(p), "team": _abbr(team), "day": _cur(session), "iso": _iso(session),
        "headshot": _headshot(p),
        "ovr": round(ovr), "pot": round(pot), "age": _age(p), "pos": _pos(p),
        "form": {"gp": int(s.get("gp") or 0), "pts": pts, "ppg": round(pts / gp, 2),
                 "xgf_pct": round(float(s.get("xgf") or 0) / max(0.01, float(s.get("xgf") or 0) + float(s.get("xga") or 0)) * 100, 1) if s.get("xgf") else None},
        "consistency": round(max(0.0, min(1.0, consistency)) * 100),
        "clutch": round(_psych(p, "pressure_response", 0.5) * 100),
        "playoff_nerves": round(_psych(p, "playoff_nerves", 0.5) * 100),
        "medical": med, "character": room,
        "verdict": verdict, "upside": upside,
        "note": r.choice([
            "Competes every shift.", "Takes nights off on the road.", "Coaches rave about his habits.",
            "Better in a structured system.", "Thrives with skill around him.", "Plays bigger than his size.",
        ]),
    }


# ---- #36 medical
def medical_report(session: Any, p: Any) -> Dict[str, Any]:
    h = getattr(p, "health", None)
    hist = list(getattr(h, "injury_history", None) or [])
    days = int(getattr(h, "days_injured_career", 0) or 0)
    risk = float(getattr(h, "injury_risk_baseline", 0.3) or 0.3)
    wear = float(getattr(h, "wear_and_tear", 0.0) or 0.0)
    chronic = list(getattr(h, "chronic_flags", None) or [])
    major = sum(1 for x in hist if str((x or {}).get("tier") or "") in ("major", "severe", "season_ending", "long_term"))
    score = risk * 45 + wear * 30 + min(25, days / 12) + major * 6 + len(chronic) * 8
    grade = "A" if score < 18 else "B" if score < 28 else "C" if score < 40 else "D" if score < 55 else "F"
    return {
        "grade": grade, "score": round(score, 1), "games_lost_career": days, "injuries": len(hist),
        "major": major, "chronic": [str(c) for c in chronic][:4], "current": _injured(p),
        "games_remaining": _injury_games_left(p),
        "recent": [{"label": (x or {}).get("tier_label") or (x or {}).get("tier"), "games": (x or {}).get("games")} for x in hist[-4:]],
    }


# ---- #37 locker room
def locker_report(session: Any, p: Any) -> Dict[str, Any]:
    lead = _psych(p, "leadership_emergence")
    fit = _psych(p, "locker_room_fit")
    coach = _psych(p, "coach_trust")
    conflict = _psych(p, "conflict_escalation")
    mentor = _psych(p, "rookie_mentor_tendency")
    morale = _psych(p, "morale", 0.7)
    flags = []
    if conflict >= 0.65:
        flags.append("Has clashed with teammates")
    if coach <= 0.35:
        flags.append("Tuned out the coach")
    if morale <= 0.4:
        flags.append("Unhappy with his situation")
    if lead >= 0.65:
        flags.append("Natural leader")
    if mentor >= 0.65:
        flags.append("Good with young players")
    try:
        from services.drama_events import player_drama_history  # optional

        recent = player_drama_history(session, _pid(p))
    except Exception:
        recent = [e.get("headline") for e in list(getattr(session, "storyline_events", None) or [])[-200:]
                  if isinstance(e, dict) and str(e.get("player_id") or "") == _pid(p)][-3:]
    tag = ("Room anchor" if lead >= 0.65 and fit >= 0.6 else "Problem in the room" if conflict >= 0.65 or fit <= 0.35
           else "Low-maintenance" if fit >= 0.55 else "Quiet")
    return {"tag": tag, "leadership": round(lead * 100), "fit": round(fit * 100), "coachable": round(coach * 100),
            "volatility": round(conflict * 100), "morale": round(morale * 100), "flags": flags, "recent": recent}


# ---- #22 / #46 owner
def _act_owner_ask(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    team = _teams(session).get(_uid(session))
    owner = getattr(team, "ownership", None)
    cur = _cur(session)
    asks = (st.setdefault("owner", {}).setdefault("asks", []))
    recent = [a for a in asks if cur - int(a.get("day") or -99) < 14]
    if len(recent) >= 2:
        return {"ok": False, "message": "Ownership: \"We just talked about this. Make it work.\""}
    amb = float(getattr(owner, "ambition", 0.5) or 0.5)
    will = float(getattr(owner, "budget_willingness", 0.5) or 0.5)
    pat = float(getattr(owner, "patience", 0.5) or 0.5)
    rows = _standing_rows(session)
    me = rows.get(_uid(session)) or {}
    winning = float(me.get("pct") or 0.5)
    chance = 0.25 + amb * 0.3 + will * 0.25 + (winning - 0.5) * 0.9 - len(recent) * 0.15
    chance = max(0.05, min(0.92, chance))
    ok = _rng("owner", cur, len(asks)).random() < chance
    asks.append({"day": cur, "ok": ok, "reason": str(body.get("reason") or "")})
    if ok:
        st["owner"].setdefault("approvals", {})[str(cur)] = {"until": cur + OWNER_APPROVAL_DAYS, "reason": str(body.get("reason") or "")}
        return {"ok": True, "chance": round(chance, 2), "message": f"Ownership signs off. You have {OWNER_APPROVAL_DAYS} days to get it done."}
    _effects(session, _uid(session), "", {"gm_trust": -2})
    _ = pat
    return {"ok": False, "chance": round(chance, 2), "message": "Ownership says no. Find the money elsewhere."}


# ---- #6 / #7 / #50 negotiating-rights trades
def rights_window_open(session: Any) -> bool:
    m, d = _md(session)
    return (m == 5) or (m == 6) or (m == 7 and d <= 0)


def rights_value_round(p: Any, rfa: bool) -> int:
    o = _ovr(p)
    if rfa:
        return 2 if o >= 84 else 3 if o >= 78 else 4 if o >= 72 else 6
    return 3 if o >= 86 else 4 if o >= 80 else 5 if o >= 74 else 7


def _expiring_status(p: Any) -> str:
    c = _contract(p)
    if _years(p) > 1:
        return ""
    st = str(c.get("expiry_status") or c.get("rights_status") or c.get("rights") or "").upper()
    return "RFA" if "RFA" in st else "UFA" if st else ""


def _act_rights_trade(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """Sell your pending UFA/RFA's rights for a pick, or buy a CPU player's rights."""
    from services.trade_service import execute_franchise_trade

    if not rights_window_open(session) and not body.get("draft_floor"):
        raise ValueError("Negotiating-rights trades happen in May and June, before free agency opens.")
    pid = str(body.get("player_id") or "")
    p, team, _ = _find(session, pid)
    if p is None or team is None:
        raise ValueError("Player not found.")
    status = _expiring_status(p)
    if not status:
        raise ValueError(f"{_name(p)} isn't a pending free agent.")
    uid = _uid(session)
    rnd = rights_value_round(p, status == "RFA")
    league = _league(session)
    reg = getattr(league, "draft_pick_registry", None) or {}
    if _tid(team) == uid:
        buyer = str(body.get("team_id") or "")
        if not buyer:
            raise ValueError("Pick a club to sell his rights to.")
        pick = _find_pick(reg, buyer, rnd)
        if not pick:
            raise ValueError("That club has no pick in the right range to send back.")
        raw = {buyer: [{"type": "player", "id": pid, "team": uid}], uid: [{"type": "pick", "id": pick, "team": buyer}]}
    else:
        seller = _tid(team)
        pick = _find_pick(reg, uid, rnd)
        if not pick:
            raise ValueError("You don't have a pick in the right range to pay for his rights.")
        raw = {uid: [{"type": "player", "id": pid, "team": seller}], seller: [{"type": "pick", "id": pick, "team": uid}]}
    res = execute_franchise_trade(session, assets_by_team=raw)
    return {"ok": True, "result": _slim_exec(res), "message": f"Rights to {_name(p)} ({status}) moved for a round-{rnd} pick."}


def _find_pick(reg: Dict[str, Any], owner_tid: str, want_round: int) -> str:
    best = None
    for pid, row in reg.items():
        if not isinstance(row, dict) or row.get("resolved"):
            continue
        if str(row.get("current_owner_team_id")) != str(owner_tid):
            continue
        rnd = int(row.get("round") or 0)
        if rnd < want_round:
            continue
        key = (rnd - want_round, int(row.get("year") or 0))
        if best is None or key < best[0]:
            best = (key, pid)
    return best[1] if best else ""


# ---- #43 deadline frenzy
def _act_frenzy_next(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.trade_finder import find_trade_offers

    dl = _deadline(session)
    if _days_left(dl) != 0:
        raise ValueError("The frenzy clock only runs on deadline day.")
    fr = st.setdefault("frenzy", {"day": -1, "hour": 9, "calls": []})
    if int(fr.get("day") or -1) != _cur(session):
        fr.update({"day": _cur(session), "hour": 9, "calls": []})
    if int(fr["hour"]) >= 15:
        raise ValueError("3:00 PM ET — the deadline has passed. Paperwork only.")
    fr["hour"] = int(fr["hour"]) + 1
    uid = _uid(session)
    shop = [pid for pid, s in (st.get("shopping") or {}).items() if s.get("mode") in ("quiet", "public")]
    me = _teams(session).get(uid)
    if not shop and me is not None:
        exp = sorted([p for p in list(getattr(me, "roster", None) or []) if _years(p) <= 1], key=lambda p: -_ovr(p))
        shop = [_pid(p) for p in exp[:3]]
    calls = []
    r = _rng("frenzy", _cur(session), fr["hour"])
    for pid in shop[:2]:
        try:
            res = find_trade_offers(session, asset_type="player", asset_id=pid, mode="sell", limit=1, eager=True, lead=fr["hour"])
            for o in res.get("offers") or []:
                o["hour"] = fr["hour"]
                calls.append(o)
        except Exception:
            continue
    if r.random() < 0.35:
        calls.append({"hour": fr["hour"], "rumor": r.choice([
            "Two Western contenders are going after the same rental.",
            "A seller just dropped its asking price on a top-four D.",
            "One club is trying to dump salary before 3 PM.",
            "Agents are calling about term for rentals.",
        ])})
    fr["calls"] = (fr.get("calls") or []) + calls
    return {"ok": True, "hour": fr["hour"], "calls": calls,
            "message": f"{fr['hour']}:00 — {len([c for c in calls if c.get('partner_team_id')])} new call(s)."}


# ---- #49 expansion planner
def _act_expansion(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    ex = st.setdefault("expansion", {"protected": [], "side_deals": []})
    if body.get("protect") is not None:
        ids = [str(x) for x in body.get("protect") or []]
        me = _teams(session).get(_uid(session))
        roster = {_pid(p): p for p, _ in _org(me)} if me is not None else {}
        f = [i for i in ids if i in roster and _bucket(roster[i]) == "F"]
        d = [i for i in ids if i in roster and _bucket(roster[i]) == "D"]
        g = [i for i in ids if i in roster and _bucket(roster[i]) == "G"]
        if len(g) > 1 or not ((len(f) <= 7 and len(d) <= 3) or len(f) + len(d) <= 8):
            raise ValueError("Protect 7 F + 3 D + 1 G, or 8 skaters + 1 G.")
        ex["protected"] = ids
        return {"ok": True, "message": f"Protection list saved ({len(f)}F/{len(d)}D/{len(g)}G)."}
    if body.get("side_deal_player"):
        pid = str(body.get("side_deal_player"))
        pick = str(body.get("pick_id") or "")
        ex["side_deals"].append({"player_id": pid, "pick_id": pick, "day": _cur(session)})
        return {"ok": True, "message": "Side deal on file: the pick goes to the expansion club if they take that player."}
    raise ValueError("Nothing to do.")


def _act_cancel_scheduled(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    sid = str(body.get("id") or "")
    for row in st.get("scheduled") or []:
        if row.get("id") == sid and row.get("status") == "pending":
            row["status"] = "cancelled"
            for p in row.get("partners") or []:
                _adjust_relation(session, st, str(p), -8, "You backed out of an agreed deal")
            return {"ok": True, "message": "Deal called off. Their GM won't forget it."}
    raise ValueError("No pending deal with that id.")


def _act_broker_quote(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    return broker_quote(session, str(body.get("player_id") or ""), str(body.get("team_id") or ""), float(body.get("pct") or 50))


_ACTIONS = {
    "practice": lambda s, st, body: _act_practice(s, st, body),
    "coaching": lambda s, st, body: _act_coaching(s, st, body),
    "job": lambda s, st, body: _act_job(s, st, body),
    "country": lambda s, st, body: _act_country(s, st, body),
    "agents": lambda s, st, body: _act_agents(s, st, body),
    "people": lambda s, st, body: _act_people(s, st, body),
    "medical": lambda s, st, body: _act_medical(s, st, body),
    "machine": lambda s, st, body: _act_machine(s, st, body),
    "other_road": lambda s, st, body: _act_road(s, st, body),
    "race": lambda s, st, body: _act_race(s, st, body),
    "building": lambda s, st, body: _act_building(s, st, body),
    "box": lambda s, st, body: _act_box(s, st, body),
    "after": lambda s, st, body: _act_after(s, st, body),
    "dream": lambda s, st, body: _act_dream(s, st, body),
    "room": lambda s, st, body: _act_room(s, st, body),
    "school": lambda s, st, body: _act_school(s, st, body),
    "rival": lambda s, st, body: _act_rival(s, st, body),
    "tapes": lambda s, st, body: _act_tapes(s, st, body),
    "naming": lambda s, st, body: _act_naming(s, st, body),
    "ebug": lambda s, st, body: _act_ebug(s, st, body),
    "book": lambda s, st, body: _act_book(s, st, body),
    "rookies": lambda s, st, body: _act_rookies(s, st, body),
    "sale": lambda s, st, body: _act_sale(s, st, body),
    "cards": lambda s, st, body: _act_cards(s, st, body),
    "house": lambda s, st, body: _act_rules(s, st, body),
    "exit": lambda s, st, body: _act_exit(s, st, body),
    "blood": lambda s, st, body: _act_blood(s, st, body),
    "last": lambda s, st, body: _act_last(s, st, body),
    "poll": lambda s, st, body: _act_poll(s, st, body),
    "shots": lambda s, st, body: _act_shots(s, st, body),
    "long": lambda s, st, body: _act_long(s, st, body),
    "abroad": lambda s, st, body: _act_abroad(s, st, body),
    "allstar": lambda s, st, body: _act_allstar(s, st, body),
    "panel": lambda s, st, body: _act_panel(s, st, body),
    "plays": lambda s, st, body: _act_plays(s, st, body),
    "rumour": lambda s, st, body: _act_rumour(s, st, body),
    "tradition": lambda s, st, body: _act_tradition(s, st, body),
    "number": lambda s, st, body: _act_number(s, st, body),
    "propose": _act_propose,
    "call_favor": _act_call_favor,
    "what_would_it_take": _act_wwit,
    "auction_start": _act_auction_start,
    "auction_close_now": _act_auction_close_now,
    "auction_accept": _act_auction_accept,
    "bluff": _act_bluff,
    "shop": _act_shop,
    "hold": _act_hold,
    "leak": _act_leak,
    "permission": _act_permission,
    "loan": _act_loan,
    "loan_recall": _act_loan_recall,
    "paper": _act_paper,
    "pro_scout": _act_pro_scout,
    "owner_ask": _act_owner_ask,
    "rights_trade": _act_rights_trade,
    "frenzy_next": _act_frenzy_next,
    "expansion": _act_expansion,
    "cancel_scheduled": _act_cancel_scheduled,
    "broker_quote": _act_broker_quote,
}


# ============================================================ payloads
def _headshot(p: Any) -> Dict[str, Any]:
    try:
        from app.sim_engine.generation.player_headshots import ensure_player_headshot, headshot_fields_from_player

        ensure_player_headshot(p)
        out = dict(headshot_fields_from_player(p))
        nhl_id = getattr(p, "nhl_id", None) or getattr(p, "nhl_player_id", None)
        if nhl_id:
            out["nhl_id"] = nhl_id
        return out
    except Exception:
        return {}


def _prow(session: Any, p: Any, team: Any, loc: str = "") -> Dict[str, Any]:
    c = _contract(p)
    try:
        from app.sim_engine.trades.clause_consent import clause_profile

        cl = clause_profile(p)
    except Exception:
        cl = {"label": "None"}
    return {
        "id": _pid(p), "name": _name(p), "pos": _pos(p), "age": _age(p), "ovr": round(_ovr(p)),
        "pot": round(_pot(p)), "cap": round(_cap_hit(p), 3), "years": _years(p), "loc": loc,
        "team_id": _tid(team) if team is not None else "", "team": _abbr(team) if team is not None else "",
        "clause": cl.get("label") or "None", "injured": _injured(p), "expiring": _expiring_status(p),
        "contract_type": "NHL" if _is_nhl_contract(p) else ("AHL" if c else "Unsigned"),
        "hold": is_on_trade_hold(p),
        "headshot": _headshot(p),
    }


def _race_live(session: Any) -> bool:
    from services.college_race import live

    return live(session)


def build_payload(session: Any, tab: str = "deals", *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    st = state(session)
    tab = tab or "deals"
    teams = _teams(session)
    uid = _uid(session)
    dl = _deadline(session)
    head = {
        "tab": tab,
        "user_team_id": uid,
        "season": _season(session),
        "iso": _iso(session),
        "deadline": dl,
        "freeze": _md(session)[0] == 12 and FREEZE_START[1] <= _md(session)[1] <= FREEZE_END[1],
        "rights_window": rights_window_open(session),
        "race_live": _race_live(session),
        "teams": [{"id": tid, "abbr": _abbr(t), "name": _tname(t), "direction": _direction(session, tid),
                   "relation": _relation(session, st, tid)["score"] if tid != uid else None}
                  for tid, t in sorted(teams.items(), key=lambda kv: _abbr(kv[1]))],
        "events": list(reversed(st.get("events") or []))[:12],
        "last_trade_report": st.get("last_trade_report"),
    }
    builder = {
        "deals": _tab_deals, "negotiation": _tab_negotiation, "contracts": _tab_contracts,
        "intel": _tab_intel, "org": _tab_org, "coaches": _tab_coaches, "job": _tab_job, "country": _tab_country, "agents": _tab_agents, "people": _tab_people, "medical": _tab_medical, "machine": _tab_machine, "box": _tab_box, "number": _tab_number, "after": _tab_after, "dream": _tab_dream, "room": _tab_room, "school": _tab_school, "rival": _tab_rival, "today": _tab_today, "ebug": _tab_ebug, "book": _tab_book, "rookies": _tab_rookies, "sale": _tab_sale, "cards": _tab_cards, "house": _tab_rules, "exit": _tab_exit, "blood": _tab_blood, "last": _tab_last, "poll": _tab_poll, "shots": _tab_shots, "long": _tab_long, "abroad": _tab_abroad, "naming": _tab_naming, "allstar": _tab_allstar, "tapes": _tab_tapes, "panel": _tab_panel, "plays": _tab_plays, "rumour": _tab_rumour, "tradition": _tab_tradition, "families": _tab_families, "race": _tab_race, "hindsight": _tab_hindsight, "building": _tab_building, "practice": _tab_practice,
    }.get(tab, _tab_deals)
    body = builder(session, st, team_id=team_id, player_id=player_id)
    head.update(body)
    return head


def _tab_deals(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    teams = _teams(session)
    uid = _uid(session)
    league = _league(session)
    reg = getattr(league, "draft_pick_registry", None) or {}

    def org_assets(tid: str) -> Dict[str, Any]:
        t = teams.get(tid)
        if t is None:
            return {"players": [], "picks": []}
        players = [_prow(session, p, t, loc) for p, loc in _org(t)]
        players.sort(key=lambda r: (-r["ovr"]))
        picks = []
        for pid, row in reg.items():
            if isinstance(row, dict) and not row.get("resolved") and str(row.get("current_owner_team_id")) == tid:
                picks.append({"id": pid, "year": row.get("year"), "round": row.get("round"),
                              "label": pick_label(session, row), "protection": row.get("protection"),
                              "conditions": row.get("conditions"), "original_team_id": row.get("original_team_id")})
        picks.sort(key=lambda r: (int(r["year"] or 0), int(r["round"] or 0)))
        return {"players": players[:70], "picks": picks[:28]}

    sel = [t for t in [uid] + [x for x in (team_id or "").split(",") if x] if t in teams][:6]
    assets = {tid: org_assets(tid) for tid in sel}
    terms = []
    for pid, term in (st.get("pick_terms") or {}).items():
        row = reg.get(pid) or {}
        terms.append(dict(term, pick_id=pid, status=row.get("protection_status") or term.get("resolved") or "pending",
                          owner=_abbr(teams.get(str(row.get("current_owner_team_id") or "")))))
    fc = []
    for e in st.get("fc_ledger") or []:
        fc.append(dict(e, owed_by_abbr=_abbr(teams.get(str(e.get("owed_by")))), owed_to_abbr=_abbr(teams.get(str(e.get("owed_to"))))))
    sched = [dict(r, assets_by_team=None) for r in st.get("scheduled") or []]
    return {
        "assets": assets,
        "selected_teams": sel,
        "pick_terms": list(reversed(terms))[:20],
        "fc_ledger": list(reversed(fc))[:20],
        "scheduled": list(reversed(sched))[:10],
        "triggers": [{"id": k, "label": v} for k, v in TRIGGERS.items()],
        "protections": ["top_3", "top_5", "top_10", "top_12", "top_15", "lottery"],
        "retention_log": list(reversed(st.get("retention_log") or []))[:10],
        "rules": _rules_panel(session),
    }


def _rules_panel(session: Any) -> List[Dict[str, Any]]:
    m, d = _md(session)
    dl = _deadline(session)
    try:
        from app.sim_engine.economy.cap_engine import max_retained_slots, max_retention_pct

        slots = max_retained_slots(_league(session))
        pct = max_retention_pct(_league(session))
    except Exception:
        slots, pct = 3, 50
    me = _teams(session).get(_uid(session))
    used = len(list(getattr(me, "retained_salary_records", None) or [])) if me is not None else 0
    return [
        {"rule": "Retained salary", "detail": f"Up to {pct:.0f}% per contract, at most {slots} retained deals on the books ({used} used), a contract retained at most twice, no re-acquiring within a year.", "status": "ok" if used < slots else "full"},
        {"rule": "Holiday freeze", "detail": "No trades Dec 19–27.", "status": "active" if (m == 12 and 19 <= d <= 27) else "ok"},
        {"rule": "Trade deadline", "detail": f"{dl.get('days_to_deadline')} day(s) to the deadline.", "status": "passed" if dl.get("freeze_active") else "ok"},
        {"rule": "Offer-sheet signings", "detail": "Can't be traded for a year after signing.", "status": "ok"},
        {"rule": "Multi-club deals", "detail": "Up to six clubs per call, and up to ten assets from each club; every club must accept its side.", "status": "ok"},
    ]


def _tab_negotiation(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    teams = _teams(session)
    uid = _uid(session)
    cur = _cur(session)
    patience = dict(getattr(session, "_gm_patience", None) or {})
    try:
        from services.trade_service import GM_PATIENCE_LIMIT
    except Exception:
        GM_PATIENCE_LIMIT = 4
    rels = []
    for tid, t in teams.items():
        if tid == uid:
            continue
        row = _relation(session, st, tid)
        lv = (st.get("leverage") or {}).get(tid)
        rels.append({
            "team_id": tid, "abbr": _abbr(t), "name": _tname(t), "gm": str(getattr(t, "gm_name", "") or ""),
            "score": row["score"], "tier": relation_tier(row["score"]), "price_mult": relation_mult(row["score"]),
            "deals": int(row.get("deals") or 0), "history": list(reversed(row.get("history") or []))[:4],
            "patience_used": int(patience.get(f"{cur}|{tid}", 0) or 0), "patience_limit": GM_PATIENCE_LIMIT,
            "leverage": lv if lv and int(lv.get("until") or 0) >= cur else None,
            "favors": int((st.get("favors") or {}).get(tid, 0) or 0),
            "direction": _direction(session, tid),
        })
    rels.sort(key=lambda r: -r["score"])
    me = teams.get(uid)
    mine = [_prow(session, p, me, loc) for p, loc in _org(me)] if me is not None else []
    mine = [r for r in mine if r["loc"] in ("NHL", "IR", "AHL")]
    mine.sort(key=lambda r: -r["ovr"])
    shopping = []
    for pid, s in (st.get("shopping") or {}).items():
        p, t, loc = _find(session, pid)
        if p is not None:
            shopping.append(dict(_prow(session, p, t, loc), mode=s.get("mode"), since=s.get("since")))
    auctions = []
    for pid, a in (st.get("auctions") or {}).items():
        auctions.append(dict(a, player_id=pid, days_left=max(0, int(a.get("closes_day") or 0) - cur)))
    rivals = []
    for pid, rv in (st.get("rivals") or {}).items():
        p, t, _ = _find(session, pid)
        rivals.append({"player_id": pid, "name": _name(p) if p is not None else pid, "team": _abbr(t),
                       "rivals": [_abbr(teams.get(x)) for x in rv.get("teams") or []], "days_left": int(rv.get("until") or 0) - cur})
    holds = []
    for pid, h in (st.get("holds") or {}).items():
        p, t, _ = _find(session, pid)
        holds.append({"player_id": pid, "name": _name(p) if p is not None else pid, "days_left": int(h.get("until") or 0) - cur})
    return {"relations": rels, "my_players": mine[:40], "shopping": shopping, "auctions": auctions,
            "rivals": rivals, "holds": holds}


def _tab_contracts(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    teams = _teams(session)
    uid = _uid(session)
    tid = team_id if team_id in teams else uid
    team = teams.get(tid)
    clause_rows = []
    for p, loc in _org(team) if team is not None else []:
        try:
            from app.sim_engine.trades.clause_consent import clause_profile

            cl = clause_profile(p)
        except Exception:
            cl = {"label": "None"}
        if str(cl.get("label") or "None") == "None":
            continue
        clause_rows.append(dict(_prow(session, p, team, loc), clause_detail=cl))
    clause_rows.sort(key=lambda r: (-r["cap"]))
    detail = ntc_detail(session, player_id) if player_id else (ntc_detail(session, clause_rows[0]["id"]) if clause_rows else None)
    perms = []
    for pid, perm in (st.get("permissions") or {}).items():
        p, t, _ = _find(session, pid)
        perms.append(dict(perm, player_id=pid, name=_name(p) if p is not None else pid, team=_abbr(t)))
    demands = []
    try:
        for pid, dem in (getattr(session, "trade_demands", None) or {}).items():
            if not isinstance(dem, dict) or str(dem.get("status") or "") != "open":
                continue
            p, t, _ = _find(session, pid)
            if p is None:
                continue
            demands.append(dict(_prow(session, p, t), agent=agent_destinations(session, p, t),
                                public=bool(((st.get("leaks") or {}).get(str(pid)) or {}).get("demand_public"))))
    except Exception:
        _log.debug("demands payload failed", exc_info=True)
    me = teams.get(uid)
    expiring_mine, expiring_cpu = [], []
    for t_id, t in teams.items():
        for p in list(getattr(t, "roster", None) or []):
            s = _expiring_status(p)
            if not s:
                continue
            row = dict(_prow(session, p, t, "NHL"), rights_round=rights_value_round(p, s == "RFA"))
            if s == "RFA":
                try:
                    from services.contract_economy import compute_market_value

                    row["qo_m"] = round(max(_cap_hit(p), float(compute_market_value(p, _league(session)) or 0) * 0.9), 2)
                except Exception:
                    row["qo_m"] = round(_cap_hit(p), 2)
            (expiring_mine if t_id == uid else expiring_cpu).append(row)
    expiring_cpu.sort(key=lambda r: -r["ovr"])
    loans = list(reversed(st.get("loans") or []))[:10]
    loanable = [_prow(session, p, me, loc) for p, loc in _org(me) if loc == "AHL" and not _is_nhl_contract(p)] if me is not None else []
    draftees = []
    for p, loc in _org(me) if me is not None else []:
        if loc != "Prospect":
            continue
        dleft = _unsigned_draftee_days_left(session, p)
        if dleft is not None and 0 <= dleft <= 760:
            draftees.append(dict(_prow(session, p, me, loc), days_to_deadline=dleft))
    ap = st.get("ahl_playoff") or {}
    paper_cands = [_prow(session, p, me, "NHL") for p in list(getattr(me, "roster", None) or []) if _waiver_exempt(p)] if me is not None else []
    return {
        "clause_team_id": tid,
        "clause_players": clause_rows,
        "ntc_detail": detail,
        "permissions": perms,
        "demands": demands,
        "expiring_mine": sorted(expiring_mine, key=lambda r: -r["ovr"]),
        "expiring_cpu": expiring_cpu[:30],
        "loans": loans,
        "loanable": loanable[:20],
        "draftees": sorted(draftees, key=lambda r: r["days_to_deadline"]),
        "ahl_playoff": {"eligible": len(ap.get("eligible") or []), "paper": ap.get("paper") or [], "season": ap.get("season")},
        "paper_candidates": paper_cands,
    }


def ntc_detail(session: Any, player_id: str) -> Optional[Dict[str, Any]]:
    """#28 — a player's clause, his no-trade (or approved) list and every club's waive odds."""
    p, team, _ = _find(session, player_id)
    if p is None or team is None:
        return None
    try:
        from app.sim_engine.trades.clause_consent import (
            _relationship_adjustment, _with_session, clause_profile, leaving_factors, waive_outlook,
        )

        cl = clause_profile(p)
    except Exception:
        return None
    c = _contract(p)
    teams = _teams(session)
    season = _season(session)
    listed = [str(x).upper() for x in (c.get("ntc_teams") or [])]
    # Clause lists are stored as team ids on many contracts and as abbreviations on others.
    # Normalise both to abbreviations, or the grid shows "must ask" for clubs he approved
    # (the summary said 20 approved while the grid showed 9).
    _id_to_ab = {str(tid): _abbr(t).upper() for tid, t in teams.items()}
    for _tid_k, _t in teams.items():
        _id_to_ab.setdefault(str(getattr(_t, "id", "") or ""), _abbr(_t).upper())
        _id_to_ab.setdefault(str(getattr(_t, "team_id", "") or ""), _abbr(_t).upper())
    def _to_ab(x: Any) -> str:
        k = str(x).strip()
        return _id_to_ab.get(k, k.upper())
    approved = [_to_ab(x) for x in (cl.get("approved_destinations") or c.get("approved_trade_teams") or [])]
    listed = [_to_ab(x) for x in listed]
    # Stored lists can hold each club twice (id and abbreviation) and his own club;
    # count real destinations once so the summary matches the grid.
    _own = _abbr(team).upper()
    approved = [a for a in dict.fromkeys(approved) if a and a != _own]
    listed = [a for a in dict.fromkeys(listed) if a and a != _own]
    if cl.get("mntc") and not listed and not approved:
        # Modified NTCs carry a yearly list; build this season's from his preferences.
        key = f"gm_ntc_list_{season}"
        if c.get(key):
            listed = list(c.get(key) or [])
        else:
            try:
                from services.trade_demand_engine import _rank_mntc_clubs

                clubs = [(tid, _abbr(t)) for tid, t in teams.items() if tid != _tid(team)]
                ranked = _rank_mntc_clubs(p, list(teams.values()), clubs, _rng("ntc", _pid(p), season))
                n = int(c.get("modified_no_trade_teams") or 0) or int(cl.get("mntc") or 0) or 10
                listed = [ab for _, ab in ranked[-n:]]
                c[key] = listed
            except Exception:
                listed = []
    try:
        ctx = _trade_ctx(session)
    except Exception:
        ctx = {}
    leak = ntc_leak_bonus(session, _pid(p))
    # Same sum the real ask uses: his mood here, reasons to leave, then each club.
    ctx = _with_session(session, ctx)
    rel_adj = leak + _relationship_adjustment(session, p, team)[0]
    leaving = leaving_factors(p, source_team=team, context=ctx)
    grid = []
    for tid, t in sorted(teams.items(), key=lambda kv: _abbr(kv[1])):
        if tid == _tid(team):
            continue
        ab = _abbr(t).upper()
        blocked = ab in listed
        ok_list = ab in approved
        chance = None
        pros: List[str] = []
        cons: List[str] = []
        try:
            r = waive_outlook(p, source_team=team, destination_team=t, context=ctx, rel_adj=rel_adj, leaving=leaving)
            chance = float(r["chance"])
            own = [f for f in r["factors"] if f not in leaving]
            pros = [f["text"] for f in own if f["delta"] > 0][:3]
            cons = [f["text"] for f in own if f["delta"] < 0][:3]
        except Exception:
            chance = None
        if not cl.get("nmc") and not cl.get("ntc") and not cl.get("mntc"):
            status = "open"
        elif ok_list:
            status = "approved"
        elif blocked:
            status = "blocked"
        else:
            status = "ask"
        grid.append({"team_id": tid, "abbr": _abbr(t), "name": _name_of_team(t), "pros": pros, "cons": cons, "status": status, "chance": None if chance is None else round(chance, 2),
                     "market": _market(t), "direction": _direction(session, tid), "conference": str(getattr(t, "conference", "") or "")})
    years = list(c.get("clause_by_year") or [])
    return {
        "player": _prow(session, p, team), "clause": cl, "listed": listed, "approved": approved, "grid": grid,
        "clause_by_year": years, "kicks_in": c.get("clause_kicks_in_year"),
        "leak_bonus": leak, "list_size": len(listed) or len(approved),
        "summary": _clause_summary_text(cl, listed, approved),
    }


def _name_of_team(t: Any) -> str:
    city, name = str(getattr(t, "city", "") or "").strip(), str(getattr(t, "name", "") or "").strip()
    return name if not city or name.startswith(city) else f"{city} {name}"


def _clause_summary_text(cl: Dict[str, Any], listed: List[str], approved: List[str]) -> str:
    if cl.get("nmc"):
        return "Full no-move: he must approve any trade, waiver or assignment."
    if cl.get("ntc") and not cl.get("mntc"):
        return "Full no-trade: he must approve every destination."
    if cl.get("mntc"):
        if approved:
            return f"Modified NTC: he'll accept a trade to {len(approved)} listed clubs without asking."
        return f"Modified NTC: {len(listed)} clubs he refuses; anywhere else is fair game."
    return "No clause."


def agent_destinations(session: Any, p: Any, team: Any) -> Dict[str, Any]:
    """#29 — where the agent steers a trade-demand player."""
    try:
        from app.sim_engine.trades.clause_consent import destination_chance

        ctx = _trade_ctx(session)
    except Exception:
        return {"preferred": [], "blocked": []}
    scored = []
    for tid, t in _teams(session).items():
        if tid == _tid(team):
            continue
        try:
            r = destination_chance(p, source_team=team, destination_team=t, context=ctx)
            ch = float(r.get("chance") if isinstance(r, dict) else r)
        except Exception:
            ch = 0.5
        if _direction(session, tid) == "contend" and _age(p) >= 27:
            ch += 0.1
        scored.append((ch, _abbr(t)))
    scored.sort(reverse=True)
    return {"preferred": [ab for _, ab in scored[:5]], "blocked": [ab for _, ab in scored[-4:]]}


def _tab_intel(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    teams = _teams(session)
    uid = _uid(session)
    ps = st.get("pro_scouting") or {}
    reports = list((ps.get("reports") or {}).values())
    reports.sort(key=lambda r: -int(r.get("day") or 0))
    focus = None
    if player_id:
        p, t, loc = _find(session, player_id)
        if p is not None:
            rep = (ps.get("reports") or {}).get(player_id)
            focus = {"player": _prow(session, p, t, loc), "medical": medical_report(session, p),
                     "room": locker_report(session, p), "report": rep,
                     "fog": None if rep else {"ovr_lo": round(_ovr(p)) - 4, "ovr_hi": round(_ovr(p)) + 3}}
    partner = team_id if team_id in teams and team_id != uid else ""
    return {
        "scouts": {"slots": PRO_SCOUT_SLOTS, "assignments": [dict(v, player_id=k) for k, v in (ps.get("assignments") or {}).items()],
                   "reports": reports[:12]},
        "focus": focus,
        "market_guide": market_guide(session),
        "cap_forecast": cap_forecast(session, uid, partner),
        "trade_tree": trade_tree(session),
        "board": buyers_sellers(session),
    }


def market_guide(session: Any) -> Dict[str, Any]:
    """#38 — what assets are going for right now, in trade-value points."""
    st = state(session)
    cache = st.get("_market_cache") or {}
    if int(cache.get("day") or -1) == _cur(session):
        return cache.get("data") or {}
    data: Dict[str, Any] = {"rows": []}
    try:
        from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value

        ctx = _trade_ctx(session)
        league = ctx.get("league")
        teams = _teams(session)
        reg = getattr(league, "draft_pick_registry", None) or {}
        me = teams.get(_uid(session))
        buckets: Dict[str, List[float]] = {"1st-round pick": [], "2nd-round pick": [], "3rd-round pick": []}
        years = sorted({int(r.get("year") or 0) for r in reg.values() if isinstance(r, dict) and not r.get("resolved")})
        y0 = years[0] if years else _season(session) + 1
        for pid, row in list(reg.items()):
            if not isinstance(row, dict) or row.get("resolved") or int(row.get("year") or 0) != y0:
                continue
            rnd = int(row.get("round") or 0)
            key = {1: "1st-round pick", 2: "2nd-round pick", 3: "3rd-round pick"}.get(rnd)
            if not key or len(buckets[key]) >= 10:
                continue
            owner = teams.get(str(row.get("current_owner_team_id")))
            try:
                v = evaluate_pick_asset_value(row, me, owner, league, context=ctx)
                buckets[key].append(float((v or {}).get("total") or 0))
            except Exception:
                continue
        players = []
        for tid, t in teams.items():
            for p, loc in _org(t):
                players.append((p, t, loc))
        # Groups by role on his own club, not fixed OVR bands: the rating scale moved
        # ("80+ OVR rental" now caught 90+ stars, so a rental read as 4.5 firsts while a
        # top-six forward capped at 86 read as half of one).
        role: Dict[int, Tuple[str, int]] = {}
        for tid, t in teams.items():
            nhl = [p for p, loc in _org(t) if loc == "NHL"]
            for b in ("F", "D", "G"):
                ranked = sorted([p for p in nhl if _bucket(p) == b], key=lambda p: -_ovr(p))
                for i, p in enumerate(ranked):
                    role[id(p)] = (b, i + 1)
        def _role(p):
            return role.get(id(p), ("", 99))
        prospect_pots = sorted((_pot(p) for p, t, loc in players if loc in ("AHL", "Prospect", "ECHL")), reverse=True)
        top_pot = prospect_pots[min(len(prospect_pots) - 1, 60)] if prospect_pots else 85
        groups = {
            "Top prospect": lambda p, loc: loc in ("AHL", "Prospect", "ECHL") and _pot(p) >= top_pot,
            "Rental: expiring top-six F / top-four D": lambda p, loc: loc == "NHL" and _years(p) <= 1 and (
                (_role(p)[0] == "F" and _role(p)[1] <= 6) or (_role(p)[0] == "D" and _role(p)[1] <= 4)),
            "Top-four D (signed)": lambda p, loc: loc == "NHL" and _years(p) > 1 and _role(p)[0] == "D" and _role(p)[1] <= 4,
            "Top-six F (signed)": lambda p, loc: loc == "NHL" and _years(p) > 1 and _role(p)[0] == "F" and _role(p)[1] <= 6,
            "Starting G": lambda p, loc: loc == "NHL" and _role(p) == ("G", 1),
            "Depth F (10th-12th)": lambda p, loc: loc == "NHL" and _role(p)[0] == "F" and 10 <= _role(p)[1] <= 12,
        }
        pbuck: Dict[str, List[float]] = {k: [] for k in groups}
        r = _rng("market", _cur(session))
        r.shuffle(players)
        for p, t, loc in players:
            for k, fn in groups.items():
                if len(pbuck[k]) >= 14:
                    continue
                try:
                    if fn(p, loc):
                        v = evaluate_player_asset_value(p, t, me, league, context=ctx)
                        pbuck[k].append(float((v or {}).get("total") or 0))
                except Exception:
                    continue
            if all(len(v) >= 14 for v in pbuck.values()):
                break
        allb = dict(buckets)
        allb.update(pbuck)
        def _median(xs):
            xs = sorted(xs)
            if not xs:
                return 0.0
            m = len(xs) // 2
            return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2

        ref = _median(allb["1st-round pick"])
        for k, vals in allb.items():
            if not vals:
                continue
            # Median, so one superstar rental doesn't make "a rental" worth 14 firsts.
            avg = max(0.0, _median(vals))
            data["rows"].append({"asset": k, "value": round(avg, 1), "low": round(max(0.0, min(vals)), 1), "high": round(max(vals), 1),
                                 "firsts": round(avg / ref, 2) if ref else None, "sample": len(vals)})
        data["rows"].sort(key=lambda r: -r["value"])
        data["rental_curve"] = [{"days": d, "premium": rental_premium(d)} for d in range(60, -1, -5)]
        data["draft_year"] = y0
    except Exception as e:  # noqa: BLE001
        _log.debug("market guide failed", exc_info=True)
        data["error"] = str(e)
    st["_market_cache"] = {"day": _cur(session), "data": data}
    return data


def cap_forecast(session: Any, tid: str, partner: str = "") -> Dict[str, Any]:
    """#39 — three seasons of committed cap, retained money and who needs a new deal."""
    teams = _teams(session)
    league = _league(session)
    season = _season(session)

    def one(team_id: str) -> Dict[str, Any]:
        t = teams.get(team_id)
        if t is None:
            return {}
        years = []
        for k in range(3):
            y = season + k
            committed = 0.0
            n = 0
            expiring = []
            for p in list(getattr(t, "roster", None) or []) + list(getattr(t, "injured_reserve", None) or []):
                if not _is_nhl_contract(p):
                    continue
                yr = _years(p)
                hits = list(_contract(p).get("season_cap_hits") or [])
                hit = float(hits[k]) if k < len(hits) and hits[k] else _cap_hit(p)
                if yr > k:
                    share = 1.0 - min(75.0, float(getattr(p, "retained_share_pct", 0) or 0)) / 100.0
                    committed += hit * share
                    n += 1
                elif yr == k:
                    s = _expiring_status(p) if k == 0 else ""
                    try:
                        from services.contract_economy import compute_market_value

                        ask = float(compute_market_value(p, league) or 0)
                    except Exception:
                        ask = _cap_hit(p)
                    expiring.append({"name": _name(p), "ovr": round(_ovr(p)), "age": _age(p) + k,
                                     "status": s or ("RFA" if _age(p) + k <= 26 else "UFA"), "ask_m": round(ask, 2)})
            retained = 0.0
            for rec in list(getattr(t, "retained_salary_records", None) or []):
                try:
                    if int(rec.get("seasons_remaining") or 1) > k:
                        retained += float(rec.get("cap_hit_m") or rec.get("amount_m") or 0)
                except (TypeError, ValueError, AttributeError):
                    continue
            cap = _cap_limit(t, league, y)
            if k == 0:
                # This season uses the official cap engine (buried money, LTIR, bonuses),
                # the same number the Trade Desk shows, so the two screens can't disagree.
                try:
                    from services.contract_economy import get_team_cap_snapshot_full

                    snap = get_team_cap_snapshot_full(t, league)
                    off_space = snap.get("capSpace", snap.get("usableCapSpace"))
                    off_cap = snap.get("upperLimit")
                    if off_space is not None:
                        if off_cap:
                            cap = float(off_cap)
                        committed = max(0.0, cap - float(off_space) - retained)
                except Exception:
                    pass
            rfa_cost = sum(e["ask_m"] for e in expiring if e["status"] == "RFA" and e["ovr"] >= 72)
            years.append({"season": f"{y}-{str(y + 1)[-2:]}", "cap": round(cap, 2), "committed": round(committed, 2),
                          "retained": round(retained, 2), "space": round(cap - committed - retained, 2), "contracts": n,
                          "expiring": sorted(expiring, key=lambda e: -e["ovr"])[:8],
                          "rfa_raises": round(rfa_cost, 2),
                          "space_after_rfas": round(cap - committed - retained - rfa_cost, 2)})
        return {"team_id": team_id, "abbr": _abbr(t), "years": years}

    out = {"mine": one(tid)}
    if partner:
        out["partner"] = one(partner)
    return out


def trade_tree(session: Any) -> Dict[str, Any]:
    """#40 — re-grade your past trades on what the players did after."""
    st = state(session)
    rows = []
    for t in reversed(st.get("trade_log") or []):
        gained = 0.0
        ins, outs = [], []
        for side, sink, sign in (("in", ins, 1), ("out", outs, -1)):
            for r in t.get(side) or []:
                p, team, _ = _find(session, r["id"])
                now_ovr = round(_ovr(p)) if p is not None else r["ovr"]
                s = _stats(session, r["id"])
                pts_since = (int(s.get("pts") or 0) - int(r.get("pts") or 0)) if int(s.get("gp") or 0) >= int(r.get("gp") or 0) else int(s.get("pts") or 0)
                delta = now_ovr - int(r["ovr"])
                gained += sign * (delta * 1.5 + pts_since * 0.3)
                sink.append({"name": r["name"], "ovr_then": r["ovr"], "ovr_now": now_ovr, "pts_since": pts_since,
                             "now_with": _abbr(team) if team is not None else "Retired/FA"})
        grade_score = float(t.get("value_delta") or 0) * 0.5 + gained
        grade = ("A" if grade_score >= 15 else "B" if grade_score >= 5 else "C" if grade_score >= -5 else "D" if grade_score >= -15 else "F")
        rows.append({"trade_id": t.get("trade_id"), "iso": t.get("iso"), "season": t.get("season"),
                     "partners": [_abbr(_teams(session).get(x)) for x in t.get("partners") or []],
                     "in": ins, "out": outs, "picks_in": t.get("picks_in"), "picks_out": t.get("picks_out"),
                     "grade_then": "Won" if float(t.get("value_delta") or 0) > 5 else "Lost" if float(t.get("value_delta") or 0) < -5 else "Even",
                     "grade_now": grade})
    league_rows = []
    try:
        from app.sim_engine.trades.trade_history import get_trade_history

        hist = get_trade_history(_league(session), limit=40) or []
        seen: Dict[str, int] = {}
        for h in hist:
            for mv in h.get("moved_players") or []:
                seen[str(mv.get("asset_id"))] = seen.get(str(mv.get("asset_id")), 0) + 1
        for h in hist[:20]:
            chains = [mv.get("player_name") for mv in h.get("moved_players") or [] if seen.get(str(mv.get("asset_id")), 0) > 1]
            league_rows.append({"headline": h.get("headline"), "season": h.get("season_year"), "user": bool(h.get("user_involved")),
                                "branches": chains})
    except Exception:
        _log.debug("league history failed", exc_info=True)
    return {"mine": rows[:15], "league": league_rows}


def buyers_sellers(session: Any) -> List[Dict[str, Any]]:
    """#41 — who's buying and who's selling, from standings, direction and cap room."""
    rows = _standing_rows(session)
    out = []
    league = _league(session)
    dl = _deadline(session)
    staged = []
    for tid, t in _teams(session).items():
        r = rows.get(tid) or {}
        gp = int(r.get("gp") or 0)
        pct = float(r.get("pct") or 0.5)
        if gp < 5:
            # Too early for the table: lean on the club's projection (expected points / roster quality).
            try:
                ep = float(getattr(t, "expected_points", 0) or 0)
            except (TypeError, ValueError):
                ep = 0.0
            if ep > 0:
                proj = max(0.3, min(0.75, ep / 164.0))
                pct = proj if gp == 0 else (pct * gp + proj * (5 - gp)) / 5.0
        staged.append((tid, t, r, gp, pct))
    # Score against the league average, not a flat .500: early-season projections are
    # compressed (every club 91-108 pts), which left 30 of 32 clubs "on the fence".
    mean_pct = sum(x[4] for x in staged) / max(1, len(staged))
    for tid, t, r, gp, pct in staged:
        d = _direction(session, tid)
        space = _cap_limit(t, league) - _team_payroll(t)
        l10 = r.get("last_10") or []
        hot = sum(1 for x in l10 if x == "W") - sum(1 for x in l10 if x == "L")
        score = (pct - mean_pct) * 6 + (0.8 if d == "contend" else -0.8 if d == "rebuild" else 0) + hot * 0.08
        label = "Buyer" if score >= 0.5 else "Seller" if score <= -0.5 else "On the fence"
        # The club profile keeps words beside the numbers ("window": "rebuild"); only the numbers are needs.
        raw_needs = getattr(t, "needs", None)
        needs = {k: float(v) for k, v in raw_needs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} if isinstance(raw_needs, dict) else {}
        need = max(needs.items(), key=lambda kv: kv[1])[0] if needs and max(needs.values()) > 0.2 else ""
        out.append({"team_id": tid, "abbr": _abbr(t), "label": label, "score": round(score, 2), "pct": round(pct, 3), "projected": gp < 5,
                    "points": r.get("points"), "in_playoffs": r.get("in_playoffs"), "direction": d,
                    "cap_space": round(space, 2), "need": need.replace("_", " "), "hot": hot})
    out.sort(key=lambda r: -r["score"])
    for row in out:
        row["deadline_days"] = dl.get("days_to_deadline")
    return out


def _fan_pct(team: Any) -> int:
    if team is None:
        return 50
    v = float(getattr(team, "_fan_confidence", 0.5) or 0.5)
    return int(round(v if v > 1.5 else v * 100))


def _tab_coaches(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.coaching_staff import payload

    return payload(session)


def _tab_building(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.club_building import payload

    return payload(session)


def _act_building(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.club_building import act

    return act(session, body)


def _tab_agents(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.agent_desk import payload

    return {"agents_desk": payload(session)}


def _act_agents(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.agent_desk import act

    return act(session, body)


def _act_road(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.other_road import act

    return act(session, body)


def _tab_hindsight(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.hindsight import payload

    return {"hindsight": payload(session)}


def _tab_race(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.college_race import payload

    return {"race": payload(session)}


def _act_race(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.college_race import act

    return act(session, body)


def _tab_medical(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.medical_room import payload

    return {"medical": payload(session)}


def _tab_families(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.families import payload

    return {"families": payload(session)}


def _tab_after(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.after_hockey import payload

    return {"after": payload(session)}


def _act_after(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.after_hockey import act

    return act(session, body)


def _tab_room(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.the_room import payload

    return {"room": payload(session)}


def _act_room(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.the_room import act

    return act(session, body)


def _tab_tradition(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.traditions import payload

    return {"tradition": payload(session)}


def _act_tradition(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.traditions import act

    return act(session, body)


def _tab_rumour(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.draft_rumours import payload

    return {"rumour": payload(session)}


def _act_rumour(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.draft_rumours import act

    return act(session, body)


def _tab_plays(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.own_plays import payload

    return {"book": payload(session)}


def _act_plays(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.own_plays import act

    return act(session, body)


def _tab_panel(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.tv_panel import payload

    return {"panel": payload(session)}


def _act_panel(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.tv_panel import act

    return act(session, body)


def _tab_allstar(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.allstar import payload

    return {"allstar": payload(session)}


def _act_allstar(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.allstar import act

    return act(session, body)


def _tab_naming(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.naming_rights import payload

    return {"naming": payload(session)}


def _act_naming(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.naming_rights import act

    return act(session, body)


def _tab_ebug(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.emergency_goalie import payload

    return {"ebug": payload(session)}


def _act_ebug(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.emergency_goalie import act

    return act(session, body)


def _tab_book(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.the_book import payload

    return {"book": payload(session)}


def _act_book(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.the_book import act

    return act(session, body)


def _tab_rookies(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.rookie_tournament import payload

    return {"rookies": payload(session)}


def _act_rookies(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.rookie_tournament import act

    return act(session, body)


def _tab_sale(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.club_sale import payload

    return {"sale": payload(session)}


def _act_sale(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.club_sale import act

    return act(session, body)


def _tab_cards(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.hockey_cards import payload

    return {"cards": payload(session)}


def _act_cards(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.hockey_cards import act

    return act(session, body)


def _tab_rules(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.house_rules import payload

    return {"house": payload(session)}


def _act_rules(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.house_rules import act

    return act(session, body)


def _tab_abroad(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.games_abroad import payload

    return {"abroad": payload(session)}


def _act_abroad(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.games_abroad import act

    return act(session, body)


def _tab_long(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.long_view import payload

    return {"long": payload(session)}


def _act_long(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.long_view import act

    return act(session, body)


def _tab_shots(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.shootout_list import payload

    return {"shots": payload(session)}


def _act_shots(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.shootout_list import act

    return act(session, body)


def _tab_poll(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.player_poll import payload

    return {"poll": payload(session)}


def _act_poll(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.player_poll import act

    return act(session, body)


def _tab_last(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.last_dance import payload

    return {"last": payload(session)}


def _act_last(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.last_dance import act

    return act(session, body)


def _tab_blood(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.bad_blood import payload

    return {"blood": payload(session)}


def _act_blood(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.bad_blood import act

    return act(session, body)


def _tab_exit(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.exit_meetings import payload

    return {"exit": payload(session)}


def _act_exit(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.exit_meetings import act

    return act(session, body)


def _tab_today(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.office_today import payload

    return {"today": payload(session)}


def _tab_tapes(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.goal_tapes import payload

    return {"tapes": payload(session)}


def _act_tapes(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.goal_tapes import act

    return act(session, body)


def _tab_rival(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.rival_gm import payload

    return {"rival": payload(session)}


def _act_rival(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.rival_gm import act

    return act(session, body)


def _tab_school(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.hockey_schools import payload

    return {"school": payload(session)}


def _act_school(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.hockey_schools import act

    return act(session, body)


def _tab_dream(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.dream_cup import payload

    return {"dream": payload(session)}


def _act_dream(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.dream_cup import act

    return act(session, body)


def _tab_number(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.moneyball import payload

    return {"number": payload(session)}


def _act_number(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.moneyball import act

    return act(session, body)


def _tab_box(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.box_office import payload

    return {"box": payload(session)}


def _act_box(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.box_office import act

    return act(session, body)


def _tab_machine(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.season_machine import payload

    return {"machine": payload(session, team_id)}


def _act_machine(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.season_machine import act

    return act(session, body)


def _act_medical(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.medical_room import act

    return act(session, body)


def _tab_people(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.front_office import payload

    return {"people_desk": payload(session)}


def _act_people(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.front_office import act

    return act(session, body)


def _tab_country(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.national_team import payload

    return {"country": payload(session)}


def _act_country(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.national_team import act

    return act(session, body)


def _tab_job(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.gm_career import payload

    return payload(session)


def _act_job(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.gm_career import act

    return act(session, body)


def _tab_practice(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    from services.practice_plan import payload

    return payload(session)


def _act_practice(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.practice_plan import act

    return act(session, body)


def _act_coaching(session: Any, st: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    from services.coaching_staff import act

    return act(session, body)


def _tab_org(session: Any, st: Dict[str, Any], *, team_id: str = "", player_id: str = "") -> Dict[str, Any]:
    teams = _teams(session)
    uid = _uid(session)
    me = teams.get(uid)
    owner = getattr(me, "ownership", None)
    coach = getattr(me, "coach", None)
    dl = _deadline(session)
    fr = st.get("frenzy") or {}
    budget = owner_budget(session, me) if me is not None else 0
    payroll = payroll_dollars(session, me) if me is not None else 0
    ex = st.get("expansion") or {}
    roster = [_prow(session, p, me, loc) for p, loc in _org(me) if loc in ("NHL", "IR")] if me is not None else []
    exempt = [r["id"] for r in roster if (r["age"] <= 21)]
    revenge = []
    for pid, a in (st.get("acquired") or {}).items():
        if a.get("left_to"):
            p, t, _ = _find(session, pid)
            if p is not None and t is not None and _tid(t) != uid:
                revenge.append({"player_id": pid, "name": _name(p), "team": _abbr(t), "ovr": round(_ovr(p))})
    return {
        "owner": {
            "budget_m": budget, "payroll_m": payroll, "cap_m": _cap_limit(me, _league(session)) if me is not None else 0,
            "meddling": round(float(getattr(owner, "meddling", 0.3) or 0.3), 2),
            "ambition": round(float(getattr(owner, "ambition", 0.5) or 0.5), 2),
            "willingness": round(float(getattr(owner, "budget_willingness", 0.5) or 0.5), 2),
            "approval_active": _owner_approved(st, _cur(session)),
            "needs_approval": float(getattr(owner, "meddling", 0.3) or 0.3) >= 0.4,
            "asks": list(reversed((st.get("owner") or {}).get("asks") or []))[:5],
            "market": _market(me) if me is not None else "",
        },
        "coach": {
            "name": str(getattr(coach, "name", "") or ""), "gm_trust": round(float(getattr(coach, "gm_trust", 0.5) or 0.5) * 100),
            "requests": coach_requests(session), "history": list(reversed((st.get("coach") or {}).get("history") or []))[:6],
        },
        "frenzy": {"active": _days_left(dl) == 0, "hour": fr.get("hour", 9) if int(fr.get("day") or -1) == _cur(session) else 9,
                   "calls": list(reversed(fr.get("calls") or []))[:10] if int(fr.get("day") or -1) == _cur(session) else []},
        "rental_curve": [{"days": d, "premium": rental_premium(d)} for d in range(60, -1, -5)],
        "rental_now": rental_premium(_days_left(dl)),
        "fan_confidence": _fan_pct(me),
        "expansion": {"protected": ex.get("protected") or [], "side_deals": ex.get("side_deals") or [], "roster": roster, "exempt": exempt},
        "revenge": revenge[:10],
        "trade_reactions": (st.get("last_trade_report") or {}).get("reactions") or [],
    }


# ================================================== trade talk (before you propose)
# GM-to-GM conversation in the Trade Hub. Three moves per club per 14-day window.
# Effects flow through package_mults like every other GM Office lever:
#   boosts[pid]  -> how much more (or less) they value one of YOUR players
#   out_adj      -> what they charge for THEIR players (negative = cheaper)
#   showcase     -> "play him more first": checked against his real line later
TALK_WINDOW_DAYS = 14
TALK_MOVES = 3
TALK_TACTICS = (
    ("feel_out", "Ask what they need", "Find out what they're shopping for and who they'd move.", ""),
    ("sell_player", "Sell one of your players", "Pitch his numbers and his fit. Done well, they'll pay more for him.", "mine"),
    ("ask_about", "Ask about one of their players", "How available is he, and what would it take?", "theirs"),
    ("market_buzz", "Talk up the market", "Tell them other clubs are calling about your player. Works if it's believable.", "mine"),
    ("rapport", "Hockey talk", "No business. Builds the relationship.", ""),
    ("cap_squeeze", "Point at their cap", "If they're tight to the cap, their salary is worth less to them.", ""),
)
_TALK_HELLO = (
    "{gm} picks up on the second ring. \"What've you got?\"",
    "\"Always got time for you,\" {gm} says. \"Mostly.\"",
    "{gm}: \"Make it quick, I've got the coach in my office.\"",
)


def _talk(session: Any, st: Dict[str, Any], tid: str) -> Dict[str, Any]:
    talks = st.setdefault("talks", {})
    cur = _cur(session)
    row = talks.get(tid)
    if not isinstance(row, dict) or cur - int(row.get("start", -999) or -999) >= TALK_WINDOW_DAYS:
        keep_show = {k: v for k, v in ((row or {}).get("showcase") or {}).items() if not v.get("result")} if isinstance(row, dict) else {}
        row = {"start": cur, "moves": 0, "used": [], "log": [], "boosts": dict((row or {}).get("boosts") or {}) if isinstance(row, dict) else {},
               "out_adj": 0.0, "showcase": keep_show, "revealed": {}}
        talks[tid] = row
    return row


def _talk_gm(session: Any, team: Any) -> str:
    try:
        from services.espionage import gm_name
        return gm_name(session, team)
    except Exception:
        return str(getattr(team, "gm_name", "") or "Their GM")


def _talk_line(row: Dict[str, Any], who: str, text: str, session: Any) -> None:
    row.setdefault("log", []).append({"who": who, "text": text, "iso": _iso(session)})
    row["log"] = row["log"][-30:]


def _season_line(session: Any, pid: str) -> Dict[str, Any]:
    try:
        from services.franchise_sim import _compact_season_stats_for_player
        return dict(_compact_season_stats_for_player(session, pid) or {})
    except Exception:
        return {}


def _production_edge(session: Any, p: Any) -> Tuple[float, str]:
    """Points over an 82-game pace vs what his rating says he should score, plus a short fact."""
    pid = _pid(p)
    line = _season_line(session, pid)
    gp = int(line.get("gp") or 0)
    if _pos(p) == "G":
        sv = float(line.get("sv_pct") or line.get("save_pct") or 0.0)
        if gp < 5 or sv <= 0:
            return 0.0, "barely played"
        edge = (sv - 0.905) * 1000.0  # +10 per .010 above .905
        return edge, f"{gp} GP, {sv:.3f} save %"
    if gp < 8:
        return 0.0, f"only {gp} games this year"
    pts = int(line.get("pts") or 0)
    try:
        from app.sim_engine.progression.development import expected_season_points_for_player
        exp = float(expected_season_points_for_player(p, gp) or 0.0)
    except Exception:
        exp = gp * 0.45
    edge = (pts - exp) / max(1, gp) * 82.0
    return edge, f"{pts} points in {gp} games"


def _partner_needs(session: Any, team: Any) -> List[str]:
    try:
        from services.trade_finder import _need_groups, NEED_LABELS
        from services.trade_service import _ensure_trade_infrastructure
        ctx = _ensure_trade_infrastructure(session)
        return [NEED_LABELS.get(g, g) for g in sorted(_need_groups(team, _league(session), ctx))]
    except Exception:
        return []


def _talk_value(session: Any, p: Any, source: Any, acquiring: Any) -> float:
    try:
        from services.trade_finder import _value_player
        from services.trade_service import _ensure_trade_infrastructure
        ctx = _ensure_trade_infrastructure(session)
        return float(_value_player(p, source, acquiring, _league(session), ctx) or 0.0)
    except Exception:
        return 0.0


def _resolve_showcases(session: Any, st: Dict[str, Any], tid: str, row: Dict[str, Any], gm: str) -> None:
    cur = _cur(session)
    for pid, sc in list((row.get("showcase") or {}).items()):
        if sc.get("result"):
            continue
        line = _season_line(session, pid)
        gp_now, pts_now = int(line.get("gp") or 0), int(line.get("pts") or 0)
        played = gp_now - int(sc.get("base_gp") or 0)
        got = pts_now - int(sc.get("base_pts") or 0)
        sc["played"], sc["got"] = played, got
        if played >= int(sc.get("games") or 5):
            p, _, _ = _find(session, pid)
            nm = _name(p) if p is not None else "He"
            if got >= int(sc.get("points") or 2):
                row.setdefault("boosts", {})[pid] = round(float(row["boosts"].get(pid, 0.0)) + 0.08, 3)
                sc["result"] = "passed"
                _talk_line(row, "gm", f"{gm}: \"Okay, I watched. {nm} had {got} in {played}. I'm in at a better number.\"", session)
                _adjust_relation(session, st, tid, 2, "showcase delivered")
            else:
                row.setdefault("boosts", {})[pid] = round(float(row["boosts"].get(pid, 0.0)) - 0.04, 3)
                sc["result"] = "failed"
                _talk_line(row, "gm", f"{gm}: \"I gave it {played} games. {got} points. That's not the guy you sold me.\"", session)
            _bump(st)
        elif cur > int(sc.get("deadline") or cur + 1):
            sc["result"] = "expired"
            _talk_line(row, "note", "The showcase window closed before he played enough games.", session)


def trade_talk_payload(session: Any, team_id: str) -> Dict[str, Any]:
    st = state(session)
    tid = str(team_id)
    team = _teams(session).get(tid)
    if team is None or tid == _uid(session):
        return {"ok": False, "reason": "Pick a trade partner first."}
    row = _talk(session, st, tid)
    gm = _talk_gm(session, team)
    _resolve_showcases(session, st, tid, row, gm)
    rel = _relation(session, st, tid)
    used = set(row.get("used") or [])
    left = max(0, TALK_MOVES - int(row.get("moves") or 0))
    tactics = []
    for tac, label, hint, pick in TALK_TACTICS:
        lock = ""
        if left <= 0:
            lock = f"No moves left with {gm} this window."
        elif tac in ("feel_out", "rapport", "cap_squeeze") and tac in used:
            lock = "Already done this window."
        tactics.append({"id": tac, "label": label, "hint": hint, "pick": pick, "locked": lock})
    effects = []
    for pid, pct in (row.get("boosts") or {}).items():
        if abs(float(pct)) >= 0.005:
            p, _, _ = _find(session, pid)
            effects.append({"kind": "boost", "player_id": pid, "text": f"They value {_name(p) if p is not None else 'him'} {'+' if pct > 0 else '−'}{abs(pct) * 100:.0f}%", "good": pct > 0})
    if abs(float(row.get("out_adj") or 0.0)) >= 0.005:
        oa = float(row["out_adj"])
        effects.append({"kind": "price", "text": f"Their asking prices {'−' if oa < 0 else '+'}{abs(oa) * 100:.0f}%", "good": oa < 0})
    shows = []
    for pid, sc in (row.get("showcase") or {}).items():
        p, _, _ = _find(session, pid)
        shows.append({"player_id": pid, "name": _name(p) if p is not None else "", "games": sc.get("games"), "points": sc.get("points"),
                      "played": sc.get("played", 0), "got": sc.get("got", 0), "result": sc.get("result") or "", "deadline_iso": sc.get("deadline_iso", "")})
    return {
        "ok": True, "team_id": tid, "team": _abbr(team), "gm": gm,
        "relation": {"score": rel["score"], "tier": relation_tier(rel["score"])},
        "moves_left": left, "moves_max": TALK_MOVES, "window_days": TALK_WINDOW_DAYS,
        "tactics": tactics, "log": list(row.get("log") or []), "effects": effects, "showcases": shows,
        "revealed": dict(row.get("revealed") or {}),
    }


def trade_talk_action(session: Any, team_id: str, tactic: str, player_id: str = "") -> Dict[str, Any]:
    st = state(session)
    tid = str(team_id)
    teams = _teams(session)
    team = teams.get(tid)
    me = teams.get(_uid(session))
    if team is None or me is None or tid == _uid(session):
        raise ValueError("Pick a trade partner first.")
    row = _talk(session, st, tid)
    gm = _talk_gm(session, team)
    if int(row.get("moves") or 0) >= TALK_MOVES:
        raise ValueError(f"You've used your moves with {gm} for now. Try again in a couple of weeks.")
    tactic = str(tactic or "")
    if tactic not in {t[0] for t in TALK_TACTICS}:
        raise ValueError("Unknown approach.")
    if tactic in ("feel_out", "rapport", "cap_squeeze") and tactic in (row.get("used") or []):
        raise ValueError("You already tried that this window.")
    rel = _relation(session, st, tid)
    rscore = float(rel["score"])
    r = _rng("talk", getattr(session, "save_seed", ""), tid, tactic, player_id, _cur(session), int(row.get("moves") or 0))
    if not row.get("log"):
        _talk_line(row, "gm", r.choice(_TALK_HELLO).format(gm=gm), session)
    direction = _direction(session, tid)

    if tactic == "feel_out":
        needs = _partner_needs(session, team)
        org = [(p, lvl) for p, lvl in _org(team) if lvl == "NHL"]
        vals = sorted(((p, _talk_value(session, p, team, me)) for p, _ in org), key=lambda x: -x[1])
        core = {_pid(p) for p, _ in vals[:4]}
        _grp = {"C": "centre", "LW": "winger", "RW": "winger", "W": "winger", "D": "defence", "G": "goalie"}
        # Never offer a player at a position he just said they're short at.
        pool = [(p, v) for p, v in vals if _pid(p) not in core and _grp.get(_pos(p), "") not in needs]
        if direction == "rebuild":
            movable = [p for p, v in pool if _age(p) >= 28 or _years(p) <= 1][:3]
        else:
            movable = [p for p, v in pool[max(0, len(pool) // 3):]][:3]
        _talk_line(row, "you", "What are you looking for these days?", session)
        need_txt = ", ".join(needs) if needs else "nothing in particular"
        mood = {"rebuild": "We're building for later. Picks and kids get my attention.",
                "contend": "We're going for it. I want help now, not in three years.",
                "middle": "Honestly? We could go either way. Value is value."}.get(direction, "Value is value.")
        _talk_line(row, "gm", f"{gm}: \"{mood} We're thin at {need_txt}.\"", session)
        if movable:
            _talk_line(row, "gm", f"{gm}: \"If you asked about {', '.join(_name(p) for p in movable)}, I wouldn't hang up.\"", session)
        row["revealed"] = {"needs": needs, "direction": direction, "movable": [{"id": _pid(p), "name": _name(p), "pos": _pos(p), "ovr": round(_ovr(p))} for p in movable]}
        _adjust_relation(session, st, tid, 1, "feel-out call")

    elif tactic == "sell_player":
        p, ptm, _ = _find(session, str(player_id))
        if p is None or ptm is None or _tid(ptm) != _uid(session):
            raise ValueError("Pick one of your players to pitch.")
        edge, fact = _production_edge(session, p)
        needs = _partner_needs(session, team)
        pos_need = {"C": "centre", "LW": "winger", "RW": "winger", "W": "winger", "D": "defence", "G": "goalie"}.get(_pos(p), "")
        fits = pos_need in needs
        score = edge * 0.9 + (12 if fits else 0) + (rscore - 50) * 0.25 + r.uniform(-8, 8)
        nm = _name(p)
        _talk_line(row, "you", f"Have you been watching {nm}? {fact[0].upper() + fact[1:]}." + (f" And you need a {pos_need}." if fits else ""), session)
        if score >= 14:
            pct = round(min(0.10, 0.05 + score / 400.0), 3)
            row.setdefault("boosts", {})[_pid(p)] = round(float(row["boosts"].get(_pid(p), 0.0)) + pct, 3)
            _talk_line(row, "gm", f"{gm}: \"Yeah, our scouts like him. {'He fills a hole for us. ' if fits else ''}I'd pay for that.\"", session)
        elif score >= -4 and _pid(p) not in (row.get("showcase") or {}):
            line = _season_line(session, _pid(p))
            games = 5
            if _pos(p) == "G":
                need_pts = 0
                ask = f"Start him {games} more times and keep it clean."
            else:
                try:
                    from app.sim_engine.progression.development import expected_season_points_for_player
                    exp5 = float(expected_season_points_for_player(p, games) or 2.0)
                except Exception:
                    exp5 = 2.0
                need_pts = max(2, int(round(exp5 * 1.1)))
                ask = f"Give him real minutes the next {games} games. {need_pts} points and we'll talk real money."
            row.setdefault("showcase", {})[_pid(p)] = {
                "base_gp": int(line.get("gp") or 0), "base_pts": int(line.get("pts") or 0), "games": games, "points": need_pts,
                "deadline": _cur(session) + 21, "deadline_iso": "", "result": "",
            }
            row["boosts"][_pid(p)] = round(float(row["boosts"].get(_pid(p), 0.0)) + 0.02, 3)
            _talk_line(row, "gm", f"{gm}: \"Maybe. I want to see more first. {ask}\"", session)
            _talk_line(row, "note", f"Showcase set: {nm}, {games} games" + (f", {need_pts}+ points" if need_pts else "") + ". Put him high in your lineup.", session)
        else:
            _talk_line(row, "gm", f"{gm}: \"I've seen the tape. {fact[0].upper() + fact[1:]} isn't what you're describing.\"", session)
            _adjust_relation(session, st, tid, -2, "oversold a player")
        row["used"] = list(row.get("used") or []) + [f"sell:{_pid(p)}"]

    elif tactic == "ask_about":
        p, ptm, _ = _find(session, str(player_id))
        if p is None or ptm is None or _tid(ptm) != tid:
            raise ValueError(f"Pick one of {_abbr(team)}'s players.")
        org = [(q, lvl) for q, lvl in _org(team) if lvl == "NHL"]
        vals = sorted(((q, _talk_value(session, q, team, me)) for q, _ in org), key=lambda x: -x[1])
        rank = next((i for i, (q, _) in enumerate(vals) if _pid(q) == _pid(p)), 99)
        v = _talk_value(session, p, team, me)
        nm = _name(p)
        # Price in words, from what he's worth to them (trade-value scale: a late 1st is
        # about 60, a solid top-four D about 80, stars run into the hundreds).
        if v >= 400:
            want = "a star coming back, plus a first"
        elif v >= 150:
            want = "a top young player and a first-round pick"
        elif v >= 60:
            want = "a first-round pick and a good prospect"
        elif v >= 25:
            want = "a first-round pick or a top prospect"
        elif v >= 8:
            want = "a mid-round pick or a decent prospect"
        else:
            want = "a late pick"
        _talk_line(row, "you", f"What would it take for {nm}?", session)
        if (rank < 3 or v >= 400) and not (direction == "rebuild" and _age(p) >= 28):
            _talk_line(row, "gm", f"{gm}: \"{nm}? He's not on the market. You'd have to overwhelm me: {want}, minimum.\"", session)
        elif direction == "rebuild" and (_age(p) >= 27 or _years(p) <= 1):
            row["out_adj"] = round(float(row.get("out_adj") or 0.0) - 0.03, 3)
            _talk_line(row, "gm", f"{gm}: \"I'll be honest, I'd move {nm} for the right futures. Think {want}, and I'd bend a little.\"", session)
        else:
            _talk_line(row, "gm", f"{gm}: \"I'm listening on {nm}. Think {want}, give or take.\"", session)
        row["used"] = list(row.get("used") or []) + [f"ask:{_pid(p)}"]

    elif tactic == "market_buzz":
        p, ptm, _ = _find(session, str(player_id))
        if p is None or ptm is None or _tid(ptm) != _uid(session):
            raise ValueError("Pick the player other clubs are 'calling' about.")
        nm = _name(p)
        rivals = len(((st.get("rivals") or {}).get(_pid(p)) or {}).get("teams") or [])
        edge, _f = _production_edge(session, p)
        believe = 0.35 + 0.15 * min(2, rivals) + max(-0.15, min(0.2, edge / 60.0)) + (rscore - 50) / 200.0
        _talk_line(row, "you", f"Just so you know, I've had three calls on {nm} this week.", session)
        if r.random() < believe:
            row.setdefault("boosts", {})[_pid(p)] = round(float(row["boosts"].get(_pid(p), 0.0)) + 0.04, 3)
            _talk_line(row, "gm", f"{gm}: \"...Who's calling? Never mind. Don't do anything before you talk to me.\"", session)
        else:
            row["out_adj"] = round(float(row.get("out_adj") or 0.0) + 0.03, 3)
            _adjust_relation(session, st, tid, -5, "called a bluff")
            _talk_line(row, "gm", f"{gm}: \"Three calls. Sure. Nobody's calling about {nm}, and we both know it.\"", session)
        row["used"] = list(row.get("used") or []) + [f"buzz:{_pid(p)}"]

    elif tactic == "rapport":
        topics = ("last night's game", "the officiating lately", "his kid's minor hockey team", "the draft class", "an old teammate you both know")
        t = r.choice(topics)
        gain = r.randint(2, 5)
        _talk_line(row, "you", f"No business today. Did you catch {t}?", session)
        _talk_line(row, "gm", f"{gm} laughs. \"Don't get me started.\" Twenty minutes later you're still talking.", session)
        _adjust_relation(session, st, tid, gain, "hockey talk")
        row["used"] = list(row.get("used") or []) + ["rapport"]

    elif tactic == "cap_squeeze":
        cap = _cap_limit(team, _league(session))
        space = cap - _team_payroll(team)
        _talk_line(row, "you", "How's the cap treating you?", session)
        if space < 2.5:
            row["out_adj"] = round(float(row.get("out_adj") or 0.0) - 0.04, 3)
            _talk_line(row, "gm", f"{gm} sighs. \"You know exactly how it's treating me. ${max(0.0, space):.1f}M of room. Take some salary and we can talk.\"", session)
        else:
            _adjust_relation(session, st, tid, -1, "cap jab")
            _talk_line(row, "gm", f"{gm}: \"We've got ${space:.1f}M of room, thanks for asking. Nice try.\"", session)
        row["used"] = list(row.get("used") or []) + ["cap_squeeze"]

    row["moves"] = int(row.get("moves") or 0) + 1
    _bump(st)
    return {"ok": True, "talk": trade_talk_payload(session, tid)}
