"""CHL age rule: who may stay in major junior, and where the rest go.

Real CHL rule: a player may play while he is 20 or younger as of Dec 31 of the
season, and a club may dress at most three 20-year-old overagers. Anyone older
(and any fourth overager) has to move on:

  * NHL-signed prospect (ELC)      -> his club's AHL affiliate (ECHL if the AHL is full)
  * NHL-drafted, unsigned           -> CPU: ELC if he projects (potential 72+), else an
                                       AHL/ECHL deal with the affiliate. Your club: an
                                       AHL/ECHL deal, plus an alert so you can decide.
  * Undrafted, good enough          -> an AHL or ECHL contract with an organization that
                                       needs bodies (feeds the ECHL)
  * Undrafted, middling             -> Europe (overseas pool; the European sync places him)
  * Undrafted, not a pro            -> out of hockey (U Sports / done)

Runs once per season (after ages re-sync to Sept 15); safe to call daily.
"""
from __future__ import annotations

import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

import logging as _logging_swallow

_swallowed_log = _logging_swallow.getLogger(__name__)

MAX_AGE_DEC31 = 20
MAX_OVERAGERS = 3
# The AHL is the first stop after junior. It stays open for drafted prospects
# past a normal 23-man lineup; only a packed affiliate pushes a lesser player to the ECHL.
AHL_ROOMY = 28
AHL_FULL = 36
ECHL_TARGET = 21


def _rng(*parts: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(str(p) for p in parts).encode()) & 0xFFFFFFFF)


def _ovr(p: Any) -> float:
    from services.lineup_integrity import player_ovr

    return float(player_ovr(p))


def _pot(p: Any) -> float:
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        return float(read_player_potential99(p) or _ovr(p))
    except Exception:
        return _ovr(p)


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or getattr(p, "name", "") or "Player")


def _age_dec31(p: Any, season_year: int) -> int:
    """Age on Dec 31 of the season's first year."""
    try:
        from services.franchise_sim import _player_birth_ymd

        ymd = _player_birth_ymd(p)
    except Exception:
        ymd = None
    if ymd and ymd[0] > 1900:
        return int(season_year) - int(ymd[0])
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _is_chl(code: Any) -> bool:
    c = str(code or "").upper()
    return c.startswith("CHL") or c in ("OHL", "WHL", "QMJHL")


def _signed_nhl(p: Any) -> bool:
    try:
        from services.contract_economy import has_true_elc_contract

        if has_true_elc_contract(p):
            return True
    except Exception:
        pass
    c = getattr(p, "contract", None)
    if isinstance(c, dict):
        t = str(c.get("type") or c.get("contract_type") or "").upper()
        return t in ("ELC", "ENTRY_LEVEL", "STANDARD", "NHL") and float(c.get("aav_m") or c.get("cap_hit_m") or 0) > 0.3
    return str(getattr(p, "organizational_status", "") or "").lower() == "signed"


def _owner_index(league: Any) -> Dict[int, Any]:
    out: Dict[int, Any] = {}
    for t in list(getattr(league, "teams", None) or []):
        for attr in ("prospect_pool", "roster", "ahl_roster", "echl_roster"):
            for p in list(getattr(t, attr, None) or []):
                out[id(p)] = t
        for e in list(getattr(t, "rfa_rights", None) or []):
            ref = e.get("player_ref") if isinstance(e, dict) else None
            if ref is not None:
                out[id(ref)] = t
    return out


def _sign_minor(p: Any, team: Any, league: Any, sy: int, level: str, years: int = 1) -> bool:
    try:
        from services.contract_economy import sign_minor_or_tryout_contract

        res = sign_minor_or_tryout_contract(p, team, league, sy, {"contract_category": level, "years": years})
        if not res.get("ok"):
            return False
        try:
            from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _team_label

            _set_assignment(p, org_nhl_team_id=str(getattr(team, "team_id", "") or ""), level=level, club=_team_label(team))
        except Exception:
            pass
        return True
    except Exception:
        _swallowed_log.debug("minor signing failed", exc_info=True)
        return False


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _living(team: Any, attr: str) -> List[Any]:
    return [p for p in list(getattr(team, attr, None) or []) if not getattr(p, "retired", False)]


def _demote_to_echl(team: Any, player: Any) -> None:
    """A lesser AHLer steps down so a prospect can play in the AHL."""
    ahl = list(getattr(team, "ahl_roster", None) or [])
    if player in ahl:
        ahl.remove(player)
        team.ahl_roster = ahl
    echl = list(getattr(team, "echl_roster", None) or [])
    if player not in echl:
        echl.append(player)
        team.echl_roster = echl
    try:
        player.in_minors = True
        player.roster_location = "echl"
        player.current_league_id = "ECHL"
        player.development_path = "ECHL"
    except Exception:
        pass


def _farm_level(team: Any, player: Any) -> str:
    """Drafted and signed prospects report to the AHL. The ECHL gets the overflow."""
    ovr, pot = _ovr(player), _pot(player)
    ahl = _living(team, "ahl_roster")
    prospect = bool(getattr(player, "drafted", False)) or pot >= 68.0 or ovr >= 64.0
    if prospect and len(ahl) >= AHL_ROOMY:
        spare = sorted(
            (
                q for q in ahl
                if q is not player and _age(q) >= 25 and _pot(q) < 74.0 and _ovr(q) + 3.0 <= max(ovr, 62.0)
            ),
            key=lambda q: (_ovr(q), -_age(q)),
        )
        if spare:
            _demote_to_echl(team, spare[0])
            ahl = _living(team, "ahl_roster")
    if len(ahl) >= AHL_FULL and not (pot >= 78.0 or ovr >= 72.0):
        return "echl"
    if not prospect and len(ahl) >= AHL_ROOMY:
        return "echl"
    return "ahl"


def _pick_org_for(league: Any, level: str, rng: random.Random) -> Optional[Any]:
    teams = list(getattr(league, "teams", None) or [])
    if not teams:
        return None
    attr = "echl_roster" if level == "echl" else "ahl_roster"
    cap = ECHL_TARGET + 3 if level == "echl" else AHL_FULL
    open_t = [t for t in teams if len(list(getattr(t, attr, None) or [])) < cap]
    if not open_t:
        return None
    open_t.sort(key=lambda t: (len(list(getattr(t, attr, None) or [])), rng.random()))
    return open_t[0]


def _route(session: Any, p: Any, owner: Optional[Any], sy: int, rng: random.Random, report: Dict[str, List[Dict[str, Any]]]) -> str:
    league = getattr(getattr(session, "sim", None), "league", None)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    o, pot = _ovr(p), _pot(p)
    row = {"name": _name(p), "age": int(getattr(getattr(p, "identity", None), "age", 0) or 0), "ovr": round(o), "pot": round(pot)}
    if owner is not None:
        tid = str(getattr(owner, "team_id", "") or "")
        yours = tid == user_tid
        if _signed_nhl(p):
            lvl = _farm_level(owner, p)
            moved = _sign_minor_level_keep_contract(p, owner, lvl)
            row["dest"] = f"{'AHL' if lvl == 'ahl' else 'ECHL'} (NHL contract)"
        elif not yours and pot >= 72.0:
            ok = False
            try:
                from services.contract_economy import assign_elc_contract

                ok = bool((assign_elc_contract(p, owner, league, sy) or {}).get("ok"))
            except Exception:
                ok = False
            lvl = _farm_level(owner, p)
            if ok:
                _sign_minor_level_keep_contract(p, owner, lvl)
                row["dest"] = "Signed ELC, assigned to the farm"
            else:
                _sign_minor(p, owner, league, sy, lvl)
                row["dest"] = f"{lvl.upper()} contract"
        else:
            lvl = _farm_level(owner, p)
            _sign_minor(p, owner, league, sy, lvl, years=2 if pot >= 70 else 1)
            row["dest"] = f"{lvl.upper()} contract with the affiliate"
        row["team"] = str(getattr(owner, "name", "") or tid)
        report["yours" if yours else "cpu"].append(row)
        return "org"

    # undrafted
    if (o >= 62.0 or pot >= 72.0) and league is not None and str(getattr(session, "phase", "") or "") in ("offseason", "post_cup"):
        # In the summer the best of them reach the open market in July (services/summer_kids.py).
        # They used to vanish to a random club's farm team before any GM could call.
        league.free_agents = [*(getattr(league, "free_agents", None) or []), p]
        p._fa_wire_tags = {"origin": "undrafted", "preferred_deals": ["elc"]}
        p._left_junior = str((getattr(p, "_franchise_assignment", None) or {}).get("club") or "Junior")
        p.ufa_exclusive, p.current_league_id = False, "FA"
        row["dest"] = "Free agent in July"
        report["undrafted"].append(row)
        return "fa"
    if o >= 62.0 or pot >= 72.0:
        team = _pick_org_for(league, "ahl", rng) or _pick_org_for(league, "echl", rng)
        if team is not None and _sign_minor(p, team, league, sy, "ahl", years=2):
            row["dest"] = f"AHL · {getattr(team, 'name', '')}"
            report["undrafted"].append(row)
            return "pro"
    if o >= 56.0:
        # A real prospect of this tier still gets an AHL look. The rest fill the ECHL.
        if pot >= 64.0 or rng.random() < 0.45:
            team = _pick_org_for(league, "ahl", rng)
            if team is not None and _sign_minor(p, team, league, sy, "ahl", years=1):
                row["dest"] = f"AHL · {getattr(team, 'name', '')}"
                report["undrafted"].append(row)
                return "pro"
        if rng.random() < 0.70:
            team = _pick_org_for(league, "echl", rng)
            if team is not None and _sign_minor(p, team, league, sy, "echl"):
                row["dest"] = f"ECHL · {getattr(team, 'name', '')}"
                report["undrafted"].append(row)
                return "echl"
        if rng.random() < 0.45 and league is not None:
            pool = list(getattr(league, "overseas_free_agents", None) or [])
            pool.append(p)
            league.overseas_free_agents = pool
            try:
                p.context.current_team_id = "OVERSEAS"
                meta = dict(getattr(p, "_franchise_assignment", None) or {})
                meta.update({"overseas": True, "overseas_league": "Europe", "club": "Unsigned (Europe)", "level": "overseas"})
                p._franchise_assignment = meta
                p.current_league_id = "EUROPE"
            except Exception:
                pass
            row["dest"] = "Europe"
            report["undrafted"].append(row)
            return "europe"
        # Remaining aged-out juniors land on the open Wire as AHL/ECHL depth instead of retiring.
        if league is not None:
            pool = list(getattr(league, "free_agents", None) or [])
            if p not in pool:
                pool.append(p)
            league.free_agents = pool
            try:
                p.context.current_team_id = "UFA"
                p.retired = False
                meta = dict(getattr(p, "_franchise_assignment", None) or {})
                meta.update({"overseas": False, "level": "ufa", "fa_origin": "junior_aged_out", "club": "Unsigned"})
                p._franchise_assignment = meta
                p._fa_wire_tags = {"origin": "junior_aged_out", "preferred_deals": ["ahl", "echl"]}
                p.ufa_exclusive = False
                p.current_league_id = "FA"
            except Exception:
                pass
            row["dest"] = "Free agent (AHL / ECHL market)"
            report["undrafted"].append(row)
            return "fa"
    try:
        p.retired = True
        p.retirement_reason = "aged_out_of_junior"
    except Exception:
        pass
    row["dest"] = "Out of pro hockey (U Sports / done)"
    report["done"].append(row)
    return "done"


def _sign_minor_level_keep_contract(p: Any, team: Any, level: str) -> bool:
    """An NHL-contracted prospect reporting to the farm: same contract, new roster."""
    key = "echl_roster" if level == "echl" else "ahl_roster"
    for attr in ("prospect_pool", "roster", "ahl_roster", "echl_roster"):
        lst = list(getattr(team, attr, None) or [])
        if p in lst and attr != key:
            lst.remove(p)
            setattr(team, attr, lst)
    farm = list(getattr(team, key, None) or [])
    if p not in farm:
        farm.append(p)
        setattr(team, key, farm)
    try:
        p.in_minors = True
        p.roster_location = level
        p.current_league_id = level.upper()
        p.development_path = level.upper()
        p.team_id = getattr(team, "team_id", None)
        from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _team_label

        _set_assignment(p, org_nhl_team_id=str(getattr(team, "team_id", "") or ""), level=level, club=_team_label(team))
    except Exception:
        pass
    return True


def enforce_chl_age_rule(session: Any, *, force: bool = False) -> Dict[str, Any]:
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return {"skipped": True}
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    if not force and int(getattr(session, "_chl_age_rule_season", 0) or 0) == sy:
        return {"skipped": True}
    session._chl_age_rule_season = sy
    rng = _rng("chl-age", getattr(session, "session_id", ""), sy)
    owners = _owner_index(league)
    report: Dict[str, List[Dict[str, Any]]] = {"yours": [], "cpu": [], "undrafted": [], "done": []}
    on_pro_roster = {
        id(p) for t in list(getattr(league, "teams", None) or [])
        for attr in ("roster", "ahl_roster", "echl_roster") for p in list(getattr(t, attr, None) or [])
    }
    moved = 0
    for blk in list(getattr(league, "development_leagues", None) or []):
        if not _is_chl(blk.get("league_code")):
            continue
        for tm in blk.get("teams") or []:
            players = list(tm.get("players") or [])
            too_old = [p for p in players if _age_dec31(p, sy) > MAX_AGE_DEC31]
            over = [p for p in players if _age_dec31(p, sy) == MAX_AGE_DEC31 and p not in too_old]
            # A club keeps its three best overagers; NHL clubs push their best prospects to keep playing.
            over.sort(key=lambda p: -(_ovr(p) + (3.0 if id(p) in owners else 0.0)))
            leaving = too_old + over[MAX_OVERAGERS:]
            if not leaving:
                continue
            keep = [p for p in players if p not in leaving]
            tm["players"] = keep
            for p in leaving:
                # He already made a pro club: he only comes off the junior list. Routing him
                # pulled players out of the NHL lineup (the GM's saved lines included).
                if id(p) in on_pro_roster:
                    continue
                _route(session, p, owners.get(id(p)), sy, rng, report)
                moved += 1
    session.chl_age_report = {"season": sy, **{k: v[:80] for k, v in report.items()}, "moved": moved}
    if report["yours"]:
        names = ", ".join(f"{r['name']} ({r['dest']})" for r in report["yours"][:6])
        try:
            from services.franchise_sim import _append_showcase_popup

            _append_showcase_popup(session, f"chl_aged_out:{sy}", {
                "kind": "storyline", "gm_alert": True, "theme": "info", "source_label": "Hockey Operations",
                "headline": f"{len(report['yours'])} of your prospects aged out of junior",
                "summary": ("CHL clubs can keep only players who are 20 or younger on Dec 31, and only three 20-year-olds each. "
                            f"Your affected prospects: {names}. Unsigned players reported on minor-league deals; "
                            "use the AHL / ECHL rosters to give them ice time."),
                "actions": [{"id": "roster", "label": "Roster", "primary": True}],
            })
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"moved": moved, **{k: len(v) for k, v in report.items()}}
