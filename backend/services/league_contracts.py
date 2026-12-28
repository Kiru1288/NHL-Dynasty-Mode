"""Every club's contract picture: cap room now and later, who is signed, who is up.

``overview`` is one line per club; ``club`` is one club's full list. Both read the live
contracts, so they agree with the Contracts office and the Trade Desk."""
from __future__ import annotations

from typing import Any, Dict, List

SEASONS = 4


def _ce():
    from services import contract_economy as ce

    return ce


def _rows(session: Any, team: Any, *, full: bool) -> List[Dict[str, Any]]:
    ce = _ce()
    league = session.sim.league
    in_season = ce._phase_is_in_season(session)
    # In season a deal ends when this season does. In the summer the books have already moved on a year.
    last = 1 if in_season else 0
    out: List[Dict[str, Any]] = []
    seen = set()
    for attr, level in (("roster", "NHL"), ("injured_reserve", "IR"), ("ahl_roster", "AHL"), ("echl_roster", "ECHL")):
        for p in list(getattr(team, attr, None) or []):
            pid = ce._player_id(p)
            if not pid or pid in seen or getattr(p, "retired", False) or not ce.uses_nhl_contract_slot(p):
                continue
            seen.add(pid)
            c = ce.normalize_contract_payload(p)
            years = ce._contract_years_remaining(p)
            left, _ = ce.contract_years_left(p, team, league, years_remaining=years)
            ext = c.get("pending_extension") if isinstance(c.get("pending_extension"), dict) else {}
            ext_hit = float(ext.get("cap_hit_m") or ext.get("aav_m") or 0)
            row = {
                "player_id": pid, "level": level, "left": int(left), "cap_hit_m": round(float(ce._contract_cap_hit_m(p) or 0), 3),
                "ends": int(left) <= last, "rights": ce.resolved_rights_status(p, c), "overall": round(ce._player_ovr(p)),
                "ext_aav_m": round(ext_hit, 3) if ext_hit > 0 else None,
                "ext_years": int(ext.get("years") or ext.get("years_remaining") or 0) if ext_hit > 0 else 0,
                "hits": [round(float(h or 0), 3) for h in list(c.get("season_cap_hits") or [])],
            }
            if full:
                row = _face(p, row, c)
            out.append(row)
    if not in_season:
        for entry in list(getattr(team, "rfa_rights", None) or []):
            p = entry.get("player_ref") if isinstance(entry, dict) else None
            pid = ce._player_id(p) if p is not None else ""
            if not pid or pid in seen:
                continue
            seen.add(pid)
            row = {"player_id": pid, "level": "Unsigned", "left": 0, "cap_hit_m": 0.0, "ends": True, "rights": "RFA", "unsigned": True,
                   "overall": round(ce._player_ovr(p)), "ext_aav_m": None, "ext_years": 0, "hits": []}
            out.append(_face(p, row, {}) if full else row)
    for r in out:
        if r["ext_aav_m"]:
            r["ends"] = False
    return out


def _face(p: Any, row: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    ce = _ce()
    row.update(name=ce._player_name(p), position=ce._player_pos(p), age=ce._player_age(p),
               potential=round(ce._player_potential(p)) or None, clause=str(c.get("clause_display") or c.get("clause_type") or "") or None)
    if row["clause"] in ("None", "NONE"):
        row["clause"] = None
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        return merge_headshot_into_row(row, p)
    except Exception:
        return row


def _limits(session: Any, first: int) -> List[float]:
    from app.sim_engine.economy.cap_engine import _league_cap_schedule

    ce = _ce()
    league = session.sim.league
    now = float(ce._league_salary_cap_upper_limit(league) or 0)
    sched = _league_cap_schedule(league) or {}
    out, prev = [], now
    for k in range(SEASONS):
        prev = max(prev, float(sched.get(first + k) or prev)) if k else now
        out.append(round(prev, 2))
    return out


def _money(session: Any, team: Any, rows: List[Dict[str, Any]], limits: List[float]) -> List[Dict[str, Any]]:
    """Cap used and left for this season and the next three, counting only signed deals."""
    ce = _ce()
    league = session.sim.league
    out = []
    snap = ce.get_team_cap_snapshot_full(team, league)
    for k, cap in enumerate(limits):
        if k == 0:
            space = float(snap.get("usable_cap_space_m") or 0)
            used = cap - space
        else:
            used = 0.0
            for r in rows:
                if r["level"] in ("AHL", "ECHL"):
                    continue
                need = k + 1
                if r["left"] >= need:
                    used += r["hits"][k] if k < len(r["hits"]) and r["hits"][k] else r["cap_hit_m"]
                elif r["ext_aav_m"] and r["left"] + r["ext_years"] >= need:
                    used += r["ext_aav_m"]
            for rec in list(getattr(team, "retained_salary_records", None) or []):
                try:
                    if int(rec.get("seasons_remaining") or 1) > k:
                        used += float(rec.get("cap_hit_m") or rec.get("amount_m") or 0)
                except (TypeError, ValueError, AttributeError):
                    continue
        out.append({"cap": cap, "used": round(used, 2), "space": round(cap - used, 2)})
    return out


def _first_season(session: Any) -> int:
    year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    return year if _ce()._phase_is_in_season(session) else year + 1


def _label(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


def _head(team: Any) -> Dict[str, Any]:
    ce = _ce()
    return {"team_id": str(getattr(team, "team_id", "") or getattr(team, "id", "")), "abbr": ce._team_abbrev(team),
            "city": str(getattr(team, "city", "") or ""), "name": str(getattr(team, "name", "") or "")}


def overview(session: Any) -> Dict[str, Any]:
    ce = _ce()
    me = str(getattr(session, "user_team_id", "") or "")
    first = _first_season(session)
    limits = _limits(session, first)
    clubs = []
    with ce.contract_normalize_memo():
        for team in list(session.sim.league.teams):
            rows = _rows(session, team, full=False)
            money = _money(session, team, rows, limits[:2])
            ending = [r for r in rows if r["ends"] and r["level"] in ("NHL", "IR", "Unsigned")]
            clubs.append({**_head(team), "mine": str(getattr(team, "team_id", "")) == me,
                          "space": money[0]["space"], "next_space": money[1]["space"],
                          "ufa": sum(1 for r in ending if r["rights"] != "RFA"), "rfa": sum(1 for r in ending if r["rights"] == "RFA"),
                          "stars_up": sum(1 for r in ending if r["overall"] >= 85), "signed": sum(1 for r in rows if not r.get("unsigned"))})
    return {"ok": True, "season": _label(first), "next_season": _label(first + 1), "in_season": ce._phase_is_in_season(session), "clubs": clubs}


def club(session: Any, team_id: str) -> Dict[str, Any]:
    ce = _ce()
    team = (getattr(session, "team_by_id", None) or {}).get(str(team_id))
    if team is None:
        return {"ok": False, "reason": "No such club."}
    first = _first_season(session)
    limits = _limits(session, first)
    with ce.contract_normalize_memo():
        rows = _rows(session, team, full=True)
        money = _money(session, team, rows, limits)
        for p in list(getattr(team, "roster", None) or []) + list(getattr(team, "injured_reserve", None) or []):
            row = next((r for r in rows if r["player_id"] == ce._player_id(p)), None)
            if row and row["ends"]:
                row["ask_m"] = round(float(ce.compute_market_value(p, session.sim.league) or 0), 2)
    rows.sort(key=lambda r: (-r["cap_hit_m"], -r["overall"]))
    return {"ok": True, **_head(team), "years": [{"season": _label(first + k), **m} for k, m in enumerate(money)],
            "in_season": ce._phase_is_in_season(session), "players": rows}
