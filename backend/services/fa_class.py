"""League-wide upcoming free-agent class (UFAs and RFAs), for the Board of Governors.

A player is in the class when his deal ends this summer: final contract year on an
NHL / AHL roster with no extension booked, or already expired and waiting in his
club's exclusive window. Read-only: nothing here changes a contract.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


def _f(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _has_extension(player: Any) -> bool:
    c = getattr(player, "contract", None)
    if not isinstance(c, dict):
        return False
    pe = c.get("pending_extension") if isinstance(c.get("pending_extension"), dict) else {}
    if _f(pe.get("aav_m") or pe.get("cap_hit_m")) > 0:
        return True
    return _f(c.get("extension_aav_m")) > 0 and int(_f(c.get("extension_years_remaining") or c.get("extension_years"))) > 0


def build_fa_class(session: Any) -> Dict[str, Any]:
    from services.contract_economy import (
        _contract_years_remaining,
        _player_age,
        _player_id,
        _player_name,
        _player_ovr,
        _player_potential,
        _position_bucket,
        compute_fair_aav,
        player_cap_hit_millions,
        resolved_rights_status,
    )

    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None)
    teams = getattr(session, "team_by_id", None) or {}
    uid = str(getattr(session, "user_team_id", "") or "")
    rows: List[Dict[str, Any]] = []
    seen = set()

    def _team_meta(tid: str) -> Dict[str, str]:
        t = teams.get(str(tid))
        if t is None:
            return {"team_id": str(tid), "team_abbr": "", "team_name": ""}
        return {
            "team_id": str(tid),
            "team_abbr": str(getattr(t, "abbreviation", None) or getattr(t, "abbr", "") or "")[:3].upper(),
            "team_name": str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}".strip()),
        }

    def _add(p: Any, tid: str, level: str, window: str) -> None:
        pid = _player_id(p)
        if not pid or pid in seen or getattr(p, "retired", False):
            return
        seen.add(pid)
        try:
            status = resolved_rights_status(p)
        except Exception:
            status = "UFA"
        ovr = round(_f(_player_ovr(p)), 1)
        try:
            est = round(_f(compute_fair_aav(p, None, league)), 2)
        except Exception:
            est = None
        rows.append({
            "player_id": pid,
            "name": _player_name(p),
            "pos": _position_bucket(p),
            "age": _player_age(p),
            "ovr": ovr,
            "pot": round(_f(_player_potential(p)), 1),
            "status": status,
            "level": level,
            "window": window,
            "cap_hit_m": round(_f(player_cap_hit_millions(p)), 2),
            "est_aav_m": est,
            "is_user": str(tid) == uid,
            **_team_meta(tid),
        })

    for tid, t in teams.items():
        for level, attr in (("NHL", "roster"), ("AHL", "ahl_roster")):
            for p in list(getattr(t, attr, None) or []):
                try:
                    yrs = int(_contract_years_remaining(p) or 0)
                except Exception:
                    yrs = 0
                if yrs <= 1 and not _has_extension(p) and getattr(p, "contract", None):
                    _add(p, str(tid), level, "Final year")
    for p in list(getattr(league, "free_agents", None) or []):
        if bool(getattr(p, "ufa_exclusive", False)):
            tid = str(getattr(p, "ufa_from_team_id", None) or getattr(p, "previous_nhl_team_id", None) or "")
            if tid:
                _add(p, tid, "Expired", "Exclusive window")

    # AHL depth on cheap two-way deals floods the list; keep the ones that matter.
    rows = [r for r in rows if r["level"] != "AHL" or r["ovr"] >= 68 or r["is_user"]]
    rows.sort(key=lambda r: (-r["ovr"], r["name"]))
    ufas = [r for r in rows if r["status"] == "UFA"]
    rfas = [r for r in rows if r["status"] == "RFA"]
    by_pos: Dict[str, int] = {}
    for r in ufas:
        by_pos[r["pos"]] = by_pos.get(r["pos"], 0) + 1
    by_team: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        b = by_team.setdefault(r["team_id"], {"team_id": r["team_id"], "team_abbr": r["team_abbr"], "team_name": r["team_name"], "n": 0, "cap_m": 0.0})
        b["n"] += 1
        b["cap_m"] = round(b["cap_m"] + r["cap_hit_m"], 2)
    most_exposed = sorted(by_team.values(), key=lambda b: -b["cap_m"])[:5]
    return {
        "season_year": int(_f(getattr(session, "season_calendar_year", 0))),
        "rows": rows[:400],
        "total": len(rows),
        "ufa_count": len(ufas),
        "rfa_count": len(rfas),
        "elite_ufas": sum(1 for r in ufas if r["ovr"] >= 85),
        "ufa_by_pos": by_pos,
        "yours": [r for r in rows if r["is_user"]],
        "most_exposed": most_exposed,
        "cap_expiring_m": round(sum(r["cap_hit_m"] for r in rows), 1),
    }
