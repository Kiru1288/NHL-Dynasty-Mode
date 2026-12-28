"""Farm deals on the re-sign desk.

AHL-only and ECHL deals that run out are renewed by the staff on July 1, so the GM never has to
click through them. Before that he can step in on anyone he likes: an AHL-only deal, an NHL
two-way deal, or let the player go.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)
KINDS = {"ahl": "AHL deal", "two_way": "Two-way deal", "echl": "ECHL deal"}


def _sy(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 2025) or 2025)


def _user_team(session: Any) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _book(session: Any) -> Dict[str, Any]:
    """This summer's farm choices. A new summer starts with a clean sheet."""
    book = getattr(session, "farm_desk", None)
    if not isinstance(book, dict) or book.get("season") != _sy(session):
        book = {"season": _sy(session), "let_go": [], "signed": {}}
        session.farm_desk = book
    return book


def on_farm_deal(player: Any) -> bool:
    from services.contract_economy import MINOR_CONTRACT_TYPES, _contract_type_of

    return _contract_type_of(getattr(player, "contract", None)) in MINOR_CONTRACT_TYPES


def _ends_now(player: Any) -> bool:
    from services.contract_economy import _contract_years_remaining

    c = getattr(player, "contract", None)
    flagged = bool(getattr(player, "pending_july1_expiry", False)) or bool(isinstance(c, dict) and c.get("pending_july1_expiry"))
    return flagged and _contract_years_remaining(player) <= 1


def _farm_players(team: Any, also: Any = ()) -> List[Tuple[Any, str]]:
    """Everyone on a farm deal, plus ``also``: players the GM moved to a two-way deal this summer."""
    from services.contract_economy import _player_id

    return [
        (p, level)
        for attr, level in (("ahl_roster", "ahl"), ("echl_roster", "echl"))
        for p in list(getattr(team, attr, None) or [])
        if not getattr(p, "retired", False) and (on_farm_deal(p) or _player_id(p) in also)
    ]


def _renewal(player: Any, league: Any, level: str) -> Dict[str, Any]:
    """The deal the staff would do: same level, his asking price, two years for a kid."""
    from services.contract_economy import _player_age, _player_ovr, _player_potential, minor_deal_answer

    young = _player_age(player) <= 23 and _player_potential(player) >= _player_ovr(player) + 3
    for kind in ([level, "ahl"] if level == "echl" else ["ahl"]):
        ans = minor_deal_answer(player, league, kind, {"aav_m": 0.5, "years": 1})
        if ans.get("accepted"):
            return {"ok": True, "kind": kind, "years": 2 if young else 1, "aav_m": float(ans["ask_aav_m"])}
    return {"ok": False, "reason": "He wants an NHL two-way deal"}


def farm_payload(session: Any) -> Dict[str, Any]:
    from services.contract_economy import (
        AHL_MIN_SALARY_M, _contract_years_remaining, _player_age, _player_id, _player_name, _player_ovr,
        _player_potential, league_minimum_aav, validate_contract_slots,
    )
    from services.lineup_integrity import position_bucket

    team, league = _user_team(session), _league(session)
    if team is None or league is None:
        return {"players": [], "counts": {}}
    book = _book(session)
    rows = []
    for p, level in _farm_players(team, book["signed"]):
        pid, ends = _player_id(p), _ends_now(p)
        plan = _renewal(p, league, level) if ends else {}
        if pid in book["let_go"] and ends:
            status = "let_go"
        elif not ends:
            status = "signed"
        else:
            status = "staff" if plan.get("ok") else "wants_nhl"
        pos = getattr(getattr(getattr(p, "identity", None), "position", None), "value", "") or position_bucket(p)
        rows.append({
            "player_id": pid, "id": pid, "name": _player_name(p), "position": str(pos).split(".")[-1],
            "age": int(_player_age(p)), "overall": int(round(_player_ovr(p))), "potential": int(round(_player_potential(p))),
            "nhl_id": getattr(p, "nhl_id", None) or getattr(getattr(p, "identity", None), "nhl_id", None),
            "level": level.upper(), "status": status, "years_left": int(_contract_years_remaining(p) or 0),
            "plan_kind": plan.get("kind"), "plan_years": plan.get("years"), "plan_aav_m": plan.get("aav_m"),
            "signed_by_you": pid in book["signed"], "two_way": not on_farm_deal(p),
        })
    order = {"wants_nhl": 0, "staff": 1, "let_go": 2, "signed": 3}
    rows.sort(key=lambda r: (order[r["status"]], -r["potential"], -r["overall"]))
    slots = validate_contract_slots(team, league, additional=1)
    return {
        "players": rows,
        "counts": {k: sum(1 for r in rows if r["status"] == k) for k in order},
        "ahl_min_m": float(AHL_MIN_SALARY_M),
        "nhl_min_m": float(league_minimum_aav(league)),
        "two_way_open": bool(slots.get("ok")),
        "two_way_blocked": None if slots.get("ok") else str(slots.get("reason") or "No NHL contract spots left"),
    }


def _find(session: Any, player_id: str) -> Tuple[Any, str]:
    from services.contract_economy import _player_id

    for p, level in _farm_players(_user_team(session)):
        if _player_id(p) == str(player_id):
            return p, level
    raise ValueError("He isn't on an AHL or ECHL deal with your club.")


def _sign(session: Any, player: Any, kind: str, years: int, aav_m: Optional[float] = None, *, sync_cap: bool = True) -> Dict[str, Any]:
    from services.contract_economy import (
        AHL_MIN_SALARY_M, ECHL_MIN_SALARY_M, _player_name, league_minimum_aav, minor_deal_answer,
        sign_minor_or_tryout_contract, sign_player_to_team, validate_contract_slots,
    )

    team, league, sy = _user_team(session), _league(session), _sy(session)
    name = _player_name(player)
    if kind == "two_way":
        # An AHL-only deal holds no NHL contract spot, so the upgrade always needs a free one.
        slots = validate_contract_slots(team, league, additional=1)
        if not slots.get("ok"):
            raise ValueError(str(slots.get("reason") or "You have no NHL contract spots left."))
        res = sign_player_to_team(player, team, league, sy, {
            "aav_m": league_minimum_aav(league), "years": years, "contract_category": "nhl_two_way", "two_way": True,
            "assign_ahl": True, "context": "farm_upgrade", "force": True, "resolve_pending": True, "_session": session,
        })
    else:
        ans = minor_deal_answer(player, league, kind, {"aav_m": aav_m or 0.5, "years": years})
        if not ans.get("accepted"):
            raise ValueError(f"{name} said no. {ans.get('reason') or 'He wants a better deal'}.")
        floor = ECHL_MIN_SALARY_M if kind == "echl" else AHL_MIN_SALARY_M
        res = sign_minor_or_tryout_contract(
            player, team, league, sy,
            {"contract_category": kind, "years": years, "aav_m": aav_m or max(floor, float(ans.get("ask_aav_m") or 0))},
            sync_cap=sync_cap,
        )
    if not res.get("ok"):
        raise ValueError(str(res.get("reason") or f"{name}'s deal couldn't be signed."))
    try:
        player.pending_july1_expiry = False
        if isinstance(player.contract, dict):
            player.contract.pop("pending_july1_expiry", None)
    except Exception:
        _log.debug("farm flag clear failed", exc_info=True)
    return res


def farm_deal(session: Any, player_id: str, action: str, years: int = 1) -> str:
    """The GM's own call on one farm player. Returns one plain line about what happened."""
    from services.contract_economy import _player_id, _player_name

    player, _level = _find(session, player_id)
    pid, name, book = _player_id(player), _player_name(player), _book(session)
    ends = _ends_now(player)
    if action in ("let_go", "staff"):
        if not ends:
            raise ValueError(f"{name} is still under contract.")
        book["let_go"] = [x for x in book["let_go"] if x != pid] + ([pid] if action == "let_go" else [])
        return f"{name} will leave when free agency opens." if action == "let_go" else f"Your staff will re-sign {name}."
    if action not in KINDS:
        raise ValueError("Pick an AHL deal, a two-way deal or an ECHL deal.")
    if action != "two_way" and not ends:
        raise ValueError(f"{name} already has a farm deal for next season.")
    years = max(1, min(3, int(years or 1)))
    _sign(session, player, action, years)
    book["let_go"] = [x for x in book["let_go"] if x != pid]
    book["signed"][pid] = {"kind": action, "years": years}
    return f"{name} signed: {KINDS[action]}, {years} year{'s' if years != 1 else ''}."


def auto_sign_farm(session: Any) -> List[Dict[str, Any]]:
    """July 1: renew every farm deal the GM left to the staff. Safe to call twice."""
    from services.contract_economy import _player_id, _player_name, sync_team_cap_fields

    team, league = _user_team(session), _league(session)
    if team is None or league is None:
        return []
    book, done = _book(session), []
    for p, level in _farm_players(team):
        if not _ends_now(p):
            continue
        if _player_id(p) in book["let_go"]:
            # Let go means gone: no leftover rights to sort out in free agency.
            if isinstance(p.contract, dict):
                p.contract.update({"rights": "UFA", "rights_status": "UFA", "rights_source": "released"})
            continue
        plan = _renewal(p, league, level)
        if not plan.get("ok"):
            continue
        try:
            _sign(session, p, plan["kind"], plan["years"], plan["aav_m"], sync_cap=False)
        except ValueError:
            continue
        except Exception:
            _log.exception("farm auto-sign failed for %s", _player_name(p))
            continue
        done.append({"player_id": _player_id(p), "name": _player_name(p), "kind": plan["kind"], "years": plan["years"]})
    if done:
        sync_team_cap_fields(team, league)
        book["auto_signed"] = done
        text = (f"Your staff re-signed {len(done)} farm player{'s' if len(done) != 1 else ''}: "
                + ", ".join(r["name"] for r in done[:10]) + (" and more" if len(done) > 10 else "")
                + ". These deals don't use NHL contract spots.")
        notes = list(getattr(session, "notifications", None) or [])
        notes.append({"title": "Farm deals done", "headline": "Farm deals done", "text": text, "source": "farm",
                      "day": int(getattr(session, "calendar_cursor", 0) or 0)})
        session.notifications = notes[-180:]
    return done
