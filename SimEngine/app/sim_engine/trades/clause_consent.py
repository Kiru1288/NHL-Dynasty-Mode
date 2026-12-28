"""
Player consent to waive trade protection (NMC / NTC / M-NTC).

One source of truth for:

* whether a protected player may be traded to a destination right now
  (``consent_allows`` / ``clause_trade_permission``);
* asking a player to waive — from a GM meeting (general ask) or the Trade Hub
  (destination ask). Each ask is a fresh roll against how appealing the destination
  is and how he feels about the club, so no player is a yes or a no in advance;
* anti-spam: a "no" cannot be re-asked inside the same window, never sooner than
  ``REASK_MIN_DAYS`` sim days, and at most once before the trade deadline in-season.
  Every ask costs a little trust; repeated asks cost more;
* clearing consent once it is used (the player is traded) or once the window closes.

Windows: ``<season>-in`` runs from training camp through deadline day; ``<season>-off``
runs from the day after the deadline through the offseason until the league year
rolls over. Consent granted in a window expires with that window.

Storage (session attributes, kept under the historic name so trade context plumbing
— ``ctx["ntc_waivers"]`` — keeps working):

* ``session.ntc_waivers``: ``{player_id: consent_record}`` — granted consents only.
* ``session.clause_waiver_asks``: ``{player_id: {"history": [...], "windows": {...}}}``.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.sim_engine.trades.trade_asset import player_display_name
from app.sim_engine.trades.trade_rules import (
    _clause_summary,
    _dest_on_list,
    _market_size,
    _team_strength_proxy,
)
import random as _random
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

#: Minimum sim days before a declined waiver can be asked again (even across windows).
REASK_MIN_DAYS = 30
#: Destination-specific "no" answers allowed per window before the player shuts it down.
MAX_DECLINES_PER_WINDOW = 2
#: Trade value haircut once a clause is waived (burned leverage).
WAIVED_VALUE_PENALTY_PCT = 0.08
#: NMC holders are harder to move than NTC holders.
NMC_CHANCE_SCALE = 0.70
#: Trust cost per ask; extra cost for each further ask in the same window; decline cost.
ASK_TRUST_COST = 1.5
REPEAT_ASK_TRUST_COST = 2.5
DECLINE_TRUST_COST = 4.0
DECLINE_MORALE_COST = 3.0
ACCEPT_TRUST_GAIN = 1.0
#: How close to a yes a "no" must be before he offers a short list of clubs instead.
COUNTER_MARGIN = 0.22
#: A "no" reopens early once his odds have climbed this much (and two weeks have passed).
CHANGED_MIND_GAIN = 0.15
CHANGED_MIND_DAYS = 14

_INACTIVE_STATUSES = frozenset({"used", "expired", "declined", "revoked"})
_OFF_PHASES = frozenset({"playoffs", "postseason", "playoff_ready", "post_cup", "complete"})
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


# ---------------------------------------------------------------------------
# Clause lookups (shared with waivers / expansion draft)
# ---------------------------------------------------------------------------


def clause_profile(player: Any) -> Dict[str, Any]:
    """{"label": "NMC"|"NTC"|"M-NTC"|"None", "nmc", "ntc", "mntc", "approved_destinations"}."""
    try:
        return dict(_clause_summary(player))
    except Exception:
        return {"label": "None", "nmc": False, "ntc": False, "mntc": 0, "approved_destinations": []}


def is_nmc(player: Any) -> bool:
    """True when the player's live contract carries a no-movement clause.

    NMC players cannot be placed on waivers or assigned without consent, and must
    be protected (exposure-exempt) in an expansion draft unless they waive.
    """
    return bool(clause_profile(player).get("nmc"))


def expansion_exempt(player: Any) -> bool:
    """Expansion-draft exposure flag: NMC holders must be protected."""
    return is_nmc(player)


# ---------------------------------------------------------------------------
# Dates / windows
# ---------------------------------------------------------------------------


def _parse_iso(iso: str) -> Optional[_dt.date]:
    try:
        return _dt.date.fromisoformat(str(iso or "")[:10])
    except (TypeError, ValueError):
        return None


def _add_days(iso: str, days: int) -> str:
    d = _parse_iso(iso)
    if d is None:
        return ""
    return (d + _dt.timedelta(days=int(days))).isoformat()


def format_iso_label(iso: str) -> str:
    """``2027-03-11`` -> ``Mar 11, 2027``."""
    d = _parse_iso(iso)
    if d is None:
        return str(iso or "")
    return f"{_MONTHS[d.month - 1]} {d.day}, {d.year}"


def _deadline_index(cal: List[Dict[str, Any]]) -> Optional[int]:
    tagged = [
        i for i, d in enumerate(cal)
        if isinstance(d, dict) and "trade_deadline" in tuple(d.get("tags") or ())
    ]
    if tagged:
        return tagged[-1]
    for i, d in enumerate(cal):
        if isinstance(d, dict) and str(d.get("iso") or "")[5:10] == "03-10":
            return i
    return None


def current_sim_iso(session: Any) -> str:
    """Today's sim date. Offseason free-agency days advance past the calendar's last day."""
    cal = list(getattr(session, "nhl_calendar", None) or [])
    cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    iso = ""
    if cal:
        idx = max(0, min(cursor, len(cal) - 1))
        iso = str((cal[idx] or {}).get("iso") or "")
    if bool(getattr(session, "free_agency_open", False)):
        season = int(getattr(session, "season_calendar_year", 2025) or 2025)
        fa_day = int(getattr(session, "fa_market_day", 0) or 0)
        fa_iso = _add_days(f"{season + 1}-07-01", max(0, fa_day - 1))
        if fa_iso and (not iso or fa_iso > iso):
            iso = fa_iso
    return iso


def waiver_window(session: Any) -> Dict[str, Any]:
    """The waiver window the session is in right now (see module docstring)."""
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    cal = list(getattr(session, "nhl_calendar", None) or [])
    cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    phase = str(getattr(session, "phase", "") or "").lower()
    today = current_sim_iso(session)
    d_idx = _deadline_index(cal) if cal else None
    deadline_iso = str((cal[d_idx] or {}).get("iso") or "") if d_idx is not None else f"{season + 1}-03-10"
    offseason_now = phase in _OFF_PHASES or phase in {
        "offseason",
        "draft",
        "entry_draft",
        "free_agency",
        "freeagency",
        "resign",
        "re_sign",
    } or bool(getattr(session, "free_agency_open", False))
    # Summer is its own waiver window. A "yes" from before the deadline does not
    # carry into July, including for deals signed before this offseason.
    if offseason_now:
        in_season = False
    elif d_idx is not None:
        in_season = cursor <= d_idx and phase not in _OFF_PHASES
    else:
        in_season = phase not in _OFF_PHASES
    next_camp_iso = f"{season + 1}-09-15"
    if in_season:
        ends_iso = deadline_iso
        reopen_iso = _add_days(deadline_iso, 1) or deadline_iso
        label = "before the trade deadline"
        ends_label = f"the trade deadline ({format_iso_label(deadline_iso)})"
    else:
        ends_iso = _add_days(next_camp_iso, -1)
        reopen_iso = next_camp_iso
        label = "this offseason"
        ends_label = f"the start of the {season + 1}-{(season + 2) % 100:02d} season"
    return {
        "key": f"{season}-{'in' if in_season else 'off'}",
        "season_year": season,
        "phase": "in" if in_season else "off",
        "label": label,
        "today_iso": today,
        "deadline_iso": deadline_iso,
        "ends_iso": ends_iso,
        "ends_label": ends_label,
        "reopen_iso": reopen_iso,
    }


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def _team_id(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _consent_store(session: Any) -> Dict[str, Any]:
    store = getattr(session, "ntc_waivers", None)
    if not isinstance(store, dict):
        store = {}
        try:
            session.ntc_waivers = store
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return store


def _ask_store(session: Any) -> Dict[str, Any]:
    store = getattr(session, "clause_waiver_asks", None)
    if not isinstance(store, dict):
        store = {}
        try:
            session.clause_waiver_asks = store
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return store


def _bump_revision(session: Any) -> None:
    try:
        session._clause_consent_revision = int(getattr(session, "_clause_consent_revision", 0) or 0) + 1
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def consent_revision(session: Any) -> int:
    return int(getattr(session, "_clause_consent_revision", 0) or 0)


def migrate_consent_store(session: Any) -> None:
    """Fold pre-window entries (``pid`` / ``pid->dest`` caches) into the windowed layout.

    Old saves stored Trade Hub answers without a window. Accepted ones are kept as
    consent for the current window; declined ones become declines in the current window.
    """
    store = _consent_store(session)
    if not store or all(isinstance(v, dict) and v.get("window_key") for v in store.values()):
        return
    win = waiver_window(session)
    asks = _ask_store(session)
    migrated: Dict[str, Any] = {}
    for key, entry in list(store.items()):
        if isinstance(entry, dict) and entry.get("window_key"):
            migrated[str(key)] = entry
            continue
        pid = str(key).split("->", 1)[0]
        dest = str(key).split("->", 1)[1] if "->" in str(key) else None
        if not isinstance(entry, dict):
            continue
        dest = str(entry.get("destination_team_id") or dest or "") or None
        if bool(entry.get("accepted")):
            prev = migrated.get(pid) or {}
            allowed = list(prev.get("allowed_team_ids") or [])
            if dest and dest not in allowed:
                allowed.append(dest)
            migrated[pid] = {
                **{k: v for k, v in entry.items() if k not in ("cached",)},
                "player_id": pid,
                "accepted": True,
                "status": "granted",
                "scope": "teams" if allowed else "any",
                "allowed_team_ids": allowed,
                "destination_team_id": allowed[0] if len(allowed) == 1 else None,
                "source_team_id": str(entry.get("source_team_id") or "") or None,
                "season_year": win["season_year"],
                "window_key": win["key"],
                "granted_iso": win["today_iso"],
                "expires_iso": win["ends_iso"],
                "expires_label": win["ends_label"],
                "origin": str(entry.get("origin") or "trade_hub"),
                "value_penalty_pct": float(entry.get("value_penalty_pct") or WAIVED_VALUE_PENALTY_PCT),
            }
        elif entry.get("can_request"):
            book = asks.setdefault(pid, {"history": [], "windows": {}})
            book.setdefault("history", []).append({
                "window_key": win["key"],
                "season_year": win["season_year"],
                "iso": win["today_iso"],
                "destination_team_id": dest,
                "accepted": False,
                "origin": "trade_hub",
                "reason": str(entry.get("reason") or ""),
                "reask_after_iso": _reask_after(win),
            })
    session.ntc_waivers = migrated
    _bump_revision(session)


def prune_expired_consents(session: Any) -> int:
    """Drop consents whose window has closed. Returns how many were removed."""
    migrate_consent_store(session)
    store = _consent_store(session)
    if not store:
        return 0
    key = waiver_window(session)["key"]
    dead = [
        pid for pid, entry in store.items()
        if not isinstance(entry, dict)
        or str(entry.get("status") or "granted") in _INACTIVE_STATUSES
        or (entry.get("window_key") and str(entry.get("window_key")) != key)
    ]
    for pid in dead:
        store.pop(pid, None)
    # Ask history older than two league years carries no weight.
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    for pid, book in list(_ask_store(session).items()):
        hist = [h for h in (book.get("history") or []) if int(h.get("season_year") or season) >= season - 1]
        book["history"] = hist[-24:]
        wins = dict(book.get("windows") or {})
        book["windows"] = {k: v for k, v in wins.items() if str(k).split("-")[0].isdigit() and int(str(k).split("-")[0]) >= season - 1}
    if dead:
        _bump_revision(session)
    return len(dead)


def consume_consents(session: Any, player_ids: Iterable[Any]) -> List[str]:
    """Clear consent for players who were just traded (consent is single-use)."""
    store = _consent_store(session)
    used: List[str] = []
    for raw in player_ids or []:
        pid = str(raw or "")
        if pid and pid in store:
            store.pop(pid, None)
            used.append(pid)
        for key in [k for k in store if str(k).startswith(f"{pid}->")]:
            store.pop(key, None)
    if used:
        _bump_revision(session)
    return used


# ---------------------------------------------------------------------------
# Consent checks (pure — usable from trade rules with only a context dict)
# ---------------------------------------------------------------------------


def consent_allows(
    entry: Any,
    destination_team_id: Optional[str],
    *,
    window_key: Optional[str] = None,
    source_team_id: Optional[str] = None,
) -> bool:
    """True when ``entry`` (a consent record) lets the player go to ``destination_team_id``."""
    if entry is True:
        return True
    if not isinstance(entry, dict) or not bool(entry.get("accepted")):
        return False
    if str(entry.get("status") or "granted") in _INACTIVE_STATUSES:
        return False
    if window_key and entry.get("window_key") and str(entry.get("window_key")) != str(window_key):
        return False
    src = str(entry.get("source_team_id") or "")
    if source_team_id and src and src != str(source_team_id):
        return False
    dest = str(destination_team_id or "")
    allowed = [str(t) for t in (entry.get("allowed_team_ids") or []) if str(t)]
    if allowed:
        return bool(dest) and dest in allowed
    single = str(entry.get("destination_team_id") or "")
    if single:
        return dest == single
    return True


def lookup_consent(waivers: Any, player_id: str, destination_team_id: Optional[str] = None) -> Any:
    if not isinstance(waivers, dict):
        return None
    pid = str(player_id or "")
    entry = waivers.get(pid)
    if entry is None and destination_team_id:
        entry = waivers.get(f"{pid}->{destination_team_id}")
    return entry


def active_consent(
    session: Any,
    player_id: str,
    *,
    source_team_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """The live consent record for this player (any destination), or None."""
    migrate_consent_store(session)
    entry = _consent_store(session).get(str(player_id))
    if not isinstance(entry, dict) or not bool(entry.get("accepted")):
        return None
    if str(entry.get("status") or "granted") in _INACTIVE_STATUSES:
        return None
    if entry.get("window_key") and str(entry.get("window_key")) != waiver_window(session)["key"]:
        return None
    src = str(entry.get("source_team_id") or "")
    if source_team_id and src and src != str(source_team_id):
        return None
    return entry


def clause_trade_permission(
    player: Any,
    *,
    source_team_id: str,
    destination_team_id: Optional[str],
    waivers: Any = None,
    window_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Is this player's clause satisfied for a move to ``destination_team_id``?

    Returns ``{"protected", "clause_label", "allowed", "waived", "reason", "entry"}``.
    """
    clause = _clause_summary(player)
    label = str(clause.get("label") or "None")
    pid = str(getattr(player, "id", "") or "")
    dest = str(destination_team_id or "")
    approved = [str(t) for t in (clause.get("approved_destinations") or [])]
    out: Dict[str, Any] = {
        "protected": label != "None",
        "clause_label": label,
        "allowed": True,
        "waived": False,
        "reason": "",
        "entry": None,
        "approved_destinations": approved,
    }
    if label == "None":
        return out
    # Modified NTC: approved destinations need no waiver.
    if not clause.get("nmc") and int(clause.get("mntc") or 0) > 0 and _dest_on_list(dest, approved):
        return out
    if dest and dest in (getattr(player, "_last_wish", None) or ()):  # his last year, and he asked to go there (services/last_dance.py)
        out["waived"] = True
        return out
    entry = lookup_consent(waivers, pid, dest)
    if consent_allows(entry, dest, window_key=window_key, source_team_id=source_team_id):
        out.update({"waived": True, "entry": entry if isinstance(entry, dict) else None})
        return out
    out["allowed"] = False
    if clause.get("nmc"):
        out["reason"] = "No-movement clause — ask him to waive it"
    elif clause.get("ntc") and int(clause.get("mntc") or 0) <= 0:
        out["reason"] = "No-trade clause — ask him to waive it"
    else:
        out["reason"] = "Modified no-trade clause — destination not on his list"
    return out


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------


def _ask_roll() -> float:
    return _random.random()


def _reask_after(win: Dict[str, Any]) -> str:
    floor = _add_days(win.get("today_iso") or "", REASK_MIN_DAYS)
    reopen = str(win.get("reopen_iso") or "")
    return max(floor, reopen) if floor and reopen else (floor or reopen)


def _player_entity(session: Any, player_id: str) -> Dict[str, Any]:
    ents = getattr(session, "universe_players", None)
    if isinstance(ents, dict):
        ent = ents.get(str(player_id))
        if isinstance(ent, dict):
            return ent
    return {}


def _apply_mood(session: Any, player_id: str, deltas: Dict[str, float]) -> List[Dict[str, Any]]:
    """Trust / morale cost on the player's universe profile, when one exists."""
    ent = _player_entity(session, player_id)
    if not ent or not deltas:
        return []
    out: List[Dict[str, Any]] = []
    try:
        from app.sim_engine.franchise.storyline_engine import _u_apply_profile_delta

        for key, delta in deltas.items():
            if delta:
                out.append(_u_apply_profile_delta(ent, f"state.{key}", float(delta)))
    except Exception:
        for key, delta in deltas.items():
            state = ent.setdefault("state", {})
            before = float(state.get(key, 55.0) or 55.0)
            after = max(0.0, min(100.0, before + float(delta)))
            state[key] = after
            out.append({"field": f"state.{key}", "before": before, "after": after, "delta": round(after - before, 2)})
    return out


def _broken_promises(session: Any, player_id: str) -> int:
    return sum(
        1
        for p in (getattr(session, "universe_promises", None) or [])
        if isinstance(p, dict)
        and str(p.get("player_id") or "") == str(player_id)
        and str(p.get("status") or "") == "broken"
    )


Factor = Dict[str, Any]


def _factor(key: str, delta: float, yes: str = "", no: str = "") -> Optional[Factor]:
    """One thing on his mind. ``yes`` / ``no`` is how it reads when it helps / hurts."""
    if abs(delta) < 0.01:
        return None
    text = yes if delta > 0 else no
    return {"key": key, "delta": round(float(delta), 3), "text": text} if text else None


def _num(d: Any, key: str, default: float) -> float:
    try:
        v = (d or {}).get(key)
        return float(default if v is None else v)
    except (TypeError, ValueError, AttributeError):
        return float(default)


def _relationship_factors(session: Any, player: Any, source_team: Any) -> List[Factor]:
    """How he feels about the club he is on today."""
    pid = str(getattr(player, "id", "") or "")
    ent = _player_entity(session, pid)
    state = dict(ent.get("state") or {})
    life = dict(ent.get("life") or {})
    who = dict(ent.get("personality") or {})
    out: List[Optional[Factor]] = []
    user_tid = str(getattr(session, "user_team_id", "") or "")
    if user_tid and _team_id(source_team) == user_tid and state:
        trust = _num(state, "gm_trust", 55)
        out.append(_factor("trust", (trust - 58.0) * 0.004, "trusts you", "doesn't trust you" if trust < 48 else "not sure about you yet"))
    if state:
        if _num(state, "morale", 60) <= 45:
            out.append(_factor("morale", 0.07, "unhappy where he is"))
        role = _num(state, "role_satisfaction", 60)
        if role <= 50:
            out.append(_factor("role_now", 0.04 + (50.0 - role) * 0.003, "wants a bigger role than he has here"))
        elif role >= 90:
            out.append(_factor("role_now", -0.04, no="likes his role here"))
    if who:
        loyal = _num(who, "loyalty", 82)
        out.append(_factor("loyalty", -max(-0.05, min(0.07, (loyal - 84.0) * 0.006)), "not sentimental about staying", "loyal to this club"))
    if life:
        roots = 0.5 * _num(life, "community_connection", 76) + 0.5 * _num(life, "city_attachment", 56)
        if roots >= 78:
            out.append(_factor("roots", -0.08, no="settled in the city"))
        elif roots <= 48:
            out.append(_factor("roots", 0.04, "never settled in the city"))
        kids = [k for k in (life.get("children") or []) if isinstance(k, dict) and str(k.get("age_bracket") or "") in ("school_age", "teen")]
        if kids and waiver_window(session)["phase"] == "in":
            out.append(_factor("kids", -0.05, no="kids are in the middle of a school year"))
        if _num(life, "relocation_strain", 0) >= 50:
            out.append(_factor("strain", -0.05, no="family is tired of moving"))
    if _broken_promises(session, pid):
        out.append(_factor("promises", -0.12, no="feels promises were broken"))
    if bool(getattr(player, "_trade_demand_active", False) or getattr(player, "trade_demand_active", False)):
        out.append(_factor("asked_out", 0.35, "has asked out"))
    return [f for f in out if f]


def _relationship_adjustment(session: Any, player: Any, source_team: Any) -> Tuple[float, List[str]]:
    """How the player's mood toward his current club shifts his willingness to move."""
    rows = _relationship_factors(session, player, source_team)
    rows.sort(key=lambda f: -abs(f["delta"]))
    return sum(f["delta"] for f in rows), [f["text"] for f in rows]


def _player_age(player: Any) -> int:
    try:
        ident = getattr(player, "identity", None)
        return int(getattr(ident, "age", None) or getattr(player, "age", 28) or 28)
    except Exception:
        return 28


_CANADA = frozenset({"MTL", "OTT", "TOR", "WPG", "CGY", "EDM", "VAN"})
_STAGE = ("contend", "emerging", "bubble", "retool", "rebuild", "tank")


def _abbr_of(team: Any) -> str:
    return str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or "").upper()


def _points_pct(team: Any, ctx: Dict[str, Any]) -> Optional[float]:
    """This season's points percentage once ten games are in, else None."""
    st = ctx.get("standings")
    rec = (getattr(st, "records", None) or {}).get(_team_id(team)) if st is not None and team is not None else None
    try:
        gp = int(getattr(rec, "gp", 0) or 0)
        if gp < 10:
            return None
        return float(getattr(rec, "points", None) or getattr(rec, "pts", 0) or 0) / (2.0 * gp)
    except (TypeError, ValueError):
        return None


def _ovr99(player: Any) -> float:
    try:
        fn = getattr(player, "ovr", None)
        v = float(fn() if callable(fn) else fn or 0.0)
        return v * 99.0 if v <= 1.5 else v
    except Exception:
        return 0.0


def _bucket(player: Any) -> str:
    pos = getattr(getattr(player, "identity", None), "position", None) or getattr(player, "position", "")
    pos = str(getattr(pos, "value", pos) or "").upper()
    return "G" if pos.startswith("G") else "D" if pos in ("D", "LD", "RD") else "F"


def _depth_rank(player: Any, team: Any) -> Optional[int]:
    """Where he would sit on that club's depth chart at his position (1 = the best man)."""
    b, mine, pid = _bucket(player), _ovr99(player), str(getattr(player, "id", "") or "")
    same = [p for p in list(getattr(team, "roster", None) or []) if str(getattr(p, "id", "") or "") != pid and _bucket(p) == b]
    return 1 + sum(1 for p in same if _ovr99(p) > mine) if same else None


def _job(bucket: str, rank: int) -> Tuple[int, str]:
    """(tier, words) for a depth-chart spot. Tier 0 is the best job."""
    if bucket == "G":
        return (0, "the starter's net") if rank <= 1 else (2, "a backup's job")
    size = 2 if bucket == "D" else 3
    tier = min(3, (rank - 1) // size)
    noun = "pair" if bucket == "D" else "line"
    return tier, ("a top-%s job" % noun, "a second-%s job" % noun, "a third-%s job" % noun, "a depth role")[tier]


def _played_for(player: Any, team: Any) -> int:
    name = str(getattr(team, "name", "") or "").lower()
    city = str(getattr(team, "city", "") or "").lower()
    ab = _abbr_of(team)
    stats = getattr(player, "career_stats", None)
    rows = stats.get("seasons") if isinstance(stats, dict) else None
    n = 0
    for r in rows or []:
        if not isinstance(r, dict) or str(r.get("league") or "NHL").upper() != "NHL":
            continue
        t = str(r.get("team") or "").lower()
        if (ab and str(r.get("team_abbrev") or "").upper() == ab) or (name and t and (t == name or (city and city in t and t.endswith(name)))):
            n += 1
    return n


def _club_draw(player: Any, team: Any, ctx: Dict[str, Any]) -> float:
    """A small, steady personal feeling about one club. Different for every player, club and window."""
    from app.sim_engine.trades.trade_rules import _stable_unit_roll

    key = f"draw|{getattr(player, 'id', '')}|{ctx.get('season_year', '')}|{ctx.get('clause_window_key', '')}|{_team_id(team)}"
    return (_stable_unit_roll(key) - 0.5) * 0.16


def leaving_factors(player: Any, *, source_team: Any, context: Optional[Dict[str, Any]] = None) -> List[Factor]:
    """Reasons to go or stay that have nothing to do with which club is asking."""
    ctx = context or {}
    session = ctx.get("session")
    age = _player_age(player)
    out: List[Optional[Factor]] = []
    pct = _points_pct(source_team, ctx) if source_team is not None else None
    hurry = 1.4 if age >= 31 else 1.0 if age >= 27 else 0.7
    if pct is not None:
        out.append(_factor("club_form", max(-0.14, min(0.14, (0.54 - pct) * 0.8)) * hurry, "your club is losing", "your club is winning"))
    window = str(getattr(source_team, "gm_window", None) or getattr(source_team, "window", "") or "").lower()
    if ("rebuild" in window or "tank" in window) and age >= 28:
        out.append(_factor("club_stage", 0.08 * hurry, "doesn't have time for a rebuild"))
    c = getattr(player, "contract", None)
    get = (lambda k: c.get(k)) if isinstance(c, dict) else (lambda k: getattr(c, k, None))
    try:
        left, total = int(get("years_remaining") or 0), int(get("years") or 0)
    except (TypeError, ValueError):
        left = total = 0
    if left == 1:
        out.append(_factor("term", 0.05, "deal is up this summer, so he'll listen"))
    elif left >= 5 and left >= total:
        out.append(_factor("term", -0.10, no="just signed here to stay"))
    if session is not None:
        days = ctx.get("days_to_deadline")
        try:
            if left == 1 and days is not None and 0 <= int(days) <= 14 and pct is not None and pct < 0.52:
                out.append(_factor("deadline", 0.08, "wants a playoff run before the deadline"))
        except (TypeError, ValueError):
            pass
    return [f for f in out if f]


def club_factors(player: Any, *, source_team: Any, destination_team: Any, context: Optional[Dict[str, Any]] = None) -> List[Factor]:
    """What he thinks of one club: winning, the job, the city, home, old friends."""
    ctx = context or {}
    session = ctx.get("session")
    pid = str(getattr(player, "id", "") or "")
    who = dict((_player_entity(session, pid) if session is not None else {}).get("personality") or {})
    age = _player_age(player)
    hunger = 1.0 + max(-0.4, min(0.4, (_num(who, "competitiveness", 84) - 84.0) * 0.04))
    if age >= 31:
        hunger *= 1.35
    elif age <= 25:
        hunger *= 0.75
    out: List[Optional[Factor]] = []

    window = str(getattr(destination_team, "gm_window", None) or getattr(destination_team, "window", "") or "").lower()
    stage = next((k for k in _STAGE if k in window), "")
    move = {"contend": 0.14, "emerging": 0.05, "bubble": 0.02, "retool": -0.02, "rebuild": -0.15, "tank": -0.18}.get(stage, 0.0)
    out.append(_factor("stage", move * hunger, "they can win now" if stage == "contend" else "they're on the way up", "they're rebuilding"))
    pct, mine = _points_pct(destination_team, ctx), _points_pct(source_team, ctx) if source_team is not None else None
    if pct is not None:
        gap = pct - (mine if mine is not None else 0.54)
        out.append(_factor("form", max(-0.14, min(0.14, gap * 0.55)) * hunger, "better record than yours", "worse record than yours"))
    else:
        gap = _team_strength_proxy(destination_team, ctx) - (_team_strength_proxy(source_team, ctx) if source_team is not None else 0.48)
        out.append(_factor("form", max(-0.12, min(0.12, gap * 0.5)) * hunger, "a stronger roster than yours", "a weaker roster than yours"))

    b = _bucket(player)
    there = _depth_rank(player, destination_team)
    here = _depth_rank(player, source_team) if source_team is not None else None
    if there is not None:
        tier, words = _job(b, there)
        now = _job(b, here)[0] if here is not None else 1
        out.append(_factor("job", max(-0.18, min(0.14, (now - tier) * 0.07 + (0.02 if tier == 0 else -0.03 if tier >= 2 else 0.0))),
                           f"he'd get {words}", f"he'd drop to {words}" if tier > now else f"he'd only get {words}"))

    market = _market_size(destination_team)
    spotlight = _num(who, "media_savvy", 57)
    if market == "large":
        out.append(_factor("market", 0.07 if spotlight >= 50 else -0.05, "likes the big market", "doesn't want the spotlight"))
    elif market == "small":
        out.append(_factor("market", -0.08 if spotlight >= 50 else 0.03, "likes a quiet market", "not keen on a small market"))

    ident = getattr(player, "identity", None)
    born = str(getattr(ident, "birth_city", "") or "").strip().lower()
    country = str(getattr(ident, "birth_country", "") or "").strip().lower()
    city = str(getattr(destination_team, "city", "") or "").strip().lower()
    family = 1.4 if age >= 30 or _num(who, "family_orientation", 57) >= 80 else 1.0
    if born and city and (born == city or city in born):
        out.append(_factor("home", 0.16 * family, "it's his home town"))
    elif country in ("canada", "can", "ca") and _abbr_of(destination_team) in _CANADA and _abbr_of(source_team) not in _CANADA:
        out.append(_factor("home", 0.05 * family, "it would take him back to Canada"))
    elif country in ("usa", "us", "united states") and _abbr_of(source_team) in _CANADA and _abbr_of(destination_team) not in _CANADA:
        out.append(_factor("home", 0.05 * family, "it would take him back to the States"))
    if _played_for(player, destination_team):
        out.append(_factor("before", 0.07, "he has played there before"))
    draw = _club_draw(player, destination_team, ctx)
    out.append(_factor("draw", draw, "he has friends in that room", "bad feeling about that club"))
    return [f for f in out if f]


def waive_outlook(
    player: Any,
    *,
    source_team: Any,
    destination_team: Any = None,
    context: Optional[Dict[str, Any]] = None,
    rel_adj: float = 0.0,
    leaving: Optional[List[Factor]] = None,
) -> Dict[str, Any]:
    """Chance he says yes, and what is behind it (biggest reason first)."""
    clause = _clause_summary(player)
    factors = list(leaving) if leaving is not None else leaving_factors(player, source_team=source_team, context=context)
    if destination_team is not None:
        factors += club_factors(player, source_team=source_team, destination_team=destination_team, context=context)
    chance = 0.37 + sum(f["delta"] for f in factors) + float(rel_adj or 0.0)
    if clause.get("nmc"):
        chance *= NMC_CHANCE_SCALE
    factors.sort(key=lambda f: -abs(f["delta"]))
    return {"chance": max(0.03, min(0.92, chance)), "factors": factors}


def destination_chance(
    player: Any,
    *,
    source_team: Any,
    destination_team: Any = None,
    context: Optional[Dict[str, Any]] = None,
    rel_adj: float = 0.0,
) -> float:
    """Probability-scale willingness to waive for this destination (None = any fair trade)."""
    return float(waive_outlook(
        player, source_team=source_team, destination_team=destination_team, context=context, rel_adj=rel_adj,
    )["chance"])


def _with_session(session: Any, context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    ctx = dict(context or {})
    ctx.setdefault("session", session)
    ctx.setdefault("standings", getattr(session, "standings", None))
    ctx.setdefault("season_year", getattr(session, "season_calendar_year", None))
    ctx.setdefault("clause_window_key", waiver_window(session)["key"])
    return ctx


def preview_waiver_chance(session: Any, player: Any, source_team: Any, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read-only odds for a general (any-destination) waiver ask, with the reasons."""
    ctx = _with_session(session, context)
    rel = _relationship_factors(session, player, source_team)
    leaving = leaving_factors(player, source_team=source_team, context=ctx)
    bonus = _leak_bonus(session, str(getattr(player, "id", "") or ""))
    out = waive_outlook(player, source_team=source_team, context=ctx, rel_adj=sum(f["delta"] for f in rel) + bonus, leaving=leaving)
    factors = sorted([*rel, *leaving, *([_factor("leak", bonus, "read that he isn't in your plans")] if bonus >= 0.01 else [])], key=lambda f: -abs(f["delta"]))
    return {"chance": round(out["chance"], 3), "notes": [f["text"] for f in factors[:4]], "factors": factors}


def _leak_bonus(session: Any, player_id: str) -> float:
    """A media leak ("not in our plans") pushes him toward waiving."""
    try:
        from services.gm_powers import ntc_leak_bonus

        return float(ntc_leak_bonus(session, player_id))
    except Exception:
        return 0.0


def _things_changed(session: Any, player_id: str, row: Dict[str, Any], dest: Optional[str], today: str) -> bool:
    """He said no, but the season has moved since: his odds are clearly better now."""
    before = row.get("chance")
    asked = str(row.get("iso") or "")
    if before is None or not today or today < (_add_days(asked, CHANGED_MIND_DAYS) or "9999"):
        return False
    clubs = getattr(session, "team_by_id", None) or {}
    club = clubs.get(str(getattr(session, "user_team_id", "") or ""))
    player = next((p for p in list(getattr(club, "roster", None) or []) if str(getattr(p, "id", "") or "") == str(player_id)), None)
    if player is None:
        return False
    ctx = _with_session(session, None)
    adj, _ = _relationship_adjustment(session, player, club)
    now = destination_chance(
        player, source_team=club, destination_team=clubs.get(str(dest)) if dest else None,
        context=ctx, rel_adj=adj + _leak_bonus(session, player_id),
    )
    return now >= float(before) + CHANGED_MIND_GAIN


def ask_status(
    session: Any,
    player_id: str,
    destination_team_id: Optional[str] = None,
    *,
    source_team_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Can the GM ask this player (again) right now? Explains why not."""
    migrate_consent_store(session)
    win = waiver_window(session)
    pid = str(player_id or "")
    dest = str(destination_team_id or "") or None
    entry = active_consent(session, pid, source_team_id=source_team_id)
    entry_is_any = entry is not None and not entry.get("allowed_team_ids") and not entry.get("destination_team_id")
    if entry is not None and (
        (dest is None and entry_is_any)
        or (dest is not None and consent_allows(entry, dest, window_key=win["key"], source_team_id=source_team_id))
    ):
        return {
            "can_ask": False,
            "status": "granted",
            "reason": f"Already agreed — waiver on file until {entry.get('expires_label') or win['ends_label']}",
            "reask_after_iso": None,
            "window_key": win["key"],
        }
    book = _ask_store(session).get(pid) or {}
    hist = list(book.get("history") or [])
    today = str(win.get("today_iso") or "")
    in_window = [h for h in hist if str(h.get("window_key") or "") == win["key"]]
    # A club he turned down while saying yes to others ("partial") blocks only that club.
    declines_now = [
        h for h in in_window
        if not h.get("accepted") and not h.get("partial")
        and not _things_changed(session, pid, h, str(h.get("destination_team_id") or "") or None, today)
    ]
    blocking: List[Dict[str, Any]] = []
    for h in hist:
        if h.get("accepted"):
            continue
        h_list = [str(x) for x in (h.get("destination_team_ids") or []) if str(x)]
        h_dest = str(h.get("destination_team_id") or "") or None
        if h_list:
            same_question = dest is not None and dest in h_list
        elif h.get("partial"):
            same_question = dest is not None and h_dest == dest
        else:
            same_question = h_dest is None or dest is None or h_dest == dest
        if same_question and _things_changed(session, pid, h, dest or h_dest, today):
            continue
        same_window = str(h.get("window_key") or "") == win["key"]
        reask = str(h.get("reask_after_iso") or "")
        too_soon = bool(reask and today and today < reask)
        if same_question and (same_window or too_soon):
            blocking.append(h)
    if len(declines_now) >= MAX_DECLINES_PER_WINDOW and not blocking:
        blocking = declines_now
    if blocking:
        reask = max(str(h.get("reask_after_iso") or "") for h in blocking) or win["reopen_iso"]
        return {
            "can_ask": False,
            "status": "declined",
            "reason": f"Already asked — he said no (re-ask after {format_iso_label(reask)})",
            "reask_after_iso": reask,
            "reask_after_label": format_iso_label(reask),
            "window_key": win["key"],
        }
    return {
        "can_ask": True,
        "status": "none",
        "reason": "",
        "reask_after_iso": None,
        "window_key": win["key"],
        "asks_this_window": len(in_window),
    }


def _window_snapshot(session: Any, player: Any, source_team: Any, win: Dict[str, Any]) -> Dict[str, Any]:
    """Mood snapshot, fixed at the first ask of the window."""
    pid = str(getattr(player, "id", "") or "")
    book = _ask_store(session).setdefault(pid, {"history": [], "windows": {}})
    wins = book.setdefault("windows", {})
    snap = wins.get(win["key"])
    if isinstance(snap, dict) and "roll" in snap:
        return snap
    rel_adj, notes = _relationship_adjustment(session, player, source_team)
    snap = {
        "roll": round(_ask_roll(), 6),
        "rel_adj": round(rel_adj, 4),
        "notes": notes,
        "asks": 0,
    }
    wins[win["key"]] = snap
    return snap


def _reason(accepted: bool, outlook: Dict[str, Any]) -> Tuple[str, str]:
    """The biggest thing behind this answer, in plain words."""
    side = [f for f in (outlook.get("factors") or []) if (f["delta"] > 0) == bool(accepted)]
    texts = [f["text"] for f in side[:2]]
    if not texts:
        texts = ["only for the right club"] if accepted else ["wants to stay where he is"]
    code = str(side[0]["key"]) if side else ("fresh_start" if accepted else "desire_to_stay")
    text = " and ".join(texts)
    return code, text[:1].upper() + text[1:]


def request_clause_waiver(
    session: Any,
    player: Any,
    *,
    source_team: Any,
    destination_team: Any = None,
    origin: str = "trade_hub",
    team_by_id: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
    apply_mood: bool = True,
) -> Dict[str, Any]:
    """Ask a protected player to waive. A fresh chance each ask; a "no" locks the re-ask.

    ``destination_team=None`` is a general ask (meetings): yes means any team for a full
    NTC / NMC, or a list of acceptable teams for a modified NTC.
    """
    migrate_consent_store(session)
    win = waiver_window(session)
    pid = str(getattr(player, "id", "") or "")
    pname = player_display_name(player)
    src_id = _team_id(source_team)
    dest_id = _team_id(destination_team) if destination_team is not None else None
    clause = _clause_summary(player)
    label = str(clause.get("label") or "None")
    base = {
        "player_id": pid,
        "player_name": pname,
        "clause_label": label,
        "source_team_id": src_id,
        "destination_team_id": dest_id,
        "window_key": win["key"],
        "origin": origin,
    }
    if label == "None":
        return {**base, "ok": True, "accepted": True, "can_request": False, "reason": "No trade protection — no waiver required.", "reason_code": "no_ntc", "accept_chance": 1.0, "value_penalty_pct": 0.0}
    approved = [str(t) for t in (clause.get("approved_destinations") or [])]
    if dest_id and not clause.get("nmc") and int(clause.get("mntc") or 0) > 0 and _dest_on_list(dest_id, approved):
        return {**base, "ok": True, "accepted": True, "can_request": False, "reason": "Destination is already on his approved list.", "reason_code": "mntc_approved", "accept_chance": 1.0, "value_penalty_pct": 0.0}

    status = ask_status(session, pid, dest_id, source_team_id=src_id)
    if not status["can_ask"]:
        entry = active_consent(session, pid, source_team_id=src_id) if status["status"] == "granted" else None
        return {
            **base,
            "ok": status["status"] == "granted",
            "accepted": status["status"] == "granted",
            "blocked": status["status"] != "granted",
            "cached": True,
            "can_request": False,
            "reason": status["reason"],
            "reason_code": "already_granted" if status["status"] == "granted" else "already_asked",
            "reask_after_iso": status.get("reask_after_iso"),
            "reask_after_label": status.get("reask_after_label"),
            "consent": dict(entry) if entry else None,
            "value_penalty_pct": float((entry or {}).get("value_penalty_pct") or 0.0),
        }

    ctx = _with_session(session, context)
    snap = _window_snapshot(session, player, source_team, win)
    roll = round(_ask_roll(), 6)
    # His mood is read on the day you ask, not frozen at the first ask of the window.
    rel = _relationship_factors(session, player, source_team)
    rel_adj = sum(f["delta"] for f in rel) + _leak_bonus(session, pid)
    outlook = waive_outlook(player, source_team=source_team, destination_team=destination_team, context=ctx, rel_adj=rel_adj)
    outlook["factors"] = sorted([*outlook["factors"], *rel], key=lambda f: -abs(f["delta"]))
    chance = float(outlook["chance"])
    accepted = roll < chance
    named: List[str] = []
    if not accepted and dest_id is None and roll < chance + COUNTER_MARGIN:
        # Close to a yes: he won't go just anywhere, but he will name a few clubs.
        clubs = team_by_id or ctx.get("team_by_id") or {}
        named = _named_clubs(player, source_team, clubs, ctx, rel_adj)
        accepted = bool(named)
    code, reason = _reason(accepted, outlook)

    # Mood cost — every ask spends goodwill; repeated asks in a window spend more.
    asks_before = int(snap.get("asks") or 0)
    snap["asks"] = asks_before + 1
    mood: Dict[str, float] = {"gm_trust": -ASK_TRUST_COST - (REPEAT_ASK_TRUST_COST * asks_before)}
    if accepted:
        mood["gm_trust"] += ACCEPT_TRUST_GAIN
    else:
        mood["gm_trust"] -= DECLINE_TRUST_COST
        mood["morale"] = -DECLINE_MORALE_COST
    mood_receipts = _apply_mood(session, pid, mood) if apply_mood else []

    reask = None if accepted else _reask_after(win)
    _ask_store(session).setdefault(pid, {"history": [], "windows": {}}).setdefault("history", []).append({
        "window_key": win["key"],
        "season_year": win["season_year"],
        "iso": win["today_iso"],
        "cursor": int(getattr(session, "calendar_cursor", 0) or 0),
        "destination_team_id": dest_id,
        "accepted": bool(accepted),
        "origin": origin,
        "reason": reason,
        "reask_after_iso": reask,
        "chance": round(chance, 3),
    })

    consent: Optional[Dict[str, Any]] = None
    if accepted:
        store = _consent_store(session)
        prev = active_consent(session, pid, source_team_id=src_id)
        if dest_id:
            allowed = list((prev or {}).get("allowed_team_ids") or [])
            if prev is not None and not allowed:
                scope, allowed = "any", []
            else:
                scope = "teams"
                if dest_id not in allowed:
                    allowed.append(dest_id)
        elif named:
            scope, allowed = "teams", list(dict.fromkeys([*((prev or {}).get("allowed_team_ids") or []), *named]))
        elif int(clause.get("mntc") or 0) > 0 and not clause.get("nmc"):
            # Modified NTC (a list clause): a general yes names the clubs he would accept.
            scope, allowed = "teams", _acceptable_teams(player, source_team, team_by_id or ctx.get("team_by_id") or {}, ctx, roll, rel_adj, approved)
        else:
            scope, allowed = "any", []
        consent = {
            "player_id": pid,
            "player_name": pname,
            "clause_label": label,
            "accepted": True,
            "status": "granted",
            "scope": scope,
            "allowed_team_ids": allowed,
            "destination_team_id": allowed[0] if scope == "teams" and len(allowed) == 1 else None,
            "source_team_id": src_id,
            "season_year": win["season_year"],
            "window_key": win["key"],
            "granted_iso": win["today_iso"],
            "expires_iso": win["ends_iso"],
            "expires_label": win["ends_label"],
            "origin": origin,
            "reason": reason,
            "reason_code": code,
            "value_penalty_pct": WAIVED_VALUE_PENALTY_PCT,
        }
        store[pid] = consent
    _bump_revision(session)

    told: Dict[str, Any] = {}
    if named:
        clubs = team_by_id or ctx.get("team_by_id") or {}
        told["message"] = f"{pname} won't go just anywhere, but he will go to {', '.join(_abbr_of(clubs.get(t)) or t for t in named)}. That stands until {win['ends_label']}."
    return {
        **base,
        **told,
        "ok": True,
        "accepted": bool(accepted),
        "can_request": True,
        "cached": False,
        "blocked": False,
        "reason": reason,
        "reason_code": code,
        "accept_chance": round(chance, 3),
        "roll": round(roll, 4),
        "named_team_ids": named,
        "factors": outlook["factors"][:6],
        "consent": dict(consent) if consent else None,
        "reask_after_iso": reask,
        "reask_after_label": format_iso_label(reask) if reask else None,
        "expires_iso": win["ends_iso"] if accepted else None,
        "expires_label": win["ends_label"] if accepted else None,
        "mood": mood_receipts,
        "value_penalty_pct": WAIVED_VALUE_PENALTY_PCT if accepted else 0.0,
        "value_note": (
            f"Clause waived until {win['ends_label']} — trade value slightly reduced"
            if accepted
            else f"{label} stays in force — re-ask after {format_iso_label(reask)}"
        ),
    }


def request_clause_waiver_list(
    session: Any,
    player: Any,
    *,
    source_team: Any,
    destination_team_ids: Iterable[Any],
    team_by_id: Dict[str, Any],
    origin: str = "trade_hub_list",
    context: Optional[Dict[str, Any]] = None,
    apply_mood: bool = True,
) -> Dict[str, Any]:
    """One ask covering several clubs. Each club gets its own chance, but the player
    hears one request: one
    trust cost, and a "no" to some clubs does not shut down asks about the others.
    """
    migrate_consent_store(session)
    win = waiver_window(session)
    pid = str(getattr(player, "id", "") or "")
    pname = player_display_name(player)
    src_id = _team_id(source_team)
    clause = _clause_summary(player)
    label = str(clause.get("label") or "None")
    ids = [str(t) for t in dict.fromkeys(str(x) for x in (destination_team_ids or [])) if str(t) and str(t) != src_id and str(t) in (team_by_id or {})]
    base = {
        "player_id": pid,
        "player_name": pname,
        "clause_label": label,
        "source_team_id": src_id,
        "destination_team_ids": ids,
        "window_key": win["key"],
        "origin": origin,
    }
    if label == "None":
        return {**base, "ok": True, "accepted": True, "asked": False, "message": f"{pname} has no trade protection — no waiver required."}
    if not ids:
        return {**base, "ok": False, "accepted": False, "asked": False, "message": "Pick at least one club."}

    approved = [str(t) for t in (clause.get("approved_destinations") or [])]
    already_ok: List[str] = []
    blocked: List[Dict[str, Any]] = []
    to_ask: List[str] = []
    for tid in ids:
        if not clause.get("nmc") and int(clause.get("mntc") or 0) > 0 and _dest_on_list(tid, approved):
            already_ok.append(tid)
            continue
        st = ask_status(session, pid, tid, source_team_id=src_id)
        if st["status"] == "granted":
            already_ok.append(tid)
        elif not st["can_ask"]:
            blocked.append({"team_id": tid, "reason": st.get("reason") or "", "reask_after_label": st.get("reask_after_label")})
        else:
            to_ask.append(tid)
    if not to_ask:
        msg = (
            f"{pname} already approved every club you picked."
            if already_ok and not blocked
            else (blocked[0]["reason"] if blocked else "Nothing to ask.")
        )
        return {
            **base, "ok": bool(already_ok and not blocked), "accepted": bool(already_ok and not blocked), "asked": False,
            "already_ok_team_ids": already_ok, "blocked": blocked, "accepted_team_ids": [], "declined_team_ids": [],
            "message": msg,
        }

    ctx = _with_session(session, context)
    snap = _window_snapshot(session, player, source_team, win)
    rel = _relationship_factors(session, player, source_team)
    rel_adj = sum(f["delta"] for f in rel) + _leak_bonus(session, pid)
    leaving = leaving_factors(player, source_team=source_team, context=ctx)
    accepted_ids: List[str] = []
    declined_ids: List[str] = []
    odds: Dict[str, float] = {}
    answers: List[Dict[str, Any]] = []
    for tid in to_ask:
        dest = team_by_id.get(tid)
        roll = _ask_roll()
        outlook = waive_outlook(player, source_team=source_team, destination_team=dest, context=ctx, rel_adj=rel_adj, leaving=leaving)
        chance = float(outlook["chance"])
        yes = roll < chance
        odds[tid] = round(chance, 3)
        (accepted_ids if yes else declined_ids).append(tid)
        # Judge the club first; his feelings about leaving are the same for all of them.
        own = [f for f in outlook["factors"] if f not in leaving]
        side = [f for f in own if (f["delta"] > 0) == yes]
        why = _reason(yes, {"factors": side or [*rel, *leaving]})
        answers.append({"team_id": tid, "accepted": yes, "chance": round(chance, 3), "reason_code": why[0], "reason": why[1]})

    any_yes = bool(accepted_ids)
    asks_before = int(snap.get("asks") or 0)
    snap["asks"] = asks_before + 1
    mood: Dict[str, float] = {"gm_trust": -ASK_TRUST_COST - (REPEAT_ASK_TRUST_COST * asks_before)}
    if any_yes:
        mood["gm_trust"] += ACCEPT_TRUST_GAIN
    else:
        mood["gm_trust"] -= DECLINE_TRUST_COST
        mood["morale"] = -DECLINE_MORALE_COST
    mood_receipts = _apply_mood(session, pid, mood) if apply_mood else []

    first_yes = next((a for a in answers if a["accepted"]), {})
    first_no = next((a for a in answers if not a["accepted"]), {})
    yes_code, yes_reason = str(first_yes.get("reason_code") or ""), str(first_yes.get("reason") or "")
    no_reason = str(first_no.get("reason") or "")
    reask = _reask_after(win) if declined_ids else None
    book = _ask_store(session).setdefault(pid, {"history": [], "windows": {}}).setdefault("history", [])
    stamp = {
        "window_key": win["key"],
        "season_year": win["season_year"],
        "iso": win["today_iso"],
        "cursor": int(getattr(session, "calendar_cursor", 0) or 0),
        "origin": origin,
    }
    if any_yes:
        book.append({**stamp, "destination_team_ids": list(accepted_ids), "accepted": True, "reason": yes_reason})
        for tid in declined_ids:
            book.append({**stamp, "destination_team_id": tid, "accepted": False, "partial": True, "reason": no_reason, "reask_after_iso": reask, "chance": odds.get(tid)})
    else:
        book.append({**stamp, "destination_team_id": None, "destination_team_ids": list(declined_ids), "accepted": False, "reason": no_reason, "reask_after_iso": reask, "chance": max(odds.values() or [0.0])})

    consent: Optional[Dict[str, Any]] = None
    if any_yes:
        prev = active_consent(session, pid, source_team_id=src_id)
        allowed = list((prev or {}).get("allowed_team_ids") or [])
        if (prev or {}).get("destination_team_id") and str(prev["destination_team_id"]) not in allowed:
            allowed.append(str(prev["destination_team_id"]))
        for tid in accepted_ids:
            if tid not in allowed:
                allowed.append(tid)
        consent = {
            "player_id": pid,
            "player_name": pname,
            "clause_label": label,
            "accepted": True,
            "status": "granted",
            "scope": "teams",
            "allowed_team_ids": allowed,
            "destination_team_id": allowed[0] if len(allowed) == 1 else None,
            "source_team_id": src_id,
            "season_year": win["season_year"],
            "window_key": win["key"],
            "granted_iso": win["today_iso"],
            "expires_iso": win["ends_iso"],
            "expires_label": win["ends_label"],
            "origin": origin,
            "reason": yes_reason,
            "reason_code": yes_code,
            "value_penalty_pct": WAIVED_VALUE_PENALTY_PCT,
        }
        _consent_store(session)[pid] = consent
    _bump_revision(session)

    def _names(tids: List[str]) -> str:
        out = []
        for t in tids:
            tm = team_by_id.get(t)
            out.append(str(getattr(tm, "abbreviation", None) or getattr(tm, "abbr", None) or getattr(tm, "name", None) or t))
        return ", ".join(out)

    if any_yes and declined_ids:
        message = f"{pname} will waive his {label} for {_names(accepted_ids)} — but not {_names(declined_ids)}. {no_reason}."
    elif any_yes:
        message = f"{pname} will waive his {label} for {_names(accepted_ids)}. {yes_reason}."
    else:
        message = f"{pname} won't waive his {label} for {_names(declined_ids)}. {no_reason}. Ask again after {format_iso_label(reask or '')}."
    return {
        **base,
        "ok": True,
        "asked": True,
        "accepted": any_yes,
        "accepted_team_ids": accepted_ids,
        "declined_team_ids": declined_ids,
        "already_ok_team_ids": already_ok,
        "blocked": blocked,
        "odds": odds,
        "answers": answers,
        "reason": yes_reason if any_yes else no_reason,
        "consent": dict(consent) if consent else None,
        "reask_after_iso": reask,
        "reask_after_label": format_iso_label(reask) if reask else None,
        "expires_label": win["ends_label"] if any_yes else None,
        "mood": mood_receipts,
        "message": message,
    }


def _named_clubs(player: Any, source_team: Any, clubs: Dict[str, Any], ctx: Dict[str, Any], rel_adj: float) -> List[str]:
    """The one to four clubs he would go to when "anywhere" is a no."""
    src = _team_id(source_team)
    leaving = leaving_factors(player, source_team=source_team, context=ctx)
    rows = []
    for tid, team in (clubs or {}).items():
        if str(tid) == src or team is None:
            continue
        out = waive_outlook(player, source_team=source_team, destination_team=team, context=ctx, rel_adj=rel_adj, leaving=leaving)
        rows.append((float(out["chance"]), str(tid)))
    rows.sort(reverse=True)
    most = 2 + int(_ask_roll() * 3)
    return [tid for ch, tid in rows[:most] if ch >= 0.30]


def _acceptable_teams(
    player: Any,
    source_team: Any,
    team_by_id: Dict[str, Any],
    ctx: Dict[str, Any],
    roll: float,
    rel_adj: float,
    approved: List[str],
) -> List[str]:
    """Clubs a modified-NTC player would accept this window (his list), best first."""
    src_id = _team_id(source_team)
    scored: List[Tuple[float, str]] = []
    for tid, team in (team_by_id or {}).items():
        if str(tid) == src_id:
            continue
        scored.append((destination_chance(player, source_team=source_team, destination_team=team, context=ctx, rel_adj=rel_adj), str(tid)))
    scored.sort(reverse=True)
    pid = str(getattr(player, "id", "") or "")
    season = int(ctx.get("season_year", 2025) or 2025)
    window_key = str(ctx.get("clause_window_key") or f"{season}-in")
    ok = []
    for ch, tid in scored:
        team_roll = _ask_roll()
        if team_roll < ch:
            ok.append(tid)
    out = list(approved)
    for tid in ok:
        if tid not in out:
            out.append(tid)
    return out


def consent_status_for_player(
    session: Any,
    player: Any,
    *,
    source_team_id: str,
    destination_team_id: Optional[str] = None,
) -> Dict[str, Any]:
    """UI row: clause, consent status, expiry, and whether the Ask button is live."""
    clause = _clause_summary(player)
    label = str(clause.get("label") or "None")
    if label == "None":
        return {"clause_label": "None", "status": "none", "can_ask": False}
    pid = str(getattr(player, "id", "") or "")
    win = waiver_window(session)
    entry = active_consent(session, pid, source_team_id=source_team_id)
    status = ask_status(session, pid, destination_team_id, source_team_id=source_team_id)
    out: Dict[str, Any] = {
        "clause_label": label,
        "status": status["status"],
        "can_ask": bool(status["can_ask"]),
        "ask_block_reason": status.get("reason") or "",
        "reask_after_iso": status.get("reask_after_iso"),
        "reask_after_label": status.get("reask_after_label"),
        "window_key": win["key"],
        "window_label": win["label"],
    }
    if entry is not None:
        allowed = list(entry.get("allowed_team_ids") or [])
        allows_dest = consent_allows(entry, destination_team_id, window_key=win["key"], source_team_id=source_team_id) if destination_team_id else True
        out.update({
            "status": "granted" if allows_dest else "granted_other",
            "scope": entry.get("scope") or ("teams" if allowed else "any"),
            "allowed_team_ids": allowed,
            "expires_iso": entry.get("expires_iso"),
            "expires_label": entry.get("expires_label"),
            "origin": entry.get("origin"),
            "reason": entry.get("reason") or "",
            "summary": (
                f"Agreed to waive his {label} until {entry.get('expires_label') or win['ends_label']}"
                + ("" if not allowed else f" — {len(allowed)} approved club{'s' if len(allowed) != 1 else ''}")
            ),
        })
        if not allows_dest:
            out["can_ask"] = bool(status["can_ask"])
    elif status["status"] == "declined":
        out["summary"] = status["reason"]
    return out
