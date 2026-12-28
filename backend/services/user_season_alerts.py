"""Daily GM alerts for the user's club (cheap: one pass over ~23 players + 32 standings rows).

* Suspensions: a popup when one of the user's players is suspended, and when the
  suspension ends he is put back into the even-strength slot he held (or the best
  open / fill-in slot of his position) instead of silently staying a scratch.
* Playoff clinch: real mathematical clinch / elimination marks (x / y / z / p / e)
  for the standings tables, and a one-time popup when the user's club clinches.
* Trade deadline: alerts ~7 days and 1 day before the deadline. These interrupt
  week / month sims so the GM is not simmed straight past the deadline.

Entry point: ``after_user_day(session)`` (called once per simulated calendar day).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Sequence

log = logging.getLogger(__name__)

CLINCH_RANK = {"p": 4, "z": 3, "y": 2, "x": 1}
CLINCH_LABEL = {
    "p": "Clinched the Presidents' Trophy",
    "z": "Clinched first place in the conference",
    "y": "Clinched the division",
    "x": "Clinched a playoff spot",
    "e": "Eliminated from playoff contention",
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _iso_for(session: Any, idx: int) -> str:
    cal = getattr(session, "nhl_calendar", None) or []
    if 0 <= idx < len(cal) and isinstance(cal[idx], dict):
        row = cal[idx]
        return str(row.get("iso") or row.get("date") or "")[:10]
    return ""


def _story_day(ev: Dict[str, Any], today_iso: str) -> str:
    """"Since Nov 12" for the hub row; blank when the stamp is missing or later than today."""
    iso = str(ev.get("calendar_iso") or "")[:10]
    if len(iso) != 10 or (today_iso and iso > today_iso[:10]):
        return ""
    try:
        from datetime import date

        d = date.fromisoformat(iso)
    except ValueError:
        return ""
    return f"Since {d:%b} {d.day}"


def _user_team(session: Any) -> Any:
    by_id = getattr(session, "team_by_id", None) or {}
    uid = getattr(session, "user_team_id", None)
    return by_id.get(str(uid)) or by_id.get(uid)


def _team_abbr(team: Any) -> str:
    for attr in ("abbreviation", "abbr", "abbrev", "code"):
        v = getattr(team, attr, None)
        if v:
            return str(v)
    return ""


def _popup(session: Any, dedupe_key: str, payload: Dict[str, Any]) -> bool:
    keys = getattr(session, "shown_event_keys", None)
    if isinstance(keys, set) and dedupe_key in keys:
        return False
    from services.franchise_sim import _append_showcase_popup

    team = _user_team(session)
    body = {
        "kind": "breaking_news",
        "gm_alert": True,
        "team_id": str(getattr(session, "user_team_id", "") or ""),
        "team_abbr": _team_abbr(team) if team is not None else "",
        "calendar_iso": _iso_for(session, max(0, int(getattr(session, "calendar_cursor", 0) or 0) - 1)),
        **payload,
    }
    _append_showcase_popup(session, dedupe_key, body)
    try:
        notes = getattr(session, "notifications", None)
        if isinstance(notes, list):
            notes.append(str(payload.get("headline") or ""))
            if len(notes) > 400:
                del notes[: len(notes) - 400]
    except Exception:
        log.debug("notification append failed", exc_info=True)
    return True


# ---------------------------------------------------------------------------
# A4: suspensions
# ---------------------------------------------------------------------------

def _ids_of(player: Any) -> set:
    from services.lineup_integrity import canonical_id, player_key

    raw = str(getattr(player, "id", "") or "")
    out = {player_key(player), canonical_id(raw), raw}
    out.discard("")
    return out


def _restore_returning_player(session: Any, player: Any, entry: Dict[str, Any]) -> Optional[str]:
    """Put a player back into the saved sheet. Returns the slot label, or None."""
    from services.lineup_integrity import (
        fits_slot,
        is_available,
        mark_user_lines_changed,
        normalize_lines,
        index_roster,
        iter_slots,
        lookup_player,
        player_key,
        player_ovr,
        saved_even_strength,
        user_roster,
        _set_slot,
    )

    lines = saved_even_strength(session)
    if lines is None or not is_available(player):
        return None
    payload = normalize_lines(lines)
    mine = _ids_of(player)
    rows = list(iter_slots(payload, required_only=True))
    for row in rows:
        if row["player_id"] in mine:
            return row["label"]  # never left the sheet

    key = player_key(player)
    before_ids = set(entry.get("lineup_ids") or [])
    idx = index_roster(user_roster(session))
    target = None
    # 1. His own slot, whoever is filling in there now.
    for row in rows:
        if (
            row["group"] == entry.get("group")
            and row["unit_id"] == entry.get("unit_id")
            and row["slot"] == entry.get("slot")
            and fits_slot(player, row["slot"])
        ):
            target = row
            break
    # 2. Top-most empty slot of his position.
    if target is None:
        empties = [r for r in rows if not r["player_id"] and fits_slot(player, r["slot"])]
        if empties:
            target = min(empties, key=lambda r: r["index"])
    # 3. Weakest fill-in (someone not in the lineup when he was suspended).
    if target is None:
        fillins = []
        for r in rows:
            if not r["player_id"] or r["player_id"] in before_ids or not fits_slot(player, r["slot"]):
                continue
            occ = lookup_player(idx, r["player_id"])
            fillins.append((player_ovr(occ) if occ is not None else 0.0, r))
        if fillins:
            target = min(fillins, key=lambda t: t[0])[1]
    if target is None:
        return None

    _set_slot(payload, target["group"], target["unit_id"], target["slot"], key)
    block = dict((getattr(session, "lines", None) or {}).get("even_strength") or {})
    block["lines"] = payload
    history = list(block.get("integrity_log") or [])[-11:]
    history.append({
        "reason": "suspension_return",
        "vacated": [],
        "placed": [{"label": target["label"], "player_id": key, "player_name": entry.get("name") or ""}],
        "filled": [],
    })
    block["integrity_log"] = history
    block.setdefault("source", "user")
    session.lines["even_strength"] = block
    mark_user_lines_changed(session)
    return target["label"]


def _suspension_watch(session: Any) -> None:
    from services.lineup_integrity import (
        is_suspended,
        iter_slots,
        normalize_lines,
        player_key,
        player_name,
        saved_even_strength,
        user_roster,
    )

    roster = user_roster(session)
    watch: Dict[str, Dict[str, Any]] = dict(getattr(session, "_user_suspension_watch", None) or {})
    seen: set = set()
    changed = False
    for p in roster:
        key = player_key(p)
        if not key:
            continue
        seen.add(key)
        suspended = bool(is_suspended(p))
        if suspended and key not in watch:
            entry: Dict[str, Any] = {"name": player_name(p), "season": _season(session)}
            lines = saved_even_strength(session)
            if lines is not None:
                payload = normalize_lines(lines)
                rows = list(iter_slots(payload, required_only=True))
                entry["lineup_ids"] = [r["player_id"] for r in rows if r["player_id"]]
                mine = _ids_of(p)
                for r in rows:
                    if r["player_id"] in mine:
                        entry.update({"group": r["group"], "unit_id": r["unit_id"], "slot": r["slot"], "label": r["label"]})
                        break
                if not entry.get("slot"):
                    # The pregame check already took the player off the sheet: use the spot it noted.
                    noted = getattr(session, "_suspended_from_slot", None) or {}
                    entry.update(next((noted[i] for i in mine if i in noted), {}))
                    if entry.get("slot"):
                        holder = next((r["player_id"] for r in rows if (r["group"], r["unit_id"], r["slot"]) == (entry["group"], entry["unit_id"], entry["slot"])), "")
                        entry["replacement"] = next((player_name(q) for q in roster if holder and holder in _ids_of(q)), None)
            watch[key] = entry
            changed = True
            # Take him out of the lineup now and dress the best available replacement.
            try:
                from services.lineup_integrity import reconcile_user_lineup

                rep = reconcile_user_lineup(session, auto_fill=True, reason="suspension")
                filled = [f for f in (rep.get("filled") or []) if f.get("label") == entry.get("label")]
                if filled:
                    entry["replacement"] = filled[0].get("player_name")
            except Exception:
                log.exception("suspension lineup replace failed")
            try:
                from app.sim_engine.franchise.storyline_conduct import get_conduct_games_remaining

                games = int(get_conduct_games_remaining(p) or 0)
            except Exception:
                games = 0
            leave = str(getattr(p, "_world_conduct_status", "") or "") not in ("", "league_suspended") and bool(
                getattr(p, "_conduct_incident_id", None)
            )
            what = "placed on leave" if leave else "suspended"
            from app.sim_engine.franchise.conduct_incidents import suspension_story

            why = suspension_story(session, p)
            if not why["reason"]:
                why = {"reason": str(getattr(p, "_conduct_reason", "") or getattr(p, "_unavailable_reason", "") or ""), "detail": ""}
            span = f" for {games} game{'s' if games != 1 else ''}" if games > 0 else ""
            slot_txt = (
                f" {entry['replacement']} takes over at {entry['label']}."
                if entry.get("replacement") and entry.get("label")
                else (f" The spot at {entry['label']} has been filled." if entry.get("label") else "")
            )
            if games <= 1 and getattr(p, "_house_sit", False):
                p._house_sit = False                     # the GM sat him himself, a minute ago
                continue
            _popup(
                session,
                f"gm_susp:{key}:{_season(session)}:{int(getattr(session, 'calendar_cursor', 0) or 0)}",
                {
                    "source_label": "Discipline",
                    "theme": "warning",
                    "headline": f"{entry['name']} {what}{span}",
                    "facts": [f for f in (
                        {"label": "Why", "value": why["reason"]},
                        {"label": "Out", "value": span.replace(" for ", "")},
                        {"label": "Cap", "value": "His cap hit comes off your books" if getattr(p, "_unavailable_long", False) else "His cap hit still counts"},
                    ) if f["value"]],
                    "body": (
                        (f"{why['detail']} " if why["detail"] else "")
                        + f"They cannot dress until it ends.{slot_txt} "
                        "Your lines take them back in the same spot on their own."
                    ),
                    "player_id": str(getattr(p, "id", "") or ""),
                    "player_name": entry["name"],
                    "games_remaining": games,
                    "actions": [{"id": "lines", "label": "Edit Lines", "primary": True}],
                },
            )
        elif not suspended and key in watch:
            entry = watch.pop(key)
            changed = True
            label = None
            try:
                label = _restore_returning_player(session, p, entry)
                noted = dict(getattr(session, "_suspended_from_slot", None) or {})
                session._suspended_from_slot = {k: v for k, v in noted.items() if k not in _ids_of(p)}
            except Exception:
                log.exception("suspension return lineup restore failed")
            name = entry.get("name") or player_name(p)
            _popup(
                session,
                f"gm_susp_end:{key}:{_season(session)}:{int(getattr(session, 'calendar_cursor', 0) or 0)}",
                {
                    "source_label": "Discipline",
                    "theme": "positive",
                    "headline": f"{name} returns from suspension",
                    "body": (
                        f"{name} is eligible again and is back in the lineup at {label}."
                        if label
                        else f"{name} is eligible again. Every spot at that position is taken, so put them back in Edit Lines."
                    ),
                    "player_id": str(getattr(p, "id", "") or ""),
                    "player_name": name,
                    "actions": [{"id": "lines", "label": "Edit Lines"}],
                },
            )
    for key in [k for k in watch if k not in seen]:
        watch.pop(key, None)  # traded / sent down / released while suspended
        changed = True
    if changed or getattr(session, "_user_suspension_watch", None) is None:
        session._user_suspension_watch = watch


# ---------------------------------------------------------------------------
# A5: playoff clinch marks
# ---------------------------------------------------------------------------

def _spots_needed_threat(rows_conf: List[Dict[str, Any]], me: Dict[str, Any], ahead: Iterable[Dict[str, Any]]) -> bool:
    """True when ``me`` makes the playoffs even if every team in ``ahead`` finishes above it.

    NHL format per conference: top 3 of each division + the 2 best remaining (wild cards).
    Conferences that are too small or not split into divisions use top half (max 8).
    """
    ahead = list(ahead)
    divs: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows_conf:
        divs.setdefault(str(r.get("division") or ""), []).append(r)
    nhl_format = len(divs) >= 2 and all(d for d in divs) and all(len(v) >= 4 for v in divs.values())
    if not nhl_format:
        spots = min(8, max(1, len(rows_conf) // 2))
        return len(ahead) < spots
    my_div = str(me.get("division") or "")
    by_div: Dict[str, int] = {}
    for r in ahead:
        d = str(r.get("division") or "")
        by_div[d] = by_div.get(d, 0) + 1
    in_mine = by_div.get(my_div, 0)
    if in_mine < 3:
        return True
    wc_ahead = (in_mine - 3) + sum(max(0, n - 3) for d, n in by_div.items() if d != my_div)
    return wc_ahead < 2


def compute_clinch_marks(rows: Sequence[Dict[str, Any]], season_games: int) -> Dict[str, str]:
    """team_id -> mark ("p", "z", "y", "x", "e" or ""). Ties count against the team (conservative)."""
    games = int(season_games or 0)
    if games <= 0 or not rows:
        return {}
    data = []
    for r in rows:
        try:
            gp = int(r.get("gp") or 0)
            pts = int(r.get("pts") if r.get("pts") is not None else r.get("points") or 0)
        except (TypeError, ValueError):
            continue
        data.append({
            "team_id": str(r.get("team_id") or ""),
            "conference": str(r.get("conference") or ""),
            "division": str(r.get("division") or ""),
            "pts": pts,
            "max": pts + 2 * max(0, games - gp),
            "gp": gp,
        })
    if not data or all(d["gp"] <= 0 for d in data):
        return {}
    by_conf: Dict[str, List[Dict[str, Any]]] = {}
    for d in data:
        by_conf.setdefault(d["conference"], []).append(d)
    out: Dict[str, str] = {}
    for me in data:
        conf_rows = by_conf.get(me["conference"]) or []
        others = [o for o in conf_rows if o is not me]
        threats = [o for o in others if o["max"] >= me["pts"]]
        mark = ""
        if _spots_needed_threat(conf_rows, me, threats):
            mark = "x"
            if not any(o["max"] >= me["pts"] for o in others if o["division"] == me["division"]) and me["division"]:
                mark = "y"
            if not threats:
                mark = "z"
                if not any(o is not me and o["max"] >= me["pts"] for o in data):
                    mark = "p"
        else:
            sure_ahead = [o for o in others if o["pts"] > me["max"]]
            if not _spots_needed_threat(conf_rows, me, sure_ahead):
                mark = "e"
        out[me["team_id"]] = mark
    return out


def annotate_clinch_rows(rows: List[Dict[str, Any]], season_games: int) -> None:
    """Tag standings rows in place with ``clinch`` and ``clinched_playoff_spot``."""
    try:
        marks = compute_clinch_marks(rows, season_games)
    except Exception:
        log.debug("clinch marks failed", exc_info=True)
        return
    for r in rows:
        m = marks.get(str(r.get("team_id") or ""), "")
        r["clinch"] = m
        r["clinched_playoff_spot"] = m in CLINCH_RANK
        r["eliminated"] = m == "e"


def _season_games(session: Any) -> int:
    st = getattr(session, "standings", None)
    return int(getattr(st, "season_games", 0) or getattr(session, "games_per_team_schedule", 0) or 82)


def _standings_rows_for_clinch(session: Any) -> List[Dict[str, Any]]:
    st = getattr(session, "standings", None)
    recs = getattr(st, "records", None) or {}
    by_id = getattr(session, "team_by_id", None) or {}
    rows = []
    for tid, rec in recs.items():
        tm = by_id.get(tid) or by_id.get(str(tid))
        rows.append({
            "team_id": str(tid),
            "conference": str(getattr(rec, "conference", "") or getattr(tm, "conference", "") or ""),
            "division": str(getattr(rec, "division", "") or getattr(tm, "division", "") or ""),
            "gp": int(getattr(rec, "gp", 0) or 0),
            "pts": int(getattr(rec, "points", 0) or 0),
        })
    return rows


def _clinch_watch(session: Any) -> None:
    if str(getattr(session, "phase", "") or "") != "regular":
        return
    marks = compute_clinch_marks(_standings_rows_for_clinch(session), _season_games(session))
    uid = str(getattr(session, "user_team_id", "") or "")
    mark = marks.get(uid, "")
    if mark not in CLINCH_RANK:
        return
    season = _season(session)
    prev = dict(getattr(session, "_user_clinch_marks", None) or {})
    best_prev = str(prev.get(str(season)) or "")
    if CLINCH_RANK.get(best_prev, 0) >= CLINCH_RANK[mark]:
        return
    prev[str(season)] = mark
    session._user_clinch_marks = prev
    first = not best_prev
    team = _user_team(session)
    tname = str(getattr(team, "name", "") or "Your club")
    body = (
        f"{tname} have mathematically locked up a postseason berth. "
        "Whatever happens the rest of the way, there will be playoff hockey."
        if mark == "x" or first
        else f"{tname} just raised the bar: {CLINCH_LABEL[mark].lower()}."
    )
    if first and mark != "x":
        body += f" They also {CLINCH_LABEL[mark].lower()}."
    _popup(
        session,
        f"gm_clinch:{season}:{mark}",
        {
            "source_label": "Playoff Race",
            "theme": "positive",
            "headline": CLINCH_LABEL[mark] + "!" if first or mark != "x" else CLINCH_LABEL[mark],
            "body": body,
            "clinch": mark,
            "actions": [{"id": "standings", "label": "View Standings"}],
        },
    )


# ---------------------------------------------------------------------------
# A6: trade deadline approaching
# ---------------------------------------------------------------------------

def _deadline_watch(session: Any) -> None:
    if str(getattr(session, "phase", "") or "") not in ("regular", "preseason"):
        return
    from services.franchise_sim import _calendar_trade_deadline_index

    idx = _calendar_trade_deadline_index(session)
    if idx is None:
        return
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    left = int(idx) - cur
    if left < 0 or left > 7:
        return
    season = _season(session)
    deadline_iso = _iso_for(session, int(idx))
    if left <= 1:
        tag, when = "1", ("today" if left == 0 else "tomorrow")
    else:
        tag, when = "7", f"in {left} days"
    _popup(
        session,
        f"gm_deadline:{season}:{tag}",
        {
            "source_label": "Trade Deadline",
            "theme": "warning",
            "headline": f"Trade deadline {when}",
            "body": (
                f"The NHL trade deadline is {when}{f' ({deadline_iso})' if deadline_iso else ''}. "
                "After it passes, trades are frozen until the season ends — buy, sell, or stand pat now."
            ),
            "interrupt_sim": True,
            "actions": [{"id": "tradehub", "label": "Open Trade Hub", "primary": True}],
        },
    )



# ---------------------------------------------------------------------------
# Playoff picture + "season on the line" card
# ---------------------------------------------------------------------------

PRESSURE_GAMES_LEFT = (10, 7, 5, 3, 2, 1)


def playoff_picture(rows: Sequence[Dict[str, Any]], conference: str) -> Dict[str, Any]:
    """Who is in for one conference: division top 3 + 2 wild cards (top half if no divisions).

    Returns {"in": [team_id...], "last_in": row, "first_out": row, "order": [rows]}."""
    conf = [dict(r) for r in rows if str(r.get("conference") or "") == str(conference)]
    key = lambda r: (-int(r.get("pts") or 0), int(r.get("gp") or 0))  # noqa: E731
    conf.sort(key=key)
    divs: Dict[str, List[Dict[str, Any]]] = {}
    for r in conf:
        divs.setdefault(str(r.get("division") or ""), []).append(r)
    nhl = len(divs) >= 2 and all(len(v) >= 4 for v in divs.values()) and "" not in divs
    if nhl:
        ins = [r for d in divs.values() for r in d[:3]]
        ids = {r["team_id"] for r in ins}
        rest = [r for r in conf if r["team_id"] not in ids]
        wc = rest[:2]
        ins += wc
        last_in = wc[-1] if wc else (sorted(ins, key=key)[-1] if ins else None)
        first_out = rest[2] if len(rest) > 2 else None
    else:
        spots = max(1, len(conf) // 2)
        ins = conf[:spots]
        last_in = ins[-1] if ins else None
        first_out = conf[spots] if len(conf) > spots else None
    return {"in": [r["team_id"] for r in ins], "last_in": last_in, "first_out": first_out, "order": conf}


def race_status(session: Any) -> Dict[str, Any]:
    """Your club's playoff race in plain numbers (empty outside the regular season)."""
    uid = str(getattr(session, "user_team_id", "") or "")
    rows = _standings_rows_for_clinch(session)
    me = next((r for r in rows if r["team_id"] == uid), None)
    if me is None:
        return {}
    games = _season_games(session)
    marks = compute_clinch_marks(rows, games)
    pic = playoff_picture(rows, me["conference"])
    inside = uid in pic["in"]
    by_id = getattr(session, "team_by_id", None) or {}
    left = max(0, games - int(me["gp"]))
    if inside:
        ref = pic["first_out"]
        gap = int(me["pts"]) - int(ref["pts"]) if ref else left * 2
    else:
        ref = pic["last_in"]
        gap = int(me["pts"]) - int(ref["pts"]) if ref else 0
    magic = None
    if inside and pic["first_out"]:
        fo = pic["first_out"]
        magic = max(0, int(fo["pts"]) + 2 * max(0, games - int(fo["gp"])) - int(me["pts"]) + 1)
    order = [r["team_id"] for r in pic["order"]]
    ref_team = by_id.get(str(ref["team_id"])) if ref else None
    mark = marks.get(uid, "")
    status = "clinched" if mark in CLINCH_RANK else ("eliminated" if mark == "e" else ("in" if inside else "out"))
    return {
        "status": status, "mark": mark, "mark_label": CLINCH_LABEL.get(mark, ""),
        "conference": me["conference"], "conference_rank": (order.index(uid) + 1) if uid in order else None,
        "pts": int(me["pts"]), "gp": int(me["gp"]), "games": games, "games_left": left,
        "gap": gap, "magic_number": magic,
        "cut_team": _team_abbr(ref_team) if ref_team is not None else "", "cut_team_name": str(getattr(ref_team, "name", "") or ""),
        "cut_pts": int(ref["pts"]) if ref else None,
    }


def _next_user_game(session: Any, start: int, horizon: int = 6) -> Optional[Dict[str, Any]]:
    by_day = getattr(session, "by_day", None) or {}
    uid = str(getattr(session, "user_team_id", "") or "")
    by_id = getattr(session, "team_by_id", None) or {}
    for idx in range(int(start), int(start) + int(horizon)):
        for sl in list(by_day.get(idx, []) or []):
            if isinstance(sl, dict):
                hid, aid = str(sl.get("home_id") or ""), str(sl.get("away_id") or "")
            else:
                hid, aid = str(getattr(sl, "home_id", "") or ""), str(getattr(sl, "away_id", "") or "")
            if uid in (hid, aid):
                home = hid == uid
                opp = by_id.get(aid if home else hid)
                return {"index": idx, "iso": _iso_for(session, idx), "home": home, "days_away": idx - int(start),
                        "opp_id": aid if home else hid, "opp_abbr": _team_abbr(opp) if opp is not None else "",
                        "opp_name": str(getattr(opp, "name", "") or "")}
    return None


def _record_line(session: Any, tid: str) -> str:
    rec = (getattr(getattr(session, "standings", None), "records", None) or {}).get(str(tid))
    if rec is None:
        return ""
    return f"{int(getattr(rec, 'wins', 0) or 0)}-{int(getattr(rec, 'losses', 0) or 0)}-{int(getattr(rec, 'otl', 0) or 0)}"


def _pressure_watch(session: Any) -> None:
    if str(getattr(session, "phase", "") or "") != "regular":
        return
    race = race_status(session)
    if not race or race["status"] in ("clinched", "eliminated"):
        return
    left, gap = int(race["games_left"]), int(race["gap"])
    if left not in PRESSURE_GAMES_LEFT or not (-6 <= gap <= 4):
        return
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    nxt = _next_user_game(session, cur, horizon=2)
    if nxt is None:
        return
    keys = getattr(session, "shown_event_keys", None)
    dkey = f"gm_pressure:{_season(session)}:{left}"
    if isinstance(keys, set):
        if dkey in keys:
            return
        keys.add(dkey)
    team = _user_team(session)
    tname = str(getattr(team, "name", "") or "Your club")
    where = "vs" if nxt["home"] else "at"
    when = "tonight" if nxt["days_away"] == 0 else "tomorrow"
    opp_rec = _record_line(session, nxt["opp_id"])
    if gap < 0:
        spot = f"{-gap} point{'s' if gap != -1 else ''} behind {race['cut_team'] or 'the last playoff spot'}"
    elif gap == 0:
        spot = f"level on points with {race['cut_team'] or 'the first team out'}"
    else:
        spot = f"{gap} point{'s' if gap != 1 else ''} clear of {race['cut_team'] or 'the first team out'}"
    do_or_die = gap < 0 and left <= 3
    head = "Win or go home" if do_or_die else ("Your season is on the line" if gap <= 0 else "Hold the line")
    body = (f"{tname} are {race['pts']} pts in {race['gp']} GP, {spot}, with {left} game{'s' if left != 1 else ''} left. "
            f"Next: {where} {nxt['opp_abbr'] or nxt['opp_name']} {when}" + (f" ({opp_rec})" if opp_rec else "") + ".")
    if race.get("magic_number") is not None:
        body += f" Magic number: {race['magic_number']}."
    try:
        from services.drama_events import fire_team_event

        fire_team_event(session, team, "drama_playoff_pressure",
                        {"left": left, "gap": gap, "headline": head, "body": body}, auto_days=1)
    except Exception:
        log.debug("pressure card failed", exc_info=True)


# ---------------------------------------------------------------------------
# Season Timeline hub
# ---------------------------------------------------------------------------

_MILESTONE_TAGS = (
    ("world_juniors", "World Juniors"), ("winter_classic", "Winter Classic"), ("allstar_break", "All-Star break"),
    ("heritage_classic", "Heritage Classic"), ("four_nations", "4 Nations"), ("world_cup", "World Cup"), ("olympics", "Olympic break"),
    ("playoff_race", "Playoff race heats up"), ("round_one_window", "Playoffs begin"),
    ("cup_final_window", "Stanley Cup Final"), ("draft_window", "Entry Draft"),
)


def build_season_hub(session: Any) -> Dict[str, Any]:
    cal = list(getattr(session, "nhl_calendar", None) or [])
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    sy = _season(session)
    phase = str(getattr(session, "phase", "") or "")
    today = dict(cal[cur]) if 0 <= cur < len(cal) and isinstance(cal[cur], dict) else {}
    uid = str(getattr(session, "user_team_id", "") or "")
    team = _user_team(session)

    def ms(label: str, idx: Optional[int], key: str, iso: str = "") -> Dict[str, Any]:
        iso = iso or (_iso_for(session, idx) if idx is not None else "")
        days = (int(idx) - cur) if idx is not None else None
        state = "upcoming" if days is None or days > 0 else ("today" if days == 0 else "past")
        return {"key": key, "label": label, "iso": iso, "index": idx, "days_away": days, "state": state}

    milestones: List[Dict[str, Any]] = []
    first_seg: Dict[str, int] = {}
    first_tag: Dict[str, int] = {}
    for i, d in enumerate(cal):
        if not isinstance(d, dict):
            continue
        first_seg.setdefault(str(d.get("segment") or ""), i)
        for t in d.get("tags") or ():
            first_tag.setdefault(str(t), i)
    if "regular" in first_seg:
        milestones.append(ms("Opening night", first_seg["regular"], "opening_night"))
    for tag, label in _MILESTONE_TAGS:
        if tag in first_tag:
            milestones.append(ms(label, first_tag[tag], tag))
    try:
        from services.franchise_sim import _calendar_trade_deadline_index

        dl = _calendar_trade_deadline_index(session)
        if dl is not None:
            milestones.append(ms("Trade deadline", int(dl), "trade_deadline"))
    except Exception:
        pass
    last_reg = getattr(session, "nhl_regular_season_last_index", None)
    if last_reg:
        milestones.append(ms("Regular season ends", int(last_reg), "regular_end"))
    milestones.append(ms("Free agency opens", None, "free_agency", iso=f"{sy + 1}-07-01"))
    milestones.sort(key=lambda m: (m["index"] if m["index"] is not None else 10 ** 6))

    games = _season_games(session)
    rec = (getattr(getattr(session, "standings", None), "records", None) or {}).get(uid)
    gp = int(getattr(rec, "gp", 0) or 0) if rec is not None else 0
    last10 = [str(x) for x in list(getattr(rec, "last_10", None) or [])] if rec is not None else []
    streak = ""
    if last10:
        kind = last10[-1].upper()[:1]
        n = 0
        for r in reversed(last10):
            if r.upper()[:1] == kind:
                n += 1
            else:
                break
        streak = f"{kind}{n}"
    record = {
        "gp": gp, "wins": int(getattr(rec, "wins", 0) or 0) if rec else 0, "losses": int(getattr(rec, "losses", 0) or 0) if rec else 0,
        "otl": int(getattr(rec, "otl", 0) or 0) if rec else 0, "pts": int(getattr(rec, "points", 0) or 0) if rec else 0,
        "last10": last10, "streak": streak,
    }

    next_games: List[Dict[str, Any]] = []
    if phase == "regular":
        idx = cur
        for _ in range(5):
            g = _next_user_game(session, idx, horizon=20)
            if g is None:
                break
            g["record"] = _record_line(session, g["opp_id"])
            g["days_away"] = int(g["index"]) - cur
            next_games.append(g)
            idx = int(g["index"]) + 1

    # Everything waiting on you, most urgent first.
    decisions: List[Dict[str, Any]] = []
    seen: set = set()
    story_opts: Dict[str, List[Dict[str, Any]]] = {}
    for ev in list(getattr(session, "storyline_events", None) or [])[-300:]:
        if isinstance(ev, dict) and ev.get("action_options"):
            story_opts[str(ev.get("storyline_id") or ev.get("id") or "")] = [
                {"id": str(o.get("id") or ""), "label": str(o.get("label") or ""), "effect_summary": str(o.get("effect_summary") or "")}
                for o in list(ev.get("action_options") or []) if isinstance(o, dict)]
    try:
        from services.drama_events import unresolved_user_events

        for e in unresolved_user_events(session):
            seen.add(e["storyline_id"])
            decisions.append({"kind": "story", "label": e["headline"], "detail": f"Default response in {e['days_left']} day{'s' if e['days_left'] != 1 else ''}",
                              "target": "storylines", "urgency": 3 if e["days_left"] <= 2 else 2, "storyline_id": e["storyline_id"],
                              "options": story_opts.get(e["storyline_id"], [])})
    except Exception:
        log.debug("hub drama rows failed", exc_info=True)
    today_iso = _iso_for(session, max(0, int(getattr(session, "calendar_cursor", 0) or 0)))
    for ev in list(getattr(session, "storyline_events", None) or [])[-200:]:
        if not isinstance(ev, dict) or not ev.get("requires_action"):
            continue
        sid = str(ev.get("storyline_id") or ev.get("id") or "")
        if sid in seen or str(ev.get("status") or "") == "resolved" or str(ev.get("team_id") or uid) != uid:
            continue
        seen.add(sid)
        decisions.append({"kind": "story", "label": str(ev.get("headline") or "Story needs a decision"), "detail": _story_day(ev, today_iso),
                          "target": "storylines", "urgency": 2, "storyline_id": sid, "options": story_opts.get(sid, [])})
    for d in list(getattr(session, "pending_decisions", None) or []):
        if isinstance(d, dict):
            decisions.append({"kind": "decision", "label": str(d.get("title") or d.get("headline") or "Decision"),
                              "detail": str(d.get("summary") or d.get("body") or "")[:140], "target": "storylines", "urgency": 3})
    now = cur
    for o in list(getattr(session, "cpu_inbound_trade_offers", None) or []):
        if not isinstance(o, dict) or str(o.get("status") or "open") != "open" or int(o.get("expires_day", -1)) < now:
            continue
        # Last season's calls carry small day numbers that look "unexpired" after rollover.
        _sy = int(getattr(session, "season_calendar_year", 0) or 0)
        if _sy and int(o.get("season_year") or _sy) != _sy:
            continue
        partner = (getattr(session, "team_by_id", None) or {}).get(str(o.get("partner_team_id") or ""))
        left = int(o.get("expires_day", now)) - now
        decisions.append({"kind": "trade", "label": f"Trade offer from {_team_abbr(partner) if partner is not None else 'a rival'}",
                          "detail": "Expires today" if left <= 0 else f"Expires in {left} day{'s' if left != 1 else ''}", "target": "tradehub", "urgency": 3 if left <= 1 else 1})
    dlm = next((m for m in milestones if m["key"] == "trade_deadline"), None)
    if dlm and dlm["days_away"] is not None and 0 <= dlm["days_away"] <= 10:
        decisions.append({"kind": "deadline", "label": "Trade deadline approaching",
                          "detail": "Today" if dlm["days_away"] == 0 else f"{dlm['days_away']} days left to buy or sell", "target": "tradehub", "urgency": 2})
    try:
        from services.office_today import payload as office_today

        for r in office_today(session)["must"][:4]:
            left = r["days"]
            decisions.append({"kind": "office", "label": r["title"], "tab": r["tab"], "target": "gm_office", "urgency": 3 if left is not None and left <= 1 else 2 if left is not None and left <= 5 else 1,
                              "detail": r["text"] + ("" if left is None else " Last day." if left <= 0 else f" {left} day{'s' if left != 1 else ''} left.")})
    except Exception:
        pass
    popups = len(list(getattr(session, "pending_ui_popups", None) or []))
    if popups:
        decisions.append({"kind": "alerts", "label": f"{popups} unread alert{'s' if popups != 1 else ''}", "detail": "Breaking news and GM alerts",
                          "target": "alerts", "urgency": 1})
    decisions.sort(key=lambda d: -int(d.get("urgency") or 0))

    money: List[Dict[str, Any]] = []
    try:
        from services.drama_events import market_event_rows

        money = market_event_rows(session, uid)
    except Exception:
        pass

    era, cba = {}, {}
    try:
        from services.league_governance import cba_payload, era_payload

        era = era_payload(session)
        cba = cba_payload(session)
        if cba.get("status") in ("talks", "lockout"):
            decisions.insert(0, {"kind": "cba", "label": "LOCKOUT: CBA talks" if cba["status"] == "lockout" else "CBA talks: set your stance",
                                 "detail": (cba.get("talks") or {}).get("headline") or "", "target": "cba", "urgency": 3})
    except Exception:
        log.debug("hub era/cba failed", exc_info=True)

    regular_first = first_seg.get("regular")
    return {
        "season": sy, "season_label": f"{sy}-{str(sy + 1)[-2:]}" if sy else "", "phase": phase,
        "today": {"iso": str(today.get("iso") or ""), "weekday": str(today.get("weekday") or ""), "segment": str(today.get("segment") or ""),
                  "ui_phase": str(today.get("ui_phase") or ""), "ui_note": str(today.get("ui_note") or ""), "index": cur},
        "progress": {"gp": gp, "games": games, "calendar_index": cur, "calendar_len": len(cal),
                     "regular_first": regular_first, "regular_last": int(last_reg) if last_reg else None},
        "team": {"id": uid, "name": str(getattr(team, "name", "") or ""), "abbr": _team_abbr(team) if team is not None else ""},
        "record": record,
        "race": race_status(session) if phase == "regular" else {},
        "next_games": next_games,
        "milestones": milestones,
        "decisions": decisions,
        "money": money,
        "era": era,
        "cba": cba,
    }

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Morale watch and the weekly League Wire (pop-ups the GM was never shown)
# ---------------------------------------------------------------------------

MORALE_UNHAPPY = 45.0  # under this a player is "unhappy" (same cut as PuckGPT)
MORALE_DROP = 12.0  # a slide this big inside a week is news even above the cut
MORALE_RECOVERED = 55.0
MORALE_PLAYER_COOLDOWN = 14  # days between alerts about the same player
TEAM_MOOD_LOW = 52.0
TEAM_MOOD_COOLDOWN = 21
LEAGUE_WIRE_EVERY = 7  # days between League Wire digests
STAR_INJURY_OVR = 88  # a star elsewhere out this long is breaking news on its own
STAR_INJURY_GAMES = 15

_PSYCH_REASONS = (
    ("role_satisfaction", "Unhappy with his role"),
    ("ice_time_satisfaction", "Wants more ice time"),
    ("coach_relationship", "Poor relationship with the coach"),
    ("trust_in_management", "Doesn't trust management"),
    ("locker_room_fit", "Doesn't fit the room"),
    ("career_satisfaction", "Frustrated with his career"),
)


def _pname(p: Any) -> str:
    ident = getattr(p, "identity", None)
    return str(getattr(ident, "name", None) or getattr(p, "name", "") or "A player")


def _pid(p: Any) -> str:
    return str(getattr(p, "id", "") or "")


def _morale_of(session: Any, pid: str) -> Optional[float]:
    ent = (getattr(session, "universe_players", None) or {}).get(pid)
    if not isinstance(ent, dict):
        return None
    try:
        return float((ent.get("state") or {}).get("morale"))
    except (TypeError, ValueError):
        return None


def _ovr_of(p: Any) -> float:
    try:
        from services.lineup_integrity import player_ovr

        return float(player_ovr(p) or 0.0)
    except Exception:
        return 0.0


def _morale_reasons(session: Any, p: Any) -> List[str]:
    out: List[str] = []
    ps = getattr(p, "psych", None)
    if ps is not None:
        lows = []
        for attr, text in _PSYCH_REASONS:
            try:
                v = float(getattr(ps, attr))
            except (TypeError, ValueError, AttributeError):
                continue
            if v < 0.42:
                lows.append((v, f"{text} ({v * 100:.0f}/100)"))
        out += [t for _v, t in sorted(lows)[:3]]
    c = getattr(p, "contract", None)
    yrs = (c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", None)) if c is not None else None
    if yrs is not None and int(yrs or 0) <= 1:
        out.append("In a contract year")
    if str(_pid(p)) in (getattr(session, "trade_demands", None) or {}):
        out.append("Has asked for a trade")
    return out


def _morale_card(session: Any, key: str, head: str, body: str, lines: List[str], *, theme: str = "warning", pid: str = "") -> None:
    _popup(session, key, {
        "morale_alert": True,
        "source_label": "Morale Alert",
        "title": "MORALE ALERT",
        "headline": head,
        "summary": body,
        "description": body,
        "impact_lines": lines[:6],
        "player_id": pid,
        "theme": theme,
        "actions": [
            {"id": "storylines", "label": "Meet with him", "primary": True},
            {"id": "lines", "label": "Edit lines"},
        ],
    })


def _morale_watch(session: Any) -> None:
    """Pop-ups when one of your players turns unhappy, slides fast, or bounces back,
    and when the room as a whole sours. Morale moved every day and nothing told you."""
    if str(getattr(session, "phase", "") or "") not in ("regular", "preseason", "playoffs"):
        return
    team = _user_team(session)
    if team is None:
        return
    day = int(getattr(session, "calendar_cursor", 0) or 0)
    season = _season(session)
    book = getattr(session, "_gm_morale_watch", None)
    if not isinstance(book, dict) or book.get("season") != season:
        book = {"season": season, "players": {}, "team_alert_day": -999, "first_done": False}
    rows = book["players"]
    nhl = [p for p in list(getattr(team, "roster", None) or []) if _pid(p)]
    first = not book.get("first_done")
    first_lows: List[str] = []
    vals: List[float] = []
    for p in nhl:
        pid = _pid(p)
        m = _morale_of(session, pid)
        if m is None:
            continue
        vals.append(m)
        r = rows.get(pid)
        if r is None:
            rows[pid] = {"base": m, "base_day": day, "last": m, "low": m < MORALE_UNHAPPY, "alert_day": -999}
            if m < MORALE_UNHAPPY:
                first_lows.append(f"{_pname(p)}: {m:.0f}/100" + (f" ({_morale_reasons(session, p)[0]})" if _morale_reasons(session, p) else ""))
            continue
        cooled = day - int(r.get("alert_day", -999)) >= MORALE_PLAYER_COOLDOWN
        # A press-box regular who accepts sitting (extras, role pacts) swings up and down
        # with every lineup card; those swings were a constant stream of pop-ups.
        try:
            if float(getattr(p, "_scratch_tolerance", 0.0) or 0.0) >= 0.5 and _ovr_of(p) < 82:
                cooled = False
        except (TypeError, ValueError):
            pass
        name = _pname(p)
        was_low = bool(r.get("low"))
        if not was_low and m < MORALE_UNHAPPY and cooled:
            why = _morale_reasons(session, p)
            star = _ovr_of(p) >= 85
            _morale_card(
                session, f"morale_low:{season}:{pid}:{day}",
                f"{name} is unhappy" + (" (one of your best players)" if star else ""),
                f"{name}'s morale fell to {m:.0f}/100 (was {float(r.get('last', m)):.0f}). Unhappy players play worse, "
                "and if it lasts he can ask out. A meeting or a bigger role can turn it around.",
                [f"Morale {float(r.get('last', m)):.0f} → {m:.0f}"] + why, pid=pid,
            )
            r["alert_day"] = day
        elif not was_low and m <= float(r.get("base", m)) - MORALE_DROP and m < 62 and cooled:
            why = _morale_reasons(session, p)
            _morale_card(
                session, f"morale_drop:{season}:{pid}:{day}",
                f"{name}'s mood is sliding",
                f"{name} dropped from {float(r['base']):.0f} to {m:.0f} morale in {max(1, day - int(r['base_day']))} days.",
                [f"Morale {float(r['base']):.0f} → {m:.0f}"] + why, pid=pid,
            )
            r["alert_day"] = day
        elif was_low and m >= MORALE_RECOVERED and cooled and _ovr_of(p) >= 80:
            _morale_card(
                session, f"morale_up:{season}:{pid}:{day}",
                f"{name} is happy again",
                f"{name}'s morale is back up to {m:.0f}/100.",
                [f"Morale {float(r.get('last', m)):.0f} → {m:.0f}"], theme="positive", pid=pid,
            )
            r["alert_day"] = day
        if m < MORALE_UNHAPPY:
            r["low"] = True
        elif m >= MORALE_RECOVERED:
            r["low"] = False
        r["last"] = m
        if day - int(r.get("base_day", day)) >= 7:
            r["base"], r["base_day"] = m, day
    if first:
        book["first_done"] = True
        if first_lows:
            _morale_card(
                session, f"morale_first:{season}:{day}",
                f"{len(first_lows)} unhappy player{'s' if len(first_lows) != 1 else ''} in your room",
                "These players are under 45 morale right now. You'll get an alert when anyone else turns unhappy.",
                first_lows,
            )
    if len(vals) >= 10:
        avg = sum(vals) / len(vals)
        if avg < TEAM_MOOD_LOW and day - int(book.get("team_alert_day", -999)) >= TEAM_MOOD_COOLDOWN:
            worst = sorted(((m, p) for p in nhl for m in [_morale_of(session, _pid(p))] if m is not None), key=lambda t: t[0])[:4]
            _morale_card(
                session, f"morale_team:{season}:{day}",
                "The room is souring",
                f"Team morale is down to {avg:.0f}/100. A losing run, ice-time complaints or a coach the players "
                "don't trust usually sits behind it.",
                [f"{_pname(p)}: {m:.0f}" for m, p in worst],
            )
            book["team_alert_day"] = day
    session._gm_morale_watch = book


def _team_name(session: Any, tid: Any) -> str:
    t = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    return _team_abbr(t) or str(getattr(t, "name", "") or tid) if t is not None else str(tid)


def _player_by_id(session: Any, pid: str) -> Any:
    for t in (getattr(session, "team_by_id", None) or {}).values():
        for attr in ("roster", "ahl_roster"):
            for p in list(getattr(t, attr, None) or []):
                if _pid(p) == pid:
                    return p
    return None


def _league_wire_watch(session: Any) -> None:
    """Breaking news for star injuries anywhere, and a weekly League Wire digest of
    trades, big extensions, long injuries and the standings. Before this, deals and
    injuries across the league only reached a log nobody opens."""
    if str(getattr(session, "phase", "") or "") != "regular":
        return
    day = int(getattr(session, "calendar_cursor", 0) or 0)
    season = _season(session)
    uid = str(getattr(session, "user_team_id", "") or "")
    st = getattr(session, "_gm_league_wire", None)
    if not isinstance(st, dict) or st.get("season") != season:
        st = {"season": season, "last_day": day, "seen_inj": [], "seen_trades": [], "seen_ext": 0}
        session._gm_league_wire = st
        return  # the first day only sets the bookmark
    seen_inj = set(st.get("seen_inj") or [])
    # 1) Star injuries anywhere: on their own.
    for row in list(getattr(session, "injury_log_major", None) or [])[-40:]:
        if not isinstance(row, dict) or int(row.get("season_year") or season) != season:
            continue
        iid = str(row.get("id") or "")
        if not iid or iid in seen_inj or int(row.get("calendar_day") or 0) < int(st.get("last_day", 0)) - 1:
            continue
        seen_inj.add(iid)
        if str(row.get("team_id")) == uid or int(row.get("games") or 0) < STAR_INJURY_GAMES:
            continue
        p = _player_by_id(session, str(row.get("player_id") or ""))
        ovr = _ovr_of(p) if p is not None else 0.0
        if ovr >= STAR_INJURY_OVR:
            name = str(row.get("player_name") or row.get("player") or "A star")
            abbr = str(row.get("team_abbrev") or _team_name(session, row.get("team_id")))
            _popup(session, f"league_star_injury:{iid}", {
                "league_wire": True,
                "team_id": str(row.get("team_id") or ""),
                "team_abbr": abbr,
                "source_label": "League Wire",
                "title": "LEAGUE WIRE",
                "headline": f"{abbr}: {name} out about {int(row.get('games') or 0)} games",
                "summary": f"{name} ({ovr:.0f} OVR) {str(row.get('cause') or 'is hurt')}. " + (f"{row['injury_type']}. " if row.get("cause") else "") + f"{abbr} may look for help before the deadline, and the race around them just changed.",
                "impact_lines": [f"{name} · {ovr:.0f} OVR · {abbr}", f"Out about {int(row.get('games') or 0)} games"],
                "theme": "info",
                "actions": [{"id": "tradehub", "label": "Open Trade Hub"}, {"id": "standings", "label": "Standings"}],
            })
    st["seen_inj"] = list(seen_inj)[-120:]
    if day - int(st.get("last_day", day)) < LEAGUE_WIRE_EVERY:
        return
    since = int(st.get("last_day", day))
    lines: List[str] = []
    # 2) Trades between other clubs.
    lg = getattr(getattr(session, "sim", None), "league", None)
    seen_tr = set(st.get("seen_trades") or [])
    trades = []
    for t in list(getattr(lg, "trade_history", None) or [])[-60:]:
        if not isinstance(t, dict) or int(t.get("season_year") or season) != season:
            continue
        tid = str(t.get("trade_id") or "")
        if not tid or tid in seen_tr or int(t.get("calendar_day") or 0) < since:
            continue
        seen_tr.add(tid)
        teams = [str(x) for x in (t.get("participating_teams") or [])]
        if uid in teams:
            continue
        best = None
        for m in list(t.get("moved_players") or []):
            p = _player_by_id(session, str(m.get("asset_id") or ""))
            o = _ovr_of(p) if p is not None else 0.0
            if best is None or o > best[0]:
                best = (o, m)
        if best is None:
            continue
        trades.append((best[0], best[1], t))
    trades.sort(key=lambda x: -x[0])
    for o, m, t in trades[:4]:
        lines.append(f"Trade: {_team_name(session, m.get('acquiring_team_id'))} land {m.get('player_name')} ({o:.0f}) from {_team_name(session, m.get('source_team_id'))}")
    if len(trades) > 4:
        lines.append(f"…and {len(trades) - 4} more deal{'s' if len(trades) - 4 != 1 else ''} around the league")
    st["seen_trades"] = list(seen_tr)[-200:]
    # 3) Big extensions.
    ext = list(getattr(session, "cpu_in_season_extensions", None) or [])
    new_ext = ext[int(st.get("seen_ext") or 0):]
    st["seen_ext"] = len(ext)
    for e in sorted([e for e in new_ext if isinstance(e, dict) and float(e.get("aav_m") or 0) >= 7.0],
                    key=lambda e: -float(e.get("aav_m") or 0))[:2]:
        lines.append(f"Extension: {e.get('name')} ({_team_name(session, e.get('team_id'))}) {int(e.get('years') or 0)}y × ${float(e.get('aav_m') or 0):.1f}M")
    # 4) Long injuries this week (non-star ones too).
    longs = [r for r in list(getattr(session, "injury_log_major", None) or [])
             if isinstance(r, dict) and int(r.get("calendar_day") or 0) >= since and int(r.get("games") or 0) >= 20
             and str(r.get("team_id")) != uid]
    for r in sorted(longs, key=lambda r: -int(r.get("games") or 0))[:2]:
        lines.append(f"Injury: {r.get('player_name')} ({r.get('team_abbrev')}) out ~{int(r.get('games') or 0)} games")
    # 5) Standings: the top of the league and where you sit.
    try:
        rows = [r for r in _standings_rows_for_clinch(session) if int(r.get("gp") or 0) > 0]
        rows.sort(key=lambda r: (-int(r.get("pts") or 0), int(r.get("gp") or 0)))
        if rows:
            lines.append("Top of the league: " + ", ".join(f"{_team_name(session, r['team_id'])} {int(r['pts'])}" for r in rows[:3]))
            me = next((r for r in rows if str(r.get("team_id")) == uid), None)
            if me is not None:
                conf = [r for r in rows if r.get("conference") == me.get("conference")]
                rank = conf.index(me) + 1
                prev = st.get("conf_rank")
                move = "" if not prev else (f" (up from {prev})" if rank < prev else f" (down from {prev})" if rank > prev else " (no change)")
                lines.append(f"You: {rank}{'st' if rank == 1 else 'nd' if rank == 2 else 'rd' if rank == 3 else 'th'} in the {me.get('conference')}, {int(me['pts'])} pts{move}")
                st["conf_rank"] = rank
    except Exception:
        log.debug("league wire standings failed", exc_info=True)
    # 6) Scoring race.
    try:
        stats = getattr(session, "player_season_stats", None) or {}
        top = max((r for r in stats.values() if isinstance(r, dict)), key=lambda r: int(r.get("pts") or 0), default=None)
        if top and int(top.get("pts") or 0) > 0:
            lines.append(f"Scoring lead: {top.get('name')} ({_team_name(session, top.get('team_id'))}) {int(top.get('pts') or 0)} pts in {int(top.get('gp') or 0)} GP")
    except Exception:
        log.debug("league wire scoring failed", exc_info=True)
    st["last_day"] = day
    report = None
    try:
        report = _weekly_report(session, since, day, lines, trades, st)
    except Exception:
        log.debug("weekly report build failed", exc_info=True)
    if not lines and not report:
        return
    rec = (report or {}).get("you", {}).get("record") or ""
    _popup(session, f"league_wire:{season}:{day}", {
        "league_wire": True,
        "source_label": "Weekly Report",
        "title": "WEEKLY REPORT",
        "headline": (report or {}).get("headline") or "This week around the NHL",
        "summary": "Your week, your room, what's next, and everything that moved around the league.",
        "impact_lines": lines[:9],
        "weekly_report": report,
        "theme": "info",
        "actions": [{"id": "standings", "label": "Standings"}, {"id": "tradehub", "label": "Trade Hub"}],
    })


def _weekly_report(session: Any, since: int, day: int, league_lines: List[str], trades: List[Any], st: Dict[str, Any]) -> Dict[str, Any]:
    """Structured weekly report: your results, who carried you, the room, injuries, next
    week's schedule, and the league (moves, races, leaders)."""
    uid = str(getattr(session, "user_team_id", "") or "")
    team = _user_team(session)
    boxes = [b for b in list(getattr(session, "game_results", None) or [])[-300:]
             if isinstance(b, dict) and since <= int(b.get("day") if b.get("day") is not None else -1) < day]
    mine = [b for b in boxes if uid in (str(b.get("home_id")), str(b.get("away_id")))]
    w = l = otl = gf = ga = 0
    games = []
    perf: Dict[str, Dict[str, Any]] = {}
    goalies: Dict[str, Dict[str, Any]] = {}
    for b in sorted(mine, key=lambda b: int(b.get("day") or 0)):
        home = str(b.get("home_id")) == uid
        f, a = int(b.get("home_goals" if home else "away_goals") or 0), int(b.get("away_goals" if home else "home_goals") or 0)
        gf += f
        ga += a
        ot = bool(b.get("overtime") or b.get("shootout"))
        res = "W" if f > a else ("OTL" if ot else "L")
        if res == "W":
            w += 1
        elif res == "OTL":
            otl += 1
        else:
            l += 1
        opp = str(b.get("away_id") if home else b.get("home_id"))
        games.append({"iso": str(b.get("iso") or b.get("calendar_iso") or ""), "opp": _team_name(session, opp), "home": home,
                      "score": f"{f}-{a}", "result": res + (" (SO)" if b.get("shootout") else " (OT)" if ot and res == "W" else "")})
        for r in b.get("home_skaters" if home else "away_skaters") or []:
            if not isinstance(r, dict):
                continue
            row = perf.setdefault(str(r.get("player_id")), {"name": r.get("name"), "gp": 0, "g": 0, "a": 0, "sog": 0, "hit": 0})
            row["gp"] += 1
            for k in ("g", "a", "sog", "hit"):
                row[k] += int(r.get(k) or 0)
        for gr in b.get("home_goalies" if home else "away_goalies") or []:
            if not isinstance(gr, dict):
                continue
            g = goalies.setdefault(str(gr.get("player_id")), {"name": gr.get("name"), "gp": 0, "sv": 0, "sa": 0, "w": 0})
            g["gp"] += 1
            g["sv"] += int(gr.get("saves") or 0)
            g["sa"] += int(gr.get("shots_against") or 0)
            if gr.get("starter") and res == "W":
                g["w"] += 1
    stars = sorted(perf.values(), key=lambda r: (-(r["g"] + r["a"]), -r["g"], -r["sog"]))[:3]
    cold = [r for r in perf.values() if r["gp"] >= 3 and r["g"] + r["a"] == 0]
    cold.sort(key=lambda r: -r["sog"])
    you: Dict[str, Any] = {
        "record": f"{w}-{l}-{otl}" if games else "",
        "gf": gf, "ga": ga, "games": games,
        "stars": [{"name": r["name"], "line": f"{r['g']}G {r['a']}A, {r['sog']} shots in {r['gp']} GP"} for r in stars if r["g"] + r["a"] > 0],
        "cold": [{"name": r["name"], "line": f"0 points in {r['gp']} GP ({r['sog']} shots)"} for r in cold[:2]],
        "goalies": [{"name": g["name"], "line": f"{g['w']}-{g['gp'] - g['w']} · " + f"{(g['sv'] / g['sa']):.3f}".lstrip("0") + " SV%" if g["sa"] else f"{g['gp']} GP"}
                    for g in sorted(goalies.values(), key=lambda g: -g["gp"])],
    }
    # Standings: points, conference rank, pace.
    try:
        rows = [r for r in _standings_rows_for_clinch(session) if int(r.get("gp") or 0) > 0]
        rows.sort(key=lambda r: (-int(r.get("pts") or 0), int(r.get("gp") or 0)))
        me = next((r for r in rows if str(r.get("team_id")) == uid), None)
        if me is not None:
            conf = [r for r in rows if r.get("conference") == me.get("conference")]
            rank = conf.index(me) + 1
            gp = max(1, int(me.get("gp") or 1))
            you["standing"] = {"rank": rank, "conference": me.get("conference"), "pts": int(me.get("pts") or 0), "gp": gp,
                               "pace": int(round(int(me.get("pts") or 0) / gp * int(getattr(session, "games_per_team_schedule", 84) or 84))),
                               "cut_gap": (int(me.get("pts") or 0) - int(conf[7].get("pts") or 0)) if len(conf) >= 8 else None}
        top3 = [{"name": _team_name(session, r["team_id"]), "pts": int(r.get("pts") or 0)} for r in rows[:3]]
    except Exception:
        top3 = []
    # Room.
    room = {}
    try:
        vals = []
        unhappy = []
        for p in list(getattr(team, "roster", None) or []) if team is not None else []:
            m = _morale_of(session, _pid(p))
            if m is None:
                continue
            vals.append(m)
            if m < MORALE_UNHAPPY:
                unhappy.append((m, _pname(p)))
        if vals:
            avg = sum(vals) / len(vals)
            prev = st.get("room_avg")
            room = {"avg": round(avg), "change": None if prev is None else round(avg - float(prev)),
                    "unhappy": [f"{n} ({m:.0f})" for m, n in sorted(unhappy)[:3]]}
            st["room_avg"] = round(avg, 1)
    except Exception:
        log.debug("weekly room failed", exc_info=True)
    # Your injuries this week.
    inj = [f"{r.get('player_name')}: out ~{int(r.get('games') or 0)} games" for r in list(getattr(session, "injury_log_major", None) or [])
           if isinstance(r, dict) and str(r.get("team_id")) == uid and int(r.get("calendar_day") or 0) >= since]
    # Next 7 days.
    nxt = []
    for g in list(getattr(session, "schedule", None) or []):
        gd = int(getattr(g, "day", -1) or -1)
        if day <= gd < day + 7 and uid in (str(getattr(g, "home_id", "")), str(getattr(g, "away_id", ""))):
            home = str(getattr(g, "home_id", "")) == uid
            opp = str(getattr(g, "away_id" if home else "home_id", ""))
            nxt.append({"iso": _iso_for(session, gd), "opp": _team_name(session, opp), "home": home})
    nxt.sort(key=lambda r: r["iso"])
    # League leaders.
    leaders = {}
    try:
        stats = [r for r in (getattr(session, "player_season_stats", None) or {}).values() if isinstance(r, dict)]
        sk = [r for r in stats if str(r.get("position") or "") != "G"]
        for key, label in (("pts", "Points"), ("g", "Goals")):
            leaders[label] = [{"name": r.get("name"), "team": _team_name(session, r.get("team_id")), "value": int(r.get(key) or 0)}
                              for r in sorted(sk, key=lambda r: -int(r.get(key) or 0))[:3] if int(r.get(key) or 0) > 0]
    except Exception:
        log.debug("weekly leaders failed", exc_info=True)
    headline = "This week around the NHL"
    if games:
        tag = ("a perfect week" if w == len(games) and w >= 2 else "a rough one" if w == 0
               else "a winning week" if w > l + otl else "mixed results")
        headline = f"Your week: {you['record']}, {tag}"
    return {
        "headline": headline,
        "you": you,
        "room": room,
        "injuries": inj[:4],
        "next_week": nxt,
        "league": {"moves": [ln for ln in league_lines if ln.startswith(("Trade", "…", "Extension", "Injury"))],
                   "top3": top3, "leaders": leaders},
    }


def after_user_day(session: Any) -> None:
    """Run every daily GM watcher; never raises."""
    for fn in (_suspension_watch, _clinch_watch, _deadline_watch, _pressure_watch, _morale_watch, _league_wire_watch):
        try:
            fn(session)
        except Exception:
            log.exception("user season alert %s failed", getattr(fn, "__name__", fn))
