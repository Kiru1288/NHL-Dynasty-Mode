"""Training camp opening: the bridge from the end of free agency into the new season.

Built once when the next season is generated (stage ``next_season_reveal``) and cached on
``session.next_season_payload["training_camp"]``. Everything comes from the save: last season's
archived record, the user club's NHL + AHL players, contracts, the new schedule and calendar.
Nothing is invented: if a fact is missing it is left out.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

# NHL dressing lineup per position group, and how many places near the cut line count as a battle.
LINEUP_SLOTS = {"F": 12, "D": 6, "G": 2}
SIGNING_SOURCES = {"free_agent", "signed", "offer_sheet", "professional_tryout", "user", "contract_desk", "qualifying_offer"}


def _f(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _group(pos: str) -> str:
    p = str(pos or "").upper()
    if p.startswith("G"):
        return "G"
    if p in ("D", "LD", "RD") or p.startswith("D"):
        return "D"
    return "F"


def _ovr(player: Any) -> float:
    try:
        from services.franchise_sim import _player_display_ovr99

        return round(float(_player_display_ovr99(player)), 1)
    except Exception:
        fn = getattr(player, "ovr", None)
        v = _f(fn() if callable(fn) else fn)
        return round(v * 99.0 if v <= 1.5 else v, 1)


def _age(player: Any) -> Optional[int]:
    try:
        from services.franchise_sim import _player_age_int

        a = int(_player_age_int(player))
        return a or None
    except Exception:
        a = getattr(player, "age", None)
        return int(a) if isinstance(a, (int, float)) and a else None


def _contract(player: Any) -> Dict[str, Any]:
    c = getattr(player, "contract", None)
    if isinstance(c, dict):
        return c
    if c is not None and hasattr(c, "__dict__"):
        return dict(vars(c))
    return {}


def _cap_hit(player: Any) -> float:
    try:
        from services.contract_economy import _contract_cap_hit_m

        return round(float(_contract_cap_hit_m(player)), 3)
    except Exception:
        c = _contract(player)
        return round(_f(c.get("cap_hit", c.get("aav"))), 3)


def _years_left(player: Any) -> Optional[int]:
    try:
        from services.contract_economy import _contract_years_remaining

        return int(_contract_years_remaining(player))
    except Exception:
        c = _contract(player)
        y = c.get("years_remaining", c.get("years"))
        return int(y) if isinstance(y, (int, float)) else None


def _arrival(player: Any, offseason_year: int) -> Optional[str]:
    """How a player joined the club this offseason, if he did."""
    if getattr(player, "acquired_via_trade", False) and int(_f(getattr(player, "acquired_via_trade_season", 0))) in (offseason_year, offseason_year + 1):
        return "Trade"
    c = _contract(player)
    src = str(c.get("source") or "").lower()
    signed = int(_f(c.get("signed_year"), 0))
    if src in SIGNING_SOURCES and signed in (offseason_year, offseason_year + 1):
        return "Tryout" if src == "professional_tryout" else "Free agency"
    draft_year = int(_f(getattr(player, "draft_year", 0)))
    if draft_year == offseason_year + 1 or draft_year == offseason_year:
        if src == "elc" or c.get("is_entry_level"):
            return "Draft"
    return None


def _row(player: Any, level: str, offseason_year: int) -> Dict[str, Any]:
    pid = str(getattr(player, "id", None) or getattr(player, "player_id", "") or "")
    raw_pos = getattr(player, "position", "") or ""
    pos = str(getattr(raw_pos, "value", raw_pos) or "")
    c = _contract(player)
    row = {
        "player_id": pid,
        "name": str(getattr(player, "name", None) or getattr(player, "full_name", "") or pid),
        "position": pos,
        "group": _group(pos),
        "age": _age(player),
        "ovr": _ovr(player),
        "level": level,
        "cap_hit": _cap_hit(player),
        "years_left": _years_left(player),
        "entry_level": bool(c.get("is_entry_level")),
        "arrival": _arrival(player, offseason_year),
    }
    delta = getattr(player, "season_ovr_delta", None)
    if isinstance(delta, (int, float)):
        row["summer_delta"] = round(float(delta), 1)
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row, nhl_headshot_fields_from_player

        row = merge_headshot_into_row(row, player)
        row.update({k: v for k, v in (nhl_headshot_fields_from_player(player) or {}).items() if v})
    except Exception:
        pass
    if bool(getattr(player, "is_captain", False)) or str(getattr(player, "captaincy_status", "") or "").lower() in ("c", "captain"):
        row["captain"] = True
    return row


def _battles(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Locks, open battles near the cut line, and long shots, per position group."""
    out: Dict[str, Any] = {"groups": [], "battles": []}
    labels = {"F": "Forwards", "D": "Defence", "G": "Goalies"}
    spot_name = {"F": "forward", "D": "defence", "G": "goalie"}
    for g, slots in LINEUP_SLOTS.items():
        rows = sorted([r for r in pool if r["group"] == g], key=lambda r: (-r["ovr"], r["level"] != "NHL"))
        if not rows:
            continue
        cut = rows[min(slots, len(rows)) - 1]["ovr"]
        lock_n = max(0, slots - (2 if g != "G" else 1))
        locks = rows[:lock_n]
        contenders = []
        for r in rows[lock_n:]:
            if len(contenders) >= (4 if g != "G" else 3):
                break
            if r["ovr"] >= cut - 6:
                contenders.append({**r, "gap": round(r["ovr"] - cut, 1)})
        open_spots = slots - lock_n
        extra = rows[lock_n + len(contenders):]
        out["groups"].append({
            "group": g,
            "label": labels[g],
            "slots": slots,
            "in_camp": len(rows),
            "locks": locks,
            "cut_ovr": cut,
            "long_shots": extra[:6],
        })
        if len(contenders) > open_spots:
            last = "spot" if open_spots == 1 else "spots"
            out["battles"].append({
                "group": g,
                "title": f"Last {open_spots} {spot_name[g]} {last}" if g != "G" else "The backup job",
                "open_spots": open_spots,
                "candidates": contenders,
                "closeness": round(contenders[0]["ovr"] - contenders[-1]["ovr"], 1),
            })
    out["battles"].sort(key=lambda b: b["closeness"])
    return out


def _last_season(session: Any, uid: str) -> Dict[str, Any]:
    hist = list(getattr(session, "season_history", None) or [])
    if not hist:
        return {}
    last = hist[-1] if isinstance(hist[-1], dict) else {}
    teams = last.get("teams") or {}
    me = teams.get(uid) or {}
    if not me:
        return {"season_label": last.get("season_label")}
    ranked = sorted(teams.items(), key=lambda kv: -_f(kv[1].get("pts")))
    rank = next((i + 1 for i, (tid, _) in enumerate(ranked) if tid == uid), None)
    champ = str(last.get("champion_id") or "")
    out = {
        "season_label": last.get("season_label"),
        "w": int(_f(me.get("w"))),
        "l": int(_f(me.get("l"))),
        "otl": int(_f(me.get("otl"))),
        "pts": int(_f(me.get("pts"))),
        "gf": int(_f(me.get("gf"))),
        "ga": int(_f(me.get("ga"))),
        "league_rank": rank,
        "teams": len(teams),
        "champion": champ == uid,
        "champion_abbr": (teams.get(champ) or {}).get("abbr") if champ else None,
    }
    for k in ("xgf_pct", "pdo", "luck_label"):
        if me.get(k) is not None:
            out[k] = me.get(k)
    return out


def _expectation(last: Dict[str, Any]) -> Dict[str, str]:
    if not last or last.get("pts") is None:
        return {"tone": "neutral", "title": "A fresh start", "line": "No record from last season on file."}
    rank, n = last.get("league_rank") or 0, last.get("teams") or 32
    if last.get("champion"):
        return {"tone": "gold", "title": "Defend the Cup", "line": "The banner is going up. Every opponent circles your date on the calendar."}
    if rank and rank <= max(4, n // 8):
        return {"tone": "high", "title": "Contend", "line": f"Finished {rank} of {n} in the standings. Anything short of a long run will sting."}
    if rank and rank <= n // 2:
        return {"tone": "mid", "title": "Take the next step", "line": f"Finished {rank} of {n}. The room expects a playoff spot and a real push."}
    if rank and rank <= (3 * n) // 4:
        return {"tone": "mid", "title": "Get back in the race", "line": f"Finished {rank} of {n}. Fans want meaningful games after Christmas."}
    return {"tone": "low", "title": "Show progress", "line": f"Finished {rank} of {n}. Development and effort will be judged as much as wins."}


def _team_label(session: Any, tid: str) -> Dict[str, str]:
    t = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    if t is None:
        return {"id": str(tid), "abbr": str(tid)[:3].upper(), "name": str(tid)}
    name = str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}".strip())
    return {
        "id": str(tid),
        "abbr": str(getattr(t, "abbreviation", None) or getattr(t, "abbr", "") or "")[:3].upper(),
        "name": name,
        "division": str(getattr(t, "division", "") or ""),
    }


def _projected_strength(team: Any) -> Dict[str, float]:
    """On-paper strength of the opening-night roster: top 12 F, top 6 D, the starting goalie."""
    f, d, g = [], [], []
    for p in getattr(team, "roster", None) or []:
        if getattr(p, "retired", False):
            continue
        ident = getattr(p, "identity", None)
        raw = getattr(ident, "position", None) if ident is not None else None
        raw = raw or getattr(p, "position", None) or getattr(p, "pos", None) or ""
        grp = _group(str(getattr(raw, "value", raw) or ""))
        (g if grp == "G" else d if grp == "D" else f).append(_ovr(p))
    f.sort(reverse=True)
    d.sort(reverse=True)
    g.sort(reverse=True)
    fa = sum(f[:12]) / max(1, len(f[:12])) if f else 0.0
    da = sum(d[:6]) / max(1, len(d[:6])) if d else 0.0
    ga = g[0] if g else 0.0
    star = sum(sorted(f + d, reverse=True)[:3]) / 3.0 if len(f + d) >= 3 else fa
    return {"score": round(0.42 * fa + 0.26 * da + 0.22 * ga + 0.10 * star, 2), "f": round(fa, 1), "d": round(da, 1), "g": round(ga, 1)}


def _offseason_signings(session: Any) -> List[Dict[str, Any]]:
    book = getattr(session, "fa_market_book", None) or {}
    out = []
    for e in (book.get("entries") or {}).values():
        if not isinstance(e, dict) or e.get("state") != "signed" or not e.get("signed_team_id"):
            continue
        out.append({
            "name": e.get("name"),
            "pos": e.get("position") or e.get("pos"),
            "ovr": round(_f(e.get("overall")), 1),
            "age": e.get("age"),
            "aav_m": round(_f(e.get("signed_aav_m")), 2),
            "years": e.get("signed_years") or e.get("years"),
            "team": _team_label(session, str(e.get("signed_team_id"))),
        })
    out.sort(key=lambda r: (-r["aav_m"], -r["ovr"]))
    return out


def _award_winners(last: Dict[str, Any]) -> List[Dict[str, Any]]:
    want = ("hart", "art_ross", "rocket", "vezina", "norris", "calder", "conn_smythe", "selke", "ted_lindsay")
    rows = []
    for a in list(last.get("awards") or []):
        if not isinstance(a, dict):
            continue
        name = str(a.get("name") or "")
        aid = str(a.get("award_id") or a.get("id") or name).lower().replace(" ", "_")
        who = a.get("winner_name") or a.get("player_name")
        if not who:
            continue
        rank = next((i for i, k in enumerate(want) if k in aid or k.replace("_", " ") in name.lower()), 99)
        rows.append((rank, {"award": name or aid, "winner": who, "team": a.get("team_abbr")}))
    rows.sort(key=lambda r: r[0])
    return [r for _, r in rows[:6]]


def _league_outlook(session: Any, uid: str) -> Dict[str, Any]:
    """Who's good, who's bad, who's defending, and the summer's headlines, heading into the season."""
    teams = getattr(session, "team_by_id", None) or {}
    hist = list(getattr(session, "season_history", None) or [])
    last = hist[-1] if hist and isinstance(hist[-1], dict) else {}
    last_teams = last.get("teams") or {}
    last_rank = {tid: i + 1 for i, (tid, _) in enumerate(sorted(last_teams.items(), key=lambda kv: -_f(kv[1].get("pts"))))}

    signings = _offseason_signings(session)
    added: Dict[str, List[Dict[str, Any]]] = {}
    for s in signings:
        added.setdefault(s["team"]["id"], []).append(s)

    rows = []
    for tid, team in teams.items():
        tid = str(tid)
        st = _projected_strength(team)
        lr = last_teams.get(tid) or {}
        rows.append({
            **_team_label(session, tid),
            "strength": st["score"],
            "f": st["f"], "d": st["d"], "g": st["g"],
            "last_pts": int(_f(lr.get("pts"))) if lr else None,
            "last_rank": last_rank.get(tid),
            "top_add": (added.get(tid) or [None])[0],
            "is_user": tid == uid,
        })
    rows.sort(key=lambda r: -r["strength"])
    n = len(rows)
    for i, r in enumerate(rows):
        r["proj_rank"] = i + 1
        r["move"] = (r["last_rank"] - r["proj_rank"]) if r.get("last_rank") else None
        r["tier"] = "Contender" if i < max(4, n // 6) else "Playoff team" if i < n // 2 else "Bubble" if i < (3 * n) // 4 else "Rebuilding"

    champ_id = str(last.get("champion_id") or "")
    po = getattr(session, "playoff_payload", None) or {}
    runner = ""
    if str(po.get("champion_id") or "") == champ_id:
        runner = next((str(x) for x in (po.get("finalist_ids") or []) if str(x) and str(x) != champ_id), "")
    champ = None
    if champ_id:
        cr = next((r for r in rows if r["id"] == champ_id), None)
        champ = {
            **_team_label(session, champ_id),
            "last_pts": (cr or {}).get("last_pts"),
            "proj_rank": (cr or {}).get("proj_rank"),
            "runner_up": _team_label(session, runner) if runner else None,
            "is_user": champ_id == uid,
        }

    first_pick = None
    for d in list(last.get("draft_results") or [])[:1]:
        if isinstance(d, dict):
            first_pick = {
                "name": d.get("player_name") or d.get("name"),
                "pos": d.get("position") or d.get("pos"),
                "team": _team_label(session, str(d.get("team_id") or "")),
            }

    me = next((r for r in rows if r["is_user"]), None)
    rivals = []
    if me and me.get("division"):
        rivals = [r for r in rows if r.get("division") == me["division"]]

    biggest_climb = max((r for r in rows if r.get("move") is not None), key=lambda r: r["move"], default=None)
    biggest_drop = min((r for r in rows if r.get("move") is not None), key=lambda r: r["move"], default=None)
    return {
        "rankings": rows,
        "contenders": rows[:5],
        "basement": list(reversed(rows[-5:])) if n > 5 else [],
        "user": me,
        "teams": n,
        "champion": champ,
        "awards": _award_winners(last),
        "signings": signings[:6],
        "first_pick": first_pick if first_pick and first_pick.get("name") else None,
        "division": {"name": me.get("division") if me else "", "teams": rivals[:8]},
        "climber": biggest_climb if biggest_climb and (biggest_climb.get("move") or 0) >= 4 else None,
        "faller": biggest_drop if biggest_drop and (biggest_drop.get("move") or 0) <= -4 else None,
    }


def build_training_camp(session: Any) -> Dict[str, Any]:
    uid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    if team is None:
        return {}
    ns = getattr(session, "next_season_payload", None) or {}
    season_year = int(_f(ns.get("season_year"), _f(getattr(session, "season_calendar_year", 0)) + 1))
    offseason_year = season_year - 1

    nhl = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    ahl = [p for p in (getattr(team, "ahl_roster", None) or []) if not getattr(p, "retired", False)]
    rows = [_row(p, "NHL", offseason_year) for p in nhl] + [_row(p, "AHL", offseason_year) for p in ahl]
    # Camp invites are the top of the AHL depth chart plus anyone new; deep minor leaguers stay home.
    nhl_rows = [r for r in rows if r["level"] == "NHL"]
    ahl_rows = sorted([r for r in rows if r["level"] == "AHL"], key=lambda r: -r["ovr"])
    invited = nhl_rows + [r for r in ahl_rows if r["arrival"]] + [r for r in ahl_rows if not r["arrival"]][:10]

    new_faces = sorted([r for r in invited if r["arrival"]], key=lambda r: -r["ovr"])
    rookies = sorted([r for r in invited if (r["age"] or 99) <= 21 or r["entry_level"]], key=lambda r: -r["ovr"])
    veterans = sorted([r for r in nhl_rows if (r["age"] or 0) >= 33], key=lambda r: -r["ovr"])
    risers = sorted([r for r in invited if _f(r.get("summer_delta")) >= 2], key=lambda r: -_f(r.get("summer_delta")))
    depth = _battles(invited)

    cap: Dict[str, Any] = {}
    try:
        from services.franchise_sim import _team_cap_snapshot

        snap = _team_cap_snapshot(team, getattr(session, "sim", None), season_year=season_year)
        cap = {"cap": snap.get("salary_cap"), "payroll": snap.get("cap_hit"), "space": snap.get("cap_space")}
    except Exception:
        log.debug("camp cap snapshot failed", exc_info=True)

    last = _last_season(session, uid)
    avg_age = round(sum(r["age"] for r in nhl_rows if r["age"]) / max(1, sum(1 for r in nhl_rows if r["age"])), 1) if nhl_rows else None
    avg_ovr = round(sum(r["ovr"] for r in nhl_rows) / max(1, len(nhl_rows)), 1) if nhl_rows else None

    # The road from camp to the playoffs, from the league calendar for this season.
    beats: List[Dict[str, Any]] = []
    wanted = (
        ("preseason_start", "Camp opens", "camp"),
        ("preseason_finale", "Final cuts", "cuts"),
        ("opening_night", "Opening night", "opening"),
        ("thanksgiving", "Thanksgiving check", "check"),
        ("roster_freeze", "Holiday freeze", "freeze"),
        ("trade_deadline", "Trade deadline", "deadline"),
        ("playoffs_start", "Playoffs begin", "playoffs"),
    )
    try:
        from services.nhl_season_calendar import season_anchor_event_markers

        anchors = season_anchor_event_markers(season_year) or []
    except Exception:
        anchors = []
    for suffix, label, kind in wanted:
        hit = next((a for a in anchors if str(a.get("id") or a.get("key") or "").endswith(suffix)), None)
        iso = (hit or {}).get("iso") or (hit or {}).get("date")
        if kind == "camp":
            iso = ns.get("preseason_start") or iso
        if kind == "opening":
            iso = ns.get("opening_night") or iso
        if iso:
            beats.append({"key": kind, "label": label, "iso": str(iso)[:10]})

    captain = next((r for r in nhl_rows if r.get("captain")), None)
    team_name = str(getattr(team, "full_name", None) or getattr(team, "name", None) or f"{getattr(team, 'city', '')} {getattr(team, 'nickname', '')}").strip()
    return {
        "season_year": season_year,
        "season_label": ns.get("season_label") or f"{season_year}–{season_year + 1}",
        "team_name": team_name,
        "team_abbr": str(getattr(team, "abbreviation", None) or getattr(team, "abbr", "") or "")[:3].upper(),
        "first_opponent": ns.get("first_opponent"),
        "opening_night": ns.get("opening_night"),
        "camp_opens": ns.get("preseason_start"),
        "schedule_games": ns.get("schedule_games"),
        "beats": beats,
        "in_camp": len(invited),
        "nhl_count": len(nhl_rows),
        "roster_limit": 23,
        "avg_age": avg_age,
        "avg_ovr": avg_ovr,
        "captain": captain,
        "new_faces": new_faces[:10],
        "new_faces_total": len(new_faces),
        "rookies": rookies[:8],
        "rookies_total": len(rookies),
        "veterans": veterans[:5],
        "summer_risers": risers[:6],
        "depth": depth,
        "cap": cap,
        "last_season": last,
        "expectation": _expectation(last),
        "outlook": _safe_outlook(session, uid),
        "preview": _safe_preview(session, uid),
        "outlook_version": 2,
    }


def _safe_preview(session: Any, uid: str) -> Dict[str, Any]:
    try:
        return _season_preview(session, uid)
    except Exception:
        log.warning("camp season preview failed", exc_info=True)
        return {}


def _safe_outlook(session: Any, uid: str) -> Dict[str, Any]:
    try:
        return _league_outlook(session, uid)
    except Exception:
        log.warning("camp league outlook failed", exc_info=True)
        return {}


def attach_training_camp(session: Any) -> Dict[str, Any]:
    """Return next_season payload with a cached camp block (built once per generated season)."""
    ns = getattr(session, "next_season_payload", None)
    if not isinstance(ns, dict) or not ns:
        return ns or {}
    camp = ns.get("training_camp")
    if (
        not isinstance(camp, dict)
        or int(_f(camp.get("season_year"))) != int(_f(ns.get("season_year")))
        or int(_f(camp.get("outlook_version"))) < 2
    ):
        try:
            ns["training_camp"] = build_training_camp(session)
        except Exception:
            log.warning("training camp build failed", exc_info=True)
    return ns


# =====================================================================================
# Season preview (outlook_version 2): projected standings, team directions, the summer's
# moves and a storyline feed. Everything is read from the save; empty sections drop out.
# =====================================================================================

def _ce():
    from services import contract_economy as ce

    return ce


def _pid(p: Any) -> str:
    return str(getattr(p, "id", None) or getattr(p, "player_id", "") or "")


def _player_card(session: Any, p: Any, tid: str = "", **extra: Any) -> Dict[str, Any]:
    ce = _ce()
    row = {
        "player_id": _pid(p),
        "name": ce._player_name(p),
        "position": str(ce._player_pos(p) or ""),
        "age": _age(p),
        "ovr": round(_ovr(p)),
        "cap_hit": round(_f(ce._contract_cap_hit_m(p)), 2),
        "years_left": ce._contract_years_remaining(p),
    }
    if tid:
        row["team"] = _team_label(session, tid)
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row, nhl_headshot_fields_from_player

        row = merge_headshot_into_row(row, p)
        row.update({k: v for k, v in (nhl_headshot_fields_from_player(p) or {}).items() if v})
    except Exception:
        pass
    row.update({k: v for k, v in extra.items() if v is not None})
    return row


def _nhl_players(session: Any) -> List[tuple]:
    out = []
    for tid, team in (getattr(session, "team_by_id", None) or {}).items():
        for p in getattr(team, "roster", None) or []:
            if not getattr(p, "retired", False):
                out.append((str(tid), team, p))
    return out


def _strength_map(session: Any) -> Dict[str, float]:
    sm = dict(getattr(session, "strength_map", None) or {})
    if sm:
        return {str(k): float(v) for k, v in sm.items()}
    try:
        sim = getattr(session, "sim", None)
        teams = list(getattr(getattr(sim, "league", None), "teams", None) or [])
        return {str(k): float(v) for k, v in sim._build_strength_map(teams).items()}
    except Exception:
        return {}


def _projected_points(strength: float) -> int:
    # Calibrated on the light game model (map value -> 82-game points):
    # .82 -> ~114, .72 -> ~107, .64 -> ~99, .56 -> ~90, .48 -> ~81, .40 -> ~72.
    return int(round(max(55.0, min(125.0, 90.0 + 112.0 * (float(strength) - 0.56)))))


def _direction(session: Any, tid: str, team: Any, strength: float, cap_space: Optional[float]) -> Dict[str, str]:
    try:
        from app.sim_engine.trades.trade_value import _team_window

        window = str(_team_window(team) or "")
    except Exception:
        window = ""
    ages = [a for a in (_age(p) for p in getattr(team, "roster", None) or []) if a]
    avg_age = sum(ages) / len(ages) if ages else 27.0
    if cap_space is not None and cap_space < 0.75 and strength >= 0.60:
        return {"key": "all_in", "label": "All in", "line": "Capped out and chasing the Cup now."}
    if window == "contender":
        return {"key": "contend", "label": "Contending", "line": "Built to win this year."}
    if window == "rebuild" or (strength < 0.48 and avg_age < 26.5):
        return {"key": "rebuild", "label": "Rebuilding", "line": "Kids play, picks matter, patience asked."}
    if strength < 0.50 and avg_age >= 28.5:
        return {"key": "crossroads", "label": "Crossroads", "line": "Old and middling: sell at the deadline or push?"}
    return {"key": "push", "label": "On the rise" if avg_age < 27 else "Bubble push", "line": "Fighting for a playoff spot."}


def _offseason_trades(session: Any) -> List[Dict[str, Any]]:
    league = getattr(getattr(session, "sim", None), "league", None)
    hist = list(getattr(league, "trade_history", None) or [])
    prev_season = int(_f(getattr(session, "season_calendar_year", 0))) - 1
    out = []
    for h in hist:
        if not isinstance(h, dict):
            continue
        # Summer deals: no in-season calendar day, from the season that just ended.
        if h.get("calendar_day") is not None or int(_f(h.get("season_year"))) not in (prev_season, prev_season + 1):
            continue
        moved = [m for m in (h.get("moved_players") or []) if isinstance(m, dict)]
        weight = 0.0
        names = []
        for m in moved:
            ce = _ce()
            p, _t = ce._find_player_in_league(league, str(m.get("asset_id") or ""))
            o = _ovr(p) if p is not None else 0.0
            weight += max(0.0, o - 70.0)
            if p is not None:
                names.append({"name": ce._player_name(p), "ovr": round(o), "to": _team_label(session, str(m.get("acquiring_team_id") or ""))})
        weight += 4.0 * len(h.get("moved_picks") or [])
        out.append({
            "headline": str(h.get("headline") or "").replace("TRADE EXECUTED: ", ""),
            "teams": [_team_label(session, str(t)) for t in (h.get("participating_teams") or [])],
            "players": sorted(names, key=lambda r: -r["ovr"])[:3],
            "user": bool(h.get("user_involved")),
            "weight": round(weight, 1),
        })
    out.sort(key=lambda r: -r["weight"])
    return out[:6]


def _departures(session: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Free agents who left a club this summer (signed elsewhere)."""
    book = getattr(session, "fa_market_book", None) or {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    for e in (book.get("entries") or {}).values():
        if not isinstance(e, dict) or e.get("state") != "signed":
            continue
        frm = str(e.get("ufa_from_team_id") or e.get("previous_team_id") or e.get("from_team_id") or "")
        to = str(e.get("signed_team_id") or "")
        if frm and to and frm != to:
            out.setdefault(frm, []).append({"name": e.get("name"), "ovr": round(_f(e.get("overall"))), "to": _team_label(session, to)})
    for v in out.values():
        v.sort(key=lambda r: -r["ovr"])
    return out


def _unhappy(session: Any) -> List[Dict[str, Any]]:
    ents = getattr(session, "universe_players", None) or {}
    rows = []
    for tid, team, p in _nhl_players(session):
        o = _ovr(p)
        if o < 76:
            continue
        st = ((ents.get(_pid(p)) or {}).get("state") or {}) if isinstance(ents, dict) else {}
        morale = _f(st.get("morale"), 60)
        role = _f(st.get("role_satisfaction"), 70)
        trust = _f(st.get("gm_trust"), 60)
        gripe = None
        if role < 35:
            gripe = "unhappy with his role"
        elif trust < 25:
            gripe = "has lost trust in management"
        elif morale < 33:
            gripe = "morale has bottomed out"
        if gripe:
            rows.append(_player_card(session, p, tid, gripe=gripe, morale=round(morale)))
    try:
        from services.trade_demand_engine import ensure_trade_demands

        demands = ensure_trade_demands(session) or {}
        active = demands.get("active") or demands.get("demands") or {}
        for d in (active.values() if isinstance(active, dict) else active or []):
            if isinstance(d, dict) and d.get("player_name"):
                rows.append({"name": d.get("player_name"), "gripe": "has asked for a trade", "team": _team_label(session, str(d.get("team_id") or "")), "ovr": round(_f(d.get("ovr")))})
    except Exception:
        pass
    rows.sort(key=lambda r: -_f(r.get("ovr")))
    return rows[:8]


def _contract_years(session: Any, uid: str) -> Dict[str, Any]:
    ce = _ce()
    league_rows, mine = [], []
    for tid, team, p in _nhl_players(session):
        if ce._contract_years_remaining(p) != 1:
            continue
        try:
            rights = ce.resolved_rights_status(p)
        except Exception:
            rights = "UFA"
        card = _player_card(session, p, tid, rights=rights)
        league_rows.append(card)
        if tid == uid:
            mine.append(card)
    league_rows.sort(key=lambda r: -r["ovr"])
    mine.sort(key=lambda r: -r["ovr"])
    ufa = [r for r in league_rows if r.get("rights") == "UFA"]
    return {"headliners": ufa[:8], "total": len(league_rows), "ufa_total": len(ufa), "yours": mine[:8]}


def _holdouts(session: Any) -> List[Dict[str, Any]]:
    out = []
    for tid, team, p in _nhl_players(session):
        src = str((_contract(p) or {}).get("source") or "")
        if src in ("rfa_holdout_settled", "rfa_bridge", "arbitration"):
            label = {"rfa_holdout_settled": "ended his holdout", "rfa_bridge": "signed an RFA bridge deal", "arbitration": "went to arbitration"}[src]
            out.append(_player_card(session, p, tid, note=label))
    league = getattr(getattr(session, "sim", None), "league", None)
    for team in list(getattr(league, "teams", None) or []):
        for e in list(getattr(team, "rfa_rights", None) or []):
            if isinstance(e, dict) and e.get("qualified_unsigned"):
                out.append({"name": e.get("name"), "ovr": e.get("overall"), "note": "is still unsigned (QO tendered)",
                            "team": _team_label(session, str(getattr(team, "team_id", "")))})
    out.sort(key=lambda r: -_f(r.get("ovr")))
    return out[:6]


def _retirements(session: Any) -> List[Dict[str, Any]]:
    league = getattr(getattr(session, "sim", None), "league", None)
    sy = int(_f(getattr(session, "season_calendar_year", 0)))
    rows = []
    for p in list(getattr(league, "retired_players", None) or []):
        yr = int(_f(getattr(p, "retired_year", None) or getattr(p, "retirement_year", None)))
        if yr and yr >= sy - 1:
            rows.append({"name": _ce()._player_name(p), "ovr": round(_ovr(p)), "age": _age(p), "position": str(_ce()._player_pos(p) or "")})
    rows.sort(key=lambda r: -r["ovr"])
    return rows[:6]


def _watch_lists(session: Any, strength: Dict[str, float]) -> Dict[str, Any]:
    ce = _ce()
    try:
        from services.season_carryover import calder_history

        rookie_facts = calder_history(session, int(_f(getattr(session, "season_calendar_year", 0))))
    except Exception:
        rookie_facts = {}
    breakout, decline, rookies, skaters, goalies, dmen, forwards = [], [], [], [], [], [], []
    for tid, team, p in _nhl_players(session):
        o, a = _ovr(p), _age(p) or 27
        grp = _group(ce._player_pos(p))
        delta = _f(getattr(p, "season_ovr_delta", 0.0))
        try:
            pot = float(getattr(p, "potential", None) or getattr(p, "pot", None) or 0)
            pot = pot * 99 if pot <= 1.5 else pot
        except (TypeError, ValueError):
            pot = 0.0
        if a <= 23 and o >= 74 and (delta >= 2.5 or pot - o >= 7):
            breakout.append(_player_card(session, p, tid, delta=round(delta, 1), pot=round(pot) if pot else None))
        if a >= 34 and o >= 80:
            decline.append(_player_card(session, p, tid))
        facts = rookie_facts.get(_pid(p)) if isinstance(rookie_facts, dict) else None
        is_rookie = bool(facts.get("is_rookie")) if isinstance(facts, dict) and "is_rookie" in facts else (a <= 21 and bool(_contract(p).get("is_entry_level")))
        if is_rookie and o >= 70:
            rookies.append(_player_card(session, p, tid))
        team_s = float(strength.get(tid, 0.56))
        if grp == "G":
            goalies.append((o + 18.0 * (team_s - 0.56), _player_card(session, p, tid)))
        else:
            skaters.append((o + 22.0 * (team_s - 0.56), _player_card(session, p, tid)))
            (dmen if grp == "D" else forwards).append((o, _player_card(session, p, tid)))
    for lst in (breakout, decline, rookies):
        lst.sort(key=lambda r: -r["ovr"])
    top = lambda rows, n=3: [r for _, r in sorted(rows, key=lambda t: -t[0])[:n]]  # noqa: E731
    return {
        "breakout": breakout[:6],
        "decline": decline[:5],
        "rookies": rookies[:6],
        "awards": [
            {"award": "Hart", "favorites": top(skaters)},
            {"award": "Art Ross", "favorites": top(forwards)},
            {"award": "Norris", "favorites": top(dmen)},
            {"award": "Vezina", "favorites": top(goalies)},
            {"award": "Calder", "favorites": rookies[:3]},
        ],
    }


def _international(session: Any) -> Dict[str, Any]:
    try:
        from services import international_tournaments as it
    except Exception:
        return {}
    sy = int(_f(getattr(session, "season_calendar_year", 0)))
    st = getattr(session, "international", None) or {}
    upcoming = []
    for m in it.tournaments_for_season(sy):
        if m.get("kind") in ("four_nations", "olympics", "worlds"):
            upcoming.append({"name": m.get("name"), "kind": m.get("kind"), "start": m.get("start"), "end": m.get("end"),
                             "host": m.get("host_label") or m.get("host"),
                             "nhl_pause": m.get("kind") in ("four_nations", "olympics")})
    upcoming.append({"name": f"{sy + 1} World Juniors", "kind": "wjc", "start": f"{sy}-12-26", "end": f"{sy + 1}-01-05", "nhl_pause": False})
    upcoming.sort(key=lambda r: str(r.get("start") or ""))
    results, tension = [], []
    for h in list(st.get("history") or [])[-8:]:
        if int(_f(h.get("year"))) == sy and h.get("podium"):
            results.append({"name": h.get("name"), "gold": (it.NATIONS.get(h["podium"][0], (h["podium"][0],))[0]), "mvp": h.get("mvp")})
    for b in (st.get("tournaments") or {}).values():
        t = b.get("tension") if isinstance(b, dict) else None
        if int(_f((b or {}).get("year"))) == sy and isinstance(t, dict) and t.get("heated"):
            tension.append({
                "event": b.get("name"),
                "pair": [it.NATIONS.get(c, (c,))[0] for c in (t.get("pair") or [])],
                "demands": [{"name": d.get("name"), "team": d.get("team"), "wants": d.get("wants")} for d in (t.get("demands") or [])][:4],
                "frost": list(t.get("frost") or [])[:4],
            })
    wjc = [h for h in (getattr(session, "wjc_history", None) or []) if int(_f(h.get("year"))) == sy]
    if wjc:
        results.insert(0, {"name": f"{sy} World Juniors", "gold": wjc[-1].get("gold"), "mvp": (wjc[-1].get("mvp") or {}).get("name")})
    russia = None
    try:
        nxt = next((u for u in upcoming if u["kind"] in ("olympics", "four_nations")), None)
        if nxt:
            russia = bool(it.russia_reinstated(session, sy + 1))
    except Exception:
        russia = None
    return {"upcoming": upcoming, "results": results[:5], "tension": tension, "russia_reinstated": russia}


def _storylines(session: Any, uid: str, pre: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The feed: the biggest few items from every section, as headline cards."""
    out: List[Dict[str, Any]] = []
    cy = pre.get("contract_years") or {}
    for r in (cy.get("headliners") or [])[:2]:
        out.append({"kind": "contract", "tone": "gold", "title": f"{r['name']} plays for his next deal",
                    "body": f"{r['ovr']} OVR, UFA next summer. The biggest name in a {cy.get('ufa_total', 0)}-player UFA class.", "player": r})
    for r in (pre.get("unhappy") or [])[:2]:
        out.append({"kind": "unhappy", "tone": "red", "title": f"{r['name']} {r.get('gripe')}",
                    "body": f"{(r.get('team') or {}).get('name', '')}: watch for a trade request.", "player": r})
    for r in (pre.get("holdouts") or [])[:2]:
        out.append({"kind": "holdout", "tone": "blue", "title": f"{r['name']} {r.get('note')}", "body": (r.get("team") or {}).get("name", ""), "player": r})
    for t in (pre.get("international") or {}).get("tension") or []:
        names = ", ".join(f"{d['name']} ({d['team']})" for d in t.get("demands") or [])
        out.append({"kind": "tension", "tone": "red", "title": f"Bad blood: {' vs '.join(t.get('pair') or [])}",
                    "body": f"Carried over from the {t.get('event')}." + (f" Trade requests: {names}." if names else "")})
    for u in ((pre.get("international") or {}).get("upcoming") or []):
        if u.get("nhl_pause"):
            out.append({"kind": "intl", "tone": "blue", "title": f"{u['name']} in February",
                        "body": f"The NHL pauses {u.get('start')} to {u.get('end')}" + (f" · {u.get('host')}" if u.get("host") else "") + "."})
    for tr in (pre.get("trades") or [])[:2]:
        out.append({"kind": "trade", "tone": "neutral", "title": "Summer blockbuster" if tr.get("weight", 0) >= 20 else "Summer trade", "body": tr.get("headline")})
    for r in (pre.get("retirements") or [])[:1]:
        out.append({"kind": "retire", "tone": "neutral", "title": f"{r['name']} hangs them up", "body": f"Retired at {r.get('age')} as a {r['ovr']} OVR {r.get('position', '')}."})
    proj = pre.get("projections") or []
    all_in = [p for p in proj if (p.get("direction") or {}).get("key") == "all_in"]
    if all_in:
        out.append({"kind": "direction", "tone": "gold", "title": "Pushing every chip in",
                    "body": ", ".join(p["name"] for p in all_in[:4]) + ": capped to the ceiling for a run."})
    rebuild = [p for p in proj if (p.get("direction") or {}).get("key") == "rebuild"]
    if rebuild:
        out.append({"kind": "direction", "tone": "neutral", "title": "Tearing it down",
                    "body": ", ".join(p["name"] for p in rebuild[:4]) + ": the kids get the ice time this year."})
    for r in ((pre.get("watch") or {}).get("breakout") or [])[:1]:
        out.append({"kind": "breakout", "tone": "gold", "title": f"Breakout watch: {r['name']}", "body": f"{r['ovr']} OVR at {r.get('age')}" + (f", up {r['delta']} this summer." if _f(r.get("delta")) > 0 else "."), "player": r})
    return out


def _season_preview(session: Any, uid: str) -> Dict[str, Any]:
    strength = _strength_map(session)
    teams = getattr(session, "team_by_id", None) or {}
    signings = _offseason_signings(session)
    added: Dict[str, List[Dict[str, Any]]] = {}
    for s in signings:
        added.setdefault(s["team"]["id"], []).append(s)
    left = _departures(session)
    trades = _offseason_trades(session)
    traded_in: Dict[str, List[Dict[str, Any]]] = {}
    traded_out: Dict[str, List[Dict[str, Any]]] = {}
    league = getattr(getattr(session, "sim", None), "league", None)
    for h in list(getattr(league, "trade_history", None) or []):
        if not isinstance(h, dict) or h.get("calendar_day") is not None:
            continue
        for m in h.get("moved_players") or []:
            p, _t = _ce()._find_player_in_league(league, str((m or {}).get("asset_id") or ""))
            if p is None:
                continue
            rec = {"name": _ce()._player_name(p), "ovr": round(_ovr(p)), "via": "trade"}
            traded_in.setdefault(str(m.get("acquiring_team_id") or ""), []).append(rec)
            traded_out.setdefault(str(m.get("source_team_id") or ""), []).append(rec)
    offseason_year = int(_f(getattr(session, "season_calendar_year", 0))) - 1
    for tid0, team0 in teams.items():
        for p in list(getattr(team0, "roster", None) or []):
            c0 = _contract(p)
            prev_club = str(getattr(p, "ufa_from_team_id", "") or "")
            if not prev_club:
                # Last archived NHL line says where he played last season.
                cs = getattr(p, "career_stats", None)
                lines = [x for x in (cs.get("seasons") or []) if isinstance(x, dict) and str(x.get("league") or "NHL").upper() == "NHL"] if isinstance(cs, dict) else []
                if lines and lines[-1].get("team_id") is not None:
                    prev_club = str(lines[-1].get("team_id"))
            moved_fa = (
                str(c0.get("source") or "") in ("signed", "free_agent", "contract_desk", "user", "professional_tryout")
                and int(_f(c0.get("effective_season"))) == offseason_year + 1
                and prev_club and prev_club != str(tid0)
            )
            if moved_fa or _arrival(p, offseason_year) in ("Free agency", "Tryout"):
                if moved_fa:
                    left.setdefault(prev_club, []).append({"name": _ce()._player_name(p), "ovr": round(_ovr(p)), "to": _team_label(session, str(tid0))})
                rec = {"name": _ce()._player_name(p), "ovr": round(_ovr(p)), "via": "signed"}
                lst = added.setdefault(str(tid0), [])
                if not any(r.get("name") == rec["name"] for r in lst):
                    lst.append(rec)
    proj = []
    for tid, team in teams.items():
        tid = str(tid)
        s = float(strength.get(tid, 0.56))
        cap_space = None
        try:
            from services.franchise_sim import _team_cap_snapshot

            cap_space = _f(_team_cap_snapshot(team, getattr(session, "sim", None)).get("cap_space"), 0.0)
        except Exception:
            cap_space = None
        ins = sorted([{"name": a["name"], "ovr": round(_f(a.get("ovr"))), "via": "signed"} for a in added.get(tid, [])] + traded_in.get(tid, []), key=lambda r: -r["ovr"])
        outs = sorted([{**d, "via": "left"} for d in left.get(tid, [])] + traded_out.get(tid, []), key=lambda r: -r["ovr"])
        pts = _projected_points(s)
        proj.append({
            **_team_label(session, tid),
            "conference": str(getattr(team, "conference", "") or ""),
            "strength": round(s, 3),
            "proj_pts": pts,
            "range": [pts - 9, pts + 9],
            "direction": _direction(session, tid, team, s, cap_space),
            "cap_space": round(cap_space, 2) if cap_space is not None else None,
            "adds": ins[:3],
            "losses": outs[:3],
            "is_user": tid == uid,
        })
    proj.sort(key=lambda r: -r["proj_pts"])
    by_conf: Dict[str, List[Dict[str, Any]]] = {}
    for r in proj:
        by_conf.setdefault(r["conference"] or "League", []).append(r)
    for rows in by_conf.values():
        for i, r in enumerate(rows):
            r["conf_rank"] = i + 1
            r["in_playoffs"] = i < 8
    pre: Dict[str, Any] = {
        "projections": proj,
        "conferences": [{"name": k, "teams": v} for k, v in sorted(by_conf.items())],
        "trades": trades,
        "contract_years": _contract_years(session, uid),
        "unhappy": _unhappy(session),
        "holdouts": _holdouts(session),
        "retirements": _retirements(session),
        "international": _international(session),
        "watch": _watch_lists(session, strength),
    }
    # Cup favourites: top projections with a simple share of the strength.
    top = proj[:8]
    tot = sum(max(0.01, (r["strength"] - 0.40)) ** 2 for r in top) or 1.0
    pre["cup_odds"] = [{**_team_label(session, r["id"]), "pct": round(100.0 * max(0.01, (r["strength"] - 0.40)) ** 2 / tot * 0.55, 1)} for r in top[:6]]
    pre["storylines"] = _storylines(session, uid, pre)
    return pre
