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


def _evaluations(players: Dict[str, Any], rows: List[Dict[str, Any]], season_year: int) -> List[Dict[str, Any]]:
    """One line per player in camp: rating, change over a year, ceiling, and where the job stands."""
    try:
        from services.franchise_sim import shown_ovr_and_potential
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for g, slots in LINEUP_SLOTS.items():
        group = sorted([r for r in rows if r["group"] == g], key=lambda r: (-r["ovr"], r["level"] != "NHL"))
        safe = max(0, slots - (1 if g == "G" else 2))
        cut = group[min(slots, len(group)) - 1]["ovr"] if group else 0
        unopposed = sum(1 for i, r in enumerate(group) if safe <= i < slots + 2 and r["ovr"] >= cut - 6) <= slots - safe
        for i, r in enumerate(group):
            p = players.get(r["player_id"])
            if p is None:
                continue
            ovr, pot = shown_ovr_and_potential(p)
            points = [h for h in (getattr(p, "rating_history", None) or []) if isinstance(h, dict) and h.get("ovr") is not None]
            year = [h for h in points if int(_f(h.get("season"))) == season_year - 1]
            before = round(_f(year[0].get("ovr"))) if year else None
            status = "in" if i < safe or (unopposed and i < slots) else "fight" if r["ovr"] >= cut - 6 and i < slots + 2 else "extra" if r["level"] == "NHL" else "farm"
            out.append({**r, "ovr": round(_f(ovr)), "pot": round(max(_f(pot), _f(ovr))), "before": before,
                        "change": (round(_f(ovr)) - before) if before else None, "status": status})
    out.sort(key=lambda r: -r["ovr"])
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
        "evaluations": _evaluations({_pid(p): p for p in nhl + ahl}, invited, season_year),
        "cap": cap,
        "last_season": last,
        "expectation": _expectation(last),
        "outlook": _safe_outlook(session, uid),
        "preview": _safe_preview(session, uid),
        "outlook_version": 4,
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
        or int(_f(camp.get("outlook_version"))) < 4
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
        if m.get("kind") in ("four_nations", "world_cup", "olympics", "worlds"):
            upcoming.append({"name": m.get("name"), "kind": m.get("kind"), "start": m.get("start"), "end": m.get("end"),
                             "host": m.get("host_label") or m.get("host"),
                             "nhl_pause": m.get("kind") in ("four_nations", "world_cup", "olympics")})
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
        nxt = next((u for u in upcoming if u["kind"] in ("olympics", "four_nations", "world_cup")), None)
        if nxt:
            russia = bool(it.russia_reinstated(session, sy + 1))
    except Exception:
        russia = None
    return {"upcoming": upcoming, "results": results[:5], "tension": tension, "russia_reinstated": russia}


def _day(iso: Any) -> str:
    from datetime import date

    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return ""
    return f"{d.strftime('%B')} {d.day}"


def _storylines(session: Any, uid: str, pre: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The feed: the biggest few items from every section, as headline cards."""
    out: List[Dict[str, Any]] = []
    cy = pre.get("contract_years") or {}
    for r in (cy.get("headliners") or [])[:2]:
        out.append({"kind": "contract", "tone": "gold", "title": f"{r['name']} is playing for a new deal",
                    "body": f"{r['ovr']} OVR, UFA next summer. The biggest name in a {cy.get('ufa_total', 0)}-player UFA class.", "player": r})
    for r in (pre.get("unhappy") or [])[:2]:
        out.append({"kind": "unhappy", "tone": "red", "title": f"{r['name']}: {r.get('gripe')}",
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
                        "body": f"The NHL stops from {_day(u.get('start'))} to {_day(u.get('end'))}." + (f" Host: {u.get('host')}." if u.get("host") else "")})
    for tr in (pre.get("trades") or [])[:2]:
        out.append({"kind": "trade", "tone": "neutral", "title": "Summer blockbuster" if tr.get("weight", 0) >= 20 else "Summer trade",
                    "body": ", ".join(f"{p['name']} ({p['ovr']}) to {(p.get('to') or {}).get('name') or (p.get('to') or {}).get('abbr')}" for p in tr.get("players") or []) or tr.get("headline")})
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
    for r in (pre.get("milestones") or [])[:2]:
        out.append({"kind": "milestone", "tone": "gold", "title": f"{r['name']} closes in on {r.get('milestone')}",
                    "body": f"{r.get('need')} to go, {r.get('when')} at last season's pace.", "player": r})
    for r in ((pre.get("movers") or {}).get("fallers") or [])[:1]:
        out.append({"kind": "decline", "tone": "red", "title": f"{r['name']} slipped this summer",
                    "body": f"Down {abs(int(_f(r.get('delta'))))} to {r['ovr']} OVR. {(r.get('team') or {}).get('name', '')} will notice.", "player": r})
    for r in ((pre.get("office") or {}).get("rules") or []):
        if r.get("status") == "passed":
            out.append({"kind": "rules", "tone": "blue", "title": f"New rule: {r.get('title')}",
                        "body": (r.get("summary") or "") + (f" Passed {r.get('votes')}." if r.get("votes") else "")})
    for c in ((pre.get("office") or {}).get("coaches") or []):
        if c.get("hot_seat") and not c.get("is_user"):
            out.append({"kind": "coach", "tone": "red", "title": f"{c.get('name')} on the hot seat",
                        "body": f"Another slow start could cost the {c.get('abbr') or ''} coach the job."})
            break
    sched = pre.get("schedule") or {}
    if sched.get("longest_road_trip", 0) >= 5:
        out.append({"kind": "schedule", "tone": "neutral", "title": f"A {sched['longest_road_trip']}-game road trip awaits",
                    "body": f"It starts {_day(sched.get('road_trip_starts')) or 'mid-season'}. You also play {sched.get('back_to_backs', 0)} back-to-backs."})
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
    # v3 sections: what the whole league looks like going in, not just your club.
    for key, fn in (
        ("units", lambda: _units(session, uid)),
        ("movers", lambda: _summer_movers(session, uid)),
        ("milestones", lambda: _milestones(session, uid)),
        ("schedule", lambda: _schedule_preview(session, uid)),
        ("office", lambda: _league_office(session, uid, proj)),
    ):
        try:
            pre[key] = fn()
        except Exception:
            pre[key] = {}
    pre["storylines"] = _storylines(session, uid, pre)
    return pre



# ---------------------------------------------------------------------------
# Season preview v3: units, summer movers, milestones, schedule, league office
# ---------------------------------------------------------------------------
def _is_g(p: Any) -> bool:
    return _group(str(_ce()._player_pos(p) or "")) == "G"


def _avg(vals: List[float]) -> float:
    vals = [v for v in vals if v]
    return sum(vals) / len(vals) if vals else 0.0


def _units(session: Any, uid: str) -> Dict[str, Any]:
    """Each club's forward group, defence, crease and depth, ranked across the league."""
    teams = getattr(session, "team_by_id", None) or {}
    rows: List[Dict[str, Any]] = []
    for tid, team in teams.items():
        roster = [p for p in getattr(team, "roster", None) or [] if not getattr(p, "retired", False)]
        fw = sorted((p for p in roster if _group(str(_ce()._player_pos(p) or "")) == "F"), key=_ovr, reverse=True)
        de = sorted((p for p in roster if _group(str(_ce()._player_pos(p) or "")) == "D"), key=_ovr, reverse=True)
        gs = sorted((p for p in roster if _is_g(p)), key=_ovr, reverse=True)
        dressed = fw[:12] + de[:6] + gs[:2]
        ages = [a for a in (_age(p) for p in dressed) if a]
        g1 = _ovr(gs[0]) if gs else 0.0
        g2 = _ovr(gs[1]) if len(gs) > 1 else 0.0
        rows.append({
            **_team_label(session, str(tid)),
            "is_user": str(tid) == uid,
            "top6": round(_avg([_ovr(p) for p in fw[:6]]), 1),
            "bottom6": round(_avg([_ovr(p) for p in fw[6:12]]), 1),
            "top4d": round(_avg([_ovr(p) for p in de[:4]]), 1),
            "bottom_d": round(_avg([_ovr(p) for p in de[4:6]]), 1),
            "g1": round(g1), "g2": round(g2),
            "g1_name": _ce()._player_name(gs[0]) if gs else "",
            "crease": "Tandem" if gs and g1 - g2 <= 2 else ("Clear No. 1" if g1 - g2 >= 6 else "Starter + backup"),
            "avg_age": round(_avg([float(a) for a in ages]), 1),
            "star": (_ce()._player_name(max(dressed, key=_ovr)) if dressed else ""),
        })
    keys = ("top6", "bottom6", "top4d", "bottom_d", "g1", "avg_age")
    for k in keys:
        order = sorted(rows, key=lambda r: -r[k] if k != "avg_age" else r[k])
        for i, r in enumerate(order):
            r.setdefault("ranks", {})[k] = i + 1
    n = len(rows) or 32
    me = next((r for r in rows if r["is_user"]), None)
    read: List[str] = []
    if me:
        label = {"top6": "top-six forwards", "bottom6": "bottom-six depth", "top4d": "top-four defence",
                 "bottom_d": "third pair", "g1": "starting goalie"}
        for k, lab in label.items():
            rk = me["ranks"][k]
            if rk <= 5:
                read.append(f"Your {lab} rank #{rk} in the league: a real strength.")
            elif rk >= n - 4:
                read.append(f"Your {lab} rank #{rk} of {n}: the spot opponents will attack.")
    def top(k: str, m: int = 5) -> List[Dict[str, Any]]:
        return sorted(rows, key=lambda r: -r[k])[:m]
    return {
        "teams": sorted(rows, key=lambda r: r["ranks"]["top6"]),
        "best_forwards": top("top6"), "best_defence": top("top4d"), "best_goalies": top("g1"),
        "thin_creases": sorted(rows, key=lambda r: r["g1"])[:5],
        "oldest": sorted(rows, key=lambda r: -r["avg_age"])[:4],
        "youngest": sorted(rows, key=lambda r: r["avg_age"])[:4],
        "you": me, "your_read": read, "n_teams": n,
    }


def _summer_movers(session: Any, uid: str) -> Dict[str, Any]:
    """Biggest OVR changes between last season's final rating and camp."""
    season = int(_f(getattr(session, "season_calendar_year", 0)))
    moves: List[Dict[str, Any]] = []
    for tid, _team, p in _nhl_players(session):
        hist = [h for h in (getattr(p, "rating_history", None) or []) if isinstance(h, dict)]
        prev = [h for h in hist if int(_f(h.get("season"))) < season and h.get("ovr") is not None]
        if not prev:
            continue
        before = _f(prev[-1].get("ovr"))
        now = _ovr(p)
        delta = round(now - before)
        if delta == 0 or max(now, before) < 70:
            continue
        moves.append({"p": p, "tid": tid, "delta": delta, "before": round(before)})
    def cards(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [_player_card(session, r["p"], r["tid"], delta=r["delta"], before=r["before"]) for r in rows]
    risers = sorted((m for m in moves if m["delta"] > 0), key=lambda m: (-m["delta"], -_ovr(m["p"])))[:8]
    fallers = sorted((m for m in moves if m["delta"] < 0), key=lambda m: (m["delta"], -_ovr(m["p"])))[:8]
    yours = sorted((m for m in moves if m["tid"] == uid), key=lambda m: -abs(m["delta"]))[:10]
    net: Dict[str, int] = {}
    for m in moves:
        net[m["tid"]] = net.get(m["tid"], 0) + int(m["delta"])
    team_net = sorted(({**_team_label(session, t), "net": v, "is_user": t == uid} for t, v in net.items()), key=lambda r: -r["net"])
    return {"risers": cards(risers), "fallers": cards(fallers), "yours": cards(yours),
            "team_net_best": team_net[:4], "team_net_worst": list(reversed(team_net[-4:]))}


_SKATER_MILESTONES = (("gp", 1000, "games"), ("gp", 1500, "games"), ("g", 300, "goals"), ("g", 400, "goals"), ("g", 500, "goals"),
                      ("g", 600, "goals"), ("a", 500, "assists"), ("a", 750, "assists"), ("a", 1000, "assists"),
                      ("pts", 500, "points"), ("pts", 750, "points"), ("pts", 1000, "points"), ("pts", 1250, "points"),
                      ("pts", 1500, "points"))
_GOALIE_MILESTONES = (("gp", 500, "games"), ("gp", 750, "games"), ("w", 250, "wins"), ("w", 300, "wins"), ("w", 400, "wins"),
                      ("w", 500, "wins"), ("so", 50, "shutouts"))


def _milestones(session: Any, uid: str) -> List[Dict[str, Any]]:
    """Career milestones a player can reach this season at last season's pace."""
    out: List[Dict[str, Any]] = []
    for tid, _team, p in _nhl_players(session):
        cs = getattr(p, "career_stats", None)
        lines = [x for x in (cs.get("seasons") or []) if isinstance(x, dict) and str(x.get("league") or "NHL").upper() == "NHL"] if isinstance(cs, dict) else []
        if len(lines) < 3:
            continue
        tot: Dict[str, float] = {}
        for x in lines:
            for k in ("gp", "g", "a", "pts", "w", "so"):
                tot[k] = tot.get(k, 0.0) + _f(x.get(k) if k != "so" else (x.get("so") or x.get("shutouts")))
        if not tot.get("pts"):
            tot["pts"] = tot.get("g", 0.0) + tot.get("a", 0.0)
        last = lines[-1]
        pace = {k: _f(last.get(k)) for k in ("gp", "g", "a", "pts", "w", "so")}
        if not pace.get("pts"):
            pace["pts"] = pace.get("g", 0.0) + pace.get("a", 0.0)
        pace["gp"] = max(pace.get("gp", 0.0), 60.0 if not _is_g(p) else 40.0)
        table = _GOALIE_MILESTONES if _is_g(p) else _SKATER_MILESTONES
        best = None
        for stat, mark, label in table:
            have = tot.get(stat, 0.0)
            need = mark - have
            if need <= 0:
                continue
            if need <= max(1.0, pace.get(stat, 0.0) * 1.05):
                share = need / max(1.0, pace.get(stat, 1.0))
                if best is None or mark > best[1] or (mark == best[1] and share < best[3]):
                    best = (stat, mark, label, share, int(have), int(need))
        if best:
            stat, mark, label, share, have, need = best
            when = "early in the season" if share < 0.35 else ("by midseason" if share < 0.7 else "late in the season")
            out.append(_player_card(session, p, tid, milestone=f"{mark} {label}", have=have, need=need, when=when,
                                    is_user=tid == uid))
    out.sort(key=lambda r: (-int(str(r.get("milestone", "0")).split()[0]), r.get("need", 0)))
    return out[:14]


def _schedule_preview(session: Any, uid: str) -> Dict[str, Any]:
    """Your opening stretch, back-to-backs, the longest road trip and opening night."""
    sched = [g for g in (getattr(session, "schedule", None) or []) if not getattr(g, "is_playoff", False)]
    cal = list(getattr(session, "nhl_calendar", None) or [])

    def iso(day: int) -> str:
        if 0 <= int(day) < len(cal) and isinstance(cal[int(day)], dict):
            return str(cal[int(day)].get("iso") or "")
        return ""

    if not sched:
        return {}
    mine = sorted((g for g in sched if str(g.home_id) == uid or str(g.away_id) == uid), key=lambda g: int(g.day))
    first10 = []
    for g in mine[:10]:
        home = str(g.home_id) == uid
        opp = str(g.away_id if home else g.home_id)
        first10.append({"date": iso(g.day), "home": home, "opp": _team_label(session, opp)})
    b2b = sum(1 for a, b in zip(mine, mine[1:]) if int(b.day) - int(a.day) == 1)
    trip = best_trip = 0
    trip_start = best_start = None
    for g in mine:
        if str(g.away_id) == uid:
            trip += 1
            if trip == 1:
                trip_start = g
            if trip > best_trip:
                best_trip, best_start = trip, trip_start
        else:
            trip = 0
    home_n = sum(1 for g in mine if str(g.home_id) == uid)
    first_day = min(int(g.day) for g in sched)
    opening = [{"home": _team_label(session, str(g.home_id)), "away": _team_label(session, str(g.away_id))}
               for g in sched if int(g.day) == first_day]
    oct_games = [g for g in mine if iso(g.day)[5:7] == "10"]
    oct_opp = [_f(getattr(session, "strength_map", {}).get(str(g.away_id if str(g.home_id) == uid else g.home_id), 0.56))
               for g in oct_games] if getattr(session, "strength_map", None) else []
    return {
        "games": len(mine), "home": home_n, "away": len(mine) - home_n, "back_to_backs": b2b,
        "longest_road_trip": best_trip, "road_trip_starts": iso(best_start.day) if best_start else "",
        "first_ten": first10, "opening_night": {"date": iso(first_day), "games": opening},
        "october_games": len(oct_games),
        "october_difficulty": ("Tough" if oct_opp and _avg(oct_opp) >= 0.60 else ("Soft" if oct_opp and _avg(oct_opp) <= 0.53 else "Average")) if oct_opp else "",
    }


def _league_office(session: Any, uid: str, proj: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Cap room around the league, coaches under pressure and the rule book changes."""
    cap_rows = [r for r in proj if r.get("cap_space") is not None]
    cap_sorted = sorted(cap_rows, key=lambda r: -r["cap_space"])
    you_cap = next((r for r in cap_sorted if r.get("is_user")), None)
    cap = {
        "most_room": [{**_team_label(session, r["id"]), "cap_space": r["cap_space"]} for r in cap_sorted[:5]],
        "tightest": [{**_team_label(session, r["id"]), "cap_space": r["cap_space"]} for r in list(reversed(cap_sorted))[:5]],
        "you": {"cap_space": you_cap["cap_space"], "rank": cap_sorted.index(you_cap) + 1} if you_cap else None,
    }
    coaches: List[Dict[str, Any]] = []
    for tid, team in (getattr(session, "team_by_id", None) or {}).items():
        c = getattr(team, "coach", None)
        if c is None:
            continue
        sec = _f(getattr(c, "job_security", 0.6), 0.6)
        hot = bool(getattr(c, "hot_seat", False)) or sec < 0.35
        if hot or str(tid) == uid:
            strat = str(getattr(getattr(c, "tactics", None), "pace_preference", "") or "")
            coaches.append({**_team_label(session, str(tid)), "name": str(getattr(c, "name", "") or ""),
                            "security": round(sec * 100), "hot_seat": hot, "is_user": str(tid) == uid,
                            "years_left": getattr(c, "contract_years_remaining", None),
                            "style": strat.split(".")[-1].replace("_", " ").lower() if strat else ""})
    coaches.sort(key=lambda r: (not r["is_user"], r["security"]))
    rules: List[Dict[str, Any]] = []
    gov = getattr(session, "league_governance", None) or {}
    season = int(_f(getattr(session, "season_calendar_year", 0)))
    meeting = (gov.get("meetings") or {}).get(str(season - 1)) or (gov.get("meetings") or {}).get(str(season)) or {}
    for pr in meeting.get("proposals") or []:
        if not isinstance(pr, dict):
            continue
        tally = pr.get("tally") or {}
        rules.append({"title": pr.get("title"), "category": pr.get("category_label"), "status": pr.get("status"),
                      "summary": pr.get("summary"), "votes": f"{tally.get('yes', 0)}-{tally.get('no', 0)}",
                      "your_vote": pr.get("user_vote"),
                      "effects": [e.get("label", "") + " " + e.get("text", "") for e in (pr.get("effects") or [])][:3]})
    rules.sort(key=lambda r: r.get("status") != "passed")
    return {"cap": cap, "coaches": coaches[:8], "rules": rules[:8]}
