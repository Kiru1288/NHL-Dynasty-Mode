"""What the sim screen shows while days go by.

Reads only what a day just added (games, trades, injuries, key dates) and keeps a short,
numbered list. The client asks a few times a second, so it holds plain values and never
walks the league.
"""

from __future__ import annotations

from typing import Any, Dict, List

FEED_MAX = 40
#: Dates worth a flag on the season track, in the words the sim screen uses.
MARKS = {
    "opening_night": "Opening night", "roster_freeze": "Holiday freeze", "wjc_start": "World Juniors",
    "wjc_final": "WJC final", "winter_classic": "Winter Classic", "all_star_weekend": "All-Star",
    "trade_deadline": "Deadline", "regular_season_finale": "Season ends", "playoffs_start": "Playoffs",
}


def _abbr(session: Any, tid: Any) -> str:
    t = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or getattr(t, "name", None) or tid or "")


def _name(session: Any, tid: Any) -> str:
    t = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    return str(getattr(t, "name", None) or _abbr(session, tid))


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def begin(session: Any) -> Dict[str, Any]:
    """Counters at the start of a sim, plus the key dates that lie ahead."""
    start = str((getattr(session, "_sim_progress", None) or {}).get("start_iso") or "")
    marks: List[Dict[str, str]] = []
    try:
        from services.nhl_season_calendar import season_anchor_event_markers

        for m in season_anchor_event_markers(int(session.season_calendar_year)):
            label = MARKS.get(str(m.get("type") or ""))
            if label and str(m["date"]) >= start:
                marks.append({"iso": str(m["date"]), "type": str(m["type"]), "label": label})
    except Exception:
        marks = []
    return {
        "games": len(getattr(session, "game_results", None) or []),
        "trades": len(getattr(_league(session), "trade_history", None) or []),
        "injury": str(((getattr(session, "injury_log_all", None) or [{}])[-1] or {}).get("id") or ""),
        "seq": 0,
        "marks": marks,
        "end_iso": _iso_at(session, int(getattr(session, "nhl_regular_season_last_index", 0) or 0)),
        "rows": [],
        "run": {"w": 0, "l": 0, "otl": 0, "gf": 0, "ga": 0},
        "games_n": 0,
        "trades_n": 0,
    }


def _iso_at(session: Any, idx: int) -> str:
    cal = getattr(session, "nhl_calendar", None) or []
    row = cal[idx] if 0 <= idx < len(cal) else {}
    return str((row or {}).get("iso") or "") if isinstance(row, dict) else ""


def _add(st: Dict[str, Any], **row: Any) -> None:
    st["seq"] += 1
    st["rows"].append({"n": st["seq"], **row})
    del st["rows"][:-FEED_MAX]


def after_day(session: Any, st: Dict[str, Any], iso: str) -> None:
    uid = str(getattr(session, "user_team_id", "") or "")
    for m in st["marks"]:
        if m["iso"] == iso:
            _add(st, kind="date", iso=iso, text=m["label"])

    games = getattr(session, "game_results", None) or []
    for g in games[min(st["games"], len(games)):]:
        st["games_n"] += 1
        if uid not in (str(g.get("home_id")), str(g.get("away_id"))):
            continue
        home = str(g.get("home_id")) == uid
        gf, ga = int(g.get("home_goals") or 0), int(g.get("away_goals") or 0)
        if not home:
            gf, ga = ga, gf
        won = gf > ga or str(g.get("shootout_winner_id") or "") == uid
        extra = bool(g.get("overtime") or g.get("ot") or g.get("shootout"))
        res = "W" if won else ("OTL" if extra else "L")
        st["run"]["w" if won else ("otl" if extra else "l")] += 1
        st["run"]["gf"] += gf
        st["run"]["ga"] += ga
        opp = g.get("away_id") if home else g.get("home_id")
        _add(st, kind="game", iso=str(g.get("calendar_iso") or iso), result=res, gf=gf, ga=ga, home=home,
             extra="SO" if g.get("shootout") else ("OT" if extra else ""),
             opp=_abbr(session, opp), opp_name=_name(session, opp), opp_id=str(opp))
    st["games"] = len(games)

    trades = getattr(_league(session), "trade_history", None) or []
    for t in trades[min(st["trades"], len(trades)):]:
        if not isinstance(t, dict):
            continue
        st["trades_n"] += 1
        teams = [str(x) for x in list(t.get("participating_teams") or [])][:3]
        moved = [m for m in list(t.get("moved_players") or []) if isinstance(m, dict)]
        moved.sort(key=lambda m: -float(m.get("ovr") or m.get("overall") or 0))
        _add(st, kind="trade", iso=str(t.get("calendar_iso") or iso), mine=uid in teams,
             teams=[_abbr(session, x) for x in teams], team_ids=teams,
             text=str(t.get("headline") or "").strip(),
             players=[str(m.get("name") or m.get("player_name") or "") for m in moved[:3]],
             pieces=len(moved) + len(t.get("moved_picks") or []))
    st["trades"] = len(trades)

    fresh: List[Dict[str, Any]] = []
    for row in reversed(getattr(session, "injury_log_all", None) or []):
        if str(row.get("id") or "") == st["injury"] or len(fresh) > 60:
            break
        fresh.append(row)
    if fresh:
        st["injury"] = str(fresh[0].get("id") or "")
        for row in reversed(fresh):
            if str(row.get("team_id") or "") == uid:
                _add(st, kind="injury", iso=iso, text=str(row.get("player_name") or row.get("player") or "A player"),
                     games=int(row.get("games") or 0), player_id=str(row.get("player_id") or ""))


def record_of(session: Any) -> Dict[str, Any]:
    """Club record and conference place for the header."""
    uid = str(getattr(session, "user_team_id", "") or "")
    table = getattr(session, "standings", None)
    recs = getattr(table, "records", None) or {}
    me = recs.get(uid)
    if me is None:
        return {}
    conf = getattr(me, "conference", None)
    above = sum(1 for r in recs.values() if getattr(r, "conference", None) == conf and (r.points, r.wins) > (me.points, me.wins))
    return {"w": int(me.wins), "l": int(me.losses), "otl": int(getattr(me, "ot_losses", getattr(me, "otl", 0)) or 0),
            "pts": int(me.points), "gp": int(me.gp), "conf_rank": above + 1}
