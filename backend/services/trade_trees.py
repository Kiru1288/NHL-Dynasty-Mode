"""Trade trees: every asset in a deal, what it turned into, and where it went next.

Built live from the league's trade history and pick registry, so a trade has a tree the
moment it is made (the old version waited for the season to be archived).
"""

from __future__ import annotations

import re

from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

MAX_DEPTH = 8


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def trade_iso(rec: Dict[str, Any]) -> str:
    """The date of a trade. Older CPU trades only stored the day number of their season."""
    iso = str(rec.get("calendar_iso") or "")
    if len(iso) >= 10 and iso[4] == "-":
        return iso[:10]
    try:
        from services.nhl_season_calendar import _preseason_bounds

        year = int(rec.get("season_year") or 0)
        start = _preseason_bounds(year)[0]
        return (start + timedelta(days=int(rec.get("calendar_day") or 0))).isoformat()
    except Exception:
        return ""


class _League:
    """One read of the league, shared by every branch in a request."""

    def __init__(self, session: Any):
        self.session = session
        self.league = getattr(getattr(session, "sim", None), "league", None)
        self.teams = {str(k): t for k, t in (getattr(session, "team_by_id", None) or {}).items()}
        self.trades = sorted(
            (t for t in (getattr(self.league, "trade_history", None) or []) if isinstance(t, dict)),
            key=lambda t: (int(t.get("season_year") or 0), trade_iso(t)),
        )
        self.registry = getattr(self.league, "draft_pick_registry", None) or {}
        self.where: Dict[str, Tuple[Any, str, str]] = {}
        for tid, tm in self.teams.items():
            for attr, level in (("roster", "NHL"), ("ahl_roster", "AHL"), ("echl_roster", "ECHL"),
                                ("prospect_pool", "Prospect"), ("injured_reserve", "NHL")):
                for p in getattr(tm, attr, None) or []:
                    self.where.setdefault(str(getattr(p, "id", "") or ""), (p, tid, level))
        for p in getattr(self.league, "free_agents", None) or []:
            self.where.setdefault(str(getattr(p, "id", "") or ""), (p, "", "Free agent"))
        self.moves: Dict[str, List[int]] = {}
        for i, t in enumerate(self.trades):
            for m in list(t.get("moved_players") or []) + list(t.get("moved_picks") or []):
                self.moves.setdefault(str(m.get("asset_id") or ""), []).append(i)
        try:
            from services.legacy_hall import ensure_legacy

            self.careers = ensure_legacy(session).get("players") or {}
        except Exception:
            self.careers = {}
        self.stats = getattr(session, "player_season_stats", None) or {}
        self.season = int(getattr(session, "season_calendar_year", 0) or 0)

    def abbr(self, tid: str) -> str:
        t = self.teams.get(str(tid))
        return str(getattr(t, "abbr", None) or getattr(t, "abbreviation", None) or getattr(t, "name", None) or "—")

    def club(self, tid: str) -> Dict[str, Any]:
        t = self.teams.get(str(tid))
        return {"id": str(tid), "abbr": self.abbr(tid), "name": str(getattr(t, "name", "") or "")}

    def produced(self, pid: str, club: str, from_season: int, to_season: Optional[int]) -> Dict[str, int]:
        """Regular-season line for this club only, between the trade that brought him and the one that sent him away."""
        out = {"gp": 0, "g": 0, "a": 0, "pts": 0, "w": 0}
        for r in (self.careers.get(pid) or {}).get("seasons") or []:
            if str(r.get("team_id")) != club or r.get("scope") not in (None, "regular"):
                continue
            sy = int(r.get("season") or 0)
            if sy < from_season or sy >= self.season or (to_season is not None and sy > to_season):
                continue
            for k in out:
                out[k] += int(r.get(k) or 0)
        if to_season is None or to_season >= self.season:
            row = self.stats.get(pid) or {}
            by_team = row.get("by_team") if isinstance(row, dict) else None
            part = (by_team or {}).get(club) if isinstance(by_team, dict) else None
            if part is None and isinstance(row, dict) and str(row.get("team_id") or "") == club:
                part = row
            for k in out:
                out[k] += int((part or {}).get(k) or 0)
        return out


def _ratings(p: Any) -> Tuple[Optional[int], Optional[int]]:
    if p is None:
        return None, None
    try:
        from app.sim_engine.economy.player_value import player_ovr_display, player_potential_display

        o = player_ovr_display(p)
        return int(round(o)), int(round(max(o, player_potential_display(p, ovr_display=o))))
    except Exception:
        return None, None


def _face(p: Any) -> Dict[str, Any]:
    if p is None:
        return {}
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        face = {k: v for k, v in merge_headshot_into_row({}, p).items() if v is not None}
        nid = getattr(p, "nhl_id", None) or getattr(p, "nhl_player_id", None)
        if nid:
            face["nhl_id"] = nid
        return face
    except Exception:
        return {}


def _details(p: Any, mv: Dict[str, Any], is_pick: bool) -> Dict[str, Any]:
    """Age, contract and draft slot: what you would check before judging the deal."""
    out: Dict[str, Any] = {"age_then": None if is_pick else mv.get("age"), "retained_pct": float(mv.get("retained_pct") or 0) or None}
    if p is None:
        return out
    ident = getattr(p, "identity", None)

    def pick(*names: str) -> Any:
        return next((v for n in names for o in (p, ident) for v in [getattr(o, n, None)] if v not in (None, "", 0) and not callable(v)), None)

    out["age"] = pick("age")
    out["draft_overall"] = pick("draft_overall_pick", "draft_overall", "draft_pick_overall", "overall_pick")
    out["draft_year"] = pick("draft_year")
    c = getattr(p, "contract", None)
    get = c.get if isinstance(c, dict) else (lambda k, d=None: getattr(c, k, d))
    try:
        hit, left = float(get("cap_hit_m") or get("aav_m") or 0), int(get("years_remaining") or 0)
        if hit > 0 and left > 0:
            out["contract"] = {"cap_hit": round(hit, 2), "years": left}
    except (TypeError, ValueError):
        pass
    return out


def _value(line: Dict[str, int], pos: str) -> float:
    if str(pos).upper().startswith("G"):
        return line["w"] * 2.0 + line["gp"] * 0.3
    return line["pts"] * (1.25 if "D" in str(pos).upper() else 1.0) + line["gp"] * 0.12


def _node(L: _League, mv: Dict[str, Any], idx: int, club: str, depth: int) -> Dict[str, Any]:
    """One asset that landed with ``club`` in trade ``idx``."""
    aid = str(mv.get("asset_id") or "")
    trade = L.trades[idx]
    is_pick = str(mv.get("asset_type") or "") == "pick"
    node: Dict[str, Any] = {"kind": "pick" if is_pick else "player", "id": aid, "children": [], "status": ""}
    pid = aid
    nxt = next((j for j in L.moves.get(aid, []) if j > idx), None)
    if is_pick:
        row = L.registry.get(aid) or {}
        node.update({"label": str(mv.get("display_name") or aid), "year": mv.get("year") or row.get("year"),
                     "round": mv.get("round") or row.get("round")})
        pid = ""
        if nxt is None:
            pid = str(row.get("selected_prospect_id") or "")
            if pid and str(row.get("selecting_team_id") or club) != club:
                pid = ""
            if pid:
                nxt = next((j for j in L.moves.get(pid, []) if j > idx), None)
            else:
                node["status"] = "Pick was never used" if row.get("resolved") else "Pick not made yet"
    p, now_tid, level = L.where.get(pid, (None, "", "")) if pid else (None, "", "")
    career = L.careers.get(pid) or {}
    if pid:
        ovr, pot = _ratings(p)
        pos = getattr(getattr(p, "identity", None), "position", None)
        pos = str(getattr(pos, "value", pos) or mv.get("position") or career.get("position") or "").split(".")[-1]
        name = str(getattr(getattr(p, "identity", None), "name", "") or career.get("name") or (mv.get("player_name") if not is_pick else "") or "Unknown player")
        node.update({"player_id": pid, "name": name, "pos": pos, "ovr": ovr, "pot": pot,
                     "ovr_then": mv.get("ovr"), "pot_then": mv.get("pot"), "face": _face(p)})
        line = L.produced(pid, club, int(trade.get("season_year") or 0),
                          int(L.trades[nxt].get("season_year") or 0) if nxt is not None else None)
        node["stats"] = line
        node["value"] = round(_value(line, pos), 1)
        node.update(_details(p, mv, is_pick))
        if is_pick:
            node["drafted"] = True
    if is_pick and str(mv.get("original_team_id") or club) not in (club, ""):
        node["pick_from"] = L.abbr(str(mv.get("original_team_id")))
    if nxt is not None:
        t2 = L.trades[nxt]
        moved = next((m for m in list(t2.get("moved_players") or []) + list(t2.get("moved_picks") or [])
                      if str(m.get("asset_id") or "") in (aid, pid)), {})
        if str(moved.get("source_team_id") or "") == club:
            dest = str(moved.get("acquiring_team_id") or "")
            along = [m for m in list(t2.get("moved_players") or []) + list(t2.get("moved_picks") or [])
                     if str(m.get("source_team_id") or "") == club and str(m.get("asset_id") or "") not in (aid, pid)]
            node["next"] = {"trade_id": t2.get("trade_id"), "date": trade_iso(t2), "to": L.club(dest),
                            "with": [str(m.get("player_name") or m.get("display_name") or "a pick") for m in along]}
            node["status"] = f"Traded to {L.abbr(dest)}"
            if depth < MAX_DEPTH:
                node["children"] = _haul(L, nxt, club, depth + 1, sent=dest)
            return node
    if pid and not node["status"]:
        if p is None:
            node["status"] = "Retired" if career.get("retired_season") else "Left the league"
        elif now_tid == club:
            node["status"] = "Still here" if level == "NHL" else f"Still here ({level})"
            node["here"] = True
        elif now_tid:
            node["status"] = f"Left. Now with {L.abbr(now_tid)}"
        else:
            node["status"] = "Left as a free agent"
    return node


def _haul(L: _League, idx: int, club: str, depth: int, sent: str = "") -> List[Dict[str, Any]]:
    """Everything ``club`` received in trade ``idx`` (from ``sent`` when a club is named)."""
    t = L.trades[idx]
    out = []
    for mv in list(t.get("moved_players") or []) + list(t.get("moved_picks") or []):
        if str(mv.get("acquiring_team_id") or "") != club:
            continue
        out.append(_node(L, mv, idx, club, depth))
    return out


def _total(nodes: List[Dict[str, Any]], seen: Optional[set] = None) -> float:
    seen = seen if seen is not None else set()
    total = 0.0
    for n in nodes:
        nid = (n.get("player_id") or n["id"], (n.get("next") or {}).get("trade_id"))
        if nid in seen:
            continue
        seen.add(nid)
        total += float(n.get("value") or 0) + _total(n["children"], seen)
    return total


def list_trades(session: Any, team_id: str = "", query: str = "", limit: int = 120) -> Dict[str, Any]:
    """The index: newest first, light rows only."""
    L = _League(session)
    uid = str(getattr(session, "user_team_id", "") or "")
    q = str(query or "").strip().lower()
    rows: List[Dict[str, Any]] = []
    for i in range(len(L.trades) - 1, -1, -1):
        t = L.trades[i]
        clubs = [str(x) for x in t.get("participating_teams") or []]
        if team_id and str(team_id) not in clubs:
            continue
        moved = list(t.get("moved_players") or [])
        picks = list(t.get("moved_picks") or [])
        names = [str(m.get("player_name") or "") for m in moved]
        if q and not any(q in n.lower() for n in names):
            continue
        ids = [str(m.get("asset_id") or "") for m in moved + picks]
        later = sum(1 for a in ids if any(j > i for j in L.moves.get(a, [])))
        rows.append({
            "trade_id": t.get("trade_id"), "date": trade_iso(t), "season": t.get("season_year"),
            "teams": [L.club(c) for c in clubs], "players": names, "picks": len(picks),
            "moved_again": later, "user": uid in clubs or bool(t.get("user_involved")),
        })
        if len(rows) >= max(1, int(limit)):
            break
    return {"trades": rows, "total": len(L.trades), "user_team_id": uid}


def trade_tree(session: Any, trade_id: str) -> Dict[str, Any]:
    L = _League(session)
    idx = next((i for i, t in enumerate(L.trades) if str(t.get("trade_id")) == str(trade_id)), None)
    if idx is None:
        raise ValueError("That trade is not on file")
    t = L.trades[idx]
    sides = []
    for club in [str(x) for x in t.get("participating_teams") or []]:
        nodes = _haul(L, idx, club, 0)
        sides.append({"team": L.club(club), "nodes": nodes, "value": round(_total(nodes), 1)})
    ranked = sorted(sides, key=lambda s: -s["value"])
    verdict = {"team_id": "", "text": "Too early to call"}
    if len(ranked) >= 2 and ranked[0]["value"] + ranked[1]["value"] >= 20:
        a, b = ranked[0], ranked[1]
        gap = (a["value"] - b["value"]) / max(1.0, a["value"] + b["value"])
        if gap < 0.12:
            verdict = {"team_id": "", "text": "Even so far"}
        else:
            verdict = {"team_id": a["team"]["id"], "text": f"{a['team']['abbr']} {'ahead' if gap < 0.35 else 'winning big'} so far"}
    return {"trade_id": t.get("trade_id"), "date": trade_iso(t), "season": t.get("season_year"),
            "sides": sides, "verdict": verdict, "user_team_id": str(getattr(session, "user_team_id", "") or "")}


# ---------------------------------------------------------------------------
# Career transactions, for the dossier.


def _date_from_season(season: Any) -> str:
    try:
        return f"{int(season)}-{str(int(season) + 1)[-2:]}"
    except (TypeError, ValueError):
        return ""


_DEAL = re.compile(r"^Signed an? (\d+)-year (.*?) at \$([\d.]+)M")
_DEAL_KIND = {"ELC": "Entry-level deal", "ENTRY_LEVEL": "Entry-level deal", "AHL": "AHL deal", "ECHL": "ECHL deal", "TWO_WAY": "Two-way deal", "PTO": "Tryout"}


def _plain_deal(summary: str, detail: str) -> Tuple[str, str]:
    m = _DEAL.match(summary)
    if not m:
        return summary, detail
    n = int(m.group(1))
    kind = _DEAL_KIND.get(m.group(2).strip().upper().replace(" ", "_").replace("-", "_"), "")
    return f"Signed for {n} year{'' if n == 1 else 's'}, ${m.group(3)}M a year", detail or kind


def career_transactions(session: Any, player_id: str) -> List[Dict[str, Any]]:
    """Drafted, signed, traded, waived, called up, sent down: one list, newest first."""
    pid = str(player_id)
    L = _League(session)
    rows: List[Dict[str, Any]] = []
    p = L.where.get(pid, (None, "", ""))[0]
    for i in L.moves.get(pid, []):
        t = L.trades[i]
        mv = next((m for m in t.get("moved_players") or [] if str(m.get("asset_id") or "") == pid), None)
        if mv is None:
            continue
        src, dst = str(mv.get("source_team_id") or ""), str(mv.get("acquiring_team_id") or "")
        others = [m for m in list(t.get("moved_players") or []) + list(t.get("moved_picks") or [])
                  if str(m.get("source_team_id") or "") == dst]
        got = ", ".join(str(m.get("player_name") or m.get("display_name") or "a pick") for m in others[:4])
        rows.append({"date": trade_iso(t), "season": t.get("season_year"), "kind": "trade", "title": f"Traded to {L.abbr(dst)}",
                     "detail": f"{L.abbr(src)} received {got}" if got else f"From {L.abbr(src)}",
                     "from": L.club(src), "to": L.club(dst), "trade_id": t.get("trade_id")})
    for r in list(getattr(p, "transactions", None) or []) if p is not None else []:
        if not isinstance(r, dict) or r.get("type") == "trade":
            continue  # trades come from the league's own record above
        kind = str(r.get("type") or "move")
        title, detail = _plain_deal(str(r.get("summary") or ""), str(r.get("detail") or ""))
        rows.append({"date": str(r.get("iso") or ""), "season": r.get("season"), "kind": kind, "title": title,
                     "detail": detail, "to": L.club(str(r.get("team_id"))) if r.get("team_id") not in (None, "") else None})
    book = (getattr(session, "dossier_roster_moves", None) or {}).get(pid) or []
    have = {(r["date"], r["kind"]) for r in rows}
    words = {"nhl": "Called up to the NHL", "ahl": "Sent to the AHL", "echl": "Sent to the ECHL", "waivers": "Placed on waivers"}
    for m in book:
        loc = str(m.get("location") or m.get("action") or "").lower()
        kind = "callup" if loc == "nhl" else "waivers" if "waiv" in loc else "senddown"
        if (str(m.get("date") or ""), kind) in have:
            continue
        rows.append({"date": str(m.get("date") or ""), "season": None, "kind": kind,
                     "title": words.get(loc, loc.replace("_", " ").capitalize()), "detail": "",
                     "to": L.club(str(m.get("team") or ""))})
    rows.extend(_club_changes(L, p, pid))
    rows.sort(key=lambda r: str(r["date"] or _date_from_season(r["season"])), reverse=True)
    draft = _draft_line(L, p, pid)
    if draft:
        rows.append(draft)
    return rows


def _club_changes(L: _League, p: Any, pid: str) -> List[Dict[str, Any]]:
    """Moves from before this franchise, read from which club each past NHL season was played for."""
    seasons = [r for r in ((getattr(p, "career_stats", None) or {}).get("seasons") or [])
               if isinstance(r, dict) and r.get("source") == "nhl_api" and str(r.get("league") or "NHL").upper() == "NHL"]
    if not seasons:
        return []
    clubs = {}
    for t in L.teams.values():
        full = f"{getattr(t, 'city', '') or ''} {getattr(t, 'name', '') or ''}".strip().lower()
        clubs[full] = clubs[str(getattr(t, "name", "") or "").strip().lower()] = str(getattr(t, "team_id", None) or getattr(t, "id", ""))

    def club(name: str) -> Optional[Dict[str, Any]]:
        tid = clubs.get(name.strip().lower())
        return L.club(tid) if tid else None

    rows: List[Dict[str, Any]] = []
    stint: Dict[str, Any] = {}
    for r in sorted(seasons, key=lambda r: str(r.get("season") or "")):
        name, season = str(r.get("team") or ""), str(r.get("season") or "")
        if not name or name == "\u2014":
            continue
        if stint.get("team") != name:
            if stint:
                n = len(stint["seasons"])
                rows.append({"date": season, "season": season, "kind": "moved", "title": f"Joined the {name}",
                             "detail": f"After {stint['gp']} games over {n} season{'' if n == 1 else 's'} with the {stint['team']}",
                             "from": club(stint["team"]), "to": club(name)})
            else:
                rows.append({"date": season, "season": season, "kind": "debut", "title": "First NHL season",
                             "detail": f"With the {name}", "to": club(name)})
            stint = {"team": name, "gp": 0, "seasons": set()}
        stint["gp"] += int(r.get("gp") or 0)
        stint["seasons"].add(season)
    return rows


def _draft_line(L: _League, p: Any, pid: str) -> Optional[Dict[str, Any]]:
    career = L.careers.get(pid) or {}
    d = career.get("draft") if isinstance(career.get("draft"), dict) else {}
    ident = getattr(p, "identity", None)

    def pick(*names: str) -> Any:
        for n in names:
            for o in (p, ident):
                v = getattr(o, n, None) if o is not None else None
                if v not in (None, "", 0):
                    return v
        return None

    year = d.get("season") or d.get("draft_year") or pick("draft_year")
    rnd = d.get("round") or pick("draft_round")
    overall = d.get("overall") or d.get("overall_pick") or pick("draft_overall", "draft_pick_overall", "overall_pick")
    tid = str(d.get("team_id") or pick("drafted_by_team_id", "draft_team_id", "drafted_by") or "")
    if not year or not (rnd or overall):
        return None
    where = f"Round {rnd}, #{overall} overall" if rnd and overall else f"#{overall} overall" if overall else f"Round {rnd}"
    club = L.club(tid) if tid in L.teams else None
    return {"date": str(year), "season": year, "kind": "draft", "title": f"Drafted by {club['abbr']}" if club else "Drafted", "detail": where, "to": club}
