"""Year-end clean-up so Year 5 loads, sims and saves like Year 1.

Only two kinds of thing go: people nobody can reach any more (undrafted juniors who aged out,
overseas depth who retired) and working copies of data that is kept somewhere else.
Season totals, awards, records, trades, drafts and every dossier stay.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Set

_log = logging.getLogger(__name__)

#: Full box scores are kept for this many seasons. Season and career totals are never dropped.
BOX_SEASONS = 2
#: Only what the draft recap shows. The full scouting file lives on the prospect.
_DRAFT_HEAVY = ("dossier", "chapter_profile", "rights_card", "analytics", "wjc_stats", "board_snapshot", "projected_stats")


def _pid(p: Any) -> str:
    return str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")


def _is_player(o: Any) -> bool:
    return hasattr(o, "identity") and hasattr(o, "ratings")


def _walk(root: Any, out: Set[int], depth: int = 6) -> None:
    stack: List[Any] = [(root, 0)]
    seen: Set[int] = set()
    while stack:
        o, d = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if _is_player(o):
            out.add(id(o))
        elif d < depth:
            if isinstance(o, dict):
                stack.extend((x, d + 1) for x in o.values())
            elif isinstance(o, (list, tuple, set)):
                stack.extend((x, d + 1) for x in o)


def _reachable(session: Any, league: Any) -> Set[int]:
    out: Set[int] = set()
    for t in getattr(league, "teams", None) or []:
        for v in list(vars(t).values()):
            if isinstance(v, (list, dict)):
                _walk(v, out)
    for k, v in list(vars(league).items()):
        if k not in ("players_by_id", "teams") and isinstance(v, (list, dict)):
            _walk(v, out)
    for k, v in list(vars(session).items()):
        if k not in ("_player_index_by_id", "team_by_id", "sim") and isinstance(v, (list, dict)):
            _walk(v, out)
    return out


def _notable(p: Any, pid: str, careers: Dict[str, Any]) -> bool:
    """Anyone with an NHL past, a draft slot or a place in the record books stays on file."""
    row = careers.get(pid)
    if isinstance(row, dict) and (row.get("seasons") or row.get("draft") or row.get("awards")):
        return True
    if pid.startswith("NHL_"):
        return True
    for name in ("drafted_by_team_id", "nhl_rights_team_id", "draft_overall", "rights_team_id"):
        if getattr(p, name, None) not in (None, "", 0):
            return True
    return False


def forget_unreachable_players(session: Any) -> int:
    league = getattr(getattr(session, "sim", None), "league", None)
    book = getattr(league, "players_by_id", None)
    if not isinstance(book, dict) or not book:
        return 0
    live = _reachable(session, league)
    try:
        from services.legacy_hall import ensure_legacy

        careers = ensure_legacy(session).get("players") or {}
    except Exception:
        careers = {}
    gone = [pid for pid, p in book.items() if id(p) not in live and not _notable(p, str(pid), careers)]
    for pid in gone:
        book.pop(pid, None)
    from services.draft_player_registry import rebuild_players_by_id

    rebuild_players_by_id(league, only_if_missing=True)
    index = getattr(session, "_player_index_by_id", None)
    if isinstance(index, dict):
        session._player_index_by_id = {}
        session._player_index_rev = -1
    return len(gone)


def _trim_relationships(session: Any) -> None:
    """Locker rooms keep bonds between current team-mates, not every pair who ever shared a room."""
    rooms = getattr(session, "universe_locker_rooms", None)
    teams = getattr(session, "team_by_id", None) or {}
    for tid, room in (rooms or {}).items():
        rel = room.get("relationships") if isinstance(room, dict) else None
        team = teams.get(str(tid)) or teams.get(tid)
        if not isinstance(rel, dict) or team is None:
            continue
        ids = {_pid(p) for a in ("roster", "ahl_roster", "injured_reserve") for p in getattr(team, a, None) or []}
        room["relationships"] = {k: v for k, v in rel.items() if all(x in ids for x in str(k).split("|"))}


def _trim_people(session: Any, ids: Iterable[str]) -> None:
    ids = set(ids)
    people = getattr(session, "universe_players", None)
    if isinstance(people, dict):
        for pid in [k for k in people if str(k) not in ids]:
            people.pop(pid, None)
    ties = getattr(session, "universe_reporter_relationships", None)
    if isinstance(ties, dict):
        for k in [k for k in ties if "|" in str(k) and str(k).split("|", 1)[1] not in ids]:
            ties.pop(k, None)
    roles = getattr(session, "special_teams_roles", None)
    if isinstance(roles, dict):
        for k in list(roles):
            row = roles[k]
            if str(k) not in ids:
                roles.pop(k, None)
            elif isinstance(row, dict) and isinstance(row.get("history"), list):
                row["history"] = row["history"][-20:]


def _trim_archives(session: Any) -> None:
    seasons = (getattr(session, "box_score_book", None) or {}).get("seasons")
    if isinstance(seasons, dict):
        from services.player_file import archive_season

        for y in sorted(seasons, key=str)[:-BOX_SEASONS]:
            try:
                archive_season(session, y)
            except Exception:  # keep the full boxes if they could not be summed
                continue
            seasons.pop(y, None)
    for row in getattr(session, "season_history", None) or []:
        if isinstance(row, dict) and isinstance(row.get("draft_results"), list):
            row["draft_results"] = [
                {k: v for k, v in r.items() if k not in _DRAFT_HEAVY} if isinstance(r, dict) else r for r in row["draft_results"]
            ]
    archive = getattr(session, "puck_archive", None)
    if isinstance(archive, dict):
        games = archive.get("games")
        if isinstance(archive.get("social"), list):
            archive["social"] = archive["social"][-3000:]
        if isinstance(games, list) and len(games) > 3000:
            archive["games"] = games[-3000:]


def _trim_stock(session: Any) -> None:
    """The draft board's weekly movement only matters for prospects still on a board."""
    stock = getattr(session, "draft_stock_history", None)
    league = getattr(getattr(session, "sim", None), "league", None)
    if not isinstance(stock, dict):
        return
    live: Set[str] = set()
    for block in getattr(league, "development_leagues", None) or []:
        for tm in (block.get("teams") if isinstance(block, dict) else None) or []:
            live.update(_pid(p) for p in tm.get("players") or [])
    for pid in [k for k in stock if str(k) not in live]:
        stock.pop(pid, None)


def clean_after_season(session: Any) -> Dict[str, int]:
    """Run once, when the new season is built."""
    out: Dict[str, int] = {}
    league = getattr(getattr(session, "sim", None), "league", None)
    try:
        out["players"] = forget_unreachable_players(session)
    except Exception:
        _log.exception("player clean-up failed")
    for step in (_trim_relationships, _trim_archives, _trim_stock):
        try:
            step(session)
        except Exception:
            _log.exception("%s failed", step.__name__)
    try:
        ids: Set[str] = set()
        for t in getattr(league, "teams", None) or []:
            for a in ("roster", "ahl_roster", "echl_roster", "injured_reserve", "prospect_pool", "prospects"):
                ids.update(_pid(p) for p in getattr(t, a, None) or [])
        ids.update(_pid(p) for p in getattr(league, "free_agents", None) or [])
        if ids:
            _trim_people(session, ids)
    except Exception:
        _log.exception("people clean-up failed")
    return out
