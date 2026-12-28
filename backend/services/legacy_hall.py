"""Franchise Identity + Legacy Hall: the save's permanent history and each club's identity.

Everything lives in one pickle-safe dict, ``session.legacy`` (see ``ensure_legacy``):

* ``franchises[tid]``   permanent record keyed by the stable team id. Branding is a list
  of identity *versions*; a rebrand appends a version, it never touches the team id,
  rosters, standings, contracts or history. Every finalized season row stores the
  identity version the club wore that season, so history keeps its old name.
* ``seasons[year]``     one row per finalized season: standings, champion, finalist,
  playoff series, awards, draft class, coverage flags. Written once per season at the
  rollover boundary (``archive_legacy_season``), idempotent by year.
* ``players[pid]``      compact career records: one line per regular season the save
  simulated (real-NHL imports keep their imported lines, flagged ``source="import"``).
  Career totals and leaderboards are derived on read, never stored twice.
* ``trades``            compact copies of completed trades (``league.trade_history``),
  keeping the original valuation the trade engine recorded at the time.
* ``captaincy[tid]``    every captaincy tenure, appended, never overwritten.
* ``h2h["a|b"]``        cumulative regular-season and playoff meetings (rivalries).
* ``events``            dedup'd historical events (championships, milestones, rebrands,
  captaincy changes, inductions). The id is deterministic, so retries never duplicate.
* ``hof`` / ``retired_numbers`` / ``philosophy``.

Nothing here invents history. Seasons before the save started tracking are "unknown",
not zero; a stat with no source is omitted. Expensive work happens only at the season
boundary; API reads are targeted (one franchise, one player, one season, one page).
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

log = logging.getLogger(__name__)

LEGACY_VERSION = 1
# Bump when a derived archive's mapping changes; ensure_legacy then runs repair_legacy once.
LEGACY_SCHEMA = 3

# Known club colours (primary, secondary, accent, neutral). Colours only, no marks:
# crests are built in the studio from original primitives.
_CLUB_COLORS: Dict[str, Tuple[str, str, str, str]] = {
    "ANA": ("#F47A38", "#000000", "#B9975B", "#FFFFFF"), "BOS": ("#FFB81C", "#000000", "#FFFFFF", "#1A1A1A"),
    "BUF": ("#003087", "#FFB81C", "#FFFFFF", "#ADAFAA"), "CGY": ("#C8102E", "#F1BE48", "#111111", "#FFFFFF"),
    "CAR": ("#CE1126", "#000000", "#A4A9AD", "#FFFFFF"), "CHI": ("#CF0A2C", "#000000", "#FFD100", "#FFFFFF"),
    "COL": ("#6F263D", "#236192", "#A2AAAD", "#FFFFFF"), "CBJ": ("#002654", "#CE1126", "#A4A9AD", "#FFFFFF"),
    "DAL": ("#006847", "#8F8F8C", "#111111", "#FFFFFF"), "DET": ("#CE1126", "#FFFFFF", "#8A0E1C", "#F2F2F2"),
    "EDM": ("#041E42", "#FF4C00", "#FFFFFF", "#D9D9D9"), "FLA": ("#041E42", "#C8102E", "#B9975B", "#FFFFFF"),
    "LAK": ("#111111", "#A2AAAD", "#FFFFFF", "#572A84"), "MIN": ("#154734", "#A6192E", "#EAAA00", "#DDCBA4"),
    "MTL": ("#AF1E2D", "#192168", "#FFFFFF", "#F2F2F2"), "NSH": ("#FFB81C", "#041E42", "#FFFFFF", "#1A1A1A"),
    "NJD": ("#CE1126", "#000000", "#FFFFFF", "#F2F2F2"), "NYI": ("#00539B", "#F47D30", "#FFFFFF", "#F2F2F2"),
    "NYR": ("#0038A8", "#CE1126", "#FFFFFF", "#F2F2F2"), "OTT": ("#C52032", "#000000", "#C2912C", "#FFFFFF"),
    "PHI": ("#F74902", "#000000", "#FFFFFF", "#F2F2F2"), "PIT": ("#000000", "#FCB514", "#FFFFFF", "#CFC493"),
    "SJS": ("#006D75", "#000000", "#EA7200", "#FFFFFF"), "SEA": ("#001628", "#99D9D9", "#E9072B", "#FFFFFF"),
    "STL": ("#002F87", "#FCB514", "#041E42", "#FFFFFF"), "TBL": ("#002868", "#FFFFFF", "#8DA9C4", "#F2F2F2"),
    "TOR": ("#00205B", "#FFFFFF", "#8DA9C4", "#F2F2F2"), "UTA": ("#6CACE4", "#010101", "#FFFFFF", "#F2F2F2"),
    "VAN": ("#00205B", "#00843D", "#041C2C", "#FFFFFF"), "VGK": ("#B4975A", "#333F42", "#C8102E", "#FFFFFF"),
    "WSH": ("#041E42", "#C8102E", "#FFFFFF", "#F2F2F2"), "WPG": ("#041E42", "#004C97", "#AC162C", "#FFFFFF"),
}
_DEFAULT_COLORS = ("#1B2A55", "#C98A3C", "#FFFFFF", "#E8E4DA")

PHILOSOPHIES = {
    "draft_develop": "Draft and develop",
    "trade_established": "Trade for established talent",
    "homegrown": "Prioritize homegrown players",
    "win_now": "Pursue immediate contention",
    "patient_build": "Build patiently",
    "veteran_leadership": "Invest in veteran leadership",
    "continuity": "Favor long-term roster continuity",
    "flexibility": "Prioritize flexibility and future assets",
}

CREST_SHAPES = ("shield", "circle", "oval", "hexagon", "diamond", "banner", "roundel", "pennant", "star", "octagon", "arch", "chevron", "puck",
                "heater", "french", "scutum", "ticket")
CREST_SYMBOLS = ("none", "star", "crown", "puck", "sticks", "maple", "bolt", "peak", "wave", "wolf", "bear", "bird", "anchor",
                 "laurel", "wings", "flame", "skate", "trophy", "stars3")
JERSEY_STRIPES = ("none", "single", "double", "triple", "heritage", "split")
NUMBER_FONTS = ("block", "athletic", "serif", "rounded", "condensed")
# Logo maker lettering (numbers on jerseys keep the five above).
CREST_FONTS = NUMBER_FONTS + ("cartoon", "script", "slab", "pixel", "stencil", "impact", "gothic")
CREST_KINDS = ("shape", "symbol", "text", "stripe", "icon", "arc", "poly", "path", "ribbon")
TEXT_WARPS = ("none", "arch", "valley", "bulge", "pinch", "wave", "rise", "flag")
CREST_BLENDS = ("normal", "multiply", "screen", "overlay", "soft-light")
MAX_CREST_LAYERS = 24
NAMEPLATES = ("arched", "straight", "vertical-arch")
COLLARS = ("v-neck", "lace", "crew", "laced-v", "bib", "wishbone", "mock")

# Milestones checked only at season finalization, only for players who played that season.
_CAREER_MILESTONES = (("gp", (500, 1000, 1500)), ("pts", (500, 1000, 1500)), ("g", (300, 500, 700)), ("a", (500, 1000)))
_GOALIE_MILESTONES = (("w", (200, 300, 400, 500)), ("so", (50, 75, 100)))
# Hall of Fame: explicit, documented thresholds over the career this save can see.
HOF_RULES = {"skater_pts": 900, "skater_gp": 800, "goalie_w": 330, "major_awards": 2}

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
_NAME = re.compile(r"^[A-Za-z0-9À-ÿ .'&-]{2,32}$")
_ABBR = re.compile(r"^[A-Z]{2,4}$")


# --------------------------------------------------------------------------- helpers
def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _i(v: Any) -> int:
    try:
        return int(float(v or 0))
    except (TypeError, ValueError):
        return 0


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def _pid(p: Any) -> str:
    return str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")


def _teams(session: Any) -> List[Any]:
    return list(getattr(getattr(getattr(session, "sim", None), "league", None), "teams", None) or [])


def _team(session: Any, tid: str) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(tid))


def _abbr(team: Any) -> str:
    return str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or _tid(team)).upper()


def _pname(p: Any) -> str:
    ident = getattr(p, "identity", None)
    n = getattr(ident, "name", None) or getattr(p, "name", None)
    if not n:
        fn, ln = getattr(ident, "first_name", "") or "", getattr(ident, "last_name", "") or ""
        n = f"{fn} {ln}".strip()
    return str(n or _pid(p))


def _ppos(p: Any) -> str:
    pos = getattr(p, "position", None) or getattr(getattr(p, "identity", None), "position", None)
    return str(getattr(pos, "value", pos) or "").upper()


def _rating(p: Any, *keys: str) -> Optional[float]:
    r = getattr(p, "ratings", None)
    if isinstance(r, dict):
        for k in keys:
            if k in r and r[k] is not None:
                try:
                    return float(r[k])
                except (TypeError, ValueError):
                    continue
    return None


def _event_id(*parts: Any) -> str:
    return "ev_" + hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _pair(a: str, b: str) -> str:
    return "|".join(sorted((str(a), str(b))))


def _season_label(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


# --------------------------------------------------------------------------- store
def ensure_legacy(session: Any) -> Dict[str, Any]:
    """Create or migrate ``session.legacy``. Safe to call repeatedly (pure defaults)."""
    lg = getattr(session, "legacy", None)
    if not isinstance(lg, dict):
        lg = {}
    lg.setdefault("version", LEGACY_VERSION)
    for key in ("franchises", "seasons", "players", "trades", "captaincy", "h2h", "events", "hof",
                "retired_numbers", "philosophy", "presets"):
        if not isinstance(lg.get(key), dict):
            lg[key] = {}
    cov = lg.get("coverage") if isinstance(lg.get("coverage"), dict) else {}
    cov.setdefault("first_tracked_season", None)
    cov.setdefault("backfilled_seasons", [])
    cov.setdefault("notes", [])
    lg["coverage"] = cov
    session.legacy = lg
    for team in _teams(session):
        _ensure_franchise(session, lg, team)
    if not lg.get("_backfill_done"):
        _backfill_from_session_history(session, lg)
        lg["_backfill_done"] = True
    if int(lg.get("schema") or 1) < LEGACY_SCHEMA:
        repair_legacy(session, lg)
        lg["schema"] = LEGACY_SCHEMA
    return lg


def repair_legacy(session: Any, lg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rebuild derived archives from their sources where the sources still exist: trade
    copies (league.trade_history) and draft classes (draft_results_archive). Simulated
    season rows, careers, events and identity versions are never touched."""
    lg = lg if lg is not None else ensure_legacy(session)
    before = len(lg["trades"])
    lg["trades"] = {}
    _archive_trades(session, lg)
    redrafted = []
    names = {}
    for pid, pr in lg["players"].items():
        if pr.get("name"):
            names.setdefault(str(pr["name"]), pid)
    for k, row in lg["seasons"].items():
        if row.get("source") == "backfill":
            # Backfilled seasons kept award winners by name only and never credited the Cup.
            for a in row.get("awards") or []:
                pid = a.get("player_id") or names.get(str(a.get("player_name") or ""))
                pr = lg["players"].get(pid or "")
                if pr is None:
                    continue
                a["player_id"] = pid
                if not any(x.get("season") == int(k) and x.get("award") == a.get("award") for x in pr.get("awards") or []):
                    pr.setdefault("awards", []).append({"season": int(k), "award": a.get("award"), "place": 1})
            _credit_championships(lg, int(k), row.get("champion_id"))
            for h in list(getattr(session, "season_history", None) or []):
                if not isinstance(h, dict) or _i(h.get("year")) != int(k):
                    continue
                for r in h.get("retirements") or []:
                    pid = str((r or {}).get("player_id") or "")
                    if not pid:
                        continue
                    pr = lg["players"].setdefault(pid, _blank_player(pid))
                    pr["name"] = pr.get("name") or r.get("name")
                    pr["position"] = pr.get("position") or r.get("position")
                    if pr.get("retired_season") is None:
                        pr["retired_season"] = int(k)
                        pr["retirement"] = {"type": r.get("retirement_type"), "final_team": r.get("final_team"),
                                            "age": r.get("age"), "overall": r.get("overall")}
        elif row.get("source") != "simulated":
            continue
        series = row.get("playoff_series") or []
        if series and not any(x.get("winner_id") for x in series):
            # Archived before the playoffs were played: no results, and the finalist was guessed from round one.
            row["playoff_series"], row["finalist_id"], row["playoff_teams"] = [], None, []
            row.setdefault("coverage", {})["playoffs"] = False
        picks = _draft_class(session, int(k))
        if picks and any(p.get("draft_year") for p in picks):
            row["draft"] = picks
            redrafted.append(int(k))
            for pick in picks:
                pr = lg["players"].get(pick.get("player_id") or "")
                if isinstance(pr, dict):
                    pr["draft"] = {kk: pick.get(kk) for kk in ("season", "draft_year", "round", "overall", "team_id")}
    lg.pop("_cache", None)
    return {"trades_before": before, "trades_after": len(lg["trades"]), "draft_seasons_rebuilt": sorted(redrafted)}


def _default_identity(team: Any) -> Dict[str, Any]:
    abbr = _abbr(team)
    p, s, a, n = _CLUB_COLORS.get(abbr, _DEFAULT_COLORS)
    city = str(getattr(team, "city", "") or "")
    raw = str(getattr(team, "name", "") or getattr(team, "team_name", "") or abbr)
    if city and raw.startswith(city):
        name, nickname = raw, raw[len(city):].strip() or raw
    else:
        name, nickname = (f"{city} {raw}".strip() if city else raw), raw
    initials = "".join(w[0] for w in (nickname or abbr).split()[:2]).upper() or abbr[:2]
    colors = {"primary": p, "secondary": s, "accent": a, "neutral": n}
    return {
        "name": name, "city": city, "nickname": nickname, "abbreviation": abbr,
        "colors": colors,
        "crest": default_crest(initials, colors),
        "use_custom_crest": False,
        "uniforms": {
            "home": default_uniform("home", colors),
            "away": default_uniform("away", colors),
            "alternate": None,
        },
        "arena": default_arena(colors, f"{city or nickname} Arena".strip()),
    }


def default_crest(initials: str, colors: Dict[str, str]) -> Dict[str, Any]:
    return {
        "shape": "shield",
        "layers": [
            {"id": "base", "kind": "shape", "shape": "shield", "fill": colors["primary"], "stroke": colors["secondary"],
             "stroke_width": 6, "x": 0, "y": 0, "scale": 1.0, "rotation": 0, "visible": True},
            {"id": "inner", "kind": "shape", "shape": "shield", "fill": "none", "stroke": colors["accent"],
             "stroke_width": 3, "x": 0, "y": 0, "scale": 0.82, "rotation": 0, "visible": True},
            {"id": "mark", "kind": "text", "text": initials[:3], "fill": colors["neutral"], "stroke": colors["secondary"],
             "stroke_width": 2, "font": "block", "x": 0, "y": 6, "scale": 1.0, "rotation": 0, "visible": True},
        ],
    }


def default_uniform(kind: str, colors: Dict[str, str]) -> Dict[str, Any]:
    home = kind != "away"
    body = colors["primary"] if home else colors["neutral"]
    trim = colors["secondary"] if home else colors["primary"]
    return {
        "body": body, "sleeve": body, "shoulder": trim, "stripe_color": trim, "stripe_accent": colors["accent"],
        "stripe": "double", "waist_stripe": True, "collar": "v-neck", "collar_color": trim,
        "number_font": "block", "number_color": colors["neutral"] if home else colors["primary"],
        "number_outline": colors["secondary"] if home else colors["secondary"],
        "nameplate": "arched", "name_color": colors["neutral"] if home else colors["primary"],
        "crest_scale": 1.0, "crest_y": 0.0, "fabric_roughness": 0.78, "captain_letter": True,
    }


def _ensure_franchise(session: Any, lg: Dict[str, Any], team: Any) -> Dict[str, Any]:
    tid = _tid(team)
    fr = lg["franchises"].get(tid)
    if isinstance(fr, dict):
        return fr
    year = int(getattr(session, "season_calendar_year", 0) or 0)
    ident = _default_identity(team)
    fr = {
        "franchise_id": tid,
        "original_identity": {k: ident[k] for k in ("name", "city", "nickname", "abbreviation")},
        "first_season_in_save": year or None,
        "identity_versions": [{"version": 1, "effective_season": year or None, "identity": ident, "reason": "Original identity",
                               "source": "initial", "changed": [], "at": _now_iso()}],
        "current_version": 1,
        "relocations": [],
    }
    lg["franchises"][tid] = fr
    return fr


def current_identity(session: Any, tid: str) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    fr = lg["franchises"].get(str(tid)) or {}
    vers = fr.get("identity_versions") or []
    cur = int(fr.get("current_version") or 1)
    for v in vers:
        if int(v.get("version") or 0) == cur:
            return v.get("identity") or {}
    return (vers[-1].get("identity") if vers else {}) or {}


def identity_version_for(lg: Dict[str, Any], tid: str, version: Optional[int]) -> Dict[str, Any]:
    fr = lg["franchises"].get(str(tid)) or {}
    for v in fr.get("identity_versions") or []:
        if version is None or int(v.get("version") or 0) == int(version):
            return v.get("identity") or {}
    return {}


def _record_event(lg: Dict[str, Any], ev_type: str, season: Optional[int], key: Iterable[Any], *,
                  team_ids: Iterable[str] = (), player_ids: Iterable[str] = (), payload: Optional[Dict[str, Any]] = None,
                  iso: Optional[str] = None) -> Tuple[str, bool]:
    """Idempotent: the id is derived from (type, key), so a retry returns the same event."""
    eid = _event_id(ev_type, *key)
    if eid in lg["events"]:
        return eid, False
    tids = [str(t) for t in team_ids if t]
    # Names as they were when it happened: a later rebrand must not rewrite this record.
    names = {}
    for t in tids:
        fr = lg["franchises"].get(t) or {}
        names[t] = (identity_version_for(lg, t, fr.get("current_version")) or {}).get("name")
    lg["events"][eid] = {
        "id": eid, "type": ev_type, "season": season, "iso": iso,
        "team_ids": tids, "player_ids": [str(p) for p in player_ids if p],
        "payload": dict(payload or {}), "team_names_then": names, "recorded_at": _now_iso(),
    }
    return eid, True


# --------------------------------------------------------------------------- season finalization
_LEGACY_STAGES = ("regular", "cup", "awards", "draft", "retirements", "rollover")


def _legacy_row(lg: Dict[str, Any], sy: int) -> Dict[str, Any]:
    key = str(sy)
    row = lg["seasons"].get(key)
    if not isinstance(row, dict):
        row = {
            "season": sy, "label": _season_label(sy), "complete": False, "source": "simulated",
            "stages": {}, "coverage": {},
        }
        lg["seasons"][key] = row
    row.setdefault("stages", {})
    row.setdefault("coverage", {})
    return row


def archive_legacy_stage(session: Any, stage: str, season_year: Optional[int] = None) -> Dict[str, Any]:
    """Add one slice to this season's Legacy row. Writing the same stage twice is a no-op.

    ``complete`` is set only by the rollover stage. Earlier stages still show in the Hall.
    """
    import logging
    lg = ensure_legacy(session)
    sy = int(season_year if season_year is not None else getattr(session, "season_calendar_year", 0) or 0)
    row = _legacy_row(lg, sy)
    if row.get("complete"):
        return row
    if stage != "rollover" and (row.get("stages") or {}).get(stage):
        return row
    try:
        if stage == "regular":
            _stage_regular(session, lg, row, sy)
        elif stage == "cup":
            _stage_cup(session, lg, row, sy)
        elif stage == "awards":
            _stage_awards(session, lg, row, sy)
        elif stage == "draft":
            _stage_draft(session, lg, row, sy)
        elif stage == "retirements":
            _stage_retirements(session, lg, row, sy)
        elif stage == "rollover":
            _stage_rollover(session, lg, row, sy)
        else:
            return row
        if stage in ("cup", "retirements", "rollover"):
            from services.legacy_living import close_stage
            close_stage(session, lg, sy, stage, row)
        if stage == "rollover":
            row["complete"] = True
            row["finalized_at"] = _now_iso()
        else:
            row["stages"][stage] = True
        lg.pop("_cache", None)
    except Exception:
        logging.getLogger(__name__).warning("legacy stage %s failed for %s", stage, sy, exc_info=True)
    return row


def archive_legacy_season(session: Any, season_year: int) -> Dict[str, Any]:
    """Fill any stage that has not run, then mark the season complete. Idempotent once complete."""
    lg = ensure_legacy(session)
    sy = int(season_year)
    if (lg["seasons"].get(str(sy)) or {}).get("complete"):
        return lg["seasons"][str(sy)]
    for stage in _LEGACY_STAGES:
        archive_legacy_stage(session, stage, sy)
    return lg["seasons"].get(str(sy)) or _legacy_row(lg, sy)


def _stage_regular(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    recs = getattr(getattr(session, "standings", None), "records", None) or {}
    standings: Dict[str, Dict[str, Any]] = {}
    for tid, rr in (recs.items() if isinstance(recs, dict) else []):
        tid = str(tid)
        w, l, o = _i(getattr(rr, "wins", 0)), _i(getattr(rr, "losses", 0)), _i(getattr(rr, "otl", 0))
        fr = lg["franchises"].get(tid) or {}
        standings[tid] = {"w": w, "l": l, "otl": o, "gp": w + l + o, "pts": _i(getattr(rr, "points", 2 * w + o)),
                          "gf": _i(getattr(rr, "gf", 0)), "ga": _i(getattr(rr, "ga", 0)),
                          "identity_version": int(fr.get("current_version") or 1)}
    for rank, tid in enumerate(sorted(standings, key=lambda t: (-standings[t]["pts"], -(standings[t]["gf"] - standings[t]["ga"]), t)), 1):
        standings[tid]["league_rank"] = rank
    row["standings"] = standings
    row["coverage"]["standings"] = bool(standings)
    # Who ran which on-ice system this season (for the Systems hub's league history).
    try:
        from services.systems_service import snapshot_league_systems

        row["systems"] = snapshot_league_systems(session)
    except Exception:
        log.debug("legacy systems snapshot failed", exc_info=True)
    n_lines = _archive_player_lines(session, lg, sy, scope="regular")
    row["coverage"]["player_lines"] = n_lines > 0
    _archive_h2h(session, lg, [], None, sy, which="games")
    _import_career_lines(session, lg)
    _season_milestones(session, lg, sy)
    if lg["coverage"].get("first_tracked_season") is None:
        lg["coverage"]["first_tracked_season"] = sy


def _stage_cup(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    key = str(sy)
    series = _playoff_series(session)
    champ = str(getattr(session, "champion_id", None) or getattr(session, "stanley_cup_winner", None) or "") or None
    row["champion_id"] = champ
    finalist = None
    if series:
        last_round = max(_i(s.get("round_index")) for s in series)
        final = [s for s in series if _i(s.get("round_index")) == last_round]
        if final:
            f = final[0]
            ids = [str(f.get("team_high_id") or ""), str(f.get("team_low_id") or "")]
            finalist = next((t for t in ids if t and t != champ), None)
    if not finalist:
        fids = [str(x) for x in ((getattr(session, "playoff_payload", None) or {}).get("finalist_ids") or []) if x]
        finalist = next((t for t in fids if t != champ), None)
    row["finalist_id"] = finalist
    row["playoff_series"] = series
    playoff_teams = sorted({t for s in series for t in (str(s.get("team_high_id") or ""), str(s.get("team_low_id") or "")) if t})
    row["playoff_teams"] = playoff_teams
    standings = row.get("standings") or {}
    for tid in standings:
        standings[tid]["made_playoffs"] = (tid in playoff_teams) if playoff_teams else None
        standings[tid]["playoff_round_reached"] = _round_reached(series, tid) if series else None
    row["coverage"]["playoffs"] = bool(series)
    n_po = _archive_player_lines(session, lg, sy, scope="playoffs")
    row["coverage"]["playoff_lines"] = n_po > 0
    _credit_championships(lg, sy, champ)
    _archive_h2h(session, lg, series, champ, sy, which="series")
    _season_milestones(session, lg, sy)
    if champ:
        _record_event(lg, "championship", sy, (sy, champ), team_ids=[champ], payload={"finalist_id": finalist})
        first = not any((s.get("champion_id") == champ) for k, s in lg["seasons"].items() if k != key and (s.get("complete") or (s.get("stages") or {}).get("cup")))
        if first:
            _record_event(lg, "first_championship_in_save", sy, (champ,), team_ids=[champ])
    for tid in playoff_teams:
        if not any(tid in (s.get("playoff_teams") or []) for k, s in lg["seasons"].items() if k != key and (s.get("complete") or (s.get("stages") or {}).get("cup"))):
            _record_event(lg, "first_playoffs_in_save", sy, (tid,), team_ids=[tid])


def _stage_awards(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    awards = _awards(session)
    row["awards"] = awards
    row["coverage"]["awards"] = bool(awards)
    for a in awards:
        pr = lg["players"].get(a.get("player_id") or "")
        if pr is not None and not any(x.get("season") == sy and x.get("award") == a["award"] and x.get("place") in (None, 1, "1") for x in pr["awards"]):
            pr["awards"].append({"season": sy, "award": a["award"], "place": 1})
        for fin in a.get("finalists") or []:
            if not isinstance(fin, dict):
                continue
            fpid = str(fin.get("player_id") or "")
            place = fin.get("place") or fin.get("rank")
            fpr = lg["players"].get(fpid)
            if fpr is None or not place:
                continue
            if not any(x.get("season") == sy and x.get("award") == a["award"] and x.get("place") == place for x in fpr["awards"]):
                fpr["awards"].append({"season": sy, "award": a["award"], "place": place})
    _archive_award_placings(session, lg, sy)


def _stage_draft(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    row["draft"] = _draft_class(session, sy)
    row["coverage"]["draft"] = bool(row["draft"])
    for pick in row["draft"]:
        pr = lg["players"].get(pick.get("player_id") or "")
        if isinstance(pr, dict) and not pr.get("draft"):
            pr["draft"] = {k: pick.get(k) for k in ("season", "draft_year", "round", "overall", "team_id")}


def _stage_retirements(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    _archive_retirements(session, lg, sy)
    row["coverage"]["retirements"] = True


def _stage_rollover(session: Any, lg: Dict[str, Any], row: Dict[str, Any], sy: int) -> None:
    _import_career_lines(session, lg)
    _archive_trades(session, lg)
    reconcile_captaincy(session, season=sy, appoint_cpu=True)
    _storyline_hooks(session, lg, sy, row.get("champion_id"))



def _playoff_series(session: Any) -> List[Dict[str, Any]]:
    """The finished bracket. The live state and the payload can each hold a stale round-one
    copy, so take whichever source has the most games decided."""
    best: List[Any] = []
    for holder in (getattr(session, "playoff_live", None), getattr(session, "playoff_payload", None)):
        if not isinstance(holder, dict):
            continue
        for key in ("series", "series_list"):
            src = [s for s in list(holder.get(key) or []) if isinstance(s, dict)]
            played = sum(_i(s.get("wins_high")) + _i(s.get("wins_low")) for s in src)
            if played > sum(_i(s.get("wins_high")) + _i(s.get("wins_low")) for s in best):
                best = src
    book = ((getattr(session, "box_score_book", None) or {}).get("seasons") or {})
    games_by_id: Dict[str, Any] = {}
    for bucket in book.values():
        if isinstance(bucket, dict) and isinstance(bucket.get("games"), dict):
            games_by_id.update(bucket["games"])
    out = []
    for s in best:
        hi, lo = str(s.get("team_high_id") or ""), str(s.get("team_low_id") or "")
        if not hi or not lo:
            continue
        wh, wl = _i(s.get("wins_high")), _i(s.get("wins_low"))
        winner = str(s.get("winner_id") or "") or (hi if wh >= 4 and wh > wl else lo if wl >= 4 and wl > wh else "")
        if not winner:
            continue
        games = []
        for g in list(s.get("game_log") or []):
            if not isinstance(g, dict):
                continue
            row = {"game": _i(g.get("game")), "home_id": str(g.get("home_id") or ""), "away_id": str(g.get("away_id") or ""),
                   "home_score": _i(g.get("home_score")), "away_score": _i(g.get("away_score")),
                   "ot_periods": _i(g.get("ot_periods")), "winner_id": str(g.get("winner_id") or "")}
            box = games_by_id.get(str(g.get("gid") or ""))
            if isinstance(box, dict):
                # goal rows: [period, clock, team_id, scorer_id, assists, strength, ...]; the book can
                # hold a game's list twice, so keep each side's first goals up to its final score.
                left = {row["home_id"]: row["home_score"], row["away_id"]: row["away_score"]}
                goals = []
                for x in box.get("goals") or []:
                    if isinstance(x, (list, tuple)) and len(x) > 3 and x[3] and left.get(str(x[2]), 0) > 0:
                        left[str(x[2])] -= 1
                        goals.append([str(x[2]), str(x[3]), _i(x[0])])
                row["goals"] = goals
                row["gwg"] = str(box.get("gwg") or "") or None
            games.append(row)
        games.sort(key=lambda r: r["game"])
        out.append({"round_index": _i(s.get("round_index")) or 1, "team_high_id": hi, "team_low_id": lo,
                    "wins_high": wh, "wins_low": wl, "winner_id": winner, "conference": s.get("conference"),
                    "games": games})
    return out


def _round_reached(series: List[Dict[str, Any]], tid: str) -> int:
    rounds = [s["round_index"] for s in series if tid in (s["team_high_id"], s["team_low_id"])]
    return max(rounds) if rounds else 0


def _awards(session: Any) -> List[Dict[str, Any]]:
    aw = getattr(session, "awards_payload", None) or {}
    src = aw.get("official_results") or aw.get("awards") or aw.get("trophies") or []
    out = []
    for a in list(src.values() if isinstance(src, dict) else src):
        if not isinstance(a, dict):
            continue
        pid = a.get("winner_id") or a.get("player_id")
        name = a.get("award_name") or a.get("name") or a.get("award_id") or a.get("id")
        if not name:
            continue
        finalists = []
        for fin in list(a.get("finalists") or a.get("runners_up") or a.get("nominees") or []):
            if isinstance(fin, dict) and (fin.get("player_id") or fin.get("winner_id")):
                finalists.append({
                    "player_id": str(fin.get("player_id") or fin.get("winner_id")),
                    "player_name": fin.get("player_name") or fin.get("name"),
                    "place": fin.get("place") or fin.get("finish") or fin.get("rank"),
                    "team_id": fin.get("team_id"),
                })
        out.append({"award": str(name), "award_id": a.get("award_id") or a.get("id"), "player_id": str(pid) if pid else None,
                    "player_name": a.get("winner_name") or a.get("player_name"), "team_id": a.get("team_id"),
                    "finalists": finalists})
    return out


_SKATER_KEYS = ("gp", "g", "a", "pts", "plus_minus", "pim", "sog", "toi_sec", "ppg", "shg", "gwg", "hit", "blk", "ixg", "fow", "fol")
_GOALIE_KEYS = ("gp", "w", "l", "otl", "so", "ga", "shots_against", "saves", "toi_sec")
_FLOAT_KEYS = ("sv_pct", "gsax", "gaa")


def _blank_player(pid: str) -> Dict[str, Any]:
    return {"player_id": pid, "seasons": [], "teams": [], "championships": [],
            "awards": [], "draft": None, "retired_season": None}


def _stat_line(r: Dict[str, Any], sy: int, team_id: str, scope: str, *, split: bool = False, aggregate: bool = False) -> Dict[str, Any]:
    pos = str(r.get("position") or "").upper()
    goalie = pos.startswith("G")
    line: Dict[str, Any] = {"season": sy, "team_id": str(team_id or ""), "source": "simulated", "scope": scope}
    if split:
        line["split"] = True
    if aggregate:
        line["aggregate"] = True
    for k in (_GOALIE_KEYS if goalie else _SKATER_KEYS):
        if k == "shots_against":
            if "shots_against" in r or "goalie_shots_against" in r:
                line[k] = _i(r.get("shots_against") or r.get("goalie_shots_against"))
        elif k == "ga":
            if "ga" in r or "goalie_ga" in r:
                line[k] = _i(r.get("ga") or r.get("goalie_ga"))
        elif k == "pts":
            line[k] = _i(r.get("pts")) or _i(r.get("g")) + _i(r.get("a"))
        elif k == "plus_minus":
            if "plus_minus" in r or "pm" in r:
                line[k] = _i(r.get("plus_minus") or r.get("pm"))
        elif k == "hit":
            if "hit" in r or "hits" in r:
                line[k] = _i(r.get("hit") if "hit" in r else r.get("hits"))
        elif k == "blk":
            if "blk" in r or "blocks" in r:
                line[k] = _i(r.get("blk") if "blk" in r else r.get("blocks"))
        elif k in r:
            line[k] = _i(r.get(k))
    for k in _FLOAT_KEYS:
        if r.get(k) not in (None, ""):
            try:
                line[k] = round(float(r.get(k)), 3)
            except (TypeError, ValueError):
                pass
    return line


def _team_stat_slices(r: Dict[str, Any]) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    """Per-team counting stats when a player changed clubs. None if he stayed put."""
    by = r.get("by_team") if isinstance(r.get("by_team"), dict) else {}
    if not by:
        return None
    prior: Dict[str, int] = {}
    slices: List[Tuple[str, Dict[str, Any]]] = []
    for tid, sl in by.items():
        if not isinstance(sl, dict):
            continue
        slices.append((str(tid), sl))
        for k, v in sl.items():
            prior[k] = prior.get(k, 0) + _i(v)
    cur = str(r.get("team_id") or "")
    rem: Dict[str, Any] = {}
    keys = set(_SKATER_KEYS) | set(_GOALIE_KEYS)
    for k in keys:
        if k in r or k in prior:
            rem[k] = _i(r.get(k)) - int(prior.get(k) or 0)
    if cur and _i(rem.get("gp")) > 0:
        slices.append((cur, {**r, **rem, "position": r.get("position")}))
    return slices or None


def _archive_player_lines(session: Any, lg: Dict[str, Any], sy: int, scope: str = "regular") -> int:
    if scope == "playoffs":
        pss = getattr(session, "playoff_player_stats", None) or {}
    else:
        pss = getattr(session, "player_season_stats", None) or {}
    n = 0
    idx = _player_index(session)
    for pid, r in pss.items():
        if not isinstance(r, dict) or _i(r.get("gp")) <= 0:
            continue
        pid = str(r.get("player_id") or pid)
        pos = str(r.get("position") or "").upper()
        slices = _team_stat_slices(r) if scope == "regular" else None
        lines: List[Dict[str, Any]] = []
        if slices and len(slices) > 1:
            for tid, sl in slices:
                src = sl if "position" in sl else {**r, **sl}
                lines.append(_stat_line(src, sy, tid, scope, split=True))
            lines.append(_stat_line(r, sy, "", scope, aggregate=True))
        else:
            lines.append(_stat_line(r, sy, str(r.get("team_id") or ""), scope))
        pr = lg["players"].setdefault(pid, _blank_player(pid))
        pr["name"] = r.get("name") or pr.get("name")
        pr["position"] = pos or pr.get("position")
        p = idx.get(pid)
        if p is not None:
            # Rating and age at season end, so careers can show rises and falls later.
            try:
                from services.puckgpt.data import p_ovr
                ovr = p_ovr(p) or None
            except Exception:
                ovr = _rating(p, "overall", "ovr", "overall_rating")
            age = getattr(getattr(p, "identity", None), "age", None) or getattr(p, "age", None)
            for line in lines:
                if ovr is not None:
                    line["ovr"] = round(float(ovr), 1)
                if age:
                    line["age"] = _i(age)
        pr["seasons"] = [s for s in pr["seasons"] if not (
            s.get("season") == sy and s.get("source") == "simulated" and (s.get("scope") or "regular") == scope
        )]
        for line in lines:
            if line.get("team_id"):
                t = lg["franchises"].get(line["team_id"]) or {}
                line["identity_version"] = int(t.get("current_version") or 1)
            pr["seasons"].append(line)
            if line["team_id"] and line["team_id"] not in pr["teams"]:
                pr["teams"].append(line["team_id"])
            n += 1
    return n


def _credit_championships(lg: Dict[str, Any], sy: int, champ: Optional[str]) -> None:
    """Cup credit for anyone who played for the champion, regular season or playoffs."""
    if not champ:
        return
    for pr in lg["players"].values():
        played = any(
            s.get("season") == sy and str(s.get("team_id") or "") == champ and _i(s.get("gp")) > 0 and not s.get("aggregate")
            for s in (pr.get("seasons") or [])
        )
        if played and sy not in (pr.get("championships") or []):
            pr.setdefault("championships", []).append(sy)


def _import_career_lines(session: Any, lg: Dict[str, Any]) -> None:
    """Merge real-NHL seasons the Hall does not have yet. Safe to call again after a landing-page fetch.

    Franchise opening season and later stay out: those belong to the sim.
    """
    try:
        from services.franchise_sim import _iter_league_players_for_aging
        players = _iter_league_players_for_aging(getattr(session.sim, "league", None))
    except Exception:
        players = []
    try:
        from services.season_carryover import _franchise_first_season
        cutoff = int(_franchise_first_season(session, int(getattr(session, "season_calendar_year", 0) or 0)) or 0)
    except Exception:
        cutoff = 0
    try:
        from services.real_nhl_roster_importer import drop_nhl_import_from_franchise_open, _season_start_year_from_label
    except Exception:
        drop_nhl_import_from_franchise_open = None
        _season_start_year_from_label = None
    for p in players:
        cs = getattr(p, "career_stats", None)
        rows = [s for s in (cs.get("seasons") if isinstance(cs, dict) else []) or [] if isinstance(s, dict) and s.get("source") != "sim"]
        if drop_nhl_import_from_franchise_open is not None and cutoff > 0:
            rows = drop_nhl_import_from_franchise_open(rows, cutoff)
        elif cutoff > 0 and _season_start_year_from_label is not None:
            rows = [s for s in rows if _season_start_year_from_label(s.get("season")) < cutoff]
        if not rows:
            continue
        pid = _pid(p)
        pr = lg["players"].setdefault(pid, _blank_player(pid))
        pr.setdefault("name", _pname(p))
        pr.setdefault("position", _ppos(p))
        have = {
            (str(s.get("season")), str(s.get("team") or ""), str(s.get("league") or ""))
            for s in (pr.get("imported_seasons") or [])
        }
        added = []
        for s in rows[-30:]:
            key = (str(s.get("season")), str(s.get("team") or s.get("team_abbrev") or ""), str(s.get("league") or ""))
            if key in have:
                continue
            have.add(key)
            added.append({"season": str(s.get("season")), "team": s.get("team") or s.get("team_abbrev"),
                          "league": s.get("league"), "gp": s.get("gp"), "g": s.get("g"), "a": s.get("a"),
                          "pts": s.get("pts"), "plus_minus": s.get("plus_minus"), "pim": s.get("pim"),
                          "w": s.get("wins") or s.get("w"), "so": s.get("shutouts") or s.get("so"),
                          "sv_pct": s.get("sv_pct"), "source": "import"})
        if added:
            pr.setdefault("imported_seasons", []).extend(added)


def _archive_award_placings(session: Any, lg: Dict[str, Any], sy: int) -> None:
    """Finalists and other placings live on player_award_history, not only the winner list."""
    label = _season_label(sy)
    try:
        from services.franchise_sim import _iter_league_players_for_aging
        players = _iter_league_players_for_aging(getattr(session.sim, "league", None))
    except Exception:
        return
    for p in players:
        hist = getattr(p, "player_award_history", None)
        if not isinstance(hist, dict):
            continue
        for f in hist.get("finishes") or []:
            if not isinstance(f, dict):
                continue
            season = str(f.get("season") or "")
            if season not in (str(sy), label):
                continue
            place = f.get("finish") or f.get("place")
            award = f.get("award_name") or f.get("award_id")
            if not award or place in (None, ""):
                continue
            pid = _pid(p)
            pr = lg["players"].setdefault(pid, _blank_player(pid))
            pr.setdefault("name", _pname(p))
            if any(x.get("season") == sy and x.get("award") == award and x.get("place") == place for x in pr.get("awards") or []):
                continue
            pr.setdefault("awards", []).append({"season": sy, "award": str(award), "place": place})


def _draft_class(session: Any, sy: int) -> List[Dict[str, Any]]:
    """The entry draft held at the end of season ``sy`` (draft year sy+1). Source of truth is
    ``draft_results_archive`` (one row per pick); the live draft_state is a fallback."""
    rows = [r for r in list(getattr(session, "draft_results_archive", None) or [])
            if isinstance(r, dict) and _i(r.get("draft_year")) == sy + 1]
    if not rows:
        rows = [r for r in list((getattr(session, "draft_state", None) or {}).get("draft_results") or []) if isinstance(r, dict)]
    idx = _player_index(session) if rows else {}
    out = []
    for r in rows:
        pid = r.get("prospect_id") or r.get("player_id") or r.get("id")
        p = idx.get(str(pid)) if pid else None
        out.append({"season": sy, "draft_year": _i(r.get("draft_year")) or sy + 1,
                    "original_team_id": str(r.get("original_team_id") or r.get("original_owner_team_id") or r.get("original_owner_team_id") or r.get("original_owner_id") or ""),
                    "overall": _i(r.get("overall_pick") or r.get("overall")) or None,
                    "round": _i(r.get("round")) or None, "team_id": str(r.get("team_id") or r.get("drafting_team_id") or ""),
                    "player_id": str(pid) if pid else None,
                    "name": r.get("player_name") or r.get("name") or (_pname(p) if p is not None else None),
                    "position": r.get("position") or (_ppos(p) if p is not None else None)})
    out.sort(key=lambda x: x["overall"] or 9999)
    return out


def _archive_trades(session: Any, lg: Dict[str, Any]) -> None:
    hist = list(getattr(getattr(session.sim, "league", None), "trade_history", None) or [])
    idx = None
    for t in hist:
        if not isinstance(t, dict) or not t.get("accepted", True):
            continue
        tid = str(t.get("trade_id") or "")
        if not tid or tid in lg["trades"]:
            continue
        if idx is None:
            idx = _player_index(session)
        moved = []
        for mp in list(t.get("moved_players") or [])[:12]:
            if not isinstance(mp, dict):
                moved.append({"player_id": str(mp)})
                continue
            pid = str(mp.get("asset_id") or mp.get("player_id") or "")
            p = idx.get(pid)
            ident = getattr(p, "identity", None) if p is not None else None
            moved.append({"player_id": pid, "name": mp.get("player_name") or mp.get("name") or (_pname(p) if p is not None else None),
                          "from_team_id": str(mp.get("source_team_id") or mp.get("from_team_id") or ""),
                          "to_team_id": str(mp.get("acquiring_team_id") or mp.get("to_team_id") or ""),
                          # age as of the archive pass (season end), the closest the record gets to trade day
                          "age": getattr(ident, "age", None) if ident is not None else mp.get("age"),
                          "position": _ppos(p) if p is not None else mp.get("position")})
        picks = [{"season": pk.get("year") or pk.get("season"), "round": pk.get("round"), "original_team_id": pk.get("original_team_id"),
                  "from_team_id": str(pk.get("source_team_id") or pk.get("from_team_id") or ""),
                  "to_team_id": str(pk.get("acquiring_team_id") or pk.get("to_team_id") or ""), "label": pk.get("display_name")}
                 for pk in list(t.get("moved_picks") or [])[:12] if isinstance(pk, dict)]
        iso = str(t.get("calendar_iso") or "")
        month = int(iso[5:7]) if len(iso) >= 7 and iso[5:7].isdigit() else 0
        phase = str(t.get("phase") or t.get("season_phase") or "").lower()
        season = _i(t.get("season_year")) or None
        # A July trade is still stamped with the season that just ended. It belongs to the next year.
        if season and month in (7, 8) and phase not in ("regular", "playoffs", "preseason"):
            season += 1
        lg["trades"][tid] = {
            "trade_id": tid, "season": season, "iso": t.get("calendar_iso"),
            "teams": [str(x) for x in (t.get("participating_teams") or [])], "players": moved, "picks": picks,
            "headline": t.get("headline"), "user_involved": bool(t.get("user_involved")),
            # what the trade engine thought at the time; never recomputed
            "original_valuation": dict(t.get("value_scores") or {}), "fairness_gap": t.get("fairness_gap"),
            "identity_versions": {str(x): int((lg["franchises"].get(str(x)) or {}).get("current_version") or 1)
                                  for x in (t.get("participating_teams") or [])},
        }


def _archive_retirements(session: Any, lg: Dict[str, Any], sy: int) -> None:
    for r in list(getattr(session, "retired_players_archive", None) or []):
        if not isinstance(r, dict) or _i(r.get("retirement_year")) != sy:
            continue
        pid = str(r.get("player_id") or r.get("id") or "")
        if not pid:
            continue
        pr = lg["players"].setdefault(pid, {"player_id": pid, "seasons": [], "teams": [], "championships": [],
                                            "awards": [], "draft": None, "retired_season": None})
        pr["name"] = pr.get("name") or r.get("name")
        pr["position"] = pr.get("position") or r.get("position")
        if pr.get("retired_season") is None:
            pr["retired_season"] = sy
            pr["retirement"] = {"type": r.get("retirement_type"), "final_team": r.get("final_team"), "age": r.get("age"),
                                "overall": r.get("overall")}
            _record_event(lg, "retirement", sy, (pid,), player_ids=[pid], team_ids=[str(r.get("team_id") or "")],
                          payload={"name": pr["name"], "final_team": r.get("final_team")})



def _archive_h2h(session: Any, lg: Dict[str, Any], series: List[Dict[str, Any]], champ: Optional[str], sy: int, which: str = "both") -> None:
    if which in ("both", "games"):
        for g in list(getattr(session, "game_results", None) or []):
            if str(g.get("stat_scope") or "regular_season") != "regular_season":
                continue
            h, a = str(g.get("home_id") or ""), str(g.get("away_id") or "")
            if not h or not a:
                continue
            hs, as_ = _i(g.get("home_score", g.get("home_goals"))), _i(g.get("away_score", g.get("away_goals")))
            rec = lg["h2h"].setdefault(_pair(h, a), {"gp": 0, "wins": {}, "one_goal": 0, "series": 0, "series_wins": {},
                                                      "seven_game": 0, "finals": 0, "seasons": []})
            rec["gp"] += 1
            win = h if hs > as_ else a
            rec["wins"][win] = rec["wins"].get(win, 0) + 1
            if abs(hs - as_) == 1:
                rec["one_goal"] += 1
            if sy not in rec["seasons"]:
                rec["seasons"].append(sy)
    if which not in ("both", "series"):
        return
    last_round = max((s["round_index"] for s in series), default=0)
    for s in series:
        rec = lg["h2h"].setdefault(_pair(s["team_high_id"], s["team_low_id"]), {"gp": 0, "wins": {}, "one_goal": 0, "series": 0,
                                                                              "series_wins": {}, "seven_game": 0, "finals": 0, "seasons": []})
        mark = f"{sy}:{s['round_index']}"
        done = rec.setdefault("series_keys", [])
        if mark in done:
            continue
        done.append(mark)
        rec["series"] += 1
        if s.get("winner_id"):
            rec["series_wins"][s["winner_id"]] = rec["series_wins"].get(s["winner_id"], 0) + 1
        if s["wins_high"] + s["wins_low"] >= 7:
            rec["seven_game"] += 1
        if s["round_index"] == last_round and last_round >= 3:
            rec["finals"] += 1


def _player_index(session: Any) -> Dict[str, Any]:
    try:
        from services.franchise_sim import _iter_league_players_for_aging
        return {_pid(p): p for p in _iter_league_players_for_aging(getattr(session.sim, "league", None))}
    except Exception:
        return {}


def _counting_lines(pr: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Season totals. Team splits are kept for franchise pages and are not added again here."""
    return [s for s in pr.get("seasons") or [] if s.get("source") == "simulated" and not s.get("split")]


def _season_milestones(session: Any, lg: Dict[str, Any], sy: int) -> None:
    """Players who played this season, against career totals that include the pre-save baseline."""
    for pid, pr in lg["players"].items():
        lines = _counting_lines(pr)
        this = [s for s in lines if s.get("season") == sy]
        if not this:
            continue
        imported = list(pr.get("imported_seasons") or [])
        prior = [s for s in lines if s.get("season") != sy]
        tot = _career_totals(prior + this, imported)
        prev = _career_totals(prior, imported)
        goalie = str(pr.get("position") or "").startswith("G")
        scope = "includes pre-save career" if imported else "in-save career"
        for stat, marks in (_GOALIE_MILESTONES if goalie else _CAREER_MILESTONES):
            for m in marks:
                if prev.get(stat, 0) < m <= tot.get(stat, 0):
                    _record_event(lg, "career_milestone", sy, (pid, stat, m), player_ids=[pid],
                                  team_ids=[this[-1].get("team_id")],
                                  payload={"stat": stat, "threshold": m, "name": pr.get("name"), "scope": scope})
    # franchise single-season points record: one pass for prior bests, one for this season.
    if sum(1 for s in lg["seasons"].values() if s.get("complete")) < 1:
        return  # needs at least one earlier tracked season to be a "record"
    best_prior: Dict[str, int] = {}
    current: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for pid, pr, s in _all_lines(lg):
        if str(pr.get("position") or "").startswith("G"):
            continue
        if s.get("aggregate"):
            continue
        t = s.get("team_id") or ""
        if not t:
            continue
        if s.get("season") == sy:
            current.append((pid, pr, s))
        else:
            best_prior[t] = max(best_prior.get(t, 0), _i(s.get("pts")))
    top: Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any]]] = {}
    for pid, pr, s in current:
        t = s.get("team_id") or ""
        if t not in top or _i(s.get("pts")) > _i(top[t][2].get("pts")):
            top[t] = (pid, pr, s)
    for t, (pid, pr, s) in top.items():
        prev = best_prior.get(t, 0)
        if prev > 0 and _i(s.get("pts")) > prev:
            _record_event(lg, "franchise_record", sy, ("season_pts", t, sy), player_ids=[pid], team_ids=[t],
                          payload={"record": "Most points in a season (in-save)", "value": _i(s.get("pts")),
                                   "previous": prev, "name": pr.get("name")})


def _storyline_hooks(session: Any, lg: Dict[str, Any], sy: int, champ: Optional[str]) -> None:
    """Hand factual history to the existing storyline engine. No effects, just the record;
    the engine's own dedupe applies."""
    try:
        from services.franchise_sim import _record_storyline
    except Exception:
        return
    uid = str(getattr(session, "user_team_id", "") or "")
    for ev in list(lg["events"].values()):
        if ev.get("season") != sy or ev.get("_storyline_sent"):
            continue
        if uid not in ev.get("team_ids", []):
            continue
        headline = _event_headline(session, lg, ev)
        if not headline:
            continue
        ev["_storyline_sent"] = True
        _record_storyline(session, {"type": "legacy", "category": "legacy", "headline": headline,
                                    "team_id": uid, "legacy_event_id": ev["id"], "season_year": sy,
                                    "evidence": [f"legacy:{ev['type']}"], "effects": {}})


def _team_name_at(session: Any, lg: Dict[str, Any], tid: str, version: Optional[int] = None) -> str:
    ident = identity_version_for(lg, tid, version) if version else current_identity(session, tid)
    return str(ident.get("name") or _abbr(_team(session, tid)) if tid else "")


def _event_headline(session: Any, lg: Dict[str, Any], ev: Dict[str, Any]) -> str:
    p = ev.get("payload") or {}
    if p.get("headline"):
        return p["headline"]
    t = ev.get("type")
    tid0 = (ev.get("team_ids") or [""])[0]
    team = ((ev.get("team_names_then") or {}).get(tid0) or "") if tid0 else ""
    if tid0 and not team:
        # events recorded before the name snapshot existed: the season row knows the version worn
        ver = ((lg["seasons"].get(str(ev.get("season"))) or {}).get("standings", {}).get(tid0) or {}).get("identity_version")
        team = _team_name_at(session, lg, tid0, ver)
    if t == "championship":
        return f"{team} win the {_season_label(int(ev['season']))} championship"
    if t == "first_championship_in_save":
        return f"{team} capture their first championship of this era"
    if t == "first_playoffs_in_save":
        return f"{team} make the playoffs for the first time in this save"
    if t == "career_milestone":
        names = {"gp": "games", "pts": "points", "g": "goals", "a": "assists", "w": "wins", "so": "shutouts"}
        return f"{p.get('name')} reaches {p.get('threshold')} career {names.get(p.get('stat'), p.get('stat'))}"
    if t == "franchise_record":
        return f"{p.get('name')} sets a franchise mark: {p.get('value')} points"
    if t == "retirement":
        return f"{p.get('name')} retires"
    if t == "death":
        return f"In memoriam: {p.get('name')}" + (f", {p.get('age')}" if p.get("age") else "")
    if t == "hall_of_fame":
        return f"{p.get('name')} inducted into the Hall of Fame"
    if t == "rebrand":
        return f"{p.get('to_name')} unveil a new identity"
    if t == "captaincy_start":
        return f"{p.get('name')} named captain of {team}"
    if t == "captaincy_end":
        return f"{p.get('name')}'s captaincy ends ({p.get('reason')})"
    if t == "number_retired":
        return f"{team} retire #{p.get('number')} for {p.get('name')}"
    return ""


# --------------------------------------------------------------------------- backfill (old saves)
def _backfill_from_session_history(session: Any, lg: Dict[str, Any]) -> None:
    """Older saves: rebuild only what ``season_history`` actually recorded (standings,
    champion, awards, draft). Player lines come from ``player_season_archive`` (every
    simulated season). Everything else stays unknown and the season is flagged partial."""
    arch = getattr(session, "player_season_archive", None) or {}
    for h in list(getattr(session, "season_history", None) or []):
        if not isinstance(h, dict):
            continue
        sy = _i(h.get("season_year"))
        if not sy or str(sy) in lg["seasons"]:
            continue
        teams = h.get("teams") if isinstance(h.get("teams"), dict) else {}
        standings = {str(t): {"w": _i(r.get("w")), "l": _i(r.get("l")), "otl": _i(r.get("otl")), "pts": _i(r.get("pts")),
                              "gf": _i(r.get("gf")), "ga": _i(r.get("ga")), "gp": _i(r.get("w")) + _i(r.get("l")) + _i(r.get("otl")),
                              "league_rank": r.get("league_rank"), "identity_version": 1, "made_playoffs": None,
                              "playoff_round_reached": None} for t, r in teams.items() if isinstance(r, dict)}
        lines = arch.get(str(sy)) or {}
        for pid, ln in lines.items():
            if not isinstance(ln, dict):
                continue
            pr = lg["players"].setdefault(str(pid), {"player_id": str(pid), "seasons": [], "teams": [], "championships": [],
                                                     "awards": [], "draft": None, "retired_season": None})
            pr["name"] = pr.get("name") or ln.get("name")
            pr["position"] = pr.get("position") or ln.get("position")
            if not any(s.get("season") == sy for s in pr["seasons"]):
                pr["seasons"].append({"season": sy, "team_id": str(ln.get("team_id") or ""), "source": "simulated", "scope": "regular",
                                      "gp": _i(ln.get("gp")), "g": _i(ln.get("g")), "a": _i(ln.get("a")), "pts": _i(ln.get("pts")),
                                      "plus_minus": _i(ln.get("plus_minus")), "pim": _i(ln.get("pim")), "sog": _i(ln.get("sog")),
                                      "w": _i(ln.get("wins")), "l": _i(ln.get("losses")), "so": _i(ln.get("shutouts")),
                                      "backfilled": True})
        lg["seasons"][str(sy)] = {
            "season": sy, "label": _season_label(sy), "complete": True, "source": "backfill",
            "standings": standings, "champion_id": h.get("champion_id"), "finalist_id": None, "playoff_series": [],
            "playoff_teams": [], "awards": [{"award": a.get("name") or a.get("award_id") or a.get("id"),
                                             "player_id": a.get("winner_id") or a.get("player_id"),
                                             "player_name": a.get("winner_name") or a.get("player_name")}
                                            for a in (h.get("awards") or []) if isinstance(a, dict)],
            "draft": [], "coverage": {"standings": bool(standings), "playoffs": False, "player_lines": bool(lines), "partial": True},
        }
        lg["coverage"]["backfilled_seasons"].append(sy)
        if lg["coverage"]["first_tracked_season"] is None or sy < lg["coverage"]["first_tracked_season"]:
            lg["coverage"]["first_tracked_season"] = sy
    if lg["coverage"]["backfilled_seasons"]:
        lg["coverage"]["notes"].append("Seasons finished before Legacy Hall existed were rebuilt from the save's season "
                                       "history: standings, champions and awards are exact; playoff brackets, trades, "
                                       "captaincy and head-to-head records for those seasons are unknown.")


# --------------------------------------------------------------------------- careers & records
def _career_totals(lines: List[Dict[str, Any]], imported: Optional[List[Dict[str, Any]]] = None) -> Dict[str, int]:
    out: Dict[str, int] = {}
    keys = ("gp", "g", "a", "pts", "plus_minus", "pim", "sog", "w", "l", "otl", "so", "ga", "shots_against", "hit", "blk", "ixg")
    for s in lines:
        for k in keys:
            if k in s:
                out[k] = out.get(k, 0) + _i(s.get(k))
    for s in imported or []:
        if not isinstance(s, dict):
            continue
        for k in keys:
            if k == "w":
                raw = s.get("w") if s.get("w") not in (None, "") else s.get("wins")
            elif k == "so":
                raw = s.get("so") if s.get("so") not in (None, "") else s.get("shutouts")
            else:
                raw = s.get(k)
            if raw not in (None, ""):
                out[k] = out.get(k, 0) + _i(raw)
    return out


def player_dossier(session: Any, pid: str, scope: str = "all") -> Dict[str, Any]:
    lg = ensure_legacy(session)
    _import_career_lines(session, lg)
    try:
        _backfill_deaths(session, lg)
    except Exception:
        pass
    pr = lg["players"].get(str(pid))
    live = _player_index(session).get(str(pid))
    if pr is None and live is None:
        return {"found": False, "player_id": pid}
    pr = pr or _blank_player(str(pid))
    sim_lines = [s for s in pr.get("seasons") or [] if s.get("source") == "simulated"]
    scope = scope if scope in ("all", "regular", "playoffs", "combined") else "all"

    def _keep(s: Dict[str, Any]) -> bool:
        sc = s.get("scope") or "regular"
        if scope == "regular":
            return sc == "regular" and not s.get("split")
        if scope == "playoffs":
            return sc == "playoffs" and not s.get("split")
        if scope == "combined":
            return not s.get("split")
        return True

    shown = [s for s in sim_lines if _keep(s)]
    counted = [s for s in sim_lines if not s.get("split") and (scope == "all" or _keep(s) or (scope == "combined"))]
    if scope == "regular":
        counted = [s for s in sim_lines if (s.get("scope") or "regular") == "regular" and not s.get("split")]
    elif scope == "playoffs":
        counted = [s for s in sim_lines if s.get("scope") == "playoffs" and not s.get("split")]
    else:
        counted = [s for s in sim_lines if not s.get("split")]
    imported = list(pr.get("imported_seasons") or [])
    by_team: Dict[str, Dict[str, int]] = {}
    for s in sim_lines:
        if s.get("aggregate") or not s.get("team_id"):
            continue
        if scope == "regular" and (s.get("scope") or "regular") != "regular":
            continue
        if scope == "playoffs" and s.get("scope") != "playoffs":
            continue
        t = by_team.setdefault(s.get("team_id") or "", {"seasons": 0})
        t["seasons"] += 1
        for k, v in _career_totals([s]).items():
            t[k] = t.get(k, 0) + v
    caps = [dict(t, team_id=tid) for tid, tenures in lg["captaincy"].items() for t in tenures if t.get("player_id") == str(pid)]
    trades = [t for t in lg["trades"].values() if any(str(m.get("player_id")) == str(pid) for m in t.get("players") or [])]
    events = sorted([e for e in lg["events"].values() if str(pid) in e.get("player_ids", [])], key=lambda e: (e.get("season") or 0))
    team_names = {tid: _team_name_at(session, lg, tid) for tid in by_team if tid}
    has_playoffs = any(s.get("scope") == "playoffs" for s in sim_lines)
    career = _career_totals(counted, imported if scope in ("all", "combined") else None)
    return {
        "found": True, "player_id": str(pid), "name": pr.get("name") or (_pname(live) if live else pid),
        "position": pr.get("position") or (_ppos(live) if live else None), "active": live is not None and not pr.get("retired_season"),
        "retired_season": pr.get("retired_season"), "retirement": pr.get("retirement"),
        "deceased": pr.get("deceased"),
        "draft": pr.get("draft"), "teams": [{"team_id": t, "name": team_names.get(t, t), **v} for t, v in by_team.items() if t],
        "seasons": shown, "imported_seasons": imported,
        "career_in_save": career, "includes_pre_save_career": bool(imported) and scope in ("all", "combined"),
        "championships": pr.get("championships") or [],
        "awards": pr.get("awards") or [], "captaincy": caps, "trades": trades, "events": events,
        "hall_of_fame": lg["hof"].get(str(pid)), "scope": scope,
        "coverage": {"regular_season": True, "playoffs": has_playoffs,
                     "note": "Career totals add the pre-save NHL line to seasons this save has played. "
                             "A traded player has one line per team plus a season total. "
                             "Playoff lines are stored separately."},
    }


def _all_lines(lg: Dict[str, Any], team_id: Optional[str] = None) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    for pid, pr in lg["players"].items():
        for s in pr.get("seasons") or []:
            if s.get("source") != "simulated":
                continue
            if team_id and s.get("team_id") != team_id:
                continue
            yield pid, pr, s


def leaders(session: Any, *, stat: str = "pts", scope: str = "career", team_id: Optional[str] = None,
            position: Optional[str] = None, limit: int = 25, offset: int = 0) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    stat = stat if stat in ("gp", "g", "a", "pts", "plus_minus", "pim", "sog", "w", "so", "hit", "blk") else "pts"
    scope = scope if scope in ("career", "season", "regular", "playoffs", "combined") else "career"
    cache = lg.setdefault("_cache", {})
    ck = f"leaders|{stat}|{scope}|{team_id}|{position}"
    rows = cache.get(ck)
    if rows is None:
        rows = []

        def _keep(s: Dict[str, Any]) -> bool:
            sc = s.get("scope") or "regular"
            if scope in ("season", "regular") and sc != "regular":
                return False
            if scope == "playoffs" and sc != "playoffs":
                return False
            if scope == "career":
                if team_id:
                    return not s.get("aggregate")
                return not s.get("split")
            if team_id:
                return not s.get("aggregate")
            return not s.get("split")

        listing = scope in ("season", "regular", "playoffs")
        if listing:
            for pid, pr, s in _all_lines(lg, team_id):
                if not _keep(s):
                    continue
                if position and not str(pr.get("position") or "").startswith(position):
                    continue
                if stat in s:
                    rows.append({"player_id": pid, "name": pr.get("name"), "position": pr.get("position"), "season": s["season"],
                                 "team_id": s.get("team_id"), "scope": s.get("scope") or "regular",
                                 "value": _i(s.get(stat)), "gp": _i(s.get("gp"))})
        else:
            agg: Dict[str, Dict[str, Any]] = {}
            for pid, pr, s in _all_lines(lg, team_id):
                if not _keep(s):
                    continue
                if position and not str(pr.get("position") or "").startswith(position):
                    continue
                if stat not in s:
                    continue
                a = agg.setdefault(pid, {"player_id": pid, "name": pr.get("name"), "position": pr.get("position"), "value": 0, "gp": 0,
                                         "seasons": 0, "retired_season": pr.get("retired_season")})
                a["value"] += _i(s.get(stat))
                a["gp"] += _i(s.get("gp"))
                a["seasons"] += 1
            if scope == "career" and not team_id:
                for pid, pr in lg["players"].items():
                    if position and not str(pr.get("position") or "").startswith(position):
                        continue
                    extra = _career_totals([], pr.get("imported_seasons") or [])
                    if not extra.get(stat):
                        continue
                    a = agg.setdefault(pid, {"player_id": pid, "name": pr.get("name"), "position": pr.get("position"), "value": 0, "gp": 0,
                                             "seasons": 0, "retired_season": pr.get("retired_season")})
                    a["value"] += _i(extra.get(stat))
                    a["gp"] += _i(extra.get("gp"))
                    a["includes_pre_save"] = True
            rows = list(agg.values())
        rows.sort(key=lambda r: (-r["value"], r.get("gp", 0), str(r.get("name"))))
        cache[ck] = rows
    return {"stat": stat, "scope": scope, "team_id": team_id, "total": len(rows), "rows": rows[offset: offset + max(1, min(100, limit))],
            "coverage_note": _coverage_note(lg)}


def _coverage_note(lg: Dict[str, Any]) -> str:
    first = lg["coverage"].get("first_tracked_season")
    if first is None:
        return "No completed seasons yet. Records start when the first season is finalized."
    return f"Records since {_season_label(int(first))}, including seasons still in the offseason. Career leaders include a player's pre-save NHL totals once those seasons have been fetched."


# --------------------------------------------------------------------------- franchise summary
def franchise_summary(session: Any, tid: str) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    tid = str(tid)
    seasons = sorted([s for s in lg["seasons"].values() if (s.get("complete") or s.get("stages") or s.get("standings")) and tid in (s.get("standings") or {})], key=lambda s: s["season"])
    rows = []
    for s in seasons:
        st = s["standings"][tid]
        gp = max(1, _i(st.get("gp")))
        rows.append({"season": s["season"], "label": s["label"], "w": st["w"], "l": st["l"], "otl": st["otl"], "pts": st["pts"],
                     "pts_pct": round(st["pts"] / (2 * gp), 3), "gf": st["gf"], "ga": st["ga"], "league_rank": st.get("league_rank"),
                     "made_playoffs": st.get("made_playoffs"), "round": st.get("playoff_round_reached"),
                     "champion": s.get("champion_id") == tid, "finalist": s.get("finalist_id") == tid,
                     "identity_version": st.get("identity_version"), "source": s.get("source")})
    champs = [r["season"] for r in rows if r["champion"]]
    known_po = [r for r in rows if r["made_playoffs"] is not None]
    streak = best_streak = 0
    for r in known_po:
        streak = streak + 1 if r["made_playoffs"] else 0
        best_streak = max(best_streak, streak)
    drought = 0
    for r in reversed(known_po):
        if r["made_playoffs"]:
            break
        drought += 1
    best = max(rows, key=lambda r: (r["pts_pct"], r["gf"] - r["ga"]), default=None)
    worst = min(rows, key=lambda r: (r["pts_pct"], r["gf"] - r["ga"]), default=None)
    caps = list(lg["captaincy"].get(tid) or [])
    longest_cap = max(caps, key=lambda c: _tenure_seasons(session, c), default=None)
    games: Dict[str, Dict[str, Any]] = {}
    for pid, pr, s in _all_lines(lg, tid):
        g = games.setdefault(pid, {"player_id": pid, "name": pr.get("name"), "gp": 0, "pts": 0, "seasons": 0,
                                   "homegrown": bool(pr.get("draft") and str(pr["draft"].get("team_id")) == tid)})
        g["gp"] += _i(s.get("gp"))
        g["pts"] += _i(s.get("pts"))
        g["seasons"] += 1
    most_games = max(games.values(), key=lambda g: g["gp"], default=None)
    homegrown = max([g for g in games.values() if g["homegrown"]], key=lambda g: g["pts"], default=None)
    live_ids = {_pid(p) for p in (getattr(_team(session, tid), "roster", None) or [])}
    longest_active = max([g for g in games.values() if g["player_id"] in live_ids], key=lambda g: (g["seasons"], g["gp"]), default=None)
    events = sorted([e for e in lg["events"].values() if tid in e.get("team_ids", [])], key=lambda e: (e.get("season") or 0, e["id"]))
    return {
        "team_id": tid, "identity": current_identity(session, tid),
        "first_season_in_save": (lg["franchises"].get(tid) or {}).get("first_season_in_save"),
        "seasons": rows, "championships": champs, "finals": [r["season"] for r in rows if r["finalist"]],
        "playoff_appearances": sum(1 for r in known_po if r["made_playoffs"]), "playoff_seasons_known": len(known_po),
        "longest_playoff_streak": best_streak if known_po else None, "current_playoff_drought": drought if known_po else None,
        "best_season": best, "worst_season": worst,
        "most_games": most_games, "top_homegrown": homegrown, "longest_serving_active": longest_active,
        "longest_captain": dict(longest_cap, seasons=_tenure_seasons(session, longest_cap)) if longest_cap else None,
        "recent_events": [dict(e, headline=_event_headline(session, lg, e)) for e in events[-12:]][::-1],
        "retired_numbers": dict(lg.get("retired_numbers", {}).get(tid, {}) or {}),
        "coverage_note": _coverage_note(lg),
    }


def _tenure_seasons(session: Any, cap: Optional[Dict[str, Any]]) -> int:
    if not cap:
        return 0
    end = cap.get("end_season") or int(getattr(session, "season_calendar_year", 0) or 0)
    return max(1, int(end) - int(cap.get("start_season") or end) + 1)


# --------------------------------------------------------------------------- eras
def franchise_eras(session: Any, tid: str) -> Dict[str, Any]:
    """Tier each season (contender / playoff / bubble / rebuild) from points% and playoff
    result, then merge runs; a single off season inside a run does not start a new era.
    Captaincy changes, championships and rebrands are listed as overlapping markers."""
    summ = franchise_summary(session, tid)
    rows = summ["seasons"]

    def tier(r: Dict[str, Any]) -> str:
        if r["champion"] or (r["pts_pct"] >= 0.62 and (r["round"] or 0) >= 2):
            return "contender"
        if r["made_playoffs"] or r["pts_pct"] >= 0.56:
            return "playoff"
        if r["pts_pct"] >= 0.47:
            return "bubble"
        return "rebuild"

    tiers = [tier(r) for r in rows]
    for i in range(1, len(tiers) - 1):  # smooth single-season blips
        if tiers[i - 1] == tiers[i + 1] != tiers[i]:
            tiers[i] = tiers[i - 1]
    eras: List[Dict[str, Any]] = []
    for r, t in zip(rows, tiers):
        if eras and eras[-1]["tier"] == t:
            eras[-1]["seasons"].append(r["season"])
        else:
            eras.append({"tier": t, "seasons": [r["season"]]})
    lg = ensure_legacy(session)
    names = {"contender": "Contending era", "playoff": "Playoff era", "bubble": "Bubble years", "rebuild": "Rebuild"}
    for e in eras:
        ss = e["seasons"]
        e["label"] = f"{names[e['tier']]} {_season_label(ss[0])}" + (f" to {_season_label(ss[-1])}" if len(ss) > 1 else "")
        sel = [r for r in rows if r["season"] in ss]
        e["evidence"] = {"seasons": len(ss), "avg_pts_pct": round(sum(r["pts_pct"] for r in sel) / len(sel), 3),
                         "playoffs": sum(1 for r in sel if r["made_playoffs"]), "championships": [r["season"] for r in sel if r["champion"]]}
        e["markers"] = [dict(ev, headline=_event_headline(session, lg, ev)) for ev in lg["events"].values()
                        if tid in ev.get("team_ids", []) and ev.get("season") in ss
                        and ev["type"] in ("championship", "captaincy_start", "captaincy_end", "rebrand")]
    return {"team_id": tid, "eras": eras, "rule": "Season tier from points% and playoff round; single-season blips merged."}


# --------------------------------------------------------------------------- rivalries
def rivalries(session: Any, tid: Optional[str] = None, limit: int = 10) -> Dict[str, Any]:
    """Rivalry score (0-100), bounded and interpretable:
    playoff series x12 + seven-game series x8 + final meetings x15 + one-goal regular
    games x0.6, capped at 100. A pair needs at least one playoff series or 12 one-goal
    games to count as a rivalry at all, so a frequent opponent alone is not one."""
    lg = ensure_legacy(session)
    out = []
    for key, r in lg["h2h"].items():
        a, b = key.split("|")
        if tid and str(tid) not in (a, b):
            continue
        if r.get("series", 0) < 1 and r.get("one_goal", 0) < 12:
            continue
        score = min(100.0, 12 * r.get("series", 0) + 8 * r.get("seven_game", 0) + 15 * r.get("finals", 0) + 0.6 * r.get("one_goal", 0))
        out.append({"teams": [a, b], "names": [_team_name_at(session, lg, a), _team_name_at(session, lg, b)], "score": round(score, 1),
                    "inputs": {k: r.get(k, 0) for k in ("gp", "one_goal", "series", "seven_game", "finals")},
                    "wins": r.get("wins", {}), "series_wins": r.get("series_wins", {}), "seasons": len(r.get("seasons") or [])})
    out.sort(key=lambda x: -x["score"])
    return {"rivalries": out[:limit], "formula": "12/playoff series + 8/seven-game series + 15/final + 0.6/one-goal game, max 100"}


# --------------------------------------------------------------------------- drafts & trades
def draft_history(session: Any, *, season: Optional[int] = None, team_id: Optional[str] = None) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    classes = []
    for k in sorted(lg["seasons"], key=int):
        s = lg["seasons"][k]
        if season and int(k) != int(season):
            continue
        picks = []
        for pk in s.get("draft") or []:
            if team_id and str(pk.get("team_id")) != str(team_id):
                continue
            pr = lg["players"].get(pk.get("player_id") or "") or {}
            lines = [x for x in pr.get("seasons") or [] if x.get("source") == "simulated"]
            tot = _career_totals(lines)
            picks.append({**pk, "nhl_seasons": len(lines), "nhl_gp": tot.get("gp", 0), "nhl_pts": tot.get("pts", 0),
                          "nhl_w": tot.get("w", 0), "retired_season": pr.get("retired_season"),
                          "seasons_since_draft": int(getattr(session, "season_calendar_year", 0) or 0) - int(pk.get("draft_year") or int(k) + 1)})
        if picks:
            n = max(1, len(picks))
            dy = next((p.get("draft_year") for p in picks if p.get("draft_year")), int(k) + 1)
            classes.append({"season": int(k), "draft_year": dy, "label": f"{dy}", "picks": picks,
                            "class_gp": sum(p["nhl_gp"] for p in picks), "class_pts": sum(p["nhl_pts"] for p in picks),
                            "nhl_regulars": sum(1 for p in picks if p["nhl_gp"] >= 200), "size": n})
    return {"classes": classes, "rule": "Outcomes are NHL games and points this save simulated after the draft. A pick with "
                                        "fewer than four seasons since the draft is too early to judge."}


def trade_history(session: Any, *, team_id: Optional[str] = None, limit: int = 30, offset: int = 0) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    _archive_trades(session, lg)  # cheap: only appends unseen trade ids
    rows = sorted(lg["trades"].values(), key=lambda t: (t.get("season") or 0, str(t.get("iso") or "")), reverse=True)
    if team_id:
        rows = [t for t in rows if str(team_id) in t.get("teams", [])]
    page = rows[offset: offset + max(1, min(100, limit))]
    out = []
    for t in page:
        sy = t.get("season") or 0
        players = []
        for m in t.get("players") or []:
            pr = lg["players"].get(str(m.get("player_id") or "")) or {}
            lines = [x for x in pr.get("seasons") or [] if x.get("source") == "simulated"]
            before = _career_totals([x for x in lines if x.get("season", 0) < sy])
            after_lines = [x for x in lines if x.get("season", 0) >= sy and x.get("team_id") == m.get("to_team_id")]
            players.append({**m, "name": m.get("name") or pr.get("name"), "before": before, "after_with_new_team": _career_totals(after_lines),
                            "seasons_after": len(after_lines)})
        out.append({**t, "players": players,
                    "team_names_then": {x: _team_name_at(session, lg, x, (t.get("identity_versions") or {}).get(x)) for x in t.get("teams", [])},
                    "championships_after": {x: [s["season"] for s in lg["seasons"].values() if s.get("champion_id") == x and s["season"] >= sy]
                                            for x in t.get("teams", [])}})
    return {"total": len(rows), "trades": out,
            "note": "Original valuation is what the trade engine recorded on the day. Outcomes are what happened after; "
                    "championships listed after a trade are not a claim the trade caused them."}


# --------------------------------------------------------------------------- captaincy
def leadership_evidence(p: Any, tid: str, lg: Dict[str, Any]) -> Dict[str, Any]:
    ev: Dict[str, Any] = {}
    for key, label in (("per_leadership", "Leadership"), ("per_professionalism", "Professionalism"),
                       ("per_team_chemistry", "Team chemistry"), ("per_emotional_stability", "Composure")):
        v = _rating(p, key)
        if v is not None:
            ev[label] = round(v)
    tr = getattr(p, "traits", None)
    if tr is not None and getattr(tr, "leadership", None) is not None:
        ev["Leadership trait"] = round(float(getattr(tr, "leadership")) * 100)
    pr = lg["players"].get(_pid(p)) or {}
    tenure = [s for s in pr.get("seasons") or [] if s.get("team_id") == tid and s.get("source") == "simulated"]
    ev["Seasons with club (in save)"] = len(tenure)
    farm = lg.get("farm_leaders", {}).get(_pid(p)) or []
    if farm:
        ev["Letters worn in the AHL"] = len(farm)
        ev["AHL captaincies"] = sum(1 for x in farm if x.get("letter") == "C")
    ident = getattr(p, "identity", None)
    age = getattr(ident, "age", None) or getattr(p, "age", None)
    if age:
        ev["Age"] = int(age)
    return ev


def _leadership_score(ev: Dict[str, Any]) -> Optional[float]:
    parts = [(ev.get("Leadership"), 0.40), (ev.get("Professionalism"), 0.20), (ev.get("Team chemistry"), 0.15),
             (ev.get("Composure"), 0.10), (ev.get("Leadership trait"), 0.15)]
    have = [(v, w) for v, w in parts if v is not None]
    if not have:
        return None
    base = sum(v * w for v, w in have) / sum(w for _, w in have)
    base += min(6, 1.5 * ev.get("Seasons with club (in save)", 0))
    # Wore the C (2 each) or an A (1 each) on the farm: up to +4.
    base += min(4.0, 2.0 * ev.get("AHL captaincies", 0) + 1.0 * (ev.get("Letters worn in the AHL", 0) - ev.get("AHL captaincies", 0)))
    age = ev.get("Age")
    if age and age < 23:
        base -= 4
    return round(base, 1)


def captain_candidates(session: Any, tid: str, limit: int = 8) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    team = _team(session, tid)
    out = []
    for p in list(getattr(team, "roster", None) or []):
        if getattr(p, "retired", False):
            continue
        ev = leadership_evidence(p, str(tid), lg)
        out.append({"player_id": _pid(p), "name": _pname(p), "position": _ppos(p), "evidence": ev,
                    "score": _leadership_score(ev), "is_captain": bool(getattr(p, "is_captain", False)),
                    "captaincy": getattr(p, "captaincy", None)})
    out.sort(key=lambda c: -(c["score"] if c["score"] is not None else -1))
    return {"candidates": out[:limit],
            "method": "Weighted personality ratings the sim tracks (leadership 40%, professionalism 20%, chemistry 15%, "
                      "composure 10%, leadership trait 15%) plus up to +6 for seasons with the club; -4 under age 23. "
                      "Overall rating is not an input."}


def current_captains(session: Any, tid: str) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    tenures = lg["captaincy"].get(str(tid)) or []
    active = [t for t in tenures if not t.get("end_season") and not t.get("end_iso")]
    cap = next((t for t in active if t.get("role") == "C"), None)
    alts = [t for t in active if t.get("role") == "A"]
    return {"captain": cap, "alternates": alts, "history": [t for t in tenures if t.get("role") == "C"]}


def _set_flags(p: Any, role: Optional[str]) -> None:
    try:
        setattr(p, "is_captain", role == "C")
        setattr(p, "captaincy", role)
    except Exception:
        pass


def appoint_captaincy(session: Any, tid: str, captain_id: Optional[str], alternate_ids: List[str], *,
                      reason: str = "Appointed by GM", source: str = "user") -> Dict[str, Any]:
    lg = ensure_legacy(session)
    tid = str(tid)
    team = _team(session, tid)
    if team is None:
        raise ValueError("Unknown team")
    roster = {_pid(p): p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)}
    alternate_ids = [a for a in dict.fromkeys(str(x) for x in alternate_ids or []) if a and a != str(captain_id or "")]
    if captain_id and str(captain_id) not in roster:
        raise ValueError("Captain must be on the NHL roster")
    if len(alternate_ids) > 3 or any(a not in roster for a in alternate_ids):
        raise ValueError("Up to three alternates, all on the NHL roster")
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    iso = _today_iso(session)
    tenures = lg["captaincy"].setdefault(tid, [])
    want = {"C": [str(captain_id)] if captain_id else [], "A": alternate_ids}
    ended_roles: List[Tuple[str, str]] = []
    started_roles: List[Tuple[str, str]] = []
    for t in tenures:
        if t.get("end_season") or t.get("end_iso"):
            continue
        if t["player_id"] not in want.get(t["role"], []):
            t["end_season"], t["end_iso"], t["end_reason"] = sy, iso, "Replaced" if t["role"] == "C" else "Changed"
            ended_roles.append((str(t["player_id"]), str(t["role"])))
            p = roster.get(t["player_id"])
            if p is not None:
                _set_flags(p, None)
            if t["role"] == "C":
                _record_event(lg, "captaincy_end", sy, (tid, t["player_id"], t["start_iso"]), team_ids=[tid], player_ids=[t["player_id"]],
                              payload={"name": t.get("name"), "reason": "replaced"}, iso=iso)
    for role, ids in want.items():
        for pid in ids:
            if any(t["player_id"] == pid and t["role"] == role and not t.get("end_season") for t in tenures):
                _set_flags(roster[pid], role)
                continue
            tenures.append({"player_id": pid, "name": _pname(roster[pid]), "role": role, "start_season": sy, "start_iso": iso,
                            "end_season": None, "end_iso": None, "end_reason": None, "reason": reason, "source": source})
            _set_flags(roster[pid], role)
            started_roles.append((pid, role))
            if role == "C":
                _record_event(lg, "captaincy_start", sy, (tid, pid, iso), team_ids=[tid], player_ids=[pid],
                              payload={"name": _pname(roster[pid]), "source": source}, iso=iso)
    try:
        setattr(team, "captain_id", str(captain_id or ""))
    except Exception:
        log.debug("captain_id stamp skipped", exc_info=True)
    out = current_captains(session, tid)
    try:
        out["effects"] = captaincy_change_effects(session, tid, ended_roles, started_roles, source)
    except Exception:
        log.debug("captaincy effects skipped", exc_info=True)
        out["effects"] = []
    return out


def _today_iso(session: Any) -> Optional[str]:
    cal = getattr(session, "nhl_calendar", None) or []
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    if 0 <= cur < len(cal) and isinstance(cal[cur], dict):
        return cal[cur].get("iso")
    return None


def reconcile_captaincy(session: Any, *, season: Optional[int] = None, appoint_cpu: bool = False) -> None:
    """End tenures whose player left (trade, retirement, release) and, for CPU clubs only,
    name a new captain from the evidence. The user's club is never auto-appointed."""
    lg = ensure_legacy(session)
    sy = int(season or getattr(session, "season_calendar_year", 0) or 0)
    iso = _today_iso(session)
    uid = str(getattr(session, "user_team_id", "") or "")
    idx = None
    for team in _teams(session):
        tid = _tid(team)
        roster_ids = {_pid(p) for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)}
        for t in lg["captaincy"].get(tid) or []:
            if t.get("end_season") or t.get("end_iso") or t["player_id"] in roster_ids:
                continue
            if idx is None:
                idx = _player_index(session)
            p = idx.get(t["player_id"])
            reason = "Retired" if p is None or getattr(p, "retired", False) else "Left the club"
            t["end_season"], t["end_iso"], t["end_reason"] = sy, iso, reason
            if t["role"] == "C" and reason == "Left the club":
                _captain_departure(session, team, tid, t, uid)
            if t["role"] == "C":
                _record_event(lg, "captaincy_end", sy, (tid, t["player_id"], t["start_iso"]), team_ids=[tid], player_ids=[t["player_id"]],
                              payload={"name": t.get("name"), "reason": reason.lower()}, iso=iso)
        if appoint_cpu and tid != uid and not current_captains(session, tid)["captain"]:
            cands = [c for c in captain_candidates(session, tid, limit=4)["candidates"] if c["score"] is not None]
            if cands:
                try:
                    appoint_captaincy(session, tid, cands[0]["player_id"], [c["player_id"] for c in cands[1:3]],
                                      reason="Named by the club (leadership evidence)", source="cpu")
                except ValueError:
                    pass


# --------------------------------------------------------------------------- identity / rebrand
def validate_identity(ident: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    errs: List[str] = []
    out: Dict[str, Any] = {}
    for k in ("name", "city", "nickname"):
        v = str(ident.get(k) or "").strip()
        if k != "city" and not _NAME.match(v):
            errs.append(f"{k}: 2-32 letters, numbers, spaces or . ' & -")
        if k == "city" and v and not _NAME.match(v):
            errs.append("city: 2-32 letters, numbers, spaces or . ' & -")
        out[k] = v
    ab = str(ident.get("abbreviation") or "").strip().upper()
    if not _ABBR.match(ab):
        errs.append("abbreviation: 2-4 capital letters")
    out["abbreviation"] = ab
    colors = ident.get("colors") or {}
    out["colors"] = {}
    for k in ("primary", "secondary", "accent", "neutral"):
        c = str(colors.get(k) or "")
        if not _HEX.match(c):
            errs.append(f"colors.{k}: #RRGGBB")
        out["colors"][k] = c.upper()
    if not errs and _contrast(out["colors"]["primary"], out["colors"]["secondary"]) < 1.6:
        errs.append("primary and secondary colours are too close to read apart (contrast under 1.6:1)")
    crest = ident.get("crest") or {}
    layers = crest.get("layers") if isinstance(crest.get("layers"), list) else []
    if not 1 <= len(layers) <= MAX_CREST_LAYERS:
        errs.append(f"crest: 1 to {MAX_CREST_LAYERS} layers")
    clean_layers = []
    for i, L in enumerate(layers[:MAX_CREST_LAYERS]):
        if not isinstance(L, dict):
            errs.append(f"crest layer {i}: not an object")
            continue
        kind = L.get("kind")
        if kind not in CREST_KINDS:
            errs.append(f"crest layer {i}: kind must be one of {', '.join(CREST_KINDS)}")
        cl = {"id": str(L.get("id") or f"l{i}")[:24], "kind": kind, "visible": bool(L.get("visible", True))}
        if kind == "shape":
            cl["shape"] = L.get("shape") if L.get("shape") in CREST_SHAPES else "shield"
        if kind == "symbol":
            cl["symbol"] = L.get("symbol") if L.get("symbol") in CREST_SYMBOLS else "star"
        if kind == "text":
            cl["text"] = re.sub(r"[^A-Za-z0-9 .&'!#-]", "", str(L.get("text") or ""))[:14]
            cl["font"] = L.get("font") if L.get("font") in CREST_FONTS else "block"
            cl["warp"] = L.get("warp") if L.get("warp") in TEXT_WARPS else "none"
            cl.update(_crest_nums(L, (("size", 0, 120, 0), ("bend", -60, 60, 30))))
            lc = L.get("letter_colors")
            if isinstance(lc, list) and any(isinstance(c, str) and _HEX.match(c) for c in lc):
                cl["letter_colors"] = [c.upper() if isinstance(c, str) and _HEX.match(c) else None for c in lc[:14]]
        if kind == "icon":
            ic = clean_icon(L)
            if ic is None:
                errs.append(f"crest layer {i}: icon has no usable path data")
                ic = {"icon": "", "vb": [0, 0, 24, 24], "paths": ["M0 0Z"]}
            cl.update(ic)
        if kind == "arc":
            # Ring lettering ("OTTAWA \u2022 EST 2026") around the top or bottom of the crest.
            cl["text"] = re.sub(r"[^A-Za-z0-9 .&'\u2022-]", "", str(L.get("text") or ""))[:24]
            cl["font"] = L.get("font") if L.get("font") in CREST_FONTS else "block"
            cl["arc"] = "bottom" if L.get("arc") == "bottom" else "top"
            for nk, lo, hi, d in (("radius", 30, 96, 70), ("size", 8, 30, 16)):
                try:
                    cl[nk] = max(lo, min(hi, float(L.get(nk, d))))
                except (TypeError, ValueError):
                    cl[nk] = d
        if kind == "poly":
            cl.update(_crest_nums(L, (("sides", 3, 12, 5), ("inner", 0.15, 1, 1))))
            cl["sides"] = int(round(cl["sides"]))
        if kind == "stripe" and L.get("thick") is not None:
            cl.update(_crest_nums(L, (("thick", 2, 80, 18),)))
        if kind == "path":
            nodes = []
            for n in (L.get("nodes") if isinstance(L.get("nodes"), list) else [])[:64]:
                if not isinstance(n, (list, tuple)) or len(n) < 2:
                    continue
                try:
                    vals = [max(-200.0, min(200.0, float(v))) for v in list(n)[:6]]
                except (TypeError, ValueError):
                    continue
                nodes.append([round(v, 2) for v in vals + [0.0] * (6 - len(vals))])
            if len(nodes) < 2:
                errs.append(f"crest layer {i}: a drawing needs at least 2 points")
            cl["nodes"] = nodes
            cl["closed"] = bool(L.get("closed", True))
            cl["mirror"] = bool(L.get("mirror", False))
        if kind == "ribbon":
            cl["text"] = re.sub(r"[^A-Za-z0-9 .&'!#\u2022-]", "", str(L.get("text") or ""))[:24]
            cl["font"] = L.get("font") if L.get("font") in CREST_FONTS else "block"
            cl["style"] = "flat" if L.get("style") == "flat" else "swallow"
            cl.update(_crest_nums(L, (("width", 60, 200, 150), ("height", 14, 50, 30), ("bend", -40, 40, 10), ("size", 8, 28, 16))))
            for ck in ("text_color", "tail"):
                v = str(L.get(ck) or "none")
                cl[ck] = v.upper() if _HEX.match(v) else "none"
        if kind in ("arc", "ribbon", "text") and L.get("spacing") is not None:
            cl.update(_crest_nums(L, (("spacing", -6, 20, 0),)))
        cl.update(_crest_finish(L))
        for ck in ("fill", "stroke"):
            v = str(L.get(ck) or "none")
            if v != "none" and not _HEX.match(v):
                errs.append(f"crest layer {i}: {ck} must be #RRGGBB or none")
            cl[ck] = v.upper() if v != "none" else "none"
        for nk, lo, hi in (("x", -60, 60), ("y", -60, 60), ("scale", 0.05, 3), ("rotation", -180, 180), ("stroke_width", 0, 14)):
            try:
                cl[nk] = max(lo, min(hi, float(L.get(nk, 0 if nk != "scale" else 1))))
            except (TypeError, ValueError):
                errs.append(f"crest layer {i}: {nk} must be a number")
        clean_layers.append(cl)
    out["crest"] = {"shape": crest.get("shape") if crest.get("shape") in CREST_SHAPES else "shield", "layers": clean_layers}
    out["use_custom_crest"] = bool(ident.get("use_custom_crest", True))
    unis = ident.get("uniforms") or {}
    out["uniforms"] = {}
    for kind in ("home", "away") + OPTIONAL_UNIFORM_SLOTS:
        u = unis.get(kind)
        if u is None and kind in OPTIONAL_UNIFORM_SLOTS:
            out["uniforms"][kind] = None
            continue
        if not isinstance(u, dict):
            errs.append(f"uniforms.{kind}: required")
            continue
        cu: Dict[str, Any] = {}
        for ck in ("body", "sleeve", "shoulder", "stripe_color", "stripe_accent", "collar_color", "number_color", "number_outline", "name_color"):
            v = str(u.get(ck) or "")
            if not _HEX.match(v):
                errs.append(f"uniforms.{kind}.{ck}: #RRGGBB")
            cu[ck] = v.upper()
        cu["stripe"] = u.get("stripe") if u.get("stripe") in JERSEY_STRIPES else "double"
        cu["collar"] = u.get("collar") if u.get("collar") in COLLARS else "v-neck"
        cu["number_font"] = u.get("number_font") if u.get("number_font") in NUMBER_FONTS else "block"
        cu["nameplate"] = u.get("nameplate") if u.get("nameplate") in NAMEPLATES else "arched"
        cu["waist_stripe"] = bool(u.get("waist_stripe", True))
        cu["laces"] = bool(u.get("laces", kind in ("heritage_classic", "winter_classic")))
        cu["vintage"] = bool(u.get("vintage", kind in ("heritage_classic", "winter_classic")))
        cu["front_text"] = str(u.get("front_text") or "")[:14]
        cu["captain_letter"] = bool(u.get("captain_letter", True))
        cu["pattern"] = u.get("pattern") if u.get("pattern") in JERSEY_PATTERNS else "none"
        pcol = str(u.get("pattern_color") or cu.get("stripe_accent") or "#FFFFFF")
        cu["pattern_color"] = pcol.upper() if _HEX.match(pcol) else str(cu.get("stripe_accent") or "#FFFFFF")
        cu["shoulder_patch"] = u.get("shoulder_patch") if u.get("shoulder_patch") in SHOULDER_PATCHES else "none"
        cu["sleeve_numbers"] = bool(u.get("sleeve_numbers", True))
        pxs = str(u.get("patch_pixels") or "")
        cu["patch_pixels"] = pxs if re.fullmatch(r"[0-4]{64}", pxs) else ""
        cu["patch_icon"] = clean_icon(u.get("patch_icon"))
        if cu["shoulder_patch"] == "icon" and not cu["patch_icon"]:
            cu["shoulder_patch"] = "none"
        cu["number_style"] = u.get("number_style") if u.get("number_style") in NUMBER_STYLES else "solid"
        cu["chest_band"] = bool(u.get("chest_band", False))
        cbc = str(u.get("chest_band_color") or cu.get("stripe_color") or "#FFFFFF")
        cu["chest_band_color"] = cbc.upper() if _HEX.match(cbc) else str(cu.get("stripe_color") or "#FFFFFF")
        cu["elbow_stripes"] = bool(u.get("elbow_stripes", False))
        cu["yoke_sleeves"] = bool(u.get("yoke_sleeves", False))
        cu["texture"] = u.get("texture") if u.get("texture") in JERSEY_TEXTURES else "knit"
        _clean_construction(u, cu)
        for nk, lo, hi, d in (("crest_scale", 0.5, 1.5, 1.0), ("crest_y", -0.6, 0.9, 0.0), ("crest_x", -0.8, 0.8, 0.0), ("fabric_roughness", 0.3, 1.0, 0.78)):
            try:
                cu[nk] = max(lo, min(hi, float(u.get(nk, d))))
            except (TypeError, ValueError):
                cu[nk] = d
        if not errs and _contrast(cu["number_color"], cu["body"]) < 2.0:
            errs.append(f"uniforms.{kind}: numbers need more contrast against the jersey (2:1 minimum)")
        out["uniforms"][kind] = cu
    arena = ident.get("arena") or {}
    out["arena"] = clean_arena(arena, out.get("colors") or {}, errs)
    out["art_library"] = _clean_art_library(ident.get("art_library"))
    out["named_colors"] = _clean_named_colors(ident.get("named_colors"))
    return out, errs


OPTIONAL_UNIFORM_SLOTS = ("alternate", "heritage_classic", "winter_classic", "stadium_series")
# --------------------------------------------------------------------------- arena studio
ARENA_SHAPES = ("bowl", "horseshoe", "octagon", "barn")
ARENA_ROOFS = ("truss", "timber", "industrial", "modern", "open", "dome", "barn")
ARENA_LIGHTS = ("show", "warm", "cool")
ARENA_FOOTPRINTS = ("barn", "urban", "modern", "fieldhouse")
ARENA_ENDS = ("standard", "wall", "suites", "open")
ARENA_CORNER_USES = ("seats", "tunnel", "open", "deck")
ARENA_CORNERS = ("nw", "ne", "sw", "se")
ARENA_SPOTS = ("none", "w", "e", "n", "s")
ARENA_CUE_STEPS = ("lights_down", "tunnel", "projection", "intros", "banner_drop", "lights_up")
ARENA_PLAZA = ("screen", "store", "rink", "statue", "firepit")
ARENA_CEREMONIES = ("retirement", "anniversary", "championship")
_ARENA_CHOICES: Dict[str, Tuple[str, ...]] = {
    "footprint": ARENA_FOOTPRINTS, "end_w": ARENA_ENDS, "end_e": ARENA_ENDS, "corner_shape": ("curved", "square"),
    "signature": ("none", "windows", "brick", "clock", "neon"),
    "ice_logo": ("crest", "wordmark", "anniversary", "twin", "ring", "none"),
    "redline_motif": ("none", "diamonds", "initials", "leaves", "stars", "dots"), "circle_detail": ("none", "ring", "heritage"),
    "board": ("vintage", "cube", "curved", "none"), "board_face": ("classic", "modern", "stats"),
    "ribbon_lower": ("score", "sponsor", "intro", "prompt"), "ribbon_ends": ("score", "sponsor", "intro", "prompt"),
    "goal_light": ("beacon", "lamp", "halo"), "projection": ("crest", "history", "path", "none"), "goal_cue": ("strobe", "sweep", "team"),
    "banner_style": ("classic", "pennant", "modern"), "retired_display": ("banner", "sweater", "wall"), "stanchion": ("seamless", "classic"),
    "supporters_spot": ARENA_SPOTS, "flags_spot": ARENA_SPOTS, "feature_stair": ("none", "w", "e"),
    "tunnel_home": ARENA_CORNERS + ("n", "s"), "tunnel_away": ARENA_CORNERS + ("n", "s"), "tunnel_style": ("plain", "arch", "retired", "fortress"),
    "mosaic_end": ("w", "e", "n", "s"), "facade_style": ("brick", "glass", "deco", "modern"), "lettering": ("block", "script", "neon"),
    "statue_pose": ("cup", "shot", "salute"), "statue_base": ("granite", "bronze", "brick"), "statue_spot": ("gate", "plaza"),
    "mat_exterior": ("brick", "concrete", "sandstone", "timber", "glass", "steel"), "mat_concourse": ("brick", "concrete", "sandstone", "timber", "glass", "steel"),
}
_ARENA_NUMS: Dict[str, Tuple[float, float, float]] = {
    "overhang": (0, 1, 0.35), "aisle_count": (8, 24, 16), "beam_spacing": (3, 10, 6), "ice_logo_scale": (0.5, 1.6, 1.0),
    "ice_sheen": (0, 1, 0.5), "board_height": (0, 1, 0.5), "cam_height": (0, 1, 0.5), "cam_angle": (0, 1, 0.5),
    "light_ice": (0, 100, 90), "light_lower": (0, 100, 60), "light_upper": (0, 100, 55), "light_rafters": (0, 100, 35),
    "light_entry": (0, 100, 50), "crowd_home": (0, 100, 70), "crowd_throwback": (0, 100, 10),
}
_ARENA_TEXTS: Dict[str, int] = {
    "supporters_name": 24, "supporters_banner": 24, "nz_text": 16, "zamboni_sponsor": 18, "pp_text": 20, "pk_text": 20,
    "mosaic_text": 6, "marquee_text": 24, "statue_name": 24, "motto": 40, "stand_w": 20, "stand_e": 20, "concourse": 20, "lounge": 20,
}
_ARENA_BOOLS = ("nz_marks", "bench_wordmark", "hall_of_honour", "mural", "floor_crest", "captain_corner")
_ARENA_TEXT_RE = re.compile(r"[^A-Za-z0-9 .,&'!#:/\u00C0-\u017F-]")


def _arena_text(v: Any, n: int) -> str:
    return _ARENA_TEXT_RE.sub("", str(v or "")).strip()[:n]


def default_arena(colors: Dict[str, str], name: str = "") -> Dict[str, Any]:
    p = colors.get("primary", "#1E3A8A")
    s = colors.get("secondary", "#F8FAFC")
    a = colors.get("accent", s)
    out: Dict[str, Any] = {
        "ice_logo": "crest", "boards_trim": "primary", "name": name or "Home Arena", "shape": "bowl",
        "roof": "modern", "lights": "show", "seat_color": p, "seat_accent": s, "banner_color": s,
        "ice_tint": "#EAF6FF", "center_line": "#D3242C", "capacity": 18500, "jumbotron": True,
    }
    for k, opts in _ARENA_CHOICES.items():
        out[k] = opts[0]
    out.update({"footprint": "modern", "end_w": "standard", "end_e": "standard", "corner_shape": "curved", "signature": "none",
                "board": "cube", "board_face": "classic", "ribbon_lower": "score", "ribbon_ends": "sponsor", "projection": "none",
                "supporters_spot": "none", "flags_spot": "none", "feature_stair": "none", "tunnel_home": "sw", "tunnel_away": "se",
                "tunnel_style": "plain", "mosaic_end": "e", "facade_style": "modern", "mat_exterior": "glass", "mat_concourse": "concrete"})
    for k, (_lo, _hi, d) in _ARENA_NUMS.items():
        out[k] = d
    for k in _ARENA_TEXTS:
        out[k] = ""
    for k in _ARENA_BOOLS:
        out[k] = False
    out.update({
        "stair_color": a, "supporters_color": p, "tunnel_color": p, "beam_color": "#384467", "rail_color": p, "kick_color": "#FFD400",
        "gate_color": p, "pad_color": p, "glass_tint": "#CFE8FF", "bench_color": p, "bench_seat": "#1A1A1A", "zamboni_color": "#FFFFFF",
        "board_frame": "#0B1430", "board_ring": a, "ribbon_color": p, "goal_light_color": "#FF2A2A", "pp_color": a, "banner_text_color": p,
        "marquee_color": "#FFE23A", "stall_color": p, "towel_color": "#FFFFFF", "mosaic_color": s,
        "corners": {c: "seats" for c in ARENA_CORNERS}, "seat_paint": {}, "board_ads": [], "pregame": [], "plaza": [],
        "rail_banners": [], "gates": ["", "", "", ""], "events": {}, "eras": [], "customized": False,
    })
    return out


ARENA_PROP_KINDS = ("statue", "flag", "sign", "trophy", "speaker", "spotlight", "drum", "stage", "cannon", "camera", "plant", "banner_stand")


def _clean_arena_props(raw: Any, colors: Dict[str, str]) -> List[Dict[str, Any]]:
    """Free-placed arena props from the 3D builder: kind, position on the floor or stands, turn, size, colour, label."""
    out: List[Dict[str, Any]] = []
    for i, p in enumerate((raw if isinstance(raw, list) else [])[:40]):
        if not isinstance(p, dict) or p.get("kind") not in ARENA_PROP_KINDS:
            continue
        out.append({
            "id": re.sub(r"[^A-Za-z0-9_-]", "", str(p.get("id") or f"p{i}"))[:24] or f"p{i}",
            "kind": p["kind"],
            "x": _num(p.get("x", 0), -60, 60, 0), "y": _num(p.get("y", 0), 0, 30, 0), "z": _num(p.get("z", 0), -60, 60, 0),
            "rot": _num(p.get("rot", 0), -180, 180, 0), "scale": _num(p.get("scale", 1), 0.3, 4, 1),
            "color": _hex_or(p.get("color"), colors.get("primary") or "#1E3A8A"),
            "text": _arena_text(p.get("text"), 20),
            "locked": bool(p.get("locked", False)),
        })
    return out


def clean_arena(arena: Dict[str, Any], colors: Dict[str, str], errs: List[str], _depth: int = 0) -> Dict[str, Any]:
    arena = arena if isinstance(arena, dict) else {}
    base = default_arena(colors)
    out: Dict[str, Any] = {
        "ice_logo": arena.get("ice_logo") if arena.get("ice_logo") in _ARENA_CHOICES["ice_logo"] else "crest",
        "boards_trim": arena.get("boards_trim") if arena.get("boards_trim") in ("primary", "secondary", "accent") else "primary",
        "name": (_arena_text(arena.get("name") or base["name"], 40) or base["name"]),
        "shape": arena.get("shape") if arena.get("shape") in ARENA_SHAPES else "bowl",
        "lights": arena.get("lights") if arena.get("lights") in ARENA_LIGHTS else "show",
        "customized": bool(arena.get("customized")),
    }
    roof = arena.get("roof")
    out["roof"] = {"dome": "modern", "barn": "timber"}.get(roof, roof) if roof in ARENA_ROOFS else "modern"
    # Older saves only had a shape: carry it into the new footprint and corners.
    legacy_fp = {"horseshoe": "urban", "barn": "barn"}.get(out["shape"], "modern")
    for k, opts in _ARENA_CHOICES.items():
        if k == "ice_logo":
            continue
        v = arena.get(k)
        out[k] = v if v in opts else (legacy_fp if k == "footprint" else base[k])
    if "corner_shape" not in arena and out["shape"] in ("octagon", "barn"):
        out["corner_shape"] = "square"
    if "end_e" not in arena and out["shape"] == "horseshoe":
        out["end_e"] = "open"
    for k, (lo, hi, d) in _ARENA_NUMS.items():
        out[k] = _num(arena.get(k, d), lo, hi, d)
    out["aisle_count"] = int(out["aisle_count"])
    for k, n in _ARENA_TEXTS.items():
        out[k] = _arena_text(arena.get(k), n)
    out["mosaic_text"] = out["mosaic_text"].upper()
    for k in _ARENA_BOOLS:
        out[k] = bool(arena.get(k, False))
    for k in ("seat_color", "seat_accent", "banner_color", "ice_tint", "center_line", "stair_color", "supporters_color", "tunnel_color",
              "beam_color", "rail_color", "kick_color", "gate_color", "pad_color", "glass_tint", "bench_color", "bench_seat", "zamboni_color",
              "board_frame", "board_ring", "ribbon_color", "goal_light_color", "pp_color", "banner_text_color", "marquee_color",
              "stall_color", "towel_color", "mosaic_color"):
        out[k] = _hex_or(arena.get(k), base[k])
    if "rail_color" not in arena:
        out["rail_color"] = _hex_or(colors.get(out["boards_trim"]), base["rail_color"])
    if "board" not in arena and arena.get("jumbotron") is False:
        out["board"] = "none"
    out["jumbotron"] = out["board"] != "none"
    try:
        out["capacity"] = int(max(12000, min(24000, int(arena.get("capacity") or base["capacity"]))))
    except (TypeError, ValueError):
        out["capacity"] = base["capacity"]
    corners = arena.get("corners") if isinstance(arena.get("corners"), dict) else {}
    out["corners"] = {c: corners.get(c) if corners.get(c) in ARENA_CORNER_USES else "seats" for c in ARENA_CORNERS}
    paint = arena.get("seat_paint") if isinstance(arena.get("seat_paint"), dict) else {}
    out["seat_paint"] = {str(k): str(v).upper() for k, v in list(paint.items())[:64]
                         if re.fullmatch(r"[LU]\d{2}", str(k)) and _HEX.match(str(v or ""))}
    ads = []
    for ad in (arena.get("board_ads") or [])[:12] if isinstance(arena.get("board_ads"), list) else []:
        # Positional: segment i keeps its sponsor; an empty name is an unsold segment.
        if isinstance(ad, dict):
            ads.append({"name": _arena_text(ad.get("name"), 18), "color": _hex_or(ad.get("color"), "#FFFFFF"),
                        "text": _hex_or(ad.get("text"), "#071233")})
    out["board_ads"] = ads
    pre = [s for s in (arena.get("pregame") or []) if s in ARENA_CUE_STEPS] if isinstance(arena.get("pregame"), list) else []
    out["pregame"] = pre[:6]
    pl = arena.get("plaza") if isinstance(arena.get("plaza"), list) else []
    out["plaza"] = [p for p in ARENA_PLAZA if p in pl]
    rb = arena.get("rail_banners") if isinstance(arena.get("rail_banners"), list) else []
    out["rail_banners"] = [t for t in (_arena_text(x, 20) for x in rb[:6]) if t]
    gates = arena.get("gates") if isinstance(arena.get("gates"), list) else []
    out["gates"] = [_arena_text(gates[i] if i < len(gates) else "", 20) for i in range(4)]
    out["props"] = _clean_arena_props(arena.get("props"), colors)
    ev = arena.get("events") if isinstance(arena.get("events"), dict) else {}
    events: Dict[str, Any] = {}
    r = ev.get("rivalry") if isinstance(ev.get("rivalry"), dict) else None
    if r:
        events["rivalry"] = {"opponent": _arena_text(r.get("opponent"), 30), "banner": _arena_text(r.get("banner"), 24)}
    t = ev.get("tournament") if isinstance(ev.get("tournament"), dict) else None
    if t:
        flags = t.get("flags") if isinstance(t.get("flags"), list) else []
        events["tournament"] = {"name": _arena_text(t.get("name"), 24) or "World Juniors", "neutral": bool(t.get("neutral", True)),
                                "flags": [x for x in (_arena_text(f, 12) for f in flags[:10]) if x]}
    c = ev.get("ceremony") if isinstance(ev.get("ceremony"), dict) else None
    if c:
        events["ceremony"] = {"kind": c.get("kind") if c.get("kind") in ARENA_CEREMONIES else "retirement",
                              "honoree": _arena_text(c.get("honoree"), 24)}
    pof = ev.get("playoffs") if isinstance(ev.get("playoffs"), dict) else None
    if pof:
        events["playoffs"] = {"slogan": _arena_text(pof.get("slogan"), 20), "mosaic": _arena_text(pof.get("mosaic"), 6).upper()}
    out["events"] = events
    eras = []
    if _depth == 0:
        for e in (arena.get("eras") or [])[:4] if isinstance(arena.get("eras"), list) else []:
            if not isinstance(e, dict) or not isinstance(e.get("arena"), dict):
                continue
            snap = clean_arena({k: v for k, v in e["arena"].items() if k not in ("eras",)}, colors, [], _depth=1)
            snap.pop("eras", None)
            try:
                season = int(e.get("season") or 0)
            except (TypeError, ValueError):
                season = 0
            eras.append({"label": _arena_text(e.get("label"), 24) or "Original barn", "season": season, "arena": snap})
    out["eras"] = eras
    return out


_ARENA_NEUTRAL: Dict[str, float] = {}


def _arena_scores(a: Dict[str, Any], titles: int = 0, retired: int = 0) -> Dict[str, Any]:
    """Atmosphere (noise and edge), comfort (attendance) and heritage (tradition), 0-100 each."""
    notes: List[str] = []
    fp = a.get("footprint") or "modern"
    upper = fp != "barn" and float(a.get("overhang") or 0) > 0.05
    at = 50.0 + {"barn": 10, "urban": 12, "modern": -4, "fieldhouse": 2}.get(fp, 0)
    for end in ("end_w", "end_e"):
        at += {"wall": 7, "suites": -2, "open": -4}.get(a.get(end), 0)
    if upper:
        at += 8 * float(a.get("overhang") or 0)
    if a.get("supporters_spot", "none") != "none":
        at += 8
        notes.append("a standing supporters' section")
    if a.get("flags_spot", "none") != "none":
        at += 2
    dark = (float(a.get("light_lower", 60)) + float(a.get("light_upper", 55))) / 2 < 45 and float(a.get("light_ice", 90)) >= 70
    if dark:
        at += 5
        notes.append("a dark bowl over a bright sheet")
    at += {"industrial": 4, "timber": 2, "truss": 2, "open": -3}.get(a.get("roof"), 0)
    corners = a.get("corners") or {}
    at += sum({"deck": 1, "open": -1}.get(v, 0) for v in corners.values())
    cap = int(a.get("capacity") or 18500)
    at += -4 if cap > 21000 else 3 if cap < 14000 else 0
    if len(a.get("pregame") or []) >= 3:
        at += 3
    if a.get("projection", "none") != "none":
        at += 1
    if float(a.get("crowd_home", 70)) >= 80:
        at += 2
    co = 50.0 + {"modern": 12, "urban": 4, "barn": -10, "fieldhouse": -2}.get(fp, 0)
    co += 4 * sum(1 for e in ("end_w", "end_e") if a.get(e) == "suites")
    co += {"cube": 6, "curved": 8, "vintage": 1, "none": -8}.get(a.get("board"), 0)
    co += min(8, 2 * len(a.get("plaza") or []))
    co += 2 if a.get("hall_of_honour") else 0
    co += 4 if cap >= 20000 else 0
    co += 3 if a.get("roof") in ("modern", "open") else 0
    he = 30.0 + min(24, 6 * titles) + min(16, 4 * retired)
    he += 6 if a.get("statue_name") else 0
    # props placed in the 3D builder: noise makers help the room, honours help the history (both capped)
    kinds = [str(p.get("kind")) for p in (a.get("props") or []) if isinstance(p, dict)]
    at += min(4.0, 1.0 * sum(1 for k in kinds if k in ("speaker", "drum", "cannon", "spotlight")))
    co += min(3.0, 1.0 * sum(1 for k in kinds if k in ("stage", "camera", "plant")))
    he += min(4.0, 1.5 * sum(1 for k in kinds if k in ("statue", "trophy", "banner_stand", "flag")))
    he += 5 if a.get("hall_of_honour") else 0
    he += 5 if a.get("mural") else 0
    named = sum(1 for k in ("stand_w", "stand_e", "concourse", "lounge", "supporters_name") if a.get(k)) + sum(1 for g in a.get("gates") or [] if g)
    he += min(6, named)
    he += {"brick": 6, "clock": 6, "windows": 3, "neon": 2}.get(a.get("signature"), 0)
    he += min(8, 4 * len(a.get("eras") or []))
    he += 4 if fp in ("barn", "fieldhouse") else 0
    he += 2 if a.get("redline_motif", "none") != "none" else 0
    he += 1 if a.get("circle_detail") == "heritage" else 0
    he += 2 if a.get("retired_display") in ("sweater", "wall") and retired else 0
    he += 1 if a.get("motto") else 0
    if a.get("signature") in ("brick", "clock"):
        notes.append("a preserved landmark")
    clamp = lambda v: round(max(15.0, min(99.0, v)), 1)  # noqa: E731
    return {"atmosphere": clamp(at), "comfort": clamp(co), "heritage": clamp(he), "notes": notes[:3]}


def arena_report(session: Any, tid: Optional[str], ident: Dict[str, Any]) -> Dict[str, Any]:
    """What the building does for the club: home edge, playoff edge, attendance, fans, tradition and revenue."""
    colors = (ident or {}).get("colors") or {}
    a = clean_arena((ident or {}).get("arena") or {}, colors, [])
    titles = retired = 0
    ci = 1.0
    if session is not None and tid:
        try:
            lg = ensure_legacy(session)
            titles = sum(1 for k, x in (lg.get("seasons") or {}).items()
                         if isinstance(x, dict) and str(x.get("champion_id") or "") == str(tid) and str(k).isdigit())
            retired = len(lg.get("retired_numbers", {}).get(str(tid), {}) or {})
        except Exception:
            titles = retired = 0
        try:
            from services.league_operations import _cap_index  # noqa: WPS433
            ci = float(_cap_index(session) or 1.0)
        except Exception:
            ci = 1.0
    sc = _arena_scores(a, titles, retired)
    if not _ARENA_NEUTRAL:
        _ARENA_NEUTRAL.update(_arena_scores(clean_arena({}, {}, []), 0, 0))
    n = _ARENA_NEUTRAL
    d_at = sc["atmosphere"] - n["atmosphere"]
    d_co = sc["comfort"] - n["comfort"]
    d_he = sc["heritage"] - n["heritage"]
    playoff_setup = bool((a.get("events") or {}).get("playoffs")) or a.get("towel_color") != "#FFFFFF"
    fx = {
        "home_edge": round(max(-0.035, min(0.05, d_at / 900.0)), 3),
        "playoff_edge": round(max(0.0, min(0.035, (0.01 if playoff_setup else 0.0) + max(0.0, d_at) / 1800.0)), 3),
        "attendance": round(max(-0.025, min(0.025, d_co * 0.0004 + d_he * 0.0002)), 4),
        "fan_lift": round(max(-1.0, min(1.5, d_at / 30.0 + d_he / 50.0)), 2),
        "tradition": round(max(0.0, min(1.5, d_he / 50.0)), 2),
    }
    lines = _arena_lines(a)
    if "neutral_m" not in _ARENA_NEUTRAL:
        _ARENA_NEUTRAL["neutral_m"] = sum(x["m"] for x in _arena_lines(clean_arena({}, {}, [])))
    for x in lines:
        x["m"] = round(x["m"] * ci, 2)
    total = round(sum(x["m"] for x in lines) - _ARENA_NEUTRAL["neutral_m"] * ci, 2)
    return {"scores": {k: sc[k] for k in ("atmosphere", "comfort", "heritage")}, "neutral": {k: n[k] for k in ("atmosphere", "comfort", "heritage")},
            "fx": fx, "lines": lines, "revenue_delta_m": total, "notes": sc["notes"], "titles": titles, "retired": retired}


def _arena_lines(a: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Arena business lines before the cap index ($M). An untouched building nets to zero."""
    lines: List[Dict[str, Any]] = []

    def line(key: str, label: str, m: float) -> None:
        if abs(m) >= 0.01:
            lines.append({"key": key, "label": label, "m": round(m, 3)})

    ads = [x for x in a.get("board_ads") or [] if x.get("name")]
    line("boards", f"Board sponsors ({len(ads)})", 0.15 * len(ads))
    suites = sum(1 for e in ("end_w", "end_e") if a.get(e) == "suites")
    line("suites", f"Suite level ({suites} end{'s' if suites != 1 else ''})", 1.2 * suites)
    plaza = a.get("plaza") or []
    line("plaza_store", "Plaza team store", 0.4 if "store" in plaza else 0)
    line("watch_parties", "Plaza screen watch parties", 0.2 if "screen" in plaza else 0)
    line("plaza_rink", "Public skating on the plaza", 0.15 if "rink" in plaza else 0)
    line("resurfacer", "Resurfacer sponsor", 0.1 if a.get("zamboni_sponsor") else 0)
    line("video_board", "Video board ad inventory", {"cube": 0.3, "curved": 0.5}.get(a.get("board"), 0))
    line("tours", "Hall of honour tours", 0.1 if (a.get("hall_of_honour") or a.get("mural")) else 0)
    line("events", "Special-event bookings", 0.25 * len(a.get("events") or {}))
    line("upkeep", "Building upkeep", -({"modern": 0.4, "urban": 0.2, "barn": 0.1, "fieldhouse": 0.15}.get(a.get("footprint"), 0.2)
                                        + (0.3 if a.get("signature") == "windows" else 0) + (0.2 if a.get("board") == "curved" else 0)))
    return lines


def score_design(ident: Dict[str, Any], slots: List[str]) -> Dict[str, Any]:
    """Fan read on a design: contrast, colour discipline, crest craft. 0-100."""
    notes: List[str] = []
    pts = 60.0
    unis = ident.get("uniforms") or {}
    for k in slots:
        u = unis.get(k)
        if not isinstance(u, dict):
            continue
        c = _contrast(u.get("number_color", "#FFFFFF"), u.get("body", "#000000"))
        if c >= 4.5:
            pts += 6
        elif c < 3:
            pts -= 8
            notes.append(f"{k.replace('_', ' ')} numbers are hard to read")
        hues = {str(u.get(x) or "").upper() for x in ("body", "sleeve", "shoulder", "stripe_color", "stripe_accent", "number_color")}
        if len(hues) > 5:
            pts -= 6
            notes.append(f"{k.replace('_', ' ')} has too many colours")
        elif len(hues) <= 3:
            pts += 4
        if k in ("heritage_classic", "winter_classic") and u.get("vintage"):
            pts += 6
            notes.append("throwback detailing landed")
    layers = (ident.get("crest") or {}).get("layers") or []
    if 3 <= len(layers) <= 9:
        pts += 6
    elif len(layers) > 12:
        pts -= 6
        notes.append("logo is too busy")
    pts = max(5.0, min(99.0, pts))
    grade = "A" if pts >= 85 else "B" if pts >= 72 else "C" if pts >= 58 else "D"
    verdict = {"A": "Instant classic: sold out at the team store",
               "B": "Fans like it, solid merch numbers",
               "C": "Mixed reviews online",
               "D": "Roasted on social media"}[grade]
    return {"score": round(pts), "grade": grade, "verdict": verdict, "notes": notes[:3]}


def club_look_effects(ident: Dict[str, Any], rating: Optional[Dict[str, Any]] = None, session: Any = None, tid: Optional[str] = None) -> Dict[str, Any]:
    """What this season's design does on the ice and at the gate.

    A 60 is a wash. An A (about 90) is roughly +0.15 goals a home game and a
    few percent on merch and tickets. A D costs both.
    """
    scored = rating or score_design(ident or {}, ["home", "away"])
    score = int(scored.get("score") or 60)
    edge = (score - 60) / 200.0
    arena = (ident or {}).get("arena") or {}
    try:
        cap = int(arena.get("capacity") or 18500)
    except (TypeError, ValueError):
        cap = 18500
    if cap >= 20000:
        edge += 0.02
    elif cap <= 15000:
        edge -= 0.015
    # The building itself (arena studio): bowl steepness, ends, balcony, supporters, lighting.
    try:
        ar = arena_report(session, tid, ident or {})
    except Exception:
        ar = {"fx": {}}
    edge += float(ar["fx"].get("home_edge") or 0.0)
    edge = max(-0.16, min(0.22, edge))
    gate = 1.0 + (score - 60) / 500.0
    if (ident or {}).get("use_custom_crest"):
        gate += 0.012
    gate = max(0.94, min(1.08, gate))
    return {
        "score": score,
        "grade": scored.get("grade") or "C",
        "verdict": scored.get("verdict") or "",
        "notes": list(scored.get("notes") or [])[:3],
        "home_edge": round(edge, 3),
        "gate_mult": round(gate, 3),
        "arena_name": str(arena.get("name") or "") if arena.get("customized") else "",
        "primary": str(((ident or {}).get("colors") or {}).get("primary") or ""),
        "playoff_edge": float(ar["fx"].get("playoff_edge") or 0.0),
        "arena_scores": ar.get("scores") or {},
    }


def stamp_club_look(session: Any, tid: str, ident: Dict[str, Any], rating: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write the applied design onto the franchise and the live team."""
    look = club_look_effects(ident, rating, session, tid)
    lg = getattr(session, "legacy", None)
    fr = (lg.get("franchises") or {}).get(str(tid)) if isinstance(lg, dict) else None
    if isinstance(fr, dict):
        fr["club_look"] = look
    team = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    if team is not None:
        try:
            setattr(team, "_club_look", look)
        except Exception:
            log.debug("club look stamp skipped", exc_info=True)
    return look


ORIGINAL_SIX = frozenset({"BOS", "CHI", "DET", "MTL", "MON", "NYR", "TOR"})

_CPU_PALETTES = (
    ("#0C2340", "#C8102E", "#A2AAAD", "#FFFFFF"),
    ("#111111", "#F2C14E", "#E03A3E", "#FFFFFF"),
    ("#00205B", "#C5B783", "#6F263D", "#FFFFFF"),
    ("#041E42", "#FFB81C", "#B9975B", "#FFFFFF"),
    ("#1B4D3E", "#C4CED4", "#CF0A2C", "#FFFFFF"),
    ("#4B2E83", "#B7A57A", "#E8E6E3", "#FFFFFF"),
    ("#6F263D", "#236192", "#A2AAAD", "#FFFFFF"),
    ("#010101", "#862633", "#C8102E", "#FFFFFF"),
)


def _clone(value: Any) -> Any:
    import json
    return json.loads(json.dumps(value))


def _layer(kind: str, **kw: Any) -> Dict[str, Any]:
    row = {
        "id": kw.pop("id"), "kind": kind, "visible": True,
        "x": 0, "y": 0, "scale": 1.0, "rotation": 0,
        "fill": "#FFFFFF", "stroke": "none", "stroke_width": 0,
    }
    row.update(kw)
    return row


def _cpu_crest(initials: str, colors: Dict[str, str], rng: Any) -> Dict[str, Any]:
    shape = rng.choice(CREST_SHAPES)
    symbol = rng.choice([s for s in CREST_SYMBOLS if s != "none"])
    return {
        "shape": shape,
        "layers": [
            _layer("shape", id="base", shape=shape, fill=colors["primary"], stroke=colors["secondary"], stroke_width=6),
            _layer("symbol", id="mark", symbol=symbol, fill=colors["accent"], stroke="none", stroke_width=0, scale=0.42, y=8),
            _layer("text", id="word", text=str(initials or "FC")[:3], fill=colors["neutral"], stroke=colors["secondary"],
                   stroke_width=2, font=rng.choice(NUMBER_FONTS), y=-28, scale=0.7),
        ],
    }


def _paint_uniform(kind: str, colors: Dict[str, str], rng: Any) -> Dict[str, Any]:
    uni = default_uniform(kind, colors)
    uni["stripe"] = rng.choice(JERSEY_STRIPES)
    uni["collar"] = rng.choice(COLLARS)
    uni["number_font"] = rng.choice(NUMBER_FONTS)
    uni["nameplate"] = rng.choice(NAMEPLATES)
    uni["waist_stripe"] = bool(rng.random() < 0.7)
    uni["laces"] = uni["collar"] in ("lace", "laced-v")
    return uni


def build_cpu_identity(ident: Dict[str, Any], rng: Any, kind: str, team: Any = None) -> Dict[str, Any]:
    """A CPU redesign. ``full`` is a rebrand: new colours, crest, sweaters and barn."""
    nxt = _clone(ident)
    colors = dict(nxt.get("colors") or {})
    if kind == "full":
        colors = dict(zip(("primary", "secondary", "accent", "neutral"), rng.choice(_CPU_PALETTES)))
        nxt["colors"] = colors
        if team is not None:
            city = str(getattr(team, "city", "") or nxt.get("city") or "")
            abbr = _abbr(team)
            if _ABBR.match(abbr):
                nxt["abbreviation"] = abbr
            if city:
                nxt["city"] = city
                nick = str(nxt.get("nickname") or "").strip() or abbr
                nxt["name"] = f"{city} {nick}".strip()[:32]
    else:
        nxt["colors"] = colors
    initials = "".join(w[0] for w in str(nxt.get("nickname") or nxt.get("abbreviation") or "FC").split()[:2]).upper() or "FC"
    if kind in ("full", "logo", "kit"):
        nxt["crest"] = _cpu_crest(initials, colors, rng)
        nxt["use_custom_crest"] = True
    if kind in ("full", "jersey", "kit"):
        unis = dict(nxt.get("uniforms") or {})
        unis["home"] = _paint_uniform("home", colors, rng)
        unis["away"] = _paint_uniform("away", colors, rng)
        nxt["uniforms"] = unis
    if kind in ("full", "arena"):
        city = str(nxt.get("city") or "Home")
        barn = rng.choice(("Arena", "Centre", "Garden", "Coliseum", "Place"))
        arena = dict(nxt.get("arena") or {})
        arena.update({
            "name": f"{city} {barn}"[:40],
            "customized": True,
            "shape": rng.choice(ARENA_SHAPES),
            "roof": rng.choice(ARENA_ROOFS),
            "lights": rng.choice(ARENA_LIGHTS),
            "capacity": int(rng.choice((15500, 17000, 18000, 18600, 19500, 21000))),
            "seat_color": colors.get("primary", "#1E3A8A"),
            "seat_accent": colors.get("secondary", "#FFFFFF"),
            # CPU barns get character too: a footprint, end stands, a balcony, maybe a supporters' end.
            "footprint": rng.choice(ARENA_FOOTPRINTS),
            "end_w": rng.choice(("standard", "standard", "wall", "suites")),
            "end_e": rng.choice(("standard", "standard", "suites", "open")),
            "overhang": rng.choice((0.0, 0.2, 0.35, 0.5, 0.7)),
            "supporters_spot": rng.choice(("none", "none", "w", "e")),
            "board": rng.choice(("cube", "cube", "curved", "vintage")),
            "redline_motif": rng.choice(("none", "none", "diamonds", "initials", "stars")),
            "rail_color": colors.get("primary", "#1E3A8A"),
        })
        if arena.get("roof") in ("dome", "barn"):
            arena["roof"] = "modern" if arena["roof"] == "dome" else "timber"
        nxt["arena"] = arena
    return nxt


def _wear_full_rebrand(team: Any, ident: Dict[str, Any]) -> None:
    """A full rebrand is the name the league sees, not only a saved crest.

    ``team.name`` is the nickname ("Bruins") next to ``team.city`` ("Boston"). Writing the
    full name there made every "city + name" label read "Boston Boston Bruins"."""
    name = str(ident.get("name") or "")
    city = str(ident.get("city") or "")
    abbr = str(ident.get("abbreviation") or "")
    nick = str(ident.get("nickname") or "").strip()
    if not nick and name:
        nick = name[len(city):].strip() if city and name.lower().startswith(city.lower()) else name
    for attr, val in (
        ("name", nick), ("full_name", name),
        ("city", city), ("abbr", abbr), ("abbreviation", abbr),
    ):
        if not val:
            continue
        try:
            setattr(team, attr, val)
        except Exception:
            log.debug("cpu rebrand name skipped", exc_info=True)


def _unveil_cpu(session: Any, team: Any, kind: str, reason: str) -> Optional[Dict[str, Any]]:
    tid = _tid(team)
    ident = current_identity(session, tid)
    rng = getattr(getattr(session, "sim", None), "rng", None)
    if not ident or rng is None:
        return None
    proposed = build_cpu_identity(ident, rng, kind, team if kind == "full" else None)
    try:
        out = rebrand(session, tid, proposed, reason=reason, source="cpu")
    except Exception:
        log.debug("cpu design rebrand skipped", exc_info=True)
        return None
    if not out.get("ok") or out.get("unchanged"):
        return None
    lg = ensure_legacy(session)
    fr = lg["franchises"].get(tid) or {}
    fr["last_cpu_design_season"] = int(getattr(session, "season_calendar_year", 0) or 0)
    clean = out.get("identity") or {}
    if kind == "full":
        _wear_full_rebrand(team, clean)
    body = str(((clean.get("uniforms") or {}).get("home") or {}).get("body") or "")
    if body and kind in ("full", "jersey", "kit"):
        try:
            team.primary_color = body
        except Exception:
            log.debug("cpu jersey colour skipped", exc_info=True)
    return {
        "team_id": tid,
        "name": clean.get("name"),
        "abbreviation": clean.get("abbreviation"),
        "kind": kind,
        "reason": reason,
    }


def apply_cpu_relocation_rebrand(session: Any, team: Any) -> Optional[Dict[str, Any]]:
    """A club that changes cities wears a new crest, sweater and barn that season."""
    tid = _tid(team)
    if not tid or tid == str(getattr(session, "user_team_id", "") or ""):
        return None
    if _abbr(team) in ORIGINAL_SIX:
        return None
    lg = ensure_legacy(session)
    fr = lg["franchises"].get(tid) or {}
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    if int(fr.get("last_cpu_design_season") or 0) == sy and sy:
        return None
    return _unveil_cpu(session, team, "full", "Relocation rebrand")


def run_cpu_design_season(session: Any) -> List[Dict[str, Any]]:
    """Once an offseason, a few CPU clubs redraw. The Original Six never do.

    A club that relocated this season always gets a full rebrand. Everyone else
    waits at least three years, then only sometimes changes a sweater, a logo,
    the barn, or the whole look.
    """
    lg = ensure_legacy(session)
    rng = getattr(getattr(session, "sim", None), "rng", None)
    if rng is None:
        return []
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    uid = str(getattr(session, "user_team_id", "") or "")
    moved_ids = set()
    try:
        from services.league_governance import ensure_governance
        gov = ensure_governance(session)
        for row in gov.get("relocations") or []:
            if int(row.get("season") or 0) == sy:
                moved_ids.add(str(row.get("team_id") or ""))
    except Exception:
        log.debug("cpu design relocation check skipped", exc_info=True)
    unveiled: List[Dict[str, Any]] = []
    for team in _teams(session):
        tid = _tid(team)
        if not tid or tid == uid:
            continue
        if _abbr(team) in ORIGINAL_SIX:
            continue
        fr = lg["franchises"].get(tid) or {}
        ident = current_identity(session, tid)
        if not ident:
            continue
        last = int(fr.get("last_cpu_design_season") or 0)
        if last and last == sy:
            continue
        gap = (sy - last) if last else 99
        relocated = tid in moved_ids
        if relocated:
            kind = "full"
        elif gap < 3:
            continue
        else:
            chance = 0.45 if gap >= 6 else 0.08
            if rng.random() > chance:
                continue
            kind = "full" if rng.random() < 0.2 else rng.choice(("jersey", "logo", "arena", "kit"))
        reason = "Relocation rebrand" if relocated else f"CPU {kind} unveil"
        row = _unveil_cpu(session, team, kind, reason)
        if row:
            unveiled.append(row)
    if unveiled:
        names = ", ".join(str(row.get("name") or row.get("abbreviation") or "") for row in unveiled[:6])
        try:
            from services.franchise_sim import _record_storyline
            _record_storyline(session, {
                "type": "legacy", "category": "legacy", "season_year": sy,
                "headline": f"Design desk: {len(unveiled)} clubs unveil new looks",
                "summary": names,
                "evidence": ["legacy:cpu-design"],
                "effects": {},
            })
        except Exception:
            log.debug("cpu design storyline skipped", exc_info=True)
    return unveiled


def lean_league_identities(session: Any) -> List[Dict[str, Any]]:
    """Crests, sweaters and barns CPU clubs are actually wearing."""
    lg = ensure_legacy(session)
    uid = str(getattr(session, "user_team_id", "") or "")
    rows: List[Dict[str, Any]] = []
    for team in _teams(session):
        tid = _tid(team)
        if not tid or tid == uid or _abbr(team) in ORIGINAL_SIX:
            continue
        fr = lg["franchises"].get(tid) or {}
        ident = current_identity(session, tid)
        if not ident:
            continue
        ver = int(fr.get("current_version") or 1)
        arena = ident.get("arena") or {}
        custom_logo = bool(ident.get("use_custom_crest"))
        custom_arena = bool(arena.get("customized"))
        if ver <= 1 and not custom_logo and not custom_arena:
            continue
        home = (ident.get("uniforms") or {}).get("home") or {}
        rows.append({
            "team_id": tid,
            "abbreviation": ident.get("abbreviation"),
            "name": ident.get("name"),
            "use_custom_crest": custom_logo,
            "crest": ident.get("crest") if custom_logo else None,
            "arena_name": arena.get("name") if custom_arena else "",
            "home_jersey": {
                "body": home.get("body"),
                "sleeve": home.get("sleeve"),
                "shoulder": home.get("shoulder"),
                "number_color": home.get("number_color"),
            } if ver > 1 else None,
        })
    return rows


def hydrate_club_look(session: Any) -> None:
    """Copy every saved design onto its team before games are played."""
    lg = getattr(session, "legacy", None)
    if not isinstance(lg, dict):
        return
    by_id = getattr(session, "team_by_id", None) or {}
    for tid, fr in (lg.get("franchises") or {}).items():
        if not isinstance(fr, dict):
            continue
        look = fr.get("club_look")
        if not isinstance(look, dict):
            continue
        team = by_id.get(str(tid))
        if team is None:
            continue
        try:
            setattr(team, "_club_look", look)
        except Exception:
            log.debug("club look hydrate skipped", exc_info=True)


def unveil(session: Any, tid: str, proposed: Dict[str, Any], slots: List[str], occasion: str = "") -> Dict[str, Any]:
    out = rebrand(session, tid, proposed, reason=(occasion or "Jersey unveil"))
    if not out.get("ok"):
        return out
    clean = out.get("identity") or proposed
    rating = score_design(clean, [s for s in slots if s] or ["home", "away"])
    out["rating"] = rating
    try:
        look = stamp_club_look(session, tid, clean, rating)
        out["club_look"] = look
        team = (getattr(session, "team_by_id", None) or {}).get(str(tid))
        delta = (rating["score"] - 60) / 6.0
        cur = float(getattr(team, "_fan_confidence", 0.5) or 0.5)
        team._fan_confidence = max(0.0, min(100.0, cur + delta)) if cur > 1.5 else max(0.0, min(1.0, cur + delta / 100.0))
        from services.outdoor_games import _wire
        edge = look["home_edge"]
        gate = (look["gate_mult"] - 1.0) * 100.0
        _wire(session, f"{clean.get('name', 'Club')} unveil {occasion or 'new jerseys'}: {rating['verdict']}",
              f"Fan grade {rating['grade']} ({rating['score']}/100). Home ice {edge:+.2f} goals a game, gate {gate:+.1f}%. "
              + "; ".join(rating["notes"]), str(tid))
    except Exception:
        log.debug("unveil reaction skipped", exc_info=True)
    return out


def _lum(hexc: str) -> float:
    c = [int(hexc[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _contrast(a: str, b: str) -> float:
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def rebrand(session: Any, tid: str, proposed: Dict[str, Any], *, reason: str = "", request_id: Optional[str] = None, source: str = "user") -> Dict[str, Any]:
    """Atomic: validate everything first, then append one identity version. Nothing on the
    team object, roster, standings or history changes. A retried request_id is a no-op."""
    lg = ensure_legacy(session)
    tid = str(tid)
    fr = lg["franchises"].get(tid)
    if fr is None:
        raise ValueError("Unknown franchise")
    clean, errs = validate_identity(proposed)
    if errs:
        return {"ok": False, "errors": errs}
    if request_id and any(v.get("request_id") == request_id for v in fr["identity_versions"]):
        return {"ok": True, "duplicate": True, "identity": current_identity(session, tid), "version": fr["current_version"]}
    prev = current_identity(session, tid)
    changed = sorted(k for k in clean if clean.get(k) != prev.get(k))
    if not changed:
        return {"ok": True, "unchanged": True, "identity": prev, "version": fr["current_version"]}
    ver = max(int(v.get("version") or 0) for v in fr["identity_versions"]) + 1
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    fr["identity_versions"].append({"version": ver, "effective_season": sy, "identity": clean, "changed": changed,
                                    "reason": str(reason or "Rebrand")[:160], "source": source if source in ("user", "cpu") else "user", "at": _now_iso(),
                                    "request_id": request_id})
    fr["current_version"] = ver
    eid, _ = _record_event(lg, "rebrand", sy, (tid, ver), team_ids=[tid],
                           payload={"from_name": prev.get("name"), "to_name": clean.get("name"), "changed": changed, "version": ver},
                           iso=_today_iso(session))
    lg.pop("_cache", None)
    try:
        from services.franchise_sim import _record_storyline
        if tid == str(getattr(session, "user_team_id", "")):
            _record_storyline(session, {"type": "legacy", "category": "legacy", "team_id": tid, "season_year": sy,
                                        "headline": f"{clean['name']} unveil a new identity", "legacy_event_id": eid,
                                        "evidence": ["legacy:rebrand"], "effects": {}})
    except Exception:
        log.debug("rebrand storyline skipped", exc_info=True)
    try:
        stamp_club_look(session, tid, clean)
    except Exception:
        log.debug("rebrand club look skipped", exc_info=True)
    return {"ok": True, "identity": clean, "version": ver, "changed": changed}


# --------------------------------------------------------------------------- philosophy
def set_philosophy(session: Any, tid: str, key: str) -> Dict[str, Any]:
    if key not in PHILOSOPHIES:
        raise ValueError(f"philosophy must be one of {', '.join(PHILOSOPHIES)}")
    lg = ensure_legacy(session)
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    rec = lg["philosophy"].setdefault(str(tid), {"declared": None, "history": []})
    if rec["declared"] != key:
        rec["history"].append({"key": key, "season": sy, "at": _now_iso()})
        rec["declared"] = key
    return philosophy_report(session, tid)


def philosophy_report(session: Any, tid: str) -> Dict[str, Any]:
    """Declared (what the GM says), observed (what the club does, from evidence)."""
    lg = ensure_legacy(session)
    tid = str(tid)
    team = _team(session, tid)
    roster = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    _archive_trades(session, lg)
    trades = [t for t in lg["trades"].values() if tid in t.get("teams", [])]
    picks_out = picks_in = young_out = young_in = vets_in = 0
    for t in trades:
        for pk in t.get("picks") or []:
            if str(pk.get("from_team_id")) == tid:
                picks_out += 1
            if str(pk.get("to_team_id")) == tid:
                picks_in += 1
        for m in t.get("players") or []:
            age = _i(m.get("age"))
            if str(m.get("from_team_id")) == tid and age and age <= 22:
                young_out += 1
            if str(m.get("to_team_id")) == tid and age and age <= 22:
                young_in += 1
            if str(m.get("to_team_id")) == tid and age >= 30:
                vets_in += 1
    # Drafted-by comes from the in-save draft record, else the player's own drafted_by_team_id.
    homegrown = sum(1 for p in roster if str((((lg["players"].get(_pid(p)) or {}).get("draft")) or {}).get("team_id")
                                             or getattr(p, "drafted_by_team_id", "") or "") == tid)
    seasons = sorted(int(k) for k, s in lg["seasons"].items() if s.get("complete"))
    continuity = None
    if seasons:
        last = seasons[-1]
        prev_ids = {pid for pid, pr in lg["players"].items() if any(s.get("season") == last and s.get("team_id") == tid for s in pr.get("seasons") or [])}
        if prev_ids:
            continuity = round(sum(1 for p in roster if _pid(p) in prev_ids) / max(1, len(roster)), 2)
    ages = [int(getattr(getattr(p, "identity", None), "age", 0) or getattr(p, "age", 0) or 0) for p in roster]
    ages = [a for a in ages if a]
    evidence = {
        "trades_made": len(trades), "picks_traded_away": picks_out, "picks_acquired": picks_in,
        "young_players_traded_away": young_out, "young_players_acquired": young_in, "veterans_acquired": vets_in,
        "roster_drafted_by_club": homegrown, "roster_returning_share": continuity,
        "roster_avg_age": round(sum(ages) / len(ages), 1) if ages else None,
    }
    tags = []
    if picks_out + young_out >= 4 and picks_out + young_out > 2 * (picks_in + young_in):
        tags.append(("win_now", "Trades futures for the present", f"{picks_out} picks and {young_out} young players out vs {picks_in + young_in} in"))
    if picks_in + young_in >= 4 and picks_in + young_in > 2 * (picks_out + young_out):
        tags.append(("flexibility", "Accumulates future assets", f"{picks_in} picks and {young_in} young players in"))
    if continuity is not None and continuity >= 0.75:
        tags.append(("continuity", "Keeps its core together", f"{int(continuity * 100)}% of the roster returned"))
    if vets_in >= 3:
        tags.append(("veteran_leadership", "Adds veterans", f"{vets_in} players aged 30+ acquired by trade"))
    if homegrown >= 8:
        tags.append(("homegrown", "Built from its own draft", f"{homegrown} roster players were drafted by the club"))
    rec = lg["philosophy"].get(tid) or {}
    declared = rec.get("declared")
    conflict = None
    opposite = {"draft_develop": "win_now", "homegrown": "win_now", "patient_build": "win_now", "win_now": "flexibility",
                "continuity": "win_now", "flexibility": "win_now"}
    if declared and opposite.get(declared) in [t[0] for t in tags]:
        conflict = f"Declared '{PHILOSOPHIES[declared]}', but the record shows '{dict((t[0], t[1]) for t in tags)[opposite[declared]]}'."
    return {"team_id": tid, "declared": declared, "declared_label": PHILOSOPHIES.get(declared or ""), "history": rec.get("history", []),
            "observed": [{"key": k, "label": l, "evidence": e} for k, l, e in tags], "evidence": evidence, "conflict": conflict,
            "options": PHILOSOPHIES,
            "effect_note": "Philosophy is descriptive: it does not change ratings or force trades. CPU clubs are unaffected."}


# --------------------------------------------------------------------------- HOF & retired numbers
def record_death(session: Any, player: Any, team: Any, obit: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Keep a player who died in the Legacy Hall. He is purged from every roster the same
    day, and the Hall only ever read living rosters and retirement rows, so his whole career
    (pre-save NHL line, this save's seasons, the games he played this year) vanished."""
    lg = ensure_legacy(session)
    pid = _pid(player)
    if not pid:
        return {}
    obit = dict(obit or {})
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    tid = _tid(team) if team is not None else ""
    pr = lg["players"].setdefault(pid, _blank_player(pid))
    pr["name"] = pr.get("name") or obit.get("name") or _pname(player)
    pr["position"] = pr.get("position") or _ppos(player)
    if tid and tid not in pr.setdefault("teams", []):
        pr["teams"].append(tid)
    # Pre-save NHL career, the same way the Hall imports it for living players.
    try:
        cs = getattr(player, "career_stats", None)
        rows = [r for r in (cs.get("seasons") if isinstance(cs, dict) else []) or [] if isinstance(r, dict) and r.get("source") != "sim"]
        have = {(str(r.get("season")), str(r.get("team") or ""), str(r.get("league") or "")) for r in (pr.get("imported_seasons") or [])}
        for r in rows[-30:]:
            key = (str(r.get("season")), str(r.get("team") or r.get("team_abbrev") or ""), str(r.get("league") or ""))
            if key in have:
                continue
            have.add(key)
            pr.setdefault("imported_seasons", []).append({
                "season": str(r.get("season")), "team": r.get("team") or r.get("team_abbrev"), "league": r.get("league"),
                "gp": r.get("gp"), "g": r.get("g"), "a": r.get("a"), "pts": r.get("pts"), "plus_minus": r.get("plus_minus"),
                "pim": r.get("pim"), "w": r.get("wins") or r.get("w"), "so": r.get("shutouts") or r.get("so"),
                "sv_pct": r.get("sv_pct"), "source": "import"})
    except Exception:
        pass
    # His final (partial) season in this save.
    r = (getattr(session, "player_season_stats", None) or {}).get(pid)
    if isinstance(r, dict) and _i(r.get("gp")) > 0:
        line = _stat_line(r, sy, str(r.get("team_id") or tid), "regular")
        line["final_season"] = True
        pr["seasons"] = [x for x in pr.get("seasons") or [] if not (x.get("season") == sy and x.get("source") == "simulated"
                                                                     and (x.get("scope") or "regular") == "regular")]
        pr["seasons"].append(line)
    age = obit.get("age") or getattr(getattr(player, "identity", None), "age", None) or getattr(player, "age", None)
    team_name = obit.get("team_name") or (getattr(team, "name", "") if team is not None else "")
    pr["deceased"] = {
        "season": sy, "died_on": obit.get("died_on") or "", "cause": obit.get("cause") or getattr(player, "death_cause", "") or "",
        "age": _i(age) if age else None, "team_id": tid, "team_name": team_name, "overall": obit.get("ovr"),
    }
    pr["retired_season"] = pr.get("retired_season") or sy
    pr["retirement"] = pr.get("retirement") or {"type": "deceased", "final_team": team_name, "age": _i(age) if age else None,
                                               "overall": obit.get("ovr")}
    memo = lg.setdefault("in_memoriam", [])
    if not any(str(m.get("player_id")) == pid for m in memo):
        memo.append({"player_id": pid, "name": pr["name"], "position": pr.get("position"), **pr["deceased"]})
    _record_event(lg, "death", sy, (pid,), player_ids=[pid], team_ids=[tid] if tid else [],
                  payload={"name": pr["name"], "age": pr["deceased"]["age"], "team": team_name})

    return pr


def _backfill_deaths(session: Any, lg: Dict[str, Any]) -> None:
    """Deaths recorded before the Hall kept them (old saves): rebuild from the obituary."""
    recs = list(((getattr(session, "mourning", None) or {}).get("records")) or [])
    have = {str(m.get("player_id")) for m in lg.get("in_memoriam") or []}
    for rec in recs:
        if not isinstance(rec, dict) or str(rec.get("player_id") or "") in have:
            continue
        ob = dict(rec.get("obituary") or {})
        pid = str(rec.get("player_id") or "")
        if not pid:
            continue
        sy = _i(rec.get("season")) or int(getattr(session, "season_calendar_year", 0) or 0)
        pr = lg["players"].setdefault(pid, _blank_player(pid))
        pr["name"] = pr.get("name") or ob.get("name") or rec.get("name")
        pr["position"] = pr.get("position") or ob.get("position")
        tid = str(rec.get("team_id") or ob.get("team_id") or "")
        if tid and tid not in pr.setdefault("teams", []):
            pr["teams"].append(tid)
        r = (getattr(session, "player_season_stats", None) or {}).get(pid)
        if isinstance(r, dict) and _i(r.get("gp")) > 0 and not any(x.get("season") == sy for x in pr.get("seasons") or []):
            line = _stat_line(r, sy, str(r.get("team_id") or tid), "regular")
            line["final_season"] = True
            pr.setdefault("seasons", []).append(line)
        car = ob.get("career") or {}
        if not pr.get("imported_seasons") and (car.get("gp") or 0):
            pr["imported_seasons"] = [{"season": "Career before this save", "team": ob.get("team_name"), "league": "NHL",
                                       "gp": car.get("gp"), "g": car.get("g"), "a": car.get("a"), "pts": car.get("pts"),
                                       "source": "obituary"}]
        pr["deceased"] = {"season": sy, "died_on": ob.get("died_on") or "", "cause": ob.get("cause") or "",
                          "age": ob.get("age"), "team_id": tid, "team_name": ob.get("team_name") or "", "overall": ob.get("ovr")}
        pr["retired_season"] = pr.get("retired_season") or sy
        pr["retirement"] = pr.get("retirement") or {"type": "deceased", "final_team": ob.get("team_name"), "age": ob.get("age"), "overall": ob.get("ovr")}
        lg.setdefault("in_memoriam", []).append({"player_id": pid, "name": pr["name"], "position": pr.get("position"), **pr["deceased"]})
        _record_event(lg, "death", sy, (pid,), player_ids=[pid], team_ids=[tid] if tid else [],
                      payload={"name": pr["name"], "age": ob.get("age"), "team": ob.get("team_name")})
        have.add(pid)


def retire_number(session: Any, tid: str, pid: str, number: int) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    tid, pid = str(tid), str(pid)
    if not 0 <= int(number) <= 99:
        raise ValueError("number must be 0-99")
    pr = lg["players"].get(pid)
    if pr is None:
        raise ValueError("Player has no history in this save")
    played = [s for s in pr.get("seasons") or [] if s.get("team_id") == tid]
    if not played:
        raise ValueError("Player never played for this franchise in this save")
    from services.legacy_living import sync_numbers
    sync_numbers(session, lg)
    book = lg["retired_numbers"].setdefault(tid, {})
    if str(number) in book:
        raise ValueError(f"#{number} is already retired by this franchise")
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    book[str(number)] = {"player_id": pid, "name": pr.get("name"), "season": sy,
                         "identity_version": int((lg["franchises"].get(tid) or {}).get("current_version") or 1),
                         "seasons_with_club": len(played)}
    _record_event(lg, "number_retired", sy, (tid, number), team_ids=[tid], player_ids=[pid], payload={"number": number, "name": pr.get("name")})
    sync_numbers(session, lg)
    session._brand_cache = {}
    return {"retired_numbers": book}


# --------------------------------------------------------------------------- league / season views
def season_view(session: Any, season: int) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    s = lg["seasons"].get(str(season))
    if not s:
        return {"found": False, "season": season, "coverage_note": _coverage_note(lg)}
    names = {t: _team_name_at(session, lg, t, r.get("identity_version")) for t, r in (s.get("standings") or {}).items()}
    top = {}
    for stat in ("pts", "g", "w"):
        rows = [(pid, pr, ln) for pid, pr, ln in _all_lines(lg) if ln.get("season") == int(season) and stat in ln]
        rows.sort(key=lambda r: -_i(r[2].get(stat)))
        top[stat] = [{"player_id": pid, "name": pr.get("name"), "team_id": ln.get("team_id"), "value": _i(ln.get(stat))} for pid, pr, ln in rows[:5]]
    return {"found": True, **{k: v for k, v in s.items() if k != "draft"}, "team_names": names, "leaders": top,
            "draft_size": len(s.get("draft") or [])}


def league_overview(session: Any) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    try:
        _backfill_deaths(session, lg)
    except Exception:
        pass
    seasons = sorted((s for s in lg["seasons"].values() if s.get("complete") or (s.get("stages") or {}).get("cup") or s.get("champion_id")), key=lambda s: s["season"])
    champs: Dict[str, List[int]] = {}
    for s in seasons:
        if s.get("champion_id"):
            champs.setdefault(s["champion_id"], []).append(s["season"])
    dynasties = []
    for tid, yrs in champs.items():
        yrs = sorted(yrs)
        for i in range(len(yrs)):
            window = [y for y in yrs if yrs[i] <= y < yrs[i] + 5]
            if len(window) >= 3:
                dynasties.append({"team_id": tid, "name": _team_name_at(session, lg, tid), "titles": window})
                break
    return {
        "seasons": [{"season": s["season"], "label": s["label"], "champion_id": s.get("champion_id"),
                     "champion_name": _team_name_at(session, lg, s["champion_id"], (s.get("standings", {}).get(s["champion_id"]) or {}).get("identity_version")) if s.get("champion_id") else None,
                     "finalist_id": s.get("finalist_id"), "source": s.get("source")} for s in seasons],
        "titles_by_team": sorted([{"team_id": t, "name": _team_name_at(session, lg, t), "titles": y} for t, y in champs.items()], key=lambda r: -len(r["titles"])),
        "dynasties": dynasties, "hall_of_fame": sorted(lg["hof"].values(), key=lambda h: h.get("inducted_season") or 0),
        "in_memoriam": sorted(lg.get("in_memoriam") or [], key=lambda m: -(m.get("season") or 0)),
        "coverage": lg["coverage"], "coverage_note": _coverage_note(lg),
    }


def timeline(session: Any, *, team_id: Optional[str] = None, ev_type: Optional[str] = None, limit: int = 40, offset: int = 0) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    evs = [e for e in lg["events"].values() if (not team_id or str(team_id) in e.get("team_ids", [])) and (not ev_type or e["type"] == ev_type)]
    evs.sort(key=lambda e: (e.get("season") or 0, e.get("iso") or "", e["id"]), reverse=True)
    page = evs[offset: offset + max(1, min(100, limit))]
    return {"total": len(evs), "events": [dict({k: v for k, v in e.items() if not k.startswith("_")}, headline=_event_headline(session, lg, e)) for e in page]}


# --------------------------------------------------------------------------- trivia
def trivia(session: Any, tid: str, n: int = 6) -> Dict[str, Any]:
    """Facts computed from stored history only; each item carries its source and ids.
    Selection is deterministic per (team, season): stable across renders, rotates yearly."""
    lg = ensure_legacy(session)
    tid = str(tid)
    summ = franchise_summary(session, tid)
    name = summ["identity"].get("name") or tid
    poss = name + ("'" if name.endswith("s") else "'s")
    facts: List[Dict[str, Any]] = []

    def add(key: str, kind: str, text: str, source: str, *, season: Any = None, players: Iterable[str] = (), link: Optional[Dict[str, Any]] = None) -> None:
        facts.append({"id": f"tv_{tid}_{key}", "kind": kind, "text": text, "source": source, "season": season,
                      "player_ids": list(players), "team_ids": [tid], "link": link})

    if summ["best_season"]:
        b = summ["best_season"]
        add("best_season", "A Record That Still Stands", f"{poss} best season in this save is {b['label']}: {b['w']}-{b['l']}-{b['otl']}, {b['pts']} points.",
            "franchise season standings", season=b["season"], link={"type": "season", "season": b["season"]})
    if summ["most_games"]:
        m = summ["most_games"]
        add("most_games", "Franchise Ironman", f"{m['name']} has played {m['gp']} games for {name}, the most in this save.",
            "player season lines", players=[m["player_id"]], link={"type": "player", "player_id": m["player_id"]})
    if summ["top_homegrown"]:
        h = summ["top_homegrown"]
        add("homegrown", "Homegrown", f"{h['name']} is {poss} most productive player drafted by the club: {h['pts']} points.",
            "draft records + season lines", players=[h["player_id"]], link={"type": "player", "player_id": h["player_id"]})
    if summ["longest_captain"]:
        c = summ["longest_captain"]
        add("captain", "Captaincy Legacy", f"{c['name']} has the longest captaincy on record: {c['seasons']} season{'s' if c['seasons'] != 1 else ''}.",
            "captaincy history", players=[c["player_id"]], link={"type": "player", "player_id": c["player_id"]})
    riv = rivalries(session, tid, limit=1)["rivalries"]
    if riv:
        r = riv[0]
        other = r["names"][1] if r["teams"][0] == tid else r["names"][0]
        add("rival", "Rivalry", f"{poss} fiercest rival is {other}: {r['inputs']['series']} playoff series, {r['inputs']['one_goal'] or 'no'} one-goal game{'s' if r['inputs']['one_goal'] != 1 else ''}.",
            "head-to-head ledger", link={"type": "rivalry", "teams": r["teams"]})
    if summ.get("longest_playoff_streak"):
        add("po_streak", "Playoff Streak", f"Longest playoff streak: {summ['longest_playoff_streak']} straight season{'s' if summ['longest_playoff_streak'] != 1 else ''}.", "franchise season standings")
    if summ.get("current_playoff_drought"):
        add("drought", "Drought", f"{name} have missed the playoffs {summ['current_playoff_drought']} straight season{'s' if summ['current_playoff_drought'] != 1 else ''}.", "franchise season standings")
    late = None
    for c in draft_history(session, team_id=tid)["classes"]:
        for pk in c["picks"]:
            if (pk.get("round") or 0) >= 2 and pk["nhl_pts"] > (late["nhl_pts"] if late else 0):
                late = pk
    if late and late["nhl_pts"] > 0:
        add("late_pick", "Draft Class Spotlight", f"Best pick after round one: {late['name']} (round {late['round']}, {late['season']}), {late['nhl_pts']} NHL points.",
            "draft records + season lines", season=late["season"], players=[late["player_id"]], link={"type": "player", "player_id": late["player_id"]})
    rows = summ["seasons"]
    if len(rows) >= 2:
        jumps = [(rows[i]["pts"] - rows[i - 1]["pts"], rows[i]) for i in range(1, len(rows))]
        d, r = max(jumps, key=lambda x: x[0])
        if d > 0:
            add("jump", "The Turning Point", f"Biggest one-year improvement: +{d} points in {r['label']}.", "franchise season standings", season=r["season"])
    if rows and len(rows) >= 2:
        first, last = rows[0], rows[-1]
        add("year_one", "What Changed Since Year One?", f"{first['label']}: {first['pts']} points. {last['label']}: {last['pts']} points.", "franchise season standings")
    tr = trade_history(session, team_id=tid, limit=50)["trades"]
    big = max(tr, key=lambda t: len(t.get("players") or []) + len(t.get("picks") or []), default=None)
    if big and (len(big.get("players") or []) + len(big.get("picks") or [])) >= 3:
        add("big_trade", "A Trade Revisited", f"Largest trade on record: {big.get('headline') or str(len(big['players'])) + ' players, ' + str(len(big['picks'])) + ' picks'}.",
            "trade archive", season=big.get("season"), link={"type": "trade", "trade_id": big["trade_id"]})
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    seed = int(hashlib.sha1(f"{tid}|{sy}".encode()).hexdigest()[:8], 16)
    facts.sort(key=lambda f: int(hashlib.sha1(f"{seed}|{f['id']}".encode()).hexdigest()[:8], 16))
    return {"team_id": tid, "facts": facts[:n], "total_available": len(facts),
            "note": "Every fact is computed from this save's stored history. Facts with no supporting data are omitted."}


# --------------------------------------------------------------------------- lean state hook
def lean_identity_block(session: Any) -> Optional[Dict[str, Any]]:
    """Tiny block for /api/franchise/state: the user club's current presentation only."""
    lg = getattr(session, "legacy", None)
    if not isinstance(lg, dict):
        return None
    uid = str(getattr(session, "user_team_id", "") or "")
    fr = (lg.get("franchises") or {}).get(uid)
    if not fr:
        return None
    hydrate_club_look(session)
    ident = current_identity(session, uid)
    home = (ident.get("uniforms") or {}).get("home") or {}
    look = fr.get("club_look") if isinstance(fr.get("club_look"), dict) else {}
    arena = ident.get("arena") or {}
    return {
        "team_id": uid,
        "version": fr.get("current_version"),
        "name": ident.get("name"),
        "city": ident.get("city"),
        "nickname": ident.get("nickname"),
        "abbreviation": ident.get("abbreviation"),
        "colors": ident.get("colors"),
        "use_custom_crest": bool(ident.get("use_custom_crest")),
        "crest": ident.get("crest") if ident.get("use_custom_crest") else None,
        "arena": {
            "name": arena.get("name"),
            "customized": bool(arena.get("customized")),
            "shape": arena.get("shape"),
            "capacity": arena.get("capacity"),
        },
        "home_jersey": {
            "body": home.get("body"),
            "sleeve": home.get("sleeve"),
            "shoulder": home.get("shoulder"),
            "number_color": home.get("number_color"),
        },
        "rebranded": int(fr.get("current_version") or 1) > 1,
        "club_look": {
            "grade": look.get("grade"),
            "score": look.get("score"),
            "verdict": look.get("verdict"),
            "home_edge": look.get("home_edge"),
            "gate_mult": look.get("gate_mult"),
            "arena_name": look.get("arena_name"),
            "notes": look.get("notes") or [],
        } if look else None,
    }


def identity_payload(session: Any, tid: str) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    tid = str(tid)
    reconcile_captaincy(session)
    fr = lg["franchises"].get(tid) or {}
    summ = franchise_summary(session, tid)
    return {
        "team_id": tid, "is_user_team": tid == str(getattr(session, "user_team_id", "")),
        "identity": current_identity(session, tid), "current_version": fr.get("current_version"),
        "versions": [{k: v for k, v in ver.items() if k != "request_id"} for ver in fr.get("identity_versions") or []],
        "original_identity": fr.get("original_identity"), "first_season_in_save": fr.get("first_season_in_save"),
        "captains": current_captains(session, tid), "philosophy": philosophy_report(session, tid),
        "summary": {k: summ[k] for k in ("championships", "finals", "playoff_appearances", "playoff_seasons_known", "longest_playoff_streak",
                                         "current_playoff_drought", "best_season", "most_games", "top_homegrown", "longest_serving_active",
                                         "longest_captain", "recent_events", "coverage_note")},
        "eras": franchise_eras(session, tid)["eras"][-4:], "retired_numbers": lg["retired_numbers"].get(tid, {}),
        "rivals": _rival_names(session, tid),
        "club_look": (fr.get("club_look") if isinstance(fr.get("club_look"), dict) else None),
        "presets": list((lg["presets"].get(tid) or {}).values()),
        "options": {"crest_shapes": CREST_SHAPES, "crest_symbols": CREST_SYMBOLS, "stripes": JERSEY_STRIPES,
                    "number_fonts": NUMBER_FONTS, "crest_fonts": CREST_FONTS, "text_warps": TEXT_WARPS, "nameplates": NAMEPLATES, "collars": COLLARS,
                    "uniform_slots": ["home", "away", *OPTIONAL_UNIFORM_SLOTS], "arena_shapes": ARENA_SHAPES,
                    "arena_choices": {k: list(v) for k, v in _ARENA_CHOICES.items()}, "arena_cue_steps": ARENA_CUE_STEPS, "arena_plaza": ARENA_PLAZA,
                    "arena_roofs": ARENA_ROOFS, "arena_lights": ARENA_LIGHTS,
                    "patterns": JERSEY_PATTERNS, "shoulder_patches": SHOULDER_PATCHES,
                    "number_styles": NUMBER_STYLES, "textures": JERSEY_TEXTURES, "pattern_zones": PATTERN_ZONES},
    }


def _rival_names(session: Any, tid: str) -> List[Dict[str, Any]]:
    try:
        rows = rivalries(session, tid, limit=3).get("rivalries") or []
    except Exception:
        return []
    out = []
    for r in rows[:3]:
        teams = [str(t) for t in r.get("teams") or []]
        names = r.get("names") or []
        other = next((names[i] for i, t in enumerate(teams) if t != str(tid) and i < len(names)), None)
        if other:
            out.append({"name": other, "score": r.get("score")})
    return out


def save_preset(session: Any, tid: str, name: str, uniform: Dict[str, Any]) -> Dict[str, Any]:
    lg = ensure_legacy(session)
    probe = dict(current_identity(session, tid))
    probe["uniforms"] = {"home": uniform, "away": uniform, "alternate": None}
    clean, errs = validate_identity(probe)
    errs = [e for e in errs if e.startswith("uniforms")]
    if errs:
        return {"ok": False, "errors": errs}
    nm = re.sub(r"[^A-Za-z0-9 .'-]", "", str(name or "Preset"))[:28] or "Preset"
    book = lg["presets"].setdefault(str(tid), {})
    if len(book) >= 24 and nm not in book:
        return {"ok": False, "errors": ["preset limit is 24"]}
    book[nm] = {"name": nm, "uniform": clean["uniforms"]["home"], "at": _now_iso()}
    return {"ok": True, "presets": list(book.values())}


# ---------------------------------------------------------------------------
# Brand engine: what the look sells, and what the letters mean in the room.
#
# Every row brand_impact() lists is wired to something in the sim: a merch line in
# team revenue (league_operations.calculate_team_revenue), the weekly fan baseline
# (franchise_sim._decay_fan_heat_for_team), attendance, free-agent interest
# (contract_economy.player_destination_factors) or player morale (world.morale).

JERSEY_PATTERNS = ("none", "pinstripe", "chevron", "pixel", "diagonal", "gradient", "hoops", "checker", "dots", "camo",
                   "waves", "sash", "split", "stars")
SHOULDER_PATCHES = ("none", "crest", "pixel", "icon", "anniversary", "cup", "star")
NUMBER_STYLES = ("solid", "double", "drop", "split", "felt", "hollow")
JERSEY_TEXTURES = ("knit", "mesh", "satin", "sublimated")
_PATH_D = re.compile(r"^[MmLlHhVvCcSsQqTtAaZz0-9eE.,\s+-]{1,20000}$")


def _crest_nums(src: Dict[str, Any], spec) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, lo, hi, d in spec:
        try:
            out[k] = max(lo, min(hi, float(src.get(k, d))))
        except (TypeError, ValueError):
            out[k] = d
    return out


def _hex_or_none(v: Any) -> Optional[str]:
    return str(v).upper() if isinstance(v, str) and _HEX.match(v) else None


def _crest_finish(L: Dict[str, Any]) -> Dict[str, Any]:
    """Logo maker finishing: stretch/slant/flip, opacity, blend, gradient, extra outlines,
    shadow / glow / bevel / inner shadow, clip-to-below, cut-out and lock. Only set keys survive."""
    out: Dict[str, Any] = {}
    for k, lo, hi, d in (("sx", 0.3, 2.5, 1), ("sy", 0.3, 2.5, 1), ("skew", -45, 45, 0), ("opacity", 0.05, 1, 1)):
        if L.get(k) is not None:
            out.update(_crest_nums(L, ((k, lo, hi, d),)))
    for k in ("flip_x", "flip_y", "clip", "cut", "locked"):
        if L.get(k):
            out[k] = True
    if out.get("clip") and out.get("cut"):
        out.pop("clip")
    if L.get("blend") in CREST_BLENDS and L.get("blend") != "normal":
        out["blend"] = L["blend"]
    g = L.get("grad")
    if isinstance(g, dict) and _hex_or_none(g.get("to")):
        gg: Dict[str, Any] = {"type": "radial" if g.get("type") == "radial" else "linear", "to": _hex_or_none(g.get("to"))}
        gg.update(_crest_nums(g, (("angle", -180, 180, 90), ("cy", 0, 100, 40), ("mid", 0.05, 0.95, 0.5))))
        if _hex_or_none(g.get("via")):
            gg["via"] = _hex_or_none(g.get("via"))
        out["grad"] = gg
    outs = []
    for o in (L.get("outlines") if isinstance(L.get("outlines"), list) else [])[:3]:
        if isinstance(o, dict) and _hex_or_none(o.get("color")):
            outs.append({"color": _hex_or_none(o.get("color")), **_crest_nums(o, (("width", 1, 12, 3),))})
    if outs:
        out["outlines"] = outs
    fx_in = L.get("fx") if isinstance(L.get("fx"), dict) else {}
    fx: Dict[str, Any] = {}
    sh = fx_in.get("shadow")
    if isinstance(sh, dict) and _hex_or_none(sh.get("color")):
        fx["shadow"] = {"color": _hex_or_none(sh.get("color")), **_crest_nums(sh, (("dx", -12, 12, 3), ("dy", -12, 12, 4), ("blur", 0, 10, 2), ("opacity", 0, 1, 0.55)))}
    gl = fx_in.get("glow")
    if isinstance(gl, dict) and _hex_or_none(gl.get("color")):
        fx["glow"] = {"color": _hex_or_none(gl.get("color")), **_crest_nums(gl, (("size", 1, 14, 5),))}
    if fx_in.get("bevel"):
        fx.update(_crest_nums(fx_in, (("bevel", 1, 8, 3),)))
    inn = fx_in.get("inner")
    if isinstance(inn, dict) and _hex_or_none(inn.get("color")):
        fx["inner"] = {"color": _hex_or_none(inn.get("color")), **_crest_nums(inn, (("dx", -12, 12, 2), ("dy", -12, 12, 3), ("blur", 0.5, 8, 3), ("opacity", 0, 1, 0.55)))}
    if fx:
        out["fx"] = fx
    return out


def clean_icon(raw: Any) -> Optional[Dict[str, Any]]:
    """An icon from the logo maker's library (Iconify path data): only path commands survive."""
    if not isinstance(raw, dict):
        return None
    paths = [str(x) for x in (raw.get("paths") or []) if isinstance(x, str)][:24]
    paths = [x.strip() for x in paths if _PATH_D.match(x.strip())]
    if not paths or sum(len(x) for x in paths) > 30000:
        return None
    vb = raw.get("vb") if isinstance(raw.get("vb"), list) else [0, 0, 24, 24]
    try:
        vb = [float(v) for v in vb[:4]]
    except (TypeError, ValueError):
        vb = [0.0, 0.0, 24.0, 24.0]
    if len(vb) != 4 or vb[2] <= 0 or vb[3] <= 0:
        vb = [0.0, 0.0, 24.0, 24.0]
    return {"icon": re.sub(r"[^a-z0-9:-]", "", str(raw.get("icon") or "").lower())[:64], "vb": vb, "paths": paths}
_SPECIAL_SLOTS = ("heritage_classic", "winter_classic", "stadium_series")
_MERCH_BASE_M = {"large": 14.0, "medium": 10.0, "small": 7.0}
# What an average club's captain, kids and specials already sell (star jerseys are
# shown but left out: stars already pay through the superstar revenue line). Revenue moves by
# the difference, so a plain look in a plain market is a wash, not a free $10M.
_BRAND_NEUTRAL_EXTRAS_M = 4.0
_BRAND_NEUTRAL_SCORE = 65.0


def _uni(ident: Dict[str, Any], slot: str) -> Optional[Dict[str, Any]]:
    u = ((ident or {}).get("uniforms") or {}).get(slot)
    return u if isinstance(u, dict) else None


def _pixel_count(u: Dict[str, Any]) -> int:
    px = str(u.get("patch_pixels") or "")
    return sum(1 for ch in px if ch in "1234")


def uniform_creativity(ident: Dict[str, Any]) -> Dict[str, Any]:
    """Creative elements fans notice and buy. 0-100; a plain template kit is about 50."""
    ident = ident or {}
    state = {"pts": 40.0}
    hits: List[Dict[str, Any]] = []

    def hit(key: str, label: str, p: float) -> None:
        state["pts"] += p
        hits.append({"key": key, "label": label, "pts": round(p, 1)})

    home, away, alt = _uni(ident, "home"), _uni(ident, "away"), _uni(ident, "alternate")
    unis = [u for u in (home, away, alt, *(_uni(ident, s) for s in _SPECIAL_SLOTS)) if u]
    if home and away:
        if str(home.get("body")).upper() == str(away.get("body")).upper():
            hit("copy_paste", "Home and away share a body colour", -8)
        elif all(home.get(k) == away.get(k) for k in ("stripe", "collar", "number_font", "nameplate", "pattern")):
            hit("mirror", "Away kit is a colour swap of the home", 2)
        else:
            hit("distinct", "Home and away each have their own details", 6)
    stripes = {str(u.get("stripe") or "none") for u in unis}
    if stripes & {"heritage", "triple"}:
        hit("stripes", "Signature hem stripes", 5)
    elif stripes - {"none"}:
        hit("stripes", "Striped hem", 2)
    else:
        hit("stripes", "No stripes at all", -3)
    if any(str(u.get("collar")) in ("lace", "laced-v") or u.get("laces") for u in unis):
        hit("laces", "Laced collar", 3)
    if any(u.get("vintage") for u in unis):
        hit("vintage", "Vintage wash", 4)
    if any(str(u.get("front_text") or "").strip() for u in unis):
        hit("wordmark", "Front wordmark", 4)
    if any(str(u.get("shoulder") or "").upper() not in ("", str(u.get("body") or "").upper()) for u in unis):
        hit("yoke", "Contrast shoulder yoke", 3)
    pats = {str(u.get("pattern") or "none") for u in unis} - {"none"}
    if pats:
        hit("pattern", "Body pattern: " + ", ".join(sorted(pats)), 4 if len(pats) == 1 else 5)
    pixel_art = max([_pixel_count(u) for u in unis if str(u.get("shoulder_patch")) == "pixel"] or [0])
    if pixel_art >= 10:
        hit("pixel_patch", "Hand-drawn pixel shoulder patch", 5)
    elif any(str(u.get("shoulder_patch") or "none") not in ("none", "pixel") for u in unis):
        hit("patch", "Shoulder patch", 3)
    if any(str(u.get("nameplate")) == "vertical-arch" for u in unis):
        hit("nameplate", "Vertical-arch nameplate", 2)
    if any(u.get("captain_letter") for u in unis):
        hit("letters", "Captain letters stitched on", 2)
    if any(str(u.get("shoulder_patch")) == "icon" and u.get("patch_icon") for u in unis):
        hit("emblem", "Custom shoulder emblem", 4)
    if any(str(u.get("number_style") or "solid") != "solid" for u in unis):
        hit("numbers", "Signature number treatment", 2)
    if any(u.get("chest_band") for u in unis):
        hit("chest_band", "Chest band", 3)
    if any(u.get("elbow_stripes") for u in unis):
        hit("elbows", "Elbow stripes", 2)
    if any(u.get("yoke_sleeves") for u in unis):
        hit("yoke_sleeves", "Yoke carried onto the sleeves", 2)
    n_groups = sum(len(u.get("stripe_groups") or []) for u in unis)
    if n_groups:
        hit("custom_stripes", "Custom stripe construction", 5 if n_groups >= 3 else 3)
    n_art = sum(len(u.get("art") or []) for u in unis)
    if n_art:
        hit("artwork", f"{n_art} piece{'s' if n_art > 1 else ''} of placed artwork", min(8.0, 2.0 * n_art))
    if any(a.get("kind") == "text" for u in unis for a in (u.get("art") or [])):
        hit("lettering", "Custom lettering", 3)
    if any(u.get("sleeve_link") is False or any(str(g.get("zone")) in ("sleeve_l", "sleeve_r", "front", "back") for g in (u.get("stripe_groups") or []))
           or any(str(a.get("side")).startswith("sleeve") for a in (u.get("art") or [])) for u in unis):
        hit("asymmetric", "Asymmetric details", 3)
    if any(u.get("side_panels") or u.get("cuff_color") or u.get("hem_color") for u in unis):
        hit("zones", "Contrast cuffs, hem or side panels", 2)
    if any(u.get("piping") or str(u.get("yoke_shape") or "square") != "square" or str(u.get("elbow_patch") or "none") != "none"
           or str(u.get("hem_shape") or "straight") != "straight" or u.get("back_body") for u in unis):
        hit("construction", "Tailored construction (yoke, piping, elbows, hem)", 3)
    if any(u.get("crest_outline_color") or str(u.get("crest_finish") or "printed") != "printed" or u.get("number_stitch")
           or str(u.get("number_finish") or "matte") == "metallic" for u in unis):
        hit("finish", "Premium application (twill, stitching, metallic)", 3)
    if any(u.get("collar_inscription") for u in unis):
        hit("hidden_detail", "Hidden collar inscription", 1)
    if any(u.get("kit_name") for u in unis):
        hit("kit_name", "Named uniform", 1)
    if any(str(u.get("texture") or "knit") != "knit" for u in unis):
        hit("texture", "Fabric: " + ", ".join(sorted({str(u.get("texture")) for u in unis} - {"knit", "None"})), 2)
    if alt:
        hit("alternate", "Third jersey in the rotation", 6)
    specials = [s for s in _SPECIAL_SLOTS if _uni(ident, s)]
    if specials:
        hit("specials", f"{len(specials)} special-event kit" + ("s" if len(specials) > 1 else ""), 3.0 * len(specials))
    if ident.get("use_custom_crest"):
        hit("crest", "Original crest", 6)
    layers = (ident.get("crest") or {}).get("layers") or []
    if 4 <= len(layers) <= 9:
        hit("crest_craft", "Crest has real craft (4-9 layers)", 3)
    if any(isinstance(L, dict) and L.get("kind") == "icon" for L in layers):
        hit("crest_icon", "Custom emblem in the crest", 4)
    if any(isinstance(L, dict) and L.get("kind") == "arc" for L in layers):
        hit("ring_text", "Ring lettering on the crest", 3)
    colors = {str(v).upper() for v in ((ident.get("colors") or {}).values()) if v}
    if 3 <= len(colors) <= 4:
        hit("palette", "Disciplined colour palette", 3)
    elif len(colors) >= 6:
        hit("palette", "Too many brand colours", -3)
    return {"score": int(round(max(10.0, min(99.0, state["pts"])))), "elements": hits}


def brand_rating(ident: Dict[str, Any]) -> Dict[str, Any]:
    """Fan design read (score_design) blended with the creative elements."""
    slots = ["home", "away"] + [s for s in ("alternate", *_SPECIAL_SLOTS) if _uni(ident, s)]
    design = score_design(ident or {}, slots)
    crea = uniform_creativity(ident or {})
    score = int(round(0.55 * design["score"] + 0.45 * crea["score"]))
    grade = "A" if score >= 82 else "B" if score >= 70 else "C" if score >= 56 else "D"
    return {"score": score, "grade": grade, "design": design, "creativity": crea}


def _look_age(fr: Dict[str, Any], sy: int) -> Tuple[Optional[int], int]:
    """Seasons since the look last changed, and how many look changes in the last three seasons."""
    looks = [v for v in (fr.get("identity_versions") or [])[1:]
             if set(v.get("changed") or []) & {"uniforms", "crest", "colors", "use_custom_crest"}]
    if not looks:
        return None, 0
    last = int(looks[-1].get("effective_season") or sy or 0)
    recent = sum(1 for v in looks if sy - int(v.get("effective_season") or sy or 0) <= 2)
    return max(0, sy - last), recent


def _fan_now(team: Any) -> float:
    try:
        v = float(getattr(team, "_fan_confidence", 55.0) or 55.0)
    except (TypeError, ValueError):
        v = 55.0
    return v * 100.0 if v <= 1.5 else v


def _brand_wire(session: Any, title: str, text: str, tid: str) -> None:
    try:
        wire = list(getattr(session, "storyline_wire", None) or [])
        wire.append({"type": "identity", "headline": title, "body": text, "team_id": str(tid),
                     "calendar_iso": _today_iso(session), "day": int(getattr(session, "calendar_cursor", 0) or 0)})
        session.storyline_wire = wire[-300:]
    except Exception:
        log.debug("brand wire skipped", exc_info=True)


def _player_country(p: Any) -> str:
    ident = getattr(p, "identity", None)
    return str(getattr(ident, "birth_country", "") or getattr(p, "birth_country", "") or "").upper()


def jersey_sales(session: Any, tid: str, ident: Optional[Dict[str, Any]] = None, *, use_cache: bool = True) -> Dict[str, Any]:
    """The club's jersey and merch book for the season, line by line.

    ``ident`` previews a draft look (Studio); otherwise the live identity is used.
    ``revenue_delta_m`` is what the look, the letters and the stories add to (or take
    from) team revenue beyond the merch an average club already books.
    """
    tid = str(tid)
    lg = ensure_legacy(session)
    fr = lg["franchises"].get(tid) or {}
    preview = ident is not None
    cache_key = (int(getattr(session, "calendar_cursor", 0) or 0), fr.get("current_version"),
                 str(getattr(session, "phase", "") or ""))
    cache = getattr(session, "_brand_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            session._brand_cache = cache
        except Exception:
            pass
    if use_cache and not preview:
        hitc = cache.get(tid)
        if isinstance(hitc, dict) and hitc.get("_key") == cache_key:
            return hitc
    ident = ident if preview else current_identity(session, tid)
    team = _team(session, tid)
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    from services.league_operations import (  # noqa: WPS433
        _cap_index, _player_display_name, _team_market_tier, _team_player_ovr, _team_win_pct,
    )

    ci = float(_cap_index(session) or 1.0)
    tier = _team_market_tier(team)[0] if team is not None else "medium"
    tier = tier if tier in _MERCH_BASE_M else "medium"
    core = _MERCH_BASE_M[tier] * ci
    rating = brand_rating(ident)
    bscore = rating["score"]
    win = float(_team_win_pct(session, tid) or 0.5) if team is not None else 0.5
    fan = _fan_now(team)
    lines: List[Dict[str, Any]] = []

    def line(key: str, area: str, label: str, m: float, note: str = "") -> None:
        lines.append({"key": key, "area": area, "label": label, "m": round(float(m), 2), "note": note})

    line("market_base", "Merch", f"{tier.title()}-market merch base", core, "what an average club sells here")
    line("design_grade", "Merch", f"Look grade {rating['grade']} ({bscore}/100)", core * (0.006 * (bscore - _BRAND_NEUTRAL_SCORE)),
         "design read blended with creative elements")
    age, recent = (0, 1) if preview else _look_age(fr, sy)
    fresh = {0: 0.22, 1: 0.10, 2: 0.04}.get(age if age is not None else 9, 0.0)
    if fresh:
        line("freshness", "Merch", "New-look launch" if age == 0 else f"New look, season {age + 1}", core * fresh, "fans buy the new sweater")
    if recent >= 3:
        line("fatigue", "Merch", "Rebrand fatigue", -0.8 * (recent - 2) * ci, f"{recent} look changes in three seasons")
    line("winning", "Merch", "On-ice form", core * (win - 0.5) * 0.4, f"{win:.3f} points pace")
    line("fan_mood", "Merch", "Fan mood", core * (fan - 55.0) / 100.0 * 0.27, f"fan confidence {fan:.0f}")
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase in ("playoffs", "postseason") and team is not None:
        try:
            from services.league_operations import _playoff_revenue_bonus  # noqa: WPS433
            if float(_playoff_revenue_bonus(session, tid) or 0) > 0:
                line("playoff_run", "Merch", "Playoff run jerseys", core * 0.12)
        except Exception:
            pass
    titles = [int(k) for k, s in (lg.get("seasons") or {}).items() if isinstance(s, dict) and str(s.get("champion_id") or "") == tid and str(k).isdigit()]
    if any(t >= sy - 1 for t in titles):
        line("champions", "Merch", "Defending champions", core * 0.15, "banner and parade merch")
    if titles:
        line("banners", "Merch", f"{len(titles)} title banner" + ("s" if len(titles) > 1 else "") + " in this save",
             min(1.5, 0.35 * len(titles)) * ci)
    if _uni(ident, "alternate"):
        line("alternate_kit", "Merch", "Third jersey release", 1.1 * ci)
    for s in _SPECIAL_SLOTS:
        if _uni(ident, s):
            line(s, "Merch", s.replace("_", " ").title() + " edition", 0.6 * ci, "limited drop")
    unis = [u for u in (_uni(ident, s) for s in ("home", "away", "alternate", *_SPECIAL_SLOTS)) if u]
    if any(u.get("vintage") for u in unis):
        line("vintage", "Merch", "Throwback detailing", 0.3 * ci)
    if ident.get("use_custom_crest"):
        line("custom_crest", "Merch", "Original crest on caps and hoodies", 0.4 * ci)
    if 4 <= len((ident.get("crest") or {}).get("layers") or []) <= 9:
        line("crest_craft", "Merch", "Crest craft", 0.2 * ci)
    if any(str(u.get("front_text") or "").strip() for u in unis):
        line("wordmark", "Merch", "Wordmark tees", 0.25 * ci)
    if any(str(u.get("collar")) in ("lace", "laced-v") or u.get("laces") for u in unis):
        line("laces", "Merch", "Laced-collar retro run", 0.15 * ci)
    if any(str(u.get("pattern") or "none") != "none" for u in unis):
        line("pattern", "Merch", "Patterned body", 0.35 * ci)
    det = (0.2 if any(u.get("chest_band") for u in unis) else 0.0) + (0.1 if any(u.get("elbow_stripes") for u in unis) else 0.0) \
        + (0.15 if any(str(u.get("number_style") or "solid") != "solid" for u in unis) else 0.0) \
        + (0.15 if any(str(u.get("texture") or "knit") != "knit" for u in unis) else 0.0) \
        + (0.1 if any(u.get("yoke_sleeves") for u in unis) else 0.0)
    if det:
        line("custom_details", "Merch", "Custom detailing", det * ci, "bands, elbows, numbers, fabric")
    n_art = sum(len(u.get("art") or []) for u in unis)
    if n_art:
        line("artwork", "Merch", "Placed artwork and lettering", min(0.6, 0.1 * n_art) * ci, "stars, marks, wordmarks")
    if any(u.get("stripe_groups") for u in unis):
        line("custom_stripes", "Merch", "Custom stripe set", 0.2 * ci)
    crest_layers = (ident.get("crest") or {}).get("layers") or []
    if ident.get("use_custom_crest") and any(isinstance(L, dict) and L.get("kind") in ("icon", "arc") for L in crest_layers):
        line("custom_emblem", "Merch", "Custom emblem caps and pins", 0.35 * ci)
    if any(str(u.get("shoulder_patch")) == "icon" and u.get("patch_icon") for u in unis):
        line("emblem_patch", "Merch", "Shoulder emblem", 0.2 * ci)
    if any(str(u.get("shoulder_patch")) == "pixel" and _pixel_count(u) >= 10 for u in unis):
        line("pixel_patch", "Merch", "Pixel patch pins and stickers", 0.3 * ci)
    elif any(str(u.get("shoulder_patch") or "none") not in ("none", "pixel") for u in unis):
        line("patch", "Merch", "Shoulder patch", 0.15 * ci)
    crea_keys = {h["key"] for h in rating["creativity"]["elements"]}
    if "copy_paste" in crea_keys:
        line("copy_paste", "Merch", "Copy-paste away kit", -0.6 * ci, "nobody buys both")
    if not any(u.get("captain_letter") for u in unis):
        line("no_letters", "Merch", "No captain letters on the sweater", -0.2 * ci)
    ceremony_today = any(c.get("team_id") == tid and c.get("iso") == _today_iso(session) for c in lg.get("ceremonies", []))
    if ceremony_today:
        line("ceremony", "Merch", "Commemorative home game", 2.5 * ci)
    retired = lg.get("retired_numbers", {}).get(tid) or {}
    if retired:
        line("retired_numbers", "Merch", f"{len(retired)} retired number" + ("s" if len(retired) > 1 else "") + ": throwback replicas",
             min(1.2, 0.2 * len(retired)) * ci)
    abbr = str(ident.get("abbreviation") or getattr(team, "abbreviation", "") or "").upper()
    if abbr in ORIGINAL_SIX and str(ident.get("name") or "") == str((fr.get("original_identity") or {}).get("name") or ""):
        line("original_six", "Merch", "Original Six heritage", 0.8 * ci)
    for r in (fr.get("relocations") or [])[-1:]:
        try:
            if sy - int(r.get("season") or r.get("effective_season") or 0) <= 1:
                line("new_market", "Merch", "New market novelty", 1.5 * ci)
        except (TypeError, ValueError):
            pass
    arena = ident.get("arena") or {}
    if arena.get("customized") and str(arena.get("name") or "").strip():
        line("arena_name", "Merch", "Arena naming partner merch", 0.4 * ci)
    if arena.get("lights") == "show":
        line("light_show", "Merch", "Light-show nights", 0.2 * ci)

    # People: who the fans buy.
    caps = current_captains(session, tid)
    cap_id = str((caps.get("captain") or {}).get("player_id") or "")
    alt_ids = {str(a.get("player_id")) for a in caps.get("alternates") or []}
    country = "CANADA" if tid and team is not None and _team_is_canadian_brand(team) else "USA"
    sellers: List[Tuple[float, Any, float]] = []
    star_m = rookie_m = home_m = local_m = 0.0
    cap_p = None
    for p in list(getattr(team, "roster", None) or []) if team is not None else []:
        if getattr(p, "retired", False):
            continue
        ovr = float(_team_player_ovr(p) or 0)
        ag = int(getattr(getattr(p, "identity", None), "age", 0) or getattr(p, "age", 0) or 0)
        pid = _pid(p)
        pr = lg["players"].get(pid) or {}
        homegrown = str((pr.get("draft") or {}).get("team_id") or "") == tid
        local = _player_country(p) in (country, "CAN" if country == "CANADA" else "US")
        s = max(0.0, ovr - 70.0) ** 1.6
        if pid == cap_id:
            s += 18
            cap_p = p
        elif pid in alt_ids:
            s += 6
        if ag and ag <= 23 and ovr >= 75:
            s += 8
            rookie_m += 0.4
        if homegrown and ovr >= 78:
            s += 6
            home_m += 0.5
        if local and ovr >= 80:
            s += 5
            local_m += 0.3
        if ovr >= 85:
            star_m += (ovr - 84.0) * 0.15
        if s > 0:
            sellers.append((s, p, ovr))
    if star_m:
        line("star_jerseys", "People", "Star jerseys", min(3.0, star_m) * ci)
    if rookie_m:
        line("young_guns", "People", "Young guns", min(1.2, rookie_m) * ci)
    if home_m:
        line("homegrown", "People", "Homegrown stars", min(1.5, home_m) * ci, "drafted here")
    if local_m:
        line("local_heroes", "People", "Local heroes", min(1.0, local_m) * ci, "born in the country")
    lead = None
    if cap_p is not None:
        lead = _leadership_score(leadership_evidence(cap_p, tid, lg))
        cm = 0.35 + max(0.0, float(_team_player_ovr(cap_p) or 0) - 75.0) * 0.06 + (0.3 if (lead or 0) >= 75 else 0.0)
        if not any(u.get("captain_letter") for u in unis):
            cm *= 0.5
        line("captain_jersey", "People", f"The C sells: {_pname(cap_p)}", min(2.0, cm) * ci)
    elif team is not None:
        line("no_captain", "People", "No captain to put on a poster", -0.3 * ci)

    total = sum(l["m"] for l in lines)
    extras = sum(l["m"] for l in lines if l["key"] not in ("market_base", "star_jerseys"))
    delta = max(-7.0 * ci, min(14.0 * ci, extras - _BRAND_NEUTRAL_EXTRAS_M * ci))
    sellers.sort(key=lambda x: -x[0])
    tot_s = sum(x[0] for x in sellers) or 1.0
    from services.sweater_numbers import shown_number

    top = [{"player_id": _pid(p), "name": _player_display_name(p), "share": round(s / tot_s, 3),
            "units_k": int(round(total * 1000 / 95.0 * s / tot_s * 0.55)),
            "letter": "C" if _pid(p) == cap_id else "A" if _pid(p) in alt_ids else None,
            "number": shown_number(p) or getattr(p, "number", None)}
           for s, p, _o in sellers[:6]]
    out = {
        "team_id": tid, "preview": preview, "total_m": round(total, 1), "revenue_delta_m": round(delta, 2),
        "lines": lines, "rating": rating, "top_sellers": top, "market_tier": tier,
        "fan_lift": round(max(-1.5, min(2.5, (bscore - _BRAND_NEUTRAL_SCORE) / 10.0)) - (1.5 * (recent - 2) if recent >= 3 else 0.0), 2),
        "attendance_bump": round(max(-0.02, min(0.02, (bscore - _BRAND_NEUTRAL_SCORE) * 0.0006)) + (.03 if ceremony_today else 0), 4),
        "fa_pts": round(max(-1.5, min(3.0, (bscore - _BRAND_NEUTRAL_SCORE) / 8.0)), 2),
        "tradition_pts": round(min(3.0, 1.0 * len(titles) + 0.3 * len(retired)), 2),
        "captain_leadership": lead, "look_age": age, "look_changes_recent": recent,
    }
    if not preview:
        out["_key"] = cache_key
        cache[tid] = out
    return out


def _team_is_canadian_brand(team: Any) -> bool:
    try:
        from services.contract_economy import _team_is_canadian  # noqa: WPS433
        return bool(_team_is_canadian(team))
    except Exception:
        return False


def _room_buffer(lead: Optional[float], alt_leads: List[float]) -> float:
    if lead is None:
        return 0.0
    # Captains are already the best leaders on their clubs (scores in the 80s-90s), so the
    # spread that matters is 70-94: a solid C takes ~12% off a loss, a great one ~24%.
    b = max(0.0, min(0.24, (float(lead) - 70.0) / 100.0))
    b += 0.02 * sum(1 for a in alt_leads if a >= 70)
    return round(min(0.28, b), 3)


def apply_brand_week(session: Any, calendar_idx: Optional[int] = None) -> None:
    """Weekly: stamp brand effects on every club and run the captaincy room effects.

    - _brand_fx on the team (fan baseline, attendance, free-agent pull)
    - _room_leader_buffer on each player: a respected captain takes the sting out of losses
    - pride: the C, the As and the top-selling jersey get a small weekly morale lift
    - a leaderless room (the user's club with no captain, in season) drifts down
    """
    lg = ensure_legacy(session)
    idx = int(calendar_idx if calendar_idx is not None else getattr(session, "calendar_cursor", 0) or 0)
    week = idx // 7
    if lg.get("_brand_week") == week:
        return
    lg["_brand_week"] = week
    try:
        from app.sim_engine.world import morale as wm  # noqa: WPS433
    except Exception:
        wm = None
    uid = str(getattr(session, "user_team_id", "") or "")
    in_season = idx <= int(getattr(session, "nhl_regular_season_last_index", 192) or 192)
    # Close tenures of captains who were traded or released this week (the room and the
    # fans react in reconcile_captaincy) and let CPU clubs name a replacement. CPU clubs
    # used to get their first C only at the first rollover. The user's club is never auto-named.
    lg["_cpu_caps_seeded"] = True
    try:
        reconcile_captaincy(session, appoint_cpu=True)
    except Exception:
        log.debug("weekly captaincy reconcile skipped", exc_info=True)
    # Weekly is the refresh point: rosters and letters move between weeks.
    try:
        session._brand_cache = {}
    except Exception:
        pass
    for team in _teams(session):
        tid = _tid(team)
        try:
            js = jersey_sales(session, tid)
        except Exception:
            log.debug("brand week skipped for %s", tid, exc_info=True)
            continue
        caps = current_captains(session, tid)
        roster = {_pid(p): p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)}
        cap_id = str((caps.get("captain") or {}).get("player_id") or "")
        alt_ids = [str(a.get("player_id")) for a in caps.get("alternates") or [] if str(a.get("player_id")) in roster]
        lead = js.get("captain_leadership") if cap_id in roster else None
        alt_leads = [x for x in (_leadership_score(leadership_evidence(roster[a], tid, lg)) for a in alt_ids) if x is not None]
        buf = _room_buffer(lead, alt_leads)
        fx = {k: js.get(k) for k in ("fan_lift", "attendance_bump", "fa_pts", "tradition_pts")}
        try:
            arx = arena_report(session, tid, current_identity(session, tid))["fx"]
            fx["fan_lift"] = round(float(fx.get("fan_lift") or 0) + arx["fan_lift"], 2)
            fx["attendance_bump"] = round(float(fx.get("attendance_bump") or 0) + arx["attendance"], 4)
            fx["tradition_pts"] = round(float(fx.get("tradition_pts") or 0) + arx["tradition"], 2)
            fx["arena"] = arx
        except Exception:
            log.debug("arena fx skipped for %s", tid, exc_info=True)
        fx["legacy_chasers"] = {x["player_id"] for x in lg.get("chase", {}).get("watch", []) if x["team_id"] == tid and x["label"] == "club season record"}
        fx.update({"brand_score": js["rating"]["score"], "room_buffer": buf, "captain_open": cap_id not in roster,
                   # A respected C is worth a sliver on the scoresheet every night (engine reads it).
                   "captain_edge": round(buf * 0.18, 3), "captain_lead": lead,
                   "strong_leaders": bool(lead is not None and lead >= 86 and len(alt_leads) >= 1),
                   "leaderless": bool(tid == uid and cap_id not in roster and in_season), "week": week})
        try:
            setattr(team, "_brand_fx", fx)
        except Exception:
            pass
        top_id = str((js.get("top_sellers") or [{}])[0].get("player_id") or "") if js.get("top_sellers") else ""
        lifted = mentored = 0
        for pid, p in roster.items():
            try:
                setattr(p, "_room_leader_buffer", buf)
            except Exception:
                pass
            if wm is None:
                continue
            try:
                m = float(wm.get_morale_100(p))
                d = 0.0
                if pid == cap_id:
                    d += 0.4
                elif pid in alt_ids:
                    d += 0.2
                if pid == top_id:
                    d += 0.3
                if fx["leaderless"] and m > 35:
                    d -= 0.6
                # The C pulls struggling teammates back up; a great one mentors the kids.
                if lead is not None and lead >= 80 and pid != cap_id and m < 40:
                    d += 0.5
                    lifted += 1
                if lead is not None and lead >= 85 and pid != cap_id:
                    ag = int(getattr(getattr(p, "identity", None), "age", 0) or getattr(p, "age", 0) or 0)
                    if ag and ag <= 22:
                        d += 0.2
                        mentored += 1
                if d > 0 and m >= 85:
                    d = 0.0
                if d:
                    wm.push_to_psych(p, m + d)
            except Exception:
                continue
        fx["lifted"], fx["mentored"] = lifted, mentored


def captaincy_change_effects(session: Any, tid: str, ended: List[Tuple[str, str]], started: List[Tuple[str, str]], source: str) -> List[str]:
    """Morale, fans and the wire react to a GM's captaincy call. Returns the notes."""
    if source != "user":
        return []
    team = _team(session, tid)
    roster = {_pid(p): p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)}
    lg = ensure_legacy(session)
    notes: List[str] = []
    fan_delta = 0.0
    try:
        from app.sim_engine.world import morale as wm  # noqa: WPS433
    except Exception:
        wm = None

    def bump(p: Any, d: float) -> None:
        if wm is not None and p is not None:
            try:
                wm.push_to_psych(p, float(wm.get_morale_100(p)) + d)
            except Exception:
                pass

    started_ids = {pid for pid, _r in started}
    for pid, role in ended:
        p = roster.get(pid)
        if p is None or pid in started_ids:
            continue
        if role == "C":
            bump(p, -10.0)
            ev = leadership_evidence(p, tid, lg)
            try:
                from services.league_operations import _team_player_ovr  # noqa: WPS433
                povr = float(_team_player_ovr(p) or 0)
            except Exception:
                povr = 0.0
            popular = povr >= 85 or ev.get("Seasons with club (in save)", 0) >= 3
            if popular:
                fan_delta -= 3.0
            notes.append(f"{_pname(p)} stripped of the C (morale -10{', fans -3' if popular else ''})")
            _brand_wire(session, f"{_pname(p)} loses the captaincy", "The GM took the C. The room noticed." + (" So did the fans." if popular else ""), tid)
        else:
            bump(p, -4.0)
            notes.append(f"{_pname(p)} loses his A (morale -4)")
    for pid, role in started:
        p = roster.get(pid)
        if p is None:
            continue
        if role == "C":
            bump(p, 6.0)
            pr = lg["players"].get(pid) or {}
            if str((pr.get("draft") or {}).get("team_id") or "") == str(tid):
                fan_delta += 1.5
                notes.append(f"{_pname(p)} named captain: a homegrown C (morale +6, fans +1.5)")
            else:
                notes.append(f"{_pname(p)} named captain (morale +6)")
            _brand_wire(session, f"{_pname(p)} named captain", "A new C is stitched on. Jersey orders spike at the team store.", tid)
        else:
            bump(p, 3.0)
            notes.append(f"{_pname(p)} gets an A (morale +3)")
    if fan_delta and team is not None:
        cur = float(getattr(team, "_fan_confidence", 55.0) or 55.0)
        team._fan_confidence = max(0.0, min(100.0, cur + fan_delta)) if cur > 1.5 else max(0.0, min(1.0, cur + fan_delta / 100.0))
    try:
        cache = getattr(session, "_brand_cache", None)
        if isinstance(cache, dict):
            cache.pop(str(tid), None)
    except Exception:
        pass
    return notes


_IMPACT_AREAS = ("Merch", "People", "Fans", "Gate", "Free agency", "Room")


def brand_impact(session: Any, tid: str) -> Dict[str, Any]:
    """Fifty ways the identity reaches the rest of the game, each with its live value."""
    tid = str(tid)
    js = jersey_sales(session, tid)
    team = _team(session, tid)
    fx = getattr(team, "_brand_fx", None) or {}
    look = getattr(team, "_club_look", None) or {}
    by = {l["key"]: l for l in js["lines"]}
    rows: List[Dict[str, Any]] = []

    def row(key: str, area: str, label: str, value: float, unit: str, how: str) -> None:
        rows.append({"key": key, "area": area, "label": label, "value": round(float(value or 0.0), 2), "unit": unit,
                     "active": abs(float(value or 0.0)) >= 0.005, "how": how})

    merch_keys = (
        ("market_base", "Market merch base"), ("design_grade", "Look grade"), ("freshness", "New-look launch"),
        ("fatigue", "Rebrand fatigue"), ("winning", "On-ice form"), ("fan_mood", "Fan mood"),
        ("playoff_run", "Playoff run jerseys"), ("champions", "Defending champions"), ("banners", "Title banners"),
        ("alternate_kit", "Third jersey"), ("heritage_classic", "Heritage Classic edition"),
        ("winter_classic", "Winter Classic edition"), ("stadium_series", "Stadium Series edition"),
        ("vintage", "Throwback detailing"), ("custom_crest", "Original crest"), ("crest_craft", "Crest craft"),
        ("wordmark", "Front wordmark"), ("laces", "Laced collar"), ("pattern", "Body pattern"),
        ("pixel_patch", "Pixel shoulder patch"), ("patch", "Shoulder patch"), ("copy_paste", "Copy-paste away kit"),
        ("no_letters", "Captain letters"), ("retired_numbers", "Retired-number replicas"),
        ("original_six", "Original Six heritage"), ("new_market", "New market novelty"),
        ("arena_name", "Arena naming partner"), ("light_show", "Light-show nights"),
    )
    for key, label in merch_keys:
        row(key, "Merch", label, (by.get(key) or {}).get("m", 0.0), "$M", "jersey and merch revenue")
    for key, label in (("star_jerseys", "Star jerseys"), ("young_guns", "Young guns"), ("homegrown", "Homegrown stars"),
                       ("local_heroes", "Local heroes"), ("captain_jersey", "The C sells"), ("no_captain", "No captain")):
        row(key, "People", label, (by.get(key) or {}).get("m", 0.0), "$M", "jersey and merch revenue")
    row("revenue_delta", "Merch", "Net brand effect on team revenue", js["revenue_delta_m"], "$M", "added to League Operations revenue")
    row("fan_lift", "Fans", "Weekly fan baseline", js["fan_lift"], "pts", "fan confidence target")
    row("unveil_gate", "Gate", "Unveil buzz at the gate", (float(look.get("gate_mult") or 1.0) - 1.0) * 100.0, "%", "ticket revenue")
    row("attendance", "Gate", "Attendance pull", js["attendance_bump"] * 100.0, "%", "arena attendance")
    row("home_edge", "Gate", "Home-ice lift", float(look.get("home_edge") or 0.0), "goals", "home team scoring in the game engine")
    row("fa_brand", "Free agency", "Players want the sweater", js["fa_pts"], "pts", "free-agent interest")
    row("fa_tradition", "Free agency", "Winning tradition", js["tradition_pts"], "pts", "free-agent interest")
    row("fa_captain", "Free agency", "Captain re-signs at home", 5.0 if not fx.get("captain_open", True) else 0.0, "pts", "own-club talks with the C")
    row("fa_leaders", "Free agency", "Respected leadership group", 1.5 if fx.get("strong_leaders") else 0.0, "pts", "free-agent interest")
    row("fa_open_c", "Free agency", "The C is open", 2.0 if fx.get("captain_open") else 0.0, "pts", "veteran free agents 27+, 80+ OVR")
    fat = -(1.5 * (js["look_changes_recent"] - 2)) if js["look_changes_recent"] >= 3 else 0.0
    row("fan_fatigue", "Fans", "Rebrand fatigue (inside the fan baseline)", fat, "pts", "fan confidence target")
    row("unveil_fans", "Fans", "Unveil reaction", (float(look.get("score") or 60) - 60.0) / 6.0 if look else 0.0, "pts", "one-time fan swing when a look is unveiled")
    row("room_buffer", "Room", "Captain takes the sting out of losses", float(fx.get("room_buffer") or 0.0) * 100.0, "%", "per-loss morale hit")
    row("leaderless", "Room", "Leaderless room", -0.6 if fx.get("leaderless") else 0.0, "morale/wk", "every player, in season")
    row("captain_pride", "Room", "Wearing the C / A", 0.4 if not fx.get("captain_open", True) else 0.0, "morale/wk", "captain +0.4, alternates +0.2")
    row("jersey_pride", "Room", "Top-selling jersey pride", 0.3 if js.get("top_sellers") else 0.0, "morale/wk", "best-selling player")
    row("captain_edge", "On ice", "Captain's edge every game", float(fx.get("captain_edge") or 0.0), "goals", "team scoring in the game engine")
    row("captain_lift", "Room", "Struggling players the C pulled up", float(fx.get("lifted") or 0), "players", "+0.5 morale a week each (C leadership 80+)")
    row("mentorship", "Room", "Kids mentored by the C", float(fx.get("mentored") or 0), "players", "+0.2 morale a week, 22 and under (C leadership 85+)")
    areas = {a: round(sum(r["value"] for r in rows if r["area"] == a and r["unit"] == "$M" and r["key"] != "revenue_delta" and r["key"] != "market_base"), 2)
             for a in _IMPACT_AREAS}
    return {"team_id": tid, "rows": rows, "count": len(rows), "active": sum(1 for r in rows if r["active"]), "areas": areas}


def brand_payload(session: Any, tid: str) -> Dict[str, Any]:
    tid = str(tid)
    js = jersey_sales(session, tid)
    league = []
    for team in _teams(session):
        t = _tid(team)
        try:
            r = jersey_sales(session, t)
        except Exception:
            continue
        league.append({"team_id": t, "name": str((current_identity(session, t) or {}).get("name") or getattr(team, "name", t)),
                       "abbreviation": str(getattr(team, "abbreviation", "") or ""), "total_m": r["total_m"],
                       "grade": r["rating"]["grade"], "score": r["rating"]["score"]})
    league.sort(key=lambda r: -r["total_m"])
    rank = next((i + 1 for i, r in enumerate(league) if r["team_id"] == tid), None)
    clean = {k: v for k, v in js.items() if not k.startswith("_")}
    return {"brand": clean, "impact": brand_impact(session, tid), "league": league[:10], "rank": rank, "of": len(league),
            "captains": current_captains(session, tid), "arena": arena_report(session, tid, current_identity(session, tid))}


def brand_preview(session: Any, tid: str, proposed: Dict[str, Any]) -> Dict[str, Any]:
    clean, errs = validate_identity(proposed or {})
    if errs:
        clean = proposed or {}
    js = jersey_sales(session, str(tid), clean)
    live = jersey_sales(session, str(tid))
    ar = arena_report(session, str(tid), clean)
    live_ar = arena_report(session, str(tid), current_identity(session, str(tid)))
    ar["delta_vs_live_m"] = round(ar["revenue_delta_m"] - live_ar["revenue_delta_m"], 2)
    return {"brand": js, "live_total_m": live["total_m"], "delta_vs_live_m": round(js["total_m"] - live["total_m"], 2), "errors": errs[:3],
            "arena": ar}


def _captain_departure(session: Any, team: Any, tid: str, tenure: Dict[str, Any], uid: str) -> None:
    """The captain was traded or released: the room loses its voice and the fans notice."""
    mine = str(tid) == str(uid)
    try:
        from app.sim_engine.world import morale as wm  # noqa: WPS433
        hit = 3.0 if mine else 1.5
        for p in getattr(team, "roster", None) or []:
            if getattr(p, "retired", False):
                continue
            try:
                wm.push_to_psych(p, float(wm.get_morale_100(p)) - hit)
            except Exception:
                continue
    except Exception:
        log.debug("captain departure morale skipped", exc_info=True)
    try:
        delta = -4.0 if mine else -2.0
        cur = float(getattr(team, "_fan_confidence", 55.0) or 55.0)
        team._fan_confidence = max(0.0, min(100.0, cur + delta)) if cur > 1.5 else max(0.0, min(1.0, cur + delta / 100.0))
    except Exception:
        pass
    if mine:
        _brand_wire(session, f"{tenure.get('name') or 'The captain'} is gone, and the C with him",
                    "The room lost its captain (every player -3 morale) and the fans are upset (-4). Name a new captain under Franchise Identity > Captaincy.", tid)


# --------------------------------------------------------------------------- jersey construction
# Design Studio v3: click-to-edit zones, custom stripe groups and movable artwork.
STRIPE_ZONES = ("body", "front", "back", "body_sleeves", "sleeves", "sleeve_l", "sleeve_r")
ART_KINDS = ("text", "star", "icon", "pixel", "crest", "panel", "mark")
ART_SIDES = ("front", "back", "sleeve_l", "sleeve_r")
PATTERN_ZONES = ("body", "upper", "lower", "hem", "sleeves", "all")


def _hex_or(v: Any, default: str, allow_none: bool = False) -> str:
    s = str(v or "")
    if allow_none and s in ("", "none"):
        return s
    return s.upper() if _HEX.match(s) else default


def _num(v: Any, lo: float, hi: float, d: float) -> float:
    try:
        return round(max(lo, min(hi, float(v))), 3)
    except (TypeError, ValueError):
        return d


def _clean_construction(u: Dict[str, Any], cu: Dict[str, Any]) -> None:
    """Zones, stripe groups, artwork and placement controls. Unknown or bad values fall back."""
    cu["sleeve_link"] = bool(u.get("sleeve_link", True))
    cu["sleeve2"] = _hex_or(u.get("sleeve2"), cu.get("sleeve") or "#FFFFFF")
    cu["cuff_color"] = _hex_or(u.get("cuff_color"), "", allow_none=True) if u.get("cuff_color") not in (None, "none") else ""
    cu["hem_color"] = _hex_or(u.get("hem_color"), "", allow_none=True) if u.get("hem_color") not in (None, "none") else ""
    cu["side_panels"] = bool(u.get("side_panels", False))
    cu["side_panel_color"] = _hex_or(u.get("side_panel_color"), cu.get("stripe_color") or "#FFFFFF")
    cu["pattern_zone"] = u.get("pattern_zone") if u.get("pattern_zone") in PATTERN_ZONES else "body"
    cu["pattern_scale"] = _num(u.get("pattern_scale", 1.0), 0.4, 2.5, 1.0)
    cu["number_scale"] = _num(u.get("number_scale", 1.0), 0.5, 1.4, 1.0)
    cu["number_y"] = _num(u.get("number_y", 0.0), -60, 60, 0.0)
    cu["sleeve_number_scale"] = _num(u.get("sleeve_number_scale", 1.0), 0.5, 1.6, 1.0)
    cu["crest_hidden"] = bool(u.get("crest_hidden", False))
    _clean_pieces(u, cu)
    groups = []
    for g in (u.get("stripe_groups") or [])[:8]:
        if not isinstance(g, dict):
            continue
        bands = []
        for b in (g.get("bands") or [])[:6]:
            if not isinstance(b, dict):
                continue
            bands.append({"color": _hex_or(b.get("color"), cu.get("stripe_color") or "#FFFFFF"),
                          "width": _num(b.get("width", 8), 1, 60, 8), "gap": _num(b.get("gap", 0), 0, 40, 0)})
        if not bands:
            continue
        groups.append({"id": re.sub(r"[^A-Za-z0-9_-]", "", str(g.get("id") or f"g{len(groups)}"))[:24] or f"g{len(groups)}",
                       "zone": g.get("zone") if g.get("zone") in STRIPE_ZONES else "body",
                       "pos": _num(g.get("pos", 0.8), 0, 1, 0.8), "angle": _num(g.get("angle", 0), -45, 45, 0), "bands": bands,
                       "hidden": bool(g.get("hidden", False)), "locked": bool(g.get("locked", False))})
    cu["stripe_groups"] = groups
    art = []
    for a in (u.get("art") or [])[:24]:
        if not isinstance(a, dict) or a.get("kind") not in ART_KINDS:
            continue
        side = a.get("side") if a.get("side") in ART_SIDES else "front"
        on_sleeve = side.startswith("sleeve")
        it: Dict[str, Any] = {
            "id": re.sub(r"[^A-Za-z0-9_-]", "", str(a.get("id") or f"a{len(art)}"))[:24] or f"a{len(art)}",
            "kind": a["kind"], "side": side,
            "x": _num(a.get("x", 0 if on_sleeve else 200), -90 if on_sleeve else 40, 90 if on_sleeve else 360, 0 if on_sleeve else 200),
            "y": _num(a.get("y", -60 if on_sleeve else 200), -180 if on_sleeve else 10, 40 if on_sleeve else 430, -60 if on_sleeve else 200),
            "scale": _num(a.get("scale", 1), 0.2, 4, 1), "rotation": _num(a.get("rotation", 0), -180, 180, 0), "flip": bool(a.get("flip", False)),
            "fill": _hex_or(a.get("fill"), "#FFFFFF", allow_none=True) or "none",
            "stroke": _hex_or(a.get("stroke"), "none", allow_none=True) or "none",
            "stroke_width": _num(a.get("stroke_width", 2), 0, 10, 2),
            "mode": a.get("mode") if a.get("mode") in ("normal", "cutout", "backing") else "normal",
            "finish": "metallic" if a.get("finish") == "metallic" else "matte",
            "locked": bool(a.get("locked", False)), "hidden": bool(a.get("hidden", False)),
            "opacity": _num(a.get("opacity", 1), 0.1, 1, 1),
        }
        if it["mode"] == "backing":
            it["backing_color"] = _hex_or(a.get("backing_color"), "#F3E9D2")
            it["backing_shape"] = "rect" if a.get("backing_shape") == "rect" else "circle"
            it["backing_pad"] = _num(a.get("backing_pad", 6), 0, 24, 6)
        if a["kind"] == "panel":
            pts = []
            for pt in (a.get("points") or [])[:16]:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    pts.append([_num(pt[0], -400, 400, 0), _num(pt[1], -440, 440, 0)])
            if len(pts) < 3:
                continue
            it["points"] = pts
        if a["kind"] == "mark":
            it["mark"] = int(_num(a.get("mark", 0), 0, 11, 0))
        if a["kind"] == "text":
            it["text"] = re.sub(r"[^A-Za-z0-9 .&'#\u2022-]", "", str(a.get("text") or ""))[:24] or "TEXT"
            it["font"] = a.get("font") if a.get("font") in NUMBER_FONTS else "block"
            it["size"] = _num(a.get("size", 34), 8, 80, 34)
            it["spacing"] = _num(a.get("spacing", 0), -2, 20, 0)
            it["curve"] = _num(a.get("curve", 0), -1, 1, 0)
        if a["kind"] == "icon":
            ic = clean_icon(a.get("icon"))
            if ic is None:
                continue
            it["icon"] = ic
        if a["kind"] == "pixel":
            px = str(a.get("pixels") or "")
            if not re.fullmatch(r"[0-4]{64}", px):
                continue
            it["pixels"] = px
            it["color3"] = _hex_or(a.get("color3"), "#FFE23A")
            it["color4"] = _hex_or(a.get("color4"), "#D3242C")
        art.append(it)
    cu["art"] = art


_PIECE_CHOICES = {
    "yoke_shape": ("square", "rounded", "pointed", "full", "raglan"), "hem_shape": ("straight", "curved", "droptail"),
    "cut": ("player", "goalie"),
    "elbow_patch": ("none", "oval", "diamond", "wrap"), "cuff_style": ("wide", "narrow", "split"),
    "crest_finish": ("printed", "twill", "felt", "embroidered"), "number_finish": ("matte", "metallic"),
    "vintage_scope": ("all", "stripes", "crest"), "gradient_dir": ("down", "up", "across", "diagonal"),
}
_PIECE_NUMS = {
    "yoke_depth": (60, 170, 92), "piping_width": (1, 6, 2), "crest_outline_width": (0, 8, 2),
    "front_number_x": (60, 340, 282), "front_number_y": (60, 380, 150), "front_number_size": (20, 80, 38),
    "name_size": (12, 36, 22), "name_spacing": (0, 10, 2), "name_arc": (0, 1.6, 1), "name_y": (-30, 40, 0),
    "sleeve_number_y": (-30, 30, 0), "letter_x": (60, 340, 262), "letter_y": (40, 400, 124),
    # pattern placement: turn, slide and fade the body pattern
    "pattern_rotation": (-90, 90, 0), "pattern_opacity": (0.1, 1, 1), "pattern_offset_x": (-0.5, 0.5, 0), "pattern_offset_y": (-0.5, 0.5, 0),
}
_PIECE_HEX = ("piping_color", "elbow_patch_color", "crest_outline_color", "number_outer_color", "number_shadow_color",
              "number_stitch", "letter_outline", "back_body", "pattern_color2", "fight_strap_color", "collar_insert")


def _clean_pieces(u: Dict[str, Any], cu: Dict[str, Any]) -> None:
    """Per-piece controls from the jersey studio: yoke, hem, piping, elbows, cuffs, crest and number build."""
    cu["kit_name"] = re.sub(r"[^A-Za-z0-9 .&'#-]", "", str(u.get("kit_name") or ""))[:24]
    for k, opts in _PIECE_CHOICES.items():
        cu[k] = u.get(k) if u.get(k) in opts else opts[0]
    for k, (lo, hi, d) in _PIECE_NUMS.items():
        cu[k] = _num(u.get(k, d), lo, hi, d)
    for k in _PIECE_HEX:
        v = u.get(k)
        cu[k] = _hex_or(v, "") if v not in (None, "", "none") else ""
    for k in ("piping", "front_number", "independent_colors", "fight_strap"):
        cu[k] = bool(u.get(k, False))
    cu["sleeve_texture"] = u.get("sleeve_texture") if u.get("sleeve_texture") in JERSEY_TEXTURES else ""
    cu["chest_mark"] = int(_num(u.get("chest_mark", -1), -1, 11, -1))
    cu["patch_text"] = re.sub(r"[^A-Za-z0-9 .'#-]", "", str(u.get("patch_text") or ""))[:6]
    cu["collar_inscription"] = re.sub(r"[^A-Za-z0-9 .&'#\u2022-]", "", str(u.get("collar_inscription") or ""))[:24]
    skip = []
    for i in (u.get("pattern_skip") or [])[:24] if isinstance(u.get("pattern_skip"), list) else []:
        try:
            n = int(i)
        except (TypeError, ValueError):
            continue
        if 0 <= n < 24 and n not in skip:
            skip.append(n)
    cu["pattern_skip"] = skip


def _clean_named_colors(raw: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for it in (raw or [])[:12] if isinstance(raw, list) else []:
        if isinstance(it, dict) and _HEX.match(str(it.get("hex") or "")):
            out.append({"name": re.sub(r"[^A-Za-z0-9 .&'-]", "", str(it.get("name") or "Colour"))[:20] or "Colour",
                        "hex": str(it["hex"]).upper()})
    return out


def _clean_art_library(raw: Any) -> List[Dict[str, Any]]:
    """The franchise's saved secondary marks (pixel badges, icons, lettering), reusable on any kit."""
    out: List[Dict[str, Any]] = []
    for it in (raw or [])[:12] if isinstance(raw, list) else []:
        if not isinstance(it, dict):
            continue
        name = re.sub(r"[^A-Za-z0-9 .&'#-]", "", str(it.get("name") or "Mark"))[:24] or "Mark"
        kind = it.get("kind")
        if kind == "pixel" and re.fullmatch(r"[0-4]{64}", str(it.get("pixels") or "")):
            out.append({"name": name, "kind": "pixel", "pixels": str(it["pixels"])})
        elif kind == "icon" and clean_icon(it.get("icon")):
            out.append({"name": name, "kind": "icon", "icon": clean_icon(it.get("icon"))})
        elif kind == "text" and str(it.get("text") or "").strip():
            out.append({"name": name, "kind": "text", "text": re.sub(r"[^A-Za-z0-9 .&'#-]", "", str(it["text"]))[:24],
                        "font": it.get("font") if it.get("font") in NUMBER_FONTS else "block"})
        elif kind == "stripes" and isinstance(it.get("group"), dict):
            tmp: Dict[str, Any] = {"stripe_color": "#FFFFFF"}
            _clean_construction({"stripe_groups": [it["group"]]}, tmp)
            if tmp["stripe_groups"]:
                out.append({"name": name, "kind": "stripes", "group": tmp["stripe_groups"][0]})
        elif kind == "numbers" and isinstance(it.get("bundle"), dict):
            b = it["bundle"]
            bundle = {"number_style": b.get("number_style") if b.get("number_style") in NUMBER_STYLES else "solid",
                      "number_font": b.get("number_font") if b.get("number_font") in NUMBER_FONTS else "block",
                      "number_finish": "metallic" if b.get("number_finish") == "metallic" else "matte"}
            for k in ("number_color", "number_outline", "number_outer_color", "number_shadow_color", "number_stitch"):
                v = b.get(k)
                bundle[k] = _hex_or(v, "") if v not in (None, "", "none") else ""
            if bundle["number_color"]:
                out.append({"name": name, "kind": "numbers", "bundle": bundle})
    return out
