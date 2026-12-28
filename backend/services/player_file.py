"""One player's file, and the playoff board, read from stored box scores.

Every number is a season sum of game lines, so a past year, a club split and the playoffs all
use one definition. ``pct`` says how he compares with players at the same position."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

SUMS = ("gp", "g", "a", "plus_minus", "pim", "sog", "hit", "blk", "toi_sec", "ppg", "ppa", "shg", "sha",
        "pp_toi_sec", "pk_toi_sec", "cf", "ca", "ixg", "saves", "shots_against", "ga", "w", "l", "otl", "so",
        "fow", "fol", "tk", "gv")
SCOPES = {"regular": "regular_season", "playoffs": "playoffs"}


def _scope_of(game: Dict[str, Any]) -> str:
    raw = str(game.get("scope") or "regular_season")
    if raw in ("preseason", "exhibition"):
        return ""
    return "playoffs" if "playoff" in raw else "regular"


def _book(session: Any) -> Dict[str, Any]:
    return (getattr(session, "box_score_book", None) or {}).get("seasons") or {}


def _sum_season(bucket: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    from app.sim_engine.franchise.serialization import _BOX_IDX

    at = [(k, _BOX_IDX[k]) for k in SUMS]
    people = bucket.get("people") or {}
    out: Dict[str, Dict[str, Dict[str, Any]]] = {"regular": {}, "playoffs": {}}
    games = [g for g in (bucket.get("games") or {}).values() if isinstance(g, dict) and _scope_of(g)]
    games.sort(key=lambda g: str(g.get("iso") or ""))
    for g in games:
        store = out[_scope_of(g)]
        for pid, row in (g.get("lines") or {}).items():
            if not row:
                continue
            toi = row[_BOX_IDX["toi_sec"]] if len(row) > _BOX_IDX["toi_sec"] else 0
            if not float(toi or 0) > 0:
                continue
            d = store.get(pid)
            if d is None:
                who = people.get(pid) or ["Player", ""]
                d = store[pid] = {k: 0 for k in SUMS}
                d.update({"name": str(who[0]), "pos": str(who[1] if len(who) > 1 else "").upper(), "teams": [], "qs": 0, "gwg": 0})
            tid = str(row[0])
            if tid not in d["teams"]:
                d["teams"].append(tid)
            n = len(row)
            for k, i in at:
                if i < n and row[i]:
                    d[k] += row[i]
            d["gp"] += 0 if (n > _BOX_IDX["gp"] and row[_BOX_IDX["gp"]]) else 1
            if g.get("gwg") == pid:
                d["gwg"] += 1
            sa = row[_BOX_IDX["shots_against"]] if n > _BOX_IDX["shots_against"] else 0
            if sa and float(toi) >= 1800:
                sv = float(row[_BOX_IDX["saves"]] or 0) / float(sa)
                d["qs"] += 1 if sv >= 0.913 or (sv >= 0.885 and sa <= 20) else 0
    return out


def season_lines(session: Any, year: Any, scope: str = "regular") -> Dict[str, Dict[str, Any]]:
    """Every player's summed line for one season and stage. Rebuilt only when games were added."""
    y = str(year)
    bucket = _book(session).get(y)
    if not bucket:
        return ((getattr(session, "season_line_archive", None) or {}).get(y) or {}).get(scope) or {}
    cache = getattr(session, "_cached_player_file", None)
    if not isinstance(cache, dict):
        cache = session._cached_player_file = {}
    stamp = len(bucket.get("games") or {})
    if (cache.get(y) or (None,))[0] != stamp:
        _name_strangers(session, bucket)
        cache[y] = (stamp, _sum_season(bucket))
    return cache[y][1].get(scope) or {}


def _name_strangers(session: Any, bucket: Dict[str, Any]) -> None:
    """Older saves lost the name of anyone whose first game of the year was a playoff game."""
    people = bucket.get("people") or {}
    lost = [pid for pid, who in people.items() if not who or who[0] == "Player" or len(who) < 2 or not who[1]]
    if not lost:
        return
    from services.award_history import _find_player  # noqa: WPS433

    for pid in lost:
        p = _find_player(session, pid)
        if p is not None:
            raw = getattr(p, "position", None) or getattr(getattr(p, "identity", None), "position", "")
            people[pid] = [str(getattr(p, "name", "") or "Player"), str(getattr(raw, "value", raw) or "")]


def archive_season(session: Any, year: Any) -> None:
    """Keep the season sums when the game-by-game boxes are dropped, so careers never lose a year."""
    bucket = _book(session).get(str(year))
    if not bucket:
        return
    kept = getattr(session, "season_line_archive", None)
    if not isinstance(kept, dict):
        kept = session.season_line_archive = {}
    _name_strangers(session, bucket)
    kept[str(year)] = {
        scope: {pid: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if v} for pid, d in rows.items()}
        for scope, rows in _sum_season(bucket).items()
    }
    kept[str(year)]["team_games"] = {sc: _team_games(session, int(year), sc) for sc in SCOPES}
    kept[str(year)]["series"] = _series(session, int(year))


def years(session: Any) -> List[int]:
    have = set(_book(session)) | set(getattr(session, "season_line_archive", None) or {})
    return sorted((int(y) for y in have if str(y).isdigit()), reverse=True)


def label(year: Any) -> str:
    return f"{int(year)}-{str(int(year) + 1)[-2:]}"


def group_of(pos: Any) -> str:
    p = str(pos or "").upper()
    return "G" if p.startswith("G") else "D" if p in ("D", "LD", "RD") else "F"


GROUP_WORD = {"F": "forwards", "D": "defencemen", "G": "goalies"}


def _n(d: Dict[str, Any], k: str) -> float:
    return float(d.get(k) or 0)


def _per60(v: float, sec: float) -> Optional[float]:
    return round(v * 3600.0 / sec, 2) if sec else None


def _share(a: float, b: float) -> Optional[float]:
    return round(100.0 * a / (a + b), 1) if a + b > 0 else None


def rates(d: Dict[str, Any], league_sv: float = 0.905) -> Dict[str, Any]:
    """The line as people read it: totals, then rates, then the analytics."""
    gp, toi = _n(d, "gp"), _n(d, "toi_sec")
    if group_of(d.get("pos")) == "G" or _n(d, "shots_against") > 0:
        sa, ga = _n(d, "shots_against"), _n(d, "ga")
        return {
            "gp": int(gp), "w": int(_n(d, "w")), "l": int(_n(d, "l")), "otl": int(_n(d, "otl")), "so": int(_n(d, "so")),
            "sv_pct": round((sa - ga) / sa, 3) if sa else None, "gaa": _per60(ga, toi),
            "gsaa": round(sa * (1.0 - league_sv) - ga, 1) if sa else None,
            "gsaa60": round((sa * (1.0 - league_sv) - ga) * 3600.0 / toi, 2) if sa and toi else None,
            "sa60": _per60(sa, toi), "qs_pct": round(100.0 * _n(d, "qs") / gp, 1) if gp else None,
            "win_pct": round(100.0 * _n(d, "w") / gp, 1) if gp else None, "sa": int(sa), "ga": int(ga), "saves": int(sa - ga),
            "toi_gp": round(toi / gp) if gp else None,
        }
    g, a = _n(d, "g"), _n(d, "a")
    pts, pp, pk = g + a, _n(d, "pp_toi_sec"), _n(d, "pk_toi_sec")
    ppp, shp = _n(d, "ppg") + _n(d, "ppa"), _n(d, "shg") + _n(d, "sha")
    return {
        "gp": int(gp), "g": int(g), "a": int(a), "pts": int(pts), "plus_minus": int(_n(d, "plus_minus")), "pim": int(_n(d, "pim")),
        "sog": int(_n(d, "sog")), "hit": int(_n(d, "hit")), "blk": int(_n(d, "blk")), "ppg": int(_n(d, "ppg")), "ppp": int(ppp),
        "shp": int(shp), "gwg": int(_n(d, "gwg")), "tk": int(_n(d, "tk")), "gv": int(_n(d, "gv")),
        "sh_pct": round(100.0 * g / _n(d, "sog"), 1) if _n(d, "sog") else None,
        "ppgp": round(pts / gp, 2) if gp else None, "toi_gp": round(toi / gp) if gp else None,
        "pp_toi_gp": round(pp / gp) if gp else None, "pk_toi_gp": round(pk / gp) if gp else None,
        "g60": _per60(g, toi), "a60": _per60(a, toi), "p60": _per60(pts, toi), "ev60": _per60(pts - ppp - shp, toi - pp - pk),
        "pp60": _per60(ppp, pp) if pp >= 600 else None, "sog60": _per60(_n(d, "sog"), toi),
        "ixg": round(_n(d, "ixg"), 1), "ixg60": _per60(_n(d, "ixg"), toi), "gax": round(g - _n(d, "ixg"), 1),
        "cf_pct": _share(_n(d, "cf"), _n(d, "ca")), "hit60": _per60(_n(d, "hit"), toi), "blk60": _per60(_n(d, "blk"), toi),
        "tkgv": int(_n(d, "tk") - _n(d, "gv")), "fo_pct": _share(_n(d, "fow"), _n(d, "fol")) if _n(d, "fow") + _n(d, "fol") >= 20 else None,
    }


# key, label, what it tells you in plain words, format, True when a lower number is better
SKATER_METRICS: Tuple[Tuple[str, str, str, str, bool], ...] = (
    ("p60", "Points per 60", "Scoring for the ice time given", "2", False),
    ("ev60", "Even-strength points per 60", "Scoring without the power play", "2", False),
    ("g60", "Goals per 60", "How often a shift ends in a goal scored", "2", False),
    ("a60", "Assists per 60", "How often a pass becomes a goal", "2", False),
    ("ixg60", "Expected goals per 60", "Quality of the chances created", "2", False),
    ("gax", "Goals above expected", "Goals beyond what those chances are worth", "+1", False),
    ("cf_pct", "Shot share", "The team's share of all shot attempts when on the ice", "%", False),
    ("sog60", "Shots per 60", "How often the puck gets on net", "1", False),
    ("pp60", "Power-play points per 60", "Production with the extra man", "2", False),
    ("tkgv", "Takeaways minus giveaways", "Pucks won against pucks lost", "+0", False),
    ("hit60", "Hits per 60", "Physical play", "1", False),
    ("blk60", "Blocks per 60", "Shots stopped before the goalie", "1", False),
    ("fo_pct", "Faceoffs won", "Share of draws won", "%", False),
)
GOALIE_METRICS: Tuple[Tuple[str, str, str, str, bool], ...] = (
    ("gsaa", "Goals saved above average", "Goals stopped beyond an average goalie", "+1", False),
    ("sv_pct", "Save percentage", "Share of shots stopped", ".3", False),
    ("gaa", "Goals against average", "Goals allowed per 60 minutes", "2", True),
    ("qs_pct", "Quality starts", "Starts good enough to win", "%", False),
    ("win_pct", "Wins", "Share of games won", "%", False),
    ("sa60", "Shots faced per 60", "How busy the team in front allows", "1", False),
)


def _league_sv(rows: Dict[str, Dict[str, Any]]) -> float:
    sa = sum(_n(d, "shots_against") for d in rows.values())
    return 1.0 - sum(_n(d, "ga") for d in rows.values() if _n(d, "shots_against")) / sa if sa else 0.905


def _peers(rows: Dict[str, Dict[str, Any]], group: str, sv: float) -> List[Dict[str, Any]]:
    same = [d for d in rows.values() if group_of(d.get("pos")) == group]
    most = max([_n(d, "gp") for d in same] or [0])
    need = max(3.0, most * (0.25 if group != "G" else 0.2))
    return [rates(d, sv) for d in same if _n(d, "gp") >= need]


def _metrics(line: Dict[str, Any], peers: List[Dict[str, Any]], group: str) -> List[Dict[str, Any]]:
    out = []
    for key, name, what, fmt, low in GOALIE_METRICS if group == "G" else SKATER_METRICS:
        v = line.get(key)
        if v is None:
            continue
        pool = [p[key] for p in peers if p.get(key) is not None]
        pct = None
        if len(pool) >= 15:
            worse = sum((x > v) if low else (x < v) for x in pool) + 0.5 * sum(x == v for x in pool)
            pct = max(1, min(99, round(100.0 * worse / len(pool))))
        neutral = key == "sa60"  # workload, neither good nor bad
        out.append({"key": key, "label": name, "what": what, "fmt": fmt, "value": v, "pct": None if neutral else pct})
    return out


def _club(session: Any, tid: str) -> Dict[str, str]:
    t = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    name = f"{getattr(t, 'city', '') or ''} {getattr(t, 'name', '') or ''}".strip()
    abbr = str(getattr(t, "abbr", None) or getattr(t, "abbreviation", None) or getattr(t, "code", None) or name[:3].upper() or tid)
    return {"id": str(tid), "name": name or str(tid), "abbr": abbr}


def _resolve(session: Any, player_id: Any) -> str:
    pid = str(player_id or "").strip()
    if pid.startswith("NHL_") and pid[4:].isdigit():
        for y in years(session):
            for sc in SCOPES:
                rows = season_lines(session, y, sc)
                if pid in rows:
                    return pid
                if pid[4:] in rows:
                    return pid[4:]
    return pid


def player_file(session: Any, player_id: Any, year: Optional[int] = None, scope: str = "") -> Dict[str, Any]:
    pid = _resolve(session, player_id)
    career, options = [], []
    for y in years(session):
        for sc in SCOPES:
            d = season_lines(session, y, sc).get(pid)
            if not d:
                continue
            sv = _league_sv(season_lines(session, y, sc))
            career.append({"year": y, "label": label(y), "scope": sc, "clubs": [_club(session, t) for t in d.get("teams") or []],
                           "goalie": group_of(d.get("pos")) == "G", **rates(d, sv)})
            options.append((y, sc))
    out: Dict[str, Any] = {"player_id": str(player_id), "career": career, "options": [{"year": y, "label": label(y), "scope": sc} for y, sc in options]}
    if not options:
        return out
    pick = next((o for o in options if o == (int(year or 0), scope or "regular")), None)
    if pick is None and year:
        pick = next((o for o in options if o[0] == int(year)), None)
    if pick is None:
        # The newest season with enough games to mean something, else simply the newest.
        pick = next((o for o in options if o[1] == "regular"), options[0])
    y, sc = pick
    rows = season_lines(session, y, sc)
    d, sv = rows[pid], _league_sv(rows)
    grp = group_of(d.get("pos"))
    line = rates(d, sv)
    peers = _peers(rows, grp, sv)
    out.update({"year": y, "label": label(y), "scope": sc, "goalie": grp == "G", "line": line, "peers": len(peers),
                "peer_word": GROUP_WORD[grp], "metrics": _metrics(line, peers, grp)})
    return out


def playoff_board(session: Any, year: Optional[int] = None) -> Dict[str, Any]:
    """Every playoff line of one year beside the same player's regular season, and the clubs' runs."""
    have = [y for y in years(session) if season_lines(session, y, "playoffs")]
    out: Dict[str, Any] = {"years": [{"year": y, "label": label(y)} for y in have], "skaters": [], "goalies": [], "teams": []}
    if not have:
        return out
    y = int(year) if year and int(year) in have else have[0]
    po, reg = season_lines(session, y, "playoffs"), season_lines(session, y, "regular")
    sv, rsv = _league_sv(po), _league_sv(reg)
    clubs: Dict[str, Dict[str, Any]] = {}
    for pid, d in po.items():
        tid = (d.get("teams") or [""])[-1]
        club = _club(session, tid)
        r = reg.get(pid)
        row = {"player_id": pid, "name": d.get("name"), "pos": d.get("pos"), "team": club, **rates(d, sv),
               "regular": rates(r, rsv) if r else None}
        goalie = "sv_pct" in row
        out["goalies" if goalie else "skaters"].append(row)
        t = clubs.setdefault(tid, {"team": club, "sog": 0, "sa": 0, "hit": 0, "blk": 0, "cf": 0.0, "ca": 0.0, "xgf": 0.0, "pim": 0})
        if goalie:
            t["sa"] += int(_n(d, "shots_against"))
        else:
            for k in ("sog", "hit", "blk", "pim"):
                t[k] += int(_n(d, k))
            t["xgf"] += _n(d, "ixg")
    out["skaters"].sort(key=lambda r: (-r["pts"], -r["g"], r["gp"]))
    out["goalies"].sort(key=lambda r: (-r["w"], -(r["sv_pct"] or 0)))
    out["teams"] = _team_runs(session, y, clubs)
    from services.award_history import _find_player  # noqa: WPS433
    from services.trade_trees import _face  # noqa: WPS433

    tops = {id(r): r for r in (out["skaters"][:1] + sorted(out["skaters"], key=lambda r: -r["g"])[:4])}
    for r in out["goalies"] + list(tops.values()) + sorted(
        (r for r in out["skaters"] if r["gp"] >= 10 and r.get("regular")),
        key=lambda r: r["regular"]["ppgp"] - r["ppgp"],
    )[:4]:
        who = _find_player(session, r["player_id"])
        if who is not None:
            r["face"] = _face(who)
    out["series"] = [{**s, "a": _club(session, s["a"]), "b": _club(session, s["b"])} for s in _series(session, y)]
    out["user_team_id"] = str(getattr(session, "user_team_id", "") or "")
    final = [s for s in out["series"] if s["round"] == 4 and max(s["wins_a"], s["wins_b"]) >= 4]
    out["champion"] = (final[0]["a"] if final[0]["wins_a"] > final[0]["wins_b"] else final[0]["b"]) if final else None
    out.update({"year": y, "label": label(y)})
    return out


def _team_games(session: Any, year: int, scope: str) -> Dict[str, Dict[str, Any]]:
    bucket = _book(session).get(str(year)) or {}
    if not bucket:
        old = (getattr(session, "season_line_archive", None) or {}).get(str(year)) or {}
        return (old.get("team_games") or {}).get(scope) or {}
    out: Dict[str, Dict[str, Any]] = {}
    for g in (bucket.get("games") or {}).values():
        if not isinstance(g, dict) or _scope_of(g) != scope:
            continue
        ids = (str(g.get("home") or ""), str(g.get("away") or ""))
        goals = (int(g.get("hg") or 0), int(g.get("ag") or 0))
        pp, cf, xg = g.get("pp") or [[0, 0], [0, 0]], g.get("cf") or [0, 0], g.get("xg") or [0, 0]
        for i, tid in enumerate(ids):
            o = 1 - i
            t = out.setdefault(tid, {"gp": 0, "w": 0, "gf": 0, "ga": 0, "ppg": 0, "ppo": 0, "pkga": 0, "pko": 0, "cf": 0.0, "ca": 0.0, "xgf": 0.0, "xga": 0.0})
            won = str(g.get("sow")) == tid if g.get("so") and g.get("sow") else goals[i] > goals[o]
            t["gp"] += 1
            t["w"] += int(won)
            t["gf"] += goals[i]
            t["ga"] += goals[o]
            t["ppg"] += int(pp[i][0] or 0)
            t["ppo"] += int(pp[i][1] or 0)
            t["pkga"] += int(pp[o][0] or 0)
            t["pko"] += int(pp[o][1] or 0)
            t["cf"] += float(cf[i] or 0)
            t["ca"] += float(cf[o] or 0)
            t["xgf"] += float(xg[i] or 0)
            t["xga"] += float(xg[o] or 0)
    return out


def _series(session: Any, year: int) -> List[Dict[str, Any]]:
    """Every series of a year with its game scores, rebuilt from the games themselves."""
    bucket = _book(session).get(str(year)) or {}
    if not bucket:
        return ((getattr(session, "season_line_archive", None) or {}).get(str(year)) or {}).get("series") or []
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    games = [g for g in (bucket.get("games") or {}).values() if isinstance(g, dict) and _scope_of(g) == "playoffs"]
    games.sort(key=lambda g: (str(g.get("iso") or ""), int(g.get("day") or 0)))
    played: Dict[str, int] = {}
    for g in games:
        h, a = str(g.get("home") or ""), str(g.get("away") or "")
        hg, ag = int(g.get("hg") or 0), int(g.get("ag") or 0)
        key = tuple(sorted((h, a)))
        s = found.get(key)
        if s is None:
            # A club's nth opponent is its nth round.
            rnd = max(played.get(h, 0), played.get(a, 0)) + 1
            played[h] = played[a] = rnd
            s = found[key] = {"round": rnd, "a": h, "b": a, "wins_a": 0, "wins_b": 0, "games": []}
        home_won = str(g.get("sow")) == h if g.get("so") and g.get("sow") else hg > ag
        winner = h if home_won else a
        s["wins_a" if winner == s["a"] else "wins_b"] += 1
        s["games"].append({"id": g.get("id"), "date": g.get("iso"), "a": hg if s["a"] == h else ag, "b": ag if s["a"] == h else hg, "ot": bool(g.get("ot"))})
    return sorted(found.values(), key=lambda s: s["round"])


def _team_rates(t: Dict[str, Any]) -> Dict[str, Any]:
    gp = max(1, t["gp"])
    return {
        "gp": t["gp"], "w": t["w"], "l": t["gp"] - t["w"], "gf": t["gf"], "ga": t["ga"], "diff": t["gf"] - t["ga"],
        "gf_gp": round(t["gf"] / gp, 2), "ga_gp": round(t["ga"] / gp, 2),
        "pp_pct": round(100.0 * t["ppg"] / t["ppo"], 1) if t["ppo"] else None,
        "pk_pct": round(100.0 * (1 - t["pkga"] / t["pko"]), 1) if t["pko"] else None,
        "cf_pct": _share(t["cf"], t["ca"]), "xgf_pct": _share(t["xgf"], t["xga"]),
    }


def _team_runs(session: Any, year: int, clubs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    po, reg = _team_games(session, year, "playoffs"), _team_games(session, year, "regular")
    rows = []
    for tid, t in po.items():
        extra = clubs.get(tid) or {"team": _club(session, tid)}
        gp = max(1, t["gp"])
        rows.append({"team": extra["team"], **_team_rates(t), "hit_gp": round(extra.get("hit", 0) / gp, 1),
                     "blk_gp": round(extra.get("blk", 0) / gp, 1), "sog_gp": round(extra.get("sog", 0) / gp, 1),
                     "regular": _team_rates(reg[tid]) if tid in reg else None})
    rows.sort(key=lambda r: (-r["w"], r["l"], -r["diff"]))
    return rows
