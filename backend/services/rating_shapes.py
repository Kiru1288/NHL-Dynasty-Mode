"""Sub-ratings that describe the player: shaped from his real NHL seasons, once per player.

The headline chapters and the overall come from the ratings file and never move here. What changes is what sits
under them: a scorer shoots better than he passes, a heavy winger is strong on the wall, and only centres are good
at faceoffs. Everything is read from numbers already on the player or on disk; nothing is downloaded.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)
FLAG = "_sub_ratings_v3"


def _minutes(v: Any) -> Optional[float]:
    try:
        m, s = str(v).split(":")
        return int(m) + int(s) / 60.0
    except (ValueError, AttributeError):
        return None


def _cached_landing(player: Any) -> Optional[Dict[str, Any]]:
    from services import real_nhl_roster_importer as imp

    nid = imp.nhl_player_id_from_obj(player)
    if not nid:
        return None
    held = imp._PLAYER_LANDING_CACHE.get(nid)
    if isinstance(held, dict):
        return held
    path = imp._api_cache_path(f"{imp.WEB_API}/player/{int(nid)}/landing")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        data = json.loads(fh.read().decode("utf-8"))
    return data if isinstance(data, dict) else None


def real_numbers(player: Any) -> Optional[Dict[str, float]]:
    """Per-game numbers from his last three real NHL seasons, the latest counting most. None under 20 games."""
    rows: List[Dict[str, Any]] = [r for r in ((getattr(player, "career_stats", None) or {}).get("seasons") or [])
                                  if isinstance(r, dict) and r.get("source") == "nhl_api" and r.get("shots") is not None]
    if not rows:
        landing = _cached_landing(player)
        for e in (landing or {}).get("seasonTotals") or []:
            if str(e.get("leagueAbbrev")) != "NHL" or int(e.get("gameTypeId") or 2) != 2 or not e.get("gamesPlayed"):
                continue
            rows.append({"season": str(e.get("season")), "gp": e["gamesPlayed"], "g": e.get("goals"), "a": e.get("assists"),
                         "pim": e.get("pim"), "shots": e.get("shots"), "ppp": e.get("powerPlayPoints"),
                         "shp": e.get("shorthandedPoints"), "fo_pct": e.get("faceoffWinningPctg"), "toi_avg": e.get("avgToi")})
    rows = sorted(rows, key=lambda r: str(r.get("season") or ""))[-3:]
    t = dict.fromkeys(("gp", "g", "a", "pim", "shots", "ppp", "shp", "toi", "fo", "fow"), 0.0)
    for i, r in enumerate(reversed(rows)):
        w = (1.0, 0.6, 0.35)[i]
        gp = float(r.get("gp") or 0) * w
        t["gp"] += gp
        for k in ("g", "a", "pim", "shots", "ppp", "shp"):
            t[k] += float(r.get(k) or 0) * w
        t["toi"] += (_minutes(r.get("toi_avg")) or 0.0) * gp
        if r.get("fo_pct"):
            t["fo"] += float(r["fo_pct"]) * gp
            t["fow"] += gp
    gp = t["gp"]
    if gp < 20:
        return None
    is_d = str(getattr(getattr(getattr(player, "identity", None), "position", None), "value", "")).upper() == "D"
    prior = 0.077 if is_d else 0.118
    out = {
        "shots": t["shots"] / gp, "finish": (t["g"] + prior * 60) / (t["shots"] + 60), "assists": t["a"] / gp,
        "goal_share": (t["g"] + (2 if is_d else 3)) / (t["g"] + t["a"] + (7.4 if is_d else 7.3)),
        "pp": t["ppp"] / gp, "sh": t["shp"] / gp, "pim": t["pim"] / gp,
    }
    if t["toi"]:
        out["toi"] = t["toi"] / gp
    if t["fow"]:
        out["fo"] = t["fo"] / t["fow"]
    return out


def shape_player(player: Any) -> bool:
    """Shape one player. Runs again only when his real numbers have turned up since the first time."""
    from app.sim_engine.entities.ratings_model import is_goalie_pos, player_position, shape_subratings

    done = getattr(player, "_shape_v3", "")
    if done == "real" or not isinstance(getattr(player, "ratings", None), dict):
        return False
    stats = None
    if not is_goalie_pos(player_position(player)):
        try:
            stats = real_numbers(player)
        except Exception:
            log.debug("real numbers unreadable", exc_info=True)
    if done and not stats:
        return False
    return shape_subratings(player, stats, _designed(player))


def _designed(player: Any) -> Optional[Dict[str, Any]]:
    """The chapters the ratings file gives him, while his overall is still within three points of the file's."""
    if not getattr(player, "dynasty_ratings_import", False):
        return None
    ch = dict((getattr(player, "attribute_profile", None) or {}).get("chapters") or {})
    try:
        return ch if abs(float(ch["overall"]) - float(player.overall)) <= 3.0 else None
    except (KeyError, TypeError, ValueError):
        return None


def shape_league(session: Any) -> Dict[str, int]:
    from app.sim_engine.entities.player import persist_recomputed_ovr
    from services.ratings_migration import _iter_players

    n = 0
    for p, _level in list(_iter_players(session)):
        try:
            if shape_player(p):
                persist_recomputed_ovr(p)
                n += 1
        except Exception:
            log.debug("shaping failed", exc_info=True)
    for attr in ("_cached_roster_browser_payload", "_cached_draft_class_rankings", "_prospect_profile_by_id_cache"):
        setattr(session, attr, None)
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, reason="sub_ratings_v3")
    except Exception:
        log.debug("cache invalidation failed", exc_info=True)
    setattr(session, FLAG, True)
    return {"shaped": n}


def ensure_sub_ratings_v3(session: Any) -> None:
    """Saves made before this version get it once, on load."""
    if getattr(session, FLAG, False) or getattr(getattr(session, "sim", None), "league", None) is None:
        return
    setattr(session, FLAG, True)
    try:
        log.info("sub-ratings v3: %s", shape_league(session))
    except Exception:
        log.exception("sub-ratings v3 failed")
