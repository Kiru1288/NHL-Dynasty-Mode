"""One-time move of an existing save onto ratings model v2.

* Flat players (every sub-rating ~= OVR) get a real shape at the same OVR, seeded per
  player so a reload gives the same result. Already-shaped players (dynasty imports)
  keep their ratings and only gain the new goalie tools.
* Traits (character, durability, discipline, intangibles) are re-drawn independently
  of talent as part of the reshape.
* The AHL / ECHL, which the old OVR floors squashed onto one number, get a real spread
  (never above a player's potential).
* Prospects flagged with character concerns get character sub-ratings that match.
"""
from __future__ import annotations

import logging
import random
import statistics
import time
from typing import Any, Dict, Iterable, List

log = logging.getLogger(__name__)

MIGRATION_FLAG = "_ratings_model_v2"


def _iter_players(session: Any) -> Iterable[tuple]:
    """(player, level) for every player object reachable from the league, once each."""
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return []
    seen: set = set()
    out: List[tuple] = []

    def add(p: Any, level: str) -> None:
        if p is None or id(p) in seen or not isinstance(getattr(p, "ratings", None), dict):
            return
        seen.add(id(p))
        out.append((p, level))

    for tm in list(getattr(league, "teams", None) or []):
        for attr, level in (("roster", "nhl"), ("ahl_roster", "ahl"), ("echl_roster", "echl"),
                            ("prospect_pool", "prospect"), ("prospects", "prospect"),
                            ("reserve_list", "prospect"), ("unsigned_draft_picks", "prospect")):
            for p in list(getattr(tm, attr, None) or []):
                add(p, level)
    for attr in ("free_agents", "overseas_free_agents", "retired_pool_candidates"):
        for p in list(getattr(league, attr, None) or []):
            add(p, "fa")
    for block in list(getattr(league, "development_leagues", None) or []):
        for t in block.get("teams") or []:
            for p in t.get("players") or []:
                add(p, "junior")
    return out


def _respread_level(players: List[Any], *, mean: float, sd: float, lo: float, hi: float, salt: str) -> int:
    from app.sim_engine.entities.ratings_model import player_overall_display, reshape_player

    if len(players) < 20:
        return 0
    ovrs = [player_overall_display(p) or 0.0 for p in players]
    if statistics.pstdev(ovrs) >= 3.0:
        return 0  # already spread
    moved = 0
    for p in players:
        pid = str(getattr(p, "id", "") or id(p))
        rng = random.Random(f"{salt}|{pid}")
        target = max(lo, min(hi, rng.gauss(mean, sd)))
        r = getattr(p, "ratings", None) or {}
        try:
            pot = float(r.get("dev_potential") or getattr(p, "potential", 0) or 0)
        except (TypeError, ValueError):
            pot = 0.0
        if reshape_player(p, target99=target, force=True):
            moved += 1
            # Minor-league potentials were stamped right on top of the squashed OVR;
            # keep a little headroom above the new rating rather than capping it.
            r = getattr(p, "ratings", None) or {}
            want = target + rng.randint(1, 5)
            if pot < want:
                r["dev_potential"] = int(round(min(99.0, want)))
                if "dev_ceiling" in r:
                    try:
                        r["dev_ceiling"] = int(max(float(r["dev_ceiling"]), r["dev_potential"]))
                    except (TypeError, ValueError):
                        pass
                try:
                    if getattr(p, "potential", None) is not None:
                        p.potential = float(r["dev_potential"])
                except Exception:
                    pass
    return moved


def _align_character_concerns(players: Iterable[Any]) -> int:
    keys = ("per_leadership", "per_professionalism", "per_team_chemistry", "per_emotional_stability",
            "dev_work_ethic", "dev_coachability", "iqm_discipline")
    n = 0
    for p in players:
        if not bool(getattr(p, "character_concerns", False)):
            continue
        r = getattr(p, "ratings", None)
        if not isinstance(r, dict):
            continue
        rng = random.Random(f"char_concern|{getattr(p, 'id', id(p))}")
        for k in keys:
            if k in r:
                try:
                    r[k] = int(min(float(r[k]), 30 + rng.randint(0, 16)))
                except (TypeError, ValueError):
                    continue
        n += 1
    return n


def ensure_ratings_model_v2(session: Any) -> Dict[str, Any]:
    """Idempotent: runs once per save (flag on the session)."""
    if bool(getattr(session, MIGRATION_FLAG, False)):
        return {"ran": False}
    from app.sim_engine.entities.ratings_model import reshape_player

    try:
        from app.sim_engine.entities.player import persist_recomputed_ovr
    except Exception:  # pragma: no cover
        persist_recomputed_ovr = None  # type: ignore

    t0 = time.perf_counter()
    rows = list(_iter_players(session))
    reshaped = 0
    by_level: Dict[str, List[Any]] = {}
    for p, level in rows:
        by_level.setdefault(level, []).append(p)
        try:
            if reshape_player(p):
                reshaped += 1
        except Exception:
            log.debug("reshape failed", exc_info=True)

    ahl = _respread_level(by_level.get("ahl", []), mean=63.0, sd=4.5, lo=52.0, hi=74.0, salt="ahl_v2")
    echl = _respread_level(by_level.get("echl", []), mean=53.0, sd=3.8, lo=45.0, hi=62.0, salt="echl_v2")
    concerns = _align_character_concerns(p for p, _ in rows)

    if persist_recomputed_ovr is not None:
        for p, _ in rows:
            try:
                persist_recomputed_ovr(p)
            except Exception:
                continue
    # Boards / payloads built from the old ratings are stale now.
    for attr in ("_cached_draft_class_rankings", "_cached_draft_class_hud_payload", "_draft_class_detail_cache",
                 "_prospect_profile_by_id_cache", "_prospect_ledger_cache", "_cached_roster_browser_payload"):
        try:
            setattr(session, attr, None)
        except Exception:
            continue
    try:
        session._prospect_revision = int(getattr(session, "_prospect_revision", 0) or 0) + 1
    except Exception:
        pass
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, reason="ratings_model_v2")
    except Exception:
        log.debug("cache invalidation failed", exc_info=True)
    setattr(session, MIGRATION_FLAG, True)
    out = {
        "ran": True,
        "players": len(rows),
        "reshaped": reshaped,
        "ahl_respread": ahl,
        "echl_respread": echl,
        "character_concerns_aligned": concerns,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    log.info("ratings model v2 migration: %s", out)
    return out
