"""Ten draft classes, then the real growth and promotion path, for one franchise.

Measures where those picks sit after each later season: NHL, AHL, still developing.
Does not touch the API process.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if p not in sys.path:
        sys.path.insert(0, p)

logging.disable(logging.CRITICAL)

from services.draft_audit_session import create_audit_session  # noqa: E402
from services.franchise_entry_draft import complete_entry_draft, initialize_entry_draft  # noqa: E402
from services.franchise_sim import (  # noqa: E402
    _player_ovr99,
    _run_franchise_season_end_progression,
    build_draft_class_rankings,
)
from services.prospect_in_season_growth import prospect_in_season_tick  # noqa: E402

OUT = Path(__file__).resolve().parent / "_draft10_out"
PULSES = 22


def _bust(session) -> None:
    session._cached_draft_class_rankings = None
    session._cached_draft_class_hud_payload = None
    session._draft_class_detail_cache = None
    session._prospect_profile_by_id_cache = None
    session.draft_preseason_rank = {}
    session._prospect_revision = int(getattr(session, "_prospect_revision", 0) or 0) + 1


def _shape(session, draft_year: int) -> None:
    try:
        from app.sim_engine.league_hierarchy_bootstrap import _shape_draft_class_pipeline

        league = session.sim.league
        try:
            setattr(league, "_pipeline_shaped_for_draft_year", None)
        except Exception:
            pass
        _shape_draft_class_pipeline(league, getattr(session.sim, "rng", None), draft_year=int(draft_year))
    except Exception:
        traceback.print_exc()


def _ovr(player) -> int:
    try:
        return int(round(float(_player_ovr99(player))))
    except Exception:
        return 0


def _pot(player) -> int:
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        return int(round(float(read_player_potential99(player))))
    except Exception:
        return 0


def _age(player) -> int:
    ident = getattr(player, "identity", None)
    try:
        return int(getattr(ident, "age", None) if ident is not None else getattr(player, "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _pos(player) -> str:
    ident = getattr(player, "identity", None)
    raw = getattr(ident, "position", None) if ident is not None else None
    raw = raw or getattr(player, "position", "")
    return str(getattr(raw, "name", raw) or "")


def _locate(league) -> dict:
    where = {}

    def mark(players, label):
        for p in players or []:
            pid = str(getattr(p, "id", "") or "")
            if pid and pid not in where:
                where[pid] = label

    for team in getattr(league, "teams", None) or []:
        mark(getattr(team, "roster", None), "NHL")
        mark(getattr(team, "ahl_roster", None), "AHL")
        mark(getattr(team, "echl_roster", None), "ECHL")
    for pool in ("free_agents", "overseas_free_agents"):
        mark(getattr(league, pool, None), "FA")
    return where


def _draft_year(session) -> list:
    sy = int(session.season_calendar_year)
    draft_year = sy + 1
    session.draft_state = {}
    session.draft_completed = False
    session.draft_combine_done = True
    _bust(session)
    build_draft_class_rankings(session, session.sim)
    _shape(session, draft_year)
    _bust(session)
    initialize_entry_draft(session)
    complete_entry_draft(session)
    state = getattr(session, "draft_state", None) or {}
    picks = list(state.get("completed_picks") or [])
    by_id = {}
    league = session.sim.league
    for pool in (
        [p for t in (league.teams or []) for p in (getattr(t, "prospect_pool", None) or [])]
        + [p for b in (getattr(league, "development_leagues", None) or []) for tm in b.get("teams") or [] for p in tm.get("players") or []]
    ):
        pid = str(getattr(pool, "id", "") or "")
        if pid:
            by_id[pid] = pool
    cohort = []
    for pick in picks:
        pid = str(pick.get("prospect_id") or pick.get("selected_prospect_id") or "")
        player = by_id.get(pid)
        cohort.append({
            "id": pid,
            "draft_year": draft_year,
            "draft_season": sy,
            "round": int(pick.get("round") or 0),
            "overall": int(pick.get("overall_pick") or 0),
            "pos": str(pick.get("position") or (_pos(player) if player is not None else "")),
            "draft_ovr": _ovr(player) if player is not None else int(pick.get("drafted_overall") or 0),
            "draft_pot": _pot(player) if player is not None else int(pick.get("drafted_potential") or 0),
            "draft_age": _age(player) if player is not None else None,
        })
    return cohort


def _season(session) -> dict:
    session.phase = "regular"
    session.season_phase = "regular"
    session._regular_stats_split_done = True
    moved = 0
    t0 = time.perf_counter()
    for _ in range(PULSES):
        try:
            res = prospect_in_season_tick(session)
            moved += int((res or {}).get("moved") or 0)
        except Exception:
            traceback.print_exc()
            break
    pulse_s = round(time.perf_counter() - t0, 1)
    try:
        _run_franchise_season_end_progression(session)
    except Exception:
        traceback.print_exc()
    promoted = 0
    try:
        from services.contract_economy import run_prospect_promotion_pass

        promo = run_prospect_promotion_pass(session) or {}
        promoted = int(promo.get("promoted") or 0)
    except Exception:
        traceback.print_exc()
    return {"pulses_moved": moved, "pulse_s": pulse_s, "promoted": promoted}


def _snapshot(session, cohort, years_since: int) -> dict:
    league = session.sim.league
    where = _locate(league)
    by_id = {}
    for p in _all_players(league):
        pid = str(getattr(p, "id", "") or "")
        if pid:
            by_id[pid] = p
    rows = []
    for c in cohort:
        if c["draft_season"] > int(session.season_calendar_year):
            continue
        elapsed = int(session.season_calendar_year) - int(c["draft_season"])
        if elapsed != years_since:
            continue
        p = by_id.get(c["id"])
        if p is None:
            loc = "GONE"
            ovr = None
            age = None
            retired = True
        else:
            retired = bool(getattr(p, "retired", False))
            loc = "RET" if retired else where.get(c["id"], "JUNIOR")
            ovr = _ovr(p)
            age = _age(p)
        rows.append({
            "round": c["round"],
            "loc": loc,
            "ovr": ovr,
            "draft_ovr": c["draft_ovr"],
            "delta": (ovr - c["draft_ovr"]) if ovr is not None else None,
            "age": age,
            "pos": c["pos"],
            "retired": retired,
        })
    return {"years_since": years_since, "n": len(rows), "rows": rows}


def _all_players(league):
    seen = set()
    out = []

    def add(p):
        pid = str(getattr(p, "id", "") or "")
        if not pid or pid in seen:
            return
        seen.add(pid)
        out.append(p)

    for team in getattr(league, "teams", None) or []:
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            for p in getattr(team, attr, None) or []:
                add(p)
    for block in getattr(league, "development_leagues", None) or []:
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                add(p)
    for pool in ("free_agents", "overseas_free_agents"):
        for p in getattr(league, pool, None) or []:
            add(p)
    return out


def _summarize(rows) -> dict:
    by_round = defaultdict(list)
    for r in rows:
        by_round[r["round"]].append(r)
    out = {}
    for rnd, chunk in sorted(by_round.items()):
        locs = Counter(r["loc"] for r in chunk)
        deltas = [r["delta"] for r in chunk if isinstance(r.get("delta"), int)]
        ovrs = [r["ovr"] for r in chunk if isinstance(r.get("ovr"), int) and r["loc"] == "NHL"]
        out[str(rnd)] = {
            "n": len(chunk),
            "loc": dict(locs),
            "nhl_pct": round(100.0 * locs.get("NHL", 0) / max(1, len(chunk)), 1),
            "ahl_pct": round(100.0 * locs.get("AHL", 0) / max(1, len(chunk)), 1),
            "junior_pct": round(100.0 * locs.get("JUNIOR", 0) / max(1, len(chunk)), 1),
            "delta_avg": round(sum(deltas) / len(deltas), 2) if deltas else None,
            "nhl_ovr_avg": round(sum(ovrs) / len(ovrs), 1) if ovrs else None,
        }
    return out


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 11017
    years = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    print(f"CAREER seed {seed} years {years}", flush=True)
    t0 = time.perf_counter()
    session = create_audit_session(seed, fast=True)
    cohort = []
    seasons = []
    for i in range(years):
        yt = time.perf_counter()
        drafted = _draft_year(session)
        cohort.extend(drafted)
        print(f"DRAFT {drafted[0]['draft_year'] if drafted else '?'} picks={len(drafted)}", flush=True)
        grown = _season(session)
        session.season_calendar_year = int(session.season_calendar_year) + 1
        snap_summaries = {}
        for k in range(1, i + 2):
            snap = _snapshot(session, cohort, k)
            snap_summaries[str(k)] = _summarize(snap["rows"])
        nhl = 0
        nhl_drafted = 0
        ids = {c["id"] for c in cohort}
        for team in session.sim.league.teams or []:
            for p in getattr(team, "roster", None) or []:
                if getattr(p, "retired", False):
                    continue
                nhl += 1
                if str(getattr(p, "id", "") or "") in ids:
                    nhl_drafted += 1
        elapsed = round(time.perf_counter() - yt, 1)
        print(
            f"SEASON {session.season_calendar_year} nhl={nhl} drafted_on_nhl={nhl_drafted} "
            f"promoted={grown['promoted']} pulses={grown['pulses_moved']} {elapsed}s",
            flush=True,
        )
        seasons.append({
            "season": int(session.season_calendar_year),
            "seconds": elapsed,
            "growth": grown,
            "nhl_roster": nhl,
            "drafted_on_nhl": nhl_drafted,
            "by_years_since": snap_summaries,
        })
    report = {
        "seed": seed,
        "years": years,
        "seconds": round(time.perf_counter() - t0, 1),
        "drafted": len(cohort),
        "seasons": seasons,
        "cohort": [{k: v for k, v in c.items()} for c in cohort],
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / f"careers_{seed}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    print(f"WROTE {path} {report['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
