"""Ten consecutive entry drafts on one franchise, using the live draft engine.

Does not touch the API process. Writes one JSON report per seed.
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
from services.franchise_entry_draft import (  # noqa: E402
    complete_entry_draft,
    initialize_entry_draft,
)
from services.franchise_sim import build_draft_class_rankings  # noqa: E402


OUT = Path(__file__).resolve().parent / "_draft10_out"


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
        rng = getattr(session.sim, "rng", None)
        _shape_draft_class_pipeline(league, rng, draft_year=int(draft_year))
    except Exception:
        traceback.print_exc()


def _num(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _board_index(entries):
    out = {}
    for e in entries:
        key = str(e.get("key") or e.get("prospect_id") or e.get("player_id") or "")
        if key:
            out[key] = e
    return out


def _slim(pick, board):
    pid = str(pick.get("prospect_id") or pick.get("selected_prospect_id") or "")
    e = board.get(pid) or {}
    return {
        "year": pick.get("draft_year"),
        "overall": pick.get("overall_pick"),
        "round": pick.get("round"),
        "in_round": pick.get("pick_in_round"),
        "team": pick.get("team_name"),
        "team_id": pick.get("team_id"),
        "name": pick.get("prospect_name"),
        "pid": pid,
        "pos": str(pick.get("position") or e.get("position") or ""),
        "age": e.get("age"),
        "ht": e.get("height_cm") or e.get("height"),
        "nat": pick.get("nationality") or e.get("nationality"),
        "league": pick.get("league") or e.get("league_code") or e.get("league"),
        "pub": pick.get("final_rank"),
        "ovr": pick.get("drafted_overall") or pick.get("overall"),
        "pot": pick.get("drafted_potential"),
        "board_ovr": e.get("true_ovr"),
        "board_pot": e.get("true_potential_score") or e.get("potential_score"),
        "label": pick.get("selection_label"),
        "delta": pick.get("public_rank_delta"),
        "eta": pick.get("nhl_eta"),
        "trans": bool(e.get("is_transcendent")),
        "gem": bool(e.get("is_gem")),
        "bust": bool(e.get("is_bust_risk")),
        "traded": bool(pick.get("is_traded")),
        "reason": str(pick.get("pick_reason") or "")[:180],
    }


def _round_stats(picks):
    by = defaultdict(list)
    for p in picks:
        by[int(p.get("round") or 0)].append(p)
    rows = []
    for rnd in sorted(by):
        chunk = by[rnd]
        ovrs = [x["ovr"] for x in chunk if isinstance(x.get("ovr"), (int, float))]
        pots = [x["pot"] for x in chunk if isinstance(x.get("pot"), (int, float))]
        deltas = [x["delta"] for x in chunk if isinstance(x.get("delta"), (int, float))]
        pos = Counter(str(x.get("pos") or "?") for x in chunk)
        ages = [x["age"] for x in chunk if isinstance(x.get("age"), (int, float))]
        rows.append({
            "round": rnd,
            "n": len(chunk),
            "ovr_min": min(ovrs) if ovrs else None,
            "ovr_avg": round(sum(ovrs) / len(ovrs), 2) if ovrs else None,
            "ovr_max": max(ovrs) if ovrs else None,
            "pot_avg": round(sum(pots) / len(pots), 2) if pots else None,
            "pot_max": max(pots) if pots else None,
            "delta_avg": round(sum(deltas) / len(deltas), 2) if deltas else None,
            "pos": dict(pos),
            "age_avg": round(sum(ages) / len(ages), 2) if ages else None,
            "labels": dict(Counter(str(x.get("label") or "") for x in chunk)),
            "goalies": sum(1 for x in chunk if str(x.get("pos")).upper() == "G"),
        })
    return rows


def _year_board(entries):
    def pos(e):
        return str(e.get("position") or "").upper()

    top10 = entries[:10]
    top32 = entries[:32]
    return {
        "board": len(entries),
        "top10": [
            {
                "rank": e.get("rank"),
                "name": e.get("name"),
                "pos": e.get("position"),
                "age": e.get("age"),
                "ovr": e.get("true_ovr"),
                "pot": e.get("true_potential_score") or e.get("potential_score"),
                "league": e.get("league_code") or e.get("league"),
                "nat": e.get("nationality"),
                "ht": e.get("height_cm"),
                "trans": bool(e.get("is_transcendent")),
            }
            for e in top10
        ],
        "pos_top32": dict(Counter(pos(e) for e in top32)),
        "pos_all": dict(Counter(pos(e) for e in entries)),
        "goalies_top10": sum(1 for e in top10 if pos(e) == "G"),
        "goalies_top32": sum(1 for e in top32 if pos(e) == "G"),
        "goalies_all": sum(1 for e in entries if pos(e) == "G"),
        "ages": dict(Counter(int(e.get("age") or 0) for e in entries)),
        "trans": sum(1 for e in entries if e.get("is_transcendent")),
        "ovr_top5": [e.get("true_ovr") for e in entries[:5]],
        "pot_top5": [e.get("true_potential_score") or e.get("potential_score") for e in entries[:5]],
        "ovr_pick32": (entries[31].get("true_ovr") if len(entries) > 31 else None),
        "ovr_pick64": (entries[63].get("true_ovr") if len(entries) > 63 else None),
        "ovr_last": (entries[-1].get("true_ovr") if entries else None),
    }


def run_seed(seed: int, years: int) -> dict:
    t0 = time.perf_counter()
    print(f"SEED {seed} boot", flush=True)
    session = create_audit_session(seed, fast=True)
    base_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    seen_ids = {}
    seen_names = defaultdict(list)
    year_rows = []
    all_picks = []
    for i in range(years):
        sy = base_year + i
        draft_year = sy + 1
        session.season_calendar_year = sy
        session.draft_state = {}
        session.draft_completed = False
        session.draft_combine_done = True
        _bust(session)
        yt = time.perf_counter()
        try:
            build_draft_class_rankings(session, session.sim)
            _shape(session, draft_year)
            _bust(session)
            board = build_draft_class_rankings(session, session.sim)
            entries = list(board.get("entries") or [])
            index = _board_index(entries)
            snap = _year_board(entries)
            initialize_entry_draft(session)
            done = complete_entry_draft(session)
            raw = list((done.get("draft") or {}).get("completed_picks") or [])
            if not raw:
                raw = list((getattr(session, "draft_state", None) or {}).get("completed_picks") or [])
            picks = [_slim(p, index) for p in raw]
        except Exception as exc:
            print(f"YEAR {draft_year} FAIL {exc}", flush=True)
            traceback.print_exc()
            year_rows.append({"draft_year": draft_year, "error": str(exc)})
            continue
        for p in picks:
            if p["pid"]:
                seen_ids.setdefault(p["pid"], []).append(draft_year)
            if p["name"]:
                seen_names[p["name"]].append(draft_year)
        all_picks.extend(picks)
        elapsed = round(time.perf_counter() - yt, 1)
        print(
            f"YEAR {draft_year} picks={len(picks)} board={snap['board']} "
            f"top={snap['top10'][0]['name'] if snap['top10'] else '-'} "
            f"{elapsed}s",
            flush=True,
        )
        year_rows.append({
            "draft_year": draft_year,
            "seconds": elapsed,
            "class_strength": board.get("class_strength"),
            "board": snap,
            "rounds": _round_stats(picks),
            "pick_count": len(picks),
            "labels": dict(Counter(str(p.get("label") or "") for p in picks)),
        })
    dup_ids = {k: v for k, v in seen_ids.items() if len(v) > 1}
    dup_names = {k: v for k, v in seen_names.items() if len(set(v)) > 1}
    report = {
        "seed": seed,
        "years": years,
        "seconds": round(time.perf_counter() - t0, 1),
        "base_season": base_year,
        "drafts": year_rows,
        "duplicate_player_ids": dup_ids,
        "names_in_multiple_years": {k: v for k, v in list(dup_names.items())[:40]},
        "names_in_multiple_years_count": len(dup_names),
        "picks": all_picks,
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / f"seed_{seed}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    print(f"SEED {seed} wrote {path} in {report['seconds']}s picks={len(all_picks)}", flush=True)
    return report


def main() -> None:
    seeds = [int(x) for x in sys.argv[1:]] or [11017]
    years = 10
    if seeds and seeds[0] > 1000 and "--years" in sys.argv:
        pass
    # optional: first arg --years N
    args = list(sys.argv[1:])
    if args and args[0] == "--years":
        years = int(args[1])
        args = args[2:]
    seeds = [int(x) for x in args] or [11017]
    for seed in seeds:
        run_seed(seed, years)


if __name__ == "__main__":
    main()
