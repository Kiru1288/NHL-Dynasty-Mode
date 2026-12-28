"""Headless check of the live game: plays full games without a browser and prints how the hockey looks.

    python scripts/live_gameplay_report.py [--seed 7] [--games 1] [--json out.json] [--until 3600]

Run from the backend folder. Nothing is saved or committed."""
from __future__ import annotations

import os
import argparse
import collections
import json
import logging
import math
import pickle
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.franchise_paths import ensure_simengine_path  # noqa: E402

ensure_simengine_path()


_KEPT = {}          # one run always plays the same league, even if the hour runs out half way through it


def skater(pose):
    """Goalies stand in poses 20 to 29 and 150 up; everything else is a skater."""
    return not (20 <= pose < 30 or pose >= 150)


def session(seed: int):
    if seed not in _KEPT:
        _KEPT[seed] = pickle.dumps(_session(seed))
    return pickle.loads(_KEPT[seed])


def _session(seed: int):
    from services.franchise_sim import start_franchise

    # building a franchise takes ~20 s, so a fresh one is kept in the temp folder and reused for an hour
    keep = Path(tempfile.gettempdir()) / f"nhl_live_report_{seed}.pkl"
    try:
        if time.time() - keep.stat().st_mtime < 3600:
            return pickle.loads(keep.read_bytes())
    except Exception:
        pass
    s = start_franchise(team_query="Ottawa Senators", head_coach_name="Report", coach_archetype="balanced", seed=seed)
    s.session_id = f"report-{seed}"
    try:
        part = keep.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(pickle.dumps(s))
        os.replace(part, keep)
        return pickle.loads(keep.read_bytes())    # the same copy later runs get, so every run plays the same games
    except Exception as e:
        logging.warning("not cached: %s", e)
    return s


def games(s, n: int):
    import services.player_tracking_sim as P
    from app.sim_engine.league.schedule_generator import _safe_slot_team_id

    uid, k = str(s.user_team_id), 0
    for d, slots in sorted((s.by_day or {}).items()):
        for sl in slots or []:
            if uid not in (_safe_slot_team_id(sl, "home_id"), _safe_slot_team_id(sl, "away_id")):
                continue
            s.calendar_cursor = int(d)
            yield P.build_live_game(s)
            k += 1
            if k >= n:
                return


def watch(lg, until: float, orders=None):
    """Play it the way the app does and collect every frame's worth of numbers."""
    lp = lg.loop
    lp.prepare()
    C, bins = collections.Counter(), collections.defaultdict(list)
    prev = None
    came: dict = {}
    spd = collections.defaultdict(list)
    side = lp.book.side
    while not lp.finished and lp.game_sec_elapsed < until:
        if orders:
            orders(lp)
        if lp.hold is not None:                 # nobody on the bench to ask: no challenge, the call stands
            lp.release_hold()
        lp.step_until(lp.game_sec_elapsed + 8.0)
        for f in lp.take_motion()["frames"]:
            C["frames"] += 1
            out = {r[0] for r in f["p"] if skater(r[4])} - set(f.get("lv") or ())
            for p in [p for p in came if p not in out]:
                bins["shift"].append(f["gc"] - came.pop(p))
            for p in out:
                came.setdefault(p, f["gc"])
            if prev is not None and f["ph"] == prev["ph"] == "play" and f["gc"] > prev["gc"]:
                C["play"] += 1
                old = {r[0]: r for r in prev["p"]}
                dx = math.hypot(f["pk"][0] - prev["pk"][0], f["pk"][1] - prev["pk"][1])
                if dx > 16.0:
                    C["puck_jump"] += 1
                on = [r for r in f["p"] if skater(r[4]) and r[0] not in (f.get("lv") or ())]
                n = collections.Counter(side.get(r[0]) for r in on)
                C["short_skater"] += int(f["mp"] == "EV" and min(n["home"], n["away"]) < 5)
                for r in f["p"]:
                    q = old.get(r[0])
                    if q and skater(r[4]):
                        v = math.hypot(r[1] - q[1], r[2] - q[2]) / 0.1
                        if v > 45:
                            C["body_jump"] += 1
                        spd[r[0]].append(v)
                if f["c"]:
                    C["carried"] += 1
                    me = next((r for r in on if r[0] == f["c"]), None)
                    if me:
                        d = min((math.hypot(r[1] - me[1], r[2] - me[2]) for r in on if side.get(r[0]) != side.get(f["c"])), default=99)
                        bins["pressure"].append(d)
                        dd = 1 if f["pos"] == "home" else -1
                        dd *= 1 if (int(f["gc"] // 1200) % 2 == 0) else -1
                        u = me[1] * dd
                        if u > 60 and abs(me[2]) < 15 and d > 7:
                            C["slot_open_tenths"] += 1
                        if u > 25:
                            C["oz_poss"] += 1
                            mates = [r for r in on if side.get(r[0]) == f["pos"]]
                            C["net_front"] += int(any(r[1] * dd > 74 and abs(r[2]) < 9 and r[1] * dd < 89 for r in mates))
                near = [math.hypot(a[1] - b[1], a[2] - b[2]) for i, a in enumerate(on) for b in on[i + 1:] if side.get(a[0]) == side.get(b[0])]
                C["clump"] += sum(1 for d in near if d < 5.5)
            prev = f
        if lp.intermission:
            lp.resume_from_intermission()
    return C, bins, spd


def report(lg, C, bins, spd, secs: float) -> dict:
    mt, hk, lp = lg.loop.motion, lg.loop.motion.hk, lg.loop
    s, gc = hk.st, max(1.0, lp.game_sec_elapsed)
    k = 3600.0 / gc
    play = max(1, C["play"])
    q = lambda xs, a: sorted(xs)[int(a * (len(xs) - 1))] if xs else None  # noqa: E731
    tops = sorted((q(v, 0.995) for v in spd.values() if len(v) > 1500), reverse=True)
    sl = [abs(x) for x in mt.slid]
    return {
        "score": f"{lg.score_home}-{lg.score_away}", "clock": round(gc), "compute_s": round(secs, 1), "errors": getattr(mt, "errors", 0),
        "passes": round(s["pass"] * k), "pass_pct": round(100 * s["done"] / max(1, s["pass"]), 1), "picked_pct": round(100 * s["pick"] / max(1, s["pass"]), 1),
        "touches": round(s["touch"] * k), "touch_sec": round(hk.clock["carry"] / max(1, s["touch"]), 2),
        "carried_pct": round(100 * hk.clock["carry"] / max(1e-6, sum(hk.clock.values()))), "loose_pct": round(100 * hk.clock["loose"] / max(1e-6, sum(hk.clock.values()))),
        **{n: round(s[n] * k) for n in ("hit", "poke", "battle", "deke", "beat", "dump", "entry", "trick", "offside", "icing", "freeze")},
        "released": s["release"], "forced": s["forced"], "slide_med": round(q(sl, 0.5) or 0, 1), "slide_max": round(max(sl or [0]), 1),
        "pressure_med": round(q(bins["pressure"], 0.5) or 0, 1), "slot_open_s": round(C["slot_open_tenths"] / 10 * k, 1),
        "net_front_pct": round(100 * C["net_front"] / max(1, C["oz_poss"])), "clumps_per_s": round(C["clump"] / play, 3), "shift_med": round(q(bins["shift"], 0.5) or 0), "shift_p90": round(q(bins["shift"], 0.9) or 0), "shift_over_75_pct": round(100 * sum(x > 75 for x in bins["shift"]) / max(1, len(bins["shift"]))),
        "short_pct": round(100 * C["short_skater"] / play, 1),
        "puck_jumps": C["puck_jump"], "body_jumps": C["body_jump"], "top_mph": [round(x * 0.6818, 1) for x in (tops[:1] + tops[len(tops) // 2:len(tops) // 2 + 1] + tops[-1:])] if tops else [],
        "median_mph": round(0.6818 * (q([v for w in spd.values() for v in w[::7]], 0.5) or 0), 1),
        "faceoffs": mt.fo_tally["home"][1],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--until", type=float, default=99999.0)
    ap.add_argument("--json")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING if a.verbose else logging.CRITICAL)
    out = []
    for lg in games(session(a.seed), a.games):
        t0 = time.perf_counter()
        r = report(lg, *watch(lg, a.until), time.perf_counter() - t0)
        out.append(r)
        print(json.dumps(r))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
