"""Dev tool: build a test save with N full seasons of history (stats, playoffs, awards,
drafts, free agency) in a background thread, saving to disk after every season.

POST /api/franchise/dev/sim-years {"years": 5, "team": "Toronto", "universe": "generated"}
GET  /api/franchise/dev/sim-years  -> progress
The finished save shows up in Load Game as "PuckGPT test Ny".
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict

log = logging.getLogger(__name__)

_STATE: Dict[str, Any] = {"running": False, "log": [], "session_id": "", "year": 0, "years": 0, "error": "", "started": 0.0, "slot": ""}
_LOCK = threading.Lock()


def _say(msg: str) -> None:
    with _LOCK:
        _STATE["log"] = (_STATE.get("log") or [])[-60:] + [f"{time.strftime('%H:%M:%S')} {msg}"]
    log.info("sim-years: %s", msg)


def progress() -> Dict[str, Any]:
    with _LOCK:
        out = dict(_STATE)
    out["elapsed_s"] = round(time.time() - float(out.get("started") or time.time()))
    return out


def _soak():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scripts = os.path.join(here, "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import overnight_franchise_soak as soak  # noqa: WPS433

    return soak


def _unstick(s: Any) -> None:
    """Clear what stops an unattended offseason: GM decisions (retirement talks etc.)."""
    try:
        from services.franchise_sim import _auto_resolve_pending_decisions  # noqa: WPS433

        _auto_resolve_pending_decisions(s)
    except Exception:
        log.debug("auto-resolve failed", exc_info=True)
    left = list(getattr(s, "pending_decisions", None) or [])
    if left:
        try:
            from services.retirement_talk import resolve_retirement_talk  # noqa: WPS433

            for d in left:
                if isinstance(d, dict) and str(d.get("kind") or d.get("type") or "") == "retirement_decision":
                    try:
                        resolve_retirement_talk(s, d, "let_retire")
                    except Exception:
                        pass
        except Exception:
            pass
        s.pending_decisions = [d for d in list(getattr(s, "pending_decisions", None) or [])
                               if not (isinstance(d, dict) and str(d.get("kind") or d.get("type") or "") == "retirement_decision")]


def _run(years: int, team: str, universe: str, seed: int, resume: str = "") -> None:
    from services.franchise_command import save_to_disk
    from services.franchise_sim import advance_franchise_bulk, start_franchise
    from services.franchise_store import save_session
    from services.roster_compliance import fill_team_ahl_minimum

    try:
        soak = _soak()
        slog = soak.SoakLog("sim_years")
        stats = soak.SoakStats()
        if resume:
            from services.franchise_command import load_from_disk  # noqa: WPS433

            s = load_from_disk(resume)
        else:
            s = start_franchise(team_query=team, head_coach_name="Sim Test", coach_archetype="balanced", seed=seed, player_universe=universe)
        save_session(s)
        with _LOCK:
            _STATE["session_id"] = s.session_id
        _say(f"Franchise created ({team}, {universe}). Session {s.session_id}")
        done = 0
        for yr in range(years * 3):
            if done >= years:
                break
            start_sy = int(getattr(s, "season_calendar_year", 0) or 0)
            with _LOCK:
                _STATE["year"] = done + 1
            t0 = time.time()
            guard = 0
            while guard < 80:
                guard += 1
                ph = str(getattr(s, "phase", "") or "")
                if ph not in ("regular", "preseason") or (ph == "regular" and getattr(s, "regular_season_complete", False)):
                    break
                r = advance_franchise_bulk(s, mode="season" if ph == "regular" else "days", count=21 if ph == "preseason" else 1,
                                           auto_resolve_decisions=True)
                st, why, steps = r.get("status"), str(r.get("stopped_reason") or ""), int(r.get("steps_completed") or 0)
                if why == "ahl_roster":
                    fill_team_ahl_minimum(s.team_by_id.get(str(s.user_team_id)), s.sim.rng)
                    continue
                if why in ("regular_complete", "phase"):
                    break
                if st == "blocked":
                    s.pending_decisions = []
                    try:
                        from services.lineup_integrity import reconcile_user_lineup  # noqa: WPS433

                        reconcile_user_lineup(s, auto_fill=True, reason="sim_years")
                    except Exception:
                        pass
                    if steps == 0 and guard > 8:
                        _say(f"Year {yr + 1}: stuck ({why}); moving on")
                        break
            _say(f"Year {yr + 1}: regular season done in {round(time.time() - t0)}s")
            for _try in range(6):
                _unstick(s)
                soak.run_playoffs_and_offseason(s, slog, seed, yr, stats)
                if str(getattr(s, "phase", "")) in ("preseason", "regular") and int(getattr(s, "season_calendar_year", 0) or 0) > start_sy:
                    break
            if int(getattr(s, "season_calendar_year", 0) or 0) > start_sy:
                done += 1
            cup = getattr(s, "stanley_cup_winner", None)
            slot = save_to_disk(s, "PuckGPT test save")
            with _LOCK:
                _STATE["slot"] = (slot or {}).get("slot") or ""
            _say(f"Seasons done: {done}. Pass {yr + 1} took {round(time.time() - t0)}s. Now {getattr(s, 'season_calendar_year', '?')} {getattr(s, 'phase', '')}. "
                 f"Cup: {cup}. Saved. Soak fails so far: {stats.fails}")
        _say("All seasons done.")
    except Exception as exc:
        with _LOCK:
            _STATE["error"] = f"{type(exc).__name__}: {exc}"
        _say("FAILED: " + traceback.format_exc()[-600:])
    finally:
        with _LOCK:
            _STATE["running"] = False


def _inspect_player(name: str) -> Dict[str, Any]:
    """Read-only dev probe: where a player sits in every live session and why."""
    from services import franchise_store as _fst
    from services.json_safe import json_safe

    out = []
    key = name.strip().lower()
    for sid, sess in list(getattr(_fst, "_SESSIONS", {}).items()):
        league = getattr(getattr(sess, "sim", None), "league", None)
        hits = []
        pools = [("FA", list(getattr(league, "free_agents", None) or []))]
        for t in list(getattr(league, "teams", None) or []):
            for attr in ("roster", "ahl_roster"):
                pools.append((f"{getattr(t, 'abbreviation', '')}:{attr}", list(getattr(t, attr, None) or [])))
            for e in list(getattr(t, "rfa_rights", None) or []):
                if isinstance(e, dict) and key in str(e.get("name") or "").lower():
                    hits.append({"where": f"{getattr(t, 'abbreviation', '')}:rfa_rights", "entry": {k: v for k, v in e.items() if k != "player_ref"}})
        for where, pl in pools:
            for p in pl:
                ident = getattr(p, "identity", None)
                nm = f"{getattr(ident, 'first_name', '') or ''} {getattr(ident, 'last_name', '') or ''}".strip() or str(getattr(p, "name", ""))
                if key not in nm.lower():
                    continue
                c = getattr(p, "contract", None)
                cd = c if isinstance(c, dict) else ({k: getattr(c, k) for k in dir(c) if not k.startswith("_") and not callable(getattr(c, k))} if c is not None else None)
                hits.append({
                    "where": where, "name": nm, "id": str(getattr(p, "id", "")),
                    "age": getattr(ident, "age", None), "rights_status": getattr(p, "rights_status", None),
                    "contract": cd,
                    "attrs": {k: getattr(p, k, None) for k in ("ufa_from_team_id", "previous_nhl_team_id", "pending_july1_expiry", "rights_source", "nhl_seasons", "pro_seasons", "days_on_market")},
                    "transactions": list(getattr(p, "transactions", None) or getattr(p, "transaction_log", None) or [])[-12:],
                })
        out.append({"session": sid[-6:], "phase": str(getattr(sess, "phase", "")), "season": getattr(sess, "season_calendar_year", None),
                    "fa_day": getattr(sess, "fa_day", None), "hits": hits})
    return json_safe({"inspect": out})


def start(years: int = 5, team: str = "Toronto", universe: str = "generated", seed: int = 2025, resume: str = "") -> Dict[str, Any]:
    if str(resume or "").startswith("inspect:"):
        return _inspect_player(str(resume)[8:])
    with _LOCK:
        if _STATE.get("running"):
            return dict(_STATE)
        _STATE.update({"running": True, "log": [], "session_id": "", "year": 0, "years": int(years), "error": "", "started": time.time(), "slot": ""})
    threading.Thread(target=_run, args=(int(years), team, universe, int(seed), str(resume or "")), daemon=True, name="sim-years").start()
    return progress()
