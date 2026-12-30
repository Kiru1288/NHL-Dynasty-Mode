from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import os
import random
import traceback
from pathlib import Path
from typing import Any, Optional

from services._simengine_bootstrap import ensure_simengine_path

ensure_simengine_path()

from fastapi import BackgroundTasks, Body, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

import services.franchise_sim as franchise_sim
from services.franchise_sim import advance_franchise_bulk, advance_franchise_day, advance_franchise_to_next_user_game, advance_season_phase, apply_decision, apply_storyline_choice, continue_franchise_offseason, dismiss_franchise_popups, enter_franchise_playoffs, execute_franchise_draft_pick, generate_franchise_next_season, get_cached_trade_assets_payload, get_franchise_chemistry_report, get_franchise_game_detail, list_teams_summary, reopen_franchise_offseason_stage, snapshot_draft_rank_prev
from services.trade_service import execute_franchise_trade, evaluate_franchise_trade, get_franchise_trade_history, request_ntc_waiver
from services.trade_finder import find_trade_offers
from services.franchise_store import (
    active_session_count,
    api_instance_id,
    get_session,
    live_code_revision,
    save_session,
    set_live_code_revision,
)
from services.franchise_scouting import (
    apply_scouting_command,
    get_scouting_assignments,
    get_scouting_prospects,
    get_scouting_state,
    get_scouting_world,
)
from services.compact_payload import wants_compact
from services.foreground import action as _player_action
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

log = logging.getLogger("uvicorn.error")

app = FastAPI(title="NHL Franchise Mode API", version="0.2.1")

# CRA falls back to 3001/3002 when another app already owns 3000.
_LOCAL_UI_ORIGINS = [
    f"http://{host}:{port}"
    for host in ("127.0.0.1", "localhost")
    for port in (3000, 3001, 3002)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_LOCAL_UI_ORIGINS,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-API-Instance-Id", "X-API-Code-Revision"],
)
# State and roster payloads are megabytes of repetitive JSON; gzip cuts them ~5x. Level 1:
# compression runs on the event loop, and the client is on this machine.
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=1)


@app.middleware("http")
async def _stamp_backend_identity(request, call_next):
    """Let the frontend detect backend restarts/code updates on every response.

    Also records per-route latency via perf_profiler (NHL_PERF=0 to disable).
    """
    import time

    t0 = time.perf_counter()
    try:
        from services.payload_sections import note_request

        note_request(request.headers)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    from services import save_vault

    save_vault.set_owner(request.headers.get("x-gm-key"))
    if request.method == "POST" and request.url.path.startswith("/api/franchise/"):
        # The league is still filing the last sim's paperwork (a second or two, after the GM has
        # his result). A signing or a trade waits for it, so the two never edit one roster at once.
        if not request.url.path.startswith("/api/franchise/advance"):
            sid_now = request.headers.get("x-franchise-session")
            for _ in range(600):
                if not franchise_sim.wrapup_pending(sid_now):
                    break
                await asyncio.sleep(0.05)
        # Background screen builds pause while this runs.
        with _player_action():
            response = await call_next(request)
        if not request.url.path.endswith(("/save", "/autosave", "/load", "/reset", "/saves/delete", "/saves/rename")):
            save_vault.note_change(request.headers.get("x-franchise-session"))
    else:
        response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    try:
        response.headers["X-API-Instance-Id"] = str(api_instance_id())
        fp = _api_code_fingerprint()
        response.headers["X-API-Code-Revision"] = str(fp.get("revision") or "")
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.perf_profiler import record as perf_record

        path = request.url.path
        perf_record(
            f"http.{request.method} {path}",
            elapsed_ms,
            meta={"status": getattr(response, "status_code", None)},
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return response


def _slim_response(payload: dict[str, Any], x_compact: Any, *, safe: bool = False) -> Any:
    """``payload``, with repeated blocks sent once when the client asked for it.

    ``safe`` runs json_safe first, for payloads that can carry engine objects.
    """
    from services.json_safe import json_safe

    if not wants_compact(x_compact):
        return json_safe(payload) if safe else payload
    from fastapi.responses import Response as _Resp
    from services.compact_payload import compact
    from services import payload_sections as _ps

    if isinstance(payload.get("state"), dict):
        payload = {**payload, "state": _ps.slim_state(payload["state"])}
    slim = compact(payload)
    if isinstance(slim.get("draft"), dict):
        slim = _ps.slim_picks(slim)
        slim["draft"] = _ps.slim_draft(slim["draft"])
    if safe:
        slim = json_safe(slim)
    return _Resp(
        content=_ps.render(slim, franchise_sim.fast_json_bytes, _ps.client_have.get()),
        media_type="application/json",
    )


class _SlimRoute(APIRoute):
    """Every endpoint that answers with the franchise ``state`` sends it through the slim path."""

    def __init__(self, path: str, endpoint: Any, **kwargs: Any) -> None:
        if not inspect.iscoroutinefunction(endpoint) and "/franchise" in path:
            inner = endpoint

            @functools.wraps(inner)
            def endpoint(*args: Any, **kw: Any) -> Any:  # type: ignore[misc]
                from services import payload_sections as _ps

                result = inner(*args, **kw)
                if (
                    isinstance(result, dict)
                    and isinstance(result.get("state"), dict)
                    and _ps.client_compact.get()
                ):
                    return _slim_response(result, "1", safe=True)
                if path == "/api/franchise/state" and isinstance(result, dict) and _ps.client_compact.get():
                    return _slim_response({"state": result, "_root": "state"}, "1", safe=True)
                return result

        super().__init__(path, endpoint, **kwargs)


app.router.route_class = _SlimRoute


@app.get("/api/perf/snapshot")
def get_perf_snapshot(top_n: int = 40) -> dict[str, Any]:
    from services.perf_profiler import snapshot

    return snapshot(top_n=max(1, min(200, int(top_n or 40))))


@app.post("/api/perf/reset")
def post_perf_reset() -> dict[str, Any]:
    from services.perf_profiler import reset

    return reset()


class FranchiseStartBody(BaseModel):
    team_query: str = Field(..., description="team id, city, or nickname")
    head_coach_name: str = Field(..., min_length=1, max_length=80)
    coach_archetype: str = Field(
        default="balanced",
        description="balanced | development | defense_first | aggressive | players_coach",
    )
    seed: Optional[int] = None
    games_per_team: int = Field(
        default=84,
        ge=4,
        le=84,
        description="Regular-season games per team (e.g. 84, 42, 15)",
    )
    season_start_year: Optional[int] = Field(
        default=None,
        ge=2005,
        le=2040,
        description="September year for NHL calendar (e.g. 2026 for 2026–27). Defaults to the current NHL season.",
    )
    injuries_enabled: bool = Field(
        default=True,
        description="When false, the sim will not generate new injuries for this franchise.",
    )
    player_universe: str = Field(
        default="generated",
        description='Player universe mode: "generated" (default) or "real_nhl".',
    )
    fantasy_draft: bool = Field(
        default=False,
        description="Put every player in one pool and let the 32 clubs draft from scratch before the season.",
    )
    new_club: Optional[dict[str, Any]] = Field(default=None, description="Start as a 33rd club: {abbr, nickname, look} (GET /api/franchise/new-club).")
    challenge: str = Field(default="", max_length=40, description="Id of a challenge start (GET /api/franchise/challenges).")


class FranchiseAdvanceBody(BaseModel):
    mode: str = Field(
        default="day",
        description="day | days | game | games | season | next_game | to_date",
    )
    count: int = Field(default=1, ge=1, le=320)
    target_iso: Optional[str] = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="For mode=to_date: sim until this calendar date (YYYY-MM-DD) becomes today.",
    )
    auto_resolve: bool = Field(
        default=True,
        description="If true, pending GM prompts pick the first option during bulk sims.",
    )
    auto_fill_lines: bool = Field(
        default=False,
        description="If true, open Edit Lines slots are auto-filled instead of blocking the sim.",
    )
    background: bool = Field(
        default=False,
        description="Run the sim in the background and answer with a job_id; poll /advance/result.",
    )


class FranchiseDecisionBody(BaseModel):
    decision_id: str
    choice_id: str


class FranchisePopupDismissBody(BaseModel):
    ids: list[str] = Field(default_factory=list, description="Popup ids to remove from the pending queue")


class FranchiseTradeBody(BaseModel):
    assets_by_team: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    # True when the user pressed Propose (counts against GM patience, leaks rumours).
    proposal: bool = False
    # Live price check while building a deal: per-asset values as the receiving club
    # sees them, no verdict, no patience/rumour cost.
    quote: bool = False


class FranchiseTradeFindBody(BaseModel):
    asset_type: str = Field(..., pattern="^(player|pick)$")
    asset_id: str = Field(..., min_length=1)
    mode: str = Field(default="sell", pattern="^(sell|buy)$")
    target_team_id: Optional[str] = None
    exclude_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=8, ge=1, le=16)


class FranchiseNtcWaiveBody(BaseModel):
    preview: bool = False
    player_id: str = Field(..., min_length=1)
    source_team_id: str = Field(..., min_length=1)
    destination_team_id: str = Field(..., min_length=1)


class FranchiseClauseAskBody(BaseModel):
    player_id: str = Field(..., min_length=1)
    scope: str = "any"
    team_ids: list[str] = Field(default_factory=list)


class FranchiseStorylineChoiceBody(BaseModel):
    storyline_id: str
    choice_id: str


class FranchiseAdvancePhaseBody(BaseModel):
    target: Optional[str] = Field(default=None, description="Optional explicit phase target")


class FranchiseOffseasonStageBody(BaseModel):
    stage: Optional[str] = Field(default=None, description="Optional offseason stage key")


def _session_or_404(session_id: Optional[str]):
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing X-Franchise-Session header")
    s = get_session(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail="Unknown or expired franchise session")
    try:
        from services.contract_economy import set_transaction_clock

        set_transaction_clock(s)
    except Exception:
        pass
    return s


def _api_code_fingerprint() -> dict[str, Any]:
    """
    Prove which backend modules are live.

    Fingerprints mtimes across backend services + SimEngine franchise/sim surfaces so
    a browser refresh after edits cannot keep serving an obsolete in-memory save.
    Cached briefly — health/middleware call this often.
    """
    import hashlib
    import time

    cached = getattr(_api_code_fingerprint, "_cache", None)
    now = time.monotonic()
    # Health + every response stamp this; 5s is plenty for stale-code detection
    # without re-statting dozens of .py files on every click.
    if isinstance(cached, dict) and (now - float(cached.get("at", 0))) < 5.0:
        return cached["value"]

    sim_path = Path(franchise_sim.__file__).resolve()
    backend_root = Path(__file__).resolve().parent
    services_root = sim_path.parent
    engine_root = backend_root.parent / "SimEngine" / "app" / "sim_engine"

    watch_files: list[Path] = [
        Path(__file__).resolve(),
        sim_path,
        engine_root / "engine.py",
    ]
    watch_globs = [
        (services_root, "*.py"),
        (engine_root / "systems", "*.py"),
        (engine_root / "franchise", "*.py"),
        (engine_root / "league", "*.py"),
        (engine_root / "generation", "*.py"),
        (engine_root / "world", "*.py"),
    ]
    for folder, pattern in watch_globs:
        if folder.is_dir():
            watch_files.extend(sorted(folder.glob(pattern)))

    # De-dupe while keeping stable order.
    seen: set[str] = set()
    mtimes: list[str] = []
    for p in watch_files:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            mtimes.append(f"{p.name}:{int(p.stat().st_mtime_ns)}")
        except Exception:
            mtimes.append(f"{p.name}:0")

    revision = hashlib.sha1("|".join(mtimes).encode("utf-8", errors="ignore")).hexdigest()[:16]
    value = {
        "services_root": str(services_root),
        "franchise_sim": str(sim_path),
        "revision": revision,
        "watched_files": len(mtimes),
        "features": {
            "contract_bootstrap": hasattr(franchise_sim, "_ensure_league_roster_contracts"),
            "full_contract_office": hasattr(franchise_sim, "_build_free_agent_row"),
            "draft_board_v2": hasattr(franchise_sim, "_draft_stock_reason"),
            "lineup_persistence": hasattr(franchise_sim, "save_franchise_lines"),
            "lines_route": any(getattr(r, "path", None) == "/api/franchise/lines" for r in app.routes),
            "chemistry_profile_contract": True,
            "saved_line_deployment": True,
            "stale_save_invalidation": True,
        },
    }
    _api_code_fingerprint._cache = {"at": now, "value": value}  # type: ignore[attr-defined]
    set_live_code_revision(revision)
    return value


# Loaded on first use inside requests; together they added ~2-3 s to the first state load.
_PRELOAD_MODULES = (
    "app.sim_engine.franchise.serialization",
    "app.sim_engine.franchise.storyline_engine",
    "app.sim_engine.franchise.storyline_coverage",
    "app.sim_engine.franchise.storyline_stat_bridge",
    "app.sim_engine.franchise.player_agent_engine",
    "app.sim_engine.franchise.trade_stability_engine",
    "app.sim_engine.gameplay.game_analytics_ledger",
    "app.sim_engine.generation.player_analytics",
    "app.sim_engine.generation.prospect_identity",
    "app.sim_engine.generation.prospect_league_scoring",
    "app.sim_engine.league_hierarchy_bootstrap",
    "app.sim_engine.progression.development",
    "app.sim_engine.systems.line_fit",
    "app.sim_engine.trades.cpu_trade_proposer",
    "app.sim_engine.trades.team_assessment",
    "services.ahl_league",
    "services.contract_economy",
    "services.cpu_inbound_offers",
    "services.cpu_roster_moves",
    "services.draft_prospect_profile",
    "services.draft_ranking_logic",
    "services.drama_events",
    "services.echl_league",
    "services.euro_leagues",
    "services.fa_market_engine",
    "services.franchise_command",
    "services.franchise_entry_draft",
    "services.franchise_offseason",
    "services.franchise_playoffs",
    "services.franchise_retirement",
    "services.gm_powers",
    "services.international_tournaments",
    "services.league_governance",
    "services.league_operations",
    "services.legacy_hall",
    "services.player_social_engine",
    "services.player_tracking_sim",
    "services.social_feed_engine",
    "services.team_identity_service",
    "services.trade_demand_engine",
)


@app.on_event("startup")
def _preload_modules() -> None:
    """Import the lazy modules before the first request. Done inline, not on a thread:
    a request racing a background import can see a half-loaded module."""
    import importlib

    from services.preload import MODULES

    for name in (*_PRELOAD_MODULES, *MODULES):
        try:
            importlib.import_module(name)
        except Exception:
            log.debug("preload of %s failed", name, exc_info=True)
    from services.save_vault import start_clock

    start_clock()


@app.on_event("startup")
async def _startup_banner() -> None:
    fp = _api_code_fingerprint()
    log.info(
        "NHL Franchise API v0.2.1 — interactive mode: "
        "/api/franchise/teams, /start, /state, /advance, /decision "
        "(stop any old uvicorn still serving /api/sim/run or /api/runs on this port)"
    )
    log.info("Live franchise engine: %s", fp["franchise_sim"])
    log.info("Code revision: %s (watched=%s)", fp.get("revision"), fp.get("watched_files"))
    log.info("Code features: %s", fp["features"])


@app.get("/api/franchise/teams")
def get_franchise_teams() -> dict[str, Any]:
    try:
        teams = list_teams_summary()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    return {"teams": teams}


@app.post("/api/franchise/reset")
def reset_franchise_sessions(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """The player left a franchise for a new one. Keep it as an autosave, then free its memory. Others stay."""
    from services import save_vault
    from services.franchise_store import delete_session

    sid = str(x_franchise_session or "").strip()
    if sid and get_session(sid) is not None:
        save_vault.autosave_now(sid)
        delete_session(sid)
        cleared = 1
    else:
        cleared = 0
    return {"ok": True, "cleared_sessions": cleared, "active_sessions": active_session_count()}


_ONCE_TRANSCENDENT_REQUEST = Path(__file__).resolve().parent / "data" / "once_transcendent.request"
_ONCE_TRANSCENDENT_SPENT = Path(__file__).resolve().parent / "data" / "once_transcendent.spent"


def _once_transcendent_armed() -> bool:
    """True only for the single start requested by the one-shot command file."""
    if _ONCE_TRANSCENDENT_SPENT.exists():
        return False
    return _ONCE_TRANSCENDENT_REQUEST.is_file()


def _mark_once_transcendent_spent() -> None:
    try:
        _ONCE_TRANSCENDENT_SPENT.parent.mkdir(parents=True, exist_ok=True)
        _ONCE_TRANSCENDENT_SPENT.write_text("used\n", encoding="utf-8")
    except Exception:
        log.debug("once transcendent spent marker failed", exc_info=True)
    try:
        _ONCE_TRANSCENDENT_REQUEST.unlink(missing_ok=True)
    except Exception:
        log.debug("once transcendent request clear failed", exc_info=True)


def _transcendent_on_league(session: Any) -> Optional[dict[str, Any]]:
    from app.sim_engine.entities.player import display_rating, player_current_ovr_01

    league = getattr(getattr(session, "sim", None), "league", None)
    for block in getattr(league, "development_leagues", None) or []:
        for team in block.get("teams") or []:
            for player in team.get("players") or []:
                if not getattr(player, "is_transcendent", False):
                    continue
                ident = getattr(player, "identity", None)
                overall = int(round(display_rating(player_current_ovr_01(player))))
                potential = 0
                ratings = getattr(player, "ratings", None)
                if isinstance(ratings, dict):
                    try:
                        potential = int(round(float(ratings.get("dev_potential") or 0)))
                    except (TypeError, ValueError):
                        potential = 0
                return {
                    "name": str(getattr(ident, "name", "") or ""),
                    "position": str(getattr(getattr(ident, "position", None), "value", "") or ""),
                    "overall": overall,
                    "potential": potential,
                    "league": str(block.get("league_code") or ""),
                }
    return None


@app.post("/api/franchise/start")
def post_franchise_start(body: FranchiseStartBody, background_tasks: BackgroundTasks) -> Any:
    force_transcendent = _once_transcendent_armed()
    if force_transcendent:
        os.environ["NHL_FORCE_TRANSCENDENT"] = "1"
    try:
        if body.challenge.startswith("c_") and not body.new_club:
            # A community challenge brings its own club, and its players are the real ones.
            from services.challenge_maker import find as find_challenge

            body.team_query, body.player_universe = find_challenge(body.challenge)["club"], "real_nhl"
        session = franchise_sim.start_franchise(
            team_query=body.team_query,
            head_coach_name=body.head_coach_name,
            coach_archetype=body.coach_archetype,
            seed=body.seed,
            games_per_team=body.games_per_team,
            season_start_year=body.season_start_year,
            injuries_enabled=bool(body.injuries_enabled),
            player_universe=str(getattr(body, "player_universe", None) or "generated"),
            warm_draft_cache=False,
            new_club=body.new_club,
        )
        transcendent = None
        if force_transcendent and _transcendent_on_league(session) is None:
            from app.sim_engine.league_hierarchy_bootstrap import prepare_draft_class_for_season

            prepare_draft_class_for_season(
                session.sim.league,
                session.sim.rng,
                season_year=int(getattr(session, "season_calendar_year", 0) or 0),
            )
        if force_transcendent:
            transcendent = _transcendent_on_league(session)
            if transcendent and int(transcendent.get("overall") or 0) == 99:
                _mark_once_transcendent_spent()
        try:
            from services.franchise_command import adopt_pending

            adopt_pending(session)
        except Exception:
            log.debug("franchise command adopt failed", exc_info=True)
        if body.player_universe == "real_nhl" and not body.new_club:
            from services.challenge_maker import note_book

            note_book(session)
        if body.new_club:
            from services.expansion_club import begin as begin_expansion

            begin_expansion(session, start=True, look=str(body.new_club.get("look") or ""))
        elif body.challenge:
            from services.challenges import begin as begin_challenge

            begin_challenge(session, body.challenge)
        elif body.fantasy_draft:
            from services.fantasy_draft import begin as begin_fantasy_draft

            begin_fantasy_draft(session)
    except ValueError as e:
        log.warning("POST /api/franchise/start validation: %s", e)
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error_type": "franchise_start_validation",
                "message": str(e),
            },
        )
    except Exception as e:
        log.error("POST /api/franchise/start failed: %s", e)
        log.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error_type": "franchise_start_failed",
                "message": str(e),
            },
        )
    finally:
        if force_transcendent:
            os.environ.pop("NHL_FORCE_TRANSCENDENT", None)
    try:
        from services import game_rules, save_updates, save_vault

        game_rules.stamp_new(session)
        save_updates.stamp_new(session)
        save_session(session)
        save_vault.note_change(session.session_id)
    except Exception as e:
        log.error("POST /api/franchise/start save_session failed: %s", e)
        log.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error_type": "franchise_start_save_failed",
                "message": str(e),
            },
        )
    state = franchise_sim.build_state_payload(session, include_heavy=False)
    # Warm the draft board after the response is sent: started inside start_franchise,
    # the warm thread held the GIL/import lock and delayed this reply by several seconds.
    background_tasks.add_task(franchise_sim._schedule_draft_class_cache_warm, session)
    try:
        from services.award_history import warm_user_team_landings

        background_tasks.add_task(warm_user_team_landings, session)
    except Exception:
        log.debug("landing warm not scheduled", exc_info=True)
    log.info(
        "POST /api/franchise/start ok session_id=%s schedule_slots=%s",
        session.session_id,
        len(getattr(session, "schedule", None) or []),
    )
    payload: dict[str, Any] = {"ok": True, "session_id": session.session_id, "state": state}
    if force_transcendent:
        payload["transcendent"] = transcendent
    return payload


@app.get("/api/franchise/session")
def get_franchise_session_probe(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Always-200 existence check so boot probes do not show up as console 404s."""
    sid = str(x_franchise_session or "").strip()
    if not sid:
        return {"ok": True, "exists": False}
    return {"ok": True, "exists": get_session(sid) is not None}


@app.get("/api/franchise/state")
def get_franchise_state(
    crisis_tick: int = Query(default=0, alias="crisis_tick"),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return franchise_sim.build_state_payload_safe(s, include_heavy=False, crisis_tick=bool(crisis_tick))


@app.get("/api/franchise/crisis")
def get_franchise_crisis(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Lightweight trade-demand timer sync — avoids full GET /state every 2s."""
    s = _session_or_404(x_franchise_session)
    from services.trade_demand_engine import build_trade_demand_crisis_payload  # noqa: WPS433

    return {
        "trade_demand_crisis": build_trade_demand_crisis_payload(s, tick_timers=True),
        "stats_revision": int(getattr(s, "_stats_revision", 0) or 0),
        "narrative_revision": int(getattr(s, "_narrative_revision", 0) or 0),
    }


@app.get("/api/franchise/narrative")
def get_franchise_narrative(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.franchise_sim import get_cached_narrative_universe_payload, _narrative_cache_revision  # noqa: WPS433

    s = _session_or_404(x_franchise_session)
    return {
        "narrative_revision": _narrative_cache_revision(s),
        "narrative_universe": get_cached_narrative_universe_payload(s),
    }


@app.get("/api/franchise/puckgpt")
def get_puckgpt(
    q: str = "",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.puckgpt.engine import ask

    s = _session_or_404(x_franchise_session)
    return json_safe(ask(s, q))


@app.post("/api/franchise/dev/sim-years")
def post_dev_sim_years(body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    """Dev: build a test save with N full seasons in the background (saved each season)."""
    import importlib

    import services.dev_sim_years as dsy

    if not dsy.progress().get("running"):
        dsy = importlib.reload(dsy)  # dev tool: pick up edits without a server restart
    b = body or {}
    return dsy.start(years=max(1, min(10, int(b.get("years") or 5))), team=str(b.get("team") or "Toronto"),
                     universe=str(b.get("universe") or "generated"), seed=int(b.get("seed") or 2025),
                     resume=str(b.get("resume") or ""))


@app.get("/api/franchise/dev/sim-years")
def get_dev_sim_years() -> dict[str, Any]:
    from services.dev_sim_years import progress

    return progress()


@app.get("/api/franchise/puckgpt/stream")
def get_puckgpt_stream(
    q: str = "",
    x_franchise_session: Optional[str] = Header(default=None),
):
    """NDJSON lines (sent as text/event-stream so gzip leaves it unbuffered): the classic engine's instant read, then the local AI's reply token by token."""
    import json as _json

    from fastapi.responses import StreamingResponse
    from services.json_safe import json_safe
    from services.puckgpt.engine import stream_ask

    s = _session_or_404(x_franchise_session)

    def _gen():
        try:
            for ev in stream_ask(s, q):
                yield _json.dumps(json_safe(ev), default=str) + "\n"
        except Exception as exc:  # never leave the client hanging
            yield _json.dumps({"type": "error", "message": str(exc)[:200]}) + "\n"

    return StreamingResponse(_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/franchise/puckgpt/llm/warm")
def post_puckgpt_llm_warm() -> dict[str, Any]:
    from services.puckgpt import llm

    return llm.warm()


@app.get("/api/franchise/puckgpt/llm-status")
def get_puckgpt_llm_status() -> dict[str, Any]:
    from services.puckgpt import llm

    return llm.status(force=True)


@app.post("/api/franchise/puckgpt/llm/pull")
def post_puckgpt_llm_pull() -> dict[str, Any]:
    from services.puckgpt import llm

    return llm.start_pull()


@app.get("/api/franchise/puckgpt/llm/pull")
def get_puckgpt_llm_pull() -> dict[str, Any]:
    from services.puckgpt import llm

    return llm.pull_progress()


@app.post("/api/franchise/puckgpt/llm")
def post_puckgpt_llm(body: dict[str, Any] = Body(default=None)) -> dict[str, Any]:
    from services.puckgpt import llm

    b = body or {}
    return llm.save_config(
        enabled=b.get("enabled") if "enabled" in b else None,
        model=b.get("model") or None,
    )


@app.get("/api/franchise/stats-central")
def get_franchise_stats_central(
    scope: str = "regular_season",
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> Any:
    """Stats Central payload. ``scope=playoffs`` returns the same shape for the postseason.
    ``X-Compact: 1`` sends repeated lists once, listed in ``_aliases``."""
    from fastapi.responses import Response as _Resp

    s = _session_or_404(x_franchise_session)
    sc = "playoffs" if str(scope or "").lower() in ("playoffs", "playoff", "postseason") else "regular_season"
    return _Resp(
        content=franchise_sim.get_cached_stats_central_json(s, scope=sc, compact=wants_compact(x_compact)),
        media_type="application/json",
    )


@app.get("/api/franchise/stats-central/trends")
def get_franchise_stats_trends(
    scope: str = "regular_season",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Recent form for every club and player, from this season's stored box scores."""
    from app.sim_engine.franchise.serialization import get_trends_payload  # noqa: WPS433
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(get_trends_payload(s, "playoffs" if str(scope or "").lower().startswith("playoff") else "regular_season"))


@app.get("/api/franchise/draft-class/detail")
def get_franchise_draft_class_detail(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    sim = s.sim
    return franchise_sim.get_cached_draft_class_detail_payload(s, sim)


@app.get("/api/franchise/draft-class/prospect/{prospect_id}/profile")
def get_franchise_draft_prospect_profile(
    prospect_id: str,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    sim = s.sim
    profile = franchise_sim.get_draft_prospect_profile_payload(s, sim, prospect_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Prospect not found on the active draft board")
    return {"prospect_id": str(prospect_id), "profile": profile}


@app.get("/api/franchise/state/heavy")
def get_franchise_state_heavy(
    include_roster_browser: bool = True,
    include_draft_class_rankings: bool = True,
    include_draft_class_hud: bool = True,
    include_nhl_calendar_full: bool = False,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Build only the requested heavy domains — do not compute unused board/roster work."""
    s = _session_or_404(x_franchise_session)
    sim = s.sim
    out: dict[str, Any] = {
        "session_id": str(getattr(s, "session_id", "") or ""),
        "stats_revision": int(getattr(s, "_stats_revision", 0) or 0),
        "prospect_revision": int(getattr(s, "_prospect_revision", 0) or 0),
    }
    if include_roster_browser and not (
        include_draft_class_rankings or include_draft_class_hud or include_nhl_calendar_full
    ):
        # The common call (Rosters, Lines, hub warm): splice the cached, pre-serialized roster
        # browser in — no rebuild, no re-encoding 20 MB through FastAPI per request.
        import json as _json
        from fastapi.responses import Response as _Resp

        rb_bytes = franchise_sim.get_cached_roster_browser_json(s, sim, str(getattr(s, "user_team_id", "") or ""))
        if getattr(s, "_growth_needs_save", False):
            s._growth_needs_save = False
            save_session(s)
        head = _json.dumps(out, separators=(",", ":"))[:-1]
        return _Resp(content=head.encode("utf-8") + b',"roster_browser":' + rb_bytes + b"}", media_type="application/json")
    draft_only = (
        not include_roster_browser
        and not include_nhl_calendar_full
        and (include_draft_class_rankings or include_draft_class_hud)
    )
    if draft_only:
        # Draft Class open: splice the cached, pre-serialized board in — no re-encoding
        # ~7 MB through FastAPI on every request once the background warm has finished.
        import json as _json
        from fastapi.responses import Response as _Resp

        draft_board = franchise_sim.get_cached_draft_class_rankings(s, sim)
        parts = [
            b'{"session_id":',
            _json.dumps(out["session_id"]).encode("utf-8"),
            b',"stats_revision":',
            str(int(out["stats_revision"])).encode("ascii"),
            b',"prospect_revision":',
            str(int(out["prospect_revision"])).encode("ascii"),
        ]
        if include_draft_class_rankings:
            parts.extend(
                [
                    b',"draft_class_rankings":',
                    franchise_sim.get_cached_draft_class_rankings_json(s, sim),
                ]
            )
        if include_draft_class_hud:
            user_team = getattr(s, "team_by_id", {}).get(str(getattr(s, "user_team_id", "") or ""))
            hud = franchise_sim.get_cached_draft_class_hud(
                s,
                user_team,
                {},
                [],
                (draft_board or {}).get("entries"),
            )
            parts.extend([b',"draft_class_hud":', franchise_sim.fast_json_bytes(hud)])
        parts.append(b"}")
        return _Resp(content=b"".join(parts), media_type="application/json")
    if include_roster_browser:
        out["roster_browser"] = franchise_sim.get_cached_roster_browser(
            s, sim, str(getattr(s, "user_team_id", "") or "")
        )
        if getattr(s, "_growth_needs_save", False):
            s._growth_needs_save = False
            save_session(s)
    draft_board = None
    if include_draft_class_rankings or include_draft_class_hud:
        draft_board = franchise_sim.get_cached_draft_class_rankings(s, sim)
    if include_draft_class_rankings:
        out["draft_class_rankings"] = draft_board or {}
    if include_draft_class_hud:
        user_team = getattr(s, "team_by_id", {}).get(str(getattr(s, "user_team_id", "") or ""))
        out["draft_class_hud"] = franchise_sim.get_cached_draft_class_hud(
            s,
            user_team,
            {},
            [],
            (draft_board or {}).get("entries"),
        )
    if include_nhl_calendar_full:
        out["nhl_calendar_full"] = franchise_sim._get_cached_nhl_calendar_full(s, full=True)
        out["nhl_calendar_full_complete"] = True
    return out


@app.get("/api/franchise/league-operations")
def get_franchise_league_operations(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    from services.league_operations import get_cached_league_operations_payload

    return {"league_operations": get_cached_league_operations_payload(s)}


@app.get("/api/franchise/governance")
def get_franchise_governance(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Board of Governors: current meeting, rulebook, franchise values, relocation/expansion."""
    from services.json_safe import json_safe
    from services.league_governance import build_governance_payload, ensure_franchise_values, sync_governance_to_league

    s = _session_or_404(x_franchise_session)
    sync_governance_to_league(s)
    ensure_franchise_values(s)
    return json_safe({"governance": build_governance_payload(s)})


class SystemsSetBody(BaseModel):
    category: str
    option: str


@app.get("/api/franchise/notifications")
def get_franchise_notifications(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Alert settings (pop-up / ticker / off, overall and per kind) and the ticker feed."""
    from services.notification_prefs import payload

    return payload(_session_or_404(x_franchise_session))


@app.post("/api/franchise/notifications")
def post_franchise_notifications(body: dict[str, Any] = Body(default={}), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.notification_prefs import set_prefs

    s = _session_or_404(x_franchise_session)
    out = set_prefs(s, mode=(body or {}).get("mode"), cats=(body or {}).get("cats"),
                    call_ups=(body or {}).get("call_ups"))
    save_session(s)
    return out


@app.get("/api/franchise/systems")
def get_franchise_systems(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """On-ice systems: your choices, team fit per option, who fits, league-wide best fits."""
    from services.json_safe import json_safe
    from services.systems_service import systems_payload

    s = _session_or_404(x_franchise_session)
    return json_safe(systems_payload(s))


@app.post("/api/franchise/systems")
def post_franchise_systems(body: SystemsSetBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.systems_service import set_system

    s = _session_or_404(x_franchise_session)
    try:
        out = set_system(s, body.category, body.option)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/systems/option")
def get_franchise_systems_option(
    category: str = "",
    option: str = "",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Preview one system option: your fits (with the skills behind them) and the league's best."""
    from services.json_safe import json_safe
    from services.systems_service import option_detail

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(option_detail(s, category, option))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/franchise/systems/line-fit")
def get_franchise_systems_line_fit(
    ids: str = "",
    unit: str = "fwd",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """League-wide best fits next to the given players (chemistry + your systems)."""
    from services.json_safe import json_safe
    from services.systems_service import line_fit

    s = _session_or_404(x_franchise_session)
    return json_safe(line_fit(s, [x for x in ids.split(",") if x], unit=unit))


@app.get("/api/franchise/future-draft-boards")
def get_franchise_future_draft_boards(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Top-30 boards for the next three draft classes: tier tags, not ratings."""
    from app.sim_engine.generation.youth_pipeline import _upcoming, ensure_future_classes, future_board
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    league = getattr(getattr(s, "sim", None), "league", None)
    if league is None:
        raise HTTPException(status_code=400, detail="No league loaded")
    ensure_future_classes(league, int(getattr(s, "season_calendar_year", 0) or 0))
    d0 = _upcoming(league)
    meta = getattr(league, "youth_class_meta", None) or {}
    classes = []
    for dy in (d0 + 1, d0 + 2, d0 + 3):
        m = meta.get(dy) or {}
        board = future_board(league, dy, 30)
        tags: dict[str, int] = {}
        for r in board:
            if r.get("tag"):
                tags[r["tag"]] = tags.get(r["tag"], 0) + 1
        classes.append({
            "draft_year": dy, "years_out": dy - d0, "board": board, "tag_counts": tags,
            # Class strength is a scouting read: certain only a year out.
            "strength_read": (m.get("strength") if dy - d0 == 1 else ("early read: " + str(m.get("strength") or "unknown"))),
        })
    return json_safe({"upcoming_draft_year": d0, "classes": classes})


@app.get("/api/franchise/governance/fa-class")
def get_franchise_governance_fa_class(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """League-wide upcoming free agents (UFA + RFA) for the Board of Governors."""
    from services.fa_class import build_fa_class
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(build_fa_class(s))


@app.post("/api/franchise/governance/vote")
def post_franchise_governance_vote(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.league_governance import cast_vote

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        out = cast_vote(s, str(b.get("proposal_id") or ""), str(b.get("vote") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        franchise_sim.invalidate_session_payload_caches(s, "governance_vote")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    save_session(s)
    return json_safe(out)


@app.post("/api/franchise/governance/lobby")
def post_franchise_governance_lobby(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.league_governance import lobby_proposal

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        payload = lobby_proposal(s, str(b.get("proposal_id") or ""), str(b.get("side") or "yes"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe({"governance": payload})


@app.post("/api/franchise/governance/expansion-protection")
def post_franchise_expansion_protection(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Save the user's expansion-draft protection list (7F / 3D / 1G)."""
    from services.json_safe import json_safe
    from services.league_governance import build_governance_payload, set_expansion_protection, set_expansion_schedule

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        if b.get("schedule_every") is not None:
            set_expansion_schedule(s, int(b.get("schedule_every") or 0))
        if b.get("player_ids") is not None or b.get("scheme"):
            set_expansion_protection(s, [str(x) for x in (b.get("player_ids") or [])], scheme=b.get("scheme"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe({"governance": build_governance_payload(s)})


@app.get("/api/franchise/team-identity")
def get_franchise_team_identity(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Every club's playing identity (style, traits, what it hunts for)."""
    from services.team_identity_service import team_identity_payload

    s = _session_or_404(x_franchise_session)
    return team_identity_payload(s)


# ---------------------------------------------------------------- Franchise Identity + Legacy Hall
# Everything below reads one slice of session.legacy (services/legacy_hall.py); none of it is
# attached to /api/franchise/state, which only carries a ~300-byte identity block.
def _legacy_team(s: Any, team_id: Optional[str]) -> str:
    tid = str(team_id or s.user_team_id)
    if tid not in (s.team_by_id or {}):
        raise HTTPException(status_code=404, detail="Unknown team")
    return tid


def _legacy_user_team(s: Any, team_id: Optional[str]) -> str:
    tid = _legacy_team(s, team_id)
    if tid != str(s.user_team_id):
        raise HTTPException(status_code=403, detail="You can only change your own franchise")
    return tid


@app.get("/api/franchise/identity")
def get_franchise_identity(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import identity_payload

    s = _session_or_404(x_franchise_session)
    return json_safe(identity_payload(s, _legacy_team(s, team_id)))


@app.post("/api/franchise/identity/rebrand")
def post_franchise_rebrand(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Validate the whole proposal, then append one identity version (or nothing)."""
    from services.json_safe import json_safe
    from services.legacy_hall import rebrand

    s = _session_or_404(x_franchise_session)
    b = body or {}
    tid = _legacy_user_team(s, b.get("team_id"))
    out = rebrand(s, tid, b.get("identity") or {}, reason=str(b.get("reason") or ""), request_id=b.get("request_id"))
    if not out.get("ok"):
        raise HTTPException(status_code=422, detail={"errors": out.get("errors") or []})
    save_session(s)
    return json_safe(out)


@app.post("/api/franchise/identity/unveil")
def post_franchise_identity_unveil(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Design Studio save: rebrand plus a fan grade and merch buzz."""
    from services.json_safe import json_safe
    from services.legacy_hall import unveil

    s = _session_or_404(x_franchise_session)
    b = body or {}
    tid = _legacy_user_team(s, b.get("team_id"))
    out = unveil(s, tid, b.get("identity") or {}, list(b.get("slots") or []), str(b.get("occasion") or ""))
    if not out.get("ok"):
        raise HTTPException(status_code=422, detail={"errors": out.get("errors") or []})
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/outdoor-games")
def get_franchise_outdoor_games(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.outdoor_games import payload

    s = _session_or_404(x_franchise_session)
    return json_safe(payload(s))


@app.post("/api/franchise/identity/validate")
def post_franchise_identity_validate(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.legacy_hall import validate_identity

    _session_or_404(x_franchise_session)
    _, errs = validate_identity((body or {}).get("identity") or {})
    return {"ok": not errs, "errors": errs}


@app.post("/api/franchise/identity/preset")
def post_franchise_identity_preset(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import save_preset

    s = _session_or_404(x_franchise_session)
    b = body or {}
    out = save_preset(s, _legacy_user_team(s, b.get("team_id")), str(b.get("name") or ""), b.get("uniform") or {})
    if not out.get("ok"):
        raise HTTPException(status_code=422, detail={"errors": out.get("errors") or []})
    save_session(s)
    return json_safe(out)


@app.post("/api/franchise/identity/philosophy")
def post_franchise_philosophy(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import set_philosophy

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        out = set_philosophy(s, _legacy_user_team(s, b.get("team_id")), str(b.get("philosophy") or ""))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/identity/captaincy")
def get_franchise_captaincy(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import captain_candidates, current_captains, reconcile_captaincy

    s = _session_or_404(x_franchise_session)
    tid = _legacy_team(s, team_id)
    reconcile_captaincy(s)
    return json_safe({**current_captains(s, tid), **captain_candidates(s, tid, limit=99)})


@app.post("/api/franchise/identity/captaincy")
def post_franchise_captaincy(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import appoint_captaincy

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        out = appoint_captaincy(s, _legacy_user_team(s, b.get("team_id")), b.get("captain_id"), list(b.get("alternate_ids") or []))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/captain-choice")
def get_captain_choice(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services import captain_choice
    from services.json_safe import json_safe

    return json_safe(captain_choice.options(_session_or_404(x_franchise_session)))


@app.post("/api/franchise/captain-choice")
def post_captain_choice(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Name this season's captain; an empty captain_id starts the season without one."""
    from services import captain_choice
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        out = captain_choice.decide(s, b.get("captain_id") or None, list(b.get("alternate_ids") or []))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    save_session(s)
    return json_safe({**out, "state": franchise_sim.build_state_payload_safe(s, include_heavy=False)})


@app.get("/api/franchise/identity/brand")
def get_franchise_brand(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Jersey sales book, brand grade, league merch table and the 50 brand hooks."""
    from services.json_safe import json_safe
    from services.legacy_hall import brand_payload

    s = _session_or_404(x_franchise_session)
    return json_safe(brand_payload(s, _legacy_team(s, team_id)))


@app.post("/api/franchise/identity/brand/preview")
def post_franchise_brand_preview(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Projected jersey sales for a draft look (Studio), without saving anything."""
    from services.json_safe import json_safe
    from services.legacy_hall import brand_preview

    s = _session_or_404(x_franchise_session)
    b = body or {}
    return json_safe(brand_preview(s, _legacy_team(s, b.get("team_id")), b.get("identity") or {}))


@app.get("/api/franchise/player/{player_id}/awards")
def get_player_awards_history(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Dossier awards: real NHL trophies (NHL API, fetched once and cached) + awards won in this save."""
    from services.award_history import player_awards_history
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(player_awards_history(s, player_id))
    except Exception as e:
        log.exception("player awards history failed for %s", player_id)
        return json_safe(
            {
                "player_id": str(player_id),
                "found": False,
                "save_awards": [],
                "nhl_awards": [],
                "nhl_status": "unavailable",
                "career_seasons": [],
                "career_totals": {},
                "trophy_count": 0,
                "note": str(e),
            }
        )


@app.get("/api/franchise/player/{player_id}/career")
def get_player_career_history(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Dossier career: real NHL season lines from the NHL API landing (lazy, cached on the player)."""
    from services.award_history import player_career_history
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(player_career_history(s, player_id, fetch=True))
    except Exception as e:
        log.exception("player career history failed for %s", player_id)
        return json_safe(
            {
                "found": False,
                "player_id": str(player_id),
                "career_seasons": [],
                "career_totals": {},
                "status": "error",
                "error": str(e),
            }
        )


@app.get("/api/franchise/storylines/rankings")
def get_storyline_rankings(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Player rankings boards (best, worst, tallest, most important...) with the numbers behind each spot."""
    from services.json_safe import json_safe
    from services.player_rankings import build_rankings

    s = _session_or_404(x_franchise_session)
    return json_safe(build_rankings(s, team_id=team_id or None))


@app.get("/api/franchise/storylines/cards")
def get_storyline_cards(team_id: Optional[str] = None, pos: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Hot or Not, player cards: value, wins and every part of the game, by position."""
    from services.json_safe import json_safe
    from services.player_card import boards

    return json_safe(boards(_session_or_404(x_franchise_session), team_id or None, pos))


@app.get("/api/franchise/player/{player_id}/card")
def get_player_card(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """One man's card: percentiles at his position, wins, and what he is worth next to what he is paid."""
    from services.json_safe import json_safe
    from services.player_card import card

    return json_safe(card(_session_or_404(x_franchise_session), player_id))


@app.get("/api/franchise/life-stories")
def get_life_stories(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Your players' lives: running storylines, moods, wants and fears."""
    from services.json_safe import json_safe
    from services.life_wants import payload

    s = _session_or_404(x_franchise_session)
    return json_safe(payload(s))


@app.get("/api/franchise/player/{player_id}/life")
def get_player_life(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """One man's life: his storyline, mood, career year and the chapters behind him."""
    from services.json_safe import json_safe
    from services.career_years import player_life

    return json_safe(player_life(_session_or_404(x_franchise_session), player_id))


@app.get("/api/franchise/legacy/living")
def get_living_history(page: str = "pulse", team_id: Optional[str] = None, player_id: Optional[str] = None,
                       x_franchise_session: Optional[str] = Header(default=None)):
    from services.json_safe import json_safe
    from services.legacy_views import profile, view
    s = _session_or_404(x_franchise_session)
    return json_safe(profile(s, player_id) if player_id else view(s, _legacy_team(s, team_id), page))


@app.post("/api/franchise/legacy/ceremony")
def schedule_legacy_ceremony(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)):
    from services.legacy_living import schedule
    s = _session_or_404(x_franchise_session)
    try:
        result = schedule(s, _legacy_user_team(s, body.get("team_id")), body)
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    save_session(s)
    return result


@app.get("/api/franchise/legacy/franchise")
def get_legacy_franchise(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import franchise_eras, franchise_summary

    s = _session_or_404(x_franchise_session)
    tid = _legacy_team(s, team_id)
    return json_safe({**franchise_summary(s, tid), "eras": franchise_eras(s, tid)})


@app.get("/api/franchise/legacy/league")
def get_legacy_league(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import league_overview

    return json_safe(league_overview(_session_or_404(x_franchise_session)))


@app.get("/api/franchise/legacy/season/{season}")
def get_legacy_season(season: int, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import season_view

    return json_safe(season_view(_session_or_404(x_franchise_session), season))


@app.get("/api/franchise/legacy/player/{player_id}")
def get_legacy_player(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import player_dossier

    return json_safe(player_dossier(_session_or_404(x_franchise_session), player_id))


@app.get("/api/franchise/legacy/leaders")
def get_legacy_leaders(stat: str = "pts", scope: str = "career", team_id: Optional[str] = None, position: Optional[str] = None,
                       limit: int = Query(default=25, le=100), offset: int = Query(default=0, ge=0),
                       x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import leaders

    s = _session_or_404(x_franchise_session)
    return json_safe(leaders(s, stat=stat, scope=scope, team_id=team_id, position=position, limit=limit, offset=offset))


@app.get("/api/franchise/legacy/drafts")
def get_legacy_drafts(season: Optional[int] = None, team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import draft_history

    return json_safe(draft_history(_session_or_404(x_franchise_session), season=season, team_id=team_id))


@app.get("/api/franchise/legacy/trades")
def get_legacy_trades(team_id: Optional[str] = None, limit: int = Query(default=30, le=100), offset: int = Query(default=0, ge=0),
                      x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import trade_history

    return json_safe(trade_history(_session_or_404(x_franchise_session), team_id=team_id, limit=limit, offset=offset))


@app.get("/api/franchise/legacy/rivalries")
def get_legacy_rivalries(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import rivalries

    return json_safe(rivalries(_session_or_404(x_franchise_session), team_id))


@app.get("/api/franchise/films")
def get_films(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.season_film import shelf

    return json_safe(shelf(_session_or_404(x_franchise_session)))


@app.get("/api/franchise/films/{season}")
def get_film(season: int, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.season_film import film

    try:
        return json_safe(film(_session_or_404(x_franchise_session), season))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No film for that season.") from exc


@app.post("/api/franchise/films/{season}/voice")
def post_film_voice(season: int, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.season_film import narrate

    try:
        return narrate(_session_or_404(x_franchise_session), season)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No film for that season.") from exc


@app.get("/api/franchise/legacy/timeline")
def get_legacy_timeline(team_id: Optional[str] = None, type: Optional[str] = None, limit: int = Query(default=40, le=100),
                        offset: int = Query(default=0, ge=0), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import timeline

    return json_safe(timeline(_session_or_404(x_franchise_session), team_id=team_id, ev_type=type, limit=limit, offset=offset))


@app.get("/api/franchise/legacy/trivia")
def get_legacy_trivia(team_id: Optional[str] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import trivia

    s = _session_or_404(x_franchise_session)
    return json_safe(trivia(s, _legacy_team(s, team_id)))


@app.post("/api/franchise/legacy/repair")
def post_legacy_repair(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Rebuild trade copies and draft classes from their sources. Never rewrites season rows or careers."""
    from services.json_safe import json_safe
    from services.legacy_hall import repair_legacy

    s = _session_or_404(x_franchise_session)
    out = repair_legacy(s)
    save_session(s)
    return json_safe(out)


@app.post("/api/franchise/legacy/retire-number")
def post_legacy_retire_number(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.legacy_hall import retire_number

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        out = retire_number(s, _legacy_user_team(s, b.get("team_id")), str(b.get("player_id") or ""), int(b.get("number")))
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/cap-growth")
def get_franchise_cap_growth(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """F11: why the cap is moving (factor breakdown), its history, and the TV deal table."""
    from services.cap_growth_model import tv_deal_options
    from services.json_safe import json_safe
    from services.league_operations import build_league_operations_payload

    s = _session_or_404(x_franchise_session)
    ops = build_league_operations_payload(s) or {}
    cap = ops.get("cap") or {}
    return json_safe({
        "ok": True,
        "salary_cap": cap.get("salary_cap"),
        "projected_salary_cap": cap.get("projected_salary_cap"),
        "projection_source": cap.get("cap_projection_source"),
        "model": cap.get("cap_growth_model") or {},
        "history": list(getattr(s, "cap_growth_history", None) or [])[-10:],
        "tv_deal": tv_deal_options(s),
    })


@app.post("/api/franchise/tv-deal")
def post_franchise_tv_deal(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """F11: sign the national TV deal when the 10-year negotiation is open."""
    from services.cap_growth_model import choose_tv_deal, tv_deal_options
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        deal = choose_tv_deal(s, str((body or {}).get("option") or ""))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    try:
        from services.league_operations import invalidate_league_ops_cache

        invalidate_league_ops_cache(s)
    except Exception:
        pass
    save_session(s)
    return json_safe({"ok": True, "deal": deal, "tv_deal": tv_deal_options(s)})


@app.get("/api/franchise/contract-office")
def get_franchise_contract_office(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.contract_economy import get_cached_contract_office

    s = _session_or_404(x_franchise_session)
    office = get_cached_contract_office(s)
    if str(getattr(s, "phase", "") or "") == "offseason" and str(getattr(s, "offseason_stage", "") or "") == "re_sign":
        # The re-sign desk has its own list. After a reload the bare office lost the players whose rights you hold.
        from services.franchise_offseason import _prepare_resign_payload

        try:
            return {**office, "re_sign": _prepare_resign_payload(s, force=False)["re_sign"]}
        except Exception:
            _swallowed_log.exception("re-sign desk payload failed")
    return office


@app.get("/api/franchise/contracts/upcoming-free-agents")
def get_franchise_upcoming_free_agents(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Next July's free agents league-wide, and who already extended / re-signed."""
    from services.contract_economy import build_upcoming_free_agents
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(build_upcoming_free_agents(s))


@app.get("/api/franchise/free-agents/{player_id}")
def get_franchise_free_agent_detail(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.contract_economy import build_free_agent_detail

    s = _session_or_404(x_franchise_session)
    return build_free_agent_detail(s, player_id)


def _sync_user_lines_after_roster_change(s: Any, reason: str) -> Optional[dict[str, Any]]:
    """Departed players leave their Edit Lines slot open (flagged); arrivals drop into open slots."""
    try:
        from services.lineup_integrity import reconcile_user_lineup

        report = reconcile_user_lineup(s, auto_fill=False, reason=reason)
        franchise_sim._log_lineup_integrity(s, report, reason=reason)
        return report
    except Exception:
        log.exception("lineup sync after %s failed", reason)
        return None


# Contract actions that add or remove a player from the NHL roster.
_ROSTER_CHANGING_CONTRACT_ACTIONS = {"sign-free-agent", "waive", "bury", "buyout", "sign-elc", "submit-elc-offer", "match-offer-sheet"}
# These leave the lines alone but change who is listed, or the deal shown beside him.
_ROSTER_SHOWING_CONTRACT_ACTIONS = {"re-sign", "offer", "qualify-rfa", "release-rights", "prospect-rights", "offer-sheet",
                                    "decline-offer-sheet", "arbitration-file", "arbitration-settle", "arbitration-room"}


def _contract_action_route(action: str, body: dict[str, Any], session_header: Optional[str]) -> dict[str, Any]:
    from services.contract_economy import handle_contract_action

    payload = body or {}
    s = _session_or_404(session_header)
    result = handle_contract_action(s, action, payload)
    status = str(result.get("status") or "")
    evaluate_only = bool(payload.get("evaluate_only")) or status == "evaluated"
    read_only = evaluate_only or action in ("preview-elc-offer", "evaluate-elc")

    # Previews must not persist or rebuild negotiation/office side-effects.
    if read_only:
        from services.contract_economy import get_cached_contract_office

        result["office"] = get_cached_contract_office(s)
        return result

    if action in _ROSTER_CHANGING_CONTRACT_ACTIONS:
        _sync_user_lines_after_roster_change(s, f"contract_{action}")
        franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")
    elif action in _ROSTER_SHOWING_CONTRACT_ACTIONS:
        franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")

    save_session(s)
    # One office rebuild for the action — resign reuses get_cached_contract_office
    # instead of build_contract_office + a second forced rebuild.
    try:
        s._cached_contract_office_payload = None
        s._cached_fa_desk = None
        s.resign_payload = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.franchise_offseason import _prepare_resign_payload
        resign = _prepare_resign_payload(s, force=False)
        result["re_sign"] = resign.get("re_sign") or resign.get("contracts")
        result["contracts"] = result["re_sign"]
        save_session(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if action in ("sign-elc", "prospect-rights", "submit-elc-offer"):
        try:
            from services.franchise_offseason import _run_prospect_rights_stage

            # Mid-season signings refresh the desk without running the June deadline / CPU pass.
            in_window = str(getattr(s, "phase", "") or "") in ("offseason", "post_cup")
            rights = _run_prospect_rights_stage(s, force=True, light=not in_window)
            result["prospect_rights"] = rights.get("prospect_rights")
            save_session(s)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    from services.contract_economy import get_cached_contract_office

    office = get_cached_contract_office(s)
    result["office"] = office
    if action in ("waive", "bury"):
        _attach_fresh_popups(s, result)
    return result


@app.post("/api/franchise/contracts/offer")
def post_contract_offer(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("offer", body, x_franchise_session)


@app.post("/api/franchise/contracts/re-sign")
def post_contract_resign(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("re-sign", body, x_franchise_session)


@app.post("/api/franchise/contracts/sign-free-agent")
def post_contract_sign_fa(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("sign-free-agent", body, x_franchise_session)


@app.post("/api/franchise/contracts/qualify-rfa")
def post_contract_qualify_rfa(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("qualify-rfa", body, x_franchise_session)


@app.post("/api/franchise/contracts/release-rights")
def post_contract_release_rights(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("release-rights", body, x_franchise_session)


@app.post("/api/franchise/contracts/buyout")
def post_contract_buyout(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("buyout", body, x_franchise_session)


@app.post("/api/franchise/contracts/waive")
def post_contract_waive(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("waive", body, x_franchise_session)


@app.post("/api/franchise/contracts/bury")
def post_contract_bury(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("bury", body, x_franchise_session)


@app.get("/api/franchise/roster/moves")
def get_roster_moves(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.roster_moves import available_roster_moves

    s = _session_or_404(x_franchise_session)
    return available_roster_moves(s, player_id)


def _attach_fresh_popups(s: Any, result: dict[str, Any]) -> None:
    """Moves that resolve on the spot (waiver claims/clears) post their alert now;
    send it back with the response so the UI shows it without waiting for a sim tick."""
    try:
        from services.franchise_sim import _popups_with_cards

        result["pending_ui_popups"] = _popups_with_cards(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


@app.post("/api/franchise/roster/move")
def post_roster_move(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.roster_moves import execute_roster_move
    from services.franchise_sim import build_state_payload

    s = _session_or_404(x_franchise_session)
    result = execute_roster_move(s, body or {})
    if result.get("ok"):
        try:
            s._cached_roster_browser_payload = None
            s._roster_epoch = int(getattr(s, "_roster_epoch", 0) or 0) + 1
        except Exception:
            pass
        save_session(s)
        try:
            result["state"] = build_state_payload(s)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        _attach_fresh_popups(s, result)
    return result


@app.get("/api/franchise/negotiation/meetings/{player_id}")
def get_negotiation_meetings(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.negotiation_meetings import meeting_options

    s = _session_or_404(x_franchise_session)
    return meeting_options(s, player_id)


@app.post("/api/franchise/negotiation/meetings")
def post_negotiation_meeting(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.negotiation_meetings import run_meeting

    s = _session_or_404(x_franchise_session)
    b = body or {}
    result = run_meeting(s, str(b.get("player_id") or ""), str(b.get("kind") or ""), str(b.get("option") or ""))
    if result.get("ok"):
        save_session(s)
    return result


@app.get("/api/franchise/international")
def get_international_hub(season: Optional[int] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.international_tournaments import hub_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(hub_payload(s, season))


@app.get("/api/franchise/stats-central/summer-tourneys")
def get_stats_central_summer_tourneys(season: Optional[int] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Stats Central · Summer tourneys: IIHF Worlds + U15-U18 results for a season."""
    from services.international_tournaments import summer_tourneys_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(summer_tourneys_payload(s, season))


@app.get("/api/franchise/international/{tournament_id}")
def get_international_tournament(tournament_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.international_tournaments import tournament_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(tournament_payload(s, tournament_id))


@app.get("/api/franchise/cap-plot/{player_id}")
def get_cap_plot_options(player_id: str, mode: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.cap_plot import options
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(options(s, player_id, mode=str(mode or "")))


@app.post("/api/franchise/cap-plot/execute")
def post_cap_plot_execute(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.cap_plot import execute
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        res = execute(s, str(b.get("player_id") or ""), dict(b.get("plan") or {}), bool(b.get("confirm")), mode=str(b.get("mode") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe(res)


@app.get("/api/debug/spotrac-probe")
def get_spotrac_probe(team: str = "OTT", year: int = 2025) -> dict[str, Any]:
    """Try each Spotrac download method the importer uses (no disk cache) and report what came back."""
    import time as _t
    import urllib.error

    from services import real_nhl_contracts as rc

    slug = rc._spotrac_team_slug(team) or "ottawa-senators"
    url = f"https://www.spotrac.com/nhl/{slug}/yearly/_/year/{int(year)}"
    out: dict[str, Any] = {"url": url, "methods": {}}
    for name, getter in (("python_urllib", rc._urllib_get), ("curl", rc._curl_get)):
        t0 = _t.time()
        row: dict[str, Any] = {}
        try:
            html = getter(url, 35)
            parsed = rc._parse_yearly_team_html(html, int(year))
            row = {"ok": bool(parsed), "bytes": len(html), "has_table": "dataTable-active" in html, "parsed_players": len(parsed),
                   "sample": {k: parsed[k].get("aav_m") for k in list(parsed)[:4]},
                   "blocked_markers": [m for m in ("cf-chl", "challenge-platform", "Just a moment", "Access denied", "captcha") if m in html]}
        except urllib.error.HTTPError as e:
            row = {"ok": False, "error": f"HTTP {e.code}: {e.reason}"}
        except Exception as e:  # noqa: BLE001
            row = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        row["seconds"] = round(_t.time() - t0, 2)
        out["methods"][name] = row
    out["last_import_errors"] = dict(list(rc.LAST_FETCH_ERRORS.items())[:6])
    return out


@app.get("/api/franchise/war-room")
def get_war_room(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.war_room import payload

    return json_safe(payload(_session_or_404(x_franchise_session)))


@app.post("/api/franchise/war-room")
def post_war_room(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.war_room import act, payload

    s = _session_or_404(x_franchise_session)
    try:
        res = act(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe({**res, "room": payload(s)})


@app.post("/api/franchise/draft-night")
def post_draft_night(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.draft_night import act, payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        res = act(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if (body or {}).get("what") == "voice":      # listening changes nothing
        return json_safe(res)
    save_session(s)
    return json_safe({**res, "night": payload(s)})


@app.get("/api/franchise/gm-office")
def get_gm_office(
    tab: str = "deals",
    team_id: str = "",
    player_id: str = "",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.gm_powers import build_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(build_payload(s, tab, team_id=team_id, player_id=player_id))


@app.post("/api/franchise/gm-office/action")
def post_gm_office_action(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.gm_powers import run_action
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        res = run_action(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if (body or {}).get("do") not in ("try", "tape", "load"):   # only looking changes nothing, and a goal tape is saved with the game
        save_session(s)
    return json_safe(res)


@app.get("/api/franchise/espionage")
def get_espionage_room(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.espionage import room_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(room_payload(s))


@app.post("/api/franchise/espionage/hire")
def post_espionage_hire(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.espionage import hire
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        res = hire(s, str(b.get("team_id") or ""), str(b.get("asset") or ""))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe(res)


@app.post("/api/franchise/espionage/audit")
def post_espionage_audit(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.espionage import audit
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        res = audit(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe(res)


@app.get("/api/franchise/command")
def get_franchise_command(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.franchise_command import payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(payload(s))


@app.post("/api/franchise/command")
def post_franchise_command(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Slider changes apply to the save at once. body: {values:{id:v}} | {preset} | {randomize} | {reset}."""
    from services import franchise_command as fc
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        if b.get("reset"):
            res = fc.set_values(s, {}, preset="NHL Standard", replace=True)
        elif b.get("preset"):
            res = fc.apply_preset(s, str(b.get("preset")))
        elif b.get("randomize"):
            res = fc.randomize(s, float(b.get("intensity") or 0.5))
        else:
            res = fc.set_values(s, dict(b.get("values") or {}))
    except fc.SeasonLocked as e:
        raise HTTPException(status_code=423, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return json_safe(res)


@app.post("/api/franchise/save")
def post_franchise_save(body: dict[str, Any] = Body(default={}), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.franchise_command import save_to_disk
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(save_to_disk(s, str((body or {}).get("name") or "")))
    except Exception as e:
        log.error("save failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Save failed: {e}") from e


@app.get("/api/franchise/saves")
def get_franchise_saves() -> dict[str, Any]:
    from services.franchise_command import list_saves

    return {"ok": True, "saves": list_saves()}


@app.post("/api/franchise/load")
def post_franchise_load(background_tasks: BackgroundTasks, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    from services import save_vault

    b = body or {}
    try:
        s, note = save_vault.open_save(str(b.get("slot") or ""), str(b.get("copy") or ""), str(b.get("rules") or "keep"))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        log.error("load failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Load failed: {e}") from e
    save_session(s)
    save_vault.note_saved(s.session_id)
    background_tasks.add_task(franchise_sim._schedule_draft_class_cache_warm, s)
    return {"ok": True, "session_id": s.session_id, **note}


@app.post("/api/franchise/autosave")
def post_franchise_autosave(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services import save_vault

    _session_or_404(x_franchise_session)
    return {"ok": True, "save": save_vault.autosave_now(str(x_franchise_session))}


@app.post("/api/franchise/saves/delete")
def post_franchise_save_delete(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    from services import save_vault

    return {"ok": True, "saves": save_vault.remove(str((body or {}).get("slot") or ""), str((body or {}).get("franchise") or ""))}


@app.post("/api/franchise/saves/rename")
def post_franchise_save_rename(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    from services import save_vault

    try:
        return {"ok": True, "saves": save_vault.rename(str((body or {}).get("slot") or ""), str((body or {}).get("name") or ""))}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/franchise/new-sim")
def post_franchise_new_sim(body: dict[str, Any] = Body(default={}), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Stage (or clear) this save's sliders for the next Begin Franchise."""
    from services.franchise_command import stage_new_sim

    carry = bool((body or {}).get("carry_sliders"))
    s = get_session(x_franchise_session) if (carry and x_franchise_session) else None
    return stage_new_sim(s, carry)


@app.get("/api/franchise/disaster-draft")
def get_disaster_draft(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.disaster_draft import draft_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(draft_payload(s))


@app.post("/api/franchise/disaster-draft/pick")
def post_disaster_draft_pick(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.disaster_draft import auto_finish, make_pick
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    res = auto_finish(s) if b.get("auto") else make_pick(s, str(b.get("player_id") or ""))
    save_session(s)
    return json_safe(res)


@app.get("/api/franchise/challenges")
def get_challenges() -> dict[str, Any]:
    from services.challenges import catalogue

    return catalogue()


@app.get("/api/franchise/challenges/rosters")
def get_challenge_rosters() -> dict[str, Any]:
    from services.challenge_maker import book

    return book()


@app.post("/api/franchise/challenges")
def post_challenges(body: dict[str, Any]) -> Any:
    from services.challenge_maker import BadChallenge, act

    try:
        return act(body or {})
    except BadChallenge as e:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(e)})


@app.get("/api/franchise/challenge-run")
def get_challenge_run(x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.challenges import payload

    return {"challenge": payload(_session_or_404(x_franchise_session))}


@app.post("/api/franchise/challenge-run")
def post_challenge_run(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.challenges import act

    try:
        return act(_session_or_404(x_franchise_session), body or {})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(e)})


@app.get("/api/franchise/challenges/roll")
def get_rolled_challenge(level: int = 3, seed: str = "") -> Any:
    from services.challenge_rules import unroll
    from services.challenges import house_card

    c = unroll(f"r_{level}_{seed}")
    return {"challenge": house_card(c)} if c else JSONResponse(status_code=400, content={"ok": False, "message": "That is not a challenge."})


@app.get("/api/franchise/new-club")
def get_new_club_options() -> dict[str, Any]:
    from services.expansion_club import options

    return options()


@app.get("/api/franchise/series-room")
def get_series_room(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.series_room import payload

    return {"room": payload(_session_or_404(x_franchise_session))}


@app.post("/api/franchise/series-room")
def post_series_room(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.series_room import act

    s = _session_or_404(x_franchise_session)
    try:
        return act(s, body)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"message": str(e)})


@app.get("/api/franchise/arbitration-room")
def get_arbitration_room(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.arbitration_room import payload

    try:
        return {"room": payload(_session_or_404(x_franchise_session), player_id)}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"message": str(e)})


@app.post("/api/franchise/arbitration-room")
def post_arbitration_room(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    return _contract_action_route("arbitration-room", body, x_franchise_session)


@app.get("/api/franchise/expansion-draft")
def get_expansion_draft(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.expansion_club import payload
    from services.json_safe import json_safe

    return json_safe(payload(_session_or_404(x_franchise_session)))


@app.post("/api/franchise/expansion-draft")
def post_expansion_draft(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.expansion_club import act
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        res = act(s, body or {})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(e)})
    save_session(s)
    return json_safe(res)


@app.get("/api/franchise/fantasy-draft")
def get_fantasy_draft(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.fantasy_draft import payload
    from services.json_safe import json_safe

    return json_safe(payload(_session_or_404(x_franchise_session)))


@app.post("/api/franchise/fantasy-draft")
def post_fantasy_draft(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> Any:
    from services.fantasy_draft import act
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        res = act(s, body or {})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(e)})
    save_session(s)
    return json_safe(res)


@app.get("/api/franchise/waivers")
def get_waiver_wire(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.waivers import waiver_wire_payload

    s = _session_or_404(x_franchise_session)
    return waiver_wire_payload(s)


@app.post("/api/franchise/waivers/claim")
def post_waiver_claim(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.waivers import set_user_claim

    s = _session_or_404(x_franchise_session)
    b = body or {}
    result = set_user_claim(s, str(b.get("player_id") or b.get("playerId") or ""), bool(b.get("claim", True)))
    if result.get("ok"):
        save_session(s)
    return result


@app.post("/api/franchise/contracts/offer-sheet")
def post_contract_offer_sheet(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("offer-sheet", body, x_franchise_session)


@app.post("/api/franchise/contracts/match-offer-sheet")
def post_contract_match_offer_sheet(
    body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)
) -> dict[str, Any]:
    return _contract_action_route("match-offer-sheet", body, x_franchise_session)


@app.post("/api/franchise/contracts/decline-offer-sheet")
def post_contract_decline_offer_sheet(
    body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)
) -> dict[str, Any]:
    return _contract_action_route("decline-offer-sheet", body, x_franchise_session)


@app.post("/api/franchise/contracts/arbitration-file")
def post_contract_arbitration_file(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("arbitration-file", body, x_franchise_session)


@app.post("/api/franchise/contracts/arbitration-settle")
def post_contract_arbitration_settle(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("arbitration-settle", body, x_franchise_session)


@app.post("/api/franchise/contracts/sign-elc")
def post_contract_sign_elc(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("sign-elc", body, x_franchise_session)


@app.post("/api/franchise/contracts/prospect-rights")
def post_contract_prospect_rights(
    body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)
) -> dict[str, Any]:
    return _contract_action_route("prospect-rights", body, x_franchise_session)


@app.post("/api/franchise/contracts/evaluate-elc")
def post_contract_evaluate_elc(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    return _contract_action_route("evaluate-elc", body, x_franchise_session)


@app.post("/api/franchise/contracts/preview-elc-offer")
def post_contract_preview_elc_offer(
    body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)
) -> dict[str, Any]:
    return _contract_action_route("preview-elc-offer", body, x_franchise_session)


@app.post("/api/franchise/contracts/submit-elc-offer")
def post_contract_submit_elc_offer(
    body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)
) -> dict[str, Any]:
    return _contract_action_route("submit-elc-offer", body, x_franchise_session)


@app.get("/api/franchise/lines")
def get_franchise_lines(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return {"ok": True, "lines": dict(getattr(s, "lines", None) or {})}


@app.post("/api/franchise/lines")
def post_franchise_lines(
    body: dict[str, Any] = Body(...),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        result = franchise_sim.save_franchise_lines(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_session(s)
    result["lineup_gaps"] = franchise_sim._even_strength_lineup_gaps(s)
    return result


@app.get("/api/franchise/wjc/archive")
def get_wjc_archive(year: int, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """A finished World Juniors, whole: bracket, results, rosters, stats, medals."""
    from services.wjc_tournament import archived_tournament

    found = archived_tournament(_session_or_404(x_franchise_session), year)
    if found is None:
        raise HTTPException(status_code=404, detail="That tournament was played before full records were kept.")
    return found


@app.get("/api/franchise/history/last-season")
def get_last_season_history(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Previous season's standings, analytics (xG, PDO, luck) and award winners."""
    from services.season_carryover import last_season_payload

    return last_season_payload(_session_or_404(x_franchise_session))


@app.get("/api/franchise/prospect-rights/desk")
def get_franchise_prospect_rights_desk(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Sign drafted prospects (ELCs) any time of year, not only at the post-draft stage."""
    from services.franchise_offseason import build_in_season_prospect_rights

    s = _session_or_404(x_franchise_session)
    return build_in_season_prospect_rights(s)


@app.get("/api/franchise/ahl/ledger")
def get_franchise_ahl_ledger(season: Optional[int] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """AHL standings + skater/goalie stats (game-by-game AHL league sim)."""
    from services.ahl_league import build_ahl_ledger_payload, sync_ahl_to_date

    s = _session_or_404(x_franchise_session)
    sync_ahl_to_date(s)
    return build_ahl_ledger_payload(s, season)


@app.get("/api/franchise/lines/hub")
def get_franchise_lines_hub(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Lines screen numbers: season stats, unit on-ice results, next opponent, PP/PK %, goalie usage."""
    from services.lines_hub import build_lines_hub

    return build_lines_hub(_session_or_404(x_franchise_session))


@app.get("/api/franchise/lines/view")
def get_franchise_team_lines_view(
    team_id: str,
    level: str = "nhl",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Read-only lines for any club (NHL or AHL) — scouting view from Edit Lines."""
    from services.team_lines_view import build_team_lines_view

    s = _session_or_404(x_franchise_session)
    try:
        return build_team_lines_view(s, team_id, level)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/franchise/europe")
def get_franchise_europe(league: str = "KHL", watch: str = "signable", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.euro_leagues import build_europe_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    out = build_europe_payload(s, league=league, watch=watch)
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/echl/ledger")
def get_franchise_echl_ledger(season: Optional[int] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.echl_league import build_echl_ledger_payload, sync_echl_season
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        sync_echl_season(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    out = build_echl_ledger_payload(s, season)
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/europe/ledger")
def get_franchise_europe_ledger(league: str = "KHL", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.euro_leagues import build_euro_ledger_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    out = build_euro_ledger_payload(s, league=league)
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/europe/player/{player_id}")
def get_franchise_europe_player(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.euro_leagues import build_europe_player_payload
    from services.json_safe import json_safe

    return json_safe(build_europe_player_payload(_session_or_404(x_franchise_session), player_id))


@app.post("/api/franchise/europe/release")
def post_franchise_europe_release(body: dict[str, Any] = Body(...), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.euro_leagues import request_release
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    res = request_release(s, str((body or {}).get("player_id") or ""))
    save_session(s)
    return json_safe(res)


@app.get("/api/franchise/ahl/lines")
def get_franchise_ahl_lines(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.ahl_league import build_ahl_lines_payload

    return build_ahl_lines_payload(_session_or_404(x_franchise_session))


@app.post("/api/franchise/farm/deal")
def post_franchise_farm_deal(body: dict[str, Any] = Body(default_factory=dict), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Re-sign desk: one farm player gets an AHL deal, a two-way deal, or is let go."""
    from services.farm_desk import farm_deal
    from services.franchise_offseason import _prepare_resign_payload
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    if str(getattr(s, "offseason_stage", "") or "") != "re_sign":
        raise HTTPException(status_code=422, detail="Farm deals are signed during the re-sign phase.")
    try:
        message = farm_deal(s, str((body or {}).get("player_id") or ""), str((body or {}).get("action") or ""), int((body or {}).get("years") or 1))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    out = {"ok": True, "message": message, "re_sign": _prepare_resign_payload(s, force=True)["re_sign"]}
    save_session(s)
    return json_safe(out)


@app.post("/api/franchise/ahl/development")
def post_franchise_ahl_development(body: dict[str, Any] = Body(default_factory=dict), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.ahl_league import set_ahl_development

    s = _session_or_404(x_franchise_session)
    try:
        out = set_ahl_development(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_session(s)
    return out


@app.post("/api/franchise/ahl/leadership")
def post_franchise_ahl_leadership(body: dict[str, Any] = Body(default_factory=dict), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.ahl_league import set_ahl_leaders

    s = _session_or_404(x_franchise_session)
    try:
        out = set_ahl_leaders(s, str((body or {}).get("captain_id") or ""), list((body or {}).get("alternate_ids") or []))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_session(s)
    return out


@app.post("/api/franchise/ahl/lines")
def post_franchise_ahl_lines(body: dict[str, Any] = Body(default_factory=dict), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.ahl_league import reset_user_ahl_lines, save_user_ahl_lines

    s = _session_or_404(x_franchise_session)
    try:
        out = reset_user_ahl_lines(s) if body.get("auto") else save_user_ahl_lines(s, body.get("lines") or {})
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    save_session(s)
    return out


@app.post("/api/franchise/lines/auto-fill")
def post_franchise_lines_auto_fill(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Fill open even-strength slots with the best healthy extras (Edit Lines / sim gate helper)."""
    s = _session_or_404(x_franchise_session)
    result = franchise_sim.auto_fill_user_lines(s)
    save_session(s)
    return result


@app.get("/api/franchise/game/{game_id}")
def get_franchise_game(game_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    box = get_franchise_game_detail(s, game_id)
    if not box:
        raise HTTPException(status_code=404, detail="Game not found or recap not available for this save.")
    return {"game": box}


@app.get("/api/franchise/box-score/{game_id}")
def get_franchise_box_score(game_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Compact box score for one finished game. Every season stays in the book."""
    from app.sim_engine.franchise.serialization import get_box_score_payload  # noqa: WPS433

    s = _session_or_404(x_franchise_session)
    box = get_box_score_payload(s, game_id)
    if not box:
        raise HTTPException(status_code=404, detail="No box score stored for this game.")
    return {"box_score": box}


@app.get("/api/franchise/player/{player_id}/game-log")
def get_franchise_player_game_log(
    player_id: str,
    season: Optional[int] = Query(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Per-game lines, season totals by scope, ledger analytics and WJC history for one player."""
    from app.sim_engine.franchise.serialization import get_player_game_log_payload  # noqa: WPS433

    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(get_player_game_log_payload(s, player_id, season))
    except Exception as e:
        log.exception("player game log failed for %s", player_id)
        sy = int(getattr(s, "season_calendar_year", 0) or 0)
        want = int(season) if season else sy
        season_label = f"{want}-{str(want + 1)[-2:]}" if want > 1900 else ""
        return json_safe(
            {
                "player_id": str(player_id),
                "season": want,
                "season_label": season_label,
                "seasons": [],
                "is_goalie": False,
                "games": [],
                "totals": {},
                "season_ledger": {},
                "wjc": [],
                "error": str(e),
            }
        )


@app.get("/api/franchise/records")
def get_franchise_box_records(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Single-game record books kept from stored box scores."""
    s = _session_or_404(x_franchise_session)
    return {"records": dict(getattr(s, "box_score_records", None) or {})}


@app.post("/api/franchise/chemistry/preview")
def post_franchise_chemistry_preview(
    body: dict[str, Any] = Body(...),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Score an unsaved lineup with the real chemistry model (nothing is saved)."""
    s = _session_or_404(x_franchise_session)
    try:
        return franchise_sim.preview_franchise_chemistry(s, body or {})
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/api/franchise/chemistry")
def get_franchise_chemistry(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_franchise_chemistry_report(s)


def _post_franchise_advance_impl(
    body: Optional[FranchiseAdvanceBody] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    s._result_first = bool(body is not None and body.background)
    from services.player_tracking_sim import has_open_live_game

    b = body or FranchiseAdvanceBody()
    mode = (b.mode or "day").strip().lower()
    allowed = {"day", "days", "game", "games", "season", "next_game", "to_date"}
    if mode not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode {b.mode!r}; use one of: {', '.join(sorted(allowed))}",
        )
    if mode == "to_date" and not b.target_iso:
        raise HTTPException(status_code=400, detail="mode 'to_date' requires target_iso (YYYY-MM-DD).")

    # The regular season is over and round 1 has not started: hold the date. Every press used to
    # burn a spring day, so a GM could be in late May before the first playoff game.
    if str(getattr(s, "phase", "") or "") == "playoff_ready":
        return {
            "step": {"status": "playoff_ready", "stopped_reason": "playoff_ready", "stop_message": "", "message": "The regular season is over. Start round 1."},
            "state": franchise_sim.build_state_payload_safe(s, include_heavy=False),
        }

    simple_one_day = mode == "day" and int(b.count) == 1

    # A game left half-watched used to refuse every later sim. Simming on means "finish it": play it out from
    # where it stood, keep that score, then carry on with whatever was asked for.
    finished_live = None
    if has_open_live_game(str(x_franchise_session or "")):
        from services.player_tracking_sim import finish_open_live_game

        finished_live = finish_open_live_game(s, str(x_franchise_session or ""))
    if finished_live:
        left = int(b.count) - 1 if mode in ("day", "days") else None
        if simple_one_day or mode in ("next_game", "game") or left == 0 or (mode == "games" and int(b.count) == 1):
            state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
            return {"step": {**(finished_live.get("day_result") or {}), "finished_live_game": finished_live["score"]}, "state": state}
        if left is not None or mode == "games":
            b = b.model_copy(update={"count": int(b.count) - 1})

    # A sim the GM starts with holes in his saved lines (send-down, trade, incomplete
    # save) stops here so the UI can route to Edit Lines — unless he chose auto-fill.
    # A sim the GM started himself (auto-resolve) fills open slots instead of
    # bouncing off the lineup gate and closing the overlay with no explanation.
    lineup_block = franchise_sim.user_lineup_advance_gate(
        s,
        auto_fill=bool(b.auto_fill_lines) or bool(b.auto_resolve),
    )
    if lineup_block is not None:
        save_session(s)
        return {"step": lineup_block, "state": franchise_sim.build_state_payload_safe(s, include_heavy=False)}

    try:
        if mode == "next_game":
            step = advance_franchise_to_next_user_game(
                s,
                auto_resolve_decisions=bool(b.auto_resolve),
            )
        elif mode == "to_date":
            step = franchise_sim.advance_franchise_to_date(
                s,
                target_iso=str(b.target_iso),
                auto_resolve_decisions=bool(b.auto_resolve),
            )
        elif simple_one_day and b.auto_resolve:
            # Calendar / quick advance: same light bulk path as multi-day sims (~seconds, not minutes).
            step = advance_franchise_bulk(
                s,
                mode="days",
                count=1,
                auto_resolve_decisions=True,
            )
        elif simple_one_day:
            step = advance_franchise_day(s)
        else:
            step = advance_franchise_bulk(
                s,
                mode=mode,
                count=int(b.count),
                auto_resolve_decisions=bool(b.auto_resolve),
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        # Surface sim crashes as JSON (not a dropped socket → Axios "Network Error").
        log.exception("POST /api/franchise/advance failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Advance failed: {e}") from e

    # Safe payload: never fail after a long sim, and skip building multi‑MB calendars.
    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    if isinstance(step, dict):
        if step.get("bulk"):
            if int(step.get("steps_completed") or 0) > 0 and not step.get("stopped_by_user"):
                try:
                    snapshot_draft_rank_prev(s, s.sim, defer=True)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
        elif step.get("status") == "ok":
            try:
                snapshot_draft_rank_prev(s, s.sim)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        save_session(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"step": step, "state": state}


@app.post("/api/franchise/advance")
def post_franchise_advance(
    body: Optional[FranchiseAdvanceBody] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services import sim_jobs
    from services.sim_guard import waiting_sim

    if body is not None and body.background:
        _session_or_404(x_franchise_session)
        for _ in range(3):
            job_id = sim_jobs.start(
                str(x_franchise_session),
                lambda: _post_franchise_advance_impl(body=body, x_franchise_session=x_franchise_session),
            )
            if job_id is not None:
                return {"job_id": job_id, "status": "running"}
            # Double click, or the page was refreshed mid-sim: follow the sim that is running. It can finish
            # between the two calls; then the slot is free and the next round starts this one.
            job_id = sim_jobs.running(str(x_franchise_session))
            if job_id is not None:
                return {"job_id": job_id, "status": "running", "joined": True}
        raise HTTPException(status_code=409, detail="A sim is already running for this franchise.")

    with waiting_sim(x_franchise_session, sim_jobs.WAIT_FOR_SLOT_SEC) as owned:
        if not owned:
            raise HTTPException(status_code=409, detail="A sim is already running for this franchise.")
        return _post_franchise_advance_impl(body=body, x_franchise_session=x_franchise_session)


@app.get("/api/franchise/advance/result")
def get_franchise_advance_result(
    job_id: str,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Answer of a background sim. Safe to ask again: the result stays until the next sim."""
    from services import sim_jobs

    job = sim_jobs.get(str(x_franchise_session or ""), job_id)
    if job is None:
        raise HTTPException(status_code=410, detail="That sim is no longer on the server.")
    if job["status"] == "running":
        return {"status": "running", "progress": franchise_sim.peek_sim_progress(x_franchise_session)}
    if job["status"] == "failed":
        raise HTTPException(status_code=int(job["code"] or 500), detail=job["error"])
    return {"status": "done", **(job["result"] or {})}


@app.post("/api/franchise/advance/stop")
async def post_franchise_advance_stop(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Ask the running bulk sim to stop at the next day boundary (no-op when nothing is running)."""
    s = _session_or_404(x_franchise_session)
    requested = franchise_sim.request_sim_stop(s)
    return {"ok": True, "stop_requested": bool(requested), "progress": franchise_sim.get_sim_progress(s)}


@app.get("/api/franchise/advance/progress")
async def get_franchise_advance_progress(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Cheap progress snapshot (day X of Y, current date) for the sim overlay."""
    from services import sim_jobs

    snap = franchise_sim.peek_sim_progress(x_franchise_session)
    if snap:
        snap["job_id"] = sim_jobs.running(str(x_franchise_session or ""))
        return snap
    s = _session_or_404(x_franchise_session)
    return franchise_sim.get_sim_progress(s)


@app.post("/api/franchise/playoffs/enter")
def post_franchise_enter_playoffs(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        step = enter_franchise_playoffs(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    state = franchise_sim.build_state_payload(s, include_heavy=False)
    save_session(s)
    return {"step": step, "state": state}


@app.get("/api/franchise/playoffs/preview")
def get_franchise_playoff_preview(
    high: str,
    low: str,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Series Hype Panel: storyline, odds and key matchups for one series."""
    from services.playoff_preview import build_preview

    s = _session_or_404(x_franchise_session)
    try:
        return build_preview(s, high, low)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Series preview failed: {e}") from e


@app.get("/api/franchise/playoffs/stats")
def get_franchise_playoff_stats(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Stats Central playoff tab: skater + goalie playoff lines and team series records."""
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    league = getattr(getattr(s, "sim", None), "league", None)
    teams = {str(getattr(t, "team_id", None) or getattr(t, "id", "")): t for t in list(getattr(league, "teams", None) or [])}
    cur_team: dict[str, str] = {}
    for tid, t in teams.items():
        for p in list(getattr(t, "roster", None) or []) + list(getattr(t, "ahl_roster", None) or []):
            cur_team[str(getattr(p, "id", "") or "")] = tid

    def _abbr(tid: str) -> str:
        t = teams.get(str(tid))
        return str(getattr(t, "abbr", None) or getattr(t, "abbreviation", None) or getattr(t, "name", None) or tid)

    skaters, goalies = [], []
    for pid, raw in dict(getattr(s, "playoff_player_stats", None) or {}).items():
        if not isinstance(raw, dict) or int(raw.get("gp") or 0) <= 0:
            continue
        r = {k: v for k, v in raw.items() if not isinstance(v, (dict, list))}
        tid = str(r.get("team_id") or cur_team.get(str(pid)) or "")
        r["team_id"] = tid
        r["team_abbr"] = _abbr(tid)
        gp = max(1, int(r.get("gp") or 0))
        if str(r.get("position") or "").upper().startswith("G"):
            sa = int(r.get("shots_against") or r.get("goalie_shots_against") or 0)
            sv = int(r.get("saves") or max(0, sa - int(r.get("ga") or 0)))
            r["sv_pct"] = round(sv / sa, 3) if sa else None
            r["gaa"] = round(int(r.get("ga") or 0) * 3600 / max(1, int(r.get("toi_sec") or gp * 3600)), 2)
            goalies.append(r)
        else:
            g, a = int(r.get("g") or 0), int(r.get("a") or 0)
            r["pts"] = g + a
            r["p_per_gp"] = round((g + a) / gp, 2)
            r["toi_per_gp_sec"] = int(int(r.get("toi_sec") or 0) / gp)
            skaters.append(r)
    skaters.sort(key=lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0), int(r.get("gp") or 0)))
    goalies.sort(key=lambda r: (-int(r.get("w") or 0), -(r.get("sv_pct") or 0)))

    series = []
    live = getattr(s, "playoff_live", None) or {}
    for row in list(live.get("series") or []):
        if not isinstance(row, dict) or not row.get("team_high_id") or not row.get("team_low_id"):
            continue
        series.append({
            "round": int(row.get("round_index") or 1),
            "high": _abbr(row.get("team_high_id")),
            "low": _abbr(row.get("team_low_id")),
            "high_id": str(row.get("team_high_id")),
            "low_id": str(row.get("team_low_id")),
            "wins_high": int(row.get("wins_high") or 0),
            "wins_low": int(row.get("wins_low") or 0),
            "status": str(row.get("status") or ""),
        })
    return json_safe({
        "skaters": skaters,
        "goalies": goalies,
        "series": series,
        "champion_id": str(getattr(s, "champion_id", "") or ""),
        "champion": _abbr(getattr(s, "champion_id", "") or "") if getattr(s, "champion_id", None) else "",
        "user_team_id": str(getattr(s, "user_team_id", "") or ""),
    })


@app.post("/api/franchise/playoffs/action")
def post_franchise_playoff_action(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_playoffs import handle_playoff_action, slim_live_for_client, json_safe

    s = _session_or_404(x_franchise_session)
    from services.cap_plot import game_over_payload

    if game_over_payload(s):
        raise HTTPException(status_code=409, detail="This save is over: the GM was arrested. Start a new franchise.")
    b = body or {}
    action = str(b.get("action") or b.get("mode") or "").strip()
    if not action:
        raise HTTPException(status_code=400, detail="action is required")
    # A playoff game left half-watched is played out and kept before anything else is simmed.
    from services.player_tracking_sim import finish_open_live_game, has_open_live_game

    if action not in ("mark_intro_seen", "enter", "start") and has_open_live_game(str(x_franchise_session or "")):
        if finish_open_live_game(s, str(x_franchise_session or "")) and action in ("sim_one_game", "sim_game", "play_user_game", "sim_user_game", "advance_day"):
            action = "mark_intro_seen"      # that game was tonight's: nothing more to play
    try:
        result = handle_playoff_action(s, action, b)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Playoff action failed: {e}") from e
    try:
        state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
        if isinstance(state.get("playoff_live"), dict):
            state["playoff_live"] = slim_live_for_client(state["playoff_live"])
        pp = state.get("playoff_payload")
        if isinstance(pp, dict) and isinstance(pp.get("live_state"), dict):
            pp["live_state"] = slim_live_for_client(pp["live_state"])
            # Don't re-send full series copies on every action — client uses playoff_live.
            for key in ("series", "series_list", "first_round", "first_round_matchups", "matchups"):
                pp.pop(key, None)
        # Lines may contain player objects / callables from older saves — keep IDs only.
        if isinstance(state.get("lines"), dict):
            state["lines"] = json_safe(state["lines"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"State build failed after playoffs: {e}") from e
    try:
        save_session(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return json_safe({"ok": True, "result": result, "state": state})


@app.post("/api/franchise/season/advance-phase")
def post_franchise_advance_phase(
    body: Optional[FranchiseAdvancePhaseBody] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    b = body or FranchiseAdvancePhaseBody()
    try:
        step = advance_season_phase(s, target=b.target)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    state = franchise_sim.build_state_payload(s, include_heavy=False)
    save_session(s)
    return {"step": step, "state": state}


@app.post("/api/franchise/offseason/continue")
def post_franchise_offseason_continue(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    from_stage = str(b.get("from_stage") or b.get("stage") or b.get("offseason_stage") or "").strip()
    try:
        step = continue_franchise_offseason(s, from_stage=from_stage or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    try:
        save_session(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # step may include awards/retirements blobs with non-JSON leftovers.
    return _slim_response({"step": step, "state": state}, x_compact, safe=True)


@app.post("/api/franchise/offseason/reopen-stage")
def post_franchise_offseason_reopen_stage(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Step back to Free Agency (or Re-Sign) from a blocked Roster Check."""
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    stage = str(b.get("stage") or b.get("offseason_stage") or "free_agency").strip()
    try:
        step = reopen_franchise_offseason_stage(s, stage)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    try:
        save_session(s)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return json_safe({"step": step, "state": state})


@app.get("/api/franchise/free-agency/desk")
def get_franchise_free_agency_desk(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Free Agency Wire payload for Hub / standalone screen (any season phase)."""
    from services.json_safe import json_safe
    from services.franchise_offseason import build_free_agency_desk

    from services.fa_slim import slim_fa_payload

    s = _session_or_404(x_franchise_session)
    try:
        desk = build_free_agency_desk(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return json_safe(slim_fa_payload(desk))


@app.post("/api/franchise/free-agency/sim-to-season")
def post_franchise_fa_sim_to_season(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.franchise_offseason import sim_free_agency_to_season_start

    s = _session_or_404(x_franchise_session)
    try:
        result = sim_free_agency_to_season_start(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")
    save_session(s)
    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    return _slim_response({**result, "state": state}, x_compact, safe=True)


def _post_franchise_fa_advance_day_impl(
    body: dict[str, Any] = Body(default_factory=dict),
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.franchise_offseason import advance_free_agency_day

    s = _session_or_404(x_franchise_session)
    from services.fa_live_event import is_running

    if is_running(s):
        raise HTTPException(status_code=409, detail="The Free Agent Frenzy is live. Its own clock moves the days.")
    days = int((body or {}).get("days") or (body or {}).get("count") or 1)
    try:
        result = advance_free_agency_day(s, days=days)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")  # offers were answered overnight
    save_session(s)
    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    return _slim_response(__import__("services.fa_slim", fromlist=["x"]).slim_fa_payload({**result, "state": state}), x_compact, safe=True)


@app.post("/api/franchise/free-agency/advance-day")
def post_franchise_fa_advance_day(
    body: dict[str, Any] = Body(default_factory=dict),
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.sim_guard import waiting_sim

    with waiting_sim(x_franchise_session, 45.0) as owned:
        if not owned:
            raise HTTPException(status_code=409, detail="A sim is already running for this franchise.")
        return _post_franchise_fa_advance_day_impl(body=body, x_franchise_session=x_franchise_session, x_compact=x_compact)


def _fa_live_call(session_header: Optional[str], move: Any) -> dict[str, Any]:
    from services.fa_live_event import LiveError
    from services.json_safe import json_safe

    s = _session_or_404(session_header)
    try:
        out = move(s)
    except LiveError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    live = getattr(s, "fa_live", None)
    signed = isinstance(live, dict) and live.pop("user_signed", False)
    if signed or (isinstance(out, dict) and out.get("roster_changed")):
        _sync_user_lines_after_roster_change(s, "fa_live_signing")
        franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")
        s._cached_contract_office_payload = None
        s._cached_fa_desk = None
        out = {**out, "roster_changed": True} if isinstance(out, dict) else out
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/free-agency/live")
def get_franchise_fa_live(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services import fa_live_event as live

    return _fa_live_call(x_franchise_session, live.view)


@app.get("/api/franchise/free-agency/live/pool")
def get_franchise_fa_live_pool(q: str = "", pos: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services import fa_live_event as live

    return _fa_live_call(x_franchise_session, lambda s: live.pool(s, query=q, pos=pos))


@app.post("/api/franchise/free-agency/live/{move}")
def post_franchise_fa_live(
    move: str,
    body: dict[str, Any] = Body(default_factory=dict),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """The Free Agent Frenzy: start, beat (moves the clock), call, bid, trick, whistle, pause."""
    from services import fa_live_event as live

    b = body or {}
    pid = str(b.get("player_id") or "")
    try:
        cap = float(b["max_aav_m"]) if b.get("max_aav_m") is not None else None
        since, years, day = int(b.get("since") or 0), int(b.get("years") or 1), int(b.get("day", -1))
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail="Bad numbers in the request.") from e
    moves = {
        "start": live.start,
        "beat": lambda s: live.beat(s, since=since, skip=bool(b.get("skip")), focus=str(b.get("focus") or ""), day=day),
        "bid": lambda s: live.bid(s, player_id=pid, years=years, punch=str(b.get("punch") or "jab"), max_aav_m=cap),
        "trick": lambda s: live.trick(s, player_id=pid, kind=str(b.get("kind") or "")),
        "whistle": lambda s: live.whistle(s, player_id=pid),
        "call": lambda s: live.call(s, player_id=pid),
        "kid": lambda s: live.sign_kid(s, player_id=pid),
        "pause": lambda s: live.pause(s, on=b.get("on") is not False),
    }
    if move not in moves:
        raise HTTPException(status_code=404, detail="Unknown move.")
    return _fa_live_call(x_franchise_session, moves[move])


@app.post("/api/franchise/contracts/advance-day")
def post_franchise_contracts_advance_day(
    body: dict[str, Any] = Body(default_factory=dict),
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Sim one (or more) days in the exclusive own-FA negotiating window."""
    from services.json_safe import json_safe
    from services.franchise_offseason import advance_contract_negotiation_day

    s = _session_or_404(x_franchise_session)
    days = int((body or {}).get("days") or (body or {}).get("count") or 1)
    try:
        result = advance_contract_negotiation_day(s, days=days)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    return _slim_response({**result, "state": state}, x_compact, safe=True)


@app.post("/api/franchise/next-season/generate")
def post_franchise_generate_next_season(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        step = generate_franchise_next_season(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    state = franchise_sim.build_state_payload_safe(s, include_heavy=False)
    save_session(s)
    return _slim_response({"step": step, "state": state}, x_compact, safe=True)


@app.post("/api/franchise/decision")
def post_franchise_decision(
    body: FranchiseDecisionBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        apply_decision(s, body.decision_id, body.choice_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return {"state": franchise_sim.build_state_payload(s, include_heavy=False)}


@app.post("/api/franchise/storyline/choice")
def post_franchise_storyline_choice(
    body: FranchiseStorylineChoiceBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        apply_storyline_choice(s, body.storyline_id, body.choice_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    franchise_sim.invalidate_session_payload_caches(s, "storyline_choice")
    save_session(s)
    return {"state": franchise_sim.build_state_payload(s, include_heavy=False)}


@app.post("/api/franchise/popup/dismiss")
def post_franchise_popup_dismiss(
    body: FranchisePopupDismissBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    dismiss_franchise_popups(s, list(body.ids or []))
    from services.franchise_sim import _bump_interaction_revision  # noqa: WPS433

    _bump_interaction_revision(s)
    save_session(s)
    return {"ok": True, "dismissed": list(body.ids or [])}


def _note_offer(s: Any, assets: Any, verdict: Any = None, done: bool = False) -> None:
    """The call log on the Trade Desk. It must never get in the way of a deal."""
    try:
        from services.gm_desks_more import note_offer

        note_offer(s, assets, verdict, done)
    except Exception:
        logging.getLogger(__name__).warning("call log skipped", exc_info=True)


@app.post("/api/franchise/trade")
def post_franchise_trade(
    body: FranchiseTradeBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        result = execute_franchise_trade(s, assets_by_team=dict(body.assets_by_team or {}))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    _note_offer(s, body.assets_by_team, done=True)
    _sync_user_lines_after_roster_change(s, "trade")
    franchise_sim.invalidate_session_payload_caches(s, reason="trade_exec")
    save_session(s)
    return {"state": franchise_sim.build_state_payload(s, include_heavy=False), "trade_result": result}


@app.post("/api/franchise/trade/evaluate")
def post_franchise_trade_evaluate(
    body: FranchiseTradeBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    if body.quote and not body.proposal:
        from services.trade_service import quote_franchise_trade

        return {"evaluation": quote_franchise_trade(s, assets_by_team=dict(body.assets_by_team or {}))}
    try:
        evaluation = evaluate_franchise_trade(
            s, assets_by_team=dict(body.assets_by_team or {}), record_rumor_fallout=bool(body.proposal),
        )
        if body.proposal:
            _note_offer(s, body.assets_by_team, evaluation)
            save_session(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"evaluation": evaluation}


@app.post("/api/franchise/trade/find")
def post_franchise_trade_find(
    body: FranchiseTradeFindBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        # GMs answer one canvass per asset every 14 days. Re-running the finder (or asking
        # for "different" trades) inside the same window returns the same answers, so the
        # finder can't be spammed into rolling new deals.
        day = int(getattr(s, "calendar_cursor", 0) or 0)
        window = day // 14
        # The calendar doesn't move during the entry draft, so a day-based window froze
        # every draft-floor canvass on its first answer. Live draft: re-canvass each pick.
        _ds = getattr(s, "draft_state", None) or {}
        draft_tag = (
            f"draft{int(_ds.get('overall_pick') or 0)}"
            if _ds.get("draft_started") and not _ds.get("draft_completed")
            else ""
        )
        # Any completed trade moves assets, so old answers no longer apply.
        try:
            _lg = getattr(getattr(s, "sim", None), "league", None)
            trade_tag = str(len(getattr(_lg, "trade_history", None) or []))
        except Exception:
            trade_tag = ""
        key = "|".join([
            str(body.asset_type or ""), str(body.asset_id or ""), str(body.mode or ""),
            str(body.target_team_id or ""), str(getattr(s, "season_calendar_year", "") or ""), str(window),
            draft_tag, trade_tag,
        ])
        cache = getattr(s, "_trade_finder_window_cache", None)
        if not isinstance(cache, dict):
            cache = {}
        cached = cache.get(key)
        if isinstance(cached, dict):
            out = dict(cached)
            next_day = (window + 1) * 14
            out["cooldown"] = {
                "active": True,
                "days_left": max(1, next_day - day),
                "message": f"Clubs already answered this canvass. New offers in {max(1, next_day - day)} day(s).",
            }
            return out
        res = find_trade_offers(
            s,
            asset_type=body.asset_type,
            asset_id=body.asset_id,
            mode=body.mode,
            target_team_id=body.target_team_id,
            exclude_ids=list(body.exclude_ids or []),
            limit=int(body.limit),
            structures=True,
        )
        if isinstance(res, dict) and res.get("offers") is not None:
            # keep the cache small: only this window's entries
            cache = {k: v for k, v in cache.items() if k.split("|")[5:6] == [str(window)]}
            cache[key] = res
            s._trade_finder_window_cache = cache
        return res
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/franchise/trade/inbound")
def get_franchise_trade_inbound(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.cpu_inbound_offers import inbound_offers_for_ui

    s = _session_or_404(x_franchise_session)
    return {"offers": inbound_offers_for_ui(s), "today": int(getattr(s, "calendar_cursor", 0) or 0)}


class DeadlineDayActionBody(BaseModel):
    action: str = Field(..., min_length=1)
    call_id: Optional[str] = None
    player_id: Optional[str] = None
    team_id: Optional[str] = None


class DeadlineDayTickBody(BaseModel):
    ticks: int = Field(default=1, ge=1, le=12)


class CbaStanceBody(BaseModel):
    issue: str
    stance: str


class CbaActionBody(BaseModel):
    action: str


class LocalTvBody(BaseModel):
    action: str
    bidder: Optional[str] = None
    fee: Optional[float] = None
    term: Optional[int] = None


@app.get("/api/franchise/negotiations")
def get_negotiations(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """The negotiation table: local TV, national TV and the CBA."""
    from services import tv_rights
    from services.cap_growth_model import tv_deal_options
    from services.json_safe import json_safe
    from services.league_governance import cba_payload

    s = _session_or_404(x_franchise_session)
    return json_safe({"local": tv_rights.payload(s), "national": tv_deal_options(s), "cba": cba_payload(s)})


@app.post("/api/franchise/negotiations/local-tv")
def post_local_tv(body: LocalTvBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services import tv_rights
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    signed = None
    try:
        if body.action == "open":
            tv_rights.open_table(s)
        elif body.action == "counter":
            tv_rights.counter(s, str(body.bidder or ""), float(body.fee or 0), int(body.term or 1))
        elif body.action == "squeeze":
            tv_rights.squeeze(s, str(body.bidder or ""))
        elif body.action == "sign":
            signed = tv_rights.sign(s, str(body.bidder or ""))
        else:
            raise ValueError("Unknown action.")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    if signed:
        franchise_sim.invalidate_session_payload_caches(s, reason="tv_deal")
    save_session(s)
    return json_safe({"local": tv_rights.payload(s), "signed": signed})


@app.get("/api/franchise/cba")
def get_franchise_cba(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.league_governance import cba_payload

    return cba_payload(_session_or_404(x_franchise_session))


@app.post("/api/franchise/cba/stance")
def post_franchise_cba_stance(body: CbaStanceBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.league_governance import cba_set_stance

    s = _session_or_404(x_franchise_session)
    try:
        out = cba_set_stance(s, body.issue, body.stance)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return out


@app.post("/api/franchise/cba/action")
def post_franchise_cba_action(body: CbaActionBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.league_governance import cba_action

    s = _session_or_404(x_franchise_session)
    try:
        out = cba_action(s, body.action)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    franchise_sim.invalidate_session_payload_caches(s, reason="cba_action")
    save_session(s)
    return out


@app.get("/api/franchise/season-hub")
def get_franchise_season_hub(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Season Timeline hub: where you are, what's next, and everything waiting on you."""
    from services.user_season_alerts import build_season_hub

    s = _session_or_404(x_franchise_session)
    return build_season_hub(s)


@app.get("/api/franchise/deadline-day")
def get_franchise_deadline_day(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Deadline Day war room: clock, phone lines, insider feed, block and shopping list."""
    from services.trade_service import deadline_day_payload

    s = _session_or_404(x_franchise_session)
    return deadline_day_payload(s)


@app.post("/api/franchise/deadline-day/start")
def post_franchise_deadline_day_start(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.trade_service import deadline_day_start

    s = _session_or_404(x_franchise_session)
    out = deadline_day_start(s)
    save_session(s)
    return out


@app.post("/api/franchise/deadline-day/tick")
def post_franchise_deadline_day_tick(
    body: Optional[DeadlineDayTickBody] = None,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.trade_service import deadline_day_tick

    s = _session_or_404(x_franchise_session)
    out = deadline_day_tick(s, ticks=int((body.ticks if body else 1) or 1))
    franchise_sim.invalidate_session_payload_caches(s, reason="deadline_day_tick")
    save_session(s)
    return out


@app.post("/api/franchise/deadline-day/skip")
def post_franchise_deadline_day_skip(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.trade_service import deadline_day_skip

    s = _session_or_404(x_franchise_session)
    out = deadline_day_skip(s)
    franchise_sim.invalidate_session_payload_caches(s, reason="deadline_day_skip")
    save_session(s)
    return {"deadline_day": out, "state": franchise_sim.build_state_payload(s, include_heavy=False)}


class DeadlineDeskProposeBody(BaseModel):
    partner_id: str
    give: list[dict[str, Any]] = Field(default_factory=list)
    get: list[dict[str, Any]] = Field(default_factory=list)
    execute: bool = False


class TradeTalkBody(BaseModel):
    team_id: str
    tactic: str
    player_id: Optional[str] = None


@app.get("/api/franchise/trade-talk/{team_id}")
def get_trade_talk(team_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.gm_powers import trade_talk_payload

    return trade_talk_payload(_session_or_404(x_franchise_session), team_id)


@app.post("/api/franchise/trade-talk")
def post_trade_talk(body: TradeTalkBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.gm_powers import trade_talk_action

    s = _session_or_404(x_franchise_session)
    try:
        out = trade_talk_action(s, body.team_id, body.tactic, body.player_id or "")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return out


@app.get("/api/franchise/deadline-day/desk")
def get_franchise_deadline_day_desk(team_id: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.trade_service import deadline_day_desk

    return deadline_day_desk(_session_or_404(x_franchise_session), team_id)


@app.post("/api/franchise/deadline-day/propose")
def post_franchise_deadline_day_propose(body: DeadlineDeskProposeBody, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.trade_service import deadline_day_propose

    s = _session_or_404(x_franchise_session)
    try:
        out = deadline_day_propose(s, body.partner_id, list(body.give or []), list(body.get or []), execute=bool(body.execute))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if out.get("traded"):
        _sync_user_lines_after_roster_change(s, "trade")
        franchise_sim.invalidate_session_payload_caches(s, reason="trade_exec")
    if body.execute:
        save_session(s)
    return out


@app.post("/api/franchise/deadline-day/action")
def post_franchise_deadline_day_action(
    body: DeadlineDayActionBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.trade_service import deadline_day_action

    s = _session_or_404(x_franchise_session)
    try:
        out = deadline_day_action(
            s, body.action, call_id=str(body.call_id or ""), player_id=str(body.player_id or ""), team_id=str(body.team_id or ""),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if out.get("traded"):
        _sync_user_lines_after_roster_change(s, "trade")
        franchise_sim.invalidate_session_payload_caches(s, reason="trade_exec")
    save_session(s)
    return out


class FranchiseInboundDeclineBody(BaseModel):
    offer_id: str = Field(..., min_length=1)


@app.post("/api/franchise/trade/inbound/decline")
def post_franchise_trade_inbound_decline(
    body: FranchiseInboundDeclineBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.cpu_inbound_offers import decline_inbound_offer

    s = _session_or_404(x_franchise_session)
    out = decline_inbound_offer(s, body.offer_id)
    save_session(s)
    return out


@app.post("/api/franchise/trade/ntc-waive")
def post_franchise_ntc_waive(
    body: FranchiseNtcWaiveBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        decision = request_ntc_waiver(
            s,
            player_id=str(body.player_id),
            source_team_id=str(body.source_team_id),
            destination_team_id=str(body.destination_team_id),
            preview=body.preview,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if not body.preview:
        save_session(s)
    return {"ok": True, "decision": decision}


@app.get("/api/franchise/trade/clause-desk")
def get_franchise_clause_desk(
    player_id: str = "",
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.trade_service import clause_desk

    s = _session_or_404(x_franchise_session)
    try:
        return clause_desk(s, player_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/franchise/trade/clause-desk/ask")
def post_franchise_clause_desk_ask(
    body: FranchiseClauseAskBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.trade_service import ask_clause_waiver

    s = _session_or_404(x_franchise_session)
    try:
        out = ask_clause_waiver(s, body.player_id, scope=body.scope, team_ids=body.team_ids)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return out


@app.post("/api/franchise/trade/counter")
def post_franchise_trade_counter(
    body: FranchiseTradeBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Greedy evaluator search for what would make a rejected package work (no patience cost)."""
    from services.trade_asset_market import find_counter_offers

    s = _session_or_404(x_franchise_session)
    try:
        return find_counter_offers(s, assets_by_team=dict(body.assets_by_team or {}))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/franchise/trade/asset-intel")
def get_franchise_trade_asset_intel(
    asset_type: str,
    asset_id: str,
    team_id: str,
    limit: int = 8,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Interested clubs, demand level and market price for one asset (Trade Hub intel)."""
    from services.trade_asset_market import asset_market_intel

    s = _session_or_404(x_franchise_session)
    try:
        return asset_market_intel(s, asset_type=asset_type, asset_id=asset_id, team_id=team_id, limit=max(1, min(16, int(limit))))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/franchise/trade/history")
def get_franchise_trade_history_route(
    team_id: Optional[str] = None,
    limit: int = 50,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_franchise_trade_history(s, team_id=team_id, limit=limit)


@app.get("/api/franchise/trade/trees")
def get_trade_trees(team_id: str = "", q: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Every trade on file, newest first. One tree at a time comes from /trade/trees/{trade_id}."""
    from services.json_safe import json_safe
    from services.trade_trees import list_trades

    return json_safe(list_trades(_session_or_404(x_franchise_session), team_id=team_id, query=q))


@app.get("/api/franchise/trade/trees/{trade_id}")
def get_trade_tree(trade_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.trade_trees import trade_tree

    try:
        return json_safe(trade_tree(_session_or_404(x_franchise_session), trade_id))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/api/franchise/player/{player_id}/outlook")
def get_player_outlook(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.career_outlook import career_outlook
    from services.json_safe import json_safe

    return json_safe(career_outlook(_session_or_404(x_franchise_session), player_id))


@app.get("/api/franchise/player/{player_id}/transactions")
def get_player_transactions(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.trade_trees import career_transactions

    return json_safe({"transactions": career_transactions(_session_or_404(x_franchise_session), player_id)})


@app.get("/api/franchise/player/{player_id}/file")
def get_player_file(player_id: str, year: Optional[int] = None, scope: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Season lines, analytics and how he ranks at his position, for every stored season."""
    from services.json_safe import json_safe
    from services.player_file import player_file

    return json_safe(player_file(_session_or_404(x_franchise_session), player_id, year, scope))


@app.get("/api/franchise/player/{player_id}/figure")
def get_player_figure(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Sweaters, number, build and move ratings for the 3D player in the dossier."""
    from services.json_safe import json_safe
    from services.player_figure import figure

    return json_safe(figure(_session_or_404(x_franchise_session), player_id))


@app.get("/api/franchise/faces")
def get_faces(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Who is who, for the drawn faces of players without a photo."""
    from services.player_figure import faces

    return faces(_session_or_404(x_franchise_session))


@app.get("/api/franchise/moment")
def get_big_moment(kind: str, ids: str = "", years: int = 0, hit: float = 0.0, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """The 3D scene for a first-round pick, a big signing, a star traded in or the Cup."""
    from services.json_safe import json_safe
    from services.player_figure import moment

    return json_safe(moment(_session_or_404(x_franchise_session), kind, [i for i in ids.split(",") if i], years, hit))


@app.get("/api/franchise/desk/{name}")
def get_gm_desk(name: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """One of the everyday jobs that sit on the hub screens (services/gm_desks.py)."""
    from services.gm_desks import desk
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(desk(s, name))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.post("/api/franchise/desk/{name}")
def post_gm_desk(name: str, body: dict[str, Any] = Body(default={}), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.gm_desks import act
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        out = act(s, name, body or {})
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if out.pop("roster", False):
        franchise_sim.invalidate_session_payload_caches(s, reason="roster_move")
    save_session(s)
    return json_safe(out)


@app.get("/api/franchise/contracts/clubs")
def get_club_contracts(team_id: str = "", x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Every club's cap room and expiring deals, or one club's full contract list."""
    from services import league_contracts
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    return json_safe(league_contracts.club(s, team_id) if team_id else league_contracts.overview(s))


@app.get("/api/franchise/playoffs/board")
def get_playoff_board(year: Optional[int] = None, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.json_safe import json_safe
    from services.player_file import playoff_board

    return json_safe(playoff_board(_session_or_404(x_franchise_session), year))


@app.get("/api/franchise/trade/assets")
def get_franchise_trade_assets(
    force: bool = False,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    if force:
        return get_cached_trade_assets_payload(s, force=True)
    from fastapi.responses import Response as _Resp

    return _Resp(content=franchise_sim.get_cached_trade_assets_json(s), media_type="application/json")


class FranchiseDraftPickBody(BaseModel):
    player_id: str
    drafting_team_id: Optional[str] = None
    pick_round: int = 1
    pick_overall: int = 1
    request_id: Optional[str] = None


@app.post("/api/franchise/draft/pick")
def post_franchise_draft_pick(
    body: FranchiseDraftPickBody,
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    team_id = str(body.drafting_team_id or s.user_team_id or "")
    try:
        result = execute_franchise_draft_pick(
            s,
            drafting_team_id=team_id,
            player_id=str(body.player_id),
            pick_round=int(body.pick_round),
            pick_overall=int(body.pick_overall),
            request_id=body.request_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({
        "ok": True,
        "pick_result": result.get("pick_result") or result,
        "draft": result.get("draft"),
        "state": franchise_sim.build_state_payload(s, include_heavy=False),
    }, x_compact)


@app.get("/api/franchise/entry-draft/state")
def get_entry_draft_state_route(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import get_entry_draft_state

    s = _session_or_404(x_franchise_session)
    return _slim_response({"draft": get_entry_draft_state(s)}, x_compact)


@app.post("/api/franchise/entry-draft/start")
def post_entry_draft_start(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Start live Entry Draft — source of truth is backend/services/franchise_entry_draft.py (not SimEngine franchise mirror)."""
    from services.franchise_entry_draft import initialize_entry_draft

    s = _session_or_404(x_franchise_session)
    try:
        payload = initialize_entry_draft(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({"draft": payload, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact)


@app.post("/api/franchise/entry-draft/cpu-pick")
def post_entry_draft_cpu_pick(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import execute_cpu_draft_pick

    s = _session_or_404(x_franchise_session)
    try:
        result = execute_cpu_draft_pick(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({
        "ok": True,
        "pick_result": result.get("pick_result"),
        "draft": result.get("draft"),
        "state": franchise_sim.build_state_payload(s, include_heavy=False),
    }, x_compact)


@app.post("/api/franchise/entry-draft/sim-to-user-pick")
def post_entry_draft_sim_to_user(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import sim_entry_draft_to_user_pick

    s = _session_or_404(x_franchise_session)
    try:
        result = sim_entry_draft_to_user_pick(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact)


@app.post("/api/franchise/entry-draft/sim-round")
def post_entry_draft_sim_round(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import sim_entry_draft_round

    s = _session_or_404(x_franchise_session)
    try:
        result = sim_entry_draft_round(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact)


@app.post("/api/franchise/entry-draft/complete")
def post_entry_draft_complete(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import complete_entry_draft

    s = _session_or_404(x_franchise_session)
    try:
        result = complete_entry_draft(s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact)


class DraftDayTradeAcceptBody(BaseModel):
    offer: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/franchise/entry-draft/accept-trade")
def post_entry_draft_accept_trade(
    body: DraftDayTradeAcceptBody,
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import accept_draft_day_trade_offer

    s = _session_or_404(x_franchise_session)
    try:
        result = accept_draft_day_trade_offer(s, dict(body.offer or {}))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact)


@app.post("/api/franchise/entry-draft/trade-quote")
def post_entry_draft_trade_quote(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Price a trade-up: the smallest set of your picks that the owner of this slot accepts."""
    from services.franchise_entry_draft import quote_draft_pick_trade
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    try:
        return json_safe(quote_draft_pick_trade(s, int((body or {}).get("target_overall") or 0)))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/franchise/entry-draft/trade-for-pick")
def post_entry_draft_trade_for_pick(body: dict[str, Any] = Body(default=None), x_franchise_session: Optional[str] = Header(default=None), x_compact: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from services.franchise_entry_draft import execute_draft_pick_trade
    from services.json_safe import json_safe

    s = _session_or_404(x_franchise_session)
    b = body or {}
    try:
        result = execute_draft_pick_trade(s, int(b.get("target_overall") or 0), list(b.get("give_pick_ids") or []))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return _slim_response({**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}, x_compact, safe=True)


@app.get("/api/franchise/search/players")
def search_franchise_players(q: str = "", limit: int = 40, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Unified player search: NHL, AHL/ECHL, prospect pools, junior leagues, free agents."""
    from services.json_safe import json_safe
    from services.player_search import search_players

    s = _session_or_404(x_franchise_session)
    return json_safe(search_players(s, q, limit=limit))


@app.get("/api/franchise/player/{player_id}/development-outlook")
def get_player_development_outlook(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """F15: expected growth range next season and the levers that move it."""
    from app.sim_engine.progression.development import development_outlook
    from services.json_safe import json_safe
    from services.player_search import find_player_entry

    s = _session_or_404(x_franchise_session)
    entry = find_player_entry(s, player_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Player not found")
    out = development_outlook(entry[0])
    out["level"] = entry[1]
    return json_safe(out)


@app.get("/api/franchise/player/{player_id}/dossier-row")
def get_player_dossier_row(player_id: str, x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Dossier-ready row for any player anywhere (junior, AHL, FA...) so one click opens the dossier."""
    from services.json_safe import json_safe
    from services.player_search import player_dossier_row

    s = _session_or_404(x_franchise_session)
    return json_safe(player_dossier_row(s, player_id))


@app.get("/api/franchise/prospects/stats")
def get_franchise_prospect_stats(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Prospect stats ledger: every generated junior / college / European player, by league."""
    from services.json_safe import json_safe
    from services.prospect_ledger import build_prospect_ledger

    s = _session_or_404(x_franchise_session)
    return json_safe(build_prospect_ledger(s))


@app.get("/api/franchise/entry-draft/results")
def get_entry_draft_results(
    x_franchise_session: Optional[str] = Header(default=None),
    x_compact: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_entry_draft import get_draft_recap, get_entry_draft_payload

    s = _session_or_404(x_franchise_session)
    return _slim_response({
        "draft": get_entry_draft_payload(s),
        "recap": get_draft_recap(s),
        "state": franchise_sim.build_state_payload(s, include_heavy=False),
    }, x_compact)


@app.get("/api/franchise/draft-combine/state")
def get_draft_combine_state(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Draft Combine offseason stage — live path is backend/services/franchise_scouting.py."""
    from services.franchise_scouting import get_draft_combine_payload

    s = _session_or_404(x_franchise_session)
    return {
        "draft_combine": get_draft_combine_payload(s),
    }


class CombineMeetingBody(BaseModel):
    prospect_id: str
    meeting_type: str = "interview"


@app.post("/api/franchise/draft-combine/meeting")
def post_draft_combine_meeting(
    body: CombineMeetingBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from services.franchise_scouting import apply_combine_user_meeting

    s = _session_or_404(x_franchise_session)
    try:
        result = apply_combine_user_meeting(s, body.prospect_id, body.meeting_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return {**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}


@app.get("/api/franchise/trade/market")
def get_franchise_trade_market(
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return franchise_sim.get_cached_trade_market_payload(s)


class ScoutingCommandBody(BaseModel):
    scout_id: Optional[str] = None
    target_type: Optional[str] = None
    target_id: Optional[str] = None
    prospect_id: Optional[str] = None
    player_id: Optional[str] = None
    assignment_id: Optional[str] = None
    action: Optional[str] = None
    intensity: Optional[str] = "normal"
    estimated_cost: Optional[float] = None
    country_id: Optional[str] = None
    phase: Optional[str] = None
    context: Optional[dict[str, Any]] = None


def _scouting_post(route_action: str, body: ScoutingCommandBody, x_franchise_session: Optional[str]):
    s = _session_or_404(x_franchise_session)
    payload = body.model_dump(exclude_none=True)
    result = apply_scouting_command(s, payload, route_action)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("message") or "Scouting action failed")
    save_session(s)
    return result


@app.get("/api/franchise/scouting/state")
def get_franchise_scouting_state(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_scouting_state(s)


@app.get("/api/franchise/scouting/world")
def get_franchise_scouting_world(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_scouting_world(s)


@app.get("/api/franchise/scouting/prospects")
def get_franchise_scouting_prospects(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_scouting_prospects(s)


@app.get("/api/franchise/scouting/assignments")
def get_franchise_scouting_assignments(x_franchise_session: Optional[str] = Header(default=None)) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    return get_scouting_assignments(s)


@app.post("/api/franchise/scouting/assign")
def post_franchise_scouting_assign(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("assign", body, x_franchise_session)


@app.post("/api/franchise/scouting/reassign")
def post_franchise_scouting_reassign(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("reassign", body, x_franchise_session)


@app.post("/api/franchise/scouting/cancel")
def post_franchise_scouting_cancel(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("cancel", body, x_franchise_session)


@app.post("/api/franchise/scouting/interview")
def post_franchise_scouting_interview(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("interview", body, x_franchise_session)


@app.post("/api/franchise/scouting/dinner")
def post_franchise_scouting_dinner(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("dinner", body, x_franchise_session)


@app.post("/api/franchise/scouting/combine")
def post_franchise_scouting_combine(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("combine", body, x_franchise_session)


@app.post("/api/franchise/scouting/private-workout")
def post_franchise_scouting_private_workout(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("private-workout", body, x_franchise_session)


@app.post("/api/franchise/scouting/request-medical")
def post_franchise_scouting_request_medical(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("request-medical", body, x_franchise_session)


@app.post("/api/franchise/scouting/focus")
def post_franchise_scouting_focus(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("focus", body, x_franchise_session)


@app.post("/api/franchise/scouting/auto")
def post_franchise_scouting_auto(
    body: dict[str, Any] = Body(default=None),
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """One-click scouting: {"action": "fill"} assigns scouts to every open slot;
    {"action": "range", "from": 1, "to": 32} bulk-scouts a board rank range;
    {"action": "toggle", "enabled": bool} lets the staff manage assignments weekly."""
    from services.franchise_scouting import auto_assign_scouts, bulk_scout_range, set_auto_manage

    s = _session_or_404(x_franchise_session)
    b = body or {}
    if str(b.get("action") or "fill") == "range":
        try:
            lo, hi = int(b.get("from") or 1), int(b.get("to") or 1)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Enter a rank range like 1 to 32.")
        result = bulk_scout_range(s, lo, hi, bump_auto=b.get("bump_auto", True) is not False)
    elif str(b.get("action") or "fill") == "toggle":
        result = set_auto_manage(s, bool(b.get("enabled")))
    else:
        result = auto_assign_scouts(s)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("message") or "Auto-scouting failed")
    save_session(s)
    return result


@app.post("/api/franchise/scouting/film-study")
def post_franchise_scouting_film_study(
    body: ScoutingCommandBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    return _scouting_post("film-study", body, x_franchise_session)


class PlayerMeetingResolveBody(BaseModel):
    interaction_id: Optional[str] = None
    meeting_id: Optional[str] = None
    choice_id: str


class PlayerMeetingStartBody(BaseModel):
    player_id: str
    interaction_type: str


@app.post("/api/franchise/player-meetings/resolve")
def post_player_meeting_resolve(
    body: PlayerMeetingResolveBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        if body.meeting_id:
            result = franchise_sim.advance_player_meeting(s, body.meeting_id, body.choice_id)
        elif body.interaction_id:
            result = franchise_sim.resolve_player_meeting(s, body.interaction_id, body.choice_id)
        else:
            raise HTTPException(status_code=400, detail="meeting_id or interaction_id required")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return {**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}


class BenchBuzzMailbagAnswerBody(BaseModel):
    letter_id: str
    reply_id: str


@app.post("/api/franchise/bench-buzz/mailbag/answer")
def post_bench_buzz_mailbag_answer(
    body: BenchBuzzMailbagAnswerBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Answer one fan letter (once). Moves fan confidence / media pressure through the
    same storyline-effects channel the Press Room uses."""
    s = _session_or_404(x_franchise_session)
    from services.bench_buzz_features import answer_mailbag_letter, build_bench_buzz_features  # noqa: WPS433

    try:
        row = answer_mailbag_letter(s, body.letter_id, body.reply_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    try:
        franchise_sim._invalidate_lean_sections(s, "core")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    s._cached_lean_state_payload = None
    s._cached_lean_state_key = None
    save_session(s)
    return {"answer": row, "bench_buzz_features": build_bench_buzz_features(s)}


@app.post("/api/franchise/player-meetings/start")
def post_player_meeting_start(
    body: PlayerMeetingStartBody,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    try:
        result = franchise_sim.start_player_meeting(s, body.player_id, body.interaction_type)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    save_session(s)
    return {**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}


@app.get("/api/franchise/player-meetings/player/{player_id}")
def get_player_meeting_detail(
    player_id: str,
    x_franchise_session: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    s = _session_or_404(x_franchise_session)
    detail = franchise_sim.get_player_meeting_detail_payload(s, player_id)
    # Detail-only response — frontend reads `detail` only; attaching full state
    # forced a full narrative_universe rebuild on every player click (multi-second).
    return {"detail": detail}


from services.fan_reactions_api import register_fan_reactions_routes

register_fan_reactions_routes(app, _session_or_404)


class BurnerPostBody(BaseModel):
    text: str
    market_key: Optional[str] = None


class BurnerPreviewBody(BaseModel):
    text: str
    market_key: Optional[str] = None


@app.get("/api/franchise/{session_id}/social-feed")
def get_social_feed(
    session_id: str,
    tab: str = "all",
    sub: str = "all",
    page: int = 0,
    thread_page: Optional[int] = None,
    author: str = "",
) -> dict[str, Any]:
    """Puckr / IceHole / burner feed generated from real sim state (services/social_feed_engine.py).
    Posts are written by the sim as days finish; this read only runs a cheap events catch-up."""
    s = _session_or_404(session_id)
    from services.social_feed_engine import build_social_feed_response

    return build_social_feed_response(
        s, tab=tab, sub=sub, page=max(0, int(page)),
        thread_page=None if thread_page is None else max(0, int(thread_page)), author=str(author or ""),
    )


class SocialReactBody(BaseModel):
    post_id: str
    reaction: str


@app.post("/api/franchise/{session_id}/social-feed/react")
def post_social_reaction(session_id: str, body: SocialReactBody) -> dict[str, Any]:
    """The GM's reaction on a Puckr post (fire / clap / laugh / angry). Tap again to undo.
    Stored on the post, so the Social tab and every event media bar show the same counts."""
    s = _session_or_404(session_id)
    from services.social_feed_engine import react_to_post

    try:
        out = react_to_post(s, body.post_id, body.reaction)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    save_session(s)
    return out


@app.get("/api/franchise/{session_id}/burner")
def get_burner_state(session_id: str) -> dict[str, Any]:
    s = _session_or_404(session_id)
    from app.sim_engine.franchise.burner_engine import burner_state_payload  # noqa: WPS433

    return burner_state_payload(s)


@app.post("/api/franchise/{session_id}/burner/preview")
def preview_burner_post(session_id: str, body: BurnerPreviewBody) -> dict[str, Any]:
    s = _session_or_404(session_id)
    from app.sim_engine.franchise.burner_engine import preview_burner_risk  # noqa: WPS433
    from app.sim_engine.franchise.storyline_engine import _market_key_for_team  # noqa: WPS433

    # The market is always your own club's (bug U5): picking a quieter market can't lower the risk.
    mk = _market_key_for_team(s, str(getattr(s, "user_team_id", "") or ""))
    return preview_burner_risk(s, body.text, mk)


@app.post("/api/franchise/{session_id}/burner/post")
def post_burner(session_id: str, body: BurnerPostBody) -> dict[str, Any]:
    s = _session_or_404(session_id)
    from app.sim_engine.franchise.burner_engine import submit_burner_post  # noqa: WPS433
    from app.sim_engine.franchise.storyline_engine import _market_key_for_team  # noqa: WPS433

    mk = _market_key_for_team(s, str(getattr(s, "user_team_id", "") or ""))
    acct = getattr(s, "gm_burner_account", None) or {}
    seed = f"{getattr(s, 'session_id', '')}|burner|{getattr(s, 'calendar_cursor', 0)}|{len(acct.get('posts') or [])}|{body.text}"
    try:
        result = submit_burner_post(s, body.text, mk, random.Random(seed))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    franchise_sim.invalidate_session_payload_caches(s, "burner_post")
    save_session(s)
    return {**result, "state": franchise_sim.build_state_payload(s, include_heavy=False)}


# DEV ONLY — delete dev_jump_to_wjc.py and remove this block when done testing WJC UI.
try:
    from dev_jump_to_wjc import register_dev_routes as register_dev_wjc_routes

    register_dev_wjc_routes(app)
except ImportError:
    pass

_HEADSHOT_PROXY_HOSTS = {"assets.nhle.com", "cms.nhl.bamgrid.com"}
_HEADSHOT_PROXY_MEM: dict[str, tuple[bytes, str]] = {}


@app.get("/api/headshot-proxy")
def headshot_proxy(url: str = Query(..., max_length=600)):
    """Same-origin copy of an NHL.com headshot so the UI can restyle its pixels on a canvas.

    Only NHL image hosts are allowed. Images are cached in memory and on disk
    (backend/data/headshot_cache) so each mug is fetched once.
    """
    import hashlib
    import urllib.request
    from urllib.parse import urlparse

    from fastapi.responses import Response

    parsed = urlparse(str(url or ""))
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _HEADSHOT_PROXY_HOSTS:
        raise HTTPException(status_code=400, detail="unsupported headshot host")
    key = hashlib.sha1(parsed.geturl().encode("utf-8")).hexdigest()
    headers = {"Cache-Control": "public, max-age=604800, immutable"}
    hit = _HEADSHOT_PROXY_MEM.get(key)
    if hit:
        return Response(content=hit[0], media_type=hit[1], headers=headers)
    cache_dir = Path(__file__).resolve().parent / "data" / "headshot_cache"
    disk = cache_dir / f"{key}.img"
    media = "image/png"
    try:
        if disk.is_file():
            body = disk.read_bytes()
            if body[:3] == b"\xff\xd8\xff":
                media = "image/jpeg"
            _HEADSHOT_PROXY_MEM[key] = (body, media)
            return Response(content=body, media_type=media, headers=headers)
    except OSError:
        pass
    try:
        req = urllib.request.Request(parsed.geturl(), headers={"User-Agent": "NHL-Dynasty-Mode/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read(4_000_000)
            media = (resp.headers.get_content_type() or media) if resp.headers else media
    except Exception:
        raise HTTPException(status_code=502, detail="headshot fetch failed")
    if not media.startswith("image/"):
        raise HTTPException(status_code=502, detail="not an image")
    if len(_HEADSHOT_PROXY_MEM) > 1500:
        _HEADSHOT_PROXY_MEM.clear()
    _HEADSHOT_PROXY_MEM[key] = (body, media)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        disk.write_bytes(body)
    except OSError:
        _swallowed_log.debug("headshot cache write failed", exc_info=True)
    return Response(content=body, media_type=media, headers=headers)


@app.get("/api/franchise/debug/popup-cards")
def debug_popup_cards() -> dict[str, Any]:
    """Read-only: what the pending alerts carry for player cards (diagnosing missing waiver details)."""
    from services import franchise_store as _fst  # noqa: WPS433
    from services.popup_player_card import build_player_card  # noqa: WPS433

    out = []
    for sid, sess in list(getattr(_fst, "_SESSIONS", {}).items())[:3]:
        rows = []
        for p in list(getattr(sess, "pending_ui_popups", None) or [])[:10]:
            if not isinstance(p, dict):
                continue
            card = p.get("player_card")
            row = {"kind": p.get("kind"), "player_id": p.get("player_id"), "team_id": p.get("team_id"),
                   "card_keys": sorted(card.keys()) if isinstance(card, dict) else None,
                   "card_errors": (card or {}).get("_errors") if isinstance(card, dict) else None}
            if p.get("player_id") and len(rows) < 2:
                try:
                    fresh = build_player_card(sess, str(p.get("player_id")), str(p.get("team_id") or ""))
                    row["fresh_keys"] = sorted((fresh or {}).keys())
                    row["fresh_errors"] = (fresh or {}).get("_errors")
                except Exception as exc:  # noqa: BLE001
                    row["fresh_exception"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
        out.append({"session": sid[-6:], "popups": rows})
    return {"ok": True, "sessions": out}


@app.get("/api/health")
def health(x_franchise_session: Optional[str] = Header(default=None)) -> dict:
    root = Path(__file__).resolve().parent.parent / "SimEngine"
    fp = _api_code_fingerprint()
    sid = str(x_franchise_session or "").strip()
    return {
        "ok": True,
        "api_version": "0.2.1",
        "mode": "interactive_franchise",
        "franchise_endpoints": True,
        "instance_id": api_instance_id(),
        "code_revision": fp.get("revision"),
        "live_code_revision": live_code_revision(),
        "active_sessions": active_session_count(),
        "session_exists": bool(sid) and get_session(sid) is not None,
        "simengine": str(root),
        "run_sim_on_disk": (root / "run_sim.py").is_file(),
        "code": fp,
    }


# Setup loading notepad: league creation facts (live during /start, then from the session).
from services.creation_report import router as _creation_report_router  # noqa: E402

app.include_router(_creation_report_router)

# Rights-held prospect talks + signing interest (services/prospect_rights_talk.py).
from services.prospect_rights_talk_api import router as _prospect_talk_router  # noqa: E402

app.include_router(_prospect_talk_router)

# Live sim tracker (services/player_tracking_sim.py).
from services.player_tracking_sim import router as _live_sim_router  # noqa: E402

app.include_router(_live_sim_router)

# Local editor for backend/data/dynasty_ratings.txt.
from services.dynasty_ratings_editor import router as _dynasty_ratings_router  # noqa: E402

app.include_router(_dynasty_ratings_router)
