"""Franchise Command: commissioner sliders that reshape the save live.

Fifty sliders in five groups. Each one goes through one of three channels, so a
change shows up on the very next sim tick:

* ``gov``  – added on top of the Board of Governors modifiers. Everything that
  already reads ``league.governance_modifiers`` (game rules, injuries, trades,
  revenue, cap rules, scouting...) reacts without new wiring.
* ``abs``  – an absolute on-ice format value (OT length, ties, points). Only
  written when it differs from the NHL default, so it never hides a voted rule
  when left alone.
* ``knob`` – a runtime multiplier in ``app.sim_engine.tuning.command_knobs``
  read by progression, the death/disaster/plot/tension rolls, the engine's
  chaos and morale nudges, and contract asks.

Progression is judged against the scoring environment the sliders create
(``scoring_env``): a 70-point defenceman in a high-scoring league is measured
against a higher bar than the same 70 points in a dead-puck league.

Also here: saving a franchise to disk, listing saves and loading one back, and
carrying the sliders into a brand-new sim.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import random
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

GROUPS: List[Tuple[str, str, str]] = [
    ("ice", "On the Ice", "How games are played and scored."),
    ("growth", "Player Growth", "How ratings rise and fall."),
    ("chaos", "League Life", "Drama, luck and wild cards."),
    ("money", "Money & Cap", "Salary cap, contracts and revenue."),
    ("world", "Front Office World", "Markets, movement and the map."),
]


def S(sid, group, label, desc, lo, hi, step, default, unit, channel, key, *, low="", high="", fmt=""):
    return {
        "id": sid, "group": group, "label": label, "desc": desc, "min": lo, "max": hi, "step": step,
        "default": default, "unit": unit, "channel": channel, "key": key, "low": low, "high": high, "fmt": fmt,
    }


SLIDERS: List[Dict[str, Any]] = [
    # ── On the ice ─────────────────────────────────────────────────────────
    S("scoring_pace", "ice", "Scoring Pace", "How many goals are scored in every game.", -80, 250, 5, 0, "%", "gov", "scoring_pace", low="Dead puck", high="Pinball"),
    S("penalty_rate", "ice", "Ref Whistle", "How often penalties get called.", -90, 200, 10, 0, "%", "gov", "penalty_rate", low="No whistles", high="Penalty box"),
    S("pp_efficiency", "ice", "Power Play Punch", "How often power plays score.", -80, 200, 10, 0, "%", "gov", "pp_efficiency", low="Toothless", high="Automatic"),
    S("home_ice", "ice", "Home Ice", "How much of an edge the home team gets.", -100, 300, 10, 0, "%", "gov", "home_ice", low="Neutral site", high="Fortress"),
    S("injury_rate", "ice", "Injury Rate", "How often players get hurt.", -90, 250, 10, 0, "%", "gov", "injury_rate", low="Bubble wrap", high="MASH unit"),
    S("ot_minutes", "ice", "Overtime Length", "Minutes of 3-on-3 before a shootout.", 1, 60, 1, 5, " min", "abs", "ot_minutes", low="One minute", high="Full period"),
    S("ties_allowed", "ice", "Ties Allowed", "Games can end tied after overtime.", 0, 1, 1, 0, "", "abs", "ties_allowed", low="Off", high="On", fmt="toggle"),
    S("pts_reg_win", "ice", "Points: Regulation Win", "Standings points for a 60-minute win.", 1, 8, 1, 2, " pts", "abs", "pts_reg_win"),
    S("pts_ot_win", "ice", "Points: OT Win", "Standings points for an overtime or shootout win.", 0, 8, 1, 2, " pts", "abs", "pts_ot_win"),
    S("pts_otl", "ice", "Loser Point", "Standings points for losing in overtime.", 0, 4, 1, 1, " pts", "abs", "pts_otl"),
    # ── Player growth ──────────────────────────────────────────────────────
    S("prog_growth", "growth", "Growth Speed", "How much a good NHL season raises overall (8 points is the most in one year).", 0, 500, 10, 100, "%", "knob", "prog_growth", low="Frozen", high="Superstar factory"),
    S("prog_decline", "growth", "Slump Penalty", "How hard bad seasons drop overall.", 0, 500, 10, 100, "%", "knob", "prog_decline", low="No penalty", high="Career over"),
    S("aging_curve", "growth", "Aging Curve", "How fast players 31 and older drop after a weak year.", 0, 500, 10, 100, "%", "knob", "aging_curve", low="Ageless", high="Falls off a cliff"),
    S("prospect_growth", "growth", "Prospect Growth", "How fast junior and AHL players improve.", 0, 500, 10, 100, "%", "knob", "prospect_growth", low="Never develops", high="NHL overnight"),
    S("goalie_growth", "growth", "Goalie Growth", "How fast goalies develop.", 0, 500, 10, 100, "%", "knob", "goalie_growth", low="Stuck", high="Vezina in a year"),
    S("production_weight", "growth", "Points Matter", "How much scoring above or below expectation moves overall.", 0, 500, 10, 100, "%", "knob", "production_weight", low="Ignore box score", high="Points are everything"),
    S("defense_point_credit", "growth", "D-Man Points Credit", "How much a defenceman's points count toward his rating.", 0, 400, 25, 100, "%", "knob", "defense_point_credit", low="Points don't count", high="Offence is the job"),
    S("era_normalize", "growth", "Era-Adjust Production", "Judge points against the league's scoring level, so a high-scoring league does not inflate ratings.", 0, 1, 1, 1, "", "knob", "era_normalize", low="Raw points", high="Era-adjusted", fmt="toggle"),
    S("offseason_growth", "growth", "Summer Work", "Extra overall a good season adds over the summer.", 0, 500, 25, 100, "%", "knob", "offseason_growth", low="None", high="Transform"),
    S("wjc_impact", "growth", "World Juniors Impact", "How much the tournament moves draft rank, ratings and confidence.", 0, 600, 25, 100, "%", "knob", "wjc_impact", low="Ignored", high="One tournament, one career"),
    # ── League life ────────────────────────────────────────────────────────
    S("chaos", "chaos", "Upset Factor", "How often the weaker team wins.", 0, 400, 10, 100, "%", "knob", "chaos", low="Chalk", high="Coin flip"),
    S("morale_volatility", "chaos", "Mood Swings", "How hard wins and losses move player morale.", 0, 400, 10, 100, "%", "knob", "morale_volatility", low="Stone", high="Meltdown"),
    S("trade_volume", "chaos", "Trade Frenzy", "How often clubs make trades.", -90, 300, 10, 0, "%", "gov", "trade_volume", low="No trades", high="New team weekly"),
    S("trade_demand_rate", "chaos", "Trade Requests", "How often unhappy players ask out.", -90, 300, 10, 0, "%", "gov", "trade_demand_rate", low="Loyal", high="Everyone wants out"),
    S("political_tension", "chaos", "International Tension", "Chance a tournament turns political.", 0, 800, 25, 100, "%", "knob", "political_tension", low="Peaceful", high="Every tournament"),
    S("death_rate", "chaos", "Tragedy Odds", "Chance of a player death in a season.", 0, 1000, 25, 100, "%", "knob", "death_rate", low="Never", high="Grim"),
    S("disaster_rate", "chaos", "Disaster Odds", "Chance of a team disaster and emergency draft.", 0, 1500, 50, 100, "%", "knob", "disaster_rate", low="Never", high="Cursed league"),
    S("plot_heat", "chaos", "Investigator Heat", "How likely you get caught in a cap-dump plot.", 0, 500, 10, 100, "%", "knob", "plot_heat", low="Nobody looks", high="Caught every time"),
    S("goofy_events", "chaos", "Goofy Events", "Mystery boxes, wild promos and silly moments.", 0, 1, 1, 1, "", "knob", "goofy_events", low="Off", high="On", fmt="toggle"),
    S("scouting_budget", "chaos", "Scouting Budget", "Your scouting money. More means faster, sharper reports.", -80, 150, 5, 0, "%", "gov", "scouting_budget", low="Blind", high="Sees everything"),
    # ── Money & cap ────────────────────────────────────────────────────────
    S("cap_growth", "money", "Cap Growth", "Added to how much the salary cap rises each summer.", -6, 12, 0.5, 0, " pts", "gov", "cap_growth", low="Cap crash", high="Cap explosion"),
    S("floor_ratio", "money", "Cap Floor", "The least a club must spend on players.", -0.25, 0.25, 0.01, 0, "", "gov", "floor_ratio", low="No floor", high="Spend it all", fmt="pct"),
    S("max_salary_pct", "money", "Max Contract", "The most one player can earn.", -0.15, 0.25, 0.01, 0, "", "gov", "max_salary_pct", low="League-minimum stars", high="Nearly half the cap", fmt="pct"),
    S("min_salary_m", "money", "League Minimum", "The least any NHL player can earn.", -0.5, 2.0, 0.05, 0, "M", "gov", "min_salary_m", low="Almost free", high="Rich minimum", fmt="money"),
    S("bonus_pct", "money", "Bonus Room", "How much of a contract can be paid as a signing bonus.", -0.4, 0.6, 0.05, 0, "", "gov", "bonus_pct", low="No bonuses", high="All bonus", fmt="pct"),
    S("fa_bonus_demand", "money", "Free-Agent Bonus Ask", "How hard free agents push for bonuses.", -80, 200, 5, 0, "%", "gov", "fa_bonus_demand", low="No ask", high="Bonus or nothing"),
    S("contract_asks", "money", "Contract Asks", "Every player's salary ask, up or down.", 20, 350, 5, 100, "%", "knob", "contract_asks", low="Pennies", high="Extortion"),
    S("retention_slots", "money", "Retention Slots", "How many traded salaries a club can keep paying part of.", -2, 6, 1, 0, "", "gov", "retention_slots", low="Almost none", high="A pile"),
    S("retention_max_pct", "money", "Max Retention", "The most salary a club can keep on a player it trades.", -45, 45, 5, 0, "%", "gov", "retention_max_pct", low="A sliver", high="Almost the whole deal"),
    S("rev_all", "money", "League Revenue", "Revenue for every club.", -50, 100, 1, 0, "%", "gov", "rev_all", low="Broke", high="Printing money"),
    S("revenue_share", "money", "Revenue Sharing", "How much rich clubs share with poor ones.", -20, 30, 1, 0, "%", "gov", "revenue_share", low="Every club alone", high="One pot"),
    S("opex", "money", "Operating Costs", "Cost of running a club.", -25, 40, 0.5, 0, "%", "gov", "opex", low="Shoestring", high="Bleeding cash"),
    S("star_rev", "money", "Star Power", "Extra revenue stars bring in.", -80, 200, 5, 0, "%", "gov", "star_rev", low="Stars mean nothing", high="One star pays the bills"),
    S("playoff_rev", "money", "Playoff Gate", "Revenue from home playoff games.", -90, 250, 10, 0, "%", "gov", "playoff_rev", low="Empty barn", high="Jackpot"),
    S("fan", "money", "Fan Patience", "How happy fans are to start with. Happy fans spend more.", -80, 80, 5, 0, "", "gov", "fan", low="Empty building", high="Sold out forever"),
    # ── Front office world ────────────────────────────────────────────────
    S("value_growth", "world", "Franchise Values", "How fast franchise values grow.", -8, 12, 0.5, 0, " pts", "gov", "value_growth", low="Worthless", high="Bubble"),
    S("relocation_ease", "world", "Relocation Risk", "How easily struggling clubs move.", -0.5, 0.6, 0.05, 0, "", "gov", "relocation_ease", low="Nailed down", high="Musical cities", fmt="pct"),
    S("expansion_pressure", "world", "Expansion Pressure", "How often the league adds a new club.", -90, 250, 10, 0, "%", "gov", "expansion_pressure", low="Closed forever", high="Constant expansion"),
    S("rev_small", "world", "Small-Market Boost", "Revenue for small-market clubs.", -40, 80, 1, 0, "%", "gov", "rev_small", low="Starved", high="Small markets print money"),
    S("rev_large", "world", "Big-Market Boost", "Revenue for big-market clubs.", -40, 80, 1, 0, "%", "gov", "rev_large", low="Big markets bleed", high="Empires"),
]

SLIDER_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in SLIDERS}
assert len(SLIDERS) == 50, len(SLIDERS)

PRESETS: List[Dict[str, Any]] = [
    {"id": "standard", "label": "NHL Standard", "blurb": "Every slider at the default.", "values": {}},
    {"id": "run_gun", "label": "Run & Gun", "blurb": "Goals everywhere, power plays that kill, and era-adjusted ratings so nobody balloons.",
     "values": {"scoring_pace": 25, "pp_efficiency": 30, "penalty_rate": 25, "ot_minutes": 7, "chaos": 130, "era_normalize": 1}},
    {"id": "dead_puck", "label": "Dead Puck", "blurb": "Trap hockey, few calls, and every point a big deal.",
     "values": {"scoring_pace": -18, "penalty_rate": -30, "pp_efficiency": -15, "chaos": 70, "home_ice": 20}},
    {"id": "chaos", "label": "Chaos League", "blurb": "Upsets, mood swings, trade frenzy and wild cards.",
     "values": {"chaos": 220, "morale_volatility": 200, "trade_volume": 70, "trade_demand_rate": 50, "political_tension": 250,
                "disaster_rate": 300, "goofy_events": 1, "injury_rate": 15}},
    {"id": "fast_dynasty", "label": "Fast Dynasty", "blurb": "Kids develop fast, veterans fade fast, the league turns over.",
     "values": {"prog_growth": 160, "prospect_growth": 170, "aging_curve": 150, "goalie_growth": 150, "offseason_growth": 150}},
    {"id": "hardcore", "label": "Hardcore Realism", "blurb": "Slow growth, harsh slumps, tight money, no goofy stuff.",
     "values": {"prog_growth": 75, "prog_decline": 140, "aging_curve": 130, "goofy_events": 0, "cap_growth": -0.75,
                "contract_asks": 110, "plot_heat": 160, "pts_otl": 0, "ot_minutes": 5}},
    {"id": "big_money", "label": "Gold Rush", "blurb": "Booming revenue, rising cap, stars paid like movie stars.",
     "values": {"rev_all": 15, "cap_growth": 1.5, "star_rev": 40, "max_salary_pct": 0.05, "value_growth": 2, "playoff_rev": 50}},
]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _snap(spec: Dict[str, Any], v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = float(spec["default"])
    x = _clamp(x, float(spec["min"]), float(spec["max"]))
    step = float(spec["step"] or 1)
    x = round(round((x - float(spec["min"])) / step) * step + float(spec["min"]), 4)
    return _clamp(x, float(spec["min"]), float(spec["max"]))


def ensure_state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "franchise_command", None)
    if not isinstance(st, dict):
        st = {"values": {}, "history": [], "preset": "standard"}
        try:
            session.franchise_command = st
        except Exception:
            _log.debug("franchise_command attach failed", exc_info=True)
    st.setdefault("values", {})
    st.setdefault("history", [])
    return st


def values(session: Any) -> Dict[str, float]:
    st = ensure_state(session)
    raw = st.get("values") or {}
    return {s["id"]: _snap(s, raw.get(s["id"], s["default"])) for s in SLIDERS}


def governance_overlay(session: Any) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(additive, absolute) modifiers the sliders add to the Board's."""
    add: Dict[str, float] = {}
    absolute: Dict[str, float] = {}
    st = getattr(session, "franchise_command", None)
    if not isinstance(st, dict):
        return add, absolute
    vals = values(session)
    for s in SLIDERS:
        v = vals[s["id"]]
        if s["channel"] == "gov" and abs(v) > 1e-9:
            add[s["key"]] = add.get(s["key"], 0.0) + v
        elif s["channel"] == "abs" and abs(v - float(s["default"])) > 1e-9:
            absolute[s["key"]] = v
    return add, absolute


def merge_overlay(session: Any, mods: Dict[str, float], limits: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """Called by league_governance.sync_governance_to_league after the rulebook is summed."""
    add, absolute = governance_overlay(session)
    out = dict(mods)
    for k, v in add.items():
        lo, hi = limits.get(k, (-1e9, 1e9))
        spec = next((s for s in SLIDERS if s["key"] == k), None)
        lo2 = lo + (float(spec["min"]) if spec else 0.0)
        hi2 = hi + (float(spec["max"]) if spec else 0.0)
        out[k] = round(_clamp(float(out.get(k, 0.0)) + v, lo2, hi2), 4)
    for k, v in absolute.items():
        out[k] = v
    return out


def _league(session: Any) -> Any:
    sim = getattr(session, "sim", None)
    return getattr(sim, "league", None) if sim is not None else None


def runtime_knobs(session: Any) -> Dict[str, float]:
    vals = values(session)
    knobs: Dict[str, float] = {}
    for s in SLIDERS:
        if s["channel"] != "knob":
            continue
        v = vals[s["id"]]
        knobs[s["key"]] = v if s["fmt"] == "toggle" else v / 100.0
    # Scoring environment from the live game rules (sliders + voted rules together).
    env, d_env = 1.0, 1.0
    try:
        from app.sim_engine.league.game_rules import rules_for

        r = rules_for(_league(session))
        pp_vol = float(r["pp_mult"]) * float(r["penalty_mult"])
        env = float(r["scoring_mult"]) * (0.80 + 0.20 * pp_vol)
        # Defencemen quarterback the power play, so they gain a little more from it.
        d_env = 1.0 + 0.10 * (pp_vol - 1.0)
    except Exception:
        _log.debug("scoring env failed", exc_info=True)
    knobs["scoring_env"] = round(_clamp(env, 0.15, 4.0), 4)
    knobs["defense_scoring_env"] = round(_clamp(d_env, 0.4, 2.5), 4)
    return knobs


def apply_runtime(session: Any) -> Dict[str, float]:
    """Push this save's knobs into the engine. Cheap: run at the start of every sim day."""
    knobs = runtime_knobs(session)
    try:
        from app.sim_engine.tuning.command_knobs import set_knobs

        set_knobs(knobs)
    except Exception:
        _log.debug("set_knobs failed", exc_info=True)
    if isinstance(getattr(session, "franchise_command", None), dict):
        try:
            session.goofy_events_enabled = bool(knobs.get("goofy_events", 1.0) >= 0.5)
        except Exception:
            pass
    return knobs


def apply(session: Any) -> Dict[str, Any]:
    """Full apply: governance mirror (game rules, money, trades...) then runtime knobs."""
    try:
        from services.league_governance import sync_governance_to_league

        sync_governance_to_league(session)
    except Exception:
        _log.debug("governance sync failed", exc_info=True)
    return apply_runtime(session)


class SeasonLocked(ValueError):
    """Sliders are frozen while games count."""


def _games_played(session: Any) -> int:
    recs = getattr(getattr(session, "standings", None), "records", None) or {}
    best = 0
    for rec in (recs.values() if isinstance(recs, dict) else recs):
        gp = getattr(rec, "gp", None)
        if gp is None:
            gp = sum(int(getattr(rec, k, 0) or 0) for k in ("wins", "losses", "ot_losses", "ties"))
        try:
            best = max(best, int(gp or 0))
        except (TypeError, ValueError):
            continue
    return best


def lock_state(session: Any) -> Dict[str, Any]:
    """League rules can be set in the summer and through camp. From the first
    regular-season game until the Cup is handed out they are frozen."""
    phases = {str(getattr(session, k, "") or "").lower() for k in ("phase", "season_phase")}
    if phases & {"playoffs", "playoff_ready"}:
        return {"locked": True, "stage": "playoffs", "title": "Locked for the playoffs",
                "note": "Settings open again once the Cup is won."}
    if "complete" in phases:
        return {"locked": True, "stage": "regular", "title": "Locked until the season ends",
                "note": "Settings open again once the Cup is won."}
    if "regular" in phases and _games_played(session) > 0:
        return {"locked": True, "stage": "regular", "title": "Locked for the season",
                "note": "Settings open again once the Cup is won."}
    return {"locked": False, "stage": "open", "title": "Open for changes",
            "note": "Settings lock at the first regular season game and stay locked through the playoffs."}


def set_values(session: Any, updates: Dict[str, Any], *, preset: str = "", replace: bool = False) -> Dict[str, Any]:
    lock = lock_state(session)
    if lock["locked"]:
        raise SeasonLocked(f"{lock['title']}. {lock['note']}")
    st = ensure_state(session)
    cur = {} if replace else dict(st.get("values") or {})
    changed: List[str] = []
    for sid, v in (updates or {}).items():
        spec = SLIDER_BY_ID.get(str(sid))
        if spec is None:
            continue
        nv = _snap(spec, v)
        if abs(nv - float(cur.get(sid, spec["default"]))) > 1e-9:
            changed.append(spec["label"])
        cur[sid] = nv
    st["values"] = {k: v for k, v in cur.items() if abs(v - float(SLIDER_BY_ID[k]["default"])) > 1e-9}
    st["preset"] = preset or ("custom" if st["values"] else "standard")
    if changed or replace:
        hist = st.setdefault("history", [])
        hist.insert(0, {
            "date": str(getattr(session, "current_date", "") or getattr(session, "calendar_date", "") or ""),
            "season": getattr(session, "season_calendar_year", None),
            "what": (f"Preset: {preset}" if preset else ", ".join(changed[:4]) + (" +" + str(len(changed) - 4) if len(changed) > 4 else "")),
        })
        del hist[24:]
    apply(session)
    return payload(session)


def randomize(session: Any, intensity: float = 0.5) -> Dict[str, Any]:
    rng = random.Random(f"fc|{getattr(session, 'session_id', '')}|{time.time()}")
    intensity = _clamp(float(intensity), 0.1, 1.0)
    upd: Dict[str, float] = {}
    for s in SLIDERS:
        if s["fmt"] == "toggle" or s["channel"] == "abs":
            continue
        if rng.random() > 0.55:
            continue
        lo, hi, d = float(s["min"]), float(s["max"]), float(s["default"])
        span = (hi - d) if rng.random() < 0.5 else (lo - d)
        upd[s["id"]] = d + span * rng.uniform(0.25, 1.0) * intensity
    return set_values(session, upd, preset="Surprise Me", replace=True)


def environment_summary(session: Any) -> Dict[str, Any]:
    knobs = runtime_knobs(session)
    env = knobs["scoring_env"]
    d = knobs["defense_scoring_env"]
    adj = knobs.get("era_normalize", 1.0) >= 0.5
    pts70 = 70.0
    fwd_equiv = pts70 / env if adj else pts70
    d_equiv = pts70 / (env * d) if adj else pts70
    return {
        "scoring_env": env,
        "defense_env": round(env * d, 3),
        "era_adjusted": adj,
        "example": {
            "raw_points": 70,
            "forward_equivalent": round(fwd_equiv, 1),
            "defense_equivalent": round(d_equiv, 1),
        },
        "label": ("High-scoring league" if env >= 1.08 else "Low-scoring league" if env <= 0.93 else "Normal scoring"),
    }


def rule_bases(league: Any) -> Dict[str, float]:
    """The normal league number behind a rule slider, so the screen can show
    "20% of the cap" instead of an unexplained 0%."""
    out: Dict[str, float] = {"retention_slots": 3.0, "retention_max_pct": 50.0}
    try:
        from app.sim_engine.economy.cap_engine import NHL_CAP_FLOOR_RATIO
        from services.contract_economy import MAX_SALARY_SHARE_OF_CAP, league_minimum_aav

        delta = float((getattr(league, "governance_modifiers", None) or {}).get("min_salary_m", 0.0) or 0.0)
        out["floor_ratio"] = round(float(NHL_CAP_FLOOR_RATIO), 2)
        out["max_salary_pct"] = float(MAX_SALARY_SHARE_OF_CAP)
        out["min_salary_m"] = round(max(0.775, float(league_minimum_aav(league)) - delta), 3)
    except Exception:
        _log.debug("rule bases failed", exc_info=True)
    return out


def _team_label(session: Any) -> str:
    """Club name for the header (the id alone printed as "7")."""
    tid = str(getattr(session, "user_team_id", "") or "")
    try:
        from services.franchise_sim import _display_team

        team = (getattr(session, "team_by_id", None) or {}).get(tid)
        if team is not None:
            return str(_display_team(team) or tid)
    except Exception:
        _log.debug("team label failed", exc_info=True)
    return str(getattr(session, "user_team_name", "") or tid)


def payload(session: Any) -> Dict[str, Any]:
    st = ensure_state(session)
    vals = values(session)
    league = _league(session)
    gov_rules: Dict[str, Any] = {}
    try:
        from app.sim_engine.league.game_rules import rules_for

        gov_rules = dict(rules_for(league))
    except Exception:
        pass
    bases = rule_bases(league)
    changed = sum(1 for s in SLIDERS if abs(vals[s["id"]] - float(s["default"])) > 1e-9)
    return {
        "ok": True,
        "groups": [{"id": g, "label": l, "blurb": b} for g, l, b in GROUPS],
        "sliders": [dict(s, value=vals[s["id"]], **({"base": bases[s["id"]]} if s["id"] in bases else {})) for s in SLIDERS],
        "presets": [{k: p[k] for k in ("id", "label", "blurb")} for p in PRESETS],
        "preset": st.get("preset") or "standard",
        "changed": changed,
        "lock": lock_state(session),
        "history": list(st.get("history") or [])[:12],
        "environment": environment_summary(session),
        "rules": gov_rules,
        "team": _team_label(session),
        "season": getattr(session, "season_calendar_year", None),
        "saves": list_saves(),
        "pending_new_sim": bool(_read_pending()),
    }


def apply_preset(session: Any, preset_id: str) -> Dict[str, Any]:
    p = next((x for x in PRESETS if x["id"] == preset_id), None)
    if p is None:
        raise ValueError("Unknown preset")
    return set_values(session, dict(p["values"]), preset=p["label"], replace=True)


# ---------------------------------------------------------------------------
# Disk saves
# ---------------------------------------------------------------------------

_SAVE_LOCK = threading.Lock()


def save_dir() -> str:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(here, "saves")
    os.makedirs(d, exist_ok=True)
    return d


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(name or "").strip()).strip("-").lower()
    return (s or "franchise")[:48]


def _meta_for(session: Any, name: str) -> Dict[str, Any]:
    return {
        "name": str(name or "Franchise")[:60],
        "team": _team_label(session),
        "team_id": str(getattr(session, "user_team_id", "") or ""),
        "season": getattr(session, "season_calendar_year", None),
        "date": str(getattr(session, "current_date", "") or getattr(session, "calendar_date", "") or ""),
        "phase": str(getattr(session, "phase", "") or ""),
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "sliders_changed": sum(1 for v in (ensure_state(session).get("values") or {}).values() if v is not None),
    }


def save_to_disk(session: Any, name: str = "") -> Dict[str, Any]:
    name = str(name or "").strip() or f"{getattr(session, 'user_team_id', 'team')} {getattr(session, 'season_calendar_year', '')}".strip()
    slot = _slug(name)
    d = save_dir()
    meta = _meta_for(session, name)
    meta["slot"] = slot
    tmp = os.path.join(d, f".{slot}.tmp")
    with _SAVE_LOCK:
        # A background job may still be filling a list on the session: wait for it and write again.
        for attempt in range(10):
            try:
                with open(tmp, "wb") as fh:
                    pickle.dump(session, fh, protocol=pickle.HIGHEST_PROTOCOL)
                break
            except RuntimeError as exc:
                if "during iteration" not in str(exc) or attempt == 9:
                    raise
                time.sleep(0.2 * (attempt + 1))
        os.replace(tmp, os.path.join(d, f"{slot}.pkl"))
        with open(os.path.join(d, f"{slot}.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
    meta["bytes"] = os.path.getsize(os.path.join(d, f"{slot}.pkl"))
    return {"ok": True, "save": meta, "saves": list_saves()}


def list_saves() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    try:
        d = save_dir()
        for fn in os.listdir(d):
            if not fn.endswith(".json") or fn.startswith("_"):
                continue
            slot = fn[:-5]
            if not os.path.exists(os.path.join(d, f"{slot}.pkl")):
                continue
            try:
                with open(os.path.join(d, fn), encoding="utf-8") as fh:
                    meta = json.load(fh)
            except Exception:
                meta = {"name": slot}
            meta["slot"] = slot
            out.append(meta)
    except Exception:
        _log.debug("list saves failed", exc_info=True)
    out.sort(key=lambda m: str(m.get("saved_at") or ""), reverse=True)
    return out


def load_from_disk(slot: str) -> Any:
    slot = _slug(slot)
    path = os.path.join(save_dir(), f"{slot}.pkl")
    if not os.path.exists(path):
        raise ValueError("That save no longer exists.")
    with _SAVE_LOCK:
        with open(path, "rb") as fh:
            session = pickle.load(fh)
    try:
        from services.franchise_store import live_code_revision

        session.code_revision = live_code_revision() or str(getattr(session, "code_revision", "") or "")
    except Exception:
        pass
    try:
        session._draft_rankings_build_lock = threading.Lock()
    except Exception:
        pass
    apply(session)
    return session


# ---------------------------------------------------------------------------
# Carry sliders into a new sim
# ---------------------------------------------------------------------------

def _pending_path() -> str:
    return os.path.join(save_dir(), "_next_sim_sliders.json")


def _read_pending() -> Dict[str, Any]:
    try:
        with open(_pending_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def stage_new_sim(session: Optional[Any], carry: bool) -> Dict[str, Any]:
    """Remember (or forget) the current sliders for the next Begin Franchise."""
    path = _pending_path()
    if carry and session is not None:
        st = ensure_state(session)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"values": dict(st.get("values") or {}), "preset": st.get("preset") or "custom"}, fh)
    else:
        try:
            os.replace(path, path + ".used")
        except Exception:
            pass
    return {"ok": True, "carry": bool(carry)}


def adopt_pending(session: Any) -> None:
    """Called once after a new franchise starts: pick up staged sliders, else defaults."""
    data = _read_pending()
    if data:
        st = ensure_state(session)
        st["values"] = {k: _snap(SLIDER_BY_ID[k], v) for k, v in (data.get("values") or {}).items() if k in SLIDER_BY_ID}
        st["preset"] = str(data.get("preset") or "custom")
        st["history"] = [{"date": "", "season": getattr(session, "season_calendar_year", None), "what": "Carried over from the last sim"}]
        try:
            os.replace(_pending_path(), _pending_path() + ".used")
        except Exception:
            pass
    apply(session)
