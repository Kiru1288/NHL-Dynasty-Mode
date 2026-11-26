"""On-ice systems for the user's club: 12 categories, who fits, league-wide fits, and what
each system is doing to the box score.

Engine side: SimEngine/app/sim_engine/systems/tactics.py (+ playbook.py).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

FIT_GOOD = 65
FIT_POOR = 50

STAT_LABELS = {
    "vol": ("Shot attempts for", 1), "allow": ("Shot attempts against", -1), "xg": ("Shot quality (xG/shot)", 1),
    "pen": ("Penalties taken", -1), "hits": ("Hits", 0), "blk": ("Blocked shots", 1),
    "pp": ("Power-play scoring", 1), "pk": ("PP goals against", -1),
}
CHANCE_LABELS = {
    "RUSH_MEDIUM": "rush chances", "NET_FRONT": "net-front looks", "REBOUND": "rebounds", "SLOT": "slot shots",
    "HIGH_DANGER_SLOT": "high-danger shots", "POINT_SHOT": "point shots", "LOW_DANGER_PERIMETER": "perimeter shots",
    "ONE_TIMER": "one-timers", "PP_ONE_TIMER": "PP one-timers", "PP_SLOT": "PP slot shots", "SH_RUSH": "shorthanded rushes",
    "EV": "all 5v5 chances", "PP": "all PP chances",
}
_SNAP_KEYS = ("sog", "hit", "blk", "pim", "ppg", "cf", "ca", "xgf", "xga")


def _t():
    from app.sim_engine.systems import tactics

    return tactics


def _ce():
    from services import contract_economy as ce

    return ce


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _user_team(session: Any) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))


def _league_teams(session: Any) -> List[Any]:
    league = getattr(getattr(session, "sim", None), "league", None)
    return list(getattr(league, "teams", None) or [])


def _row(p: Any, team: Any, fit: Optional[int] = None) -> Dict[str, Any]:
    ce = _ce()
    out = {
        "id": str(ce._player_id(p)),
        "name": str(ce._player_name(p)),
        "pos": str(ce._position_bucket(p) or ""),
        "age": int(ce._player_age(p) or 0),
        "ovr": round(float(ce._player_ovr(p)), 1),
        "team_id": _tid(team),
        "team_abbr": ce._team_abbrev(team) if team is not None else "",
    }
    try:
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions

        out["cap_m"] = round(float(player_cap_hit_millions(p) or 0.0), 2)
    except Exception:
        pass
    if fit is not None:
        out["fit"] = fit
        out["grade"] = _t().grade(fit)
        out["fit_label"] = "Fits" if fit >= FIT_GOOD else ("Poor fit" if fit < FIT_POOR else "Okay")
    return out


def _sync_user_flag(session: Any) -> Any:
    team = _user_team(session)
    if team is not None:
        team._user_controlled_systems = True
        saved = getattr(session, "user_tactical_systems", None)
        if isinstance(saved, dict) and saved:
            t = _t()
            cur = dict(getattr(team, "tactical_systems", None) or {})
            cur.update({k: v for k, v in saved.items() if k in t.SYSTEMS and v in t.SYSTEMS[k]["options"]})
            team.tactical_systems = cur
    return team


def _chips(team: Any, cat: str, key: str, match: int) -> List[Dict[str, Any]]:
    """Plain-language effect chips for one option at this roster's match."""
    t = _t()
    opt = t.SYSTEMS[cat]["options"][key]
    chips = []
    for k, d in sorted(t.option_stat_deltas(team, cat, key, match).items(), key=lambda kv: -abs(kv[1])):
        label, good = STAT_LABELS.get(k, (k, 1))
        tone = "neutral" if good == 0 else ("good" if d * good > 0 else "bad")
        chips.append({"kind": "stat", "stat": k, "label": label, "pct": round(d * 100, 1), "tone": tone})
    s = t._scale(match)
    for src, scaled in (("pros", True), ("cons", False)):
        for (side, ct), v in (opt.get(src) or {}).items():
            m = 1.0 + (float(v) - 1.0) * (s if scaled else 1.0)
            pct = round((m - 1.0) * 100, 1)
            if abs(pct) < 0.5:
                continue
            good = (pct > 0) if side == "own" else (pct < 0)
            who = "for" if side == "own" else "against"
            chips.append({"kind": "chance", "label": f"{CHANCE_LABELS.get(ct, ct.lower())} {who}", "pct": pct,
                          "tone": "good" if good else "bad"})
    return chips[:7]


def _league_skaters(session: Any, exclude_tid: str) -> List[Any]:
    t = _t()
    return [(p, tm) for tm in _league_teams(session) if _tid(tm) != exclude_tid
            for p in (getattr(tm, "roster", None) or [])
            if not getattr(p, "retired", False) and t._pos(p) != "G" and t._ovr(p) >= 72]


def _team_rates(session: Any, team: Any) -> Dict[str, Any]:
    """Season-to-date team totals: standings plus the roster's ledger lines."""
    tid = _tid(team)
    rec = (getattr(getattr(session, "standings", None), "records", None) or {}).get(tid)
    out: Dict[str, float] = {"gp": float(getattr(rec, "gp", 0) or 0), "gf": float(getattr(rec, "gf", 0) or 0),
                             "ga": float(getattr(rec, "ga", 0) or 0)}
    ledger = getattr(session, "player_season_stats", None) or {}
    for k in _SNAP_KEYS:
        out[k] = 0.0
    for p in getattr(team, "roster", None) or []:
        row = ledger.get(str(getattr(p, "id", "") or "")) or {}
        for k in _SNAP_KEYS:
            try:
                out[k] += float(row.get(k, 0) or 0)
            except (TypeError, ValueError):
                pass
    return out


def _per_game(tot: Dict[str, float]) -> Optional[Dict[str, float]]:
    gp = tot.get("gp", 0)
    if gp < 1:
        return None
    cf, ca, xf, xa = tot.get("cf", 0), tot.get("ca", 0), tot.get("xgf", 0), tot.get("xga", 0)
    return {
        "gp": int(gp),
        "gf": round(tot["gf"] / gp, 2), "ga": round(tot["ga"] / gp, 2),
        "sog": round(tot["sog"] / gp, 1), "hits": round(tot["hit"] / gp, 1), "blk": round(tot["blk"] / gp, 1),
        "pim": round(tot["pim"] / gp, 1), "ppg": round(tot["ppg"] / gp, 2),
        "cf_pct": round(100 * cf / (cf + ca), 1) if cf + ca > 0 else None,
        "xgf_pct": round(100 * xf / (xf + xa), 1) if xf + xa > 0 else None,
    }


def _impact(session: Any, team: Any) -> Dict[str, Any]:
    now = _team_rates(session, team)
    season = _per_game(now)
    switches = getattr(session, "systems_switches", None) or {}
    out = {}
    for cat, sw in switches.items():
        snap = sw.get("snap") or {}
        before = _per_game(snap)
        diff = {k: now.get(k, 0) - snap.get(k, 0) for k in now}
        after = _per_game(diff)
        out[cat] = {"option": sw.get("option"), "from": sw.get("from"), "before": before, "after": after}
    return {"season": season, "since_switch": out}


def systems_payload(session: Any, league_top: int = 10) -> Dict[str, Any]:
    t = _t()
    team = _sync_user_flag(session)
    if team is None:
        return {"ok": False, "reason": "No team"}
    chosen = t.team_systems(team)
    uid = _tid(team)
    league = _league_skaters(session, uid)
    cats = []
    for cat in t.CATEGORY_ORDER:
        spec = t.SYSTEMS[cat]
        sel = chosen.get(cat) or t.DEFAULTS[cat]
        options = []
        for key, opt in spec["options"].items():
            match = t.system_match(team, cat, key)
            fit = t.team_fit(team, cat, key)
            options.append({
                "key": key, "label": opt["label"], "blurb": opt["blurb"], "team_fit": fit, "grade": t.grade(fit),
                "match": match, "learned": round(t.team_learned(team, cat, key), 1), "chips": _chips(team, cat, key, match),
                "skills_f": [t._skill_label(k) for k in list(opt.get("F", {}).keys())[:4]],
                "skills_d": [t._skill_label(k) for k in list(opt.get("D", {}).keys())[:4]],
            })
        cats.append({
            "key": cat, "label": spec["label"], "icon": spec.get("icon", ""), "strength": spec["strength"],
            "selected": sel, "options": options,
            "yours": _yours(team, cat, sel),
            "league_best": _league_best(league, cat, sel, league_top),
        })
    prof = t.stat_profile(team)
    return {
        "ok": True, "systems": chosen, "categories": cats,
        "profile": prof,
        "profile_chips": [{"stat": k, "label": STAT_LABELS[k][0], "pct": round((v - 1.0) * 100, 1),
                           "tone": "neutral" if STAT_LABELS[k][1] == 0 else ("good" if (v - 1.0) * STAT_LABELS[k][1] > 0 else "bad")}
                          for k, v in prof.items() if abs(v - 1.0) >= 0.005],
        "impact": _impact(session, team),
        "learn_max": t.LEARN_MAX,
        "scale_note": "Match compares an option with the others for your roster (60 = neutral). Upside is full at 75, gone at 45 and backfires below; costs always apply. Players learn a system over ~30 games (up to +8 fit).",
    }


def _yours(team: Any, cat: str, opt: str, detail: bool = False) -> List[Dict[str, Any]]:
    t = _t()
    out = []
    for p, _w in t.group_for(team, cat):
        f = t.player_fit(p, cat, opt)
        if f is None:
            continue
        r = _row(p, team, f)
        r["learned"] = round(t.learned_bonus(p, cat, opt), 1)
        if detail:
            bd = t.player_fit_breakdown(p, cat, opt)
            r["base"] = bd["base"]
            r["skills"] = bd["skills"][:4]
        out.append(r)
    out.sort(key=lambda r: -r["fit"])
    return out


def _league_best(league: List[Any], cat: str, opt: str, top: int) -> List[Dict[str, Any]]:
    t = _t()
    best = sorted(((t.player_fit(p, cat, opt, learned=False) or 0, p, tm) for p, tm in league), key=lambda x: -x[0])
    return [_row(p, tm, f) for f, p, tm in best[:top]]


def option_detail(session: Any, category: str, option: str, league_top: int = 12) -> Dict[str, Any]:
    """Preview one option: your players' fits with the skills behind them, and the league's best."""
    t = _t()
    if category not in t.SYSTEMS or option not in t.SYSTEMS[category]["options"]:
        raise ValueError("Unknown system")
    team = _sync_user_flag(session)
    if team is None:
        return {"ok": False, "reason": "No team"}
    uid = _tid(team)
    match = t.system_match(team, category, option)
    return {
        "ok": True, "category": category, "option": option, "match": match,
        "team_fit": t.team_fit(team, category, option), "chips": _chips(team, category, option, match),
        "yours": _yours(team, category, option, detail=True),
        "league_best": _league_best(_league_skaters(session, uid), category, option, league_top),
    }


def set_system(session: Any, category: str, option: str) -> Dict[str, Any]:
    t = _t()
    if category not in t.SYSTEMS or option not in t.SYSTEMS[category]["options"]:
        raise ValueError("Unknown system")
    team = _sync_user_flag(session)
    if team is None:
        raise ValueError("No team")
    cur = dict(t.team_systems(team))
    prev = cur.get(category)
    cur[category] = option
    team.tactical_systems = cur
    saved = dict(getattr(session, "user_tactical_systems", None) or {})
    saved[category] = option
    session.user_tactical_systems = saved
    if prev != option:
        sw = dict(getattr(session, "systems_switches", None) or {})
        sw[category] = {"option": option, "from": prev, "snap": _team_rates(session, team)}
        session.systems_switches = sw
    try:
        team._tac_cache = None
        team._tactic_profile_cache = None
        team._chance_mix_cache = None
    except Exception:
        pass
    return systems_payload(session)


def line_fit(session: Any, player_ids: List[str], unit: str = "fwd", limit: int = 12) -> Dict[str, Any]:
    """League-wide: who would fit best next to these players (chemistry + your systems)."""
    t = _t()
    team = _sync_user_flag(session)
    if team is None:
        return {"ok": False, "reason": "No team"}
    from app.sim_engine.systems.chemistry import calculate_pair_chemistry

    by_id: Dict[str, Any] = {}
    for tm in _league_teams(session):
        for p in getattr(tm, "roster", None) or []:
            by_id[str(getattr(p, "id", ""))] = (p, tm)
    mates = [by_id[i][0] for i in player_ids if i in by_id]
    if not mates:
        return {"ok": False, "reason": "Pick at least one player"}
    want = "D" if unit == "def" else "F"
    chosen = t.team_systems(team)
    ev_cats = [c for c in t.CATEGORY_ORDER if t.SYSTEMS[c]["strength"] == "EV"]
    rows = []
    for pid, (p, tm) in by_id.items():
        if p in mates or getattr(p, "retired", False) or t._pos(p) != want or t._ovr(p) < 70:
            continue
        try:
            chems = [float(calculate_pair_chemistry(p, m, {"team": team}).get("chemistry") or 60.0) for m in mates]
        except Exception:
            continue
        chem = sum(chems) / len(chems)
        sys_fit = sum((t.player_fit(p, c, chosen.get(c) or t.DEFAULTS[c], learned=tm is team) or 50) for c in ev_cats) / len(ev_cats)
        score = chem * 0.55 + sys_fit * 0.25 + t._ovr(p) * 0.20
        r = _row(p, tm)
        r.update({"chemistry": round(chem, 1), "system_fit": round(sys_fit), "grade": t.grade(sys_fit),
                  "score": round(score, 1), "on_your_team": tm is team})
        rows.append(r)
    rows.sort(key=lambda r: -r["score"])
    mine = [r for r in rows if r["on_your_team"]][:4]
    return {"ok": True, "unit": unit, "with": [_row(m, by_id[str(getattr(m, 'id', ''))][1]) for m in mates],
            "league": [r for r in rows if not r["on_your_team"]][:limit], "yours": mine}
