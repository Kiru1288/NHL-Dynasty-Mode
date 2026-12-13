"""Stats + advanced analytics block for the free-agent evaluation panel (D7).

Adds ``detail["fa_analytics"]`` to the free-agent detail payload:
  last_season  — basic line (GP/G/A/P/+/-/TOI or goalie line)
  advanced     — xG (ixG, xGF%), possession (CF%, FF%, HDCF%), finishing (Sh%),
                 rates (P/60), value (GAR, WAR), goalie GSAx / SV% / GAA
  career       — NHL totals plus the last five NHL seasons
Sources, in order: live season ledger (enriched with the same analytics as Stats
Central), then the archived season compact line, then career seasons.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import logging as _logging_swallow

_swallowed_log = _logging_swallow.getLogger(__name__)

_SKATER_ADV = (
    ("ixg", "ixG", 1), ("xgf_pct", "xGF%", 1), ("cf_pct", "CF%", 1), ("ff_pct", "FF%", 1),
    ("hdcf_pct", "HDCF%", 1), ("sh_pct", "Sh%", 1), ("pts_per_60", "P/60", 2), ("ixg_per_60", "ixG/60", 2),
    ("pdo", "PDO", 1), ("gar", "GAR", 1), ("war", "WAR", 1), ("offensive_gar", "Off GAR", 1),
    ("defensive_gar", "Def GAR", 1),
)
_GOALIE_ADV = (
    ("sv_pct", "SV%", 3), ("gaa", "GAA", 2), ("gsax", "GSAx", 1), ("war", "WAR", 1),
)


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


def _i(v: Any) -> int:
    n = _num(v)
    return int(n) if n is not None else 0


def _pct_norm(key: str, v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if key.endswith("_pct") and key not in ("sv_pct",) and abs(v) <= 1.0:
        return v * 100.0
    return v


def _ledger_row(session: Any, pid: str) -> Dict[str, Any]:
    row = dict(((getattr(session, "player_season_stats", None) or {}).get(pid) or {}))
    if _i(row.get("gp")) > 0:
        return row
    snap = getattr(session, "preseason_player_stats_snapshot", None) or {}
    if isinstance(snap, dict) and isinstance(snap.get(pid), dict) and _i(snap[pid].get("gp")) > 0:
        return dict(snap[pid])
    return {}


def _archive_row(session: Any, pid: str) -> Dict[str, Any]:
    arch = getattr(session, "player_season_archive", None) or {}
    if not isinstance(arch, dict):
        return {}
    for key in sorted(arch.keys(), reverse=True):
        rows = arch.get(key) or {}
        if isinstance(rows, dict) and isinstance(rows.get(pid), dict):
            out = dict(rows[pid])
            out.setdefault("season_year", key)
            return out
    return {}


def _career(player: Any) -> Dict[str, Any]:
    cs = getattr(player, "career_stats", None)
    seasons = [s for s in (cs.get("seasons") or [])] if isinstance(cs, dict) else []
    nhl = [s for s in seasons if isinstance(s, dict) and str(s.get("league") or "NHL").upper() == "NHL"]
    # Drop per-team splits when a TOT line exists for that season.
    tot_seasons = {str(s.get("season")) for s in nhl if str(s.get("team") or "").upper() == "TOT"}
    rows = [s for s in nhl if str(s.get("season")) not in tot_seasons or str(s.get("team") or "").upper() == "TOT"]
    rows.sort(key=lambda s: str(s.get("season") or ""))
    goalie = any(s.get("sv_pct") is not None or s.get("wins") is not None for s in rows)
    totals: Dict[str, Any] = {"seasons": len({str(s.get("season")) for s in rows}), "gp": sum(_i(s.get("gp")) for s in rows)}
    if goalie:
        totals["wins"] = sum(_i(s.get("wins") or s.get("w")) for s in rows)
        totals["shutouts"] = sum(_i(s.get("shutouts") or s.get("so")) for s in rows)
    else:
        g = sum(_i(s.get("g") or s.get("goals")) for s in rows)
        a = sum(_i(s.get("a") or s.get("assists")) for s in rows)
        totals.update({"g": g, "a": a, "pts": g + a})
        if totals["gp"]:
            totals["ppg"] = round((g + a) / totals["gp"], 2)
    recent = []
    for s in rows[-5:][::-1]:
        recent.append({
            "season": s.get("season"),
            "team": s.get("team") or s.get("team_abbrev"),
            "gp": _i(s.get("gp")),
            "g": s.get("g") if s.get("g") is not None else s.get("goals"),
            "a": s.get("a") if s.get("a") is not None else s.get("assists"),
            "pts": s.get("pts") if s.get("pts") is not None else s.get("points"),
            "plus_minus": s.get("plus_minus") if s.get("plus_minus") is not None else s.get("pm"),
            "sv_pct": s.get("sv_pct"),
            "gaa": s.get("gaa"),
            "wins": s.get("wins"),
        })
    return {"is_goalie": goalie, "totals": totals, "recent": recent}


def attach_fa_analytics(session: Any, player: Any, detail: Dict[str, Any]) -> Dict[str, Any]:
    try:
        pid = str(detail.get("player_id") or detail.get("id") or getattr(player, "id", "") or "")
        raw = _ledger_row(session, pid)
        source = "season_ledger" if raw else ""
        enriched: Dict[str, Any] = {}
        if raw:
            try:
                from app.sim_engine.generation.player_analytics import enrich_player_row

                enriched = dict(enrich_player_row(raw) or {})
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
                enriched = dict(raw)
        else:
            enriched = _archive_row(session, pid)
            source = "season_archive" if enriched else ""
        pos = str(enriched.get("position") or detail.get("position") or "").upper()
        goalie = pos.startswith("G")
        last: Dict[str, Any] = {}
        if enriched:
            gp = _i(enriched.get("gp") or enriched.get("games_played"))
            if goalie:
                last = {
                    "gp": gp, "w": enriched.get("wins") or enriched.get("w"),
                    "sv_pct": enriched.get("sv_pct") or enriched.get("save_pct"),
                    "gaa": enriched.get("gaa"), "so": enriched.get("shutouts") or enriched.get("so"),
                }
            else:
                toi = _num(enriched.get("toi_sec"))
                last = {
                    "gp": gp,
                    "g": enriched.get("g") if enriched.get("g") is not None else enriched.get("goals"),
                    "a": enriched.get("a") if enriched.get("a") is not None else enriched.get("assists"),
                    "pts": enriched.get("pts") if enriched.get("pts") is not None else enriched.get("points"),
                    "plus_minus": enriched.get("plus_minus"),
                    "shots": enriched.get("shots") or enriched.get("sog"),
                    "hits": enriched.get("hits"),
                    "blocks": enriched.get("blocks") or enriched.get("blk"),
                    "toi": (f"{int(toi / gp // 60)}:{int(toi / gp % 60):02d}" if toi and gp else None),
                }
            last["season"] = enriched.get("season") or enriched.get("season_year")
        adv: List[Dict[str, Any]] = []
        for key, label, dp in (_GOALIE_ADV if goalie else _SKATER_ADV):
            v = _pct_norm(key, _num(enriched.get(key)))
            if v is None:
                continue
            if key == "pdo" and v < 2:
                v *= 1000.0
            adv.append({"key": key, "label": label, "value": round(v, dp)})
        # Quick read for the GM: what kind of player the numbers say he is.
        reads: List[str] = []
        if not goalie and enriched:
            xgf = _pct_norm("xgf_pct", _num(enriched.get("xgf_pct")))
            cf = _pct_norm("cf_pct", _num(enriched.get("cf_pct")))
            sh = _pct_norm("sh_pct", _num(enriched.get("sh_pct")))
            war = _num(enriched.get("war"))
            if xgf is not None and xgf >= 53:
                reads.append("Drives play: his team wins the expected-goals battle with him on the ice.")
            elif xgf is not None and xgf <= 46:
                reads.append("Gets outchanced: expected goals tilt the wrong way with him out there.")
            if cf is not None and cf >= 53:
                reads.append("Strong possession numbers (CF%).")
            if sh is not None and sh >= 16:
                reads.append("Shooting % is high — some regression risk on his goal total.")
            elif sh is not None and 0 < sh <= 7:
                reads.append("Shooting % is low — goals could bounce back.")
            if war is not None and war >= 2.0:
                reads.append("Top-of-roster value by WAR.")
        detail["fa_analytics"] = {
            "source": source or None,
            "is_goalie": goalie,
            "last_season": last,
            "advanced": adv,
            "reads": reads,
            "career": _career(player),
        }
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return detail


# ---------------------------------------------------------------------------
# ANALYTICS AS A LEADING INDICATOR
#
# Every skater gets a season "analytics read": team-relative xGF% and shot share (his
# on-ice numbers against his teammates', so a good team doesn't flatter him), plus
# individual xG/60 and expected assists/60. Scored against the league by position, then
# compared with what his overall usually produces. The result is ``_analytics_gap``:
# "his underlying numbers play like overall + X", shrunk toward 0 on small samples.
#
# The gap is what drives breakouts: a player with strong underlying numbers whose minutes
# jump (traded somewhere that plays him, promoted up the lineup) breaks out. It also
# moves his hidden ceiling every season and is priced by analytics-minded front offices.

_AN_MIN_POOL_SEC = 200 * 60  # pool for league norms
_AN_SHRINK_MIN = 450.0  # minutes at which the read is half-trusted
_AN_WEIGHTS = {"F": (0.35, 0.15, 0.30, 0.20), "D": (0.45, 0.25, 0.10, 0.20)}


def _an_pos(row: Dict[str, Any], player: Any = None) -> str:
    pos = str(row.get("position") or getattr(player, "position", "") or "").upper()
    pos = pos.split(".")[-1]
    if pos.startswith("G"):
        return "G"
    return "D" if pos.startswith("D") else "F"


def _an_player_index(session: Any) -> Dict[str, Any]:
    league = getattr(getattr(session, "sim", None), "league", None)
    out: Dict[str, Any] = {}
    for team in getattr(league, "teams", None) or []:
        for attr in ("roster", "ahl_roster", "injured_reserve"):
            for p in getattr(team, attr, None) or []:
                pid = str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")
                if pid:
                    out[pid] = p
    for p in getattr(league, "free_agents", None) or []:
        pid = str(getattr(p, "id", "") or "")
        if pid:
            out.setdefault(pid, p)
    return out


def _an_ovr(player: Any) -> Optional[float]:
    try:
        from app.sim_engine.progression.development import _player_ovr99

        v = float(_player_ovr99(player))
        return v if v > 30 else None
    except Exception:
        return None


def refresh_analytics_reads(session: Any) -> Dict[str, Any]:
    """Compute and stamp every skater's analytics read from this season's ledger."""
    rows_all = getattr(session, "player_season_stats", None) or {}
    players = _an_player_index(session)
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    recs: List[Dict[str, Any]] = []
    for pid, row in rows_all.items():
        if not isinstance(row, dict) or str(row.get("stat_scope") or "regular_season") != "regular_season":
            continue
        toi = float(_num(row.get("toi_sec")) or 0.0)
        gp = _i(row.get("gp"))
        if toi < 60 * 60 or gp <= 0:
            continue
        pos = _an_pos(row, players.get(str(pid)))
        if pos == "G":
            continue
        xgf, xga = float(_num(row.get("xgf")) or 0), float(_num(row.get("xga")) or 0)
        cf, ca = float(_num(row.get("cf")) or 0), float(_num(row.get("ca")) or 0)
        if xgf + xga <= 0 or cf + ca <= 0:
            continue
        hrs = toi / 3600.0
        recs.append({
            "pid": str(pid), "team": str(row.get("team_id") or ""), "pos": pos, "toi": toi, "gp": gp,
            "on_xgf": xgf / (xgf + xga), "on_cf": cf / (cf + ca),
            "ix60": float(_num(row.get("ixg")) or 0) / hrs, "xa60": float(_num(row.get("xa")) or 0) / hrs,
        })
    if len(recs) < 40:
        return {"stamped": 0}
    # Team baselines (TOI-weighted), so the read is relative to his own club.
    team_sum: Dict[str, List[float]] = {}
    for r in recs:
        t = team_sum.setdefault(r["team"], [0.0, 0.0, 0.0])
        t[0] += r["on_xgf"] * r["toi"]
        t[1] += r["on_cf"] * r["toi"]
        t[2] += r["toi"]
    for r in recs:
        t = team_sum.get(r["team"]) or [0, 0, 0]
        tt = t[2] - r["toi"]
        if tt > 0:
            r["rel_xgf"] = r["on_xgf"] - (t[0] - r["on_xgf"] * r["toi"]) / tt
            r["rel_cf"] = r["on_cf"] - (t[1] - r["on_cf"] * r["toi"]) / tt
        else:
            r["rel_xgf"] = r["rel_cf"] = 0.0
    stamped = 0
    for pos in ("F", "D"):
        grp = [r for r in recs if r["pos"] == pos]
        pool = [r for r in grp if r["toi"] >= _AN_MIN_POOL_SEC] or grp
        if len(pool) < 20:
            continue
        norms = {}
        for k in ("rel_xgf", "rel_cf", "ix60", "xa60"):
            vals = [r[k] for r in pool]
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
            norms[k] = (mu, sd)
        w = _AN_WEIGHTS[pos]
        for r in grp:
            r["z"] = sum(wi * (r[k] - norms[k][0]) / norms[k][1] for wi, k in zip(w, ("rel_xgf", "rel_cf", "ix60", "xa60")))
            r["ovr"] = _an_ovr(players.get(r["pid"])) if players.get(r["pid"]) is not None else None
        fit = [r for r in pool if r.get("ovr") is not None]
        if len(fit) < 20:
            continue
        mx = sum(r["ovr"] for r in fit) / len(fit)
        mz = sum(r["z"] for r in fit) / len(fit)
        sxx = sum((r["ovr"] - mx) ** 2 for r in fit) or 1.0
        slope = sum((r["ovr"] - mx) * (r["z"] - mz) for r in fit) / sxx
        slope = max(0.04, slope)  # z per overall point the league usually shows
        for r in grp:
            p = players.get(r["pid"])
            if p is None or r.get("ovr") is None:
                continue
            expected = mz + slope * (r["ovr"] - mx)
            raw_gap = (r["z"] - expected) / slope
            mins = r["toi"] / 60.0
            trust = mins / (mins + _AN_SHRINK_MIN)
            gap = max(-8.0, min(8.0, raw_gap * trust))
            try:
                p._analytics_gap = round(gap, 2)
                p._analytics_toi_pg = round(r["toi"] / max(1, r["gp"]) / 60.0, 2)
                p._analytics_min = int(mins)
                p._analytics_team_id = r["team"]
                p._analytics_season = season
                p._analytics_rel_xgf = round(r["rel_xgf"] * 100.0, 1)
                stamped += 1
            except Exception:
                continue
    return {"stamped": stamped}


def roll_analytics_season(session: Any) -> int:
    """Year end: this season's read becomes last year's (blended with the year before)."""
    refresh_analytics_reads(session)
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    n = 0
    for p in _an_player_index(session).values():
        if int(getattr(p, "_analytics_season", 0) or 0) != season:
            continue
        if int(getattr(p, "_analytics_rolled_season", 0) or 0) == season:
            continue
        gap = float(getattr(p, "_analytics_gap", 0.0) or 0.0)
        prev = getattr(p, "_analytics_prev_gap", None)
        try:
            p._analytics_prev_gap = round(gap if prev is None else 0.65 * gap + 0.35 * float(prev), 2)
            p._analytics_prev_toi_pg = float(getattr(p, "_analytics_toi_pg", 0.0) or 0.0)
            p._analytics_prev_team = str(getattr(p, "_analytics_team_id", "") or "")
            p._analytics_rolled_season = season
            n += 1
        except Exception:
            continue
    return n


def check_opportunity_breakouts(session: Any) -> List[Dict[str, Any]]:
    """Strong underlying numbers + a real jump in minutes = a breakout, mid-season.

    Last year's analytics gap of +2 or better, this year's minutes up 2.5+ a game (1.5 if
    he changed teams), still driving play this year, 29 or younger, 12+ games in. Likely,
    not certain. Once per player per season.
    """
    import hashlib
    import random as _random

    season = int(getattr(session, "season_calendar_year", 0) or 0)
    uid = str(getattr(session, "user_team_id", "") or "")
    league = getattr(getattr(session, "sim", None), "league", None)
    out: List[Dict[str, Any]] = []
    for team in getattr(league, "teams", None) or []:
        tid = str(getattr(team, "team_id", "") or "")
        for p in list(getattr(team, "roster", None) or []):
            if int(getattr(p, "_analytics_breakout_season", 0) or 0) == season:
                continue
            prev_gap = getattr(p, "_analytics_prev_gap", None)
            if prev_gap is None or float(prev_gap) < 2.0:
                continue
            if int(getattr(p, "_analytics_season", 0) or 0) != season:
                continue
            try:
                age = int(getattr(getattr(p, "identity", None), "age", None) or getattr(p, "age", 30))
            except (TypeError, ValueError):
                age = 30
            if age > 29:
                continue
            row = (getattr(session, "player_season_stats", None) or {}).get(str(getattr(p, "id", "")), {}) or {}
            if _i(row.get("gp")) < 12:
                continue
            now_toi = float(getattr(p, "_analytics_toi_pg", 0.0) or 0.0)
            prev_toi = float(getattr(p, "_analytics_prev_toi_pg", 0.0) or 0.0)
            moved = str(getattr(p, "_analytics_prev_team", "") or "") not in ("", tid)
            jump = now_toi - prev_toi
            if jump < (1.5 if moved else 2.5):
                continue
            if float(getattr(p, "_analytics_gap", 0.0) or 0.0) < 0.5:
                continue
            seed = int(hashlib.md5(f"breakout:{getattr(p, 'id', '')}:{season}".encode()).hexdigest()[:8], 16)
            r = _random.Random(seed)
            chance = max(0.40, min(0.90, 0.45 + 0.10 * (float(prev_gap) - 2.0) + 0.05 * (jump - 2.0)))
            p._analytics_breakout_season = season  # one roll a season
            if r.random() > chance:
                continue
            res = _apply_breakout(p, float(prev_gap), jump, r, season)
            if not res:
                continue
            res.update({"player_id": str(getattr(p, "id", "")), "team_id": tid, "moved": moved, "jump_min": round(jump, 1),
                        "prev_gap": round(float(prev_gap), 1)})
            out.append(res)
            _announce_breakout(session, p, team, res, is_user=(tid == uid))
    return out


def _apply_breakout(p: Any, prev_gap: float, jump: float, r: Any, season: int) -> Optional[Dict[str, Any]]:
    try:
        from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01
        from app.sim_engine.progression.development import (
            _player_ovr99,
            add_ceiling_shift,
            allocate_growth_to_attributes,
            apply_attribute_deltas,
            ensure_displayed_ovr_delta,
            refresh_hidden_edge,
        )
    except Exception:
        return None
    step = max(1.5, min(4.5, prev_gap * 0.55 + jump * 0.15 + r.uniform(-0.4, 0.6)))
    before = _player_ovr99(p)
    add_ceiling_shift(p, step * 0.6, season=season, reason="analytics breakout")
    try:
        ovr_before01 = player_current_ovr_01(p)
        deltas = allocate_growth_to_attributes(p, step / 99.0, phase="SPIKE")
        apply_attribute_deltas(p, deltas)
        ensure_displayed_ovr_delta(p, ovr_before_01=ovr_before01, target_display_delta=step, rng=r, phase="SPIKE", tolerance=0.45)
        persist_recomputed_ovr(p)
    except Exception:
        return None
    refresh_hidden_edge(p)
    after = _player_ovr99(p)
    try:
        p.development_trend = "Breakout"
        p._last_ovr_change_reason = "Analytics breakout: more minutes, same underlying numbers"
    except Exception:
        pass
    return {"ovr_before": round(before), "ovr_after": round(after), "step": round(after - before, 1)}


def _announce_breakout(session: Any, p: Any, team: Any, res: Dict[str, Any], *, is_user: bool) -> None:
    name = str(getattr(getattr(p, "identity", None), "name", "") or getattr(p, "name", "") or "He")
    tname = str(getattr(team, "name", "") or "")
    how = "since the trade" if res.get("moved") else "with a bigger role"
    headline = f"{name} is breaking out {how}"
    summary = (f"{name} is up to {res['ovr_after']} overall (from {res['ovr_before']}). His underlying numbers were "
               f"always there; now he's playing {res['jump_min']:+.1f} more minutes a night and the production followed.")
    try:
        from app.sim_engine.franchise.state import _record_storyline

        _record_storyline(session, {"headline": headline, "summary": summary, "team_id": str(getattr(team, "team_id", "") or ""),
                                    "category": "player_development", "type": "breakout", "priority": "HIGH" if is_user else "NORMAL",
                                    "heat": 78 if is_user else 55, "player_id": str(getattr(p, "id", "")), "player_name": name})
    except Exception:
        pass
    if is_user:
        try:
            from services.franchise_sim import _append_showcase_popup

            _append_showcase_popup(session, f"an_breakout:{getattr(p, 'id', '')}:{getattr(session, 'season_calendar_year', '')}",
                                   {"kind": "breaking_news", "headline": f"BREAKOUT: {name}", "summary": summary,
                                    "source_label": "Analytics desk", "player_id": str(getattr(p, "id", "")), "player_name": name,
                                    "team_name": tname, "interrupt_sim": False})
        except Exception:
            pass
