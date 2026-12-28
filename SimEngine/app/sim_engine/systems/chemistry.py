from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math
import random
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


PERSONALITIES = (
    "leader",
    "quiet_professional",
    "glue_guy",
    "high_ego_star",
    "intense_competitor",
    "low_maintenance",
    "mentor",
    "streaky_confidence",
    "young_skilled",
    "veteran_stabilizer",
    "balanced",
)

PLAYSTYLES = (
    "sniper",
    "playmaker",
    "power_forward",
    "two_way",
    "grinder",
    "puck_mover",
    "shutdown",
    "offensive_defenseman",
    "defensive_defenseman",
    "hybrid_goalie",
    "butterfly_goalie",
    "balanced",
)

_DEFAULT_PROFILE = {
    "personality": "balanced",
    "playstyle": "two_way",
    "leadership": 50,
    "ego": 50,
    "work_ethic": 50,
    "coachability": 50,
    "adaptability": 50,
    "temperament": 50,
    "competitiveness": 50,
    "loyalty": 50,
    "defensive_buy_in": 50,
    "pressure_response": 50,
    "room_presence": 50,
}

_ARCHETYPE_PLAYSTYLE_MAP = {
    "playmaker": "playmaker",
    "playmaker_f": "playmaker",
    "playmaker_w": "playmaker",
    "playmaker_c": "playmaker",
    "sniper": "sniper",
    "sniper_f": "sniper",
    "sniper_w": "sniper",
    "power_forward": "power_forward",
    "power_forward_f": "power_forward",
    "power": "power_forward",
    "two_way": "two_way",
    "two_way_f": "two_way",
    "two_way_forward": "two_way",
    "two_way_w": "two_way",
    "two_way_d": "two_way",
    "two_way_defenseman": "two_way",
    "grinder": "grinder",
    "grinder_f": "grinder",
    "enforcer": "grinder",
    "enforcer_f": "grinder",
    "scoring_forward": "sniper",
    "scoring_w": "sniper",
    "puck_mover": "puck_mover",
    "puck_moving_d": "puck_mover",
    "puck_moving_defenseman": "puck_mover",
    "mobile_defenseman": "puck_mover",
    "shutdown": "shutdown",
    "shutdown_d": "shutdown",
    "stay_at_home": "defensive_defenseman",
    "stay_at_home_d": "defensive_defenseman",
    "defensive_d": "defensive_defenseman",
    "defensive_defenseman": "defensive_defenseman",
    "offensive_d": "offensive_defenseman",
    "offensive_defenseman": "offensive_defenseman",
    "hybrid_g": "hybrid_goalie",
    "hybrid_goalie": "hybrid_goalie",
    "hybrid": "hybrid_goalie",
    "butterfly_g": "butterfly_goalie",
    "butterfly_goalie": "butterfly_goalie",
    "balanced_g": "balanced",
    "balanced_f": "two_way",
    "balanced": "balanced",
}

# Coach system string (normalized) -> (favored playstyles, penalized playstyles)
_COACH_SYSTEM_FIT: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "balanced": (("two_way", "playmaker", "sniper", "shutdown", "puck_mover"), ()),
    "defense_first": (("shutdown", "defensive_defenseman", "grinder", "two_way"), ("offensive_defenseman",)),
    "defensive": (("shutdown", "defensive_defenseman", "grinder", "two_way"), ("offensive_defenseman", "sniper")),
    "shutdown": (("shutdown", "defensive_defenseman", "grinder"), ("offensive_defenseman", "playmaker")),
    "offense_first": (("sniper", "playmaker", "offensive_defenseman", "power_forward"), ("grinder",)),
    "offensive": (("sniper", "playmaker", "offensive_defenseman", "power_forward"), ("grinder",)),
    "attack": (("sniper", "playmaker", "offensive_defenseman"), ("shutdown",)),
    "run_and_gun": (("sniper", "playmaker", "offensive_defenseman"), ("grinder", "shutdown")),
    "young_fast": (("sniper", "playmaker", "puck_mover", "two_way"), ("grinder",)),
    "speed": (("sniper", "playmaker", "puck_mover"), ("grinder", "power_forward")),
    "puck_possession": (("playmaker", "puck_mover", "two_way"), ("enforcer",)),
    "forecheck": (("grinder", "power_forward", "two_way"), ("playmaker",)),
    "trap": (("shutdown", "defensive_defenseman", "grinder"), ("offensive_defenseman", "sniper")),
}

# Rating groups each coach system leans on (weights). Read by coach_system_fit_score.
_COACH_SYSTEM_DEMAND: Dict[str, Dict[str, float]] = {
    "balanced": {},
    "defense_first": {"def": 2.0, "phy": 1.0, "iqm": 1.0},
    "defensive": {"def": 2.0, "phy": 1.0, "iqm": 1.0},
    "shutdown": {"def": 2.0, "phy": 1.2, "iqm": 0.8},
    "offense_first": {"off": 1.5, "pm": 1.5, "pc": 1.0},
    "offensive": {"off": 1.5, "pm": 1.5, "pc": 1.0},
    "attack": {"off": 1.5, "pm": 1.2, "skg": 1.0},
    "run_and_gun": {"skg": 1.5, "off": 1.2, "pm": 1.2},
    "young_fast": {"skg": 2.0, "pm": 1.0, "pc": 1.0},
    "speed": {"skg": 2.0, "pc": 1.0, "pm": 0.8},
    "puck_possession": {"pm": 1.5, "pc": 1.5, "iqm": 1.0},
    "forecheck": {"phy": 1.5, "skg": 1.3, "def": 0.8},
    "trap": {"def": 1.8, "iqm": 1.4, "phy": 0.6},
}

# Chemistry blend (Dec 2026). On-ice fit from ratings is the core; time together,
# personality and the coach's system sit around it. Calibrated on a 32-team save so
# the league mean and spread match the old score (the sim's results curves read it).
_W_FIT = 0.55
_W_FAMILIARITY = 0.20
_W_PERSONALITY = 0.15
_W_COACH = 0.10
# Bump when the scoring model changes so chemistry cached inside old saves is rebuilt.
CHEM_MODEL_VERSION = 2
_CHEM_CAL_SCALE = 1.3
_CHEM_CAL_SHIFT = -11.5

_FAMILIARITY_GAME_BASE = 0.80  # was 0.42: ~70 games to reach the bonus, i.e. never
# Learning curve: every game a unit plays together builds chemistry toward a
# ceiling. Bad-fit units have the most room to grow, so time fixes a bad line.
_LEARN_GAMES = 25.0          # games for ~63% of the growth (≈58 for ~90%)
_LEARN_CEIL_TARGET = 78.0    # growth pulls a pair toward this score
_LEARN_CEIL_MIN = 5.0        # even great pairs still gain a little
_LEARN_CEIL_MAX = 24.0       # a broken pair can gain up to this much
_GAMES_APART_DECAY = 0.25    # games-together lost per day spent on different units
_FAMILIARITY_HEAVY_MINUTES_MULT = 1.55
_FAMILIARITY_WEEKLY_DECAY = 0.35
_EGO_TENSION_EACH_THRESHOLD = 80.0

_PERSONALITY_SYNERGY_POINTS = {
    ("leader", "young_skilled"): 10,
    ("leader", "streaky_confidence"): 8,
    ("glue_guy", "high_ego_star"): 8,
    ("glue_guy", "intense_competitor"): 7,
    ("high_ego_star", "glue_guy"): 8,
    ("high_ego_star", "high_ego_star"): -14,
    ("high_ego_star", "intense_competitor"): -8,
    ("mentor", "young_skilled"): 9,
    ("veteran_stabilizer", "young_skilled"): 8,
    ("young_skilled", "leader"): 10,
    ("young_skilled", "mentor"): 9,
}

_PLAYSTYLE_SYNERGY_POINTS = {
    ("playmaker", "sniper"): 18,
    ("sniper", "playmaker"): 18,
    ("playmaker", "power_forward"): 9,
    ("power_forward", "playmaker"): 9,
    ("sniper", "power_forward"): 7,
    ("power_forward", "sniper"): 7,
    ("puck_mover", "shutdown"): 15,
    ("shutdown", "puck_mover"): 15,
    ("offensive_defenseman", "defensive_defenseman"): 14,
    ("defensive_defenseman", "offensive_defenseman"): 14,
    ("two_way", "sniper"): 6,
    ("two_way", "playmaker"): 6,
    ("two_way", "power_forward"): 5,
    ("grinder", "sniper"): 5,
    ("grinder", "playmaker"): 4,
    ("sniper", "sniper"): -5,
    ("playmaker", "playmaker"): -3,
    ("offensive_defenseman", "offensive_defenseman"): -6,
    ("puck_mover", "puck_mover"): -4,
}


def _chemistry_profile_is_materialized(raw: Any) -> bool:
    return isinstance(raw, dict) and raw.get("_materialized") is True


def _normalize_arch_key(raw: Any) -> str:
    return str(raw or "").lower().replace(" ", "_").replace("-", "_")


def resolve_playstyle_from_player(player: Any) -> str:
    """Authoritative playstyle for chemistry from archetype, player_type, and dossier playstyle."""
    ps = str(getattr(player, "playstyle", None) or getattr(player, "player_type", "") or "").lower().replace(" ", "_").replace("-", "_")
    if ps in PLAYSTYLES:
        return ps
    if ps in _ARCHETYPE_PLAYSTYLE_MAP:
        return _ARCHETYPE_PLAYSTYLE_MAP[ps]
    for key in ("archetype", "_generated_profile", "player_type"):
        arch = _normalize_arch_key(getattr(player, key, ""))
        if arch in _ARCHETYPE_PLAYSTYLE_MAP:
            return _ARCHETYPE_PLAYSTYLE_MAP[arch]
        for frag, mapped in _ARCHETYPE_PLAYSTYLE_MAP.items():
            if frag and frag in arch:
                return mapped
    prof = getattr(player, "chemistry_profile", None)
    if isinstance(prof, dict):
        cur = str(prof.get("playstyle") or "")
        if cur in PLAYSTYLES and cur not in ("", "balanced", "two_way"):
            return cur
    inferred = _inferred_playstyle_cached(player)
    return inferred if inferred in PLAYSTYLES else "two_way"


def sync_chemistry_playstyle_from_player(player: Any) -> bool:
    """Refresh stored chemistry playstyle when archetype/ratings identity changes."""
    if player is None:
        return False
    want = resolve_playstyle_from_player(player)
    prof = getattr(player, "chemistry_profile", None)
    if not isinstance(prof, dict):
        return False
    cur = str(prof.get("playstyle") or "")
    if cur == want:
        return False
    prof = dict(prof)
    prof["playstyle"] = want
    prof["_materialized"] = True
    setattr(player, "chemistry_profile", prof)
    try:
        player._chem_profile_memo = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def _chemistry_profile_is_stub(player: Any, raw: Any) -> bool:
    if not isinstance(raw, dict) or not raw:
        return True
    if raw.get("_materialized") is not True:
        return True
    want = resolve_playstyle_from_player(player)
    current = str(raw.get("playstyle") or "")
    if current in ("two_way", "balanced", "") and want not in ("two_way", "balanced", ""):
        return True
    if current not in ("two_way", "balanced", ""):
        return False
    return _inferred_playstyle_cached(player) in _DISTINCTIVE_PLAYSTYLES


def invalidate_team_chemistry_cache(team: Any) -> None:
    try:
        setattr(team, "_chemistry_cache", None)
        setattr(team, "_unit_chem_cache", {})
        setattr(team, "_chemistry_room_sig", "")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def bump_team_familiarity_version(team: Any) -> None:
    try:
        v = int(getattr(team, "_chemistry_fam_version", 0) or 0) + 1
        setattr(team, "_chemistry_fam_version", v)
        setattr(team, "_unit_chem_cache", {})
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _roster_signature(team: Any) -> str:
    ids = sorted(_player_id(p) for p in _team_players(team) if _player_id(p))
    return "|".join(ids)


def _games_together(a: Any, b: Any) -> float:
    ga = dict(getattr(a, "chemistry_games", None) or {})
    gb = dict(getattr(b, "chemistry_games", None) or {})
    ida, idb = _player_id(a), _player_id(b)
    vals = [v for v in (_to_num(ga.get(idb), -1.0), _to_num(gb.get(ida), -1.0)) if v >= 0]
    return sum(vals) / len(vals) if vals else 0.0


def _bump_games_together(a: Any, b: Any, delta: float) -> None:
    ida, idb = _player_id(a), _player_id(b)
    if not ida or not idb:
        return
    ga = dict(getattr(a, "chemistry_games", None) or {})
    gb = dict(getattr(b, "chemistry_games", None) or {})
    ga[idb] = round(max(0.0, _to_num(ga.get(idb), 0.0) + delta), 2)
    gb[ida] = round(max(0.0, _to_num(gb.get(ida), 0.0) + delta), 2)
    setattr(a, "chemistry_games", ga)
    setattr(b, "chemistry_games", gb)


def _pair_form(a: Any, b: Any) -> Dict[str, float]:
    """Rolling on-ice form of a pair: ema (-1..1) and games actually played together."""
    fa = dict(getattr(a, "chemistry_form", None) or {})
    fb = dict(getattr(b, "chemistry_form", None) or {})
    rows = [r for r in (fa.get(_player_id(b)), fb.get(_player_id(a))) if isinstance(r, dict)]
    if not rows:
        return {"ema": 0.0, "n": 0.0}
    return {
        "ema": sum(_to_num(r.get("ema"), 0.0) for r in rows) / len(rows),
        "n": max(_to_num(r.get("n"), 0.0) for r in rows),
    }


def _bump_pair_form(a: Any, b: Any, perf: float) -> None:
    for x, y in ((a, b), (b, a)):
        yid = _player_id(y)
        if not yid:
            continue
        form = dict(getattr(x, "chemistry_form", None) or {})
        row = dict(form.get(yid) or {})
        n = _to_num(row.get("n"), 0.0)
        ema = _to_num(row.get("ema"), 0.0)
        alpha = 0.5 if n < 1 else 0.22
        row["ema"] = round(ema + alpha * (perf - ema), 3)
        row["n"] = n + 1.0
        form[yid] = row
        setattr(x, "chemistry_form", form)


# Expected points per game for one player, by unit depth (fwd lines 1-4, D pairs 1-3).
_EXP_PTS_FWD = {1: 0.78, 2: 0.55, 3: 0.36, 4: 0.22}
_EXP_PTS_DEF = {1: 0.45, 2: 0.30, 3: 0.20}


def unit_game_performance(
    group: List[Any],
    ledger: Optional[Dict[str, Any]],
    snap: Optional[Dict[str, Any]],
    unit_idx: int = 2,
    is_defense: bool = False,
) -> Optional[Dict[str, float]]:
    """How the unit actually played this game, from its ledger deltas.

    Blends counting stats (points vs what that depth of unit should produce),
    on-ice goal differential, and shot quality share (xGF%, falling back to CF%).
    Returns perf in -1..1, or None when no box data exists for the game.
    """
    if not isinstance(ledger, dict) or not isinstance(snap, dict):
        return None

    def _d(row: Dict[str, Any], before: Dict[str, Any], k: str) -> float:
        return _to_num(row.get(k), 0.0) - _to_num(before.get(k), 0.0)

    pts = gd = xgf = xga = cf = ca = 0.0
    n = 0
    for p in group:
        pid = str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")
        row = ledger.get(pid) if pid else None
        if not isinstance(row, dict):
            pid = _player_id(p)
            row = ledger.get(pid) if pid else None
        if not isinstance(row, dict):
            continue
        before = snap.get(pid) or {}
        if _d(row, before, "gp") <= 0:
            continue
        n += 1
        pts += _d(row, before, "g") + _d(row, before, "a")
        gf_on, ga_on = _d(row, before, "gf_on"), _d(row, before, "ga_on")
        gd += (gf_on - ga_on) if (gf_on or ga_on) else _d(row, before, "plus_minus")
        xgf += _d(row, before, "xgf")
        xga += _d(row, before, "xga")
        cf += _d(row, before, "cf")
        ca += _d(row, before, "ca")
    if n == 0:
        return None
    exp_tbl = _EXP_PTS_DEF if is_defense else _EXP_PTS_FWD
    exp = exp_tbl.get(int(unit_idx), min(exp_tbl.values()))
    pts_edge = clamp((pts / n - exp) / 0.8, -1.0, 1.0)
    gd_edge = clamp((gd / n) / 1.5, -1.0, 1.0)
    if xgf + xga > 0.05:
        share = xgf / (xgf + xga)
        shot_edge = clamp((share - 0.5) / 0.2, -1.0, 1.0)
    elif cf + ca >= 1.0:
        share = cf / (cf + ca)
        shot_edge = clamp((share - 0.5) / 0.15, -1.0, 1.0)
    else:
        share = 0.5
        shot_edge = 0.0
    perf = clamp(0.35 * pts_edge + 0.30 * gd_edge + 0.35 * shot_edge, -1.0, 1.0)
    return {"perf": perf, "pts": pts, "gd": gd, "share": share}


def chemistry_growth_factor(perf: Optional[float]) -> float:
    """Good games build chemistry, bad ones wear it down; average games barely move it."""
    if perf is None:
        return 0.25  # no box data: slow, neutral drift
    if perf >= 0.0:
        return clamp(perf * 1.7, 0.0, 1.5)
    return clamp(perf * 0.7, -0.5, 0.0)


def learning_curve(base_score: float, games: float, adaptability: float = 50.0, ego_clash: bool = False) -> Dict[str, float]:
    """Chemistry built from time together. Returns gain so far, the ceiling, and progress."""
    learn = 0.75 + 0.5 * clamp(adaptability, 0.0, 100.0) / 100.0 - (0.15 if ego_clash else 0.0)
    learn = clamp(learn, 0.55, 1.3)
    ceiling = clamp((_LEARN_CEIL_TARGET - float(base_score)) * 0.65, _LEARN_CEIL_MIN, _LEARN_CEIL_MAX)
    t = 1.0 - math.exp(-max(0.0, float(games)) * learn / _LEARN_GAMES)
    games_to_90 = (_LEARN_GAMES * math.log(10.0)) / learn
    return {
        "gain": ceiling * t,
        "ceiling": ceiling,
        "progress": t,
        "games_left": max(0.0, games_to_90 - float(games)),
        "learn_rate": learn,
    }


def _bump_pair_familiarity(a: Any, b: Any, delta: float) -> None:
    ida, idb = _player_id(a), _player_id(b)
    if not ida or not idb:
        return
    ra = dict(getattr(a, "chemistry_relationships", None) or {})
    rb = dict(getattr(b, "chemistry_relationships", None) or {})
    ra[idb] = clamp(_to_num(ra.get(idb), 50.0) + delta, 0.0, 100.0)
    rb[ida] = clamp(_to_num(rb.get(ida), 50.0) + delta, 0.0, 100.0)
    setattr(a, "chemistry_relationships", ra)
    setattr(b, "chemistry_relationships", rb)


def apply_post_game_familiarity(
    team: Any,
    rng: Optional[random.Random] = None,
    ledger: Optional[Dict[str, Any]] = None,
    snap: Optional[Dict[str, Any]] = None,
) -> int:
    """After each game, linemates build chemistry only if the unit actually played well.

    Familiarity (knowing each other) still grows with shared ice, faster after good
    games. Chemistry time ("games together") is credited by on-ice results: counting
    stats, goal differential and shot share. Bad games wear it back down.
    """
    rng = rng if isinstance(rng, random.Random) else random.Random()
    updated = 0
    roster = _team_players(team)
    if not roster:
        return 0

    def _toi_weight(p: Any) -> float:
        sec = float(getattr(p, "toi_sec", 0) or getattr(p, "_gm_segment_toi_sec", 0) or 0)
        if sec <= 0:
            share = float(getattr(p, "_gm_toi_share", 0) or 0)
            sec = share * 1200.0 if share > 0 else 600.0
        return clamp(0.55 + (sec / 1140.0) * 0.9, 0.55, 1.55)

    fwd_groups: Dict[int, List[Any]] = {}
    def_groups: Dict[int, List[Any]] = {}
    for p in roster:
        pos = _player_position(p)
        if pos == "G":
            continue
        if pos in ("D", "LD", "RD"):
            idx = getattr(p, "_gm_game_pair_idx", None)
            if idx is None:
                idx = getattr(p, "_deployed_pair_rank", None)
            if idx is not None:
                def_groups.setdefault(int(idx), []).append(p)
        else:
            idx = getattr(p, "_gm_game_line_idx", None)
            if idx is None:
                idx = getattr(p, "_deployed_line_rank", None)
            if idx is not None:
                fwd_groups.setdefault(int(idx), []).append(p)

    units = [(k, g, False) for k, g in fwd_groups.items()] + [(k, g, True) for k, g in def_groups.items()]
    for unit_idx, group, is_d in units:
        if len(group) < 2:
            continue
        unit_mult = sum(_toi_weight(p) for p in group) / len(group)
        perf_row = unit_game_performance(group, ledger, snap, unit_idx=unit_idx, is_defense=is_d)
        perf = perf_row["perf"] if perf_row else None
        fam_mult = 1.0 if perf is None else clamp(0.6 + 0.6 * (perf + 0.5), 0.45, 1.4)
        delta = _FAMILIARITY_GAME_BASE * unit_mult * fam_mult + rng.uniform(-0.05, 0.08)
        # Heavy minutes count more (0.55-1.55 games' worth), scaled by how well they played.
        games_credit = clamp(unit_mult, 0.55, 1.55) * chemistry_growth_factor(perf)
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                _bump_pair_familiarity(group[i], group[j], delta)
                _bump_games_together(group[i], group[j], games_credit)
                if perf is not None:
                    _bump_pair_form(group[i], group[j], perf)
                updated += 2
    if updated:
        bump_team_familiarity_version(team)
        invalidate_team_chemistry_cache(team)
    return updated


def decay_familiarity_on_trade(player: Any, former_teammate_ids: List[str]) -> None:
    """Slow fade when separated; remove direct link when traded away."""
    games = dict(getattr(player, "chemistry_games", None) or {})
    for tid in former_teammate_ids:
        games.pop(tid, None)
    setattr(player, "chemistry_games", games)
    form = dict(getattr(player, "chemistry_form", None) or {})
    for tid in former_teammate_ids:
        form.pop(tid, None)
    setattr(player, "chemistry_form", form)
    rel = dict(getattr(player, "chemistry_relationships", None) or {})
    for tid in former_teammate_ids:
        if tid in rel:
            rel[tid] = clamp(_to_num(rel.get(tid), 50.0) - 8.0, 0.0, 100.0)
            if rel[tid] < 12.0:
                rel.pop(tid, None)
    setattr(player, "chemistry_relationships", rel)


def _current_teammate_units(team: Any, session: Optional[Any] = None) -> Dict[str, int]:
    """Map player id -> unit id (line or pair index) for current projected deployment."""
    projected = _project_lines_for_team(team, session=session)
    out: Dict[str, int] = {}
    for li, group in enumerate(projected.get("forward_lines") or []):
        for p in group:
            pid = _player_id(p)
            if pid:
                out[pid] = int(li)
    for pi, group in enumerate(projected.get("defense_pairs") or []):
        for p in group:
            pid = _player_id(p)
            if pid:
                out[pid] = 100 + int(pi)
    return out


def apply_familiarity_apart_decay(team: Any, session: Optional[Any] = None) -> int:
    """Decay familiarity only between teammates no longer on the same line/pair."""
    roster = _team_players(team)
    units = _current_teammate_units(team, session=session)
    roster_ids = {_player_id(p) for p in roster}
    touched = 0
    for p in roster:
        pid = _player_id(p)
        rel = dict(getattr(p, "chemistry_relationships", None) or {})
        if not rel:
            continue
        my_unit = units.get(pid)
        for tid, v in list(rel.items()):
            if str(tid).startswith("_") or tid not in roster_ids:
                continue
            if my_unit is not None and units.get(tid) == my_unit:
                continue
            rel[tid] = clamp(_to_num(v, 50.0) - _FAMILIARITY_WEEKLY_DECAY, 0.0, 100.0)
            if rel[tid] < 8.0:
                rel.pop(tid, None)
        setattr(p, "chemistry_relationships", rel)
        games = dict(getattr(p, "chemistry_games", None) or {})
        if games:
            for tid, g in list(games.items()):
                if tid not in roster_ids:
                    games.pop(tid, None)
                    continue
                if my_unit is not None and units.get(tid) == my_unit:
                    continue
                g2 = _to_num(g, 0.0) - _GAMES_APART_DECAY
                if g2 <= 0.5:
                    games.pop(tid, None)
                else:
                    games[tid] = round(g2, 2)
            setattr(p, "chemistry_games", games)
        touched += 1
    if touched:
        bump_team_familiarity_version(team)
        invalidate_team_chemistry_cache(team)
    return touched


def handle_trade_chemistry_separation(player: Any, former_team: Any) -> None:
    """Fade pair familiarity when a player leaves the organization."""
    if player is None or former_team is None:
        return
    pid = _player_id(player)
    former_ids = [_player_id(p) for p in _team_players(former_team) if _player_id(p) and _player_id(p) != pid]
    decay_familiarity_on_trade(player, former_ids)
    for tm in _team_players(former_team):
        tid = _player_id(tm)
        if not tid or tid == pid:
            continue
        rel = dict(getattr(tm, "chemistry_relationships", None) or {})
        if pid not in rel:
            continue
        rel[pid] = clamp(_to_num(rel.get(pid), 50.0) - 8.0, 0.0, 100.0)
        if rel[pid] < 12.0:
            rel.pop(pid, None)
        setattr(tm, "chemistry_relationships", rel)
    bump_team_familiarity_version(former_team)
    invalidate_team_chemistry_cache(former_team)


def _deployed_unit_signature(team: Any) -> str:
    parts: List[str] = []
    for p in _team_players(team):
        parts.append(
            f"{_player_id(p)}:{getattr(p, '_deployed_line_rank', '')}:{getattr(p, '_deployed_pair_rank', '')}"
        )
    return "|".join(sorted(parts))


def get_cached_unit_chemistry_score(
    team: Any,
    unit_kind: str,
    players: List[Any],
    calc_fn: Any,
    context: Optional[Dict[str, Any]] = None,
) -> float:
    ids = tuple(sorted(_player_id(p) for p in players if _player_id(p)))
    if len(ids) < 2:
        return 55.0
    fam_ver = int(getattr(team, "_chemistry_fam_version", 0) or 0)
    deploy_sig = _deployed_unit_signature(team)
    key = (str(unit_kind), ids, fam_ver, deploy_sig, CHEM_MODEL_VERSION)
    cache = getattr(team, "_unit_chem_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(team, "_unit_chem_cache", cache)
    hit = cache.get(key)
    if hit is not None:
        return float(hit)
    ctx = dict(context or {})
    ctx["team"] = team
    val = float(calc_fn(players, context=ctx).get("chemistry", 55))
    cache[key] = val
    return val


_DISTINCTIVE_PLAYSTYLES = frozenset(
    {
        "playmaker",
        "sniper",
        "power_forward",
        "grinder",
        "offensive_defenseman",
        "defensive_defenseman",
        "puck_mover",
        "shutdown",
        "hybrid_goalie",
        "butterfly_goalie",
    }
)

# (rng seed, archetype text, position) -> inferred playstyle. _infer_playstyle reads only
# those inputs and its rng is freshly seeded per player, so the result is a pure function.
_INFERRED_PLAYSTYLE_CACHE: Dict[Tuple[str, str, str], str] = {}


def _inferred_playstyle_cached(player: Any) -> str:
    arch = str(
        getattr(player, "archetype", "")
        or getattr(player, "_generated_profile", "")
        or getattr(player, "player_type", "")
        or ""
    )
    key = (_canonical_player_id(player) or _player_name(player), arch, _player_position(player))
    hit = _INFERRED_PLAYSTYLE_CACHE.get(key)
    if hit is None:
        if len(_INFERRED_PLAYSTYLE_CACHE) > 50000:
            _INFERRED_PLAYSTYLE_CACHE.clear()
        hit = _infer_playstyle(player, _player_chemistry_rng(player))
        _INFERRED_PLAYSTYLE_CACHE[key] = hit
    return hit


def _player_chemistry_rng(player: Any) -> random.Random:
    seed = _canonical_player_id(player) or _player_name(player)
    return random.Random(seed)


def _personality_synergy_points(personality_a: str, personality_b: str) -> float:
    a = str(personality_a or "balanced")
    b = str(personality_b or "balanced")
    return float(
        _PERSONALITY_SYNERGY_POINTS.get((a, b), 0.0)
        + _PERSONALITY_SYNERGY_POINTS.get((b, a), 0.0)
    )


def _playstyle_synergy_points(playstyle_a: str, playstyle_b: str) -> float:
    a = str(playstyle_a or "balanced")
    b = str(playstyle_b or "balanced")
    return float(
        _PLAYSTYLE_SYNERGY_POINTS.get((a, b), 0.0)
        + _PLAYSTYLE_SYNERGY_POINTS.get((b, a), 0.0)
    )


def materialize_roster_chemistry_profiles(team: Any) -> int:
    """Ensure every roster player has an inferred, persisted chemistry profile."""
    count = 0
    for p in _team_players(team):
        before = _chemistry_profile_is_stub(p, getattr(p, "chemistry_profile", None))
        ensure_player_chemistry_profile(p, _player_chemistry_rng(p))
        if before:
            count += 1
    return count


def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else float(value)


def _to_num(v: Any, default: float = 50.0) -> float:
    try:
        n = float(v)
        if n != n:  # nan
            return default
        return n
    except Exception:
        return default


def _canonical_player_id(player: Any) -> str:
    raw = (
        getattr(player, "id", None)
        or getattr(player, "player_id", None)
        or getattr(player, "_ledger_player_id", None)
        or getattr(player, "external_player_id", None)
        or getattr(player, "uid", None)
        or ""
    )
    s = str(raw or "").strip()
    if not s:
        return ""
    if s.isdigit():
        return f"NHL_{s}"
    return s


def _canonical_player_id_from_string(value: Any) -> str:
    s = str(value or "").strip()
    if not s:
        return ""
    if s.isdigit():
        return f"NHL_{s}"
    return s


def _player_id(player: Any) -> str:
    return _canonical_player_id(player)


def _pair_index_key(ida: Any, idb: Any) -> str:
    a = _canonical_player_id_from_string(ida)
    b = _canonical_player_id_from_string(idb)
    if not a or not b:
        return ""
    left, right = sorted([a, b])
    return f"{left}|{right}"


def build_pair_index(pair_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in pair_rows or []:
        if not isinstance(row, dict):
            continue
        key = _pair_index_key(row.get("player_a_id"), row.get("player_b_id"))
        if key:
            out[key] = row
    return out


def _collect_pair_rows_from_report(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for unit in list(report.get("lines") or []) + list(report.get("pairs") or []):
        if not isinstance(unit, dict):
            continue
        for row in list(unit.get("pair_links") or []):
            if isinstance(row, dict):
                rows.append(row)
    for row in list(report.get("deployed_pair_links") or []):
        if isinstance(row, dict):
            rows.append(row)
    for row in list(report.get("top_connections") or []):
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _player_name(player: Any) -> str:
    ident = getattr(player, "identity", None)
    if ident is not None and getattr(ident, "name", None):
        return str(ident.name)
    return str(getattr(player, "name", None) or "Player")


def _player_position(player: Any) -> str:
    ident = getattr(player, "identity", None)
    pos = getattr(ident, "position", None) if ident is not None else getattr(player, "position", None)
    if hasattr(pos, "value"):
        return str(pos.value).upper()
    return str(pos or "").upper()


def _player_age(player: Any) -> int:
    ident = getattr(player, "identity", None)
    try:
        if ident is not None and getattr(ident, "age", None) is not None:
            return int(ident.age)
        return int(getattr(player, "age", 24) or 24)
    except Exception:
        return 24


def safe_get_psych(player: Any) -> Dict[str, float]:
    psych = getattr(player, "psych", None)
    if psych is None:
        return {"morale": 0.80, "confidence": 0.5, "role_satisfaction": 0.5}

    conf = getattr(psych, "confidence", None)
    if conf is None:
        conf = getattr(psych, "confidence_level", 0.5)

    return {
        "morale": clamp(_to_num(getattr(psych, "morale", 0.80), 0.80), 0.0, 1.0),
        "confidence": clamp(_to_num(conf, 0.5), 0.0, 1.0),
        "role_satisfaction": clamp(_to_num(getattr(psych, "role_satisfaction", 0.5), 0.5), 0.0, 1.0),
    }


def _infer_personality(player: Any, rng: random.Random) -> str:
    age = _player_age(player)
    pos = _player_position(player)
    traits = getattr(player, "traits", None)
    leadership = _to_num(getattr(traits, "leadership", 0.5), 0.5)
    ego = _to_num(getattr(traits, "ego", 0.5), 0.5)
    work_ethic = _to_num(getattr(traits, "work_ethic", 0.5), 0.5)
    volatility = _to_num(getattr(traits, "volatility", 0.5), 0.5)

    if age >= 33 and leadership > 0.58:
        return rng.choice(["mentor", "veteran_stabilizer", "leader"])
    if age <= 21:
        return rng.choice(["young_skilled", "streaky_confidence", "balanced"])
    if ego > 0.7:
        return "high_ego_star"
    if leadership > 0.68 and work_ethic > 0.6:
        return "leader"
    if volatility > 0.62:
        return "intense_competitor"
    if pos == "G":
        return rng.choice(["quiet_professional", "balanced", "low_maintenance"])
    return rng.choice(["glue_guy", "quiet_professional", "balanced", "low_maintenance"])


def _infer_playstyle(player: Any, rng: random.Random) -> str:
    arch = str(
        getattr(player, "archetype", "")
        or getattr(player, "_generated_profile", "")
        or getattr(player, "player_type", "")
        or ""
    ).lower().replace(" ", "_").replace("-", "_")
    pos = _player_position(player)
    if arch in _ARCHETYPE_PLAYSTYLE_MAP:
        return _ARCHETYPE_PLAYSTYLE_MAP[arch]
    if pos == "G":
        if "hybrid" in arch:
            return "hybrid_goalie"
        if "butterfly" in arch:
            return "butterfly_goalie"
        return "balanced"
    if "sniper" in arch:
        return "sniper"
    if "playmaker" in arch:
        return "playmaker"
    if "power" in arch:
        return "power_forward"
    if "grinder" in arch or "enforcer" in arch:
        return "grinder"
    if "offensive_d" in arch or "offensive_defenseman" in arch or arch == "offensive_d":
        return "offensive_defenseman"
    if (
        "defensive_d" in arch
        or "shutdown" in arch
        or "stay_at_home" in arch
        or arch == "defensive_d"
    ):
        return "defensive_defenseman"
    if "two_way" in arch or "two_way_f" in arch:
        return "two_way"
    if pos == "D":
        return rng.choice(["shutdown", "puck_mover", "defensive_defenseman", "two_way"])
    return rng.choice(["two_way", "grinder", "playmaker", "balanced"])


def get_player_chemistry_profile(player: Any) -> Dict[str, Any]:
    prof = getattr(player, "chemistry_profile", None)
    if isinstance(prof, dict):
        # Pure function of the stored profile; called ~60k times a sim month. Memo on
        # the player keyed by the profile's contents (any change recomputes); hand
        # back a copy so callers never share the cached dict.
        key = (id(prof), tuple(prof.items()))
        memo = getattr(player, "_chem_profile_memo", None)
        if isinstance(memo, tuple) and len(memo) == 2 and memo[0] == key:
            return dict(memo[1])
        out = _clean_chemistry_profile(prof)
        try:
            player._chem_profile_memo = (key, dict(out))
        except Exception:
            pass
        return out
    return dict(_DEFAULT_PROFILE)


def _clean_chemistry_profile(prof: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(_DEFAULT_PROFILE)
    out.update(prof)
    for k in _DEFAULT_PROFILE:
        if k in ("personality", "playstyle"):
            continue
        out[k] = int(round(clamp(_to_num(out.get(k), 50.0), 0.0, 100.0)))
    if out.get("personality") not in PERSONALITIES:
        out["personality"] = "balanced"
    if out.get("playstyle") not in PLAYSTYLES:
        out["playstyle"] = "balanced"
    return out


def ensure_player_chemistry_profile(player: Any, rng: Optional[random.Random] = None) -> Dict[str, Any]:
    if player is None:
        return dict(_DEFAULT_PROFILE)
    raw_prof = getattr(player, "chemistry_profile", None)
    if not _chemistry_profile_is_stub(player, raw_prof):
        sync_chemistry_playstyle_from_player(player)
        existing = get_player_chemistry_profile(player)
        if getattr(player, "chemistry_relationships", None) is None:
            setattr(player, "chemistry_relationships", {})
        if getattr(player, "chemistry_history", None) is None:
            setattr(player, "chemistry_history", [])
        return existing

    rng = rng if isinstance(rng, random.Random) else _player_chemistry_rng(player)

    traits = getattr(player, "traits", None)
    psych = safe_get_psych(player)

    def s(v: float) -> int:
        return int(round(clamp(v, 0.0, 100.0)))

    leadership = s((_to_num(getattr(traits, "leadership", 0.5), 0.5) * 100.0) + rng.uniform(-8, 8))
    ego = s((_to_num(getattr(traits, "ego", 0.5), 0.5) * 100.0) + rng.uniform(-10, 10))
    work_ethic = s((_to_num(getattr(traits, "work_ethic", 0.5), 0.5) * 100.0) + rng.uniform(-8, 8))
    coachability = s((_to_num(getattr(traits, "coachability", 0.5), 0.5) * 100.0) + rng.uniform(-8, 8))
    adaptability = s((_to_num(getattr(traits, "adaptability", 0.5), 0.5) * 100.0) + rng.uniform(-10, 10))
    competitiveness = s((_to_num(getattr(traits, "competitiveness", 0.5), 0.5) * 100.0) + rng.uniform(-8, 8))
    loyalty = s((_to_num(getattr(traits, "loyalty", 0.5), 0.5) * 100.0) + rng.uniform(-10, 10))
    pressure_response = s((psych["confidence"] * 100.0) + rng.uniform(-10, 10))
    temperament = s((100.0 - _to_num(getattr(traits, "volatility", 0.5), 0.5) * 100.0) + rng.uniform(-10, 10))
    room_presence = s(0.55 * leadership + 0.30 * competitiveness + 0.15 * loyalty + rng.uniform(-7, 7))
    defensive_buy_in = s(0.45 * coachability + 0.35 * work_ethic + 0.20 * temperament + rng.uniform(-8, 8))

    prof = {
        "personality": _infer_personality(player, rng),
        "playstyle": resolve_playstyle_from_player(player),
        "leadership": leadership,
        "ego": ego,
        "work_ethic": work_ethic,
        "coachability": coachability,
        "adaptability": adaptability,
        "temperament": temperament,
        "competitiveness": competitiveness,
        "loyalty": loyalty,
        "defensive_buy_in": defensive_buy_in,
        "pressure_response": pressure_response,
        "room_presence": room_presence,
        "_materialized": True,
    }
    setattr(player, "chemistry_profile", prof)
    if getattr(player, "chemistry_relationships", None) is None:
        setattr(player, "chemistry_relationships", {})
    if getattr(player, "chemistry_history", None) is None:
        setattr(player, "chemistry_history", [])
    return prof


def personality_compatibility(
    player_a: Any,
    player_b: Any,
    profile_a: Optional[Dict[str, Any]] = None,
    profile_b: Optional[Dict[str, Any]] = None,
) -> float:
    pa = profile_a if profile_a is not None else ensure_player_chemistry_profile(player_a)
    pb = profile_b if profile_b is not None else ensure_player_chemistry_profile(player_b)
    comp = 0.58
    combos = {
        ("leader", "young_skilled"): 0.16,
        ("mentor", "young_skilled"): 0.18,
        ("glue_guy", "high_ego_star"): 0.08,
        ("veteran_stabilizer", "streaky_confidence"): 0.10,
    }
    comp += combos.get((pa["personality"], pb["personality"]), 0.0)
    comp += combos.get((pb["personality"], pa["personality"]), 0.0)
    if pa["personality"] == "high_ego_star" and pb["personality"] == "high_ego_star":
        comp -= 0.20
    comp -= abs(pa["ego"] - pb["ego"]) / 220.0
    comp += (min(pa["temperament"], pb["temperament"]) - 50.0) / 260.0
    return clamp(comp, 0.0, 1.0)


def playstyle_compatibility(
    player_a: Any,
    player_b: Any,
    profile_a: Optional[Dict[str, Any]] = None,
    profile_b: Optional[Dict[str, Any]] = None,
) -> float:
    sa = (profile_a or ensure_player_chemistry_profile(player_a)).get("playstyle", "balanced")
    sb = (profile_b or ensure_player_chemistry_profile(player_b)).get("playstyle", "balanced")
    if sa == sb:
        return 0.62
    bonuses = {
        ("playmaker", "sniper"): 0.22,
        ("sniper", "playmaker"): 0.22,
        ("two_way", "sniper"): 0.10,
        ("two_way", "playmaker"): 0.10,
        ("shutdown", "puck_mover"): 0.20,
        ("defensive_defenseman", "offensive_defenseman"): 0.22,
    }
    penalties = {
        ("offensive_defenseman", "offensive_defenseman"): -0.15,
    }
    base = 0.54 + bonuses.get((sa, sb), 0.0) + penalties.get((sa, sb), 0.0)
    if sa in ("hybrid_goalie", "butterfly_goalie") or sb in ("hybrid_goalie", "butterfly_goalie"):
        base = 0.50
    return clamp(base, 0.0, 1.0)


def position_fit_score(player: Any, slot: str = "") -> float:
    """0–100 positional/slot fit for EV, PP, or PK contexts."""
    pos = _player_position(player)
    slot_u = str(slot or "").upper()
    if not slot_u:
        return 72.0
    if slot_u in ("STARTER", "BACKUP", "THIRD"):
        return 90.0 if pos == "G" else 25.0
    if slot_u in ("LD", "RD", "D1", "D2"):
        if pos in ("D", "LD", "RD"):
            if slot_u == "LD" and pos == "RD":
                return 62.0
            if slot_u == "RD" and pos == "LD":
                return 62.0
            return 88.0
        return 35.0
    if slot_u == "C":
        return 92.0 if pos == "C" else (70.0 if pos in ("LW", "RW", "W", "F") else 30.0)
    if slot_u in ("LW", "RW"):
        if pos == slot_u:
            return 90.0
        if pos in ("C", "LW", "RW", "W", "F"):
            return 74.0
        return 32.0
    if slot_u in ("F1", "F2", "F"):
        return 82.0 if pos in ("C", "LW", "RW", "W", "F") else 40.0
    return 70.0


def _normalize_coach_system_key(raw: Any) -> str:
    s = str(raw or "").lower().replace(" ", "_").replace("-", "_")
    if not s:
        return "balanced"
    for key in _COACH_SYSTEM_FIT:
        if key in s:
            return key
    if "defense" in s or "shutdown" in s or "trap" in s:
        return "defensive"
    if "offense" in s or "attack" in s or "gun" in s:
        return "offensive"
    if "young" in s or "fast" in s or "speed" in s:
        return "young_fast"
    if "possession" in s or "cycle" in s:
        return "puck_possession"
    if "forecheck" in s or "pressure" in s:
        return "forecheck"
    return "balanced"


def coach_system_fit_score(
    player: Any,
    team: Any = None,
    profile: Optional[Dict[str, Any]] = None,
) -> float:
    prof = profile if profile is not None else ensure_player_chemistry_profile(player)
    buy_in = _to_num(prof.get("defensive_buy_in", 50), 50.0)
    coachability = _to_num(prof.get("coachability", 50), 50.0)
    adaptability = _to_num(prof.get("adaptability", 50), 50.0)
    coach = getattr(team, "coach", None) if team is not None else None
    style_raw = getattr(coach, "system", None) or getattr(coach, "style", None) or getattr(team, "system", None)
    sys_key = _normalize_coach_system_key(style_raw)
    favored, penalized = _COACH_SYSTEM_FIT.get(sys_key, _COACH_SYSTEM_FIT["balanced"])
    # What the system asks of a player, read from his ratings (not his archetype label):
    # does he have the tools the coach's game needs?
    demand = _COACH_SYSTEM_DEMAND.get(sys_key, {})
    if demand:
        try:
            from app.sim_engine.systems.line_fit import full_profile

            g = full_profile(player)["g"]
            tot = sum(demand.values())
            have = sum(g.get(k, 65.0) * w for k, w in demand.items()) / tot
            tools = clamp(50.0 + (have - 82.0) * 2.5, 0.0, 100.0)
        except Exception:
            tools = 50.0
    else:
        tools = 60.0
    attitude = 0.40 * buy_in + 0.32 * coachability + 0.28 * adaptability
    return clamp(0.5 * attitude + 0.5 * tools, 0.0, 100.0)


def _played_unit_index(player: Any) -> Optional[float]:
    """0-based sheet rank, or the last game's line when no sheet has been saved.

    Defence reads ``_deployed_pair_rank``. A stored 0 is the top unit, not a missing value.
    """
    pos = str(
        getattr(getattr(getattr(player, "identity", None), "position", None), "value", None)
        or getattr(getattr(player, "identity", None), "position", None)
        or getattr(player, "position", "")
        or ""
    ).upper()
    keys = ("_deployed_pair_rank", "_gm_game_pair_idx") if pos in ("D", "LD", "RD", "DEF", "DEFENSE") else (
        "_deployed_line_rank",
        "_gm_game_line_idx",
    )
    for key in keys:
        raw = getattr(player, key, None)
        if raw is None:
            continue
        try:
            return float(int(raw))
        except (TypeError, ValueError):
            continue
    return None


def usage_satisfaction_score(player: Any) -> float:
    psych = safe_get_psych(player)
    role = psych["role_satisfaction"] * 100.0
    conf = psych["confidence"] * 100.0
    morale = psych["morale"] * 100.0
    deployed = _played_unit_index(player)
    expect = getattr(player, "_deserved_line_idx", None)
    if deployed is not None and expect is not None:
        try:
            gap = abs(float(deployed) - float(expect))
            streak = int(getattr(player, "_line_gap_streak", 0) or 0)
        except (TypeError, ValueError):
            gap, streak = 0.0, 0
        # One line for a game or two is a coach's choice. Two lines, or one line
        # held for three games, is the complaint.
        if gap >= 2.0 or (gap >= 0.99 and streak >= 3):
            role = clamp(role - gap * 8.0, 0.0, 100.0)
    return clamp(0.45 * role + 0.30 * morale + 0.25 * conf, 0.0, 100.0)


def calculate_pair_chemistry(player_a: Any, player_b: Any, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    context = context or {}
    # Optional caller-owned memo for search loops that re-score the same pairing while
    # nothing about the players changes (e.g. the forward-line optimizer).
    memo = context.get("_pair_memo")
    if isinstance(memo, dict):
        mk = (
            id(player_a),
            id(player_b),
            str(context.get("slot_a") or ""),
            str(context.get("slot_b") or ""),
            id(context.get("team")),
        )
        hit = memo.get(mk)
        if hit is not None and hit[0] is player_a and hit[1] is player_b:
            return hit[2]
        ctx_plain = {k: v for k, v in context.items() if k != "_pair_memo"}
        out = calculate_pair_chemistry(player_a, player_b, ctx_plain)
        memo[mk] = (player_a, player_b, out)
        return out
    pa = ensure_player_chemistry_profile(player_a, context.get("rng"))
    pb = ensure_player_chemistry_profile(player_b, context.get("rng"))
    psych_a = safe_get_psych(player_a)
    psych_b = safe_get_psych(player_b)
    rel_a = dict(getattr(player_a, "chemistry_relationships", None) or {})
    rel_b = dict(getattr(player_b, "chemistry_relationships", None) or {})
    ida = _player_id(player_a)
    idb = _player_id(player_b)
    familiarity = 0.0
    fam_count = 0
    if idb in rel_a:
        familiarity += _to_num(rel_a.get(idb), 0.0)
        fam_count += 1
    if ida in rel_b:
        familiarity += _to_num(rel_b.get(ida), 0.0)
        fam_count += 1
    familiarity = familiarity / fam_count if fam_count else 50.0

    p_comp = personality_compatibility(player_a, player_b, profile_a=pa, profile_b=pb)
    s_comp = playstyle_compatibility(player_a, player_b, profile_a=pa, profile_b=pb)
    pos_a, pos_b = _player_position(player_a), _player_position(player_b)
    fit_unit = "defense" if pos_a in ("D", "LD", "RD") and pos_b in ("D", "LD", "RD") else "forward"
    try:
        from app.sim_engine.systems.line_fit import pair_fit

        fit_score, fit_reasons, fit_concerns = pair_fit(player_a, player_b, fit_unit)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        fit_score, fit_reasons, fit_concerns = 62, [], []
    mood = (psych_a["morale"] + psych_b["morale"] + psych_a["confidence"] + psych_b["confidence"]) / 4.0
    ego_a = _to_num(pa.get("ego"), 50.0)
    ego_b = _to_num(pb.get("ego"), 50.0)
    tension_pen = max(0.0, (ego_a + ego_b - 120.0) / 220.0)
    team = context.get("team")
    pos_fit = (
        position_fit_score(player_a, str(context.get("slot_a") or ""))
        + position_fit_score(player_b, str(context.get("slot_b") or ""))
    ) / 2.0
    coach_fit = (
        coach_system_fit_score(player_a, team, profile=pa)
        + coach_system_fit_score(player_b, team, profile=pb)
    ) / 2.0
    usage = (usage_satisfaction_score(player_a) + usage_satisfaction_score(player_b)) / 2.0
    role_balance = clamp(100.0 - abs(ego_a - ego_b) * 0.55, 0.0, 100.0)
    morale = mood * 100.0

    # Ratings fit is the core; morale and usage are reported in scheme_fit but not scored.
    # Archetype labels are no longer scored (they double-counted and ignored skill level).
    score01 = (
        _W_FIT * (fit_score / 100.0)
        + _W_FAMILIARITY * (familiarity / 100.0)
        + _W_PERSONALITY * p_comp
        + _W_COACH * (coach_fit / 100.0)
        - 0.08 * tension_pen
    )
    raw = score01 * 100.0 * _CHEM_CAL_SCALE + _CHEM_CAL_SHIFT
    # A player out of his natural slot costs a little (88 = natural spot).
    raw += (pos_fit - 88.0) * 0.15
    # Personality pairings (mentor + young skill, two big stars): one entry per pair.
    pers_a, pers_b = str(pa.get("personality") or "balanced"), str(pb.get("personality") or "balanced")
    synergy_bonus = 0.5 * float(_PERSONALITY_SYNERGY_POINTS.get((pers_a, pers_b), _PERSONALITY_SYNERGY_POINTS.get((pers_b, pers_a), 0.0)))
    if ego_a > _EGO_TENSION_EACH_THRESHOLD and ego_b > _EGO_TENSION_EACH_THRESHOLD:
        over = min(ego_a, ego_b) - _EGO_TENSION_EACH_THRESHOLD
        synergy_bonus -= min(14.0, 4.0 + over * 0.35)
    # Time together: a learning curve on games played as a unit. It replaces the old
    # familiarity >= 80 bonus (reached after ~70 games, so almost never). Bad fits have
    # the most room to grow; adaptable players learn faster, two big egos slower.
    base_score = clamp(raw + synergy_bonus, 0.0, 100.0)
    games_tog = _games_together(player_a, player_b)
    curve = learning_curve(
        base_score,
        games_tog,
        adaptability=(_to_num(pa.get("adaptability"), 50.0) + _to_num(pb.get("adaptability"), 50.0)) / 2.0,
        ego_clash=ego_a > _EGO_TENSION_EACH_THRESHOLD and ego_b > _EGO_TENSION_EACH_THRESHOLD,
    )
    score = int(round(clamp(base_score + curve["gain"], 0.0, 100.0)))
    scheme = {
        "position_fit": int(round(pos_fit)),
        "linemate_compatibility": int(round(clamp(fit_score, 0, 100))),
        "role_balance": int(round(role_balance)),
        "coach_system_fit": int(round(coach_fit)),
        "familiarity": int(round(clamp(familiarity, 0, 100))),
        "morale": int(round(clamp(morale, 0, 100))),
        "usage_satisfaction": int(round(usage)),
    }
    # Name the actual relationship so the lineup screen can say why two players work,
    # rather than showing a bare number the GM cannot act on.
    reasons: List[str] = list(fit_reasons[:3]) + list(fit_concerns[:2])
    if pa["personality"] == "high_ego_star" and pb["personality"] == "high_ego_star":
        reasons.append("Two high-ego stars competing for the same touches")
    if "young_skilled" in (pa["personality"], pb["personality"]) and (
        "mentor" in (pa["personality"], pb["personality"])
        or "leader" in (pa["personality"], pb["personality"])
    ):
        reasons.append("Veteran steadies the young skill")
    if curve["gain"] >= 3.0:
        reasons.append(f"Earned chemistry: +{int(round(curve['gain']))} from playing well together")
    elif games_tog < 1.0:
        reasons.append("Untested pairing")
    form = _pair_form(player_a, player_b)
    if form["n"] >= 3 and form["ema"] <= -0.15:
        reasons.append("Struggling together on the ice: chemistry is slipping")
    return {
        "player_a_id": ida,
        "player_b_id": idb,
        "player_a_name": _player_name(player_a),
        "player_b_name": _player_name(player_b),
        "chemistry": score,
        "label": chemistry_label(score),
        "familiarity": scheme["familiarity"],
        "fit": int(fit_score),
        "fit_reasons": list(fit_reasons),
        "fit_concerns": list(fit_concerns),
        "reasons": reasons,
        "scheme_fit": scheme,
        "time_together": {
            "games": round(games_tog, 1),
            "gain": round(curve["gain"], 1),
            "ceiling": round(curve["ceiling"], 1),
            "progress": round(curve["progress"], 3),
            "games_left": round(curve["games_left"], 1),
            "base": int(round(base_score)),
            "played": round(form["n"], 0),
            "form": round(form["ema"], 2),
        },
    }


def _unit_time_together(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average of the unit's pair learning curves, for the lines / chemistry screens."""
    rows = [p.get("time_together") for p in pairs if isinstance(p.get("time_together"), dict)]
    if not rows:
        return {}
    n = float(len(rows))
    return {
        "games": round(sum(r["games"] for r in rows) / n, 1),
        "gain": round(sum(r["gain"] for r in rows) / n, 1),
        "ceiling": round(sum(r["ceiling"] for r in rows) / n, 1),
        "progress": round(sum(r["progress"] for r in rows) / n, 3),
        "games_left": round(max(r["games_left"] for r in rows), 1),
        "played": round(max(_to_num(r.get("played"), 0.0) for r in rows), 0),
        "form": round(sum(_to_num(r.get("form"), 0.0) for r in rows) / n, 2),
    }


def chemistry_label(score: float) -> str:
    s = clamp(_to_num(score, 50.0), 0.0, 100.0)
    if s < 30:
        return "Broken"
    if s < 45:
        return "Awkward"
    if s < 60:
        return "Neutral"
    if s < 75:
        return "Connected"
    if s < 90:
        return "Strong"
    return "Elite"


def chemistry_trend_label(delta: float) -> str:
    d = _to_num(delta, 0.0)
    if d > 1.5:
        return "↑ improving"
    if d < -1.5:
        return "↓ slipping"
    return "→ stable"


def _line_identity(players: List[Any], score: int, styles: Optional[List[str]] = None) -> Tuple[str, str]:
    if styles is None:
        styles = [ensure_player_chemistry_profile(p).get("playstyle", "balanced") for p in players]
    if "playmaker" in styles and "sniper" in styles:
        ident = "Creative line with finishing support"
    elif "shutdown" in styles or "defensive_defenseman" in styles:
        ident = "Defensive-first reliability unit"
    elif "power_forward" in styles:
        ident = "Heavy forecheck and net-front pressure"
    else:
        ident = "Balanced transition group"
    risk = "Role frustration can disrupt flow" if score < 52 else "Can be exposed if confidence drops" if score < 68 else "Stable fit with manageable volatility"
    return ident, risk


def calculate_forward_line_chemistry(players: List[Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    context = dict(context or {})
    line = [p for p in (players or []) if p is not None][:3]
    if len(line) < 2:
        empty_scheme = {
            "position_fit": 50,
            "linemate_compatibility": 50,
            "role_balance": 50,
            "coach_system_fit": 50,
            "familiarity": 50,
            "morale": 50,
            "usage_satisfaction": 50,
        }
        return {
            "chemistry": 50,
            "label": chemistry_label(50),
            "players": [],
            "factors": [],
            "concerns": [],
            "trend": 0,
            "scheme_fit": empty_scheme,
        }
    slots = list(context.get("slots") or ["LW", "C", "RW"])
    pairs: List[Dict[str, Any]] = []
    for i in range(len(line)):
        for j in range(i + 1, len(line)):
            pairs.append(
                calculate_pair_chemistry(
                    line[i],
                    line[j],
                    context={
                        **context,
                        "slot_a": slots[i] if i < len(slots) else "",
                        "slot_b": slots[j] if j < len(slots) else "",
                    },
                )
            )
    base = sum(p["chemistry"] for p in pairs) / max(1, len(pairs))
    # One profile read per player (each read returns the same values once pairs materialized them).
    profs = [ensure_player_chemistry_profile(p) for p in line]
    styles = [prof.get("playstyle", "balanced") for prof in profs]
    personalities = [prof.get("personality", "balanced") for prof in profs]
    cov_adj, cov_reasons, cov_concerns = 0.0, [], []
    if len(line) >= 3:
        try:
            from app.sim_engine.systems.line_fit import unit_coverage

            cov_adj, cov_reasons, cov_concerns = unit_coverage(line)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    base += cov_adj * _W_FIT * _CHEM_CAL_SCALE
    if personalities.count("high_ego_star") >= 2:
        base -= 4.0
    defensive_buy_in = sum(prof.get("defensive_buy_in", 50) for prof in profs) / len(line)
    if defensive_buy_in < 44:
        base -= 3.0
    score = int(round(clamp(base, 0.0, 100.0)))
    ident, risk = _line_identity(line, score, styles=styles)
    factors = list(cov_reasons)
    concerns = list(cov_concerns)
    for pr_ in pairs:
        for r_ in (pr_.get("fit_reasons") or [])[:2]:
            if r_ not in factors and len(factors) < 4:
                factors.append(r_)
        for c_ in (pr_.get("fit_concerns") or [])[:1]:
            if c_ not in concerns and len(concerns) < 3:
                concerns.append(c_)
    if defensive_buy_in >= 62:
        factors.append("Good defensive buy-in")
    if score >= 74:
        factors.append("Confidence trending upward")
    if defensive_buy_in < 44:
        concerns.append("Low defensive buy-in")
    if personalities.count("high_ego_star") >= 2:
        concerns.append("Multiple high-ego personalities")
    if score < 50:
        concerns.append("Role frustration risk")
    scheme_keys = (
        "position_fit",
        "linemate_compatibility",
        "role_balance",
        "coach_system_fit",
        "familiarity",
        "morale",
        "usage_satisfaction",
    )
    scheme = {k: int(round(sum(p.get("scheme_fit", {}).get(k, 50) for p in pairs) / max(1, len(pairs)))) for k in scheme_keys}
    return {
        "chemistry": score,
        "label": chemistry_label(score),
        "identity": ident,
        "risk": risk,
        "trend": int(round(score - 55)),
        "players": [{"id": _player_id(p), "name": _player_name(p), "position": _player_position(p)} for p in line],
        "pair_links": pairs,
        "factors": factors,
        "concerns": concerns,
        "scheme_fit": scheme,
        "time_together": _unit_time_together(pairs),
        # Display-only: the sim's strength path asks for score_only and never reads it.
        "fit_read": {} if context.get("score_only") else _fit_read(line, "forward"),
    }


def _fit_read(players: List[Any], unit: str) -> Dict[str, Any]:
    """On-ice fit (D9): archetype/attribute complementarity with plain-language reasons."""
    try:
        from app.sim_engine.systems.line_fit import line_fit_read

        return line_fit_read(players, unit)
    except Exception:
        return {}


def calculate_defense_pair_chemistry(players: List[Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    context = dict(context or {})
    pair = [p for p in (players or []) if p is not None][:2]
    if len(pair) < 2:
        return {
            "chemistry": 50,
            "label": chemistry_label(50),
            "players": [],
            "factors": [],
            "concerns": [],
            "trend": 0,
            "scheme_fit": {
                "position_fit": 50,
                "linemate_compatibility": 50,
                "role_balance": 50,
                "coach_system_fit": 50,
                "familiarity": 50,
                "morale": 50,
                "usage_satisfaction": 50,
            },
        }
    p = calculate_pair_chemistry(
        pair[0],
        pair[1],
        context={**context, "slot_a": "LD", "slot_b": "RD"},
    )
    # The pair's game fit (mover + stay-at-home, handedness, coverage) is already in the
    # pair score from ratings; no extra archetype-label adjustment on top.
    score = int(round(clamp(float(p["chemistry"]), 0.0, 100.0)))
    factors = list(p.get("fit_reasons") or [])[:3]
    concerns = list(p.get("fit_concerns") or [])[:3]
    if score < 50 and not concerns:
        concerns.append("Coverage communication risk")
    return {
        "chemistry": score,
        "label": chemistry_label(score),
        "identity": "Blue-line complement pair" if score >= 60 else "Mismatch pairing",
        "risk": "May struggle under forecheck pressure" if score < 60 else "Mostly stable under pressure",
        "trend": int(round(score - 55)),
        "players": [{"id": _player_id(x), "name": _player_name(x), "position": _player_position(x)} for x in pair],
        "pair_links": [{**p, "chemistry": score}],
        "factors": factors,
        "concerns": concerns,
        "scheme_fit": dict(p.get("scheme_fit") or {}),
        "time_together": _unit_time_together([p]),
        # Display-only: the sim's strength path asks for score_only and never reads it.
        "fit_read": {} if context.get("score_only") else _fit_read(pair, "defense"),
    }


def calculate_goalie_room_fit(goalie: Any, team: Any, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    gp = ensure_player_chemistry_profile(goalie, (context or {}).get("rng"))
    psych = safe_get_psych(goalie)
    room = calculate_team_room_chemistry(team, session=(context or {}).get("session"))
    score = (
        0.34 * gp.get("pressure_response", 50)
        + 0.22 * gp.get("temperament", 50)
        + 0.18 * gp.get("defensive_buy_in", 50)
        + 0.14 * (psych["confidence"] * 100.0)
        + 0.12 * room.get("buy_in", 50)
    )
    score = int(round(clamp(score, 0.0, 100.0)))
    return {
        "player_id": _player_id(goalie),
        "name": _player_name(goalie),
        "chemistry": score,
        "label": chemistry_label(score),
        "confidence": int(round(psych["confidence"] * 100)),
        "pressure_response": int(gp.get("pressure_response", 50)),
    }


def _team_players(team: Any) -> List[Any]:
    return [p for p in (getattr(team, "roster", None) or []) if p is not None and not getattr(p, "retired", False)]


def calculate_team_room_chemistry(team: Any, session: Optional[Any] = None) -> Dict[str, Any]:
    sig = f"{_roster_signature(team)}|m{CHEM_MODEL_VERSION}"
    cached_sig = str(getattr(team, "_chemistry_room_sig", "") or "")
    cached = getattr(team, "_chemistry_cache", None)
    if isinstance(cached, dict) and cached_sig == sig and cached:
        return dict(cached)
    players = _team_players(team)
    if not players:
        return {
            "overall": 50, "morale": 50, "confidence": 50, "role_satisfaction": 50,
            "leadership": 50, "tension": 25, "buy_in": 50, "coach_trust": 50,
            "chaos_resistance": 50, "label": chemistry_label(50),
        }
    rng = getattr(getattr(session, "sim", None), "rng", None) if session is not None else None
    profs = [ensure_player_chemistry_profile(p, rng) for p in players]
    psychs = [safe_get_psych(p) for p in players]
    morale = sum(x["morale"] for x in psychs) / len(psychs) * 100.0
    confidence = sum(x["confidence"] for x in psychs) / len(psychs) * 100.0
    role_sat = sum(x["role_satisfaction"] for x in psychs) / len(psychs) * 100.0
    leadership = sum(p["leadership"] * 0.6 + p["room_presence"] * 0.4 for p in profs) / len(profs)
    ego = sum(p["ego"] for p in profs) / len(profs)
    work_ethic = sum(p["work_ethic"] for p in profs) / len(profs)
    coachability = sum(p["coachability"] for p in profs) / len(profs)
    temperament = sum(p["temperament"] for p in profs) / len(profs)
    loyalty = sum(p["loyalty"] for p in profs) / len(profs)
    pressure = sum(p["pressure_response"] for p in profs) / len(profs)
    veterans = sum(1 for p in players if _player_age(p) >= 30)
    veteran_ratio = veterans / max(1, len(players))
    chaos_index = _to_num(getattr(session, "chaos_index", 0.35), 0.35) if session is not None else 0.35

    tension = 0.32 * ego + 0.22 * (100.0 - role_sat) + 0.24 * (chaos_index * 100.0) + 0.22 * (100.0 - morale)
    buy_in = 0.35 * work_ethic + 0.30 * coachability + 0.18 * morale + 0.17 * role_sat - 0.12 * max(0.0, ego - 58.0)
    coach_trust = 0.45 * coachability + 0.30 * loyalty + 0.25 * confidence
    chaos_res = 0.40 * leadership + 0.24 * temperament + 0.18 * pressure + 0.18 * (veteran_ratio * 100.0) - 0.12 * tension
    overall = (
        0.15 * morale
        + 0.13 * confidence
        + 0.12 * role_sat
        + 0.14 * leadership
        + 0.14 * buy_in
        + 0.12 * coach_trust
        + 0.12 * chaos_res
        - 0.08 * tension
    )
    out = {
        "overall": int(round(clamp(overall, 0, 100))),
        "morale": int(round(clamp(morale, 0, 100))),
        "confidence": int(round(clamp(confidence, 0, 100))),
        "role_satisfaction": int(round(clamp(role_sat, 0, 100))),
        "leadership": int(round(clamp(leadership, 0, 100))),
        "tension": int(round(clamp(tension, 0, 100))),
        "buy_in": int(round(clamp(buy_in, 0, 100))),
        "coach_trust": int(round(clamp(coach_trust, 0, 100))),
        "chaos_resistance": int(round(clamp(chaos_res, 0, 100))),
    }
    out["label"] = chemistry_label(out["overall"])
    try:
        setattr(team, "_chemistry_cache", dict(out))
        setattr(team, "_chemistry_room_sig", sig)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


def _project_lines_from_roster(team: Any) -> Dict[str, List[List[Any]]]:
    players = _team_players(team)
    f = [p for p in players if _player_position(p) in ("C", "LW", "RW", "W", "F")]
    d = [p for p in players if _player_position(p) in ("D", "LD", "RD")]
    g = [p for p in players if _player_position(p) == "G"]
    f_lines = [f[i:i + 3] for i in range(0, min(len(f), 12), 3)]
    d_pairs = [d[i:i + 2] for i in range(0, min(len(d), 6), 2)]
    return {"forward_lines": f_lines, "defense_pairs": d_pairs, "goalies": g[:2]}


def _session_even_strength_payload(session: Optional[Any]) -> Optional[Dict[str, Any]]:
    if session is None:
        return None
    lines_root = getattr(session, "lines", None)
    if not isinstance(lines_root, dict):
        return None
    even = lines_root.get("even_strength")
    if not isinstance(even, dict):
        return None
    payload = even.get("lines") if isinstance(even.get("lines"), dict) else even
    if isinstance(payload, dict) and (payload.get("forwards") or payload.get("defense") or payload.get("goalies")):
        return payload
    return None


def _resolve_line_units_from_payload(team: Any, payload: Dict[str, Any]) -> Dict[str, List[List[Any]]]:
    by_id: Dict[str, Any] = {}
    for p in _team_players(team):
        cid = _canonical_player_id(p)
        if not cid:
            continue
        by_id[cid] = p
        bare = cid[4:] if cid.startswith("NHL_") else cid
        if bare:
            by_id.setdefault(bare, p)

    def _lookup_player(pid: Any) -> Any:
        key = str(pid or "").strip()
        if not key:
            return None
        if key in by_id:
            return by_id[key]
        canon = _canonical_player_id_from_string(key)
        return by_id.get(canon)

    forward_lines: List[List[Any]] = []
    forward_slots: List[List[str]] = []
    for line in list(payload.get("forwards") or [])[:4]:
        if not isinstance(line, dict):
            continue
        slots = line.get("slots") or {}
        trio = []
        trio_slots: List[str] = []
        for slot in ("LW", "C", "RW"):
            p = _lookup_player(slots.get(slot))
            if p is not None:
                trio.append(p)
                trio_slots.append(slot)
        if trio:
            forward_lines.append(trio)
            # The slot each player actually holds. With an empty slot the old index
            # mapping scored the centre as a LW and the RW as a centre.
            forward_slots.append(trio_slots)
    defense_pairs: List[List[Any]] = []
    for pair in list(payload.get("defense") or [])[:3]:
        if not isinstance(pair, dict):
            continue
        slots = pair.get("slots") or {}
        duo = []
        for slot in ("LD", "RD"):
            p = _lookup_player(slots.get(slot))
            if p is not None:
                duo.append(p)
        if duo:
            defense_pairs.append(duo)
    goalies: List[Any] = []
    for gline in list(payload.get("goalies") or [])[:1]:
        if not isinstance(gline, dict):
            continue
        slots = gline.get("slots") or {}
        for key in ("Starter", "Backup", "Third"):
            p = _lookup_player(slots.get(key))
            if p is not None and p not in goalies:
                goalies.append(p)
    if not goalies:
        goalies = [p for p in _team_players(team) if _player_position(p) == "G"][:2]
    return {"forward_lines": forward_lines, "forward_slots": forward_slots, "defense_pairs": defense_pairs, "goalies": goalies[:2]}


def _project_lines_for_team(team: Any, session: Optional[Any] = None) -> Dict[str, List[List[Any]]]:
    """Prefer user session.lines; fall back to roster-order projection."""
    payload = _session_even_strength_payload(session)
    if payload:
        resolved = _resolve_line_units_from_payload(team, payload)
        if resolved["forward_lines"] or resolved["defense_pairs"]:
            return resolved
    return _project_lines_from_roster(team)


def calculate_team_chemistry_report(team: Any, session: Optional[Any] = None) -> Dict[str, Any]:
    room = calculate_team_room_chemistry(team, session=session)
    lines_src = _project_lines_for_team(team, session=session)
    ctx = {"session": session, "rng": getattr(getattr(session, "sim", None), "rng", None), "team": team}
    f_reports = []
    fslots = list(lines_src.get("forward_slots") or [])
    for i, line in enumerate(lines_src["forward_lines"], start=1):
        _sl = fslots[i - 1] if i - 1 < len(fslots) else None
        r = calculate_forward_line_chemistry(line, context={**ctx, "slots": _sl} if _sl else ctx)
        r["slot"] = f"F{i}"
        r["type"] = "forward"
        r["source"] = "session.lines" if _session_even_strength_payload(session) else "roster_projection"
        f_reports.append(r)
    d_reports = []
    for i, pair in enumerate(lines_src["defense_pairs"], start=1):
        r = calculate_defense_pair_chemistry(pair, context=ctx)
        r["slot"] = f"D{i}"
        r["type"] = "defense"
        r["source"] = "session.lines" if _session_even_strength_payload(session) else "roster_projection"
        d_reports.append(r)
    goalies = [
        calculate_goalie_room_fit(g, team, context=ctx)
        for g in lines_src["goalies"]
    ]

    top_connections: List[Dict[str, Any]] = []
    # Prefer connections among deployed lines when available.
    deployed_players: List[Any] = []
    for group in lines_src["forward_lines"] + lines_src["defense_pairs"]:
        for p in group:
            if p not in deployed_players:
                deployed_players.append(p)
    roster = deployed_players[:18] or _team_players(team)[:18]
    for i in range(len(roster)):
        for j in range(i + 1, len(roster)):
            top_connections.append(calculate_pair_chemistry(roster[i], roster[j], context=ctx))
    top_connections.sort(key=lambda x: -int(x.get("chemistry", 0)))
    top_connections = top_connections[:24]

    deployed_pair_links: List[Dict[str, Any]] = []
    for gi, group in enumerate(lines_src["forward_lines"]):
        fwd_slots = fslots[gi] if gi < len(fslots) and fslots[gi] else ["LW", "C", "RW"]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                deployed_pair_links.append(
                    calculate_pair_chemistry(
                        group[i],
                        group[j],
                        context={
                            **ctx,
                            "slot_a": fwd_slots[i] if i < len(fwd_slots) else "",
                            "slot_b": fwd_slots[j] if j < len(fwd_slots) else "",
                        },
                    )
                )
    for group in lines_src["defense_pairs"]:
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                deployed_pair_links.append(
                    calculate_pair_chemistry(
                        group[i],
                        group[j],
                        context={**ctx, "slot_a": "LD", "slot_b": "RD"},
                    )
                )

    concerns: List[str] = []
    if room["tension"] >= 56:
        concerns.append("Room tension is elevated.")
    if room["role_satisfaction"] < 50:
        concerns.append("Role satisfaction is slipping.")
    if room["leadership"] < 50:
        concerns.append("Leadership group lacks stability.")
    if room["buy_in"] < 52:
        concerns.append("System buy-in is trending low.")
    if not _session_even_strength_payload(session):
        concerns.append("No saved even-strength lines — chemistry projected from roster order.")

    report = {
        "room": room,
        "lines": f_reports,
        "pairs": d_reports,
        "goalies": goalies,
        "top_connections": top_connections,
        "deployed_pair_links": deployed_pair_links,
        "concerns": concerns,
        "line_source": "session.lines" if _session_even_strength_payload(session) else "roster_projection",
    }
    report["pair_index"] = build_pair_index(_collect_pair_rows_from_report(report))
    return report


def apply_daily_chemistry_tick(team: Any, session: Optional[Any] = None, rng: Optional[random.Random] = None) -> Dict[str, Any]:
    rng = rng if isinstance(rng, random.Random) else random.Random()
    roster = _team_players(team)
    if not roster:
        return {"updated": 0}
    invalidate_team_chemistry_cache(team)
    apply_familiarity_apart_decay(team, session=session)
    room_before = calculate_team_room_chemistry(team, session=session)
    for p in roster:
        ensure_player_chemistry_profile(p, rng)
        rel = dict(getattr(p, "chemistry_relationships", None) or {})
        setattr(p, "chemistry_relationships", rel)
    # familiarity tick among likely line neighbors (user lines when available)
    projected = _project_lines_for_team(team, session=session)
    updated = 0
    for group in projected["forward_lines"] + projected["defense_pairs"]:
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                ida, idb = _player_id(a), _player_id(b)
                if not ida or not idb:
                    continue
                ra = dict(getattr(a, "chemistry_relationships", None) or {})
                rb = dict(getattr(b, "chemistry_relationships", None) or {})
                ra[idb] = clamp(_to_num(ra.get(idb), 50.0) + rng.uniform(0.08, 0.55), 0.0, 100.0)
                rb[ida] = clamp(_to_num(rb.get(ida), 50.0) + rng.uniform(0.08, 0.55), 0.0, 100.0)
                setattr(a, "chemistry_relationships", ra)
                setattr(b, "chemistry_relationships", rb)
                updated += 2

    chaos = _to_num(getattr(session, "chaos_index", 0.35), 0.35) if session is not None else 0.35
    pressure = max(0.0, chaos - (room_before["chaos_resistance"] / 100.0))
    for p in roster:
        psych = getattr(p, "psych", None)
        if psych is None:
            continue
        try:
            m = _to_num(getattr(psych, "morale", 0.5), 0.5)
            c = _to_num(getattr(psych, "confidence", _to_num(getattr(psych, "confidence_level", 0.5), 0.5)), 0.5)
            rs = _to_num(getattr(psych, "role_satisfaction", 0.5), 0.5)
            leader_mod = ensure_player_chemistry_profile(p, rng).get("leadership", 50) / 100.0
            scratched = bool(getattr(p, "_recently_scratched", False))
            if scratched:
                m = clamp(m - 0.008, 0.0, 1.0)
                rs = clamp(rs - 0.01, 0.0, 1.0)
            m = clamp(m - pressure * 0.0025 + leader_mod * 0.0007, 0.0, 1.0)
            c = clamp(c - pressure * 0.0020 + leader_mod * 0.0005, 0.0, 1.0)
            rs = clamp(rs - pressure * 0.0018 + leader_mod * 0.0004, 0.0, 1.0)
            setattr(psych, "morale", m)
            if hasattr(psych, "confidence"):
                setattr(psych, "confidence", c)
            else:
                setattr(psych, "confidence_level", c)
            setattr(psych, "role_satisfaction", rs)
        except Exception:
            continue

    room_after = calculate_team_room_chemistry(team, session=session)
    setattr(team, "_chemistry_cache", room_after)
    # Keep world chemistry as a derived team-level summary of room pulse.
    try:
        setattr(team, "_world_chemistry", clamp(room_after.get("overall", 50) / 100.0, 0.08, 0.96))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "updated": updated,
        "room_delta": round(room_after["overall"] - room_before["overall"], 2),
        "line_source": "session.lines" if _session_even_strength_payload(session) else "roster_projection",
    }


def apply_storyline_chemistry_effect(session: Any, decision: Dict[str, Any], choice: Dict[str, Any], target: Any = None) -> Dict[str, Any]:
    effects = dict((choice or {}).get("effects") or {})
    if not effects:
        return {"chemistry_applied": False}
    team = None
    try:
        team = session.team_by_id.get(str(getattr(session, "user_team_id", "")))
    except Exception:
        team = None
    out: Dict[str, Any] = {"chemistry_applied": False}

    room_delta = _to_num(effects.get("room_delta", effects.get("chemistry_delta", effects.get("chemistry", 0))), 0.0) / 100.0
    tension_delta = _to_num(effects.get("room_tension_delta", effects.get("room_tension", 0)), 0.0) / 100.0
    trust_delta = _to_num(effects.get("trust_delta", effects.get("respect_delta", 0)), 0.0) / 100.0
    familiarity_delta = _to_num(effects.get("familiarity_delta", effects.get("line_chemistry_delta", 0)), 0.0)
    coach_trust_delta = _to_num(effects.get("coach_trust_delta", 0), 0.0) / 100.0
    buy_in_delta = _to_num(effects.get("buy_in_delta", 0), 0.0) / 100.0
    leadership_delta = _to_num(effects.get("leadership_delta", 0), 0.0)

    if target is not None:
        prof = ensure_player_chemistry_profile(target)
        prof["leadership"] = int(round(clamp(_to_num(prof.get("leadership"), 50.0) + leadership_delta, 0.0, 100.0)))
        prof["coachability"] = int(round(clamp(_to_num(prof.get("coachability"), 50.0) + buy_in_delta * 100.0, 0.0, 100.0)))
        prof["room_presence"] = int(round(clamp(_to_num(prof.get("room_presence"), 50.0) + trust_delta * 100.0, 0.0, 100.0)))
        setattr(target, "chemistry_profile", prof)
        out["target_player_affected"] = 1
        out["chemistry_applied"] = True

    if team is not None and any(abs(x) > 0 for x in (room_delta, tension_delta, trust_delta, coach_trust_delta, buy_in_delta)):
        for p in _team_players(team):
            psych = getattr(p, "psych", None)
            if psych is None:
                continue
            try:
                setattr(psych, "morale", clamp(_to_num(getattr(psych, "morale", 0.5), 0.5) + room_delta * 0.35 - tension_delta * 0.4, 0.0, 1.0))
                cval = _to_num(getattr(psych, "confidence", _to_num(getattr(psych, "confidence_level", 0.5), 0.5)), 0.5)
                cval = clamp(cval + trust_delta * 0.32, 0.0, 1.0)
                if hasattr(psych, "confidence"):
                    setattr(psych, "confidence", cval)
                else:
                    setattr(psych, "confidence_level", cval)
                setattr(psych, "role_satisfaction", clamp(_to_num(getattr(psych, "role_satisfaction", 0.5), 0.5) + buy_in_delta * 0.28, 0.0, 1.0))
                if hasattr(psych, "coach_trust"):
                    setattr(psych, "coach_trust", clamp(_to_num(getattr(psych, "coach_trust", 0.5), 0.5) + coach_trust_delta * 0.35, 0.0, 1.0))
            except Exception:
                continue
        out["chemistry_applied"] = True
        out["room_tension_delta"] = round(tension_delta, 4)
        out["room_delta"] = round(room_delta, 4)

    if target is not None and familiarity_delta:
        rel = dict(getattr(target, "chemistry_relationships", None) or {})
        rel["_room"] = clamp(_to_num(rel.get("_room"), 50.0) + familiarity_delta, 0.0, 100.0)
        setattr(target, "chemistry_relationships", rel)
        out["familiarity_delta"] = round(familiarity_delta, 2)
        out["chemistry_applied"] = True

    return out


def build_public_chemistry_report(session: Any) -> Dict[str, Any]:
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    team = session.team_by_id.get(user_team_id) if getattr(session, "team_by_id", None) else None
    if team is None:
        return {
            "ok": True,
            "team_id": user_team_id,
            "team_name": "Unknown Team",
            "as_of_date": "",
            "chaos_index": float(_to_num(getattr(session, "chaos_index", 0.35), 0.35)),
            "room": calculate_team_room_chemistry(None, session=None),
            "lines": [],
            "pairs": [],
            "goalies": [],
            "top_connections": [],
            "pair_index": {},
            "concerns": ["Chemistry report unavailable until team roster initializes."],
            "storyline_pressure": [],
        }
    materialized = materialize_roster_chemistry_profiles(team)
    if materialized and session is not None:
        try:
            session._cached_state_roster_rows = None
            session._cached_chemistry_report = None
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    rep = calculate_team_chemistry_report(team, session=session)
    storylines = list(getattr(session, "storyline_events", None) or [])[-40:]
    pressure = []
    for ev in reversed(storylines[-8:]):
        if not isinstance(ev, dict):
            continue
        tone = str(ev.get("tone") or ev.get("type") or "").lower()
        txt = str(ev.get("headline") or ev.get("details") or ev.get("summary") or "").strip()
        if not txt:
            continue
        if any(x in tone for x in ("wacky", "injury", "trade", "storyline")):
            pressure.append({"text": txt, "impact": "pressure"})
        else:
            pressure.append({"text": txt, "impact": "stability"})
    room = rep["room"]
    if room.get("overall", 50) >= 72:
        narrative = "The room is stable with good buy-in and leadership carry."
    elif room.get("tension", 20) >= 55:
        narrative = "Room tension is building and could hurt consistency."
    else:
        narrative = "Chemistry is mixed; line-level fit will matter."

    return {
        "ok": True,
        "team_id": user_team_id,
        "team_name": f"{getattr(team, 'city', '')} {getattr(team, 'name', '')}".strip() or str(user_team_id),
        "as_of_date": str((getattr(session, "nhl_today", None) or {}).get("iso") or ""),
        "chaos_index": round(float(_to_num(getattr(session, "chaos_index", 0.35), 0.35)), 3),
        "room": room,
        "lines": rep["lines"],
        "pairs": rep["pairs"],
        "goalies": rep["goalies"],
        "top_connections": rep["top_connections"],
        "deployed_pair_links": rep.get("deployed_pair_links") or [],
        "pair_index": rep.get("pair_index") or {},
        "concerns": rep["concerns"],
        "storyline_pressure": pressure,
        "narrative": narrative,
        "line_source": rep.get("line_source") or "roster_projection",
    }

