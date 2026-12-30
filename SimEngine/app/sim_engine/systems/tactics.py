"""On-ice systems: 12 categories of structure (forecheck, neutral zone, D-zone coverage,
breakout, entries, O-zone attack, D activation, shot philosophy, physical style, tempo,
power play, penalty kill). The playbook itself lives in ``playbook.py``.

Each option reads specific skills (separately for forwards and defencemen), so every
skater has a fit (0-99) for every option. Fit is dynamic: players learn a system the
more games they play in it (up to +8), so a new system costs you for a few weeks and a
long-run one gets sharper.

How a system reaches the box score (both sim paths, through coaching_ai):
- ``stat_profile``: shot attempts for/against, xG per shot, penalties, hits, blocks,
  PP and PK scoring. The upside of an option scales with how well the roster suits it
  (``system_match``); its costs always apply. A system the roster can't run turns the
  upside into a downside.
- ``chance_tilts``: the chance mix (more net-front looks from a cycle, fewer slot
  chances against a zone, more rushes against a heavy forecheck).
- CPU clubs pick systems from their roster and value trade targets by how they fit them
  and their likely linemates (``system_fit_premium``).
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from app.sim_engine.systems.playbook import CATEGORY_META, CATEGORY_ORDER, DEFAULTS, SYSTEMS

log = logging.getLogger(__name__)

# (F, D) points that centre an average NHL skater of each group on ~64 for every option.
# Measured on generated NHL skaters (top 12 F / 6 D per club).
FIT_OFFSET: Dict[Tuple[str, str], Tuple[int, int]] = {
    ('forecheck', 'aggressive_212'): (-1, -8),
    ('forecheck', 'balanced_122'): (0, -13),
    ('forecheck', 'trap_131'): (6, -13),
    ('forecheck', 'heavy_23'): (-1, -8),
    ('forecheck', 'passive_113'): (12, -13),
    ('neutral', 'lwlock'): (7, -13),
    ('neutral', 'regroup'): (-2, -3),
    ('neutral', 'stand_up'): (0, -7),
    ('dzone', 'zone'): (1, -13),
    ('dzone', 'man'): (0, -10),
    ('dzone', 'hybrid'): (-1, -9),
    ('dzone', 'collapse'): (4, -12),
    ('breakout', 'rim'): (-1, -7),
    ('breakout', 'controlled'): (-2, -1),
    ('breakout', 'stretch'): (-2, -3),
    ('breakout', 'wheel'): (-3, 0),
    ('entry', 'dump_chase'): (-1, -3),
    ('entry', 'carry_in'): (-2, 2),
    ('entry', 'chip_drop'): (-4, 2),
    ('ozone', 'cycle'): (-2, 2),
    ('ozone', 'point_net'): (-4, 11),
    ('ozone', 'east_west'): (-4, -3),
    ('ozone', 'overload_low'): (-2, 7),
    ('ozone', 'high_low'): (-3, 0),
    ('dactivation', 'stay_home'): (0, -13),
    ('dactivation', 'pinch'): (0, -1),
    ('dactivation', 'four_man'): (-3, 5),
    ('shots', 'quality'): (-3, 3),
    ('shots', 'balanced_shots'): (-2, -2),
    ('shots', 'volume'): (-3, 11),
    ('physical', 'finesse'): (13, 17),
    ('physical', 'balanced_phys'): (17, 17),
    ('physical', 'heavy'): (11, -5),
    ('tempo', 'slow'): (-3, 1),
    ('tempo', 'normal_tempo'): (-1, -2),
    ('tempo', 'fast'): (-1, -1),
    ('pp', 'umbrella'): (-3, 4),
    ('pp', 'overload'): (-3, 4),
    ('pp', 'shooting'): (-3, 11),
    ('pp', 'spread'): (-4, -2),
    ('pp', 'two_net'): (-3, 12),
    ('pk', 'box'): (1, -13),
    ('pk', 'diamond'): (0, -14),
    ('pk', 'pressure'): (-1, -7),
    ('pk', 'passive_pk'): (8, -14),
}
EV_LINE_W = (0.32, 0.27, 0.23, 0.18)
EV_PAIR_W = (0.40, 0.34, 0.26)
LEARN_MAX = 8.0
LEARN_TAU = 30.0
STAT_KEYS = ("vol", "allow", "xg", "pen", "hits", "blk", "pp", "pk")
# Which way is good for the team (upside scales with fit, costs don't).
_GOOD_SIGN = {"vol": 1, "allow": -1, "xg": 1, "pen": -1, "hits": 1, "blk": 1, "pp": 1, "pk": -1}
_STAT_CLAMP = {
    "vol": (0.84, 1.18), "allow": (0.84, 1.18), "xg": (0.88, 1.14), "pen": (0.72, 1.38),
    "hits": (0.50, 1.80), "blk": (0.72, 1.45), "pp": (0.82, 1.22), "pk": (0.82, 1.22),
}
# League-average profile of CPU clubs picking for their rosters (measured): stats are
# reported relative to it, so league totals of hits / blocks / PP goals stay put and a
# club only moves away from the norm by playing systems better or worse than its peers.
_BASELINE = {"vol": 1.022, "allow": 0.971, "xg": 1.017, "pen": 1.058, "hits": 1.172, "blk": 1.059, "pp": 1.04, "pk": 0.955}
GRADES = ((90, "A+"), (84, "A"), (79, "A-"), (75, "B+"), (71, "B"), (67, "B-"), (63, "C+"), (59, "C"), (55, "C-"), (50, "D"), (0, "F"))


def grade(v: Optional[float]) -> str:
    if v is None:
        return "-"
    for cut, g in GRADES:
        if v >= cut:
            return g
    return "F"


# ----------------------------------------------------------------------------- fit
def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _pos(p: Any) -> str:
    ident = getattr(p, "identity", None)
    raw = getattr(ident, "position", None) if ident is not None else getattr(p, "position", "C")
    s = str(getattr(raw, "value", raw) or "C").upper()
    return "G" if s == "G" else ("D" if s in ("D", "LD", "RD", "LHD", "RHD") else "F")


def _rating(p: Any, key: str) -> float:
    r = getattr(p, "ratings", None)
    v = r.get(key) if isinstance(r, dict) else None
    if v is None:
        v = getattr(p, key, None)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.6
    return f / 99.0 if f > 1.5 else f


def _opt(category: str, option: str) -> Optional[Dict[str, Any]]:
    return SYSTEMS.get(category, {}).get("options", {}).get(option)


def _rep_key(category: str, option: str) -> str:
    return f"{category}:{option}"


def system_reps(p: Any, category: str, option: str) -> float:
    d = getattr(p, "system_reps", None)
    return float(d.get(_rep_key(category, option), 0.0)) if isinstance(d, dict) else 0.0


def learned_bonus(p: Any, category: str, option: str) -> float:
    reps = system_reps(p, category, option)
    return LEARN_MAX * (1.0 - math.exp(-reps / LEARN_TAU)) if reps > 0 else 0.0


def player_fit_base(p: Any, category: str, option: str) -> Optional[float]:
    grp = _pos(p)
    if grp == "G":
        return None
    opt = _opt(category, option)
    if not opt:
        return None
    w = opt.get(grp) or {}
    tot = sum(w.values()) or 1.0
    raw = sum(_rating(p, k) * v for k, v in w.items()) / tot
    # Half quality (vs a typical NHL skater, 0.77) and half style (these skills vs his own
    # average), so a defensive D doesn't max out every defensive system.
    own = _own_mean(p)
    score = 0.5 * (raw - 0.77) + 0.5 * (raw - own)
    off = FIT_OFFSET.get((category, option), (0, 0))[0 if grp == "F" else 1]
    return 60.0 + score * 200.0 + off


def player_fit(p: Any, category: str, option: str, learned: bool = True) -> Optional[int]:
    """0-99 fit of one skater for one system option (None for goalies), including what he
    has learned from games played in it."""
    base = player_fit_base(p, category, option)
    if base is None:
        return None
    if learned:
        base += learned_bonus(p, category, option)
    return int(max(0, min(99, round(base))))


def player_fit_breakdown(p: Any, category: str, option: str) -> Dict[str, Any]:
    """Why a player fits: each skill the option reads, his rating and its pull on the fit."""
    grp = _pos(p)
    opt = _opt(category, option) or {}
    w = opt.get(grp) or {}
    tot = sum(w.values()) or 1.0
    own = _own_mean(p)
    skills = []
    for k, v in sorted(w.items(), key=lambda kv: -kv[1]):
        r = _rating(p, k)
        pull = (v / tot) * (r - 0.5 * (0.77 + own)) * 200.0
        skills.append({"key": k, "label": _skill_label(k), "rating": int(round(r * 99)), "weight": v, "pull": round(pull, 1)})
    base = player_fit_base(p, category, option)
    lb = learned_bonus(p, category, option)
    fit = player_fit(p, category, option)
    return {
        "fit": fit, "grade": grade(fit), "base": None if base is None else int(round(max(0, min(99, base)))),
        "learned": round(lb, 1), "reps": int(system_reps(p, category, option)), "learn_max": LEARN_MAX, "skills": skills,
    }


def _skill_label(k: str) -> str:
    parts = k.split("_", 1)
    name = parts[1] if len(parts) > 1 else k
    return name.replace("_off", "").replace("_", " ").title()


_SKATER_KEY_PREFIXES = ("off_", "pm_", "def_", "phy_", "skg_", "iqm_", "pc_")
_OWN_MEAN_CACHE: Dict[Tuple[int, int], float] = {}


def _own_mean(p: Any) -> float:
    r = getattr(p, "ratings", None)
    if not isinstance(r, dict):
        return 0.77
    key = (id(p), id(r))
    hit = _OWN_MEAN_CACHE.get(key)
    if hit is not None:
        return hit
    vals = []
    for k, v in r.items():
        if isinstance(k, str) and k.startswith(_SKATER_KEY_PREFIXES):
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            vals.append(f / 99.0 if f > 1.5 else f)
    m = sum(vals) / len(vals) if vals else 0.77
    if len(_OWN_MEAN_CACHE) > 50000:
        _OWN_MEAN_CACHE.clear()
    _OWN_MEAN_CACHE[key] = m
    return m


def player_fit_profile(p: Any) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for cat in CATEGORY_ORDER:
        out[cat] = {}
        for opt in SYSTEMS[cat]["options"]:
            f = player_fit(p, cat, opt)
            if f is not None:
                out[cat][opt] = f
    return out


def _skaters(team: Any) -> List[Any]:
    return [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False) and _pos(p) != "G"
            and int(getattr(p, "_world_injury_games_remaining", 0) or 0) <= 0]


def _ovr(p: Any) -> float:
    """0-100 overall."""
    f = getattr(p, "ovr", None)
    try:
        v = float(f() if callable(f) else f or 0.0)
    except Exception:
        return 0.0
    return v * 100.0 if v <= 1.5 else v


def _weighted_group(team: Any) -> List[Tuple[Any, float]]:
    """Dressed skaters with ice-time weights (top 12 F by line, top 6 D by pair)."""
    sk = _skaters(team)
    fw = sorted((p for p in sk if _pos(p) == "F"), key=_ovr, reverse=True)[:12]
    dd = sorted((p for p in sk if _pos(p) == "D"), key=_ovr, reverse=True)[:6]
    out: List[Tuple[Any, float]] = []
    for i, p in enumerate(fw):
        out.append((p, EV_LINE_W[min(3, i // 3)] / 3.0 * 0.6))
    for i, p in enumerate(dd):
        out.append((p, EV_PAIR_W[min(2, i // 2)] / 2.0 * 0.4))
    return out


def _special_group(team: Any, category: str) -> List[Tuple[Any, float]]:
    sk = _skaters(team)
    if category == "pp":
        key = lambda p: _rating(p, "off_offensive_awareness") + _rating(p, "pm_passing_vision") + _ovr(p) / 99.0  # noqa: E731
    else:
        key = lambda p: _rating(p, "def_pk_awareness") + _rating(p, "def_defensive_awareness") + _ovr(p) / 99.0  # noqa: E731
    fw = sorted((p for p in sk if _pos(p) == "F"), key=key, reverse=True)[: (6 if category == "pp" else 4)]
    dd = sorted((p for p in sk if _pos(p) == "D"), key=key, reverse=True)[:4]
    return [(p, 1.0 if i < len(fw) // 2 else 0.6) for i, p in enumerate(fw)] + [(p, 1.0 if i < 2 else 0.6) for i, p in enumerate(dd)]


def group_for(team: Any, category: str) -> List[Tuple[Any, float]]:
    return _special_group(team, category) if SYSTEMS[category]["strength"] != "EV" else _weighted_group(team)


def team_fit(team: Any, category: str, option: str, group: Optional[List[Tuple[Any, float]]] = None) -> int:
    """``group``: the category's ``group_for``, for callers comparing its options."""
    num = den = 0.0
    for p, w in (group if group is not None else group_for(team, category)):
        f = player_fit(p, category, option)
        if f is not None:
            num += f * w
            den += w
    return int(round(num / den)) if den else 50


def team_learned(team: Any, category: str, option: str) -> float:
    """Average learned bonus (0..LEARN_MAX) across the players who run this option."""
    num = den = 0.0
    for p, w in group_for(team, category):
        num += learned_bonus(p, category, option) * w
        den += w
    return num / den if den else 0.0


def system_match(team: Any, category: str, option: str) -> int:
    """How well this system suits this roster compared with the alternatives (60 = neutral)."""
    group = group_for(team, category)
    fits = {o: team_fit(team, category, o, group) for o in SYSTEMS[category]["options"]}
    mean = sum(fits.values()) / max(1, len(fits))
    sel = fits.get(option, mean)
    return int(round(max(20, min(95, 60 + (sel - mean) * 2.5 + (sel - 60) * 0.25))))


def _option_edge(team: Any, category: str, option: str) -> float:
    """Net effect on goals of one option for this roster (+ = better)."""
    d = option_stat_deltas(team, category, option)
    return (d.get("vol", 0.0) + d.get("xg", 0.0) - d.get("allow", 0.0)
            + 0.19 * (d.get("pp", 0.0) - d.get("pk", 0.0) - d.get("pen", 0.0)))


def team_systems(team: Any) -> Dict[str, str]:
    """The team's chosen systems. CPU clubs pick from their roster; categories added in
    later versions are filled from the roster for everyone."""
    cur = getattr(team, "tactical_systems", None)
    if isinstance(cur, dict) and all(cur.get(c) in SYSTEMS[c]["options"] for c in CATEGORY_ORDER):
        return cur
    picked = dict(DEFAULTS)
    user = bool(getattr(team, "_user_controlled_systems", False))
    r = random.Random(f"systems|{_tid(team)}")
    for cat in CATEGORY_ORDER:
        if isinstance(cur, dict) and cur.get(cat) in SYSTEMS[cat]["options"]:
            picked[cat] = cur[cat]
            continue
        fits = {opt: team_fit(team, cat, opt) for opt in SYSTEMS[cat]["options"]}
        ranked = sorted(fits, key=lambda o: (-fits[o], -_option_edge(team, cat, o)))
        # Coaches play to the roster and, between systems it runs about as well, to what wins.
        close = [o for o in ranked if fits[o] >= fits[ranked[0]] - 3]
        best = max(close, key=lambda o: _option_edge(team, cat, o))
        # Some insist on their own system, but only when these players run it about as well.
        # A random one cost a few clubs a quarter of a goal a night.
        rest = [o for o in close if o != best]
        picked[cat] = best if (user or not rest or r.random() < 0.75) else rest[0]
    try:
        team.tactical_systems = picked
    except Exception:
        pass
    return picked


def refresh_cpu_systems(team: Any) -> Dict[str, str]:
    """Re-pick a CPU club's systems for its current roster (after trades / each season)."""
    if getattr(team, "_user_controlled_systems", False):
        return team_systems(team)
    try:
        team.tactical_systems = None
    except Exception:
        pass
    return team_systems(team)


def systems_active(team: Any) -> bool:
    return isinstance(getattr(team, "tactical_systems", None), dict)


def _scale(fit: float) -> float:
    """How much of an option's upside the team gets from its system match: 0 at 45, 1 at 75, negative below 45."""
    return max(-0.6, min(1.4, (float(fit) - 45.0) / 30.0))


def bump_revision(team: Any) -> None:
    try:
        team._systems_rev = int(getattr(team, "_systems_rev", 0) or 0) + 1
    except Exception:
        pass


def _cache_key(team: Any) -> tuple:
    sk = _skaters(team)
    return (tuple(sorted(id(p) for p in sk)), tuple(sorted((team_systems(team) or {}).items())), int(getattr(team, "_systems_rev", 0) or 0))


def signature(team: Any) -> tuple:
    """Cheap key for downstream caches (coaching_ai)."""
    ts = getattr(team, "tactical_systems", None)
    if not isinstance(ts, dict):
        return ()
    return (tuple(sorted(ts.items())), int(getattr(team, "_systems_rev", 0) or 0), len(getattr(team, "roster", None) or []))


def _cached(team: Any, name: str, fn):
    key = _cache_key(team)
    c = getattr(team, "_tac_cache", None)
    if not isinstance(c, dict) or c.get("key") != key:
        c = {"key": key}
        try:
            team._tac_cache = c
        except Exception:
            return fn()
    if name not in c:
        c[name] = fn()
    return c[name]


def matches(team: Any) -> Dict[str, int]:
    return _cached(team, "matches", lambda: {cat: system_match(team, cat, team_systems(team).get(cat) or DEFAULTS[cat]) for cat in CATEGORY_ORDER})


def compiled_effects(team: Any) -> Dict[str, Dict[Tuple[str, str], float]]:
    return _cached(team, "effects", lambda: _compiled_effects(team))


def _compiled_effects(team: Any) -> Dict[str, Dict[Tuple[str, str], float]]:
    """{"EV"|"PP"|"PK": {(side, chance): mult}} for this team today."""
    systems = team_systems(team)
    m = matches(team)
    out: Dict[str, Dict[Tuple[str, str], float]] = {"EV": {}, "PP": {}, "PK": {}}
    for cat in CATEGORY_ORDER:
        opt = SYSTEMS[cat]["options"].get(systems.get(cat) or DEFAULTS[cat])
        if not opt:
            continue
        s = _scale(m[cat])
        bucket = out[SYSTEMS[cat]["strength"]]
        for k, v in (opt.get("pros") or {}).items():
            bucket[k] = bucket.get(k, 1.0) * (1.0 + (float(v) - 1.0) * s)
        for k, v in (opt.get("cons") or {}).items():
            bucket[k] = bucket.get(k, 1.0) * float(v)
    return out


def chance_mult(effects: Optional[Dict[str, Dict[Tuple[str, str], float]]], side: str, chance: str, strength: str) -> float:
    if not effects:
        return 1.0
    st = "PP" if strength == "PP" else "PK" if strength in ("SH", "PK") else "EV"
    b = effects.get(st) or {}
    m = b.get((side, chance), 1.0)
    m *= b.get((side, "EV" if st == "EV" else "PP"), 1.0)
    return float(m)


def option_stat_deltas(team: Optional[Any], category: str, option: str, match: Optional[int] = None) -> Dict[str, float]:
    """The stat deltas one option gives this team at its match (fractions, + = more)."""
    opt = _opt(category, option) or {}
    if match is None:
        match = system_match(team, category, option) if team is not None else 60
    s = _scale(match)
    out: Dict[str, float] = {}
    for k, d in (opt.get("stats") or {}).items():
        d = float(d)
        good = d * _GOOD_SIGN.get(k, 1) > 0
        if k == "hits":
            out[k] = d * (0.6 + 0.4 * max(0.0, s))  # a heavy style hits regardless; fit adds more
        else:
            out[k] = d * s if good else d
    # Bucket-wide chance tilts read as volume / suppression too.
    for (side, ct), v in (opt.get("pros") or {}).items():
        if ct in ("EV", "PP"):
            stat = ("vol" if ct == "EV" else "pp") if side == "own" else ("allow" if ct == "EV" else "pk")
            out[stat] = out.get(stat, 0.0) + (float(v) - 1.0) * s * 0.5
    # A system nobody can run leaks: missed assignments, slow reads.
    st = SYSTEMS[category]["strength"]
    if match < 50:
        gap = 50 - match
        if st == "EV":
            out["allow"] = out.get("allow", 0.0) + 0.0025 * gap
        elif st == "PP":
            out["pp"] = out.get("pp", 0.0) - 0.003 * gap
        else:
            out["pk"] = out.get("pk", 0.0) + 0.003 * gap
    return {k: round(v, 4) for k, v in out.items() if abs(v) >= 0.0005}


def stat_profile(team: Any) -> Dict[str, float]:
    """Team stat multipliers from all 12 systems (1.0 = neutral)."""
    return _cached(team, "stats", lambda: _stat_profile(team))


def _stat_profile(team: Any) -> Dict[str, float]:
    systems = team_systems(team)
    m = matches(team)
    acc = {k: 0.0 for k in STAT_KEYS}
    for cat in CATEGORY_ORDER:
        for k, v in option_stat_deltas(team, cat, systems.get(cat) or DEFAULTS[cat], m[cat]).items():
            acc[k] = acc.get(k, 0.0) + v
    # Execution: a roster that suits (and knows) its EV systems finishes better and defends tighter.
    ev = [m[c] for c in CATEGORY_ORDER if SYSTEMS[c]["strength"] == "EV"]
    ex = (sum(ev) / len(ev) - 60.0) if ev else 0.0
    acc["xg"] += 0.0016 * ex
    acc["allow"] -= 0.0012 * ex
    out = {}
    for k in STAT_KEYS:
        lo, hi = _STAT_CLAMP[k]
        out[k] = round(max(lo, min(hi, (1.0 + acc[k]) / _BASELINE[k])), 4)
    return out


def chance_tilts(team: Any) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """(attack, allow) chance-type tilts keyed by the ATTACKER's strength, for coaching_ai."""
    return _cached(team, "tilts", lambda: _chance_tilts(team))


def _chance_tilts(team: Any):
    fx = compiled_effects(team)
    attack: Dict[str, Dict[str, float]] = {"EV": {}, "PP": {}, "SH": {}}
    allow: Dict[str, Dict[str, float]] = {"EV": {}, "PP": {}, "SH": {}}
    own_map = {"EV": "EV", "PP": "PP", "PK": "SH"}
    opp_map = {"EV": "EV", "PP": "SH", "PK": "PP"}
    for bucket, eff in fx.items():
        for (side, ct), v in eff.items():
            if ct in ("EV", "PP"):
                continue  # bucket-wide terms live in stat_profile
            tgt = attack[own_map[bucket]] if side == "own" else allow[opp_map[bucket]]
            tgt[ct] = tgt.get(ct, 1.0) * float(v)
    return attack, allow


# ----------------------------------------------------------------------------- learning
def apply_system_reps(team: Any, won: bool = False) -> None:
    """After a game: everyone who played learns the systems they ran (a win sticks a bit more)."""
    if not systems_active(team):
        return
    systems = team.tactical_systems
    gain = 1.0 + (0.35 if won else 0.0)
    for cat in CATEGORY_ORDER:
        opt = systems.get(cat)
        if not opt:
            continue
        k = _rep_key(cat, opt)
        for p, _w in group_for(team, cat):
            d = getattr(p, "system_reps", None)
            if not isinstance(d, dict):
                d = {}
                try:
                    p.system_reps = d
                except Exception:
                    continue
            d[k] = min(240.0, float(d.get(k, 0.0)) + gain)
    n = int(getattr(team, "_systems_games", 0) or 0) + 1
    try:
        team._systems_games = n
    except Exception:
        pass
    if n % 4 == 0:
        bump_revision(team)


def strength_mult(team: Any) -> float:
    """The man behind the bench (services.coaching_staff): under 1% for his quality, a little more for a
    new coach's first weeks. Systems themselves act through stat_profile / chance_tilts."""
    return max(0.985, min(1.015, float(getattr(team, "_coach_edge", 1.0) or 1.0)))


# ----------------------------------------------------------------------------- CPU trade value
_PREMIUM_CACHE: Dict[Tuple[str, str, int], float] = {}


def system_fit_premium(team: Any, player: Any, day: int = 0) -> float:
    """-0.06..+0.10 value multiplier a club puts on a player for how he fits its systems
    and its likely linemates (chemistry). CPU clubs only: the user judges fit himself."""
    if team is None or player is None or _pos(player) == "G" or getattr(team, "_user_controlled_systems", False):
        return 0.0
    key = (_tid(team), str(getattr(player, "id", "")), int(day))
    hit = _PREMIUM_CACHE.get(key)
    if hit is not None:
        return hit
    systems = team_systems(team)
    grp = _pos(player)
    mates = sorted((p for p in _skaters(team) if _pos(p) == grp and p is not player), key=_ovr, reverse=True)
    mates = mates[: (9 if grp == "F" else 4)]
    gap = 0.0
    n = 0
    for cat in CATEGORY_ORDER:
        opt = systems.get(cat) or DEFAULTS[cat]
        f = player_fit(player, cat, opt, learned=False)
        if f is None:
            continue
        base = [player_fit(m, cat, opt, learned=False) or 50 for m in mates] or [55]
        gap += (f - sum(base) / len(base)) * (0.6 if SYSTEMS[cat]["strength"] != "EV" else 1.0)
        n += 1
    sys_term = (gap / max(1, n)) / 25.0
    chem_term = 0.0
    try:
        from app.sim_engine.systems.chemistry import calculate_pair_chemistry

        top = mates[:2]
        if top:
            vals = [float(calculate_pair_chemistry(player, m, {"team": team}).get("chemistry") or 60.0) for m in top]
            chem_term = (sum(vals) / len(vals) - 60.0) / 25.0
    except Exception:
        log.debug("premium chemistry failed", exc_info=True)
    prem = max(-0.06, min(0.10, 0.06 * sys_term + 0.04 * chem_term))
    if len(_PREMIUM_CACHE) > 20000:
        _PREMIUM_CACHE.clear()
    _PREMIUM_CACHE[key] = round(prem, 3)
    return _PREMIUM_CACHE[key]
