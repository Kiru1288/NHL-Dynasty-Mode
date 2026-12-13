"""Future draft classes: the kids who will be drafted in 2, 3 and 4 years, as real players.

The draft board only ever held the upcoming class; the next wave was spawned fresh each
summer. This module keeps the next three classes alive ahead of time so the same kids can
play the U15-U17 summer tournaments, show up on the future boards with a tier tag, grow
up, join a junior club at 16 and finally be drafted.

- ``league.youth_pipeline``: {draft_year: [Player, ...]} kids not yet on a junior club.
- ``league.youth_class_meta``: {draft_year: {...}} class strength, depth, whether it has a
  transcendent, decided once when the class is first built.
- Each future prospect carries ``_youth_draft_year`` and ``_preroll_tier`` (the tier the
  draft-class shaping pass will honour when he turns draft-eligible) and ``_youth_tag``.

Shaping (``_shape_draft_class_pipeline``) honours ``_preroll_tier``, so a "Franchise" kid
at 15 is shaped into the franchise prospect of his class at 18.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# (nationality for the name generator, home junior league, kids per class)
NATION_PLAN: List[Tuple[str, str, int]] = [
    ("Canada", "CHL_OHL", 18), ("Canada", "CHL_WHL", 16), ("Canada", "CHL_QMJHL", 16),
    ("USA", "USHL", 44),
    ("Sweden", "EU_J_SHL", 26),
    ("Finland", "EU_J_LIIGA", 24),
    ("Czechia", "EU_J_CZ", 22),
    ("Slovakia", "EU_J_SK", 22),
    ("Switzerland", "EU_J_SWISS", 22),
    ("Germany", "EU_J_DEL", 22),
    ("Russia", "EU_J_KHL_JR", 12),
    ("Norway", "EU_J_NOR", 6),
    ("Latvia", "EU_J_SHL", 4),
    ("Denmark", "EU_J_SHL", 4),
]
NAT_CODE = {"Canada": "CAN", "USA": "USA", "Sweden": "SWE", "Finland": "FIN", "Czechia": "CZE", "Slovakia": "SVK",
            "Switzerland": "SUI", "Germany": "GER", "Russia": "OAR", "Norway": "NOR", "Latvia": "LAT", "Denmark": "DEN"}

# Tier -> (current OVR fraction at 18 (lo, hi), potential (lo, hi)).
# Draft day overwrites these with the historical hit-rate curve. The bands
# stay in the same neighbourhood so a 16-year-old isn't already an 85.
TIER_BAND: Dict[str, Tuple[Tuple[float, float], Tuple[int, int]]] = {
    "transcendent": ((0.88, 0.94), (99, 99)),
    "franchise": ((0.78, 0.86), (94, 99)),
    "elite": ((0.74, 0.82), (88, 95)),
    "top": ((0.70, 0.78), (84, 91)),
    "round1_tail": ((0.66, 0.74), (80, 87)),
    "nhl_floor": ((0.60, 0.68), (74, 82)),
    "pool": ((0.50, 0.62), (62, 76)),
}
TIER_ORDER = ["transcendent", "franchise", "elite", "top", "round1_tail", "nhl_floor", "pool"]
TAG_FOR_TIER = {"transcendent": "Transcendent", "franchise": "Franchise", "elite": "Elite", "top": "Good",
                "round1_tail": "Good", "nhl_floor": "Solid", "pool": ""}
TAG_ORDER = ["Transcendent", "Generational", "Franchise", "Elite", "Good", "Solid", ""]
# Years-out scouting fog: chance the public tag is one notch off.
FOG_BY_YEARS_OUT = {1: 0.10, 2: 0.20, 3: 0.30}
GROWTH_PER_YEAR = 0.045  # OVR fraction a prospect gains per year on the way to 18


def _ident(p: Any) -> Any:
    return getattr(p, "identity", None)


def _pos(p: Any) -> str:
    raw = getattr(_ident(p), "position", None) if _ident(p) else getattr(p, "position", "C")
    return str(getattr(raw, "value", raw) or "C").upper()


def _ovr_frac(p: Any) -> float:
    try:
        from app.sim_engine.league_hierarchy_bootstrap import _player_ovr_frac

        return float(_player_ovr_frac(p))
    except Exception:
        return 0.45


def _upcoming(league: Any) -> int:
    from app.sim_engine.league_hierarchy_bootstrap import _upcoming_draft_year

    return int(_upcoming_draft_year(league))


def _first_year(p: Any, dy: int) -> bool:
    from app.sim_engine.league_hierarchy_bootstrap import _is_first_year_draft_eligible

    return bool(_is_first_year_draft_eligible(p, int(dy)))


def _drafted(p: Any) -> bool:
    return bool(getattr(p, "drafted", False) or getattr(p, "nhl_rights_team_id", None)
                or getattr(p, "rights_team_id", None) or getattr(p, "drafted_by", None))


def dev_league_players(league: Any) -> List[Tuple[Any, str, Dict[str, Any]]]:
    out = []
    for block in getattr(league, "development_leagues", None) or []:
        code = str(block.get("league_code") or "")
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                if not getattr(p, "retired", False):
                    out.append((p, code, tm))
    return out


def _state(league: Any) -> Tuple[Dict[int, List[Any]], Dict[int, Dict[str, Any]]]:
    pipe = getattr(league, "youth_pipeline", None)
    if not isinstance(pipe, dict):
        pipe = {}
        setattr(league, "youth_pipeline", pipe)
    meta = getattr(league, "youth_class_meta", None)
    if not isinstance(meta, dict):
        meta = {}
        setattr(league, "youth_class_meta", meta)
    return pipe, meta


def _class_slots(rng: random.Random, n_candidates: int) -> Tuple[List[str], Dict[str, Any]]:
    """The tiers this class will have, mirroring the draft-class shaping rolls."""
    from app.sim_engine.league_hierarchy_bootstrap import _CLASS_STRENGTH_TIERS, _DEPTH_QUALITY_TIERS

    try:
        from services.draft_ranking_logic import TRANSCENDENT_CLASS_PROB
    except Exception:
        TRANSCENDENT_CLASS_PROB = 0.0001
    roll, acc = rng.random(), 0.0
    strength, nf, ne, nt = "average", 1, 4, 8
    for label, w, f, e, t, _rng_top in _CLASS_STRENGTH_TIERS:
        acc += w
        if roll <= acc:
            strength, nf, ne, nt = label, f, e, t
            break
    roll, acc = rng.random(), 0.0
    depth, slots = "average", _DEPTH_QUALITY_TIERS[0][2]
    for label, w, s in _DEPTH_QUALITY_TIERS:
        acc += w
        if roll <= acc:
            depth, slots = label, s
            break
    transcendent = rng.random() < TRANSCENDENT_CLASS_PROB
    tiers: List[str] = (["transcendent"] if transcendent else []) + ["franchise"] * nf + ["elite"] * ne + ["top"] * nt
    tiers += ["round1_tail"] * min(int(slots.get("round1_tail", 40)), max(0, 32 - len(tiers)) + 6)
    tiers += ["nhl_floor"] * min(int(slots.get("nhl_floor", 22)), 26)
    tiers = tiers[:n_candidates]
    tiers += ["pool"] * max(0, n_candidates - len(tiers))
    generational = strength in ("strong", "elite") and nf > 0 and rng.random() < (0.30 if strength == "elite" else 0.12)
    return tiers, {"strength": strength, "depth": depth, "transcendent": transcendent, "generational": generational}


def _spawn_kid(rng: random.Random, nat: str, code: str, dy: int, season_year: int, tier: str,
               is_goalie: bool, used_names: set) -> Optional[Any]:
    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player

    age = max(13, int(season_year) + 18 - int(dy))
    years_out = max(0, 18 - age)
    (lo, hi), (plo, phi) = TIER_BAND.get(tier, TIER_BAND["pool"])
    shrink = GROWTH_PER_YEAR * years_out
    pos = Position.G if is_goalie else rng.choice([Position.C, Position.LW, Position.RW, Position.D, Position.D])
    try:
        p = _spawn_player(
            rng, pos=pos, ovr_lo=max(0.30, lo - shrink), ovr_hi=max(0.31, hi - shrink),
            age_lo=age, age_hi=age, used_names=used_names, league_players=[],
            pool_context="junior", nationality=nat, league_code=code, as_of_year=int(season_year),
        )
    except Exception:
        log.debug("youth spawn failed", exc_info=True)
        return None
    ident = _ident(p)
    try:
        # Draft-eligible for the first time in ``dy``: 18 by Sept 15 of that year.
        ident.birth_year = int(dy) - 18
        ident.birth_month = rng.randint(1, 8)
        ident.birth_day = rng.randint(1, 28)
        ident.age = age
        ident.draft_year = int(dy)
        p.age = age
    except Exception:
        log.debug("youth dob stamp failed", exc_info=True)
    pot = rng.randint(int(plo), int(phi))
    try:
        p.ratings["dev_potential"] = pot
        p.potential = pot / 99.0
    except Exception:
        log.debug("youth potential stamp failed", exc_info=True)
    _set_assignment(p, level="youth", league_code=code, club=f"{NAT_CODE.get(nat, nat)} minor hockey")
    setattr(p, "_youth_home_league", code)
    return p


def _stamp(p: Any, dy: int, tier: str, tag: str) -> None:
    setattr(p, "_youth_draft_year", int(dy))
    setattr(p, "_preroll_tier", tier)
    setattr(p, "_youth_tag", tag)


def ensure_future_classes(league: Any, season_year: Optional[int] = None, rng: Optional[random.Random] = None) -> Dict[int, int]:
    """Build the next four classes (once each). Returns {draft_year: class size}."""
    if league is None:
        return {}
    pipe, meta = _state(league)
    d0 = _upcoming(league)
    sy = int(season_year or (d0 - 1))
    out: Dict[int, int] = {}
    used_names = {str(getattr(_ident(p), "name", "") or "") for p, _c, _t in dev_league_players(league)}
    # Four classes ahead: the summer U15s are played by the class four drafts away.
    for dy in (d0 + 1, d0 + 2, d0 + 3, d0 + 4):
        if dy in meta:
            out[dy] = len(cohort(league, dy))
            continue
        r = rng or random.Random(f"youth|{dy}|{getattr(league, 'seed', '')}")
        existing = [p for p, _c, _t in dev_league_players(league)
                    if not _drafted(p) and not getattr(p, "_pipeline_shaped_year", None) and _first_year(p, dy)]
        by_nat: Dict[str, int] = {}
        for p in existing:
            nat = str(getattr(_ident(p), "nationality", "") or getattr(_ident(p), "birth_country", "") or "")
            by_nat[nat] = by_nat.get(nat, 0) + 1
        kids_plan: List[Tuple[str, str]] = []
        left = dict(by_nat)
        for nat, code, n in NATION_PLAN:
            have = min(n, left.get(nat, 0))
            left[nat] = left.get(nat, 0) - have
            kids_plan += [(nat, code)] * (n - have)
        total = len(existing) + len(kids_plan)
        tiers, cmeta = _class_slots(r, total)
        # Existing junior kids take tiers by current ability (a little noise); new kids get the rest.
        existing.sort(key=lambda p: -(_ovr_frac(p) + r.uniform(-0.05, 0.05)))
        tier_pool = list(tiers)
        top_tiers = [t for t in tier_pool if t != "pool"]
        r.shuffle(kids_plan)
        assigned_existing = []
        for p in existing:
            # Juniors already on clubs earn a share of the top tiers proportional to their number.
            if top_tiers and r.random() < len(existing) / max(1, total) * 1.4 and _ovr_frac(p) > 0.40:
                t = top_tiers.pop(0)
            else:
                t = "pool"
            tier_pool.remove(t)
            assigned_existing.append((p, t))
        r.shuffle(tier_pool)
        tier_pool.sort(key=lambda t: TIER_ORDER.index(t))
        new_kids: List[Any] = []
        gen_done = False
        g_share = max(10, len(kids_plan) // 12) / max(1, len(kids_plan))
        for i, (nat, code) in enumerate(kids_plan):
            t = tier_pool[i] if i < len(tier_pool) else "pool"
            # About one kid in twelve is a goalie; a franchise-tier goalie is rare.
            is_g = r.random() < g_share and t != "transcendent" and (t not in ("franchise", "elite") or r.random() < 0.10)
            kid = _spawn_kid(r, nat, code, dy, sy, t, is_g, used_names)
            if kid is None:
                continue
            tag = TAG_FOR_TIER.get(t, "")
            if t == "franchise" and cmeta["generational"] and not gen_done:
                tag, gen_done = "Generational", True
            _stamp(kid, dy, t, tag)
            new_kids.append(kid)
        for p, t in assigned_existing:
            tag = TAG_FOR_TIER.get(t, "")
            if t == "franchise" and cmeta["generational"] and not gen_done:
                tag, gen_done = "Generational", True
            _stamp(p, dy, t, tag)
        pipe[dy] = new_kids
        meta[dy] = {**cmeta, "built_for_season": sy, "size": len(new_kids) + len(assigned_existing)}
        out[dy] = meta[dy]["size"]
    # Drop classes that have been drafted already.
    for dy in [k for k in list(pipe) if int(k) <= d0 - 1]:
        pipe.pop(dy, None)
    return out


def graduate_pipeline(league: Any, season_year: int) -> int:
    """Pipeline kids who turn 16 join a junior club in their home league."""
    pipe, _meta = _state(league)
    if not pipe:
        return 0
    teams_by_code: Dict[str, List[Dict[str, Any]]] = {}
    for block in getattr(league, "development_leagues", None) or []:
        teams_by_code.setdefault(str(block.get("league_code") or ""), []).extend(block.get("teams") or [])
    moved = 0
    try:
        from app.sim_engine.league_hierarchy_bootstrap import _set_assignment
        from app.sim_engine.generation.prospect_league_scoring import initialize_prospect_season
    except Exception:
        return 0
    for dy in sorted(pipe):
        if int(dy) - int(season_year) > 2:
            continue
        stay = []
        for p in pipe[dy]:
            code = str(getattr(p, "_youth_home_league", "") or "")
            teams = teams_by_code.get(code) or teams_by_code.get("CHL_OHL") or next(iter(teams_by_code.values()), [])
            if not teams:
                stay.append(p)
                continue
            tm = min(teams, key=lambda t: len(t.get("players") or []))
            tm.setdefault("players", []).append(p)
            _set_assignment(p, level="junior", league_code=code, club=str(tm.get("name") or ""))
            try:
                p.context.current_team_id = str(tm.get("team_id") or "")
            except Exception:
                pass
            try:
                initialize_prospect_season(p, code, rng=random.Random(f"grad|{id(p)}"), season_year=int(season_year),
                                           calendar_iso=None, force=True)
            except Exception:
                log.debug("graduate init failed", exc_info=True)
            try:
                league.players.append(p)
            except Exception:
                pass
            moved += 1
        pipe[dy] = stay
        if not stay:
            pipe.pop(dy, None)
    return moved


def age_pipeline(league: Any, season_year: int) -> None:
    """Pipeline kids get a year older and a year better each summer."""
    pipe, _meta = _state(league)
    for dy, kids in pipe.items():
        age = max(13, int(season_year) + 18 - int(dy))
        for p in kids:
            ident = _ident(p)
            if ident is None or int(getattr(ident, "age", 0) or 0) >= age:
                continue
            try:
                ident.age = age
                p.age = age
                from app.sim_engine.engine import build_role_shaped_ratings

                (lo, hi), _pot = TIER_BAND.get(str(getattr(p, "_preroll_tier", "pool")), TIER_BAND["pool"])
                target = max(0.30, min(0.92, (lo + hi) / 2 - GROWTH_PER_YEAR * max(0, 18 - age)))
                pot = p.ratings.get("dev_potential")
                p.ratings = build_role_shaped_ratings(position=getattr(ident, "position", None), target_ovr=target,
                                                      rng=random.Random(f"age|{id(p)}|{age}"))
                p.ratings.pop("_generated_profile", None)
                if pot is not None:
                    p.ratings["dev_potential"] = pot
                inval = getattr(p, "_invalidate_ovr_memo", None)
                if callable(inval):
                    inval()
            except Exception:
                log.debug("youth aging failed", exc_info=True)


def cohort(league: Any, dy: int) -> List[Any]:
    """Every real player in the draft class of ``dy``: junior-club kids plus pipeline kids."""
    pipe, _meta = _state(league)
    out = [p for p, _c, _t in dev_league_players(league)
           if not _drafted(p) and (int(getattr(p, "_youth_draft_year", 0) or 0) == int(dy) or _first_year(p, dy))]
    seen = {id(p) for p in out}
    out += [p for p in pipe.get(int(dy), []) if id(p) not in seen]
    return out


def _fogged_tag(p: Any, years_out: int, season_year: int) -> str:
    tag = str(getattr(p, "_youth_tag", "") or "")
    r = random.Random(f"fog|{getattr(p, 'id', id(p))}|{season_year}")
    if tag in ("Transcendent", "") or r.random() >= FOG_BY_YEARS_OUT.get(years_out, 0.0):
        return tag
    # Scouts can be a notch high or low between Franchise and Solid; they never invent a
    # Generational or Transcendent talent (or hide one).
    if tag in ("Generational",):
        return tag
    i = TAG_ORDER.index(tag) if tag in TAG_ORDER else len(TAG_ORDER) - 1
    j = max(2, min(len(TAG_ORDER) - 2, i + (1 if r.random() < 0.55 else -1)))
    return TAG_ORDER[j]


def _tag_move(p: Any) -> int:
    """+1 climbed a tier at the last re-evaluation, -1 fell, 0 held (true tags, not fog)."""
    prev = getattr(p, "_youth_tag_prev", None)
    cur = str(getattr(p, "_youth_tag", "") or "")
    if prev is None or prev == cur:
        return 0
    pi = TAG_ORDER.index(prev) if prev in TAG_ORDER else len(TAG_ORDER)
    ci = TAG_ORDER.index(cur) if cur in TAG_ORDER else len(TAG_ORDER)
    return 1 if ci < pi else -1


PUBLIC_READ_ERROR = {1: 0.020, 2: 0.030, 3: 0.040}  # OVR-fraction error in the public read
PUBLIC_TIER_ERROR = {1: 0.55, 2: 0.85, 3: 1.15}    # tiers of error in how good the world thinks he is


def _public_score(p: Any, years_out: int, season_year: int, *, ovr: Optional[float] = None,
                  stock: Optional[float] = None, ppg: Optional[float] = None) -> float:
    """What the hockey world believes about a kid: present ability, junior production,
    summer-tournament stock, and a *perception* of his tier that is wrong by a tier or
    more years out and sharpens as the draft nears. The true tier is only ever seen
    through that error, so the board can't be read as hidden potential."""
    cur = _ovr_frac(p) if ovr is None else float(ovr)
    st = float(getattr(p, "_youth_stock", 0.0) or 0.0) if stock is None else float(stock)
    form = 0.0 if ppg is None or _pos(p) == "G" else max(-0.04, min(0.06, (ppg - 0.75) * 0.05))
    tag = str(getattr(p, "_youth_tag", "") or "")
    idx = TAG_ORDER.index(tag) if tag in TAG_ORDER else len(TAG_ORDER) - 1
    r = random.Random(f"pubread|{getattr(p, 'id', id(p))}|{season_year}")
    perceived = idx + r.gauss(0.0, PUBLIC_TIER_ERROR.get(int(years_out), 1.15))
    err = r.gauss(0.0, PUBLIC_READ_ERROR.get(int(years_out), 0.04))
    return (len(TAG_ORDER) - perceived) * 0.1 + cur + st * 0.01 + form + err


def future_board(league: Any, dy: int, n: int = 30) -> List[Dict[str, Any]]:
    """Public top-N for a future class: an early public projection, not ratings.

    Ranks and tags come from the public read (``_public_score``), so they can be wrong
    and they move year to year. The class keeps its number of each tag (the class's
    depth is a known scouting story), but who wears which tag is the public's guess.
    Only a Transcendent kid is a certainty everyone shares."""
    d0 = _upcoming(league)
    years_out = max(1, int(dy) - d0)
    sy = d0 - 1
    players = cohort(league, dy)
    if not players:
        return []
    scored = []
    for p in players:
        ppg = _season_ppg(p)
        now = _public_score(p, years_out, sy, ppg=ppg)
        last_ovr = getattr(p, "_youth_last_ovr", None)
        prev = None
        if last_ovr is not None:
            prev = _public_score(p, years_out + 1, sy - 1, ovr=float(last_ovr),
                                 stock=float(getattr(p, "_youth_stock_seen", 0.0) or 0.0), ppg=None)
        scored.append((p, now, prev, ppg))
    scored.sort(key=lambda t: -t[1])
    prev_rank: Dict[int, int] = {}
    with_prev = sorted((t for t in scored if t[2] is not None), key=lambda t: -t[2])
    for i, t in enumerate(with_prev):
        prev_rank[id(t[0])] = i + 1

    # Tag supply: the class's real tag counts, handed out in public-read order.
    true_tags = [str(getattr(p, "_youth_tag", "") or "") for p in players]
    trans = [t[0] for t in scored if str(getattr(t[0], "_youth_tag", "") or "") == "Transcendent"]
    supply = sorted((t for t in true_tags if t and t != "Transcendent"),
                    key=lambda t: TAG_ORDER.index(t) if t in TAG_ORDER else 99)
    if years_out > 1:
        supply = ["Franchise" if t == "Generational" else t for t in supply]
    order = trans + [t[0] for t in scored if t[0] not in trans]
    by_id = {id(t[0]): t for t in scored}
    rows = []
    for i, p in enumerate(order[:n]):
        _p, now, _prev, ppg = by_id[id(p)]
        if p in trans:
            tag = "Transcendent"
        else:
            k = i - len(trans)
            tag = supply[k] if k < len(supply) else ""
        ident = _ident(p)
        fa = getattr(p, "_franchise_assignment", None) or {}
        pr = prev_rank.get(id(p))
        rows.append({
            "player_id": str(getattr(p, "id", "") or ""),
            "name": str(getattr(ident, "name", "") or ""),
            "pos": _pos(p),
            "age": int(getattr(ident, "age", 0) or 0),
            "nationality": str(getattr(ident, "nationality", "") or getattr(ident, "birth_country", "") or ""),
            "club": str(fa.get("club") or ""),
            "league": str(fa.get("league_code") or getattr(p, "_youth_home_league", "") or ""),
            "height_cm": getattr(ident, "height_cm", None),
            "tag": tag,
            "rank": i + 1,
            "prev_rank": pr,
            # Places climbed (+) or slipped (-) in the public read since last summer.
            "move": (pr - (i + 1)) if pr is not None else 0,
            "ppg": round(ppg, 2) if ppg is not None else None,
            "gp": int(((getattr(p, "_prospect_season_stats", None) or {}).get("gp") or 0)) if isinstance(getattr(p, "_prospect_season_stats", None), dict) else 0,
            "stock": round(float(getattr(p, "_youth_stock", 0.0) or 0.0), 1),
        })
    return rows


# --------------------------------------------------------------------------- yearly movement

def _season_ppg(p: Any) -> Optional[float]:
    st = getattr(p, "_prospect_season_stats", None)
    if not isinstance(st, dict):
        return None
    try:
        gp = int(st.get("gp") or 0)
        pts = float(st.get("points") or (float(st.get("goals") or 0) + float(st.get("assists") or 0)))
    except (TypeError, ValueError):
        return None
    if gp < 10:
        return None
    return pts / gp


def _form_scores(players: List[Any]) -> Dict[int, float]:
    """Season form, z-scored within the class: junior production (by league), summer
    tournament stock, and how much his game grew since last summer."""
    by_league: Dict[str, List[float]] = {}
    for p in players:
        v = _season_ppg(p)
        if v is not None and _pos(p) != "G":
            code = str((getattr(p, "_franchise_assignment", None) or {}).get("league_code") or "")
            by_league.setdefault(code, []).append(v)
    norms = {k: (sum(v) / len(v), max(0.15, (sum((x - sum(v) / len(v)) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5))
             for k, v in by_league.items() if len(v) >= 4}
    raw: Dict[int, float] = {}
    for p in players:
        score = 0.0
        v = _season_ppg(p)
        code = str((getattr(p, "_franchise_assignment", None) or {}).get("league_code") or "")
        if v is not None and code in norms:
            mu, sd = norms[code]
            score += max(-2.5, min(2.5, (v - mu) / sd)) * 0.9
        score += max(-1.0, min(3.0, float(getattr(p, "_youth_stock", 0.0) or 0.0) - float(getattr(p, "_youth_stock_seen", 0.0) or 0.0))) * 0.35
        last = getattr(p, "_youth_last_ovr", None)
        cur = _ovr_frac(p)
        if last is not None:
            score += max(-1.5, min(1.5, (cur - float(last) - GROWTH_PER_YEAR) / 0.03)) * 0.5
        raw[id(p)] = score
    if not raw:
        return {}
    mu = sum(raw.values()) / len(raw)
    sd = max(0.25, (sum((x - mu) ** 2 for x in raw.values()) / max(1, len(raw) - 1)) ** 0.5)
    return {k: (v - mu) / sd for k, v in raw.items()}


def reevaluate_future_tiers(league: Any, season_year: int) -> Dict[int, Dict[str, int]]:
    """Once a year, before last season's stats are wiped: a prospect's tier is not fixed.

    A kid who has a big year (production for his league, summer tournaments, growth)
    can climb past one who stalls. The class keeps the same number of each tier: places
    are re-dealt by tier with inertia plus form. Further-out classes move more.
    Ceilings follow the new tier, so the change is real, not just a label.
    """
    _pipe, meta = _state(league)
    if not meta:
        return {}
    d0 = _upcoming(league)
    out: Dict[int, Dict[str, int]] = {}
    for dy in sorted(meta):
        if int(dy) < d0:
            continue
        players = [p for p in cohort(league, dy) if getattr(p, "_preroll_tier", None) and not getattr(p, "_pipeline_shaped_year", None)]
        if len(players) < 8:
            continue
        years_out = max(0, int(dy) - d0)
        form = _form_scores(players)
        weight = 0.55 + 0.15 * years_out
        r = random.Random(f"retier|{dy}|{season_year}")
        tiers = sorted((str(p._preroll_tier) for p in players), key=lambda t: TIER_ORDER.index(t) if t in TIER_ORDER else 99)
        keyed = sorted(
            players,
            key=lambda p: (TIER_ORDER.index(str(p._preroll_tier)) if str(p._preroll_tier) in TIER_ORDER else 6)
            - form.get(id(p), 0.0) * weight + r.uniform(-0.25, 0.25),
        )
        up = down = 0
        gen_left = bool((meta.get(dy) or {}).get("generational"))
        for p, t in zip(keyed, tiers):
            old = str(p._preroll_tier)
            prev_tag = str(getattr(p, "_youth_tag", "") or "")
            if t != old:
                oi, ni = TIER_ORDER.index(old), TIER_ORDER.index(t)
                up += int(ni < oi)
                down += int(ni > oi)
                _plo_phi = TIER_BAND.get(t, TIER_BAND["pool"])[1]
                try:
                    pot = int(p.ratings.get("dev_potential") or 0)
                    p.ratings["dev_potential"] = max(_plo_phi[0], min(_plo_phi[1], pot)) if pot else _plo_phi[0]
                    p.potential = p.ratings["dev_potential"] / 99.0
                except Exception:
                    log.debug("retier potential failed", exc_info=True)
                p._preroll_tier = t
            tag = TAG_FOR_TIER.get(t, "")
            if t == "franchise" and gen_left:
                tag, gen_left = "Generational", False
            if t == "transcendent":
                tag = "Transcendent"
            p._youth_tag = tag
            setattr(p, "_youth_tag_prev", prev_tag)
            setattr(p, "_youth_last_ovr", _ovr_frac(p))
            setattr(p, "_youth_stock_seen", float(getattr(p, "_youth_stock", 0.0) or 0.0))
        out[int(dy)] = {"up": up, "down": down}
    return out
