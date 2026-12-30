"""
Primary NHL player-and-pick package valuation path (uncapped relative scale).

Separate stacks still exist for draft-day trades, cap-casualty partner scoring,
and some ambient heuristics — do not treat this module as the only valuation system.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

from app.sim_engine.economy.team_needs import TeamNeeds, is_player_injured
from app.sim_engine.economy.cap_engine import player_cap_hit_millions
from app.sim_engine.economy.player_value import (
    is_prospect_for_valuation,
    prospect_valuation_ovr,
)
from app.sim_engine.trades.trade_asset import (
    DraftPickTradeAsset,
    PlayerTradeAsset,
    TradePackage,
    find_player_on_team_roster,
    player_display_name,
)
from app.sim_engine.trades.trade_pick_registry import get_pick_by_id
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

logger = logging.getLogger(__name__)

# Bump when the talent curve / depth-star spread changes so Trade Hub caches rebuild
# without requiring a new franchise save.
TRADE_VALUE_FORMULA_VERSION = 26  # v26: talent curve eases past 93; v24: everyday regulars priced at market, contract-control multiplier (term, cost, rentals by season left), dynamic window/need mults; v23: rights-only discounts (RFA rights, summer pending UFAs); v22: v22: pick slot curve on the player scale; size/toughness pricing
# Soft ceiling used only for UI-relative clamps / legacy helpers — player totals are uncapped.
TRADE_VALUE_SOFT_CEIL = 4000.0
LEAGUE_MINIMUM_AAV_M = 0.775
# Contract burden: value lost per $1M of overpay per remaining season.
CONTRACT_BURDEN_PER_M_YEAR = 2.0
CONTRACT_BURDEN_MAX = 90.0
# Hard floor for a player's final trade value (albatross contracts).
PLAYER_VALUE_FLOOR = -60.0
# Reduced fallback when enrichment fails — never return raw OVR (82 ≈ elite TV).
TRADE_VALUE_FALLBACK_SCALE = 0.55
TRADE_VALUE_FALLBACK_FLOOR = 3.0
TRADE_VALUE_FALLBACK_CEIL = 45.0

# --- v14 rebalance knobs ---------------------------------------------------------
# Future picks: modest per-year discount, never crushing.
FUTURE_PICK_DISCOUNT_PER_YEAR = 0.07
FUTURE_PICK_DISCOUNT_CAP = 0.18
# Prospect premium (age <= 22, potential >= 80): value floor by ceiling, strongly
# convex so a 90-potential teenager is a premium asset even at ~70 OVR.
PROSPECT_PREMIUM_MAX_AGE = 23
PROSPECT_PREMIUM_MIN_POT = 74.0
# v16: prospects are the league's scarcest currency — floors roughly 1.5x v15 and
# extended down to mid-ceiling (74+) kids so a pipeline is never "worthless".
_PROSPECT_FLOOR_ANCHORS: Tuple[Tuple[float, float], ...] = (
    (74.0, 5.0),
    (77.0, 8.0),
    (80.0, 14.0),
    (82.0, 22.0),
    (84.0, 48.0),
    (86.0, 78.0),
    (88.0, 118.0),
    (90.0, 165.0),
    (92.0, 215.0),
    (94.0, 265.0),
    (97.0, 330.0),
)
# AHL-only veterans (age 23+, low ceiling): near-zero filler.
AHL_FILLER_BASE = 1.0
AHL_FILLER_PER_OVR = 0.6  # per OVR point above 70
AHL_HIGH_CEILING_MULT = 0.55  # 23+ AHL tweeners who still project (POT >= 80)
# Depth roles (rank on their own NHL roster): value multipliers + role-fair AAV.
# v16: depth was still fetching 2nd/3rd-round-pick returns; bottom-six F and
# third-pair D are replaceable and should come cheap.
DEPTH_ROLE_MULT = {
    # v24: depth was priced below a 7th-round pick. A third-liner or third-pair D on a
    # fair deal is a mid-round pick; a fourth-liner is a late-round one.
    "third_line_f": 0.74,
    "fourth_line_f": 0.52,
    "third_pair_d": 0.68,
    "extra_d": 0.46,
}
# Talent-based depth role (ignores where he slots on his own club): a 75 OVR is a
# bottom-six forward league-wide even when a weak team dresses him in its top six.
DEPTH_TALENT_F = ((73.0, "fourth_line_f"), (76.5, "third_line_f"))
DEPTH_TALENT_D = ((72.0, "extra_d"), (75.5, "third_pair_d"))
# What the role is worth before the contract becomes the asset. Ordinary
# multi-year money on a replaceable player is a liability, not a pick.
DEPTH_ROLE_AAV_M = {
    # v24: what the market actually pays these roles (was ~25% under, so ordinary deals read as dumps).
    "third_line_f": 2.6,
    "fourth_line_f": 1.2,
    "third_pair_d": 2.4,
    "extra_d": 1.1,
}
DEPTH_ROLE_LABEL = {
    "third_line_f": "Third-line role",
    "fourth_line_f": "Fourth-line / extra forward",
    "third_pair_d": "Third-pair defenceman",
    "extra_d": "Depth / extra defenceman",
    "everyday": "Everyday NHLer",
}
DEPTH_ROLE_MAX_VAL_OVR = 81.0  # legit top-6 talent buried on a deep club is not "depth"
ROLE_BURDEN_PER_M_YEAR = 3.4
ROLE_BURDEN_TOLERANCE_M = 0.15
ROLE_BURDEN_MAX = 48.0


def _clamp(x: float, lo: float = 0.0, hi: float = TRADE_VALUE_SOFT_CEIL) -> float:
    return lo if x < lo else hi if x > hi else x


def player_value_tier(total: float) -> str:
    """Tier bands on the v20 scale. A true star is several times a first-liner."""
    v = float(total)
    if v >= 280:
        return "Franchise"
    if v >= 140:
        return "Elite"
    if v >= 70:
        return "Top Asset"
    if v >= 32:
        return "Useful"
    if v >= 14:
        return "Depth"
    if v >= 0:
        return "Replacement"
    return "Negative Value"


def pick_value_tier(total: float) -> str:
    """Pick tiers on the shared uncapped asset scale."""
    v = float(total)
    if v >= 700:
        return "FRANCHISE"
    if v >= 400:
        return "ELITE"
    if v >= 200:
        return "TOP ASSET"
    if v >= 90:
        return "USEFUL"
    if v >= 35:
        return "DEPTH"
    return "LOW"


def _protection_discount(protection: Any, rnd: int) -> float:
    """Scales with how much is protected. A flat 8 made "top-31" (a pick that almost
    surely rolls a year) cost the same as "top-3"."""
    if not protection:
        return 0.0
    prot = str(protection).lower().replace("_", "-")
    if rnd != 1:
        return 3.0
    if "lottery" in prot:
        return 12.0
    import re as _re

    m = _re.search(r"top-?(\d+)", prot)
    if m:
        n = max(1, min(32, int(m.group(1))))
        return round(3.0 + 0.95 * n, 1)  # top-3 ~6, top-10 ~12.5, top-20 ~22
    return 8.0


def _pick_projected_range(proj: Dict[str, Any], rnd: int) -> str:
    league_rank = proj.get("league_rank")
    points_pct = proj.get("points_pct")
    window = str(proj.get("window") or "").lower()
    n_teams = 32

    if rnd > 1:
        if league_rank is None and points_pct is None and not window:
            return "UNKNOWN"
        if window == "contender" or (league_rank is not None and league_rank <= 10):
            return "LATE"
        if window == "rebuild" or (league_rank is not None and league_rank >= 24):
            return "MID"
        return "MID"

    if league_rank is not None:
        if league_rank >= max(1, n_teams - 6):
            return "LOTTERY"
        if league_rank >= max(1, n_teams - 12):
            return "TOP 10"
        if league_rank <= 6:
            return "CONTENDER"
        if league_rank <= 14:
            return "LATE"
        return "MID"

    if points_pct is not None:
        if points_pct < 0.42:
            return "LOTTERY"
        if points_pct < 0.48:
            return "TOP 10"
        if points_pct > 0.58:
            return "CONTENDER"
        if points_pct > 0.53:
            return "LATE"
        return "MID"

    if window == "rebuild":
        return "LOTTERY"
    if window == "contender":
        return "CONTENDER"
    if window in ("declining", "emerging"):
        return "TOP 10"
    return "UNKNOWN"


#: Value of a known overall slot on the player asset scale (v21). Players run
#: 83 OVR ~75 · 86 ~180 · 88 ~660 · 90 ~1350 · 92 ~3300 (prime, fair deal), and a top-3
#: prospect a year after the draft already prices at 2000-5000. A pick at ~85 (v20) was
#: worth a fourth-liner next to the player it becomes. A lottery pick is now star-level
#: currency: #1 ~ an 89-90 player, a mid 1st ~ an 86, a late 1st ~ an 84, a 2nd ~ an 81-82.
SLOT_CURVE_POINTS = (
    # v25: flatter from #2 back. #6 was worth four #26s, so moving down 20 spots cost the
    # other club two extra firsts; it is now about one future first and a mid-rounder.
    (1, 950.0), (2, 760.0), (3, 630.0), (5, 440.0), (8, 310.0), (10, 262.0),
    (16, 185.0), (24, 142.0), (32, 112.0), (40, 84.0), (50, 63.0), (64, 44.0),
    (80, 30.0), (96, 22.0), (128, 14.0), (160, 9.0), (200, 6.0), (224, 5.0),
)


def slot_curve_value(overall_slot: int) -> float:
    """Value of a known draft slot on the shared uncapped asset scale.

    Log-linear between the anchor slots in ``SLOT_CURVE_POINTS``: always falling,
    steep through the lottery, long tail through seven rounds.
    """
    slot = max(1, int(overall_slot))
    pts = SLOT_CURVE_POINTS
    if slot >= pts[-1][0]:
        return pts[-1][1]
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if s0 <= slot <= s1:
            t = (slot - s0) / float(s1 - s0)
            return float(math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0))))
    return pts[0][1]


_ROUND_AVG_CACHE: Dict[Tuple[int, int], float] = {}


def round_average_value(rnd: int, n_teams: int = 32) -> float:
    """Mean slot value across a round: what a pick is worth when nobody knows where it lands."""
    key = (int(rnd), int(n_teams))
    if key not in _ROUND_AVG_CACHE:
        lo = (max(1, int(rnd)) - 1) * n_teams + 1
        vals = [slot_curve_value(k) for k in range(lo, lo + n_teams)]
        _ROUND_AVG_CACHE[key] = sum(vals) / max(1, len(vals))
    return _ROUND_AVG_CACHE[key]


def _known_slot_bump(slot: int) -> float:
    """Currency bump for a pick whose overall slot is known. Continuous and never
    rising, so the value of a known slot always falls as the slot gets later.

    v21: the slot curve already carries the round currency, so this is 1.0. Kept for callers.
    """
    return 1.0
    s = max(1, int(slot))
    if s <= 22:
        return 1.0 + 0.38 * min(1.0, max(0.15, (s - 4.0) / 18.0))
    if s <= 64:
        return 1.38
    if s <= 96:
        return 1.38 - 0.38 * (s - 64) / 32.0
    return 1.0


def _known_pick_slot(pick_row: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[int]:
    """Overall slot when the draft board has already resolved this pick."""
    for key in ("overall_pick", "overall", "known_slot"):
        val = pick_row.get(key)
        if val not in (None, ""):
            try:
                slot = int(val)
            except (TypeError, ValueError):
                continue
            if slot >= 1:
                return slot
    slots = ctx.get("known_pick_slots")
    if isinstance(slots, dict):
        pid = str(pick_row.get("pick_id") or "")
        val = slots.get(pid)
        if val not in (None, ""):
            try:
                slot = int(val)
            except (TypeError, ValueError):
                return None
            if slot >= 1:
                return slot
    return None


def _pick_projected_slot(proj: Dict[str, Any], rnd: int) -> Optional[int]:
    league_rank = proj.get("league_rank")
    if league_rank is not None and rnd == 1:
        # Rank 1 is the best club, so their first-round pick sits at the back of the round.
        return max(1, min(32, 33 - int(league_rank)))
    points_pct = proj.get("points_pct")
    if points_pct is not None and rnd == 1:
        return int(_clamp(32 - (points_pct - 0.35) * 48.0, 1, 32))
    window = str(proj.get("window") or "").lower()
    if rnd != 1:
        return None
    # No usable record (preseason / early October): project from direction. A rebuilding
    # club picks near the top, a contender near the back (this mapping used to be inverted).
    if window == "rebuild":
        return 5
    if window == "contender":
        return 26
    if window == "declining":
        return 12
    return None


def _pick_value_context(
    proj: Dict[str, Any],
    *,
    years_out: int,
    protection: Any,
    original_team: Any,
) -> str:
    reasons: List[str] = []
    window = str(proj.get("window") or "").lower()
    if window == "rebuild":
        reasons.append("Bad team")
    elif window == "contender":
        reasons.append("Contender")
    elif window in ("declining", "emerging"):
        reasons.append("Bubble team")

    if years_out >= 2:
        reasons.append("Future uncertainty")
    elif years_out == 1:
        reasons.append("Next-year outlook")

    if protection:
        reasons.append("Protected pick")

    cap_pressure = _team_cap_pressure(original_team) if original_team is not None else ""
    if cap_pressure in ("high", "critical", "trapped"):
        reasons.append("Cap trouble")

    core = float(proj.get("core_strength") or 0.0)
    if core > 0 and core < 72:
        reasons.append("Weak roster")
    elif core >= 83:
        reasons.append("Strong roster")

    if not reasons:
        return "League-average projection"
    return " · ".join(reasons[:3])


def _prospect_draft_tier(player: Any) -> float:
    for key in ("draft_tier", "prospect_tier", "prospect_grade"):
        raw = getattr(player, key, None)
        if raw is None:
            continue
        s = str(raw).upper()
        if s in ("A+", "FRANCHISE"):
            return 1.0
        if s in ("A", "ELITE"):
            return 0.85
        if s in ("B+", "TOP"):
            return 0.65
        if s in ("B",):
            return 0.45
        if s in ("C+", "C"):
            return 0.25
    return 0.0


def _scouting_confidence(player: Any) -> float:
    for key in ("scouting_confidence", "scout_confidence", "scouted_pct"):
        try:
            v = float(getattr(player, key, 0) or 0)
            if v > 0:
                return v / 100.0 if v > 1.5 else v
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return 0.5


def _prospect_upside_score(player: Any, ovr: float, age: int, pot: float) -> float:
    """Youth upside for trade value — bounded so age alone cannot mint stars.

    Age bonuses require real upside (potential above current OVR) or an already
    established NHL floor. Draft tier and high-pot/low-ovr premiums still apply,
    but the total cannot overwhelm intrinsic talent.
    """
    if age >= 23:
        return 0.0
    upside = max(0.0, pot - ovr)
    tier = _prospect_draft_tier(player)
    confidence = _scouting_confidence(player)
    base = upside * 0.18
    # Age bump only when there is projection or proven NHL ability.
    if upside >= 4.0 or ovr >= 75:
        if age <= 20:
            base += 1.6
        elif age <= 21:
            base += 1.0
        elif age <= 22:
            base += 0.5
    elif age <= 21 and upside >= 2.5:
        base += 0.6
    if tier >= 0.85:
        base += 4.0
    elif tier >= 0.65:
        base += 2.5
    elif tier >= 0.45:
        base += 1.2
    if pot >= 88 and ovr < 74:
        base += 2.5
    elif pot >= 84 and ovr < 70:
        base += 1.5
    # Established NHL regulars should not get prospect-style upside bags.
    if ovr >= 78 and upside < 3.0:
        base *= 0.55
    elif ovr >= 76 and upside < 2.0:
        base *= 0.70
    # Low-overall depth prospects stay cheap even when young.
    if ovr < 70:
        base *= 0.55
    elif ovr < 74:
        base *= 0.75
    base *= 0.75 + 0.5 * confidence
    return _clamp(base, 0.0, 8.0)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def sync_trade_standings(league: Any, standings: Any = None) -> int:
    """Stamp each club with its live record (gp, pts, pts_pct, rank) for pick/finish projections.

    Teams carry no gp/w/l attributes, so pick values used to fall back to the club's window
    label for every projection. Reads a StandingsTable when given, else the engine's
    per-tick snapshot on the league. Returns the number of clubs stamped.
    """
    rows: Dict[str, Dict[str, float]] = {}
    recs = getattr(standings, "records", None) if standings is not None else None
    if isinstance(recs, dict) and recs:
        for tid, rec in recs.items():
            w = int(getattr(rec, "wins", 0) or 0)
            l_ = int(getattr(rec, "losses", 0) or 0)
            otl = int(getattr(rec, "otl", 0) or getattr(rec, "ot_losses", 0) or 0)
            gp = w + l_ + otl
            pts = 2 * w + otl
            rows[str(tid)] = {"gp": gp, "pts": pts, "pts_pct": pts / max(1, 2 * gp)}
    else:
        snap = getattr(league, "_cpu_standings_snapshot", None) or {}
        for tid, row in snap.items():
            if isinstance(row, dict):
                rows[str(tid)] = {"gp": int(row.get("gp") or 0), "pts": int(row.get("pts") or 0),
                                  "pts_pct": float(row.get("pts_pct") or 0.0)}
    if not rows:
        return 0
    ranked = sorted(rows.items(), key=lambda kv: (-kv[1]["pts_pct"] if kv[1]["gp"] else 0.0, -kv[1]["pts"]))
    n = 0
    teams = list(getattr(league, "teams", None) or [])
    by_id = {str(getattr(t, "team_id", getattr(t, "id", ""))): t for t in teams}
    for rank, (tid, row) in enumerate(ranked, start=1):
        t = by_id.get(tid)
        if t is None:
            continue
        try:
            setattr(t, "_trade_standings", {**row, "rank": rank, "n_teams": len(ranked)})
            n += 1
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return n


def _team_points_pct(team: Any) -> Optional[float]:
    if team is None:
        return None
    live = getattr(team, "_trade_standings", None)
    if isinstance(live, dict) and int(live.get("gp") or 0) >= 5:
        return float(live.get("pts_pct") or 0.0)
    gp = _safe_float(getattr(team, "gp", getattr(team, "games_played", 0)), 0.0)
    pts = _safe_float(getattr(team, "pts", getattr(team, "points", 0)), 0.0)
    if gp > 0 and pts >= 0:
        return pts / max(1.0, gp * 2.0)
    w = _safe_float(getattr(team, "w", getattr(team, "wins", 0)), 0.0)
    l = _safe_float(getattr(team, "l", getattr(team, "losses", 0)), 0.0)
    otl = _safe_float(getattr(team, "otl", getattr(team, "ot_losses", 0)), 0.0)
    gp2 = w + l + otl
    if gp2 <= 0:
        return None
    pts2 = w * 2.0 + otl
    return pts2 / max(1.0, gp2 * 2.0)


def _team_core_strength(team: Any) -> float:
    roster = list(getattr(team, "roster", None) or [])
    if not roster:
        return 0.0
    vals: List[float] = []
    for p in roster:
        try:
            vals.append(_player_ovr(p))
        except Exception:
            continue
    if not vals:
        return 0.0
    vals.sort(reverse=True)
    top = vals[:10]
    return sum(top) / max(1, len(top))


def _team_league_rank(team: Any, team_by_id: Optional[Dict[str, Any]] = None) -> Optional[int]:
    if team is None:
        return None
    live = getattr(team, "_trade_standings", None)
    if isinstance(live, dict) and int(live.get("gp") or 0) >= 5 and live.get("rank"):
        return int(live["rank"])
    for key in ("league_rank", "overall_rank", "standings_rank"):
        v = getattr(team, key, None)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    if not isinstance(team_by_id, dict) or len(team_by_id) < 2:
        return None
    ranked: List[Tuple[float, str]] = []
    for tid, tm in team_by_id.items():
        pct = _team_points_pct(tm)
        if pct is None:
            continue
        ranked.append((pct, str(tid)))
    if not ranked:
        return None
    ranked.sort(key=lambda x: -x[0])
    my_id = str(getattr(team, "team_id", getattr(team, "id", "")) or "")
    for idx, (_, tid) in enumerate(ranked, start=1):
        if tid == my_id:
            return idx
    return None


def _projected_finish_risk(team: Any, *, team_by_id: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    p_pct = _team_points_pct(team)
    core = _team_core_strength(team)
    window = _team_window(team)
    score = 0.0
    if p_pct is not None:
        if p_pct < 0.42:
            score += 16.0
        elif p_pct < 0.47:
            score += 11.0
        elif p_pct < 0.51:
            score += 7.0
        elif p_pct > 0.58:
            score -= 8.0
        elif p_pct > 0.54:
            score -= 4.0
    if core > 0:
        if core < 70:
            score += 10.0
        elif core < 74:
            score += 6.0
        elif core > 83:
            score -= 9.0
        elif core > 79:
            score -= 5.0
    if window == "rebuild":
        score += 5.0
    elif window == "declining":
        score += 3.0
    elif window == "contender":
        score -= 4.0
    league_rank = _team_league_rank(team, team_by_id)
    if league_rank is not None:
        n_teams = len(team_by_id) if isinstance(team_by_id, dict) and team_by_id else 32
        if league_rank >= max(1, n_teams - 4):
            score += 12.0
        elif league_rank >= max(1, n_teams - 8):
            score += 6.0
        elif league_rank <= 5:
            score -= 6.0
    return {
        "projected_risk_score": round(score, 2),
        "points_pct": round(p_pct, 4) if p_pct is not None else None,
        "core_strength": round(core, 2),
        "window": window,
        "league_rank": league_rank,
    }


def _player_ovr(player: Any) -> float:
    """Canonical 0–99 display OVR aligned with roster / FA economy."""
    try:
        from app.sim_engine.entities.player import player_current_ovr_01

        return float(player_current_ovr_01(player)) * 99.0
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    fn = getattr(player, "ovr", None)
    if callable(fn):
        try:
            v = float(fn())
        except Exception:
            v = 0.0
    else:
        v = _safe_float(getattr(player, "overall", None), _safe_float(fn, 0.0))
    if v <= 1.5:
        return v * 99.0
    return v


def _player_potential_ovr(player: Any, current_ovr: float) -> float:
    """Development ceiling on the same 0–99 scale as current OVR."""
    try:
        from app.sim_engine.entities.chapter_attributes import get_player_chapters

        chapters = get_player_chapters(player)
        pot = chapters.get("potential")
        if pot is not None:
            return max(float(current_ovr), float(pot))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ratings = getattr(player, "ratings", None)
    if isinstance(ratings, dict):
        for key in ("dev_potential", "potential", "pot"):
            if key in ratings:
                v = _safe_float(ratings.get(key), 0.0)
                if v > 1.5:
                    return v
                if v > 0:
                    return v * 99.0
    pot = _safe_float(getattr(player, "potential", 0), 0.0)
    if pot <= 1.5 and pot > 0:
        return pot * 99.0
    if pot > 1.5:
        return pot
    return current_ovr


def _trade_valuation_ovr(
    player: Any,
    *,
    ovr: float,
    pot: float,
    age: int,
    is_prospect_val: bool,
) -> float:
    """Ability anchor for trade value — blends ceiling for pipeline and young pros."""
    if is_prospect_val:
        val = prospect_valuation_ovr(player, ovr_display=ovr, pot_display=pot)
        upside = max(0.0, pot - ovr)
        if upside >= 5.0:
            # Younger = more of the ceiling priced in (an 18-year-old #1 pick is bought
            # for who he becomes). Was a flat 0.50 capped at +9.
            lift = 0.64 if age <= 19 else 0.56 if age <= 21 else 0.48
            val = max(val, ovr + min(13.0, upside * lift), pot * 0.88)
        return min(val, pot * 0.95)

    upside = max(0.0, pot - ovr)
    if upside < 2.5:
        return ovr
    if age >= 27:
        return ovr
    if age == 26:
        return min(max(ovr, ovr + min(2.0, upside * 0.28)), pot * 0.94)

    if ovr < 74:
        ceiling = max(ovr, pot * 0.88)
    elif ovr < 80:
        ceiling = max(ovr, pot * 0.93)
    else:
        ceiling = max(ovr, pot * 0.96)

    if age <= 21:
        weight = min(0.62, 0.30 + upside * 0.032)
        max_lift = min(upside * 0.72, 12.0)
    elif age <= 23:
        weight = min(0.52, 0.24 + upside * 0.026)
        max_lift = min(upside * 0.60, 10.0)
    elif age <= 25:
        weight = min(0.40, 0.16 + upside * 0.020)
        max_lift = min(upside * 0.48, 7.5)
    else:
        weight = 0.22
        max_lift = min(upside * 0.35, 4.0)

    blended = ovr * (1.0 - weight) + ceiling * weight
    val = min(max(ovr, blended), ovr + max_lift, pot * 0.97)
    if age <= 23 and ovr >= 76 and upside >= 5.0:
        val = max(val, ovr + min(8.0, upside * 0.58))
    # v15: on the exponential curve every projected point is +16% value, so the
    # projection premium for an established NHL player is capped tighter.
    hard_lift = 5.0 if age <= 21 else 4.0 if age <= 23 else 2.5
    return min(val, ovr + hard_lift)


def team_analytics_savvy(team: Any) -> float:
    """How much a front office buys analytics: 1.0 forward-thinking (about 30% of clubs),
    0.45 mixed (40%), 0.0 old-school (30%). Fixed per club. Old-school clubs price on
    overall and points, which is where an analytics darling comes cheap."""
    if team is None:
        return 0.0
    v = getattr(team, "analytics_savvy", None)
    if v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
    import hashlib

    tid = str(getattr(team, "team_id", "") or getattr(team, "id", "") or getattr(team, "name", ""))
    h = int(hashlib.md5(f"savvy:{tid}".encode()).hexdigest()[:6], 16) / float(0xFFFFFF)
    v = 1.0 if h < 0.30 else 0.45 if h < 0.70 else 0.0
    try:
        setattr(team, "analytics_savvy", v)
    except Exception:
        pass
    return v


def _analytics_value_adj(
    player: Any, source_team: Any, acquiring_team: Any, age: int, context: Optional[Dict[str, Any]] = None
) -> float:
    """Rating points a pricing club adds for his underlying numbers (``_analytics_gap``).

    The pricing club is the AI side: the seller when the user buys, the buyer when the
    user sells, the buyer between two AI clubs.
    """
    gap = getattr(player, "_analytics_gap", None)
    if gap is None or age >= 31:
        return 0.0
    try:
        gap = float(gap)
    except (TypeError, ValueError):
        return 0.0
    uid = str((context or {}).get("user_team_id") or "")
    acq_id = str(getattr(acquiring_team, "team_id", "") or "")
    src_id = str(getattr(source_team, "team_id", "") or "")
    pricing = source_team if (uid and acq_id == uid) else acquiring_team
    if uid and src_id == uid:
        pricing = acquiring_team
    savvy = team_analytics_savvy(pricing)
    if savvy <= 0.0:
        return 0.0
    return savvy * max(-1.2, min(1.5, gap * 0.3))


#: League body norms (Real NHL import): skaters ~186 cm / 91 kg, goalies ~192 cm.
_BODY_H_NORM, _BODY_W_NORM, _GOALIE_H_NORM = 186.0, 91.0, 192.0
_PHYS_GAME_KEYS = ("phy_strength", "phy_checking", "phy_physicality", "phy_balance")
#: League mean / spread of those four for NHL skaters (Real NHL import: 81.4 ± 10.9).
_PHYS_RATING_NORM = 81.4


def player_body(player: Any) -> Tuple[float, float]:
    """(height_cm, weight_kg); 0 when unknown."""
    out = []
    for key in ("height_cm", "weight_kg"):
        v = getattr(player, key, None)
        if not v:
            v = getattr(getattr(player, "identity", None), key, None)
        try:
            out.append(float(v or 0))
        except (TypeError, ValueError):
            out.append(0.0)
    return out[0], out[1]


def player_physical_index(player: Any) -> float:
    """-1..+1.5: how much of a physical presence a skater is (frame + strength/checking).

    0 is a league-average body and physical game.
    """
    r = getattr(player, "ratings", None)
    vals = []
    if isinstance(r, dict):
        for k in _PHYS_GAME_KEYS:
            try:
                vals.append(float(r.get(k) or 0.0))
            except (TypeError, ValueError):
                pass
    vals = [v for v in vals if v > 0]
    phys = (sum(vals) / len(vals)) if vals else _PHYS_RATING_NORM
    h, w = player_body(player)
    hn = 0.0 if h <= 0 else _clamp((h - _BODY_H_NORM) / 8.0, -1.0, 1.0)
    wn = 0.0 if w <= 0 else _clamp((w - _BODY_W_NORM) / 10.0, -1.0, 1.0)
    pn = _clamp((phys - _PHYS_RATING_NORM) / 11.0, -1.0, 1.5)
    return float(_clamp(0.55 * pn + 0.25 * wn + 0.20 * hn, -1.0, 1.5))


def _is_goalie(player: Any) -> bool:
    pos = getattr(getattr(player, "identity", None), "position", None) or getattr(player, "position", None)
    pos = getattr(pos, "value", pos)
    return str(pos or "").upper().startswith("G")


_TEAM_PHYS_CACHE: Dict[Tuple[Any, ...], float] = {}


def team_physical_index(team: Any) -> float:
    """Average physical presence of a club's top 18 skaters (by overall), -1..1.5."""
    if team is None:
        return 0.0
    roster = [p for p in list(getattr(team, "roster", None) or []) if not _is_goalie(p)]
    if not roster:
        return 0.0
    ck = (id(team), tuple(id(p) for p in roster))
    hit = _TEAM_PHYS_CACHE.get(ck)
    if hit is not None:
        return hit

    def _o(p: Any) -> float:
        try:
            v = p.ovr() if callable(getattr(p, "ovr", None)) else float(getattr(p, "ovr", 0) or 0)
            return float(v)
        except Exception:
            return 0.0

    top = sorted(roster, key=_o, reverse=True)[:18]
    val = sum(player_physical_index(p) for p in top) / float(len(top))
    if len(_TEAM_PHYS_CACHE) > 256:
        _TEAM_PHYS_CACHE.clear()
    _TEAM_PHYS_CACHE[ck] = val
    return val


def _size_value_adj(
    player: Any, source_team: Any, acquiring_team: Any, context: Optional[Dict[str, Any]] = None
) -> float:
    """Rating points the pricing club adds for size and toughness.

    Old-school front offices pay for a big, heavy, hard-checking player; analytics clubs
    price the results, not the frame. Every club pays for a tall goalie.
    """
    h, _w = player_body(player)
    if _is_goalie(player):
        if h <= 0:
            return 0.0
        return _clamp((h - _GOALIE_H_NORM) / 6.0, -1.0, 1.0) * 0.6
    uid = str((context or {}).get("user_team_id") or "")
    acq_id = str(getattr(acquiring_team, "team_id", "") or "")
    src_id = str(getattr(source_team, "team_id", "") or "")
    pricing = source_team if (uid and acq_id == uid) else acquiring_team
    if uid and src_id == uid:
        pricing = acquiring_team
    old_school = 1.0 - team_analytics_savvy(pricing)
    if old_school <= 0.0:
        return 0.0
    idx = player_physical_index(player)
    # A club that is soft up front pays more for toughness.
    soft = 0.0
    try:
        soft = min(0.4, max(0.0, -team_physical_index(pricing) - 0.10) * 1.2)
    except Exception:
        soft = 0.0
    # Up to ~+1 rating point for a Zadorov-type to an old-school club (~+40-60% value),
    # ~-0.6 for a small, light skater. Analytics clubs price neither.
    return old_school * _clamp(idx, -1.0, 1.3) * (0.6 + soft) if idx > 0 else old_school * idx * 0.6


def _talent_base(ovr: float) -> float:
    """
    Steep ability curve (v20). Above the first line, each overall point multiplies
    value. A star is not a sum of good players, and a superstar is not a sum of stars.

    Anchors (prime age, fair contract, before context):
      70 fourth line ~8 · 75 bottom-six ~24 · 80 top-six ~40
      83 first line / top pair ~77 · 86 star ~150 · 88 elite ~284
      90 superstar ~539 · 92 MVP ~1022 · 94 generational ~1620 · 97 ~2470
    """
    o = float(ovr or 0.0)
    if o <= 0:
        return 3.0
    if o < 70.0:
        anchor = 3.0 + max(0.0, o - 60.0) * 0.4
    elif o < 80.0:
        anchor = 8.0 + (o - 70.0) * 3.2
    elif o < 86.0:
        anchor = 40.0 * math.exp(0.22 * (o - 80.0))
    else:
        base86 = 40.0 * math.exp(0.22 * 6.0)
        # Past the MVP line the climb eases: a 97 used to cost five 96s, a deal no club could build.
        anchor = base86 * math.exp(0.32 * (min(o, 93.0) - 86.0) + 0.14 * max(0.0, o - 93.0))
    return max(3.0, float(anchor))


def _expected_cap_m(ovr: float) -> float:
    """Fair-market AAV expectation (millions) for contract surplus/deficit math.

    Mirrors the rating baseline of the franchise FA market
    (backend contract_economy.compute_market_value) so a contract the league
    itself would sign is not priced as a cap dump. Production / age multipliers
    are left out — age and term risk are handled by the trade-value mods.
    """
    o = float(ovr or 0.0)
    if o < 70.0:
        out = LEAGUE_MINIMUM_AAV_M + max(0.0, o - 55.0) * 0.035
    elif o < 78.0:
        out = 1.15 + (o - 70.0) * 0.18
        if o < 75.0:
            out = min(out, LEAGUE_MINIMUM_AAV_M + 0.85 + max(0.0, o - 65.0) * 0.10)
    else:
        # Real market (v15.1): 80 ~$3.6M · 84 ~$5.6M · 86 ~$7.2M · 88 ~$8.9M · 90 ~$10.5M ·
        # 93 ~$13M. The lower curve called fairly-paid regulars "overpaid".
        out = LEAGUE_MINIMUM_AAV_M + (o - 58.0) * 0.13 + max(0.0, o - 82.0) * 0.70
    return _clamp(out, LEAGUE_MINIMUM_AAV_M, 16.0)


def reduced_trade_value_fallback(player: Any, *, reason: str = "") -> float:
    """Deterministic safe fallback: scaled talent base, capped well below star territory."""
    ovr = _player_ovr(player)
    try:
        base = float(_talent_base(ovr))
    except Exception:
        base = max(TRADE_VALUE_FALLBACK_FLOOR, min(35.0, float(ovr or 0.0) * 0.4))
    total = _clamp(
        base * TRADE_VALUE_FALLBACK_SCALE,
        TRADE_VALUE_FALLBACK_FLOOR,
        TRADE_VALUE_FALLBACK_CEIL,
    )
    logger.warning(
        "trade_value fallback used (total=%.2f ovr=%.1f reason=%s)",
        total,
        ovr,
        reason or "unknown",
    )
    return float(total)


def _player_age(player: Any) -> int:
    ident = getattr(player, "identity", None)
    if ident is not None:
        return _safe_int(getattr(ident, "age", 0), 25)
    return _safe_int(getattr(player, "age", 25), 25)


def _player_pos(player: Any) -> str:
    ident = getattr(player, "identity", None)
    pos = getattr(ident, "position", None) if ident else getattr(player, "position", "")
    s = str(getattr(pos, "value", pos) or "").upper()
    if s in ("LW", "RW", "W", "F"):
        return "W"
    if s in ("C",):
        return "C"
    if s in ("D", "LD", "RD"):
        return "D"
    if s in ("G",):
        return "G"
    return s or "F"


def _team_window(team: Any) -> str:
    for key in ("gm_window", "window"):
        w = str(getattr(team, key, "") or "").lower()
        if w in ("rebuild", "contender", "declining", "emerging"):
            return w
    st = str(getattr(team, "status", "") or "").lower()
    arch = str(getattr(team, "archetype", "") or "").lower()
    blob = st + " " + arch
    if "rebuild" in blob or "tank" in blob:
        return "rebuild"
    if "contend" in blob or "win" in blob:
        return "contender"
    if "declin" in blob:
        return "declining"
    return "emerging"


def _team_cap_pressure(team: Any) -> str:
    return str(getattr(team, "cap_pressure_tier", getattr(team, "cap_pressure", "moderate")) or "moderate").lower()


def _contract_field(player: Any, *keys: str, default: Any = None) -> Any:
    """Read a contract field from dict or object contracts (real-NHL uses dicts)."""
    c = getattr(player, "contract", None)
    for obj in (c, player):
        if obj is None:
            continue
        for key in keys:
            if isinstance(obj, dict):
                if key in obj and obj.get(key) is not None:
                    return obj.get(key)
            else:
                if hasattr(obj, key):
                    val = getattr(obj, key, None)
                    if val is not None:
                        return val
    return default


def _contract_years(player: Any) -> int:
    for key in ("years_remaining", "term_remaining", "remaining_years", "term", "years"):
        v = _safe_int(_contract_field(player, key, default=0), 0)
        if v > 0:
            return v
    # Derive from expiry_year when remaining term was lost on a dict contract.
    expiry_year = _safe_int(_contract_field(player, "expiry_year", default=0), 0)
    if expiry_year > 0:
        # Franchise season is usually stamped on the contract effective year.
        eff = _safe_int(
            _contract_field(player, "effective_season", "season_year", default=0),
            0,
        )
        if eff > 0:
            return max(0, expiry_year - eff)
    return 0


def _expiry_status(player: Any) -> str:
    for key in ("expiry_status", "ufa_rfa_status", "rights_status", "rights"):
        val = str(_contract_field(player, key, default="") or "").strip().upper()
        if val in ("UFA", "RFA"):
            # Same rule the summer uses (contract_economy.resolved_rights_status). The cap sheet
            # stamps every row UFA, so a 20-year-old star on his last ELC year was priced as a rental.
            if _player_age(player) >= 27:
                return "UFA"
            source = str(
                _contract_field(player, "rights_source", default="") or getattr(player, "rights_source", "") or ""
            ).lower()
            if val == "UFA" and source in ("spotrac", "capwages", "user", "released"):
                return "UFA"
            return "RFA"
        if val == "ELC":
            return val
    ctype = str(_contract_field(player, "contract_type", "type", default="") or "").strip().upper()
    if ctype == "ELC":
        return "ELC"
    if _is_elc_contract(player):
        return "ELC"
    age = _player_age(player)
    return "RFA" if age < 27 else "UFA"


def _contract_type_label(player: Any) -> str:
    ctype = str(_contract_field(player, "contract_type", "type", default="") or "").strip().upper()
    return ctype


def _is_elc_contract(player: Any) -> bool:
    """True ELC only — do not treat every cheap under-25 deal as entry-level."""
    if _contract_type_label(player) == "ELC":
        return True
    c = getattr(player, "contract", None)
    if isinstance(c, dict):
        if bool(c.get("is_elc") or c.get("entry_level") or c.get("elc")):
            return True
        label = str(c.get("type") or c.get("contract_type") or "").upper()
        if label in ("ELC", "ENTRY", "ENTRY_LEVEL"):
            return True
        # Spotrac / real-NHL tags sometimes set rights without type.
        if str(c.get("source") or "").lower().startswith("real_nhl") and bool(c.get("entry_level_contract")):
            return True
    elif c is not None:
        if bool(getattr(c, "is_elc", False) or getattr(c, "entry_level", False)):
            return True
        label = str(getattr(c, "type", None) or getattr(c, "contract_type", None) or "").upper()
        if label in ("ELC", "ENTRY", "ENTRY_LEVEL"):
            return True
    # Heuristic last resort: league-min AAV + young + short remaining term only.
    cap = player_cap_hit_millions(player)
    years = _contract_years(player)
    age = _player_age(player)
    if 0 < cap <= 0.95 and age <= 24 and 0 < years <= 3:
        return True
    return False


def _injury_games_out(player: Any) -> int:
    for key in ("_world_injury_games_remaining", "injury_games_remaining", "games_out", "games_remaining"):
        val = getattr(player, key, None)
        if val is not None:
            try:
                g = int(val)
                if g > 0:
                    return g
            except (TypeError, ValueError):
                continue
    health = getattr(player, "health", None)
    if health is not None:
        val = getattr(health, "injury_games_remaining", None) or getattr(health, "games_out", None)
        if val is not None:
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                pass
    return 0


def _injury_value_mod(
    player: Any,
    *,
    pos: str,
    ovr: float,
    window: str,
    deadline_phase: float,
    need_mod: float,
) -> float:
    if not is_player_injured(player):
        return 0.0
    games = _injury_games_out(player)
    severity = min(1.0, games / 30.0) if games > 0 else 0.45
    discount = 2.0 + 7.0 * severity
    if ovr >= 82:
        discount += 1.5
    if window == "contender" and deadline_phase > 0.4 and games > 0 and games <= 14 and ovr >= 76:
        discount *= 0.55
    if need_mod >= 6.0 and pos == "G" and games <= 21:
        discount *= 0.65
    return -discount


def _season_games_remaining(league: Any, season_games: int = 84) -> int:
    snap = getattr(league, "_cpu_standings_snapshot", None) or {}
    gps = []
    for row in snap.values() if isinstance(snap, dict) else []:
        try:
            gps.append(int((row or {}).get("gp") or 0))
        except Exception:
            continue
    gp = (sum(gps) / len(gps)) if gps else 0.0
    return max(0, int(round(season_games - gp)))


def _injury_value_pct(
    player: Any, *, window: str, league: Any, years: int, deadline_phase: float,
    context: Optional[Dict[str, Any]] = None, age: int = 28,
) -> float:
    """Share of a player's trade value lost to his current injury.

    What he misses is part of THIS season, so it costs that share of this season's
    value and no more. A rental out for the year is nearly worthless; a 20-year-old
    his club controls for seven years barely moves (you could buy a hurt young star
    for a quarter of his price and wait three weeks)."""
    if not is_player_injured(player):
        return 0.0
    games = _injury_games_out(player)
    if games <= 0:
        return 0.03
    remaining = _games_left_now(league, context)
    lost = min(1.0, games / max(8.0, float(remaining))) if remaining > 0 else 0.0
    now_weight = {"contender": 0.95, "win_now": 0.95, "rebuild": 0.45}.get(str(window or "").lower(), 0.7)
    if deadline_phase > 0.5 and now_weight >= 0.7:
        now_weight = 1.0
    # Seasons the club controls him: his deal, or his restricted years if longer.
    control = max(1, int(years or 1), 27 - int(age) if age < 27 else 1)
    pct = lost * now_weight / (1.0 + 0.8 * (control - 1))
    pct += 0.08 if games >= 40 else 0.04 if games >= 15 else 0.01
    return max(0.0, min(0.95 if control == 1 else 0.6, pct))


def _games_left_now(league: Any, context: Optional[Dict[str, Any]]) -> int:
    """Games a club has left, from the calendar when we have it.

    The standings snapshot is last season's until the first games are played: in
    October it said one game was left, so a man out two weeks looked done for the year."""
    ctx = context or {}
    if ctx.get("calendar_cursor") is None:
        return _season_games_remaining(league)
    last = max(40, int(ctx.get("regular_season_last_index") or 192))
    cur = int(ctx.get("calendar_cursor") or 0)
    if cur > last:
        return 0
    first = 21  # training camp and exhibition days before opening night
    return int(round(84.0 * min(1.0, (last - cur) / float(last - first))))


def _elc_value_mod(
    player: Any,
    *,
    ovr: float,
    age: int,
    pot: float,
    cap_hit: float,
    expiry: str,
    window: str,
    cap_pressure: str,
    is_prospect_val: bool = False,
) -> float:
    if expiry != "ELC" and not _is_elc_contract(player):
        return 0.0
    mod = 0.0
    if window == "rebuild":
        if age <= 22:
            if is_prospect_val:
                mod += 1.25
            else:
                mod += 2.5 + min(2.5, max(0.0, pot - ovr) * 0.12)
        elif age <= 24:
            mod += 1.5
    elif window == "contender":
        if age <= 23 and ovr >= 72:
            mod += 2.0
        elif age <= 22:
            mod -= 1.5
    # Cap-exempt ELCs (and other sub-minimum deals) are a cap-saving acquisition.
    # A tight club should go get them instead of treating the $0.95 label as a real hit.
    exempt = cap_hit <= 0.05 or _is_elc_contract(player)
    if cap_pressure in ("cap_hell", "critical", "tight", "high", "over", "strapped") and exempt:
        mod += 4.0
    elif cap_pressure in ("cap_hell", "critical") and cap_hit <= 1.05:
        mod += 2.5
    elif cap_pressure in ("cap_hell", "critical") and cap_hit > 2.0:
        mod -= 1.0
    return mod


def _rental_market_mod(
    *,
    ovr: float,
    age: int,
    years: int,
    expiry: str,
    pos: str,
    window: str,
    deadline_phase: float,
    need_mod: float,
) -> float:
    if years > 1 or expiry != "UFA" or ovr < 74:
        return 0.0
    rental = 2.5 + max(0.0, ovr - 74.0) * 0.45
    if age >= 34:
        rental += 1.5
    elif age >= 30:
        rental += 0.8
    if window == "contender":
        rental *= 0.85 + 0.95 * max(0.0, deadline_phase)
        if deadline_phase >= 0.75:
            rental += 1.25
        if need_mod >= 5.0:
            rental += 2.0
    elif window == "rebuild":
        rental *= 0.35
    elif window == "declining":
        rental *= 0.55
    if pos == "G" and need_mod >= 6.0:
        rental += 2.5
    if deadline_phase > 0.65 and ovr >= 82:
        rental += 2.0
    return rental


def _bad_contract_score(player: Any, ovr: float, cap_hit: float, years: int, age: int) -> float:
    expected = _expected_cap_m(ovr)
    if cap_hit <= expected + 0.75:
        return 0.0
    overpay = cap_hit - expected
    ratio = cap_hit / max(0.75, expected)
    term_risk = 1.0
    if years >= 5 and age >= 30:
        term_risk = 1.25
    elif years >= 4 and age >= 32:
        term_risk = 1.35
    score = max(0.0, (overpay / max(0.5, expected)) * term_risk * max(0.0, ratio - 1.0))
    bad_type = _contract_field(player, "bad_contract_type", default=None)
    if bad_type:
        score = max(score, 0.35)
    try:
        tagged = float(
            getattr(player, "bad_contract_score", 0)
            or _contract_field(player, "bad_contract_score", default=0)
            or 0
        )
        if tagged > 0:
            score = max(score, tagged)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return min(2.0, score)


def _contract_burden(
    *,
    cap_hit: float,
    years: int,
    age: int,
    expected_cap: float,
    acquiring_window: str,
    cap_pressure: str,
) -> float:
    """Dead-money cost of an overpaid contract (<= 0), applied outside the context clamp.

    Scales with overpay dollars x remaining seasons so long albatross deals can
    push a mid-tier player below zero. `cap_hit` must already be net of retention.
    """
    # Depth contracts have almost no on-ice surplus, so the tolerance is tight.
    # A star can be a little rich and still be an asset.
    tolerance = 0.40 if expected_cap < 4.0 else max(0.75, expected_cap * 0.18)
    overpay = cap_hit - expected_cap - tolerance
    if overpay <= 0:
        return 0.0
    term = max(1, int(years or 0))
    term_risk = 1.0
    if age >= 34:
        term_risk = 1.35
    elif age >= 31 and term >= 4:
        term_risk = 1.2
    burden = overpay * term * term_risk * CONTRACT_BURDEN_PER_M_YEAR
    if acquiring_window == "rebuild" and cap_pressure not in ("cap_hell", "critical"):
        burden *= 0.85  # rebuilders with room absorb dumps for assets
    elif acquiring_window == "contender":
        burden *= 1.1
    if cap_pressure in ("cap_hell", "critical"):
        burden *= 1.25
    return -min(CONTRACT_BURDEN_MAX, burden)


def _ledger_production(player: Any, league: Any) -> Optional[Tuple[float, int]]:
    """(production score, gp) from the live season ledger — session.player_season_stats,
    mirrored onto ``league.player_season_stats``. player.season_stats is year-keyed during
    a franchise, so the flat read below never saw the current season and trade value was
    frozen on last year's real-NHL line."""
    reg = getattr(league, "player_season_stats", None) if league is not None else None
    if not isinstance(reg, dict):
        return None
    row = reg.get(str(getattr(player, "id", "") or ""))
    if not isinstance(row, dict):
        return None
    gp = _safe_int(row.get("gp"), 0)
    if gp <= 0:
        return None
    if _player_pos(player) == "G":
        ga = _safe_float(row.get("ga"), 0.0)
        sa = _safe_float(row.get("sa") or row.get("shots_against"), 0.0)
        if sa > 0:
            sv = 1.0 - ga / sa
        else:
            # Ledger tracks GA but not shots: map GAA onto the SV% scale (~0.011 SV% per goal).
            sv = 0.903 + (3.0 - ga / gp) * 0.011
        return _clamp((sv - 0.88) * 120.0, 0.0, 18.0), gp
    pts = _safe_float(row.get("pts"), _safe_float(row.get("g"), 0) + _safe_float(row.get("a"), 0))
    return _clamp((pts / gp) * 14.0, 0.0, 16.0), gp


def _ledger_gp(player: Any, league: Any) -> int:
    if league is None:
        return 0
    reg = getattr(league, "player_season_stats", None)
    if not isinstance(reg, dict):
        return 0
    row = reg.get(str(getattr(player, "id", "") or ""))
    if not isinstance(row, dict):
        return 0
    return max(0, _safe_int(row.get("gp"), 0))


def _resolve_market_ovr(player: Any, league: Any, display_ovr: float) -> Tuple[float, float, float, float]:
    """
    Returns (market_ovr, perf_ovr, reliability_w, display_ovr_used).
    Prospects with <20 NHL GP keep display OVR only (no performance blend).
    """
    from app.sim_engine.progression.development import market_ovr_from_performance

    gp = _ledger_gp(player, league)
    age = _player_age(player)
    pot = _player_potential_ovr(player, display_ovr)
    is_prospect_val = is_prospect_for_valuation(player, age=age, ovr_display=display_ovr)
    if is_prospect_val and gp < 20:
        return float(display_ovr), float(display_ovr), 0.0, float(display_ovr)
    market, perf, w = market_ovr_from_performance(player, league, display_ovr=float(display_ovr))
    if w > 0:
        # v24: judge production against what his own rating band produces this season.
        # Middle-six players score less because they play less (fewer minutes, no PP1), so
        # the raw blend docked every 72-84 regular ~2 points and lifted stars ~1.7.
        bias = _market_band_bias(league).get(int(float(display_ovr) // 2 * 2), 0.0)
        # +-3.5: above 82 each point multiplies value, so +6 turned a hot 82 into a superstar.
        delta = max(-3.5, min(3.5, float(perf) - float(display_ovr) - bias))
        market = float(display_ovr) + w * delta * _streak_trust(display_ovr)
    return float(market), float(perf), float(w), float(display_ovr)


def _streak_trust(display_ovr: float) -> float:
    """How far one season's form moves a price. Above 82 a point multiplies the price, so a
    hot half-season made an 89 worth five cold 88s and the user could sell one for three."""
    return max(0.35, min(1.0, 1.0 - (float(display_ovr) - 80.0) * 0.08))


def _market_band_bias(league: Any) -> Dict[int, float]:
    """Mean (production OVR - rating) per 2-point rating band among regulars with 10+ GP,
    cached on the league and rebuilt once per sim day."""
    if league is None:
        return {}
    # Cheap key: the day marker publish_trade_deadline_state sets (changes once a sim day).
    # Summing the ledger every call cost ~0.25 ms per valuation.
    ledger = getattr(league, "player_season_stats", None)
    key = (getattr(league, "season_year", None), getattr(league, "_season_left_frac", None),
           len(ledger) if isinstance(ledger, dict) else 0)
    cache = getattr(league, "_market_band_bias", None)
    if isinstance(cache, dict) and cache.get("key") == key:
        return cache.get("bias") or {}
    from app.sim_engine.progression.development import market_ovr_from_performance

    sums: Dict[int, List[float]] = {}
    for team in list(getattr(league, "teams", None) or []):
        for p in list(getattr(team, "roster", None) or []):
            try:
                if _player_pos(p) == "G" or _ledger_gp(p, league) < 10:
                    continue
                o = _player_ovr(p)
                _m, perf, w = market_ovr_from_performance(p, league, display_ovr=float(o))
                if w <= 0:
                    continue
                sums.setdefault(int(o // 2 * 2), []).append(float(perf) - float(o))
            except Exception:
                continue
    bias: Dict[int, float] = {}
    for band, vals in sums.items():
        if len(vals) >= 6:
            # Shrink small samples toward 0. Middle bands run 6-14 points under their rating
            # on raw production (role, not skill), so the correction has to reach that far.
            n = len(vals)
            bias[band] = max(-16.0, min(8.0, (sum(vals) / n) * (n / (n + 6.0))))
    try:
        league._market_band_bias = {"key": key, "bias": bias}
    except Exception:
        pass
    return bias


def _production_score(player: Any, league: Any = None) -> float:
    prior = _prior_production_score(player)
    cur = _ledger_production(player, league)
    if cur is None:
        return prior
    score, gp = cur
    w = gp / (gp + 20.0)  # ~50/50 at 20 GP, mostly this season by the deadline
    return score * w + prior * (1.0 - w)


def _prior_production_score(player: Any) -> float:
    st = getattr(player, "season_stats", None) or {}
    if isinstance(st, dict) and "gp" not in st and "pts" not in st and "points" not in st:
        # Year-keyed sim sync or empty — do not treat nested seasons as flat gp.
        st = {}
    if not isinstance(st, dict) or not st:
        # Prefer boxed import stats (prior NHL season) before career archive.
        imp = getattr(player, "real_nhl_import_stats", None) or {}
        if isinstance(imp, dict) and imp:
            st = {
                "gp": imp.get("gamesPlayed") or imp.get("gp"),
                "g": imp.get("goals") or imp.get("g"),
                "a": imp.get("assists") or imp.get("a"),
                "pts": imp.get("points") or imp.get("pts"),
                "sv_pct": imp.get("savePct") or imp.get("sv_pct"),
                "savePct": imp.get("savePct"),
            }
        else:
            career = getattr(player, "career_stats", None) or {}
            seasons = career.get("seasons") if isinstance(career, dict) else None
            if isinstance(seasons, list) and seasons:
                st = seasons[-1] if isinstance(seasons[-1], dict) else {}
    if isinstance(st, dict) and st:
        gp = max(1, _safe_int(st.get("gp") or st.get("gamesPlayed"), 1))
        pts = _safe_float(
            st.get("pts"),
            _safe_float(st.get("points"), _safe_float(st.get("g"), 0) + _safe_float(st.get("a"), 0)),
        )
        ppg = pts / gp
        if _player_pos(player) == "G":
            sv = _safe_float(st.get("sv_pct") or st.get("savePct"), 0.905)
            return _clamp((sv - 0.88) * 120.0, 0.0, 18.0)
        return _clamp(ppg * 14.0, 0.0, 16.0)
    return 0.0


def _clause_penalty(player: Any) -> float:
    c = getattr(player, "contract", None)
    if isinstance(c, dict):
        nmc = bool(c.get("no_move_clause") or c.get("nmc"))
        ntc = bool(c.get("no_trade_clause") or c.get("ntc"))
        mntc = _safe_int(c.get("modified_no_trade_teams") or c.get("mntc"), 0)
    else:
        clauses = getattr(c, "clauses", None) if c else None
        nmc = bool(
            getattr(clauses, "noMoveClause", False)
            if clauses
            else getattr(c, "no_move_clause", False)
            if c
            else False
        )
        ntc = bool(
            getattr(clauses, "noTradeClause", False)
            if clauses
            else getattr(c, "no_trade_clause", False)
            if c
            else False
        )
        mntc = _safe_int(
            getattr(clauses, "modifiedNoTradeTeams", 0)
            if clauses
            else getattr(c, "modified_no_trade_teams", 0)
            if c
            else 0
        )
    if nmc:
        return 6.0
    # Modified lists also set the no-trade flag. Price the list, not a full NTC.
    if mntc > 0:
        return 2.5
    if ntc:
        return 4.0
    return 0.0


def _ntc_waived_for_player(player: Any, context: Optional[Dict[str, Any]] = None) -> tuple[bool, float]:
    """Return (waived, value_penalty_pct) from package/context waive markers."""
    ctx = context or {}
    pid = str(getattr(player, "id", "") or "")
    if bool(ctx.get("ntc_waived")):
        return True, float(ctx.get("ntc_value_penalty_pct") or 0.08)
    waivers = ctx.get("ntc_waivers") or {}
    if isinstance(waivers, dict) and pid:
        entry = waivers.get(pid)
        if isinstance(entry, dict) and bool(entry.get("accepted")):
            return True, float(entry.get("value_penalty_pct") or 0.08)
        if entry is True:
            return True, 0.08
    return False, 0.0


_NEEDS_MODEL = TeamNeeds()
_NEEDS_MEMO: Dict[Tuple[Any, ...], Dict[str, float]] = {}


def _team_needs_cached(team: Any, ctx: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Team needs depend on the roster and its injuries, not on the player being priced.

    Pricing a whole league (trade desk, market passes) evaluated the same club's needs
    once per player (~2,700 times a desk build). Keyed by roster identity + calendar day.
    """
    if team is None:
        return _NEEDS_MODEL.evaluate(team, context=ctx)
    roster = getattr(team, "roster", None) or ()
    try:
        key = (
            id(team),
            int((ctx or {}).get("calendar_cursor", -1) or -1),
            tuple(id(p) for p in roster),
        )
    except Exception:
        return _NEEDS_MODEL.evaluate(team, context=ctx)
    hit = _NEEDS_MEMO.get(key)
    if hit is None:
        if len(_NEEDS_MEMO) > 128:
            _NEEDS_MEMO.clear()
        hit = _NEEDS_MODEL.evaluate(team, context=ctx)
        _NEEDS_MEMO[key] = hit
    return dict(hit)


def prospect_floor_value(age: int, ovr: float, pot: float, confidence: float = 0.5) -> float:
    """Minimum trade value of a young high-ceiling player (v14), 0 when not eligible.

    Scales strongly with potential (80 POT ~16 · 86 ~42 · 90 ~78 · 94 ~112), trimmed
    for age (less runway) and for older players still far from their ceiling.
    """
    age_i = int(age or 0)
    pot_f = float(pot or 0.0)
    if age_i <= 0 or age_i > PROSPECT_PREMIUM_MAX_AGE or pot_f < PROSPECT_PREMIUM_MIN_POT:
        return 0.0
    anchors = _PROSPECT_FLOOR_ANCHORS
    if pot_f >= anchors[-1][0]:
        base = anchors[-1][1]
    else:
        base = anchors[0][1]
        for (p0, v0), (p1, v1) in zip(anchors, anchors[1:]):
            if p0 <= pot_f <= p1:
                base = v0 + (v1 - v0) * (pot_f - p0) / (p1 - p0)
                break
    age_f = 1.0 if age_i <= 19 else 0.96 if age_i == 20 else 0.90 if age_i == 21 else 0.82 if age_i == 22 else 0.72
    if age_i >= 21 and pot_f - float(ovr or 0.0) > 12.0:
        age_f *= 0.88
    # A 22- or 23-year-old with a middling ceiling is a tweener, not a blue chip.
    if age_i >= 22 and pot_f < 84.0:
        age_f *= 0.72
    conf = max(0.0, min(1.0, float(confidence if confidence is not None else 0.5)))
    return round(base * age_f * (0.9 + 0.2 * conf), 2)


def _org_location(player: Any, source_team: Any) -> str:
    """'nhl' / 'ahl' / 'echl' / 'prospect' / '' — where the player sits in his org."""
    pid = str(getattr(player, "id", "") or "")
    if source_team is not None and pid:
        for attr, loc in (
            ("roster", "nhl"),
            ("injured_reserve", "nhl"),
            ("scratches", "nhl"),
            ("ahl_roster", "ahl"),
            ("echl_roster", "echl"),
            ("prospect_pool", "prospect"),
        ):
            for p in getattr(source_team, attr, None) or []:
                if p is player or str(getattr(p, "id", "") or "") == pid:
                    return loc
    loc = str(getattr(player, "roster_location", "") or getattr(player, "pool_context", "") or "").lower()
    if loc in ("ahl", "echl", "nhl"):
        return loc
    return ""


_ROLE_RANK_CACHE: Dict[int, Tuple[Tuple[Any, ...], Dict[str, Tuple[str, int]]]] = {}


def _team_depth_ranks(team: Any) -> Dict[str, Tuple[str, int]]:
    """{player_id: (group 'F'/'D', 1-based OVR rank in group)} for a team's NHL roster."""
    roster = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    sig = tuple((str(getattr(p, "id", "") or ""), getattr(p, "_ovr_memo", None)) for p in roster)
    key = id(team)
    hit = _ROLE_RANK_CACHE.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1]
    groups: Dict[str, List[Tuple[float, str]]] = {"F": [], "D": []}
    for p in roster:
        pos = _player_pos(p)
        grp = "D" if pos == "D" else ("F" if pos in ("C", "W", "F", "LW", "RW") else "")
        if not grp:
            continue
        try:
            groups[grp].append((_player_ovr(p), str(getattr(p, "id", "") or "")))
        except Exception:
            continue
    ranks: Dict[str, Tuple[str, int]] = {}
    for grp, rows in groups.items():
        rows.sort(key=lambda r: -r[0])
        for idx, (_, pid) in enumerate(rows, start=1):
            ranks[pid] = (grp, idx)
    if len(_ROLE_RANK_CACHE) > 256:
        _ROLE_RANK_CACHE.clear()
    _ROLE_RANK_CACHE[key] = (sig, ranks)
    return ranks


def _depth_role(player: Any, source_team: Any, org_loc: str) -> str:
    """Depth role on his current NHL club ('' when top-6 F / top-4 D / not on NHL roster)."""
    if org_loc != "nhl" or source_team is None:
        return ""
    row = _team_depth_ranks(source_team).get(str(getattr(player, "id", "") or ""))
    if row is None:
        return ""
    grp, rank = row
    if grp == "F":
        if rank <= 6:
            return ""
        return "third_line_f" if rank <= 9 else "fourth_line_f"
    if rank <= 4:
        return ""
    return "third_pair_d" if rank <= 6 else "extra_d"


def _everyday_replacement_mult(val_ovr: float) -> float:
    """Share of full price a replaceable NHLer keeps. 83+ is a real top-six piece.

    v24: 74 ~0.57 · 77 ~0.67 · 80 ~0.80 · 82 ~0.93. The old curve (0.42 at 74, 0.58 at 80)
    stacked with depth roles and a hard cap, so most regulars were worth less than a
    7th-round pick and CPU clubs moved real players for nothing.
    """
    o = float(val_ovr)
    if o >= 83.0:
        return 1.0
    if o >= 80.0:
        mult = 0.80 + (o - 80.0) * 0.066
    elif o >= 76.0:
        mult = 0.62 + (o - 76.0) * 0.045
    else:
        mult = 0.52 + max(0.0, o - 72.0) * 0.025
    return max(0.45, min(1.0, mult))


def _replacement_contract_drag(val_ovr: float, cap_hit: float, years: int, age: int) -> float:
    """Salary cost of a replaceable player (<= 0).

    League-minimum extras stay near zero. A multi-year deal at ordinary depth
    money is a negative asset: another club will not spend a pick to take it.
    Stars (80+) are priced by the normal contract burden instead.
    """
    o = float(val_ovr or 0.0)
    if o >= 80.0 or o <= 0.0:
        return 0.0
    # v24: measured against what the FA market pays (_expected_cap_m), not a line ~30% under it.
    fair = max(0.85 + max(0.0, o - 70.0) * 0.16, _expected_cap_m(o) * 0.92)
    if age >= 32:
        fair *= 0.72
    elif age >= 29:
        fair *= 0.84
    over = float(cap_hit or 0.0) - fair
    if over <= 0.05:
        return 0.0
    term = max(1, int(years or 0))
    age_mult = 1.4 if age >= 32 else 1.18 if age >= 29 else 1.0
    return -min(55.0, over * term * 3.6 * age_mult)


def _role_contract_burden(cap_hit: float, years: int, role_aav: float) -> float:
    """Negative value when a depth player's AAV exceeds what his role is worth (<= 0)."""
    overpay = float(cap_hit) - float(role_aav) - ROLE_BURDEN_TOLERANCE_M
    if overpay <= 0:
        return 0.0
    return -min(ROLE_BURDEN_MAX, overpay * max(1, int(years or 0)) * ROLE_BURDEN_PER_M_YEAR)


def _position_value_mult(pos: str, val_ovr: float) -> float:
    """Scarcity by position: top centres and No.1 defencemen cost the most; goalies are
    notoriously volatile and the market pays far less for them than for skaters of the
    same rating (elite starters excepted)."""
    if pos == "C":
        return 1.08
    if pos == "D":
        return 1.05 if val_ovr >= 82 else 1.0
    if pos == "G":
        # The crease is the biggest single lever on team strength in this sim (see
        # trades/lineup_impact.py), so a real starter is priced like a top skater.
        # The old flat 0.55 let you buy an 85+ starter for a mid prospect. Backups and
        # fringe goalies still carry the market discount.
        if val_ovr >= 90:
            return 1.0
        if val_ovr >= 85:
            return 0.9
        if val_ovr >= 80:
            return 0.72
        return 0.55
    return 1.0


def _age_value_mult(age: int, val_ovr: float, pos: str) -> float:
    """Decline curve. Teams buy the next five years, so a 33-year-old is a short window
    no matter how good he is today. Goalies age a little more gracefully."""
    a = int(age or 0)
    # Set from two simulated leagues: skaters hold their game to about 35, a quarter of the
    # 34s are gone within a year and two thirds of the 36s. A 31 still has real seasons left;
    # a 34 has two or three. The old 0.76 at 34 let the user swap one for a 23-year-old star.
    table = {30: 0.98, 31: 0.93, 32: 0.85, 33: 0.74, 34: 0.62, 35: 0.49, 36: 0.36}
    if a < 30:
        return 1.0
    mult = table.get(a, 0.26)
    if pos == "G":
        return min(1.0, mult + 0.05)
    if val_ovr >= 88:
        mult = min(1.0, mult + 0.05)
    return mult


def _season_state(ctx: Dict[str, Any], league: Any) -> Tuple[float, bool]:
    """(share of the regular season left, summer?) from the trade context or the league marker."""
    phase = str((ctx or {}).get("franchise_phase") or getattr(league, "_franchise_phase", "") or "").lower()
    if phase in _SUMMER_PHASES:
        return 1.0, True
    if phase in ("preseason", "training_camp", "camp"):
        return 1.0, False
    try:
        cur = (ctx or {}).get("calendar_cursor")
        last = (ctx or {}).get("regular_season_last_index")
        if cur is not None and last:
            last_i = max(40, int(last))
            return max(0.0, min(1.0, (last_i - int(cur)) / float(last_i))), False
    except (TypeError, ValueError):
        pass
    left = getattr(league, "_season_left_frac", None)
    try:
        return (max(0.0, min(1.0, float(left))), False) if left is not None else (0.6, False)
    except (TypeError, ValueError):
        return 0.6, False


def _young_regular_growth(age: int, ovr: float, pot: float) -> float:
    """Regulars of 23-26 with room left. In two simulated leagues they gained about 2.4 points
    a year with 4+ points of room and about 1 without, but the price only saw today's rating:
    buying every 24-year-old 82/87 was a free win. Under 23 the prospect pricing covers it."""
    if age < 23 or age > 26 or ovr < 76.0:
        return 1.0
    room = max(0.0, float(pot) - float(ovr) - 2.0)
    return 1.0 + min(0.30, 0.06 * room) * (0.5 if age == 26 else 1.0)


def _control_mult(
    *,
    years: int,
    expiry: str,
    age: int,
    val_ovr: float,
    cap_hit: float,
    expected_cap: float,
    window: str,
    deadline_phase: float,
    season_left: float,
    summer: bool,
) -> float:
    """What the buyer actually controls. A pending UFA is worth the part of the season that
    is left (contenders pay more at the deadline, rebuilders less). Term at a fair or cheap
    price adds value; a good player well under market on a long deal is worth the most."""
    y = max(0, int(years or 0))
    exp = str(expiry or "").upper()
    if y <= 1:
        if exp == "UFA":
            if summer:
                return 1.0  # summer pending UFAs: the rights discount prices them
            m = 0.42 + 0.38 * max(0.0, min(1.0, season_left))
            if window == "contender":
                m *= 1.0 + 0.30 * max(0.0, min(1.0, deadline_phase))
            elif window == "rebuild":
                m *= 0.80
            return round(min(1.0, m), 3)
        return 0.93  # RFA / ELC: the club keeps his rights after the deal
    m = {2: 0.90, 3: 0.97}.get(y, 1.02)
    if age >= 31 and y >= 4:
        m = min(m, 0.98)  # decline and overpay are priced elsewhere; no term premium
    if val_ovr >= 78.0 and expected_cap > 0.5:
        ratio = max(-0.5, min(0.6, (expected_cap - cap_hit) / expected_cap))
        if ratio > 0:
            m *= 1.0 + ratio * min(y, 5) * 0.07
    return round(m, 3)


def _dynamic_mult(*, window: str, age: int, val_ovr: float, ovr: float, years: int, need_mod: float) -> float:
    """The buyer's situation as a share of price (the additive window/need nudges were
    noise on a star): rebuilders pay less for 30+ and more for young regulars, contenders
    pay more for prime top-six players, real positional need adds up to 8% on good players."""
    m = 1.0
    if window == "rebuild":
        if age >= 33:
            m *= 0.72  # he'll be gone before this club is good
        elif age >= 30:
            m *= 0.88
        elif age <= 24 and val_ovr >= 74:
            m *= 1.06
    elif window == "contender":
        if 24 <= age <= 32 and ovr >= 80:
            m *= 1.05
        elif age <= 22 and ovr < 78:
            m *= 0.95
    if val_ovr >= 80 and need_mod > 0:
        m *= 1.0 + min(0.08, float(need_mod) / 60.0)
    return round(m, 3)


def _term_surplus_value(
    *,
    val_ovr: float,
    age: int,
    cap_hit: float,
    expected_cap: float,
    years: int,
    expiry: str,
    is_prospect_val: bool,
) -> float:
    """Value of cost control: cap savings per season x seasons of control.

    A star on a cheap long deal is the most valuable thing in a capped league; the same
    player on an expiring deal is a rental. RFA years after the deal ends add a little
    (the club still controls him). Only good players produce meaningful surplus.
    """
    if is_prospect_val and cap_hit <= 0.05:
        return 0.0
    surplus_m = expected_cap - cap_hit
    if surplus_m <= 0.25:
        return 0.0
    yrs = max(0, int(years or 0))
    control = min(yrs, 6)
    if str(expiry).upper() in ("RFA", "ELC") and age <= 25:
        control += 1.5  # still controlled after the deal (RFA rights)
    if control <= 0:
        return 0.0
    tier = max(0.12, min(1.35, (float(val_ovr) - 74.0) / 11.0))
    value = surplus_m * min(control, 7.0) * 1.7 * tier
    return round(min(45.0, value), 2)


#: Summer phases: the season is over, so a deal ending "this year" is ending this July.
_SUMMER_PHASES = ("post_cup", "offseason", "complete")
#: Unsigned RFA: club control, but he still needs a contract (and can hold out / sheet).
RFA_RIGHTS_VALUE_MULT = 0.82
#: Expiring RFA traded in the summer before his rights kick in.
PENDING_RFA_VALUE_MULT = 0.90
#: Pending UFA traded after the season: only a negotiating window before July 1.
PENDING_UFA_VALUE_MULT = 0.35


def player_rights_status(
    player: Any,
    source_team: Any,
    league: Any = None,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """'' (under contract) / 'rfa_rights' / 'pending_rfa' / 'pending_ufa'.

    rfa_rights: on the club's off-roster RFA list, no contract.
    pending_*: summer only (season over, before July 1) and his deal ends this July,
    so the trade moves his rights, not a season of hockey.
    """
    ctx = context or {}
    pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
    for row in list(getattr(source_team, "rfa_rights", None) or []):
        if isinstance(row, dict) and str(row.get("player_id") or "") == pid and pid:
            return "rfa_rights"
    phase = str(ctx.get("franchise_phase") or getattr(league, "_franchise_phase", "") or "").lower()
    if phase not in _SUMMER_PHASES:
        return ""
    c = getattr(player, "contract", None)
    if isinstance(c, dict) and isinstance(c.get("pending_extension"), dict):
        return ""
    if getattr(player, "signed_status", "") in ("unsigned", "rights", "rights_only") and _safe_float(
        _contract_field(player, "cap_hit_m", "aav_m", default=0.0), 0.0
    ) <= 0.05:
        return ""  # unsigned draft pick: priced as a prospect already
    pending = bool(getattr(player, "pending_july1_expiry", False)) or (
        isinstance(c, dict) and bool(c.get("pending_july1_expiry"))
    )
    years = _contract_years(player)
    expiry = _safe_int(_contract_field(player, "expiry_year", default=0), 0)
    season = _safe_int(ctx.get("season_year"), 0) or _safe_int(getattr(league, "season_year", 0), 0)
    ending = pending and years <= 1
    if not ending and years <= 1 and season > 0:
        ending = expiry <= 0 or expiry <= season + 1
    if not ending:
        return ""
    status = _expiry_status(player)
    if status == "ELC":
        return "pending_rfa"
    return "pending_rfa" if status == "RFA" else "pending_ufa"


def _apply_rights_discount(
    res: Dict[str, Any],
    player: Any,
    source_team: Any,
    league: Any,
    context: Optional[Dict[str, Any]],
) -> None:
    status = player_rights_status(player, source_team, league, context)
    if not status:
        return
    mult = {
        "rfa_rights": RFA_RIGHTS_VALUE_MULT,
        "pending_rfa": PENDING_RFA_VALUE_MULT,
        "pending_ufa": PENDING_UFA_VALUE_MULT,
    }[status]
    label = {
        "rfa_rights": "No contract: RFA rights only",
        "pending_rfa": "Expiring: becomes an RFA July 1",
        "pending_ufa": "Pending UFA: negotiating rights until July 1",
    }[status]
    res["rights_status"] = status
    res["rights_mult"] = mult
    res["no_contract"] = status == "rfa_rights"
    tot = float(res.get("total") or 0.0)
    if tot > 0:
        res["total"] = round(tot * mult, 3)
        try:
            res["value_tier"] = player_value_tier(float(res["total"]))
            res["tier"] = res["value_tier"]
        except Exception:
            pass
        pct = int(round((1.0 - mult) * 100))
        res["explain"] = list(res.get("explain") or []) + [f"{label} (-{pct}% value)"]
    flags = list(res.get("contract_flags") or [])
    if label not in flags:
        flags.insert(0, label)
    res["contract_flags"] = flags


def evaluate_player_asset_value(
    player: Any,
    source_team: Any,
    acquiring_team: Any,
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
    retained_pct: float = 0.0,
) -> Dict[str, Any]:
    try:
        # House-rule negative asset (Brady Tkachuk chaos) — keep import soft.
        if bool(getattr(player, "brady_tkachuk_chaos", False)) or bool(
            getattr(player, "locker_room_cancer", False)
        ):
            try:
                nhl_id = int(getattr(player, "nhl_player_id", 0) or 0)
            except Exception:
                nhl_id = 0
            name = str(getattr(getattr(player, "identity", None), "name", "") or "").lower()
            if nhl_id == 8480801 or ("brady" in name and "tkachuk" in name) or bool(
                getattr(player, "brady_tkachuk_chaos", False)
            ):
                return {
                    "total": -42.0,
                    "base": -42.0,
                    "context_mod": 0.0,
                    "tier": "negative",
                    "brady_tkachuk_chaos": True,
                    "risk_flags": [
                        "Locker-room CANCER",
                        "Active substance / rehab storyline",
                        "Negative asset — clubs pay to move him",
                    ],
                    "contract_flags": ["Toxic asset"],
                    "explain": [
                        "House rule: Brady Tkachuk is a negative trade asset",
                        "CANCER tag depresses every offer sheet",
                    ],
                    "retained_pct_supported": True,
                }
        res = _evaluate_player_asset_value_impl(
            player,
            source_team,
            acquiring_team,
            league,
            context=context,
            retained_pct=retained_pct,
        )
        # Team identity: CPU clubs pay a little more for players who fit how they
        # play (a run-and-gun club chases speed and finishing; a heavy club chases
        # size and bite) and a little less for poor fits. User club unaffected.
        try:
            ident = getattr(acquiring_team, "team_identity", None) if acquiring_team is not None else None
            if isinstance(ident, dict) and not ident.get("is_user") and isinstance(res, dict):
                from app.sim_engine.systems.team_identity import fit_reason, player_identity_fit

                fit = player_identity_fit(ident, player)
                tot = float(res.get("total") or 0.0)
                if tot > 0:
                    mult = 1.0 + 0.14 * (fit - 0.5)
                    res["total"] = round(tot * mult, 3)
                    res["identity_fit"] = round(fit, 3)
                    note = fit_reason(ident, player, fit)
                    if note:
                        res["explain"] = list(res.get("explain") or []) + [note]
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        # Rights, not a signed season: RFA rights a little less, a summer pending UFA
        # far less (he walks July 1 unless the new club signs him).
        try:
            if isinstance(res, dict):
                _apply_rights_discount(res, player, source_team, league, context)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return res
    except Exception as exc:
        pid = str(getattr(player, "id", None) or getattr(player, "player_id", "") or "")
        logger.exception(
            "evaluate_player_asset_value failed for player_id=%s: %s",
            pid,
            exc,
        )
        fb = reduced_trade_value_fallback(player, reason=f"{type(exc).__name__}:{exc}")
        return {
            "total": fb,
            "base": fb,
            "context_mod": 0.0,
            "tier": player_value_tier(fb),
            "fallback": True,
            "fallback_reason": str(exc),
            "retained_pct_supported": True,
        }


def _evaluate_player_asset_value_impl(
    player: Any,
    source_team: Any,
    acquiring_team: Any,
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
    retained_pct: float = 0.0,
) -> Dict[str, Any]:
    ctx = context or {}
    ovr = _player_ovr(player)
    age = _player_age(player)
    pos = _player_pos(player)
    market_ovr, perf_ovr, perf_w, _ = _resolve_market_ovr(player, league, ovr)
    if market_ovr > ovr:
        # Scoring above his rating: a careful buyer believes less of a lucky or contract-year season.
        from app.sim_engine.progression.career_year import club_worth

        market_ovr = ovr + (market_ovr - ovr) * _clamp(1.0 + 4.0 * (club_worth(acquiring_team, player) - 1.0), 0.0, 1.4)
    full_cap_hit = player_cap_hit_millions(player)
    retained_frac = _clamp(float(retained_pct or 0.0), 0.0, 50.0) / 100.0
    # Acquiring club only carries the non-retained share — price the contract on that.
    cap_hit = full_cap_hit * (1.0 - retained_frac)
    years = _contract_years(player)
    expiry = _expiry_status(player)
    pot = _player_potential_ovr(player, ovr)
    is_prospect_val = is_prospect_for_valuation(player, age=age, ovr_display=ovr)
    val_ovr = _trade_valuation_ovr(
        player,
        ovr=market_ovr,
        pot=pot,
        age=age,
        is_prospect_val=is_prospect_val,
    )
    # Season over and his deal ends this July: nobody takes on the contract, only his rights.
    contract_over = bool(player_rights_status(player, source_team, league, context))
    # Analytics-forward front offices pay for underlying numbers; old-school ones don't.
    _an_adj = _analytics_value_adj(player, source_team, acquiring_team, age, context)
    if _an_adj:
        _an_adj *= _streak_trust(ovr)
        val_ovr = float(val_ovr) + _an_adj
    # Old-school clubs pay for size and sandpaper; everyone pays for a tall goalie.
    try:
        _sz_adj = _size_value_adj(player, source_team, acquiring_team, context)
    except Exception:
        _sz_adj = 0.0
    if _sz_adj:
        val_ovr = float(val_ovr) + _sz_adj
    contract_ref = val_ovr
    talent_fit = min(1.0, max(0.35, val_ovr / 84.0))

    base_core = round(_talent_base(val_ovr), 2)

    age_mod = 0.0
    if age <= 22:
        age_mod = 3.0 if val_ovr >= 76 else 1.5 if val_ovr >= 70 else 0.5
    elif age <= 26:
        age_mod = 2.0 if val_ovr >= 74 else 0.5
        if age >= 25 and val_ovr < 88 and pot <= ovr + 3.0:
            age_mod -= 1.25
    elif age <= 30:
        age_mod = 1.0
    elif age <= 33:
        # Elite stars still in their window; do not dump them solely for age 31–33.
        age_mod = 0.0 if val_ovr >= 88 else (-0.5 if val_ovr >= 84 else -1.25)
    else:
        age_mod = -3.5 - (age - 34) * 0.8
        if val_ovr >= 90:
            age_mod = max(age_mod, -3.5)
        elif val_ovr >= 86:
            age_mod = max(age_mod, -5.5)

    upside = max(0.0, pot - ovr)
    residual_upside = max(0.0, pot - val_ovr)
    prospect_upside = _prospect_upside_score(player, ovr, age, pot)
    if is_prospect_val:
        # Ceiling is already in base_core — keep only a small scout-tier nudge.
        prospect_upside *= 0.35
        potential_mod = _clamp(prospect_upside, 0.0, 4.0) if age <= 25 else 0.0
    elif age <= 25:
        potential_mod = _clamp(residual_upside * 0.12, 0.0, 4.0) + prospect_upside * 0.65
        if val_ovr < 76:
            potential_mod = min(potential_mod, 2.0 + prospect_upside * 0.75)
        # Soft cap: residual upside nudges only — talent anchor carries most of the ceiling.
        potential_mod = min(potential_mod, 8.0 if val_ovr >= 78 else 6.5)
    else:
        potential_mod = _clamp(residual_upside * 0.06, 0.0, 2.0)

    production_mod = min(_production_score(player, league), 2.5) * talent_fit
    # Young high-upside assets are priced on projection until production proves otherwise.
    proving = perf_ovr > ovr + 0.4
    if not proving:
        if age <= 23 and upside >= 6.0:
            production_mod *= 0.50
        elif age <= 25 and upside >= 4.0:
            production_mod *= 0.68
    elif age >= 28 and ovr >= 78 and abs(market_ovr - ovr) < 0.5:
        production_mod = min(production_mod, 2.0)

    pos_mod = 0.0
    if pos == "C":
        pos_mod = 1.5
    elif pos == "D":
        pos_mod = 1.2
    elif pos == "G":
        pos_mod = 1.0

    expected_cap = _expected_cap_m(contract_ref)
    # Mild overpay only — overpay beyond the market tolerance is priced by
    # _contract_burden outside the context clamp. Positive surplus is priced per
    # remaining season below (term_surplus), outside the clamp.
    overpay_tolerance = max(0.75, expected_cap * 0.20)
    contract_mod = _clamp((expected_cap - cap_hit) * 1.4, -overpay_tolerance * 1.4, 0.0)
    term_surplus = _term_surplus_value(
        val_ovr=contract_ref, age=age, cap_hit=cap_hit, expected_cap=expected_cap,
        years=years, expiry=expiry, is_prospect_val=is_prospect_val,
    )
    if is_prospect_val and cap_hit <= 0.05:
        contract_mod = min(contract_mod, 1.25)
    if contract_over:
        contract_mod = max(0.0, contract_mod)
    # Cheap replacement / depth AAV is not franchise surplus — clamp positive
    # surplus for sub-star talent so league-min deals cannot mint premium assets.
    if contract_ref < 76 and contract_mod > 0:
        contract_mod = min(contract_mod, 1.5 if contract_ref >= 72 else 0.75)
    elif contract_ref < 80 and contract_mod > 0:
        contract_mod = min(contract_mod, 3.0)
    elif contract_ref < 85 and contract_mod > 0:
        contract_mod = min(contract_mod, 4.0)
    elif contract_ref < 88 and contract_mod > 0:
        contract_mod = min(contract_mod, 4.75)
    elif contract_ref < 91 and contract_mod > 0:
        contract_mod = min(contract_mod, 5.5)
    if contract_mod > 0 and age >= 30:
        contract_mod *= max(0.45, 1.0 - (age - 29) * 0.08)
    if years <= 1 and expiry == "UFA" and not is_prospect_val:
        # Elite rentals retain meaningful value; fringe UFAs take the full discount.
        if ovr >= 88:
            contract_mod -= 1.0
        elif ovr >= 82:
            contract_mod -= 2.0
        else:
            contract_mod -= 3.0

    needs = _team_needs_cached(acquiring_team, ctx)
    # Needs can nudge price but must not flatten OVR gaps (roster-spot dumps vs stars).
    need_scale = 3.2 if val_ovr >= 84 else 4.2 if val_ovr >= 78 else 5.0
    need_mod = 0.0
    if pos in ("C", "W"):
        need_mod = max(needs.get("top_line_forward", 0.0), needs.get("depth_forward", 0.0)) * need_scale * talent_fit
    elif pos == "D":
        need_mod = needs.get("top_4_defense", 0.0) * need_scale * talent_fit
    elif pos == "G":
        need_mod = needs.get("goalie", 0.0) * (need_scale + 0.8) * talent_fit
    # Bound need so positional desperation cannot turn fringe players into stars.
    if val_ovr < 76:
        need_mod = _clamp(need_mod, 0.0, 3.0)
    elif val_ovr < 82:
        need_mod = _clamp(need_mod, 0.0, 5.0)
    else:
        need_mod = _clamp(need_mod, 0.0, 4.5)

    window = _team_window(acquiring_team)
    cap_pressure = _team_cap_pressure(acquiring_team)
    deadline_phase = _safe_float(ctx.get("deadline_phase"), 0.0)

    elc_mod = _elc_value_mod(
        player,
        ovr=ovr,
        age=age,
        pot=pot,
        cap_hit=cap_hit,
        expiry=expiry,
        window=window,
        cap_pressure=cap_pressure,
        is_prospect_val=is_prospect_val,
    )

    cap_dump_mod = _contract_burden(
        cap_hit=cap_hit,
        years=years,
        age=age,
        expected_cap=expected_cap,
        acquiring_window=window,
        cap_pressure=cap_pressure,
    )

    injury_mod = _injury_value_mod(
        player,
        pos=pos,
        ovr=ovr,
        window=window,
        deadline_phase=deadline_phase,
        need_mod=need_mod,
    )
    # Real injury cost is applied proportionally below (the flat mod was clamped to
    # a few points); keep only a token amount inside the context stack.
    injury_pct = _injury_value_pct(
        player, window=window, league=league, years=years, deadline_phase=deadline_phase, context=ctx, age=age,
    )
    if injury_pct > 0:
        injury_mod = max(injury_mod, -1.0)

    rental_mod = _rental_market_mod(
        ovr=ovr,
        age=age,
        years=years,
        expiry=expiry,
        pos=pos,
        window=window,
        deadline_phase=deadline_phase,
        need_mod=need_mod,
    )

    window_mod = 0.0
    if window == "rebuild":
        if age <= 23 and val_ovr >= 74:
            window_mod = 4.0
        elif age <= 23:
            window_mod = 2.0 + prospect_upside * 0.35
        elif age <= 26 and cap_hit <= expected_cap:
            window_mod = 2.0
        elif age >= 30:
            window_mod = -5.0
        else:
            window_mod = -1.5
    elif window == "contender":
        if 24 <= age <= 32 and ovr >= 80 and not is_prospect_val:
            window_mod = 3.5
        elif age <= 22 and (ovr < 78 or is_prospect_val):
            window_mod = -2.5
        elif age >= 33 and cap_hit > expected_cap:
            window_mod -= 4.0

    market_mod = rental_mod
    if not is_prospect_val and ovr >= 88:
        market_mod += 2.0
    if contract_mod >= 4.0 and market_mod > 1.5:
        market_mod = 1.5 + (market_mod - 1.5) * 0.55

    risk_mod = -_clause_penalty(player) * 0.75
    waived, waive_pct = _ntc_waived_for_player(player, ctx)
    waive_mod = 0.0
    if waived and waive_pct > 0:
        # Slight post-waive discount: player is movable but still burned leverage.
        waive_mod = -max(2.5, min(9.0, base_core * float(waive_pct)))
        risk_mod += waive_mod
    mult = _safe_float(getattr(player, "_systemic_trade_value_mult", 1.0), 1.0)
    crisis_mult = _safe_float(getattr(player, "_crisis_trade_value_mult", 1.0), 1.0)
    distressed = _safe_float(getattr(player, "_crisis_distressed_asset", 0.0), 0.0)
    if crisis_mult != 1.0:
        risk_mod += (crisis_mult - 1.0) * 8.0
    elif mult != 1.0:
        risk_mod += (mult - 1.0) * 5.0
    if distressed > 0:
        risk_mod -= min(18.0, distressed * 0.45)

    risk_flags: List[str] = []
    contract_flags: List[str] = []
    if bool(getattr(player, "_trade_demand_active", False) or getattr(player, "trade_demand_active", False)):
        stage = int(getattr(player, "_crisis_trade_stage", 0) or 0)
        if stage >= 4 or distressed > 0:
            risk_mod -= 12.0
            risk_flags.append("Distressed asset — may require sweetener to move")
        elif stage >= 3:
            risk_mod -= 9.0
            risk_flags.append("Trade demand crisis — leverage collapsing")
        elif stage >= 2:
            risk_mod -= 6.5
            risk_flags.append("Trade demand leaking — value falling")
        else:
            risk_mod -= 6.0 if bool(getattr(player, "locker_room_disruptor", False)) else 3.5
            risk_flags.append("Active trade demand — value depressed")
    if bool(getattr(player, "locker_room_disruptor", False)):
        risk_flags.append("Locker-room disruptor")
        risk_mod -= 4.0
    if waived:
        risk_flags.append("NTC waived — slightly reduced trade value")
        contract_flags.append("NTC_WAIVED")
    if _clause_penalty(player) >= 4.0:
        risk_flags.append("NTC/NMC limits trade options")
    if age >= 33 and cap_hit > expected_cap + 1.0:
        risk_flags.append("Aging expensive profile")
    if years >= 5 and age >= 31:
        contract_flags.append("Long term on older player")
    if cap_hit > expected_cap + 2.5:
        contract_flags.append("Above-market cap hit")
    elif cap_hit < expected_cap - 1.5 and years >= 2:
        contract_flags.append("Team-friendly deal")
    if expiry == "UFA" and years <= 1:
        contract_flags.append("Pending UFA")
    if expiry == "ELC" or _is_elc_contract(player):
        contract_flags.append("ELC — cost-controlled")
    if is_player_injured(player):
        games = _injury_games_out(player)
        risk_flags.append(f"Injured ({games}g out)" if games > 0 else "Currently injured")
    bad_score = _bad_contract_score(player, ovr, cap_hit, years, age)
    if bad_score >= 0.35:
        contract_flags.append("Cap dump / negative-value contract")
    if pos == "G" and age <= 27:
        risk_flags.append("Goalie volatility")

    context_parts = (
        age_mod,
        potential_mod,
        production_mod,
        contract_mod,
        need_mod,
        window_mod,
        risk_mod,
        pos_mod,
        elc_mod,
        injury_mod,
    )
    context_raw = sum(context_parts)
    # Context can nudge but must not erase star vs depth gaps. Bonuses and
    # penalties are bounded separately so a stack of bonuses cannot silently
    # absorb an injury / risk discount (and vice versa).
    if base_core >= 75.0:
        ctx_lo, ctx_hi = -10.0, 6.0
    elif base_core >= 45.0:
        ctx_lo, ctx_hi = -12.0, 8.0
    else:
        ctx_lo, ctx_hi = -14.0, 8.0
    # Replacement-level veterans: a stack of small bonuses (age, position, need, window,
    # cheap deal) added up to +8 on a ~10 base — AHL depth priced like real assets.
    if not is_prospect_val and val_ovr < 74.0:
        ctx_hi = 2.0 if age >= 24 else 4.0
    context_mod = _clamp(sum(v for v in context_parts if v > 0), 0.0, ctx_hi) + _clamp(
        sum(v for v in context_parts if v < 0), ctx_lo, 0.0
    )
    # Deadline / rental market premium is time-limited and self-bounded — keep it
    # outside the clamp so contenders visibly pay up at the deadline.
    market_applied = _clamp(market_mod, -15.0, 15.0)

    components = {
        "talent": base_core,
        "base": base_core,
        "age": round(age_mod, 2),
        "potential": round(potential_mod, 2),
        "prospect_upside": round(prospect_upside, 2),
        "valued_on": "potential" if is_prospect_val else "overall",
        "valuation_ovr": round(val_ovr, 1),
        "display_ovr": round(ovr, 1),
        "market_ovr": round(market_ovr, 1),
        "perf_ovr": round(perf_ovr, 1),
        "production": round(production_mod, 2),
        "contract": round(contract_mod, 2),
        "team_need": round(need_mod, 2),
        "team_window": round(window_mod, 2),
        "market": round(market_mod, 2),
        "rental": round(rental_mod, 2),
        "risk": round(risk_mod, 2),
        "ntc_waive": round(waive_mod, 2),
        "position": round(pos_mod, 2),
        "elc": round(elc_mod, 2),
        "cap_dump": round(cap_dump_mod, 2),
        "injury": round(injury_mod, 2),
        "context_cap": round(context_mod - context_raw, 2),
    }
    total = base_core + context_mod + market_applied
    if injury_pct > 0 and total > 0:
        components["injury_pct"] = round(injury_pct, 3)
        total *= (1.0 - injury_pct)
    # Extra star premium / depth tax on top of the uncapped talent curve.
    # Pipeline assets skip star-premium — ceiling is already discounted in val_ovr.
    if not is_prospect_val:
        if val_ovr < 73.0:
            total -= (73.0 - val_ovr) * 1.5
        elif val_ovr < 77.0:
            total -= (77.0 - val_ovr) * 0.65
        elif val_ovr < 80.0:
            total -= (80.0 - val_ovr) * 0.30
    # Pipeline assets stay below lottery picks and proven NHL stars.
    if is_prospect_val:
        # Elite-ceiling premium: blue-chip prospects are the scarcest currency in the
        # league. Without it a 90+ potential #1 pick priced like a starting goalie.
        if pot >= 82.0:
            total += (pot - 82.0) * 7.0 * (0.75 + 0.5 * _scouting_confidence(player))
        signed = str(getattr(player, "signed_status", "") or "").lower()
        unsigned = signed in ("unsigned", "rights", "rights_only", "") and cap_hit <= 0.05
        # Cap was "never above a #1 pick" (~93); a developing elite prospect is worth more
        # than the pick that bought him, so the cap rises with his ceiling.
        prospect_cap = slot_curve_value(1) + max(0.0, pot - 84.0) * 80.0 - (2.0 if unsigned else 0.0)
        total = min(total, max(prospect_cap, 55.0))

    # --- v15: position scarcity, age curve, goalie discount, contract term -------
    pos_mult = _position_value_mult(pos, val_ovr)
    age_mult = 1.0 if is_prospect_val else _age_value_mult(age, val_ovr, pos)
    if total > 0:
        total *= pos_mult * age_mult
    # --- v24: contract control and the buyer's situation, as multipliers --------
    season_left, summer = _season_state(ctx, league)
    control_mult = 1.0 if is_prospect_val else _control_mult(
        years=years, expiry=expiry, age=age, val_ovr=contract_ref, cap_hit=cap_hit,
        expected_cap=expected_cap, window=window, deadline_phase=deadline_phase,
        season_left=season_left, summer=summer,
    )
    dyn_mult = 1.0 if is_prospect_val else _dynamic_mult(
        window=window, age=age, val_ovr=val_ovr, ovr=ovr, years=years, need_mod=need_mod,
    )
    if total > 0:
        total *= control_mult * dyn_mult
        growth = _young_regular_growth(age, ovr, pot)
        total *= growth
        components["growth_mult"] = round(growth, 3)
    components["control_mult"] = round(control_mult, 3)
    components["dynamic_mult"] = round(dyn_mult, 3)
    components["season_left"] = round(season_left, 2)
    total += term_surplus * (age_mult if total > 0 else 1.0)
    components["position_mult"] = round(pos_mult, 3)
    components["age_mult"] = round(age_mult, 3)
    if _sz_adj:
        components["size_toughness"] = round(_sz_adj, 2)
    components["term_surplus"] = round(term_surplus, 2)

    # --- v14 rebalance: org level, depth role, prospect premium ------------------
    org_loc = _org_location(player, source_team)
    total_pre_role = float(total)
    low_ceiling = pot < PROSPECT_PREMIUM_MIN_POT or pot <= ovr + 3.0
    depth_role = ""
    role_mult = 1.0
    role_burden = 0.0
    if org_loc in ("ahl", "echl") and age >= 23 and not is_prospect_val and val_ovr >= 74.0:
        # v24: an NHL-calibre player stuck on the farm (full roster) is not filler. He was
        # capped near 1 + 0.6/pt, so CPU clubs gave 78-80 OVR players away for 7th-rounders.
        depth_role = "ahl_nhl_calibre"
        role_mult = 0.85
        if total > 0:
            total *= role_mult
    elif org_loc in ("ahl", "echl") and age >= 23 and not is_prospect_val:
        if low_ceiling:
            # AHL-only veteran: a roster filler, not a trade chip.
            depth_role = "ahl_filler"
            filler_cap = AHL_FILLER_BASE + max(0.0, val_ovr - 70.0) * AHL_FILLER_PER_OVR
            if total > filler_cap:
                role_mult = filler_cap / total if total > 0 else 1.0
                total = filler_cap
        elif total > 0:
            depth_role = "ahl_projectable"
            role_mult = AHL_HIGH_CEILING_MULT
            total *= role_mult
    else:
        # v24: the role comes from his ability, not his rank on the selling club. A buyer
        # plays an 82 D in its top four even if a stacked blue line has him on the third pair.
        role = ""
        if org_loc == "nhl" and low_ceiling and age >= 23 and pos != "G":
            for _cut, _r in (DEPTH_TALENT_D if pos == "D" else DEPTH_TALENT_F):
                if val_ovr < _cut:
                    role = _r
                    break
        if role and val_ovr < DEPTH_ROLE_MAX_VAL_OVR and (low_ceiling or age >= 26):
            depth_role = role
            role_mult = DEPTH_ROLE_MULT[role]
            if total > 0:
                total *= role_mult
            role_burden = _role_contract_burden(cap_hit, years, DEPTH_ROLE_AAV_M[role])
    # League-wide: bottom-six, tweeners and everyday regulars are replaceable even
    # when a weak roster dresses them in its top six. Blue-chip kids are not in this band.
    blue_chip = bool(
        is_prospect_val
        or (age <= 21 and pot >= 84.0)
        or (age <= 23 and pot >= 88.0)
    )
    if not blue_chip and pos != "G" and val_ovr < 83.0 and total > 0:
        everyday = _everyday_replacement_mult(val_ovr)
        if age <= 23 and pot >= ovr + 7 and val_ovr < 80.0:
            everyday = min(0.85, everyday + 0.20)
        if depth_role in ("fourth_line_f", "extra_d", "ahl_filler"):
            everyday = 1.0 - (1.0 - everyday) * 0.30
        elif depth_role:
            everyday = 1.0 - (1.0 - everyday) * 0.50
        total *= everyday
        components["everyday_mult"] = round(everyday, 3)
        if not depth_role:
            depth_role = "everyday"
    # A replaceable body is a sweetener when he is cheap, and not a draft pick
    # when he is merely "fine". Young cost-controlled players keep their price.
    # v24: only true depth (under 74) is capped; it was every non-star under 80.
    if (
        total > 0
        and not blue_chip
        and val_ovr < 74.0
        and not (age <= 24 and cap_hit <= 1.25)
    ):
        if cap_hit <= 1.25 and years <= 2:
            total = min(total, 8.0)
        else:
            total = min(total, 3.0)
    role_adjust = float(total) - total_pre_role
    total_pre_floor = float(total)
    prospect_floor = prospect_floor_value(age, ovr, pot, _scouting_confidence(player))
    prospect_floor_applied = False
    if prospect_floor > 0:
        if window == "rebuild":
            prospect_floor *= 1.08
        elif window == "contender":
            prospect_floor *= 0.94
        # Real risk (injury, demand crisis, disruptor) still bites the premium.
        prospect_floor += min(0.0, risk_mod + injury_mod)
        if prospect_floor > total:
            total = prospect_floor
            prospect_floor_applied = True
    components["org_level"] = org_loc or "nhl"
    components["depth_role"] = depth_role
    components["role_mult"] = round(role_mult, 3)
    components["role_contract"] = round(role_burden, 2)
    components["prospect_floor"] = round(prospect_floor, 2)
    # Numeric drivers for the Trade Hub value panel.
    components["role_adjust"] = round(role_adjust, 2)
    components["prospect_premium"] = round(float(total) - total_pre_floor, 2) if prospect_floor_applied else 0.0

    # Hockey value floor: a near-minimum deal can be waived/buried for almost
    # nothing, so it should never cost a sweetener to move.
    hockey_floor = 0.0 if cap_hit <= LEAGUE_MINIMUM_AAV_M + 0.25 else -15.0
    total = max(hockey_floor, float(total))
    # A winning club's players are worth more. A losing club's players are worth less.
    result_pct = _team_points_pct(source_team)
    if result_pct is not None and total > 0:
        # v24: softened (was x1.14 / x0.84): a player's price shouldn't swing 30% on his club's record.
        if result_pct >= 0.575:
            total *= 1.06
        elif result_pct <= 0.425:
            total *= 0.95
    # Contract burden sits outside the context clamp so albatross deals go negative.
    # Depth players are also measured against what their ROLE is worth, and a
    # replaceable contract can wipe the small on-ice price entirely.
    replacement_drag = 0.0 if (is_prospect_val or blue_chip) else _replacement_contract_drag(
        val_ovr, cap_hit, years, age,
    )
    components["replacement_drag"] = round(replacement_drag, 2)
    if contract_over:
        cap_dump_mod = role_burden = replacement_drag = 0.0
        components["cap_dump"] = components["role_contract"] = components["replacement_drag"] = 0.0
        total = max(0.0, total)
    total = max(PLAYER_VALUE_FLOOR, total + min(cap_dump_mod, role_burden, replacement_drag))
    try:
        from app.sim_engine.progression.transcendent_gravity import TRADE_PREMIUM, is_transcendent

        if is_transcendent(player) and total > 0:
            total *= TRADE_PREMIUM
            components["transcendent"] = round(TRADE_PREMIUM, 2)
    except Exception:
        pass
    tier = player_value_tier(total)

    explain: List[str] = []
    if result_pct is not None and result_pct >= 0.575:
        explain.append("Winning season — trade value up")
    elif result_pct is not None and result_pct <= 0.425:
        explain.append("Losing season — trade value down")
    if abs(market_ovr - ovr) >= 1.5:
        explain.append(
            f"Market view: playing like a {int(round(market_ovr))} ({int(round(ovr))} OVR)"
        )
    if components.get("transcendent"):
        explain.append("Once-in-a-generation talent — the league cannot price a fair deal")
    if is_prospect_val and val_ovr >= 84:
        explain.append("Elite prospect ceiling")
    elif not is_prospect_val and ovr >= 85:
        explain.append("Elite NHL talent")
    if age <= 23 and pot > ovr + 5:
        explain.append("Strong upside relative to current rating")
    if prospect_upside >= 5:
        explain.append("Elite prospect upside")
    if term_surplus >= 8:
        explain.append(f"Cost-controlled contract (+{term_surplus:.0f} surplus over {years} yr)")
    if control_mult < 0.9 and expiry == "UFA" and years <= 1:
        explain.append(f"Rental: {int(round(season_left * 100))}% of the season left on an expiring deal (x{control_mult:.2f})")
    elif control_mult >= 1.05:
        explain.append(f"Term at a team-friendly price (x{control_mult:.2f})")
    elif years in (2, 3) and control_mult < 0.99:
        explain.append(f"{years} years of control left (x{control_mult:.2f})")
    if dyn_mult >= 1.04:
        explain.append(f"Fits the buyer's situation (x{dyn_mult:.2f})")
    elif dyn_mult <= 0.95:
        explain.append(f"Poor fit for the buyer's window (x{dyn_mult:.2f})")
    if age_mult <= 0.8:
        explain.append(f"Age {age} — decline years discount")
    if pos == "G":
        explain.append("Goalie market discount")
    if total < 0 and (cap_dump_mod < 0 or role_burden < 0 or replacement_drag < 0):
        explain.append("Contract cost outweighs on-ice value")
    elif cap_dump_mod <= -3.0 or contract_mod <= -1.5:
        explain.append("Expensive contract for current production")
    if need_mod >= 8:
        explain.append("Fills a positional need for acquiring team")
    if rental_mod >= 4.0:
        explain.append("Deadline rental premium")
    if waived and waive_mod < 0:
        explain.append("NTC waived — slightly reduced trade value")
    if elc_mod >= 2.0:
        explain.append("Cost-controlled ELC upside")
    if cap_dump_mod <= -6.0:
        explain.append("Negative-value contract — requires sweetener")
    if injury_mod <= -4.0:
        explain.append("Injury discount on trade value")
    if window == "rebuild" and age >= 30:
        explain.append("Older profile — less valuable to rebuilding team")
    if window == "rebuild" and age <= 23:
        explain.append("Youth valued by rebuilding team")
    if prospect_floor_applied:
        explain.insert(0, f"Prospect premium — {int(round(pot))} potential at age {age}")
    if depth_role == "ahl_filler":
        explain.insert(0, "AHL depth — filler value only")
    elif depth_role in DEPTH_ROLE_LABEL:
        explain.insert(0, f"{DEPTH_ROLE_LABEL[depth_role]} — depth value")
    if role_burden < 0 and role_burden <= cap_dump_mod:
        explain.append(f"Cap hit above what a {DEPTH_ROLE_LABEL.get(depth_role, 'depth').lower()} is worth")
        if "Cap dump / negative-value contract" not in contract_flags:
            contract_flags.append("Cap hit exceeds role")
    for flag in risk_flags[:2]:
        if flag not in explain:
            explain.append(flag)

    cap_impact = {
        "incoming_cap_m": round(cap_hit, 3),
        "full_cap_m": round(full_cap_hit, 3),
        "retained_pct": round(retained_frac * 100.0, 1),
        "expected_cap_m": round(expected_cap, 3),
        "years_remaining": years,
        "retained_pct_supported": True,
    }

    return {
        "asset_id": str(getattr(player, "id", "")),
        "type": "player",
        "name": player_display_name(player),
        "total": round(total, 2),
        "trade_value": round(total, 2),
        "value_tier": tier,
        "components": components,
        "breakdown": components,
        "explain": explain,
        "risk_flags": risk_flags,
        "contract_flags": contract_flags,
        "cap_impact": cap_impact,
    }


def evaluate_pick_asset_value(
    pick_row: Dict[str, Any],
    acquiring_team: Any,
    source_team: Any,
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ctx = context or {}
    year = _safe_int(pick_row.get("year"), 0)
    rnd = _safe_int(pick_row.get("round"), 7)
    # Prefer upcoming draft year so "current" capital matches Entry Draft consumption.
    if ctx.get("draft_year") is not None:
        anchor = _safe_int(ctx.get("draft_year"), year)
    elif ctx.get("season_is_calendar") or ctx.get("use_upcoming_draft_year"):
        from app.sim_engine.trades.trade_pick_registry import upcoming_draft_year

        anchor = upcoming_draft_year(_safe_int(ctx.get("season_year"), year))
    else:
        anchor = _safe_int(ctx.get("season_year"), year)

    round_base = {
        1: 58.0,
        2: 28.0,
        3: 16.0,
        4: 10.0,
        5: 7.0,
        6: 5.0,
        7: 3.5,
    }.get(rnd, 3.0)

    years_out = max(0, year - anchor)
    # Proportional (not flat -4/yr): a flat discount erased every late-round pick
    # two drafts out while barely touching a first.
    age_discount = round_base * min(0.45, years_out * 0.12)
    base = max(1.0, round_base - age_discount)

    # Once the board is set, the exact slot is known and replaces the
    # round-average base plus the standings guesswork that estimates it.
    known_slot = _known_pick_slot(pick_row, ctx) if years_out == 0 else None
    team_by_id = ctx.get("team_by_id") or {}
    orig_tid = str(pick_row.get("original_team_id") or "")
    original_team = team_by_id.get(orig_tid) if isinstance(team_by_id, dict) else None
    proj = _projected_finish_risk(original_team, team_by_id=team_by_id if isinstance(team_by_id, dict) else None)
    expected_slot: Optional[float] = None
    if known_slot is not None:
        base = slot_curve_value(known_slot)
        age_discount = 0.0
    else:
        # Price the pick where it is expected to land on the real slot curve. Team strength
        # enters ONCE, through the projected slot, weighted by how settled the standings are.
        # (It used to be applied four times — finish risk, two lottery nudges and a quality
        # penalty — which sank most 1sts to their floor, level with an average 2nd.)
        n_teams = len(team_by_id) if isinstance(team_by_id, dict) and len(team_by_id) >= 2 else 32
        mid = (n_teams + 1) / 2.0
        rank = proj.get("league_rank")
        if rank is None and proj.get("points_pct") is not None:
            rank = _clamp(n_teams - (float(proj["points_pct"]) - 0.35) * 48.0 * (n_teams / 32.0), 1, n_teams)
        gp = _safe_float(getattr(original_team, "gp", getattr(original_team, "games_played", 0)), 0.0) if original_team is not None else 0.0
        _live = getattr(original_team, "_trade_standings", None) if original_team is not None else None
        if isinstance(_live, dict) and _safe_float(_live.get("gp"), 0.0) > gp:
            gp = _safe_float(_live.get("gp"), 0.0)  # clubs carry no gp attribute; the live record does
        if years_out == 0:
            certainty = min(1.0, gp / 60.0)
        elif years_out == 1:
            certainty = 0.2
        else:
            certainty = 0.0
        # GMs know where the user's club is headed: its future picks are priced closer
        # to where it finishes now, and with a steeper time discount.
        _utid = str(ctx.get("user_team_id") or "")
        user_pick = bool(_utid) and orig_tid == _utid and years_out >= 1
        if user_pick:
            certainty = max(certainty, 0.55 if years_out == 1 else 0.40)
        # Standings rank 1 is the BEST club, which drafts LAST. (v20 used the rank as the
        # draft position, so the best club's pick projected near #1 and flat lottery
        # bonuses had to drag the order back the right way.)
        draft_pos = None if rank is None else float(n_teams + 1) - float(rank)
        if years_out == 0:
            # Standings settle fast: by ~35 games the bottom of the table is mostly set.
            certainty = _clamp(0.25 + gp / 50.0, 0.25, 0.95) if gp > 0 else 0.0
        elif years_out == 1:
            certainty = 0.35  # bad clubs tend to stay bad a year
        else:
            certainty = 0.15
        if user_pick:
            certainty = max(certainty, 0.55 if years_out == 1 else 0.40)
        if draft_pos is None:
            certainty = 0.0
        in_round = mid if draft_pos is None else certainty * draft_pos + (1.0 - certainty) * mid
        expected_slot = (rnd - 1) * n_teams + in_round
        disc_rate, disc_cap = (0.11, 0.28) if user_pick else (FUTURE_PICK_DISCOUNT_PER_YEAR, FUTURE_PICK_DISCOUNT_CAP)
        # Expected value, not value at the expected slot: the curve is steep, so a tanking
        # club's pick is priced near its slot and an unknown pick near the round's average.
        slot_val = slot_curve_value((rnd - 1) * n_teams + int(round(draft_pos))) if draft_pos is not None else 0.0
        base = (certainty * slot_val + (1.0 - certainty) * round_average_value(rnd, n_teams)) * (
            1.0 - min(disc_cap, disc_rate * years_out)
        )
        age_discount = 0.0

    # 1sts and 2nds are the picks GMs actually pay with. A mid first was landing
    # on an 86, and a mid second on an everyday 80. The top of the lottery is
    # already star money, so the first-round bump fades in as the slot gets later.
    # v21: the slot curve carries the round currency (no R1 x1.38 / R2 x1.45 bumps).

    window = _team_window(acquiring_team)
    window_mod = 0.0
    # Proportional to the pick: a flat +6 per pick (+3 for a 3rd or later) meant a
    # rebuilding club priced a 6th-round pick at almost twice its worth, so a pile of
    # late picks "paid" for a 1st. Sized to land near the old +6 on a mid first.
    if window == "rebuild":
        window_mod = base * (0.10 if rnd <= 2 else 0.08)
    elif window == "contender":
        window_mod = -base * (0.05 if rnd == 1 else 0.03)

    market_mod = 0.0
    if ctx.get("deadline_phase", 0.0) > 0.4 and window == "contender" and rnd <= 2:
        market_mod -= 0.04 * base

    # Team strength is already inside the projected slot — no separate finish-risk term.
    original_team_mod = 0.0

    points_pct = proj.get("points_pct")
    lottery_mod = 0.0
    league_rank = proj.get("league_rank")
    # A known slot is already where the original club finished: the standings nudge
    # gave #24 (from a bad club) +20 and #27 -11, so the board priced out of order.
    if False and rnd == 1 and known_slot is None:  # v21: draft order is in the projected slot
        if league_rank is not None:
            n_teams = len(team_by_id) if isinstance(team_by_id, dict) and team_by_id else 32
            if league_rank >= max(1, n_teams - 4):
                lottery_mod += 12.0
            elif league_rank >= max(1, n_teams - 10):
                lottery_mod += 6.0
            elif league_rank <= 5:
                lottery_mod -= 6.0
        if points_pct is not None:
            if points_pct < 0.42:
                lottery_mod += 8.5
            elif points_pct < 0.47:
                lottery_mod += 5.5
            elif points_pct < 0.51:
                lottery_mod += 3.0
            elif points_pct > 0.58:
                lottery_mod -= 5.5
            elif points_pct > 0.54:
                lottery_mod -= 3.0

    future_mod = 0.0
    if years_out >= 1:
        # The time discount is already in the base. Club direction nudges future picks.
        orig_window = str(proj.get("window") or "")
        if orig_window in ("rebuild", "declining"):
            future_mod += base * min(0.15, years_out * 0.06)
        elif orig_window == "contender":
            future_mod -= base * min(0.10, years_out * 0.04)

    protection = pick_row.get("protection")
    conditions = pick_row.get("conditions")
    prot_discount = _protection_discount(protection, rnd)
    # Protection costs a share of the pick (the flat numbers were sized for a ~70 first).
    risk_mod = -base * min(0.6, prot_discount / 70.0) if prot_discount else 0.0
    if conditions:
        # In this game a condition can only upgrade the pick a round (gm_powers): it adds
        # value for the receiver.
        risk_mod += base * (0.07 if rnd == 2 else 0.03)

    injury_factor = 0.0
    if original_team is not None and known_slot is None:
        roster = list(getattr(original_team, "roster", None) or [])
        injured_core = 0
        for p in roster[:12]:
            if is_player_injured(p):
                injured_core += 1
        if injured_core >= 3:
            injury_factor += min(3.0, injured_core * 0.45)
        elif injured_core >= 1 and rnd == 1:
            injury_factor += 0.8

    components = {
        "base": round(base, 2),
        "original_team_projection": round(original_team_mod, 2),
        "lottery": round(lottery_mod, 2),
        "future_risk": round(future_mod, 2),
        "team_window": round(window_mod, 2),
        "market": round(market_mod, 2),
        "risk": round(risk_mod, 2),
        "injury": round(injury_factor, 2),
    }
    # Team/market modifiers are sized for a first-round pick. Scale them to the round
    # so a strong original club trims a 3rd a little instead of zeroing it.
    if rnd >= 2 and known_slot is None:
        scale = max(0.2, min(1.0, round_base / 28.0))
        for key in ("original_team_projection", "future_risk", "team_window", "market"):
            components[key] = round(components[key] * scale, 2)
    total = max(0.5, float(sum(components.values())), 0.45 * float(components["base"]))

    # Crown-jewel spectrum: lottery/rebuild clubs' 1sts vs contender late 1sts.
    if False and rnd == 1 and known_slot is None and original_team is not None:  # folded into projected slot
        risk = float(proj.get("projected_risk_score") or 0.0)
        league_rank = proj.get("league_rank")
        n_teams = len(team_by_id) if isinstance(team_by_id, dict) and team_by_id else 32
        quality_mod = 0.0
        if risk >= 14.0 or (league_rank is not None and league_rank >= max(1, n_teams - 5)):
            quality_mod += 22.0 + min(18.0, max(0.0, risk - 10.0) * 1.1)
        elif risk >= 8.0 or (league_rank is not None and league_rank >= max(1, n_teams - 10)):
            quality_mod += 10.0 + min(8.0, max(0.0, risk - 6.0) * 0.9)
        elif risk <= -2.0 or (league_rank is not None and league_rank <= 8):
            quality_mod -= 14.0 + (min(6.0, abs(min(0.0, risk))) if risk < 0 else 0.0)
        elif risk <= 2.0 or (league_rank is not None and league_rank <= 14):
            quality_mod -= 6.0
        if str(proj.get("window") or "") == "rebuild" and quality_mod > 0:
            quality_mod += 4.0
        elif str(proj.get("window") or "") == "contender" and quality_mod < 0:
            quality_mod -= 4.0
        components["original_team_quality"] = round(quality_mod, 2)
        total = max(0.5, total + quality_mod)
    elif False and rnd == 2 and known_slot is None and original_team is not None:  # folded into projected slot
        risk = float(proj.get("projected_risk_score") or 0.0)
        quality_mod = _clamp(risk * 0.35, -4.0, 8.0)
        components["original_team_quality"] = round(quality_mod, 2)
        total = max(0.5, total + quality_mod)

    explain = [f"Round {rnd} pick in {year}"]
    if original_team is not None:
        explain.append(f"Original team risk score {proj.get('projected_risk_score')}")
    if window == "rebuild":
        explain.append("High value to rebuilding team")
    if rnd == 1 and years_out == 0:
        explain.append("Current-year first-round capital")
    if protection:
        explain.append("Protection lowers expected conveyance value")
    if conditions:
        explain.append("Conditional structure lowers certainty")

    projected_range = _pick_projected_range(proj, rnd)
    projected_slot = _pick_projected_slot(proj, rnd)
    if known_slot is not None:
        explain.insert(0, f"Pick #{known_slot} overall (slot known)")
        projected_slot = known_slot
        projected_range = f"#{known_slot}"
    pick_context = _pick_value_context(
        proj,
        years_out=years_out,
        protection=protection,
        original_team=original_team,
    )
    tier = pick_value_tier(total)

    return {
        "asset_id": str(pick_row.get("pick_id", "")),
        "type": "pick",
        "name": pick_row.get("display") or pick_row.get("pick_id"),
        "total": round(total, 2),
        "trade_value": round(total, 2),
        "value_tier": tier,
        "projected_slot": projected_slot,
        "projected_range": projected_range,
        "pick_value_context": pick_context,
        "components": components,
        "value_debug": {
            "pick_id": str(pick_row.get("pick_id", "")),
            "year": int(year or 0),
            "round": int(rnd or 0),
            "original_team_id": orig_tid,
            "current_owner_team_id": str(pick_row.get("current_owner_team_id") or ""),
            "known_overall_slot": known_slot,
            "base_round_value": round(base, 2),
            "year_discount": round(age_discount, 2),
            "projected_finish_risk": proj.get("projected_risk_score"),
            "projected_finish_rank": None,
            "lottery_probability": None,
            "points_pct": proj.get("points_pct"),
            "original_team_points_pct": proj.get("points_pct"),
            "original_team_strength_score": proj.get("core_strength"),
            "core_strength": proj.get("core_strength"),
            "core_roster_strength": proj.get("core_strength"),
            "goalie_factor": 0.0,
            "prospect_pool_factor": 0.0,
            "age_curve_factor": 0.0,
            "team_window_factor": 0.0,
            "injury_factor": round(injury_factor, 2),
            "window": proj.get("window"),
            "lottery_factor": round(lottery_mod, 2),
            "future_factor": round(future_mod, 2),
            "scarcity_premium": round(lottery_mod + max(0.0, original_team_mod), 2) if rnd == 1 else 0.0,
            "market_premium": round(market_mod, 2),
            "protection_discount": -prot_discount if prot_discount else 0.0,
            "projected_range": projected_range,
            "projected_slot": projected_slot,
            "pick_value_context": pick_context,
            "condition_upgrade_value": (5.0 if rnd == 2 else 2.0) if conditions else 0.0,
            "market_factor": round(market_mod, 2),
            "acquiring_team_window_factor": round(window_mod, 2),
            "final_value": round(total, 2),
        },
        "explain": explain,
    }


def evaluate_asset_value(
    asset: Union[PlayerTradeAsset, DraftPickTradeAsset],
    source_team: Any,
    acquiring_team: Any,
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if isinstance(asset, PlayerTradeAsset):
        src = source_team
        from app.sim_engine.trades.trade_asset import find_player_in_organization

        player, _loc, _idx = find_player_in_organization(src, asset.player_id)
        if player is None:
            player, _ = find_player_on_team_roster(src, asset.player_id)
        if player is None:
            return {
                "asset_id": asset.player_id,
                "type": "player",
                "name": asset.player_name or asset.player_id,
                "total": 0.0,
                "components": {},
                "explain": ["Player not found on source organization"],
            }
        return evaluate_player_asset_value(
            player,
            source_team,
            acquiring_team,
            league,
            context={
                **dict(context or {}),
                "ntc_waived": bool(getattr(asset, "ntc_waived", False)),
                "ntc_value_penalty_pct": 0.08 if bool(getattr(asset, "ntc_waived", False)) else 0.0,
            },
            retained_pct=asset.retained_pct,
        )

    row = get_pick_by_id(league, asset.pick_id) or {
        "pick_id": asset.pick_id,
        "year": asset.year,
        "round": asset.round,
        "original_team_id": asset.original_team_id,
    }
    # Terms written into this deal (protection / conditions) are priced too.
    if getattr(asset, "protection", None) or getattr(asset, "conditions", None):
        row = dict(row)
        if getattr(asset, "protection", None):
            row["protection"] = asset.protection
        if getattr(asset, "conditions", None):
            row["conditions"] = asset.conditions
    return evaluate_pick_asset_value(row, acquiring_team, source_team, league, context=context)


def _pos_group(pos: str) -> str:
    p = str(pos or "").upper()
    if p.startswith("G"):
        return "G"
    if p in ("D", "LD", "RD"):
        return "D"
    if p == "C":
        return "C"
    return "W"


def _seller_loss_premium(team: Any, player_id: str) -> float:
    """Extra weight a club puts on losing one of its own players (0..0.22).

    Market value is nearly identical from every club's chair, which made trades zero-sum:
    the CPU only ever took deals that were even or better for itself, so the user could
    never come out ahead and a club never felt the hole a departure leaves. A club now
    weighs (a) where the player sits on its own depth chart and (b) how big the drop is
    to the next man at his position. Contenders feel it more, rebuilders less.
    """
    roster = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    me = next((p for p in roster if str(getattr(p, "id", "")) == str(player_id)), None)
    if me is None:
        return 0.0
    grp = _pos_group(_player_pos(me))
    peers = sorted((_player_ovr(p) for p in roster if _pos_group(_player_pos(p)) == grp), reverse=True)
    my_ovr = _player_ovr(me)
    rank = sum(1 for v in peers if v > my_ovr + 1e-6)
    slots = {"G": 1, "D": 2, "C": 2, "W": 4}.get(grp, 2)
    prem = 0.0
    if rank < slots:
        prem += 0.08 if grp != "G" else 0.12
    nxt = next((v for v in peers if v < my_ovr - 1e-6), None)
    if nxt is not None and rank < slots + 1:
        prem += min(0.08, max(0.0, (my_ovr - nxt - 2.0) * 0.012))
    window = _team_window(team)
    mult = 1.35 if window == "contender" else 0.45 if window == "rebuild" else 1.0
    return max(0.0, min(0.22, prem * mult))


def _buyer_fit_premium(team: Any, player: Any) -> float:
    """Extra weight a club puts on a player who would start for it at a thin position (0..0.16).

    Mirrors _seller_loss_premium: a seller moving depth and a buyer filling a hole can both
    come out ahead, which is how real hockey trades get made.
    """
    if team is None or player is None:
        return 0.0
    roster = [p for p in (getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    grp = _pos_group(_player_pos(player))
    peers = sorted((_player_ovr(p) for p in roster if _pos_group(_player_pos(p)) == grp), reverse=True)
    slots = {"G": 1, "D": 4, "C": 2, "W": 4}.get(grp, 2)
    starters = peers[:slots]
    ovr = _player_ovr(player)
    if len(starters) < slots:
        prem = 0.10
    else:
        worst = starters[-1]
        if ovr <= worst:
            return 0.0
        prem = 0.04 + min(0.08, (ovr - worst) * 0.012)
    window = _team_window(team)
    mult = 1.3 if window == "contender" else 0.5 if window == "rebuild" else 1.0
    return max(0.0, min(0.16, prem * mult))


def evaluate_package_value(
    package: TradePackage,
    team_id: str,
    league: Any,
    team_by_id: Dict[str, Any],
    *,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    tid = str(team_id)
    incoming_vals: List[Dict[str, Any]] = []
    outgoing_vals: List[Dict[str, Any]] = []

    for asset in package.incoming_by_team.get(tid, []):
        src = team_by_id.get(asset.source_team_id if hasattr(asset, "source_team_id") else "")
        acq = team_by_id.get(tid)
        if src is None or acq is None:
            continue
        row = dict(evaluate_asset_value(asset, src, acq, league, context=context))
        if getattr(asset, "type", "") == "player":
            try:
                from app.sim_engine.trades.trade_asset import find_player_in_organization

                pl, _loc, _i = find_player_in_organization(src, str(getattr(asset, "player_id", "") or ""))
                prem = _buyer_fit_premium(acq, pl) if pl is not None else 0.0
                if pl is not None:
                    # CPU clubs pay for players who fit how they play (forecheck, coverage,
                    # breakout, attack, PP/PK) and click with their likely linemates.
                    from app.sim_engine.systems.tactics import system_fit_premium

                    sys_prem = system_fit_premium(acq, pl, int((context or {}).get("calendar_cursor") or 0))
                    if sys_prem:
                        row["system_fit_premium"] = sys_prem
                        prem += sys_prem
            except Exception:
                prem = 0.0
            m_total = float(row.get("total", 0.0) or 0.0)
            if prem != 0 and m_total > 0:
                row["market_total"] = m_total
                row["buyer_fit_premium"] = round(prem, 3)
                row["total"] = round(m_total * (1.0 + max(-0.06, prem)), 2)
        incoming_vals.append(row)

    # Outgoing: what this club gives up. Blend the market's view (value to the receiver)
    # with the club's own view (its fit, its depth chart, its needs) so a club feels the
    # loss of its own top centre or only good goalie, and a deal can help both sides.
    out_vals: List[Dict[str, Any]] = []
    src_team = team_by_id.get(tid)
    for asset in package.outgoing_by_team.get(tid, []):
        acq = team_by_id.get(asset.acquiring_team_id if hasattr(asset, "acquiring_team_id") else "")
        if src_team is None or acq is None:
            continue
        market = evaluate_asset_value(asset, src_team, acq, league, context=context)
        row = dict(market)
        if getattr(asset, "type", "") == "player":
            try:
                prem = _seller_loss_premium(src_team, str(getattr(asset, "player_id", "") or ""))
            except Exception:
                prem = 0.0
            m_total = float(market.get("total", 0.0) or 0.0)
            if prem > 0 and m_total > 0:
                row["market_total"] = m_total
                row["seller_loss_premium"] = round(prem, 3)
                row["total"] = round(m_total * (1.0 + prem), 2)
        out_vals.append(row)
    outgoing_vals = out_vals

    raw_out = sum(v.get("total", 0.0) for v in out_vals)
    raw_in = sum(v.get("total", 0.0) for v in incoming_vals)
    # Quality over quantity: both sides are summed with diminishing weights, so four
    # middling pieces no longer add up to one star (roster spots and contracts are finite).
    # Picks take no roster spot: they stack on a gentle taper instead of vanishing under
    # the headline cap (five picks used to cost a club the same as two).
    out_total = effective_package_total(
        [v.get("total", 0.0) for v in out_vals], kinds=[_row_kind(v) for v in out_vals], giving=True
    )
    in_total = effective_package_total(
        [v.get("total", 0.0) for v in incoming_vals], kinds=[_row_kind(v) for v in incoming_vals]
    )
    # Retained salary is dead cap the retaining club carries for the rest of the deal.
    # It cost nothing before: nets were identical at 0%, 25% and 50%, so a CPU club
    # would eat half of every contract it sent the user for free.
    retention_cost = 0.0
    if src_team is not None:
        for asset in package.outgoing_by_team.get(tid, []):
            pct = float(getattr(asset, "retained_pct", 0.0) or 0.0)
            if getattr(asset, "type", "") != "player" or pct <= 0:
                continue
            try:
                from app.sim_engine.trades.trade_asset import find_player_in_organization

                pl, _l, _i = find_player_in_organization(src_team, str(getattr(asset, "player_id", "") or ""))
            except Exception:
                pl = None
            if pl is None:
                continue
            dead_m_years = player_cap_hit_millions(pl) * (pct / 100.0) * max(1, _contract_years(pl))
            per = 1.3 if _team_window(src_team) == "contender" else 1.1
            retention_cost += dead_m_years * per
    if retention_cost > 0:
        out_total = round(out_total + retention_cost, 2)
    # Back-channel leverage (services.espionage): only in deals with the user's club.
    esp = (context or {}).get("espionage_mults") or {}
    esp_note = None
    if esp:
        uid = str((context or {}).get("user_team_id") or "")
        parts = {str(t) for t in (getattr(package, "participating_team_ids", None) or [])}
        if uid and uid in parts and tid != uid:
            mo = float((esp.get("out") or {}).get(tid, 1.0) or 1.0)
            mi = float((esp.get("in") or {}).get(tid, 1.0) or 1.0)
            if mo != 1.0 and out_total > 0:
                out_total = round(out_total * mo, 2)
            if mi != 1.0 and in_total > 0:
                in_total = round(in_total * mi, 2)
            if mo != 1.0 or mi != 1.0:
                esp_note = {"out_mult": mo, "in_mult": mi}
    net = in_total - out_total

    return {
        "incoming": incoming_vals,
        "outgoing": out_vals,
        "incoming_total": round(in_total, 2),
        "outgoing_total": round(out_total, 2),
        "incoming_raw_total": round(raw_in, 2),
        "outgoing_raw_total": round(raw_out, 2),
        "net": round(net, 2),
        **({"retention_cost": round(retention_cost, 2)} if retention_cost > 0 else {}),
        **({"back_channel": esp_note} if esp_note else {}),
    }


# Best piece is the deal. The next assets add a little, then stop.
# Four middle-six forwards cannot be added into one star.
CONSOLIDATION_WEIGHTS = (1.0, 0.42, 0.22, 0.12, 0.06)
CONSOLIDATION_TAIL = 0.04
# Extras may not raise a package more than 15% above its best positive piece.
# Three first-overall picks stay under a true star.
PACKAGE_HEADLINE_CAP = 1.15


# Draft picks don't use a roster spot or a contract, so extra picks are not "filler":
# each one adds real value on a gentle taper, outside the player headline cap. Five
# picks used to price the same as two (everything past the best piece was capped at
# +15%), so a club handed over a pile of picks for a depth player.
PICK_STACK_WEIGHTS = (0.90, 0.80, 0.70, 0.62, 0.55)
PICK_STACK_TAIL = 0.50


def _row_kind(row: Any) -> str:
    if not isinstance(row, dict):
        return "player"
    t = str(row.get("type") or row.get("asset_type") or "").lower()
    if t == "pick" or row.get("pick_id") is not None:
        return "pick"
    return "player"


# A club that gives up two stars has lost two stars. The bundle discount is for what comes
# back: applied to its own side, a 92 bought a 90 and a 91 from the same club.
GIVEN_UP_STAR_VALUE = 70.0
GIVEN_UP_STAR_WEIGHT = 0.85


def effective_package_total(values: List[float], kinds: Optional[List[str]] = None, *, giving: bool = False) -> float:
    """Package worth. The headline asset counts fully. Extra players are heavily
    discounted and capped together at +15% of the headline (roster spots and contracts
    are finite). Extra picks stack on PICK_STACK_WEIGHTS, uncapped. Negative contracts
    always count in full. Without ``kinds`` every piece is treated as a player."""
    vals = [float(v or 0.0) for v in values]
    ks = list(kinds or [])
    ks = [str(ks[i]) if i < len(ks) else "player" for i in range(len(vals))]
    pos = sorted(((v, k) for v, k in zip(vals, ks) if v > 0), key=lambda t: t[0], reverse=True)
    neg = sum(v for v in vals if v < 0)
    if not pos:
        return round(neg, 2)
    head = pos[0][0]
    player_extra = 0.0
    pick_extra = 0.0
    n_pl = n_pk = 0
    for v, k in pos[1:]:
        if k == "pick":
            w = PICK_STACK_WEIGHTS[n_pk] if n_pk < len(PICK_STACK_WEIGHTS) else PICK_STACK_TAIL
            pick_extra += v * w
            n_pk += 1
        elif giving and v >= GIVEN_UP_STAR_VALUE:
            pick_extra += v * GIVEN_UP_STAR_WEIGHT
        else:
            n_pl += 1
            w = CONSOLIDATION_WEIGHTS[n_pl] if n_pl < len(CONSOLIDATION_WEIGHTS) else CONSOLIDATION_TAIL
            player_extra += v * w
    player_extra = min(player_extra, head * (PACKAGE_HEADLINE_CAP - 1.0))
    return round(head + player_extra + pick_extra + neg, 2)


def fairness_size_scale(value_breakdown: Optional[Dict[str, Any]]) -> float:
    """Fairness bands are absolute points. Scale them with the deal so a fair
    star-for-star swap still clears, while a pile of lesser assets does not."""
    size = 0.0
    for row in (value_breakdown or {}).values():
        if isinstance(row, dict):
            size = max(
                size,
                float(row.get("incoming_total") or 0.0),
                float(row.get("outgoing_total") or 0.0),
            )
    return max(1.0, size / 90.0)


def pick_value_hint(row: Dict[str, Any], league: Any, team: Any, context: Optional[Dict[str, Any]] = None) -> float:
    ctx = context or {}
    orig_tid = str(row.get("original_team_id") or getattr(team, "team_id", getattr(team, "id", "")) or "")
    team_by_id = ctx.get("team_by_id") or {}
    orig_team = team_by_id.get(orig_tid) if isinstance(team_by_id, dict) else None
    eval_team = orig_team or team
    val = evaluate_pick_asset_value(row, eval_team, eval_team, league, context=ctx)
    return float(val.get("total", 0.0))
