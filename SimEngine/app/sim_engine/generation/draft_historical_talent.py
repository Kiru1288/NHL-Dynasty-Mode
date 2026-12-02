"""Draft-class overall and potential, shaped to historical NHL outcomes.

The two curves are the real draft, not a straight line:

- Chance of 1+ NHL game falls hard early, then flattens (88.8% in round 1,
  68% in round 2, down to 25.4% in round 7).
- Chance of a 500-game career falls off a cliff after the top of round 1
  (25% in round 1, 6.8% in round 2, then a thin 1–3% tail).

A prospect's overall is his draft-day ability. His potential is the ceiling
development actually aims at. Realization usually finishes within about 7
points of that ceiling and sometimes busts by 9–14, so the mix of ceilings
in each round is what produces the hit rates — not one rating subtracted
from everybody.

Class strength and depth bend the same curves. A strong class lifts the top
more than the tail, because the curve is steep there. A deep class fattens
rounds 4–7 without turning the whole draft into stars.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

# Bars on the 0–99 scale. 72 is a call-up / short look. 80 is a player who
# can stay above replacement long enough to reach 500 games.
NHL_GAME_BAR = 72.0
CAREER_BAR = 80.0

# Round averages the curves were fit to (1963–2024 games; 2005–2022 careers).
HISTORICAL_NHL_BY_ROUND: Tuple[float, ...] = (0.888, 0.680, 0.525, 0.417, 0.334, 0.306, 0.254)
HISTORICAL_CAREER_BY_ROUND: Tuple[float, ...] = (0.250, 0.068, 0.035, 0.031, 0.020, 0.020, 0.014)

PICKS_PER_ROUND = 32
DRAFT_PICKS = PICKS_PER_ROUND * 7

# (career multiplier, nhl-game multiplier). Weighted by the class-strength
# roll (0.55 / 0.35 / 0.10) these sit on 1.0, so the long-run draft matches
# the table and a single class still has a personality.
STRENGTH_SCALE: Dict[str, Tuple[float, float]] = {
    "average": (0.94, 0.97),
    "strong": (1.08, 1.03),
    "elite": (1.24, 1.08),
}
# Rounds 4–7 only. A deep draft is a fatter tail, not a better first round.
DEPTH_LATE_SCALE: Dict[str, Tuple[float, float]] = {
    "average": (0.78, 0.93),
    "strong": (1.25, 1.08),
    "elite": (1.55, 1.14),
}


@dataclass
class DraftTalentProfile:
    slot: int
    overall: float
    potential: int
    kind: str
    tier: str


def p_short_leq(short: float) -> float:
    """P(realization finishes at most ``short`` points under potential).

    Mirrors ``roll_prospect_realization``: 37% miss by 0–2, 51% by 3–7,
    12% by 9–14.
    """
    s = float(short)
    if s < 0.0:
        return 0.0
    if s <= 2.0:
        return 0.37 * (s / 2.0)
    if s < 3.0:
        return 0.37
    if s <= 7.0:
        return 0.37 + 0.51 * ((s - 3.0) / 4.0)
    if s < 9.0:
        return 0.88
    if s <= 14.0:
        return 0.88 + 0.12 * ((s - 9.0) / 5.0)
    return 1.0


def p_reach(potential: float, bar: float) -> float:
    """Chance the realized peak clears ``bar``, given a gap wide enough to bust."""
    return p_short_leq(float(potential) - float(bar))


def target_career_rate(pick: int) -> float:
    """500-game rate at this pick. Steep through the lottery, then a long tail."""
    x = max(0.0, float(pick) - 1.0)
    raw = 0.006 + 0.75 / (1.0 + (x / 5.0) ** 1.2) + 0.02 * math.exp(-x / 80.0)
    return max(0.004, min(0.78, raw))


def target_nhl_rate(pick: int) -> float:
    """1+ NHL game rate. Steep early, then flattens through the late rounds."""
    x = max(0.0, float(pick) - 1.0)
    raw = 0.12 + (0.98 - 0.12) / (1.0 + (x / 70.0) ** 1.45)
    return max(0.08, min(0.96, raw))


def _center_potential(kind: str, pick: int) -> float:
    """Ceiling for this outcome type. Falls fast, then levels off — not a ramp."""
    x = max(0.0, float(pick) - 1.0)
    if kind == "career":
        # 1st-overall hit is a star. A 7th-round hit is a real NHLer, not a 97.
        return 86.2 + 10.5 / (1.0 + (x / 12.0) ** 1.25)
    if kind == "fringe":
        # Clears a cup of coffee much more often than a 500-game career.
        # The middle rounds sit a little higher than a straight ramp so a
        # third-round fringe player still has a real chance to play.
        return 75.6 + 4.6 / (1.0 + (x / 55.0) ** 0.90)
    return 62.0 + 9.0 / (1.0 + (x / 28.0) ** 0.95)


def _base_overall(pick: int) -> float:
    """Draft-day overall. Top of the draft is close to the NHL. The tail is flat."""
    x = max(0.0, float(pick) - 1.0)
    return 51.5 + 26.5 / (1.0 + (x / 24.0) ** 1.15)


def _scaled_targets(pick: int, strength: str, depth: str) -> Tuple[float, float]:
    cs, ns = STRENGTH_SCALE.get(strength, STRENGTH_SCALE["average"])
    # Ordering by overall pulls long-career players toward the top of the
    # board, and a few fringe ceilings fall just short of a game. These
    # biases put the ranked rounds back on the historical table.
    career = target_career_rate(pick) * cs * 0.93
    nhl = target_nhl_rate(pick) * ns * 1.045
    if pick > 96:
        dc, dn = DEPTH_LATE_SCALE.get(depth, DEPTH_LATE_SCALE["average"])
        career *= dc
        nhl *= dn
    if pick > DRAFT_PICKS:
        fade = math.exp(-(pick - DRAFT_PICKS) / 70.0)
        career *= 0.45 * fade
        nhl = nhl * (0.50 * fade) + 0.06 * (1.0 - fade)
    career = max(0.003, min(0.82, career))
    nhl = max(career + 0.02, min(0.97, nhl))
    return career, nhl


def _conditional(pot: float) -> Tuple[float, float]:
    return p_reach(pot, CAREER_BAR), p_reach(pot, NHL_GAME_BAR)


def _solve_mix(tc: float, tn: float, centers: Dict[str, float]) -> Tuple[float, float, float]:
    """Weights for career / fringe / miss that land nearest the two target rates."""
    cc, cn = _conditional(centers["career"])
    fc, fn = _conditional(centers["fringe"])
    mc, mn = _conditional(centers["miss"])
    ac, bc = cc - mc, fc - mc
    an, bn = cn - mn, fn - mn
    rhs_c, rhs_n = tc - mc, tn - mn
    det = ac * bn - bc * an
    qc = qf = 0.0
    if abs(det) > 1e-9:
        qc = (rhs_c * bn - bc * rhs_n) / det
        qf = (ac * rhs_n - rhs_c * an) / det
    qm = 1.0 - qc - qf
    if qc >= -1e-8 and qf >= -1e-8 and qm >= -1e-8:
        total = qc + qf + qm
        return max(0.0, qc) / total, max(0.0, qf) / total, max(0.0, qm) / total

    def _err(qc_: float, qf_: float) -> float:
        qm_ = 1.0 - qc_ - qf_
        if qc_ < -1e-9 or qf_ < -1e-9 or qm_ < -1e-9:
            return 1e9
        pc = qc_ * cc + qf_ * fc + qm_ * mc
        pn = qc_ * cn + qf_ * fn + qm_ * mn
        return (pc - tc) ** 2 * 2.4 + (pn - tn) ** 2

    best = (1e9, 0.0, 0.0, 1.0)
    for i in range(101):
        t = i / 100.0
        for qc_, qf_, qm_ in ((t, 1.0 - t, 0.0), (t, 0.0, 1.0 - t), (0.0, t, 1.0 - t)):
            err = _err(qc_, qf_)
            if err < best[0]:
                best = (err, qc_, qf_, qm_)
    return best[1], best[2], best[3]


def _sample_potential(rng: random.Random, kind: str, pick: int) -> int:
    center = _center_potential(kind, pick)
    if kind == "career":
        a, b = (2.5, 1.45) if pick <= 12 else (1.55, 2.35)
        span = 3.4
    elif kind == "fringe":
        a, b = (2.1, 2.0)
        span = 2.8
    else:
        a, b = (1.8, 2.4)
        span = 2.4
    mean = a / (a + b)
    tilt = rng.betavariate(a, b) - mean
    pot = center + tilt * span
    # A rare extra jump, much more common at the top for career types and
    # almost never for misses. This is the non-linear surprise inside a slot.
    if kind == "career" and rng.random() < 0.10 * math.exp(-(pick - 1) / 18.0):
        pot += rng.uniform(1.5, 3.5)
    elif kind == "fringe" and rng.random() < 0.04:
        pot += rng.uniform(1.0, 2.2)
    return int(max(56, min(97, round(pot))))


def _sample_overall(rng: random.Random, kind: str, pick: int, potential: int, strength: str) -> float:
    shift = {"average": -0.5, "strong": 0.5, "elite": 1.4}.get(strength, 0.0)
    base = _base_overall(pick) + shift
    x = max(0.0, float(pick) - 1.0)
    if kind == "career":
        base += 1.6 * math.exp(-x / 34.0)
    elif kind == "miss":
        base -= 1.5
    width = 1.45 + 1.7 * (1.0 - math.exp(-x / 90.0))
    ovr = base + rng.gauss(0.0, width)
    swing = 0.035 + 0.09 * (1.0 - math.exp(-x / 64.0))
    if rng.random() < swing:
        ovr += rng.choice((-1.0, 1.0)) * rng.uniform(2.8, 5.2)
    ovr = min(ovr, float(potential) - 5.0)
    if pick > DRAFT_PICKS:
        ovr -= min(6.0, (pick - DRAFT_PICKS) / 40.0)
    return max(46.0, min(83.0, ovr))


def _tier_for(kind: str, potential: int, overall: float, pick: int) -> str:
    if kind == "career" and potential >= 93 and pick <= 28:
        return "franchise"
    if kind == "career" and potential >= 89 and pick <= 48:
        return "elite"
    if kind == "career":
        return "hidden_upside" if overall < 68.0 or pick > 40 else "top"
    if kind == "fringe":
        if pick <= 32:
            return "round1_tail"
        if pick <= 64:
            return "round2"
        if pick <= 128:
            return "round3_4"
        return "nhl_floor"
    if pick <= 64:
        return "round2"
    if pick <= 128:
        return "round3_4"
    if pick <= DRAFT_PICKS:
        return "round5_7"
    return "pool"


def _draw_kind(rng: random.Random, qc: float, qf: float) -> str:
    u = rng.random()
    if u < qc:
        return "career"
    if u < qc + qf:
        return "fringe"
    return "miss"


def _shift_talent_pockets(rng: random.Random, kinds: List[str]) -> None:
    """Move a couple of outcomes between rounds. The class total stays put.

    One round gets a small run of better players, another gives them up.
    That is how a real draft has a famous third round without every class
    looking the same.
    """
    n = len(kinds)
    if n < 96 or rng.random() > 0.72:
        return
    rounds = [rd for rd in range(1, 8) if (rd - 1) * PICKS_PER_ROUND < n]
    if len(rounds) < 2:
        return
    hot = rng.choice(rounds)
    cold = rng.choice([rd for rd in rounds if rd != hot])

    def _idxs(rd: int) -> List[int]:
        lo = (rd - 1) * PICKS_PER_ROUND
        hi = min(n, rd * PICKS_PER_ROUND)
        return list(range(lo, hi))

    promote = {"miss": "fringe", "fringe": "career"}
    demote = {"career": "fringe", "fringe": "miss"}
    hot_ids = [i for i in _idxs(hot) if kinds[i] in promote]
    cold_ids = [i for i in _idxs(cold) if kinds[i] in demote]
    rng.shuffle(hot_ids)
    rng.shuffle(cold_ids)
    for a, b in zip(hot_ids[:2], cold_ids[:2]):
        kinds[a] = promote[kinds[a]]
        kinds[b] = demote[kinds[b]]


def build_draft_manifest(
    n: int,
    rng: random.Random,
    *,
    strength: str = "average",
    depth: str = "average",
) -> List[DraftTalentProfile]:
    """One profile per draft-age player, slot 1 = the top of this class.

    Players past pick 224 are undrafted talent: lower overall, and a thinner
    tail of the same curves rather than a copy of round 7.
    """
    n = max(0, int(n))
    if n == 0:
        return []
    centers = {
        r: {
            "career": _center_potential("career", r),
            "fringe": _center_potential("fringe", r),
            "miss": _center_potential("miss", r),
        }
        for r in range(1, n + 1)
    }
    mixes = []
    for r in range(1, n + 1):
        tc, tn = _scaled_targets(r, strength, depth)
        mixes.append(_solve_mix(tc, tn, centers[r]))
    kinds = [_draw_kind(rng, qc, qf) for qc, qf, _qm in mixes]
    _shift_talent_pockets(rng, kinds)

    profiles: List[DraftTalentProfile] = []
    for r, kind in enumerate(kinds, start=1):
        potential = _sample_potential(rng, kind, r)
        overall = _sample_overall(rng, kind, r, potential, strength)
        profiles.append(
            DraftTalentProfile(
                slot=r,
                overall=round(overall, 2),
                potential=int(potential),
                kind=kind,
                tier=_tier_for(kind, int(potential), overall, r),
            )
        )
    return profiles


def round_index(slot: int) -> int:
    if slot <= 0:
        return 0
    return min(7, (int(slot) - 1) // PICKS_PER_ROUND + 1)


def summarize_ranked_profiles(
    profiles: Sequence[DraftTalentProfile],
    *,
    picks: int = DRAFT_PICKS,
) -> Dict[str, List[float]]:
    """Hit rates after ordering by draft-day overall, the way the board does."""
    ranked = sorted(profiles, key=lambda p: (-p.overall, p.slot))[:picks]
    career = [0.0] * 7
    nhl = [0.0] * 7
    pots = [0.0] * 7
    ovrs = [0.0] * 7
    counts = [0] * 7
    for i, prof in enumerate(ranked, start=1):
        rd = round_index(i) - 1
        if rd < 0 or rd > 6:
            continue
        career[rd] += p_reach(prof.potential, CAREER_BAR)
        nhl[rd] += p_reach(prof.potential, NHL_GAME_BAR)
        pots[rd] += prof.potential
        ovrs[rd] += prof.overall
        counts[rd] += 1
    def _avg(total: List[float]) -> List[float]:
        return [round(total[i] / counts[i], 4) if counts[i] else 0.0 for i in range(7)]

    return {
        "career": _avg(career),
        "nhl": _avg(nhl),
        "potential": _avg(pots),
        "overall": _avg(ovrs),
        "counts": [float(c) for c in counts],
    }
