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
# These bars move with the potential numbers. They only decide which
# prospects are career / fringe / miss. The rating on the card is the center.
NHL_GAME_BAR = 82.0
CAREER_BAR = 90.0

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
    character: str = "average"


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
        # Past the first round the center eases from ~100 to ~96.5: a late "career"
        # roll used to read 95-99 POT (clamped), so every class had a pile of late
        # gems. The fade keeps round 1 unchanged.
        return 100.0 + 8.0 / (1.0 + (x / 12.0) ** 1.25) - 3.5 * (1.0 - math.exp(-x / 45.0))
    if kind == "fringe":
        # Clears a cup of coffee much more often than a 500-game career.
        # The middle rounds sit a little higher than a straight ramp so a
        # third-round fringe player still has a real chance to play.
        # Trimmed 1.5 past the first round (fades in): once signed juniors actually
        # developed, too many fringe ceilings finished as NHL regulars.
        return 85.4 + 4.0 / (1.0 + (x / 55.0) ** 0.90) - 1.5 * (1.0 - math.exp(-x / 40.0))
    # Misses trimmed 3 past the first round. With development working, 52% of
    # late-rounders were finishing at NHL-depth level (75+); now about 40%.
    return 75.2 + 7.0 / (1.0 + (x / 28.0) ** 0.95) - 3.0 * (1.0 - math.exp(-x / 40.0))


def _base_overall(pick: int) -> float:
    """Draft-day overall. Top of the draft is close to the NHL. The tail is flat.

    Prospects were reading a few points soft on the board and in scouting. Floor is
    lifted about +3 across the class (#1 ~84.5, late rounds ~63) while keeping the
    same cliff-then-flat shape so growth headroom to potential still exists.
    """
    x = max(0.0, float(pick) - 1.0)
    return 62.0 + 24.0 / (1.0 + (x / 24.0) ** 1.15) - 1.5 * math.exp(-x / 30.0)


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


#: How far ceilings of one outcome type spread around their centre. Fringe and miss
#: overlap on purpose: with narrow spreads a class had a pile of 76s, a pile of 91s
#: and almost nobody in between.
_KIND_SPREAD: Dict[str, float] = {"career": 0.0, "fringe": 12.0, "miss": 13.0}


def _conditional(pot: float, spread: float = 0.0) -> Tuple[float, float]:
    if spread <= 0.0:
        return p_reach(pot, CAREER_BAR), p_reach(pot, NHL_GAME_BAR)
    pts = [pot + spread * f for f in (-0.36, -0.22, -0.1, 0.0, 0.1, 0.22, 0.36)]
    wts = (0.05, 0.14, 0.2, 0.22, 0.2, 0.14, 0.05)
    return (
        sum(w * p_reach(q, CAREER_BAR) for q, w in zip(pts, wts)),
        sum(w * p_reach(q, NHL_GAME_BAR) for q, w in zip(pts, wts)),
    )


def _solve_mix(tc: float, tn: float, centers: Dict[str, float]) -> Tuple[float, float, float]:
    """Weights for career / fringe / miss that land nearest the two target rates."""
    cc, cn = _conditional(centers["career"])
    fc, fn = _conditional(centers["fringe"], _KIND_SPREAD["fringe"])
    mc, mn = _conditional(centers["miss"], _KIND_SPREAD["miss"])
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
        span = 6.5
    elif kind == "fringe":
        a, b = (2.1, 2.0)
        span = _KIND_SPREAD["fringe"]
    else:
        a, b = (1.9, 2.3)
        span = _KIND_SPREAD["miss"]
    mean = a / (a + b)
    tilt = rng.betavariate(a, b) - mean
    pot = center + tilt * span
    # A rare extra jump, much more common at the top for career types and
    # almost never for misses. This is the non-linear surprise inside a slot.
    if kind == "career" and rng.random() < 0.10 * math.exp(-(pick - 1) / 18.0):
        pot += rng.uniform(1.5, 3.5)
    elif kind == "fringe" and rng.random() < 0.04:
        pot += rng.uniform(1.0, 2.2)
    return int(max(68, min(114, round(pot))))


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
    return max(50.0, min(88.0, ovr))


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


def _roll_character(rng: random.Random, slot: int = 999) -> str:
    """High and low character show up in every round, not only at the top.

    Low character is a touch likelier among the most gifted (slots 1-40): the
    talented kid with red flags who scares teams off is a draft-day staple.
    """
    u = rng.random()
    low = 0.20 if slot <= 40 else 0.15
    if u < 0.16:
        return "high"
    if u < 0.16 + low:
        return "low"
    return "average"


def _character_swing(rng: random.Random, character: str) -> Tuple[float, float]:
    """(potential, overall). A leader climbs. A concern drops him off the line."""
    if character == "high":
        return rng.uniform(4.0, 8.0), rng.uniform(1.4, 3.8)
    if character == "low":
        # The talent is real; the risk is how much of it he ever uses. That is
        # rolled in development (character outcome), not taken off his card, so a
        # gifted red-flag kid looks gifted and slides because teams fear the rest.
        return rng.uniform(-1.0, 2.5), rng.uniform(-0.6, 1.2)
    return rng.uniform(-1.6, 1.6), rng.uniform(-0.9, 0.9)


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


def _project_overall(rng: random.Random, slot: int, potential: int, overall: float) -> float:
    """A late-board prospect with a star ceiling is a project, not a ready-made steal.

    Outside the top ~40, a 93+ POT card (a "career" roll this deep) arrives raw:
    draft-day overall in the low-to-high 50s, lower the higher the ceiling, so he
    reads as a long-shot swing that needs years of development.
    """
    if slot <= 40 or potential < 93:
        return overall
    # 93 POT -> 55-60, 97+ -> about 51-56; ramps in from slot 41 to 70.
    ramp = min(1.0, (slot - 40) / 30.0)
    top = 60.0 - 1.0 * min(4.0, potential - 93)
    target = rng.uniform(top - 5.0, top)
    return round(max(46.0, overall - ramp * max(0.0, overall - target)), 2)


#: Chance that a prospect who was not already a 90+ gets a higher ceiling, by round (1-2, 3-7).
EXTRA_UPSIDE = (0.24, 0.13)
EXTRA_UPSIDE_POINTS = (4.0, 8.0)


def _add_upside(profiles: List[DraftTalentProfile], rng: random.Random) -> None:
    """A dozen or so more high ceilings a class, spread over every round.

    Only the ceiling moves: he is the same player on draft day, so finding him is scouting.
    """
    for prof in profiles[:DRAFT_PICKS]:
        if prof.potential < 90 and rng.random() < EXTRA_UPSIDE[0 if prof.slot <= 64 else 1]:
            prof.potential = int(min(95, round(prof.potential + rng.uniform(*EXTRA_UPSIDE_POINTS))))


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
        character = _roll_character(rng, r)
        d_pot, d_ovr = _character_swing(rng, character)
        if character == "high" and d_pot > 0 and r > 32:
            # A leader's +4-8 card bump turned ~12 fringe kids a class into 94+ POT
            # late-round "gems". Past round 1 it fades to about half (+2-4).
            d_pot *= 0.5 + 0.5 * math.exp(-(r - 32) / 24.0)
        # One player at a time. A leader or a concern moves this card.
        # Nothing here lifts or drops the picks around him.
        potential = _sample_potential(rng, kind, r) + d_pot
        if potential > 92.0:
            # Every long-career type used to pile up on 98-99. Ease them into the
            # nineties instead, so a 98+ ceiling is one or two kids a class.
            potential = 92.0 + 7.4 * (1.0 - math.exp(-(potential - 92.0) / 17.0))
        potential_i = int(max(64, min(99, round(potential))))
        overall = _sample_overall(rng, kind, r, potential_i, strength) + d_ovr
        overall = max(46.0, min(88.0, overall))
        overall = min(overall, float(potential_i) - 4.0)
        overall = max(46.0, overall)
        overall = _project_overall(rng, r, potential_i, overall)
        profiles.append(
            DraftTalentProfile(
                slot=r,
                overall=round(overall, 2),
                potential=potential_i,
                kind=kind,
                tier=_tier_for(kind, potential_i, overall, r),
                character=character,
            )
        )
    _add_upside(profiles, rng)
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
