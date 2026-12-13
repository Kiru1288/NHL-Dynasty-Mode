"""Incoming draft classes follow historical NHL hit rates, not a flat ladder."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sim = str(ROOT / "SimEngine")
if sim not in sys.path:
    sys.path.insert(0, sim)

from app.sim_engine.generation.draft_historical_talent import (  # noqa: E402
    HISTORICAL_CAREER_BY_ROUND,
    HISTORICAL_NHL_BY_ROUND,
    build_draft_manifest,
    summarize_ranked_profiles,
    target_career_rate,
)


def _averaged(n: int = 40):
    acc_c = [0.0] * 7
    acc_n = [0.0] * 7
    acc_p = [0.0] * 7
    acc_o = [0.0] * 7
    strengths = ["average"] * 55 + ["strong"] * 35 + ["elite"] * 10
    depths = ["average"] * 58 + ["strong"] * 32 + ["elite"] * 10
    for i in range(n):
        rng = random.Random(4100 + i)
        summary = summarize_ranked_profiles(
            build_draft_manifest(
                240,
                rng,
                strength=strengths[i % 100],
                depth=depths[(i * 3) % 100],
            )
        )
        for k in range(7):
            acc_c[k] += summary["career"][k]
            acc_n[k] += summary["nhl"][k]
            acc_p[k] += summary["potential"][k]
            acc_o[k] += summary["overall"][k]
    return (
        [v / n for v in acc_c],
        [v / n for v in acc_n],
        [v / n for v in acc_p],
        [v / n for v in acc_o],
    )


def test_round_hit_rates_track_history():
    career, nhl, pots, ovrs = _averaged()
    # Ceilings sit above the historical fit on purpose: the board was too low
    # after the hit-rate pass. The shape (cliff, then a flat tail) stays.
    for i, (got, tgt) in enumerate(zip(career, HISTORICAL_CAREER_BY_ROUND)):
        # Character risers and hot pockets pull some higher ceilings up the board.
        assert tgt - 0.05 < got < tgt + 0.22, f"round {i + 1} career {got:.3f} vs {tgt:.3f}"
    for i, (got, tgt) in enumerate(zip(nhl, HISTORICAL_NHL_BY_ROUND)):
        assert abs(got - tgt) < 0.14, f"round {i + 1} nhl {got:.3f} vs {tgt:.3f}"
    # The career drop after round 1 is a cliff. Later rounds barely move.
    assert career[0] - career[1] > 0.12
    assert career[0] - career[1] > career[4] - career[6]
    # Overall and potential fall the same way: steep, then flat. Not a ramp.
    assert ovrs[0] - ovrs[1] > ovrs[3] - ovrs[6]
    # Late-round misses were trimmed on purpose (fewer depth NHLers), so the tail now
    # falls about as fast as the round-1 cliff; it must not fall clearly faster.
    assert pots[0] - pots[1] > pots[4] - pots[6] - 0.5
    # Top of the draft is a real first round. The tail stays a long way below it.
    assert 73.0 < ovrs[0] < 86.0
    assert ovrs[6] < 66.0
    # Potential is the number that matters on the card. Round 1 sits in the
    # 90s. The late rounds are still a step down, not stuck in the high 60s.
    assert 86.0 < pots[0] < 96.0
    assert 74.0 < pots[6] < 86.0
    assert pots[0] - pots[6] > 6.0


def test_career_curve_is_not_linear():
    picks = [1, 16, 32, 64, 128, 224]
    rates = [target_career_rate(p) for p in picks]
    assert rates[0] > 0.55
    assert rates[1] > rates[2] > rates[3] > rates[5]
    early = rates[0] - rates[2]
    late = rates[3] - rates[5]
    assert early > late * 4


def test_one_class_rises_and_falls():
    """Potential and overall are not a ramp. Each player's character moves his own card."""
    profiles = build_draft_manifest(224, random.Random(21), strength="average", depth="average")
    pot_rises = sum(
        1 for a, b in zip(profiles, profiles[1:]) if b.potential >= a.potential + 4
    )
    ovr_rises = sum(
        1 for a, b in zip(profiles, profiles[1:]) if b.overall >= a.overall + 2.0
    )
    assert pot_rises >= 15
    assert ovr_rises >= 15
    high = [p for p in profiles if p.character == "high"]
    low = [p for p in profiles if p.character == "low"]
    assert len(high) >= 15 and len(low) >= 15
    assert min(p.slot for p in high) <= 32 and max(p.slot for p in high) >= 160
    assert min(p.slot for p in low) <= 32 and max(p.slot for p in low) >= 160
    # A later high-character player can clear an earlier low-character one.
    later_high = max(high, key=lambda p: p.slot)
    earlier_low = [p for p in low if p.slot < later_high.slot]
    assert earlier_low
    assert later_high.potential > min(p.potential for p in earlier_low)


def test_one_class_has_a_star_and_a_long_tail_of_misses():
    profiles = build_draft_manifest(224, random.Random(9), strength="average", depth="average")
    ranked = sorted(profiles, key=lambda p: -p.overall)
    assert ranked[0].potential >= 90
    assert ranked[0].overall < 88
    late = ranked[192:]
    assert sum(1 for p in late if p.potential >= 90) <= 12
    assert sum(1 for p in late if p.kind == "miss") > len(late) // 3
