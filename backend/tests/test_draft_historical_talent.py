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
    for i, (got, tgt) in enumerate(zip(career, HISTORICAL_CAREER_BY_ROUND)):
        assert abs(got - tgt) < 0.045, f"round {i + 1} career {got:.3f} vs {tgt:.3f}"
    for i, (got, tgt) in enumerate(zip(nhl, HISTORICAL_NHL_BY_ROUND)):
        assert abs(got - tgt) < 0.07, f"round {i + 1} nhl {got:.3f} vs {tgt:.3f}"
    # The career drop after round 1 is a cliff. Later rounds barely move.
    assert career[0] - career[1] > 0.12
    assert career[0] - career[1] > (career[2] - career[6]) * 3
    # Overall and potential fall the same way: steep, then flat. Not a ramp.
    assert ovrs[0] - ovrs[1] > ovrs[3] - ovrs[6]
    assert pots[0] - pots[1] > pots[4] - pots[6]
    # Top of the draft is good. It is not a roster of 85-overall, 95-potential teens.
    assert 64.0 < ovrs[0] < 76.0
    assert ovrs[6] < 56.0
    assert 76.0 < pots[0] < 88.0
    assert pots[6] < 74.0


def test_career_curve_is_not_linear():
    picks = [1, 16, 32, 64, 128, 224]
    rates = [target_career_rate(p) for p in picks]
    assert rates[0] > 0.55
    assert rates[1] > rates[2] > rates[3] > rates[5]
    early = rates[0] - rates[2]
    late = rates[3] - rates[5]
    assert early > late * 4


def test_one_class_has_a_star_and_a_long_tail_of_misses():
    profiles = build_draft_manifest(224, random.Random(9), strength="average", depth="average")
    ranked = sorted(profiles, key=lambda p: -p.overall)
    assert ranked[0].potential >= 90
    assert ranked[0].overall < 84
    late = ranked[192:]
    assert sum(1 for p in late if p.potential >= 90) <= 2
    assert sum(1 for p in late if p.kind == "miss") > len(late) // 2
