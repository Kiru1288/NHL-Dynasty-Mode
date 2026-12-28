"""CPU multi-piece packages and the leeway CPU clubs give the user's offers."""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _asset(i, kind, value, pos="forward"):
    return {"kind": kind, "obj": {}, "id": f"{kind}{i}", "value": value, "pos": "" if kind == "pick" else pos}


def _bundles(blockbuster, legal=lambda s, g: True):
    from app.sim_engine.trades.multi_piece import build_bundles

    head = _asset("star", "nhl", 300.0)
    mine = [head] + [_asset(f"s{i}", k, v) for i, (k, v) in enumerate(
        [("nhl", 90), ("nhl", 60), ("nhl", 40), ("kid", 50), ("kid", 25), ("pick", 60), ("pick", 30)])]
    theirs = [_asset(f"b{i}", k, v) for i, (k, v) in enumerate(
        [("nhl", 260), ("nhl", 190), ("nhl", 120), ("nhl", 70), ("nhl", 35), ("kid", 110), ("kid", 45),
         ("pick", 200), ("pick", 60), ("pick", 30), ("pick", 15)])]
    return head, build_bundles(
        headline=head, seller_pool=mine, buyer_pool=theirs, seller_room=0, buyer_room=0,
        seller_have={"forward": 14, "defense": 7}, buyer_have={"forward": 14, "defense": 7},
        seller_wants_futures=True, buyer_wants_futures=False, pay_ratio=1.0,
        blockbuster=blockbuster, rng=random.Random(3), legal=legal,
    )


def test_bundles_are_balanced_and_keep_the_headline():
    from app.sim_engine.trades.multi_piece import package_total

    for blockbuster, lo, hi in ((False, 4, 6), (True, 7, 11)):
        head, found = _bundles(blockbuster)
        assert found
        for sends, gets in found:
            assert sends[0] is head
            assert lo <= len(sends) + len(gets) <= hi
            assert abs(package_total(gets) / package_total(sends) - 1.0) <= 0.05
            ids = [a["id"] for a in sends + gets]
            assert len(ids) == len(set(ids))
            # Both rosters are full, so the NHL bodies have to match.
            assert sum(a["kind"] == "nhl" for a in sends) == sum(a["kind"] == "nhl" for a in gets)


def test_illegal_bundles_are_dropped():
    assert _bundles(True, legal=lambda s, g: False)[1] == []


def test_user_offers_get_leeway_but_not_a_fleecing():
    from app.sim_engine.trades.trade_evaluator import _user_deal_interest

    def interest(edge, out=180.0):
        return _user_deal_interest(-edge * out, out, max(1.0, out / 90.0))

    assert interest(0.0) >= 0.60  # clears even a rebuilding club's bar (0.58)
    assert interest(0.04) >= 0.58
    assert interest(0.08) >= 0.52 > interest(0.11)
    assert interest(0.20) < 0.30
    curve = [interest(e / 100.0) for e in range(-20, 30)]
    assert all(a >= b for a, b in zip(curve, curve[1:]))  # paying more never hurts
