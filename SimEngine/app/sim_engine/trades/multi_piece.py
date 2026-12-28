"""
Bigger CPU-to-CPU packages.

The needs matcher decides WHO moves and WHY (one target, one buyer). Its packages were
always one player out for a return of one to three pieces. This module widens such a plan
into a deal where both clubs move several assets, up to a full blockbuster, while the
target stays the headline and the value balance the plan asked for is kept.

It only proposes. Every bundle still goes through the normal trade evaluator.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from app.sim_engine.trades.trade_value import effective_package_total

# (seller pieces, buyer pieces, weight)
STANDARD_SIZES = ((2, 2, 5), (2, 3, 5), (3, 2, 3), (3, 3, 2), (1, 4, 1))
BLOCKBUSTER_SIZES = ((3, 4, 1), (3, 5, 2), (4, 4, 2), (4, 5, 4), (4, 6, 4), (5, 5, 4), (5, 6, 2))
MIN_FORWARDS, MIN_DEFENSE = 12, 6

# What the receiving club would rather have back.
FUTURES_MIX = {"nhl": 1.0, "kid": 1.8, "pick": 1.6}
ROSTER_MIX = {"nhl": 2.0, "kid": 1.0, "pick": 0.9}

Asset = Dict[str, Any]  # {"kind", "obj", "id", "value", "pos"}


def package_total(assets: List[Asset]) -> float:
    return effective_package_total(
        [a["value"] for a in assets], kinds=["pick" if a["kind"] == "pick" else "player" for a in assets]
    )


def _pick_size(sizes, rng: Any) -> Tuple[int, int]:
    n_s, n_b, _w = rng.choices(sizes, weights=[w for _a, _b, w in sizes], k=1)[0]
    return n_s, n_b


def _draw(pool: List[Asset], n: int, mix: Dict[str, float], rng: Any, taken: set) -> List[Asset]:
    out: List[Asset] = []
    late = 0
    for _ in range(n):
        avail = [a for a in pool if a["id"] not in taken and not (late and a.get("late"))]
        if not avail:
            break
        by_kind: Dict[str, List[Asset]] = {}
        for a in avail:
            by_kind.setdefault(a["kind"], []).append(a)
        kinds = list(by_kind)
        kind = rng.choices(kinds, weights=[mix.get(k, 1.0) for k in kinds], k=1)[0]
        a = rng.choice(by_kind[kind])
        taken.add(a["id"])
        late += 1 if a.get("late") else 0
        out.append(a)
    return out


def _keeps_lineup(have: Dict[str, int], leaving: List[Asset], arriving: List[Asset]) -> bool:
    for pos, floor in (("forward", MIN_FORWARDS), ("defense", MIN_DEFENSE)):
        before = int(have.get(pos, 0))
        delta = sum(1 for a in arriving if a["kind"] == "nhl" and a["pos"] == pos) - sum(
            1 for a in leaving if a["kind"] == "nhl" and a["pos"] == pos
        )
        if delta < 0 and before + delta < floor:
            return False
    return True


def build_bundles(
    *,
    headline: Asset,
    seller_pool: List[Asset],
    buyer_pool: List[Asset],
    seller_room: int,
    buyer_room: int,
    seller_have: Dict[str, int],
    buyer_have: Dict[str, int],
    seller_wants_futures: bool,
    buyer_wants_futures: bool,
    pay_ratio: float,
    blockbuster: bool,
    rng: Any,
    legal: Callable[[List[Asset], List[Asset]], bool],
    limit: int = 3,
    draws: int = 260,
) -> List[Tuple[List[Asset], List[Asset]]]:
    """(seller sends, buyer sends) candidates, best value match first.

    ``pay_ratio`` is what the buyer should pay as a share of what it receives.
    """
    base = float(headline["value"])
    if base <= 0:
        return []
    # Riders sit under the headline; the return needs one piece worth leading with.
    riders = [a for a in seller_pool if a["id"] != headline["id"] and a["value"] <= 0.6 * base]
    returns = [a for a in buyer_pool if a["value"] <= 1.05 * base]
    leads = [a for a in returns if a["value"] >= 0.35 * base]
    if not riders or not leads:
        return []
    sizes = BLOCKBUSTER_SIZES if blockbuster else STANDARD_SIZES
    # Small pieces are fine in a blockbuster, but not worthless ones.
    floor = max(2.0, (0.025 if blockbuster else 0.07) * base)
    riders = [a for a in riders if a["value"] >= floor]
    returns = [a for a in returns if a["value"] >= floor]
    to_buyer = FUTURES_MIX if buyer_wants_futures else ROSTER_MIX
    to_seller = FUTURES_MIX if seller_wants_futures else ROSTER_MIX
    found: List[Tuple[float, List[Asset], List[Asset]]] = []
    for _ in range(draws):
        n_s, n_b = _pick_size(sizes, rng)
        sends = [headline] + _draw(riders, n_s - 1, to_buyer, rng, {headline["id"]})
        lead = rng.choice(leads)
        taken = {lead["id"]}
        gets = [lead] + _draw(returns, n_b - 2, to_seller, rng, taken)
        if len(sends) != n_s or len(gets) != n_b - 1:
            continue
        target = package_total(sends) * pay_ratio
        # The last piece is the one that evens the deal out.
        best = None
        has_late = any(a.get("late") for a in gets)
        for a in returns:
            if a["id"] in taken or (has_late and a.get("late")):
                continue
            off = abs(package_total(gets + [a]) - target)
            if best is None or off < best[0]:
                best = (off, a)
        if best is None or best[0] > 0.05 * target:
            continue
        gets = gets + [best[1]]
        nhl_s = sum(1 for a in sends if a["kind"] == "nhl")
        nhl_b = sum(1 for a in gets if a["kind"] == "nhl")
        if nhl_b - nhl_s > seller_room or nhl_s - nhl_b > buyer_room or abs(nhl_s - nhl_b) > 1:
            continue
        if not any(a["kind"] != "pick" for a in gets):
            continue
        if not _keeps_lineup(seller_have, sends, gets) or not _keeps_lineup(buyer_have, gets, sends):
            continue
        found.append((best[0] / max(1.0, target), sends, gets))
    found.sort(key=lambda t: t[0])
    out: List[Tuple[List[Asset], List[Asset]]] = []
    for _off, sends, gets in found[:24]:
        if legal(sends, gets):
            out.append((sends, gets))
            if len(out) >= limit:
                break
    return out
