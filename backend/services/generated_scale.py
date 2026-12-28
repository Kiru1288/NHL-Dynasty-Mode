"""Generated leagues on the same rating scale as everything else.

Contracts, trade value, depth charts and the draft are all tuned to a league where the last regular is
about 77 and the average NHL player about 82. Generated rosters used to come out far weaker (a third of
the league between 64 and 71), so market pay was low too and most clubs opened under the salary floor.
Each group is stretched onto the right scale once, at the start of a franchise, before contracts are
written. Order inside a group never changes.
"""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

Curve = Sequence[Tuple[float, float]]

NHL: Curve = ((58, 74), (64, 76), (65, 77), (70, 79.5), (77, 82.5), (83, 85.5), (87, 89), (90, 93), (95, 96.5), (99, 99))
AHL: Curve = ((45, 62), (52, 67), (55, 69), (57, 71), (62, 73), (66, 75), (69, 77), (71, 78), (75, 80), (80, 83), (99, 99))
FREE: Curve = ((44, 56), (51, 62), (57, 67), (64, 72), (67, 75), (75, 79), (82, 84), (99, 99))


def _at(curve: Curve, x: float) -> float:
    if x <= curve[0][0]:
        return x + curve[0][1] - curve[0][0]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return x


def _raise(p: Any, curve: Curve) -> bool:
    from app.sim_engine.entities.ratings_model import _clamp, player_overall_display, player_position, solve_to_ovr
    from app.sim_engine.progression.potential import read_player_potential99, write_player_potential99

    ratings = getattr(p, "ratings", None)
    if not isinstance(ratings, dict) or not ratings or getattr(p, "_scale_done", False):
        return False
    old = float(player_overall_display(p) or 0)
    new = _at(curve, old)
    if old <= 0 or new - old < 0.5:
        return False
    pot = float(read_player_potential99(p) or old)
    pos = getattr(getattr(p, "identity", None), "position", None) or player_position(p)
    work = {k: float(v) for k, v in ratings.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    solve_to_ovr(work, pos, getattr(p, "archetype", None), new)
    for k, v in work.items():
        ratings[k] = int(round(_clamp(v)))
    if callable(getattr(p, "_invalidate_ovr_memo", None)):
        p._invalidate_ovr_memo()
    pot = min(99.0, max(pot, new + 0.6 * max(0.0, pot - old)))
    p._card_write_bypass = True  # a drafted player's card is normally frozen
    try:
        write_player_potential99(p, pot)
    finally:
        p._card_write_bypass = False
    if getattr(p, "_card_potential", None) is not None:
        p._card_potential = round(pot, 2)
    p._dev_real_ceiling = p._ceiling_pot_anchor = None  # rolled again from the new card
    for k in ("season_start_ovr", "_season_start_ovr", "_dev_realization_base_ovr", "_storyline_ovr_baseline"):
        v = getattr(p, k, None)
        if isinstance(v, (int, float)):
            setattr(p, k, type(v)(v + (new - old) * (0.01 if v <= 1.5 else 1.0)))
    p._scale_done = True
    return True


def lift(league: Any) -> int:
    """Stretch NHL, AHL and free-agent ratings of a freshly generated league. Returns how many moved."""
    n = 0
    clubs: List[Any] = list(getattr(league, "teams", None) or [])
    for t in clubs:
        n += sum(_raise(p, NHL) for p in list(getattr(t, "roster", None) or []))
        n += sum(_raise(p, AHL) for p in list(getattr(t, "ahl_roster", None) or []))
    n += sum(_raise(p, FREE) for p in list(getattr(league, "free_agents", None) or []))
    return n


def even_payrolls(league: Any, season_year: int) -> int:
    """Open every club between the salary floor and the cap. Returns how many clubs were adjusted.

    Regulars left on the minimum get a fair deal first. Clubs still outside the limits then pay their
    veterans a little more or a little less, the same share for everybody.
    """
    from services import contract_economy as ce

    n = 0
    for t in list(getattr(league, "teams", None) or []):
        moved = False
        for p in list(t.roster):  # the pay pass ran out of room and left regulars on the minimum
            c = ce._get(p, "contract", None) or {}
            if c.get("is_entry_level") or ce._player_age(p) < 23 or ce._player_ovr(p) < 80 or ce._contract_cap_hit_m(p) >= 1.5:
                continue
            fair = 0.8 * float(ce.compute_fair_aav(p, t, league))
            if fair > 1.5:
                ce._set_contract_aav(p, fair)
                moved = True
        for _ in range(6):
            snap = ce.get_team_cap_snapshot_full(t, league, season_year=season_year)
            pay, floor, cap = (float(snap.get(k) or 0) for k in ("total_cap_hit_m", "lower_limit_m", "upper_limit_m"))
            goal = floor + 2.0 if pay < floor + 0.5 else cap - 0.5 if pay > cap else None
            if goal is None or pay <= 0:
                break
            deals = [(p, float(ce._contract_cap_hit_m(p))) for p in list(t.roster) if not (ce._get(p, "contract", None) or {}).get("is_entry_level")]
            deals = [(p, h) for p, h in deals if 1.2 <= h < 0.19 * cap]
            total = sum(h for _, h in deals)
            if not deals or total <= 0:
                break
            k = 1.0 + (goal - pay) / total
            for p, h in deals:
                ce._set_contract_aav(p, max(0.95, min(0.19 * cap, h * k)))
            moved = True
        n += moved
    return n
