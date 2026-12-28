"""CPU call-ups and send-downs: keep the best available lineup dressed.

Every few days each CPU club looks at its AHL affiliate. If a player on an NHL contract
there would make the NHL lineup better than its weakest regular at the same position
(judged with the same lineup model the game uses — trades/lineup_impact.py), the club
recalls him and sends the other player down:

* waiver-exempt players are simply assigned to the AHL;
* players who need waivers go on the wire (the user can claim them) — only for a
  clearer upgrade, and never a core / protected player;
* the swap has to fit under the cap and the 23-man roster.

Moves are logged in ``session.cpu_roster_moves_log`` (the social feed reports them).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

RUN_EVERY_DAYS = 4
MAX_MOVES_PER_TEAM = 2
MIN_GAIN_EXEMPT = 0.0012     # lineup-strength gain to bother with a simple swap
MIN_GAIN_WAIVERS = 0.0025    # bigger bar when the other guy has to clear waivers
CLEAR_UPGRADE_GAP = 8.0
THIRD_GOALIE_DAYS = 25
LOG_KEEP = 300


def _tid(team: Any) -> str:
    raw = getattr(team, "team_id", None)
    if raw is None:
        raw = getattr(team, "id", None)
    return str(raw) if raw is not None else ""


def _bucket(p: Any) -> str:
    from app.sim_engine.trades.team_assessment import position_group  # noqa: WPS433

    g = position_group(p)
    return "G" if g == "G" else ("D" if g in ("LD", "RD") else "F")


def _healthy(p: Any) -> bool:
    from app.sim_engine.trades.team_assessment import _is_injured  # noqa: WPS433

    if getattr(p, "retired", False) or getattr(p, "on_waiver_wire", False):
        return False
    if str(getattr(p, "waiver_status", "") or "").lower() == "on_waivers":
        return False
    return not _is_injured(p)


def _cap_fits_alone(team: Any, league: Any, up: Any) -> bool:
    from app.sim_engine.economy.cap_engine import (  # noqa: WPS433
        buried_cap_hit_millions,
        calculate_team_cap_snapshot,
        player_cap_hit_millions,
    )

    try:
        space = float(calculate_team_cap_snapshot(team, league=league).get("usableCapSpace") or 0.0)
        return space - (player_cap_hit_millions(up) - buried_cap_hit_millions(up)) >= 0.25
    except Exception:
        return False


def _cap_fits(team: Any, league: Any, up: Any, down: Any) -> bool:
    from app.sim_engine.economy.cap_engine import (  # noqa: WPS433
        buried_cap_hit_millions,
        calculate_team_cap_snapshot,
        player_cap_hit_millions,
    )

    try:
        snap = calculate_team_cap_snapshot(team, league=league)
        space = float(snap.get("usableCapSpace") or 0.0)
        freed = player_cap_hit_millions(down) - buried_cap_hit_millions(down)
        added = player_cap_hit_millions(up) - buried_cap_hit_millions(up)
        return space + freed - added >= -0.001
    except Exception:
        return False


def _send_down(team: Any, player: Any) -> None:
    team.roster = [p for p in list(getattr(team, "roster", None) or []) if p is not player]
    ahl = list(getattr(team, "ahl_roster", None) or [])
    if player not in ahl:
        ahl.append(player)
    team.ahl_roster = ahl
    for attr, val in (("in_minors", True), ("is_buried", False), ("buried", False), ("roster_location", "ahl"), ("emergency_recall", False)):
        try:
            setattr(player, attr, val)
        except Exception:
            pass


def _call_up(team: Any, player: Any) -> None:
    from services.contract_economy import upgrade_minor_league_deal  # noqa: WPS433

    upgrade_minor_league_deal(player)
    team.ahl_roster = [p for p in list(getattr(team, "ahl_roster", None) or []) if p is not player]
    roster = list(getattr(team, "roster", None) or [])
    if player not in roster:
        roster.append(player)
    team.roster = roster
    for attr, val in (("in_minors", False), ("is_buried", False), ("buried", False), ("roster_location", "nhl"), ("waiver_status", None)):
        try:
            setattr(player, attr, val)
        except Exception:
            pass


def _call_up_from_pool(team: Any, player: Any) -> None:
    """Junior/European prospect on a signed ELC jumping straight to the NHL."""
    team.prospect_pool = [p for p in list(getattr(team, "prospect_pool", None) or []) if p is not player]
    _call_up(team, player)


def _season_jump(p: Any) -> float:
    """Rating points gained since opening night (in-season development)."""
    from services.contract_economy import _player_ovr  # noqa: WPS433

    start = getattr(p, "season_start_ovr", None) or getattr(p, "_season_start_ovr", None)
    try:
        start_f = float(start)
    except (TypeError, ValueError):
        return 0.0
    if start_f <= 1.5:
        start_f *= 99.0
    return max(0.0, _player_ovr(p) - start_f)


def _ahl_form(session: Any, p: Any) -> tuple:
    """(rating points of credit, reason) for AHL production vs. what his rating predicts."""
    from services.contract_economy import _player_id, _player_ovr  # noqa: WPS433

    try:
        from services.ahl_league import get_player_ahl_season_line  # noqa: WPS433

        line = get_player_ahl_season_line(session, _player_id(p))
    except Exception:
        line = None
    if not line:
        return 0.0, ""
    gp = int(line.get("gp") or 0)
    if gp < 10:
        return 0.0, ""
    pts = int(line.get("points") or 0)
    ppg = pts / gp
    is_d = _bucket(p) == "D"
    exp = max(0.15, 0.25 + 0.04 * (_player_ovr(p) - 65.0)) * (0.5 if is_d else 1.0)
    credit = max(-2.0, min(4.0, (ppg - exp) * (12.0 if is_d else 8.0))) * min(1.0, gp / 20.0)
    reason = f"{pts} pts in {gp} AHL games" if credit > 0.5 else ""
    return credit, reason


def _nhl_form(session: Any, p: Any) -> float:
    """Rating points off (or on) for how an NHL regular is producing this season."""
    from services.contract_economy import _player_id, _player_ovr  # noqa: WPS433

    row = (getattr(session, "player_season_stats", None) or {}).get(_player_id(p))
    if not isinstance(row, dict):
        return 0.0
    gp = int(row.get("gp") or 0)
    if gp < 10:
        return 0.0
    ppg = (int(row.get("g") or 0) + int(row.get("a") or 0)) / gp
    is_d = _bucket(p) == "D"
    exp = max(0.05, min(1.4, 0.10 + 0.042 * (_player_ovr(p) - 68.0))) * (0.45 if is_d else 1.0)
    return max(-3.0, min(3.0, (ppg - exp) * (20.0 if is_d else 12.0))) * min(1.0, gp / 25.0)


def _prospect_pool_callup_eligible(session: Any, p: Any, nhl: List[Any], tried: set) -> bool:
    """Signed CHL/Europe pool players: big in-season jump or clear upgrade at a position."""
    from app.sim_engine.trades.trade_asset import player_holds_nhl_spc  # noqa: WPS433
    from services.contract_economy import _player_ovr  # noqa: WPS433

    if not (_healthy(p) and player_holds_nhl_spc(p) and id(p) not in tried):
        return False
    team = _team_of_pool_player(session, p)
    rules = _devp_rules(team)
    age = _age(p)
    # Patient/Balanced clubs leave non-elite teenagers in junior even on a hot streak.
    if team is not None:
        try:
            from app.sim_engine.team_dev_personality import promotion_allowed  # noqa: WPS433

            if not promotion_allowed(team, age, _potential(p), int(getattr(p, "development_years_remaining", 0) or 0)):
                return False
        except Exception:
            _log.debug("dev personality gate failed", exc_info=True)
    if _season_jump(p) >= 4.0 + max(0.0, rules["callup_margin"]):
        return True
    b = _bucket(p)
    same = [x for x in nhl if _bucket(x) == b]
    ovr = _player_ovr(p)
    if not same:
        return ovr >= (72 if b == "F" else 74)
    weakest = min(_value(session, x, nhl=True)[0] for x in same)
    up_val, _ = _value(session, p, nhl=False)
    margin = (1.0 if b == "F" else 1.5) + rules["callup_margin"]
    return up_val >= weakest + margin


_DEFAULT_DEVP = {"callup_margin": 0.5, "young_penalty": 0.8, "min_age": 19, "elite": 0.81, "score_mult": 1.0}


def _devp_rules(team: Any) -> Dict[str, float]:
    if team is None:
        return dict(_DEFAULT_DEVP)
    try:
        from app.sim_engine.team_dev_personality import rules_for  # noqa: WPS433

        return dict(rules_for(team))
    except Exception:
        return dict(_DEFAULT_DEVP)


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", None) or getattr(p, "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _potential(p: Any) -> float:
    dr = getattr(p, "draft_value_range", None)
    try:
        if dr and len(dr) >= 2:
            return (float(dr[0]) + float(dr[1])) / 2.0
    except (TypeError, ValueError):
        pass
    return 0.55


def _ceiling(p: Any) -> float:
    """Potential on the 99 scale (``_potential`` is the 0-1 draft range)."""
    from services.contract_economy import _player_potential  # noqa: WPS433

    val = float(_player_potential(p) or 0.0)
    return val * 99.0 if val <= 1.5 else val


def _team_of_pool_player(session: Any, p: Any) -> Any:
    league = getattr(getattr(session, "sim", None), "league", None)
    for t in list(getattr(league, "teams", None) or []):
        for attr in ("prospect_pool", "ahl_roster"):
            if any(x is p for x in list(getattr(t, attr, None) or [])):
                return t
    return None


def _value(session: Any, p: Any, *, nhl: bool) -> tuple:
    """(rating + form, reason) used to compare a call-up with the player he replaces."""
    from services.contract_economy import _player_ovr  # noqa: WPS433

    if nhl:
        return _player_ovr(p) + _nhl_form(session, p), ""
    credit, reason = _ahl_form(session, p)
    jump = _season_jump(p)
    if jump >= 4.0:
        credit += min(3.0, (jump - 3.0) * 0.75)
        reason = (reason + "; " if reason else "") + f"up {jump:.0f} OVR this season"
    return _player_ovr(p) + credit, reason


def _log_move(session: Any, team: Any, up: Any, down: Optional[Any], method: str, gain: float, reason: str = "") -> None:
    from services.contract_economy import _player_id, _player_name, _player_ovr  # noqa: WPS433

    day = int(getattr(session, "calendar_cursor", 0) or 0)
    row = {
        "id": f"crm_{day}_{_tid(team)}_{_player_id(up)}",
        "day": day,
        "season": int(getattr(session, "season_calendar_year", 0) or 0),
        "team_id": _tid(team),
        "abbr": str(getattr(team, "abbreviation", None) or getattr(team, "abbr", "") or "").upper(),
        "up": {"player_id": _player_id(up), "name": _player_name(up), "ovr": round(_player_ovr(up)), "age": int(getattr(getattr(up, "identity", None), "age", 0) or 0)},
        "down": ({"player_id": _player_id(down), "name": _player_name(down), "ovr": round(_player_ovr(down))} if down is not None else None),
        "summary": reason,
        "method": method,
        "gain": round(gain, 4),
    }
    log = list(getattr(session, "cpu_roster_moves_log", None) or [])
    log.append(row)
    session.cpu_roster_moves_log = log[-LOG_KEEP:]


def _fix_composition(session: Any, team: Any, league: Any) -> int:
    """Carry two healthy goalies (not four) and dress twelve forwards and six D."""
    from app.sim_engine.economy.cap_engine import can_recall_player  # noqa: WPS433
    from app.sim_engine.trades.trade_asset import player_holds_nhl_spc  # noqa: WPS433
    from services.contract_economy import _player_ovr, is_core_player_protected, is_waiver_exempt  # noqa: WPS433

    from services.roster_transactions import roster_full  # noqa: WPS433

    moves = 0
    healthy = [
        p for p in list(getattr(team, "roster", None) or [])
        if _healthy(p) and not getattr(p, "in_minors", False) and not getattr(p, "is_buried", False)
    ]
    goalies = sorted([p for p in healthy if _bucket(p) == "G"], key=_player_ovr, reverse=True)
    # Two healthy goalies dress. A third healthy one (an injury call-up whose starter is
    # back) never plays and sat as a healthy scratch for weeks: send him back down.
    # Weakest first; one that can't legally go down (protected, waivers) lets the next try.
    spare = len(goalies) - 2
    # A third NHL-calibre goalie is a trade chip for a few weeks, not a season-long scratch.
    today = int(getattr(session, "calendar_cursor", 0) or 0)
    since = getattr(team, "_third_goalie_since", None)
    if spare <= 0:
        team._third_goalie_since = None
    elif since is None or int(since) > today:
        team._third_goalie_since = since = today
    shopped = spare > 0 and today - int(since or 0) >= THIRD_GOALIE_DAYS
    for g in sorted(goalies[1:], key=_player_ovr):
        if spare <= 0:
            break
        if is_waiver_exempt(g, team, league):
            spare -= 1
            _send_down(team, g)
            _log_move(session, team, g, None, "goalie_assigned", 0.0)
            moves += 1
        elif _player_ovr(g) < 80 or (shopped and not (_age(g) <= 25 and _ceiling(g) >= 82.0)):
            try:
                if is_core_player_protected(g, team, league):
                    continue
            except Exception:
                continue
            from services.waivers import place_on_waivers  # noqa: WPS433

            if place_on_waivers(session, team, g, reason="cpu_roster_move", manual=False).get("ok"):
                _log_move(session, team, g, None, "goalie_waived", 0.0)
                moves += 1
                spare -= 1
    for bucket, need in (("F", 12), ("D", 6), ("G", 2)):
        for _ in range(3):
            roster = list(getattr(team, "roster", None) or [])
            have = len([p for p in roster if _healthy(p) and _bucket(p) == bucket])
            if have >= need or roster_full(team):  # IR and buried men don't use a spot
                break
            pool = sorted([p for p in list(getattr(team, "ahl_roster", None) or []) if _healthy(p) and _bucket(p) == bucket and player_holds_nhl_spc(p)],
                          key=_player_ovr, reverse=True)
            up = next((p for p in pool if can_recall_player(team, p, league).get("ok")), None)
            if up is None:
                break
            _call_up(team, up)
            _log_move(session, team, up, None, "recalled", 0.0)
            moves += 1
    return moves


def fill_playoff_lineup(session: Any, team: Any) -> int:
    """A CPU club short of healthy bodies recalls from the farm before a playoff game.

    There is no roster limit in the playoffs, so hurt players keep their spot.
    """
    from app.sim_engine.trades.trade_asset import player_holds_nhl_spc  # noqa: WPS433
    from services.contract_economy import _player_ovr  # noqa: WPS433

    if team is None or _tid(team) == str(getattr(session, "user_team_id", "") or ""):
        return 0
    moves = 0
    for bucket, need in (("F", 12), ("D", 6), ("G", 2)):
        have = len([p for p in list(getattr(team, "roster", None) or []) if _healthy(p) and _bucket(p) == bucket])
        if have >= need:
            continue
        pool = [p for p in list(getattr(team, "ahl_roster", None) or []) if _healthy(p) and _bucket(p) == bucket]
        pool.sort(key=lambda p: (bool(player_holds_nhl_spc(p)), _player_ovr(p)), reverse=True)
        for up in pool[: need - have]:
            _call_up(team, up)
            _log_move(session, team, up, None, "recalled", 0.0)
            moves += 1
    return moves


WAIVED_STAYS_DOWN_DAYS = 28


def _mark_waived(session: Any, p: Any) -> None:
    p.cpu_waived_mark = [int(getattr(session, "season_calendar_year", 0) or 0), int(getattr(session, "calendar_cursor", 0) or 0)]


def _just_waived(session: Any, p: Any) -> bool:
    """He cleared a few weeks ago: calling him up only to waive him again sent one man
    through waivers five times in a month. Injury cover (_fix_composition) still may."""
    mark = getattr(p, "cpu_waived_mark", None)
    if not mark or int(mark[0]) != int(getattr(session, "season_calendar_year", 0) or 0):
        return False
    return 0 <= int(getattr(session, "calendar_cursor", 0) or 0) - int(mark[1]) < WAIVED_STAYS_DOWN_DAYS


SWAP_SETTLES_DAYS = 21


def _mark_swap(session: Any, *players: Any) -> None:
    for p in players:
        if p is not None:
            p.cpu_swap_mark = [int(getattr(session, "season_calendar_year", 0) or 0), int(getattr(session, "calendar_cursor", 0) or 0)]


def _just_swapped(session: Any, p: Any) -> bool:
    """He changed places with a team-mate in the last three weeks. Two equal defencemen
    traded one job back and forth every four days, all winter."""
    mark = getattr(p, "cpu_swap_mark", None)
    if not mark or int(mark[0]) != int(getattr(session, "season_calendar_year", 0) or 0):
        return False
    return 0 <= int(getattr(session, "calendar_cursor", 0) or 0) - int(mark[1]) < SWAP_SETTLES_DAYS


def _clear_upgrade(up: Any, down: Any) -> bool:
    """The farmhand is so much better that no club would keep the other one up.

    Nearly every regular of 23 or under counts as protected from waivers, which let a 74
    hold a spot all season while a 94 played in the AHL.
    """
    from services.contract_economy import _player_ovr, has_nmc  # noqa: WPS433

    gap = _player_ovr(up) - _player_ovr(down)
    # A man past his growing years is replaceable: four points better is enough for a depth
    # player, six for anybody (an 89 sat in the AHL behind an 82 all season). He is offered
    # in a trade before he goes on the wire.
    if gap >= 4.0 and _age(down) >= 26 and _player_ovr(up) >= 74 and not has_nmc(down):
        if _player_ovr(down) < 80 or gap >= 6.0:
            return True
    if gap < CLEAR_UPGRADE_GAP or _player_ovr(up) < 80 or has_nmc(down):
        return False
    if _age(down) <= 25 and _ceiling(down) >= 82.0 and (_player_ovr(down) >= 80 or _ceiling(down) >= _player_ovr(up)):
        return False  # somebody claims him for nothing; a real club trades him or sits him
    # Still not worth losing somebody who projects past the player coming up.
    return _age(down) > 23 or _ceiling(down) <= _player_ovr(up) + 1.0


def _team_moves(session: Any, team: Any, league: Any) -> int:
    from app.sim_engine.trades.lineup_impact import roster_delta, team_players  # noqa: WPS433
    from app.sim_engine.trades.trade_asset import player_holds_nhl_spc  # noqa: WPS433
    from services.roster_compliance import ACTIVE_ROSTER_MAX  # noqa: WPS433
    from services.roster_transactions import active_roster  # noqa: WPS433
    from services.contract_economy import _player_ovr, is_core_player_protected, is_waiver_exempt, sync_team_cap_fields, validate_contract_slots  # noqa: WPS433

    moves = _fix_composition(session, team, league)
    tried: set = set()
    # A junior who turns pro in midseason starts to count against the 50 contracts: make room for him.
    from services.contract_economy import CONTRACT_SLOTS_LIMIT, _count_team_contract_slots, _cpu_free_contract_slot  # noqa: WPS433

    for _ in range(max(0, min(6, _count_team_contract_slots(team) - CONTRACT_SLOTS_LIMIT))):
        if not _cpu_free_contract_slot(team, 99.0):
            break
    # A man on an AHL-only deal who has become an NHL player gets an NHL contract when he comes up.
    slot_free = bool(validate_contract_slots(team, league, additional=1).get("ok"))
    while moves < MAX_MOVES_PER_TEAM + 2:
        nhl = [p for p in list(getattr(team, "roster", None) or []) if _healthy(p)]
        ahl = [p for p in list(getattr(team, "ahl_roster", None) or []) if _healthy(p) and (player_holds_nhl_spc(p) or (_player_ovr(p) >= 78.0 and slot_free)) and id(p) not in tried and not _just_waived(session, p)]
        juniors = [
            p for p in list(getattr(team, "prospect_pool", None) or [])
            if _prospect_pool_callup_eligible(session, p, nhl, tried)
        ]
        if not (ahl or juniors) or not nhl:
            return moves
        best: Optional[tuple] = None
        base = team_players(team)
        open_spot = len(active_roster(team)) < ACTIVE_ROSTER_MAX
        # Rating + form: AHL production and in-season jumps count, and so does a
        # slumping NHL regular. Ratings alone never rewarded a hot farmhand.
        cand = sorted(ahl + juniors, key=lambda p: _value(session, p, nhl=False)[0], reverse=True)[:10]
        devp = _devp_rules(team)
        for up in cand:
            b = _bucket(up)
            up_val, why = _value(session, up, nhl=False)
            # Development personality: a patient club wants a clearer edge before it
            # pulls a 20-or-under kid out of a top-line AHL/junior role.
            if _age(up) <= 20:
                up_val -= float(devp.get("young_penalty", 0.0))
            same = sorted([p for p in nhl if _bucket(p) == b], key=lambda p: _value(session, p, nhl=True)[0])
            if not same:
                continue
            # An open spot costs nobody his job: a club at 22 used to leave a better man in the AHL.
            if open_spot and up_val > _value(session, same[0], nhl=True)[0] + 1.0 and _cap_fits_alone(team, league, up):
                best = (99.0, up, None, True, why, max(0.0, roster_delta(team, add=[up], remove=[], base=base)))
                break
            # With spares at the other position, one of them can make room instead.
            other = [p for p in nhl if _bucket(p) in ("F", "D") and _bucket(p) != b]
            if b in ("F", "D") and len(other) > (7 if b == "F" else 13):
                same = same[:4] + sorted(other, key=lambda p: _value(session, p, nhl=True)[0])[:1]
            # Weakest few at the position (rating + form) are the candidates to go down.
            # Further up the list only a clear upgrade counts (it also finds the salary to match).
            for rank, down in enumerate(same[:5] + [p for p in same[5:] if _clear_upgrade(up, p)]):
                down_val = _value(session, down, nhl=True)[0]
                form_driven = bool(why) and _player_ovr(up) <= _player_ovr(down)
                if up_val <= down_val + (1.0 if form_driven else 0.0):
                    continue
                exempt = is_waiver_exempt(down, team, league)
                if id(down) in tried:
                    continue  # he came up in this same pass
                gap = _player_ovr(up) - _player_ovr(down)
                if gap < -2.0:
                    continue  # a hot month in the AHL does not make a 72 better than a 76
                if gap < 3.0 and (_just_swapped(session, up) or _just_swapped(session, down)):
                    continue
                clear = _clear_upgrade(up, down)
                if rank >= 3 and not clear:
                    continue
                if not exempt and not clear:
                    try:
                        if is_core_player_protected(down, team, league) or _player_ovr(down) >= 80:
                            continue
                    except Exception:
                        continue
                gain = roster_delta(team, add=[up], remove=[down], base=base)
                bar = MIN_GAIN_EXEMPT if exempt else MIN_GAIN_WAIVERS
                if clear or (exempt and gap >= 4.0):
                    bar = -0.0005  # a fourth-liner barely moves the team score, but he is still the better player
                if form_driven:
                    # The lineup model only sees ratings; a form call-up only has to
                    # not hurt it much, and never costs a waiver claim.
                    if not exempt:
                        continue
                    bar = -0.003
                if gain < bar or not _cap_fits(team, league, up, down):
                    continue
                score = gain + 0.001 * (up_val - down_val)
                if best is None or score > best[0]:
                    best = (score, up, down, exempt, why, gain)
        if best is None:
            return moves
        _score, up, down, exempt, why, gain = best
        tried.add(id(down))  # and nobody bounces straight back
        if down is None:
            method = "recalled"
        elif exempt:
            _send_down(team, down)
            method = "assigned"
        else:
            from services.waivers import place_on_waivers  # noqa: WPS433

            res = place_on_waivers(session, team, down, reason="cpu_roster_move", manual=False)
            if not res.get("ok"):
                continue  # the next man may make way instead: the call-up stays a candidate
            method = "traded" if res.get("traded") else "waived"
            if method == "waived":
                _mark_waived(session, down)
        tried.add(id(up))
        _mark_swap(session, up, down)
        if any(p is up for p in list(getattr(team, "prospect_pool", None) or [])):
            _call_up_from_pool(team, up)
        else:
            _call_up(team, up)
        try:
            sync_team_cap_fields(team, league)
        except Exception:
            _log.debug("cap sync failed", exc_info=True)
        _log_move(session, team, up, down, method, gain, why)
        moves += 1
    return moves


def _dressable(team: Any) -> List[Any]:
    return [p for p in list(getattr(team, "roster", None) or [])
            if _healthy(p) and not getattr(p, "in_minors", False) and not getattr(p, "is_buried", False)]


def _emergency_recalls(session: Any, team: Any) -> int:
    """NHL emergency recall: a club too hurt to dress 18 skaters and two goalies gets AHL
    cover even at the cap or the 23-man limit. The extra men go back once it is healthy."""
    from app.sim_engine.trades.trade_asset import player_holds_nhl_spc  # noqa: WPS433
    from services.contract_economy import _player_ovr  # noqa: WPS433

    moves = 0
    for group, need in (("FD", 18), ("G", 2)):
        have = [p for p in _dressable(team) if _bucket(p) in group]
        extra = sorted([p for p in have if getattr(p, "emergency_recall", False)], key=_player_ovr)
        for p in extra[: max(0, len(have) - need)]:
            _send_down(team, p)
            _log_move(session, team, p, None, "emergency_returned", 0.0)
            moves += 1
        for _ in range(need - len(have)):
            able = [_bucket(p) for p in _dressable(team)]
            want = "G" if group == "G" else ("D" if able.count("D") < 6 else "F")
            pool = [p for p in list(getattr(team, "ahl_roster", None) or [])
                    if _healthy(p) and _bucket(p) in group and player_holds_nhl_spc(p)]
            if not pool:
                break
            up = max(pool, key=lambda p: (_bucket(p) == want, _player_ovr(p)))
            _call_up(team, up)
            up.emergency_recall = True
            _log_move(session, team, up, None, "emergency_recall", 0.0)
            moves += 1
    return moves


def end_emergency_recalls(session: Any) -> int:
    """Season over: every emergency recall goes back to the farm and counts normally again."""
    moves = 0
    for team in list(getattr(getattr(getattr(session, "sim", None), "league", None), "teams", None) or []):
        for p in [p for p in list(getattr(team, "roster", None) or []) if getattr(p, "emergency_recall", False)]:
            _send_down(team, p)
            moves += 1
    return moves


def _keep_to_roster_limit(session: Any, team: Any) -> int:
    """No CPU club carries more than 23: the hurt go on injured reserve, then a spare goes down.

    Only an emergency recall may sit above the limit, and only when nobody can go on IR.
    """
    from services.roster_compliance import ACTIVE_ROSTER_MAX  # noqa: WPS433
    from services.roster_transactions import _ir_candidate, active_roster, make_room, place_on_ir  # noqa: WPS433

    league = getattr(getattr(session, "sim", None), "league", None)
    moves = 0
    for _ in range(5):
        active = active_roster(team)
        if len(active) <= ACTIVE_ROSTER_MAX:
            break
        hurt = _ir_candidate(team, 1)
        if hurt is not None:
            place_on_ir(team, hurt, league)
        elif len(active) - sum(1 for p in active if getattr(p, "emergency_recall", False)) <= ACTIVE_ROSTER_MAX:
            break
        elif not make_room(session, team)[1]:
            break
        moves += 1
    return moves


def _cover_short_benches(session: Any) -> int:
    """Between the regular passes: a CPU club that can't dress 18 skaters or two goalies recalls today."""
    league = getattr(getattr(session, "sim", None), "league", None)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    moves = 0
    for team in list(getattr(league, "teams", None) or []):
        if _tid(team) == user_tid:
            for p in list(getattr(team, "roster", None) or []):
                if getattr(p, "emergency_recall", False):
                    p.emergency_recall = False  # arrived by trade: counts like anyone else here
            continue
        able = [_bucket(p) for p in _dressable(team)]
        short = len(able) - able.count("G") < 18 or able.count("G") < 2
        try:
            if short:
                moves += _fix_composition(session, team, league)
            if short or any(getattr(p, "emergency_recall", False) for p in list(getattr(team, "roster", None) or [])):
                moves += _emergency_recalls(session, team)
            moves += _keep_to_roster_limit(session, team)
        except Exception:
            _log.exception("short bench cover failed for %s", _tid(team))
    return moves


def run_cpu_roster_moves(session: Any, *, force: bool = False) -> Dict[str, Any]:
    """In-season, every few days: CPU clubs recall AHL players who'd improve the lineup."""
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase not in ("regular", "playoffs") and not force:
        return {"moves": 0}
    day = int(getattr(session, "calendar_cursor", 0) or 0)
    last = int(getattr(session, "_cpu_roster_moves_day", -99) or -99)
    if not force and 0 <= day - last < RUN_EVERY_DAYS:
        if phase == "regular":
            try:
                from services.contract_economy import fix_clubs_over_cap  # noqa: WPS433

                fix_clubs_over_cap(session)  # cap compliance is a daily rule, not a weekly one
            except Exception:
                _log.exception("daily cap check failed")
        return {"moves": _cover_short_benches(session)}
    session._cpu_roster_moves_day = day
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return {"moves": 0}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    total = 0
    # Weekly: clubs under the salary floor take on contracts capped-out clubs want gone.
    floor_trades = 0
    _floor_gap = day - int(getattr(session, "_cpu_cap_floor_day", -99) or -99)
    if force or _floor_gap >= 7 or _floor_gap < 0:  # < 0: last season's stamp
        session._cpu_cap_floor_day = day
        try:
            from services.contract_economy import reach_cap_floor  # noqa: WPS433

            floor_trades = reach_cap_floor(session, passes=3)  # until nobody finds another deal: one a week left clubs $15M short
        except Exception:
            _log.exception("cap floor pass failed")
        # Clubs with room sell it to cap-strapped contenders for picks, up to the deadline.
        try:
            from services.contract_economy import run_cpu_cap_space_broker_pass  # noqa: WPS433
            from services.franchise_sim import _calendar_trade_deadline_index  # noqa: WPS433

            deadline = _calendar_trade_deadline_index(session)
            if phase == "regular" and (deadline is None or day <= int(deadline)):
                floor_trades += int(run_cpu_cap_space_broker_pass(session).get("count") or 0)
        except Exception:
            _log.exception("cap space broker pass failed")
        try:
            from services.contract_economy import fix_clubs_over_cap, open_contract_slots, sign_leftover_free_agents  # noqa: WPS433

            if phase == "regular":
                open_contract_slots(session)
                fix_clubs_over_cap(session)
                sign_leftover_free_agents(session)
        except Exception:
            _log.exception("leftover free agent pass failed")
    for team in list(getattr(league, "teams", None) or []):
        if _tid(team) == user_tid:
            continue
        try:
            total += _team_moves(session, team, league)
        except Exception:
            _log.exception("cpu roster moves failed for %s", _tid(team))
    total += _cover_short_benches(session)
    return {"moves": total, "cap_floor_trades": floor_trades}
