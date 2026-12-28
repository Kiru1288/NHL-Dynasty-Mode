"""Computer-run clubs behave like clubs: labels, dumps, vetoes, injured stars, waivers."""
from types import SimpleNamespace as NS

import pytest

import services.contract_economy as ce
import services.cpu_roster_moves as M
import services.franchise_sim as fs
from app.sim_engine.trades import cpu_trade_proposer as CP


def _p(name, pos="C", age=27, ovr=80, pot=80, hit=2.0, years=2):
    return NS(id=name, position=pos, age=age, ovr_=ovr, pot_=pot, identity=NS(name=name, age=age, position=pos),
              contract={"type": "STANDARD", "cap_hit_m": hit, "aav_m": hit, "years_remaining": years, "is_nhl_spc": True})


@pytest.fixture(autouse=True)
def _ratings(monkeypatch):
    monkeypatch.setattr(CP, "_player_ovr", lambda p: float(p.ovr_))
    monkeypatch.setattr(CP, "_player_potential_ovr", lambda p: float(p.pot_))
    monkeypatch.setattr(CP, "_player_pos_bucket", lambda p: "goalie" if p.position == "G" else "defense" if p.position == "D" else "forward")
    monkeypatch.setattr(ce, "_player_ovr", lambda p: float(p.ovr_))
    monkeypatch.setattr(ce, "_position_bucket", lambda p: p.position)


def _club(tid, roster, window="emerging", odds=0.5):
    return NS(team_id=tid, roster=list(roster), ahl_roster=[], echl_roster=[], prospect_pool=[], gm_window=window, playoff_odds=odds)


def _send(p, frm):
    return {"type": "player", "id": p.id, "team": frm}


def _pick(rnd, frm):
    return {"type": "pick", "id": f"2028-round{rnd}-{frm}", "team": frm}


def test_a_rebuilder_does_not_buy_a_forty_year_old_with_its_future():
    vet, kid = _p("vet", age=40, ovr=87, years=1), _p("kid", "D", 20, 82, 86)
    teams = {"A": _club("A", [vet], "contender"), "B": _club("B", [kid], "rebuild", 0.1)}
    assert CP.cpu_trade_veto({"B": [_send(vet, "A")], "A": [_send(kid, "B")]}, teams)
    # a contender may, but only for a real step up right now
    teams["B"].gm_window = "contender"
    assert CP.cpu_trade_veto({"B": [_send(vet, "A")], "A": [_send(kid, "B")]}, teams)
    teams["A"].roster, teams["A"].gm_window = [_p("vet", age=34, ovr=90, years=1)], "emerging"
    assert not CP.cpu_trade_veto({"B": [_send(vet, "A")], "A": [_send(kid, "B")]}, teams)


def test_a_first_round_pick_counts_as_the_future():
    vet = _p("vet", age=34, ovr=85, years=1)
    teams = {"A": _club("A", [vet]), "B": _club("B", [], "rebuild", 0.1)}
    assert CP.cpu_trade_veto({"B": [_send(vet, "A")], "A": [_pick(1, "B")]}, teams)
    assert not CP.cpu_trade_veto({"B": [_send(vet, "A")], "A": [_pick(4, "B")]}, teams)


def test_goalie_deals_leave_both_clubs_with_a_sane_crease():
    g1, g2, g3 = _p("g1", "G", ovr=88), _p("g2", "G", ovr=84), _p("g3", "G", ovr=83)
    kid = _p("kid", age=21, ovr=75, pot=82)
    stacked = {"A": _club("A", [g3, _p("a2", "G", ovr=83)]), "B": _club("B", [g1, g2, kid])}
    assert "two NHL goalies" in CP.cpu_trade_veto({"B": [_send(g3, "A")], "A": [_send(kid, "B")]}, stacked)
    thin = {"A": _club("A", [g1, _p("b", "G", ovr=70)]), "B": _club("B", [kid])}
    assert "starter" in CP.cpu_trade_veto({"B": [_send(g1, "A")], "A": [_send(kid, "B")]}, thin)


def test_a_playoff_club_keeps_its_key_players_in_season():
    star, kid = _p("star", ovr=87), _p("kid", age=20, ovr=72, pot=88)
    teams = {"A": _club("A", [star], "contender", 0.9), "B": _club("B", [kid], "rebuild", 0.1)}
    pkg = {"B": [_send(star, "A")], "A": [_send(kid, "B")]}
    assert CP.cpu_trade_veto(pkg, teams)
    assert not CP.cpu_trade_veto(pkg, teams, offseason=True)
    assert not CP.cpu_trade_veto(pkg, teams, motive="demand_resolution")


def test_a_slow_start_does_not_turn_a_good_club_into_a_rebuilder(monkeypatch):
    teams = {str(i): NS(team_id=str(i), roster=[_p(f"{i}_{k}", "C" if k < 12 else "D" if k < 18 else "G", ovr=78 + i) for k in range(20)]) for i in range(10)}
    pct = {str(i): 0.55 for i in range(10)}
    pct["9"] = 0.45  # the best roster, a poor twenty games
    monkeypatch.setattr(fs, "_team_record_snapshot_for_direction", lambda s, t: {"gp": gp, "pts_pct": pct[t]})
    gp = 20.0
    look = fs._club_outlooks(NS(team_by_id=teams))
    assert fs._club_window(look["9"]["rel"], "") != "rebuild"
    assert fs._club_window(look["0"]["rel"], "") == "rebuild"
    assert look["9"]["odds"] > look["0"]["odds"]
    gp, pct["9"] = 70.0, 0.38  # by March the standings are the truth
    assert fs._club_window(fs._club_outlooks(NS(team_by_id=teams))["9"]["rel"], "") == "rebuild"


def test_cpu_club_keeps_room_for_the_star_on_injured_reserve(monkeypatch):
    from app.sim_engine.economy import cap_engine as cap

    star = _p("star", ovr=92, hit=9.0)
    star.on_ir, star.injury_games_remaining = True, 10
    team = _club("A", [star, _p("x", hit=60.0)])
    league = NS(teams=[team], _franchise_user_team_id="U")
    cpu = cap.calculate_team_cap_snapshot(team, league)
    league._franchise_user_team_id = "A"
    user = cap.calculate_team_cap_snapshot(team, league)
    assert user["usableCapSpace"] - cpu["usableCapSpace"] == pytest.approx(9.0, abs=0.01)
    star.injury_games_remaining = 200  # gone for the year: the room is real
    league._franchise_user_team_id = "U"
    assert cap.calculate_team_cap_snapshot(team, league)["usableCapSpace"] == pytest.approx(user["usableCapSpace"], abs=0.01)


def test_nobody_waives_a_good_young_player_for_a_farmhand(monkeypatch):
    monkeypatch.setattr(ce, "_player_potential", lambda p: float(p.pot_))
    up = _p("up", "D", 27, 92, 92)
    assert not M._clear_upgrade(up, _p("kid", "D", 24, 82, 85))
    assert M._clear_upgrade(up, _p("vet", "D", 31, 78, 78))


def test_the_future_is_not_spent_on_depth():
    depth, star, gem = _p("depth", age=26, ovr=81, pot=81), _p("star", age=27, ovr=90), _p("gem", age=20, ovr=80, pot=91)
    teams = {"A": _club("A", [depth, star]), "B": _club("B", [gem], "contender")}
    assert CP.cpu_trade_veto({"B": [_send(depth, "A")], "A": [_pick(1, "B")]}, teams)
    assert CP.cpu_trade_veto({"B": [_send(depth, "A")], "A": [_send(gem, "B")]}, teams)
    assert not CP.cpu_trade_veto({"B": [_send(star, "A")], "A": [_send(gem, "B")]}, teams)


def test_a_salary_dump_does_not_cost_a_first(monkeypatch):
    import app.sim_engine.trades.trade_value as tv

    bad, seller = _p("bad", "D", 33, 74, 74, 4.5, 4), None
    seller, buyer = _club("A", [bad]), _club("B", [])
    reg = {f"2028-round{r}-A": {"pick_id": f"2028-round{r}-A", "round": r, "year": 2028} for r in range(1, 8)}
    league = NS(teams=[seller, buyer], draft_pick_registry=reg)
    monkeypatch.setattr(tv, "evaluate_player_asset_value", lambda *a, **k: {"total": worth})
    monkeypatch.setattr(tv, "evaluate_pick_asset_value", lambda row, *a, **k: {"total": 320.0 / 2 ** (row["round"] - 1)})
    monkeypatch.setattr(ce, "_select_team_trade_pick", lambda t, l, min_round, max_round, **k: dict(reg[f"2028-round{min_round}-A"]))
    pkg = {"B": [_send(bad, "A"), {**_pick(1, "A"), "round": 1}], "A": []}
    worth = -52.0
    assert [a["round"] for a in ce._fair_dump_price(seller, buyer, league, {}, pkg)["B"] if a["type"] == "pick"] == [3]
    worth = 60.0  # other clubs want him: next to nothing goes along with him
    assert [a["round"] for a in ce._fair_dump_price(seller, buyer, league, {}, pkg)["B"] if a["type"] == "pick"] == [5]


def test_a_club_under_the_floor_pays_for_a_useful_player(monkeypatch):
    import app.sim_engine.trades.trade_value as tv

    good = _p("good", "C", 28, 82, 82, 5.0, 2)
    seller, buyer = _club("A", [good]), _club("B", [])
    reg = {f"2028-round{r}-B": {"pick_id": f"2028-round{r}-B", "round": r, "year": 2028} for r in range(1, 8)}
    league = NS(teams=[seller, buyer], draft_pick_registry=reg)
    worth = 30.0
    monkeypatch.setattr(tv, "evaluate_player_asset_value", lambda *a, **k: {"total": worth})
    monkeypatch.setattr(tv, "evaluate_pick_asset_value", lambda row, *a, **k: {"total": 120.0 / 2 ** (row["round"] - 1)})
    monkeypatch.setattr(ce, "_select_team_trade_pick", lambda t, l, min_round, max_round, exclude_ids=(): None if f"2028-round{min_round}-B" in (exclude_ids or ()) else dict(reg[f"2028-round{min_round}-B"]))
    pkg = ce._floor_club_buys(seller, buyer, {"player_ref": good}, league, 2027)
    assert [a["round"] for a in pkg["A"]] == [3] and [a["type"] for a in pkg["B"]] == ["player"]
    worth = 150.0  # too good for any pick it can offer: no sale
    with pytest.raises(ValueError):
        ce._floor_club_buys(seller, buyer, {"player_ref": good}, league, 2027)
    worth = -10.0  # a bad contract is still a dump, not a purchase
    assert ce._floor_club_buys(seller, buyer, {"player_ref": good}, league, 2027) is None


def test_injured_reserve_pay_counts_toward_the_salary_floor():
    from app.sim_engine.economy import cap_engine as cap

    hurt = _p("hurt", ovr=88, hit=12.0)
    team = _club("A", [hurt, _p("x", hit=70.0)])
    league = NS(teams=[team], _franchise_user_team_id="U")
    healthy = cap.calculate_team_cap_snapshot(team, league)["floorSpace"]
    hurt.on_ir, hurt.injury_games_remaining = True, 30
    assert cap.calculate_team_cap_snapshot(team, league)["floorSpace"] == pytest.approx(healthy, abs=0.01)


def test_a_fire_sale_cannot_leave_a_club_far_under_the_floor():
    from app.sim_engine.economy import cap_engine as cap

    a, b = _club("A", [_p("big", hit=9.0), _p("x", hit=70.0)]), _club("B", [_p("y", hit=70.0)])
    league = NS(teams=[a, b], _franchise_user_team_id="U")
    room = cap.calculate_team_cap_snapshot(a, league)["floorSpace"]
    a.roster[1].contract.update(cap_hit_m=70.0 - room, aav_m=70.0 - room)  # exactly at the floor
    assert CP._drops_under_floor({"B": [_send(a.roster[0], "A")], "A": []}, {"A": a, "B": b}, league)
    a.roster[0].contract.update(cap_hit_m=2.0, aav_m=2.0)
    a.roster[1].contract.update(cap_hit_m=77.0 - room, aav_m=77.0 - room)
    assert not CP._drops_under_floor({"B": [_send(a.roster[0], "A")], "A": []}, {"A": a, "B": b}, league)


def test_a_disgruntled_goalie_still_needs_a_club_with_a_use_for_him():
    want_out, b1, b2 = _p("w", "G", 37, 81), _p("b1", "G", ovr=93), _p("b2", "G", ovr=82)
    teams = {"A": _club("A", [want_out]), "B": _club("B", [b1, b2])}
    pkg = {"B": [_send(want_out, "A")], "A": []}
    assert "two NHL goalies" in CP.cpu_trade_veto(pkg, teams, motive="demand_resolution")
    teams["B"].roster = [b1]
    assert not CP.cpu_trade_veto(pkg, teams, motive="demand_resolution")


def test_a_club_over_23_puts_the_hurt_on_injured_reserve(monkeypatch):
    import services.roster_transactions as rt

    team = _club("A", [_p(str(i)) for i in range(24)])
    hurt = team.roster[3]
    monkeypatch.setattr(rt, "active_roster", lambda t: [p for p in t.roster if not getattr(p, "on_ir", False)])
    monkeypatch.setattr(rt, "_ir_candidate", lambda t, n: None if getattr(hurt, "on_ir", False) else hurt)
    monkeypatch.setattr(rt, "_sync_cap", lambda *a: None)
    session = NS(sim=NS(league=NS(teams=[team])))
    assert M._keep_to_roster_limit(session, team) == 1 and hurt.on_ir
    assert M._keep_to_roster_limit(session, team) == 0


def test_a_losing_club_may_sell_its_rentals_but_not_the_whole_payroll():
    from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot

    rental, term, rest = _p("rental", hit=8.0, years=1), _p("term", hit=8.0, years=3), _p("rest", hit=40.0, years=3)
    a, b = _club("A", [rental, term, rest], "rebuild"), _club("B", [_p("y", hit=70.0)])
    league = NS(teams=[a, b], _franchise_user_team_id="U")
    room = calculate_team_cap_snapshot(a, league)["floorSpace"]
    rest.contract.update(cap_hit_m=42.0 - room, aav_m=42.0 - room)  # $2M over the floor
    teams = {"A": a, "B": b}
    assert not CP._drops_under_floor({"B": [_send(rental, "A")], "A": []}, teams, league)
    assert CP._drops_under_floor({"B": [_send(term, "A")], "A": []}, teams, league)
    rest.contract.update(cap_hit_m=36.0 - room, aav_m=36.0 - room)  # already $4M short
    assert CP._drops_under_floor({"B": [_send(rental, "A")], "A": []}, teams, league)


def test_the_face_of_the_franchise_goes_only_for_his_equal():
    kid, vet, peer = _p("kid", "D", 19, 95, 99), _p("vet", age=30, ovr=93, pot=93), _p("peer", age=23, ovr=95, pot=98)
    teams = {"A": _club("A", [kid]), "B": _club("B", [vet, peer], "contender")}
    assert "face of the franchise" in CP.cpu_trade_veto({"B": [_send(kid, "A")], "A": [_send(vet, "B")]}, teams, offseason=True)
    assert not CP.cpu_trade_veto({"B": [_send(kid, "A")], "A": [_send(peer, "B")]}, teams, offseason=True)
    # the user may run his own club as badly as he likes
    assert not CP.cpu_trade_veto({"B": [_send(kid, "A")], "A": [_send(vet, "B")]}, teams, offseason=True, skip_team_id="A")


def test_hopes_are_worth_less_when_they_buy_a_proven_young_star():
    from app.sim_engine.trades import trade_evaluator as te
    from app.sim_engine.trades.trade_asset import normalize_trade_package

    star, vet, raw = _p("star", age=21, ovr=87, pot=92), _p("vet", age=31, ovr=87, pot=87), _p("raw", age=18, ovr=70, pot=92)
    teams = {"A": _club("A", [star, vet]), "B": _club("B", []), }
    teams["B"].prospect_pool = [raw]

    def cost(sold):
        pkg = normalize_trade_package({"B": [_send(sold, "A")], "A": [_send(raw, "B")]}, team_by_id=teams)
        val = {"outgoing": [{"asset_id": sold.id, "total": 200.0}], "incoming": [{"asset_id": "raw", "total": 200.0}], "outgoing_total": 200.0}
        return te._hope_discount("A", pkg, teams, val)

    assert cost(star) > 60.0
    assert cost(vet) == 0.0  # veterans still go for futures


@pytest.mark.parametrize("age,years,games,low,high", [(20, 1, 20, 0.02, 0.2), (30, 1, 82, 0.85, 0.95), (28, 5, 20, 0.02, 0.2)])
def test_an_injury_costs_only_the_season_he_misses(age, years, games, low, high):
    from app.sim_engine.trades import trade_value as tv

    p = NS(injury_games_remaining=games, is_injured=True)
    pct = tv._injury_value_pct(p, window="contender", league=NS(_cpu_standings_snapshot={"x": {"gp": 82}}), years=years,
                               deadline_phase=0.0, context={"calendar_cursor": 0, "regular_season_last_index": 192}, age=age)
    assert low <= pct <= high


def test_winning_does_not_make_other_gms_harder_to_deal_with():
    from app.sim_engine.trades import trade_market_adaptive as tma

    league = NS(_user_dominance=1.0, _user_recent_cups=2)
    assert tma.league_heat(league, day=50) == 0.0
    assert tma.rubber_band_accept_bump(league, NS(gm_window="contender"), "A", day=50) == 0.0


def test_a_clearly_better_farmhand_beats_a_replaceable_veteran():
    from services import cpu_roster_moves as crm

    assert crm._clear_upgrade(_p("kid", age=23, ovr=80, pot=84), _p("vet", age=30, ovr=74, pot=74))
    assert not crm._clear_upgrade(_p("kid", age=23, ovr=76, pot=84), _p("vet", age=30, ovr=74, pot=74))


def test_one_star_does_not_buy_two():
    from app.sim_engine.trades import trade_evaluator as te
    from app.sim_engine.trades.trade_value import effective_package_total as ept

    row = lambda v: {"asset_id": str(v), "total": v}
    book = {"U": {}, "B": {"outgoing": [row(757.0), row(857.0)], "incoming": [row(1400.0)], "incoming_raw_total": 1400.0, "outgoing_raw_total": 1614.0}}
    assert te._more_stars_out_than_in(book, "U")
    book["B"]["incoming_raw_total"] = 1700.0
    assert not te._more_stars_out_than_in(book, "U")
    # what comes back is still discounted as a bundle; what a club loses is not
    assert ept([857.0, 757.0]) < 1000 < 1450 < ept([857.0, 757.0], giving=True)


def test_a_free_agent_signed_today_has_no_trade_value_yet():
    from app.sim_engine.trades import trade_evaluator as te
    from app.sim_engine.trades.trade_asset import normalize_trade_package

    fa = _p("fa", age=30, ovr=84, pot=84)
    fa.fa_signed_mark = {"team_id": "U", "season": 2027, "day": 0}
    teams = {"U": _club("U", [fa]), "B": _club("B", [])}
    pkg = normalize_trade_package({"B": [_send(fa, "U")], "U": []}, team_by_id=teams)
    val = {"incoming": [{"asset_id": "fa", "total": 100.0}]}

    def cut(season, day):
        return te._fresh_signing_discount("B", pkg, teams, val, None, {"season_year": season, "calendar_cursor": day}, "U")[0]

    assert cut(2026, 200) == 85.0  # same summer
    assert 0 < cut(2027, 30) < 85.0
    assert cut(2027, 60) == 0.0 and cut(2028, 0) == 0.0


def test_an_offer_sheet_is_matched_when_he_is_worth_more_than_the_picks(monkeypatch):
    import services.contract_economy as ce

    monkeypatch.setattr(ce, "can_sign_player", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(ce, "validate_contract_slots", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(ce, "compute_market_value", lambda *a, **k: 8.0)
    kid, team = _p("kid", age=22, ovr=88, pot=95), _club("A", [])
    sheet = {"aav_m": 12.0, "years": 5, "compensation_rounds": [1, 1, 2, 3]}
    monkeypatch.setattr(ce, "offer_sheet_trade_off", lambda *a, **k: (900.0, 400.0))
    assert ce.cpu_should_match_offer_sheet(team, kid, sheet, NS(teams=[team]))[0]
    monkeypatch.setattr(ce, "offer_sheet_trade_off", lambda *a, **k: (200.0, 400.0))
    assert not ce.cpu_should_match_offer_sheet(team, kid, sheet, NS(teams=[team]))[0]


def test_a_club_does_not_expose_a_prospect_to_keep_a_fringe_vet(monkeypatch):
    from app.sim_engine.trades import roster_balance as rb

    monkeypatch.setattr(rb, "_ovr", lambda p: float(p.ovr_))
    monkeypatch.setattr(rb, "_is_active", lambda p: True)
    lund, vet, kid = _p("lund", age=22, ovr=80, pot=88), _p("vet", age=31, ovr=82, pot=82), _p("kid", age=24, ovr=75, pot=83)
    assert rb._send_down_order([lund, vet])[0] is vet
    regular = _p("regular", age=20, ovr=83, pot=86)  # exempt, but he plays every night
    assert rb._send_down_order([regular, kid])[0] is kid


def test_men_sent_down_after_a_claim_still_go_through_waivers():
    from app.sim_engine.trades import roster_balance as rb

    lg = NS(_pending_trade_waivers=[])
    rb.queue_waivers_for(lg, [{"team_id": "1", "player_id": "a", "needs_waivers": True}, {"team_id": "1", "player_id": "b", "needs_waivers": False}])
    assert lg._pending_trade_waivers == [{"team_id": "1", "player_id": "a"}]


@pytest.mark.parametrize("phase,reason", [("preseason", "cpu_roster_move"), ("regular", "trade_roster_room")])
def test_a_useful_man_is_sold_before_he_is_waived(monkeypatch, phase, reason):
    import services.waivers as W

    monkeypatch.setattr(ce, "sell_before_waiving", lambda s, t, p: "sold")
    monkeypatch.setattr(W, "has_nmc", lambda p: False, raising=False)
    s = NS(phase=phase, calendar_cursor=0, sim=NS(league=NS(waiver_wire=[])), user_team_id="9")
    assert W.place_on_waivers(s, _club("1", []), _p("x"), reason=reason, manual=False).get("traded")


def test_a_club_only_buys_a_surplus_goalie_who_would_play(monkeypatch):
    monkeypatch.setattr(ce, "_active_roster", lambda t: list(t.roster))
    g = _p("spare", "G", ovr=79)
    assert not ce._has_a_job_for(_club("1", [_p("a", "G", ovr=86), _p("b", "G", ovr=81)]), g)
    assert ce._has_a_job_for(_club("2", [_p("a", "G", ovr=86), _p("b", "G", ovr=72)]), g)


def test_a_contract_signed_in_the_save_is_never_swapped_for_the_old_real_one():
    p = NS(real_nhl_contract=True)
    assert not ce._contract_eligible_for_spotrac_restamp(p, {"source": "qualifying_offer"})
    assert not ce._contract_eligible_for_spotrac_restamp(p, {"source": "rfa_bridge"})
    assert ce._contract_eligible_for_spotrac_restamp(p, {"source": "real_nhl_bundle"})
    assert ce._contract_eligible_for_spotrac_restamp(p, {})


def test_a_man_just_waived_is_not_called_straight_back():
    s, p = NS(season_calendar_year=2027, calendar_cursor=50), _p("yoyo")
    assert not M._just_waived(s, p)
    M._mark_waived(s, p)
    s.calendar_cursor = 60
    assert M._just_waived(s, p)
    s.calendar_cursor = 90
    assert not M._just_waived(s, p)


def test_every_way_out_of_the_summer_plays_the_market_out(monkeypatch):
    import services.franchise_offseason as FO

    ran = []
    monkeypatch.setattr(FO, "advance_free_agency_day", lambda s, days=1, assemble=True: ran.append(days))
    s = NS(offseason_stage="free_agency", season_calendar_year=2026, fa_market_day=39, _fa_book_summer=2025)
    FO._finish_free_agency_market(s)  # last summer's counter does not count
    s._fa_book_summer, s.fa_market_day = 2026, 15
    FO._finish_free_agency_market(s)
    s.fa_market_day = 21
    FO._finish_free_agency_market(s)
    assert ran == [21, 6]


def test_a_released_man_who_signed_elsewhere_keeps_his_new_deal(monkeypatch):
    drop = {}
    monkeypatch.setattr(ce, "_drop_unsigned_from_org_lists", lambda s, should: drop.setdefault("f", should) and {})
    monkeypatch.setattr(ce, "_walks_without_new_deal", lambda p, y: False)
    s = NS(season_calendar_year=2026, july1_contracts_expired=True, resign_phase_outcomes={"kleven": {"phase_status": "released"}})
    ce.release_unresigned_free_agents(s)
    p = _p("kleven")
    assert drop["f"](p)  # let go, no new deal
    p.fa_signed_mark = {"team_id": "3", "season": 2027, "day": 0}
    assert not drop["f"](p)


def test_a_kid_on_his_last_year_is_not_priced_as_a_rental():
    from app.sim_engine.trades.trade_value import _expiry_status

    def man(age, **c):
        return NS(identity=NS(age=age), age=age, contract={"rights_status": "UFA", "expiry_status": "UFA", **c})

    assert _expiry_status(man(20)) == "RFA"  # the cap sheet stamps everyone UFA
    assert _expiry_status(man(24, rights_source="capwages")) == "UFA"  # a real source said so
    assert _expiry_status(man(28)) == "UFA"
    assert _expiry_status(man(29, expiry_status="RFA")) == "UFA"


def test_a_young_regular_with_room_costs_more():
    from app.sim_engine.trades.trade_value import _young_regular_growth as g

    assert g(24, 82, 83) == 1.0 and g(30, 82, 90) == 1.0 and g(21, 82, 90) == 1.0
    assert 1.1 < g(24, 82, 87) < 1.25
    assert g(24, 82, 95) == 1.30 and 1.0 < g(26, 82, 87) < g(25, 82, 87)


def test_a_losing_club_does_not_sell_its_young_star_as_a_rental():
    from app.sim_engine.trades.cpu_trade_proposer import _is_rental

    def man(age, years=1):
        return NS(identity=NS(age=age), age=age, contract={"years_remaining": years, "rights_status": "UFA", "expiry_status": "UFA"})

    assert not _is_rental(man(24)) and _is_rental(man(29)) and not _is_rental(man(29, 3))


def test_a_club_under_the_floor_at_50_contracts_sends_a_farmhand_back(monkeypatch):
    monkeypatch.setattr(ce, "get_team_cap_snapshot_full", lambda t, *a, **k: (
        {"lower_limit_m": 80.0, "floor_payroll_m": 72.0, "usable_cap_space_m": 30.0, "contract_slots_used": 50, "contract_slots_limit": 50}
        if ce._team_id(t) == "B" else
        {"lower_limit_m": 80.0, "floor_payroll_m": 99.0, "usable_cap_space_m": 5.0, "contract_slots_used": 40, "contract_slots_limit": 50}))
    farm = _p("farm", age=25, ovr=66, pot=66, hit=0.9, years=1)
    buried = _p("buried", age=33, ovr=60, pot=60, hit=4.5, years=4)  # his own bad deal stays his
    a, b = _club("A", [_p("n1"), _p("n2")]), _club("B", [])
    b.ahl_roster = [buried, farm]
    cands = [{"player_ref": p, "tradeable": True, "bad_score": 1.0, "overall": 78, "cap_hit_m": 5.0} for p in a.roster]
    monkeypatch.setattr(ce, "identify_cap_casualty_candidates", lambda t, *x, **k: cands if ce._team_id(t) == "A" else [])
    monkeypatch.setattr(ce, "uses_nhl_contract_slot", lambda p: True)
    monkeypatch.setattr(ce, "_cpu_free_contract_slot", lambda *x: False)
    monkeypatch.setattr(ce, "_floor_club_buys", lambda s, by, c, *x: {"B": [{"type": "player", "id": ce._player_id(c["player_ref"]), "team": "A"}], "A": []})
    tried = []

    def deal(league, seller, buyer, package, **k):
        tried.append(package)
        return {"ok": len(tried) == 2, "record": {}}  # the first falls through, the next is asked

    monkeypatch.setattr(ce, "execute_cap_casualty_trade", deal)
    s = NS(sim=NS(league=NS(teams=[a, b])), season_calendar_year=2027, user_team_id="U", phase="preseason", team_by_id={"A": a, "B": b})
    assert ce.run_cpu_cap_floor_pass(s)["count"] == 1 and len(tried) == 2
    assert tried[1]["A"][0]["id"] == ce._player_id(farm)


def test_deadline_day_is_day_zero_not_day_99():
    from app.sim_engine.trades.needs_matcher import _days_left
    from services import gm_powers

    assert _days_left({"days_to_deadline": 0}) == 0 and gm_powers._days_left({"days_to_deadline": 0}) == 0
    assert _days_left({}) == 99 and gm_powers._days_left({"days_to_deadline": None}) == 99
    assert _days_left({"days_to_deadline": 12}) == 12


def test_a_man_already_extended_is_not_a_rental():
    from app.sim_engine.trades.team_assessment import is_rental

    p = _p("vet", age=33, years=1)
    assert is_rental(p)
    p.contract["pending_extension"] = {"years": 2, "aav_m": 5.0}
    assert not is_rental(p)


def test_partial_clause_lists_are_filled_before_the_cpu_market():
    from app.sim_engine.trades.trade_rules import _clause_summary

    p = _p("vet", age=33)
    p.contract.update(ntc_mode="MODIFIED", modified_no_trade_teams=2)
    a, b, c = _club("A", [p]), _club("B", []), _club("C", [])
    for t in (a, b, c):
        t.ahl_roster = []
    assert not any(CP._tradeable_player(p, x) for x in "ABC")
    assert CP._fill_partial_clause_lists(NS(teams=[a, b, c])) == 1
    assert _clause_summary(p)["approved_destinations"] and any(CP._tradeable_player(p, x) for x in "ABC")


def test_injuries_heal_in_the_minors():
    from services.franchise_sim import _heal_farm_players

    p = _p("hurt", age=26)
    p._world_injury_games_remaining = 2
    t = _club("A", [])
    t.ahl_roster, t.echl_roster, t.prospect_pool = [p], [], [p]
    _heal_farm_players(t)
    assert p._world_injury_games_remaining == 1  # once per game, even when he is on two lists
    _heal_farm_players(t)
    assert p._world_injury_games_remaining == 0


def test_two_equal_men_do_not_trade_one_job_all_winter():
    from services import cpu_roster_moves as M

    s = NS(season_calendar_year=2026, calendar_cursor=100)
    p = _p("a", age=24)
    assert not M._just_swapped(s, p)
    M._mark_swap(s, p, None)
    s.calendar_cursor = 110
    assert M._just_swapped(s, p)
    s.calendar_cursor = 125
    assert not M._just_swapped(s, p)


def test_players_heal_over_the_summer():
    from services.franchise_offseason import heal_over_summer

    short, long_ = _p("short", age=26), _p("long", age=26)
    short._world_injury_games_remaining, long_._world_injury_games_remaining = 29, 80
    short.on_ir = True
    t = _club("A", [short, long_])
    t.injured_reserve = [short, long_]
    s = NS(sim=NS(league=NS(teams=[t], free_agents=[])))
    assert heal_over_summer(s) == 1
    assert short._world_injury_games_remaining == 0 and not short.on_ir
    assert long_._world_injury_games_remaining == 15 and t.injured_reserve == [long_]


def test_a_club_only_sells_spare_veterans_to_a_club_under_the_floor(monkeypatch):
    from types import SimpleNamespace as NS

    import services.contract_economy as ce

    def man(pid, pos, age=31, ovr=80.0, hit=3.0):
        return NS(id=pid, pos=pos, age=age, ovr=ovr, hit=hit, retired=False)

    monkeypatch.setattr(ce, "_position_bucket", lambda p: p.pos)
    monkeypatch.setattr(ce, "_player_age", lambda p: p.age)
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "_player_id", lambda p: p.id)
    monkeypatch.setattr(ce, "_player_name", lambda p: p.id)
    monkeypatch.setattr(ce, "player_cap_hit_millions", lambda p: p.hit)
    monkeypatch.setattr(ce, "has_nmc", lambda p: False)
    monkeypatch.setattr(ce, "has_ntc", lambda p: p.id == "ntc")
    monkeypatch.setattr(ce, "can_trade_player", lambda p: (True, ""))
    monkeypatch.setattr(ce, "is_cap_casualty_trade_protected", lambda *a, **k: False)
    six = [man(f"d{i}", "LD" if i % 2 else "RD") for i in range(6)]
    fwd = [man(f"f{i}", "C") for i in range(12)]
    goalies = [man("g1", "G"), man("g2", "G"), man("g3", "G")]
    full = NS(roster=six + fwd + goalies)
    assert ce._fair_priced_veterans(full, None, 2027) == []  # nobody to spare
    full.roster += [man("ntc", "C"), man("kid", "C", age=23), man("star", "C", ovr=90.0)]
    got = {c["player_id"] for c in ce._fair_priced_veterans(full, None, 2027)}
    assert got == {f"f{i}" for i in range(12)}  # forwards only: still six defencemen
