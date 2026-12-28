"""Mistakes found in the ten-season test and the live-game review stay fixed."""
import threading
import time
from types import SimpleNamespace as NS

from services import foreground, live_details
from services.contract_economy import compute_market_value


def test_two_threads_never_move_the_farm_leagues_at_once():
    inside, worst = [0], [0]

    @foreground.one_at_a_time
    def step():
        inside[0] += 1
        worst[0] = max(worst[0], inside[0])
        time.sleep(0.01)
        inside[0] -= 1

    ts = [threading.Thread(target=step) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert worst[0] == 1


def test_a_page_being_prebuilt_moves_nothing():
    from services.franchise_sim import _sync_prospect_stats_to_calendar

    session = NS(sim=object())
    with foreground.background():
        assert _sync_prospect_stats_to_calendar(session) == 0
    assert vars(session).keys() == {"sim"}


def test_star_prices_stay_under_the_maximum():
    p = NS(ovr=96 / 99.0, overall=96, age=27, position="D", potential=96, ratings={}, season_stats={}, pro_seasons=8, nhl_seasons=8)
    good = NS(**{**vars(p), "ovr": 88 / 99.0, "overall": 88, "potential": 88})
    assert compute_market_value(good) < compute_market_value(p) < 0.18 * 104.0


def test_one_point_is_not_points():
    from app.sim_engine.franchise.state import _fix_plural_possessive as fix

    assert fix("1 points in 10 games") == "1 point in 10 games"
    assert fix("11 points in 1 games") == "11 points in 1 game"
    assert fix("Ottawa Senators's slump") == "Ottawa Senators' slump"


def test_exactly_450_details_and_no_twins():
    rows = live_details.DETAILS
    assert len(rows) == 450 and len({r["line"] for r in rows}) == 450


def test_a_star_never_costs_more_than_the_biggest_real_deals():
    from services import contract_economy as ce

    league = NS(teams=[], salary_cap=140.0, salary_cap_m=140.0)
    star = NS(ovr=97 / 99.0, overall=97, age=28, position="D", potential=97, ratings={}, season_stats={}, pro_seasons=9, nhl_seasons=9)
    top = ce.top_salary_m(star, league)
    assert top < ce.league_max_salary_m(league)
    offer = {"aav_m": top, "years": 1, "context": "ufa"}
    counter = ce.evaluate_contract_offer(star, NS(team_id="1", roster=[]), offer, league, context="ufa").get("counter_offer") or {}
    assert float(counter.get("aav_m") or 0) <= top + 1e-6
