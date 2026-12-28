"""Games abroad: a real home game moves, countrymen lift, legs pay, and the country follows the club."""
from types import SimpleNamespace as NS

import pytest

from services import games_abroad as G


def man(i, land):
    return NS(id=str(i), identity=NS(name=f"Man {i}", nationality=land), psych=NS(morale=0.7), traits=NS())


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(G, "_pop", lambda *a, **k: None)
    lands = ["Sweden", "Sweden", "Finland", "Canada", "Canada"]
    teams = {str(t): NS(team_id=str(t), abbreviation=f"T{t}", city=f"City {t}", name=f"Club {t}", roster=[man(10 * t + i, x) for i, x in enumerate(lands)]) for t in range(6)}
    sched = [NS(day=d, home_id=str(h), away_id=str(a), is_playoff=False) for h in range(6) for k, a in enumerate(x for x in range(6) if x != h) for d in [14 + 3 * ((5 * h + k) % 24)]]
    cal = [{"iso": f"2026-{9 + (d + 14) // 30:02d}-{(d + 14) % 30 + 1:02d}", "tags": []} for d in range(100)]
    return NS(user_team_id="1", team_by_id=teams, schedule=sched, nhl_calendar=cal, calendar_cursor=0, season_calendar_year=2026, session_id="z", phase="preseason", game_results=[])


def play(s, us, them):
    t = s.abroad["trip"]
    s.calendar_cursor = t["day"] - 1
    G.tick(s)
    s.game_results.append({"home_id": t["home_id"], "away_id": t["away_id"], "iso": t["iso"], "day": t["day"], "home_score": us, "away_score": them})
    s.calendar_cursor = t["day"] + 1
    G.tick(s)
    return t


def test_offer_uses_real_home_games_in_three_countries(s):
    G.tick(s)
    spots = s.abroad["offer"]["spots"]
    real = {(g.day, g.home_id, g.away_id) for g in s.schedule}
    assert len({x["country"] for x in spots}) == 3 and all((x["day"], x["home_id"], x["away_id"]) in real and x["home_id"] == "1" for x in spots)


def test_a_trip_moves_the_game_and_wins_a_country(s):
    from app.sim_engine.world import fatigue as wf

    G.tick(s)
    city = s.abroad["offer"]["spots"][0]["city"]
    assert not G.act(s, {"do": "go", "city": city, "plans": ["rest"]})["ok"]
    assert G.act(s, {"do": "go", "city": city, "plans": ["open", "dinner"]})["ok"]
    t = s.abroad["trip"]
    assert G.overlay_for_day(s, t["iso"])["venue"] == t["arena"]
    legs = wf.get_fatigue(s.team_by_id["1"].roster[4])
    t = play(s, 5, 2)
    assert t["status"] == "done" and t["love"] >= 40 and wf.get_fatigue(s.team_by_id["1"].roster[4]) > legs
    fan = man(99, t["country"])
    assert G.ask_multiplier(fan, s.team_by_id["1"]) < 1 and G.pull(fan, s.team_by_id["1"])[1] > 0
    assert G.ask_multiplier(man(98, "Canada"), s.team_by_id["1"]) == 1


def test_no_answer_means_you_stay_home_and_love_fades(s):
    G.tick(s)
    s.calendar_cursor = G.ANSWER
    G.tick(s)
    assert s.abroad["offer"] is None and s.abroad["trip"] is None
    s.abroad["fans"]["1"]["Latvia"] = 50
    s.season_calendar_year, s.calendar_cursor = 2027, 0
    G.tick(s)
    assert s.abroad["fans"]["1"]["Latvia"] == 44


def test_joining_mid_season_waits_for_next_year(s):
    s.calendar_cursor, s.phase = 60, "regular"
    G.tick(s)
    assert s.abroad["offer"] is None and s.abroad["season"] is None
