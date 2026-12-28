"""The book on you: looks get read, a change resets them, habits cost interest, a story hides one."""
from types import SimpleNamespace as NS

from services import the_book as B


def _session(monkeypatch, trades=()):
    clubs = {str(i): NS(team_id=str(i), name=f"T{i}", roster=[], coach_rating=72, tactical_systems=None, _user_controlled_systems=True) for i in range(1, 5)}
    gp = {k: 0 for k in clubs}
    monkeypatch.setattr(B, "_gp", lambda s, tid: gp[tid])
    monkeypatch.setattr(B, "_deadline", lambda s: 150)
    monkeypatch.setattr(B, "_coach_changes", lambda *a: None)
    s = NS(user_team_id="1", team_by_id=clubs, season_calendar_year=2027, calendar_cursor=40, phase="regular", session_id="x", schedule=[], sim=NS(league=NS(trade_history=list(trades))))
    return s, gp


def _pick_trade(got):
    a, b = ("1", "2") if got else ("2", "1")
    return {"participating_teams": ["1", "2"], "season_year": 2027, "calendar_day": 10, "moved_players": [], "moved_picks": [{"acquiring_team_id": a, "source_team_id": b}]}


def test_playing_the_same_way_is_read_and_a_change_resets_it(monkeypatch):
    s, gp = _session(monkeypatch)
    B.tick(s)
    for k in gp:
        gp[k] = 40
    B.tick(s)
    book = B.state(s)["looks"]["1"]
    before = book["pp"]["read"]
    assert 20 < before <= 100
    alt = B._alternative(s.team_by_id["1"], "pp")
    s.team_by_id["1"].tactical_systems = {**s.team_by_id["1"].tactical_systems, "pp": alt["opt"]}
    gp["1"] = 41
    B.tick(s)
    assert B.state(s)["looks"]["1"]["pp"]["read"] < before * 0.4
    assert s.team_by_id["1"]._book_fx["pp"] > 1.0 > s.team_by_id["2"]._book_fx["pp"], "the club nobody has read scores more than the others"


def test_a_new_season_starts_mostly_fresh(monkeypatch):
    s, gp = _session(monkeypatch)
    gp.update({k: 60 for k in gp})
    B.tick(s)
    old = B.state(s)["looks"]["1"]["attack"]["read"]
    s.season_calendar_year = 2028
    assert B.state(s)["looks"]["1"]["attack"]["read"] < old * 0.4


def test_a_habit_costs_interest_until_a_story_hides_it(monkeypatch):
    s, _gp = _session(monkeypatch, [_pick_trade(True)] * 8 + [_pick_trade(False)])
    assert set(B.habits(s)) == {"picks"}
    pack = NS(incoming_by_team={"1": [NS(source_team_id="2", round=1)], "2": []})
    more, why = B.bump({"session": s}, pack, "2")
    assert 0.02 < more <= B.MOST and "picks" in why
    assert B.bump({"session": s}, NS(incoming_by_team={"1": [], "2": [NS(source_team_id="1")]}), "2")[0] == 0.0, "a deal that does not feed the habit costs nothing"
    B.act(s, {"do": "plant", "habit": "picks"})
    now = B.bump({"session": s}, pack, "2")[0]
    assert now < more if B.state(s)["story"]["worked"] else now >= more
    assert not B.act(s, {"do": "plant", "habit": "picks"})["ok"], "one story a season"
    s.calendar_cursor += B.HIDE_DAYS + 1
    assert abs(B.bump({"session": s}, pack, "2")[0] - more) < 1e-9


def test_few_trades_show_nothing(monkeypatch):
    s, _gp = _session(monkeypatch, [_pick_trade(True)] * 3)
    assert B.habits(s) == {}
