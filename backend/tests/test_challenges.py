"""Challenge starts: medals by season, house rules on trades and signings, and the end of a run."""
from types import SimpleNamespace as NS

import pytest

from services import challenges as ch


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("CHALLENGE_MEDALS_FILE", str(tmp_path / "medals.json"))
    monkeypatch.setattr(ch, "_tell", lambda *a, **k: None)
    monkeypatch.setattr(ch, "_hit", lambda p: p.hit)
    monkeypatch.setattr(ch, "_age", lambda p: p.age)
    monkeypatch.setattr(ch, "_limit", lambda league, team, share: share * 100.0)
    monkeypatch.setattr(ch, "_pay", lambda league, team: sum(p.hit for p in team.roster))
    monkeypatch.setattr(ch, "_ovr", lambda p: getattr(p, "ovr", 75.0))


def _p(pid, hit=1.0, age=25):
    return NS(id=pid, name=pid, hit=hit, age=age)


def _s(cid):
    me, them = (NS(team_id=str(i), abbreviation=f"C{i}", roster=[_p(f"a{i}", 40.0), _p(f"b{i}", 40.0)], ahl_roster=[], echl_roster=[], prospect_pool=[]) for i in (1, 2))
    s = NS(user_team_id="1", team_by_id={"1": me, "2": them}, season_calendar_year=2026, sim=NS(league=NS()), gm_job={"status": "ok"},
           challenge={"id": cid, "team_id": "1", "start": 2026, "status": "on", "log": [], "notes": []})
    ch._stamp(s)
    return s


def _season(s, monkeypatch, cup=False, made=True, rounds=0):
    import services.gm_career as gc

    monkeypatch.setattr(gc, "achieved", lambda x, tid: {"cup": cup, "made": made, "rounds": 4 if cup else rounds, "text": "t", "pts": 90})
    ch.season_over(s)
    s.season_calendar_year += 1


def test_medal_depends_on_the_season(monkeypatch):
    s = _s("worst_to_first")
    for _ in range(3):
        _season(s, monkeypatch)
    _season(s, monkeypatch, cup=True)
    assert s.challenge["status"] == "won" and s.challenge["medal"] == "silver"
    assert ch.medals()["worst_to_first"] == {"medal": "silver", "club": "C1", "seasons": 4}
    assert s.sim.league._challenge is None


def test_a_worse_medal_never_replaces_a_better_one():
    ch._keep("dynasty", {"medal": "gold", "club": "A", "seasons": 4})
    ch._keep("dynasty", {"medal": "bronze", "club": "B", "seasons": 7})
    assert ch.medals()["dynasty"]["club"] == "A"


def test_one_missed_playoffs_ends_never_miss(monkeypatch):
    s = _s("never_miss")
    _season(s, monkeypatch)
    assert s.challenge["status"] == "on"
    _season(s, monkeypatch, made=False)
    assert s.challenge["status"] == "lost"


def test_dynasty_ends_when_three_cups_are_out_of_reach(monkeypatch):
    s = _s("dynasty")
    for _ in range(4):
        _season(s, monkeypatch)
        assert s.challenge["status"] == "on"
    _season(s, monkeypatch)
    assert s.challenge["status"] == "lost"


def test_trades(monkeypatch):
    deal = {"1": [{"player_id": "a1"}], "2": [{"player_id": "a2"}]}
    assert ch.block_trade(_s("dead_phone"), deal)
    assert not ch.block_trade(_s("dynasty"), deal)
    s = _s("kids_only")
    assert "24" in ch.block_trade(s, deal)
    s.team_by_id["2"].roster[0].age = 22
    assert not ch.block_trade(s, deal)
    s = _s("small_budget")
    assert not ch.block_trade(s, deal)
    s.team_by_id["2"].roster[0].hit = 46.0
    assert "payroll" in ch.block_trade(s, deal)


def test_signings_and_keeping_your_own():
    s = _s("home_grown")
    me, lg = s.team_by_id["1"], s.sim.league
    assert ch.block_signing(lg, me, _p("x"), 2.0)
    assert not ch.block_signing(lg, me, me.roster[0], 9.0)
    assert not ch.block_signing(lg, s.team_by_id["2"], _p("x"), 2.0)
    s = _s("small_budget")
    assert ch.block_signing(s.sim.league, s.team_by_id["1"], _p("x"), 6.0)
    assert not ch.block_signing(s.sim.league, s.team_by_id["1"], _p("x"), 5.0)


def test_leaving_or_losing_the_job_ends_it():
    s = _s("dynasty")
    s.gm_job["status"] = "fired"
    ch.check_club(s)
    assert s.challenge["status"] == "lost" and s.sim.league._challenge is None


# ------------------------------------------------------------------ the deeper rules (challenge_rules.py)
from services import challenge_rules as cr  # noqa: E402


def _with(rules, **st):
    s = _s("dynasty")
    s.challenge["def"] = {**ch.BY_ID["dynasty"], "rules": rules}
    s.challenge.update(st)
    ch._stamp(s)
    return s


def test_every_house_challenge_can_be_shown_and_won():
    for c in ch.CHALLENGES:
        assert c["goal"] in cr.GOALS and ch.goal_line(c) and ch.medal_lines(c) and set(c["rules"]) <= set(cr.RULES)
        assert max(c["by"]) <= 10 and not cr.clash(c["rules"])
    assert len({c["id"] for c in ch.CHALLENGES}) == len(ch.CHALLENGES)


def test_trades_run_out_and_a_pass_buys_one_more():
    deal = {"1": [{"player_id": "a2"}], "2": [{"player_id": "a1"}]}
    s = _with({"max_trades": 1})
    assert not ch.block_trade(s, deal)
    s.sim.league.trade_history = [{"participating_teams": ["1", "2"]}]
    assert "used up" in ch.block_trade(s, deal)
    s.challenge["points"] = 9
    s.challenge["pass"], s.challenge["pass_at"] = True, 1
    assert not ch.block_trade(s, deal)
    s.sim.league.trade_history.append({"participating_teams": ["1", "2"]})
    assert "used up" in ch.block_trade(s, deal)          # the pass went with that trade
    s.season_calendar_year += 1
    assert not ch.block_trade(s, deal)                   # a new season, a new count


def test_signings_run_out(monkeypatch):
    s = _with({"max_new": 1})
    me, lg = s.team_by_id["1"], s.sim.league
    assert not ch.block_signing(lg, me, _p("x"), 2.0, 1)
    ch.note_in(lg, me, _p("x"))
    assert "used up" in ch.block_signing(lg, me, _p("y"), 2.0, 1)
    assert not ch.block_signing(lg, me, me.roster[0], 2.0, 1)
    ch._stamp(s)
    assert "used up" in ch.block_signing(lg, me, _p("y"), 2.0, 1)


def test_contract_limits_count_for_your_own_men_too():
    s = _with({"max_years": 2, "max_aav": 6})
    me, lg = s.team_by_id["1"], s.sim.league
    assert "longer than 2" in ch.block_signing(lg, me, me.roster[0], 5.0, 3)
    assert "$6M" in ch.block_signing(lg, me, me.roster[0], 6.5, 2)
    assert not ch.block_signing(lg, me, me.roster[0], 6.0, 2)
    kid = _p("kid", 0.9, 19)
    me.prospect_pool.append(kid)
    assert not ch.block_signing(lg, me, kid, 0.95, 3)    # an entry-level deal is always three years


def test_picks_prospects_and_the_division():
    s = _with({"no_picks": True, "no_division": True})
    s.team_by_id["1"].division = s.team_by_id["2"].division = "Atlantic"
    assert "division" in ch.block_trade(s, {"1": [{"player_id": "a2"}], "2": [{"player_id": "a1"}]})
    s.team_by_id["2"].division = "Pacific"
    assert not ch.block_trade(s, {"1": [{"player_id": "a2"}], "2": [{"player_id": "a1"}]})
    assert not ch.block_trade(s, {"1": [{"type": "pick", "id": "2027-round1-2", "team": "2"}], "2": [{"player_id": "a1"}]})
    assert "picks" in ch.block_trade(s, {"1": [{"player_id": "a2"}], "2": [{"type": "pick", "id": "2027-round1-1", "team": "1"}]})


def test_who_may_come_in():
    assert "Swedish" in cr.blocked_man({"country": "Sweden"}, 25, 80, "Finland")
    assert not cr.blocked_man({"country": "Sweden"}, 25, 80, "Sweden")
    assert cr.blocked_man({"min_age": 30}, 29, 80, "") and not cr.blocked_man({"min_age": 30}, 30, 80, "")
    assert cr.blocked_man({"max_ovr": 82}, 29, 83, "") and not cr.blocked_man({"max_ovr": 82}, 29, 82.4, "")


@pytest.mark.parametrize("goal,log,want", [
    ("repeat", [(1, 0, 90), (0, 0, 90), (1, 0, 90), (1, 0, 90)], "gold"), ("repeat", [(0, 0, 90)] * 5 + [(1, 0, 90)], None), ("repeat", [(0, 0, 90)] * 6, "lost"),
    ("first", [(0, 1, 90)], "gold"), ("points115", [(0, 0, 114)], None), ("points115", [(0, 0, 115)], "gold"), ("youngcup", [(1, 0, 90)], None)])
def test_new_goals(goal, log, want):
    c = {"goal": goal, "by": (4, 5, 7), "seasons": 7}
    rows = [{"cup": bool(a), "first": bool(b), "pts": p, "made": True, "rounds": 4 if a else 0, "age": 27.0} for a, b, p in log]
    assert ch._verdict(c, rows) == want


def test_a_rolled_challenge_is_the_same_everywhere_and_always_playable():
    for level in range(1, 6):
        for seed in range(40):
            c = cr.roll(level, str(seed))
            assert c == cr.unroll(c["id"]) and not cr.clash(c["rules"]) and ch.goal_line(c) and ch.rule_lines(c) and cr.clean_rules(c["rules"]) == c["rules"]
    assert cr.unroll("r_9_x") is None and cr.unroll("r_3_../../x") is None


def test_a_dare_makes_the_rules_tighter_and_pays(monkeypatch):
    s = _with({"max_trades": 5}, dare={"season": 2026, "on": "", "options": [{"key": "quiet", "title": "Quiet phone", "pays": 3, "text": "", "rules": {"max_trades": 1}}]})
    monkeypatch.setattr(ch, "payload", lambda s: {})
    ch.act(s, {"do": "dare", "key": "quiet"})
    assert s.sim.league._challenge["rules"]["max_trades"] == 1
    with pytest.raises(ValueError):
        ch.act(s, {"do": "dare", "key": "quiet"})
    _season(s, monkeypatch)
    assert s.challenge["points"] == 3 and s.sim.league is not None


def test_prizes_cost_points(monkeypatch):
    s = _with({"no_trades": True}, points=10)
    monkeypatch.setattr(ch, "payload", lambda s: {})
    ch.act(s, {"do": "buy", "key": "season"})
    assert ch.span(s.challenge) == ch.last_season(ch.BY_ID["dynasty"]) + 1 and s.challenge["points"] == 4
    ch.act(s, {"do": "buy", "key": "pass"})
    assert not ch.block_trade(s, {"1": [], "2": []}) and s.challenge["points"] == 0
    with pytest.raises(ValueError):
        ch.act(s, {"do": "buy", "key": "season"})


def test_the_end_goes_into_the_history(monkeypatch):
    s = _s("never_miss")
    _season(s, monkeypatch, made=False)
    r = ch.runs()[0]
    assert r["title"] == "Never miss" and r["seasons"] == 1 and not r["medal"] and r["score"] > 0
