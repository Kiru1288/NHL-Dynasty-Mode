"""Career years: luck, the right spot, the contract year, what stays of it, and what other clubs believe."""
import statistics
import types

import pytest

from app.sim_engine.progression import career_year as CY
from services import career_years as C


def _p(**st):
    p = types.SimpleNamespace(id="p1")
    if st:
        p._career_year = {"year": 2026, **st}
    return p


def test_most_seasons_are_normal_and_a_few_are_not():
    luck = [CY.season_luck(f"p{i}", 2026, 78) for i in range(6000)]
    assert 0.97 < statistics.mean(luck) < 1.03
    assert 0.03 < sum(x >= 1.35 for x in luck) / len(luck) < 0.09
    assert 0.02 < sum(x <= 0.70 for x in luck) / len(luck) < 0.09
    assert CY.LUCK_LO <= min(luck) and max(luck) <= CY.LUCK_HI


def test_luck_is_new_every_year_and_smaller_for_a_star():
    assert CY.season_luck("a", 2026, 78) == CY.season_luck("a", 2026, 78) != CY.season_luck("a", 2027, 78)
    top = lambda o: max(CY.season_luck(f"p{i}", 2026, o) for i in range(3000))  # noqa: E731
    assert top(78) > top(93)


def test_last_season_does_not_count_any_more():
    p = _p(inv=1.3, fin=1.2)
    assert CY.involve_mult(p, 2026) == 1.3 and CY.finish_mult(p, 2026) == 1.2
    assert CY.involve_mult(p, 2027) == 1.0 and CY.finish_mult(_p(), 2026) == 1.0


def test_lucky_goals_do_not_make_him_better():
    assert CY.lasting_share(_p()) == 1.0
    lucky, fits = CY.lasting_share(_p(luck=1.5)), CY.lasting_share(_p(luck=1.0, spot_mult=1.3))
    assert lucky < 0.55 < fits
    assert CY.lasting_share(_p(luck=0.7)) == 1.0


def _clubs():
    clubs = [types.SimpleNamespace(team_id=str(i)) for i in range(60)]
    return min(clubs, key=CY.club_read), max(clubs, key=CY.club_read)


def test_clubs_do_not_all_believe_it():
    easy, careful = _clubs()
    fake, real = _p(doubt=0.9), _p(doubt=0.0)
    assert CY.club_worth(easy, fake) > 1.0 > 0.85 > CY.club_worth(careful, fake)
    assert CY.club_worth(easy, real) == CY.club_worth(careful, real) == 1.0
    assert CY.club_term(careful, fake, 7) == 2 and CY.club_term(easy, fake, 7) == 7 and CY.club_term(careful, real, 7) == 7


def test_the_driven_man_plays_up_and_the_nervous_one_down():
    calm = dict(character=60, competitiveness=92, coachability=80, resilience=88, volatility=30, ego=60)
    nerves = dict(character=45, competitiveness=30, coachability=50, resilience=20, volatility=90, ego=30)
    many = lambda soul: statistics.mean(C.drive_of(soul, 27, f"p{i}", 2026) for i in range(400))  # noqa: E731
    assert many(calm) > 0.35 and many(nerves) < 0.0


def _judge(row, **st):
    st = {"deal": False, "heat": 0.0, **st}
    C.judge(types.SimpleNamespace(id="x"), row, st, 0.115, 0.5)
    return st


def test_a_careful_club_looks_at_the_shooting():
    lucky = _judge(dict(gp=70, g=32, a=20, pts=52, sog=150))
    honest = _judge(dict(gp=70, g=24, a=28, pts=52, sog=210))
    plain = _judge(dict(gp=70, g=14, a=21, pts=35, sog=125))
    assert lucky["pace"] == honest["pace"] > 1.4
    assert lucky["doubt"] > 0.5 > honest["doubt"] and plain["doubt"] == 0
    assert _judge(dict(gp=70, g=24, a=28, pts=52, sog=210), deal=True)["doubt"] > honest["doubt"]


@pytest.fixture
def after(monkeypatch):
    ovr = {"v": 80.0}
    from app.sim_engine.progression import league_level, potential
    monkeypatch.setattr(league_level, "shift_overall", lambda p, d, seed="": ovr.__setitem__("v", ovr["v"] + d) or d)
    monkeypatch.setattr(potential, "read_player_potential99", lambda p: 82.0)
    d = types.SimpleNamespace(_pid=lambda p: p.id, _age=lambda p: 27, _clear_temp=lambda *a: None, _temp_ovr=lambda *a: None)
    monkeypatch.setattr(C, "_d", lambda: d)

    def run(soul, n=300):
        out = []
        for i in range(n):
            ovr["v"] = 80.0
            s = types.SimpleNamespace(universe_players={f"p{i}": {"personality": soul}})
            new = {"carry": 0.0}
            old = {"year": 2026, "deal": True, "drive": 0.9, "gp": 80, "g": 30, "pts": 60, "sog": 200, "temp": 2, "best_temp": 2, "big": True, "grown": 1.0}
            row = C._settle(s, types.SimpleNamespace(id=f"p{i}"), old, new, 80.0)
            out.append((row["after"], ovr["v"], new["carry"]))
        return out
    return run


def test_what_stays_depends_on_the_man(after):
    worker = after(dict(character=80, competitiveness=75, coachability=70))
    lazy = after(dict(character=35, competitiveness=35, coachability=40))
    share = lambda rows, k: sum(r[0] == k for r in rows) / len(rows)  # noqa: E731
    assert share(worker, "kept") > 0.55 > 0.25 > share(lazy, "kept")
    assert share(lazy, "fell") > 0.35 > share(worker, "fell")
    for kind, ovr, carry in worker + lazy:
        assert ovr <= 82.0 and (ovr > 80) == (kind == "kept") and (ovr < 80) == (kind == "fell") and (carry > 0) == (kind == "kept")


def test_every_reason_has_words():
    assert set(C.reasons({"heat": 1, "spark": 1, "lucky": 1, "deal": True, "drive": 1}) + C.reasons({"pp": 200})) == set(C.WHY)


def test_commitment_is_measured_against_the_league():
    pl = {f"p{i}": {"personality": dict(character=76 + i % 13, competitiveness=80, coachability=82)} for i in range(130)}
    s = types.SimpleNamespace(universe_players=pl, season_year=2026)
    assert C.work_rate(s, "p0") < 40 < 65 < C.work_rate(s, "p12")
