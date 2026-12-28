"""A season's growth is worth less the further a player already is ahead of the age group."""
from app.sim_engine.progression.league_level import age_line, soften_gain


def test_teenage_stars_do_not_run_away():
    assert soften_gain(88, 8, 18) < 2.0
    assert soften_gain(65, 8, 18) == 8
    assert soften_gain(84, 8, 21) > soften_gain(84, 8, 18)


def test_softening_keeps_order_and_losses():
    ends = [s + soften_gain(s, 6, 20) for s in range(60, 97)]
    assert ends == sorted(ends)
    assert soften_gain(90, -3, 20) == -3
    assert age_line(17) < age_line(20) < age_line(24)
