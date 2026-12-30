"""What a power-play goal does to the penalty it was scored on."""
import pytest

from app.sim_engine.engine import penalty_after_goal
from services.player_tracking_sim import _pen_len


@pytest.mark.parametrize("dur, at, left", [
    (120.0, 30.0, 30.0),       # a minor is over
    (240.0, 50.0, 170.0),      # a double minor: the first half is wiped out, two minutes remain
    (240.0, 150.0, 150.0),     # in the second half it is over
    (170.0, 90.0, 90.0),       # two goals on one double minor
    (300.0, 40.0, 300.0),      # a major is served in full
])
def test_a_goal_ends_only_what_it_should(dur, at, left):
    assert penalty_after_goal(1000.0, dur, 1000.0 + at) == left


def test_the_clock_does_not_give_the_goal_away():
    p = {"start": 100.0, "full": 240.0, "cut": (150.0, 170.0)}
    assert _pen_len(p, 149.0) == 240.0 and _pen_len(p, 150.0) == 170.0
