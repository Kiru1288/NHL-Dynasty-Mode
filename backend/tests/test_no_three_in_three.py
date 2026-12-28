"""No club plays three nights in a row, and the repair does not make a new problem."""
import collections
import random

from services import franchise_sim as fs


def _days(by_day):
    out = collections.defaultdict(list)
    for d, slots in by_day.items():
        for sl in slots:
            out[sl.home_id].append(d)
            out[sl.away_id].append(d)
    return out


def test_three_in_a_row_is_broken_up():
    rng = random.Random(3)
    cal = [{"segment": "regular", "allows_games": True, "day_index": d} for d in range(60)]
    teams = [str(i) for i in range(8)]
    by_day = {d: [] for d in range(60)}
    for d in (5, 6, 7, 20, 21, 22, 23 + 10):
        rng.shuffle(teams)
        by_day[d] = [fs.GameSlot(day=d, home_id=teams[i], away_id=teams[i + 1]) for i in range(0, 8, 2)]
    was = sum(map(len, by_day.values()))
    assert any(fs._three_in_a_row(v) for v in _days(by_day).values())
    assert fs._no_three_in_three(by_day, cal) > 0
    days = _days(by_day)
    assert sum(map(len, by_day.values())) == was
    assert all(not fs._three_in_a_row(v) and len(v) == len(set(v)) and not fs._team_has_impossible_cadence(v) for v in days.values())
    assert all(sl.day == d for d, slots in by_day.items() for sl in slots)
