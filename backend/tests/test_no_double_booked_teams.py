"""A team booked twice on the last day used to stop the season with an error."""
from collections import Counter
from types import SimpleNamespace

from services import franchise_sim as fs


def test_extra_game_moves_to_a_free_date():
    cal = [{"segment": "regular", "allows_games": i != 5} for i in range(8)]
    g = lambda d, h, a: fs.GameSlot(day=d, home_id=h, away_id=a)
    by_day = {1: [g(1, "13", "2")], 4: [g(4, "15", "3")], 7: [g(7, "13", "4"), g(7, "13", "15"), g(7, "2", "3")]}
    s = SimpleNamespace(by_day=by_day, season_calendar_year=2029, schedule=[x for v in by_day.values() for x in v], days_sorted=[1, 4, 7])
    fs._repair_session_double_bookings(s, 2, cal)
    for d, slots in s.by_day.items():
        teams = Counter(t for x in slots for t in (x.home_id, x.away_id))
        assert max(teams.values()) == 1 and all(x.day == d for x in slots)
    assert sum(map(len, s.by_day.values())) == 5 and len(s.schedule) == 5
    moved = next(d for d, v in s.by_day.items() if any({x.home_id, x.away_id} == {"13", "15"} for x in v))
    assert moved >= 2 and moved not in (4, 5, 7)
