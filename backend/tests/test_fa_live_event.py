"""The Free Agent Frenzy: clock, punishments and the rules around it."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "backend", _ROOT / "SimEngine"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from services import fa_live_event as live


def _session(**books):
    league = SimpleNamespace(_session_cap_books=books or None, teams=[], free_agents=[])
    return SimpleNamespace(sim=SimpleNamespace(league=league), season_calendar_year=2026, user_team_id="1", fa_live=None)


class TestFaLiveEvent(unittest.TestCase):
    def test_tampering_cap_penalty_hits_the_season_being_signed_for(self):
        self.assertEqual(live._cap_season(_session(season_year=2026, opening_day=True)), 2027)
        self.assertEqual(live._cap_season(_session(season_year=2027, opening_day=True)), 2027)
        self.assertEqual(live._cap_season(_session(season_year=2026, opening_day=False)), 2026)

    def test_moves_need_a_live_event(self):
        s = _session()
        self.assertFalse(live.is_running(s))
        with self.assertRaises(live.LiveError):
            live.bid(s, player_id="p", years=2, punch="jab")
        with self.assertRaises(live.LiveError):
            live.trick(s, player_id="p", kind="peek")

    def test_event_is_ten_minutes_with_three_main_events_inside(self):
        self.assertEqual(live.EVENT_S, 900)
        self.assertEqual(len(live.MAIN_EVENTS_AT), 3)
        self.assertTrue(all(0 < t < live.EVENT_S for t in live.MAIN_EVENTS_AT))


if __name__ == "__main__":
    unittest.main()
