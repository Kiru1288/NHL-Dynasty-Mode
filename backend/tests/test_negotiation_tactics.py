"""Tactic results are real chance: they differ between saves, match the odds shown, and stay put once rolled."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
for p in (BACKEND, BACKEND.parent / "SimEngine", BACKEND / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services.negotiation_meetings import meeting_options, run_meeting  # noqa: E402
from test_fa_contract_years import _player, _session  # noqa: E402


def _fresh():
    session, team, _ = _session([_player("p1", years=1, expiry=2026), _player("p2", years=3, expiry=2028, name="Mate Two")])
    session.team_by_id = {"OTT": team}
    return session


class TacticChance(unittest.TestCase):
    def test_same_player_gets_different_results(self):
        base = _fresh()
        opts = [o for o in meeting_options(base, "p1")["tactics"]["options"] if o["available"] and 25 <= o["chance"] <= 75]
        self.assertTrue(opts)
        for o in opts[:3]:
            n = 400
            wins = sum(bool(run_meeting(copy.deepcopy(base), "p1", "tactic", o["id"])["landed"]) for _ in range(n))
            self.assertTrue(0 < wins < n, o["id"])
            # The chance on screen is the chance that is rolled.
            self.assertAlmostEqual(100 * wins / n, o["chance"], delta=12, msg=o["id"])

    def test_a_result_is_kept(self):
        s = _fresh()
        tid = next(o["id"] for o in meeting_options(s, "p1")["tactics"]["options"] if o["available"])
        res = run_meeting(s, "p1", "tactic", tid)
        self.assertFalse(run_meeting(s, "p1", "tactic", tid)["ok"])
        kept = next(o for o in meeting_options(s, "p1")["tactics"]["options"] if o["id"] == tid)["result"]
        self.assertEqual(kept["ok"], res["landed"])


if __name__ == "__main__":
    unittest.main()
