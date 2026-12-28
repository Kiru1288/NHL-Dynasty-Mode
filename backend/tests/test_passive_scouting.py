"""Passive dedicated-file growth for assigned scouts and regional deployments."""

import unittest
from unittest.mock import MagicMock, patch

from services.franchise_scouting import (
    PASSIVE_ASSIGNED_DAILY,
    apply_passive_scouting_progress,
    apply_scouting_command,
)
from services.franchise_session import FranchiseSession


def _minimal_session(**kwargs) -> FranchiseSession:
    sim = MagicMock()
    sim.league = MagicMock()
    sim.league.development_leagues = []
    sim.league.teams = []
    sim.rng = MagicMock()

    session = FranchiseSession(
        session_id="test-passive-scout",
        sim=sim,
        user_team_id="T1",
        head_coach_name="Coach",
        coach_archetype="balanced",
        team_ids=["T1"],
        season_calendar_year=2025,
        calendar_cursor=120,
        phase="regular",
        **kwargs,
    )
    session.scouting_state = {
        "budget": 2_500_000,
        "used_budget": 0.0,
        "prospects": {},
        "watchlist": [],
        "assignments": [],
        "active_deployments": [],
        # These tests exercise hand-run (hardcore) scouting; staff auto-manage is on by default.
        "auto_manage": False,
    }
    return session


class PassiveScoutingTests(unittest.TestCase):
    def test_assigned_scout_gains_passive_coverage_daily(self):
        session = _minimal_session()
        board = {
            "entries": [
                {
                    "key": "P1",
                    "name": "Test Prospect",
                    "rank": 40,
                    "country": "Canada",
                    "region": "North America",
                    "scouting_confidence": 62,
                }
            ]
        }
        session.scouting_state["prospects"]["P1"] = {
            "assigned_scout": "Regional Scout NA",
            "scouted_percentage": 5.0,
        }

        with patch("services.franchise_scouting._draft_entries", return_value=board["entries"]):
            with patch("services.franchise_scouting.invalidate_session_payload_caches"):
                changed = apply_passive_scouting_progress(session)

        self.assertTrue(changed)
        pct = session.scouting_state["prospects"]["P1"]["scouted_percentage"]
        self.assertGreater(pct, 5.0)
        from services.franchise_scouting import FIRST_READ_SPEED

        # Below the OVR-range reveal the first viewings run faster.
        self.assertAlmostEqual(pct, 5.0 + PASSIVE_ASSIGNED_DAILY * FIRST_READ_SPEED, places=1)

    def test_assign_meta_kickstarts_dedicated_file(self):
        session = _minimal_session()
        board = {
            "entries": [
                {
                    "key": "P2",
                    "name": "Another",
                    "rank": 12,
                    "country": "Sweden",
                    "region": "Scandinavia",
                    "scouting_confidence": 70,
                }
            ]
        }
        with patch("services.franchise_scouting._draft_entries", return_value=board["entries"]):
            with patch("services.franchise_scouting.invalidate_session_payload_caches"):
                result = apply_scouting_command(
                    session,
                    {
                        "meta_only": True,
                        "prospect_id": "P2",
                        "meta_patch": {"assigned_scout": "Regional Scout EU"},
                    },
                    "focus",
                )

        self.assertTrue(result.get("ok"))
        overlay = session.scouting_state["prospects"]["P2"]
        self.assertEqual(overlay.get("assigned_scout"), "Regional Scout EU")
        self.assertGreaterEqual(float(overlay.get("scouted_percentage") or 0), 3.0)

    def test_region_sweep_registers_active_deployment(self):
        session = _minimal_session()
        entries = [
            {"key": "P3", "name": "Canadian", "rank": 80, "country": "Canada", "region": "North America"},
            {"key": "P4", "name": "American", "rank": 90, "country": "United States", "region": "North America"},
        ]
        with patch("services.franchise_scouting._draft_entries", return_value=entries):
            with patch("services.franchise_scouting.invalidate_session_payload_caches"):
                result = apply_scouting_command(
                    session,
                    {
                        "action": "region_sweep",
                        "target_type": "country",
                        "target_id": "canada",
                        "country_id": "canada",
                        "intensity": "normal",
                    },
                    "focus",
                )

        self.assertTrue(result.get("ok"))
        deployments = session.scouting_state.get("active_deployments") or []
        self.assertTrue(any(d.get("kind") == "country" and "canada" in str(d.get("id")).lower() for d in deployments))
        self.assertGreaterEqual(
            float(session.scouting_state["prospects"]["P3"]["scouted_percentage"]),
            6.0,
        )


class PinnedScoutTests(unittest.TestCase):
    """Scouts pinned to a place: distance sets the price, and being there sets the results."""

    BOARD = {
        "entries": [
            {"key": f"S{i}", "name": f"Swede {i}", "rank": 10 + i, "position": "C", "country": "Sweden", "league_code": "EU_J_SHL"}
            for i in range(12)
        ] + [{"key": "O1", "name": "Ontario Kid", "rank": 5, "position": "D", "country": "Canada", "league_code": "CHL_OHL"}]
    }

    def _run(self, session, body):
        with patch("services.franchise_scouting.get_cached_draft_class_rankings", return_value=self.BOARD):
            return apply_scouting_command(session, body, "assign")

    def test_far_trips_cost_more_and_short_hops_are_cheap(self):
        from services.franchise_scouting import _post_flight, _post_weekly, _scout_pool

        session = _minimal_session()
        state = session.scouting_state
        self.assertGreater(_post_flight(session, state, "scout-na", "russia"), 5 * _post_flight(session, state, "scout-na", "ontario"))
        self.assertTrue(self._run(session, {"action": "pin_scout", "scout_id": "scout-scand", "context": {"place": "sweden"}})["ok"])
        self.assertLess(_post_flight(session, state, "scout-scand", "finland"), 0.25 * _post_flight(session, state, "scout-na", "finland"))
        sc = _scout_pool(session)[0]
        self.assertGreater(_post_weekly(sc, "russia"), _post_weekly(sc, "ontario"))

    def test_pinned_scout_grows_files_there_and_bills_weekly(self):
        session = _minimal_session()
        self._run(session, {"action": "pin_scout", "scout_id": "scout-scand", "context": {"place": "sweden"}})
        spent = session.scouting_state["used_budget"]
        with patch("services.franchise_scouting.get_cached_draft_class_rankings", return_value=self.BOARD):
            for _ in range(14):
                session.calendar_cursor += 1
                apply_passive_scouting_progress(session)
        files = session.scouting_state["prospects"]
        self.assertGreater(files["S0"]["scouted_percentage"], 10.0)
        self.assertLess(files.get("O1", {}).get("scouted_percentage", 0.0), 2.0)
        self.assertGreater(session.scouting_state["used_budget"], spent)

    def test_scout_comes_home_when_the_money_runs_out(self):
        session = _minimal_session()
        self._run(session, {"action": "pin_scout", "scout_id": "scout-scand", "context": {"place": "sweden"}})
        session.scouting_state["used_budget"] = session.scouting_state["budget"] - 10
        with patch("services.franchise_scouting.get_cached_draft_class_rankings", return_value=self.BOARD):
            session.calendar_cursor += 8
            apply_passive_scouting_progress(session, days=8)
        self.assertEqual(session.scouting_state["scout_posts"], {})
        self.assertLessEqual(session.scouting_state["used_budget"], session.scouting_state["budget"])

    def test_topic_looks_narrow_and_stop_at_three(self):
        session = _minimal_session()
        session.scouting_state["private_truth"] = {"S0": {"true_ovr": 70.0, "true_potential": 86.0, "skills": {}}}
        ask = {"action": "scout_topic", "prospect_id": "S0", "context": {"topic": "potential"}}
        widths = []
        for _ in range(3):
            res = self._run(session, ask)
            self.assertTrue(res["ok"])
            widths.append(res["report"]["high"] - res["report"]["low"])
        self.assertGreater(widths[0], widths[2])
        spent = session.scouting_state["used_budget"]
        self.assertFalse(self._run(session, ask)["ok"])
        self.assertEqual(session.scouting_state["used_budget"], spent)


if __name__ == "__main__":
    unittest.main()
