import datetime as dt
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services import ahl_league


class AhlLineEditorTests(unittest.TestCase):
    def test_projected_opponent_matches_next_simulated_game(self):
        teams = [
            SimpleNamespace(id=f"T{i}", ahl_roster=[object()])
            for i in range(12)
        ]
        session = SimpleNamespace(
            season_calendar_year=2026,
            user_team_id="T0",
            team_by_id={team.id: team for team in teams},
        )
        state = ahl_league.ensure_ahl_state(session)
        matchups = []

        def record_game(_session, ledger, home, away, iso):
            matchups.append((home.id, away.id, iso))
            for team in (home, away):
                row = ledger["teams"].setdefault(team.id, {"gp": 0})
                row["gp"] += 1

        with (
            patch.object(ahl_league, "_teams", return_value=teams),
            patch.object(ahl_league, "_affiliate_name", side_effect=lambda team: f"{team.id} AHL"),
            patch.object(ahl_league, "_play_game", side_effect=record_game),
            patch.object(ahl_league, "_install_lines"),
        ):
            predicted = ahl_league._next_ahl_game(session, state, teams[0])
            self.assertIsNotNone(predicted)
            self.assertEqual(state["teams"], {})
            self.assertEqual(state["last_iso"], "")
            self.assertGreaterEqual(dt.date.fromisoformat(predicted["date"]), dt.date(2026, 10, 10))
            ahl_league.sync_ahl_to_date(session, predicted["date"])

        home, away, iso = next(game for game in matchups if "T0" in game[:2])
        self.assertEqual(predicted, {
            "date": iso, "home": home == "T0", "opp_name": f"{away if home == 'T0' else home} AHL",
        })

    def test_rejects_affiliate_goalie_in_a_defense_slot(self):
        goalie = SimpleNamespace(id="g1", identity=SimpleNamespace(position="G"))
        team = SimpleNamespace(id="T0", ahl_roster=[goalie])
        session = SimpleNamespace(user_team_id="T0", team_by_id={team.id: team})
        lines = {"defense": [{"id": "d1", "slots": {"LD": "g1"}}]}
        with self.assertRaisesRegex(ValueError, "cannot be assigned to AHL slot LD"):
            ahl_league.save_user_ahl_lines(session, lines)
        self.assertEqual(session.ahl_lines, {})
