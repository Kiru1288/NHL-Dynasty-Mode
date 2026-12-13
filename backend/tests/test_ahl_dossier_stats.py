import pickle
from types import SimpleNamespace

from services import ahl_league
from services.award_history import player_career_history
from services.player_search import player_dossier_row
from services.season_carryover import archive_minor_league_lines


def player(pid, position):
    return SimpleNamespace(
        id=pid, identity=SimpleNamespace(name=pid, position=position, age=22),
        ovr=75, potential=85, ratings={},
    )


def team(tid, name):
    return SimpleNamespace(
        id=tid, team_id=tid, name=tid, abbreviation=tid, ahl_team_name=name,
        roster=[], echl_roster=[],
        ahl_roster=[player(f"{tid}-{position}{i}", position)
                    for position, count in (("C", 4), ("LW", 4), ("RW", 4), ("D", 6), ("G", 1))
                    for i in range(count)],
    )


def test_dossier_tracks_played_affiliates_across_transfers_and_rollover():
    barracuda = team("SJS", "San Jose Barracuda")
    gulls = team("ANA", "San Diego Gulls")
    heat = team("CGY", "Calgary Wranglers")
    teams = [barracuda, gulls, heat]
    session = SimpleNamespace(
        season_calendar_year=2026, session_id="dossier-stats", user_team_id="SJS",
        sim=SimpleNamespace(league=SimpleNamespace(teams=teams)),
        team_by_id={club.id: club for club in teams},
    )
    forward = barracuda.ahl_roster[0]
    goalie = barracuda.ahl_roster[-1]
    forward.career_stats = {"seasons": [
        {"season": "2025-26", "league": "NHL", "team": "San Jose Sharks", "gp": 15},
        {"season": "2024-25", "league": "AHL", "team": "Ontario Reign", "gp": 23, "pts": 9},
    ]}
    state = ahl_league.ensure_ahl_state(session)
    ahl_league._play_game(session, state, barracuda, heat, "2026-10-10")
    first_forward = ahl_league.played_ahl_career_lines(session, forward, 2026)[0]
    first_goalie = ahl_league.played_ahl_career_lines(session, goalie, 2026)[0]
    assert first_forward["team"] == "San Jose Barracuda"
    assert first_forward["gp"] == first_goalie["gp"] == 1

    for p in (forward, goalie):
        barracuda.ahl_roster.remove(p)
        if p is goalie:
            gulls.ahl_roster.pop()
        gulls.ahl_roster.insert(0, p)
    assert ahl_league.played_ahl_career_lines(session, forward, 2026) == [first_forward]
    ahl_league._play_game(session, state, gulls, heat, "2026-10-15")
    for p in (forward, goalie):
        gulls.ahl_roster.remove(p)
        barracuda.ahl_roster.insert(0, p)
    ahl_league._play_game(session, state, barracuda, heat, "2026-10-20")
    barracuda.ahl_roster.remove(forward)
    barracuda.roster.append(forward)

    career = player_career_history(session, forward.id, fetch=False)
    assert career["found"]
    assert career["career_seasons"][0]["league"] == "NHL"
    assert player_dossier_row(session, forward.id)["player"]["ahl_seasons"] == career["ahl_seasons"]
    rows = career["ahl_seasons"]
    assert [(row["team"], row["league"], row["gp"]) for row in rows] == [
        ("San Jose Barracuda", "AHL", 2),
        ("San Diego Gulls", "AHL", 1),
        ("Ontario Reign", "AHL", 23),
    ]
    total = ahl_league.get_player_ahl_season_line(session, forward.id)
    assert sum(row["g"] for row in rows[:2]) == total["goals"]
    assert sum(row["a"] for row in rows[:2]) == total["assists"]

    goalies = ahl_league.played_ahl_career_lines(session, goalie, 2026)
    assert [(row["team"], row["gp"]) for row in goalies] == [
        ("San Jose Barracuda", 2), ("San Diego Gulls", 1),
    ]
    for row in goalies:
        assert row["wins"] + row["losses"] + row["otl"] == row["gp"]
        assert row["sv_pct"] == round(row["saves"] / row["shots_against"], 3)
        assert row["gaa"] == round((row["shots_against"] - row["saves"]) * 3600 / row["toi_sec"], 2)

    players = {forward.id: forward}
    assert archive_minor_league_lines(session, 2026, players) == 2
    assert archive_minor_league_lines(session, 2026, players) == 0
    session, forward = pickle.loads(pickle.dumps((session, forward)))
    session.season_calendar_year = 2027
    assert len(ahl_league.played_ahl_career_lines(session, forward, 2026)) == 2
    ahl_league.ensure_ahl_state(session)["history"].clear()  # History pruned after five seasons.
    assert [row["team"] for row in ahl_league.player_ahl_dossier_seasons(session, forward)] == [
        "San Jose Barracuda", "San Diego Gulls", "Ontario Reign",
    ]


def test_unplayed_ahl_assignment_and_synthetic_projection_are_ignored():
    prospect = player("reserve", "C")
    prospect._prospect_season_stats = {"gp": 12, "goals": 11, "league": "AHL"}
    session = SimpleNamespace(season_calendar_year=2026)
    assert ahl_league.player_ahl_dossier_seasons(session, prospect) == []
