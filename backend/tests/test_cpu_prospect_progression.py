"""CPU affiliated prospects take the same year-end development pass as the user's."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _player(name: str):
    return SimpleNamespace(id=name, retired=False, name=name)


def test_cpu_juniors_and_ahl_share_the_user_year_end_pass(monkeypatch):
    import app.sim_engine.progression as progression
    from services.franchise_offseason import _run_league_minor_progression

    called = []

    def _run(player, rng, season_id=None, source_path=""):
        called.append((player.id, source_path, season_id))
        return player, False

    monkeypatch.setattr(progression, "run_player_progression", _run)
    monkeypatch.setattr(
        "services.franchise_offseason._dev_stamp_season_production",
        lambda session, player: None,
    )

    user_ahl = _player("user-ahl")
    cpu_ahl = _player("cpu-ahl")
    cpu_pool = _player("cpu-pool")
    cpu_junior = _player("cpu-junior")
    user_junior = _player("user-junior")
    undrafted = _player("undrafted")
    cpu_junior.nhl_rights_team_id = "CPU"
    user_junior.nhl_rights_team_id = "USER"

    user = SimpleNamespace(team_id="USER", ahl_roster=[user_ahl], echl_roster=[], prospect_pool=[], prospects=[])
    cpu = SimpleNamespace(
        team_id="CPU",
        ahl_roster=[cpu_ahl],
        echl_roster=[],
        prospect_pool=[cpu_pool, cpu_junior],
        prospects=[],
    )
    league = SimpleNamespace(
        teams=[user, cpu],
        development_leagues=[
            {
                "league_code": "CHL_OHL",
                "teams": [{"name": "London", "players": [cpu_junior, user_junior, undrafted]}],
            }
        ],
    )
    session = SimpleNamespace(user_team_id="USER", sim=SimpleNamespace(rng=object(), league=league))

    n = _run_league_minor_progression(session, 2026)

    ids = [row[0] for row in called]
    assert n == 3, called
    assert ids == ["cpu-ahl", "cpu-pool", "cpu-junior"]
    assert all(row[1].startswith("cpu_") for row in called)
    assert "user-ahl" not in ids
    assert "user-junior" not in ids
    assert "undrafted" not in ids
