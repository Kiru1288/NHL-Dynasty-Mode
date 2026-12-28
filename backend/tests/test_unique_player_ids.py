"""Every player has an id of his own."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

from services import echl_league
from services.draft_player_registry import get_player, split_shared_player_ids


def _p(pid, name):
    return SimpleNamespace(id=pid, identity=SimpleNamespace(name=name))


def test_shared_ids_are_split_and_the_nhl_player_keeps_his():
    star, a, b = _p("PLAYER_1", "Star"), _p("PLAYER_1", "A"), _p("PLAYER_1", "B")
    lg = SimpleNamespace(teams=[
        SimpleNamespace(roster=[star], echl_roster=[a]),
        SimpleNamespace(roster=[], echl_roster=[b, b]),
    ])
    assert split_shared_player_ids(lg) == 2
    assert star.id == "PLAYER_1" and len({star.id, a.id, b.id}) == 3
    for p in (star, a, b):
        assert get_player(lg, p.id) is p
    assert split_shared_player_ids(lg) == 0


def test_echl_top_ups_do_not_repeat_the_same_seed():
    src = inspect.getsource(echl_league.ensure_echl_rosters)
    assert '_rng("echl-fill", getattr(session, "session_id", ""), sy, week)' in src
