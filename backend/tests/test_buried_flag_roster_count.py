"""A player traded or recalled after a send-down must count on the active NHL roster."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.sim_engine.entities.player import Player  # noqa: E402
from app.sim_engine.trades.trade_executor import _sync_assignment_flags  # noqa: E402
from services.roster_compliance import iter_active_nhl_roster  # noqa: E402


def _goalie(**flags):
    g = Player.__new__(Player)
    g.__dict__.update({"id": "g1", "in_minors": False, **flags})
    return g


def test_traded_goalie_counts_after_an_earlier_send_down():
    g = _goalie()
    g.is_buried = g.buried = g.in_minors = True
    team = SimpleNamespace(roster=[g])
    assert iter_active_nhl_roster(team) == []
    _sync_assignment_flags(g, "roster")
    assert iter_active_nhl_roster(team) == [g]


def test_clearing_one_flag_clears_both():
    g = _goalie()
    g.buried = True
    assert g.is_buried is True
    g.is_buried = False
    assert g.buried is False


def test_an_old_save_with_a_leftover_flag_is_repaired():
    # Before the fix ``buried`` was stored on its own and could stay True.
    g = _goalie(is_buried=False, buried=True)
    assert iter_active_nhl_roster(SimpleNamespace(roster=[g])) == [g]
