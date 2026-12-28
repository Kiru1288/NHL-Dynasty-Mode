"""A suspension empties a saved spot; the same player must get that spot back afterwards."""
from types import SimpleNamespace

import pytest

from services import lineup_integrity as li, user_season_alerts as alerts


def _player(pid, pos, ovr):
    return SimpleNamespace(id=pid, identity=SimpleNamespace(name=pid, position=pos), ovr=lambda: ovr / 99.0)


def _club():
    roster = [_player(f"W{i}", "LW" if i < 5 else "RW", 80 - i) for i in range(10)]
    roster += [_player(f"C{i}", "C", 80 - i) for i in range(5)]
    roster += [_player(f"D{i}", "D", 80 - i) for i in range(7)] + [_player(f"G{i}", "G", 80 - i) for i in range(2)]
    lines = {
        "forwards": [{"id": f"f{n+1}", "slots": {"LW": f"W{n}", "C": f"C{n}", "RW": f"W{n+5}"}} for n in range(4)],
        "defense": [{"id": f"d{n+1}", "slots": {"LD": f"D{2*n}", "RD": f"D{2*n+1}"}} for n in range(3)],
        "goalies": [{"id": "g1", "slots": {"Starter": "G0", "Backup": "G1"}}],
    }
    team = SimpleNamespace(roster=roster, team_id="1", name="Club")
    return SimpleNamespace(user_team_id="1", team_by_id={"1": team}, lines={"even_strength": {"lines": lines}},
                           shown_event_keys=set(), notifications=[], calendar_cursor=5, season_calendar_year=2027)


def _sheet(s):
    return {(r["group"], r["index"], r["slot"]): r["player_id"] for r in li.iter_slots(li.saved_even_strength(s))}


@pytest.mark.parametrize("pregame_first", [True, False])
def test_spot_comes_back(monkeypatch, pregame_first):
    monkeypatch.setattr(alerts, "_popup", lambda *a, **k: True)
    s = _club()
    alerts._suspension_watch(s)
    li.reconcile_user_lineup(s)
    want = _sheet(s)
    star = s.team_by_id["1"].roster[5]
    star._gm_trade_hold = True  # sits the player through the same rule a suspension uses
    if pregame_first:
        li.reconcile_user_lineup(s, auto_fill=True, reason="pregame_pre")
    alerts._suspension_watch(s)
    assert "W5" not in _sheet(s).values() and all(_sheet(s).values())
    star._gm_trade_hold = False
    alerts._suspension_watch(s)
    assert _sheet(s) == want
