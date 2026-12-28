"""A "who comes up?" card goes away when the club has no more games, and stays while it still plays for the Cup."""
from types import SimpleNamespace as NS

from services.roster_transactions import drop_finished_call_ups


def _s(**kw):
    return NS(**{"phase": "regular", "calendar_cursor": 100, "user_team_id": "5", "playoff_live": None, "pending_decisions": [{"kind": "injury_decision", "calendar_day": 100}, {"kind": "press"}], **kw})


def _left(s):
    drop_finished_call_ups(s)
    return [d["kind"] for d in s.pending_decisions]


def test_it_goes_with_the_season():
    live = lambda *ids: {"current_round": 1, "series": [{"round_index": 1, "status": "active", "team_high_id": ids[0], "team_low_id": ids[1]}]}
    assert len(_left(_s())) == 2
    assert len(_left(_s(phase="playoffs", playoff_live=live("5", "7")))) == 2
    assert _left(_s(phase="playoffs", playoff_live=live("6", "7"))) == ["press"]
    assert _left(_s(phase="offseason")) == ["press"]
    assert _left(_s(phase="preseason", calendar_cursor=0)) == ["press"], "left over from last season"
