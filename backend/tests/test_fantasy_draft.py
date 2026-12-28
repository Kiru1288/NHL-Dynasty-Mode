"""Fantasy draft: snake order, roster limits, the cap, and a day that cannot be simulated before it is over."""
from types import SimpleNamespace as NS

import pytest

from services import fantasy_draft as fd


def _st(clubs=4, rounds=3):
    ids = [str(i) for i in range(clubs)]
    return ids, NS(fantasy_draft={"status": "open"})


def test_pending_only_while_the_draft_is_open_or_unread():
    assert not fd.pending(NS())
    assert fd.pending(NS(fantasy_draft={"status": "open"}))
    assert not fd.pending(NS(fantasy_draft={"status": "closed"}))


def test_no_draft_means_no_room_and_no_actions():
    s = NS(user_team_id="0", team_by_id={})
    assert fd.payload(s) == {"open": False}
    with pytest.raises(ValueError):
        fd.act(s, {"do": "auto"})


def test_a_day_cannot_be_played_before_the_draft_is_over():
    from services.franchise_sim import advance_franchise_day

    res = advance_franchise_day(NS(session_id="t", fantasy_draft={"status": "open"}))
    assert res.get("stopped_reason", res.get("reason")) == "fantasy_draft"


def test_limits_add_up_to_a_full_roster():
    assert sum(fd.LIMIT.values()) == fd.ROUNDS == 23
