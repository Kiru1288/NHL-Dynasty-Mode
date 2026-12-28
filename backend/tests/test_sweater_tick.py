"""Numbers are handed out when a roster changes, not only when a live game is opened."""
from types import SimpleNamespace as NS

from services import sweater_numbers as sn


def test_new_men_get_a_number_and_nobody_shares_one(monkeypatch):
    monkeypatch.setattr(sn, "retired_numbers", lambda s, t: {99})
    man = lambda i, n=None: NS(id=i, sweater_number=n, position="C")
    club = NS(roster=[man("a", 9), man("b", 9), man("c")])
    s = NS(team_by_id={"1": club})
    assert sn.tick(s) == 1 and sn.tick(s) == 0
    first = {p.id: sn.shown_number(p) for p in club.roster}
    assert None not in first.values() and len(set(first.values())) == 3 and 9 in first.values()
    club.roster.append(man("d", 9))
    assert sn.tick(s) == 1
    now = {p.id: sn.shown_number(p) for p in club.roster}
    assert len(set(now.values())) == 4 and all(now[k] == v for k, v in first.items())
