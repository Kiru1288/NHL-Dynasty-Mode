"""Arena name: paid once a year, ends on time, leaving early costs, a new job is a new building."""
from types import SimpleNamespace as NS

import pytest

from services import naming_rights as n


@pytest.fixture
def s(monkeypatch):
    fund, pops, fans = {"1": {"fund": 5.0}, "2": {"fund": 0.0}}, [], []
    monkeypatch.setattr("services.club_building.ensure", lambda s: {"clubs": fund})
    monkeypatch.setattr(n, "_index", lambda s: 1.0)
    monkeypatch.setattr(n, "_old_name", lambda s: "Old Barn")
    monkeypatch.setattr(n, "_pop", lambda s, k, *a: pops.append(k))
    monkeypatch.setattr(n, "_fans", lambda s, b: fans.append(b))
    return NS(session_id="t", user_team_id="1", season_calendar_year=2028, phase="preseason", team_by_id={"1": NS(city="Halifax"), "2": NS(city="Moncton")}, fund=fund, pops=pops, fans=fans)


def test_a_deal_pays_every_year_and_ends(s):
    n.tick(s)
    P = n.payload(s)
    assert [o["kind"] for o in P["offers"]] == ["safe", "loud", "proud"] and P["name"] == "Old Barn" and s.pops == ["first"]
    o = P["offers"][2]
    n.act(s, {"do": "sign", "id": "proud"})
    with pytest.raises(ValueError):
        n.act(s, {"do": "sign", "id": "safe"})
    assert n.name_for(s, "1") == o["name"] and not n.name_for(s, "2") and s.fans == [3.0]
    for k in range(o["years"] - 1):
        s.season_calendar_year += 1
        n.tick(s), n.tick(s)
        assert n.name_for(s, "1")
    assert s.fund["1"]["fund"] == pytest.approx(5.0 + o["money"] * o["years"])
    s.season_calendar_year += 1
    n.tick(s)
    assert not n.name_for(s, "1") and s.pops[-1] == "out" and len(n.payload(s)["offers"]) == 3


def test_leaving_early_costs_a_year(s):
    n.tick(s)
    n.act(s, {"do": "sign", "id": "loud"})
    n.act(s, {"do": "leave"})
    assert s.fund["1"]["fund"] == pytest.approx(5.0) and n.payload(s)["past"][0]["why"] == "You ended it"
    n.act(s, {"do": "sign", "id": "safe"})
    s.fund["1"]["fund"] = 0.0
    with pytest.raises(ValueError):
        n.act(s, {"do": "leave"})


def test_a_shaky_company_can_go_broke_and_a_new_job_starts_clean(s, monkeypatch):
    n.tick(s)
    n.act(s, {"do": "sign", "id": "loud"})
    monkeypatch.setitem(n.KIND["loud"], "risk", 1.0)
    s.season_calendar_year += 1
    n.tick(s)
    assert s.pops[-1] == "broke" and not n.name_for(s, "1")
    s.user_team_id = "2"
    n.tick(s)
    assert len(n.payload(s)["offers"]) == 3 and not n.payload(s)["past"]
