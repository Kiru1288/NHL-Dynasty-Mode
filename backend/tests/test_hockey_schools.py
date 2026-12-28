"""Hockey schools: kids in the draft, a ceiling only you know, and a lifelong soft spot."""
from types import SimpleNamespace as NS

import pytest

from services.hockey_schools import shift as hs_shift
from services import hockey_schools as h


def _p(i, land, pot):
    return NS(id=f"k{land}{i}", name=f"Kid {land} {i}", age=18, ovr=50.0, pot=pot, position="C", first_draft_eligible_year=2028, identity=NS(birth_country=land))


@pytest.fixture
def s(monkeypatch):
    from services import club_building, contract_economy as ce, families, trade_trees, user_season_alerts

    teams = {str(i): NS(team_id=str(i), name=f"Club{i}", roster=[], ahl_roster=[], echl_roster=[], prospect_pool=[]) for i in range(1, 12)}
    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, calendar_cursor=5, phase="regular", team_by_id=teams, sim=NS(league=NS(free_agents=[])),
           kids=[_p(i, land, 60.0 + i) for land in ("Japan", "Latvia", "Canada", "USA", "Sweden") for i in range(8)], clubs={t: {"fund": 20.0} for t in teams}, pops=[])
    monkeypatch.setattr(families, "_class", lambda s: s.kids)
    monkeypatch.setattr(club_building, "ensure", lambda s: {"clubs": s.clubs})
    monkeypatch.setattr(club_building, "_index", lambda s: 1.0)
    monkeypatch.setattr(ce, "_player_name", lambda p: p.name)
    monkeypatch.setattr(ce, "_player_age", lambda p: p.age)
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "_player_pos", lambda p: p.position)
    monkeypatch.setattr(trade_trees, "_face", lambda p: {})
    monkeypatch.setattr(user_season_alerts, "_popup", lambda s, key, card: s.pops.append(card["headline"]))
    monkeypatch.setattr(h, "_pot", lambda p: p.pot)

    def up(p, by, floor, ready):
        p.pot, p.ovr = max(p.pot + by, floor), max(p.ovr, ready)

    monkeypatch.setattr(h, "_raise", up)
    return x


def test_opening_costs_money_and_brings_one_kid(s):
    r = h.act(s, {"do": "open", "place": "tomakomai"})
    assert s.clubs["1"]["fund"] == 17.0 and "Tomakomai" in r["message"]
    kid = h.payload(s)["mine"][0]["kids"][0]
    assert kid["pot"] >= 74 and kid["ovr"] >= 62 and kid["where"] == "In this year's draft"
    assert h.draft_notes(s)[kid["id"]].startswith("Your school in Tomakomai. Real ceiling")
    with pytest.raises(ValueError):
        h.act(s, {"do": "open", "place": "tomakomai"})
    h.act(s, {"do": "open", "place": "riga"})
    with pytest.raises(ValueError):
        h.act(s, {"do": "open", "place": "duluth"})


def test_no_money_no_school(s):
    s.clubs["1"]["fund"] = 1.0
    with pytest.raises(ValueError, match="building fund"):
        h.act(s, {"do": "open", "place": "riga"})


def test_more_kids_as_the_school_gets_older(s):
    h.act(s, {"do": "open", "place": "riga"})
    for y, n in ((2028, 2), (2029, 3), (2030, 3)):
        s.season_calendar_year = y
        s.kids = [NS(**{**vars(_p(i, "Latvia", 60.0 + i)), "id": f"{y}-{i}", "first_draft_eligible_year": y + 1}) for i in range(8)]
        h.tick(s)
        h.tick(s)                                      # once a season only
        x = next(x for x in s.schools["all"] if x["team"] == "1")
        assert sum(k["year"] == y for k in x["kids"]) == n
    assert s.pops[0] == "2 kids from your school in the draft"


def test_he_likes_your_club_and_only_yours(s):
    h.act(s, {"do": "open", "place": "riga"})
    p = next(k for k in s.kids if getattr(k, "_school", None))
    mine, other = s.team_by_id["1"], s.team_by_id["2"]
    assert h.pull(p, mine)[1] > 0 and h.pull(p, other) == ("", 0.0)
    assert h.ask_multiplier(p, mine) < 1.0 == h.ask_multiplier(p, other)
    h.act(s, {"do": "close", "place": "riga"})
    assert h.pull(p, mine)[1] > 0                      # he does not forget


def test_other_clubs_build_too_but_keep_their_secrets(s):
    h.tick(s)
    theirs = [x for x in s.schools["all"] if x["team"] != "1"]
    assert len(theirs) == h.CPU_START
    assert all("ceiling" not in v for v in h.draft_notes(s).values())


def test_a_club_takes_its_own_school_kid_a_little_sooner():
    from types import SimpleNamespace as NS

    s = NS(schools={"all": [{"team": "3", "kids": [{"id": "K"}]}]})
    assert hs_shift(s, "3", "K") > 0 and hs_shift(s, 4, "K") == 0 and hs_shift(s, "3", "Z") == 0 and hs_shift(NS(), "3", "K") == 0
