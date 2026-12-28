"""Start as the 33rd club: every rule of the expansion draft, on a generated league."""

from __future__ import annotations

import pytest

from services import expansion_club as xc
from services.franchise_sim import start_franchise


@pytest.fixture(scope="module")
def s():
    club = start_franchise(team_query="Boston Bruins", head_coach_name="X", coach_archetype="balanced", seed=77, warm_draft_cache=False,
                           new_club={"abbr": "HOU", "nickname": "Comets", "look": "teal"})
    xc.begin(club, start=True, look="teal")
    return club


def test_the_choices_are_complete():
    o = xc.options()
    assert len(o["cities"]) >= 10 and len(o["looks"]) == 8 and all(n["name"] for n in o["nicknames"])


def test_the_draft_is_open_and_the_season_waits(s):
    d = xc.payload(s)
    assert d["open"] and d["status"] == "open" and len(d["clubs"]) == 32 and "Comets" in d["club"]
    assert len(s.sim.league.teams) == 33 and xc.pending(s)
    assert all(c["rows"] for c in d["clubs"])


def test_pick_undo_and_no_second_man_from_one_club(s):
    c = xc.payload(s)["clubs"][0]
    a, b = [r["id"] for r in c["rows"] if r["ok"]][:2]
    xc.act(s, {"do": "pick", "team_id": c["team_id"], "player_id": a})
    xc.act(s, {"do": "pick", "team_id": c["team_id"], "player_id": b})
    d = xc.payload(s)
    assert d["clubs"][0]["took"] == b and d["books"]["n"] == 1
    xc.act(s, {"do": "undo", "team_id": c["team_id"]})
    assert xc.payload(s)["books"]["n"] == 0


def test_a_protected_player_cannot_be_taken(s):
    c = xc.payload(s)["clubs"][0]
    kept = {str(p.identity.name): str(p.id) for t in s.sim.league.teams if str(t.team_id) == c["team_id"] for p in t.roster}
    pid = next(v for k, v in kept.items() if k in {r["name"] for r in c["safe"]})
    try:
        xc.act(s, {"do": "pick", "team_id": c["team_id"], "player_id": pid})
    except ValueError:
        pass
    assert xc.payload(s)["clubs"][0]["took"] != pid


def test_staff_fill_gives_a_legal_team_and_nobody_is_in_two_places(s):
    xc.act(s, {"do": "fill"})
    d = xc.payload(s)
    b = d["books"]
    assert not d["problem"], d["problem"]
    assert b["n"] == 32 and b["F"] >= 14 and b["D"] >= 9 and b["G"] >= 3 and d["floor"] - 0.05 <= b["pay"] <= d["cap"]
    xc.act(s, {"do": "finish"})
    r = xc.payload(s)
    assert r["status"] == "results" and len(r["picks"]) == 32 and 1 <= r["rank"] <= 33
    seen = {}
    for t in s.sim.league.teams:
        for p in list(t.roster) + list(getattr(t, "ahl_roster", None) or []):
            assert seen.setdefault(str(p.id), t.team_id) == t.team_id, p.identity.name
    xc.act(s, {"do": "close"})
    assert not xc.pending(s) and not xc.payload(s)["open"]
