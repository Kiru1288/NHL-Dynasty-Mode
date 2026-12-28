"""Emergency goalie: one home night, for either club, then he is gone again."""
from types import SimpleNamespace as NS

import pytest

from services import emergency_goalie as e


@pytest.fixture
def s(monkeypatch):
    pops, fans = [], []
    monkeypatch.setattr(e, "_pop", lambda s, k, h, *a: pops.append((k, h)))
    monkeypatch.setattr(e, "_fans", lambda s, b: fans.append(b))
    monkeypatch.setattr(e, "_make", lambda s, man, tid, ovr: NS(id="E", is_emergency=True, ovr=ovr))
    t = {"1": NS(name="Leafs", roster=[NS(id="g")]), "2": NS(name="Bruins", roster=[NS(id="h")])}
    return NS(session_id="t", user_team_id="1", season_calendar_year=2028, phase="regular", calendar_cursor=40, team_by_id=t, player_season_stats={}, pops=pops, fans=fans)


@pytest.mark.parametrize("side,team,won,fan", [("us", "1", True, 6.0), ("us", "1", False, 2.0), ("them", "2", True, -1.0), ("them", "2", False, 1.0)])
def test_one_night_then_he_goes_home(s, side, team, won, fan):
    st = e.state(s)
    st.update(day=30, side=side)
    e.dress(s, "2", "1", 40)                            # an away game is never the night
    e.dress(s, "1", "2", 40, playoff=True)
    assert st["night"] is None
    e.dress(s, "1", "2", 40)
    e.dress(s, "1", "2", 40)                            # watched and simulated: he is dressed once
    assert [len(t.roster) for t in s.team_by_id.values()] == ([2, 1] if team == "1" else [1, 2]) and s.team_by_id[team]._ebug.id == "E"
    s.player_season_stats["E"] = {"shots_against": 30, "ga": 3, "w": int(won)}
    s.calendar_cursor = 41
    e.tick(s)
    assert all(len(t.roster) == 1 and not getattr(t, "_ebug", None) for t in s.team_by_id.values()) and st["night"] is None and st["day"] is None
    assert st["past"][0]["saves"] == 27 and st["past"][0]["won"] is won and s.fans == [fan] and s.pops[-1][0] == "after"


def test_pick_once_and_a_hero_comes_back(s):
    st = e.state(s)
    e.act(s, {"do": "pick", "id": st["men"][2]["id"]})
    with pytest.raises(ValueError):
        e.act(s, {"do": "pick", "id": st["men"][0]["id"]})
    hero = st["men"][2]["name"]
    st["past"] = [{"name": hero}]
    s.season_calendar_year += 1
    men = e.state(s)["men"]
    assert men[0]["name"] == hero and men[0]["back"] and len(men) == 3 and len({m["id"] for m in men}) == 3 and e.state(s)["pick"] is None
