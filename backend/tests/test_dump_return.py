"""A club in cap trouble never gives a good player away for nothing."""
from types import SimpleNamespace as NS

import app.sim_engine.trades.trade_asset as ta
import app.sim_engine.trades.trade_value as tv
from services import contract_economy as c


def _offer(monkeypatch, value, share=0.6):
    worth = {"p1": 200.0, "p2": 70.0, "p3": 30.0, "p4": 14.0, "p5": 6.0}
    monkeypatch.setattr(ta, "find_player_in_organization", lambda t, pid: (NS(), None))
    monkeypatch.setattr(tv, "evaluate_player_asset_value", lambda *a, **k: {"total": value})
    monkeypatch.setattr(tv, "evaluate_pick_asset_value", lambda row, *a, **k: {"total": worth[row["id"]]})
    monkeypatch.setattr(c, "_select_team_trade_pick", lambda t, l, min_round, max_round: {"pick_id": f"p{min_round}", "year": 2030, "round": min_round})
    league = NS(draft_pick_registry={k: {"id": k} for k in worth})
    sent = {"2": [{"type": "player", "id": "x", "team": "1"}, {"type": "pick", "id": "own", "team": "1"}]}
    return c._fair_dump_return(NS(team_id="1"), NS(team_id="2"), league, {}, sent, share)


def test_a_good_player_brings_picks_and_no_sweetener_goes_along(monkeypatch):
    out = _offer(monkeypatch, 170.0)
    assert [a["round"] for a in out["1"]] == [2, 3]
    assert [a["type"] for a in out["2"]] == ["player"] and all(a["team"] == "2" for a in out["1"])


def test_a_bad_contract_is_still_a_dump(monkeypatch):
    assert _offer(monkeypatch, 5.0) is None
