"""CPU clubs actually call the user, with a real overall and a package coming back."""

from services.cpu_inbound_offers import (
    _ovr,
    _pos,
    maybe_generate_inbound_offer,
    package_matches_open_inbound,
)
from services.franchise_sim import start_franchise
from app.sim_engine.trades.trade_value import _pos_group


def test_cpu_call_uses_real_overall_and_stores_a_package():
    session = start_franchise(
        team_query="Toronto Maple Leafs",
        head_coach_name="Calls",
        coach_archetype="balanced",
        seed=42,
        warm_draft_cache=False,
    )
    session.phase = "regular"
    session.cpu_inbound_trade_offers = []
    user = session.team_by_id[str(session.user_team_id)]
    ovrs = [_ovr(p) for p in list(user.roster or [])]
    assert ovrs and min(ovrs) >= 50, ovrs
    groups = {_pos_group(_pos(p)) for p in list(user.roster or [])}
    assert {"C", "D", "W"} <= groups

    offer = None
    for day in range(0, 30):
        session.cpu_inbound_trade_offers = []
        offer = maybe_generate_inbound_offer(session, day)
        if offer:
            break
    assert offer, "no call landed in the first 30 days"
    assert list(offer.get("user_gets") or []), offer
    assert offer.get("status") == "open"
    assert offer.get("inbound") is True
    assert session.cpu_inbound_trade_offers

    popups = list(getattr(session, "pending_ui_popups", None) or [])
    assert any(p.get("presentation_type") == "trade_call" for p in popups), popups
    assert any(p.get("interrupt_sim") for p in popups if p.get("presentation_type") == "trade_call")


def test_accepting_the_cpus_own_package_matches():
    class _P:
        def __init__(self, pid):
            self.id = pid

    class _T:
        def __init__(self, tid, ids):
            self.team_id = tid
            self.roster = [_P(i) for i in ids]
            self.ahl_roster = []
            self.prospect_pool = []

    class _L:
        teams = [_T("7", ["NHL_111"]), _T("10", ["222"])]

    class _Sim:
        league = _L()

    class _S:
        user_team_id = "7"
        calendar_cursor = 10
        season_calendar_year = 2026
        sim = _Sim()

    session = _S()
    session.cpu_inbound_trade_offers = [{
        "offer_id": "inb_1",
        "status": "open",
        "season_year": 2026,
        "expires_day": 15,
        "partner_team_id": "10",
        "user_gives": [{"type": "player", "id": "NHL_111", "retained": 0}],
        "user_gets": [{"type": "player", "id": "222", "retained": 0}, {"type": "pick", "id": "p1"}],
    }]
    package = {
        "10": [{"type": "player", "id": "111", "retained": 0}],
        "7": [{"type": "pick", "id": "p1"}, {"type": "player", "id": "NHL_222"}],
    }
    assert package_matches_open_inbound(session, package)
    changed = {
        "10": [{"type": "player", "id": "111"}, {"type": "pick", "id": "extra"}],
        "7": [{"type": "player", "id": "222"}],
    }
    assert not package_matches_open_inbound(session, changed)
