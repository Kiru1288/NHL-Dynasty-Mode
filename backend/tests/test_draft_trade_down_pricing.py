"""Trade-down packages priced on one evaluator scale. Hand values, no sim."""

import random
from types import SimpleNamespace

from services.draft_day_trade_offers import (
    _BAND_CANT_REFUSE,
    _BAND_PAY_UP,
    _BAND_STANDARD,
    _choose_trade_down_combo,
    _eligible_trade_down_player,
    _grade_from_ratio,
    _package_note,
    _user_trade_down_span,
)


SEND = 77.92  # #10, round bump, no window
PICK_20 = 56.48
PICK_40 = 35.42
PICK_56 = 28.25
PICK_80 = 15.29
PICK_95 = 13.40
PICK_112 = 11.66
FUTURE_FIRST = 57.0


class _Roll:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def _pick(pid, value):
    return {"id": pid, "kind": "pick", "value": value}


def test_ten_to_twenty_standard_is_a_third_and_a_fourth():
    chosen = _choose_trade_down_combo(
        SEND,
        PICK_20,
        [_pick("80", PICK_80), _pick("112", PICK_112)],
        [],
        _BAND_STANDARD,
        _Roll(0.5),
    )
    assert chosen is not None
    assert {a["id"] for a in chosen["assets"]} == {"80", "112"}
    assert abs(chosen["ratio"] - (PICK_20 + PICK_80 + PICK_112) / SEND) < 1e-9
    assert 1.00 <= chosen["ratio"] <= 1.10
    grade, letter, style = _grade_from_ratio(chosen["ratio"])
    assert (grade, letter, style) == ("Lean +", "B+", "standard")
    assert "more value" in _package_note(chosen["ratio"])


def test_a_roster_player_is_not_a_sweetener():
    veteran = SimpleNamespace(id="vet", age=26, retired=False, identity=SimpleNamespace(age=26))
    team = SimpleNamespace(roster=[veteran], ahl_roster=[], prospect_pool=[])
    assert _eligible_trade_down_player(team, veteran) is False
    # A young prospect can be considered. A 26-year-old on the NHL roster cannot,
    # so #10 -> #20 never becomes "later pick plus a roster player".
    kid = SimpleNamespace(id="kid", age=21, retired=False, identity=SimpleNamespace(age=21))
    pool_team = SimpleNamespace(roster=[], ahl_roster=[], prospect_pool=[kid])
    assert _eligible_trade_down_player(pool_team, kid) is True


def test_player_is_flavour_only_when_picks_already_fit():
    picks = [_pick("80", PICK_80), _pick("112", PICK_112)]
    player = {"id": "kid", "kind": "player", "value": 22.0}
    kept = _choose_trade_down_combo(SEND, PICK_20, picks, [player], _BAND_STANDARD, _Roll(0.5))
    assert kept is not None and all(a["kind"] == "pick" for a in kept["assets"])
    flavoured = _choose_trade_down_combo(SEND, PICK_20, picks, [player], _BAND_STANDARD, _Roll(0.0))
    assert flavoured is not None and any(a["kind"] == "player" for a in flavoured["assets"])


def test_ten_to_forty_with_one_second_only_a_desperate_club_pays_a_future_first():
    picks = [_pick("56", PICK_56), _pick("y1", FUTURE_FIRST)]
    # #40 + a future 1st is ~1.19 for #10: past the tightened pay-up band (1.04-1.16),
    # so only a club that "can't refuse" (desperate, their No. 1, short climb) makes it.
    assert _choose_trade_down_combo(SEND, PICK_40, picks, [], _BAND_STANDARD, _Roll(0.5)) is None
    assert _choose_trade_down_combo(SEND, PICK_40, picks, [], _BAND_PAY_UP, _Roll(0.5)) is None
    paid = _choose_trade_down_combo(SEND, PICK_40, picks, [], _BAND_CANT_REFUSE, _Roll(0.5))
    assert paid is not None
    assert [a["id"] for a in paid["assets"]] == ["y1"]
    ratio = (PICK_40 + FUTURE_FIRST) / SEND
    assert abs(paid["ratio"] - ratio) < 1e-9
    assert _grade_from_ratio(paid["ratio"])[0] == "Steal"


def test_ten_to_ninety_five_with_one_second_does_not_call():
    picks = [_pick("56", PICK_56)]
    for band in (_BAND_STANDARD, _BAND_PAY_UP, _BAND_CANT_REFUSE):
        assert _choose_trade_down_combo(SEND, PICK_95, picks, [], band, _Roll(0.5)) is None


def test_grade_meter_and_ratio_are_the_same_number():
    send, recv = SEND, PICK_20 + PICK_80 + PICK_112
    ratio = recv / send
    grade, letter, style = _grade_from_ratio(ratio)
    meter = {"user_send_value": round(send, 2), "user_receive_value": round(recv, 2), "value_grade": letter}
    meter_ratio = meter["user_receive_value"] / meter["user_send_value"]
    assert abs(meter_ratio - ratio) < 0.001
    assert _grade_from_ratio(meter_ratio) == (grade, letter, style)
    assert style == "standard"


def test_user_span_stops_at_the_next_round():
    assert _user_trade_down_span(10, 224) == 54
    assert _user_trade_down_span(70, 224) == 58
    assert _user_trade_down_span(2, 19) == 17


def test_desk_is_stable_across_refreshes():
    from services.draft_day_trade_offers import generate_draft_day_trade_offers
    import services.franchise_entry_draft as fed
    import services.franchise_sim as fs

    order = [
        {"team_id": "ott" if i == 2 else f"t{i}", "overall_pick": i, "round": 1, "pick_in_round": i, "pick_id": f"p{i}"}
        for i in range(1, 20)
    ]
    available = [
        {"key": f"pr{i}", "name": f"Prospect {i}", "position": "C", "rank": i} for i in range(1, 9)
    ]
    state = {
        "draft_started": True,
        "draft_completed": False,
        "overall_pick": 2,
        "draft_order": order,
        "draft_year": 2026,
        "current_team_id": "ott",
    }
    session = SimpleNamespace(
        user_team_id="ott",
        draft_state=state,
        team_by_id={},
        sim=SimpleNamespace(league=None, rng=random.Random(1)),
    )
    boards = {"n": 0}

    def _board(*_a, **_k):
        boards["n"] += 1
        return [
            {**available[0], "team_board_rank": 1, "team_board_score": 100},
            {**available[1], "team_board_rank": 2, "team_board_score": 90},
        ]

    orig = (fed._available_entries, fed._ensure_draft_cache, fed.build_team_draft_board, fs.get_cached_draft_class_rankings)
    try:
        fs.get_cached_draft_class_rankings = lambda *_a, **_k: {"entries": available}
        fed._available_entries = lambda *_a, **_k: available
        fed._ensure_draft_cache = lambda *_a, **_k: {}
        fed.build_team_draft_board = _board
        snapshots = [generate_draft_day_trade_offers(session, state, max_offers=12) for _ in range(5)]
    finally:
        fed._available_entries, fed._ensure_draft_cache, fed.build_team_draft_board, fs.get_cached_draft_class_rankings = orig

    assert boards["n"] > 0
    # Four of the five refreshes must not rebuild the desk.
    assert boards["n"] < 40
    assert all(snap == snapshots[0] for snap in snapshots)
    assert state.get("trade_offers_key")
