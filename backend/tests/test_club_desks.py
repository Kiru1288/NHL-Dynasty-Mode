"""Captain choice, TV rights table, fan mail, headlines, and the single sim slot."""
import copy
import random
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "backend", ROOT / "SimEngine"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.sim_engine.world import morale as wm  # noqa: E402
from services import captain_choice, drama_events, fan_mail, sim_guard, sim_jobs, social_headlines, tv_rights  # noqa: E402
from services.franchise_sim import start_franchise  # noqa: E402


@pytest.fixture(scope="module")
def base():
    return start_franchise(team_query="Dallas", head_coach_name="Test", coach_archetype="balanced", seed=7, player_universe="generated")


@pytest.fixture
def s(base):
    return copy.deepcopy(base)


def roster(s):
    return s.team_by_id[str(s.user_team_id)].roster


def morale(s):
    return [wm.get_morale_100(p) for p in roster(s)]


# ------------------------------------------------------------------ captain
def test_every_player_can_be_named_captain(s):
    assert captain_choice.is_open(s)
    offered = {r["player_id"] for r in captain_choice.options(s)["players"]}
    assert len(offered) == len(roster(s))
    last = captain_choice.options(s)["players"][-1]["player_id"]
    captain_choice.decide(s, last)
    assert not captain_choice.is_open(s)


def test_no_captain_hurts_the_whole_room(s):
    before = morale(s)
    captain_choice.decide(s, None)
    assert all(b < a for a, b in zip(before, morale(s)))
    assert not captain_choice.is_open(s)


# ------------------------------------------------------------------ TV rights
def test_expired_tv_deal_opens_a_table_you_can_settle(s):
    s.phase = "regular"
    drama_events._state(s).pop("tv", None)
    tv_rights.tick(s)
    p = tv_rights.payload(s)
    assert p["open"] and len(p["bidders"]) >= 3 and p["days_left"] == tv_rights.DEADLINE_DAYS
    bid = p["bidders"][0]["id"]
    tv_rights.counter(s, bid, p["fair"] * 1.05, 3)
    tv_rights.sign(s, next(b["id"] for b in tv_rights.payload(s)["bidders"] if b["status"] == "open"))
    assert not tv_rights.payload(s)["open"]
    tv_rights.tick(s)
    assert tv_rights.table(s) is None  # a signed club is not asked again


# ------------------------------------------------------------------ fan mail
def test_letters_never_judge_a_season_that_has_not_been_played(s):
    letters = fan_mail.mailbag(s)["letters"]
    assert letters
    assert not {"record", "slump", "star", "home"} & {x["topic"] for x in letters}
    assert all(len(x["replies"]) >= 2 for x in letters)


def test_a_letter_is_answered_once_and_moves_what_it_says(s):
    x = fan_mail.mailbag(s)["letters"][0]
    r = next((r for r in x["replies"] if r["effects"].get("fan_confidence")), x["replies"][0])
    row = fan_mail.answer(s, x["id"], r["id"])
    want = r["effects"].get("fan_confidence", 0)
    assert (row["fan_confidence_after"] - row["fan_confidence_before"]) * (want or 1) >= 0
    with pytest.raises(ValueError):
        fan_mail.answer(s, x["id"], r["id"])


def test_a_broken_promise_costs_more_than_a_kept_one_gives():
    assert abs(fan_mail.BROKEN["fan_confidence"]) > fan_mail.KEPT["fan_confidence"]


def test_promise_to_keep_a_player_is_checked(s):
    p = roster(s)[0]
    f = fan_mail.Facts(s)
    q = {"kind": "keep", "player_id": f.pid(p), "season": fan_mail._season(s), "day": fan_mail._cursor(s), "days": 60}
    assert fan_mail._verdict(s, q, f) is None
    other = next(t for t in s.sim.league.teams if str(t.team_id) != str(s.user_team_id))
    roster(s).remove(p)
    other.roster.append(p)
    assert fan_mail._verdict(s, q, fan_mail.Facts(s)) is False


# ------------------------------------------------------------------ headlines
def _head(**p):
    return social_headlines.add_headline({"id": "a", **p}, {"1": {"nick": "Senators"}, "2": {"nick": "Leafs"}}, {"OTT": "Senators"})


def test_a_final_reads_as_a_headline():
    p = _head(kind="final", cat="game", text="FINAL: OTT 5, TOR 0. Ullmark made 30 saves.",
              attach={"type": "score", "status": "Final", "home": {"id": "1", "score": 5}, "away": {"id": "2", "score": 0}})
    assert "Senators" in p["headline"] and "Leafs" in p["headline"] and "FINAL" not in p["headline"]
    assert p["deck"] == "Ullmark made 30 saves."


def test_a_quote_is_never_cut_in_half():
    p = _head(kind="recap", cat="game", text='Green after the loss: "Not good enough. We know it." OTT now 3-1-1.')
    assert p["headline"].count('"') == 2 and p["deck"] == "OTT now 3-1-1."


def test_trade_wording_names_what_each_club_gets():
    rows = [{"club": "Leafs", "got": ["Brady Tkachuk"], "picks": 1}, {"club": "Senators", "got": [], "picks": 2}]
    assert social_headlines.trade_line(rows) == "The Leafs get Brady Tkachuk and a draft pick. The Senators get 2 draft picks."
    assert social_headlines.trade_title(rows, "Brady Tkachuk") == "The Leafs trade for Brady Tkachuk. Going back: 2 draft picks"


# ------------------------------------------------------------------ one sim at a time, without a 409
def test_a_sim_waits_for_the_slot_instead_of_failing():
    held = threading.Event()

    def hold():
        with sim_guard.exclusive_sim("wait-test"):
            held.set()
            time.sleep(0.4)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(2)
    with sim_guard.waiting_sim("wait-test", 3) as got:
        assert got
    t.join()
    assert sim_jobs.WAIT_FOR_SLOT_SEC >= 30


# ------------------------------------------------------------------ fights
def test_fights_happen_at_a_real_rate(base):
    from app.sim_engine.gameplay import fights

    teams = base.sim.league.teams[:2]
    skaters = [[p for p in t.roster if str(getattr(p.identity.position, "value", "")) != "G"][:18] for t in teams]
    rng = random.Random(3)
    rating = lambda p, k: float((p.ratings or {}).get(k) or 50)  # noqa: E731
    n = sum(len(fights.roll_fights(rng, skaters[0], skaters[1], rating)) for _ in range(1500)) / 1500
    assert 0.10 <= n <= 0.45


# ------------------------------------------------------------------ sub-ratings mean something
def test_wingers_are_not_faceoff_aces(base):
    from app.sim_engine.entities.ratings_model import faceoff_rating

    rng = random.Random(1)
    centres = [faceoff_rating("C", 85, rng) for _ in range(200)]
    wings = [faceoff_rating("RW", 95, rng) for _ in range(200)]
    assert max(wings) < 85 and sum(wings) / 200 < sum(centres) / 200 - 10
    assert faceoff_rating("C", 80, rng, 0.58) > faceoff_rating("C", 80, rng, 0.42)
