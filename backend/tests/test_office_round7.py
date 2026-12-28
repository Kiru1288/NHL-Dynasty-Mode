"""The medical room and the season machine: the rules that must not break."""
import random
from types import SimpleNamespace as NS

import pytest

from app.sim_engine.world import injuries as inj
from services import contract_economy as ce
from services import medical_room as mr
from services import season_machine as sm


def _p(pid, ovr=80.0, pos="C"):
    return NS(id=pid, name=pid, ovr=ovr, age=27, pos=pos, position=pos, psych=NS(morale=0.6), ratings={}, health=None)


@pytest.fixture
def s(monkeypatch):
    for k, f in {"_player_ovr": lambda p: p.ovr, "_player_age": lambda p, *a: p.age, "_player_name": lambda p: p.name, "_player_pos": lambda p: p.pos}.items():
        monkeypatch.setattr(ce, k, f)
    pops = []
    monkeypatch.setattr(mr, "_popup", lambda x, key, *a, **k: pops.append((key, a[0])))
    monkeypatch.setattr(mr, "_care", lambda t: 1.0)
    monkeypatch.setattr(mr, "_agent", lambda *a: None)
    monkeypatch.setattr(mr, "_suit_up", lambda *a: None)
    teams = {str(i): NS(team_id=str(i), name=f"T{i}", roster=[_p(f"{i}-{n}", 90 - n) for n in range(20)], injured_reserve=[]) for i in range(1, 21)}
    recs = {t: NS(conference="E" if int(t) <= 10 else "W", division=f"D{(int(t) - 1) // 5}", points=0, gp=0, rw=0) for t in teams}
    ids = list(teams)
    sched = [NS(day=5 + d, home_id=a, away_id=b, is_playoff=False) for d in range(20) for a, b in zip(ids[::2], ids[1::2])]
    league = NS(teams=list(teams.values()))
    sim = NS(league=league, _build_strength_map=lambda ts: {str(t.team_id): 0.5 + 0.004 * (sum(p.ovr for p in t.roster if not getattr(p, "_world_injury_games_remaining", 0)) / 20 - 80) for t in ts})
    return NS(session_id="t", season_calendar_year=2027, calendar_cursor=5, phase="regular", user_team_id="1", team_by_id=teams, sim=sim, schedule=sched, standings=NS(records=recs), pops=pops, nhl_calendar=[], chaos_index=0.5)


def _hurt(s, tier="moderate", games=10, label="Groin strain"):
    p = s.team_by_id["1"].roster[0]
    inj._set_player_injured(p, tier, games, label=label)
    return p


def test_a_head_injury_is_never_rushed(s):
    p = _hurt(s, label="Concussion")
    ok = {o["key"]: o["ok"] for o in mr.options(s, s.team_by_id["1"], p)}
    assert ok["rest"] and not ok["push"] and not ok["hurt"]
    assert not mr.act(s, {"do": "hurt", "player_id": p.id})["ok"]


def test_play_hurt_ends_healthy_or_worse(s):
    ends = set()
    for seed in range(40):
        p = _hurt(s)
        assert mr.act(s, {"do": "hurt", "player_id": p.id})["ok"] and mr._left(p) == 0 and p._hurt_edge < 0
        rng = random.Random(seed)
        while not p._med.get("end"):
            inj._play_hurt_night(p, rng)
        ends.add(p._med["end"])
        assert (mr._left(p) > 0) == (p._med["end"] == "worse")
        mr.tick(s)
        assert p._med is None and p._hurt_edge == 0.0
        inj.clear_injury(p)
        p._ovr_modifiers = []
    assert ends == {"fine", "worse"}


def test_an_operation_never_leaves_a_weak_spot(s):
    for i in range(12):
        p = _hurt(s, "major", 30, "Broken wrist")
        assert mr.act(s, {"do": "operate", "player_id": p.id})["ok"] and mr._left(p) > 30
        mr.tick(s)
        inj.clear_injury(p)
        mr.tick(s)
        mr.tick(s)
        assert getattr(p, "_weak_spot", None) is None


def test_playoff_injuries_count_down(s, monkeypatch):
    from services import franchise_sim as fs

    monkeypatch.setattr(fs, "_heal_farm_players", lambda t: None)
    s.injuries_enabled = False
    p = _hurt(s, games=2)
    a, b = s.team_by_id["1"], s.team_by_id["2"]
    mr.after_playoff_game(s, a, b, random.Random(1))
    mr.after_playoff_game(s, a, b, random.Random(1))
    assert mr._left(p) == 0


def test_the_machine_adds_up(s):
    r = sm.play(s, runs=400)
    c = r["clubs"]
    assert round(sum(x["in"] for x in c.values())) == 1600 and round(sum(x["cup"] for x in c.values())) == 100
    assert 20 * 10 * 2 <= sum(x["pts"] for x in c.values()) <= 20 * 10 * 3


def test_a_star_helps_and_nothing_really_moves(s):
    before = [p.id for p in s.team_by_id["1"].roster]
    for p in s.team_by_id["3"].roster[:8]:
        p.ovr = 99.0
    r = sm.act(s, {"get": [p.id for p in s.team_by_id["3"].roster[:8]], "give": [p.id for p in s.team_by_id["1"].roster[-8:]]})
    assert r["ok"] and r["result"]["in"][1] > r["result"]["in"][0]
    assert [p.id for p in s.team_by_id["1"].roster] == before and len(s.team_by_id["3"].roster) == 20
    assert not sm.act(s, {})["ok"]


def test_the_machine_is_off_in_the_playoffs(s):
    s.phase = "playoffs"
    assert sm.payload(s) == {"on": False} and not sm.act(s, {"hurt": ["1-0"]})["ok"]


# ---------------------------------------------------------------- families
def _bro(pid, name, ovr=80.0, age=25, real=True, city="Oslo"):
    p = _p(pid, ovr)
    p.name, p.age = name, age
    p.identity = NS(birth_country="Norway", birth_city="Unknown" if real else city)
    return p


@pytest.fixture
def fam(s, monkeypatch):
    from services import families as f

    pops = []
    monkeypatch.setattr(f, "_popup", lambda x, key, head, *a, **k: pops.append(head))
    monkeypatch.setattr(f, "_agent", lambda *a: None)
    s.team_by_id["1"].roster += [_bro("a", "Jack Hughes"), _bro("b", "Luke Hughes", age=22)]
    s.team_by_id["2"].roster += [_bro("c", "Quinn Hughes", age=27), _bro("d", "Ole Berg", age=24, real=False), _bro("r", "Tom Holm", age=24)]
    s.sim.league.development_leagues = [{"teams": [{"players": [_bro("y", "Per Berg", 60, 18, real=False), _bro("z", "Nils Holm", 60, 18, real=False)]}]}]
    f.tick(s)
    return s, f, pops


def test_only_real_brothers_for_real_players(fam):
    s, f, _ = fam
    pairs = {tuple(x) for x in s.families["pairs"]}
    assert ("a", "b") in pairs and ("c", "a") in pairs and ("d", "y") in pairs
    assert not any("r" in x for x in pairs)          # a real man is never given an invented brother
    assert f.draft_notes(s) == {"y": "Ole Berg, T2"}


def test_he_asks_less_beside_his_brother(fam):
    s, f, _ = fam
    q = next(p for p in s.team_by_id["2"].roster if p.id == "c")
    assert f.ask_multiplier(q, s.team_by_id["1"]) < 1.0 == f.ask_multiplier(q, s.team_by_id["3"])


def test_splitting_brothers_hurts_and_reuniting_helps(fam):
    s, f, pops = fam
    one, two = s.team_by_id["1"], s.team_by_id["2"]
    luke = next(p for p in one.roster if p.id == "b")
    jack = next(p for p in one.roster if p.id == "a")
    assert jack._family_edge == 1.0 and not pops
    one.roster.remove(luke)
    two.roster.append(luke)
    f.tick(s)
    assert jack.psych.morale < 0.5 and jack._family_edge == 0.0 and pops == ["Jack Hughes lost his brother", "Jack Hughes against his brother"]
    two.roster.remove(luke)
    one.roster.append(luke)
    f.tick(s)
    assert pops[-1] == "The Hughes brothers are together" and jack._family_edge == 1.0


# ---------------------------------------------------------------- the 50-contract limit
def test_a_farm_veteran_with_an_object_contract_can_free_a_slot():
    from services import contract_economy as ce

    class C:
        contract_type, type, aav_m, cap_hit_m, years_remaining = "STANDARD", "STANDARD", 0.85, 0.85, 2

    p = NS(id="x", name="Farm Hand", age=26, ovr=67.0, contract=C(), position="C", retired=False)
    t = NS(roster=[], ahl_roster=[p], echl_roster=[], prospect_pool=[])
    before = ce._count_team_contract_slots(t)
    assert before == 1 and ce._cpu_free_contract_slot(t, 99.0)
    assert ce._count_team_contract_slots(t) == 0


def test_a_club_over_the_limit_finds_someone_when_salaries_have_grown():
    from services import contract_economy as ce

    std = {"contract_type": "STANDARD", "type": "STANDARD", "aav_m": 1.6, "cap_hit_m": 1.6, "years_remaining": 1, "is_nhl_spc": True}
    vet = NS(id="v", name="Old Farmhand", age=30, ovr=74.0, ratings={"dev_potential": 78.0}, contract=dict(std), position="D", retired=False)
    kid = NS(id="k", name="Slow Talent", age=24, ovr=71.0, ratings={"dev_potential": 90.0}, contract=dict(std), position="C", retired=False)
    t = NS(roster=[], ahl_roster=[kid, vet], echl_roster=[], prospect_pool=[])
    assert not ce._cpu_free_contract_slot(t, 98.0)                # not over the limit: a $1.6M man stays
    assert ce._cpu_free_contract_slot(t, 99.0)
    assert ce.uses_nhl_contract_slot(kid) and not ce.uses_nhl_contract_slot(vet)


def test_a_full_club_cuts_a_weak_kid_not_a_talent():
    from services import contract_economy as ce

    elc = {"contract_type": "ELC", "type": "ELC", "aav_m": 0.95, "cap_hit_m": 0.95, "years_remaining": 2, "is_nhl_spc": True}
    weak = NS(id="w", name="Weak Kid", age=21, ovr=65.0, ratings={"dev_potential": 74.0}, contract=dict(elc), position="C", retired=False)
    star = NS(id="s", name="Star Kid", age=20, ovr=64.0, ratings={"dev_potential": 93.0}, contract=dict(elc), position="C", retired=False)
    t = NS(roster=[], ahl_roster=[star, weak], echl_roster=[], prospect_pool=[])
    assert ce._count_team_contract_slots(t) == 2 and ce._cpu_free_contract_slot(t, 82.0)
    assert ce._count_team_contract_slots(t) == 1 and ce.uses_nhl_contract_slot(star)
    assert not ce._cpu_free_contract_slot(t, 82.0)                 # a real prospect is never cut
