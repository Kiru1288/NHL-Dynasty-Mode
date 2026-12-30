"""Player cards: percentiles at a man's own position, wins from what he does, and what that is worth next to his pay."""
import random
from types import SimpleNamespace as NS

import pytest

from services import player_card as c


def _line(pos, tid, r, **up):
    gp, d = 60, pos == "D"
    d = dict(pos=pos, tid=tid, gp=gp, toi_sec=gp * r.uniform(800, 1300), pp_toi_sec=gp * 120, pk_toi_sec=gp * 60, g=r.randint(8, 24), a=r.randint(10, 30),
             primary_assists=r.randint(6, 18), ixg=r.uniform(9, 22), pim=r.randint(8, 40), blk=r.randint(20, 80), ppg=3, ppa=5, xgf=r.uniform(35, 45),
             xga=r.uniform(35, 45), fow=100, fol=100, pk_saved=r.uniform(-2, 2), cf=1000, ca=1000, ev=gp * 0.25, on_off=r.uniform(-3, 3), on_def=r.uniform(-3, 3))
    if pos == "G":
        d = dict(pos=pos, tid=tid, gp=40, toi_sec=40 * 3600, shots_against=1100, ga=r.randint(95, 125), goalie_xga=110, w=r.randint(12, 28), so=r.randint(0, 5), qs=r.randint(14, 28))
    d.update(up)
    return d


@pytest.fixture
def rows():
    r = random.Random(4)
    out = {f"{pos}{i}": _line(pos, str(i % 8), r) for pos in ("C", "LW", "RW", "D", "G") for i in range(32)}
    out["star"] = _line("C", "1", r, toi_sec=60 * 1300, g=40, ixg=32, primary_assists=34, a=50, xgf=66, xga=36, pim=6, on_off=9, on_def=5)
    out["dud"] = _line("C", "2", r, toi_sec=60 * 1200, g=3, ixg=9, primary_assists=2, a=5, xgf=26, xga=54, pim=90, on_off=-9, on_def=-6)
    return out


def test_the_star_leads_his_own_position_only(rows):
    v = c._view([c._season(rows)])
    assert v["star"]["top"] >= 97 and v["dud"]["top"] <= 3
    assert v["star"]["peers"] == 98 and v["D1"]["peers"] == 32
    assert set(v["star"]["pct"]) == set(c.TILES["F"]) and set(v["G1"]["pct"]) == set(c.TILES["G"])
    assert all(1 <= p <= 99 for m in v.values() for p in m["pct"].values() if p is not None)


def test_the_parts_add_up_to_the_wins(rows):
    for m in c._view([c._season(rows)]).values():
        assert m["war"] == pytest.approx((sum(m["parts"].values()) + m["spare"]) / c.GOALS_PER_WIN)


def test_a_hot_week_is_not_a_season(rows):
    rows["week"] = _line("C", "3", random.Random(1), gp=4, toi_sec=4 * 1200, g=6, ixg=2.5, primary_assists=4, a=5, pp_toi_sec=400, pk_toi_sec=0, xgf=6, xga=2, ev=1.2, on_off=1, on_def=1, ppg=0, ppa=0, pim=0, fow=0, fol=0, pk_saved=0)
    v = c._view([c._season(rows)])
    assert v["week"]["short"] and v["week"]["war"] < v["star"]["war"]


def test_a_man_who_never_plays_the_power_play_has_no_grade_for_it(rows):
    rows["C5"].update(pp_toi_sec=100, ppg=0, ppa=0)
    v = c._view([c._season(rows)])
    assert v["C5"]["pct"]["pp"] is None and v["C6"]["pct"]["pp"] is not None


def test_last_season_still_counts_but_less(rows):
    old = {k: dict(x) for k, x in rows.items()}
    old["C7"] = dict(rows["star"], tid="7")
    now, both = c._view([c._season(rows)]), c._view([c._season(rows), c._season(old)])
    assert now["C7"]["war"] < both["C7"]["war"] < both["star"]["war"]
    assert both["C7"]["seasons"] == 2


def test_attack_and_defence_add_up_and_defence_is_the_shots_he_takes_away(rows):
    rows["wall"] = dict(rows["C3"], on_def=8.0)
    v = c._view([c._season(rows)])
    for k, m in v.items():
        if m["g"] != "G":
            assert m["att"] + m["dfn"] == pytest.approx(m["war"])
    assert v["wall"]["dfn"] > v["C3"]["dfn"] and v["wall"]["att"] == pytest.approx(v["C3"]["att"], abs=0.05)
    assert v["wall"]["pct"]["def"] >= 97


def test_a_season_without_shots_does_not_bend_the_numbers(rows):
    old = {k: {a: b for a, b in x.items() if a not in ("sog", "ev", "on_off", "on_def")} for k, x in rows.items()}
    for x in rows.values():
        x["sog"] = 100
    a, b = c._view([c._season(rows)]), c._view([c._season(rows), c._season(old)])
    assert a["C4"]["nums"]["shp"] == pytest.approx(b["C4"]["nums"]["shp"])


def _games(good, n=60):
    """Round-robin of box scores in which one defenceman's pair gives up fewer attempts, and his partner changes at half time."""
    from app.sim_engine.franchise.serialization import _BOX_IDX as B

    r, out, pos = random.Random(3), [], {}
    for k in range(n):
        h, a = r.sample(range(6), 2)
        lines = {}
        for t in (h, a):
            for i in range(18):
                d = i >= 12
                pid = f"{t}-{i}"
                pos[pid] = "D" if d else "W"
                slot = (i - 12) // 2 if d else i // 3
                if t == 0 and d and k % 2:          # his pair is mixed up every other night
                    slot = {12: 0, 14: 0, 13: 1, 15: 1}.get(i, 2)
                toi = (1300, 1100, 900)[slot] if d else (1100, 950, 800, 650)[slot]
                row = [str(t)] + [0] * len(B)
                calm = 0.6 if t == 0 and d and slot == (0 if k % 2 or good == 12 else 9) else 1.0
                row[B["toi_sec"]], row[B["cf"]], row[B["ca"]] = toi + i % 3, toi / 60 * r.uniform(0.85, 1.15), toi / 60 * r.uniform(0.85, 1.15) * calm
                lines[pid] = row
        out.append({"scope": "regular_season", "home": str(h), "away": str(a), "light": True, "lines": lines})
    return out, pos


def test_the_good_defender_is_told_from_his_partners():
    from services import player_drive

    games, pos = _games(12, 240)
    v = player_drive.solve(games, pos)
    d = {i: v[f"0-{i}"]["on_def"] for i in range(12, 18)}
    assert d[12] == max(d.values()) and d[12] > 1.5 * max(d[13], d[14]) and d[17] < d[13]
    assert sum(x["on_def"] * x["ev"] for x in v.values()) / sum(x["ev"] for x in v.values()) == pytest.approx(0, abs=1.0)


def test_power_play_time_does_not_look_like_leaking_shots():
    from app.sim_engine.franchise.serialization import _BOX_IDX as B
    from services import player_drive

    games, pos = _games(99, 120)
    for g in games:
        for pid, r in g["lines"].items():
            if pid.endswith("-0"):          # a star with two of his minutes on the power play, chances shared by all his ice time
                r[B["pp_toi_sec"]] = 180
    v = player_drive.solve(games, pos)
    assert all(abs(v[f"{t}-0"]["on_def"]) < 3 for t in range(6))


def _league(rows, pay):
    men = [NS(id=k, name=k, position=x["pos"], contract={}, tid=x["tid"], age=27) for k, x in rows.items()]
    teams = [NS(team_id=str(i), abbreviation=f"T{i}", roster=[m for m in men if m.tid == str(i)]) for i in range(8)]
    return NS(sim=NS(league=NS(teams=teams)), team_by_id={t.team_id: t for t in teams}, season_calendar_year=2027, _stats_revision=1, calendar_cursor=50, offseason_stage=None,
              player_season_stats={k: dict(x, position=x["pos"], team_id=x["tid"]) for k, x in rows.items()}, pay=pay)


@pytest.fixture
def s(rows, monkeypatch):
    from services import contract_economy as ce, player_file as PF, player_rankings as PR

    pay = {"star": (2.0, False), "dud": (9.0, False), "D3": (0.95, True)}
    x = _league(rows, pay)
    monkeypatch.setattr(c, "pay", lambda p: pay.get(p.id, (4.0, False)))
    monkeypatch.setattr(ce, "_max_contract_m", lambda lg: 20.0)
    monkeypatch.setattr(PF, "season_lines", lambda *a, **k: {})
    monkeypatch.setattr(PF, "years", lambda s: [])
    monkeypatch.setattr(PF, "_resolve", lambda s, pid: str(pid))
    monkeypatch.setattr(PR, "_ovr", lambda p: 60.0 if p.id == "star" else 95.0 if p.id == "dud" else 80.0)
    monkeypatch.setattr(PR, "_age", lambda p: p.age)
    return x


def test_the_card_says_who_is_a_bargain(s):
    v = c.card(s, "star")["views"]["avg"]
    assert v["worth"] > 8 and v["paid"] == 2.0 and v["extra"] == pytest.approx(v["worth"] - 2.0)
    assert c.card(s, "dud")["views"]["avg"]["extra"] < -5
    assert c.card(s, "nobody")["found"] is False


def test_the_boards_find_value_gems_and_names(s):
    b = {x["key"]: [r["player_id"] for r in x["rows"]] for x in c.boards(s)["cards"]}
    assert b["card_value"][0] == b["card_best"][0] == b["card_gems"][0] == "star"
    assert b["card_worst"][0] == b["card_names"][0] == "dud"
    assert b["card_entry"] == ["D3"] and "D3" not in b["card_value"] + b["card_worst"]
    assert "card_rising" not in b
    assert {r["position"] for x in c.boards(s, pos="G")["cards"] for r in x["rows"]} == {"G"}
    assert {r["team_id"] for x in c.boards(s, team_id="0")["cards"] for r in x["rows"]} == {"0"}


def test_seasons_are_kept_and_make_a_history(s, rows):
    for y in range(2023, 2027):
        c.close_season(s, y)
    assert sorted(s.card_book) == ["2024", "2025", "2026"]
    d = c.card(s, "star")
    assert [h["label"] for h in d["history"]] == ["2024-25", "2025-26", "2026-27", "2027-28"]
    assert d["views"]["avg"]["seasons"] == 3 and d["views"]["now"]["seasons"] == 1


def test_an_empty_summer_uses_the_season_before(s):
    c.close_season(s, 2026)
    s.player_season_stats, s._stats_revision = {}, 2
    assert c.card(s, "star")["found"] and c.boards(s)["cards"][0]["rows"]


def test_a_bigger_role_is_worth_more_and_is_named(rows):
    rows["D8"].update(tid="0", toi_sec=60 * 1560, pk_toi_sec=60 * 150)
    rows["D16"].update(tid="0", toi_sec=60 * 780, pk_toi_sec=0)
    v = c._view([c._season(rows)])
    assert v["D8"]["job"] == "First pair, power play, penalty kill" and "First pair" not in v["D16"]["job"]
    assert v["D8"]["spare"] > 3 * v["D16"]["spare"]


def test_points_beside_good_teammates_are_marked_down(rows):
    for i, x in enumerate(rows.values()):
        if x["pos"] != "G":
            x.update(mates=(i % 5) - 2.0, primary_assists=10 + 3 * (i % 5))
    a = c._view([c._season(rows)])
    F = [m for k, m in a.items() if m["g"] == "F"]
    good, poor = ([m["parts"]["env"] for m in F if m["raw_mates"] == x] for x in (2.0, -2.0))
    assert max(good) < 0 < min(poor)
