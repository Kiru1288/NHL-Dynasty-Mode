"""Live gameplay: the picture never changes the result, coaching orders reach the ice, and the hockey looks like hockey.

Plays a few real live games headless, so it takes a minute or two."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_gameplay_report as report  # noqa: E402

SEED = 7


@pytest.fixture()
def loop():
    lp = next(report.games(report.session(SEED), 1)).loop
    lp.prepare()
    return lp


def play(lp, until, step=8.0):
    """Frames shown up to game second ``until``."""
    while not lp.finished and lp.game_sec_elapsed < until:
        if lp.intermission:
            lp.resume_from_intermission()
        if lp.hold is not None:                 # nobody on the bench to ask: the staff takes the clear ones, as in a simulated game
            if lp.hold["kind"] == "challenge" and lp.hold["look"] == "clear":
                lp.answer_challenge(True)
            else:
                lp.release_hold()
        lp.step_until(lp.game_sec_elapsed + step)
        yield from lp.take_motion()["frames"]


def order(lp, kind, payload=None):
    lp.coach.submit({"kind": kind, "payload": payload or {}})
    lp.coach.process_pending()
    assert lp.coach.orders[-1]["status"] == "applied"


def even_time(lp, side, grp, frames, since):
    """Seconds each line (or pair) spent on the ice at five-on-five."""
    sec, prev = collections.Counter(), None
    for f in frames:
        gc = f["gc"]
        if prev is not None and gc > max(prev, since) and lp.manpower(gc)["state"] == "EV":
            on = {r[0] for r in f["p"]} - set(f.get("lv") or ())
            for i, unit in enumerate(lp.lines[side][grp]):
                sec[i] += (gc - prev) * len(on & set(unit)) / max(1, len(unit))
        prev = gc
    return sec


def events(lg):
    """Goals and penalties in their order, and the shots that belong between two goals.

    A watched game may show a shot a little sooner when its shooter gets a good look, so shots are compared as a set:
    the same men, the same results, on the same side of every goal and in the same period."""
    fixed, shots, goals = [], [], 0
    for e in lg.event_ring:
        row = (e["type"], e.get("period"), e.get("side"), str(e.get("shooter_id")), e.get("outcome"))
        if e["type"] in ("goal", "penalty"):
            fixed.append(row)
            goals += e["type"] == "goal"
        elif e["type"] == "attempt":
            shots.append((goals, *row))
    return fixed, sorted(shots, key=str)


def test_watching_never_changes_the_result():
    seen = []
    for step in (4.0, 37.0, None):
        lg = next(report.games(report.session(SEED), 1))
        if step is None:
            lg.loop.run_to_final()
        else:
            for _ in play(lg.loop, 1e9, step):
                pass
        res, _ = lg.loop.build_result()
        assert (res["display_home_goals"], res["display_away_goals"]) == (lg.score_home, lg.score_away)
        seen.append((lg.score_home, lg.score_away, events(lg)))
    assert seen[0] == seen[1] == seen[2]


@pytest.mark.parametrize("line", ["F1", "F2", "F3", "F4", "D1", "D2", "D3"])
def test_next_line_comes_out(loop, line):
    me, grp, i = loop.lg.user_side, line[0], int(line[1]) - 1
    for _ in play(loop, 300.0):
        pass
    while loop.manpower(loop.game_sec_elapsed)["state"] != "EV":      # the order is for five-on-five
        for _ in play(loop, loop.game_sec_elapsed + 5.0, 5.0):
            pass
    order(loop, "next_line", {"line": line})
    unit = set(loop.lines[me][grp][i])
    t0 = loop.game_sec_elapsed
    # a power play can come in between: the line then goes out on the next even-strength shift
    even, prev = 0.0, t0
    for f in play(loop, t0 + 400.0, 3.0):
        if unit <= {r[0] for r in f["p"]}:
            return
        if loop.manpower(f["gc"])["state"] == "EV":
            even += max(0.0, f["gc"] - prev)
        prev = f["gc"]
        assert even < 75.0, "the line never came out"
    raise AssertionError("the line never came out")


def test_shorten_bench_sits_the_fourth_line(loop):
    me = loop.lg.user_side
    for _ in play(loop, 200.0):
        pass
    order(loop, "shorten_bench", {"on": True})
    t = even_time(loop, me, "F", play(loop, 1190.0), 320.0)
    assert sum(t.values()) > 200.0
    assert t[3] / sum(t.values()) < 0.12           # about a fifth of the ice without the order; 0 to 10% with it, by game


def test_it_looks_like_hockey(loop):
    r = report.report(loop.lg, *report.watch(loop.lg, 1e9), 0.0)
    assert r["errors"] == 0 and r["puck_jumps"] == 0
    # Games average about 85: with every offside called, men wait at the line and take the safer pass.
    assert 68 <= r["pass_pct"] <= 88 and 5 <= r["picked_pct"] <= 13
    assert 20 <= r["hit"] <= 65 and r["offside"] >= 1
    assert r["shift_med"] <= 54 and r["shift_over_75_pct"] <= 20
    assert r["short_pct"] < 3.0 and r["forced"] <= 15


def test_penalties_are_on_the_man_with_the_puck():
    """Four in five, interference, delay of game and too many men left out. The rest of the ice is no place for a trip."""
    on, seen = 0, 0
    for lg in report.games(report.session(SEED), 3):
        for f in play(lg.loop, 2400.0, 20.0):
            for x in f.get("fx") or []:
                if x[0] == "foul" and x[3] not in ("interference", "delay", "too_many_men"):
                    seen += 1
                    on += x[2] == x[5]
    assert seen >= 3 and on / seen >= 0.7  # a handful of calls: one more or less swings it by 12 points


def test_only_men_who_touched_the_puck_get_an_assist(loop):
    """The goal sheet names the men who really made the play, in nearly every goal."""
    cl, seen = type(loop.motion), []
    old = cl._live_finish

    def finish(self, *a, **k):
        B = self.hk.B or {}
        att = B.get("att") or {}
        trail = [p for p in self.hk.trail if p != att.get("shooter_id")]
        if att.get("outcome") == "GOAL" and att.get("assist_ids"):
            seen.append(set(att["assist_ids"][:2]) <= set(trail))
        return old(self, *a, **k)

    cl._live_finish = finish
    try:
        for _ in play(loop, 1e9, 6.0):
            pass
    finally:
        cl._live_finish = old
    assert seen and sum(seen) >= len(seen) - 1


def test_nobody_skates_into_the_back_of_the_net():
    from services.live_physics import NET_BACK, NET_W, NET_X, steer

    for sx in (1.0, -1.0):
        for y0, ty in ((0.0, -0.9), (2.0, 0.5), (-1.0, 3.0)):
            st = [sx * 80.0, y0, 0.0, 0.0]
            for _ in range(60):
                steer(st, sx * 96.0, ty, 0.05, 28.0, 22.0, 22.0)
                assert not (NET_X < abs(st[0]) < NET_BACK and abs(st[1]) < NET_W)
            assert abs(st[0]) > NET_BACK


def test_old_teams_are_caught_with_six_men_more_often(monkeypatch):
    import random

    from app.sim_engine import engine as E

    sim = E.SimEngine.__new__(E.SimEngine)
    monkeypatch.setattr(type(sim), "_board_game_rules", lambda self: {}, raising=False)
    monkeypatch.setattr(E, "career_player_age", lambda p: p)

    def share(age):
        rng, n = random.Random(3), 0
        for _ in range(20000):
            rng.random()
            before = rng.getstate()
            n += sim._gm_too_many_men(rng, [age] * 18, "T") is not None
            assert rng.getstate() == before                    # nothing else in the game moves
        return n / 20000

    young, mid, old = share(24), share(27), share(30)
    assert young < mid < old
    assert 0.02 < mid < 0.05


def test_the_call_needed_next_gets_its_voice_first(monkeypatch):
    import time

    from services import live_tts as V

    now = time.time()
    jobs = [{"key": k, "prio": p, "seq": i, "t": now} for i, (k, p) in enumerate((("goal", 80), ("now", 30), ("over", 30)))]
    monkeypatch.setattr(V, "_queue", list(jobs))
    monkeypatch.setattr(V, "_queued", {j["key"]: j for j in jobs})
    V.needed_in("goal", 28.0)
    V.needed_in("now", 1.5)
    V.needed_in("over", -9.0)
    assert [j["key"] for j in sorted(V._queue, key=lambda j: V._turn(j, now))] == ["now", "goal"]


def test_teams_run_the_drawn_plays_and_the_others_answer(loop):
    """Both halves of the book are used, passes in it are made, and it is never the same page over and over."""
    from services import live_plays as LP

    assert {k: len(v) for k, v in LP.playbook().items()} == {"bo": 100, "nz": 75, "oz": 100, "df": 125}
    for _ in play(loop, 900.0):
        pass
    book = loop.motion.hk.book
    assert book.st["off"] >= 20 and book.st["df"] >= 20 and book.st["pass"] >= 15
    assert len(book.names) >= 25 and max(book.names.values()) <= 6


def test_the_crowd_sings(loop):
    """Something starts up about once a minute, and saying the same words again still counts as starting again."""
    seen = set()
    for _ in play(loop, 900.0, step=2.0):
        seen.add(loop.crowd.chant_n)
    assert loop.crowd.chant_n >= 8 and len(seen) >= 6


def test_no_offside_goes_unseen(loop):
    """Judged from the pictures alone: the puck comes in with a team mate already there, and one of them plays it before all are back out."""
    m, side = loop.motion, loop.book.side
    inside, early, last, missed, frames = {}, {}, None, 0, list(play(loop, 1500.0))

    def at_the_line(i, d, men):
        """Where the men were when the puck crossed, not a tenth of a second later: at full speed that is three feet."""
        a, b = frames[i - 1], frames[i]
        ua, ub = a["pk"][0] * d, b["pk"][0] * d
        k = max(0.0, min(1.0, (25.0 - ua) / (ub - ua))) if ub > ua else 1.0
        old = {r[0]: r[1] * d for r in a["p"]}
        return {p: old.get(p, x) + (x - old.get(p, x)) * k for p, x in men.items()}

    for i, f in enumerate(frames):
        if (f.get("ph") or "play") != "play":
            inside, early, last = {}, {}, None
            continue
        last = f.get("c") or last
        for T in ("home", "away"):
            d = m.dir(T, f["gc"])
            u, was = f["pk"][0] * d, inside.get(T)
            men = {r[0]: r[1] * d for r in f["p"] if side.get(r[0]) == T and r[0] not in (f.get("lv") or ())}
            inside[T] = True if u >= 25.0 else False if u < 24.0 else was
            if not inside[T] or not any(x > 25.0 for x in men.values()):
                early.pop(T, None)
            elif was is False and side.get(last) == T and any(x > 26.0 for p, x in at_the_line(i, d, men).items() if p != f.get("c")):
                early[T] = True
            if early.get(T) and side.get(f.get("c")) == T:
                early.pop(T)
                missed += all((g.get("ph") or "play") == "play" for g in frames[i:i + 16])
    assert missed <= 1          # the linesman may miss one, not nine
