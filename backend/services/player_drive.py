"""How many shot attempts each man adds and takes away at even strength, on his own.

The box score of every game says how long a man played and how many attempts each side had while he was out there. That number belongs to
five men and to whoever they played against, so on its own it calls a passenger on a good pair a good defender. Here every man gets one
number for attack and one for defence, and all of them are solved together:

    attempts against an hour = league + home ice + him + the four men beside him + the men he faced

Nobody writes down who shared the ice, but the coach's lines can be read from ice time: forwards in threes, defence in pairs. Few hours pull
a man to zero. Takeaways and giveaways are left out on purpose: the game hands them out by ice time and luck, not by skill.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

PULL = 9.0         # hours of an average man mixed in
ROUNDS = 14
STEP = 0.22
MATCH = 1.45       # a line sees the line across from it this much more than its minutes say
OWN = 0.75         # of his forward (or defence) partners' time, the share spent with his own line (or pair)


def _even_share(men: List[tuple]) -> List[tuple]:
    k = sum(x[0] for x in men) / (sum(x[4] for x in men) or 1.0)
    return [(x[4] * k,) + x[1:] for x in men]


def _table(games: Any, pos: Dict[str, str]) -> Tuple[List[tuple], List[str]]:
    """One row per man per game: who, hours, attempts for and against, home, his line, his club's lines, the other club's."""
    from app.sim_engine.franchise.serialization import _BOX_IDX as B

    T, P, K, F, A = (B[k] for k in ("toi_sec", "pp_toi_sec", "pk_toi_sec", "cf", "ca"))
    idx: Dict[str, int] = {}
    rows: List[tuple] = []
    for g in games:
        if not isinstance(g, dict) or str(g.get("scope") or "regular_season") != "regular_season":
            continue
        home, away = str(g.get("home_id") or g.get("home") or ""), str(g.get("away_id") or g.get("away") or "")
        clubs: Dict[str, Tuple[list, list]] = {home: ([], []), away: ([], [])}
        full = not g.get("light")
        for pid, r in (g.get("lines") or {}).items():
            if not r or len(r) <= A or str(r[0]) not in clubs or not r[T]:
                continue
            q = pos.get(pid, "")
            if q == "G" or not q:
                continue
            pp, pk = float(r[P] or 0) / 3600, float(r[K] or 0) / 3600
            h = float(r[T]) / 3600 - pp - pk
            f, a = float(r[F] or 0), float(r[A] or 0)
            if full:            # a game played shift by shift counts special teams too: take a normal power play out
                f, a = max(0.0, f - 95 * pp - 14 * pk), max(0.0, a - 95 * pk - 14 * pp)
            if h > 0.03 and f + a > 0:
                clubs[str(r[0])][q == "D"].append((h, idx.setdefault(pid, len(idx)), f, a, h + pp + pk))
        if any(len(c[0]) < 6 or len(c[1]) < 4 for c in clubs.values()):
            continue
        if not full:
            # A simulated game shares even-strength shifts by all a man's ice time. Dividing by his recorded even-strength minutes would make
            # every power-play man look busy at both ends.
            clubs = {t: tuple(_even_share(L) for L in c) for t, c in clubs.items()}
        cut = {}
        for tid, (fw, de) in clubs.items():
            fw.sort(reverse=True)
            de.sort(reverse=True)
            cut[tid] = ([fw[i:i + 3] for i in range(0, len(fw), 3)], [de[i:i + 2] for i in range(0, len(de), 2)])
        for tid, other, at in ((home, away, 1.0), (away, home, -1.0)):
            mine = tuple(tuple((sum(x[0] for x in u), tuple((x[1], x[0]) for x in u)) for u in part) for part in cut[tid])
            them = tuple(tuple((sum(x[0] for x in u), tuple((x[1], x[0]) for x in u)) for u in part) for part in cut[other])
            rows.append((at, mine, them, tuple(tuple(tuple(u) for u in part) for part in cut[tid])))
    return rows, list(idx)


def solve(games: Any, pos: Dict[str, str], pull: float = PULL, rounds: int = ROUNDS) -> Dict[str, Dict[str, float]]:
    """{pid: {on_off, on_def, foes, mates, ev}}: attempts an hour he adds and takes away (both good when positive), and the company he keeps."""
    rows, ids = _table(games, pos)
    n = len(ids)
    if not rows:
        return {}
    H, off, dfn = [0.0] * n, [0.0] * n, [0.0] * n
    tf = ta = th = 0.0
    homef = homea = 0.0
    for at, _m, _t, own in rows:
        for part in own:
            for u in part:
                for h, i, f, a, _ in u:
                    H[i] += h
                    tf, ta, th = tf + f, ta + a, th + h
                    homef, homea = homef + at * f, homea + at * a
    base, edge = tf / th, homef / th
    foes, mates = [0.0] * n, [0.0] * n
    for step in range(rounds):
        So, Sd = [0.0] * n, [0.0] * n
        last = step == rounds - 1
        for at, mine, them, own in rows:
            m, t = [], []
            for units, out in ((mine, m), (them, t)):
                for part in units:
                    L = []
                    for hrs, men in part:
                        o = d = 0.0
                        for i, h in men:
                            o += off[i] * h
                            d += dfn[i] * h
                        L.append((hrs, o, d))
                    out.append(L)
            allm = [(sum(x[0] for x in L), sum(x[1] for x in L), sum(x[2] for x in L)) for L in m]
            for side in (0, 1):
                for k, u in enumerate(own[side]):
                    # the men across from him: three forwards and two defencemen, more of the line he is matched with
                    fo = fd = 0.0
                    for q, seats in ((0, 3), (1, 2)):
                        w = o = d = 0.0
                        for j, (hrs, a, b) in enumerate(t[q]):
                            z = MATCH if j == k else 1.0
                            w, o, d = w + z * hrs, o + z * a, d + z * b
                        fo, fd = fo + seats * o / w, fd + seats * d / w
                    hrs, uo, ud = m[side][k]
                    H1, O1, D1 = allm[side]
                    H2, O2, D2 = allm[1 - side]
                    seat, cross = (2, 2) if side == 0 else (1, 3)
                    for h, i, f, a, _ in u:
                        left, rest = hrs - h, max(0.01, H1 - hrs)
                        if left > 0.01:
                            po = OWN * (uo - off[i] * h) / left + (1 - OWN) * (O1 - uo) / rest
                            pd = OWN * (ud - dfn[i] * h) / left + (1 - OWN) * (D1 - ud) / rest
                        else:
                            po, pd = (O1 - uo) / rest, (D1 - ud) / rest
                        po, pd = seat * po + cross * O2 / H2, seat * pd + cross * D2 / H2
                        So[i] += f - h * (base + at * edge + po - fd)
                        Sd[i] -= a - h * (base - at * edge - pd + fo)
                        if last:
                            foes[i] += h * (fo + fd)
                            mates[i] += h * (po + pd)
        for i in range(n):
            # small steps: five men move at once, and whole steps would overshoot
            off[i] += STEP * (So[i] / (H[i] + pull) - off[i])
            dfn[i] += STEP * (Sd[i] / (H[i] + pull) - dfn[i])
        for x in (off, dfn):    # the average man adds nothing
            c = sum(v * h for v, h in zip(x, H)) / th
            for i in range(n):
                x[i] -= c
    out = {}
    for i, p in enumerate(ids):
        if H[i] <= 0:
            continue
        # Busy at both ends is mostly ice time the box score missed, so part of it comes off again. The amounts gave the best match with
        # a man's own next season.
        busy = (0.3 if pos.get(p) == "D" else 0.4) * (off[i] - dfn[i]) / 2
        out[p] = {"on_off": off[i] - busy, "on_def": dfn[i] + busy, "foes": foes[i] / H[i], "mates": mates[i] / H[i], "ev": H[i]}
    return out
