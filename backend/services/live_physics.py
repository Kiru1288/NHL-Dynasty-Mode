"""Ice physics for the live view: skaters with momentum and a facing, a puck that slides, bounces and stops.

Units are feet and seconds; the rink is 200 x 85 ft with 28 ft corners. Nothing here knows about the game."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

RX, RY, RC = 100.0, 42.5, 28.0
NET_X, NET_BACK, NET_W = 89.0, 92.6, 3.1
A_BRAKE = 27.0
TWO_PI = 2.0 * math.pi


def wall(x: float, y: float, m: float) -> Optional[Tuple[float, float, float, float]]:
    """If (x, y) is past the boards (kept m ft off them): the point on the wall and the normal pointing inside."""
    X, Y, R = RX - m, RY - m, RC - m
    ax, ay = abs(x), abs(y)
    sx, sy = (1.0 if x >= 0 else -1.0), (1.0 if y >= 0 else -1.0)
    cx, cy = RX - RC, RY - RC
    if ax > cx and ay > cy:
        dx, dy = ax - cx, ay - cy
        d = math.hypot(dx, dy)
        if d <= R:
            return None
        return sx * (cx + dx / d * R), sy * (cy + dy / d * R), -sx * dx / d, -sy * dy / d
    if ax > X:
        return sx * X, y, -sx, 0.0
    if ay > Y:
        return x, sy * Y, 0.0, -sy
    return None


def step_puck(p: List[float], v: List[float], dt: float, fx: List[str]) -> None:
    """Slide the puck: ice friction, live boards, a solid net. Never jumps through anything."""
    spd = math.hypot(v[0], v[1])
    if spd < 0.3:
        v[0] = v[1] = 0.0
        return
    n = max(1, int(spd * dt / 1.2) + 1)
    h = dt / n
    for _ in range(n):
        ox, oy = p
        p[0] += v[0] * h
        p[1] += v[1] * h
        w = wall(p[0], p[1], 0.4)
        if w is not None:
            p[0], p[1] = w[0], w[1]
            vn = v[0] * w[2] + v[1] * w[3]
            if vn < 0:
                tx, ty = v[0] - vn * w[2], v[1] - vn * w[3]
                v[0], v[1] = 0.95 * tx - 0.55 * vn * w[2], 0.95 * ty - 0.55 * vn * w[3]
                if vn < -14.0:
                    fx.append("board")
        ax = abs(p[0])
        if NET_X < ax < NET_BACK and abs(p[1]) < NET_W:      # posts, sides and back of the cage
            sx = 1.0 if p[0] > 0 else -1.0
            if abs(oy) >= NET_W:
                p[1] = math.copysign(NET_W + 0.05, oy)
                v[1] = -0.4 * v[1]
            elif abs(ox) >= NET_BACK:
                p[0] = sx * (NET_BACK + 0.05)
                v[0] = -0.4 * v[0]
            else:
                p[0] = sx * (NET_X - 0.1)
                v[0] = -0.35 * v[0]
            fx.append("post")
    spd = math.hypot(v[0], v[1])
    if spd > 0:
        k = max(0.0, spd - (3.5 + 0.10 * spd) * dt) / spd
        v[0] *= k
        v[1] *= k


def through_net(ax: float, ay: float, bx: float, by: float, pad: float = 0.4) -> bool:
    """Would a puck sent from a to b have to go through the cage?"""
    for sx in (1.0, -1.0):
        x0, x1 = (sx * NET_X, sx * NET_BACK) if sx > 0 else (sx * NET_BACK, sx * NET_X)
        t0, t1 = 0.0, 1.0
        for a, d, lo, hi in ((ax, bx - ax, x0 - 0.1, x1 + pad), (ay, by - ay, -NET_W - pad, NET_W + pad)) if sx > 0 else ((ax, bx - ax, x0 - pad, x1 + 0.1), (ay, by - ay, -NET_W - pad, NET_W + pad)):
            if abs(d) < 1e-9:
                if a < lo or a > hi:
                    t0, t1 = 1.0, 0.0
                continue
            p, q = (lo - a) / d, (hi - a) / d
            t0, t1 = max(t0, min(p, q)), min(t1, max(p, q))
        if t0 < t1:
            return True
    return False


def keep_out(p: List[float], ox: float, oy: float, m: float = 0.5) -> bool:
    """The puck on a stick goes around the cage as well: if that move cut through it, slide along the side it came from."""
    if not (NET_X - 0.2 < abs(p[0]) < NET_BACK + m and abs(p[1]) < NET_W + m) and not through_net(ox, oy, p[0], p[1], 0.1):
        return False
    sx = 1.0 if ox > 0 else -1.0
    if abs(oy) >= NET_W:
        p[1] = math.copysign(NET_W + m, oy)
    elif abs(ox) >= NET_BACK - 0.1:
        p[0] = sx * (NET_BACK + m)
    else:
        p[0] = sx * (NET_X - 0.3)
    return True


def _cuts(x: float, y: float, tx: float, ty: float, x0: float, x1: float, w: float) -> bool:
    """Does the straight line go through the cage?"""
    t0, t1 = 0.0, 1.0
    for a, d, lo, hi in ((x, tx - x, x0 + 0.05, x1 - 0.05), (y, ty - y, 0.05 - w, w - 0.05)):
        if abs(d) < 1e-9:
            if a < lo or a > hi:
                return False
            continue
        p, q = (lo - a) / d, (hi - a) / d
        t0, t1 = max(t0, min(p, q)), min(t1, max(p, q))
    return t0 < t1


def round_cage(x: float, y: float, tx: float, ty: float) -> Optional[Tuple[float, float]]:
    """The cage is between him and where he wants to be: the corner of it he skates to first, on the shortest way round.
    None when the way is clear."""
    if abs(x) < 60.0 or x * tx <= 0.0 or max(abs(x), abs(tx)) < NET_X - 1.2:
        return None
    s, x, tx = math.copysign(1.0, x), abs(x), abs(tx)
    x0, x1, w = NET_X - 1.2, NET_BACK + 1.2, NET_W + 1.4
    if x0 < tx < x1 and abs(ty) < w:                      # it lies against the netting: he comes at it from that side
        if tx <= NET_X + 0.5:
            return None
        tx = x1 + 0.1
    if not _cuts(x, y, tx, ty, x0, x1, w):
        return None
    c = ((x0 - 0.6, w + 0.9), (x1 + 0.6, w + 0.9), (x1 + 0.6, -w - 0.9), (x0 - 0.6, -w - 0.9))      # the four corners, in order round the cage
    d = [0.0 if _cuts(a, b, tx, ty, x0, x1, w) else math.hypot(a - tx, b - ty) for a, b in c]
    d = [k if k else 1e9 for k in d]
    for _ in range(2):                                    # from corner to corner until every one knows the way
        d = [min(d[i], *(d[k] + math.hypot(c[i][0] - c[k][0], c[i][1] - c[k][1]) for k in ((i + 1) % 4, (i - 1) % 4))) for i in range(4)]
    seen = [(math.hypot(a - x, b - y) + d[i], i) for i, (a, b) in enumerate(c) if not _cuts(x, y, a, b, x0, x1, w) or math.hypot(a - x, b - y) < 1.0]
    if not seen:                                          # already against it: straight off the nearest face
        return None
    i = min(seen)[1]
    return s * c[i][0], c[i][1]


def turn_to(face: float, want: float, rate: float, dt: float) -> float:
    d = (want - face + math.pi) % TWO_PI - math.pi
    lim = rate * dt
    return (face + max(-lim, min(lim, d))) % TWO_PI


def steer(st: List[float], tx: float, ty: float, dt: float, vmax: float, acc: float, turn: float, arrive: bool = True,
          tv: Optional[Tuple[float, float]] = None) -> bool:
    """Skate toward a point: push off, build speed, carve turns (no pivots on the spot at speed), brake to arrive.
    Returns True on a hard stop (snow spray)."""
    way = round_cage(st[0], st[1], tx, ty)
    if way is not None:
        (tx, ty), arrive, tv = way, False, None
    dx, dy = tx - st[0], ty - st[1]
    d = math.hypot(dx, dy)
    vx, vy = st[2], st[3]
    spd = math.hypot(vx, vy)
    if d < 0.4:
        wx = wy = 0.0
    else:
        s = vmax if not arrive else min(vmax, math.sqrt(2.0 * 15.0 * max(0.0, d - 0.3)))
        wx, wy = dx / d * s, dy / d * s
    if tv is not None and arrive:                     # the spot itself is moving: match its speed, then close the distance
        wx, wy = wx + tv[0], wy + tv[1]
        m = math.hypot(wx, wy)
        if m > vmax:
            wx, wy = wx / m * vmax, wy / m * vmax
    ax, ay = wx - vx, wy - vy
    hard = False
    if spd > 3.0:
        hx, hy = vx / spd, vy / spd
        al = ax * hx + ay * hy
        ap = -ax * hy + ay * hx
        up = acc * max(0.12, 1.0 - 0.85 * (spd / max(vmax, 1.0)) ** 2) * dt
        lo = -A_BRAKE * dt
        hard = al < lo * 1.5 and spd > 15.0
        al = max(lo, min(up, al))
        lim = (turn + 9.0) * dt
        ap = max(-lim, min(lim, ap))
        vx, vy = vx + al * hx - ap * hy, vy + al * hy + ap * hx
    else:
        m = math.hypot(ax, ay)
        lim = (acc + 6.0) * dt
        k = 1.0 if m <= lim else lim / m
        vx, vy = vx + ax * k, vy + ay * k
    st[2], st[3] = vx, vy
    ox = abs(st[0])
    st[0] += vx * dt
    st[1] += vy * dt
    w = wall(st[0], st[1], 2.0)
    if w is not None:
        st[0], st[1] = w[0], w[1]
        vn = st[2] * w[2] + st[3] * w[3]
        if vn < 0:
            st[2] -= vn * w[2]
            st[3] -= vn * w[3]
    if NET_X - 1.2 < abs(st[0]) < NET_BACK + 1.2 and abs(st[1]) < NET_W + 1.4:   # the cage is solid for bodies too
        if ox <= NET_X - 1.2:
            st[0] = math.copysign(NET_X - 1.2, st[0])
            st[1] += math.copysign(5.0 * dt, st[1] if abs(ty) < 0.5 else ty)
        elif ox >= NET_BACK + 1.2:
            st[0] = math.copysign(NET_BACK + 1.2, st[0])
            st[1] += math.copysign(5.0 * dt, st[1] if abs(ty) < 0.5 else ty)
        elif ox - (NET_X - 1.2) < NET_W + 1.4 - abs(st[1]):      # bumped into the mouth: back out the front, not through the post
            st[0] = math.copysign(NET_X - 1.2, st[0])
        else:
            st[1] = math.copysign(NET_W + 1.4, st[1])
    return hard


def seg_dist(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> Tuple[float, float]:
    """Distance from a point to a segment, and how far along it (0..1) the closest point lies."""
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(ax + t * dx - px, ay + t * dy - py), t
