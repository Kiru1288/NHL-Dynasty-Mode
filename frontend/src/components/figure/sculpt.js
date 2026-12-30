import base from "./faceBase.json";

/* The bones and flesh. 468 measured points make the face; it is smoothed twice, given lids, lips with an
   inside, and carried on round a skull. Unit: the distance between his pupils. x his left, y up, z forward,
   zero between the eyes. The mesh is the same for everyone, so a spot on the skin map is the same spot on every man. */

export const RINGS = 30;
const [EYE_R, OVAL, MOUTH, EYE_L] = base.loops;
const CENTRE = [0, 0.32, -1.3]; const BACK = norm([0, 0.3, -1]);
export function norm(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
const smooth = (a, b, v) => { const t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
const key = (a, b) => (a < b ? a * 100000 + b : b * 100000 + a);

/** One round of Loop smoothing: which old points, and how much of each, make every new point. */
function refine(count, tris, loops) {
  const edge = new Map(); const near = Array.from({ length: count }, () => new Set());
  for (let i = 0; i < tris.length; i += 3) for (let k = 0; k < 3; k += 1) {
    const a = tris[i + k]; const b = tris[i + ((k + 1) % 3)]; const c = tris[i + ((k + 2) % 3)]; const q = key(a, b);
    near[a].add(b); near[b].add(a);
    if (!edge.has(q)) edge.set(q, { a, b, far: [] }); edge.get(q).far.push(c);
  }
  const rim = Array.from({ length: count }, () => []);
  edge.forEach((e) => { if (e.far.length === 1) { rim[e.a].push(e.b); rim[e.b].push(e.a); } });
  const mix = [];
  for (let i = 0; i < count; i += 1) {
    if (rim[i].length === 2) mix.push([[i, 0.75], [rim[i][0], 0.125], [rim[i][1], 0.125]]);
    else { const n = near[i].size || 1; const w = n === 3 ? 3 / 16 : 3 / (8 * n); mix.push([[i, 1 - n * w], ...[...near[i]].map((j) => [j, w])]); }
  }
  edge.forEach((e) => { e.id = mix.length; mix.push(e.far.length === 1 ? [[e.a, 0.5], [e.b, 0.5]] : [[e.a, 0.375], [e.b, 0.375], [e.far[0], 0.125], [e.far[1], 0.125]]); });
  const id = (a, b) => edge.get(key(a, b)).id;
  const out = [];
  for (let i = 0; i < tris.length; i += 3) { const [a, b, c] = [tris[i], tris[i + 1], tris[i + 2]]; const x = id(a, b); const y = id(b, c); const z = id(c, a); out.push(a, x, z, b, y, x, c, z, y, x, y, z); }
  return { count: mix.length, tris: out, loops: loops.map((l) => l.flatMap((v, i) => [v, id(v, l[(i + 1) % l.length])])), mix };
}
const blend = (mix, P) => mix.map((m) => { const o = [0, 0, 0]; for (const [i, w] of m) { o[0] += P[i][0] * w; o[1] += P[i][1] * w; o[2] += P[i][2] * w; } return o; });

/** Where a point of the head lies on the skin map: round the head, and up from under the jaw to the crown. */
export const onMap = (p) => { const x = p[0]; const y = p[1] - CENTRE[1]; const z = p[2] - CENTRE[2]; const a = Math.atan2(x, z); const e = Math.atan2(y, Math.hypot(x, z)); return [0.5 + (a + 0.55 * Math.sin(a)) / (Math.PI * 2), clamp01((e + 1.45) / 2.95)]; };
const clamp01 = (v) => Math.max(0.002, Math.min(0.998, v));

let shared = null;
/** The parts that are the same for everyone. */
export function plan() {
  if (shared) return shared;
  const one = refine(468, base.T, [EYE_R, OVAL, MOUTH, EYE_L]); const two = refine(one.count, one.tris, one.loops);
  const [er, oval, mouth, el] = two.loops;
  const near = Array.from({ length: two.count }, () => new Set());
  for (let i = 0; i < two.tris.length; i += 3) for (let k = 0; k < 3; k += 1) { near[two.tris[i + k]].add(two.tris[i + ((k + 1) % 3)]); near[two.tris[i + ((k + 1) % 3)]].add(two.tris[i + k]); }
  const onOval = new Set(oval);
  shared = { one, two, oval, near: near.map((s) => [...s]), inner: oval.map((v) => [...near[v]].filter((q) => !onOval.has(q))), face: two.count };
  const idx = two.tris.slice(); const n = oval.length;
  // which way round is outwards
  const M = refineAll(base.M); const area = oval.reduce((t, v, i) => { const a = M[v]; const b = M[oval[(i + 1) % n]]; return t + a[0] * b[1] - b[0] * a[1]; }, 0);
  const quad = (a, b, c, d) => { if (area > 0) idx.push(a, d, b, b, d, c); else idx.push(a, b, d, b, c, d); };
  const ring = (r, i) => (r === 0 ? oval[i % n] : two.count + (r - 1) * n + (i % n));
  for (let r = 0; r < RINGS; r += 1) for (let i = 0; i < n; i += 1) quad(ring(r, i), ring(r, i + 1), ring(r + 1, i + 1), ring(r + 1, i));
  let next = two.count + RINGS * n;
  // the insides: two rings behind each lid edge and three behind the lips
  shared.holes = [er, el, mouth].map((l, h) => {
    const deep = h === 2 ? 3 : 2; const from = next; const turn = l.reduce((t, v, i) => { const a = M[v]; const b = M[l[(i + 1) % l.length]]; return t + a[0] * b[1] - b[0] * a[1]; }, 0) > 0;
    const at = (r, i) => (r === 0 ? l[i % l.length] : from + (r - 1) * l.length + (i % l.length));
    for (let r = 0; r < deep; r += 1) for (let i = 0; i < l.length; i += 1) { const [a, b, c, d] = [at(r, i), at(r, i + 1), at(r + 1, i + 1), at(r + 1, i)]; if (turn) idx.push(a, b, d, b, c, d); else idx.push(a, d, b, b, d, c); }
    next += deep * l.length;
    return { loop: l, from, deep };
  });
  shared.idx = idx; shared.count = next; shared.ring = ring; shared.cols = n;
  const all = place(base.M, {});
  shared.holes.forEach(({ loop, from, deep }) => { for (let r = 0; r < deep; r += 1) loop.forEach((v, i) => { all[from + r * loop.length + i] = all[v]; }); });
  shared.home = all;
  const LIPS = new Set([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306, 408, 304, 303, 302, 11, 72, 73, 74, 184, 62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292, 407, 272, 271, 268, 12, 38, 41, 42, 183, ...MOUTH]);
  const BROWS = new Set([70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285]);
  const spread = (set) => { const one1 = one.mix.map((m) => m.reduce((t, [i, w]) => t + (set.has(i) ? w : 0), 0)); return two.mix.map((m) => m.reduce((t, [i, w]) => t + one1[i] * w, 0)); };
  shared.lips = spread(LIPS); shared.brows = spread(BROWS);
  shared.uv = all.map(onMap);
  shared.twin = []; const copy = new Map();
  for (let i = 0; i < idx.length; i += 3) {
    const u = [0, 1, 2].map((k) => shared.uv[idx[i + k]][0]);
    if (Math.max(...u) - Math.min(...u) > 0.5) for (let k = 0; k < 3; k += 1) if (u[k] < 0.5) { const v = idx[i + k]; if (!copy.has(v)) { copy.set(v, shared.count + shared.twin.length); shared.twin.push(v); shared.uv.push([u[k] + 1, shared.uv[v][1]]); } idx[i + k] = copy.get(v); }
  }
  return shared;
}
function refineAll(P) {
  const { one, two } = shared;
  // smoothing pulls the measured points in: push them out first so the nose and chin keep their size
  let Q = P.slice(0, 468).map((p) => p.slice());
  for (let k = 0; k < 2; k += 1) { const S = blend(two.mix, blend(one.mix, Q)); Q = Q.map((q, i) => q.map((v, a) => v + (P[i][a] - S[i][a]) * 0.8)); }
  return blend(two.mix, blend(one.mix, Q));
}

export function skullAt(d, s) {
  const p = 2.15; const up = d[1] > 0 ? s.ry : 1.42;
  const r = (Math.abs(d[0] / s.rx) ** p + Math.abs(d[1] / up) ** p + Math.abs(d[2] / s.rz) ** p) ** (-1 / p);
  return [CENTRE[0] + d[0] * r, CENTRE[1] + d[1] * r, CENTRE[2] + d[2] * r];
}

/** Every point of the head for these 478 measured points. crown = how high his skull goes. */
function place(P, { crown = 1.82 }) {
  const { two, oval, inner, near } = shared; const n = oval.length;
  const F = refineAll(P);
  const wide = (Math.abs(P[127][0]) + Math.abs(P[356][0]) + Math.abs(P[234][0]) + Math.abs(P[454][0])) / 4;
  const s = { rx: wide * 1.07, ry: crown - CENTRE[1], rz: 1.56 };
  shared.skull = s;
  // the lids: a soft fold above the eye and a small bag under it, which 468 points are too few for
  const all = F.concat(Array.from({ length: shared.count ? shared.count - two.count : RINGS * n + 2 * 64 * 2 + 3 * 80 }, () => [0, 0, 0]));
  const cols = oval.map((v, i) => {
    const O = F[v]; const inn = inner[i].length ? inner[i].reduce((t, q) => [t[0] + F[q][0] / inner[i].length, t[1] + F[q][1] / inner[i].length, t[2] + F[q][2] / inner[i].length], [0, 0, 0]) : CENTRE;
    const T = norm([O[0] - inn[0], O[1] - inn[1], O[2] - inn[2]]);
    const d0 = norm([O[0] - CENTRE[0], O[1] - CENTRE[1], O[2] - CENTRE[2]]);
    return { O, T, d0, w: Math.acos(Math.max(-1, Math.min(1, d0[0] * BACK[0] + d0[1] * BACK[1] + d0[2] * BACK[2]))) };
  });
  for (let it = 0; it < 10; it += 1) { const was = cols.map((c) => c.T); cols.forEach((c, i) => { const a = was[(i + n - 1) % n]; const b = was[(i + 1) % n]; c.T = norm([0, 1, 2].map((k) => a[k] + b[k] + was[i][k])); }); }
  for (let r = 1; r <= RINGS; r += 1) for (let i = 0; i < n; i += 1) {
    const { O, T, d0, w } = cols[i]; const t = (r / RINGS) ** 1.25; const sw = Math.sin(w) || 1e-3;
    const a = Math.sin((1 - t) * w) / sw; const b = Math.sin(t * w) / sw;
    const S = skullAt(norm([d0[0] * a + BACK[0] * b, d0[1] * a + BACK[1] * b, d0[2] * a + BACK[2] * b]), s);
    const jaw = smooth(-0.95, -1.4, O[1]); const go = 1 - smooth(0, 0.44 - 0.2 * jaw, t); const len = t * w * (0.8 - 0.1 * jaw); const tuck = jaw * Math.min(1, t * 9);
    all[two.count + (r - 1) * n + i] = [0, 1, 2].map((k) => { const e = T[k] * (1 - 0.72 * tuck) + 0.72 * tuck * [-0.5 * O[0], 0.1, -1.0][k]; return S[k] + (O[k] + e * len - S[k]) * go; });
  }
  // iron the join
  const id = shared.ring || ((r, i) => (r === 0 ? oval[i % n] : two.count + (r - 1) * n + (i % n)));
  for (let it = 0; it < 14; it += 1) {
    const was = []; for (let r = 0; r <= 9; r += 1) for (let i = 0; i < n; i += 1) was.push(all[id(r, i)]);
    for (let r = 0; r <= 8; r += 1) for (let i = 0; i < n; i += 1) {
      const L = was[r * n + ((i + n - 1) % n)]; const R = was[r * n + ((i + 1) % n)]; const D = was[(r + 1) * n + i]; const v = id(r, i);
      const U = r ? was[(r - 1) * n + i] : (() => { const q = inner[i]; if (!q.length) return was[i]; const o = [0, 0, 0]; q.forEach((j) => { o[0] += all[j][0] / q.length; o[1] += all[j][1] / q.length; o[2] += all[j][2] / q.length; }); return o; })();
      const k = r === 0 ? 0.03 : 0.6; const c = was[r * n + i];
      all[v] = [0, 1, 2].map((a) => c[a] + ((L[a] + R[a] + U[a] + D[a]) / 4 - c[a]) * k);
    }
  }
  void near;
  return all;
}

/** { at: points, eyes: [{c, r}], skull } */
export function sculpt(P, opts = {}) {
  const pl = plan(); const all = place(P, opts); const skull = pl.skull;
  const eyes = [0, 1].map((h) => {
    const iris = P[h ? 473 : 468]; const rim = h ? [474, 475, 476, 477] : [469, 470, 471, 472];
    const ir = rim.reduce((t, i) => t + Math.hypot(P[i][0] - iris[0], P[i][1] - iris[1]) / 4, 0);
    const r = 0.196; const { loop, from } = pl.holes[h];
    const lids = loop.map((v) => all[v]);
    const mid = [lids.reduce((t, p) => t + p[0], 0) / lids.length, lids.reduce((t, p) => t + p[1], 0) / lids.length];
    // the ball sits in the middle of the lids and touches them; the gaze comes from turning it
    const c = [mid[0] * 0.75 + iris[0] * 0.25, mid[1] * 0.6 + iris[1] * 0.4, 0];
    const zs = lids.map((p) => { const q = (r + 0.016) ** 2 - (p[0] - c[0]) ** 2 - (p[1] - c[1]) ** 2; return p[2] - Math.sqrt(Math.max(0.0012, q)); }).sort((a, b) => a - b);
    c[2] = zs[Math.floor(zs.length * 0.55)];
    // lay the lids on the ball: nothing of the eye pokes through, nothing gapes
    const drape = (p, gap) => { const R = r + gap; const x = p[0] - c[0]; const y = p[1] - c[1]; const q = R * R - x * x - y * y; return [p[0], p[1], q > 0.0016 ? c[2] + Math.sqrt(q) : Math.min(p[2], c[2] + 0.04)]; };   // his own lid line, laid on the ball: the opening keeps its size
    const lift = (p, gap, k) => { const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]]; const l = Math.hypot(...d); const want = r + gap; if (l < want || k) { const q = (k ? l + (want - l) * k : want) / l; return [c[0] + d[0] * q, c[1] + d[1] * q, c[2] + d[2] * q]; } return p; };
    loop.forEach((v) => { all[v] = drape(all[v], 0.017); });
    const seen = new Set(loop); let front = loop; 
    for (const k of [0.45, 0.2]) { const nx = []; front.forEach((v) => pl.near[v].forEach((q) => { if (!seen.has(q)) { seen.add(q); nx.push(q); all[q] = lift(all[q], 0.026, 0); void k; } })); front = nx; }
    loop.forEach((v, i) => { const p = all[v]; const d = norm([p[0] - c[0], p[1] - c[1], p[2] - c[2]]); [0.002, -0.05].forEach((g, k) => { const q = r + g; all[from + k * loop.length + i] = [c[0] + d[0] * q * (k ? 1.05 : 1), c[1] + d[1] * q * (k ? 1.05 : 1), c[2] + d[2] * q - (k ? 0.03 : 0.004)]; }); });
    return { c, r, ir: Math.max(0.082, Math.min(0.105, ir)), look: [(iris[0] - c[0]) / r, (iris[1] - c[1]) / r] };
  });
  const { loop, from, deep } = pl.holes[2]; const m = loop.reduce((t, v) => [t[0] + all[v][0] / loop.length, t[1] + all[v][1] / loop.length, t[2] + all[v][2] / loop.length], [0, 0, 0]);
  for (let k = 1; k <= deep; k += 1) loop.forEach((v, i) => { const p = all[v]; const q = [0, 0.03, 0.12, 0.3][k]; const w = [1, 1.0, 1.02, 0.4][k]; all[from + (k - 1) * loop.length + i] = [m[0] + (p[0] - m[0]) * w, m[1] + (p[1] - m[1]) * (k === 1 ? 0.8 : k === 2 ? 2.2 : 1), p[2] - q]; });
  const gape = Math.hypot(P[13][0] - P[14][0], P[13][1] - P[14][1]);
  return { at: all, eyes, skull, mouth: { c: m, gape, wide: Math.abs(P[78][0] - P[308][0]) } };
}

/** The measured points of one photo: pose taken out, and the way back from the head to the picture. */
export function straighten(f) {
  const m = f.matrix; const R = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]].map((c) => norm(c));
  const Q = f.points.map((p) => R.map((c) => c[0] * p[0] - c[1] * p[1] - c[2] * p[2]));
  const a = Q[468]; const b = Q[473]; const c = a.map((v, k) => (v + b[k]) / 2); const s = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const toPhoto = (q) => { const w = q.map((v, k) => v * s + c[k]); return [0, 1].map((k) => (k ? -1 : 1) * (R[0][k] * w[0] + R[1][k] * w[1] + R[2][k] * w[2])); };
  const fromPhoto = (x, y, z) => R.map((r, k) => (r[0] * x - r[1] * y + r[2] * z - c[k]) / s);
  return { P: Q.map((q) => q.map((v, k) => (v - c[k]) / s)), toPhoto, fromPhoto, pose: R, unit: s, towards: [R[0][2], R[1][2], R[2][2]] };
}
/** Any picture value of the 468 points, carried to every point of the fine face. */
export const carry = (list) => refineAll(list.map((p) => [p[0], p[1], 0]));

/** Smooth directions for a set of points and triangles. */
export function directions(all, tri, twin = []) {
  const o = new Float32Array((all.length + twin.length) * 3); const idx = twin.length ? tri.map((v) => (v >= all.length ? twin[v - all.length] : v)) : tri;
  for (let i = 0; i < idx.length; i += 3) {
    const a = all[idx[i]]; const b = all[idx[i + 1]]; const c = all[idx[i + 2]];
    const ux = b[0] - a[0]; const uy = b[1] - a[1]; const uz = b[2] - a[2]; const vx = c[0] - a[0]; const vy = c[1] - a[1]; const vz = c[2] - a[2];
    const x = uy * vz - uz * vy; const y = uz * vx - ux * vz; const z = ux * vy - uy * vx;
    for (let k = 0; k < 3; k += 1) { const q = idx[i + k] * 3; o[q] += x; o[q + 1] += y; o[q + 2] += z; }
  }
  for (let i = 0; i < o.length; i += 3) { const l = Math.hypot(o[i], o[i + 1], o[i + 2]) || 1; o[i] /= l; o[i + 1] /= l; o[i + 2] /= l; }
  twin.forEach((v, i) => { for (let k = 0; k < 3; k += 1) o[(all.length + i) * 3 + k] = o[v * 3 + k]; });
  return o;
}

/** A made-up man: the average face, moved a little along the ways real faces differ. */
export function someone(rnd) {
  const bell = () => { let t = 0; for (let i = 0; i < 6; i += 1) t += rnd(); return (t - 3) * 1.41; };
  const w = base.modes.map((_, i) => Math.max(-1.9, Math.min(1.9, bell())) * (i === 0 ? 0.35 : 0.95));
  return base.M.map((p, i) => p.map((v, k) => v + base.modes.reduce((t, m, j) => t + m[i * 3 + k] * w[j], 0)));
}
export const AVERAGE = base.M;
