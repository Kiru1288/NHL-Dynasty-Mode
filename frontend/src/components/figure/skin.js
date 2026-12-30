import { carry, directions, norm, plan } from "./sculpt";
import { sheet } from "./sheet";
import { bare as unlit, toScreen } from "./studioLight";

/* His skin, on the head's own map. The photo gives the colour of every spot; the studio light in it is worked
   out from the shape of his face and taken away, so the rink light does the shading. What no photo shows is
   grown from what it does show. */

export const S = 512; const FINE = 1024;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const step = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const lumOf = (r, g, b) => 0.3 * r + 0.59 * g + 0.11 * b;

/** Lay values that live on the points out over the skin map. */
function spreadOut(lists, uv, idx, upTo) {
  const W = lists.map((l) => l[0].length); const total = W.reduce((a, b) => a + b, 0); const out = new Float32Array(S * S * total); const hit = new Uint8Array(S * S);
  const flat = (v) => { const o = []; lists.forEach((l) => o.push(...l[v])); return o; };
  for (let i = 0; i < upTo; i += 3) {
    const v = [idx[i], idx[i + 1], idx[i + 2]]; const p = v.map((q) => [uv[q][0] * S, (1 - uv[q][1]) * S]);
    const den = (p[1][1] - p[2][1]) * (p[0][0] - p[2][0]) + (p[2][0] - p[1][0]) * (p[0][1] - p[2][1]); if (Math.abs(den) < 1e-7) continue;
    const A = v.map(flat);
    const x0 = Math.floor(Math.min(p[0][0], p[1][0], p[2][0]) - 0.5); const x1 = Math.ceil(Math.max(p[0][0], p[1][0], p[2][0]) + 0.5);
    const y0 = Math.max(0, Math.floor(Math.min(p[0][1], p[1][1], p[2][1]) - 0.5)); const y1 = Math.min(S - 1, Math.ceil(Math.max(p[0][1], p[1][1], p[2][1]) + 0.5));
    for (let y = y0; y <= y1; y += 1) for (let x = x0; x <= x1; x += 1) {
      const a = ((p[1][1] - p[2][1]) * (x + 0.5 - p[2][0]) + (p[2][0] - p[1][0]) * (y + 0.5 - p[2][1])) / den; const b = ((p[2][1] - p[0][1]) * (x + 0.5 - p[2][0]) + (p[0][0] - p[2][0]) * (y + 0.5 - p[2][1])) / den; const c = 1 - a - b;
      if (a < -0.02 || b < -0.02 || c < -0.02) continue;
      const q = y * S + (((x % S) + S) % S); hit[q] = 1;
      for (let k = 0; k < total; k += 1) out[q * total + k] = A[0][k] * a + A[1][k] * b + A[2][k] * c;
    }
  }
  return { out, hit, total };
}

function blur(src, r) {                                    // three box passes, wrapping round the head
  let a = src; const n = 2 * r + 1;
  for (let k = 0; k < 2; k += 1) {
    const b = new Float32Array(S * S); const c = new Float32Array(S * S);
    for (let y = 0; y < S; y += 1) { let t = 0; const o = y * S; for (let x = -r; x <= r; x += 1) t += a[o + ((x + S) % S)]; for (let x = 0; x < S; x += 1) { b[o + x] = t / n; t += a[o + ((x + r + 1) % S)] - a[o + ((x - r + S) % S)]; } }
    const t = new Float64Array(S); for (let y = -r; y <= r; y += 1) { const o = clamp(y, 0, S - 1) * S; for (let x = 0; x < S; x += 1) t[x] += b[o + x]; }   // whole rows at a time: the same sums, far kinder to the memory
    for (let y = 0; y < S; y += 1) { const o = y * S; const p = Math.min(S - 1, y + r + 1) * S; const q = Math.max(0, y - r) * S; for (let x = 0; x < S; x += 1) { c[o + x] = t[x] / n; t[x] += b[p + x] - b[q + x]; } }
    a = c;
  }
  return a;
}

function solve(A, b) {
  const n = b.length;
  for (let i = 0; i < n; i += 1) { A[i][i] += 1e-3 * (A[0][0] || 1) * (i ? 1 : 0); }
  for (let i = 0; i < n; i += 1) { let p = i; for (let j = i + 1; j < n; j += 1) if (Math.abs(A[j][i]) > Math.abs(A[p][i])) p = j; [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]]; if (Math.abs(A[i][i]) < 1e-9) continue; for (let j = i + 1; j < n; j += 1) { const f = A[j][i] / A[i][i]; for (let k = i; k < n; k += 1) A[j][k] -= f * A[i][k]; b[j] -= f * b[i]; } }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) { let t = b[i]; for (let k = i + 1; k < n; k += 1) t -= A[i][k] * x[k]; x[i] = Math.abs(A[i][i]) < 1e-9 ? 0 : t / A[i][i]; }
  return x;
}
const wave = (x, y, z) => [1, x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1];

const speckle = (() => { let made = null; return () => { if (made) return made; let s = 41; const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; made = new Float32Array(FINE * FINE); for (let i = 0; i < made.length; i += 1) made[i] = rnd() - 0.5; const o = new Float32Array(FINE * FINE); const m = FINE - 1; for (let y = 0; y < FINE; y += 1) for (let x = 0; x < FINE; x += 1) { let t = 0; for (let a = -1; a <= 1; a += 1) for (let b = -1; b <= 1; b += 1) t += made[((y + a) & m) * FINE + ((x + b) & m)]; o[y * FINE + x] = t / 3; } made = o; return made; }; })();

/** Where a man grows a beard, on the average head: 0 to 1. */
const beardPlace = (x, y, z) => {
  const ax = Math.abs(x);
  const lip = step(0.62, 0.42, ax) * step(-0.74, -0.84, y) * step(-1.3, -1.1, y);
  const line = -0.52 - 0.62 * step(1.1, 0.45, ax);         // from the ear down across the cheek to the corner of the mouth
  const jaw = step(line + 0.08, line - 0.1, y) * step(-2.15, -1.95, y) * step(-1.35, -1.05, z);
  return Math.max(lip, jaw * (ax < 0.42 && y > -1.22 ? step(-1.1, -1.22, y) : 1));
};
/** Where the scalp is when the photo can't say. */
export const scalpPlace = (x, y, z, high = 0.86) => {
  const deg = Math.abs(Math.atan2(x, z + 1.3)) * 57.3;
  const line = deg < 34 ? high - 0.1 * step(16, 34, deg) + 0.06 * step(20, 28, deg) * (1 - step(28, 40, deg)) : deg < 72 ? high - 0.08 - (high + 0.23) * step(36, 58, deg) : deg < 98 ? -0.3 + 0.6 * step(66, 80, deg) - 0.1 * step(84, 98, deg) : 0.2 - 1.15 * step(94, 124, deg);
  return step(line - 0.07, line + 0.07, y);
};

/** man = { at, P }, view = straighten(..) and photo, or traits for a man without one. */
export function paintSkin(head, { photo, view, points, skin: skinHex, hair: hairHex, traits, made, bare, ink, flesh }) {
  const pl = plan(); const nrm = directions(head.at, pl.idx, pl.twin); const n = pl.count; const upTo = pl.two.tris.length + RINGS_TRIS(pl);
  const zero = [0, 0]; const pic = photo ? carry(points) : null;
  if (pic) pl.holes.slice(0, 2).forEach(({ loop }) => { const c = loop.reduce((t, v) => [t[0] + pic[v][0] / loop.length, t[1] + pic[v][1] / loop.length], [0, 0]); loop.forEach((v) => { const d = [pic[v][0] - c[0], (pic[v][1] - c[1]) * 1.5]; const l = Math.hypot(d[0], d[1]) || 1; pic[v] = [pic[v][0] + (d[0] / l) * 0.0045, pic[v][1] + (d[1] / l) * 0.0045]; }); });
  const lists = [head.at.slice(0, n), Array.from({ length: n }, (_, i) => [nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]]), pl.home.slice(),
    Array.from({ length: n }, (_, i) => (photo ? (i < pl.face ? [pic[i][0], pic[i][1]] : view.toPhoto(head.at[i])) : zero)),
    Array.from({ length: n }, (_, i) => [i < pl.face ? pl.lips[i] : 0, i < pl.face ? pl.brows[i] : 0])];
  pl.twin.forEach((v) => lists.forEach((l) => l.push(l[v])));
  const { out: A, hit, total: K } = spreadOut(lists, pl.uv, pl.idx, upTo);
  // 0 place, 3 facing, 6 same spot on the average head, 9 photo, 11 lips, 12 brows
  const skin = rgb(skinHex); const hair = rgb(hairHex); const M = S * S; const col = [0, 1, 2].map(() => new Float32Array(M)); const sure = new Float32Array(M);
  const scalp = new Float32Array(M); const beard = new Float32Array(M); const brow = new Float32Array(M); const lips = new Float32Array(M); const place = new Float32Array(M);
  const edge = new Float32Array(M); let rough = 0; const cast = 1; const said = skin.slice();
  if (photo) {
    const N = photo.width; const d = photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data;
    const get = (px, py, k) => { const x0 = clamp(Math.floor(px), 0, N - 2); const y0 = clamp(Math.floor(py), 0, N - 2); const fx = clamp(px - x0, 0, 1); const fy = clamp(py - y0, 0, 1); const i = (y0 * N + x0) * 4; const j = i + N * 4; return (d[i + k] * (1 - fx) + d[i + 4 + k] * fx) * (1 - fy) + (d[j + k] * (1 - fx) + d[j + 4 + k] * fx) * fy; };
    const his = ink ? ink.skin.map((v, k) => (k === 2 ? v * cast : v)) : skin; const top = ink ? ink.hair.map((v, k) => (k === 2 ? v * cast : v)) : hair; const far = top.reduce((t, c, k) => t + (c - his[k]) ** 2, 0) || 1; const [ex, ey, ez] = view.towards; const alike = Math.sqrt(far) < 45;   // fair hair on fair skin: colour can't find the hairline
    for (let i = 0; i < M; i += 1) {
      if (!hit[i]) continue; const o = i * K;
      const px = A[o + 9] * N - 0.5; const py = A[o + 10] * N - 0.5; const face = A[o + 3] * ex + A[o + 4] * ey + A[o + 5] * ez;
      const c = [get(px, py, 0), get(px, py, 1), get(px, py, 2) * cast]; for (let k = 0; k < 3; k += 1) col[k][i] = c[k];
      const [hx, hy, hz] = [A[o + 6], A[o + 7], A[o + 8]];
      let see = step(0.2, 0.5, face) * step(200, 250, get(px, py, 3)); if (px < 1 || py < 1 || px > N - 2 || py > N - 2) see = 0;
      if (hy < -1.45 && hz < -0.95) see = 0;               // under the jaw is his shadow, not his skin
      if (Math.abs(hx) > 0.98 && hy < 0.05) see *= step(1.16, 1.02, Math.abs(hx));   // ears and hair at the edge
      const like = clamp(0.5 + [0, 1, 2].reduce((t, k) => t + (his[k] + top[k] - 2 * c[k]) * (his[k] - top[k]), 0) / (2 * far), 0, 1);
      const could = Math.max(step(0.42, 0.62, hy), step(0.86, 0.98, Math.abs(hx)) * step(-0.5, -0.3, hy));
      const seen = Math.max(could * step(0.42, 0.62, like), scalpPlace(hx, hy, hz, alike ? 0.86 : 1.22) * (alike ? 1 : step(0.3, 0.5, like))); const guess = scalpPlace(hx, hy, hz);
      const trust = step(0.05, 0.3, face) * (hy > 1.25 ? step(1.7, 1.25, hy) : 1);
      const shows = alike || !flesh ? 0 : step(0.5, 0.85, flesh[clamp(Math.round(py), 0, N - 1) * N + clamp(Math.round(px), 0, N - 1)]) * step(1.05, 0.9, hy) * step(0.0, 0.2, face);   // skin the photo plainly shows is never scalp
      scalp[i] = (seen * trust + guess * (1 - trust)) * (1 - shows);
      sure[i] = see * (1 - step(0.12, 0.45, could * like)); edge[i] = could * trust;
      lips[i] = A[o + 11]; brow[i] = A[o + 12]; place[i] = beardPlace(hx, hy, hz);
    }
    // a clean hairline: no lone specks of hair on the forehead, and no skin colour taken from right beside it
    // wet or shining hair can look like skin on top: above his hairline it is all hair, unless he is bald
    if (traits?.style !== "bald") { const b = blur(scalp, 5); for (let x = Math.round(S * 0.24); x < S * 0.76; x += 1) { let y = Math.round(S * 0.42); let run = 0; while (y > 0 && run < 10) { run = b[y * S + x] > 0.6 ? run + 1 : 0; y -= 1; } if (run >= 10) for (; y >= 0; y -= 1) if (hit[y * S + x]) scalp[y * S + x] = 1; } }
    { const b = blur(scalp, 5); for (let i = 0; i < M; i += 1) scalp[i] = step(0.34, 0.62, b[i]); const w = blur(scalp, 5); for (let i = 0; i < M; i += 1) sure[i] *= 1 - edge[i] * step(0.03, 0.2, w[i]); }
    // the studio light, as a smooth function of which way the skin faces
    const L = new Float32Array(M); for (let i = 0; i < M; i += 1) if (hit[i]) L[i] = Math.log(Math.max(8, lumOf(col[0][i], col[1][i], col[2][i])));
    let fit = [Math.log(lumOf(...skin)), 0, 0, 0, 0, 0, 0, 0, 0]; const say = (o) => wave(A[o + 3], A[o + 4], A[o + 5]).reduce((t, v, k) => t + v * fit[k], 0);
    for (let round = 0; round < 5; round += 1) {
      const Q = Array.from({ length: 9 }, () => new Array(9).fill(0)); const B = new Array(9).fill(0);
      for (let i = 0; i < M; i += 5) { if (sure[i] < 0.3 || lips[i] > 0.2 || brow[i] > 0.2) continue; const o = i * K; const e = L[i] - (round ? say(o) : fit[0]); const w = sure[i] * (1 - 0.75 * place[i]) * (round || Math.abs(e) < 0.9 ? 1 / (1 + (e / (e < 0 ? 0.08 : 0.14)) ** 2) : 0); const v = wave(A[o + 3], A[o + 4], A[o + 5]); for (let a = 0; a < 9; a += 1) { B[a] += w * v[a] * L[i]; for (let b = 0; b < 9; b += 1) Q[a][b] += w * v[a] * v[b]; } }
      fit = solve(Q, B);
    }
    const base = Math.log(lumOf(...skin)); const res = new Float32Array(M);
    for (let i = 0; i < M; i += 1) if (hit[i]) res[i] = (L[i] - clamp(say(i * K), base - 0.9, base + 0.35)) * sure[i];
    const R = view.pose; const IN = [0, 0, 0]; const OUT = [0, 0, 0]; const wide = blur(res, 12); const conf = blur(sure, 12);
    for (let i = 0; i < M; i += 1) {
      if (!hit[i]) continue; const o = i * K; const m = conf[i] > 0.05 ? wide[i] / conf[i] : 0; const keepDark = Math.max(place[i], brow[i], lips[i]);
      let r = res[i] - 0.45 * Math.max(0, m) - 0.3 * Math.min(0, m) * (1 - keepDark); if (r > 0) r *= 0.8; r = clamp(r, -1.6, 0.35);
      const hairy = step(0.14, 0.42, -r); beard[i] = place[i] * hairy * sure[i]; brow[i] *= step(0.08, 0.35, -r);
      // the exact way back: what colour must his skin be for the room's light to give this photo again?
      const a = A[o + 3]; const b = A[o + 4]; const c = A[o + 5]; const l = Math.sqrt(a * a + b * b + c * c) || 1; IN[0] = col[0][i]; IN[1] = col[1][i]; IN[2] = col[2][i];
      unlit(IN, (a * R[0][0] + b * R[1][0] + c * R[2][0]) / l, (a * R[0][1] + b * R[1][1] + c * R[2][1]) / l, (a * R[0][2] + b * R[1][2] + c * R[2][2]) / l, OUT);
      for (let k = 0; k < 3; k += 1) col[k][i] = toScreen(OUT[k]);
    }
    // the photo is small and saved with loss: ease its colour noise, keep its light and dark
    const lumNow = new Float32Array(M); for (let i = 0; i < M; i += 1) lumNow[i] = lumOf(col[0][i], col[1][i], col[2][i]) || 1;
    const near3 = blur(sure, 3);
    for (let k = 0; k < 3; k += 1) { const q = new Float32Array(M); for (let i = 0; i < M; i += 1) q[i] = (col[k][i] / lumNow[i]) * sure[i]; const b = blur(q, 3); for (let i = 0; i < M; i += 1) if (near3[i] > 0.02) { const ease = 0.35 * (1 - step(0.02, 0.2, lips[i])); col[k][i] = lumNow[i] * ((col[k][i] / lumNow[i]) * (1 - ease) + (b[i] / near3[i]) * ease); } }
    { const his = unlit(said, 0, 0.15, 0.98); for (let k = 0; k < 3; k += 1) skin[k] = toScreen(his[k]); }
  } else if (made) {
    { const his = unlit(skin.map((v, k) => v * Math.min(1.16, 238 / Math.max(...skin)) * [1, 1.0, 1.035][k]), 0, 0.15, 0.98); for (let k = 0; k < 3; k += 1) skin[k] = toScreen(his[k]); }
    // a made-up man: the measured average skin, bent his own way; his hairline and beard are measured shapes too
    const at64 = (m, x, y, rows) => { const fx = clamp(x / 8 - 0.5, 0, 62.99); const fy = clamp(y / 8 - 0.5, 0, rows - 1.01); const a = Math.floor(fx); const b = Math.floor(fy); const u = fx - a; const v = fy - b; const q = b * 64 + a; return ((m[q] * (1 - u) + m[q + 1] * u) * (1 - v) + (m[q + 64] * (1 - u) + m[q + 65] * u) * v) / 99; };
    const sp = speckle();
    for (let i = 0; i < M; i += 1) {
      if (!hit[i]) continue; const o = i * K; const x = i % S; const y = (i / S) | 0; const [hx, hy, hz] = [A[o + 6], A[o + 7], A[o + 8]];
      sure[i] = 1; lips[i] = A[o + 11]; place[i] = beardPlace(hx, hy, hz); const c = [0, 1, 2].map((k) => made.map(x, y, k) + (made.pore ? made.pore(x, y) : 0)); const dark = -(0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]);
      brow[i] = A[o + 12] * step(0.1, 0.42, dark) * made.brow;
      scalp[i] = made.bald ? 0 : y < 316 ? step(0.3, 0.7, at64(made.scalp, x, y, 40)) : scalpPlace(hx, hy, hz); if (made.cover && !made.bald && A[o + 5] > 0) { const t = step(0.05, 0.3, A[o + 5]); scalp[i] = scalpPlace(hx, hy, hz) * (1 - t) + made.cover(A[o], A[o + 1]) * t; } if (hz < -1.0 && !made.bald) scalp[i] = Math.max(scalp[i], scalpPlace(hx, hy, hz));
      beard[i] = made.beard ? clamp(at64(made.beard, x, y, 64) * 1.15, 0, 1) * place[i] : 0;
      const spot = made.freckle ? made.freckle * 0.2 * step(1.1, 1.9, sp[((y * 2) >> 1) * FINE + ((x * 2) >> 1)] * 2) * Math.exp(-(((Math.abs(hx) - 0.55) / 0.5) ** 2 + ((hy + 0.45) / 0.4) ** 2)) : 0;
      for (let k = 0; k < 3; k += 1) { let v = skin[k] * Math.exp(c[k] * (1 - (1 - made.brow) * step(0.2, 0.8, A[o + 12]))) * (1 - spot * [0.6, 1, 1.2][k]); v += (hair[k] * 0.72 - v) * beard[i] * 0.62; v *= 1 - step(0.2, 0.8, lips[i]) * [0.03, 0.17, 0.13][k]; col[k][i] = v; }
    }
    if (!made.bald) { const b = blur(scalp, 6); for (let i = 0; i < M; i += 1) scalp[i] = step(0.38, 0.64, b[i]); }   // no stray tufts on the forehead
    made.marks.forEach(([u, v, r, d]) => { const cx = u * S; const cy = v * S; const R = Math.ceil(r * S * 2); for (let y = Math.floor(cy - R); y <= cy + R; y += 1) for (let x = Math.floor(cx - R); x <= cx + R; x += 1) { const i = y * S + x; const q = d * step(r * S * 1.4, r * S * 0.4, Math.hypot(x - cx, y - cy)); for (let k = 0; k < 3; k += 1) col[k][i] *= 1 - q * [0.7, 1, 1.05][k]; } });
  } else {
    const b = traits.beard && traits.beard !== "none" ? traits.beard : null; const goatee = b === "goatee"; const tash = b === "mustache";
    for (let i = 0; i < M; i += 1) {
      if (!hit[i]) continue; const o = i * K; const [hx, hy, hz] = [A[o + 6], A[o + 7], A[o + 8]]; const ax = Math.abs(hx);
      sure[i] = 1; lips[i] = A[o + 11]; brow[i] = A[o + 12]; place[i] = beardPlace(hx, hy, hz);
      scalp[i] = traits.style === "bald" ? 0 : scalpPlace(hx, hy, hz, (traits.line ?? 0.86) + 0.035 * Math.sin(hx * 17 + (traits.seed || 0) % 9) + 0.025 * Math.sin(hx * 41));
      beard[i] = b ? place[i] * (tash ? (hy > -1.06 && ax < 0.6 ? 1 : 0) : goatee ? step(0.62, 0.48, ax) : 1) * (b === "stubble" ? 0.32 : 1) : 0;
      const warm = 0.1 * Math.exp(-(((ax - 0.62) / 0.3) ** 2 + ((hy + 0.62) / 0.3) ** 2)) + 0.13 * Math.exp(-((ax / 0.2) ** 2 + ((hy + 0.6) / 0.2) ** 2));
      const eye = 0.2 * Math.exp(-(((ax - 0.5) / 0.32) ** 2 + ((hy + 0.06) / 0.17) ** 2));
      const lip = step(0.25, 0.8, lips[i]) * 0.6; const br = step(0.45, 0.95, brow[i]) * 0.5; brow[i] = step(0.5, 0.95, brow[i] - 0.12 * Math.sin((traits.seed || 1) % 7)) * 0.8;
      const full = beard[i] * 0.78;
      const c = [skin[0] * (1 - eye * 0.8), skin[1] * (1 - eye - warm), skin[2] * (1 - eye * 0.9 - warm * 1.1)]; const l = [skin[0] * 0.78, skin[1] * 0.5, skin[2] * 0.52];
      for (let k = 0; k < 3; k += 1) { let v = c[k] + (l[k] - c[k]) * lip; v += (hair[k] * 0.75 - v) * br; v += (hair[k] * 0.7 - v) * full; col[k][i] = v; }
    }
  }
  // grow the known skin over everything unknown: wide rings first, then finer
  const fill = [0, 1, 2].map(() => new Float32Array(M)); const plain = new Float32Array(M);
  for (let i = 0; i < M; i += 1) plain[i] = sure[i] * (1 - beard[i]) * (1 - step(0.1, 0.4, lips[i])) * (1 - step(0.1, 0.4, brow[i]));
  const C2 = blur(plain, 22); const C1 = blur(sure, 6);
  for (let k = 0; k < 3; k += 1) {
    const q2 = new Float32Array(M); const q1 = new Float32Array(M); for (let i = 0; i < M; i += 1) { q2[i] = col[k][i] * plain[i]; q1[i] = col[k][i] * sure[i]; }
    const B2 = blur(q2, 22); const B1 = blur(q1, 6);
    for (let i = 0; i < M; i += 1) { const a2 = clamp(C2[i] / 0.25, 0, 1); let v = skin[k] * 0.97; if (C2[i] > 1e-4) v += (B2[i] / C2[i] - v) * a2; if (C1[i] > 1e-4) v += (B1[i] / C1[i] - v) * clamp(C1[i] / 0.6, 0, 1) * 0.8; fill[k][i] = v + (col[k][i] - v) * sure[i]; }
  }
  const scalpSoft = blur(scalp, 2); const scalpFade = blur(scalp, 7).map((v) => ((photo || made?.cover) && bare ? step(0.9, 1, v) : step(0.35, 1, v))); const beardSoft = blur(beard, 2);
  // the beard goes on round the jaw past where the photo sees
  const bd = blur(beard, 14); const bc = blur(sure.map((v, i) => v * place[i]), 14); for (let i = 0; i < M; i += 1) if (place[i] > 0 && sure[i] < 0.9 && bc[i] > 0.01) beardSoft[i] = Math.max(beardSoft[i], place[i] * step(0.35, 0.75, bd[i] / bc[i]) * (1 - sure[i]));
  const short = traits?.style === "bald" || made?.bald ? 0 : 1; void rough;

  const small = sheet(S, S); const sx = small.getContext("2d"); const im = sx.createImageData(S, S);
  for (let i = 0; i < M; i += 1) {
    const h = scalpFade[i] * 0.9 * short; const b = beardSoft[i] * (1 - sure[i]) * 0.7;
    for (let k = 0; k < 3; k += 1) { let v = hit[i] ? fill[k][i] : skin[k]; v += (hair[k] * 0.62 - v) * h; v += (hair[k] * 0.7 - v) * b; im.data[i * 4 + k] = clamp(v, 0, 255); } { const q = i * 4; const l = lumOf(im.data[q], im.data[q + 1], im.data[q + 2]); for (let k = 0; k < 3; k += 1) im.data[q + k] = clamp(l + (im.data[q + k] - l) * (photo || made ? 1 : 0.86), 0, 255); } im.data[i * 4 + 3] = 255;
  }
  sx.putImageData(im, 0, 0);
  // finer than the photo: pores, faint blotches, and the small creases he does have
  const map = sheet(FINE, FINE); const mx = map.getContext("2d", { willReadFrequently: true }); mx.imageSmoothingQuality = "high"; mx.drawImage(small, 0, 0, FINE, FINE);
  const mi = mx.getImageData(0, 0, FINE, FINE); const bump = sheet(FINE, FINE); const bx = bump.getContext("2d"); const bi = bx.createImageData(FINE, FINE); const sp = speckle();
  const lum = new Float32Array(M); for (let i = 0; i < M; i += 1) lum[i] = lumOf(fill[0][i], fill[1][i], fill[2][i]); const soft = blur(lum, 4);
  for (let y = 0; y < FINE; y += 1) for (let x = 0; x < FINE; x += 1) {
    const i = (y * FINE + x) * 4; const q = (y >> 1) * S + (x >> 1); const g = sp[y * FINE + x]; const w = sp[((y >> 3) * FINE + (x >> 3)) % (FINE * FINE)];
    const hairy = Math.max(((photo || made?.cover) && bare ? 0 : scalpSoft[q]) * (0.12 + 0.88 * short), beardSoft[q]); const f = 1 + g * (0.05 + 0.35 * hairy) + w * 0.015;
    for (let k = 0; k < 3; k += 1) mi.data[i + k] = clamp(mi.data[i + k] * f, 0, 255);
    const cut = clamp((lum[q] - soft[q]) * (photo ? 0.5 : 1.4), -34, 14) * (1 - hairy) * (1 - lips[q] * 0.5);
    const v = clamp(140 + g * 46 + cut, 0, 255); bi.data[i] = bi.data[i + 1] = bi.data[i + 2] = v; bi.data[i + 3] = 255;
  }
  mx.putImageData(mi, 0, 0); bx.putImageData(bi, 0, 0);
  const look = (mask) => (u, v) => mask[clamp(Math.floor((1 - v) * S), 0, S - 1) * S + ((Math.floor(u * S) % S) + S) % S];
  const colour = (u, v) => { const i = clamp(Math.floor((1 - v) * S), 0, S - 1) * S + ((Math.floor(u * S) % S) + S) % S; return [fill[0][i], fill[1][i], fill[2][i]]; };
  return { map, bump, normals: nrm, scalp: look(scalpSoft), beard: look(beardSoft), brow: look(brow), lips: look(lips), colour };
}
const RINGS_TRIS = (pl) => pl.cols * 30 * 6;
export { norm };
