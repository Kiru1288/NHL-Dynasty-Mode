import { bareHair } from "./studioLight";
import { norm, onMap, plan, skullAt } from "./sculpt";
import { rgb, scalpPlace, step } from "./skin";

/* Hair as game artists build it: a few thousand thin ribbons, each a lock of strands, rooted where his own
   hairline is, combed the way the photo shows and as long as the photo shows. Unit: pupil to pupil. */

const C = [0, 0.32, -1.3];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dice = (s) => () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };

/** What the photo says about his hair: how far it stands off the skull all the way round, which way it lies, its colours. */
export function readHair(m, view, head, hairHex) {
  const N = m.photo.width; const d = m.photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data;
  const lum = new Float32Array(N * N); for (let i = 0; i < N * N; i += 1) lum[i] = 0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2];
  const alpha = (x, y) => { const a = Math.round(x * N); const b = Math.round(y * N); return a < 0 || b < 0 || a >= N || b >= N ? 0 : d[(b * N + a) * 4 + 3]; };
  const s = head.skull; const off = [];
  for (let k = 0; k <= 36; k += 1) {                       // from left ear over the top to right ear
    const a = ((k - 18) / 18) * 1.75; const dir = [Math.sin(a), Math.cos(a), 0]; const p = skullAt(dir, s); const r0 = Math.hypot(p[0] - C[0], p[1] - C[1]);
    let r = r0 + 1.1; while (r > r0 - 0.3 && alpha(...view.toPhoto([C[0] + dir[0] * r, C[1] + dir[1] * r, C[2] + 0.2])) < 128) r -= 0.01;
    off.push(clamp(r - r0, -0.12, 1.1));
  }
  // ears stick out of the outline: the hair there is no thicker than just above them
  const lim = (i, j) => { off[i] = Math.min(off[i], off[j] + 0.03); }; for (let i = 6; i >= 0; i -= 1) { lim(i, i + 1); lim(36 - i, 35 - i); }
  const even = off.map((v, i) => (off[Math.max(0, i - 1)] + v * 2 + off[Math.min(36, i + 1)]) / 4);
  // the grain: which way the light and dark run, averaged over small patches
  const G = 28; const flow = new Float32Array(G * G * 3); const cell = N / G / 2;
  for (let gy = 0; gy < G; gy += 1) for (let gx = 0; gx < G; gx += 1) {
    const cx = (0.25 + (gx + 0.5) / G / 2) * N; const cy = (0.04 + (gy + 0.5) / G / 2) * N; let xx = 0; let yy = 0; let xy = 0;
    for (let y = Math.round(cy - cell); y <= cy + cell; y += 1) for (let x = Math.round(cx - cell); x <= cx + cell; x += 1) { if (x < 1 || y < 1 || x > N - 2 || y > N - 2) continue; const i = y * N + x; if (d[i * 4 + 3] < 250 || d[(i - N) * 4 + 3] < 250) continue; const gxv = lum[i + 1] - lum[i - 1]; const gyv = lum[i + N] - lum[i - N]; xx += gxv * gxv; yy += gyv * gyv; xy += gxv * gyv; }
    const t = xx + yy; const co = t > 60 ? Math.hypot(xx - yy, 2 * xy) / t : 0; const a = 0.5 * Math.atan2(2 * xy, xx - yy) + Math.PI / 2; const i = (gy * G + gx) * 3; flow[i] = Math.cos(a); flow[i + 1] = -Math.sin(a); flow[i + 2] = co;
  }
  const grain = (p) => { const [x, y] = view.toPhoto(p); const gx = Math.floor((x - 0.25) * 2 * G); const gy = Math.floor((y - 0.04) * 2 * G); if (gx < 0 || gy < 0 || gx >= G || gy >= G) return null; const i = (gy * G + gx) * 3; return [flow[i], flow[i + 1], flow[i + 2]]; };
  const own = rgb(hairHex); const L0 = Math.max(12, 0.3 * own[0] + 0.59 * own[1] + 0.11 * own[2]);
  const sk = rgb(m.skin); const sl = 0.3 * sk[0] + 0.59 * sk[1] + 0.11 * sk[2]; const isSkin = (i) => { const l = lum[i]; return l > sl * 0.62 && [0, 1, 2].reduce((t, k) => t + Math.abs(d[i * 4 + k] / l - sk[k] / sl), 0) < [0, 1, 2].reduce((t, k) => t + Math.abs(d[i * 4 + k] / l - own[k] / L0), 0); };
  const colour = (p) => { const [x, y] = view.toPhoto(p); const a = Math.round(x * N); const b = Math.round(y * N); const i = b * N + a; if (a < 1 || b < 1 || a > N - 2 || b > N - 2 || d[i * 4 + 3] < 250 || d[(i - 2 * N) * 4 + 3] < 250 || isSkin(i)) return null; const k = clamp((lum[i] / L0) ** 0.75, 0.45, L0 < 70 ? 1.35 : 1.7) * L0; const q = Math.max(10, lum[i]); return [0, 1, 2].map((j) => (d[i * 4 + j] / q * 0.2 + own[j] / L0 * 0.8) * k); };
  // long hair shows beside the neck, below the ears
  let long = 0; const hits = [-1, 1].map((q) => { let n = 0; for (let y = -0.95; y > -1.7; y -= 0.05) { const e = Math.abs(head.at[0][0]) + 1.0; for (const w of [e + 0.02, e + 0.1]) { const p = view.toPhoto([q * w, y, -1]); const a = Math.round(p[0] * N); const b = Math.round(p[1] * N); const i = b * N + a; if (d[i * 4 + 3] > 200 && Math.abs(lum[i] - L0) < 26 && !isSkin(i) && [0, 1, 2].reduce((t, k) => t + Math.abs(d[i * 4 + k] - own[k]), 0) < 80) n += 1; } } return n; }); long = clamp((Math.max(...hits) - 5) / 12, 0, 1);
  const reach = [-1, 1].map((q) => { let best = 0; for (let y = -0.55; y < 0.05; y += 0.05) { let r = 1.7; while (r > 0.9 && alpha(...view.toPhoto([q * r, y, -1])) < 128) r -= 0.01; best = Math.max(best, r); } return best; });
  let cs = 0; let cn = 0; for (let k = 0; k < 40; k += 1) { const a = ((k % 10) / 9 - 0.5) * 1.5; const e = 0.95 + Math.floor(k / 10) * 0.14; const g = grain(add(C, [Math.sin(a) * Math.cos(e), Math.sin(e), 0.7 * Math.cos(e)], 1.6)); if (g && g[2]) { cs += g[2]; cn += 1; } }
  const calm = cn ? cs / cn : 0.6; const curl = step(0.62, 0.36, calm) * step(0.1, 0.26, Math.max(...even));
  return { off: even, grain, colour, long, curl, reach, calm };
}
/** The same facts for a man the game drew: by the name of his haircut. */
export function drawnHair(style, seed) {
  const T = { buzz: [0.03, 0.02], crop: [0.14, 0.06], fade: [0.18, 0.02], flat_top: [0.27, 0.05], spiky: [0.32, 0.07], afro: [0.5, 0.42], curly: [0.36, 0.22], flow: [0.27, 0.2], long_blond: [0.25, 0.22], swept: [0.3, 0.1], messy_dark: [0.3, 0.16], red_part: [0.22, 0.09] }[style] || [0.18, 0.08];
  const r = dice(seed || 5); const off = Array.from({ length: 37 }, (_, k) => { const a = Math.abs((k - 18) / 18); return T[1] + (T[0] - T[1]) * step(0.72, 0.3, a) + (r() - 0.5) * 0.02; });
  const lean = { swept: 1, red_part: 1, flow: 0.5, long_blond: 0.4, messy_dark: 0.3 }[style] || 0;
  return { off, grain: () => (lean ? [lean, -0.1, 0.4 * lean] : null), colour: () => null, long: { flow: 0.8, long_blond: 1 }[style] || 0, curl: { afro: 1, curly: 0.8, messy_dark: 0.35 }[style] || 0, up: style === "spiky" || style === "flat_top" ? 0.7 : 0 };
}

/** How far the hair stands off the skull in any direction. */
export function thickness(facts) {
  return (dir) => { const flat = Math.hypot(dir[0], Math.max(dir[1], 0)) || 1e-3; const a = Math.atan2(dir[0], dir[1]); const f = clamp((a / 1.75) * 18 + 18, 0, 36); const i = Math.floor(f); const t = facts.off[i] + (facts.off[Math.min(36, i + 1)] - facts.off[i]) * (f - i); const mid = (facts.off[16] + facts.off[20]) / 2; const v = t * Math.min(1, flat * 1.4) + mid * (1 - Math.min(1, flat * 1.4)); return clamp(v * (dir[1] < -0.1 ? step(-0.75, -0.1, dir[1]) * 0.7 + 0.3 : 1), 0.055, 0.8) * (dir[2] < -0.3 ? 0.9 : 1); };
}

/** Ribbons for the head. cover(p, dir) = 0..1 hair there; cap = a helmet is on. */
/* the same light sum as the photographed hair, so back and front are one colour */
const lay = (c) => { const v = bareHair(c.map((q) => clamp(q, 0, 255))); return v.map((q, i) => (Math.min(255, Math.max(q * 1.14, c[i] * 0.3)) / 255) ** 2.2); };
export function growHair(head, skin, facts, hairHex, { cap = false, seed = 3, amount = 2600, front = null, shown = null, still = false } = {}) {
  const rnd = dice(seed * 977 + 13); const s = head.skull; const fair = step(70, 165, rgb(hairHex)[1]); const grey = rgb(hairHex).reduce((t, v) => t + v / 3, 0); const own = rgb(hairHex).map((v) => grey + (v - grey) * 0.74).map((v, i) => v * [1 + 0.05 * fair, 1 - 0.01 * fair, 1 - 0.06 * fair][i]); const pos = []; const nor = []; const uv = []; const col = []; const idx = [];
  const full = thickness(facts); const thick = (d) => full(d) * (1 - (0.28 * step(0.1, -0.5, d[2]) + 0.42 * step(0.35, -0.35, d[1]) * step(0.15, -0.4, d[2])) * (1 - 0.6 * clamp(facts.long, 0, 1)));   // hair lies closer at the back and nape
  // the hair needs the real skin under it at the front, where the measured face is not a plain skull
  const ground = surface(head);
  const comb = (dir, p) => {
    const side = step(0.45, 0.85, Math.abs(dir[0])) * (1 - step(0.75, 0.95, dir[1])); const rear = step(0.1, -0.55, dir[2]);
    let f = [dir[0] * 0.25, 0, -1]; f = add([f[0] * (1 - side) * (1 - rear), 0, f[2] * (1 - side * 0.65) * (1 - rear)], [0, -1, 0], Math.max(side, rear));
    const g = dir[2] > -0.35 && dir[1] > -0.15 ? facts.grain(p) : null;
    if (g && g[2] > 0.18) { const w = step(0.18, 0.5, g[2]) * 0.85 * (0.25 + 0.75 * step(0.04, 0.3, Math.abs(dir[0]))) * step(-0.35, 0.1, dir[2]); let v = [g[0], g[1], 0]; const away = [dir[0], 0.35, 0]; if (dot(v, add(f, away, 0.6)) < 0) v = [-v[0], -v[1], 0]; f = add([f[0] * (1 - w), f[1] * (1 - w), f[2] * (1 - w * 0.6)], v, w); }
    const n = dot(f, dir); return norm(add(f, dir, -n));
  };
  const pale = 1 - 0.04 * step(60, 165, 0.3 * own[0] + 0.59 * own[1] + 0.11 * own[2]); const curly = facts.curl; const total = Math.round(amount * (1 + 0.7 * curly)); const SEG = curly > 0.5 ? 9 : 6; let made = 0;
  for (let k = 0; k < total * 4 && made < total; k += 1) {
    const y = rnd() * 1.62 - 0.62; const a = rnd() * Math.PI * 2; const q = Math.sqrt(Math.max(0, 1 - y * y)); let dir = [Math.sin(a) * q, y, Math.cos(a) * q];
    const root = ground(dir); const c = skin.scalp(...onMap(root));
    if (c < 0.12 + rnd() * 0.6) continue;
    if (front && dot(dir, front) > (still ? 0.05 : 0.4) + rnd() * 0.2) continue;            // the photo covers this side
    if (front && root[1] < 0.12 && root[2] > -1.05) continue;               // no loose hairs in front of his ears
    if (cap && root[1] > 0.12 - 0.35 * step(0.4, -0.4, dir[2])) continue;
    made += 1;
    const T = Math.min(thick(dir), cap ? 0.09 : 9); const layer = (0.3 + 0.75 * Math.sqrt(rnd())) * (front ? 0.9 : 1); const hang = facts.long * step(0.15, -0.35, dir[2]) * step(0.35, -0.2, dir[1]);
    let long = clamp(T * (2.0 + rnd() * 1.8) + 0.12, 0.12, 1.15) * (hang ? 1 + hang : 1) + hang * 0.35; const rim = step(0.98, 0.55, c) * step(-0.2, 0.3, dir[2]); const wide = (0.045 + 0.04 * rnd()) * (T < 0.1 ? 0.7 : 1) * (1 - 0.45 * curly) * (1 - 0.72 * rim); if (rim > 0.3) long *= 0.75 + rnd() * 0.3;
    const turn = (rnd() - 0.5) * 0.5; const wob = curly * (0.035 + rnd() * 0.04) + 0.008; const phase = rnd() * 6.3; const tone = (0.84 + rnd() * 0.6) * pale; const lane = Math.floor(rnd() * 4);
    const side = step(0.45, 0.8, Math.abs(dir[0])) * step(0.55, 0.1, dir[1]) * (1 - facts.long); long *= 1 - 0.62 * side;
    const from = pos.length / 3; let drop = 0; let p = root;
    for (let j = 0; j <= SEG; j += 1) {
      const t = j / SEG; const g = ground(dir); const here = Math.min(thick(dir), cap ? 0.09 : 9); const stand = clamp(0.12 + 1.25 * Math.sin(Math.min(1, t * 1.25 + 0.08) * Math.PI * 0.55), 0, 1.06) * (1 - 0.14 * t);
      const h = here * layer * stand + 0.012; const f = comb(dir, g); const n = dir; const b = norm(cross(n, f)); const f2 = norm(add(f, b, turn));
      p = add(g, n, h * (1 + (facts.up || 0) * t)); p = add(p, b, Math.sin(phase + t * (6 + curly * 8)) * wob * t); p = add(p, n, Math.cos(phase + t * (6 + curly * 8)) * wob * 0.6 * t);
      { const low = 0.02 - 0.75 * step(-1.15, -1.5, g[2]); if (!hang && Math.abs(p[0]) > 0.8 && p[1] < low && root[1] > low && g[2] < -0.62) { p[1] = low + (p[1] - low) * 0.12; } }
      if (hang > 0.05) { drop = hang * t * t * 0.8; const sx = Math.sign(p[0]) * step(0.1, 0.6, Math.abs(p[0])); p = add(p, [sx * (0.34 + 0.12 * Math.sin(phase * 3)) * t * hang, -drop, 0.3 * Math.abs(sx) * t]); p[2] = Math.min(p[2], -0.8); }
      const w = wide * (0.55 + 0.6 * Math.sin(Math.min(1, t + 0.18) * Math.PI)) + 0.004; const bb = norm(cross(n, f2)); const roll = 0.35 * (rnd() - 0.5);
      const seen = dir[2] > -0.25 ? facts.colour(p) : null; const glow = facts.light && dir[2] > -0.25 ? facts.light(p) ** 0.8 : 1; const mixed = (seen || own.map((v) => v * glow)).map((v, i) => (v * 0.72 + own[i] * 0.28) * tone * (0.62 + 0.46 * Math.min(1, t * 1.6 + layer * 0.35)));
      { const top = Math.max(...mixed); if (top > 235) for (let i = 0; i < 3; i += 1) mixed[i] *= 235 / top; }
      const nn = norm(add(add(n, f2, 0.32 * (t - 0.35)), bb, roll));
      for (const side of [-1, 1]) { const e = add(add(p, bb, side * w), n, -Math.abs(side) * 0.004); pos.push(...e); nor.push(...norm(add(nn, bb, side * 0.45))); uv.push((lane + (side + 1) / 2) / 4, 1 - t); col.push(...lay(mixed)); }
      if (j < SEG) { const o = from + j * 2; idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3); }
      const r = Math.hypot(g[0] - C[0], g[1] - C[1], g[2] - C[2]) + h; dir = norm(add(dir, f2, long / SEG / r));
    }
  }
  // a solid layer under the ribbons, so no scalp shows between them; it dives under the skin at the hairline
  const U = { pos: [], nor: [], uv: [], col: [], idx: [] }; const W = 72; const H = 40;
  for (let b = 0; b <= H; b += 1) for (let a = 0; a <= W; a += 1) {
    const e = -0.75 + (b / H) * (Math.PI / 2 + 0.75); const an = (a / W) * Math.PI * 2; const dir = [Math.sin(an) * Math.cos(e), Math.sin(e), Math.cos(an) * Math.cos(e)]; const g = ground(dir);
    let c = 0; for (const [x, y] of [[0, 0], [0.09, 0], [-0.09, 0], [0, 0.09], [0, -0.09]]) { const q = ground([Math.sin(an + x) * Math.cos(e + y), Math.sin(e + y), Math.cos(an + x) * Math.cos(e + y)]); c += skin.scalp(...onMap(q)) / 5; }
    const k = (front && !still && g[1] < 0.2 && g[2] > -1.1 ? 0 : 1) * step(0.72, 1, c) * (front ? 1 - (still ? step(0.1, 0.35, dot(dir, front)) : step(0.34, 0.55, dot(dir, front))) : 1); let h = thick(dir) * 0.66 * k - 0.05 * (1 - k); let p = add(g, dir, h); if (shown && dir[1] > -0.1) for (let z = 0; z < 6 && h > -0.05 && !shown(p); z += 1) { h -= 0.05; p = add(g, dir, h); } const seen = dir[2] > -0.25 ? facts.colour(p) : null; const m = (seen || own).map((v, i) => Math.min(v * 0.4 + own[i] * 0.6, own[i] * 1.15) * 0.8 * pale);
    U.k = U.k || []; U.k.push(k); U.pos.push(...p); U.nor.push(...dir); U.uv.push((a / W) * 6, b / H * 2); U.col.push(...lay(m));
    if (a < W && b < H) { const o = b * (W + 1) + a; U.sq = U.sq || []; U.sq.push(o, o + 1, o + W + 1, o + 1, o + W + 2, o + W + 1); }
  }
  for (let i = 0; i < U.sq.length; i += 3) if (Math.max(U.k[U.sq[i]], U.k[U.sq[i + 1]], U.k[U.sq[i + 2]]) > 0.02) U.idx.push(U.sq[i], U.sq[i + 1], U.sq[i + 2]);
  return { pos, nor, uv, col, idx, under: U };
}

/** Eyebrows, and a beard where he has one: short hairs standing on the skin itself. */
export function growBeard(head, skin, hairHex, { seed = 3, brows = true, real: his = null } = {}) {
  const pl = plan(); const rnd = dice(seed * 311 + 7); const pos = []; const nor = []; const uv = []; const col = []; const idx = []; const own = rgb(hairHex); const N = skin.normals; const A = head.at; const real = (v) => (v >= A.length ? pl.twin[v - A.length] : v);
  let hairs = 0;
  for (let i = 0; i < pl.two.tris.length + pl.cols * 12 * 6 && hairs < 15000; i += 3) {
    const v = [pl.idx[i], pl.idx[i + 1], pl.idx[i + 2]]; const [a, b, c] = v.map((q) => A[real(q)]); if (Math.max(a[1], b[1], c[1]) > 0.75) continue;
    const m = [0, 1].map((k) => (pl.uv[v[0]][k] + pl.uv[v[1]][k] + pl.uv[v[2]][k]) / 3); if (skin.lips(m[0], m[1]) > 0.4) continue; const isBrow = brows ? skin.brow(m[0], m[1]) : 0; const isBeard = skin.beard(m[0], m[1]); const d = Math.max(isBrow * (c[1] > -0.1 ? 1 : 0), isBeard); if (d < 0.12) continue;
    const area = Math.hypot(...cross(add(b, a, -1), add(c, a, -1))) / 2; let want = area * (isBrow > isBeard ? 3800 : his ? 1100 : 3300) * d + rnd() - 0.5;
    for (; want > 0.5; want -= 1) {
      let r1 = rnd(); let r2 = rnd(); if (r1 + r2 > 1) { r1 = 1 - r1; r2 = 1 - r2; } const mixp = (f) => [0, 1, 2].map((k) => f(v[0], k) * (1 - r1 - r2) + f(v[1], k) * r1 + f(v[2], k) * r2);
      const p = mixp((q, k) => A[real(q)][k]); const n = norm(mixp((q, k) => N[real(q) * 3 + k])); const tu = mixp((q, k) => (k < 2 ? pl.uv[q][k] : 0)); if (his && dot(n, his) < 0.35) continue; const here = Math.max(brows ? skin.brow(tu[0], tu[1]) * (p[1] > -0.1 ? 1 : 0) : 0, skin.beard(tu[0], tu[1])); if (here < rnd() * 0.6 + 0.1) continue;
      const brow = p[1] > -0.1; const sx = Math.sign(p[0]) || 1; let f = brow ? [sx, 0.35 - 0.55 * step(0.2, 0.85, Math.abs(p[0])) + (rnd() - 0.5) * 0.4, 0] : p[1] > -1.12 && Math.abs(p[0]) < 0.6 ? [sx * 1.1 * Math.min(1, Math.abs(p[0]) * 4) + (rnd() - 0.5) * 0.4, -0.75, 0.1] : [sx * 0.2 * Math.min(1, Math.abs(p[0]) * 3) + (rnd() - 0.5) * 0.7, -1, 0.15]; f = norm(add(f, n, -dot(f, n)));
      const long = brow ? (0.045 + rnd() * 0.05) * (0.6 + 0.5 * here) : (0.02 + 0.05 * here * here) * (0.7 + rnd() * 0.6); const out = brow ? 0.1 : 0.42; const w = brow ? 0.0032 : 0.0042; const side = norm(cross(n, f));
      const seen = skin.colour(tu[0], tu[1]); const tone = 0.72 + rnd() * 0.5; const cc = seen.map((q, k) => (clamp((brow ? q * 0.4 + own[k] * 0.5 : his ? q * 1.12 : q * 0.8 + own[k] * 0.2) * tone, 0, 255) / 255) ** 2.2);
      const o = pos.length / 3; const mid = add(add(p, f, long * 0.5), n, long * out * 0.7 + 0.003); const tip = add(add(p, f, long), n, long * out);
      [[p, w], [mid, w * 0.8], [tip, w * 0.15]].forEach(([q, ww], j) => [-1, 1].forEach((g) => { pos.push(...add(q, side, g * ww)); nor.push(...norm(add(n, f, 0.3 * j))); uv.push(0.5, 0.5); col.push(...cc); }));
      idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3, o + 2, o + 4, o + 3, o + 3, o + 4, o + 5); hairs += 1;
    }
  }
  return { pos, nor, uv, col, idx };
}

/** The skin's own distance from the middle of the head in any direction, off a small table. */
export function surface(head) {
  if (head.table) return head.table;
  const W = 96; const H = 48; const T = new Float32Array(W * H); const pl = plan();
  for (let i = 0; i < pl.two.count + pl.cols * 30; i += 1) { const p = head.at[i]; const d = [p[0] - C[0], p[1] - C[1], p[2] - C[2]]; const r = Math.hypot(...d); const a = Math.floor((Math.atan2(d[0], d[2]) / (Math.PI * 2) + 0.5) * W) % W; const b = clamp(Math.floor((d[1] / r + 1) * 0.5 * H), 0, H - 1); T[b * W + a] = Math.max(T[b * W + a], r); }
  for (let b = 0; b < H; b += 1) for (let a = 0; a < W; a += 1) if (!T[b * W + a]) { const y = ((b + 0.5) / H) * 2 - 1; const an = ((a + 0.5) / W - 0.5) * Math.PI * 2; const q = Math.sqrt(1 - y * y); const p = skullAt([Math.sin(an) * q, y, Math.cos(an) * q], head.skull); T[b * W + a] = Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]); }
  const at = (a, b) => T[clamp(b, 0, H - 1) * W + ((a % W) + W) % W];
  head.table = (dir) => { const fa = (Math.atan2(dir[0], dir[2]) / (Math.PI * 2) + 0.5) * W - 0.5; const fb = (dir[1] + 1) * 0.5 * H - 0.5; const a = Math.floor(fa); const b = Math.floor(fb); const x = fa - a; const y = fb - b; const r = (at(a, b) * (1 - x) + at(a + 1, b) * x) * (1 - y) + (at(a, b + 1) * (1 - x) + at(a + 1, b + 1) * x) * y; return [C[0] + dir[0] * r, C[1] + dir[1] * r, C[2] + dir[2] * r]; };
  return head.table;
}
export { scalpPlace };
