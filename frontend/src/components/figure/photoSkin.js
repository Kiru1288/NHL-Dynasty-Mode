import { sheet } from "./sheet";
import { GLOSS, lit, unfilm, toScreen } from "./studioLight";
import { rgb, step } from "./skin";

/* What the photo shows of him outside the face itself: his eyes, his ears and his neck. */
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const pixels = (face) => { if (!face.dots) { const N = face.photo.width; face.dots = face.photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data; } return face.dots; };

function soften(src, N, r) {
  let a = src; const n = 2 * r + 1;
  for (let k = 0; k < 2; k += 1) {
    const b = new Float32Array(N * N); const c = new Float32Array(N * N);
    for (let y = 0; y < N; y += 1) { let t = 0; const o = y * N; for (let x = -r; x <= r; x += 1) t += a[o + clamp(x, 0, N - 1)]; for (let x = 0; x < N; x += 1) { b[o + x] = t / n; t += a[o + Math.min(N - 1, x + r + 1)] - a[o + Math.max(0, x - r)]; } }
    const t = new Float64Array(N); for (let y = -r; y <= r; y += 1) { const o = clamp(y, 0, N - 1) * N; for (let x = 0; x < N; x += 1) t[x] += b[o + x]; }
    for (let y = 0; y < N; y += 1) { const o = y * N; const p = Math.min(N - 1, y + r + 1) * N; const q = Math.max(0, y - r) * N; for (let x = 0; x < N; x += 1) { c[o + x] = t[x] / n; t[x] += b[p + x] - b[q + x]; } }
    a = c;
  }
  return a;
}

/** How much a spot of the picture is his bare skin (not hair, shirt or background). */
export function skinSpots(face) {
  if (face.spots) return face.spots;
  const N = face.photo.width; const d = pixels(face); const his = face.ink ? face.ink.skin : rgb(face.skin); const hair = face.ink ? face.ink.hair : rgb(face.hair);
  const tone = (r, g, b) => { const t = r + g + b + 12; return [r / t, g / t, b / t]; }; const T = tone(...his); const dark = his[0] + his[1] + his[2]; const hairDark = hair[0] + hair[1] + hair[2]; const w = new Float32Array(N * N);
  for (let i = 0; i < N * N; i += 1) {
    const j = i * 4; if (d[j + 3] < 245) continue; const [r, g, b] = [d[j], d[j + 1], d[j + 2]]; const t = tone(r, g, b); const off = Math.hypot((t[0] - T[0]) * (t[0] > T[0] ? 0.55 : 1.2), t[1] - T[1], (t[2] - T[2]) * (t[2] < T[2] ? 0.6 : 1.2)); const l = (r + g + b) / dark;
    const low = clamp(hairDark / dark + 0.14, 0.3, 0.55); w[i] = step(0.1, 0.05, off) * step(low - 0.08, low + 0.08, l) * step(1.6, 1.35, l) * (r > g ? 1 : 0);
  }
  // for the neck: dark at the sides, but still skin and not his hair or his shirt
  const loose = new Float32Array(N * N); const like = (r, g, b, c) => Math.hypot(r - c[0], g - c[1], b - c[2]);
  for (let i = 0; i < N * N; i += 1) { const j = i * 4; if (d[j + 3] < 200) continue; const [r, g, b] = [d[j], d[j + 1], d[j + 2]]; const t = tone(r, g, b); const off = Math.hypot(t[0] - T[0], t[1] - T[1], t[2] - T[2]); const l = (r + g + b) / dark; if (r > g && g >= b * 0.92 && off < 0.17 && l > 0.24 && l < 1.6 && like(r, g, b, hair) > 0.55 * like(r, g, b, his)) loose[i] = 1; }
  face.loose = loose;
  const s = soften(w, N, 1); face.spots = s; return s;
}

/** His skin as a picture that never ends: known colours run out over hair, shirt and background. */
export function skinPicture(face) {
  const N = face.photo.width; const d = pixels(face); const w = skinSpots(face); const M = N * N; const own = w.map((v) => step(0.75, 0.97, v)); { const p = face.mesh.points; const u = Math.hypot(p[468][0] - p[473][0], p[468][1] - p[473][1]) * N; const [cx, cy] = [p[152][0] * N, p[152][1] * N]; for (let y = Math.max(0, Math.round(cy - 0.7 * u)); y < Math.min(N, cy + 0.55 * u); y += 1) for (let x = Math.max(0, Math.round(cx - 1.1 * u)); x < Math.min(N, cx + 1.1 * u); x += 1) { const i = y * N + x; const j = i * 4; const under = step(0.55, 0.35, (y - cy) / u) * (d[j + 3] > 245 && d[j] > d[j + 2] ? 1 : 0); own[i] = Math.max(own[i], face.loose[i] * 0.9, Math.abs(x - cx) < 0.95 * u ? under : 0); } } /* beard and shade under the chin are his too */ const his = face.ink ? face.ink.skin : rgb(face.skin); const out = [0, 1, 2].map((k) => new Float32Array(M).fill(his[k] * 0.85));
  for (const r of [30, 12, 5, 2]) { const c = soften(own, N, r); for (let k = 0; k < 3; k += 1) { const q = new Float32Array(M); for (let i = 0; i < M; i += 1) q[i] = d[i * 4 + k] * own[i]; const b = soften(q, N, r); for (let i = 0; i < M; i += 1) { const a = step(0.02, 0.3, c[i]); if (a > 0) out[k][i] += (b[i] / c[i] - out[k][i]) * a; } } }
  const IN = [0, 0, 0]; const OUT = [0, 0, 0];
  return sheet(N, N, (x) => { const o = x.createImageData(N, N); for (let i = 0; i < M; i += 1) { const j = i * 4; for (let k = 0; k < 3; k += 1) IN[k] = out[k][i] + (d[j + k] - out[k][i]) * own[i]; const v = unfilm(IN, OUT); for (let k = 0; k < 3; k += 1) o.data[j + k] = toScreen(Math.max(0.002, v[k] - GLOSS) * 0.55); o.data[j + 3] = 255; } x.putImageData(o, 0, 0); });
}
/** The photo itself with the light taken out: for his teeth. */
export const wholePhoto = (face) => { const N = face.photo.width; const d = pixels(face); return sheet(N, N, (x) => { const o = x.createImageData(N, N); for (let i = 0; i < N * N; i += 1) { const j = i * 4; const v = unfilm([d[j], d[j + 1], d[j + 2]]); for (let k = 0; k < 3; k += 1) o.data[j + k] = toScreen(Math.max(0, v[k] - 0.03) * 0.55); o.data[j + 3] = 255; } x.putImageData(o, 0, 0); }); };

/** Where the man ends and the background starts. */
export const outline = (face) => { const N = face.photo.width; const d = pixels(face); return sheet(N, N, (x) => { const s = soften(skinSpots(face), N, 2); const o = x.createImageData(N, N); for (let i = 0; i < N * N; i += 1) { const j = i * 4; o.data[j] = o.data[j + 1] = o.data[j + 2] = d[j + 3] * step(0.1, 0.3, s[i]); o.data[j + 3] = 255; } x.putImageData(o, 0, 0); }); };
/** The other half of it: how much light each point of a shape gets, so photo and room light don't add up twice. */
export const unlit = (x, y, z) => lit(x, y, z).map((v) => 1 / v / 0.55);

/** Where his ears are in the photo: for each side { top, low, out } in head units, or null when hair hides them. */
export function findEars(face, view, P) {
  const N = face.photo.width; const w = skinSpots(face); const p = face.mesh.points; const u = view.unit; const s = u;
  return [234, 454].map((id, h) => {
    const side = h ? 1 : -1; const eye = p[h ? 473 : 468]; const rim = [p[h ? 454 : 234], p[h ? 323 : 93], p[h ? 361 : 132], p[h ? 356 : 127]];
    const edge = (y) => { const l = rim.slice().sort((a, b) => a[1] - b[1]); if (y <= l[0][1]) return l[0][0]; for (let i = 1; i < l.length; i += 1) if (y <= l[i][1]) { const t = (y - l[i - 1][1]) / (l[i][1] - l[i - 1][1] || 1); return l[i - 1][0] + (l[i][0] - l[i - 1][0]) * t; } return l[l.length - 1][0]; };
    const rows = [];
    for (let y = Math.round((eye[1] - 0.5 * u) * N); y < (eye[1] + 1.15 * u) * N; y += 1) { let x = Math.round((edge(y / N) + side * 0.03 * u) * N); let n = 0; let gap = 0; while (x > 1 && x < N - 2 && gap < 3 && n < u * N * 0.6) { if (w[y * N + x] > 0.5) { n += 1 + gap; gap = 0; } else gap += 1; x += side; } rows.push([y, n / N / u]); }
    let best = null; let run = null; rows.forEach(([y, n]) => { if (n > 0.055) { if (!run) run = { a: y, b: y, most: 0, n: 0 }; run.b = y; run.n += 1; run.most = Math.max(run.most, n); if (!best || run.n > best.n) best = run; } else if (run && y - run.b > 3) run = null; });
    if (!best || best.n / N / u < 0.2) return null;
    const q = P[id]; const deep = (() => { const a = [q[0], q[1], q[2] - 0.2]; const m = view.toPhoto(a); const f = view.fromPhoto(m[0], m[1], 0); const t = view.towards; return ((a[0] - f[0]) * t[0] + (a[1] - f[1]) * t[1] + (a[2] - f[2]) * t[2]) * s; })();
    const at = (y) => view.fromPhoto(edge(y / N) + side * best.most * u * 0.6, y / N, deep);
    return { top: at(best.a)[1], low: at(best.b)[1], out: best.most + 0.03, edge: at((best.a + best.b) / 2)[0] - side * best.most * 0.6, mid: at((best.a + best.b) / 2) };
  });
}

/** One eye as the photo shows it, on the eyeball's own map. behind = the painted eye for what the lids hide. */
export function eyeFromPhoto(face, view, e, turn, all, behind, tilt) {
  const lids = all.filter((_, i) => i % 2 === 0);
  const S = 256; const N = face.photo.width; const d = pixels(face); const A = behind.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, behind.width, behind.height).data; const B = behind.width / S; const [cx, sx, cy, sy] = [Math.cos(turn[0]), Math.sin(turn[0]), Math.cos(turn[1]), Math.sin(turn[1])];
  const get = (px, py, k) => { const x0 = clamp(Math.floor(px), 0, N - 2); const y0 = clamp(Math.floor(py), 0, N - 2); const a = clamp(px - x0, 0, 1); const b = clamp(py - y0, 0, 1); const i = (y0 * N + x0) * 4; const j = i + N * 4; return (d[i + k] * (1 - a) + d[i + 4 + k] * a) * (1 - b) + (d[j + k] * (1 - a) + d[j + 4 + k] * a) * b; };
  const box = [Math.min(...lids.map((q) => q[0])), Math.max(...lids.map((q) => q[0])), Math.min(...lids.map((q) => q[1])), Math.max(...lids.map((q) => q[1]))]; const rim = 0.024 * view.unit;
  const inside = (x, y) => { if (x < box[0] - rim || x > box[1] + rim || y < box[2] - rim || y > box[3] + rim) return -9; let near = 9; let c = false; for (let i = 0, j = lids.length - 1; i < lids.length; j = i, i += 1) { const [x1, y1] = lids[i]; const [x2, y2] = lids[j]; if (y1 > y !== y2 > y && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) c = !c; const t = clamp(((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2 || 1), 0, 1); near = Math.min(near, Math.hypot(x - x1 - (x2 - x1) * t, y - y1 - (y2 - y1) * t)); } return c ? near : -near; };
  return sheet(S, S, (x) => { const o = x.createImageData(S, S); for (let j = 0; j < S; j += 1) for (let i = 0; i < S; i += 1) {
    const q = (j * S + i) * 4; const u = (i + 0.5) / S - 0.5; const v = 0.5 - (j + 0.5) / S; const r = Math.hypot(u, v) || 1e-6; const a = r * Math.PI; const g = ((Math.floor(j * B)) * behind.width + Math.floor(i * B)) * 4; let c = [A[g], A[g + 1], A[g + 2]];
    if (a < 1.25) {
      let n = [(u / r) * Math.sin(a), (v / r) * Math.sin(a), Math.cos(a)]; n = [n[0] * cy + n[2] * sy, n[1], -n[0] * sy + n[2] * cy]; n = [n[0], n[1] * cx - n[2] * sx, n[1] * sx + n[2] * cx];
      const p = view.toPhoto([e.c[0] + n[0] * e.r, e.c[1] + n[1] * e.r, e.c[2] + n[2] * e.r]); const k = step(-0.022, 0.012, inside(p[0], p[1]) / view.unit);
      if (k > 0) { const w = tilt(n); const l = lit(0.25 * w[0], 0.25 * w[1], 0.97); const f = unfilm([0, 1, 2].map((z) => get(p[0] * N - 0.5, p[1] * N - 0.5, z))).map((z, m) => toScreen(Math.max(0, z - 0.042) / l[m])); c = c.map((z, m) => z + (f[m] - z) * k); }
    }
    for (let k = 0; k < 3; k += 1) o.data[q + k] = c[k]; o.data[q + 3] = 255; } x.putImageData(o, 0, 0); });
}
