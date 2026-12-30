import { sheet } from "./sheet";
import { onMap } from "./sculpt";
import { rgb, step } from "./skin";
import { surface, thickness } from "./hair";
import { bareHair } from "./studioLight";
import { skinSpots } from "./photoSkin";

/* His real hair. The hair in the headshot is laid over the shape of his head: every bit of the picture that is
   hair goes back to the spot it came from, so the cut, the curls, the hairline and the outline are his own.
   Behind, where no photo sees, the grown ribbons carry on. Unit: pupil to pupil. */

const C = [0, 0.32, -1.3]; const STEP = 4;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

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

/** { pos, nor, uv, idx, picture } or null when the photo shows no hair. */
/** A haircut from the library, coloured for this man, as if it were cut out of a photo of him. */
export function wear(wig, hairHex, P) {
  const { z: Z, cols, picture } = wig.atlas; const own = rgb(hairHex); const wide = (Math.abs(P[127][0]) + Math.abs(P[356][0])) / 2; const sx = clamp(wide / wig.wide, 0.9, 1.12) * (wig.flip ? -1 : 1); const pale = step(70, 170, own[1]);
  const cv = sheet(Z, Z, (x) => { x.drawImage(picture, (wig.at % cols) * Z, Math.floor(wig.at / cols) * Z, Z, Z, 0, 0, Z, Z); }); const x = cv.getContext("2d", { willReadFrequently: true }); const im = x.getImageData(0, 0, Z, Z); const d = im.data; const alpha = new Float32Array(Z * Z); const ink = [0, 1, 2].map(() => new Float32Array(Z * Z));
  for (let i = 0; i < Z * Z; i += 1) { alpha[i] = d[i * 4 + 3] / 255; const g = d[i * 4] / 90; const k = g > 1 ? 1 + (g - 1) * (1.15 - 0.6 * pale) : g ** (1.1 - 0.3 * pale); for (let q = 0; q < 3; q += 1) { ink[q][i] = clamp(own[q] * k + [13, 10, 8][q] * (1 - pale) + Math.max(0, g - 1) * [62, 53, 46][q] * (1 - pale), 0, 250); d[i * 4 + q] = ink[q][i]; } d[i * 4 + 3] = 255; }
  x.putImageData(im, 0, 0);
  const toPhoto = (q) => [(q[0] / sx + 2) / 4, (2.6 - q[1]) / 4]; const cover = (px, py) => { const [u, v] = toPhoto([px, py]); const a = Math.round(u * Z); const b = Math.round(v * Z); return a < 0 || b < 0 || a >= Z || b >= Z ? 0 : alpha[b * Z + a]; };
  return { photo: cv, alpha, ink, cover, view: { toPhoto, fromPhoto: (u, v, w) => [(u * 4 - 2) * sx, 2.6 - v * 4, w], towards: [0, 0, 1], unit: 0.25 }, facts: { off: wig.flip ? wig.off.slice().reverse() : wig.off, long: wig.long, curl: wig.curl, calm: wig.calm, reach: wig.flip ? wig.reach.slice().reverse() : wig.reach, grain: () => null, colour: (p) => { const [u, v] = toPhoto(p); const a = Math.round(u * Z); const b = Math.round(v * Z); if (a < 0 || b < 0 || a >= Z || b >= Z || alpha[b * Z + a] < 0.7) return null; return ink.map((c) => c[b * Z + a]); } } };
}

export function photoHair(face, view, head, skin, facts, { cap = false, still = false } = {}) {
  const N = face.photo.width; const im = face.photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N); const d = im.data;
  const ground = surface(head); const thick = thickness(facts); const G = Math.floor(N / STEP) + 1; const [tx, ty, tz] = view.towards;
  // where on his head does each spot of the picture lie?
  const at = new Array(G * G); const on = new Float32Array(G * G); const facing = new Float32Array(G * G); const deep = new Float32Array(G * G);
  for (let b = 0; b < G; b += 1) for (let a = 0; a < G; a += 1) {
    const k = b * G + a; const o = view.fromPhoto((a * STEP) / N, (b * STEP) / N, 0); const e = [o[0] - C[0], o[1] - C[1], o[2] - C[2]]; const m = -(e[0] * tx + e[1] * ty + e[2] * tz);
    const base = [o[0] + tx * m, o[1] + ty * m, o[2] + tz * m];          // the spot on this line of sight nearest the middle of the head
    const miss = Math.hypot(base[0] - C[0], base[1] - C[1], base[2] - C[2]); if (miss > 3.3) { at[k] = null; continue; }
    const over = (z) => { const p = [base[0] + tx * z, base[1] + ty * z, base[2] + tz * z]; const v = [p[0] - C[0], p[1] - C[1], p[2] - C[2]]; const l = Math.hypot(...v) || 1; const dir = v.map((q) => q / l); const g = ground(dir); const gl = Math.hypot(g[0] - C[0], g[1] - C[1], g[2] - C[2]); const s = skin.scalp(...onMap(g)); return { p, dir, s, gap: l - gl - (0.014 + (Math.max(0.03, thick(dir)) - 0.014) * step(0.25, 1, s)) }; };
    let near = null; let was = null; let hit = null;
    for (let z = 2.6; z > -0.7; z -= 0.12) { const q = over(z); q.z = z; if (!near || q.gap < near.gap) near = q; if (q.gap <= 0) { let hi = was ? was.z : z; let lo = z; for (let i = 0; i < 6; i += 1) { const h = over((hi + lo) / 2); if (h.gap <= 0) { lo = (hi + lo) / 2; hit = h; } else hi = (hi + lo) / 2; } hit = hit || q; break; } was = q; }
    const q = hit || near; at[k] = q.p; on[k] = q.s; deep[k] = hit ? 0 : q.gap; facing[k] = q.dir[0] * tx + q.dir[1] * ty + q.dir[2] * tz;
    if (q.p[1] < -0.5) on[k] = Math.min(on[k], 0.5);                     // beside the jaw only colour can tell hair from neck
  }
  const worn = face.worn || null;
  // hair or skin, spot by spot: sure above his hairline, by colour where they meet
  const hair = face.ink ? face.ink.hair : rgb(face.hair); const his = face.ink ? face.ink.skin : rgb(face.skin); const far = hair.reduce((t, c, k) => t + (c - his[k]) ** 2, 0) || 1; const clear = step(30, 70, Math.sqrt(far));
  const turnAway = new Float32Array(N * N); const low = new Float32Array(N * N); const col = new Float32Array(N * N); const out = new Float32Array(N * N);
  for (let y = 0; y < N; y += 1) for (let x = 0; x < N; x += 1) {
    const i = y * N + x; const fa = x / STEP; const fb = y / STEP; const a = Math.min(G - 2, Math.floor(fa)); const b = Math.min(G - 2, Math.floor(fb)); const u = fa - a; const v = fb - b; const k = b * G + a;
    turnAway[i] = (facing[k] * (1 - u) + facing[k + 1] * u) * (1 - v) + (facing[k + G] * (1 - u) + facing[k + G + 1] * u) * v; low[i] = (on[k] * (1 - u) + on[k + 1] * u) * (1 - v) + (on[k + G] * (1 - u) + on[k + G + 1] * u) * v; const j = i * 4;
    let t = 0; for (let q = 0; q < 3; q += 1) t += (his[q] + hair[q] - 2 * d[j + q]) * (his[q] - hair[q]); col[i] = clamp(0.5 + t / (2 * far), 0, 1); out[i] = d[j + 3] / 255;
  }
  const wide = soften(low, N, 4); const calm = soften(col, N, 1); const flesh = worn ? null : soften(skinSpots(face), N, 3); const mask = new Float32Array(N * N); let count = 0;
  for (let i = 0; i < N * N; i += 1) { const p = Math.floor(Math.floor(i / N) / STEP) * G + Math.floor((i % N) / STEP); const y = at[p] ? at[p][1] : -9; const x = at[p] ? Math.abs(at[p][0]) : 9;
    let m = 0; if (worn) m = worn.alpha[i]; else { m = Math.max(step(0.72, 0.97, wide[i]), step(0.36, 0.64, calm[i]) * step(0.03, 0.3, wide[i]) * clear + low[i] * (1 - clear));
    if (y < 0.45) m *= Math.max(step(0.3, 0.45, y), step(0.8, 0.95, x));          // brows are not hair
    if (y < 0) { const strict = step(0.62, 0.86, calm[i]) * clear * step(0.98, 1.08, x); const w = step(-0.05, -0.35, y); m = m * (1 - w) + strict * w * (facts.long > 0.12 ? step(-1.85, -1.6, y) : step(-1.3, -1.0, y)); }
    m *= 1 - step(0.6, 0.9, flesh[i]) * Math.max(clear * step(1.05, 0.9, y), step(0.9, 1, x) * step(0.4, 0.25, y)); }
    if (!still) m *= step(0.2, 0.42, turnAway[i]) * step(0.22, 0.42, y);   // seen from the side, grown hair takes over from the photo
    mask[i] = m; count += m > 0.5 ? 1 : 0; }
  if (count < 300) return null; const settled = !!worn;
  if (!settled) { // only hair that hangs together with the rest: no loose blobs beside the neck
    const seen = new Uint8Array(N * N); const line = []; for (let x = 0; x < N; x += 1) for (let y = 0; y < N; y += 1) { const i = y * N + x; if (mask[i] > 0.4 && out[i] > 0.4) { if (wide[i] > 0.8) { seen[i] = 1; line.push(i); } } }
    while (line.length) { const i = line.pop(); for (const j of [i - 1, i + 1, i - N, i + N, i - 2, i + 2, i - 2 * N, i + 2 * N]) if (j >= 0 && j < N * N && !seen[j] && mask[j] > 0.3) { seen[j] = 1; line.push(j); } }
    const by = soften(Float32Array.from(seen), N, 2); for (let i = 0; i < N * N; i += 1) if (!seen[i]) mask[i] *= step(0.1, 0.3, by[i]);
  }
  const fine = worn ? mask : soften(mask, N, 1);
  // colours run out past the edge of the cut-out, so no halo of the old background shows
  const ink = worn ? worn.ink : [0, 1, 2].map((q) => { const c = new Float32Array(N * N); const w = new Float32Array(N * N); for (let i = 0; i < N * N; i += 1) { w[i] = out[i] > 0.97 ? 1 : 0; c[i] = d[i * 4 + q] * w[i]; } const cb = soften(c, N, 3); const wb = soften(w, N, 3); return c.map((v, i) => (w[i] > 0.6 ? d[i * 4 + q] : wb[i] > 0.02 ? cb[i] / wb[i] : hair[q])); });
  const picture = sheet(N, N, (x) => { const o = x.createImageData(N, N); const IN = [0, 0, 0]; const OUT = [0, 0, 0]; for (let i = 0; i < N * N; i += 1) { for (let q = 0; q < 3; q += 1) IN[q] = ink[q][i]; bareHair(IN, OUT); for (let q = 0; q < 3; q += 1) o.data[i * 4 + q] = OUT[q]; o.data[i * 4 + 3] = 255 * clamp(fine[i], 0, 1) * out[i]; } x.putImageData(o, 0, 0); });
  // the sheet itself
  const pos = []; const nor = []; const uv = []; const idx = []; const id = new Int32Array(G * G).fill(-1); const some = (a, b) => { const x = Math.min(N - 1, a * STEP); const y = Math.min(N - 1, b * STEP); let m = 0; for (let v = -STEP; v <= STEP; v += 2) for (let u = -STEP; u <= STEP; u += 2) { const i = clamp(y + v, 0, N - 1) * N + clamp(x + u, 0, N - 1); m = Math.max(m, fine[i] * out[i]); } return m; };
  for (let b = 0; b < G; b += 1) for (let a = 0; a < G; a += 1) { const k = b * G + a; const p = at[k]; if (!p || some(a, b) < 0.03 || (cap && p[1] > 0.12 - 0.35 * step(0.4, -0.4, p[2]))) continue; id[k] = pos.length / 3; pos.push(...p); const v = [p[0] - C[0], p[1] - C[1], p[2] - C[2]]; const l = Math.hypot(...v) || 1; { const w = [v[0] / l + tx * 0.9, v[1] / l + ty * 0.9, v[2] / l + tz * 0.9]; const q = Math.hypot(...w) || 1; nor.push(w[0] / q, w[1] / q, w[2] / q); } uv.push((a * STEP) / N, 1 - (b * STEP) / N); }
  for (let b = 0; b < G - 1; b += 1) for (let a = 0; a < G - 1; a += 1) { const k = b * G + a; const [p, q, r, s] = [id[k], id[k + 1], id[k + G], id[k + G + 1]]; const long = (u, v) => Math.abs(pos[u * 3 + 2] - pos[v * 3 + 2]) > (still ? 1.6 : 0.9); if (p >= 0 && q >= 0 && r >= 0 && !long(p, q) && !long(p, r)) idx.push(p, r, q); if (q >= 0 && r >= 0 && s >= 0 && !long(q, r) && !long(q, s)) idx.push(q, r, s); }
  return { pos, nor, uv, idx, picture, ink, mask: fine, out };
}
