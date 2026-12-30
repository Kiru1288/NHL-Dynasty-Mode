import { sheet } from "./sheet";

/* Men who were never photographed. How real players' faces and skin differ was measured over 846 headshots
   (public/face/people.bin and skins.png hold only the averages and the ways they vary, never one man's face).
   Each made-up man is a new point in that space, picked by his own id, so he is the same man on every screen,
   and age is one of the measured directions, so he grows older as his career goes on. */

const HOME = `${process.env.PUBLIC_URL || ""}/face`;
const S = 512; const Q = 256; const HW = 32; const HH = 20;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dice = (s) => () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
export function hashOf(text) { let h = 2166136261; const t = String(text); for (let i = 0; i < t.length; i += 1) { h ^= t.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
const hex = (c) => `#${c.map((v) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, "0")).join("")}`;
const lum = (c) => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];

const REGION = { SWE: 1, FIN: 1, NOR: 1, DEN: 1, DNK: 1, RUS: 2, BLR: 2, UKR: 2, KAZ: 2, LAT: 2, LVA: 2, CZE: 3, SVK: 3, SVN: 3, GER: 3, DEU: 3, SUI: 3, CHE: 3, AUT: 3, FRA: 3 };
const EAST_ASIA = new Set(["CHI", "CHN", "JAP", "JPN", "KOR", "SOU", "PHI", "PHL", "TWN"]); const SOUTH_ASIA = new Set(["IND", "PAK", "SRI"]);
const LONG = { SWEDEN: 1, FINLAND: 1, NORWAY: 1, DENMARK: 1, RUSSIA: 2, BELARUS: 2, UKRAINE: 2, LATVIA: 2, KAZAKHSTAN: 2, CZECHIA: 3, "CZECH REPUBLIC": 3, SLOVAKIA: 3, SLOVENIA: 3, GERMANY: 3, SWITZERLAND: 3, AUSTRIA: 3, FRANCE: 3 };
export const regionOf = (nat) => { const n = String(nat || "").trim().toUpperCase(); return LONG[n] ?? REGION[n.slice(0, 3)] ?? 0; };

/* Cuts in people.bin worn thin by age, and the ones only a young man wears. */
const THIN = new Set([2, 9, 17, 20, 23, 25, 28, 31, 33, 34, 39, 40, 43, 53, 58]);
const NEVER = new Set([2]);

let ready = null; let data = null;
async function read() {
  const [a, b, wm, wp, pp] = await Promise.all([fetch(`${HOME}/people.bin`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error("no faces")))), fetch(`${HOME}/skins.png`).then((r) => (r.ok ? r.blob() : Promise.reject(new Error("no skins")))).then((x) => createImageBitmap(x)), fetch(`${HOME}/wigs.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null), fetch(`${HOME}/wigs.webp`).then((r) => (r.ok ? r.blob() : null)).then((x) => (x ? createImageBitmap(x) : null)).catch(() => null), fetch(`${HOME}/pores.webp`).then((r) => (r.ok ? r.blob() : null)).then((x) => (x ? createImageBitmap(x) : null)).catch(() => null)]);
  const n = new DataView(a).getUint32(0, true); const head = JSON.parse(new TextDecoder().decode(new Uint8Array(a, 4, n))); let at = 4 + n;
  const shape = new Int16Array(a, at, head.shape.n * 1434); at += shape.byteLength;
  const hair = []; for (let i = 0; i < head.hair.length; i += 1) { hair.push({ grid: new Uint8Array(a, at, HW * HH * 4), scalp: new Uint8Array(a, at + HW * HH * 4, 40 * 64) }); at += HW * HH * 4 + 40 * 64; }
  const beards = []; for (let i = 0; i < head.beards; i += 1) { beards.push(new Uint8Array(a, at, 4096)); at += 4096; }
  const pairs = new Uint8Array(a, at, head.pairs * 8);
  const cv = sheet(b.width, b.height, (x) => x.drawImage(b, 0, 0)); const px = cv.getContext("2d").getImageData(0, 0, b.width, b.height).data;
  data = { head, shape, hair, beards, pairs, px, wide: b.width, pores: pp ? (() => { const c = sheet(pp.width, pp.height, (x) => x.drawImage(pp, 0, 0)); const d = c.getContext("2d").getImageData(0, 0, pp.width, pp.height).data; const o = new Uint8Array(d.length / 4); for (let i = 0; i < o.length; i += 1) o[i] = d[i * 4]; return { d: o, w: pp.width, tw: pp.width / 4, th: pp.height / 3 }; })() : null, wigs: wm && wp ? { ...wm, picture: wp } : null };
  return data;
}
export function people() { if (!ready) ready = read().catch((e) => { ready = null; throw e; }); return ready; }

/** Everything the head needs for this made-up man. who = { id, age, nat, goalie }. Call after people(). */
export function madeFace(who) {
  const { head, shape, hair, beards, pairs, px, wide, wigs } = data; const seed = hashOf(who.id); const r = dice(seed); const bell = () => { let t = 0; for (let i = 0; i < 6; i += 1) t += r(); return (t - 3) * 1.41; };
  const age = clamp(Number(who.age) || 22, 16, 44); const region = regionOf(who.nat); const c3 = String(who.nat || "").trim().toUpperCase().slice(0, 3); const land = EAST_ASIA.has(c3) ? 1 : SOUTH_ASIA.has(c3) ? 2 : 0;
  // skin and hair go together: take a real pairing from his part of the world, then shift it a little
  let k = 0; for (let t = 0; t < (land ? 600 : 60); t += 1) { k = Math.floor(r() * head.pairs); const sl = lum(pairs.slice(k * 8, k * 8 + 3)); const hl = lum(pairs.slice(k * 8 + 3, k * 8 + 6)); if (land === 1 ? hl < 38 && sl > 130 && sl < 175 : land === 2 ? hl < 36 && sl > 75 && sl < 135 : pairs[k * 8 + 6] === region) break; }
  const jog = 1 + bell() * 0.035; const warm = bell() * 0.02; const raw = [0, 1, 2].map((i) => pairs[k * 8 + i]); const rl = lum(raw); const usual = [rl * 1.2, rl * 0.935, rl * (rl > 120 ? 0.83 : 0.76)];   // studio lamps tint a photo: ease the colour back to what skin of that depth looks like
  const skin = raw.map((v, i) => clamp((v * 0.35 + usual[i] * 0.65) * jog * (1 + [warm, 0, -warm][i]), 26, 236));
  const hj = 1 + bell() * 0.12; let shade = [3, 4, 5].map((i) => clamp(pairs[k * 8 + i] * hj, 14, 220));
  shade[2] = Math.min(shade[2], shade[0] * 0.92); shade[1] = Math.min(shade[1], shade[0] * 0.96);
  const greyAt = 31 + r() * 14; if (age > greyAt) { const g = clamp((age - greyAt) / 12, 0, 0.6); const l = lum(shade); shade = shade.map((v) => v + (clamp(l * 1.5 + 34, 40, 165) - v) * g); }
  // features
  const z = { age: clamp((age - head.cov.age[0]) / head.cov.age[1], -2.5, 2.8), skin: clamp((lum(skin) - head.cov.skin[0]) / head.cov.skin[1], -4, 2), hair: clamp((lum(shade) - head.cov.hair[0]) / head.cov.hair[1], -1.2, 3), smile: r() < 0.45 ? 0.2 + r() * 0.9 : -0.9 + r() * 0.5 };
  const M = head.shape.n - 5; const w = Array.from({ length: M }, (_, i) => clamp(bell(), -2.3, 2.3) * (i === 0 ? 0.35 : 1.3)); const row = (n, i) => shape[n * 1434 + i] / 1000;
  const P = Array.from({ length: 478 }, (_, i) => [0, 1, 2].map((c) => { const q = i * 3 + c; let v = row(0, q) + row(1, q) * z.age + row(2, q) * clamp(z.skin, -2.5, 2) + row(3, q) * z.smile - row(4, q) * 0.45; for (let m = 0; m < M; m += 1) v += row(5 + m, q) * w[m]; return v; }));
  // lips together unless he smiles
  const grin = z.smile > 0.85 && P[13][1] - P[14][1] > 0.09;
  if (!grin) [[13, 14], [82, 87], [312, 317], [81, 178], [311, 402], [80, 88], [310, 318], [191, 95], [415, 324]].forEach(([a, b]) => { const m = (P[a][1] + P[b][1]) / 2; P[a][1] = m + 0.004; P[b][1] = m - 0.004; const d = (P[a][2] + P[b][2]) / 2; P[a][2] = d; P[b][2] = d; });
  // skin
  const { x: X0, y: Y0, w: TW, h: TH, n, cols, scale } = head.skin; const amount = Array.from({ length: n }, (_, m) => (m === 0 ? 1 : m === 1 ? z.age : m === 2 ? clamp(z.skin, -3, 2) : m === 3 ? z.hair : m === 4 ? -0.8 : clamp(bell(), -2.2, 2.2) * 1.1));
  const tile = new Float32Array(TW * TH * 3);
  for (let m = 0; m < n; m += 1) { const ox = (m % cols) * TW; const oy = Math.floor(m / cols) * TH; const a = (amount[m] * scale[m]) / 127; for (let y = 0; y < TH; y += 1) for (let x = 0; x < TW; x += 1) { const o = ((oy + y) * wide + ox + x) * 4; const q = (y * TW + x) * 3; tile[q] += (px[o] - 128) * a; tile[q + 1] += (px[o + 1] - 128) * a; tile[q + 2] += (px[o + 2] - 128) * a; } }
  const map = (x, y, c) => { const fx = (x + 0.5) * (Q / S) - 0.5 - X0; const fy = (y + 0.5) * (Q / S) - 0.5 - Y0; if (fx < 0 || fy < 0 || fx > TW - 2 || fy > TH - 2) return 0; const a = Math.floor(fx); const b = Math.floor(fy); const u = fx - a; const v = fy - b; const q = (b * TW + a) * 3 + c; const soft = Math.min(1, fx / 16, (TW - 2 - fx) / 16, fy / 18, (TH - 2 - fy) / 10); return soft * soft * (3 - 2 * soft) * ((tile[q] * (1 - u) + tile[q + 3] * u) * (1 - v) + (tile[q + TW * 3] * (1 - u) + tile[q + TW * 3 + 3] * u) * v); };
  // pores and fine creases: three men's mixed, some laid on mirrored
  const grain = data.pores ? [0, 1, 2].map(() => [[2, 3, 5, 7, 9, 10, 11][Math.floor(r() * 7)], r() < 0.5, 0.45 + r() * 0.5]) : []; const worn1 = 0.75 + clamp((age - 20) / 16, 0, 1) * 0.7;
  const pore = (x, y) => { const p = data.pores; if (!p) return 0; const a = x - X0 * 2; const b = y - Y0 * 2; if (a < 0 || b < 0 || a >= p.tw || b >= p.th) return 0; let t = 0; for (const [n1, flip, k1] of grain) t += (p.d[(Math.floor(n1 / 4) * p.th + b) * p.w + (n1 % 4) * p.tw + (flip ? p.tw - 1 - a : a)] - 128) * k1; return (t / 700) * worn1 * clamp((b - 24) / 50, 0, 1); };
  // hair: one of the measured cuts; it may thin as he gets older
  const cut = (old) => { let c = 0; for (let t = 0; t < 40; t += 1) { c = Math.floor(r() * hair.length); if (!NEVER.has(c) && THIN.has(c) === old) break; } return c; };
  const young = cut(false); const later = cut(true); const thins = 25 + r() * 26; const pick = age > thins ? later : young; const bald = age > 30 && age > thins + 7 && r() < 0.5; const H = head.hair[pick];
  // a real haircut, hair only, in his own colour; one in two is worn the other way round
  let wig = null;
  if (wigs && !bald) {
    const order = wigs.wigs.map((q, i) => [q.line, i]).sort((x, y) => x[0] - y[0]).map((q) => q[1]); const high = Math.floor(order.length * 0.72); const take = (old) => (old ? order[high + Math.floor(r() * (order.length - high))] : order[Math.floor(r() * (high + 8))]);
    const first = take(false); const second = take(true); const at = age > thins ? second : first; wig = { ...wigs.wigs[at], at, flip: r() < 0.5, atlas: wigs };
  }
  // beard: hardly any at the draft, more with the years
  const grows = r(); const has = r(); const full = age < 19 ? 0.06 : age < 21 ? 0.2 : age < 24 ? 0.42 : 0.68; const dense = clamp(grows * 0.9 * clamp((age - 15) / 11, 0.1, 1), 0, 0.97); const beard = has < full ? beards[Math.floor(dense * beards.length)] : null;
  const marks = []; if (r() < 0.6) for (let i = 0; i < 1 + Math.floor(r() * 3); i += 1) marks.push([0.34 + r() * 0.32, 0.4 + r() * 0.38, 0.0014 + r() * 0.0022, 0.25 + r() * 0.35]);
  const red = shade[0] / (shade[2] + 1); const freckle = lum(skin) > 150 && (red > 1.9 ? r() < 0.75 : r() < 0.12) ? 0.25 + r() * 0.6 : 0;
  const eyes = lum(skin) < 118 || land ? ["#33200f", "#2a190d", "#46301a"] : lum(shade) > 62 || region === 1 ? ["#5b6f7e", "#50646f", "#667570", "#59654d", "#4d3a22"] : ["#3f2c19", "#4d3a22", "#565f45", "#526774", "#33210f"];
  return {
    seed, skin: hex(skin), hair: hex(shade), P, crown: clamp((wig ? wig.crown : H[6] / 100) + bell() * 0.03, 1.62, 1.92), bald,
    made: { wig, brow: 0.55 + r() * 0.5, map, scalp: hair[pick].scalp, beard, marks, freckle, pore, iris: eyes[Math.floor(r() * eyes.length)], age,
      cut: { off: H[0].map((v) => v / 100), long: H[1] / 100, curl: H[2] / 100, calm: H[3] / 100, reach: H[5].map((v) => v / 100), grid: hair[pick].grid } },
  };
}

/** The cut's own grain and light, looked up by where on the head you are. */
export function wornHair(cut) {
  const at = (p) => { const d = [p[0], p[1] - 0.32, p[2] + 1.3]; const l = Math.hypot(...d) || 1; const el = Math.asin(d[1] / l) * 57.3; const az = Math.atan2(d[0], d[2]) * 57.3; const a = Math.round(((az + 100) / 200) * (HW - 1)); const b = Math.round(((el + 30) / 120) * (HH - 1)); return a < 0 || a >= HW || b < 0 || b >= HH ? -1 : (b * HW + a) * 4; };
  const G = cut.grid;
  return { off: cut.off, long: cut.long, curl: cut.curl, calm: cut.calm, reach: cut.reach, grain: (p) => { const i = at(p); return i < 0 || !G[i + 2] ? null : [(G[i] - 100) / 100, (G[i + 1] - 100) / 100, G[i + 2] / 100]; }, light: (p) => { const i = at(p); return i < 0 || !G[i + 3] ? 1 : clamp(G[i + 3] / 100, 0.5, 1.7); }, colour: () => null };
}
