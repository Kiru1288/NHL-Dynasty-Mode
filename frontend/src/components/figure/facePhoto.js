import { facePoints } from "./faceMesh";
import { sheet } from "./sheet";

/* Reading a headshot so it can be moulded onto a 3D head: where the hair starts, the outline of the
   head at every height, the eyes, the mouth, the chin, and his own skin and hair colours. */

const N = 336;
const load = (url, base) => fetch(`${base}/api/headshot-proxy?url=${encodeURIComponent(url)}`).then((r) => (r.ok ? r.blob() : null)).then((b) => (b ? createImageBitmap(b) : null)).catch(() => null);
const lum = (d, i) => 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2];
const hex = (c) => `#${c.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("")}`;
const middle = (list) => {
  if (!list.length) return null;
  const s = list.slice().sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]);
  const m = s.slice(Math.floor(s.length * 0.35), Math.ceil(s.length * 0.65) || 1);
  return [0, 1, 2].map((k) => m.reduce((t, c) => t + c[k], 0) / m.length);
};

const seen = new Map();

/** Everything the head needs from his photo, or null when the picture can't be used. base = where the game's server is. */
export function readFace(url, base = "") {
  if (!seen.has(url)) seen.set(url, load(url, base).then(async (im) => { const face = im ? measure(im) : null; if (face) face.mesh = await facePoints(im).catch(() => null); if (!face?.mesh) return null; const p = face.mesh.points; const apart = Math.hypot(p[468][0] - p[473][0], p[468][1] - p[473][1]); face.high = (p[168][1] - face.top / face.photo.width) / apart; if (face.high > 2.08) face.bald = false; return face; }).catch(() => null));
  return seen.get(url);
}

function measure(im) {
  const cv = sheet(N, N);
  const x = cv.getContext("2d", { willReadFrequently: true });
  x.drawImage(im, 0, 0, N, N);
  const d = x.getImageData(0, 0, N, N).data;
  const solid = (a, b) => d[(b * N + a) * 4 + 3] > 140;
  const rows = [];
  for (let y = 0; y < N; y += 1) {
    let l = -1; let r = -1;
    for (let a = 0; a < N; a += 1) if (solid(a, y)) { if (l < 0) l = a; r = a; }
    rows.push(l < 0 ? null : [l, r]);
  }
  if (rows[N - 4] == null || solid(3, 3) || solid(N - 4, 3)) return null;      // no cut-out: can't find his outline
  const top = rows.findIndex((r) => r && r[1] - r[0] > 14);
  if (top < 0 || top > N * 0.5) return null;
  const wide = (y) => (rows[y] ? rows[y][1] - rows[y][0] : 0);
  // the neck is where the outline stops narrowing under the head, just before the shoulders open
  let shoulder = top + 60;
  let most = 0;
  for (let y = top; y < N; y += 1) { if (y < top + 120) most = Math.max(most, wide(y)); if (y > top + 90 && wide(y) > most * 1.28) { shoulder = y; break; } shoulder = y; }
  let headW = 0;
  for (let y = top + 20; y < top + 130 && y < shoulder; y += 1) headW = Math.max(headW, wide(y));
  const mid = (() => { let t = 0; let n = 0; for (let y = top + 30; y < top + 110; y += 1) if (rows[y]) { t += rows[y][0] + rows[y][1]; n += 2; } return t / n; })();

  // his skin: the cheeks and the bridge of the nose, taken before anything else is judged against it
  const skinPx = [];
  for (let y = Math.round(top + headW * 0.62); y < top + headW * 0.95; y += 2) for (let a = Math.round(mid - headW * 0.24); a < mid + headW * 0.24; a += 2) {
    const i = (y * N + a) * 4; if (d[i + 3] > 200) skinPx.push([d[i], d[i + 1], d[i + 2]]);
  }
  const skin = middle(skinPx);
  if (!skin) return null;
  const sl = 0.3 * skin[0] + 0.59 * skin[1] + 0.11 * skin[2];

  // the eyes: the row where both sides of the face are darkest against his skin, between brow and cheek
  const dark = (y, side) => {
    let t = 0; let n = 0;
    for (let k = 0.1; k <= 0.3; k += 0.01) { const a = Math.round(mid + side * headW * k); const i = (y * N + a) * 4; if (d[i + 3] > 200) { t += Math.max(0, sl - lum(d, i)); n += 1; } }
    return n ? t / n : 0;
  };
  const from = Math.round(top + headW * 0.5); const to = Math.round(top + headW * 0.86);
  const line = [];
  for (let y = from; y < to; y += 1) line.push(Math.min(dark(y - 1, -1) + dark(y, -1) + dark(y + 1, -1), dark(y - 1, 1) + dark(y, 1) + dark(y + 1, 1)));
  // brows come first and the eyes are the next dark band: take the lowest strong peak
  const peak = Math.max(...line);
  let eye = from + line.indexOf(peak);
  for (let k = line.length - 2; k > 0; k -= 1) if (line[k] >= peak * 0.62 && line[k] >= line[k - 1] && line[k] >= line[k + 1]) { eye = from + k; break; }

  // the mouth: the darkest line across the middle, below the nose
  const face = Math.max(104, Math.min(124, headW));       // long hair makes the outline wide, not the face
  let mouth = Math.round(eye + face * 0.44); let best = -1;
  for (let y = Math.round(eye + face * 0.37); y < eye + face * 0.51 && y < N - 6; y += 1) {
    let t = 0;
    for (let k = -0.12; k <= 0.12; k += 0.01) t += Math.max(0, sl - lum(d, (y * N + Math.round(mid + headW * k)) * 4));
    let near = 0;
    for (let k = -0.12; k <= 0.12; k += 0.01) near += Math.max(0, sl - lum(d, ((y - 5) * N + Math.round(mid + headW * k)) * 4)) + Math.max(0, sl - lum(d, ((y + 5) * N + Math.round(mid + headW * k)) * 4));
    if (t - near / 2 > best) { best = t - near / 2; mouth = y; }
  }
  const chin = Math.min(N - 2, Math.round(mouth + (mouth - eye) * 0.62));

  // hair colour: everything over the forehead that isn't skin, without the studio shine
  const hairPx = []; const fringe = headW * 0.15;            // just inside his outline, over the top and down to the temples
  for (let y = top + 4; y < eye - face * 0.12; y += 2) for (let a = Math.round(mid - headW * 0.56); a < mid + headW * 0.56; a += 2) {
    const i = (y * N + a) * 4; if (!rows[y] || d[i + 3] < 252) continue; const near = Math.min(a - rows[y][0], rows[y][1] - a);
    if (near > 3 && (y < top + fringe || near < fringe * 0.55)) hairPx.push([d[i], d[i + 1], d[i + 2]]);
  }
  hairPx.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]);
  if (hairPx.length > 40) { hairPx.splice(Math.floor(hairPx.length * 0.8)); hairPx.splice(0, Math.floor(hairPx.length * 0.34)); }
  const mids = middle(hairPx) || [50, 38, 30]; const grey = (mids[0] + mids[1] + mids[2]) / 3; const floor = [31, 26, 23]; const his = mids.map((v, q) => Math.max(floor[q], (grey + (v - grey) * (grey > 110 ? 1 + Math.min(0.16, (grey - 110) / 200) : 0.88)) * 1.06)); const hl = 0.3 * his[0] + 0.59 * his[1] + 0.11 * his[2];
  const bald = hl > sl * 0.74 && his.reduce((t, v, k) => t + Math.abs(v / hl - skin[k] / sl), 0) < 0.13;
  return { photo: cv, rows, face, top, mid, headW, eye, mouth, chin, shoulder, skin: hex(skin), hair: hex(his), bald };
}
