/* The light in the portrait room, measured once on real heads: how bright skin comes out for every way it can face.
   Divide a photo by it and the skin that is left looks like the photo again when the room lights it. */
const ROOM = [
  [1.638, 0.2059, 0.6818, -0.8057, 0.0238, 0.1054, -0.0944, -0.0814, 0.4738],
  [1.8495, 0.1687, 0.6808, -1.2232, 0.0621, 0.2235, -0.0403, -0.1113, 0.6003],
  [2.0549, 0.1023, 0.6958, -1.5704, 0.0782, 0.2644, 0.0238, -0.1329, 0.6957]];
export const GLOSS = 0.022;                                 // shine that comes back whatever the skin's colour
const SHARE = [0.036, 0.063, 0.088];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const LIN = Float32Array.from({ length: 256 }, (_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
const lin = (v) => { const c = clamp(v, 0, 255); const i = Math.min(254, Math.floor(c)); return LIN[i] + (LIN[i + 1] - LIN[i]) * (c - i); };
const OUT = Float32Array.from({ length: 4097 }, (_, i) => { const v = (i / 4096) ** 2; return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055); });
export const toScreen = (v) => { if (!(v > 0)) return 0; if (v >= 1) return 255; const c = Math.sqrt(v) * 4096; const i = c | 0; return OUT[i] + (OUT[i + 1] - OUT[i]) * (c - i); };

/** How bright, for a direction as the camera sees it (x right, y up, z to the camera). out = where to write the three. */
export function lit(x, y, z, out = [0, 0, 0]) {
  let nz = z; let nx = x; let ny = y; if (nz < 0.16) { nz = 0.16; const l = Math.sqrt(nx * nx + ny * ny + nz * nz); nx /= l; ny /= l; nz /= l; }
  const a = nx * ny; const b = ny * nz; const c = nx * nz; const d = nx * nx - ny * ny; const e = 3 * nz * nz - 1;
  for (let k = 0; k < 3; k += 1) { const r = ROOM[k]; const v = r[0] + r[1] * nx + r[2] * ny + r[3] * nz + r[4] * a + r[5] * b + r[6] * c + r[7] * d + r[8] * e - SHARE[k]; out[k] = v < 0.3 ? 0.3 : v > 2.6 ? 2.6 : v; }
  return out;
}
/** The camera's film curve, run backwards. rgb 0..255 in, light out. */
export function unfilm(rgb, out = [0, 0, 0]) {
  let r = lin(rgb[0]); let g = lin(rgb[1]); let b = lin(rgb[2]); const p = Math.max(r, g, b); if (p > 0.76) { const k = (0.0576 / (1 - Math.min(p, 0.94)) + 0.52) / p; r *= k; g *= k; b *= k; }
  const m = Math.min(r, g, b); const off = m >= 0.04 ? 0.04 : Math.sqrt(m / 6.25) - m; out[0] = r + off; out[1] = g + off; out[2] = b + off; return out;
}
/** The skin under the light: what colour gives this photo colour back. 0..1, light not screen values. */
const L1 = [0, 0, 0];
export function bare(rgb, x, y, z, out = [0, 0, 0]) { lit(x, y, z, L1); unfilm(rgb, out); for (let k = 0; k < 3; k += 1) out[k] = Math.max(0.002, out[k] - GLOSS) / L1[k]; return out; }

/** The same for hair, which lies every way at once: light in = gloss + share x colour. */
const HAIR = [[0.019, 1.6], [0.0225, 1.41], [0.0255, 1.24]];
const H1 = [0, 0, 0];
export function bareHair(rgb, out = [0, 0, 0]) { unfilm(rgb, H1); for (let k = 0; k < 3; k += 1) out[k] = toScreen(Math.max(H1[k] * 0.3, H1[k] - HAIR[k][0]) / HAIR[k][1]); return out; }
