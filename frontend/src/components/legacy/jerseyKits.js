/**
 * Jersey maker building blocks: ready-made stripe sets, shapes, extra templates, the readability
 * check and the stage backdrops. Everything here is composed from uniform fields the save already
 * accepts (stripe_groups, panel artwork, yoke, cuffs, piping...), so designs keep loading anywhere.
 */
import { contrastRatio } from "./crest";

const WHITE = "#FFFFFF";
const BLACK = "#0B0B0B";
const CREAM = "#F3E9D2";
let seq = 0;
const id = (p) => { seq += 1; return `${p}${Date.now().toString(36).slice(-5)}${seq}`; };
const upper = (c) => String(c || "").toUpperCase();
const uniq = (list) => [...new Set(list.map(upper).filter((c) => /^#[0-9A-F]{6}$/.test(c)))];

/** Club colours that show up on `base`, strongest club order first, then white or black. */
export function inksOn(base, colors = {}) {
  const pool = uniq([colors.secondary, colors.accent, colors.neutral, colors.primary, WHITE, BLACK]).filter((c) => c !== upper(base));
  const good = pool.filter((c) => contrastRatio(c, base) >= 1.8);
  return good.length ? good : [contrastRatio(WHITE, base) > contrastRatio(BLACK, base) ? WHITE : BLACK];
}

/** The club colour that reads best as lettering on `base`. */
export function bestInk(base, colors = {}) {
  const club = uniq([colors.neutral, colors.secondary, colors.accent, colors.primary]);
  const byContrast = (a, b) => contrastRatio(b, base) - contrastRatio(a, base);
  const top = [...club].sort(byContrast)[0];
  if (top && contrastRatio(top, base) >= 4.5) return top;
  return [...club, WHITE, BLACK].sort(byContrast)[0];
}

// ------------------------------------------------------------------ stripe sets
const line = (color, width, gap = 0) => ({ color, width, gap });
const STRIPE_RECIPES = [
  ["northwestern", "Classic trio", (a, b) => [line(b, 5, 3), line(a, 15, 3), line(b, 5)]],
  ["varsity", "Varsity pair", (a) => [line(a, 11, 7), line(a, 11)]],
  ["bordered", "Bordered block", (a, b) => [line(b, 5), line(a, 22), line(b, 5)]],
  ["five", "Five thin", (a, b) => [line(a, 4, 4), line(b, 4, 4), line(a, 4, 4), line(b, 4, 4), line(a, 4)]],
  ["fade", "Speed fade", (a) => [line(a, 15, 3), line(a, 10, 4), line(a, 6, 5), line(a, 3)]],
  ["barber", "Barber pole", (a, b) => [line(a, 17, 11), line(b, 17, 11), line(a, 17, 11), line(b, 17, 11), line(a, 17)], { body: 0.66, sleeves: 0.6, k: 0.62 }],
  ["slash", "Slash", (a, b) => [line(a, 16, 5), line(b, 6)], { angle: -16 }],
];

export const STRIPE_SETS = STRIPE_RECIPES.map(([key, label, bands, opt = {}]) => ({
  key,
  label,
  /** Fresh stripe groups for the hem and both sleeves, in colours that show on this jersey. */
  build(u, colors) {
    const [a, b = a] = inksOn(u.body, colors);
    const [sa, sb = sa] = inksOn(u.sleeve || u.body, colors);
    const k = opt.k || 0.85;
    const small = (list) => list.map((x) => ({ ...x, width: Math.max(2, Math.round(x.width * k)), gap: Math.round(x.gap * k) }));
    return [
      { id: id("g"), zone: "body", pos: opt.body || 0.83, angle: opt.angle || 0, bands: bands(a, b) },
      { id: id("g"), zone: "sleeves", pos: opt.sleeves || 0.66, angle: opt.angle || 0, bands: small(bands(sa, sb)) },
    ];
  },
}));

// ------------------------------------------------------------------ ready-made shapes
const panel = (side, x, y, points, fill, extra = {}) => ({
  id: id("p"), kind: "panel", side, x, y, points, fill, stroke: "none", stroke_width: 0, scale: 1, rotation: 0, flip: false, ...extra,
});
const mirrorPts = (pts) => pts.map(([x, y]) => [-x, y]);
const CHEVRON = [[-124, -34], [0, 14], [124, -34], [124, -8], [0, 40], [-124, -8]];
const BOLT = [[8, -46], [-28, 8], [-4, 8], [-14, 46], [30, -12], [6, -12], [22, -46]];
const FLANK = [[-20, -120], [20, -40], [14, 130], [-20, 130]];
const CLAW = [[-5, -44], [7, -20], [9, 12], [2, 46], [-4, 14], [-7, -16]];
const PEAKS = [[-124, 40], [-124, 8], [-96, -14], [-74, 4], [-44, -30], [-18, 2], [6, -16], [34, 8], [62, -26], [92, 2], [124, -18], [124, 40]];
const HEX = [[-22, -13], [0, -26], [22, -13], [22, 13], [0, 26], [-22, 13]];

/** `make(side, inkA, inkB)` returns the artwork pieces, placed on that surface. */
export const SHAPES = [
  { key: "chevron", label: "Chevron", make: (s, a, b) => (onArm(s) ? [panel(s, 0, -52, CHEVRON, a, { scale: 0.45 })] : [panel(s, 200, 318, CHEVRON, a), panel(s, 200, 352, CHEVRON, b, { scale: 1 })]) },
  { key: "bolt", label: "Lightning", make: (s, a) => [onArm(s) ? panel(s, 0, -66, BOLT, a, { scale: 0.7 }) : panel(s, 270, 312, BOLT, a)] },
  { key: "flanks", label: "Side flashes", make: (s, a) => (onArm(s) ? [panel(s, 0, -60, FLANK, a, { scale: 0.35 })] : [panel(s, 104, 278, FLANK, a), panel(s, 296, 278, mirrorPts(FLANK), a)]) },
  { key: "claws", label: "Claw marks", make: (s, a) => [-1, 0, 1].map((i) => (onArm(s) ? panel(s, i * 13, -60, CLAW, a, { scale: 0.6, rotation: 14 }) : panel(s, 262 + i * 20, 316, CLAW, a, { rotation: 18 }))) },
  { key: "peaks", label: "Mountains", make: (s, a) => [onArm(s) ? panel(s, 0, -8, PEAKS, a, { scale: 0.5 }) : panel(s, 200, 374, PEAKS, a)] },
  { key: "hex", label: "Hex trio", make: (s, a, b) => [-1, 0, 1].map((i) => (onArm(s) ? panel(s, i * 17, -56, HEX, i ? a : b, { scale: 0.34 }) : panel(s, 200 + i * 50, 352, HEX, i ? a : b, { scale: 0.8 }))) },
];
/** viewBox that frames a shape for its button. */
export function shapeBox(shape) {
  const pts = shape.make("front", "#000000", "#000000").flatMap((a) => a.points.map(([x, y]) => [a.x + x * a.scale, a.y + y * a.scale]));
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [x0, y0] = [Math.min(...xs) - 6, Math.min(...ys) - 6];
  return `${x0} ${y0} ${Math.max(...xs) + 6 - x0} ${Math.max(...ys) + 6 - y0}`;
}
function onArm(side) { return String(side).startsWith("sleeve"); }

// ------------------------------------------------------------------ more templates
const PLAIN = {
  pattern: "none", chest_band: false, elbow_stripes: false, side_panels: false, piping: false, yoke_sleeves: false, elbow_patch: "none",
  yoke_shape: "square", yoke_depth: 92, cuff_color: "", hem_color: "", back_body: "", stripe_groups: [], vintage: false, laces: false,
  number_style: "solid", number_shadow_color: "", number_outer_color: "", texture: "knit", sleeve_link: true, fabric_roughness: 0.78,
};
const setOf = (key, u, c) => STRIPE_SETS.find((x) => x.key === key).build(u, c);

export const EXTRA_KITS = [
  ["raglan", "Raglan", (u, c) => ({ ...u, ...PLAIN, body: c.primary, sleeve: c.primary, shoulder: c.secondary, yoke_shape: "raglan", piping: true, piping_color: c.neutral, piping_width: 3, cuff_color: c.secondary, stripe: "none", waist_stripe: false, collar: "crew", collar_color: c.secondary })],
  ["rails", "Side rails", (u, c) => ({ ...u, ...PLAIN, body: c.primary, sleeve: c.primary, shoulder: c.primary, side_panels: true, side_panel_color: c.secondary, cuff_color: c.secondary, hem_color: c.secondary, stripe: "none", waist_stripe: false, fabric_roughness: 0.5 })],
  ["pond", "Pond hockey", (u, c) => { const n = { ...u, ...PLAIN, body: CREAM, sleeve: CREAM, shoulder: CREAM, collar: "laced-v", collar_color: c.primary, laces: true, vintage: true, number_style: "felt", number_font: "serif", fabric_roughness: 1 }; return { ...n, stripe_groups: setOf("northwestern", n, c) }; }],
  ["blackout", "Blackout", (u, c) => { const n = { ...u, ...PLAIN, body: "#14161C", sleeve: "#14161C", shoulder: "#0B0B0B", collar_color: "#0B0B0B", number_style: "drop", fabric_roughness: 0.4 }; return { ...n, stripe_groups: setOf("fade", n, c) }; }],
  ["whiteout", "Whiteout", (u, c) => { const n = { ...u, ...PLAIN, body: WHITE, sleeve: WHITE, shoulder: c.primary, collar_color: c.primary }; return { ...n, stripe_groups: setOf("bordered", n, c) }; }],
  ["halves", "Two-tone arms", (u, c) => ({ ...u, ...PLAIN, body: c.primary, sleeve: c.secondary, shoulder: c.primary, collar_color: c.secondary, cuff_color: c.primary, stripe: "none", waist_stripe: false, piping: true, piping_color: c.secondary })],
].map(([key, label, fn]) => [key, label, (u, c) => fixReadability(fn(u, c), c)]);

// ------------------------------------------------------------------ readability
/** Lettering that is hard to read on this jersey: [{ key, label, ratio, blocks }] (blocks = can't be saved). */
export function readability(u) {
  if (!u) return [];
  const back = u.back_body || u.body;
  const out = [];
  const front = contrastRatio(u.number_color, u.body);
  const num = Math.min(front, contrastRatio(u.number_color, back));
  if (num < 3) out.push({ key: "number_color", label: "Numbers", ratio: num, blocks: front < 2 });
  const name = contrastRatio(u.name_color, back);
  if (name < 3) out.push({ key: "name_color", label: "The name", ratio: name, blocks: false });
  return out;
}

/** The same jersey with any hard-to-read lettering moved to the clearest club colour. */
export function fixReadability(u, colors) {
  const next = { ...u };
  const back = u.back_body || u.body;
  readability(u).forEach((p) => {
    if (p.key === "name_color") { next.name_color = bestInk(back, colors); return; }
    const pick = [bestInk(u.body, colors), bestInk(back, colors), WHITE, BLACK];
    const worst = (c) => Math.min(contrastRatio(c, u.body), contrastRatio(c, back));
    next.number_color = pick.sort((a, b) => worst(b) - worst(a))[0];
  });
  if (next.number_color !== u.number_color && contrastRatio(next.number_outline, next.number_color) < 1.8) {
    next.number_outline = inksOn(next.number_color, colors)[0];
  }
  return next;
}

// ------------------------------------------------------------------ fabric shine
/** 0 (wool) to 100 (gloss), stored as the save's fabric_roughness (1.0 to 0.3). */
export const shineOf = (u) => Math.round(((1 - Math.max(0.3, Math.min(1, Number(u?.fabric_roughness ?? 0.78)))) / 0.7) * 100);
export const roughnessFrom = (shine) => Math.round((1 - (Math.max(0, Math.min(100, Number(shine))) / 100) * 0.7) * 1000) / 1000;

// ------------------------------------------------------------------ stage backdrops (view only)
export const BACKDROPS = [["auto", "Auto"], ["ice", "Ice"], ["dark", "Spotlight"], ["team", "Team colour"]];
const parse = (hex) => { const n = parseInt(String(hex || "#000000").slice(1), 16) || 0; return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
const mix = (hex, to, k) => { const a = parse(hex); const b = parse(to); return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(", ")})`; };
const lum = (hex) => (contrastRatio(hex, "#000000") - 1) * 0.05;

/** Backdrop behind the jersey: { kind, light, style }. "auto" picks whichever makes this jersey pop. */
export function backdropFor(pick, u, colors = {}) {
  let kind = BACKDROPS.some(([k]) => k === pick) ? pick : "auto";
  if (kind === "auto") kind = lum(u?.body || "#000000") > 0.42 ? "dark" : "ice";
  if (kind === "ice") return { kind, light: true, style: { background: "radial-gradient(ellipse at 50% 40%, #ffffff 0%, #e4effb 45%, #a9c6e4 100%)" } };
  if (kind === "dark") return { kind, light: false, style: { background: "radial-gradient(ellipse at 50% 40%, #5a7be0 0%, #24398c 50%, #0d1848 100%)" } };
  const pool = uniq([colors.secondary, colors.primary, colors.accent]);
  const c = pool.sort((a, b) => contrastRatio(b, u?.body || "#000000") - contrastRatio(a, u?.body || "#000000"))[0] || "#24398C";
  const light = lum(c) > 0.3;
  // A black club colour is lifted to charcoal, or dark sleeves would vanish into it.
  const [mid, edge] = lum(c) < 0.03 ? [mix(c, "#FFFFFF", 0.36), mix(c, "#FFFFFF", 0.2)] : [c, mix(c, "#000000", 0.35)];
  return { kind, light, style: { background: `radial-gradient(ellipse at 50% 40%, ${mix(c, "#FFFFFF", lum(c) < 0.03 ? 0.62 : 0.4)} 0%, ${mid} 55%, ${edge} 100%)` } };
}

// ------------------------------------------------------------------ flat template -> 3D sleeve
/** How far down a 3D sleeve (0 shoulder, 1 cuff) the yoke colour reaches on the flat template. */
export function sleeveYokeReach(u) {
  const depth = Number(u?.yoke_depth || 92);
  const shape = u?.yoke_shape || "square";
  const edge = shape === "raglan" || shape === "full" ? depth + (shape === "full" ? 30 : 40) : shape === "pointed" || shape === "rounded" ? depth - 8 : depth;
  const flat = u?.yoke_sleeves ? Math.max(edge, 118) : edge;
  return Math.max(0, Math.min(1, (150 - (184 - flat) / 0.87) / 160));
}
