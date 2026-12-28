/**
 * Crest primitives: the editable crest is a list of layers (backend: services/legacy_hall.py
 * validate_identity). Shapes and symbols here are original geometric marks drawn for this
 * game; nothing is traced from a real club logo.
 *
 * Coordinates: viewBox -100..100. Every layer has one transform (layerMatrix): move, size,
 * stretch, skew, rotate, flip. The whole crest renders through one SVG string (crestBodySvg) so
 * the stage, the thumbnails and the 3D textures all draw the same thing: gradients, extra
 * outlines, shadow/glow/bevel, clipping into the layer below and cut-outs included.
 */
import React, { useMemo } from "react";

export const SHAPE_PATHS = {
  shield: "M-78,-82 L78,-82 L78,-8 C78,44 34,74 0,92 C-34,74 -78,44 -78,-8 Z",
  circle: "M0,-88 A88,88 0 1,1 0,88 A88,88 0 1,1 0,-88 Z",
  oval: "M0,-70 C62,-70 96,-34 96,0 C96,34 62,70 0,70 C-62,70 -96,34 -96,0 C-96,-34 -62,-70 0,-70 Z",
  hexagon: "M0,-90 L78,-45 L78,45 L0,90 L-78,45 L-78,-45 Z",
  diamond: "M0,-94 L82,0 L0,94 L-82,0 Z",
  banner: "M-80,-80 L80,-80 L80,70 L0,40 L-80,70 Z",
  roundel: "M0,-90 A90,90 0 1,1 0,90 A90,90 0 1,1 0,-90 Z M0,-62 A62,62 0 1,0 0,62 A62,62 0 1,0 0,-62 Z",
  pennant: "M-90,-64 L92,0 L-90,64 Z",
  star: "M0,-96 L25.9,-35.6 L91.3,-29.7 L41.8,13.6 L56.4,77.7 L0,44 L-56.4,77.7 L-41.8,13.6 L-91.3,-29.7 L-25.9,-35.6 Z",
  octagon: "M-35.2,-85 L35.2,-85 L85,-35.2 L85,35.2 L35.2,85 L-35.2,85 L-85,35.2 L-85,-35.2 Z",
  arch: "M-80,90 L-80,-10 A80,80 0 0,1 80,-10 L80,90 Z",
  chevron: "M-82,-82 L82,-82 L82,30 L0,92 L-82,30 Z",
  puck: "M-92,-30 A92,38 0 0,1 92,-30 L92,30 A92,38 0 0,1 -92,30 Z",
  heater: "M-80,-84 Q0,-72 80,-84 L80,-20 C80,40 40,76 0,94 C-40,76 -80,40 -80,-20 Z",
  french: "M-80,-84 L80,-84 L80,40 C80,70 50,80 30,80 C14,80 4,86 0,94 C-4,86 -14,80 -30,80 C-50,80 -80,70 -80,40 Z",
  scutum: "M-70,-90 L70,-90 C86,-40 86,40 70,90 L-70,90 C-86,40 -86,-40 -70,-90 Z",
  ticket: "M-90,-56 L90,-56 L90,-20 A20,20 0 0,0 90,20 L90,56 L-90,56 L-90,20 A20,20 0 0,0 -90,-20 Z",
};

const r1 = (v) => Math.round(v * 10) / 10;

/** Almond leaf/feather pointing along u at c. */
function leaf(cx, cy, ang, len, wid) {
  const ux = Math.cos(ang), uy = Math.sin(ang), nx = -uy, ny = ux;
  const ax = cx - ux * len / 2, ay = cy - uy * len / 2, bx = cx + ux * len / 2, by = cy + uy * len / 2;
  return `M${r1(ax)},${r1(ay)} Q${r1(cx + nx * wid)},${r1(cy + ny * wid)} ${r1(bx)},${r1(by)} Q${r1(cx - nx * wid)},${r1(cy - ny * wid)} ${r1(ax)},${r1(ay)} Z`;
}

function laurelPath() {
  const parts = [];
  for (const side of [-1, 1]) {
    for (let k = 0; k < 7; k += 1) {
      const a = (side < 0 ? 115 + k * 19 : 65 - k * 19) * Math.PI / 180;
      const R = 62;
      const cx = R * Math.cos(a), cy = R * Math.sin(a);
      const tang = a + (side < 0 ? Math.PI / 2 : -Math.PI / 2);
      parts.push(leaf(cx - Math.cos(a) * 7, cy - Math.sin(a) * 7, tang - side * 0.5, 22, 5));
      parts.push(leaf(cx + Math.cos(a) * 7, cy + Math.sin(a) * 7, tang + side * 0.5, 22, 5));
    }
  }
  return parts.join(" ");
}

function wingsPath() {
  const parts = [];
  for (const side of [-1, 1]) {
    for (let k = 0; k < 6; k += 1) {
      const ang = (side < 0 ? 200 - k * 14 : -20 + k * 14) * Math.PI / 180;
      const len = 70 - k * 7;
      const bx = side * 8, by = 4 + k * 3;
      parts.push(leaf(bx + Math.cos(ang) * len / 2, by + Math.sin(ang) * len / 2, ang, len, 7));
    }
  }
  return parts.join(" ");
}

export const SYMBOL_PATHS = {
  none: "",
  star: "M0,-60 L14,-19 L57,-19 L22,7 L35,49 L0,23 L-35,49 L-22,7 L-57,-19 L-14,-19 Z",
  crown: "M-56,30 L-56,-30 L-28,0 L0,-46 L28,0 L56,-30 L56,30 Z M-56,38 L56,38 L56,50 L-56,50 Z",
  puck: "M-50,-14 C-50,-30 50,-30 50,-14 L50,14 C50,30 -50,30 -50,14 Z M-50,-14 C-50,2 50,2 50,-14",
  sticks: "M-48,-56 L-38,-62 L22,40 L46,40 L46,52 L14,52 Z M48,-56 L38,-62 L-22,40 L-46,40 L-46,52 L-14,52 Z",
  maple: "M0,-62 L10,-34 L26,-42 L20,-12 L46,-22 L38,0 L56,8 L26,22 L30,36 L4,30 L4,58 L-4,58 L-4,30 L-30,36 L-26,22 L-56,8 L-38,0 L-46,-22 L-20,-12 L-26,-42 L-10,-34 Z",
  bolt: "M14,-64 L-34,6 L-4,6 L-16,64 L34,-8 L4,-8 Z",
  peak: "M-64,44 L-22,-30 L0,4 L22,-46 L64,44 Z M22,-46 L32,-28 L12,-28 Z",
  wave: "M-66,0 C-44,-24 -22,-24 0,0 C22,24 44,24 66,0 L66,22 C44,46 22,46 0,22 C-22,-2 -44,-2 -66,22 Z",
  wolf: "M-44,-54 L-20,-24 L20,-24 L44,-54 L46,-8 L26,30 L0,52 L-26,30 L-46,-8 Z M-20,-2 L-8,6 L-20,10 Z M20,-2 L8,6 L20,10 Z",
  bear: "M-46,-40 A16,16 0 1,1 -22,-52 L22,-52 A16,16 0 1,1 46,-40 L48,8 C48,40 24,56 0,56 C-24,56 -48,40 -48,8 Z M-6,22 L6,22 L0,32 Z",
  bird: "M-62,-6 C-30,-40 6,-40 26,-18 L60,-30 L38,-6 L58,8 L28,6 C14,34 -18,42 -44,30 L-20,14 Z",
  anchor: "M-6,-60 A12,12 0 1,1 6,-60 L6,30 C22,28 36,18 44,4 L56,12 C44,40 22,52 0,52 C-22,52 -44,40 -56,12 L-44,4 C-36,18 -22,28 -6,30 Z M-28,-30 L28,-30 L28,-20 L-28,-20 Z",
  laurel: laurelPath(),
  wings: wingsPath(),
  flame: "M0,-64 C10,-40 34,-28 34,6 C34,36 18,56 0,60 C-18,56 -34,36 -34,6 C-34,-14 -22,-24 -16,-40 C-12,-22 -6,-14 0,-12 C4,-28 2,-46 0,-64 Z M0,14 C8,24 12,34 8,44 C4,50 -4,50 -8,44 C-12,34 -6,22 0,14 Z",
  skate: "M-48,-40 L-10,-40 L-10,-6 C8,-4 30,2 42,14 C48,20 46,28 38,28 L-48,28 Z M-56,40 L56,40 C60,40 62,44 58,48 L-56,48 Z M-40,28 L-36,40 M24,28 L28,40",
  trophy: "M-34,-56 L34,-56 L34,-30 C34,-6 18,10 6,14 L6,30 L22,38 L22,50 L-22,50 L-22,38 L-6,30 L-6,14 C-18,10 -34,-6 -34,-30 Z M-34,-46 C-56,-46 -56,-14 -30,-12 L-30,-20 C-46,-22 -46,-38 -34,-38 Z M34,-46 C56,-46 56,-14 30,-12 L30,-20 C46,-22 46,-38 34,-38 Z",
  stars3: "M0,-40 L6,-22 L25,-22 L10,-11 L16,7 L0,-4 L-16,7 L-10,-11 L-25,-22 L-6,-22 Z M-44,0 L-40,12 L-27,12 L-37,20 L-33,32 L-44,25 L-55,32 L-51,20 L-61,12 L-48,12 Z M44,0 L48,12 L61,12 L51,20 L55,32 L44,25 L33,32 L37,20 L27,12 L40,12 Z",
};

export const FONT_FAMILY = {
  block: '"Archivo Black", "Arial Black", sans-serif',
  athletic: '"Barlow Condensed", "Arial Narrow", sans-serif',
  serif: 'Georgia, "Times New Roman", serif',
  rounded: '"Nunito", "Arial Rounded MT Bold", sans-serif',
  condensed: '"Rajdhani", "Arial Narrow", sans-serif',
  cartoon: '"Luckiest Guy", "Arial Black", sans-serif',
  script: '"Caveat", "Brush Script MT", "Segoe Script", cursive',
  slab: 'Rockwell, "Roboto Slab", "Courier New", serif',
  pixel: '"Silkscreen", "Courier New", monospace',
  stencil: 'Stencil, "Black Ops One", Impact, sans-serif',
  impact: 'Impact, Haettenschweiler, "Arial Narrow Bold", sans-serif',
  gothic: '"Old English Text MT", "UnifrakturMaguntia", "Times New Roman", serif',
};
export const CREST_FONTS = Object.keys(FONT_FAMILY);
const FONT_W = { block: 0.74, athletic: 0.5, serif: 0.64, rounded: 0.66, condensed: 0.5, cartoon: 0.7, script: 0.46, slab: 0.66, pixel: 0.8, stencil: 0.68, impact: 0.52, gothic: 0.6 };
export const TEXT_WARPS = ["none", "arch", "valley", "bulge", "pinch", "wave", "rise", "flag"];
export const BLEND_MODES = ["normal", "multiply", "screen", "overlay", "soft-light"];

/** Icon layers (logo maker library, Iconify path data) fit a 140-unit box centred on the layer. */
export function iconFit(vb) {
  const v = Array.isArray(vb) && vb.length === 4 ? vb.map(Number) : [0, 0, 24, 24];
  const k = 140 / Math.max(v[2] || 24, v[3] || 24);
  return `scale(${k}) translate(${-v[0] - v[2] / 2} ${-v[1] - v[3] / 2})`;
}

export function arcPath(L) {
  const r = Number(L.radius || 70);
  return L.arc === "bottom" ? `M${-r},0 A${r},${r} 0 0,0 ${r},0` : `M${-r},0 A${r},${r} 0 0,1 ${r},0`;
}

const num = (v, d) => {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const HEX = /^#[0-9a-f]{6}$/i;
const paint = (v) => (!v || v === "none" ? "none" : HEX.test(String(v)) ? v : "none");

// ------------------------------------------------------------------ transforms
/** One affine matrix per layer: translate · rotate · skewX · scale (with stretch and flips). */
export function layerMatrix(L) {
  const x = num(L.x, 0), y = num(L.y, 0), s = num(L.scale, 1);
  const r = num(L.rotation, 0) * Math.PI / 180;
  const sx = s * num(L.sx, 1) * (L.flip_x ? -1 : 1);
  const sy = s * num(L.sy, 1) * (L.flip_y ? -1 : 1);
  const k = Math.tan(Math.max(-60, Math.min(60, num(L.skew, 0))) * Math.PI / 180);
  const c = Math.cos(r), sn = Math.sin(r);
  return [c * sx, sn * sx, c * k * sy - sn * sy, sn * k * sy + c * sy, x, y];
}

export function invertMatrix(m) {
  const [a, b, c, d, e, f] = m;
  const det = a * d - b * c || 1e-9;
  return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det];
}

export function applyMatrix(m, x, y) {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
}

const mstr = (m) => `matrix(${m.map((v) => Math.round(v * 10000) / 10000).join(" ")})`;

// ------------------------------------------------------------------ geometry builders
/** Pen-tool nodes: [x, y, inX, inY, outX, outY]; handles are offsets from the node (0,0 = sharp corner). */
export function nodesToPath(nodes, closed = true, mirror = false) {
  const N = (Array.isArray(nodes) ? nodes : []).filter((n) => Array.isArray(n) && n.length >= 2).map((n) => [0, 1, 2, 3, 4, 5].map((i) => num(n[i], 0)));
  if (N.length < 2) return "";
  const one = (pts) => {
    let d = `M${r1(pts[0][0])},${r1(pts[0][1])}`;
    const seg = (p, q) => {
      if (!p[4] && !p[5] && !q[2] && !q[3]) return ` L${r1(q[0])},${r1(q[1])}`;
      return ` C${r1(p[0] + p[4])},${r1(p[1] + p[5])} ${r1(q[0] + q[2])},${r1(q[1] + q[3])} ${r1(q[0])},${r1(q[1])}`;
    };
    for (let i = 1; i < pts.length; i += 1) d += seg(pts[i - 1], pts[i]);
    if (closed) d += `${seg(pts[pts.length - 1], pts[0])} Z`;
    return d;
  };
  let d = one(N);
  if (mirror) {
    // Mirror across x = 0, reversed so the copy keeps the same winding (overlaps stay filled).
    const m = N.map(([x, y, ix, iy, ox, oy]) => [-x, y, -ox, oy, -ix, iy]).reverse();
    d += ` ${one(m)}`;
  }
  return d;
}

/** Regular polygon (inner = 1) or star (inner < 1) with `sides` points. */
export function polyPath(sides = 5, inner = 0.45, R = 80) {
  const n = Math.max(3, Math.min(12, Math.round(num(sides, 5))));
  const k = Math.max(0.15, Math.min(1, num(inner, 1)));
  const pts = [];
  const steps = k >= 0.999 ? n : n * 2;
  for (let i = 0; i < steps; i += 1) {
    const rr = k >= 0.999 || i % 2 === 0 ? R : R * k;
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / steps;
    pts.push(`${r1(rr * Math.cos(a))},${r1(rr * Math.sin(a))}`);
  }
  return `M${pts.join(" L")} Z`;
}

/** Ribbon banner: the band bends up (bend > 0) or down; tails tuck behind each end. */
export function ribbonGeometry(L) {
  const w = Math.max(60, Math.min(200, num(L.width, 150)));
  const h = Math.max(14, Math.min(50, num(L.height, 30)));
  const b = Math.max(-40, Math.min(40, num(L.bend, 12)));
  const hw = w / 2, hh = h / 2;
  const band = `M${-hw},${-hh} Q0,${r1(-hh - 2 * b)} ${hw},${-hh} L${hw},${hh} Q0,${r1(hh - 2 * b)} ${-hw},${hh} Z`;
  const t = (s) => {
    const x0 = s * (hw - 8), x1 = s * (hw + 24), y0 = -hh + 9, y1 = hh + 9;
    return `M${x0},${y0} L${x1},${y0} L${r1(x1 - s * 10)},${r1((y0 + y1) / 2)} L${x1},${y1} L${x0},${y1} Z`;
  };
  const style = L.style || "swallow";
  const tails = style === "flat" ? "" : `${t(-1)} ${t(1)}`;
  const mid = `M${-hw + 8},0 Q0,${r1(-2 * b)} ${hw - 8},0`;
  return { band, tails, mid, h };
}

function textSizeAuto(text) {
  const n = String(text || "").length;
  return n <= 1 ? 104 : n === 2 ? 82 : n === 3 ? 62 : n <= 4 ? 46 : n <= 6 ? 36 : n <= 9 ? 26 : 20;
}

/** Per-letter layout for warped / spaced / multi-colour lettering. */
function letterLayout(L) {
  const text = String(L.text || "");
  const size = num(L.size, 0) > 0 ? num(L.size, 40) : textSizeAuto(text);
  const fw = (FONT_W[L.font] || 0.66) * size;
  const sp = num(L.spacing, 0);
  const chars = [...text];
  const widths = chars.map((ch) => (ch === " " ? fw * 0.5 : /[IJ1.'-]/.test(ch) ? fw * 0.55 : /[MW]/.test(ch) ? fw * 1.2 : fw));
  const W = widths.reduce((a, b) => a + b, 0) + sp * Math.max(0, chars.length - 1);
  const B = num(L.bend, 30);
  const half = Math.max(1, W / 2);
  let cur = -W / 2;
  const warp = L.warp || "none";
  return {
    size,
    letters: chars.map((ch, i) => {
      const x = cur + widths[i] / 2;
      cur += widths[i] + sp;
      const t = x / half;
      let y = 0, rot = 0, sy = 1, s = 1;
      if (warp === "arch" || warp === "valley") {
        const bb = warp === "arch" ? B : -B;
        y = -bb * (1 - t * t);
        rot = (Math.atan((2 * bb * t) / half) * 180) / Math.PI;
      } else if (warp === "bulge") sy = 1 + (B / 60) * 0.8 * (1 - t * t);
      else if (warp === "pinch") sy = Math.max(0.3, 1 - (B / 60) * 0.6 * (1 - t * t));
      else if (warp === "wave") {
        y = -B * 0.35 * Math.sin(t * Math.PI * 1.5);
        rot = (Math.atan((-B * 0.35 * Math.cos(t * Math.PI * 1.5) * Math.PI * 1.5) / half) * 180) / Math.PI;
      } else if (warp === "rise") s = Math.max(0.3, 1 + (B / 60) * 0.6 * t);
      else if (warp === "flag") {
        y = -B * 0.3 * Math.sin(t * Math.PI);
        rot = (Math.atan((-B * 0.3 * Math.cos(t * Math.PI) * Math.PI) / half) * 180) / Math.PI;
        sy = 1 + 0.12 * Math.sin(t * Math.PI);
      }
      return { ch, x, y, rot, sy: sy * s, sx: s, color: Array.isArray(L.letter_colors) ? L.letter_colors[i] : null };
    }),
  };
}

const usesLetters = (L) => (L.warp && L.warp !== "none") || num(L.spacing, 0) !== 0 || (Array.isArray(L.letter_colors) && L.letter_colors.some((c) => HEX.test(String(c || ""))));

/**
 * Geometry of one layer as SVG elements that each carry their own full transform (so the same
 * markup can sit inside a clipPath or mask, which do not accept <g>). `a` = paint attributes.
 */
function geometry(L, uid, a, forMask = false, sink = []) {
  const M = layerMatrix(L);
  const T = mstr(M);
  const attrs = (extra = "") => `fill="${a.fill}" stroke="${a.stroke}" stroke-width="${a.sw}" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"${extra}`;
  const p = (d, rule = "evenodd") => (d ? `<path d="${esc(d)}" transform="${T}" fill-rule="${rule}" ${attrs()}/>` : "");
  const font = FONT_FAMILY[L.font] || FONT_FAMILY.block;
  switch (L.kind) {
    case "shape": return p(SHAPE_PATHS[L.shape] || SHAPE_PATHS.shield);
    case "symbol": return p(SYMBOL_PATHS[L.symbol] || "");
    case "stripe": {
      const th = Math.max(2, Math.min(80, num(L.thick, 18))) / 2;
      return p(`M-100,${-th} H100 V${th} H-100 Z`);
    }
    case "poly": return p(polyPath(L.sides, L.inner));
    case "path": return p(Array.isArray(L.nodes) && L.nodes.length >= 2 ? nodesToPath(L.nodes, L.closed !== false, !!L.mirror) : String(L.d || ""), "nonzero");
    case "icon": {
      const t2 = `${T} ${iconFit(L.vb)}`;
      return (L.paths || []).map((d) => `<path d="${esc(d)}" transform="${t2}" fill-rule="evenodd" ${attrs()}/>`).join("");
    }
    case "ribbon": {
      const g = ribbonGeometry(L);
      const tailFill = forMask ? a.fill : paint(L.tail) !== "none" ? paint(L.tail) : a.fill;
      const id = `rb${uid}`;
      const tc = forMask ? a.fill : paint(L.text_color) !== "none" ? paint(L.text_color) : "#FFFFFF";
      const sz = Math.max(8, Math.min(28, num(L.size, g.h * 0.55)));
      sink.push(`<path id="${id}" d="${g.mid}"/>`);
      return `${g.tails ? `<path d="${g.tails}" transform="${T}" fill="${tailFill}" stroke="${a.stroke}" stroke-width="${a.sw}" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>` : ""}`
        + `<path d="${g.band}" transform="${T}" ${attrs()}/>`
        + `<text transform="${T}" font-family='${font}' font-weight="900" font-size="${r1(sz)}" letter-spacing="${num(L.spacing, 1)}" dominant-baseline="central" text-anchor="middle" fill="${tc}"><textPath href="#${id}" startOffset="50%">${esc(String(L.text || "").toUpperCase())}</textPath></text>`;
    }
    case "arc": {
      const id = `ap${uid}`;
      sink.push(`<path id="${id}" d="${arcPath(L)}"/>`);
      return `<text transform="${T}" font-family='${font}' font-weight="900" font-size="${num(L.size, 16)}" letter-spacing="${num(L.spacing, 2)}" dominant-baseline="middle" text-anchor="middle" paint-order="stroke fill" ${attrs()}><textPath href="#${id}" startOffset="50%">${esc(String(L.text || "").toUpperCase())}</textPath></text>`;
    }
    case "text": {
      if (!usesLetters(L)) {
        const size = num(L.size, 0) > 0 ? num(L.size, 40) : textSizeAuto(L.text);
        return `<text transform="${T}" text-anchor="middle" dominant-baseline="central" font-family='${font}' font-weight="900" font-size="${r1(size)}" paint-order="stroke fill" ${attrs()}>${esc(String(L.text || ""))}</text>`;
      }
      const lay = letterLayout(L);
      return lay.letters.filter((c) => c.ch !== " ").map((c) => {
        const fill = !forMask && c.color && HEX.test(c.color) ? c.color : a.fill;
        const lt = `${T} translate(${r1(c.x)} ${r1(c.y)}) rotate(${r1(c.rot)}) scale(${Math.round(c.sx * 100) / 100} ${Math.round(c.sy * 100) / 100})`;
        return `<text transform="${lt}" text-anchor="middle" dominant-baseline="central" font-family='${font}' font-weight="900" font-size="${r1(lay.size)}" paint-order="stroke fill" fill="${fill}" stroke="${a.stroke}" stroke-width="${a.sw}" stroke-linejoin="round" vector-effect="non-scaling-stroke">${esc(c.ch)}</text>`;
      }).join("");
    }
    default: return "";
  }
}

function gradientDef(L, id) {
  const g = L.grad;
  if (!g || !HEX.test(String(g.to || "")) || paint(L.fill) === "none") return "";
  const from = L.fill;
  if (g.type === "radial") {
    return `<radialGradient id="${id}" cx="50%" cy="${num(g.cy, 40)}%" r="70%"><stop offset="0" stop-color="${from}"/><stop offset="1" stop-color="${g.to}"/></radialGradient>`;
  }
  const ang = num(g.angle, 90);
  return `<linearGradient id="${id}" gradientTransform="rotate(${ang} 0.5 0.5)"><stop offset="0" stop-color="${from}"/>${g.via && HEX.test(g.via) ? `<stop offset="${Math.max(0.05, Math.min(0.95, num(g.mid, 0.5)))}" stop-color="${g.via}"/>` : ""}<stop offset="1" stop-color="${g.to}"/></linearGradient>`;
}

function filterDef(L, id) {
  const fx = L.fx || {};
  const parts = [];
  const merge = [];
  const sh = fx.shadow;
  if (sh && HEX.test(String(sh.color || ""))) {
    parts.push(`<feGaussianBlur in="SourceAlpha" stdDeviation="${Math.max(0, Math.min(10, num(sh.blur, 2)))}" result="sb"/><feOffset in="sb" dx="${num(sh.dx, 3)}" dy="${num(sh.dy, 4)}" result="so"/><feFlood flood-color="${sh.color}" flood-opacity="${Math.max(0, Math.min(1, num(sh.opacity, 0.6)))}"/><feComposite in2="so" operator="in" result="shadow"/>`);
    merge.push("shadow");
  }
  const gl = fx.glow;
  if (gl && HEX.test(String(gl.color || ""))) {
    const s = Math.max(1, Math.min(14, num(gl.size, 5)));
    parts.push(`<feMorphology in="SourceAlpha" operator="dilate" radius="${r1(s / 3)}" result="gd"/><feGaussianBlur in="gd" stdDeviation="${r1(s / 2)}" result="gb"/><feFlood flood-color="${gl.color}"/><feComposite in2="gb" operator="in" result="glow"/>`);
    merge.push("glow");
  }
  let src = "SourceGraphic";
  if (fx.bevel) {
    const depth = Math.max(1, Math.min(8, num(fx.bevel, 3)));
    parts.push(`<feGaussianBlur in="SourceAlpha" stdDeviation="2" result="bb"/><feSpecularLighting in="bb" surfaceScale="${depth}" specularConstant="0.9" specularExponent="16" lighting-color="#FFFFFF" result="spec"><feDistantLight azimuth="235" elevation="42"/></feSpecularLighting><feComposite in="spec" in2="SourceAlpha" operator="in" result="specIn"/><feComposite in="SourceGraphic" in2="specIn" operator="arithmetic" k1="0" k2="1" k3="0.7" k4="0" result="lit"/>`);
    src = "lit";
  }
  const inner = fx.inner;
  if (inner && HEX.test(String(inner.color || ""))) {
    parts.push(`<feFlood flood-color="${inner.color}" flood-opacity="${Math.max(0, Math.min(1, num(inner.opacity, 0.55)))}"/><feComposite in2="SourceAlpha" operator="out" result="inv"/><feGaussianBlur in="inv" stdDeviation="${Math.max(0.5, Math.min(8, num(inner.blur, 3)))}" result="invb"/><feOffset in="invb" dx="${num(inner.dx, 2)}" dy="${num(inner.dy, 3)}" result="invo"/><feComposite in="invo" in2="SourceAlpha" operator="in" result="ins"/><feMerge result="withInner"><feMergeNode in="${src}"/><feMergeNode in="ins"/></feMerge>`);
    src = "withInner";
  }
  if (!parts.length) return "";
  return `<filter id="${id}" x="-40%" y="-40%" width="180%" height="180%" color-interpolation-filters="sRGB">${parts.join("")}<feMerge>${merge.map((m) => `<feMergeNode in="${m}"/>`).join("")}<feMergeNode in="${src}"/></feMerge></filter>`;
}

/**
 * The crest body: <defs> + layers. Rules for stacking:
 *  - `clip: true`  → drawn only inside the nearest normal layer below it (a clipping mask);
 *  - `cut: true`   → not drawn; it punches its own shape out of the nearest normal layer below.
 * `prefix` keeps ids unique when many crests sit on one page.
 */
export function crestBodySvg(crest, prefix = "c", opts = {}) {
  const layers = (Array.isArray(crest?.layers) ? crest.layers : []).filter((L) => L && L.visible !== false);
  const mono = opts.mono && HEX.test(opts.mono) ? opts.mono : null;
  const base = new Array(layers.length).fill(-1);
  const cuts = {};
  let last = -1;
  layers.forEach((L, i) => {
    if (L.cut) {
      if (last >= 0) (cuts[last] = cuts[last] || []).push(i);
    } else if (L.clip && last >= 0) base[i] = last;
    else last = i;
  });
  const defs = [];
  const body = [];
  const solid = (L) => ({ fill: "#000000", stroke: paint(L.stroke) === "none" ? "none" : "#000000", sw: num(L.stroke_width, 0) });
  layers.forEach((L, i) => {
    if (L.cut) return;
    const uid = `${prefix}${i}`;
    let fill = paint(L.fill);
    let stroke = paint(L.stroke);
    if (mono) {
      fill = fill === "none" ? "none" : mono;
      stroke = stroke === "none" ? "none" : mono;
    }
    const sw = num(L.stroke_width, 0);
    const gid = `g${uid}`;
    const gd = mono || opts.flat ? "" : gradientDef(L, gid);
    if (gd) {
      defs.push(gd);
      fill = `url(#${gid})`;
    }
    const fid = `f${uid}`;
    const fd = mono || opts.flat ? "" : filterDef(L, fid);
    if (fd) defs.push(fd);
    let mask = "";
    if (cuts[i]) {
      const mid = `m${uid}`;
      const cutEls = cuts[i].map((j) => {
        const C = layers[j];
        const s = solid(C);
        return geometry(C, `${prefix}x${j}`, { fill: "#000000", stroke: s.stroke, sw: s.sw }, true, defs);
      }).join("");
      defs.push(`<mask id="${mid}" maskUnits="userSpaceOnUse" x="-120" y="-120" width="240" height="240"><rect x="-120" y="-120" width="240" height="240" fill="#FFFFFF"/>${cutEls}</mask>`);
      mask = ` mask="url(#${mid})"`;
    }
    let clip = "";
    if (base[i] >= 0) {
      const B = layers[base[i]];
      const cid = `k${uid}`;
      defs.push(`<clipPath id="${cid}">${geometry(B, `${prefix}k${i}`, { fill: "#000000", stroke: "none", sw: 0 }, true, defs)}</clipPath>`);
      clip = ` clip-path="url(#${cid})"`;
    }
    // Extra outlines sit behind the layer, each one wider than the last.
    const outs = !mono && Array.isArray(L.outlines) ? L.outlines.filter((o) => o && HEX.test(String(o.color || "")) && num(o.width, 0) > 0).slice(0, 3) : [];
    let ext = sw / 2;
    const rings = outs.map((o) => {
      ext += Math.min(12, num(o.width, 3));
      return { color: o.color, w: ext * 2 };
    });
    const ringEls = rings.reverse().map((r, k) => geometry(L, `${uid}o${k}`, { fill: r.color, stroke: r.color, sw: r1(r.w) }, true, defs)).join("");
    const op = Math.max(0, Math.min(1, num(L.opacity, 1)));
    const blend = BLEND_MODES.includes(L.blend) && L.blend !== "normal" ? ` style="mix-blend-mode:${L.blend}"` : "";
    const inner = `${ringEls}${geometry(L, uid, { fill, stroke, sw }, false, defs)}`;
    const wrapped = mask ? `<g${mask}>${inner}</g>` : inner;
    const clipped = clip ? `<g${clip}>${wrapped}</g>` : wrapped;
    body.push(`<g data-lid="${esc(L.id || i)}"${op < 1 ? ` opacity="${op}"` : ""}${fd ? ` filter="url(#${fid})"` : ""}${blend}>${clipped}</g>`);
  });
  return `${defs.length ? `<defs>${defs.join("")}</defs>` : ""}${body.join("")}`;
}

function clipDef(crest, id) {
  const clip = SHAPE_PATHS[crest?.shape] || SHAPE_PATHS.shield;
  return `<clipPath id="${id}"><path d="${clip}" transform="scale(1.06)"/></clipPath>`;
}

/** Whole crest (all layers, effects, masks) for use inside an existing <svg>. */
export function CrestBody({ crest, noClip = false, mono = null }) {
  const id = React.useId().replace(/[^A-Za-z0-9]/g, "");
  const html = useMemo(() => {
    const body = crestBodySvg(crest, `b${id}`, { mono });
    if (noClip || crest?.clip === false) return body;
    return `<defs>${clipDef(crest, `cc${id}`)}</defs><g clip-path="url(#cc${id})">${body}</g>`;
  }, [crest, id, noClip, mono]);
  return <g dangerouslySetInnerHTML={{ __html: html }} />;
}

/** One layer on its own (kept for older callers). */
export function CrestLayer({ layer }) {
  const crest = useMemo(() => ({ layers: layer ? [layer] : [] }), [layer]);
  return <CrestBody crest={crest} noClip />;
}

/** Renders a saved crest config. Clip keeps layers inside the crest silhouette. */
export function CrestSVG({ crest, size = 160, title, className = "", mono = null, noClip = false }) {
  return (
    <svg className={className} viewBox="-100 -100 200 200" width={size} height={size} role="img" aria-label={title || "Team crest"}>
      <CrestBody crest={crest} mono={mono} noClip={noClip} />
    </svg>
  );
}

/** Same crest as a standalone SVG string (for canvas/texture use in the 3D studio). */
export function crestToSvgString(crest, px = 512, opts = {}) {
  const body = crestBodySvg(crest, "s", opts);
  const noClip = opts.noClip || crest?.clip === false;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${px}" height="${px}" viewBox="-100 -100 200 200">${noClip ? body : `<defs>${clipDef(crest, "c")}</defs><g clip-path="url(#c)">${body}</g>`}</svg>`;
}

const LAYER_BASE = { fill: "none", stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1, rotation: 0, visible: true };

/** Badge builder: frame + top lettering + emblem + ribbon + laurels/stars, all as normal layers. */
export function badgeKit(o, colors, info = {}, emblem = null) {
  const c = colors || {};
  const frame = SHAPE_PATHS[o.frame] ? o.frame : "shield";
  const L = (id, kind, extra) => ({ ...LAYER_BASE, id, kind, ...extra });
  const layers = [L("frame", "shape", { shape: frame, fill: c.primary, stroke: c.secondary, stroke_width: 7, fx: o.finish === "bevel" ? { bevel: 3 } : undefined })];
  if (o.inner !== false) layers.push(L("frame2", "shape", { shape: frame, stroke: c.accent, stroke_width: 3, scale: 0.84 }));
  const city = String(info.city || info.nickname || "HOCKEY CLUB").toUpperCase().slice(0, 18);
  if (o.top === "arc") layers.push(L("top", "arc", { text: city, arc: "top", radius: 66, size: 15, font: o.font || "block", fill: c.neutral, spacing: 3 }));
  if (o.laurels) layers.push(L("laurel", "symbol", { symbol: "laurel", fill: c.accent, scale: 1.08, y: 4 }));
  const stars = Math.max(0, Math.min(5, Number(o.stars || 0)));
  const sy = o.top === "arc" ? -44 : -56;
  for (let k = 0; k < stars; k += 1) {
    const off = (k - (stars - 1) / 2) * 20;
    layers.push(L(`st${k}`, "poly", { sides: 5, inner: 0.42, fill: c.accent, stroke: c.secondary, stroke_width: 1, scale: 0.1, x: off, y: sy + Math.abs(off) * 0.25 }));
  }
  if (emblem) layers.push({ ...emblem, id: "emblem", x: 0, y: o.ribbon ? -6 : 0, scale: Math.min(Number(emblem.scale || 1), o.ribbon ? 0.62 : 0.78) });
  else layers.push(L("emblem", "text", { text: String(info.initials || info.abbreviation || "FC").slice(0, 3), font: o.font || "block", fill: c.neutral, stroke: c.secondary, stroke_width: 3, size: String(info.initials || info.abbreviation || "FC").length > 2 ? 40 : 50, y: o.ribbon ? -4 : 2, fx: { shadow: { color: "#000000", dx: 2, dy: 3, blur: 1.5, opacity: 0.45 } } }));
  if (o.ribbon) {
    layers.push(L("ribbon", "ribbon", { text: String(info.nickname || info.name || "HOCKEY CLUB").toUpperCase().slice(0, 20), style: "swallow", width: 168, height: 30, bend: 10, fill: c.secondary, stroke: c.neutral, stroke_width: 2, tail: c.accent, text_color: c.neutral, font: o.font || "block", y: 44 }));
  }
  if (o.year) layers.push(L("year", "text", { text: `EST ${info.year || 2026}`, font: "athletic", size: 11, spacing: 2, fill: c.neutral, y: o.ribbon ? 72 : 56 }));
  return { shape: frame, layers: layers.slice(0, 24) };
}

/** Presets: broad starting directions, all editable afterwards. */
export function crestPreset(kind, colors, initials = "FC", info = {}) {
  const c = colors || {};
  const base = (shape, fill, stroke, sw = 6) => ({ id: "base", kind: "shape", shape, fill, stroke, stroke_width: sw, x: 0, y: 0, scale: 1, rotation: 0, visible: true });
  const txt = (fill, stroke, font = "block", y = 0, scale = 1) => ({ id: "mark", kind: "text", text: initials, fill, stroke, stroke_width: 2, font, x: 0, y, scale, rotation: 0, visible: true });
  switch (kind) {
    case "heritage":
      return { shape: "shield", layers: [base("shield", c.primary, c.secondary), { ...base("shield", "none", c.accent, 3), id: "inner", scale: 0.82 }, txt(c.neutral, c.secondary, "serif", 6)] };
    case "minimal":
      return { shape: "circle", layers: [base("circle", c.primary, "none", 0), txt(c.neutral, "none", "rounded", 2, 0.9)] };
    case "arena":
      return { shape: "hexagon", layers: [base("hexagon", c.secondary, c.primary, 8), { id: "sym", kind: "symbol", symbol: "bolt", fill: c.primary, stroke: c.accent, stroke_width: 3, x: 0, y: -2, scale: 1.1, rotation: 0, visible: true }] };
    case "vintage":
      return { shape: "roundel", layers: [base("roundel", c.primary, c.neutral, 4), { id: "sym", kind: "symbol", symbol: "star", fill: c.secondary, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 0.6, rotation: 0, visible: true }] };
    case "geometric":
      return { shape: "diamond", layers: [base("diamond", c.primary, c.accent, 5), { id: "band", kind: "stripe", fill: c.secondary, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1, rotation: -30, visible: true }, txt(c.neutral, c.primary, "condensed", 0, 0.8)] };
    case "alternate":
      return { shape: "banner", layers: [base("banner", c.secondary, c.primary, 6), { id: "sym", kind: "symbol", symbol: "sticks", fill: c.primary, stroke: "none", stroke_width: 0, x: 0, y: -6, scale: 1, rotation: 0, visible: true }] };
    case "ringed": {
      const city = String(info.city || info.nickname || "HOCKEY CLUB").toUpperCase().slice(0, 18);
      return { shape: "circle", layers: [base("circle", c.primary, c.secondary, 8), { ...base("circle", c.neutral, "none", 0), id: "core", scale: 0.66 },
        { id: "ring1", kind: "arc", text: city, arc: "top", radius: 72, size: 17, font: "block", fill: c.neutral, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1, rotation: 0, visible: true },
        { id: "ring2", kind: "arc", text: `EST \u2022 ${info.year || 2026}`, arc: "bottom", radius: 72, size: 14, font: "block", fill: c.accent, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1, rotation: 0, visible: true },
        txt(c.primary, c.secondary, "block", 0, 0.75)] };
    }
    case "monogram":
      return { shape: "octagon", layers: [base("octagon", c.secondary, c.accent, 7), { ...base("octagon", "none", c.neutral, 3), id: "inner", scale: 0.84 },
        { id: "band", kind: "stripe", fill: c.primary, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1.4, rotation: 0, visible: true }, txt(c.neutral, c.primary, "serif", 0, 1.1)] };
    case "badge":
      return { shape: "chevron", layers: [base("chevron", c.primary, c.secondary, 7), { id: "sym", kind: "symbol", symbol: "star", fill: c.accent, stroke: c.secondary, stroke_width: 3, x: 0, y: -18, scale: 0.75, rotation: 0, visible: true },
        txt(c.neutral, c.secondary, "athletic", 34, 0.62)] };
    case "puck":
      return { shape: "puck", layers: [base("puck", c.secondary, c.accent, 6), { id: "band", kind: "stripe", fill: c.primary, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 2.2, rotation: 0, visible: true }, txt(c.neutral, c.secondary, "condensed", 0, 0.9)] };
    case "laurel":
      return badgeKit({ frame: "circle", top: "arc", laurels: true, stars: 3, ribbon: true, year: false }, c, { ...info, initials });
    case "pro":
      return { shape: "heater", layers: [{ ...base("heater", c.primary, c.neutral, 5), grad: { to: c.secondary, angle: 90 }, outlines: [{ color: c.secondary, width: 4 }], fx: { bevel: 3 } },
        { ...txt(c.neutral, c.secondary, "cartoon", -2, 1), warp: "arch", bend: 14, size: 54, outlines: [{ color: c.accent, width: 3 }], fx: { shadow: { color: "#000000", dx: 2, dy: 4, blur: 1, opacity: 0.5 } } }] };
    default:
      return null;
  }
}

export const CREST_PRESETS = [
  { id: "heritage", label: "Traditional heritage" },
  { id: "minimal", label: "Modern minimalist" },
  { id: "arena", label: "Aggressive arena" },
  { id: "vintage", label: "Vintage revival" },
  { id: "geometric", label: "Geometric contemporary" },
  { id: "alternate", label: "Classic alternate" },
  { id: "ringed", label: "Ringed roundel" },
  { id: "monogram", label: "Monogram" },
  { id: "badge", label: "Chevron badge" },
  { id: "puck", label: "Puck mark" },
  { id: "laurel", label: "Laurel badge" },
  { id: "pro", label: "Pro sports finish" },
];

/** WCAG contrast ratio, mirrors the backend check so the UI warns before saving. */
export function contrastRatio(a, b) {
  const lum = (hex) => {
    const m = /^#([0-9a-f]{6})$/i.exec(String(hex || ""));
    if (!m) return 0;
    const c = [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16) / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const la = lum(a);
  const lb = lum(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** Legibility checks for the logo maker: tiny text, low-contrast neighbours, crowding. */
export function crestChecks(crest) {
  const layers = (crest?.layers || []).filter((L) => L && L.visible !== false && !L.cut);
  const out = [];
  layers.forEach((L, i) => {
    if (L.kind === "text" || L.kind === "arc" || L.kind === "ribbon") {
      const size = L.kind === "arc" ? num(L.size, 16) : L.kind === "ribbon" ? num(L.size, 16) : num(L.size, 0) || textSizeAuto(L.text);
      const eff = size * num(L.scale, 1) * Math.min(num(L.sx, 1), num(L.sy, 1));
      if (eff < 11) out.push({ level: "warn", text: `“${String(L.text || "").slice(0, 14)}” is ${r1(eff)} units tall: it disappears on a helmet decal (keep it above 11).` });
    }
    if (i > 0 && HEX.test(String(L.fill || "")) && !L.grad) {
      const below = [...layers.slice(0, i)].reverse().find((B) => HEX.test(String(B.fill || "")));
      if (below && contrastRatio(L.fill, below.fill) < 1.35 && !(HEX.test(String(L.stroke || "")) && num(L.stroke_width, 0) > 0)) {
        out.push({ level: "warn", text: `Layer ${i + 1} blends into the layer under it (contrast ${contrastRatio(L.fill, below.fill).toFixed(2)}:1). Add an outline or change a colour.` });
      }
    }
  });
  const colours = new Set();
  layers.forEach((L) => {
    [L.fill, L.stroke, L.grad?.to, ...(L.outlines || []).map((o) => o?.color)].forEach((c) => { if (HEX.test(String(c || ""))) colours.add(String(c).toUpperCase()); });
  });
  if (colours.size > 6) out.push({ level: "info", text: `${colours.size} colours in use. Pro marks usually stay at 3 to 5 so they print and embroider cleanly.` });
  if (layers.length > 18) out.push({ level: "info", text: `${layers.length} layers: busy marks lose detail at small sizes.` });
  if (!out.length) out.push({ level: "ok", text: "Reads well at every size." });
  return out;
}
