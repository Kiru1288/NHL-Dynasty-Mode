import * as THREE from "three";
import { bladeShape, helmetShell, loft, shell } from "../figure/bodyParts";
import { drawSleeve, drawTorso } from "../legacy/UniformStudio3D";
import { pack, rgb, rigOf } from "./pixelSkaters";

/* The players on the live rink as real 3D men: club sweater with crest, name and number, gear, and each man's own
   face under the visor. Everybody is drawn in one go onto a hidden sheet, each in his own corner of it; the rink
   then cuts the men out and places them in its usual painter's order, so nets, boards and the puck still cover them
   properly. Poses come from the same skeletons as the pixel players, eased from one to the next. */

const CELL = 256; const GRID = 8; const FACE = 128; const FGRID = 8;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const css = (n) => new THREE.Color(((n & 255) / 255), ((n >> 8) & 255) / 255, ((n >> 16) & 255) / 255).convertSRGBToLinear();
const canvas = (w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };

/* ---------- shapes, in feet ---------- */
/** Several shapes in one, each moved into place. */
function join(list) {
  const pos = []; const nor = []; const uv = []; const idx = [];
  list.forEach((g0) => { const g = g0; if (!g.attributes.normal) g.computeVertexNormals(); const o = pos.length / 3; const { position: p, normal: n, uv: t } = g.attributes; for (let i = 0; i < p.count; i += 1) { pos.push(p.getX(i), p.getY(i), p.getZ(i)); nor.push(n.getX(i), n.getY(i), n.getZ(i)); uv.push(t ? t.getX(i) : 0, t ? t.getY(i) : 0); } if (g.index) for (let i = 0; i < g.index.count; i += 1) idx.push(o + g.index.getX(i)); else for (let i = 0; i < p.count; i += 1) idx.push(o + i); });
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); return g;
}
const ball = (r, sx = 1, sy = 1, sz = 1) => new THREE.SphereGeometry(r, 14, 10).scale(sx, sy, sz);
/** Move the picture of a shape into its part of a man's square on the sheet: [x, y, w, h], y up, 0 to 1. */
const patch = (g, [x, y, w, h]) => { const t = g.attributes.uv; for (let i = 0; i < t.count; i += 1) t.setXY(i, x + Math.min(0.995, Math.max(0.005, t.getX(i))) * w, y + Math.min(0.99, Math.max(0.01, t.getY(i))) * h); return g; };
const TORSO = [0, 0.375, 1, 0.625]; const ARM = [0, 0.19, 0.5, 0.18]; const ARM_R = [0.5, 0.19, 0.5, 0.18]; const SOCK = [0, 0.01, 0.5, 0.17];
const lay = (g, from, to) => { const t = g.attributes.uv; for (let i = 0; i < t.count; i += 1) t.setY(i, from + t.getY(i) * (to - from)); return g; };

/** A head whose front is his picture, seen straight on (the same framing as figure/studio.js). */
function headShape() {
  const T = (rows, y) => { let k = 0; while (k < rows.length - 2 && rows[k + 1][0] < y) k += 1; const [a, p] = rows[k]; const [b, q] = rows[k + 1]; let t = Math.max(0, Math.min(1, (y - a) / (b - a))); t = t * t * (3 - 2 * t); return p + (q - p) * t; };
  const wide = [[-0.42, 0.02], [-0.385, 0.11], [-0.33, 0.185], [-0.2, 0.255], [-0.05, 0.295], [0.12, 0.312], [0.3, 0.3], [0.45, 0.235], [0.55, 0.12], [0.59, 0.01]];
  const front = [[-0.42, 0.2], [-0.385, 0.3], [-0.33, 0.335], [-0.25, 0.33], [-0.18, 0.345], [-0.03, 0.335], [0.07, 0.31], [0.13, 0.345], [0.3, 0.33], [0.45, 0.24], [0.55, 0.1], [0.59, 0]];
  const back = [[-0.42, 0.02], [-0.3, 0.1], [-0.1, 0.27], [0.1, 0.38], [0.3, 0.38], [0.45, 0.28], [0.55, 0.12], [0.59, 0]];
  const pos = []; const uv = []; const idx = []; const W = 28; const H = 24;
  for (let j = 0; j <= H; j += 1) { const y = -0.42 + (1.01 * j) / H; for (let i = 0; i <= W; i += 1) { const a = (i / W) * Math.PI * 2 - Math.PI; const s = Math.sin(a); const c = Math.cos(a); const x = Math.sign(s) * Math.abs(s) ** 0.85 * T(wide, y); let z = Math.sign(c) * Math.abs(c) ** 0.8 * (c > 0 ? T(front, y) : T(back, y)); if (c > 0) z += 0.1 * Math.exp(-((x / 0.05) ** 2)) * Math.exp(-(((y + 0.085) / 0.075) ** 2)); pos.push(x, y, z); const k = 6.6 / (6.6 - Math.max(0, z)) / 1.457; uv.push(0.5 + x * 0.97 * k, 0.5 + (y + 0.01) * k); } }
  for (let j = 0; j < H; j += 1) for (let i = 0; i < W; i += 1) { const a = j * (W + 1) + i; const b = a + W + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
const HEAD = 1.62;                                   // his head in feet for one studio unit: a little big, so faces read from the stands
/** A mask: a shell round the face with an opening, and the cage as a second shape. */
function maskShape() {
  const g = headShape(); const p = g.attributes.position; const idx = []; const n = g.attributes.normal; for (let i = 0; i < p.count; i += 1) { const y = p.getY(i); const low = y < -0.2 ? 0.05 : 0; p.setXYZ(i, p.getX(i) + n.getX(i) * 0.085, y + n.getY(i) * 0.07 - low, p.getZ(i) + n.getZ(i) * 0.1 - 0.1 * Math.exp(-((p.getX(i) / 0.05) ** 2)) * Math.exp(-(((y + 0.085) / 0.075) ** 2))); }
  for (let i = 0; i < g.index.count; i += 3) { const t = [0, 1, 2].map((k) => g.index.getX(i + k)); const c = [0, 1, 2].map((k) => t.reduce((s, v) => s + p.getComponent(v, k), 0) / 3); if (c[2] > 0.1 && (Math.abs(c[0]) / 0.25) ** 2.6 + (Math.abs(c[1] + 0.02) / 0.23) ** 2.6 < 1) continue; idx.push(...t); }
  g.setIndex(idx); g.computeVertexNormals(); return g;
}
const bar = (a, b, r = 0.012) => { const d = b.clone().sub(a); return new THREE.CylinderGeometry(r, r, d.length(), 5, 1).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), d.clone().normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2); };
function cageShape() {
  const at = (x, y) => V(x, y, 0.47 - x * x * 1.7 - (y + 0.02) ** 2 * 0.6); const out = [];
  [-0.18, -0.09, 0, 0.075, 0.16].forEach((y) => { for (let k = -3; k < 3; k += 1) out.push(bar(at(k * 0.085, y), at((k + 1) * 0.085, y))); });
  [-0.17, -0.06, 0.06, 0.17].forEach((x) => { for (let k = 0; k < 4; k += 1) out.push(bar(at(x, -0.24 + k * 0.115), at(x, -0.24 + (k + 1) * 0.115))); });
  return join(out);
}
function visorShape() {
  const pos = []; const idx = []; const W = 20; const at = (a, y) => { const t = Math.abs(a); return [Math.sin(a) * 0.375, y - (t > 0.9 ? 0 : 0.02 * Math.cos(a)), Math.cos(a) * 0.435]; };
  for (let j = 0; j <= 3; j += 1) for (let i = 0; i <= W; i += 1) { const a = (i / W - 0.5) * 2.5; pos.push(...at(a, 0.22 - (j / 3) * (0.21 - 0.05 * Math.abs(a)))); }
  for (let j = 0; j < 3; j += 1) for (let i = 0; i < W; i += 1) { const a = j * (W + 1) + i; const b = a + W + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(new Array((pos.length / 3) * 2).fill(0), 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
const tube = (r0, r1, mid = 0, seg = 14, squash = 1) => shell([[0, r0, r0 * squash], [0.33, (r0 * 2 + r1) / 3 + mid, ((r0 * 2 + r1) / 3 + mid) * squash], [0.7, (r0 + r1 * 2) / 3 + mid * 0.6, ((r0 + r1 * 2) / 3 + mid * 0.6) * squash], [1, r1, r1 * squash]], seg, null, false, 8);

function shapes() {
  const boot = join([loft([[-0.36, 0.3, 0.1, 0.12, 0.8], [-0.3, 0.34, 0.16, 0.24, 0.8], [-0.05, 0.38, 0.17, 0.3, 0.8], [0.18, 0.26, 0.165, 0.17, 0.8], [0.5, 0.2, 0.17, 0.12, 0.8], [0.66, 0.18, 0.08, 0.06, 0.8]], 12, 12), new THREE.CylinderGeometry(0.2, 0.18, 0.4, 12).translate(0, 0.62, -0.1)]);
  const steel = join([new THREE.BoxGeometry(0.05, 0.1, 1.02).translate(0, 0.03, 0.12), new THREE.BoxGeometry(0.09, 0.1, 0.2).translate(0, 0.1, -0.22), new THREE.BoxGeometry(0.09, 0.1, 0.24).translate(0, 0.1, 0.38)]);
  const glove = join([loft([[-0.42, 0, 0.2, 0.2, 0.7], [-0.36, 0, 0.27, 0.25, 0.7], [-0.12, 0, 0.22, 0.21, 0.7], [0.06, 0, 0.25, 0.22, 0.6], [0.26, -0.03, 0.22, 0.18, 0.6], [0.32, -0.04, 0.1, 0.1, 0.7]], 12, 12), ball(0.1, 1, 1, 1.7).translate(0.21, 0, 0.1)]);
  const torso = patch(shell([[-0.42, 0.66, 0.5], [-0.3, 0.72, 0.56], [0, 0.72, 0.56], [0.35, 0.74, 0.58], [0.62, 0.86, 0.61], [0.86, 0.95, 0.58], [1.02, 0.86, 0.5], [1.14, 0.58, 0.4], [1.24, 0.34, 0.32], [1.27, 0.24, 0.24]], 30, null, true, 22), TORSO);
  const cap = (g) => lay(g, 0.96, 0.99);
  const S = {
    torso: ["cloth", torso],
    armTopL: ["cloth", patch(join([lay(tube(0.42, 0.33, 0.02), 1, 0.52), cap(ball(0.43, 1, 0.95, 1))]), ARM)],
    armLowL: ["cloth", patch(join([lay(tube(0.33, 0.27, 0.015), 0.52, 0.03), lay(ball(0.33), 0.5, 0.53)]), ARM)],
    armTopR: ["cloth", patch(join([lay(tube(0.42, 0.33, 0.02), 1, 0.52), cap(ball(0.43, 1, 0.95, 1))]), ARM_R)],
    armLowR: ["cloth", patch(join([lay(tube(0.33, 0.27, 0.015), 0.52, 0.03), lay(ball(0.33), 0.5, 0.53)]), ARM_R)],
    shin: ["cloth", patch(join([lay(tube(0.33, 0.21, 0.035, 14, 1.08), 1, 0), lay(ball(0.33), 0.94, 0.98)]), SOCK)],
    pad: ["cloth", patch(join([lay(new THREE.BoxGeometry(0.88, 1, 0.3, 1, 4, 1).translate(0, 0.5, 0.16), 0, 1), lay(ball(0.42, 1.05, 0.7, 0.55).translate(0, 0, 0.1), 0.9, 0.98), lay(new THREE.BoxGeometry(0.84, 0.18, 0.62).translate(0, 1.0, 0.36), 0, 0.1)]), [0.5, 0.01, 0.5, 0.17])],
    hips: ["plain", loft([[-0.5, 0, 0.3, 0.3, 0.8], [-0.42, 0, 0.6, 0.44, 0.8], [0, 0, 0.7, 0.5, 0.8], [0.35, 0, 0.66, 0.48, 0.8], [0.45, 0, 0.3, 0.3, 0.8]], 18, 12).rotateX(-Math.PI / 2)],
    thigh: ["plain", join([tube(0.46, 0.43, 0.03), ball(0.46)])],
    kneeCap: ["plain", ball(0.36, 1, 1.05, 1)],
    glove: ["plain", glove],
    boot: ["plain", boot],
    steel: ["plain", steel],
    helmet: ["gloss", helmetShell({ topY: 0.575, eyeY: 0.085, half: 0.3 }, 0.055, 0.8).geometry],
    visor: ["glass", visorShape()],
    neck: ["plain", new THREE.CylinderGeometry(0.27, 0.32, 0.5, 14).translate(0, 0, 0)],
    shaft: ["plain", new THREE.BoxGeometry(0.085, 1, 0.12).translate(0, 0.5, 0)],
    blade: ["plain", bladeShape(0.24, 1.02, 0.12, 0.09)],
    mask: ["gloss", maskShape()],
    cage: ["plain", cageShape()],
    trap: ["plain", join([ball(0.56, 1, 1.08, 0.34).translate(0, 0.04, 0), ball(0.16, 1, 1.5, 1).translate(0.42, 0.16, 0.12), new THREE.BoxGeometry(0.62, 0.55, 0.32).translate(0, -0.6, -0.04)])],
    block: ["plain", new THREE.BoxGeometry(0.62, 1.05, 0.16).translate(0, -0.05, 0.2)],
    paddle: ["plain", new THREE.BoxGeometry(0.1, 1, 0.3).translate(0, 0.5, 0)],
    head: ["face", headShape()],
  };
  return S;
}

const MOST = 72;
const M = new THREE.Matrix4(); const Q = new THREE.Matrix4(); const X = V(); const Y = V(); const Z = V(); const TMP = V();
const WHITE = new THREE.Color(1, 1, 1);

export class IceMen {
  constructor() {
    this.cv = new OffscreenCanvas(1024, 512);
    this.r = new THREE.WebGLRenderer({ canvas: this.cv, antialias: true, alpha: true, powerPreference: "high-performance" });
    this.r.setClearColor(0, 0); this.r.toneMapping = THREE.NoToneMapping;
    const s = new THREE.Scene(); const key = new THREE.DirectionalLight("#fffaf2", 2.05); key.position.set(-0.55, 1.5, 1.1); const back = new THREE.DirectionalLight("#cfe2ff", 0.9); back.position.set(0.7, 0.8, -1); s.add(new THREE.HemisphereLight("#f3f7ff", "#8790b4", 1.45), key, back);
    this.scene = s; this.cam = new THREE.OrthographicCamera(0, 1, 0, -1, -4000, 4000);
    const sheetOf = (n) => { const c = canvas(n, n); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return { c, x: c.getContext("2d"), t, at: 0, dirty: false }; };
    this.cloth = sheetOf(CELL * GRID); this.faces = sheetOf(FACE * FGRID);
    const cellular = (m, n) => { m.onBeforeCompile = (sh) => { sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute vec2 cell;").replace("#include <uv_vertex>", `#include <uv_vertex>\nvMapUv = (uv + vec2(cell.x, ${(n - 1).toFixed(1)} - cell.y)) / ${n.toFixed(1)};`); }; return m; };
    const mats = {
      cloth: cellular(new THREE.MeshLambertMaterial({ map: this.cloth.t }), GRID), face: cellular(new THREE.MeshLambertMaterial({ map: this.faces.t }), FGRID),
      plain: new THREE.MeshLambertMaterial({ side: THREE.DoubleSide }), gloss: new THREE.MeshPhongMaterial({ shininess: 70, specular: "#777777", side: THREE.DoubleSide }), glass: new THREE.MeshPhongMaterial({ color: "#5b6c86", transparent: true, opacity: 0.32, shininess: 120, specular: "#ffffff", side: THREE.DoubleSide, depthWrite: false }),
    };
    this.parts = {}; Object.entries(shapes()).forEach(([k, [m, g]]) => {
      const mesh = new THREE.InstancedMesh(g, mats[m], MOST * 2); mesh.frustumCulled = false; mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage); mesh.setColorAt(0, WHITE); mesh.renderOrder = m === "glass" ? 5 : 0;
      if (m === "cloth" || m === "face") { mesh.cell = new THREE.InstancedBufferAttribute(new Float32Array(MOST * 4), 2).setUsage(THREE.DynamicDrawUsage); g.setAttribute("cell", mesh.cell); }
      s.add(mesh); this.parts[k] = mesh;
    });
    this.men = new Map(); this.slots = new Map(); this.free = Array.from({ length: GRID * GRID }, (_, i) => i); this.looks = new Map(); this.freeFace = Array.from({ length: FGRID * FGRID }, (_, i) => i); this.crests = {}; this.n = 0; this.asked = [];
    this.r.compile(s, this.cam);
  }

  dispose() { Object.values(this.parts).forEach((p) => { p.geometry.dispose(); p.dispose(); }); this.cloth.t.dispose(); this.faces.t.dispose(); this.r.dispose(); this.r.forceContextLoss?.(); }

  /* ---------- clothes and faces ---------- */
  setCrest(side, img) { this.crests[side] = img; this.slots.forEach((v, k) => { if (v.side === side) { this.free.push(v.i); this.slots.delete(k); } }); }

  dressed(id, kit, info) {
    const key = `${id}|${kit.key}|${info.number ?? ""}|${info.name || ""}`; let s = this.slots.get(key);
    if (s) { s.used = this.n; return s.i; }
    if (!this.free.length) { let old = null; this.slots.forEach((v, k) => { if (!old || v.used < old[1].used) old = [k, v]; }); this.slots.delete(old[0]); this.free.push(old[1].i); }
    s = { i: this.free.pop(), used: this.n, side: info.side }; this.slots.set(key, s); this.sew(s.i, kit, info); return s.i;
  }

  sew(i, kit, info) {
    const { x } = this.cloth; const ox = (i % GRID) * CELL; const oy = Math.floor(i / GRID) * CELL; const col = (t) => `rgb(${t[1] & 255},${(t[1] >> 8) & 255},${(t[1] >> 16) & 255})`; const put = (c, [a, b, w, h]) => x.drawImage(c, ox + a * CELL, oy + (1 - b - h) * CELL, w * CELL, h * CELL);
    x.save(); x.beginPath(); x.rect(ox, oy, CELL, CELL); x.clip(); x.fillStyle = col(kit.jersey); x.fillRect(ox, oy, CELL, CELL); x.imageSmoothingQuality = "high";
    if (kit.zebra) {
      const st = canvas(CELL, 160); const q = st.getContext("2d"); q.fillStyle = "#f6f6f2"; q.fillRect(0, 0, CELL, 160); q.fillStyle = "#16142a"; for (let k = 0; k < CELL; k += 16) q.fillRect(k, 0, 8, 160); put(st, TORSO); q.fillStyle = "#f6f6f2"; q.fillRect(0, 0, CELL, 160); q.fillStyle = "#16142a"; for (let k = 6; k < 160; k += 26) q.fillRect(0, k, CELL, 13); if (kit.band) { q.fillStyle = col(kit.band); q.fillRect(0, 34, CELL, 22); } put(st, ARM); put(st, ARM_R);
    } else if (kit.uniform) {
      const prev = { name: String(info.name || "").split(" ").slice(1).join(" ") || info.name || "", number: String(info.number ?? "") }; const crest = this.crests[info.side] || null;
      try { const big = canvas(768, 480); drawTorso(big, kit.uniform, prev, crest, null); put(big, TORSO); const sl = canvas(384, 192); drawSleeve(sl, kit.uniform, prev, null, null, "l"); put(sl, ARM); drawSleeve(sl, kit.uniform, prev, null, null, "r"); put(sl, ARM_R); } catch { /* plain colours will do */ }
    }
    const [sx, sy, sw, sh] = [ox, oy + (1 - SOCK[1] - SOCK[3]) * CELL, SOCK[2] * CELL, SOCK[3] * CELL]; x.fillStyle = col(kit.sock); x.fillRect(sx, sy, sw, sh); if (!kit.zebra) { x.fillStyle = col(kit.stripe); x.fillRect(sx, sy + sh * 0.3, sw, sh * 0.2); x.fillStyle = col(kit.stripe2); x.fillRect(sx, sy + sh * 0.56, sw, sh * 0.1); }
    x.fillStyle = "#f2f3ee"; x.fillRect(sx + sw, sy, sw, sh); x.fillStyle = col(kit.stripe); x.fillRect(sx + sw, sy + sh * 0.12, sw, sh * 0.16); x.fillStyle = col(kit.stripe2); x.fillRect(sx + sw, sy + sh * 0.5, sw, sh * 0.12); x.fillStyle = "rgba(21,17,43,.28)"; for (let k = 1; k < 8; k += 1) x.fillRect(sx + sw + (sw * k) / 8, sy, 1.5, sh);
    x.restore(); this.cloth.dirty = true;
  }

  /** ask(id, info) gives a promise of his head cut out on a clear ground; until it lands he has a plain face. */
  faced(id, info, kit) {
    let f = this.looks.get(id); if (f) { f.used = this.n; return f.i; }
    if (!this.freeFace.length) { let old = null; this.looks.forEach((v, k) => { if (!old || v.used < old[1].used) old = [k, v]; }); this.looks.delete(old[0]); this.freeFace.push(old[1].i); }
    f = { i: this.freeFace.pop(), used: this.n }; this.looks.set(id, f); this.paintFace(f.i, null, info.skin);
    this.asked.push([id, info, kit, f]); return f.i;
  }

  paintFace(i, pic, tone = "#d9a684") {
    const { x } = this.faces; const ox = (i % FGRID) * FACE; const oy = Math.floor(i / FGRID) * FACE; const skin = { fair: "#eec3a2", light: "#e2b08c", medium: "#c98f68", olive: "#b98560", tan: "#a87148", brown: "#7d4f33", deep: "#573722" }[tone] || "#dba986";
    x.save(); x.beginPath(); x.rect(ox, oy, FACE, FACE); x.clip(); x.fillStyle = skin; x.fillRect(ox, oy, FACE, FACE); x.imageSmoothingQuality = "high";
    if (pic) { for (let k = 6; k > 0; k -= 1) { const g = 1 + k * 0.07; x.drawImage(pic, ox - ((g - 1) * FACE) / 2, oy - (g - 1) * FACE * 0.52, FACE * g, FACE * g); } x.drawImage(pic, ox, oy, FACE, FACE); } else { x.fillStyle = "rgba(40,20,14,.75)"; [[0.42, 0.44], [0.58, 0.44]].forEach(([a, b]) => { x.fillRect(ox + a * FACE - 5, oy + b * FACE, 10, 3); }); x.fillStyle = "rgba(120,50,44,.6)"; x.fillRect(ox + FACE * 0.44, oy + FACE * 0.64, FACE * 0.12, 3); }
    x.restore(); this.faces.dirty = true;
  }

  /* ---------- a frame ---------- */
  start() { this.n += 1; this.list = []; }

  /** Ask for a man this frame. rig = {pose, k, hand, reach, bank, build}; face in degrees as seen from the camera; pitch in radians. */
  add(d, rig, yaw, pitch, dt, id) { this.list.push({ d, rig, yaw, pitch, dt, id }); }

  draw() {
    const L = this.list; if (!L.length) return; const counts = {}; Object.keys(this.parts).forEach((k) => { counts[k] = 0; });
    // corners of the sheet, biggest first, along shelves
    const size = (q) => q.d.ppf; L.sort((a, b) => size(b) - size(a)); let W = Math.min(4096, Math.max(1024, this.W || 1024)); const pack2 = (z) => { let x = 0; let y = 0; let row = 0; L.forEach((q) => { const p = size(q) * z; const w = Math.ceil(p * 15) + 2; const h = Math.ceil(p * 13.5) + 2; if (x + w > W) { x = 0; y += row; row = 0; } q.box = [x, y, w, h]; q.z = z; x += w; row = Math.max(row, h); }); return y + row; };
    let z = 1; let H = pack2(z); if (H > 2048) { W = 4096; H = pack2(z); } while (H > 4096 && z > 0.2) { z *= 0.85; H = pack2(z); }
    const hh = Math.max(this.H || 512, Math.ceil(H / 256) * 256); if (W !== this.W || hh !== this.H) { this.W = W; this.H = hh; this.r.setSize(W, hh, false); this.cam.right = W; this.cam.bottom = -hh; this.cam.updateProjectionMatrix(); }
    L.slice(0, MOST).forEach((q) => this.build(q, counts));
    Object.entries(this.parts).forEach(([k, m]) => { m.count = counts[k]; m.visible = counts[k] > 0; if (!counts[k]) return; m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true; if (m.cell) m.cell.needsUpdate = true; });
    const now = performance.now(); [this.cloth, this.faces].forEach((s) => { if (s.dirty && (now - s.at > 350 || !s.at)) { s.dirty = false; s.at = now; s.t.needsUpdate = true; } });
    this.r.render(this.scene, this.cam); this.pic?.close?.(); this.pic = this.cv.transferToImageBitmap();
    L.forEach((q) => { this.men.get(q.id).shot = { box: q.box, z: q.z, foot: q.foot, n: this.n, pic: this.pic }; });
    if (this.n % 600 === 0) this.men.forEach((m, k) => { if (this.n - m.seen > 600) this.men.delete(k); });
  }

  build(q, counts) {
    const { d, rig, pitch, dt, id } = q; const { kit, info } = d; const goalie = rig.goalie; let m = this.men.get(id); if (!m) { m = {}; this.men.set(id, m); }
    // ease every joint towards where the pose wants it, so nothing jumps from drawing to drawing
    const want = rigOf(rig); const flat = want.flat; const jump = !m.now || m.goalie !== goalie || this.n - (m.seen || 0) > 20 || m.now.length !== flat.length; m.goalie = goalie;
    if (jump) { m.now = flat.slice(); m.yaw = q.yaw; m.bank = want.bank; m.stick = want.stick ? 1 : 0; } else { const e = 1 - Math.exp(-Math.min(0.06, dt) * (rig.quick ? 26 : 17)); for (let i = 0; i < flat.length; i += 1) m.now[i] += (flat[i] - m.now[i]) * e; const t = ((((q.yaw - m.yaw) % 360) + 540) % 360) - 180; m.yaw += t * (1 - Math.exp(-Math.min(0.06, dt) * 16)); m.bank += (want.bank - m.bank) * (1 - Math.exp(-Math.min(0.06, dt) * 9)); }
    m.seen = this.n; const J = (i) => V(m.now[i * 3 + 1] * want.flip + m.bank * m.now[i * 3 + 2] * 0.17, m.now[i * 3 + 2] * want.tall, m.now[i * 3]);
    const p = d.ppf * q.z; const foot = [q.box[0] + q.box[2] / 2, q.box[1] + q.box[3] - p * 3.6]; q.foot = foot;
    const base = new THREE.Matrix4().makeTranslation(foot[0], -foot[1], 0).multiply(Q.makeScale(p, p, p)).multiply(Q.makeRotationX(pitch)).multiply(new THREE.Matrix4().makeRotationY(((90 - m.yaw) * Math.PI) / 180));
    // the same man on the bench and on the ice
    const who = String(id).replace(/^(bench|box)/, ""); const cloth = this.dressed(who, kit, info); const face = this.faced(who, info, kit); const c = m.kit === kit ? m.c : (m.kit = kit, m.c = { pants: css(kit.trousers || kit.pants[1]), helmet: css(kit.helmet[1]), glove: css((kit.glove || kit.jersey)[1]), skate: css(kit.skate[1]), steel: css(kit.steel[1]), stick: css(kit.stick[1]), tape: css(kit.blade[1]), stripe: css(kit.stripe[1]), pad: css(kit.pad[1]), skin: css(pack(rgb({ fair: "#e6b795", light: "#d9a37d", medium: "#bd8159", olive: "#ab7850", tan: "#9a643d", brown: "#70452b", deep: "#4c2f1c" }[info.skin] || "#d9a37d"))) });
    const put = (part, mat, color, cell) => { const g = this.parts[part]; const i = counts[part]; if (i >= MOST * 2) return; counts[part] = i + 1; g.setMatrixAt(i, Q.multiplyMatrices(base, mat)); g.setColorAt(i, color || WHITE); if (g.cell) g.cell.setXY(i, cell % (part === "head" ? FGRID : GRID), Math.floor(cell / (part === "head" ? FGRID : GRID))); };
    const turned = (o, up, ahead, sx = 1, sy = 1, sz = 1) => { Y.copy(up).normalize(); Z.copy(ahead).addScaledVector(Y, -ahead.dot(Y)); if (Z.lengthSq() < 1e-5) Z.set(Y.y, -Y.x, 0.01); Z.normalize(); X.crossVectors(Y, Z); return M.makeBasis(X.multiplyScalar(sx), Y.multiplyScalar(sy), Z.multiplyScalar(sz)).setPosition(o); };
    const limb = (part, a, b, color, cell, ahead, fat = 1, extra = 0) => { TMP.subVectors(b, a); const l = TMP.length() + extra; put(part, turned(a, TMP, ahead, fat, l, fat), color, cell); };
    const F = V(0, 0, 1); const hip = J(0); const chest = J(1); const head = J(2); const spine = chest.clone().sub(hip); const bw = want.wide;
    const side = V(want.tilt || 0, 0, 0); const ahead = V(0, 0, 1).addScaledVector(side, 1);
    // legs
    const legs = [3, 4].map(J); const knees = goalie ? [5, 6].map(J) : null;
    legs.forEach((ft, i) => {
      const s = i ? -1 : 1; const h = hip.clone().add(V(s * 0.36, -0.02, 0)); const kn = knees ? knees[i] : bend(h, ft.clone().add(V(0, 0.55, 0)), 1.42, 1.42, F.clone().add(V(s * 0.14, 0, 0))); const an = ft.clone().add(V(0, goalie ? 0.2 : 0.58, 0));
      limb("thigh", h, kn, c.pants, 0, F, bw * (goalie ? 1.1 : 0.96), goalie ? 0 : -0.1);
      const toe = want.turn ? V(-1, 0, 0.12) : V(s * 0.12, 0, 1);
      if (goalie) { limb("pad", kn.clone().add(V(0, 0.32, 0.1)), an.clone().add(V(0, -0.15, 0.1)), null, cloth, want.down ? V(0, 0.25, 1) : F, 1); } else limb("shin", kn, an, null, cloth, F, 1);
      const lift = Math.max(0, ft.y); const up = V(0, 1, 0).addScaledVector(toe, lift * 0.55); put("boot", turned(ft.clone().add(V(0, 0.12, 0)), up, toe), c.skate); put("steel", turned(ft.clone().add(V(0, 0.02, 0)), up, toe), c.steel);
    });
    put("hips", turned(hip.clone().add(V(0, 0.02, 0)), spine, ahead, bw, 1, 1), c.pants);
    put("torso", turned(hip, spine, ahead, bw, spine.length(), 1.04), null, cloth);
    // arms
    const long = 1.28; const S = spine.clone().normalize(); const sh = [1, -1].map((s) => chest.clone().add(V(s * 0.84 * bw, 0, 0)).addScaledVector(S, 0.04)); const hands = goalie ? [7, 8].map(J) : want.lefty ? [5, 6].map(J) : [6, 5].map(J);
    const wrists = [];
    [0, 1].forEach((i) => {
      const s = i ? -1 : 1; const h = hands[i]; TMP.subVectors(h, sh[i]); if (TMP.length() > long * 2 - 0.02) h.copy(sh[i]).addScaledVector(TMP.normalize(), long * 2 - 0.02); const el = bend(sh[i], h, long, long, V(s * 0.75, -0.75, -0.55)); limb(i ? "armTopR" : "armTopL", sh[i], el, null, cloth, F, bw); limb(i ? "armLowR" : "armLowL", el, h, null, cloth, F, 1, -0.22); wrists.push([el, h]);
    });
    // stick, hands
    const grip = want.grip; if (m.now.length > grip * 3 && want.stick) {
      const bl = J(grip); const top = goalie ? hands[1].clone() : J(6); const dir = bl.clone().sub(top); const len = dir.length();
      if (goalie) { const mid = top.clone().addScaledVector(dir, 0.35); limb("shaft", top.clone().addScaledVector(dir, -0.35), mid, c.stick, 0, F); limb("paddle", mid, bl, c.pad, 0, F); } else if (len > 0.3) limb("shaft", top.clone().addScaledVector(dir, -0.12), bl, c.stick, 0, F);
      const out = goalie ? V(1, 0, 0.25) : J(grip + 1).sub(bl); put("blade", turned(bl.clone().add(V(0, 0.02, 0)), V(0, 1, 0), out, 1, goalie ? 1.35 : 1, goalie ? 1.25 : 1), c.tape);
    }
    if (goalie) {
      const [[e0, h0], [e1, h1]] = wrists; put("trap", turned(h0.clone().add(V(0, 0.1, 0.12)), h0.clone().sub(e0).add(V(0, 0.4, 0)), F), c.glove); put("block", turned(h1, V(0, 1, 0).addScaledVector(h1.clone().sub(e1), 0.3), F), c.pad);
    } else wrists.forEach(([el, h]) => { put("glove", gloveAt(el, h), kit.glove && !rig.bare ? c.glove : c.skin); });
    // head: he looks where he is going, not at the ice
    const neck = head.clone().sub(chest); put("neck", turned(chest.clone().addScaledVector(neck, 0.5), neck, F), c.skin);
    const look = V(neck.x * 0.3, want.down ? 0.1 : 0.26, 1); const hd = head.clone().add(V(0, 0.16, 0.06)); const hm = new THREE.Matrix4().copy(turned(hd, V(neck.x * 0.25, 1, 0.12), look, HEAD, HEAD, HEAD));
    put("head", hm, null, face); if (goalie) { put("mask", hm, c.helmet); put("cage", hm, c.steel); } else { put("helmet", hm, c.helmet); if (!kit.zebra) put("visor", hm, null); }
  }

  /** Put a man on the picture. cut = the height under which he is hidden (bench, penalty box), in screen pixels, or null. */
  paint(c, d, id, cut = null) {
    const s = this.men.get(id)?.shot; if (!s || this.n - s.n > 1 || s.pic !== this.pic) return false; const [bx, by, bw, bh] = s.box; const k = 1 / s.z; const x = Math.round(d.footX - (s.foot[0] - bx) * k); const y = Math.round(d.footY - (s.foot[1] - by) * k); let h = bh; if (cut !== null) h = Math.min(h, (cut - y) / k); if (h <= 1) return true;
    c.drawImage(this.pic, bx, by, bw, h, x, y, bw * k, h * k); return true;
  }
}

const gm = new THREE.Matrix4();
function gloveAt(el, h) { const z = h.clone().sub(el).normalize(); const x = V(0, 1, 0).cross(z); if (x.lengthSq() < 1e-4) x.set(1, 0, 0); x.normalize(); const y = z.clone().cross(x); return gm.makeBasis(x, y, z).setPosition(h); }
/** The joint between a and b when the two bones have a set length, bent towards `way`. */
function bend(a, b, l1, l2, way) {
  const d = b.clone().sub(a); const L = Math.max(0.05, d.length()); const n = d.divideScalar(L); const s = Math.min(L, l1 + l2 - 0.01); const t = (l1 * l1 - l2 * l2 + s * s) / (2 * s); const out = Math.sqrt(Math.max(0.0004, l1 * l1 - t * t)); const w = way.clone().addScaledVector(n, -way.dot(n)).normalize();
  return a.clone().addScaledVector(n, (t * L) / s).addScaledVector(w, Math.min(out, 0.95));
}
