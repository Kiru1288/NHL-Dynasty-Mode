import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

/* Shapes for the full-body player: cloth that hangs and folds, limbs that bend in one piece, and gear. */

export const box = (w, h, d, r = 0.05) => new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2.05, h / 2.05, d / 2.05));

/** A closed tube along y, 0 to 1. rows = [height, radius x, radius z]. fold(a, y) adds cloth. */
export function shell(rows, seg, fold, centred = false, n = 44) {
  const pos = []; const uv = []; const idx = [];
  const at = (y) => {
    let k = 0; while (k < rows.length - 2 && rows[k + 1][0] < y) k += 1;
    const [y0, a0, b0] = rows[k]; const [y1, a1, b1] = rows[k + 1];
    const t = Math.max(0, Math.min(1, (y - y0) / (y1 - y0 || 1)));
    const p = rows[Math.max(0, k - 1)]; const q = rows[Math.min(rows.length - 1, k + 2)];
    const cr = (a, b, c, d) => 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t * t * t);
    return [cr(p[1], a0, a1, q[1]), cr(p[2], b0, b1, q[2])];
  };
  const lo = rows[0][0]; const hi = rows[rows.length - 1][0];
  for (let j = 0; j <= n; j += 1) {
    const y = lo + ((hi - lo) * j) / n; const [rx, rz] = at(y);
    for (let i = 0; i <= seg; i += 1) {
      const a = (i / seg) * Math.PI * 2 - Math.PI / 2;
      const f = 1 + (fold ? fold(a, y) : 0);
      const c = Math.cos(a); const s = Math.sin(a);
      pos.push(Math.sign(s) * Math.abs(s) ** 0.88 * rx * f, y, Math.sign(c) * Math.abs(c) ** 0.88 * rz * f);
      // the body is wider than the drawing: keep the middle of each side true, so a crest stays round
      const half = i / seg < 0.5 || i === seg / 2 ? 0 : 0.5; const q = (i / seg - half - 0.25) * 4;
      uv.push(centred ? half + 0.25 + 0.25 * (q * 1.5 - 0.5 * q ** 3) : i / seg, (y - lo) / (hi - lo));
    }
  }
  for (let j = 0; j < n; j += 1) for (let i = 0; i < seg; i += 1) { const a = j * (seg + 1) + i; const b = a + seg + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx); g.computeVertexNormals(); seam(g, seg, n);
  return g;
}

/** The first and last column are the same line on the body: give them one normal. */
function seam(g, seg, rows) {
  const n = g.attributes.normal;
  for (let j = 0; j <= rows; j += 1) {
    const a = j * (seg + 1); const b = a + seg;
    let x = n.getX(a) + n.getX(b); let y = n.getY(a) + n.getY(b); let z = n.getZ(a) + n.getZ(b);
    const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l;
    n.setXYZ(a, x, y, z); n.setXYZ(b, x, y, z);
  }
}

const P = new THREE.Vector3(); const T = new THREE.Vector3(); const X = new THREE.Vector3(); const Z = new THREE.Vector3(); const A = new THREE.Vector3(); const B = new THREE.Vector3();

/** An arm or a leg in one piece: a sleeve that follows shoulder, elbow and wrist and rounds the corner. */
export class Limb {
  constructor(material, radius, { seg = 22, rows = 30, bend = 0.3, fold = null } = {}) {
    this.seg = seg; this.rows = rows; this.radius = radius; this.bend = bend; this.fold = fold;
    const g = new THREE.BufferGeometry(); const uv = []; const idx = [];
    for (let j = 0; j <= rows; j += 1) for (let i = 0; i <= seg; i += 1) uv.push(1 - i / seg, 1 - j / rows);
    for (let j = 0; j < rows; j += 1) for (let i = 0; i < seg; i += 1) { const a = j * (seg + 1) + i; const b = a + seg + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array((rows + 1) * (seg + 1) * 3), 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
    this.geometry = g; this.mesh = new THREE.Mesh(g, material); this.mesh.frustumCulled = false; this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    this.ring = Array.from({ length: seg + 1 }, (_, i) => { const a = (i / seg) * Math.PI * 2 - Math.PI / 2; return [Math.sin(a), Math.cos(a), a]; });
  }

  /** a, joint, b in space; out = the way the outside of the limb faces. */
  set(a, j, b, out) {
    const { rows, seg, bend } = this; const pos = this.geometry.attributes.position.array;
    const l1 = a.distanceTo(j); const l2 = j.distanceTo(b); const cut = l1 / (l1 + l2);
    const crook = Math.max(0, Math.min(1, 1 - (A.subVectors(j, a).normalize().dot(B.subVectors(b, j).normalize()) + 1) / 2));
    const u0 = cut - bend * 0.5; const u1 = cut + bend * 0.5;
    const place = (u, to) => {
      const line = (q, v) => (q <= cut ? v.lerpVectors(a, j, q / cut) : v.lerpVectors(j, b, (q - cut) / (1 - cut)));
      if (u <= u0 || u >= u1) return line(u, to);
      const t = (u - u0) / (u1 - u0);
      line(u0, A); line(u1, B);
      return to.set(0, 0, 0).addScaledVector(A, (1 - t) * (1 - t)).addScaledVector(j, 2 * t * (1 - t)).addScaledVector(B, t * t);
    };
    const p0 = new THREE.Vector3(); let k = 0;
    for (let r = 0; r <= rows; r += 1) {
      const u = r / rows;
      place(Math.max(0, u - 0.012), p0); place(Math.min(1, u + 0.012), T); T.sub(p0).normalize();
      place(u, P);
      Z.copy(out).addScaledVector(T, -out.dot(T)); if (Z.lengthSq() < 1e-3) Z.set(0, 0, 1).addScaledVector(T, -T.z); Z.normalize();
      X.crossVectors(T, Z);
      const R = this.radius(u);
      for (let i = 0; i <= seg; i += 1) {
        const [s, c, ang] = this.ring[i];
        const q = R * (1 + (this.fold ? this.fold(ang, u, crook) : 0));
        pos[k] = P.x + (X.x * s + Z.x * c) * q; pos[k + 1] = P.y + (X.y * s + Z.y * c) * q; pos[k + 2] = P.z + (X.z * s + Z.z * c) * q; k += 3;
      }
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.computeVertexNormals(); seam(this.geometry, seg, rows);
  }
}

/** The hockey helmet, cut around the head it sits on: open over the face, down behind the ears. */
export function helmetShell(head, grow = 0.075, drop = 1) {
  const seg = 56; const rows = 18; const pos = []; const idx = []; const uv = [];
  const top = Math.min(head.topY, 0.575) + grow * 0.7; const mid = head.eyeY + 0.1; const rx = Math.max(head.half, 0.34) * 1.03 + grow; const rz = 0.45 + grow * 0.7;
  const edge = (a) => {
    const d = Math.abs(a) * 57.3;
    const s = (p, q) => { const t = Math.max(0, Math.min(1, (d - p) / (q - p))); return t * t * (3 - 2 * t); };
    return head.eyeY + 0.15 - s(52, 74) * 0.2 * drop + s(80, 92) * 0.04 - s(104, 128) * 0.17 * drop;
  };
  for (let j = 0; j <= rows; j += 1) for (let i = 0; i <= seg; i += 1) {
    const a = (i / seg) * Math.PI * 2 - Math.PI; const e = edge(a); const t = j / rows;
    const y = e + (top - e) * Math.sin(t * Math.PI / 2);
    const k = y <= mid ? 1 - Math.max(0, mid - y) * 0.16 : Math.sqrt(Math.max(0, 1 - ((y - mid) / (top - mid)) ** 2.7));
    const ridge = 1 + 0.05 * Math.exp(-(((Math.abs(a) - 0.42) / 0.09) ** 2)) * Math.sin(t * Math.PI) - 0.035 * Math.exp(-(((Math.abs(a) - 0.75) / 0.1) ** 2)) * Math.sin(t * Math.PI);
    const c = Math.cos(a); const z = Math.sign(c) * Math.abs(c) ** 0.9;
    pos.push(Math.sin(a) * rx * k * ridge, y, z * rz * k * ridge - 0.02); uv.push(i / seg, t);
  }
  for (let j = 0; j < rows; j += 1) for (let i = 0; i < seg; i += 1) { const a = j * (seg + 1) + i; const b = a + seg + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); seam(g, seg, rows);
  return { geometry: g, rx, rz, top, brow: edge(0) };
}

/** Stick blade with a curve in it. Runs along +z from the heel. */
export function bladeShape(tall, long, hook, thick = 0.05) {
  const g = new THREE.BoxGeometry(thick, tall, long, 1, 3, 12); const p = g.attributes.position;
  for (let i = 0; i < p.count; i += 1) {
    const t = p.getZ(i) / long + 0.5; const y = p.getY(i);
    p.setX(i, p.getX(i) + hook * t * t);
    p.setY(i, y * (1 - 0.3 * Math.max(0, t - 0.75) * 4 * (y > 0 ? 1 : 0.3)) + t * t * 0.03);
    p.setZ(i, p.getZ(i) + long / 2);
  }
  g.computeVertexNormals();
  return g;
}

/** A soft closed form drawn as slices along z: [z, middle height, half width, half height, squareness]. */
export function loft(rows, seg = 24, n = 26) {
  const pos = []; const idx = []; const L = rows.length - 1;
  const at = (t) => { const k = Math.min(L - 1, Math.floor(t * L)); const q = t * L - k; const s = [rows[Math.max(0, k - 1)], rows[k], rows[k + 1], rows[Math.min(L, k + 2)]]; return rows[0].map((_, i) => { const [a, c, d, e] = s.map((r) => r[i]); return 0.5 * (2 * c + (d - a) * q + (2 * a - 5 * c + 4 * d - e) * q * q + (3 * c - a - 3 * d + e) * q * q * q); }); };
  for (let j = 0; j <= n; j += 1) { const [z, y, w, h, p] = at(j / n); for (let i = 0; i <= seg; i += 1) { const a = (i / seg) * Math.PI * 2; const c = Math.cos(a); const s = Math.sin(a); pos.push(Math.sign(c) * Math.abs(c) ** p * Math.max(0.002, w), y + Math.sign(s) * Math.abs(s) ** p * Math.max(0.002, h), z); } }
  for (let j = 0; j < n; j += 1) for (let i = 0; i < seg; i += 1) { const a = j * (seg + 1) + i; const b = a + seg + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals(); seam(g, seg, n);
  return g;
}

const bell = (v, w) => Math.exp(-((v / w) ** 2));
/** The sweater's collar: a flat knitted band that stands up behind and crosses low at the throat. */
export function collarShape(r) {
  const A = 64; const ring = [[0.05, -0.05], [0.052, 0.0], [0.034, 0.05], [0.004, 0.085], [-0.02, 0.092], [-0.034, 0.07], [-0.03, 0.0], [-0.024, -0.06]]; const pos = []; const idx = [];
  for (let i = 0; i <= A; i += 1) { const a = (i / A) * Math.PI * 2 - Math.PI; const front = bell(a, 0.42); const back = bell(Math.abs(a) - Math.PI, 1.1); ring.forEach(([o, y]) => { const q = r + o - y * 0.35 + front * 0.045; const yy = y * (1 + back * 0.35) - front * 0.13 + back * 0.03; pos.push(Math.sin(a) * q, yy, Math.cos(a) * q * 0.96); }); }
  const n = ring.length; for (let i = 0; i < A; i += 1) for (let j = 0; j < n - 1; j += 1) { const a = i * n + j; const b = a + n; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(pos.flatMap((_, i) => (i % 3 ? [] : [(i / 3 / n) * 0.6, (i / 3) % n])), 2)); g.setIndex(idx); g.computeVertexNormals(); return g.rotateX(-Math.PI / 2);
}

/** A neck with its two long muscles, the hollow between them and an Adam's apple. y runs 0 to 1. */
export function neckShape(r) {
  const g = new THREE.CylinderGeometry(1, 1, 1, 40, 14, true).rotateY(Math.PI).translate(0, 0.5, 0); const p = g.attributes.position;
  for (let i = 0; i < p.count; i += 1) {
    const y = p.getY(i); const a = Math.atan2(p.getX(i), p.getZ(i)); const m = 0.2 + (1 - y) * -0.06 + y * 0.95;
    const w = r * (1.12 - 0.2 * bell(y - 0.62, 0.4) + 0.16 * bell(y, 0.25)); const cord = 0.022 * bell(Math.abs(a) - m, 0.24) * (1 - y * 0.5) - 0.012 * bell(a, 0.14) * bell(y, 0.35); const apple = 0.028 * bell(a, 0.16) * bell(y - 0.56, 0.11);
    p.setXYZ(i, Math.sin(a) * (w + cord), y, Math.cos(a) * (w * 1.02 + cord + apple));
  }
  g.computeVertexNormals(); return g;
}
