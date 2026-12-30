import * as THREE from "three";
import { sheet } from "./sheet";

/* The sweater is real cloth: a net of points held at the shoulders that falls, swings and creases over the
   body under it. The body is an ellipse at every height, plus his two thighs. Units are feet. */

const G = -30; const DT = 1 / 60;

export class Sweater {
  /** geometry = the tube the sweater is cut from (y 0 to 1), cols+1 points round, rows+1 up. */
  constructor(geometry, material, cols, rows, length, girth, held = 0) {
    // the body's two radii by height, looked up instead of worked out for every point
    this.ra = new Float32Array(129); this.rb = new Float32Array(129);
    for (let i = 0; i <= 128; i += 1) { const [a, b] = girth(-0.1 + (i / 128) * 1.1); this.ra[i] = a; this.rb[i] = b; }
    this.g = geometry; this.cols = cols; this.rows = rows;
    this.cut = geometry.attributes.position.array.slice();
    this.n = (cols + 1) * (rows + 1);
    this.p = new Float32Array(this.n * 3); this.q = new Float32Array(this.n * 3); this.aim = new Float32Array(this.n * 3);
    geometry.attributes.position.setUsage(THREE.DynamicDrawUsage);
    this.mesh = new THREE.Mesh(geometry, material); this.mesh.frustumCulled = false; this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    const at = (c, r) => r * (cols + 1) + ((c + cols) % cols);
    const pairs = [];
    const link = (a, b, give, slack) => {
      const d = Math.hypot(this.cut[a * 3] - this.cut[b * 3], (this.cut[a * 3 + 1] - this.cut[b * 3 + 1]) * length, this.cut[a * 3 + 2] - this.cut[b * 3 + 2]);
      pairs.push([a, b, d * slack, give]);
    };
    for (let r = 0; r <= rows; r += 1) for (let c = 0; c < cols; c += 1) {
      const low = 1 - r / rows;
      link(at(c, r), at(c + 1, r), 0.95, 1.02 + 0.07 * low);
      if (r < rows) { link(at(c, r), at(c, r + 1), 0.95, 1.05); link(at(c, r), at(c + 1, r + 1), 0.35, 1.04); link(at(c + 1, r), at(c, r + 1), 0.35, 1.04); }
      link(at(c, r), at(c + 2, r), 0.1, 1.02); if (r < rows - 1) link(at(c, r), at(c, r + 2), 0.1, 1.03);
    }
    this.ia = Int32Array.from(pairs, (k) => k[0]); this.ib = Int32Array.from(pairs, (k) => k[1]); this.len = Float32Array.from(pairs, (k) => k[2]); this.give = Float32Array.from(pairs, (k) => k[3]);
    // held by the collar and the shoulder pads, free from the ribs down
    this.hold = new Float32Array(rows + 1).map((_, r) => { const y = r / rows; return y > 0.8 ? 1 : y > 0.62 ? 0.1 + 0.5 * ((y - 0.62) / 0.18) ** 2 : held; });
    this.fresh = true; this.owed = 0;
  }

  /** The body under it: origin at the hem line, its three axes, its height, and the thighs as [a, b, radius]. */
  pose(origin, side, up, front, tall, legs) {
    this.o = origin; this.s = side; this.u = up; this.f = front; this.tall = tall; this.legs = legs;
    const { cut, aim } = this;
    for (let i = 0; i < this.n; i += 1) {
      const x = cut[i * 3]; const y = cut[i * 3 + 1] * tall; const z = cut[i * 3 + 2];
      aim[i * 3] = origin.x + side.x * x + up.x * y + front.x * z; aim[i * 3 + 1] = origin.y + side.y * x + up.y * y + front.y * z; aim[i * 3 + 2] = origin.z + side.z * x + up.z * y + front.z * z;
    }
    if (this.fresh) { this.p.set(aim); this.q.set(aim); this.fresh = false; for (let k = 0; k < 45; k += 1) this.step(); }
  }

  run(dt) {
    this.owed = Math.min(2 * DT, this.owed + dt);
    while (this.owed >= DT) { this.step(); this.owed -= DT; }
    const out = this.g.attributes.position.array; out.set(this.p);
    const w = this.cols + 1;
    for (let r = 0; r <= this.rows; r += 1) for (let k = 0; k < 3; k += 1) out[(r * w + this.cols) * 3 + k] = out[r * w * 3 + k];
    this.g.attributes.position.needsUpdate = true;
    this.g.computeVertexNormals();
    const n = this.g.attributes.normal;
    for (let r = 0; r <= this.rows; r += 1) {
      const a = r * w; const b = a + this.cols; const x = n.getX(a) + n.getX(b); const y = n.getY(a) + n.getY(b); const z = n.getZ(a) + n.getZ(b); const l = Math.hypot(x, y, z) || 1;
      n.setXYZ(a, x / l, y / l, z / l); n.setXYZ(b, x / l, y / l, z / l);
    }
  }

  step() {
    const { p, q, aim, ia, ib, len, give, cols, rows, hold } = this; const w = cols + 1;
    for (let r = 0; r <= rows; r += 1) for (let c = 0; c < cols; c += 1) {
      const i = (r * w + c) * 3; const h = hold[r];
      for (let k = 0; k < 3; k += 1) {
        const v = Math.max(-0.4, Math.min(0.4, (p[i + k] - q[i + k]) * 0.94));
        q[i + k] = p[i + k]; p[i + k] += v + (k === 1 ? G * DT * DT : 0);
        p[i + k] += (aim[i + k] - p[i + k]) * h;
      }
    }
    for (let it = 0; it < 7; it += 1) {
      for (let m = 0; m < ia.length; m += 1) {
        const a = ia[m] * 3; const b = ib[m] * 3;
        const x = p[b] - p[a]; const y = p[b + 1] - p[a + 1]; const z = p[b + 2] - p[a + 2];
        const d = Math.sqrt(x * x + y * y + z * z) || 1e-6; const k = (0.5 * give[m] * (d - len[m])) / d;
        p[a] += x * k; p[a + 1] += y * k; p[a + 2] += z * k; p[b] -= x * k; p[b + 1] -= y * k; p[b + 2] -= z * k;
      }
      if (it % 3 === 0) this.body();
    }
    for (let r = rows; r >= 0 && hold[r] === 1; r -= 1) for (let i = r * w * 3; i < (r * w + cols) * 3; i += 1) p[i] = aim[i];
  }

  /** Nothing passes into him. */
  body() {
    const { p, o, s, u, f, tall, cols, rows } = this; const w = cols + 1;
    for (let r = 0; r <= rows; r += 1) for (let c = 0; c < cols; c += 1) {
      const i = (r * w + c) * 3; const x = p[i] - o.x; const y = p[i + 1] - o.y; const z = p[i + 2] - o.z;
      const h = (x * u.x + y * u.y + z * u.z) / tall;
      if (h > -0.1 && h < 1) {
        const a = x * s.x + y * s.y + z * s.z; const b = x * f.x + y * f.y + z * f.z;
        const k0 = Math.round(((h + 0.1) / 1.1) * 128); const ea = a / this.ra[k0]; const eb = b / this.rb[k0]; const m2 = ea * ea + eb * eb;
        if (m2 < 1) { const m = Math.sqrt(m2); const k = 1 / Math.max(0.05, m) - 1; p[i] += (s.x * a + f.x * b) * k; p[i + 1] += (s.y * a + f.y * b) * k; p[i + 2] += (s.z * a + f.z * b) * k; }
      }
      for (const [A, B, R] of this.legs) {
        const bx = B.x - A.x; const by = B.y - A.y; const bz = B.z - A.z;
        const t = Math.max(0, Math.min(1, ((p[i] - A.x) * bx + (p[i + 1] - A.y) * by + (p[i + 2] - A.z) * bz) / (bx * bx + by * by + bz * bz)));
        const dx = p[i] - A.x - bx * t; const dy = p[i + 1] - A.y - by * t; const dz = p[i + 2] - A.z - bz * t; const dd = dx * dx + dy * dy + dz * dz;
        if (dd < R * R && dd > 1e-8) { const d = Math.sqrt(dd); const k = (R - d) / d; p[i] += dx * k; p[i + 1] += dy * k; p[i + 2] += dz * k; }
      }
    }
  }
}

const maps = {};
/** Creases and knit as a normal map. Drawn once: long soft folds, sharper short ones, then the holes of the mesh. */
export function clothNormals(kind) {
  if (maps[kind]) return maps[kind];
  const S = 1024; const h = new Float32Array(S * S);
  let seed = kind === "arm" ? 91 : 17; const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const folds = kind === "arm" ? 74 : kind === "leg" ? 26 : 46;
  for (let k = 0; k < folds; k += 1) {
    const cx = rnd() * S; const cy = rnd() * S; const near = kind === "arm" ? Math.max(Math.exp(-(((cy / S - 0.5) / 0.14) ** 2)), Math.exp(-(((cy / S - 0.9) / 0.09) ** 2)), 0.3) : 0.35 + 0.65 * (cy / S);
    const long = (90 + rnd() * 190) * (kind === "arm" ? 0.8 : 1); const thin = 9 + rnd() * 20;
    const ang = (rnd() - 0.5) * (kind === "arm" ? 0.9 : 2.2) + (kind === "arm" ? 0 : (cx / S - 0.5) * 1.2); const bow = (rnd() - 0.5) * 0.006;
    const c = Math.cos(ang); const s = Math.sin(ang); const amp = (0.5 + rnd()) * thin * 0.3 * near; const R = Math.ceil(long * 1.7);
    for (let y = Math.max(0, Math.floor(cy - R)); y < Math.min(S, cy + R); y += 1) for (let dx = -R; dx < R; dx += 1) {
      const dy = y - cy; const a = dx * c + dy * s; const b = -dx * s + dy * c + bow * a * a;
      if (Math.abs(b) > thin * 2.6 || Math.abs(a) > R) continue;
      h[y * S + ((Math.floor(cx + dx) + S) % S)] += amp * Math.exp(-((a / long) ** 2)) * Math.exp(-((b / thin) ** 2));
    }
  }
  const im = new ImageData(S, S);
  for (let y = 0; y < S; y += 1) for (let x = 0; x < S; x += 1) {
    const at = (a, b) => h[Math.max(0, Math.min(S - 1, b)) * S + ((a + S) % S)];
    const hole = (a, b) => { const v = ((a + (Math.floor(b / 5) % 2) * 3) % 6) - 2.5; const q = (b % 5) - 2; return v * v + q * q < 2.4 ? -0.32 : 0; };
    const nx = (at(x - 1, y) - at(x + 1, y)) * 1.15 + (hole(x + S - 1, y) - hole(x + 1, y)) * 0.8; const ny = (at(x, y + 1) - at(x, y - 1)) * 1.15 + (hole(x, y + 1) - hole(x, y + S - 1)) * 0.8;
    const l = Math.hypot(nx, ny, 1); const i = (y * S + x) * 4;
    im.data[i] = (nx / l * 0.5 + 0.5) * 255; im.data[i + 1] = (ny / l * 0.5 + 0.5) * 255; im.data[i + 2] = (1 / l * 0.5 + 0.5) * 255; im.data[i + 3] = 255;
  }
  const cv = sheet(S, S); cv.getContext("2d").putImageData(im, 0, 0);
  maps[kind] = cv;
  return cv;
}
