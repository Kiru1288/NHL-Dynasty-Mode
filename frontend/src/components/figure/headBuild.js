import * as THREE from "three";
import { AVERAGE, carry, plan, onMap, sculpt, someone, straighten } from "./sculpt";
import { paintSkin, rgb } from "./skin";
import { photoHair, wear } from "./photoHair";
import { eyeFromPhoto, findEars, outline, skinPicture, wholePhoto, skinSpots, unlit } from "./photoSkin";
import { drawnHair, growBeard, growHair, readHair } from "./hair";
import { wornHair } from "./people";
import { sheet as draw } from "./sheet";

/* Puts the head together: skin, eyes, teeth, ears, hair, beard. */

export const K = 0.264;                                     // pupil to pupil, in the size the body is built in
export const EYE = [0, 0.07, 0.31];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

/** Hair: light from behind only glows a little through it. */
function strandy(m) {
  m.onBeforeCompile = (s) => { s.fragmentShader = s.fragmentShader.replace("#include <lights_physical_pars_fragment>", THREE.ShaderChunk.lights_physical_pars_fragment.replace("vec3 irradiance = dotNL * directLight.color;", "vec3 irradiance = ( dot( geometryViewDir, directLight.direction ) < 0.0 ? 0.3 : 1.0 ) * dotNL * directLight.color;")); };
  m.customProgramCacheKey = () => "strandy1"; return m;
}
/** Skin lets light in: the edge of a shadow turns red and soft instead of grey. */
function flesh(m) {
  m.onBeforeCompile = (s) => {
    const over = "float over = dot( geometryViewDir, directLight.direction ) < 0.0 ? smoothstep( 0.55, 0.2, dot( geometryNormal, geometryViewDir ) ) : 1.0;";   // light from behind him only catches his edge, never the far side of his nose
    s.fragmentShader = s.fragmentShader.replace("#include <lights_physical_pars_fragment>", THREE.ShaderChunk.lights_physical_pars_fragment
      .replace("vec3 irradiance = dotNL * directLight.color;", `${over} vec3 irradiance = over * dotNL * directLight.color;`)
      .replace("vec3 ccIrradiance = dotNLcc * directLight.color;", "vec3 ccIrradiance = over * dotNLcc * directLight.color;")
      .replace("reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseContribution );", "vec3 soak = vec3( 0.24, 0.12, 0.08 ); vec3 lit = clamp( ( vec3( dot( geometryNormal, directLight.direction ) ) + soak ) / ( 1.0 + soak ), 0.0, 1.0 ); reflectedLight.directDiffuse += over * ( lit * lit * ( 3.0 - 2.0 * lit ) * 0.25 + lit * 0.75 ) * directLight.color * BRDF_Lambert( material.diffuseContribution );"));
  };
  m.customProgramCacheKey = () => "flesh4";
  return m;
}

function tex(cv, srgb = true) { const t = new THREE.CanvasTexture(cv); if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; }

/** One lock of hair in each of four lanes, thin at the ends. */
let locks = null;
function lockPicture() {
  if (locks) return locks;
  let s = 19; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  locks = draw(512, 256, (x, w, h) => { x.fillStyle = "#000"; x.fillRect(0, 0, w, h); x.lineCap = "round"; const L = w / 4;
    for (let k = 0; k < 4; k += 1) for (let i = 0; i < 24; i += 1) { const a = L * (k + 0.1 + 0.8 * r()); const e = L * (k + 0.5) + (a - L * (k + 0.5)) * (0.35 + r() * 0.6); const end = h * (0.72 + r() * 0.28); const v = Math.round(150 + r() * 105); x.strokeStyle = `rgb(${v},${v},${v})`; x.lineWidth = 2.2 + r() * 2.6; x.beginPath(); x.moveTo(a, 0); x.bezierCurveTo(a + (r() - 0.5) * 16, h * 0.35, e + (r() - 0.5) * 14, h * 0.6, e, end); x.stroke(); } });
  return locks;
}

let lines1 = null;
const strandBump = () => { if (!lines1) lines1 = draw(512, 256, (x, w, h) => { x.fillStyle = "#666"; x.fillRect(0, 0, w, h); let s = 5; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; }; for (let i = 0; i < 1500; i += 1) { const a = r() * w; const v = Math.round(r() * 255); x.globalAlpha = 0.5; x.strokeStyle = `rgb(${v},${v},${v})`; x.lineWidth = 1 + r() * 2; x.beginPath(); x.moveTo(a, r() * h - 60); x.quadraticCurveTo(a + (r() - 0.5) * 20, h / 2, a + (r() - 0.5) * 12, h * r() + 90); x.stroke(); } }); return lines1; };

/** An eyeball: wet white with fine veins, his own iris, the dark ring round it, the lid's shadow on top. */
function eyePicture(iris, ir, r) {
  return draw(512, 512, (x, w) => {
    const c = w / 2; const px = (w / Math.PI) * 1.0; const R = Math.asin(clamp(ir / r, 0, 0.9)) * px; let s = 11; const rn = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
    const g = x.createRadialGradient(c, c, R, c, c, w * 0.36); g.addColorStop(0, "#c2bab4"); g.addColorStop(0.5, "#b0a39c"); g.addColorStop(1, "#a07468"); x.fillStyle = g; x.fillRect(0, 0, w, w);
    x.strokeStyle = "#b5564c"; for (let i = 0; i < 34; i += 1) { const a = rn() * 6.3; x.globalAlpha = 0.05 + rn() * 0.13; x.lineWidth = 0.6 + rn(); x.beginPath(); x.moveTo(c + Math.cos(a) * w * 0.34, c + Math.sin(a) * w * 0.34); const b = a + (rn() - 0.5) * 0.4; x.quadraticCurveTo(c + Math.cos(b) * w * 0.25, c + Math.sin(b) * w * 0.25, c + Math.cos(a) * R * 1.35, c + Math.sin(a) * R * 1.35); x.stroke(); }
    x.globalAlpha = 1; const [q0, q1, q2] = iris; const col = (k) => `rgb(${[q0, q1, q2].map((v) => Math.round(clamp(v * k, 0, 255))).join()})`;
    const ig = x.createRadialGradient(c, c, R * 0.3, c, c, R * 1.05); ig.addColorStop(0, col(0.9)); ig.addColorStop(0.55, col(0.95)); ig.addColorStop(0.82, col(0.6)); ig.addColorStop(0.95, col(0.3)); ig.addColorStop(1, `rgba(${Math.round(q0 * 0.3)},${Math.round(q1 * 0.3)},${Math.round(q2 * 0.3)},0)`); x.fillStyle = ig; x.beginPath(); x.arc(c, c, R * 1.05, 0, 7); x.fill();
    for (let i = 0; i < 130; i += 1) { const a = rn() * 6.3; x.globalAlpha = 0.1 + rn() * 0.28; x.strokeStyle = rn() > 0.5 ? col(1.7) : col(0.45); x.lineWidth = 0.7 + rn() * 1.2; x.beginPath(); x.moveTo(c + Math.cos(a) * R * 0.42, c + Math.sin(a) * R * 0.42); x.lineTo(c + Math.cos(a + 0.05) * R * (0.7 + rn() * 0.2), c + Math.sin(a + 0.05) * R * (0.7 + rn() * 0.2)); x.stroke(); }
    x.globalAlpha = 1; x.fillStyle = "#070608"; x.beginPath(); x.arc(c, c, R * 0.4, 0, 7); x.fill();
    const lid = x.createLinearGradient(0, c - w * 0.2, 0, c + w * 0.06); lid.addColorStop(0, "rgba(24,10,10,.92)"); lid.addColorStop(0.5, "rgba(24,10,10,.66)"); lid.addColorStop(1, "rgba(24,10,10,0)"); x.fillStyle = lid; x.fillRect(0, 0, w, c + w * 0.06);
  });
}
/** His eye colour, off the photo: the ring between pupil and white. */
function irisColour(photo, points) {
  const N = photo.width; const d = photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data; const got = [];
  [[468, 469], [473, 474]].forEach(([c, e]) => { const [cx, cy] = points[c]; const r = [0, 1, 2, 3].reduce((t, k) => t + Math.hypot(points[e + k][0] - cx, points[e + k][1] - cy) / 4, 0); for (let a = 0; a < 6.28; a += 0.2) for (const q of [0.5, 0.62, 0.74]) { if (Math.sin(a) < -0.45) continue; const i = (Math.round((cy + Math.sin(a) * r * q) * N) * N + Math.round((cx + Math.cos(a) * r * q) * N)) * 4; got.push([d[i], d[i + 1], d[i + 2]]); } });
  got.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]); const m = got.slice(Math.floor(got.length * 0.3), Math.ceil(got.length * 0.7)); const v = [0, 1, 2].map((k) => m.reduce((t, c) => t + c[k], 0) / m.length); const l = (v[0] + v[1] + v[2]) / 3;
  return v.map((q) => clamp((l + (q - l) * 1.3) * 0.82, 16, 170));
}

/** Does the photo show teeth between his lips, or a dark gap? */
function whiteTeeth(photo, p) {
  const N = photo.width; const d = photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data; const at = (x, y) => { const i = (Math.round(y * N) * N + Math.round(x * N)) * 4; return (d[i] + d[i + 1] + d[i + 2]) / 3; };
  let best = 0; [[13, 14], [82, 87], [312, 317]].forEach(([a, b]) => { for (const t of [0.35, 0.5, 0.65]) best = Math.max(best, at(p[a][0] + (p[b][0] - p[a][0]) * t, p[a][1] + (p[b][1] - p[a][1]) * t)); }); return best > at(p[50][0], p[50][1]) * 0.92;
}

/** An ear with a rolled rim, an inner fold, a bowl and a lobe. Lies in the y/z plane, facing +x. */
export function earShape() {
  const A = 40; const R = 16; const pos = []; const idx = []; const uv = []; const bell = (v, w) => Math.exp(-((v / w) ** 2));
  const edge = (a) => { const c = Math.cos(a); const s = Math.sin(a); const tall = s > 0 ? 0.375 : 0.36; const wide = c > 0 ? 0.13 : 0.245 * (s > 0 ? 1 : 1 - 0.38 * s * s); return [c * wide, s * tall * (s < 0 ? 1 - 0.0 * c : 1)]; };   // c>0 is towards the face
  for (let j = 0; j <= R; j += 1) for (let i = 0; i <= A; i += 1) {
    const a = (i / A) * Math.PI * 2; const [z, y] = edge(a); const t = j / R; const front = Math.max(0, Math.cos(a)); const low = Math.max(0, -Math.sin(a) - 0.55) / 0.45;
    const rim = bell(t - 0.88, 0.09) * 0.075 * (1 - front * 0.75) * (1 - low); const groove = -0.03 * bell(t - 0.72, 0.08) * (1 - front) * (1 - low); const fold = 0.055 * bell(t - 0.55, 0.1) * (1 - front) * (1 - low * 0.8);
    const bowl = -0.115 * bell(t, 0.36) * (1 - low * 0.7); const lobe = 0.05 * low * bell(t - 0.7, 0.35); const flap = 0.06 * bell(t - 0.62, 0.2) * Math.max(0, front) ** 3 * bell(Math.sin(a) + 0.12, 0.35);
    const slope = -z * t * 0.42;                          // the back of the ear stands off the head
    pos.push(0.05 + rim + groove + fold + bowl + lobe + flap + slope - (t > 0.97 ? 0.04 : 0), y * t, z * t - 0.0); uv.push(0.2, 0.3 + t * 0.02);
  }
  const back = pos.length / 3; for (let j = 0; j <= 3; j += 1) for (let i = 0; i <= A; i += 1) { const [z, y] = edge((i / A) * Math.PI * 2); const t = 1 - j * 0.16; pos.push(0.012 - z * t * 0.42 - j * 0.045, y * t, z * t); uv.push(0.2, 0.3); }
  const strip = (o, n) => { for (let j = 0; j < n; j += 1) for (let i = 0; i < A; i += 1) { const a = o + j * (A + 1) + i; const b = a + A + 1; idx.push(a, a + 1, b, a + 1, b + 1, b); } };
  strip(0, R); strip(back, 3); for (let i = 0; i < A; i += 1) { const a = R * (A + 1) + i; const b = back + i; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}

const buffer = ({ pos, nor, uv, col, idx }) => { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); g.setIndex(idx); return g; };

/** Hollows get less light: nostrils, the corners of the eyes, between the lips. */
function shade(all, nrm, pl) {
  let a = all.map((p, i) => { const near = pl.near[i]; if (!near || !near.length) return 1; const m = [0, 0, 0]; near.forEach((q) => { for (let k = 0; k < 3; k += 1) m[k] += all[q][k] / near.length; }); const d = (m[0] - p[0]) * nrm[i * 3] + (m[1] - p[1]) * nrm[i * 3 + 1] + (m[2] - p[2]) * nrm[i * 3 + 2]; const e = Math.hypot(m[0] - all[near[0]][0], m[1] - all[near[0]][1], m[2] - all[near[0]][2]) + 0.01; return 1 - clamp((d / e) * 2.6, 0, 0.75); });
  for (let k = 0; k < 3; k += 1) { const b = a; a = b.map((v, i) => { const near = pl.near[i]; if (!near || !near.length) return v; let t = 0; near.forEach((q) => { t += b[q]; }); return v * 0.5 + (t / near.length) * 0.5; }); }
  return a;
}

/** The colours either side of his hairline: his forehead as lit, and the hair right above it. */
function hairlineInk(face) {
  const N = face.photo.width; const d = face.photo.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, N, N).data; const p = face.mesh.points;
  const mid = (list) => { if (list.length < 12) return null; const s = list.sort((a, b) => a[0] + a[1] + a[2] - b[0] - b[1] - b[2]).slice(Math.floor(list.length * 0.3), Math.ceil(list.length * 0.7)); return [0, 1, 2].map((k) => s.reduce((t, c) => t + c[k], 0) / s.length); };
  const take = (x0, x1, y0, y1) => { const o = []; for (let y = Math.max(0, Math.round(y0)); y < Math.min(N, y1); y += 1) for (let x = Math.max(0, Math.round(x0)); x < Math.min(N, x1); x += 1) { const i = (y * N + x) * 4; if (d[i + 3] > 250) o.push([d[i], d[i + 1], d[i + 2]]); } return o; };
  const [l, r] = [p[105][0] * N, p[334][0] * N]; const brow = Math.min(p[105][1], p[334][1]) * N; const eyes = Math.abs(p[473][0] - p[468][0]) * N;
  const skin = mid(take(l, r, brow - eyes * 0.32, brow - eyes * 0.12)); const hair = mid(take(l, r, face.top + eyes * 0.08, face.top + eyes * 0.32));
  return skin && hair ? { skin, hair } : null;
}

/** Half the width of his neck just under the jaw, off the outline of the photo. */
function neckOf(face, view) {
  const N = face.photo.width; const y0 = Math.round(face.mesh.points[152][1] * N); let best = 9; for (let y = y0 - 6; y < Math.min(N - 4, y0 + 16); y += 1) if (face.rows[y]) best = Math.min(best, (face.rows[y][1] - face.rows[y][0]) / 2 / N / view.unit);
  return best < 1.5 ? best * 0.97 : 0;
}

/** look.face = what facePhoto or paintedFace worked out. Gives a group in body size, and the sizes the helmet needs. */
export function headFrom(face, { bare = true, still = false } = {}) {
  const pl = plan(); const mesh = face.mesh; const photo = mesh ? face.photo : null; const view = mesh ? straighten(mesh) : null; const traits = face.traits || null;
  let s = (face.seed || 7) >>> 0; const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  for (let i = 0; i < 9; i += 1) rnd();
  const P = view ? view.P : face.P ? face.P : face.seed ? someone(rnd) : AVERAGE;
  if (photo && !face.ink) face.ink = hairlineInk(face);
  const crown = view && face.top ? clamp(((mesh.points[168][1] - (face.top / photo.width)) / view.unit) - 0.24, 1.62, 1.95) : face.crown || 1.8;
  const worn = !photo && face.made?.wig ? wear(face.made.wig, face.hair, P) : null; const head = sculpt(P, { crown }); const skin = paintSkin(head, { photo, view, points: mesh?.points, skin: face.skin, hair: face.hair, traits: traits || (face.bald ? { style: "bald" } : {}), bare, ink: face.ink, flesh: photo ? skinSpots(face) : null, made: face.made ? { ...face.made, cover: worn?.cover, bald: face.bald } : null });
  const own = []; const keep = (x) => { own.push(x); return x; }; const group = new THREE.Group(); group.position.set(...EYE); group.scale.setScalar(K);
  const put = (g, m, shadow = true) => { const o = new THREE.Mesh(keep(g), m); o.castShadow = shadow; o.receiveShadow = true; group.add(o); return o; };

  const nrm = skin.normals; const ao = shade(head.at, nrm, pl); const g = new THREE.BufferGeometry(); const pts = [...head.at, ...pl.twin.map((v) => head.at[v])]; const tint = []; const mouthFrom = pl.holes[2].from;
  pts.forEach((_, i) => { const v = i >= head.at.length ? pl.twin[i - head.at.length] : i; const a = ao[v]; if (v >= mouthFrom) tint.push(0.16, 0.035, 0.035); else if (v >= pl.holes[0].from) tint.push(0.6, 0.3, 0.27); else if (photo && v < pl.face) tint.push(1, 1, 1); else tint.push(a ** 0.7, a, a); });
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3)); g.setAttribute("normal", new THREE.BufferAttribute(nrm, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(pl.uv.flat(), 2)); g.setAttribute("color", new THREE.Float32BufferAttribute(tint, 3)); g.setIndex(pl.idx);
  const map = keep(tex(skin.map)); const bump = keep(tex(skin.bump, false)); map.wrapS = THREE.RepeatWrapping; bump.wrapS = THREE.RepeatWrapping;
  const hide = keep(flesh(new THREE.MeshPhysicalMaterial({ map, bumpMap: bump, bumpScale: 0.9, vertexColors: true, roughness: photo || face.made ? 0.66 : 0.56, clearcoat: photo || face.made ? 0.03 : 0.12, clearcoatRoughness: 0.42, envMapIntensity: 0.75, sheen: photo || face.made ? 0 : 0.12, sheenRoughness: 0.5, sheenColor: new THREE.Color("#ffb59a") })));
  put(g, hide); hide.color.setScalar(0.94);
  const plainHide = keep(flesh(new THREE.MeshPhysicalMaterial({ color: new THREE.Color(...[0, 1, 2].map((k) => [[0.85, -0.7], [-0.85, -0.7], [0.6, 0.3], [-0.6, 0.3]].reduce((t, [x, y]) => t + skin.colour(...onMap([x, y, -0.2]))[k], 0) / 4 / 255 * [0.96, 0.88, 0.87][k])).convertSRGBToLinear(), roughness: 0.55, clearcoat: 0.08, clearcoatRoughness: 0.5, envMapIntensity: 0.7 })));

  // ears and neck of a man with a photo wear the photo's own colours
  const turned = view ? (n) => [0, 1, 2].map((k) => n[0] * view.pose[0][k] + n[1] * view.pose[1][k] + n[2] * view.pose[2][k]) : null;
  const skinMap = photo ? keep(tex(skinPicture(face))) : null; const earHide = photo ? keep(flesh(new THREE.MeshPhysicalMaterial({ map: skinMap, alphaMap: keep(tex(outline(face), false)), alphaTest: 0.5, vertexColors: true, roughness: 0.6, clearcoat: 0.05, envMapIntensity: 0.6 }))) : null;
  const photoHide = photo ? keep(flesh(new THREE.MeshPhysicalMaterial({ map: skinMap, vertexColors: true, roughness: photo || face.made ? 0.66 : 0.56, clearcoat: photo || face.made ? 0.03 : 0.12, clearcoatRoughness: 0.42, envMapIntensity: 0.75, sheen: photo || face.made ? 0 : 0.12, sheenRoughness: 0.5, sheenColor: new THREE.Color("#ffb59a") }))) : null; if (photoHide) photoHide.color.setScalar(0.94);
  const dress = (geo, spot, way) => { const p = geo.attributes.position; const n = geo.attributes.normal; const uv = []; const col = []; for (let i = 0; i < p.count; i += 1) { const q = spot([p.getX(i), p.getY(i), p.getZ(i)]); uv.push(q[0], 1 - q[1]); const w = way([n.getX(i), n.getY(i), n.getZ(i)]); const l = Math.hypot(...w) || 1; col.push(...unlit(w[0] / l, w[1] / l, w[2] / l)); } geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3)); return geo; };

  // eyes
  const iris = photo ? irisColour(photo, mesh.points) : face.made ? rgb(face.made.iris) : rgb((parseInt(face.skin.slice(3, 5), 16) < 135 ? ["#3a2416", "#2c1a10", "#4a2f1c"] : ["#5a3a22", "#56728a", "#5c6b4a", "#3f2a1b", "#64798a"])[Math.floor(rnd() * 100) % (parseInt(face.skin.slice(3, 5), 16) < 135 ? 3 : 5)]);
  const painted = eyePicture(iris, head.eyes[0].ir, head.eyes[0].r); const wetOf = (map, k) => keep(new THREE.MeshPhysicalMaterial({ map: keep(tex(map)), roughness: 0.36 + 0.3 * k, clearcoat: 0.55 - 0.47 * k, clearcoatRoughness: 0.06 + 0.1 * k, envMapIntensity: 0.6 - 0.45 * k }));
  const look = [0, 1].map((k) => (head.eyes[0].look[k] + head.eyes[1].look[k]) / 2);
  const eyeTurn = [-clamp(look[1], -0.3, 0.3), clamp(look[0], -0.3, 0.3)]; const lidsAt = photo ? carry(mesh.points) : null; const plainEye = photo ? null : wetOf(painted, 0);
  const balls = head.eyes.map((e, h) => { const wet = plainEye || wetOf(eyeFromPhoto(face, view, e, eyeTurn, pl.holes[h].loop.map((v) => lidsAt[v]), painted, turned), 1); const b = new THREE.SphereGeometry(e.r, 40, 28); const p = b.attributes.position; const t = b.attributes.uv; for (let i = 0; i < p.count; i += 1) { const x = p.getX(i); const y = p.getY(i); const z = p.getZ(i); const a = Math.acos(clamp(z / e.r, -1, 1)); const q = Math.hypot(x, y) || 1; const out = z > 0 ? 0.011 * clamp(1 - (q / (e.ir * 1.15)) ** 2, 0, 1) : 0; p.setZ(i, z + out); t.setXY(i, 0.5 + (x / q) * a / Math.PI, 0.5 + (y / q) * a / Math.PI); } b.computeVertexNormals(); const o = put(b, wet, false); o.position.set(...e.c); o.rotation.set(-clamp(look[1], -0.3, 0.3), clamp(look[0], -0.3, 0.3), 0); return o; });
  // lashes along the upper lid, and the wet line under the eye
  const lash = { pos: [], nor: [], uv: [], col: [], idx: [] }; const hairInk = rgb(face.hair).map((v) => ((v * 0.35) / 255) ** 2.2);
  pl.holes.slice(0, 2).forEach(({ loop }, h) => { const c = head.eyes[h].c; loop.forEach((v, i) => { const p = head.at[v]; const q = head.at[loop[(i + 1) % loop.length]]; const up = p[1] > c[1] - 0.01; const n = Math.round(up ? 3 : 1); for (let k = 0; k < n; k += 1) { const t = (k + rnd() * 0.8) / n; const b = [0, 1, 2].map((j) => p[j] + (q[j] - p[j]) * t); const side = clamp((b[0] - c[0]) / 0.25, -1, 1); const l = (up ? 0.062 : 0.026) * (photo ? 0.5 : 1) * (0.7 + rnd() * 0.5); const e = [b[0] + side * l * 0.6, b[1] + (up ? 0.55 : -0.5) * l, b[2] + l * 0.75]; const m = [(b[0] + e[0]) / 2, (b[1] + e[1]) / 2 - (up ? 0.25 : -0.1) * l, (b[2] + e[2]) / 2 + 0.1 * l]; const o = lash.pos.length / 3; [[b, 0.0045], [m, 0.0035], [e, 0.0006]].forEach(([w, d]) => { lash.pos.push(w[0] - d, w[1], w[2], w[0] + d, w[1], w[2]); lash.nor.push(0, 0.3, 1, 0, 0.3, 1); lash.uv.push(0, 0, 0, 0); lash.col.push(...hairInk, ...hairInk); }); lash.idx.push(o, o + 1, o + 2, o + 1, o + 3, o + 2, o + 2, o + 3, o + 4, o + 3, o + 5, o + 4); } }); });
  put(buffer(lash), keep(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, side: THREE.DoubleSide })), false);

  // teeth, when he smiles with his mouth open
  if (head.mouth.gape > 0.045 && (photo ? whiteTeeth(photo, mesh.points) : head.mouth.gape > 0.09)) {
    const m = head.mouth; const w = Math.max(0.6, m.wide * 1.25); const teeth = photo ? null : draw(512, 64, (x, W, H) => { x.fillStyle = "#e6ddcf"; x.fillRect(0, 0, W, H); const q = x.createLinearGradient(0, 0, W, 0); q.addColorStop(0, "rgba(60,20,16,.85)"); q.addColorStop(0.25, "rgba(60,20,16,0)"); q.addColorStop(0.75, "rgba(60,20,16,0)"); q.addColorStop(1, "rgba(60,20,16,.85)"); const e = [0, 0.09, 0.2, 0.31, 0.4, 0.5, 0.6, 0.69, 0.8, 0.91, 1]; e.forEach((v) => { x.fillStyle = "rgba(90,50,40,.55)"; x.fillRect(v * W - 1.5, 0, 3, H); x.beginPath(); x.moveTo(v * W - 10, H); x.lineTo(v * W, H - 16); x.lineTo(v * W + 10, H); x.fill(); }); x.fillStyle = q; x.fillRect(0, 0, W, H); x.fillStyle = "rgba(60,20,16,.35)"; x.fillRect(0, 0, W, 10); });
    const t = photo ? keep(tex(wholePhoto(face))) : keep(tex(teeth)); const c = new THREE.CylinderGeometry(w / 2, w / 2 * 0.97, photo ? 0.34 : 0.21, 28, photo ? 8 : 1, true, -1.15, 2.3); const o = put(c, keep(new THREE.MeshPhysicalMaterial({ map: t, vertexColors: !!photo, roughness: 0.25, clearcoat: 0.8, clearcoatRoughness: 0.1, side: THREE.DoubleSide, envMapIntensity: 0.6 })), false);
    const lipTop = head.at[pl.holes[2].loop.reduce((b, v) => (head.at[v][1] > head.at[b][1] ? v : b), pl.holes[2].loop[0])]; o.position.set(m.c[0], lipTop[1] - 0.085, lipTop[2] - 0.075 - w / 2 * 0.85); o.scale.z = 0.85; if (photo) { o.position.y -= 0.065; dress(c, (q) => view.toPhoto([q[0] + o.position.x, q[1] + o.position.y, q[2] * 0.85 + o.position.z]), () => [0, 0.1, 1]); const q = c.attributes.color; for (let i = 0; i < q.count; i += 1) q.setXYZ(i, q.getX(i) * 1.5, q.getY(i) * 1.5, q.getZ(i) * 1.5); }
  }

  // hair
  const facts = photo ? readHair(face, view, head, face.hair) : worn ? worn.facts : face.made ? wornHair(face.made.cut) : drawnHair(traits?.style || "crop", face.seed);
  // ears, set where the jaw ends
  const jaw = [P[234], P[454]]; const ear = keep(earShape()); const found = photo ? findEars(face, view, P) : [null, null]; group.updateMatrixWorld();
  jaw.forEach((q, i) => { const side = i ? 1 : -1; const e = new THREE.Mesh(ear, plainHide); e.castShadow = true; e.receiveShadow = true; const flip = new THREE.Group(); flip.scale.x = side; flip.position.set(q[0] * 1.005 + side * 0.015, -0.27, q[2] - 0.2); flip.rotation.set(0.12, 0, side * -0.09); const want = facts.reach ? facts.reach[i] - Math.abs(q[0]) - 0.065 : 0.17; let turn = 0.05; while (turn < 1 && 0.245 * (0.42 * Math.cos(turn) + Math.sin(turn)) < want) turn += 0.02; e.rotation.y = -turn; flip.add(e);
    if (photo) {
      const f = found[i]; if (f) { const tall = clamp((f.top - f.low) / 0.735, 0.72, 1.12); e.scale.set(1, tall * 1.05, 0.56 + tall / 2); flip.position.y = f.low + 0.36 * tall; turn = 0.05; const outTo = f.out + Math.abs(f.edge) - Math.abs(flip.position.x) - 0.02; while (turn < 1.1 && 0.245 * (0.42 * Math.cos(turn) + Math.sin(turn)) + 0.05 < outTo) turn += 0.02; e.rotation.y = -turn; }
      const g3 = keep(ear.clone()); e.geometry = g3; e.material = earHide; flip.updateMatrixWorld(true); const m = flip.matrix.clone().multiply(e.matrix); const nm = new THREE.Matrix3().getNormalMatrix(m); const a = new THREE.Vector3();
      dress(g3, (q) => view.toPhoto(a.set(...q).applyMatrix4(m).toArray()), (n) => turned(a.set(...n).applyMatrix3(nm).normalize().toArray()));
    }
    group.add(flip); });

  const stats = { thick: facts.off.reduce((a, b) => a + b, 0) / 37, long: facts.long, curl: facts.curl, calm: facts.calm };
  const strands = keep(tex(lockPicture(), false));
  const lockMat = keep(strandy(new THREE.MeshPhysicalMaterial({ alphaMap: strands, vertexColors: true, side: THREE.DoubleSide, alphaTest: 0.62, roughness: 0.5, specularIntensity: 0.3, envMapIntensity: 0.45 })));
  let hairOf = null; if (traits?.style !== "bald" && !face.bald) {
    const real = photo ? photoHair(face, view, head, skin, facts, { cap: !bare, still }) : worn ? photoHair({ photo: worn.photo, worn, hair: face.hair, skin: face.skin }, worn.view, head, skin, facts, { cap: !bare, still }) : null; const eyesOf = view || worn?.view;
    hairOf = real; if (real) {
      const g2 = new THREE.BufferGeometry(); g2.setAttribute("position", new THREE.Float32BufferAttribute(real.pos, 3)); g2.setAttribute("normal", new THREE.Float32BufferAttribute(real.nor, 3)); g2.setAttribute("uv", new THREE.Float32BufferAttribute(real.uv, 2)); g2.setIndex(real.idx);
      const pic = keep(tex(real.picture)); const cut = keep(new THREE.MeshPhysicalMaterial({ specularIntensity: 0.3, map: pic, side: THREE.DoubleSide, alphaTest: 0.5, roughness: 1, envMapIntensity: 0.6 })); const o = put(g2, cut, false); o.receiveShadow = false;
      const soft = keep(cut.clone()); soft.alphaTest = 0.02; soft.transparent = true; soft.depthWrite = false; const ends = new THREE.Mesh(g2, soft); ends.renderOrder = 3; group.add(ends);
    }
    const grown = growHair(head, skin, facts, face.hair, { cap: !bare, seed: face.seed || 3, still, front: real ? eyesOf.towards : null, shown: real && !worn ? (p) => { const q = view.toPhoto(p); const r = photo.width; const x = Math.round(q[0] * r); const y = Math.round(q[1] * r); return y >= 0 && y < r && face.rows[y] ? x > face.rows[y][0] + 1 && x < face.rows[y][1] - 1 : false; } : null });
    const locksOf = put(buffer(grown), lockMat); locksOf.receiveShadow = false; const soft = keep(strandy(lockMat.clone())); soft.alphaTest = 0.04; soft.transparent = true; soft.depthWrite = false; const ends = new THREE.Mesh(locksOf.geometry, soft); ends.renderOrder = 2; group.add(ends);
    if (bare && grown.under) { const lines = keep(tex(strandBump(), false)); lines.wrapS = THREE.RepeatWrapping; lines.wrapT = THREE.RepeatWrapping; put(buffer(grown.under), keep(strandy(new THREE.MeshPhysicalMaterial({ vertexColors: true, bumpMap: lines, bumpScale: 1.2, roughness: 0.7, specularIntensity: 0.4, envMapIntensity: 0.3 })))); }
  }
  const fuzz = growBeard(head, skin, face.hair, { seed: face.seed || 3, brows: !photo, real: photo ? view.towards : null });
  if (fuzz.idx.length) put(buffer(fuzz), keep(new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6, envMapIntensity: 0.5 })), false);

  // the neck: as wide as in the photo at every height, in the photo's colours
  const fitNeck = (geo) => {
    if (!photo) return plainHide;
    const N = photo.width; const w = skinSpots(face); const p = geo.attributes.position; const o0 = view.toPhoto([0, 0, 0]); const spot = ([x, y]) => [o0[0] + ((x - EYE[0]) * view.unit) / K, o0[1] - ((-0.72 + 0.62 * y - EYE[1]) * view.unit) / K]; const mid = mesh.points[152][0];
    const wideAt = (y, q) => { if (y < 1 || y > N - 3 || !face.rows[y]) return 0; let x = face.rows[y][q < 0 ? 0 : 1]; while ((mid * N - x) * q < -4 && Math.max(w[y * N + x], face.loose[y * N + x]) < 0.4) x -= q; return Math.abs(x / N - o0[0]) * (K / view.unit); };
    const chinY = mesh.points[152][1] * N; const u = view.unit * N; const most = (Math.abs(P[172][0]) + Math.abs(P[397][0])) / 2 * K * 1.04;
    const slim = [-1, 1].map((q) => { const all = []; for (let y = Math.round(chinY - 0.15 * u); y < chinY + 0.3 * u; y += 1) { const v = wideAt(y, q); if (v > 0.17) all.push(v); } all.sort((a, b) => a - b); return all.length ? Math.min(most, all[Math.floor(all.length * 0.2)]) : 0; });
    const rows = []; for (let r = 0; r <= 14; r += 1) { const y = Math.round(spot([0, r / 14])[1] * N); rows.push([-1, 1].map((q, h) => (y > chinY + 0.45 * u ? Math.max(slim[h], Math.min(slim[h] * 1.35, wideAt(y, q))) : slim[h]))); }
    const base = []; for (let r = 0; r <= 14; r += 1) { let m = 0; for (let i = 0; i < p.count; i += 1) if (Math.abs(p.getY(i) - r / 14) < 0.01) m = Math.max(m, Math.abs(p.getX(i))); base.push(m); }
    const grow = [0, 1].map((h) => { const near = (r) => { for (let k = 0; k < 15; k += 1) for (const q of [r - k, r + k]) if (rows[q] && rows[q][h] > 0.17) return rows[q][h]; return 0; }; const full = rows.map((s, r) => (near(r) ? clamp(near(r) / base[r], 0.7, 1.5) : 1)); return full.map((v, r) => (v + full[Math.max(0, r - 1)] + full[Math.min(14, r + 1)]) / 3); });
    for (let i = 0; i < p.count; i += 1) { const r = Math.round(p.getY(i) * 14); p.setX(i, p.getX(i) * grow[p.getX(i) < 0 ? 0 : 1][r]); }
    geo.computeVertexNormals(); dress(geo, spot, (n) => [n[0], n[1] * 1.6, n[2]]);
    const c = geo.attributes.color; const chin = mesh.points[152][1]; for (let i = 0; i < p.count; i += 1) { const d = (spot([0, p.getY(i)])[1] - chin) / view.unit; const s = 1 - 0.12 * Math.exp(-((Math.max(0, d) / 0.3) ** 2)); c.setXYZ(i, c.getX(i) * s, c.getY(i) * s * s ** 0.2, c.getZ(i) * s * s ** 0.2); }   // the shade of his chin
    return photoHide;
  };

  const half = ((Math.abs(P[127][0]) + Math.abs(P[356][0])) / 2) * K; const jawW = (Math.abs(P[172][0]) + Math.abs(P[397][0])) / 2;
  return { group, own, facts, P, crown, wig: hairOf, view, pose: view ? view.pose : null, eyes: balls, hide: plainHide, fitNeck, skin, head, stats, neck: clamp((photo ? neckOf(face, view) || jawW * 1.08 : jawW * 1.08) * K, 0.24, 0.35), half, topY: EYE[1] + (crown + (bare ? 0 : 0.05)) * K, eyeY: EYE[1], chinY: EYE[1] + P[152][1] * K, dispose() { own.forEach((x) => x.dispose()); } };
}
