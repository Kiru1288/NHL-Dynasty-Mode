import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { collarShape, neckShape } from "./bodyParts";
import { clothNormals } from "./cloth";
import { headFrom } from "./headBuild";
import { sheet } from "./sheet";

/* The photographer's room: one man at a time, head and shoulders, lit like the league's own headshots. */

const INK = "#15112b";
const PX = 720;

/** Neck opening, slope of the shoulders, pads, chest: one piece of cloth. */
function shoulders() {
  const rows = [[-0.5, 0.3, 0.28], [-0.53, 0.38, 0.34], [-0.6, 0.6, 0.41], [-0.69, 0.9, 0.46], [-0.8, 1.16, 0.52], [-1.02, 1.3, 0.57], [-1.35, 1.35, 0.62], [-2.1, 1.33, 0.66]]; const n = 44; const seg = 96; const pos = []; const uv = []; const idx = [];
  const at = (t) => { const f = t * (rows.length - 1); const k = Math.min(rows.length - 2, Math.floor(f)); const q = f - k; const [p0, p1, p2, p3] = [rows[Math.max(0, k - 1)], rows[k], rows[k + 1], rows[Math.min(rows.length - 1, k + 2)]]; return p1.map((_, i) => 0.5 * (2 * p1[i] + (p2[i] - p0[i]) * q + (2 * p0[i] - 5 * p1[i] + 4 * p2[i] - p3[i]) * q * q + (3 * p1[i] - p0[i] - 3 * p2[i] + p3[i]) * q ** 3)); };
  for (let j = 0; j <= n; j += 1) { const [y, a, b] = at(j / n); for (let i = 0; i <= seg; i += 1) { const w = (i / seg) * Math.PI * 2; const s = Math.sin(w); const c = Math.cos(w); const low = c > 0 ? 0.13 * Math.exp(-((w > Math.PI ? w - Math.PI * 2 : w) ** 2) / 0.2) * Math.max(0, 1 - j / 14) : 0; const x = Math.sign(s) * Math.abs(s) ** 0.9 * a; const z = Math.sign(c) * Math.abs(c) ** 0.85 * b; const ruck = 0.016 * Math.sin(x * 9 + y * 13) * Math.min(1, j / 12) + 0.012 * Math.sin(x * 21 - y * 8 + 1); pos.push(x, y - low, z + ruck); uv.push(i / seg, 1 - j / n); } }
  for (let j = 0; j < n; j += 1) for (let i = 0; i < seg; i += 1) { const a = j * (seg + 1) + i; const b = a + seg + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
}
const light = (h) => { const c = new THREE.Color(h); return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b; };

let room = null; const alive = new Set();
export function open() {
  if (room) return room;
  const cv = sheet(PX, PX); const r = new THREE.WebGLRenderer({ canvas: cv, antialias: true, alpha: true, preserveDrawingBuffer: true, premultipliedAlpha: false }); r.setSize(PX, PX, false);
  r.debug.checkShaderErrors = false; r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap; r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = 1.02; r.setClearColor(0, 0);
  const scene = new THREE.Scene(); const pm = new THREE.PMREMGenerator(r); const box = new RoomEnvironment(); const env = pm.fromScene(box, 0.04); scene.environment = env.texture; scene.environmentIntensity = 0.42; pm.dispose(); box.dispose();
  const key = new THREE.SpotLight("#fff9f2", 78, 0, 0.5, 0.8, 2); key.position.set(1.7, 2.4, 4.8); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.012; key.shadow.radius = 6; key.shadow.camera.near = 2; key.shadow.camera.far = 10;
  const fill = new THREE.DirectionalLight("#eef3ff", 0.95); fill.position.set(-3, 0.6, 5); const rim = [["#e6eeff", -4], ["#fff4e4", 4.5]].map(([c, x]) => { const l = new THREE.DirectionalLight(c, 1.35); l.position.set(x, 3.2, -4.5); return l; });
  scene.add(key, key.target, fill, ...rim);
  const cam = new THREE.PerspectiveCamera(12.6, 1, 1, 20); const knit = new THREE.CanvasTexture(clothNormals("body")); knit.wrapS = knit.wrapT = THREE.RepeatWrapping; knit.repeat.set(3, 1); knit.anisotropy = 8;
  room = { cv, r, scene, cam, knit, cloth: shoulders(), collar: collarShape(0.32).scale(0.88, 0.88, 0.72) };
  return room;
}

const DARK = () => new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
const cutOut = (size) => sheet(size, size, (x) => { x.imageSmoothingQuality = "high"; x.drawImage(room.cv, 0, 0, size, size); });

/** The sweater alone, in a club's colours, with the shadow a head would throw on it. The same for every man. */
const shirts = new Map();
export function shirtOf(kit = {}, size = 384) {
  const body = kit.primary || "#2b3a78"; const second = kit.secondary && kit.secondary.toLowerCase() !== body.toLowerCase() ? kit.secondary : light(body) > 0.5 ? INK : "#f4f1ea"; const key = `${body}|${second}|${size}`;
  if (shirts.has(key)) return shirts.get(key);
  const { r, scene, cam, knit, cloth, collar } = open(); const own = []; const keep = (x) => { own.push(x); return x; }; const man = new THREE.Group();
  const map = keep(new THREE.CanvasTexture(sheet(1024, 512, (x, w, h) => { x.fillStyle = body; x.fillRect(0, 0, w, h); x.fillStyle = second; x.fillRect(0, 0, w, h * 0.33); x.fillStyle = light(second) > 0.5 ? INK : "#f4f1ea"; x.fillRect(0, h * 0.33, w, h * 0.018); }))); map.colorSpace = THREE.SRGBColorSpace;
  const shirt = new THREE.Mesh(cloth, keep(new THREE.MeshPhysicalMaterial({ map, normalMap: knit, normalScale: new THREE.Vector2(0.9, 0.9), roughness: 0.8, sheen: 0.15, sheenRoughness: 0.6, envMapIntensity: 0.8, side: THREE.DoubleSide }))); shirt.castShadow = shirt.receiveShadow = true;
  const band = new THREE.Mesh(collar, keep(new THREE.MeshStandardMaterial({ color: body, normalMap: knit, roughness: 0.85, side: THREE.DoubleSide }))); band.rotation.x = Math.PI / 2; band.position.y = -0.47; band.castShadow = band.receiveShadow = true;
  const ghost = new THREE.Mesh(keep(new THREE.SphereGeometry(0.4, 24, 18).scale(0.9, 1.25, 1)), keep(new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false }))); ghost.castShadow = true; ghost.position.y = 0.12;
  man.add(shirt, band, ghost); scene.add(man); frame(cam, 0); r.render(scene, cam); const out = cutOut(size); scene.remove(man); own.forEach((x) => x.dispose());
  if (shirts.size > 60) shirts.delete(shirts.keys().next().value);
  shirts.set(key, out); return out;
}
function frame(cam, up) { cam.position.set(0, 0.11 + up, 6.6); cam.lookAt(0, -0.01 + up, 0); }

/** The man alone: head and neck, with a gap where the sweater covers him. */
export function headOf(face, size = 384) {
  const { r, scene, cam, cloth, collar } = open(); const man = new THREE.Group(); const hole = DARK();
  const shirt = new THREE.Mesh(cloth, hole); const band = new THREE.Mesh(collar, hole); band.rotation.x = Math.PI / 2; band.position.y = -0.47; shirt.renderOrder = band.renderOrder = -1; band.castShadow = true;
  const his = headFrom(face, { bare: true, still: true }); const neckGeo = neckShape(his.neck); const neck = new THREE.Mesh(neckGeo, his.fitNeck(neckGeo)); neck.scale.y = 0.62; neck.position.set(0, -0.72, -0.05); neck.castShadow = neck.receiveShadow = true;
  const fit = Math.min(1, 0.68 / Math.max(0.1, his.topY)); const whole = new THREE.Group(); whole.add(his.group); if (his.pose) his.group.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(...his.pose.map((v) => new THREE.Vector3(...v))));   // he holds his head the way he did for the photographer
  if (fit < 1) { whole.scale.setScalar(fit); whole.position.y = -0.34 * (1 - fit); }   // big hair must not be cut off by the frame
  man.add(shirt, band, neck, whole); scene.add(man); frame(cam, 0); r.render(scene, cam); const out = cutOut(size);
  scene.remove(man); const kind = `${face.mesh ? "photo" : "made"}${his.group.children.length}`; if (alive.has(kind) || alive.size > 7) his.dispose(); else alive.add(kind);   // the first of each kind stays, so the graphics card keeps its programs
   neck.geometry.dispose(); hole.dispose();
  return out;
}

export function portrait(face, kit, size = 384) {
  const man = headOf(face, size); const shirt = shirtOf(kit, size);
  return sheet(size, size, (x) => { x.drawImage(shirt, 0, 0); x.drawImage(man, 0, 0); });
}
