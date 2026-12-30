import * as THREE from "three";
import { drawSleeve, drawTorso } from "../legacy/UniformStudio3D";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { Sweater, clothNormals } from "./cloth";
import { loft, Limb, bladeShape, box, collarShape, helmetShell, neckShape, shell } from "./bodyParts";
import { headFrom } from "./headBuild";
import { LENGTH, mirror, poseAt } from "./poses";

/* The full-body player: his own head from his headshot, his club's sweater hung in folds over the pads, and
   real gear. Arms and legs are single pieces of cloth bent through their joints every frame, so any pose
   works for any build. */

const INK = "#15112b";
const LIFTS = new Set(["arms", "pump", "archer", "leap", "slap", "glove", "cup"]);
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const UP = new THREE.Vector3(0, 1, 0);
const lum = (hex) => { const c = new THREE.Color(hex); return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b; };
const shade = (hex, k) => `#${new THREE.Color(hex).lerp(new THREE.Color(k > 0 ? "#ffffff" : INK), Math.abs(k)).getHexString()}`;

function canvas(w, h, paint) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  if (paint) paint(c.getContext("2d"), w, h);
  return c;
}
function texture(cv) {
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
const bell = (v, w) => Math.exp(-((v / w) ** 2));
/** Creases gather inside the elbow and at the cuff. */
const crease = (a, u, crook) => 0.022 * Math.sin(u * 46 + Math.sin(a) * 2.2) * (0.35 + crook * 2.4) * bell(u - 0.5, 0.2) + 0.028 * Math.sin(u * 60 + a) * bell(u - 0.92, 0.07) + 0.012 * Math.sin(a * 4 + u * 8);

export class Skater3D {
  constructor(host, { onMoveEnd } = {}) {
    this.onMoveEnd = onMoveEnd;
    this.host = host;
    this.r = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
    this.r.shadowMap.enabled = true;
    this.r.shadowMap.type = THREE.PCFShadowMap;
    this.r.toneMapping = THREE.NeutralToneMapping;
    this.r.toneMappingExposure = 0.92;
    this.r.domElement.className = "f3d-canvas";
    host.appendChild(this.r.domElement);
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(30, 1, 0.1, 80);
    this.yaw = 0.5; this.tilt = 0.12; this.far = 15; this.spin = true;
    this.trash = [];
    this.parts = {};
    this.move = "stand"; this.t0 = 0; this.from = null;
    this.clock = new THREE.Clock();
    // rink light: a soft room all round, a strong bank above and in front, two behind to cut him out of the dark
    const pm = new THREE.PMREMGenerator(this.r); const room = new RoomEnvironment();
    this.env = pm.fromScene(room, 0.04); this.scene.environment = this.env.texture; this.scene.environmentIntensity = 0.3; pm.dispose(); room.dispose();
    this.trash.push(this.env);
    const key = new THREE.SpotLight("#fff6ea", 640, 0, 0.5, 0.7, 2);
    key.position.set(5, 13, 10); key.target.position.set(0, 2.8, 0);
    key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0006; key.shadow.normalBias = 0.035; key.shadow.radius = 5; key.shadow.camera.near = 6; key.shadow.camera.far = 30;
    const fill = new THREE.DirectionalLight("#cfdcff", 0.55); fill.position.set(-6, 4, 8);
    const back = [new THREE.DirectionalLight("#dfeaff", 1.9), new THREE.DirectionalLight("#fff0dc", 1.2)];
    back[0].position.set(-6, 7, -8); back[1].position.set(7, 6, -7);
    this.scene.add(key, key.target, fill, ...back);
    this.sky();
    this.ice();
    this.man = new THREE.Group();
    this.scene.add(this.man);
    this.size();
    this.ro = new ResizeObserver(() => this.size());
    this.ro.observe(host);
    this.loop = this.loop.bind(this);
    this.raf = requestAnimationFrame(this.loop);
  }

  keep(x) { this.trash.push(x); return x; }

  /** The bowl behind him: dark seats, faces in the stands out of focus, banks of lights. */
  sky() {
    const cv = canvas(2048, 1024, (x, w, h) => {
      const g = x.createLinearGradient(0, 0, 0, h);
      [[0, "#05070f"], [0.3, "#0c1224"], [0.52, "#18213c"], [0.62, "#0d1326"]].forEach(([a, c]) => g.addColorStop(a, c));
      x.fillStyle = g; x.fillRect(0, 0, w, h);
      let s = 5; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
      x.filter = "blur(3px)";
      for (let i = 0; i < 5200; i += 1) { const y = h * (0.27 + r() * 0.27); x.globalAlpha = 0.1 + r() * 0.3; x.fillStyle = ["#3d4b74", "#6a5a63", "#8a3f48", "#c9b7a8", "#27355c", "#566a96"][Math.floor(r() * 6)]; x.beginPath(); x.ellipse(r() * w, y, 4 + r() * 3, 6 + r() * 4, 0, 0, 7); x.fill(); }
      x.globalAlpha = 1; x.fillStyle = "#070b18"; x.fillRect(0, h * 0.375, w, 16);
      x.filter = "blur(9px)";
      for (let i = 0; i < 22; i += 1) { const a = ((i + 0.5) / 22) * w; const y = h * (0.13 + (i % 2) * 0.05); x.globalAlpha = 0.95; x.fillStyle = "#f4f8ff"; x.fillRect(a - 26, y, 52, 11); x.globalAlpha = 0.16; x.beginPath(); x.ellipse(a, y + 6, 88, 50, 0, 0, 7); x.fill(); }
    });
    const t = this.keep(texture(cv)); t.mapping = THREE.EquirectangularReflectionMapping;
    this.scene.background = t;
    this.scene.backgroundBlurriness = 0;
  }

  ice() {
    const cv = canvas(1024, 1024, (x, w) => {
      x.fillStyle = "#e4eef9"; x.fillRect(0, 0, w, w);
      let s = 9; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
      for (let i = 0; i < 420; i += 1) { x.globalAlpha = 0.1 + r() * 0.35; x.strokeStyle = r() > 0.4 ? "#ffffff" : "#b4c9e2"; x.lineWidth = 0.6 + r() * 1.6; const a = r() * w; const b = r() * w; const q = r() * 7; const l = 60 + r() * 200; x.beginPath(); x.moveTo(a, b); x.quadraticCurveTo(a + Math.cos(q) * l * 0.5 + r() * 30, b + Math.sin(q) * l * 0.5, a + Math.cos(q) * l, b + Math.sin(q) * l); x.stroke(); }
      x.globalAlpha = 1;
    });
    this.iceTex = this.keep(texture(cv));
    this.iceTex.wrapS = this.iceTex.wrapT = THREE.RepeatWrapping; this.iceTex.repeat.set(4, 4);
    const top = new THREE.Mesh(this.keep(new THREE.CircleGeometry(24, 96)), this.keep(new THREE.MeshStandardMaterial({ map: this.iceTex, roughness: 0.3, transparent: true, opacity: 0.86 })));
    top.rotation.x = -Math.PI / 2; top.receiveShadow = true;
    this.ice1 = top;
    const line = new THREE.Mesh(this.keep(new THREE.PlaneGeometry(48, 1)), this.keep(new THREE.MeshStandardMaterial({ color: "#b3182a", roughness: 0.35, transparent: true, opacity: 0.85 })));
    line.rotation.x = -Math.PI / 2; line.position.set(0, 0.006, -2.6); line.receiveShadow = true; top.renderOrder = -2; line.renderOrder = -1;
    // boards, yellow kick plate, cap rail and glass
    const wall = (r, y, h, m) => { const o = new THREE.Mesh(this.keep(new THREE.CylinderGeometry(r, r, h, 96, 1, true)), this.keep(new THREE.MeshStandardMaterial({ side: THREE.BackSide, roughness: 0.5, ...m }))); o.position.y = y; this.scene.add(o); return o; };
    wall(23, 1.85, 3.1, { color: "#dfe5ee" }); wall(22.95, 0.35, 0.7, { color: "#d9a514" }); this.cap = wall(22.95, 3.45, 0.22, { color: "#1c3f94" });
    wall(23, 6.5, 6, { color: "#bcd4ff", transparent: true, opacity: 0.07, depthWrite: false });
    const soft = this.keep(texture(canvas(128, 128, (x) => { const q = x.createRadialGradient(64, 64, 4, 64, 64, 64); q.addColorStop(0, "rgba(22,32,58,0.55)"); q.addColorStop(0.5, "rgba(22,32,58,0.2)"); q.addColorStop(1, "rgba(22,32,58,0)"); x.fillStyle = q; x.fillRect(0, 0, 128, 128); })));
    this.blob = new THREE.Mesh(this.keep(new THREE.CircleGeometry(1.7, 32)), this.keep(new THREE.MeshBasicMaterial({ map: soft, transparent: true, depthWrite: false })));
    this.blob.rotation.x = -Math.PI / 2; this.blob.position.y = 0.015;
    this.scene.add(top, line, this.blob);
  }

  /** Dress him. info = /player/{id}/figure, uniform = the sweater, look = his face, crest = image or null. */
  dress(info, uniform, look, crest, bare = this.bare) {
    this.man.clear();
    (this.wear || []).forEach((x) => x.dispose());
    this.wear = [];
    this.bare = bare;
    const own = (x) => { this.wear.push(x); return x; };
    const mat = (o, rough = 0.85) => own(new THREE.MeshStandardMaterial({ roughness: rough, metalness: 0, ...(typeof o === "string" ? { color: o } : o) }));
    const mesh = (geo, m) => { const o = new THREE.Mesh(own(geo), m); o.castShadow = true; o.receiveShadow = true; return o; };
    const add = (name, geo, m) => { const o = mesh(geo, m); this.parts[name] = o; this.man.add(o); return o; };
    this.info = info;
    this.parts = {}; this.limbs = {};
    const g = info.goalie;
    this.tall = Math.max(0.9, Math.min(1.12, info.cm / 186));
    this.wide = Math.max(0.86, Math.min(1.2, info.kg / 92 / (info.cm / 186)));
    const W = this.wide * 0.92;                             // measured off men in full gear: shoulders a third of the height
    this.W = W;

    const u = g ? { ...uniform, cut: "goalie" } : uniform;
    const prev = { number: info.number ?? "", name: info.name.split(" ").slice(1).join(" ") || info.name, letter: info.letter };
    const big = canvas(1536, 1152); drawTorso(big, u, prev, crest ? canvas(512, 512, (x) => x.drawImage(crest, 41, 0, 430, 512)) : crest, null);   // the chest is wide: drawn narrow, it lands round
    const sl = canvas(768, 384); drawSleeve(sl, u, prev, crest, null, "l");
    const sr = canvas(768, 384); drawSleeve(sr, u, prev, crest, null, "r");
    const folds = (kind, x = 1, y = 1) => { const t = own(new THREE.CanvasTexture(clothNormals(kind))); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(x, y); t.anisotropy = 8; return t; };
    const cloth = (o, bump = 0.8) => own(new THREE.MeshPhysicalMaterial({ roughness: 0.78, sheen: 0.12, sheenRoughness: 0.6, sheenColor: new THREE.Color("#cfd6e6"), normalScale: new THREE.Vector2(bump, bump), ...o }));
    const bodyTex = own(texture(big));
    const sleeves = { L: own(texture(sl)), R: own(texture(sr)) };
    // the arm texture has its number a quarter of the way round: turn it to the outside of each arm
    Object.values(sleeves).forEach((t) => { t.wrapS = THREE.RepeatWrapping; t.offset.x = 0.5; });

    const light = lum(u.body) > 0.6;
    const main = info.club?.colors?.primary || u.stripe_color || "#22315e";
    const second = [u.shoulder, u.stripe_color, u.stripe_accent].find((c) => c && lum(c) < 0.16);
    const pants = second ? second === "#000000" ? "#1b1a22" : second : light ? shade(u.stripe_color || main, -0.2) : shade(u.body, -0.5);
    const helm = light ? "#f4f5f2" : shade(u.body, -0.1);
    const glove = light ? u.stripe_color || main : u.stripe_color || u.body;
    const accent = u.stripe_accent || u.stripe_color || "#ffffff";
    const sockTex = (() => {
      const cv = canvas(16, 256, (x) => {
        const put = (c, y, h) => { x.fillStyle = c; x.fillRect(0, y, 16, h); };
        put(u.sleeve || u.body, 0, 256); put(u.stripe_color, 118, 52); put(accent, 135, 18);
      });
      return own(texture(cv));
    })();
    const panel = own(texture(canvas(256, 64, (x) => {      // hockey pants: one stripe down the outside
      x.fillStyle = pants; x.fillRect(0, 0, 256, 64);
      x.fillStyle = shade(pants, 0.12); x.fillRect(40, 0, 3, 64); x.fillRect(84, 0, 3, 64);
      x.fillStyle = light ? "#f4f5f2" : u.stripe_color || accent; x.fillRect(53, 0, 22, 64);
      x.fillStyle = accent; x.fillRect(61, 0, 6, 64);
    })));
    const M = {
      body: cloth({ map: bodyTex, normalMap: folds("body", 2, 1), side: THREE.DoubleSide }, 1.5), pants: mat(pants, 0.7), shorts: cloth({ map: panel, normalMap: folds("leg"), sheen: 0.05, roughness: 0.6 }, 1.0),
      helm: mat({ color: helm, side: THREE.DoubleSide }, 0.32), glove: mat(glove, 0.62), roll: mat(shade(glove, light ? 0.12 : 0.1), 0.62), cuff: mat(shade(glove, -0.22), 0.7), palm: mat("#d8c9a8"),
      boot: mat("#17151f", 0.42), trimBoot: mat("#3b3950", 0.45), steel: mat({ color: "#dfe6f2", metalness: 0.65 }, 0.25), holder: mat("#f4f5f8", 0.4), lace: mat("#f6f3ea"),
      stick: mat("#24212f", 0.38), wrap: mat(main, 0.4), tape: mat("#f1eee4"), tapeDark: mat("#22202b"), collar: mat(u.collar_color || u.shoulder), pad: mat("#f4f5f2", 0.55), trim: mat(main, 0.55), dark: mat("#1a1824", 0.5),
      sock: cloth({ map: sockTex, normalMap: folds("leg") }, 1.1), visor: mat({ color: "#d9efff", transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false }, 0.05),
    };

    // sweater: hem, waist, chest, shoulder pads, neck. Height 0 to 1 is hem to collar.
    const f = g ? 1.17 : 1;
    const cutRows = [[0, 1.06, 0.84], [0.1, 1.03, 0.82], [0.28, 0.97, 0.75], [0.48, 0.98, 0.71], [0.64, 1.02, 0.7], [0.76, 1.03, 0.66], [0.85, 0.95, 0.57], [0.92, 0.7, 0.46], [0.97, 0.44, 0.39], [1, 0.35, 0.36]].map(([y, a, b]) => [y, a * W * f, b * W * f]);
    const under = [[-0.1, 0.8, 0.68], [0.12, 0.9, 0.7], [0.34, 0.78, 0.55], [0.52, 0.86, 0.58], [0.68, 0.98, 0.66], [0.8, 0.97, 0.6], [1, 0.3, 0.3]];
    const girth = (h) => { let k = 0; while (k < under.length - 2 && under[k + 1][0] < h) k += 1; const [y0, a0, b0] = under[k]; const [y1, a1, b1] = under[k + 1]; const t = (h - y0) / (y1 - y0); return [(a0 + (a1 - a0) * t) * W * f, (b0 + (b1 - b0) * t) * W * f]; };
    this.sweater = new Sweater(own(shell(cutRows, 64, null, true, 42)), M.body, 64, 42, 2.44, girth, g ? 0.07 : 0);
    this.man.add(this.sweater.mesh);
    add("collar", collarShape(0.345 * W * f), M.collar);
    add("hips", shell([[0, 0.5, 0.48], [0.3, 0.8, 0.64], [0.7, 0.84, 0.66], [1, 0.76, 0.58]].map(([y, a, b]) => [y, a * W, b * W]), 32, null), M.pants);
    const limb = (name, m, radius, o) => { const l = new Limb(m, radius, o); own(l.geometry); this.limbs[name] = l; this.man.add(l.mesh); return l; };
    const curve = (pts) => (t) => { let k = 0; while (k < pts.length - 2 && pts[k + 1][0] < t) k += 1; const [a, p] = pts[k]; const [b, q] = pts[k + 1]; const s = Math.max(0, Math.min(1, (t - a) / (b - a))); return p + (q - p) * s * s * (3 - 2 * s); };
    const arm = curve([[0, 0.2], [0.14, 0.43], [0.24, 0.46], [0.44, 0.37], [0.57, 0.37], [0.8, 0.31], [0.95, 0.3], [1, 0.28]]);
    const thigh = curve([[0, 0.42], [0.25, 0.49], [0.7, 0.465], [0.94, 0.47], [0.98, 0.455], [1, 0.33]]);
    const shin = curve([[0, 0.3], [0.32, 0.33], [0.42, 0.345], [0.56, 0.315], [0.68, 0.315], [0.85, 0.245], [1, 0.19]]);

    for (const s of ["L", "R"]) {
      const m = s === "L" ? 1 : -1;
      limb(`arm${s}`, cloth({ map: sleeves[s], normalMap: folds("arm") }, 1.6), (t) => arm(t) * W * f, { fold: crease });
      limb(`leg${s}`, M.shorts, (t) => thigh(t) * W, { rows: 18, fold: (a, t) => 0.012 * Math.sin(a * 5 + t * 7) });
      limb(`sock${s}`, M.sock, (t) => shin(t) * (0.88 + 0.06 * W), { rows: 24, bend: 0.34, fold: (a, t, crook) => 0.012 * Math.sin(t * 70 + a) * bell(t - 0.52, 0.1) * (0.4 + crook * 2) });

      const foot = new THREE.Group(); if (g) foot.scale.z = 0.62; this.parts[`ft${s}`] = foot; this.man.add(foot);
      const bit = (geo, mt, x, y, z) => { const o = mesh(geo, mt); o.position.set(x, y, z); foot.add(o); return o; };
      // the boot: heel, instep and a low toe cap, then the stiff cuff, tongue and laces
      bit(loft([[-0.31, 0.03, 0.02, 0.03, 0.8], [-0.29, 0.05, 0.12, 0.15, 0.8], [-0.14, 0.05, 0.155, 0.185, 0.75], [0.08, 0.04, 0.15, 0.18, 0.75], [0.3, -0.005, 0.165, 0.13, 0.75], [0.4, -0.018, 0.17, 0.117, 0.75]]), M.boot, 0, 0, 0);
      bit(loft([[0.36, -0.016, 0.172, 0.122, 0.75], [0.44, -0.02, 0.175, 0.12, 0.75], [0.55, -0.03, 0.155, 0.105, 0.8], [0.63, -0.045, 0.1, 0.075, 0.9], [0.655, -0.055, 0.02, 0.02, 1]]), M.trimBoot, 0, 0, 0);
      const ankle = bit(loft([[0, 0, 0.15, 0.2, 0.8], [0.14, 0.012, 0.15, 0.195, 0.8], [0.3, 0.0, 0.165, 0.2, 0.8], [0.42, -0.02, 0.185, 0.22, 0.8]]), M.boot, 0, 0.1, -0.08); ankle.rotation.x = -Math.PI / 2;
      bit(loft([[0, 0, 0.09, 0.025, 0.7], [0.25, 0, 0.1, 0.028, 0.7], [0.5, 0, 0.115, 0.03, 0.7], [0.53, 0, 0.09, 0.012, 0.7]]), M.trimBoot, 0, 0.13, 0.23).rotation.x = -Math.PI / 2 + 0.32;
      for (let i = 0; i < 7; i += 1) bit(new THREE.CapsuleGeometry(0.011, 0.17, 3, 6), M.lace, 0, 0.13 + i * 0.052, 0.285 - i * 0.026).rotation.z = Math.PI / 2 + (i % 2 ? 0.2 : -0.2);
      bit(box(0.13, 0.13, 0.26, 0.04), M.holder, 0, -0.16, 0.44); bit(box(0.13, 0.13, 0.26, 0.04), M.holder, 0, -0.16, -0.1); bit(box(0.1, 0.06, 0.92, 0.03), M.holder, 0, -0.205, 0.17);
      bit(box(0.032, 0.1, 1.04, 0.015), M.steel, 0, -0.275, 0.18);

      const hand = new THREE.Group(); hand.scale.setScalar(0.86); this.parts[`ha${s}`] = hand; this.man.add(hand);
      const h = (geo, mt, x, y, z) => { const o = mesh(geo, mt); o.position.set(x, y, z); hand.add(o); return o; };
      const catching = g && s === "L";
      if (catching) {
        // the trapper: a deep pocket, a thick rim, laced webbing between thumb and fingers
        const deep = own(new THREE.MeshStandardMaterial({ color: glove, roughness: 0.6, side: THREE.DoubleSide }));
        const pocket = h(new THREE.SphereGeometry(0.5, 28, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), deep, 0, 0.32, 0.06); pocket.rotation.x = -Math.PI / 2; pocket.scale.set(1.02, 0.62, 1.16);
        h(new THREE.TorusGeometry(0.5, 0.085, 14, 36), M.pad, 0, 0.32, 0.06).scale.set(1.04, 1.18, 0.9);
        for (let i = 0; i < 4; i += 1) h(new THREE.CapsuleGeometry(0.018, 0.34, 4, 8), M.lace, -m * 0.2 + (i - 1.5) * 0.09, 0.72, 0.04).rotation.z = i % 2 ? 0.7 : -0.7;
        h(loft([[-0.2, 0, 0.2, 0.18, 0.6], [-0.14, 0, 0.31, 0.24, 0.6], [0.14, 0, 0.31, 0.24, 0.6], [0.2, 0, 0.2, 0.18, 0.6]]), M.pad, 0, -0.2, 0); h(box(0.5, 0.09, 0.43, 0.03), M.trim, 0, -0.2, 0.005);
      } else {
        const cuff = h(new THREE.CylinderGeometry(0.23, 0.35, 0.4, 24), M.cuff, 0, -0.18, 0); cuff.scale.x = 0.92;
        h(new THREE.TorusGeometry(0.34, 0.045, 10, 28), M.roll, 0, -0.36, 0).rotation.x = Math.PI / 2;
        // a closed hand: padded back, four fingers wrapped round the shaft, thumb across
        h(loft([[-0.23, 0.02, 0.05, 0.08, 0.8], [-0.19, 0.02, 0.13, 0.17, 0.75], [0, 0.02, 0.15, 0.19, 0.75], [0.19, 0.02, 0.13, 0.17, 0.75], [0.23, 0.02, 0.05, 0.08, 0.8]]), M.glove, m * 0.03, 0, 0);
        for (let i = 0; i < 4; i += 1) {
          const f1 = h(new THREE.TorusGeometry(0.135, 0.056, 10, 22, Math.PI * 1.25), i % 2 ? M.glove : M.roll, 0, 0.085, -0.165 + i * 0.11); f1.scale.set(m, 1.15 - Math.abs(i - 1.5) * 0.05, 0.95); f1.rotation.z = m * -0.35;
        }
        for (let i = 0; i < 3; i += 1) h(new THREE.CapsuleGeometry(0.048, 0.3, 4, 12), M.roll, m * (0.175 - i * 0.006), -0.13 + i * 0.09, 0).rotation.x = Math.PI / 2;
        const thumb = h(new THREE.CapsuleGeometry(0.062, 0.2, 5, 14), M.roll, -m * 0.12, 0.08, 0.24); thumb.rotation.set(-0.5, 0, m * 0.35);
        if (g) { h(box(0.8, 1.2, 0.13, 0.05), M.pad, 0, 0.05, 0.33); h(box(0.81, 0.17, 0.135, 0.03), M.trim, 0, 0.4, 0.333); h(box(0.81, 0.07, 0.135, 0.02), M.trim, 0, 0.2, 0.333); h(box(0.81, 0.17, 0.135, 0.03), M.trim, 0, -0.38, 0.333); }
      }
      if (g) {
        const pad = new THREE.Group(); this.parts[`pd${s}`] = pad; this.man.add(pad);
        const q = (geo, mt, x, y, z) => { const o = mesh(geo, mt); o.position.set(x, y, z); pad.add(o); return o; };
        q(box(1.0, 1.35, 0.3, 0.1), M.pad, 0, 0.88, 0.4); q(box(1.0, 1.5, 0.3, 0.1), M.pad, 0, -0.5, 0.4);
        for (const w of [-1, 1]) q(box(0.13, 2.7, 0.36, 0.06), M.pad, w * 0.46, 0.18, 0.42);
        q(box(0.8, 0.16, 0.34, 0.04), M.trim, 0, 1.12, 0.41); q(box(0.8, 0.16, 0.34, 0.04), M.trim, 0, 0.82, 0.41);
        q(box(0.8, 0.09, 0.35, 0.03), M.dark, 0, 0.2, 0.4); q(box(0.8, 0.26, 0.34, 0.05), M.trim, 0, -0.95, 0.41);
      }
    }

    // his own head, then what he wears on it
    const head = new THREE.Group(); head.scale.setScalar(0.93); this.parts.head = head; this.man.add(head);
    const on = (geo, mt, x, y, z) => { const o = mesh(geo, mt); o.position.set(x, y, z); head.add(o); return o; };
    const his = headFrom(look.face, { bare }); own(his); head.add(his.group);
    const neckGeo = neckShape(his.neck); add("neck", neckGeo, his.fitNeck(neckGeo));
    if (!bare) {
      const hat = helmetShell(his, g ? 0.09 : 0.075);
      on(hat.geometry, M.helm, 0, 0, 0);
      const high = (x, z) => his.eyeY + 0.1 + (hat.top - his.eyeY - 0.1) * (1 - Math.hypot(x / hat.rx, z / hat.rz) ** 2) ** (1 / 2.7) - 0.004;
      const slot = (x, y, z, ry, w = 0.05, l = 0.17) => { const o = on(box(w, 0.025, l, 0.012), M.dark, x, y, z); o.rotation.y = ry; return o; };
      if (g) {
        // the mask: a shell round the jaw with a cage over the opening
        const jawRows = 14; const pts = []; const ix = [];
        for (let j = 0; j <= jawRows; j += 1) for (let i = 0; i <= 40; i += 1) {
          const a = (i / 40 - 0.5) * Math.PI * 1.25; const t = j / jawRows; const y = his.eyeY + 0.12 - t * 0.68;
          const open = Math.abs(a) < 0.72 && t < 0.62; const k = 1 - 0.34 * t * t;
          pts.push(Math.sin(a) * hat.rx * k * 1.01, y, Math.cos(a) * (hat.rz * k + 0.08 * t) - 0.02); if (j < jawRows && i < 40 && !open) { const p = j * 41 + i; ix.push(p, p + 41, p + 1, p + 1, p + 41, p + 42); }
        }
        const jg = new THREE.BufferGeometry(); jg.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3)); jg.setIndex(ix); jg.computeVertexNormals();
        on(jg, M.helm, 0, 0, 0);
        const wire = (p, q) => { const a = V(p); const b = V(q); const o = on(new THREE.CylinderGeometry(0.013, 0.013, a.distanceTo(b), 6), M.steel, 0, 0, 0); o.position.copy(a).add(b).multiplyScalar(0.5); o.quaternion.setFromUnitVectors(UP, b.sub(a).normalize()); };
        const shape = (x, y) => { const t = (his.eyeY + 0.12 - y) / 0.68; const k = 1 - 0.34 * t * t; return Math.sqrt(Math.max(0, 1 - (x / (hat.rx * k * 1.01)) ** 2)) * (hat.rz * k + 0.08 * t) - 0.02 + 0.012; };   // the wires lie on the mask's own surface
        const wideX = (hat.rx * Math.sin(0.74)) / 3;
        for (let i = -3; i <= 3; i += 1) { const at = (j) => { const y = his.eyeY + 0.14 - j * 0.115; const x = i * wideX * (1 - 0.05 * j); return [x, y, shape(x, y)]; }; for (let j = 0; j < 4; j += 1) wire(at(j), at(j + 1)); }
        for (let j = 0; j < 4; j += 1) for (let i = -3; i < 3; i += 1) { const y = his.eyeY + 0.1 - j * 0.13; const at = (n) => [n * wideX * (1 - 0.045 * j), y, shape(n * wideX * (1 - 0.045 * j), y)]; wire(at(i), at(i + 1)); }
        const band = on(new THREE.TorusGeometry(hat.rx * 0.98, 0.035, 8, 40, Math.PI), M.trim, 0, his.eyeY + 0.12, -0.02); band.scale.set(1, (hat.top - his.eyeY - 0.12) / (hat.rx * 0.98) + 0.02, 1);
      } else {
        for (const s of [-1, 1]) { for (const at of [0.17, 0, -0.17]) slot(s * 0.13, high(s * 0.13, at), at, 0, 0.045, 0.09).rotation.x = at * 1.3; slot(s * (hat.rx * 0.86), his.eyeY + 0.27, 0.12, s * 0.3, 0.03, 0.14); slot(s * (hat.rx * 0.86), his.eyeY + 0.27, -0.12, s * -0.2, 0.03, 0.14); }
        const visor = on(new THREE.CylinderGeometry(hat.rx * 1.0, hat.rx * 0.95, 0.27, 48, 1, true, -Math.PI * 0.37, Math.PI * 0.74), M.visor, 0, his.eyeY + 0.05, -0.008); visor.scale.z = hat.rz / hat.rx; visor.castShadow = false;
        const lip = on(new THREE.TorusGeometry(hat.rx * 1.0, 0.007, 6, 48, Math.PI * 0.74), M.dark, 0, his.eyeY + 0.185, -0.008); lip.scale.y = hat.rz / hat.rx; lip.rotation.x = Math.PI / 2; lip.rotation.z = Math.PI * 0.13;
        for (const s of [-1, 1]) {
          const a = V([s * (his.half * 0.98), his.eyeY - 0.12, 0.05]); const b = V([s * 0.06, his.chinY - 0.035, 0.2]);
          const o = on(new THREE.CylinderGeometry(0.014, 0.014, a.distanceTo(b), 6), M.dark, 0, 0, 0); o.position.copy(a).add(b).multiplyScalar(0.5); o.quaternion.setFromUnitVectors(UP, b.sub(a).normalize());
        }
      }
    }

    const wood = add("shaft", box(0.085, 1, 0.12, 0.02), M.stick); wood.userData.long = true;
    const blade = new THREE.Group(); this.parts.blade = blade; this.man.add(blade);
    const hook = info.hand === "R" ? 0.13 : -0.13;
    const b1 = mesh(bladeShape(g ? 0.36 : 0.27, 1.08, hook), M.stick); b1.position.set(0, 0.1, -0.04); blade.add(b1);
    const b2 = mesh(bladeShape(g ? 0.375 : 0.285, 0.7, hook * 0.62, 0.062), M.tape); b2.position.set(hook * 0.05, 0.1, 0.2); blade.add(b2);
    add("knob", box(0.115, 0.34, 0.15, 0.04), M.tape); add("logo", box(0.09, 1.0, 0.124, 0.02), M.wrap);
    if (g) add("paddle", box(0.09, 1, 0.34, 0.04), M.pad);
    this.puck = mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.1, 24), M.dark); this.scene.add(this.puck); this.wear.push({ dispose: () => this.scene.remove(this.puck) });
    this.hand = info.hand;
    if (this.cupKind != null) this.cup(this.cupKind);
  }

  /** The Cup: bowl, collar, bands and barrel, held between his two hands. */
  /** The Cup, or a smaller gold trophy for a man's own award. */
  cup(gold = false) {
    this.cupKind = gold;
    (this.rain || []).forEach((o) => this.scene.remove(o));
    const g = new THREE.Group();
    const silver = this.keep(new THREE.MeshLambertMaterial({ color: gold ? "#ffcf1f" : "#dfe3ee", side: THREE.DoubleSide })); const line = this.keep(new THREE.MeshLambertMaterial({ color: "#8d93ab" }));
    const ring = (a, b, h, y, m = silver) => { const o = new THREE.Mesh(this.keep(new THREE.CylinderGeometry(a, b, h, 12)), m); o.position.y = y; g.add(o); };
    ring(0.6, 0.55, 0.9, 0); ring(0.61, 0.61, 0.06, 0.22, line); ring(0.61, 0.61, 0.06, -0.12, line); ring(0.66, 0.62, 0.1, -0.48, line);
    ring(0.42, 0.55, 0.3, 0.58); ring(0.3, 0.36, 0.3, 0.86); ring(0.31, 0.31, 0.05, 0.9, line); ring(0.52, 0.2, 0.45, 1.2); ring(0.55, 0.52, 0.06, 1.44, line);
    if (gold) g.scale.setScalar(0.62);
    this.man.add(g); this.parts.cup = g;
    const c = this.info.club?.colors || {};
    const paper = this.keep(new THREE.PlaneGeometry(0.16, 0.26));
    const inks = [c.primary, c.secondary, "#ffcf1f", "#ffffff"].filter(Boolean).map((x) => this.keep(new THREE.MeshBasicMaterial({ color: x, side: THREE.DoubleSide })));
    this.rain = Array.from({ length: 90 }, (_, i) => {
      const o = new THREE.Mesh(paper, inks[i % inks.length]);
      o.position.set((((i * 37) % 90) / 90 - 0.5) * 13, ((i * 53) % 90) / 9 + 1, (((i * 71) % 90) / 90 - 0.5) * 8);
      this.scene.add(o); return o;
    });
  }

  play(move) { this.move = move; this.t0 = this.clock.getElapsedTime(); this.from = this.pose; }

  between(name, a, b, front) {
    const o = this.parts[name];
    const y = new THREE.Vector3().subVectors(b, a);
    const len = y.length() || 0.01;
    y.normalize();
    const x = new THREE.Vector3().crossVectors(y, front);
    if (x.lengthSq() < 1e-4) x.set(1, 0, 0);
    x.normalize();
    o.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, new THREE.Vector3().crossVectors(x, y)));
    o.position.copy(a);
    return [o, len];
  }

  /** The joint between two bones: law of cosines, bent towards pole. Pulls the far end in when it is out of reach. */
  joint(a, b, l1, l2, pole) {
    const d = new THREE.Vector3().subVectors(b, a);
    let n = d.length();
    if (n > (l1 + l2) * 0.995) { d.multiplyScalar(((l1 + l2) * 0.995) / n); n = (l1 + l2) * 0.995; b.copy(a).add(d); }
    d.normalize();
    const k = (l1 * l1 - l2 * l2 + n * n) / (2 * n);
    const h = Math.sqrt(Math.max(0, l1 * l1 - k * k));
    const p = pole.clone().addScaledVector(d, -pole.dot(d)).normalize();
    return a.clone().addScaledVector(d, k).addScaledVector(p, h);
  }

  apply(P) {
    const { parts } = this;
    if (!parts.hips) return;
    const g = this.info.goalie;
    const hip = V(P.hip); const chest = V(P.chest);
    const up = new THREE.Vector3().subVectors(chest, hip).normalize();
    const face = new THREE.Vector3(Math.sin(P.twist), 0, Math.cos(P.twist));
    const side = new THREE.Vector3().crossVectors(up, face).normalize();
    const front = new THREE.Vector3().crossVectors(side, up).normalize();
    const rot = new THREE.Matrix4().makeBasis(side, up, front);
    const drop = g ? 0.3 : 0.24;                            // how far the hem hangs below the hips
    const tall = chest.distanceTo(hip) + 0.4 + drop;
    parts.collar.position.copy(chest).addScaledVector(up, 0.4);
    parts.collar.quaternion.setFromRotationMatrix(rot).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2));
    parts.hips.position.copy(hip).add(new THREE.Vector3(0, -0.5, 0));
    parts.hips.rotation.y = P.twist * 0.3;
    parts.hips.scale.y = 0.75;

    const neck = chest.clone().addScaledVector(up, 0.42);
    const head = V(P.head);
    head.sub(neck).setLength(0.5).add(neck);
    parts.head.position.copy(head);
    const nape = head.clone().addScaledVector(up, -0.03).addScaledVector(front, -0.07);
    const [nk, nl] = this.between("neck", chest.clone().addScaledVector(up, 0.12).addScaledVector(front, -0.04), nape, front); nk.scale.y = nl;
    parts.head.rotation.set(Math.max(-0.5, Math.min(0.25, (P.head[2] - P.chest[2]) * 0.12)), P.twist * 0.3, 0);

    // the stick keeps its length whatever the pose asks for
    const blade = V(P.blade);
    const dir = V(P.top).sub(blade).normalize();
    const L = g ? 4.6 : 5.1;
    let butt = blade.clone().addScaledVector(dir, L);
    const lefty = this.hand !== "R";
    const topSide = lefty ? "R" : "L";
    const free = { L: P.freeL, R: P.freeR };
    const shoulder = (s) => chest.clone().addScaledVector(side, (s === "L" ? 0.84 : -0.84) * this.W).addScaledVector(up, 0.1);
    const grab = {}; const thighs = [];
    const a1 = 1.18; const a2 = 1.12;
    // carry the stick so its butt end is where the top hand can really be
    const wish = free[topSide] ? V(free[topSide]) : V(P.top);
    const sh = shoulder(topSide);
    if (wish.distanceTo(sh) > a1 + a2 - 0.05) wish.sub(sh).setLength(a1 + a2 - 0.05).add(sh);
    const along = wish.clone().sub(blade).normalize();
    butt = wish.clone().addScaledVector(along, 0.2);
    const heel = butt.clone().addScaledVector(along, -L);
    if (heel.y < 0.1) heel.y = 0.1;
    along.copy(butt).sub(heel).normalize();
    grab[topSide] = wish;
    const low = lefty ? "L" : "R";
    grab[low] = free[low] ? V(free[low]) : butt.clone().addScaledVector(along, -L * (P.grip || 0.36));
    for (const s of ["L", "R"]) {
      const m = s === "L" ? 1 : -1;
      const a = shoulder(s); const b = grab[s];
      const pole = side.clone().multiplyScalar(m * 0.9).addScaledVector(up, b.y > a.y ? 0.1 : -0.8).addScaledVector(front, -0.5);
      const e = this.joint(a, b, a1, a2, pole);
      const out = side.clone().multiplyScalar(m);
      const inner = a.clone().addScaledVector(out, -0.34).addScaledVector(up, -0.02);
      this.limbs[`arm${s}`].set(inner, e, b.clone().lerp(e, 0.24), out);
      const h = this.parts[`ha${s}`];
      const y = b.clone().sub(e).normalize();
      const z = (g ? front : along).clone(); const x = new THREE.Vector3().crossVectors(y, z); if (x.lengthSq() < 1e-3) x.set(1, 0, 0); x.normalize();
      h.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, new THREE.Vector3().crossVectors(x, y)));
      h.position.copy(b);

      const hj = hip.clone().add(new THREE.Vector3(m * 0.4 * this.W, -0.15, 0));
      const ank = V(P[s]);
      const turn = P[`${s}t`];
      const toe = new THREE.Vector3(Math.sin(turn), 0, Math.cos(turn));
      const down = g && Math.abs(ank.x) > 1.45 && hip.y < 2.2;
      const kn = this.joint(hj, ank, 1.42, 1.5, down ? new THREE.Vector3(-m * 0.2, -0.6, 1) : toe.clone().multiplyScalar(1).add(new THREE.Vector3(m * 0.25, 0.1, 0.35)));
      if (kn.y < 0.4) kn.y = 0.4;
      const outside = side.clone().multiplyScalar(m);
      const cuff = hj.clone().lerp(kn, 0.93);
      thighs.push([hj, cuff, 0.49 * this.W + (g ? 0.13 : 0.08)]);
      this.limbs[`leg${s}`].set(hj, hj.clone().lerp(cuff, 0.5).addScaledVector(toe, 0.05), cuff, outside);
      this.limbs[`sock${s}`].set(hj.clone().lerp(kn, 0.55), kn, ank.clone().add(new THREE.Vector3(0, 0.16, 0)), outside);
      const ft = this.parts[`ft${s}`];
      ft.position.copy(ank);
      ft.rotation.set(Math.min(1.1, Math.max(0, ank.y - 0.36) * 0.75), turn, 0);
      if (g) {
        const [pd] = this.between(`pd${s}`, kn, ank, down ? new THREE.Vector3(0, 0.05, 1) : toe);
        pd.position.copy(kn).add(ank).multiplyScalar(0.5);
        pd.rotateX(Math.PI); pd.rotateY(Math.PI);
      }
    }
    this.sweater.pose(hip.clone().addScaledVector(up, -drop), side, up, front, tall, thighs);
    const [shaft] = this.between("shaft", heel, butt, front); shaft.scale.y = L; shaft.position.copy(heel).add(butt).multiplyScalar(0.5);
    const [knob] = this.between("knob", heel, butt, front); knob.position.copy(butt).addScaledVector(along, -0.15);
    const [logo] = this.between("logo", heel, butt, front); logo.position.copy(heel).addScaledVector(along, L * 0.52);
    if (parts.paddle) { const [q] = this.between("paddle", heel, butt, front); q.scale.y = 1.7; q.position.copy(heel).addScaledVector(along, 0.95); }
    parts.blade.position.copy(heel);
    // the blade runs away from the hands, flat to the ice when it is down there
    const flat = new THREE.Vector3(-along.x, 0, -along.z);
    if (heel.y < 0.8 && flat.lengthSq() > 0.02) {
      flat.normalize();
      const s = lefty ? 1 : -1;
      const fwd = new THREE.Vector3(flat.x * 0.35 + s * 0.2, 0, Math.abs(flat.z) * 0.6 + 0.5).normalize();
      parts.blade.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), fwd);
    } else {
      const f = front.clone().addScaledVector(along, -front.dot(along)).normalize();
      const x = new THREE.Vector3().crossVectors(along, f).normalize();
      parts.blade.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, along, f));
    }
    this.heel = heel;
    if (parts.cup) {
      parts.cup.position.copy(grab.L).add(grab.R).multiplyScalar(0.5);
      ["shaft", "paddle", "blade", "knob", "logo"].forEach((k) => { if (parts[k]) parts[k].visible = false; });
    }
    this.man.position.y = P.y || 0;
  }

  puckAt(t) {
    const p = this.puck;
    const k = this.move;
    p.visible = !!this.heel;
    if (!this.heel) return;
    const s = this.hand === "R" ? -1 : 1;
    const by = () => { p.position.set(this.heel.x + s * 0.15, 0.06, this.heel.z + 0.55); };
    const shot = k === "wrist" ? 0.66 : k === "slap" ? 1.0 : null;
    if (this.info.goalie) {
      const at = { glove: [2.0, 5.2, 0.6], blocker: [-2.2, 4.4, 0.8], butterfly: [0.8, 0.9, 1.0] }[k];
      if (!at || t > (k === "glove" ? 1.6 : 1.1)) { p.visible = false; return; }
      const q = Math.min(1, t / 0.3);
      if (t < 0.3) p.position.set(at[0] * s * q, 0.5 + (at[1] - 0.5) * q, 13 - (13 - at[2]) * q);
      else if (k === "glove") { const h = this.parts.haL?.position; const r = this.parts.haR?.position; const hh = s > 0 ? h : r; p.position.set(hh.x, hh.y + 0.25, hh.z + 0.2); } else p.position.set(at[0] * s * (1 + (t - 0.3) * 4), Math.max(0.06, at[1] - (t - 0.3) * 7), at[2] + (t - 0.3) * 6);
    } else if (shot != null && t >= shot) {
      const f = t - shot;
      if (f > 0.7) { p.visible = false; return; }
      p.position.set(1.2 * s - f * 3 * s, 0.1 + f * (k === "slap" ? 4 : 7), 2.6 + f * (k === "slap" ? 34 : 26));
    } else if (shot != null && k === "slap") p.position.set(1.35 * s, 0.06, 2.55);
    else if (["skate", "deke", "wrist", "stand"].includes(k) || t < 0) by();
    else p.visible = false;
  }

  size() {
    const w = this.host.clientWidth || 1; const h = this.host.clientHeight || 1;
    this.r.setPixelRatio(Math.min(this.sharp || 1.75, window.devicePixelRatio || 1));
    this.r.setSize(w, h, false);
    this.cam.aspect = w / h;
    this.wideShot = Math.max(1, 0.78 / this.cam.aspect);
    this.cam.updateProjectionMatrix();
  }

  loop() {
    this.raf = requestAnimationFrame(this.loop);
    if (!this.info || document.hidden) return;
    const now = this.clock.getElapsedTime();
    const dt = Math.min(0.05, now - (this.last || now)); this.last = now;
    const t = now - this.t0;
    if (LENGTH[this.move] && t > LENGTH[this.move] + 0.65 && this.move !== "cup") { this.move = "stand"; this.t0 = now; this.from = null; this.onMoveEnd?.(); }
    let P = poseAt(this.move, now - this.t0 + (this.move === "stand" ? now : 0), this.info.goalie);
    if (this.hand === "R") P = mirror(P);
    this.pose = P;
    this.apply(P);
    this.sweater?.run(dt);
    this.puckAt(now - this.t0); this.puckOn = this.puck.visible;
    if (this.move === "skate") { this.iceTex.offset.y += dt * 1.5; } 
    if (this.spin) { this.sway = (this.sway || 0) + dt * 0.4; this.yaw = 0.35 + Math.sin(this.sway) * 0.95; }   // mostly his front, a look at the name bar at each end
    this.man.scale.set(1, this.tall, 1);
    (this.rain || []).forEach((o, i) => {
      o.position.y -= dt * (1.5 + (i % 5) * 0.28); if (o.position.y < 0) o.position.y = 11;
      o.rotation.set(now * (1.4 + (i % 4)), now * (0.8 + (i % 3)), i);
    });
    this.blob.position.x = P.hip[0]; this.blob.scale.setScalar(1 - (P.y || 0) * 0.2);
    const r = this.far * this.wideShot; const c = Math.cos(this.tilt);
    this.cam.position.set(Math.sin(this.yaw) * r * c, 3.3 + Math.sin(this.tilt) * r, Math.cos(this.yaw) * r * c);
    this.up = (this.up || 0) + ((LIFTS.has(this.move) ? 1 : 0) - (this.up || 0)) * Math.min(1, dt * 5);   // arms going up: step back to keep them in
    this.cam.position.multiplyScalar(1 + this.up * 0.28);
    const near = Math.max(0, Math.min(1, (11 - this.far) / 6.5));      // zooming in goes to his face
    const eye = this.parts.head ? this.parts.head.position : { x: 0, y: 5, z: 0 };
    this.cam.position.y += (eye.y * this.tall - 3.1) * near;
    this.cam.lookAt(eye.x * near, 3.1 + this.up * 1.1 + (eye.y * this.tall - 3.1) * near, eye.z * near);
    // a slow machine gets a softer picture, never a slow one
    if (dt > 0) { this.slow = (this.slow ?? dt) * 0.95 + dt * 0.05; if (now - this.t0 > 1.5 && this.slow > 0.03 && (this.sharp || 1.75) > 0.8) { this.sharp = Math.max(0.75, Math.min(this.sharp || 1.75, window.devicePixelRatio || 1) * 0.8); this.slow = 0.016; this.size(); } }
    // the ice holds a faint picture of him: draw him upside down first, then the ice over it
    this.ice1.visible = false; this.blob.visible = false; this.man.scale.y = -this.tall; this.puck.visible = false; const was = this.man.position.y; this.man.position.y = -was;
    this.r.autoClear = true; this.r.shadowMap.autoUpdate = false; this.r.render(this.scene, this.cam);
    this.ice1.visible = true; this.blob.visible = true; this.man.scale.y = this.tall; this.man.position.y = was; this.puck.visible = this.puckOn;
    this.r.autoClear = false; this.r.clearDepth(); this.r.shadowMap.autoUpdate = true; const bg = this.scene.background; this.scene.background = null;
    this.r.render(this.scene, this.cam); this.scene.background = bg;
  }

  turn(dx, dy) { this.spin = false; this.yaw -= dx * 0.01; this.tilt = Math.max(-0.12, Math.min(0.9, this.tilt + dy * 0.006)); }
  zoom(k) { this.far = Math.max(4.2, Math.min(20, this.far * k)); }

  photo(caption) {
    const src = this.r.domElement;
    const k = Math.max(1, 1100 / src.height);
    return canvas(Math.round(src.width * k), Math.round(src.height * k), (x, w, h) => {
      x.drawImage(src, 0, 0, w, h);
      x.fillStyle = INK; x.fillRect(0, h - h * 0.11, w, h * 0.11);
      x.fillStyle = "#ffcf1f"; x.font = `400 ${Math.round(h * 0.06)}px "Luckiest Guy", "Archivo Black", sans-serif`; x.textBaseline = "middle";
      x.fillText(caption, w * 0.03, h - h * 0.048, w * 0.94);
    }).toDataURL("image/png");
  }

  dispose() {
    cancelAnimationFrame(this.raf);
    this.ro.disconnect();
    [...this.trash, ...(this.wear || [])].forEach((x) => x.dispose());
    this.r.dispose();
    this.r.forceContextLoss();
    this.r.domElement.remove();
  }
}
