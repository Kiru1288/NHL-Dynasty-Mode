/* The live rink, drawn as a 16-bit style picture: a tilted sheet of ice, thick boards, fans all round, players on the
   benches, upright pixel skaters, a follow camera and short effects.

   How it stays sharp: the building is painted into a small picture and blown up by a whole number, the skaters are
   drawn upright on top at the same whole-number size, and every position is rounded to a screen pixel. Nothing on
   this layer is ever tilted or smoothed by the browser. */
import { SkaterArt, FT, POSE, INK, SPRITE_W, SPRITE_H, FOOT_X, FOOT_Y, poseFrame, dirOf, drawNumber, makeKit, makeOfficial, rgb, mix, pack, readable } from "./pixelSkaters";
import { signalFor, isGoalie } from "./pixelMoves";
import { drop, mayAct, seat } from "./details";

const A = 0.6; // depth of the ice as seen by the camera
const K = 0.0018; // how much nearer things grow
const UP = 0.86; // how tall upright things look
const T = 5; // texture pixels per foot
const TX = 118; // texture half width, feet
const TY = 62;
const TW = TX * 2 * T;
const TH = TY * 2 * T;
const ICE = Math.sqrt(3); // the sheet has three times the ice for every man on it, so a play has room to open up
const ROOM = 0.7 / ICE; // how big a skater is drawn against the ice: under 1 leaves open ice between them
const NEARER = 0.84; // and the camera comes in, so the ice itself is bigger on the screen
const WALL = 3.6; // height of the boards, feet
const GLASS = 8.2;
const NET_X = 89;
const ADS = ["NHL DYNASTY", "", "ZAMBONI FUEL", "PUCKSTOP", "", "ICEBOX COLA", "BENCH BOSS", ""];
const ZEBRAS = [["ref0", true], ["ref1", true], ["line0", false], ["line1", false]];
const TAU = Math.PI * 2;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const hash = (n) => {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
};
const persp = (y) => 1 / (1 - K * y);
const inside = (x, y, grow = 0) => {
  const ax = Math.abs(x) - 72;
  const ay = Math.abs(y) - 14.5;
  const r = 28 + grow;
  if (ax <= 0) return Math.abs(y) <= 42.5 + grow;
  if (ay <= 0) return Math.abs(x) <= 100 + grow;
  return ax * ax + ay * ay <= r * r;
};

/** Points around the boards (or a ring outside them), with the distance walked so far. */
function ring(grow, step) {
  const r = 28 + grow;
  const pts = [];
  const arc = (Math.PI / 2) * r;
  const legs = [[144, (q) => [-72 + q, -14.5 - r]], [arc, (q) => [72 + Math.sin(q / r) * r, -14.5 - Math.cos(q / r) * r]], [29, (q) => [72 + r, -14.5 + q]],
    [arc, (q) => [72 + Math.cos(q / r) * r, 14.5 + Math.sin(q / r) * r]], [144, (q) => [72 - q, 14.5 + r]], [arc, (q) => [-72 - Math.sin(q / r) * r, 14.5 + Math.cos(q / r) * r]],
    [29, (q) => [-72 - r, 14.5 - q]], [arc, (q) => [-72 - Math.cos(q / r) * r, -14.5 - Math.sin(q / r) * r]]];
  let base = 0;
  legs.forEach(([len, at], leg) => {
    const n = Math.max(1, Math.round(len / step));
    for (let i = 0; i < n; i += 1) {
      const [x, y] = at((len * i) / n);
      pts.push({ x, y, u: base + (len * i) / n, leg });
    }
    base += len;
  });
  return pts;
}

/* ---------- the ice picture ---------- */
function stencil(text, w, h, size, font) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const x = c.getContext("2d", { willReadFrequently: true });
  if (!x || !text) return null;
  x.font = `${size}px ${font}`;
  x.textAlign = "center";
  x.textBaseline = "middle";
  x.fillText(text, w / 2, h / 2 + size * 0.05, w - 4);
  return x.getImageData(0, 0, w, h).data;
}

/** A name set around the centre circle: read from the bench side, top half and bottom half. */
function ringText(name) {
  if (!name) return null;
  const s = 38 * T;
  const c = document.createElement("canvas");
  c.width = s;
  c.height = s;
  const x = c.getContext("2d", { willReadFrequently: true });
  if (!x || !x.translate) return null;
  x.font = `${2.7 * T}px 'Archivo Black', Impact, sans-serif`;
  x.textAlign = "center";
  x.textBaseline = "middle";
  const step = Math.min(0.155, 2.3 / name.length);
  [1, -1].forEach((up) =>
    [...name].forEach((ch, i) => {
      const a = (i - (name.length - 1) / 2) * step;
      x.save();
      x.translate(s / 2, s / 2);
      x.rotate(up > 0 ? a : -a);
      x.fillText(ch, 0, -up * 17 * T);
      x.restore();
    })
  );
  return x.getImageData(0, 0, s, s).data;
}

function paintIce(home, abbr, arena = {}) {
  const px = new Uint32Array(TW * TH);
  const base = mix([211, 232, 248], rgb(arena.ice_tint || "#d3e8f8"), 0.5);
  const ice = [pack(base), pack(mix(base, [150, 190, 225], 0.14)), pack(mix(base, [255, 255, 255], 0.35))];
  const floor = arena.outdoor ? [pack([226, 235, 244]), pack([212, 225, 238])] : [pack([17, 20, 30]), pack([13, 16, 24])];
  for (let j = 0; j < TH; j += 1)
    for (let i = 0; i < TW; i += 1) {
      const x = i / T - TX;
      const y = j / T - TY;
      if (inside(x, y)) {
        const h = hash(i * 0.37 + j * 57.3);
        px[j * TW + i] = h < 0.035 ? ice[1] : ((i + j * 2) % 260 < 26 ? ice[2] : ice[0]);
      } else px[j * TW + i] = floor[((i >> 3) + (j >> 3)) & 1];
    }
  const area = (x0, y0, x1, y1, col, ok) => {
    for (let j = Math.max(0, Math.floor((y0 + TY) * T)); j < Math.min(TH, Math.ceil((y1 + TY) * T)); j += 1)
      for (let i = Math.max(0, Math.floor((x0 + TX) * T)); i < Math.min(TW, Math.ceil((x1 + TX) * T)); i += 1) {
        const x = (i + 0.5) / T - TX;
        const y = (j + 0.5) / T - TY;
        if (inside(x, y) && (!ok || ok(x, y, i, j))) px[j * TW + i] = col;
      }
  };
  // The camera squashes depth, so lines running across the screen are painted a little thicker to come out even.
  const box = (x0, y0, x1, y1, col) => area(x0, y0, x1, y1, col);
  const circle = (cx, cy, r0, r1, col, ok) => {
    const ringed = r0 > 0;
    area(cx - r1 - 0.5, cy - r1 - 0.5, cx + r1 + 0.5, cy + r1 + 0.5, col, (x, y) => {
      const d = Math.hypot(x - cx, y - cy);
      const fat = ringed ? (Math.abs(y - cy) / Math.max(0.1, d)) * 0.32 : 0;
      return d >= r0 - fat && d <= r1 + fat && (!ok || ok(x, y));
    });
  };
  const red = pack([214, 40, 60]);
  const middle = arena.center_line ? pack(rgb(arena.center_line)) : red;
  const blue = pack([38, 84, 190]);
  const thin = 0.42;
  const tint = pack(mix(rgb(home), [211, 232, 248], 0.55));
  const word = stencil(abbr, 24 * T, 20 * T, 11 * T, "'Archivo Black', Impact, sans-serif");
  circle(0, 0, 0, 12.6, pack(mix(rgb(home), base, 0.84)));
  if (word && !arena.logo) area(-12, -10, 12, 10, tint, (x, y, i, j) => word[((j - (TY - 10) * T) * 24 * T + (i - (TX - 12) * T)) * 4 + 3] > 120);
  box(-0.5, -43, 0.5, 43, middle);
  for (let y = -42; y < 43; y += 2) box(-0.2, y, 0.2, y + 0.7, ice[2]);
  [-1, 1].forEach((s) => {
    box(s * 25.5 - 0.5, -43, s * 25.5 + 0.5, 43, blue);
    box(s * NET_X - thin / 2, -43, s * NET_X + thin / 2, 43, red);
    circle(s * NET_X, 0, 0, 6, pack([120, 176, 236]), (x, y) => s * x < NET_X && Math.abs(y) <= 4.1);
    circle(s * NET_X, 0, 5.7, 6.1, red, (x, y) => s * x < NET_X && Math.abs(y) <= 4.1);
    [-4.1, 4.1].forEach((y) => box(s > 0 ? 84.6 : -NET_X, y - 0.35, s > 0 ? NET_X : -84.6, y + 0.35, red));
    for (let q = 0; q <= 11; q += 0.1) [-1, 1].forEach((v) => box(s * (NET_X + q) - 0.2, v * (9 + q * 0.45) - 0.35, s * (NET_X + q) + 0.2, v * (9 + q * 0.45) + 0.35, red));
    [-22, 22].forEach((cy) => {
      circle(s * 69, cy, 14.75, 15.2, red);
      circle(s * 69, cy, 0, 1.1, red);
      circle(s * 20, cy, 0, 1.1, red);
      [-1, 1].forEach((a) => {
        [-1, 1].forEach((b) => {
          box(s * 69 + a * 4 - 2, cy + b * 1.1 - 0.35, s * 69 + a * 4 + 2, cy + b * 1.1 + 0.35, red);
          box(s * 69 + a * 2 - 0.2, cy + (b > 0 ? 1.1 : -4.1), s * 69 + a * 2 + 0.2, cy + (b > 0 ? 4.1 : -1.1), red);
          box(s * 69 + a * 2.9 - 0.2, cy + b * 16 - 1, s * 69 + a * 2.9 + 0.2, cy + b * 16 + 1, red);
        });
      });
    });
  });
  circle(0, 0, 14.75, 15.2, blue);
  // the building's name around the centre circle, and house marks between the lines
  const ring = ringText(String(arena.name || "").toUpperCase());
  const faint = pack(mix(rgb(home), base, 0.42));
  if (ring) area(-19, -19, 19, 19, faint, (x, y, i, j) => Math.hypot(x, y) > 15.4 && Math.abs(x) > 0.9 && ring[((j - (TY - 19) * T) * 38 * T + (i - (TX - 19) * T)) * 4 + 3] > 110);
  const marks = (arena.board_ads || []).map((q) => String(q?.name || "").toUpperCase()).filter(Boolean);
  [[-13.5, -31], [13.5, -31], [-13.5, 31], [13.5, 31]].forEach(([mx, my], n) => {
    const t = stencil((marks[n % Math.max(1, marks.length)] || ["NHL DYNASTY", "PUCKSTOP", "ICEBOX COLA", "BENCH BOSS"][n]).slice(0, 14), 20 * T, 5 * T, 3 * T, "'Archivo Black', Impact, sans-serif");
    if (t) area(mx - 10, my - 2.5, mx + 10, my + 2.5, n % 2 ? pack(mix([40, 110, 170], base, 0.45)) : faint, (x, y, i, j) => t[((j - Math.round((my - 2.5 + TY) * T)) * 20 * T + (i - Math.round((mx - 10 + TX) * T))) * 4 + 3] > 120);
  });
  if (!arena.logo) circle(0, 0, 0, 0.9, blue);
  circle(0, -42.5, 9.75, 10.2, red);
  return px;
}

/** The board face: white with a team cap, a yellow kick plate and solid ads. */
function paintBoards(home, kick) {
  const h = 18;
  const w = 144 * T;
  const px = new Uint32Array(w * h);
  const team = rgb(home);
  const foot = pack(rgb(kick || "#ffcf1f"));
  const row = (v) => (v < 2 ? pack(team) : v < 3 ? pack(rgb(INK)) : v > h - 4 ? foot : v > h - 5 ? pack(rgb(INK)) : pack([246, 246, 240]));
  for (let j = 0; j < h; j += 1) for (let i = 0; i < w; i += 1) px[j * w + i] = row(j);
  const cell = 18 * T;
  for (let n = 0; n < 8; n += 1) {
    if (!ADS[n]) for (let j = 3; j < h - 4; j += 1) for (let i = 4; i < cell - 4; i += 1) px[j * w + n * cell + i] = pack(team);
  }
  return { px, w, h, plain: Array.from({ length: h }, (_, j) => row(j)) };
}

/** One pixel fan, sitting or up with the arms in the air. */
/** The house lights are down and the ice is lit: the stands sit back in the dark. */
const unlit = (h) => `rgb(${rgb(h).map((x) => Math.round(x * 0.56)).join(",")})`;

function paintFan(shirt, skin, hair, up) {
  const c = document.createElement("canvas");
  c.width = 9;
  c.height = 12;
  const x = c.getContext("2d");
  if (!x) return c;
  const dot = (col, X, Y, W = 1, H = 1) => {
    x.fillStyle = col;
    x.fillRect(X, Y, W, H);
  };
  const y = up ? 3 : 5;
  dot(INK, 1, y + 3, 7, 12 - y - 3);
  dot(INK, 2, y - 1, 5, 5);
  dot(shirt, 2, y + 4, 5, 12 - y - 4);
  dot(skin, 3, y, 3, 3);
  dot(hair, 3, y, 3, 1);
  if (up) {
    dot(shirt, 1, y, 1, 4);
    dot(shirt, 7, y, 1, 4);
    dot(skin, 1, y - 2, 1, 2);
    dot(skin, 7, y - 2, 1, 2);
  }
  return c;
}

export default class PixelRink {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.low = document.createElement("canvas");
    this.lctx = this.low.getContext("2d");
    this.art = new SkaterArt();
    this.men3 = null;   // the 3D players, once they are ready
    this.kits = {};
    this.cam = { x: 0, y: 0, ft: 200, vx: 0, set: false };
    this.mem = new Map(); // what each man was doing last time: pose start, distance skated
    this.fx = [];
    this.trail = [];
    this.tags = new Map();
    this.walls = ring(0, 2);
    this.fans = [];
    for (let r = 0; r < 9; r += 1)
      ring(4.4 + r * 2.1, 1.9).forEach((p, i) => {
        if (p.y > 30 || (r < 2 && Math.abs(p.x) < 17 && p.y < 0)) return;
        const h = hash(i * 3.1 + r * 71);
        if (h < 0.05) return;
        this.fans.push({ x: p.x + (h - 0.5), y: p.y, z: 3.2 + r * 1.75, k: Math.floor(h * 977) % 10, h, r });
      });
    this.fans.sort((a, b) => a.y - b.y || b.z - a.z);
    this.bulge = { side: 0, t: -1e9 };
    this.shake = -1e9;
    this.lamp = { side: 0, t: -1e9 };
    this.jump = { t: -1e9, side: null };
    this.stand = -1e9;
    this.sing = { side: "home", t: -1e9 };
    this.seats = { kind: "", t: -1e9 };
    this.acts = new Map();
    this.dropped = [];
    this.hover = null;
    this.select = null;
    this.mouse = null;
    this.reduced = false;
    this.full = false;
    this.skates = 0;
  }

  /* ---------- set-up ---------- */
  setTeams(colors, teams) {
    const h = colors.home;
    const a = colors.away;
    const arena = { ...(teams?.home?.look?.arena || {}), logo: !!this.logo };
    this.arena = arena;
    this.out = arena.outdoor || null; // under the open sky: snow on the field around the rink, the stands set back, snow in the air
    this.dark = this.out ? 0xffc4b09a : 0xff140d0a;
    this.kits = { home: makeKit(h.uniform), away: makeKit(a.uniform) };
    this.zebra = [makeOfficial(true), makeOfficial(false)];
    this.col = { home: h.kit, away: a.trim };
    this.abbr = { home: teams?.home?.abbr || "", away: teams?.away?.abbr || "" };
    this.clean = paintIce(h.kit, this.abbr.home, arena);
    this.tex = new Uint32Array(this.clean);
    this.boards = paintBoards(arena.rail_color || h.kit, arena.kick_color);
    const names = (arena.board_ads || []).map((x) => String(x?.name || "").toUpperCase()).filter(Boolean);
    this.ads = names.length ? ADS.map((x, i) => (x ? names[i % names.length].slice(0, 16) : "")) : ADS;
    if (this.out) this.ads = this.ads.map((x) => (x ? String(this.out.title || "").toUpperCase().slice(0, 16) : ""));
    const seat = arena.seat_color || h.kit;
    const shirts = [h.kit, seat, h.kit, h.kit, "#f1efe6", "#3a3560", a.trim, arena.seat_accent || h.secondary || h.kit, "#57507e", h.kit];
    const skins = ["#f0c29a", "#c98d63", "#8d5a3b", "#e8b48c"];
    const hairs = ["#2a1d14", "#6b4423", "#d9b26a", "#15112b"];
    this.fanArt = shirts.map((s, i) => [0, 1].map((up) => paintFan(this.out ? s : unlit(s), this.out ? skins[i % 4] : unlit(skins[i % 4]), hairs[(i * 3) % 4], up)));
    this.tags.clear();
    this.night = null;
  }

  /** The club's own mark, painted at centre ice. */
  setPower(p) {
    this.power = p || null;
  }

  /** The time left on the power play, painted on the ice at both ends. */
  powerOnIce() {
    const p = this.power;
    if (!p) return;
    const c = this.ctx;
    [-1, 1].forEach((s) => {
      const [X, Y] = this.at(s * 43, 0);
      const z = this.Z * persp(0);
      if (X < -z * 14 || X > this.W + z * 14) return;
      c.save();
      c.translate(Math.round(X), Math.round(Y));
      c.scale(1, A * 1.15);
      c.globalAlpha = 0.62;
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillStyle = INK;
      c.font = `${Math.round(z * 7)}px 'Archivo Black', Impact, sans-serif`;
      c.fillText(p.time, 0, 0);
      c.fillStyle = "#c81e36";
      c.font = `700 ${Math.round(z * 2.4)}px Silkscreen, monospace`;
      c.fillText(p.word, 0, -z * 5.4);
      c.restore();
    });
  }

  /** 3D players instead of pixel ones. ask(info) gets a man's head as a picture. */
  setMen(on, ask) {
    this.want3 = on; this.askHead = ask;
    if (!on) { this.men3?.dispose(); this.men3 = null; return; }
    if (this.men3 || this.making || typeof OffscreenCanvas === "undefined") return;
    this.making = import("./iceMen").then(({ IceMen }) => { if (!this.want3) return; this.men3 = new IceMen(); Object.entries(this.crests || {}).forEach(([s, im]) => this.men3.setCrest(s, im)); }).catch(() => { /* no 3D here: the pixel players stay */ }).finally(() => { this.making = null; });
  }

  setCrest(side, img) { (this.crests = this.crests || {})[side] = img; this.men3?.setCrest(side, img); }

  /** Draw everybody who is on the picture this frame, before the painting starts. */
  pose3(list, dt) {
    const I = this.men3; if (!I) return;
    I.start(); this.seen3 = this.seen3 || new Map();
    const add = (d) => { if (d.kit.suit || d.px < -90 * d.S || d.px > this.W + 90 * d.S || d.py < -40 * d.S || d.py > this.H + 90 * d.S) return; const pitch = this.eye ? Math.min(1.15, Math.atan2(this.eye.h - 3, Math.max(5, this.depth(d.wx, d.y)))) : 0.48; I.add(d, d.rig, d.yaw, pitch, dt, d.id); };
    list.forEach(add); this.seen3.forEach(add); this.seen3.clear();     // the benches come from what was seen a moment ago
    I.draw();
    while (I.asked.length) { const [id, info, , slot] = I.asked.shift(); const p = this.askHead?.({ ...info, id: info.side === "ref" ? `official ${id}` : id }); p?.then((pic) => { if (this.men3 === I && I.looks.get(id) === slot) I.paintFace(slot.i, pic, info.skin); }, () => {}); }
  }

  setLogo(img) {
    this.logo = img || null;
  }

  logoOnIce() {
    if (!this.logo) return;
    const c = this.ctx;
    const scale = clamp(Number(this.arena?.ice_logo_scale) || 1, 0.6, 1.25);
    const r = 13.9 * scale;
    const iw = this.logo.naturalWidth || this.logo.width || 1;
    const ih = this.logo.naturalHeight || this.logo.height || 1;
    const k = (2 * r) / Math.max(Math.hypot(iw, ih) * 0.94, iw, ih); // as big as the circle allows, whatever its shape
    const [X, Y] = this.at(0, 0);
    const w = iw * k * this.Z;
    const h = ih * k * this.Z * A * 1.06;
    if (X + w < 0 || X - w > this.W) return;
    c.save();
    c.imageSmoothingEnabled = true;
    c.globalAlpha = 0.97;
    c.drawImage(this.logo, Math.round(X - w / 2), Math.round(Y - h / 2), Math.round(w), Math.round(h));
    // the red line runs over the crest, as it does in every building
    const [x0, y0] = this.at(-0.5, -14.6);
    const [x1] = this.at(0.5, -14.6);
    const [x2, y2] = this.at(0.5, 14.6);
    const [x3] = this.at(-0.5, 14.6);
    c.globalAlpha = 0.5;
    c.fillStyle = this.arena?.center_line || "#d6283c";
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1, y0);
    c.lineTo(x2, y2);
    c.lineTo(x3, y2);
    c.fill();
    c.restore();
    c.imageSmoothingEnabled = false;
  }

  /** Two referees and two linesmen: one referee deep in the end being attacked, one behind the play, a linesman on each blue
   *  line. They signal what was called, and a linesman drops the puck. */
  officials(fr, now, dt, list) {
    const pk = fr.pk || [0, 0];
    const e = pk[0] > 18 ? 1 : pk[0] < -18 ? -1 : this.refEnd || 1;
    this.refEnd = e;
    const sig = fr.signal || {};
    const spot = fr.dot;
    const wall = pk[1] < 0 ? 1 : -1; // stay on the side the puck is not
    const goals = [[e * 92, wall * 32], [e * 22 + (pk[0] - e * 40) * 0.25, -wall * 38], [25.5, 38.5 * (pk[0] > 0 ? -1 : 1) * (Math.abs(pk[0]) < 60 ? 1 : 0.95)], [-25.5, 38.5 * (pk[0] > 0 ? 1 : -1)]];
    if (spot) goals[spot[0] >= 0 ? 2 : 3] = [spot[0], spot[1] - 3.4];
    const fights = fr.fight || [];
    if (fights.length) {
      // the linesmen stand off until it is time to step in; with a brawl each official takes a pair, the next one to finish first
      const over = fights.filter((f) => f[2]);
      const order = [...over, ...fights.filter((f) => !f[2])];
      [2, 3, 1, 0].forEach((i, n) => {
        const f = order.length > 1 ? order[n % order.length] : n < 2 ? order[0] : null;
        if (!f) return;
        const near = f[2] ? 2.2 : 8.5;
        goals[i] = [f[0] + (n % 2 ? near : -near), f[1] + (order.length > 1 ? (n < order.length ? 1.5 : -3) : 1.5)];
      });
    }
    if (!this.refs) this.refs = goals.map((g) => [...g]);
    ZEBRAS.forEach(([id, chief], i) => {
      const p = this.refs[i];
      let [gx, gy] = goals[i];
      list.forEach((d) => {
        if (!fights.length && Math.hypot(d.wx - gx, d.y - gy) < 7 && !spot) gx += d.wx > gx ? -8 : 8; // out of a player's way, along the boards
      });
      const dx = gx - p[0];
      const dy = gy - p[1];
      const d = Math.hypot(dx, dy);
      const step = Math.min(d, Math.min(d * 1.6, 25) * Math.max(dt, 0));
      if (d > 90) {
        p[0] = gx;
        p[1] = gy;
      } else if (d > 0.4) {
        p[0] += (dx / d) * step;
        p[1] += (dy / d) * step;
      }
      const moving = dt > 0 && step / dt > 3;
      let pose = moving ? POSE.stride : POSE.glide;
      let face = (Math.atan2(moving ? dy : pk[1] - p[1], moving ? dx : pk[0] - p[0]) * 180) / Math.PI;
      const caller = sig.kind === "goal" || sig.kind === "penalty" || sig.kind === "delayed" ? (i === 0 ? sig.kind : null) : sig.kind && i === (pk[0] >= 0 ? 2 : 3) && !spot ? sig.kind : null;
      if (caller) {
        pose = caller === "goal" ? POSE.point : POSE.arm;
        // arm up first, then he shows what it was for
        if (caller === "penalty" && signalFor(sig.what) && now - (this.callAt || now) > 900) pose = signalFor(sig.what);
        if (caller === "penalty" && !this.callAt) this.callAt = now;
        if (pose !== POSE.arm && caller === "penalty") face = 90; // to the crowd and the benches
        face = caller === "goal" ? (Math.atan2(-p[1], e * NET_X - p[0]) * 180) / Math.PI : face;
      }
      if (i === 0 && sig.kind !== "penalty") this.callAt = 0;
      if (i === 0 && !caller && now - (this.wash || -9e9) < 1300) {
        pose = signalFor("no_call"); // he saw it: play on
        face = (Math.atan2(pk[1] - p[1], pk[0] - p[0]) * 180) / Math.PI;
      }
      if (i === 1 && this.bump && now - this.bump.t < 1500) {
        // the one who could not get out of the way
        if (now - this.bump.t < 60) [p[0], p[1]] = [this.bump.x + 2.5, this.bump.y + 1.5];
        pose = POSE.fall;
      }
      const m = this.man(id, p[0], p[1], face, pose, { side: "ref", hand: "L" }, now, dt, { reach: null, kit: this.zebra[chief ? 0 : 1] });
      m.ref = true;
      m.call = caller;
      list.push(m);
    });
  }

  /** House lights down: everything sinks into the dark except where a spotlight falls. */
  nightfall(dark, spots, now) {
    const w = Math.ceil(this.W / 4);
    const h = Math.ceil(this.H / 4);
    if (!this.veil) this.veil = document.createElement("canvas");
    if (this.veil.width !== w || this.veil.height !== h) {
      this.veil.width = w;
      this.veil.height = h;
    }
    const x = this.veil.getContext("2d");
    x.globalCompositeOperation = "source-over";
    x.clearRect(0, 0, w, h);
    x.fillStyle = `rgba(3,5,14,${dark})`;
    x.fillRect(0, 0, w, h);
    const beams = [];
    spots.forEach(([sx, sy, ft, z = 0]) => {
      const [X, Y] = this.at(sx, sy, z);
      if (X < -4000) return;
      const k = this.eye ? this.eye.f / Math.max(6, this.depth(sx, sy)) : this.Z;
      const r = Math.max(6, (ft * k) / 4);
      x.save();
      x.translate(X / 4, Y / 4);
      x.scale(1, 0.62);
      const g = x.createRadialGradient(0, 0, r * 0.45, 0, 0, r);
      g.addColorStop(0, "rgba(0,0,0,1)");
      g.addColorStop(1, "rgba(0,0,0,0)");
      x.globalCompositeOperation = "destination-out";
      x.fillStyle = g;
      x.fillRect(-r, -r, r * 2, r * 2);
      x.restore();
      beams.push([X, Y, r * 4]);
    });
    const c = this.ctx;
    c.save();
    c.imageSmoothingEnabled = true;
    c.drawImage(this.veil, 0, 0, this.W, this.H);
    c.globalCompositeOperation = "screen";
    beams.forEach(([X, Y, r], i) => {
      const top = X + (i % 2 ? 1 : -1) * this.W * 0.16;
      const g = c.createLinearGradient(top, 0, X, Y);
      g.addColorStop(0, "rgba(150,190,255,.20)");
      g.addColorStop(1, "rgba(150,190,255,.03)");
      c.fillStyle = g;
      c.beginPath();
      c.moveTo(top - 6, 0);
      c.lineTo(top + 6, 0);
      c.lineTo(X + r * 0.8, Y);
      c.lineTo(X - r * 0.8, Y);
      c.fill();
    });
    // phones and cameras going off up in the seats
    for (let i = 0; i < 16; i += 1) {
      const q = Math.floor(now / 90) + i * 77;
      if (hash(q) < 0.55) continue;
      c.fillStyle = "rgba(255,255,255,.85)";
      const s = Math.max(2, Math.round(this.W / 520));
      c.fillRect(Math.round(hash(q * 1.7) * this.W), Math.round(hash(q * 2.9) * this.H * 0.26), s, s);
    }
    c.restore();
  }

  /* ---------- the ice resurfacer ---------- */
  /** After twenty minutes the sheet is dull and cut up. */
  scuff() {
    if (!this.tex || !this.clean) return;
    this.done = new Set();
    this.cells = 0;
    for (let x = -98; x < 99; x += 4) for (let y = -40; y < 41; y += 4) this.cells += inside(x, y) ? 1 : 0;
    const t = this.tex;
    for (let j = 0; j < TH; j += 1)
      for (let i = 0; i < TW; i += 1) {
        const x = i / T - TX;
        const y = j / T - TY;
        if (!inside(x, y)) continue;
        const k = j * TW + i;
        const q = this.clean[k];
        const n = hash(k * 0.37);
        const f = n > 0.9 ? 1 : n > 0.62 ? 0.8 : 0.87;
        t[k] = 0xff000000 | (Math.round(((q >> 16) & 255) * f) << 16) | (Math.round(((q >> 8) & 255) * f) << 8) | Math.round((q & 255) * f * 0.99);
      }
  }

  /** What the machine has just gone over: clean, and shining wet. */
  wet(x, y, face, half = 4.6) {
    if (!this.done) return;
    const a = (face * Math.PI) / 180;
    const bx = x - Math.cos(a) * 7;
    const by = y - Math.sin(a) * 7;
    for (let s = -half; s <= half; s += 1 / T)
      for (let l = 0; l < 2; l += 1 / T) {
        const px = bx - Math.sin(a) * s - Math.cos(a) * l;
        const py = by + Math.cos(a) * s - Math.sin(a) * l;
        if (!inside(px, py)) continue;
        const k = Math.floor((py + TY) * T) * TW + Math.floor((px + TX) * T);
        const q = this.clean[k];
        this.tex[k] = 0xff000000 | (Math.min(255, ((q >> 16) & 255) + 10) << 16) | (Math.min(255, ((q >> 8) & 255) + 6) << 8) | Math.min(255, q & 255);
        this.done.add(`${Math.round(px / 4)},${Math.round(py / 4)}`);
      }
  }

  cleaned() {
    return this.done && this.cells ? Math.min(1, this.done.size / (this.cells * 1.06)) : 0;
  }

  /** The machine itself, built from boxes so it reads from any side: tank, snow hopper, seat, driver, conditioner behind. */
  vehicle(v, now) {
    const c = this.ctx;
    const a = (v.face * Math.PI) / 180;
    const fx = Math.cos(a);
    const fy = Math.sin(a);
    const W3 = (l, s, z) => this.at(v.x + fx * l - fy * s, v.y + fy * l + fx * s, z);
    const ground = (l, s) => [v.x + fx * l - fy * s, v.y + fy * l + fx * s];
    const eye = this.eye ? [this.eye.cx, this.eye.cy] : [v.x, v.y + 400];
    const far = (x, y) => (this.eye ? this.depth(x, y) : -y);
    if (this.eye && this.depth(v.x, v.y) < 9) return;
    const sh = [W3(9.5, 4.6, 0), W3(9.5, -4.6, 0), W3(-9, -4.6, 0), W3(-9, 4.6, 0)];
    c.fillStyle = "rgba(8,12,26,.35)";
    c.beginPath();
    sh.forEach(([X, Y], i) => (i ? c.lineTo(X, Y) : c.moveTo(X, Y)));
    c.fill();
    const [r, g, b] = rgb(this.col.home);
    const tint = (k) => `rgb(${[r, g, b].map((q) => Math.round(clamp(q * k + (k > 1 ? 26 : 0), 0, 255))).join(",")})`;
    const grey = (k) => `rgb(${Math.round(210 * k)},${Math.round(218 * k)},${Math.round(232 * k)})`;
    // [from, to along; half width; floor, top; colour]
    const parts = [
      [-9, -6, 4.6, 0.2, 2.2, grey], [-6.5, 6.5, 3.6, 1, 4.6, tint], [0.5, 9, 3.7, 4.6, 7.2, (k) => (k > 1 ? "#f4f8ff" : grey(k))], [-6, -1, 3.4, 4.6, 5, grey],
    ];
    const line = Math.max(1, Math.round(this.W / 1100));
    const face = (pts, col) => {
      c.fillStyle = col;
      c.strokeStyle = INK;
      c.lineWidth = line;
      c.beginPath();
      pts.forEach(([X, Y], i) => (i ? c.lineTo(X, Y) : c.moveTo(X, Y)));
      c.closePath();
      c.fill();
      c.stroke();
    };
    const box = ([l0, l1, s, z0, z1, col]) => {
      const sides = [
        [[l1, -s], [l1, s], [fx, fy], 0.86], [[l0, s], [l0, -s], [-fx, -fy], 0.7], [[l0, -s], [l1, -s], [fy, -fx], 0.62], [[l1, s], [l0, s], [-fy, fx], 0.95],
      ];
      sides.forEach(([p, q, n, k]) => {
        const m = ground((p[0] + q[0]) / 2, (p[1] + q[1]) / 2);
        if ((eye[0] - m[0]) * n[0] + (eye[1] - m[1]) * n[1] <= 0) return;
        face([W3(p[0], p[1], z0), W3(q[0], q[1], z0), W3(q[0], q[1], z1), W3(p[0], p[1], z1)], col(k));
      });
      face([W3(l0, -s, z1), W3(l1, -s, z1), W3(l1, s, z1), W3(l0, s, z1)], col(1.12));
    };
    const driver = () => {
      const [X, Y] = W3(-3.2, 0, 5);
      const k = (this.eye ? this.eye.f / Math.max(9, this.depth(v.x, v.y)) : this.Z) * 1;
      const u = Math.max(1, k * 0.34);
      const R = (x, y, w, h, col) => {
        c.fillStyle = col;
        c.fillRect(Math.round(X + x * u), Math.round(Y + y * u), Math.ceil(w * u), Math.ceil(h * u));
      };
      const nod = Math.sin(now / 260) * 0.25;
      R(-4, -8, 8, 8, INK);
      R(-3.4, -7.6, 6.8, 7.4, v.coat || "#2b3346");
      R(-2.6, -12.4 + nod, 5.2, 5, INK);
      const back = (eye[0] - v.x) * fx + (eye[1] - v.y) * fy < 0; // from behind you see his hair and his cap, not his face
      R(-2, -11.8 + nod, 4, 4, back ? "#4a3222" : "#e0b190");
      if (back) R(-1.6, -8.6 + nod, 3.2, 0.9, "#e0b190");
      R(-2.6, -13 + nod, 5.2, back ? 2.8 : 1.8, tint(1));
      if (v.wave) R(3, -14 + Math.sin(now / 90), 1.8, 6.5, v.coat || "#2b3346");
    };
    const order = parts.map((p) => {
      const m = ground((p[0] + p[1]) / 2, 0);
      return [far(m[0], m[1]) - p[3] * 0.4, () => box(p)];
    });
    const m = ground(-3.2, 0);
    order.push([far(m[0], m[1]) - 2.2, driver]);
    order.sort((p, q) => q[0] - p[0]).forEach(([, f]) => f());
  }

  /** Fresh sheet of ice at the start of a period. */
  flood() {
    if (this.clean) this.tex.set(this.clean);
  }

  resize(w, h, dpr = 1) {
    const W = Math.max(320, Math.round(w * dpr));
    const H = Math.max(160, Math.round(h * dpr));
    if (this.W === W && this.H === H) return;
    this.W = W;
    this.H = H;
    this.canvas.width = W;
    this.canvas.height = H;
    this.scaled = 0;
  }

  /* ---------- camera ---------- */
  widthFor(ft) {
    return this.W / ft;
  }

  fitFull() {
    // the whole sheet, with its boards, has to fit both ways
    return Math.max(214, (this.W / this.H) * 58);
  }

  /** Feet of ice across the picture in ordinary play. A whole-number skater size decides it, so he never looks too big. */
  sheet() {
    const r = this.W / this.H;
    const want = NEARER * (r < 1.5 ? clamp(r * 80, 68, 118) : clamp(r * 46, 108, 140));
    const S = Math.max(1, Math.round(((this.W * ROOM) / want / 4.9) * 2) / 2);
    return clamp((this.W * ROOM) / (S * 4.9), want * 0.97, want * 1.16);
  }

  aim(dt, puck, vel, quiet, speed = 1) {
    const c = this.cam;
    const wide = this.fitFull();
    const fixed = this.full || this.reduced;
    let tx = c.x;
    let ty = 0;
    let tf = c.ft;
    if (fixed) {
      tx = 0;
      tf = wide;
    } else if (puck) {
      const sp = Math.hypot(vel[0], vel[1]);
      // a low, wide window has to stand further back, or the crowd and the benches fall off the picture
      // and a tall, narrow one (a phone) comes closer, or the players are too small to follow
      const base = this.sheet();
      tf = base + clamp((Math.abs(vel[0]) - 18) * 0.5, 0, 18);
      if (Math.abs(puck[0]) > 45 && sp < 30) tf = base - 4;
      if (quiet) tf = base + 6;
      if (this.scrap) tf = this.scrap > 1 ? base * 0.62 : base * 0.46; // a fight is what everybody is looking at
      if (this.close) tf = base * 0.78; // a replay is shown from closer in
      tf = Math.min(tf, wide);
      const want = puck[0] + clamp(vel[0] * 1.05, -30, 30);
      const slack = (this.scrap ? 2 : quiet ? 14 : 7) / Math.max(1, speed); // small moves are ignored, or it would make people sick
      const d = want - c.x;
      tx = Math.abs(d) > slack ? want - Math.sign(d) * slack : c.x;
      ty = this.scrapAt ? puck[1] : puck[1] * 0.55;
    }
    // the director cuts in for a fight and cuts back out when it is over
    const shot = fixed || !this.scrap ? 0 : Math.min(2, this.scrap);
    if (shot !== (this.shotKind || 0)) c.set = false;
    this.shotKind = shot;
    if (!c.set) {
      c.x = tx;
      c.y = ty;
      c.ft = tf;
      c.vx = 0;
      c.set = true;
    } else {
      // critically damped: no overshoot, no jerk
      const w = 3.1;
      // fast-forward: the camera has to keep up with the play, so it runs its own clock just as fast
      const n = Math.max(1, Math.round(speed));
      for (let i = 0; i < n; i += 1) {
        const acc = w * w * (tx - c.x) - 2 * w * c.vx;
        c.vx += acc * dt;
        c.x += c.vx * dt;
        c.y += (ty - c.y) * (1 - Math.exp(-dt * 2.2));
      }
      c.ft += (tf - c.ft) * (1 - Math.exp(-dt * 1.3));
    }
    const edge = Math.max(0, 109 - c.ft / 2);
    if (Math.abs(c.x) > edge) {
      c.x = clamp(c.x, -edge, edge);
      c.vx = 0;
    }
    const S = Math.max(1, Math.round(((this.W * ROOM) / (fixed ? wide : this.sheet() * (shot ? (shot > 1 ? 0.62 : 0.46) : 1)) / 4.9) * 2) / 2);
    const Z = this.W / c.ft;
    // vertical: show the far crowd and the near bench when there is room, otherwise lean with the play
    const top = Z * (A * -42.5 * persp(-42.5) - WALL * UP * persp(-42.5)) - 0.07 * this.H;
    const bottom = Z * (A * 42.5 * persp(42.5)) + 0.055 * this.H;
    let oy;
    if (bottom - top <= this.H) oy = -top + (this.H - (bottom - top)) * 0.62;
    else if (shot) oy = Math.max(this.H * 0.56 - Z * A * c.y * persp(c.y), this.H - bottom); // below the scoreboard, never behind it
    else oy = clamp(this.H / 2 - Z * A * c.y, this.H - bottom, -top);
    if (S !== this.S || !this.low.width || this.scaled !== S) {
      this.S = S;
      this.scaled = S;
      this.low.width = Math.ceil(this.W / S) + 3;
      this.low.height = Math.ceil(this.H / S) + 2;
      this.img = this.lctx.createImageData(this.low.width, this.low.height);
      this.buf = new Uint32Array(this.img.data.buffer);
    }
    this.Z = Z;
    this.oy = Math.round(oy);
  }

  /** Feet to screen pixels. */
  at(x, y, z = 0) {
    if (this.eye) return this.at3(x, y, z);
    const s = persp(y);
    return [this.W / 2 + (x - this.cam.x) * this.Z * s, this.oy + this.Z * s * (A * y - z * UP)];
  }

  /* ---------- 3D: a camera that goes all the way round the play ---------- */
  /** Where the camera stands: `yaw` is the way it looks (degrees on the ice), null = it chooses; `tilt` is how steeply it looks
   *  down; `zoom` is how close it is (1 = the usual distance). */
  setOrbit(o) {
    this.orbit = { mode: "auto", yaw: null, tilt: 34, zoom: 1, ...(this.orbit || {}), ...o };
    this.orbit.tilt = clamp(this.orbit.tilt, 9, 74);
    this.orbit.zoom = clamp(this.orbit.zoom, 0.5, 2.6);
    return this.orbit;
  }

  turn(dYaw, dTilt = 0) {
    const e = this.eyeCam;
    const o = this.orbit || this.setOrbit({});
    const from = o.yaw === null ? (e ? e.yaw : -90) : o.yaw;
    this.setOrbit({ yaw: from + dYaw, tilt: o.tilt + dTilt });
  }

  setEye(puck, dt, tape, stand = null) {
    const p = puck || [0, 0];
    const o = this.orbit || this.setOrbit({});
    let e = this.eyeCam;
    const side = Math.abs(p[0]) < 24 && e ? e.d : p[0] >= 0 ? 1 : -1; // the end the play is in; it does not flip on every bounce at centre
    const behind = tape || o.mode === "behind";
    const wantYaw = tape ? (side > 0 ? 18 : 162) : o.yaw !== null ? o.yaw : behind ? (side > 0 ? 0 : 180) : -90 + side * 34;
    const narrow = this.W / this.H < 1;
    const tx = clamp(p[0] * (narrow ? 1 : 0.82), narrow ? -76 : -62, narrow ? 76 : 62);
    const ty = clamp(p[1] * (narrow ? 0.7 : 0.4), -24, 24);
    const first = !e || this.eyeCut;
    if (first) e = { x: tx, y: ty, yaw: wantYaw, tilt: o.tilt, zoom: o.zoom, d: side };
    this.eyeCut = false;
    e.d = side;
    const t = Math.min(0.05, dt);
    const k = 1 - Math.exp(-t * 2.8);
    e.x += (tx - e.x) * k;
    e.y += (ty - e.y) * k;
    const turn = ((((wantYaw - e.yaw) % 360) + 540) % 360) - 180;
    e.yaw += turn * (1 - Math.exp(-t * (o.yaw !== null && !tape ? 12 : 1.5)));
    e.tilt += (o.tilt - e.tilt) * (1 - Math.exp(-t * 10));
    e.zoom += (o.zoom - e.zoom) * (1 - Math.exp(-t * 8));
    if (stand) Object.assign(e, { x: 0, y: 0, yaw: 0, tilt: 24, zoom: 1 }, stand); // a directed shot: the camera is exactly where it is told
    const a = (e.yaw * Math.PI) / 180;
    const b = (Math.min(76, e.tilt + (narrow ? 16 : 0)) * Math.PI) / 180;
    const wide = narrow ? 70 : clamp(this.W / this.H, 1.3, 2.6) * 72 * NEARER; // feet of ice across the picture, at the puck
    e.f = this.W * (narrow ? 1.25 : 0.95);
    const far = (((e.f / this.W) * wide) / e.zoom) * (tape ? 0.72 : 1);
    e.fx = Math.cos(a);
    e.fy = Math.sin(a);
    e.cx = e.x - e.fx * far; // a man is the same size whatever the tilt
    e.cy = e.y - e.fy * far;
    e.h = Math.max(7, far * Math.sin(b));
    e.hor = this.H * (narrow ? 0.5 : 0.52) - (e.f * e.h) / far;
    this.eyeCam = e;
    return e;
  }

  /** Feet in front of the camera. */
  depth(x, y) {
    const e = this.eye;
    return (x - e.cx) * e.fx + (y - e.cy) * e.fy;
  }

  at3(x, y, z = 0) {
    const e = this.eye;
    const far = this.depth(x, y);
    if (far < 3) return [-9999, -9999];
    return [this.W / 2 + (e.f * ((y - e.cy) * e.fx - (x - e.cx) * e.fy)) / far, e.hor + (e.f * (e.h - z)) / far];
  }

  /** The crest at centre ice as pixels, so it lies flat whatever way the camera looks. */
  crest() {
    if (this.crestOf === this.logo) return this.crestPx;
    this.crestOf = this.logo;
    this.crestPx = null;
    if (!this.logo) return null;
    const n = 28 * T;
    const cv = document.createElement("canvas");
    cv.width = n;
    cv.height = n;
    const x = cv.getContext("2d", { willReadFrequently: true });
    const iw = this.logo.naturalWidth || this.logo.width || 1;
    const ih = this.logo.naturalHeight || this.logo.height || 1;
    const k = (n * 0.96 * clamp(Number(this.arena?.ice_logo_scale) || 1, 0.6, 1.25)) / Math.max(Math.hypot(iw, ih) * 0.94, iw, ih);
    try {
      x.drawImage(this.logo, (n - iw * k) / 2, (n - ih * k) / 2, iw * k, ih * k);
      this.crestPx = { n, px: new Uint32Array(x.getImageData(0, 0, n, n).data.buffer) };
    } catch {
      this.crestPx = null;
    }
    return this.crestPx;
  }

  /** Is the camera on the ice side of this stretch of boards? If not it is the near side, and it must not hide the play. */
  facing(x, y) {
    const ox = x - clamp(x, -72, 72);
    const oy = y - clamp(y, -14.5, 14.5);
    return (this.eye.cx - x) * ox + (this.eye.cy - y) * oy < 0;
  }

  building3(now, mood) {
    const { S, buf, tex, eye: e } = this;
    const w = this.low.width;
    const h = this.low.height;
    const dark = this.dark;
    const crest = this.crest();
    const c0 = crest ? TX * T - crest.n / 2 : 0;
    const r0 = crest ? TY * T - crest.n / 2 : 0;
    for (let r = 0; r < h; r += 1) {
      const o = r * w;
      const drop = (r + 0.5) * S - e.hor;
      const far = drop > 1 ? (e.f * e.h) / drop : 1e9;
      if (far > 420) {
        buf.fill(dark, o, o + w);
        continue;
      }
      const step = (far * S * T) / e.f;
      const du = -e.fy * step;
      const dv = e.fx * step;
      let u = (e.cx + e.fx * far + TX) * T - (w / 2) * du;
      let v = (e.cy + e.fy * far + TY) * T - (w / 2) * dv;
      for (let c = 0; c < w; c += 1, u += du, v += dv) {
        if (u < 0 || v < 0 || u >= TW || v >= TH) {
          buf[o + c] = dark;
          continue;
        }
        const a = u | 0;
        const b = v | 0;
        let q = tex[b * TW + a];
        if (crest && a >= c0 && b >= r0 && a < c0 + crest.n && b < r0 + crest.n) {
          const z = crest.px[(b - r0) * crest.n + (a - c0)];
          if (z >>> 24 > 110) q = z | 0xff000000;
        }
        buf[o + c] = q;
      }
    }
    const c = this.lctx;
    c.putImageData(this.img, 0, 0);
    c.imageSmoothingEnabled = false;
    if (this.litter) this.litter.forEach(([lx, ly, ls]) => {
      const [X, Y] = this.at3(lx, ly, 0);
      c.fillStyle = "#2d6f96";
      c.fillRect(Math.round(X / S), Math.round(Y / S) + 1, ls + 2, 1);
      c.fillStyle = ls > 1 ? "#ffffff" : "#8fd0ee";
      c.fillRect(Math.round(X / S), Math.round(Y / S), ls + 2, 1);
    });
    const P = (x, y, z) => {
      const [X, Y] = this.at3(x, y, z);
      return [X / S, Y / S];
    };
    this.lowAt = P;
    if (!this.fans3) {
      this.fans3 = [];
      for (let r = 0; r < 9; r += 1)
        ring(5 + r * 2.4, 2.7).forEach((p, i) => {
          const q = hash(i * 5.3 + r * 37);
          if (r < 2 && p.y > 0 && Math.abs(p.x) < 38) return; // the benches are there
          if (q > 0.06) this.fans3.push({ x: p.x, y: p.y, z: 4.5 + r * 2.3, k: Math.floor(q * 977) % 10, h: q });
        });
    }
    const goal = now - this.jump.t < 5200;
    const up = now - this.stand < 1500;
    const song = now - this.sing.t < 9000;
    const beat = ((now - this.sing.t) % 560) / 560;
    const things = [];
    this.fans3.forEach((f) => {
      const far = this.depth(f.x, f.y);
      if (far > 22 && this.facing(f.x, f.y)) things.push([far + 3, f]);
    });
    const W = this.walls;
    for (let n = 0; n < W.length; n += 1) {
      const a = W[n];
      const b = W[(n + 1) % W.length];
      const near = Math.min(this.depth(a.x, a.y), this.depth(b.x, b.y));
      if (near > 5 && this.facing((a.x + b.x) / 2, (a.y + b.y) / 2)) things.push([near, null, a, b]);
    }
    things.sort((p, q) => q[0] - p[0]);
    const quad = (a, b, z0, z1, col) => {
      const p = [P(a.x, a.y, z0), P(b.x, b.y, z0), P(b.x, b.y, z1), P(a.x, a.y, z1)];
      c.fillStyle = col;
      c.beginPath();
      p.forEach(([X, Y], i) => (i ? c.lineTo(X, Y) : c.moveTo(X, Y)));
      c.closePath();
      c.fill();
    };
    const lit = (s) => this.lamp.side === s && now - this.lamp.t < 5000 && (this.reduced || Math.floor(now / 220) % 2 === 0);
    things.forEach(([far, f, a, b]) => {
      if (!f) {
        quad(a, b, 0, WALL, "#f6f6f0");
        quad(a, b, 0, 0.7, this.arena?.kick_color || "#ffcf1f");
        quad(a, b, WALL - 0.45, WALL, this.col.home);
        if (this.hole !== undefined && Math.abs((a.x + b.x) / 2 - this.hole) < 4 && a.y < -40) return; // the pane that came down
        quad(a, b, WALL, GLASS, "rgba(233,246,255,.12)");
        return;
      }
      const [X, Y] = P(f.x, f.y, f.z);
      const k = e.f / far / S;
      const fw = 2.3 * k;
      if (X < -fw || X > w + fw || Y < -4 || Y > h + 20) return;
      const cheer = goal && (this.jump.side === "home") === (f.k !== 6);
      const sings = song && (this.sing.side === "home") === (f.k !== 6) && f.h > 0.18;
      const held = seat(this.seats, f, now);
      const on = held && held.up !== undefined && !cheer ? held.up : cheer || (sings && beat < 0.55) || (up && f.h > 0.35) || (mood > 0.72 && f.h > 0.72);
      const hop = this.reduced ? 0 : cheer ? Math.abs(Math.sin(now / 130 + f.h * 9)) * 0.7 * k : sings ? Math.abs(Math.sin(beat * Math.PI)) * 0.55 * k : 0;
      c.drawImage(this.fanArt[f.k][on ? 1 : 0], X - fw / 2, Y - fw * 1.33 - hop, fw, fw * 1.33);
      if (held?.mark) this.hold(c, held.mark, X, Y - fw * 1.33 - hop, fw);
    });
    [-1, 1].forEach((s) => {
      const far = this.depth(s * 101, 0);
      if (far < 12 || !this.facing(s * 101, 0)) return;
      const g = P(s * 101, 0, GLASS + 1.6);
      const q = Math.max(2, (1.4 * e.f) / far / S);
      c.fillStyle = lit(s) ? "#ff2a2a" : "#6a1220";
      c.fillRect(g[0] - q / 2, g[1] - q, q, q);
    });
    const ctx = this.ctx;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.low, 0, 0, w * S, h * S);
  }

  /** The boards on the camera's own side: only the bottom of them, so nobody is ever hidden. */
  front3() {
    const c = this.ctx;
    const W = this.walls;
    for (let n = 0; n < W.length; n += 1) {
      const a = W[n];
      const b = W[(n + 1) % W.length];
      if (Math.min(this.depth(a.x, a.y), this.depth(b.x, b.y)) < 5 || this.facing((a.x + b.x) / 2, (a.y + b.y) / 2)) continue;
      const strip = (z0, z1, col) => {
        const p = [this.at3(a.x, a.y, z0), this.at3(b.x, b.y, z0), this.at3(b.x, b.y, z1), this.at3(a.x, a.y, z1)];
        c.fillStyle = col;
        c.beginPath();
        p.forEach(([X, Y], i) => (i ? c.lineTo(X, Y) : c.moveTo(X, Y)));
        c.closePath();
        c.fill();
      };
      strip(-0.6, 1.5, INK);
      strip(0.35, 1.2, this.col.home);
    }
  }

  /** Screen pixels back to the ice. */
  pick(X, Y) {
    const q = (Y - this.oy) / this.Z;
    const y = q / (A + K * q);
    return [this.cam.x + (X - this.W / 2) / (this.Z * persp(y)), y];
  }

  /* ---------- the building ---------- */
  building(now, mood) {
    const { S, buf, tex } = this;
    const w = this.low.width;
    const h = this.low.height;
    const z = this.Z / S;
    // The camera is snapped to the small picture's grid; the leftover is added when it is blown up, so ice and players move as one.
    const cx = Math.round(this.cam.x * z) / z;
    this.slip = Math.round((cx - this.cam.x) * this.Z);
    const mid = (this.W / 2) / S + 1;
    const oy = this.oy / S;
    for (let r = 0; r < h; r += 1) {
      const q = (r + 0.5 - oy) / z;
      const y = q / (A + K * q);
      const j = Math.floor((y + TY) * T);
      const o = r * w;
      if (j < 0 || j >= TH) {
        buf.fill(this.dark, o, o + w);
        continue;
      }
      const step = T / (z * persp(y));
      let u = (cx + TX) * T - mid * step;
      const base = j * TW;
      for (let i = 0; i < w; i += 1, u += step) buf[o + i] = u >= 0 && u < TW ? tex[base + (u | 0)] : this.dark;
    }
    const P = (x, y, up) => {
      const s = persp(y);
      return [mid + (x - cx) * z * s, oy + z * s * (A * y - up * UP)];
    };
    this.lowAt = P;
    // boards: everything the camera sees the inside of
    const W = this.walls;
    const B = this.boards;
    for (let n = 0; n < W.length; n += 1) {
      const a = W[n];
      const b = W[(n + 1) % W.length];
      if (a.y > 15 || b.y > 15) continue;
      const [ax, ay] = P(a.x, a.y, 0);
      const [bx, by] = P(b.x, b.y, 0);
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx)));
      const x1 = Math.min(w - 1, Math.floor(Math.max(ax, bx)));
      const steep = x1 - x0 < 1;
      const tall = z * WALL * UP * persp(a.y);
      for (let X = x0; X <= x1; X += 1) {
        const k = Math.abs(bx - ax) < 0.01 ? 0 : clamp((X + 0.5 - ax) / (bx - ax), 0, 1);
        const foot = steep ? Math.max(ay, by) : ay + (by - ay) * k;
        const head = (steep ? Math.min(ay, by) : foot) - tall;
        const y0 = Math.max(0, Math.round(head));
        const y1 = Math.min(h - 1, Math.round(foot));
        const col = a.leg === 0 ? Math.floor((a.u + 2 * k) * T) : -1;
        for (let Y = y0; Y <= y1; Y += 1) {
          const v = clamp(Math.floor(((Y - head) / Math.max(1, foot - head)) * B.h), 0, B.h - 1);
          buf[Y * w + X] = col >= 0 && col < B.w ? B.px[v * B.w + col] : B.plain[v];
        }
      }
    }
    const c = this.lctx;
    c.putImageData(this.img, 0, 0);
    // fans
    c.imageSmoothingEnabled = false;
    const rowScale = z / 4.9;
    const fw = Math.max(4, Math.round(9 * rowScale));
    const fh = Math.max(5, Math.round(12 * rowScale));
    const goal = now - this.jump.t < 5200;
    const up = now - this.stand < 1500;
    const song = now - this.sing.t < 9000;
    const beat = ((now - this.sing.t) % 560) / 560;
    for (const f of this.fans) {
      if (this.out && f.z < 9) continue; // open ground between the boards and the stands
      const [X, Y] = P(f.x, f.y, f.z);
      if (X < -fw || X > w + fw || Y < 0 || Y > h + fh) continue;
      const mine = f.k !== 6;
      const cheer = goal && (this.jump.side === "home") === mine;
      const sings = song && (this.sing.side === "home") === mine && f.h > 0.18; // on their feet, arms up on the beat
      const held = seat(this.seats, f, now);
      const on = held && held.up !== undefined && !cheer ? held.up : cheer || (sings && beat < 0.55) || (up && f.h > 0.35) || (mood > 0.72 && f.h > 0.72);
      let hop = 0;
      if (sings && !cheer && !this.reduced) hop = Math.abs(Math.sin(beat * Math.PI)) * 2.4;
      else if (!this.reduced) hop = cheer ? Math.abs(Math.sin(now / 130 + f.h * 9)) * 3 : mood > 0.3 ? (Math.sin(now / (620 - mood * 260) + f.h * 20) > 0.55 ? 1 : 0) : 0;
      c.drawImage(this.fanArt[f.k][on ? 1 : 0], Math.round(X - fw / 2), Math.round(Y - fh - hop), fw, fh);
      if (held?.mark) this.hold(c, held.mark, X, Y - fh - hop, fw);
    }
    // retired numbers hang over the far side
    this.rafters.slice(0, 14).forEach((n, i, all) => {
      const [X, Y] = P((i - (all.length - 1) / 2) * 7.5, -58, 19);
      const bw = Math.max(9, Math.round(13 * rowScale));
      const bh = Math.max(10, Math.round(15 * rowScale));
      if (X < -bw || X > w + bw) return;
      c.fillStyle = INK;
      c.fillRect(Math.round(X - bw / 2) - 1, Math.max(0, Math.round(Y)) - 1, bw + 2, bh + 2);
      const cloth = this.arena?.banner_color || this.col.home;
      const [r, g, b] = rgb(cloth);
      c.fillStyle = cloth;
      c.fillRect(Math.round(X - bw / 2), Math.max(0, Math.round(Y)), bw, bh);
      drawNumber(c, n, X, Math.max(0, Math.round(Y)) + bh / 2, 1, r * 0.3 + g * 0.59 + b * 0.11 > 150 ? INK : "#ffffff");
    });
    // glass: a thin rail, posts and a light sheen, rattled by big hits
    const rattle = now - this.shake < 420 && !this.reduced ? (Math.floor(now / 45) % 2 ? 1 : -1) : 0;
    c.fillStyle = "rgba(233,246,255,.13)";
    const [gl, gt] = P(-72, -42.5, GLASS);
    const [gr] = P(72, -42.5, GLASS);
    const [, gb] = P(0, -42.5, WALL);
    c.fillRect(Math.round(gl), Math.round(gt) + rattle, Math.round(gr - gl), Math.round(gb - gt));
    for (let n = 0; n < W.length; n += 1) {
      const a = W[n];
      if (a.y > 14.5) continue;
      const [X, Y] = P(a.x, a.y, GLASS);
      const b = W[(n + 1) % W.length];
      const [X2, Y2] = P(b.x, b.y, GLASS);
      c.fillStyle = "rgba(240,250,255,.75)";
      const m = Math.max(1, Math.ceil(Math.max(Math.abs(X2 - X), Math.abs(Y2 - Y))));
      for (let i = 0; i < m; i += 1) c.fillRect(Math.round(X + ((X2 - X) * i) / m), Math.round(Y + ((Y2 - Y) * i) / m) + rattle, 1, 1);
      if (n % 5 === 0) {
        const [, Yb] = P(a.x, a.y, WALL);
        c.fillStyle = "rgba(240,250,255,.4)";
        c.fillRect(Math.round(X), Math.round(Y) + rattle, 1, Math.round(Yb - Y));
      }
    }
    if (rattle) {
      c.fillStyle = "rgba(255,255,255,.35)";
      c.fillRect(Math.round(gl), Math.round(gt), Math.round(gr - gl), 1);
    }
    // the goal lamps
    [-1, 1].forEach((s) => {
      const lit = this.lamp.side === s && now - this.lamp.t < 5000 && (this.reduced || Math.floor(now / 220) % 2 === 0);
      const [X, Y] = P(s * 101, 0, GLASS + 1.4);
      const q = Math.max(2, Math.round(rowScale * 5));
      c.fillStyle = INK;
      c.fillRect(Math.round(X - q / 2) - 1, Math.round(Y - q) - 1, q + 2, q + 2);
      c.fillStyle = lit ? "#ff2a2a" : "#6a1220";
      c.fillRect(Math.round(X - q / 2), Math.round(Y - q), q, q);
      if (lit) {
        const glow = c.createRadialGradient(X, Y - q / 2, q * 0.5, X, Y - q / 2, q * 7);
        glow.addColorStop(0, "rgba(255,42,42,.55)");
        glow.addColorStop(1, "rgba(255,42,42,0)");
        c.fillStyle = glow;
        c.fillRect(Math.round(X - q * 7), Math.round(Y - q * 7.5), q * 14, q * 14);
      }
    });
    const ctx = this.ctx;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.low, -S + this.slip, 0, w * S, h * S);
    // The ads lie flat to the screen along the far side, so they can be real lettering.
    const size = Math.max(10, Math.round(this.Z * persp(-42.5) * 1.9));
    ctx.font = `700 ${size}px Silkscreen, 'Courier New', monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let n = 0; n < 8; n += 1) {
      const [X, Y] = this.at(-63 + n * 18, -42.5, WALL * 0.52);
      if (X < -this.Z * 10 || X > this.W + this.Z * 10) continue;
      ctx.fillStyle = this.ads[n] ? ["#2654be", INK, "#c83c1e"][n % 3] : "#ffffff";
      ctx.fillText(this.ads[n] || this.abbr.home, Math.round(X), Math.round(Y), this.Z * 16);
    }
  }

  /** A crisp line made of square pixels. */
  dots(x0, y0, x1, y1, s, col) {
    const c = this.ctx;
    c.fillStyle = col;
    const n = Math.max(1, Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) / s));
    for (let i = 0; i <= n; i += 1) c.fillRect(Math.round((x0 + ((x1 - x0) * i) / n) / s) * s, Math.round((y0 + ((y1 - y0) * i) / n) / s) * s, s, s);
  }

  net(s, now) {
    const S = this.S;
    const k = this.bulge.side === s && now - this.bulge.t < 700 ? Math.sin(((now - this.bulge.t) / 700) * Math.PI) * 1.5 : 0;
    const G = s * NET_X;
    const back = s * (NET_X + 3.4 + k);
    const line = (a, b, col, w = S) => {
      const p = this.at(...a);
      const q = this.at(...b);
      this.dots(p[0], p[1], q[0], q[1], w, col);
    };
    const mesh = "#8e9bb8";
    const N = 3.45; // half the mouth, a touch over size so an open side reads from the stands
    const H4 = 4.4;
    for (let v = -N; v <= N + 0.01; v += N / 3) {
      const deep = back + (Math.abs(v) < 2.5 ? 0 : -s * 0.6);
      line([G, v, H4], [G + s * 1.6, v, H4 - 0.1], mesh, Math.max(1, S - 1));
      line([G + s * 1.6, v, H4 - 0.1], [deep, v, 0], mesh, Math.max(1, S - 1));
    }
    for (let z = 0.8; z < 4; z += 0.9) {
      const d = 1.6 + (1 - z / 4) * 1.8 + k * (1 - z / 5);
      line([G + s * d, -N, z], [G + s * d, N, z], mesh, Math.max(1, S - 1));
      line([G, -N, z], [G + s * d, -N, z], mesh, Math.max(1, S - 1));
      line([G, N, z], [G + s * d, N, z], mesh, Math.max(1, S - 1));
    }
    line([G, -N, 0], [back, -N, 0], "#c9d3e6");
    line([back, -N, 0], [back, N, 0], "#c9d3e6");
    line([G, N, 0], [back, N, 0], "#c9d3e6");
    const post = Math.max(S + 1, Math.round(S * 1.7));
    line([G, -N, 0], [G, -N, H4], INK, post + 2);
    line([G, -N, H4], [G, N, H4], INK, post + 2);
    line([G, N, 0], [G, N, H4], INK, post + 2);
    line([G, -N, 0], [G, -N, H4], "#ef2b3f", post);
    line([G, -N, H4], [G, N, H4], "#ef2b3f", post);
    line([G, N, 0], [G, N, H4], "#ef2b3f", post);
  }

  /** The near boards and glass, in front of the players. */
  front() {
    const c = this.ctx;
    const S = this.S;
    const run = (x0, x1, y) => {
      const h = Math.round((this.Z * persp(42.5) * 1.5) / S) * S;
      c.fillStyle = INK;
      c.fillRect(x0, y - h - S, x1 - x0, h + 2 * S);
      c.fillStyle = this.col.home;
      c.fillRect(x0, y - h, x1 - x0, h);
      c.fillStyle = "rgba(255,255,255,.28)";
      c.fillRect(x0, y - h, x1 - x0, S);
    };
    let from = null;
    let last = null;
    for (let X = 0; X <= this.W + S; X += S) {
      let y = 42.5;
      let x = 0;
      for (let i = 0; i < 3; i += 1) {
        x = this.cam.x + (X - this.W / 2) / (this.Z * persp(y));
        const ax = Math.abs(x) - 72;
        y = ax <= 0 ? 42.5 : ax < 28 ? 14.5 + Math.sqrt(784 - ax * ax) : 14.5;
      }
      const ok = Math.abs(x) < 99.9 && X <= this.W;
      const Y = ok ? Math.round(this.at(x, y)[1] / S) * S : null;
      if (Y !== last) {
        if (last !== null && from !== null) run(from, X, last);
        from = X;
        last = Y;
      }
    }
  }

  shadow(w, h, col) {
    const key = `${w}x${h}${col}`;
    let c = this.tags.get(key);
    if (!c) {
      c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const x = c.getContext("2d");
      x.fillStyle = col;
      for (let j = 0; j < h; j += 1) {
        const q = (j + 0.5 - h / 2) / (h / 2);
        const r = Math.round((w / 2) * Math.sqrt(1 - q * q));
        x.fillRect(Math.round(w / 2 - r), j, r * 2, 1);
      }
      this.tags.set(key, c);
    }
    return c;
  }

  /** Number or name plate, painted once. */
  plate(text, side, big) {
    const S = this.S;
    const key = `${text}|${side}|${big}|${S}|${this.dpr || 1}`;
    let c = this.tags.get(key);
    if (!c) {
      c = document.createElement("canvas");
      const x = c.getContext("2d");
      const d = this.dpr || 1;
      const size = Math.round(big ? Math.max(15 * d, S * 6) : Math.max(14 * d, S * 4 + 2));
      const font = big ? `900 ${size}px Nunito, sans-serif` : `400 ${size}px Silkscreen, monospace`;
      x.font = font;
      const pad = big ? 5 : 3;
      c.width = Math.ceil(x.measureText(text).width) + pad * 2 + 4;
      c.height = size + (big ? 8 : 5);
      x.fillStyle = INK;
      x.fillRect(0, 0, c.width, c.height);
      const face = big ? "#ffcf1f" : side === "home" ? this.col.home : "#f7f7f2";
      x.fillStyle = face;
      x.fillRect(2, 2, c.width - 4, c.height - 4);
      x.font = font;
      x.textBaseline = "middle";
      x.textAlign = "center";
      x.fillStyle = big ? INK : readable(side === "home" ? this.kits.home.num : this.col.away, face);
      x.fillText(text, c.width / 2, c.height / 2 + 1);
      this.tags.set(key, c);
    }
    return c;
  }

  man(id, x, y, face, pose, info, now, dt, opts = {}) {
    let m = this.mem.get(id);
    if (!m) {
      m = { pose, t0: now, x, y, run: hash(id.length + (id.charCodeAt(id.length - 1) || 0)) * 9 };
      this.mem.set(id, m);
    }
    if (m.pose !== pose) {
      m.pose = pose;
      m.t0 = now;
    }
    const moved = Math.hypot(x - m.x, y - m.y);
    if (moved < 6) m.run += moved;
    m.x = x;
    m.y = y;
    let show = pose;
    if (pose === POSE.stride && dt > 0 && moved / dt < 2.5) show = POSE.glide; // standing still: feet stay put
    if (pose === POSE.stride && !opts.kit) {
      // a hard turn at speed: he crosses over instead of striding straight
      const hard = (m.turn || 0) * (m.pace || 0);
      m.cross = Math.abs(hard) > (m.cross ? 1100 : 1700) ? (hard > 0 ? 41 : 40) : 0;
      if (m.cross) show = m.cross;
    }
    const frame = poseFrame(show, (now - m.t0) / 1000, m.run);
    // he leans into a turn: how fast he is turning times how fast he is going
    if (dt > 0) {
      const d = ((((face - (m.face ?? face)) % 360) + 540) % 360) - 180;
      m.turn = (m.turn || 0) + (clamp(d / dt, -400, 400) - (m.turn || 0)) * Math.min(1, dt * 9);
      m.pace = (m.pace || 0) + (Math.min(40, moved / dt) - (m.pace || 0)) * Math.min(1, dt * 6);
      m.face = face;
    }
    const pull = (m.turn || 0) * (m.pace || 0);
    let bank = (pose > 3 && pose !== 52 && pose !== 83) || opts.kit ? 0 : pull > 1900 ? -2 : pull > 700 ? -1 : pull < -1900 ? 2 : pull < -700 ? 1 : 0;
    if (!bank && opts.reach > 2.5) bank = info.hand === "R" ? -1 : 1; // the shoulder goes with the move
    else if (!bank && opts.reach < -2.4) bank = info.hand === "R" ? 1 : -1;
    const kit = opts.kit || this.kits[info.side] || this.kits.home;
    const art = this.art.get(kit, { pose: show, frame, dir: dirOf(this.eye ? face - this.eye.yaw - 90 : face), hand: info.hand, build: info.build, bank, reach: opts.reach === undefined ? 1.4 : opts.reach, skin: info.skin });
    const S = (this.eye ? Math.max(0.5, this.eye.f / Math.max(5, this.depth(x, y)) / (5.4 * ICE)) : this.S) * (isGoalie(show) ? 1.28 : 1); // a goalie in his pads fills most of the net
    const [X, Y] = this.at(x, y);
    const px = Math.round(X);
    const py = Math.round(Y);
    const rig = { pose: show, k: (show === POSE.stride || show === POSE.backward) && this.men3 ? (m.run / (show === POSE.stride ? 2.3 : 2)) % 6 : frame, hand: info.hand, build: info.build, bank, reach: opts.reach === undefined ? 1.4 : opts.reach, goalie: isGoalie(show), quick: show === POSE.shoot || show === POSE.pass || show > 53 };
    return { rig, yaw: this.eye ? face - this.eye.yaw - 90 : face, ppf: FT * S, id, art, px, py, X: px - FOOT_X * S, Y: py - FOOT_Y * S, y, wx: x, kit, info, S };
  }

  paintMan(d, cut = 0) {
    const c = this.ctx;
    const { S } = d;
    const h = SPRITE_H - cut;
    if (this.men3 && !d.kit.suit) {
      d.footX = d.X + FOOT_X * S; d.footY = d.Y + FOOT_Y * S;
      if (this.men3.paint(c, d, d.id, cut ? d.Y + h * S : null)) { if (cut || d.seat) this.seen3.set(d.id, d); return; }
      if (cut || d.seat) { this.seen3.set(d.id, d); return; }
    }
    c.drawImage(d.art.canvas, 0, 0, SPRITE_W, h, d.X, d.Y, SPRITE_W * S, h * S);
    if (d.art.back && d.info.number !== undefined && d.info.number !== null && d.info.number !== "") drawNumber(c, d.info.number, d.X + d.art.back[0] * S, d.Y + d.art.back[1] * S, S, d.kit.num);
  }

  /* ---------- effects ---------- */
  burst(kind, x, y, extra = {}) {
    this.fx.push({ kind, x, y, t: performance.now(), ...extra });
    if (this.fx.length > 40) this.fx.shift();
  }

  effect(name, a) {
    const now = performance.now();
    if (name === "refway") {
      this.bump = { x: a.x, y: a.y, t: now };
      this.burst("hit", a.x, a.y, {});
    } else if (name === "goal") {
      this.bulge = { side: a.end, t: now };
      this.lamp = { side: a.end, t: now };
      this.jump = { side: a.side, t: now };
    } else if (name === "gear") {
      // two gloves and a stick stay where they fell until the next faceoff
      const r = (k) => (hash(this.skates + k) - 0.5) * 7;
      (this.gear = this.gear || []).push({ x: a.x + r(1), y: a.y + r(2) * 0.7, g: (this.kits[a.side] || {}).body, t: now, a: r(3) }, { x: a.x + r(4), y: a.y + r(5) * 0.7, g: (this.kits[a.side] || {}).body, t: now, a: r(6) }, { x: a.x + r(7), y: a.y + r(8) * 0.7, s: 1, t: now, a: r(9) });
    } else if (name === "punch") {
      this.burst("hit", a.x, a.y, { z: 4 });
      if (a.big) this.shake = now;
    } else if (name === "chance") this.stand = now;
    else if (name === "chant") this.sing = { side: a.side, t: now };
    else if (name === "glass") {
      this.shake = now;
      this.burst("hit", a.x, a.y, { z: 3 });
    } else if (name === "wash") this.wash = now;
    else if (name === "yell") {
      this.yell = { side: a.side, t: now };
      this.said = (this.said || []).filter((s) => !s.bench);
      this.said.push({ text: a.text, x: a.side === "home" ? -20 : 20, y: 40, face: "#ffffff", ink: "#c4161c", big: false, bench: true, t: now, life: 2300 });
    } else if (name === "word") this.say(a.text, a);
    else if (name === "detail") this.detail(a, now);
    else this.burst(name, a.x, a.y, a);
  }

  /** A phone light, a towel or a sign over a fan's head. */
  hold(c, [col, w, h, dx = 0], X, Y, fw) {
    c.fillStyle = col;
    c.fillRect(Math.round(X - (w * fw) / 2 + dx * fw), Math.round(Y - h * fw), Math.max(1, Math.round(w * fw)), Math.max(1, Math.round(h * fw)));
  }

  /** One small thing from the book: a man acts, something lands on the ice, or the seats do something. */
  detail(a, now) {
    const q = (this.where || new Map()).get(String(a.id));
    const ref = this.refs?.[a.who === "linesman" ? 2 : 0];
    const [x, y] = q || (a.who === "ref" || a.who === "linesman" ? ref : null) || [0, 0];
    if (a.poses?.length && q) this.acts.set(String(a.id), { poses: a.poses, t: now });
    (a.act || []).forEach((w) => {
      const [k, v] = [w.split(":")[0], w.slice(w.indexOf(":") + 1)];
      if (k === "snow") this.burst("snow", x, y);
      else if (k === "spark") this.burst("post", x, y);
      else if (k === "prop") this.dropped.push(...drop(v, x, y).map((d) => ({ ...d, t: now + (a.lying ? 0 : d.wait) })));
      else if (k === "crowd") {
        if (v === "stand") this.stand = now + 1800;
        else if (v === "boo") this.said.push({ text: "BOOO!", x: clamp(x, -60, 60), y: -44, face: "#15112b", ink: "#ffffff", big: false, bench: true, t: now, life: 2200 });
        else this.seats = { kind: v, t: now };
      } else if (k === "bench") this.effect("yell", { side: a.side, text: v });
      else if (k === "ref" || (k === "say" && (q || ref))) {
        const at = k === "ref" ? ref || [x, y] : [x, y];
        this.said = (this.said || []).filter((s) => !s.talk);
        this.said.push({ text: v, x: at[0], y: at[1], face: "#ffffff", ink: INK, big: false, bench: true, talk: true, t: now, life: 1900 });
      }
    });
  }

  /** Whatever was dropped or thrown, until it is picked up. */
  things(now) {
    if (!this.dropped.length) return;
    this.dropped = this.dropped.filter((d) => now - d.t < d.life);
    const c = this.ctx;
    this.dropped.forEach((d) => {
      const age = now - d.t;
      if (age < 0) return;
      const [X, Y] = this.at(d.x, d.y, Math.max(0, 14 * (1 - age / 380)));
      if (X < -60 || X > this.W + 60) return;
      const far = this.eye ? this.depth(d.x, d.y) : 0;
      const u = Math.max(1, Math.round(this.eye ? (this.eye.f / Math.max(8, far)) * 0.3 : this.Z * 0.3));
      if (age > d.life - 900 && Math.floor(age / 130) % 2) return;
      d.art.forEach(([x, y, w, h, col]) => {
        c.fillStyle = col;
        c.fillRect(Math.round(X + x * u), Math.round(Y + y * u), Math.max(1, w * u), Math.max(1, h * u));
      });
    });
  }

  effects(now) {
    const c = this.ctx;
    const S = this.S;
    this.fx = this.fx.filter((f) => now - f.t < (f.kind === "snow" ? 520 : 420));
    for (const f of this.fx) {
      const age = (now - f.t) / 1000;
      if (f.kind === "snow") {
        for (let i = 0; i < 9; i += 1) {
          const a = hash(f.t + i * 13) * TAU;
          const v = 5 + hash(f.t + i * 7) * 9;
          const [X, Y] = this.at(f.x + Math.cos(a) * v * age + (f.vx || 0) * age * 0.4, f.y + Math.sin(a) * v * age, Math.max(0, 7 * age * (1 + hash(i)) - 18 * age * age));
          c.fillStyle = i % 3 ? "#ffffff" : "#8fb6df";
          c.fillRect(Math.round(X), Math.round(Y), S, S);
        }
      } else {
        const col = f.kind === "post" ? "#ffcf1f" : f.kind === "save" ? "#ffffff" : "#ffffff";
        const [X, Y] = this.at(f.x, f.y, f.z || 2.5);
        const r = (4 + age * 34) * S * 0.5;
        const n = f.kind === "post" ? 8 : 6;
        for (let i = 0; i < n; i += 1) {
          const a = (i / n) * TAU + 0.3;
          const x1 = X + Math.cos(a) * r;
          const y1 = Y + Math.sin(a) * r * 0.8;
          const x2 = X + Math.cos(a) * r * 1.5;
          const y2 = Y + Math.sin(a) * r * 1.2;
          this.dots(x1, y1, x2, y2, S + 2, INK);
          this.dots(x1, y1, x2, y2, S, col);
        }
      }
    }
  }

  snowfall(now) {
    const c = this.ctx;
    const q = Math.max(2, Math.round(this.W / 520));
    c.fillStyle = "#ffffff";
    c.strokeStyle = "rgba(60,90,130,.55)";
    const t = this.reduced ? 0 : now / 1000;
    for (let i = 0; i < 70; i += 1) {
      const a = hash(i * 7.7);
      const x = (a * this.W * 1.3 + t * (14 + 22 * hash(i * 3.1)) * (this.dpr || 1)) % (this.W * 1.05);
      const y = (hash(i * 1.9) * this.H + t * (38 + 46 * a) * (this.dpr || 1)) % this.H;
      const s = a > 0.7 ? q * 2 : q;
      c.fillStyle = "rgba(70,100,140,.45)";
      c.fillRect(Math.round(x) + 1, Math.round(y) + 1, s, s);
      c.fillStyle = "#ffffff";
      c.fillRect(Math.round(x), Math.round(y), s, s);
    }
  }

  /** What just happened to the puck, in one word where it happened. */
  words(now) {
    this.said = (this.said || []).filter((s) => now - s.t < s.life);
    const c = this.ctx;
    this.said.forEach((s) => {
      const [X, Y] = this.at(s.x, s.y, s.big ? 9 : 7);
      if (X < -900) return;
      const key = `w|${s.text}|${s.big}|${s.face}|${this.S}`;
      let p = this.tags.get(key);
      if (!p) {
        p = document.createElement("canvas");
        const x = p.getContext("2d");
        const d = this.dpr || 1;
        const size = Math.round(s.big ? clamp(this.W * 0.034, 20 * d, 38 * d) : clamp(this.W * 0.016, 12 * d, 18 * d));
        const font = `400 ${size}px Silkscreen, monospace`;
        x.font = font;
        p.width = Math.ceil(x.measureText(s.text).width) + size;
        p.height = Math.round(size * 1.5);
        x.fillStyle = INK;
        x.fillRect(0, 0, p.width, p.height);
        x.fillStyle = s.face;
        const e = Math.max(2, Math.round(size / 9));
        x.fillRect(e, e, p.width - 2 * e, p.height - 2 * e);
        x.font = font;
        x.textAlign = "center";
        x.textBaseline = "middle";
        x.fillStyle = s.ink;
        x.fillText(s.text, p.width / 2, p.height / 2 + 1);
        this.tags.set(key, p);
      }
      const up = Math.min(1, (now - s.t) / 140) * p.height * 0.5;
      const x0 = clamp(Math.round(X - p.width / 2), 4, Math.max(4, this.W - p.width - 4));
      const top = s.big && x0 < this.W * 0.56 ? Math.round(this.H * 0.23) : 4; // clear of the score
      c.drawImage(p, x0, clamp(Math.round(Y - p.height - up), top, this.H - p.height - 4));
    });
  }

  say(text, a) {
    const LOOK = { SAVE: ["#2654be", "#ffffff"], BLOCKED: ["#e8742a", INK], POST: ["#ffcf1f", INK], WIDE: ["#f7f7f2", INK], OVER: ["#f7f7f2", INK], STOPPED: ["#2654be", "#ffffff"], "ONE-TIMER!": ["#ffcf1f", INK], "TIPPED!": ["#ffcf1f", INK], "NO CALL!": ["#e0301e", "#ffffff"], "PLAYS THE REBOUND": ["#ffcf1f", INK] };
    // a tip and what came of it land together: one word, so neither hides the other
    const tip = (this.said || []).some((s) => s.text === "TIPPED!" && performance.now() - s.t < 1200);
    if (tip && !a.call && ["WIDE", "OVER", "SAVE", "STOPPED", "BLOCKED", "POST"].includes(text)) {
      LOOK[`TIPPED! ${text}`] = LOOK["TIPPED!"];
      text = `TIPPED! ${text}`;
    }
    const [face, ink] = a.call ? (a.call === "no" ? ["#e0301e", "#ffffff"] : ["#ff7a1a", INK]) : LOOK[text] || ["#f7f7f2", INK];
    const big = !!LOOK[text] || !!a.call;
    this.said = (this.said || []).filter((s) => s.bench || s.big !== big);
    this.said.push({ text, x: a.x, y: a.y, face, ink, big, t: performance.now(), life: a.call ? 2000 : 900 });
  }

  /* ---------- one picture ---------- */
  draw(fr, dt) {
    if (!this.tex || !this.W) return;
    const now = performance.now();
    const c = this.ctx;
    this.reduced = !!fr.reduced;
    this.full = !!fr.full;
    this.close = !!fr.close;
    this.rafters = fr.rafters || [];
    this.scrap = fr.fight ? fr.fight.length : 0;
    const ft = fr.fight || [];
    this.scrapAt = ft.length ? [ft.reduce((s, f) => s + f[0], 0) / ft.length, ft.reduce((s, f) => s + f[1], 0) / ft.length] : null;
    this.aim(Math.min(0.05, dt), this.scrapAt || fr.look || fr.pk, this.scrapAt ? [0, 0] : fr.pv || [0, 0], fr.quiet, fr.speed);
    this.eye = fr.view === "ice" && !this.reduced ? this.setEye(fr.look || fr.pk, dt, !!fr.close, fr.stand) : null;
    if (this.eye) this.building3(now, clamp(fr.mood || 0, 0, 1));
    else this.building(now, clamp(fr.mood || 0, 0, 1));
    const S = this.S;
    const roster = fr.roster;
    const info = (id) => roster.get(id) || { side: "home" };

    // skate marks: the sheet gets worn as the period goes on
    this.skates += 1;
    const list = [];
    this.where = fr.pos;
    fr.pos.forEach((p, id) => {
      const [x, y, face, own] = p;
      const act = this.acts.get(id);
      let pose = own;
      if (act) {
        const age = now - act.t;
        const step = act.poses[Math.min(act.poses.length - 1, Math.floor(age / 1200))];
        if (age > 1700 + 700 * (act.poses.length - 1)) this.acts.delete(id);
        else if (id !== fr.carrier && mayAct(own, step)) pose = step;
      }
      const who = info(id);
      if (y < -42.6) return;
      if (this.skates % 2 && pose < 6 && inside(x, y)) {
        const i = Math.floor((x + TX + (hash(this.skates) - 0.5)) * T);
        const j = Math.floor((y + TY) * T);
        const q = this.tex[j * TW + i];
        if ((q & 255) > 190 && ((q >> 8) & 255) > 215) this.tex[j * TW + i] = 0xffeed8bd;
      }
      const reach = id === fr.carrier && fr.pk && (pose < 3 || (pose > 39 && pose < 54) || pose === 61 || pose === 76) ? this.reach(x, y, face, fr.pk, who.hand) : 1.4;
      list.push(this.man(id, x, y, face, pose, who, now, dt, { reach }));
    });
    if (!fr.warm) this.officials(fr, now, dt, list);
    (fr.extras || []).forEach((q) => list.push(this.man(q.id, q.x, q.y, q.face, q.pose, { side: "ref", hand: "L" }, now, dt, { reach: null, kit: q.kit })));
    if (this.eye) {
      for (let i = list.length - 1; i >= 0; i -= 1) if (this.depth(list[i].wx, list[i].y) < 7) list.splice(i, 1);
      list.sort((a, b) => this.depth(b.wx, b.y) - this.depth(a.wx, a.y));
      this.seats3(fr, now, info);
    } else {
      list.sort((a, b) => a.y - b.y);
      this.logoOnIce();
      this.powerOnIce();
    }

    this.pose3(list, dt);

    // men in the penalty box, seen over the boards
    (this.eye ? [] : fr.box || []).forEach(([id, x, y]) => {
      const d = this.man(`box${id}`, x, y, 90, POSE.sit, info(id), now, 0);
      d.Y -= Math.round(this.Z * 1.6);
      this.paintMan(d, SPRITE_H - FOOT_Y + 9);
    });

    // gloves and sticks on the ice after a fight
    if (fr.tidy) {
      this.gear = null;
      if (this.dropped.length) this.dropped = this.dropped.filter((d) => now - d.t < 700 && now >= d.t);
    }
    (this.gear || []).forEach((q) => {
      const [X, Y] = this.at(q.x, q.y);
      const u = Math.max(2, Math.round(this.Z * (q.s ? 0.32 : 0.95)));
      if (q.s) {
        const L = this.Z * 4.6;
        const [dx, dy] = [Math.cos(q.a) * L, Math.sin(q.a) * L * A];
        for (let i = 0; i <= 14; i += 1) {
          c.fillStyle = i > 11 ? INK : "#7a4c22";
          c.fillRect(Math.round(X + dx * (i / 14 - 0.5)), Math.round(Y + dy * (i / 14 - 0.5)), u, u);
        }
      } else {
        c.fillStyle = INK;
        c.fillRect(Math.round(X - u * 0.7), Math.round(Y - u * 0.5), Math.round(u * 1.4), u);
        c.fillStyle = q.g || "#444";
        c.fillRect(Math.round(X - u * 0.7) + S, Math.round(Y - u * 0.5) + S, Math.round(u * 1.4) - 2 * S, u - 2 * S);
      }
    });

    this.things(now);
    // ground marks go under everybody
    list.forEach((d) => {
      const wide = Math.max(8, Math.round((20 * d.S) / 4) * 4);
      const sh = this.shadow(Math.round(wide * 0.95), Math.round(wide * 0.36), "rgba(21,17,43,.28)");
      c.drawImage(sh, d.px - (sh.width >> 1), d.py - (sh.height >> 1));
      if (d.id === fr.carrier || d.id === this.select || d.id === fr.mark) {
        const o = this.shadow(Math.round(wide * 1.25), Math.round(wide * 0.5), INK);
        const g = this.shadow(Math.round(wide * 1.25) - 2 * S, Math.round(wide * 0.5) - 2 * S, d.id === fr.mark ? "#ff3b30" : d.id === fr.carrier ? "#ffcf1f" : "#ffffff");
        c.drawImage(o, d.px - (o.width >> 1), d.py - (o.height >> 1));
        c.drawImage(g, d.px - (g.width >> 1), d.py - (g.height >> 1));
      }
    });
    if (fr.dot) {
      const [X, Y] = this.at(fr.dot[0], fr.dot[1]);
      const w = Math.round(this.Z * 7);
      const o = this.shadow(w, Math.round(w * A), "rgba(255,207,31,.55)");
      c.drawImage(o, Math.round(X - w / 2), Math.round(Y - (w * A) / 2));
    }

    this.streak(fr, now);
    const rigs = [].concat(fr.vehicle || []).sort((p, q) => (this.eye ? this.depth(q.x, q.y) - this.depth(p.x, p.y) : p.y - q.y));
    (fr.pucks || []).forEach((q) => this.puck({ pk: q, pz: q[2] }));
    const nets = [-1, 1];
    const drawNets = (d) => {
      for (let i = nets.length - 1; i >= 0; i -= 1) {
        const s = nets[i];
        if (d && (this.eye ? this.depth(d.wx, d.y) >= this.depth(s * NET_X, 0) : d.y <= -3)) continue;
        nets.splice(i, 1);
        const [X] = this.at(s * 91, 0);
        if (this.eye && this.depth(s * 88, 0) < 9) continue;
        if (X > -200 && X < this.W + 200) this.net(s, now);
      }
    };
    let puckDone = !fr.pk;
    list.forEach((d) => {
      while (rigs.length && (this.eye ? this.depth(rigs[0].x, rigs[0].y) > this.depth(d.wx, d.y) : rigs[0].y < d.y)) this.vehicle(rigs.shift(), now);
      if (!fr.nonets) drawNets(d);
      if (!puckDone && (this.eye ? this.depth(fr.pk[0], fr.pk[1]) > this.depth(d.wx, d.y) + 0.4 : fr.pk[1] < d.y - 0.4)) {
        this.puck(fr);
        puckDone = true;
      }
      this.paintMan(d);
    });
    if (!fr.nonets) drawNets();
    rigs.forEach((v) => this.vehicle(v, now));
    if (!puckDone) this.puck(fr);
    else if (fr.pk) this.puck(fr, true);
    this.effects(now);
    if (this.out) this.snowfall(now);
    if (this.eye) this.front3();
    else {
      this.front();
      this.benches(fr, now);
    }
    if (fr.night > 0.01) this.nightfall(fr.night, fr.spots || [], now);
    this.labels(list, fr);
    this.words(now);
    this.drawn = list;
  }

  /** Forehand, middle or backhand: the blade follows the puck he is carrying. */
  reach(x, y, face, pk, hand) {
    const a = (face * Math.PI) / 180;
    const left = (pk[0] - x) * Math.sin(a) - (pk[1] - y) * Math.cos(a);
    const s = hand === "R" ? -1 : 1;
    const v = left * s;
    return v > 2.7 ? 3 : v < -2.2 ? -2.7 : v > 1.9 ? 2.2 : v > 0.7 ? 1.4 : v > -0.7 ? 0 : -1.4;
  }

  puck(fr, ghost = false) {
    const c = this.ctx;
    const [x, y] = fr.pk;
    if (this.eye && this.depth(x, y) < 6) return;
    const S = this.eye ? Math.max(1, Math.round((this.eye.f / this.depth(x, y) / (6 * 1.35)) * 2) / 2) : this.S;
    const z = fr.pz || 0;
    const w = 5 * S;
    const h = Math.max(4, Math.round(3.2 * S));
    const [X, Y] = this.at(x, y);
    const [, Yz] = this.at(x, y, z);
    if (z > 0.4) {
      const sh = this.shadow(w, h, "rgba(21,17,43,.35)");
      c.drawImage(sh, Math.round(X - w / 2), Math.round(Y - h / 2));
    }
    if (ghost) c.globalAlpha = 0.55; // someone is in front of it: still let the viewer find it
    if (!fr.carrier && !ghost) {
      // nobody has it: a ring on the ice, so the eye finds it at any speed
      const wide = Math.round((15 + 2 * Math.sin(performance.now() / 90)) * S);
      const r = this.shadow(wide, Math.round(wide * 0.5), "rgba(255,207,31,.6)");
      c.drawImage(r, Math.round(X - r.width / 2), Math.round(Y - r.height / 2));
    }
    const o = this.shadow(w + 3 * S, h + 3 * S, "#ffffff");
    const p = this.shadow(w, h, INK);
    c.drawImage(o, Math.round(X - o.width / 2), Math.round(Yz - o.height / 2));
    c.drawImage(p, Math.round(X - w / 2), Math.round(Yz - h / 2));
    c.globalAlpha = 1;
  }

  /** A trail only on passes and shots. */
  streak(fr, now) {
    const T0 = this.trail;
    if (fr.pk && fr.flying) T0.push({ x: fr.pk[0], y: fr.pk[1], z: fr.pz || 0, t: now, shot: fr.flying === "shot" });
    while (T0.length && (now - T0[0].t > (T0[0].shot ? 420 : 170) || T0.length > 40)) T0.shift();
    if (T0.length < 2) return;
    const S = this.S;
    for (let i = 1; i < T0.length; i += 1) {
      const a = T0[i - 1];
      const b = T0[i];
      if (Math.hypot(a.x - b.x, a.y - b.y) > 14) continue;
      const p = this.at(a.x, a.y, a.z);
      const q = this.at(b.x, b.y, b.z);
      if (b.shot) this.dots(p[0], p[1], q[0], q[1], S * 3, "#e0301e");
      this.dots(p[0], p[1], q[0], q[1], b.shot ? S * 1.5 : S, b.shot ? "#ffcf1f" : "#6f97cf");
    }
  }

  /** 3D: the benches and the penalty boxes, seen over the boards when they are across the ice from the camera. */
  seats3(fr, now, info) {
    const seat = (key, x, y, face, who, pose) => {
      if (this.depth(x, y) < 14 || !this.facing(x, y)) return;
      const d = this.man(key, x, y, face, pose, who, now, 0);
      if (d.px < -60 || d.px > this.W + 60) return;
      d.Y -= 1.4 * 5 * d.S;
      this.paintMan(d, SPRITE_H - FOOT_Y + 9);
    };
    ["home", "away"].forEach((side) => (fr.bench?.[side] || []).slice(0, 14).forEach((id, i) => {
      const mad = this.yell && this.yell.side === side && now - this.yell.t < 2300 && i % 3 !== 1;
      seat(`bench${id}`, (side === "home" ? -35 : 7) + (i % 8) * 3.7 + (i > 7 ? 1.8 : 0), i > 7 ? 51 : 47.2, 270, { ...(fr.roster.get(id) || {}), side }, mad ? 95 : POSE.sit);
    }));
    (fr.box || []).forEach(([id, x, y]) => seat(`box${id}`, x, y, 90, info(id), POSE.sit));
  }

  benches(fr, now) {
    const seats = fr.bench;
    if (!seats) return;
    const [, y0] = this.at(0, 45);
    if (y0 > this.H + 10) return;
    ["home", "away"].forEach((side) => {
      const x0 = side === "home" ? -35 : 7;
      (seats[side] || []).slice(0, 14).forEach((id, i) => {
        const who = fr.roster.get(id) || { side };
        const x = x0 + (i % 8) * 3.7 + (i > 7 ? 1.8 : 0);
        const [X] = this.at(x, 47);
        if (X < -80 || X > this.W + 80) return;
        const mad = this.yell && this.yell.side === side && now - this.yell.t < 2300 && i % 3 !== 1; // on their feet, giving it to the referee
        const d = this.man(`bench${id}`, x, i > 7 ? 51 : 47.2, 270, mad ? 95 : POSE.sit, { ...who, side }, now, 0);
        d.Y += Math.round(this.Z * 0.6);
        d.seat = true;
        this.paintMan(d);
      });
    });
  }

  labels(list, fr) {
    const c = this.ctx;
    const mode = fr.names;
    const S = this.S;
    let hov = null;
    if (this.mouse && mode !== "off") {
      let best = 30 * S;
      list.forEach((d) => {
        if (d.ref) return;
        const q = Math.hypot(d.px - this.mouse[0], d.py - 14 * S - this.mouse[1]);
        if (q < best) {
          best = q;
          hov = d.id;
        }
      });
    }
    this.hover = hov;
    const placed = [];
    const free = (x, y, w, h) => !placed.some((r) => x < r[0] + r[2] && x + w > r[0] && y < r[1] + r[3] && y + h > r[1]);
    if (fr.pk) {
      const [X, Y] = this.at(fr.pk[0], fr.pk[1], fr.pz || 0);
      placed.push([X - 4 * S, Y - 3 * S, 8 * S, 6 * S]); // a plate never sits on the puck
    }
    // the man with the puck and whoever is on him have names, the others a number; nobody outside the picture has a tag
    const own = list.find((d) => d.id === fr.carrier);
    let on = null;
    if (own && mode === "key") {
      let best = 14;
      list.forEach((d) => {
        if (d.ref || d.info.side === own.info.side) return;
        const q = Math.hypot(d.wx - own.wx, d.y - own.y);
        if (q < best) {
          best = q;
          on = d.id;
        }
      });
    }
    const order = [...list].sort((a, b) => (b.id === hov) - (a.id === hov) || (b.id === fr.carrier) - (a.id === fr.carrier) || b.y - a.y);
    order.forEach((d) => {
      if (d.ref) {
        if (!d.call) return;
        const p = this.plate({ goal: "GOAL", penalty: "PENALTY", delayed: "PENALTY COMING", offside: "OFFSIDE", icing: "ICING", dl_offside: "DELAYED OFFSIDE", dl_icing: "ICING?" }[d.call] || "WHISTLE", "ref", true);
        c.drawImage(p, clamp(Math.round(d.px - p.width / 2), 2, this.W - p.width - 2), Math.max(2, d.py - 40 * S - p.height));
        return;
      }
      const n = d.info.number;
      if (!(d.px >= 0 && d.px <= this.W)) return;
      const named = d.id === hov || d.id === this.select || d.id === fr.mark || mode === "all" || (mode === "key" && (d.id === fr.carrier || d.id === on));
      const text = named ? `${n ? `${n} ` : ""}${d.info.last || ""}`.trim() : mode === "off" ? "" : n ? String(n) : "";
      if (!text) return;
      const first = named && (d.id === hov || d.id === fr.carrier || d.id === this.select || d.id === fr.mark);
      const p = this.plate(text, d.info.side, named);
      const x = clamp(Math.round(d.px - p.width / 2), 2, this.W - p.width - 2);
      const tries = first ? [d.py - 34 * d.S - p.height, d.py + 5 * d.S] : [d.py + 4 * d.S, d.py - 33 * d.S - p.height];
      // a name goes under his skates and never across another man; when there is no room for it, it is left out
      const clear = (v) => first || !list.some((o) => o !== d && !o.ref && x < o.px + 6 * o.S && x + p.width > o.px - 6 * o.S && v < o.py - 2 * o.S && v + p.height > o.py - 27 * o.S);
      const y = tries.find((v) => v > 0 && v + p.height < this.H && free(x, v, p.width, p.height) && clear(v));
      if (y === undefined) return;
      placed.push([x, y, p.width, p.height]);
      c.drawImage(p, x, Math.round(y));
    });
  }

  /** Small map of the whole sheet. */
  map(cv, fr) {
    if (!cv || !this.kits.home) return;
    const w = 216;
    const h = 96;
    if (cv.width !== w) {
      cv.width = w;
      cv.height = h;
    }
    const c = cv.getContext("2d");
    if (!c) return;
    const X = (x) => Math.round(8 + (x + 100));
    const Y = (y) => Math.round(5.5 + (y + 42.5));
    c.fillStyle = INK;
    c.fillRect(0, 0, w, h);
    c.fillStyle = "#d3e8f8";
    for (let y = -42; y <= 42; y += 1) {
      const ay = Math.abs(y) - 14.5;
      const r = ay <= 0 ? 100 : 72 + Math.sqrt(784 - ay * ay);
      c.fillRect(X(-r), Y(y), Math.round(r * 2), 1);
    }
    c.fillStyle = "#d6283c";
    c.fillRect(X(0), Y(-42), 1, 85);
    c.fillRect(X(-89), Y(-36), 1, 73);
    c.fillRect(X(89), Y(-36), 1, 73);
    c.fillStyle = "#2654be";
    c.fillRect(X(-26), Y(-42), 2, 85);
    c.fillRect(X(25), Y(-42), 2, 85);
    fr.pos.forEach((p, id) => {
      if (p[1] < -42.6) return;
      const side = (fr.roster.get(id) || {}).side || "home";
      const x = X(clamp(p[0], -99, 99));
      const y = Y(clamp(p[1], -42, 42));
      c.fillStyle = INK;
      c.fillRect(x - 3, y - 3, 7, 7);
      c.fillStyle = id === fr.carrier ? "#ffcf1f" : side === "home" ? this.col.home : "#f7f7f2";
      c.fillRect(x - 2, y - 2, 5, 5);
      if (side === "away" && id !== fr.carrier) {
        c.fillStyle = this.col.away;
        c.fillRect(x - 1, y - 1, 3, 3);
      }
    });
    if (fr.pk) {
      c.fillStyle = "#ffffff";
      c.fillRect(X(fr.pk[0]) - 2, Y(fr.pk[1]) - 2, 4, 4);
      c.fillStyle = "#000000";
      c.fillRect(X(fr.pk[0]) - 1, Y(fr.pk[1]) - 1, 2, 2);
    }
    if (!this.full && !this.reduced && !this.eye) {
      const a = X(clamp(this.cam.x - this.cam.ft / 2, -106, 106));
      const b = X(clamp(this.cam.x + this.cam.ft / 2, -106, 106));
      c.strokeStyle = "#ffcf1f";
      c.lineWidth = 2;
      c.strokeRect(a, 2, b - a, h - 4);
    }
  }
}
