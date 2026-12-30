/* Pixel skaters for the live game.
   Every pose is modelled once from chunky rounded parts (skates, pads, jersey, helmet, stick), turned to one of 16
   directions, then painted onto a small pixel grid with three shades per colour and a thick dark outline.
   One set of poses therefore covers every team, custom jerseys included. Nothing here knows about React. */

import { MOVES, SAVES, MOVE_FRAMES, moveFrame, isGoalie } from "./pixelMoves";

export const INK = "#15112b";
export const SPRITE_W = 60;
export const SPRITE_H = 56;
export const FOOT_X = 30;
export const FOOT_Y = 45;
export const FT = 4.9; // sprite pixels per foot
const FLAT = 0.46; // how much depth is squashed: must match the rink camera
const TALL = 0.86;
export const DIRS = 16;

export const POSE = {
  stride: 0, glide: 1, backward: 2, stop: 3, shoot: 4, pass: 5, battle: 6, fall: 7, celebrate: 8, poke: 9, faceoff: 10, sit: 11, arm: 12, point: 13, walk: 14,
  ready: 20, slide: 21, butterfly: 22, glove: 23, cover: 24,
};
/** Frames per pose. One-shot poses play once and hold the last frame. */
export const FRAMES = { 0: 6, 1: 1, 2: 4, 3: 2, 4: 5, 5: 3, 6: 2, 7: 3, 8: 4, 9: 2, 10: 1, 11: 1, 12: 1, 13: 1, 14: 6, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2, ...MOVE_FRAMES };

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export function rgb(hex) {
  const h = String(hex || "").replace("#", "");
  const f = h.length === 3 ? h.replace(/./g, "$&$&") : h.slice(0, 6);
  const n = parseInt(f, 16);
  return /^[0-9a-f]{6}$/i.test(f) ? [n >> 16, (n >> 8) & 255, n & 255] : [90, 96, 120];
}
export const mix = (a, b, k) => a.map((v, i) => Math.round(v + (b[i] - v) * k));
/** ABGR for a Uint32 view over canvas pixels (little endian). */
export const pack = ([r, g, b], a = 255) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
const lum = ([r, g, b]) => (0.299 * r + 0.587 * g + 0.114 * b) / 255;
/** The colour if it reads on this background, else plain white or ink. */
export const readable = (c, on) => {
  const bg = lum(rgb(on));
  return c && Math.abs(lum(rgb(c)) - bg) > 0.42 ? c : bg > 0.5 ? INK : "#ffffff";
};
const tones = (hex) => {
  const c = Array.isArray(hex) ? hex : rgb(hex);
  const dark = lum(c) < 0.16;
  return [mix(c, [255, 255, 255], dark ? 0.26 : 0.24), dark ? mix(c, [255, 255, 255], 0.07) : c, mix(c, [21, 17, 43], lum(c) > 0.8 ? 0.2 : 0.36)].map((x) => pack(x));
};

export const SKIN = { fair: "#f3cbb0", light: "#eebf9c", medium: "#dba57c", olive: "#c99a6b", tan: "#c08a5c", brown: "#8f5f3f", deep: "#5f3f2b" };
const flesh = {};
const skinTones = (k) => {
  const c = SKIN[k] || SKIN.light;
  if (!flesh[c]) flesh[c] = tones(c);
  return flesh[c];
};

/** The colours a team needs, straight from the uniform the club designed (body, sleeves, shoulders, stripes, number). */
export function makeKit(u) {
  const body = u.body || "#f7f7f2";
  const light = lum(rgb(body)) > 0.7;
  const main = u.primary || body;
  const seen = (c, on, k) => (c && Math.abs(lum(rgb(c)) - lum(rgb(on))) > k ? c : null);
  const stripe = u.stripe_color || main;
  const second = u.stripe_accent || stripe;
  const pants = light ? main : lum(rgb(body)) > 0.62 ? u.stripe_color || INK : body;
  const helmet = light ? "#f4f5f0" : body;
  const num = seen(u.number_color, body, 0.22) || seen(u.stripe_color, body, 0.3) || (light ? INK : "#ffffff");
  return {
    key: [body, u.sleeve, u.shoulder, stripe, second, pants, u.stripe].join("|"),
    jersey: tones(body), sleeve: tones(u.sleeve || body), shoulder: tones(u.shoulder || body), stripe: tones(u.stripe === "none" ? body : stripe),
    stripe2: tones(["double", "triple", "heritage"].includes(u.stripe) ? second : u.stripe === "none" ? body : stripe),
    pants: tones(mix(rgb(pants), rgb(INK), lum(rgb(pants)) > 0.35 ? 0.3 : 0.12)), sock: tones(u.sleeve || body), helmet: tones(helmet),
    glove: tones(mix(rgb(light ? main : u.stripe_color || body), rgb(INK), 0.25)), skate: tones("#1d1a33"), steel: tones("#e9f1ff"), stick: tones("#7a4c22"), blade: tones("#111022"),
    pad: tones("#f2f3ee"), ink: pack(rgb(INK)), num, body, uniform: u, trousers: pack(mix(rgb(pants), rgb(INK), Math.max(0, lum(rgb(pants)) - 0.12) * 1.5 > 0.8 ? 0.8 : Math.max(0.25, Math.max(0, lum(rgb(pants)) - 0.12) * 1.5))),
  };
}

/** Officials: white with black stripes. A referee has the orange armband, a linesman does not. */
export function makeOfficial(chief) {
  const k = makeKit({ body: "#f6f6f2", shoulder: "#f6f6f2", sleeve: "#f6f6f2", stripe_color: "#16142a", primary: "#16142a", stripe: "single" });
  return { ...k, key: `zebra${chief ? 1 : 0}`, zebra: tones("#16142a"), band: chief ? tones("#ff7a1a") : null, helmet: tones("#17152b"), glove: null, pants: tones("#17152b"), sock: tones("#17152b") };
}

const SUITS = ["#23264a", "#3b3f52", "#5a4a3c", "#1b1a26", "#4b5a78", "#6a6470"];
const HAIR = ["#2a1c14", "#5b3a20", "#a9743a", "#1a1416", "#c9a25a", "#7a4a2a"];
/** Street clothes for the walk into the building: a suit, club-coloured tie, now and then a club toque. */
export function makeSuit(team, i) {
  const suit = tones(SUITS[i % SUITS.length]);
  const dark = tones("#17152b");
  const hat = i % 4 === 2;
  return { key: `suit${i % 12}${team}`, suit: true, tie: tones(team), shirt: tones("#f4f5f0"), jersey: suit, sleeve: suit, shoulder: suit, stripe: suit, stripe2: suit, pants: suit, sock: suit,
    helmet: tones(hat ? team : HAIR[(i * 5 + 1) % HAIR.length]), glove: null, skate: dark, steel: dark, stick: dark, blade: dark, pad: dark, ink: pack(rgb(INK)), num: "#ffffff", body: "#222222" };
}

const BUILD = { small: [0.92, 0.95], mid: [1, 1], big: [1.13, 1.05] }; // width, height

/** Body parts for a pose. f = forward, l = left, z = up, all in feet. */
function skeleton(pose, k, hand, reach) {
  const s = hand === "R" ? -1 : 1; // the side the stick is on
  const S = { hip: [0, 0, 2.65], chest: [0.55, 0, 4.05], head: [0.95, 0, 5.05], feet: [[0.1, 0.55, 0], [-0.1, -0.55, 0]], turn: 0,
    top: [1.0, -s * 0.35, 3.05], low: [1.5, s * 0.75, 2.45], blade: [3.1, s * reach, 0.12], one: false };
  const a = (Math.PI * 2 * k) / (FRAMES[pose] || 1);
  const legs = (T) => {
    const q = (Math.PI * k) / 3;
    const f = (x) => [Math.cos(x) * 1.05 - 0.15, 0.42 + Math.max(0, -Math.cos(x)) * 0.62, Math.max(0, Math.sin(x)) * 0.42];
    const [L, R] = [f(q), f(q + Math.PI)];
    T.feet = [L, [R[0], -R[1], R[2]]];
    T.chest = [0.9, 0, 3.95];
    T.head = [1.4, 0, 4.85];
  };
  if (MOVES[pose]) {
    if (reach === null) {
      S.blade = null;
      S.low = [0.5, s * 1.15, 2.5];
      S.top = [0.5, -s * 1.15, 2.5];
    }
    MOVES[pose][3](S, k, s, reach === null ? 1.4 : reach, legs);
    if (reach === null) S.blade = null;
    return S;
  }
  if (pose === POSE.stride) {
    const leg = (q) => {
      const c = Math.cos(q);
      return [c * 1.05 - 0.15, 0.42 + Math.max(0, -c) * 0.62, Math.max(0, Math.sin(q)) * 0.42];
    };
    const L = leg(a);
    const R = leg(a + Math.PI);
    S.feet = [L, [R[0], -R[1], R[2]]];
    S.chest = [0.95, Math.sin(a) * 0.1, 3.95];
    S.head = [1.5, 0, 4.85];
    S.low[0] += Math.cos(a) * 0.16;
  } else if (pose === POSE.glide) {
    S.feet = [[0.4, 0.5, 0], [-0.45, -0.5, 0]];
    S.chest = [0.75, 0, 3.95];
    S.head = [1.2, 0, 4.88];
  } else if (pose === POSE.backward) {
    const w = Math.sin(a) * 0.38;
    S.hip = [-0.35, 0, 2.4];
    S.chest = [0.3, 0, 3.8];
    S.head = [0.75, 0, 4.75];
    S.feet = [[w, 0.75 + Math.abs(w), 0], [-w, -0.75 - Math.abs(w), 0]];
    S.one = true;
    S.top = [1.3, s * 0.3, 2.8];
    S.low = [0.5, -s * 1.25, 2.9];
    S.blade = [3.9, s * 1.0, 0.12];
  } else if (pose === POSE.stop) {
    S.turn = 1;
    S.hip = [-0.55, 0, 2.3];
    S.chest = [-0.35, 0, 3.7];
    S.head = [0.05, 0, 4.65];
    S.feet = [[0.85, 0.35, 0], [0.15 - k * 0.2, -0.4, 0]];
  } else if (pose === POSE.shoot) {
    const B = [[-1.5, s * 2.0, 1.5], [0.3, s * 1.9, 0.2], [2.4, s * 1.1, 0.12], [3.6, -s * 0.5, 1.4], [3.3, -s * 0.9, 2.1]][k];
    S.blade = B;
    S.chest = [0.6 + k * 0.12, 0, 3.8];
    S.head = [1.1 + k * 0.1, 0, 4.75];
    S.low = [0.7 + B[0] * 0.28, s * 0.85 + (B[1] - s) * 0.18, 2.5 + B[2] * 0.2];
    S.top = [0.95 - k * 0.05, -s * 0.45, 3.1];
    S.feet = [[s > 0 ? -0.7 : 0.9, 0.6, 0], [s > 0 ? 0.9 : -0.7, -0.6, k > 2 ? 0.25 : 0]];
  } else if (pose === POSE.pass) {
    S.blade = [[0.9, s * 1.9, 0.12], [2.7, s * 1.1, 0.12], [3.6, s * 0.1, 0.5]][k];
    S.low = [0.9 + k * 0.4, s * 0.8, 2.45];
    S.feet = [[0.5, 0.55, 0], [-0.5, -0.55, 0]];
  } else if (pose === POSE.battle) {
    S.hip = [0, 0, 2.2];
    S.chest = [1.05, k ? 0.18 : -0.18, 3.35];
    S.head = [1.65, k ? 0.2 : -0.2, 4.1];
    S.feet = [[-0.2, 0.95, 0], [0.1 + k * 0.2, -0.95, 0]];
    S.low = [1.8, s * 0.8, 1.9];
    S.top = [1.4, -s * 0.5, 2.4];
    S.blade = [3.1, s * (k ? 1.1 : 1.6), 0.12];
  } else if (pose === POSE.fall) {
    const d = [0.55, 0.15, 0][k];
    S.hip = [0, 0, 0.65 + d * 2];
    S.chest = [1.5, 0.1, 0.7 + d * 2.4];
    S.head = [2.45, 0.15, 0.85 + d * 2.6];
    S.feet = [[-1.7, 0.7, 0.35 + d], [-1.9, -0.6, 0.2 + d]];
    S.low = [2.4, s * 1.5, 0.35];
    S.top = [2.2, -s * 1.2, 0.4];
    S.blade = [4.2, s * 2.2, 0.12];
  } else if (pose === POSE.celebrate) {
    const up = [0, 0.25, 0.4, 0.2][k];
    S.chest = [0.15, 0, 4.2 + up * 0.2];
    S.head = [0.3, 0, 5.2 + up * 0.2];
    S.feet = [[0.35, 0.5, up * 0.5], [-0.3, -0.5, 0]];
    S.low = [0.35, s * 1.2, 5.9 + up];
    S.top = [0.35, -s * 1.2, 5.9 + up];
    S.blade = [0.9, s * 2.5, 7.6 + up];
    S.one = true;
  } else if (pose === POSE.poke) {
    S.chest = [1.05, 0, 3.6];
    S.head = [1.6, 0, 4.5];
    S.one = true;
    S.top = [1.9 + k * 0.4, s * 0.35, 2.4];
    S.low = [0.3, -s * 1.3, 2.9];
    S.blade = [4.6 + k * 0.7, s * 0.4, 0.12];
    S.feet = [[0.9, 0.55, 0], [-0.7, -0.6, 0]];
  } else if (pose === POSE.faceoff) {
    S.hip = [-0.2, 0, 2.15];
    S.chest = [1.15, 0, 3.1];
    S.head = [1.85, 0, 3.75];
    S.feet = [[-0.1, 1.05, 0], [-0.1, -1.05, 0]];
    S.low = [2.1, s * 0.55, 1.6];
    S.top = [1.6, -s * 0.4, 2.3];
    S.blade = [3.2, s * 0.5, 0.12];
  } else if (pose === POSE.sit) {
    S.hip = [-0.3, 0, 1.7];
    S.chest = [0, 0, 3.2];
    S.head = [0.2, 0, 4.25];
    S.feet = [[1.0, 0.45, 0], [1.0, -0.45, 0]];
    S.low = [1.1, s * 0.6, 2.1];
    S.top = [1.1, -s * 0.6, 2.1];
    S.blade = null;
  }
  if (pose === POSE.walk) {
    const leg = (q) => [Math.cos(q) * 0.95, 0.3, Math.max(0, Math.sin(q)) * 0.3];
    const L = leg(a);
    const R = leg(a + Math.PI);
    S.feet = [L, [R[0], -R[1], R[2]]];
    S.hip = [0, 0, 2.75];
    S.chest = [0.12, 0, 4.2];
    S.head = [0.3, 0, 5.2];
    S.blade = null;
    const sw = Math.cos(a) * 0.75;
    S.low = [0.15 - s * sw, s * 1.05, 2.6];
    S.top = [0.15 + s * sw, -s * 1.05, 2.6];
    return S;
  }
  if (reach === null) {
    // an official: no stick, arms loose or up
    S.blade = null;
    S.low = [0.5, s * 1.15, 2.5];
    S.top = [0.5, -s * 1.15, 2.5];
    if (pose === POSE.arm) S.low = [0.2, s * 1.2, 6.5];
    if (pose === POSE.point) S.low = [2.9, s * 0.7, 3.9];
  }
  return S;
}

function goalieSkeleton(pose, k) {
  // The glove hand is the left one; the blocker holds the stick.
  const S = { hip: [-0.2, 0, 2.3], chest: [0.45, 0, 3.75], head: [0.85, 0, 4.75], knees: [[0.55, 0.85, 1.5], [0.55, -0.85, 1.5]], feet: [[0.15, 1.15, 0.1], [0.15, -1.15, 0.1]],
    glove: [1.1, 1.6, 2.6], block: [1.1, -1.5, 2.3], blade: [2.0, 0.1, 0.15] };
  if (SAVES[pose]) SAVES[pose][3](S, k);
  else if (pose === POSE.ready) S.chest[2] += k * 0.14;
  else if (pose === POSE.slide || pose === POSE.butterfly) {
    const wide = pose === POSE.butterfly ? 2.35 : 2.0;
    S.hip = [-0.1, 0, 1.45];
    S.chest = [0.35, 0, 2.95];
    S.head = [0.6, 0, 3.95];
    S.knees = [[0.65, 0.6, 0.6], [0.65, -0.6, 0.6]];
    S.feet = [[0.25, wide + k * 0.25, 0.5], [0.25, -(pose === POSE.slide ? 1.0 : wide + k * 0.25), pose === POSE.slide ? 0.3 : 0.5]];
    S.glove = [1.0, 1.75, 2.2];
    S.block = [1.0, -1.6, 1.9];
    S.blade = [1.9, 0, 0.15];
  } else if (pose === POSE.glove) S.glove = [0.7, 2.0, k ? 4.6 : 3.7];
  else if (pose === POSE.cover) {
    S.hip = [-0.5, 0, 1.2];
    S.chest = [0.9, 0, 1.9 - k * 0.2];
    S.head = [1.75, 0, 2.5 - k * 0.2];
    S.knees = [[0.3, 0.75, 0.5], [0.3, -0.75, 0.5]];
    S.feet = [[-1.0, 1.4, 0.4], [-1.0, -1.4, 0.4]];
    S.glove = [2.3, 0.5, 0.45];
    S.block = [1.7, -1.4, 0.7];
    S.blade = [2.6, -0.8, 0.15];
  }
  return S;
}

/** The same skeletons for the 3D players: every joint in one flat list, [forward, left, up] in feet.
 *  Skaters: hip, chest, head, feet, low hand, top hand, heel and toe of the stick. Goalies: hip, chest, head, feet, knees, glove, blocker, stick. */
export function rigOf({ pose, k, hand = "L", reach = 1.4, bank = 0, build = "mid" }) {
  const [wide, tall] = BUILD[build] || BUILD.mid;
  if (isGoalie(pose)) {
    const flip = hand === "R" ? -1 : 1;
    const G = goalieSkeleton(flip < 0 ? { 154: 155, 155: 154, 157: 158, 158: 157 }[pose] || pose : pose, k);
    const b = G.blade || G.block;
    return { flat: [G.hip, G.chest, G.head, G.feet[0], G.feet[1], G.knees[0], G.knees[1], G.glove, G.block, b].flat(), flip, wide: 1.06, tall: 1, bank: 0, grip: 9, stick: !!G.blade, down: G.hip[2] < 1.7 };
  }
  const B = skeleton(pose, k, hand, reach);
  const b = B.blade || B.low;
  return { flat: [B.hip, B.chest, B.head, B.feet[0], B.feet[1], B.low, B.top, b, [b[0] + 0.45, b[1] + (hand === "R" ? -0.95 : 0.95), b[2]]].flat(), flip: 1, wide, tall, bank, grip: 7, stick: !!B.blade, turn: B.turn, lefty: hand !== "R", down: B.hip[2] < 1.4 };
}

/** Paint one pose. Returns { canvas, back } where back is where a number sits when he faces away from the camera. */
export function bake(kit, { pose, frame, dir, hand = "L", build = "mid", reach = 1.4, skin, bank = 0 }) {
  const W = SPRITE_W;
  const H = SPRITE_H;
  const px = new Uint32Array(W * H);
  const near = new Float32Array(W * H).fill(-1e9);
  const solid = new Uint8Array(W * H);
  const th = (dir / DIRS) * Math.PI * 2;
  const co = Math.cos(th);
  const si = Math.sin(th);
  const [bw, bh] = BUILD[build] || BUILD.mid;
  const goalie = isGoalie(pose);
  const flip = goalie && hand === "R" ? -1 : 1; // a goalie who catches with the right hand
  const face = skinTones(skin);
  const P = ([f, l0, z]) => {
    const l = l0 * flip + bank * z * 0.17; // edges in, shoulders over the turn
    const wx = f * co + l * si;
    const wy = f * si - l * co;
    return [FOOT_X + wx * FT, FOOT_Y + (wy * FLAT - z * bh * TALL) * FT, (wy * TALL + z * FLAT) * FT];
  };
  let lift = 0; // the head is pulled forward a little so a dark edge separates it from the shoulders
  const ball = (p, r, mat, body = 1) => {
    const [cx, cy, n0] = p;
    const R = Math.max(0.55, r * FT);
    for (let y = Math.max(0, Math.round(cy - R)); y <= Math.min(H - 1, Math.round(cy + R)); y += 1)
      for (let x = Math.max(0, Math.round(cx - R)); x <= Math.min(W - 1, Math.round(cx + R)); x += 1) {
        const dx = (x - cx) / R;
        const dy = (y - cy) / R;
        const d2 = dx * dx + dy * dy;
        if (d2 > 1) continue;
        const h = Math.sqrt(1 - d2);
        const n = n0 + h * R + lift;
        const i = y * W + x;
        if (n <= near[i]) continue;
        near[i] = n;
        const li = -0.5 * dx - 0.72 * dy + 0.32 * h;
        const m = kit.zebra && mat === kit.jersey && ((x + 60 - Math.round(FOOT_X)) >> 1) % 2 ? kit.zebra : mat;
        px[i] = m[li > 0.62 ? 0 : li > -0.2 ? 1 : 2];
        solid[i] = body;
      }
  };
  const limb = (a, b, ra, rb, mat, body = 1) => {
    const A = P(a);
    const B = P(b);
    const n = Math.max(1, Math.ceil(Math.hypot(A[0] - B[0], A[1] - B[1], A[2] - B[2]) / 0.9));
    for (let i = 0; i <= n; i += 1) {
      const q = i / n;
      ball([A[0] + (B[0] - A[0]) * q, A[1] + (B[1] - A[1]) * q, A[2] + (B[2] - A[2]) * q], ra + (rb - ra) * q, mat, body);
    }
  };
  const at = (a, b, q) => a.map((v, i) => v + (b[i] - v) * q);
  const side = (p, l, z = 0) => [p[0], p[1] + l, p[2] + z];
  let chest;
  let blade = null;
  if (goalie) {
    // mirrored with him: his left stays his left
    const G = goalieSkeleton(flip < 0 ? { 154: 155, 155: 154, 157: 158, 158: 157 }[pose] || pose : pose, frame);
    chest = G.chest;
    [0, 1].forEach((i) => {
      const q = i ? -1 : 1;
      limb(side(G.hip, q * 0.4), G.knees[i], 0.62, 0.55, kit.pants);
      limb(G.knees[i], G.feet[i], 0.62, 0.56, kit.pad);
      [0.25, 0.75].forEach((v) => ball(P(at(G.knees[i], G.feet[i], v).map((c, j) => (j === 0 ? c + 0.3 : c))), 0.46, kit.stripe));
      ball(P(side(G.feet[i], 0, -0.02)), 0.34, kit.skate);
    });
    [-0.4, 0.4].forEach((q) => limb(side(G.hip, q), side(G.chest, q * 1.15), 0.72, 0.82, kit.jersey));
    limb(side(G.hip, -0.4, 0.35), side(G.hip, 0.4, 0.35), 0.78, 0.78, kit.stripe);
    limb(side(G.hip, -0.4, 0.05), side(G.hip, 0.4, 0.05), 0.79, 0.79, kit.stripe2);
    limb(side(G.chest, -0.75, 0.45), side(G.chest, 0.75, 0.45), 0.62, 0.62, kit.shoulder);
    limb(side(G.chest, 0.9), G.glove, 0.55, 0.42, kit.sleeve);
    limb(side(G.chest, -0.9), G.block, 0.55, 0.42, kit.sleeve);
    ball(P(G.glove), 0.8, kit.glove);
    ball(P([G.glove[0] + 0.35, G.glove[1], G.glove[2]]), 0.45, kit.stripe);
    limb(side(G.block, 0, 0.45), side(G.block, 0, -0.35), 0.56, 0.56, kit.pad);
    if (G.blade) {
      limb(G.block, G.blade, 0.14, 0.26, kit.stick, 0);
      limb(G.blade, side(G.blade, 1.3), 0.24, 0.24, kit.blade, 0);
    }
    lift = 4;
    ball(P([G.head[0], 0, G.head[2] + 0.15]), 0.84, kit.helmet);
    ball(P([G.head[0] + 0.4, 0, G.head[2]]), 0.58, kit.steel);
    ball(P([G.head[0] + 0.82, 0, G.head[2] + 0.12]), 0.26, kit.skate);
    lift = 0;
  } else {
    const B = skeleton(pose, frame, hand, reach);
    chest = B.chest;
    [0, 1].forEach((i) => {
      const q = i ? -1 : 1;
      const foot = B.feet[i];
      const hip = side(B.hip, q * 0.38);
      const knee = at(hip, foot, 0.52);
      knee[0] += pose === POSE.fall || B.hip[2] < 1.4 ? 0.1 : 0.55;
      limb(hip, knee, 0.58 * bw, 0.5 * bw, kit.pants);
      const ankle = [foot[0], foot[1], foot[2] + 0.55];
      limb(knee, ankle, 0.46, 0.36, kit.sock);
      ball(P(at(knee, ankle, 0.5)), 0.43, kit.stripe);
      const toe = B.turn ? [foot[0], foot[1] - 0.6, foot[2] + 0.3] : [foot[0] + 0.62, foot[1], foot[2] + 0.3];
      const heel = B.turn ? [foot[0], foot[1] + 0.35, foot[2] + 0.3] : [foot[0] - 0.3, foot[1], foot[2] + 0.3];
      limb(heel, toe, 0.32, 0.27, kit.skate);
      limb([heel[0], heel[1], foot[2]], [toe[0], toe[1], foot[2]], 0.09, 0.09, kit.steel, 0);
    });
    const wide = 0.42 * bw;
    [-wide, wide].forEach((q) => limb(side(B.hip, q, 0.15), side(B.chest, q * 1.3), 0.6 * bw, 0.72 * bw, kit.jersey));
    if (!kit.zebra) {
      limb(side(B.hip, -wide, 0.45), side(B.hip, wide, 0.45), 0.665 * bw, 0.665 * bw, kit.stripe);
      limb(side(B.hip, -wide, 0.16), side(B.hip, wide, 0.16), 0.67 * bw, 0.67 * bw, kit.stripe2);
      limb(side(B.chest, -wide * 1.5, 0.42), side(B.chest, wide * 1.5, 0.42), 0.6 * bw, 0.6 * bw, kit.shoulder);
    }
    if (kit.suit) {
      limb([B.chest[0] + 0.62, 0, B.chest[2] + 0.5], [B.chest[0] + 0.6, 0, B.chest[2] - 0.35], 0.34, 0.16, kit.shirt);
      limb([B.chest[0] + 0.86, 0, B.chest[2] + 0.35], [B.chest[0] + 0.72, 0, B.chest[2] - 0.5], 0.14, 0.17, kit.tie);
    }
    const sl = side(B.chest, 0.95 * bw, 0.12);
    const sr = side(B.chest, -0.95 * bw, 0.12);
    const lefty = hand !== "R"; // a left shot has the left hand low on the stick
    const hl = lefty ? B.low : B.top;
    const hr = lefty ? B.top : B.low;
    [[sl, hl, 1], [sr, hr, -1]].forEach(([sh, h, q]) => {
      const el = at(sh, h, 0.5);
      el[1] += q * 0.38;
      el[2] -= pose === POSE.celebrate ? 0 : 0.18;
      limb(sh, el, 0.5 * bw, 0.4, kit.zebra ? kit.jersey : kit.shoulder);
      limb(at(sh, el, 0.45), el, 0.47 * bw, 0.41, kit.zebra ? kit.jersey : kit.sleeve);
      limb(el, h, 0.4, 0.33, kit.zebra ? kit.jersey : kit.sleeve);
      if (kit.band) ball(P(at(sh, el, 0.75)), 0.52, kit.band);
      if (!kit.zebra) {
        ball(P(at(el, h, 0.38)), 0.43, kit.stripe);
        ball(P(at(el, h, 0.62)), 0.42, kit.stripe2);
      }
      const bare = pose >= 103 && pose <= 113;
      ball(P(h), bare ? 0.4 : kit.glove ? 0.48 : 0.34, bare ? face : kit.glove || face);
    });
    const hd = [B.head[0] + 0.1, B.head[1], B.head[2] + 0.2];
    lift = 4;
    ball(P(hd), 0.82, kit.helmet);
    ball(P([hd[0] + (kit.suit ? 0.4 : 0.46), hd[1], hd[2] - (kit.suit ? 0.24 : 0.3)]), kit.suit ? 0.68 : 0.52, face);
    if (!kit.suit) ball(P([hd[0] + 0.62, hd[1], hd[2] + 0.06]), 0.4, kit.skate); // visor
    lift = 0;
    if (B.blade) {
      const grip = B.one ? B.top : B.top;
      limb(grip, B.blade, 0.14, 0.13, kit.stick, 0);
      // the heel is on the shaft and the toe points away from his body, on the side he shoots from
      const end = [B.blade[0] + 0.45, B.blade[1] + (hand === "R" ? -0.95 : 0.95), B.blade[2]];
      limb(B.blade, end, 0.24, 0.2, kit.blade, 0);
      blade = P(end);
    }
  }
  // Where one part passes in front of another, darken the edge so arms and legs read.
  const out = new Uint32Array(px);
  for (let y = 0; y < H; y += 1)
    for (let x = 0; x < W; x += 1) {
      const i = y * W + x;
      if (solid[i]) {
        const edge = (j) => solid[j] && near[j] - near[i] > 3.4;
        if ((x > 0 && edge(i - 1)) || (x < W - 1 && edge(i + 1)) || (y > 0 && edge(i - W))) out[i] = kit.ink;
      } else if (!px[i] && ((x > 0 && solid[i - 1]) || (x < W - 1 && solid[i + 1]) || (y > 0 && solid[i - W]) || (y < H - 1 && solid[i + W]))) out[i] = kit.ink;
    }
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (ctx) ctx.putImageData(new ImageData(new Uint8ClampedArray(out.buffer), W, H), 0, 0);
  const b = P([chest[0] - 0.75, chest[1], chest[2] - 0.05]);
  return { canvas, back: si < -0.5 && pose !== POSE.fall && chest[2] > 2.2 ? [Math.round(b[0]), Math.round(b[1])] : null, blade };
}

/** Sprites are painted the first time they are needed and kept. */
export class SkaterArt {
  constructor(limit = 7000) {
    this.map = new Map();
    this.limit = limit;
  }

  get(kit, o) {
    const key = `${kit.key}/${o.pose}/${o.frame}/${o.dir}/${o.hand}/${o.build}/${o.reach}/${o.bank || 0}/${o.skin || ""}`;
    let v = this.map.get(key);
    if (!v) {
      if (this.map.size >= this.limit) this.map.delete(this.map.keys().next().value);
      v = bake(kit, o);
      this.map.set(key, v);
    }
    return v;
  }
}

/** Which frame to show: feet turn over with skating speed, one-shot poses play from when they began. */
export function poseFrame(pose, age, travelled) {
  const n = FRAMES[pose] || 1;
  if (MOVES[pose] || SAVES[pose]) return moveFrame(pose, age, travelled);
  if (pose === POSE.stride || pose === POSE.backward) return Math.floor(travelled / (pose === POSE.stride ? 2.3 : 2.0)) % n;
  if (pose === POSE.celebrate || pose === POSE.battle || pose === POSE.ready) return Math.floor(age * (pose === POSE.ready ? 1.4 : 7)) % n;
  if (pose === POSE.pass || pose === POSE.shoot) return clamp(Math.floor(age * 13), 0, n - 1);
  return clamp(Math.floor(age * 9), 0, n - 1);
}

export const dirOf = (deg) => ((Math.round((deg / 360) * DIRS) % DIRS) + DIRS) % DIRS;

const GLYPH = { 0: [7, 5, 5, 5, 7], 1: [2, 6, 2, 2, 7], 2: [7, 1, 7, 4, 7], 3: [7, 1, 7, 1, 7], 4: [5, 5, 7, 1, 1], 5: [7, 4, 7, 1, 7], 6: [7, 4, 7, 5, 7], 7: [7, 1, 1, 2, 2], 8: [7, 5, 7, 5, 7], 9: [7, 5, 7, 1, 7] };
/** Tiny 3x5 number, s = size of one pixel. */
export function drawNumber(ctx, text, cx, cy, s, color) {
  const t = String(text);
  let x = Math.round(cx - ((t.length * 4 - 1) * s) / 2);
  const y0 = Math.round(cy - 2.5 * s);
  ctx.fillStyle = color;
  for (const ch of t) {
    const g = GLYPH[ch];
    if (g) for (let r = 0; r < 5; r += 1) for (let c = 0; c < 3; c += 1) if (g[r] & (4 >> c)) ctx.fillRect(x + c * s, y0 + r * s, s, s);
    x += 4 * s;
  }
}
