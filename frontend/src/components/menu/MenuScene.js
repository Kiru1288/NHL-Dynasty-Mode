import React, { useEffect, useRef } from "react";
import { DIRS, FOOT_X, FOOT_Y, POSE, SkaterArt, dirOf, makeKit, poseFrame } from "../live/pixelSkaters";
import { ditherSky } from "../../utils/pastelBackdrop";

/* The picture behind the main menu: a game of shinny on a frozen pond, drawn in the live game's own pixels. */

const W = 480;
const H = 270;
const ICE = 176;
const SKY = ["#8fb4f2", "#bcaef0", "#f3b4d4", "#ffc9ae", "#ffe3bd"];
const KITS = [
  { key: "menu-a", body: "#d8232f", primary: "#d8232f", stripe_color: "#ffffff", stripe_accent: "#15112b", number_color: "#ffffff" },
  { key: "menu-b", body: "#f7f7f2", primary: "#1c3f9c", stripe_color: "#1c3f9c", stripe_accent: "#ffcf1f", number_color: "#1c3f9c" },
];

function paintSet() {
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const g = cv.getContext("2d");
  ditherSky(g, W, ICE, SKY, { steps: 4 });
  const px = (x, y, w, h, c) => { g.fillStyle = c; g.fillRect(Math.round(x), Math.round(y), w, h); };
  // low sun
  for (let y = -26; y <= 26; y += 2) {
    const half = Math.round(Math.sqrt(26 * 26 - y * y) / 2) * 2;
    if (y < 6 || y % 6) px(344 - half, 132 + y, half * 2, 2, y < -6 ? "#fff4c9" : "#ffe08f");
  }
  // hills, far then near
  const hill = (base, amp, len, off, c) => {
    for (let x = 0; x < W; x += 3) px(x, base - Math.round((Math.sin((x + off) / len) + Math.sin((x + off) / (len * 0.43)) * 0.4) * amp), 3, 90, c);
  };
  hill(150, 13, 61, 20, "#c79bd1");
  hill(161, 8, 37, 90, "#9a7fc4");
  // pines
  const pine = (x, y, s, c, snow) => {
    for (let r = 0; r < 4; r += 1) {
      const wide = (3 + r * 3) * s;
      px(x - wide / 2, y - (22 - r * 5) * s, wide, 5 * s, c);
      px(x - wide / 2, y - (22 - r * 5) * s, Math.round(wide * 0.6), s, snow);
    }
    px(x - s, y - 2 * s, 2 * s, 3 * s, "#4a3358");
  };
  [[14, 2], [38, 1.5], [66, 2], [98, 1.5], [404, 1.5], [430, 2], [462, 2.4], [388, 1]].forEach(([x, s]) => pine(x, ICE + 1, s, "#4d4a86", "#e9ddff"));
  // snow bank and ice
  g.save();
  g.translate(0, ICE);
  ditherSky.call(null, { createImageData: (w, h) => g.createImageData(w, h), putImageData: (d) => g.putImageData(d, 0, ICE) }, W, H - ICE, ["#fff3ea", "#dfeefd", "#c4defa"], { steps: 4 });
  g.restore();
  px(0, ICE - 3, W, 5, "#ffffff");
  px(0, ICE + 2, W, 1, "#c9b6e4");
  [[40, 196, 60], [210, 189, 44], [330, 214, 84], [120, 238, 96], [396, 246, 50], [18, 262, 40], [270, 258, 70]].forEach(([x, y, w]) => px(x, y, w, 1, "#ffffff"));
  // red line and goals
  px(0, 206, W, 2, "rgba(216,35,47,0.28)");
  return cv;
}

function goal(g, x, y, s) {
  g.fillStyle = "#c8201f";
  g.fillRect(x - s * 11, y - 21, 2, 21);
  g.fillRect(x + s * 9 - 2, y - 21, 2, 21);
  g.fillRect(Math.min(x - s * 11, x + s * 9), y - 22, 20, 2);
  g.fillStyle = "rgba(255,255,255,0.75)";
  for (let i = 0; i < 18; i += 3) { g.fillRect(Math.min(x - s * 11, x + s * 9) + i + 1, y - 20, 1, 19); }
  for (let j = 0; j < 19; j += 4) g.fillRect(Math.min(x - s * 11, x + s * 9), y - 19 + j, 20, 1);
}

export default function MenuScene() {
  const ref = useRef(null);
  useEffect(() => {
    const g = ref.current?.getContext?.("2d");
    if (!g) return undefined;
    const set = paintSet();
    const art = new SkaterArt(1200);
    const kits = KITS.map((k) => ({ ...makeKit(k), key: k.key }));
    const still = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    const men = [0, 1, 2, 3, 4, 5].map((i) => ({
      kit: kits[i % 2], no: i, x: 60 + i * 68, y: 196 + ((i * 37) % 56), vx: 0, vy: 0, dir: 0, went: i * 3,
      skin: ["light", "brown", "medium", "fair", "deep", "tan"][i], hand: i % 3 ? "L" : "R", act: null, at: 0,
    }));
    const puck = { x: 240, y: 222, vx: 0, vy: 0, by: 0, held: 0 };
    const clouds = [[30, 26, 1.7], [170, 48, 1.1], [300, 18, 2.1], [420, 60, 1.3]].map(([x, y, s]) => ({ x, y, s }));
    const snow = Array.from({ length: 46 }, (_, i) => ({ x: (i * 97 + ((i * i * 31) % 89)) % W, y: (i * i * 47 + i * 13) % H, v: 8 + (i % 5) * 4 }));
    let last = 0;
    let raf = 0;
    let left = 28;                               // the menu covers the left half on a wide screen, so they play on the rest
    const step = (dt, now) => {
      left = window.innerWidth > 860 && window.innerWidth > window.innerHeight ? 284 : 28;
      const lo = left + 12;
      const boss = men[puck.by];
      men.forEach((m, i) => {
        const mine = m.kit === boss.kit;
        const goalX = boss.kit === kits[0] ? 452 : left;
        let tx;
        let ty;
        if (m === boss) { tx = goalX; ty = 222 + Math.sin(now / 900 + i) * 26; }
        else if (mine) { tx = Math.max(lo, Math.min(W - 40, boss.x + (goalX === 452 ? 1 : -1) * (i < 2 ? -70 : 74))); ty = i < 2 ? 246 : boss.y > 222 ? 196 : 254; }
        else { const deep = Math.floor(i / 2); tx = Math.max(lo, Math.min(W - 40, boss.x + (goalX === 452 ? 1 : -1) * (30 + deep * 46))); ty = deep === 0 ? boss.y : deep === 1 ? 200 : 252; }
        const dx = tx - m.x;
        const dy = ty - m.y;
        const d = Math.hypot(dx, dy) || 1;
        const top = m === boss ? 46 : 52;
        m.vx += ((dx / d) * top - m.vx) * dt * 1.6;
        m.vy += ((dy / d) * top * 0.6 - m.vy) * dt * 1.6;
        men.forEach((o) => { if (o !== m) { const q = Math.hypot(o.x - m.x, (o.y - m.y) * 2) || 1; if (q < 40) { m.vx += ((m.x - o.x) / q) * 60 * dt; m.vy += ((m.y - o.y) / q) * 40 * dt; } } });
        m.x = Math.max(left - 12, Math.min(W - 16, m.x + m.vx * dt));
        m.y = Math.max(ICE + 14, Math.min(H - 10, m.y + m.vy * dt));
        const v = Math.hypot(m.vx, m.vy);
        m.went += (v * dt) / 7;
        if (v > 6) m.dir = (Math.atan2(m.vy * 1.6, m.vx) * 180) / Math.PI;
        if (m.act && now - m.at > 420) m.act = null;
      });
      if (puck.held >= 0) {
        puck.held += dt;
        const s = Math.cos((boss.dir * Math.PI) / 180) >= 0 ? 1 : -1;
        puck.x += (boss.x + s * 13 - puck.x) * Math.min(1, dt * 14);
        puck.y += (boss.y + 2 - puck.y) * Math.min(1, dt * 14);
        const goalX = boss.kit === kits[0] ? 452 : left;
        const near = Math.abs(boss.x - goalX) < (452 - left) * 0.2;
        if (near || puck.held > 2.3) {
          boss.act = near ? "shoot" : "pass";
          boss.at = now;
          const mates = men.filter((m) => m.kit === boss.kit && m !== boss);
          const to = near ? { x: goalX, y: 222, vx: 0, vy: 0 } : mates[Math.floor(now / 7) % mates.length];
          const d = Math.hypot(to.x - puck.x, to.y - puck.y) || 1;
          const sp = near ? 260 : 150;
          puck.vx = ((to.x - puck.x) / d) * sp;
          puck.vy = ((to.y - puck.y) / d) * sp;
          puck.held = -1;
          puck.t = 0;
        }
      } else {
        puck.t += dt;
        puck.x += puck.vx * dt;
        puck.y += puck.vy * dt;
        if (puck.x < left - 8 || puck.x > W - 20) { puck.vx *= -0.35; puck.vy += 14; puck.x = Math.max(left - 8, Math.min(W - 20, puck.x)); }
        puck.y = Math.max(ICE + 12, Math.min(H - 8, puck.y));
        if (puck.t > 0.25) {
          const i = men.findIndex((m) => Math.hypot(m.x - puck.x, (m.y - puck.y) * 1.5) < 14);
          if (i >= 0 || puck.t > 2) { puck.by = i >= 0 ? i : Math.floor(now) % 6; puck.held = 0; }
        }
      }
    };
    const draw = (now) => {
      g.drawImage(set, 0, 0);
      clouds.forEach((c) => {
        const x = Math.round(((c.x + (now / 1000) * c.s * 2.2) % (W + 90)) - 70);
        g.fillStyle = "#fff3f2";
        [[8, 0, 26], [0, 4, 48], [4, 8, 56]].forEach(([a, b, w]) => g.fillRect(x + a, c.y + b, w, 4));
        g.fillStyle = "#e9c6e4";
        g.fillRect(x + 8, c.y + 12, 44, 2);
      });
      goal(g, left, 222, -1);
      goal(g, 452, 222, 1);
      const list = [...men, { puck: true, y: puck.y }].sort((a, b) => a.y - b.y);
      list.forEach((m) => {
        if (m.puck) {
          g.fillStyle = "rgba(80,90,160,0.3)";
          g.fillRect(Math.round(puck.x) - 2, Math.round(puck.y) + 1, 5, 1);
          g.fillStyle = "#15112b";
          g.fillRect(Math.round(puck.x) - 2, Math.round(puck.y) - 1, 4, 2);
          return;
        }
        const pose = m.act ? POSE[m.act] : POSE.stride;
        const s = art.get(m.kit, { pose, frame: poseFrame(pose, (now - m.at) / 1000, m.went), dir: dirOf(m.dir) % DIRS, hand: m.hand, build: "mid", reach: 1.4, skin: m.skin });
        g.fillStyle = "rgba(80,90,160,0.22)";
        g.fillRect(Math.round(m.x) - 9, Math.round(m.y) - 1, 18, 3);
        g.drawImage(s.canvas, Math.round(m.x) - FOOT_X, Math.round(m.y) - FOOT_Y);
      });
      g.fillStyle = "#ffffff";
      snow.forEach((f) => g.fillRect(Math.round((f.x + Math.sin((now / 1000 + f.v)) * 6 + W) % W), Math.round((f.y + (now / 1000) * f.v) % H), f.v > 18 ? 2 : 1, f.v > 18 ? 2 : 1));
    };
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      if (now - last < 32) return;               // 30 pictures a second is plenty for pixels
      const dt = Math.min(0.06, (now - last) / 1000);
      last = now;
      step(dt, now);
      draw(now);
    };
    if (still) { for (let i = 0; i < 40; i += 1) step(0.05, i * 50); draw(2000); } else raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <canvas ref={ref} className="mmn-scene" width={W} height={H} aria-hidden="true" />;
}
