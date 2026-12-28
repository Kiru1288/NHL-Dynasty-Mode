import React, { useEffect, useRef } from "react";

const W = 480;
const H = 270;

/** Small seeded generator, so the same building always holds the same crowd. */
function seeded(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const SKIN = ["#f2c9a0", "#d99a6c", "#a86a42", "#6f4327", "#f7dcc0"];

function drawArena(ctx, home, away, cheer, frame) {
  const box = (x, y, w, h, c) => { ctx.fillStyle = c; ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h)); };
  // roof and rafters
  box(0, 0, W, H, "#141031");
  for (let y = 0; y < 34; y += 11) box(0, y, W, 2, "#2b2560");
  for (let x = 8; x < W; x += 34) { box(x, 0, 3, 34, "#2b2560"); box(x + 10, 6, 14, 5, "#fff6c2"); box(x + 12, 11, 10, 2, "#ffcf1f"); }
  // light beams
  for (let x = 25; x < W; x += 68) {
    ctx.fillStyle = "rgba(255,246,194,.07)";
    ctx.beginPath(); ctx.moveTo(x, 12); ctx.lineTo(x - 46, 150); ctx.lineTo(x + 46, 150); ctx.fill();
  }
  // banners
  [40, 78, 116, 348, 386, 424].forEach((x, i) => {
    const c = i % 2 ? home[1] : home[0];
    box(x, 20, 22, 30, "#15112b"); box(x + 2, 20, 18, 26, c); box(x + 5, 26, 12, 3, "#ffffff"); box(x + 7, 33, 8, 7, i % 2 ? home[0] : home[1]);
    box(x + 2, 46, 6, 3, c); box(x + 14, 46, 6, 3, c);
  });
  // two decks of fans
  const rnd = seeded(90210);
  for (let row = 0; row < 13; row += 1) {
    const y = 58 + row * 9;
    const deck = row === 5;
    box(0, y + 4, W, 9, row % 2 ? "#231d52" : "#2a2362");
    if (deck) { box(0, y, W, 9, "#15112b"); for (let x = 6; x < W; x += 60) box(x, y + 2, 44, 5, x % 120 === 6 ? home[0] : "#ffcf1f"); continue; }
    for (let x = (row % 2) * 4; x < W; x += 8) {
      const a = rnd(); const b = rnd(); const c = rnd();
      if (a < 0.07) continue;
      const up = cheer ? (c < 0.75 ? 2 + ((x + frame * 3) % 3) : 0) : (c < 0.05 && frame % 2 ? 1 : 0);
      const shirt = b < 0.52 ? home[0] : b < 0.72 ? home[1] : b < 0.8 ? away[0] : ["#fbf5e4", "#6b34dc", "#157a33", "#c4271b"][Math.floor(c * 4)];
      box(x + 1, y + 4 - up, 6, 6, shirt);
      box(x + 2, y - up, 4, 4, SKIN[Math.floor(a * 5)]);
      box(x + 2, y - 1 - up, 4, 1, b < 0.5 ? "#15112b" : home[0]);
      if (cheer && c < 0.35) { box(x, y - 2 - up, 1, 6, SKIN[Math.floor(a * 5)]); box(x + 7, y - 2 - up, 1, 6, SKIN[Math.floor(a * 5)]); }
    }
  }
  // glass, boards, ice
  ctx.fillStyle = "rgba(190,225,255,.22)"; ctx.fillRect(0, 160, W, 18);
  for (let x = 0; x < W; x += 40) box(x, 160, 1, 18, "#cfe6ff");
  box(0, 178, W, 16, "#fbfbff"); box(0, 178, W, 2, "#15112b"); box(0, 191, W, 3, "#ffcf1f"); box(0, 194, W, 2, "#15112b");
  for (let x = 10; x < W; x += 74) { box(x, 182, 54, 7, x % 148 === 10 ? home[0] : "#2350ad"); box(x + 6, 184, 42, 2, "#ffffff"); }
  box(0, 196, W, H - 196, "#e8f4ff");
  for (let y = 200; y < H; y += 9) box((y * 37) % W, y, 60, 1, "#cfe5f7");
  box(0, 214, W, 3, "#2f6fd0"); box(W / 2 - 2, 196, 4, H, "#d2362a");
  ctx.strokeStyle = "#2f6fd0"; ctx.lineWidth = 3; ctx.beginPath(); ctx.ellipse(W / 2, 244, 62, 21, 0, 0, Math.PI * 2); ctx.stroke();
  // skaters
  const man = (x, y, c, trim, flip) => {
    const d = flip ? -1 : 1;
    box(x - 4, y + 21, 14, 2, "#b8d3ea");
    box(x, y - 5, 7, 5, trim); box(x + 1, y, 5, 4, "#f2c9a0"); box(x - 2, y + 4, 11, 9, c); box(x - 2, y + 9, 11, 2, trim);
    box(x - 1, y + 13, 4, 7, "#15112b"); box(x + 5, y + 13, 4, 7, "#15112b"); box(x - 2, y + 20, 5, 1, "#8d93a8"); box(x + 5, y + 20, 5, 1, "#8d93a8");
    for (let i = 0; i < 9; i += 1) box(x + 3 + d * (4 + i), y + 9 + i, 2, 2, "#a5713a");
    box(x + 3 + d * 13, y + 18, d * 5, 2, "#a5713a");
  };
  const s = frame % 2;
  man(66, 222 + s, away[0], away[1], false); man(150, 206, home[0], home[1], true); man(W / 2 - 24, 228, away[0], away[1], false);
  man(W / 2 + 18, 228, home[0], home[1], true); man(338, 206 + s, away[0], away[1], false); man(406, 224, home[0], home[1], true);
  box(W / 2 + 1, 249, 4, 2, "#15112b");
}

const hex = (v, d) => (/^#[0-9a-f]{6}$/i.test(String(v || "")) ? v : d);

/** The rink on game night, as pixels. Fills its parent; the crowd stands up while `cheer` is on. */
export default function PixelArena({ home = {}, away = {}, cheer = false }) {
  const ref = useRef(null);
  const h0 = hex(home.primary, "#c4271b");
  const h1 = hex(home.secondary, "#fbf5e4");
  const a0 = hex(away.primary, "#2350ad");
  const a1 = hex(away.secondary, "#fbf5e4");
  useEffect(() => {
    let ctx = null;
    try { ctx = ref.current?.getContext?.("2d"); } catch { ctx = null; }
    if (!ctx) return undefined;
    const still = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    let frame = 0;
    const paint = () => { if (!document.hidden) drawArena(ctx, [h0, h1], [a0, a1], cheer, frame); frame += 1; };
    paint();
    if (still) return undefined;
    const id = setInterval(paint, cheer ? 180 : 700);
    return () => clearInterval(id);
  }, [h0, h1, a0, a1, cheer]);
  return <canvas ref={ref} className="pixel-arena" width={W} height={H} aria-hidden="true" />;
}
