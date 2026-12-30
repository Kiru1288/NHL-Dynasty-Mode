import { DIRS, FOOT_X, FOOT_Y, POSE, SkaterArt, dirOf, makeKit, poseFrame } from "../live/pixelSkaters";

/* From the menu to the setup desk: the ice machine floods the screen, then a skater cuts the fresh sheet in two. */

const FLOOD = 850;   // machine crosses
const HOLD = 260;    // the name sits at centre ice
const CARVE = 330;   // skater crosses
const PART = 520;    // the halves slide apart
const WAIT = 5000;   // never keep anyone longer than this for a slow screen
const INK = "#15112b";
const KIT = { key: "wipe", body: "#d8232f", primary: "#d8232f", stripe_color: "#ffffff", stripe_accent: INK, number_color: "#ffffff" };

const inOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const clamp = (v) => Math.max(0, Math.min(1, v));

function sheet(W, H, title) {
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const g = cv.getContext("2d");
  const cols = ["#ffffff", "#f1f8ff", "#e2f0fe", "#d3e7fc"];
  const band = H / cols.length;
  cols.forEach((c, i) => { g.fillStyle = c; g.fillRect(0, Math.floor(i * band), W, Math.ceil(band) + 1); });
  for (let i = 1; i < cols.length; i += 1) {          // chequered seams, like the menu sky
    g.fillStyle = cols[i];
    for (let x = 0; x < W; x += 4) { g.fillRect(x, Math.floor(i * band) - 2, 2, 2); g.fillRect(x + 2, Math.floor(i * band) - 4, 2, 2); }
  }
  g.fillStyle = "rgba(255,255,255,0.9)";
  for (let i = 0; i < 26; i += 1) g.fillRect((i * 83) % W, (i * 47 + 9) % H, 24 + ((i * 29) % 70), 1);
  const cx = Math.round(W / 2);
  const cy = Math.round(H / 2);
  g.fillStyle = "#d8232f";
  g.fillRect(cx - 3, 0, 6, H);
  const r = Math.round(Math.min(W, H) * 0.4);
  for (let y = -r; y <= r; y += 1) {
    const o = Math.round(Math.sqrt(r * r - y * y));
    const q = (r - 4) * (r - 4) - y * y;
    g.fillStyle = "#1c3f9c";
    g.fillRect(cx - o, cy + y, o * 2, 1);
    if (q > 0) { const n = Math.round(Math.sqrt(q)); g.fillStyle = "#f1f8ff"; g.fillRect(cx - n, cy + y, n * 2, 1); }
  }
  let size = Math.round(H * 0.2);
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.lineJoin = "miter";
  const font = () => { g.font = `${size}px "Luckiest Guy", "Archivo Black", sans-serif`; };
  font();
  while (size > 12 && g.measureText(title).width > W * 0.88) { size -= 2; font(); }
  g.lineWidth = Math.max(5, size / 5);
  g.strokeStyle = INK;
  g.strokeText(title, cx + 2, cy + 5);
  g.strokeText(title, cx, cy + 2);
  g.fillStyle = "#ffcf1f";
  g.fillText(title, cx, cy + 2);
  return cv;
}

const MW = 118;
function machine(g, x, y, roll) {
  const px = (a, b, w, h, c) => { g.fillStyle = c; g.fillRect(x + a, y + b, w, h); };
  px(6, 70, 112, 4, "rgba(28,63,156,0.25)");
  px(0, 30, 112, 32, INK);                 // body
  px(3, 33, 106, 26, "#1d6fe0");
  px(3, 33, 106, 4, "#6aa8ff");
  px(3, 50, 106, 5, "#ffffff");
  px(3, 55, 106, 4, "#d8232f");
  px(58, 12, 58, 24, INK);                 // snow tank up front
  px(61, 15, 52, 18, "#ffffff");
  px(61, 28, 52, 5, "#c4defa");
  px(66, 8, 40, 7, INK);
  px(68, 9, 36, 5, "#f1f8ff");
  px(8, 22, 22, 11, INK);                  // seat
  px(11, 25, 16, 8, "#ffcf1f");
  px(26, 2, 17, 31, INK);                  // driver
  px(29, 17, 11, 14, "#d8232f");
  px(29, 6, 11, 10, "#eebf9c");
  px(27, 1, 15, 5, "#1c3f9c");
  px(38, 5, 7, 2, "#1c3f9c");
  px(36, 9, 2, 2, INK);
  px(38, 20, 12, 4, "#d8232f");
  px(50, 16, 3, 16, INK);
  px(-10, 56, 26, 14, INK);                // the towel and the hot water
  px(-7, 59, 20, 8, "#ffcf1f");
  [24, 84].forEach((w) => {
    px(w, 50, 24, 24, INK);
    px(w + 2, 48, 20, 28, INK);
    px(w + 5, 55, 14, 14, "#8d95b8");
    if (roll) px(w + 11, 53, 3, 18, INK); else px(w + 3, 60, 18, 3, INK);
  });
}

let running = false;

/** Cover the screen, call go() once nothing of the old screen shows, then open up when ready() says so. */
export function iceWipe({ title, go, ready }) {
  if (running) return;
  const still = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  const cv = document.createElement("canvas");
  const tall = window.innerHeight > window.innerWidth;
  const W = tall ? 240 : 480;
  const H = Math.max(120, Math.round((W * window.innerHeight) / Math.max(1, window.innerWidth)));
  cv.width = W;
  cv.height = H;
  const g = cv.getContext?.("2d");
  if (still || !g) { go(); return; }
  running = true;
  cv.setAttribute("aria-hidden", "true");
  cv.style.cssText = "position:fixed;inset:0;width:100vw;height:100vh;z-index:60000;image-rendering:pixelated;touch-action:none";
  document.body.appendChild(cv);

  const ice = sheet(W, H, title);
  const art = new SkaterArt(60);
  const kit = { ...makeKit(KIT), key: KIT.key };
  const big = tall ? 2 : 3;
  const scale = tall ? 1 : 2;
  const spray = [];
  const puff = (x, y, vx, vy) => spray.push({ x, y, vx, vy, t: 0 });
  const cutY = (x) => Math.round(H * 0.66 - (x / W) * H * 0.32);   // the skate line, bottom left to top right
  let phase = 0;
  let t = 0;
  let last = 0;
  let waited = 0;
  let live = true;

  const half = (up, off) => {
    g.save();
    g.beginPath();
    if (up) { g.moveTo(0, -H); g.lineTo(W, -H); g.lineTo(W, cutY(W) - off); g.lineTo(0, cutY(0) - off); }
    else { g.moveTo(0, cutY(0) + off); g.lineTo(W, cutY(W) + off); g.lineTo(W, H * 2); g.lineTo(0, H * 2); }
    g.closePath();
    g.clip();
    g.drawImage(ice, 0, up ? -off : off);
    g.restore();
    g.fillStyle = INK;
    for (let x = 0; x < W; x += 2) g.fillRect(x, cutY(x) + (up ? -off - 3 : off), 2, 3);
  };
  const flakes = (dt) => {
    g.fillStyle = "#ffffff";
    spray.forEach((s) => { s.t += dt; s.x += s.vx * dt; s.y += s.vy * dt; s.vy += 260 * dt; if (s.t < 0.5) g.fillRect(Math.round(s.x), Math.round(s.y), 3, 3); });
    while (spray.length > 160) spray.shift();
  };
  const end = () => { live = false; running = false; cv.remove(); };

  const frame = (now) => {
    if (!live) return;
    const ms = last ? Math.min(50, now - last) : 16;   // a slow first paint of the next screen must not eat the show
    waited += phase === 1 && last ? now - last : 0;
    last = now;
    t += ms;
    const dt = ms / 1000;
    g.clearRect(0, 0, W, H);
    if (phase === 0) {
      const k = clamp(t / FLOOD);
      const mw = MW * scale;
      const x = Math.round(-mw + (W + mw * 1.1) * (0.35 * k + 0.65 * inOut(k)));
      const edge = Math.max(0, x + 4 * scale);
      const lean = 0.18 * H;
      for (let y = 0; y < H; y += 2) {                // the wet edge leans back towards the top
        const e = Math.min(W, Math.round(edge - (1 - y / H) * lean + ((y * 7) % 11) + lean * 0.4));
        if (e > 0) { g.drawImage(ice, 0, y, e, 2, 0, y, e, 2); g.fillStyle = "#6aa8ff"; g.fillRect(e - 3, y, 3, 2); }
      }
      g.save();
      g.translate(x, Math.round(H * 0.94 - 76 * scale + (Math.floor(t / 70) % 2)));
      g.scale(scale, scale);
      machine(g, 0, 0, Math.floor(t / 60) % 2);
      g.restore();
      for (let i = 0; i < 3; i += 1) puff(x, H * 0.9, -60 - ((t * (i + 3)) % 90), -40 - ((t * (i + 5)) % 120));
      flakes(dt);
      if (k >= 1) { g.drawImage(ice, 0, 0); phase = 1; t = 0; requestAnimationFrame(() => { try { go(); } catch (e) { end(); throw e; } }); }
    } else if (phase === 1) {
      g.drawImage(ice, 0, 0);
      if (t >= HOLD && (waited > WAIT || !ready || ready())) { phase = 2; t = 0; spray.length = 0; }
    } else if (phase === 2) {
      g.drawImage(ice, 0, 0);
      const k = clamp(t / CARVE);
      const x = Math.round(-40 + (W + 110) * k);
      for (let i = 0; i < Math.min(W, x); i += 2) { g.fillStyle = INK; g.fillRect(i, cutY(i) - 1, 2, 3); }
      for (let i = 0; i < 4; i += 1) puff(x - 8, cutY(x), -120 - i * 30, -50 - ((t * (i + 3)) % 110));
      flakes(dt);
      const s = art.get(kit, { pose: POSE.stride, frame: poseFrame(POSE.stride, 0, t / 45), dir: dirOf(-14) % DIRS, hand: "L", build: "mid", reach: 1.4, skin: "medium" });
      g.imageSmoothingEnabled = false;
      g.drawImage(s.canvas, x - FOOT_X * big, cutY(x) - FOOT_Y * big, s.canvas.width * big, s.canvas.height * big);
      if (k >= 1) { phase = 3; t = 0; }
    } else {
      const k = clamp(t / PART);
      const off = Math.round(inOut(k) * H * 0.86);
      half(true, off);
      half(false, off);
      flakes(dt);
      if (k >= 1) { end(); return; }
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
