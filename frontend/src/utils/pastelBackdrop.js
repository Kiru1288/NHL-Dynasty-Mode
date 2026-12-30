/* The pastel pixel sky behind the whole game: peach over pink and lilac to pale blue, in dithered steps.
   Drawn once on a tiny canvas and stretched with hard pixels, so it costs nothing while you play. */

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

/** Paint a top-to-bottom gradient of `stops` in hard steps, checkered where two steps meet. */
export function ditherSky(ctx, w, h, stops, { bend = 0, steps = 5 } = {}) {
  const cols = [];
  for (let i = 0; i < stops.length - 1; i += 1) {
    const a = hex(stops[i]);
    const b = hex(stops[i + 1]);
    for (let k = 0; k < steps; k += 1) cols.push(a.map((v, c) => Math.round(v + ((b[c] - v) * k) / steps)));
  }
  cols.push(hex(stops[stops.length - 1]));
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const t = Math.min(1, Math.max(0, y / (h - 1) + bend * (x / (w - 1) - 0.5))) * (cols.length - 1);
      const lo = Math.floor(t);
      const c = cols[Math.min(cols.length - 1, lo + (t - lo > (BAYER[(y % 4) * 4 + (x % 4)] + 0.5) / 16 ? 1 : 0))];
      const p = (y * w + x) * 4;
      img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export const GAME_SKY = ["#ffe6d6", "#ffe9dd", "#fbe4ea", "#eee4f7", "#e3edfb"];

export function installPastelBackdrop() {
  try {
    const cv = document.createElement("canvas");
    cv.width = 320;
    cv.height = 180;
    ditherSky(cv.getContext("2d"), cv.width, cv.height, GAME_SKY, { bend: 0.35, steps: 3 });
    document.documentElement.style.setProperty("--pastel-sky", `url(${cv.toDataURL("image/png")})`);
  } catch {
    /* no canvas here: the plain peach in game.css stays */
  }
}
