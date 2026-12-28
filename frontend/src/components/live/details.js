/** The small things around the play: what lands on the ice, what the seats do, and which man may act one out. */
const K = "#15112b";
// each one a few blocks: [x, y, w, h, colour], in units of about a third of a foot
const PROPS = {
  stick: [[-9, 0, 9, 1, "#7a4c22"], [1, 2, 7, 1, "#7a4c22"], [7, 1, 3, 2, K]],
  helmet: [[-2, -2, 5, 4, K], [-1, -1, 3, 2, "#c9d3e6"]],
  mask: [[-2, -2, 5, 5, "#f7f7f2"], [-1, 0, 3, 1, K]],
  glove: [[-2, -1, 4, 3, K], [-1, 0, 2, 1, "#c4211b"]],
  elbow: [[-3, 0, 3, 2, "#e9e4d4"], [1, -1, 3, 3, K], [5, 1, 2, 1, "#c4211b"]],
  mouthguard: [[-1, 0, 3, 1, "#8fe0ff"], [-1, 1, 1, 1, "#8fe0ff"], [1, 1, 1, 1, "#8fe0ff"]],
  bottle: [[-1, -2, 2, 4, "#5bd16b"], [-1, -3, 2, 1, "#f7f7f2"], [2, 1, 3, 1, "#8fc7ff"]],
  puck: [[-1, 0, 2, 1, K], [2, 1, 1, 1, K]],
  blade: [[-4, 0, 8, 1, "#8d9abb"]],
  tape: [[-3, 0, 6, 1, "#f7f7f2"], [2, 1, 2, 1, "#f7f7f2"]],
  snow: [[-6, 0, 12, 1, "#ffffff"], [-4, -1, 7, 1, "#dcecf8"]],
  jersey: [[-3, -2, 7, 5, "#c4211b"], [-4, -2, 1, 3, "#c4211b"], [4, -2, 1, 3, "#c4211b"], [-1, 0, 3, 2, "#f7f7f2"]],
  rat: [[-3, 0, 5, 2, "#8a8f98"], [2, 0, 1, 1, "#8a8f98"], [-6, 1, 3, 1, "#e08aa0"]],
  octopus: [[-2, -2, 5, 4, "#a4477a"], [-4, 2, 2, 1, "#a4477a"], [-1, 2, 1, 2, "#a4477a"], [1, 2, 1, 2, "#a4477a"], [4, 2, 2, 1, "#a4477a"]],
};
Object.assign(PROPS, {
  duck: [[-2, 0, 5, 2, "#ffd21f"], [1, -2, 2, 2, "#ffd21f"], [3, -1, 1, 1, "#e8742a"], [2, -2, 1, 1, K]],
  bear: [[-2, -1, 4, 4, "#8a5a2b"], [-2, -3, 1, 1, "#8a5a2b"], [1, -3, 1, 1, "#8a5a2b"], [-1, -2, 2, 1, "#8a5a2b"], [-1, 0, 2, 2, "#d9b48a"]],
  fish: [[-3, 0, 6, 2, "#6f8296"], [-5, -1, 2, 4, "#6f8296"], [2, 0, 1, 1, "#ffffff"]],
  plane: [[-3, 0, 6, 1, "#ffffff"], [-2, 1, 3, 1, "#c9d3e6"], [-3, -1, 2, 1, "#ffffff"]],
});
const HATS = ["#c4211b", "#2654be", "#15112b", "#ffcf1f", "#f7f7f2", "#2f8f4e"];
const hat = (i) => [[-2, -1, 4, 2, HATS[i % 6]], [1, 1, 3, 1, HATS[i % 6]]];

/** What falls and where, in feet. */
export function drop(kind, x, y) {
  const r = () => Math.random() - 0.5;
  if (kind === "hats") return Array.from({ length: 34 }, (_, i) => ({ art: hat(i), x: x + r() * 70, y: r() * 66, wait: Math.random() * 2600, life: 16000 }));
  if (kind.startsWith("many-")) return Array.from({ length: 30 }, () => ({ art: PROPS[kind.slice(5)] || PROPS.puck, x: r() * 184, y: r() * 68, wait: 300 + Math.random() * 1800, life: 11000 }));
  const far = kind === "octopus" || kind === "rat";
  return [{ art: PROPS[kind] || PROPS.puck, x: far ? r() * 20 : x + 3 + r() * 5, y: far ? r() * 12 : y + 2 + r() * 4, wait: far ? 300 : 0, life: 8000 }];
}

/** He may only act when he is skating free: never the puck carrier, never in the middle of a play of his own. */
const IDLE = new Set([0, 1, 2, 3]);
const IDLE_G = new Set([20, 156, 157, 158, 162]);
export const mayAct = (pose, act) => (act >= 150 ? IDLE_G : IDLE).has(pose);

/** What one seat does. `up` = on his feet, `mark` = something held up: [colour, width, height] of his own size. */
export function seat(fx, f, now) {
  const age = now - fx.t;
  if (age > 5200) return null;
  if (fx.kind === "hush") return { up: false };
  if (fx.kind === "wave") return { up: Math.abs(f.x - (-110 + (age / 5200) * 220)) < 13 };
  if (fx.kind === "lights") return f.h > 0.35 ? { mark: [Math.sin(now / 260 + f.h * 40) > -0.4 ? "#ffffff" : "#ffe9a8", 0.28, 0.2] } : null;
  if (fx.kind === "towels") return f.h > 0.3 ? { up: true, mark: ["#ffffff", 0.75, 0.32, Math.sin(now / 90 + f.h * 20) * 0.35] } : null;
  if (fx.kind === "signs") return f.h > 0.9 ? { up: true, mark: [f.h > 0.95 ? "#fff8e7" : "#ffcf1f", 1.7, 0.85] } : null;
  return null;
}
