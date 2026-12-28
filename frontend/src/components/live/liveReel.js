/* What to show and what to skip.
   Players always move at true speed. A "cut" leaves out quiet stretches and whistles between moments, the way an
   edited broadcast does. In the broadcast cut every shot is kept, whatever comes of it, so a cut cannot give away a goal.
   Key moments also keeps a quarter of the ordinary shots, so an ordinary shot there does not have to be a goal. */

export const WATCH_MODES = [
  ["cut", "Broadcast", "True speed. Every second of play is shown, only long whistles are shortened"],
  ["full", "Full game", "True speed. Everything is shown"],
  ["key", "Key moments", "True speed. Good chances, big hits, penalties and special teams"],
];
export const SPEEDS = [0.6, 1, 2, 4, 8];
export const speedName = (s) => (s < 1 ? "Slow" : `${s}x`);
/** Never skip less than this: a jump has to be worth the interruption. */
const MIN_SKIP = 6;
/** The setup is part of the moment. */
const LEAD = 6;

const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
const chip = (seq) => {
  const x = Math.sin(num(seq) * 91.7 + 13.1) * 43758.5453;
  return x - Math.floor(x);
};
const GOOD = new Set(["high_danger", "breakaway", "rebound"]);

/** The stretch of the game an event needs around it, or null when this mode leaves it out. */
export function windowFor(e, mode) {
  const p = num(e._p);
  switch (e.type) {
    case "goal":
    case "attempt": {
      // A goal is never left out; ordinary shots are kept now and then so they do not announce one.
      if (mode === "key" && !GOOD.has(e.chance) && !e.rebound && (!e.strength || e.strength === "EV") && chip(e.seq) > 0.25 && e.type !== "goal") return null;
      return [p - LEAD, p + (e.type === "goal" ? 9 : 2.5)];
    }
    case "penalty":
      return [p - 4, p + 6];
    case "shootout_attempt":
      return [p - 8, p + 4];
    case "hit":
      return e.meta?.big ? [p - 4, p + 2.5] : null;
    case "trick":
      return [p - 4, p + 3];
    case "rush": // made on this side from the skating: rushes that come to nothing are shown too
      return mode === "key" && chip(Math.round(p * 7)) < 0.15 ? [p - 4, p + 5] : null;
    case "period_start":
      return [p - 3, p + 10];
    case "period_end":
    case "final":
      return [p - (mode === "key" ? 5 : 12), p + 60];
    default:
      return null;
  }
}

/** Where the picture should jump from `head`. `horizon` is how far the game has been received.
    Returns null (keep playing) or { to, open }; open means nothing worth showing has turned up yet. */
export function nextJump(events, head, horizon, mode) {
  if (mode !== "key") return null; // live play is only ever left out when the user asked for the key moments
  let next = Infinity;
  for (const e of events) {
    const w = windowFor(e, mode);
    if (!w || w[1] < head) continue;
    if (w[0] <= head) return null;
    if (w[0] < next) next = w[0];
  }
  const known = horizon - LEAD - 1; // anything later could still be the start of a moment we have not received
  const to = Math.min(next, known);
  if (to - head < MIN_SKIP) return null;
  return { to, open: next > known };
}

const STOPPED = new Set(["stoppage", "fight", "offside", "icing", "penalty", "goal"]);
const indexAt = (frames, p) => {
  let lo = 0;
  let hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid]._p < p) lo = mid + 1;
    else hi = mid;
  }
  return lo;
};

/** During a whistle: when the teams line up for the faceoff, or null while that has not been received. */
export function trimStop(frames, head) {
  let i = indexAt(frames, head);
  if (i >= frames.length || !STOPPED.has(frames[i].ph)) return null;
  while (i < frames.length && STOPPED.has(frames[i].ph)) i += 1;
  return i < frames.length && frames[i].ph !== "intermission" ? frames[i]._p : null;
}

/** A jump never lands in the middle of an attack: back up to where the puck was in neutral ice, or to the faceoff. */
export function calmBefore(frames, to, most = 25) {
  let i = Math.min(frames.length - 1, indexAt(frames, to));
  while (i > 0 && frames[i].ph === "play" && frames[i].z !== "n" && to - frames[i]._p < most) i -= 1;
  return i >= 0 ? Math.min(to, frames[i]._p) : to;
}

/** Rushes seen in the skating: the puck carried over a blue line at speed. */
export function findRushes(frames, state) {
  const out = [];
  for (const f of frames) {
    const pk = f.pk;
    if (f.ph === "play" && Array.isArray(pk)) {
      if (state.z === "n" && (f.z === "a" || f.z === "h") && f.c && state.pk && f._p - state.p < 0.5) {
        const v = Math.abs(pk[0] - state.pk[0]) / Math.max(0.05, f._p - state.p);
        if (v > 20) out.push({ type: "rush", _p: f._p, seq: `r${f._p}` });
      }
      state.z = f.z;
      state.pk = pk;
      state.p = f._p;
    } else state.z = null;
  }
  return out;
}

/** Should the booth still say this line? Lateness is counted in game time, not on the wall clock. */
export function stillTrue(line, { head, speed, dead, onIce, names }) {
  const story = line.kind === "story";
  const big = num(line.priority) >= 3;
  if (story) return !(speed >= 4) && head - num(line._t) < 45;
  const late = head - num(line._t);
  if (speed >= 4 && num(line.priority) < 2) return false;
  if (late > (big ? 6 : 3)) return false;
  if (big || line.speaker === "color") return true;
  if (dead && late > 1.5) return false;
  // A call that names a man who has since left the ice is out of date.
  if (late > 1 && onIce && names) for (const [id, name] of names) if (name && line.text.includes(name) && !onIce.has(id)) return false;
  return true;
}
