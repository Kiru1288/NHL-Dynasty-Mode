/* Instant replay: which stretch of the game can be looked at again, and the moments worth jumping to. */
export const TAPE_BACK = 90;   // seconds of play kept behind the live picture
export const TAPE_RATES = [[0.25, "¼x"], [0.5, "½x"], [1, "1x"]];
export const TAPE_CAMS = [["tv", "TV"], ["ice", "3D"], ["net", "Net"]];

const up = (v) => String(v || "").toUpperCase();
const last = (n) => String(n || "").trim().split(" ").slice(-1)[0];

/** What to call it on the button, or null when it is not worth one. */
export function momentOf(e, nameOf = () => "") {
  const by = (word, name) => ({ word, who: last(name) });
  if (e.type === "goal") return by("Goal", e.shooter_name);
  if (e.type === "attempt" && up(e.outcome) === "SAVED") return by("Save", e.goalie_name);
  if (e.type === "penalty") return by("Penalty", e.player_name || nameOf(e.meta?.player_id));
  if (e.type === "hit" && e.meta?.big) return by("Big hit", e.player_name || nameOf(e.meta?.hitter_id));
  if (e.type === "shootout_attempt") return by("Attempt", e.shooter_name);
  return null;
}

/** The tape as it stands: from the oldest picture still kept to the live one. Never past the live picture. */
export function openTape(frames, head, events = [], nameOf = undefined) {
  if (!frames.length) return null;
  const from = Math.max(frames[0]._p, head - TAPE_BACK);
  const to = Math.min(head, frames[frames.length - 1]._p);
  if (!(to - from > 1)) return null;
  const moments = events
    .filter((e) => Number.isFinite(e._p) && e._p >= from && e._p <= to)
    .map((e) => ({ at: e._p, key: e.seq ?? e._p, type: e.type, side: e.side, ...momentOf(e, nameOf) }))
    .filter((m) => m.word);
  // start on what just happened: a few seconds before the latest moment, or the last eight seconds
  const m = moments[moments.length - 1];
  const t = m && to - m.at < 25 ? m.at - 4 : to - 8;
  return { kind: "tape", from, to, t: Math.max(from, t), run: true, rate: 0.5, moments };
}

/** Move the tape on by `dt` real seconds. It stops at the live picture. */
export function runTape(R, dt) {
  if (!R.run) return R.t;
  R.t += dt * R.rate;
  if (R.t >= R.to) {
    R.t = R.to;
    R.run = false;
  }
  return R.t;
}

/** Behind the net the play is going to. It changes ends only when the puck is clearly in the other one. */
export function netCam(R, pk) {
  if (!R.end || Math.abs(pk[0]) > 12) R.end = pk[0] >= 0 ? 1 : -1;
  return { x: R.end * 78, y: pk[1] * 0.35, yaw: R.end > 0 ? 180 : 0, tilt: 26, zoom: 1.45 };
}
