// A regulation planning scenario. Actual game-state time varies with penalties.
export const PLANNING_MINUTES = { EV: 50, PP: 5, PK: 5 };
export const DEFAULT_SHARES = { forwards: [33, 28, 22, 17], defense: [45, 33, 22] };
export const MIN_SHARE = 8;
export const MAX_SHARE = 60;
// Real benches: a forward line plays roughly 12-40% of even-strength time and a pair 20-48%.
// Past that the players can't keep up (the sim tires them and they lose their edge), so the
// planner stops there instead of letting one line take 60% of the night.
export const SHARE_LIMITS = { forwards: [12, 40], defense: [20, 48] };
export const shareLimits = (group) => SHARE_LIMITS[group] || [MIN_SHARE, MAX_SHARE];

export function shownShare(line, index, group) {
  const n = line?.toi_share == null ? NaN : Number(line.toi_share);
  return Number.isFinite(n) ? (n > 0 && n <= 1 ? Math.round(n * 100) : n) : DEFAULT_SHARES[group]?.[index] ?? 10;
}

export function editShares(shares, index, value, group) {
  if (index < 0 || index >= shares.length || !Number.isFinite(value)) return shares;
  const [MIN_SHARE, MAX_SHARE] = shareLimits(group);
  const next = shares.map((share) => Math.min(MAX_SHARE, Math.max(MIN_SHARE, Math.round(share))));
  next[index] = Math.min(MAX_SHARE, Math.max(MIN_SHARE, Math.round(value)));
  let remaining = 100 - next.reduce((sum, share) => sum + share, 0);
  // Move minutes to or from the deepest unit first, then work up the bench.
  for (let i = next.length - 1; i >= 0 && remaining; i -= 1) {
    if (i === index) continue;
    const change = Math.max(MIN_SHARE - next[i], Math.min(MAX_SHARE - next[i], remaining));
    next[i] += change;
    remaining -= change;
  }
  return next;
}

export function validShares(shares, group) {
  const [MIN_SHARE, MAX_SHARE] = shareLimits(group);
  return shares.every((share) => Number.isInteger(share) && share >= MIN_SHARE && share <= MAX_SHARE)
    && shares.reduce((sum, share) => sum + share, 0) === 100;
}

export function projectWorkloads(even, specialTeams, playerMap) {
  const byPlayer = {};
  const add = (slots, state, minutes) => {
    for (const id of new Set(Object.values(slots || {}).map(String))) {
      if (!playerMap[id]?.availability?.placeable) continue;
      const row = byPlayer[id] ?? (byPlayer[id] = { EV: 0, PP: 0, PK: 0 });
      row[state] += minutes;
    }
  };
  for (const group of ["forwards", "defense"]) {
    even[group].forEach((line, i) => add(line.slots, "EV", PLANNING_MINUTES.EV * shownShare(line, i, group) / 100));
  }
  for (const [kind, state, defaultShare] of [["power_play", "PP", 0.65], ["penalty_kill", "PK", 0.6]]) {
    const { lines = [], strategy = {} } = specialTeams?.[kind] || {};
    const first = Number(strategy.unit1_share) || defaultShare;
    const third = state === "PK" && new Set(Object.values(lines[2]?.slots || {}).filter((id) => playerMap[id]?.availability?.placeable)).size >= 3;
    const second = (1 - first) * (third ? Number(strategy.unit2_share) || 0.65 : 1);
    const shares = [first, second, third ? 1 - first - second : 0];
    lines.forEach((line, i) => add(line.slots, state, PLANNING_MINUTES[state] * (shares[i] || 0)));
  }
  return byPlayer;
}

// One name per job and one chemistry scale on every Lines page.
// How much the coach changes your plan during a game: [saved value, name, what he does].
export const COACH_CONTROL = [
  ["off", "Follow my plan", "He uses your ice time exactly."],
  ["light", "Small tweaks", "He rests tired players and covers penalties."],
  ["full", "Full control", "He shortens the bench when trailing and rides a hot line."],
];
export const LINE_ROLES = [
  { id: "scoring", label: "Scoring", zone: "offensive", usage: "attack", hint: "Offensive-zone starts, plays to score" },
  { id: "twoway", label: "Two-way", zone: "defensive", usage: "attack", hint: "Starts in its own end, still pushes play" },
  { id: "checking", label: "Checking", zone: "defensive", usage: "checking", hint: "Shuts down the other team's best" },
  { id: "energy", label: "Energy", zone: "offensive", usage: "checking", hint: "Forechecks hard and wins pucks" },
];
export const PAIR_ROLES = [
  { id: "shutdown", label: "Shutdown", hint: "Faces their top line" },
  { id: "neutral", label: "Two-way", hint: "Regular minutes" },
  { id: "offensive", label: "Offensive", hint: "Pinches and joins the rush" },
  { id: "sheltered", label: "Sheltered", hint: "Easy minutes, kept away from top lines" },
];
export function lineRoleOf(line, index) {
  const zone = line?.zone || (index < 2 ? "offensive" : "defensive");
  const usage = line?.usage || (index < 2 ? "attack" : "checking");
  return LINE_ROLES.find((r) => r.zone === zone && r.usage === usage) || LINE_ROLES[0];
}
export function pairRoleOf(line, index) {
  const id = line?.pair_role || (index === 0 ? "shutdown" : index === 1 ? "neutral" : "sheltered");
  return PAIR_ROLES.find((r) => r.id === id) || PAIR_ROLES[1];
}
export function chemGrade(score) {
  const n = Number(score);
  if (!Number.isFinite(n) || n <= 0) return "—";
  if (n >= 88) return "A+";
  if (n >= 80) return "A";
  if (n >= 72) return "B";
  if (n >= 62) return "C";
  if (n >= 50) return "D";
  return "F";
}
export function gradeTone(g) {
  if (g === "A+" || g === "A") return "a";
  if (g === "B") return "b";
  if (g === "C") return "c";
  if (g === "—") return "none";
  return "f";
}
