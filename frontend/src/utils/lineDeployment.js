// A regulation planning scenario. Actual game-state time varies with penalties.
export const PLANNING_MINUTES = { EV: 50, PP: 5, PK: 5 };
export const DEFAULT_SHARES = { forwards: [33, 28, 22, 17], defense: [45, 33, 22] };
export const MIN_SHARE = 8;
export const MAX_SHARE = 60;

export function shownShare(line, index, group) {
  const n = line?.toi_share == null ? NaN : Number(line.toi_share);
  return Number.isFinite(n) ? (n > 0 && n <= 1 ? Math.round(n * 100) : n) : DEFAULT_SHARES[group]?.[index] ?? 10;
}

export function editShares(shares, index, value) {
  if (index < 0 || index >= shares.length || !Number.isFinite(value)) return shares;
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

export function validShares(shares) {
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
