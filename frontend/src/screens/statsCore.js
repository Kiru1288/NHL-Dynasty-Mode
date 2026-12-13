// Shared ranking, metric definitions, and formatting for Stats Central.
// Every table ranks and formats through here so ties, direction, and
// "unavailable" read the same on every tab.

export const UNAVAILABLE = "—";

export function isMeasured(value) {
  if (value === null || value === undefined || value === "") return false;
  return Number.isFinite(Number(value));
}

// Metrics that describe opportunity or sample size, not performance.
// They sort, but they never get a "rank".
export const UNRANKED_METRICS = new Set([
  "gp", "games_played", "gs", "ppo", "opp_ppo", "times_shorthanded", "toi", "toi_total",
  "shots_against_total", "age",
]);

// Lower is better for these.
export const ASCENDING_METRICS = new Set([
  "ga", "goals_against", "gaa", "ga_pg", "sa_pg", "shots_against", "sa", "xga", "xga_pg",
  "ppga", "pp_ga", "ca", "fa", "hd_sa", "hd_ga", "pim", "pim_pg", "giveaways",
  "l", "losses", "otl", "rw_losses",
]);

export function metricDirection(metric) {
  return ASCENDING_METRICS.has(String(metric || "").toLowerCase()) ? "asc" : "desc";
}

/**
 * Standard competition ranking ("1224"): tied values share a rank and the
 * next distinct value skips ahead. Rows without a measured value get rank 0.
 * Returns a Map keyed by idFn(row).
 */
export function competitionRanks(rows, valueFn, { direction = "desc", idFn } = {}) {
  const getId = idFn || ((row, index) => String(row?.player_id ?? row?.id ?? row?.team_id ?? index));
  const measured = [];
  (rows || []).forEach((row, index) => {
    const raw = valueFn(row);
    if (isMeasured(raw)) measured.push({ id: getId(row, index), value: Number(raw) });
  });
  measured.sort((a, b) => (direction === "asc" ? a.value - b.value : b.value - a.value));
  const map = new Map();
  let lastValue = null;
  let lastRank = 0;
  measured.forEach((entry, index) => {
    if (lastValue === null || Math.abs(entry.value - lastValue) > 1e-9) {
      lastRank = index + 1;
      lastValue = entry.value;
    }
    map.set(entry.id, lastRank);
  });
  map.tiedCounts = new Map();
  map.forEach((rank) => map.tiedCounts.set(rank, (map.tiedCounts.get(rank) || 0) + 1));
  return map;
}

export function rankLabel(rank, map) {
  if (!rank) return UNAVAILABLE;
  const tied = map?.tiedCounts?.get(rank) > 1;
  return tied ? `T-${rank}` : String(rank);
}

/**
 * Stable sort: measured values first in the requested direction, ties broken
 * by the provided tiebreakers, then by original order. Unmeasured rows sink.
 */
export function stableSort(rows, valueFn, { direction = "desc", tiebreakers = [] } = {}) {
  const decorated = (rows || []).map((row, index) => ({ row, index, value: valueFn(row) }));
  const sign = direction === "asc" ? 1 : -1;
  const missing = (v) => v === null || v === undefined || v === "";
  decorated.sort((a, b) => {
    const ax = missing(a.value);
    const bx = missing(b.value);
    if (ax !== bx) return ax ? 1 : -1;
    const am = isMeasured(a.value);
    const bm = isMeasured(b.value);
    if (am && bm) {
      const diff = (Number(a.value) - Number(b.value)) * sign;
      if (diff !== 0) return diff;
    } else if (am !== bm) {
      return am ? -1 : 1;
    } else if (typeof a.value === "string" || typeof b.value === "string") {
      const cmp = String(a.value ?? "").localeCompare(String(b.value ?? "")) * sign;
      if (cmp !== 0) return cmp;
    }
    for (const breaker of tiebreakers) {
      const result = breaker(a.row, b.row);
      if (result) return result;
    }
    return a.index - b.index;
  });
  return decorated.map((entry) => entry.row);
}

export function rate(numerator, denominator) {
  const n = Number(numerator);
  const d = Number(denominator);
  if (!Number.isFinite(n) || !Number.isFinite(d) || d <= 0) return null;
  return n / d;
}

export function per60(value, minutes) {
  const r = rate(value, minutes);
  return r === null ? null : r * 60;
}

export function fmtInt(value) {
  return isMeasured(value) ? String(Math.round(Number(value))) : UNAVAILABLE;
}

export function fmtFixed(value, digits = 2) {
  return isMeasured(value) ? Number(value).toFixed(digits) : UNAVAILABLE;
}

// One save-percentage format everywhere: ".915".
export function fmtSavePct(value) {
  if (!isMeasured(value)) return UNAVAILABLE;
  let v = Number(value);
  if (v > 1.5) v /= 100;
  if (v <= 0) return UNAVAILABLE;
  return v.toFixed(3).replace(/^0/, "");
}

// Points percentage reads like the NHL standings: ".625".
export function fmtPointsPct(value) {
  if (!isMeasured(value)) return UNAVAILABLE;
  let v = Number(value);
  if (v > 1.5) v /= 100;
  return v.toFixed(3).replace(/^0/, "");
}

// Rates like PP% and SH% read as one-decimal percentages.
export function fmtPercent(value, digits = 1) {
  if (!isMeasured(value)) return UNAVAILABLE;
  let v = Number(value);
  if (Math.abs(v) <= 1.5) v *= 100;
  return `${v.toFixed(digits)}%`;
}

export function fmtToi(minutes) {
  if (!isMeasured(minutes) || Number(minutes) <= 0) return UNAVAILABLE;
  const total = Math.round(Number(minutes) * 60);
  const mm = Math.floor(total / 60);
  const ss = total % 60;
  return `${mm}:${String(ss).padStart(2, "0")}`;
}

export function fmtSigned(value, digits = 0) {
  if (!isMeasured(value)) return UNAVAILABLE;
  const n = Number(value);
  const text = digits ? n.toFixed(digits) : String(Math.round(n));
  return n > 0 ? `+${text}` : text;
}

export function fmtOvr(value) {
  return fmtInt(value);
}

export const METRICS = {
  gp: { label: "GP", name: "Games played", format: fmtInt, unranked: true },
  g: { label: "G", name: "Goals", format: fmtInt },
  a: { label: "A", name: "Assists", format: fmtInt },
  pts: { label: "PTS", name: "Points", format: fmtInt },
  p_gp: { label: "P/GP", name: "Points per game", format: (v) => fmtFixed(v, 2) },
  g_gp: { label: "G/GP", name: "Goals per game", format: (v) => fmtFixed(v, 2) },
  a_gp: { label: "A/GP", name: "Assists per game", format: (v) => fmtFixed(v, 2) },
  p60: { label: "P/60", name: "Points per 60 minutes", format: (v) => fmtFixed(v, 2), minToi: 60 },
  g60: { label: "G/60", name: "Goals per 60 minutes", format: (v) => fmtFixed(v, 2), minToi: 60 },
  a60: { label: "A/60", name: "Assists per 60 minutes", format: (v) => fmtFixed(v, 2), minToi: 60 },
  sv_pct: { label: "SV%", name: "Save percentage", format: fmtSavePct, minGp: 5 },
  gaa: { label: "GAA", name: "Goals-against average", format: (v) => fmtFixed(v, 2), minGp: 5, direction: "asc" },
  gsax: { label: "GSAx", name: "Goals saved above expected", format: (v) => fmtFixed(v, 1) },
  pp_pct: { label: "PP%", name: "Power-play conversion", format: (v) => fmtPercent(v, 1) },
  pk_pct: { label: "PK%", name: "Penalty-kill percentage", format: (v) => fmtPercent(v, 1) },
  points_pct: { label: "P%", name: "Points percentage", format: fmtPointsPct },
  xgf: { label: "xGF", name: "Expected goals for", format: (v) => fmtFixed(v, 1) },
  xga: { label: "xGA", name: "Expected goals against", format: (v) => fmtFixed(v, 1), direction: "asc" },
  toi: { label: "TOI/GP", name: "Average time on ice", format: fmtToi, unranked: true },
};

export function metricInfo(key) {
  return METRICS[key] || { label: key, name: key, format: (v) => fmtFixed(v, 2) };
}

export function leaderboardRows(rows, metric, { minGp = 0, gpKey = "gp" } = {}) {
  const info = metricInfo(metric);
  const direction = info.direction || metricDirection(metric);
  const gate = Math.max(minGp, info.minGp || 0);
  const eligible = (rows || []).filter(
    (row) => isMeasured(row?.[metric]) && (!gate || Number(row?.[gpKey] || 0) >= gate)
  );
  const ranks = competitionRanks(eligible, (row) => row?.[metric], { direction });
  const sorted = stableSort(eligible, (row) => row?.[metric], {
    direction,
    tiebreakers: [
      (a, b) => Number(a?.[gpKey] || 0) - Number(b?.[gpKey] || 0),
      (a, b) => String(a?.name || "").localeCompare(String(b?.name || "")),
    ],
  });
  return sorted.map((row, index) => {
    const id = String(row?.player_id ?? row?.id ?? row?.team_id ?? index);
    const rank = ranks.get(id) || 0;
    return { ...row, _rank: rank, _rankLabel: rankLabel(rank, ranks) };
  });
}

/**
 * Category leader among players who have played. Returns every player sharing
 * the best value, or null when nobody has a real (non-zero) result yet.
 */
export function categoryLeader(rows, valueFn, { minGp = 0, gpKey = "gp", direction = "desc", allowNonPositive = false } = {}) {
  const pool = (rows || []).filter((row) => {
    const gp = Number(row?.[gpKey] || 0);
    return gp > 0 && gp >= minGp && isMeasured(valueFn(row));
  });
  if (!pool.length) return null;
  const values = pool.map((row) => Number(valueFn(row)));
  const best = direction === "asc" ? Math.min(...values) : Math.max(...values);
  if (!allowNonPositive && direction !== "asc" && best <= 0) return null;
  const players = pool.filter((row) => Math.abs(Number(valueFn(row)) - best) < 1e-9);
  return { value: best, players };
}

/** True once any club has a completed regular-season game. */
export function seasonHasStarted(teams) {
  return (teams || []).some((team) => Number(team?.gp ?? team?.games_played ?? 0) > 0);
}
