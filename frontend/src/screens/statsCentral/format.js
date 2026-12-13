// Number helpers and formatters. Missing values render as "—", never 0.
import { formatAverageTOI, formatClockFromMinutes, getAverageTOIMinutes as deriveAverageTOIMinutes } from "../../utils/toiFormat";
import { competitionRanks, fmtSavePct as coreSavePct, seasonHasStarted, stableSort } from "../statsCore";

/* =========================================================
   SMALL SAFE HELPERS
========================================================= */

export function safe(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function safeInt(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.round(n);
}

export function safeString(value, fallback = "") {
  if (value === null || value === undefined) return fallback;
  return String(value);
}

export function cleanText(value, fallback = "—") {
  const s = safeString(value, "").trim();
  return s || fallback;
}

export function firstPresent(...values) {
  for (const value of values) {
    if (value !== null && value !== undefined && value !== "") {
      return value;
    }
  }
  return undefined;
}

export function pickStat(...values) {
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] === null || values[i] === undefined || values[i] === "") continue;
    const n = Number(values[i]);
    if (Number.isFinite(n)) return n;
  }
  return 0;
}

export function pickString(...values) {
  for (let i = 0; i < values.length; i += 1) {
    const raw = values[i];
    if (raw !== null && raw !== undefined && String(raw).trim()) {
      return String(raw);
    }
  }
  return "";
}

export function pct(a, b, fallback = 0) {
  const numerator = Number(a);
  const denominator = Number(b);
  if (!Number.isFinite(numerator)) return fallback;
  if (!Number.isFinite(denominator) || denominator <= 0) return fallback;
  return numerator / denominator;
}

export function normalizePct(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  if (Math.abs(n) > 1.5) return n / 100;
  return n;
}

export function normalizePdo(value, fallback = undefined) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  if (Math.abs(n) <= 10) return n * 100;
  return n;
}

export function fmtPdo(value) {
  const n = normalizePdo(value, null);
  if (n === null || n === undefined) return "—";
  return String(Math.round(n));
}

// Missing is "—", never 0. A rate with no denominator was not measured.
export function fmtPct(value, digits = 1) {
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  const n = normalizePct(value, 0);
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtOne(value) {
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(1);
}

export function fmtTwo(value) {
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(2);
}

export function fmtZero(value) {
  return String(safeInt(value, 0));
}

export function perGame(value, gp) {
  const games = safe(gp, 0);
  if (games <= 0) return 0;
  return safe(value, 0) / games;
}

export function per60(value, toiMinutes) {
  const minutes = safe(toiMinutes, 0);
  if (minutes <= 0) return 0;
  return (safe(value, 0) / minutes) * 60;
}

export function per82(value, gp) {
  const games = safe(gp, 0);
  if (games <= 0) return 0;
  return (safe(value, 0) / games) * 82;
}

export function formatSigned(value, digits = 0) {
  const n = safe(value, 0);
  const fixed = digits > 0 ? n.toFixed(digits) : String(Math.round(n));
  return n > 0 ? `+${fixed}` : fixed;
}

export function formatMoney(value) {
  const n = safe(value, 0);
  if (!n) return "—";
  return `$${n.toFixed(2)}M`;
}

export function normalizePosition(value) {
  const raw = safeString(value, "F").trim().toUpperCase();

  if (["GOALIE", "GOALTENDER", "NETMINDER"].includes(raw)) return "G";
  if (["DEFENSE", "DEFENCE", "DEFENSEMAN", "DEFENCEMAN"].includes(raw)) return "D";
  if (["CENTER", "CENTRE"].includes(raw)) return "C";
  if (["LEFT WING", "LEFTWING", "LWING"].includes(raw)) return "LW";
  if (["RIGHT WING", "RIGHTWING", "RWING"].includes(raw)) return "RW";

  return raw || "F";
}

export function getPositionFullName(position) {
  const pos = normalizePosition(position);

  if (pos === "G") return "Position: Goalie";
  if (pos === "D") return "Position: Defense";
  if (pos === "C") return "Position: Center";
  if (pos === "LW") return "Position: Left Wing";
  if (pos === "RW") return "Position: Right Wing";
  if (pos === "F") return "Position: Forward";

  return `Position: ${pos}`;
}

export function isGoalieRow(row) {
  return normalizePosition(firstPresent(row?.position, row?.pos)) === "G";
}

export function isDefenseRow(row) {
  return normalizePosition(firstPresent(row?.position, row?.pos)) === "D";
}

export function isForwardRow(row) {
  const pos = normalizePosition(firstPresent(row?.position, row?.pos));
  return ["C", "LW", "RW", "F"].includes(pos);
}

export function playerName(row) {
  return pickString(row?.name, row?.player_name, row?.full_name, "Unknown Player");
}

export function playerId(row, index = 0) {
  return pickString(
    row?.player_id,
    row?.id,
    row?.pid,
    `${playerName(row).replace(/\s+/g, "_").toLowerCase()}_${index}`
  );
}

export function teamIdFromInfo(teamInfo, fallback = "USR") {
  return pickString(
    teamInfo?.team_id,
    teamInfo?.id,
    teamInfo?.abbrev,
    teamInfo?.abbr,
    teamInfo?.code,
    teamInfo?.name,
    fallback
  );
}

export function teamNameFromInfo(teamInfo, fallback = "Franchise") {
  return pickString(
    teamInfo?.name,
    teamInfo?.team_name,
    teamInfo?.full_name,
    teamInfo?.abbrev,
    teamInfo?.id,
    fallback
  );
}

export function getAverageTOIMinutes(row) {
  return deriveAverageTOIMinutes(row);
}

export function formatSmallTOI(row) {
  return formatAverageTOI(row);
}

export function formatTOISplit(secondsValue, gpValue) {
  const seconds = safe(secondsValue, 0);
  const gp = Math.max(1, safe(gpValue, 0));

  if (seconds <= 0) return "—";

  const avgMinutes = seconds / 60 / gp;
  return formatClockFromMinutes(avgMinutes);
}

export function trendTone(value, goodThreshold = 0, badThreshold = 0) {
  const n = safe(value, 0);
  if (n > goodThreshold) return "good";
  if (n < badThreshold) return "bad";
  return "neutral";
}

export function hasRealNumber(value) {
  // Number(null) === 0, so null must be rejected explicitly or WAR/null stats
  // render as "0.00" instead of "—".
  if (value === null || value === undefined || value === "") return false;
  const n = Number(value);
  return Number.isFinite(n);
}

export function hasRealPct(value) {
  if (value === null || value === undefined || value === "") return false;
  const n = Number(value);
  return Number.isFinite(n);
}

export function fmtMaybePct(value, digits = 1) {
  if (!hasRealPct(value)) return "—";
  return fmtPct(value, digits);
}

export function fmtRelPct(value, gp) {
  if (Number(gp) < 20) return "—";
  if (!hasRealPct(value)) return "—";
  const n = normalizePct(value, 0) * 100;
  const sign = n > 0 ? "+" : "";
  return `${sign}${n.toFixed(1)}`;
}

export function fmtMaybeOne(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtOne(value);
}

export function fmtMaybeTwo(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtTwo(value);
}

export function fmtMaybeNumber(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtZero(value);
}

export function formatLeagueRank(rank, total = 32) {
  const n = safeInt(rank, 0);
  if (!n) return "League rank unavailable";
  return `League #${n} of ${total || 32}`;
}

function getTeamKey(team) {
  return String(
    firstPresent(
      team?.team_id,
      team?.id,
      team?.abbrev,
      team?.abbr,
      team?.name,
      ""
    )
  ).toLowerCase();
}

function rankTeamRows(teams, key, direction = "desc") {
  const rows = (teams || []).filter((team) => hasRealNumber(team?.[key]));
  if (!seasonHasStarted(teams)) return rows.map((team) => ({ ...team, [`${key}_league_rank`]: 0 }));
  const ranks = competitionRanks(rows, (team) => team?.[key], { direction, idFn: (team) => getTeamKey(team) });
  return stableSort(rows, (team) => team?.[key], { direction }).map((team) => ({
    ...team,
    [`${key}_league_rank`]: ranks.get(getTeamKey(team)) || 0,
  }));
}

function findTeamRank(teams, targetTeam, key, direction = "desc") {
  const ranked = rankTeamRows(teams, key, direction);
  const targetKey = getTeamKey(targetTeam);

  const found = ranked.find((team) => getTeamKey(team) === targetKey);

  if (!found) return 0;

  return safeInt(found?.[`${key}_league_rank`], 0);
}

export function deriveTeamAnalyticsFromPlayerLedger(team) {
  const t = team || {};
  const cf = Number(t.cf ?? t.corsi_for ?? 0);
  const ca = Number(t.ca ?? t.corsi_against ?? 0);
  const ff = Number(t.ff ?? t.fenwick_for ?? 0);
  const fa = Number(t.fa ?? t.fenwick_against ?? 0);
  const xgf = Number(t.xgf ?? t.expected_goals_for ?? 0);
  const xga = Number(t.xga ?? t.expected_goals_against ?? 0);
  const cfFromCounts = cf > 0 && ca > 0 ? cf / (cf + ca) : undefined;
  const ffFromCounts = ff > 0 && fa > 0 ? ff / (ff + fa) : undefined;
  const xgfFromCounts = xgf > 0 && xga > 0 ? xgf / (xgf + xga) : undefined;
  return {
    ...t,
    gf: t.gf ?? t.goals_for,
    goals_for: t.goals_for ?? t.gf,
    ga: t.ga ?? t.goals_against,
    goals_against: t.goals_against ?? t.ga,
    sf: t.sf ?? t.shots_for,
    shots_for: t.shots_for ?? t.sf,
    sa: t.sa ?? t.shots_against,
    shots_against: t.shots_against ?? t.sa,
    cf_pct: cfFromCounts ?? (hasRealPct(t.cf_pct) ? t.cf_pct : undefined),
    ff_pct: ffFromCounts ?? (hasRealPct(t.ff_pct) ? t.ff_pct : undefined),
    xgf_pct: xgfFromCounts ?? (hasRealPct(t.xgf_pct) ? t.xgf_pct : undefined),
    sh_pct: hasRealPct(t.sh_pct) ? t.sh_pct : undefined,
    sv_pct: hasRealPct(t.sv_pct) ? t.sv_pct : undefined,
    pdo: normalizePdo(t.pdo),
    analytics_missing: {
      pp_pct: !(hasRealPct(t.pp_pct) && t.pp_pct > 0),
      pk_pct: !(hasRealPct(t.pk_pct) && t.pk_pct > 0),
      cf_pct: !(cfFromCounts != null || hasRealPct(t.cf_pct)),
      xgf_pct: !(xgfFromCounts != null || hasRealPct(t.xgf_pct)),
      pdo: !hasRealNumber(normalizePdo(t.pdo)),
    },
  };
}

export function attachTeamLeagueRanks(team, teams) {
  const total = teams?.length || 32;

  return {
    ...team,
    league_rank:
      safeInt(team.league_rank, 0) ||
      findTeamRank(teams, team, "points", "desc"),

    gf_league_rank: findTeamRank(teams, team, "gf", "desc"),
    ga_league_rank: findTeamRank(teams, team, "ga", "asc"),
    goal_diff_league_rank: findTeamRank(teams, team, "goal_diff", "desc"),
    pp_pct_league_rank: findTeamRank(teams, team, "pp_pct", "desc"),
    pk_pct_league_rank: findTeamRank(teams, team, "pk_pct", "desc"),
    pdo_league_rank: findTeamRank(teams, team, "pdo", "desc"),
    cf_pct_league_rank: findTeamRank(teams, team, "cf_pct", "desc"),
    xgf_pct_league_rank: findTeamRank(teams, team, "xgf_pct", "desc"),
    total_league_teams: total,
  };
}

// The one row sorter: numbers numerically, text alphabetically, missing values
// last in either direction, original order kept for ties.
export function sortRows(rows, key, direction = "desc") {
  return stableSort(
    rows,
    (row) => {
      const v = row?.[key];
      if (v === null || v === undefined || v === "") return null;
      const n = Number(v);
      return Number.isFinite(n) ? n : String(v).toLowerCase();
    },
    { direction }
  );
}

export function topBy(rows, fn) {
  const arr = Array.isArray(rows) ? rows : [];
  if (!arr.length) return null;
  return [...arr].sort((a, b) => safe(fn(b), 0) - safe(fn(a), 0))[0] || null;
}

export function fmtSavePct(value) {
  return coreSavePct(value);
}

/* =========================================================
   PLAYOFF STATS
========================================================= */

export function fmtToiSec(sec) {
  const n = Math.max(0, Math.round(Number(sec) || 0));
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`;
}
