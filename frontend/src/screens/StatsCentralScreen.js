import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { getAhlLedger, getEchlLedger, getEuropeLedger, getInternationalHub, getPlayoffStats, getProspectLedger, getStatsCentral, getSummerTourneys, peekStatsCentral } from "../services/franchiseService";
import InternationalTournamentMenu from "../events/internationalTournament/InternationalTournamentMenu";
import { flagApiUrl } from "../utils/countryFlags";
import { formatFranchiseApiError, isExpiredFranchiseSessionError } from "../services/api";
import { useGameUI, useFranchiseState } from "../game/GameUIContext";
import { AnyPlayerDossier, UniversalPlayerSearch } from "./RosterScreen";
import { SCREENS, teamNameToNhlAbbr } from "../game/constants";
import {
  getBaseOverall,
  getOverallDrop,
  getOverallModifierBadge,
  getOverallTooltip,
  getUniversalOverall,
} from "../utils/playerOverall";

import {
  attachLogosToTeamRows,
  attachTeamLogosToRows,
  getPlayerTeamLogoSrc,
  getTeamLogoSrc,
} from "../utils/teamLogos";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { TeamIdentityTag } from "../components/teamIdentity/TeamIdentity";
import {
  mergePlayerHeadshotIdentity,
  pickHeadshotIdentityFields,
} from "../utils/playerHeadshots";
import { getAverageTOIMinutes as deriveAverageTOIMinutes, formatAverageTOI, formatClockFromMinutes } from "../utils/toiFormat";

/*
===========================================================
STATS CENTRAL — NHL FRANCHISE MODE
===========================================================

FULL FRONTEND DISPLAY FOR THE NEW BACKEND ANALYTICS PIPELINE

Backend changes this file expects:
- engine.py is now the real game-ledger source of truth.
- franchise_sim.py sends the franchise state payload.
- player_analytics.py enriches real ledger stats.
- goals, assists, points, goalie stats, xG, Corsi, Fenwick,
  PDO, GSAx, player impact, award watch, and team analytics
  should now be read from backend rows when available.

Frontend rules:
- DO NOT invent core counting stats.
- DO NOT scale goals, assists, points, PIM, goalie wins, losses, saves.
- DO NOT fake analytics when backend provides the real values.
- DO gracefully fallback when a field is missing.
- DO keep the UI stable even if the backend payload shape changes slightly.

Visual rules:
- Background colour system matches RosterScreen.js:
  deep navy, dark panels, cyan accents, gold accents.
- Menu/tab icons are smaller and less noisy.
- Buttons are not copied directly from RosterScreen.js.
- Stats Central gets its own executive dashboard feel.

===========================================================
*/


/* =========================================================
   SMALL SAFE HELPERS
========================================================= */

function safe(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function safeInt(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.round(n);
}

function safeString(value, fallback = "") {
  if (value === null || value === undefined) return fallback;
  return String(value);
}

function cleanText(value, fallback = "—") {
  const s = safeString(value, "").trim();
  return s || fallback;
}


function firstPresent(...values) {
  for (const value of values) {
    if (value !== null && value !== undefined && value !== "") {
      return value;
    }
  }
  return undefined;
}

function pickStat(...values) {
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] === null || values[i] === undefined || values[i] === "") continue;
    const n = Number(values[i]);
    if (Number.isFinite(n)) return n;
  }
  return 0;
}

function pickString(...values) {
  for (let i = 0; i < values.length; i += 1) {
    const raw = values[i];
    if (raw !== null && raw !== undefined && String(raw).trim()) {
      return String(raw);
    }
  }
  return "";
}

function pct(a, b, fallback = 0) {
  const numerator = Number(a);
  const denominator = Number(b);
  if (!Number.isFinite(numerator)) return fallback;
  if (!Number.isFinite(denominator) || denominator <= 0) return fallback;
  return numerator / denominator;
}


function normalizePct(value, fallback = 0) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  if (Math.abs(n) > 1.5) return n / 100;
  return n;
}

function normalizePdo(value, fallback = undefined) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  if (Math.abs(n) <= 10) return n * 100;
  return n;
}

function fmtPdo(value) {
  const n = normalizePdo(value, null);
  if (n === null || n === undefined) return "—";
  return String(Math.round(n));
}

function fmtPct(value, digits = 1) {
  const n = normalizePct(value, 0);
  return `${(n * 100).toFixed(digits)}%`;
}


function fmtOne(value) {
  return safe(value, 0).toFixed(1);
}

function fmtTwo(value) {
  return safe(value, 0).toFixed(2);
}

function fmtZero(value) {
  return String(safeInt(value, 0));
}

function perGame(value, gp) {
  const games = safe(gp, 0);
  if (games <= 0) return 0;
  return safe(value, 0) / games;
}

function per60(value, toiMinutes) {
  const minutes = safe(toiMinutes, 0);
  if (minutes <= 0) return 0;
  return (safe(value, 0) / minutes) * 60;
}

function per82(value, gp) {
  const games = safe(gp, 0);
  if (games <= 0) return 0;
  return (safe(value, 0) / games) * 82;
}


function formatSigned(value, digits = 0) {
  const n = safe(value, 0);
  const fixed = digits > 0 ? n.toFixed(digits) : String(Math.round(n));
  return n > 0 ? `+${fixed}` : fixed;
}

function formatMoney(value) {
  const n = safe(value, 0);
  if (!n) return "—";
  return `$${n.toFixed(2)}M`;
}

function normalizePosition(value) {
  const raw = safeString(value, "F").trim().toUpperCase();

  if (["GOALIE", "GOALTENDER", "NETMINDER"].includes(raw)) return "G";
  if (["DEFENSE", "DEFENCE", "DEFENSEMAN", "DEFENCEMAN"].includes(raw)) return "D";
  if (["CENTER", "CENTRE"].includes(raw)) return "C";
  if (["LEFT WING", "LEFTWING", "LWING"].includes(raw)) return "LW";
  if (["RIGHT WING", "RIGHTWING", "RWING"].includes(raw)) return "RW";

  return raw || "F";
}

function getPositionFullName(position) {
  const pos = normalizePosition(position);

  if (pos === "G") return "Position: Goalie";
  if (pos === "D") return "Position: Defense";
  if (pos === "C") return "Position: Center";
  if (pos === "LW") return "Position: Left Wing";
  if (pos === "RW") return "Position: Right Wing";
  if (pos === "F") return "Position: Forward";

  return `Position: ${pos}`;
}

function isGoalieRow(row) {
  return normalizePosition(firstPresent(row?.position, row?.pos)) === "G";
}

function isDefenseRow(row) {
  return normalizePosition(firstPresent(row?.position, row?.pos)) === "D";
}

function isForwardRow(row) {
  const pos = normalizePosition(firstPresent(row?.position, row?.pos));
  return ["C", "LW", "RW", "F"].includes(pos);
}

function playerName(row) {
  return pickString(row?.name, row?.player_name, row?.full_name, "Unknown Player");
}

function playerId(row, index = 0) {
  return pickString(
    row?.player_id,
    row?.id,
    row?.pid,
    `${playerName(row).replace(/\s+/g, "_").toLowerCase()}_${index}`
  );
}

function teamIdFromInfo(teamInfo, fallback = "USR") {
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

function teamNameFromInfo(teamInfo, fallback = "Franchise") {
  return pickString(
    teamInfo?.name,
    teamInfo?.team_name,
    teamInfo?.full_name,
    teamInfo?.abbrev,
    teamInfo?.id,
    fallback
  );
}



function getAverageTOIMinutes(row) {
  return deriveAverageTOIMinutes(row);
}


function formatSmallTOI(row) {
  return formatAverageTOI(row);
}

function formatTOISplit(secondsValue, gpValue) {
  const seconds = safe(secondsValue, 0);
  const gp = Math.max(1, safe(gpValue, 0));

  if (seconds <= 0) return "—";

  const avgMinutes = seconds / 60 / gp;
  return formatClockFromMinutes(avgMinutes);
}


function trendTone(value, goodThreshold = 0, badThreshold = 0) {
  const n = safe(value, 0);
  if (n > goodThreshold) return "good";
  if (n < badThreshold) return "bad";
  return "neutral";
}

function rankRows(rows, key, direction = "desc") {
  return [...(rows || [])]
    .sort((a, b) => {
      const av = safe(a?.[key], 0);
      const bv = safe(b?.[key], 0);
      return direction === "asc" ? av - bv : bv - av;
    })
    .map((row, index) => ({
      ...row,
      _rank: index + 1,
    }));
}

function rowsByBackendRank(rows, rankKey, limit = 12) {
  return [...(rows || [])]
    .filter((row) => safeInt(row?.[rankKey], 0) > 0)
    .sort((a, b) => safeInt(a?.[rankKey], 9999) - safeInt(b?.[rankKey], 9999))
    .slice(0, limit)
    .map((row) => ({
      ...row,
      _rank: safeInt(row?.[rankKey], 0),
    }));
}

function hasRealNumber(value) {
  // Number(null) === 0, so null must be rejected explicitly or WAR/null stats
  // render as "0.00" instead of "—".
  if (value === null || value === undefined || value === "") return false;
  const n = Number(value);
  return Number.isFinite(n);
}

function hasRealPct(value) {
  if (value === null || value === undefined || value === "") return false;
  const n = Number(value);
  return Number.isFinite(n);
}

function fmtMaybePct(value, digits = 1) {
  if (!hasRealPct(value)) return "—";
  return fmtPct(value, digits);
}

function fmtRelPct(value, gp) {
  if (Number(gp) < 20) return "—";
  if (!hasRealPct(value)) return "—";
  const n = normalizePct(value, 0) * 100;
  const sign = n > 0 ? "+" : "";
  return `${sign}${n.toFixed(1)}`;
}


function fmtMaybeOne(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtOne(value);
}

function fmtMaybeTwo(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtTwo(value);
}

function fmtMaybeNumber(value) {
  if (!hasRealNumber(value)) return "—";
  return fmtZero(value);
}

function formatLeagueRank(rank, total = 32) {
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
  const rows = [...(teams || [])].filter((team) => hasRealNumber(team?.[key]));

  rows.sort((a, b) => {
    const av = safe(a?.[key], 0);
    const bv = safe(b?.[key], 0);
    return direction === "asc" ? av - bv : bv - av;
  });

  return rows.map((team, index) => ({
    ...team,
    [`${key}_league_rank`]: index + 1,
  }));
}

function findTeamRank(teams, targetTeam, key, direction = "desc") {
  const ranked = rankTeamRows(teams, key, direction);
  const targetKey = getTeamKey(targetTeam);

  const found = ranked.find((team) => getTeamKey(team) === targetKey);

  if (!found) return 0;

  return safeInt(found?.[`${key}_league_rank`], 0);
}

function deriveTeamAnalyticsFromPlayerLedger(team) {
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

function attachTeamLeagueRanks(team, teams) {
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
function sortRows(rows, key, direction = "desc") {
  const dir = direction === "asc" ? 1 : -1;

  return [...(rows || [])].sort((a, b) => {
    const av = a?.[key];
    const bv = b?.[key];

    const an = Number(av);
    const bn = Number(bv);

    const aIsNumber = Number.isFinite(an);
    const bIsNumber = Number.isFinite(bn);

    if (aIsNumber && bIsNumber) {
      return (an - bn) * dir;
    }

    const as = safeString(av, "").toLowerCase();
    const bs = safeString(bv, "").toLowerCase();

    if (as < bs) return -1 * dir;
    if (as > bs) return 1 * dir;
    return 0;
  });
}

function topBy(rows, fn) {
  const arr = Array.isArray(rows) ? rows : [];
  if (!arr.length) return null;
  return [...arr].sort((a, b) => safe(fn(b), 0) - safe(fn(a), 0))[0] || null;
}



/* =========================================================
   PAYLOAD SHAPE HELPERS
========================================================= */

function getStatsPayload(franchiseState) {
  const state = franchiseState || {};

  const statsCentral = state.stats_central || {};
  const analytics = state.analytics || {};
  const playerAnalytics = state.player_analytics || {};
  const fullAnalytics = state.full_analytics || {};
  const teamAnalytics = state.team_analytics || {};

  return {
    ...analytics,
    ...playerAnalytics,
    ...fullAnalytics,
    ...teamAnalytics,
    ...statsCentral,
  };
}

function collectRows(...groups) {
  const out = [];

  for (const group of groups) {
    if (Array.isArray(group)) {
      for (const row of group) {
        if (row && typeof row === "object") out.push(row);
      }
    }
  }

  return out;
}

function uniqueById(rows, fallbackPrefix = "row") {
  const seen = new Set();
  const out = [];

  (rows || []).forEach((row, index) => {
    const id = pickString(
      row?.player_id,
      row?.id,
      row?.pid,
      row?.team_id,
      row?.abbrev,
      `${fallbackPrefix}_${index}`
    );

    if (seen.has(id)) return;
    seen.add(id);
    out.push(row);
  });

  return out;
}

function normalizeGameRow(game, index = 0) {
  const homeId = pickString(game?.home_id, game?.home_team_id, game?.home, game?.home_team, "HOME");
  const awayId = pickString(game?.away_id, game?.away_team_id, game?.away, game?.away_team, "AWAY");

  return {
    ...game,
    game_id: pickString(game?.game_id, game?.id, `${game?.day || "d"}_${homeId}_${awayId}_${index}`),
    day: safeInt(firstPresent(game?.day, game?.calendar_day, game?.date), 0),
    calendar_iso: pickString(game?.calendar_iso, game?.iso, game?.date_iso, ""),
    home_id: homeId,
    away_id: awayId,
    home_name: pickString(game?.home_name, game?.home_team_name, game?.home_team, homeId),
    away_name: pickString(game?.away_name, game?.away_team_name, game?.away_team, awayId),
    home_goals: safeInt(game?.home_goals, 0),
    away_goals: safeInt(game?.away_goals, 0),
    home_shots: safeInt(game?.home_shots, 0),
    away_shots: safeInt(game?.away_shots, 0),
    home_xg: safe(game?.home_xg, 0),
    away_xg: safe(game?.away_xg, 0),
    overtime: Boolean(game?.overtime),
    shootout: Boolean(game?.shootout),
  };
}


/* =========================================================
   SKATER NORMALIZATION
========================================================= */

function normalizeSkater(row, index, teamId) {
  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);

  const g = safeInt(firstPresent(row?.g, row?.goals), 0);
  const a = safeInt(firstPresent(row?.a, row?.assists), 0);

  /*
    The backend analytics file is supposed to make:
    points = goals + assists.

    The frontend still calculates g + a as a safety fallback,
    but does not create random/scaled scoring.
  */
  const ptsBackend = firstPresent(row?.pts, row?.points);
  const pts = ptsBackend !== undefined ? safeInt(ptsBackend, g + a) : g + a;

  const sog = safeInt(firstPresent(row?.sog, row?.shots, row?.shots_on_goal), 0);
  const missedShots = safeInt(firstPresent(row?.missed_shots, row?.miss), 0);
  const blockedAttemptsFor = safeInt(
    firstPresent(row?.blocked_attempts_for, row?.blocked_shot_attempts_for, row?.bsf),
    0
  );

  const totalShotAttempts = safeInt(
    firstPresent(row?.total_shot_attempts, row?.total_shots, row?.shot_attempts),
    sog + missedShots + blockedAttemptsFor
  );

  const pim = safeInt(firstPresent(row?.pim, row?.pims, row?.penalty_minutes), 0);
  const hit = safeInt(firstPresent(row?.hit, row?.hits), 0);
  const blk = safeInt(firstPresent(row?.blk, row?.blocks, row?.blocked_shots), 0);

  const takeaways = safeInt(firstPresent(row?.tak, row?.takeaways, row?.tk), 0);
  const giveaways = safeInt(firstPresent(row?.giv, row?.giveaways, row?.gv), 0);

  const ppg = safeInt(firstPresent(row?.ppg, row?.power_play_goals), 0);
  const ppa = safeInt(firstPresent(row?.ppa, row?.power_play_assists), 0);
  const shg = safeInt(firstPresent(row?.shg, row?.short_handed_goals), 0);
  const sha = safeInt(firstPresent(row?.sha, row?.short_handed_assists), 0);

  const gwg = safeInt(firstPresent(row?.gwg, row?.game_winning_goals), 0);
  const otg = safeInt(firstPresent(row?.otg, row?.overtime_goals), 0);

  const fow = safeInt(firstPresent(row?.fow, row?.faceoff_wins), 0);
  const fol = safeInt(firstPresent(row?.fol, row?.faceoff_losses), 0);

  const toiSec = pickStat(row?.toi_sec, row?.time_on_ice_sec, 0);
  const toiMinFromSec = toiSec > 0 ? toiSec / 60 : 0;
  const toiMin = pickStat(row?.toi, row?.toi_min, row?.time_on_ice, toiMinFromSec, 0);

  const evToiSec = pickStat(row?.ev_toi_sec, row?.even_strength_toi_sec, 0);
  const ppToiSec = pickStat(row?.pp_toi_sec, row?.power_play_toi_sec, 0);
  const pkToiSec = pickStat(row?.pk_toi_sec, row?.penalty_kill_toi_sec, 0);

  const cf = pickStat(row?.cf, row?.corsi_for, row?.shot_attempts_for, 0);
  const ca = pickStat(row?.ca, row?.corsi_against, row?.shot_attempts_against, 0);

  const ff = pickStat(row?.ff, row?.fenwick_for, 0);
  const fa = pickStat(row?.fa, row?.fenwick_against, 0);

  const xgf = pickStat(row?.xgf, row?.expected_goals_for, row?.on_ice_xgf, 0);
  const xga = pickStat(row?.xga, row?.expected_goals_against, row?.on_ice_xga, 0);

  const ixg = pickStat(
    row?.ixg,
    row?.individual_xg,
    row?.individual_expected_goals,
    row?.xg,
    0
  );

  const xa = pickStat(row?.xa, row?.expected_assists, 0);

  const gfOn = pickStat(row?.gf_on, row?.on_ice_gf, row?.goals_for_on_ice, 0);
  const gaOn = pickStat(row?.ga_on, row?.on_ice_ga, row?.goals_against_on_ice, 0);

  const onIceShotsFor = pickStat(row?.on_ice_shots_for, row?.shots_for_on_ice, row?.sf_on, 0);
  const onIceShotsAgainst = pickStat(
    row?.on_ice_shots_against,
    row?.shots_against_on_ice,
    row?.sa_on,
    0
  );

  const scf = pickStat(row?.scf, row?.scoring_chances_for, 0);
  const sca = pickStat(row?.sca, row?.scoring_chances_against, 0);
  const hdcf = pickStat(row?.hdcf, row?.high_danger_chances_for, 0);
  const hdca = pickStat(row?.hdca, row?.high_danger_chances_against, 0);

  const cfSample = cf + ca;
  const cfPctRaw = firstPresent(row?.cf_pct, row?.corsi_pct, row?.corsi_percentage, row?.corsi_for_pct, row?.cf_percentage);
  const cfPct =
    cfSample > 0 && cf > 0 && ca > 0
      ? pct(cf, cfSample)
      : cfPctRaw !== undefined
        ? normalizePct(cfPctRaw)
        : undefined;

  const ffPct =
    ff > 0 && fa > 0
      ? pct(ff, ff + fa)
      : firstPresent(row?.ff_pct, row?.fenwick_pct, row?.fenwick_percentage) !== undefined
        ? normalizePct(firstPresent(row?.ff_pct, row?.fenwick_pct, row?.fenwick_percentage))
        : undefined;

  const xgfPctGp = safeInt(firstPresent(row?.xgf_pct_gp), 0);
  const xgfPctSum = pickStat(row?.xgf_pct_sum, 0);
  const xgfSample = xgf + xga;
  const xgfPctRaw = firstPresent(row?.xgf_pct, row?.expected_goals_pct, row?.expected_goals_for_pct);
  const xgfPct =
    xgfSample > 0 && xgf > 0 && xga > 0
      ? pct(xgf, xgfSample)
      : xgfPctGp > 0
        ? xgfPctSum / xgfPctGp
        : xgfPctRaw !== undefined
          ? normalizePct(xgfPctRaw)
          : undefined;

  const gfSample = gfOn + gaOn;
  const gfPct =
    gfSample > 0
      ? pct(gfOn, gfSample)
      : undefined;

  // Rates always follow the counting stats on this row; stale backend rate fields
  // (prior season / pre-reset ledger) made 1-GP rows show 82-game rates.
  const shootingPct =
    sog > 0
      ? pct(g, sog)
      : firstPresent(row?.shooting_pct, row?.sh_pct) !== undefined && gp === 0
        ? normalizePct(firstPresent(row?.shooting_pct, row?.sh_pct))
        : 0;

  const faceoffPct =
    firstPresent(row?.faceoff_pct, row?.fo_pct) !== undefined
      ? normalizePct(firstPresent(row?.faceoff_pct, row?.fo_pct))
      : pct(fow, fow + fol);

  const pPerGpRaw = firstPresent(row?.points_per_game, row?.pts_per_game);
  const gPerGpRaw = firstPresent(row?.goals_per_game);
  const aPerGpRaw = firstPresent(row?.assists_per_game);
  const pPerGp = gp > 0 || !hasRealNumber(pPerGpRaw) ? perGame(pts, gp) : Number(pPerGpRaw);
  const gPerGp = gp > 0 || !hasRealNumber(gPerGpRaw) ? perGame(g, gp) : Number(gPerGpRaw);
  const aPerGp = gp > 0 || !hasRealNumber(aPerGpRaw) ? perGame(a, gp) : Number(aPerGpRaw);

  const pointsPer60Raw = firstPresent(row?.points_per_60, row?.pts_per_60, row?.p60);
  const goalsPer60Raw = firstPresent(row?.goals_per_60, row?.g_per_60);
  const assistsPer60Raw = firstPresent(row?.assists_per_60, row?.a_per_60);
  const pointsPer60 = hasRealNumber(pointsPer60Raw) ? Number(pointsPer60Raw) : per60(pts, toiMin);
  const goalsPer60 = hasRealNumber(goalsPer60Raw) ? Number(goalsPer60Raw) : per60(g, toiMin);
  const assistsPer60 = hasRealNumber(assistsPer60Raw) ? Number(assistsPer60Raw) : per60(a, toiMin);

  const finishing = hasRealNumber(row?.finishing) ? Number(row.finishing) : null;
  const shotQuality = hasRealNumber(row?.shot_quality) ? Number(row.shot_quality) : (hasRealNumber(row?.xg_per_shot) ? Number(row.xg_per_shot) : null);

  const offensiveImpact = pickStat(row?.offensive_impact, row?.offense_score, 0);
  const defensiveImpact = pickStat(row?.defensive_impact, row?.defense_score, 0);
  const specialTeamsImpact = pickStat(row?.special_teams_impact, 0);
  const transitionImpact = pickStat(row?.transition_impact, 0);
  const clutchScore = pickStat(row?.clutch_score, row?.clutch_impact, 0);

  const analyticsRatingRaw = hasRealNumber(row?.analytics_rating)
    ? Number(row.analytics_rating)
    : (hasRealNumber(row?.impact_score) ? Number(row.impact_score) : null);
  const analyticsRating = analyticsRatingRaw !== null && analyticsRatingRaw > 0 ? analyticsRatingRaw : null;
  const warRaw = firstPresent(row?.war, row?.total_impact, row?.watr, row?.WATR);
  // Always show computed WAR when present. war_valid is a sample-size flag for
  // awards/qualified leaderboards — hiding it early-season made every row look like 0.00
  // (especially once null was mis-formatted as 0.00).
  const war = hasRealNumber(warRaw) ? Number(warRaw) : null;
  const warValid = row?.war_valid !== false;

  const roleLabel = pickString(
    row?.role_label,
    row?.role,
    row?.deployment_role,
    row?.line_role,
    "Regular"
  );

  const archetype = pickString(
    row?.analytics_archetype,
    row?.player_type,
    row?.playstyle,
    row?.archetype,
    roleLabel
  );

  const position = normalizePosition(firstPresent(row?.position, row?.pos, "F"));

  return {
    ...row,

    _kind: "skater",
    _index: index,

    player_id: playerId(row, index),
    id: playerId(row, index),
    name: playerName(row),
    player_name: playerName(row),

    team_id: pickString(row?.team_id, row?.team, teamId),
    team: pickString(row?.team, row?.team_id, teamId),
    team_name: pickString(row?.team_name, row?.team_full_name),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev),

    position,
    pos: position,

    gp,
    games_played: gp,

    g,
    goals: g,
    a,
    assists: a,
    pts,
    points: pts,

    primary_assists:
      firstPresent(
        row?.primary_assists,
        row?.primary_a,
        row?.a1
      ) !== undefined
        ? safeInt(
            firstPresent(
              row?.primary_assists,
              row?.primary_a,
              row?.a1
            ),
            0
          )
        : null,
    secondary_assists:
      firstPresent(
        row?.secondary_assists,
        row?.secondary_a,
        row?.a2
      ) !== undefined
        ? safeInt(
            firstPresent(
              row?.secondary_assists,
              row?.secondary_a,
              row?.a2
            ),
            0
          )
        : null,
    primary_points:
      firstPresent(row?.primary_points) !== undefined
        ? safeInt(row?.primary_points, 0)
        : firstPresent(
              row?.primary_assists,
              row?.primary_a,
              row?.a1
            ) !== undefined
          ? g +
            safeInt(
              firstPresent(
                row?.primary_assists,
                row?.primary_a,
                row?.a1
              ),
              0
            )
          : null,

    sog,
    shots: sog,
    shots_on_goal: sog,
    missed_shots: missedShots,
    blocked_attempts_for: blockedAttemptsFor,
    total_shot_attempts: totalShotAttempts,
    shooting_pct: shootingPct,
    sh_pct: shootingPct,

    pim,
    pims: pim,
    penalty_minutes: pim,

    hit,
    hits: hit,

    blk,
    blocks: blk,
    blocked_shots: blk,

    takeaways,
    tak: takeaways,
    giveaways,
    giv: giveaways,

    ppg,
    power_play_goals: ppg,
    ppa,
    power_play_assists: ppa,
    pp_points: safeInt(firstPresent(row?.pp_points), ppg + ppa),

    shg,
    short_handed_goals: shg,
    sha,
    short_handed_assists: sha,
    sh_points: safeInt(firstPresent(row?.sh_points), shg + sha),

    gwg,
    game_winning_goals: gwg,
    otg,
    overtime_goals: otg,

    fow,
    faceoff_wins: fow,
    fol,
    faceoff_losses: fol,
    faceoff_pct: faceoffPct,
    fo_pct: faceoffPct,

    plus_minus: (() => {
      const raw = firstPresent(row?.plus_minus, row?.pm, row?.plusMinus, row?.["+/-"], row?.goal_differential_on_ice);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),
    pm: (() => {
      const raw = firstPresent(row?.plus_minus, row?.pm, row?.plusMinus, row?.["+/-"]);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),
    plusMinus: (() => {
      const raw = firstPresent(row?.plus_minus, row?.plusMinus, row?.pm, row?.["+/-"]);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),

    toi_sec: toiSec,
    toi: toiMin,
    toi_min: toiMin,
    ev_toi_sec: evToiSec,
    pp_toi_sec: ppToiSec,
    pk_toi_sec: pkToiSec,

    cf,
    corsi_for: cf,
    ca,
    corsi_against: ca,
    cf_pct: cfPct,
    corsi_pct: cfPct,

    ff,
    fenwick_for: ff,
    fa,
    fenwick_against: fa,
    ff_pct: ffPct,
    fenwick_pct: ffPct,

    xgf,
    expected_goals_for: xgf,
    xga,
    expected_goals_against: xga,
    xgf_pct: xgfPct,

    ixg,
    individual_xg: ixg,
    xa,
    expected_assists: xa,

    gf_on: gfOn,
    on_ice_gf: gfOn,
    ga_on: gaOn,
    on_ice_ga: gaOn,
    gf_pct: gfPct,

    on_ice_shots_for: onIceShotsFor,
    on_ice_shots_against: onIceShotsAgainst,

    scf,
    scoring_chances_for: scf,
    sca,
    scoring_chances_against: sca,
    hdcf,
    high_danger_chances_for: hdcf,
    hdca,
    high_danger_chances_against: hdca,

    points_per_game: pPerGp,
    pts_per_game: pPerGp,
    goals_per_game: gPerGp,
    assists_per_game: aPerGp,

    points_per_60: pointsPer60,
    goals_per_60: goalsPer60,
    assists_per_60: assistsPer60,

    shot_quality: shotQuality,
    finishing,

    offensive_impact: offensiveImpact,
    defensive_impact: defensiveImpact,
    special_teams_impact: specialTeamsImpact,
    transition_impact: transitionImpact,
    clutch_score: clutchScore,

    analytics_rating: analyticsRating,
    impact_score: analyticsRating,
    war,
    war_valid: warValid,
    watr: war,
    WATR: war,
    total_impact: war,

    role_label: roleLabel,
    analytics_archetype: archetype,

    age: safeInt(row?.age, 0),
    rookie: Boolean(row?.rookie || row?.is_rookie),
    is_rookie: Boolean(row?.rookie || row?.is_rookie),

    cap_hit: pickStat(row?.cap_hit, row?.cap_hit_millions, row?.salary, 0),
    overall: safeInt(firstPresent(row?.overall, row?.ovr, row?.effective_ovr), 0),
    ovr: safeInt(firstPresent(row?.ovr, row?.overall, row?.effective_ovr), 0),
    potential: pickStat(row?.potential, 0),
    ...pickHeadshotIdentityFields(row),
  };
}


/* =========================================================
   GOALIE NORMALIZATION
========================================================= */

function normalizeGoalie(row, index, teamId) {
  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);
  const starts = safeInt(firstPresent(row?.starts, row?.gs), gp);

  const wins = safeInt(firstPresent(row?.wins, row?.w), 0);
  const losses = safeInt(firstPresent(row?.losses, row?.l), 0);
  const otl = safeInt(firstPresent(row?.otl, row?.ot), 0);

  const sa = safeInt(firstPresent(row?.sa, row?.shots_against), 0);
  const ga = safeInt(firstPresent(row?.ga, row?.goals_against), 0);
  const savesRaw = firstPresent(row?.saves);
  const saves = savesRaw !== undefined ? safeInt(savesRaw, 0) : Math.max(0, sa - ga);

  const toiSec = pickStat(row?.toi_sec, row?.time_on_ice_sec, 0);
  const toiMinFromSec = toiSec > 0 ? toiSec / 60 : 0;
  const toiMin = pickStat(row?.toi, row?.toi_min, row?.time_on_ice, toiMinFromSec, gp * 60);

  const svPct =
    firstPresent(row?.sv_pct, row?.save_pct, row?.sv) !== undefined
      ? normalizePct(firstPresent(row?.sv_pct, row?.save_pct, row?.sv))
      : pct(saves, sa);

  const gaa =
    firstPresent(row?.gaa, row?.goals_against_average) !== undefined
      ? pickStat(row?.gaa, row?.goals_against_average, 0)
      : toiMin > 0
        ? (ga * 60) / toiMin
        : 0;

  const xga = hasRealNumber(row?.xga)
    ? Number(row.xga)
    : hasRealNumber(row?.goalie_xga)
      ? Number(row.goalie_xga)
      : hasRealNumber(row?.expected_goals_against)
        ? Number(row.expected_goals_against)
        : null;
  const gsaa = pickStat(row?.gsaa, row?.goals_saved_above_average, 0);
  const gsaxValid = row?.gsax_valid === true || (xga != null && xga > 0);
  const gsaxFromRow = hasRealNumber(row?.gsax) ? Number(row.gsax) : null;
  const gsax =
    gsaxValid && gsaxFromRow != null
      ? gsaxFromRow
      : gsaxValid && xga != null
        ? xga - ga
        : hasRealNumber(gsaa)
          ? Number(gsaa)
          : null;

  const qualityStarts = safeInt(firstPresent(row?.quality_starts, row?.qs), 0);
  const badStarts = safeInt(firstPresent(row?.bad_starts), 0);

  const qualityStartPct =
    firstPresent(row?.quality_start_pct, row?.qs_pct) !== undefined
      ? normalizePct(firstPresent(row?.quality_start_pct, row?.qs_pct))
      : pct(qualityStarts, starts);

  const hdSvPctRaw = firstPresent(row?.hd_sv_pct, row?.high_danger_save_pct);
  const mdSvPctRaw = firstPresent(row?.md_sv_pct, row?.medium_danger_save_pct);
  const ldSvPctRaw = firstPresent(row?.ld_sv_pct, row?.low_danger_save_pct);
  const hdSvPct = hdSvPctRaw !== undefined ? normalizePct(hdSvPctRaw) : null;
  const mdSvPct = mdSvPctRaw !== undefined ? normalizePct(mdSvPctRaw) : null;
  const ldSvPct = ldSvPctRaw !== undefined ? normalizePct(ldSvPctRaw) : null;

  const analyticsRatingRaw = hasRealNumber(row?.analytics_rating)
    ? Number(row.analytics_rating)
    : (hasRealNumber(row?.goalie_rating) ? Number(row.goalie_rating) : (hasRealNumber(row?.impact_score) ? Number(row.impact_score) : null));
  const analyticsRating = analyticsRatingRaw !== null && analyticsRatingRaw > 0 ? analyticsRatingRaw : null;
  const warRaw = firstPresent(row?.war, row?.total_impact, row?.watr, row?.WATR);
  const war = hasRealNumber(warRaw) ? Number(warRaw) : null;

  return {
    ...row,

    _kind: "goalie",
    _index: index,

    player_id: playerId(row, index),
    id: playerId(row, index),
    name: playerName(row),
    player_name: playerName(row),

    team_id: pickString(row?.team_id, row?.team, teamId),
    team: pickString(row?.team, row?.team_id, teamId),
    team_name: pickString(row?.team_name, row?.team_full_name),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev),

    position: "G",
    pos: "G",

    gp,
    games_played: gp,
    starts,

    wins,
    w: wins,
    losses,
    l: losses,
    otl,

    sa,
    shots_against: sa,
    ga,
    goals_against: ga,
    saves,

    sv_pct: svPct,
    save_pct: svPct,
    gaa,

    so: safeInt(firstPresent(row?.so, row?.shutouts), 0),
    shutouts: safeInt(firstPresent(row?.so, row?.shutouts), 0),

    toi_sec: toiSec,
    toi: toiMin,
    toi_min: toiMin,

    xga,
    expected_goals_against: xga,
    gsax,
    goals_saved_above_expected: gsax,
    gsaa,

    quality_starts: qualityStarts,
    quality_start_pct: qualityStartPct,
    bad_starts: badStarts,

    hd_sv_pct: hdSvPct,
    md_sv_pct: mdSvPct,
    ld_sv_pct: ldSvPct,

    rebound_control_pct: normalizePct(row?.rebound_control_pct, 0),

    analytics_rating: analyticsRating,
    impact_score: analyticsRating,
    war,
    watr: war,
    WATR: war,
    total_impact: war,

    role_label: pickString(row?.role_label, row?.role, "Goalie"),
    analytics_archetype: pickString(row?.analytics_archetype, row?.goalie_style, row?.archetype, "Goalie"),

    age: safeInt(row?.age, 0),
    rookie: Boolean(row?.rookie || row?.is_rookie),
    is_rookie: Boolean(row?.rookie || row?.is_rookie),

    cap_hit: pickStat(row?.cap_hit, row?.cap_hit_millions, row?.salary, 0),
    overall: safeInt(firstPresent(row?.overall, row?.ovr, row?.effective_ovr), 0),
    ovr: safeInt(firstPresent(row?.ovr, row?.overall, row?.effective_ovr), 0),
    potential: pickStat(row?.potential, 0),
    ...pickHeadshotIdentityFields(row),
  };
}


/* =========================================================
   TEAM NORMALIZATION
========================================================= */

function normalizeTeam(row, index = 0) {
  const teamId = pickString(row?.team_id, row?.id, row?.abbrev, row?.abbr, row?.name, `T${index + 1}`);

  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);
  const wins = safeInt(firstPresent(row?.wins, row?.w), 0);
  const losses = safeInt(firstPresent(row?.losses, row?.l), 0);
  const otl = safeInt(firstPresent(row?.otl, row?.ot), 0);
  const points = safeInt(firstPresent(row?.points, row?.pts), wins * 2 + otl);

  const gf = safeInt(firstPresent(row?.gf, row?.goals_for), 0);
  const ga = safeInt(firstPresent(row?.ga, row?.goals_against), 0);

  const sf = safeInt(firstPresent(row?.sf, row?.shots_for), 0);
  const sa = safeInt(firstPresent(row?.sa, row?.shots_against), 0);

  const ppg = safeInt(firstPresent(row?.ppg, row?.power_play_goals), 0);
  const ppo = safeInt(firstPresent(row?.ppo, row?.power_play_opportunities), 0);
  const ppga = safeInt(firstPresent(row?.ppga, row?.power_play_goals_against), 0);
  const oppPpo = safeInt(
    firstPresent(row?.opp_ppo, row?.opp_power_play_opportunities, row?.times_shorthanded),
    0
  );

  const cf = pickStat(row?.cf, row?.corsi_for, row?.shot_attempts_for, 0);
  const ca = pickStat(row?.ca, row?.corsi_against, row?.shot_attempts_against, 0);
  const ff = pickStat(row?.ff, row?.fenwick_for, row?.unblocked_attempts_for, 0);
  const fa = pickStat(row?.fa, row?.fenwick_against, row?.unblocked_attempts_against, 0);
  const xgf = pickStat(row?.xgf, row?.expected_goals_for, 0);
  const xga = pickStat(row?.xga, row?.expected_goals_against, 0);

  const shPct =
    firstPresent(row?.sh_pct, row?.shooting_pct) !== undefined
      ? normalizePct(firstPresent(row?.sh_pct, row?.shooting_pct))
      : sf > 0
        ? pct(gf, sf)
        : undefined;

  const svPct =
    firstPresent(row?.sv_pct, row?.save_pct) !== undefined
      ? normalizePct(firstPresent(row?.sv_pct, row?.save_pct))
      : sa > 0
        ? pct(sa - ga, sa)
        : undefined;

  const ppPct =
    firstPresent(row?.pp_pct, row?.power_play_pct) !== undefined
      ? normalizePct(firstPresent(row?.pp_pct, row?.power_play_pct))
      : ppo > 0
        ? pct(ppg, ppo)
        : undefined;

  const pkPctRaw = firstPresent(row?.pk_pct, row?.penalty_kill_pct);
  const pkPct =
    oppPpo > 0
      ? pkPctRaw !== undefined
        ? normalizePct(pkPctRaw)
        : 1 - pct(ppga, oppPpo)
      : undefined;

  const cfSample = cf + ca;
  // Require both sides — CF-only (light-sim artifact) must not become 100%.
  const cfPctRaw = firstPresent(row?.cf_pct, row?.corsi_pct, row?.corsi_for_pct, row?.cf_percentage);
  const cfPct =
    cfSample > 0 && cf > 0 && ca > 0
      ? pct(cf, cfSample)
      : cfPctRaw !== undefined
        ? normalizePct(cfPctRaw)
        : undefined;

  const ffPct =
    ff > 0 && fa > 0
      ? pct(ff, ff + fa)
      : firstPresent(row?.ff_pct, row?.fenwick_pct) !== undefined
        ? normalizePct(firstPresent(row?.ff_pct, row?.fenwick_pct))
        : undefined;

  const xgfPctGp = safeInt(firstPresent(row?.xgf_pct_gp), 0);
  const xgfPctSum = pickStat(row?.xgf_pct_sum, 0);
  const xgfSample = xgf + xga;
  const xgfPctRaw = firstPresent(row?.xgf_pct, row?.expected_goals_pct, row?.expected_goals_for_pct);
  const xgfPct =
    xgfSample > 0 && xgf > 0 && xga > 0
      ? pct(xgf, xgfSample)
      : xgfPctGp > 0
        ? xgfPctSum / xgfPctGp
        : xgfPctRaw !== undefined
          ? normalizePct(xgfPctRaw)
          : undefined;

  // Zero xGF with no against sample is missing data, not a real 0.0 season.
  const xgfDisplay = xgf > 0 ? xgf : undefined;
  const xgaDisplay = xga > 0 ? xga : undefined;

  const pdo =
    firstPresent(row?.pdo) !== undefined && (row?.pdo_valid !== false || (hasRealNumber(shPct) && hasRealNumber(svPct)))
      ? normalizePdo(row?.pdo)
      : hasRealNumber(shPct) && hasRealNumber(svPct)
        ? (shPct + svPct) * 100
        : undefined;

  return {
    ...row,

    _kind: "team",
    _index: index,

    team_id: teamId,
    id: teamId,
    name: pickString(row?.name, row?.team_name, row?.full_name, teamId),
    abbrev: pickString(row?.abbrev, row?.abbr, row?.team_abbrev, row?.team_abbr),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev, row?.abbr),

    gp,
    games_played: gp,

    win_pct: gp > 0 ? wins / gp : undefined,
    points_pct: gp > 0 ? points / (gp * 2) : undefined,

    gf_per_game: gp > 0 ? gf / gp : undefined,
    ga_per_game: gp > 0 ? ga / gp : undefined,
    sf_per_game: gp > 0 ? sf / gp : undefined,
    sa_per_game: gp > 0 ? sa / gp : undefined,

    wins,
    w: wins,
    losses,
    l: losses,
    otl,
    points,
    pts: points,

    gf,
    goals_for: gf,
    ga,
    goals_against: ga,
    goal_diff: safeInt(firstPresent(row?.goal_diff, row?.gd), gf - ga),

    sf,
    shots_for: sf,
    sa,
    shots_against: sa,

    ppg,
    power_play_goals: ppg,
    ppo,
    power_play_opportunities: ppo,
    ppga,
    opp_ppo: oppPpo,

    pp_pct: ppPct,
    power_play_pct: ppPct,
    pk_pct: pkPct,
    penalty_kill_pct: pkPct,

    cf,
    ca,
    ff,
    fa,
    xgf: xgfDisplay,
    xga: xgaDisplay,

    sh_pct: shPct,
    shooting_pct: shPct,
    sv_pct: svPct,
    save_pct: svPct,
    pdo,

    cf_pct: cfPct,
    corsi_pct: cfPct,
    ff_pct: ffPct,
    fenwick_pct: ffPct,
    xgf_pct: xgfPct,

    analytics_rating: pickStat(row?.analytics_rating, row?.team_rating, row?.impact_score, 0),

    division_rank: safeInt(firstPresent(row?.division_rank, row?.div_rank), 0),
    conference_rank: safeInt(firstPresent(row?.conference_rank, row?.conf_rank), 0),
    league_rank: safeInt(firstPresent(row?.league_rank), 0),

    division: pickString(row?.division, ""),
    conference: pickString(row?.conference, ""),
  };
}
/* =========================================================
   FRONTEND IMPACT FALLBACKS
========================================================= */




function getAnalyticsTone(value) {
  const n = safe(value, 0);

  if (n >= 74) return "elite";
  if (n >= 62) return "good";
  if (n >= 48) return "neutral";
  if (n >= 36) return "warn";
  return "bad";
}


/* =========================================================
   FULL STATS CENTRAL NORMALIZATION
========================================================= */

function normalizeStatsCentral(franchiseState) {
  const state = franchiseState || {};
  const payload = getStatsPayload(state);

  const teamInfo = state.team || state.user_team || payload.team_info || payload.user_team || {};
  const teamId = teamIdFromInfo(teamInfo);

  const rawPlayers = collectRows(
    payload.players,
    payload.skaters,
    payload.player_rows,
    payload.enriched_players,
    payload.league_leaders,
    payload.user_team_skaters,
    payload.my_skaters,
    payload.team_skaters
  );

  const rawGoalies = collectRows(
    payload.goalies,
    payload.goalie_rows,
    payload.enriched_goalies,
    payload.user_team_goalies,
    payload.my_goalies,
    payload.team_goalies
  );

  const mixedSkaters = rawPlayers.filter((p) => !isGoalieRow(p));
  const mixedGoalies = rawPlayers.filter((p) => isGoalieRow(p));

  const skaters = uniqueById(mixedSkaters, "skater").map((p, index) =>
    normalizeSkater(p, index, teamId)
  );

  const goalies = uniqueById([...rawGoalies, ...mixedGoalies], "goalie").map((p, index) =>
    normalizeGoalie(p, index, teamId)
  );

  const userSkaterRaw = collectRows(
    payload.user_team_skaters,
    payload.my_skaters,
    payload.team_skaters
  );

  const userGoalieRaw = collectRows(
    payload.user_team_goalies,
    payload.my_goalies,
    payload.team_goalies
  );

  const rosterRows = Array.isArray(state?.roster) ? state.roster : [];
  const rosterSkaterIds = new Set(
    rosterRows
      .filter(
        (row) =>
          normalizePosition(firstPresent(row?.position, row?.pos, "F")) !== "G"
      )
      .map((row) =>
        pickString(row?.player_id, row?.playerId, row?.id, row?.pid, "")
      )
      .filter(Boolean)
  );
  const rosterGoalieIds = new Set(
    rosterRows
      .filter(
        (row) =>
          normalizePosition(firstPresent(row?.position, row?.pos, "")) === "G"
      )
      .map((row) =>
        pickString(row?.player_id, row?.playerId, row?.id, row?.pid, "")
      )
      .filter(Boolean)
  );

  // The user-team lists can carry a short (playoff / single-game) ledger; the league
  // regular-season row is the authority whenever the same player is in it.
  const leagueRawById = new Map();
  [...mixedSkaters, ...rawGoalies, ...mixedGoalies].forEach((row) => {
    const id = pickString(row?.player_id, row?.id, row?.pid, "");
    if (id && !leagueRawById.has(id)) leagueRawById.set(id, row);
  });
  const preferLeagueRow = (row) => {
    const id = pickString(row?.player_id, row?.id, row?.pid, "");
    const league = id ? leagueRawById.get(id) : null;
    return league ? { ...row, ...league } : row;
  };

  const userSkaterRowsByPayload = userSkaterRaw.length
    ? uniqueById(userSkaterRaw.filter((p) => !isGoalieRow(p)).map(preferLeagueRow), "user_skater")
    : skaters.filter((p) => String(p.team_id) === String(teamId) || String(p.team) === String(teamId));
  const userGoalieRowsByPayload = userGoalieRaw.length
    ? uniqueById(userGoalieRaw.map(preferLeagueRow), "user_goalie")
    : goalies.filter((p) => String(p.team_id) === String(teamId) || String(p.team) === String(teamId));

  const userSkatersMerged = uniqueById(
    [
      ...userSkaterRowsByPayload,
      ...skaters.filter((p) =>
        rosterSkaterIds.has(
          pickString(p?.player_id, p?.playerId, p?.id, p?.pid, "")
        )
      ),
    ],
    "user_skater_merged"
  );
  const userGoaliesMerged = uniqueById(
    [
      ...userGoalieRowsByPayload,
      ...goalies.filter((p) =>
        rosterGoalieIds.has(
          pickString(p?.player_id, p?.playerId, p?.id, p?.pid, "")
        )
      ),
    ],
    "user_goalie_merged"
  );

  const userSkaters = userSkatersMerged.map((p, index) =>
    normalizeSkater(p, index, teamId)
  );
  const userGoalies = userGoaliesMerged.map((p, index) =>
    normalizeGoalie(p, index, teamId)
  );

  const rawTeams = collectRows(
    payload.teams,
    payload.team_analytics,
    payload.league_team_stats,
    payload.league_teams
  );

  const teamsDirectory = collectRows(payload.teams_directory);
  let teamsNormalized = uniqueById([...rawTeams, ...teamsDirectory], "team").map((t, index) =>
    normalizeTeam(t, index)
  );

  if (!teamsNormalized.length) {
    const standingsRows = Array.isArray(state.standings) ? state.standings : [];
    teamsNormalized = standingsRows.map((t, index) => normalizeTeam(t, index));
  }
  const teams = attachLogosToTeamRows(teamsNormalized, state);

  const playerOverallLookup = buildPlayerOverallLookup(state);

  const skatersWithOverall = applyPlayerOverallLookup(
    skaters,
    playerOverallLookup,
    state
  );
  const goaliesWithOverall = applyPlayerOverallLookup(
    goalies,
    playerOverallLookup,
    state
  );
  const userSkatersWithOverall = applyPlayerOverallLookup(
    userSkaters,
    playerOverallLookup,
    state
  );
  const userGoaliesWithOverall = applyPlayerOverallLookup(
    userGoalies,
    playerOverallLookup,
    state
  );

  const skatersWithLogos = attachTeamLogosToRows(skatersWithOverall, teams, state);
  const goaliesWithLogos = attachTeamLogosToRows(goaliesWithOverall, teams, state);
  const userSkatersWithLogos = attachTeamLogosToRows(userSkatersWithOverall, teams, state);
  const userGoaliesWithLogos = attachTeamLogosToRows(userGoaliesWithOverall, teams, state);

  const teamRaw =
    payload.team ||
    payload.user_team_analytics ||
    payload.team_team_stats ||
    payload.team_stats ||
    teams.find((t) => String(t.team_id) === String(teamId)) ||
    {};

  const team = normalizeTeam(
    {
      ...teamRaw,
      team_id: teamId,
      name: teamNameFromInfo(teamInfo, teamRaw?.name || teamId),
    },
    0
  );

  const standingsRows = Array.isArray(state.standings) ? state.standings : [];
  const standing = standingsRows.find((row) => {
    const sid = pickString(row?.team_id, row?.id, row?.abbrev, row?.abbr, row?.name);
    return String(sid) === String(teamId);
  });

  if (standing) {
    team.wins = safeInt(firstPresent(standing.w, standing.wins, team.wins), team.wins);
    team.w = team.wins;

    team.losses = safeInt(firstPresent(standing.l, standing.losses, team.losses), team.losses);
    team.l = team.losses;

    team.otl = safeInt(firstPresent(standing.otl, team.otl), team.otl);

    team.points = safeInt(firstPresent(standing.pts, standing.points, team.points), team.points);
    team.pts = team.points;

    team.division_rank = safeInt(
      firstPresent(standing.division_rank, standing.div_rank, team.division_rank),
      team.division_rank
    );

    team.conference_rank = safeInt(
      firstPresent(standing.conference_rank, standing.conf_rank, team.conference_rank),
      team.conference_rank
    );

    team.league_rank = safeInt(
      firstPresent(standing.league_rank, team.league_rank),
      team.league_rank
    );
  }

  const derivedTeam = deriveTeamAnalyticsFromPlayerLedger(team);
  const rankedTeam = attachLogosToTeamRows(
    [attachTeamLeagueRanks(derivedTeam, teams.length ? teams : [derivedTeam])],
    state
  )[0];

  const calendarRaw = Array.isArray(payload.calendar)
    ? payload.calendar
    : Array.isArray(state.calendar)
      ? state.calendar
      : [];

  const calendar = calendarRaw.map((day, index) => ({
    ...day,
    day: safeInt(firstPresent(day?.day, day?.calendar_day, index), index),
    calendar_iso: pickString(day?.calendar_iso, day?.iso, day?.date, ""),
    segment: pickString(day?.segment, day?.season_segment, ""),
    games: Array.isArray(day?.games) ? day.games.map((g, gi) => normalizeGameRow(g, gi)) : [],
    events: Array.isArray(day?.events) ? day.events : [],
  }));

  const recentGamesRaw = Array.isArray(payload.recent_games)
    ? payload.recent_games
    : Array.isArray(payload.games)
      ? payload.games
      : Array.isArray(state.recent_games)
        ? state.recent_games
        : [];

  const recentGames = recentGamesRaw.map((g, index) => normalizeGameRow(g, index));

  const logs = collectRows(
    payload.analytics_log,
    payload.stat_log,
    payload.recent_stat_events,
    payload.news_events,
    state.timeline,
    state.notifications,
    state.storyline_events
  );

  const awardsWatch =
    payload.awards_watch ||
    state.awards_watch ||
    {};

  const meta =
    payload.meta ||
    payload.simulation_meta ||
    state.simulation_meta ||
    {};

  return {
    payload,
    teamId,
    teamInfo,
    team: rankedTeam,
    franchiseState: state,

    skaters: skatersWithLogos,
    goalies: goaliesWithLogos,
    userSkaters: userSkatersWithLogos,
    userGoalies: userGoaliesWithLogos,
    teams,

    calendar,
    recentGames,
    logs,
    awardsWatch,
    meta,

    hasCalendar: calendar.length > 0,
    hasRecentGames: recentGames.length > 0,
    hasSkaters: skaters.length > 0,
    hasGoalies: goalies.length > 0,
  };
}


/* =========================================================
   TAB CONFIG
   icons intentionally small
========================================================= */

const TABS = [
  { id: "team_stats", label: "TEAM STATS" },
  { id: "player_stats", label: "PLAYER STATS" },
  { id: "league_leaders", label: "LEAGUE LEADERS" },
  { id: "playoffs", label: "PLAYOFFS" },
  { id: "prospects", label: "PROSPECTS" },
  { id: "summer", label: "SUMMER TOURNEYS" },
];

const AHL_TABS = ["team_stats", "player_stats", "league_leaders"];

function normalizeStatsMenu(tabId) {
  if (tabId === "team" || tabId === "overview") return "team_stats";
  if (["players", "goalies", "advanced", "compare"].includes(tabId)) return "player_stats";
  if (["leaders", "awards"].includes(tabId)) return "league_leaders";
  if (tabId === "playoff") return "playoffs";
  if (["summer", "worlds", "international"].includes(tabId)) return "summer";
  return ["team_stats", "player_stats", "league_leaders", "playoffs", "prospects"].includes(tabId) ? tabId : "team_stats";
}



const PLAYER_SUBMENUS = [
  { id: "overview", label: "Overview" },
  { id: "skaters", label: "Skaters" },
  { id: "goalies", label: "Goalies" },
  { id: "analytics", label: "Analytics" },
  { id: "special_teams", label: "Special Teams" },
  { id: "trends", label: "Trends" },
  { id: "compare", label: "Compare" },
];

const LEAGUE_LEADER_VIEWS = [
  { id: "leaders", label: "Leaders" },
  { id: "awards", label: "Awards" },
];

const PLAYER_PAGE_SIZE = {
  team: 22,
  league: 26,
};

function useTablePageSize(scope, density) {
  const [pageSize, setPageSize] = useState(
    scope === "league" ? PLAYER_PAGE_SIZE.league : PLAYER_PAGE_SIZE.team
  );

  useEffect(() => {
    const compute = () => {
      const rowHeight = density === "comfortable" ? 48 : 40;
      const chrome = scope === "league" ? 300 : 260;
      const rows = Math.floor((window.innerHeight - chrome) / rowHeight);
      const floor = scope === "league" ? PLAYER_PAGE_SIZE.league : PLAYER_PAGE_SIZE.team;
      setPageSize(Math.max(floor, Math.min(42, rows)));
    };

    compute();
    window.addEventListener("resize", compute);
    return () => window.removeEventListener("resize", compute);
  }, [scope, density]);

  return pageSize;
}

function fmtSavePct(value) {
  if (!hasRealPct(value)) return "—";
  return normalizePct(value, 0).toFixed(3).replace(/^0/, "");
}

function getPlayerTeamLabel(player) {
  return pickString(
    player?.team_abbrev,
    player?.team_abbr,
    player?.team_name,
    player?.team_id,
    player?.team,
    "—"
  );
}

function getPlayerOverall(player) {
  return getUniversalOverall(player);
}

function addRosterBrowserRowLookupEntry(lookup, row) {
  if (!row || typeof row !== "object") return;

  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid
  );

  if (!id || lookup.has(id)) return;

  lookup.set(id, row);
}

function buildPlayerOverallLookup(franchiseState) {
  const lookup = new Map();
  const browser = franchiseState?.roster_browser;

  (browser?.organizations || []).forEach((organization) => {
    ["nhl", "ahl", "echl", "prospects"].forEach((poolKey) => {
      (organization?.[poolKey] || []).forEach((row) =>
        addRosterBrowserRowLookupEntry(lookup, row)
      );
    });
  });

  [
    browser?.free_agents,
    browser?.overseas_free_agents,
    franchiseState?.user_roster,
    franchiseState?.roster,
  ].forEach((rows) => {
    (rows || []).forEach((row) =>
      addRosterBrowserRowLookupEntry(lookup, row)
    );
  });

  collectRows(
    franchiseState?.players,
    franchiseState?.player_rows,
    franchiseState?.league_players
  ).forEach((row) => addRosterBrowserRowLookupEntry(lookup, row));

  return lookup;
}

function resolvePlayerDisplayOverall(
  row,
  franchiseState,
  rosterRowById,
  overallCache,
  index = 0
) {
  if (!row) return 0;

  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid,
    playerId(row, index)
  );

  if (id && overallCache?.has(id)) {
    return overallCache.get(id);
  }

  /*
    Universal OVR comes from roster_browser / serialized player fields
    (effective_ovr / ovr / base_ovr). Season-stat rows often zero overall —
    never let those zeros overwrite a real roster OVR.
  */
  const rosterRow = id ? rosterRowById?.get(id) : null;
  const source = rosterRow || row;
  const overall = getUniversalOverall(source);

  if (id && overall > 0) {
    overallCache?.set(id, overall);
  }

  return overall;
}

function resolvePlayerOverallMeta(row, rosterRowById, index = 0) {
  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid,
    playerId(row, index)
  );
  const rosterRow = id ? rosterRowById?.get(id) : null;
  const source = rosterRow || row || {};
  const ovr = getUniversalOverall(source);
  const base = getBaseOverall(source) || ovr;
  const drop = getOverallDrop(source);

  return {
    ovr,
    overall: ovr,
    base_ovr: base,
    effective_ovr: ovr,
    overall_drop: drop,
    ovr_modifiers: source?.ovr_modifiers || row?.ovr_modifiers || [],
  };
}

function applyPlayerOverallLookup(rows, rosterRowById, franchiseState) {
  if (!Array.isArray(rows) || !franchiseState) return rows;

  const overallCache = new Map();

  return rows.map((row, index) => {
    const id = pickString(
      row?.player_id,
      row?.playerId,
      row?.id,
      row?.pid,
      playerId(row, index)
    );
    const rosterRow = id ? rosterRowById?.get(id) : null;
    const overall = resolvePlayerDisplayOverall(
      row,
      franchiseState,
      rosterRowById,
      overallCache,
      index
    );

    const meta = resolvePlayerOverallMeta(row, rosterRowById, index);
    const rosterPosition = firstPresent(rosterRow?.position, rosterRow?.pos);
    const rosterJersey = firstPresent(
      rosterRow?.jersey_number,
      rosterRow?.number,
      rosterRow?.sweater
    );
    const merged = mergePlayerHeadshotIdentity(
      {
        ...row,
        ...meta,
        position: firstPresent(row?.position, row?.pos, rosterPosition),
        jersey_number: firstPresent(row?.jersey_number, row?.number, rosterJersey),
        ...(overall > 0
          ? {
              overall,
              ovr: overall,
            }
          : {}),
      },
      rosterRow
    );

    return merged;
  });
}

function playerMatchesScopeFilter(player, {
  search = "",
  position = "all",
  team = "all",
  minGp = 0,
  seasonScope = "all",
} = {}) {
  const query = safeString(search, "").trim().toLowerCase();
  const playerPosition = normalizePosition(firstPresent(player?.position, player?.pos, "F"));
  const playerTeam = normalizeTeamIdentity(
    firstPresent(
      player?.team_id,
      player?.team,
      player?.team_abbrev,
      player?.team_abbr,
      player?.team_name
    )
  );
  const rowScope = safeString(
    firstPresent(player?.stat_scope, player?.season_scope, player?.scope),
    ""
  ).toLowerCase();

  if (position !== "all") {
    if (position === "F" && !["C", "LW", "RW", "F"].includes(playerPosition)) {
      return false;
    }

    if (position !== "F" && playerPosition !== position) {
      return false;
    }
  }

  if (team !== "all" && playerTeam !== team) {
    return false;
  }

  if (safe(player?.gp, 0) < safe(minGp, 0)) {
    return false;
  }

  if (seasonScope !== "all" && rowScope && rowScope !== seasonScope) {
    return false;
  }

  if (!query) return true;

  return [
    player?.name,
    player?.player_name,
    getPlayerTeamLabel(player),
    player?.position,
    player?.role_label,
    player?.analytics_archetype,
  ]
    .join(" ")
    .toLowerCase()
    .includes(query);
}

function getPlayerPercentile(rows, player, key, direction = "desc") {
  const eligible = (rows || []).filter((row) => hasRealNumber(row?.[key]));
  if (!eligible.length || !hasRealNumber(player?.[key])) return null;

  const sorted = sortRows(eligible, key, direction);
  const index = sorted.findIndex(
    (row) => String(row.player_id || row.id) === String(player.player_id || player.id)
  );

  if (index < 0) return null;
  if (sorted.length === 1) return 100;

  return Math.round((1 - index / (sorted.length - 1)) * 100);
}

function getVisibleRange(page, pageSize, total) {
  if (!total) return { start: 0, end: 0 };

  const safePage = Math.max(1, page);
  const start = (safePage - 1) * pageSize + 1;
  const end = Math.min(total, safePage * pageSize);

  return { start, end };
}

function getPlayerInsightRows(players, type, limit = 5) {
  const rows = Array.isArray(players) ? players : [];

  if (type === "process") {
    return [...rows]
      .filter(
        (player) =>
          safe(player?.gp, 0) >= 8 &&
          hasRealPct(player?.xgf_pct) &&
          normalizePct(player?.xgf_pct, 0) >= 0.52 &&
          safe(player?.finishing, 0) < 0
      )
      .sort((a, b) => {
        const xgfDifference =
          normalizePct(b?.xgf_pct, 0) - normalizePct(a?.xgf_pct, 0);

        if (xgfDifference !== 0) return xgfDifference;
        return safe(a?.finishing, 0) - safe(b?.finishing, 0);
      })
      .slice(0, limit);
  }

  if (type === "regression") {
    return [...rows]
      .filter((player) => safe(player?.gp, 0) >= 8 && hasRealNumber(player?.finishing))
      .sort((a, b) => Math.abs(safe(b?.finishing, 0)) - Math.abs(safe(a?.finishing, 0)))
      .slice(0, limit);
  }

  if (type === "underused") {
    return [...rows]
      .filter(
        (player) =>
          safe(player?.gp, 0) >= 8 &&
          getAverageTOIMinutes(player) > 0 &&
          getAverageTOIMinutes(player) < 14 &&
          perGame(player?.pts, player?.gp) >= 0.5
      )
      .sort(
        (a, b) =>
          perGame(b?.pts, b?.gp) - perGame(a?.pts, a?.gp)
      )
      .slice(0, limit);
  }

  return [];
}

function stopRowAction(event, callback) {
  event.preventDefault();
  event.stopPropagation();
  callback();
}


/* =========================================================
   MAIN COMPONENT — START
========================================================= */

export function StatsCentralScreen() {
  const {
    franchiseState,
    setScreen,
    statsCentralTab,
    expireFranchiseSession,
    hydrateFranchiseHeavyState,
  } = useGameUI();

  const [tab, setTab] = useState(normalizeStatsMenu(statsCentralTab));
  const [league, setLeague] = useState(() => {
    try {
      const saved = window.sessionStorage.getItem("statsCentralLeague");
      return saved === "ahl" || saved === "echl" || saved === "europe" ? saved : "nhl";
    } catch {
      return "nhl";
    }
  });
  const chooseLeague = (next) => {
    setLeague(next);
    // Playoffs / Prospects have no AHL view: land on Player Stats instead of a
    // tab that silently shows the same ledger.
    if (next !== "nhl") setTab((cur) => (AHL_TABS.includes(cur) ? cur : "player_stats"));
    try {
      window.sessionStorage.setItem("statsCentralLeague", next);
    } catch {
      /* per-viewer convenience only */
    }
  };
  const [scope, setScope] = useState("league");
  const [lazyStatsCentral, setLazyStatsCentral] = useState(() => peekStatsCentral(null));
  const [statsLoadState, setStatsLoadState] = useState(() => (peekStatsCentral(null) ? "loaded" : "idle"));

  useEffect(() => {
    if (franchiseState?.roster_browser?.organizations?.length) return;

    hydrateFranchiseHeavyState({
      includeRosterBrowser: true,
      includeDraftClassRankings: false,
      includeDraftClassHud: false,
    });
  }, [
    franchiseState?.roster_browser,
    hydrateFranchiseHeavyState,
  ]);

  useEffect(() => {
    let cancelled = false;
    const revision = franchiseState?.stats_revision ?? null;
    const seasonYear = franchiseState?.season_year ?? franchiseState?.season_calendar_year ?? null;
    const cached = peekStatsCentral(revision, seasonYear);

    if (cached) {
      setLazyStatsCentral(cached);
      setStatsLoadState("loaded");
    } else if (!lazyStatsCentral) {
      setStatsLoadState("loading");
    }

    getStatsCentral(revision, seasonYear)
      .then((payload) => {
        if (cancelled) return;
        setLazyStatsCentral(payload || {});
        setStatsLoadState("loaded");
      })
      .catch((error) => {
        if (cancelled) return;
        if (!lazyStatsCentral && !cached) {
          setLazyStatsCentral(null);
          setStatsLoadState("error");
        }

        if (isExpiredFranchiseSessionError(error)) {
          expireFranchiseSession(formatFranchiseApiError(error));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [franchiseState?.stats_revision, franchiseState?.season_year, franchiseState?.season_calendar_year, expireFranchiseSession]);

  const data = useMemo(() => {
    const statsCentral =
      lazyStatsCentral ||
      (statsLoadState === "loaded"
        ? franchiseState?.stats_central
        : null) ||
      {};

    return normalizeStatsCentral({
      ...(franchiseState || {}),
      stats_central: statsCentral,
    });
  }, [franchiseState, lazyStatsCentral, statsLoadState]);

  const handleBack = useCallback(() => {
    setScreen(SCREENS.HUB);
  }, [setScreen]);

  useEffect(() => {
    if (statsCentralTab) {
      setTab(normalizeStatsMenu(statsCentralTab));
    }
  }, [statsCentralTab]);

  useEffect(() => {
    function onKeyDown(event) {
      if (
        event.target?.tagName === "INPUT" ||
        event.target?.tagName === "SELECT" ||
        event.target?.tagName === "TEXTAREA"
      ) {
        return;
      }

      if (event.key === "Escape") {
        handleBack();
      }

      if (event.key === "1") setTab("team_stats");
      if (event.key === "2") setTab("player_stats");
      if (event.key === "3") setTab("league_leaders");
    }

    window.addEventListener("keydown", onKeyDown);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [handleBack]);

  return (
    <div className="game-screen stats-central-screen">
      <StatsCentralStyles />
      <StatsCentralRedesignStyles />
      <StatsCentralStretchStyles />

      <main className="statscentral-shell register-ops">
        <header className="sc-terminal-header sc-hdr-v2">
          {null}
          <div className="sc-hdr-v2__brand">
            <button
              type="button"
              className="sc-back-link"
              onClick={handleBack}
              aria-label="Back to Hub"
            >
              <span aria-hidden="true">‹</span> Hub
            </button>
            <span className="sc-hdr-v2__divider" aria-hidden="true" />
            <div className="sc-terminal-title">
              <span className="sc-terminal-kicker">NHL League Intelligence</span>
              <strong>Stats Central</strong>
            </div>
          </div>

          <div className="sc-hdr-v2__controls">
            <nav className="sc-mode-rail sc-league-rail" aria-label="League">
              {[["nhl", "NHL"], ["ahl", "AHL"], ["echl", "ECHL"], ["europe", "Europe"]].map(([id, label]) => (
                <button key={id} type="button" className={league === id ? "is-active" : ""} onClick={() => chooseLeague(id)}>
                  {label}
                </button>
              ))}
            </nav>

            <nav className="sc-mode-rail sc-tabs-rail" aria-label="Stats Central modes">
              {TABS.filter((item) => league === "nhl" || AHL_TABS.includes(item.id)).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={tab === item.id ? "is-active" : ""}
                  onClick={() => setTab(item.id)}
                  title={item.label}
                >
                  {item.label}
                </button>
              ))}
            </nav>
          </div>
        </header>

        <section
          className={[
            "sc-content",
            tab === "team_stats" ? "is-team-stats" : "",
            tab === "player_stats" ? "is-player-stats" : "",
            tab === "league_leaders" ? "is-league-leaders" : "",
          ]
            .filter(Boolean)
            .join(" ")}
        >
          {league === "ahl" ? <AhlStatsPage tab={tab} franchiseState={franchiseState} /> : null}
          {league === "echl" ? <AhlStatsPage key="echl" tab={tab} franchiseState={franchiseState} echl /> : null}
          {league === "europe" ? <AhlStatsPage key="europe" tab={tab} franchiseState={franchiseState} euro /> : null}

          {league === "nhl" && tab === "team_stats" ? (
            <TeamStatsPage
              data={data}
              loadState={statsLoadState}
            />
          ) : null}

          {league === "nhl" && tab === "player_stats" ? (
            <PlayerStatsPage
              data={data}
              scope={scope}
              onScopeChange={setScope}
              loadState={statsLoadState}
            />
          ) : null}

          {league === "nhl" && tab === "league_leaders" ? (
            <LeagueLeadersPage data={data} />
          ) : null}
          {league === "nhl" && tab === "playoffs" ? <PlayoffStatsPage /> : null}
          {league === "nhl" && tab === "prospects" ? <ProspectLedgerPage /> : null}
          {league === "nhl" && tab === "summer" ? <SummerTourneysPage /> : null}
        </section>
      </main>
    </div>
  );
}


/* =========================================================
   AHL — same tables as NHL Stats Central, base stats only
========================================================= */
function AhlStatsPage({ tab, franchiseState, euro = false, echl = false }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  const [scope, setScope] = useState(euro ? "all" : "mine");
  const [euroLeague, setEuroLeagueState] = useState(() => {
    try {
      return window.sessionStorage.getItem("statsCentralEuroLeague") || "KHL";
    } catch {
      return "KHL";
    }
  });
  const setEuroLeague = (code) => {
    setEuroLeagueState(code);
    try {
      window.sessionStorage.setItem("statsCentralEuroLeague", code);
    } catch {
      /* per-viewer convenience only */
    }
  };
  const [pos, setPos] = useState("all");
  const [view, setView] = useState("skaters");
  const [sortKey, setSortKey] = useState("p");
  const [sortDir, setSortDir] = useState("desc");
  const [teamSort, setTeamSort] = useState({ key: "pts", dir: "desc" });
  const [dossierPlayer, setDossierPlayer] = useState(null);

  useEffect(() => {
    let active = true;
    (euro ? getEuropeLedger(euroLeague) : echl ? getEchlLedger() : getAhlLedger())
      .then((res) => { if (active) { setD(res || null); setErr(""); } })
      .catch((e) => { if (active) setErr(e?.message || (euro ? "European stats unavailable" : "AHL stats unavailable")); });
    return () => { active = false; };
  }, [franchiseState?.calendar_cursor, euro, echl, euroLeague]);

  const lgName = euro ? (d?.league_name || euroLeague) : echl ? "ECHL" : "AHL";
  if (!d) {
    return <div className="sc-tab-page"><div className="sc-empty">{err || `Loading ${euro ? "European" : "AHL"} stats…`}</div></div>;
  }

  const sortBy = (rows, key, dir) =>
    [...rows].sort((a, b) => {
      const av = a?.[key];
      const bv = b?.[key];
      if (typeof av === "string" || typeof bv === "string") {
        return String(av || "").localeCompare(String(bv || "")) * (dir === "desc" ? -1 : 1);
      }
      return ((Number(av) || 0) - (Number(bv) || 0)) * (dir === "desc" ? -1 : 1);
    });
  const col = (label, key, opts = {}) => ({
    label,
    key,
    sortKey: key,
    align: opts.left ? undefined : "right",
    className: opts.className,
    render: opts.render || ((row) => (row?.[key] ?? "—")),
    onClick: () => {
      if (sortKey === key) setSortDir(sortDir === "desc" ? "asc" : "desc");
      else { setSortKey(key); setSortDir(opts.left ? "asc" : "desc"); }
    },
  });
  const playerCell = (row) => (
    <PlayerNameCell player={{ ...row, id: row.player_id, position: row.pos }} teams={[]} franchiseState={franchiseState} />
  );
  const scoped = (rows) =>
    rows
      .filter((r) => (scope === "mine" ? r.user_org : scope === "signable" ? r.signable : true))
      .filter((r) => (pos === "all" ? true : pos === "f" ? r.pos === "F" : r.pos === "D"));

  const skaterCols = [
    { label: "#", key: "rank", className: "is-rank-col", render: (row) => (scoped(sortBy(d.skaters, sortKey, sortDir)).indexOf(row) + 1) || "—" },
    col("Player", "name", { left: true, className: "is-player-col", render: playerCell }),
    col("Team", "team", { left: true, className: "is-team-col" }),
    col("Age", "age", { className: "is-age-col" }),
    col("GP", "gp"),
    col("G", "g"),
    col("A", "a"),
    col("P", "p"),
    col("+/-", "pm"),
    col("PIM", "pim"),
    col("SOG", "sog"),
    col("P/GP", "ppg", { render: (r) => Number(r.ppg || 0).toFixed(2) }),
    col("TOI", "toi", { render: (r) => (r.toi ? formatClockFromMinutes(Number(r.toi)) : "—") }),
    ...(euro ? [col("NHLe/82", "nhle82", { render: (r) => (r.nhle82 != null ? r.nhle82 : "—") }), col("OVR", "ovr")] : []),
  ];
  const goalieCols = [
    col("Goalie", "name", { left: true, className: "is-player-col", render: playerCell }),
    col("Team", "team", { left: true, className: "is-team-col" }),
    col("Age", "age", { className: "is-age-col" }),
    col("GP", "gp"),
    col("W", "w"),
    col("L", "l"),
    col("OTL", "otl"),
    col("SV%", "sv_pct", { render: (r) => (r.sv_pct != null ? Number(r.sv_pct).toFixed(3).replace(/^0/, "") : "—") }),
    col("GAA", "gaa", { render: (r) => (r.gaa != null ? Number(r.gaa).toFixed(2) : "—") }),
    col("SO", "so"),
  ];
  const tcol = (label, key, opts = {}) => ({
    label,
    key,
    sortKey: key,
    align: opts.left ? undefined : "right",
    className: opts.className,
    render: opts.render || ((row) => (row?.[key] ?? "—")),
    onClick: () => setTeamSort((cur) => ({ key, dir: cur.key === key && cur.dir === "desc" ? "asc" : "desc" })),
  });
  const teamRows = sortBy(d.teams || [], teamSort.key, teamSort.dir);
  const teamCols = [
    { label: "#", key: "rank", className: "is-rank-col", render: (row) => (d.teams || []).indexOf(row) + 1 },
    tcol("Team", "name", { left: true, className: "is-player-col", render: (r) => <strong>{r.name}{r.parent_abbr ? <em style={{ marginLeft: 6, opacity: 0.6, fontStyle: "normal" }}>{r.parent_abbr}</em> : null}</strong> }),
    tcol("GP", "gp"), tcol("W", "w"), tcol("L", "l"), tcol("OTL", "otl"), tcol("PTS", "pts"),
    tcol("P%", "pts_pct", { render: (r) => Number(r.pts_pct || 0).toFixed(3).replace(/^0/, "") }),
    tcol("GF", "gf"), tcol("GA", "ga"), tcol("DIFF", "diff", { render: (r) => (r.diff > 0 ? `+${r.diff}` : r.diff) }),
    tcol("SF", "shots"), tcol("SA", "shots_against"),
    tcol("SH%", "sh_pct", { render: (r) => `${Number(r.sh_pct || 0).toFixed(1)}%` }),
    tcol("SV%", "sv_pct", { render: (r) => Number(r.sv_pct || 0).toFixed(3).replace(/^0/, "") }),
    tcol("L10", "last10", { left: true }), tcol("STRK", "streak", { left: true }),
  ];
  const mine = (d.teams || []).find((t) => t.user);
  const through = d.last_game_date ? `Through ${d.last_game_date}` : euro ? "Season starts Sept 15" : echl ? "Season starts Oct 17" : "Season starts Oct 10";
  const euroPicker = euro ? (
    <StatsChipGroup label="League" value={euroLeague} onChange={setEuroLeague} options={(d.leagues || []).map((x) => [x.code, x.name])} />
  ) : null;

  if (tab === "team_stats") {
    return (
      <div className="sc-tab-page">
        <section className="sc-overview-module">
          <header className="sc-player-table-header">
            <div>
              <span>{lgName} TEAM STATS</span>
              <strong>{mine ? `${mine.name}: ${mine.w}-${mine.l}-${mine.otl}, ${mine.pts} pts` : euro ? `${d.league_full || lgName} Standings` : `${lgName} Standings`}</strong>
              <em>{(d.teams || []).length} clubs · {euro && d.points_system === "3pt" ? "3 pts a regulation win · " : ""}{through}</em>
            </div>
            {euroPicker ? <div className="sc-overview-board-controls">{euroPicker}</div> : null}
          </header>
          <div className="sc-overview-table-fill">
            <DataTable
              columns={teamCols}
              rows={teamRows}
              sortKey={teamSort.key}
              sortDir={teamSort.dir}
              density="compact"
              tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-ahl-table sc-ahl-team-table"
              getRowId={(row) => row.team_id}
              rowClassName={(row) => (row.user ? "is-user-team" : "")}
              empty={`No ${lgName} games played yet.`}
            />
          </div>
        </section>
      </div>
    );
  }

  const skaters = scoped(sortBy(d.skaters || [], sortKey, sortDir));
  const goalies = scoped(sortBy(d.goalies || [], view === "goalies" ? sortKey : "w", view === "goalies" ? sortDir : "desc"));
  return (
    <div className="sc-tab-page">
      <section className="sc-overview-module sc-overview-scoring-leaders">
        <header className="sc-player-table-header">
          <div>
            <span>{tab === "league_leaders" ? `${lgName} LEADERS` : `${lgName} PLAYER STATS`}</span>
            <strong>{scope === "mine" ? `Our ${lgName} affiliate` : scope === "signable" ? "Signable by NHL clubs" : `All ${lgName}`}</strong>
            <em>
              {tab === "league_leaders"
                ? `Top ${Math.min(25, (view === "skaters" ? skaters : goalies).length)}`
                : `${(view === "skaters" ? skaters : goalies).length} players`} · {through}
            </em>
          </div>
          <div className="sc-overview-board-controls">
            {euroPicker}
            <StatsChipGroup
              label="Scope"
              value={scope}
              onChange={setScope}
              options={euro ? [["all", `All ${lgName}`], ["signable", "Signable by NHL"]] : [["mine", "Our affiliate"], ["all", `All ${lgName}`]]}
            />
            <StatsChipGroup
              label="Group"
              value={view}
              onChange={(v) => { setView(v); setSortKey(v === "goalies" ? "w" : "p"); setSortDir("desc"); }}
              options={[["skaters", "Skaters"], ["goalies", "Goalies"]]}
            />
            {view === "skaters" ? (
              <StatsChipGroup label="Position" value={pos} onChange={setPos} options={[["all", "All"], ["f", "Forwards"], ["d", "Defence"]]} />
            ) : null}
          </div>
        </header>
        <div className="sc-overview-table-fill">
          <DataTable
            columns={view === "skaters" ? skaterCols : goalieCols}
            rows={tab === "league_leaders" ? (view === "skaters" ? skaters : goalies).slice(0, 25) : view === "skaters" ? skaters : goalies}
            sortKey={sortKey}
            sortDir={sortDir}
            density="compact"
            tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table sc-ahl-table"
            getRowId={(row) => row.player_id}
            onRowClick={(row) => row?.player_id && setDossierPlayer(row)}
            empty={`No ${lgName} games played yet.`}
          />
        </div>
      </section>
      {dossierPlayer ? <StatsDossierHost player={dossierPlayer} onClose={() => setDossierPlayer(null)} /> : null}
    </div>
  );
}

function TeamStatsPage({ data, loadState }) {
  return (
    <div className="sc-team-menu-stack">
      <TeamTab
        data={data}
        loadState={loadState}
      />
    </div>
  );
}

function PlayerStatsPage({
  data,
  scope,
  onScopeChange,
  loadState,
}) {
  const [submenu, setSubmenu] = useState("overview");
  const [search, setSearch] = useState("");
  const [position, setPosition] = useState("all");
  const [teamFilter, setTeamFilter] = useState("all");
  const [minGp, setMinGp] = useState(scope === "league" ? 1 : 0);
  const [seasonScope, setSeasonScope] = useState("all");
  const [sortKey, setSortKey] = useState("pts");
  const [sortDir, setSortDir] = useState("desc");
  const [density, setDensity] = useState("compact");
  const [page, setPage] = useState(1);
  const [selectedPlayerId, setSelectedPlayerId] = useState("");
  const [dossierPlayer, setDossierPlayer] = useState(null);
  const [pinnedIds, setPinnedIds] = useState([]);
  const [compareLeftId, setCompareLeftId] = useState("");
  const [compareRightId, setCompareRightId] = useState("");
  const tablePageSize = useTablePageSize(scope, density);

  useEffect(() => {
    setPage(1);
  }, [tablePageSize, submenu]);

  const activeSkaters =
    scope === "league"
      ? data.skaters || []
      : data.userSkaters || [];

  const activeGoalies =
    scope === "league"
      ? data.goalies || []
      : data.userGoalies || [];

  const allActivePlayers = useMemo(
    () => [...activeSkaters, ...activeGoalies],
    [activeSkaters, activeGoalies]
  );

  const availableTeams = useMemo(() => {
    const map = new Map();

    allActivePlayers.forEach((player) => {
      const rawValue = firstPresent(
        player?.team_id,
        player?.team,
        player?.team_abbrev,
        player?.team_abbr,
        player?.team_name
      );
      const value = normalizeTeamIdentity(rawValue);

      if (!value || map.has(value)) return;

      map.set(value, {
        value,
        label: getPlayerTeamLabel(player),
      });
    });

    return [...map.values()].sort((a, b) =>
      a.label.localeCompare(b.label)
    );
  }, [allActivePlayers]);

  const availableSeasonScopes = useMemo(() => {
    const scopes = new Set();

    allActivePlayers.forEach((player) => {
      const value = safeString(
        firstPresent(
          player?.stat_scope,
          player?.season_scope,
          player?.scope
        ),
        ""
      )
        .trim()
        .toLowerCase();

      if (value) scopes.add(value);
    });

    return [...scopes];
  }, [allActivePlayers]);

  const filterState = useMemo(
    () => ({
      search,
      position,
      team: teamFilter,
      minGp,
      seasonScope,
    }),
    [search, position, teamFilter, minGp, seasonScope]
  );

  const filteredSkaters = useMemo(
    () =>
      activeSkaters.filter((player) =>
        playerMatchesScopeFilter(player, filterState)
      ),
    [activeSkaters, filterState]
  );

  const filteredGoalies = useMemo(
    () =>
      activeGoalies.filter((player) =>
        playerMatchesScopeFilter(player, {
          ...filterState,
          position: "all",
        })
      ),
    [activeGoalies, filterState]
  );

  const sortedSkaters = useMemo(
    () => sortRows(filteredSkaters, sortKey, sortDir),
    [filteredSkaters, sortKey, sortDir]
  );

  const sortedGoalies = useMemo(() => {
    const goalieSortKey = [
      "pts",
      "g",
      "a",
      "points_per_game",
      "points_per_60",
    ].includes(sortKey)
      ? "sv_pct"
      : sortKey;

    const goalieSortDir =
      ["gaa", "losses", "ga"].includes(goalieSortKey)
        ? sortDir
        : sortDir;

    return sortRows(filteredGoalies, goalieSortKey, goalieSortDir);
  }, [filteredGoalies, sortKey, sortDir]);

  const selectedPlayer =
    allActivePlayers.find(
      (player) =>
        String(player.player_id || player.id) ===
        String(selectedPlayerId)
    ) || null;

  const changeSort = useCallback(
    (key, preferredDirection = "desc") => {
      if (sortKey === key) {
        setSortDir((current) =>
          current === "desc" ? "asc" : "desc"
        );
        return;
      }

      setSortKey(key);
      setSortDir(preferredDirection);
    },
    [sortKey]
  );

  const resetFilters = useCallback(() => {
    setSearch("");
    setPosition("all");
    setTeamFilter("all");
    setMinGp(scope === "league" ? 1 : 0);
    setSeasonScope("all");
    setPage(1);
  }, [scope]);

  const togglePin = useCallback((player) => {
    const id = String(player?.player_id || player?.id || "");

    if (!id) return;

    setPinnedIds((current) => {
      if (current.includes(id)) {
        return current.filter((value) => value !== id);
      }

      return [...current, id].slice(-3);
    });
  }, []);

  const sendToCompare = useCallback((player) => {
    const id = String(player?.player_id || player?.id || "");

    if (!id) return;

    setCompareLeftId((currentLeft) => {
      if (!currentLeft || currentLeft === id) {
        return id;
      }

      setCompareRightId(id);
      return currentLeft;
    });

    setSubmenu("compare");
    setPage(1);
  }, []);

  useEffect(() => {
    setPage(1);
  }, [
    submenu,
    scope,
    search,
    position,
    teamFilter,
    minGp,
    seasonScope,
  ]);

  useEffect(() => {
    setMinGp(scope === "league" ? 1 : 0);
    setTeamFilter("all");
    setPosition("all");
    setSelectedPlayerId("");
  }, [scope]);

  // Early season: don't leave Min GP stuck above every player's GP (empty League table).
  useEffect(() => {
    if (scope !== "league" || !activeSkaters.length) return;
    const maxGp = activeSkaters.reduce(
      (max, player) => Math.max(max, safe(player?.gp, 0)),
      0
    );
    if (maxGp > 0 && minGp > maxGp) {
      setMinGp(Math.min(1, maxGp));
    }
  }, [scope, activeSkaters, minGp]);

  if (loadState === "loading" && !allActivePlayers.length) {
    return (
      <div className="sc-player-state-message">
        <strong>Loading player statistics</strong>
        <span>Preparing the game-ledger player database.</span>
      </div>
    );
  }

  if (loadState === "error" && !allActivePlayers.length) {
    return (
      <div className="sc-player-state-message is-error">
        <strong>Player statistics unavailable</strong>
        <span>The current franchise analytics payload could not be loaded.</span>
      </div>
    );
  }

  const showFilters = [
    "skaters",
    "goalies",
    "analytics",
    "special_teams",
  ].includes(submenu);

  return (
    <div
      className={[
        "sc-player-workspace",
        showFilters ? "has-filter-bar" : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <PlayerStatsWorkspaceHeader
        submenu={submenu}
        onSubmenuChange={(id) => {
          setSubmenu(id);
          setSortKey(id === "goalies" ? "sv_pct" : "pts");
          setSortDir("desc");
          setPage(1);
        }}
        scope={scope}
        onScopeChange={onScopeChange}
        search={search}
        onSearchChange={setSearch}
        skaterCount={filteredSkaters.length}
        goalieCount={filteredGoalies.length}
        pinnedCount={pinnedIds.length}
      />

      {showFilters ? (
        <PlayerFilterBar
          hidePositions={submenu === "goalies"}
          scope={scope}
          position={position}
          onPositionChange={setPosition}
          teamFilter={teamFilter}
          onTeamFilterChange={setTeamFilter}
          availableTeams={availableTeams}
          minGp={minGp}
          onMinGpChange={setMinGp}
          seasonScope={seasonScope}
          onSeasonScopeChange={setSeasonScope}
          availableSeasonScopes={availableSeasonScopes}
          density={density}
          onDensityChange={setDensity}
          onReset={resetFilters}
        />
      ) : null}

      <div className="sc-player-panel" data-sc-fill-panel>
        {submenu === "overview" ? (
          <PlayerOverviewTab
            data={data}
            scope={scope}
            players={activeSkaters}
            goalies={activeGoalies}
            pinnedIds={pinnedIds}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "skaters" ? (
          <PlayersTab
            players={sortedSkaters}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            pinnedIds={pinnedIds}
            onTogglePin={togglePin}
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "goalies" ? (
          <GoaliesTab
            goalies={sortedGoalies}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            pinnedIds={pinnedIds}
            onTogglePin={togglePin}
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "analytics" ? (
          <AdvancedTab
            players={sortedSkaters}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "special_teams" ? (
          <SpecialTeamsTab
            players={filteredSkaters}
            scope={scope}
            density={density}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "trends" ? (
          <TrendsTab
            data={data}
            players={activeSkaters}
            goalies={activeGoalies}
            games={data.recentGames}
            scope={scope}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
          />
        ) : null}

        {submenu === "compare" ? (
          <CompareTab
            players={activeSkaters}
            goalies={activeGoalies}
            leftId={compareLeftId}
            rightId={compareRightId}
            onLeftIdChange={setCompareLeftId}
            onRightIdChange={setCompareRightId}
            pinnedIds={pinnedIds}
          />
        ) : null}
      </div>

      {selectedPlayer ? (
        <PlayerDetailDrawer
          player={selectedPlayer}
          comparisonPool={allActivePlayers}
          scope={scope}
          isPinned={pinnedIds.includes(
            String(selectedPlayer.player_id || selectedPlayer.id)
          )}
          onClose={() => setSelectedPlayerId("")}
          onTogglePin={() => togglePin(selectedPlayer)}
          onCompare={() => sendToCompare(selectedPlayer)}
          onOpenDossier={() => setDossierPlayer(selectedPlayer)}
        />
      ) : null}
      {dossierPlayer ? (
        <StatsDossierHost
          player={dossierPlayer}
          onClose={() => setDossierPlayer(null)}
        />
      ) : null}
    </div>
  );
}

// NHL rows used to stop at the quick card; only the prospect ledger could open
// the full dossier. Same AnyPlayerDossier the ledger uses.
function StatsDossierHost({ player, onClose }) {
  const franchiseState = useFranchiseState();
  const id = String(player?.player_id || player?.id || "");
  if (!id) return null;
  return <AnyPlayerDossier playerId={id} seed={null} franchiseState={franchiseState} onClose={onClose} />;
}


function PlayerStatsWorkspaceHeader({
  submenu,
  onSubmenuChange,
  scope,
  onScopeChange,
  search,
  onSearchChange,
  skaterCount,
  goalieCount,
  pinnedCount,
}) {
  return (
    <header className="sc-player-header">
      <div className="sc-player-heading">
        <span>PLAYER STATS</span>
        <strong>
          {scope === "team"
            ? "My Team"
            : "League"}
        </strong>
        <em>
          {skaterCount} skaters · {goalieCount} goalies
          {pinnedCount ? ` · ${pinnedCount} pinned` : ""}
        </em>
      </div>

      <nav
        className="sc-player-subnav"
        aria-label="Player statistics submenu"
      >
        {PLAYER_SUBMENUS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={
              submenu === item.id ? "is-active" : ""
            }
            onClick={() =>
              onSubmenuChange(item.id)
            }
          >
            {item.label}
          </button>
        ))}
      </nav>

      <div className="sc-player-header-actions">
        <div
          className="sc-player-scope"
          aria-label="Player statistics scope"
        >
          <button
            type="button"
            className={
              scope === "team" ? "is-active" : ""
            }
            onClick={() =>
              onScopeChange("team")
            }
          >
            My Team
          </button>

          <button
            type="button"
            className={
              scope === "league" ? "is-active" : ""
            }
            onClick={() =>
              onScopeChange("league")
            }
          >
            League
          </button>
        </div>

        <label className="sc-player-search">
          <span aria-hidden="true">⌕</span>
          <input
            type="search"
            value={search}
            onChange={(event) =>
              onSearchChange(event.target.value)
            }
            placeholder="Search players"
            aria-label="Search players"
          />
        </label>
      </div>
    </header>
  );
}

function PlayerFilterBar({
  hidePositions = false,
  scope,
  position,
  onPositionChange,
  teamFilter,
  onTeamFilterChange,
  availableTeams,
  minGp,
  onMinGpChange,
  seasonScope,
  onSeasonScopeChange,
  availableSeasonScopes,
  density,
  onDensityChange,
  onReset,
}) {
  return (
    <section className="sc-player-filter-bar">
      <div className="sc-player-filter-group is-positions" hidden={hidePositions}>
        {[
          ["all", "All"],
          ["F", "F"],
          ["C", "C"],
          ["LW", "LW"],
          ["RW", "RW"],
          ["D", "D"],
        ].map(([value, label]) => (
          <button
            key={value}
            type="button"
            className={
              position === value ? "is-active" : ""
            }
            onClick={() =>
              onPositionChange(value)
            }
          >
            {label}
          </button>
        ))}
      </div>

      {scope === "league" ? (
        <select
          value={teamFilter}
          onChange={(event) =>
            onTeamFilterChange(
              event.target.value
            )
          }
          aria-label="Filter by team"
        >
          <option value="all">All Teams</option>
          {availableTeams.map((team) => (
            <option
              key={team.value}
              value={team.value}
            >
              {team.label}
            </option>
          ))}
        </select>
      ) : null}

      <label className="sc-player-min-gp">
        <span>Min GP</span>
        <input
          type="number"
          min="0"
          max="82"
          value={minGp}
          onChange={(event) =>
            onMinGpChange(
              Math.max(
                0,
                Number(event.target.value) || 0
              )
            )
          }
        />
      </label>

      {availableSeasonScopes.length ? (
        <select
          value={seasonScope}
          onChange={(event) =>
            onSeasonScopeChange(
              event.target.value
            )
          }
          aria-label="Filter by season scope"
        >
          <option value="all">All Games</option>
          {availableSeasonScopes.map((item) => (
            <option key={item} value={item}>
              {item
                .replace(/_/g, " ")
                .replace(/\b\w/g, (letter) =>
                  letter.toUpperCase()
                )}
            </option>
          ))}
        </select>
      ) : null}

      <div className="sc-player-density">
        <button
          type="button"
          className={
            density === "compact"
              ? "is-active"
              : ""
          }
          onClick={() =>
            onDensityChange("compact")
          }
        >
          Compact
        </button>

        <button
          type="button"
          className={
            density === "comfortable"
              ? "is-active"
              : ""
          }
          onClick={() =>
            onDensityChange("comfortable")
          }
        >
          Detailed
        </button>
      </div>

      <button
        type="button"
        className="sc-player-filter-reset"
        onClick={onReset}
      >
        Reset
      </button>
    </section>
  );
}

function PagedDataTable({
  columns,
  rows,
  page,
  onPageChange,
  pageSize,
  empty,
  ...tableProps
}) {
  const totalRows = rows?.length || 0;
  const totalPages = Math.max(
    1,
    Math.ceil(totalRows / pageSize)
  );
  const safePage = Math.min(
    Math.max(1, page),
    totalPages
  );
  const startIndex =
    (safePage - 1) * pageSize;
  const pageRows = (rows || []).slice(
    startIndex,
    startIndex + pageSize
  );
  const range = getVisibleRange(
    safePage,
    pageSize,
    totalRows
  );

  useEffect(() => {
    if (page !== safePage) {
      onPageChange(safePage);
    }
  }, [page, safePage, onPageChange]);

  return (
    <div className="sc-paged-table">
      <DataTable
        columns={columns}
        rows={pageRows}
        empty={empty}
        {...tableProps}
      />

      <footer className="sc-table-pagination">
        <span>
          {totalRows
            ? `${range.start}–${range.end} of ${totalRows}`
            : "0 results"}
        </span>

        <div>
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() =>
              onPageChange(safePage - 1)
            }
          >
            Previous
          </button>

          <strong>
            {safePage} / {totalPages}
          </strong>

          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() =>
              onPageChange(safePage + 1)
            }
          >
            Next
          </button>
        </div>
      </footer>
    </div>
  );
}

function PlayerRowActions({
  player,
  isPinned,
  onTogglePin,
  onCompare,
}) {
  return (
    <div className="sc-player-row-actions">
      <button
        type="button"
        className={isPinned ? "is-active" : ""}
        title={
          isPinned ? "Unpin player" : "Pin player"
        }
        aria-label={
          isPinned ? "Unpin player" : "Pin player"
        }
        onClick={(event) =>
          stopRowAction(event, onTogglePin)
        }
      >
        {isPinned ? "Pinned" : "Pin"}
      </button>

      <button
        type="button"
        title="Compare player"
        aria-label="Compare player"
        onClick={(event) =>
          stopRowAction(event, onCompare)
        }
      >
        Compare
      </button>
    </div>
  );
}

function fmtOverviewSavePct(value) {
  if (!hasRealPct(value)) return null;
  return fmtSavePct(value);
}

function fmtOverviewShPct(value) {
  if (!hasRealPct(value)) return null;
  return fmtPct(value, 1);
}

function getOverviewPlayoffLine(team = {}) {
  const value = firstPresent(
    team.playoff_position,
    team.playoff_spot,
    team.playoff_status,
    team.clinched_playoff_spot === true ? "Clinched" : null,
    team.in_playoffs === true ? "In playoffs" : null
  );
  if (value === null || value === undefined || value === "") return "";
  if (typeof value === "boolean") return value ? "Playoff spot" : "";
  return String(value);
}




function useOverviewFillLayout(mainGridRef) {
  const [mainGridHeight, setMainGridHeight] = useState(null);

  useLayoutEffect(() => {
    const grid = mainGridRef.current;
    if (!grid) return undefined;

    const measure = () => {
      const shell = grid.closest(".statscentral-shell");
      const shellRect = shell?.getBoundingClientRect();
      const gridTop = grid.getBoundingClientRect().top;
      const anchorBottom = shellRect?.bottom ?? window.innerHeight;
      const shellPaddingBottom = shell
        ? parseFloat(window.getComputedStyle(shell).paddingBottom) || 0
        : 0;
      const next = Math.max(
        320,
        Math.floor(anchorBottom - gridTop - shellPaddingBottom - 4)
      );

      setMainGridHeight((current) => (current === next ? current : next));
    };

    measure();
    const raf1 = requestAnimationFrame(() => {
      measure();
      requestAnimationFrame(measure);
    });

    const ro =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(measure) : null;
    ro?.observe(grid);
    const shell = grid.closest(".statscentral-shell");
    if (shell) ro?.observe(shell);
    const chrome = grid
      .closest(".sc-player-overview")
      ?.querySelector(".sc-player-overview__chrome");
    if (chrome) ro?.observe(chrome);

    window.addEventListener("resize", measure);
    window.visualViewport?.addEventListener("resize", measure);

    return () => {
      cancelAnimationFrame(raf1);
      ro?.disconnect();
      window.removeEventListener("resize", measure);
      window.visualViewport?.removeEventListener("resize", measure);
    };
  }, [mainGridRef]);

  return mainGridHeight;
}

function PlayerOverviewTab({
  data,
  scope,
  players,
  goalies,
  onSelectPlayer,
}) {
  const teams = data?.teams || [];
  const franchiseState = data?.franchiseState || null;
  const team = data?.team || {};
  const teamInfo = data?.teamInfo || {};
  const totalTeams =
    team.total_league_teams || teams.length || 32;

  const [posFilter, setPosFilter] = useState("all");
  const [sortKey, setSortKey] = useState("pts");
  const [sortDir, setSortDir] = useState("desc");
  const [sortPreset, setSortPreset] = useState("points");
  const overviewRef = useRef(null);
  const mainGridRef = useRef(null);
  const mainGridHeight = useOverviewFillLayout(mainGridRef);

  const skaters = useMemo(() => {
    const pool =
      Array.isArray(data?.userSkaters) && data.userSkaters.length
        ? data.userSkaters
        : Array.isArray(players)
          ? players
          : [];
    return pool.filter((row) => !isGoalieRow(row));
  }, [data?.userSkaters, players]);

  const goaliePool = useMemo(() => {
    if (Array.isArray(data?.userGoalies) && data.userGoalies.length) {
      return data.userGoalies;
    }
    return Array.isArray(goalies) ? goalies : [];
  }, [data?.userGoalies, goalies]);

  const filteredSkaters = useMemo(() => {
    if (posFilter === "f") return skaters.filter((row) => isForwardRow(row));
    if (posFilter === "d") return skaters.filter((row) => isDefenseRow(row));
    return skaters;
  }, [skaters, posFilter]);

  const sortedSkaters = useMemo(() => {
    if (sortKey === "toi_avg") {
      const dir = sortDir === "asc" ? 1 : -1;
      return [...filteredSkaters].sort(
        (a, b) =>
          (getAverageTOIMinutes(a) - getAverageTOIMinutes(b)) * dir
      );
    }
    if (sortKey === "overall") {
      const dir = sortDir === "asc" ? 1 : -1;
      return [...filteredSkaters].sort(
        (a, b) =>
          (getUniversalOverall(a) - getUniversalOverall(b)) * dir
      );
    }
    return sortRows(filteredSkaters, sortKey, sortDir);
  }, [filteredSkaters, sortKey, sortDir]);

  const changeSort = useCallback((key, forcedDir) => {
    setSortPreset("");
    setSortKey((prevKey) => {
      if (forcedDir) {
        setSortDir(forcedDir);
        return key;
      }
      if (prevKey === key) {
        setSortDir((prevDir) => (prevDir === "desc" ? "asc" : "desc"));
        return key;
      }
      setSortDir("desc");
      return key;
    });
  }, []);

  const applySortPreset = useCallback((preset) => {
    setSortPreset(preset);
    if (preset === "points") {
      setSortKey("pts");
      setSortDir("desc");
    } else if (preset === "goals") {
      setSortKey("g");
      setSortDir("desc");
    } else if (preset === "rate") {
      setSortKey("points_per_game");
      setSortDir("desc");
    }
  }, []);

  const topPoints = topBy(skaters, (player) => player.pts);
  const topGoals = topBy(skaters, (player) => player.g);
  const topAssists = topBy(skaters, (player) => player.a);
  const topPpg = topBy(skaters, (player) =>
    safe(player.gp, 0) >= 5 ? perGame(player.pts, player.gp) : -999
  );
  const topToi = topBy(
    skaters.filter((row) => isDefenseRow(row) || getAverageTOIMinutes(row) > 0),
    (player) =>
      isDefenseRow(player)
        ? getAverageTOIMinutes(player) + 0.01
        : getAverageTOIMinutes(player)
  );
  const topGoalie = topBy(goaliePool, (goalie) =>
    hasRealNumber(goalie.gsax)
      ? goalie.gsax
      : normalizePct(goalie.sv_pct, 0)
  );

  const headerTeam = {
    ...team,
    ...teamInfo,
    name: teamNameFromInfo(teamInfo, team.name || "Franchise"),
    team_logo_src:
      team.team_logo_src ||
      teamInfo.team_logo_src ||
      getTeamLogoSrc(team) ||
      getTeamLogoSrc(teamInfo),
  };

  const columns = [
    {
      label: "#",
      key: "rank",
      className: "is-rank-col",
      render: (row) => {
        const index = sortedSkaters.findIndex(
          (entry) =>
            String(entry.player_id || entry.id) ===
            String(row.player_id || row.id)
        );
        return index >= 0 ? index + 1 : "—";
      },
    },
    {
      label: "Player",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          teams={teams}
          franchiseState={franchiseState}
        />
      ),
      onClick: () => changeSort("name", "asc"),
    },
    {
      label: "GP",
      sortKey: "gp",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.gp)} />,
      onClick: () => changeSort("gp"),
    },
    {
      label: "G",
      sortKey: "g",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.g)}
          tone={getMetricTone("g", perGame(row.g, row.gp), row)}
        />
      ),
      onClick: () => changeSort("g"),
    },
    {
      label: "A",
      sortKey: "a",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.a)} />,
      onClick: () => changeSort("a"),
    },
    {
      label: "PTS",
      sortKey: "pts",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.pts)}
          tone={getMetricTone("pts", perGame(row.pts, row.gp), row)}
        />
      ),
      onClick: () => changeSort("pts"),
    },
    {
      label: "+/-",
      sortKey: "plus_minus",
      align: "right",
      render: (row) => {
        const pm = firstPresent(row.plus_minus, row.pm, row.plusMinus);
        const n =
          pm !== undefined && pm !== null && pm !== ""
            ? safeInt(pm, 0)
            : null;
        return (
          <SkaterStatCell
            value={n != null ? formatSigned(n, 0) : "—"}
          />
        );
      },
      onClick: () => changeSort("plus_minus"),
    },
    {
      label: "P/GP",
      sortKey: "points_per_game",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeTwo(
            safe(row.gp, 0) > 0
              ? perGame(row.pts, row.gp)
              : row.points_per_game
          )}
        />
      ),
      onClick: () => changeSort("points_per_game"),
    },
    {
      label: "SOG",
      sortKey: "sog",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.sog)} />,
      onClick: () => changeSort("sog"),
    },
    {
      label: "SH%",
      sortKey: "shooting_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            fmtOverviewShPct(firstPresent(row.shooting_pct, row.sh_pct)) || "—"
          }
        />
      ),
      onClick: () => changeSort("shooting_pct"),
    },
    {
      label: "TOI/GP",
      sortKey: "toi_avg",
      align: "right",
      render: (row) => <SkaterStatCell value={formatSmallTOI(row)} />,
      onClick: () => changeSort("toi_avg"),
    },
    {
      label: "OVR",
      sortKey: "overall",
      align: "right",
      render: (row) => {
        const ovr = getUniversalOverall(row);
        return <SkaterStatCell value={ovr > 0 ? fmtZero(ovr) : "—"} />;
      },
      onClick: () => changeSort("overall"),
    },
  ];

  return (
    <div className="sc-player-overview" ref={overviewRef}>
      <div className="sc-player-overview__chrome">
        <OverviewTeamSnapshotHeader
          team={headerTeam}
          totalTeams={totalTeams}
          skaterCount={skaters.length}
          goalieCount={goaliePool.length}
          scope={scope}
        />

        <section className="sc-goalie-summary-row sc-overview-featured-row">
          <OverviewFeaturedLeaderCard
            eyebrow="Scoring"
            player={topPoints}
            primaryLabel="PTS"
            primaryValue={topPoints ? fmtZero(topPoints.pts) : "—"}
            onSelectPlayer={onSelectPlayer}
          />

          <OverviewFeaturedLeaderCard
            eyebrow="Goals"
            player={topGoals}
            primaryLabel="G"
            primaryValue={topGoals ? fmtZero(topGoals.g) : "—"}
            onSelectPlayer={onSelectPlayer}
          />

          <OverviewFeaturedLeaderCard
            eyebrow="Assists"
            player={topAssists}
            primaryLabel="A"
            primaryValue={topAssists ? fmtZero(topAssists.a) : "—"}
            onSelectPlayer={onSelectPlayer}
          />

          <OverviewFeaturedLeaderCard
            eyebrow="Rate"
            player={topPpg}
            primaryLabel="P/GP"
            primaryValue={
              topPpg
                ? fmtMaybeTwo(perGame(topPpg.pts, topPpg.gp))
                : "—"
            }
            onSelectPlayer={onSelectPlayer}
          />

          <OverviewFeaturedLeaderCard
            eyebrow="TOI"
            player={topToi}
            primaryLabel="TOI"
            primaryValue={topToi ? formatSmallTOI(topToi) : "—"}
            onSelectPlayer={onSelectPlayer}
          />

          <OverviewFeaturedLeaderCard
            eyebrow="Goalie"
            player={topGoalie}
            primaryLabel={
              topGoalie && hasRealNumber(topGoalie.gsax) ? "GSAx" : "SV%"
            }
            primaryValue={
              topGoalie
                ? hasRealNumber(topGoalie.gsax)
                  ? fmtMaybeOne(topGoalie.gsax)
                  : fmtOverviewSavePct(topGoalie.sv_pct) || "—"
                : "—"
            }
            onSelectPlayer={onSelectPlayer}
          />
        </section>
      </div>

      <section
        ref={mainGridRef}
        className="sc-overview-board-shell"
        style={
          mainGridHeight
            ? {
                height: mainGridHeight,
                minHeight: mainGridHeight,
                maxHeight: mainGridHeight,
                flex: "0 0 auto",
              }
            : undefined
        }
      >
        <OverviewScoringLeadersPanel
          rows={sortedSkaters}
          columns={columns}
          sortKey={sortKey}
          sortDir={sortDir}
          posFilter={posFilter}
          sortPreset={sortPreset}
          onPosFilter={setPosFilter}
          onSortPreset={applySortPreset}
          onSelectPlayer={onSelectPlayer}
          scope={scope}
        />
      </section>
    </div>
  );
}

function OverviewTeamSnapshotHeader({
  team = {},
  totalTeams = 32,
  skaterCount = 0,
  goalieCount = 0,
  scope = "team",
}) {
  const recordText =
    team.wins != null || team.losses != null
      ? `${safe(team.wins, 0)}-${safe(team.losses, 0)}-${safe(team.otl, 0)}`
      : "";
  const playoffLine = getOverviewPlayoffLine(team);
  const chips = [
    team.gp > 0 ? { label: "GP", value: fmtZero(team.gp) } : null,
    recordText ? { label: "Record", value: recordText } : null,
    team.points != null ? { label: "PTS", value: fmtZero(team.points) } : null,
    team.league_rank > 0
      ? {
          label: "League",
          value: formatLeagueRank(team.league_rank, totalTeams),
        }
      : null,
    team.division_rank > 0
      ? { label: "Division", value: `#${team.division_rank}` }
      : null,
    team.conference_rank > 0
      ? { label: "Conference", value: `#${team.conference_rank}` }
      : null,
    hasRealNumber(team.goal_diff)
      ? { label: "Diff", value: formatSigned(team.goal_diff) }
      : null,
    playoffLine ? { label: "Playoffs", value: playoffLine } : null,
  ].filter(Boolean);

  return (
    <header className="sc-player-table-header sc-overview-team-header">
      <div>
        <span>
          {scope === "team" ? "TEAM SNAPSHOT" : "FRANCHISE CONTEXT"}
        </span>
        <strong className="sc-overview-team-title">
          <TeamLogoMark team={team} />
          {teamDisplayLabel(team)}
        </strong>
        <em>
          {skaterCount} skaters · {goalieCount} goalies
          {team.division ? ` · ${team.division}` : ""}
          {team.conference ? ` · ${team.conference}` : ""}
        </em>
      </div>

      {chips.length ? (
        <div className="sc-overview-team-header-chips">
          {chips.slice(0, 5).map((chip) => (
            <div key={`${chip.label}-${chip.value}`}>
              <span>{chip.label}</span>
              <strong>{chip.value}</strong>
            </div>
          ))}
        </div>
      ) : null}
    </header>
  );
}

function OverviewFeaturedLeaderCard({
  eyebrow,
  player,
  primaryLabel,
  primaryValue,
  onSelectPlayer,
}) {
  return (
    <button
      type="button"
      disabled={!player}
      onClick={() => player && onSelectPlayer(player)}
      className="sc-leader-card-face"
    >
      {player ? (
        <PlayerHeadshot player={player} size="md" className="sc-leader-card-face__shot" style={{ "--size": "var(--scx-leader-face, 56px)" }} showFlag={false} preferPhoto />
      ) : null}
      <span>{eyebrow}</span>
      <strong>{player?.name || "—"}</strong>
      <em>{player ? `${primaryValue} ${primaryLabel}` : "—"}</em>
    </button>
  );
}


function StatsChipGroup({ label, value, onChange, options }) {
  return (
    <div className="sc-column-preset-toggle" role="group" aria-label={label}>
      {options.map(([id, text]) => (
        <button
          key={id}
          type="button"
          className={value === id ? "is-active" : ""}
          onClick={() => onChange(id)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

function OverviewScoringLeadersPanel({
  rows,
  columns,
  sortKey,
  sortDir,
  posFilter,
  sortPreset,
  onPosFilter,
  onSortPreset,
  onSelectPlayer,
  scope = "team",
}) {
  return (
    <section className="sc-overview-module sc-overview-scoring-leaders">
      <header className="sc-player-table-header">
        <div>
          <span>SCORING LEADERS</span>
          <strong>
            Roster Performance
          </strong>
          <em>{rows.length} results · sorted by {String(sortKey).toUpperCase()}</em>
        </div>
        <div className="sc-overview-board-controls">
          <StatsChipGroup
            label="Position filter"
            value={posFilter}
            onChange={onPosFilter}
            options={[
              ["all", "All"],
              ["f", "Forwards"],
              ["d", "Defence"],
            ]}
          />
          <StatsChipGroup
            label="Sort presets"
            value={sortPreset}
            onChange={onSortPreset}
            options={[
              ["points", "Points"],
              ["goals", "Goals"],
              ["rate", "Rate"],
            ]}
          />
        </div>
      </header>

      <div className="sc-overview-table-fill">
        <DataTable
          columns={columns}
          rows={rows}
          sortKey={sortKey}
          sortDir={sortDir}
          density="compact"
          tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table"
          getRowId={(row) => row.player_id || row.id}
          onRowClick={onSelectPlayer}
          empty="No skater scoring rows match the current filters."
        />
      </div>
    </section>
  );
}




function PlayerDetailDrawer({
  player,
  comparisonPool,
  scope,
  isPinned,
  onClose,
  onTogglePin,
  onCompare,
  onOpenDossier,
}) {
  const isGoalie =
    normalizePosition(player.position) === "G";

  const percentileRows = isGoalie
    ? [
        ["SV%", "sv_pct", "desc"],
        ["GAA", "gaa", "asc"],
        ["Goals saved above expected", "gsax", "desc"],
        ["WAR", "war", "desc"],
      ]
    : [
        ["PTS", "pts", "desc"],
        ["P/GP", "points_per_game", "desc"],
        ["x Goal Share", "xgf_pct", "desc"],
        ["WAR", "war", "desc"],
      ];

  return (
    <aside
      className="sc-player-drawer"
      aria-label={`${player.name} details`}
    >
      <button
        type="button"
        className="sc-player-drawer-close"
        onClick={onClose}
        aria-label="Close player details"
      >
        ×
      </button>

      <div className="sc-player-drawer-identity">
        <PlayerAvatar player={player} />

        <div>
          <span>
            {scope === "league"
              ? getPlayerTeamLabel(player)
              : player.position}
          </span>
          <h2>{player.name}</h2>
          <p>
            {player.position}
            {player.age
              ? ` · ${player.age} years`
              : ""}
            {player.role_label
              ? ` · ${player.role_label}`
              : ""}
          </p>
        </div>
      </div>

      <div className="sc-player-drawer-actions">
        <button
          type="button"
          className={
            isPinned ? "is-active" : ""
          }
          onClick={onTogglePin}
        >
          {isPinned ? "Pinned" : "Pin"}
        </button>

        <button
          type="button"
          onClick={onCompare}
        >
          Compare
        </button>

        {onOpenDossier ? (
          <button
            type="button"
            className="is-primary"
            onClick={onOpenDossier}
          >
            Full dossier
          </button>
        ) : null}
      </div>

      <div className="sc-player-drawer-metrics">
        {isGoalie ? (
          <>
            <DrawerMetric
              label="GP"
              value={fmtZero(player.gp)}
            />
            <DrawerMetric
              label="SV%"
              value={fmtSavePct(
                player.sv_pct
              )}
            />
            <DrawerMetric
              label="GAA"
              value={fmtTwo(player.gaa)}
            />
            <DrawerMetric
              label="Goals saved above expected"
              value={fmtMaybeOne(
                player.gsax
              )}
            />
            <DrawerMetric
              label="QS%"
              value={fmtMaybePct(
                player.quality_start_pct
              )}
            />
            <DrawerMetric
              label="WAR"
              value={fmtMaybeTwo(player.war)}
            />
          </>
        ) : (
          <>
            <DrawerMetric
              label="GP"
              value={fmtZero(player.gp)}
            />
            <DrawerMetric
              label="PTS"
              value={fmtZero(player.pts)}
            />
            <DrawerMetric
              label="P/GP"
              value={fmtTwo(
                player.points_per_game
              )}
            />
            <DrawerMetric
              label="TOI/GP"
              value={formatSmallTOI(player)}
            />
            <DrawerMetric
              label="x Goal Share"
              value={fmtMaybePct(
                player.xgf_pct
              )}
            />
            <DrawerMetric
              label="WAR"
              value={fmtMaybeTwo(player.war)}
            />
          </>
        )}
      </div>

      <section className="sc-player-drawer-percentiles">
        <header>
          <span>Scope Percentiles</span>
          <strong>
            {comparisonPool.length} players
          </strong>
        </header>

        {percentileRows.map(
          ([label, key, direction]) => {
            const percentile =
              getPlayerPercentile(
                comparisonPool,
                player,
                key,
                direction
              );

            return (
              <div key={key}>
                <span>{label}</span>
                <div>
                  <i
                    style={{
                      width: `${
                        percentile || 0
                      }%`,
                    }}
                  />
                </div>
                <strong>
                  {percentile === null
                    ? "—"
                    : `${percentile}th`}
                </strong>
              </div>
            );
          }
        )}
      </section>
    </aside>
  );
}

function DrawerMetric({ label, value }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function SpecialTeamsTab({
  players,
  scope,
  density,
  selectedPlayerId,
  onSelectPlayer,
  onComparePlayer,
}) {
  const ppRows = useMemo(
    () =>
      [...players]
        .filter(
          (player) =>
            safe(player.pp_toi_sec, 0) > 0 ||
            safe(player.pp_points, 0) > 0
        )
        .sort((a, b) => {
          const pointDifference =
            safe(b.pp_points, 0) -
            safe(a.pp_points, 0);

          if (pointDifference !== 0) {
            return pointDifference;
          }

          return (
            safe(b.pp_toi_sec, 0) -
            safe(a.pp_toi_sec, 0)
          );
        })
        .slice(0, scope === "league" ? 16 : 10),
    [players, scope]
  );

  const pkRows = useMemo(
    () =>
      [...players]
        .filter(
          (player) =>
            safe(player.pk_toi_sec, 0) > 0 ||
            safe(player.sh_points, 0) > 0
        )
        .sort(
          (a, b) =>
            safe(b.pk_toi_sec, 0) -
            safe(a.pk_toi_sec, 0)
        )
        .slice(0, scope === "league" ? 16 : 10),
    [players, scope]
  );

  const actionColumn = {
    label: "",
    key: "actions",
    className: "is-actions-col",
    render: (row) => (
      <button
        type="button"
        className="sc-inline-compare"
        onClick={(event) =>
          stopRowAction(event, () =>
            onComparePlayer(row)
          )
        }
      >
        Compare
      </button>
    ),
  };

  const ppColumns = [
    {
      label: "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
    },
    {
      label: "GP",
      key: "gp",
      align: "right",
    },
    {
      label: "PP PTS",
      align: "right",
      render: (row) =>
        fmtZero(row.pp_points),
    },
    {
      label: "PPG",
      align: "right",
      render: (row) => fmtZero(row.ppg),
    },
    {
      label: "PPA",
      align: "right",
      render: (row) => fmtZero(row.ppa),
    },
    {
      label: "PP TOI/GP",
      align: "right",
      render: (row) =>
        formatTOISplit(
          row.pp_toi_sec,
          row.gp
        ),
    },
    actionColumn,
  ];

  const pkColumns = [
    {
      label: "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
    },
    {
      label: "GP",
      key: "gp",
      align: "right",
    },
    {
      label: "PK TOI/GP",
      align: "right",
      render: (row) =>
        formatTOISplit(
          row.pk_toi_sec,
          row.gp
        ),
    },
    {
      label: "SHP",
      align: "right",
      render: (row) =>
        fmtZero(row.sh_points),
    },
    {
      label: "BLK",
      align: "right",
      render: (row) => fmtZero(row.blk),
    },
    {
      label: "TAK",
      align: "right",
      render: (row) =>
        fmtZero(row.takeaways),
    },
    actionColumn,
  ];

  return (
    <div className="sc-special-teams-page">
      <section className="sc-special-team-panel">
        <header>
          <span>POWER PLAY</span>
          <strong>Man-Advantage Production</strong>
          <em>{ppRows.length} qualified</em>
        </header>

        <DataTable
          columns={ppColumns}
          rows={ppRows}
          density={density}
          selectedRowId={selectedPlayerId}
          onRowClick={onSelectPlayer}
          empty="No power-play usage has been recorded."
        />
      </section>

      <section className="sc-special-team-panel">
        <header>
          <span>PENALTY KILL</span>
          <strong>Short-Handed Usage</strong>
          <em>{pkRows.length} qualified</em>
        </header>

        <DataTable
          columns={pkColumns}
          rows={pkRows}
          density={density}
          selectedRowId={selectedPlayerId}
          onRowClick={onSelectPlayer}
          empty="No penalty-kill usage has been recorded."
        />
      </section>
    </div>
  );
}


function LeagueLeadersPage({ data }) {
  const [view, setView] = useState("leaders");

  return (
    <div className="sc-league-leaders-workspace">
      <header className="sc-league-leaders-header">
        <div>
          <span>LEAGUE CENTRAL</span>
          <strong>
            {view === "leaders"
              ? "Category leaders"
              : "Award races"}
          </strong>
        </div>

        <nav aria-label="League leaders submenu">
          {LEAGUE_LEADER_VIEWS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={view === item.id ? "is-active" : ""}
              onClick={() => setView(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      <div className="sc-league-leaders-panel">
        {view === "leaders" ? (
          <LeadersTab data={data} />
        ) : (
          <AwardsTab data={data} />
        )}
      </div>
    </div>
  );
}


/* =========================================================
   SMALL REUSABLE COMPONENTS
========================================================= */

function StatCard({ label, value, sub, rank, tone = "", warning = "" }) {
  return (
    <article className={`sc-stat-card ${tone ? `is-${tone}` : ""} ${warning ? "has-warning" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      {rank ? <b>{rank}</b> : null}
      {sub ? <em>{sub}</em> : null}
      {warning ? <i>{warning}</i> : null}
    </article>
  );
}
function Section({ eyebrow, title, right, children, className = "" }) {
  return (
    <section className={`sc-section ${className}`}>
      <header className="sc-section-head">
        <div>
          {eyebrow ? <p>{eyebrow}</p> : null}
          <h2>{title}</h2>
        </div>
        {right ? <div className="sc-section-right">{right}</div> : null}
      </header>

      <div className="sc-section-body">
        {children}
      </div>
    </section>
  );
}

function Pill({ children, tone = "" }) {
  return (
    <span className={`sc-pill ${tone ? `is-${tone}` : ""}`}>
      {children}
    </span>
  );
}

function PlayerAvatar({
  player,
  small = false,
  large = false,
  teams = [],
  franchiseState = null,
}) {
  const pos = normalizePosition(firstPresent(player?.position, player?.pos, "F"));
  const logoSrc =
    player?.team_logo_src ||
    getPlayerTeamLogoSrc(player, teams, franchiseState || undefined);
  const portraitSize = large ? "96px" : small ? "52px" : "72px";

  return (
    <div
      className={`sc-avatar sc-avatar--headshot ${small ? "is-small" : ""} ${large ? "is-large" : ""}`}
      title={playerName(player)}
    >
      <PlayerHeadshot
        player={{ ...player, position: player?.position || player?.pos || pos }}
        size={small ? "sm" : large ? "xl" : "lg"}
        className="sc-avatar-player-headshot"
        style={{ "--size": portraitSize }}
        preferPhoto
      />
      {logoSrc ? (
        <i className="sc-avatar-team-logo" title={String(player?.team_name || player?.team_id || player?.team || "")}>
          <img src={logoSrc} alt="" />
        </i>
      ) : null}
    </div>
  );
}

function PlayerNameCell({
  player,
  teams = [],
  franchiseState = null,
}) {
  const logoSrc =
    player?.team_logo_src ||
    getPlayerTeamLogoSrc(
      player,
      teams,
      franchiseState || undefined
    );

  const overall = getPlayerOverall(player);
  const baseOverall = getBaseOverall(player) || overall;
  const overallDrop = getOverallDrop(player);
  const position = normalizePosition(
    firstPresent(player?.position, player?.pos, "F")
  );
  const positionLabel = getPositionFullName(position);
  const jersey = firstPresent(player?.jersey_number, player?.number, player?.sweater);

  return (
    <div className="sc-name-cell sc-player-name-cell-simple">
      <div className="sc-player-face" title={getPlayerTeamLabel(player)}>
        <PlayerHeadshot
          player={{ ...player, position: player?.position || player?.pos || position }}
          size="sm"
          className="sc-player-face__shot"
          style={{ "--size": "var(--scx-face, 44px)" }}
          showFlag={false}
          preferPhoto
        />
        {logoSrc ? (
          <i className="sc-player-face__logo">
            <img src={logoSrc} alt="" />
          </i>
        ) : null}
      </div>

      <div className="sc-player-name-copy">
        <strong>{player?.name || "Unknown Player"}</strong>

        <span className="sc-player-meta-inline">
          <em
            className="sc-player-pos-inline"
            title={positionLabel}
            aria-label={positionLabel}
          >
            {position}
          </em>
          {jersey ? (
            <em className="sc-player-num-inline">#{jersey}</em>
          ) : null}

          {overall > 0 ? (
            <em
              className={`sc-player-ovr-inline${overallDrop >= 1 ? " is-dropped" : ""}`}
              title={getOverallTooltip(player)}
              aria-label={getOverallTooltip(player)}
            >
              {fmtZero(overall)}
              {getOverallModifierBadge(player) ? (
                <span className="sc-player-ovr-drop" title={getOverallModifierBadge(player)}>
                  {getOverallModifierBadge(player)}
                </span>
              ) : overallDrop >= 1 ? (
                <span className="sc-player-ovr-drop" title={`Down ${overallDrop} from base ${baseOverall}`}>
                  ↓{overallDrop}
                </span>
              ) : null}
            </em>
          ) : null}
        </span>
      </div>
    </div>
  );
}

function teamDisplayLabel(team) {
  const abbrev = pickString(team?.abbrev, team?.team_abbrev, team?.team_abbr);
  const name = String(team?.name || team?.team_name || "").trim();
  if (name && !/^\d+$/.test(name)) return name;
  return abbrev || String(team?.team_id || team?.id || "Team");
}

function TeamLogoMark({ team, size = "small" }) {
  const logoSrc = team?.team_logo_src || getTeamLogoSrc(team);
  const label = teamDisplayLabel(team);
  const abbrev = pickString(
    team?.abbrev,
    team?.team_abbrev,
    team?.team_abbr,
    team?.team_id
  );

  const sizeClass =
    size === "large"
      ? "is-large"
      : size === "table"
        ? "is-table"
        : "is-small";

  if (logoSrc) {
    return (
      <div
        className={`sc-team-logo-mark sc-team-logo-mark--logo ${sizeClass}`}
        title={label}
      >
        <img src={logoSrc} alt="" />
      </div>
    );
  }

  return (
    <div
      className={`sc-team-logo-mark sc-team-logo-mark--fallback ${sizeClass}`}
      title={label}
    >
      {String(abbrev || "TM")
        .slice(0, 3)
        .toUpperCase()}
    </div>
  );
}

function TeamNameCell({
  team,
  isUser = false,
  overallLeagueRank = 0,
}) {
  const label = teamDisplayLabel(team);

  const subtitle =
    team?.division && team?.division !== "League"
      ? `${team.division}${team?.conference ? ` · ${team.conference}` : ""}`
      : pickString(
          team?.team_abbrev,
          team?.abbrev,
          team?.team_id,
          "League"
        );

  return (
    <div
      className={`sc-name-cell sc-team-name-cell ${
        isUser ? "is-user-team" : ""
      }`}
    >
      <TeamLogoMark team={team} size="table" />

      <div className="sc-team-name-copy">
        <div className="sc-team-name-line">
          <strong>{label}</strong>

          {isUser ? (
            <em className="sc-my-team-tag">MY TEAM</em>
          ) : null}
        </div>

        <TeamIdentityTag
          teamId={team?.team_id ?? team?.id}
          abbr={team?.team_abbrev || team?.abbrev}
          name={label}
          compact
        />

        {overallLeagueRank > 0 ? (
          <small
            className={`sc-team-standings-chip ${podiumTone(overallLeagueRank, 32)}`}
            title="League standings rank (points, then NHL tiebreakers)"
          >
            Standings <b>{ordinal(overallLeagueRank)}</b>
          </small>
        ) : null}

        <span>{subtitle}</span>
      </div>
    </div>
  );
}



const COLUMN_FULL_NAMES = Object.freeze({
  RK: "Rank",
  Team: "Team",
  Player: "Player",
  Goalie: "Goalie",

  GP: "Games Played",
  GS: "Games Started",
  W: "Wins",
  L: "Losses",
  OTL: "Overtime Losses",
  PTS: "Points",
  "PTS%": "Points Percentage",
  DIFF: "Goal Differential",

  GF: "Goals For",
  "GF/GP": "Goals For Per Game",
  GA: "Goals Against",
  "GA/GP": "Goals Against Per Game",
  SF: "Shots For",
  "SF/GP": "Shots For Per Game",
  SA: "Shots Against",
  "SA/GP": "Shots Against Per Game",

  "SH%": "Shooting Percentage",
  "SV%": "Save Percentage",
  SV: "Saves",
  GAA: "Goals Against Average",
  SO: "Shutouts",
  GSAx: "Goals Saved Above Expected",
  "QS%": "Quality Start Percentage",

  "PP%": "Power Play Percentage",
  PPG: "Power Play Goals",
  PPO: "Power Play Opportunities",
  "PK%": "Penalty Kill Percentage",
  PPGA: "Power Play Goals Against",
  TSH: "Times Shorthanded",

  "CF%": "Corsi For Percentage",
  "FF%": "Fenwick For Percentage",
  "xGF%": "x Goal Share",
  "x Goal Share": "x Goal Share",
  xGF: "Expected Goals For",
  xGA: "Expected Goals Against",
  PDO: "Shooting Percentage Plus Save Percentage",

  OVR: "Overall Rating",
  G: "Goals",
  A: "Assists",
  "P/GP": "Points Per Game",
  "P/60": "Points Per 60 Minutes",
  "G/60": "Goals Per 60 Minutes",
  "A/60": "Assists Per 60 Minutes",
  SOG: "Shots on Goal",
  "GF%": "Goal Share",
  "Goal Share": "Goal Share",
  "GF−xGF": "Goals Above Expected",
  "Goals above expected": "Goals Above Expected",
  "GA−xGA": "Goals Against Above Expected",
  "Goals against above expected": "Goals Against Above Expected",
  "Goals saved above expected": "Goals Saved Above Expected",
  PP: "Power Play Points",
  PK: "Penalty Kill Time on Ice",
  "FO%": "Faceoff Percentage",
  HIT: "Hits",
  BLK: "Blocked Shots",
  "TAK/GIV": "Takeaways and Giveaways",
  PIM: "Penalty Minutes",
  "TOI/GP": "Time on Ice Per Game",
  WAR: "Wins Above Replacement",
  iXG: "Individual Expected Goals",
  xA: "Expected Assists",
});

/* Plain-English definitions shown in the hover bar under stat ledgers.
   Looked up by column key first, then by header label, then built from tokens. */
const STAT_DESCRIPTIONS = Object.freeze({
  // record
  GP: "Games played.",
  GS: "Games started in net.",
  W: "Wins, in any fashion (regulation, OT or shootout).",
  L: "Regulation losses.",
  OTL: "Overtime or shootout losses — worth one standings point.",
  T: "Ties (legacy eras only).",
  PTS: "Standings points for teams (2 per win, 1 per OT loss); goals + assists for players.",
  Points: "Goals plus assists.",
  "PTS%": "Share of available standings points earned (points ÷ (GP × 2)).",
  "Points %": "Share of available standings points earned (points ÷ (GP × 2)).",
  DIFF: "Goal differential: goals for minus goals against.",
  "Goal Diff": "Goal differential: goals for minus goals against.",
  RW: "Regulation wins — the first standings tiebreaker.",
  RL: "Regulation losses.",
  OTW: "Wins that needed overtime or a shootout.",
  "OT GP": "Games that went past regulation.",
  // scoring
  G: "Goals scored.",
  A: "Assists — primary plus secondary.",
  Goals: "Goals scored.",
  Assists: "Assists — primary plus secondary.",
  "P/GP": "Points per game played.",
  "+/-": "Even-strength and shorthanded goals for minus against while on the ice.",
  PPG: "Power-play goals.",
  PPA: "Power-play assists.",
  "PP PTS": "Power-play points (goals + assists).",
  PP: "Power-play points (goals + assists).",
  SHP: "Shorthanded points.",
  "G share": "Share of the team's goals this player scored.",
  "P share": "Share of the team's goals this player had a point on.",
  // shots
  SOG: "Shots on goal.",
  "SH%": "Shooting percentage: goals ÷ shots on goal.",
  SF: "Shots on goal for.",
  SA: "Shots on goal against.",
  "SF/GP": "Shots on goal per game.",
  "SA/GP": "Shots on goal allowed per game.",
  GF: "Goals for.",
  GA: "Goals against.",
  "GF/GP": "Goals scored per game.",
  "GA/GP": "Goals allowed per game.",
  MISS: "Shot attempts that missed the net.",
  "Miss%": "Share of unblocked attempts that missed the net.",
  "Blk%": "Share of shot attempts that were blocked before reaching the net.",
  BLK: "Shots blocked.",
  HIT: "Body checks delivered.",
  TAK: "Takeaways — pucks won off an opponent.",
  GIV: "Giveaways — pucks surrendered under no pressure.",
  "TAK/GIV": "Takeaways vs. giveaways.",
  PIM: "Penalty minutes.",
  "FO%": "Faceoff win percentage.",
  // ice time
  "TOI/GP": "Average ice time per game (minutes).",
  "PP TOI": "Total power-play ice time.",
  "PP TOI/GP": "Power-play ice time per game.",
  "PK TOI": "Total penalty-kill ice time.",
  "PK TOI/GP": "Penalty-kill ice time per game.",
  PK: "Penalty-kill ice time.",
  "Ice sec": "Total ice time in seconds.",
  // goalies
  "SV%": "Save percentage: saves ÷ shots against.",
  "Save %": "Save percentage: saves ÷ shots against.",
  SV: "Saves.",
  GAA: "Goals-against average: goals allowed per 60 minutes.",
  SO: "Shutouts.",
  GSAx: "Goals saved above expected: expected goals against minus actual goals allowed. Positive = stealing goals.",
  "QS%": "Quality-start rate: starts with SV% above league average (or ≥ .885 on low-shot nights).",
  // special teams
  "PP%": "Power-play conversion: PP goals ÷ PP opportunities.",
  PPO: "Power-play opportunities.",
  "PK%": "Penalty-kill success: share of opponent power plays killed.",
  PPGA: "Power-play goals allowed.",
  TSH: "Times shorthanded (opponent power plays).",
  // possession
  "CF%": "Corsi For %: share of all shot attempts (on goal, missed, blocked) taken by your side. 50% = even.",
  "FF%": "Fenwick For %: like CF% but ignoring blocked shots.",
  "GF%": "Share of goals scored by your side while on the ice.",
  "Goal Share": "Share of goals scored by your side while on the ice.",
  "Rel CF": "On-ice CF% minus the team's CF% without this player.",
  "Rel FF": "On-ice FF% minus the team's FF% without this player.",
  "Rel GF": "On-ice GF% minus the team's GF% without this player.",
  "Rel xGF": "On-ice xGF% minus the team's xGF% without this player.",
  PDO: "On-ice SH% + SV% (×100). Around 100 is normal; far above or below usually regresses (luck indicator).",
  // expected
  xGF: "Expected goals for — the sum of each shot's scoring probability (distance, angle, type, rebound, rush).",
  xGA: "Expected goals against.",
  "xGF%": "x Goal Share: share of expected goals created by your side. Best single measure of chance control.",
  "x Goal Share": "x Goal Share: share of expected goals created by your side. Best single measure of chance control.",
  xGD: "Expected goal differential (xGF − xGA).",
  "GF−xGF": "Goals above expected — finishing talent or luck.",
  "Goals above expected": "Goals above expected — finishing talent or luck.",
  "GA−xGA": "Goals against above expected — softer finishing against or bad luck.",
  "Goals against above expected": "Goals against above expected — softer finishing against or bad luck.",
  iXG: "Individual expected goals from this player's own shots.",
  xA: "Expected assists: expected-goal value of shots this player set up.",
  "xSH%": "Expected shooting % given shot quality.",
  "xSV%": "Expected save % given shot quality faced.",
  "SH% Ax": "Shooting % above expected.",
  "SV% Ax": "Save % above expected.",
  "PDO Ax": "PDO above expected.",
  "SH% FF": "Goals ÷ unblocked shot attempts.",
  "SV% FF": "Saves ÷ unblocked shot attempts against.",
  "SH% CF": "Goals ÷ all shot attempts.",
  "Score xGF%": "xGF% adjusted for score state (trailing teams naturally push play).",
  "Score CF%": "CF% adjusted for score state.",
  "Score FF%": "FF% adjusted for score state.",
  "F+S xGF%": "xGF% adjusted for both flurries and score state.",
  "Flurry xGF": "xGF discounted for rapid-fire rebound flurries so one sequence isn't over-counted.",
  "Flurry xGA": "xGA discounted for rapid-fire rebound flurries.",
  "Flurry xGF%": "Flurry-adjusted xGF share.",
  xMiss: "Expected missed shots for the attempt mix taken.",
  "Miss Ax": "Missed shots above expected.",
  "xReb F": "Expected rebounds generated.",
  "xReb A": "Expected rebounds allowed.",
  "Reb xGF": "Expected goals from rebound shots.",
  "Reb GF": "Goals scored on rebounds.",
  "Reb GA": "Goals allowed on rebounds.",
  xFreeze: "Expected goalie freezes generated by your shots.",
  "xIn zone": "Expected shots that stay in the offensive zone after the save.",
  xClear: "Expected shots that lead to a defensive clear.",
  // player value
  WAR: "Wins above replacement — total value vs. a replacement-level call-up.",
  OVR: "Current overall rating.",
  Age: "Player age.",
  "Cap Hit": "Average annual value of the current contract.",
  // situations
  "Comeback W": "Wins after trailing at some point.",
  "Multi CB W": "Wins after trailing by 2+.",
  "CB%": "Share of games trailed that were won.",
  "Hold%": "Share of games leading after two periods that ended in a win.",
  "Blow%": "Share of games leading after two periods that were not won.",
  "Blown P2": "Leads after two periods that were lost.",
  "Blown 2+": "Multi-goal leads that were lost.",
  "Scored 1st": "Games where this team scored the opening goal.",
  "1G W": "One-goal wins.",
  "1G L": "One-goal losses.",
  "1G GP": "One-goal games.",
  "Blow W": "Wins by 4+ goals.",
  "Blow L": "Losses by 4+ goals.",
  "SO W": "Shutout wins.",
  "SO L": "Shutout losses.",
  "W outshot": "Wins while being outshot.",
  "L outshoot": "Losses despite outshooting the opponent.",
  "W low xG": "Wins despite losing the expected-goals battle.",
  "L high xG": "Losses despite winning the expected-goals battle.",
  "W w/ PPG": "Wins in games with at least one power-play goal.",
  "L w/ PPGA": "Losses in games where a power-play goal was allowed.",
  "EN GF": "Empty-net goals scored.",
  "EN GA": "Empty-net goals allowed.",
  "Per W": "Periods outscored the opponent.",
  "Per L": "Periods outscored by the opponent.",
  "Per T": "Periods tied.",
});

const STAT_TOKEN_WORDS = Object.freeze({
  HD: "high-danger", MD: "medium-danger", LD: "low-danger",
  P1: "after the 1st period", P2: "after the 2nd period", P3: "3rd period",
  H: "home", R: "road", W: "wins", L: "losses",
});

function describeStatColumn(column) {
  if (!column) return "";
  if (column.description) return column.description;
  const label = String(column.label || "");
  const key = String(column.key || "");
  if (STAT_DESCRIPTIONS[label]) return STAT_DESCRIPTIONS[label];
  if (STAT_DESCRIPTIONS[key]) return STAT_DESCRIPTIONS[key];
  const rate = label.match(/^(.*)\/60$/);
  if (rate) {
    const base = rate[1];
    const baseDesc = STAT_DESCRIPTIONS[base] || COLUMN_FULL_NAMES[base] || base;
    return `${String(baseDesc).replace(/\.$/, "")} — per 60 minutes of ice time.`;
  }
  const danger = label.match(/^(HD|MD|LD)\s+(.*)$/);
  if (danger) {
    const rest = STAT_DESCRIPTIONS[danger[2]] || COLUMN_FULL_NAMES[danger[2]] || danger[2];
    return `${String(rest).replace(/\.$/, "")} — ${STAT_TOKEN_WORDS[danger[1]]} chances only.`;
  }
  if (key) {
    const words = key
      .split("_")
      .map((t) => (t === "pct" ? "%" : t === "xg" ? "expected goals" : t === "gf" ? "goals for" : t === "ga" ? "goals against" : t))
      .join(" ");
    return words.charAt(0).toUpperCase() + words.slice(1) + ".";
  }
  return "";
}

function getColumnFullName(column) {
  return (
    column?.fullLabel ||
    COLUMN_FULL_NAMES[column?.label] ||
    column?.label ||
    ""
  );
}

function columnGroups(columns) {
  const groups = [];
  columns.forEach((column, index) => {
    const name = column?.group || "";
    const last = groups[groups.length - 1];
    if (last && last.name === name) {
      last.span += 1;
    } else {
      groups.push({
        name,
        span: 1,
        key: `${name || "col"}-${column?.key || index}`,
      });
    }
  });
  return groups;
}

function DataTable({
  columns,
  rows,
  empty = "No rows found.",
  sortKey = "",
  sortDir = "desc",
  rowClassName,
  tableClassName = "",
  onRowClick = null,
  getRowId = null,
  selectedRowId = "",
  rowAriaLabel = null,
  density = "compact",
}) {
  const [hoverColumn, setHoverColumn] = useState(null);
  const showLegendBar = (columns?.length || 0) >= 6;
  const resolveRowId = (row, rowIndex) => {
    if (typeof getRowId === "function") {
      return String(getRowId(row, rowIndex));
    }

    return String(
      row?.player_id ||
        row?.team_id ||
        row?.id ||
        rowIndex
    );
  };

  return (
    <div
      className={`sc-table-wrap is-${density}`}
      role="region"
      aria-label="Statistics table"
    >
      <table className={`sc-table ${tableClassName}`}>
        <thead>
          {columns.some((column) => column?.group) ? (
            <tr className="sc-col-groups">
              {columnGroups(columns).map((group) => (
                <th key={group.key} colSpan={group.span} scope="colgroup">
                  {group.name}
                </th>
              ))}
            </tr>
          ) : null}
          <tr>
            {columns.map((column) => {
              const isSortable =
                typeof column.onClick === "function";
              const fullColumnName =
                getColumnFullName(column);
              const sortArrow = column.sortKey
                ? getSortArrow(
                    sortKey,
                    sortDir,
                    column.sortKey
                  )
                : "";

              return (
                <th
                  key={column.key || column.label}
                  title={fullColumnName}
                  aria-label={fullColumnName}
                  onMouseEnter={showLegendBar ? () => setHoverColumn(column) : undefined}
                  onMouseLeave={showLegendBar ? () => setHoverColumn(null) : undefined}
                  onFocus={showLegendBar ? () => setHoverColumn(column) : undefined}
                  onBlur={showLegendBar ? () => setHoverColumn(null) : undefined}
                  aria-sort={
                    column.sortKey === sortKey
                      ? sortDir === "desc"
                        ? "descending"
                        : "ascending"
                      : "none"
                  }
                  className={[
                    column.align === "right"
                      ? "is-right"
                      : "",
                    column.className || "",
                    isSortable ? "is-sortable" : "",
                    column.sortKey === sortKey
                      ? "is-sorted"
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={
                    column.onClick || undefined
                  }
                  role={
                    isSortable ? "button" : undefined
                  }
                  tabIndex={isSortable ? 0 : undefined}
                  onKeyDown={
                    isSortable
                      ? (event) => {
                          if (
                            event.key === "Enter" ||
                            event.key === " "
                          ) {
                            event.preventDefault();
                            column.onClick();
                          }
                        }
                      : undefined
                  }
                >
                  <span>
                    {column.label}
                    {sortArrow ? (
                      <em>{sortArrow}</em>
                    ) : null}
                  </span>
                </th>
              );
            })}
          </tr>
        </thead>

        <tbody>
          {rows?.length ? (
            rows.map((row, rowIndex) => {
              const rowId = resolveRowId(
                row,
                rowIndex
              );
              const isInteractive =
                typeof onRowClick === "function";
              const isSelected =
                selectedRowId !== "" &&
                String(selectedRowId) === rowId;
              const customClass =
                typeof rowClassName === "function"
                  ? rowClassName(row, rowIndex)
                  : "";

              return (
                <tr
                  key={rowId}
                  className={[
                    customClass,
                    isInteractive
                      ? "is-interactive-row"
                      : "",
                    isSelected
                      ? "is-selected-row"
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={
                    isInteractive
                      ? () =>
                          onRowClick(row, rowIndex)
                      : undefined
                  }
                  tabIndex={
                    isInteractive ? 0 : undefined
                  }
                  aria-selected={
                    isInteractive
                      ? isSelected
                      : undefined
                  }
                  aria-label={
                    typeof rowAriaLabel === "function"
                      ? rowAriaLabel(row, rowIndex)
                      : undefined
                  }
                  onKeyDown={
                    isInteractive
                      ? (event) => {
                          if (
                            event.key === "Enter" ||
                            event.key === " "
                          ) {
                            event.preventDefault();
                            onRowClick(
                              row,
                              rowIndex
                            );
                          }
                        }
                      : undefined
                  }
                >
                  {columns.map((column) => {
                    const value =
                      typeof column.render ===
                      "function"
                        ? column.render(
                            row,
                            rowIndex
                          )
                        : row[column.key];

                    return (
                      <td
                        key={
                          column.key ||
                          column.label
                        }
                        className={[
                          column.align === "right"
                            ? "is-right"
                            : "",
                          column.className || "",
                          column.sortKey && column.sortKey === sortKey
                            ? "is-sorted"
                            : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                      >
                        {value}
                      </td>
                    );
                  })}
                </tr>
              );
            })
          ) : (
            <tr>
              <td
                className="is-empty"
                colSpan={columns.length}
              >
                {empty}
              </td>
            </tr>
          )}
        </tbody>
      </table>
      {showLegendBar ? (
        <div className={`sc-legend-bar ${hoverColumn ? "is-active" : ""}`} aria-live="polite">
          {hoverColumn ? (
            <>
              <b>{hoverColumn.label}</b>
              <span className="sc-legend-bar__name">{getColumnFullName(hoverColumn)}</span>
              <span className="sc-legend-bar__desc">{describeStatColumn(hoverColumn)}</span>
            </>
          ) : (
            <span className="sc-legend-bar__hint">Hover a column header to see what it measures.</span>
          )}
        </div>
      ) : null}
    </div>
  );
}
/* =========================================================
   OVERVIEW TAB
========================================================= */



function getSortArrow(sortKey, sortDir, key) {
  if (sortKey !== key) return "";
  return sortDir === "desc" ? " ↓" : " ↑";
}

function getSkaterRankMap(players, key, direction = "desc") {
  const ranked = sortRows(players, key, direction);
  const map = new Map();

  ranked.forEach((player, index) => {
    map.set(String(player.player_id || player.id || player.name), index + 1);
  });

  return map;
}

function getPlayerRank(player, rankMap) {
  return rankMap.get(String(player.player_id || player.id || player.name)) || 0;
}

function formatRank(rank, total) {
  if (!rank) return "—";
  return `#${rank}${total ? ` / ${total}` : ""}`;
}

function getMetricTone(metric, value, row = {}) {
  const n = safe(value, 0);

  if (metric === "pts" || metric === "g" || metric === "a" || metric === "p60") {
    if (n >= 1.0) return "elite";
    if (n >= 0.7) return "good";
    if (n >= 0.4) return "neutral";
    return "warn";
  }

  if (metric === "cf_pct" || metric === "xgf_pct" || metric === "gf_pct") {
    const pctValue = normalizePct(value, 0);
    if (pctValue >= 0.55) return "elite";
    if (pctValue >= 0.52) return "good";
    if (pctValue >= 0.48) return "neutral";
    if (pctValue >= 0.45) return "warn";
    return "bad";
  }

  if (metric === "shooting_pct") {
    const pctValue = normalizePct(value, 0);
    if (pctValue >= 0.18) return "elite";
    if (pctValue >= 0.13) return "good";
    if (pctValue >= 0.08) return "neutral";
    return "warn";
  }

  if (metric === "war" || metric === "watr" || metric === "total_impact") {
    if (n >= 3.0) return "elite";
    if (n >= 1.5) return "good";
    if (n >= 0.2) return "neutral";
    if (n >= -0.5) return "warn";
    return "bad";
  }

  if (metric === "discipline") {
    if (n >= 60) return "bad";
    if (n >= 35) return "warn";
    return "neutral";
  }

  if (metric === "toi") {
    if (n >= 21) return "elite";
    if (n >= 18) return "good";
    if (n >= 13) return "neutral";
    return "depth";
  }

  return "";
}

function getSkaterIdentityLabel(row) {
  const position = normalizePosition(row?.position || row?.pos);
  const ppg = perGame(row?.pts, row?.gp);
  const g82 = per82(row?.g, row?.gp);
  const pts82 = per82(row?.pts, row?.gp);
  const avgToi = getAverageTOIMinutes(row);
  const xgfPct = normalizePct(row?.xgf_pct, 0);
  const cfPct = normalizePct(row?.cf_pct, 0);
  const impact = safe(row?.analytics_rating, 0);
  const hits = safe(row?.hit, 0);
  const blocks = safe(row?.blk, 0);
  const takeaways = safe(row?.takeaways, 0);
  const ppPoints = safe(row?.pp_points, 0);
  const shPoints = safe(row?.sh_points, 0);
  const pkToi = safe(row?.pk_toi_sec, 0);

  if (impact >= 82 && ppg >= 1) return "Franchise Driver";
  if (pts82 >= 90) return "Elite Scoring Star";
  if (g82 >= 40) return "Pure Goal Scorer";
  if (ppPoints >= 12 && ppg >= 0.65) return "Power-Play Weapon";
  if (position === "D" && avgToi >= 22 && xgfPct >= 0.5) return "Top-Pair Driver";
  if (position === "D" && blocks + hits >= 80) return "Shutdown Defender";
  if (xgfPct >= 0.54 && cfPct >= 0.52 && ppg >= 0.55) return "Two-Way Driver";
  if (takeaways >= 25 && xgfPct >= 0.5) return "Puck-Hound Creator";
  if (pkToi > 0 && shPoints > 0) return "PK Threat";
  if (hits >= 70) return "Physical Forechecker";
  if (ppg >= 0.5) return "Middle-Six Producer";
  if (avgToi >= 15) return "Reliable Regular";
  return "Depth Contributor";
}

function getSkaterRowClass(row) {
  const impact = safe(row?.analytics_rating, 0);
  const ppg = perGame(row?.pts, row?.gp);
  const avgToi = getAverageTOIMinutes(row);

  if (impact >= 82 || ppg >= 1) return "is-star-row";
  if (avgToi >= 20) return "is-usage-row";
  if (safe(row?.rookie, 0) || row?.is_rookie) return "is-rookie-row";
  return "";
}

function SkaterStatCell({ value, sub = "", tone = "", title = "" }) {
  return (
    <div className={`sc-skater-stat ${tone ? `is-${tone}` : ""}`} title={title || undefined}>
      <strong>{value}</strong>
      {sub ? <span>{sub}</span> : null}
    </div>
  );
}



function hasUsefulColumnData(players, key, minPositiveRows = 1) {
  const rows = Array.isArray(players) ? players : [];
  return rows.filter((row) => safe(row?.[key], 0) > 0).length >= minPositiveRows;
}


function hasFaceoffData(players) {
  return (players || []).some((p) => safe(p.fow, 0) + safe(p.fol, 0) > 0);
}





function getStablePctTone(metric, pctValue, sampleSize = 0) {
  const pctValueNorm = normalizePct(pctValue, 0);

  if (sampleSize > 0 && sampleSize < 5) return "sample";

  if (metric === "gf_pct" && sampleSize > 0 && sampleSize < 8) return "sample";

  if (pctValueNorm >= 0.55) return "elite";
  if (pctValueNorm >= 0.52) return "good";
  if (pctValueNorm >= 0.48) return "neutral";
  if (pctValueNorm >= 0.45) return "warn";
  return "bad";
}

function getGFPercentSample(row) {
  return safe(row?.gf_on, 0) + safe(row?.ga_on, 0);
}





/* =========================================================
   PLAYERS TAB
========================================================= */

function PlayersTab({
  players,
  sortKey,
  sortDir,
  changeSort,
  scope = "team",
  density = "compact",
  page = 1,
  pageSize = PLAYER_PAGE_SIZE.league,
  onPageChange,
  selectedPlayerId = "",
  onSelectPlayer,
  pinnedIds = [],
  onTogglePin,
  onComparePlayer,
}) {
  const [view, setView] = useState("core");
  const totalPlayers = players.length;

  const activeRankMap = useMemo(
    () =>
      getSkaterRankMap(
        players,
        sortKey,
        sortDir
      ),
    [players, sortKey, sortDir]
  );

  const presets = [
    ["core", "Core"],
    ["scoring", "Scoring"],
    ["analytics", "Analytics"],
    ["usage", "Usage"],
    ["relative", "Vs team"],
    ["model", "Shot model"],
    ["contract", "Roster"],
  ];

  const rankSub = (row, key) => {
    if (sortKey !== key) return "";

    return formatRank(
      getPlayerRank(row, activeRankMap),
      totalPlayers
    );
  };

  const actionColumn = {
    label: "",
    key: "actions",
    className: "is-actions-col",
    render: (row) => {
      const id = String(
        row.player_id || row.id
      );

      return (
        <PlayerRowActions
          player={row}
          isPinned={pinnedIds.includes(id)}
          onTogglePin={() =>
            onTogglePin(row)
          }
          onCompare={() =>
            onComparePlayer(row)
          }
        />
      );
    },
  };

  const allColumns = {
    player: {
      label: "Player",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
      onClick: () =>
        changeSort("name", "asc"),
    },

    gp: {
      label: "GP",
      key: "gp",
      sortKey: "gp",
      align: "right",
      onClick: () => changeSort("gp"),
    },

    g: {
      label: "G",
      sortKey: "g",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.g)}
          sub={rankSub(row, "g")}
          tone={getMetricTone(
            "g",
            perGame(row.g, row.gp),
            row
          )}
        />
      ),
      onClick: () => changeSort("g"),
    },

    a: {
      label: "A",
      sortKey: "a",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.a)}
          sub={rankSub(row, "a")}
        />
      ),
      onClick: () => changeSort("a"),
    },

    pts: {
      label: "PTS",
      sortKey: "pts",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.pts)}
          sub={rankSub(row, "pts")}
          tone={getMetricTone(
            "pts",
            perGame(row.pts, row.gp),
            row
          )}
        />
      ),
      onClick: () => changeSort("pts"),
    },

    plusMinus: {
      label: "+/-",
      sortKey: "plus_minus",
      align: "right",
      render: (row) => {
        const pm = firstPresent(row.plus_minus, row.pm, row.plusMinus);
        const n = pm !== undefined && pm !== null && pm !== "" ? safeInt(pm, 0) : null;
        return (
          <SkaterStatCell
            value={n != null ? formatSigned(n, 0) : "—"}
            sub={rankSub(row, "plus_minus")}
            tone={
              n != null && n >= 15
                ? "elite"
                : n != null && n <= -15
                  ? "warn"
                  : ""
            }
          />
        );
      },
      onClick: () => changeSort("plus_minus"),
    },

    ppg: {
      label: "P/GP",
      sortKey: "points_per_game",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtTwo(
            row.points_per_game
          )}
          sub={
            sortKey === "points_per_game"
              ? rankSub(
                  row,
                  "points_per_game"
                )
              : ""
          }
          tone={getMetricTone(
            "pts",
            row.points_per_game,
            row
          )}
        />
      ),
      onClick: () =>
        changeSort("points_per_game"),
    },

    toi: {
      label: "TOI/GP",
      sortKey: "toi",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatSmallTOI(row)}
          sub={rankSub(row, "toi")}
          tone={getMetricTone(
            "toi",
            getAverageTOIMinutes(row),
            row
          )}
        />
      ),
      onClick: () => changeSort("toi"),
    },

    sog: {
      label: "SOG",
      sortKey: "sog",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.sog)}
          sub={
            sortKey === "sog"
              ? rankSub(row, "sog")
              : `${fmtOne(
                  perGame(
                    row.sog,
                    row.gp
                  )
                )}/GP`
          }
        />
      ),
      onClick: () => changeSort("sog"),
    },

    shootingPct: {
      label: "SH%",
      sortKey: "shooting_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            safe(row.sog, 0) > 0
              ? `${((safe(row.g, 0) / safe(row.sog, 1)) * 100).toFixed(1)}%`
              : "—"
          }
          sub={rankSub(
            row,
            "shooting_pct"
          )}
          tone={getMetricTone(
            "shooting_pct",
            row.shooting_pct,
            row
          )}
        />
      ),
      onClick: () =>
        changeSort("shooting_pct"),
    },

    ixg: {
      label: "iXG",
      sortKey: "ixg",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            hasRealNumber(row.ixg)
              ? Number(row.ixg).toFixed(1)
              : "—"
          }
          sub={rankSub(row, "ixg")}
        />
      ),
      onClick: () => changeSort("ixg"),
    },

    finish: {
      label: "Finish",
      sortKey: "finishing",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            hasRealNumber(row.finishing)
              ? formatSigned(
                  row.finishing,
                  1
                )
              : "—"
          }
          sub={rankSub(
            row,
            "finishing"
          )}
          tone={
            safe(row.finishing, 0) >= 2
              ? "elite"
              : safe(
                    row.finishing,
                    0
                  ) <= -2
                ? "warn"
                : ""
          }
        />
      ),
      onClick: () =>
        changeSort("finishing"),
    },

    p60: {
      label: "P/60",
      sortKey: "points_per_60",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtTwo(
            row.points_per_60
          )}
          sub={rankSub(
            row,
            "points_per_60"
          )}
        />
      ),
      onClick: () =>
        changeSort("points_per_60"),
    },

    cfPct: {
      label: "CF%",
      sortKey: "cf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.cf_pct)}
          sub={rankSub(row, "cf_pct")}
          tone={getStablePctTone(
            "cf_pct",
            row.cf_pct,
            safe(row.cf, 0) +
              safe(row.ca, 0)
          )}
        />
      ),
      onClick: () =>
        changeSort("cf_pct"),
    },

    xgfPct: {
      label: "x Goal Share",
      sortKey: "xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(
            row.xgf_pct
          )}
          sub={rankSub(row, "xgf_pct")}
          tone={getStablePctTone(
            "xgf_pct",
            row.xgf_pct,
            safe(row.xgf, 0) +
              safe(row.xga, 0)
          )}
        />
      ),
      onClick: () =>
        changeSort("xgf_pct"),
    },

    gfPct: {
      label: "GF%",
      sortKey: "gf_pct",
      align: "right",
      render: (row) => {
        const sample =
          getGFPercentSample(row);

        return (
          <SkaterStatCell
            value={
              sample > 0
                ? fmtMaybePct(row.gf_pct)
                : "—"
            }
            sub={
              sortKey === "gf_pct"
                ? rankSub(
                    row,
                    "gf_pct"
                  )
                : sample > 0
                  ? `${fmtZero(
                      row.gf_on
                    )}-${fmtZero(
                      row.ga_on
                    )}`
                  : ""
            }
            tone={getStablePctTone(
              "gf_pct",
              row.gf_pct,
              sample
            )}
          />
        );
      },
      onClick: () =>
        changeSort("gf_pct"),
    },

    relCf: {
      label: "Rel CF",
      sortKey: "rel_cf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_cf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_cf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_cf_pct"),
    },

    relFf: {
      label: "Rel FF",
      sortKey: "rel_ff_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_ff_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_ff_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_ff_pct"),
    },

    relXgf: {
      label: "Rel xGF",
      sortKey: "rel_xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_xgf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_xgf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_xgf_pct"),
    },

    relGf: {
      label: "Rel GF",
      sortKey: "rel_gf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_gf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_gf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_gf_pct"),
    },

    goalShare: {
      label: "G share",
      sortKey: "team_goal_share",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.team_goal_share)}
          sub={rankSub(row, "team_goal_share")}
        />
      ),
      onClick: () => changeSort("team_goal_share"),
    },

    pointShare: {
      label: "P share",
      sortKey: "team_point_share",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.team_point_share)}
          sub={rankSub(row, "team_point_share")}
        />
      ),
      onClick: () => changeSort("team_point_share"),
    },

    primaryA: {
      label: "A1/60",
      sortKey: "primary_assists_per_60",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            row.primary_assists_per_60 == null
              ? "—"
              : fmtTwo(row.primary_assists_per_60)
          }
          sub={
            row.primary_assists_estimated
              ? "est"
              : row.primary_assists == null
                ? ""
                : `${fmtZero(row.primary_assists)} A1`
          }
        />
      ),
      onClick: () => changeSort("primary_assists_per_60"),
    },

    g60: {
      label: "G/60",
      sortKey: "goals_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.goals_per_60)} sub={rankSub(row, "goals_per_60")} />,
      onClick: () => changeSort("goals_per_60"),
    },
    ixg60: {
      label: "iXG/60",
      sortKey: "ixg_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ixg_per_60)} sub={rankSub(row, "ixg_per_60")} />,
      onClick: () => changeSort("ixg_per_60"),
    },
    sog60: {
      label: "SOG/60",
      sortKey: "shots_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.shots_per_60)} sub={rankSub(row, "shots_per_60")} />,
      onClick: () => changeSort("shots_per_60"),
    },
    hd60: {
      label: "HD/60",
      sortKey: "ind_hd_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_hd_per_60)} />,
      onClick: () => changeSort("ind_hd_per_60"),
    },
    md60: {
      label: "MD/60",
      sortKey: "ind_md_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_md_per_60)} />,
      onClick: () => changeSort("ind_md_per_60"),
    },
    ld60: {
      label: "LD/60",
      sortKey: "ind_ld_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_ld_per_60)} />,
      onClick: () => changeSort("ind_ld_per_60"),
    },
    shAx: {
      label: "SH% Ax",
      sortKey: "sh_above_expected",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtRelPct(row.sh_above_expected)} />,
      onClick: () => changeSort("sh_above_expected"),
    },
    flurryX: {
      label: "Flurry xGF%",
      sortKey: "oi_flurry_xgf_pct",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtMaybePct(row.oi_flurry_xgf_pct)} />,
      onClick: () => changeSort("oi_flurry_xgf_pct"),
    },
    scoreX: {
      label: "Score xGF%",
      sortKey: "oi_score_xgf_pct",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtMaybePct(row.oi_score_xgf_pct)} />,
      onClick: () => changeSort("oi_score_xgf_pct"),
    },
    reb60: {
      label: "xReb/60",
      sortKey: "ind_x_rebounds_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_x_rebounds_per_60)} />,
      onClick: () => changeSort("ind_x_rebounds_per_60"),
    },
    xa60: {
      label: "xA/60",
      sortKey: "xa_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.xa_per_60)} />,
      onClick: () => changeSort("xa_per_60"),
    },

    war: {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeTwo(row.war)}
          sub={rankSub(row, "war")}
          tone={getMetricTone(
            "war",
            row.war,
            row
          )}
        />
      ),
      onClick: () => changeSort("war"),
    },

    impact: {
      label: "ANALYTICS",
      sortKey: "analytics_rating",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeOne(row.analytics_rating)}
          sub={getSkaterIdentityLabel(row)}
          tone={getAnalyticsTone(row.analytics_rating)}
        />
      ),
      onClick: () => changeSort("analytics_rating"),
    },

    ppToi: {
      label: "PP TOI",
      sortKey: "pp_toi_sec",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatTOISplit(
            row.pp_toi_sec,
            row.gp
          )}
          sub={
            safe(row.pp_points, 0) > 0
              ? `${fmtZero(
                  row.pp_points
                )} PPP`
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("pp_toi_sec"),
    },

    pkToi: {
      label: "PK TOI",
      sortKey: "pk_toi_sec",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatTOISplit(
            row.pk_toi_sec,
            row.gp
          )}
          sub={
            safe(row.sh_points, 0) > 0
              ? `${fmtZero(
                  row.sh_points
                )} SHP`
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("pk_toi_sec"),
    },

    faceoff: {
      label: "FO%",
      sortKey: "faceoff_pct",
      align: "right",
      render: (row) => {
        const attempts =
          safe(row.fow, 0) +
          safe(row.fol, 0);

        return (
          <SkaterStatCell
            value={
              attempts > 0
                ? fmtMaybePct(
                    row.faceoff_pct
                  )
                : "—"
            }
            sub={rankSub(
              row,
              "faceoff_pct"
            )}
          />
        );
      },
      onClick: () =>
        changeSort("faceoff_pct"),
    },

    hits: {
      label: "HIT",
      sortKey: "hit",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.hit)}
          sub={rankSub(row, "hit")}
        />
      ),
      onClick: () => changeSort("hit"),
    },

    blocks: {
      label: "BLK",
      sortKey: "blk",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.blk)}
          sub={rankSub(row, "blk")}
        />
      ),
      onClick: () => changeSort("blk"),
    },

    age: {
      label: "Age",
      sortKey: "age",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            row.age
              ? fmtZero(row.age)
              : "—"
          }
          sub={
            row.rookie ||
            row.is_rookie
              ? "Rookie"
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("age", "asc"),
    },

    overall: {
      label: "OVR",
      sortKey: "overall",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            row.overall
              ? fmtZero(row.overall)
              : "—"
          }
          sub={rankSub(
            row,
            "overall"
          )}
        />
      ),
      onClick: () =>
        changeSort("overall"),
    },

    capHit: {
      label: "Cap Hit",
      sortKey: "cap_hit",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatMoney(row.cap_hit)}
          sub={rankSub(
            row,
            "cap_hit"
          )}
        />
      ),
      onClick: () =>
        changeSort("cap_hit"),
    },

    role: {
      label: "Role",
      sortKey: "role_label",
      render: (row) => (
        <span className="sc-player-role-text">
          {cleanText(
            row.role_label,
            "Regular"
          )}
        </span>
      ),
      onClick: () =>
        changeSort(
          "role_label",
          "asc"
        ),
    },

    actions: actionColumn,
  };

  const presetKeys = {
    core: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "plusMinus",
      "ppg",
      "toi",
      "impact",
      "actions",
    ],
    scoring: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "plusMinus",
      "sog",
      "shootingPct",
      "ixg",
      "finish",
      "actions",
    ],
    analytics: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "p60",
      "cfPct",
      "xgfPct",
      "gfPct",
      "ixg",
      "war",
      "impact",
      "actions",
    ],
    usage: [
      "player",
      "gp",
      "toi",
      "ppToi",
      "pkToi",
      "faceoff",
      "hits",
      "blocks",
      "actions",
    ],
    relative: [
      "player",
      "gp",
      "relCf",
      "relFf",
      "relXgf",
      "relGf",
      "goalShare",
      "pointShare",
      "cfPct",
      "xgfPct",
      "gfPct",
      "primaryA",
      "actions",
    ],
    model: [
      "player",
      "gp",
      "g60",
      "ixg60",
      "sog60",
      "finish",
      "shAx",
      "hd60",
      "md60",
      "ld60",
      "reb60",
      "primaryA",
      "xa60",
      "flurryX",
      "scoreX",
      "cfPct",
      "xgfPct",
    ],
    contract: [
      "player",
      "age",
      "overall",
      "capHit",
      "role",
      "gp",
      "toi",
      "actions",
    ],
  };

  const analyticsLeaders = useMemo(() => {
    const pool = [...players].filter((p) => safe(p.gp, 0) >= 10);
    const by = (key) =>
      [...pool].sort((a, b) => safe(b?.[key], 0) - safe(a?.[key], 0))[0] || null;
    return {
      impact: by("analytics_rating"),
      war: by("war"),
      xgf: by("xgf_pct"),
      cf: by("cf_pct"),
    };
  }, [players]);

  const columns = presetKeys[view]
    .map((key) => allColumns[key])
    .filter((column) => {
      if (column === allColumns.age) {
        return hasUsefulColumnData(
          players,
          "age",
          1
        );
      }

      if (column === allColumns.overall) {
        return hasUsefulColumnData(
          players,
          "overall",
          1
        );
      }

      if (column === allColumns.capHit) {
        return hasUsefulColumnData(
          players,
          "cap_hit",
          1
        );
      }

      if (column === allColumns.faceoff) {
        return hasFaceoffData(players);
      }

      return true;
    });

  const forwards = players.filter(
    (player) =>
      isForwardRow(player)
  );
  const defense = players.filter(
    (player) =>
      isDefenseRow(player)
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-skaters-table-v3",
    rowClassName: (row) =>
      getSkaterRowClass(row),
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    rowAriaLabel: (row) =>
      `Inspect ${row.name}`,
    empty:
      "No skaters match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-skaters-page-v3">
      <header className="sc-player-table-header">
        <div>
          <span>SKATER DATABASE</span>
          <strong>
            {scope === "team"
              ? "Roster Performance"
              : "League Skaters"}
          </strong>
          <em>
            {players.length} results · sorted by{" "}
            {String(sortKey).toUpperCase()}{" "}
            {sortDir === "desc" ? "↓" : "↑"}
          </em>
        </div>

        <div className="sc-column-preset-toggle">
          {presets.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={
                view === id
                  ? "is-active"
                  : ""
              }
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      <section className="sc-goalie-summary-row" aria-label="Player analytics">
        <GoalieLeaderCard
          label="Analytics"
          goalie={analyticsLeaders.impact}
          value={
            analyticsLeaders.impact
              ? fmtMaybeOne(analyticsLeaders.impact.analytics_rating)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="WAR"
          goalie={analyticsLeaders.war}
          value={
            analyticsLeaders.war
              ? fmtMaybeTwo(analyticsLeaders.war.war)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="x Goal Share"
          goalie={analyticsLeaders.xgf}
          value={
            analyticsLeaders.xgf
              ? fmtMaybePct(analyticsLeaders.xgf.xgf_pct)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="CF%"
          goalie={analyticsLeaders.cf}
          value={
            analyticsLeaders.cf
              ? fmtMaybePct(analyticsLeaders.cf.cf_pct)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
      </section>

      {scope === "team" ? (
        <div className="sc-roster-groups">
          <section>
            <header>
              <span>FORWARDS</span>
              <strong>{forwards.length}</strong>
            </header>

            <DataTable
              {...tableProps}
              rows={forwards}
            />
          </section>

          <section>
            <header>
              <span>DEFENCE</span>
              <strong>{defense.length}</strong>
            </header>

            <DataTable
              {...tableProps}
              rows={defense}
            />
          </section>
        </div>
      ) : (
        <PagedDataTable
          {...tableProps}
          rows={players}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      )}
    </div>
  );
}
/* =========================================================
   GOALIES TAB
========================================================= */

function GoaliesTab({
  goalies,
  scope,
  sortKey,
  sortDir,
  changeSort,
  density = "compact",
  page = 1,
  pageSize = PLAYER_PAGE_SIZE.league,
  onPageChange,
  selectedPlayerId = "",
  onSelectPlayer,
  pinnedIds = [],
  onTogglePin,
  onComparePlayer,
}) {
  const goalieRows = goalies || [];

  const actionColumn = {
    label: "",
    key: "actions",
    className: "is-actions-col",
    render: (row) => {
      const id = String(
        row.player_id || row.id
      );

      return (
        <PlayerRowActions
          player={row}
          isPinned={pinnedIds.includes(id)}
          onTogglePin={() =>
            onTogglePin(row)
          }
          onCompare={() =>
            onComparePlayer(row)
          }
        />
      );
    },
  };

  const columns = [
    {
      label: "Goalie",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
      onClick: () =>
        changeSort("name", "asc"),
    },
    {
      label: "GP",
      key: "gp",
      sortKey: "gp",
      align: "right",
      onClick: () => changeSort("gp"),
    },
    {
      label: "GS",
      key: "starts",
      sortKey: "starts",
      align: "right",
      onClick: () =>
        changeSort("starts"),
    },
    {
      label: "W",
      key: "wins",
      sortKey: "wins",
      align: "right",
      onClick: () =>
        changeSort("wins"),
    },
    {
      label: "L",
      key: "losses",
      sortKey: "losses",
      align: "right",
      onClick: () =>
        changeSort("losses", "asc"),
    },
    {
      label: "SV%",
      sortKey: "sv_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtSavePct(row.sv_pct)}
          tone={
            safe(row.sv_pct, 0) >= 0.915
              ? "elite"
              : safe(row.sv_pct, 0) >=
                  0.905
                ? "good"
                : safe(
                      row.sv_pct,
                      0
                    ) < 0.89
                  ? "bad"
                  : ""
          }
        />
      ),
      onClick: () =>
        changeSort("sv_pct"),
    },
    {
      label: "GAA",
      sortKey: "gaa",
      align: "right",
      render: (row) => fmtTwo(row.gaa),
      onClick: () =>
        changeSort("gaa", "asc"),
    },
    {
      label: "SA",
      key: "sa",
      sortKey: "sa",
      align: "right",
      onClick: () => changeSort("sa"),
    },
    {
      label: "SO",
      key: "so",
      sortKey: "so",
      align: "right",
      onClick: () => changeSort("so"),
    },
    {
      label: "Goals saved above expected",
      sortKey: "gsax",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeOne(row.gsax)}
          tone={
            safe(row.gsax, 0) > 0
              ? "good"
              : safe(row.gsax, 0) < 0
                ? "bad"
                : ""
          }
        />
      ),
      onClick: () => changeSort("gsax"),
    },
    {
      label: "QS%",
      sortKey: "quality_start_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(
          row.quality_start_pct
        ),
      onClick: () =>
        changeSort("quality_start_pct"),
    },
    {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) =>
        fmtMaybeTwo(row.war),
      onClick: () => changeSort("war"),
    },
    actionColumn,
  ];

  const qualified =
    scope === "league"
      ? goalieRows.filter(
          (goalie) =>
            safe(goalie.gp, 0) >= 5
        )
      : goalieRows;

  const topSavePct = topBy(
    qualified,
    (goalie) =>
      normalizePct(goalie.sv_pct, 0)
  );
  const topGsax = topBy(
    qualified,
    (goalie) =>
      hasRealNumber(goalie.gsax)
        ? goalie.gsax
        : -999
  );
  const workloadLeader = topBy(
    qualified,
    (goalie) => goalie.sa
  );
  const qualityLeader = topBy(
    qualified,
    (goalie) =>
      normalizePct(
        goalie.quality_start_pct,
        0
      )
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-goalie-table-v2",
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    rowAriaLabel: (row) =>
      `Inspect ${row.name}`,
    empty:
      "No goalies match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-goalies-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>GOALIE DATABASE</span>
          <strong>
            {scope === "team"
              ? "Crease Performance"
              : "League Goalies"}
          </strong>
          <em>
            {qualified.length} qualified · sorted by{" "}
            {String(sortKey).toUpperCase().replace(/_PCT$/, "%").replace(/_/g, " ")}{" "}
            {sortDir === "desc" ? "↓" : "↑"}
          </em>
        </div>
      </header>

      <section className="sc-goalie-summary-row">
        <GoalieLeaderCard
          label="Save Percentage"
          goalie={topSavePct}
          value={
            topSavePct
              ? fmtSavePct(
                  topSavePct.sv_pct
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Goals Saved"
          goalie={topGsax}
          value={
            topGsax
              ? fmtMaybeOne(
                  topGsax.gsax
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Workload"
          goalie={workloadLeader}
          value={
            workloadLeader
              ? `${fmtZero(
                  workloadLeader.sa
                )} SA`
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Quality Starts"
          goalie={qualityLeader}
          value={
            qualityLeader
              ? fmtMaybePct(
                  qualityLeader.quality_start_pct
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />
      </section>

      {scope === "league" ? (
        <PagedDataTable
          {...tableProps}
          rows={qualified}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      ) : (
        <DataTable
          {...tableProps}
          rows={qualified}
        />
      )}
    </div>
  );
}



function GoalieLeaderCard({
  label,
  goalie,
  value,
  onSelect,
}) {
  return (
    <button
      type="button"
      disabled={!goalie}
      onClick={() =>
        goalie && onSelect(goalie)
      }
      className="sc-leader-card-face"
    >
      {goalie ? (
        <PlayerHeadshot player={{ ...goalie, position: "G" }} size="md" className="sc-leader-card-face__shot" style={{ "--size": "var(--scx-leader-face, 56px)" }} showFlag={false} preferPhoto />
      ) : null}
      <span>{label}</span>
      <strong>{goalie?.name || "—"}</strong>
      <em>{value}</em>
    </button>
  );
}

/* =========================================================
   ADVANCED TAB
========================================================= */

function AdvancedTab({
  players,
  scope,
  changeSort,
  sortKey,
  sortDir,
  density = "compact",
  page = 1,
  pageSize = PLAYER_PAGE_SIZE.league,
  onPageChange,
  selectedPlayerId = "",
  onSelectPlayer,
  onComparePlayer,
}) {
  const columns = [
    {
      label: "Player",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
      onClick: () =>
        changeSort("name", "asc"),
    },
    {
      label: "GP",
      key: "gp",
      sortKey: "gp",
      align: "right",
      onClick: () => changeSort("gp"),
    },
    {
      label: "P/60",
      sortKey: "points_per_60",
      align: "right",
      render: (row) =>
        fmtTwo(row.points_per_60),
      onClick: () =>
        changeSort("points_per_60"),
    },
    {
      label: "CF%",
      sortKey: "cf_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(row.cf_pct),
      onClick: () =>
        changeSort("cf_pct"),
    },
    {
      label: "FF%",
      sortKey: "ff_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(row.ff_pct),
      onClick: () =>
        changeSort("ff_pct"),
    },
    {
      label: "x Goal Share",
      sortKey: "xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(
            row.xgf_pct
          )}
          tone={getStablePctTone(
            "xgf_pct",
            row.xgf_pct,
            safe(row.xgf, 0) +
              safe(row.xga, 0)
          )}
        />
      ),
      onClick: () =>
        changeSort("xgf_pct"),
    },
    {
      label: "GF%",
      sortKey: "gf_pct",
      align: "right",
      render: (row) => {
        const sample =
          getGFPercentSample(row);

        return sample > 0
          ? fmtMaybePct(row.gf_pct)
          : "—";
      },
      onClick: () =>
        changeSort("gf_pct"),
    },
    {
      label: "iXG",
      sortKey: "ixg",
      align: "right",
      render: (row) =>
        hasRealNumber(row.ixg) ? Number(row.ixg).toFixed(1) : "—",
      onClick: () => changeSort("ixg"),
    },
    {
      label: "xA",
      sortKey: "xa",
      align: "right",
      render: (row) =>
        fmtMaybeNumber(row.xa),
      onClick: () => changeSort("xa"),
    },
    {
      label: "Finish",
      sortKey: "finishing",
      align: "right",
      render: (row) =>
        hasRealNumber(row.finishing)
          ? formatSigned(
              row.finishing,
              1
            )
          : "—",
      onClick: () =>
        changeSort("finishing"),
    },
    {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) => (
        <span
          className={`sc-impact-text is-${getMetricTone(
            "war",
            row.war,
            row
          )}`}
        >
          {fmtMaybeTwo(row.war)}
        </span>
      ),
      onClick: () => changeSort("war"),
    },
    {
      label: "",
      key: "actions",
      className: "is-actions-col",
      render: (row) => (
        <button
          type="button"
          className="sc-inline-compare"
          onClick={(event) =>
            stopRowAction(event, () =>
              onComparePlayer(row)
            )
          }
        >
          Compare
        </button>
      ),
    },
  ];

  const processRows = getPlayerInsightRows(
    players,
    "process",
    5
  );
  const regressionRows = getPlayerInsightRows(
    players,
    "regression",
    5
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-analytics-table-v2",
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    empty:
      "No advanced player analytics match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-analytics-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>ADVANCED ANALYTICS</span>
          <strong>
            Possession, Expected Goals, WAR
          </strong>
          <em>
            Process vs results, league-wide
          </em>
        </div>
      </header>

      <section className="sc-analytics-insights">
        <div>
          <span>STRONG PROCESS</span>
          <strong>Results Lagging</strong>
          <HiddenValueList
            players={processRows}
            onSelectPlayer={onSelectPlayer}
          />
        </div>

        <div>
          <span>FINISHING</span>
          <strong>Regression Flags</strong>
          <RegressionList
            players={regressionRows}
            onSelectPlayer={onSelectPlayer}
          />
        </div>
      </section>

      {scope === "league" ? (
        <PagedDataTable
          {...tableProps}
          rows={players}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      ) : (
        <DataTable
          {...tableProps}
          rows={players}
        />
      )}
    </div>
  );
}

function HiddenValueList({
  players,
  onSelectPlayer = () => {},
}) {
  const rows = (players || []).slice(0, 5);

  if (!rows.length) {
    return (
      <div className="sc-empty">
        No qualifying process-value players.
      </div>
    );
  }

  return (
    <div className="sc-compact-player-list">
      {rows.map((player) => (
        <button
          key={`process-${player.player_id}`}
          type="button"
          onClick={() =>
            onSelectPlayer(player)
          }
        >
          <span>
            <strong>{player.name}</strong>
            <em>
              {fmtMaybePct(
                player.xgf_pct
              )}{" "}
              x Goal Share ·{" "}
              {fmtZero(player.pts)} PTS
            </em>
          </span>

          <b>
            {hasRealNumber(
              player.finishing
            )
              ? formatSigned(
                  player.finishing,
                  1
                )
              : "—"}
          </b>
        </button>
      ))}
    </div>
  );
}

function RegressionList({
  players,
  onSelectPlayer = () => {},
}) {
  const rows = (players || []).slice(0, 5);

  if (!rows.length) {
    return (
      <div className="sc-empty">
        No finishing sample is available.
      </div>
    );
  }

  return (
    <div className="sc-compact-player-list">
      {rows.map((player) => (
        <button
          key={`regression-${player.player_id}`}
          type="button"
          onClick={() =>
            onSelectPlayer(player)
          }
        >
          <span>
            <strong>{player.name}</strong>
            <em>
              {fmtZero(player.g)} G ·{" "}
              {fmtMaybeOne(player.ixg)} iXG
            </em>
          </span>

          <b
            className={
              safe(
                player.finishing,
                0
              ) >= 0
                ? "is-good"
                : "is-bad"
            }
          >
            {hasRealNumber(
              player.finishing
            )
              ? formatSigned(
                  player.finishing,
                  1
                )
              : "—"}
          </b>
        </button>
      ))}
    </div>
  );
}


/* =========================================================
   TEAM TAB
========================================================= */

const TEAM_STAT_VIEWS = [
  {
    id: "standings",
    label: "Standings",
    defaultSort: "points",
    defaultDir: "desc",
  },
  {
    id: "overall",
    label: "Overall",
    defaultSort: "points",
    defaultDir: "desc",
  },
  {
    id: "offense",
    label: "Offense",
    defaultSort: "gf",
    defaultDir: "desc",
  },
  {
    id: "defense",
    label: "Defense",
    defaultSort: "ga",
    defaultDir: "asc",
  },
  {
    id: "special",
    label: "Special Teams",
    defaultSort: "pp_pct",
    defaultDir: "desc",
  },
  {
    id: "analytics",
    label: "Analytics",
    defaultSort: "xgf_pct",
    defaultDir: "desc",
  },
  {
    id: "rates",
    label: "Rates",
    defaultSort: "xgd",
    defaultDir: "desc",
  },
  {
    id: "expected",
    label: "Expected",
    defaultSort: "flurry_xgf_pct",
    defaultDir: "desc",
  },
  {
    id: "danger",
    label: "Danger",
    defaultSort: "hd_xgf",
    defaultDir: "desc",
  },
  {
    id: "outcomes",
    label: "Shot outcomes",
    defaultSort: "x_rebounds_for",
    defaultDir: "desc",
  },
  {
    id: "situations",
    label: "Situations",
    defaultSort: "comeback_wins",
    defaultDir: "desc",
  },
  {
    id: "ledger",
    label: "Full ledger",
    defaultSort: "points",
    defaultDir: "desc",
  },
];

const TEAM_COLUMN_PRESETS = {
  overall: [
    "rank",
    "team",
    "gp",
    "wins",
    "losses",
    "otl",
    "points",
    "points_pct",
    "goal_diff",
  ],
  offense: [
    "rank",
    "team",
    "gp",
    "gf",
    "gf_per_game",
    "sf",
    "sf_per_game",
    "sh_pct",
    "xgf",
  ],
  defense: [
    "rank",
    "team",
    "gp",
    "ga",
    "ga_per_game",
    "sa",
    "sa_per_game",
    "sv_pct",
    "xga",
  ],
  special: [
    "rank",
    "team",
    "gp",
    "pp_pct",
    "ppg",
    "ppo",
    "pk_pct",
    "ppga",
    "opp_ppo",
  ],
  analytics: [
    "rank",
    "team",
    "gp",
    "cf_pct",
    "ff_pct",
    "xgf_pct",
    "gf_pct",
    "xgd",
    "gf_above_xgf",
    "ga_above_expected",
    "pdo",
    "goal_diff",
  ],
  rates: [
    "rank",
    "team",
    "gp",
    "gf_60",
    "ga_60",
    "gd_60",
    "xgf_60",
    "xga_60",
    "xgd_60",
    "sf_60",
    "sa_60",
    "sh_pct",
    "sv_pct",
    "sh_pct_unblocked",
    "shots_blocked",
  ],
  expected: [
    "rank",
    "team",
    "gp",
    "xgf",
    "xga",
    "xgf_pct",
    "flurry_xgf",
    "flurry_xga",
    "flurry_xgf_pct",
    "score_xgf",
    "score_xga",
    "score_xgf_pct",
    "flurry_score_xgf_pct",
    "score_cf_pct",
    "gf_above_xgf",
    "ga_above_expected",
    "sh_above_expected",
    "sv_above_expected",
    "pdo_above_expected",
  ],
  danger: [
    "rank",
    "team",
    "gp",
    "ld_sf",
    "md_sf",
    "hd_sf",
    "ld_sa",
    "md_sa",
    "hd_sa",
    "ld_xgf",
    "md_xgf",
    "hd_xgf",
    "hd_xga",
    "ld_gf",
    "md_gf",
    "hd_gf",
    "hd_ga",
  ],
  outcomes: [
    "rank",
    "team",
    "gp",
    "sf",
    "missed_shots",
    "shots_blocked",
    "miss_pct",
    "block_pct",
    "x_miss",
    "miss_above_expected",
    "x_rebounds_for",
    "rebound_xgf",
    "rebound_gf",
    "x_freeze_for",
    "x_zone_for",
    "x_clear_for",
    "sh_pct",
    "sh_pct_unblocked",
    "sh_pct_attempts",
    "pim_60",
    "hit_60",
  ],
  situations: [
    "rank", "team", "gp",
    "comeback_wins", "multi_comeback_wins", "comeback_pct",
    "led_after_2", "wins_led_after_2", "lead_hold_pct",
    "blown_leads_after_2", "losses_led_after_2", "otl_led_after_2", "blow_lead_pct", "blown_multi_leads",
    "led_after_1", "tied_after_1", "trailed_after_1",
    "wins_led_after_1", "wins_tied_after_1", "wins_trailed_after_1",
    "tied_after_2", "trailed_after_2", "wins_tied_after_2",
    "regulation_wins", "regulation_losses", "ot_wins", "ot_losses", "ot_games",
    "one_goal_wins", "one_goal_losses", "one_goal_games",
    "wins_by_2", "wins_by_3", "losses_by_2", "losses_by_3", "ties",
    "shutout_wins", "shutout_losses", "blowout_wins", "blowout_losses",
    "home_wins", "home_losses", "home_otl", "home_points", "home_point_pct",
    "road_wins", "road_losses", "road_otl", "road_points", "road_point_pct",
    "wins_outshot", "losses_outshooting", "wins_out_xg", "losses_with_xg_edge",
    "wins_with_pp_goal", "losses_allowing_pp",
    "scored_first", "en_goals_for", "en_goals_against",
    "p1_gf", "p1_ga", "p2_gf", "p2_ga", "p3_gf", "p3_ga", "ot_gf", "ot_ga",
    "periods_won", "periods_lost", "periods_tied",
  ],
};

TEAM_COLUMN_PRESETS.ledger = [...new Set(Object.values(TEAM_COLUMN_PRESETS).flat())];

const TEAM_LEDGER_GROUP_LABELS = {
  overall: "Record",
  offense: "Offense",
  defense: "Defense",
  special: "Special teams",
  analytics: "Possession",
  rates: "Rates",
  expected: "Expected",
  danger: "Danger",
  outcomes: "Shot outcomes",
  situations: "Situations",
};

const TEAM_LEDGER_GROUPS = {};
Object.entries(TEAM_COLUMN_PRESETS).forEach(([preset, keys]) => {
  if (preset === "ledger") return;
  const label = TEAM_LEDGER_GROUP_LABELS[preset] || preset;
  keys.forEach((key) => {
    if (key === "rank" || key === "team" || key === "gp") return;
    if (!TEAM_LEDGER_GROUPS[key]) TEAM_LEDGER_GROUPS[key] = label;
  });
});

const SITUATION_COLUMN_GROUPS = {
  comeback_wins: "Comebacks",
  multi_comeback_wins: "Comebacks",
  comeback_pct: "Comebacks",
  led_after_2: "Led after 2",
  wins_led_after_2: "Led after 2",
  lead_hold_pct: "Led after 2",
  blown_leads_after_2: "Led after 2",
  losses_led_after_2: "Led after 2",
  otl_led_after_2: "Led after 2",
  blow_lead_pct: "Led after 2",
  blown_multi_leads: "Led after 2",
  led_after_1: "After 1st",
  tied_after_1: "After 1st",
  trailed_after_1: "After 1st",
  wins_led_after_1: "After 1st",
  wins_tied_after_1: "After 1st",
  wins_trailed_after_1: "After 1st",
  tied_after_2: "After 2nd",
  trailed_after_2: "After 2nd",
  wins_tied_after_2: "After 2nd",
  regulation_wins: "Decisions",
  regulation_losses: "Decisions",
  ot_wins: "Decisions",
  ot_losses: "Decisions",
  ot_games: "Decisions",
  one_goal_wins: "Margins",
  one_goal_losses: "Margins",
  one_goal_games: "Margins",
  wins_by_2: "Margins",
  wins_by_3: "Margins",
  losses_by_2: "Margins",
  losses_by_3: "Margins",
  ties: "Margins",
  shutout_wins: "Margins",
  shutout_losses: "Margins",
  blowout_wins: "Margins",
  blowout_losses: "Margins",
  home_wins: "Home",
  home_losses: "Home",
  home_otl: "Home",
  home_points: "Home",
  home_point_pct: "Home",
  road_wins: "Road",
  road_losses: "Road",
  road_otl: "Road",
  road_points: "Road",
  road_point_pct: "Road",
  wins_outshot: "Shots and special teams",
  losses_outshooting: "Shots and special teams",
  wins_out_xg: "Shots and special teams",
  losses_with_xg_edge: "Shots and special teams",
  wins_with_pp_goal: "Shots and special teams",
  losses_allowing_pp: "Shots and special teams",
  scored_first: "Scoring",
  en_goals_for: "Scoring",
  en_goals_against: "Scoring",
  p1_gf: "Periods",
  p1_ga: "Periods",
  p2_gf: "Periods",
  p2_ga: "Periods",
  p3_gf: "Periods",
  p3_ga: "Periods",
  ot_gf: "Periods",
  ot_ga: "Periods",
  periods_won: "Periods",
  periods_lost: "Periods",
  periods_tied: "Periods",
};

function teamColumnGroup(view, key) {
  if (key === "rank" || key === "team" || key === "gp") return "";
  if (view === "situations") return SITUATION_COLUMN_GROUPS[key] || "Situations";
  if (view === "ledger") return TEAM_LEDGER_GROUPS[key] || "";
  return "";
}

const TEAM_METRIC_DIRECTIONS = {
  gp: "desc",
  wins: "desc",
  losses: "asc",
  otl: "asc",
  points: "desc",
  points_pct: "desc",
  win_pct: "desc",

  gf: "desc",
  gf_per_game: "desc",
  sf: "desc",
  sf_per_game: "desc",
  sh_pct: "desc",
  xgf: "desc",

  ga: "asc",
  ga_per_game: "asc",
  sa: "asc",
  sa_per_game: "asc",
  sv_pct: "desc",
  xga: "asc",

  ppg: "desc",
  ppo: "desc",
  pp_pct: "desc",
  ppga: "asc",
  opp_ppo: "asc",
  pk_pct: "desc",

  cf_pct: "desc",
  ff_pct: "desc",
  xgf_pct: "desc",
  gf_pct: "desc",
  pdo: "desc",
  goal_diff: "desc",
  xgd: "desc",
  gf_above_xgf: "desc",
  ga_above_expected: "asc",
  gf_60: "desc",
  ga_60: "asc",
  gd_60: "desc",
  xgf_60: "desc",
  xga_60: "asc",
  xgd_60: "desc",
  sf_60: "desc",
  sa_60: "asc",
  sh_pct_unblocked: "desc",
  sv_pct_unblocked: "desc",
  shots_blocked: "desc",
  missed_shots: "desc",
  flurry_xgf: "desc",
  flurry_xga: "asc",
  flurry_xgf_pct: "desc",
  score_xgf: "desc",
  score_xga: "asc",
  score_xgf_pct: "desc",
  flurry_score_xgf_pct: "desc",
  score_cf_pct: "desc",
  score_ff_pct: "desc",
  sh_above_expected: "desc",
  sv_above_expected: "desc",
  pdo_above_expected: "desc",
  hd_sf: "desc",
  md_sf: "desc",
  ld_sf: "desc",
  hd_sa: "asc",
  md_sa: "asc",
  ld_sa: "asc",
  hd_xgf: "desc",
  md_xgf: "desc",
  ld_xgf: "desc",
  hd_xga: "asc",
  hd_gf: "desc",
  md_gf: "desc",
  ld_gf: "desc",
  hd_ga: "asc",
  x_rebounds_for: "desc",
  rebound_xgf: "desc",
  rebound_gf: "desc",
  x_miss: "desc",
  miss_above_expected: "desc",
  miss_pct: "desc",
  block_pct: "desc",
  pim_60: "asc",
  hit_60: "desc",
  comeback_wins: "desc",
  multi_comeback_wins: "desc",
  comeback_pct: "desc",
  led_after_1: "desc",
  tied_after_1: "desc",
  trailed_after_1: "desc",
  led_after_2: "desc",
  tied_after_2: "desc",
  trailed_after_2: "desc",
  wins_led_after_1: "desc",
  wins_tied_after_1: "desc",
  wins_trailed_after_1: "desc",
  wins_led_after_2: "desc",
  wins_tied_after_2: "desc",
  lead_hold_pct: "desc",
  losses_led_after_2: "asc",
  otl_led_after_2: "asc",
  blown_leads_after_2: "asc",
  blow_lead_pct: "asc",
  blown_multi_leads: "asc",
  regulation_wins: "desc",
  regulation_losses: "asc",
  ot_wins: "desc",
  ot_losses: "asc",
  ot_games: "desc",
  one_goal_wins: "desc",
  one_goal_losses: "asc",
  one_goal_games: "desc",
  wins_by_2: "desc",
  wins_by_3: "desc",
  losses_by_2: "asc",
  losses_by_3: "asc",
  ties: "asc",
  shutout_wins: "desc",
  shutout_losses: "asc",
  blowout_wins: "desc",
  blowout_losses: "asc",
  home_wins: "desc",
  home_losses: "asc",
  home_otl: "asc",
  home_points: "desc",
  home_point_pct: "desc",
  road_wins: "desc",
  road_losses: "asc",
  road_otl: "asc",
  road_points: "desc",
  road_point_pct: "desc",
  wins_outshot: "desc",
  losses_outshooting: "asc",
  wins_out_xg: "desc",
  losses_with_xg_edge: "asc",
  wins_with_pp_goal: "desc",
  losses_allowing_pp: "asc",
  scored_first: "desc",
  en_goals_for: "desc",
  en_goals_against: "asc",
  p1_gf: "desc",
  p1_ga: "asc",
  p2_gf: "desc",
  p2_ga: "asc",
  p3_gf: "desc",
  p3_ga: "asc",
  ot_gf: "desc",
  ot_ga: "asc",
  periods_won: "desc",
  periods_lost: "asc",
  periods_tied: "desc",
};

function hasTeamNumber(value) {
  if (value === null || value === undefined || value === "") return false;
  return Number.isFinite(Number(value));
}

function teamRowId(team) {
  return pickString(
    team?.team_id,
    team?.id,
    team?.abbrev,
    team?.abbr,
    team?.team_abbrev,
    team?.name,
    "unknown-team"
  );
}

function normalizeTeamIdentity(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
}

function getTeamIdentityValues(team) {
  return [
    team?.team_id,
    team?.id,
    team?.abbrev,
    team?.abbr,
    team?.team_abbrev,
    team?.team_abbr,
    team?.name,
    team?.team_name,
    team?.full_name,
  ]
    .map(normalizeTeamIdentity)
    .filter(Boolean);
}

function isUserTeamRow(team, data) {
  const userValues = new Set([
    ...getTeamIdentityValues(data?.team),
    ...getTeamIdentityValues(data?.teamInfo),
    normalizeTeamIdentity(data?.teamId),
  ]);

  return getTeamIdentityValues(team).some((value) =>
    userValues.has(value)
  );
}

function sortTeamRows(rows, key, direction = "desc") {
  const multiplier = direction === "asc" ? 1 : -1;

  return [...(rows || [])].sort((a, b) => {
    if (key === "name") {
      return (
        teamDisplayLabel(a).localeCompare(teamDisplayLabel(b)) *
        multiplier
      );
    }

    const aValid = hasTeamNumber(a?.[key]);
    const bValid = hasTeamNumber(b?.[key]);

    if (!aValid && !bValid) {
      return teamDisplayLabel(a).localeCompare(teamDisplayLabel(b));
    }

    if (!aValid) return 1;
    if (!bValid) return -1;

    const difference =
      (Number(a[key]) - Number(b[key])) * multiplier;

    if (difference !== 0) return difference;

    const pointsDifference =
      safe(b?.points, 0) - safe(a?.points, 0);

    if (pointsDifference !== 0) return pointsDifference;

    return teamDisplayLabel(a).localeCompare(teamDisplayLabel(b));
  });
}

function buildTeamRankMaps(rows) {
  const teams = Array.isArray(rows) ? rows : [];
  const maps = {
    __total: teams.length,
  };

  Object.entries(TEAM_METRIC_DIRECTIONS).forEach(
    ([metric, direction]) => {
      const ranked = teams
        .filter((team) => hasTeamNumber(team?.[metric]))
        .sort((a, b) => {
          const aValue = Number(a[metric]);
          const bValue = Number(b[metric]);

          return direction === "asc"
            ? aValue - bValue
            : bValue - aValue;
        });

      const rankMap = new Map();

      ranked.forEach((team, index) => {
        rankMap.set(teamRowId(team), index + 1);
      });

      maps[metric] = rankMap;
    }
  );

  return maps;
}

function getTeamLeagueRank(rankMaps, team, metric) {
  return (
    rankMaps?.[metric]?.get(teamRowId(team)) ||
    0
  );
}

function getTeamRankTone(metric, rank, total) {
  if (!rank || !total) return "";

  if (["gp", "ppo", "opp_ppo", "pdo"].includes(metric)) {
    return "";
  }

  if (rank <= 5) return "is-top-five";
  if (rank > Math.max(0, total - 5)) return "is-bottom-five";

  return "";
}

const TEAM_ALWAYS_SHOWN_COLUMNS = new Set([
  "view_rank", "name", "team", "gp", "games_played", "wins", "losses", "otl", "points",
  "points_pct", "goal_diff", "goals_for", "goals_against",
]);

// Shot / goal counts are whole numbers; "2324.0" read like a rate.
const TEAM_COUNT_METRICS = new Set([
  "hd_sf", "md_sf", "ld_sf", "hd_sa", "md_sa", "ld_sa",
  "hd_gf", "md_gf", "ld_gf", "hd_ga", "rebound_gf", "rebound_ga",
  "shots_blocked", "missed_shots",
]);

function formatTeamStatValue(metric, value) {
  if (!hasTeamNumber(value)) return "—";
  if (TEAM_COUNT_METRICS.has(metric)) return fmtZero(value);

  if (metric === "sv_pct") {
    return fmtPct(value, 3);
  }

  if (
    [
      "pp_pct",
      "pk_pct",
      "cf_pct",
      "ff_pct",
      "xgf_pct",
      "sh_pct",
      "sh_pct_unblocked",
      "sv_pct_unblocked",
      "gf_pct",
      "points_pct",
      "win_pct",
    ].includes(metric)
  ) {
    return fmtPct(value, 1);
  }

  if (metric === "pdo") {
    return fmtPdo(value);
  }

  if (
    [
      "gf_per_game",
      "ga_per_game",
      "sf_per_game",
      "sa_per_game",
    ].includes(metric)
  ) {
    return fmtTwo(value);
  }

  if (["xgf", "xga"].includes(metric)) {
    return fmtOne(value);
  }

  if (
    [
      "gf_60",
      "ga_60",
      "gd_60",
      "xgf_60",
      "xga_60",
      "xgd_60",
      "sf_60",
      "sa_60",
      "gf_above_xgf",
      "ga_above_expected",
      "xgd",
      "shots_blocked",
      "missed_shots",
    ].includes(metric)
  ) {
    return fmtOne(value);
  }

  if (metric === "goal_diff") {
    return formatSigned(value);
  }

  if (
    metric.endsWith("_pct") ||
    metric === "sh_above_expected" ||
    metric === "sv_above_expected" ||
    metric === "miss_pct" ||
    metric === "block_pct"
  ) {
    return fmtPct(value, 1);
  }

  if (
    metric.startsWith("flurry_") ||
    metric.startsWith("score_") ||
    metric.startsWith("hd_") ||
    metric.startsWith("md_") ||
    metric.startsWith("ld_") ||
    metric.startsWith("x_") ||
    metric.startsWith("rebound_") ||
    metric.endsWith("_60") ||
    metric === "miss_above_expected" ||
    metric === "pdo_above_expected"
  ) {
    return fmtOne(value);
  }

  return fmtZero(value);
}

function TeamMetricValue({
  team,
  metric,
  rankMaps,
}) {
  const formatted = formatTeamStatValue(metric, team?.[metric]);
  const rank = getTeamLeagueRank(rankMaps, team, metric);
  const total = rankMaps?.__total || 0;
  // Before opening night every club is tied at zero — a "#1" chip there is noise.
  const hasPlayed = Number(team?.gp ?? team?.games_played ?? 0) > 0;
  const tone = hasPlayed ? getTeamRankTone(metric, rank, total) : "";

  return (
    <span
      className={`sc-team-value ${tone}`}
      title={hasPlayed && rank ? `League rank ${rank} of ${total}` : undefined}
    >
      <strong>{formatted}</strong>

      {formatted !== "—" &&
      hasPlayed &&
      rank &&
      (rank <= 5 || rank > Math.max(0, total - 5)) ? (
        <em>#{rank}</em>
      ) : null}
    </span>
  );
}

function filterTeamRows({
  rows,
  search,
  conference,
  division,
  scope,
  data,
}) {
  const query = String(search || "").trim().toLowerCase();

  return (rows || []).filter((team) => {
    if (scope === "team" && !isUserTeamRow(team, data)) {
      return false;
    }

    if (
      conference !== "all" &&
      normalizeTeamIdentity(team?.conference) !== conference
    ) {
      return false;
    }

    if (
      division !== "all" &&
      normalizeTeamIdentity(team?.division) !== division
    ) {
      return false;
    }

    if (!query) return true;

    const haystack = [
      teamDisplayLabel(team),
      team?.team_id,
      team?.abbrev,
      team?.team_abbrev,
      team?.conference,
      team?.division,
    ]
      .join(" ")
      .toLowerCase();

    return haystack.includes(query);
  });
}

function ordinal(n) {
  const v = Math.abs(Math.floor(Number(n) || 0));
  const mod100 = v % 100;
  const suffix =
    mod100 >= 11 && mod100 <= 13
      ? "th"
      : ["th", "st", "nd", "rd"][v % 10] || "th";
  return `${v}${suffix}`;
}

function podiumTone(rank, total) {
  if (!rank || !total) return "";
  if (rank <= 3) return "is-podium";
  if (rank > total - 3) return "is-cellar";
  return "";
}

function getTeamColumnDefinitions({
  data,
  rankMaps,
  onSort,
  sortKey = "points",
  sortLabel = "PTS",
  standingsRankMap = null,
}) {
  const metricColumn = (
    key,
    label,
    className = ""
  ) => ({
    key,
    label,
    sortKey: key,
    align: "right",
    className,
    onClick: () => onSort(key),
    render: (row) => (
      <TeamMetricValue
        team={row}
        metric={key}
        rankMaps={rankMaps}
      />
    ),
  });

  return {
    rank: {
      key: "view_rank",
      label: "RK",
      className: "is-rank-col",
      render: (row) => {
        const total = rankMaps?.__total || 0;
        const statRank =
          sortKey === "name"
            ? 0
            : getTeamLeagueRank(rankMaps, row, sortKey) || row._viewRank || 0;
        const hasPlayed = Number(row?.gp ?? row?.games_played ?? 0) > 0;
        return (
          <span
            className={`sc-stat-rank-badge ${hasPlayed ? podiumTone(statRank, total) : ""}`}
            title={statRank ? `${ordinal(statRank)} in the league in ${sortLabel}` : undefined}
          >
            <b>{statRank ? ordinal(statRank) : "—"}</b>
            <small>{sortKey === "name" ? "A–Z" : sortLabel}</small>
          </span>
        );
      },
    },

    team: {
      key: "team",
      label: "Team",
      sortKey: "name",
      className: "is-team-col",
      onClick: () => onSort("name"),
      render: (row) => {
        const overallLeagueRank =
          standingsRankMap?.get(String(teamRowId(row))) ||
          getTeamLeagueRank(rankMaps, row, "points");

        return (
          <TeamNameCell
            team={row}
            isUser={isUserTeamRow(row, data)}
            overallLeagueRank={overallLeagueRank}
          />
        );
      },
    },

    gp: metricColumn(
      "gp",
      "GP",
      "is-group-start"
    ),

    wins: metricColumn(
      "wins",
      "W"
    ),

    losses: metricColumn(
      "losses",
      "L"
    ),

    otl: metricColumn(
      "otl",
      "OTL"
    ),

    points: metricColumn(
      "points",
      "PTS"
    ),

    points_pct: metricColumn(
      "points_pct",
      "PTS%"
    ),

    goal_diff: metricColumn(
      "goal_diff",
      "DIFF",
      "is-group-start"
    ),

    gf: metricColumn(
      "gf",
      "GF",
      "is-group-start"
    ),

    gf_per_game: metricColumn(
      "gf_per_game",
      "GF/GP"
    ),

    sf: metricColumn(
      "sf",
      "SF"
    ),

    sf_per_game: metricColumn(
      "sf_per_game",
      "SF/GP"
    ),

    sh_pct: metricColumn(
      "sh_pct",
      "SH%"
    ),

    xgf: metricColumn(
      "xgf",
      "xGF",
      "is-group-start"
    ),

    ga: metricColumn(
      "ga",
      "GA",
      "is-group-start"
    ),

    ga_per_game: metricColumn(
      "ga_per_game",
      "GA/GP"
    ),

    sa: metricColumn(
      "sa",
      "SA"
    ),

    sa_per_game: metricColumn(
      "sa_per_game",
      "SA/GP"
    ),

    sv_pct: metricColumn(
      "sv_pct",
      "SV%"
    ),

    xga: metricColumn(
      "xga",
      "xGA",
      "is-group-start"
    ),

    pp_pct: metricColumn(
      "pp_pct",
      "PP%",
      "is-group-start"
    ),

    ppg: metricColumn(
      "ppg",
      "PPG"
    ),

    ppo: metricColumn(
      "ppo",
      "PPO"
    ),

    pk_pct: metricColumn(
      "pk_pct",
      "PK%",
      "is-group-start"
    ),

    ppga: metricColumn(
      "ppga",
      "PPGA"
    ),

    opp_ppo: metricColumn(
      "opp_ppo",
      "TSH"
    ),

    cf_pct: metricColumn(
      "cf_pct",
      "CF%",
      "is-group-start"
    ),

    ff_pct: metricColumn(
      "ff_pct",
      "FF%"
    ),

    xgf_pct: metricColumn(
      "xgf_pct",
      "x Goal Share"
    ),

    pdo: metricColumn(
      "pdo",
      "PDO",
      "is-group-start"
    ),

    gf_pct: metricColumn("gf_pct", "Goal Share"),
    xgd: metricColumn("xgd", "xGD"),
    gf_above_xgf: metricColumn("gf_above_xgf", "Goals above expected"),
    ga_above_expected: metricColumn("ga_above_expected", "Goals against above expected"),
    gf_60: metricColumn("gf_60", "GF/60"),
    ga_60: metricColumn("ga_60", "GA/60"),
    gd_60: metricColumn("gd_60", "GD/60"),
    xgf_60: metricColumn("xgf_60", "xGF/60"),
    xga_60: metricColumn("xga_60", "xGA/60"),
    xgd_60: metricColumn("xgd_60", "xGD/60"),
    sf_60: metricColumn("sf_60", "SF/60"),
    sa_60: metricColumn("sa_60", "SA/60"),
    sh_pct_unblocked: metricColumn("sh_pct_unblocked", "SH% FF"),
    sv_pct_unblocked: metricColumn("sv_pct_unblocked", "SV% FF"),
    shots_blocked: metricColumn("shots_blocked", "BLK"),
    missed_shots: metricColumn("missed_shots", "MISS"),
    ...Object.fromEntries(
      [
        ["flurry_xgf", "Flurry xGF"],
        ["flurry_xga", "Flurry xGA"],
        ["flurry_xgf_pct", "Flurry xGF%"],
        ["score_xgf", "Score xGF"],
        ["score_xga", "Score xGA"],
        ["score_xgf_pct", "Score xGF%"],
        ["flurry_score_xgf_pct", "F+S xGF%"],
        ["score_cf_pct", "Score CF%"],
        ["score_ff_pct", "Score FF%"],
        ["sh_above_expected", "SH% Ax"],
        ["sv_above_expected", "SV% Ax"],
        ["pdo_above_expected", "PDO Ax"],
        ["xsh_pct", "xSH%"],
        ["xsv_pct", "xSV%"],
        ["hd_sf", "HD SF"],
        ["md_sf", "MD SF"],
        ["ld_sf", "LD SF"],
        ["hd_sa", "HD SA"],
        ["md_sa", "MD SA"],
        ["ld_sa", "LD SA"],
        ["hd_xgf", "HD xGF"],
        ["md_xgf", "MD xGF"],
        ["ld_xgf", "LD xGF"],
        ["hd_xga", "HD xGA"],
        ["hd_gf", "HD GF"],
        ["md_gf", "MD GF"],
        ["ld_gf", "LD GF"],
        ["hd_ga", "HD GA"],
        ["x_rebounds_for", "xReb F"],
        ["x_rebounds_against", "xReb A"],
        ["rebound_xgf", "Reb xGF"],
        ["rebound_gf", "Reb GF"],
        ["rebound_ga", "Reb GA"],
        ["x_freeze_for", "xFreeze"],
        ["x_zone_for", "xIn zone"],
        ["x_clear_for", "xClear"],
        ["x_miss", "xMiss"],
        ["miss_above_expected", "Miss Ax"],
        ["miss_pct", "Miss%"],
        ["block_pct", "Blk%"],
        ["sh_pct_attempts", "SH% CF"],
        ["pim_60", "PIM/60"],
        ["hit_60", "Hit/60"],
        ["ice_seconds", "Ice sec"],
        ["comeback_wins", "Comeback W"],
        ["multi_comeback_wins", "Multi CB W"],
        ["comeback_pct", "CB%"],
        ["led_after_1", "Led P1"],
        ["tied_after_1", "Tied P1"],
        ["trailed_after_1", "Trail P1"],
        ["led_after_2", "Led P2"],
        ["tied_after_2", "Tied P2"],
        ["trailed_after_2", "Trail P2"],
        ["wins_led_after_1", "W led P1"],
        ["wins_tied_after_1", "W tied P1"],
        ["wins_trailed_after_1", "W trail P1"],
        ["wins_led_after_2", "W led P2"],
        ["wins_tied_after_2", "W tied P2"],
        ["lead_hold_pct", "Hold%"],
        ["losses_led_after_2", "L led P2"],
        ["otl_led_after_2", "OTL led P2"],
        ["blown_leads_after_2", "Blown P2"],
        ["blow_lead_pct", "Blow%"],
        ["blown_multi_leads", "Blown 2+"],
        ["regulation_wins", "RW"],
        ["regulation_losses", "RL"],
        ["ot_wins", "OTW"],
        ["ot_losses", "OTL"],
        ["ot_games", "OT GP"],
        ["one_goal_wins", "1G W"],
        ["one_goal_losses", "1G L"],
        ["one_goal_games", "1G GP"],
        ["wins_by_2", "W by 2"],
        ["wins_by_3", "W by 3+"],
        ["losses_by_2", "L by 2"],
        ["losses_by_3", "L by 3+"],
        ["ties", "T"],
        ["shutout_wins", "SO W"],
        ["shutout_losses", "SO L"],
        ["blowout_wins", "Blow W"],
        ["blowout_losses", "Blow L"],
        ["home_wins", "H W"],
        ["home_losses", "H L"],
        ["home_otl", "H OTL"],
        ["home_points", "H PTS"],
        ["home_point_pct", "H PTS%"],
        ["road_wins", "R W"],
        ["road_losses", "R L"],
        ["road_otl", "R OTL"],
        ["road_points", "R PTS"],
        ["road_point_pct", "R PTS%"],
        ["wins_outshot", "W outshot"],
        ["losses_outshooting", "L outshoot"],
        ["wins_out_xg", "W low xG"],
        ["losses_with_xg_edge", "L high xG"],
        ["wins_with_pp_goal", "W w/ PPG"],
        ["losses_allowing_pp", "L w/ PPGA"],
        ["scored_first", "Scored 1st"],
        ["en_goals_for", "EN GF"],
        ["en_goals_against", "EN GA"],
        ["p1_gf", "P1 GF"],
        ["p1_ga", "P1 GA"],
        ["p2_gf", "P2 GF"],
        ["p2_ga", "P2 GA"],
        ["p3_gf", "P3 GF"],
        ["p3_ga", "P3 GA"],
        ["ot_gf", "OT GF"],
        ["ot_ga", "OT GA"],
        ["periods_won", "Per W"],
        ["periods_lost", "Per L"],
        ["periods_tied", "Per T"],
      ].map(([key, label]) => [key, metricColumn(key, label)])
    ),
  };
}

function TeamStatsToolbar({
  view,
  onViewChange,
  scope,
  onScopeChange,
  search,
  onSearchChange,
  conference,
  onConferenceChange,
  division,
  onDivisionChange,
  conferences,
  divisions,
  visibleCount,
  totalCount,
  onReset,
}) {
  return (
    <section className="sc-team-toolbar">
      <div className="sc-team-toolbar-top">
        <div className="sc-team-toolbar-title">
          <span>TEAM PERFORMANCE</span>
          <strong>
            {visibleCount} of {totalCount} teams
          </strong>
        </div>

        <div
          className="sc-team-view-tabs"
          aria-label="Team statistics category"
        >
          {TEAM_STAT_VIEWS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={view === item.id ? "is-active" : ""}
              onClick={() => onViewChange(item)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="sc-team-toolbar-filters">
        <div className="sc-team-scope-control">
          <button
            type="button"
            className={scope === "league" ? "is-active" : ""}
            onClick={() => onScopeChange("league")}
          >
            League
          </button>

          <button
            type="button"
            className={scope === "team" ? "is-active" : ""}
            onClick={() => onScopeChange("team")}
          >
            My Team
          </button>
        </div>

        <select
          value={conference}
          onChange={(event) =>
            onConferenceChange(event.target.value)
          }
          aria-label="Filter by conference"
        >
          <option value="all">All Conferences</option>

          {conferences.map((item) => (
            <option
              key={item}
              value={normalizeTeamIdentity(item)}
            >
              {item}
            </option>
          ))}
        </select>

        <select
          value={division}
          onChange={(event) =>
            onDivisionChange(event.target.value)
          }
          aria-label="Filter by division"
        >
          <option value="all">All Divisions</option>

          {divisions.map((item) => (
            <option
              key={item}
              value={normalizeTeamIdentity(item)}
            >
              {item}
            </option>
          ))}
        </select>

        <label className="sc-team-search">
          <span>⌕</span>

          <input
            type="search"
            value={search}
            onChange={(event) =>
              onSearchChange(event.target.value)
            }
            placeholder="Search teams"
          />
        </label>

        <button
          type="button"
          className="sc-team-reset"
          onClick={onReset}
        >
          Reset
        </button>
      </div>
    </section>
  );
}

function getTeamProfileMetrics(view) {
  if (view === "offense") {
    return [
      ["GF", "gf"],
      ["GF / GP", "gf_per_game"],
      ["SF / GP", "sf_per_game"],
      ["SH%", "sh_pct"],
      ["xGF", "xgf"],
    ];
  }

  if (view === "defense") {
    return [
      ["GA", "ga"],
      ["GA / GP", "ga_per_game"],
      ["SA / GP", "sa_per_game"],
      ["SV%", "sv_pct"],
      ["xGA", "xga"],
    ];
  }

  if (view === "special") {
    return [
      ["PP%", "pp_pct"],
      ["PP Goals", "ppg"],
      ["PP Chances", "ppo"],
      ["PK%", "pk_pct"],
      ["PP Goals Against", "ppga"],
    ];
  }

  if (view === "analytics") {
    return [
      ["CF%", "cf_pct"],
      ["FF%", "ff_pct"],
      ["x Goal Share", "xgf_pct"],
      ["PDO", "pdo"],
      ["Goal Diff", "goal_diff"],
    ];
  }

  return [
    ["Points", "points"],
    ["Points %", "points_pct"],
    ["Goals For", "gf"],
    ["Goals Against", "ga"],
    ["Goal Diff", "goal_diff"],
  ];
}

function TeamProfileMetric({
  team,
  label,
  metric,
  rankMaps,
}) {
  const rank = getTeamLeagueRank(rankMaps, team, metric);
  const total = rankMaps?.__total || 0;
  const tone = getTeamRankTone(metric, rank, total);

  return (
    <div className={`sc-team-profile-metric ${tone}`}>
      <span>{label}</span>
      <strong>
        {formatTeamStatValue(metric, team?.[metric])}
      </strong>
      <em>
        {rank ? `League #${rank}` : "Rank unavailable"}
      </em>
    </div>
  );
}

function TeamStatsProfile({
  team,
  data,
  view,
  rankMaps,
}) {
  if (!team) {
    return (
      <section className="sc-team-selected-profile is-empty">
        Select a team to inspect its profile.
      </section>
    );
  }

  const isUser = isUserTeamRow(team, data);
  const leagueRank = getTeamLeagueRank(
    rankMaps,
    team,
    "points"
  );

  const location = [
    team?.division,
    team?.conference,
  ]
    .filter(Boolean)
    .join(" · ");

  const metrics = getTeamProfileMetrics(view);

  return (
    <section className="sc-team-selected-profile">
      <div className="sc-team-profile-identity">
        <div className="sc-team-profile-logo">
          <TeamLogoMark team={team} size="large" />
        </div>

        <div className="sc-team-profile-copy">
          <span>
            {isUser ? "YOUR FRANCHISE" : "SELECTED TEAM"}
          </span>

          <h2>{teamDisplayLabel(team)}</h2>

          <p>
            {location || team?.team_abbrev || teamNameToNhlAbbr(teamDisplayLabel(team)) || "League"}
          </p>
        </div>
      </div>

      <div className="sc-team-profile-headline">
        <div>
          <strong>
            {fmtZero(team.wins)}-{fmtZero(team.losses)}-{fmtZero(team.otl)}
          </strong>
          <span>Record</span>
        </div>

        <div>
          <strong>{fmtZero(team.points)}</strong>
          <span>Points</span>
        </div>

        <div>
          <strong>
            {formatTeamStatValue("goal_diff", team.goal_diff)}
          </strong>
          <span>Goal Diff</span>
        </div>

        <div>
          <strong>
            {leagueRank ? `#${leagueRank}` : "—"}
          </strong>
          <span>League</span>
        </div>
      </div>

      <div className="sc-team-profile-metrics">
        {metrics.map(([label, metric]) => (
          <TeamProfileMetric
            key={metric}
            team={team}
            label={label}
            metric={metric}
            rankMaps={rankMaps}
          />
        ))}
      </div>
    </section>
  );
}

/* NHL standings: Division / Wild Card / Conference / League. Order comes from the
   backend (points, P%, RW, ROW, W, head-to-head, GD) via standings_order. */
const STANDINGS_MODES = [
  { id: "league", label: "League" },
  { id: "conference", label: "Conference" },
  { id: "division", label: "Division" },
  { id: "wildcard", label: "Wild Card" },
];

function standingsFallbackCompare(a, b) {
  const pct = (t) => (t.gp > 0 ? t.pts / (t.gp * 2) : 0);
  return (
    b.pts - a.pts ||
    pct(b) - pct(a) ||
    b.rw - a.rw ||
    b.row - a.row ||
    b.w - a.w ||
    b.gf - b.ga - (a.gf - a.ga) ||
    b.gf - a.gf
  );
}

function buildStandingsRows(teamRows, standings) {
  const byId = new Map();
  (teamRows || []).forEach((t) => byId.set(String(teamRowId(t)), t));
  const src = Array.isArray(standings) && standings.length ? standings : teamRows || [];
  const out = src.map((row) => {
    const id = String(teamRowId(row));
    const team = byId.get(id) || {};
    return {
      ...team,
      ...row,
      team_id: id,
      conference: pickString(row?.conference, team?.conference, ""),
      division: pickString(row?.division, team?.division, ""),
      gp: safeInt(firstPresent(row?.gp, team?.gp), 0),
      w: safeInt(firstPresent(row?.w, row?.wins, team?.wins), 0),
      l: safeInt(firstPresent(row?.l, row?.losses, team?.losses), 0),
      otl: safeInt(firstPresent(row?.otl, team?.otl), 0),
      pts: safeInt(firstPresent(row?.pts, row?.points, team?.points), 0),
      rw: safeInt(firstPresent(row?.rw, team?.rw), 0),
      row: safeInt(firstPresent(row?.row, team?.row), 0),
      gf: safeInt(firstPresent(row?.gf, team?.gf), 0),
      ga: safeInt(firstPresent(row?.ga, team?.ga), 0),
      _order: safeInt(row?.standings_order, 0),
    };
  });
  const ordered = out.length > 0 && out.every((r) => r._order > 0);
  return out.sort((a, b) => (ordered ? a._order - b._order : standingsFallbackCompare(a, b)));
}

const CLINCH_TITLES = {
  p: "Clinched Presidents' Trophy",
  z: "Clinched conference",
  y: "Clinched division",
  x: "Clinched playoff spot",
  e: "Eliminated",
};

function StandingsRow({ t, rankLabel, data, extraClass = "" }) {
  const diff = t.gf - t.ga;
  const classes = [
    isUserTeamRow(t, data) ? "is-user-team-row" : "",
    t.clinch === "e" ? "is-eliminated" : "",
    extraClass,
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <tr className={classes}>
      <td className="is-rk">{rankLabel}</td>
      <td className="is-team">
        <TeamLogoMark team={t} size="table" />
        <span className="sc-standings-team-name">{teamDisplayLabel(t)}</span>
        {t.clinch ? (
          <span className={`sc-clinch-mark sc-clinch-mark--${t.clinch}`} title={CLINCH_TITLES[t.clinch] || ""}>
            {t.clinch}
          </span>
        ) : null}
      </td>
      <td>{t.gp}</td>
      <td>{t.w}</td>
      <td>{t.l}</td>
      <td>{t.otl}</td>
      <td className="is-pts">{t.pts}</td>
      <td>{t.gp > 0 ? (t.pts / (t.gp * 2)).toFixed(3).replace(/^0/, "") : ".000"}</td>
      <td className="is-opt">{t.rw}</td>
      <td className="is-opt">{t.row}</td>
      <td className="is-opt">{t.gf}</td>
      <td className="is-opt">{t.ga}</td>
      <td className={diff > 0 ? "is-pos" : diff < 0 ? "is-neg" : ""}>{diff > 0 ? `+${diff}` : diff}</td>
    </tr>
  );
}

const STANDINGS_COL_COUNT = 13;

/**
 * sections: [{ label, rows, rankLabel?: (i) => string, cutAfter?: n, cutLabel? }]
 */
function StandingsGroupTable({ title, note, sections, data }) {
  return (
    <section className="sc-standings-block">
      {title ? (
        <header>
          <strong>{title}</strong>
          {note ? <span>{note}</span> : null}
        </header>
      ) : null}
      <table className="sc-standings-table">
        <thead>
          <tr>
            <th className="is-rk">#</th>
            <th className="is-team">Team</th>
            <th>GP</th>
            <th>W</th>
            <th>L</th>
            <th>OTL</th>
            <th className="is-pts">PTS</th>
            <th>P%</th>
            <th className="is-opt">RW</th>
            <th className="is-opt">ROW</th>
            <th className="is-opt">GF</th>
            <th className="is-opt">GA</th>
            <th>DIFF</th>
          </tr>
        </thead>
        {sections.map((section) => (
          <tbody key={section.label || "rows"}>
            {section.label ? (
              <tr className={`sc-standings-section ${section.tone || ""}`}>
                <td colSpan={STANDINGS_COL_COUNT}>{section.label}</td>
              </tr>
            ) : null}
            {section.rows.length ? (
              section.rows.map((t, i) => (
                <React.Fragment key={t.team_id}>
                  <StandingsRow
                    t={t}
                    data={data}
                    rankLabel={section.rankLabel ? section.rankLabel(i) : i + 1}
                    extraClass={section.cutAfter && i < section.cutAfter ? "is-in" : ""}
                  />
                  {section.cutAfter && i === section.cutAfter - 1 && section.rows.length > section.cutAfter ? (
                    <tr className="sc-standings-cutline">
                      <td colSpan={STANDINGS_COL_COUNT}>
                        <span>{section.cutLabel || "Playoff line"}</span>
                      </td>
                    </tr>
                  ) : null}
                </React.Fragment>
              ))
            ) : (
              <tr>
                <td className="is-empty" colSpan={STANDINGS_COL_COUNT}>No teams yet.</td>
              </tr>
            )}
          </tbody>
        ))}
      </table>
    </section>
  );
}

function StandingsClinchLegend({ rows }) {
  if (!rows.some((t) => t && t.clinch)) return null;
  return (
    <p className="sc-clinch-legend">
      <b>p</b> Presidents' Trophy · <b>z</b> conference · <b>y</b> division · <b>x</b> playoff spot · <b>e</b> eliminated
    </p>
  );
}

function TeamStandingsBoard({ rows, data }) {
  const [mode, setMode] = useState("division");
  const standingsSrc = data?.franchiseState?.standings;
  const standings = useMemo(() => buildStandingsRows(rows, standingsSrc), [rows, standingsSrc]);
  const conferences = useMemo(() => {
    const confs = Array.from(new Set(standings.map((t) => t.conference).filter(Boolean)));
    // NHL order: Eastern first.
    return confs.sort((a, b) => (/east/i.test(a) ? -1 : /east/i.test(b) ? 1 : a.localeCompare(b)));
  }, [standings]);
  const divisionsOf = (conf) =>
    Array.from(
      new Set(standings.filter((t) => t.conference === conf).map((t) => t.division).filter(Boolean))
    ).sort();
  const confLabel = (conf) => (/conference/i.test(conf) ? conf : `${conf} Conference`);
  const divLabel = (div) => (/division/i.test(div) ? div : `${div} Division`);

  const renderConference = (conf) => {
    const confRows = standings.filter((t) => t.conference === conf);
    if (mode === "conference") {
      return (
        <StandingsGroupTable
          data={data}
          sections={[{ label: "", rows: confRows }]}
        />
      );
    }
    if (mode === "division") {
      return divisionsOf(conf).map((div) => (
        <StandingsGroupTable
          key={div}
          title={divLabel(div)}
          data={data}
          sections={[{ label: "", rows: confRows.filter((t) => t.division === div), cutAfter: 3, cutLabel: "Top 3 · division seeds" }]}
        />
      ));
    }
    // Wild card: NHL format. Top 3 per division qualify, then the two best
    // remaining clubs in the conference (WC1/WC2). Everyone below is out.
    const top = new Set();
    const sections = divisionsOf(conf).map((div) => {
      const leaders = confRows.filter((t) => t.division === div).slice(0, 3);
      leaders.forEach((t) => top.add(t.team_id));
      return { label: divLabel(div), rows: leaders };
    });
    const rest = confRows.filter((t) => !top.has(t.team_id));
    sections.push({
      label: "Wild Card",
      tone: "is-wildcard",
      rows: rest,
      cutAfter: 2,
      cutLabel: "Playoff line",
      rankLabel: (i) => (i < 2 ? `WC${i + 1}` : String(i + 1)),
    });
    return <StandingsGroupTable data={data} sections={sections} />;
  };

  let body;
  if (mode === "league" || !conferences.length) {
    body = (
      <div className="sc-standings-league">
        <StandingsGroupTable title="League" note="Points, then NHL tiebreakers" data={data} sections={[{ label: "", rows: standings }]} />
      </div>
    );
  } else {
    body = (
      <div className="sc-standings-confs">
        {conferences.map((conf) => (
          <div key={conf} className={`sc-standings-conf ${/east/i.test(conf) ? "is-east" : "is-west"}`}>
            <h3 className="sc-standings-conf__title">{confLabel(conf)}</h3>
            {renderConference(conf)}
          </div>
        ))}
      </div>
    );
  }

  return (
    <section className="sc-team-table-panel sc-standings-board">
      <div className="sc-team-scope-control sc-standings-modes" role="tablist" aria-label="Standings view">
        {STANDINGS_MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            role="tab"
            aria-selected={mode === m.id}
            className={mode === m.id ? "is-active" : ""}
            onClick={() => setMode(m.id)}
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="sc-standings-scroll">
        {standings.length ? body : <div className="sc-empty">Standings appear once the schedule is loaded.</div>}
        <StandingsClinchLegend rows={standings} />
      </div>
    </section>
  );
}

function TeamTab({ data, loadState }) {
  const rows = useMemo(() => {
    return data.teams?.length
      ? data.teams
      : data.team
        ? [data.team]
        : [];
  }, [data.teams, data.team]);

  const [view, setView] = useState("standings");
  const [scope, setScope] = useState("league");
  const [search, setSearch] = useState("");
  const [conference, setConference] = useState("all");
  const [division, setDivision] = useState("all");
  const [sortKey, setSortKey] = useState("points");
  const [sortDir, setSortDir] = useState("desc");
  const [selectedTeamId, setSelectedTeamId] = useState("");

  const rankMaps = useMemo(
    () => buildTeamRankMaps(rows),
    [rows]
  );

  useEffect(() => {
    if (!rows.length) return;

    const currentExists = rows.some(
      (team) =>
        teamRowId(team) === selectedTeamId
    );

    if (currentExists) return;

    const preferredTeam =
      rows.find((team) =>
        isUserTeamRow(team, data)
      ) || rows[0];

    setSelectedTeamId(
      teamRowId(preferredTeam)
    );
  }, [rows, selectedTeamId, data]);

  const conferences = useMemo(() => {
    return Array.from(
      new Set(
        rows
          .map((team) =>
            pickString(team?.conference)
          )
          .filter(Boolean)
      )
    ).sort();
  }, [rows]);

  const divisions = useMemo(() => {
    const eligibleRows =
      conference === "all"
        ? rows
        : rows.filter(
            (team) =>
              normalizeTeamIdentity(
                team?.conference
              ) === conference
          );

    return Array.from(
      new Set(
        eligibleRows
          .map((team) =>
            pickString(team?.division)
          )
          .filter(Boolean)
      )
    ).sort();
  }, [rows, conference]);

  useEffect(() => {
    if (division === "all") return;

    const divisionStillExists =
      divisions.some(
        (item) =>
          normalizeTeamIdentity(item) ===
          division
      );

    if (!divisionStillExists) {
      setDivision("all");
    }
  }, [division, divisions]);

  const filteredTeams = useMemo(() => {
    return filterTeamRows({
      rows,
      search,
      conference,
      division,
      scope,
      data,
    });
  }, [
    rows,
    search,
    conference,
    division,
    scope,
    data,
  ]);

  const sortedTeams = useMemo(() => {
    return sortTeamRows(
      filteredTeams,
      sortKey,
      sortDir
    ).map((team, index) => ({
      ...team,
      _viewRank: index + 1,
    }));
  }, [filteredTeams, sortKey, sortDir]);

  const selectedTeam = useMemo(() => {
    return (
      rows.find(
        (team) =>
          teamRowId(team) ===
          selectedTeamId
      ) ||
      rows.find((team) =>
        isUserTeamRow(team, data)
      ) ||
      rows[0] ||
      null
    );
  }, [rows, selectedTeamId, data]);

  const handleSort = useCallback(
    (key) => {
      if (key === sortKey) {
        setSortDir((current) =>
          current === "desc"
            ? "asc"
            : "desc"
        );
        return;
      }

      setSortKey(key);

      if (key === "name") {
        setSortDir("asc");
        return;
      }

      setSortDir(
        TEAM_METRIC_DIRECTIONS[key] ||
          "desc"
      );
    },
    [sortKey]
  );

  const handleViewChange =
    useCallback((nextView) => {
      setView(nextView.id);
      setSortKey(nextView.defaultSort);
      setSortDir(nextView.defaultDir);
    }, []);

  const resetFilters = useCallback(() => {
    setScope("league");
    setSearch("");
    setConference("all");
    setDivision("all");

    const currentView =
      TEAM_STAT_VIEWS.find(
        (item) => item.id === view
      ) || TEAM_STAT_VIEWS[0];

    setSortKey(currentView.defaultSort);
    setSortDir(currentView.defaultDir);
  }, [view]);

  const standingsSrc = data?.franchiseState?.standings;
  const standingsRankMap = useMemo(() => {
    const map = new Map();
    buildStandingsRows(rows, standingsSrc).forEach((team, index) => {
      map.set(String(team.team_id), index + 1);
    });
    return map;
  }, [rows, standingsSrc]);

  const sortLabel = useMemo(() => {
    const base = getTeamColumnDefinitions({ data, rankMaps, onSort: () => {} });
    const hit = Object.values(base).find((c) => c && c.sortKey === sortKey);
    return hit?.label || String(sortKey || "").toUpperCase();
  }, [data, rankMaps, sortKey]);

  const columnDefinitions = useMemo(
    () =>
      getTeamColumnDefinitions({
        data,
        rankMaps,
        onSort: handleSort,
        sortKey,
        sortLabel,
        standingsRankMap,
      }),
    [data, rankMaps, handleSort, sortKey, sortLabel, standingsRankMap]
  );

  const columns = (TEAM_COLUMN_PRESETS[view] || [])
    .map((columnKey, index, keys) => {
      const column = columnDefinitions[columnKey];
      if (!column) return null;
      const group = teamColumnGroup(view, columnKey);
      const previous = index > 0 ? teamColumnGroup(view, keys[index - 1]) : "";
      return {
        ...column,
        group,
        className: [column.className, group && group !== previous ? "is-group-start" : ""]
          .filter(Boolean)
          .join(" "),
      };
    })
    .filter(Boolean)
    // A column with no value on any club (BLK, MISS, SH% CF, HD splits the sim
    // doesn't track) printed 32 rows of "—" / 0. Drop it instead.
    .filter((column) => {
      if (TEAM_ALWAYS_SHOWN_COLUMNS.has(column.key) || !rows.length) return true;
      return rows.some((team) => {
        const v = Number(team?.[column.key]);
        return Number.isFinite(v) && v !== 0;
      });
    });
  const wideTable = columns.length >= 16;

  if (
    loadState === "loading" &&
    !rows.length
  ) {
    return (
      <div className="sc-team-state-message">
        <strong>
          Loading team statistics
        </strong>
        <span>
          Preparing league comparison data.
        </span>
      </div>
    );
  }

  if (
    loadState === "error" &&
    !rows.length
  ) {
    return (
      <div className="sc-team-state-message is-error">
        <strong>
          Team statistics unavailable
        </strong>
        <span>
          The league data could not be loaded.
        </span>
      </div>
    );
  }

  return (
    <div className="sc-team-stats-workspace">
      <TeamStatsToolbar
        view={view}
        onViewChange={handleViewChange}
        scope={scope}
        onScopeChange={setScope}
        search={search}
        onSearchChange={setSearch}
        conference={conference}
        onConferenceChange={setConference}
        division={division}
        onDivisionChange={setDivision}
        conferences={conferences}
        divisions={divisions}
        visibleCount={sortedTeams.length}
        totalCount={rows.length}
        onReset={resetFilters}
      />

      {view === "standings" ? (
        <TeamStandingsBoard rows={rows} data={data} />
      ) : (
      <section className="sc-team-table-panel">
        {wideTable ? (
          <div className="sc-team-scroll-hint">
            Scroll sideways. Rank and team stay pinned.
          </div>
        ) : null}
        <DataTable
          columns={columns}
          rows={sortedTeams}
          sortKey={sortKey}
          sortDir={sortDir}
          tableClassName={`sc-team-stats-table${wideTable ? " is-wide" : ""}`}
          empty="No teams match the current filters."
          getRowId={(team) =>
            teamRowId(team)
          }
          selectedRowId={selectedTeamId}
          onRowClick={(team) =>
            setSelectedTeamId(
              teamRowId(team)
            )
          }
          rowAriaLabel={(team) =>
            `Select ${teamDisplayLabel(
              team
            )}`
          }
          rowClassName={(team) =>
            isUserTeamRow(team, data)
              ? "is-user-team-row"
              : ""
          }
        />
      </section>
      )}

      <TeamStatsProfile
        team={selectedTeam}
        data={data}
        view={view}
        rankMaps={rankMaps}
      />
    </div>
  );
}

/* =========================================================
   LEADERS TAB
========================================================= */

function LeadersTab({ data }) {
  const [category, setCategory] = useState("points");
  const [page, setPage] = useState(1);

  const teams = data?.teams || [];
  const franchiseState =
    data?.franchiseState || null;

  const categories = [
    {
      id: "points",
      label: "Points",
      rows:
        rowsByBackendRank(
          data.skaters,
          "league_rank_pts",
          40
        ).length
          ? rowsByBackendRank(
              data.skaters,
              "league_rank_pts",
              40
            )
          : rankRows(
              data.skaters,
              "pts"
            ).slice(0, 40),
      metric: "pts",
      metricLabel: "PTS",
      formatter: (row) =>
        fmtZero(row.pts),
    },
    {
      id: "goals",
      label: "Goals",
      rows:
        rowsByBackendRank(
          data.skaters,
          "league_rank_goals",
          40
        ).length
          ? rowsByBackendRank(
              data.skaters,
              "league_rank_goals",
              40
            )
          : rankRows(
              data.skaters,
              "g"
            ).slice(0, 40),
      metric: "g",
      metricLabel: "G",
      formatter: (row) =>
        fmtZero(row.g),
    },
    {
      id: "assists",
      label: "Assists",
      rows:
        rowsByBackendRank(
          data.skaters,
          "league_rank_assists",
          40
        ).length
          ? rowsByBackendRank(
              data.skaters,
              "league_rank_assists",
              40
            )
          : rankRows(
              data.skaters,
              "a"
            ).slice(0, 40),
      metric: "a",
      metricLabel: "A",
      formatter: (row) =>
        fmtZero(row.a),
    },
    {
      id: "war",
      label: "WAR",
      rows:
        rowsByBackendRank(
          data.skaters,
          "league_rank_war",
          40
        ).length
          ? rowsByBackendRank(
              data.skaters,
              "league_rank_war",
              40
            )
          : rankRows(
              data.skaters.filter((row) =>
                hasRealNumber(row.war)
              ),
              "war"
            ).slice(0, 40),
      metric: "war",
      metricLabel: "WAR",
      formatter: (row) =>
        fmtMaybeTwo(row.war),
    },
    {
      id: "save_pct",
      label: "Save %",
      rows:
        rowsByBackendRank(
          data.goalies,
          "league_rank_sv_pct",
          40
        ).length
          ? rowsByBackendRank(
              data.goalies,
              "league_rank_sv_pct",
              40
            )
          : rankRows(
              data.goalies.filter(
                (row) =>
                  safe(row.gp, 0) >= 5
              ),
              "sv_pct"
            ).slice(0, 40),
      metric: "sv_pct",
      metricLabel: "SV%",
      formatter: (row) =>
        fmtSavePct(row.sv_pct),
    },
    {
      id: "gsax",
      label: "Goals saved above expected",
      rows:
        rowsByBackendRank(
          data.goalies,
          "league_rank_gsax",
          40
        ).length
          ? rowsByBackendRank(
              data.goalies,
              "league_rank_gsax",
              40
            )
          : rankRows(
              data.goalies.filter((row) =>
                hasRealNumber(row.gsax)
              ),
              "gsax"
            ).slice(0, 40),
      metric: "gsax",
      metricLabel: "Goals saved above expected",
      formatter: (row) =>
        fmtMaybeOne(row.gsax),
    },
  ];

  const active =
    categories.find(
      (item) => item.id === category
    ) || categories[0];

  useEffect(() => {
    setPage(1);
  }, [category]);

  const columns = [
    {
      label: "RK",
      key: "rank",
      className: "is-rank-col",
      render: (row, index) => (
        <span className="sc-leader-rank">
          {String(
            row._rank ||
              (page - 1) * 12 +
                index +
                1
          ).padStart(2, "0")}
        </span>
      ),
    },
    {
      label:
        active.id === "save_pct" ||
        active.id === "gsax"
          ? "Goalie"
          : "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope="league"
          teams={teams}
          franchiseState={franchiseState}
        />
      ),
    },
    {
      label: active.metricLabel,
      align: "right",
      render: (row) => (
        <strong className="sc-leader-primary">
          {active.formatter(row)}
        </strong>
      ),
    },
    {
      label:
        active.id === "save_pct" ||
        active.id === "gsax"
          ? "Workload"
          : "Rate",
      align: "right",
      render: (row) =>
        normalizePosition(row.position) ===
        "G"
          ? `${fmtZero(row.gp)} GP · ${fmtZero(
              row.sa
            )} SA`
          : `${fmtTwo(
              row.points_per_game
            )} P/GP · ${formatSmallTOI(
              row
            )}`,
    },
  ];

  const podium = active.rows.slice(0, 3);
  const seasonIdle = !active.rows.length;

  return (
    <div className="sc-leaders-workspace">
      <header className="sc-leader-category-header">
        <div>
          <span>LEAGUE LEADERS</span>
          <strong>{active.label}</strong>
        </div>

        <nav aria-label="Leader category">
          {categories.map((item) => (
            <button
              key={item.id}
              type="button"
              className={
                category === item.id
                  ? "is-active"
                  : ""
              }
              onClick={() =>
                setCategory(item.id)
              }
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      {seasonIdle ? (
        <div className="sc-season-pending">
          <h2>Season Not Started</h2>
          <p>
            Counting stats and leaderboards unlock once the franchise calendar reaches opening night.
            Returning context stays on the Team Stats and Awards boards until then.
          </p>
        </div>
      ) : (
        <>
      <section className="sc-leader-podium">
        {podium.map((row, index) => (
          <article
            key={`podium-${active.id}-${row.player_id}`}
          >
            <span>#{index + 1}</span>
            <PlayerAvatar
              player={row}
              teams={teams}
              franchiseState={franchiseState}
            />
            <strong>{row.name}</strong>
            <em>
              {getPlayerTeamLabel(row)}
            </em>
            <b>{active.formatter(row)}</b>
          </article>
        ))}
      </section>

      <PagedDataTable
        columns={columns}
        rows={active.rows}
        page={page}
        onPageChange={setPage}
        pageSize={12}
        density="compact"
        tableClassName="sc-leader-table-v2"
        empty="No ranked rows are available."
      />
        </>
      )}
    </div>
  );
}


/* =========================================================
   AWARDS TAB — CLEAN GROUPED BOARD
========================================================= */

const AWARD_GROUPS = {
  nhl: "nhl",
  custom: "custom",
};

const NHL_AWARD_DEFINITIONS = {
  hart: {
    shortLabel: "Hart",
    label: "Hart Memorial Trophy",
    type: "skater",
    primaryMetricLabel: "WAR",
    description:
      "Most valuable player to his team. Uses production, WAR, usage, team success, and all-situation value.",
    aliases: ["hart", "hart memorial trophy", "mvp"],
  },
  art_ross: {
    shortLabel: "Art Ross",
    label: "Art Ross Trophy",
    type: "skater",
    primaryMetricLabel: "PTS",
    description: "Awarded to the league leader in total points.",
    aliases: ["art ross", "art ross trophy", "art_ross", "points leader"],
  },
  rocket: {
    shortLabel: "Rocket",
    label: "Rocket Richard Trophy",
    type: "skater",
    primaryMetricLabel: "G",
    description: "Awarded to the league leader in goals.",
    aliases: ["rocket", "rocket richard", "rocket richard trophy", "goals leader"],
  },
  norris: {
    shortLabel: "Norris",
    label: "James Norris Trophy",
    type: "skater",
    primaryMetricLabel: "WAR",
    description:
      "Best all-around defenseman. Uses WAR, points, TOI, xGF%, CF%, and defensive value.",
    aliases: ["norris", "norris trophy", "james norris"],
  },
  selke: {
    shortLabel: "Selke",
    label: "Frank J. Selke Trophy",
    type: "skater",
    primaryMetricLabel: "DEF",
    description:
      "Best defensive forward. Uses defensive value, PK usage, faceoff value, shot suppression, and two-way play.",
    aliases: ["selke", "selke trophy", "defensive forward"],
  },
  calder: {
    shortLabel: "Calder",
    label: "Calder Memorial Trophy",
    type: "skater",
    primaryMetricLabel: "Rookie",
    description:
      "Best rookie. Uses rookie production, role difficulty, WAR, and team importance.",
    aliases: ["calder", "calder trophy", "rookie"],
  },
  vezina: {
    shortLabel: "Vezina",
    label: "Vezina Trophy",
    type: "goalie",
    primaryMetricLabel: "SV%",
    description:
      "Best goaltender. Uses SV%, GAA, GSAx, quality starts, workload, and consistency.",
    aliases: ["vezina", "vezina trophy", "best goalie"],
  },
  jennings: {
    shortLabel: "Jennings",
    label: "William M. Jennings Trophy",
    type: "team",
    primaryMetricLabel: "GA",
    description:
      "Awarded to the team/goaltenders with the fewest goals against.",
    aliases: ["jennings", "william jennings", "fewest goals against"],
  },
  presidents: {
    shortLabel: "Presidents",
    label: "Presidents’ Trophy",
    type: "team",
    primaryMetricLabel: "PTS",
    description: "Awarded to the team with the most standings points.",
    aliases: ["presidents", "presidents trophy", "best team", "most points"],
  },
};

const CUSTOM_AWARD_DEFINITIONS = {
  gretzky_offense: {
    shortLabel: "Gretzky Offense",
    label: "Wayne Gretzky Best Offensive Player",
    type: "skater",
    primaryMetricLabel: "OFF",
    description:
      "Best offensive monster. Uses points, goals, assists, iXG, xA, P/60, PP production, and offensive impact.",
    aliases: [
      "gretzky",
      "wayne gretzky",
      "wayne gretzky best overall offensive player",
      "best overall offensive player",
      "best offensive player",
      "offensive player",
      "overall offensive",
    ],
  },
  mcdavid_transition: {
    shortLabel: "McDavid Transition",
    label: "Connor McDavid Transition King",
    type: "skater",
    primaryMetricLabel: "Rush",
    description:
      "Best rush and transition driver. Uses controlled entries, speed-style impact, chance creation, and production.",
    aliases: ["mcdavid", "connor mcdavid", "transition king", "rush driver", "transition"],
  },
  datsyuk_two_way: {
    shortLabel: "Datsyuk Two-Way",
    label: "Pavel Datsyuk Two-Way Wizard",
    type: "skater",
    primaryMetricLabel: "2-Way",
    description:
      "Best skill-plus-defense forward. Uses takeaways, CF%, xGF%, defensive impact, and offensive production.",
    aliases: ["datsyuk", "pavel datsyuk", "two way", "two-way", "two way wizard"],
  },
  chara_shutdown: {
    shortLabel: "Chara Shutdown",
    label: "Zdeno Chara Shutdown Defender",
    type: "skater",
    primaryMetricLabel: "DEF",
    description:
      "Best defensive defenseman. Uses blocks, hits, defensive impact, xGA suppression, and hard minutes.",
    aliases: ["chara", "zdeno chara", "shutdown defender", "shutdown defenseman"],
  },
  hasek_goalie: {
    shortLabel: "Hasek Saver",
    label: "Dominik Hasek Chaos-Saver Award",
    type: "goalie",
    primaryMetricLabel: "Goals saved above expected",
    description:
      "Goalie who steals the most value above expected. Uses GSAx, SV%, high-danger SV%, and workload.",
    aliases: ["hasek", "dominik hasek", "chaos saver", "chaos-saver", "steal value"],
  },
};

function normalizeAwardText(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/[’']/g, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function awardAliasMatches(definition, awardKey, awardLabel) {
  const key = normalizeAwardText(awardKey);
  const label = normalizeAwardText(awardLabel);
  const combined = `${key} ${label}`.trim();

  return (definition.aliases || []).some((alias) => {
    const cleanAlias = normalizeAwardText(alias);
    return key === cleanAlias || label === cleanAlias || combined.includes(cleanAlias);
  });
}

function findStrictAwardDefinition(awardKey, awardLabel = "") {
  const key = normalizeAwardText(awardKey);
  const label = normalizeAwardText(awardLabel);

  for (const [definitionKey, definition] of Object.entries(NHL_AWARD_DEFINITIONS)) {
    if (
      key === normalizeAwardText(definitionKey) ||
      label === normalizeAwardText(definitionKey) ||
      awardAliasMatches(definition, awardKey, awardLabel)
    ) {
      return {
        key: definitionKey,
        group: AWARD_GROUPS.nhl,
        ...definition,
      };
    }
  }

  for (const [definitionKey, definition] of Object.entries(CUSTOM_AWARD_DEFINITIONS)) {
    if (
      key === normalizeAwardText(definitionKey) ||
      label === normalizeAwardText(definitionKey) ||
      awardAliasMatches(definition, awardKey, awardLabel)
    ) {
      return {
        key: definitionKey,
        group: AWARD_GROUPS.custom,
        ...definition,
      };
    }
  }

  return null;
}

function humanizeAwardLabel(value) {
  const raw = pickString(value, "Custom Award").replace(/[_-]+/g, " ").trim();
  return raw.replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function genericAwardDefinition(awardKey, awardLabel = "", row = null) {
  const key = normalizeAwardText(awardKey).replace(/\s+/g, "_") || "custom_award";
  const label = humanizeAwardLabel(awardLabel || awardKey);
  const position = normalizePosition(firstPresent(row?.position, row?.pos));
  const isTeam =
    row &&
    firstPresent(row?.team_id, row?.id) !== undefined &&
    firstPresent(row?.player_id, row?.player_name, row?.full_name) === undefined &&
    position !== "G";

  return {
    key,
    group: AWARD_GROUPS.custom,
    shortLabel: label,
    label,
    type: isTeam ? "team" : position === "G" ? "goalie" : "skater",
    primaryMetricLabel: "Score",
    description: "Backend award watch candidate.",
  };
}

function getAwardDefinitionList(view) {
  const source =
    view === AWARD_GROUPS.nhl
      ? NHL_AWARD_DEFINITIONS
      : CUSTOM_AWARD_DEFINITIONS;

  return Object.entries(source).map(([key, definition]) => ({
    key,
    ...definition,
  }));
}

function getAwardPrimaryMetric(row) {
  const key = String(row.award_key || "");

  if (key === "art_ross") return fmtZero(row.pts);
  if (key === "rocket" && !hasRealNumber(row.score)) return fmtZero(row.g);
  if (key === "presidents") return fmtZero(row.points);
  if (key === "jennings") return fmtZero(row.ga);
  if (key === "vezina") return fmtPct(row.sv_pct, 3);
  if (key === "hasek_goalie") return fmtMaybeOne(row.gsax);
  if (row.award_subjective && row.reason) return "Case";

  if (row.position === "G") return fmtPct(row.sv_pct, 3);
  if (row._kind === "team") return fmtZero(row.points);

  return row.score === undefined || row.score === null
    ? fmtZero(row.pts)
    : fmtOne(row.score);
}

function getAwardSecondaryLine(row) {
  if (row.position === "G") {
    return `GAA ${fmtTwo(row.gaa)} · GSAx ${fmtMaybeOne(row.gsax)} · ${fmtZero(row.wins)}W`;
  }

  if (row._kind === "team") {
    return `${fmtZero(row.wins)}-${fmtZero(row.losses)}-${fmtZero(row.otl)} · GF ${fmtZero(row.gf)} · GA ${fmtZero(row.ga)}`;
  }

  const xgf = fmtMaybePct(row.xgf_pct);
  return `${fmtZero(row.g)}G · ${fmtZero(row.a)}A · ${fmtZero(row.pts)} PTS${xgf && xgf !== "—" ? ` · ${xgf} x Goal Share` : ""}`;
}

function getAwardBoardSummary(rows, teamId, teamInfo = {}) {
  const teamKeys = new Set(
    [
      teamId,
      teamInfo?.team_id,
      teamInfo?.id,
      teamInfo?.abbrev,
      teamInfo?.abbr,
      teamInfo?.team_abbrev,
      teamInfo?.name,
      teamInfo?.team_name,
      teamInfo?.full_name,
    ]
      .map((value) => String(value || "").toLowerCase().trim())
      .filter(Boolean)
  );
  const leaders = rows.filter((row) => safeInt(row.rank, 0) === 1);
  const myTeamLeaders = leaders.filter((row) => {
    const rowKeys = [
      row.team_id,
      row.team,
      row.team_abbrev,
      row.abbrev,
      row.team_name,
      row.name,
    ].map((value) => String(value || "").toLowerCase().trim());
    return rowKeys.some((value) => value && teamKeys.has(value));
  });

  return {
    awardCount: new Set(rows.map((row) => row.award_key)).size,
    candidateCount: rows.length,
    leaderCount: leaders.length,
    myTeamLeaderCount: myTeamLeaders.length,
  };
}

function AwardsTab({ data }) {
  const [awardView, setAwardView] = useState(AWARD_GROUPS.nhl);

  // Award candidates carry a thin stat line (assists missing, goals stale).
  // Read G / A / PTS from the live skater ledger, and rank inside each race.
  const skaterById = new Map(
    (data.skaters || []).map((sk) => [String(sk.player_id || sk.id || ""), sk])
  );
  const raceCount = {};
  const backendAwards = buildAwardsRowsFromPayload(data.awardsWatch, data.teamId).map((row) => {
    const live = skaterById.get(String(row.player_id || row.id || ""));
    raceCount[row.award_key] = (raceCount[row.award_key] || 0) + 1;
    const rank = raceCount[row.award_key];
    return live
      ? {
          ...row,
          rank,
          g: live.g,
          a: live.a,
          pts: live.pts,
          xgf_pct: firstPresent(live.xgf_pct, row.xgf_pct),
          // Candidates carry the numeric team id as "abbr", which drew "13" in
          // the logo bubble. Use the ledger's team identity.
          team_id: live.team_id ?? row.team_id,
          team_abbr: live.team_abbr ?? row.team_abbr,
          team: live.team ?? row.team,
          team_name: live.team_name ?? row.team_name,
          team_logo_src: live.team_logo_src ?? row.team_logo_src,
        }
      : { ...row, rank };
  });
  const allRows = mergeAwardRows(backendAwards, []);

  const rows = allRows
    .filter((row) => row.award_group === awardView)
    .slice(0, 25);

  const definitions = getAwardDefinitionList(awardView);
  const summary = getAwardBoardSummary(rows, data.teamId, data.teamInfo);

  const columns = [
    {
      label: "Award",
      render: (row) => (
        <div className="sc-awards-award-cell">
          <strong>{row.award_short_label || row.award_label}</strong>
          <span>{row.award_label}</span>
        </div>
      ),
    },
    {
      label: "Rank",
      align: "right",
      render: (row) => (
        <span className={`sc-awards-rank ${safeInt(row.rank, 0) === 1 ? "is-leader" : ""}`}>
          #{row.rank || 1}
        </span>
      ),
    },
    {
      label: "Candidate",
      render: (row) =>
        row._kind === "team" ? (
          <TeamNameCell team={row} />
        ) : (
          <PlayerNameCell player={row} />
        ),
    },
    {
      label: "Main",
      align: "right",
      render: (row) => (
        <span className="sc-awards-primary-metric">
          {getAwardPrimaryMetric(row)}
        </span>
      ),
    },
    {
      label: "Profile",
      render: (row) => (
        <span className="sc-awards-profile-line">
          {getAwardSecondaryLine(row)}
        </span>
      ),
    },
  ];

  const leaderRows = rows.filter((row) => safeInt(row.rank, 0) === 1).slice(0, 6);

  return (
    <div className="sc-awards-board">
      <section className="sc-awards-subtabs">
        <button
          type="button"
          className={awardView === AWARD_GROUPS.nhl ? "is-active" : ""}
          onClick={() => setAwardView(AWARD_GROUPS.nhl)}
        >
          <strong>NHL Awards</strong>
          <span>Official trophies only</span>
        </button>

        <button
          type="button"
          className={awardView === AWARD_GROUPS.custom ? "is-active" : ""}
          onClick={() => setAwardView(AWARD_GROUPS.custom)}
        >
          <strong>Franchise Awards</strong>
          <span>Custom analytics awards only</span>
        </button>
      </section>

      <section className="sc-awards-summary-strip">
        <div>
          <span>Awards</span>
          <strong>{summary.awardCount}</strong>
        </div>
        <div>
          <span>Candidates</span>
          <strong>{summary.candidateCount}</strong>
        </div>
        <div>
          <span>Leaders</span>
          <strong>{summary.leaderCount}</strong>
        </div>
        <div>
          <span>My Team Leaders</span>
          <strong>{summary.myTeamLeaderCount}</strong>
        </div>
      </section>

      <section className="sc-awards-main-grid">
        <Section
          eyebrow="Awards Watch"
          title={
            awardView === AWARD_GROUPS.nhl
              ? "Official NHL Award Races"
              : "Franchise Award Races"
          }
          right={<Pill>{rows.length} / 25 rows</Pill>}
        >
          <DataTable
            columns={columns}
            rows={rows}
            empty={
              awardView === AWARD_GROUPS.nhl
                ? "No official NHL award candidates found."
                : "No made-up award candidates found."
            }
          />
        </Section>

        <Section
          eyebrow="Current Leaders"
          title={awardView === AWARD_GROUPS.nhl ? "Trophy Leaders" : "Custom Award Leaders"}
        >
          <div className="sc-awards-leader-list">
            {leaderRows.length ? (
              leaderRows.map((row) => (
                <AwardLeaderCard key={`${row.award_key}-${row.player_id || row.team_id}`} row={row} />
              ))
            ) : (
              <div className="sc-empty">No leaders found for this award group.</div>
            )}
          </div>
        </Section>
      </section>

      <section className="sc-awards-rules-row">
        <Section
          eyebrow="Award Rules"
          title={awardView === AWARD_GROUPS.nhl ? "Official Criteria" : "Custom Criteria"}
        >
          <div className="sc-awards-rule-grid">
            {definitions.map((definition) => (
              <article key={definition.key} className="sc-awards-rule-card">
                <strong>{definition.shortLabel}</strong>
                <span>{definition.description}</span>
              </article>
            ))}
          </div>
        </Section>
      </section>
    </div>
  );
}

function AwardLeaderCard({ row }) {
  return (
    <article className={`sc-awards-leader-card ${row.award_group === AWARD_GROUPS.custom ? "is-custom" : ""}`}>
      {row.player_id ? (
        <PlayerHeadshot player={row} size="md" className="sc-leader-card-face__shot" style={{ "--size": "var(--scx-leader-face, 56px)" }} showFlag={false} preferPhoto />
      ) : row.team_id ? (
        <TeamLogoMark team={row} size="table" />
      ) : null}
      <div>
        <span>{row.award_short_label || row.award_label}</span>
        <strong>{row.name || row.team_id || row.team || "—"}</strong>
        <em>{getAwardSecondaryLine(row)}</em>
      </div>

      <b>{getAwardPrimaryMetric(row)}</b>
    </article>
  );
}

function buildAwardsRowsFromPayload(awardsWatch, teamId) {
  if (!awardsWatch || typeof awardsWatch !== "object") return [];

  const rows = [];

  Object.entries(awardsWatch).forEach(([awardKey, value]) => {
    const values =
      Array.isArray(value)
        ? value
        : value && typeof value === "object"
          ? [value]
          : [];

    values.forEach((row, index) => {
      const rawAwardLabel = pickString(
        row?.award_label,
        row?.award,
        row?.trophy,
        row?.name_of_award,
        awardKey
      );

      const definition =
        findStrictAwardDefinition(awardKey, rawAwardLabel) ||
        genericAwardDefinition(awardKey, rawAwardLabel, row);

      const normalized = normalizeAwardCandidateEntity(row, index, teamId, definition.type);

      rows.push({
        ...normalized,
        award_key: definition.key,
        award_group: definition.group,
        award_type: definition.type,
        award_label: definition.label.toUpperCase(),
        award_short_label: definition.shortLabel.toUpperCase(),
        official: row?.official !== false && definition.group !== "custom",
        watch_type: row?.watch_type || (definition.group === "custom" ? "custom_franchise_award" : "official_live_race"),
        ceremony_enabled: row?.ceremony_enabled,
        display_metric: row?.display_metric || definition.metric || "",
        calculation_quality: row?.calculation_quality || "full",
        eligibility_confidence: row?.eligibility_confidence,
        award_description: definition.description,
        award_subjective: Boolean(row?.award_subjective),
        rank: safeInt(firstPresent(row?.rank), index + 1),
        score: pickStat(
          row?.score,
          row?.award_score,
          row?.analytics_rating,
          normalized.analytics_rating,
          normalized.pts,
          normalized.points,
          0
        ),
        reason: pickString(
          row?.award_rationale,
          row?.reason,
          row?.explanation,
          definition.description
        ),
      });
    });
  });

  return dedupeAwardRows(rows)
    .sort((a, b) => {
      const awardCompare = String(a.award_label).localeCompare(String(b.award_label));
      if (awardCompare !== 0) return awardCompare;
      return safeInt(a.rank, 999) - safeInt(b.rank, 999);
    })
    .slice(0, 80);
}

function mergeAwardRows(backendRows, fallbackRows) {
  const merged = [...(backendRows || [])];
  const backendKeys = new Set(merged.map((row) => row.award_key));

  (fallbackRows || []).forEach((row) => {
    if (!backendKeys.has(row.award_key)) {
      merged.push({ ...row, estimated: true });
    }
  });

  return dedupeAwardRows(merged).sort((a, b) => {
    const groupCompare = String(a.award_group).localeCompare(String(b.award_group));
    if (groupCompare !== 0) return groupCompare;
    const awardCompare = String(a.award_label).localeCompare(String(b.award_label));
    if (awardCompare !== 0) return awardCompare;
    return safeInt(a.rank, 999) - safeInt(b.rank, 999);
  });
}

function normalizeAwardCandidateEntity(row, index, teamId, awardType) {
  if (awardType === "team") {
    return normalizeTeam(row, index);
  }

  if (awardType === "goalie") {
    return normalizeGoalie(row, index, teamId);
  }

  if (isGoalieRow(row)) {
    return normalizeGoalie(row, index, teamId);
  }

  return normalizeSkater(row, index, teamId);
}

function dedupeAwardRows(rows) {
  const seen = new Set();

  return (rows || []).filter((row) => {
    const entityId = pickString(
      row.player_id,
      row.team_id,
      row.id,
      row.name,
      row.player_name,
      "unknown"
    );

    const key = `${row.award_key}_${entityId}_${row.rank}`;

    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}


/* =========================================================
   TRENDS TAB
========================================================= */

function TrendsTab({
  data,
  players,
  goalies,
  games,
  scope = "team",
  onSelectPlayer = () => {},
}) {
  const recentGames = Array.isArray(games)
    ? games.slice(-20)
    : [];
  const last10 = recentGames.slice(-10);
  const previous10 = recentGames.slice(
    -20,
    -10
  );

  const average = (rows, getter) => {
    if (!rows.length) return null;

    return (
      rows.reduce(
        (sum, row) =>
          sum + safe(getter(row), 0),
        0
      ) / rows.length
    );
  };

  const last10Goals = average(
    last10,
    (game) =>
      safe(game.home_goals) +
      safe(game.away_goals)
  );
  const previous10Goals = average(
    previous10,
    (game) =>
      safe(game.home_goals) +
      safe(game.away_goals)
  );
  const last10Shots = average(
    last10,
    (game) =>
      safe(game.home_shots) +
      safe(game.away_shots)
  );
  const previous10Shots = average(
    previous10,
    (game) =>
      safe(game.home_shots) +
      safe(game.away_shots)
  );

  const hasGoalComparison =
    last10Goals !== null &&
    previous10Goals !== null;
  const hasShotComparison =
    last10Shots !== null &&
    previous10Shots !== null;

  const playerTrendRows = [...players]
    .filter(
      (player) =>
        hasRealNumber(
          firstPresent(
            player?.last_10_points,
            player?.last10_points,
            player?.recent_points
          )
        ) ||
        hasRealNumber(
          firstPresent(
            player?.last_10_war,
            player?.last10_war,
            player?.recent_war
          )
        )
    )
    .sort(
      (a, b) =>
        safe(
          firstPresent(
            b?.last_10_points,
            b?.last10_points,
            b?.recent_points
          ),
          0
        ) -
        safe(
          firstPresent(
            a?.last_10_points,
            a?.last10_points,
            a?.recent_points
          ),
          0
        )
    )
    .slice(0, 8);

  const goalieTrendRows = [...goalies]
    .filter(
      (goalie) =>
        hasRealPct(
          firstPresent(
            goalie?.last_10_sv_pct,
            goalie?.last10_sv_pct,
            goalie?.recent_sv_pct
          )
        )
    )
    .sort(
      (a, b) =>
        normalizePct(
          firstPresent(
            b?.last_10_sv_pct,
            b?.last10_sv_pct,
            b?.recent_sv_pct
          ),
          0
        ) -
        normalizePct(
          firstPresent(
            a?.last_10_sv_pct,
            a?.last10_sv_pct,
            a?.recent_sv_pct
          ),
          0
        )
    )
    .slice(0, 4);

  const processLeaders = [...players]
    .filter(
      (player) =>
        safe(player.gp, 0) >= 8 &&
        hasRealPct(player.xgf_pct)
    )
    .sort(
      (a, b) =>
        normalizePct(b.xgf_pct, 0) -
        normalizePct(a.xgf_pct, 0)
    )
    .slice(0, 5);

  return (
    <div className="sc-tab-page sc-trends-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>TRENDS</span>
          <strong>
            {scope === "team"
              ? "My Team Movement"
              : "League Movement"}
          </strong>
          <em>
            Pace and process since opening night
          </em>
        </div>
      </header>

      <section className="sc-trend-summary-row">
        <StatCard
          label="Scoring Pace"
          value={
            hasGoalComparison
              ? formatSigned(
                  last10Goals -
                    previous10Goals,
                  2
                )
              : "—"
          }
          sub="Last 10 vs previous 10"
          tone={
            hasGoalComparison
              ? trendTone(
                  last10Goals -
                    previous10Goals,
                  0.05,
                  -0.05
                )
              : ""
          }
        />

        <StatCard
          label="Shot Pace"
          value={
            hasShotComparison
              ? formatSigned(
                  last10Shots -
                    previous10Shots,
                  1
                )
              : "—"
          }
          sub="Last 10 vs previous 10"
          tone={
            hasShotComparison
              ? trendTone(
                  last10Shots -
                    previous10Shots,
                  0.5,
                  -0.5
                )
              : ""
          }
        />

        <StatCard
          label="Team PDO"
          value={fmtPdo(data.team?.pdo)}
          sub="Shooting plus save percentage"
          tone={
            hasRealNumber(
              normalizePdo(data.team?.pdo)
            )
              ? (normalizePdo(
                  data.team?.pdo
                ) ?? 100) >= 103
                ? "warn"
                : (normalizePdo(
                      data.team?.pdo
                    ) ?? 100) <= 97
                  ? "bad"
                  : "neutral"
              : ""
          }
        />

        <StatCard
          label="Team x Goal Share"
          value={fmtMaybePct(
            data.team?.xgf_pct
          )}
          sub="Chance share"
          tone={
            data.team?.xgf_pct >= 0.52
              ? "good"
              : data.team?.xgf_pct <= 0.48
                ? "bad"
                : "neutral"
          }
        />
      </section>

      <section className="sc-trend-content-grid">
        <div className="sc-trend-panel">
          <header>
            <span>RECENT PLAYER SPLITS</span>
            <strong>Last 10 Leaders</strong>
          </header>

          {playerTrendRows.length ? (
            <div className="sc-compact-player-list">
              {playerTrendRows.map((player) => {
                const recentPoints = safe(
                  firstPresent(
                    player?.last_10_points,
                    player?.last10_points,
                    player?.recent_points
                  ),
                  0
                );

                return (
                  <button
                    key={`trend-${player.player_id}`}
                    type="button"
                    onClick={() =>
                      onSelectPlayer(player)
                    }
                  >
                    <span>
                      <strong>{player.name}</strong>
                      <em>
                        {getPlayerTeamLabel(
                          player
                        )} · {player.position}
                      </em>
                    </span>
                    <b>
                      {fmtZero(
                        recentPoints
                      )}{" "}
                      PTS
                    </b>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="sc-empty">
              Last-10 splits unlock after ten games.
            </div>
          )}
        </div>

        <div className="sc-trend-panel">
          <header>
            <span>PROCESS</span>
            <strong>x Goal Share Leaders</strong>
          </header>

          <div className="sc-compact-player-list">
            {processLeaders.map((player) => (
              <button
                key={`process-trend-${player.player_id}`}
                type="button"
                onClick={() =>
                  onSelectPlayer(player)
                }
              >
                <span>
                  <strong>{player.name}</strong>
                  <em>
                    {fmtZero(player.pts)} PTS ·{" "}
                    {formatSmallTOI(player)} TOI
                  </em>
                </span>
                <b>
                  {fmtMaybePct(
                    player.xgf_pct
                  )}
                </b>
              </button>
            ))}
          </div>
        </div>

        <div className="sc-trend-panel">
          <header>
            <span>GOALTENDING</span>
            <strong>Recent Save Rate</strong>
          </header>

          {goalieTrendRows.length ? (
            <div className="sc-compact-player-list">
              {goalieTrendRows.map((goalie) => {
                const recentSavePct =
                  firstPresent(
                    goalie?.last_10_sv_pct,
                    goalie?.last10_sv_pct,
                    goalie?.recent_sv_pct
                  );

                return (
                  <button
                    key={`goalie-trend-${goalie.player_id}`}
                    type="button"
                    onClick={() =>
                      onSelectPlayer(goalie)
                    }
                  >
                    <span>
                      <strong>{goalie.name}</strong>
                      <em>
                        {getPlayerTeamLabel(
                          goalie
                        )} · {fmtZero(
                          goalie.gp
                        )} GP
                      </em>
                    </span>
                    <b>
                      {fmtSavePct(
                        recentSavePct
                      )}
                    </b>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="sc-empty">
              Recent goalie splits unlock after ten games.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}



/* =========================================================
   COMPARE TAB
========================================================= */

function CompareTab({
  players,
  goalies,
  leftId,
  rightId,
  onLeftIdChange,
  onRightIdChange,
  pinnedIds = [],
}) {
  const allPlayers = useMemo(
    () => [...(players || []), ...(goalies || [])],
    [players, goalies]
  );
  const [category, setCategory] = useState("production");

  const resolvedLeftId =
    leftId || allPlayers[0]?.player_id || "";
  const left =
    allPlayers.find(
      (player) =>
        String(player.player_id) ===
        String(resolvedLeftId)
    ) ||
    allPlayers[0] ||
    null;

  const sameTypePool = left
    ? allPlayers.filter(
        (player) =>
          normalizePosition(player.position) ===
          normalizePosition(left.position)
      )
    : allPlayers;

  const resolvedRightId =
    rightId &&
    sameTypePool.some(
      (player) =>
        String(player.player_id) ===
        String(rightId)
    )
      ? rightId
      : sameTypePool.find(
          (player) =>
            String(player.player_id) !==
            String(left?.player_id)
        )?.player_id || "";

  const right =
    sameTypePool.find(
      (player) =>
        String(player.player_id) ===
        String(resolvedRightId)
    ) || null;

  useEffect(() => {
    if (!leftId && allPlayers[0]?.player_id) {
      onLeftIdChange(
        allPlayers[0].player_id
      );
    }
  }, [
    allPlayers,
    leftId,
    onLeftIdChange,
  ]);

  useEffect(() => {
    if (
      resolvedRightId &&
      String(rightId) !==
        String(resolvedRightId)
    ) {
      onRightIdChange(resolvedRightId);
    }
  }, [
    resolvedRightId,
    rightId,
    onRightIdChange,
  ]);

  const isGoalie =
    normalizePosition(left?.position) === "G";

  useEffect(() => {
    if (isGoalie) {
      setCategory("goalie");
    } else if (category === "goalie") {
      setCategory("production");
    }
  }, [isGoalie, category]);

  const categories = isGoalie
    ? [["goalie", "Goalie"]]
    : [
        ["production", "Production"],
        ["analytics", "Analytics"],
        ["usage", "Usage"],
      ];

  const rows = getCompareMetricRows(
    left,
    right,
    category
  );

  const pinnedPlayers = allPlayers.filter(
    (player) =>
      pinnedIds.includes(
        String(player.player_id || player.id)
      )
  );

  return (
    <div className="sc-tab-page sc-compare-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>COMPARE</span>
          <strong>
            Side-by-Side Decision Tool
          </strong>
          <em>
            Like-for-like player comparison
          </em>
        </div>

        <div className="sc-compare-category-tabs">
          {categories.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={
                category === id
                  ? "is-active"
                  : ""
              }
              onClick={() => setCategory(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      <section className="sc-compare-selector-row">
        <label>
          <span>Left Player</span>
          <select
            value={resolvedLeftId}
            onChange={(event) => {
              onLeftIdChange(
                event.target.value
              );
              onRightIdChange("");
            }}
          >
            {allPlayers.map((player) => (
              <option
                key={`left-${player.player_id}`}
                value={player.player_id}
              >
                {player.name} ·{" "}
                {getPlayerTeamLabel(player)} ·{" "}
                {player.position}
              </option>
            ))}
          </select>
        </label>

        <label>
          <span>Right Player</span>
          <select
            value={resolvedRightId}
            onChange={(event) =>
              onRightIdChange(
                event.target.value
              )
            }
          >
            {sameTypePool
              .filter(
                (player) =>
                  String(
                    player.player_id
                  ) !==
                  String(
                    left?.player_id
                  )
              )
              .map((player) => (
                <option
                  key={`right-${player.player_id}`}
                  value={player.player_id}
                >
                  {player.name} ·{" "}
                  {getPlayerTeamLabel(
                    player
                  )}{" "}
                  · {player.position}
                </option>
              ))}
          </select>
        </label>

        {pinnedPlayers.length ? (
          <div className="sc-compare-pinned">
            <span>Pinned</span>
            {pinnedPlayers.map((player) => (
              <button
                key={`pinned-${player.player_id}`}
                type="button"
                onClick={() => {
                  if (
                    normalizePosition(
                      player.position
                    ) ===
                    normalizePosition(
                      left?.position
                    )
                  ) {
                    onRightIdChange(
                      player.player_id
                    );
                  } else {
                    onLeftIdChange(
                      player.player_id
                    );
                    onRightIdChange("");
                  }
                }}
              >
                {player.name}
              </button>
            ))}
          </div>
        ) : null}
      </section>

      <section className="sc-compare-main-grid">
        <ComparePlayerCard
          player={left}
          side="left"
        />

        <div className="sc-compare-metric-board">
          {rows.map((row) => (
            <CompareMetricBar
              key={row.key}
              {...row}
            />
          ))}
        </div>

        <ComparePlayerCard
          player={right}
          side="right"
        />
      </section>
    </div>
  );
}


function getCompareMetricRows(
  left,
  right,
  category
) {
  if (!left || !right) return [];

  const metric = (
    key,
    label,
    formatter,
    options = {}
  ) => ({
    key,
    label,
    left: left?.[key],
    right: right?.[key],
    formatter,
    lowerIsBetter:
      options.lowerIsBetter || false,
  });

  if (category === "goalie") {
    return [
      metric(
        "gp",
        "Games Played",
        (value) => fmtZero(value)
      ),
      metric(
        "starts",
        "Starts",
        (value) => fmtZero(value)
      ),
      metric(
        "wins",
        "Wins",
        (value) => fmtZero(value)
      ),
      metric(
        "sv_pct",
        "Save Percentage",
        (value) => fmtSavePct(value)
      ),
      metric(
        "gaa",
        "Goals Against Average",
        (value) => fmtTwo(value),
        { lowerIsBetter: true }
      ),
      metric(
        "gsax",
        "Goals Saved Above Expected",
        (value) => fmtMaybeOne(value)
      ),
      metric(
        "quality_start_pct",
        "Quality Start Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "war",
        "WAR",
        (value) => fmtMaybeTwo(value)
      ),
    ];
  }

  if (category === "analytics") {
    return [
      metric(
        "points_per_60",
        "Points Per 60",
        (value) => fmtTwo(value)
      ),
      metric(
        "cf_pct",
        "Corsi For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "ff_pct",
        "Fenwick For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "xgf_pct",
        "Expected Goals For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "gf_pct",
        "Goals For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "ixg",
        "Individual Expected Goals",
        (value) => fmtMaybeOne(value)
      ),
      metric(
        "finishing",
        "Finishing Above Expected",
        (value) =>
          hasRealNumber(value)
            ? formatSigned(value, 1)
            : "—"
      ),
      metric(
        "war",
        "WAR",
        (value) => fmtMaybeTwo(value)
      ),
    ];
  }

  if (category === "usage") {
    return [
      {
        key: "toi",
        label: "Time On Ice Per Game",
        left: getAverageTOIMinutes(left),
        right: getAverageTOIMinutes(right),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      {
        key: "pp_toi",
        label: "Power-Play Time Per Game",
        left:
          safe(left.pp_toi_sec, 0) /
          60 /
          Math.max(1, safe(left.gp, 0)),
        right:
          safe(right.pp_toi_sec, 0) /
          60 /
          Math.max(1, safe(right.gp, 0)),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      {
        key: "pk_toi",
        label: "Penalty-Kill Time Per Game",
        left:
          safe(left.pk_toi_sec, 0) /
          60 /
          Math.max(1, safe(left.gp, 0)),
        right:
          safe(right.pk_toi_sec, 0) /
          60 /
          Math.max(1, safe(right.gp, 0)),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      metric(
        "faceoff_pct",
        "Faceoff Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "hit",
        "Hits",
        (value) => fmtZero(value)
      ),
      metric(
        "blk",
        "Blocked Shots",
        (value) => fmtZero(value)
      ),
      metric(
        "takeaways",
        "Takeaways",
        (value) => fmtZero(value)
      ),
      metric(
        "pim",
        "Penalty Minutes",
        (value) => fmtZero(value),
        { lowerIsBetter: true }
      ),
    ];
  }

  return [
    metric(
      "gp",
      "Games Played",
      (value) => fmtZero(value)
    ),
    metric(
      "g",
      "Goals",
      (value) => fmtZero(value)
    ),
    metric(
      "a",
      "Assists",
      (value) => fmtZero(value)
    ),
    metric(
      "pts",
      "Points",
      (value) => fmtZero(value)
    ),
    metric(
      "points_per_game",
      "Points Per Game",
      (value) => fmtTwo(value)
    ),
    metric(
      "sog",
      "Shots On Goal",
      (value) => fmtZero(value)
    ),
    metric(
      "shooting_pct",
      "Shooting Percentage",
      (value) => fmtMaybePct(value)
    ),
    metric(
      "toi",
      "Time On Ice Per Game",
      (_, playerSide) => playerSide
    ),
  ].map((row) => {
    if (row.key !== "toi") return row;

    return {
      ...row,
      left: getAverageTOIMinutes(left),
      right: getAverageTOIMinutes(right),
      formatter: (value) =>
        formatClockFromMinutes(value),
    };
  });
}

function CompareMetricBar({
  label,
  left,
  right,
  formatter,
  lowerIsBetter = false,
}) {
  const leftNumber = hasRealNumber(left)
    ? Number(left)
    : null;
  const rightNumber = hasRealNumber(right)
    ? Number(right)
    : null;

  const maxValue = Math.max(
    Math.abs(leftNumber || 0),
    Math.abs(rightNumber || 0),
    0.0001
  );

  const leftWidth =
    leftNumber === null
      ? 0
      : Math.min(
          100,
          (Math.abs(leftNumber) / maxValue) *
            100
        );
  const rightWidth =
    rightNumber === null
      ? 0
      : Math.min(
          100,
          (Math.abs(rightNumber) / maxValue) *
            100
        );

  const leftBetter =
    leftNumber !== null &&
    rightNumber !== null &&
    leftNumber !== rightNumber
      ? lowerIsBetter
        ? leftNumber < rightNumber
        : leftNumber > rightNumber
      : null;

  return (
    <div className="sc-compare-metric">
      <div className="sc-compare-metric-values">
        <strong
          className={
            leftBetter === true
              ? "is-good"
              : leftBetter === false
                ? "is-bad"
                : ""
          }
        >
          {formatter(left)}
        </strong>

        <span>{label}</span>

        <strong
          className={
            leftBetter === false
              ? "is-good"
              : leftBetter === true
                ? "is-bad"
                : ""
          }
        >
          {formatter(right)}
        </strong>
      </div>

      <div className="sc-compare-bars">
        <div>
          <i style={{ width: `${leftWidth}%` }} />
        </div>
        <div>
          <i style={{ width: `${rightWidth}%` }} />
        </div>
      </div>
    </div>
  );
}

function ComparePlayerCard({
  player,
  side,
}) {
  if (!player) {
    return (
      <div
        className={`sc-compare-card is-${side}`}
      >
        <strong>—</strong>
        <span>No player selected</span>
      </div>
    );
  }

  const isGoalie =
    normalizePosition(player.position) === "G";

  return (
    <article
      className={`sc-compare-card is-${side}`}
    >
      <div className="sc-compare-card-top">
        <PlayerAvatar player={player} />

        <div>
          <span>
            {getPlayerTeamLabel(player)}
          </span>
          <strong>{player.name}</strong>
          <em>
            {player.position}
            {player.age
              ? ` · ${player.age} years`
              : ""}
          </em>
        </div>
      </div>

      <div className="sc-compare-card-grid">
        <span>
          GP <b>{fmtZero(player.gp)}</b>
        </span>

        <span>
          WAR{" "}
          <b>{fmtMaybeTwo(player.war)}</b>
        </span>

        {isGoalie ? (
          <>
            <span>
              SV%{" "}
              <b>
                {fmtSavePct(
                  player.sv_pct
                )}
              </b>
            </span>

            <span>
              GAA{" "}
              <b>{fmtTwo(player.gaa)}</b>
            </span>
          </>
        ) : (
          <>
            <span>
              PTS{" "}
              <b>{fmtZero(player.pts)}</b>
            </span>

            <span>
              x Goal Share{" "}
              <b>
                {fmtMaybePct(
                  player.xgf_pct
                )}
              </b>
            </span>
          </>
        )}
      </div>
    </article>
  );
}



/* =========================================================
   LOGS TAB
========================================================= */




/* =========================================================
   FORMULAS TAB
========================================================= */




/* =========================================================
   GENERIC TIER LIST
========================================================= */

/* =========================================================
   STYLES
   Background system is matched to RosterScreen.js:
   - deep navy base
   - cyan glow
   - gold secondary glow
   - dark glass panels
   - NOT copying roster buttons directly
========================================================= */

function StatsCentralRedesignStyles() {
  return (
    null
  );
}

function StatsCentralStretchStyles() {
  return (
    null
  );
}

function StatsCentralStyles() {
  return (
    null
  );
}

/* =========================================================
   PLAYOFF STATS
========================================================= */

function fmtToiSec(sec) {
  const n = Math.max(0, Math.round(Number(sec) || 0));
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`;
}

function PlayoffStatsPage() {
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [view, setView] = useState("skaters");
  useEffect(() => {
    let alive = true;
    getPlayoffStats()
      .then((data) => alive && setState({ loading: false, error: "", data }))
      .catch((err) => alive && setState({ loading: false, error: formatFranchiseApiError(err) || "Could not load playoff stats", data: null }));
    return () => {
      alive = false;
    };
  }, []);

  const data = state.data || {};
  const skaters = Array.isArray(data.skaters) ? data.skaters : [];
  const goalies = Array.isArray(data.goalies) ? data.goalies : [];
  const series = Array.isArray(data.series) ? data.series : [];
  const userTeam = String(data.user_team_id || "");
  const rounds = [1, 2, 3, 4].map((r) => series.filter((s) => s.round === r)).filter((list) => list.length);
  const roundName = ["", "First Round", "Second Round", "Conference Final", "Stanley Cup Final"];

  if (state.loading) return <div className="sc-po-empty">Loading playoff stats…</div>;
  if (state.error) return <div className="sc-po-empty">{state.error}</div>;
  if (!skaters.length && !goalies.length && !series.length) {
    return (
      <div className="sc-po-empty">
        <strong>No playoff games yet</strong>
        <span>Playoff stats show up here once the postseason starts.</span>
      </div>
    );
  }

  return (
    <div className="sc-po">
      <aside className="sc-po-bracket">
        <h3>{data.champion ? `${data.champion} · Stanley Cup Champions` : "Series"}</h3>
        {rounds.map((list, i) => (
          <div key={i} className="sc-po-round">
            <h4>{roundName[list[0].round] || `Round ${list[0].round}`}</h4>
            {list.map((s, j) => {
              const done = s.wins_high >= 4 || s.wins_low >= 4;
              const highWon = s.wins_high > s.wins_low;
              return (
                <div key={j} className={`sc-po-series${[s.high_id, s.low_id].includes(userTeam) ? " is-user" : ""}`}>
                  <span className={done && highWon ? "is-win" : ""}>{s.high}</span>
                  <b>{s.wins_high}–{s.wins_low}</b>
                  <span className={done && !highWon ? "is-win" : ""}>{s.low}</span>
                </div>
              );
            })}
          </div>
        ))}
      </aside>
      <section className="sc-po-main">
        <div className="sc-po-toggle">
          <button type="button" className={view === "skaters" ? "is-active" : ""} onClick={() => setView("skaters")}>Skaters ({skaters.length})</button>
          <button type="button" className={view === "goalies" ? "is-active" : ""} onClick={() => setView("goalies")}>Goalies ({goalies.length})</button>
        </div>
        <div className="sc-po-tablewrap">
          {view === "skaters" ? (
            <table className="sc-po-table">
              <thead>
                <tr><th>#</th><th className="l">Player</th><th>Team</th><th>Pos</th><th>GP</th><th>G</th><th>A</th><th>PTS</th><th>+/-</th><th>P/GP</th><th>SOG</th><th>TOI/GP</th></tr>
              </thead>
              <tbody>
                {skaters.map((r, i) => (
                  <tr key={r.player_id || i} className={String(r.team_id) === userTeam ? "is-user" : ""}>
                    <td>{i + 1}</td>
                    <td className="l">{r.name}</td>
                    <td>{r.team_abbr}</td>
                    <td>{r.position}</td>
                    <td>{r.gp}</td>
                    <td>{r.g}</td>
                    <td>{r.a}</td>
                    <td className="b">{r.pts}</td>
                    <td>{Number(r.plus_minus || 0) > 0 ? `+${r.plus_minus}` : r.plus_minus || 0}</td>
                    <td>{Number(r.p_per_gp || 0).toFixed(2)}</td>
                    <td>{r.sog || 0}</td>
                    <td>{fmtToiSec(r.toi_per_gp_sec)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table className="sc-po-table">
              <thead>
                <tr><th>#</th><th className="l">Goalie</th><th>Team</th><th>GP</th><th>W</th><th>L</th><th>SV%</th><th>GAA</th><th>SA</th><th>GA</th></tr>
              </thead>
              <tbody>
                {goalies.map((r, i) => (
                  <tr key={r.player_id || i} className={String(r.team_id) === userTeam ? "is-user" : ""}>
                    <td>{i + 1}</td>
                    <td className="l">{r.name}</td>
                    <td>{r.team_abbr}</td>
                    <td>{r.gp}</td>
                    <td className="b">{r.w || 0}</td>
                    <td>{r.l || 0}</td>
                    <td>{r.sv_pct != null ? Number(r.sv_pct).toFixed(3).replace(/^0/, "") : "—"}</td>
                    <td>{r.gaa != null ? Number(r.gaa).toFixed(2) : "—"}</td>
                    <td>{r.shots_against || r.goalie_shots_against || 0}</td>
                    <td>{r.ga || 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}


/* =========================================================
   PROSPECT LEDGER — junior / college / European leagues
========================================================= */

const PROSPECT_STATUS = ["All", "Draft eligible", "Overage", "Future class", "Exceptional", "Drafted", "Undrafted"];

/** Summer youth tournaments (U15-U18): the future draft classes, playing each other. */
function YouthTournamentStrip() {
  const [rows, setRows] = useState(null);
  const [open, setOpen] = useState("");
  useEffect(() => {
    let live = true;
    getInternationalHub()
      .then((h) => live && setRows((h?.tournaments || []).filter((t) => t.youth)))
      .catch(() => live && setRows([]));
    return () => { live = false; };
  }, [open]);
  if (!rows || !rows.length) return null;
  const fmt = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "");
  return (
    <section className="sc-youth">
      <div className="sc-youth-head">
        <span>Summer youth hockey</span>
        <p>Next summer's U15 to U18 tournaments, played by the real kids in the next four draft classes. They run on the free-agency days in July.</p>
      </div>
      <div className="sc-youth-cards">
        {rows.map((t) => (
          <button key={t.id} type="button" className={`sc-youth-card is-${t.status}`} onClick={() => setOpen(t.id)}>
            <b>{String(t.kind || "").toUpperCase()}</b>
            <strong>{t.label}</strong>
            <small>{fmt(t.start)} to {fmt(t.end)} · {t.draft_year} draft class</small>
            <em>{t.status === "complete" ? (t.podium?.[0] ? `Gold: ${t.podium[0].name}` : "Final") : t.status === "live" ? "Live now" : t.status === "ready" ? "Rosters set" : "Projected rosters"}</em>
          </button>
        ))}
      </div>
      {open ? <InternationalTournamentMenu youthOnly initialId={open} onClose={() => setOpen("")} /> : null}
    </section>
  );
}

/* =========================================================
   SUMMER TOURNEYS — IIHF Worlds (May) + U15-U18 (July)
========================================================= */
function stFlag(n) {
  const url = flagApiUrl(n?.code || n?.flag || n?.name || "", 32);
  return url ? <img className="sct-flag" src={url} alt="" loading="lazy" /> : null;
}

function stDate(iso) {
  if (!iso) return "";
  const d = new Date(`${String(iso).slice(0, 10)}T12:00:00`);
  return Number.isNaN(d.getTime()) ? String(iso) : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function SummerGameLine({ game, label }) {
  if (!game) return null;
  const homeWon = Number(game.home_score) > Number(game.away_score);
  const extra = game.decided && game.decided !== "REG" ? ` ${game.decided}` : "";
  return (
    <div className="sct-game">
      <span className="sct-game__label">{label}</span>
      <b className={homeWon ? "is-win" : ""}>{game.home}</b>
      <strong>{game.home_score}–{game.away_score}{extra}</strong>
      <b className={!homeWon ? "is-win" : ""}>{game.away}</b>
    </div>
  );
}

function SummerEventCard({ ev, onOpen }) {
  const done = ev.status === "complete";
  const medals = ["gold", "silver", "bronze"];
  return (
    <article className={`sct-card is-${ev.status}${ev.youth ? " is-youth" : " is-worlds"}`}>
      <header className="sct-card__head">
        <div>
          <span className="sct-kind">{ev.youth ? String(ev.kind).toUpperCase() : "WORLDS"}</span>
          <h3>{ev.label}</h3>
          <small>
            {stFlag(ev.host_nation)} {ev.host_label || ev.host_nation?.name} · {stDate(ev.start)}–{stDate(ev.end)}
            {ev.youth && ev.draft_year ? ` · ${ev.draft_year} draft class` : ""}
          </small>
        </div>
        <button type="button" className="sct-open" onClick={() => onOpen(ev.id)}>Full tournament</button>
      </header>

      {!done ? (
        <p className="sct-pending">
          {ev.status === "live" ? "In progress." : ev.status === "upcoming" ? (ev.youth ? "Plays in July, during free agency." : "Starts once the second round of the playoffs is under way.") : "No results stored for this event."}
        </p>
      ) : (
        <>
          <ol className="sct-podium">
            {(ev.podium || []).map((n, i) => (
              <li key={n.code || i} className={`is-${medals[i]}`}>
                <i>{medals[i]}</i>
                {stFlag(n)}
                <b>{n.name}</b>
              </li>
            ))}
          </ol>
          <div className="sct-games">
            <SummerGameLine game={ev.final} label="Gold medal game" />
            <SummerGameLine game={ev.bronze_game} label="Bronze medal game" />
          </div>
          <div className="sct-grid">
            <section>
              <h4>Scoring leaders</h4>
              <table className="sct-table">
                <thead><tr><th>Player</th><th>Nat</th><th>GP</th><th>G</th><th>A</th><th>PTS</th></tr></thead>
                <tbody>
                  {(ev.leaders || []).slice(0, 8).map((l) => (
                    <tr key={l.id || l.name} className={l.is_user ? "is-user" : ""}>
                      <td>{l.name}{l.club ? <em> {l.club}</em> : null}</td>
                      <td>{l.code || l.nation || ""}</td>
                      <td>{l.gp}</td><td>{l.g}</td><td>{l.a}</td><td><b>{l.pts}</b></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            <section>
              <h4>Goalies</h4>
              <table className="sct-table">
                <thead><tr><th>Goalie</th><th>Nat</th><th>GP</th><th>W</th><th>SV%</th></tr></thead>
                <tbody>
                  {(ev.goalies || []).map((g) => (
                    <tr key={`${g.name}-${g.nation}`} className={g.is_user ? "is-user" : ""}>
                      <td>{g.name}{g.club ? <em> {g.club}</em> : null}</td>
                      <td>{g.nation}</td><td>{g.gp}</td><td>{g.w ?? 0}</td>
                      <td>{g.sv_pct != null ? Number(g.sv_pct).toFixed(3).replace(/^0/, "") : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {ev.mvp?.name ? (
                <p className="sct-mvp"><span>MVP</span> <b>{ev.mvp.name}</b>{ev.mvp.code ? ` (${ev.mvp.code})` : ""}{ev.mvp.stats && ev.mvp.stats.pts != null ? ` · ${ev.mvp.stats.g}G ${ev.mvp.stats.a}A` : ""}</p>
              ) : null}
            </section>
          </div>
          {(ev.user_players || []).length ? (
            <section className="sct-yours">
              <h4>Your players</h4>
              <ul>
                {ev.user_players.map((p) => (
                  <li key={`${p.name}-${p.nation}`}>
                    <b>{p.name}</b> <em>{p.nation} · {p.pos}</em>
                    <span>{String(p.pos).toUpperCase() === "G" ? `${p.gp} GP · ${p.w ?? 0} W · ${p.sv_pct != null ? Number(p.sv_pct).toFixed(3).replace(/^0/, "") : "—"}` : `${p.gp} GP · ${p.g}G ${p.a}A · ${p.pts} PTS`}</span>
                  </li>
                ))}
              </ul>
            </section>
          ) : null}
          {ev.youth && (ev.risers || []).length ? (
            <section className="sct-yours">
              <h4>Draft stock risers</h4>
              <ul>
                {ev.risers.slice(0, 6).map((r) => (
                  <li key={r.id || r.name}><b>{r.name}</b><span>+{r.stock} stock</span></li>
                ))}
              </ul>
            </section>
          ) : null}
        </>
      )}
    </article>
  );
}

function SummerTourneysPage() {
  const [season, setSeason] = useState(null);
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [open, setOpen] = useState("");
  useEffect(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true, error: "" }));
    getSummerTourneys(season)
      .then((data) => alive && setState({ loading: false, error: "", data }))
      .catch((e) => alive && setState({ loading: false, error: formatFranchiseApiError(e) || "Could not load summer tournaments.", data: null }));
    return () => {
      alive = false;
    };
  }, [season]);
  const d = state.data;
  const worlds = (d?.events || []).filter((e) => !e.youth);
  const youth = (d?.events || []).filter((e) => e.youth);
  return (
    <section className="sct-page">
      <header className="sct-page__head">
        <div>
          <span>Summer tourneys</span>
          <p>The IIHF World Championship (May, built from clubs out of the playoffs) and the U15 to U18 youth events (July).</p>
        </div>
        {d?.seasons?.length > 1 ? (
          <select className="sct-season" value={d.season} onChange={(e) => setSeason(Number(e.target.value))} aria-label="Season">
            {d.seasons.map((y) => (
              <option key={y} value={y}>{`${y}-${String(y + 1).slice(-2)}`}</option>
            ))}
          </select>
        ) : d ? <b className="sct-season-label">{d.season_label}</b> : null}
      </header>
      {state.loading && !d ? <p className="sct-pending">Loading summer results…</p> : null}
      {state.error ? <p className="sct-pending">{state.error}</p> : null}
      {d ? (
        <>
          {worlds.map((ev) => <SummerEventCard key={ev.id} ev={ev} onOpen={setOpen} />)}
          {(d.worlds_medal_table || []).length ? (
            <section className="sct-medals">
              <h4>World Championship medals in this save</h4>
              <table className="sct-table">
                <thead><tr><th>Nation</th><th>Gold</th><th>Silver</th><th>Bronze</th><th>Total</th></tr></thead>
                <tbody>
                  {d.worlds_medal_table.map((m) => (
                    <tr key={m.code}><td>{stFlag(m)} {m.name}</td><td>{m.gold}</td><td>{m.silver}</td><td>{m.bronze}</td><td><b>{m.total}</b></td></tr>
                  ))}
                </tbody>
              </table>
            </section>
          ) : null}
          <h3 className="sct-subhead">Youth summer</h3>
          <div className="sct-youth-grid">
            {youth.map((ev) => <SummerEventCard key={ev.id} ev={ev} onOpen={setOpen} />)}
          </div>
        </>
      ) : null}
      {open ? <InternationalTournamentMenu initialId={open} onClose={() => setOpen("")} /> : null}
    </section>
  );
}

function ProspectLedgerPage() {
  const franchiseState = useFranchiseState();
  const [dossierRow, setDossierRow] = useState(null);
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [leagueCode, setLeagueCode] = useState("all");
  const [status, setStatus] = useState("All");
  const [pos, setPos] = useState("all");
  const [sort, setSort] = useState("pts");
  const [q, setQ] = useState("");
  const [rightsTeam, setRightsTeam] = useState("all");
  const [limit, setLimit] = useState(300);
  // Refetch when the calendar moves (a sim with this page open used to leave the old lines up).
  const ledgerDayKey = `${franchiseState?.calendar_cursor ?? ""}|${franchiseState?.prospect_revision ?? ""}`;
  useEffect(() => {
    let alive = true;
    getProspectLedger()
      .then((data) => alive && setState({ loading: false, error: "", data }))
      .catch((err) => alive && setState((prev) => (prev.data ? prev : { loading: false, error: formatFranchiseApiError(err) || "Could not load prospects", data: null })));
    return () => {
      alive = false;
    };
  }, [ledgerDayKey]);

  const data = state.data || {};
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const list = (Array.isArray(data.rows) ? data.rows : []).filter((r) => {
      if (leagueCode !== "all" && r.league_code !== leagueCode) return false;
      if (status !== "All" && r.status !== status) return false;
      if (pos === "F" && (r.position === "D" || r.position === "G")) return false;
      if (pos !== "all" && pos !== "F" && r.position !== pos) return false;
      if (rightsTeam !== "all" && String(r.rights_team_abbr || r.rights_team || "") !== rightsTeam) return false;
      if (needle && ![r.name, r.club, r.league, r.rights_team, r.rights_team_abbr].some((v) => String(v || "").toLowerCase().includes(needle))) return false;
      return true;
    });
    const key = sort;
    return [...list].sort((a, b) => Number(b[key] || 0) - Number(a[key] || 0) || Number(b.pts || 0) - Number(a.pts || 0));
  }, [data.rows, leagueCode, status, pos, sort, q, rightsTeam]);

  const rightsTeams = useMemo(() => {
    const seen = new Map();
    (Array.isArray(data.rows) ? data.rows : []).forEach((r) => {
      const abbr = String(r.rights_team_abbr || r.rights_team || "");
      if (abbr && !seen.has(abbr)) seen.set(abbr, String(r.rights_team || abbr));
    });
    return [...seen.entries()].sort((a, b) => a[1].localeCompare(b[1]));
  }, [data.rows]);

  if (state.loading) return <div className="sc-po-empty">Loading prospect ledger…</div>;
  if (state.error) return <div className="sc-po-empty">{state.error}</div>;

  const leagues = Array.isArray(data.leagues) ? data.leagues : [];
  const sortBtn = (k, label) => (
    <button type="button" className={sort === k ? "is-active" : ""} onClick={() => setSort(k)}>{label}</button>
  );

  return (
    <div className="sc-pl">
      <YouthTournamentStrip />
      <div className="sc-pl-filters">
        <select value={leagueCode} onChange={(e) => setLeagueCode(e.target.value)} aria-label="League">
          <option value="all">All leagues ({leagues.length})</option>
          {leagues.map((l) => (
            <option key={l.code} value={l.code}>{l.name}</option>
          ))}
        </select>
        <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Status">
          {PROSPECT_STATUS.map((s) => (
            <option key={s} value={s}>{s === "Exceptional" ? "Exceptional (15–16)" : s === "Draft eligible" ? `Draft eligible ${data.draft_year || ""}` : s}</option>
          ))}
        </select>
        <select value={pos} onChange={(e) => setPos(e.target.value)} aria-label="Position">
          <option value="all">All positions</option>
          <option value="F">Forwards</option>
          <option value="C">C</option>
          <option value="LW">LW</option>
          <option value="RW">RW</option>
          <option value="D">D</option>
          <option value="G">G</option>
        </select>
        <select value={rightsTeam} onChange={(e) => { setRightsTeam(e.target.value); setLimit(300); }} aria-label="NHL rights team">
          <option value="all">All NHL rights ({rightsTeams.length})</option>
          {rightsTeams.map(([abbr, name]) => (
            <option key={abbr} value={abbr}>{name}</option>
          ))}
        </select>
        <input type="search" placeholder="Search player, club, league or NHL team" value={q} onChange={(e) => { setQ(e.target.value); setLimit(300); }} />
        <UniversalPlayerSearch franchiseState={franchiseState} placeholder="Any player, any league…" />
        <div className="sc-po-toggle">
          {sortBtn("pts", "Points")}
          {sortBtn("g", "Goals")}
          {sortBtn("a", "Assists")}
          {sortBtn("ppg", "P/GP")}
        </div>
      </div>
      <p className="sc-pl-count">{rows.length} of {data.count || 0} prospects</p>
      <div className="sc-po-tablewrap sc-pl-scroll">
        <table className="sc-po-table">
          <thead>
            <tr><th>#</th><th className="l">Player</th><th>Age</th><th>Pos</th><th className="l">League</th><th className="l">Club</th><th>NHL rights</th><th>GP</th><th>G</th><th>A</th><th>PTS</th><th>P/GP</th><th className="l">Status</th></tr>
          </thead>
          <tbody>
            {rows.slice(0, limit).map((r, i) => (
              <tr
                key={r.player_id || i}
                className="sc-pl-row is-clickable"
                role="button"
                tabIndex={0}
                title={`Open ${r.name}'s dossier`}
                onClick={() => r.player_id && setDossierRow(r)}
                onKeyDown={(e) => {
                  if ((e.key === "Enter" || e.key === " ") && r.player_id) {
                    e.preventDefault();
                    setDossierRow(r);
                  }
                }}
              >
                <td>{i + 1}</td>
                <td className="l"><span className="sc-pl-name-link">{r.name}</span></td>
                <td>{r.age}</td>
                <td>{r.position}</td>
                <td className="l">{r.league}</td>
                <td className="l">{r.club}</td>
                <td className="sc-pl-aff">
                  {r.rights_team_abbr || r.rights_team ? (
                    <span title={`Rights: ${r.rights_team}`}>
                      {getTeamLogoSrc(r.rights_team_abbr || r.rights_team) ? (
                        <img src={getTeamLogoSrc(r.rights_team_abbr || r.rights_team)} alt="" />
                      ) : null}
                      <b>{r.rights_team_abbr || r.rights_team}</b>
                    </span>
                  ) : (
                    <i>—</i>
                  )}
                </td>
                <td>{r.real ? "—" : r.gp}</td>
                <td>{r.real ? "—" : r.g}</td>
                <td>{r.real ? "—" : r.a}</td>
                <td className="b">{r.real ? "—" : r.pts}</td>
                <td>{r.real ? "—" : Number(r.ppg || 0).toFixed(2)}</td>
                <td className="l">
                  <span className={`sc-pl-tag is-${String(r.status || "").toLowerCase().replace(/\s+/g, "-")}`}>
                    {r.status}
                    {r.status !== "Drafted" && r.draft_year ? ` · ${r.draft_year} draft` : ""}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {/* Inside the scroller: below it, the button was cut off by the page edge. */}
        {rows.length > limit ? (
          <button type="button" className="sc-pl-more" onClick={() => setLimit((n) => n + 300)}>
            Show more ({rows.length - limit} left)
          </button>
        ) : null}
      </div>
      {dossierRow ? (
        <AnyPlayerDossier
          key={dossierRow.player_id}
          playerId={dossierRow.player_id}
          franchiseState={franchiseState}
          onClose={() => setDossierRow(null)}
        />
      ) : null}
    </div>
  );
}
