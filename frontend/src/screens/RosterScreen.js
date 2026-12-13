import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS, teamNameToNhlAbbr, NHL_ABBR_SET } from "../game/constants";
import { teamPalette } from "../components/boxscore/BoxScoreArcade";
import { enrichRosterPlayer } from "../game/rosterColumns";
import { GameFooter } from "../components/game/GameFooter";
import PlayerHeadshot from "../components/PlayerHeadshot";
import ChapterAttributeProfile from "../components/ChapterAttributeProfile";
import CapPlotRoom from "../components/contracts/CapPlotRoom";
import { formatAverageTOI, getAverageTOIMinutes } from "../utils/toiFormat";
import { chapterAttributeRows } from "../utils/chapterAttributes";
import { formatProspectLeague, formatProspectTeam } from "../events/prospectDevelopment/prospectDevelopmentHelpers";
import DevelopmentOutlook from "../components/dossier/DevelopmentOutlook";
import { resolveFranchiseTeamLogo, getPlayerTeamLogoSrc, toLogoUrl } from "../utils/teamLogos";
import { lookupHumanDossier } from "../utils/lockerRoomPulse";
import {
  RosterViewBar,
  DepthChart,
  buildDeploymentMap,
  deploymentFor,
  viewHeaders,
  viewCells,
  ATTR_SEARCH_OPTIONS,
  attrValue,
  attrLabel,
  contractRead,
  rosterShape,
  ageBands,
} from "./rosterRegister";
import { api } from "../services/api";
import { nationalityCode, ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import { nearestFlagApiSize } from "../utils/countryFlags";
import { getBaseOverall, getOverallDrop, getOverallModifierBadge, getUniversalOverall } from "../utils/playerOverall";
import { peekStatsCentral } from "../services/franchiseService";
import { getRosterMoves, moveRosterPlayer, getStatsCentral, previewElcOffer, submitElcOffer, getBoxScore, getPlayerGameLog, searchAllPlayers, getPlayerDossierRow } from "../services/franchiseService";
import { BoxScoreModal, PlayerPerformanceLog } from "../components/dossier/ProspectVisuals";
import { resolveWjcDossierBlock } from "./prospectDossierHelpers";
import ProspectTalkModal from "../components/game/ProspectTalkModal";
import { getProspectSigningInterest } from "../services/franchiseService";

/**
 * RosterScreen.js
 *
 * Massive connected roster revamp.
 *
 * DESIGN RULES:
 * - No fake UI actions.
 * - No button appears active unless it actually changes local state or calls a real handler.
 * - No fake player values are invented for display.
 * - Missing backend values show as "—", "Unavailable", or "Not connected".
 * - Display overall is the universal backend OVR (effective_ovr / ovr).
 * - Potential is position-aware, age-aware, development-aware, and performance-aware.
 * - Skaters, defensemen, and goalies are evaluated differently.
 * - Existing franchiseState / roster_browser / draft_class_rankings paths are preserved.
 * - Styling later is designed to visually match CalendarScreen's premium dark NHL layout.
 */

const EMPTY_ARRAY = Object.freeze([]);
const EMPTY_OBJECT = Object.freeze({});

const TABLE_PAGE_SIZE = 16;

const NHL_ACTIVE_ROSTER_LIMIT = 23;
const NHL_CONTRACT_RESERVE_LIMIT = 50;

const PLAYER_POOLS = {
  ORGANIZATION: "organization",
  MY_PROSPECTS: "my_prospects",
  FREE_AGENTS: "free_agents",
  OVERSEAS: "overseas",
  DEVELOPMENT: "development",
  DRAFT_CLASS: "draft_class",
};

const PLAYER_SEARCH_MODES = {
  TEAM_ROSTERS: "team_rosters",
  NHL_LEAGUE: "nhl_league",
};

const PLAYER_SEARCH_MODE_OPTIONS = [
  { value: PLAYER_SEARCH_MODES.TEAM_ROSTERS, label: "This club" },
  { value: PLAYER_SEARCH_MODES.NHL_LEAGUE, label: "All NHL" },
];

// Overall buckets the roster used to print as if they were lineup jobs.
// A 86 overall is not a first-line assignment. Real slots (L1, PP1) still show.
const CALIBRE_BUCKETS = new Set([
  "Top Line",
  "Top Pair",
  "Top 6",
  "Top 4",
  "Middle 6",
  "Third Pair",
  "Bottom 6",
  "Depth Forward",
  "Depth Defense",
]);

function rosterJobLabel(player) {
  const raw = safeStr(player?.explicitRole || player?.roleLabel || player?.role, "");
  if (raw && !CALIBRE_BUCKETS.has(raw)) return raw;
  return player?.stage || "—";
}

function developmentOutlook(player) {
  const ovr = safeNum(getUniversalOverall(player), 0);
  const pot = safeNum(player?.potentialScore, 0);
  const age = safeNum(player?.age, 0);
  if (!pot || !ovr) return "";
  const gap = pot - ovr;
  if (age >= 33 && gap < 2) return "Established veteran";
  if (gap < 1) return age >= 29 ? "In his prime" : "At his level";
  if (age <= 23 && gap >= 6) return "Significant upside";
  if (age <= 25 && gap >= 3) return "Still developing";
  if (gap <= 2 && age >= 30) return "Prime, little room left";
  if (gap <= 2) return "Nearing his prime";
  return "Room left to develop";
}

const VIEW_MODES = {
  BOARD: "board",
  TABLE: "table",
  CARDS: "cards",
  LINES: "lines",
  RATINGS: "ratings",
};


const PANEL_TABS = [
  { value: "overview", label: "Overview" },
  { value: "performance", label: "Stats" },
  { value: "development", label: "Development" },
  { value: "contract", label: "Contract" },
  { value: "character", label: "Character & Life" },
  { value: "media", label: "Media" },
  { value: "career", label: "Career" },
  { value: "moves", label: "Moves" },
];

const SORT_KEYS = [
  { value: "overall_desc", label: "Overall ↓" },
  { value: "overall_asc", label: "Overall ↑" },
  { value: "true_overall_desc", label: "True Overall ↓" },
  { value: "potential_score_desc", label: "Potential ↓" },
  { value: "attr_desc", label: "Selected attribute ↓" },
  { value: "height_desc", label: "Height ↓" },
  { value: "weight_desc", label: "Weight ↓" },
  { value: "age_asc", label: "Age ↑" },
  { value: "age_desc", label: "Age ↓" },
  { value: "name_asc", label: "Name A-Z" },
  { value: "name_desc", label: "Name Z-A" },
  { value: "points_desc", label: "Points ↓" },
  { value: "goals_desc", label: "Goals ↓" },
  { value: "assists_desc", label: "Assists ↓" },
  { value: "ppg_desc", label: "Points/Game ↓" },
  { value: "morale_desc", label: "Morale ↓" },
  { value: "fatigue_desc", label: "Fatigue ↓" },
  { value: "salary_desc", label: "Cap Hit ↓" },
  { value: "term_desc", label: "Term ↓" },
  { value: "asset_value_desc", label: "Asset Value ↓" },
];

const POSITION_FILTERS = ["ALL", "F", "C", "LW", "RW", "D", "LD", "RD", "G"];



const POTENTIAL_ORDER = {
  Franchise: 100,
  Elite: 92,
  "Top Pair D": 87,
  "Top Line": 86,
  Starter: 86,
  "Top 4 D": 80,
  "Top 6": 80,
  Tandem: 78,
  "Middle 6": 70,
  "Third Pair D": 68,
  Backup: 68,
  "Bottom 6": 61,
  Depth: 50,
  AHL: 38,
  Unknown: 0,
  "—": 0,
};

const ATTRIBUTE_BUCKETS = {
  SKATER_OFFENSE: [
    "offense",
    "shooting",
    "shooting_accuracy",
    "shot_accuracy",
    "wrist_shot_accuracy",
    "slap_shot_accuracy",
    "shooting_power",
    "shot_power",
    "wrist_shot_power",
    "slap_shot_power",
    "finishing",
    "scoring",
    "goalscoring",
    "playmaking",
    "passing",
    "puck_control",
    "deking",
    "hands",
    "offensive_iq",
    "creativity",
    "vision",
  ],
  SKATER_DEFENSE: [
    "defense",
    "defensive_iq",
    "checking_defense",
    "stick_checking",
    "shot_blocking",
    "positioning",
    "backchecking",
    "gap_control",
    "takeaways",
    "faceoffs",
    "discipline",
  ],
  SKATER_SKATING: [
    "skating",
    "speed",
    "acceleration",
    "agility",
    "balance",
    "edgework",
    "endurance",
    "stamina",
  ],
  SKATER_PHYSICAL: [
    "physical",
    "strength",
    "checking",
    "body_checking",
    "hitting",
    "durability",
    "grit",
    "toughness",
    "net_front",
  ],
  SKATER_MENTAL: [
    "mental",
    "hockey_iq",
    "iq",
    "consistency",
    "clutch",
    "poise",
    "leadership",
    "work_ethic",
    "competitiveness",
  ],
  GOALIE_TECHNICAL: [
    "goalie",
    "goaltending",
    "reflexes",
    "glove",
    "blocker",
    "stick_low",
    "five_hole",
    "angles",
    "rebound_control",
    "save_recovery",
    "butterfly",
  ],
  GOALIE_ATHLETIC: [
    "speed",
    "agility",
    "lateral_movement",
    "flexibility",
    "explosiveness",
    "balance",
    "endurance",
    "stamina",
  ],
  GOALIE_MENTAL: [
    "mental",
    "hockey_iq",
    "iq",
    "poise",
    "composure",
    "consistency",
    "clutch",
    "focus",
    "vision",
  ],
  GOALIE_PUCK: [
    "puck_playing",
    "passing",
    "puck_control",
    "rebound_control",
    "breakout",
  ],
};

const POSITION_WEIGHTS = {
  C: {
    offense: 0.3,
    defense: 0.2,
    skating: 0.2,
    physical: 0.1,
    mental: 0.2,
  },
  LW: {
    offense: 0.36,
    defense: 0.14,
    skating: 0.22,
    physical: 0.12,
    mental: 0.16,
  },
  RW: {
    offense: 0.36,
    defense: 0.14,
    skating: 0.22,
    physical: 0.12,
    mental: 0.16,
  },
  F: {
    offense: 0.34,
    defense: 0.16,
    skating: 0.22,
    physical: 0.12,
    mental: 0.16,
  },
  D: {
    offense: 0.18,
    defense: 0.36,
    skating: 0.18,
    physical: 0.14,
    mental: 0.14,
  },
  LD: {
    offense: 0.18,
    defense: 0.36,
    skating: 0.18,
    physical: 0.14,
    mental: 0.14,
  },
  RD: {
    offense: 0.18,
    defense: 0.36,
    skating: 0.18,
    physical: 0.14,
    mental: 0.14,
  },
  G: {
    technical: 0.48,
    athletic: 0.2,
    mental: 0.22,
    puck: 0.1,
  },
};


function safeNum(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function safeNumOrNull(value) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function safeStr(value, fallback = "—") {
  if (value === null || value === undefined || value === "") return fallback;
  return String(value);
}

function clamp(n, min, max) {
  return Math.max(min, Math.min(max, n));
}

function round1(n) {
  const value = safeNum(n, 0);
  return Math.round(value * 10) / 10;
}

function round0(n) {
  return Math.round(safeNum(n, 0));
}

function pickFirstDefined(...values) {
  for (const value of values) {
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return undefined;
}

function normalizeKey(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/&/g, "and")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_|_$/g, "");
}

function normalizeMoneyMillions(value) {
  const raw = safeNum(value, 0);

  if (!raw) return 0;

  if (raw > 1000000) return raw / 1000000;
  if (raw > 1000) return raw / 1000000;

  return raw;
}

function formatMoneyMillions(value, empty = "—") {
  const n = normalizeMoneyMillions(value);
  if (!Number.isFinite(n) || n <= 0) return empty;
  return `$${n.toFixed(2)}M`;
}

function formatSignedNumber(value, decimals = 1) {
  const n = safeNum(value, 0);
  if (n > 0) return `+${n.toFixed(decimals)}`;
  if (n < 0) return n.toFixed(decimals);
  return Number(0).toFixed(decimals);
}


// Save percentage reads ".916" everywhere in the dossier.
function formatSvPct(value, empty = "—") {
  const n = safeNumOrNull(value);
  if (n === null || n <= 0) return empty;
  const v = n > 1.5 ? n / 100 : n;
  return v.toFixed(3).replace(/^0/, "");
}

function formatDecimal(value, digits = 3, empty = "—") {
  const n = safeNumOrNull(value);
  if (n === null) return empty;
  return n.toFixed(digits);
}

function normalizeRatingScale(value) {
  const n = safeNumOrNull(value);
  if (n === null) return null;

  if (n <= 1 && n >= 0) return clamp(n * 100, 0, 100);
  if (n <= 10 && n > 1) return clamp(n * 10, 0, 100);

  return clamp(n, 0, 100);
}

function normalizePercentScale(value, fallback = 50) {
  const n = safeNumOrNull(value);
  if (n === null) return fallback;
  if (n >= 0 && n <= 1) return clamp(n * 100, 0, 100);
  return clamp(n, 0, 100);
}

function normalizePosition(position) {
  const raw = safeStr(position, "").trim().toUpperCase();

  if (!raw) return "—";

  if (["C", "LW", "RW", "F", "LD", "RD", "D", "G"].includes(raw)) return raw;
  if (raw.includes("GOAL")) return "G";
  if (raw.includes("LEFT") && raw.includes("DEF")) return "LD";
  if (raw.includes("RIGHT") && raw.includes("DEF")) return "RD";
  if (raw.includes("DEF")) return "D";
  if (raw.includes("CENTER") || raw === "CENTRE") return "C";
  if (raw.includes("LEFT") && raw.includes("WING")) return "LW";
  if (raw.includes("RIGHT") && raw.includes("WING")) return "RW";
  if (raw === "WING" || raw === "WINGER" || raw === "FORWARD") return "F";
  if (raw.includes("LW")) return "LW";
  if (raw.includes("RW")) return "RW";
  if (raw.includes("LD")) return "LD";
  if (raw.includes("RD")) return "RD";
  if (raw.includes("D")) return "D";
  if (raw.includes("G")) return "G";
  if (raw.includes("C")) return "C";

  return raw;
}

function isForwardPosition(position) {
  const p = normalizePosition(position);
  return ["C", "LW", "RW", "F"].includes(p);
}

function isDefensePosition(position) {
  const p = normalizePosition(position);
  return ["D", "LD", "RD"].includes(p);
}

function isGoaliePosition(position) {
  return normalizePosition(position) === "G";
}

function positionMatchesFilter(position, filter) {
  const p = normalizePosition(position);

  if (filter === "ALL") return true;
  if (filter === "F") return isForwardPosition(p);
  if (filter === "D") return isDefensePosition(p);

  return p === filter;
}

function getPositionClass(position) {
  if (isGoaliePosition(position)) return "goalie";
  if (isDefensePosition(position)) return "defense";
  if (isForwardPosition(position)) return "forward";
  return "unknown";
}

function getPositionDisplay(position) {
  const p = normalizePosition(position);

  if (p === "G") return "Goalie";
  if (p === "LD") return "Left Defense";
  if (p === "RD") return "Right Defense";
  if (p === "D") return "Defense";
  if (p === "C") return "Center";
  if (p === "LW") return "Left Wing";
  if (p === "RW") return "Right Wing";
  if (p === "F") return "Forward";

  return p || "—";
}


function getPlayerName(player) {
  return safeStr(
    pickFirstDefined(
      player?.name,
      player?.player_name,
      player?.playerName,
      player?.full_name,
      player?.fullName,
      player?.display_name,
      player?.displayName
    ),
    "Unnamed Player"
  );
}

function getPlayerId(player, fallback = "") {
  return safeStr(
    pickFirstDefined(
      player?.id,
      player?.player_id,
      player?.playerId,
      player?.uid,
      player?.key
    ),
    fallback
  );
}

function getPlayerTeamId(player) {
  return safeStr(
    pickFirstDefined(
      player?.team_id,
      player?.teamId,
      player?.team,
      player?.team_abbr,
      player?.teamAbbr,
      player?.rights_team_id,
      player?.rightsTeamId
    ),
    ""
  );
}

function buildFranchiseStatsLookup(franchiseState) {
  const map = new Map();
  const sc = franchiseState?.stats_central || EMPTY_OBJECT;
  const buckets = [
    sc.players,
    sc.skaters,
    sc.goalies,
    sc.user_team_skaters,
    sc.user_leaders,
    sc.leaders,
    franchiseState?.player_season_stats ? Object.values(franchiseState.player_season_stats) : EMPTY_ARRAY,
  ];

  buckets.forEach((rows) => {
    if (!Array.isArray(rows)) return;

    rows.forEach((row) => {
      const id = safeStr(getPlayerId(row, ""), "").toLowerCase();
      if (!id) return;
      map.set(id, row);
    });
  });

  return map;
}

function mergeFranchiseStatsIntoPlayer(player, statsLookup) {
  if (!player || !statsLookup?.size) return player;

  const id = safeStr(getPlayerId(player, ""), "").toLowerCase();
  const statsRow = statsLookup.get(id);
  if (!statsRow) return player;

  const mergedStats = {
    ...(player.season_stats || player.seasonStats || player.stats || EMPTY_OBJECT),
    gp: pickFirstDefined(statsRow.gp, statsRow.games_played),
    g: pickFirstDefined(statsRow.g, statsRow.goals),
    goals: pickFirstDefined(statsRow.goals, statsRow.g),
    a: pickFirstDefined(statsRow.a, statsRow.assists),
    assists: pickFirstDefined(statsRow.assists, statsRow.a),
    pts: pickFirstDefined(statsRow.pts, statsRow.points),
    points: pickFirstDefined(statsRow.points, statsRow.pts),
    ppg: pickFirstDefined(statsRow.ppg, statsRow.points_per_game),
    wins: pickFirstDefined(statsRow.w, statsRow.wins),
    w: pickFirstDefined(statsRow.w, statsRow.wins),
    losses: pickFirstDefined(statsRow.l, statsRow.losses),
    l: pickFirstDefined(statsRow.l, statsRow.losses),
    otl: pickFirstDefined(statsRow.otl, statsRow.ot),
    saves: pickFirstDefined(statsRow.saves, statsRow.sv),
    shots_against: pickFirstDefined(statsRow.shots_against, statsRow.sa),
    goals_against: pickFirstDefined(statsRow.goals_against, statsRow.ga),
    sv_pct: pickFirstDefined(statsRow.save_pct, statsRow.sv_pct, statsRow.savePct, statsRow.svPct),
    save_pct: pickFirstDefined(statsRow.save_pct, statsRow.sv_pct, statsRow.savePct, statsRow.svPct),
    gaa: statsRow.gaa,
    sog: pickFirstDefined(statsRow.sog, statsRow.shots),
    shots: pickFirstDefined(statsRow.shots, statsRow.sog),
    pim: statsRow.pim,
    plus_minus: pickFirstDefined(statsRow.plus_minus, statsRow.pm, statsRow.plusMinus),
    plusMinus: pickFirstDefined(statsRow.plusMinus, statsRow.plus_minus, statsRow.pm),
    toi: pickFirstDefined(statsRow.toi, statsRow.average_toi),
    hits: pickFirstDefined(statsRow.hits, statsRow.hit),
    blocks: pickFirstDefined(statsRow.blocks, statsRow.blk),
    shutouts: pickFirstDefined(statsRow.shutouts, statsRow.so),
    war: pickFirstDefined(statsRow.war),
    cfPct: pickFirstDefined(statsRow.cfPct, statsRow.cf_pct),
    cf_pct: pickFirstDefined(statsRow.cf_pct, statsRow.cfPct),
    xgfPct: pickFirstDefined(statsRow.xgfPct, statsRow.xgf_pct),
    xgf_pct: pickFirstDefined(statsRow.xgf_pct, statsRow.xgfPct),
    league_rank: pickFirstDefined(statsRow.league_rank, statsRow.pts_rank, statsRow.points_rank),
    leagueRank: pickFirstDefined(statsRow.leagueRank, statsRow.league_rank, statsRow.pts_rank),
  };

  return {
    ...player,
    season_stats: mergedStats,
    stats: mergedStats,
    league: formatProspectLeague(player)
      || formatProspectLeague(statsRow)
      || player.league
      || statsRow.league_display
      || statsRow.league_code
      || statsRow.league_name,
    league_display: player.league_display || statsRow.league_display || formatProspectLeague(player) || formatProspectLeague(statsRow),
    team_name: formatProspectTeam(player, statsRow.team_name || player.team_name || statsRow.team_abbrev || statsRow.team_abbr),
  };
}

function isUserOwnedProspect(raw, userTeamId, { honorUserFlags = true } = {}) {
  const uid = safeStr(userTeamId, "").toLowerCase();
  if (!uid) return false;

  // "Is the user's prospect" flags only answer the question for the user's own club;
  // when browsing another team's rights we go by the rights team id alone.
  if (honorUserFlags && (raw?.is_user_prospect || raw?.isUserProspect || raw?.user_prospect || raw?.userProspect)) {
    return true;
  }

  if (honorUserFlags && (raw?.owned_by_user || raw?.ownedByUser || raw?.is_user || raw?.isUser)) {
    return true;
  }

  const rightsFields = [
    raw?.drafted_by_team_id,
    raw?.draftedByTeamId,
    raw?.drafted_by,
    raw?.draftedBy,
    raw?.draft_team_id,
    raw?.draftTeamId,
    raw?.developed_by_team_id,
    raw?.developedByTeamId,
    raw?.rights_team_id,
    raw?.rightsTeamId,
    raw?.nhl_rights_team_id,
    raw?.nhlRightsTeamId,
    raw?.nhl_rights_id,
    raw?.nhlRightsId,
    raw?.owning_team_id,
    raw?.owningTeamId,
    raw?.org_team_id,
    raw?.orgTeamId,
    raw?.prospect_team_id,
    raw?.prospectTeamId,
  ];

  return rightsFields.some((field) => safeStr(field, "").toLowerCase() === uid);
}

const ORG_ROSTER_KEYS = ["nhl", "ahl", "echl", "prospects"];

/** Move one player between the user's organization lists in a roster_browser payload. */
function applyLocalRosterMove(rb, userTeamId, playerId, dest) {
  const pid = String(playerId || "");
  const uid = safeStr(userTeamId, "").toLowerCase();
  let moved = null;
  const strip = (list) =>
    (list || EMPTY_ARRAY).filter((p) => {
      if (getPlayerId(p, "") !== pid) return true;
      moved = moved || p;
      return false;
    });

  const organizations = (rb?.organizations || EMPTY_ARRAY).map((org) => {
    const next = { ...org };
    ORG_ROSTER_KEYS.forEach((key) => {
      if (Array.isArray(org?.[key])) next[key] = strip(org[key]);
    });
    return next;
  });
  const development_leagues = (rb?.development_leagues || EMPTY_ARRAY).map((league) => ({
    ...league,
    teams: (league?.teams || EMPTY_ARRAY).map((team) => ({ ...team, players: strip(team?.players) })),
  }));

  // "junior" and unknown destinations reappear on the background refresh.
  const destKey = ["nhl", "ahl", "echl"].includes(dest) ? dest : dest ? "" : "prospects";
  if (moved && destKey) {
    const org = organizations.find(
      (o) => [o?.team_id, o?.id, o?.abbr].some((v) => safeStr(v, "").toLowerCase() === uid)
    );
    if (org) org[destKey] = [...(org[destKey] || EMPTY_ARRAY), { ...moved, league: destKey === "prospects" ? moved.league : destKey.toUpperCase() }];
  }
  return { ...rb, organizations, development_leagues };
}

function collectMyProspectRawPlayers(rb, franchiseState, userTeamId, userOrganization, { isUserTeam = true } = {}) {
  const rows = [];
  const seen = new Set();
  const ownerOpts = { honorUserFlags: isUserTeam };
  // Another club's rights list is read-only: tag rows as organization rows so the
  // dossier doesn't offer user actions on them.
  const rowSource = isUserTeam ? PLAYER_POOLS.MY_PROSPECTS : PLAYER_POOLS.ORGANIZATION;

  const push = (player, meta = EMPTY_OBJECT) => {
    if (!player) return;

    const id = getPlayerId(player, "");
    const name = getPlayerName(player);
    const dedupeKey = id || `${meta.league || "—"}-${name}`;

    if (seen.has(dedupeKey)) return;
    seen.add(dedupeKey);

    rows.push({
      ...player,
      ...meta,
      _source: rowSource,
      _rights_view: true,
    });
  };

  const orgName = userOrganization?.name || franchiseState?.team?.name || "Organization";

  // Anyone already on the NHL/AHL/ECHL roster (e.g. just signed to an ELC) has left the rights list.
  ["nhl", "ahl", "echl"].forEach((key) => {
    (userOrganization?.[key] || EMPTY_ARRAY).forEach((player) => {
      const id = getPlayerId(player, "");
      if (id) seen.add(id);
    });
  });

  // Rights Held = unsigned / junior pipeline only — not AHL or ECHL (use Organization → AHL/ECHL).
  (userOrganization?.prospects || EMPTY_ARRAY).forEach((player) => {
    const path = safeStr(player?.development_path || player?.post_draft_league, "");
    push(player, {
      league: path || "PROSPECT",
      team_name: player.team_name || orgName,
      pipeline_level: path || "Prospect",
    });
  });

  const uid = safeStr(userTeamId, "").toLowerCase();
  (rb?.development_leagues || EMPTY_ARRAY).forEach((league) => {
    const leagueCode = league?.league_code || league?.league_name || "DEV";
    const leagueDisplay = formatProspectLeague(league);

    (league?.teams || EMPTY_ARRAY).forEach((team) => {
      (team?.players || EMPTY_ARRAY).forEach((player) => {
        if (uid && !isUserOwnedProspect(player, userTeamId, ownerOpts)) return;

        const ctx = {
          ...player,
          league_code: player.league_code || leagueCode,
          league_name: player.league_name || league.league_name,
          league_display: player.league_display || leagueDisplay,
          team_name: player.team_name || team.name || team.team_name,
          team_id: player.team_id || team.team_id,
        };

        push(player, {
          league: formatProspectLeague(ctx) || leagueDisplay,
          league_display: formatProspectLeague(ctx) || leagueDisplay,
          league_code: ctx.league_code,
          league_name: ctx.league_name,
          team_name: formatProspectTeam(ctx, team.name || team.team_name),
          team_id: ctx.team_id,
          dev_league: leagueDisplay,
          pipeline_level: leagueDisplay || leagueCode,
        });
      });
    });
  });

  const extraPools = !isUserTeam ? [] : [
    franchiseState?.prospect_pool,
    franchiseState?.prospectPool,
    franchiseState?.prospects,
    franchiseState?.team_prospects,
    franchiseState?.teamProspects,
    franchiseState?.pipeline,
    franchiseState?.wjc_tournament?.user_prospects,
    franchiseState?.wjc_tournament_bundle?.user_prospects,
    ...(Array.isArray(franchiseState?.pending_ui_popups) ? franchiseState.pending_ui_popups : [])
      .filter((pop) => pop?.kind === "wjc_tournament" || pop?.wjc_live)
      .flatMap((pop) => pop.user_prospects || []),
    ...(Array.isArray(franchiseState?.showcase_archive) ? franchiseState.showcase_archive : [])
      .filter((arch) => arch?.kind === "wjc_tournament" || arch?.wjc_phase)
      .flatMap((arch) => arch.user_prospects || []),
  ];

  extraPools.forEach((pool) => {
    if (!Array.isArray(pool)) return;

    pool.forEach((player) => {
      if (userTeamId && !isUserOwnedProspect(player, userTeamId, ownerOpts)) return;

      push(player, {
        league: player.league || player.dev_league || player.league_code || "PROSPECT",
        team_name: player.team_name || player.roster || orgName,
        pipeline_level: player.roster || player.league || "Prospect",
      });
    });
  });

  return rows;
}

function collectOrganizationPoolPlayers(organizations, poolKey = "nhl") {
  const rows = [];

  (Array.isArray(organizations) ? organizations : EMPTY_ARRAY).forEach((org) => {
    const teamName = safeStr(org?.name || org?.team_name, "—");
    const teamId = safeStr(org?.team_id || org?.id || org?.abbr, "");
    const pool = org?.[poolKey];

    if (!Array.isArray(pool)) return;

    pool.forEach((player) => {
      rows.push({
        ...player,
        _source: PLAYER_POOLS.ORGANIZATION,
        team_name: player?.team_name || teamName,
        team_id: player?.team_id || teamId,
        league: player?.league || poolKey.toUpperCase(),
      });
    });
  });

  return rows;
}

function normalizeArchetype(player) {
  const raw = safeStr(
    pickFirstDefined(
      player?.archetype,
      player?.player_type,
      player?.playerType,
      player?.style,
      player?.type
    ),
    ""
  );

  const key = normalizeKey(raw);

  if (!key) return "Balanced";
  if (key.includes("sniper")) return "Sniper";
  if (key.includes("playmaker")) return "Playmaker";
  if (key.includes("power")) return "Power Forward";
  if (key.includes("two_way_d") || key.includes("twoway_d")) return "Two-Way D";
  if (key.includes("offensive_d")) return "Offensive D";
  if (key.includes("defensive_d")) return "Defensive D";
  if (key.includes("two_way") || key.includes("twoway")) return "Two-Way";
  if (key.includes("defensive")) return "Defensive";
  if (key.includes("grinder")) return "Grinder";
  if (key.includes("enforcer")) return "Enforcer";
  if (key.includes("butterfly")) return "Butterfly";
  if (key.includes("hybrid")) return "Hybrid";
  if (key.includes("standup") || key.includes("stand_up")) return "Standup";

  return raw
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}


function normalizeContract(player) {
  const contract = player?.contract || EMPTY_OBJECT;

  const capHit = normalizeMoneyMillions(
    pickFirstDefined(
      contract.cap_hit,
      contract.capHit,
      contract.aav,
      contract.salary,
      player?.cap_hit,
      player?.capHit,
      player?.aav,
      player?.salary
    )
  );

  const aav = normalizeMoneyMillions(
    pickFirstDefined(contract.aav, contract.cap_hit, contract.capHit, player?.aav, capHit)
  );

  const salary = normalizeMoneyMillions(
    pickFirstDefined(
      contract.salary,
      contract.base_salary,
      contract.baseSalary,
      player?.salary,
      player?.base_salary,
      player?.baseSalary,
      capHit
    )
  );

  const term = safeNum(
    pickFirstDefined(
      contract.term,
      contract.years,
      contract.years_remaining,
      contract.yearsRemaining,
      player?.contract_term,
      player?.contractTerm,
      player?.term,
      player?.years_remaining,
      player?.yearsRemaining
    ),
    0
  );

  const yearsRemaining = safeNum(
    pickFirstDefined(
      contract.years_remaining,
      contract.yearsRemaining,
      player?.years_remaining,
      player?.yearsRemaining
    ),
    term
  );

  const rawExpiry = safeStr(
    pickFirstDefined(
      contract.expiry,
      contract.expires,
      contract.expiry_year,
      contract.expiryYear,
      player?.contract_expiry,
      player?.contractExpiry,
      player?.expiry
    ),
    ""
  );

  const expiryYear = safeNumOrNull(
    pickFirstDefined(contract.expiry_year, contract.expiryYear, player?.expiry_year)
  );

  const rawType = pickFirstDefined(
    contract.contract_type,
    contract.contractType,
    contract.type,
    player?.contract_type,
    player?.contractType
  );
  const hasCapOrTerm = capHit > 0 || term > 0;

  const signedStatusHint = safeStr(
    pickFirstDefined(contract.signed_status, player?.signed_status, player?.rights_status),
    ""
  ).toLowerCase();

  const rawTypeLower = safeStr(rawType, "").toLowerCase();
  const explicitlyUnsigned =
    rawTypeLower === "unsigned" || (!rawTypeLower && signedStatusHint.includes("unsign"));

  // Unsigned only when there's no cap/term evidence AND the type explicitly
  // (or via rights/signed status) says Unsigned — an empty/unknown type with
  // real cap or term data should never read as unsigned.
  const isSigned = hasCapOrTerm ? true : Boolean(rawTypeLower) && !explicitlyUnsigned;

  const type = safeStr(rawType, isSigned ? "Standard" : "Unsigned");

  let expiry = rawExpiry;
  if (!expiry || expiry.toLowerCase() === "unsigned") {
    if (term > 0) expiry = `${term} yr remaining`;
    else if (isSigned) expiry = "—";
    else expiry = "No contract";
  }

  const clause = safeStr(
    pickFirstDefined(
      contract.clause,
      contract.trade_clause,
      contract.tradeClause,
      player?.clause,
      player?.trade_clause,
      player?.tradeClause
    ),
    ""
  );
  const clausePending = safeStr(
    pickFirstDefined(contract.clause_pending, contract.clausePending),
    ""
  );
  const clauseKicksInYear = safeNumOrNull(
    pickFirstDefined(contract.clause_kicks_in_year, contract.clauseKicksInYear)
  );
  const clauseDisplay = safeStr(
    pickFirstDefined(contract.clause_display, contract.clauseDisplay),
    ""
  );

  const twoWay = Boolean(pickFirstDefined(contract.two_way, contract.twoWay, player?.two_way));
  const isEntryLevel = Boolean(
    pickFirstDefined(contract.is_entry_level, contract.isEntryLevel, player?.is_entry_level)
  );
  const signingBonusM = normalizeMoneyMillions(
    pickFirstDefined(contract.signing_bonus_m, contract.signingBonusM)
  );
  const performanceBonusM = normalizeMoneyMillions(
    pickFirstDefined(contract.performance_bonus_m, contract.performanceBonusM)
  );
  const minorSalaryM = normalizeMoneyMillions(
    pickFirstDefined(contract.minor_salary_m, contract.minorSalaryM)
  );
  const startYear = safeNumOrNull(pickFirstDefined(contract.start_year, contract.startYear));
  const signedYear = safeNumOrNull(pickFirstDefined(contract.signed_year, contract.signedYear));
  const imported = Boolean(contract.imported || /real_nhl|spotrac/i.test(String(contract.source || "")));

  return {
    capHit,
    aav,
    salary,
    term,
    yearsRemaining,
    expiry,
    expiryYear,
    type,
    clause,
    clausePending,
    clauseKicksInYear,
    clauseDisplay,
    isSigned,
    twoWay,
    isEntryLevel,
    signingBonusM,
    performanceBonusM,
    minorSalaryM,
    startYear,
    signedYear,
    imported,
  };
}

function normalizeSeasonStats(player) {
  const s = player?.season_stats || player?.seasonStats || player?.stats || EMPTY_OBJECT;

  const gp = safeNum(pickFirstDefined(s.gp, s.games_played, s.gamesPlayed, player?.gp), 0);
  const goals = safeNum(pickFirstDefined(s.g, s.goals, player?.goals, player?.g), 0);
  const assists = safeNum(pickFirstDefined(s.a, s.assists, player?.assists, player?.a), 0);
  const points = safeNum(pickFirstDefined(s.pts, s.points, player?.points, player?.pts, goals + assists), goals + assists);
  const shots = safeNum(pickFirstDefined(s.sog, s.shots, s.shots_on_goal, s.shotsOnGoal, player?.shots), 0);
  const hits = safeNum(pickFirstDefined(s.hits, s.hit, player?.hits, player?.hit), 0);
  const blocks = safeNum(pickFirstDefined(s.blocks, s.blk, s.blocked_shots, s.blockedShots, player?.blocks, player?.blk), 0);
  const takeaways = safeNum(pickFirstDefined(s.takeaways, s.tk), 0);
  const giveaways = safeNum(pickFirstDefined(s.giveaways, s.gv), 0);
  const pim = safeNum(pickFirstDefined(s.pim, s.penalty_minutes, s.penaltyMinutes, player?.pim), 0);
    const plusMinusRaw = pickFirstDefined(
      s.plus_minus,
      s.plusMinus,
      s.pm,
      player?.plus_minus,
      player?.pm,
      s.goal_differential_on_ice,
      player?.goal_differential_on_ice
    );
    const gfOn = safeNum(pickFirstDefined(s.gf_on, s.on_ice_gf, player?.gf_on), 0);
    const gaOn = safeNum(pickFirstDefined(s.ga_on, s.on_ice_ga, player?.ga_on), 0);
    const plusMinus =
      plusMinusRaw != null && plusMinusRaw !== ""
        ? safeNum(plusMinusRaw, 0)
        : Math.round(gfOn - gaOn);

  const toiSec = safeNum(
    pickFirstDefined(s.toi_sec, s.time_on_ice_sec, s.toi_total_sec, player?.toi_sec, player?.time_on_ice_sec),
    0
  );
  let toi = safeNum(
    pickFirstDefined(
      s.toi,
      s.average_toi,
      s.avg_toi,
      s.averageToi,
      s.avgToi,
      player?.toi,
      player?.minutes,
      player?.average_toi,
      player?.averageToi
    ),
    0
  );
  if (toiSec > 0 && gp > 0) {
    toi = toiSec / 60 / gp;
  } else if (toi > 25 && gp > 1) {
    toi = toi / gp;
  }

  const wins = safeNum(pickFirstDefined(s.wins, s.w, player?.wins), 0);
  const losses = safeNum(pickFirstDefined(s.losses, s.l, player?.losses), 0);
  const otl = safeNum(pickFirstDefined(s.otl, s.ot, s.overtime_losses, player?.otl), 0);
  const saves = safeNum(pickFirstDefined(s.saves, player?.saves), 0);
  const shotsAgainst = safeNum(pickFirstDefined(s.shots_against, s.shotsAgainst, s.sa, player?.shots_against), 0);
  const goalsAgainst = safeNum(pickFirstDefined(s.goals_against, s.goalsAgainst, s.ga, player?.goals_against), 0);

  const rawSvPct = pickFirstDefined(s.sv_pct, s.save_pct, s.savePct, player?.sv_pct, player?.save_pct);
  const svPct =
    safeNumOrNull(rawSvPct) !== null
      ? safeNum(rawSvPct, 0)
      : shotsAgainst > 0
        ? saves / shotsAgainst
        : 0;

  const rawGaa = pickFirstDefined(s.gaa, player?.gaa);
  const goalieToiSeconds = safeNum(
    pickFirstDefined(s.toi_sec, s.time_on_ice_sec, s.toi_total_sec, player?.toi_sec, player?.time_on_ice_sec),
    0
  );
  const goalieToiMinutes =
    goalieToiSeconds > 0
      ? goalieToiSeconds / 60
      : toi > 0 && gp > 0
        ? toi * gp
        : 0;
  const gaa =
    safeNumOrNull(rawGaa) !== null
      ? safeNum(rawGaa, 0)
      : goalieToiMinutes > 0
        ? (goalsAgainst * 60) / goalieToiMinutes
        : 0;

  return {
    gp,
    g: goals,
    a: assists,
    pts: points,
    ppg: gp > 0 ? points / gp : 0,
    goalsPerGame: gp > 0 ? goals / gp : 0,
    assistsPerGame: gp > 0 ? assists / gp : 0,
    shots,
    shootingPct: shots > 0 ? goals / shots : 0,
    hits,
    blocks,
    takeaways,
    giveaways,
    pim,
    plusMinus,
    toi,
    wins,
    losses,
    otl,
    saves,
    shotsAgainst,
    goalsAgainst,
    svPct,
    gaa,
    shutouts: safeNum(pickFirstDefined(s.shutouts, s.so, player?.shutouts), 0),
    war: safeNumOrNull(pickFirstDefined(s.war, player?.war)),
    cfPct: safeNumOrNull(pickFirstDefined(s.cfPct, s.cf_pct, player?.cfPct)),
    xgfPct: safeNumOrNull(pickFirstDefined(s.xgfPct, s.xgf_pct, player?.xgfPct)),
    leagueRank: safeNumOrNull(pickFirstDefined(s.league_rank, s.leagueRank, s.pts_rank, s.points_rank)),
    teamRank: safeNumOrNull(pickFirstDefined(s.team_rank, s.teamRank)),
  };
}

function getRawRating(player, keys) {
  for (const key of keys) {
    const direct = normalizeRatingScale(player?.[key]);
    if (direct !== null) return direct;

    const ratings = player?.ratings || player?.attributes || player?.rating || EMPTY_OBJECT;
    const nested = normalizeRatingScale(ratings?.[key]);
    if (nested !== null) return nested;

    const normalizedKey = normalizeKey(key);
    const nestedByKey = Object.entries(ratings || {}).find(([candidate]) => normalizeKey(candidate) === normalizedKey);
    if (nestedByKey) {
      const value = normalizeRatingScale(nestedByKey[1]);
      if (value !== null) return value;
    }
  }

  return null;
}

function collectBucketRows(player, bucketKey) {
  const keys = ATTRIBUTE_BUCKETS[bucketKey] || EMPTY_ARRAY;

  return keys
    .map((key) => {
      const value = getRawRating(player, [key]);
      if (value === null) return null;

      return {
        id: key,
        label: key
          .replace(/_/g, " ")
          .replace(/\b\w/g, (char) => char.toUpperCase()),
        value,
      };
    })
    .filter(Boolean);
}

function averageRows(rows) {
  if (!Array.isArray(rows) || !rows.length) return 0;
  return rows.reduce((sum, row) => sum + safeNum(row.value, 0), 0) / rows.length;
}

function normalizeRatingGroups(player) {
  if (Array.isArray(player?.rating_groups) && player.rating_groups.length) {
    return player.rating_groups.map((group, groupIndex) => ({
      key: normalizeKey(group?.title || group?.key || `group_${groupIndex}`),
      title: safeStr(group?.title || group?.label || `Group ${groupIndex + 1}`, "Attributes"),
      rows: Array.isArray(group?.rows)
        ? group.rows.map((row, rowIndex) => ({
            id: safeStr(row?.id || row?.key || `${groupIndex}-${rowIndex}`, `${groupIndex}-${rowIndex}`),
            label: safeStr(row?.label || row?.name || row?.id, "Rating"),
            value: normalizeRatingScale(pickFirstDefined(row?.value, row?.v, row?.rating, row?.score)) || 0,
          }))
        : [],
    }));
  }

  const pos = normalizePosition(player?.position || player?.pos);

  if (pos === "G") {
    return [
      {
        key: "technical",
        title: "Technical",
        rows: collectBucketRows(player, "GOALIE_TECHNICAL"),
      },
      {
        key: "athletic",
        title: "Athletic",
        rows: collectBucketRows(player, "GOALIE_ATHLETIC"),
      },
      {
        key: "mental",
        title: "Mental",
        rows: collectBucketRows(player, "GOALIE_MENTAL"),
      },
      {
        key: "puck",
        title: "Puck Play",
        rows: collectBucketRows(player, "GOALIE_PUCK"),
      },
    ];
  }

  return [
    {
      key: "offense",
      title: "Offense",
      rows: collectBucketRows(player, "SKATER_OFFENSE"),
    },
    {
      key: "defense",
      title: "Defense",
      rows: collectBucketRows(player, "SKATER_DEFENSE"),
    },
    {
      key: "skating",
      title: "Skating",
      rows: collectBucketRows(player, "SKATER_SKATING"),
    },
    {
      key: "physical",
      title: "Physical",
      rows: collectBucketRows(player, "SKATER_PHYSICAL"),
    },
    {
      key: "mental",
      title: "Mental",
      rows: collectBucketRows(player, "SKATER_MENTAL"),
    },
  ];
}

function buildRatingSummary(groups) {
  const summary = {};

  (groups || EMPTY_ARRAY).forEach((group) => {
    const key = normalizeKey(group.key || group.title);
    summary[key] = averageRows(group.rows);
  });

  return summary;
}

function countKnownRatings(groups) {
  return (groups || EMPTY_ARRAY).reduce((sum, group) => {
    return sum + (Array.isArray(group.rows) ? group.rows.length : 0);
  }, 0);
}

function getExplicitOverall(player) {
  const universal = getUniversalOverall(player);
  if (universal > 0) return universal;
  return safeNumOrNull(
    pickFirstDefined(
      player?.true_overall,
      player?.trueOverall,
      player?.overall,
      player?.ovr,
      player?.rating,
      player?.display_overall,
      player?.displayOverall
    )
  );
}

function buildOverallFromRatings(player, ratingSummary, seasonStats) {
  const pos = normalizePosition(player?.position || player?.pos);
  const explicitOverall = getExplicitOverall(player);
  const knownRatingCount = countKnownRatings(player?.rating_groups_normalized || EMPTY_ARRAY);

  const weights = POSITION_WEIGHTS[pos] || POSITION_WEIGHTS[getPositionClass(pos).toUpperCase()] || POSITION_WEIGHTS.F;

  let weighted = 0;
  let usedWeight = 0;

  Object.entries(weights).forEach(([key, weight]) => {
    const value = safeNumOrNull(ratingSummary[key]);

    if (value !== null && value > 0) {
      weighted += value * weight;
      usedWeight += weight;
    }
  });

  const ratingBased = usedWeight > 0 ? weighted / usedWeight : null;

  const productionBoost = buildProductionAdjustment(player, seasonStats);
  const healthAdjustment = buildHealthAdjustment(player);
  const moraleAdjustment = buildMoraleAdjustment(player);
  const fatigueAdjustment = buildFatigueAdjustment(player);

  let base;

  if (ratingBased !== null && explicitOverall !== null) {
    base = ratingBased * 0.65 + explicitOverall * 0.35;
  } else if (ratingBased !== null) {
    base = ratingBased;
  } else if (explicitOverall !== null) {
    base = explicitOverall;
  } else {
    base = 0;
  }

  const trueOverall =
    base > 0
      ? clamp(base + productionBoost + healthAdjustment + moraleAdjustment + fatigueAdjustment, 30, 99)
      : 0;

  // Universal display OVR = backend effective/ovr. Never remix with production.
  const universalDisplay = getUniversalOverall(player);
  const displayOverall =
    universalDisplay > 0
      ? universalDisplay
      : trueOverall > 0
        ? round0(trueOverall)
        : explicitOverall || 0;

  const confidence =
    knownRatingCount >= 15
      ? "High"
      : knownRatingCount >= 8
        ? "Medium"
        : explicitOverall !== null || universalDisplay > 0
          ? "Backend"
          : "Low";

  return {
    explicitOverall: explicitOverall || 0,
    calculatedOverall: ratingBased || 0,
    trueOverall: displayOverall || trueOverall,
    displayOverall,
    baseOverall: getBaseOverall(player) || displayOverall,
    overallDrop: getOverallDrop(player),
    confidence,
    knownRatingCount,
    adjustments: {
      production: productionBoost,
      health: healthAdjustment,
      morale: moraleAdjustment,
      fatigue: fatigueAdjustment,
    },
  };
}

function buildProductionAdjustment(player, stats) {
  const pos = normalizePosition(player?.position || player?.pos);
  const gp = safeNum(stats?.gp, 0);

  if (gp <= 0) return 0;

  if (pos === "G") {
    const svPct = safeNum(stats?.svPct, 0);
    const gaa = safeNum(stats?.gaa, 0);

    let boost = 0;

    if (svPct >= 0.925) boost += 2.4;
    else if (svPct >= 0.915) boost += 1.4;
    else if (svPct >= 0.905) boost += 0.4;
    else if (svPct > 0 && svPct < 0.895) boost -= 1.4;

    if (gaa > 0 && gaa <= 2.25) boost += 1.2;
    else if (gaa >= 3.3) boost -= 1.2;

    return clamp(boost, -3, 3);
  }

  const ppg = safeNum(stats?.ppg, 0);
  const plusMinus = safeNum(stats?.plusMinus, 0);
  const toi = safeNum(stats?.toi, 0);

  let boost = 0;

  if (ppg >= 1.05) boost += 2.4;
  else if (ppg >= 0.82) boost += 1.4;
  else if (ppg >= 0.6) boost += 0.6;
  else if (ppg <= 0.18 && gp >= 15) boost -= 1;

  if (isDefensePosition(pos)) {
    if (toi >= 23) boost += 1.1;
    else if (toi >= 20) boost += 0.6;
    else if (toi > 0 && toi < 13) boost -= 0.5;

    if (plusMinus >= 12) boost += 0.8;
    else if (plusMinus <= -12) boost -= 0.8;
  } else {
    if (toi >= 20) boost += 0.9;
    else if (toi >= 17) boost += 0.5;
    else if (toi > 0 && toi < 10) boost -= 0.5;
  }

  return clamp(boost, -3, 3);
}

function buildHealthAdjustment(player) {
  const status = normalizeHealth(player);
  if (!status.isInjured) return 0;

  if (status.gamesRemaining >= 25) return -3;
  if (status.gamesRemaining >= 10) return -2;
  if (status.gamesRemaining >= 3) return -1;

  return -0.5;
}

function buildMoraleAdjustment(player) {
  const morale = normalizePercentScale(player?.morale, 50);

  if (morale >= 90) return 1;
  if (morale >= 75) return 0.5;
  if (morale <= 25) return -1.2;
  if (morale <= 40) return -0.6;

  return 0;
}

function buildFatigueAdjustment(player) {
  const fatigue = normalizePercentScale(player?.fatigue, 0);

  if (fatigue >= 80) return -1.5;
  if (fatigue >= 65) return -0.9;
  if (fatigue >= 50) return -0.4;

  return 0;
}

function normalizeHealth(player) {
  const gamesRemaining = Math.max(
    0,
    safeNum(
      pickFirstDefined(
        player?.injury_games_remaining,
        player?.games_remaining,
        player?.days_remaining,
        player?.gamesRemaining,
        player?.injury?.games_remaining,
        player?.injury?.gamesRemaining
      ),
      0
    )
  );

  const conductGames = Math.max(
    0,
    safeNum(pickFirstDefined(player?.conduct_games_remaining, player?.conductGamesRemaining), 0)
  );

  const rawStatus = safeStr(
    pickFirstDefined(
      player?.injury_status,
      player?.health_status,
      player?.availability_status,
      player?.status,
      player?.injury?.status
    ),
    ""
  );

  const injuryLabel = safeStr(
    pickFirstDefined(
      player?.injury_label,
      player?.injury_type,
      player?.injuryType,
      player?.injury,
      player?.injury?.label,
      player?.injury?.type,
      player?.injury?.description
    ),
    ""
  );

  const statusKey = normalizeKey(rawStatus);
  const injuryKey = normalizeKey(injuryLabel);
  const availKey = normalizeKey(
    pickFirstDefined(player?.availability_status, player?.availability, player?.status)
  );

  const onLeave =
    player?.conduct_eligible_to_play === false ||
    player?.suspended === true ||
    availKey.includes("leave") ||
    availKey.includes("suspended") ||
    statusKey.includes("leave") ||
    statusKey.includes("suspended");
  const leaveLabel =
    availKey.includes("leave") || statusKey.includes("leave")
      ? "Leave"
      : "Suspended";

  const injuredByFlag =
    player?.is_injured === true ||
    player?.injured === true ||
    player?.isInjured === true ||
    (gamesRemaining > 0 && !onLeave);

  const injuredByText =
    Boolean(injuryKey) &&
    !["healthy", "none", "available", "active"].includes(injuryKey);

  const isInjured =
    !onLeave &&
    (injuredByFlag ||
      injuredByText ||
      statusKey.includes("injured") ||
      statusKey.includes("out") ||
      statusKey.includes("day_to_day") ||
      statusKey.includes("ltir"));

  const isDayToDay =
    statusKey.includes("day") ||
    injuryKey.includes("day") ||
    rawStatus.toLowerCase().includes("day-to-day");

  const isLTIR =
    statusKey.includes("ltir") ||
    injuryKey.includes("ltir") ||
    rawStatus.toLowerCase().includes("ltir") ||
    injuryLabel.toLowerCase().includes("ltir");

  let label = "Healthy";

  if (onLeave) {
    const g = conductGames || gamesRemaining;
    label = g > 0 ? `${leaveLabel} · ${g}g` : leaveLabel;
  } else if (isLTIR) {
    label = gamesRemaining > 0 ? `LTIR · ${gamesRemaining}g` : "LTIR";
  } else if (isDayToDay) {
    label = gamesRemaining > 0 ? `Day-to-day · ${gamesRemaining}g` : "Day-to-day";
  } else if (isInjured) {
    label = injuryLabel && injuryLabel !== "—"
      ? gamesRemaining > 0
        ? `${injuryLabel} · ${gamesRemaining}g`
        : injuryLabel
      : gamesRemaining > 0
        ? `Out · ${gamesRemaining}g`
        : "Injured";
  }

  return {
    isInjured,
    isDayToDay,
    isLTIR,
    isConductLeave: onLeave,
    conductLabel: onLeave ? leaveLabel : "",
    gamesRemaining: onLeave ? conductGames || gamesRemaining : gamesRemaining,
    label,
    rawStatus,
    injuryLabel,
  };
}

function normalizeRosterStatus(player, league) {
  const health = normalizeHealth(player);

  if (health.isConductLeave) return health.conductLabel || "Suspended";
  if (health.isInjured) return "Injured";
  if (player?.scratched === true || player?.is_scratched === true || player?.isScratched === true) return "Scratched";

  const signed = normalizeContract(player).isSigned;
  const poolStatus = safeStr(
    pickFirstDefined(player?.roster_status, player?.rosterStatus, player?.status),
    ""
  );

  const key = normalizeKey(poolStatus);

  if (key.includes("draft")) return "Draft Eligible";
  if (key.includes("unsigned") || !signed) {
    const source = normalizeKey(player?._source || player?.source || "");
    if (source.includes("draft")) return "Draft Eligible";
    if (source.includes("free")) return "Unsigned";
  }

  const lg = safeStr(league, "NHL").toUpperCase();

  if (lg && lg !== "NHL") return "Assigned";

  return "Active";
}

function getMoraleBand(morale) {
  const value = normalizePercentScale(morale, 50);

  if (value >= 85) return { label: "Excellent", tone: "good" };
  if (value >= 70) return { label: "Good", tone: "good" };
  if (value >= 55) return { label: "Stable", tone: "neutral" };
  if (value >= 40) return { label: "Shaky", tone: "warn" };

  return { label: "Poor", tone: "bad" };
}

function getFatigueBand(fatigue) {
  const value = normalizePercentScale(fatigue, 0);

  if (value <= 15) return { label: "Fresh", tone: "good" };
  if (value <= 35) return { label: "Managed", tone: "neutral" };
  if (value <= 60) return { label: "Heavy", tone: "warn" };

  return { label: "Exhausted", tone: "bad" };
}

const TRADE_STABILITY_ESCALATION = {
  0: { shortLabel: "Monitor", label: "Monitor — early concern", tone: "neutral" },
  1: { shortLabel: "Frustrated", label: "Growing frustration", tone: "warn" },
  2: { shortLabel: "Disconnect", label: "Disconnecting from organization", tone: "warn" },
  3: { shortLabel: "Demand", label: "Formal trade demand", tone: "bad" },
  4: { shortLabel: "Crisis", label: "Locker-room crisis", tone: "bad" },
};

function formatPressureLabel(pressure) {
  if (!pressure) return "";
  return String(pressure).replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function lookupTradeStabilityFlag(franchiseState, player) {
  const flags = franchiseState?.trade_stability_roster_flags;
  if (!flags || typeof flags !== "object") return null;
  const pid = String(player?.id || player?.player_id || player?.key || "");
  if (!pid) return null;
  return flags[pid] || null;
}

function getTradeStabilityConcernBand(flag) {
  if (!flag) return null;
  const level = Number(flag.escalation_level ?? flag.escalationLevel ?? 0);
  const preset = TRADE_STABILITY_ESCALATION[level] || TRADE_STABILITY_ESCALATION[0];
  const score = flag.score != null ? Math.round(Number(flag.score)) : null;
  const pressure = flag.top_pressure || flag.topPressure || "";
  const titleParts = [preset.label];
  if (score != null) titleParts.push(`Stability ${score}`);
  if (pressure) titleParts.push(formatPressureLabel(pressure));
  return {
    ...preset,
    escalationLevel: level,
    score,
    topPressure: pressure,
    title: titleParts.join(" · "),
  };
}

function resolvePlayerTradeStabilityConcern(player, franchiseState) {
  const flag = player?.tradeStabilityFlag || lookupTradeStabilityFlag(franchiseState, player);
  return getTradeStabilityConcernBand(flag);
}

function getHealthBand(player) {
  const health = normalizeHealth(player);

  if (health.isConductLeave) return { label: health.label, tone: "bad" };
  if (!health.isInjured) return { label: "Healthy", tone: "good" };
  if (health.isDayToDay) return { label: health.label, tone: "warn" };

  return { label: health.label, tone: "bad" };
}

function getDevelopmentStage(player) {
  const age = safeNum(player?.age, 0);
  const trueOverall = safeNum(player?.trueOverall, safeNum(player?.ovr, 0));
  const potentialScore = safeNum(player?.potentialScore, 0);
  const growth = safeNum(player?.growth, 0);

  if (age <= 20) return "Early Prospect";
  if (age <= 23 && potentialScore >= 75) return "High-Upside Prospect";
  if (age <= 24 && trueOverall < 78) return "Developing";
  if (age <= 28 && trueOverall >= 82) return "Prime Core";
  if (age <= 29) return "Prime";
  if (age <= 32 && growth >= -0.4) return "Veteran Prime";
  if (age <= 35) return "Veteran";
  return "Late Career";
}


function inferGrowth(player) {
  return safeNum(
    pickFirstDefined(
      player?.growth_delta,
      player?.growthDelta,
      player?.dev_delta,
      player?.devDelta,
      player?.overall_delta,
      player?.overallDelta,
      player?.delta_ovr,
      player?.deltaOvr
    ),
    0
  );
}

function inferLeague(player, fallback = "NHL") {
  return safeStr(
    pickFirstDefined(
      player?.league,
      player?.league_name,
      player?.leagueName,
      player?.league_code,
      player?.leagueCode,
      player?.level
    ),
    fallback
  ).toUpperCase();
}

function inferTeamName(player, franchiseState) {
  const direct = pickFirstDefined(player?.team_name, player?.teamName, player?.club_name, player?.clubName);
  const onUserTeam = isDossierPlayerOnUserTeam(player, franchiseState);
  const userName = safeStr(franchiseState?.team?.name, "");
  if (direct && typeof direct === "string" && (onUserTeam || direct !== userName)) return safeStr(direct, "—");
  const tid = getPlayerTeamId(player).toLowerCase();
  const orgs = Array.isArray(franchiseState?.roster_browser?.organizations)
    ? franchiseState.roster_browser.organizations
    : EMPTY_ARRAY;
  const org = orgs.find((row) => safeStr(row?.team_id || row?.id || row?.abbr, "").toLowerCase() === tid);
  if (org?.name || org?.team_name) return safeStr(org.name || org.team_name, "—");
  if (isDossierPlayerOnUserTeam(player, franchiseState)) {
    return safeStr(
      pickFirstDefined(franchiseState?.team?.name, franchiseState?.team?.abbr, franchiseState?.team?.abbreviation),
      "—"
    );
  }
  const abbr = pickFirstDefined(player?.team_abbr, player?.teamAbbr);
  return safeStr(typeof abbr === "string" ? abbr : "", "—");
}

const COUNTRY_NAME_TO_ISO = {
  CAN: "CA",
  CANADA: "CA",
  Canada: "CA",
  USA: "US",
  US: "US",
  "UNITED STATES": "US",
  "United States": "US",
  "United States of America": "US",
  SWE: "SE",
  SWEDEN: "SE",
  Sweden: "SE",
  FIN: "FI",
  FINLAND: "FI",
  Finland: "FI",
  RUS: "RU",
  RUSSIA: "RU",
  Russia: "RU",
  "Russian Federation": "RU",
  CZE: "CZ",
  CZECHIA: "CZ",
  "CZECH REPUBLIC": "CZ",
  Czechia: "CZ",
  "Czech Republic": "CZ",
  SVK: "SK",
  SLOVAKIA: "SK",
  Slovakia: "SK",
  SUI: "CH",
  SWITZERLAND: "CH",
  Switzerland: "CH",
  GER: "DE",
  GERMANY: "DE",
  Germany: "DE",
  NOR: "NO",
  NORWAY: "NO",
  Norway: "NO",
  DEN: "DK",
  DENMARK: "DK",
  Denmark: "DK",
  LAT: "LV",
  LATVIA: "LV",
  Latvia: "LV",
  AUT: "AT",
  AUSTRIA: "AT",
  Austria: "AT",
  KAZ: "KZ",
  KAZAKHSTAN: "KZ",
  Kazakhstan: "KZ",
  BLR: "BY",
  BELARUS: "BY",
  Belarus: "BY",
  UKR: "UA",
  UKRAINE: "UA",
  Ukraine: "UA",
  POL: "PL",
  POLAND: "PL",
  Poland: "PL",
  FRA: "FR",
  FRANCE: "FR",
  France: "FR",
  GBR: "GB",
  "UNITED KINGDOM": "GB",
  "Great Britain": "GB",
  "United Kingdom": "GB",
  JPN: "JP",
  JAPAN: "JP",
  Japan: "JP",
  BEL: "BE",
  BELGIUM: "BE",
  Belgium: "BE",
  NLD: "NL",
  NETHERLANDS: "NL",
  Netherlands: "NL",
  ITA: "IT",
  ITALY: "IT",
  Italy: "IT",
  SVN: "SI",
  SLOVENIA: "SI",
  Slovenia: "SI",
  HRV: "HR",
  CROATIA: "HR",
  Croatia: "HR",
  EST: "EE",
  ESTONIA: "EE",
  Estonia: "EE",
  LTU: "LT",
  LITHUANIA: "LT",
  Lithuania: "LT",
  ROU: "RO",
  ROMANIA: "RO",
  Romania: "RO",
  BGR: "BG",
  BULGARIA: "BG",
  Bulgaria: "BG",
  HUN: "HU",
  HUNGARY: "HU",
  Hungary: "HU",
  ISL: "IS",
  ICELAND: "IS",
  Iceland: "IS",
  IRL: "IE",
  IRELAND: "IE",
  Ireland: "IE",
  AUS: "AU",
  AUSTRALIA: "AU",
  Australia: "AU",
  CHN: "CN",
  CHINA: "CN",
  China: "CN",
  KOR: "KR",
  "SOUTH KOREA": "KR",
  "South Korea": "KR",
  MEX: "MX",
  MEXICO: "MX",
  Mexico: "MX",
};

function resolveCountryCode(raw) {
  const text = String(raw || "").trim();
  if (!text || text === "—") return null;
  if (/^[A-Za-z]{2}$/.test(text)) return text.toUpperCase();

  const upper = text.toUpperCase();
  if (COUNTRY_NAME_TO_ISO[upper]) return COUNTRY_NAME_TO_ISO[upper];
  if (COUNTRY_NAME_TO_ISO[text]) return COUNTRY_NAME_TO_ISO[text];

  const nat = nationalityCode(text);
  if (nat && COUNTRY_NAME_TO_ISO[nat]) return COUNTRY_NAME_TO_ISO[nat];

  return null;
}

function normalizeRosterCountryCode(player) {
  if (!player) return null;

  const enriched = ensurePlayerHeadshotFields(player);
  const candidates = [
    enriched.country_code,
    enriched.countryCode,
    enriched.nationality_code,
    enriched.nationalityCode,
    enriched.nat,
    enriched.nationality,
    enriched.nation,
    enriched.country,
    enriched.birth_country,
    enriched.birthCountry,
    player.country_code,
    player.countryCode,
    player.nationality_code,
    player.nationalityCode,
    player.nat,
    player.nationality,
    player.nation,
    player.country,
    player.birth_country,
    player.birthCountry,
  ];

  for (let i = 0; i < candidates.length; i += 1) {
    const code = resolveCountryCode(candidates[i]);
    if (code) return code;
  }

  return null;
}

function flagApiUrl(countryCode, size = 64, style = "flat") {
  const iso2 = resolveCountryCode(countryCode) || (/^[A-Za-z]{2}$/.test(String(countryCode || "")) ? String(countryCode).toUpperCase() : null);
  if (!iso2) return null;
  return `https://flagsapi.com/${iso2}/${style}/${nearestFlagApiSize(size)}.png`;
}

function resolveRosterFlagLabel(player) {
  if (!player) return null;

  const enriched = ensurePlayerHeadshotFields(player);
  const code = nationalityCode(
    pickFirstDefined(
      enriched.nationality_code,
      enriched.nat,
      enriched.nationality,
      enriched.country,
      player.nat,
      player.nationality,
      player.country
    ) || ""
  );

  if (code) return code;

  return normalizeRosterCountryCode(enriched);
}

function rosterFlagUrl(player, size = 64, style = "flat") {
  const code = normalizeRosterCountryCode(player);
  return flagApiUrl(code, size, style);
}

function inferHandedness(player) {
  const position = normalizePosition(pickFirstDefined(player?.position, player?.pos));
  const isGoalie = isGoaliePosition(position);

  if (isGoalie) {
    const catches = safeStr(
      pickFirstDefined(player?.catches, player?.catch_hand, player?.catchHand, player?.catching_hand),
      ""
    );
    if (catches && catches !== "—") return catches;
  } else {
    const shoots = safeStr(
      pickFirstDefined(player?.shoots, player?.shoot_hand, player?.shootHand, player?.shooting_hand),
      ""
    );
    if (shoots && shoots !== "—") return shoots;
  }

  const generic = safeStr(
    pickFirstDefined(player?.handedness, player?.hand, player?.shoots, player?.catches),
    ""
  );

  return generic && generic !== "—" ? generic : "";
}

function resolveExplicitRole(player) {
  const raw = safeStr(
    pickFirstDefined(
      player?.line_role,
      player?.lineRole,
      player?.roster_role,
      player?.rosterRole,
      player?.depth_role,
      player?.depthRole
    ),
    ""
  );

  if (raw && raw !== "—") {
    return raw.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
  }

  return null;
}

function resolveExplicitSpecialTeams(player) {
  const raw = safeStr(
    pickFirstDefined(
      player?.special_teams,
      player?.specialTeams,
      player?.special_teams_role,
      player?.specialTeamsRole,
      player?.st_role,
      player?.stRole
    ),
    ""
  );

  return raw && raw !== "—" ? raw : null;
}

function resolveExplicitMinutes(player) {
  return safeNumOrNull(
    pickFirstDefined(
      player?.average_toi,
      player?.averageToi,
      player?.avg_toi,
      player?.avgToi,
      player?.toi,
      player?.minutes
    )
  );
}

function displayOverallValue(player) {
  const ovr = getUniversalOverall(player);
  return ovr > 0 ? ovr : "—";
}

function formatHeightDisplay(raw) {
  const h = safeStr(raw, "");
  if (!h || h === "—") return "—";
  if (h.includes("'") && !h.includes('"') && /\d'$/.test(h.trim())) return `${h}"`;
  return h;
}

function formatWeightDisplay(raw) {
  const w = safeStr(raw, "");
  if (!w || w === "—") return "—";
  if (/^\d+$/.test(w.trim())) return `${w} lb`;
  if (!/lb/i.test(w)) return `${w} lb`;
  return w;
}

function formatHandLabel(player) {
  const position = normalizePosition(pickFirstDefined(player?.position, player?.pos));
  const hand = inferHandedness(player);
  if (!hand) return "—";

  const clean = hand
    .replace(/^shoots[:\s.]*/i, "")
    .replace(/^catches[:\s.]*/i, "")
    .replace(/^\./, "")
    .trim();

  const prefix = isGoaliePosition(position) ? "Catches" : "Shoots";
  return `${prefix} ${clean}`;
}

function formatContractStatus(contract) {
  if (!contract) return "—";
  if (!contract.isSigned) return "Unsigned";
  if (contract.term > 0) return `Signed · ${contract.term} yr`;
  if (contract.capHit > 0) return "Signed";
  return contract.type || "—";
}

function formatContractExpiry(contract) {
  if (!contract) return "—";
  if (!contract.isSigned) return "—";
  const exp = safeStr(contract.expiry, "");
  if (exp && exp.toLowerCase() !== "unsigned" && exp.toLowerCase() !== "no contract") return exp;
  if (contract.term > 0) return `${contract.term} yr remaining`;
  return "—";
}

function displayStatValue(value, { allowZero = true } = {}) {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return safeStr(value, "—");
  if (!allowZero && n === 0) return "—";
  return n;
}

function lastCareerSeasonSummary(player) {
  const seasons = Array.isArray(player?.career_seasons) ? player.career_seasons : EMPTY_ARRAY;
  if (!seasons.length) return null;

  // Prefer the most recent completed season over an in-progress current one.
  const completed = seasons.filter((row) => !row?.is_current_season);
  const pool = completed.length ? completed : seasons;
  const last = pool[pool.length - 1];
  if (!last) return null;

  const seasonLabel = safeStr(pickFirstDefined(last?.season, last?.year), "");

  if (isGoaliePosition(player.position)) {
    const gp = safeNum(pickFirstDefined(last?.gp, last?.games_played), 0);
    if (!gp) return null;
    const wins = safeNum(pickFirstDefined(last?.wins, last?.w), 0);
    const losses = safeNum(pickFirstDefined(last?.losses, last?.l), 0);
    const otl = safeNum(last?.otl, 0);
    return seasonLabel ? `${seasonLabel}: ${wins}-${losses}-${otl}` : `${wins}-${losses}-${otl}`;
  }

  const gp = safeNum(pickFirstDefined(last?.gp, last?.games_played), 0);
  const goals = safeNum(pickFirstDefined(last?.g, last?.goals), 0);
  const assists = safeNum(pickFirstDefined(last?.a, last?.assists), 0);
  const pts = safeNum(pickFirstDefined(last?.pts, last?.points), 0);
  if (!gp && !goals && !assists && !pts) return null;

  const body = gp ? `${pts} pts in ${gp} GP` : `${pts} pts`;
  return seasonLabel ? `${seasonLabel}: ${body}` : body;
}

function minorSeasonSummary(player) {
  const m = player?.minor_season;
  if (!m || !safeNum(m.gp, 0)) return null;
  const lg = safeStr(m.league, "Junior");
  if (isGoaliePosition(player.position)) {
    const sv = safeNum(m.sv_pct, 0);
    return `${lg}: ${m.gp} GP · ${safeNum(m.w, 0)}-${safeNum(m.l, 0)}${sv ? ` · ${formatDecimal(sv > 1 ? sv / 100 : sv, 3)}` : ""}`;
  }
  return `${lg}: ${m.gp} GP · ${safeNum(m.g, 0)}-${safeNum(m.a, 0)}-${safeNum(m.pts, 0)}`;
}

function compactBoardStats(player) {
  if (!player) return "—";

  const stats = player.season_stats || EMPTY_OBJECT;
  if (!safeNum(stats.gp, 0) && player.minor_season) {
    const minor = minorSeasonSummary(player);
    if (minor) return minor;
  }

  if (isGoaliePosition(player.position)) {
    const gp = safeNum(stats.gp, 0);
    const wins = safeNum(stats.wins, 0);
    const losses = safeNum(stats.losses, 0);
    const otl = safeNum(stats.otl, 0);
    const sv = safeNum(stats.svPct, 0);
    const gaa = safeNum(stats.gaa, 0);

    if (!gp && !wins && !losses && !otl && !sv && !gaa) return lastCareerSeasonSummary(player) || "—";

    return `${gp} GP · ${wins}-${losses}-${otl} · ${sv ? formatSvPct(sv) : "—"} SV% · ${gaa ? gaa.toFixed(2) : "—"} GAA`;
  }

  const gp = safeNum(stats.gp, 0);
  const goals = safeNum(stats.g, 0);
  const assists = safeNum(stats.a, 0);
  const points = safeNum(stats.pts, 0);

  if (!gp && !goals && !assists && !points) return lastCareerSeasonSummary(player) || "—";

  return `${gp} GP · ${goals} G · ${assists} A · ${points} PTS`;
}

function capHitDisplay(player) {
  const contract = player?.contract || EMPTY_OBJECT;
  const capHit = safeNum(contract.capHit, 0);

  if (!contract.isSigned && capHit <= 0) return "Unsigned";
  if (capHit <= 0) return "—";

  return formatMoneyMillions(capHit);
}

function contractSummaryDisplay(player) {
  const contract = player?.contract || EMPTY_OBJECT;

  if (!contract.isSigned) return "Unsigned";
  if (contract.capHit > 0 && contract.term > 0) return `${formatMoneyMillions(contract.capHit)} · ${contract.term} yr`;
  if (contract.capHit > 0) return formatMoneyMillions(contract.capHit);
  if (contract.term > 0) return `${contract.term} yr`;

  return "—";
}

// The enriched roster row invents a deterministic jersey number for display
// slots when no real number exists — never surface that fake value as if it
// were the player's actual sweater number.
function resolveJerseyNumber(player) {
  const real = safeNumOrNull(pickFirstDefined(player?.jersey_number, player?.jerseyNumber));
  return real !== null ? real : null;
}

function potentialToneClass(score) {
  const value = safeNum(score, 0);
  if (value >= 88) return "is-elite";
  if (value >= 76) return "is-franchise";
  if (value >= 60) return "is-good";
  return "is-neutral";
}

function inferNationality(player) {
  return safeStr(
    pickFirstDefined(
      player?.nationality,
      player?.nation,
      player?.country,
      player?.nat
    ),
    "—"
  );
}

function inferHeight(player) {
  const display = safeStr(
    pickFirstDefined(player?.height_display, player?.heightDisplay),
    ""
  );
  if (display && display !== "—") return display;

  const cm = safeNum(player?.height_cm, 0);
  if (cm > 0) {
    const totalIn = Math.round(cm / 2.54);
    const ft = Math.floor(totalIn / 12);
    const inch = totalIn % 12;
    return `${ft}'${inch}"`;
  }

  return safeStr(pickFirstDefined(player?.hgt, player?.height), "—");
}

function inferWeight(player) {
  const lbs = safeNum(player?.weight, 0);
  if (lbs > 0) return `${Math.round(lbs)} lb`;

  const kg = safeNum(player?.weight_kg, 0);
  if (kg > 0) return `${Math.round(kg * 2.20462)} lb`;

  return safeStr(pickFirstDefined(player?.wgt), "—");
}

function formatBirthday(player) {
  const raw = safeStr(
    pickFirstDefined(player?.birth_date, player?.birthDate, player?.birthday, player?.dob),
    ""
  );
  if (!raw || raw === "—" || raw.startsWith("0000") || raw.startsWith("1900-01")) return "—";
  // Accept YYYY-MM-DD and render as "Mar 25, 2005"
  const m = raw.match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (!m) return raw;
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const month = months[Math.max(0, Math.min(11, Number(m[2]) - 1))];
  return `${month} ${Number(m[3])}, ${m[1]}`;
}

function inferRole(player, position, trueOverall) {
  const raw = safeStr(
    pickFirstDefined(
      player?.line_role,
      player?.lineRole,
      player?.role,
      player?.roster_role,
      player?.rosterRole,
      player?.depth_role,
      player?.depthRole
    ),
    ""
  );

  if (raw && raw !== "—") {
    return raw
      .replace(/_/g, " ")
      .replace(/\b\w/g, (char) => char.toUpperCase());
  }

  const pos = normalizePosition(position);
  const ovr = safeNum(trueOverall, 0);

  if (pos === "G") {
    if (ovr >= 84) return "Starter";
    if (ovr >= 78) return "Tandem";
    if (ovr >= 72) return "Backup";
    return "Depth Goalie";
  }

  if (isDefensePosition(pos)) {
    if (ovr >= 84) return "Top Pair";
    if (ovr >= 78) return "Top 4";
    if (ovr >= 72) return "Third Pair";
    return "Depth Defense";
  }

  if (ovr >= 84) return "Top Line";
  if (ovr >= 78) return "Top 6";
  if (ovr >= 72) return "Middle 6";
  if (ovr >= 67) return "Bottom 6";

  return "Depth Forward";
}

function inferSpecialTeams(player, position, trueOverall, ratingSummary) {
  const raw = safeStr(
    pickFirstDefined(
      player?.special_teams,
      player?.specialTeams,
      player?.special_teams_role,
      player?.specialTeamsRole,
      player?.st_role,
      player?.stRole
    ),
    ""
  );

  if (raw && raw !== "—") return raw;

  const pos = normalizePosition(position);
  const offense = safeNum(ratingSummary?.offense, 0);
  const defense = safeNum(ratingSummary?.defense, 0);
  const technical = safeNum(ratingSummary?.technical, 0);
  const ovr = safeNum(trueOverall, 0);

  if (pos === "G") {
    if (ovr >= 84 || technical >= 84) return "Starter Usage";
    if (ovr >= 78) return "Tandem Usage";
    return "Backup Usage";
  }

  if (offense >= 82 && defense >= 78) return "PP + PK";
  if (offense >= 82) return "Power Play";
  if (defense >= 80) return "Penalty Kill";

  return "Even Strength";
}

function inferMinutes(player, position, trueOverall) {
  const direct = safeNumOrNull(
    pickFirstDefined(
      player?.minutes,
      player?.toi,
      player?.average_toi,
      player?.averageToi,
      player?.ice_time,
      player?.iceTime,
      player?.season_stats?.toi,
      player?.stats?.toi
    )
  );

  if (direct !== null) return direct;

  const pos = normalizePosition(position);
  const ovr = safeNum(trueOverall, 0);

  if (!ovr) return 0;

  if (pos === "G") return 0;

  if (isDefensePosition(pos)) {
    if (ovr >= 86) return 24;
    if (ovr >= 80) return 21;
    if (ovr >= 74) return 17;
    return 12;
  }

  if (ovr >= 86) return 20;
  if (ovr >= 80) return 17;
  if (ovr >= 74) return 14;
  if (ovr >= 68) return 10;

  return 7;
}

function getPotentialScoreFromRaw(raw) {
  const value = safeStr(raw, "");
  const exact = POTENTIAL_ORDER[value];

  if (exact !== undefined) return exact;

  const key = normalizeKey(value);

  if (key.includes("franchise")) return 100;
  if (key.includes("elite")) return 92;
  if (key.includes("top_pair")) return 87;
  if (key.includes("top_line")) return 86;
  if (key.includes("starter")) return 86;
  if (key.includes("top_4")) return 80;
  if (key.includes("top_6")) return 80;
  if (key.includes("tandem")) return 78;
  if (key.includes("middle_6")) return 70;
  if (key.includes("third_pair")) return 68;
  if (key.includes("backup")) return 68;
  if (key.includes("bottom_6")) return 61;
  if (key.includes("depth")) return 50;
  if (key.includes("ahl")) return 38;

  return 0;
}

function buildPotentialModel(player, overallModel, ratingSummary, seasonStats) {
  const rawPotential = pickFirstDefined(
    player?.potential,
    player?.potential_tier,
    player?.potentialTier,
    player?.ceiling,
    player?.projection,
    player?.projected_role,
    player?.projectedRole
  );

  const pos = normalizePosition(player?.position || player?.pos);
  const age = safeNum(player?.age, 18);
  const trueOverall = safeNum(overallModel?.trueOverall, 0);
  const growth = inferGrowth(player);
  const ppg = safeNum(seasonStats?.ppg, 0);
  const gp = safeNum(seasonStats?.gp, 0);

  // The backend may already carry a computed 0-100 potential score
  // (potential_score, dev_potential, or a numeric `potential`). That value
  // is authoritative — never blend it with the local estimation heuristics.
  const backendScore = safeNumOrNull(
    pickFirstDefined(player?.potential_score, player?.dev_potential, player?.potential)
  );

  if (backendScore !== null && backendScore > 0) {
    const finalScore = clamp(backendScore, 0, 100);
    const rawPotentialStr = typeof rawPotential === "string" ? rawPotential.trim() : "";
    const isLabelString = rawPotentialStr && Number.isNaN(Number(rawPotentialStr));
    const label = isLabelString ? rawPotentialStr : potentialLabelFromScore(pos, finalScore, trueOverall, age);

    return {
      rawPotential: rawPotential != null ? String(rawPotential) : "",
      potentialLabel: label,
      potentialScore: round0(finalScore),
      potentialConfidence: "Backend",
      potentialBreakdown: {
        base: finalScore,
        age: 0,
        production: 0,
        ratings: 0,
      },
    };
  }

  const explicitScore = typeof rawPotential === "string" ? getPotentialScoreFromRaw(rawPotential) : 0;

  let score = explicitScore || 0;

  if (!score) {
    if (pos === "G") {
      score = estimateGoaliePotentialScore(age, trueOverall, growth, seasonStats, ratingSummary);
    } else if (isDefensePosition(pos)) {
      score = estimateDefensePotentialScore(age, trueOverall, growth, seasonStats, ratingSummary);
    } else {
      score = estimateForwardPotentialScore(age, trueOverall, growth, seasonStats, ratingSummary);
    }
  }

  const ageModifier = buildAgePotentialModifier(age, trueOverall, growth);
  const productionModifier = buildPotentialProductionModifier(pos, gp, ppg, seasonStats);
  const ratingModifier = buildPotentialRatingModifier(pos, ratingSummary);

  const finalScore = clamp(score + ageModifier + productionModifier + ratingModifier, 25, 100);
  const label = potentialLabelFromScore(pos, finalScore, trueOverall, age);

  return {
    rawPotential: rawPotential || "",
    potentialLabel: label,
    potentialScore: round0(finalScore),
    potentialConfidence: explicitScore ? "Backend" : overallModel?.knownRatingCount >= 8 ? "Calculated" : "Low",
    potentialBreakdown: {
      base: score,
      age: ageModifier,
      production: productionModifier,
      ratings: ratingModifier,
    },
  };
}

function estimateForwardPotentialScore(age, overall, growth, stats, ratings) {
  const offense = safeNum(ratings?.offense, 0);
  const skating = safeNum(ratings?.skating, 0);
  const mental = safeNum(ratings?.mental, 0);
  const ppg = safeNum(stats?.ppg, 0);

  let score = 50;

  if (overall >= 88) score = 90;
  else if (overall >= 84) score = 84;
  else if (overall >= 80) score = 78;
  else if (overall >= 75) score = 70;
  else if (overall >= 70) score = 60;

  if (age <= 20 && overall >= 74) score += 10;
  else if (age <= 22 && overall >= 76) score += 7;
  else if (age <= 24 && overall >= 78) score += 4;

  if (offense >= 86 || skating >= 86) score += 4;
  if (mental >= 84) score += 2;
  if (growth >= 1) score += 5;
  if (ppg >= 0.8 && age <= 25) score += 4;

  return score;
}

function estimateDefensePotentialScore(age, overall, growth, stats, ratings) {
  const defense = safeNum(ratings?.defense, 0);
  const skating = safeNum(ratings?.skating, 0);
  const mental = safeNum(ratings?.mental, 0);
  const toi = safeNum(stats?.toi, 0);

  let score = 50;

  if (overall >= 88) score = 90;
  else if (overall >= 84) score = 86;
  else if (overall >= 80) score = 80;
  else if (overall >= 75) score = 70;
  else if (overall >= 70) score = 60;

  if (age <= 21 && overall >= 73) score += 9;
  else if (age <= 23 && overall >= 76) score += 6;

  if (defense >= 86) score += 4;
  if (skating >= 84) score += 3;
  if (mental >= 84) score += 2;
  if (growth >= 1) score += 5;
  if (toi >= 20 && age <= 25) score += 4;

  return score;
}

function estimateGoaliePotentialScore(age, overall, growth, stats, ratings) {
  const technical = safeNum(ratings?.technical, 0);
  const athletic = safeNum(ratings?.athletic, 0);
  const mental = safeNum(ratings?.mental, 0);
  const svPct = safeNum(stats?.svPct, 0);

  let score = 50;

  if (overall >= 88) score = 90;
  else if (overall >= 84) score = 84;
  else if (overall >= 80) score = 78;
  else if (overall >= 75) score = 68;
  else if (overall >= 70) score = 58;

  if (age <= 22 && overall >= 72) score += 10;
  else if (age <= 25 && overall >= 75) score += 6;

  if (technical >= 85) score += 4;
  if (athletic >= 84) score += 3;
  if (mental >= 84) score += 2;
  if (growth >= 1) score += 5;
  if (svPct >= 0.915 && age <= 26) score += 4;

  return score;
}

function buildAgePotentialModifier(age, overall, growth) {
  if (age <= 20) return 6;
  if (age <= 22) return 4;
  if (age <= 24 && growth >= 0.5) return 2;
  if (age >= 31 && overall < 84) return -6;
  if (age >= 34) return -10;
  return 0;
}

function buildPotentialProductionModifier(pos, gp, ppg, stats) {
  if (gp < 10) return 0;

  if (pos === "G") {
    const svPct = safeNum(stats?.svPct, 0);
    if (svPct >= 0.92) return 4;
    if (svPct >= 0.91) return 2;
    if (svPct > 0 && svPct < 0.89) return -3;
    return 0;
  }

  if (ppg >= 1) return 4;
  if (ppg >= 0.75) return 2;
  if (ppg <= 0.15 && gp >= 20) return -2;

  return 0;
}

function buildPotentialRatingModifier(pos, ratings) {
  if (pos === "G") {
    const technical = safeNum(ratings?.technical, 0);
    const mental = safeNum(ratings?.mental, 0);
    if (technical >= 88 && mental >= 82) return 4;
    if (technical >= 84) return 2;
    return 0;
  }

  if (isDefensePosition(pos)) {
    const defense = safeNum(ratings?.defense, 0);
    const skating = safeNum(ratings?.skating, 0);
    if (defense >= 88 && skating >= 82) return 4;
    if (defense >= 84) return 2;
    return 0;
  }

  const offense = safeNum(ratings?.offense, 0);
  const skating = safeNum(ratings?.skating, 0);
  if (offense >= 88 && skating >= 82) return 4;
  if (offense >= 84 || skating >= 86) return 2;

  return 0;
}

function potentialLabelFromScore(position, score, overall, age) {
  const pos = normalizePosition(position);
  const s = safeNum(score, 0);
  const ovr = safeNum(overall, 0);

  if (s >= 96 && (age <= 27 || ovr >= 90)) return "Franchise";
  if (s >= 88) return "Elite";

  if (pos === "G") {
    if (s >= 83) return "Starter";
    if (s >= 75) return "Tandem";
    if (s >= 65) return "Backup";
    if (s >= 48) return "Depth";
    return "AHL";
  }

  if (isDefensePosition(pos)) {
    if (s >= 84) return "Top Pair D";
    if (s >= 76) return "Top 4 D";
    if (s >= 66) return "Third Pair D";
    if (s >= 50) return "Depth";
    return "AHL";
  }

  if (s >= 84) return "Top Line";
  if (s >= 76) return "Top 6";
  if (s >= 66) return "Middle 6";
  if (s >= 55) return "Bottom 6";
  if (s >= 45) return "Depth";

  return "AHL";
}

function calculateAssetValue(player) {
  const age = safeNum(player?.age, 0);
  const ovr = safeNum(player?.trueOverall, safeNum(player?.ovr, 0));
  const potentialScore = safeNum(player?.potentialScore, 0);
  const capHit = safeNum(player?.contract?.capHit, 0);
  const term = safeNum(player?.contract?.term, 0);
  const health = normalizeHealth(player);
  const growth = safeNum(player?.growth, 0);

  let score = 0;

  score += ovr * 1.5;
  score += potentialScore * 0.75;

  if (age <= 21) score += 12;
  else if (age <= 24) score += 8;
  else if (age <= 28) score += 5;
  else if (age >= 33) score -= 8;

  if (growth >= 1) score += 6;
  else if (growth <= -1) score -= 6;

  if (capHit > 0) {
    if (ovr >= 84 && capHit <= 5) score += 8;
    else if (ovr >= 80 && capHit <= 3) score += 6;
    else if (capHit >= 9 && ovr < 86) score -= 8;
  }

  if (term >= 4 && age <= 27 && ovr >= 80) score += 5;
  if (health.isInjured && health.gamesRemaining >= 15) score -= 8;

  let label = "Depth Asset";

  if (score >= 210) label = "Franchise Cornerstone";
  else if (score >= 185) label = "Elite Core";
  else if (score >= 160) label = "Core Piece";
  else if (score >= 135) label = "Useful NHL Asset";
  else if (score >= 110) label = "Depth / Role Asset";
  else if (score >= 90) label = "Replacement Level";
  else label = "Low Value";

  return {
    score: round0(score),
    label,
  };
}


function toneClass(tone) {
  if (tone === "good") return "is-good";
  if (tone === "warn") return "is-warn";
  if (tone === "bad") return "is-bad";
  if (tone === "medical") return "is-medical";
  if (tone === "premium") return "is-premium";
  return "is-neutral";
}


function buildPlayerNote(player) {
  const pieces = [];

  if (!player) return "No player selected.";

  const pos = normalizePosition(player.position);
  const ovr = safeNum(getUniversalOverall(player), 0);
  const age = safeNum(player.age, 0);
  const potential = safeStr(player.potential, "—");
  const potentialScore = safeNum(player.potentialScore, 0);
  const health = normalizeHealth(player);
  const moraleBand = getMoraleBand(player.morale);
  const fatigueBand = getFatigueBand(player.fatigue);
  const asset = player.asset || calculateAssetValue(player);

  pieces.push(`${getPositionDisplay(pos)} profile with ${ovr || "unavailable"} calculated overall.`);

  if (potentialScore >= 88) {
    pieces.push(`High-end ${potential} ceiling should be protected unless the return is massive.`);
  } else if (potentialScore >= 76) {
    pieces.push(`${potential} projection gives the player real roster-planning value.`);
  } else if (potentialScore <= 50) {
    pieces.push("Projection is mostly depth-based unless development changes.");
  }

  if (age <= 23 && potentialScore >= 75) pieces.push("Still young enough for meaningful growth.");
  if (age >= 32 && ovr < 84) pieces.push("Age curve needs to be monitored.");
  if (health.isInjured) pieces.push(`Health flag: ${health.label}.`);
  if (moraleBand.tone === "bad") pieces.push("Morale is hurting the current read.");
  if (fatigueBand.tone === "bad") pieces.push("Fatigue is high enough to affect deployment.");
  if (asset?.label) pieces.push(`Asset read: ${asset.label}.`);
  if (player.tradeStabilityConcern) {
    pieces.push(`Trade stability: ${player.tradeStabilityConcern.title}.`);
  }

  return pieces.join(" ");
}

// Strictly evidence-driven — only concrete rating rows (top/bottom) and
// measured analytics facts, never generic scouting buzzwords.
const DOSSIER_GOALIE_RATING_RE =
  /goal|glove|blocker|stick|reflex|positioning|rebound|crease|angle|recovery|butterfly|lateral|post|five.?hole|save|tracking|puck handling|puckhandling|composure|consistency|vision|high shot|low shot|screen|breakaway|agility|flexibility/i;

function buildStrengthsConcerns(player) {
  if (!player) return { strengths: [], concerns: [] };

  const groups = Array.isArray(player.rating_groups) ? player.rating_groups : EMPTY_ARRAY;
  const rows = [];
  let suspensionRisk = null;
  const goalieCard = isGoaliePosition(player.position);
  groups.forEach((group) => {
    (group?.rows || EMPTY_ARRAY).forEach((row) => {
      const value = safeNumOrNull(row?.value);
      if (value === null || !row?.label) return;
      // Potential / overall are ceilings, not skills.
      if (/potential|overall|ceiling/i.test(row.label)) return;
      // Higher is worse: never a "strength". Flagged separately below.
      if (row.id === "st_suspension_risk" || /suspension risk/i.test(row.label)) {
        if (value >= 60) suspensionRisk = value;
        return;
      }
      // Goalies carried the skater rating groups too, so a keeper's "strengths"
      // read Board Battles and Transition Speed.
      if (goalieCard && !DOSSIER_GOALIE_RATING_RE.test(`${group?.label || ""} ${row.label}`)) return;
      rows.push({ label: row.label, value });
    });
  });

  const sortedDesc = [...rows].sort((a, b) => b.value - a.value);
  const sortedAsc = [...rows].sort((a, b) => a.value - b.value);

  const strengths = sortedDesc
    .slice(0, 3)
    .filter((row) => row.value >= 78)
    .map((row) => `${row.label} rated ${round0(row.value)}`);

  const concerns = sortedAsc
    .slice(0, 3)
    .filter((row) => row.value <= 68 && row.value > 0)
    .map((row) => `${row.label} rated ${round0(row.value)}`);
  if (suspensionRisk != null) concerns.push(`Suspension risk ${round0(suspensionRisk)}`);

  const stats = player.season_stats || EMPTY_OBJECT;
  const gp = safeNum(stats.gp, 0);
  const isGoalie = isGoaliePosition(player.position);

  if (gp >= 15) {
    if (isGoalie) {
      if (stats.svPct >= 0.918) strengths.push(`${formatSvPct(stats.svPct)} SV% over ${gp} GP`);
      if (stats.svPct > 0 && stats.svPct <= 0.897) concerns.push(`${formatSvPct(stats.svPct)} SV% over ${gp} GP`);
    } else {
      if (stats.shots >= 40 && stats.shootingPct <= 0.06) {
        concerns.push(`${(stats.shootingPct * 100).toFixed(1)}% shooting on ${displayStatValue(stats.shots)} shots`);
      } else if (stats.shots >= 25 && stats.shootingPct >= 0.17) {
        strengths.push(`${(stats.shootingPct * 100).toFixed(1)}% shooting on ${displayStatValue(stats.shots)} shots`);
      }
      if (stats.war != null && Number(stats.war) >= 2) strengths.push(`${Number(stats.war).toFixed(1)} WAR over ${gp} GP`);
      if (stats.war != null && Number(stats.war) <= -1) concerns.push(`${Number(stats.war).toFixed(1)} WAR over ${gp} GP`);
    }
  }

  const contract = player.contract || EMPTY_OBJECT;
  if (!contract.isSigned) {
    concerns.push("Unsigned — no active contract on file");
  } else if (contract.term > 0 && contract.term <= 1) {
    concerns.push(`Contract expires ${contract.expiry || "this season"}`);
  }
  if (contract.capHit >= 8 && getUniversalOverall(player) < 84) {
    concerns.push(`${formatMoneyMillions(contract.capHit)} cap hit against a sub-84 overall`);
  } else if (contract.capHit > 0 && contract.capHit <= 2.5 && getUniversalOverall(player) >= 80) {
    strengths.push(`${formatMoneyMillions(contract.capHit)} cap hit for an 80+ overall`);
  }

  if (player.tradeStabilityConcern) {
    const concern = player.tradeStabilityConcern;
    concerns.unshift(
      `${concern.label}${concern.score != null ? ` — stability ${concern.score}` : ""}${
        concern.topPressure ? ` (${formatPressureLabel(concern.topPressure)})` : ""
      }`
    );
  }

  return {
    strengths: strengths.slice(0, 4),
    concerns: concerns.slice(0, 4),
  };
}

// Factual bullets only — no invented recommendations. Every line traces to
// a concrete field on the player object.
function buildDecisionBullets(player) {
  if (!player) return [];

  const bullets = [];
  const contract = player.contract || EMPTY_OBJECT;
  const health = normalizeHealth(player);

  if (!contract.isSigned) {
    bullets.push({ tone: "warn", text: "Unsigned — no active contract on file" });
  } else if (contract.term > 0 && contract.term <= 1) {
    bullets.push({ tone: "warn", text: `Contract expires ${contract.expiry || "this season"}` });
  }

  const waiverExempt = pickFirstDefined(player.waiver_exempt, player.waiverExempt);
  const waiverOvr = safeNum(pickFirstDefined(player.overall, player.ovr, player.overall_rating), 0);
  const waiverRole = safeStr(pickFirstDefined(player.role, player.roleLabel, player.explicitRole), "").toLowerCase();
  const waiverStar =
    waiverOvr >= 84
    || /top line|top pair|top 6|top 4|first line|first pair|starter/.test(waiverRole);
  if (waiverExempt === false && !waiverStar) {
    bullets.push({ tone: "neutral", text: "Not waiver exempt — needs waivers to reach the minors" });
  }

  const waiverStatus = safeStr(pickFirstDefined(player.waiver_status, player.waiverStatus), "");
  if (waiverStatus && waiverStatus !== "—") {
    bullets.push({ tone: "neutral", text: `Waiver status: ${waiverStatus}` });
  }

  const rightsExpiry = pickFirstDefined(player.rights_expiry_year, player.rightsExpiryYear);
  const rightsType = safeStr(pickFirstDefined(player.rights_type, player.rightsType), "");
  if (rightsExpiry) {
    bullets.push({
      tone: "neutral",
      text: `${rightsType ? `${rightsType} rights` : "Rights"} expire ${rightsExpiry}`,
    });
  }

  if (health.isConductLeave) {
    bullets.push({ tone: "bad", text: health.label });
  } else if (health.isInjured) {
    bullets.push({ tone: health.isDayToDay ? "warn" : "bad", text: `Injured — ${health.label}` });
  }

  const elcSlideEligible = pickFirstDefined(player.elc_slide_eligible, player.elcSlideEligible);
  const slideThreshold = pickFirstDefined(player.slide_games_threshold, player.slideGamesThreshold);
  if (elcSlideEligible && slideThreshold != null) {
    bullets.push({ tone: "neutral", text: `ELC slide eligible below ${slideThreshold} GP` });
  }

  if (player.tradeStabilityConcern) {
    const concern = player.tradeStabilityConcern;
    bullets.push({
      tone: concern.tone,
      text: `Trade concern — ${concern.label}${concern.score != null ? ` (${concern.score})` : ""}`,
    });
  }

  return bullets;
}

function normalizeLivePlayer(player, franchiseState, index) {
  const enriched = enrichRosterPlayer(player, index);
  const source = {
    ...enriched,
    ...player,
  };

  const position = normalizePosition(pickFirstDefined(source.position, source.pos));
  const age = safeNum(pickFirstDefined(source.age, enriched.age), 18);
  const league = inferLeague(source, "NHL");
  const contract = normalizeContract(source);
  const seasonStats = normalizeSeasonStats(source);
  const ratingGroups = normalizeRatingGroups(source);
  const ratingSummary = buildRatingSummary(ratingGroups);

  const overallModel = buildOverallFromRatings(
    {
      ...source,
      position,
      rating_groups_normalized: ratingGroups,
    },
    ratingSummary,
    seasonStats
  );

  const potentialModel = buildPotentialModel(
    {
      ...source,
      position,
      age,
    },
    overallModel,
    ratingSummary,
    seasonStats
  );

  const normalizedBase = {
    ...source,
    _draft: false,
    _source: source._source || "live_roster",
    key: getPlayerId(source, `${getPlayerName(source)}-${index}`),
    id: getPlayerId(source, `${index}`),
    name: getPlayerName(source),
    age,
    position,
    positionClass: getPositionClass(position),
    league,
    teamName: inferTeamName(source, franchiseState),
    nat: inferNationality(source),
    nationality_code:
      resolveCountryCode(
        pickFirstDefined(
          source?.nationality_code,
          source?.nationalityCode,
          source?.country_code,
          source?.countryCode,
          source?.nationality,
          source?.country,
          source?.nat,
          source?.nation,
          source?.birth_country,
          source?.birthCountry
        )
      ) || nationalityCode(inferNationality(source) !== "—" ? inferNationality(source) : ""),
    country_code:
      resolveCountryCode(
        pickFirstDefined(source?.country_code, source?.countryCode, source?.country, source?.birth_country)
      ) || null,
    hgt: inferHeight(source),
    wgt: inferWeight(source),
    birthday: formatBirthday(source),
    birth_date: safeStr(pickFirstDefined(source?.birth_date, source?.birthDate), ""),
    hand: inferHandedness(source) || "Unknown",
    archetype: normalizeArchetype(source),
    morale: normalizePercentScale(source.morale, 50),
    humanDossier: lookupHumanDossier(franchiseState, getPlayerId(source, `${index}`)),
    fatigue: normalizePercentScale(source.fatigue, 0),
    growth: inferGrowth(source),
    contract,
    season_stats: seasonStats,
    rating_groups: ratingGroups,
    chapter_profile: source.chapter_profile || source.dossier?.chapter_profile || null,
    rating_summary: ratingSummary,
    explicitOverall: overallModel.explicitOverall,
    calculatedOverall: overallModel.calculatedOverall,
    trueOverall: overallModel.trueOverall,
    overallConfidence: overallModel.confidence,
    overallAdjustments: overallModel.adjustments,
    knownRatingCount: overallModel.knownRatingCount,
    base_ovr: overallModel.baseOverall || overallModel.displayOverall,
    effective_ovr: overallModel.displayOverall,
    overall_drop: overallModel.overallDrop || 0,
    ovr: overallModel.displayOverall,
    overall: overallModel.displayOverall,
    potential: potentialModel.potentialLabel,
    potentialScore: potentialModel.potentialScore,
    potential_change_season: pickFirstDefined(source.potential_change_season, source.season_potential_delta),
    potentialConfidence: potentialModel.potentialConfidence,
    potentialBreakdown: potentialModel.potentialBreakdown,
  };

  const status = normalizeRosterStatus(normalizedBase, league);
  const role = inferRole(source, position, normalizedBase.trueOverall);
  const specialTeams = inferSpecialTeams(source, position, normalizedBase.trueOverall, ratingSummary);
  const minutes = inferMinutes(source, position, normalizedBase.trueOverall);
  const asset = calculateAssetValue({
    ...normalizedBase,
    status,
    role,
  });

  const output = {
    ...normalizedBase,
    status,
    role,
    roleLabel: role,
    specialTeams,
    minutes,
    explicitRole: resolveExplicitRole(source),
    explicitSpecialTeams: resolveExplicitSpecialTeams(source),
    explicitMinutes: resolveExplicitMinutes(source),
    stage: getDevelopmentStage({
      ...normalizedBase,
      role,
    }),
    asset,
    assetTag: asset.label,
    displayOvr: displayOverallValue(normalizedBase),
  };

  const tradeStabilityFlag = lookupTradeStabilityFlag(franchiseState, output);
  const withConcern = {
    ...output,
    tradeStabilityFlag,
    tradeStabilityConcern: getTradeStabilityConcernBand(tradeStabilityFlag),
  };

  return {
    ...withConcern,
    note: buildPlayerNote(withConcern),
  };
}

/** Shared with TradeHub — identical display OVR/position/role as roster board. */
export function normalizeRosterBrowserPlayer(player, franchiseState, index = 0) {
  return normalizeLivePlayer(
    {
      ...player,
      _source: player?._source || "organization",
      league: player?.league || "NHL",
    },
    franchiseState,
    index,
  );
}

function normalizeDraftPlayer(row, index) {
  const source = {
    ...row,
    _draft: true,
    _source: "draft_class",
  };

  const position = normalizePosition(source.position || source.pos);
  const age = safeNum(source.age, 18);
  const contract = {
    capHit: 0,
    salary: 0,
    term: 0,
    expiry: "Draft rights not signed",
    type: "Unsigned",
    clause: "",
    isSigned: false,
  };

  const seasonStats = normalizeSeasonStats(source);
  const ratingGroups = normalizeRatingGroups(source);
  const ratingSummary = buildRatingSummary(ratingGroups);

  const overallModel = buildOverallFromRatings(
    {
      ...source,
      position,
      rating_groups_normalized: ratingGroups,
      overall: pickFirstDefined(source.true_ovr, source.trueOverall, source.overall, source.ovr),
    },
    ratingSummary,
    seasonStats
  );

  const potentialModel = buildPotentialModel(
    {
      ...source,
      position,
      age,
    },
    overallModel,
    ratingSummary,
    seasonStats
  );

  const rank = safeNum(
    pickFirstDefined(source.rank, source.overall_rank, source.overallRank, source.draft_rank, source.draftRank),
    index + 1
  );

  const trend = normalizeDraftTrend(source);

  const normalizedBase = {
    ...source,
    key: getPlayerId(source, `draft-${rank}-${index}`),
    id: getPlayerId(source, `draft-${rank}-${index}`),
    rank,
    rank_delta: safeNum(pickFirstDefined(source.rank_delta, source.rankDelta, source.stock_change, source.stockChange), 0),
    trendText: trend.text,
    trendClass: trend.className,
    name: getPlayerName(source),
    age,
    position,
    positionClass: getPositionClass(position),
    league: safeStr(
      pickFirstDefined(source.league, source.league_name, source.leagueName, source.league_code, source.leagueCode),
      "Draft"
    ),
    teamName: "Draft Eligible",
    nat: inferNationality(source),
    hgt: inferHeight(source),
    wgt: inferWeight(source),
    birthday: formatBirthday(source),
    birth_date: safeStr(pickFirstDefined(source?.birth_date, source?.birthDate), ""),
    hand: inferHandedness(source) || "Unknown",
    archetype: normalizeArchetype(source),
    morale: 50,
    fatigue: 0,
    growth: inferGrowth(source),
    contract,
    season_stats: seasonStats,
    rating_groups: ratingGroups,
    chapter_profile: source.chapter_profile || source.dossier?.chapter_profile || null,
    rating_summary: ratingSummary,
    explicitOverall: overallModel.explicitOverall,
    calculatedOverall: overallModel.calculatedOverall,
    trueOverall: overallModel.trueOverall,
    overallConfidence: overallModel.confidence,
    overallAdjustments: overallModel.adjustments,
    knownRatingCount: overallModel.knownRatingCount,
    ovr: overallModel.displayOverall,
    true_ovr: safeNum(pickFirstDefined(source.true_ovr, source.trueOverall, overallModel.displayOverall), 0),
    scout_grade: safeStr(pickFirstDefined(source.scout_grade, source.scoutGrade, source.grade), "—"),
    scout_tier: safeStr(pickFirstDefined(source.scout_tier, source.scoutTier, source.tier), "—"),
    potential: potentialModel.potentialLabel,
    potentialScore: potentialModel.potentialScore,
    potentialConfidence: potentialModel.potentialConfidence,
    potentialBreakdown: potentialModel.potentialBreakdown,
    status: "Draft Eligible",
    role: "Prospect",
    roleLabel: "Prospect",
    specialTeams: "Development",
    minutes: 0,
  };

  const asset = calculateAssetValue(normalizedBase);

  return {
    ...normalizedBase,
    asset,
    assetTag: asset.label,
    stage: getDevelopmentStage(normalizedBase),
    note:
      safeStr(source.notes, "") && safeStr(source.notes, "") !== "—"
        ? safeStr(source.notes, "")
        : buildPlayerNote({
            ...normalizedBase,
            asset,
          }),
  };
}

function normalizeDraftTrend(row) {
  const trend = safeStr(pickFirstDefined(row?.trend, row?.stock_trend, row?.stockTrend), "SAME").toUpperCase();
  const delta = safeNum(pickFirstDefined(row?.rank_delta, row?.rankDelta, row?.stock_change, row?.stockChange), 0);

  if (trend === "UP" || delta > 0) {
    return {
      text: `▲${Math.abs(delta) || ""}`,
      className: "is-up",
    };
  }

  if (trend === "DOWN" || delta < 0) {
    return {
      text: `▼${Math.abs(delta) || ""}`,
      className: "is-down",
    };
  }

  if (trend === "NEW") {
    return {
      text: "NEW",
      className: "is-new",
    };
  }

  return {
    text: "—",
    className: "is-flat",
  };
}

function buildPlayerSortFields(player) {
  const stats = player?.season_stats || EMPTY_OBJECT;
  const contract = player?.contract || EMPTY_OBJECT;
  const asset = player?.asset || EMPTY_OBJECT;
  return {
    name: safeStr(player?.name, "").toLowerCase(),
    ovr: safeNum(player?.ovr, 0),
    trueOverall: safeNum(player?.trueOverall, 0),
    potentialScore: safeNum(player?.potentialScore, 0),
    age: safeNum(player?.age, 0),
    morale: safeNum(player?.morale, 0),
    fatigue: safeNum(player?.fatigue, 0),
    pts: safeNum(stats.pts, 0),
    goals: safeNum(stats.g, 0),
    assists: safeNum(stats.a, 0),
    ppg: safeNum(stats.ppg, 0),
    capHit: safeNum(contract.capHit, 0),
    term: safeNum(contract.term, 0),
    assetScore: safeNum(asset.score, 0),
  };
}

function comparePlayerSortFields(a, b, sortKey) {
  switch (sortKey) {
    case "overall_asc":
      return a.ovr - b.ovr || a.age - b.age;

    case "overall_desc":
      return b.ovr - a.ovr || a.age - b.age;

    case "true_overall_desc":
      return b.trueOverall - a.trueOverall || b.ovr - a.ovr;

    case "potential_score_desc":
      return b.potentialScore - a.potentialScore || a.age - b.age;

    case "age_asc":
      return a.age - b.age || b.ovr - a.ovr;

    case "age_desc":
      return b.age - a.age || b.ovr - a.ovr;

    case "name_desc":
      return b.name.localeCompare(a.name);

    case "name_asc":
      return a.name.localeCompare(b.name);

    case "points_desc":
      return b.pts - a.pts || b.goals - a.goals;

    case "goals_desc":
      return b.goals - a.goals || b.pts - a.pts;

    case "assists_desc":
      return b.assists - a.assists || b.pts - a.pts;

    case "ppg_desc":
      return b.ppg - a.ppg || b.pts - a.pts;

    case "morale_desc":
      return b.morale - a.morale || b.ovr - a.ovr;

    case "fatigue_desc":
      return b.fatigue - a.fatigue || b.ovr - a.ovr;

    case "salary_desc":
      return b.capHit - a.capHit || b.ovr - a.ovr;

    case "term_desc":
      return b.term - a.term || b.capHit - a.capHit;

    case "asset_value_desc":
      return b.assetScore - a.assetScore || b.potentialScore - a.potentialScore;

    case "attr_desc":
      return b.attr - a.attr || b.ovr - a.ovr;

    case "height_desc":
      return b.height - a.height || b.weight - a.weight;

    case "weight_desc":
      return b.weight - a.weight || b.height - a.height;

    default:
      return b.ovr - a.ovr || a.age - b.age;
  }
}


function sortPlayersByKey(rows, sortKey, attrKey = "") {
  if (!rows || rows.length <= 1) return rows || EMPTY_ARRAY;
  const keyed = rows.map((player) => {
    const fields = buildPlayerSortFields(player);
    fields.attr = attrValue(player, attrKey || "phy") ?? -1;
    fields.height = attrValue(player, "ht") ?? 0;
    fields.weight = attrValue(player, "wt") ?? 0;
    return { player, fields };
  });
  keyed.sort((a, b) => comparePlayerSortFields(a.fields, b.fields, sortKey));
  return keyed.map((entry) => entry.player);
}


function buildRosterWarnings(players, capInfo) {
  const nhlPlayers = (players || EMPTY_ARRAY).filter((p) => p.league === "NHL");
  const activeNhl = nhlPlayers.filter((p) => p.status === "Active" || p.status === "Scratched");

  const forwards = activeNhl.filter((p) => isForwardPosition(p.position));
  const defense = activeNhl.filter((p) => isDefensePosition(p.position));
  const goalies = activeNhl.filter((p) => isGoaliePosition(p.position));
  const injured = nhlPlayers.filter((p) => p.status === "Injured");

  const warnings = [];

  if (activeNhl.length > NHL_ACTIVE_ROSTER_LIMIT) {
    warnings.push({
      key: "active_limit",
      tone: "bad",
      title: "Active roster over limit",
      body: `${activeNhl.length}/${NHL_ACTIVE_ROSTER_LIMIT} active NHL players.`,
    });
  }

  if (forwards.length < 12) {
    warnings.push({
      key: "forwards_low",
      tone: "warn",
      title: "Forward group thin",
      body: `${forwards.length}/12 active forwards.`,
    });
  }

  if (defense.length < 6) {
    warnings.push({
      key: "defense_low",
      tone: "warn",
      title: "Defense group thin",
      body: `${defense.length}/6 active defensemen.`,
    });
  }

  if (goalies.length < 2) {
    warnings.push({
      key: "goalies_low",
      tone: "bad",
      title: "Goalie coverage problem",
      body: `${goalies.length}/2 active goalies.`,
    });
  }

  if (injured.length > 0) {
    warnings.push({
      key: "injuries",
      tone: "medical",
      title: "Injury impact",
      body: `${injured.length} NHL player${injured.length === 1 ? "" : "s"} currently injured.`,
    });
  }

  if (capInfo && safeNum(capInfo.capSpace, 0) < 0) {
    warnings.push({
      key: "cap_over",
      tone: "bad",
      title: "Over the cap",
      body: `${formatMoneyMillions(Math.abs(capInfo.capSpace))} over the limit.`,
    });
  }

  const tradeConcernPlayers = (players || EMPTY_ARRAY).filter((player) => player.tradeStabilityConcern);
  if (tradeConcernPlayers.length) {
    const hasCritical = tradeConcernPlayers.some(
      (player) => Number(player.tradeStabilityConcern?.escalationLevel ?? 0) >= 3
    );
    warnings.push({
      key: "trade_stability",
      tone: hasCritical ? "bad" : "warn",
      title: "Trade satisfaction concerns",
      body: `${tradeConcernPlayers.length} player${tradeConcernPlayers.length === 1 ? "" : "s"} flagged by agent monitoring.`,
    });

    tradeConcernPlayers.forEach((player) => {
      const concern = player.tradeStabilityConcern;
      warnings.push({
        key: `trade_stability:${player.id || player.key}`,
        tone: concern.tone,
        title: `${player.name} — ${concern.label}`,
        body: concern.title,
        playerId: player.id,
      });
    });
  }

  return warnings;
}

function MiniBadge({ text, tone = "neutral", title = "" }) {
  return (
    <span className={`nhlrost-mini-badge ${toneClass(tone)}`} title={title || text}>
      {text || "—"}
    </span>
  );
}

/** NBA-Jam style streak badge: ON FIRE (hot streak) or ICE COLD (slump). */
function StreakBadge({ player }) {
  const s = player?.streak_badge;
  if (s !== "on_fire" && s !== "ice_cold") return null;
  const fire = s === "on_fire";
  return (
    <span
      title={fire ? "ON FIRE: red-hot scoring streak (small scoring boost)" : "ICE COLD: in a scoring slump"}
      style={{
        marginLeft: 6,
        padding: "1px 6px",
        borderRadius: 4,
        fontSize: "0.62rem",
        fontWeight: 900,
        letterSpacing: "0.08em",
        color: fire ? "#fff4e0" : "#e6f7ff",
        background: fire ? "linear-gradient(90deg,#ff4d00,#ffb300)" : "linear-gradient(90deg,#2a7fff,#7fe3ff)",
        boxShadow: fire ? "0 0 8px rgba(255,90,0,0.7)" : "0 0 8px rgba(80,180,255,0.6)",
        whiteSpace: "nowrap",
      }}
    >
      {fire ? "ON FIRE" : "ICE COLD"}
    </span>
  );
}

function TradeStabilityConcernBadge({ player, franchiseState, compact = false }) {
  const concern = player?.tradeStabilityConcern || resolvePlayerTradeStabilityConcern(player, franchiseState);
  if (!concern) return null;

  return (
    <MiniBadge
      text={compact ? concern.shortLabel : concern.label}
      tone={concern.tone}
      title={concern.title}
    />
  );
}




function ToolbarSelect({ id, label, value, onChange, options, disabled = false, compact = false }) {
  return (
    <label className={`nhlrost-control ${compact ? "nhlrost-control--compact" : ""}`} htmlFor={id}>
      {!compact ? <span>{label}</span> : null}
      <select
        id={id}
        value={value}
        onChange={onChange}
        disabled={disabled}
        aria-label={compact ? label : undefined}
      >
        {(options || EMPTY_ARRAY).map((option) => {
          const optValue = option?.value ?? option;
          const optLabel = option?.label ?? option;

          return (
            <option key={String(optValue)} value={optValue}>
              {optLabel}
            </option>
          );
        })}
      </select>
    </label>
  );
}

function ToolbarInput({ id, label, value, onChange, placeholder, compact = false }) {
  return (
    <label className={`nhlrost-control ${compact ? "nhlrost-control--compact" : ""}`} htmlFor={id}>
      {!compact ? <span>{label}</span> : null}
      <input
        id={id}
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        aria-label={compact ? label : undefined}
      />
    </label>
  );
}


function EmptyPanel({ title = "NO SIGNAL", body = "Board channel empty — adjust filters or reload roster feed.", compact = false }) {
  return (
    <section className={`nhlrost-empty-panel ${compact ? "is-compact" : ""}`}>
      {!compact ? <div className="nhlrost-empty-panel__orb" aria-hidden="true">—</div> : null}
      <p className="nhlrost-empty-panel__phase">{compact ? "OPS STATE" : "ROSTER OPS · STANDBY"}</p>
      <h3>{title}</h3>
      <p>{body}</p>
    </section>
  );
}

/* 8x8 pixel nav icons (Double Dash pixel style, same grid as the player-card PixelIcon). */
const RAIL_PX_COLORS = { k: "#0d1640", y: "#ffd84a", o: "#ff8a1f", w: "#ffffff", b: "#5d8dff", g: "#2fc25b", r: "#ee3b2f", n: "#a8642a", c: "#f3ead3" };
const RAIL_PX_ICONS = {
  home: ["...kk...", "..kook..", ".kooook.", "kkkkkkkk", ".kwwwwk.", ".kwkkwk.", ".kwkkwk.", ".kkkkkk."],
  office: ["..kkkk..", "..k..k..", "kkkkkkkk", "knnnnnnk", "kkkyykkk", "knnnnnnk", "knnnnnnk", "kkkkkkkk"],
  calendar: [".k....k.", "kkkkkkkk", "krrrrrrk", "kkkkkkkk", "kwkwkwwk", "kwwwwwwk", "kwkwwkwk", "kkkkkkkk"],
  roster: [".kk..kk.", "kbbkkbbk", "kbbbbbbk", ".kbwwbk.", ".kbwwbk.", ".kbbbbk.", ".kbbbbk.", ".kkkkkk."],
  stats: ["........", ".....kkk", ".....kgk", "..kkkkgk", "..kykkgk", "kkkykkgk", "kokykkgk", "kkkkkkkk"],
  stories: ["kkkkkkk.", "kwwwwwkk", "kwkkkwkw", "kwwwwwkw", "kwkkkwkw", "kwwwwwkw", "kkkkkkkk", "........"],
  trade: [".....k..", "kkkkkkk.", "kyyyyyyk", "kkkkkkk.", "..k.....", ".kkkkkkk", "kbbbbbbk", ".kkkkkkk"],
};
function RailIcon({ name, size = 30 }) {
  const rows = RAIL_PX_ICONS[name] || RAIL_PX_ICONS.home;
  const cells = [];
  rows.forEach((row, y) =>
    String(row).split("").forEach((ch, x) => {
      if (RAIL_PX_COLORS[ch]) cells.push(<rect key={`${x}-${y}`} x={x} y={y} width="1.02" height="1.02" fill={RAIL_PX_COLORS[ch]} />);
    })
  );
  return (
    <svg className="nhlrost-rail-px" width={size} height={size} viewBox="0 0 8 8" shapeRendering="crispEdges" aria-hidden="true">
      {cells}
    </svg>
  );
}

function PlayerAvatar({ player, size = "lg" }) {
  const enriched = ensurePlayerHeadshotFields(player || {});
  const rosterSize = size === "sm" ? "sm" : size === "md" ? "md" : "lg";
  const flagCode =
    enriched.nationality_code ||
    nationalityCode(
      pickFirstDefined(enriched.nat, enriched.nationality, enriched.country, player?.nat) || ""
    ) ||
    resolveRosterFlagLabel(enriched);

  return (
    <PlayerHeadshot
      player={enriched}
      size={rosterSize}
      variant="card"
      className="nhlrost-headshot"
      number={player?.num}
      flag={flagCode || null}
      preferPhoto
    />
  );
}



function PotentialStack({ player }) {
  const score = safeNum(player?.potentialScore, 0);
  const label = safeStr(player?.potential, "—");
  const tone = score >= 88 ? "premium" : score >= 76 ? "good" : score >= 60 ? "neutral" : "warn";

  return (
    <div className="nhlrost-potential-stack">
      <MiniBadge text={label} tone={tone} />
      <span>{score ? `${score}/100` : "—"}</span>
    </div>
  );
}




function PlayerFlagBadge({ player, size = "sm" }) {
  const enriched = ensurePlayerHeadshotFields(player || {});
  const imgSize = size === "lg" ? 80 : 64;
  const url = rosterFlagUrl(enriched, imgSize, "flat");
  const label = resolveRosterFlagLabel(enriched);
  const [failed, setFailed] = useState(false);

  if (url && !failed) {
    return (
      <img
        className={`nhlrost-flag-badge ${size === "lg" ? "is-lg" : ""}`}
        src={url}
        alt={label || ""}
        loading="lazy"
        onError={() => setFailed(true)}
      />
    );
  }

  if (label) {
    return <span className={`nhlrost-flag-fallback ${size === "lg" ? "is-lg" : ""}`}>{label}</span>;
  }

  return null;
}

function formatGrowthLabel(growth) {
  const tenth = Math.round(Number(growth) * 10) / 10;
  if (!Number.isFinite(tenth) || Math.abs(tenth) < 0.3) return null;
  if (Math.abs(tenth) >= 1) {
    const whole = Math.round(tenth);
    return whole > 0 ? `+${whole}` : String(whole);
  }
  return tenth > 0 ? `+${tenth.toFixed(1)}` : tenth.toFixed(1);
}

function OvrPill({ player, large = false }) {
  const tone = potentialToneClass(safeNum(player?.potentialScore, 0));
  const growth = inferGrowth(player) || safeNum(player?.growth, 0);
  const growthLabel = formatGrowthLabel(growth);

  return (
    <span className={`nhlrost-ovr-pill ${tone} ${large ? "is-large" : ""}`}>
      <span className="nhlrost-ovr-pill__value">{displayOverallValue(player)}</span>
      {getOverallModifierBadge(player) ? (
        <span className="nhlrost-ovr-pill__mod" title={player.ovr_change_reason || getOverallModifierBadge(player)}>
          {getOverallModifierBadge(player)}
        </span>
      ) : null}
      {growthLabel ? (
        <span
          className={`nhlrost-ovr-pill__delta ${growth > 0 ? "is-up" : "is-down"}`}
          title={`Season overall ${growthLabel}`}
        >
          {growthLabel}
        </span>
      ) : null}
    </span>
  );
}

function RosterPlayerFlag({ player }) {
  const enriched = ensurePlayerHeadshotFields(player || {});
  const url = rosterFlagUrl(enriched, 64, "flat");
  const label = resolveRosterFlagLabel(enriched);
  const [failed, setFailed] = useState(false);

  if (url && !failed) {
    return (
      <img
        className="nhlrost-board-row__flag"
        src={url}
        alt={label || ""}
        loading="lazy"
        onError={() => setFailed(true)}
      />
    );
  }

  if (label) {
    return <span className="nhlrost-board-row__flag-fallback">{label}</span>;
  }

  return null;
}

/** "SUSP · 2g" / "LEAVE" for players who cannot dress (shown where injuries show). */
function suspBadgeText(player) {
  const health = normalizeHealth(player);
  if (!health.isConductLeave) return "";
  const tag = health.conductLabel === "Leave" ? "LEAVE" : "SUSP";
  return health.gamesRemaining > 0 ? `${tag} · ${health.gamesRemaining}g` : tag;
}

function rowTeamStyle(player) {
  const id = String(getPlayerTeamId(player) || "").toUpperCase();
  const abbr = (NHL_ABBR_SET && NHL_ABBR_SET.has && NHL_ABBR_SET.has(id) ? id : "") || teamNameToNhlAbbr(player?.teamName || player?.team_name || "") || id;
  if (!abbr) return undefined;
  const pal = teamPalette({ abbr });
  return { "--rbx-team": pal.primary, "--rbx-team2": pal.secondary };
}

function shootsLetter(player) {
  const raw = String(player?.shoots || player?.handedness || "").toUpperCase();
  const m = raw.match(/\b(L|R|LEFT|RIGHT)\b/) || raw.match(/([LR])\W*$/);
  return m ? m[1][0] : "";
}

function stageTone(label) {
  const t = String(label || "").toLowerCase();
  if (/prospect|rookie|develop/.test(t)) return "young";
  if (/late|decline|twilight/.test(t)) return "late";
  if (/veteran/.test(t)) return "vet";
  if (/starter|core/.test(t)) return "core";
  if (/tandem|backup|depth/.test(t)) return "depth";
  return "prime";
}

function PremiumPlayerRow({ player, selected, onSelect, onOpen, showTeam = false, view = "overview", deploy = null, attrKey = "" }) {
  const healthBand = getHealthBand(player);
  const concernLevel = Number(player?.tradeStabilityConcern?.escalationLevel ?? 0);
  const concernClass =
    concernLevel >= 3 ? "has-trade-concern is-critical" : concernLevel > 0 ? "has-trade-concern" : "";
  const susp = suspBadgeText(player);
  const hurt = susp || healthBand.tone !== "good";
  const contract = player?.contract || EMPTY_OBJECT;
  const term = safeNum(contract.term, 0);
  const season = compactBoardStats(player);
  const outlook = developmentOutlook(player);
  const job = rosterJobLabel(player);
  const teamNote = showTeam && player.teamName && player.teamName !== "—" ? player.teamName : "";
  const money = contractRead(player);
  const cells = viewCells(player, view, deploy, attrKey);
  if (cells && view === "development") cells[1] = outlook || "—";
  const variable = cells || [
    player.age ? round0(player.age) : "—",
    capHitDisplay(player),
    job,
    season === "—" ? "No games yet" : season,
  ];

  return (
    <button
      type="button"
      className={`rbx-row view-${view} pos-${player.positionClass || "x"} ${selected ? "is-selected" : ""}${showTeam ? " has-team" : ""}${hurt ? " is-hurt" : ""} ${concernClass}`.trim()}
      style={rowTeamStyle(player)}
      onClick={() => onSelect(player)}
      onDoubleClick={() => (onOpen || onSelect)?.(player)}
    >
      <span className="rbx-row__name">
        <span className="rbx-face">
          <PlayerAvatar player={player} size="md" />
        </span>
        <span className="rbx-row__id">
          <span className="rbx-row__line">
            <strong>{player.name}</strong>
            <StreakBadge player={player} />
            {player.tradeStabilityConcern ? <TradeStabilityConcernBadge player={player} compact /> : null}
            {hurt ? <span className="rbx-hurt" title={healthBand.label}>{susp || healthBand.label}</span> : null}
          </span>
          <span className="rbx-row__meta">
            <span className="rbx-flag"><RosterPlayerFlag player={player} /></span>
            {teamNote ? <em>{teamNote}</em> : null}
            {player.num || player.jerseyNumber || player.jersey_number ? <em>#{player.num || player.jerseyNumber || player.jersey_number}</em> : null}
            {shootsLetter(player) ? <em>{player.position === "G" ? "Catches" : "Shoots"} {shootsLetter(player)}</em> : null}
          </span>
        </span>
      </span>

      <span className={`rbx-row__pos pos-${player.positionClass || "x"}`}>{player.position}</span>

      <span className={`rbx-row__ovr ovr-${(() => { const o = Number(displayOverallValue(player)) || 0; return o >= 90 ? "s" : o >= 85 ? "a" : o >= 80 ? "b" : o >= 75 ? "c" : "d"; })()}`}>
        <OvrPill player={player} />
        {Number(player?.potentialScore) > 0 ? (
          <span className={`rbx-pot pot-${Number(player.potentialScore) >= 90 ? "s" : Number(player.potentialScore) >= 85 ? "a" : Number(player.potentialScore) >= 80 ? "b" : "c"}`} title={`Potential ${Math.round(Number(player.potentialScore))}${player.potentialLabel ? ` · ${player.potentialLabel}` : ""}`}>
            <small>POT</small><b>{Math.round(Number(player.potentialScore))}</b>
          </span>
        ) : null}
        {outlook ? <span className="rbx-outlook">{outlook}</span> : null}
      </span>

      <span className={`rbx-row__age${view === "financial" ? ` is-${money.tone}` : ""}`}><b>{variable[0]}</b></span>

      <span className={`rbx-row__contract is-${money.tone}`}>
        <b>{variable[1]}</b>
        {view === "overview" && contract.isSigned && term > 0 ? <small className={term <= 1 ? "is-expiring" : ""}>{term <= 1 ? "Final year" : `${term} yrs`}</small> : null}
      </span>

      <span className={`rbx-row__role stage-${view === "overview" ? stageTone(variable[2]) : "x"}`} title={view === "overview" ? "Career stage. A saved lineup slot shows on the Deployment view." : undefined}>{variable[2]}</span>

      <span className={`rbx-row__stats${variable[3] === "No games yet" ? " is-empty" : ""}${view === "financial" ? ` is-${money.tone}` : ""}`}>{variable[3]}</span>

    </button>
  );
}

/** Rights Held row extras: signing-interest chip + Talk button (sibling of the row button). */
function RightsTalkExtras({ player, interest, onTalk }) {
  const id = getPlayerId(player, "");
  const si = interest?.[id];
  return (
    <span className="rtalk-extras">
      {si ? (
        <span
          className={`rtalk-chip is-${si.tone || "warn"}`}
          title={si.warning || `Signing interest ${Math.round(Number(si.interest) || 0)} · ${si.label}`}
        >
          {si.leaning_no ? "⚠ " : ""}
          {Math.round(Number(si.interest) || 0)}
        </span>
      ) : null}
      <button type="button" className="rtalk-btn" onClick={() => onTalk(player)} title="Talk to him">
        Talk
      </button>
    </span>
  );
}

function RosterBoardView({ players, selectedPlayerKey, onSelectPlayer, onOpenPlayer, showTeam = false, rightsTalk = null, view = "overview", deployment = null, attrKey = "" }) {
  if (!players.length) {
    return (
      <EmptyPanel
        title="No players loaded"
        body="This pool has no connected players for the current franchise data."
      />
    );
  }

  return (
    <div className="nhlrost-board nhlrost-board-sheet rbx">
      <div className={`rbx-head view-${view}`} aria-hidden="true">
        {viewHeaders(view, attrKey).map((label) => <span key={label}>{label}</span>)}
      </div>
      <div className="nhlrost-board-list">
        {players.map((player, index) =>
          rightsTalk ? (
            <div className="rtalk-wrap" key={player.key || `${player.name}-${index}`}>
              <PremiumPlayerRow
                player={player}
                selected={player.key === selectedPlayerKey}
                onSelect={onSelectPlayer}
                onOpen={onOpenPlayer}
                showTeam={showTeam}
                view={view}
                deploy={deploymentFor(deployment, player)}
                attrKey={attrKey}
              />
              <RightsTalkExtras player={player} interest={rightsTalk.interest} onTalk={rightsTalk.onTalk} />
            </div>
          ) : (
            <PremiumPlayerRow
              key={player.key || `${player.name}-${index}`}
              player={player}
              selected={player.key === selectedPlayerKey}
              onSelect={onSelectPlayer}
              onOpen={onOpenPlayer}
              showTeam={showTeam}
              view={view}
              deploy={deploymentFor(deployment, player)}
              attrKey={attrKey}
            />
          )
        )}
      </div>
    </div>
  );
}


const LEAGUE_POOL_OPTIONS = [
  { value: "nhl", label: "NHL" },
  { value: "ahl", label: "AHL" },
  { value: "echl", label: "ECHL" },
  { value: "rights", label: "Rights Held" },
];

function PlayerSearchModeSegmented({ value, onChange }) {
  return (
    <div className="nhlrost-search-mode-segment" role="group" aria-label="Player search mode">
      {PLAYER_SEARCH_MODE_OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          className={value === option.value ? "is-active" : ""}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

function LeaguePoolSegmented({ value, onChange }) {
  return (
    <div className="nhlrost-pool-segment" role="group" aria-label="League pool">
      {LEAGUE_POOL_OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          className={value === option.value ? "is-active" : ""}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}




function DraftBoardTable({ players, selectedPlayerKey, onSelectPlayer, pageOffset = 0 }) {
  if (!players.length) {
    return <EmptyPanel title="No draft players match" body="The draft board is empty or filtered out." />;
  }

  return (
    <div className="nhlrost-draft-table">
      <div className="nhlrost-draft-table__head">
        <span>Rank</span>
        <span>Move</span>
        <span>Player</span>
        <span>Pos</span>
        <span>Age</span>
        <span>League</span>
        <span>True OVR</span>
        <span>Scout</span>
        <span>Projection</span>
        <span>Type</span>
      </div>

      <div className="nhlrost-draft-table__body">
        {players.map((player, index) => {
          const selected = player.key === selectedPlayerKey;

          return (
            <button
              type="button"
              key={player.key || `draft-${pageOffset + index}`}
              className={`nhlrost-draft-row ${selected ? "is-selected" : ""}`}
              onClick={() => onSelectPlayer(player)}
            >
              <span>{player.rank}</span>
              <span className={`nhlrost-draft-trend ${player.trendClass}`}>{player.trendText}</span>
              <span>
                <strong>{player.name}</strong>
                <em>{player.nat}</em>
              </span>
              <span>{player.position}</span>
              <span>{player.age}</span>
              <span>{player.league}</span>
              <span>{player.true_ovr || player.ovr || "—"}</span>
              <span>{player.scout_grade}</span>
              <span>
                <PotentialStack player={player} />
              </span>
              <span>{player.archetype}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}




/* ─────────────────────────────────────────────────────────────────────────
 * Player dossier (modal). Styles live in components/dossier/PlayerDossier.css
 * under the `pdx-` namespace so the modal renders correctly when imported by
 * other screens (the roster style block is only mounted by RosterScreen).
 * ───────────────────────────────────────────────────────────────────────── */

const DOSSIER_ACRONYMS = new Set([
  "nhl", "ahl", "echl", "ohl", "whl", "qmjhl", "chl", "ncaa", "ushl", "nahl", "bchl", "ajhl",
  "ufa", "rfa", "elc", "ntc", "nmc", "khl", "shl", "vhl", "mhl", "nla", "del", "usa", "gm",
  "ovr", "pot", "wjc", "u18", "u20", "ir", "ltir", "toi", "war", "sog", "pim", "aav",
]);

const DOSSIER_TOKEN_LABELS = {
  european_exclusive: "European",
  european_indefinite: "European (indefinite)",
  indefinite_european_rights: "European (indefinite)",
  chl_exclusive: "CHL",
  ncaa_college: "NCAA",
  exclusive_rights: "Exclusive",
  ufa_exclusive: "UFA exclusive",
  unsigned_drafted: "Unsigned draft pick",
  signed_nhl: "Signed (NHL)",
  signed_ahl: "Signed (AHL)",
  signed_echl: "Signed (ECHL)",
  prospect_pool: "Prospect pool",
  two_way: "Two-way",
  one_way: "One-way",
  entry_level: "Entry-level",
  no_trade: "No-trade",
  no_movement: "No-movement",
};

const DOSSIER_LOCATION_LABELS = {
  nhl: "NHL roster",
  ahl: "AHL",
  echl: "ECHL",
  prospect: "Prospect pool",
  prospects: "Prospect pool",
  prospect_pool: "Prospect pool",
  junior: "Junior",
  juniors: "Junior",
  minors: "Minors",
  europe: "Europe",
  ncaa: "NCAA",
  free_agent: "Free agent",
  ufa: "Free agent",
};

const DOSSIER_DEBUG_BODY = /threshold|profile tags:/i;
const DOSSIER_DEBUG_FALLBACK = "Off-ice situation being monitored by the team.";

function humanizeDossierToken(token) {
  const raw = String(token ?? "").trim();
  if (!raw) return "";
  const key = raw.toLowerCase().replace(/[\s-]+/g, "_");
  if (DOSSIER_TOKEN_LABELS[key]) return DOSSIER_TOKEN_LABELS[key];

  return raw
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((word, index) => {
      const lower = word.toLowerCase();
      if (DOSSIER_ACRONYMS.has(lower)) return lower.toUpperCase();
      if (index === 0) return lower.charAt(0).toUpperCase() + lower.slice(1);
      return lower;
    })
    .join(" ");
}

/** Replace snake_case tokens inside a sentence ("european_exclusive rights expire 2029"). */
function humanizeDossierText(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return "";
  const replaced = raw.replace(/\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b/g, (match) => humanizeDossierToken(match));
  return replaced.charAt(0).toUpperCase() + replaced.slice(1);
}

/** Turn raw enum values ("STANDARD", "nhl", "unsigned_drafted") into display labels. */
function humanizeDossierValue(value, fallback = "—") {
  if (value === null || value === undefined || value === "") return fallback;
  if (typeof value === "number") return String(value);
  if (typeof value === "boolean") return value ? "Yes" : "No";
  const text = String(value).trim();
  if (!text || text === "—") return fallback;
  if (!/^[A-Za-z0-9_\- ]+$/.test(text)) return humanizeDossierText(text);

  const hasUnderscore = text.includes("_");
  const isUpper = text === text.toUpperCase() && /[A-Z]/.test(text);
  const isLower = text === text.toLowerCase() && /[a-z]/.test(text);
  if (!hasUnderscore && !isUpper && !isLower) return text;
  if (!hasUnderscore && !/\s/.test(text) && DOSSIER_ACRONYMS.has(text.toLowerCase())) return text.toUpperCase();
  return humanizeDossierToken(text);
}

function humanizeDossierLocation(value, fallback = "—") {
  const key = safeStr(value, "").trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (!key) return fallback;
  return DOSSIER_LOCATION_LABELS[key] || humanizeDossierValue(value, fallback);
}

function dossierMoraleBand(value) {
  const n = safeNumOrNull(value);
  if (n === null) return null;
  if (n >= 82) return { label: "Very high", tone: "good" };
  if (n >= 70) return { label: "High", tone: "good" };
  if (n >= 58) return { label: "Good", tone: "neutral" };
  if (n >= 45) return { label: "Steady", tone: "neutral" };
  if (n >= 32) return { label: "Uneasy", tone: "warn" };
  return { label: "Low", tone: "bad" };
}

function formatDossierClock(minutes) {
  const m = safeNum(minutes, 0);
  if (m <= 0) return "—";
  return formatAverageTOI({ toi: m });
}

/**
 * Average TOI for display. `player.minutes` is sometimes a season total, so a
 * value above 60 is divided by games played, or labelled as a total.
 */
function resolveDossierToi(player, gpHint) {
  const stats = player?.season_stats || EMPTY_OBJECT;
  const statsGp = safeNum(stats.gp, 0);
  const statsToi = statsGp > 0 ? safeNum(getAverageTOIMinutes({ toi: stats.toi, gp: statsGp }), 0) : 0;
  // A starting goalie plays ~60 minutes a night; the 40-minute skater cap threw
  // his real line away and fell back to a stale 6:03.
  const toiCap = isGoaliePosition(player?.position) ? 66 : 40;
  if (statsGp > 0 && statsToi > 0 && statsToi <= toiCap) return { avg: statsToi };

  const raw = safeNumOrNull(pickFirstDefined(player?.explicitMinutes, player?.minutes));
  if (raw === null || raw <= 0) return null;
  if (raw <= 60) return { avg: raw };

  const gp = safeNum(gpHint, 0) || statsGp;
  if (gp > 0 && raw / gp <= 40) return { avg: raw / gp };
  return { total: raw };
}

function formatDossierToi(toi) {
  if (!toi) return "—";
  if (toi.avg != null) return formatDossierClock(toi.avg);
  return `${Math.round(toi.total).toLocaleString()} min total`;
}

function formatDossierPct(value) {
  const n = safeNumOrNull(value);
  if (n === null) return "—";
  return `${n <= 1.5 ? (n * 100).toFixed(1) : n.toFixed(1)}%`;
}

function resolveDossierUserTeamKeys(franchiseState) {
  const team = franchiseState?.team || franchiseState?.user_team || EMPTY_OBJECT;
  return [
    team.id,
    team.team_id,
    team.abbr,
    team.abbreviation,
    franchiseState?.user_team_id,
    franchiseState?.selected_team_id,
  ]
    .map((value) => safeStr(value, "").trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Whether the dossier player belongs to the user's organization (NHL roster,
 * minors, or held prospect rights). When the franchise context is missing we
 * fall back to "owned" so the original roster behaviour is unchanged.
 */
function isDossierPlayerOnUserTeam(player, franchiseState) {
  if (!player) return false;
  if (
    player._draft ||
    player._source === PLAYER_POOLS.DRAFT_CLASS ||
    player._source === PLAYER_POOLS.FREE_AGENTS ||
    player._source === PLAYER_POOLS.OVERSEAS
  ) {
    return false;
  }

  const keys = resolveDossierUserTeamKeys(franchiseState);
  if (!keys.length) return true;
  if (player._source === PLAYER_POOLS.MY_PROSPECTS) return true;
  if (player.is_user_prospect || player.isUserProspect || player.owned_by_user || player.ownedByUser) return true;

  const pid = safeStr(pickFirstDefined(player.id, player.player_id), "");
  const sameId = (row) => pid && safeStr(pickFirstDefined(row?.id, row?.player_id), "") === pid;

  if ((Array.isArray(franchiseState?.roster) ? franchiseState.roster : EMPTY_ARRAY).some(sameId)) return true;

  const orgs = Array.isArray(franchiseState?.roster_browser?.organizations)
    ? franchiseState.roster_browser.organizations
    : EMPTY_ARRAY;
  const orgIds = new Set(orgs.map((org) => safeStr(org?.team_id || org?.id || org?.abbr, "").toLowerCase()).filter(Boolean));
  const userOrg = orgs.find((org) => keys.includes(safeStr(org?.team_id || org?.id || org?.abbr, "").toLowerCase()));
  const poolKeys = ["nhl", "ahl", "echl", "prospects", "players", "reserve", "injured"];
  if (userOrg && pid && poolKeys.some((key) => Array.isArray(userOrg[key]) && userOrg[key].some(sameId))) return true;

  const teamId = getPlayerTeamId(player).toLowerCase();
  if (teamId && keys.includes(teamId)) return true;
  const onOtherNhlOrg = Boolean(teamId) && orgIds.has(teamId);
  if (!onOtherNhlOrg && keys.some((key) => isUserOwnedProspect(player, key))) return true;
  if (onOtherNhlOrg) return false;
  if (userOrg && pid) return false;

  const userTeamName = safeStr(franchiseState?.team?.name, "").toLowerCase();
  const teamName = safeStr(player.teamName, "").toLowerCase();
  if (userTeamName && teamName && teamName !== "—") return teamName === userTeamName;
  return true;
}

function resolveDossierDraft(player, franchiseState) {
  const yearRaw = player.draft_year || player.draftYear;
  const year = yearRaw != null && Number(yearRaw) > 0 ? Number(yearRaw) : null;
  const roundRaw = player.draft_round || player.draftRound;
  const round = roundRaw != null && Number(roundRaw) > 0 ? Number(roundRaw) : null;
  const overallRaw = pickFirstDefined(player.draft_overall_pick, player.draftOverallPick);
  const overall = overallRaw != null && Number(overallRaw) > 0 ? Number(overallRaw) : null;
  const teamId =
    player.drafted_by_team_id || player.draft_team_id || player.drafted_by_team || player.draftedByTeamId || "";
  const teamName =
    player.drafted_by_team_name ||
    player.draftedByTeamName ||
    (player.draft_team_abbr ? resolveDraftTeamName(player.draft_team_abbr, franchiseState) : "") ||
    resolveDraftTeamName(teamId, franchiseState);
  // A year alone is a projected draft year for an undrafted junior, not a draft.
  const hasDraft = Boolean(overall || round || player.drafted);
  const isUndrafted = Boolean(player.undrafted) && !hasDraft;
  const pickLabel =
    overall != null ? (round != null ? `Round ${round} · #${overall} overall` : `#${overall} overall`) : round != null ? `Round ${round}` : "";
  const summary = hasDraft
    ? [year, pickLabel, teamName].filter(Boolean).join(" · ") || "Drafted"
    : isUndrafted
      ? "Undrafted"
      : "";
  return { year, round, overall, teamId, teamName, hasDraft, isUndrafted, pickLabel, summary };
}

function resolveDraftTeamName(teamId, franchiseState) {
  if (!teamId) return "";
  const tid = String(teamId).toLowerCase();
  const pools = [
    franchiseState?.roster_browser?.organizations,
    franchiseState?.organizations,
    franchiseState?.league_teams,
    franchiseState?.teams,
  ];
  for (const pool of pools) {
    if (!Array.isArray(pool)) continue;
    for (const org of pool) {
      const candidates = [
        org?.team_id,
        org?.id,
        org?.abbr,
        org?.abbreviation,
        org?.short_name,
        org?.shortName,
      ]
        .map((value) => String(value || "").toLowerCase())
        .filter(Boolean);
      if (candidates.includes(tid)) {
        return org.name || org.full_name || org.fullName || org.abbr || org.abbreviation || String(teamId);
      }
    }
  }
  return String(teamId);
}

/* ─── Dossier primitives ─────────────────────────────────────────────── */

function DossierCard({ eyebrow, title, aside, className = "", children }) {
  return (
    <article className={`pdx-card ${className}`.trim()}>
      {eyebrow || title || aside ? (
        <header className="pdx-card__head">
          <div className="pdx-card__titles">
            {eyebrow ? <p className="pdx-card__eyebrow">{eyebrow}</p> : null}
            {title ? <h3 className="pdx-card__title">{title}</h3> : null}
          </div>
          {aside ? <div className="pdx-card__aside">{aside}</div> : null}
        </header>
      ) : null}
      {children}
    </article>
  );
}

function DossierTile({ label, value, sub, tone = "neutral", wide = false }) {
  return (
    <div className={`pdx-tile ${toneClass(tone)} ${wide ? "is-wide" : ""}`.trim()}>
      <span className="pdx-tile__label">{label}</span>
      <strong className="pdx-tile__value">{value === null || value === undefined || value === "" ? "—" : value}</strong>
      {sub ? <span className="pdx-tile__sub">{sub}</span> : null}
    </div>
  );
}

function DossierTiles({ children, dense = false }) {
  return <div className={`pdx-tiles ${dense ? "is-dense" : ""}`.trim()}>{children}</div>;
}

function DossierChip({ children, tone = "neutral", title }) {
  if (children === null || children === undefined || children === "") return null;
  return (
    <span className={`pdx-chip ${tone === "info" ? "is-info" : toneClass(tone)}`} title={title}>
      {children}
    </span>
  );
}

function DossierMeter({ label, value, band }) {
  const n = safeNumOrNull(value);
  const pct = n === null ? 0 : clamp(n, 0, 100);
  return (
    <div className={`pdx-meter ${toneClass(band?.tone)}`}>
      <div className="pdx-meter__top">
        <span className="pdx-tile__label">{label}</span>
        <strong>
          {n === null ? "—" : round0(n)}
          {band ? <em>{band.label}</em> : null}
        </strong>
      </div>
      <div className="pdx-meter__track" aria-hidden="true">
        <i style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function DossierEmpty({ title, body }) {
  return (
    <div className="pdx-empty">
      <strong>{title}</strong>
      {body ? <p>{body}</p> : null}
    </div>
  );
}

function DossierNote({ children }) {
  return <p className="pdx-note">{children}</p>;
}

/* ─── Overview ───────────────────────────────────────────────────────── */

function buildDossierSeasonLine(player) {
  const stats = player.season_stats || EMPTY_OBJECT;
  const gp = safeNum(stats.gp, 0);
  if (gp > 0) {
    if (isGoaliePosition(player.position)) {
      return `${gp} GP · ${safeNum(stats.wins, 0)}-${safeNum(stats.losses, 0)}-${safeNum(stats.otl, 0)} · ${
        stats.svPct ? formatSvPct(stats.svPct) : "—"
      } SV%`;
    }
    return `${gp} GP · ${safeNum(stats.g, 0)} G · ${safeNum(stats.a, 0)} A · ${safeNum(stats.pts, 0)} PTS`;
  }
  return minorSeasonSummary(player) || lastCareerSeasonSummary(player) || "No games yet";
}

function PlayerOverviewPanel({ player, franchiseState }) {
  if (!player) {
    return <DossierEmpty title="No player selected" body="Choose a player from the roster board." />;
  }

  const contract = player.contract || EMPTY_OBJECT;
  // Attributes read the same POT / OVR as the header (86 vs 87 before).
  const heroPot = safeNum(player.potentialScore, 0);
  const heroOvr = safeNum(getUniversalOverall(player), 0);
  const chapterRows = chapterAttributeRows(player).map(([label, value]) => {
    if (/^potential$/i.test(label) && heroPot > 0 && typeof value === "number") return [label, round0(heroPot)];
    if (/^overall$/i.test(label) && heroOvr > 0 && typeof value === "number") return [label, round0(heroOvr)];
    return [label, value];
  });
  const { strengths, concerns } = buildStrengthsConcerns(player);
  const tradeConcern = player.tradeStabilityConcern || resolvePlayerTradeStabilityConcern(player, franchiseState);
  const moraleBand = dossierMoraleBand(player.morale);
  const toi = resolveDossierToi(player);
  const draft = resolveDossierDraft(player, franchiseState);
  const awards = Array.isArray(player.career_awards) ? player.career_awards : EMPTY_ARRAY;
  const stats = player.season_stats || EMPTY_OBJECT;
  const hasSeasonGames = safeNum(stats.gp, 0) > 0;

  return (
    <section className="pdx-stack">
      <DossierCard eyebrow="At a glance" title={hasSeasonGames ? "This season" : "Snapshot"}>
        <DossierTiles>
          <DossierTile label="Season" value={buildDossierSeasonLine(player)} wide />
          <DossierTile label="Avg TOI" value={formatDossierToi(toi)} />
          <DossierTile
            label="Cap hit"
            value={capHitDisplay(player)}
            sub={contract.isSigned ? formatContractExpiry(contract) : null}
          />
          <DossierTile label="Term" value={contract.term ? `${contract.term} yr` : "—"} />
          <DossierTile
            label="Morale"
            value={player.morale != null ? round0(player.morale) : "—"}
            sub={moraleBand?.label}
            tone={moraleBand?.tone}
          />
          <DossierTile
            label="Stability"
            value={tradeConcern ? tradeConcern.shortLabel : "Settled"}
            sub={tradeConcern?.topPressure ? formatPressureLabel(tradeConcern.topPressure) : null}
            tone={tradeConcern ? tradeConcern.tone : "good"}
          />
        </DossierTiles>
      </DossierCard>

      <div className="pdx-grid-2">
        <DossierCard eyebrow="Profile" title={getPositionDisplay(player.position)}>
          <DossierTiles dense>
            <DossierTile label="Height" value={formatHeightDisplay(player.hgt)} />
            <DossierTile label="Weight" value={formatWeightDisplay(player.wgt)} />
            <DossierTile label="Hand" value={formatHandLabel(player)} />
            <DossierTile label="Nationality" value={player.nat && player.nat !== "—" ? player.nat : "—"} />
            <DossierTile label="Archetype" value={humanizeDossierValue(player.archetype)} />
            <DossierTile label="Stage" value={player.stage || "—"} />
            {draft.summary ? <DossierTile label="Draft" value={draft.summary} wide /> : null}
          </DossierTiles>
          {awards.length ? (
            <div className="pdx-chip-row pdx-chip-row--spaced">
              {awards.slice(0, 6).map((award, index) => {
                const label =
                  typeof award === "string" || typeof award === "number"
                    ? String(award)
                    : `${safeStr(pickFirstDefined(award?.name, award?.award, award?.title), "Award")}${
                        pickFirstDefined(award?.season, award?.year) ? ` · ${pickFirstDefined(award?.season, award?.year)}` : ""
                      }`;
                return (
                  <DossierChip key={index} tone="premium">
                    {label}
                  </DossierChip>
                );
              })}
            </div>
          ) : null}
        </DossierCard>

        <DossierCard eyebrow="Scouting read" title="Strengths & concerns">
          <div className="pdx-sc">
            <div className="pdx-sc__col">
              <span className="pdx-sc__label is-good">Strengths</span>
              {strengths.length ? (
                <ul>
                  {strengths.map((line, index) => (
                    <li key={index}>{line}</li>
                  ))}
                </ul>
              ) : (
                <DossierNote>No standout attributes or analytics clear the threshold yet.</DossierNote>
              )}
            </div>
            <div className="pdx-sc__col">
              <span className="pdx-sc__label is-warn">Concerns</span>
              {concerns.length ? (
                <ul>
                  {concerns.map((line, index) => (
                    <li key={index}>{humanizeDossierText(line)}</li>
                  ))}
                </ul>
              ) : (
                <DossierNote>No flagged risks from ratings, analytics, or contract data.</DossierNote>
              )}
            </div>
          </div>
        </DossierCard>
      </div>

      <DossierCard
        eyebrow="Attributes"
        title={chapterRows.length ? `${chapterRows.length} core ratings` : "No ratings loaded"}
      >
        {chapterRows.length ? (
          <div className="pdx-attributes">
            <ChapterAttributeProfile player={player} />
          </div>
        ) : (
          <DossierNote>Chapter ratings are not available for this player.</DossierNote>
        )}
      </DossierCard>
    </section>
  );
}

/* ─── Performance ────────────────────────────────────────────────────── */

function buildSeasonLabelFromFranchiseState(franchiseState) {
  const y = safeNumOrNull(pickFirstDefined(franchiseState?.season_year, franchiseState?.seasonYear));
  if (!y) return "";
  return `${y}-${String(y + 1).slice(-2)}`;
}

function buildCurrentSeasonCareerRow(player, stats, { isGoalie, seasonLabel }) {
  const gp = safeNum(stats.gp, 0);
  if (gp <= 0) return null;

  const row = {
    season: seasonLabel || safeStr(pickFirstDefined(stats.season, stats.seasonLabel), "Current"),
    team: safeStr(
      pickFirstDefined(
        stats._current_team,
        stats.team_name,
        stats.team,
        player?.affiliate_team_name,
        player?.teamName,
        player?.team_name
      ),
      "—"
    ),
    league: safeStr(pickFirstDefined(stats.league, stats.league_code, player?.league), "NHL"),
    gp,
    is_current_season: true,
  };

  if (isGoalie) {
    row.wins = pickFirstDefined(stats.wins, stats.w);
    row.losses = pickFirstDefined(stats.losses, stats.l);
    row.otl = stats.otl;
    row.sv_pct = pickFirstDefined(stats.svPct, stats.sv_pct);
    row.gaa = stats.gaa;
    row.shutouts = stats.shutouts;
  } else {
    row.g = stats.g;
    row.a = stats.a;
    row.pts = stats.pts;
    row.plus_minus = pickFirstDefined(stats.plusMinus, stats.plus_minus);
    row.pim = stats.pim;
    row.war = stats.war;
  }

  return row;
}

// The club he plays for NOW. season_stats.team_name is stamped when the line opens
// and is not rewritten on a trade/signing, so the dossier kept the old club.
function currentClubLabel(player, stats) {
  const lg = safeStr(pickFirstDefined(stats?.league, stats?.league_code), "NHL").toUpperCase();
  if (lg !== "NHL") return null;
  const abbr = pickFirstDefined(player?.team_abbr, player?.teamAbbr, player?.team_abbreviation);
  if (typeof abbr === "string" && abbr.trim() && abbr !== "—") return abbr.trim();
  const name = pickFirstDefined(player?.teamName, player?.team_name);
  if (typeof name === "string" && name.trim() && name !== "—" && !/free agent|draft|rights/i.test(name)) return name.trim();
  return null;
}

function mergeCareerSeasonsWithCurrent(player, rawStats, options) {
  const existing = Array.isArray(player?.career_seasons) ? player.career_seasons : EMPTY_ARRAY;
  const club = currentClubLabel(player, rawStats);
  const stats = club ? { ...rawStats, _current_team: club } : rawStats;
  const currentRow = buildCurrentSeasonCareerRow(player, stats, options);
  if (!currentRow) return existing;
  // Traded mid-season: one line per club this season, newest club last (as NHL.com shows it).
  const splits = stats && typeof stats.by_team === "object" ? Object.entries(stats.by_team) : [];
  const curTid = String(stats?.team_id || "");
  // by_team holds only the clubs he left; the current club is the season total minus those.
  const prior = splits.filter(([tid, sp]) => tid !== curTid && Number(sp?.gp || 0) > 0);
  if (prior.length) {
    const KEYS = ["gp", "g", "a", "pts", "w", "l", "otl", "ga", "shots_against", "saves", "toi_sec", "sog", "plus_minus", "pim"];
    const less = { ...stats };
    prior.forEach(([, sp]) => {
      KEYS.forEach((k) => {
        if (sp?.[k] != null) less[k] = Number(less[k] || 0) - Number(sp[k] || 0);
      });
    });
    if (less.pts == null || prior.some(([, sp]) => sp?.pts == null)) less.pts = Number(less.g || 0) + Number(less.a || 0);
    const splitRows = [
      ...prior.map(([tid, sp]) => {
        const row = buildCurrentSeasonCareerRow(player, { ...stats, ...sp, _current_team: null, pts: sp.pts ?? Number(sp.g || 0) + Number(sp.a || 0), team_name: sp.abbr || tid, team: sp.abbr || tid }, options);
        if (row) row.is_current_season = false;
        return row;
      }),
      Number(less.gp || 0) > 0 ? buildCurrentSeasonCareerRow(player, less, options) : null,
    ].filter(Boolean);
    const seasonKey = String(currentRow.season);
    const others = existing.filter((row) => String(pickFirstDefined(row?.season, row?.year) || "") !== seasonKey);
    return [...others, ...splitRows];
  }

  const dedupKey = `${currentRow.season}__${safeStr(currentRow.league, "NHL").toUpperCase()}`;
  const filtered = existing.filter((row) => {
    const key = `${safeStr(pickFirstDefined(row?.season, row?.year), "")}__${safeStr(
      pickFirstDefined(row?.league, "NHL"),
      "NHL"
    ).toUpperCase()}`;
    return key !== dedupKey;
  });
  return [...filtered, currentRow];
}

/** Game log + season splits + WJC from the stored box scores (Performance tab). */
function ProductionGameLogSection({ player, franchiseState }) {
  const playerId = String(player?.id || player?.player_id || "");
  const [log, setLog] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [openGameId, setOpenGameId] = useState("");
  const revision = franchiseState?.stats_revision;
  useEffect(() => {
    let live = true;
    setLog(null);
    setLoadError("");
    if (!playerId) return undefined;
    getPlayerGameLog(playerId)
      .then((data) => {
        if (!live) return;
        if (data?.error) {
          setLoadError("Game log unavailable for this save.");
          return;
        }
        setLog(data);
      })
      .catch((err) => {
        if (!live) return;
        const status = err?.response?.status;
        setLoadError(
          status === 404
            ? "Game log API missing — restart the backend after updating."
            : status === 400
              ? "Session expired — reload the franchise from the hub."
              : "Game log unavailable for this save."
        );
      });
    return () => {
      live = false;
    };
  }, [playerId, revision]);
  if (!playerId) return null;
  return (
    <DossierCard
      eyebrow="NHL game log"
      title={
        log?.season_label
          ? `Season ${log.season_label} · game by game`
          : log?.season
            ? `Season ${log.season} · game by game`
            : "Game by game"
      }
    >
      {loadError ? <DossierNote>{loadError}</DossierNote> : null}
      {!log && !loadError ? <DossierNote>Loading game log…</DossierNote> : null}
      {log ? <PlayerPerformanceLog log={log} onOpenGame={setOpenGameId} /> : null}
      {openGameId ? <BoxScoreModal gameId={openGameId} fetchBox={getBoxScore} onClose={() => setOpenGameId("")} /> : null}
    </DossierCard>
  );
}

function isAhlSeason(row) {
  return safeStr(row?.league_code || row?.league || row?.league_name, "").trim().toUpperCase() === "AHL";
}

function dossierAhlSeasons(player) {
  if (Array.isArray(player.ahl_seasons)) return player.ahl_seasons;
  const seasons = Array.isArray(player.career_seasons) ? player.career_seasons : EMPTY_ARRAY;
  return seasons.filter((row) =>
    isAhlSeason(row) && safeNum(row.gp || row.games_played, 0) > 0
  );
}

function ProductionPanel({ player, franchiseState }) {
  if (!player) {
    return <DossierEmpty title="No player selected" body="Select a player to view stats." />;
  }

  const stats = player.season_stats || EMPTY_OBJECT;
  const isGoalie = isGoaliePosition(player.position);
  const ahlSeasons = dossierAhlSeasons(player);
  const gp = safeNum(stats.gp, 0);
  const hasSeasonGames = gp > 0 && !isAhlSeason(stats);
  const seasonLabel = buildSeasonLabelFromFranchiseState(franchiseState);
  const minor = player.minor_season && !isAhlSeason(player.minor_season) && safeNum(player.minor_season.gp, 0) > 0
    ? player.minor_season
    : null;
  const lastSeason = lastCareerSeasonSummary(player);

  return (
    <section className="pdx-stack">
      <CareerSeasonsTable seasons={ahlSeasons} isGoalie={isGoalie} ahlStats />

      {hasSeasonGames && !isGoalie ? (
        <DossierCard
          eyebrow={`Current season${seasonLabel ? ` · ${seasonLabel}` : ""}`}
          title={`${gp} GP · ${displayStatValue(stats.pts)} PTS`}
          aside={stats.leagueRank != null ? <DossierChip tone="good">League #{stats.leagueRank}</DossierChip> : null}
        >
          <DossierTiles dense>
            <DossierTile label="P/GP" value={stats.ppg ? Number(stats.ppg).toFixed(2) : "0.00"} />
            <DossierTile label="TOI/GP" value={stats.toi ? formatDossierClock(stats.toi) : "—"} />
            <DossierTile label="WAR" value={stats.war != null ? Number(stats.war).toFixed(2) : "—"} />
            <DossierTile label="CF%" value={formatDossierPct(stats.cfPct)} />
            <DossierTile label="xGF%" value={formatDossierPct(stats.xgfPct)} />
            <DossierTile
              label="+/-"
              value={stats.plusMinus != null ? formatSignedNumber(stats.plusMinus, 0) : "—"}
              tone={stats.plusMinus > 0 ? "good" : stats.plusMinus < 0 ? "warn" : "neutral"}
            />
          </DossierTiles>
        </DossierCard>
      ) : null}

      {minor ? (
        <DossierCard
          eyebrow="Development league"
          title={`${safeStr(minor.league, "Junior")}${minor.team || minor.team_name ? ` · ${minor.team || minor.team_name}` : ""}`}
        >
          {isGoalie ? (
            <DossierTiles dense>
              <DossierTile label="GP" value={displayStatValue(minor.gp)} />
              <DossierTile label="W" value={displayStatValue(minor.w)} />
              <DossierTile label="L" value={displayStatValue(minor.l)} />
              <DossierTile
                label="SV%"
                value={
                  safeNum(minor.sv_pct, 0)
                    ? formatDecimal(safeNum(minor.sv_pct, 0) > 1 ? safeNum(minor.sv_pct, 0) / 100 : minor.sv_pct, 3)
                    : "—"
                }
              />
              {minor.gaa != null ? <DossierTile label="GAA" value={Number(minor.gaa).toFixed(2)} /> : null}
            </DossierTiles>
          ) : (
            <DossierTiles dense>
              <DossierTile label="GP" value={displayStatValue(minor.gp)} />
              <DossierTile label="G" value={displayStatValue(minor.g)} />
              <DossierTile label="A" value={displayStatValue(minor.a)} />
              <DossierTile label="PTS" value={displayStatValue(minor.pts)} />
              <DossierTile
                label="P/GP"
                value={safeNum(minor.gp, 0) ? (safeNum(minor.pts, 0) / safeNum(minor.gp, 1)).toFixed(2) : "—"}
              />
              {minor.pim != null ? <DossierTile label="PIM" value={displayStatValue(minor.pim)} /> : null}
              {minor.plus_minus != null ? (
                <DossierTile label="+/-" value={formatSignedNumber(minor.plus_minus, 0)} />
              ) : null}
            </DossierTiles>
          )}
        </DossierCard>
      ) : null}

      <ProductionGameLogSection player={player} franchiseState={franchiseState} />

      {!hasSeasonGames && !minor && !ahlSeasons.length ? (
        <DossierCard eyebrow="Current season" title="No games played yet">
          <DossierNote>
            {lastSeason
              ? `Most recent season on file — ${lastSeason}. Full season-by-season history lives in the Career tab.`
              : "Lines fill in as the schedule simulates. Season-by-season history lives in the Career tab."}
          </DossierNote>
        </DossierCard>
      ) : null}
    </section>
  );
}

/* ─── Contract ───────────────────────────────────────────────────────── */

function ContractPanel({ player, franchiseState, canManage }) {
  const [plotOpen, setPlotOpen] = useState(false);
  if (!player) {
    return <DossierEmpty title="No contract selected" body="Select a player to view contract details." />;
  }

  const contract = player.contract || EMPTY_OBJECT;
  // The cap-dump plot: tucked away as a faint icon on your own signed deals.
  const plotPid = String(player.player_id || player.id || "");
  const plotCap = safeNum(pickFirstDefined(contract.capHit, contract.aav, player.cap_hit_m, player.aav_m), 0);
  const canPlot =
    Boolean(plotPid) &&
    canManage !== false &&
    contract.isSigned !== false &&
    plotCap >= 0.9 &&
    isDossierPlayerOnUserTeam(player, franchiseState);
  const valueTone =
    contract.capHit >= 8 && getUniversalOverall(player) < 86
      ? "bad"
      : contract.capHit <= 3 && getUniversalOverall(player) >= 78
        ? "good"
        : "neutral";

  const rightsType = safeStr(pickFirstDefined(player.rights_type, player.rightsType), "");
  const rightsExpiryYear = pickFirstDefined(player.rights_expiry_year, player.rightsExpiryYear);
  const orgStatus = safeStr(pickFirstDefined(player.organizational_status, player.organizationalStatus), "");
  const signedStatus = safeStr(pickFirstDefined(player.signed_status, player.signedStatus), "");
  const rightsStatus = safeStr(pickFirstDefined(player.rights_status, player.rightsStatus), "");
  const elcEligible = pickFirstDefined(player.elc_eligible, player.elcEligible);
  const elcSlideEligible = pickFirstDefined(player.elc_slide_eligible, player.elcSlideEligible);
  const slideThreshold = pickFirstDefined(player.slide_games_threshold, player.slideGamesThreshold);
  const rosterLocation = safeStr(pickFirstDefined(player.roster_location, player.rosterLocation), "");
  const inMinors = Boolean(pickFirstDefined(player.in_minors, player.inMinors));
  const waiverStatus = safeStr(pickFirstDefined(player.waiver_status, player.waiverStatus), "");
  const waiverExempt = pickFirstDefined(player.waiver_exempt, player.waiverExempt);

  const contractRights = safeStr(contract.rightsStatus || contract.rights_status, "");
  const rightsHeadline = (() => {
    if (contract.isSigned && (rightsStatus || contractRights)) {
      let code = rightsStatus || contractRights;
      // UFA / RFA is decided by his age when the deal ends, not today: a 24-year-old
      // on a five-year deal is 29 at expiry and walks as a UFA.
      const yearsLeft = safeNum(pickFirstDefined(contract.yearsLeft, contract.years_left, contract.term), 0);
      const age = Number(player.age) > 0 ? Number(player.age) + Math.max(0, yearsLeft) : 0;
      const source = String(contract.rights_source || contract.rightsSource || player.rights_source || "").toLowerCase();
      const trustedUfa = source === "spotrac" || source === "capwages" || source === "user";
      if (String(code).toUpperCase() === "UFA" && age > 0 && age < 27 && !trustedUfa) code = "RFA";
      if (String(code).toUpperCase() === "RFA" && age >= 27) code = "UFA";
      if (/^[ur]fa$/i.test(code)) return `Expires as ${code.toUpperCase()}`;
      return humanizeDossierValue(code);
    }
    if (rightsStatus) {
      let code = rightsStatus;
      const age = Number(player.age);
      const source = String(player.rights_source || "").toLowerCase();
      const trustedUfa = source === "spotrac" || source === "capwages" || source === "user";
      if (String(code).toUpperCase() === "UFA" && age > 0 && age < 27 && !trustedUfa) code = "RFA";
      return humanizeDossierValue(code);
    }
    if (rightsType) return `${humanizeDossierValue(rightsType)} rights`;
    return contract.isSigned ? "Under contract" : "Unsigned";
  })();

  const hasRightsInfo = Boolean(
    rightsType ||
      rightsExpiryYear ||
      orgStatus ||
      signedStatus ||
      rightsStatus ||
      contractRights ||
      rosterLocation ||
      waiverStatus ||
      elcEligible != null ||
      elcSlideEligible != null ||
      waiverExempt != null
  );

  return (
    <section className="pdx-stack">
      <DossierCard eyebrow="Contract" title={formatContractStatus(contract)}>
        <div className="pdx-contract-hero">
          <div className="pdx-contract-hero__main">
            <span className="pdx-tile__label">Cap hit</span>
            <strong className={`pdx-contract-hero__value ${toneClass(valueTone)}`}>{capHitDisplay(player)}</strong>
            {canPlot ? (
              <button
                type="button"
                className="pdx-cap-plot-icon"
                title="Make the cap hit disappear…"
                aria-label="Make the cap hit disappear"
                onClick={() => setPlotOpen(true)}
              >
                <span aria-hidden="true">🕳️</span>
              </button>
            ) : null}
          </div>
          <div className="pdx-chip-row">
            {contract.isEntryLevel ? <DossierChip tone="good">Entry-level</DossierChip> : null}
            {contract.twoWay ? <DossierChip>Two-way</DossierChip> : null}
            {contract.clauseDisplay && contract.clauseDisplay !== "None" ? (
              <DossierChip tone={contract.clausePending ? "neutral" : "premium"}>
                {contract.clauseDisplay}
              </DossierChip>
            ) : contract.clause ? (
              <DossierChip tone="premium">{humanizeDossierValue(contract.clause)}</DossierChip>
            ) : null}
          </div>
        </div>
        <DossierTiles dense>
          <DossierTile label="AAV" value={contract.aav ? formatMoneyMillions(contract.aav) : "—"} />
          <DossierTile label="Salary" value={formatMoneyMillions(contract.salary)} />
          <DossierTile label="Term" value={contract.term ? `${contract.term} yr` : "—"} />
          <DossierTile label="Years left" value={contract.yearsRemaining ? `${contract.yearsRemaining}` : "—"} />
          <DossierTile label="Expiry" value={formatContractExpiry(contract)} />
          <DossierTile label="Type" value={humanizeDossierValue(contract.type)} />
          <DossierTile
            label={contract.clausePending ? "Clause kicks in" : "Clause"}
            value={
              contract.clauseDisplay && contract.clauseDisplay !== "None"
                ? contract.clauseDisplay
                : humanizeDossierValue(contract.clause, "None")
            }
          />
          {contract.startYear ? <DossierTile label="Start" value={contract.startYear} /> : null}
          {contract.signingBonusM ? <DossierTile label="Signing bonus" value={formatMoneyMillions(contract.signingBonusM)} /> : null}
          {contract.performanceBonusM ? (
            <DossierTile label="Perf. bonus" value={formatMoneyMillions(contract.performanceBonusM)} />
          ) : null}
          {contract.minorSalaryM ? <DossierTile label="Minor salary" value={formatMoneyMillions(contract.minorSalaryM)} /> : null}
        </DossierTiles>
      </DossierCard>

      {plotOpen ? (
        <CapPlotRoom playerId={plotPid} onClose={() => setPlotOpen(false)} onDone={() => {}} />
      ) : null}

      <div className="pdx-grid-2">
        {hasRightsInfo ? (
          <DossierCard eyebrow="Rights & roster status" title={rightsHeadline}>
            <DossierTiles dense>
              {rightsType ? <DossierTile label="Rights" value={humanizeDossierValue(rightsType)} /> : null}
              {rightsExpiryYear ? <DossierTile label="Rights expire" value={rightsExpiryYear} /> : null}
              {orgStatus ? <DossierTile label="Org status" value={humanizeDossierValue(orgStatus)} /> : null}
              {signedStatus ? <DossierTile label="Signed" value={humanizeDossierValue(signedStatus)} /> : null}
              {rightsStatus || contractRights ? (
                <DossierTile
                  label="Expiry status"
                  value={rightsHeadline.startsWith("Expires as ") ? rightsHeadline.slice(11) : humanizeDossierValue(rightsStatus || contractRights)}
                />
              ) : null}
              {rosterLocation || inMinors ? (
                <DossierTile label="Location" value={rosterLocation ? humanizeDossierLocation(rosterLocation) : "Minors"} />
              ) : null}
              {waiverStatus ? <DossierTile label="Waivers" value={humanizeDossierValue(waiverStatus)} /> : null}
              {waiverExempt != null && (player.age == null || player.age < 25 || waiverExempt) ? (
                <DossierTile label="Waiver exempt" value={waiverExempt ? "Yes" : "No"} tone={waiverExempt ? "good" : "warn"} />
              ) : null}
              {(player.age == null || player.age < 25 || contract.isEntryLevel || elcEligible) && elcEligible != null ? (
                <DossierTile label="ELC eligible" value={elcEligible ? "Yes" : "No"} />
              ) : null}
              {(player.age == null || player.age < 25 || contract.isEntryLevel || elcSlideEligible) && elcSlideEligible != null ? (
                <DossierTile label="Slide eligible" value={elcSlideEligible ? "Yes" : "No"} />
              ) : null}
              {slideThreshold != null && (player.age == null || player.age < 25 || contract.isEntryLevel) ? (
                <DossierTile label="Slide GP" value={`< ${slideThreshold}`} />
              ) : null}
            </DossierTiles>
          </DossierCard>
        ) : null}

        {contract.agent?.name ? (
          <DossierCard eyebrow="Representation" title={contract.agent.name}>
            <DossierTiles dense>
              <DossierTile label="Agency" value={contract.agent.agency || "—"} />
              <DossierTile
                label="Style"
                value={contract.agent.style_label || humanizeDossierValue(contract.agent.style)}
              />
            </DossierTiles>
          </DossierCard>
        ) : null}
      </div>
    </section>
  );
}

/* ─── Development ────────────────────────────────────────────────────── */

function DevelopmentTimelineChart({ points }) {
  const width = 560;
  const height = 168;
  const padding = 28;

  const ovrs = points.map((p) => p.ovr);
  const min = Math.min(...ovrs);
  const max = Math.max(...ovrs);
  const span = Math.max(1, max - min);
  const stepX = points.length > 1 ? (width - padding * 2) / (points.length - 1) : 0;

  const coords = points.map((point, index) => {
    const x = padding + index * stepX;
    const y = height - padding - ((point.ovr - min) / span) * (height - padding * 2);
    return { ...point, x, y };
  });

  const path = coords.map((c, index) => `${index === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(" ");

  return (
    <svg
      className="pdx-dev-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Overall rating development curve across tracked seasons"
    >
      <path d={path} className="pdx-dev-chart__line" fill="none" />
      {coords.map((c, index) => (
        <g key={index}>
          <circle cx={c.x} cy={c.y} r="3.5" className="pdx-dev-chart__dot" />
          <text x={c.x} y={c.y - 10} textAnchor="middle" className="pdx-dev-chart__value">
            {c.ovr}
          </text>
          <text x={c.x} y={height - 8} textAnchor="middle" className="pdx-dev-chart__label">
            {c.season}
          </text>
        </g>
      ))}
    </svg>
  );
}

function DevelopmentPanel({ player }) {
  if (!player) {
    return <DossierEmpty title="No development data" body="Select a player to view development." />;
  }

  const hasGrowth = player.growth != null && Number.isFinite(Number(player.growth));
  const seasonStartOvr = safeNumOrNull(player.season_start_ovr);
  const ovrChangeSeason = safeNumOrNull(player.ovr_change_season);
  const deltaTone = (n) => (n > 0 ? "good" : n < 0 ? "warn" : "neutral");

  const rawHistory = Array.isArray(player.development_history) ? player.development_history : EMPTY_ARRAY;
  const validSnapshots = rawHistory
    .map((entry, index) => {
      const ovr = safeNumOrNull(pickFirstDefined(entry?.ovr_after, entry?.ovr, entry?.ovr_before));
      if (ovr === null) return null;
      return {
        season: safeStr(pickFirstDefined(entry?.season, entry?.year), `Snapshot ${index + 1}`),
        ovr,
        delta: safeNumOrNull(entry?.delta),
      };
    })
    .filter(Boolean);

  const hasCurve = validSnapshots.length >= 2;
  const wjcProfile = {
    wjcStats: player.wjcStats || player.wjc_tournament?.wjc_stats || player.wjc_tournament,
  };
  const wjcBlock = resolveWjcDossierBlock(wjcProfile, String(player.position || "").toUpperCase() === "G");

  return (
    <section className="pdx-stack">
      <DossierCard eyebrow="Development" title="Current read">
        <DossierTiles>
          <DossierTile label="OVR now" value={displayOverallValue(player)} />
          {seasonStartOvr !== null ? <DossierTile label="Season start" value={seasonStartOvr} /> : null}
          {ovrChangeSeason !== null ? (
            <DossierTile
              label="OVR this season"
              value={formatSignedNumber(ovrChangeSeason, 0)}
              tone={deltaTone(ovrChangeSeason)}
              sub={player.ovr_change_reason || null}
            />
          ) : player.ovr_change_reason ? (
            <DossierTile label="Last overall change" value={player.ovr_change_reason} />
          ) : null}
          {hasGrowth ? (
            <DossierTile label="Growth" value={formatSignedNumber(player.growth)} tone={deltaTone(Number(player.growth))} />
          ) : null}
          <DossierTile
            label="Outlook"
            value={developmentOutlook(player) || player.stage || "—"}
          />
          <DossierTile label="Stage" value={player.stage || "—"} />
          <DossierTile label="Age" value={player.age || "—"} />
          <DossierTile label="Rating confidence" value={humanizeDossierValue(player.overallConfidence)} />
        </DossierTiles>
        <DevelopmentOutlook playerId={player.player_id || player.id} />
      </DossierCard>

      <DossierCard
        eyebrow="Development history"
        title={hasCurve ? `${validSnapshots.length} tracked seasons` : "Overall trend"}
      >
        {hasCurve ? (
          <>
            <DevelopmentTimelineChart points={validSnapshots} />
            <div className="pdx-dev-list">
              {validSnapshots.map((snap, index) => (
                <div key={index} className="pdx-dev-list__row">
                  <span>{snap.season}</span>
                  <strong>{snap.ovr}</strong>
                  <em className={snap.delta > 0 ? "is-up" : snap.delta < 0 ? "is-down" : "is-flat"}>
                    {snap.delta !== null ? formatSignedNumber(snap.delta, 0) : "—"}
                  </em>
                </div>
              ))}
            </div>
          </>
        ) : (
          <DossierNote>A development curve appears once at least two overall snapshots are recorded for this player.</DossierNote>
        )}
      </DossierCard>

      {player.minor_season && safeNum(player.minor_season.gp, 0) > 0 ? (
        <DossierCard
          eyebrow="Junior season"
          title={`${safeStr(player.minor_season.league, "Junior")}${player.minor_season.team || player.minor_season.team_name ? ` · ${player.minor_season.team || player.minor_season.team_name}` : ""}`}
        >
          <DossierTiles dense>
            <DossierTile label="GP" value={displayStatValue(player.minor_season.gp)} />
            {isGoaliePosition(player.position) ? (
              <>
                <DossierTile label="W" value={displayStatValue(player.minor_season.w)} />
                <DossierTile label="L" value={displayStatValue(player.minor_season.l)} />
                <DossierTile
                  label="SV%"
                  value={
                    safeNum(player.minor_season.sv_pct, 0)
                      ? formatDecimal(
                          safeNum(player.minor_season.sv_pct, 0) > 1
                            ? safeNum(player.minor_season.sv_pct, 0) / 100
                            : player.minor_season.sv_pct,
                          3,
                        )
                      : "—"
                  }
                />
              </>
            ) : (
              <>
                <DossierTile label="G" value={displayStatValue(player.minor_season.g)} />
                <DossierTile label="A" value={displayStatValue(player.minor_season.a)} />
                <DossierTile label="PTS" value={displayStatValue(player.minor_season.pts)} />
              </>
            )}
          </DossierTiles>
        </DossierCard>
      ) : null}

      {wjcBlock ? (
        <DossierCard eyebrow="International" title="World Juniors (U20)">
          <p className="pdx-lead">{wjcBlock.headline}</p>
          {wjcBlock.summary ? <DossierNote>{wjcBlock.summary}</DossierNote> : null}
          <DossierTiles dense>
            {wjcBlock.tiles.map((tile) => (
              <DossierTile key={`wjc-${tile.label}`} label={tile.label} value={tile.value} />
            ))}
          </DossierTiles>
          {wjcBlock.impactLines?.length ? (
            <ul className="pdx-bullets">
              {wjcBlock.impactLines.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          ) : null}
        </DossierCard>
      ) : null}

      {Array.isArray(player.wjc_history) && player.wjc_history.length > 1 ? (
        <DossierCard eyebrow="International" title="World Juniors history">
          <ul className="pdx-bullets">
            {player.wjc_history.map((h, index) => {
              const gp = safeNum(pickFirstDefined(h.gp, h.games), 0);
              const goals = safeNum(pickFirstDefined(h.goals, h.g), 0);
              const assists = safeNum(pickFirstDefined(h.assists, h.a), 0);
              const pts = safeNum(pickFirstDefined(h.points, h.pts), goals + assists);
              const conf = safeNumOrNull(h.confidence_delta);
              return (
                <li key={`${h.year || index}-${index}`}>
                  {`${h.year || "U20"} ${safeStr(h.team)} ${safeStr(h.result)} · ${gp} GP, ${goals}-${assists}-${pts}${
                    conf != null && conf !== 0 ? ` · confidence ${conf > 0 ? "+" : ""}${conf}` : ""
                  }`}
                </li>
              );
            })}
          </ul>
        </DossierCard>
      ) : null}

      {Array.isArray(player.international_resume) && player.international_resume.length ? (
        <DossierCard eyebrow="International" title="Tournaments">
          <ul className="pdx-bullets">
            {player.international_resume.map((entry, index) => {
              const kind = { wjc: "World Juniors", worlds: "Worlds", olympics: "Olympics", four_nations: "4 Nations" }[
                entry.kind
              ] || safeStr(entry.kind, "Tournament");
              const conf = safeNumOrNull(entry.confidence_delta);
              return (
                <li key={`${entry.kind}-${entry.year}-${index}`}>
                  {`${entry.year || ""} ${kind}${entry.result ? ` · ${entry.result}` : ""}${entry.team ? ` · ${entry.team}` : ""}${
                    entry.line ? ` · ${entry.line}` : ""
                  }${conf != null && conf !== 0 ? ` · confidence ${conf > 0 ? "+" : ""}${conf}` : ""}`}
                </li>
              );
            })}
          </ul>
        </DossierCard>
      ) : null}
    </section>
  );
}

/* ─── Moves ──────────────────────────────────────────────────────────── */

function UsagePanel({ player, onRefresh, canManage = true }) {
  const [moves, setMoves] = useState(EMPTY_ARRAY);
  const [meta, setMeta] = useState(EMPTY_OBJECT);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [note, setNote] = useState("");

  const playerId = String(player?.id || player?.player_id || player?.key || "");

  useEffect(() => {
    let cancelled = false;
    setError("");
    setNote("");
    setMoves(EMPTY_ARRAY);
    setMeta(EMPTY_OBJECT);
    if (!playerId || !canManage) return undefined;
    getRosterMoves(playerId)
      .then((data) => {
        if (cancelled) return;
        setMeta(data || EMPTY_OBJECT);
        setMoves(Array.isArray(data?.actions) ? data.actions : EMPTY_ARRAY);
        if (!data?.ok && data?.reason) setError(String(data.reason));
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message || "Could not load roster moves");
      });
    return () => {
      cancelled = true;
    };
  }, [playerId, canManage]);

  const [pendingMove, setPendingMove] = useState(null);
  useEffect(() => setPendingMove(null), [playerId]);

  // Entry-level contract: unsigned rights-held prospects can be signed right here.
  const [elcPreview, setElcPreview] = useState(null);
  const [elcBusy, setElcBusy] = useState(false);
  const [elcResult, setElcResult] = useState(null);
  useEffect(() => {
    let cancelled = false;
    setElcPreview(null);
    setElcResult(null);
    if (!playerId || !canManage) return undefined;
    previewElcOffer({ player_id: playerId, template_id: "standard_elc" })
      .then((res) => {
        if (!cancelled && res?.ok && res?.validation?.allowed) setElcPreview(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [playerId, canManage]);
  const signElc = async () => {
    setElcBusy(true);
    setElcResult(null);
    try {
      // AHL-eligible signees go straight to the farm club instead of sitting in Rights Held.
      const ahlOk = (elcPreview?.legal_terms?.assignment_options || EMPTY_ARRAY).some(
        (o) => o?.id === "assign_ahl" && o?.enabled !== false
      );
      const res = await submitElcOffer({
        player_id: playerId,
        template_id: "standard_elc",
        ...(ahlOk ? { assignment_plan: "assign_ahl" } : {}),
      });
      const d = res?.decision || {};
      const signed = Boolean(res?.signed || d.accepted);
      setElcResult({
        signed,
        text: signed
          ? `Signed to a ${elcPreview?.legal_terms?.recommended_term || 3}-year entry-level contract.`
          : `Declined${d.main_concern ? ` — ${d.main_concern}` : ""}. ${res?.reason || ""}`.trim(),
      });
      if (signed) {
        setElcPreview(null);
        const inAhl = res?.assignment?.organizational_status === "signed_ahl" && res?.assignment_ok !== false;
        if (typeof onRefresh === "function") onRefresh(inAhl ? { playerId, dest: "ahl" } : undefined);
      }
    } catch (err) {
      setElcResult({ signed: false, text: err?.response?.data?.detail || err?.message || "Signing failed" });
    } finally {
      setElcBusy(false);
    }
  };

  if (!player) {
    return <DossierEmpty title="No usage selected" body="Select a player to view role and deployment." />;
  }

  const moveDirection = (id) => (String(id || "").startsWith("call_up") ? "up" : "down");

  const runMove = async (action, extra = {}) => {
    setPendingMove(null);
    setBusy(action);
    setError("");
    setNote("");
    try {
      const result = await moveRosterPlayer({
        player_id: playerId,
        action,
        ...extra,
      });
      if (!result?.ok) {
        if (result?.requires_waivers && !extra.confirm_waivers) {
          const def = moves.find((m) => m.id === action) || { id: action, label: "Send down" };
          setPendingMove({ ...def, requires_waivers: true, waiverStep: true });
          return;
        }
        setError(result?.reason || "Move failed");
        return;
      }
      setNote(
        [
          result.waivers ? result.message || "Placed on waivers" : result.moved,
          result.slide_preserved === true ? "ELC slide preserved" : null,
          result.slide_preserved === false ? "Slide threshold already passed" : null,
          result.slide_note,
        ]
          .filter(Boolean)
          .join(" · ")
      );
      setMoves(Array.isArray(result.available_moves) ? result.available_moves : EMPTY_ARRAY);
      const dest = String(result.moved || "").split("_to_")[1] || "";
      if (typeof onRefresh === "function") onRefresh({ playerId, dest, state: result.state });
    } catch (err) {
      setError(err?.message || "Move failed");
    } finally {
      setBusy("");
    }
  };

  const nhlGp = safeNumOrNull(meta.nhl_gp);
  const toi = resolveDossierToi(player, nhlGp);
  const location = pickFirstDefined(meta.location, player.roster_location, player.rosterLocation);

  return (
    <section className="pdx-stack">
      <DossierCard eyebrow="Usage" title="Deployment read" aside={<DossierChip>{player.roleLabel || player.role}</DossierChip>}>
        <DossierTiles>
          <DossierTile label="Saved slot" value={player.deployment?.slot || "Not in the saved lineup"} />
          <DossierTile label="Career stage" value={player.stage || rosterJobLabel(player)} />
          <DossierTile label="Special teams" value={(player.deployment?.special || []).join(", ") || player.specialTeams} />
          <DossierTile label="Average TOI" value={formatDossierToi(toi)} />
          <DossierTile label="Status" value={player.status} tone={getHealthBand(player).tone} />
          <DossierTile label="League" value={humanizeDossierValue(player.league)} />
          <DossierTile label="Location" value={location ? humanizeDossierLocation(location) : humanizeDossierValue(player.league)} />
          {canManage ? <DossierTile label="NHL GP" value={nhlGp !== null ? nhlGp : "—"} /> : null}
          {canManage && meta.slide_games_threshold != null && (meta.slide_eligible || meta.elc_slide_eligible || meta.is_elc || player.contract?.isElc || pickFirstDefined(player.elc_slide_eligible, player.elcSlideEligible) === true) ? (
            <DossierTile
              label="Slide threshold"
              value={meta.slide_games_threshold != null ? `< ${meta.slide_games_threshold} GP` : "—"}
            />
          ) : null}
        </DossierTiles>
      </DossierCard>

      {canManage && (elcPreview || elcResult) ? (
        <DossierCard
          eyebrow="Entry-level contract"
          title={elcResult?.signed ? "Signed" : "Sign this prospect"}
          aside={
            elcPreview?.acceptance?.acceptance_pct != null ? (
              <DossierChip>{elcPreview.acceptance.acceptance_pct}% likely to accept</DossierChip>
            ) : null
          }
        >
          {elcPreview ? (
            <DossierNote>
              {elcPreview.legal_terms?.recommended_term || 3}-year ELC at {elcPreview.legal_terms?.aav_display || "$950,000"}
              {elcPreview.legal_terms?.term_reason ? ` · ${elcPreview.legal_terms.term_reason}` : ""}
              {elcPreview.legal_terms?.slide_eligible ? " · slides if he plays under 10 NHL games" : ""}
            </DossierNote>
          ) : null}
          {elcResult ? <p className={`pdx-note${elcResult.signed ? "" : " is-bad"}`}>{elcResult.text}</p> : null}
          {elcPreview ? (
            <div className="pdx-move-list">
              <button type="button" className="pdx-move-card is-up" disabled={elcBusy} onClick={signElc}>
                <span className="pdx-move-card__arrow" aria-hidden="true">✎</span>
                <span className="pdx-move-card__text">
                  <strong>{elcBusy ? "Offering…" : "Offer standard ELC"}</strong>
                  <small>Standard entry-level terms — build custom terms on the Prospect desk</small>
                </span>
              </button>
            </div>
          ) : null}
        </DossierCard>
      ) : null}

      {canManage ? (
        <DossierCard
          eyebrow="Roster moves"
          title="Call-ups & assignments"
          aside={(() => {
            const open = moves.filter((m) => m.enabled !== false).length;
            return <DossierChip>{open ? `${open} available` : moves.length ? "Locked" : "None"}</DossierChip>;
          })()}
        >
          {error ? <p className="pdx-note is-bad">{error}</p> : null}
          {note ? <DossierNote>{note}</DossierNote> : null}

          {pendingMove ? (
            <div className={`pdx-move-confirm is-${moveDirection(pendingMove.id)}`}>
              <p className="pdx-move-confirm__title">
                {moveDirection(pendingMove.id) === "up" ? "▲" : "▼"} {pendingMove.label}: {player.name || "Player"}?
              </p>
              <p className="pdx-move-confirm__body">
                {pendingMove.waiverStep || pendingMove.requires_waivers
                  ? "Waiver eligible. Sending him down puts him on waivers for 24 hours. Any club ahead of you in the standings can claim him, and if they do he is gone."
                  : moveDirection(pendingMove.id) === "up"
                    ? "He joins the NHL roster and drops into an open Edit Lines slot."
                    : "He leaves the NHL roster. Refill his Edit Lines slot before the next game."}
                {pendingMove.slide_note ? ` ${pendingMove.slide_note}` : ""}
              </p>
              <div className="pdx-move-confirm__actions">
                <button
                  type="button"
                  className="pdx-btn pdx-btn--primary"
                  disabled={Boolean(busy)}
                  onClick={() => runMove(pendingMove.id, pendingMove.waiverStep ? { confirm_waivers: true } : {})}
                >
                  {busy ? "Working…" : "Confirm"}
                </button>
                <button type="button" className="pdx-btn" onClick={() => setPendingMove(null)}>
                  Cancel
                </button>
              </div>
            </div>
          ) : null}

          {moves.length ? (
            <div className="pdx-move-list">
              {moves.map((action) => {
                const dir = moveDirection(action.id);
                return (
                  <button
                    key={action.id}
                    type="button"
                    className={`pdx-move-card is-${dir}`}
                    disabled={Boolean(busy) || action.enabled === false}
                    title={action.reason || action.slide_note || ""}
                    onClick={() => setPendingMove(action)}
                  >
                    <span className="pdx-move-card__arrow" aria-hidden="true">
                      {dir === "up" ? "▲" : "▼"}
                    </span>
                    <span className="pdx-move-card__text">
                      <strong>{busy === action.id ? "Working…" : action.label}</strong>
                      <small>
                        {action.enabled === false && action.reason
                          ? action.reason
                          : action.requires_waivers
                            ? "Waiver eligible — another club can claim him"
                            : dir === "up"
                              ? "Joins the NHL roster"
                              : "Waiver-exempt assignment"}
                      </small>
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <DossierNote>
              No call-up or send-down actions for this player right now. Unsigned juniors need an ELC first; NHL
              veterans may require waivers to go to the AHL.
            </DossierNote>
          )}
        </DossierCard>
      ) : (
        <DossierCard eyebrow="Roster moves" title="Not in your organization">
          <DossierNote>Call-ups and assignments are only available for players your organization controls.</DossierNote>
        </DossierCard>
      )}
    </section>
  );
}

/* ─── Career ─────────────────────────────────────────────────────────── */

function CareerTotalsCard({ totals, isGoalie }) {
  if (!totals || typeof totals !== "object") return null;

  const gp = pickFirstDefined(totals.gp, totals.games_played);
  if (isGoalie) {
    const wins = pickFirstDefined(totals.wins, totals.w);
    const losses = pickFirstDefined(totals.losses, totals.l);
    const svPct = pickFirstDefined(totals.sv_pct, totals.svPct);
    const gaa = totals.gaa;
    if (gp == null && wins == null && losses == null && svPct == null && gaa == null) return null;

    return (
      <DossierCard eyebrow="Career totals" title="NHL">
        <DossierTiles dense>
          <DossierTile label="GP" value={displayStatValue(gp)} />
          <DossierTile label="W" value={displayStatValue(wins)} />
          <DossierTile label="L" value={displayStatValue(losses)} />
          <DossierTile label="OTL" value={displayStatValue(pickFirstDefined(totals.otl))} />
          <DossierTile label="SV%" value={svPct != null ? formatSvPct(svPct) : "—"} />
          <DossierTile label="GAA" value={gaa != null ? Number(gaa).toFixed(2) : "—"} />
        </DossierTiles>
      </DossierCard>
    );
  }

  const goals = pickFirstDefined(totals.g, totals.goals);
  const assists = pickFirstDefined(totals.a, totals.assists);
  const pts = pickFirstDefined(totals.pts, totals.points);
  if (gp == null && goals == null && assists == null && pts == null) return null;

  return (
    <DossierCard eyebrow="Career totals" title="NHL">
      <DossierTiles dense>
        <DossierTile label="GP" value={displayStatValue(gp)} />
        <DossierTile label="G" value={displayStatValue(goals)} />
        <DossierTile label="A" value={displayStatValue(assists)} />
        <DossierTile label="PTS" value={displayStatValue(pts)} />
      </DossierTiles>
    </DossierCard>
  );
}

function CareerSeasonsTable({ seasons, isGoalie, ahlStats = false }) {
  if (!Array.isArray(seasons) || !seasons.length) return null;
  // Imported real seasons carry no WAR: one simulated season left a column of
  // dashes. Show it once at least two seasons (or the only season) have a value.
  const warSeasons = seasons.filter((row) => row?.war != null && row?.war !== "" && !Number.isNaN(Number(row.war))).length;
  const showWar = !ahlStats && !isGoalie && warSeasons >= Math.min(2, seasons.length) && warSeasons > 0;

  return (
    <DossierCard eyebrow={ahlStats ? undefined : "Career"} title={ahlStats ? "AHL stats" : "Season by season"}>
      <div className="pdx-table-scroll">
        <table className="pdx-table" aria-label={ahlStats ? "AHL stats" : "Season by season"}>
          <thead>
            <tr>
              <th scope="col">Season</th>
              <th scope="col" className="is-text">Team</th>
              <th scope="col">Lg</th>
              <th scope="col">GP</th>
              {isGoalie ? (
                <>
                  <th scope="col">W</th>
                  <th scope="col">L</th>
                  <th scope="col">OTL</th>
                  <th scope="col">SV%</th>
                  <th scope="col">GAA</th>
                  {ahlStats ? <th scope="col">SO</th> : null}
                </>
              ) : (
                <>
                  <th scope="col">G</th>
                  <th scope="col">A</th>
                  <th scope="col">PTS</th>
                  <th scope="col">+/-</th>
                  <th scope="col">PIM</th>
                  {ahlStats ? <th scope="col">SOG</th> : null}
                  {showWar ? <th scope="col">WAR</th> : null}
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {seasons.map((row, index) => (
              <tr key={index} className={row?.is_current_season ? "is-current" : undefined}>
                <td>{safeStr(pickFirstDefined(row?.season, row?.year), "—")}</td>
                <td className="is-text">{safeStr(pickFirstDefined(row?.team, row?.team_name, row?.teamName, row?.team_abbrev), "—")}</td>
                <td>
                  {isAhlSeason(row)
                    ? <DossierChip tone="info">AHL</DossierChip>
                    : humanizeDossierValue(pickFirstDefined(row?.league, row?.league_name))}
                </td>
                <td>{displayStatValue(pickFirstDefined(row?.gp, row?.games_played))}</td>
                {isGoalie ? (
                  <>
                    <td>{displayStatValue(pickFirstDefined(row?.wins, row?.w))}</td>
                    <td>{displayStatValue(pickFirstDefined(row?.losses, row?.l))}</td>
                    <td>{displayStatValue(pickFirstDefined(row?.otl, row?.ot_losses))}</td>
                    <td>
                      {pickFirstDefined(row?.sv_pct, row?.svPct) != null
                        ? formatDecimal(pickFirstDefined(row?.sv_pct, row?.svPct), 3)
                        : "—"}
                    </td>
                    <td>{row?.gaa != null ? Number(row.gaa).toFixed(2) : "—"}</td>
                    {ahlStats ? <td>{displayStatValue(row?.shutouts)}</td> : null}
                  </>
                ) : (
                  <>
                    <td>{displayStatValue(pickFirstDefined(row?.g, row?.goals))}</td>
                    <td>{displayStatValue(pickFirstDefined(row?.a, row?.assists))}</td>
                    <td>{displayStatValue(pickFirstDefined(row?.pts, row?.points))}</td>
                    <td>
                      {pickFirstDefined(row?.plus_minus, row?.plusMinus) != null
                        ? formatSignedNumber(pickFirstDefined(row?.plus_minus, row?.plusMinus), 0)
                        : "—"}
                    </td>
                    <td>{displayStatValue(pickFirstDefined(row?.pim))}</td>
                    {ahlStats ? <td>{displayStatValue(pickFirstDefined(row?.sog, row?.shots))}</td> : null}
                    {showWar ? <td>{row?.war != null ? Number(row.war).toFixed(2) : "—"}</td> : null}
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </DossierCard>
  );
}

function awardSeasonLabel(season) {
  const n = Number(season);
  if (Number.isFinite(n) && n > 1900 && String(season).length === 4) return `${n}-${String(n + 1).slice(-2)}`;
  return safeStr(season, "");
}

/**
 * Trophy case: awards won (or finished top-3 for) in this save, and the real NHL trophies
 * from the NHL API. Loads from /api/franchise/player/{id}/awards; until that answers it
 * shows whatever career_awards the player row already carries.
 */
function CareerAwardsCard({ awards, playerId, initialNhlAwards, initialNhlStatus }) {
  const prefetchedOk = initialNhlStatus === "ok";
  const [data, setData] = useState(
    prefetchedOk
      ? { nhl_awards: Array.isArray(initialNhlAwards) ? initialNhlAwards : [], nhl_status: "ok" }
      : null
  );
  const [status, setStatus] = useState(prefetchedOk ? "ok" : playerId ? "loading" : "idle");
  useEffect(() => {
    if (!playerId || prefetchedOk) return undefined;
    let alive = true;
    setStatus("loading");
    api
      .get(`/api/franchise/player/${encodeURIComponent(playerId)}/awards`, { timeout: 25000 })
      .then(({ data: d }) => {
        if (!alive) return;
        setData(d);
        setStatus("ok");
      })
      .catch((err) => {
        if (!alive) return;
        setStatus("error");
        setData({
          nhl_status: "unavailable",
          note:
            err?.response?.status === 404
              ? "Awards API missing — restart the backend after updating."
              : err?.response?.status === 400
                ? "Session expired — reload the franchise from the hub."
                : "The NHL API didn't answer; real trophies will load next time.",
        });
      });
    return () => {
      alive = false;
    };
  }, [playerId, prefetchedOk]);

  const fallback = (Array.isArray(awards) ? awards : []).map((a) =>
    typeof a === "object" && a
      ? { award_name: pickFirstDefined(a.award_name, a.name, a.award, a.title), season: pickFirstDefined(a.season, a.year), finish: a.finish || 1 }
      : { award_name: String(a), finish: 1 }
  );
  const saveAwards = data ? data.save_awards || [] : fallback;
  const nhlAwards = data ? data.nhl_awards || [] : [];
  const won = saveAwards.filter((a) => Number(a.finish || 1) === 1);
  const near = saveAwards.filter((a) => Number(a.finish || 1) > 1);

  return (
    <DossierCard eyebrow="Career" title={`Trophy case${data?.trophy_count ? ` · ${data.trophy_count}` : ""}`}>
      <div className="pdx-trophies">
        <div className="pdx-trophies__col">
          <span className="pdx-trophies__head">Won in this save</span>
          {won.length ? (
            <ul className="pdx-trophies__list">
              {won.map((a, i) => (
                <li key={`w${i}`}>
                  <strong>{safeStr(a.award_name, "Award")}</strong>
                  <span>{awardSeasonLabel(a.season)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <DossierNote>{status === "loading" ? "Checking the record…" : "No trophies in this save yet."}</DossierNote>
          )}
          {near.length ? (
            <>
              <span className="pdx-trophies__head">Finalist</span>
              <ul className="pdx-trophies__list pdx-trophies__list--near">
                {near.map((a, i) => (
                  <li key={`n${i}`}>
                    <strong>{safeStr(a.award_name, "Award")}</strong>
                    <span>{a.finish === 2 ? "2nd" : a.finish === 3 ? "3rd" : `${a.finish}th`} · {awardSeasonLabel(a.season)}</span>
                  </li>
                ))}
              </ul>
            </>
          ) : null}
        </div>
        <div className="pdx-trophies__col">
          <span className="pdx-trophies__head">Real NHL career</span>
          {nhlAwards.length ? (
            <ul className="pdx-trophies__list">
              {nhlAwards.map((a, i) => (
                <li key={`r${i}`}>
                  <strong>{safeStr(a.award_name, "Award")}</strong>
                  <span>{safeStr(a.season, "")}</span>
                </li>
              ))}
            </ul>
          ) : (
            <DossierNote>
              {status === "loading"
                ? "Asking the NHL…"
                : status === "error"
                  ? data?.note || "Couldn't reach the awards service."
                  : data?.nhl_status === "ok" || prefetchedOk
                    ? "No individual NHL trophies listed for this player (NHL record checked)."
                    : data?.note || "No NHL trophies on record."}
            </DossierNote>
          )}
        </div>
      </div>
    </DossierCard>
  );
}

function importedContractNote(player, summary) {
  const contract = normalizeContract(player);
  if (!contract.imported || !/^signed a \d+-year /i.test(String(summary || ""))) return "";
  const money = contract.aav ? formatMoneyMillions(contract.aav) : "";
  const signed = contract.signedYear ? ` · signed ${contract.signedYear}` : "";
  return `Contract on file (imported): ${contract.term || contract.yearsRemaining || "—"} yr${money ? ` · ${money}` : ""}${signed}`;
}

function CareerTransactionsCard({ transactions, player }) {
  const rows = Array.isArray(transactions) ? transactions : [];
  return (
    <DossierCard eyebrow="Career" title="Transactions">
      {rows.length ? (
        <ul className="pdx-feed">
          {rows.map((tx, index) => {
            const raw = tx?.description || tx?.summary || "";
            const importedNote = importedContractNote(player, raw);
            return (
            <li key={index}>
              <div className="pdx-feed__head">
                <strong>{importedNote ? "Contract on file" : humanizeDossierText(safeStr(pickFirstDefined(tx?.type, tx?.headline, tx?.title), "Transaction"))}</strong>
                {tx?.date || tx?.season ? <time>{tx.date || tx.season}</time> : null}
              </div>
              {importedNote || raw ? <p>{importedNote || humanizeDossierText(raw)}</p> : null}
            </li>
            );
          })}
        </ul>
      ) : (
        <DossierNote>No trades or signings recorded yet. They show up here as they happen.</DossierNote>
      )}
    </DossierCard>
  );
}

function CareerPanel({ player, franchiseState }) {
  if (!player) {
    return <DossierEmpty title="No career selected" body="Select a player to view career history." />;
  }

  const draft = resolveDossierDraft(player, franchiseState);
  const isGoalie = isGoaliePosition(player.position);
  const stats = player.season_stats || EMPTY_OBJECT;
  const seasonLabel = buildSeasonLabelFromFranchiseState(franchiseState);
  const careerSeasons = Array.isArray(player.career_seasons) ? player.career_seasons : EMPTY_ARRAY;
  const seasons = [
    ...mergeCareerSeasonsWithCurrent(
      { ...player, career_seasons: careerSeasons.filter((row) => !isAhlSeason(row)) },
      isAhlSeason(stats) ? EMPTY_OBJECT : stats,
      { isGoalie, seasonLabel }
    ),
    ...dossierAhlSeasons(player),
  ];
  const awards = Array.isArray(player.career_awards) ? player.career_awards : EMPTY_ARRAY;
  const transactions = Array.isArray(player.transactions) ? player.transactions : EMPTY_ARRAY;

  return (
    <section className="pdx-stack">
      <div className="pdx-grid-2">
        <DossierCard
          eyebrow="Draft record"
          title={draft.hasDraft ? (draft.year ? String(draft.year) : "Drafted") : draft.isUndrafted ? "Undrafted" : "No record"}
        >
          {draft.hasDraft ? (
            <DossierTiles dense>
              <DossierTile label="Year" value={draft.year || "—"} />
              <DossierTile label="Round" value={draft.round != null ? draft.round : "—"} />
              <DossierTile label="Overall" value={draft.overall != null ? `#${draft.overall}` : "—"} />
              <DossierTile label="Drafted by" value={draft.teamName || "—"} wide />
            </DossierTiles>
          ) : (
            <DossierNote>
              {draft.isUndrafted
                ? "Undrafted — entered the organization outside the entry draft."
                : "No NHL entry draft selection on file for this player."}
            </DossierNote>
          )}
        </DossierCard>
        <CareerTotalsCard totals={player.career_totals} isGoalie={isGoalie} />
      </div>

      {seasons.length ? (
        <CareerSeasonsTable seasons={seasons} isGoalie={isGoalie} />
      ) : (
        <DossierCard eyebrow="Career" title="Season by season">
          <DossierNote>No season history recorded yet. Rows appear as seasons are played in this universe.</DossierNote>
        </DossierCard>
      )}
      <div className="pdx-grid-2">
        <CareerAwardsCard
          awards={awards}
          playerId={player.player_id || player.id}
          initialNhlAwards={player.nhl_awards_from_api}
          initialNhlStatus={player.nhl_awards_status}
        />
        <CareerTransactionsCard transactions={transactions} player={player} />
      </div>
    </section>
  );
}

/* ─── Media ──────────────────────────────────────────────────────────── */

function rosterMediaHeatPhrase(heat) {
  const n = Number(heat);
  if (!Number.isFinite(n) || n <= 0) return null;
  if (n < 20) return "Quiet";
  if (n < 45) return "Building";
  if (n < 75) return "Hot";
  return "Boiling";
}

function rosterMediaCredPhrase(v) {
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0) return null;
  if (n < 30) return "Speculation";
  if (n < 50) return "Early chatter";
  if (n < 75) return "Credible";
  return "Strongly sourced";
}

function groupPlayerStoryArcs(events) {
  const byArc = new Map();
  (Array.isArray(events) ? events : []).forEach((ev, idx) => {
    const arcId = String(ev?.storyline_id || ev?.storylineId || ev?.id || `beat-${idx}`);
    if (!byArc.has(arcId)) byArc.set(arcId, []);
    byArc.get(arcId).push(ev);
  });
  return [...byArc.entries()].map(([arcId, beats]) => {
    const sorted = [...beats].sort((a, b) =>
      String(a?.calendar_iso || a?.date || a?.season || "").localeCompare(String(b?.calendar_iso || b?.date || b?.season || ""))
    );
    const latest = sorted[sorted.length - 1] || {};
    return {
      arcId,
      beats: sorted,
      headline: latest.headline || latest.title || "Career storyline",
      heat: Math.max(...sorted.map((b) => Number(b?.heat) || 0)),
      stage:
        String(latest?.arc_status || latest?.status || "active").toLowerCase() === "resolved"
          ? "Archived"
          : sorted.length > 2
            ? "Escalating"
            : "Developing",
    };
  });
}

function buildPlayerPublicImage(player, storylines) {
  const labels = [];
  const events = Array.isArray(storylines) ? storylines : EMPTY_ARRAY;
  const hasTrade = events.some((e) => /trade|rumor|market/i.test(`${e?.type || ""} ${e?.category || ""} ${e?.headline || ""}`));
  const hasInjury = events.some((e) => /injur/i.test(`${e?.type || ""} ${e?.category || ""}`));
  const hasConduct = events.some((e) => /legal|conduct/i.test(`${e?.type || ""} ${e?.category || ""}`));
  const hasPerformance = events.some((e) => /performance|underperform|breakout|streak/i.test(`${e?.type || ""} ${e?.category || ""}`));

  if (Number(player?.ovr) >= 88) labels.push("Franchise centerpiece");
  if (player?.captain || player?.isCaptain) labels.push("Captain");
  if (hasTrade) labels.push("Trade speculation magnet");
  if (hasInjury) labels.push("Injury narrative");
  if (hasConduct) labels.push("Off-ice scrutiny");
  if (hasPerformance) labels.push("Performance storyline");
  if (Number(player?.morale) <= 45) labels.push("Frustrated");
  else if (Number(player?.morale) >= 80) labels.push("Locker-room favourite");

  if (!labels.length) labels.push("Professional");
  return labels.slice(0, 5);
}

function dossierKey(...parts) {
  return parts
    .map((part) => String(part ?? "").toLowerCase().replace(/\s+/g, " ").trim())
    .join("|");
}

function readableDossierBody(text, headline) {
  const raw = safeStr(text, "").trim();
  if (!raw) return "";
  if (DOSSIER_DEBUG_BODY.test(raw)) return DOSSIER_DEBUG_FALLBACK;
  const clean = humanizeDossierText(raw);
  if (headline && clean.toLowerCase() === String(headline).toLowerCase().trim()) return "";
  return clean;
}

function readableDossierSource(source) {
  const s = safeStr(source, "").trim();
  if (!s) return "League wire";
  if (s.includes("_") || /storyline|universe|engine|\bv\d+\b/i.test(s) || (/^[A-Z0-9 ]+$/.test(s) && s.length > 5)) {
    return "Team insider";
  }
  return s;
}

function toDossierBeat(beat) {
  const title = humanizeDossierText(safeStr(beat?.headline || beat?.title || beat?.type, "Update"));
  const date = safeStr(beat?.calendar_iso || beat?.date || beat?.season, "");
  const body = readableDossierBody(beat?.summary || beat?.short_summary || beat?.effect_summary, title);
  return {
    key: dossierKey(title, date, body),
    title,
    date,
    body,
    credibility: rosterMediaCredPhrase(beat?.credibility),
  };
}

/** One deduplicated storyline list: backend arcs (or grouped events) plus uncovered wire items. */
function buildDossierStorylines(player, storylines, franchiseState) {
  const playerId = String(player.id || player.player_id || "");
  const universe = franchiseState?.narrative_universe || EMPTY_OBJECT;
  const events = Array.isArray(storylines) ? storylines : EMPTY_ARRAY;
  const backendArcs = Array.isArray(universe?.story_arcs)
    ? universe.story_arcs.filter((arc) => String(arc?.player_id || "") === playerId)
    : EMPTY_ARRAY;

  const rawArcs = backendArcs.length
    ? backendArcs.map((arc) => ({
        arcId: arc.arc_id,
        beats: Array.isArray(arc.beats) ? arc.beats : EMPTY_ARRAY,
        headline: arc.headline || "Career storyline",
        heat: Number(arc.heat) || 0,
        stage: humanizeDossierValue(arc.phase || arc.status || "Developing"),
      }))
    : groupPlayerStoryArcs(events);

  if (backendArcs.length) {
    const known = new Set();
    rawArcs.forEach((arc) => {
      known.add(dossierKey(arc.headline));
      arc.beats.forEach((beat) => known.add(dossierKey(beat?.headline || beat?.title)));
    });
    events.forEach((ev, index) => {
      const key = dossierKey(ev?.headline || ev?.title);
      if (!key || known.has(key)) return;
      known.add(key);
      rawArcs.push({
        arcId: `wire-${ev?.id || ev?.storyline_id || index}`,
        beats: [ev],
        headline: ev?.headline || ev?.title || "Storyline",
        heat: Number(ev?.heat) || 0,
        stage: "Developing",
      });
    });
  }

  const merged = new Map();
  rawArcs.forEach((arc) => {
    const headline = humanizeDossierText(safeStr(arc.headline, "Storyline"));
    const key = dossierKey(headline);
    const entry = merged.get(key) || { arcId: arc.arcId || key, headline, heat: 0, stage: arc.stage, beats: new Map() };
    entry.heat = Math.max(entry.heat, Number(arc.heat) || 0);
    (arc.beats || EMPTY_ARRAY).forEach((raw) => {
      const beat = toDossierBeat(raw);
      if (!entry.beats.has(beat.key)) entry.beats.set(beat.key, beat);
    });
    merged.set(key, entry);
  });

  return [...merged.values()]
    .map((arc) => {
      const beats = [...arc.beats.values()].sort((a, b) => String(b.date).localeCompare(String(a.date)));
      return { ...arc, beats, latestDate: beats[0]?.date || "" };
    })
    .sort((a, b) => b.heat - a.heat || String(b.latestDate).localeCompare(String(a.latestDate)));
}

function MediaPanel({ player, storylines, franchiseState }) {
  if (!player) {
    return <DossierEmpty title="No player selected" body="Select a player to view media coverage." />;
  }

  const playerId = String(player.id || player.player_id || "");
  const universe = franchiseState?.narrative_universe || EMPTY_OBJECT;
  const playerMem = universe?.player_narrative_memory?.[playerId] || null;
  const events = Array.isArray(storylines) ? storylines : EMPTY_ARRAY;
  const lastName = safeStr(player.name, "").toLowerCase().split(/\s+/).pop();
  const mentions = (blob) => Boolean(lastName) && String(blob || "").toLowerCase().includes(lastName);

  const arcs = buildDossierStorylines(player, events, franchiseState);
  const memTags = Array.isArray(playerMem?.reputation_tags) ? playerMem.reputation_tags : [];
  const publicImage = [...new Set((memTags.length ? memTags : buildPlayerPublicImage(player, events)).map((tag) => humanizeDossierValue(tag)))];
  const maxHeat = Math.max(
    events.reduce((m, s) => Math.max(m, Number(s?.heat) || 0), 0),
    Number(playerMem?.media_heat) || 0
  );
  const mediaPressure = rosterMediaHeatPhrase(maxHeat);

  const agentRel = universe?.agent_relationships?.[playerId] || null;
  const agents = Array.isArray(universe?.agents) ? universe.agents : EMPTY_ARRAY;
  const agentInfo = agentRel ? agents.find((a) => String(a?.id || "") === String(agentRel.agent_id || "")) || null : null;

  const knowledgeSeen = new Set();
  const privateKnowledge = (Array.isArray(universe?.knowledge_graph) ? universe.knowledge_graph : EMPTY_ARRAY)
    .filter(
      (node) =>
        String(node?.player_id || "") === playerId ||
        events.some((ev) => String(ev?.storyline_id || ev?.id || "") === String(node?.storyline_id || ""))
    )
    .filter((node) => {
      const key = dossierKey(node?.public_headline || node?.headline, node?.public_level);
      if (knowledgeSeen.has(key)) return false;
      knowledgeSeen.add(key);
      return true;
    })
    .slice(-3);
  const gmKnowsMore = events.some((ev) => ev?.gm_knows_more) || privateKnowledge.some((n) => n.gm_knows_more);

  // "What people are saying" — social posts, forum threads, then quoted wire copy
  // that isn't already shown in the storyline list. Deduped, max 4.
  const shownBodies = new Set();
  arcs.forEach((arc) => {
    shownBodies.add(dossierKey(arc.headline));
    arc.beats.forEach((beat) => {
      shownBodies.add(dossierKey(beat.title));
      if (beat.body) shownBodies.add(dossierKey(beat.body));
    });
  });
  const voices = [];
  const voiceSeen = new Set();
  const pushVoice = (voice) => {
    const text = readableDossierBody(voice.text);
    if (!text || text === DOSSIER_DEBUG_FALLBACK) return;
    const key = dossierKey(text);
    if (voiceSeen.has(key) || shownBodies.has(key)) return;
    voiceSeen.add(key);
    voices.push({ ...voice, text });
  };
  (Array.isArray(universe?.social_posts) ? universe.social_posts : EMPTY_ARRAY)
    .filter((post) => mentions(`${post?.related_headline || ""} ${post?.text || ""}`))
    .forEach((post) =>
      pushVoice({
        source: `${post.author_name || "Fan"}${post.verified ? " ✓" : ""}`,
        meta: post.author_type === "agent" ? "Agent" : post.handle || "Social",
        text: post.text,
      })
    );
  (Array.isArray(universe?.reddit_threads) ? universe.reddit_threads : EMPTY_ARRAY)
    .filter((thread) => String(thread?.player_id || "") === playerId || mentions(`${thread?.title || ""} ${thread?.body || ""}`))
    .forEach((thread) =>
      pushVoice({
        source: thread.subreddit || "IceHole",
        meta: `${Number(thread.upvotes || 0).toLocaleString()}↑`,
        text: thread.title,
      })
    );
  events.forEach((ev) =>
    pushVoice({
      source: readableDossierSource(ev?.source_label || ev?.source),
      meta: "",
      text: ev?.quote || ev?.summary || ev?.short_summary || ev?.effect_summary || "",
    })
  );
  const topVoices = voices.slice(0, 4);

  return (
    <section className="pdx-stack">
      <DossierCard
        eyebrow="Media universe"
        title="Public image"
        aside={mediaPressure ? <DossierChip tone={maxHeat >= 45 ? "warn" : "neutral"}>Media heat: {mediaPressure}</DossierChip> : null}
      >
        <div className="pdx-chip-row">
          {publicImage.map((tag) => (
            <DossierChip key={tag}>{tag}</DossierChip>
          ))}
        </div>
        {agentInfo ? (
          <p className="pdx-note pdx-note--spaced">
            Represented by <strong>{agentInfo.name}</strong>
            {agentInfo.agency ? ` (${agentInfo.agency})` : ""}
            {agentInfo.style ? ` · ${humanizeDossierValue(agentInfo.style)} style` : ""}
            {agentRel?.trust != null ? ` · client trust ${Math.round(Number(agentRel.trust) * 100)}%` : ""}
            {agentRel?.gm_trust != null ? ` · GM trust ${Math.round(Number(agentRel.gm_trust) * 100)}%` : ""}
          </p>
        ) : null}
        {gmKnowsMore || privateKnowledge.length ? (
          <div className="pdx-inside">
            <span className="pdx-tile__label">Inside information</span>
            {gmKnowsMore ? <p>You know more than the public wire — internal facts may not match headlines.</p> : null}
            {privateKnowledge.length ? (
              <ul>
                {privateKnowledge.map((node, index) => (
                  <li key={node.storyline_id || index}>
                    {humanizeDossierText(node.public_headline || node.headline || "Storyline")}
                    {node.public_level && String(node.public_level).toLowerCase() !== "unknown" ? (
                      <span> · public level: {humanizeDossierValue(node.public_level).toLowerCase()}</span>
                    ) : null}
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}
      </DossierCard>

      <DossierCard eyebrow="Coverage" title="Storylines" aside={arcs.length ? <DossierChip>{arcs.length}</DossierChip> : null}>
        {arcs.length ? (
          <ul className="pdx-feed">
            {arcs.map((arc) => (
              <li key={arc.arcId}>
                <div className="pdx-feed__head">
                  <strong>{arc.headline}</strong>
                  <div className="pdx-chip-row">
                    {rosterMediaHeatPhrase(arc.heat) ? (
                      <DossierChip tone={arc.heat >= 45 ? "warn" : "neutral"}>{rosterMediaHeatPhrase(arc.heat)}</DossierChip>
                    ) : null}
                    {arc.beats.length > 1 ? <DossierChip>{arc.stage}</DossierChip> : null}
                  </div>
                </div>
                {arc.beats
                  .slice(0, 3)
                  .filter((beat) => beat.date || beat.body || dossierKey(beat.title) !== dossierKey(arc.headline))
                  .map((beat) => (
                  <div key={beat.key} className="pdx-feed__beat">
                    {beat.date ? <time>{beat.date}</time> : null}
                    <p>
                      {beat.title && dossierKey(beat.title) !== dossierKey(arc.headline) ? <strong>{beat.title}. </strong> : null}
                      {beat.body}
                      {beat.credibility ? <em> · {beat.credibility}</em> : null}
                    </p>
                  </div>
                ))}
                {arc.beats.length > 3 ? <span className="pdx-feed__more">+{arc.beats.length - 3} earlier updates</span> : null}
              </li>
            ))}
          </ul>
        ) : (
          <DossierNote>
            {maxHeat >= 45
              ? "Plenty of chatter around him, but nothing has turned into a storyline yet."
              : "No storylines yet. Coverage builds as the league reacts to performance, trades, injuries and off-ice events."}
          </DossierNote>
        )}
      </DossierCard>

      {topVoices.length ? (
        <DossierCard eyebrow="Reaction" title="What people are saying">
          <div className="pdx-quotes">
            {topVoices.map((voice, index) => (
              <blockquote key={index}>
                <p>{voice.text}</p>
                <footer>
                  <strong>{voice.source}</strong>
                  {voice.meta ? <span> · {voice.meta}</span> : null}
                </footer>
              </blockquote>
            ))}
          </div>
        </DossierCard>
      ) : null}
    </section>
  );
}

/* ─── Character & Life ───────────────────────────────────────────────── */

function PlayerCharacterLifePanel({ player, franchiseState, onCallMeeting, canManage = true }) {
  if (!player) {
    return <DossierEmpty title="No player selected" body="Choose a player from the roster board." />;
  }

  const pid = String(player.id || player.player_id || player.key || "");
  const universe = franchiseState?.narrative_universe || EMPTY_OBJECT;
  const meetings = universe?.player_meetings || EMPTY_OBJECT;
  const rosterRow = (meetings.roster || EMPTY_ARRAY).find((r) => String(r?.player_id || "") === pid) || null;
  const universePlayer =
    universe?.players?.find?.((row) => String(row?.player_id || "") === pid) || rosterRow || null;
  const nicheOpposites = {
    peacemaker: ["agitator", "volatile_competitor"],
    agitator: ["peacemaker", "quiet_professional"],
    volatile_competitor: ["peacemaker", "quiet_professional"],
    quiet_professional: ["agitator", "volatile_competitor"],
  };
  const nicheBadges = (Array.isArray(universePlayer?.niche_abilities) ? universePlayer.niche_abilities : []).filter(
    (badge, index, list) => {
      const id = String(badge?.id || "");
      const earlier = new Set(list.slice(0, index).map((row) => String(row?.id || "")));
      return !(nicheOpposites[id] || []).some((other) => earlier.has(other));
    }
  );
  const dossier =
    universe?.human_dossiers?.[pid] ||
    universe?.players?.find?.((row) => String(row?.player_id || "") === pid)?.human_dossier ||
    null;
  const canMeet = canManage && typeof onCallMeeting === "function";
  const meetingButton = canMeet ? (
    <button type="button" className="pdx-btn pdx-btn--primary" onClick={() => onCallMeeting(pid)}>
      Call meeting
    </button>
  ) : null;

  const charBlock = dossier?.character || EMPTY_OBJECT;
  const stateBlock = dossier?.current_state || EMPTY_OBJECT;
  const lifeBlock = dossier?.life || EMPTY_OBJECT;
  const mw = dossier?.mental_wellbeing || EMPTY_OBJECT;
  const drivers = (Array.isArray(dossier?.pressure_drivers) ? dossier.pressure_drivers : EMPTY_ARRAY)
    .map((driver) => safeStr(typeof driver === "string" ? driver : driver?.label, "").trim())
    .filter(Boolean)
    .filter((label, index, list) => list.indexOf(label) === index);
  const pressureTier = safeNum(stateBlock.pressure_tier, 0);
  const pressureTone = pressureTier >= 3 ? "bad" : pressureTier >= 2 ? "warn" : pressureTier >= 1 ? "neutral" : "good";
  const moraleValue = safeNumOrNull(player.morale);
  const moraleBand = dossierMoraleBand(moraleValue);
  const pressureSentence = drivers.length
    ? `Main pressure: ${drivers[0].toLowerCase()}${drivers.length > 1 ? `. Also weighing on him: ${drivers.slice(1).map((d) => d.toLowerCase()).join(", ")}.` : "."}`
    : "No significant pressure sources on file.";
  const lifeTiles = [
    ["City attachment", lifeBlock.city_attachment_tier],
    ["Home stability", lifeBlock.home_stability_tier],
    ["Relocation strain", lifeBlock.relocation_tier],
  ].filter(([, value]) => value && value !== "Limited information");

  return (
    <section className="pdx-stack">
      <div className="pdx-grid-2">
        <DossierCard
          eyebrow="Mood"
          title={moraleBand ? `${moraleBand.label} morale` : "Current state"}
          aside={!rosterRow?.relationship ? meetingButton : null}
        >
          <DossierMeter label="Morale" value={moraleValue} band={moraleBand} />
          {dossier ? (
            <>
              <DossierTiles dense>
                <DossierTile label="Confidence" value={stateBlock.confidence_tier || "—"} />
                <DossierTile label="Role satisfaction" value={stateBlock.role_satisfaction_tier || "—"} />
                <DossierTile
                  label="Pressure"
                  value={<DossierChip tone={pressureTone}>{stateBlock.pressure_label || "Settled"}</DossierChip>}
                />
              </DossierTiles>
              <p className="pdx-lead">{pressureSentence}</p>
            </>
          ) : (
            <DossierNote>
              Off-ice profile has not synced for this player yet. Advance the calendar to populate confidence, pressure,
              and life context.
            </DossierNote>
          )}
        </DossierCard>

        {rosterRow?.relationship ? (
          <DossierCard eyebrow="GM relationship" title={rosterRow.relationship.label || "—"} aside={meetingButton}>
            <DossierNote>{rosterRow.relationship.detail || "No major friction on file."}</DossierNote>
          </DossierCard>
        ) : dossier ? (
          <DossierCard eyebrow="Life" title={lifeBlock.summary || "Limited information"}>
            {lifeTiles.length ? (
              <DossierTiles dense>
                {lifeTiles.map(([label, value]) => (
                  <DossierTile key={label} label={label} value={value} />
                ))}
              </DossierTiles>
            ) : (
              <DossierNote>Limited information on his life away from the rink.</DossierNote>
            )}
          </DossierCard>
        ) : null}
      </div>

      {dossier ? (
        <DossierCard eyebrow="Character" title={charBlock.headline || "—"}>
          {charBlock.summary_line ? <p className="pdx-lead">{humanizeDossierText(charBlock.summary_line)}</p> : null}
          {nicheBadges.length ? (
            <div className="pdx-chip-row pdx-chip-row--spaced">
              {nicheBadges.map((n) => (
                <DossierChip key={String(n.id || n.label)} tone="premium">
                  {humanizeDossierValue(n.label || n.id)}
                </DossierChip>
              ))}
            </div>
          ) : null}
          {(charBlock.traits || EMPTY_ARRAY).length ? (
            <DossierTiles dense>
              {(charBlock.traits || EMPTY_ARRAY).map((trait) => (
                <DossierTile key={trait.label} label={trait.label} value={trait.tier || "—"} />
              ))}
            </DossierTiles>
          ) : null}
        </DossierCard>
      ) : null}

      {dossier && rosterRow?.relationship ? (
        <DossierCard eyebrow="Life" title={lifeBlock.summary || "Limited information"}>
          {lifeTiles.length ? (
            <DossierTiles dense>
              {lifeTiles.map(([label, value]) => (
                <DossierTile key={label} label={label} value={value} />
              ))}
            </DossierTiles>
          ) : (
            <DossierNote>Limited information on his life away from the rink.</DossierNote>
          )}
        </DossierCard>
      ) : null}

      {mw?.state ? (
        <DossierCard eyebrow="Wellbeing" title={mw.tier || "—"}>
          <DossierNote>Private team information — not a character judgment.</DossierNote>
        </DossierCard>
      ) : null}
    </section>
  );
}

/* ─── Modal shell ────────────────────────────────────────────────────── */

const SCOUTING_TABS = [
  { value: "overview", label: "Scouting" },
  { value: "performance", label: "Stats" },
  { value: "character", label: "Character & Life" },
  { value: "career", label: "Career" },
];

function ScoutingOnlyPanel({ player }) {
  const rank = player?.draft_rank;
  return (
    <section className="pdx-stack">
      <DossierCard eyebrow="Pre-draft" title={rank ? `#${rank} on the draft board` : "Unranked on the draft board"}>
        <DossierTiles dense>
          <DossierTile label="Draft rank" value={rank ? `#${rank}` : "—"} />
          <DossierTile label="Projection" value={player?.draft_projection || "—"} />
          <DossierTile label="Scout grade" value={player?.scout_grade || "—"} />
          <DossierTile label="Board tier" value={player?.draft_board_tier || "—"} wide />
          <DossierTile label="League" value={player?.league || player?.level_league_code || "—"} />
          <DossierTile label="Club" value={player?.level_club || player?.team || "—"} wide />
        </DossierTiles>
        <DossierNote>
          He hasn't been drafted, so his true overall, potential and attributes stay hidden. Scout him on the Draft Class screen
          to narrow the read before the draft.
        </DossierNote>
      </DossierCard>
    </section>
  );
}

function DetailTabs({ activeTab, setActiveTab, tabs = PANEL_TABS }) {
  return (
    <nav className="pdx-tabs" role="tablist" aria-label="Player detail tabs">
      {tabs.map((tab) => (
        <button
          key={tab.value}
          type="button"
          role="tab"
          aria-selected={activeTab === tab.value}
          className={activeTab === tab.value ? "is-active" : ""}
          onClick={() => setActiveTab(tab.value)}
        >
          {tab.label}
        </button>
      ))}
    </nav>
  );
}

function DetailPanelRouter({ activeTab, player, storylines, franchiseState, onRefresh, onCallMeeting, canManage }) {
  if (player?.scouting_only && !["performance", "character", "career"].includes(activeTab)) return <ScoutingOnlyPanel player={player} />;
  if (activeTab === "overview") return <PlayerOverviewPanel player={player} franchiseState={franchiseState} />;
  if (activeTab === "character") {
    return (
      <PlayerCharacterLifePanel
        player={player}
        franchiseState={franchiseState}
        onCallMeeting={onCallMeeting}
        canManage={canManage}
      />
    );
  }
  if (activeTab === "performance") return <ProductionPanel player={player} franchiseState={franchiseState} />;
  if (activeTab === "development") return <DevelopmentPanel player={player} />;
  if (activeTab === "contract") return <ContractPanel player={player} franchiseState={franchiseState} canManage={canManage} />;
  if (activeTab === "media") return <MediaPanel player={player} storylines={storylines} franchiseState={franchiseState} />;
  if (activeTab === "career") return <CareerPanel player={player} franchiseState={franchiseState} />;
  if (activeTab === "moves") return <UsagePanel player={player} onRefresh={onRefresh} canManage={canManage} />;

  return <PlayerOverviewPanel player={player} franchiseState={franchiseState} />;
}

function DossierRatingBadge({ label, value, sub, subTone, tone }) {
  return (
    <div className={`pdx-rating ${tone || ""}`.trim()}>
      <span className="pdx-rating__label">{label}</span>
      <strong className="pdx-rating__value">{value}</strong>
      {sub ? <span className={`pdx-rating__sub ${subTone || ""}`.trim()}>{sub}</span> : null}
    </div>
  );
}

// Opens the Player Dossier for ANY player id (NHL, AHL/ECHL, junior, prospect, FA).
// `seed` (a row already on screen) renders instantly; the backend row replaces it.
export function AnyPlayerDossier({ playerId, seed = null, franchiseState, onClose }) {
  const [row, setRow] = useState(seed);
  const [tab, setTab] = useState("overview");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let alive = true;
    setFailed(false);
    if (!playerId) return undefined;
    getPlayerDossierRow(playerId)
      .then((res) => {
        if (!alive) return;
        if (res?.found && res.player) setRow(res.player);
        else if (!seed) setFailed(true);
      })
      .catch(() => alive && !seed && setFailed(true));
    return () => {
      alive = false;
    };
  }, [playerId]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!row) {
    return (
      <div className="any-dossier-loading" role="dialog" onClick={onClose}>
        <div className="any-dossier-loading-card">{failed ? "Player not found in this save." : "Opening dossier…"}</div>
      </div>
    );
  }
  const norm = normalizeRosterBrowserPlayer(row, franchiseState, 0);
  return (
    <PlayerProfileModal
      player={norm}
      players={[norm]}
      playerIndex={0}
      onSelectPlayer={() => {}}
      activeTab={tab}
      setActiveTab={setTab}
      storylines={[]}
      franchiseState={franchiseState}
      onClose={onClose}
    />
  );
}

const UPS_LEVEL_CLASS = { NHL: "nhl", AHL: "ahl", ECHL: "echl", PROSPECT: "prospect", JUNIOR: "junior", FA: "fa", "FA-EU": "fa" };

// League-wide search: NHL, AHL/ECHL, prospect pools, junior leagues, free agents.
export function UniversalPlayerSearch({ franchiseState, placeholder = "Find any player in the league…" }) {
  const [q, setQ] = useState("");
  const [res, setRes] = useState({ loading: false, rows: [], count: 0 });
  const [open, setOpen] = useState(false);
  const [pick, setPick] = useState(null);
  useEffect(() => {
    const needle = q.trim();
    if (needle.length < 2) {
      setRes({ loading: false, rows: [], count: 0 });
      return undefined;
    }
    let alive = true;
    setRes((r) => ({ ...r, loading: true }));
    const timer = setTimeout(() => {
      searchAllPlayers(needle, 30)
        .then((d) => alive && setRes({ loading: false, rows: Array.isArray(d?.results) ? d.results : [], count: d?.count || 0 }))
        .catch(() => alive && setRes({ loading: false, rows: [], count: 0 }));
    }, 220);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [q]);
  return (
    <div className="ups">
      <input
        type="search"
        className="ups-input"
        value={q}
        placeholder={placeholder}
        aria-label="Search every player in the league"
        onChange={(e) => {
          setQ(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setOpen(false);
          if (e.key === "Enter" && res.rows[0]) {
            setPick(res.rows[0]);
            setOpen(false);
          }
        }}
      />
      {open && q.trim().length >= 2 ? (
        <div className="ups-drop" onMouseDown={(e) => e.preventDefault()}>
          {res.loading && !res.rows.length ? <div className="ups-empty">Searching…</div> : null}
          {!res.loading && !res.rows.length ? <div className="ups-empty">No player matches “{q.trim()}”.</div> : null}
          {res.rows.map((r) => (
            <button
              type="button"
              key={`${r.player_id}-${r.level}`}
              className="ups-row"
              onClick={() => {
                setPick(r);
                setOpen(false);
              }}
            >
              <span className={`ups-tag is-${UPS_LEVEL_CLASS[r.level] || "junior"}`}>{r.level === "JUNIOR" ? r.league || "JR" : r.level === "PROSPECT" ? "RIGHTS" : r.level}</span>
              <b className="ups-name">{r.name}</b>
              <span className="ups-meta">{r.position} · {r.age || "—"}</span>
              <span className="ups-club">{r.club}{r.org_abbr && r.org_abbr !== r.club ? ` · ${r.org_abbr}` : ""}</span>
              <span className="ups-ovr">{Math.round(Number(r.ovr || 0)) || "—"}</span>
            </button>
          ))}
          {res.count > res.rows.length ? <div className="ups-empty">{res.count - res.rows.length} more — keep typing to narrow.</div> : null}
        </div>
      ) : null}
      {pick ? (
        <AnyPlayerDossier playerId={pick.player_id} franchiseState={franchiseState} onClose={() => setPick(null)} />
      ) : null}
    </div>
  );
}

export function PlayerProfileModal({
  player,
  players,
  playerIndex,
  onSelectPlayer,
  activeTab,
  setActiveTab,
  storylines,
  onClose,
  franchiseState,
  onRefresh,
  onCallMeeting,
}) {
  const scrollRef = React.useRef(null);
  const tabsAnchorRef = React.useRef(null);
  const [localTab, setLocalTab] = useState("overview");
  const isControlled = typeof setActiveTab === "function";
  const currentTab = (isControlled ? activeTab : localTab) || "overview";
  const changeTab = useCallback(
    (value) => {
      if (isControlled) setActiveTab(value);
      else setLocalTab(value);
    },
    [isControlled, setActiveTab]
  );

  const rosterList = Array.isArray(players) ? players : EMPTY_ARRAY;
  const total = rosterList.length;
  const currentIndex = safeNum(playerIndex, -1);
  const hasPrev = total > 1 && currentIndex > 0;
  const hasNext = total > 1 && currentIndex >= 0 && currentIndex < total - 1;
  const handleClose = useCallback(() => {
    if (typeof onClose === "function") onClose();
  }, [onClose]);

  const goToIndex = useCallback(
    (index) => {
      if (typeof onSelectPlayer !== "function") return;
      if (index < 0 || index >= total) return;
      onSelectPlayer(index);
    },
    [onSelectPlayer, total]
  );

  useEffect(() => {
    function onKey(event) {
      if (event.key === "Escape") {
        handleClose();
        return;
      }

      if (event.target?.matches?.("input, textarea, select")) return;

      // `[` / `]` cycle the player without stealing ArrowLeft/ArrowRight,
      // which the roster screen already uses to cycle tabs while open.
      if (event.key === "[") {
        event.preventDefault();
        goToIndex(currentIndex - 1);
        return;
      }

      if (event.key === "]") {
        event.preventDefault();
        goToIndex(currentIndex + 1);
      }
    }

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [handleClose, goToIndex, currentIndex]);

  // New player → back to the top. New tab → keep the hero if it is visible,
  // otherwise land on the tab bar so the content starts in view.
  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [player?.key, player?.id]);

  const [careerPatch, setCareerPatch] = useState(null);
  const dossierPlayerId = safeStr(player?.id || player?.player_id, "");
  useEffect(() => {
    if (!dossierPlayerId) {
      setCareerPatch(null);
      return undefined;
    }
    let alive = true;
    setCareerPatch(null);
    api
      .get(`/api/franchise/player/${encodeURIComponent(dossierPlayerId)}/career`, { timeout: 35000 })
      .then(({ data }) => {
        if (!alive || !data?.found) return;
        const seasons = Array.isArray(data.career_seasons) ? data.career_seasons : [];
        const patch = {};
        if (seasons.length) patch.career_seasons = seasons;
        if (Array.isArray(data.ahl_seasons)) patch.ahl_seasons = data.ahl_seasons;
        if (data.career_totals && typeof data.career_totals === "object") patch.career_totals = data.career_totals;
        if (data.draft_year) patch.draft_year = data.draft_year;
        if (data.draft_round) patch.draft_round = data.draft_round;
        if (data.draft_overall_pick) patch.draft_overall_pick = data.draft_overall_pick;
        if (data.drafted_by_team_id) patch.drafted_by_team_id = data.drafted_by_team_id;
        if (data.draft_team_abbr) patch.draft_team_abbr = data.draft_team_abbr;
        if (data.drafted) patch.drafted = true;
        if (Array.isArray(data.nhl_awards)) {
          patch.nhl_awards_from_api = data.nhl_awards;
          patch.nhl_awards_status = data.nhl_awards_status || "ok";
        } else if (data.nhl_awards_status) {
          patch.nhl_awards_status = data.nhl_awards_status;
          patch.nhl_awards_from_api = [];
        }
        if (Object.keys(patch).length) setCareerPatch(patch);
      })
      .catch(() => alive && setCareerPatch(null));
    return () => {
      alive = false;
    };
  }, [dossierPlayerId, franchiseState?.session_id, franchiseState?.stats_revision]);

  // Roster list rows carry slim chapter numbers only; the file needs the sub-ratings,
  // rating history and development ledger, so pull the full row once it opens.
  const [detailPatch, setDetailPatch] = useState(null);
  const needsDetail = Boolean(player?.chapter_profile?.slim || player?.raw?.chapter_profile?.slim);
  useEffect(() => {
    setDetailPatch(null);
    if (!dossierPlayerId || !needsDetail) return undefined;
    let alive = true;
    getPlayerDossierRow(dossierPlayerId)
      .then((res) => {
        const row = res?.found ? res.player : null;
        if (!alive || !row) return;
        const patch = {};
        ["chapter_profile", "rating_history", "development_ledger", "potential_history"].forEach((k) => {
          if (row[k] != null) patch[k] = row[k];
        });
        if (Object.keys(patch).length) setDetailPatch(patch);
      })
      .catch(() => null);
    return () => {
      alive = false;
    };
  }, [dossierPlayerId, needsDetail, franchiseState?.stats_revision]);

  const dossierPlayer = useMemo(() => {
    if (!player) return player;
    const hasCareer = careerPatch && Object.keys(careerPatch).length;
    if (!hasCareer && !detailPatch) return player;
    return { ...player, ...(detailPatch || {}), ...(hasCareer ? careerPatch : {}) };
  }, [player, careerPatch, detailPatch]);

  useEffect(() => {
    const scroller = scrollRef.current;
    const anchor = tabsAnchorRef.current;
    if (!scroller || !anchor) return;
    const tabTop = anchor.offsetTop;
    if (scroller.scrollTop > tabTop) scroller.scrollTop = tabTop;
  }, [currentTab]);

  if (!player) return null;

  const canManage = isDossierPlayerOnUserTeam(player, franchiseState);
  const healthBand = getHealthBand(player);
  const jerseyNumber = resolveJerseyNumber(player);
  const hand = formatHandLabel(player);
  const tradeConcern = player.tradeStabilityConcern || resolvePlayerTradeStabilityConcern(player, franchiseState);
  const decisionBullets = buildDecisionBullets(player)
    .filter((bullet) => !/^trade concern/i.test(bullet.text || ""))
    .map((bullet) => ({ ...bullet, text: humanizeDossierText(bullet.text) }));
  const teamLabel = inferTeamName(player, franchiseState);
  const leagueLabel = player.league && player.league !== "—" ? humanizeDossierValue(player.league) : "";
  const metaParts = [
    getPositionDisplay(player.position),
    player.age ? `Age ${player.age}` : null,
    hand !== "—" ? hand : null,
    teamLabel && teamLabel !== "—" ? teamLabel : null,
    leagueLabel && leagueLabel !== teamLabel ? leagueLabel : null,
  ].filter(Boolean);

  const ovrValue = displayOverallValue(player);
  const growthRaw = Number(inferGrowth(player)) || Number(player.growth) || 0;
  const growthLabel = formatGrowthLabel(growthRaw);
  const potChangeRaw = Number(player.potential_change_season ?? player.season_potential_delta);
  const potChangeLabel = Number.isFinite(potChangeRaw) && potChangeRaw !== 0 ? formatGrowthLabel(potChangeRaw) : "";
  const potScore = safeNum(player.potentialScore, 0);
  const potLabel = safeStr(player.potential, "");
  const potTone = potentialToneClass(potScore);
  const potGap = potScore > 0 && Number(ovrValue) > 0 ? Math.round(potScore - Number(ovrValue)) : null;
  const role = player.explicitRole || player.roleLabel || player.role;
  const showStatus = player.status && player.status !== "Active" && player.status !== healthBand.label;

  return (
    <div className="pdx-modal" role="dialog" aria-modal="true" aria-labelledby="pdx-modal-title">
      <button type="button" className="pdx-modal__backdrop" onClick={handleClose} aria-label="Close profile" tabIndex={-1} />

      <div className="pdx-panel" tabIndex={-1}>
        <div className="pdx-topbar">
          <span className="pdx-topbar__label">Player dossier</span>
          <div className="pdx-topbar__actions">
            {total > 1 ? (
              <nav className="pdx-pager" aria-label="Browse players">
                <button
                  type="button"
                  disabled={!hasPrev}
                  onClick={() => goToIndex(currentIndex - 1)}
                  aria-label="Previous player"
                  title="Previous player ([)"
                >
                  ‹
                </button>
                <span>
                  {currentIndex >= 0 ? currentIndex + 1 : "—"} of {total}
                </span>
                <button
                  type="button"
                  disabled={!hasNext}
                  onClick={() => goToIndex(currentIndex + 1)}
                  aria-label="Next player"
                  title="Next player (])"
                >
                  ›
                </button>
              </nav>
            ) : null}
            <button type="button" className="pdx-close" onClick={handleClose} aria-label="Close profile" title="Close (Esc)">
              ×
            </button>
          </div>
        </div>

        <div className="pdx-scroll" ref={scrollRef}>
          <header className="pdx-hero">
            <div className="pdx-hero__photo">
              <PlayerHeadshot
                player={ensurePlayerHeadshotFields(player)}
                size="xl"
                variant="card"
                className="pdx-hero__headshot"
                number=""
                showFlag={false}
                preferPhoto
              />
            </div>

            <div className="pdx-hero__identity">
              <div className="pdx-hero__name-row">
                <span className="pdx-flag">
                  <PlayerFlagBadge player={player} size="sm" />
                </span>
                <h2 id="pdx-modal-title">{player.name}</h2>
                <StreakBadge player={player} />
                {jerseyNumber != null ? (
                  <span className="pdx-hero__jersey" title="Jersey number">
                    #{jerseyNumber}
                  </span>
                ) : null}
              </div>
              <p className="pdx-hero__meta">{metaParts.join(" · ")}</p>
              <div className="pdx-chip-row">
                {role && role !== "—" ? <DossierChip tone="info">{role}</DossierChip> : null}
                <DossierChip tone={healthBand.tone}>{healthBand.label}</DossierChip>
                {showStatus ? <DossierChip>{humanizeDossierValue(player.status)}</DossierChip> : null}
                <DossierChip tone="info">{contractSummaryDisplay(player)}</DossierChip>
                {tradeConcern ? (
                  <DossierChip tone={tradeConcern.tone} title={tradeConcern.title}>
                    {tradeConcern.label}
                  </DossierChip>
                ) : null}
                {!canManage ? <DossierChip>Other organization</DossierChip> : null}
              </div>
              {decisionBullets.length ? (
                <ul className="pdx-flags" aria-label="Decision factors">
                  {decisionBullets.map((bullet, index) => (
                    <li key={index} className={toneClass(bullet.tone)}>
                      {bullet.text}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>

            {player?.scouting_only ? (
            <div className="pdx-hero__ratings">
              <DossierRatingBadge label="DRAFT RANK" value={player?.draft_rank ? `#${player.draft_rank}` : "—"} tone="is-ovr" sub={player?.draft_projection || "Undrafted prospect"} />
              <DossierRatingBadge label="OVR / POT" value="?" tone="is-pot" sub="Hidden until drafted" />
            </div>
            ) : (
            <div className="pdx-hero__ratings">
              <DossierRatingBadge
                label="OVR"
                value={ovrValue}
                tone="is-ovr"
                sub={
                  [
                    getOverallModifierBadge(player),
                    growthLabel ? `Recent overall ${growthLabel}` : null,
                  ]
                    .filter(Boolean)
                    .join(" · ") || "No change"
                }
                subTone={growthRaw > 0 ? "is-up" : growthRaw < 0 ? "is-down" : ""}
              />
              <DossierRatingBadge
                label="POT"
                value={potScore > 0 ? round0(potScore) : potLabel || "—"}
                tone={`is-pot ${potTone}`}
                sub={
                  potScore > 0
                    ? [
                        potLabel,
                        potChangeLabel ? `${potChangeLabel} this season` : null,
                        !potChangeLabel && potGap != null && potGap > 0 && (player.age == null || player.age < 28)
                          ? `+${potGap} upside`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")
                    : null
                }
                subTone={potChangeRaw > 0 ? "is-up" : potChangeRaw < 0 ? "is-down" : ""}
              />
            </div>
            )}
          </header>

          <div className="pdx-tabs-wrap" ref={tabsAnchorRef}>
            <DetailTabs activeTab={currentTab} setActiveTab={changeTab} tabs={player?.scouting_only ? SCOUTING_TABS : PANEL_TABS} />
          </div>

          <div className="pdx-content" role="tabpanel">
            <DetailPanelRouter
              activeTab={currentTab}
              player={dossierPlayer}
              storylines={storylines}
              franchiseState={franchiseState}
              onRefresh={onRefresh}
              onCallMeeting={onCallMeeting}
              canManage={canManage}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

function resolveRosterTeamToken(franchiseState) {
  const team = franchiseState?.user_team || franchiseState?.team || {};
  const abbr = String(
    team.abbreviation ?? team.abbrev ?? team.abbr ?? team.short_name ?? ""
  ).trim();

  if (abbr && /[A-Za-z]/.test(abbr)) return abbr.toUpperCase().slice(0, 3);

  const name = String(team.name ?? team.full_name ?? team.fullName ?? "").trim();
  if (name) {
    const token = name.split(/\s+/).map((part) => part[0]).join("").toUpperCase();
    if (token) return token.slice(0, 3);
  }

  return "TM";
}

function CommandBarTeamLogo({ franchiseState }) {
  const team = franchiseState?.user_team || franchiseState?.team || {};
  const teamName = safeStr(
    team.name || team.full_name || team.fullName || franchiseState?.team?.name,
    ""
  );

  const logoUrl = useMemo(() => {
    const resolved = resolveFranchiseTeamLogo(team, teamName);
    if (resolved) return resolved;

    const remote = team.logo ?? team.logo_url ?? team.logoUrl ?? team.crest ?? team.primaryLogo ?? "";
    return typeof remote === "string" ? remote.trim() : "";
  }, [team, teamName]);

  const fallbackToken = useMemo(() => resolveRosterTeamToken(franchiseState), [franchiseState]);
  const [imgFailed, setImgFailed] = useState(false);
  const showImg = Boolean(logoUrl) && !imgFailed;

  return (
    <div className="nhlrost-team-mark" aria-label={teamName || "Team logo"}>
      {showImg ? (
        <img
          className="nhlrost-team-logo-img"
          src={logoUrl}
          alt=""
          onError={() => setImgFailed(true)}
        />
      ) : (
        <span className="nhlrost-team-logo-fallback">{fallbackToken}</span>
      )}
    </div>
  );
}

export function RosterScreen() {
  const gameUI = useGameUI();

  const {
    franchiseState,
    setFranchiseState,
    setRosterRowIndex,
    setScreen,
    refreshFranchise,
    setPendingMeetingPlayerId,
    hydrateFranchiseNarrative,
    hydrateFranchiseHeavyState,
    mergeFranchiseState,
  } = gameUI;

  useEffect(() => {
    hydrateFranchiseNarrative?.();
  }, [hydrateFranchiseNarrative]);

  const rb = franchiseState?.roster_browser || EMPTY_OBJECT;

  useEffect(() => {
    if (!hydrateFranchiseHeavyState) return undefined;
    const orgs = rb?.organizations;
    const hasOrgs = Array.isArray(orgs) && orgs.length > 0;
    const hasDev = Array.isArray(rb?.development_leagues) && rb.development_leagues.length > 0;
    if (hasOrgs || hasDev) return undefined;
    hydrateFranchiseHeavyState({ includeRosterBrowser: true, includeDraftClassRankings: false, includeDraftClassHud: false });
    return undefined;
  }, [hydrateFranchiseHeavyState, franchiseState?.session_id, rb?.organizations, rb?.development_leagues]);
  const draftBoard = franchiseState?.draft_class_rankings || EMPTY_OBJECT;
  const organizations = useMemo(
    () => rb?.organizations || EMPTY_ARRAY,
    [rb?.organizations]
  );

  const userTeamId =
    franchiseState?.team?.id ||
    franchiseState?.team?.team_id ||
    franchiseState?.team?.abbr ||
    franchiseState?.team?.abbreviation ||
    franchiseState?.user_team_id ||
    franchiseState?.selected_team_id ||
    "";

  const [browseSource, setBrowseSource] = useState(PLAYER_POOLS.ORGANIZATION);
  const [searchMode, setSearchMode] = useState(PLAYER_SEARCH_MODES.TEAM_ROSTERS);
  const [orgTeamId, setOrgTeamId] = useState("");
  const [orgLevel, setOrgLevel] = useState("nhl");
  const [devLeagueIdx, setDevLeagueIdx] = useState(0);
  const [devTeamIdx, setDevTeamIdx] = useState(0);

  const [searchTerm, setSearchTerm] = useState("");
  const [positionFilter, setPositionFilter] = useState("ALL");
  const [leagueFilter, ] = useState("ALL");
  const [statusFilter, ] = useState("All");
  const [typeFilter, ] = useState("ALL");
  const [roleFilter, ] = useState("ALL");
  const [sortKey, setSortKey] = useState("overall_desc");
  const [attrKey, setAttrKey] = useState("");
  const [attrMin, setAttrMin] = useState("");
  // Stats Central is prefetched on every stats revision (GameUIContext): start from it.
  const [statsCentralPayload, setStatsCentralPayload] = useState(() =>
    peekStatsCentral(franchiseState?.stats_revision ?? null)
  );
  const [viewMode, ] = useState(VIEW_MODES.BOARD);
  const [activeTab, setActiveTab] = useState("overview");
  const [showCoreOnly, ] = useState(false);
  const [showWarningsOnly, setShowWarningsOnly] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [, setDetailsCollapsed] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [tablePage, setTablePage] = useState(0);
  const [selectedPlayerKey, setSelectedPlayerKey] = useState("");
  const [rosterView, setRosterView] = useState("overview");

  const defaultOrgId = useMemo(() => {
    const userOrg = organizations.find((org) => {
      return String(org?.team_id || org?.id || org?.abbr || "").toLowerCase() === String(userTeamId || "").toLowerCase();
    });

    const fallback = userOrg || organizations[0];

    return String(fallback?.team_id || fallback?.id || fallback?.abbr || "");
  }, [organizations, userTeamId]);

  useEffect(() => {
    if (!orgTeamId && defaultOrgId) {
      setOrgTeamId(defaultOrgId);
    }
  }, [defaultOrgId, orgTeamId]);

  const selectedOrganization = useMemo(() => {
    return (
      organizations.find((org) => {
        const orgId = String(org?.team_id || org?.id || org?.abbr || "").toLowerCase();
        return orgId === String(orgTeamId || defaultOrgId || "").toLowerCase();
      }) ||
      organizations[0] ||
      EMPTY_OBJECT
    );
  }, [organizations, orgTeamId, defaultOrgId]);

  const userOrganization = useMemo(() => {
    return (
      organizations.find((org) => {
        const orgId = String(org?.team_id || org?.id || org?.abbr || "").toLowerCase();
        return orgId === String(userTeamId || defaultOrgId || "").toLowerCase();
      }) ||
      selectedOrganization ||
      EMPTY_OBJECT
    );
  }, [organizations, userTeamId, defaultOrgId, selectedOrganization]);

  // Rights Held follows the Team picker: your list, or a read-only look at another club's.
  const rightsTeamId = String(
    selectedOrganization?.team_id ?? selectedOrganization?.id ?? selectedOrganization?.abbr ?? userTeamId ?? ""
  );
  const viewingUserOrg =
    !rightsTeamId || rightsTeamId.toLowerCase() === String(userTeamId || "").toLowerCase() ||
    String(selectedOrganization?.abbr || "").toLowerCase() === String(userTeamId || "").toLowerCase();
  const rightsOrganization = viewingUserOrg ? userOrganization : selectedOrganization;

  const franchiseStatsLookup = useMemo(
    () =>
      buildFranchiseStatsLookup({
        ...franchiseState,
        stats_central: franchiseState?.stats_central || statsCentralPayload || EMPTY_OBJECT,
      }),
    [franchiseState, statsCentralPayload]
  );

  useEffect(() => {
    let cancelled = false;
    const rev = franchiseState?.stats_revision ?? null;
    const cached = peekStatsCentral(rev);
    if (cached) {
      setStatsCentralPayload(cached);
      return undefined;
    }
    // Same request the context prefetch made (shared in-flight promise), keyed by
    // revision — the old idle-callback delay plus an unkeyed fetch always refetched late.
    getStatsCentral(rev)
      .then((payload) => {
        if (cancelled || !payload || typeof payload !== "object") return;
        setStatsCentralPayload(payload);
      })
      .catch(() => {
        if (!cancelled) setStatsCentralPayload((prev) => prev);
      });
    return () => {
      cancelled = true;
    };
  }, [franchiseState?.session_id, franchiseState?.stats_revision]);

  const devLeagues = rb?.development_leagues || EMPTY_ARRAY;
  const devTeams = devLeagues[devLeagueIdx]?.teams || EMPTY_ARRAY;

  useEffect(() => {
    if (devLeagueIdx >= devLeagues.length) {
      setDevLeagueIdx(Math.max(0, devLeagues.length - 1));
      setDevTeamIdx(0);
    }
  }, [devLeagueIdx, devLeagues.length]);

  useEffect(() => {
    if (devTeamIdx >= devTeams.length) {
      setDevTeamIdx(Math.max(0, devTeams.length - 1));
    }
  }, [devTeamIdx, devTeams.length]);

  const rawPlayers = useMemo(() => {
    if (browseSource === PLAYER_POOLS.DRAFT_CLASS) {
      return EMPTY_ARRAY;
    }

    if (searchMode === PLAYER_SEARCH_MODES.NHL_LEAGUE) {
      return collectOrganizationPoolPlayers(organizations, "nhl");
    }

    if (!rb || !Object.keys(rb).length) {
      if (browseSource === PLAYER_POOLS.MY_PROSPECTS) {
        return collectMyProspectRawPlayers(rb, franchiseState, rightsTeamId, rightsOrganization, { isUserTeam: viewingUserOrg });
      }

      return franchiseState?.roster || EMPTY_ARRAY;
    }

    if (browseSource === PLAYER_POOLS.FREE_AGENTS) {
      return (rb.free_agents || EMPTY_ARRAY).map((player) => ({
        ...player,
        _source: PLAYER_POOLS.FREE_AGENTS,
        league: player.league || "UFA",
      }));
    }

    if (browseSource === PLAYER_POOLS.OVERSEAS) {
      return (rb.overseas_free_agents || EMPTY_ARRAY).map((player) => ({
        ...player,
        _source: PLAYER_POOLS.OVERSEAS,
        league: player.league || player.league_code || "INTL",
      }));
    }

    if (browseSource === PLAYER_POOLS.MY_PROSPECTS) {
      return collectMyProspectRawPlayers(rb, franchiseState, rightsTeamId, rightsOrganization, { isUserTeam: viewingUserOrg });
    }

    if (browseSource === PLAYER_POOLS.DEVELOPMENT) {
      const selectedLeague = devLeagues[devLeagueIdx] || EMPTY_OBJECT;
      const selectedTeam = (selectedLeague?.teams || EMPTY_ARRAY)[devTeamIdx] || EMPTY_OBJECT;

      return (selectedTeam?.players || EMPTY_ARRAY).map((player) => ({
        ...player,
        _source: PLAYER_POOLS.DEVELOPMENT,
        league:
          player.league ||
          selectedLeague.league_code ||
          selectedLeague.league_name ||
          "DEV",
        team_name: player.team_name || selectedTeam.name || selectedTeam.team_name,
      }));
    }

    const key = orgLevel === "ahl" ? "ahl" : orgLevel === "echl" ? "echl" : "nhl";

    const organizationRows = selectedOrganization?.[key];

    if (Array.isArray(organizationRows)) {
      return organizationRows.map((player) => ({
        ...player,
        _source: PLAYER_POOLS.ORGANIZATION,
        league: player.league || key.toUpperCase(),
        team_name: player.team_name || selectedOrganization.name || franchiseState?.team?.name,
      }));
    }

    return franchiseState?.roster || EMPTY_ARRAY;
  }, [
    browseSource,
    searchMode,
    organizations,
    rb,
    franchiseState,
    selectedOrganization,
    userOrganization,
    userTeamId,
    rightsTeamId,
    rightsOrganization,
    viewingUserOrg,
    orgLevel,
    devLeagues,
    devLeagueIdx,
    devTeamIdx,
  ]);

  const players = useMemo(() => {
    if (browseSource === PLAYER_POOLS.DRAFT_CLASS) {
      const rows = draftBoard?.entries || draftBoard?.players || draftBoard?.rankings || EMPTY_ARRAY;
      return rows.map((row, index) => normalizeDraftPlayer(row, index));
    }

    return rawPlayers.map((player, index) => {
      const enriched = mergeFranchiseStatsIntoPlayer(player, franchiseStatsLookup);
      return normalizeLivePlayer(enriched, franchiseState, index);
    });
  }, [browseSource, draftBoard, rawPlayers, franchiseState, franchiseStatsLookup]);


  const filteredPlayers = useMemo(() => {
    const query = safeStr(searchTerm, "").trim().toLowerCase();

    const rows = players.filter((player) => {
      if (query) {
        const haystack = [
          player.name,
          player.position,
          player.archetype,
          player.teamName,
          player.league,
          player.potential,
          player.role,
          player.roleLabel,
          player.nat,
          player.status,
          player.asset?.label,
        ]
          .map((value) => safeStr(value, "").toLowerCase())
          .join(" ");

        if (!haystack.includes(query)) return false;
      }

      if (!positionMatchesFilter(player.position, positionFilter)) return false;

      if (leagueFilter !== "ALL") {
        const playerLeague = safeStr(player.league, "").toUpperCase();

        if (leagueFilter === "EU") {
          const isEuro =
            playerLeague.includes("EU") ||
            playerLeague.includes("SWE") ||
            playerLeague.includes("FIN") ||
            playerLeague.includes("RUS") ||
            playerLeague.includes("CZE") ||
            playerLeague.includes("SHL") ||
            playerLeague.includes("LIIGA");

          if (!isEuro) return false;
        } else if (leagueFilter === "CHL") {
          const isChl =
            playerLeague.includes("CHL") ||
            playerLeague.includes("OHL") ||
            playerLeague.includes("WHL") ||
            playerLeague.includes("QMJHL");

          if (!isChl) return false;
        } else if (!playerLeague.includes(leagueFilter)) {
          return false;
        }
      }

      if (statusFilter !== "All" && player.status !== statusFilter) return false;

      if (typeFilter !== "ALL") {
        const key = normalizeKey(player.archetype);
        const filterKey = normalizeKey(typeFilter);

        if (!key.includes(filterKey)) return false;
      }

      if (roleFilter !== "ALL" && safeStr(player.roleLabel || player.role, "") !== roleFilter) {
        return false;
      }

      if (showCoreOnly && safeNum(player.potentialScore, 0) < 76 && safeNum(player.ovr, 0) < 80) {
        return false;
      }

      if (attrKey) {
        const min = Number(attrMin);
        const v = attrValue(player, attrKey);
        if (v == null) return false;
        if (attrMin !== "" && Number.isFinite(min) && v < min) return false;
      }

      if (showWarningsOnly) {
        const health = normalizeHealth(player);
        const morale = getMoraleBand(player.morale);
        const fatigue = getFatigueBand(player.fatigue);
        const capHit = safeNum(player.contract?.capHit, 0);

        const hasWarning =
          health.isInjured ||
          morale.tone === "bad" ||
          fatigue.tone === "bad" ||
          Boolean(player.tradeStabilityConcern) ||
          (capHit >= 8 && safeNum(player.ovr, 0) < 86) ||
          safeNum(player.growth, 0) <= -1;

        if (!hasWarning) return false;
      }

      return true;
    });

    return sortPlayersByKey(rows, sortKey, attrKey);
  }, [
    players,
    attrKey,
    attrMin,
    searchTerm,
    positionFilter,
    leagueFilter,
    statusFilter,
    typeFilter,
    roleFilter,
    showCoreOnly,
    showWarningsOnly,
    sortKey,
  ]);

  useEffect(() => {
    setTablePage(0);
  }, [
    browseSource,
    searchMode,
    orgTeamId,
    orgLevel,
    devLeagueIdx,
    devTeamIdx,
    searchTerm,
    positionFilter,
    leagueFilter,
    statusFilter,
    typeFilter,
    roleFilter,
    sortKey,
    attrKey,
    attrMin,
    showCoreOnly,
    showWarningsOnly,
    viewMode,
  ]);

  useEffect(() => {
    if (!filteredPlayers.length) {
      setSelectedPlayerKey("");
      setProfileOpen(false);
      if (typeof setRosterRowIndex === "function") setRosterRowIndex(0);
      return;
    }

    if (selectedPlayerKey && !filteredPlayers.some((player) => player.key === selectedPlayerKey)) {
      setSelectedPlayerKey("");
      setProfileOpen(false);
    }
  }, [filteredPlayers, selectedPlayerKey, setRosterRowIndex]);

  const deploymentMap = useMemo(
    () => buildDeploymentMap(franchiseState?.lines),
    [franchiseState?.lines]
  );

  const selectedPlayer = useMemo(() => {
    if (!selectedPlayerKey) return null;
    const found = filteredPlayers.find((player) => player.key === selectedPlayerKey) || null;
    if (!found) return null;
    return { ...found, deployment: deploymentFor(deploymentMap, found) };
  }, [filteredPlayers, selectedPlayerKey, deploymentMap]);

  const selectedPlayerIndex = useMemo(() => {
    if (!selectedPlayer) return -1;
    return filteredPlayers.findIndex((player) => player.key === selectedPlayer.key);
  }, [filteredPlayers, selectedPlayer]);

  const highlightPlayer = useCallback(
    (player) => {
      if (!player) return;

      const index = filteredPlayers.findIndex((row) => row.key === player.key);
      setSelectedPlayerKey(player.key);

      if (index >= 0 && typeof setRosterRowIndex === "function") {
        setRosterRowIndex(index);
      }
    },
    [filteredPlayers, setRosterRowIndex]
  );

  const handleSelectPlayer = useCallback(
    (player) => {
      if (!player) return;

      highlightPlayer(player);
      setActiveTab("overview");
    },
    [highlightPlayer]
  );

  const handleOpenPlayer = useCallback(
    (player) => {
      if (!player) return;
      highlightPlayer(player);
      setActiveTab("overview");
      setProfileOpen(true);
    },
    [highlightPlayer]
  );

  const handleSelectPlayerByIndex = useCallback(
    (index) => {
      const target = filteredPlayers[index];
      if (!target) return;
      highlightPlayer(target);
    },
    [filteredPlayers, highlightPlayer]
  );

  const clearSelection = useCallback(() => {
    setProfileOpen(false);
    setDetailsCollapsed(false);
  }, []);

  const selectedStorylines = useMemo(() => {
    if (!selectedPlayer) return EMPTY_ARRAY;

    const selectedId = String(selectedPlayer.id || selectedPlayer.player_id || "").toLowerCase();
    const selectedName = safeStr(selectedPlayer.name, "").toLowerCase();
    const rows = franchiseState?.storyline_events || franchiseState?.storylineEvents || EMPTY_ARRAY;

    return rows
      .filter((event) => {
        const eventPlayerId = String(event?.player_id || event?.playerId || "").toLowerCase();
        const eventPlayerName = safeStr(event?.player_name || event?.playerName || event?.player, "").toLowerCase();
        const eventPlayers = Array.isArray(event?.players)
          ? event.players.map((value) => safeStr(value, "").toLowerCase())
          : EMPTY_ARRAY;

        return (
          (selectedId && eventPlayerId === selectedId) ||
          (selectedName && eventPlayerName === selectedName) ||
          (selectedName && eventPlayers.includes(selectedName))
        );
      })
      .slice(-24)
      .reverse();
  }, [franchiseState, selectedPlayer]);

  const statsLite = useMemo(() => {
    const count = filteredPlayers.length;
    const avgOVR = count
      ? filteredPlayers.reduce((sum, player) => sum + safeNum(player.ovr, 0), 0) / count
      : 0;

    const avgAge = count
      ? filteredPlayers.reduce((sum, player) => sum + safeNum(player.age, 0), 0) / count
      : 0;

    const avgPotential = count
      ? filteredPlayers.reduce((sum, player) => sum + safeNum(player.potentialScore, 0), 0) / count
      : 0;

    const injured = filteredPlayers.filter((player) => player.status === "Injured").length;
    const unsigned = filteredPlayers.filter((player) => !player.contract?.isSigned).length;
    const core = filteredPlayers.filter((player) => player.potentialScore >= 76 || player.ovr >= 80).length;

    return {
      count,
      avgOVR,
      avgAge,
      avgPotential,
      injured,
      unsigned,
      core,
    };
  }, [filteredPlayers]);

  const orgSummary = useMemo(() => {
    const rows = players;
    const nhl = rows.filter((player) => player.league === "NHL");
    const ahl = rows.filter((player) => player.league === "AHL");
    const echl = rows.filter((player) => player.league === "ECHL");

    const activeNhl = nhl.filter((player) => player.status === "Active" || player.status === "Scratched");
    const forwards = activeNhl.filter((player) => isForwardPosition(player.position));
    const defense = activeNhl.filter((player) => isDefensePosition(player.position));
    const goalies = activeNhl.filter((player) => isGoaliePosition(player.position));

    return {
      total: rows.length,
      nhl: nhl.length,
      ahl: ahl.length,
      echl: echl.length,
      activeNhl: activeNhl.length,
      forwards: forwards.length,
      defense: defense.length,
      goalies: goalies.length,
    };
  }, [players]);

  const capInfo = useMemo(() => {
    const nhlPlayers = players.filter((player) => {
      return player.league === "NHL" && player.contract?.isSigned;
    });

    const snap = franchiseState?.team?.cap_snapshot || franchiseState?.cap_snapshot || null;

    const backendCapLimit =
      safeNum(snap?.upper_limit_m, 0) ||
      safeNum(franchiseState?.team?.salary_cap, 0) ||
      safeNum(franchiseState?.team?.cap_limit, 0) ||
      safeNum(franchiseState?.salary_cap, 0) ||
      safeNum(franchiseState?.cap_limit, 0) ||
      0;

    const backendCapHit =
      safeNum(snap?.total_cap_hit_m, 0) ||
      safeNum(franchiseState?.team?.cap_hit, 0) ||
      safeNum(franchiseState?.cap_hit, 0) ||
      0;

    const backendCapSpaceRaw =
      snap?.usable_cap_space_m ??
      franchiseState?.team?.cap_space ??
      franchiseState?.cap_space;

    const computedCapHit = nhlPlayers.reduce((sum, player) => {
      return sum + safeNum(player.contract?.capHit, 0);
    }, 0);

    const capUsed = backendCapHit > 0 ? backendCapHit : computedCapHit;
    const capSpace = backendCapSpaceRaw != null && Number.isFinite(Number(backendCapSpaceRaw))
      ? Number(backendCapSpaceRaw)
      : backendCapLimit - capUsed;

    const org = franchiseState?.roster_browser?.organizations?.find(
      (o) => String(o.team_id) === String(franchiseState?.user_team_id || franchiseState?.team?.id || "")
    );
    const countSigned = (rows) =>
      (Array.isArray(rows) ? rows : []).filter((player) => {
        const c = player?.contract || {};
        const typed = String(c.type || c.contract_type || "").toUpperCase();
        if (["AHL", "ECHL", "AHL_ECHL", "PTO", "ATO", "TRYOUT"].includes(typed)) return false;
        const aav = Number(c.capHit ?? c.aav ?? c.aav_m ?? c.cap_hit_m ?? 0);
        return Boolean(c.isSigned) && aav > 0;
      }).length;
    const orgSpcCount =
      countSigned(org?.nhl) +
      countSigned(org?.ahl) +
      countSigned(org?.echl) +
      countSigned(org?.prospects);
    const backendSlots =
      snap?.nhl_spcs_used ??
      snap?.contract_slots_used ??
      franchiseState?.contract_slots?.used ??
      franchiseState?.contract_slots?.nhl_spcs_used ??
      franchiseState?.team?.nhl_spcs_used ??
      franchiseState?.team?.contract_slots_used;
    const signedContracts =
      backendSlots != null && Number.isFinite(Number(backendSlots))
        ? Number(backendSlots)
        : orgSpcCount > 0
          ? orgSpcCount
          : players.filter((player) => player.contract?.isSigned).length;

    return {
      capLimit: backendCapLimit,
      capUsed,
      capSpace,
      signedContracts,
      contractLimit: NHL_CONTRACT_RESERVE_LIMIT,
      activeLimit: NHL_ACTIVE_ROSTER_LIMIT,
      source: backendCapHit > 0 ? "Backend" : "Computed",
      label: "NHL SPCs",
    };
  }, [players, franchiseState]);

  const systemSummary = useMemo(() => {
    const nhl = Array.isArray(userOrganization?.nhl)
      ? userOrganization.nhl.length
      : (rb?.counts?.nhl_contracted ?? orgSummary.nhl);

    const ahl = Array.isArray(userOrganization?.ahl)
      ? userOrganization.ahl.length
      : (rb?.counts?.ahl_contracted ?? orgSummary.ahl);

    const echl = Array.isArray(userOrganization?.echl)
      ? userOrganization.echl.length
      : (rb?.counts?.echl_contracted ?? orgSummary.echl);

    const canCountProspects = Boolean(
      rb?.development_leagues?.length ||
        franchiseState?.prospect_pool ||
        franchiseState?.prospectPool ||
        userOrganization?.ahl?.length ||
        userOrganization?.echl?.length
    );

    const prospects = canCountProspects
      ? collectMyProspectRawPlayers(rb, franchiseState, userTeamId, userOrganization).length
      : null;

    const systemTotal = nhl + ahl + echl + (prospects ?? 0);
    const rosterSpotsLine = `${capInfo.signedContracts}/${capInfo.contractLimit}`;
    const subParts = [`NHL ${nhl}`, `AHL ${ahl}`];

    if (prospects != null) {
      subParts.push(`${prospects} prospects`);
    } else {
      subParts.push("PRO —");
    }

    return {
      nhl,
      ahl,
      echl,
      prospects,
      systemTotal,
      rosterSpotsLine,
      subLine: subParts.join(" · "),
      totalLine: `${systemTotal} in system`,
    };
  }, [userOrganization, rb, franchiseState, userTeamId, orgSummary, capInfo]);

  const rosterWarnings = useMemo(() => {
    return buildRosterWarnings(players, capInfo);
  }, [players, capInfo]);


  const tableTotalPages = Math.max(1, Math.ceil(filteredPlayers.length / TABLE_PAGE_SIZE));
  const safeTablePage = clamp(tablePage, 0, tableTotalPages - 1);
  const pageStart = safeTablePage * TABLE_PAGE_SIZE;
  const pagePlayers = filteredPlayers.slice(pageStart, pageStart + TABLE_PAGE_SIZE);
  const useFullList =
    viewMode === VIEW_MODES.BOARD ||
    viewMode === VIEW_MODES.LINES ||
    filteredPlayers.length <= TABLE_PAGE_SIZE;
  const displayPlayers = useFullList ? filteredPlayers : pagePlayers;
  const needsPagination =
    viewMode !== VIEW_MODES.LINES &&
    viewMode !== VIEW_MODES.BOARD &&
    filteredPlayers.length > TABLE_PAGE_SIZE;

  useEffect(() => {
    const maxPage = Math.max(0, Math.ceil(filteredPlayers.length / TABLE_PAGE_SIZE) - 1);
    setTablePage((page) => Math.min(page, maxPage));
  }, [filteredPlayers.length]);

  const pageButtonIndices = useMemo(() => {
    const maxButtons = 7;

    if (tableTotalPages <= maxButtons) {
      return Array.from({ length: tableTotalPages }, (_, index) => index);
    }

    const half = Math.floor(maxButtons / 2);
    let start = Math.max(0, safeTablePage - half);
    let end = Math.min(tableTotalPages, start + maxButtons);

    start = Math.max(0, end - maxButtons);

    return Array.from({ length: end - start }, (_, index) => start + index);
  }, [tableTotalPages, safeTablePage]);

  const selectedPoolTitle = useMemo(() => {
    if (searchMode === PLAYER_SEARCH_MODES.NHL_LEAGUE) {
      return "NHL League · Best Players";
    }

    if (browseSource === PLAYER_POOLS.MY_PROSPECTS) {
      const orgName = rightsOrganization?.name || franchiseState?.team?.name || "Organization";
      return viewingUserOrg ? `${orgName} · My Prospects` : `${orgName} · Prospect Rights Held`;
    }

    if (browseSource === PLAYER_POOLS.DRAFT_CLASS) return "Draft Class";
    if (browseSource === PLAYER_POOLS.FREE_AGENTS) return "Free Agents";
    if (browseSource === PLAYER_POOLS.OVERSEAS) return "Overseas / Unsigned";
    if (browseSource === PLAYER_POOLS.DEVELOPMENT) {
      const league = devLeagues[devLeagueIdx];
      const team = devTeams[devTeamIdx];

      return [
        league?.league_name || league?.league_code || "Development",
        team?.name || team?.team_name,
      ]
        .filter(Boolean)
        .join(" · ");
    }

    const level = orgLevel.toUpperCase();
    const name = selectedOrganization?.name || franchiseState?.team?.name || "Organization";

    return `${name} · ${level}`;
  }, [
    searchMode,
    browseSource,
    orgLevel,
    selectedOrganization,
    userOrganization,
    rightsOrganization,
    viewingUserOrg,
    franchiseState,
    devLeagues,
    devLeagueIdx,
    devTeams,
    devTeamIdx,
  ]);


  const activeTeamLabel = safeStr(
    franchiseState?.team?.name ||
      franchiseState?.team?.full_name ||
      franchiseState?.team?.fullName ||
      franchiseState?.team?.abbr ||
      franchiseState?.team?.abbreviation,
    "Franchise"
  );

  const canRefresh = typeof refreshFranchise === "function";

  const handleRefresh = useCallback(
    (move) => {
      // Roster move / signing: patch the local roster browser now so the player shows up in the
      // right list instantly, then pull the authoritative browser in the background.
      if (move?.state && typeof mergeFranchiseState === "function") {
        mergeFranchiseState(move.state);
      }
      if (move?.playerId && typeof setFranchiseState === "function") {
        setFranchiseState((prev) =>
          prev?.roster_browser
            ? { ...prev, roster_browser: applyLocalRosterMove(prev.roster_browser, userTeamId, move.playerId, move.dest) }
            : prev
        );
        hydrateFranchiseHeavyState?.({
          includeRosterBrowser: true,
          includeDraftClassRankings: false,
          includeDraftClassHud: false,
          forceRosterBrowser: true,
        });
      }
      if (canRefresh) {
        refreshFranchise();
      }
    },
    [canRefresh, refreshFranchise, setFranchiseState, hydrateFranchiseHeavyState, userTeamId, mergeFranchiseState]
  );


  const openScreen = useCallback(
    (screen) => {
      if (typeof setScreen === "function") {
        setScreen(screen);
      }
    },
    [setScreen]
  );

  const handleCallMeeting = useCallback(
    (playerId) => {
      if (!playerId) return;
      setPendingMeetingPlayerId?.(String(playerId));
      openScreen(SCREENS.STORYLINES);
    },
    [openScreen, setPendingMeetingPlayerId]
  );

  const handleKeyDown = useCallback(
    (event) => {
      if (event.target?.matches?.("input, textarea, select, button")) return;

      if (event.key === "Escape") {
        event.preventDefault();

        if (drawerOpen) {
          setDrawerOpen(false);
          return;
        }

        if (profileOpen) {
          clearSelection();
          return;
        }

        openScreen(SCREENS.HUB);
        return;
      }

      if (event.key === "Enter") {
        if (!filteredPlayers.length || profileOpen) return;

        event.preventDefault();
        const currentIndex = selectedPlayerIndex >= 0 ? selectedPlayerIndex : 0;
        handleOpenPlayer(filteredPlayers[currentIndex]);
        return;
      }

      if (event.key === "ArrowUp") {
        event.preventDefault();

        if (!filteredPlayers.length) return;

        const currentIndex = selectedPlayerIndex >= 0 ? selectedPlayerIndex : 0;
        const nextIndex = Math.max(0, currentIndex - 1);
        highlightPlayer(filteredPlayers[nextIndex]);

        const nextPage = Math.floor(nextIndex / TABLE_PAGE_SIZE);
        setTablePage(nextPage);
        return;
      }

      if (event.key === "ArrowDown") {
        event.preventDefault();

        if (!filteredPlayers.length) return;

        const currentIndex = selectedPlayerIndex >= 0 ? selectedPlayerIndex : 0;
        const nextIndex = Math.min(filteredPlayers.length - 1, currentIndex + 1);
        highlightPlayer(filteredPlayers[nextIndex]);

        const nextPage = Math.floor(nextIndex / TABLE_PAGE_SIZE);
        setTablePage(nextPage);
        return;
      }

      if (event.key === "ArrowLeft") {
        if (!profileOpen) return;

        event.preventDefault();

        const current = PANEL_TABS.findIndex((tab) => tab.value === activeTab);
        const next = current <= 0 ? PANEL_TABS.length - 1 : current - 1;
        setActiveTab(PANEL_TABS[next].value);
        return;
      }

      if (event.key === "ArrowRight") {
        if (!profileOpen) return;

        event.preventDefault();

        const current = PANEL_TABS.findIndex((tab) => tab.value === activeTab);
        const next = current >= PANEL_TABS.length - 1 ? 0 : current + 1;
        setActiveTab(PANEL_TABS[next].value);
      }
    },
    [
      drawerOpen,
      openScreen,
      filteredPlayers,
      selectedPlayerIndex,
      handleOpenPlayer,
      highlightPlayer,
      activeTab,
      profileOpen,
      clearSelection,
    ]
  );

  useEffect(() => {
    window.addEventListener("keydown", handleKeyDown);

    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleKeyDown]);

  useEffect(() => {
    const onMouseDown = (event) => {
      const insideDrawer = event.target?.closest?.(".nhlrost-drawer, .nhlrost-menu-button");

      if (!insideDrawer) {
        setDrawerOpen(false);
      }
    };

    document.addEventListener("mousedown", onMouseDown);

    return () => document.removeEventListener("mousedown", onMouseDown);
  }, []);


  const orgOptions = useMemo(() => {
    return organizations.map((org, index) => ({
      value: String(org.team_id || org.id || org.abbr || index),
      label: org.name || org.team_name || org.abbr || `Organization ${index + 1}`,
    }));
  }, [organizations]);



  const leaguePoolFilter = useMemo(() => {
    if (searchMode === PLAYER_SEARCH_MODES.NHL_LEAGUE) return "nhl";
    if (browseSource === PLAYER_POOLS.MY_PROSPECTS) return "rights";
    if (browseSource === PLAYER_POOLS.ORGANIZATION) {
      if (orgLevel === "ahl") return "ahl";
      if (orgLevel === "echl") return "echl";
      return "nhl";
    }
    return "nhl";
  }, [searchMode, browseSource, orgLevel]);

  // Rights Held: signing interest per prospect + Talk conversations (prospect_rights_talk.py).
  const [talkTarget, setTalkTarget] = useState(null);
  const [signingInterest, setSigningInterest] = useState({});
  const rightsTalkOn = leaguePoolFilter === "rights" && viewingUserOrg;
  useEffect(() => {
    if (!rightsTalkOn) return undefined;
    let alive = true;
    getProspectSigningInterest()
      .then((res) => {
        if (alive) setSigningInterest(res?.players || {});
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [rightsTalkOn]);
  const rightsTalk = useMemo(
    () =>
      rightsTalkOn
        ? { interest: signingInterest, onTalk: (player) => setTalkTarget({ id: getPlayerId(player, ""), name: player?.name }) }
        : null,
    [rightsTalkOn, signingInterest]
  );

  const handleSearchModeChange = useCallback((value) => {
    setTablePage(0);
    setSearchMode(value);

    if (value === PLAYER_SEARCH_MODES.NHL_LEAGUE) {
      setBrowseSource(PLAYER_POOLS.ORGANIZATION);
      setOrgLevel("nhl");
      setSortKey("overall_desc");
      return;
    }

    setBrowseSource(PLAYER_POOLS.ORGANIZATION);
  }, []);

  const handleOrgTeamChange = useCallback((event) => {
    setTablePage(0);
    setOrgTeamId(event.target.value);
  }, []);

  const handleLeaguePoolChange = useCallback((value) => {
    setTablePage(0);

    if (value === "rights") {
      setBrowseSource(PLAYER_POOLS.MY_PROSPECTS);
      return;
    }

    setBrowseSource(PLAYER_POOLS.ORGANIZATION);
    setOrgLevel(value);
  }, []);

  const showTeamColumn = searchMode === PLAYER_SEARCH_MODES.NHL_LEAGUE;


  return (
    <div className="nhlrost-root">
      <RosterScreenStyles />

      <aside className="nhlrost-sidebar">
        <button
          type="button"
          className="nhlrost-brand"
          onClick={() => openScreen(SCREENS.HUB)}
          title="Back to Hub"
        >
          <span><RailIcon name="home" size={32} /></span>
        </button>

        <nav className="nhlrost-side-nav" aria-label="Roster navigation">
          <button type="button" onClick={() => openScreen(SCREENS.HUB)}>
            <span><RailIcon name="office" /></span>
            <em>Office</em>
          </button>

          <button type="button" onClick={() => openScreen(SCREENS.CALENDAR)}>
            <span><RailIcon name="calendar" /></span>
            <em>Calendar</em>
          </button>

          <button type="button" className="is-active" aria-current="page">
            <span><RailIcon name="roster" /></span>
            <em>Roster</em>
          </button>

          <button type="button" onClick={() => openScreen(SCREENS.STATS)}>
            <span><RailIcon name="stats" /></span>
            <em>Stats</em>
          </button>

          <button type="button" onClick={() => openScreen(SCREENS.STORYLINES)}>
            <span><RailIcon name="stories" /></span>
            <em>Stories</em>
          </button>

          <button type="button" onClick={() => openScreen(SCREENS.TRADE)}>
            <span><RailIcon name="trade" /></span>
            <em>Trade</em>
          </button>
        </nav>

        <button
          type="button"
          className="nhlrost-menu-button"
          onClick={() => setDrawerOpen((value) => !value)}
          aria-expanded={drawerOpen}
          title="Roster command drawer"
        >
          <span />
          <span />
          <span />
          <em>Menu</em>
        </button>
      </aside>

      <main className="nhlrost-main">
        <header className="nhlrost-command-bar">
          <CommandBarTeamLogo franchiseState={franchiseState} />

          <div className="nhlrost-command-bar__metrics">
            <article className="nhlrost-hud-tile">
              <div className="nhlrost-hud-tile__body">
                <small>Active NHL</small>
                <strong>
                  {filteredPlayers.length}/{players.length}
                </strong>
              </div>
            </article>

            <article className={`nhlrost-hud-tile ${capInfo.capSpace < 0 ? "is-danger" : ""}`}>
              <div className="nhlrost-hud-tile__body">
                <small>Cap space</small>
                <strong>
                  {capInfo.capSpace < 0
                    ? `-${formatMoneyMillions(Math.abs(capInfo.capSpace))}`
                    : formatMoneyMillions(capInfo.capSpace)}
                </strong>
              </div>
            </article>

            <article className="nhlrost-hud-tile nhlrost-hud-tile--system">
              <div className="nhlrost-hud-tile__body">
                <small>Contracts</small>
                <strong>{systemSummary.rosterSpotsLine}</strong>
                <em>{systemSummary.subLine}</em>
              </div>
            </article>

            <article className={`nhlrost-hud-tile ${statsLite.injured ? "is-warn" : "is-good"}`}>
              <div className="nhlrost-hud-tile__body">
                <small>Injured</small>
                <strong>{statsLite.injured}</strong>
              </div>
            </article>

            <article className="nhlrost-hud-tile">
              <div className="nhlrost-hud-tile__body">
                <small>Weakest group</small>
                <strong>{rosterShape(players).headline}</strong>
                <em>{rosterShape(players).detail}{statsLite.avgOVR ? ` · avg ${round1(statsLite.avgOVR)}` : ""}</em>
              </div>
            </article>

            <article className="nhlrost-hud-tile">
              <div className="nhlrost-hud-tile__body">
                <small>Avg age</small>
                <strong>{statsLite.avgAge ? round1(statsLite.avgAge) : "—"}</strong>
                <em>{ageBands(players)}</em>
              </div>
            </article>

            {rosterWarnings.length ? (
              <button
                type="button"
                className={`nhlrost-hud-tile nhlrost-attention-chip ${showWarningsOnly ? "is-active" : ""}`}
                onClick={() => setShowWarningsOnly((value) => !value)}
                title="Filter to players with roster or trade concerns"
              >
                <div className="nhlrost-hud-tile__body">
                  <small>Alert</small>
                  <strong>{rosterWarnings.length}</strong>
                </div>
              </button>
            ) : null}
          </div>
        </header>

        <section className="nhlrost-filters-bar">
          <div className="nhlrost-filters-primary">
            <PlayerSearchModeSegmented value={searchMode} onChange={handleSearchModeChange} />

            {searchMode === PLAYER_SEARCH_MODES.TEAM_ROSTERS ? (
              <>
                <ToolbarSelect
                  id="roster-team"
                  label="Team"
                  compact
                  value={String(orgTeamId || defaultOrgId || "")}
                  onChange={handleOrgTeamChange}
                  options={orgOptions}
                />

                <LeaguePoolSegmented value={leaguePoolFilter} onChange={handleLeaguePoolChange} />
                {leaguePoolFilter === "rights" && viewingUserOrg && typeof setScreen === "function" ? (
                  <button
                    type="button"
                    className="nhlrost-sign-prospects-btn"
                    onClick={() => setScreen(SCREENS.PROSPECT_SIGNING)}
                  >
                    Sign prospects (ELC)
                  </button>
                ) : null}
              </>
            ) : null}

            <UniversalPlayerSearch franchiseState={franchiseState} />

            <ToolbarInput
              id="roster-search"
              label="Search"
              compact
              value={searchTerm}
              onChange={(event) => setSearchTerm(event.target.value)}
              placeholder="Filter this roster…"
            />

            <div className="rreg-pos" role="group" aria-label="Position group">
              {[
                ["ALL", "All"],
                ["F", "Forwards"],
                ["D", "Defence"],
                ["G", "Goalies"],
              ].map(([value, label]) => (
                <button
                  key={value}
                  type="button"
                  className={positionFilter === value ? "is-active" : ""}
                  onClick={() => setPositionFilter(value)}
                >
                  {label}
                </button>
              ))}
            </div>

            <ToolbarSelect
              id="roster-position"
              label="Slot"
              compact
              value={positionFilter}
              onChange={(event) => setPositionFilter(event.target.value)}
              options={POSITION_FILTERS}
            />

            <ToolbarSelect
              id="roster-sort"
              label="Sort"
              compact
              value={sortKey}
              onChange={(event) => setSortKey(event.target.value)}
              options={SORT_KEYS}
            />

            <div className="rreg-attr" role="group" aria-label="Attribute search">
              <ToolbarSelect
                id="roster-attr"
                label="Attribute"
                compact
                value={attrKey}
                onChange={(event) => {
                  const next = event.target.value;
                  setAttrKey(next);
                  if (next) {
                    setSortKey("attr_desc");
                    setRosterView("attributes");
                  } else if (sortKey === "attr_desc") {
                    setSortKey("overall_desc");
                  }
                }}
                options={ATTR_SEARCH_OPTIONS}
              />
              {attrKey ? (
                <label className="rreg-attr__min" htmlFor="roster-attr-min">
                  <span>{attrLabel(attrKey)} ≥</span>
                  <input
                    id="roster-attr-min"
                    type="number"
                    inputMode="numeric"
                    min="0"
                    max={attrKey === "ht" ? 215 : attrKey === "wt" ? 130 : 99}
                    value={attrMin}
                    placeholder={attrKey === "ht" ? "190" : attrKey === "wt" ? "95" : "80"}
                    onChange={(event) => setAttrMin(event.target.value)}
                  />
                </label>
              ) : null}
            </div>
          </div>
        </section>

        <RosterViewBar value={rosterView} onChange={setRosterView} />

        <section className="nhlrost-board-shell rreg-shell">
          <header className="nhlrost-board-shell__head">
            <span>
              {searchMode === PLAYER_SEARCH_MODES.NHL_LEAGUE
                ? `NHL League · ${filteredPlayers.length} players`
                : `${selectedPoolTitle} · ${filteredPlayers.length} players`}
            </span>
          </header>

          <div className="nhlrost-board-shell__body rreg-body">
            {browseSource === PLAYER_POOLS.DRAFT_CLASS ? (
              <DraftBoardTable
                players={displayPlayers}
                selectedPlayerKey={selectedPlayerKey}
                onSelectPlayer={handleSelectPlayer}
                pageOffset={useFullList ? 0 : pageStart}
              />
            ) : rosterView === "depth" ? (
              <DepthChart
                linesRoot={franchiseState?.lines}
                players={filteredPlayers}
                onSelect={(id) => {
                  const found = filteredPlayers.find((player) => String(player.id || player.player_id || player.key) === String(id));
                  if (found) handleSelectPlayer(found);
                }}
              />
            ) : (
              <RosterBoardView
                players={displayPlayers}
                selectedPlayerKey={selectedPlayerKey}
                onSelectPlayer={handleSelectPlayer}
                onOpenPlayer={handleOpenPlayer}
                showTeam={showTeamColumn}
                rightsTalk={rightsTalk}
                view={rosterView}
                deployment={deploymentMap}
                attrKey={attrKey}
              />
            )}
          </div>

          {needsPagination ? (
            <footer className="nhlrost-pagination">
              <button
                type="button"
                disabled={safeTablePage <= 0}
                onClick={() => setTablePage((page) => Math.max(0, page - 1))}
              >
                ‹ Prev
              </button>

              <div>
                {pageButtonIndices.map((pageIndex) => (
                  <button
                    type="button"
                    key={pageIndex}
                    className={pageIndex === safeTablePage ? "is-active" : ""}
                    onClick={() => setTablePage(pageIndex)}
                  >
                    {pageIndex + 1}
                  </button>
                ))}
              </div>

              <button
                type="button"
                disabled={safeTablePage >= tableTotalPages - 1}
                onClick={() => setTablePage((page) => Math.min(tableTotalPages - 1, page + 1))}
              >
                Next ›
              </button>
            </footer>
          ) : null}
        </section>

        {profileOpen && selectedPlayer ? (
          <PlayerProfileModal
            player={selectedPlayer}
            players={filteredPlayers}
            playerIndex={selectedPlayerIndex}
            onSelectPlayer={handleSelectPlayerByIndex}
            activeTab={activeTab}
            setActiveTab={setActiveTab}
            storylines={selectedStorylines}
            franchiseState={franchiseState}
            onRefresh={handleRefresh}
            onCallMeeting={handleCallMeeting}
            onClose={clearSelection}
          />
        ) : null}
      </main>

      {talkTarget?.id ? (
        <ProspectTalkModal
          playerId={talkTarget.id}
          playerName={talkTarget.name}
          onClose={() => setTalkTarget(null)}
          onChanged={(si) => {
            if (si?.player_id) setSigningInterest((prev) => ({ ...prev, [String(si.player_id)]: si }));
          }}
        />
      ) : null}

      {drawerOpen ? (
        <RosterCommandDrawer
          activeTeamLabel={activeTeamLabel}
          selectedPoolTitle={selectedPoolTitle}
          selectedPlayer={selectedPlayer}
          statsLite={statsLite}
          orgSummary={orgSummary}
          capInfo={capInfo}
          rosterWarnings={rosterWarnings}
          onClose={() => setDrawerOpen(false)}
          onNavigate={openScreen}
          canRefresh={canRefresh}
          onRefresh={handleRefresh}
        />
      ) : null}

      <GameFooter hints="↑↓ PLAYERS · ENTER PROFILE · [ ] PREV/NEXT PLAYER · ESC CLOSE · MENU" />
    </div>
  );
}
function RosterCommandDrawer({
  activeTeamLabel,
  selectedPoolTitle,
  selectedPlayer,
  statsLite,
  orgSummary,
  capInfo,
  rosterWarnings,
  onClose,
  onNavigate,
  canRefresh,
  onRefresh,
}) {
  const [tab, setTab] = useState("hub");

  return (
    <div className="nhlrost-drawer-backdrop" onMouseDown={onClose}>
      <aside className="nhlrost-drawer" onMouseDown={(event) => event.stopPropagation()}>
        <header className="nhlrost-drawer__head">
          <div>
            <p>Roster Command</p>
            <h2>{safeStr(activeTeamLabel, "Franchise")}</h2>
            <span>{selectedPoolTitle}</span>
          </div>

          <button type="button" onClick={onClose} aria-label="Close roster drawer">
            ×
          </button>
        </header>

        <nav className="nhlrost-drawer__tabs">
          <button
            type="button"
            className={tab === "hub" ? "is-active" : ""}
            onClick={() => setTab("hub")}
          >
            Hub
          </button>

          <button
            type="button"
            className={tab === "selected" ? "is-active" : ""}
            onClick={() => setTab("selected")}
          >
            Selected
          </button>

          <button
            type="button"
            className={tab === "warnings" ? "is-active" : ""}
            onClick={() => setTab("warnings")}
          >
            Warnings
          </button>

          <button
            type="button"
            className={tab === "nav" ? "is-active" : ""}
            onClick={() => setTab("nav")}
          >
            Navigation
          </button>
        </nav>

        {tab === "hub" ? (
          <div className="nhlrost-drawer__body">
            <section className="nhlrost-drawer-section">
              <h3>Roster Snapshot</h3>

              <div className="nhlrost-drawer-metric-grid">
                <article>
                  <span>Loaded</span>
                  <strong>{statsLite.count}</strong>
                </article>

                <article>
                  <span>Avg OVR</span>
                  <strong>{statsLite.avgOVR ? round1(statsLite.avgOVR) : "—"}</strong>
                </article>

                <article>
                  <span>Avg Age</span>
                  <strong>{statsLite.avgAge ? round1(statsLite.avgAge) : "—"}</strong>
                </article>

                <article>
                  <span>Avg POT</span>
                  <strong>{statsLite.avgPotential ? round0(statsLite.avgPotential) : "—"}</strong>
                </article>

                <article>
                  <span>NHL</span>
                  <strong>{orgSummary.nhl}</strong>
                </article>

                <article>
                  <span>AHL</span>
                  <strong>{orgSummary.ahl}</strong>
                </article>

                <article>
                  <span>ECHL</span>
                  <strong>{orgSummary.echl}</strong>
                </article>

                <article>
                  <span>Injured</span>
                  <strong>{statsLite.injured}</strong>
                </article>
              </div>
            </section>

            <section className="nhlrost-drawer-section">
              <h3>Cap Snapshot</h3>

              <div className="nhlrost-drawer-feed">
                <article>
                  <strong>Cap Used</strong>
                  <p>{formatMoneyMillions(capInfo.capUsed)} / {formatMoneyMillions(capInfo.capLimit)}</p>
                </article>

                <article className={capInfo.capSpace < 0 ? "is-danger" : ""}>
                  <strong>Cap Space</strong>
                  <p>
                    {capInfo.capSpace < 0
                      ? `-${formatMoneyMillions(Math.abs(capInfo.capSpace))}`
                      : formatMoneyMillions(capInfo.capSpace)}
                  </p>
                </article>

                <article>
                  <strong>NHL SPCs</strong>
                  <p>{capInfo.signedContracts} / {capInfo.contractLimit}</p>
                </article>

                <article>
                  <strong>Cap Source</strong>
                  <p>{capInfo.source}</p>
                </article>
              </div>
            </section>

            <section className="nhlrost-drawer-section">
              <h3>Roster Tools</h3>

              <div className="nhlrost-drawer-actions">
                {canRefresh ? (
                  <button type="button" onClick={onRefresh}>
                    Refresh Roster Data
                  </button>
                ) : (
                  <span>Roster refresh unavailable</span>
                )}
              </div>

              <p className="nhlrost-drawer-note">
                Transaction controls are not connected yet. This screen is currently in scouting and read-only mode.
              </p>
            </section>
          </div>
        ) : null}

        {tab === "selected" ? (
          <div className="nhlrost-drawer__body">
            {selectedPlayer ? (
              <>
                <section className="nhlrost-drawer-player">
                  <PlayerAvatar player={selectedPlayer} size="xl" />

                  <div>
                    <p>Selected Player</p>
                    <h3>{selectedPlayer.name}</h3>
                    <span>
                      {selectedPlayer.position} · {selectedPlayer.age} · {selectedPlayer.teamName}
                    </span>
                  </div>
                </section>

                <section className="nhlrost-drawer-section">
                  <h3>Player Read</h3>

                  <div className="nhlrost-drawer-metric-grid">
                    <article>
                      <span>OVR</span>
                      <strong>{selectedPlayer.ovr || "—"}</strong>
                    </article>

                    <article>
                      <span>True</span>
                      <strong>{selectedPlayer.trueOverall ? round1(selectedPlayer.trueOverall) : "—"}</strong>
                    </article>

                    <article>
                      <span>Outlook</span>
                      <strong>{developmentOutlook(selectedPlayer) || "—"}</strong>
                    </article>

                    <article>
                      <span>Age</span>
                      <strong>{selectedPlayer.age}</strong>
                    </article>

                    <article>
                      <span>Morale</span>
                      <strong>{round0(selectedPlayer.morale)}</strong>
                    </article>

                    <article>
                      <span>Fatigue</span>
                      <strong>{round0(selectedPlayer.fatigue)}</strong>
                    </article>

                    <article>
                      <span>Cap hit</span>
                      <strong>{formatMoneyMillions(selectedPlayer.contract?.capHit)}</strong>
                    </article>

                    <article>
                      <span>Asset</span>
                      <strong>{selectedPlayer.asset?.label || "—"}</strong>
                    </article>
                  </div>
                </section>

                <section className="nhlrost-drawer-section">
                  <h3>Scouting Summary</h3>
                  <p className="nhlrost-drawer-note">{selectedPlayer.note}</p>
                </section>
              </>
            ) : (
              <EmptyPanel title="No player selected" body="No player matches the current filters." />
            )}
          </div>
        ) : null}

        {tab === "warnings" ? (
          <div className="nhlrost-drawer__body">
            <section className="nhlrost-drawer-section">
              <h3>Roster Warnings</h3>

              {rosterWarnings.length ? (
                <div className="nhlrost-drawer-feed">
                  {rosterWarnings.map((warning) => (
                    <article key={warning.key} className={toneClass(warning.tone)}>
                      <strong>{warning.title}</strong>
                      <p>{warning.body}</p>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="nhlrost-drawer-note">
                  No roster warnings are active from the currently loaded roster data.
                </p>
              )}
            </section>

            <section className="nhlrost-drawer-section">
              <h3>What this screen checks</h3>

              <div className="nhlrost-drawer-feed">
                <article>
                  <strong>Active roster limit</strong>
                  <p>Compares loaded NHL active players against the 23-player active roster limit.</p>
                </article>

                <article>
                  <strong>Lineup minimums</strong>
                  <p>Checks whether the roster has enough forwards, defensemen, and goalies loaded.</p>
                </article>

                <article>
                  <strong>Injury impact</strong>
                  <p>Flags loaded players marked as injured, day-to-day, or LTIR.</p>
                </article>

                <article>
                  <strong>Cap state</strong>
                  <p>Shows over-cap status instead of hiding negative cap space.</p>
                </article>
              </div>
            </section>
          </div>
        ) : null}

        {tab === "nav" ? (
          <div className="nhlrost-drawer__body">
            <section className="nhlrost-drawer-section">
              <h3>Franchise Navigation</h3>

              <div className="nhlrost-drawer-nav-grid">
                <button type="button" onClick={() => onNavigate(SCREENS.HUB)}>
                  <strong>Hub</strong>
                  <span>Franchise command center</span>
                </button>

                <button type="button" onClick={() => onNavigate(SCREENS.CALENDAR)}>
                  <strong>Calendar</strong>
                  <span>Schedule and events</span>
                </button>

                <button type="button" onClick={() => onNavigate(SCREENS.STATS)}>
                  <strong>Stats</strong>
                  <span>League and team stats</span>
                </button>

                <button type="button" onClick={() => onNavigate(SCREENS.STORYLINES)}>
                  <strong>Storylines</strong>
                  <span>Player and league events</span>
                </button>

                <button type="button" onClick={() => onNavigate(SCREENS.DRAFT_CLASS || SCREENS.STATS)}>
                  <strong>Draft</strong>
                  <span>Draft class / scouting</span>
                </button>

                <button type="button" onClick={() => onNavigate(SCREENS.HUB)}>
                  <strong>Office</strong>
                  <span>Inbox, owner, finance</span>
                </button>
              </div>
            </section>
          </div>
        ) : null}
      </aside>
    </div>
  );
}

function RosterScreenStyles() {
  return (
    null
  );
}
