// frontend/src/components/game/CalendarScreen.js
import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import { useHistoryPage } from "../components/legacy/LivingHall";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import QuickSim from "./QuickSim";
import "./CalendarDays.css";
import { isFutureIso, simTargetLabel } from "./calendarDate";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { getTeamLogoSrc as getSharedTeamLogoSrc } from "../utils/teamLogos";
import { customArenaForTeam, customJerseyForTeam } from "../utils/clubPresentation";
import { formatFranchiseApiError } from "../services/api";
import WorldJuniorsEvent from "../events/worldJuniors/WorldJuniorsEvent";
import InternationalTournamentMenu from "../events/internationalTournament/InternationalTournamentMenu";
import { resolveWorldJuniorsPayload } from "../events/worldJuniors/wjcPayload";
import { BoxScoreModal } from "../components/dossier/ProspectVisuals";
import { TEAM_COLORS } from "../components/boxscore/BoxScoreArcade";
import {
  getBoxScore,
  getSeasonHub,
  setCbaStance,
  cbaAction,
  liveOpen,
  liveStart,
  submitStorylineChoice,
} from "../services/franchiseService";

/**
 * CalendarScreen.js
 * The season month by month: today's strip on top, the month in the middle,
 * the chosen day and the standings beside it. Styles: .cld-* in game.css.
 */

const MONTH_NAMES = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];

const WEEKDAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

const LONG_WEEKDAY_NAMES = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
];

const SCREEN_KEYS = {
  office: "office",
  calendar: "calendar",
  lineup: "lineup",
  roster: "roster",
  prospects: "prospects",
  scouting: "scouting",
  analytics: "analytics",
  finances: "finances",
  inbox: "inbox",
  settings: "settings",
  storylines_report: SCREENS.STORYLINES,
  injury_report: "injury_report",
  draft: "draft",
  standings: "standings",
  league: "league",
};

const NAV_ALIAS_TO_SCREEN = {
  [SCREEN_KEYS.office]: SCREENS.HUB,
  [SCREEN_KEYS.lineup]: SCREENS.ROSTER,
  [SCREEN_KEYS.roster]: SCREENS.ROSTER,
  [SCREEN_KEYS.scouting]: SCREENS.SCOUTING,
  [SCREEN_KEYS.analytics]: SCREENS.STATS,
  [SCREEN_KEYS.finances]: SCREENS.CAP_LEDGER,
  [SCREEN_KEYS.inbox]: SCREENS.STORYLINES,
  [SCREEN_KEYS.standings]: SCREENS.STATS,
  [SCREEN_KEYS.league]: SCREENS.STATS,
  [SCREEN_KEYS.prospects]: SCREENS.DRAFT_CLASS,
  [SCREEN_KEYS.settings]: SCREENS.SETTINGS,
  [SCREEN_KEYS.injury_report]: SCREENS.ROSTER,
  [SCREEN_KEYS.storylines_report]: SCREENS.STORYLINES,
  
};

const EMPTY_ARRAY = Object.freeze([]);
const EMPTY_OBJECT = Object.freeze({});

function hasBackendScheduleData(rootState) {
  if (!rootState || typeof rootState !== "object") return false;

  const sources = [
    rootState.schedule_upcoming,
    rootState.nhl_calendar_full,
    rootState.calendar_strip,
    rootState.schedule,
    rootState.league_schedule,
    rootState.leagueSchedule,
    rootState.games,
    rootState.calendar,
  ];

  return sources.some((src) => {
    if (Array.isArray(src) && src.length > 0) return true;
    if (src && typeof src === "object" && !Array.isArray(src) && Object.keys(src).length > 0) {
      return true;
    }
    return false;
  });
}

function filterVisibleQuickStats(stats, gp = 0) {
  return stats.filter((stat) => {
    if (stat.key === "record" && gp <= 0) return false;
    if (stat.key === "home" || stat.key === "road") {
      const rec = String(stat.value || "");
      if (rec === "0-0-0" || rec === "—") return false;
    }
    if (stat.key === "goals_for" || stat.key === "goals_against") {
      if (gp <= 0 && (stat.value === 0 || stat.value === "0" || stat.value === "—")) return false;
    }
    if (stat.key === "power_play" || stat.key === "penalty_kill") {
      if (stat.value === "—" || stat.value == null || stat.value === "") return false;
    }
    return true;
  });
}

function formatSeasonPhaseLabel(rootState) {
  const phase = String(
    rootState?.season_phase ||
      rootState?.phase ||
      rootState?.nhl_today?.phase ||
      rootState?.calendar_phase ||
      ""
  ).trim();
  if (!phase) return "";
  return phase.replace(/_/g, " ").toUpperCase();
}

const PRIORITY_ORDER = {
  CRITICAL: 0,
  HIGH: 1,
  MEDIUM: 2,
  LOW: 3,
};

const EVENT_TYPE_LABELS = {
  preseason_start: "Preseason Begins",
  preseason_finale: "Preseason Finale",
  opening_night: "Opening Night",
  home_opener: "Home Opener",
  thanksgiving_checkpoint: "Thanksgiving break",
  wjc_start: "World Juniors Begin",
  wjc_semifinals: "World Juniors Semifinals",
  wjc_final: "World Juniors Final",
  roster_freeze: "Holiday Roster Freeze",
  winter_classic: "Winter Classic",
  heritage_classic: "Heritage Classic",
  stadium_series: "Stadium Series",
  global_series: "Global Series",
  all_star_weekend: "All-Star Weekend",
  allstar_game: "All-Star Game",
  trade_deadline: "Trade Deadline",
  playoff_push: "Playoff Race Push",
  regular_season_finale: "Regular Season Finale",
  playoffs_start: "Stanley Cup Playoffs Begin",
  draft_lottery: "Draft Lottery",
  conference_finals: "Conference Finals",
  stanley_cup_final: "Stanley Cup Final",
  stanley_cup_finals: "Stanley Cup Final",
  nhl_awards: "NHL Awards",
  nhl_draft: "NHL Draft",
  free_agency: "Free Agency Opens",
  development_camp: "Development Camp",
  training_camp: "Training Camp",
  injury: "Injury Report",
  injury_report: "Injury Report",
  trade: "Trade Bulletin",
  roster_move: "Roster Move",
  waiver: "Waiver Wire",
  callup: "Call-Up",
  milestone: "Milestone Watch",
  rivalry: "Rivalry Game",
  showcase_game: "Showcase Game",
  wjc_tournament: "World Juniors",
  four_nations_tournament: "4 Nations / International Tournament",
  four_nations_faceoff: "4 Nations Face-Off",
};

const LOGO_CONTEXT = (() => {
  try {
    return require.context("../logos", false, /\.(png|jpg|jpeg|webp|svg)$/i);
  } catch (_err) {
    return null;
  }
})();

const TEAM_LOGO_NAME_OVERRIDES = {
  ANA: "Anaheim",
  ARI: "Arizona",
  BOS: "Boston",
  BUF: "Buffalo",
  CGY: "Calgary",
  CAR: "Carolina",
  CHI: "Chicago",
  COL: "Colorado",
  CBJ: "Columbus",
  DAL: "Dallas",
  DET: "Detroit",
  EDM: "Edmonton",
  FLA: "Florida",
  LAK: "Los Angeles",
  MIN: "Minnesota",
  MTL: "Montreal",
  NSH: "Nashville",
  NJD: "New Jersey",
  NYI: "NY Islanders",
  NYR: "NY Rangers",
  OTT: "Ottawa",
  PHI: "Philadelphia",
  PIT: "Pittsburgh",
  SJS: "San Jose",
  SEA: "Seattle",
  STL: "St. Louis",
  TBL: "Tampa Bay",
  TOR: "Toronto",
  VAN: "Vancouver",
  VGK: "Vegas",
  WSH: "Washington",
  WPG: "Winnipeg",
};

const TEAM_ABBR_LOGO_ALIASES = {
  WIN: "WPG",
  WPG: "WPG",
  NJ: "NJD",
  DEV: "NJD",
  LAS: "VGK",
  VEG: "VGK",
  MON: "MTL",
  CAL: "CGY",
  WAS: "WSH",
  TB: "TBL",
  SJ: "SJS",
  LA: "LAK",
  NAS: "NSH",
  CLB: "CBJ",
  ARZ: "ARI",
  UTA: "UTA",
  STL: "STL",
  ST: "STL",
};

/** Canonical NHL name / city → abbreviation (never "NEW" / "ST." / "CAL"). */
const NHL_NAME_TO_ABBR = {
  "anaheim ducks": "ANA",
  anaheim: "ANA",
  ducks: "ANA",
  "arizona coyotes": "ARI",
  arizona: "ARI",
  coyotes: "ARI",
  "boston bruins": "BOS",
  boston: "BOS",
  bruins: "BOS",
  "buffalo sabres": "BUF",
  buffalo: "BUF",
  sabres: "BUF",
  "calgary flames": "CGY",
  calgary: "CGY",
  flames: "CGY",
  "carolina hurricanes": "CAR",
  carolina: "CAR",
  hurricanes: "CAR",
  "chicago blackhawks": "CHI",
  chicago: "CHI",
  blackhawks: "CHI",
  "colorado avalanche": "COL",
  colorado: "COL",
  avalanche: "COL",
  "columbus blue jackets": "CBJ",
  columbus: "CBJ",
  "blue jackets": "CBJ",
  "dallas stars": "DAL",
  dallas: "DAL",
  stars: "DAL",
  "detroit red wings": "DET",
  detroit: "DET",
  "red wings": "DET",
  "edmonton oilers": "EDM",
  edmonton: "EDM",
  oilers: "EDM",
  "florida panthers": "FLA",
  florida: "FLA",
  panthers: "FLA",
  "los angeles kings": "LAK",
  "los angeles": "LAK",
  kings: "LAK",
  "minnesota wild": "MIN",
  minnesota: "MIN",
  wild: "MIN",
  "montreal canadiens": "MTL",
  montreal: "MTL",
  canadiens: "MTL",
  "nashville predators": "NSH",
  nashville: "NSH",
  predators: "NSH",
  "new jersey devils": "NJD",
  "new jersey": "NJD",
  devils: "NJD",
  "new york islanders": "NYI",
  islanders: "NYI",
  "ny islanders": "NYI",
  "new york rangers": "NYR",
  rangers: "NYR",
  "ny rangers": "NYR",
  "ottawa senators": "OTT",
  ottawa: "OTT",
  senators: "OTT",
  "philadelphia flyers": "PHI",
  philadelphia: "PHI",
  flyers: "PHI",
  "pittsburgh penguins": "PIT",
  pittsburgh: "PIT",
  penguins: "PIT",
  "san jose sharks": "SJS",
  "san jose": "SJS",
  sharks: "SJS",
  "seattle kraken": "SEA",
  seattle: "SEA",
  kraken: "SEA",
  "st louis blues": "STL",
  "st. louis blues": "STL",
  "st louis": "STL",
  "st. louis": "STL",
  blues: "STL",
  "tampa bay lightning": "TBL",
  "tampa bay": "TBL",
  lightning: "TBL",
  "toronto maple leafs": "TOR",
  toronto: "TOR",
  "maple leafs": "TOR",
  "utah hockey club": "UTA",
  utah: "UTA",
  "vancouver canucks": "VAN",
  vancouver: "VAN",
  canucks: "VAN",
  "vegas golden knights": "VGK",
  vegas: "VGK",
  "golden knights": "VGK",
  "washington capitals": "WSH",
  washington: "WSH",
  capitals: "WSH",
  "winnipeg jets": "WPG",
  winnipeg: "WPG",
  jets: "WPG",
};

const KNOWN_NHL_ABBRS = new Set(Object.values(NHL_NAME_TO_ABBR));

const TEAM_LOGO_MAP = (() => {
  const map = new Map();
  if (!LOGO_CONTEXT) return map;

  const keys = LOGO_CONTEXT.keys();

  keys.forEach((key) => {
    const src = LOGO_CONTEXT(key);
    const rawFile = String(key || "").replace(/^.\//, "");
    const stem = rawFile.replace(/\.[^.]+$/, "");
    const cleaned = stem.replace(/\s+\d+$/, "").trim();
    const normalized = normalizeLogoToken(cleaned);

    if (normalized && !map.has(normalized)) {
      map.set(normalized, src);
    }
  });
  return map;
})();

function normalizeLogoToken(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/&/g, "and")
    .replace(/[^a-z0-9]+/g, "")
    .trim();
}

function normalizeKey(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "_")
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_|_$/g, "");
}

function sanitizeDisplayText(value) {
  if (value === null || value === undefined) return "";

  return String(value)
    .replace(/ΓÇÖ/g, "'")
    .replace(/ΓÇ£/g, '"')
    .replace(/ΓÇ¥/g, '"')
    .replace(/ΓÇô/g, "-")
    .replace(/ΓÇö/g, "-")
    .replace(/â€™/g, "'")
    .replace(/â€œ/g, '"')
    .replace(/â€\x9d/g, '"')
    .replace(/â€"/g, "-")
    .replace(/â€˜/g, "'")
    .replace(/\uFFFD/g, "'")
    .trim();
}

const SPECIAL_EVENT_LOGO_STEMS = {
  wjc: "wjc logo",
  world_juniors: "wjc logo",
  world_junior: "wjc logo",
  wjc_tournament: "wjc logo",
  wjc_semifinals: "wjc logo",

  heritage_classic: "heritage classic",
  heritage: "heritage classic",

  four_nations: "4nationslogo",
  four_nations_faceoff: "4nationslogo",
  four_nations_tournament: "4nationslogo",
  four_nations_logo: "4nationslogo",
  "4_nations": "4nationslogo",
  "4nations": "4nationslogo",
  "4nationslogo": "4nationslogo",

  trade_deadline: "trade deadline logo",
  deadline: "trade deadline logo",
  tdk: "trade deadline logo",

  winter_classic: "winterclassic",
  winter: "winterclassic",
};

function getLogoFromContextByStem(stem) {
  if (!LOGO_CONTEXT || !stem) return null;

  const target = normalizeLogoToken(stem);
  const keys = LOGO_CONTEXT.keys();

  const matchedKey = keys.find((key) => {
    const rawFile = String(key || "").replace(/^.\//, "");
    const fileStem = rawFile.replace(/\.[^.]+$/, "");
    return normalizeLogoToken(fileStem) === target;
  });

  return matchedKey ? LOGO_CONTEXT(matchedKey) : null;
}

function getSpecialEventLogoSrc(eventOrType) {
  const event =
    eventOrType && typeof eventOrType === "object"
      ? eventOrType
      : { type: eventOrType };

  const direct =
    event.logoSrc ||
    event.logo_src ||
    event.logo ||
    event.image ||
    event.image_src ||
    event.badge ||
    event.badge_src ||
    "";

  if (direct) return direct;

  const rawType =
    event.event_type ||
    event.eventType ||
    event.kind ||
    event.type ||
    event.category ||
    event.subtype ||
    event.eventKind ||
    "";

  const key = normalizeKey(rawType);
  const compactKey = normalizeLogoToken(rawType);

  const candidateKeys = [
    key,
    compactKey,
    event.logo_key,
    event.logoKey,
    event.event_logo,
    event.eventLogo,
  ]
    .map((value) => normalizeKey(value))
    .filter(Boolean);

  for (const candidate of candidateKeys) {
    if (SPECIAL_EVENT_LOGO_STEMS[candidate]) {
      const src = getLogoFromContextByStem(SPECIAL_EVENT_LOGO_STEMS[candidate]);
      if (src) return src;
    }
  }

  if (key.includes("wjc") || key.includes("world_junior") || key.includes("world_juniors")) {
    return getLogoFromContextByStem("wjc logo");
  }

  if (key.includes("heritage")) {
    return getLogoFromContextByStem("heritage classic");
  }

  if (
    key.includes("4_nations") ||
    key.includes("4nations") ||
    key.includes("four_nations") ||
    key.includes("nations_faceoff")
  ) {
    return getLogoFromContextByStem("4nationslogo");
  }

  if (key.includes("trade_deadline") || key === "tdk" || key.includes("deadline")) {
    return getLogoFromContextByStem("trade deadline logo");
  }

  if (key.includes("winter")) {
    return getLogoFromContextByStem("winterclassic");
  }

  return null;
}


function firstNumberOrNull(...values) {
  for (const value of values) {
    if (value === null || value === undefined || value === "") continue;

    const number = Number(value);
    if (Number.isFinite(number)) return number;
  }

  return null;
}

function firstNumber(...values) {
  const found = firstNumberOrNull(...values);
  return found === null ? 0 : found;
}

function safeNumber(value, fallback = "—") {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;

  if (Math.abs(number) >= 1000) {
    return number.toLocaleString();
  }

  return number;
}



function normalizeArrayMerged(...values) {
  const output = [];

  values.forEach((value) => {
    if (Array.isArray(value)) {
      output.push(...value);
      return;
    }

    if (value && typeof value === "object") {
      if (Array.isArray(value.items)) output.push(...value.items);
      if (Array.isArray(value.data)) output.push(...value.data);
      if (Array.isArray(value.results)) output.push(...value.results);
      if (Array.isArray(value.rows)) output.push(...value.rows);
      if (Array.isArray(value.games)) output.push(...value.games);
      if (Array.isArray(value.events)) output.push(...value.events);
    }
  });

  return output;
}

function dedupeByStableKey(rows, keyBuilder) {
  const seen = new Set();
  const output = [];

  rows.forEach((row, index) => {
    const key = keyBuilder(row, index);
    if (!key || seen.has(key)) return;
    seen.add(key);
    output.push(row);
  });

  return output;
}

function getSpecialEventDefaultTitle(type) {
  const key = normalizeKey(type);

  if (EVENT_TYPE_LABELS[key]) return EVENT_TYPE_LABELS[key];

  if (key.includes("intl_olympics")) return "Winter Olympics";
  if (key.includes("intl_four_nations")) return "4 Nations Face-Off";
  if (key.includes("intl_world_cup")) return "World Cup of Hockey";
  if (key.includes("intl_worlds")) return "IIHF World Championship";
  if (key.includes("injury")) return "Injury Report";
  if (key.includes("trade_deadline")) return "Trade Deadline";
  if (key.includes("trade")) return "Trade Bulletin";
  if (key.includes("callup") || key.includes("call_up")) return "Call-Up";
  if (key.includes("waiver")) return "Waiver Wire";
  if (key.includes("roster")) return "Roster Move";
  if (key.includes("milestone")) return "Milestone Watch";
  if (key.includes("playoff")) return "Playoff Race Update";
  if (key.includes("stanley")) return "Stanley Cup Update";
  if (key.includes("draft")) return "Draft Update";
  if (key.includes("all_star") || key.includes("allstar")) return "All-Star Event";
  if (key.includes("winter")) return "Winter Classic";
  if (key.includes("heritage")) return "Heritage Classic";
  if (key.includes("stadium")) return "Stadium Series";
  if (key.includes("wjc") || key.includes("world_junior")) return "World Juniors";
  if (key.includes("free_agency")) return "Free Agency Opens";
  if (key.includes("rivalry")) return "Rivalry Night";
  if (key.includes("showcase")) return "Showcase Event";

  return "League Event";
}

function getSpecialEventIcon(type) {
  const key = normalizeKey(type);

  if (key.includes("trade_deadline")) return "◷";
  if (key.includes("trade")) return "⇄";
  if (key.includes("draft_lottery")) return "⊙";
  if (key.includes("draft")) return "◈";
  if (key.includes("all_star") || key.includes("allstar")) return "★";
  if (key.includes("winter")) return "❄";
  if (key.includes("heritage") || key.includes("stadium")) return "▤";
  if (key.includes("intl_")) return "◎";
  if (key.includes("wjc") || key.includes("world")) return "⊕";
  if (key.includes("playoff") || key.includes("stanley")) return "❖";
  if (key.includes("free_agency")) return "$";
  if (key.includes("injury")) return "✚";
  if (key.includes("rivalry")) return "⚔";
  if (key.includes("milestone")) return "★";
  if (key.includes("waiver")) return "↕";
  if (key.includes("callup") || key.includes("call_up")) return "↑";
  if (key.includes("roster")) return "⇅";
  if (key.includes("opening")) return "◉";
  if (key.includes("finale")) return "◌";
  if (key.includes("camp")) return "⌁";
  if (key.includes("award")) return "♛";
  if (key.includes("showcase")) return "◆";

  return "◆";
}

function getSpecialEventPriority(type, explicitPriority) {
  const explicit = String(explicitPriority || "").toUpperCase();
  if (["CRITICAL", "HIGH", "MEDIUM", "LOW"].includes(explicit)) return explicit;

  const key = normalizeKey(type);

  if (
    key.includes("trade_deadline") ||
    key.includes("playoffs_start") ||
    key.includes("stanley") ||
    key.includes("draft_lottery") ||
    key.includes("nhl_draft") ||
    key.includes("free_agency")
  ) {
    return "CRITICAL";
  }

  if (
    key.includes("winter") ||
    key.includes("heritage") ||
    key.includes("stadium") ||
    key.includes("all_star") ||
    key.includes("allstar") ||
    key.includes("wjc") ||
    key.includes("world_junior") ||
    key.includes("injury")
  ) {
    return "HIGH";
  }

  if (
    key.includes("trade") ||
    key.includes("milestone") ||
    key.includes("roster") ||
    key.includes("waiver") ||
    key.includes("callup") ||
    key.includes("rivalry")
  ) {
    return "MEDIUM";
  }

  return "LOW";
}

function getSpecialEventTone(type, priority) {
  const key = normalizeKey(type);
  const p = String(priority || "").toUpperCase();

  if (p === "CRITICAL") return "critical";
  if (key.includes("injury")) return "medical";
  if (key.includes("trade")) return "trade";
  if (key.includes("draft")) return "draft";
  if (key.includes("playoff") || key.includes("stanley")) return "playoff";
  if (key.includes("all_star") || key.includes("allstar")) return "star";
  if (key.includes("winter") || key.includes("heritage") || key.includes("stadium")) return "showcase";
  if (key.includes("wjc") || key.includes("world") || key.includes("intl_")) return "international";
  if (key.includes("milestone")) return "milestone";

  return p === "HIGH" ? "important" : "league";
}

function getWorldJuniorsEventPayload(franchiseState) {
  const resolved = resolveWorldJuniorsPayload(franchiseState, null);
  if (resolved.hasData && resolved.raw) return resolved.raw;
  return EMPTY_OBJECT;
}

function isInternationalCalendarEvent(event) {
  if (!event || typeof event !== "object") return false;
  const type = normalizeKey(event.type || event.kind || event.event_type || event.eventType || "");
  const id = normalizeKey(event.id || event.event_id || "");
  return type.includes("intl_") || id.includes("olympics_") || id.includes("four_nations_") || id.includes("world_cup_") || id.includes("worlds_");
}

function isWorldJuniorsCalendarEvent(event) {
  if (!event || typeof event !== "object") return false;

  const type = normalizeKey(
    event.type || event.kind || event.event_type || event.eventType || event.category || ""
  );
  const id = normalizeKey(event.id || event.event_id || event.eventId || "");

  return (
    type.includes("wjc") ||
    type.includes("world_junior") ||
    type.includes("world_juniors") ||
    id.includes("wjc") ||
    id.includes("world_junior")
  );
}

function isWorldJuniorsWindowActive(franchiseState) {
  if (findPendingWjcPopup(franchiseState)) return true;
  const wjc = getWorldJuniorsEventPayload(franchiseState);
  const status = normalizeKey(
    wjc?.status || wjc?.tournament_status || wjc?.phase || wjc?.wjc_phase || ""
  );

  // "complete" must not count as the live window — after year rollover a stale
  // finished tournament was reopening the WJC desk on every calendar sim.
  return status === "active" || status === "live";
}

function findPendingWjcPopup(franchiseState) {
  const pops = normalizeArrayMerged(
    franchiseState?.pending_ui_popups,
    franchiseState?.pendingUiPopups
  );

  return (
    pops.find(
      (pop) =>
        pop &&
        (pop.kind === "wjc_tournament" || pop.wjc_live === true || pop.wjc_phase)
    ) || null
  );
}


function isPlayoffReady(franchiseState) {
  const phase = String(
    franchiseState?.season_phase || franchiseState?.phase || ""
  ).toLowerCase();
  return phase === "playoff_ready" || Boolean(franchiseState?.flags?.can_enter_playoffs);
}

function isPlayoffsStartCalendarEvent(event) {
  if (!event || typeof event !== "object") return false;
  const type = normalizeKey(
    event.type || event.kind || event.event_type || event.eventType || event.category || ""
  );
  const id = normalizeKey(event.id || event.event_id || event.eventId || "");
  return (
    type.includes("playoffs_start") ||
    type.includes("playoff_start") ||
    id.includes("playoffs_start") ||
    id.includes("playoff_start")
  );
}

function findPendingPlayoffPopup(franchiseState) {
  const pops = normalizeArrayMerged(
    franchiseState?.pending_ui_popups,
    franchiseState?.pendingUiPopups
  );

  return pops.find((pop) => pop && pop.kind === "playoff_start") || null;
}

function isDateInWorldJuniorsWindow(iso, seasonYear) {
  if (!iso || !seasonYear) return false;

  try {
    const [y, m, d] = iso.split("-").map((part) => Number(part));
    const dt = new Date(y, m - 1, d);
    const sy = Number(seasonYear);

    if (dt.getMonth() === 11 && dt.getDate() >= 26 && dt.getFullYear() === sy) return true;
    if (dt.getMonth() === 0 && dt.getDate() <= 5 && dt.getFullYear() === sy + 1) return true;
  } catch {
    return false;
  }

  return false;
}

function normalizeCalendarSpecialEvent(event, index = 0) {
  if (typeof event === "string") {
    return {
      id: `special-event-string-${index}`,
      date: "",
      title: event,
      headline: event,
      type: "league_event",
      priority: "MEDIUM",
      description: "",
      icon: "◆",
      logoSrc: null,
      tone: "league",
      raw: event,
    };
  }

  if (!event || typeof event !== "object") {
    return {
      id: `special-event-empty-${index}`,
      date: "",
      title: "League Event",
      headline: "League Event",
      type: "league_event",
      priority: "LOW",
      description: "",
      icon: "◆",
      logoSrc: null,
      tone: "league",
      raw: event,
    };
  }

  const type = normalizeKey(
    event.event_type ||
      event.eventType ||
      event.kind ||
      event.type ||
      event.category ||
      event.subtype ||
      event.eventKind ||
      "league_event"
  );

  const date =
    event.calendar_iso ||
    event.calendarIso ||
    event.date ||
    event.event_date ||
    event.eventDate ||
    event.start_date ||
    event.startDate ||
    event.day ||
    event.iso ||
    "";

  const title = sanitizeDisplayText(
    event.title ||
      event.headline ||
      event.name ||
      event.summary ||
      event.label ||
      event.subject ||
      getSpecialEventDefaultTitle(type)
  );

  const description = sanitizeDisplayText(
    event.description ||
      event.details ||
      event.body ||
      event.message ||
      event.text ||
      event.effect_summary ||
      event.summary ||
      ""
  );

  const priority = getSpecialEventPriority(type, event.priority || event.importance || event.severity);

  const id =
    event.id ||
    event.event_id ||
    event.eventId ||
    event.storyline_id ||
    event.storylineId ||
    event.notification_id ||
    event.notificationId ||
    `${type}-${toISODate(date) || "no-date"}-${index}`;

  return {
    ...event,
    id,
    date,
    title,
    headline: sanitizeDisplayText(event.headline || title),
    type,
    priority,
    description,
    icon: event.icon || getSpecialEventIcon(type),
    logoSrc: getSpecialEventLogoSrc({
      ...event,
      type,
    }),
    tone: event.tone || getSpecialEventTone(type, priority),
    effects: event.effects || EMPTY_OBJECT,
    effect_summary: event.effect_summary || event.effectSummary || "",
    team_id: event.team_id || event.teamId || event.team || "",
    player_id: event.player_id || event.playerId || "",
    player_name: event.player_name || event.playerName || event.player || "",
  };
}

function pickInjuryGamesRemaining(inj) {
  if (!inj || typeof inj !== "object") return 0;

  const keys = ["games_remaining", "injury_games_remaining", "days_remaining", "gamesRemaining"];

  for (let i = 0; i < keys.length; i += 1) {
    const n = Number(inj[keys[i]]);
    if (Number.isFinite(n) && n >= 0) return Math.floor(n);
  }

  return 0;
}

function normalizeInjuryRowForUi(inj, idx) {
  const gamesRemaining = pickInjuryGamesRemaining(inj);
  const teamAbbr = inj?.team_abbr || inj?.team_abbrev || inj?.teamAbbr || "";
  const teamId = inj?.team_id || inj?.teamId || inj?.team || "";
  const status = inj?.status || inj?.injury_status || inj?.health_status || "—";
  const injuryLabel =
    inj?.injury ||
    inj?.description ||
    inj?.injury_type ||
    inj?.injuryType ||
    inj?.tier ||
    inj?.severity ||
    "Injury";

  const returnText =
    inj?.return_estimate ||
    inj?.returnEstimate ||
    inj?.return_date ||
    inj?.returnDate ||
    (gamesRemaining > 0 ? `In ${gamesRemaining} games` : "") ||
    "";

  const duration = inj?.duration || (gamesRemaining > 0 ? `${gamesRemaining} games` : "");

  let severity = inj?.severity || inj?.tier || inj?.injury_type || inj?.injuryType || "—";
  if (severity === injuryLabel) {
    severity = "—";
  }

  return {
    id: inj?.id || inj?.injury_id || inj?.injuryId || `inj-fallback-${idx}`,
    player: inj?.player_name || inj?.playerName || inj?.player || inj?.name || "Player",
    playerName: inj?.player_name || inj?.playerName || inj?.player || inj?.name || "Player",
    tier: inj?.tier || inj?.severity || inj?.injury_type || inj?.injuryType || "—",
    games: gamesRemaining,
    gamesRemaining,
    date: inj?.calendar_iso || inj?.calendarIso || inj?.date || inj?.return_date || inj?.returnDate || "",
    returnText,
    status,
    injuryLabel,
    description: inj?.description || "",
    teamAbbr,
    teamId,
    position: inj?.position || inj?.pos || "—",
    severity,
    duration,
    raw: inj,
  };
}


/* f091: a tile has room for a few words — put the distinctive ones first
   ("WJC Final", not "World Junior Championship…"). The full title stays in the tooltip/detail. */
const EVENT_TITLE_SHORTHAND = [
  [/world junior(s| championship)?/i, "WJC"],
  [/iihf world championship/i, "Worlds"],
  [/stanley cup (final|playoffs)/i, "Cup $1"],
  [/nhl entry draft/i, "Draft"],
  [/trade deadline/i, "Deadline"],
  [/all-star (weekend|game|break)/i, "All-Star"],
  [/4 nations face-off/i, "4 Nations"],
  [/world cup of hockey/i, "World Cup"],
  [/winter olympics?/i, "Olympics"],
  [/^nhl\s+/i, ""],
];
function isSmallEvent(event) {
  const type = String(event?.type || "");
  return type === "injury_report" || type === "storyline" || /^(on this day|injury report)/i.test(String(event?.title || ""));
}
function shortEventTitle(title) {
  let t = String(title || "").trim();
  EVENT_TITLE_SHORTHAND.forEach(([re, to]) => { t = t.replace(re, to); });
  return t.replace(/\s{2,}/g, " ").replace(/^[\s:·-]+/, "").trim() || String(title || "");
}


/* What an event changed, in plain words. Anything not listed is the game's own bookkeeping. */
const EVENT_EFFECT_LABELS = {
  team_morale: "Team morale",
  player_morale: "Player morale",
  player_confidence: "Player confidence",
  goalie_confidence: "Goalie confidence",
  fan_confidence: "Fan confidence",
  development_confidence: "Development",
  media_pressure: "Media pressure",
  trade_market_heat: "Trade interest",
  gm_trust: "Trust in you",
  coach_trust: "Trust in the coach",
  coach_security: "Coach's job security",
  headline: "What happened",
  promise_how_to: "To keep your promise",
};
function readableEventEffects(effects) {
  if (!effects || typeof effects !== "object") return [];
  const rows = [];
  const missed = Math.abs(Number(effects.availability_games_delta) || 0);
  if (missed) rows.push(["Games missed", String(missed)]);
  Object.entries(EVENT_EFFECT_LABELS).forEach(([key, label]) => {
    const value = effects[key];
    if (typeof value === "string" && value.trim()) rows.push([label, sanitizeDisplayText(value)]);
    else if (typeof value === "number" && value) rows.push([label, `${value > 0 ? "+" : ""}${Math.round(value * 10) / 10}`]);
  });
  return rows;
}

function SpecialEventDetailsModal({ event, dateLabel, onClose, onOpenWorldJuniors, onOpenPlayoffs, onOpenInternational }) {
  if (!event) return null;

  const effects = readableEventEffects(event.effects);
  const eventTeam = event.team_name || event.team_abbr || (/[a-z]/i.test(String(event.team_id || "")) ? event.team_id : "");
  const logoSrc = event.logoSrc || getSpecialEventLogoSrc(event);

  const lead = String(event.priority || "").toUpperCase() === "CRITICAL" ? "Key date" : "League event";
  return (
    <div className="cld-shade" onMouseDown={onClose} role="presentation">
      <div className="cld-pop" onMouseDown={(press) => press.stopPropagation()} role="dialog" aria-modal="true" aria-labelledby="cld-event-name">
        <header>
          {logoSrc ? <img src={logoSrc} alt="" /> : null}
          <div>
            <p>{lead}, {dateLabel || formatLongDate(event.date)}</p>
            <h2 id="cld-event-name">{sanitizeDisplayText(event.title) || "League event"}</h2>
          </div>
          <button type="button" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <div className="cld-pop__body">
          {event.description ? <p>{sanitizeDisplayText(event.description)}</p> : null}
          {event.effect_summary ? <p>{sanitizeDisplayText(event.effect_summary)}</p> : null}
          {event.player_name || eventTeam || effects.length ? (
            <dl>
              {event.player_name ? <div><dt>Player</dt><dd>{event.player_name}</dd></div> : null}
              {eventTeam ? <div><dt>Team</dt><dd>{eventTeam}</dd></div> : null}
              {effects.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
            </dl>
          ) : null}
          {onOpenWorldJuniors || onOpenInternational || onOpenPlayoffs ? (
            <footer>
              {onOpenWorldJuniors ? <button type="button" className="cld-go" onClick={onOpenWorldJuniors}>Open World Juniors</button> : null}
              {onOpenInternational ? <button type="button" className="cld-go" onClick={onOpenInternational}>Open tournament</button> : null}
              {onOpenPlayoffs ? <button type="button" className="cld-go" onClick={onOpenPlayoffs}>Enter playoffs</button> : null}
            </footer>
          ) : null}
        </div>
      </div>
    </div>
  );
}
function InjuryReportFullModal({ injuries, userTeamId, activeTeam, onClose }) {
  const activeInjuries = (injuries || []).filter((row) => {
    if (row.gamesRemaining > 0) return true;
    const status = String(row.status || "").trim();
    if (!status || status === "—") return false;
    const lower = status.toLowerCase();
    return lower !== "recovered" && lower !== "cleared";
  });

  const leagueCount = activeInjuries.length;

  const userCount = activeInjuries.filter((row) => {
    if (!row.teamId) return false;
    if (activeTeam && isSameTeamIdentifier(row.teamId, activeTeam)) return true;
    return String(row.teamId || "").toLowerCase() === String(userTeamId || "").toLowerCase();
  }).length;

  const mine = (row) => Boolean(row.teamId) && ((activeTeam && isSameTeamIdentifier(row.teamId, activeTeam)) || String(row.teamId).toLowerCase() === String(userTeamId || "").toLowerCase());
  const rows = [...activeInjuries].sort((a, b) => Number(mine(b)) - Number(mine(a)));
  return (
    <div className="cld-shade" onMouseDown={onClose} role="presentation">
      <div className="cld-pop is-wide" onMouseDown={(event) => event.stopPropagation()} role="dialog" aria-modal="true" aria-labelledby="cld-injury-name">
        <header>
          <div>
            <p>{userCount} on your club, {leagueCount} across the league</p>
            <h2 id="cld-injury-name">Injury report</h2>
          </div>
          <button type="button" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <div className="cld-pop__body">
          {rows.length ? (
            <table>
              <thead><tr><th>Player</th><th>Team</th><th>Pos</th><th>Injury</th><th>Status</th><th>Games left</th><th>Back</th></tr></thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id} className={mine(row) ? "is-me" : ""}>
                    <td>{row.playerName}</td>
                    <td>{row.teamAbbr || row.teamId || ""}</td>
                    <td>{row.position === "—" ? "" : row.position}</td>
                    <td>{row.injuryLabel}{row.severity && row.severity !== "—" ? `, ${row.severity}` : ""}</td>
                    <td>{row.status === "—" ? "" : row.status}</td>
                    <td>{row.gamesRemaining || ""}</td>
                    <td>{row.returnText || row.date || ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : <p>Nobody in the league is hurt right now.</p>}
        </div>
      </div>
    </div>
  );
}

function CalendarScreen(props = {}) {
  const gameUI = useGameUI();

  const {
    franchiseState = gameUI?.franchiseState,
    state = null,
    gameState = null,
    data = null,
    
    
    setScreen = gameUI?.setScreen,
    navigate = null,
    onNavigate = null,
    selectedTeamId,
    teamId,
    gmTeamId,
    hydrateFranchiseHeavyState = gameUI?.hydrateFranchiseHeavyState,
    hydrateFranchiseNarrative = gameUI?.hydrateFranchiseNarrative,
  } = props;

  useEffect(() => {
    hydrateFranchiseNarrative?.();
  }, [hydrateFranchiseNarrative]);

  const fullCalendarKeyRef = useRef("");
  useEffect(() => {
    if (typeof hydrateFranchiseHeavyState !== "function") return undefined;
    const leanCalendar = franchiseState?.nhl_calendar_full;
    // The advance payload only carries a near-today window (21 days back, 14 ahead).
    // That is not the season: fetch the full calendar once per day/session.
    const hasFullSeason = franchiseState?.nhl_calendar_full_complete === true && Array.isArray(leanCalendar) && leanCalendar.length > 0;
    if (hasFullSeason) return undefined;
    const key = `${franchiseState?.session_id || ""}:${franchiseState?.calendar_cursor ?? ""}`;
    if (fullCalendarKeyRef.current === key) return undefined;
    fullCalendarKeyRef.current = key;
    let cancelled = false;
    (async () => {
      try {
        await hydrateFranchiseHeavyState({ includeNhlCalendarFull: true, includeRosterBrowser: false, includeDraftClassRankings: false, includeDraftClassHud: false });
      } catch {
        if (!cancelled) {
          // Calendar falls back to lean window from franchise state.
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [hydrateFranchiseHeavyState, franchiseState?.session_id, franchiseState?.nhl_calendar_full]);

  const rootState = useMemo(() => {
    return franchiseState || state || gameState || data || EMPTY_OBJECT;
  }, [franchiseState, state, gameState, data]);

  const controlledTeamId = useMemo(() => {
    return (
      selectedTeamId ||
      teamId ||
      gmTeamId ||
      rootState?.user_team_id ||
      rootState?.selected_team_id ||
      rootState?.controlled_team_id ||
      rootState?.gm_team_id ||
      rootState?.team_id ||
      rootState?.team?.id ||
      rootState?.team?.team_id ||
      rootState?.team?.abbr ||
      rootState?.team?.abbreviation ||
      null
    );
  }, [selectedTeamId, teamId, gmTeamId, rootState]);

  const normalized = useMemo(() => {
    return normalizeFranchiseState(rootState, controlledTeamId);
  }, [rootState, controlledTeamId]);

  const {
    currentDate,
    activeTeam,
    allTeams,
    games,
    standings,
    leagueEvents,
    injuries,
    
    statsCentral,
    inbox,
  } = normalized;

  const [viewDate, setViewDate] = useState(() => {
    return toDateObject(currentDate) || new Date();
  });

  const [selectedDateISO, setSelectedDateISO] = useState(() => {
    return toISODate(currentDate || new Date());
  });

  const [showOnlyTeamGames, setShowOnlyTeamGames] = useState(() => {
    try {
      const stored = localStorage.getItem("nhlcal:showOnlyTeamGames");
      return stored !== null ? stored === "true" : true;
    } catch {
      return true;
    }
  });
  const [boxScoreId, setBoxScoreId] = useState("");
  const [injuryReportOpen, setInjuryReportOpen] = useState(false);
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [choiceBusyId, setChoiceBusyId] = useState("");
  const [choiceError, setChoiceError] = useState("");
  const [advanceBlockedMessage, setAdvanceBlockedMessage] = useState("");
  const [advanceErrorMessage, setAdvanceErrorMessage] = useState("");
  const [quickGame, setQuickGame] = useState(null);
  const [openingGame, setOpeningGame] = useState(false);
  const openingRef = useRef(false);
  const [liveOpenId, setLiveOpenId] = useState(null);
  const [simStopNotice, setSimStopNotice] = useState("");
  const [worldJuniorsMenuOpen, setWorldJuniorsMenuOpen] = useState(false);
  const [intlMenuOpen, setIntlMenuOpen] = useState(false);
  const [intlInitialId, setIntlInitialId] = useState("");
  const [wjcMenuSnapshot, setWjcMenuSnapshot] = useState(null);

  const calendarRootRef = useRef(null);
  const isAdvancing = Boolean(gameUI?.advancing);
  const lineupGaps = useMemo(() => {
    const flags = rootState?.flags || {};
    const raw = flags.lineup_gaps || flags.lineupGaps || [];
    return Array.isArray(raw) ? raw.filter(Boolean) : [];
  }, [rootState]);

  const worldJuniorsEventData = useMemo(() => getWorldJuniorsEventPayload(rootState), [rootState]);

  const worldJuniorsWindowOpen = useMemo(() => {
    return (
      isWorldJuniorsWindowActive(rootState) ||
      isDateInWorldJuniorsWindow(toISODate(currentDate), rootState?.season_year || rootState?.seasonYear)
    );
  }, [rootState, currentDate]);

  useEffect(() => {
    const state = gameUI?.franchiseState || rootState;
    if (!isPlayoffReady(state)) return;
    if (findPendingPlayoffPopup(state) || state?.playoffs_generated) {
      gameUI?.openFranchiseEvent?.();
    }
  }, [gameUI?.franchiseState, rootState, gameUI]);

  useEffect(() => {
    const nextDate = toDateObject(currentDate);
    if (!nextDate) return;

    setViewDate((previous) => {
      if (previous.getFullYear() === nextDate.getFullYear() && previous.getMonth() === nextDate.getMonth()) {
        return previous;
      }

      return nextDate;
    });

    setSelectedDateISO(toISODate(nextDate));
  }, [currentDate]);

  useEffect(() => {
    let cancelled = false;
  const poll = () => {
      liveOpen()
        .then((data) => {
          if (!cancelled) setLiveOpenId(data?.open ? data.live_id : null);
        })
        .catch(() => {
          if (!cancelled) setLiveOpenId(null);
        });
    };
    poll();
    const id = setInterval(poll, 12000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [currentDate, isAdvancing]);

  useEffect(() => {
    try {
      localStorage.setItem("nhlcal:showOnlyTeamGames", String(showOnlyTeamGames));
    } catch {
      /* localStorage unavailable */
    }
  }, [showOnlyTeamGames]);


  const monthGrid = useMemo(() => {
    return buildMonthGrid(viewDate);
  }, [viewDate]);

  const gamesByDate = useMemo(() => {
    const grouped = new Map();

    games.forEach((game) => {
      const iso = toISODate(game.date);
      if (!iso) return;

      if (!grouped.has(iso)) grouped.set(iso, []);
      grouped.get(iso).push(game);
    });

    grouped.forEach((list) => {
      list.sort((a, b) => {
        const aTeamGame = isTeamGame(a, activeTeam);
        const bTeamGame = isTeamGame(b, activeTeam);

        if (aTeamGame && !bTeamGame) return -1;
        if (!aTeamGame && bTeamGame) return 1;

        return String(a.time || "").localeCompare(String(b.time || ""));
      });
    });

    return grouped;
  }, [games, activeTeam]);

  const injuryUiRows = useMemo(() => {
    const raw = Array.isArray(injuries) ? injuries : EMPTY_ARRAY;
    return raw.map((inj, i) => normalizeInjuryRowForUi(inj, i));
  }, [injuries]);

  const calendarSpecialEvents = useMemo(() => {
    // Backend is now the source of truth.
    // Prefer calendar_events first so injuries/trades/storylines do not get duplicated.
    const anchorEvents = normalizeArrayMerged(
      rootState.season_anchor_events,
      rootState.seasonAnchorEvents
    );

    const canonicalEvents = normalizeArrayMerged(
      rootState.calendar_events,
      rootState.calendarEvents,
      anchorEvents
    );
  
    const fallbackEvents = canonicalEvents.length
      ? []
      : normalizeArrayMerged(
          rootState.special_events,
          rootState.specialEvents,
          rootState.league_events,
          rootState.leagueEvents,
          rootState.showcase_events,
          rootState.showcaseEvents,
          rootState.news_events,
          rootState.newsEvents
        );
  
    const normalizedRows = [...canonicalEvents, ...fallbackEvents]
      .map((event, index) => normalizeCalendarSpecialEvent(event, index))
      .filter((event) => toISODate(event.date));
  
    return dedupeByStableKey(normalizedRows, (event, index) => {
      const date = toISODate(event.date);
      const id = String(event.id || event.event_id || event.eventId || "").trim();
  
      if (id) return `${date}|${id}`;
  
      const team = String(event.team_id || event.teamId || "").trim();
      const player = String(event.player_id || event.playerId || event.player_name || "").trim();
      const type = String(event.type || event.kind || "league_event").trim();
      const headline = String(event.headline || event.title || "").trim();
  
      return `${date}|${type}|${team}|${player}|${headline}|${index}`;
    });
  }, [rootState]);

  const history=useHistoryPage(quickGame?null:"pulse",undefined,undefined,String(currentDate));
  const specialEventsByDate = useMemo(() => {
    const grouped = new Map();

    const extras=(history?.ceremonies || []).map(c=>({type:"legacy",date:c.iso,title:c.kind+" · "+c.name,priority:"HIGH",description:(c.guests || []).join(", ")}));
    (history?.today || []).forEach(x=>extras.push({type:"legacy",date:toISODate(currentDate),title:"On this day · "+(x.payload.headline || String(x.type || "").replace(/_/g, " ")),description:x.iso}));
    [...calendarSpecialEvents,...extras].forEach((event) => {
      const iso = toISODate(event.date);
      if (!iso) return;

      if (!grouped.has(iso)) grouped.set(iso, []);
      const rows = grouped.get(iso);
      if (!rows.some((row) => row.title === event.title && row.type === event.type)) rows.push(event);
    });

    grouped.forEach((rows) => {
      rows.sort((a, b) => {
        const ap = PRIORITY_ORDER[String(a.priority || "MEDIUM").toUpperCase()] ?? 2;
        const bp = PRIORITY_ORDER[String(b.priority || "MEDIUM").toUpperCase()] ?? 2;

        if (ap !== bp) return ap - bp;

        const at = String(a.type || "");
        const bt = String(b.type || "");

        if (at !== bt) return at.localeCompare(bt);

        return String(a.title || "").localeCompare(String(b.title || ""));
      });
    });

    return grouped;
  }, [calendarSpecialEvents,history,currentDate]);

  const userTeamGameByDate = useMemo(() => {
    const out = new Map();

    gamesByDate.forEach((rows, iso) => {
      const game = (rows || []).find((x) => isTeamGame(x, activeTeam));
      if (game) out.set(iso, game);
    });

    return out;
  }, [gamesByDate, activeTeam]);

  // Road trips / homestands as runs, back-to-backs, and the month's record.
  const teamSchedule = useMemo(() => {
    const dates = [...userTeamGameByDate.keys()].sort();
    const byIso = new Map();
    const dayMs = 86400000;
    const toTime = (iso) => new Date(`${iso}T12:00:00`).getTime();
    let runStart = 0;
    for (let i = 0; i <= dates.length; i += 1) {
      const type = i < dates.length ? (isHomeGame(userTeamGameByDate.get(dates[i]), activeTeam) ? "home" : "away") : null;
      const prevType = i > 0 ? (isHomeGame(userTeamGameByDate.get(dates[i - 1]), activeTeam) ? "home" : "away") : null;
      if (i === dates.length || (i > 0 && type !== prevType)) {
        const length = i - runStart;
        for (let k = runStart; k < i; k += 1) {
          byIso.set(dates[k], { ...(byIso.get(dates[k]) || {}), type: prevType, runStart: k === runStart, runLength: length });
        }
        runStart = i;
      }
      if (i < dates.length && i > 0 && Math.round((toTime(dates[i]) - toTime(dates[i - 1])) / dayMs) === 1) {
        byIso.set(dates[i], { ...(byIso.get(dates[i]) || {}), b2b: true });
      }
    }
    const laneByIso = new Map();
    let from = 0;
    for (let i = 0; i < dates.length; i += 1) {
      const type = byIso.get(dates[i])?.type;
      if (i + 1 < dates.length && byIso.get(dates[i + 1])?.type === type) continue;
      const day = toDateObject(dates[from]);
      const last = toDateObject(dates[i]);
      while (day && last && day <= last) {
        laneByIso.set(toISODate(day), type);
        day.setDate(day.getDate() + 1);
      }
      from = i + 1;
    }
    const monthPrefix = `${viewDate.getFullYear()}-${String(viewDate.getMonth() + 1).padStart(2, "0")}`;
    const rec = { W: 0, L: 0, OTL: 0 };
    const monthResults = [];
    let played = 0;
    dates.forEach((iso) => {
      const game = userTeamGameByDate.get(iso);
      if (!isCompletedGame(game)) return;
      played += 1;
      if (!iso.startsWith(monthPrefix)) return;
      const r = String(getGameResult(game, activeTeam) || "").toUpperCase();
      const key = r.startsWith("W") ? "W" : r.startsWith("OT") || r.startsWith("SO") ? "OTL" : "L";
      rec[key] += 1;
      monthResults.push(key);
    });
    let streak = "";
    if (monthResults.length) {
      const last = monthResults[monthResults.length - 1];
      let n = 0;
      for (let i = monthResults.length - 1; i >= 0 && monthResults[i] === last; i -= 1) n += 1;
      streak = `${last === "OTL" ? "OT" : last}${n}`;
    }
    return {
      byIso,
      laneByIso,
      monthRecord: monthResults.length ? `${rec.W}-${rec.L}-${rec.OTL}` : "",
      streak,
      played,
      remaining: Math.max(0, dates.length - played),
    };
  }, [userTeamGameByDate, activeTeam, viewDate]);

  const selectedDayGamesRaw = useMemo(() => {
    return gamesByDate.get(selectedDateISO) || EMPTY_ARRAY;
  }, [gamesByDate, selectedDateISO]);

  const selectedDayEvents = useMemo(() => {
    return specialEventsByDate.get(selectedDateISO) || EMPTY_ARRAY;
  }, [specialEventsByDate, selectedDateISO]);


  const selectedTeamGame = useMemo(() => {
    const userGame = selectedDayGamesRaw.find((game) => isTeamGame(game, activeTeam));
    if (userGame) return userGame;
    return selectedDayGamesRaw[0] || null;
  }, [selectedDayGamesRaw, activeTeam]);

  const selectedPreviewIsUserGame = useMemo(() => {
    return Boolean(selectedTeamGame && isTeamGame(selectedTeamGame, activeTeam));
  }, [selectedTeamGame, activeTeam]);


  const todayTeamGame = useMemo(() => {
    const todayISO = toISODate(currentDate || new Date());
    const todayGames = gamesByDate.get(todayISO) || EMPTY_ARRAY;

    return todayGames.find((game) => isTeamGame(game, activeTeam)) || todayGames[0] || null;
  }, [gamesByDate, currentDate, activeTeam]);



  const teamGames = useMemo(() => {
    return games
      .filter((game) => isTeamGame(game, activeTeam))
      .sort(sortGamesByDate);
  }, [games, activeTeam]);

  const nextTeamGame = useMemo(() => {
    const todayTime = startOfDay(toDateObject(currentDate) || new Date()).getTime();
    return (
      teamGames.find((game) => {
        const date = toDateObject(game.date);
        return date && startOfDay(date).getTime() >= todayTime && !isCompletedGame(game);
      }) || null
    );
  }, [teamGames, currentDate]);

  const previousTeamGame = useMemo(() => {
    const todayTime = startOfDay(toDateObject(currentDate) || new Date()).getTime();

    return (
      [...teamGames]
        .filter((game) => {
          const date = toDateObject(game.date);
          return date && startOfDay(date).getTime() < todayTime && isCompletedGame(game);
        })
        .sort(sortGamesByDate)
        .reverse()[0] || null
    );
  }, [teamGames, currentDate]);

  const nextTeamGames = useMemo(() => {
    const todayTime = startOfDay(toDateObject(currentDate) || new Date()).getTime();

    return teamGames
      .filter((game) => {
        const date = toDateObject(game.date);
        return date && startOfDay(date).getTime() >= todayTime && !isCompletedGame(game);
      })
      .sort(sortGamesByDate)
      .slice(0, 5);
  }, [teamGames, currentDate]);

  const leagueStandingsSnapshot = useMemo(() => {
    const divisionName = getDivisionName(activeTeam);
    if (divisionName && divisionName !== "League") {
      const div = buildDivisionStandings(standings, allTeams, activeTeam);
      if (div.rows.length >= 3) {
        return {
          ...div,
          label: `${divisionName} Division`,
          rows: div.rows.slice(0, 10),
        };
      }
    }
    const league = buildLeagueStandings(standings, allTeams);
    return { ...league, rows: league.rows.slice(0, 10) };
  }, [standings, allTeams, activeTeam]);

  const scheduleDiagnostics = useMemo(() => {
    return buildScheduleDiagnostics(teamGames, activeTeam, currentDate, standings);
  }, [teamGames, activeTeam, currentDate, standings]);


  const gamePreview = useMemo(() => {
    return buildGamePreview(
      selectedTeamGame,
      activeTeam,
      allTeams,
      previousTeamGame,
      standings,
      statsCentral,
      {
        isUserTeamGame: selectedPreviewIsUserGame,
        games,
        currentDate,
      }
    );
  }, [
    selectedTeamGame,
    activeTeam,
    allTeams,
    previousTeamGame,
    standings,
    statsCentral,
    selectedPreviewIsUserGame,
    games,
    currentDate,
  ]);

  const quickTeamStats = useMemo(() => {
    return buildQuickTeamStats(activeTeam, standings, games, currentDate, statsCentral, allTeams);
  }, [activeTeam, standings, games, currentDate, statsCentral, allTeams]);

  const visibleQuickStats = useMemo(() => {
    const row = findStandingForTeam(standings, activeTeam);
    const gp = firstNumber(row?.gp, 0);
    return filterVisibleQuickStats(quickTeamStats, gp);
  }, [quickTeamStats, standings, activeTeam]);

  const scheduleDataMissing = useMemo(() => {
    return !games.length && !hasBackendScheduleData(rootState);
  }, [games.length, rootState]);

  const seasonPhaseLabel = useMemo(() => formatSeasonPhaseLabel(rootState), [rootState]);

  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;
    if (!activeTeam) return;

    const row = findStandingForTeam(standings, activeTeam);
    if (standings.length && !row) {
      console.warn("[CalendarScreen] activeTeam could not be matched to standings row.", {
        team: getTeamDisplayName(activeTeam),
        teamId: getTeamId(activeTeam),
      });
    }

    const completed = completedTeamGamesUpTo(games, activeTeam, currentDate);
    if (completed.length > 0) {
      const gf = calculateGoalsFor(games, activeTeam, currentDate);
      const ga = calculateGoalsAgainst(games, activeTeam, currentDate);
      if (gf === 0 && ga === 0) {
        console.warn("[CalendarScreen] Completed team games exist but GF/GA ledger is zero.", {
          team: getTeamDisplayName(activeTeam),
          completedCount: completed.length,
        });
      }
    }
  }, [activeTeam, standings, games, currentDate]);


  const inboxCount = useMemo(() => {
    return Array.isArray(inbox) ? inbox.filter((item) => !item.read && !item.is_read).length : 0;
  }, [inbox]);





  const recentStorylines = useMemo(() => {
    const rows = Array.isArray(leagueEvents) ? leagueEvents : EMPTY_ARRAY;

    const out = rows
      .map((ev, idx) => {
        if (typeof ev === "string") {
          return {
            id: `evt-${idx}`,
            headline: sanitizeDisplayText(ev),
            date: "",
            priority: "MEDIUM",
            type: "storyline",
          };
        }

        return {
          id: ev?.id || ev?.storyline_id || `evt-${idx}`,
          headline: sanitizeDisplayText(
            ev?.headline || ev?.title || ev?.text || ev?.summary || "Storyline update"
          ),
          date: ev?.calendar_iso || ev?.date || "",
          priority: String(ev?.priority || "MEDIUM").toUpperCase(),
          type: String(ev?.type || ev?.event_type || "storyline").toLowerCase(),
          team_id: ev?.team_id || ev?.team,
          cause: sanitizeDisplayText(ev?.cause || ""),
          effects: ev?.effects || {},
          effect_summary: sanitizeDisplayText(ev?.effect_summary || ev?.effectSummary || ""),
        };
      })
      .filter((ev) => ev.headline)
      .sort((a, b) => {
        const pa = PRIORITY_ORDER[a.priority] ?? 2;
        const pb = PRIORITY_ORDER[b.priority] ?? 2;
        return pa - pb;
      });

    return out.slice(0, 6);
  }, [leagueEvents]);

  const storylineChoices = useMemo(() => {
    return rootState?.storyline_choices || rootState?.storylineChoices || EMPTY_ARRAY;
  }, [rootState?.storyline_choices, rootState?.storylineChoices]);

  // TODO: currently unused after StorylinesReportCard removal

  const selectedDayInjuryRows = useMemo(() => {
    return injuryUiRows.filter((row) => {
      const rowIso = toISODate(row.date);
      if (!rowIso || rowIso !== selectedDateISO) return false;
      if (!row.teamId) return true;
      return isSameTeamIdentifier(row.teamId, activeTeam);
    });
  }, [injuryUiRows, selectedDateISO, activeTeam]);
  const handleNavigate = useCallback(
    (screenKey) => {
      const resolved = NAV_ALIAS_TO_SCREEN[screenKey] || screenKey;

      if (typeof setScreen === "function") {
        setScreen(resolved);
        return;
      }

      if (typeof navigate === "function") {
        navigate(resolved);
        return;
      }

      if (typeof onNavigate === "function") {
        onNavigate(resolved);
      }
    },
    [setScreen, navigate, onNavigate]
  );

  const handleAdvanceCalendar = useCallback(
    async ({ mode = "day", count = 1, targetIso = "" } = {}) => {
      if (isAdvancing || typeof gameUI?.onAdvanceFranchise !== "function") return;

      setAdvanceBlockedMessage("");
      setAdvanceErrorMessage("");
      setSimStopNotice("");

      try {
        const result = await gameUI.onAdvanceFranchise({
          mode,
          count: Math.max(1, Number(count) || 1),
          auto_resolve: true,
          ...(mode === "to_date" ? { target_iso: targetIso } : {}),
        });
        if (!result) return;

        const step = result?.step || {};
        const lastStep = step?.bulk ? step.last_step || step : step;
        const status = String(lastStep?.status || step?.status || "").toLowerCase();
        const nextState = result?.state || gameUI?.franchiseState || rootState;

        if (step?.stopped_by_user) {
          const days = Number(step?.steps_completed || 0);
          const stoppedIso = toISODate(nextState?.nhl_today?.iso || nextState?.nhlToday?.iso || step?.iso || "");
          setSimStopNotice(
            days > 0
              ? `Sim stopped${stoppedIso ? ` on ${formatLongDate(stoppedIso)}` : ""} after ${days} day${days === 1 ? "" : "s"}.`
              : "Sim stopped before any day was simulated."
          );
        }

        if (status === "blocked") {
          const reason = String(lastStep?.reason || step?.reason || "").toLowerCase();
          if (reason === "incomplete_lines" || reason === "goalie_shortage") {
            setAdvanceBlockedMessage(
              String(lastStep?.message || step?.message || "Fill every even-strength slot before simulating.")
            );
          }
          if (reason === "pending_decisions") setSimStopNotice("A decision is waiting on you before the season can go on.");
          return;
        }

        const bulkCompleted = Number(step?.steps_completed || 0);
        const bulkStopped = String(step?.stopped_reason || "").toLowerCase();

        if (step?.bulk && bulkCompleted <= 0) {
          if (bulkStopped === "pending_decisions" || bulkStopped === "incomplete_lines" || bulkStopped === "goalie_shortage") {
            if (bulkStopped === "incomplete_lines" || bulkStopped === "goalie_shortage") {
              setAdvanceBlockedMessage(
                String(lastStep?.message || step?.message || "Fill every even-strength slot before simulating.")
              );
            }
            if (bulkStopped === "pending_decisions") setSimStopNotice("A decision is waiting on you before the season can go on.");
          }
          return;
        }

        if (
          status &&
          !["ok", "complete", "postseason", "post_cup", "offseason", "preseason", "playoff_ready"].includes(status)
        ) {
          // A late alert used to end the sim on a non-ok status and skip the
          // bracket. If the season actually finished, open it anyway.
          if (isPlayoffReady(nextState) || Boolean(findPendingPlayoffPopup(nextState))) {
            gameUI?.openFranchiseEvent?.();
          }
          return;
        }


        if (status === "post_cup" || status === "offseason") {
          gameUI?.openFranchiseEvent?.();
        }

        const playoffTriggered =
          status === "playoff_ready" ||
          isPlayoffReady(nextState) ||
          Boolean(findPendingPlayoffPopup(nextState));

        if (playoffTriggered) {
          const playoffPop = findPendingPlayoffPopup(nextState);
          if (playoffPop?.id && typeof gameUI?.onDismissShowcasePopups === "function") {
            try {
              await gameUI.onDismissShowcasePopups([playoffPop.id]);
            } catch {
              /* menu still opens */
            }
          }
          gameUI?.openFranchiseEvent?.();
        }

        // Only the backend's throttled WJC overlays (tournament start, final result)
        // open the desk. Opening it on every sim day inside the window was the spam.
        const wjcTriggered = Boolean(findPendingWjcPopup(nextState));

        if (wjcTriggered) {
          const wjcPop = findPendingWjcPopup(nextState);
          const resolved = resolveWorldJuniorsPayload(nextState, wjcPop);
          if (resolved.hasData && resolved.raw) {
            setWjcMenuSnapshot({ ...resolved.raw });
          }
          setWorldJuniorsMenuOpen(true);
        }
      } catch (error) {
        if (process.env.NODE_ENV !== "production") {
          console.warn("[CalendarScreen] advance failed:", formatFranchiseApiError(error) || error);
        }
        const reason = error?.response?.data?.detail?.reason;
        if (reason === "live_game_open") {
          setAdvanceBlockedMessage(
            error?.response?.data?.detail?.message || "Finish or abort the live game first."
          );
          setLiveOpenId(error?.response?.data?.detail?.live_id || liveOpenId);
        } else {
          setAdvanceErrorMessage(
            formatFranchiseApiError(error) || error?.message || "Could not advance the calendar."
          );
        }
      }
    },
    [isAdvancing, gameUI, rootState]
  );

  const handleAdvanceDay = useCallback(() => {
    return handleAdvanceCalendar({ mode: "day", count: 1 });
  }, [handleAdvanceCalendar]);

  const canLiveSimToday = useMemo(() => {
    const phase = String(rootState?.phase || rootState?.season_phase || "").toLowerCase();
    if (phase !== "regular" && phase !== "preseason") return false;
    return Boolean(todayTeamGame && isTeamGame(todayTeamGame, activeTeam) && !isCompletedGame(todayTeamGame));
  }, [todayTeamGame, activeTeam, rootState]);

  const handleLiveSimStart = useCallback(async (quick = false) => {
    if (openingRef.current || isAdvancing) return;
    openingRef.current = true;
    setOpeningGame(true);
    setAdvanceErrorMessage("");
    try {
      const game = await liveStart();
      setLiveOpenId(game.live_id);
      if (quick) setQuickGame(game);
      else setScreen(SCREENS.SIM_TRACKER);
    } catch (error) {
      setAdvanceErrorMessage(formatFranchiseApiError(error) || "Could not open the game.");
    } finally {
      openingRef.current = false;
      setOpeningGame(false);
    }
  }, [setScreen, isAdvancing]);

  const handleResumeLiveSim = useCallback(() => {
    if (typeof setScreen === "function") setScreen(SCREENS.SIM_TRACKER);
  }, [setScreen]);

  const handleAdvance15Days = useCallback(() => {
    return handleAdvanceCalendar({ mode: "days", count: 15 });
  }, [handleAdvanceCalendar]);

  const handleAdvanceToNextGame = useCallback(() => {
    return handleAdvanceCalendar({ mode: "next_game", count: 1 });
  }, [handleAdvanceCalendar]);

  // Sim to the day picked on the calendar grid. The picked date becomes "today"
  // with its games unplayed. Only offered in preseason / regular season, where
  // the calendar days are the simmed unit.
  const todayISO = useMemo(() => toISODate(currentDate), [currentDate]);
  const simPhaseKey = String(rootState?.phase || rootState?.season_phase || "").toLowerCase();
  const canSimToSelectedDate =
    (simPhaseKey === "regular" || simPhaseKey === "preseason") &&
    isFutureIso(selectedDateISO, todayISO);
  const simToDateLabel = useMemo(
    () => (canSimToSelectedDate ? simTargetLabel(selectedDateISO, todayISO) : "Pick a future date"),
    [canSimToSelectedDate, selectedDateISO, todayISO]
  );
  const seasonHasGames = useMemo(
    () => (standings || []).some((row) => Number(row?.gp || 0) > 0),
    [standings]
  );

  const handleSimToSelectedDate = useCallback(() => {
    if (!canSimToSelectedDate) return undefined;
    return handleAdvanceCalendar({ mode: "to_date", targetIso: selectedDateISO });
  }, [canSimToSelectedDate, handleAdvanceCalendar, selectedDateISO]);

  const handleStorylineChoice = useCallback(
    async (storylineId, choiceId) => {
      const sid = String(storylineId || "");
      const cid = String(choiceId || "");

      if (!sid || !cid) return;

      const busyKey = `${sid}:${cid}`;

      setChoiceBusyId(busyKey);
      setChoiceError("");

      try {
        if (typeof gameUI?.onResolveStorylineChoice === "function") {
          await gameUI.onResolveStorylineChoice(sid, cid);
          return;
        }

        if (typeof rootState?.onResolveStorylineChoice === "function") {
          await rootState.onResolveStorylineChoice(sid, cid);
          return;
        }

        throw new Error("Storyline choice handler is not connected.");
      } catch (error) {
        setChoiceError(
          String(
            error?.response?.data?.detail ||
              error?.response?.data?.message ||
              error?.message ||
              "Could not resolve storyline choice."
          )
        );
      } finally {
        setChoiceBusyId("");
      }
    },
    [gameUI, rootState]
  );

  const openFranchiseEventMenu = useCallback(async () => {
    setInjuryReportOpen(false);
    setSelectedEvent(null);

    const playoffPop = findPendingPlayoffPopup(gameUI?.franchiseState || rootState);
    if (playoffPop?.id && typeof gameUI?.onDismissShowcasePopups === "function") {
      try {
        await gameUI.onDismissShowcasePopups([playoffPop.id]);
      } catch {
        /* keep menu open even if dismiss fails */
      }
    }

    gameUI?.openFranchiseEvent?.();
  }, [gameUI, rootState]);


  const closeWorldJuniorsMenu = useCallback(async () => {
    setWorldJuniorsMenuOpen(false);
    const state = gameUI?.franchiseState || rootState;
    const wjcPop = findPendingWjcPopup(state);
    if (wjcPop?.id && typeof gameUI?.onDismissShowcasePopups === "function") {
      try {
        await gameUI.onDismissShowcasePopups([wjcPop.id]);
      } catch {
        /* menu already closed */
      }
    }
    setWjcMenuSnapshot(null);
  }, [gameUI, rootState]);

  const openWorldJuniorsMenu = useCallback(() => {
    setInjuryReportOpen(false);
    setSelectedEvent(null);

    const state = gameUI?.franchiseState || rootState;
    const wjcPop = findPendingWjcPopup(state);
    const resolved = resolveWorldJuniorsPayload(state, wjcPop);
    if (resolved.hasData && resolved.raw) {
      setWjcMenuSnapshot({ ...resolved.raw });
    } else {
      setWjcMenuSnapshot(null);
    }

    setWorldJuniorsMenuOpen(true);
  }, [gameUI, rootState]);


  const openInjuryReport = useCallback(() => {
    setSelectedEvent(null);
    setInjuryReportOpen(true);
  }, []);
  
  const closeInjuryReport = useCallback(() => {
    setInjuryReportOpen(false);
  }, []);
  
  const openSpecialEvent = useCallback(
    (event) => {
      if (isWorldJuniorsCalendarEvent(event)) {
        openWorldJuniorsMenu();
        return;
      }

      if (isPlayoffsStartCalendarEvent(event) || isPlayoffReady(gameUI?.franchiseState || rootState)) {
        openFranchiseEventMenu();
        return;
      }

      setInjuryReportOpen(false);
      setSelectedEvent(event);
    },
    [openWorldJuniorsMenu, openFranchiseEventMenu, gameUI, rootState]
  );
  
  const closeSpecialEvent = useCallback(() => {
    setSelectedEvent(null);
  }, []);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.key !== "Escape") return;

      if (worldJuniorsMenuOpen) {
        closeWorldJuniorsMenu();
        return;
      }
      if (selectedEvent) {
        closeSpecialEvent();
        return;
      }
      if (injuryReportOpen) {
        closeInjuryReport();
        return;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    worldJuniorsMenuOpen,
    selectedEvent,
    injuryReportOpen,
    closeWorldJuniorsMenu,
    closeSpecialEvent,
    closeInjuryReport,
  ]);

  const goPreviousMonth = useCallback(() => {
    setViewDate((previous) => new Date(previous.getFullYear(), previous.getMonth() - 1, 1));
  }, []);

  const goNextMonth = useCallback(() => {
    setViewDate((previous) => new Date(previous.getFullYear(), previous.getMonth() + 1, 1));
  }, []);

  const goCurrentMonth = useCallback(() => {
    const date = toDateObject(currentDate) || new Date();
    setViewDate(new Date(date.getFullYear(), date.getMonth(), 1));
    setSelectedDateISO(toISODate(date));
  }, [currentDate]);

  const setCalendarModeTeamOnly = useCallback(() => {
    setShowOnlyTeamGames(true);
  }, []);

  const setCalendarModeLeague = useCallback(() => {
    setShowOnlyTeamGames(false);
  }, []);

  const pickDay = useCallback((iso) => {
    const date = toDateObject(iso);
    if (!date) return;
    setViewDate(new Date(date.getFullYear(), date.getMonth(), 1));
    setSelectedDateISO(iso);
  }, []);

  const recentTeamResults = useMemo(
    () => teamGames.filter(isCompletedGame).slice(-5).map((game) => {
      const result = getGameResult(game, activeTeam);
      const opponent = getOpponentFromGame(game, activeTeam, allTeams);
      return {
        iso: toISODate(game.date),
        result,
        text: `${formatMonthDay(game.date)} ${isHomeGame(game, activeTeam) ? "vs" : "at"} ${getTeamAbbreviation(opponent)}: ${result} ${getTeamScoreFromGame(game, activeTeam)}-${getOpponentScoreFromGame(game, activeTeam)}`,
      };
    }),
    [teamGames, activeTeam, allTeams]
  );

  const divisionPlace = useMemo(() => {
    const row = leagueStandingsSnapshot.rows.find((item) => isSameTeam(resolveStandingsTeamRow(item, allTeams), activeTeam));
    if (!row || !seasonHasGames) return "";
    const n = Number(row.rank);
    const end = n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th";
    return `${n}${end} in the ${leagueStandingsSnapshot.label.replace(/ Division$/, "").replace(/ Standings$/, "")}`;
  }, [leagueStandingsSnapshot, allTeams, activeTeam, seasonHasGames]);

  const viewingCurrentMonth = todayISO.startsWith(`${viewDate.getFullYear()}-${String(viewDate.getMonth() + 1).padStart(2, "0")}`);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (quickGame || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;

      const target = event.target;
      const tag = String(target?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        return;
      }

      event.preventDefault();
      if (event.key === "ArrowLeft") goPreviousMonth();
      else goNextMonth();
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [goPreviousMonth, goNextMonth, quickGame]);

  const soon = { games: nextTeamGames, runs: teamSchedule.byIso, diagnostics: scheduleDiagnostics, activeTeam, allTeams, standings, onPick: pickDay };

  // The next few dates that matter, for the side of the page.
  const keyDates = useMemo(() => {
    const seen = new Set();
    return calendarSpecialEvents
      .map((event) => ({ event, iso: toISODate(event.date) }))
      .filter(({ event, iso }) => iso >= todayISO && ["CRITICAL", "HIGH"].includes(String(event.priority || "").toUpperCase()))
      .sort((a, b) => a.iso.localeCompare(b.iso))
      .filter(({ event }) => !seen.has(event.title) && seen.add(event.title))
      .slice(0, 7);
  }, [calendarSpecialEvents, todayISO]);

  if (quickGame) return (
    <QuickSim initial={quickGame}
      onWatch={() => { setQuickGame(null); handleResumeLiveSim(); }}
      onClose={() => setQuickGame(null)}
      onSaved={async (notice) => {
        setLiveOpenId(null);
        if (notice) setAdvanceErrorMessage(notice);
        try { await gameUI.refreshFranchise(); }
        catch { setAdvanceErrorMessage(notice || "Game saved. Calendar refresh failed."); }
        setQuickGame(null);
      }}
    />
  );

  return (
    <>
    <div className="cld-root" ref={calendarRootRef}>
      <header className="cld-top">
        <button type="button" className="cld-hub" onClick={() => handleNavigate(SCREEN_KEYS.office)}>◀ Hub</button>
        <h1>Calendar</h1>
        <nav aria-label="Season pages">
          <button type="button" onClick={() => setScreen?.(SCREENS.SEASON_HUB)}>Season</button>
          <button type="button" onClick={() => handleNavigate(SCREEN_KEYS.storylines_report)}>
            Storylines{inboxCount ? <i aria-label={`${inboxCount} unread`}>{inboxCount > 99 ? "99+" : inboxCount}</i> : null}
          </button>
          <button type="button" onClick={openInjuryReport}>Injuries</button>
          <button type="button" onClick={() => { setIntlInitialId(""); setIntlMenuOpen(true); }}>Tournaments</button>
          <DeskButton name="plan">Game plan</DeskButton>
          <OfficeButton tabs={["box", "tapes"]}>Box office</OfficeButton>
          {worldJuniorsWindowOpen ? <button type="button" onClick={openWorldJuniorsMenu}>World Juniors</button> : null}
        </nav>
        <p className="cld-date">
          <b>{formatWeekday(currentDate).slice(0, 3)}, {formatShortDate(currentDate)}</b>
          {seasonPhaseLabel ? <span>{seasonPhaseLabel.toLowerCase() === "regular" ? "Regular season" : seasonPhaseLabel.toLowerCase()}</span> : null}
        </p>
      </header>

      <main className="cld-page">
        {advanceErrorMessage ? <p className="cld-note is-bad" role="alert"><b>The sim stopped.</b> {advanceErrorMessage}</p> : null}
        {advanceBlockedMessage ? <p className="cld-note is-bad" role="alert"><b>You can't move on yet.</b> {advanceBlockedMessage}</p> : null}
        {lineupGaps.length ? (
          <p className="cld-note" role="status">
            <b>Your lines have holes:</b> {lineupGaps.slice(0, 4).join(", ")}{lineupGaps.length > 4 ? ` and ${lineupGaps.length - 4} more` : ""}.
            <button type="button" onClick={() => setScreen?.(SCREENS.EDIT_LINES)}>Fix lines</button>
          </p>
        ) : null}
        {simStopNotice ? <p className="cld-note" role="status">{simStopNotice}</p> : null}
        {scheduleDataMissing ? <p className="cld-note" role="status">The schedule hasn't loaded yet.</p> : null}

        <CalendarNextUp
          game={nextTeamGame}
          todayISO={todayISO}
          activeTeam={activeTeam}
          allTeams={allTeams}
          standings={standings}
          results={recentTeamResults}
          place={divisionPlace}
          streak={scheduleDiagnostics?.currentStreak}
          lane={<CalendarSoon {...soon} />}
        >
          {liveOpenId ? (
            <>
              <button type="button" className="cld-go" onClick={handleResumeLiveSim}>Resume live game</button>
              <button type="button" className="cld-alt" disabled={openingGame} onClick={() => handleLiveSimStart(true)}>Resume in quick sim</button>
            </>
          ) : canLiveSimToday ? (
            <>
              <button type="button" className="cld-go" disabled={isAdvancing || openingGame} onClick={() => handleLiveSimStart(false)}>
                {openingGame ? "Opening..." : "Play live"}
              </button>
              <button type="button" className="cld-alt" disabled={isAdvancing || openingGame} onClick={() => handleLiveSimStart(true)} title="Text play-by-play with a shot map">
                Quick sim
              </button>
              <button type="button" className="cld-alt" disabled={isAdvancing || openingGame} onClick={handleAdvanceDay} title="Sims tonight's game and moves to the next day">
                {isAdvancing ? "Simming..." : "Just the result"}
              </button>
              <button type="button" className="cld-alt" disabled={isAdvancing || openingGame} onClick={handleAdvance15Days}>Sim 15 days</button>
            </>
          ) : (
            <>
              <button type="button" className="cld-go" disabled={isAdvancing} onClick={handleAdvanceDay}>
                {isAdvancing ? "Simming..." : "Advance day"}
              </button>
              {nextTeamGame ? (
                <button type="button" className="cld-alt" disabled={isAdvancing} onClick={handleAdvanceToNextGame} title="Sims through your next game">Sim next game</button>
              ) : null}
              <button type="button" className="cld-alt" disabled={isAdvancing} onClick={handleAdvance15Days}>Sim 15 days</button>
            </>
          )}
        </CalendarNextUp>

        <div className="cld-cols">
          <div className="cld-main">
            <section className="cld-month" aria-label="Month">
              <header className="cld-month__head" style={{ backgroundImage: `url("${sceneImage(seasonOf(viewDate.getMonth()))}")` }}>
                <div className="cld-month__nav">
                  <button type="button" onClick={goPreviousMonth} aria-label="Previous month">◀</button>
                  <h2>{MONTH_NAMES[viewDate.getMonth()]} <span>{viewDate.getFullYear()}</span></h2>
                  <button type="button" onClick={goNextMonth} aria-label="Next month">▶</button>
                </div>
                {teamSchedule.monthRecord ? <p>{teamSchedule.monthRecord} this month</p> : null}
                {!viewingCurrentMonth || selectedDateISO !== todayISO ? (
                  <button type="button" className="cld-back" onClick={goCurrentMonth}>Back to today</button>
                ) : null}
                <div className="cld-seg" role="group" aria-label="Games shown">
                  <button type="button" className={showOnlyTeamGames ? "is-on" : ""} aria-pressed={showOnlyTeamGames} onClick={setCalendarModeTeamOnly}>My games</button>
                  <button type="button" className={!showOnlyTeamGames ? "is-on" : ""} aria-pressed={!showOnlyTeamGames} onClick={setCalendarModeLeague}>Whole league</button>
                </div>
              </header>

              <div className="cld-week" aria-hidden="true">
                {WEEKDAY_NAMES.map((day) => <span key={day}>{day}</span>)}
              </div>
              <div className="cld-grid" role="grid">
                {monthGrid.map((cell) => {
                  const iso = toISODate(cell.date);
                  const dayGames = gamesByDate.get(iso) || EMPTY_ARRAY;
                  return (
                    <CalendarDay
                      key={iso}
                      iso={iso}
                      number={cell.date.getDate()}
                      outside={cell.outsideMonth}
                      game={userTeamGameByDate.get(iso) || null}
                      otherGames={showOnlyTeamGames ? 0 : dayGames.filter((game) => !isTeamGame(game, activeTeam)).length}
                      events={specialEventsByDate.get(iso) || EMPTY_ARRAY}
                      run={teamSchedule.byIso.get(iso)}
                      lane={teamSchedule.laneByIso.get(iso) || ""}
                      date={cell.date}
                      activeTeam={activeTeam}
                      allTeams={allTeams}
                      isToday={iso === todayISO}
                      isPast={iso < todayISO}
                      isPicked={iso === selectedDateISO}
                      onPick={setSelectedDateISO}
                      onOpenEvent={openSpecialEvent}
                      onOpenBox={setBoxScoreId}
                    />
                  );
                })}
              </div>
            </section>

            <CalendarSoon {...soon} />
            <CalendarSeasonNumbers stats={visibleQuickStats} />
          </div>

          <aside className="cld-side">
            <CalendarChoices
              choices={storylineChoices}
              stories={recentStorylines}
              busyId={choiceBusyId}
              error={choiceError}
              onChoose={handleStorylineChoice}
            />
            <CalendarDayDetails
              iso={selectedDateISO}
              todayISO={todayISO}
              preview={selectedPreviewIsUserGame ? gamePreview : null}
              games={selectedDayGamesRaw}
              events={selectedDayEvents}
              injuries={selectedDayInjuryRows}
              activeTeam={activeTeam}
              allTeams={allTeams}
              onOpenEvent={openSpecialEvent}
              onOpenBox={setBoxScoreId}
              simLine={canSimToSelectedDate && !liveOpenId ? simToDateLabel : ""}
              onSim={handleSimToSelectedDate}
              busy={isAdvancing}
            />
            {seasonHasGames ? (
              <CalendarStandings
                activeTeam={activeTeam}
                allTeams={allTeams}
                rows={leagueStandingsSnapshot.rows}
                name={leagueStandingsSnapshot.label}
                onOpenFull={() => handleNavigate(SCREEN_KEYS.standings)}
              />
            ) : null}
            {keyDates.length ? (
              <section className="cld-dates">
                <h2>Key dates</h2>
                <ul>
                  {keyDates.map(({ event, iso }) => (
                    <li key={event.id || event.title}>
                      <button type="button" className={String(event.priority).toUpperCase() === "CRITICAL" ? "is-key" : ""} onClick={() => pickDay(iso)}>
                        <time dateTime={iso}><small>{formatMonthDay(iso).split(" ")[0]}</small><b>{formatMonthDay(iso).split(" ")[1]}</b></time>
                        <span><b>{event.title}</b><small>{dayDistanceText(iso, todayISO)}</small></span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}
          </aside>
        </div>
      </main>

      {injuryReportOpen ? (
        <InjuryReportFullModal
          injuries={injuryUiRows}
          userTeamId={controlledTeamId || rootState?.user_team_id || ""}
          activeTeam={activeTeam}
          onClose={closeInjuryReport}
        />
      ) : null}

      {selectedEvent ? (
        <SpecialEventDetailsModal
          event={selectedEvent}
          dateLabel={formatLongDate(selectedEvent.date)}
          onClose={closeSpecialEvent}
          onOpenWorldJuniors={
            isWorldJuniorsCalendarEvent(selectedEvent) ? openWorldJuniorsMenu : undefined
          }
          onOpenInternational={
            isInternationalCalendarEvent(selectedEvent)
              ? () => {
                  // Open the clicked tournament (season_anchor_2026_worlds_2027_start -> worlds_2027), not
                  // whatever the hub would pick for the current season.
                  const raw = String(selectedEvent?.id || selectedEvent?.event_id || "");
                  setIntlInitialId(raw.replace(/^season_anchor_\d+_/, "").replace(/_(start|final)$/, ""));
                  setSelectedEvent(null);
                  setIntlMenuOpen(true);
                }
              : undefined
          }
          onOpenPlayoffs={
            isPlayoffsStartCalendarEvent(selectedEvent) || isPlayoffReady(gameUI?.franchiseState || rootState)
              ? openFranchiseEventMenu
              : undefined
          }
        />
      ) : null}

    </div>
    {boxScoreId ? <BoxScoreModal gameId={boxScoreId} fetchBox={getBoxScore} onClose={() => setBoxScoreId("")} /> : null}
      {/* Own styles, so outside .cld-root. The tournament desks still need the shared nhlcal parent. */}
      {intlMenuOpen || worldJuniorsMenuOpen ? (
        <div className="nhlcal-root nhlcal-dd cld-host">
          {intlMenuOpen ? <InternationalTournamentMenu key={intlInitialId || "hub"} initialId={intlInitialId} onClose={() => setIntlMenuOpen(false)} /> : null}
          {worldJuniorsMenuOpen ? (
            <div className="nhlcal-wjc-menu-host" role="presentation">
              <WorldJuniorsEvent
                franchiseState={gameUI?.franchiseState || rootState}
                eventData={wjcMenuSnapshot || worldJuniorsEventData}
                onClose={closeWorldJuniorsMenu}
                onBackToHub={closeWorldJuniorsMenu}
                onSimNextTournamentDay={handleAdvanceDay}
                onOpenDraftBoard={(prospectId) => {
                  closeWorldJuniorsMenu();
                  if (typeof gameUI?.openDraftClassFromWjc === "function") {
                    gameUI.openDraftClassFromWjc(prospectId);
                  } else {
                    handleNavigate(SCREEN_KEYS.draft);
                  }
                }}
              />
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

function daysBetween(fromIso, toIso) {
  const from = toDateObject(fromIso);
  const to = toDateObject(toIso);
  return from && to ? Math.round((startOfDay(to) - startOfDay(from)) / 86400000) : 0;
}

function dayDistanceText(iso, todayISO) {
  const days = daysBetween(todayISO, iso);
  if (days === 0) return "Today";
  if (days === 1) return "Tomorrow";
  if (days === -1) return "Yesterday";
  return days > 0 ? `In ${days} days` : `${-days} days ago`;
}

function streakText(streak) {
  const match = /^(OTL|W|L)(\d+)$/.exec(String(streak || ""));
  if (!match) return "";
  const once = match[2] === "1";
  if (match[1] === "OTL") return once ? "Lost the last one in overtime" : `Lost ${match[2]} straight in overtime`;
  const word = match[1] === "W" ? "Won" : "Lost";
  return once ? `${word} the last one` : `${word} ${match[2]} straight`;
}

function resultTone(result) {
  return result === "W" ? "is-w" : result === "L" ? "is-l" : result === "OTL" ? "is-ot" : "";
}

// ── Pixel art for the month. Each letter is one square; drawn once, reused as an image. ──
const PIXEL_INK = { k: "#15112b", w: "#ffffff", g: "#5b5873", s: "#b9c2d8", y: "#ffcf1f", r: "#e23b2e", d: "#a3201a", b: "#2f62d9", l: "#a9dcff", o: "#ff8a1f", n: "#7a4a22", e: "#2f9e4a", m: "#1c6b35", p: "#ff7fb0" };
const PIXEL_ART = {
  bus: ["..kkkkkkkkkkkkkkkkkk.", ".kTTTTTTTTTTTTTTTTTTk", "kTTTTTTTTTTTTTTTTTTTk", "kTllkllkllkllkllkTllk", "kTllkllkllkllkllkTllk", "kTTTTTTTTTTTTTTTTTllk", "kwwwwwwwwwwwwwwwwwwwk", "kTTTTTTTTTTTTTTTTTTyk", "kTTkkkTTTTTTTTTkkkTTk", "kkksssk.kkkkkksssskkk", "..ksgsk......ksgsk...", "...kkk........kkk...."],
  net: [".rrrrrrrrrrrrrrrr.", "rrddddddddddddddrr", "rrwswswswswswswsrr", "rrswswswswswswswrr", "rrwswswswswswswsrr", "rrswswswswswswswrr", "rrwswswswswswswsrr", "rrswswswswswswswrr", "rrwswswswswswswsrr", "rrrrrrrrrrrrrrrrrr"],
  resurfacer: ["......kkkkkk........", "......kllllk........", ".kkkkkkllllk........", "kwwwwwkllllkkkkkkkk.", "kwwwwwkkkkkkbbbbbbbk", "kwwwwwwwwwwkbbbbbbbk", "krrrrrrrrrrkrrrrrrrk", "kwwwwwwwwwwkbbbbbbbk", "kkkkkkkkkkkkkkkkkkkk", ".kkssk.........kssk.", "..kkk...........kkk."],
  pumpkin: [".....mm.....", "......m.....", "..oooooooo..", ".oodoooodoo.", "ooodoooodooo", "ooodoooodooo", "ooodoooodooo", ".oodoooodoo.", "..oooooooo.."],
  leaf: ["....oooo....", "..oooooooo..", ".ooroooyooo.", "oooooooooooo", "ooyoooorooo.", ".oooooooooo.", "...oonnoo...", ".....nn.....", ".....nn.....", ".....nn....."],
  oak: ["....eeee....", "..eeeeeeee..", ".eemeeeemee.", "eeeeeeeeeeee", "eemeeeeeeme.", ".eeeeeeeeee.", "...eennee...", ".....nn.....", ".....nn.....", ".....nn....."],
  tree: [".....w.......", "....wwe......", "...wweem.....", "...eeeemm....", "..wwweeem....", "..eeeeeemm...", ".wwwweeeeem..", "..eeeeeemm...", ".wwwwweeeemm.", "wwweeeeeeeemm", ".....nn......", ".....nn......"],
  snow: ["....kkkk.....", "....kkkk.....", "...kkkkkk....", "....wwww.....", "...wkwwkw....", "...wwoowwn...", "....wwww.n...", "n.rrrrrrnn...", ".nwwwwwww....", ".wwwwkwwww...", ".wwwwwwwww...", ".wwwwkwwww...", "..wwwwwww...."],
  bloom: ["..pp...yy..", ".pyyp.yooy.", ".pyyp.yooy.", "..pp...yy..", "..e.....e..", "e.e.e.e.e.e", ".eee...eee.", "..e.....e.."],
  sun: [".....yy.....", ".y...yy...y.", "..y......y..", "....yyyy....", "...yyooyy...", "yy.yooooy.yy", "yy.yooooy.yy", "...yyooyy...", "....yyyy....", "..y......y..", ".y...yy...y.", ".....yy....."],
};
const pixelCache = new Map();

function pixelSvg(rows, paint = "", back = "") {
  const wide = Math.max(...rows.map((row) => row.length));
  let body = back;
  rows.forEach((row, y) => {
    for (let x = 0; x < row.length;) {
      let end = x + 1;
      while (end < row.length && row[end] === row[x]) end += 1;
      const fill = row[x] === "T" ? paint : PIXEL_INK[row[x]];
      if (fill) body += `<rect x="${x}" y="${y}" width="${end - x}" height="1" fill="${fill}"/>`;
      x = end;
    }
  });
  return `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${wide}" height="${rows.length}" viewBox="0 0 ${wide} ${rows.length}" shape-rendering="crispEdges">${body}</svg>`)}`;
}

function PixelArt({ name, paint = "" }) {
  const key = `${name}|${paint}`;
  if (!pixelCache.has(key)) pixelCache.set(key, pixelSvg(PIXEL_ART[name], paint));
  return <img className={`cld-pix is-${name}`} src={pixelCache.get(key)} alt="" draggable={false} style={{ "--cols": PIXEL_ART[name][0].length }} />;
}

function seasonOf(monthIndex) {
  return monthIndex === 11 || monthIndex < 2 ? "winter" : monthIndex < 5 ? "spring" : monthIndex < 8 ? "summer" : "autumn";
}

const SCENES = {
  winter: { sky: ["#1b2a6b", "#27408f", "#3a5fb8", "#5c86d6"], far: "#8fb0e6", near: "#ffffff", art: ["tree", "snow", "tree"] },
  spring: { sky: ["#3f9be8", "#5fb2f2", "#8accf8", "#b5e2ff"], far: "#58b368", near: "#2f9e4a", art: ["bloom", "oak", "bloom"] },
  summer: { sky: ["#1f8ff0", "#37a6ff", "#62c0ff", "#9adbff"], far: "#f2c14e", near: "#ffe08a", art: ["sun", "oak", "bloom"] },
  autumn: { sky: ["#7a2f8f", "#c2456b", "#f0703f", "#ffa63d"], far: "#a8472a", near: "#6b8f2f", art: ["leaf", "leaf", "tree"] },
};

/** The strip behind the month name: stepped sky, two rows of hills, a few trees. */
function sceneImage(season) {
  const key = `scene|${season}`;
  if (pixelCache.has(key)) return pixelCache.get(key);
  const W = 192;
  const H = 24;
  const look = SCENES[season];
  let body = "";
  const box = (x, y, w, h, fill) => { body += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`; };
  look.sky.forEach((fill, i) => {
    box(0, i * 6, W, 6, fill);
    if (i) for (let x = 0; x < W; x += 2) box(x, i * 6 - 1, 1, 1, fill);
  });
  for (let i = 0; i < 34; i += 1) {
    const x = (i * 47) % W;
    if (season === "winter") box(x, (i * 7) % 17, 1, 1, "#ffffff");
  }
  [[14, 4, 14], [70, 2, 18], [118, 6, 12], [158, 3, 16]].forEach(([x, y, w]) => {
    const cloud = season === "autumn" ? "#ffd0a0" : season === "winter" ? "#7fa0de" : "#ffffff";
    box(x, y + 1, w, 2, cloud);
    box(x + 3, y, w - 7, 1, cloud);
  });
  for (let x = 0; x < W; x += 2) {
    const turn = (x / W) * Math.PI * 2;
    const far = Math.round(7 + 3 * Math.sin(turn * 3) + 1.5 * Math.sin(turn * 7));
    const near = Math.round(4 + 1.5 * Math.sin(turn * 5 + 1));
    box(x, H - far, 2, far, look.far);
    box(x, H - near, 2, near, look.near);
  }
  look.art.forEach((name, i) => {
    PIXEL_ART[name].forEach((row, y) => [...row].forEach((c, x) => {
      if (PIXEL_INK[c]) box(24 + i * 66 + x, (name === "sun" ? 2 : H - 2 - PIXEL_ART[name].length) + y, 1, 1, PIXEL_INK[c]);
    }));
  });
  const image = `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" shape-rendering="crispEdges">${body}</svg>`)}`;
  pixelCache.set(key, image);
  return image;
}

/** What stands on the ground on a day off: the bus on a trip, rink gear at home, the season otherwise. */
function offDayArt(lane, date) {
  const odd = date.getDate() % 2;
  if (lane === "away") return "bus";
  if (lane === "home") return odd ? "net" : "resurfacer";
  const pair = { winter: ["tree", "snow"], spring: ["bloom", "oak"], summer: ["bloom", "sun"], autumn: ["leaf", "pumpkin"] }[seasonOf(date.getMonth())];
  return pair[odd];
}

function teamPaint(team) {
  return customJerseyForTeam(team)?.body || team?.primary_color || team?.primaryColor || team?.colors?.primary || team?.color || TEAM_COLORS[getTeamAbbreviation(team)]?.[0] || "#2f62d9";
}

/** Today's strip: who is next, how the club is going, and the way to move on. */
function CalendarNextUp({ game, todayISO, activeTeam, allTeams, standings, results, place, streak, lane, children }) {
  const opponent = game ? getOpponentFromGame(game, activeTeam, allTeams) : null;
  const iso = game ? toISODate(game.date) : "";
  const home = game ? isHomeGame(game, activeTeam) : false;
  const venue = game ? game.venue || game.arena || getArenaName(getHomeTeam(game, allTeams)) : "";
  const time = game ? normalizeGameTime(game.time || game.start_time || game.startTime) : "";
  const record = game ? getVerifiedTeamRecord(opponent, standings) : "";
  const own = getVerifiedTeamRecord(activeTeam, standings);

  return (
    <section className="cld-next" aria-label="Next game" style={{ "--opp": game ? teamPaint(opponent) : "#2f62d9" }}>
      <div className="cld-next__game">
        {game ? <TeamIdentityBadge team={opponent} size="cld" /> : null}
        <div>
          <p>{!game ? "Schedule" : iso === todayISO ? "Game day" : `${dayDistanceText(iso, todayISO)}, ${formatWeekday(game.date)} ${formatMonthDay(game.date)}`}</p>
          <h2>{game ? `${home ? "vs" : "at"} ${getTeamDisplayName(opponent)}` : "No games left to play"}</h2>
          {game ? <p>{[record ? `They are ${record}` : "", time, venue].filter(Boolean).join("  •  ")}</p> : null}
        </div>
      </div>
      {own ? (
        <div className="cld-next__club">
          <b>{own}</b>
          <div>
            <p>{[place, streakText(streak)].filter(Boolean).join(". ")}</p>
            {results.length ? (
              <ol aria-label="Last five results, newest last">
                {results.map((row) => <li key={row.iso} className={resultTone(row.result)} title={row.text}>{row.result === "OTL" ? "OT" : row.result}</li>)}
              </ol>
            ) : null}
          </div>
        </div>
      ) : null}
      {lane}
      <div className="cld-next__go">{children}</div>
    </section>
  );
}

function CalendarSoon({ games, runs, diagnostics, activeTeam, allTeams, standings, onPick }) {
  if (!games.length) return null;
  return (
    <section className="cld-soon" aria-label="Coming up">
      <header>
        <h2>Coming up</h2>
        {diagnostics?.backToBacks ? (
          <p>{diagnostics.backToBacks} back-to-backs this season. Longest road trip: {diagnostics.longestRoadTrip}{diagnostics.longestRoadTripDates ? `, ${diagnostics.longestRoadTripDates}` : ""}.</p>
        ) : null}
      </header>
      <div>
        {games.map((game, index) => {
          const iso = toISODate(game.date);
          const opponent = getOpponentFromGame(game, activeTeam, allTeams);
          return (
            <button type="button" key={getGameStableKey(game, index)} style={{ "--opp": teamPaint(opponent) }} onClick={() => onPick(iso)}>
              <TeamIdentityBadge team={opponent} size="cld" />
              <span>
                <small>{formatWeekday(game.date).slice(0, 3)}, {formatMonthDay(game.date)}</small>
                <b>{isHomeGame(game, activeTeam) ? "vs" : "at"} {getTeamAbbreviation(opponent)}</b>
                {runs.get(iso)?.b2b ? <em>Back to back</em> : <small>{getVerifiedTeamRecord(opponent, standings) || ""}</small>}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}

function CalendarDay({ iso, date, number, outside, game, otherGames, events, run, lane, activeTeam, allTeams, isToday, isPast, isPicked, onPick, onOpenEvent, onOpenBox }) {
  const opponent = game ? getOpponentFromGame(game, activeTeam, allTeams) : null;
  const home = game ? isHomeGame(game, activeTeam) : false;
  const done = game ? isCompletedGame(game) : false;
  const result = done ? getGameResult(game, activeTeam) : "";
  const score = done ? `${getTeamScoreFromGame(game, activeTeam)}-${getOpponentScoreFromGame(game, activeTeam)}` : "";
  const boxId = done ? String(game?.id || game?.game_id || "").trim() : "";
  const corner = run?.b2b
      ? "2 in 2"
      : run?.runStart && run.runLength >= 3
        ? `${run.runLength} ${run.type === "away" ? "away" : "home"}`
        : "";
  // A square has room for the club, the score and one real event. Injury notes and
  // anniversaries are counted, and read in the panel once the day is picked.
  const big = events.filter((event) => !isSmallEvent(event));
  const shown = big.slice(0, game ? 1 : 2);
  const rest = events.length - shown.length;
  const press = (run2) => (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    event.stopPropagation();
    run2();
  };
  const openGame = () => {
    onPick(iso);
    if (boxId) onOpenBox(boxId);
  };
  const says = [
    formatLongDate(iso),
    game ? `${home ? "home to" : "away at"} ${getTeamDisplayName(opponent)}${done ? `, ${result} ${score}` : ""}` : "",
    ...events.map((event) => event.title),
  ].filter(Boolean).join(". ");

  return (
    <div
      role="gridcell"
      tabIndex={0}
      aria-selected={isPicked}
      aria-label={says}
      className={["cld-day", isPast ? "is-past" : "", game ? (home ? "is-home" : "is-away") : "", done ? resultTone(result) : "", isToday ? "is-today" : "", isPicked ? "is-picked" : "", outside ? "is-out" : "", `on-${lane || seasonOf(date.getMonth())}`, `sky-${seasonOf(date.getMonth())}`, events.length ? "has-event" : ""].filter(Boolean).join(" ")}
      style={game ? { "--opp": teamPaint(opponent) } : undefined}
      onClick={() => onPick(iso)}
      onKeyDown={(event) => { if (event.target === event.currentTarget) press(() => onPick(iso))(event); }}
    >
      <div className="cld-day__top">
        <b>{number}</b>
        {isToday ? <strong>Today</strong> : corner ? <span title={corner === "2 in 2" ? "Second game in two nights" : `${corner} games in a row`}>{corner}</span> : null}
        {rest > 0 ? <i title={events.map((event) => event.title).join("\n")}>+{rest}</i> : null}
      </div>
      {game || shown.length ? null : <PixelArt name={offDayArt(lane, date)} paint={teamPaint(activeTeam)} />}
      {game ? (
        <div
          className="cld-day__game"
          role="button"
          tabIndex={boxId ? 0 : -1}
          title={boxId ? "Open the box score" : undefined}
          onClick={(event) => { event.stopPropagation(); openGame(); }}
          onKeyDown={press(openGame)}
        >
          <TeamIdentityBadge team={opponent} size="cld" />
          <span>
            <b>{home ? "vs" : "at"} {getTeamAbbreviation(opponent)}</b>
            {done ? <strong>{result === "OTL" ? "OT" : result} {score}</strong> : null}
          </span>
        </div>
      ) : null}
      {shown.map((event) => (
        <div
          key={event.id || event.title}
          className={`cld-day__event ${String(event.priority || "").toUpperCase() === "CRITICAL" ? "is-key" : ""}`}
          role="button"
          tabIndex={0}
          title={event.title}
          onClick={(click) => { click.stopPropagation(); onOpenEvent(event); }}
          onKeyDown={press(() => onOpenEvent(event))}
        >
          {shortEventTitle(event.title || "League event")}
        </div>
      ))}
      {otherGames && !shown.length ? (
        <p className="cld-day__more">{otherGames} {game ? "other " : ""}game{otherGames === 1 ? "" : "s"}</p>
      ) : null}
    </div>
  );
}

function CalendarDayDetails({ iso, todayISO, preview, games, events, injuries, activeTeam, allTeams, onOpenEvent, onOpenBox, simLine, onSim, busy }) {
  const game = preview?.game || null;
  const done = game ? isCompletedGame(game) : false;
  const boxId = done ? String(game?.id || game?.game_id || "").trim() : "";
  const others = games.filter((row) => !isTeamGame(row, activeTeam));
  const side = (team, record, score) => (
    <div>
      <TeamIdentityBadge team={team} size="cld" />
      <b>{getTeamAbbreviation(team)}</b>
      {done ? <strong>{score}</strong> : <small>{record || ""}</small>}
    </div>
  );
  const awayGoals = game ? firstNumberOrNull(game.awayScore, game.away_score) : null;
  const homeGoals = game ? firstNumberOrNull(game.homeScore, game.home_score) : null;

  return (
    <section className="cld-info" aria-label="Selected day">
      <header>
        <h2>{formatWeekday(iso)}, {formatMonthDay(iso)}</h2>
        <p>{dayDistanceText(iso, todayISO)}</p>
      </header>

      {game ? (
        <>
          <div className="cld-duel">
            {side(preview.awayTeam, preview.awayRecord, awayGoals)}
            <p><b>{done ? "Final" : "at"}</b>{preview.venue ? <small>{preview.venue}</small> : null}</p>
            {side(preview.homeTeam, preview.homeRecord, homeGoals)}
          </div>
          {preview.compare?.length ? (
            <dl className="cld-compare">
              {preview.compare.map((row) => (
                <div key={row.name}>
                  <dd className={row.better === "away" ? "is-best" : ""}>{row.away}</dd>
                  <dt>{row.name}</dt>
                  <dd className={row.better === "home" ? "is-best" : ""}>{row.home}</dd>
                </div>
              ))}
            </dl>
          ) : null}
          {preview.history?.length ? <p className="cld-info__line">{preview.history.join(". ")}</p> : null}
        </>
      ) : (
        <p className="cld-info__line">{others.length ? "Your club is off." : "No NHL games."}</p>
      )}

      {boxId || simLine ? (
        <div className="cld-info__do">
          {boxId ? <button type="button" className="cld-alt" onClick={() => onOpenBox(boxId)}>Box score</button> : null}
          {simLine ? <button type="button" className="cld-go" disabled={busy} onClick={onSim}>{simLine}</button> : null}
        </div>
      ) : null}

      {events.length ? (
        <>
          <h3>On this day</h3>
          <ul className="cld-events">
            {events.map((event) => (
              <li key={event.id || event.title}>
                <button type="button" className={String(event.priority || "").toUpperCase() === "CRITICAL" ? "is-key" : ""} onClick={() => onOpenEvent(event)}>
                  <b>{event.title || "League event"}</b>
                  {event.description && event.description !== event.title ? <small>{event.description}</small> : null}
                </button>
              </li>
            ))}
          </ul>
        </>
      ) : null}

      {injuries.length ? (
        <>
          <h3>Injuries</h3>
          <ul className="cld-lines">
            {injuries.map((row) => <li key={row.id}><b>{row.playerName}</b><small>{[row.injuryLabel, row.returnText].filter(Boolean).join(", ")}</small></li>)}
          </ul>
        </>
      ) : null}

      {others.length ? (
        <>
          <h3>Around the league</h3>
          <ul className="cld-slate">
            {others.map((row, index) => {
              const over = isCompletedGame(row);
              const id = over ? String(row.id || row.game_id || "").trim() : "";
              const away = getAwayTeam(row, allTeams);
              const homeTeam = getHomeTeam(row, allTeams);
              const words = <><span>{getTeamAbbreviation(away)} at {getTeamAbbreviation(homeTeam)}</span>{over ? <b>{getScoreLine(row)}</b> : null}</>;
              return <li key={getGameStableKey(row, index)}>{id ? <button type="button" title="Open the box score" onClick={() => onOpenBox(id)}>{words}</button> : words}</li>;
            })}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function CalendarChoices({ choices, stories, busyId, error, onChoose }) {
  const open = (Array.isArray(choices) ? choices : EMPTY_ARRAY).filter((row) => Array.isArray(row?.action_options) && row.action_options.length);
  if (!open.length && !error) return null;
  return (
    <section className="cld-choices" aria-label="Waiting on you">
      <h2>Waiting on you</h2>
      {error ? <p role="alert">{error}</p> : null}
      {open.map((row) => {
        const id = String(row.storyline_id || row.decision_id || row.id || "");
        const story = stories.find((item) => String(item.id) === id);
        return (
          <article key={id}>
            <b>{sanitizeDisplayText(row.headline || row.title || story?.headline || "A decision is waiting")}</b>
            {story?.cause ? <small>{story.cause}</small> : null}
            <div>
              {row.action_options.map((option) => (
                <button key={option.id} type="button" className="cld-alt" disabled={busyId === `${id}:${option.id}`} title={option.effect_summary || undefined} onClick={() => onChoose(id, option.id)}>
                  {busyId === `${id}:${option.id}` ? "Saving..." : option.label}
                </button>
              ))}
            </div>
          </article>
        );
      })}
    </section>
  );
}

function CalendarSeasonNumbers({ stats }) {
  const facts = stats.filter((row) => row.key !== "record");
  if (!facts.length) return null;
  return (
    <dl className="cld-season" aria-label="Season so far">
      {facts.map((row) => (
        <div key={row.key} title={row.tooltip || undefined}>
          <dt>{row.label}</dt>
          <dd>{row.value}</dd>
          {row.sub ? <small>{row.sub}</small> : null}
        </div>
      ))}
    </dl>
  );
}

function CalendarStandings({ activeTeam, allTeams, rows, name, onOpenFull }) {
  return (
    <section className="cld-table" aria-label="Standings">
      <header>
        <h2>{name}</h2>
        <button type="button" onClick={onOpenFull}>All standings</button>
      </header>
      {rows.length ? (
        <table>
          <thead><tr><th scope="col" colSpan={2}>Team</th><th scope="col">GP</th><th scope="col">W</th><th scope="col">L</th><th scope="col">OT</th><th scope="col">PTS</th></tr></thead>
          <tbody>
            {rows.map((row, index) => {
              const team = resolveStandingsTeamRow(row, allTeams);
              return (
                <tr key={row.id || getTeamId(team) || index} className={isSameTeam(team, activeTeam) ? "is-me" : ""}>
                  <td>{row.rank || index + 1}</td>
                  <td><span><TeamIdentityBadge team={team} size="cld" />{getTeamAbbreviation(team)}</span></td>
                  <td>{safeNumber(row.gp, 0)}</td>
                  <td>{safeNumber(row.w, 0)}</td>
                  <td>{safeNumber(row.l, 0)}</td>
                  <td>{safeNumber(row.otl, 0)}</td>
                  <td>{safeNumber(row.pts, 0)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : <p>Standings start on opening night.</p>}
    </section>
  );
}





function getGameStableKey(game, index = 0) {
  const gid = String(game?.id || game?.game_id || game?.gameId || "").trim();
  if (gid) return gid;

  const date = toISODate(game?.date || game?.game_date || game?.gameDate || "");
  const home = String(game?.homeId || game?.home_team_id || game?.home_id || game?.home || "");
  const away = String(game?.awayId || game?.away_team_id || game?.away_id || game?.away || "");
  const time = String(game?.time || game?.start_time || game?.startTime || "");

  return `${date}|${home}|${away}|${time}|${index}`;
}
















function TeamInitialBadge({ team, size = "small" }) {
  const abbr = getTeamAbbreviation(team);
  const seed = getTeamColorSeed(team);

  return (
    <span className={`nhlcal-team-badge size-${size}`} style={{ "--team-seed": seed }}>
      {abbr}
    </span>
  );
}

function getTeamLogoSrc(team) {
  if (!team) return null;

  const rawAbbr = String(getTeamAbbreviation(team) || "").toUpperCase();
  const mappedAbbr = TEAM_ABBR_LOGO_ALIASES[rawAbbr] || rawAbbr;
  const preferredName =
    TEAM_LOGO_NAME_OVERRIDES[mappedAbbr] || TEAM_LOGO_NAME_OVERRIDES[rawAbbr] || "";

  const candidates = [
    preferredName,
    TEAM_LOGO_NAME_OVERRIDES[rawAbbr],
    team.full_name,
    team.fullName,
    team.name,
    team.team_name,
    team.nickname,
    [team.city, team.name].filter(Boolean).join(" "),
    team.city,
    mappedAbbr,
    rawAbbr,
  ]
    .map((value) => String(value || "").trim())
    .filter(Boolean);

  const seen = new Set();

  for (let i = 0; i < candidates.length; i += 1) {
    const key = normalizeLogoToken(candidates[i]);
    if (!key || seen.has(key)) continue;
    seen.add(key);

    const src = TEAM_LOGO_MAP.get(key);
    if (src) return src;
  }

  // Shared resolver knows renamed clubs (e.g. Utah Mammoth → bundled crest).
  return getSharedTeamLogoSrc(team) || null;
}

function resolveStandingsTeamRow(row, allTeams = []) {
  if (!row) return null;

  const refs = [
    row.team,
    row.team_id,
    row.teamId,
    row.id,
    row.abbreviation,
    row.abbr,
    row.team_abbrev,
    row.team_abbreviation,
    row.name,
    row.team_name,
  ];

  let team = null;

  for (const ref of refs) {
    if (!ref) continue;
    team = findTeamByAny(allTeams, ref);
    if (team) break;
  }

  if (!team && row.team && typeof row.team === "object") {
    team = row.team;
  }

  if (!team) {
    team = normalizeTeam(row, 0);
  }

  return enrichTeamWithStandings(
    normalizeTeam(
      {
        ...team,
        abbreviation: resolveTeamAbbreviation({ ...team, ...row }),
        name: team.name || row.name || row.team_name,
        city: team.city || row.city,
        division: team.division || row.division,
        conference: team.conference || row.conference,
      },
      0
    ),
    [row]
  );
}

function TeamIdentityBadge({ team, size = "small" }) {
  const src = getTeamLogoSrc(team);
  const label = getTeamDisplayName(team);

  if (!src) return <TeamInitialBadge team={team} size={size} />;

  return (
    <span className={`nhlcal-team-logo size-${size}`}>
      <img src={src} alt={`${label} logo`} loading="lazy" />
    </span>
  );
}

function normalizeFranchiseState(rootState, controlledTeamId) {
  const allTeams = normalizeTeams(rootState);
  const activeTeam = findActiveTeam(rootState, allTeams, controlledTeamId);
  const games = normalizeGames(rootState, allTeams);
  const standings = normalizeStandings(rootState, allTeams);

  const players = normalizeArrayMerged(
    rootState.players,
    rootState.roster,
    rootState.player_stats,
    rootState.playerStats,
    rootState.skater_stats,
    rootState.skaters,
    rootState.league_players
  );

  const prospects = normalizeArrayMerged(
    rootState.prospects,
    rootState.pipeline,
    rootState.team_prospects,
    rootState.prospect_pool
  );

  const draftClass = normalizeArrayMerged(
    rootState.draft_class,
    rootState.draftClass,
    rootState.scouting?.draft_class,
    rootState.scouting?.draftClass,
    rootState.prospect_rankings,
    rootState.draft_board
  );

  const injuries = normalizeArrayMerged(
    rootState.injuries,
    rootState.injuries_recent,
    rootState.injuries_active,
    rootState.injury_log,
    rootState.injuryLog,
    rootState.injury_log_all,
    rootState.active_injuries
  );

  const leagueEvents = normalizeArrayMerged(
    rootState.storyline_events,
    rootState.storylineEvents,
    rootState.league_events,
    rootState.leagueEvents,
    rootState.timeline,
    rootState.news_events,
    rootState.newsEvents
  );

  const notifications = normalizeArrayMerged(
    rootState.notifications,
    rootState.inbox_notifications,
    rootState.office_notifications,
    rootState.messages
  );

  const inbox = normalizeArrayMerged(rootState.inbox, rootState.messages, rootState.notifications);

  return {
    currentDate:
      rootState.current_date ||
      rootState.currentDate ||
      rootState.date ||
      rootState.today ||
      rootState.nhl_today?.iso ||
      rootState.calendar_date ||
      rootState.franchise_today_iso ||
      new Date(),
    activeTeam,
    allTeams,
    games,
    standings,
    leagueEvents,
    notifications,
    players,
    prospects,
    injuries,
    draftClass,
    leagueState: rootState.league_state || rootState.leagueState || EMPTY_OBJECT,
    statsCentral: rootState.stats_central || rootState.statsCentral || EMPTY_OBJECT,
    preseasonPlayerStats:
      rootState.preseason_player_stats_snapshot ||
      rootState.preseasonPlayerStats ||
      EMPTY_OBJECT,
    finance: rootState.finance || rootState.finances || EMPTY_OBJECT,
    inbox,
  };
}

function mergeUniqueTeams(primary, extras) {
  const out = [];

  const pushIfNew = (team) => {
    if (!team) return;
    const exists = out.some((t) => isSameTeam(t, team));
    if (!exists) out.push(team);
  };

  (primary || []).forEach(pushIfNew);
  (extras || []).forEach(pushIfNew);

  return out;
}

function enrichTeamWithStandings(team, standings) {
  if (!team) return team;

  const row = (standings || []).find((r) => isSameTeam(r.team || r, team));
  if (!row) return team;

  return normalizeTeam(
    {
      ...team,
      wins: firstNumber(team.wins, row.wins, row.w),
      losses: firstNumber(team.losses, row.losses, row.l),
      otl: firstNumber(team.otl, row.otl, row.ot),
      points: firstNumber(team.points, row.points, row.pts),
      gp: firstNumber(team.gp, row.gp),
      goals_for: firstNumber(team.goals_for, row.goals_for, row.gf),
      goals_against: firstNumber(team.goals_against, row.goals_against, row.ga),
      pp_pct: firstNumber(team.pp_pct, row.pp_pct, row.power_play_pct),
      pk_pct: firstNumber(team.pk_pct, row.pk_pct, row.penalty_kill_pct),
    },
    0
  );
}

function normalizeTeams(rootState) {
  const candidates = normalizeArrayMerged(
    rootState.teams,
    rootState.all_teams,
    rootState.allTeams,
    rootState.league?.teams,
    rootState.franchise?.teams
  );

  if (candidates.length) {
    const baseTeams = candidates.map((team, index) => normalizeTeam(team, index));

    const standingRows = normalizeArrayMerged(
      rootState.standings,
      rootState.league_standings,
      rootState.leagueStandings
    );

    const fromStandings = standingRows.map((row, index) =>
      normalizeTeam(
        {
          id: row.team_id || row.teamId || row.id || `stand-${index}`,
          team_id: row.team_id || row.teamId || row.id || `stand-${index}`,
          abbreviation: row.team_abbrev || row.team_abbreviation || row.abbreviation || row.abbr,
          name: row.name || row.team_name || row.teamName || row.team || row.team_display_name,
          city: row.city || row.team_city || "",
          wins: row.w || row.wins,
          losses: row.l || row.losses,
          otl: row.otl || row.ot,
          points: row.pts || row.points,
          gp: row.gp || row.games_played,
          goals_for: row.gf || row.goals_for,
          goals_against: row.ga || row.goals_against,
          pp_pct: row.pp_pct || row.power_play_pct,
          pk_pct: row.pk_pct || row.penalty_kill_pct,
        },
        index + 1000
      )
    );

    return mergeUniqueTeams(baseTeams, fromStandings);
  }

  const team = rootState.team || rootState.user_team || rootState.selected_team || rootState.active_team;
  if (team) return [normalizeTeam(team, 0)];

  return [
    normalizeTeam(
      {
        id: "USER",
        abbreviation: "CLB",
        name: "Club",
        city: "",
        wins: 0,
        losses: 0,
        otl: 0,
        points: 0,
      },
      0
    ),
  ];
}

function normalizeTeam(team, index = 0) {
  if (!team || typeof team !== "object") {
    return {
      id: String(team || index),
      team_id: String(team || index),
      abbreviation: String(team || "TBD").slice(0, 3).toUpperCase(),
      name: String(team || "Team"),
      city: "",
      division: "League",
      conference: "League",
      wins: 0,
      losses: 0,
      otl: 0,
      points: 0,
      gp: 0,
      goals_for: 0,
      goals_against: 0,
      pp_pct: 0,
      pk_pct: 0,
    };
  }

  const wins = firstNumber(team.wins, team.w, team.record?.wins, team.record?.w);
  const losses = firstNumber(team.losses, team.l, team.record?.losses, team.record?.l);
  const otl = firstNumber(team.otl, team.ot, team.overtime_losses, team.record?.otl, team.record?.ot);
  const gp = firstNumber(team.gp, team.games_played, team.gamesPlayed, wins + losses + otl);

  return {
    ...team,
    id: getTeamId(team) || team.id || team.team_id || team.abbreviation || team.abbr || `team-${index}`,
    team_id: team.team_id || team.id || team.abbreviation || team.abbr || `team-${index}`,
    abbreviation: getTeamAbbreviation(team),
    name: team.name || team.team_name || team.nickname || team.full_name || team.fullName || getTeamAbbreviation(team),
    city: team.city || team.location || team.market || team.team_city || "",
    division: team.division || team.division_name || team.div || "League",
    conference: team.conference || team.conf || "League",
    wins,
    losses,
    otl,
    gp,
    points: firstNumber(team.points, team.pts, wins * 2 + otl),
    goals_for: firstNumber(team.goals_for, team.goalsFor, team.gf, team.stats?.goals_for, team.stats?.gf),
    goals_against: firstNumber(team.goals_against, team.goalsAgainst, team.ga, team.stats?.goals_against, team.stats?.ga),
    pp_pct: firstNumber(team.pp_pct, team.power_play_pct, team.powerPlayPct, team.stats?.pp_pct),
    pk_pct: firstNumber(team.pk_pct, team.penalty_kill_pct, team.penaltyKillPct, team.stats?.pk_pct),
    home_wins: firstNumber(team.home_wins, team.homeWins, team.home?.wins, team.record?.home_wins),
    home_losses: firstNumber(team.home_losses, team.homeLosses, team.home?.losses, team.record?.home_losses),
    home_otl: firstNumber(team.home_otl, team.homeOtl, team.home?.otl, team.record?.home_otl),
    road_wins: firstNumber(team.road_wins, team.away_wins, team.roadWins, team.away?.wins, team.record?.road_wins),
    road_losses: firstNumber(team.road_losses, team.away_losses, team.roadLosses, team.away?.losses, team.record?.road_losses),
    road_otl: firstNumber(team.road_otl, team.away_otl, team.roadOtl, team.away?.otl, team.record?.road_otl),
  };
}
function findActiveTeam(rootState, allTeams, controlledTeamId) {
  const direct =
    rootState.team ||
    rootState.user_team ||
    rootState.selected_team ||
    rootState.active_team ||
    rootState.franchise_team ||
    null;

  if (direct && typeof direct === "object") return normalizeTeam(direct, 0);

  const id =
    controlledTeamId ||
    direct ||
    rootState.user_team_id ||
    rootState.controlled_team_id ||
    rootState.selected_team_id ||
    rootState.gm_team_id ||
    rootState.team_id;

  const found = allTeams.find((team) => isSameTeamIdentifier(id, team));
  if (found) return found;

  return allTeams[0] || normalizeTeam({ abbreviation: "CLB", name: "Club", city: "" }, 0);
}

/*
 * GAME TIME DIAGNOSIS (Step 1)
 * Ingestion path:
 *   rootState.games / schedule / calendar / nhl_calendar_full (calendarExpanded) / schedule_upcoming (upcomingExpanded)
 *   → normalizeGames → normalizeGame (time fallback chain) → CalendarGameTile / GamePreviewCard / SelectedDayEventsPanel
 *   → normalizeGameTime (empty/null/undefined → "TBD")
 *
 * Live API trace (GET /api/franchise/state/heavy?include_nhl_calendar_full=true):
 *   nhl_calendar_full day.games[0] keys: home_id, away_id, home_name, away_name, home_abbr, away_abbr, game_id
 *   time/start_time/startTime/puck_drop/puckDrop/game_time: all absent on source objects.
 *
 * Backend (_nhl_calendar_full_with_slates, _build_schedule_upcoming in franchise_sim.py) serializes matchup
 * identity only — no broadcast time field is produced for franchise calendar slates.
 *
 * Verdict: CASE (a) — backend legitimately has no broadcast time yet; "TBD" is the correct terminal fallback.
 * NOT (b): no alternate field name exists in the payload for the fallback chain to pick up.
 * NOT (c): calendarExpanded/upcomingExpanded spread ...g; time is missing from the source object, not dropped by expansion literals.
 */
function normalizeGames(rootState, allTeams) {
  const calendarExpanded = [];
  const nhlFull = Array.isArray(rootState.nhl_calendar_full) ? rootState.nhl_calendar_full : EMPTY_ARRAY;

  nhlFull.forEach((day) => {
    const iso = day?.iso || day?.date || day?.calendar_iso || null;
    const dayGames = Array.isArray(day?.games) ? day.games : EMPTY_ARRAY;

    dayGames.forEach((g) => {
      calendarExpanded.push({
        ...g,
        date: g?.date || g?.game_date || iso,
        home_team_id: g?.home_team_id || g?.home_id || g?.homeTeamId || g?.home,
        away_team_id: g?.away_team_id || g?.away_id || g?.awayTeamId || g?.away,
        home_team:
          g?.home_team ||
          g?.homeTeam || {
            id: g?.home_id || g?.home_team_id || g?.home,
            abbreviation: g?.home_abbr || g?.homeAbbr,
            name: g?.home_name || g?.homeName,
          },
        away_team:
          g?.away_team ||
          g?.awayTeam || {
            id: g?.away_id || g?.away_team_id || g?.away,
            abbreviation: g?.away_abbr || g?.awayAbbr,
            name: g?.away_name || g?.awayName,
          },
      });
    });
  });

  const upcomingExpanded = [];
  const upcomingBlocks = Array.isArray(rootState.schedule_upcoming) ? rootState.schedule_upcoming : EMPTY_ARRAY;

  upcomingBlocks.forEach((day) => {
    const iso = day?.iso || day?.date || day?.calendar_iso || null;
    const dayGames = Array.isArray(day?.games) ? day.games : EMPTY_ARRAY;

    dayGames.forEach((g) => {
      upcomingExpanded.push({
        ...g,
        date: g?.date || g?.game_date || iso,
        home_team_id: g?.home_team_id || g?.home_id || g?.homeTeamId || g?.home,
        away_team_id: g?.away_team_id || g?.away_id || g?.awayTeamId || g?.away,
      });
    });
  });

  const candidates = normalizeArrayMerged(
    rootState.games,
    rootState.schedule,
    rootState.calendar,
    rootState.league_schedule,
    rootState.leagueSchedule,
    rootState.game_results,
    rootState.results,
    rootState.completed_games,
    calendarExpanded,
    upcomingExpanded,
    rootState.season?.games,
    rootState.season?.schedule,
    rootState.franchise?.schedule
  );

  const uniqueRaw = [];
  const seen = new Set();
  // The same game arrives from several lists, some without an id or team names. Two clubs
  // meet at most once a day, so date + clubs is the game; fill what the first copy lacks.
  const byClubs = new Map();
  const scored = (g) => g?.home_score != null || g?.homeScore != null || g?.home_goals != null;

  candidates.forEach((g, index) => {
    const dt = toISODate(g?.date || g?.game_date || g?.gameDate || g?.day || g?.start_date || "");
    const hid = getLooseTeamIdentifier(g?.home_team_id || g?.home_id || g?.homeTeamId || g?.home || g?.home_team || g?.homeTeam);
    const aid = getLooseTeamIdentifier(g?.away_team_id || g?.away_id || g?.awayTeamId || g?.away || g?.away_team || g?.awayTeam);
    const gid = String(g?.id || g?.game_id || g?.gameId || "").trim();
    const time = String(g?.time || g?.start_time || g?.startTime || g?.puck_drop || "").trim();

    const key = gid || `${dt}|${hid}|${aid}|${time}|${index}`;

    if (seen.has(key)) return;
    seen.add(key);
    const clubs = dt && hid && aid ? `${dt}|${hid}|${aid}` : "";
    if (clubs && byClubs.has(clubs)) {
      const at = byClubs.get(clubs);
      const [base, extra] = scored(g) && !scored(uniqueRaw[at]) ? [g, uniqueRaw[at]] : [uniqueRaw[at], g];
      const merged = { ...base };
      Object.entries(extra).forEach(([k, v]) => { if (merged[k] == null || merged[k] === "") merged[k] = v; });
      uniqueRaw[at] = merged;
      return;
    }
    if (clubs) byClubs.set(clubs, uniqueRaw.length);
    uniqueRaw.push(g);
  });

  return uniqueRaw
    .map((game, index) => normalizeGame(game, index, allTeams))
    .filter((game) => game.date);
}

function normalizeGame(game, index, allTeams) {
  if (!game || typeof game !== "object") {
    return {
      id: `game-${index}`,
      date: new Date(),
      homeId: null,
      awayId: null,
      homeTeam: null,
      awayTeam: null,
      time: "",
      status: "scheduled",
      completed: false,
      isFinal: false,
    };
  }

  const homeId =
    game.home_team_id ||
    game.homeTeamId ||
    game.home_id ||
    game.home ||
    game.home_team ||
    game.homeTeam ||
    game.home_abbr ||
    game.homeAbbr;

  const awayId =
    game.away_team_id ||
    game.awayTeamId ||
    game.away_id ||
    game.away ||
    game.away_team ||
    game.awayTeam ||
    game.away_abbr ||
    game.awayAbbr;

  const homeTeam =
    findTeamByAny(allTeams, homeId) ||
    normalizeTeam(game.home_team || game.homeTeam || game.home || homeId || "HOME", index);

  const awayTeam =
    findTeamByAny(allTeams, awayId) ||
    normalizeTeam(game.away_team || game.awayTeam || game.away || awayId || "AWAY", index);

  const homeScore = firstNumberOrNull(
    game.homeScore,
    game.home_score,
    game.home_goals,
    game.homeGoals,
    game.score?.home
  );

  const awayScore = firstNumberOrNull(
    game.awayScore,
    game.away_score,
    game.away_goals,
    game.awayGoals,
    game.score?.away
  );

  const explicitStatus = game.status || game.game_status || game.state || game.gameState || "";
  const normalizedStatus = String(explicitStatus || "").toLowerCase();

  const explicitFinalStatus = [
    "final",
    "completed",
    "complete",
    "played",
    "done",
    "simmed",
    "finished",
  ].includes(normalizedStatus);

  const explicitScheduledStatus = [
    "scheduled",
    "pregame",
    "preview",
    "upcoming",
    "not_started",
    "not-started",
    "ns",
  ].includes(normalizedStatus);

  const hasBothScores = homeScore !== null && awayScore !== null;
  const scoresAreTied = hasBothScores && Number(homeScore) === Number(awayScore);
  const zeroZero = hasBothScores && Number(homeScore) === 0 && Number(awayScore) === 0;

  const backendFinalFlag =
    game.completed === true ||
    game.is_final === true ||
    game.isFinal === true ||
    game.simmed === true ||
    game.played === true;

  // This is the important protection:
  // A game is final only when backend says final/completed/simmed AND scores are usable.
  // We do NOT let random placeholder 0-0 become a final.
  const isFinal =
    !explicitScheduledStatus &&
    hasBothScores &&
    !scoresAreTied &&
    (explicitFinalStatus || backendFinalFlag);

  const cleanHomeScore = isFinal ? Math.max(0, Math.round(Number(homeScore))) : null;
  const cleanAwayScore = isFinal ? Math.max(0, Math.round(Number(awayScore))) : null;

  return {
    ...game,
    id: game.id || game.game_id || game.gameId || `game-${index}`,
    date: game.date || game.game_date || game.gameDate || game.day || game.start_date || game.startDate,
    // TBD is expected here when the backend has not yet assigned a broadcast time for this game.
    time: game.time || game.start_time || game.startTime || game.puck_drop || game.puckDrop || "",
    homeId: getTeamId(homeTeam),
    awayId: getTeamId(awayTeam),
    homeTeam,
    awayTeam,
    homeScore: cleanHomeScore,
    awayScore: cleanAwayScore,
    status: isFinal ? "final" : explicitStatus || "scheduled",
    completed: isFinal,
    isFinal,
    hasScore: isFinal,
    scoreRejectedAsPlaceholder: Boolean(hasBothScores && !isFinal && (zeroZero || scoresAreTied)),
  };
}
function normalizeStandings(rootState, allTeams) {
  const candidates = normalizeArrayMerged(
    rootState.standings,
    rootState.league_standings,
    rootState.leagueStandings,
    rootState.season?.standings
  );

  if (candidates.length) {
    return candidates.map((row, index) => {
      const team =
        findTeamByAny(
          allTeams,
          row.team_id ||
            row.teamId ||
            row.id ||
            row.team ||
            row.abbreviation ||
            row.abbr ||
            row.name
        ) || normalizeTeam(row.team && typeof row.team === "object" ? row.team : row, index);

      const wins = firstNumber(row.wins, row.w, row.record?.wins, team.wins);
      const losses = firstNumber(row.losses, row.l, row.record?.losses, team.losses);
      const otl = firstNumber(row.otl, row.ot, row.overtime_losses, row.record?.otl, team.otl);
      const gp = firstNumber(row.gp, row.games_played, row.gamesPlayed, wins + losses + otl);
      const pts = firstNumber(row.points, row.pts, wins * 2 + otl, team.points);
      const abbreviation = resolveTeamAbbreviation({ ...team, ...row });

      return {
        ...row,
        team,
        id: getTeamId(team),
        abbreviation,
        abbr: abbreviation,
        gp,
        w: wins,
        l: losses,
        otl,
        pts,
        rank: firstNumber(row.rank, row.league_rank, row.division_rank, index + 1),
        pointPct: gp ? pts / (gp * 2) : 0,
        division: row.division || team.division || "League",
        conference: row.conference || team.conference || "League",
        goals_for: firstNumberOrNull(row.goals_for, row.gf, row.team?.goals_for, row.team?.gf),
        goals_against: firstNumberOrNull(row.goals_against, row.ga, row.team?.goals_against, row.team?.ga),
        pp_pct: firstNumberOrNull(row.pp_pct, row.power_play_pct, row.team?.pp_pct, row.team?.power_play_pct),
        pk_pct: firstNumberOrNull(row.pk_pct, row.penalty_kill_pct, row.team?.pk_pct, row.team?.penalty_kill_pct),
      };
    });
  }

  return allTeams.map((team, index) => {
    const wins = firstNumber(team.wins, team.w);
    const losses = firstNumber(team.losses, team.l);
    const otl = firstNumber(team.otl, team.ot);
    const gp = firstNumber(team.gp, wins + losses + otl);
    const pts = firstNumber(team.points, team.pts, wins * 2 + otl);
    const abbreviation = resolveTeamAbbreviation(team);

    return {
      team,
      id: getTeamId(team),
      abbreviation,
      abbr: abbreviation,
      gp,
      w: wins,
      l: losses,
      otl,
      pts,
      rank: index + 1,
      pointPct: gp ? pts / (gp * 2) : 0,
      division: team.division || "League",
      conference: team.conference || "League",
      goals_for: firstNumberOrNull(team.goals_for, team.goalsFor, team.gf),
      goals_against: firstNumberOrNull(team.goals_against, team.goalsAgainst, team.ga),
      pp_pct: firstNumberOrNull(team.pp_pct, team.power_play_pct, team.powerPlayPct),
      pk_pct: firstNumberOrNull(team.pk_pct, team.penalty_kill_pct, team.penaltyKillPct),
    };
  });
}

function buildMonthGrid(viewDate) {
  const year = viewDate.getFullYear();
  const month = viewDate.getMonth();

  const firstOfMonth = new Date(year, month, 1);
  const startDay = firstOfMonth.getDay();
  const gridStart = new Date(year, month, 1 - startDay);

  const cells = [];
  const daysInMonth = new Date(year, month + 1, 0).getDate();
  const total = Math.ceil((startDay + daysInMonth) / 7) * 7;

  for (let index = 0; index < total; index += 1) {
    const date = new Date(gridStart);
    date.setDate(gridStart.getDate() + index);

    cells.push({
      date,
      outsideMonth: date.getMonth() !== month,
    });
  }

  return cells;
}

function findStatsCentralTeamRow(statsCentral, team) {
  if (!statsCentral || !team) return null;

  const direct = statsCentral.user_team_stats || statsCentral.userTeamStats || statsCentral.team_stats;
  if (direct && typeof direct === "object" && !Array.isArray(direct)) {
    if (isSameTeam(direct, team) || isSameTeamIdentifier(direct.team_id || direct.teamId, team)) {
      return direct;
    }
  }

  const pools = normalizeArrayMerged(
    statsCentral.league_team_stats,
    statsCentral.leagueTeamStats,
    statsCentral.teams,
    statsCentral.team_rows
  );

  return (
    pools.find(
      (row) =>
        isSameTeamIdentifier(row?.team_id || row?.teamId || row?.abbr || row?.name, team) ||
        isSameTeam(row, team)
    ) || null
  );
}

function completedTeamGamesUpTo(games, activeTeam, currentDate) {
  const currentTime = startOfDay(toDateObject(currentDate) || new Date()).getTime();

  return games.filter((game) => {
    if (!isTeamGame(game, activeTeam) || !isCompletedGame(game)) return false;

    const date = toDateObject(game.date);
    if (date && startOfDay(date).getTime() > currentTime) return false;

    return true;
  });
}

function normalizePctValue(value) {
  const n = firstNumberOrNull(value);
  if (n === null) return null;
  if (n > 0 && n <= 1) return n * 100;
  return n;
}

function isUsableSpecialTeamsPct(value, gp = 0) {
  const n = normalizePctValue(value);
  if (n === null) return false;
  if (!Number.isFinite(n)) return false;
  if (n <= 0) return false;
  if (gp < 0) return false;
  return true;
}

function resolveMetricWithSource(candidates) {
  for (const candidate of candidates) {
    const n = firstNumberOrNull(candidate.value);
    if (n === null) continue;
    if (candidate.requirePositive && n <= 0) continue;
    if (candidate.allowZeroIfGp && n === 0 && candidate.gp <= 0) continue;
    return { value: n, source: candidate.source };
  }
  return { value: null, source: "unavailable" };
}

function deriveSpecialTeamsFromGames(games, activeTeam, currentDate) {
  const completed = completedTeamGamesUpTo(games, activeTeam, currentDate);
  if (!completed.length) return { ppPct: null, pkPct: null, ppg: 0, ppo: 0, ppga: 0, oppPpo: 0 };

  let ppg = 0;
  let ppo = 0;
  let ppga = 0;
  let oppPpo = 0;

  completed.forEach((game) => {
    const home = isHomeGame(game, activeTeam);
    const pick = (...keys) => {
      for (const key of keys) {
        const n = firstNumberOrNull(game?.[key]);
        if (n !== null) return n;
      }
      return 0;
    };

    if (home) {
      ppg += pick("home_pp_goals", "homePpg", "home_ppg", "pp_goals");
      ppo += pick("home_ppo", "homePpo", "ppo");
      ppga += pick("home_ppga", "homePpga", "away_pp_goals");
      oppPpo += pick("home_opp_ppo", "homeOppPpo", "away_ppo");
    } else {
      ppg += pick("away_pp_goals", "awayPpg", "away_ppg", "pp_goals");
      ppo += pick("away_ppo", "awayPpo", "ppo");
      ppga += pick("away_ppga", "awayPpga", "home_pp_goals");
      oppPpo += pick("away_opp_ppo", "awayOppPpo", "home_ppo");
    }
  });

  return {
    ppPct: ppo > 0 ? (ppg / ppo) * 100 : null,
    pkPct: oppPpo > 0 ? (1 - ppga / oppPpo) * 100 : null,
    ppg,
    ppo,
    ppga,
    oppPpo,
  };
}

function buildTeamSeasonStatsBundle(activeTeam, standings, games, statsCentral, currentDate) {
  const row = findStandingForTeam(standings, activeTeam);
  const scRow = findStatsCentralTeamRow(statsCentral, activeTeam);
  const scRates = deriveMatchupTeamRates(statsCentral, activeTeam);
  const completed = completedTeamGamesUpTo(games, activeTeam, currentDate);
  const ledgerGF = completed.reduce((total, game) => total + getTeamScoreFromGame(game, activeTeam), 0);
  const ledgerGA = completed.reduce((total, game) => total + getOpponentScoreFromGame(game, activeTeam), 0);
  const gp = firstNumber(row?.gp, completed.length, activeTeam?.gp, 0);
  const derivedST = deriveSpecialTeamsFromGames(games, activeTeam, currentDate);

  const goalsFor = resolveMetricWithSource([
    { value: completed.length ? ledgerGF : null, source: "completed_games" },
    { value: row?.goals_for ?? row?.gf, source: "standings", allowZeroIfGp: true, gp },
    { value: scRow?.goals_for ?? scRow?.gf ?? scRates.gf, source: "stats_central", requirePositive: true },
    { value: activeTeam?.goals_for ?? activeTeam?.goalsFor ?? activeTeam?.gf, source: "team_object", requirePositive: true },
  ]);

  const goalsAgainst = resolveMetricWithSource([
    { value: completed.length ? ledgerGA : null, source: "completed_games" },
    { value: row?.goals_against ?? row?.ga, source: "standings", allowZeroIfGp: true, gp },
    { value: scRow?.goals_against ?? scRow?.ga ?? scRates.ga, source: "stats_central", requirePositive: true },
    { value: activeTeam?.goals_against ?? activeTeam?.goalsAgainst ?? activeTeam?.ga, source: "team_object", requirePositive: true },
  ]);

  const ppCandidates = [
    derivedST.ppPct,
    row?.pp_pct,
    row?.power_play_pct,
    scRow?.pp_pct,
    scRow?.power_play_pct,
    scRates.pp_pct > 0 ? scRates.pp_pct : null,
    activeTeam?.pp_pct,
    activeTeam?.power_play_pct,
  ];

  let ppPct = null;
  let ppSource = "unavailable";
  for (const candidate of ppCandidates) {
    if (!isUsableSpecialTeamsPct(candidate, gp)) continue;
    ppPct = normalizePctValue(candidate);
    ppSource =
      candidate === derivedST.ppPct
        ? "completed_games"
        : candidate === row?.pp_pct || candidate === row?.power_play_pct
          ? "standings"
          : candidate === scRow?.pp_pct || candidate === scRow?.power_play_pct || candidate === scRates.pp_pct
            ? "stats_central"
            : "team_object";
    break;
  }

  const pkCandidates = [
    derivedST.pkPct,
    row?.pk_pct,
    row?.penalty_kill_pct,
    scRow?.pk_pct,
    scRow?.penalty_kill_pct,
    scRates.pk_pct > 0 ? scRates.pk_pct : null,
    activeTeam?.pk_pct,
    activeTeam?.penalty_kill_pct,
  ];

  let pkPct = null;
  let pkSource = "unavailable";
  for (const candidate of pkCandidates) {
    if (!isUsableSpecialTeamsPct(candidate, gp)) continue;
    pkPct = normalizePctValue(candidate);
    pkSource =
      candidate === derivedST.pkPct
        ? "completed_games"
        : candidate === row?.pk_pct || candidate === row?.penalty_kill_pct
          ? "standings"
          : candidate === scRow?.pk_pct || candidate === scRow?.penalty_kill_pct || candidate === scRates.pk_pct
            ? "stats_central"
            : "team_object";
    break;
  }

  return {
    row,
    gp,
    completedCount: completed.length,
    goalsFor,
    goalsAgainst,
    ppPct,
    pkPct,
    sources: {
      goalsFor: goalsFor.source,
      goalsAgainst: goalsAgainst.source,
      ppPct: ppSource,
      pkPct: pkSource,
    },
  };
}

function logCalendarStatsDebug(bundle, activeTeam, standings) {
  if (process.env.NODE_ENV === "production") return;

  const row = findStandingForTeam(standings, activeTeam);
  if (!row && standings?.length) {
    console.warn("[CalendarScreen] activeTeam not matched in standings:", getTeamDisplayName(activeTeam));
  }

  if (bundle.completedCount > 0 && bundle.goalsFor.value === 0 && bundle.goalsAgainst.value === 0) {
    console.warn("[CalendarScreen] Completed games exist but GF/GA calculated to zero.", {
      team: getTeamDisplayName(activeTeam),
      completedCount: bundle.completedCount,
    });
  }

  console.debug("[CalendarScreen] quick stats sources", {
    team: getTeamDisplayName(activeTeam),
    gf: bundle.goalsFor,
    ga: bundle.goalsAgainst,
    pp: { value: bundle.ppPct, source: bundle.sources.ppPct },
    pk: { value: bundle.pkPct, source: bundle.sources.pkPct },
  });
}

function buildQuickTeamStats(activeTeam, standings, games, currentDate, statsCentral, allTeams = []) {
  const bundle = buildTeamSeasonStatsBundle(activeTeam, standings, games, statsCentral, currentDate);
  logCalendarStatsDebug(bundle, activeTeam, standings);

  const row = bundle.row;
  const wins = firstNumber(row?.w, activeTeam?.wins, activeTeam?.w);
  const losses = firstNumber(row?.l, activeTeam?.losses, activeTeam?.l);
  const otl = firstNumber(row?.otl, activeTeam?.otl, activeTeam?.ot);
  const gp = firstNumber(row?.gp, bundle.completedCount, wins + losses + otl);
  const pts = firstNumber(row?.pts, activeTeam?.points, activeTeam?.pts, wins * 2 + otl);

  const homeRecord = calculateHomeRoadRecord(games, activeTeam, "home", currentDate);
  const roadRecord = calculateHomeRoadRecord(games, activeTeam, "road", currentDate);

  const goalsFor = bundle.goalsFor.value;
  const goalsAgainst = bundle.goalsAgainst.value;
  const ppPct = bundle.ppPct;
  const pkPct = bundle.pkPct;

  const rankContext = { standings, games, statsCentral, currentDate, allTeams };

  const sourceLabel = (key) => {
    const source = bundle.sources[key];
    if (!source || source === "unavailable") return "Data unavailable";
    if (source === "completed_games") return "Calculated from completed games";
    if (source === "standings") return "Loaded from league standings";
    if (source === "stats_central") return "Loaded from stats central";
    if (source === "team_object") return "Loaded from team season object";
    return source;
  };

  return [
    {
      key: "record",
      icon: "◉",
      label: "Record",
      value: `${wins}-${losses}-${otl}`,
      sub: `${pts} pts${gp ? ` · ${gp} GP` : ""}`,
      tone: "cyan",
      tooltip: "Loaded from league standings",
    },
    {
      key: "home",
      icon: "⌂",
      label: "Home",
      value: homeRecord.record,
      sub: `${homeRecord.points} pts`,
      tone: "neutral",
      tooltip: "Calculated from completed home games",
    },
    {
      key: "road",
      icon: "⌖",
      label: "Road",
      value: roadRecord.record,
      sub: `${roadRecord.points} pts`,
      tone: "neutral",
      tooltip: "Calculated from completed road games",
    },
    {
      key: "goals_for",
      icon: "◎",
      label: "Goals For",
      value: goalsFor === null ? "—" : safeNumber(goalsFor, 0),
      sub: resolveLeagueRankLabel(activeTeam, "goals_for", rankContext) || null,
      tone: "green",
      tooltip: sourceLabel("goalsFor"),
    },
    {
      key: "goals_against",
      icon: "△",
      label: "Goals Against",
      value: goalsAgainst === null ? "—" : safeNumber(goalsAgainst, 0),
      sub: resolveLeagueRankLabel(activeTeam, "goals_against", { ...rankContext, lowerIsBetter: true }) || null,
      tone: "danger",
      tooltip: sourceLabel("goalsAgainst"),
    },
    {
      key: "power_play",
      icon: "↯",
      label: "Power Play",
      value: ppPct === null ? "—" : formatPercentLoose(ppPct),
      sub: resolveLeagueRankLabel(activeTeam, "pp_pct", rankContext) || null,
      tone: "gold",
      tooltip: sourceLabel("ppPct") === "Data unavailable"
        ? "Special teams % unavailable until PP opportunities are logged"
        : sourceLabel("ppPct"),
    },
    {
      key: "penalty_kill",
      icon: "▣",
      label: "Penalty Kill",
      value: pkPct === null ? "—" : formatPercentLoose(pkPct),
      sub: resolveLeagueRankLabel(activeTeam, "pk_pct", rankContext) || null,
      tone: "blue",
      tooltip: sourceLabel("pkPct") === "Data unavailable"
        ? "Special teams % unavailable until shorthanded opportunities are logged"
        : sourceLabel("pkPct"),
    },
  ];
}

function isVerifiedRecord(team, standings) {
  const row = findStandingForTeam(standings, team);
  const gp = firstNumber(row?.gp, 0);
  return gp > 0;
}

function getVerifiedTeamRecord(team, standings) {
  if (!isVerifiedRecord(team, standings)) return null;
  return formatTeamRecord(team, standings);
}

function isVerifiedGoalMetric(bundle, key) {
  const metric = key === "goalsFor" ? bundle.goalsFor : bundle.goalsAgainst;
  if (metric.value === null || metric.value === undefined) return false;
  return ["completed_games", "standings", "stats_central"].includes(metric.source);
}

function isVerifiedSpecialTeamsBundle(bundle) {
  return bundle.ppPct !== null && bundle.pkPct !== null;
}

function isVerifiedGoalieLabel(value) {
  const text = String(value || "").trim();
  if (!text) return false;
  return !/tbd|—/i.test(text);
}

function isVerifiedMeetingLabel(value) {
  const text = String(value || "").trim();
  return Boolean(text && text !== "No recent meeting");
}

function isVerifiedSeriesLabel(value) {
  const text = String(value || "").trim();
  return Boolean(text && text !== "—");
}

function buildGamePreview(
  game,
  activeTeam,
  allTeams,
  previousTeamGame,
  standings,
  statsCentral,
  options = {}
) {
  const { isUserTeamGame = true } = options;

  if (!game) {
    return {
      game: null,
      homeTeam: null,
      awayTeam: null,
      isUserTeamGame,
      previewLabel: "Calendar Day",
      awayRecord: null,
      homeRecord: null,
      lines: [],
      analysis: [],
      missingFields: [],
    };
  }

  const homeTeam = enrichTeamWithStandings(getHomeTeam(game, allTeams), standings);
  const awayTeam = enrichTeamWithStandings(getAwayTeam(game, allTeams), standings);
  const userInGame = isTeamGame(game, activeTeam);
  const userOpponent = userInGame
    ? enrichTeamWithStandings(getOpponentFromGame(game, activeTeam, allTeams), standings)
    : null;

  const previewSideTeam = userInGame ? activeTeam : homeTeam;
  const previewOpponent = userInGame ? userOpponent : awayTeam;

  if (process.env.NODE_ENV !== "production" && (!homeTeam || !awayTeam)) {
    console.warn("[CalendarScreen] GamePreviewCard missing home/away team data.", {
      gameId: game.id,
      home: game.homeId || game.home,
      away: game.awayId || game.away,
    });
  }

  const missingFields = [];
  if (!homeTeam?.abbreviation && !homeTeam?.name) missingFields.push("home_team");
  if (!awayTeam?.abbreviation && !awayTeam?.name) missingFields.push("away_team");

  const activeGoalie = userInGame
    ? getProjectedGoalie(game, activeTeam, "active")
    : getProjectedGoalie(game, homeTeam, "active");
  const opponentGoalie = userInGame
    ? getProjectedGoalie(game, userOpponent, "opponent")
    : getProjectedGoalie(game, awayTeam, "opponent");

  const meetingGame = userInGame ? findLastMeeting(options.games || [], game, activeTeam, userOpponent, allTeams) : null;
  const lastMeeting = meetingGame
    ? getLastMeetingLabel(meetingGame, activeTeam, userOpponent)
    : "No recent meeting";
  const series = userInGame
    ? getSeasonSeriesLabel(game, activeTeam, userOpponent)
    : getSeasonSeriesLabel(game, homeTeam, awayTeam);

  const activeBundle = buildTeamSeasonStatsBundle(previewSideTeam, standings, options.games || [], statsCentral, options.currentDate);
  const oppBundle = buildTeamSeasonStatsBundle(previewOpponent, standings, options.games || [], statsCentral, options.currentDate);

  const venue =
    game.venue ||
    game.arena ||
    game.location ||
    getArenaName(homeTeam) ||
    null;

  const lines = [];

  lines.push({
    label: `Goalie (${getTeamAbbreviation(previewSideTeam)})`,
    value: isVerifiedGoalieLabel(activeGoalie) ? activeGoalie : "Starter TBD",
  });

  lines.push({
    label: `Goalie (${getTeamAbbreviation(previewOpponent)})`,
    value: isVerifiedGoalieLabel(opponentGoalie) ? opponentGoalie : "Starter TBD",
  });

  if (isVerifiedMeetingLabel(lastMeeting)) {
    lines.push({ label: "Last Meeting", value: lastMeeting });
  }

  if (isVerifiedSeriesLabel(series)) {
    lines.push({ label: "Season Series", value: series });
  }

  const analysis = [];

  if (isVerifiedGoalMetric(activeBundle, "goalsFor") && isVerifiedGoalMetric(activeBundle, "goalsAgainst")) {
    analysis.push({
      label: `${getTeamAbbreviation(previewSideTeam)} GF / GA`,
      value: `${safeNumber(activeBundle.goalsFor.value, 0)} / ${safeNumber(activeBundle.goalsAgainst.value, 0)}`,
    });
  }

  if (isVerifiedGoalMetric(oppBundle, "goalsFor") && isVerifiedGoalMetric(oppBundle, "goalsAgainst")) {
    analysis.push({
      label: `${getTeamAbbreviation(previewOpponent)} GF / GA`,
      value: `${safeNumber(oppBundle.goalsFor.value, 0)} / ${safeNumber(oppBundle.goalsAgainst.value, 0)}`,
    });
  }

  if (isVerifiedSpecialTeamsBundle(activeBundle)) {
    analysis.push({
      label: `${getTeamAbbreviation(previewSideTeam)} PP / PK`,
      value: `${formatPercentLoose(activeBundle.ppPct)} / ${formatPercentLoose(activeBundle.pkPct)}`,
    });
  }

  if (isVerifiedSpecialTeamsBundle(oppBundle)) {
    analysis.push({
      label: `${getTeamAbbreviation(previewOpponent)} PP / PK`,
      value: `${formatPercentLoose(oppBundle.ppPct)} / ${formatPercentLoose(oppBundle.pkPct)}`,
    });
  }

  // Both clubs side by side, in the same away / home order as the logos above them.
  const sideIsHome = isSameTeam(previewSideTeam, homeTeam);
  const compare = [];
  const perGame = (bundle, key) => (isVerifiedGoalMetric(bundle, key) && bundle.gp > 0 ? bundle[key].value / bundle.gp : null);
  const addCompare = (name, side, other, show, lowWins = false) => {
    if (side === null || other === null) return;
    const [away, home] = sideIsHome ? [other, side] : [side, other];
    const same = show(away) === show(home);
    compare.push({ name, away: show(away), home: show(home), better: same ? "" : (away > home) !== lowWins ? "away" : "home" });
  };
  addCompare("Goals a game", perGame(activeBundle, "goalsFor"), perGame(oppBundle, "goalsFor"), (v) => v.toFixed(2));
  addCompare("Goals against", perGame(activeBundle, "goalsAgainst"), perGame(oppBundle, "goalsAgainst"), (v) => v.toFixed(2), true);
  if (isVerifiedSpecialTeamsBundle(activeBundle) && isVerifiedSpecialTeamsBundle(oppBundle)) {
    addCompare("Power play", activeBundle.ppPct, oppBundle.ppPct, formatPercentLoose);
    addCompare("Penalty kill", activeBundle.pkPct, oppBundle.pkPct, formatPercentLoose);
  }
  const goalies = [activeGoalie, opponentGoalie].map((name) => (isVerifiedGoalieLabel(name) ? name : ""));
  if (goalies[0] || goalies[1]) {
    const [away, home] = sideIsHome ? [goalies[1], goalies[0]] : goalies;
    compare.push({ name: "Goalie", away: away || "Not set", home: home || "Not set", better: "" });
  }
  const history = [];
  if (isVerifiedMeetingLabel(lastMeeting)) history.push(`Last meeting: ${lastMeeting}`);
  if (isVerifiedSeriesLabel(series)) history.push(`Season series: ${series}`);

  return {
    game,
    homeTeam,
    awayTeam,
    userOpponent,
    compare,
    history,
    isUserTeamGame: isUserTeamGame && userInGame,
    previewLabel: isUserTeamGame && userInGame ? "Game Preview" : "League Game Preview",
    venue,
    missingFields,
    awayRecord: getVerifiedTeamRecord(awayTeam, standings),
    homeRecord: getVerifiedTeamRecord(homeTeam, standings),
    lines,
    analysis,
  };
}

function buildLeagueStandings(standings, allTeams) {
  const rows = standings
    .map((row) => ({
      ...row,
      team: resolveStandingsTeamRow(row, allTeams),
    }))
    .sort((a, b) => {
      if (b.pts !== a.pts) return b.pts - a.pts;
      if (b.pointPct !== a.pointPct) return b.pointPct - a.pointPct;
      if (b.w !== a.w) return b.w - a.w;
      return getTeamDisplayName(a.team).localeCompare(getTeamDisplayName(b.team));
    });

  return {
    label: "League Standings",
    rows: rows.map((row, index) => ({
      ...row,
      rank: index + 1,
    })),
  };
}

function buildDivisionStandings(standings, allTeams, activeTeam) {
  const division = getDivisionName(activeTeam);
  const filtered = (standings || []).filter((row) => {
    const team = resolveStandingsTeamRow(row, allTeams);
    const rowDiv = String(row.division || team?.division || "").trim();
    if (!division || division === "League") return true;
    return rowDiv && rowDiv.toLowerCase() === String(division).toLowerCase();
  });
  const scope = filtered.length ? filtered : standings;
  return buildLeagueStandings(scope, allTeams);
}


function deriveMatchupTeamRates(statsCentral, team) {
  const rows = Array.isArray(statsCentral?.league_team_stats) ? statsCentral.league_team_stats : EMPTY_ARRAY;

  if (!rows.length || !team) return { gf: 0, ga: 0, pp_pct: 0, pk_pct: 0 };

  const row =
    rows.find(
      (r) =>
        isSameTeamIdentifier(r.team_id || r.teamId || r.abbr || r.abbreviation || r.name, team) ||
        isSameTeam(r, team)
    ) || null;

  if (!row) return { gf: 0, ga: 0, pp_pct: 0, pk_pct: 0 };

  return {
    gf: firstNumber(row.gf, row.goals_for),
    ga: firstNumber(row.ga, row.goals_against),
    pp_pct: firstNumberOrNull(row.pp_pct, row.power_play_pct) || 0,
    pk_pct: firstNumberOrNull(row.pk_pct, row.penalty_kill_pct) || 0,
  };
}

function buildScheduleDiagnostics(teamGames, activeTeam, currentDate, standings) {
  const sortedGames = [...teamGames].sort(sortGamesByDate);
  const backToBacks = countBackToBacks(sortedGames);
  const threeInFour = countThreeInFour(sortedGames);
  const longestRoadTripData = getLongestRoadTrip(sortedGames, activeTeam);
  const currentStreak = getCurrentStreak(sortedGames, activeTeam, currentDate);
  const nextTen = getNextGames(sortedGames, currentDate, 10);

  const divisionOpponents = nextTen.filter((game) => {
    const opponent = getOpponentFromGame(game, activeTeam, []);
    return getDivisionName(opponent) === getDivisionName(activeTeam);
  }).length;

  const topOpponentGames = nextTen.filter((game) => {
    const opponent = getOpponentFromGame(game, activeTeam, []);
    const row = findStandingForTeam(standings, opponent);
    return row && row.pointPct >= 0.6;
  }).length;

  return {
    backToBacks,
    backToBackRank: backToBacks ? "Monitor fatigue" : "Clean stretch",
    threeInFour,
    threeInFourRank: threeInFour ? "Travel risk" : "Stable spacing",
    longestRoadTrip: longestRoadTripData.length ? `${longestRoadTripData.length} games` : "0 games",
    longestRoadTripDates: longestRoadTripData.label || "No road trip loaded",
    currentStreak: currentStreak.label,
    currentStreakSub: currentStreak.sub,
    scheduleStrengthLabel:
      topOpponentGames >= 4 ? "Difficult" : topOpponentGames >= 2 ? "Balanced" : "Manageable",
    nextTenDivisionOpponents: divisionOpponents,
    nextTenTopOpponents: topOpponentGames,
  };
}

function sortGamesByDate(a, b) {
  const ad = startOfDay(toDateObject(a?.date) || new Date(0)).getTime();
  const bd = startOfDay(toDateObject(b?.date) || new Date(0)).getTime();

  if (ad !== bd) return ad - bd;

  return String(a?.time || "").localeCompare(String(b?.time || ""));
}



function calculateHomeRoadRecord(games, activeTeam, type, currentDate) {
  const filtered = games.filter((game) => {
    if (!isTeamGame(game, activeTeam)) return false;
    if (!isCompletedGame(game)) return false;

    const date = toDateObject(game.date);
    const current = toDateObject(currentDate);

    if (date && current && startOfDay(date).getTime() > startOfDay(current).getTime()) return false;

    const home = isHomeGame(game, activeTeam);
    return type === "home" ? home : !home;
  });

  let wins = 0;
  let losses = 0;
  let otl = 0;

  filtered.forEach((game) => {
    const result = getGameResult(game, activeTeam);
    if (result === "W") wins += 1;
    if (result === "L") losses += 1;
    if (result === "OTL") otl += 1;
  });

  return {
    wins,
    losses,
    otl,
    points: wins * 2 + otl,
    record: `${wins}-${losses}-${otl}`,
  };
}

function calculateGoalsFor(games, activeTeam, currentDate = null) {
  return games.reduce((total, game) => {
    if (!isTeamGame(game, activeTeam) || !isCompletedGame(game)) return total;

    if (currentDate) {
      const date = toDateObject(game.date);
      const current = toDateObject(currentDate);
      if (date && current && startOfDay(date).getTime() > startOfDay(current).getTime()) return total;
    }

    return total + getTeamScoreFromGame(game, activeTeam);
  }, 0);
}

function calculateGoalsAgainst(games, activeTeam, currentDate = null) {
  return games.reduce((total, game) => {
    if (!isTeamGame(game, activeTeam) || !isCompletedGame(game)) return total;

    if (currentDate) {
      const date = toDateObject(game.date);
      const current = toDateObject(currentDate);
      if (date && current && startOfDay(date).getTime() > startOfDay(current).getTime()) return total;
    }

    return total + getOpponentScoreFromGame(game, activeTeam);
  }, 0);
}

function countBackToBacks(games) {
  let count = 0;

  for (let index = 1; index < games.length; index += 1) {
    const previous = toDateObject(games[index - 1].date);
    const current = toDateObject(games[index].date);
    if (!previous || !current) continue;

    const diff = Math.round((startOfDay(current).getTime() - startOfDay(previous).getTime()) / 86400000);
    if (diff === 1) count += 1;
  }

  return count;
}

function countThreeInFour(games) {
  let count = 0;

  for (let index = 0; index < games.length - 2; index += 1) {
    const first = toDateObject(games[index].date);
    const third = toDateObject(games[index + 2].date);
    if (!first || !third) continue;

    const diff = Math.round((startOfDay(third).getTime() - startOfDay(first).getTime()) / 86400000);
    if (diff <= 3) count += 1;
  }

  return count;
}

function getLongestRoadTrip(games, activeTeam) {
  let currentTrip = [];
  let bestTrip = [];

  games.forEach((game) => {
    if (!isHomeGame(game, activeTeam)) {
      currentTrip.push(game);

      if (currentTrip.length > bestTrip.length) {
        bestTrip = [...currentTrip];
      }
    } else {
      currentTrip = [];
    }
  });

  if (!bestTrip.length) {
    return {
      length: 0,
      label: "",
    };
  }

  const first = bestTrip[0];
  const last = bestTrip[bestTrip.length - 1];

  return {
    length: bestTrip.length,
    label: `${formatMonthDay(first.date)} - ${formatMonthDay(last.date)}`,
  };
}

function getCurrentStreak(games, activeTeam, currentDate) {
  const current = startOfDay(toDateObject(currentDate) || new Date()).getTime();

  const completed = games
    .filter((game) => {
      const date = toDateObject(game.date);
      return date && startOfDay(date).getTime() <= current && isCompletedGame(game);
    })
    .sort(sortGamesByDate)
    .reverse();

  if (!completed.length) {
    return {
      label: "—",
      sub: "No completed games",
    };
  }

  const firstResult = getGameResult(completed[0], activeTeam);

  if (!["W", "L", "OTL", "T"].includes(firstResult)) {
    return {
      label: "—",
      sub: "No valid streak data",
    };
  }

  let count = 0;

  for (const game of completed) {
    const result = getGameResult(game, activeTeam);
    if (result !== firstResult) break;
    count += 1;
  }

  const previous = completed[0];
  const opponent = getOpponentFromGame(previous, activeTeam, []);

  const resultWord =
    firstResult === "W"
      ? "win"
      : firstResult === "OTL"
        ? "OT loss"
        : firstResult === "T"
          ? "tie"
          : "loss";

  return {
    label: `${firstResult}${count}`,
    sub: `Last ${resultWord}: ${formatMonthDay(previous.date)} ${getTeamAbbreviation(opponent)}`,
  };
}

function getNextGames(games, currentDate, limit = 10) {
  const current = startOfDay(toDateObject(currentDate) || new Date()).getTime();

  return games
    .filter((game) => {
      const date = toDateObject(game.date);
      return date && startOfDay(date).getTime() >= current && !isCompletedGame(game);
    })
    .sort(sortGamesByDate)
    .slice(0, limit);
}

function getProjectedGoalie(game, team, type) {
  if (!game || !team) return "Projected goalie TBD";

  const teamId = getTeamId(team);
  const abbr = getTeamAbbreviation(team);

  const directKeys = [
    `${abbr}_goalie`,
    `${abbr?.toLowerCase()}_goalie`,
    `${teamId}_goalie`,
    type === "active" ? "active_goalie" : "opponent_goalie",
    type === "active" ? "user_goalie" : "opp_goalie",
  ];

  for (const key of directKeys) {
    if (game[key]) return formatGoalieValue(game[key]);
  }

  const isHome = isSameTeam(game.homeTeam, team);

  const goalie =
    (isHome
      ? game.home_goalie || game.homeGoalie || game.projected_home_goalie || game.projectedHomeGoalie
      : game.away_goalie || game.awayGoalie || game.projected_away_goalie || game.projectedAwayGoalie) || null;

  return goalie ? formatGoalieValue(goalie) : "Projected goalie TBD";
}

function formatGoalieValue(goalie) {
  if (!goalie) return "Projected goalie TBD";
  if (typeof goalie === "string") return goalie;

  const name = goalie.name || goalie.player_name || goalie.full_name || "Goalie";
  const savePct = firstNumberOrNull(goalie.save_pct, goalie.savePct, goalie.sv_pct, goalie.svPct);

  if (savePct !== null) return `${name} · ${formatSavePct(savePct)}`;
  return name;
}

function findLastMeeting(games, game, activeTeam, opponent, allTeams = []) {
  if (!opponent || !activeTeam || !Array.isArray(games)) return null;
  const gameTime = startOfDay(toDateObject(game?.date) || new Date()).getTime();
  const gameKey = game?.id || game?.game_id || null;
  return (
    games
      .filter((g) => {
        if (!g || !isTeamGame(g, activeTeam) || !isCompletedGame(g)) return false;
        if (gameKey && (g.id || g.game_id) === gameKey) return false;
        const d = toDateObject(g.date);
        if (!d || startOfDay(d).getTime() >= gameTime) return false;
        return isSameTeam(getOpponentFromGame(g, activeTeam, allTeams), opponent);
      })
      .sort(sortGamesByDate)
      .reverse()[0] || null
  );
}

function getLastMeetingLabel(previousTeamGame, activeTeam, opponent) {
  if (!previousTeamGame) return "No recent meeting";
  if (!opponent) return getScoreLine(previousTeamGame);

  const result = getGameResult(previousTeamGame, activeTeam);
  // The club's own goals first, so a win reads 4-2 and not 2-4.
  const score = `${getTeamScoreFromGame(previousTeamGame, activeTeam)}-${getOpponentScoreFromGame(previousTeamGame, activeTeam)}`;
  const date = formatMonthDay(previousTeamGame.date);

  return `${date}, ${result} ${score}`;
}

function getSeasonSeriesLabel(game, activeTeam, opponent) {
  if (!game) return "—";

  const userSeriesWins = firstNumberOrNull(
    game.user_series_wins,
    game.series?.user_wins,
    game.series?.active_wins,
    game.series_record?.wins
  );

  const oppSeriesWins = firstNumberOrNull(
    game.opponent_series_wins,
    game.series?.opponent_wins,
    game.series?.opp_wins,
    game.series_record?.losses
  );

  const ties = firstNumberOrNull(game.series_ties, game.series?.ties, game.series_record?.otl);

  if (userSeriesWins !== null || oppSeriesWins !== null || ties !== null) {
    return `${userSeriesWins || 0} - ${oppSeriesWins || 0} - ${ties || 0}`;
  }

  const activeAbbr = getTeamAbbreviation(activeTeam);
  const opponentAbbr = getTeamAbbreviation(opponent);

  if (game.season_series || game.seasonSeries) {
    return String(game.season_series || game.seasonSeries)
      .replaceAll("{USER}", activeAbbr)
      .replaceAll("{OPP}", opponentAbbr);
  }

  return "—";
}


function resolveLeagueRankLabel(activeTeam, metricKey, options = {}) {
  const { standings = [], statsCentral = {}, allTeams = [] } = options;

  const totalTeams = allTeams.length || standings.length || 32;
  const scRow = findStatsCentralTeamRow(statsCentral, activeTeam);

  const rankFieldByMetric = {
    goals_for: ["gf_league_rank", "goals_for_league_rank"],
    goals_against: ["ga_league_rank", "goals_against_league_rank"],
    pp_pct: ["pp_pct_league_rank", "pp_league_rank", "power_play_league_rank"],
    pk_pct: ["pk_pct_league_rank", "pk_league_rank", "penalty_kill_league_rank"],
  };

  for (const field of rankFieldByMetric[metricKey] || []) {
    const rank = firstNumberOrNull(scRow?.[field]);
    if (rank !== null && rank > 0) {
      return `League #${rank} of ${totalTeams}`;
    }
  }

  return "";
}

function findStandingForTeam(standings, team) {
  if (!team || !standings?.length) return null;

  const direct = standings.find((row) => isSameTeam(row.team || row, team));
  if (direct) return direct;

  const abbr = getTeamAbbreviation(team).toLowerCase();
  if (abbr && abbr !== "TBD") {
    const byAbbr = standings.find((row) => {
      const candidate = row.team || row;
      return getTeamAbbreviation(candidate).toLowerCase() === abbr;
    });
    if (byAbbr) return byAbbr;
  }

  const teamId = getTeamId(team).toLowerCase();
  if (teamId) {
    return (
      standings.find((row) => {
        const candidate = row.team || row;
        return (
          String(row.team_id || row.teamId || row.id || "").toLowerCase() === teamId ||
          getTeamId(candidate).toLowerCase() === teamId
        );
      }) || null
    );
  }

  return null;
}

function findTeamByAny(teams, value) {
  if (!value) return null;

  if (typeof value === "object") {
    const id = getTeamId(value);
    return teams.find((team) => isSameTeamIdentifier(id, team) || isSameTeam(team, value)) || null;
  }

  return teams.find((team) => isSameTeamIdentifier(value, team)) || null;
}

function getHomeTeam(game, allTeams = []) {
  return (
    game?.homeTeam ||
    findTeamByAny(allTeams, game?.homeId || game?.home_team_id || game?.homeTeamId || game?.home) ||
    normalizeTeam(game?.home_team || game?.homeTeam || game?.home || "HOME")
  );
}

function getAwayTeam(game, allTeams = []) {
  return (
    game?.awayTeam ||
    findTeamByAny(allTeams, game?.awayId || game?.away_team_id || game?.awayTeamId || game?.away) ||
    normalizeTeam(game?.away_team || game?.awayTeam || game?.away || "AWAY")
  );
}

function getOpponentFromGame(game, activeTeam, allTeams = []) {
  if (!game || !activeTeam) return null;

  const home = getHomeTeam(game, allTeams);
  const away = getAwayTeam(game, allTeams);

  if (isSameTeam(home, activeTeam)) return away;
  if (isSameTeam(away, activeTeam)) return home;

  return home || away || null;
}

function isTeamGame(game, activeTeam) {
  if (!game || !activeTeam) return false;

  if (isSameTeam(game.homeTeam, activeTeam) || isSameTeam(game.awayTeam, activeTeam)) {
    return true;
  }

  const activeId = getTeamId(activeTeam);
  const homeRef = game.homeId || game.home_team_id || game.homeTeamId || game.home;
  const awayRef = game.awayId || game.away_team_id || game.awayTeamId || game.away;

  return (
    isSameTeamIdentifier(homeRef, activeTeam) ||
    isSameTeamIdentifier(awayRef, activeTeam) ||
    isSameTeamIdentifier(homeRef, activeId) ||
    isSameTeamIdentifier(awayRef, activeId)
  );
}

function isHomeGame(game, activeTeam) {
  if (!game || !activeTeam) return false;
  return isSameTeam(game.homeTeam, activeTeam);
}

function isCompletedGame(game) {
  if (!game) return false;

  if (game.completed === true || game.isFinal === true || game.is_final === true) {
    return hasValidFinalScore(game);
  }

  const status = String(game.status || game.game_status || game.state || "").toLowerCase();

  if (!["final", "completed", "complete", "played", "done", "simmed", "finished"].includes(status)) {
    return false;
  }

  return hasValidFinalScore(game);
}


function hasValidFinalScore(game) {
  if (!game) return false;

  const home = firstNumberOrNull(
    game.homeScore,
    game.home_score,
    game.home_goals,
    game.homeGoals,
    game.score?.home
  );

  const away = firstNumberOrNull(
    game.awayScore,
    game.away_score,
    game.away_goals,
    game.awayGoals,
    game.score?.away
  );

  if (home === null || away === null) return false;

  const h = Number(home);
  const a = Number(away);

  if (!Number.isFinite(h) || !Number.isFinite(a)) return false;
  if (h < 0 || a < 0) return false;

  // Final hockey games cannot end tied.
  // This also kills fake 0-0 finals.
  if (h === a) return false;

  return true;
}
function getGameResult(game, activeTeam) {
  if (!game || !activeTeam || !isCompletedGame(game)) return "—";

  const teamScore = getTeamScoreFromGame(game, activeTeam);
  const oppScore = getOpponentScoreFromGame(game, activeTeam);

  if (teamScore === null || oppScore === null) return "—";

  if (teamScore > oppScore) return "W";

  const overtime =
    game.overtime ||
    game.went_ot ||
    game.wentOT ||
    game.ot ||
    String(game.result_type || game.resultType || "").toLowerCase().includes("ot") ||
    String(game.period_final || "").toLowerCase().includes("ot");

  if (teamScore < oppScore && overtime) return "OTL";
  if (teamScore < oppScore) return "L";

  return "—";
}


function getTeamScoreFromGame(game, team) {
  if (!game || !team || !isCompletedGame(game)) return null;

  const isHome = isSameTeam(game.homeTeam, team);

  const score = isHome
    ? firstNumberOrNull(game.homeScore, game.home_score, game.home_goals, game.homeGoals, game.score?.home)
    : firstNumberOrNull(game.awayScore, game.away_score, game.away_goals, game.awayGoals, game.score?.away);

  return score === null ? null : Math.max(0, Math.round(Number(score)));
}

function getOpponentScoreFromGame(game, team) {
  if (!game || !team || !isCompletedGame(game)) return null;

  const isHome = isSameTeam(game.homeTeam, team);

  const score = isHome
    ? firstNumberOrNull(game.awayScore, game.away_score, game.away_goals, game.awayGoals, game.score?.away)
    : firstNumberOrNull(game.homeScore, game.home_score, game.home_goals, game.homeGoals, game.score?.home);

  return score === null ? null : Math.max(0, Math.round(Number(score)));
}

function getScoreLine(game) {
  if (!game || !isCompletedGame(game)) return "—";

  const away = firstNumberOrNull(
    game.awayScore,
    game.away_score,
    game.away_goals,
    game.awayGoals,
    game.score?.away
  );

  const home = firstNumberOrNull(
    game.homeScore,
    game.home_score,
    game.home_goals,
    game.homeGoals,
    game.score?.home
  );

  if (away === null || home === null) return "—";

  const a = Math.max(0, Math.round(Number(away)));
  const h = Math.max(0, Math.round(Number(home)));

  if (!Number.isFinite(a) || !Number.isFinite(h)) return "—";
  if (a === h) return "—";

  return `${a}-${h}`;
}
function getLooseTeamIdentifier(value) {
  if (!value) return "";

  if (typeof value === "object") {
    return (
      value.id ||
      value.team_id ||
      value.teamId ||
      value.abbreviation ||
      value.abbr ||
      value.short_name ||
      value.name ||
      value.full_name ||
      ""
    );
  }

  return String(value || "");
}

function getTeamId(team) {
  if (!team || typeof team !== "object") return String(team || "");

  return String(
    team.id ||
      team.team_id ||
      team.teamId ||
      team.abbreviation ||
      team.abbr ||
      team.short_name ||
      team.name ||
      ""
  );
}

function getTeamDisplayName(team) {
  if (!team) return "Club";
  if (typeof team === "string") return team;

  return (
    team.full_name ||
    team.fullName ||
    team.name ||
    team.team_name ||
    team.nickname ||
    team.abbreviation ||
    team.abbr ||
    "Club"
  );
}


function lookupNhlAbbrFromLabel(label) {
  const raw = String(label || "")
    .trim()
    .toLowerCase()
    .replace(/\./g, "")
    .replace(/\s+/g, " ");
  if (!raw) return "";
  if (NHL_NAME_TO_ABBR[raw]) return NHL_NAME_TO_ABBR[raw];

  // Disambiguate New York clubs — never collapse to a single abbr from "new york" alone.
  if (raw === "new york" || raw === "ny") return "";

  const keys = Object.keys(NHL_NAME_TO_ABBR).sort((a, b) => b.length - a.length);
  for (const key of keys) {
    if (key.length < 4) continue;
    if (raw.includes(key)) return NHL_NAME_TO_ABBR[key];
  }
  return "";
}

function canonicalizeTeamAbbr(raw) {
  const cleaned = String(raw || "")
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "");
  if (!cleaned) return "";
  if (TEAM_ABBR_LOGO_ALIASES[cleaned]) return TEAM_ABBR_LOGO_ALIASES[cleaned];
  if (KNOWN_NHL_ABBRS.has(cleaned)) return cleaned;
  // Ambiguous / broken truncations — never show these on the board.
  if (cleaned === "NEW" || cleaned === "NY") return "";
  return cleaned.length >= 2 && cleaned.length <= 3 ? cleaned : cleaned.slice(0, 3);
}

function sanitizeExplicitTeamAbbr(raw) {
  const cleaned = String(raw || "")
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "");
  // A bare engine id ("22") is not an abbreviation — fall through to the name.
  if (/^\d+$/.test(cleaned)) return "";
  return cleaned || "";
}

function getExplicitTeamAbbreviation(team) {
  if (!team || typeof team !== "object") return "";

  const raw =
    team.abbreviation ||
    team.abbr ||
    team.team_abbrev ||
    team.team_abbreviation ||
    team.short_name ||
    team.shortName ||
    team.code ||
    "";

  return sanitizeExplicitTeamAbbr(raw);
}

export function resolveTeamAbbreviation(team) {
  if (!team) return "TBD";

  if (typeof team === "string") {
    const fromName = lookupNhlAbbrFromLabel(team);
    if (fromName) return fromName;
    const asAbbr = canonicalizeTeamAbbr(team);
    if (asAbbr && KNOWN_NHL_ABBRS.has(asAbbr)) return asAbbr;
    return asAbbr || "TBD";
  }

  // ASSUMPTION: explicit backend abbreviation is always trusted over ambiguity heuristics.
  // If custom-league teams are known to send unreliable abbreviation fields, this needs backend-side validation instead.
  const explicit = getExplicitTeamAbbreviation(team);
  if (explicit) return explicit;

  const nameBits = [
    team.name,
    team.team_name,
    team.full_name,
    team.fullName,
    [team.city || team.location || team.market, team.nickname || team.mascot].filter(Boolean).join(" "),
    team.city || team.location || team.market,
  ]
    .map((v) => String(v || "").trim())
    .filter(Boolean);

  for (const bit of nameBits) {
    const hit = lookupNhlAbbrFromLabel(bit);
    if (hit) return hit;
  }

  const rawFallback = team.id || team.team_id || "";
  const fromId = canonicalizeTeamAbbr(rawFallback);
  if (fromId && KNOWN_NHL_ABBRS.has(fromId)) return fromId;

  return "TBD";
}

function getTeamAbbreviation(team) {
  return resolveTeamAbbreviation(team);
}

function getDivisionName(team) {
  if (!team || typeof team !== "object") return "League";
  return team.division || team.division_name || team.div || "League";
}


function getArenaName(team) {
  if (!team || typeof team !== "object") return "";
  const custom = customArenaForTeam(team);
  if (custom) return custom;
  return team.arena || team.venue || team.home_arena || team.homeArena || "";
}

function getTeamColorSeed(team) {
  const raw = getTeamAbbreviation(team);
  let hash = 0;

  for (let index = 0; index < raw.length; index += 1) {
    hash = raw.charCodeAt(index) + ((hash << 5) - hash);
  }

  const hue = Math.abs(hash) % 360;
  return `${hue} 78% 48%`;
}

function isSameTeam(a, b) {
  if (!a || !b) return false;

  const aId = getTeamId(a).toLowerCase();
  const bId = getTeamId(b).toLowerCase();
  const aAbbr = getTeamAbbreviation(a).toLowerCase();
  const bAbbr = getTeamAbbreviation(b).toLowerCase();
  const aName = getTeamDisplayName(a).toLowerCase();
  const bName = getTeamDisplayName(b).toLowerCase();

  return Boolean(
    (aId && bId && aId === bId) ||
      (aAbbr && bAbbr && aAbbr === bAbbr) ||
      (aName && bName && aName === bName)
  );
}

function isSameTeamIdentifier(identifier, team) {
  if (!identifier || !team) return false;

  const id = String(getLooseTeamIdentifier(identifier)).toLowerCase();
  const teamId = getTeamId(team).toLowerCase();
  const abbr = getTeamAbbreviation(team).toLowerCase();
  const name = getTeamDisplayName(team).toLowerCase();

  return id === teamId || id === abbr || id === name;
}











function formatSavePct(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return ".000";

  if (number > 1) {
    return (number / 100).toFixed(3).replace(/^0/, "");
  }

  return number.toFixed(3).replace(/^0/, "");
}

function formatPercentLoose(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";

  if (number <= 1 && number > 0) {
    return `${(number * 100).toFixed(1)}%`;
  }

  return `${number.toFixed(1)}%`;
}



function toDateObject(value) {
  if (!value) return null;

  if (value instanceof Date && !Number.isNaN(value.getTime())) {
    return value;
  }

  if (typeof value === "number") {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) return null;

    const normalized = trimmed.includes("T") ? trimmed : `${trimmed}T00:00:00`;
    const date = new Date(normalized);

    return Number.isNaN(date.getTime()) ? null : date;
  }

  return null;
}

function toISODate(value) {
  const date = toDateObject(value);
  if (!date) return "";

  const year = date.getFullYear();
  const month = `${date.getMonth() + 1}`.padStart(2, "0");
  const day = `${date.getDate()}`.padStart(2, "0");

  return `${year}-${month}-${day}`;
}

function startOfDay(date) {
  const next = new Date(date);
  next.setHours(0, 0, 0, 0);
  return next;
}

function formatShortDate(value) {
  const date = toDateObject(value);
  if (!date) return "Date TBD";

  return `${MONTH_NAMES[date.getMonth()].slice(0, 3)} ${date.getDate()}, ${date.getFullYear()}`;
}

function formatLongDate(value) {
  const date = toDateObject(value);
  if (!date) return "Date TBD";

  return `${LONG_WEEKDAY_NAMES[date.getDay()]}, ${MONTH_NAMES[date.getMonth()]} ${date.getDate()}, ${date.getFullYear()}`;
}

function formatWeekday(value) {
  const date = toDateObject(value);
  if (!date) return "Day";

  return LONG_WEEKDAY_NAMES[date.getDay()];
}

function formatMonthDay(value) {
  const date = toDateObject(value);
  if (!date) return "TBD";

  return `${MONTH_NAMES[date.getMonth()].slice(0, 3)} ${date.getDate()}`;
}


function normalizeGameTime(value) {
  // Terminal fallback for scheduled games with no broadcast time in backend payload (see GAME TIME DIAGNOSIS above).
  if (!value) return "";

  const raw = String(value).trim();

  if (/^\d{1,2}:\d{2}\s?(AM|PM)$/i.test(raw)) {
    return raw.toUpperCase().replace(/\s+/, " ");
  }

  if (/^\d{1,2}:\d{2}$/.test(raw)) {
    const [hourRaw, minute] = raw.split(":");
    let hour = Number(hourRaw);

    if (!Number.isFinite(hour)) return raw;

    const suffix = hour >= 12 ? "PM" : "AM";
    hour = hour % 12 || 12;

    return `${hour}:${minute} ${suffix}`;
  }

  return raw;
}

function formatTeamRecord(team, standings = []) {
  if (!team || typeof team !== "object") return "—";

  const row = findStandingForTeam(standings, team);
  const enriched = enrichTeamWithStandings(team, standings);

  const wins = firstNumber(row?.w, row?.wins, enriched.wins, enriched.w, enriched.record?.wins, enriched.record?.w);
  const losses = firstNumber(row?.l, row?.losses, enriched.losses, enriched.l, enriched.record?.losses, enriched.record?.l);
  const otl = firstNumber(
    row?.otl,
    row?.ot,
    enriched.otl,
    enriched.ot,
    enriched.overtime_losses,
    enriched.record?.otl,
    enriched.record?.ot
  );
  const gp = firstNumber(row?.gp, enriched.gp, wins + losses + otl);

  if (gp <= 0 && wins + losses + otl <= 0) return "—";

  return `${wins}-${losses}-${otl}`;
}

/* ======================================================================
 * Season Timeline hub — where you are, what's next, what needs a decision.
 * ==================================================================== */
const HUB_TARGETS = {
  storylines: SCREENS.STORYLINES,
  tradehub: SCREENS.TRADE,
  alerts: SCREENS.HUB,
  calendar: SCREENS.CALENDAR,
  standings: SCREENS.STATS,
};

function hubDays(n) {
  if (n === null || n === undefined) return "";
  if (n === 0) return "Today";
  if (n === 1) return "Tomorrow";
  if (n < 0) return `${-n}d ago`;
  return `In ${n} days`;
}

function hubDate(iso) {
  if (!iso) return "";
  const [y, m, d] = String(iso).slice(0, 10).split("-").map(Number);
  if (!y || !m || !d) return String(iso);
  return `${MONTH_NAMES[m - 1].slice(0, 3)} ${d}`;
}

function hubMoney(m) {
  const v = Number(m) || 0;
  return `${v >= 0 ? "+" : "−"}$${Math.abs(v).toFixed(1)}M`;
}

function hubRaceLine(race) {
  if (!race || !race.status) return "";
  if (race.status === "clinched") return race.mark_label || "Clinched a playoff spot";
  if (race.status === "eliminated") return "Eliminated from playoff contention";
  const g = Number(race.gap) || 0;
  const who = race.cut_team || (race.status === "in" ? "the first team out" : "the last spot");
  if (race.status === "in") return g === 0 ? `In, level with ${who}` : `In, ${g} pt${g === 1 ? "" : "s"} clear of ${who}`;
  return `Out, ${-g} pt${g === -1 ? "" : "s"} behind ${who}`;
}

const CBA_STANCES = [["owners", "Owners' line"], ["middle", "Meet halfway"], ["players", "Players' side"]];

function fmtIssue(v, unit) {
  if (v == null) return "—";
  const n = Number(v);
  if (unit === "$K") return `+$${Math.round(n)}K`;
  if (unit === "yrs") return `${n.toFixed(1)} yrs`;
  if (unit === "pts") return `${n > 0 ? "+" : ""}${n.toFixed(1)}`;
  return `${n.toFixed(1)}%`;
}

/** CBA desk: where talks stand, your stance on every issue, and the big levers. */
function CbaDesk({ cba, onChange }) {
  const [busy, setBusy] = useState("");
  const talks = cba?.talks;
  const live = cba && (cba.status === "talks" || cba.status === "lockout");
  const act = async (fn, key) => {
    if (busy) return;
    setBusy(key);
    try { onChange(await fn()); } catch (e) { /* surfaced by the hub refresh */ } finally { setBusy(""); }
  };
  if (!cba) return null;
  if (!live) {
    return (
      <section className="shub-card shub-cba is-quiet">
        <span className="shub-kicker">Labour</span>
        <h3>CBA in force through Sept 15 {cba.term?.[1]}</h3>
        <ul className="shub-list shub-list--money">
          {(cba.issues || []).map((i) => <li key={i.key}><span>{i.label}</span><b>{fmtIssue(i.current, i.unit)}</b></li>)}
        </ul>
        {cba.history?.length ? <small className="shub-note">Last deal: {cba.history[cba.history.length - 1].how.replace("_", " ")}{cba.history[cba.history.length - 1].games_cancelled ? ` after ${cba.history[cba.history.length - 1].games_cancelled} games were lost to a lockout` : ""}.</small> : null}
      </section>
    );
  }
  const mood = Number(talks?.union_mood || 0);
  return (
    <section className={`shub-cba-live${cba.status === "lockout" ? " is-lockout" : ""}`} id="shub-cba">
      <header>
        <div>
          <span className="shub-kicker">{cba.status === "lockout" ? "Lockout" : "CBA talks"}</span>
          <h2>{cba.status === "lockout" ? `LOCKOUT: day ${cba.lockout?.days || 0} · ${cba.lockout?.games_cancelled || 0} games cancelled` : `Agreement expires Sept 15 ${cba.term?.[1]}`}</h2>
          <p>{talks?.headline}</p>
        </div>
        <div className="shub-cba-meters">
          <label>Deal progress<span className="shub-meter"><i style={{ width: `${Math.round(talks?.progress || 0)}%` }} /></span><b>{Math.round(talks?.progress || 0)}%</b></label>
          <label>Union anger<span className="shub-meter is-hot"><i style={{ width: `${Math.round(mood)}%` }} /></span><b>{Math.round(mood)}</b></label>
        </div>
      </header>
      <div className="shub-cba-issues">
        {(cba.issues || []).map((i) => (
          <div key={i.key} className="shub-cba-issue">
            <div className="shub-cba-issue__top"><b>{i.label}</b><small>{i.why}</small></div>
            <div className="shub-cba-gap">
              <span>Owners {fmtIssue(i.owner, i.unit)}</span>
              <span>Now {fmtIssue(i.current, i.unit)}</span>
              <span>Union {fmtIssue(i.union, i.unit)}</span>
            </div>
            <div className="shub-cba-stance" role="radiogroup" aria-label={`Your stance on ${i.label}`}>
              {CBA_STANCES.map(([id, label]) => (
                <button key={id} type="button" role="radio" aria-checked={i.stance === id} className={i.stance === id ? "is-on" : ""} disabled={Boolean(busy)} onClick={() => act(() => setCbaStance(i.key, id), `${i.key}:${id}`)}>{label}</button>
              ))}
            </div>
          </div>
        ))}
      </div>
      <footer>
        <button type="button" className="shub-cba-btn" disabled={Boolean(busy) || talks?.final_offer_used} onClick={() => act(() => cbaAction("final_offer"), "final")}>Table the owners' final offer</button>
        <button type="button" className="shub-cba-btn is-soft" disabled={Boolean(busy)} onClick={() => act(() => cbaAction("accept_union"), "cave")}>Accept the union's terms now</button>
        <small>A hard line wins owner-friendly terms but talks move slower and the union gets angrier. No deal by the new season means a lockout: games are cancelled, revenue and fans suffer. A final offer can end it on your terms, or blow it up.</small>
      </footer>
      {talks?.log?.length ? <ol className="shub-cba-log">{talks.log.slice(-4).reverse().map((l) => <li key={l.round}>{l.text}</li>)}</ol> : null}
    </section>
  );
}

/** League scoring era: where the game is heading and how scoring has moved. */
function EraCard({ era }) {
  if (!era?.name) return null;
  const pace = Number(era.current?.scoring_pace || 0);
  return (
    <section className="shub-card shub-era">
      <span className="shub-kicker">League era</span>
      <h3>{era.name}</h3>
      <p className="shub-note">{era.blurb}</p>
      <dl className="shub-stats">
        <div><dt>Scoring vs norm</dt><dd>{pace > 0 ? "+" : ""}{pace.toFixed(0)}%</dd></div>
        <div><dt>Goals / team game</dt><dd>{era.goals_per_team_game_now ?? "—"}</dd></div>
        <div><dt>Power plays</dt><dd>{Number(era.current?.penalty_rate || 0) > 0 ? "+" : ""}{Number(era.current?.penalty_rate || 0).toFixed(0)}%</dd></div>
        <div><dt>Since</dt><dd>{era.started || "—"}</dd></div>
      </dl>
      {(era.history || []).length > 1 ? (
        <ol className="shub-era-line" aria-label="Scoring by season">
          {era.history.slice(-10).map((h) => (
            <li key={h.season} title={`${h.season}: ${h.name} (${h.scoring_pace > 0 ? "+" : ""}${h.scoring_pace}% scoring${h.goals_per_game ? `, ${h.goals_per_game} goals/team game` : ""})`}>
              <i style={{ height: `${Math.max(6, Math.min(100, 50 + h.scoring_pace * 1.6))}%` }} className={h.scoring_pace >= 0 ? "is-up" : "is-down"} />
              <small>{String(h.season).slice(-2)}</small>
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  );
}

export function SeasonHubScreen() {
  const { setScreen, mergeFranchiseState, franchiseState } = useGameUI();
  const [hub, setHub] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const load = useCallback(async () => {
    try {
      const data = await getSeasonHub();
      setHub(data);
      setError("");
    } catch (e) {
      setError(formatFranchiseApiError ? formatFranchiseApiError(e) : "Couldn't load the season hub.");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load, franchiseState?.calendar_cursor]);

  const decide = useCallback(
    async (storylineId, choiceId) => {
      if (busy) return;
      setBusy(`${storylineId}:${choiceId}`);
      try {
        const res = await submitStorylineChoice(storylineId, choiceId);
        if (res?.state && typeof mergeFranchiseState === "function") mergeFranchiseState(res.state);
        await load();
      } catch (e) {
        setError(formatFranchiseApiError ? formatFranchiseApiError(e) : "That choice didn't go through.");
      } finally {
        setBusy("");
      }
    },
    [busy, load, mergeFranchiseState]
  );

  const go = (target, tab) => {
    if (target === "gm_office") {
      try { sessionStorage.setItem("gmo-tab", tab || "today"); } catch { /* opens on Today */ }
      setScreen?.(SCREENS.GM_OFFICE);
      return;
    }
    if (target === "cba") { document.getElementById("shub-cba")?.scrollIntoView({ block: "nearest" }); return; }
    setScreen?.(HUB_TARGETS[target] || SCREENS.CALENDAR);
  };

  const milestones = Array.isArray(hub?.milestones) ? hub.milestones : EMPTY_ARRAY;
  const calLen = Math.max(1, Number(hub?.progress?.calendar_len) || 1);
  const here = Number(hub?.today?.index) || 0;
  const upcoming = milestones.filter((m) => m.state !== "past").slice(0, 7);
  const decisions = Array.isArray(hub?.decisions) ? hub.decisions : EMPTY_ARRAY;
  const games = Array.isArray(hub?.next_games) ? hub.next_games : EMPTY_ARRAY;
  const money = Array.isArray(hub?.money) ? hub.money : EMPTY_ARRAY;
  const race = hub?.race || {};
  const rec = hub?.record || {};
  const thisSeason = money.filter((r) => r.season === hub?.season);
  const later = money.filter((r) => r.season !== hub?.season);
  const seasonNet = thisSeason.reduce((a, r) => a + (Number(r.m) || 0), 0);

  return (
    <div className="shub-root">
      <header className="shub-head">
        <button type="button" className="shub-back" onClick={() => setScreen?.(SCREENS.HUB)}>
          ← Office
        </button>
        <div className="shub-title">
          <span className="shub-kicker">{hub?.season_label ? `${hub.season_label} season` : "Season"}</span>
          <h1>Season Timeline</h1>
        </div>
        <div className="shub-today">
          <strong>{hub?.today?.iso ? `${hub.today.weekday || ""} ${hubDate(hub.today.iso)}` : "—"}</strong>
          <span>{hub?.today?.ui_phase || hub?.phase || ""}</span>
        </div>
        <div className="shub-record">
          <strong>{rec.gp ? `${rec.wins}-${rec.losses}-${rec.otl}` : "0-0-0"}</strong>
          <span>
            {rec.pts || 0} pts{rec.streak ? ` · ${rec.streak}` : ""}
          </span>
        </div>
        <button type="button" className="shub-cal" onClick={() => setScreen?.(SCREENS.CALENDAR)}>
          Calendar
        </button>
      </header>

      {error ? <div className="shub-error">{error}</div> : null}

      {hub?.cba && (hub.cba.status === "talks" || hub.cba.status === "lockout") ? <CbaDesk cba={hub.cba} onChange={(c) => setHub((h) => ({ ...h, cba: c }))} /> : null}

      <section className="shub-track" aria-label="Season track">
        <div className="shub-track__rail">
          <div className="shub-track__fill" style={{ width: `${Math.min(100, (here / calLen) * 100)}%` }} />
          {milestones
            .filter((m) => m.index !== null && m.index !== undefined)
            .map((m) => (
              <span
                key={m.key}
                className={`shub-track__tick is-${m.state}`}
                style={{ left: `${Math.min(100, (m.index / calLen) * 100)}%` }}
                title={`${m.label} · ${hubDate(m.iso)}`}
              />
            ))}
          <span className="shub-track__here" style={{ left: `${Math.min(100, (here / calLen) * 100)}%` }}>
            You are here
          </span>
        </div>
        <div className="shub-track__legend">
          <span>{hubDate(milestones[0]?.iso)}</span>
          <span>{hub?.today?.ui_note || ""}</span>
          <span>{hubDate(milestones[milestones.length - 1]?.iso)}</span>
        </div>
      </section>

      <div className="shub-grid">
        <section className="shub-card shub-card--decide">
          <span className="shub-kicker">Needs you</span>
          <h2>Waiting on you {decisions.length ? `(${decisions.length})` : ""}</h2>
          {decisions.length === 0 ? (
            <p className="shub-empty">Nothing waiting. Sim away.</p>
          ) : (
            <ul className="shub-list">
              {decisions.map((d, i) => (
                <li key={`${d.kind}-${d.storyline_id || i}`} className={`shub-decision is-u${d.urgency || 1}`}>
                  <div className="shub-decision__top">
                    <b>{d.label}</b>
                    <button type="button" className="shub-link" onClick={() => go(d.target, d.tab)}>
                      Open
                    </button>
                  </div>
                  {d.detail ? <small>{d.detail}</small> : null}
                  {Array.isArray(d.options) && d.options.length ? (
                    <div className="shub-choices">
                      {d.options.map((o) => (
                        <button
                          key={o.id}
                          type="button"
                          className="shub-choice"
                          disabled={Boolean(busy)}
                          title={o.effect_summary || ""}
                          onClick={() => decide(d.storyline_id, o.id)}
                        >
                          <span>{o.label}</span>
                          {o.effect_summary ? <em>{o.effect_summary}</em> : null}
                        </button>
                      ))}
                    </div>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="shub-card">
          <span className="shub-kicker">Coming up</span>
          <h2>Up next</h2>
          <ul className="shub-list shub-list--dates">
            {upcoming.map((m) => (
              <li key={m.key} className={m.state === "today" ? "is-today" : ""}>
                <b>{m.label}</b>
                <span>{hubDate(m.iso)}</span>
                <em>{hubDays(m.days_away)}</em>
              </li>
            ))}
          </ul>
          {games.length ? (
            <>
              <h3>Next games</h3>
              <ul className="shub-list shub-list--games">
                {games.map((g) => (
                  <li key={g.index}>
                    <span className="shub-ha">{g.home ? "vs" : "at"}</span>
                    <b>{g.opp_abbr || g.opp_name}</b>
                    <small>{g.record}</small>
                    <em>{hubDays(g.days_away)}</em>
                  </li>
                ))}
              </ul>
            </>
          ) : null}
        </section>

        <section className="shub-card">
          <span className="shub-kicker">Playoff race</span>
          <h2>{race.status ? hubRaceLine(race) : "No race yet"}</h2>
          {race.status ? (
            <dl className="shub-stats">
              <div>
                <dt>Conf rank</dt>
                <dd>{race.conference_rank ?? "—"}</dd>
              </div>
              <div>
                <dt>Games left</dt>
                <dd>{race.games_left ?? "—"}</dd>
              </div>
              <div>
                <dt>To the cut</dt>
                <dd>{race.gap > 0 ? `+${race.gap}` : race.gap ?? "—"}</dd>
              </div>
              <div>
                <dt>Magic #</dt>
                <dd>{race.magic_number ?? "—"}</dd>
              </div>
            </dl>
          ) : (
            <p className="shub-empty">The race shows up once the regular season is underway.</p>
          )}
          <button type="button" className="shub-link" onClick={() => go("standings")}>
            Standings
          </button>

          <EraCard era={hub?.era} />
          {hub?.cba && hub.cba.status === "active" ? <CbaDesk cba={hub.cba} onChange={(c) => setHub((h) => ({ ...h, cba: c }))} /> : null}

          <span className="shub-kicker shub-kicker--gap">Front office</span>
          <h3>Money moves {thisSeason.length ? `· ${hubMoney(seasonNet)} this season` : ""}</h3>
          {money.length === 0 ? (
            <p className="shub-empty">No sponsor, TV or fan swings on the books.</p>
          ) : (
            <ul className="shub-list shub-list--money">
              {[...thisSeason, ...later].slice(0, 8).map((r, i) => (
                <li key={`${r.season}-${i}`}>
                  <span>{r.label}</span>
                  {r.season !== hub?.season ? <small>{r.season}-{String(r.season + 1).slice(-2)}</small> : null}
                  <b className={(Number(r.m) || 0) >= 0 ? "is-up" : "is-down"}>{hubMoney(r.m)}</b>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}

export default CalendarScreen;