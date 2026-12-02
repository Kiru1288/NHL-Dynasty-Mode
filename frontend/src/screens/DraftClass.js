import React, { useMemo, useState, useEffect, useCallback, useRef, startTransition } from "react";
import FutureClasses from "../components/draft/FutureClasses";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import { api } from "../services/api";
import { getDraftProspectProfile, prefetchDraftProspectProfile } from "../services/franchiseService";
import { formatProspectLeague, formatProspectTeam } from "../events/prospectDevelopment/prospectDevelopmentHelpers";
import { applyProspectLeagueTeamFix } from "../data/prospectLeagueTeams";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import { flagApiUrl } from "../utils/countryFlags";
import {
  ProjectionRange,
  StockTrajectory,
  RankChange,
  PerformanceStrip,
  LeagueBadge,
} from "../components/franchise/commandVisuals";
import { BOARD_SOURCES, WORKSPACE_TABS, confMeaning, enrichProspectsForWarRoom, groupByPyramid, rankProspectsForSource, weeklyStockMovers } from "./draftWarRoom";
import { buildProspectDossierModel } from "../components/dossier/prospectDossierModel";
import { useDossierTab } from "../components/dossier/ProspectDossierView";
import KartDossier from "../components/dossier/KartDossier";
import { resolveOvrBands, buildStubProspectProfile } from "./prospectDossierHelpers";
import TranscendentNotepad from "../components/draft/TranscendentNotepad";

let TRANSCENDENT_BOSS_AUDIO_URL = null;
try {
  TRANSCENDENT_BOSS_AUDIO_URL = require("../soundtrack/Super Mario 64 Soundtrack - Stage Boss - RadiatorRampardos.mp3");
} catch {
  TRANSCENDENT_BOSS_AUDIO_URL = null;
}

/** Backend ETA is often `{ label, years, confidence }` — never render the object as a React child. */
function formatNhlEta(value, fallback = "TBD") {
  if (value == null || value === "") return fallback;
  if (typeof value === "object") {
    const label = value.label;
    const years = value.years;
    if (label === "Now" || years === 0) return "NHL Ready";
    if (label != null && label !== "") return String(label);
    if (years != null && years !== "") return `${years}Y`;
    return fallback;
  }
  return String(value);
}



const BOARD_NAV_ITEMS = [
  { key: "rank", label: "All", title: "All prospects", icon: "rank" },
  { key: "forwards", label: "Forwards", title: "Forwards", icon: "fwd" },
  { key: "defensemen", label: "Defense", title: "Defensemen", icon: "dmen" },
  { key: "goalies", label: "Goalies", title: "Goalies", icon: "goalie" },
];

function normalizeProspectPosition(pos) {
  return String(pos || "").trim().toUpperCase();
}

function isForwardPosition(pos) {
  const p = normalizeProspectPosition(pos);
  return ["C", "LW", "RW", "F", "W"].includes(p) || p.includes("FORWARD");
}

function isDefensemanPosition(pos) {
  const p = normalizeProspectPosition(pos);
  return ["D", "LD", "RD", "LHD", "RHD"].includes(p) || p.includes("DEF");
}

function isGoaliePosition(pos) {
  const p = normalizeProspectPosition(pos);
  return p === "G" || p.includes("GOAL");
}

const SCOUT_NAMES = [
  "Mike Brennan", "Sarah Chen", "Erik Lindholm", "Marc Dubois",
  "James Okafor", "Anna Kowalski", "Tyler Morrison", "Lisa Bergstrom",
];
/** Client fallback when backend stats missing — mirrors junior inflation vs pro leagues. */

const LEAGUE_TEAMS = {
  OHL: ["London Knights", "Ottawa 67's", "Windsor Spitfires", "Saginaw Spirit", "Kitchener Rangers", "Guelph Storm"],
  WHL: ["Seattle Thunderbirds", "Portland Winterhawks", "Edmonton Oil Kings", "Kelowna Rockets", "Calgary Hitmen"],
  QMJHL: ["Quebec Remparts", "Halifax Mooseheads", "Moncton Wildcats", "Shawinigan Cataractes", "Rimouski Oceanic"],
  NCAA: ["Boston College", "Michigan", "North Dakota", "Denver", "Quinnipiac", "Boston University"],
  USHL: ["Dubuque Fighting Saints", "Omaha Lancers", "Fargo Force", "Chicago Steel"],
  SHL: ["HV71", "Frolunda HC", "Leksands IF", "Farjestad BK"],
  LIIGA: ["Tappara", "HIFK", "Karpat", "Ilves"],
  DEL: ["Eisbaren Berlin", "Adler Mannheim", "Kolner Haie"],
  CZECHIA: ["HC Kometa Brno", "Sparta Praha", "HC Olomouc"],
};
const EMPTY_SCOUTING_META = Object.freeze({
  watchlist: false,
  target: false,
  doNotDraft: false,
  assignedScout: null,
  lastViewed: null,
  requestedReports: {},
});

const OVR_REVEAL_THRESHOLD = 72;

const SCOUTING_ENDPOINTS = Object.freeze({
  prospects: "/api/franchise/scouting/prospects",
  focus: "/api/franchise/scouting/focus",
  assign: "/api/franchise/scouting/assign",
  filmStudy: "/api/franchise/scouting/film-study",
});

const COVERAGE_DEPLOY_TARGETS = Object.freeze([
  { kind: "region", id: "north-america", label: "North America" },
  { kind: "region", id: "europe", label: "Europe" },
  { kind: "region", id: "scandinavia", label: "Scandinavia" },
  { kind: "region", id: "russia-cis", label: "Russia / CIS" },
  { kind: "country", id: "canada", label: "Canada" },
  { kind: "country", id: "united-states", label: "United States" },
  { kind: "country", id: "sweden", label: "Sweden" },
  { kind: "country", id: "finland", label: "Finland" },
]);

function slugifyCoverageId(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "unknown";
}

function prospectMatchesDeployTarget(player, target) {
  if (!player || !target) return false;
  if (target.kind === "country") {
    const country = slugifyCoverageId(player.country || player.nationality || "");
    return country === slugifyCoverageId(target.id);
  }
  const region = slugifyCoverageId(player.region || regionForCountry(player.country));
  return region === slugifyCoverageId(target.id);
}

function countDeployTargets(prospects, target) {
  return (prospects || []).filter((p) => prospectMatchesDeployTarget(p, target)).length;
}

async function runCoverageDeploy(target, { intensity = "normal" } = {}) {
  const body = {
    action: "region_sweep",
    target_type: target.kind,
    target_id: target.id,
    intensity,
  };
  if (target.kind === "country") {
    body.country_id = target.id;
  }
  const res = await api.post(SCOUTING_ENDPOINTS.focus, body);
  return res?.data || {};
}

function seededNumber(seed) {
  let value = seed;
  value = (value ^ 61) ^ (value >>> 16);
  value += value << 3;
  value ^= value >>> 4;
  value *= 0x27d4eb2d;
  value ^= value >>> 15;
  return Math.abs(value);
}


function projectionForRank(rank) {
  if (rank <= 3) return "TOP 3";
  if (rank <= 5) return "TOP 5";
  if (rank <= 10) return "TOP 10";
  if (rank <= 20) return "TOP 20";
  if (rank <= 32) return "1ST RD";
  if (rank <= 64) return "2ND RD";
  if (rank <= 96) return "3RD RD";
  return "LATE RD";
}

function talentGrade(rank, seed) {
  const swing = seededNumber(seed) % 4;
  if (rank <= 2) return swing > 1 ? "A+" : "A";
  if (rank <= 5) return swing > 1 ? "A" : "A-";
  if (rank <= 12) return swing > 1 ? "A-" : "B+";
  if (rank <= 25) return swing > 1 ? "B+" : "B";
  if (rank <= 50) return swing > 1 ? "B" : "B-";
  if (rank <= 80) return swing > 1 ? "B-" : "C+";
  return swing > 1 ? "C+" : "C";
}

/**
 * Nation mark for a prospect. Scouting files identify players by federation
 * code, so this returns the three-letter code used on the board rather than a
 * platform-dependent flag glyph. Flag artwork is handled separately by
 * flagApiUrl where a real image is available.
 */

function humanizeScoutReason(raw) {
  if (raw == null || raw === "") return null;
  const s = String(raw).trim();
  if (!s) return null;
  const COPY = {
    rebuild_needs_ceiling: "Rebuild pathway — club needs high-upside talent",
    rebuild_needs_ready: "Rebuild pathway — needs earlier NHL contributions",
    contender_needs_ready: "Contender fit — timeline matches NHL-ready help",
    contender_needs_ceiling: "Contender fit — still values long-term upside",
    depth_need: "Fills a clear organizational depth need",
    position_need: "Addresses a positional roster gap",
    timeline_mismatch: "Timeline mismatch with current competitive window",
    surplus_position: "Position is already deep on the depth chart",
    elite_junior_production: "Elite junior production",
    high_junior_production: "High junior production",
    role_adjusted_production: "Role-adjusted production",
    defensive_defenseman_projection: "Defensive D projection",
    offensive_role_underproduction: "Offensive underproduction",
    production_concern: "Production concern",
  };
  if (COPY[s]) return COPY[s];
  if (/^[a-z0-9]+(_[a-z0-9]+)+$/i.test(s)) {
    return s
      .split("_")
      .filter(Boolean)
      .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
      .join(" ");
  }
  return s;
}

function countryDisplayLabel(player, profile) {
  return (
    profile?.country
    || player?.country
    || player?.nationality
    || normalizeCountryCode(player)
    || profile?.country_code
    || "—"
  );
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
};

function resolveCountryCode(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  if (/^[A-Za-z]{2}$/.test(s)) return s.toUpperCase();
  const upper = s.toUpperCase();
  if (COUNTRY_NAME_TO_ISO[upper]) return COUNTRY_NAME_TO_ISO[upper];
  if (COUNTRY_NAME_TO_ISO[s]) return COUNTRY_NAME_TO_ISO[s];
  return null;
}

function normalizeCountryCode(player) {
  if (!player || typeof player !== "object") return null;
  const candidates = [
    player.country_code,
    player.countryCode,
    player.nationality_code,
    player.nationalityCode,
    player.nationality,
    player.country,
    player.birth_country,
    player.birthCountry,
  ];
  for (const raw of candidates) {
    const code = resolveCountryCode(raw);
    if (code) return code;
  }
  return null;
}

function prospectRank(player, index = 0) {
  return (
    Number(player?.rank)
    || Number(player?.draft_rank)
    || Number(player?.draftRank)
    || Number(player?.consensus_rank)
    || Number(player?.consensusRank)
    || index + 1
  );
}

function prospectPpgValue(player) {
  const provided = Number(player?.ppg);
  if (Number.isFinite(provided)) return provided;
  const gp = Number(player?.gp ?? player?.gamesPlayed ?? player?.games_played) || 0;
  const pts = Number(player?.points) || 0;
  return gp > 0 ? pts / gp : 0;
}

function prospectPublicPct(player) {
  const n = Number(coalesce(
    player?.publicScoutingConfidence,
    player?.public_scouting_confidence,
    player?.scoutingConfidence,
    player?.scouting_confidence,
  ));
  if (!Number.isFinite(n)) return null;
  return Math.round(Math.min(100, Math.max(0, n)));
}

function prospectDedicatedPct(player) {
  const n = Number(coalesce(player?.dedicatedScoutingPct, player?.scouted_percentage, player?.scoutedPercentage));
  if (!Number.isFinite(n) || n <= 0) return null;
  return Math.round(Math.min(100, Math.max(0, n)));
}

function prospectEffectivePct(player) {
  return prospectDedicatedPct(player) ?? prospectPublicPct(player);
}


function prospectConfidenceFogClass(pct) {
  if (pct == null) return "dc-conf-fog--blind";
  if (pct >= 91) return "dc-conf-fog--locked";
  if (pct >= 76) return "dc-conf-fog--strong";
  if (pct >= 56) return "dc-conf-fog--solid";
  if (pct >= 36) return "dc-conf-fog--limited";
  if (pct >= 15) return "dc-conf-fog--unknown";
  return "dc-conf-fog--blind";
}

/**
 * Ceiling tiers reuse peakProjectionBand's thresholds so the board column and the
 * profile panel never disagree about what a potential number is worth. The ramp runs
 * cold to hot — slate, steel, blue, ice, cyan, gold — and the top two tiers earn a
 * filled chip so a franchise ceiling is unmistakable while scanning 300+ rows.
 */
const POTENTIAL_TIERS = [
  // "generational" key kept for the gold styling; the word itself is reserved for the
  // backend class tier (one every several drafts), never a raw potential number.
  { min: 94, key: "generational", label: "Franchise ceiling" },
  { min: 90, key: "elite", label: "Elite" },
  { min: 86, key: "high", label: "High upside" },
  { min: 82, key: "strong", label: "Strong upside" },
  { min: 77, key: "moderate", label: "Moderate upside" },
  { min: 72, key: "depth", label: "Depth upside" },
  { min: 0, key: "fringe", label: "Limited upside" },
];

function potentialTier(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return null;
  return POTENTIAL_TIERS.find((t) => n >= t.min) || null;
}

/**
 * Projected ceiling for the board column. Fog controls precision — an unscouted kid
 * shows a range, never a settled grade — but the tier ramp reads off whatever the
 * scouts will commit to, so a range still carries its colour.
 */
function resolvePotentialEstimate(player) {
  const blank = (detail) => ({ text: "—", value: null, exact: false, tier: null, detail });
  if (player?.isTranscendent || player?.cantMiss) {
    return { text: "99", value: 99, exact: true, tier: potentialTier(99), detail: "Can't miss" };
  }
  if (player?.ceilingHidden) return blank("Ceiling unreported — assign a scout");

  const pct = prospectEffectivePct(player);
  if (pct == null || pct < 15) return blank("Ceiling not scouted");

  const range = player?.potentialRange;
  const score = Number(player?.potentialScore);
  const hasScore = Number.isFinite(score) && score > 0;
  const lo = range?.low != null ? Math.round(Number(range.low)) : NaN;
  const hi = range?.high != null ? Math.round(Number(range.high)) : NaN;
  const hasRange = Number.isFinite(lo) && Number.isFinite(hi) && hi >= lo;

  // Scouts don't know a teenager's peak to the point: until the file is complete the
  // band stays at least 4-10 points wide (wider the thinner the file), so a ceiling
  // range never reads like a settled number.
  if (hasRange && pct < 100) {
    const minW = Math.round(4 + (100 - pct) * 0.18);
    if (hi - lo < minW) {
      const mid = (lo + hi) / 2;
      const wlo = Math.max(40, Math.round(mid - minW / 2));
      const whi = Math.min(99, wlo + minW);
      return { text: `${wlo}–${whi}`, value: mid, exact: false, tier: potentialTier(mid), detail: "Ceiling range (scout estimate)" };
    }
  }
  if (hasRange && hi - lo <= 1 && hasScore) {
    const v = Math.round(score);
    return { text: String(v), value: v, exact: true, tier: potentialTier(v), detail: "Projected ceiling" };
  }
  if (hasRange && hi > lo) {
    const mid = (lo + hi) / 2;
    return { text: `${lo}–${hi}`, value: mid, exact: false, tier: potentialTier(mid), detail: "Ceiling range" };
  }
  if (hasRange) {
    return { text: String(lo), value: lo, exact: false, tier: potentialTier(lo), detail: "Ceiling range" };
  }
  if (hasScore) {
    const v = Math.round(score);
    return { text: String(v), value: v, exact: false, tier: potentialTier(v), detail: "Ceiling estimate" };
  }
  const label = coalesce(player?.potentialLabel, player?.potential_label);
  if (label) return { text: String(label), value: null, exact: false, tier: null, detail: "Scout grade" };
  return blank("Ceiling not scouted");
}


function ScoutingFileSplit({ player, compact = false }) {
  const pub = prospectPublicPct(player);
  const you = prospectDedicatedPct(player);
  const effective = you ?? pub;
  const pubFog = prospectConfidenceFogClass(pub);
  const youFog = you != null ? prospectConfidenceFogClass(you) : "dc-conf-fog--blind";
  const conf = confMeaning(effective);
  const title = [
    pub != null ? `Public file ${pub}% — what the hockey world already knows` : "Public file unknown",
    you != null && you > 0 ? `Your file ${you}% — dedicated scouting coverage` : "No dedicated file — assign a scout or deploy regional coverage",
    conf.detail,
  ].join(" · ");

  return (
    <span
      className={`dc-prospect-row__cell dc-prospect-row__conf dc-scout-file-split${compact ? " dc-scout-file-split--compact" : ""}`}
      title={title}
    >
      <span className={`dc-scout-file-split__line is-public ${pubFog}`}>
        <em>PUB</em>
        <strong>{pub != null ? `${pub}%` : "—"}</strong>
      </span>
      <span className={`dc-scout-file-split__line is-yours ${youFog}${you == null ? " is-empty" : ""}`}>
        <em>YOU</em>
        <strong>{you != null ? `${you}%` : "—"}</strong>
      </span>
    </span>
  );
}

function ProspectBoardColumnHeader({ showConsensus }) {
  return (
    <div className="dc-prospect-board__columns" aria-hidden="true">
      <span className="dc-prospect-board__col dc-prospect-board__col--rank">#</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--player">Player</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--pos">Pos</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--league">League</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--pot">Pot</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--proj">Window</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--conf">Pub / You</span>
      <span className="dc-prospect-board__col dc-prospect-board__col--stock">Stock</span>
      {showConsensus ? (
        <span className="dc-prospect-board__col dc-prospect-board__col--pub">Public</span>
      ) : null}
    </div>
  );
}

function boardFilterLabel(activeBoardView) {
  const item = BOARD_NAV_ITEMS.find((x) => x.key === activeBoardView);
  return item && activeBoardView !== "rank" ? item.title : null;
}

function regionForCountry(country) {
  const c = String(country || "").trim();
  if (["Canada", "United States", "USA", "CAN"].includes(c)) return "North America";
  if (["Sweden", "Finland", "Norway", "Denmark"].includes(c)) return "Scandinavia";
  if (["Russia", "Belarus", "Kazakhstan"].includes(c)) return "Russia / CIS";
  if (c && c.toLowerCase() !== "unknown") return "Europe";
  return "International";
}

function parseMonthFromDate(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  const iso = s.match(/^(\d{4})-(\d{2})/);
  if (iso) return Number(iso[2]);
  const named = s.match(/\b(january|february|march|april|may|june|july|august|september|october|november|december)\b/i);
  if (named) {
    const map = { january: 1, february: 2, march: 3, april: 4, may: 5, june: 6, july: 7, august: 8, september: 9, october: 10, november: 11, december: 12 };
    return map[named[1].toLowerCase()] || null;
  }
  return null;
}

function getFranchiseDateRaw(franchiseState) {
  const stage = String(franchiseState?.offseason_stage || "").toLowerCase();
  const draftLive =
    stage === "draft" ||
    franchiseState?.draft?.draft_started ||
    franchiseState?.draft_payload?.draft_started;
  if (draftLive) {
    const sy = Number(franchiseState?.season_year || 0);
    if (sy) return `${sy + 1}-06-27`;
  }
  return (
    franchiseState?.franchise_today_iso ||
    franchiseState?.nhl_today?.iso ||
    franchiseState?.scouting_as_of_iso ||
    franchiseState?.nhl_today?.date_label ||
    franchiseState?.current_date ||
    franchiseState?.currentDate ||
    franchiseState?.calendar?.current_date ||
    ""
  );
}

function formatStatsThroughLabel(raw, month, periodLabel) {
  if (!raw) {
    if (month >= 4 && month <= 6) return "End of Season";
    return periodLabel?.replace(/ Draft Board$/i, "") || "Early Season";
  }
  if (/^\d{4}-\d{2}-\d{2}/.test(String(raw))) {
    if (month >= 4 && month <= 6) return "End of Season";
    if (month >= 9 && month <= 10) return "Early Season";
    if (month === 11) return "November";
    if (month === 12 || month === 1) return "Midseason";
    if (month === 2 || month === 3) return "Late Season";
  }
  return String(raw);
}

function isDraftLive(franchiseState) {
  const stage = String(franchiseState?.offseason_stage || "").toLowerCase();
  return (
    stage === "draft" ||
    franchiseState?.draft?.draft_started ||
    franchiseState?.draft_payload?.draft_started ||
    franchiseState?.draft_class_hud?.events?.draft?.display === "LIVE"
  );
}

function draftHudCalendarStale(franchiseState, hud = franchiseState?.draft_class_hud) {
  if (!hud || typeof hud !== "object") return false;
  const liveIso = String(
    franchiseState?.scouting_as_of_iso
    || franchiseState?.franchise_today_iso
    || franchiseState?.nhl_today?.iso
    || ""
  );
  if (!liveIso) return false;
  const hudIso = String(hud.scouting_as_of_iso || hud.franchise_today_iso || "");
  if (hudIso && hudIso !== liveIso) return true;
  const hudCursor = Number(hud.calendar_cursor ?? NaN);
  const liveCursor = Number(franchiseState?.calendar_cursor ?? NaN);
  return Number.isFinite(hudCursor) && Number.isFinite(liveCursor) && hudCursor !== liveCursor;
}

function resolveHudEventDisplay(franchiseState, hud, { eventKey, hudRow, draftLive = false } = {}) {
  if (draftLive) return "LIVE";
  if (!draftHudCalendarStale(franchiseState, hud) && hudRow) {
    if (hudRow.display) return hudRow.display;
    const formatted = formatDaysUntil(hudRow.days_until);
    if (formatted && formatted !== "—") return formatted;
  }
  return inferEventDaysFallback(franchiseState, eventKey);
}

function getGPRangeForMonth(month) {
  if (!month || month === 8) return [0, 12];
  if (month === 9 || month === 10) return [0, 12];
  if (month === 11) return [8, 24];
  if (month === 12) return [15, 32];
  if (month === 1) return [25, 42];
  if (month === 2) return [35, 52];
  if (month === 3 || month === 4) return [45, 68];
  if (month >= 5 && month <= 7) return [50, 72];
  return [0, 12];
}

function getScoutingPeriodLabel(month) {
  if (!month) return "Early Season Draft Board";
  if (month >= 9 && month <= 10) return "Early Season Draft Board";
  if (month === 11) return "November Scouting Update";
  if (month === 12 || month === 1) return "Midseason Draft Board";
  if (month === 2 || month === 3) return "Late Season Draft Board";
  if (month >= 4 && month <= 6) return "Final Draft Rankings";
  return "Early Season Draft Board";
}

function getMaxCompletionForMonth(month) {
  if (!month || month <= 10) return 48;
  if (month === 11) return 58;
  if (month === 12) return 65;
  if (month === 1) return 72;
  if (month === 2) return 78;
  if (month === 3) return 85;
  if (month >= 4 && month <= 6) return 95;
  return 48;
}




function buildDateContext(franchiseState) {
  const raw = getFranchiseDateRaw(franchiseState);
  const month = parseMonthFromDate(raw);
  const monthMax = getMaxCompletionForMonth(month);
  const [gpMin, gpMax] = getGPRangeForMonth(month);
  const seasonYear = Number(franchiseState?.season_year) || new Date().getFullYear();
  const periodLabel = getScoutingPeriodLabel(month);
  return {
    raw,
    month,
    monthMax,
    gpMin,
    gpMax,
    statsThrough: formatStatsThroughLabel(raw, month, periodLabel),
    periodLabel,
    draftYear: seasonYear + 1,
    isPartialSeason: !month || month < 4 || month > 6,
    draftLive: isDraftLive(franchiseState),
  };
}

function pickTeamName(league, seed) {
  const teams = LEAGUE_TEAMS[league] || LEAGUE_TEAMS.OHL;
  return teams[seededNumber(seed + 99) % teams.length];
}


function addPositionRanks(prospects) {
  const counters = {};
  return [...prospects]
    .sort((a, b) => a.rank - b.rank)
    .map((p) => {
      counters[p.position] = (counters[p.position] || 0) + 1;
      return { ...p, positionRank: counters[p.position] };
    });
}


function defaultProspectStub(rank) {
  const seed = seededNumber(`stub-${rank}`);
  return {
    id: `prospect-${rank}`,
    firstName: "Prospect",
    lastName: "Player",
    position: "C",
    country: "Canada",
    region: "NORTH AMERICA",
    league: "OHL",
    team: "—",
    playerType: "Two-Way Forward",
    projection: projectionForRank(rank),
    talent: talentGrade(rank, seed),
    completion: 30,
    stock: 0,
    gp: 0,
    goals: 0,
    assists: 0,
    points: 0,
    height: "6'0\"",
    weight: 185,
    age: 18,
    handedness: "Right",
    birthday: "",
    morale: 70,
    character: 70,
    fit: 65,
    compete: 65,
    leadership: 60,
    workEthic: 65,
    coachability: 65,
    consistency: 60,
    poise: 60,
    skating: 60,
    shooting: 60,
    passing: 60,
    defense: 58,
    physical: 58,
    hockeyIQ: 62,
    isGem: false,
    isBustRisk: false,
  };
}

function scoutingMetaFromProspect(prospect) {
  if (!prospect || typeof prospect !== "object") return { ...EMPTY_SCOUTING_META };
  return {
    watchlist: Boolean(prospect.watchlist),
    target: Boolean(prospect.target),
    doNotDraft: Boolean(prospect.do_not_draft || prospect.doNotDraft),
    assignedScout: prospect.assigned_scout || prospect.assignedScout || null,
    lastViewed: null,
    requestedReports: prospect.requested_reports || prospect.requestedReports || {},
    notes: Array.isArray(prospect.notes) ? prospect.notes : [],
    evidence: Array.isArray(prospect.evidence) ? prospect.evidence : [],
  };
}

function scoutingStoreFromApiProspects(prospects) {
  const store = {};
  (Array.isArray(prospects) ? prospects : []).forEach((prospect) => {
    const id = String(prospect?.id || prospect?.key || "");
    if (!id) return;
    store[id] = scoutingMetaFromProspect(prospect);
  });
  return store;
}

function scoutingStoreFromFranchiseState(franchiseState) {
  const overlays = franchiseState?.scouting_state?.prospects;
  const store = {};
  // The light payload only ships the watchlist ids; keep stars alive from that.
  (Array.isArray(franchiseState?.scouting_state?.watchlist) ? franchiseState.scouting_state.watchlist : []).forEach((id) => {
    store[String(id)] = { ...EMPTY_SCOUTING_META, watchlist: true };
  });
  if (!overlays || typeof overlays !== "object") return store;
  Object.entries(overlays).forEach(([id, overlay]) => {
    if (!overlay || typeof overlay !== "object") return;
    store[id] = {
      watchlist: Boolean(overlay.watchlist) || Boolean(store[id]?.watchlist),
      target: Boolean(overlay.target),
      doNotDraft: Boolean(overlay.do_not_draft || overlay.doNotDraft),
      assignedScout: overlay.assigned_scout || overlay.assignedScout || null,
      lastViewed: overlay.last_viewed || overlay.lastViewed || null,
      requestedReports: overlay.requested_reports || overlay.requestedReports || {},
      notes: Array.isArray(overlay.notes) ? overlay.notes : [],
      evidence: Array.isArray(overlay.evidence) ? overlay.evidence : [],
    };
  });
  return store;
}

function mergeScoutingStores(...stores) {
  return stores.reduce((acc, store) => {
    if (!store || typeof store !== "object") return acc;
    Object.entries(store).forEach(([id, meta]) => {
      const prev = getScoutingMeta(acc, id);
      const next = { ...prev, ...(meta || {}) };
      if (!(meta?.evidence || []).length && (prev.evidence || []).length) next.evidence = prev.evidence;
      acc[id] = next;
    });
    return acc;
  }, {});
}

async function patchScoutingMeta(prospectId, metaPatch) {
  const res = await api.post(SCOUTING_ENDPOINTS.focus, {
    prospect_id: prospectId,
    target_id: prospectId,
    target_type: "player",
    context: {
      meta_only: true,
      meta_patch: metaPatch,
      prospect_id: prospectId,
    },
  });
  return res?.data || {};
}

async function runProspectScoutAction(prospectId, action, extra = {}) {
  const endpoints = {
    film_study: SCOUTING_ENDPOINTS.filmStudy,
    player_focus: SCOUTING_ENDPOINTS.focus,
    assign: SCOUTING_ENDPOINTS.assign,
  };
  const path = endpoints[action] || SCOUTING_ENDPOINTS.focus;
  const res = await api.post(path, {
    prospect_id: prospectId,
    player_id: prospectId,
    target_id: prospectId,
    target_type: "player",
    action,
    ...extra,
  });
  return res?.data || {};
}

function coalesce(...values) {
  for (const value of values) {
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return undefined;
}

function kgToLbs(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  return Math.round(n * 2.20462);
}

function normalizeLeagueCode(code) {
  const raw = String(code || "").trim();
  const map = {
    CHL_OHL: "OHL",
    CHL_WHL: "WHL",
    CHL_QMJHL: "QMJHL",
    EU_J_SHL: "J20 Nationell",
    EU_J_LIIGA: "U20 SM-sarja",
    EU_J_DEL: "DEL",
    EU_J_SWISS: "NL",
    EU_J_CZ: "Czech Extraliga",
    EU_J_SK: "Slovak Extraliga",
    EU_J_KHL_JR: "MHL",
    EU_J_NOR: "Norway",
    EU_J_DEN: "Denmark",
    EU_J_AUT: "Austria",
    USHL: "USHL",
    NCAA: "NCAA",
    OHL: "OHL",
    WHL: "WHL",
    QMJHL: "QMJHL",
    SHL: "SHL",
    LIIGA: "Liiga",
    DEL: "DEL",
    CZECHIA: "Czech Extraliga",
  };
  return map[raw] || raw || "Unknown";
}

function resolveLeagueDisplay(row, base) {
  const formatted = formatProspectLeague(row);
  if (formatted) return formatted;
  const normalized = normalizeLeagueCode(row?.league_code);
  return normalized !== "Unknown" ? normalized : coalesce(base?.league, "Unknown");
}

function hasBackendStats(row) {
  if (row?.actual_stats && typeof row.actual_stats === "object") return true;
  return row?.gp !== undefined && row?.gp !== null;
}

function resolveActualStatsRow(row) {
  const actual = row?.actual_stats;
  if (actual && typeof actual === "object") {
    return {
      ...row,
      gp: actual.gp ?? actual.games_played ?? row.gp,
      goals: actual.goals ?? row.goals,
      assists: actual.assists ?? row.assists,
      points: actual.points ?? row.points,
      ppg: actual.ppg ?? actual.points_per_game ?? row.ppg,
      pim: actual.pim ?? row.pim,
      wins: actual.wins ?? row.wins,
      losses: actual.losses ?? row.losses,
      ot_losses: actual.ot_losses ?? row.ot_losses,
      save_pct: actual.save_pct ?? row.save_pct,
      gaa: actual.gaa ?? row.gaa,
      shutouts: actual.shutouts ?? row.shutouts,
    };
  }
  return row;
}

function resolveProjectedStatsRow(row) {
  const projected = row?.projected_stats;
  if (projected && typeof projected === "object") {
    return {
      gp: projected.projected_gp ?? projected.gp ?? row.projected_gp,
      goals: projected.projected_goals ?? projected.goals ?? row.projected_goals,
      assists: projected.projected_assists ?? projected.assists ?? row.projected_assists,
      points: projected.projected_points ?? projected.points ?? row.projected_points,
      ppg: projected.projected_ppg ?? projected.ppg ?? row.projected_ppg,
      wins: projected.projected_wins ?? projected.wins ?? row.projected_wins,
      savePct: projected.projected_save_pct ?? projected.save_pct ?? row.projected_save_pct,
      gaa: projected.projected_gaa ?? projected.gaa ?? row.projected_gaa,
      shutouts: projected.projected_shutouts ?? projected.shutouts ?? row.projected_shutouts,
    };
  }
  return {
    gp: row?.projected_gp,
    goals: row?.projected_goals,
    assists: row?.projected_assists,
    points: row?.projected_points,
    ppg: row?.projected_ppg,
    wins: row?.projected_wins,
    savePct: row?.projected_save_pct,
    gaa: row?.projected_gaa,
    shutouts: row?.projected_shutouts,
  };
}

function attrFromBackend(row, base, snakeKey, camelKey) {
  const raw = coalesce(row?.[snakeKey], row?.[camelKey]);
  if (raw !== undefined && raw !== null && Number.isFinite(Number(raw))) {
    return Math.round(Number(raw));
  }
  return base[camelKey];
}

function characterScoreFromRow(row, base) {
  const chapters = row?.chapter_profile?.chapters;
  if (chapters?.character != null && Number.isFinite(Number(chapters.character))) {
    return Math.round(Number(chapters.character));
  }
  if (row?.character_score != null && Number.isFinite(Number(row.character_score))) {
    return Math.round(Number(row.character_score));
  }
  if (row?.characterScore != null && Number.isFinite(Number(row.characterScore))) {
    return Math.round(Number(row.characterScore));
  }
  const mental = chapterScoreFromRow(row, "mental", null);
  if (mental != null) return mental;
  return null;
}

function chapterScoreFromRow(row, key, fallback = null) {
  const chapters = row?.chapter_profile?.chapters;
  if (chapters?.[key] != null && Number.isFinite(Number(chapters[key]))) {
    return Math.round(Number(chapters[key]));
  }
  const flat = row?.[key];
  if (flat != null && Number.isFinite(Number(flat))) {
    return Math.round(Number(flat));
  }
  return fallback;
}

function resolveWeightLbs(row, base) {
  const explicit = coalesce(row?.weight_lbs, row?.weightLbs);
  if (explicit != null && Number.isFinite(Number(explicit))) {
    return Math.round(Number(explicit));
  }
  if (row?.weight != null && Number.isFinite(Number(row.weight))) {
    const n = Number(row.weight);
    if (n >= 120) return Math.round(n);
    const converted = kgToLbs(n);
    return converted != null ? converted : base.weight;
  }
  return base.weight;
}

function mapBackendStats(row, base, pos, rank, league = "OHL") {
  if (!hasBackendStats(row)) {
    return {
      gp: 0,
      goals: 0,
      assists: 0,
      points: 0,
      wins: 0,
      savePct: null,
      gaa: null,
      _statsFromBackend: false,
    };
  }

  const src = resolveActualStatsRow(row);
  const gp = Number(src.gp) || 0;
  if (pos === "G") {
    const saveRaw = coalesce(src.save_pct, src.savePct);
    const gaaRaw = coalesce(src.gaa);
    return {
      gp,
      goals: 0,
      assists: 0,
      points: 0,
      wins: Number(src.wins) || 0,
      losses: Number(src.losses) || 0,
      otLosses: Number(src.ot_losses) || 0,
      savePct: saveRaw != null ? String(saveRaw) : null,
      gaa: gaaRaw != null ? String(gaaRaw) : null,
      shutouts: Number(src.shutouts) || 0,
      _statsFromBackend: true,
    };
  }

  const goals = Number(src.goals) || 0;
  const assists = Number(src.assists) || 0;
  const points = src.points != null ? Number(src.points) || 0 : goals + assists;
  const ppg = gp > 0 ? Number((points / gp).toFixed(3)) : null;
  const plusRaw = coalesce(src.plus_minus, src.plusMinus);
  const shotsRaw = coalesce(src.shots, src.shots_on_goal, src.sog);
  return {
    gp,
    goals,
    assists,
    points,
    pim: src.pim != null ? Number(src.pim) || 0 : null,
    plusMinus: plusRaw != null && plusRaw !== "" ? Number(plusRaw) : null,
    shots: shotsRaw != null && shotsRaw !== "" ? Number(shotsRaw) : null,
    wins: 0,
    savePct: null,
    gaa: null,
    ppg,
    _statsFromBackend: true,
  };
}

function splitName(fullName) {
  const parts = String(fullName || "").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return { firstName: "Prospect", lastName: "Player" };
  if (parts.length === 1) return { firstName: parts[0], lastName: "Player" };
  return { firstName: parts.slice(0, -1).join(" "), lastName: parts[parts.length - 1] };
}

/** A trait the backend actually sent, or null (never the placeholder stub's 65). */
function attrOrNull(row, keys) {
  for (const k of keys) {
    const v = row?.[k];
    if (v != null && v !== "" && Number.isFinite(Number(v))) {
      const n = Number(v);
      return n <= 1.5 ? n * 100 : n;
    }
  }
  return null;
}

const ARCHETYPE_LABELS = {
  PLAYMAKER: "Playmaker",
  SNIPER: "Sniper",
  POWER_FORWARD: "Power forward",
  GRINDER: "Grinder",
  ENFORCER: "Enforcer",
  SCORER: "Scoring forward",
  OFFENSIVE_D: "Offensive defenceman",
  OFFENSIVE_DEFENSEMAN: "Offensive defenceman",
  DEFENSIVE_D: "Shutdown defenceman",
  DEFENSIVE_DEFENSEMAN: "Shutdown defenceman",
  PUCK_MOVER: "Puck-moving defenceman",
  BUTTERFLY_G: "Butterfly goalie",
  HYBRID_G: "Hybrid goalie",
  STANDUP_G: "Positional goalie",
  ATHLETIC_G: "Athletic goalie",
};

/** Position-aware player type from the backend's archetype / playstyle. The board used
 *  to fall back to the stub's "Two-Way Forward" for everyone, goalies included. */
function prospectTypeLabel(row, pos) {
  const p = String(pos || "").toUpperCase();
  const isG = p === "G";
  const isD = p === "D" || p === "LD" || p === "RD";
  const explicit = String(row?.player_type || row?.playerType || "").trim();
  if (explicit) return explicit;
  const arch = String(row?.archetype || row?.dossier_archetype || "").trim().toUpperCase();
  if (arch === "TWO_WAY" || arch === "TWO_WAY_FORWARD" || arch === "TWO_WAY_D") {
    return isG ? "Goaltender" : isD ? "Two-way defenceman" : "Two-way forward";
  }
  if (ARCHETYPE_LABELS[arch]) return ARCHETYPE_LABELS[arch];
  const style = String(row?.playstyle || row?.dossier_play_style || "").trim();
  if (style) {
    const t = style.replace(/_/g, " ").replace(/defenseman/gi, "defenceman").toLowerCase();
    return t.charAt(0).toUpperCase() + t.slice(1);
  }
  if (arch) {
    const t = arch.replace(/_/g, " ").toLowerCase();
    return t.charAt(0).toUpperCase() + t.slice(1);
  }
  return isG ? "Goaltender" : isD ? "Defenceman" : p === "C" ? "Centre" : "Winger";
}

function mapBackendDraftBoard(entries, dateContext) {
  const rows = Array.isArray(entries) ? entries : [];
  if (!rows.length) return [];

  const mapped = rows.map((row, i) => {
    const fixedRow = applyProspectLeagueTeamFix(row);
    const rank = Number(fixedRow?.rank) || Number(fixedRow?.central_rank) || i + 1;
    const base = defaultProspectStub(rank);
    const nm = splitName(coalesce(row?.name, `${base.firstName} ${base.lastName}`));
    const pos = String(coalesce(row?.position, base.position) || "C").toUpperCase();
    String(row?.trend || "").toUpperCase();
    const backendStockRaw = coalesce(row?.stock_change, row?.stockChange, row?.stock_delta, row?.stockDelta);
    const backendStock = backendStockRaw != null && Number.isFinite(Number(backendStockRaw))
      ? Number(backendStockRaw)
      : null;
    const stock = backendStock != null ? backendStock : 0;
    const draftStock = normalizeBackendDraftStock(row, rank);
    const franchiseTier = normalizeBackendFranchiseTier(row);

    const league = resolveLeagueDisplay(fixedRow, base);
    const stats = mapBackendStats(fixedRow, base, pos, rank, league);
    const projected = resolveProjectedStatsRow(fixedRow);
    const recentForm = fixedRow?.recent_form && typeof fixedRow.recent_form === "object" ? fixedRow.recent_form : null;
    const scoutedRaw = coalesce(row?.scouted_percentage, row?.user_scouted_percentage, row?.team_scout_pct);
    const ambientRaw = coalesce(row?.public_scouting_confidence, row?.scouting_confidence, row?.scout_grade, base.completion);
    const scoutedNum = scoutedRaw != null && scoutedRaw !== "" ? Number(scoutedRaw) : null;
    const ambientNum = ambientRaw != null && ambientRaw !== "" ? Number(ambientRaw) : null;
    const isTranscendentRow = Boolean(row?.is_transcendent ?? row?.isTranscendent ?? row?.transcendent_talent ?? row?.cant_miss);
    const dedicatedScoutingPct = isTranscendentRow
      ? 100
      : (Number.isFinite(scoutedNum) && scoutedNum > 0
        ? Math.round(Math.min(100, Math.max(0, scoutedNum)))
        : null);
    const publicScoutingConfidence = isTranscendentRow
      ? 100
      : (Number.isFinite(ambientNum)
        ? Math.round(Math.min(100, Math.max(0, ambientNum)))
        : null);
    const completion = dedicatedScoutingPct ?? publicScoutingConfidence ?? (Number(base.completion) || 40);
    // Only YOUR dedicated file reveals the real OVR (it fell back to league-wide
    // coverage, so well-known prospects you never scouted showed an exact OVR).
    const ovrRevealed = false;
    const rawRange = row?.ovr_range;
    let ovrRange = rawRange && rawRange.low != null && rawRange.high != null
      ? { low: Number(rawRange.low), high: Number(rawRange.high) }
      : null;
    if (!ovrRange) {
      const cur = row?.current_ovr_range;
      if (Array.isArray(cur) && cur.length >= 2) {
        ovrRange = { low: Number(cur[0]), high: Number(cur[1]) };
      } else if (cur && cur.low != null && cur.high != null) {
        ovrRange = { low: Number(cur.low), high: Number(cur.high) };
      } else if (row?.public_ovr_low != null && row?.public_ovr_high != null) {
        ovrRange = { low: Number(row.public_ovr_low), high: Number(row.public_ovr_high) };
      }
    }

    const country = coalesce(row?.country, row?.nationality, base.country);
    const region = coalesce(row?.region, regionForCountry(country), base.region);
    const weightLbs = resolveWeightLbs(row, base);
    const countryCode = coalesce(
      row?.country_code,
      row?.countryCode,
      resolveCountryCode(country),
      resolveCountryCode(row?.birth_country),
      resolveCountryCode(row?.birthCountry),
    );

    return ensurePlayerHeadshotFields({
      ...base,
      ...stats,
      id: String(coalesce(row?.key, row?.id, base.id, `prospect-${rank}`)),
      name: coalesce(row?.name, `${nm.firstName} ${nm.lastName}`),
      rank,
      centralRank: Number(row?.central_rank) || rank,
      firstName: nm.firstName,
      lastName: nm.lastName,
      position: pos,
      age: Number(coalesce(row?.age, base.age)) || base.age,
      country,
      countryCode,
      region,
      league,
      leagueCode: coalesce(fixedRow?.league_code, fixedRow?.leagueCode),
      team: (() => {
        const cleaned = formatProspectTeam(fixedRow, coalesce(fixedRow?.team_name, fixedRow?.team, ""));
        if (cleaned && cleaned !== "—") return cleaned;
        return pickTeamName(league, seededNumber(String(fixedRow?.key || rank)));
      })(),
      leagueDisplay: formatProspectLeague(fixedRow),
      projection: coalesce(row?.projection, base.projection),
      talent: String(coalesce(row?.talent_grade, row?.scout_tier, base.talent) || "B"),
      playerType: prospectTypeLabel(row, pos),
      completion,
      dedicatedScoutingPct,
      publicScoutingConfidence,
      stock,
      stockLabel: coalesce(row?.stock_label, row?.stockLabel),
      stockReason: coalesce(row?.stock_reason, row?.stockReason),
      stockDirection: coalesce(row?.stock_direction, row?.stockDirection),
      characterConcerns: isTranscendentRow ? false : Boolean(row?.character_concerns ?? row?.characterConcerns),
      originStory: row?.origin_story && typeof row.origin_story === "object" ? row.origin_story : null,
      scoutingConfidence: Number(coalesce(row?.scouting_confidence, row?.scoutingConfidence)) || null,
      intelLabel: coalesce(row?.intel_label, row?.intelLabel),
      isTranscendent: Boolean(row?.is_transcendent ?? row?.isTranscendent ?? row?.transcendent_talent ?? row?.cant_miss),
      cantMiss: Boolean(row?.cant_miss ?? row?.cantMiss ?? row?.is_transcendent ?? row?.isTranscendent),
      classTier: row?.class_tier || row?.classTier || null,
      classIndicators: row?.class_indicators || row?.classIndicators || null,
      hometown: coalesce(row?.hometown, row?.birth_city, row?.birthCity),
      birthday: coalesce(row?.birthday, base.birthday),
      birthCity: coalesce(row?.hometown, row?.birth_city, row?.birthCity, country),
      height: coalesce(row?.height, row?.height_display, base.height),
      heightCm: row?.height_cm != null ? Number(row.height_cm) : (row?.heightCm != null ? Number(row.heightCm) : null),
      weight: weightLbs,
      handedness: coalesce(row?.handedness, base.handedness),
      ceilingHidden: Boolean(row?.ceiling_hidden ?? row?.ceilingHidden),
      ceilingState: coalesce(row?.ceiling_state, row?.ceilingState),
      ceilingVisibility: row?.ceiling_visibility != null
        ? Number(row.ceiling_visibility)
        : (row?.ceilingVisibility != null ? Number(row.ceilingVisibility) : null),
      ceilingHint: coalesce(row?.ceiling_hint, row?.ceilingHint),
      floorScore: row?.floor_score != null
        ? Number(row.floor_score)
        : (row?.floorScore != null ? Number(row.floorScore) : null),
      potentialLabel: coalesce(row?.potential, row?.potential_label),
      potentialTrend: coalesce(row?.potential_trend, row?.potentialTrend),
      potentialTrendLabel: coalesce(row?.potential_trend_label, row?.potentialTrendLabel),
      potentialChangeEst: row?.potential_change_est != null ? Number(row.potential_change_est) : null,
      potentialScore: (row?.ceiling_hidden ?? row?.ceilingHidden)
        ? null
        : (row?.potential_score != null ? Number(row.potential_score) : null),
      potentialRange: (row?.ceiling_hidden ?? row?.ceilingHidden)
        ? null
        : (row?.potential_range && row.potential_range.low != null && row.potential_range.high != null
          ? { low: Number(row.potential_range.low), high: Number(row.potential_range.high) }
          : null),
      riskLabel: coalesce(row?.risk, row?.risk_label),
      nhlEta: formatNhlEta(coalesce(row?.nhl_eta, row?.nhlEta), null),
      isGem: row?.is_gem != null ? Boolean(row.is_gem) : row?.isGem != null ? Boolean(row.isGem) : base.isGem,
      isBustRisk: row?.is_bust_risk != null
        ? Boolean(row.is_bust_risk)
        : row?.isBustRisk != null
        ? Boolean(row.isBustRisk)
        : base.isBustRisk,
      ovrHint: null,
      ovrRange,
      ovrRevealed,
      scoutTags: Array.isArray(row?.scout_tags) ? row.scout_tags : (row?.auto_scout?.tags || []),
      scoutProjection: row?.scout_projection || row?.auto_scout?.projection || "",
      scoutConfidence: row?.scout_confidence || row?.auto_scout?.confidence || "",
      scoutSummary: row?.scout_summary || row?.auto_scout?.summary || "",
      skating: attrFromBackend(row, base, "skating", "skating"),
      shooting: attrFromBackend(row, base, "shooting", "shooting"),
      passing: attrFromBackend(row, base, "passing", "passing"),
      defense: attrFromBackend(row, base, "defense", "defense"),
      physical: attrFromBackend(row, base, "physical", "physical"),
      hockeyIQ: attrFromBackend(row, base, "hockey_iq", "hockeyIQ"),
      compete: attrOrNull(row, ["compete", "work_ethic"]),
      leadership: attrFromBackend(row, base, "leadership", "leadership"),
      workEthic: attrFromBackend(row, base, "work_ethic", "workEthic"),
      coachability: attrOrNull(row, ["coachability"]),
      consistency: attrOrNull(row, ["consistency"]),
      poise: attrOrNull(row, ["poise", "mental_toughness"]),
      glove: attrFromBackend(row, base, "glove", "glove"),
      blocker: attrFromBackend(row, base, "blocker", "blocker"),
      reflexes: attrFromBackend(row, base, "reflexes", "reflexes"),
      reboundControl: attrFromBackend(row, base, "rebound_control", "reboundControl"),
      positioning: attrFromBackend(row, base, "positioning", "positioning"),
      puckHandling: attrFromBackend(row, base, "puck_handling", "puckHandling"),
      athleticism: attrFromBackend(row, base, "athleticism", "athleticism"),
      morale: base.morale,
      character: characterScoreFromRow(row, base),
      characterScore: characterScoreFromRow(row, base),
      chapterProfile: row?.chapter_profile || null,
      competitiveness: attrFromBackend(row, base, "competitiveness", "competitiveness"),
      sociability: attrFromBackend(row, base, "sociability", "sociability"),
      fit: base.fit,
      watchlist: Boolean(row?.watchlist),
      target: Boolean(row?.target),
      doNotDraft: Boolean(row?.do_not_draft || row?.doNotDraft),
      assignedScout: coalesce(row?.assigned_scout, row?.assignedScout) || null,
      productionContext: coalesce(row?.production_context, row?.productionContext),
      translationRisk: coalesce(row?.translation_risk, row?.translationRisk),
      scoringEnvironment: coalesce(row?.scoring_environment, row?.scoringEnvironment),
      leagueDifficulty: coalesce(row?.league_difficulty, row?.leagueDifficulty),
      productionAdjustedScore: row?.production_adjusted_score ?? row?.productionAdjustedScore ?? null,
      nhle: Number.isFinite(Number(row?.nhle)) && row?.nhle != null ? Number(row.nhle) : null,
      ppg: stats.ppg != null
        ? Number(stats.ppg)
        : stats.gp > 0
        ? Number((stats.points / stats.gp).toFixed(3))
        : null,
      projectedGp: projected.gp != null ? Number(projected.gp) : null,
      projectedGoals: projected.goals != null ? Number(projected.goals) : null,
      projectedAssists: projected.assists != null ? Number(projected.assists) : null,
      projectedPoints: projected.points != null ? Number(projected.points) : null,
      projectedPpg: projected.ppg != null ? Number(projected.ppg) : null,
      projectedWins: projected.wins != null ? Number(projected.wins) : null,
      projectedSavePct: projected.savePct != null ? String(projected.savePct) : null,
      projectedGaa: projected.gaa != null ? String(projected.gaa) : null,
      recentForm,
      hasNoGames: stats._statsFromBackend && Number(stats.gp) === 0,
      draftStock,
      franchiseTier,
      backendStockSource: draftStock.source,
      draftRankReasonCodes: Array.isArray(row?.draft_rank_reason_codes)
        ? row.draft_rank_reason_codes
        : Array.isArray(row?.draftRankReasonCodes)
        ? row.draftRankReasonCodes
        : [],
      prospectRole: coalesce(row?.prospect_role, row?.prospectRole),
      roleAdjustedProduction: row?.role_adjusted_production ?? row?.roleAdjustedProduction ?? null,
      defensiveProjectionBonus: row?.defensive_projection_bonus ?? row?.defensiveProjectionBonus ?? null,
      analytics: row?.analytics && typeof row.analytics === "object" ? row.analytics : null,
    });
  });

  return addPositionRanks(mapped);
}

const FRANCHISE_TIER_ORDER = {
  franchise_swing: 1,
  core_upside: 2,
  debate_room: 3,
  safe_depth: 4,
  mystery_box: 5,
  late_flyer: 6,
  unclassified: 999,
};

const FRANCHISE_TIER_LABELS = {
  franchise_swing: "Franchise Swing",
  core_upside: "Core Upside",
  debate_room: "Debate Room",
  safe_depth: "Safe Depth",
  mystery_box: "Mystery Box",
  late_flyer: "Late Flyer",
  unclassified: "Unclassified",
};

function normalizeBackendDraftStock(row, rank = 0) {
  const nested = row?.draft_stock || row?.draftStock;
  if (nested && typeof nested === "object" && nested.source === "backend") {
    const direction = String(nested.direction || "UNKNOWN").toUpperCase();
    const unit = String(nested.stock_unit || nested.stockUnit || (String(nested.stock_mode || nested.stockMode) === "rank_change" ? "rank" : "heat"));
    const mode = String(nested.stock_mode || nested.stockMode || (unit === "rank" ? "rank_change" : "weekly_heat"));
    return {
      direction,
      deltaRank: Number(nested.delta_rank ?? nested.deltaRank ?? nested.display_delta) || 0,
      rankDelta: Number(nested.rank_delta ?? nested.rankDelta) || 0,
      stockHeat: Number(nested.stock_heat ?? nested.stockHeat) || 0,
      stockMode: mode,
      stockUnit: unit,
      previousRank: nested.previous_rank ?? nested.previousRank ?? null,
      currentRank: Number(nested.current_rank ?? nested.currentRank ?? rank) || rank,
      label: String(nested.label || "No Movement Data"),
      reason: String(nested.reason || ""),
      confidence: Number(nested.confidence) || 0,
      updatedAt: String(nested.updated_at || nested.updatedAt || ""),
      source: "backend",
      available: direction !== "UNKNOWN" || Boolean(nested.reason),
    };
  }
  const hasFlat = coalesce(row?.stock_change, row?.stockChange, row?.stock_delta, row?.stockDelta) != null
    || coalesce(row?.stock_label, row?.stockLabel, row?.stock_reason, row?.stockReason) != null
    || coalesce(row?.trend, row?.stock_direction, row?.stockDirection);
  if (!hasFlat) {
    return {
      direction: "UNKNOWN",
      deltaRank: 0,
      rankDelta: 0,
      stockHeat: 0,
      stockMode: "none",
      stockUnit: "heat",
      previousRank: null,
      currentRank: rank,
      label: "No Movement Data",
      reason: "",
      confidence: 0,
      updatedAt: "",
      source: "backend",
      available: false,
    };
  }
  const trend = String(row?.trend || row?.stock_direction || row?.stockDirection || "SAME").toUpperCase();
  const directionMap = { UP: "UP", DOWN: "DOWN", SAME: "STABLE", NEW: "NEW", FLAT: "STABLE", RISING: "UP", FALLING: "DOWN" };
  const direction = directionMap[trend] || "UNKNOWN";
  const delta = Number(coalesce(row?.stock_change, row?.stockChange, row?.stock_delta, row?.stockDelta)) || 0;
  const prev = row?.previous_rank ?? row?.previousRank ?? row?.rank_prev ?? row?.rankPrev;
  const mode = String(coalesce(row?.stock_mode, row?.stockMode) || "weekly_heat");
  const unit = String(coalesce(row?.stock_unit, row?.stockUnit) || (mode === "rank_change" ? "rank" : "heat"));
  return {
    direction,
    deltaRank: delta,
    rankDelta: Number(coalesce(row?.rank_delta, row?.rankDelta, row?.rank_change, row?.rankChange)) || 0,
    stockHeat: Number(coalesce(row?.stock_heat, row?.stockHeat, row?.weekly_stock_delta, row?.weeklyStockDelta)) || 0,
    stockMode: mode,
    stockUnit: unit,
    previousRank: prev != null ? Number(prev) : null,
    currentRank: Number(row?.rank ?? rank) || rank,
    label: String(coalesce(row?.stock_label, row?.stockLabel) || (direction === "STABLE" ? "Holding" : direction === "UP" ? "Rising" : direction === "DOWN" ? "Falling" : direction === "NEW" ? "New Entry" : "No Movement Data")),
    reason: String(coalesce(row?.stock_reason, row?.stockReason) || ""),
    confidence: Number(nestedConfidence(row)) || 0,
    updatedAt: String(row?.last_prospect_stat_update_date || ""),
    source: "backend",
    available: true,
  };
}

function nestedConfidence(row) {
  const nested = row?.draft_stock || row?.draftStock;
  if (nested && nested.confidence != null) return Number(nested.confidence);
  // Prefer sample-based stock confidence when present; do not fall back to scout %.
  return Number(coalesce(row?.stock_confidence, row?.stockConfidence)) || 0;
}

function normalizeBackendFranchiseTier(row) {
  const nested = row?.franchise_tier || row?.franchiseTier;
  if (nested && typeof nested === "object" && nested.source === "backend") {
    const key = String(nested.key || "unclassified");
    return {
      key,
      label: String(nested.label || FRANCHISE_TIER_LABELS[key] || "Unclassified"),
      order: Number(nested.order ?? FRANCHISE_TIER_ORDER[key]) || FRANCHISE_TIER_ORDER[key] || 999,
      confidence: Number(nested.confidence) || 0,
      reason: String(nested.reason || ""),
      source: "backend",
      available: key !== "unclassified" || Boolean(nested.reason),
    };
  }
  const flatKey = coalesce(row?.tier_key, row?.tierKey);
  if (flatKey) {
    const key = String(flatKey);
    return {
      key,
      label: String(coalesce(row?.tier_label, row?.tierLabel, FRANCHISE_TIER_LABELS[key]) || "Unclassified"),
      order: Number(FRANCHISE_TIER_ORDER[key]) || 999,
      confidence: Number(coalesce(row?.tier_confidence, row?.tierConfidence)) || 0,
      reason: String(coalesce(row?.tier_reason, row?.tierReason) || ""),
      source: "backend",
      available: true,
    };
  }
  return {
    key: "unclassified",
    label: "Unclassified",
    order: 999,
    confidence: 0,
    reason: "Backend tier data unavailable",
    source: "backend",
    available: false,
  };
}

function fullName(player) {
  return `${player.firstName} ${player.lastName}`;
}

function normalizeId(v) {
  return String(v ?? "").trim().toLowerCase();
}

function toFiniteOrNull(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function collectStandings(franchiseState) {
  if (Array.isArray(franchiseState?.standings)) return franchiseState.standings;
  if (Array.isArray(franchiseState?.standings?.teams)) return franchiseState.standings.teams;
  if (Array.isArray(franchiseState?.league_standings)) return franchiseState.league_standings;
  return [];
}

function standingRowForUserTeam(franchiseState) {
  const tid = String(franchiseState?.team?.id ?? franchiseState?.user_team_id ?? "");
  if (!tid) return null;
  return collectStandings(franchiseState).find((r) => String(r.team_id || r.id) === tid) || null;
}

function safePickTeamIdentity(franchiseState) {
  const team = franchiseState?.team || {};
  const userTeam = franchiseState?.user_team || {};
  return {
    id: normalizeId(
      userTeam.id
      ?? userTeam.team_id
      ?? team.id
      ?? team.team_id
      ?? franchiseState?.user_team_id
    ),
    abbr: String(
      userTeam.abbreviation
      ?? userTeam.abbrev
      ?? team.abbreviation
      ?? team.abbrev
      ?? ""
    ).trim(),
  };
}

function resolveRecord(franchiseState) {
  const direct = franchiseState?.team?.record || franchiseState?.record;
  if (direct) {
    if (typeof direct === "string") return direct;
    const w = direct.w ?? direct.wins;
    const l = direct.l ?? direct.losses;
    const otl = direct.otl ?? direct.ot ?? direct.overtime_losses;
    if (w != null || l != null || otl != null) {
      return `${w ?? 0}-${l ?? 0}-${otl ?? 0}`;
    }
  }

  const row = standingRowForUserTeam(franchiseState);
  if (row) {
    const w = row.w ?? row.wins;
    const l = row.l ?? row.losses;
    const otl = row.otl ?? row.ot ?? row.overtime_losses;
    if (w != null || l != null || otl != null) {
      return `${w ?? 0}-${l ?? 0}-${otl ?? 0}`;
    }
  }

  const team = franchiseState?.team || {};
  const userTeam = franchiseState?.user_team || {};
  const standings = franchiseState?.standings || franchiseState?.team_standings || {};
  const wins = toFiniteOrNull(
    userTeam.wins ?? team.wins ?? standings.wins ?? standings.w ?? 0
  );
  const losses = toFiniteOrNull(
    userTeam.losses ?? team.losses ?? standings.losses ?? standings.l ?? 0
  );
  const otl = toFiniteOrNull(
    userTeam.ot_losses
    ?? userTeam.otl
    ?? team.ot_losses
    ?? team.otl
    ?? standings.ot_losses
    ?? standings.otl
    ?? 0
  );
  return `${wins ?? 0}-${losses ?? 0}-${otl ?? 0}`;
}

function resolveTeamLogo(franchiseState) {
  const team = franchiseState?.team || {};
  const userTeam = franchiseState?.user_team || {};
  const resolved = resolveFranchiseTeamLogo(userTeam, userTeam?.name || team?.name || "");
  if (resolved) return resolved;
  const logo = userTeam.logo ?? userTeam.logo_url ?? team.logo ?? team.logo_url ?? "";
  return typeof logo === "string" ? logo.trim() : "";
}

function resolveTeamAbbr(franchiseState) {
  const team = franchiseState?.team || {};
  const userTeam = franchiseState?.user_team || {};
  return String(
    userTeam.abbreviation
    ?? userTeam.abbrev
    ?? team.abbreviation
    ?? team.abbrev
    ?? team.short_name
    ?? team.name
    ?? "TEAM"
  ).trim();
}

function resolveTeamToken(franchiseState) {
  const abbr = resolveTeamAbbr(franchiseState);
  if (/[A-Za-z]/.test(abbr)) return abbr.toUpperCase().slice(0, 3);
  const team = franchiseState?.team || {};
  const userTeam = franchiseState?.user_team || {};
  const name = String(userTeam.name ?? team.name ?? "").trim();
  if (name) {
    const token = name.split(/\s+/).map((x) => x[0]).join("").toUpperCase();
    if (token) return token.slice(0, 3);
  }
  return "TM";
}


function matchesPickYear(pick, draftYear) {
  const raw = (
    pick?.draft_year
    ?? pick?.draftYear
    ?? pick?.year
    ?? pick?.season_year
    ?? pick?.season
    ?? pick?.round_year
  );
  if (raw == null || raw === "") return false;
  const n = Number(raw);
  if (Number.isFinite(n)) return n === Number(draftYear);
  const s = String(raw);
  if (s.includes(String(draftYear))) return true;
  const idBlob = String(pick?.pick_id ?? pick?.id ?? "");
  const idMatch = idBlob.match(/\b(\d{4})\b/);
  if (idMatch) {
    return Number(idMatch[1]) === Number(draftYear);
  }
  return false;
}

function flattenPickPool(pool) {
  if (Array.isArray(pool)) return pool;
  if (!pool || typeof pool !== "object") return [];
  const values = Object.values(pool);
  const out = [];
  for (const v of values) {
    if (Array.isArray(v)) out.push(...v);
    else if (v && typeof v === "object") {
      if (
        v.draft_year != null
        || v.year != null
        || v.round != null
        || v.owner_team_id != null
        || v.team_id != null
      ) {
        out.push(v);
      } else {
        out.push(...flattenPickPool(v));
      }
    }
  }
  return out;
}

function resolveOwnedPickCount(franchiseState, draftYear) {
  const teamIdentity = safePickTeamIdentity(franchiseState);
  const tradeTeams = franchiseState?.trade_assets?.teams || franchiseState?.tradeAssets?.teams || {};
  const tradeTeamEntries = tradeTeams && typeof tradeTeams === "object" ? Object.entries(tradeTeams) : [];
  const normalizedTeamId = normalizeId(teamIdentity.id);
  const normalizedTeamAbbr = normalizeId(teamIdentity.abbr);
  const keyMatchedTradeTeamBlock = tradeTeamEntries.find(([key]) => {
    const nk = normalizeId(key);
    if (!nk) return false;
    return (
      (normalizedTeamId && nk === normalizedTeamId)
      || (normalizedTeamAbbr && nk === normalizedTeamAbbr)
    );
  })?.[1] || null;
  const tradeTeamList = tradeTeams && typeof tradeTeams === "object" ? Object.values(tradeTeams) : [];
  const fallbackTradeTeamBlock = tradeTeamList.find((block) => {
    const bid = normalizeId(block?.team_id ?? block?.id ?? block?.owner_team_id);
    const babbr = normalizeId(block?.abbreviation ?? block?.abbr);
    return (
      (teamIdentity.id && bid && bid === teamIdentity.id)
      || (teamIdentity.abbr && babbr && babbr === normalizeId(teamIdentity.abbr))
    );
  }) || null;
  const directTradeTeamBlock = (
    (teamIdentity.id && tradeTeams[teamIdentity.id])
    || tradeTeams[String(franchiseState?.user_team_id ?? "")]
    || tradeTeams[String(franchiseState?.team?.id ?? "")]
    || keyMatchedTradeTeamBlock
    || fallbackTradeTeamBlock
    || null
  );
  const teamPicks = flattenPickPool(
    directTradeTeamBlock?.picks
    ?? directTradeTeamBlock?.draft_picks
    ?? []
  );
  if (!teamPicks.length || !draftYear) return null;
  const ownedForYear = teamPicks.filter((pick) => matchesPickYear(pick, draftYear));
  return ownedForYear.length;
}



function formatLeaderValue(value, { decimals = 0, suffix = "" } = {}) {
  if (value == null || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (decimals > 0) return `${n.toFixed(decimals)}${suffix}`;
  return `${Math.round(n)}${suffix}`;
}

function leaderPpg(player) {
  const gp = Number(player?.gp) || 0;
  if (gp <= 0) return null;
  return Number(prospectPpgValue(player).toFixed(3));
}

function shootingPctFor(player) {
  const shots = Number(player?.shots);
  const goals = Number(player?.goals);
  if (!Number.isFinite(shots) || shots <= 0 || !Number.isFinite(goals)) return null;
  return Number(((goals / shots) * 100).toFixed(1));
}

function leaderFirstPresent(sources, keys) {
  for (const key of keys) {
    for (const src of sources) {
      if (!src || typeof src !== "object") continue;
      const v = src[key];
      if (v != null && v !== "") return v;
    }
  }
  return undefined;
}

function leaderNum(v) {
  if (v == null || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function leaderPct(v) {
  const n = leaderNum(v);
  if (n == null) return null;
  if (n > 0 && n <= 1) return Number((n * 100).toFixed(1));
  return Number(n.toFixed(1));
}

function leaderPctFromSources(sources, keys) {
  for (const key of keys) {
    for (const src of sources) {
      if (!src || typeof src !== "object") continue;
      if (src[key] != null && src[key] !== "") return leaderPct(src[key]);
    }
  }
  return null;
}

function extractProspectAnalytics(player, profile) {
  const embedded = player?.analytics && typeof player.analytics === "object" ? player.analytics : null;
  const profileAnalytics = profile?.analytics && typeof profile.analytics === "object" ? profile.analytics : null;
  const statsAnalytics = profile?.stats?.analytics && typeof profile.stats.analytics === "object"
    ? profile.stats.analytics
    : null;
  const sources = [embedded, profileAnalytics, statsAnalytics, player, profile?.stats, profile, player?.rawData].filter(Boolean);
  const pick = (...keys) => leaderFirstPresent(sources, keys);
  const gp = Number(player?.gp) || 0;
  const shots = leaderNum(pick("shots", "sog", "shots_on_goal"));
  const shotRateRaw = leaderNum(pick("shot_rate", "shots_per_game", "sog_per_game"));
  const xgf_pct = leaderPctFromSources(sources, ["xgf_pct", "xGF_pct", "expected_goals_pct"]);
  let cf_pct = leaderPctFromSources(sources, ["cf_pct", "corsi_pct", "corsi_percentage"]);
  // Avoid mirroring xGF% into CF% when Corsi was never supplied on the payload.
  if (cf_pct != null && xgf_pct != null && cf_pct === xgf_pct) {
    const hasCf = sources.some((src) => src && (
      src.cf_pct != null || src.corsi_pct != null || src.corsi_percentage != null
    ));
    if (!hasCf) cf_pct = null;
  }
  return {
    xgf_pct,
    cf_pct,
    ff_pct: leaderPct(pick("ff_pct", "fenwick_pct", "fenwick_percentage")),
    war: leaderNum(pick("war", "WAR", "player_war")),
    offensive_war: leaderNum(pick("offensive_war", "off_war", "owar")),
    defensive_war: leaderNum(pick("defensive_war", "def_war", "dwar")),
    shooting_pct: shootingPctFor(player) ?? leaderPct(pick("shooting_pct", "sh_pct")),
    plus_minus: player?.plusMinus != null ? leaderNum(player.plusMinus) : leaderNum(pick("plus_minus", "plusMinus")),
    primary_points: leaderNum(pick("primary_points", "primary_pts")),
    shot_rate: shotRateRaw ?? (gp > 0 && shots != null ? Number((shots / gp).toFixed(2)) : null),
    toi: leaderNum(pick("toi", "toi_avg", "avg_toi", "time_on_ice")),
    defensive_impact: leaderNum(pick("defensive_impact", "defense_score")),
    quality_of_competition: leaderNum(pick("quality_of_competition", "qoc")),
    quality_of_teammates: leaderNum(pick("quality_of_teammates", "qot")),
    gsax: leaderNum(pick("gsax", "goals_saved_above_expected", "GSAx")),
    quality_starts: leaderNum(pick("quality_starts", "qs")),
  };
}

function formatLeaderPct(v) {
  if (v == null) return "—";
  return `${Number(v).toFixed(1)}%`;
}

function formatLeaderSigned(v, decimals = 1) {
  if (v == null) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (n > 0) return `+${n.toFixed(decimals)}`;
  return n.toFixed(decimals);
}

function formatLeaderStockDisplay(row, { emphasize = false } = {}) {
  const draft = row.draftStock || null;
  const delta = Number(draft?.deltaRank ?? row.stockDelta) || 0;
  const unit = String(draft?.stockUnit || "heat");
  const suffix = emphasize && unit === "rank" && delta !== 0 ? " rk" : "";
  if (delta > 0) return { text: `+${delta}${suffix}`, cls: "is-up" };
  if (delta < 0) return { text: `${delta}${suffix}`, cls: "is-down" };
  if (!draft?.available && draft?.direction === "UNKNOWN") {
    return { text: "—", cls: "is-neutral" };
  }
  if (emphasize) return { text: "+0", cls: "is-neutral" };
  return { text: "+0", cls: "is-neutral" };
}

const LEADER_MODE_META = {
  points: { eyebrow: "Draft Class", title: "Points Leaders", emphasis: "points" },
  goals: { eyebrow: "Draft Class", title: "Goals Leaders", emphasis: "goals" },
  assists: { eyebrow: "Draft Class", title: "Assists Leaders", emphasis: "assists" },
  ppg: { eyebrow: "Draft Class", title: "Points Per Game", emphasis: "ppg" },
  defense: { eyebrow: "Defensemen", title: "D Scoring Leaders", emphasis: "points" },
  goalies: { eyebrow: "Goaltenders", title: "Goalie Leaders", emphasis: "goalie" },
  stock: { eyebrow: "Stock Market", title: "Rising Prospects", emphasis: "stock" },
  analytics: { eyebrow: "Adaptive Analytics", title: "Advanced Stat Leaders", emphasis: "analytics" },
};

const LEADER_SORT_VIEW_MODES = [
  { key: "production", label: "Production" },
  { key: "analytics", label: "Analytics" },
  { key: "draft", label: "Draft Stock" },
];

const LEADER_METRICS = {
  gp: { key: "gp", label: "GP", group: "production", format: (v) => formatLeaderValue(v) },
  goals: { key: "goals", label: "G", group: "production", format: (v) => formatLeaderValue(v) },
  assists: { key: "assists", label: "A", group: "production", format: (v) => formatLeaderValue(v) },
  points: { key: "points", label: "PTS", group: "production", format: (v) => formatLeaderValue(v) },
  ppg: { key: "ppg", label: "PPG", group: "production", format: (v) => (v == null ? "—" : Number(v).toFixed(2)) },
  nhle: { key: "nhle", label: "NHLe", group: "adjusted", format: (v) => (v == null ? "—" : Number(v).toFixed(0)) },
  adj_ppg: { key: "adj_ppg", label: "Adj PPG", group: "adjusted", format: (v) => (v == null ? "—" : Number(v).toFixed(2)) },
  shooting_pct: { key: "shooting_pct", label: "SH%", group: "efficiency", format: (v) => formatLeaderPct(v) },
  plus_minus: {
    key: "plus_minus",
    label: "+/-",
    group: "efficiency",
    format: (v) => (v == null ? "—" : (v > 0 ? `+${v}` : String(v))),
  },
  xgf_pct: { key: "xgf_pct", label: "xGF%", group: "analytics", format: (v) => formatLeaderPct(v) },
  cf_pct: { key: "cf_pct", label: "CF%", group: "analytics", format: (v) => formatLeaderPct(v) },
  ff_pct: { key: "ff_pct", label: "FF%", group: "analytics", format: (v) => formatLeaderPct(v) },
  war: { key: "war", label: "WAR", group: "analytics", format: (v) => formatLeaderSigned(v, 2) },
  offensive_war: { key: "offensive_war", label: "Off WAR", group: "analytics", format: (v) => formatLeaderSigned(v, 2) },
  defensive_war: { key: "defensive_war", label: "Def WAR", group: "analytics", format: (v) => formatLeaderSigned(v, 2) },
  defensive_impact: { key: "defensive_impact", label: "Def Imp", group: "analytics", format: (v) => formatLeaderSigned(v, 1) },
  primary_points: { key: "primary_points", label: "Prim P", group: "analytics", format: (v) => formatLeaderValue(v) },
  shot_rate: { key: "shot_rate", label: "Shots/G", group: "analytics", format: (v) => (v == null ? "—" : Number(v).toFixed(2)) },
  quality_of_competition: { key: "quality_of_competition", label: "QoC", group: "analytics", format: (v) => (v == null ? "—" : Number(v).toFixed(1)) },
  quality_of_teammates: { key: "quality_of_teammates", label: "QoT", group: "analytics", format: (v) => (v == null ? "—" : Number(v).toFixed(1)) },
  draft_rank: { key: "draft_rank", label: "Draft", group: "draft", format: (v) => (v == null ? "—" : `#${v}`), sortAsc: true },
  stock_delta: { key: "stock_delta", label: "Stock", group: "draft", format: (v, row) => formatLeaderStockDisplay(row || {}, { emphasize: true }).text },
  scout_pct: { key: "scout_pct", label: "Scout", group: "draft", format: (v) => (v == null ? "—" : `${Math.round(v)}%`) },
  wins: { key: "wins", label: "W", group: "production", format: (v) => formatLeaderValue(v) },
  save_pct: { key: "save_pct", label: "SV%", group: "production", format: (v, row) => (row?.savePct != null ? row.savePct : v != null ? String(v) : "—") },
  gaa: { key: "gaa", label: "GAA", group: "production", format: (v, row) => (row?.gaa != null ? row.gaa : v != null ? String(v) : "—"), sortAsc: true },
  shutouts: { key: "shutouts", label: "SO", group: "production", format: (v) => formatLeaderValue(v) },
  gsax: { key: "gsax", label: "GSAx", group: "analytics", format: (v) => formatLeaderSigned(v, 2) },
  quality_starts: { key: "quality_starts", label: "QS", group: "analytics", format: (v) => formatLeaderValue(v) },
};

const LEADER_SORT_BAR_BY_VIEW = {
  production: ["points", "ppg", "goals", "assists", "gp", "shooting_pct", "plus_minus"],
  analytics: ["war", "offensive_war", "defensive_war", "xgf_pct", "cf_pct", "shooting_pct", "plus_minus", "defensive_impact"],
  draft: ["draft_rank", "stock_delta", "scout_pct"],
};

const LEADER_GOALIE_SORT_BAR = ["wins", "save_pct", "gaa", "gp", "shutouts", "gsax", "quality_starts"];

const LEADER_ROW_METRICS_SKATER = {
  production: ["gp", "goals", "assists", "points", "ppg"],
  adjusted: ["nhle", "adj_ppg"],
  efficiency: ["shooting_pct", "plus_minus"],
  analytics: ["xgf_pct", "cf_pct", "war", "offensive_war", "defensive_war"],
};

const LEADER_ROW_METRICS_GOALIE = {
  production: ["gp", "wins", "save_pct", "gaa", "shutouts"],
  analytics: ["gsax", "quality_starts"],
};

const LEADER_MODE_DEFAULT_SORT = {
  points: "points",
  goals: "goals",
  assists: "assists",
  ppg: "ppg",
  defense: "points",
  goalies: "wins",
  stock: "stock_delta",
  analytics: "war",
};

function getLeaderMetricRaw(row, metricKey) {
  if (!row || !metricKey) return null;
  if (metricKey === "gp") return leaderNum(row.gp);
  if (metricKey === "goals") return leaderNum(row.goals);
  if (metricKey === "assists") return leaderNum(row.assists);
  if (metricKey === "points") return leaderNum(row.points);
  if (metricKey === "ppg") return row.ppg != null ? leaderNum(row.ppg) : null;
  if (metricKey === "nhle") return row.nhle != null ? leaderNum(row.nhle) : null;
  if (metricKey === "adj_ppg") return row.adjPpg != null ? leaderNum(row.adjPpg) : null;
  if (metricKey === "draft_rank") return leaderNum(row.draftRank);
  if (metricKey === "stock_delta") return leaderNum(row.stockDelta);
  if (metricKey === "scout_pct") return leaderNum(row.scoutPct);
  if (metricKey === "wins") return leaderNum(row.wins);
  if (metricKey === "shutouts") return leaderNum(row.shutouts);
  if (metricKey === "save_pct") {
    const raw = row.savePct;
    if (raw == null || raw === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  }
  if (metricKey === "gaa") {
    const raw = row.gaa;
    if (raw == null || raw === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  }
  const analytics = row.analytics || {};
  if (metricKey === "shooting_pct") return leaderNum(row.shootingPct ?? analytics.shooting_pct);
  if (metricKey === "plus_minus") return leaderNum(row.plusMinus ?? analytics.plus_minus);
  return leaderNum(analytics[metricKey]);
}

function formatLeaderMetric(row, metricKey) {
  const def = LEADER_METRICS[metricKey];
  if (!def) return "—";
  const raw = getLeaderMetricRaw(row, metricKey);
  if (raw == null && metricKey !== "save_pct" && metricKey !== "gaa" && metricKey !== "stock_delta") return "—";
  return def.format(raw, row);
}

function leaderSortMetricValue(row, metricKey) {
  return getLeaderMetricRaw(row, metricKey);
}

function sortLeaderRowsByMetric(rows, metricKey, direction = "desc") {
  if (!metricKey || !rows?.length) return rows || [];
  const def = LEADER_METRICS[metricKey];
  const invert = Boolean(def?.sortAsc);
  const desc = invert ? direction === "asc" : direction !== "asc";
  return [...rows].sort((a, b) => {
    const va = leaderSortMetricValue(a, metricKey);
    const vb = leaderSortMetricValue(b, metricKey);
    const aMissing = va == null || !Number.isFinite(Number(va));
    const bMissing = vb == null || !Number.isFinite(Number(vb));
    if (aMissing && bMissing) return 0;
    if (aMissing) return 1;
    if (bMissing) return -1;
    const diff = Number(vb) - Number(va);
    return desc ? diff : -diff;
  });
}

function defaultSortForLeaderMode(leaderMode, prospects) {
  const key = LEADER_MODE_DEFAULT_SORT[leaderMode] || "points";
  if (leaderMode === "analytics") {
    const skaters = (prospects || []).filter((p) => p.position !== "G");
    for (const skater of skaters) {
      const analytics = extractProspectAnalytics(skater);
      if (analytics.war != null) return "war";
    }
    return "points";
  }
  return key;
}

function resolveHeroMetricKey(leaderMode, activeSortKey) {
  if (activeSortKey) return activeSortKey;
  return LEADER_MODE_DEFAULT_SORT[leaderMode] || "points";
}

function resolveSortViewMode(leaderMode) {
  if (leaderMode === "analytics") return "analytics";
  if (leaderMode === "stock") return "draft";
  return "production";
}

function sortBarMetricsForMode(leaderMode, sortViewMode) {
  if (leaderMode === "goalies") return LEADER_GOALIE_SORT_BAR;
  return LEADER_SORT_BAR_BY_VIEW[sortViewMode] || LEADER_SORT_BAR_BY_VIEW.production;
}

const LEADER_MODE_OPTIONS = [
  { key: "points", label: "Points" },
  { key: "goals", label: "Goals" },
  { key: "assists", label: "Assists" },
  { key: "ppg", label: "PPG" },
  { key: "defense", label: "D Scoring" },
  { key: "goalies", label: "Goalies" },
  { key: "stock", label: "Rising" },
  { key: "analytics", label: "Analytics" },
];

function sortProspectsForLeaderMode(prospects, leaderMode) {
  const skaters = prospects.filter((p) => p.position !== "G");
  const defense = skaters.filter((p) => isDefensemanPosition(p.position));
  if (leaderMode === "goalies") {
    return [...prospects]
      .filter((p) => p.position === "G")
      .sort((a, b) => Number(b.wins) - Number(a.wins) || Number(b.savePct) - Number(a.savePct));
  }
  if (leaderMode === "goals") {
    return [...skaters].sort((a, b) => b.goals - a.goals || b.points - a.points);
  }
  if (leaderMode === "assists") {
    return [...skaters].sort((a, b) => b.assists - a.assists || b.points - a.points);
  }
  if (leaderMode === "ppg") {
    return [...skaters]
      .filter((p) => Number(p.gp) > 0)
      .sort((a, b) => (leaderPpg(b) || 0) - (leaderPpg(a) || 0));
  }
  if (leaderMode === "defense") {
    return [...defense].sort((a, b) => b.points - a.points || b.goals - a.goals);
  }
  if (leaderMode === "stock") {
    return [...prospects].sort((a, b) => {
      const da = Number(a.draftStock?.deltaRank ?? a.stock) || 0;
      const db = Number(b.draftStock?.deltaRank ?? b.stock) || 0;
      return db - da;
    });
  }
  if (leaderMode === "analytics") {
    return [...skaters].sort((a, b) => {
      const aa = extractProspectAnalytics(a);
      const ba = extractProspectAnalytics(b);
      if (aa.war != null || ba.war != null) return (ba.war ?? -999) - (aa.war ?? -999);
      if (aa.xgf_pct != null || ba.xgf_pct != null) return (ba.xgf_pct ?? -999) - (aa.xgf_pct ?? -999);
      if (aa.cf_pct != null || ba.cf_pct != null) return (ba.cf_pct ?? -999) - (aa.cf_pct ?? -999);
      return b.points - a.points;
    });
  }
  return [...skaters].sort((a, b) => b.points - a.points);
}

/**
 * League-adjusted scoring. NHLe is points per 82 NHL games (the backend translates
 * each league's scoring environment, OHL factor 0.30). Adj PPG restates it as an
 * OHL-equivalent points per game so a Liiga 0.6 and an OHL 1.4 read on one scale.
 */
function leagueAdjusted(player) {
  if (!player || isGoaliePosition(player.position)) return { nhle: null, adjPpg: null };
  const n = Number(player.nhle);
  if (player.nhle == null || !Number.isFinite(n)) return { nhle: null, adjPpg: null };
  return { nhle: Math.round(n * 10) / 10, adjPpg: Math.round((n / 82 / 0.3) * 100) / 100 };
}

function buildLeaderDisplayRow(player, profilesById) {
  const profile = profilesById?.[player.id];
  const gp = Number(player.gp) || 0;
  const ppg = leaderPpg(player);
  const stockDelta = Number(player.draftStock?.deltaRank ?? player.stock) || 0;
  const analytics = extractProspectAnalytics(player, profile);
  return {
    player,
    profile,
    id: player.id,
    draftRank: player.rank,
    name: fullName(player),
    position: player.position,
    handedness: player.handedness,
    league: player.leagueDisplay || player.league,
    team: player.team,
    gp,
    goals: player.goals,
    assists: player.assists,
    points: player.points,
    ppg,
    nhle: leagueAdjusted(player).nhle,
    adjPpg: leagueAdjusted(player).adjPpg,
    plusMinus: analytics.plus_minus,
    shootingPct: analytics.shooting_pct,
    scoutPct: player.scoutingConfidence ?? player.completion,
    stockDelta,
    stockLabel: player.draftStock?.label || player.stockLabel,
    wins: player.wins,
    savePct: player.savePct,
    gaa: player.gaa,
    shutouts: player.shutouts,
    analytics,
  };
}


function LeaderStatPill({
  metricKey,
  row,
  hero = false,
  active = false,
  sortable = false,
  onClick,
}) {
  const def = LEADER_METRICS[metricKey];
  if (!def) return null;
  const className = [
    "dc-lm-pill",
    hero ? "is-hero" : "",
    active ? "is-sort-active" : "",
    sortable ? "is-sortable" : "",
  ].filter(Boolean).join(" ");
  const content = (
    <>
      <span className="dc-lm-pill__label">{def.label}</span>
      <strong className="dc-lm-pill__value">{formatLeaderMetric(row, metricKey)}</strong>
    </>
  );

  if (sortable && onClick) {
    return (
      <button
        type="button"
        className={className}
        onClick={() => onClick(metricKey)}
        title={`Sort by ${def.label}`}
        aria-pressed={active}
      >
        {content}
      </button>
    );
  }
  return <div className={className}>{content}</div>;
}

function LeadersSortBar({ leaderMode, sortViewMode, activeSortKey, onSort }) {
  const keys = sortBarMetricsForMode(leaderMode, sortViewMode);
  return (
    <div className="dc-lm-sort-bar">
      <span className="dc-lm-sort-bar__label">Sort by</span>
      <div className="dc-lm-sort-bar__pills">
        {keys.map((key) => {
          const def = LEADER_METRICS[key];
          if (!def) return null;
          return (
            <button
              key={key}
              type="button"
              className={`dc-lm-sort-pill${activeSortKey === key ? " is-active" : ""}`}
              onClick={() => onSort(key)}
              aria-pressed={activeSortKey === key}
            >
              {def.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function LeaderModalRow({
  row,
  index,
  leaderMode,
  onSelect,
  heroMetricKey,
  activeSortMetric,
  onMetricSort,
  sortViewMode,
}) {
  const isGoalie = leaderMode === "goalies" || row.position === "G";
  const stock = formatLeaderStockDisplay(row, { emphasize: leaderMode === "stock" });
  const hand = row.handedness ? String(row.handedness)[0] : "—";
  const rowMetrics = isGoalie ? LEADER_ROW_METRICS_GOALIE : LEADER_ROW_METRICS_SKATER;
  const emphasizeGroup = sortViewMode || resolveSortViewMode(leaderMode);

  const renderCluster = (groupKey, metricKeys, label) => {
    if (!metricKeys?.length) return null;
    return (
      <div className={`dc-lm-row__cluster dc-lm-row__cluster--${groupKey}${emphasizeGroup === groupKey ? " is-emphasis-group" : ""}`}>
        <span className="dc-lm-row__cluster-label">{label}</span>
        <div className="dc-lm-row__cluster-pills">
          {metricKeys.map((key) => (
            <LeaderStatPill
              key={key}
              metricKey={key}
              row={row}
              hero={heroMetricKey === key}
              active={activeSortMetric === key}
              sortable={Boolean(onMetricSort)}
              onClick={onMetricSort}
            />
          ))}
        </div>
      </div>
    );
  };

  return (
    <article className={`dc-lm-row dkl-row${isGoalie ? " dc-lm-row--goalie" : ""}${index < 3 ? " is-podium" : ""}`}>
      <div className="dc-lm-row__identity">
        <span className={`dc-lm-row__rank dkl-rank r${index + 1}`}>{index + 1}</span>
        {row.player ? (
          <span className="dkl-face"><DraftClassHeadshot player={row.player} size="sm" board /></span>
        ) : null}
        <div className="dc-lm-row__player">
          <button type="button" className="dc-lm-row__name" onClick={() => onSelect(row)}>
            {row.name}
          </button>
          <span className="dc-lm-row__meta">
            <i className="dkl-pos">{row.position || "—"}</i> {hand} · {row.league || "—"}
            {row.team ? ` · ${row.team}` : ""}
          </span>
        </div>
      </div>

      <div className="dc-lm-row__stats">
        {renderCluster("production", rowMetrics.production, "Production")}
        {!isGoalie ? renderCluster("efficiency", rowMetrics.efficiency, "Efficiency") : null}
        {renderCluster(isGoalie ? "analytics" : "analytics", rowMetrics.analytics, "Analytics")}
      </div>

      <div className={`dc-lm-row__draft${emphasizeGroup === "draft" ? " is-emphasis-group" : ""}`}>
        <LeaderStatPill
          metricKey="draft_rank"
          row={row}
          hero={heroMetricKey === "draft_rank"}
          active={activeSortMetric === "draft_rank"}
          sortable={Boolean(onMetricSort)}
          onClick={onMetricSort}
        />
        <LeaderStatPill
          metricKey="scout_pct"
          row={row}
          hero={heroMetricKey === "scout_pct"}
          active={activeSortMetric === "scout_pct"}
          sortable={Boolean(onMetricSort)}
          onClick={onMetricSort}
        />
        <div className={`dc-lm-row__stock ${stock.cls}${heroMetricKey === "stock_delta" ? " is-hero" : ""}${activeSortMetric === "stock_delta" ? " is-sort-active" : ""}`}>
          {onMetricSort ? (
            <button type="button" className="dc-lm-row__stock-btn" onClick={() => onMetricSort("stock_delta")} title="Sort by Stock">
              <span>Stock</span>
              <strong>{stock.text}</strong>
            </button>
          ) : (
            <>
              <span>Stock</span>
              <strong>{stock.text}</strong>
            </>
          )}
        </div>
      </div>
    </article>
  );
}





const LEADER_GROUP_LABEL = { production: "Production", adjusted: "League-adjusted", efficiency: "Efficiency", analytics: "Analytics" };
const LEADER_DRAFT_KEYS = ["draft_rank", "scout_pct", "stock_delta"];

/** Prospect stats as one sortable table: shared headers, one row per player. */
function LeaderTable({ rows, leaderMode, onSelect, activeSortMetric, sortDir, onMetricSort, heroMetricKey }) {
  const groups = Object.entries(leaderMode === "goalies" ? LEADER_ROW_METRICS_GOALIE : LEADER_ROW_METRICS_SKATER);
  const keys = [...groups.flatMap(([, k]) => k), ...LEADER_DRAFT_KEYS];
  return (
    <div className="dkl-tablewrap">
      <table className="dkl-table">
        <thead>
          <tr className="dkl-groups">
            <th colSpan={2} />
            {groups.map(([g, k]) => <th key={g} colSpan={k.length} className={`is-${g}`}>{LEADER_GROUP_LABEL[g] || g}</th>)}
            <th colSpan={LEADER_DRAFT_KEYS.length} className="is-draft">Draft</th>
          </tr>
          <tr>
            <th className="is-rank">#</th>
            <th className="is-player">Player</th>
            {keys.map((key) => {
              const def = LEADER_METRICS[key];
              if (!def) return null;
              const on = activeSortMetric === key || (!activeSortMetric && heroMetricKey === key);
              return (
                <th key={key} className={`is-num${on ? " is-sorted" : ""}`}>
                  <button type="button" onClick={() => onMetricSort?.(key)} title={`Sort by ${def.label}`}>
                    {def.label}{on && activeSortMetric ? (sortDir === "asc" ? " ▲" : " ▼") : ""}
                  </button>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => {
            const hand = row.handedness ? String(row.handedness)[0] : "";
            const deep = Number(row.draftRank ?? row.draft_rank) > 100 && index < 15;
            return (
              <tr key={row.id} className={index < 3 ? "is-podium" : ""} onClick={() => onSelect(row)}>
                <td className="is-rank">{index + 1}</td>
                <td className="is-player">
                  {row.player ? <span className="dkl-face"><DraftClassHeadshot player={row.player} size="sm" board /></span> : null}
                  <span className="dkl-who">
                    <b>{row.name}</b>
                    <small>{row.position || "—"}{hand ? ` ${hand}` : ""} · {row.league || "—"}{row.team ? ` · ${row.team}` : ""}</small>
                  </span>
                </td>
                {keys.map((key) => {
                  const on = activeSortMetric === key || (!activeSortMetric && heroMetricKey === key);
                  if (key === "stock_delta") {
                    const st = formatLeaderStockDisplay(row, { emphasize: true });
                    return <td key={key} className={`is-num is-stock ${st.cls || ""}${on ? " is-sorted" : ""}`}>{st.text}</td>;
                  }
                  return (
                    <td
                      key={key}
                      className={`is-num${on ? " is-sorted" : ""}${key === "draft_rank" && deep ? " is-deep" : ""}`}
                      title={key === "draft_rank" && deep ? "Producing like a much higher pick. Worth asking why." : undefined}
                    >
                      {formatLeaderMetric(row, key)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function getScoutingMeta(store, id) {
  return store[id] || EMPTY_SCOUTING_META;
}



/** CSS-only fallback avatar — PlayerHeadshot.js → PlayerHeadshot.css (not styles/playerHeadshot.css). */
function DraftClassHeadshot({ player, size = "md", board = false }) {
  const seed = String(player?.id || player?.name || "");
  let h = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const roll = Math.abs(h >>> 0) % 100;
  const rank = Number(player?.rank || player?.scoutRank || 99);
  const bloom = Boolean(player?.isTranscendent) || rank <= 5 || roll < 28;
  const zoom = !bloom && (rank <= 16 || roll < 58);
  const fx = bloom ? "bloom" : zoom ? "zoom" : "crop";
  return (
    <PlayerHeadshot
      player={player}
      size={size}
      variant={board ? "circle" : "card"}
      className={`dc-shared-headshot${board ? " dc-board-headshot" : ""} dc-headshot--${fx}`}
      draftState="eligible"
    />
  );
}

const StatsWorkspaceMemo = React.memo((props) => <StatsWorkspace {...props} />);
const ScoutingOpsMemo = React.memo((props) => <ScoutingOps {...props} />);
const ProspectBoardPanelMemo = React.memo((props) => <ProspectBoardPanel {...props} />);

const DK_TABS = [
  ["board", "Scout board"],
  ["ops", "Scouting ops"],
  ["stats", "Stats"],
  ["future", "Future classes"],
];

function TopHeader({ onBack, dateContext, franchiseState, workspace, setWorkspace, onOpenWjc, ownedPicks = null }) {
  const logoUrl = resolveTeamLogo(franchiseState);
  const initials = resolveTeamToken(franchiseState);
  const record = resolveRecord(franchiseState);
  // Real picks from the pick registry (Scouting HQ payload) win over the trade-asset guess,
  // which could read "0 picks" while the desk showed your pick at #30.
  const realPicks = Array.isArray(ownedPicks) ? ownedPicks : null;
  const ownedPickCount = realPicks ? realPicks.length : resolveOwnedPickCount(franchiseState, dateContext?.draftYear);
  const firstPick = realPicks && realPicks.length ? realPicks[0] : null;
  const hud = franchiseState?.draft_class_hud || {};
  const draftLive = dateContext?.draftLive || isDraftLive(franchiseState);
  const draftValue = resolveHudEventDisplay(franchiseState, hud, { eventKey: "draft", hudRow: hud?.events?.draft, draftLive });
  const lotValue = resolveHudEventDisplay(franchiseState, hud, { eventKey: "draft_lottery", hudRow: hud?.events?.lottery });
  const wjcValue = resolveHudEventDisplay(franchiseState, hud, { eventKey: "wjc_start", hudRow: hud?.events?.wjc });
  const status = hud?.team_status?.label || "Middling";
  const period = hud?.coverage_label || hud?.scouting_coverage || dateContext?.periodLabel || "";
  const clock = (label, value, tone, onClick) => {
    const inner = (
      <>
        <em>{label}</em>
        <b>{value || "—"}</b>
      </>
    );
    return onClick && value && value !== "—" ? (
      <button type="button" className={`dk-clock tone-${tone}`} onClick={onClick} title={`Open ${label}`}>{inner}</button>
    ) : (
      <span className={`dk-clock tone-${tone}`}>{inner}</span>
    );
  };
  return (
    <header className="dk-top">
      <button type="button" className="dk-back" onClick={onBack}>◀ Hub</button>
      <div className="dk-plate" aria-hidden="true"><span>DRAFT</span><b>ROOM</b></div>
      <div className="dk-team">
        <span className="dk-team-logo">
          {logoUrl ? <img src={logoUrl} alt="" /> : <i>{initials}</i>}
        </span>
        <span className="dk-team-text">
          <strong>Class of {dateContext?.draftYear || "—"}</strong>
          <em>
            {ownedPickCount == null ? "Picks loading" : `${ownedPickCount} pick${ownedPickCount === 1 ? "" : "s"}`}
            {firstPick ? ` · first ${firstPick.estimated ? "~" : ""}#${firstPick.overall}` : ""} · {record} · {status}{period ? ` · ${period}` : ""}
          </em>
        </span>
      </div>
      <nav className="dk-tabs" role="tablist" aria-label="Draft workspace">
        {DK_TABS.map(([id, label]) => (
          <button key={id} type="button" role="tab" aria-selected={workspace === id} className={`dk-tab${workspace === id ? " is-on" : ""}`} onClick={() => setWorkspace(id)}>
            {label}
          </button>
        ))}
      </nav>
      <div className="dk-clocks">
        {clock("Draft", draftValue, "yellow")}
        {clock("Lottery", lotValue, "blue")}
        {clock("World Juniors", wjcValue, "red", onOpenWjc)}
      </div>
    </header>
  );
}

const SCOUT_FAQ = [
  ["What is scouting?", "Building a private file on each draft prospect. The fuller his file, the more of his real ratings you see. Everyone else only sees the public board."],
  ["What am I scouting?", "The next draft class: every draft-eligible prospect in North America, Scandinavia, Europe and Russia / CIS. They're on the Scout Board."],
  ["What does the file % mean?", "How much your staff knows about him. 30%: tier words. 72%: an OVR range. 92%: his exact OVR. 100%: the full file (ceiling, character, medical)."],
  ["How do I scout a player?", "Assign him a scout (free, and his file grows every day), send a scout visit (+10% right away), or run film study (+12%, needs a scout or a shortlist star). Shortlisting adds a little every day."],
  ["How long does a file take?", "An average scout reaches 72% in about 2½ months on his own. A scout working his own region is 25% faster. After 14 days with a scout, a file can go all the way to 100%."],
  ["Why is a file stuck at 62%?", "Without a scout, a file stops growing at 62% (78% for a target). Files your staff runs automatically stop at 86%. Assign your own scout to finish the file."],
  ["Which scouts do I have?", "Five: four regional scouts and a goalie scout. Each one has a quality rating (speed and accuracy), a home region and a workload. They're on the staff cards."],
  ["Does the scout I pick matter?", "Yes. A scout in his own region, or the goalie scout on a goalie, builds files 25% faster. \"Assign best scout\" picks the right one for you."],
  ["How many players can my scouts cover?", "Your scouts share a fixed number of assignment slots. The slot counter is up top. Free a slot by recalling a scout from a prospect."],
  ["What is staff auto-scouting?", "When it's on, your staff fills open slots every week with the best prospects near your pick. Their files stop at 86%. Turn it off if you want to pick everyone yourself."],
  ["Where does my budget come from?", "The owner funds scouting out of team revenue: about $2.5M at a typical club, anywhere from $1.2M to $6M."],
  ["What costs money?", "Scout visits, film study and region coverage. Coverage also charges a weekly crew salary while it's live, and every live coverage makes all prices 14% higher. Assigning scouts and shortlisting are free."],
  ["How do I get more budget?", "Grow revenue (winning, crowds, playoff runs), or pass the Board of Governors rule \"Bigger scouting budgets\". The budget refills to full when the new draft class arrives after the draft."],
  ["What happens when I run out?", "Paid actions are blocked and live coverage comes home. Assigned scouts keep working for free, so files still grow."],
  ["What is region coverage?", "A 28-day crew in one region. Everyone there gets +6% on their file right away, then +0.1% a day."],
  ["When is coverage worth it?", "When you want rough reads on a lot of players at once, like a region where you have no files yet. For a handful of players, a scout visit costs less."],
  ["What is my goal?", "Get 72%+ files on the prospects around your projected pick, plus everyone on your shortlist, before the draft in June. The goal ring tracks it."],
  ["Where do I see what scouting did?", "The Results feed lists every visit, assignment, unlocked file and discovery, with dates."],
  ["What is a discovery?", "The public board has some prospects wrong (late bloomers, early flamers). When one of their files reaches 72%, you find out, and your scout reputation goes up."],
  ["What does scout reputation do?", "It tracks how many of those discoveries you've made. Right now it's a score; it doesn't change prices or speed yet."],
  ["Shortlist, Target or DND?", "Shortlist: follows you onto the draft floor and adds a little every day. Target: your draft-day priority, and his file can grow to 78% without a scout. DND: hidden from auto-picks."],
  ["Does scouting change the draft?", "It changes what you know. You see true OVR and ceiling instead of the public guess, and your shortlist and targets go with you to the draft floor. CPU teams scout on their own."],
  ["What is the public board?", "The consensus ranking everyone sees. Reads on the top 45 are fairly clear. Deeper in the class it's foggy, and that's where your own files pay off."],
  ["When should I scout?", "Early season: put scouts on your draft range. Midseason: visits and film on risers. Spring: push your shortlist to 92%+ before June."],
  ["Does scouting stop in summer?", "It slows down in July. After the draft the class turns over, files start fresh and the budget resets."],
];

function opsMoney(n) {
  const v = Number(n) || 0;
  if (Math.abs(v) >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  if (Math.abs(v) >= 1e3) return `$${Math.round(v / 1e3)}K`;
  return `$${Math.round(v)}`;
}

const SXQ_TIERS = [[30, "Tier"], [72, "OVR range"], [92, "Exact OVR"], [100, "Full file"]];

const SXQ_GEM_LINE = 64;

function sxqTagHit(p) {
  const tags = [...(Array.isArray(p?.scoutTags) ? p.scoutTags : []), ...(Array.isArray(p?.profile?.tags) ? p.profile.tags : [])];
  return tags.some((t) => /gem|sleeper/i.test(String(t)));
}

/** Pre-scouting lead score: only things anyone can see (production, age, stock, your own board). */
function sxqGemLead(p) {
  const chips = [];
  let score = 0;
  const pos = String(p?.position || "").toUpperCase();
  const ppg = prospectPpgValue(p);
  if (pos !== "G" && ppg > 0) {
    const adj = isDefensemanPosition(pos) ? ppg * 1.6 : ppg;
    score += adj * 30;
    if (adj >= 0.85) chips.push({ t: `${ppg.toFixed(2)} PPG`, k: "prod" });
  }
  const age = Number(p?.age);
  if (age && age <= 17) { score += 8; chips.push({ t: "Age 17", k: "young" }); } else if (age >= 19) score -= 8;
  const wk = Number(p?.draftStock?.deltaRank) || 0;
  if (wk > 0) { score += Math.min(10, wk); chips.push({ t: `▲${wk}`, k: "up" }); }
  const dv = p?.boardDivergence;
  if (dv && dv.delta < 0) { score += Math.min(15, -dv.delta / 3); chips.push({ t: `Your #${dv.scoutRank}`, k: "board" }); }
  if (sxqTagHit(p)) { score += 20; chips.push({ t: "Scout: sleeper", k: "tag" }); }
  return { score, chips: chips.slice(0, 3) };
}

/** After a 72% file the ceiling range is visible: that is when a late pick can be called a gem. */
function sxqGemVerdict(p, pct) {
  if (pct < 72) return null;
  const est = resolvePotentialEstimate(p);
  const v = Number(est?.value) || 0;
  const dv = p?.boardDivergence;
  if (sxqTagHit(p) || v >= 82) return { key: "gem", label: "Gem", est, v };
  if (v >= 77 || (dv && dv.delta <= -15)) return { key: "maybe", label: "Maybe", est, v };
  return { key: "pass", label: "Pass", est, v };
}

/** Older wire rows were written as field unlocks ("Files unlocked — exact OVR: X").
 *  Read them back as scouting news. */
function wireText(raw) {
  let s = String(raw || "");
  if (!/^Files unlocked/i.test(s)) return s;
  s = s.replace(/^Files unlocked\s*[—-]\s*/i, "");
  return s
    .split(" · ")
    .map((part) => part
      .replace(/^OVR range:\s*/i, "First full evaluations in on ")
      .replace(/^exact OVR:\s*/i, "Second viewings confirm the read on ")
      .replace(/^full file:\s*/i, "Final dossiers delivered for ")
      .replace(/\s\+(\d+)$/, " and $1 more"))
    .join(" · ");
}

function sxqBulkCost(price, n) {
  return n > 0 ? price * (1 + 0.55 * (n - 1)) : 0;
}

function ScoutingOps({ prospects, scoutingStore, activeDeployments, onDeploy, deployBusy, deployNotice, onBulk, bulkBusy, bulkNote, onOpenProspect, franchiseState, desk, onAuto, onObjective }) {
  const cursor = Number(franchiseState?.calendar_cursor || 0);
  const st = franchiseState?.scouting_state || {};
  const d = desk || {};
  const budget = Number(d.budget ?? st.budget ?? 0);
  const used = Number(d.used_budget ?? st.used_budget ?? 0);
  const left = Math.max(0, budget - used);
  const deployments = d.active_deployments || activeDeployments || [];
  const mult = Number(d.price_multiplier) || (1 + 0.14 * deployments.length);
  const weeklySalary = deployments.length * Number(d.deployment_salary_per_week || 48000);
  const costs = d.action_costs || {};
  const visitPrice = Number(costs?.player_focus?.normal) || Math.round(40000 * mult);
  const filmPrice = Number(costs?.film_study?.normal) || Math.round(44400 * mult);
  const scouts = Array.isArray(d.scouts) ? d.scouts : [];
  const slotsUsed = Number(d.assignment_slots_used ?? 0);
  const slotsMax = Number(d.assignment_slot_limit ?? 62);
  const slotsFree = Math.max(0, slotsMax - slotsUsed);
  const slotsFull = slotsFree === 0;
  const autoOn = d.auto_manage !== undefined ? Boolean(d.auto_manage) : Boolean(st.auto_manage);
  const weeksLeft = d.weeks_until_draft;
  const pick = Number(d?.desk?.projected_pick) || 16;
  const ownedPicks = Array.isArray(d?.desk?.owned_picks) ? d.desk.owned_picks : [];
  const log = Array.isArray(d.log) ? [...d.log].reverse() : [];
  const discoveries = Array.isArray(d.discoveries) ? d.discoveries : [];
  const rep = Number(d.scout_reputation ?? 50);

  const rankOf = (p) => p.boardRank || prospectRank(p);
  const fileOf = (p) => prospectDedicatedPct(p) || 0;
  const lo = Math.max(1, pick - 4);
  const hi = pick + 8;
  const shortlist = prospects.filter((p) => getScoutingMeta(scoutingStore, p.id).watchlist);
  const rangeList = useMemo(
    () => prospects.filter((p) => { const r = rankOf(p); return r >= lo && r <= hi; }).sort((a, b) => rankOf(a) - rankOf(b)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prospects, lo, hi]
  );
  const goalSet = useMemo(() => {
    const m = new Map();
    [...rangeList, ...shortlist].forEach((p) => m.set(p.id, p));
    return [...m.values()];
  }, [rangeList, shortlist]);
  const goalDone = goalSet.filter((p) => fileOf(p) >= 72).length;
  const goalNoScout = goalSet.filter((p) => !getScoutingMeta(scoutingStore, p.id).assignedScout && fileOf(p) < 72).map((p) => p.id);

  const regions = useMemo(() => {
    const keys = ["North America", "Scandinavia", "Europe", "Russia / CIS"];
    return keys.map((name) => {
      const list = prospects.filter((p) => regionForCountry(p.country || p.nationality || "") === name);
      const slug = slugifyCoverageId(name);
      const dep = deployments.find((x) => x.kind === "region" && slugifyCoverageId(x.id) === slug);
      const daysLeft = dep ? Math.max(0, 28 - (cursor - Number(dep.since_cursor || cursor))) : null;
      const files = list.map((p) => fileOf(p));
      const avg = files.length ? Math.round(files.reduce((a, b) => a + b, 0) / files.length) : 0;
      const ready = files.filter((f) => f >= 72).length;
      const top = list.filter((p) => rankOf(p) <= 64);
      const unassignedTop = top.filter((p) => !getScoutingMeta(scoutingStore, p.id).assignedScout).slice(0, 5);
      const best = [...list].sort((a, b) => rankOf(a) - rankOf(b)).slice(0, 3);
      const price = Number(d.region_costs?.[slug]) || Math.round((31200 + Math.max(0, list.length - 1) * 1500) * mult);
      const scout = scouts.find((sc) => String(sc.region || "") === name);
      return { name, slug, list, dep, daysLeft, avg, ready, top, unassignedTop, best, price, scout };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prospects, deployments, cursor, scoutingStore, d.region_costs, mult, scouts]);

  const shortIds = shortlist.map((p) => p.id);
  const unassignedShort = shortlist.filter((p) => !getScoutingMeta(scoutingStore, p.id).assignedScout).map((p) => p.id);
  const note = bulkNote || deployNotice;
  const [faqOpen, setFaqOpen] = useState(false);
  const goalieList = prospects.filter((p) => String(p.position).toUpperCase() === "G");

  const scoutCards = scouts.map((sc) => {
    const region = String(sc.region || "");
    const pool = region === "Goaltending" ? goalieList : prospects.filter((p) => regionForCountry(p.country || p.nationality || "") === region);
    const open = pool
      .filter((p) => !getScoutingMeta(scoutingStore, p.id).assignedScout && fileOf(p) < 72)
      .sort((a, b) => rankOf(a) - rankOf(b))
      .slice(0, 5);
    return { sc, open };
  });

  const scoutForProspect = (p) => {
    const a = getScoutingMeta(scoutingStore, p.id).assignedScout;
    if (!a) return null;
    const key = typeof a === "object" ? (a.id ?? a.name) : a;
    return scouts.find((s) => String(s.id) === String(key) || String(s.name) === String(key)) || { name: typeof a === "string" ? a : (a?.name || "Scout") };
  };
  const forecastFor = (p) => {
    const pct = fileOf(p);
    const next = SXQ_TIERS.find(([t]) => pct < t);
    if (!next) return { tone: "done", text: "Full file" };
    const sc = scoutForProspect(p);
    if (!sc) {
      if (pct >= 86) return { tone: "stall", text: `Staff file at ${pct}% · a scout finishes it` };
      if (pct >= 62) return { tone: "stall", text: `Holding at ${pct}% · a scout takes it further` };
      return { tone: "warn", text: `${next[1]} at ${next[0]}% · no scout` };
    }
    const isG = String(p.position).toUpperCase() === "G";
    const home = String(sc.region || "");
    const rate = (isG && home === "Goaltending") || home === regionForCountry(p.country || p.nationality || "") ? 1.25 : 1;
    return { tone: "go", text: `${next[1]} in ~${Math.max(1, Math.ceil((next[0] - pct) / rate))}d` };
  };

  const pubRankOf = (p) => Number(p.publicRank) || rankOf(p);
  const hasScout = (p) => Boolean(getScoutingMeta(scoutingStore, p.id).assignedScout);
  const filmOk = (p) => hasScout(p) || Boolean(getScoutingMeta(scoutingStore, p.id).watchlist);
  const gemPool = prospects.filter((p) => pubRankOf(p) > SXQ_GEM_LINE);
  const gemLeadsAll = gemPool
    .filter((p) => !hasScout(p) && fileOf(p) < 72)
    .map((p) => ({ p, lead: sxqGemLead(p) }))
    .sort((a, b) => b.lead.score - a.lead.score);
  const gemLeads = gemLeadsAll.slice(0, 8);
  const gemChecking = gemPool
    .filter((p) => hasScout(p) && fileOf(p) < 72)
    .sort((a, b) => fileOf(b) - fileOf(a))
    .slice(0, 8);
  const verdictOrder = { gem: 0, maybe: 1, pass: 2 };
  const gemVerdicts = gemPool
    .map((p) => ({ p, v: sxqGemVerdict(p, fileOf(p)) }))
    .filter((x) => x.v)
    .sort((a, b) => (verdictOrder[a.v.key] - verdictOrder[b.v.key]) || (b.v.v - a.v.v))
    .slice(0, 8);
  const gemsFound = gemVerdicts.filter((x) => x.v.key === "gem");
  const gemsToStar = gemsFound.filter((x) => !getScoutingMeta(scoutingStore, x.p.id).watchlist).map((x) => x.p.id);
  const leadIds = gemLeads.map((x) => x.p.id);
  const checkIds = gemChecking.map((p) => p.id);

  const [bulkGroup, setBulkGroup] = useState("range");
  const [bulkAction, setBulkAction] = useState("assign");
  const topN = (n) => prospects.filter((p) => rankOf(p) <= n).sort((a, b) => rankOf(a) - rankOf(b));
  const bulkGroups = [
    { key: "range", label: "Draft range", sub: `#${lo}–#${hi}`, list: rangeList },
    { key: "short", label: "Shortlist", sub: "★ starred", list: shortlist },
    { key: "r1", label: "Round 1", sub: "top 32", list: topN(32) },
    { key: "r2", label: "Rounds 1–2", sub: "top 64", list: topN(64) },
    { key: "blind", label: "No scout yet", sub: "top 100", list: topN(100).filter((p) => !hasScout(p) && fileOf(p) < 100) },
    { key: "gems", label: "Gem leads", sub: "rounds 3–7", list: gemLeadsAll.slice(0, 20).map((x) => x.p) },
    ...regions.map((r) => ({ key: `reg-${r.slug}`, label: r.name, sub: "top 64", list: r.top })),
  ];
  const bulkActions = [
    { key: "assign", label: "Assign scouts", sub: "free · ~1%/day", price: 0 },
    { key: "scout", label: "Scout visit", sub: "+10% each", price: visitPrice },
    { key: "film", label: "Film study", sub: "+12% · scouted or ★ only", price: filmPrice },
    { key: "shortlist", label: "Star them", sub: "add to shortlist", price: 0 },
  ];
  const grp = bulkGroups.find((g) => g.key === bulkGroup) || bulkGroups[0];
  const act = bulkActions.find((a) => a.key === bulkAction) || bulkActions[0];
  const bulkTargets = (() => {
    const base = grp.list.filter((p) => fileOf(p) < 100);
    if (act.key === "assign") return base.filter((p) => !hasScout(p)).slice(0, slotsFree);
    if (act.key === "shortlist") return grp.list.filter((p) => !getScoutingMeta(scoutingStore, p.id).watchlist);
    if (act.key === "film") return base.filter(filmOk).slice(0, 40);
    return base.slice(0, 40);
  })();
  const bulkCost = act.key === "film" ? filmPrice * bulkTargets.length : act.price ? sxqBulkCost(act.price, bulkTargets.length) : 0;
  const trips = Array.isArray(d.trips) ? d.trips : [];
  const [tripOpt, setTripOpt] = useState({});
  const tripView = (t) => {
    const opts = Array.isArray(t.options) ? t.options : [];
    const chosen = opts.find((o) => String(o.id) === String(tripOpt[t.id])) || opts[0] || null;
    return { opts, chosen, cost: Number(opts.length ? chosen?.cost : t.cost) || 0, files: Number(opts.length ? chosen?.files : t.files) || 0 };
  };
  const sleeperTrip = trips.find((t) => t.id === "sleeper_hunt");
  const sleeperView = sleeperTrip ? tripView(sleeperTrip) : null;
  const bulkBlocked = bulkBusy || !bulkTargets.length || bulkCost > left;
  const runBulkConsole = () => onBulk(act.key, bulkTargets.map((p) => p.id));

  const wall = (() => {
    const m = new Map();
    rangeList.slice(0, 13).forEach((p) => m.set(p.id, { p, starred: false }));
    shortlist.forEach((p) => { const cur = m.get(p.id); if (cur) cur.starred = true; else m.set(p.id, { p, starred: true }); });
    return [...m.values()].sort((a, b) => rankOf(a.p) - rankOf(b.p));
  })();
  const maxLoad = Math.max(1, ...scouts.map((s) => Number(s.workload) || 0));
  const goalPct = goalSet.length ? Math.round((goalDone / goalSet.length) * 100) : 0;
  const budgetPct = budget ? Math.min(100, (left / budget) * 100) : 0;
  const [bulkOpen, setBulkOpen] = useState(false);

  // ---- Hero: where things stand, and the next three things worth doing.
  const slowFiles = goalSet.filter((p) => hasScout(p) && fileOf(p) < 50).sort((a, b) => rankOf(a) - rankOf(b));
  const slowIds = slowFiles.slice(0, 12).map((p) => p.id);
  const slowCost = sxqBulkCost(visitPrice, slowIds.length);
  const busiest = [...scouts].sort((a, b) => (Number(b.workload) || 0) - (Number(a.workload) || 0));
  const avgLoad = scouts.length ? scouts.reduce((a, sc) => a + (Number(sc.workload) || 0), 0) / scouts.length : 0;
  const assignN = Math.min(20, slotsFree, goalNoScout.length);
  const nextMoves = [];
  if (goalNoScout.length) {
    nextMoves.push({
      key: "assign", tone: "red",
      title: `${goalNoScout.length} key file${goalNoScout.length === 1 ? " has" : "s have"} no scout`,
      sub: slotsFull
        ? `All ${slotsMax} scout slots are in use.${autoOn ? " Turn auto-scout off to pick who they follow." : " Free a slot first."}`
        : "These are the players around your pick. Assigning a scout is free.",
      label: slotsFull ? "Slots full" : `Assign ${assignN} · free`,
      disabled: bulkBusy || slotsFull || !assignN,
      run: () => onBulk("assign", goalNoScout.slice(0, assignN)),
    });
  }
  if (gemsToStar.length) {
    nextMoves.push({
      key: "gems", tone: "gold",
      title: `Scouts flag ${gemsToStar.length} late prospect${gemsToStar.length === 1 ? "" : "s"} as possibly underrated`,
      sub: "Their files read higher than the public boards. That's a hunch, not a promise: star the ones you believe in.",
      label: `★ Star ${gemsToStar.length}`,
      disabled: bulkBusy,
      run: () => onBulk("shortlist", gemsToStar),
    });
  }
  if (slowIds.length && (weeksLeft == null || Number(weeksLeft) <= 14)) {
    nextMoves.push({
      key: "slow", tone: "blue",
      title: `${slowFiles.length} file${slowFiles.length === 1 ? " is" : "s are"} under 50% with the draft ${weeksLeft != null ? `${Math.round(weeksLeft)} weeks` : "coming"} out`,
      sub: "A scout visit adds +10% right now. Worth it on the players you might actually pick.",
      label: `Visit ${slowIds.length} · ${opsMoney(slowCost)}`,
      disabled: bulkBusy || slowCost > left,
      run: () => onBulk("scout", slowIds),
    });
  }
  if (!shortlist.length) {
    nextMoves.push({
      key: "short", tone: "plain",
      title: "Your shortlist is empty",
      sub: "Star a few prospects on the Scout Board. Starred players gain a little file every day and come with you to the draft.",
      label: null,
    });
  }
  if (busiest.length > 1 && avgLoad > 0 && (Number(busiest[0].workload) || 0) >= avgLoad * 2 && (Number(busiest[0].workload) || 0) >= 12) {
    const light = busiest[busiest.length - 1];
    nextMoves.push({
      key: "load", tone: "plain",
      title: `${busiest[0].name} is carrying ${Math.round(Number(busiest[0].workload) || 0)} files`,
      sub: `A busy scout reads slowly. ${light?.name || "Another scout"} has ${Math.round(Number(light?.workload) || 0)} — even it out on the Scout bench below.`,
      label: null,
    });
  }
  const heroState = goalSet.length && goalPct >= 90
    ? { tone: "good", line: "Your board is ready for the draft.", sub: "Every priority file has a full evaluation. Spend what's left on late-round long shots." }
    : goalNoScout.length
      ? { tone: "bad", line: `${goalNoScout.length} priority file${goalNoScout.length === 1 ? " needs" : "s need"} coverage`, sub: `Players around your pick (#${lo}–#${hi}) and your shortlist.` }
      : { tone: "ok", line: `Scouts are on every priority file. ${goalDone} of ${goalSet.length} are ready.`, sub: "Keep simming, or send scouts to the slow ones." };

  return (
    <div className="dks sxq">
      <section className={`sxq-hero is-${heroState.tone}`} aria-label="Scouting headquarters">
        <div className="sxq-hero__main">
          <div className="sxq-mission__ring" style={{ "--p": goalPct }}>
            <b>{goalDone}</b><small>of {goalSet.length} ready</small>
          </div>
          <div className="sxq-hero__txt">
            <em>
              Scouting director's briefing · {ownedPicks.length ? `picks ${ownedPicks.slice(0, 4).map((x) => `${x.estimated ? "~" : ""}#${x.overall}`).join(", ")}${ownedPicks.length > 4 ? ` +${ownedPicks.length - 4}` : ""}` : `pick #${pick}`}
              {weeksLeft != null ? ` · draft in ${Math.round(weeksLeft) < 1 ? `${Math.max(0, Math.round(Number(weeksLeft) * 7))} days` : `${Math.round(weeksLeft)} wks`}` : ""}
            </em>
            <h2>{heroState.line}</h2>
            <p>{heroState.sub}</p>
          </div>
        </div>
        <div className="sxq-hero__moves">
          <h3>{nextMoves.length ? "Do this next" : "Nothing urgent"}</h3>
          {nextMoves.length ? nextMoves.slice(0, 3).map((m, i) => (
            <article key={m.key} className={`sxq-move is-${m.tone}`}>
              <b className="sxq-move__n">{i + 1}</b>
              <div className="sxq-move__txt"><strong>{m.title}</strong><span>{m.sub}</span></div>
              {m.label ? <button type="button" className="dkb-dock-btn is-go" disabled={m.disabled} onClick={m.run}>{m.label}</button> : null}
            </article>
          )) : (
            <article className="sxq-move is-good">
              <b className="sxq-move__n">✓</b>
              <div className="sxq-move__txt"><strong>You're on track</strong><span>Sim ahead and let the scouts work. Come back when the wire turns something up.</span></div>
            </article>
          )}
        </div>
      </section>

      <section className="sxq-score" aria-label="Scouting status">
        <div className="sxq-score__cell is-clock">
          <em>Draft in</em>
          {weeksLeft != null && Number(weeksLeft) < 1 ? (
            <strong>{Math.max(0, Math.round(Number(weeksLeft) * 7))}<small>{Math.round(Number(weeksLeft) * 7) === 1 ? "day" : "days"}</small></strong>
          ) : (
            <strong>{weeksLeft != null ? Math.round(weeksLeft) : "—"}<small>wks</small></strong>
          )}
          <span>{d.period_label || "Scouting season"}</span>
        </div>
        <div className="sxq-score__cell is-cash">
          <em>Budget left</em>
          <strong>{opsMoney(left)}<small>/ {opsMoney(budget)}</small></strong>
          <i className="sxq-fuel"><s style={{ width: `${budgetPct}%` }} /></i>
          <span>{weeklySalary ? `Crews cost ${opsMoney(weeklySalary)}/wk · prices +${Math.round((mult - 1) * 100)}%` : "Refills after the draft"}</span>
        </div>
        <div className="sxq-score__cell is-staff">
          <em>Scout slots</em>
          <strong className={slotsFull ? "is-full" : ""}>{slotsUsed}<small>/ {slotsMax}{slotsFull ? " · full" : ""}</small></strong>
          <label className={`sxq-toggle${autoOn ? " is-on" : ""}`} title={autoOn ? "Staff fill open slots weekly. Their files stop at 86%." : "You choose every assignment."}>
            <input type="checkbox" checked={autoOn} onChange={(e) => onAuto?.({ action: "toggle", enabled: e.target.checked })} />
            <i aria-hidden="true" /><span>Auto-scout {autoOn ? "on" : "off"}</span>
          </label>
        </div>
        <div className="sxq-score__cell is-rep">
          <em>Reputation</em>
          <strong>{Math.round(rep)}</strong>
          <span>{discoveries.length} discover{discoveries.length === 1 ? "y" : "ies"}</span>
        </div>
        <button type="button" className={`sxq-score__help${faqOpen ? " is-on" : ""}`} onClick={() => setFaqOpen((v) => !v)}>
          <b>?</b><span>How scouting works</span>
        </button>
      </section>

      {faqOpen ? (
        <section className="sxq-drawer">
          <ol className="sxq-steps">
            <li><b>1</b><strong>Pick who to watch</strong><p>Star prospects for your shortlist, or mark a target. Both add a little to their file every day.</p></li>
            <li><b>2</b><strong>Assign a scout</strong><p>Free. His file grows about 1% a day, 25% faster if the scout works that region. Without a scout, files stop at 62%.</p></li>
            <li><b>3</b><strong>Speed it up</strong><p>Scout visit +10% · Film study +12% · Region coverage gives +6% to the whole region, then +0.1% a day.</p></li>
            <li><b>4</b><strong>Read the file</strong><p>30% shows the tier · 72% the OVR range · 92% the exact OVR · 100% the full file.</p></li>
          </ol>
          <dl className="dks-faq__list">
            {SCOUT_FAQ.map(([q, a], i) => (
              <div key={q}><dt><i>{i + 1}</i>{q}</dt><dd>{a}</dd></div>
            ))}
          </dl>
        </section>
      ) : null}

      {note ? <p className="sxq-note" aria-live="polite">{note}</p> : null}
      {slotsFull ? (
        <p className="sxq-note is-warn">
          All {slotsMax} scout slots are in use, so new assignments will be refused.{autoOn ? " Auto-scout fills every open slot each week. Turn it off if you want to pick who your scouts follow." : ""}
        </p>
      ) : null}

      <button type="button" className={`sxq-bulk-toggle${bulkOpen ? " is-open" : ""}`} onClick={() => setBulkOpen((v) => !v)} aria-expanded={bulkOpen}>
        <b>{bulkOpen ? "▾" : "▸"}</b>
        <strong>Bulk scouting &amp; trips</strong>
        <span>Assign, visit or film whole groups at once — draft range, rounds, regions</span>
      </button>
      {bulkOpen ? <section className="sxq-bulk" aria-label="Bulk scout">
        <h3 className="sxq-bulk__title"><span>Bulk</span>scout</h3>
        <div className="sxq-bulk__step">
          <em><b>1</b> Who</em>
          <div className="sxq-seg">
            {bulkGroups.map((g) => (
              <button key={g.key} type="button" className={g.key === grp.key ? "is-on" : ""} onClick={() => setBulkGroup(g.key)}>
                <strong>{g.label}</strong><small>{g.sub} · {g.list.length}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="sxq-bulk__step">
          <em><b>2</b> What</em>
          <div className="sxq-seg is-acts">
            {bulkActions.map((a) => (
              <button key={a.key} type="button" className={`is-${a.key}${a.key === act.key ? " is-on" : ""}`} onClick={() => setBulkAction(a.key)}>
                <strong>{a.label}</strong><small>{a.price ? `${opsMoney(a.price)} · ${a.sub}` : a.sub}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="sxq-bulk__go">
          <em><b>3</b> Go</em>
          <p>
            <strong>{bulkTargets.length}</strong> prospect{bulkTargets.length === 1 ? "" : "s"}
            <small>
              {!bulkTargets.length
                ? (act.key === "assign" ? (slotsFull ? `scout slots full (${slotsUsed}/${slotsMax})` : "all already have a scout") : act.key === "shortlist" ? "all already starred" : act.key === "film" ? "film needs a scout or ★ first" : "nothing left to scout")
                : act.price ? `~${opsMoney(bulkCost)}${bulkCost > left ? " · over budget" : ""}${act.key !== "assign" && act.key !== "shortlist" && grp.list.length > 40 ? " · max 40" : ""}` : "free"}
            </small>
          </p>
          <button type="button" className="dkb-dock-btn is-go sxq-big" disabled={bulkBlocked} onClick={runBulkConsole}>{act.label} →</button>
        </div>
        {trips.length ? (
          <div className="sxq-trips">
            <em>Or send a scouting trip <small>small gains across many files, up to each trip's cap</small></em>
            <div className="sxq-trips__row">
              {trips.map((t) => {
                const v = tripView(t);
                return (
                  <article key={t.id} className={`sxq-trip is-${t.id}`}>
                    <strong>{t.label}</strong>
                    <p>{t.blurb}</p>
                    {v.opts.length ? (
                      <select value={v.chosen?.id ?? ""} onChange={(e) => setTripOpt((o) => ({ ...o, [t.id]: e.target.value }))}>
                        {v.opts.map((o) => <option key={o.id} value={o.id}>{o.label} ({o.files})</option>)}
                      </select>
                    ) : null}
                    <small>{v.files} files · up to {Math.round(Number(t.file_cap) || 0)}%</small>
                    <button type="button" disabled={bulkBusy || !v.files || v.cost > left} onClick={() => onBulk("trip", [t.id, v.chosen?.id])}>Go · {opsMoney(v.cost)}</button>
                  </article>
                );
              })}
            </div>
          </div>
        ) : null}
      </section> : null}

      <section className="sxq-wall">
        <header className="sxq-wall__head">
          <div className="sxq-mission">
            <div className="sxq-mission__ring" style={{ "--p": goalPct }}>
              <b>{goalDone}</b><small>of {goalSet.length}</small>
            </div>
            <div className="sxq-mission__txt">
              <em>Mission · before the draft</em>
              <h2>Your draft range</h2>
              <p>Get every file around pick <b>#{pick}</b> (#{lo}–#{hi}) and your shortlist to <b>72%</b>, the point where you can see the OVR range.</p>
            </div>
          </div>
          <div className="sxq-wall__cta">
            <button type="button" className="dkb-dock-btn is-go sxq-big" disabled={bulkBusy || !goalNoScout.length || slotsFull} onClick={() => onBulk("assign", goalNoScout.slice(0, Math.min(20, slotsFree)))}>
              {!goalNoScout.length ? "Every file has a scout ✓" : slotsFull ? "Scout slots full: free one up first" : `Assign scouts to ${Math.min(20, slotsFree, goalNoScout.length)} open files · free`}
            </button>
            <div className="sxq-ladder" aria-label="What each file level unlocks">
              {SXQ_TIERS.map(([t, label]) => <span key={t} className={`is-t${t}`}><b>{t}%</b>{label}</span>)}
            </div>
          </div>
        </header>

        <ul className="sxq-cards">
          {wall.length ? wall.map(({ p, starred }) => {
            const pct = fileOf(p);
            const rank = rankOf(p);
            const sc = scoutForProspect(p);
            const fc = forecastFor(p);
            const state = pct >= 72 ? "read" : sc ? "onfile" : "open";
            const fog = Math.max(0, Math.min(1, (72 - pct) / 72));
            return (
              <li key={p.id} className={`sxq-card is-${state}${rank === pick ? " is-pick" : ""}`} style={{ "--fog": fog.toFixed(2) }}>
                {rank === pick ? <span className="sxq-card__ribbon">Your pick</span> : null}
                <button type="button" className="sxq-card__face" onClick={() => onOpenProspect(p)} title="Open the full dossier">
                  <span className="sxq-card__rank">#{rank}</span>
                  {starred ? <span className="sxq-card__star" title="On your shortlist">★</span> : null}
                  <span className="sxq-card__photo"><DraftClassHeadshot player={p} size="md" /></span>
                  <span className="sxq-card__stamp">{sc ? "Scouting" : state === "read" ? "Read · no scout" : pct >= 30 ? "Seen · no scout" : "No scout"}</span>
                  <strong><small>{p.firstName}</small>{p.lastName}</strong>
                  <em>{p.position} · {p.league || "—"}</em>
                </button>
                <div className="sxq-meter" aria-label={`File ${pct}%`}>
                  <i><s style={{ width: `${pct}%` }} /><u style={{ left: "30%" }} /><u className="is-key" style={{ left: "72%" }} /><u style={{ left: "92%" }} /></i>
                  <b>{pct}%</b>
                </div>
                <p className={`sxq-card__fc is-${fc.tone}`}>{fc.text}</p>
                <div className="sxq-card__acts">
                  {!sc && pct < 100 ? (
                    <button type="button" className="is-assign" disabled={bulkBusy || slotsFull} title={slotsFull ? `All ${slotsMax} scout slots are in use` : "Put a scout on this file (free)"} onClick={() => onBulk("assign", [p.id])}>Assign</button>
                  ) : (
                    <span className="sxq-card__who" title={sc ? `${sc.name} is on this file` : ""}>{sc ? String(sc.name || "Scout").split(" ").slice(-1)[0] : "Done"}</span>
                  )}
                  <button type="button" className="is-visit" disabled={bulkBusy || pct >= 100 || visitPrice > left} onClick={() => onBulk("scout", [p.id])}>Visit {opsMoney(visitPrice)}</button>
                </div>
              </li>
            );
          }) : <li className="sxq-empty">The board is still loading.</li>}
        </ul>

        <footer className="sxq-wall__foot">
          <span><b>★ Shortlist</b> {shortlist.length} starred · they follow you to the draft floor. Star more on the Scout Board.</span>
          <div className="dko-actions">
            <button type="button" className="dkb-dock-btn is-blue" disabled={bulkBusy || !unassignedShort.length} onClick={() => onBulk("assign", unassignedShort)}>Assign shortlist ({unassignedShort.length})</button>
            <button type="button" className="dkb-dock-btn" disabled={bulkBusy || !shortIds.length} onClick={() => onBulk("scout", shortIds.slice(0, 40))}>
              Visit shortlist · {opsMoney(visitPrice * Math.max(1, 1 + 0.55 * (shortIds.length - 1)))}
            </button>
          </div>
        </footer>
      </section>

      <section className="sxq-gems">
        <header className="sxq-gems__head">
          <div>
            <em>Rounds 3–7 · past public #{SXQ_GEM_LINE}</em>
            <h2>◆ Late-round long shots</h2>
            <p>The public boards thin out after the first two rounds. These are the late prospects your scouts think deserve a second look. Some will be real finds and some won't. Your scouts are guessing too.</p>
          </div>
          <div className="sxq-gems__count"><b>{gemsFound.length}</b><small>flagged by scouts</small></div>
        </header>

        <div className="sxq-hunt">
          <article className="sxq-stage is-lead">
            <header><b>1</b><div><strong>Worth a look</strong><small>Nobody on him yet, but something stands out: production, age, a rising stock, or your own board</small></div></header>
            <ul>
              {gemLeads.length ? gemLeads.map(({ p, lead }) => (
                <li key={p.id} className="sxq-gem">
                  <button type="button" onClick={() => onOpenProspect(p)}>
                    <b>#{pubRankOf(p)}</b>
                    <span>{p.firstName} {p.lastName}<em>{p.position} · {p.league || "—"}</em></span>
                    <i>{lead.chips.length ? lead.chips.map((c) => <u key={c.t} className={`is-${c.k}`}>{c.t}</u>) : <u className="is-none">no signal</u>}</i>
                  </button>
                </li>
              )) : <li className="sxq-empty">No open leads. Every late prospect worth a look has a scout.</li>}
            </ul>
            <div className="sxq-stage__acts">
              <button type="button" className="dkb-dock-btn is-go" disabled={bulkBusy || !leadIds.length || slotsFull} onClick={() => onBulk("assign", leadIds.slice(0, slotsFree))}>{slotsFull ? "Slots full" : `Assign ${Math.min(leadIds.length, slotsFree)} · free`}</button>
              <button type="button" className="dkb-dock-btn" disabled={bulkBusy || !leadIds.length} onClick={() => onBulk("shortlist", leadIds)}>★ Star {leadIds.length}</button>
              {sleeperView ? (
                <button type="button" className="dkb-dock-btn is-blue" title={sleeperTrip.blurb} disabled={bulkBusy || !sleeperView.files || sleeperView.cost > left} onClick={() => onBulk("trip", ["sleeper_hunt"])}>
                  Sleeper hunt · {sleeperView.files} files · {opsMoney(sleeperView.cost)}
                </button>
              ) : null}
            </div>
          </article>

          <span className="sxq-hunt__arrow" aria-hidden="true">➜</span>

          <article className="sxq-stage is-check">
            <header><b>2</b><div><strong>Being watched</strong><small>A scout is on him. Visits and film bring a report back sooner.</small></div></header>
            <ul>
              {gemChecking.length ? gemChecking.map((p) => {
                const pct = fileOf(p);
                return (
                  <li key={p.id} className="sxq-gem">
                    <button type="button" onClick={() => onOpenProspect(p)}>
                      <b>#{pubRankOf(p)}</b>
                      <span>{p.firstName} {p.lastName}<em>{forecastFor(p).text}</em></span>
                      <i className="sxq-gem__pct"><s style={{ width: `${(pct / 72) * 100}%` }} /><small>{pct}%</small></i>
                    </button>
                  </li>
                );
              }) : <li className="sxq-empty">Nobody yet. Assign scouts to your leads.</li>}
            </ul>
            <div className="sxq-stage__acts">
              <button type="button" className="dkb-dock-btn is-blue" disabled={bulkBusy || !checkIds.length || sxqBulkCost(visitPrice, checkIds.length) > left} onClick={() => onBulk("scout", checkIds)}>Visit {checkIds.length} · {opsMoney(sxqBulkCost(visitPrice, checkIds.length))}</button>
              <button type="button" className="dkb-dock-btn" disabled={bulkBusy || !checkIds.length || filmPrice * checkIds.length > left} onClick={() => onBulk("film", checkIds)}>Film {checkIds.length} · {opsMoney(filmPrice * checkIds.length)}</button>
            </div>
          </article>

          <span className="sxq-hunt__arrow" aria-hidden="true">➜</span>

          <article className="sxq-stage is-verdict">
            <header><b>3</b><div><strong>Scout's call</strong><small>The scout has seen enough to give an opinion. It can still be wrong.</small></div></header>
            <ul>
              {gemVerdicts.length ? gemVerdicts.map(({ p, v }) => (
                <li key={p.id} className={`sxq-gem is-${v.key}`}>
                  <button type="button" onClick={() => onOpenProspect(p)}>
                    <b>#{pubRankOf(p)}</b>
                    <span>{p.firstName} {p.lastName}<em>{v.key === "gem" ? "Scout believes he goes higher than the public has him" : v.key === "maybe" ? "Something there, more viewings needed" : "Doesn't stand out"}</em></span>
                    <i><u className={`sxq-verdict is-${v.key}`}>{v.key === "gem" ? "Push him up" : v.key === "maybe" ? "Worth a flyer" : "Pass"}</u></i>
                  </button>
                </li>
              )) : <li className="sxq-empty">No verdicts yet. Late files land here at 72%.</li>}
            </ul>
            <div className="sxq-stage__acts">
              <button type="button" className="dkb-dock-btn is-go" disabled={bulkBusy || !gemsToStar.length} onClick={() => onBulk("shortlist", gemsToStar)}>★ Star {gemsToStar.length} flagged</button>
            </div>
          </article>
        </div>
      </section>

      <div className="sxq-lower">
        <section className="sxq-block sxq-block--map">
          <header className="sxq-block__head"><h3>Regions</h3><span>A coverage crew sweeps a region for 28 days · +6% to every file there</span></header>
          <div className="sxq-regions">
            {regions.map((r) => (
              <article key={r.slug} className={`sxq-region${r.dep ? " is-live" : ""}`}>
                <div className="sxq-radar" style={{ "--p": r.avg }}>
                  <i aria-hidden="true" />
                  <b>{r.avg}%</b><small>avg file</small>
                </div>
                <div className="sxq-region__body">
                  <header>
                    <strong>{r.name}</strong>
                    <span className={`sxq-lamp${r.dep ? " is-on" : ""}`}>{r.dep ? `Crew live · ${r.daysLeft}d` : "No crew"}</span>
                  </header>
                  <p className="sxq-region__facts"><b>{r.list.length}</b> prospects · <b>{r.top.length}</b> in top 64 · <b>{r.ready}</b> read</p>
                  <p className="sxq-region__scout">{r.scout ? <>Region scout: <b>{r.scout.name}</b></> : <>No region scout</>}</p>
                  <ul className="sxq-region__best">
                    {r.best.map((p) => (
                      <li key={p.id}><button type="button" onClick={() => onOpenProspect(p)}><b>#{rankOf(p)}</b> {p.lastName} <em>{fileOf(p)}%</em></button></li>
                    ))}
                  </ul>
                  <div className="sxq-region__acts">
                    <button type="button" className="dkb-dock-btn is-go" disabled={deployBusy || !r.list.length || r.price > left} onClick={() => onDeploy({ kind: "region", id: r.slug, label: r.name })}>
                      {r.dep ? "Re-sweep" : "Send crew"} · {opsMoney(r.price)}
                    </button>
                    <button type="button" className="dkb-dock-btn is-blue" disabled={bulkBusy || !r.unassignedTop.length} onClick={() => onBulk("assign", r.unassignedTop.map((p) => p.id))}>
                      Assign top {r.unassignedTop.length || 0}
                    </button>
                    <button type="button" className="dkb-dock-btn" disabled={bulkBusy || !r.top.length} onClick={() => onBulk("scout", r.top.slice(0, 6).map((p) => p.id))}>
                      Visit top {Math.min(6, r.top.length)}
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="sxq-block sxq-block--bench">
          <header className="sxq-block__head"><h3>Scout bench</h3><span>Give a scout an objective and he picks his own files in his region</span></header>
          <ul className="sxq-bench">
            {scoutCards.length ? scoutCards.map(({ sc, open }) => {
              const load = Number(sc.workload) || 0;
              const heavy = load >= Math.max(20, maxLoad * 0.8);
              const tr = sc.track_record || null;
              const per = sc.personality || null;
              const catalog = Array.isArray(d.objective_catalog) ? d.objective_catalog : [];
              const working = (sc.objective?.working || []).map((id) => prospects.find((p) => String(p.id) === String(id))).filter(Boolean);
              return (
                <li key={sc.id} className={`sxq-scout${heavy ? " is-heavy" : ""}${sc.objective ? " has-objective" : ""}`}>
                  <span className="sxq-scout__badge">{String(sc.name || sc.title || "?").split(" ").map((x) => x[0]).join("").slice(0, 2)}</span>
                  <div className="sxq-scout__id">
                    <strong>{sc.name || sc.title}</strong>
                    <small>{sc.region}{per ? <> · <span className="sxq-scout__per" title={per.blurb}>{per.label}</span></> : ` · ${sc.scout_tier || "Scout"}`}</small>
                  </div>
                  {tr ? (
                    <div className="sxq-scout__record" title={`Best find: ${tr.best_find}\nBiggest miss: ${tr.biggest_miss}`}>
                      <b>{tr.hit_rate}%</b><small>hit rate · {tr.years} yrs · {tr.calls} calls</small>
                    </div>
                  ) : null}
                  {catalog.length && onObjective ? (
                    <label className="sxq-scout__obj">
                      <span>Objective</span>
                      <select value={sc.objective?.key || "none"} onChange={(e) => onObjective(sc.id, e.target.value)}>
                        <option value="none">None (your list)</option>
                        {catalog.map((o) => <option key={o.key} value={o.key} title={o.blurb}>{o.label}</option>)}
                      </select>
                    </label>
                  ) : null}
                  {sc.objective ? (
                    <p className="sxq-scout__working">
                      {working.length ? <>On: {working.map((p, i) => <button key={p.id} type="button" onClick={() => onOpenProspect?.(p)}>{p.lastName}{i < working.length - 1 ? "," : ""}</button>)}</> : "Nothing left in his region for this objective."}
                      {sc.season?.reports ? <em> · {sc.season.reports} report{sc.season.reports === 1 ? "" : "s"} filed</em> : null}
                    </p>
                  ) : null}
                  <span className="sxq-scout__q" title="Scout quality"><b>{sc.quality || "—"}</b><small>skill</small></span>
                  <div className="sxq-scout__load">
                    <i><s style={{ width: `${(load / maxLoad) * 100}%` }} /></i>
                    <small>{load} files · ~{sc.speed_days_to_72 || "—"}d to 72%</small>
                  </div>
                  <button type="button" className="dkb-dock-btn" disabled={bulkBusy || !open.length} onClick={() => onBulk("assign", open.map((p) => p.id))} title={open.length ? `Give him his region's top ${open.length} unscouted files` : "No open files in his region"}>
                    {open.length ? `+${open.length}` : "—"}
                  </button>
                </li>
              );
            }) : <li className="sxq-empty">Loading your staff…</li>}
          </ul>
          <button type="button" className="dkb-dock-btn is-blue sxq-fill" onClick={() => onAuto?.({ action: "fill" })}>Fill every open slot now</button>

          <div className="sxq-menu" aria-label="Price list">
            <em>Price list</em>
            <ul>
              <li><span>Assign / shortlist</span><i /><b>Free</b><small>grows daily</small></li>
              <li><span>Scout visit</span><i /><b>{opsMoney(visitPrice)}</b><small>+10% file</small></li>
              <li><span>Film study</span><i /><b>{opsMoney(filmPrice)}</b><small>+12% file</small></li>
              <li><span>Coverage crew</span><i /><b>{opsMoney(48000)}/wk</b><small>per region</small></li>
            </ul>
          </div>
        </section>

        {Array.isArray(d.objective_reports) && d.objective_reports.length ? (
          <section className="sxq-block sxq-block--reports">
            <header className="sxq-block__head"><h3>Objective reports</h3><span>What your scouts found on their own</span></header>
            <ul className="sxq-reports">
              {d.objective_reports.slice(0, 10).map((r) => {
                const p = prospects.find((x) => String(x.id) === String(r.prospect_id));
                const tone = /better/i.test(r.verdict) ? "up" : /beware/i.test(r.verdict) ? "down" : "flat";
                return (
                  <li key={`${r.prospect_id}-${r.date}`} className={`tone-${tone}`}>
                    <button type="button" onClick={() => p && onOpenProspect?.(p)} disabled={!p}>
                      <b>{r.name}</b><small>#{r.rank} {r.position} · {r.league}</small>
                    </button>
                    <span>{r.verdict}</span>
                    <em>{r.scout}{r.date ? ` · ${String(r.date).slice(5)}` : ""}</em>
                  </li>
                );
              })}
            </ul>
          </section>
        ) : null}

        <section className="sxq-block sxq-block--wire">
          <header className="sxq-block__head"><h3>Scout wire</h3><span>What your scouting has turned up</span></header>
          <ul className="sxq-wire">
            {log.length ? log.slice(0, 14).map((row, i) => (
              <li key={`${row.cursor}-${i}`} className={`is-${row.kind}`}>
                <time>{String(row.date || "").slice(5) || "—"}</time>
                <span>{wireText(row.text)}</span>
                {row.cost ? <b>−{opsMoney(row.cost)}</b> : null}
              </li>
            )) : (
              <li className="sxq-empty">
                {Array.isArray(d.log) ? "Nothing yet. Assign a scout or send a visit, then sim a few days." : "The results feed appears after the game server restarts with the new build."}
              </li>
            )}
          </ul>
        </section>
      </div>
    </div>
  );
}

function DraftBoardNavRail({ activeBoardView, setActiveBoardView }) {
  return (
    <nav className="dc-board-nav" aria-label="Draft board navigation">
      <div className="dc-board-nav__stack">
        {BOARD_NAV_ITEMS.map((item) => {
          const active = activeBoardView === item.key;
          return (
            <button
              key={item.key}
              type="button"
              className={`dc-board-nav__item${active ? " is-active" : ""}`}
              onClick={() => setActiveBoardView(item.key)}
              title={item.title}
              aria-label={item.title}
              aria-pressed={active}
            >
              <span className={`dc-board-nav__icon dc-board-nav__icon--${item.icon}`} aria-hidden="true">
                {item.icon === "rank" ? <><i /><i /><i /></> : null}
                {item.icon === "fwd" ? <><i /><i /><i /></> : null}
                {item.icon === "dmen" ? <i className="dc-board-nav__shield" /> : null}
                {item.icon === "goalie" ? <i className="dc-board-nav__mask" /> : null}
              </span>
              <span className="dc-board-nav__label">{item.label}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}

function parseIsoDate(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  const base = s.slice(0, 10);
  const d = new Date(base);
  return Number.isNaN(d.getTime()) ? null : d;
}

function formatDaysUntil(rawDays) {
  const n = Number(rawDays);
  if (!Number.isFinite(n)) return "—";
  if (n < 0) return "PASSED";
  if (n === 0) return "TODAY";
  return `${Math.floor(n)} DAY${Math.floor(n) === 1 ? "" : "S"}`;
}

function inferEventDaysFallback(franchiseState, eventKey) {
  const nowRaw =
    franchiseState?.scouting_as_of_iso ||
    franchiseState?.franchise_today_iso ||
    franchiseState?.nhl_today?.iso ||
    franchiseState?.current_date ||
    "";
  const now = parseIsoDate(nowRaw);
  const markers = Array.isArray(franchiseState?.season_anchor_events) ? franchiseState.season_anchor_events : [];
  const row = markers.find((m) => String(m?.key || "") === eventKey);
  const event = parseIsoDate(row?.date);
  if (!now || !event) return "—";
  if (eventKey === "draft" && isDraftLive(franchiseState)) return "LIVE";
  const delta = Math.floor((event.getTime() - now.getTime()) / 86400000);
  return formatDaysUntil(delta);
}

function statusIconForKey(key) {
  const k = String(key || "").toLowerCase();
  if (k.includes("cup")) return "◆";
  if (k.includes("playoff") || k.includes("contender")) return "◉";
  if (k.includes("tanking") || k.includes("tank")) return "✕";
  if (k.includes("rebuild")) return "△";
  return "◎";
}

function CommandStatStrip({ franchiseState, onOpenWjc }) {
  const hud = franchiseState?.draft_class_hud || {};
  const teamStatus = hud?.team_status || {
    key: "unknown",
    label: "Backend status unavailable",
    reason: "draft_class_hud.team_status missing from backend payload.",
  };
  const events = hud?.events || {};
  const wjcEvent = events?.wjc || {};
  const wjcValue = resolveHudEventDisplay(franchiseState, hud, {
    eventKey: "wjc_start",
    hudRow: wjcEvent,
  });
  const wjcClickable = typeof onOpenWjc === "function" && wjcValue && wjcValue !== "—";
  const lotValue = resolveHudEventDisplay(franchiseState, hud, {
    eventKey: "draft_lottery",
    hudRow: events?.lottery,
  });

  // The draft countdown lives in the header; this strip carries the other dates.
  const items = [
    { key: "status", icon: statusIconForKey(teamStatus?.key), label: "Team status", value: teamStatus?.label || "Middling", clickable: false },
    { key: "lottery", icon: "◌", label: "Draft lottery", value: lotValue || "—", clickable: false },
    { key: "wjc", icon: "◎", label: "World Juniors", value: wjcValue || "—", clickable: wjcClickable },
  ];

  return (
    <section className="dc-stat-strip dc-hud-strip" aria-label="Draft class HUD status">
      {items.map((item) => {
        const inner = (
          <>
            <span className="dc-hud-strip__icon" aria-hidden="true">{item.icon}</span>
            <div className="dc-hud-strip__text">
              <small>{item.label}</small>
              <strong>{item.value}</strong>
            </div>
          </>
        );
        if (item.clickable) {
          return (
            <button
              key={item.key}
              type="button"
              className="dc-hud-strip__item dc-hud-strip__item--clickable"
              title="Open World Juniors"
              onClick={onOpenWjc}
            >
              {inner}
            </button>
          );
        }
        return (
          <article key={item.key} className="dc-hud-strip__item" title={item.key === "status" ? (teamStatus?.reason || "") : ""}>
            {inner}
          </article>
        );
      })}
    </section>
  );
}





function wrNumClassForRank(rank) {
  const n = Number(rank);
  if (n <= 5) return "wr-num-gold";
  if (n <= 32) return "wr-num-cyan";
  return "wr-num-slate";
}

function wrNumClassForTier(tierKey) {
  if (tierKey === "generational" || tierKey === "elite") return "wr-num-gold";
  if (tierKey === "high" || tierKey === "strong") return "wr-num-cyan";
  return "wr-num-slate";
}


/** Current ability estimate for the board column. Ceiling fog does not blank present skill. */
function resolveCurrentEstimate(player, profile, ceilingHidden, dedicatedFile) {
  if (player?.isTranscendent || player?.cantMiss) {
    return { text: "99", detail: "Can't miss", exact: true };
  }
  const exact = Number(profile?.scoutedOverall ?? profile?.currentOvrEstimate ?? player?.ovrHint);
  const revealed = false;
  if (revealed && (!ceilingHidden || dedicatedFile) && Number.isFinite(exact) && exact > 0) {
    return { text: String(Math.round(exact)), detail: "Scouted OVR", exact: true };
  }
  const low = Number(profile?.overallRangeLow ?? player?.ovrRange?.low);
  const high = Number(profile?.overallRangeHigh ?? player?.ovrRange?.high);
  if (Number.isFinite(low) && Number.isFinite(high) && low > 0 && high >= low) {
    const dash = "\u2013";
    return { text: `${Math.round(low)}${dash}${Math.round(high)}`, detail: ceilingHidden ? "Present ability" : "Range", exact: false };
  }
  if (Number.isFinite(exact) && exact > 0 && !ceilingHidden) {
    return { text: `~${Math.round(exact)}`, detail: "Estimate", exact: false };
  }
  return { text: "\u2014", detail: "Not revealed", exact: false };
}

function useCountUp(target, active) {
  const [value, setValue] = useState(active ? 90 : target);
  useEffect(() => {
    if (!active) {
      setValue(target);
      return undefined;
    }
    let current = 90;
    setValue(90);
    const timer = window.setInterval(() => {
      current += 1;
      setValue(current);
      if (current >= target) window.clearInterval(timer);
    }, 80);
    return () => window.clearInterval(timer);
  }, [active, target]);
  return value;
}

const SCOUT_READ_TOOLS = {
  skater: [["skating", "SKT"], ["shooting", "SHT"], ["passing", "PAS"], ["hockeyIQ", "IQ"], ["defense", "DEF"], ["physical", "PHY"]],
  goalie: [["reflexes", "RFX"], ["positioning", "POS"], ["glove", "GLV"], ["blocker", "BLK"], ["reboundControl", "REB"], ["athleticism", "ATH"]],
};

function toolLetter(v) {
  if (v >= 85) return "A+";
  if (v >= 78) return "A";
  if (v >= 70) return "B";
  if (v >= 62) return "C";
  return "D";
}

/** Middle of the board row: what a scout would tell you at a glance. Tool grades
 *  stay fogged until your own file is 40%+, so the board never leaks unscouted ratings. */
function scoutTraitWord(v, hi, mid, lo) {
  if (v == null || !Number.isFinite(v) || v <= 0) return "";
  return v >= 78 ? hi : v >= 60 ? mid : lo;
}

/**
 * Scout read: plain text, no chip boxes, and nothing the row already shows (stats line,
 * projection / tags / confidence chips, rank window). Frame, tool grades once your file is
 * deep enough, then the read only your file adds: player type, character, floor, sleeper /
 * bust flags and why his stock moved.
 */
function ScoutReadCell({ player, you, star }) {
  const pos = player.position || "";
  const goalie = isGoaliePosition(pos);
  const tools = SCOUT_READ_TOOLS[goalie ? "goalie" : "skater"];
  const youPct = Number(you) || 0;
  const known = star || youPct >= 40;
  const sharp = star || youPct >= 72;
  const vals = tools.map(([k]) => Number(player?.[k]));
  const best = known ? Math.max(...vals.filter((v) => Number.isFinite(v))) : null;
  const hand = String(player.handedness || "").trim();
  const frame = [
    player.height ? String(player.height) : "",
    player.weight ? `${player.weight} lb` : "",
    hand && hand !== "—" ? `${goalie ? "Catches" : "Shoots"} ${hand.charAt(0).toUpperCase()}` : "",
    player.nhlEta ? `NHL ETA ${player.nhlEta}` : "",
  ].filter(Boolean);
  const notes = [];
  if (player.playerType && !star) notes.push(String(player.playerType));
  if (known) {
    const num = (v) => (v == null || v === "" ? null : Number(v));
    const motor = goalie
      ? scoutTraitWord(num(player.compete), "battles for every puck", "", "effort runs hot and cold")
      : scoutTraitWord(num(player.compete), "relentless motor", "", "motor questions");
    const coach = scoutTraitWord(num(player.coachability), "very coachable", "", "hard to coach");
    const poise = goalie
      ? scoutTraitWord(num(player.poise ?? player.consistency), "resets well after goals", "", "rattled by bad goals")
      : scoutTraitWord(num(player.poise ?? player.consistency), "calm under pressure", "", "runs hot and cold");
    const ch = [motor, coach, poise].filter(Boolean);
    if (ch.length) notes.push(ch.join(", "));
  }
  if (known && Number(player.floorScore) > 0) {
    // floor_score is on the OVR scale (a 0-1 value is scaled up).
    const raw = Number(player.floorScore);
    const f = raw <= 1.5 ? raw * 100 : raw;
    notes.push(
      goalie
        ? (f >= 72 ? "Safe bet to be an NHL backup or better" : f >= 64 ? "Projects as a pro goalie" : "Long development road in net")
        : (f >= 72 ? "High floor — likely NHLer" : f >= 64 ? "Projectable floor" : "Low floor — long road")
    );
  }
  if (player.isGem && !star) notes.push("Sleeper: your staff has him higher than the market");
  if (player.isBustRisk && !star) notes.push("Bust watch");
  const why = String(player.stockReason || "").trim();
  if (why) notes.push(why);
  if (player.potentialTrendLabel && (player.potentialTrend === "rising" || player.potentialTrend === "falling")) notes.push(String(player.potentialTrendLabel));
  return (
    <span className="dkb-intel">
      {frame.length ? <span className="dkb-intel__frame">{frame.join(" · ")}</span> : null}
      {known ? (
        <span className="dkb-tools" title={sharp ? "Tool grades from your file" : "Rough grades — a fuller file sharpens them"}>
          {tools.map(([k, label], i) => {
            const v = vals[i];
            const ok = Number.isFinite(v);
            const w = ok ? Math.max(8, Math.min(100, ((v - 35) / 60) * 100)) : 0;
            return (
              <span key={k} className={`dkb-tool${ok && v === best ? " is-best" : ""}`} title={ok ? `${label} ${sharp ? Math.round(v) : toolLetter(v)}` : `${label} unknown`}>
                <em>{label}</em>
                <i className="dkb-tool__bar"><s style={{ width: `${w}%` }} /></i>
                <b>{ok ? toolLetter(v) : "–"}</b>
              </span>
            );
          })}
        </span>
      ) : (
        <span className="dkb-intel__locked">Tool grades unlock at a 40% file · yours is {youPct}%</span>
      )}
      {notes.length ? <span className="dkb-intel__notes">{notes.slice(0, 3).join(" · ")}</span> : null}
    </span>
  );
}

function ProspectBoardRow({ player, index, selected, onSelect, onOpen, onPrefetch, meta, showConsensus, checked = false, onToggleCheck, onToggleWatch }) {
  const star = Boolean(player?.isTranscendent);
  const nowCount = useCountUp(99, star);
  const ceilCount = useCountUp(99, star);
  const rank = player.boardRank || prospectRank(player, index);
  const countryCode = normalizeCountryCode(player);
  const pub = prospectPublicPct(player);
  const you = prospectDedicatedPct(player);
  const ceilingHidden = Boolean(player?.ceilingHidden);
  const profile = player?.profile || null;
  const ovr = resolveCurrentEstimate(player, profile, ceilingHidden, Boolean(profile?.dedicatedScoutFile));
  const pot = resolvePotentialEstimate(player);
  const league = player.leagueDisplay || player.league || "—";
  const pos = player.position || "—";
  const nationFull = player.country || player.nationality || countryCode || "";
  const rowFlagUrl = flagApiUrl(countryCode || nationFull, 32);
  const stock = player.draftStock || {};
  const delta = Number(stock.deltaRank) || 0;
  const tier = player.pyramidTier;
  const reasonLabel = humanizeScoutReason(Array.isArray(player.draftRankReasonCodes) ? player.draftRankReasonCodes[0] : null);
  const divergence = player.boardDivergence;
  const potKey = pot.tier?.key || "fog";
  const rankTone = rank <= 5 ? "gold" : rank <= 16 ? "purple" : rank <= 32 ? "blue" : rank <= 64 ? "green" : "slate";
  const wasRank = Number(player?.draftStock?.previousRank || player?.previousRank || player?.rank_prev || 0);
  const posGroup = isGoaliePosition(pos) ? "g" : isDefensemanPosition(pos) ? "d" : "f";
  const watch = Boolean(meta?.watchlist);
  const statLine = (() => {
    const gp = Number(player?.gp ?? player?.gamesPlayed ?? 0);
    if (!gp) return "";
    if (isGoaliePosition(pos)) return `${gp} GP${player?.savePct ? ` · ${player.savePct} SV%` : ""}`;
    const adj = leagueAdjusted(player);
    return `${player?.goals ?? 0}G ${player?.assists ?? 0}A ${player?.points ?? 0}P · ${gp} GP${adj.nhle != null ? ` · NHLe ${adj.nhle.toFixed(0)}` : ""}`;
  })();
  const projection = String(player.scoutProjection || "").replace(/ Projection$/i, "");

  return (
    <div
      role="button"
      tabIndex={0}
      className={`dkb-row rank-${rankTone}${selected ? " is-open" : ""}${checked ? " is-checked" : ""}${meta?.doNotDraft ? " is-dnd" : ""}${star ? " is-transcendent" : ""}`}
      onClick={onSelect}
      onDoubleClick={() => (onOpen || onSelect)?.()}
      onKeyDown={(e) => { if (e.key === "Enter") (onOpen || onSelect)?.(); else if (e.key === " ") { e.preventDefault(); onSelect?.(); } }}
      onMouseEnter={() => onPrefetch?.(player)}
      style={tier ? { "--tier-color": tier.color } : undefined}
    >
      {star ? <span className="dkb-cantmiss">Can&apos;t Miss</span> : null}
      {star ? <span className="dkb-shimmer" aria-hidden="true" /> : null}
      {star ? <span className="dkb-sparks" aria-hidden="true"><i /><i /><i /><i /></span> : null}
      <span className="dkb-check" onClick={(e) => { e.stopPropagation(); onToggleCheck?.(); }} role="checkbox" aria-checked={checked} title="Select for bulk actions">
        <i>{checked ? "✓" : ""}</i>
      </span>
      <span className="dkb-rank" title={star ? "Franchise talent" : `Board rank ${rank}`}>
        {star ? <b className="dkb-crown" aria-label="Franchise talent">★</b> : <b>{rank}</b>}
        {star ? <em className="dkb-lock">Franchise talent</em> : delta ? <em className={delta > 0 ? "is-up" : "is-down"}>{delta > 0 ? "▲" : "▼"}{Math.abs(delta)}</em> : wasRank && wasRank !== rank ? <em>was {wasRank}</em> : null}
      </span>
      <span className="dkb-face">
        <DraftClassHeadshot player={player} size="md" board />
        {rowFlagUrl ? <img className="dkb-flag" src={rowFlagUrl} alt={nationFull || ""} loading="lazy" onError={(e) => { e.currentTarget.style.display = "none"; }} /> : null}
      </span>
      <span className="dkb-main">
        <span className="dkb-name">
          {player.firstName} {player.lastName}
          {watch ? <i className="dkb-star" title="Shortlisted">★</i> : null}
          {meta?.assignedScout ? <i className="dkb-scoutpin" title="Scout assigned">SCOUT</i> : null}
          {meta?.target ? <i className="dkb-target" title="Draft-day target">TARGET</i> : null}
        </span>
        <span className="dkb-sub">
          <span>{player.teamDisplay || player.team || league}</span>
          <span>{player.age || "—"} yrs</span>
          {statLine ? <span className="dkb-stat">{statLine}</span> : null}
        </span>
        {star ? null : (() => {
          // Two observations at most; the rest live in the dossier.
          const chips = [
            divergence ? { k: "div", cls: "is-div", t: `You #${divergence.scoutRank} · Pub #${divergence.publicRank}` } : null,
            player.characterConcerns ? { k: "char", cls: "is-bad", t: "Character" } : null,
            player.overager ? { k: "over", cls: "is-warn", t: "Overager" } : null,
            projection ? { k: "proj", cls: "is-proj", t: projection } : null,
            Array.isArray(player.scoutTags) && player.scoutTags[0] ? { k: "tag", cls: "", t: player.scoutTags[0] } : null,
            reasonLabel ? { k: "why", cls: "", t: reasonLabel } : null,
          ].filter(Boolean).slice(0, 2);
          return chips.length ? (
            <span className="dkb-chips">
              {chips.map((c) => <i key={c.k} className={`dkb-chip ${c.cls}`.trim()}>{c.t}</i>)}
            </span>
          ) : null;
        })()}
      </span>
      <ScoutReadCell player={player} you={you} star={star} />
      <span className={`dkb-pos pos-${posGroup}`}>{pos}</span>
      <span className="dkb-league" title={league}><LeagueBadge league={league} /></span>
      <span className="dkb-now" title={ovr.detail || "Present ability"}>
        <em>NOW</em>
        <b>{star ? nowCount : ovr.text}</b>
      </span>
      <span className={`dkb-ceil tier-${potKey}`} title={`${pot.tier ? `${pot.tier.label} · ` : ""}${pot.detail}`}>
        <em>CEILING</em>
        <b>{star ? ceilCount : pot.text}</b>
        {player.potentialTrend === "rising" || player.potentialTrend === "falling" ? (
          <i className={`dkb-trend is-${player.potentialTrend}`}>{player.potentialTrend === "rising" ? "▲" : "▼"}</i>
        ) : null}
      </span>
      <span className="dkb-window">{projectionForRank(rank)}</span>
      <span className="dkb-file" title={`Public file ${pub ?? "—"}% · your file ${you ?? 0}%`}>
        <i className="dkb-file-bar">
          <s className="is-pub" style={{ width: `${pub || 0}%` }} />
          <s className="is-you" style={{ width: `${you || 0}%` }} />
        </i>
        <span><b>{you ?? 0}%</b> you · {pub ?? "—"}% pub</span>
      </span>
      <span className={`dkb-stock${delta > 0 ? " is-up" : delta < 0 ? " is-down" : ""}`} title="Weekly stock">
        {delta > 0 ? `+${delta}` : delta < 0 ? `${delta}` : "—"}
      </span>
      {showConsensus ? <span className="dkb-pub">#{player.publicRank || player.rank}</span> : null}
      <button
        type="button"
        className={`dkb-watch${watch ? " is-on" : ""}`}
        title={watch ? "Remove from shortlist" : "Add to shortlist"}
        onClick={(e) => { e.stopPropagation(); onToggleWatch?.(); }}
      >
        {watch ? "★" : "☆"}
      </button>
    </div>
  );
}

function CoverageDeployPanel({ prospects, activeDeployments, onDeploy, busy, notice }) {
  const [open, setOpen] = useState(false);
  const activeKeys = new Set(
    (activeDeployments || []).map((d) => `${d.kind}:${slugifyCoverageId(d.id)}`)
  );

  return (
    <div className="dc-coverage-deploy">
      <button
        type="button"
        className={`dc-coverage-deploy__toggle${open ? " is-open" : ""}`}
        onClick={() => setOpen((v) => !v)}
        title="Deploy regional scouting coverage — passive daily file growth plus an instant sweep"
      >
        Deploy coverage {activeDeployments?.length ? `(${activeDeployments.length})` : ""}
      </button>
      {notice ? <span className="dc-coverage-deploy__notice">{notice}</span> : null}
      {open ? (
        <div className="dc-coverage-deploy__menu">
          <p className="dc-coverage-deploy__hint">
            Sweep a region now (+6% each) and keep scouts on passive coverage. Max 4 active deployments.
            Assign scouts to your shortlist for passive daily growth — full file after 14 days assigned.
          </p>
          {COVERAGE_DEPLOY_TARGETS.map((target) => {
            const count = countDeployTargets(prospects, target);
            const active = activeKeys.has(`${target.kind}:${slugifyCoverageId(target.id)}`);
            const sweepTotal = count * 6;
            return (
              <button
                key={`${target.kind}-${target.id}`}
                type="button"
                className={`dc-coverage-deploy__opt${active ? " is-active" : ""}`}
                disabled={busy || count <= 0}
                onClick={() => onDeploy(target)}
                title={`Deploy coverage — ${count} prospect${count === 1 ? "" : "s"} · +6% each (${sweepTotal}% total)`}
              >
                <strong>{target.label}</strong>
                <span>
                  {count} on board · +6% ea ({sweepTotal}% total){active ? " · active" : ""}
                </span>
              </button>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}

const BOARD_LIST_FILTERS = [
  ["all", "Everyone"],
  ["shortlist", "Shortlist"],
  ["assigned", "Scout on file"],
  ["unscouted", "No file yet"],
  ["risers", "Risers"],
];

function BulkDock({ count, busy, note, onAction, onClear, onCompare = null }) {
  if (!count && !note) return null;
  return (
    <div className={`dkb-dock${count ? " is-live" : ""}`} role="region" aria-label="Bulk scouting actions">
      <span className="dkb-dock-count"><b>{count}</b> selected</span>
      <button type="button" className="dkb-dock-btn" disabled={busy || !count} onClick={() => onAction("shortlist")}>☆ Shortlist all</button>
      <button type="button" className="dkb-dock-btn" disabled={busy || !count} onClick={() => onAction("unshortlist")}>Remove from shortlist</button>
      <button type="button" className="dkb-dock-btn is-blue" disabled={busy || !count} onClick={() => onAction("assign")}>Assign best scouts</button>
      {onCompare ? <button type="button" className="dkb-dock-btn is-blue" onClick={onCompare}>Compare {count}</button> : null}
      <button type="button" className="dkb-dock-btn is-go" disabled={busy || !count} onClick={() => onAction("scout")}>{busy ? "Scouting…" : `Scout trip ×${count}`}</button>
      <span className="dkb-dock-note" aria-live="polite">{note}</span>
      {count ? <button type="button" className="dkb-dock-x" onClick={onClear} aria-label="Clear selection">×</button> : null}
    </div>
  );
}

const EVIDENCE_SOURCES = [
  ["In person", "Live viewings: skating, battles, compete"],
  ["Tape", "Film: sense, playmaking, shot, positioning"],
  ["Interview", "Interviews & dinners: coachability, habits, maturity"],
  ["Testing", "Workouts & combine testing"],
];

function EvidenceList({ evidence, compact = false }) {
  const rows = Array.isArray(evidence) ? evidence : [];
  if (!rows.length) {
    return <p className="dkd-ev-empty">No first-hand evidence yet. Live viewings, film study and interviews each turn up different things.</p>;
  }
  return (
    <div className={`dkd-ev${compact ? " is-compact" : ""}`}>
      {EVIDENCE_SOURCES.map(([src, hint]) => {
        const items = rows.filter((e) => e.source === src);
        if (!items.length) return null;
        return (
          <div key={src} className="dkd-ev-group">
            <span className="dkd-ev-src" title={hint}>{src}</span>
            <ul>
              {items.map((e) => (
                <li key={`${e.source}-${e.trait}`} className={`grade-${String(e.grade || "").toLowerCase().replace(/\s+/g, "-")}`}>
                  <em>{e.trait}</em>
                  <b>{e.grade}</b>
                  {!compact && e.scout ? <small>{e.scout}{e.date ? ` · ${e.date}` : ""}</small> : null}
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </div>
  );
}

function dossierFacts(player) {
  const profile = player?.profile || null;
  const ovr = resolveCurrentEstimate(player, profile, Boolean(player?.ceilingHidden), Boolean(profile?.dedicatedScoutFile));
  const pot = resolvePotentialEstimate(player);
  const adj = leagueAdjusted(player);
  const gp = Number(player?.gp ?? 0);
  const goalie = isGoaliePosition(player?.position);
  return {
    now: ovr.text,
    ceiling: pot.text,
    ceilingTier: pot.tier?.label || "",
    league: player?.leagueDisplay || player?.league || "—",
    team: player?.teamDisplay || player?.team || "",
    line: !gp ? "No games yet" : goalie
      ? `${gp} GP · ${player?.savePct || "—"} SV% · ${player?.gaa || "—"} GAA`
      : `${player?.goals ?? 0}G ${player?.assists ?? 0}A ${player?.points ?? 0}P in ${gp}`,
    ppg: !goalie && gp ? (Number(player?.ppg) || (Number(player?.points) || 0) / gp) : null,
    nhle: adj.nhle,
    adjPpg: adj.adjPpg,
    you: prospectDedicatedPct(player) || 0,
    pub: prospectPublicPct(player),
    rank: player?.boardRank || player?.rank,
    window: projectionForRank(player?.boardRank || player?.rank || 999),
    projection: String(player?.scoutProjection || "").replace(/ Projection$/i, ""),
    risk: player?.translationRisk || "",
    stockWhy: player?.draftStock?.reason || player?.stockReason || "",
  };
}

function ProspectDossierPanel({ player, meta, onOpen, onToggleWatch, onCompareToggle, inCompare, compareCount, pinned = false, onClose }) {
  if (!player) {
    return (
      <aside className="dkd-panel is-empty">
        <strong>Pick a prospect</strong>
        <span>Click any row to read his file here. Double-click opens the full dossier.</span>
      </aside>
    );
  }
  const f = dossierFacts(player);
  const watch = Boolean(meta?.watchlist);
  return (
    <aside className={`dkd-panel${pinned ? " is-pinned" : ""}`} aria-label={`Dossier: ${player.firstName} ${player.lastName}`}>
      {onClose ? <button type="button" className="dkd-x" onClick={onClose} aria-label="Close dossier">×</button> : null}
      <header className="dkd-head">
        <DraftClassHeadshot player={player} size="md" board />
        <div>
          <span className="dkd-rank">#{f.rank} · {f.window}</span>
          <h3>{player.firstName} {player.lastName}</h3>
          <small>{player.position} · {player.age || "—"} yrs · {f.team ? `${f.team}, ` : ""}{f.league}</small>
        </div>
      </header>
      <div className="dkd-grades">
        <div><em>Now</em><b>{f.now}</b></div>
        <div><em>Ceiling</em><b>{f.ceiling}</b>{f.ceilingTier ? <small>{f.ceilingTier}</small> : null}</div>
        <div><em>Your file</em><b>{f.you}%</b><small>public {f.pub ?? "—"}%</small></div>
      </div>
      <section className="dkd-sec">
        <h4>This season</h4>
        <p className="dkd-line">{f.line}</p>
        {f.nhle != null ? (
          <div className="dkd-adj">
            <span title="Points per 82 NHL games, from his league's scoring environment"><em>NHLe</em><b>{f.nhle.toFixed(0)}</b></span>
            <span title="Raw points per game"><em>Raw PPG</em><b>{f.ppg != null ? f.ppg.toFixed(2) : "—"}</b></span>
            <span title="OHL-equivalent points per game"><em>Adj PPG</em><b>{f.adjPpg.toFixed(2)}</b></span>
          </div>
        ) : null}
        {f.risk && f.risk !== "Low" ? <p className="dkd-note">Translation risk: {f.risk.toLowerCase()}</p> : null}
        {f.stockWhy ? <p className="dkd-note">{f.stockWhy}</p> : null}
      </section>
      <section className="dkd-sec">
        <h4>Evidence on file</h4>
        <EvidenceList evidence={meta?.evidence} />
      </section>
      {f.projection ? <p className="dkd-proj">Projects as: <b>{f.projection}</b></p> : null}
      <footer className="dkd-actions">
        <button type="button" className="dkd-btn is-go" onClick={() => onOpen?.(player)}>Open full file</button>
        <button type="button" className={`dkd-btn${watch ? " is-on" : ""}`} onClick={() => onToggleWatch?.(player.id)}>{watch ? "★ Shortlisted" : "☆ Shortlist"}</button>
        <button type="button" className={`dkd-btn${inCompare ? " is-on" : ""}`} disabled={!inCompare && compareCount >= 3} onClick={() => onCompareToggle?.(player.id)}>
          {inCompare ? "In compare" : compareCount >= 3 ? "Compare full" : "Add to compare"}
        </button>
      </footer>
    </aside>
  );
}

function ProspectCompareModal({ players, scoutingStore, onClose, onOpen, onRemove }) {
  const list = (players || []).filter(Boolean);
  if (list.length < 2) return null;
  const facts = list.map((p) => ({ p, f: dossierFacts(p), meta: getScoutingMeta(scoutingStore, p.id) }));
  const best = (vals, dir = "max") => {
    const nums = vals.map((v) => (v == null || Number.isNaN(Number(v)) ? null : Number(v)));
    const live = nums.filter((v) => v != null);
    if (live.length < 2) return -1;
    const target = dir === "max" ? Math.max(...live) : Math.min(...live);
    return nums.filter((v) => v === target).length === 1 ? nums.indexOf(target) : -1;
  };
  const num = (t) => { const n = parseFloat(String(t ?? "").replace(/[^\d.]/g, "")); return Number.isFinite(n) ? n : null; };
  const rows = [
    ["Board rank", facts.map((x) => `#${x.f.rank}`), best(facts.map((x) => x.f.rank), "min")],
    ["Position · age", facts.map((x) => `${x.p.position} · ${x.p.age || "—"}`), -1],
    ["League", facts.map((x) => x.f.league), -1],
    ["Now", facts.map((x) => x.f.now), best(facts.map((x) => num(x.f.now)))],
    ["Ceiling", facts.map((x) => x.f.ceiling), best(facts.map((x) => num(x.f.ceiling)))],
    ["Season", facts.map((x) => x.f.line), -1],
    ["Raw PPG", facts.map((x) => (x.f.ppg != null ? x.f.ppg.toFixed(2) : "—")), best(facts.map((x) => x.f.ppg))],
    ["NHLe", facts.map((x) => (x.f.nhle != null ? x.f.nhle.toFixed(0) : "—")), best(facts.map((x) => x.f.nhle))],
    ["Adj PPG", facts.map((x) => (x.f.adjPpg != null ? x.f.adjPpg.toFixed(2) : "—")), best(facts.map((x) => x.f.adjPpg))],
    ["Your file", facts.map((x) => `${x.f.you}%`), best(facts.map((x) => x.f.you))],
    ["Translation risk", facts.map((x) => x.f.risk || "—"), -1],
  ];
  const traits = [...new Set(facts.flatMap((x) => (x.meta.evidence || []).map((e) => e.trait)))];
  const GRADE_ORDER = { Elite: 5, Plus: 4, Average: 3, "Below average": 2, Weak: 1 };
  return (
    <div className="dkc-overlay" role="dialog" aria-modal="true" aria-label="Compare prospects" onClick={onClose}>
      <div className="dkc-modal" onClick={(e) => e.stopPropagation()}>
        <header className="dkc-head">
          <h3>Side by side</h3>
          <ModalCloseButton onClick={onClose} />
        </header>
        <div className="dkc-table" style={{ "--cols": list.length }}>
          <div className="dkc-row is-players">
            <span />
            {facts.map(({ p }) => (
              <div key={p.id} className="dkc-player">
                <DraftClassHeadshot player={p} size="md" board />
                <b>{p.firstName} {p.lastName}</b>
                <span className="dkc-player-btns">
                  <button type="button" onClick={() => onOpen?.(p)}>File</button>
                  <button type="button" onClick={() => onRemove?.(p.id)}>Remove</button>
                </span>
              </div>
            ))}
          </div>
          {rows.map(([label, vals, win]) => (
            <div key={label} className="dkc-row">
              <span className="dkc-label">{label}</span>
              {vals.map((v, i) => <span key={i} className={i === win ? "is-best" : ""}>{v}</span>)}
            </div>
          ))}
          {traits.length ? <div className="dkc-row is-band"><span className="dkc-label">Evidence</span>{facts.map((x) => <span key={x.p.id} />)}</div> : null}
          {traits.map((t) => {
            const vals = facts.map((x) => (x.meta.evidence || []).filter((e) => e.trait === t).slice(-1)[0] || null);
            const win = best(vals.map((e) => (e ? GRADE_ORDER[e.grade] || 0 : null)));
            return (
              <div key={t} className="dkc-row">
                <span className="dkc-label">{t}</span>
                {vals.map((e, i) => <span key={i} className={i === win ? "is-best" : ""}>{e ? `${e.grade}` : "Not seen"}{e ? <small> · {e.source}</small> : null}</span>)}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function ProspectBoardPanel({
  prospects,
  selectedProspectId,
  onOpenProspect,
  onPrefetchProspect,
  scoutingStore,
  activeBoardView,
  setActiveBoardView,
  boardSource,
  setBoardSource,
  showConsensus,
  setShowConsensus,
  pyramidMode,
  setPyramidMode,
  activeDeployments,
  onDeployCoverage,
  deployBusy,
  deployNotice,
  onToggleWatch,
  onBulk,
  bulkBusy = false,
  bulkNote = "",
}) {
  const [listFilter, setListFilter] = useState("all");
  const [region, setRegion] = useState("all");
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(120);
  const [checked, setChecked] = useState(() => new Set());
  const [focusId, setFocusId] = useState(selectedProspectId || null);
  const [pinned, setPinned] = useState(false);
  const [compareIds, setCompareIds] = useState([]);
  const [compareOpen, setCompareOpen] = useState(false);
  useEffect(() => { setLimit(120); }, [activeBoardView, listFilter, region, query, boardSource, showConsensus]);
  useEffect(() => { if (selectedProspectId) setFocusId(selectedProspectId); }, [selectedProspectId]);
  const toggleCompare = (id) => setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : prev.length >= 3 ? prev : [...prev, id]));

  const regions = useMemo(() => {
    const m = new Map();
    prospects.forEach((p) => {
      const r = regionForCountry(p.country || p.nationality || "");
      if (r) m.set(r, (m.get(r) || 0) + 1);
    });
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [prospects]);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const rows = prospects.filter((p) => {
      const meta = getScoutingMeta(scoutingStore, p.id);
      if (listFilter === "shortlist" && !meta.watchlist) return false;
      if (listFilter === "assigned" && !meta.assignedScout) return false;
      if (listFilter === "unscouted" && (prospectDedicatedPct(p) || 0) > 0) return false;
      if (listFilter === "risers" && !((Number(p?.draftStock?.deltaRank) || 0) > 0)) return false;
      if (region !== "all" && regionForCountry(p.country || p.nationality || "") !== region) return false;
      if (q && !`${p.firstName} ${p.lastName} ${p.team || ""} ${p.league || ""}`.toLowerCase().includes(q)) return false;
      return true;
    });
    const star = prospects.find((p) => p.isTranscendent);
    if (!star) return rows;
    const queryHitsStar = !q || `${star.firstName} ${star.lastName}`.toLowerCase().includes(q);
    if (!queryHitsStar) return rows;
    return [star, ...rows.filter((p) => p.id !== star.id)];
  }, [prospects, scoutingStore, listFilter, region, query]);

  const visible = shown.slice(0, limit);
  const toggle = (id) => setChecked((prev) => {
    const next = new Set(prev);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });
  const shortlistCount = prospects.filter((p) => getScoutingMeta(scoutingStore, p.id).watchlist).length;

  const groups = pyramidMode ? groupByPyramid(visible) : null;
  const renderRow = (player, index) => (
    <ProspectBoardRow
      key={player.id}
      player={player}
      index={index}
      selected={player.id === (focusId || selectedProspectId)}
      onSelect={() => { setFocusId(player.id); setPinned(true); }}
      onOpen={() => onOpenProspect(player)}
      onPrefetch={onPrefetchProspect}
      meta={getScoutingMeta(scoutingStore, player.id)}
      showConsensus={showConsensus}
      checked={checked.has(player.id)}
      onToggleCheck={() => toggle(player.id)}
      onToggleWatch={() => onToggleWatch?.(player.id)}
    />
  );

  return (
    <section className={`dkb-board${showConsensus ? " is-consensus" : ""}`}>
      <div className="dkb-toolbar">
        <div className="dkb-seg" role="tablist" aria-label="Position">
          {BOARD_NAV_ITEMS.map((item) => (
            <button key={item.key} type="button" className={activeBoardView === item.key ? "is-on" : ""} onClick={() => setActiveBoardView(item.key)}>
              {item.label}
            </button>
          ))}
        </div>
        <div className="dkb-chips-row">
          {BOARD_LIST_FILTERS.map(([key, label]) => (
            <button key={key} type="button" className={`dkb-fchip${listFilter === key ? " is-on" : ""}`} onClick={() => setListFilter(key)}>
              {label}
              {key === "shortlist" ? <small>{shortlistCount}</small> : null}
            </button>
          ))}
        </div>
        <select className="dkb-select" value={region} onChange={(e) => setRegion(e.target.value)} aria-label="Region">
          <option value="all">All regions</option>
          {regions.map(([r, c]) => <option key={r} value={r}>{r} ({c})</option>)}
        </select>
        <input className="dkb-search" type="search" placeholder="Search name, team, league" value={query} onChange={(e) => setQuery(e.target.value)} />
      </div>
      <div className="dkb-toolbar is-second">
        <div className="dkb-sources">
          <span className="dkb-kicker">Board</span>
          {BOARD_SOURCES.map((src) => (
            <button key={src.id} type="button" className={boardSource === src.id ? "is-on" : ""} onClick={() => setBoardSource(src.id)}>
              {src.label}
            </button>
          ))}
        </div>
        <div className="dkb-toggles">
          <CoverageDeployPanel
            prospects={prospects}
            activeDeployments={activeDeployments}
            onDeploy={onDeployCoverage}
            busy={deployBusy}
            notice={deployNotice}
          />
          <button type="button" className={`dkb-toggle${pyramidMode ? " is-on" : ""}`} onClick={() => setPyramidMode((v) => !v)} aria-pressed={pyramidMode}>Tiers</button>
          <button type="button" className={`dkb-toggle${showConsensus ? " is-on" : ""}`} onClick={() => setShowConsensus((v) => !v)} aria-pressed={showConsensus}>Public rank</button>
          <button
            type="button"
            className="dkb-toggle"
            onClick={() => setChecked((prev) => {
              const next = new Set(prev);
              visible.slice(0, 25).forEach((p) => next.add(p.id));
              return next;
            })}
            title="Select the first 25 rows in this view"
          >
            Select 25
          </button>
        </div>
      </div>

      <div className="dkb-body">
      <div className="dkb-list">
        <div className="dkb-head" aria-hidden="true">
          <span />
          <span>#</span>
          <span />
          <span>Prospect · {shown.length} shown</span>
          <span>Scout read</span>
          <span>Pos</span>
          <span>League</span>
          <span>Now</span>
          <span>Ceiling</span>
          <span>Window</span>
          <span>Your file</span>
          <span>Stock</span>
          {showConsensus ? <span>Pub</span> : null}
          <span />
        </div>

        {!shown.length ? (
          <div className="dkb-empty">
            <strong>{listFilter === "shortlist" ? "Your shortlist is empty" : "No prospects match"}</strong>
            <span>{listFilter === "shortlist" ? "Tap ☆ on any row to pin a prospect here." : "Loosen a filter to see more of the class."}</span>
          </div>
        ) : groups ? (
          groups.map((group) => (
            <div key={group.key} className="dkb-tier">
              <div className="dkb-tier-band" style={{ "--tier-color": group.color }}>
                <strong>{group.label}</strong>
                <span>{group.rarity} · {group.prospects.length}</span>
              </div>
              {group.prospects.map((player, index) => renderRow(player, index))}
            </div>
          ))
        ) : (
          visible.map((player, index) => renderRow(player, index))
        )}
        {shown.length > limit ? (
          <button type="button" className="dkb-more" onClick={() => setLimit((v) => v + 150)}>
            Show more ({shown.length - limit} left)
          </button>
        ) : null}
      </div>
      {(() => {
        const focus = prospects.find((p) => p.id === focusId) || visible[0] || null;
        return (
          <ProspectDossierPanel
            player={focus}
            meta={focus ? getScoutingMeta(scoutingStore, focus.id) : null}
            onOpen={onOpenProspect}
            onToggleWatch={onToggleWatch}
            onCompareToggle={toggleCompare}
            inCompare={focus ? compareIds.includes(focus.id) : false}
            compareCount={compareIds.length}
            pinned={pinned}
            onClose={() => setPinned(false)}
          />
        );
      })()}
      </div>
      {compareIds.length ? (
        <div className="dkc-tray">
          <span>Compare</span>
          {compareIds.map((id) => {
            const p = prospects.find((x) => x.id === id);
            return p ? <button key={id} type="button" onClick={() => toggleCompare(id)} title="Remove">{p.lastName} ×</button> : null;
          })}
          <button type="button" className="is-go" disabled={compareIds.length < 2} onClick={() => setCompareOpen(true)}>
            {compareIds.length < 2 ? "Add one more" : `Compare ${compareIds.length}`}
          </button>
        </div>
      ) : null}
      {compareOpen ? (
        <ProspectCompareModal
          players={compareIds.map((id) => prospects.find((x) => x.id === id))}
          scoutingStore={scoutingStore}
          onClose={() => setCompareOpen(false)}
          onOpen={(p) => { setCompareOpen(false); onOpenProspect(p); }}
          onRemove={(id) => { toggleCompare(id); if (compareIds.length <= 2) setCompareOpen(false); }}
        />
      ) : null}
      <BulkDock
        onCompare={checked.size >= 2 && checked.size <= 3 ? () => { setCompareIds([...checked]); setCompareOpen(true); } : null}
        count={checked.size}
        busy={bulkBusy}
        note={bulkNote}
        onClear={() => setChecked(new Set())}
        onAction={async (kind) => {
          const ids = [...checked];
          const ok = await onBulk?.(kind, ids);
          if (ok && kind !== "unshortlist") setChecked(new Set());
        }}
      />
    </section>
  );
}

function ModalCloseButton({ onClick, label = "Close" }) {
  return (
    <button type="button" className="dc-modal-close" onClick={onClick} aria-label={label} title={label}>
      <svg className="dc-modal-close__x" viewBox="0 0 24 24" aria-hidden="true">
        <path d="M6.2 6.2l11.6 11.6M17.8 6.2L6.2 17.8" />
      </svg>
    </button>
  );
}

/** @deprecated Prefer ModalCloseButton — kept so older call sites keep working if reintroduced. */


function SignalNationFlag({ country, size = 64, className = "" }) {
  const shiny = flagApiUrl(country, size, "shiny");
  const flat = flagApiUrl(country, size, "flat");
  const [src, setSrc] = useState(shiny || flat);
  useEffect(() => {
    setSrc(shiny || flat);
  }, [shiny, flat]);
  if (!src) {
    return <span className={`dc-signal-flag-fallback ${className}`}>{String(country || "—").slice(0, 3).toUpperCase()}</span>;
  }
  return (
    <img
      className={`dc-signal-flag ${className}`}
      src={src}
      alt=""
      loading="lazy"
      onError={(e) => {
        if (flat && e.currentTarget.src.indexOf("/flat/") === -1) {
          e.currentTarget.src = flat;
        }
      }}
    />
  );
}

function ProspectProfileModal({
  player,
  profile,
  profileLoading = false,
  profileEnriching = false,
  meta,
  franchiseState,
  allProspects = [],
  onClose,
  compareIds = [],
  onToggleWatchlist,
  onToggleTarget,
  onToggleDND,
  onToggleCompare,
  onAssignScout,
  onRunScoutAction,
  scoutActionBusy = false,
  scoutActionNote = "",
  scoutStaff = [],
  scoutBudget = null,
}) {
  const [dossierTab, setDossierTab] = useDossierTab();
  const [showAssignPanel, setShowAssignPanel] = useState(false);

  useEffect(() => {
    setShowAssignPanel(false);
  }, [player?.id]);

  useEffect(() => {
    function onKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    const prevHtml = document.documentElement.style.overflow;
    const prevBody = document.body.style.overflow;
    document.documentElement.style.overflow = "hidden";
    document.body.style.overflow = "hidden";
    return () => {
      document.documentElement.style.overflow = prevHtml;
      document.body.style.overflow = prevBody;
    };
  }, []);

  const isTranscendent = Boolean(profile?.is_transcendent || profile?.transcendent_talent || player?.isTranscendent);

  useEffect(() => {
    if (!isTranscendent) return undefined;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) return undefined;
    document.body.classList.add("dc-transcendent-shake");
    const t = window.setTimeout(() => document.body.classList.remove("dc-transcendent-shake"), 600);
    return () => {
      window.clearTimeout(t);
      document.body.classList.remove("dc-transcendent-shake");
    };
  }, [isTranscendent, player?.id]);

  if (!player) return null;

  if (profileLoading && !profile) {
    return (
      <div
        className="dc-profile-modal dc-profile-modal--prospect dc-profile-modal--loading"
        role="dialog"
        aria-modal="true"
        aria-busy="true"
        aria-label={`Loading ${player.firstName} ${player.lastName} scouting profile`}
      >
        <button type="button" className="dc-profile-modal__backdrop" onClick={onClose} aria-label="Close" />
        <article className="dc-signal-panel dc-signal-panel--premium dc-signal-panel--dossier dc-dossier-shell dc-dossier-shell--loading">
          <ModalCloseButton onClick={onClose} label="Close prospect profile" />
          <div className="dc-dossier-loading">
            <DraftClassHeadshot player={player} size="lg" />
            <strong>{player.firstName} {player.lastName}</strong>
            <p>Opening scout file…</p>
          </div>
        </article>
      </div>
    );
  }

  const scoutMeta = meta || EMPTY_SCOUTING_META;
  const model = buildProspectDossierModel(player, profile || {}, {
    allProspects,
    userScoutPct: Number(profile?.war_room?.file?.yours ?? profile?.userScoutPct ?? player?.dedicatedScoutingPct ?? player?.scoutedPercentage ?? 0),
  });
  const countryLabel = model.identity.nation || countryDisplayLabel(player, profile);
  const origin = player?.originStory || profile?.origin_story || null;
  const rivals = isTranscendent
    ? (allProspects || []).filter((p) => p.id !== player.id).slice(0, 3)
    : [];

  return (
    <div
      className={`kdd-overlay${isTranscendent ? " prospect-modal--transcendent" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label={`${player.firstName} ${player.lastName} scouting profile`}
    >
      <button type="button" className="kdd-backdrop" onClick={onClose} aria-label="Close" />
      {isTranscendent ? (
        <div className="kdd-transcendent-stage">
          <div className="kdd-seal" title="One in ten thousand">1 / 10,000</div>
          <div className="kdd-origin">
            <span className="kdd-tag">Transcendent file</span>
            <b>{origin?.title || "Origin"}</b>
            <p>{origin?.full_text || origin?.summary || "The file the league already knows by heart."}</p>
          </div>
          {rivals.length ? (
            <div className="kdd-rivals">
              {rivals.map((rival) => (
                <span key={rival.id}>{rival.firstName} {rival.lastName}</span>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
      <KartDossier
        isTranscendent={isTranscendent}
        model={model}
        profile={profile || {}}
        meta={scoutMeta}
        busy={scoutActionBusy}
        note={scoutActionNote}
        enriching={profileEnriching}
        onClose={onClose}
        onToggleWatchlist={onToggleWatchlist}
        onToggleTarget={onToggleTarget}
        onToggleDND={onToggleDND}
        onAssign={(scoutId) => onAssignScout?.(scoutId)}
        onAction={(action) => onRunScoutAction?.(action)}
        player={player}
        allProspects={allProspects}
        staff={scoutStaff}
        budgetFallback={scoutBudget}
        portrait={(
          <>
            <DraftClassHeadshot player={player} size="lg" />
            <SignalNationFlag country={countryLabel} size={44} className="kdd-flag" />
          </>
        )}
      />
    </div>
  );
}

function IntelFeed({ prospects }) {
  // Movement that matters first: top-64 players, crossings of the first-round line,
  // and moves that come with a reason. A wall of identical capped -10s says nothing.
  const movers = useMemo(() => {
    const byId = new Map((prospects || []).map((p) => [p.id, p]));
    return weeklyStockMovers(prospects, { minAbs: 2, limit: 200 })
      .map((row) => {
        const p = byId.get(row.key) || {};
        const was = row.rank - row.delta;
        const crossed = was > 32 && row.rank <= 32 ? "into the first round" : was <= 32 && row.rank > 32 ? "out of the first round" : "";
        const why = String(p.stockReason || p.draftStock?.reason || "").trim();
        const weight = Math.abs(row.delta) * (row.rank <= 32 ? 3 : row.rank <= 64 ? 2 : row.rank <= 128 ? 1 : 0.4) + (crossed ? 40 : 0) + (why ? 6 : 0);
        return { ...row, crossed, why, weight };
      })
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 18);
  }, [prospects]);
  const star = (prospects || []).find((p) => p.isTranscendent);
  const idle = !movers.length && !star;
  return (
    <footer className={`dc-intel-feed dc-intel-feed--weekly${idle ? " is-idle" : ""}${star ? " is-transcendent" : ""}`}>
      <h3>Weekly stock</h3>
      <ul>
        {star ? <li className="is-star">{star.firstName} {star.lastName} · Franchise talent · 99</li> : null}
        {idle ? (
          <li>No weekly movement reported yet</li>
        ) : (
          movers.map((row) => (
            <li key={row.key} className={row.delta > 0 ? "is-up" : "is-down"} title={row.why || undefined}>
              #{row.rank} {row.name} {row.delta > 0 ? `+${row.delta}` : row.delta}
              {row.crossed ? ` · ${row.crossed}` : row.why ? ` · ${row.why}` : ""}
            </li>
          ))
        )}
      </ul>
    </footer>
  );
}

function StatsWorkspace({
  prospects,
  dateContext,
  leaderMode,
  setLeaderMode,
  profilesById,
  onSelectPlayer,
}) {
  const [metricSort, setMetricSort] = useState(null);
  const [sortViewMode, setSortViewMode] = useState("production");

  useEffect(() => {
    setSortViewMode(resolveSortViewMode(leaderMode));
    setMetricSort((prev) => {
      if (prev?.mode === leaderMode) return prev;
      return {
        key: defaultSortForLeaderMode(leaderMode, prospects),
        dir: "desc",
        mode: leaderMode,
      };
    });
  }, [leaderMode, prospects]);

  const handleMetricSort = (metricKey) => {
    setMetricSort((prev) => {
      if (prev?.key === metricKey) {
        return { key: metricKey, dir: prev.dir === "desc" ? "asc" : "desc", mode: leaderMode };
      }
      return { key: metricKey, dir: "desc", mode: leaderMode };
    });
  };

  const leaders = useMemo(() => {
    const base = sortProspectsForLeaderMode(prospects, leaderMode).map((p) =>
      buildLeaderDisplayRow(p, profilesById)
    );
    if (metricSort?.key) {
      return sortLeaderRowsByMetric(base, metricSort.key, metricSort.dir);
    }
    return base;
  }, [prospects, leaderMode, profilesById, metricSort]);

  const sectionMeta = LEADER_MODE_META[leaderMode] || LEADER_MODE_META.points;
  const heroMetricKey = resolveHeroMetricKey(leaderMode, metricSort?.key);
  const sortLabel = metricSort?.key ? (LEADER_METRICS[metricSort.key]?.label || metricSort.key) : null;
  const [statsLimit, setStatsLimit] = useState(50);
  useEffect(() => { setStatsLimit(50); }, [leaderMode, metricSort?.key, metricSort?.dir]);

  return (
    <div className="dc-stats-workspace dc-scroll-surface dc-leaders-modal-sc dkl-root">
      <header className="dc-stats-workspace__head">
        <div>
          <p className="dc-lm-eyebrow">Draft class</p>
          <h2>{sectionMeta.title}</h2>
          {sortLabel ? (
            <p className="dc-lm-sort-label">
              Sorted by {sortLabel}
              {metricSort?.dir === "asc" ? " (low to high)" : ""}
            </p>
          ) : null}
          {dateContext?.statsThrough ? (
            <p className="dc-leaders-modal__context">Through {dateContext.statsThrough}</p>
          ) : null}
        </div>
      </header>
      <div className="dc-leader-tabs dc-leader-tabs--modal">
        {LEADER_MODE_OPTIONS.map((m) => (
          <button
            key={m.key}
            type="button"
            className={`dc-leader-tab ${leaderMode === m.key ? "is-active" : ""}`}
            onClick={() => setLeaderMode(m.key)}
          >
            {m.label}
          </button>
        ))}
      </div>
      <div className="dc-lm-row-stack is-table">
        {!leaders.length ? (
          <p className="dc-empty-note">Not enough tracked data for this view yet.</p>
        ) : (
          <LeaderTable
            rows={leaders.slice(0, statsLimit)}
            leaderMode={leaderMode}
            onSelect={(r) => r?.player && onSelectPlayer(r.player)}
            heroMetricKey={heroMetricKey}
            activeSortMetric={metricSort?.key}
            sortDir={metricSort?.dir}
            onMetricSort={handleMetricSort}
          />
        )}
        {leaders.length > statsLimit ? (
          <button type="button" className="dkl-more" onClick={() => setStatsLimit((n) => n + 50)}>
            Show 50 more ({leaders.length - statsLimit} left)
          </button>
        ) : null}
      </div>
    </div>
  );
}

function LeagueLeadersModal({
  prospects,
  dateContext,
  leaderMode,
  setLeaderMode,
  profilesById,
  onClose,
  onSelectPlayer,
}) {
  const [metricSort, setMetricSort] = useState(null);
  const [sortViewMode, setSortViewMode] = useState("production");

  useEffect(() => {
    function onKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    setSortViewMode(resolveSortViewMode(leaderMode));
    setMetricSort((prev) => {
      if (prev?.mode === leaderMode) return prev;
      return {
        key: defaultSortForLeaderMode(leaderMode, prospects),
        dir: "desc",
        mode: leaderMode,
      };
    });
  }, [leaderMode, prospects]);

  const handleMetricSort = (metricKey) => {
    setMetricSort((prev) => {
      if (prev?.key === metricKey) {
        return { key: metricKey, dir: prev.dir === "desc" ? "asc" : "desc", mode: leaderMode };
      }
      return { key: metricKey, dir: "desc", mode: leaderMode };
    });
  };

  const leaders = useMemo(() => {
    const base = sortProspectsForLeaderMode(prospects, leaderMode).map((p) =>
      buildLeaderDisplayRow(p, profilesById)
    );
    if (metricSort?.key) {
      return sortLeaderRowsByMetric(base, metricSort.key, metricSort.dir);
    }
    return base;
  }, [prospects, leaderMode, profilesById, metricSort]);

  const sectionMeta = LEADER_MODE_META[leaderMode] || LEADER_MODE_META.points;
  const heroMetricKey = resolveHeroMetricKey(leaderMode, metricSort?.key);
  const sortLabel = metricSort?.key ? (LEADER_METRICS[metricSort.key]?.label || metricSort.key) : null;

  const handleRowClick = (row) => {
    if (row.player) onSelectPlayer(row.player);
  };

  return (
    <div className="dc-leaders-modal" role="dialog" aria-modal="true" aria-label="League Leaders">
      <button type="button" className="dc-profile-modal__backdrop" onClick={onClose} aria-label="Close" />
      <div className="dc-leaders-modal__panel dc-leaders-modal-sc">
        <ModalCloseButton onClick={onClose} label="Close leaders" />
        <header className="dc-leaders-modal__head">
          <div>
            <p className="dc-lm-eyebrow">League Leaders</p>
            <h2>{sectionMeta.title}</h2>
            {sortLabel ? (
              <p className="dc-lm-sort-label">
                Sorted by {sortLabel}
                {metricSort?.dir === "asc" ? " (low to high)" : ""}
              </p>
            ) : null}
            {dateContext?.statsThrough ? (
              <p className="dc-leaders-modal__context">Through {dateContext.statsThrough}</p>
            ) : null}
          </div>
        </header>

        <div className="dc-leader-tabs dc-leader-tabs--modal">
          {LEADER_MODE_OPTIONS.map((m) => (
            <button
              key={m.key}
              type="button"
              className={`dc-leader-tab ${leaderMode === m.key ? "is-active" : ""}`}
              onClick={() => setLeaderMode(m.key)}
            >
              {m.label}
            </button>
          ))}
        </div>


        <div className="dc-leaders-modal__body">
          <section className="dc-lm-section">
            <div className="dc-lm-section__body dc-scroll-surface dc-leaders-modal__scroll">
              {!leaders.length ? (
                <p className="dc-empty-note">Not enough tracked data for this view yet.</p>
              ) : (
                <div className="dc-lm-row-stack is-table">
                  <LeaderTable
                    rows={leaders}
                    leaderMode={leaderMode}
                    onSelect={handleRowClick}
                    heroMetricKey={heroMetricKey}
                    activeSortMetric={metricSort?.key}
                    sortDir={metricSort?.dir}
                    onMetricSort={handleMetricSort}
                  />
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
















export default function DraftClass() {
  const {
    franchiseState,
    setScreen,
    loading,
    openWorldJuniors,
    pendingDraftProspectId,
    setPendingDraftProspectId,
    refreshFranchise,
    hydrateFranchiseHeavyState,
    hydrateFranchiseNarrative,
  } = useGameUI();
  const dateContext = useMemo(() => buildDateContext(franchiseState), [franchiseState]);

  useEffect(() => {
    hydrateFranchiseNarrative?.();
  }, [hydrateFranchiseNarrative]);

  useEffect(() => {
    if (typeof hydrateFranchiseHeavyState !== "function") return undefined;
    hydrateFranchiseHeavyState({
      includeRosterBrowser: false,
      includeDraftClassRankings: true,
      includeDraftClassHud: true,
    });
  }, [
    hydrateFranchiseHeavyState,
    franchiseState?.session_id,
    franchiseState?.prospect_revision,
    franchiseState?.franchise_today_iso,
    franchiseState?.calendar_cursor,
    franchiseState?.scouting_as_of_iso,
  ]);
  const [activeBoardView, setActiveBoardView] = useState("rank");
  const [boardSource, setBoardSource] = useState("scout");
  const [showConsensus, setShowConsensus] = useState(false);
  const [pyramidMode, setPyramidMode] = useState(false);
  const [workspace, setWorkspaceRaw] = useState("board");
  const [visitedWs, setVisitedWs] = useState({ board: true });
  const setWorkspace = useCallback((next) => {
    setVisitedWs((v) => (v[next] ? v : { ...v, [next]: true }));
    startTransition(() => setWorkspaceRaw(next));
  }, []);
  useEffect(() => {
    // Pre-build the other tabs while the board sits idle, so the first click is instant.
    const ric = window.requestIdleCallback || ((fn) => window.setTimeout(fn, 1200));
    const cic = window.cancelIdleCallback || window.clearTimeout;
    let h2 = null;
    const h1 = ric(() => {
      startTransition(() => setVisitedWs((v) => (v.ops ? v : { ...v, ops: true })));
      h2 = ric(() => startTransition(() => setVisitedWs((v) => (v.stats ? v : { ...v, stats: true }))), { timeout: 4000 });
    }, { timeout: 2500 });
    return () => { cic(h1); if (h2) cic(h2); };
  }, []);
  const [leaderMode, setLeaderMode] = useState("points");
  const [leadersModalOpen, setLeadersModalOpen] = useState(false);
  const [scoutingStore, setScoutingStore] = useState({});
  const [compareIds, setCompareIds] = useState([]);
  const [selectedProspect, setSelectedProspect] = useState(null);
  const [profileCache, setProfileCache] = useState({});
  const [profileLoadingId, setProfileLoadingId] = useState(null);
  const profileFetchRef = useRef(0);
  const profileCacheRef = useRef({});
  profileCacheRef.current = profileCache;
  const [deployBusy, setDeployBusy] = useState(false);
  const [deployNotice, setDeployNotice] = useState("");
  const [scoutActionBusy, setScoutActionBusy] = useState(false);
  const [scoutActionNote, setScoutActionNote] = useState("");
  const refetchOpenProfileRef = useRef(null);
  const [scoutStaff, setScoutStaff] = useState([]);
  const scoutStaffRef = useRef([]);
  scoutStaffRef.current = scoutStaff;
  const rawProspectsRef = useRef([]);
  const selectedProspectIdRef = useRef(null);
  const scoutBudgetRef = useRef(null);
  const [scoutDesk, setScoutDesk] = useState(null);
  const [deskTick, setDeskTick] = useState(0);
  const bumpDesk = useCallback(() => setDeskTick((n) => n + 1), []);
  useEffect(() => {
    let live = true;
    api.get("/api/franchise/scouting/state").then((res) => {
      if (!live) return;
      const d = res?.data || {};
      setScoutDesk(d);
      // Server is the source of truth for stars and scout assignments: rebuild them on
      // every desk load so they survive leaving the screen, and so a rejected
      // assignment (slot cap) doesn't keep showing "scout on file".
      const pm = d.prospect_meta;
      if (pm && typeof pm === "object") {
        setScoutingStore((prev) => {
          const next = { ...prev };
          Object.keys(next).forEach((id) => {
            const m = next[id];
            if (!pm[id] && m && (m.watchlist || m.assignedScout || m.target || m.doNotDraft)) {
              next[id] = { ...m, watchlist: false, assignedScout: null, target: false, doNotDraft: false };
            }
          });
          Object.entries(pm).forEach(([id, m]) => {
            next[id] = {
              ...getScoutingMeta(next, id),
              watchlist: Boolean(m?.watchlist),
              assignedScout: m?.assigned_scout || null,
              target: Boolean(m?.target),
              doNotDraft: Boolean(m?.do_not_draft),
            };
          });
          return next;
        });
      }
      const costs = d.action_costs || {};
      const priceOf = (k) => Number(costs?.[k]?.normal ?? costs?.[k]) || null;
      scoutBudgetRef.current = {
        total: Number(d.budget) || 0,
        used: Number(d.used_budget) || 0,
        left: Number(d.budget_remaining ?? ((Number(d.budget) || 0) - (Number(d.used_budget) || 0))) || 0,
        prices: { player_focus: priceOf("player_focus"), film_study: priceOf("film_study") || priceOf("video_review") },
      };
      const scouts = Array.isArray(d.scouts) ? d.scouts : [];
      setScoutStaff(scouts.map((sc) => ({
        id: String(sc.id || sc.scout_id || ""),
        name: String(sc.name || ""),
        title: String(sc.title || sc.role || ""),
        region: String(sc.region || sc.specialty || ""),
        quality: Number(sc.quality || 0),
        tier: String(sc.scout_tier || ""),
        load: Number(sc.workload || 0),
        days_to_72: Number(sc.speed_days_to_72 || 0),
        recommended: false,
      })).filter((sc) => sc.id));
    }).catch(() => {});
    return () => { live = false; };
  }, [franchiseState?.session_id, franchiseState?.scouting_state?.used_budget, deskTick]);

  const activeDeployments = useMemo(
    () => franchiseState?.scouting_state?.active_deployments || [],
    [franchiseState?.scouting_state?.active_deployments]
  );

  const patchProspectMeta = useCallback(async (prospectId, localPatch, apiPatch) => {
    if (!prospectId) return;
    setScoutingStore((prev) => ({
      ...prev,
      [prospectId]: { ...getScoutingMeta(prev, prospectId), ...localPatch },
    }));
    try {
      await patchScoutingMeta(prospectId, apiPatch || localPatch);
      refetchOpenProfileRef.current?.(prospectId);
    } catch {
      // Keep optimistic UI; board refresh will reconcile later.
    }
  }, []);

  const toggleProspectWatchlist = useCallback((prospectId) => {
    const current = getScoutingMeta(scoutingStore, prospectId);
    const next = !current.watchlist;
    patchProspectMeta(prospectId, { watchlist: next }, { watchlist: next });
  }, [scoutingStore, patchProspectMeta]);

  const toggleProspectTarget = useCallback((prospectId) => {
    const current = getScoutingMeta(scoutingStore, prospectId);
    const next = !current.target;
    patchProspectMeta(prospectId, { target: next }, { target: next });
  }, [scoutingStore, patchProspectMeta]);

  const toggleProspectDnd = useCallback((prospectId) => {
    const current = getScoutingMeta(scoutingStore, prospectId);
    const next = !current.doNotDraft;
    patchProspectMeta(prospectId, { doNotDraft: next }, { do_not_draft: next });
  }, [scoutingStore, patchProspectMeta]);

  const assignProspectScout = useCallback((prospectId, scoutId) => {
    patchProspectMeta(prospectId, { assignedScout: scoutId || "" }, { assigned_scout: scoutId || "" });
  }, [patchProspectMeta]);

  const requestProspectProfile = useCallback((prospectId, { force = false } = {}) => {
    if (!prospectId) return Promise.resolve(null);
    const hudProfiles = franchiseState?.draft_class_hud?.prospect_profiles_by_id || {};
    const cachedFull = profileCacheRef.current[prospectId];
    if (!force && cachedFull && cachedFull.war_room) {
      return Promise.resolve(cachedFull);
    }
    if (!force && !cachedFull && hudProfiles[prospectId] && hudProfiles[prospectId].war_room) {
      return Promise.resolve(hudProfiles[prospectId]);
    }
    const fetchId = profileFetchRef.current + 1;
    profileFetchRef.current = fetchId;
    setProfileLoadingId(prospectId);
    return getDraftProspectProfile(prospectId, {
      prospectRevision: force ? `${franchiseState?.prospect_revision || 0}-${Date.now()}` : franchiseState?.prospect_revision,
    })
      .then((loaded) => {
        if (profileFetchRef.current !== fetchId || !loaded) return loaded;
        setProfileCache((prev) => ({ ...prev, [prospectId]: loaded }));
        return loaded;
      })
      .catch(() => null)
      .finally(() => {
        if (profileFetchRef.current === fetchId) {
          setProfileLoadingId((cur) => (cur === prospectId ? null : cur));
        }
      });
  }, [franchiseState?.draft_class_hud?.prospect_profiles_by_id, franchiseState?.prospect_revision]);

  const prefetchProspectProfile = useCallback((player) => {
    if (!player?.id) return;
    const hudProfiles = franchiseState?.draft_class_hud?.prospect_profiles_by_id || {};
    if (player.profile || hudProfiles[player.id] || profileCacheRef.current[player.id]) return;
    prefetchDraftProspectProfile(player.id, { prospectRevision: franchiseState?.prospect_revision });
  }, [franchiseState?.draft_class_hud?.prospect_profiles_by_id, franchiseState?.prospect_revision]);

  const openProspect = useCallback((player) => {
    if (!player?.id) return;
    setSelectedProspect(player);
    requestProspectProfile(player.id);
  }, [requestProspectProfile]);

  refetchOpenProfileRef.current = (pid) => {
    if (pid && selectedProspect?.id && String(pid) === String(selectedProspect.id)) {
      requestProspectProfile(pid, { force: true });
    }
  };

  const runDossierScoutAction = useCallback(async (action) => {
    const prospectId = selectedProspect?.id;
    if (!prospectId || scoutActionBusy) return;
    setScoutActionBusy(true);
    setScoutActionNote("");
    try {
      const result = await runProspectScoutAction(prospectId, action, { intensity: "normal" });
      if (result?.ok === false) {
        setScoutActionNote(result.message || "Scouting action failed.");
      } else {
        setScoutActionNote(result.message || "Scouting file updated.");
        if (Array.isArray(result?.prospects)) {
          setScoutingStore((prev) => mergeScoutingStores(prev, scoutingStoreFromApiProspects(result.prospects)));
        }
      }
      await requestProspectProfile(prospectId, { force: true });
      refreshFranchise();
      bumpDesk();
    } catch (err) {
      setScoutActionNote(err?.response?.data?.detail || err?.message || "Scouting action failed.");
    } finally {
      setScoutActionBusy(false);
    }
  }, [selectedProspect?.id, scoutActionBusy, refreshFranchise, requestProspectProfile, bumpDesk]);

  const handleDeployCoverage = useCallback(async (target) => {
    if (!target || deployBusy) return;
    setDeployBusy(true);
    setDeployNotice("");
    try {
      const result = await runCoverageDeploy(target);
      setDeployNotice(result?.ok === false ? (result?.message || "Coverage deploy failed.") : (result?.message || `Coverage deployed to ${target.label}.`));
      await refreshFranchise();
      bumpDesk();
    } catch (err) {
      setDeployNotice(err?.response?.data?.detail || err?.message || "Coverage deploy failed.");
    } finally {
      setDeployBusy(false);
    }
  }, [deployBusy, refreshFranchise, bumpDesk]);

  const runScoutAuto = useCallback(async (body) => {
    setDeployNotice("");
    try {
      const res = await api.post("/api/franchise/scouting/auto", body);
      setDeployNotice(res?.data?.message || "Scouting staff updated.");
    } catch (err) {
      setDeployNotice(err?.response?.data?.detail || err?.message || "Couldn't update scouting staff.");
    }
    refreshFranchise();
    bumpDesk();
  }, [refreshFranchise, bumpDesk]);

  const setScoutObjective = useCallback(async (scoutId, objective) => {
    try {
      const res = await api.post(SCOUTING_ENDPOINTS.assign, { action: "set_objective", scout_id: scoutId, context: { scout_id: scoutId, objective } });
      setDeployNotice(res?.data?.message || "Objective set.");
    } catch (err) {
      setDeployNotice(err?.response?.data?.detail || err?.message || "Couldn't set that objective.");
    }
    bumpDesk();
  }, [bumpDesk]);

  const [bulkBusy, setBulkBusy] = useState(false);
  const [bulkNote, setBulkNote] = useState("");
  const runBulk = useCallback(async (kind, ids) => {
    const list = (ids || []).filter(Boolean);
    if (!list.length) return false;
    setBulkBusy(true);
    setBulkNote("");
    try {
      let res;
      const prospectById = new Map((rawProspectsRef.current || []).map((pp) => [String(pp.id), pp]));
      const bestScoutFor = (pid) => {
        const pp = prospectById.get(String(pid));
        const region = regionForCountry(pp?.country || pp?.nationality);
        const staff = scoutStaffRef.current || [];
        const inRegion = staff.filter((sc) => sc.id && sc.region && region && sc.region.toLowerCase().includes(region.toLowerCase().split(" ")[0]));
        const pool = (inRegion.length ? inRegion : staff.filter((sc) => sc.id));
        return pool.slice().sort((x, y) => (y.quality - x.quality) || (x.load - y.load))[0]?.id || "auto";
      };
      // Older API builds don't know the bulk forms: fall back to one call per prospect.
      const post = async (body, path = SCOUTING_ENDPOINTS.focus) => {
        try { return await api.post(path, body); }
        catch (e) {
          const d = e?.response?.data;
          if (d) return { data: { ok: false, message: d.detail || d.message || e.message } };
          throw e;
        }
      };
      const legacyMiss = (d) => d && d.ok === false && /requires prospect_id|No prospects matched/i.test(String(d.message || ""));
      const perProspect = async (fn) => {
        let done = 0; let lastMsg = "";
        for (const pid of list) {
          try {
            const r = await fn(pid);
            if (r?.ok !== false) done += 1; else lastMsg = r?.message || lastMsg;
          } catch (e) { lastMsg = e?.message || lastMsg; }
        }
        return { data: { ok: done > 0, message: `Updated ${done} of ${list.length} prospect${list.length === 1 ? "" : "s"}.${done < list.length && lastMsg ? ` ${lastMsg}` : ""}` } };
      };
      if (kind === "shortlist" || kind === "unshortlist") {
        const on = kind === "shortlist";
        setScoutingStore((prev) => {
          const next = { ...prev };
          list.forEach((id) => { next[id] = { ...getScoutingMeta(prev, id), watchlist: on }; });
          return next;
        });
        res = list.length === 1
          ? { data: await patchScoutingMeta(list[0], { watchlist: on }) }
          : await post({ context: { meta_only: true, meta_patch: { watchlist: on }, prospect_ids: list } });
        if (legacyMiss(res?.data)) res = await perProspect((pid) => patchScoutingMeta(pid, { watchlist: on }));
      } else if (kind === "assign") {
        const picks = {};
        list.forEach((pid) => { picks[pid] = bestScoutFor(pid); });
        setScoutingStore((prev) => {
          const next = { ...prev };
          list.forEach((id) => { if (picks[id] !== "auto") next[id] = { ...getScoutingMeta(prev, id), assignedScout: picks[id] }; });
          return next;
        });
        const allKnown = list.every((pid) => picks[pid] !== "auto");
        res = allKnown
          ? await perProspect((pid) => patchScoutingMeta(pid, { assigned_scout: picks[pid] }))
          : await post({ context: { meta_only: true, meta_patch: { assigned_scout: "auto" }, prospect_ids: list } });
        if (legacyMiss(res?.data)) res = await perProspect((pid) => patchScoutingMeta(pid, { assigned_scout: picks[pid] }));
      } else if (kind === "film") {
        // Film study is single-target server-side (needs a scout or a shortlist star).
        res = list.length === 1
          ? { data: await runProspectScoutAction(list[0], "film_study", { intensity: "normal" }) }
          : await perProspect((pid) => runProspectScoutAction(pid, "film_study", { intensity: "normal" }));
      } else if (kind === "trip") {
        res = await post({ action: list[0], target_id: list[1] || null, intensity: "normal" }, SCOUTING_ENDPOINTS.assign);
      } else {
        res = list.length === 1
          ? { data: await runProspectScoutAction(list[0], "player_focus", { intensity: "normal" }) }
          : await post({ action: "player_focus", target_type: "players", intensity: "normal", context: { target_ids: list.slice(0, 40) } });
        if (list.length > 1 && legacyMiss(res?.data)) {
          res = await perProspect((pid) => runProspectScoutAction(pid, "player_focus", { intensity: "normal" }));
        }
      }
      if (list.some((pid) => selectedProspectIdRef.current && String(pid) === String(selectedProspectIdRef.current))) {
        refetchOpenProfileRef.current?.(selectedProspectIdRef.current);
      }
      const data = res?.data || {};
      if (Array.isArray(data.prospects)) {
        setScoutingStore((prev) => mergeScoutingStores(prev, scoutingStoreFromApiProspects(data.prospects)));
      }
      setBulkNote(data.message || "Done.");
      refreshFranchise();
      bumpDesk();
      return true;
    } catch (err) {
      setBulkNote(err?.response?.data?.detail || err?.message || "Bulk action failed.");
      return false;
    } finally {
      setBulkBusy(false);
    }
  }, [refreshFranchise, bumpDesk]);

  const toggleProspectCompare = useCallback((prospectId) => {
    setCompareIds((prev) => {
      if (prev.includes(prospectId)) return prev.filter((id) => id !== prospectId);
      if (prev.length >= 3) return prev;
      return [...prev, prospectId];
    });
  }, []);

  String(franchiseState?.team?.strategy || "BPA").toUpperCase();

  const rawProspects = useMemo(() => {
    const profiles = franchiseState?.draft_class_hud?.prospect_profiles_by_id || {};
    const mapped = mapBackendDraftBoard(franchiseState?.draft_class_rankings?.entries, dateContext);
    const withProfiles = mapped.map((p) => ({ ...p, profile: profiles[p.id] || null }));
    return enrichProspectsForWarRoom(withProfiles, profiles);
  }, [franchiseState?.draft_class_rankings?.entries, franchiseState?.draft_class_hud?.prospect_profiles_by_id, dateContext]);
  const transcendentOnBoard = rawProspects.some((p) => p.isTranscendent);
  const revealStartedRef = useRef(false);
  const [transcendentReveal, setTranscendentReveal] = useState(null);
  useEffect(() => {
    if (revealStartedRef.current) return undefined;
    const star = rawProspects.find((p) => p.isTranscendent);
    if (!star) return undefined;
    const storageKey = `nhl_transcendent_unsealed_${star.id}`;
    if (window.sessionStorage.getItem(storageKey)) return undefined;
    revealStartedRef.current = true;
    const events = franchiseState?.storyline_events || [];
    const hit = events.find((event) => String(event?.type || "") === "TRANSCENDENT_DRAFT_PROSPECT");
    setTranscendentReveal({
      id: star.id,
      storageKey,
      name: `${star.firstName} ${star.lastName}`,
      headline: hit?.headline || "A Once-in-a-Lifetime Prospect Has Arrived",
      phase: "unseal",
    });
    document.body.classList.add("dc-transcendent-shake");
    const shakeTimer = window.setTimeout(() => document.body.classList.remove("dc-transcendent-shake"), 600);
    return () => {
      window.clearTimeout(shakeTimer);
      document.body.classList.remove("dc-transcendent-shake");
    };
  }, [transcendentOnBoard]);
  useEffect(() => {
    if (!transcendentOnBoard || !TRANSCENDENT_BOSS_AUDIO_URL) return undefined;
    const audio = new Audio(TRANSCENDENT_BOSS_AUDIO_URL);
    audio.loop = true;
    audio.volume = 0.42;
    let playing = false;
    const start = () => {
      if (playing) return;
      const pending = audio.play();
      if (pending && typeof pending.then === "function") {
        pending.then(() => { playing = true; }).catch(() => {});
      } else {
        playing = true;
      }
    };
    start();
    window.addEventListener("pointerdown", start);
    window.addEventListener("keydown", start);
    return () => {
      window.removeEventListener("pointerdown", start);
      window.removeEventListener("keydown", start);
      audio.pause();
      audio.src = "";
    };
  }, [transcendentOnBoard]);
  rawProspectsRef.current = rawProspects;
  selectedProspectIdRef.current = selectedProspect?.id || null;

  useEffect(() => {
    // Prefer local board + franchise scouting overlays. Hitting /scouting/prospects
    // on every Draft Class open rebuilt the same board again (~30s) in parallel
    // with state/heavy — keep that endpoint for the Scouting screen itself.
    const fromState = scoutingStoreFromFranchiseState(franchiseState);
    if (Object.keys(fromState).length) {
      setScoutingStore((prev) => mergeScoutingStores(fromState, prev));
    }
  }, [franchiseState?.session_id, franchiseState?.scouting_state, franchiseState?.draft_class_rankings?.entries]);

  const franchiseStateForHeader = franchiseState;

  useEffect(() => {
    const fromBoard = {};
    rawProspects.forEach((player) => {
      if (!player?.id) return;
      if (player.watchlist || player.target || player.doNotDraft || player.assignedScout) {
        fromBoard[player.id] = scoutingMetaFromProspect(player);
      }
    });
    if (!Object.keys(fromBoard).length) return;
    setScoutingStore((prev) => mergeScoutingStores(fromBoard, prev));
  }, [rawProspects]);

  const filteredProspects = useMemo(() => {
    let list = [...rawProspects];

    if (activeBoardView === "forwards") {
      list = list.filter((p) => isForwardPosition(p.position));
    } else if (activeBoardView === "defensemen") {
      list = list.filter((p) => isDefensemanPosition(p.position));
    } else if (activeBoardView === "goalies") {
      list = list.filter((p) => isGoaliePosition(p.position));
    }

    const source = showConsensus ? "consensus" : boardSource;
    return rankProspectsForSource(list, source);
  }, [rawProspects, activeBoardView, boardSource, showConsensus]);

  const selectedProspectId = selectedProspect?.id ?? null;

  // The open dossier stays open through board refreshes (a refresh briefly empties
  // the list, which used to close the file mid-scout). Keep its row data fresh.
  useEffect(() => {
    if (!selectedProspectId || !filteredProspects.length) return;
    const fresh = filteredProspects.find((p) => p.id === selectedProspectId);
    if (fresh && fresh !== selectedProspect) setSelectedProspect(fresh);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filteredProspects, selectedProspectId]);

  useEffect(() => {
    if (!selectedProspect?.id) return;
    const stamp = dateContext.statsThrough || "Today";
    setScoutingStore((prev) => ({
      ...prev,
      [selectedProspect.id]: { ...getScoutingMeta(prev, selectedProspect.id), lastViewed: stamp },
    }));
  }, [selectedProspect?.id, dateContext.statsThrough]);

  const activeProfile = useMemo(() => {
    if (!selectedProspect) return null;
    const profiles = franchiseState?.draft_class_hud?.prospect_profiles_by_id || {};
    const cached = profileCache[selectedProspect.id]
      || selectedProspect.profile
      || profiles[selectedProspect.id];
    if (cached) return cached;
    return buildStubProspectProfile(selectedProspect);
  }, [selectedProspect, franchiseState?.draft_class_hud?.prospect_profiles_by_id, profileCache]);

  const profileLoading = false;
  const profileEnriching = Boolean(
    selectedProspect?.id
    && profileLoadingId === selectedProspect.id
    && activeProfile?._stub
  );

  useEffect(() => {
    if (!pendingDraftProspectId || !filteredProspects.length) return;
    const match = filteredProspects.find((p) => String(p.id) === String(pendingDraftProspectId));
    if (match) {
      setSelectedProspect(match);
    }
    setPendingDraftProspectId(null);
  }, [pendingDraftProspectId, filteredProspects, setPendingDraftProspectId]);

  const handleOpenWjc = useCallback(() => {
    if (typeof openWorldJuniors === "function") openWorldJuniors();
  }, [openWorldJuniors]);

  const handleBack = useCallback(() => setScreen(SCREENS.HUB), [setScreen]);

  useEffect(() => {
    function onKeyDown(e) {
      if (e.target?.tagName === "INPUT" || e.target?.tagName === "SELECT") return;
      if (e.key === "Escape") {
        if (leadersModalOpen) {
          setLeadersModalOpen(false);
          return;
        }
        if (selectedProspect) {
          setSelectedProspect(null);
          return;
        }
        handleBack();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleBack, selectedProspect, leadersModalOpen]);

  if (loading && !franchiseState) {
    return (
      <div className="game-root">
        <div className="game-canvas">
          <main className="dc-screen dc-screen--loading"><p>Loading draft class…</p></main>
        </div>
      </div>
    );
  }

  return (
    <div className="game-root">
      <div className="game-canvas">
        {transcendentReveal?.phase === "unseal" ? (
          <div className="dk-unseal" role="dialog" aria-label="Transcendent reveal">
            <TranscendentNotepad
              name={transcendentReveal.name}
              headline={transcendentReveal.headline}
              onDone={() => {
                window.sessionStorage.setItem(transcendentReveal.storageKey, "1");
                setTranscendentReveal(null);
              }}
            />
          </div>
        ) : null}
        <main className={`dc-root dk-root dc-screen register-ops${transcendentOnBoard ? " has-transcendent" : ""}`} data-register="ops">
          <TopHeader
            onBack={handleBack}
            dateContext={dateContext}
            franchiseState={franchiseStateForHeader}
            workspace={workspace}
            setWorkspace={setWorkspace}
            onOpenWjc={handleOpenWjc}
            ownedPicks={scoutDesk?.desk?.owned_picks || null}
          />

          <div className={`dk-pane${workspace === "board" ? " is-on" : ""}`} aria-hidden={workspace !== "board"}>
            <ProspectBoardPanelMemo
              prospects={filteredProspects}
              selectedProspectId={selectedProspectId}
              onOpenProspect={openProspect}
              onPrefetchProspect={prefetchProspectProfile}
              scoutingStore={scoutingStore}
              activeBoardView={activeBoardView}
              setActiveBoardView={setActiveBoardView}
              boardSource={boardSource}
              setBoardSource={setBoardSource}
              pyramidMode={pyramidMode}
              setPyramidMode={setPyramidMode}
              showConsensus={showConsensus}
              setShowConsensus={setShowConsensus}
              activeDeployments={activeDeployments}
              onDeployCoverage={handleDeployCoverage}
              deployBusy={deployBusy}
              deployNotice={deployNotice}
              onToggleWatch={toggleProspectWatchlist}
              onBulk={runBulk}
              bulkBusy={bulkBusy}
              bulkNote={bulkNote}
            />
          </div>
          {visitedWs.ops ? (
            <div className={`dk-pane${workspace === "ops" ? " is-on" : ""}`} aria-hidden={workspace !== "ops"}>
              <ScoutingOpsMemo
              prospects={rawProspects}
              scoutingStore={scoutingStore}
              activeDeployments={activeDeployments}
              onDeploy={handleDeployCoverage}
              deployBusy={deployBusy}
              deployNotice={deployNotice}
              onBulk={runBulk}
              bulkBusy={bulkBusy}
              bulkNote={bulkNote}
              onOpenProspect={openProspect}
              franchiseState={franchiseState}
              desk={scoutDesk}
              onAuto={runScoutAuto}
              onObjective={setScoutObjective}
            />
            </div>
          ) : null}
          {visitedWs.stats ? (
            <div className={`dk-pane${workspace === "stats" ? " is-on" : ""}`} aria-hidden={workspace !== "stats"}>
              <StatsWorkspaceMemo
              prospects={filteredProspects}
              dateContext={dateContext}
              leaderMode={leaderMode}
              setLeaderMode={setLeaderMode}
              profilesById={franchiseState?.draft_class_hud?.prospect_profiles_by_id || {}}
              onSelectPlayer={openProspect}
            />
            </div>
          ) : null}

          {visitedWs.future ? (
            <div className={`dk-pane${workspace === "future" ? " is-on" : ""}`} aria-hidden={workspace !== "future"}>
              <FutureClasses />
            </div>
          ) : null}

          <IntelFeed prospects={filteredProspects} />
        </main>

        {selectedProspect ? (
          <ProspectProfileModal
            player={selectedProspect}
            profile={activeProfile}
            profileLoading={profileLoading}
            profileEnriching={profileEnriching}
            meta={getScoutingMeta(scoutingStore, selectedProspect.id)}
            franchiseState={franchiseState}
            allProspects={rawProspects}
            compareIds={compareIds}
            onClose={() => setSelectedProspect(null)}
            onToggleWatchlist={() => toggleProspectWatchlist(selectedProspect.id)}
            onToggleTarget={() => toggleProspectTarget(selectedProspect.id)}
            onToggleDND={() => toggleProspectDnd(selectedProspect.id)}
            onToggleCompare={() => toggleProspectCompare(selectedProspect.id)}
            onAssignScout={(name) => assignProspectScout(selectedProspect.id, name)}
            onRunScoutAction={runDossierScoutAction}
            scoutActionBusy={scoutActionBusy}
            scoutActionNote={scoutActionNote}
            scoutStaff={scoutStaff}
            scoutBudget={scoutBudgetRef.current}
          />
        ) : null}

        {leadersModalOpen ? (
          <LeagueLeadersModal
            prospects={filteredProspects}
            dateContext={dateContext}
            leaderMode={leaderMode}
            setLeaderMode={setLeaderMode}
            profilesById={franchiseState?.draft_class_hud?.prospect_profiles_by_id || {}}
            onClose={() => setLeadersModalOpen(false)}
            onSelectPlayer={(player) => {
              setLeadersModalOpen(false);
              openProspect(player);
            }}
          />
        ) : null}

        {null}
      </div>
    </div>
  );
}
