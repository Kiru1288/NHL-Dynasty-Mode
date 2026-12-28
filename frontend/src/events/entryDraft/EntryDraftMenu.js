import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import {
  acceptEntryDraftTrade,
  completeEntryDraft,
  getDraftProspectProfile,
  getEntryDraftState,
  quoteEntryDraftPickTrade,
  setProspectShortlist,
  simEntryDraftToUserPick,
  tradeForEntryDraftPick,
  startEntryDraft,
  submitCpuDraftPick,
  submitDraftPick,
} from "../../services/franchiseService";
import { getTeamAbbreviation, getTeamLogoSrc } from "../../utils/teamLogos";
import { flagApiUrl, resolveCountryCode } from "../../utils/countryFlags";
import { resolveWjcDossierBlock } from "../../screens/prospectDossierHelpers";
import { buildProspectDossierModel } from "../../components/dossier/prospectDossierModel";
import { DossierCommandSheet, DossierLayoutStyles } from "../../components/dossier/ProspectDossierView";
import {
  formatPick,
  getPlayerName,
  getPlayerPosition,
  pickFranchiseData,
  safeArray,
} from "../shared/eventHelpers";
import { uiPortalTarget } from "../../utils/fluidUiScale";
import DraftRoom, { DraftAsk, PickTrade } from "./DraftRoom";
import {
  ProspectClassContext,
  ProspectVisualStyles,
  useProspectClass,
} from "../../components/dossier/ProspectVisuals";

const PREFIX = "edraft";
const ROUNDS = 7;
const USER_PICK_CLOCK_SECONDS = 300;
const CPU_PICK_CLOCK_SECONDS = 18;
const PICK_TIMEOUT_BONUS_SECONDS = 120;
const PICK_TIMEOUTS_PER_PICK = 1;

const LOADING_COPY = {
  start: "Preparing…",
  cpu: "Advancing pick…",
  simNext: "Advancing pick…",
  simUser: "Simulating to your pick…",
  simRound: "Simulating round…",
  submit: "Submitting selection…",
  complete: "Completing draft…",
};

/* ------------------------------------------------------------------ */
/* Icons — same broadcast glyph register as CalendarScreen / nhlcal    */
/* ------------------------------------------------------------------ */

const ICON_GLYPHS = {
  back: "←",
  next: "▶",
  down: "▾",
  up: "▴",
  search: "⌕",
  close: "✕",
  check: "✓",
  clock: "◷",
  pin: "⌖",
  compare: "⇄",
  trade: "⇄",
  sim: "▶▶",
  step: "▶",
  round: "↻",
  target: "◎",
  shield: "⛨",
  crease: "▭",
  chart: "▤",
  book: "☰",
  alert: "⚠",
  flame: "✦",
  minus: "−",
  plus: "+",
};

const ICON_TONES = {
  check: "gold",
  search: "cyan",
  trade: "cyan",
  chart: "blue",
  shield: "gold",
  book: "blue",
  flame: "gold",
  target: "cyan",
  compare: "cyan",
  clock: "gold",
  sim: "cyan",
  next: "gold",
  pin: "blue",
  alert: "danger",
  crease: "blue",
  round: "cyan",
  step: "cyan",
};

function Icon({ name, size = 14, className = "", tone, well = false }) {
  const glyph = ICON_GLYPHS[name];
  if (!glyph) return null;
  const resolvedTone = tone || ICON_TONES[name] || "neutral";
  if (well) {
    return (
      <span className={`${PREFIX}-icon-well tone-${resolvedTone} ${className}`.trim()} aria-hidden="true">
        <span style={{ fontSize: size }}>{glyph}</span>
      </span>
    );
  }
  return (
    <span
      className={`${PREFIX}-action-icon tone-${resolvedTone} ${className}`.trim()}
      aria-hidden="true"
      style={{ fontSize: size }}
    >
      {glyph}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Data helpers — unchanged contracts with the backend                 */
/* ------------------------------------------------------------------ */

function liveDraftData(franchiseState, eventData) {
  const fromState = pickFranchiseData(franchiseState, {}, ["draft", "offseason.draft"]);
  const fromEvent = pickFranchiseData({}, eventData, ["draft", "offseason.draft"]);
  if (!fromState && !fromEvent) return {};
  if (!fromState) return fromEvent;
  if (!fromEvent) return fromState;
  const stateN = safeArray(fromState.completed_picks || fromState.draft_results).length;
  const eventN = safeArray(fromEvent.completed_picks || fromEvent.draft_results).length;
  if (stateN !== eventN) return stateN > eventN ? fromState : fromEvent;
  const statePick = Number(fromState.overall_pick || 0);
  const eventPick = Number(fromEvent.overall_pick || 0);
  return statePick >= eventPick ? fromState : fromEvent;
}

function seasonLabel(franchiseState) {
  const y = franchiseState?.season_year || franchiseState?.seasonYear;
  return y ? `${y}–${Number(y) + 1}` : "";
}

function draftYearLabel(draft) {
  return draft?.draft_year || draft?.draftYear || "";
}

export function getId(p) {
  return p?.key || p?.prospect_id || p?.player_id || p?.id || `${getPlayerName(p)}-${p?.rank}`;
}

function num(v, fallback = null) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

export function getRank(p) {
  return num(p?.rank ?? p?.final_rank ?? p?.public_rank ?? p?.draft_rank);
}

function getPublicRankAtPick(p) {
  return num(p?.public_rank_at_pick ?? p?.final_rank ?? p?.rank ?? p?.public_rank);
}


export function getTeamRank(p) {
  return num(p?.team_board_rank ?? p?.internal_rank ?? p?.team_rank);
}

function getPickValueDelta(p) {
  const pub = getPublicRankAtPick(p);
  const slot = num(p?.overall_pick);
  if (pub == null || slot == null) return null;
  return slot - pub;
}

function describePickMovement(p) {
  const delta = getPickValueDelta(p);
  if (delta == null) return null;
  const abs = Math.abs(delta);
  if (delta >= 12) return { label: `Fell ${abs} spots`, tone: "steal", tag: "Steal" };
  if (delta >= 5) return { label: `Slid ${abs} spots`, tone: "value", tag: "Value" };
  if (delta <= -15) return { label: `Reached ${abs} early`, tone: "reach", tag: "Reach" };
  if (delta <= -8) return { label: `Taken ${abs} early`, tone: "early", tag: "Early" };
  if (abs <= 4) return { label: "On board", tone: "default", tag: null };
  if (delta > 0) return { label: `Fell ${abs}`, tone: "value", tag: "Value" };
  return { label: `Early by ${abs}`, tone: "early", tag: "Early" };
}

export function getPickDisplayTag(p) {
  const backendLabel = String(p?.selection_label || p?.pick_classification || "").trim();
  const tags = safeArray(p?.pick_tags);
  const labelMap = {
    Steal: "steal",
    Value: "value",
    Expected: "expected",
    Early: "early",
    Reach: "reach",
    "Off Board": "offboard",
    "Off the Board": "offboard",
    BPA: "bpa",
    "Need Fit": "need",
    "Need Pick": "need",
  };
  if (backendLabel && labelMap[backendLabel] !== undefined) {
    return { tag: backendLabel === "Off the Board" ? "Off Board" : backendLabel, tone: labelMap[backendLabel] };
  }
  if (p?.was_off_board || tags.includes("Off Board") || tags.includes("Off the Board")) {
    return { tag: "Off Board", tone: "offboard" };
  }
  if (p?.was_steal || tags.includes("Steal")) return { tag: "Steal", tone: "steal" };
  if (p?.was_value || tags.includes("Value")) return { tag: "Value", tone: "value" };
  if (p?.was_reach || tags.includes("Reach")) return { tag: "Reach", tone: "reach" };
  if (p?.was_early || tags.includes("Early")) return { tag: "Early", tone: "early" };
  if (p?.was_expected || tags.includes("Expected")) return { tag: "Expected", tone: "expected" };
  if (p?.was_bpa || tags.includes("BPA")) return { tag: "BPA", tone: "bpa" };
  if (p?.was_team_need || tags.includes("Need Fit") || tags.includes("Need Pick")) {
    return { tag: "Need", tone: "need" };
  }
  const movement = describePickMovement(p);
  if (movement?.tag) return { tag: movement.tag, tone: movement.tone };
  return { tag: null, tone: "default" };
}

function findProspectRow(pick, pool) {
  const pid = String(pick?.prospect_id || pick?.key || pick?.selected_prospect_id || "");
  const name = String(pick?.prospect_name || pick?.name || "").trim().toLowerCase();
  return safeArray(pool).find((e) => {
    const id = String(e?.key || e?.prospect_id || e?.id || e?.playerId || "");
    if (pid && id && pid === id) return true;
    if (name && String(e?.name || e?.prospect_name || "").trim().toLowerCase() === name) return true;
    return false;
  }) || null;
}

function enrichPickFromBoard(pick, draftOrEntries) {
  if (!pick) return null;
  const isDraft = Boolean(draftOrEntries) && !Array.isArray(draftOrEntries);
  const draft = isDraft ? draftOrEntries : null;
  const fromAvail = draft ? findProspectRow(pick, draft.available_prospects) : null;
  const fromBoard = findProspectRow(
    pick,
    isDraft
      ? (draft.public_draft_board || draft.draft_class_rankings?.entries || [])
      : draftOrEntries
  ) || (draft ? findProspectRow(pick, draft.draft_class_rankings?.entries) : null);

  const juniorTeam =
    pick.junior_team ||
    fromAvail?.junior_team ||
    fromAvail?.dossier?.team ||
    fromAvail?.dossier?.club ||
    fromBoard?.team_name ||
    fromBoard?.team ||
    fromBoard?.dossier?.team;
  const juniorLeague =
    pick.junior_league ||
    fromAvail?.league ||
    fromBoard?.league ||
    fromAvail?.dossier?.league ||
    fromBoard?.dossier?.league ||
    pick.league;
  const ledger =
    (pick.actual_stats && typeof pick.actual_stats === "object" ? pick.actual_stats : null) ||
    (fromAvail?.actual_stats && typeof fromAvail.actual_stats === "object" ? fromAvail.actual_stats : null) ||
    (fromBoard?.actual_stats && typeof fromBoard.actual_stats === "object" ? fromBoard.actual_stats : null);
  const chapters = pick.chapter_profile || fromAvail?.chapter_profile || fromBoard?.chapter_profile;
  const dossier = {
    ...(fromBoard?.dossier || {}),
    ...(fromAvail?.dossier || {}),
    ...(pick.dossier || {}),
  };

  const merged = {
    ...(fromBoard || {}),
    ...(fromAvail || {}),
    ...pick,
    name: pick.name || pick.prospect_name || fromAvail?.name || fromBoard?.name,
    prospect_name: pick.prospect_name || pick.name || fromAvail?.name || fromBoard?.name,
    junior_team: juniorTeam,
    junior_league: juniorLeague,
    club: juniorTeam,
    nhl_team_name: pick.overall_pick != null ? pick.team_name : pick.nhl_team_name,
  };
  if (Object.keys(dossier).length) merged.dossier = dossier;
  if (chapters) merged.chapter_profile = chapters;
  if (ledger) {
    merged.actual_stats = ledger;
    for (const key of ["gp", "games_played", "goals", "assists", "points", "ppg", "wins", "save_pct", "gaa", "shutouts"]) {
      if (ledger[key] != null && ledger[key] !== "") merged[key] = ledger[key];
    }
  } else {
    for (const key of ["gp", "games_played", "goals", "assists", "points", "ppg"]) {
      const boardVal = fromAvail?.[key] ?? fromBoard?.[key];
      if ((merged[key] == null || Number(merged[key]) === 0) && boardVal != null && Number(boardVal) !== 0) {
        merged[key] = boardVal;
      }
    }
  }
  return merged;
}

function takeFilled(...vals) {
  for (const v of vals) {
    if (v == null || v === "") continue;
    return v;
  }
  return null;
}

function applyProspectProfile(pick, profile) {
  if (!pick) return null;
  if (!profile || typeof profile !== "object") return pick;
  const stats = profile.stats && typeof profile.stats === "object" ? profile.stats : {};
  const chapters = profile.chapter_profile || pick.chapter_profile;
  const chapterMap = (chapters && typeof chapters === "object" && chapters.chapters) || {};
  const takeStat = (...vals) => {
    const present = vals.filter((v) => v != null && v !== "");
    const nonzero = present.find((v) => Number(v) !== 0);
    return nonzero != null ? nonzero : (present[0] ?? null);
  };
  return {
    ...pick,
    dossier: { ...(pick.dossier || {}), ...profile },
    name: takeFilled(pick.name, pick.prospect_name, profile.name, profile.fullName),
    prospect_name: takeFilled(pick.prospect_name, pick.name, profile.name, profile.fullName),
    first_name: takeFilled(pick.first_name, profile.firstName, profile.first_name),
    last_name: takeFilled(pick.last_name, profile.lastName, profile.last_name),
    age: takeFilled(pick.age, profile.age),
    height: takeFilled(pick.height, profile.heightDisplay, profile.height),
    weight: takeFilled(pick.weight, profile.weight),
    handedness: takeFilled(pick.handedness, profile.handedness),
    shoots: takeFilled(pick.shoots, pick.handedness, profile.handedness),
    nationality: takeFilled(pick.nationality, profile.nationality),
    country_code: takeFilled(pick.country_code, profile.country_code, profile.countryCode),
    junior_team: takeFilled(pick.junior_team, profile.team, profile.club, profile.currentClub),
    junior_league: takeFilled(pick.junior_league, profile.league, profile.league_display, profile.league_parent),
    club: takeFilled(pick.club, pick.junior_team, profile.club, profile.team),
    chapter_profile: chapters,
    offence: takeFilled(pick.offence, chapterMap.offence),
    defence: takeFilled(pick.defence, chapterMap.defence, chapterMap.defense),
    character: takeFilled(pick.character, pick.character_score, chapterMap.character),
    mental: takeFilled(pick.mental, chapterMap.mental),
    transition: takeFilled(pick.transition, chapterMap.transition),
    physical: takeFilled(pick.physical, chapterMap.physical),
    glove: takeFilled(pick.glove, chapterMap.glove),
    blocker: takeFilled(pick.blocker, chapterMap.blocker),
    stick: takeFilled(pick.stick, chapterMap.stick),
    actual_stats: (pick.actual_stats && Number(pick.actual_stats.gp || pick.actual_stats.games) > 0)
      ? pick.actual_stats
      : {
          gp: stats.games ?? stats.gp,
          games: stats.games ?? stats.gp,
          games_played: stats.games ?? stats.gp,
          goals: stats.goals,
          assists: stats.assists,
          points: stats.points,
          ppg: stats.ppg,
        },
    gp: takeStat(pick.gp, stats.games, stats.gp),
    goals: takeStat(pick.goals, stats.goals),
    assists: takeStat(pick.assists, stats.assists),
    points: takeStat(pick.points, stats.points),
    ppg: takeFilled(pick.ppg, stats.ppg),
    analytics: pick.analytics || profile.analytics || stats.analytics,
    wjc_stats: pick.wjc_stats || profile.wjcStats || profile.wjcPerformance,
  };
}

export function useProspectFile(pick, revision) {
  const pid = String(pick?.prospect_id || pick?.key || pick?.selected_prospect_id || pick?.playerId || "");
  const [profile, setProfile] = useState(null);
  useEffect(() => {
    if (!pid) {
      setProfile(null);
      return undefined;
    }
    let live = true;
    getDraftProspectProfile(pid, { prospectRevision: revision })
      .then((loaded) => {
        if (live) setProfile(loaded);
      })
      .catch(() => {
        if (live) setProfile(null);
      });
    return () => {
      live = false;
    };
  }, [pid, revision]);
  return applyProspectProfile(pick, profile);
}

function getConfidence(p) {
  const raw = p?.scouting_confidence ?? p?.confidence ?? p?.scout_confidence;
  if (raw == null || raw === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function getConfidenceRange(p) {
  const lo = num(p?.confidence_low ?? p?.scouting_confidence_low);
  const hi = num(p?.confidence_high ?? p?.scouting_confidence_high);
  if (lo != null && hi != null) return [lo, hi];
  return null;
}


function getDefiningTrait(p) {
  if (!p) return null;
  const dossier = p.dossier || {};
  const v =
    dossier?.player_comparison?.archetype ||
    p.projected_role ||
    p.expected_role ||
    p.rights_card?.expected_role ||
    p.scouting_trait ||
    p.player_type ||
    p.archetype ||
    p.style;
  return v ? String(v) : null;
}

function getScoutedPotentialLabel(p) {
  if (!p) return null;
  const d = p.dossier?.potential_range || p.potential_range;
  if (d && typeof d === "object" && !Array.isArray(d) && d.low != null && d.high != null) {
    return `${Math.round(d.low)}–${Math.round(d.high)}`;
  }
  const range = safeArray(p.scouted_potential_range || (Array.isArray(d) ? d : null));
  if (range.length >= 2 && Number.isFinite(Number(range[0])) && Number.isFinite(Number(range[1]))) {
    return `${Math.round(range[0])}–${Math.round(range[1])}`;
  }
  if (p.scouted_potential != null && p.scouted_potential !== "") return String(p.scouted_potential);
  if (p.potential_label) return String(p.potential_label);
  if (p.potential_tier) return String(p.potential_tier);
  return null;
}

function formatNhlArrivalEta(p) {
  const etaObj = p?.dossier?.eta;
  if (etaObj && typeof etaObj === "object") {
    if (etaObj.years === 0 || String(etaObj.label || "").toLowerCase() === "now") return "NHL Ready / Now";
    if (etaObj.years != null) return `${Math.round(Number(etaObj.years))} Years Away`;
    if (etaObj.label) return String(etaObj.label);
  }
  const years = Number(p?.nhl_eta_years ?? p?.nhl_eta ?? p?.rights_card?.eta);
  if (Number.isFinite(years)) return years <= 0 ? "NHL Ready / Now" : `${Math.round(years)} Years Away`;
  if (p?.nhl_eta_label) return String(p.nhl_eta_label);
  return null;
}


export function isPhilosophyNeedLabel(label) {
  const s = String(label || "").toLowerCase();
  if (s.includes("upside") || s.includes("philosophy") || s.includes("bpa")) return true;
  if (s.includes("high") && s.includes("swing")) return true;
  return false;
}



function getBackendWhyWorks(p) {
  return p?.why_pick_makes_sense || p?.why_this_pick_makes_sense || null;
}

function getBackendWhyFails(p) {
  return p?.why_pick_could_fail || p?.bust_reason || null;
}


function teamAbbrev(teamId, teamName) {
  return (
    getTeamAbbreviation({ team_id: teamId, name: teamName, id: teamId }) ||
    String(teamName || teamId || "").slice(0, 3).toUpperCase()
  );
}

function roundInt(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.round(n) : null;
}

function formatOvrRange(low, high) {
  const lo = roundInt(low);
  const hi = roundInt(high);
  if (lo == null && hi == null) return null;
  if (lo != null && hi != null) return lo === hi ? `${lo}` : `${lo}–${hi}`;
  return lo != null ? `${lo}` : `${hi}`;
}

export function resolveCurrentOvrLabel(p) {
  if (!p) return null;
  if (p.ability_revealed && p.drafted_overall != null) return `${roundInt(p.drafted_overall)}`;
  const scoutPct = num(p.scouted_percentage ?? (p.dossier?.dedicatedScoutFile ? 72 : null));
  const exactFile = Boolean(p.ability_revealed) || (scoutPct != null && scoutPct >= 92);
  if (exactFile) {
    const exact = roundInt(p.drafted_overall ?? p.true_ovr ?? p.overall ?? p.current_ovr_estimate);
    if (exact != null) return `${exact}`;
  }
  const lo = roundInt(
    (Array.isArray(p.current_ovr_range) ? p.current_ovr_range[0] : null) ??
    p.dossier?.overallRangeLow ??
    p.dossier?.now_range?.low ??
    p.public_ovr_low
  );
  const hi = roundInt(
    (Array.isArray(p.current_ovr_range) ? p.current_ovr_range[1] : null) ??
    p.dossier?.overallRangeHigh ??
    p.dossier?.now_range?.high ??
    p.public_ovr_high
  );
  if (lo != null || hi != null) return formatOvrRange(lo, hi);
  const est = roundInt(p.scouted_overall_estimate ?? p.current_ovr_estimate);
  return est != null ? `${est}` : null;
}

export function resolvePotentialOvrLabel(p) {
  if (!p) return null;
  if (p.ceiling_hidden || p.dossier?.ceilingHidden || p.dossier?.peak_range?.hidden) return null;
  if (p.ability_revealed && p.drafted_potential != null) return `${roundInt(p.drafted_potential)}`;
  const lo = roundInt(
    p.dossier?.scoutedPotentialLow ??
    p.dossier?.peak_range?.low ??
    p.potential_range?.low ??
    (Array.isArray(p.scouted_potential_range) ? p.scouted_potential_range[0] : null)
  );
  let hi = roundInt(
    p.dossier?.scoutedPotentialHigh ??
    p.dossier?.peak_range?.high ??
    p.potential_range?.high ??
    (Array.isArray(p.scouted_potential_range) ? p.scouted_potential_range[1] : null)
  );
  const rank = getRank(p);
  const maxSpan = rank != null && rank <= 10 ? 6 : rank != null && rank <= 32 ? 5 : rank != null && rank <= 64 ? 4 : 3;
  // Only a real scouting file earns a tight ceiling range; a thin file keeps its
  // full spread (clamping it made every prospect look fully scouted).
  const filePct = num(p.scouted_percentage) ?? 0;
  if (filePct >= 72 && hi != null && lo != null && hi - lo > maxSpan) hi = lo + maxSpan;
  const label = formatOvrRange(lo, hi);
  if (label) return label;
  return getScoutedPotentialLabel(p);
}

/** First `count` sentences of a scouting paragraph (the dossier was a wall of text). */
function resolveProductionStats(prospect, dossierStats = {}) {
  const src = dossierStats && typeof dossierStats === "object" ? dossierStats : {};
  const actual = prospect?.actual_stats && typeof prospect.actual_stats === "object" ? prospect.actual_stats : {};
  const season = prospect?.season_stats && typeof prospect.season_stats === "object" ? prospect.season_stats : {};
  const projected = prospect?.projected_stats && typeof prospect.projected_stats === "object" ? prospect.projected_stats : {};
  const pickStat = (...vals) => {
    const present = [];
    for (const v of vals) {
      if (v == null || v === "") continue;
      const n = Number(v);
      if (!Number.isFinite(n)) continue;
      present.push(n);
    }
    if (!present.length) return null;
    const nonzero = present.find((n) => n !== 0);
    return roundInt(nonzero != null ? nonzero : present[0]);
  };
  const games = pickStat(
    actual.gp,
    actual.games,
    actual.games_played,
    src.games,
    src.gp,
    season.gp,
    season.games_played,
    projected.gp,
    projected.projected_gp,
    prospect?.gp,
    prospect?.games_played,
  );
  const goals = pickStat(actual.goals, src.goals, season.goals, projected.goals, projected.projected_goals, prospect?.goals);
  const assists = pickStat(actual.assists, src.assists, season.assists, projected.assists, projected.projected_assists, prospect?.assists);
  const points = pickStat(actual.points, src.points, season.points, projected.points, projected.projected_points, prospect?.points) ?? (
    goals != null && assists != null ? goals + assists : null
  );
  const ppgRaw = actual.ppg ?? actual.points_per_game ?? src.ppg ?? season.ppg ?? projected.ppg ?? projected.projected_ppg ?? prospect?.ppg ?? prospect?.points_per_game;
  const ppg = ppgRaw != null
    ? Number(ppgRaw)
    : (games > 0 && points != null ? points / games : null);
  return {
    games,
    goals,
    assists,
    points,
    ppg: Number.isFinite(ppg) ? ppg : null,
    primary: pickStat(actual.primary_points, src.primary_points, prospect?.primary_points),
    savePct: actual.save_pct ?? src.save_pct ?? season.save_pct ?? prospect?.save_pct,
    gaa: actual.gaa ?? src.gaa ?? season.gaa ?? prospect?.gaa,
    shutouts: pickStat(actual.shutouts, src.shutouts, prospect?.shutouts),
    wins: pickStat(actual.wins, src.wins, prospect?.wins),
  };
}

function formatStatCell(label, value) {
  if (value == null || value === "") return null;
  if (label === "SV%") {
    const n = Number(value);
    if (!Number.isFinite(n)) return null;
    const frac = n > 1 ? n / 100 : n;
    return frac.toFixed(3).replace(/^0/, "");
  }
  if (label === "GAA" || label === "P/GP") {
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(1) : null;
  }
  return String(roundInt(value) ?? value);
}

export function needLabel(n) {
  return n?.category || n?.position || n?.need || n?.label || null;
}

function scoutedOvrLabel(p) {
  if (!p) return null;
  const lo = roundInt(
    p.scouted_overall_estimate ??
    p.current_ovr_estimate ??
    p.floor_grade ??
    (Array.isArray(p.current_ovr_range) ? p.current_ovr_range[0] : null)
  );
  const hi = roundInt(
    p.dossier?.overallRangeHigh ??
    (Array.isArray(p.current_ovr_range) ? p.current_ovr_range[1] : null)
  );
  if (lo != null && hi != null && lo !== hi) return `${lo}–${hi}`;
  if (lo != null) return `${lo}`;
  if (hi != null) return `${hi}`;
  return null;
}

function revealedOvrValue(p) {
  return roundInt(p?.drafted_overall ?? p?.true_ovr ?? p?.overall);
}

function isGoalie(p) {
  return String(getPlayerPosition(p) || "").toUpperCase() === "G";
}

function buildDraftGrade(userPicks) {
  const picks = safeArray(userPicks);
  if (!picks.length) return null;
  let score = 75;
  for (const p of picks) {
    if (p.pick_classification === "Steal" || p.was_steal) score += 5;
    if (p.pick_classification === "Reach" || p.was_reach) score -= 5;
    if (p.pick_classification === "BPA") score += 3;
    if (p.pick_classification === "Need Pick") score += 2;
    if (p.pick_classification === "Goalie Gamble") score -= 2;
  }
  score = Math.max(0, Math.min(100, score));
  if (score >= 94) return "A+";
  if (score >= 90) return "A";
  if (score >= 86) return "A-";
  if (score >= 82) return "B+";
  if (score >= 78) return "B";
  if (score >= 74) return "B-";
  if (score >= 70) return "C+";
  if (score >= 65) return "C";
  if (score >= 60) return "C-";
  if (score >= 50) return "D";
  return "F";
}

function pubDelta(pick) {
  let d = pick?.public_rank_delta;
  if (d == null) d = pick?.public_board_delta;
  if (d == null) {
    const o = Number(pick?.overall_pick || 0);
    const f = Number(pick?.final_rank || 0);
    d = o && f ? o - f : null;
  }
  return d == null || Number.isNaN(Number(d)) ? null : Math.round(Number(d));
}

function fmtSigned(v, digits = 0) {
  if (v == null || Number.isNaN(Number(v))) return null;
  const n = Number(v);
  const s = digits ? n.toFixed(digits) : String(Math.round(n));
  return n > 0 ? `+${s}` : s;
}

function recapVerdict(pick) {
  const delta = pubDelta(pick);
  if (delta == null) return null;
  const label = delta >= 10 ? "VALUE" : delta <= -10 ? "REACH" : "EXPECTED";
  const tone = label === "VALUE" ? "value" : label === "REACH" ? "reach" : "expected";
  const shown = delta > 0 ? `+${delta}` : delta < 0 ? `−${Math.abs(delta)}` : "0";
  return { label, tone, text: `${label} ${shown}` };
}

function projectionLeagueLabel(p) {
  const raw = p?.development_path || p?.rights_card?.development_path || p?.dossier?.development_path;
  if (raw == null || String(raw).trim() === "") return null;
  return String(raw).trim();
}

function isStealOrReachLine(text) {
  return /\b(steal|steals|reach|reaches)\b/i.test(String(text || ""));
}

const SCOUTED_NOTE = "Public rank is the consensus board at the moment of selection. Scouted OVR is the fogged pre-draft band; revealed OVR is the true ability unlocked once the player is off the board.";

function potVal(p) {
  const v = p?.drafted_potential ?? p?.ceiling_grade ?? p?.potential_score;
  if (v != null && !Number.isNaN(Number(v))) return Math.round(Number(v));
  return p?.potential_grade || "—";
}

/* ------------------------------------------------------------------ */
/* Stylesheet                                                          */
/* ------------------------------------------------------------------ */



/* ------------------------------------------------------------------ */
/* Small presentational pieces                                         */
/* ------------------------------------------------------------------ */

/* ---------- QoL helpers shared by the board, war room and log ---------- */
export function posGroupOf(pos) {
  const p = String(pos || "").toUpperCase();
  if (p === "LW" || p === "RW" || p === "W") return "W";
  if (p === "LD" || p === "RD") return "D";
  return p;
}
/** Team-need positions as groups (C / W / D / G) from draft.team_needs. */
export function needGroups(needs) {
  const out = new Set();
  safeArray(needs).forEach((n) => {
    const label = String(typeof n === "string" ? n : n?.position || n?.pos || n?.label || n?.need || "").toUpperCase();
    if (/GOAL|\bG\b/.test(label)) out.add("G");
    if (/DEF|\bD\b|LD|RD/.test(label)) out.add("D");
    if (/CENT|\bC\b/.test(label)) out.add("C");
    if (/WING|\bW\b|LW|RW/.test(label)) out.add("W");
  });
  return out;
}
/** How far a prospect has slid past his public board slot. */
export function fellBy(p, overallNow) {
  const rank = getRank(p);
  const now = Number(overallNow || 0);
  return rank != null && now ? now - rank : 0;
}
export function isStarred(p, overrides) {
  const id = String(getId(p) || "");
  if (overrides && Object.prototype.hasOwnProperty.call(overrides, id)) return Boolean(overrides[id]);
  return Boolean(p?.watchlist || p?.target);
}

function ProspectFlag({ country, code, width = 18 }) {
  const iso = resolveCountryCode(code || country);
  const src = iso ? `https://flagcdn.com/w160/${iso.toLowerCase()}.png` : flagApiUrl(code || country, 32);
  if (!src) return <span className={`${PREFIX}-flag`} aria-hidden="true" />;
  return (
    <img
      className={`${PREFIX}-flag`}
      src={src}
      alt={iso ? `${iso} flag` : ""}
      style={{ width, height: Math.round(width * 0.72) }}
      loading="lazy"
      onError={(e) => { e.currentTarget.style.visibility = "hidden"; }}
    />
  );
}

function PickBadge({ tag, tone, className = "" }) {
  if (!tag) return null;
  return <span className={`${PREFIX}-text-pop ${PREFIX}-tag tone-${tone || "default"}${className ? ` ${className}` : ""}`}>{tag}</span>;
}

/* ───────────── Hero: the one thing that matters right now ─────────────
   Who's on the clock, what just happened (or your best options when it's
   your pick), how far away your next pick is, and the main actions. */
/* ---------------------------------------------------------------------------
   Draft film: the night as a reel of film cards. Every pick lands as a new
   frame at the bottom and the reel rolls up. The live frame is "on the clock".
   --------------------------------------------------------------------------- */
export function formatPickClockSeconds(totalSeconds) {
  const s = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function useDraftPickClock(overallPick, draftDone, clockEnabled, isUserPick, clockPaused, onExpired) {
  const duration = isUserPick ? USER_PICK_CLOCK_SECONDS : CPU_PICK_CLOCK_SECONDS;
  const [secondsLeft, setSecondsLeft] = useState(duration);
  const [timeoutsUsed, setTimeoutsUsed] = useState(0);
  const endsAtRef = useRef(null);
  const expiredRef = useRef(false);
  const pausedRef = useRef(false);
  const onExpiredRef = useRef(onExpired);
  // The clock belongs to one pick. Until it is reset for the new pick, an old
  // expired clock must not fire (it used to spend your pick the moment you were up).
  const clockForRef = useRef(null);
  const pickRef = useRef(null);
  pickRef.current = `${overallPick}:${Boolean(isUserPick)}`;
  onExpiredRef.current = onExpired;
  pausedRef.current = Boolean(clockPaused);

  useEffect(() => {
    if (draftDone || !clockEnabled || overallPick == null || overallPick === "") {
      setSecondsLeft(duration);
      setTimeoutsUsed(0);
      endsAtRef.current = null;
      expiredRef.current = false;
      return undefined;
    }
    setSecondsLeft(duration);
    setTimeoutsUsed(0);
    expiredRef.current = false;
    endsAtRef.current = Date.now() + duration * 1000;
    clockForRef.current = `${overallPick}:${Boolean(isUserPick)}`;
    const tick = () => {
      if (!endsAtRef.current || clockForRef.current !== pickRef.current) return;
      if (pausedRef.current) { endsAtRef.current += 250; return; } // a question on screen stops the clock
      const left = Math.max(0, Math.ceil((endsAtRef.current - Date.now()) / 1000));
      setSecondsLeft(left);
      if (left <= 0) {
        const handled = onExpiredRef.current?.();
        if (handled !== false) expiredRef.current = true;
      }
    };
    tick();
    const id = window.setInterval(tick, 250);
    return () => window.clearInterval(id);
  }, [overallPick, draftDone, clockEnabled, isUserPick, duration]);

  const callTimeout = useCallback(() => {
    if (!isUserPick || timeoutsUsed >= PICK_TIMEOUTS_PER_PICK || !endsAtRef.current) return false;
    endsAtRef.current += PICK_TIMEOUT_BONUS_SECONDS * 1000;
    setTimeoutsUsed((n) => n + 1);
    const left = Math.max(0, Math.ceil((endsAtRef.current - Date.now()) / 1000));
    setSecondsLeft(left);
    if (left > 0) expiredRef.current = false;
    return true;
  }, [isUserPick, timeoutsUsed]);

  const canTimeout = isUserPick && clockEnabled && !draftDone && timeoutsUsed < PICK_TIMEOUTS_PER_PICK;

  return { secondsLeft, timeoutsUsed, callTimeout, canTimeout };
}

function PickClockDisplay({
  secondsLeft,
  isUserPick,
  draftDone,
  clockEnabled,
  clockTeamLabel,
  loading,
  canTimeout,
  onTimeout,
}) {
  if (draftDone || !clockEnabled) return null;
  const duration = isUserPick ? USER_PICK_CLOCK_SECONDS : CPU_PICK_CLOCK_SECONDS;
  const urgent = isUserPick ? secondsLeft <= 60 : secondsLeft <= 5;
  const label = formatPickClockSeconds(secondsLeft);
  const pct = Math.max(0, Math.min(1, (Number(secondsLeft) || 0) / Math.max(1, duration)));
  const tone = pct > 0.5 ? "#2fc25b" : pct > 0.2 ? "#ffcf1f" : "#ee3b2f";
  const timerLabel = isUserPick ? "Your pick" : `${clockTeamLabel || "Team"} on the clock`;
  return (
    <div className={`${PREFIX}-clock${isUserPick ? " is-user" : " is-cpu"}${urgent ? " is-urgent" : ""}`}>
      <div
        className={`${PREFIX}-clock-ring`}
        style={{ background: `conic-gradient(${tone} ${pct * 360}deg, #2b2550 0deg)` }}
        role="timer"
        aria-live="polite"
        aria-label={`${timerLabel} ${label} remaining`}
      >
        <span className={`${PREFIX}-clock-face`}>
          <b className={`${PREFIX}-tabular`}>{label}</b>
        </span>
      </div>
      <div className={`${PREFIX}-clock-text`}>
        <em>{timerLabel}</em>
        <span>{isUserPick ? "Make your selection" : "CPU deciding"}</span>
        {isUserPick ? (
          <button
            type="button"
            className={`${PREFIX}-clock-timeout`}
            disabled={loading || !canTimeout}
            onClick={onTimeout}
            title={canTimeout ? "Add two minutes (one timeout per pick)" : "Timeout already used this pick"}
          >
            {canTimeout ? "Timeout +2:00" : "Timeout used"}
          </button>
        ) : null}
      </div>
    </div>
  );
}

function SectionHead({ title, meta, icon, tone }) {
  const metaNode = meta == null || meta === ""
    ? null
    : typeof meta === "string"
      ? <em>{meta}</em>
      : <span className={`${PREFIX}-sec-meta`}>{meta}</span>;
  return (
    <div className={`${PREFIX}-sec-head`}>
      {icon ? <Icon name={icon} size={13} tone={tone || ICON_TONES[icon]} /> : null}
      <h4>{title}</h4>
      {metaNode}
    </div>
  );
}

function resolveAvailableProspect(selected, available) {
  const rows = safeArray(available);
  if (!rows.length) return null;
  if (selected) {
    const sid = getId(selected);
    const match = rows.find((p) => getId(p) === sid);
    if (match) return match;
  }
  return rows[0];
}

/* ------------------------------------------------------------------ */
/* Command bar + on-deck rail                                          */
/* ------------------------------------------------------------------ */

function CommandBar({
  franchiseState,
  draft,
  currentRound,
  overallNow,
  completedCount,
  totalPicks,
  draftDone,
  isUserPick,
  pickSecondsLeft,
  clockEnabled,
  clockTeamLabel,
  canPickTimeout,
  onPickTimeout,
  clockLoading,
  onBack,
}) {
  const progress = totalPicks ? Math.min(100, (completedCount / totalPicks) * 100) : 0;
  return (
    <header className={`${PREFIX}-command`}>
      <div className={`${PREFIX}-command-left`}>
        <button type="button" className={`${PREFIX}-back`} onClick={onBack}>
          ◀ Hub
        </button>
        <div className={`${PREFIX}-plate`} aria-hidden="true">
          <span>ENTRY</span>
          <b>DRAFT</b>
        </div>
        <div className={`${PREFIX}-titles`}>
          {/* The "ENTRY DRAFT" plate is decorative (aria-hidden), so the heading names the event itself. */}
          <h1 aria-label={`${draftYearLabel(draft) ? `${draftYearLabel(draft)} ` : ""}Entry Draft`}>{draftYearLabel(draft) || "NHL Entry Draft"}</h1>
          <p>{[seasonLabel(franchiseState), draft?.location].filter(Boolean).join(" · ")}</p>
        </div>
      </div>

      <div className={`${PREFIX}-command-mid`}>
        <div className={`${PREFIX}-roundbar`}>
          <span className={`${PREFIX}-roundbar-round`}>
            {draftDone ? "Draft complete" : <>Round <b>{Math.min(currentRound, ROUNDS)}</b> of {ROUNDS}</>}
          </span>
          <span className={`${PREFIX}-roundbar-track`}><i style={{ width: `${progress}%` }} /></span>
          <span className={`${PREFIX}-roundbar-count ${PREFIX}-tabular`}>
            {draftDone ? `${completedCount} picks` : <>Pick <b>#{overallNow || "—"}</b> · {completedCount}/{totalPicks}</>}
          </span>
        </div>
        {isUserPick && !draftDone ? <p className={`${PREFIX}-phase`}>You're on the clock</p> : null}
      </div>

      <div className={`${PREFIX}-command-right`}>
        <PickClockDisplay
          secondsLeft={pickSecondsLeft}
          isUserPick={isUserPick}
          draftDone={draftDone}
          clockEnabled={clockEnabled}
          clockTeamLabel={clockTeamLabel}
          loading={clockLoading}
          canTimeout={canPickTimeout}
          onTimeout={onPickTimeout}
        />
      </div>
    </header>
  );
}

/* ------------------------------------------------------------------ */
/* Left pane — draft log + floor buzz                                  */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Right pane — best available board                                   */
/* ------------------------------------------------------------------ */

/* ───────────── War room desk: the centre of the floor ─────────────
   Pinned scouting cards for the best players left, a draft-trend whiteboard and
   room chatter, all derived from data already on the screen (no extra requests). */
function CompletedDossier({ pick, draft, extra, onClose, revision }) {
  const seeded = useMemo(() => enrichPickFromBoard(pick, draft) || pick, [pick, draft]);
  const prospect = useProspectFile(seeded, revision);
  if (!pick) return null;
  return (
    <DossierPopup
      prospect={prospect || seeded}
      currentPickOverall={pick.overall_pick}
      extra={extra}
      onClose={onClose}
    />
  );
}

function DossierPopup({
  prospect,
  currentPickOverall,
  onClose,
  extra,
  stacked = false,
  isUserPick = false,
  loading = false,
  onDraft,
}) {
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  if (!prospect) return null;
  return createPortal(
    <div
      className={`${PREFIX}-scrim is-dock${stacked ? " is-stack" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="Prospect file"
      onClick={onClose}
    >
      <div className={`${PREFIX}-sheet ${PREFIX}-sheet--dossier`} onClick={(e) => e.stopPropagation()}>
        <header className={`${PREFIX}-sheet-head`}>
          <div>
            <h2>Prospect file</h2>
            {prospect.overall_pick != null ? (
              <p>
                {[
                  prospect.nhl_team_name || prospect.team_name,
                  formatPick(prospect.overall_pick),
                ].filter(Boolean).join(" · ")}
              </p>
            ) : null}
          </div>
          <button type="button" className="nhlcal-advance-button-secondary edraft-sheet-close" onClick={onClose}>
            <Icon name="close" size={12} /> {stacked ? "Back to board" : "Close"}
          </button>
        </header>
        <div className={`${PREFIX}-sheet-body`}>
          {extra || null}
          <StageDossier prospect={prospect} currentPickOverall={currentPickOverall} />
        </div>
        {isUserPick && onDraft ? (
          <footer className={`${PREFIX}-sheet-foot`}>
            <button
              type="button"
              className="nhlcal-advance-button"
              disabled={loading}
              onClick={() => onDraft(prospect)}
            >
              <Icon name="check" size={12} />
              {loading ? LOADING_COPY.submit : `Draft ${getPlayerName(prospect)}`}
            </button>
          </footer>
        ) : null}
      </div>
    </div>,
    uiPortalTarget()
  );
}

/* ------------------------------------------------------------------ */
/* Centre stage — scouting dossier (position aware)                    */
/* ------------------------------------------------------------------ */


function StageDossier({
  prospect,
  currentPickOverall,
  onFullReport,
  onShortlist,
  onPin,
  shortlisted,
  pinned,
}) {
  const classPool = useProspectClass();
  if (!prospect) {
    return (
      <div className={`${PREFIX}-dossier-blank`}>
        <strong>No prospect selected</strong>
        <p className={`${PREFIX}-muted`}>Pick a name off the board or click a pick in the draft log.</p>
      </div>
    );
  }

  const d = prospect.dossier || {};
  const goalie = isGoalie(prospect);
  const drafted = prospect.overall_pick != null;
  const name = prospect.prospect_name || getPlayerName(prospect);
  const pos = getPlayerPosition(prospect);
  const nationality = d.nationality || prospect.nationality || prospect.country || null;
  const natCode = d.country_code || prospect.country_code || prospect.nat || prospect.nationality_code || nationality;
  const league = prospect.junior_league || d.league || prospect.league || prospect.league_name || null;
  const nhlClub = prospect.nhl_team_name || (drafted ? prospect.team_name : null);
  const club = prospect.junior_team || d.team || d.club || d.currentClub || (!drafted ? (prospect.team_name || prospect.team) : null);
  const ageRaw = prospect.age ?? d.age;
  const shoots = prospect.handedness || prospect.shoots || prospect.shot_side || prospect.catches || d.handedness || null;
  const height = prospect.height || d.height || d.heightDisplay || null;
  const weight = (prospect.weight || d.weight) ? `${roundInt(prospect.weight || d.weight)} lb` : null;

  const pub = getRank(prospect);
  const dossierModel = buildProspectDossierModel(prospect, d, {
    allProspects: classPool,
    userScoutPct: num(prospect.scouted_percentage ?? prospect.dedicatedScoutingPct ?? d.userScoutPct) ?? 0,
  });

  const archetypeObj = d.archetype && typeof d.archetype === "object" ? d.archetype : null;
  const archetype = archetypeObj?.label || d.player_comparison?.archetype || getDefiningTrait(prospect) || null;
  const archetypeBlurb = archetypeObj?.blurb || d.micro_summary || null;
  const playStyle = d.play_style_block?.label || d.playStyle || d.play_style || null;
  const etaLabel = (d.eta && typeof d.eta === "object" ? d.eta.label : d.eta) || d.estimatedNhlArrival || null;
  const scoutReport = d.scout_report || d.micro_summary || prospect.storyline || null;
  const projectionNotes = safeArray(d.projectionNotes || d.projection_notes)
    .map((n) => (typeof n === "string" ? n : n?.text || n?.note || ""))
    .filter((n) => String(n).trim())
    .slice(0, 3);
  const character = d.character_read || null;
  const comparison = d.player_comparison && typeof d.player_comparison === "object" ? d.player_comparison : null;
  const rights = prospect.rights_card && typeof prospect.rights_card === "object" ? prospect.rights_card : {};
  const wjcBlock = resolveWjcDossierBlock({ ...d, wjcStats: d.wjcStats || d.wjcPerformance || prospect.wjc_stats }, goalie);
  const playoff = d.playoffStats && Number(d.playoffStats.games) > 0 ? d.playoffStats : null;
  const { tag: pickTag, tone: pickTone } = drafted ? getPickDisplayTag(prospect) : { tag: null, tone: "default" };
  const prod = resolveProductionStats(prospect, d.stats);
  const hasBox = prod.games != null && Number(prod.games) > 0;

  const reachDelta = pub != null && currentPickOverall != null ? currentPickOverall - pub : null;
  const identityLine = [
    pos,
    ageRaw != null ? `Age ${roundInt(ageRaw) ?? ageRaw}` : null,
    shoots ? `${shoots}${goalie ? " catch" : " shot"}` : null,
    height,
    weight,
    nationality,
  ].filter(Boolean).join(" · ");

  const showActions = onShortlist || onPin || onFullReport;
  const slotNote = pickTag
    || (reachDelta == null ? null : reachDelta > 0 ? `Fell ${reachDelta}` : reachDelta < 0 ? `Reach ${Math.abs(reachDelta)}` : "On board");

  const productionLine = !hasBox ? null : goalie
    ? {
        line: [
          prod.savePct != null ? `${formatStatCell("SV%", prod.savePct)} SV%` : null,
          prod.gaa != null ? `${formatStatCell("GAA", prod.gaa)} GAA` : null,
        ].filter(Boolean).join(" · ") || `${prod.games} GP`,
        context: [`${prod.games} GP`, prod.wins != null ? `${prod.wins} W` : null, prod.shutouts ? `${prod.shutouts} SO` : null, league]
          .filter(Boolean).join(" · "),
      }
    : {
        line: `${prod.goals ?? 0}G–${prod.assists ?? 0}A–${prod.points ?? 0}P${prod.ppg != null ? ` · ${Number(prod.ppg).toFixed(2)} P/GP` : ""}`,
        context: [`${prod.games} GP`, league, d.stats?.sampleNote && !/\bGP sample\b/i.test(d.stats.sampleNote) ? d.stats.sampleNote : null]
          .filter(Boolean).join(" · "),
      };
  const rightsLine = [
    rights.expected_role,
    rights.returning_to || rights.development_path || null,
    rights.rights_status,
    rights.elc_decision ? `ELC ${String(rights.elc_decision).toLowerCase()}` : null,
    rights.rights_through ? `through ${rights.rights_through}` : null,
  ].filter(Boolean).join(" · ") || null;
  const hasMore = Boolean(
    archetypeBlurb || scoutReport || wjcBlock || playoff || projectionNotes.length || character?.interview_notes
    || comparison?.name || comparison?.archetype || comparison?.blurb
    || (drafted && (prospect.pick_reason || getBackendWhyWorks(prospect) || getBackendWhyFails(prospect))),
  );

  return (
    <div className={`${PREFIX}-dossier`}>
      <header className={`${PREFIX}-idband`}>
        <ProspectFlag country={nationality} code={natCode} width={40} />
        <div className={`${PREFIX}-idcopy`}>
          <h2>{name}</h2>
          <p>{identityLine}</p>
          <p className={`${PREFIX}-muted`}>
            {[club, league, nhlClub ? `Drafted by ${nhlClub}` : null].filter(Boolean).join(" · ")}
          </p>
        </div>
      </header>

      <ProspectVisualStyles />
      <DossierLayoutStyles />
      <DossierCommandSheet
        model={dossierModel}
        tag={drafted ? [nhlClub, prospect.overall_pick != null ? formatPick(prospect.overall_pick) : null].filter(Boolean).join(" · ") : null}
        portrait={<ProspectFlag country={nationality} code={natCode} width={36} />}
        slotNote={slotNote}
        eta={etaLabel || formatNhlArrivalEta(prospect)}
        playStyle={playStyle || archetype}
        production={productionLine}
        currentPick={currentPickOverall}
        footnote={rightsLine}
      />

      {hasMore ? (
        <details className="cs-more" open={drafted}>
          <summary>{drafted ? "Pick notes, history and full report" : "Full report, history and notes"}</summary>
          {archetypeBlurb || scoutReport ? (
            <p className={`${PREFIX}-report`}>{archetypeBlurb || scoutReport}</p>
          ) : null}
      <div className={`${PREFIX}-dossier-grid`}>
        <div className={`${PREFIX}-dossier-main`}>

          {wjcBlock ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead title="World Juniors" meta={wjcBlock.grade || wjcBlock.headline} icon="target" tone="blue" />
              {wjcBlock.headline ? <p className={`${PREFIX}-muted`}>{wjcBlock.headline}</p> : null}
              {wjcBlock.summary ? <p className={`${PREFIX}-report`}>{wjcBlock.summary}</p> : null}
              <div className={`${PREFIX}-prod-strip`}>
                {wjcBlock.tiles.map((tile) => (
                  <div key={`wjc-${tile.label}`} className={`${PREFIX}-prod-cell`}>
                    <span>{tile.label}</span>
                    <strong className={`${PREFIX}-tabular ${PREFIX}-num-pop tone-cyan`}>{tile.value}</strong>
                  </div>
                ))}
              </div>
              {wjcBlock.impactLines?.length ? (
                <ul className={`${PREFIX}-list`}>
                  {wjcBlock.impactLines.map((line) => <li key={line}>{line}</li>)}
                </ul>
              ) : null}
            </section>
          ) : null}

          {playoff ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead title="Playoff run" icon="flame" />
              <div className={`${PREFIX}-prod-strip`}>
                {[["GP", playoff.games], ["G", playoff.goals], ["A", playoff.assists], ["PTS", playoff.points], playoff.ppg != null ? ["P/GP", playoff.ppg] : null]
                  .filter(Boolean)
                  .map(([label, value]) => {
                    const formatted = formatStatCell(label, value);
                    if (formatted == null) return null;
                    return (
                      <div key={`po-${label}`} className={`${PREFIX}-prod-cell`}>
                        <span>{label}</span>
                        <strong className={`${PREFIX}-tabular ${PREFIX}-num-pop tone-cyan`}>{formatted}</strong>
                      </div>
                    );
                  })}
              </div>
            </section>
          ) : null}

          {projectionNotes.length ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead title="Projection notes" icon="book" />
              <ul className={`${PREFIX}-list`}>
                {projectionNotes.map((n, i) => <li key={`n-${i}`}>{n}</li>)}
              </ul>
            </section>
          ) : null}

          {comparison && (comparison.name || comparison.archetype || comparison.blurb) ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead title="Style match" meta={comparison.provisional ? "Early read" : null} icon="compare" />
              <p className={`${PREFIX}-report`}>
                <b>{comparison.name || comparison.archetype}</b>
                {comparison.name && comparison.archetype ? ` · ${comparison.archetype}` : ""}
                {comparison.blurb ? ` — ${comparison.blurb}` : ""}
              </p>
              {comparison.provisional ? (
                <p className={`${PREFIX}-muted`}>Based on {safeArray(comparison.basis).join(" and ") || "size and position"} only. Scout him more for a real style read.</p>
              ) : null}
            </section>
          ) : null}

          {character?.interview_notes ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead title="Interview notes" />
              <p className={`${PREFIX}-report`}>{character.interview_notes}</p>
            </section>
          ) : null}

          {drafted && (prospect.pick_reason || getBackendWhyWorks(prospect) || getBackendWhyFails(prospect)) ? (
            <section className={`${PREFIX}-sec`}>
              <SectionHead
                title="Why this pick"
                meta={pickTag ? <PickBadge tag={pickTag} tone={pickTone} /> : null}
                icon="shield"
              />
              {prospect.pick_reason ? <p className={`${PREFIX}-report`}>{prospect.pick_reason}</p> : null}
              {getBackendWhyWorks(prospect) ? <p className={`${PREFIX}-callout`}>{getBackendWhyWorks(prospect)}</p> : null}
              {getBackendWhyFails(prospect) ? <p className={`${PREFIX}-callout is-warn`}>{getBackendWhyFails(prospect)}</p> : null}
            </section>
          ) : null}

        </div>
      </div>
        </details>
      ) : null}

      {showActions ? (
        <div className={`${PREFIX}-dossier-actions`}>
          {onShortlist ? (
            <button type="button" className="nhlcal-advance-button-secondary" onClick={() => onShortlist(prospect)}>
              {shortlisted ? "Remove shortlist" : "Shortlist"}
            </button>
          ) : null}
          {onPin ? (
            <button type="button" className="nhlcal-advance-button-secondary" onClick={() => onPin(prospect)}>
              {pinned ? "Unpin" : "Pin"}
            </button>
          ) : null}
          {onFullReport ? (
            <button type="button" className="nhlcal-advance-button-secondary" onClick={() => onFullReport(prospect)}>
              Full report
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Full report sheet (available prospect)                              */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Completed pick profile sheet                                        */
/* ------------------------------------------------------------------ */


/* ------------------------------------------------------------------ */
/* Selection modal                                                     */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Trade down                                                          */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* CPU reveal + round recap                                            */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* Recap — draft-night broadcast (drx-*). Styles: EntryDraftRecap.css. */

function RecapDash() {
  return <span className="drx-dash">—</span>;
}

function recapCapTone(grade) {
  const g = String(grade || "").trim().toUpperCase();
  if (/^[AB]/.test(g)) return "good";
  if (/^[DF]/.test(g) || g === "—") return "bad";
  return "mid";
}

function parseLeagueRank(rankStr) {
  const m = String(rankStr || "").match(/(\d+)/);
  const n = m ? Number(m[1]) : null;
  return Number.isFinite(n) && n >= 1 && n <= 32 ? n : null;
}

function recapOrdinal(n) {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return `${n}${s[(v - 20) % 10] || s[v] || s[0]}`;
}

function buildGmHeadline(r, grade) {
  const steals = Number(r.user_steal_count) || 0;
  const reaches = Number(r.user_reach_count) || 0;
  const picks = Number(r.user_pick_count) || 0;
  const pl = (n, w, wp = `${w}s`) => `${n} ${n === 1 ? w : wp}`;
  const g = String(grade || "").trim().toUpperCase();
  const band = /^A/.test(g) ? "A" : /^B/.test(g) ? "B" : /^C/.test(g) ? "C" : "D";
  const lines = {
    A: [
      `${pl(steals, "steal")} and a board that broke your way. This class travels.`,
      `The room wanted noise. You walked out with ${pl(picks, "keeper")}.`,
    ],
    B: [
      reaches
        ? `${pl(reaches, "reach", "reaches")}, but the ledger still balances.`
        : `Disciplined night. ${pl(steals, "steal")} to point at.`,
      `${pl(picks, "pick")} in, ${pl(steals, "steal")} banked. The ceiling decides the grade from here.`,
    ],
    C: [
      `Mixed reviews: ${pl(reaches, "reach", "reaches")}, ${pl(steals, "steal")}.`,
      `The war room split on this ${picks}-pick class. Development has to carry it.`,
    ],
    D: [
      reaches && !steals
        ? `${pl(reaches, "reach", "reaches")}, zero steals. Scouts will remember this one.`
        : `Rough night: ${pl(reaches, "reach", "reaches")}, ${pl(steals, "steal")}.`,
      `${pl(picks, "pick")} and the board won most of them.`,
    ],
  };
  const pool = lines[band];
  return pool[(picks + steals + reaches) % pool.length];
}

function selectFranchisePick(picks, bestId) {
  if (!picks.length) return null;
  const sorted = picks.slice().sort((a, b) => Number(a.overall_pick || 0) - Number(b.overall_pick || 0));
  const roundOne = sorted.find((p) => Number(p.round) === 1 && Number(p.overall_pick) <= 32);
  if (roundOne) return roundOne;
  if (bestId) {
    const best = picks.find((p) => String(p.prospect_id) === bestId);
    if (best) return best;
  }
  return sorted[0];
}

function recapNumeric(val) {
  if (val == null || val === "" || Number.isNaN(Number(val))) return null;
  return Math.round(Number(val));
}

function recapLowConfidence(p) {
  const point = getConfidence(p);
  if (point != null && point < 40) return true;
  const range = getConfidenceRange(p);
  return Boolean(range && range[1] < 40);
}

function buildScoutNote(pick) {
  const scouted = scoutedOvrLabel(pick);
  const revealed = recapNumeric(revealedOvrValue(pick));
  const conf = getConfidence(pick);
  if (conf != null && conf < 40) return `Boom-or-bust: ${Math.round(conf)}% confidence`;
  if (scouted && revealed != null) return `Scouted ${scouted}, landed at ${revealed}`;
  if (scouted) return `Scouted ${scouted}`;
  const pub = getPublicRankAtPick(pick);
  if (pub != null && revealed != null) return `Board #${pub} · revealed ${revealed}`;
  return null;
}

function bestValueInsight(picks) {
  let best = null;
  let bestD = -Infinity;
  picks.forEach((p) => {
    const d = pubDelta(p);
    if (d != null && d > bestD) {
      bestD = d;
      best = p;
    }
  });
  if (!best || bestD < 5) return null;
  const rd = best.round != null ? `Round ${best.round}` : `Pick ${formatPick(best.overall_pick)}`;
  return `Best value: ${rd} (${fmtSigned(bestD)})`;
}

function stillBoardRank(entry) {
  const rank = entry?.projected_rank ?? entry?.final_rank ?? entry?.rank;
  if (rank != null && rank !== "" && Number.isFinite(Number(rank))) return `#${rank}`;
  const projected = entry?.projected;
  if (!projected || projected === "Unranked") return "";
  const text = String(projected).trim();
  if (!text) return "";
  if (/^brd\b/i.test(text)) return text.replace(/^brd\s*/i, "");
  return text.startsWith("#") ? text : `#${text}`;
}

function prefersReducedMotion() {
  return typeof window !== "undefined"
    && typeof window.matchMedia === "function"
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function useCountUp(target, active) {
  const [val, setVal] = useState(0);
  useEffect(() => {
    if (!active || target == null || Number.isNaN(Number(target))) {
      setVal(target == null ? null : Number(target));
      return undefined;
    }
    const end = Math.round(Number(target));
    if (prefersReducedMotion() || typeof requestAnimationFrame !== "function") {
      setVal(end);
      return undefined;
    }
    const start = performance.now();
    const dur = 700;
    let frame = 0;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / dur);
      setVal(Math.round(end * (1 - (1 - t) ** 3)));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, active]);
  return val;
}

function DrxLogo({ teamId, teamName, size = "md" }) {
  const src = getTeamLogoSrc({ team_id: teamId, name: teamName });
  const abbr = getTeamAbbreviation({ team_id: teamId, name: teamName }) || teamAbbrev(teamId, teamName) || "TM";
  return (
    <span className={`drx-logo drx-logo--${size}`} title={teamName || abbr}>
      {src ? <img src={src} alt="" loading="lazy" /> : <b>{abbr}</b>}
    </span>
  );
}

function DrxRankLadder({ rank }) {
  if (!rank) return null;
  return (
    <div className="drx-ladder-wrap" aria-label={`Class ranked ${recapOrdinal(rank)} of 32`}>
      <div className="drx-ladder">
        {Array.from({ length: 32 }, (_, i) => {
          const n = i + 1;
          const cls = [n <= 8 ? "is-top" : "", n >= 25 ? "is-bottom" : "", n === rank ? "is-you" : ""]
            .filter(Boolean)
            .join(" ");
          return <i key={n} className={cls || undefined} />;
        })}
      </div>
      <div className="drx-ladder-label">
        <span>1st</span>
        <b>{recapOrdinal(rank)} of 32 classes</b>
        <span>32nd</span>
      </div>
    </div>
  );
}

function DrxRink({ posBreakdown, needItems }) {
  const count = (k) => Number(posBreakdown?.[k] || 0);
  const lw = count("LW");
  const rw = count("RW") || (lw ? 0 : count("W"));
  const spots = [
    { key: "LW", n: lw },
    { key: "C", n: count("C") },
    { key: "RW", n: rw },
    { key: "D", n: count("D") },
    { key: "G", n: count("G") },
  ];
  const needByPos = {};
  needItems.forEach((n) => {
    const cat = String(n.category || "").toUpperCase();
    if (cat.includes("GOAL")) needByPos.G = n;
    else if (cat.includes("DEF")) needByPos.D = n;
    else if (cat.includes("WING")) needByPos.RW = n;
    else if (cat.includes("CENT")) needByPos.C = n;
  });
  return (
    <div className="drx-rink-wrap">
      <div className="drx-rink" aria-label="Class DNA by position">
        {spots.map((s) => {
          const need = needByPos[s.key];
          return (
            <div
              key={s.key}
              className={`drx-spot drx-spot--${s.key.toLowerCase()}${s.n ? " has" : ""}${need && !need.filled ? " is-need" : ""}`}
              title={need ? needLabel(need) : undefined}
            >
              <b>{s.n || "–"}</b>
              <small>{s.key}</small>
            </div>
          );
        })}
      </div>
      <div className="drx-rink-cap">
        <span className="drx-kicker">Class DNA</span>
        {needItems.map((n, i) => (
          <em key={n.category || i} className={n.filled ? "is-filled" : "is-open"} title={n.detail || undefined}>
            {needLabel(n)} · {n.filled ? "filled" : "open"}
          </em>
        ))}
      </div>
    </div>
  );
}

function potTier(pot, pos) {
  if (pot == null) return null;
  const P = String(pos || "").toUpperCase();
  const grp = P.includes("G") ? "G" : /^(LD|RD|D)$/.test(P) || P.startsWith("D") ? "D" : "F";
  const names = {
    F: ["First-line ceiling", "Top-six ceiling", "Middle-six ceiling", "Depth ceiling"],
    D: ["Top-pair ceiling", "Top-four ceiling", "Third-pair ceiling", "Depth ceiling"],
    G: ["Franchise starter", "Starter ceiling", "Backup ceiling", "Depth ceiling"],
  }[grp];
  if (pot >= 88) return { key: "elite", label: names[0] };
  if (pot >= 84) return { key: "high", label: names[1] };
  if (pot >= 79) return { key: "mid", label: names[2] };
  return { key: "low", label: names[3] };
}

const LANE_MIN = 60;
const LANE_MAX = 95;
function lanePct(v) {
  return Math.max(0, Math.min(100, ((Number(v) - LANE_MIN) / (LANE_MAX - LANE_MIN)) * 100));
}
function laneZones(pos) {
  const P = String(pos || "").toUpperCase();
  const grp = P.includes("G") ? "G" : P.startsWith("D") || /^(LD|RD)$/.test(P) ? "D" : "F";
  const names = {
    F: ["Depth", "Middle six", "Top six", "First line"],
    D: ["Depth", "Third pair", "Top four", "Top pair"],
    G: ["Depth", "Backup", "Starter", "Franchise"],
  }[grp];
  const cuts = [LANE_MIN, 79, 84, 88, LANE_MAX];
  return names.map((label, i) => ({
    label,
    key: ["low", "mid", "high", "elite"][i],
    left: lanePct(cuts[i]),
    width: lanePct(cuts[i + 1]) - lanePct(cuts[i]),
  }));
}

/* Development lane: the lineup roles laid out left to right; a dot for where
   he is now, a marker for where he can get to. Hockey roles, not a gauge. */
function DrxLane({ ovr, pot, pos, labels = false }) {
  const tier = potTier(pot, pos);
  const zones = laneZones(pos);
  const now = ovr != null ? lanePct(ovr) : null;
  const cap = pot != null ? lanePct(Math.max(pot, ovr ?? pot)) : null;
  return (
    <span className={`drx-lane tier-${tier ? tier.key : "none"}${labels ? " has-labels" : ""}`}>
      <span className="drx-lane__track">
        {zones.map((z) => (
          <span
            key={z.key}
            className={`drx-lane__zone is-${z.key}${tier && tier.key === z.key ? " is-target" : ""}`}
            style={{ left: `${z.left}%`, width: `${z.width}%` }}
          >
            {labels ? <em>{z.label}</em> : null}
          </span>
        ))}
        {now != null && cap != null ? (
          <span className="drx-lane__climb" style={{ left: `${now}%`, width: `${Math.max(0, cap - now)}%` }} />
        ) : null}
        {now != null ? <span className="drx-lane__now" style={{ left: `${now}%` }} title={`Now ${ovr}`} /> : null}
        {cap != null ? <span className="drx-lane__cap" style={{ left: `${cap}%` }} title={`Potential ${pot}`} /> : null}
      </span>
    </span>
  );
}

function DrxPot({ ovr, pot, pos, big = false }) {
  const tier = potTier(pot, pos);
  return (
    <span className={`drx-pot tier-${tier ? tier.key : "none"}${big ? " is-big" : ""}`}>
      <strong>{pot ?? "—"}</strong>
      <small>{ovr != null ? `Potential · now ${ovr}` : "Potential"}</small>
    </span>
  );
}

function verdictDisplay(verdict) {
  if (!verdict) return "";
  return verdict.text.replace(/^[A-Z]+/, (w) => w.charAt(0) + w.slice(1).toLowerCase());
}

function DrxStamp({ verdict, big = false, pub = null }) {
  if (!verdict) return null;
  return (
    <span className={`drx-stamp drx-stamp--${verdict.tone}${big ? " is-big" : ""}`}>
      <b>{verdictDisplay(verdict)}</b>
      {pub != null ? <small>Board rank #{pub}</small> : null}
    </span>
  );
}

function pickNationality(pick) {
  return pick.nationality || pick.country || pick.dossier?.nationality || null;
}

function pickParts(pick) {
  return {
    verdict: recapVerdict(pick),
    ovr: recapNumeric(revealedOvrValue(pick)),
    pot: recapNumeric(potVal(pick)),
    league: projectionLeagueLabel(pick),
    name: pick.prospect_name || getPlayerName(pick) || "",
    pos: pick.position || getPlayerPosition(pick) || "",
    pub: getPublicRankAtPick(pick),
    low: recapLowConfidence(pick),
    nat: pickNationality(pick),
  };
}

function DrxFranchiseCard({ pick, onOpen, teamName, draftYear }) {
  const { verdict, ovr, pot, league, name, pos, pub, low, nat } = pickParts(pick);
  const tier = potTier(pot, pos);
  const conf = getConfidence(pick);
  const pickOrd = pick.overall_pick != null ? recapOrdinal(Number(pick.overall_pick)) : null;
  return (
    <button type="button" className={`drx-fcard tier-${tier ? tier.key : "none"}`} onClick={() => onOpen(pick)}>
      <span className="drx-fcard__call">
        {pickOrd ? `With the ${pickOrd} pick${draftYear ? ` in the ${draftYear} draft` : ""}, ` : ""}
        {teamName ? `the ${teamName} select` : "you selected"}
      </span>
      <span className="drx-fcard__name">
        {nat ? <ProspectFlag country={nat} width={30} /> : null}
        <span>{name || <RecapDash />}</span>
      </span>
      <span className="drx-fcard__meta">
        {[pos, league, buildScoutNote(pick)].filter(Boolean).join(" · ")}
      </span>
      <span className="drx-fcard__grid">
        <DrxPot ovr={ovr} pot={pot} pos={pos} big />
        <span className="drx-fcard__lane">
          {tier ? <span className={`drx-tier tier-${tier.key} is-big`}>{tier.label}</span> : null}
          <DrxLane ovr={ovr} pot={pot} pos={pos} labels />
        </span>
        <span className="drx-fcard__facts">
          <DrxStamp verdict={verdict} pub={pub} big />
          {conf != null ? (
            <span className={`drx-fact${low ? " is-low" : ""}`}><b>{Math.round(conf)}%</b> scouting confidence</span>
          ) : null}
          <span className="drx-open">Open his file</span>
        </span>
      </span>
    </button>
  );
}

function DrxSlip({ pick, index, isBest, onOpen }) {
  const { verdict, ovr, pot, league, name, pos, pub, low, nat } = pickParts(pick);
  const tier = potTier(pot, pos);
  return (
    <button
      type="button"
      className={`drx-slip${isBest ? " is-best" : ""}`}
      style={{ "--i": index }}
      title={buildScoutNote(pick) || SCOUTED_NOTE}
      onClick={() => onOpen(pick)}
    >
      <span className="drx-slip__stub">
        <b>{pick.overall_pick ?? "—"}</b>
        <small>Round {pick.round ?? "—"}</small>
      </span>
      <span className="drx-slip__id">
        <span className="drx-slip__name">
          {nat ? <ProspectFlag country={nat} width={20} /> : null}
          <span>{name || <RecapDash />}</span>
        </span>
        <span className="drx-slip__sub">
          <span className="drx-slip__pos">{pos}</span>
          {tier ? <span className={`drx-tier tier-${tier.key}`}>{tier.label}</span> : null}
          {league ? <em>{league}</em> : null}
          {low ? <span className="drx-lowconf">{buildScoutNote(pick) || "Low confidence"}</span> : null}
        </span>
      </span>
      <DrxLane ovr={ovr} pot={pot} pos={pos} />
      <DrxPot ovr={ovr} pot={pot} pos={pos} />
      <DrxStamp verdict={verdict} pub={pub} />
    </button>
  );
}

function DrxTeamBoard({ teamId, teamName, completed, onOpen, onClose }) {
  const rows = safeArray(completed)
    .filter((p) => String(p.team_id) === String(teamId))
    .sort((a, b) => Number(a.overall_pick || 0) - Number(b.overall_pick || 0));
  return (
    <div className="drx-teamboard">
      <div className="drx-teamboard__head">
        <DrxLogo teamId={teamId} teamName={teamName} size="md" />
        <h4>{teamName || teamAbbrev(teamId, teamName)}</h4>
        <span>{rows.length} pick{rows.length === 1 ? "" : "s"}</span>
        <button type="button" className="drx-card__more" onClick={onClose}>Close</button>
      </div>
      {rows.length ? (
        <div className="drx-slips">
          {rows.map((p, i) => (
            <DrxSlip key={p.pick_id || p.overall_pick || p.prospect_id || i} pick={p} index={i} onOpen={onOpen} />
          ))}
        </div>
      ) : (
        <p className="drx-empty">No picks for this team.</p>
      )}
    </div>
  );
}

function DrxCeilingMap({ picks }) {
  const counts = { elite: 0, high: 0, mid: 0, low: 0 };
  const labels = {};
  picks.forEach((p) => {
    const pos = p.position || getPlayerPosition(p) || "";
    const t = potTier(recapNumeric(potVal(p)), pos);
    if (!t) return;
    counts[t.key] += 1;
    if (!labels[t.key]) labels[t.key] = t.key === "elite" ? "Elite" : t.key === "high" ? "High" : t.key === "mid" ? "Middle" : "Depth";
  });
  const total = counts.elite + counts.high + counts.mid + counts.low;
  if (!total) return null;
  return (
    <div className="drx-ceilmap" aria-label="Class ceiling">
      <span className="drx-kicker">Class ceiling</span>
      <div className="drx-ceilmap__bar">
        {["elite", "high", "mid", "low"].map((k) => (counts[k] ? (
          <i key={k} className={`tier-${k}`} style={{ flexGrow: counts[k] }} title={`${counts[k]} ${labels[k]}`} />
        ) : null))}
      </div>
      <div className="drx-ceilmap__legend">
        {["elite", "high", "mid", "low"].map((k) => (counts[k] ? (
          <span key={k} className={`tier-${k}`}><b>{counts[k]}</b> {labels[k].toLowerCase()}</span>
        ) : null))}
      </div>
    </div>
  );
}

function moverBoardRank(p) {
  const b = getPublicRankAtPick(p);
  return b != null ? b : num(p?.final_rank);
}

function DrxMover({ pick, tone, lead, isUser, onOpen }) {
  const d = pubDelta(pick);
  const signed = fmtSigned(d);
  const name = pick?.prospect_name || getPlayerName(pick) || "";
  const pos = pick?.position || "";
  const abbr = teamAbbrev(pick?.team_id, pick?.team_name);
  const board = moverBoardRank(pick);
  const spots = d != null ? Math.abs(d) : null;
  const travel = spots != null ? Math.min(100, Math.max(12, (spots / 150) * 100)) : 40;
  return (
    <button
      type="button"
      className={`drx-mover tone-${tone}${lead ? " is-lead" : ""}${isUser ? " is-user" : ""}`}
      onClick={() => onOpen(pick)}
    >
      <DrxLogo teamId={pick?.team_id} teamName={pick?.team_name} size={lead ? "lg" : "sm"} />
      <span className="drx-mover__body">
        <strong>{name || <RecapDash />}</strong>
        <small>
          {[pos, abbr].filter(Boolean).join(" · ")}
          {!lead && board != null ? ` · #${board} → #${pick?.overall_pick ?? "—"}` : ""}
          {isUser ? <em className="drx-you">Your pick</em> : null}
        </small>
        {lead ? (
          <span className="drx-move-track">
            <span>Board #{board ?? "—"}</span>
            <i aria-hidden="true"><b style={{ width: `${travel}%` }} /></i>
            <span>Pick #{pick?.overall_pick ?? "—"}</span>
          </span>
        ) : null}
        {lead && spots != null ? (
          <small className="drx-mover__move">{tone === "pos" ? `Slid ${spots} spots` : `Jumped ${spots} spots`}</small>
        ) : null}
      </span>
      <span className="drx-mover__delta">{signed ?? "—"}</span>
    </button>
  );
}

function DrxMoverCard({ title, kind, rows, tone, empty, userTeamId, onOpen }) {
  const [expanded, setExpanded] = useState(false);
  const shown = rows.slice(0, expanded ? 10 : 3);
  return (
    <section className={`drx-card drx-card--${kind}`}>
      <header className="drx-card__head">
        <h4>{title}</h4>
        <span className="drx-count">{rows.length}</span>
      </header>
      <div className={`drx-card__list${expanded ? " is-expanded" : ""}`}>
        {shown.map((p, i) => (
          <DrxMover
            key={p?.pick_id || p?.overall_pick || p?.prospect_id || i}
            pick={p}
            tone={tone}
            lead={i === 0}
            isUser={String(p?.team_id) === String(userTeamId)}
            onOpen={onOpen}
          />
        ))}
        {!shown.length ? <p className="drx-empty">{empty}</p> : null}
      </div>
      {rows.length > 3 ? (
        <button type="button" className="drx-card__more" onClick={() => setExpanded((v) => !v)}>
          {expanded ? "Show less" : `View all ${rows.length}`} <Icon name={expanded ? "up" : "down"} size={11} />
        </button>
      ) : null}
    </section>
  );
}

function DrxBoardCard({ rows }) {
  const [expanded, setExpanded] = useState(false);
  const shown = rows.slice(0, expanded ? 10 : 3);
  return (
    <section className="drx-card drx-card--board">
      <header className="drx-card__head">
        <h4>Still on the board</h4>
        <span className="drx-count">{rows.length}</span>
      </header>
      <div className={`drx-card__list${expanded ? " is-expanded" : ""}`}>
        {shown.length ? shown.map((entry, i) => {
          const name = entry?.name || entry?.prospect_name || "";
          const pos = entry?.position ? String(entry.position).trim() : "";
          const league = entry?.league || entry?.current_league || "";
          const passed = Boolean(entry?.user_passed || entry?.passed_by_user);
          return (
            <div key={entry?.key || entry?.prospect_id || name || i} className={`drx-avail${passed ? " is-user" : ""}`}>
              <span className="drx-avail__id">
                <strong>
                  {pos ? <span className="drx-pos">{pos}</span> : null}
                  <span>{name || <RecapDash />}</span>
                </strong>
                <small>
                  {[league, entry?.status].filter(Boolean).join(" · ") || "Undrafted"}
                  {passed ? <em className="drx-you">You passed</em> : null}
                </small>
              </span>
              <span className="drx-avail__rank">
                <small>Board</small>
                <b>{stillBoardRank(entry) || "—"}</b>
              </span>
            </div>
          );
        }) : <p className="drx-empty">The board cleared out.</p>}
      </div>
      {rows.length > 3 ? (
        <button type="button" className="drx-card__more" onClick={() => setExpanded((v) => !v)}>
          {expanded ? "Show less" : `View all ${rows.length}`} <Icon name={expanded ? "up" : "down"} size={11} />
        </button>
      ) : null}
    </section>
  );
}

function RecapShow({ draft, completed, userPicks, draftOrder, userTeamId, franchiseState, onContinue }) {
  const r = draft?.recap || {};
  const [profilePick, setProfilePick] = useState(null);
  const [focusedTeamId, setFocusedTeamId] = useState(null);
  const [sortBy, setSortBy] = useState("pick");
  const picks = safeArray(userPicks).slice().sort((a, b) => Number(a.overall_pick || 0) - Number(b.overall_pick || 0));

  const orderSlot = safeArray(draftOrder).find((s) => String(s.team_id) === String(userTeamId));
  const teamId = picks[0]?.team_id ?? picks[0]?.team ?? userTeamId;
  const teamName = picks[0]?.team_name || orderSlot?.team_name || "";
  const teamLogo = getTeamLogoSrc({ team_id: teamId, name: teamName });

  const grade = r.user_grade || draft?.user_draft_grade || buildDraftGrade(picks) || "—";
  const capTone = recapCapTone(grade);
  const posBreakdown = r.user_position_breakdown || r.position_breakdown || {};
  const steals = Array.isArray(r.best_steals) ? r.best_steals : safeArray(completed).filter((p) => p.was_steal);
  const reaches = Array.isArray(r.biggest_reaches) ? r.biggest_reaches : safeArray(completed).filter((p) => p.was_reach);
  const extraStory = safeArray(r.headlines).find((line) => line && !isStealOrReachLine(line) && !/best value/i.test(line)) || "";
  const needItems = safeArray(r.needs_report).filter((n) => n?.category);
  const stillOnBoard = safeArray(r.still_on_board).filter((entry) => {
    const name = entry?.name || entry?.prospect_name;
    return Boolean(name) || Boolean(stillBoardRank(entry));
  });
  const bestId = String(r.best_user_pick?.prospect_id ?? "");
  const valueInsight = bestValueInsight(picks);

  const leagueTeams = [];
  const seenTeams = new Set();
  safeArray(draftOrder).forEach((slot) => {
    const key = String(slot?.team_id ?? "");
    if (!key || seenTeams.has(key)) return;
    seenTeams.add(key);
    leagueTeams.push(slot);
  });

  const avgRaw = r.user_avg_value_delta != null
    ? Number(r.user_avg_value_delta)
    : (picks.length ? picks.reduce((s, p) => s + (pubDelta(p) || 0), 0) / picks.length : 0);
  const avgText = Number.isFinite(avgRaw) ? (fmtSigned(avgRaw, 1) ?? "0.0") : null;
  const avgTone = avgRaw > 0 ? "pos" : avgRaw < 0 ? "neg" : "flat";
  const gradeScoreRaw = r.user_grade_score != null && r.user_grade_score !== "" ? Number(r.user_grade_score) : null;
  const scoreShown = useCountUp(gradeScoreRaw, true);
  const classRank = parseLeagueRank(r.user_class_rank);
  const pickCount = r.user_pick_count ?? picks.length;
  const stealCount = Number(r.user_steal_count ?? 0);
  const reachCount = Number(r.user_reach_count ?? 0);

  const franchisePick = selectFranchisePick(picks, bestId);
  const franchiseKey = franchisePick
    ? String(franchisePick.pick_id || franchisePick.overall_pick || franchisePick.prospect_id)
    : "";
  const restPicks = franchisePick
    ? picks.filter((p) => String(p.pick_id || p.overall_pick || p.prospect_id) !== franchiseKey)
    : picks;
  const compactPicks = sortBy === "pot"
    ? restPicks.slice().sort((a, b) => (recapNumeric(potVal(b)) ?? 0) - (recapNumeric(potVal(a)) ?? 0))
    : restPicks;

  const openPick = (p) => setProfilePick(enrichPickFromBoard(p, draft));
  const rightsCount = picks.filter((p) => p?.prospect_file_complete).length;
  const footerStatus = rightsCount > 0
    ? `${rightsCount} pick${rightsCount === 1 ? "" : "s"} signed to rights`
    : `${pickCount} pick${pickCount === 1 ? "" : "s"} on the card`;


  return (
    <div className={`drx tone-${capTone}`}>
      <header className="drx-hero">
        {teamLogo ? (
          <span className="drx-hero__mark" aria-hidden="true"><img src={teamLogo} alt="" /></span>
        ) : null}
        <div className="drx-grade-col">
          <div className="drx-grade" aria-label={`Draft grade ${grade}`}>
            <strong>{grade}</strong>
          </div>
          {gradeScoreRaw != null ? (
            <span className="drx-grade__score">{scoreShown != null ? `${scoreShown}/100` : "—/100"}</span>
          ) : null}
        </div>

        <div className="drx-hero__story">
          <p className="drx-kicker drx-kicker--team">
            <DrxLogo teamId={teamId} teamName={teamName} size="xs" />
            <span>{teamName || teamAbbrev(teamId, teamName)} · {seasonLabel(franchiseState)} Entry Draft · Final</span>
          </p>
          <h2 className="drx-headline">{buildGmHeadline(r, grade)}</h2>
          <DrxRankLadder rank={classRank} />
          <DrxCeilingMap picks={picks} />
        </div>

        <div className="drx-board">
          <div className={`drx-board__main tone-${avgTone}`}>
            <span>Avg value</span>
            <strong>{avgText || "—"}</strong>
            <em>{avgRaw >= 0 ? "Beat the board" : "Missed the board"}</em>
          </div>
          <div className="drx-board__row">
            <div>
              <strong>{pickCount}</strong>
              <span>Picks</span>
            </div>
            <div className={stealCount ? "tone-pos" : undefined}>
              <strong>{stealCount}</strong>
              <span>Steals</span>
            </div>
            <div className={reachCount ? "tone-neg" : undefined}>
              <strong>{reachCount}</strong>
              <span>Reaches</span>
            </div>
          </div>
        </div>

        <DrxRink posBreakdown={posBreakdown} needItems={needItems} />
      </header>

      <div className="drx-body">
        <section className="drx-class" aria-label="Your class">
          <div className="drx-head">
            <h3>Your class</h3>
            <span title={SCOUTED_NOTE}>{picks.length} picks</span>
            {picks.length > 2 ? (
              <div className="drx-sort" role="tablist" aria-label="Sort your class">
                <button type="button" role="tab" aria-selected={sortBy === "pick"} className={sortBy === "pick" ? "is-on" : undefined} onClick={() => setSortBy("pick")}>By pick</button>
                <button type="button" role="tab" aria-selected={sortBy === "pot"} className={sortBy === "pot" ? "is-on" : undefined} onClick={() => setSortBy("pot")}>By potential</button>
              </div>
            ) : null}
          </div>
          {picks.length ? (
            <>
              {franchisePick ? (
                <DrxFranchiseCard pick={franchisePick} onOpen={openPick} teamName={teamName} draftYear={draftYearLabel(draft)} />
              ) : null}
              <div className="drx-slips">
                {compactPicks.map((p, i) => (
                  <DrxSlip
                    key={p.pick_id || p.overall_pick || p.prospect_id || i}
                    pick={p}
                    index={i}
                    isBest={Boolean(bestId) && String(p.prospect_id) === bestId}
                    onOpen={openPick}
                  />
                ))}
              </div>
            </>
          ) : (
            <div className="drx-empty-state">
              <h4>No picks on the card</h4>
              <p>The war room stayed quiet. You did not make a selection this draft.</p>
            </div>
          )}
        </section>

        <aside className="drx-rail" aria-label="League recap">
          {valueInsight ? <p className="drx-insight">{valueInsight}</p> : null}
          <DrxMoverCard title="Best steals" kind="steal" rows={steals} tone="pos" empty="The board stayed honest." userTeamId={userTeamId} onOpen={openPick} />
          <DrxMoverCard title="Biggest reaches" kind="reach" rows={reaches} tone="neg" empty="A disciplined night across the league." userTeamId={userTeamId} onOpen={openPick} />
          <DrxBoardCard rows={stillOnBoard} />
          {extraStory ? <p className="drx-insight is-story">{extraStory}</p> : null}
        </aside>
      </div>

      {leagueTeams.length ? (
        <section className="drx-league">
          <div className="drx-league__bar">
            <h4>Around the league</h4>
            <span className="drx-league__hint">{focusedTeamId ? "" : "Pick a team to see its class"}</span>
            <div className="drx-league__logos" role="tablist" aria-label="Teams">
              {leagueTeams.map((slot) => {
                const isUser = String(slot.team_id) === String(userTeamId);
                const focused = String(slot.team_id) === String(focusedTeamId);
                return (
                  <button
                    key={slot.team_id}
                    type="button"
                    role="tab"
                    aria-selected={focused}
                    className={`drx-league__team${isUser ? " is-user" : ""}${focused ? " is-focused" : ""}`}
                    title={slot.team_name || teamAbbrev(slot.team_id, slot.team_name)}
                    onClick={() => setFocusedTeamId(focused ? null : slot.team_id)}
                  >
                    <DrxLogo teamId={slot.team_id} teamName={slot.team_name} size="sm" />
                  </button>
                );
              })}
            </div>
          </div>
          {focusedTeamId ? (
            <DrxTeamBoard
              teamId={focusedTeamId}
              teamName={(leagueTeams.find((t) => String(t.team_id) === String(focusedTeamId)) || {}).team_name}
              completed={completed}
              onOpen={openPick}
              onClose={() => setFocusedTeamId(null)}
            />
          ) : null}
        </section>
      ) : null}

      <footer className="drx-footer">
        <span className="drx-footer__status">
          <DrxLogo teamId={teamId} teamName={teamName} size="xs" />
          {footerStatus}
        </span>
        <button type="button" className="nhlcal-advance-button drx-continue" onClick={onContinue}>
          Continue offseason <Icon name="next" size={12} />
        </button>
      </footer>

      {profilePick ? (
        <CompletedDossier pick={profilePick} draft={draft} onClose={() => setProfilePick(null)} />
      ) : null}
    </div>
  );
}

/* Root                                                                */
/* ------------------------------------------------------------------ */

export default function EntryDraftMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const { mergeFranchiseState, setScreen, setPendingTradeSeed } = useGameUI();

  const rawDraft = liveDraftData(franchiseState, eventData);
  const [draft, setDraft] = useState(rawDraft || {});
  const [stage, setStage] = useState(() => {
    if (rawDraft?.draft_completed) return "recap";
    if (rawDraft?.draft_started) return "live";
    return "intro";
  });

  const [loadingOp, setLoadingOp] = useState(null);
  const [compareIds, setCompareIds] = useState([]);
  const [error, setError] = useState("");
  const [tradeAccepting, setTradeAccepting] = useState(false);
  const [selectedCompletedPick, setSelectedCompletedPick] = useState(null);
  const [selectedAvailable, setSelectedAvailable] = useState(null);
  const [confirmDialog, setConfirmDialog] = useState(null);

  const simLock = useRef(false);
  const draftHydratedRef = useRef(Boolean(rawDraft?.draft_started));
  const clockAutoPickPickRef = useRef(null);
  const clockAdvanceInFlightRef = useRef(false);
  const loading = Boolean(loadingOp);

  useEffect(() => {
    if (!rawDraft || !Object.keys(rawDraft).length) return;
    setDraft((prev) => {
      const prevCount = safeArray(prev?.completed_picks || prev?.draft_results).length;
      const nextCount = safeArray(rawDraft.completed_picks || rawDraft.draft_results).length;
      if (!draftHydratedRef.current) {
        draftHydratedRef.current = true;
        return rawDraft;
      }
      if (!prev?.draft_started && rawDraft.draft_started) return rawDraft;
      if (nextCount < prevCount) return prev;
      if (nextCount === prevCount && Number(rawDraft.overall_pick || 0) < Number(prev.overall_pick || 0)) return prev;
      if (nextCount > prevCount || Number(rawDraft.overall_pick || 0) > Number(prev.overall_pick || 0)) return rawDraft;
      const nextFiles = safeArray(rawDraft.completed_picks || rawDraft.draft_results).filter((p) => p?.prospect_file_complete).length;
      const prevFiles = safeArray(prev?.completed_picks || prev?.draft_results).filter((p) => p?.prospect_file_complete).length;
      if (nextFiles > prevFiles) return rawDraft;
      return prev;
    });
  }, [rawDraft]);

  const completed = safeArray(draft.completed_picks || draft.draft_results);
  const available = safeArray(draft.available_prospects);
  const shortlistSeenRef = useRef(new Map());
  available.forEach((p) => {
    if (p?.watchlist || p?.target) shortlistSeenRef.current.set(String(getId(p)), p);
  });
  const currentPick = draft.current_pick;
  const currentRound = Number(currentPick?.round || draft.current_round || 1);
  const isUserPick = Boolean(draft.is_user_pick);
  const draftDone = Boolean(draft.draft_completed);
  const uid = String(franchiseState?.user_team_id || "");
  const userPicks = useMemo(() => completed.filter((p) => String(p.team_id) === uid), [completed, uid]);
  const orderNote = draft.draft_order_note;
  const storylines = safeArray(draft.storylines);
  const needs = safeArray(draft.team_needs);
  const draftOrder = safeArray(draft.draft_order);
  const totalPicks = draft.total_picks || 224;
  const overallNow = currentPick?.overall_pick || draft.overall_pick;
  const stageProspect = useMemo(
    () => resolveAvailableProspect(selectedAvailable, available),
    [selectedAvailable, available]
  );

  useEffect(() => {
    if (!selectedAvailable) return;
    const ids = new Set(safeArray(available).map(getId));
    if (!ids.has(getId(selectedAvailable))) {
      setSelectedAvailable(null);
    }
  }, [available, selectedAvailable, overallNow]);

  const applyResponse = useCallback((res) => {
    const nextDraft = res?.draft ?? res?.state?.draft ?? null;
    if (res?.state) {
      mergeFranchiseState(nextDraft ? { ...res.state, draft: nextDraft } : res.state);
    } else if (nextDraft) {
      mergeFranchiseState({ draft: nextDraft });
    }
    if (nextDraft) setDraft(nextDraft);
    if (res?.draft?.recap) setDraft((d) => ({ ...d, recap: res.draft.recap }));
    else if (res?.recap) setDraft((d) => ({ ...d, recap: res.recap }));
  }, [mergeFranchiseState]);

  const openPickInTradeHub = useCallback((slot) => {
    const partnerId = String(slot?.team_id || "");
    const pickId = String(slot?.pick_id || "");
    if (!partnerId || !pickId) return;
    setPendingTradeSeed({
      partnerId,
      pick: {
        pick_id: pickId,
        id: pickId,
        year: slot.year || slot.draft_year || draft?.draft_year,
        round: slot.round,
        display: slot.display || `#${slot.overall_pick} (${slot.team_name || partnerId})`,
        overall_pick: slot.overall_pick,
        original_team_id: slot.original_team_id || slot.via_team_id || partnerId,
      },
      finder: {
        mode: "buy",
        assetType: "pick",
        assetId: pickId,
        targetTeamId: partnerId,
      },
    });
    setScreen(SCREENS.TRADE);
  }, [draft?.draft_year, setPendingTradeSeed, setScreen]);

  const [tradeUp, setTradeUp] = useState(null);
  const openTradeUp = useCallback(async (slot) => {
    if (!slot?.overall_pick) return;
    setTradeUp({ slot, loading: true });
    try {
      const quote = await quoteEntryDraftPickTrade(slot.overall_pick);
      setTradeUp({ slot, quote });
    } catch (err) {
      setTradeUp({ slot, error: err?.response?.data?.detail || err?.message || "Could not reach that team" });
    }
  }, []);
  const confirmTradeUp = useCallback(async () => {
    const q = tradeUp?.quote;
    if (!q?.ok) return;
    const opts = safeArray(q.options);
    const chosen = opts[tradeUp?.optIdx || 0] || null;
    const giveIds = chosen ? chosen.give_pick_ids : q.give_pick_ids;
    setTradeUp((t) => ({ ...t, busy: true }));
    try {
      const res = await tradeForEntryDraftPick(q.target_overall, giveIds);
      applyResponse(res);
      setTradeUp(null);
    } catch (err) {
      setTradeUp((t) => ({ ...t, busy: false, error: err?.response?.data?.detail || err?.message || "Trade failed" }));
    }
  }, [tradeUp, applyResponse]);

  const acceptTradeOffer = useCallback(async (offer) => {
    setTradeAccepting(true);
    setError("");
    try {
      const res = await acceptEntryDraftTrade(offer);
      applyResponse(res);
    } catch (err) {
      setError(err?.response?.data?.detail || err?.message || "Trade failed");
    } finally {
      setTradeAccepting(false);
    }
  }, [applyResponse]);

  const handleStart = useCallback(async () => {
    setLoadingOp("start");
    setError("");
    try {
      const res = draft.draft_started ? { draft } : await startEntryDraft();
      applyResponse(res);
      setStage("board");
      window.setTimeout(() => setStage("live"), 1600);
    } catch (e) {
      setError(e?.message || "Failed to start draft");
    } finally {
      setLoadingOp(null);
    }
  }, [applyResponse, draft]);

  const runCpuPick = useCallback(async () => {
    if (simLock.current) return false;
    simLock.current = true;
    setLoadingOp("cpu");
    setError("");
    try {
      const res = await submitCpuDraftPick();
      applyResponse(res);
      return true;
    } catch (e) {
      clockAutoPickPickRef.current = null;
      const detail = e?.response?.data?.detail || e?.message || "CPU pick failed";
      const msg = String(Array.isArray(detail) ? detail.join(" ") : detail);
      if (/user.*on the clock|make a selection/i.test(msg)) {
        try {
          const sync = await getEntryDraftState();
          applyResponse(sync);
          setError("");
        } catch {
          setError(msg);
        }
      } else {
        setError(msg);
      }
      return false;
    } finally {
      simLock.current = false;
      setLoadingOp(null);
    }
  }, [applyResponse]);

  const simToUser = useCallback(async () => {
    if (simLock.current || draftDone) return;
    if (isUserPick) {
      setError("You are already on the clock.");
      return;
    }
    simLock.current = true;
    setLoadingOp("simUser");
    setError("");
    try {
      const res = await simEntryDraftToUserPick();
      applyResponse(res);
    } catch (e) {
      const detail = e?.response?.data?.detail || e?.message || "Sim failed";
      const msg = String(Array.isArray(detail) ? detail.join(" ") : detail);
      if (/user.*on the clock|make a selection/i.test(msg)) {
        try {
          const sync = await getEntryDraftState();
          applyResponse(sync);
          setError("");
        } catch {
          setError(msg);
        }
      } else {
        setError(msg);
      }
    } finally {
      simLock.current = false;
      setLoadingOp(null);
    }
  }, [applyResponse, draftDone, isUserPick]);

  // Clubs keep picking on their own clock, so a press that lands mid-pick waits its turn.
  const [wantMine, setWantMine] = useState(false);
  useEffect(() => {
    if (!wantMine || loading) return;
    setWantMine(false);
    if (!isUserPick) simToUser();
  }, [wantMine, loading, isUserPick, simToUser]);

  const executeSimFullDraft = useCallback(async () => {
    if (simLock.current || draftDone) return;
    simLock.current = true;
    setLoadingOp("complete");
    setError("");
    try {
      const res = await completeEntryDraft();
      applyResponse(res);
      setStage("recap");
    } catch (e) {
      setError(e?.message || "Complete draft failed");
    } finally {
      setLoadingOp(null);
      simLock.current = false;
    }
  }, [applyResponse, draftDone]);

  const requestSimFullDraft = useCallback(() => {
    if (simLock.current || draftDone) return;
    setConfirmDialog({
      title: "Complete draft",
      message: "Complete the entire remaining draft? This may skip your picks.",
      confirmLabel: "Complete draft",
      danger: true,
      onConfirm: () => {
        setConfirmDialog(null);
        executeSimFullDraft();
      },
    });
  }, [draftDone, executeSimFullDraft]);

  const handleUserDraft = useCallback(async (prospect, { autoOnClock = false } = {}) => {
    const pick = prospect || (autoOnClock ? (resolveAvailableProspect(selectedAvailable, available) || available[0]) : null);
    if (!pick) {
      setError(autoOnClock ? "Pick clock expired — no prospect available to auto-select." : "Select a prospect to draft.");
      return;
    }
    if (draftDone) {
      setError("Draft is already complete.");
      return;
    }
    if (!isUserPick) {
      setError("It is not your pick on the clock.");
      return;
    }
    if (simLock.current) return;
    simLock.current = true;
    const pid = getId(pick);
    setLoadingOp("submit");
    setError("");
    try {
      const res = await submitDraftPick({
        player_id: pid || "",
        pick_round: currentPick?.round || currentRound,
        pick_overall: currentPick?.overall_pick || draft.overall_pick,
        request_id: `${draft?.draft_id || "draft"}:${currentPick?.pick_id || currentPick?.overall_pick || draft.overall_pick}:${pid || "auto"}`,
      });
      applyResponse(res);
      setSelectedAvailable(null);
    } catch (e) {
      if (autoOnClock) clockAutoPickPickRef.current = null;
      setError(e?.message || "Pick failed");
    } finally {
      simLock.current = false;
      setLoadingOp(null);
    }
  }, [
    applyResponse,
    available,
    currentPick,
    currentRound,
    draft.overall_pick,
    draft?.draft_id,
    draftDone,
    isUserPick,
    selectedAvailable,
  ]);

  const pickClockEnabled = stage === "live" && !draftDone && overallNow != null && overallNow !== "";
  const pickClockPaused = Boolean(tradeUp) || Boolean(confirmDialog);

  const onPickClockExpired = useCallback(() => {
    if (draftDone || !pickClockEnabled) return true;
    const pickKey = Number(currentPick?.overall_pick || draft.overall_pick || 0) || 0;
    if (pickKey && clockAutoPickPickRef.current === pickKey) return true;
    if (simLock.current || loading || clockAdvanceInFlightRef.current) return false;

    if (isUserPick) {
      setConfirmDialog(null);

      const pick = resolveAvailableProspect(selectedAvailable, available) || available[0];
      if (!pick && !available.length) {
        setError("Pick clock expired — no prospect available to auto-select.");
        return true;
      }
      if (pickKey) clockAutoPickPickRef.current = pickKey;
      clockAdvanceInFlightRef.current = true;
      void handleUserDraft(pick, { autoOnClock: true }).finally(() => {
        clockAdvanceInFlightRef.current = false;
      });
      return false;
    }

    if (pickKey) clockAutoPickPickRef.current = pickKey;
    clockAdvanceInFlightRef.current = true;
    void runCpuPick().finally(() => {
      clockAdvanceInFlightRef.current = false;
    });
    return false;
  }, [
    draftDone,
    pickClockEnabled,
    isUserPick,
    loading,
    currentPick?.overall_pick,
    draft.overall_pick,
    selectedAvailable,
    available,
    handleUserDraft,
    runCpuPick,
  ]);

  useEffect(() => {
    clockAutoPickPickRef.current = null;
    clockAdvanceInFlightRef.current = false;
  }, [overallNow]);

  const {
    secondsLeft: pickSecondsLeft,
    callTimeout: callPickTimeout,
    canTimeout: canPickTimeout,
  } = useDraftPickClock(
    overallNow,
    draftDone,
    pickClockEnabled,
    isUserPick,
    pickClockPaused,
    onPickClockExpired,
  );

  const clockTeamLabel = teamAbbrev(draft.current_team_id, draft.current_team_name)
    || draft.current_team_name
    || "Team";

  const simCurrentPick = useCallback(async () => {
    if (draftDone || loading || simLock.current) return;
    if (isUserPick) {
      const best = available[0];
      if (!best) {
        setError("No available prospect to auto-pick.");
        return;
      }
      setConfirmDialog({
        title: "Auto-select",
        message: "Auto-select the top available prospect for your pick?",
        confirmLabel: `Draft ${getPlayerName(best)}`,
        onConfirm: () => {
          setConfirmDialog(null);
          handleUserDraft(best);
        },
      });
      return;
    }
    await runCpuPick();
  }, [draftDone, loading, isUserPick, available, handleUserDraft, runCpuPick]);

  useEffect(() => {
    if (draftDone && stage === "live") setStage("recap");
  }, [draftDone, stage]);

  const onCompare = useCallback((p) => {
    const id = getId(p);
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].slice(-3)));
  }, []);



  const promptDraftProspect = useCallback((prospect) => {
    if (!prospect || draftDone || !isUserPick || simLock.current) return;
    const name = getPlayerName(prospect);
    const pickLabel = formatPick(currentPick?.overall_pick || draft.overall_pick);
    setConfirmDialog({
      title: "Are you sure?",
      message: [
        `Select ${name} with the ${pickLabel} pick? This can't be undone.`,
        [
          getPlayerPosition(prospect),
          resolveCurrentOvrLabel(prospect) ? `OVR ${resolveCurrentOvrLabel(prospect)}` : null,
          resolvePotentialOvrLabel(prospect) ? `POT ${resolvePotentialOvrLabel(prospect)}` : null,
          getRank(prospect) != null ? `Board #${getRank(prospect)}` : null,
          getTeamRank(prospect) != null ? `Your rank #${getTeamRank(prospect)}` : null,
          needGroups(needs).has(posGroupOf(getPlayerPosition(prospect))) ? "Fills a need" : null,
        ].filter(Boolean).join(" · "),
      ].filter(Boolean).join("\n"),
      confirmLabel: `Draft ${name}`,
      onConfirm: () => {
        setConfirmDialog(null);
        handleUserDraft(prospect);
      },
    });
  }, [
    draftDone,
    isUserPick,
    currentPick?.overall_pick,
    draft.overall_pick,
    handleUserDraft,
    needs,
  ]);

  const selectAny = useCallback((p) => {
    const taken = p?.overall_pick && p?.prospect_name;
    setSelectedCompletedPick(taken ? enrichPickFromBoard(p, draft) : null);
    setSelectedAvailable(taken ? null : p);
  }, [draft]);

  /* ---------- QoL: shortlist stars, "your target is gone" toast, keyboard ---------- */
  const [starOverrides, setStarOverrides] = useState({});
  const toggleStar = useCallback(async (p) => {
    const id = String(getId(p) || "");
    if (!id) return;
    const next = !isStarred(p, starOverrides);
    setStarOverrides((o) => ({ ...o, [id]: next }));
    if (next) shortlistSeenRef.current.set(id, { ...p, watchlist: true });
    else shortlistSeenRef.current.delete(id);
    try {
      await setProspectShortlist(id, next);
    } catch (err) {
      setStarOverrides((o) => ({ ...o, [id]: !next }));
      setError(err?.response?.data?.detail || err?.message || "Could not update your shortlist");
    }
  }, [starOverrides]);

  const [toasts, setToasts] = useState([]);
  const seenPickCountRef = useRef(completed.length);
  useEffect(() => {
    const before = seenPickCountRef.current;
    seenPickCountRef.current = completed.length;
    if (completed.length <= before) return;
    const fresh = completed
      .slice()
      .sort((a, b) => Number(a.overall_pick || 0) - Number(b.overall_pick || 0))
      .slice(before);
    const hits = fresh.filter((c) => {
      const id = String(c?.prospect_id || c?.selected_prospect_id || "");
      if (!id || String(c.team_id) === uid) return false;
      if (Object.prototype.hasOwnProperty.call(starOverrides, id)) return Boolean(starOverrides[id]);
      return shortlistSeenRef.current.has(id);
    });
    if (!hits.length) return;
    const add = hits.map((c) => ({
      id: `${c.overall_pick}-${Date.now()}`,
      text: `★ ${c.prospect_name || getPlayerName(c)} went #${c.overall_pick} to ${teamAbbrev(c.team_id, c.team_name)}`,
      pick: c,
    }));
    setToasts((t) => [...t, ...add].slice(-4));
    const ids = add.map((a) => a.id);
    const timer = setTimeout(() => setToasts((t) => t.filter((x) => !ids.includes(x.id))), 7000);
    return () => clearTimeout(timer);
  }, [completed, uid, starOverrides]);

  useEffect(() => {
    if (stage !== "live") return undefined;
    const onKey = (e) => {
      const tag = String(e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || e.metaKey || e.ctrlKey || e.altKey) return;
      if (confirmDialog || tradeUp) return;
      const k = e.key.toLowerCase();
      if (draftDone || loading) return;
      if (k === "s" && !isUserPick) { e.preventDefault(); simCurrentPick(); }
      else if (k === "m" && !isUserPick) { e.preventDefault(); simToUser(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stage, confirmDialog, tradeUp, draftDone, loading, isUserPick, simCurrentPick, simToUser]);

  const classPool = [...available, ...safeArray(completed)];

  const askClose = () => (confirmDialog?.onCancel ? confirmDialog.onCancel() : setConfirmDialog(null));

  if (stage === "live" && !draftDone) {
    return (
      <>
        <DraftRoom
          draft={draft}
          completed={completed}
          available={available}
          needs={needs}
          uid={uid}
          overallNow={overallNow}
          isUserPick={isUserPick}
          loading={loading}
          error={error}
          clock={{ left: pickSecondsLeft, canAdd: canPickTimeout, add: callPickTimeout }}
          revision={franchiseState?.prospect_revision}
          selected={selectedCompletedPick || stageProspect}
          onSelect={selectAny}
          compareIds={compareIds}
          onCompare={onCompare}
          stars={starOverrides}
          onStar={toggleStar}
          onDraft={promptDraftProspect}
          onNext={simCurrentPick}
          onGoToMine={() => setWantMine(true)}
          going={wantMine || loadingOp === "simUser"}
          onFinish={requestSimFullDraft}
          onBack={onBack}
          onCall={openTradeUp}
          onHub={openPickInTradeHub}
          onAccept={acceptTradeOffer}
          accepting={tradeAccepting}
        />
        <PickTrade
          trade={tradeUp}
          onChoose={(i) => setTradeUp((t) => ({ ...t, optIdx: i }))}
          onConfirm={confirmTradeUp}
          onHub={openPickInTradeHub}
          onClose={() => setTradeUp(null)}
        />
        <DraftAsk ask={confirmDialog && { ...confirmDialog, onCancel: askClose }} loading={loading} />
        {toasts.length ? (
          <div className="dk dr-toasts" aria-live="polite">
            {toasts.map((t) => (
              <button type="button" key={t.id} onClick={() => { selectAny(t.pick); setToasts((all) => all.filter((x) => x.id !== t.id)); }}>{t.text}</button>
            ))}
          </div>
        ) : null}
      </>
    );
  }

  return (
    <ProspectClassContext.Provider value={classPool}>
    <section className={`${PREFIX}-root`}>
      {null}
      <ProspectVisualStyles />

      <CommandBar
        franchiseState={franchiseState}
        draft={draft}
        currentRound={currentRound}
        overallNow={overallNow}
        completedCount={completed.length}
        totalPicks={totalPicks}
        draftDone={draftDone}
        isUserPick={isUserPick}
        pickSecondsLeft={pickSecondsLeft}
        clockEnabled={pickClockEnabled}
        clockTeamLabel={clockTeamLabel}
        canPickTimeout={canPickTimeout}
        onPickTimeout={callPickTimeout}
        clockLoading={loading}
        onBack={onBack}
      />

      {stage === "intro" ? (
        <main className={`${PREFIX}-intro`}>
          <div className={`${PREFIX}-seal`}>{draftYearLabel(draft) || "NHL"}</div>
          <h1>Entry Draft</h1>
          {(draft.location || draft.class_strength) ? (
            <p>{[draft.location, draft.class_strength].filter(Boolean).join(" · ")}</p>
          ) : null}
          {orderNote ? <p className={`${PREFIX}-muted`}>{orderNote}</p> : null}
          {storylines.length ? (
            <div className={`${PREFIX}-intro-lines`}>
              {storylines.map((s, i) => <span key={i}>{s}</span>)}
            </div>
          ) : null}
          {error ? <p className={`${PREFIX}-error`}>{error}</p> : null}
          <button type="button" className={`nhlcal-advance-button`} disabled={loading} onClick={handleStart}>
            <Icon name="next" size={13} />
            {loadingOp === "start" ? LOADING_COPY.start : draft.draft_started ? "Enter draft floor" : "Open the floor"}
          </button>
        </main>
      ) : null}

      {stage === "recap" ? (
        <RecapShow
          draft={draft}
          completed={completed}
          userPicks={userPicks}
          draftOrder={draftOrder}
          userTeamId={uid}
          franchiseState={franchiseState}
          onContinue={onContinue}
        />
      ) : null}

    </section>
    </ProspectClassContext.Provider>
  );
}
