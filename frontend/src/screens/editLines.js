import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import { gameConfirm } from "../components/common/gameConfirm";
import { UnitReadout } from "../components/dossier/PlayerRecord";
import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS, teamNameToNhlAbbr } from "../game/constants";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import { CHEMISTRY_HIGH, CHEMISTRY_MID, chemistryLabel } from "../utils/chemistryScale";
import { DEFAULT_SHARES, PLANNING_MINUTES, SHARE_LIMITS, editShares, projectWorkloads, shareLimits, shownShare, validShares, COACH_CONTROL, LINE_ROLES, PAIR_ROLES, lineRoleOf, pairRoleOf, chemGrade, gradeTone } from "../utils/lineDeployment";
import AhlDevelopment from "./ahl/AhlDevelopment";
import { getAhlLines, getFranchiseChemistry, getLinesHub, previewFranchiseChemistry, saveAhlLines, saveFranchiseLines } from "../services/franchiseService";
import { getFranchiseSessionId, readSessionLineupCache, writeSessionLineupCache } from "../services/api";
import TeamLinesViewer from "../components/franchise/lines/TeamLinesViewer";
import StrategyBoard from "../components/franchise/lines/StrategyBoard";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import { overallTierClass } from "../utils/ratingTier";
import { getBaseOverall, getOverallDrop, getOverallTooltip, getUniversalOverall } from "../utils/playerOverall";

const LINEUP_KIND = "even_strength";
const HISTORY_LIMIT = 25;
const GROUPS = ["forwards", "defense", "goalies"];
const LINEUP_MODES = { ALL: "all", FORWARDS: "forwards", DEFENSE: "defense", GOALIES: "goalies" };
const AUTO_MODES = [["overall", "Best Overall"], ["chemistry", "Best Chemistry"], ["position", "Position Safe"], ["roles", "Balanced Roles"]];
const TABS = ["unit", "fit", "player", "warnings"];
// Shared scale (utils/chemistryScale) — same cut points as the Chemistry report.
const LINK_STRONG = CHEMISTRY_HIGH;
const LINK_FORMING = CHEMISTRY_MID;
// Was 8: inflated unsaved projections, so chemistry 'dropped' on save when the
// backend scored the real lineup. Projections now aim at the backend number.
const CHEM_DISPLAY_LIFT = 0;
const NEW_PAIR_FAMILIARITY = 34;

function numberOrNull(value) {
  if (value == null || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}
function percentOrNull(value) {
  const n = numberOrNull(value);
  if (n == null) return null;
  return Math.round(n > 0 && n <= 1.5 ? n * 100 : n);
}
function clamp(value, min = 0, max = 100) { return Math.max(min, Math.min(max, Math.round(Number(value) || 0))); }
function canonicalPlayerId(value) {
  const s = String(value || "").trim();
  if (!s) return "";
  return /^\d+$/.test(s) ? `NHL_${s}` : s;
}
function shortText(value, limit = 15) { return String(value || "").trim().split(/\s+/).filter(Boolean).slice(0, limit).join(" "); }
function lastName(value) {
  const parts = String(value || "").trim().split(/\s+/).filter(Boolean);
  if (parts.length < 2) return String(value || "");
  return parts.slice(1).join(" ");
}
function shortRole(role) {
  let value = String(role || "—").trim();
  if (!value || value === "—" || value === "-") return "";
  value = value
    .replace(/ELITE[_ ]?FRANCHISE(?:[_ ]?PLAYER)?/gi, "Elite")
    .replace(/POWER[_ ]?FORWARD/gi, "PWF")
    .replace(/TWO[-_ ]?WAY[_ ]?FORWARD/gi, "2WF")
    .replace(/TWO[-_ ]?WAY[_ ]?DEFENSEMAN/gi, "2WD")
    .replace(/DEFENSIVE[_ ]?DEFENSEMAN/gi, "DD")
    .replace(/OFFENSIVE[_ ]?DEFENSEMAN/gi, "OD")
    .replace(/PLAYMAKER/gi, "PM")
    .replace(/SNIPER/gi, "SN")
    .replace(/GRINDER/gi, "GR")
    .replace(/ENFORCER/gi, "EN")
    .replace(/GOALTENDER|GOALIE/gi, "G")
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return value.slice(0, 14);
}
function roleMixLabel(players) {
  const roles = [...new Set(players.map((player) => roleName(player)).filter(Boolean))];
  if (!roles.length) return "—";
  if (roles.length <= 3) return roles.join(" · ");
  return `${roles.slice(0, 3).join(" · ")} +${roles.length - 3}`;
}
const ROLE_NAMES = {
  playmaker: "Playmaker", sniper: "Sniper", power_forward: "Power forward", grinder: "Grinder",
  enforcer: "Enforcer", two_way: "Two-way", offensive_d: "Offensive D", shutdown: "Shutdown D",
  puck_mover: "Puck mover", net_front: "Net-front",
};
function roleName(player) {
  // Backend role read from the player's ratings (archetype is a random draw).
  if (player?.play_role_label) return String(player.play_role_label);
  const sources = [player?.playstyle, player?.archetype, player?.chemistry_profile?.playstyle, player?.role, player?.player_role];
  for (const raw of sources) {
    const key = styleKey(raw);
    if (!key || key === "—") continue;
    const mapped = PLAYSTYLE_ALIASES[key] || Object.entries(PLAYSTYLE_ALIASES).find(([alias]) => key.includes(alias))?.[1];
    if (mapped && ROLE_NAMES[mapped]) {
      if (mapped === "two_way") return isDefense(player?.position) ? "Two-way D" : "Two-way F";
      return ROLE_NAMES[mapped];
    }
  }
  const fallback = String(player?.role || "").replace(/_/g, " ").trim().toLowerCase();
  return fallback && fallback !== "—" ? fallback.charAt(0).toUpperCase() + fallback.slice(1) : "";
}
function slotMeta(player) {
  const bits = [];
  const role = roleName(player);
  const hand = String(player?.handedness || "").replace(/[—-]/g, "").trim().toUpperCase();
  if (role) bits.push(role);
  if (hand === "L" || hand === "R") bits.push(hand);
  return bits.join(" · ") || "—";
}
function playerName(player, index) {
  const direct = player?.name || player?.fullName || player?.full_name || player?.player_name;
  if (direct) return String(direct);
  const combined = `${player?.first_name || player?.firstName || ""} ${player?.last_name || player?.lastName || ""}`.trim();
  return combined || `Player ${index + 1}`;
}
function normalizeKey(value) {
  return String(value || "").trim().toLowerCase().replace(/[\s-]+/g, "_");
}
function isHealthyStatus(value) {
  const key = normalizeKey(value);
  return !key || ["healthy", "health", "none", "available", "active", "ok", "ready"].includes(key);
}
function normalizeAvailability(player) {
  const availabilityStatus = typeof player?.availability === "string"
    ? player.availability
    : (player?.availability_status || player?.status || player?.roster_status || "");
  const statusKey = normalizeKey(availabilityStatus);
  const injuryStatusKey = normalizeKey(player?.injury_status || player?.health_status || "");
  const gamesRemaining = Math.max(
    0,
    Number(player?.injury_games_remaining ?? player?.games_remaining ?? player?.days_remaining ?? 0) || 0
  );
  const injuredByFlag =
    player?.injured === true ||
    player?.is_injured === true ||
    player?.isInjured === true ||
    gamesRemaining > 0;
  const injuredByStatus =
    (!isHealthyStatus(injuryStatusKey) && (
      injuryStatusKey.includes("injur") ||
      injuryStatusKey.includes("day_to_day") ||
      injuryStatusKey.includes("ltir") ||
      injuryStatusKey === "out"
    )) ||
    statusKey.includes("injur") ||
    statusKey.includes("day_to_day") ||
    statusKey.includes("ltir") ||
    statusKey === "out";
  const injured = injuredByFlag || injuredByStatus;
  const unavailable =
    player?.available === false ||
    player?.is_available === false ||
    player?.inactive === true ||
    player?.suspended === true ||
    player?.conduct_eligible_to_play === false ||
    statusKey.includes("unavailable") ||
    statusKey.includes("inactive") ||
    statusKey.includes("suspended") ||
    statusKey.includes("leave") ||
    statusKey === "out";
  const scratched =
    player?.scratched === true ||
    player?.is_scratched === true ||
    player?.isScratched === true ||
    statusKey.includes("scratch");
  if (injured) return { key: "injured", label: "Injured", placeable: false, reason: "Injured players cannot be placed." };
  if (player?.conduct_eligible_to_play === false || statusKey.includes("suspended")) {
    return {
      key: "suspended",
      label: statusKey.includes("leave") ? "Leave" : "Suspended",
      placeable: false,
      reason: "Player cannot dress during leave / league suspension.",
    };
  }
  if (statusKey.includes("leave")) {
    return { key: "leave", label: "Leave", placeable: false, reason: "Player is on administrative leave." };
  }
  if (unavailable) return { key: "unavailable", label: "Unavailable", placeable: false, reason: "This player is unavailable." };
  if (scratched) return { key: "scratched", label: "Scratched", placeable: true, reason: "This player is scratched." };
  return { key: "active", label: "Active", placeable: true, reason: "Player is available." };
}
function normalizePlayer(player, index) {
  const name = playerName(player, index);
  const profile = player?.chemistry_profile || player?.chemistryProfile || null;
  const overall = Math.round(numberOrNull(getUniversalOverall(player)) ?? numberOrNull(player?.rating) ?? 0);
  const baseOverall = Math.round(numberOrNull(getBaseOverall(player)) ?? overall);
  const availability = normalizeAvailability(player);
  const rawId = player?.id ?? player?.player_id ?? player?._id ?? name;
  const id = canonicalPlayerId(rawId) || String(rawId || name);
  return ensurePlayerHeadshotFields({
    ...player,
    id,
    player_id: id,
    name,
    position: String(player?.position || player?.pos || "F").toUpperCase(),
    overall,
    ovr: overall,
    effective_ovr: overall,
    base_ovr: baseOverall,
    overall_drop: Math.max(0, Math.round(numberOrNull(getOverallDrop(player)) ?? 0)),
    handedness: String(player?.handedness || player?.shoots || player?.shot || "—").toUpperCase(),
    role: player?.role || player?.player_role || player?.archetype || "—",
    chemistry_profile: profile,
    chemistry_relationships:
      player?.chemistry_relationships || player?.chemistryRelationships || profile?.chemistry_relationships || null,
    chemistry_contract_missing: !profile,
    personality: profile?.personality || player?.personality || null,
    playstyle: player?.archetype || player?.playstyle || profile?.playstyle || null,
    morale: percentOrNull(profile?.morale ?? player?.morale),
    fatigue: percentOrNull(player?.fatigue ?? player?.tiredness ?? profile?.fatigue),
    confidence: percentOrNull(profile?.confidence ?? player?.confidence),
    role_satisfaction: percentOrNull(profile?.role_satisfaction ?? player?.role_satisfaction),
    coach_trust: percentOrNull(profile?.coach_trust ?? player?.coach_trust),
    scratched: availability.key === "scratched",
    availability,
  });
}
function stripUnitSlots(lines, players) {
  const valid = new Set((players || []).map((player) => String(player.id)));
  return (Array.isArray(lines) ? lines : []).map((line) => {
    const slots = { ...(line?.slots || {}) };
    for (const slot of Object.keys(slots)) {
      if (slots[slot] && !valid.has(String(slots[slot]))) slots[slot] = "";
    }
    return { ...line, slots };
  });
}
function liveNhlPlayers(franchiseState, props) {
  const organizations = franchiseState?.roster_browser?.organizations || [];
  const teamId = String(franchiseState?.user_team_id || "");
  const organization = organizations.find((candidate) => String(candidate?.team_id || "") === teamId);
  const live = Array.isArray(organization?.nhl) ? organization.nhl : [];
  if (live.length) return live.map(normalizePlayer);
  const lean = Array.isArray(franchiseState?.roster) ? franchiseState.roster : [];
  if (lean.length) return lean.map(normalizePlayer);
  return getRosterPlayers(props);
}
function getRosterPlayers(props) {
  const source = props.players || props.roster || props.team?.players || props.team?.roster || props.currentTeam?.players || props.currentTeam?.roster || props.franchise?.team?.roster || props.universe?.userTeam?.roster || [];
  return Array.isArray(source) ? source.map(normalizePlayer) : [];
}
function profileValue(player, key, fallback = null) {
  const profile = player?.chemistry_profile || {};
  const raw = profile[key] ?? profile[String(key).replaceAll("_", "")] ?? player?.[key];
  return percentOrNull(raw) ?? fallback;
}
function getCountry(player) { return player?.nationality || player?.nationality_code || player?.country || player?.birth_country || player?.birthCountry || player?.nation || "—"; }
function isForward(pos) { return ["C", "LW", "RW", "F"].includes(String(pos || "").toUpperCase()); }
function isDefense(pos) { return ["LD", "RD", "D"].includes(String(pos || "").toUpperCase()); }
function isGoalie(pos) { return String(pos || "").toUpperCase() === "G"; }
function goalieSlot(slot) { return ["Starter", "Backup", "Third"].includes(slot); }
function posFit(player, slot) {
  if (!player) return false;
  if (goalieSlot(slot)) return isGoalie(player.position);
  if (["LD", "RD"].includes(slot)) return isDefense(player.position);
  if (["LW", "C", "RW"].includes(slot)) return isForward(player.position);
  return false;
}
function idealScore(player, slot) {
  if (!player) return 0;
  const pos = player.position;
  const overall = Number(player.overall) || 0;
  const elite = overall >= 84;
  if (goalieSlot(slot)) return pos === "G" ? 100 : 0;
  if (pos === slot) return 100;
  if (slot === "C" && isForward(pos)) return elite ? 88 : 78;
  if (["LW", "RW"].includes(slot) && isForward(pos)) return elite ? 90 : 82;
  if (["LD", "RD"].includes(slot) && isDefense(pos)) return elite ? 92 : 80;
  return 0;
}
function chemistryFitScore(player, slot) {
  const overall = Number(player?.overall) || 0;
  const psych = isStubPsych(player) ? 68 : (profileValue(player, "morale", 68) ?? 68);
  return clamp(idealScore(player, slot) * 0.5 + overall * 0.35 + psych * 0.15);
}

/* ---------------------------------------------------------------------------
   Player-to-player links.
   Familiarity is the real bond: chemistry_relationships[otherId] grows daily
   while two players share a line. When the backend report already scored this
   exact pair we use that; otherwise we project from familiarity + profile.
--------------------------------------------------------------------------- */
const STYLE_SYNERGY = {
  sniper: { playmaker: 11, puck_mover: 7, power_forward: 6, net_front: 6, two_way: 5, sniper: -3 },
  playmaker: { sniper: 11, net_front: 9, power_forward: 7, puck_mover: 5, two_way: 5, playmaker: -2 },
  power_forward: { playmaker: 7, sniper: 6, grinder: 5, two_way: 4, power_forward: -2 },
  net_front: { playmaker: 9, sniper: 6, puck_mover: 5, net_front: -3 },
  puck_mover: { shutdown: 12, sniper: 7, playmaker: 5, puck_mover: -3 },
  shutdown: { puck_mover: 12, offensive_d: 10, two_way: 4, shutdown: -2 },
  offensive_d: { shutdown: 10, two_way: 3, offensive_d: -4 },
  two_way: { shutdown: 5, playmaker: 5, sniper: 5, power_forward: 4, two_way: 3 },
  grinder: { power_forward: 5, enforcer: 4, two_way: 3, grinder: -2 },
  enforcer: { grinder: 4, enforcer: -4 },
};
const PERSONALITY_SYNERGY = {
  leader: { young_gun: 10, quiet_pro: 6, high_ego_star: -4, leader: -3 },
  glue_guy: { high_ego_star: 8, hot_head: 7, young_gun: 6, glue_guy: 3 },
  high_ego_star: { glue_guy: 8, quiet_pro: 4, high_ego_star: -14, hot_head: -8 },
  hot_head: { glue_guy: 7, leader: 5, hot_head: -10 },
  young_gun: { leader: 10, veteran: 8, young_gun: -3 },
  quiet_pro: { leader: 6, glue_guy: 4 },
  veteran: { young_gun: 8, veteran: 2 },
};
function styleKey(value) { return normalizeKey(value); }
const PLAYSTYLE_ALIASES = {
  pm: "playmaker", playmaker: "playmaker",
  sn: "sniper", sniper: "sniper",
  pwf: "power_forward", power_forward: "power_forward", power: "power_forward",
  gr: "grinder", grinder: "grinder", enforcer: "enforcer",
  tw: "two_way", "2wf": "two_way", "2wd": "two_way", two_way: "two_way", two_way_f: "two_way", two_way_d: "two_way",
  od: "offensive_d", offensive_d: "offensive_d", offensive_defenseman: "offensive_d",
  dd: "shutdown", defensive_d: "shutdown", defensive_defenseman: "shutdown", shutdown: "shutdown",
  puck_mover: "puck_mover",
  net_front: "net_front",
};
const PERSONALITY_ALIASES = {
  young_skilled: "young_gun", young_gun: "young_gun",
  quiet_professional: "quiet_pro", quiet_pro: "quiet_pro",
  veteran_stabilizer: "veteran", veteran: "veteran",
  intense_competitor: "hot_head", hot_head: "hot_head",
  streaky_confidence: "young_gun",
  leader: "leader", glue_guy: "glue_guy", high_ego_star: "high_ego_star",
};
function resolvePlaystyle(player) {
  const candidates = [
    player?.archetype,
    player?.role,
    player?.player_role,
    player?.playstyle,
    player?.chemistry_profile?.playstyle,
  ];
  for (const raw of candidates) {
    const key = styleKey(raw);
    if (!key) continue;
    if (PLAYSTYLE_ALIASES[key]) return PLAYSTYLE_ALIASES[key];
    for (const [alias, mapped] of Object.entries(PLAYSTYLE_ALIASES)) {
      if (key.includes(alias)) return mapped;
    }
  }
  return "";
}
function resolvePersonality(player) {
  const raw = player?.personality || player?.chemistry_profile?.personality || "";
  return PERSONALITY_ALIASES[styleKey(raw)] || styleKey(raw);
}
function isStubPsych(player) {
  const morale = profileValue(player, "morale", null);
  const confidence = profileValue(player, "confidence", null);
  const coach = profileValue(player, "coach_trust", null);
  return (morale == null || morale === 50) && (confidence == null || confidence === 50) && (coach == null || coach === 50);
}
function psychTerm(player, key) {
  if (isStubPsych(player)) return 68;
  return profileValue(player, key, 68) ?? 68;
}
function synergyFrom(table, a, b) {
  const keyA = styleKey(a);
  const keyB = styleKey(b);
  if (!keyA || !keyB) return 0;
  return Number(table?.[keyA]?.[keyB] ?? table?.[keyB]?.[keyA] ?? 0) || 0;
}
function playerLookupIds(player) {
  const ids = new Set();
  for (const raw of [player?.id, player?.player_id, player?._id]) {
    const s = String(raw || "").trim();
    if (!s) continue;
    ids.add(s);
    ids.add(canonicalPlayerId(s));
  }
  return ids;
}
function pairIndexKey(a, b) {
  const ids = [...new Set([...playerLookupIds(a), ...playerLookupIds(b)])].map(canonicalPlayerId).filter(Boolean).sort();
  if (ids.length < 2) return "";
  return `${ids[0]}|${ids[1]}`;
}
function backendPairRows(chemReport) {
  if (!chemReport) return [];
  const rows = [];
  const index = chemReport.pair_index;
  if (index && typeof index === "object") rows.push(...Object.values(index));
  const units = [...(Array.isArray(chemReport.lines) ? chemReport.lines : []), ...(Array.isArray(chemReport.pairs) ? chemReport.pairs : [])];
  for (const unit of units) {
    if (Array.isArray(unit?.pair_links)) rows.push(...unit.pair_links);
  }
  if (Array.isArray(chemReport.deployed_pair_links)) rows.push(...chemReport.deployed_pair_links);
  if (Array.isArray(chemReport.top_connections)) rows.push(...chemReport.top_connections);
  return rows;
}
function backendPairMatch(rows, a, b) {
  const wanted = new Set([...playerLookupIds(a), ...playerLookupIds(b)]);
  return rows.find((row) => {
    const idA = canonicalPlayerId(row.player_a_id || row.playerAId || "");
    const idB = canonicalPlayerId(row.player_b_id || row.playerBId || "");
    if (idA && idB && wanted.has(idA) && wanted.has(idB)) return true;
    const ids = (row.players || []).map((entry) => canonicalPlayerId(entry.id || entry.player_id || ""));
    return ids.length === 2 && ids.every((id) => wanted.has(id));
  }) || null;
}
function backendPairScore(chemReport, a, b) {
  if (!chemReport || !a || !b) return null;
  const key = pairIndexKey(a, b);
  const indexed = key ? chemReport?.pair_index?.[key] : null;
  const match = indexed || backendPairMatch(backendPairRows(chemReport), a, b);
  if (!match) return null;
  return {
    // Backend scores are shown as-is so they match the Chemistry report.
    score: clamp(match.chemistry ?? 50),
    familiarity: numberOrNull(match.familiarity ?? match.scheme_fit?.familiarity),
    projected: false,
  };
}
function getFamiliarity(a, b) {
  const idsA = playerLookupIds(a);
  const idsB = playerLookupIds(b);
  const relA = a?.chemistry_relationships || {};
  const relB = b?.chemistry_relationships || {};
  for (const idB of idsB) {
    const direct = numberOrNull(relA[idB]);
    if (direct != null) return clamp(direct);
  }
  for (const idA of idsA) {
    const direct = numberOrNull(relB[idA]);
    if (direct != null) return clamp(direct);
  }
  return null;
}
function pairChemistry(a, b, chemReport, slotA, slotB) {
  if (!a || !b) return null;
  const live = backendPairScore(chemReport, a, b);
  const familiarity = live?.familiarity ?? getFamiliarity(a, b);
  const familiarityValue = familiarity == null ? 50 : familiarity;
  const styleA = resolvePlaystyle(a);
  const styleB = resolvePlaystyle(b);
  const distinctive = styleA && styleB && !(styleA === "two_way" && styleB === "two_way");
  // The backend pair score is the number the sim uses. It used to be swapped for a
  // frontend estimate whenever it fell between 55 and 70, which inflated links (and
  // the unit grade built from them) until the real report arrived and dropped it.
  void distinctive;
  if (live) {
    return { ...live, familiarity, fresh: familiarityValue <= NEW_PAIR_FAMILIARITY, a: a.id, b: b.id };
  }
  const morale = (psychTerm(a, "morale") + psychTerm(b, "morale")) / 2;
  const confidence = (psychTerm(a, "confidence") + psychTerm(b, "confidence")) / 2;
  const adapt = (psychTerm(a, "adaptability") + psychTerm(b, "adaptability")) / 2;
  const coach = (psychTerm(a, "coach_trust") + psychTerm(b, "coach_trust")) / 2;
  const known = new Set(["LW", "C", "RW", "LD", "RD"]);
  const position = known.has(slotA) && known.has(slotB) ? (idealScore(a, slotA) + idealScore(b, slotB)) / 2 : 70;
  const personality = synergyFrom(PERSONALITY_SYNERGY, resolvePersonality(a), resolvePersonality(b));
  const style = synergyFrom(STYLE_SYNERGY, styleA, styleB);
  const egoA = profileValue(a, "ego", 50) ?? 50;
  const egoB = profileValue(b, "ego", 50) ?? 50;
  const egoTension = egoA > 72 && egoB > 72 ? -12 : 0;
  const baseTerms = [
    { weight: 0.20, value: (morale + confidence) / 2 },
    { weight: 0.16, value: adapt },
    { weight: 0.20, value: position },
    { weight: 0.12, value: coach },
  ];
  if (familiarity != null) {
    baseTerms.unshift({ weight: 0.26, value: familiarity });
  }
  const weightSum = baseTerms.reduce((sum, term) => sum + term.weight, 0);
  const baseScore = baseTerms.reduce((sum, term) => sum + (term.weight / weightSum) * term.value, 0);
  const quality = ((Number(a.overall) || 70) + (Number(b.overall) || 70)) / 2;
  const qualityAdj = Math.max(-2, Math.min(2, (quality - 76) * 0.2));
  const score = clamp(baseScore + personality + style + egoTension + qualityAdj + CHEM_DISPLAY_LIFT);
  return { score, projected: true, familiarity, fresh: familiarityValue <= NEW_PAIR_FAMILIARITY, a: a.id, b: b.id };
}
function linkTier(score) {
  if (score == null) return "empty";
  if (score >= LINK_STRONG) return "strong";
  if (score >= LINK_FORMING) return "forming";
  return "weak";
}
function averageLinkScore(links) {
  const scores = links.map((link) => link.score).filter((score) => Number.isFinite(score));
  if (!scores.length) return null;
  return Math.round(scores.reduce((sum, score) => sum + score, 0) / scores.length);
}

function emptyLines(includeThird = false) {
  const goalieSlots = { Starter: "", Backup: "" };
  if (includeThird) goalieSlots.Third = "";
  return {
    forwards: [1, 2, 3, 4].map((n) => ({
      id: `f${n}`,
      name: `Line ${n}`,
      slots: { LW: "", C: "", RW: "" },
      toi_share: [33, 28, 22, 17][n - 1],
      zone: n <= 2 ? "offensive" : "defensive",
      usage: n <= 2 ? "attack" : "checking",
    })),
    defense: [1, 2, 3].map((n) => ({
      id: `d${n}`,
      name: `Pair ${n}`,
      slots: { LD: "", RD: "" },
      toi_share: [45, 33, 22][n - 1],
      pair_role: n === 1 ? "shutdown" : n === 2 ? "neutral" : "sheltered",
    })),
    goalies: [{ id: "g1", name: "Goalies", slots: goalieSlots }],
    coach_adjustments: "light",
  };
}
function cloneLines(state) {
  return {
    forwards: (state?.forwards || []).map((line) => ({ ...line, slots: { ...(line?.slots || {}) } })),
    defense: (state?.defense || []).map((line) => ({ ...line, slots: { ...(line?.slots || {}) } })),
    goalies: (state?.goalies || []).map((line) => ({ ...line, slots: { ...(line?.slots || {}) } })),
    coach_adjustments: state?.coach_adjustments || "light",
    ...(state?.goalie_plan ? { goalie_plan: { ...state.goalie_plan } } : {}),
  };
}
function snapshot(lineState, locks) { return { lineState: cloneLines(lineState), locks: { ...(locks || {}) } }; }
function snapshotKey(value) { return JSON.stringify(value || {}); }
function slotKey(group, lineId, slot) { return `${group}:${lineId}:${slot}`; }
function descriptors(state, showThird = true) {
  const rows = [];
  for (const group of GROUPS) for (const line of state?.[group] || []) for (const slot of Object.keys(line?.slots || {})) {
    if (slot === "Third" && !showThird) continue;
    rows.push({ key: slotKey(group, line.id, slot), group, lineId: line.id, lineName: line.name, slot, playerId: String(line.slots?.[slot] || "") });
  }
  return rows;
}
function findAssignment(state, playerId) { return descriptors(state, true).find((row) => row.playerId === String(playerId || "")) || null; }
function findSlot(state, key) { return descriptors(state, true).find((row) => row.key === key) || null; }
function setSlot(state, group, lineId, slot, value) {
  return { ...state, [group]: (state[group] || []).map((line) => line.id === lineId ? { ...line, slots: { ...line.slots, [slot]: String(value || "") } } : line) };
}
function removePlayer(state, playerId) {
  let next = state;
  for (const row of descriptors(state, true)) if (row.playerId === String(playerId || "")) next = setSlot(next, row.group, row.lineId, row.slot, "");
  return next;
}
function sanitizeLineup(state, players, includeThird = false) {
  const base = emptyLines(includeThird);
  const valid = new Set(players.map((player) => String(player.id)));
  let removed = 0;
  let retained = 0;
  const cleaned = {};
  for (const group of GROUPS) {
    const source = Array.isArray(state?.[group]) ? state[group] : [];
    cleaned[group] = base[group].map((fallback, index) => {
      const incoming = source.find((line) => String(line?.id || "") === fallback.id) || source[index] || {};
      const slots = {};
      for (const slot of Object.keys(fallback.slots)) {
        const id = String(incoming?.slots?.[slot] || "");
        if (id && valid.has(id)) { slots[slot] = id; retained += 1; }
        else { slots[slot] = ""; if (id) removed += 1; }
      }
      return { ...fallback, ...incoming, id: fallback.id, name: incoming?.name || fallback.name, slots };
    });
  }
  return { lineState: { ...cleaned, coach_adjustments: state?.coach_adjustments || "light", ...(state?.goalie_plan ? { goalie_plan: state.goalie_plan } : {}) }, removed, retained };
}
function duplicates(state) {
  const map = new Map();
  for (const row of descriptors(state, true)) if (row.playerId) map.set(row.playerId, [...(map.get(row.playerId) || []), row]);
  return [...map.entries()].filter(([, locations]) => locations.length > 1).map(([playerId, locations]) => ({ playerId, locations }));
}
function validateLineup(state, playerMap) {
  const errors = [];
  const warnings = [];
  for (const duplicate of duplicates(state)) errors.push({ key: `dup-${duplicate.playerId}`, text: "A player appears in multiple slots.", type: "duplicate" });
  for (const row of descriptors(state, true)) {
    if (!row.playerId) { warnings.push({ key: `missing-${row.key}`, text: `${row.lineName} needs ${row.slot}.`, type: "missing" }); continue; }
    const player = playerMap[row.playerId];
    if (!player) { errors.push({ key: `stale-${row.key}`, text: "A saved player no longer exists.", type: "stale" }); continue; }
    if (!posFit(player, row.slot)) errors.push({ key: `pos-${row.key}`, text: `${player.name} cannot play ${row.slot}.`, type: "position" });
    if (!player.availability?.placeable) errors.push({ key: `avail-${row.key}`, text: `${player.name} is unavailable.`, type: "availability" });
  }
  return { errors, warnings, incomplete: warnings.some((warning) => warning.type === "missing") };
}
function candidateScore(player, slot, mode, linePlayers = []) {
  const overall = Number(player?.overall) || 0;
  const position = idealScore(player, slot);
  const fit = chemistryFitScore(player, slot);
  const role = String(player?.role || "").toLowerCase();
  const duplicateRole = linePlayers.some((other) => String(other?.role || "").toLowerCase() === role);
  if (mode === "chemistry") {
    // Real pair math: score the candidate against everyone already in the unit.
    const bonds = linePlayers.map((other) => pairChemistry(player, other, null)?.score).filter(Number.isFinite);
    const bond = bonds.length ? bonds.reduce((sum, value) => sum + value, 0) / bonds.length : fit;
    return bond * 0.5 + overall * 0.3 + position * 0.2;
  }
  if (mode === "position") return position * 0.58 + overall * 0.42;
  if (mode === "roles") return overall * 0.48 + position * 0.4 + (duplicateRole ? -18 : 12);
  return overall * 0.72 + position * 0.28;
}
function chooseCandidate(candidates, slot, mode, linePlayers = []) {
  return [...candidates].filter((player) => posFit(player, slot)).sort((a, b) => candidateScore(b, slot, mode, linePlayers) - candidateScore(a, slot, mode, linePlayers) || String(a.name).localeCompare(String(b.name)))[0] || null;
}
function buildBestInitialLines(players, mode = "position", includeThird = false) {
  let state = emptyLines(includeThird);
  const eligible = players.filter((player) => player.availability?.placeable);
  const used = new Set();
  for (const row of descriptors(state, includeThird)) {
    const line = state[row.group].find((item) => item.id === row.lineId);
    const linePlayers = Object.values(line?.slots || {}).map((id) => players.find((player) => player.id === id)).filter(Boolean);
    const selected = chooseCandidate(eligible.filter((player) => !used.has(player.id)), row.slot, mode, linePlayers);
    if (!selected) continue;
    state = setSlot(state, row.group, row.lineId, row.slot, selected.id);
    used.add(selected.id);
  }
  return state;
}
function autoBuildState({ current, players, locks, mode, scope, includeThird }) {
  let next = cloneLines(current);
  const eligible = players.filter((player) => player.availability?.placeable);
  const matches = (row) => !scope || (row.group === scope.group && row.lineId === scope.lineId);
  const reserved = new Set();
  for (const row of descriptors(next, includeThird)) if ((!matches(row) || locks[row.key]) && row.playerId) reserved.add(row.playerId);
  for (const row of descriptors(next, includeThird)) if (matches(row) && !locks[row.key]) next = setSlot(next, row.group, row.lineId, row.slot, "");
  for (const row of descriptors(next, includeThird)) {
    if (!matches(row) || locks[row.key]) continue;
    const line = next[row.group].find((item) => item.id === row.lineId);
    const linePlayers = Object.values(line?.slots || {}).map((id) => eligible.find((player) => player.id === id)).filter(Boolean);
    const selected = chooseCandidate(eligible.filter((player) => !reserved.has(player.id)), row.slot, mode, linePlayers);
    if (!selected) continue;
    next = setSlot(next, row.group, row.lineId, row.slot, selected.id);
    reserved.add(selected.id);
  }
  return next;
}
function previewChanges(current, next, playerMap) {
  const before = new Map(descriptors(current, true).map((row) => [row.key, row]));
  return descriptors(next, true).filter((row) => (before.get(row.key)?.playerId || "") !== row.playerId).map((row) => ({ key: row.key, label: `${row.lineName} ${row.slot}`, before: playerMap[before.get(row.key)?.playerId]?.name || "Empty", after: playerMap[row.playerId]?.name || "Empty" }));
}
function backendChemistry(chemReport, players) {
  if (!chemReport || players.length < 2) return null;
  const ids = new Set(players.flatMap((player) => [...playerLookupIds(player)]));
  const rows = [...(Array.isArray(chemReport.lines) ? chemReport.lines : []), ...(Array.isArray(chemReport.pairs) ? chemReport.pairs : [])];
  const match = rows.find((row) => {
    const rowIds = (row.players || []).map((player) => canonicalPlayerId(player.id || player.player_id || ""));
    return rowIds.length >= 2 && rowIds.every((id) => ids.has(id)) && Math.abs(rowIds.length - players.length) <= 1;
  });
  if (!match) return null;
  const scheme = match.scheme_fit || {};
  return {
    // Backend scores are shown as-is so they match the Chemistry report.
    score: clamp(match.chemistry ?? 50),
    label: match.label || chemistryLabel(match.chemistry ?? 50),
    morale: percentOrNull(scheme.morale),
    roleBalance: percentOrNull(scheme.role_balance),
    positionFit: percentOrNull(scheme.position_fit),
    linemateFit: percentOrNull(scheme.linemate_compatibility),
    familiarity: percentOrNull(scheme.familiarity),
    coachFit: percentOrNull(scheme.coach_system_fit),
    usageSatisfaction: percentOrNull(scheme.usage_satisfaction),
    handednessFit: percentOrNull(scheme.handedness_fit),
    factors: Array.isArray(match.factors) ? match.factors : [],
    concerns: Array.isArray(match.concerns) ? match.concerns : [],
    fitRead: match.fit_read && match.fit_read.verdict ? match.fit_read : null,
    timeTogether: match.time_together && match.time_together.ceiling != null ? match.time_together : null,
    projected: false,
  };
}
function unitChemistryLabel(score) {
  return chemistryLabel(score);
}
function calculateUnitChemistry(players, unitType = "forward", chemReport = null) {
  const selected = players.filter(Boolean);
  const live = backendChemistry(chemReport, selected);
  if (live) return live;
  if (!selected.length) return { score: 0, label: "Empty", morale: null, roleBalance: 0, positionFit: 0, linemateFit: 0, familiarity: null, coachFit: null, usageSatisfaction: null, handednessFit: null, factors: [], concerns: ["Add players to calculate fit."], projected: true };
  const avgOverall = selected.reduce((sum, player) => sum + (Number(player.overall) || 0), 0) / selected.length;
  const moraleValues = selected.map((player) => profileValue(player, "morale", null)).filter((value) => value != null);
  const morale = moraleValues.length ? moraleValues.reduce((sum, value) => sum + value, 0) / moraleValues.length : null;
  const positions = selected.map((player) => player.position);
  // Fallback only (the preview endpoint scores real lineups): skill tier match, not archetype labels.
  const ovrs = selected.map((player) => Number(player.overall) || 0).filter((v) => v > 0);
  const roleBalance = ovrs.length > 1 ? clamp(100 - (Math.max(...ovrs) - Math.min(...ovrs)) * 4) : 70;
  let positionFit = 70;
  let handednessFit = null;
  if (unitType === "forward") positionFit = positions.includes("C") && positions.some((pos) => pos === "LW" || pos === "F") && positions.some((pos) => pos === "RW" || pos === "F") ? 94 : 68;
  if (unitType === "defense") {
    positionFit = positions.some((pos) => pos === "LD" || pos === "D") && positions.some((pos) => pos === "RD" || pos === "D") ? 94 : 62;
    const hands = selected.map((player) => player.handedness);
    handednessFit = hands.includes("L") && hands.includes("R") ? 95 : hands.length === 2 && hands[0] === hands[1] ? 58 : 75;
  }
  if (unitType === "goalie") positionFit = selected.every((player) => isGoalie(player.position)) ? 100 : 0;
  const linemateFit = clamp(selected.reduce((sum, player) => sum + (profileValue(player, "adaptability", 50) ?? 50), 0) / selected.length);
  const bonds = [];
  for (let i = 0; i < selected.length; i += 1) {
    for (let j = i + 1; j < selected.length; j += 1) {
      const bond = pairChemistry(selected[i], selected[j], chemReport)?.score;
      if (Number.isFinite(bond)) bonds.push(bond);
    }
  }
  const score = bonds.length
    ? clamp(bonds.reduce((sum, value) => sum + value, 0) / bonds.length)
    : clamp(avgOverall * 0.34 + (morale ?? 50) * 0.16 + roleBalance * 0.14 + positionFit * 0.22 + linemateFit * 0.14);
  const label = unitChemistryLabel(score);
  const concerns = [];
  const factors = [];
  if (positionFit < 75) concerns.push("Position balance needs work.");
  if (roleBalance < 60) concerns.push("Skill levels don't match.");
  const moraleIsReal = selected.some((player) => !isStubPsych(player));
  if (moraleIsReal && morale != null && morale < 48) concerns.push("Unit morale is low.");
  if (!concerns.length) factors.push("Position balance supports this unit.");
  if (roleBalance >= 70) factors.push("Linemates are on the same skill tier.");
  return { score, label, morale: morale == null ? null : clamp(morale), roleBalance, positionFit, linemateFit, familiarity: null, coachFit: null, usageSatisfaction: null, handednessFit, factors, concerns, projected: true };
}
function unitWarnings(line, group, playerMap, chemReport, duplicateIds) {
  const warnings = [];
  const entries = Object.entries(line?.slots || {});
  const players = entries.map(([slot, id]) => ({ slot, player: playerMap[String(id || "")] })).filter((entry) => entry.player);
  for (const [slot, id] of entries) {
    if (!id) { warnings.push({ key: `missing-${line.id}-${slot}`, level: "error", text: `${line.name} needs ${slot}.` }); continue; }
    const player = playerMap[String(id)];
    if (!player) { warnings.push({ key: `stale-${line.id}-${slot}`, level: "error", text: "This assignment is stale." }); continue; }
    if (!posFit(player, slot)) warnings.push({ key: `invalid-${line.id}-${slot}`, level: "error", text: `${player.name} cannot play ${slot}.` });
    if (!player.availability?.placeable) warnings.push({ key: `unavailable-${line.id}-${slot}`, level: "error", text: `${player.name} is unavailable.` });
    if (duplicateIds.has(player.id)) warnings.push({ key: `duplicate-${line.id}-${slot}`, level: "error", text: `${player.name} is duplicated.` });
  }
  if (group === "defense" && players.length === 2) {
    const hands = players.map((entry) => entry.player.handedness);
    if (hands[0] && hands[1] && hands[0] === hands[1]) warnings.push({ key: `hands-${line.id}`, level: "advisory", text: `Both D shoot ${String(hands[0]).startsWith("L") ? "left" : "right"}: one plays his off side. Allowed, slightly weaker breakouts.` });
  }
  const type = group === "defense" ? "defense" : group === "goalies" ? "goalie" : "forward";
  const chemistry = calculateUnitChemistry(players.map((entry) => entry.player), type, chemReport);
  if (!chemistry.projected && chemistry.score > 0 && chemistry.score < 58) warnings.push({ key: `chem-${line.id}`, level: "advisory", text: "These players haven't clicked yet: weak chemistry so far." });
  return warnings;
}
function sortPoolPlayers(list, sort, focusSlot) {
  const order = { G: 0, LD: 1, RD: 2, D: 3, C: 4, LW: 5, RW: 6, F: 7 };
  return [...list].sort((a, b) => {
    if (sort === "position") return (order[a.position] ?? 9) - (order[b.position] ?? 9) || a.name.localeCompare(b.name);
    if (sort === "morale") return (b.morale ?? -Infinity) - (a.morale ?? -Infinity) || b.overall - a.overall;
    if (sort === "chemistry" && focusSlot) return chemistryFitScore(b, focusSlot) - chemistryFitScore(a, focusSlot) || b.overall - a.overall;
    return b.overall - a.overall || a.name.localeCompare(b.name);
  });
}
export function teamIdentity(franchiseState, props) {
  const team = franchiseState?.user_team || franchiseState?.team || franchiseState?.current_team || props.currentTeam || props.team || {};
  const name = team?.name || team?.team_name || franchiseState?.user_team_name || "";
  return {
    abbreviation: String(team?.abbreviation || team?.abbr || franchiseState?.user_team_abbreviation || franchiseState?.user_team_abbr || teamNameToNhlAbbr(name) || "TEAM").slice(0, 4),
    // Bundled transparent logos first; remote team.logo URLs can be JPGs on a white plate.
    logo: resolveFranchiseTeamLogo(team, name) || team?.logo || team?.logo_url || team?.logoUrl || team?.team_logo || null,
  };
}

export function EditLinesStyles() {
  return null;
}

/* ---------------------------------------------------------------------------
   Formation geometry. All values are percentages of the unit container so the
   board scales with the workspace instead of relying on fixed pixel columns.
--------------------------------------------------------------------------- */
const FWD_GEO = {
  LW: { left: 0, top: 6, width: 27, height: 76, cx: 13.5, cy: 44 },
  C: { left: 36.5, top: 6, width: 27, height: 76, cx: 50, cy: 44 },
  RW: { left: 73, top: 6, width: 27, height: 76, cx: 86.5, cy: 44 },
};
const DEF_GEO = {
  LD: { left: 0, top: 6, width: 42, height: 76, cx: 21, cy: 44 },
  RD: { left: 58, top: 6, width: 42, height: 76, cx: 79, cy: 44 },
};
const GOALIE_GEO = {
  Starter: { left: 0, top: 6, width: 29, height: 76 },
  Backup: { left: 35.5, top: 6, width: 29, height: 76 },
  Third: { left: 71, top: 6, width: 29, height: 76 },
};
const PP_GEO = {
  LW: { left: 11, top: 26, width: 21, height: 30, cx: 21.5, cy: 41 },
  C: { left: 39, top: 2, width: 21, height: 30, cx: 49.5, cy: 17 },
  RW: { left: 67, top: 26, width: 21, height: 30, cx: 77.5, cy: 41 },
  LD: { left: 26, top: 68, width: 21, height: 30, cx: 36.5, cy: 83 },
  RD: { left: 54, top: 68, width: 21, height: 30, cx: 64.5, cy: 83 },
};
const PK_GEO = {
  F1: { left: 14, top: 5, width: 26, height: 38, cx: 27, cy: 24 },
  F2: { left: 58, top: 5, width: 26, height: 38, cx: 71, cy: 24 },
  D1: { left: 14, top: 57, width: 26, height: 38, cx: 27, cy: 76 },
  D2: { left: 58, top: 57, width: 26, height: 38, cx: 71, cy: 76 },
};
const FWD_LINKS = [["LW", "C"], ["C", "RW"], ["LW", "RW"]];
const DEF_LINKS = [["LD", "RD"]];
const PP_LINKS = [["LW", "C"], ["C", "RW"], ["LW", "RW"], ["LD", "RD"]];
const PK_LINKS = [["F1", "F2"], ["D1", "D2"], ["F1", "D1"], ["F2", "D2"]];

function cardStyle(geo) {
  if (geo.width == null) return { left: `${geo.left}%`, top: `${geo.top}%` };
  return { left: `${geo.left}%`, top: `${geo.top}%`, width: `${geo.width}%`, height: `${geo.height}%` };
}
function buildLinks(pairs, geo, slotPlayers, chemReport) {
  return pairs.map(([slotA, slotB]) => {
    const a = slotPlayers[slotA];
    const b = slotPlayers[slotB];
    const bond = a && b ? pairChemistry(a, b, chemReport, slotA, slotB) : null;
    const tier = bond ? linkTier(bond.score) : "empty";
    // Same-row neighbours: draw only across the gap between the two players.
    const ga = geo[slotA];
    const gb = geo[slotB];
    const sameRow = ga.cy === gb.cy && ga.width != null && gb.width != null;
    const leftG = ga.cx <= gb.cx ? ga : gb;
    const rightG = ga.cx <= gb.cx ? gb : ga;
    return {
      key: `${slotA}-${slotB}`,
      slotA,
      slotB,
      x1: sameRow ? leftG.left + leftG.width : ga.cx,
      y1: ga.cy,
      x2: sameRow ? rightG.left : gb.cx,
      y2: gb.cy,
      mx: (geo[slotA].cx + geo[slotB].cx) / 2,
      my: (geo[slotA].cy === geo[slotB].cy && Math.abs(geo[slotA].cx - geo[slotB].cx) > 40) ? 93 : (geo[slotA].cy + geo[slotB].cy) / 2,
      skipLine: geo[slotA].cy === geo[slotB].cy && Math.abs(geo[slotA].cx - geo[slotB].cx) > 40,
      score: bond?.score ?? null,
      projected: bond?.projected ?? true,
      familiarity: bond?.familiarity ?? null,
      fresh: Boolean(bond?.fresh),
      tier,
    };
  });
}
function scoreTone(score) {
  if (score == null) return "";
  if (score >= LINK_STRONG) return "";
  if (score >= LINK_FORMING) return "warn";
  return "bad";
}

function Glyph({ text }) { return <span className="lb-glyph" aria-hidden="true">{text}</span>; }

export function LineBuilderSidebar({ setScreen, abbreviation, logo, activeScreen = SCREENS.EDIT_LINES }) {
  const items = [
    { label: "Office", glyph: "▦", screen: SCREENS.HUB },
    { label: "Roster", glyph: "◉", screen: SCREENS.ROSTER },
    { label: "Lines", glyph: "▥", screen: SCREENS.EDIT_LINES, active: activeScreen === SCREENS.EDIT_LINES },
    { label: "Power Play", glyph: "↯", screen: SCREENS.POWER_PLAY, active: activeScreen === SCREENS.POWER_PLAY },
    { label: "Penalty Kill", glyph: "▣", screen: SCREENS.PENALTY_KILL, active: activeScreen === SCREENS.PENALTY_KILL },
    { label: "Chemistry", glyph: "◍", screen: SCREENS.CHEMISTRY },
    { label: "AHL", glyph: "▤", screen: SCREENS.AHL_CENTER, active: activeScreen === SCREENS.AHL_CENTER },
  ];
  return <aside className="lb-sidebar" aria-label="Line builder navigation">
    <div className="lb-team-mark">{logo ? <img src={logo} alt={`${abbreviation} logo`} /> : abbreviation}</div>
    <nav className="lb-nav">{items.map((item) => <button type="button" key={item.label} className={`lb-nav-btn ${item.active ? "active" : ""}`} onClick={() => item.screen && setScreen(item.screen)} aria-current={item.active ? "page" : undefined} title={item.label}><Glyph text={item.glyph} /><span className="lb-nav-label">{item.label}</span></button>)}</nav>
  </aside>;
}

function LineBuilderHeader({ team, title = "Line Chemistry", subtitle, live, canUndo, canRedo, onUndo, onRedo, onClear, onReset, onAutoBuild, onSave, saving, unsaved, saveError, disabled, showHistory = true, showAutoBuild = true, resetLabel = "Reset", saveLabel }) {
  return <header className="lb-header">
    <div className="lb-title-group">
      <div className="lb-logo">{team.logo ? <img src={team.logo} alt={`${team.abbreviation} logo`} /> : team.abbreviation}</div>
      <div>
        <h1 className="lb-title">{title}</h1>
        <div className="lb-subtitle"><span className={`lb-live-dot ${live ? "" : "projected"}`} />{subtitle}</div>
      </div>
    </div>
    <div className="lb-actions">
      {showHistory ? <>
        <button type="button" className="lb-icon lb-icon--history" onClick={onUndo} disabled={!canUndo} aria-label="Undo lineup change" title="Undo (Ctrl+Z)">↶ Undo</button>
        <button type="button" className="lb-icon lb-icon--history" onClick={onRedo} disabled={!canRedo} aria-label="Redo lineup change" title="Redo (Ctrl+Y)">↷ Redo</button>
      </> : null}
      <button type="button" className="lb-btn subtle danger" onClick={onClear}>Clear</button>
      <button type="button" className="lb-btn subtle" onClick={onReset}>{resetLabel}</button>
      {showAutoBuild ? <button type="button" className="lb-btn" onClick={onAutoBuild} disabled={disabled}>Auto Build</button> : null}
      {saveError ? <span className="lb-save-error">Save failed</span> : null}
      <button type="button" className="lb-btn primary" onClick={onSave} disabled={saving || disabled}>{saving ? "Saving" : saveLabel || (unsaved ? "Save lines" : "Saved")}</button>
    </div>
  </header>;
}

function LineStatusStrip({ metrics, meter }) {
  return <div className="lb-status" aria-label="Lineup status">
    {metrics.map((metric) => metric.value == null ? null : (
      <div className="lb-pill" key={metric.label} title={metric.title || undefined}>
        <span className="lb-pill-label">{metric.label}</span>
        <span className={`lb-pill-value ${metric.tone || ""}`}>{metric.value}</span>
      </div>
    ))}
    {meter?.length ? (() => {
      const count = (tier) => meter.filter((entry) => entry === tier).length;
      const summary = `${meter.length} links · ${count("strong")} strong · ${count("forming")} medium · ${count("weak")} weak`;
      return <div className="lb-chemmeter" title={`One segment per player-to-player link — ${summary}`} role="img" aria-label={summary}>
        <span className="lb-chemmeter-label">Links</span>
        {meter.map((tier, index) => <span key={index} className={`lb-chemseg ${tier}`} />)}
      </div>;
    })() : null}
  </div>;
}

function PlayerPool({ players, assignedSet, lockedSet, selectedPlayerId, search, setSearch, focusSlot, onPlayerSelect, onDragStart, open, onClose, stats = null, assignedWhere = null }) {
  return <section className={`lb-region lb-pool-region ${open ? "open" : ""}`}>
    <div className="lb-region-head">
      <h2 className="lb-region-title">Player pool</h2>
      <span className="lb-region-note">{players.length}</span>
      <button type="button" className="lb-icon lb-drawer-close" onClick={onClose} aria-label="Close player pool" title="Close">×</button>
    </div>
    <div className="lb-pool">
      <div className="lb-search-wrap">
        <input className="lb-search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search players" aria-label="Search players" />
        {search ? <button type="button" className="lb-clear" onClick={() => setSearch("")} aria-label="Clear search" title="Clear search">×</button> : null}
      </div>
      <div className="lb-player-list">{players.length ? players.map((player) => {
        const assigned = assignedSet.has(player.id);
        const locked = lockedSet.has(player.id);
        const disabled = !player.availability?.placeable || locked;
        // Fit only means something for players who can actually play the slot.
        const fit = focusSlot && posFit(player, focusSlot) ? chemistryFitScore(player, focusSlot) : null;
        const status = player.availability?.key === "active" ? null : player.availability?.label;
        const st = stats?.[player.id];
        const where = assignedWhere?.[player.id] || (assigned ? "Dressed" : "");
        const meta = [roleName(player) || null, fit != null ? `${fit} fit` : null].filter(Boolean).join(" · ");
        const tagText = status || where || "Extra";
        const tagTone = status ? (player.availability?.placeable ? "warn" : "bad") : assigned ? "in" : "out";
        return <div key={player.id} data-pid={!disabled ? player.id : undefined} className={`lb-player ${assigned ? "assigned" : ""} ${selectedPlayerId === player.id ? "selected" : ""} ${disabled ? "disabled" : ""} ${locked ? "locked" : ""}`} draggable={false} onDragStart={(event) => { document.body.classList.add("lb-dragging"); onDragStart(event, player.id); }} onDragEnd={() => { document.body.classList.remove("lb-dragging"); document.querySelectorAll(".fm-card.is-dragover").forEach((el) => el.classList.remove("is-dragover")); }} onClick={() => onPlayerSelect(player.id)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onPlayerSelect(player.id); } }} role="button" tabIndex={0} aria-label={`${player.name}, ${player.position}, ${player.overall} overall${assigned ? ", dressed" : ""}`} title={disabled ? player.availability?.reason || "Player cannot be moved." : `${player.name} · ${player.position} · ${player.overall} overall${assigned ? " · Dressed" : ""}`}>
          <PlayerHeadshot player={player} size="md" />
          <div className="lb-player-copy">
            <div className="lb-player-name">{player.name}</div>
            <div className="lb-player-meta"><b className="lb-player-pos">{player.position}</b>{meta ? <span>{meta}</span> : null}{stats !== null && st ? <span>{seasonChip(player, st)}</span> : null}</div>
            <div className="lb-player-where"><span className={`lb-where is-${tagTone}`}>{tagText}</span>{stats !== null ? <EnergyPips player={player} compact /> : null}</div>
          </div>
          <div className={`lb-player-ovr ${overallTierClass(player.overall)}`}>{player.overall}</div>
        </div>;
      }) : <div className="lb-empty">No matching players</div>}</div>
    </div>
  </section>;
}

function LinkLayer({ links }) {
  return <svg className="fm-links" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
    {links.filter((link) => !link.skipLine).map((link) => (
      <line key={link.key} x1={link.x1} y1={link.y1} x2={link.x2} y2={link.y2}
        className={`fm-link ${link.tier}${link.dashed ? " dashed" : ""}`} vectorEffect="non-scaling-stroke" />
    ))}
  </svg>;
}

function LinkBadges({ links }) {
  return links.map((link) => (
    <span key={`badge-${link.key}`} className={`fm-badge ${link.tier}${link.skipLine ? " is-wide" : ""}`} style={{ left: `${link.mx}%`, top: `${link.my}%` }} title={`${link.slotA}–${link.slotB} chemistry${link.score == null ? "" : `: ${link.score}`}${link.fresh ? " · no shared history yet" : ""}`}>
      {link.skipLine ? `${link.slotA}–${link.slotB} ` : ""}{link.score == null ? "—" : `${link.projected ? "~" : ""}${link.score}`}
    </span>
  ));
}

function FormationCard({ descriptor, geo, player, tier, pips, locked, selected, targetState, fresh, onSelect, onDrop, onDragStart, onRemove, onToggleLock, onKeyDown, registerRef, showPips = true }) {
  const flag = player?.availability?.key === "injured" ? "MED" : player?.availability?.key === "suspended" || player?.availability?.key === "leave" ? "SUSP" : player?.scratched ? "SCR" : !player?.availability?.placeable && player ? "OUT" : null;
  const classes = [
    "fm-card",
    player ? tier || "" : "empty",
    fresh ? "fresh" : "",
    selected ? "selected" : "",
    locked ? "locked" : "",
    player && !player.availability?.placeable ? "unavailable" : "",
    targetState,
  ].filter(Boolean).join(" ");
  return <div
    ref={(node) => registerRef && registerRef(descriptor.key, node)}
    data-slot-key={descriptor.key}
    data-pid={player && !locked && player.availability?.placeable ? player.id : undefined}
    className={classes}
    style={cardStyle(geo)}
    role="button"
    tabIndex={0}
    aria-label={player ? `${descriptor.label || descriptor.slot}, ${player.name}, ${player.overall} overall` : `${descriptor.label || descriptor.slot}, empty`}
    title={player ? `${descriptor.label || descriptor.slot} · ${getOverallTooltip(player)}` : `Add ${descriptor.label || descriptor.slot}`}
    onClick={(event) => { event.stopPropagation(); onSelect(descriptor); }}
    onKeyDown={(event) => onKeyDown && onKeyDown(event, descriptor)}
    onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = "move"; event.currentTarget.classList.add("is-dragover"); }}
    onDragEnter={(event) => event.currentTarget.classList.add("is-dragover")}
    onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.classList.remove("is-dragover"); }}
    onDrop={(event) => { event.currentTarget.classList.remove("is-dragover"); onDrop(event, descriptor); }}
    draggable={false}
    onDragStart={(event) => { if (!player) return; event.currentTarget.classList.add("is-dragging"); document.body.classList.add("lb-dragging"); onDragStart(event, player.id); }}
    onDragEnd={(event) => { event.currentTarget.classList.remove("is-dragging"); document.body.classList.remove("lb-dragging"); document.querySelectorAll(".fm-card.is-dragover").forEach((el) => el.classList.remove("is-dragover")); }}
  >
    <span className="fm-card-slot">{descriptor.label || descriptor.slot}</span>
    {flag ? <span className="fm-card-flag">{flag}</span> : null}
    {player ? <>
      <span className="fm-card-face"><PlayerHeadshot player={player} size="md" /></span>
      <span className={`fm-card-ovr ${overallTierClass(player.overall)} ovr-${Number(player.overall) >= 88 ? "elite" : Number(player.overall) >= 84 ? "high" : Number(player.overall) >= 79 ? "mid" : "low"}`}>{player.overall}</span>
      <span className="fm-card-name" title={player.name}>{lastName(player.name)}</span>
      <span className="fm-card-meta">{slotMeta(player)}{fresh ? <em className="fm-card-new">New</em> : null}</span>
      {player.overall_drop > 0 ? <span className="fm-card-drop">-{player.overall_drop}</span> : null}
      {showPips && pips?.length ? <span className="fm-pips">{pips.map((pip, index) => <span key={index} className={`fm-pip ${pip}`} />)}</span> : null}
      {selected ? <span className="fm-card-actions">
        {onToggleLock ? <button type="button" className="fm-mini" onClick={(event) => { event.stopPropagation(); onToggleLock(descriptor); }} aria-label={locked ? "Unlock slot" : "Lock slot"} title={locked ? "Unlock slot" : "Lock slot"}>{locked ? "U" : "L"}</button> : null}
        <button type="button" className="fm-mini danger" onClick={(event) => { event.stopPropagation(); onRemove(descriptor); }} disabled={locked} aria-label="Remove player" title="Remove player">×</button>
      </span> : null}
    </> : <span className="fm-card-empty">Empty</span>}
  </div>;
}

function UnitTag({ kicker, number, score, warnings, onWarnings, onMenu, flag, roles = [], identity = "", projected = false }) {
  const named = roles.filter(Boolean);
  const counts = named.reduce((acc, r) => ({ ...acc, [r]: (acc[r] || 0) + 1 }), {});
  const repeated = Object.entries(counts).find(([, n]) => n > 1);
  return <div className="fm-unit-tag">
    <span className="fm-unit-kicker">{kicker} {number}</span>
    {identity ? <span className="fm-unit-identity">{identity}</span> : null}
    {named.length > 1 ? (
      <span className={`fm-unit-roles${repeated ? " is-repeat" : ""}`} title={repeated ? `${repeated[1]} players share the ${repeated[0]} role` : "Roles on this unit"}>
        {repeated ? `${repeated[1]}× ${repeated[0]}` : [...new Set(named)].join(" · ")}
      </span>
    ) : null}
    {score != null ? <span className={`fm-unit-score ${scoreTone(score)}${projected ? " is-projected" : ""}`} title={projected ? "Estimate until you save. The saved number comes from the full chemistry model." : "Saved lineup chemistry"}>{projected ? "~" : ""}{score}</span> : null}
    {score != null ? <span className={`fm-unit-chem ${scoreTone(score)}`}>{chemistryLabel(score)}</span> : null}
    {flag ? <span className="fm-unit-flag" title={flag}>{flag}</span> : null}
    {warnings?.length ? <button type="button" className="fm-unit-warn" onClick={(event) => { event.stopPropagation(); onWarnings(); }} title={`${warnings.length} warnings`}>{warnings.length}</button> : null}
    <button type="button" className="fm-unit-menu-btn" onClick={(event) => { event.stopPropagation(); onMenu(); }} aria-label="Unit actions" title="Unit actions">···</button>
  </div>;
}

function UnitMenu({ line, group, locks, clipboard, actions }) {
  const keys = Object.keys(line.slots).map((slot) => slotKey(group, line.id, slot));
  const hasLocks = keys.some((key) => locks[key]);
  const canPaste = clipboard && JSON.stringify(Object.keys(clipboard.slots || {})) === JSON.stringify(Object.keys(line.slots || {}));
  return <div className="fm-unit-menu" role="menu" onClick={(event) => event.stopPropagation()}>
    <button type="button" className="lb-menu-action" onClick={() => actions.clear(group, line.id)}>Clear unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.autoBuild(group, line.id)}>Auto build unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.lock(group, line.id)}>Lock unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.unlock(group, line.id)} disabled={!hasLocks}>Unlock unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.copy(group, line.id)}>Copy unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.paste(group, line.id)} disabled={!canPaste}>Paste unit</button>
    <button type="button" className="lb-menu-action" onClick={() => actions.reset(group, line.id)}>Reset unit</button>
    <button type="button" className="lb-menu-action" onClick={actions.close}>Close menu</button>
  </div>;
}

function DepthConnector({ tier, score, slot, from, to }) {
  const what = `${slot === "C" ? "Centre" : "Left D"} bond, ${from} → ${to}`;
  const text = score == null ? `${what}: no data` : `${what}: ${score} (${chemistryLabel(score)})`;
  return <div className="fm-depth" role="img" aria-label={text} title={text}>
    <div className={`fm-depth-line ${tier}`} />
    <span className={`fm-depth-badge ${tier}`}>{slot} {score == null ? "—" : score}</span>
  </div>;
}

function ShareTotal({ total }) {
  if (total == null) return null;
  const ok = Math.round(total) === 100;
  return <span className={`fm-share-total ${ok ? "is-ok" : "is-off"}`}>
    Ice time total <b>{Math.round(total)}%</b>
    {ok ? null : <em>{total > 100 ? `${Math.round(total - 100)}% over` : `${Math.round(100 - total)}% left to assign`} · must equal 100%</em>}
  </span>;
}

function SectionHead({ title, note }) {
  return <div className="fm-section-head">
    <span className="fm-section-title">{title}</span>
    <span className="fm-section-rule" />
    {note ? <span className="fm-section-note">{note}</span> : null}
  </div>;
}

function DeployPills({ value, options, onPick }) {
  return <span className="lb-deploy-pills">
    {options.map(([id, label]) => (
      <button
        type="button"
        key={id}
        className={`lb-deploy-pill ${value === id ? "on" : ""}`}
        onClick={(event) => { event.stopPropagation(); onPick(id); }}
      >{label}</button>
    ))}
  </span>;
}

function FormationLegend({ depthLabel = "Line-to-line depth" }) {
  return <div className="fm-legend">
    <span className="fm-legend-title">Chemistry links</span>
    <span className="fm-legend-item"><span className="fm-legend-swatch" />Strong</span>
    <span className="fm-legend-item"><span className="fm-legend-swatch forming" />Forming</span>
    <span className="fm-legend-item"><span className="fm-legend-swatch weak" />Weak or new</span>
    <span className="fm-legend-hint">Numbers between players are their pair chemistry. Hover one for details.</span>
  </div>;
}

function slotPlayersFor(line, playerMap) {
  const result = {};
  for (const [slot, id] of Object.entries(line?.slots || {})) result[slot] = playerMap[String(id || "")] || null;
  return result;
}

function FormationUnit({
  group, line, geo, linkPairs, playerMap, chemReport, links, warnings, chemistry,
  kicker, sizeClass, selectedUnit, selectedSlotKey, selectedPlayer, locks, menuOpen, clipboard,
  onSelectUnit, onSlotSelect, onDrop, onDragStart, onRemove, onToggleLock, onSlotKeyDown,
  registerSlotRef, onWarnings, onMenuToggle, actions, slots, showPips = true, isolated = false, isolatedNote,
  deploy = null, unitFlag = null, depth = 0,
}) {
  const selected = selectedUnit?.group === group && selectedUnit?.lineId === line.id;
  const unitNumber = String(line.name || "").replace(/\D+/g, "") || String(line.id).toUpperCase();
  return <div role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.currentTarget.click(); } }} className={`fm-unit ${sizeClass} depth-${depth} ${selected ? "selected" : ""} ${isolated ? "isolated" : ""}`} onClick={() => onSelectUnit(group, line.id)}>
    <UnitTag
      kicker={kicker}
      number={unitNumber}
      score={chemistry?.score ?? null}
      warnings={warnings}
      onWarnings={() => onWarnings(group, line.id)}
      onMenu={() => onMenuToggle(group, line.id)}
      flag={unitFlag}
      identity={group === "goalies" ? "" : unitIdentity(group, line, depth)}
      projected={Boolean(chemistry?.projected)}
      roles={group === "goalies" ? [] : slots.map((slot) => {
        const pl = playerMap[String(line.slots?.[slot] || "")];
        return pl ? roleName(pl) : null;
      })}
    />
    <div className="fm-unit-board">
    {isolated && isolatedNote ? <span className="fm-isolated-note">{isolatedNote}</span> : null}
    {links.length ? <LinkLayer links={links} /> : null}
    {links.length ? <LinkBadges links={links} /> : null}
    {slots.map((slot) => {
      const descriptor = { key: slotKey(group, line.id, slot), group, lineId: line.id, lineName: line.name, slot, playerId: String(line.slots?.[slot] || "") };
      const player = playerMap[descriptor.playerId] || null;
      const slotLinks = links.filter((link) => link.slotA === slot || link.slotB === slot);
      const tiers = slotLinks.map((link) => link.tier);
      const worst = tiers.includes("weak") ? "weak" : tiers.includes("forming") ? "forming" : tiers.includes("strong") ? "strong" : "";
      const fresh = Boolean(player) && slotLinks.length > 0 && slotLinks.every((link) => link.fresh);
      let targetState = "";
      if (selectedPlayer) targetState = !selectedPlayer.availability?.placeable || !posFit(selectedPlayer, slot) ? "invalid" : player ? "swap" : "valid";
      return <FormationCard
        key={descriptor.key}
        descriptor={descriptor}
        geo={geo[slot]}
        player={player}
        tier={worst}
        pips={tiers}
        fresh={fresh}
        locked={Boolean(locks[descriptor.key])}
        selected={selectedSlotKey === descriptor.key}
        targetState={targetState}
        onSelect={onSlotSelect}
        onDrop={onDrop}
        onDragStart={onDragStart}
        onRemove={onRemove}
        onToggleLock={onToggleLock}
        onKeyDown={onSlotKeyDown}
        registerRef={registerSlotRef}
        showPips={showPips}
      />;
    })}
    </div>
    {deploy ? <div className="fm-unit-deploy is-open" onClick={(event) => event.stopPropagation()}>{deploy}</div> : null}
    {menuOpen ? <UnitMenu line={line} group={group} locks={locks} clipboard={clipboard} actions={actions} /> : null}
  </div>;
}

/* Ice time + deployment for one unit, shown on that unit's own row. */
function unitIdentity(group, line, index) {
  if (group === "defense") {
    const role = line.pair_role || (index === 0 ? "shutdown" : index === 1 ? "neutral" : "sheltered");
    return { shutdown: "Shutdown pair", neutral: "Second pair", offensive: "Offensive pair", sheltered: "Sheltered pair" }[role] || "Pair";
  }
  const zone = line.zone || (index < 2 ? "offensive" : "defensive");
  const usage = line.usage || (index < 2 ? "attack" : "checking");
  if (zone === "offensive" && usage === "attack") return index === 0 ? "Top line" : "Scoring line";
  if (zone === "defensive" && usage === "checking") return index >= 3 ? "Energy line" : "Checking line";
  return "Two-way line";
}

function UnitDeploy({ group, line, index, count, onShare, onDeploy }) {
  const defense = group === "defense";
  const share = shownShare(line, index, group);
  const minutes = Math.round((share / 100) * PLANNING_MINUTES.EV);
  const zone = line.zone || (index < 2 ? "offensive" : "defensive");
  const usage = line.usage || (index < 2 ? "attack" : "checking");
  const pairRole = line.pair_role || (index === 0 ? "shutdown" : index === 1 ? "neutral" : "sheltered");
  const cap = (v) => v.charAt(0).toUpperCase() + v.slice(1);
  return <>
    <div className="fm-deploy-summary" title="Select the unit to change ice time and deployment">
      <strong>{Math.round(share)}%</strong>
      <span>{defense ? `${cap(pairRole)} pair` : `${cap(zone)} starts · ${cap(usage)}`}</span>
    </div>
    <div className="fm-deploy-share" role="group" aria-label={`${defense ? "Pair" : "Line"} ${index + 1} ice time`}>
      <label className="fm-share-input">
        <input
          type="number"
          min={0}
          max={100}
          step={1}
          value={Number.isFinite(Number(share)) ? Math.round(share) : ""}
          onChange={(event) => onShare(group, line.id, event.target.value)}
          onClick={(event) => event.stopPropagation()}
          aria-label={`${defense ? "Pair" : "Line"} ${index + 1} ice time percent`}
        />
        <span>%</span>
      </label>
      <span className="fm-share-min" title={`Estimate for ${PLANNING_MINUTES.EV} minutes at even strength`}>~{minutes} min</span>
      <input
        type="range"
        className="fm-share-range"
        min={0}
        max={50}
        step={1}
        value={Math.min(50, Math.round(Number(share) || 0))}
        onChange={(event) => onShare(group, line.id, event.target.value)}
        onClick={(event) => event.stopPropagation()}
        onPointerDown={(event) => event.stopPropagation()}
        draggable={false}
        onDragStart={(event) => { event.preventDefault(); event.stopPropagation(); }}
        aria-label={`${defense ? "Pair" : "Line"} ${index + 1} ice time slider`}
        style={{ "--fill": `${Math.min(100, (share / 50) * 100)}%` }}
      />
    </div>
    {defense ? (
      <div className="fm-deploy-row">
        <span className="fm-deploy-label" title="Shutdown faces the other team's best lines. Sheltered gets the easy minutes.">Matchup</span>
        <DeployPills
          value={line.pair_role || (index === 0 ? "shutdown" : index === 1 ? "neutral" : "sheltered")}
          options={[["shutdown", "Shutdown"], ["neutral", "Neutral"], ["offensive", "Offensive"], ["sheltered", "Sheltered"]]}
          onPick={(pair_role) => onDeploy(group, line.id, { pair_role })}
        />
      </div>
    ) : (
      <>
        <div className="fm-deploy-row">
          <span className="fm-deploy-label" title="Where his shifts start: the offensive or defensive zone">Zone starts</span>
          <DeployPills
            value={line.zone || (index < 2 ? "offensive" : "defensive")}
            options={[["offensive", "Offensive"], ["defensive", "Defensive"]]}
            onPick={(zone) => onDeploy(group, line.id, { zone })}
          />
        </div>
        <div className="fm-deploy-row">
          <span className="fm-deploy-label" title="How the line plays once it's on the ice">Style</span>
          <DeployPills
            value={line.usage || (index < 2 ? "attack" : "checking")}
            options={[["attack", "Attack"], ["checking", "Checking"]]}
            onPick={(usage) => onDeploy(group, line.id, { usage })}
          />
        </div>
      </>
    )}
  </>;
}

function FormationBoard({
  mode, setMode, lineState, playerMap, chemReport, chemistryByUnit, warningsByUnit, linksByUnit, depthLinks,
  selectedUnit, selectedSlotKey, selectedPlayer, locks, showThird, menuKey, clipboard,
  onSelectUnit, onSlotSelect, onDrop, onDragStart, onRemove, onToggleLock, onSlotKeyDown,
  registerSlotRef,   onWarnings, onMenuToggle, actions, onTogglePool, onToggleInspector, rosterEmpty,
  onShare, onDeploy, onCoach, shareTotals, goaliePanel = null,
}) {
  const options = [[LINEUP_MODES.ALL, "All"], [LINEUP_MODES.FORWARDS, "Forwards"], [LINEUP_MODES.DEFENSE, "Defence"], [LINEUP_MODES.GOALIES, "Goalies"]];
  const showForwards = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.FORWARDS;
  const showDefense = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.DEFENSE;
  const showGoalies = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.GOALIES;
  const goalieSlots = ["Starter", "Backup", ...(showThird ? ["Third"] : [])];
  const forwardScores = (lineState.forwards || []).map((line) => chemistryByUnit[`forwards:${line.id}`]?.score);
  const weakestForwardIndex = forwardScores.every((v) => v == null)
    ? -1
    : forwardScores.reduce((best, v, i) => (v != null && (best < 0 || v < forwardScores[best]) ? i : best), -1);
  const shared = {
    playerMap, chemReport, selectedUnit, selectedSlotKey, selectedPlayer, locks, clipboard,
    onSelectUnit, onSlotSelect, onDrop, onDragStart, onRemove, onToggleLock, onSlotKeyDown,
    registerSlotRef, onWarnings, onMenuToggle, actions,
  };
  return <section className="lb-region lb-board-region">
    <div className="lb-modebar">
      {options.map(([id, label], index) => (
        <button type="button" key={id} className={`lb-mode ${mode === id ? "active" : ""}`} onClick={() => setMode(id)} title={`${label} · ${index + 1}`}>{label}</button>
      ))}
      <div className="lb-mobile-tools">
        <button type="button" className="lb-icon" onClick={onTogglePool} aria-label="Open player pool" title="Players">☰</button>
        <button type="button" className="lb-icon" onClick={onToggleInspector} aria-label="Open unit details" title="Details">▤</button>
      </div>
    </div>
    {rosterEmpty ? <div className="lb-empty">Roster unavailable</div> : <div className="fm-scroll">
      <FormationLegend />
      {showForwards ? <div className="fm-section">
        <SectionHead title="Forwards" note={<ShareTotal total={shareTotals?.forwards} />} />
        <div className="lb-deploy fm-coach" onClick={(event) => event.stopPropagation()}>
          <div className="lb-deploy-row">
            <span className="lb-deploy-name">In-game coach changes</span>
            <span className="lb-deploy-share" role="group" aria-label="Coach adjustments">
              {["off", "light", "full"].map((modeId) => (
                <button
                  key={modeId}
                  type="button"
                  className={`lb-share-step is-text${(lineState.coach_adjustments || "light") === modeId ? " is-active" : ""}`}
                  onClick={() => onCoach?.(modeId)}
                >
                  {modeId === "off" ? "Off" : modeId === "full" ? "Full" : "Light"}
                </button>
              ))}
            </span>
            <span className="fm-coach-note">
              {(lineState.coach_adjustments || "light") === "off"
                ? "Your lines and ice time play exactly as set."
                : (lineState.coach_adjustments || "light") === "full"
                  ? "The coach shortens the bench and reshuffles lines when you're losing or tired."
                  : "The coach makes small ice-time tweaks for fatigue and penalties."}
            </span>
          </div>
        </div>
        {lineState.forwards.map((line, index) => <React.Fragment key={line.id}>
          <FormationUnit
            {...shared}
            group="forwards"
            line={line}
            geo={FWD_GEO}
            linkPairs={FWD_LINKS}
            links={linksByUnit[`forwards:${line.id}`] || []}
            warnings={warningsByUnit[`forwards:${line.id}`] || []}
            chemistry={chemistryByUnit[`forwards:${line.id}`]}
            kicker="Line"
            sizeClass="forwards"
            slots={["LW", "C", "RW"]}
            menuOpen={menuKey === `forwards:${line.id}`}
            depth={index}
            unitFlag={index === 0 && weakestForwardIndex === 0 && lineState.forwards.length > 1 ? "Least connected line" : null}
            deploy={<UnitDeploy group="forwards" line={line} index={index} count={lineState.forwards.length} onShare={onShare} onDeploy={onDeploy} />}
          />
          {index < lineState.forwards.length - 1 ? <DepthConnector tier={depthLinks.forwards[index]?.tier || "empty"} score={depthLinks.forwards[index]?.score ?? null} slot="C" from={`Line ${index + 1}`} to={`Line ${index + 2}`} /> : null}
        </React.Fragment>)}
      </div> : null}

      {showDefense ? <div className="fm-section">
        <SectionHead title="Defence" note={<ShareTotal total={shareTotals?.defense} />} />
        {lineState.defense.map((line, index) => <React.Fragment key={line.id}>
          <FormationUnit
            {...shared}
            group="defense"
            line={line}
            geo={DEF_GEO}
            linkPairs={DEF_LINKS}
            links={linksByUnit[`defense:${line.id}`] || []}
            warnings={warningsByUnit[`defense:${line.id}`] || []}
            chemistry={chemistryByUnit[`defense:${line.id}`]}
            kicker="Pair"
            sizeClass="defense"
            slots={["LD", "RD"]}
            menuOpen={menuKey === `defense:${line.id}`}
            depth={index}
            deploy={<UnitDeploy group="defense" line={line} index={index} count={lineState.defense.length} onShare={onShare} onDeploy={onDeploy} />}
          />
          {index < lineState.defense.length - 1 ? <DepthConnector tier={depthLinks.defense[index]?.tier || "empty"} score={depthLinks.defense[index]?.score ?? null} slot="LD" from={`Pair ${index + 1}`} to={`Pair ${index + 2}`} /> : null}
        </React.Fragment>)}
      </div> : null}

      {showGoalies ? <div className="fm-section">
        <SectionHead title="Goalies" note="Scored on their own, no chemistry links" />
        {goaliePanel}
        {lineState.goalies.map((line) => <FormationUnit
          key={line.id}
          {...shared}
          group="goalies"
          line={line}
          geo={GOALIE_GEO}
          linkPairs={[]}
          links={[]}
          warnings={warningsByUnit[`goalies:${line.id}`] || []}
          chemistry={null}
          kicker="Net"
          sizeClass="goalies"
          slots={goalieSlots}
          menuOpen={menuKey === `goalies:${line.id}`}
          showPips={false}
          isolated
          isolatedNote={null}
        />)}
      </div> : null}

    </div>}
  </section>;
}

function BarRow({ label, value }) {
  if (value == null) return null;
  const pct = clamp(value);
  const tone = pct >= LINK_STRONG ? "" : pct >= LINK_FORMING ? "warn" : "bad";
  return <div className="lb-bar-row">
    <div className="lb-bar-head"><span>{label}</span><span>{pct}%</span></div>
    <div className="lb-bar"><div className={`lb-bar-fill ${tone}`} style={{ width: `${pct}%` }} /></div>
  </div>;
}

function LineInspector({
  open, onClose, tab, setTab, selectedLine, selectedGroup, selectedPlayer, selectedSlot, playerMap,
  chemistry, warnings, unitPlayers, unitLinks, comparisonPlayers, comparing, setComparing,
  onReplace, onRemoveSelected, onToggleSelectedLock, selectedLocked, chemistryLoading, title = "Inspector",
}) {
  const average = unitPlayers.length ? Math.round(unitPlayers.reduce((sum, player) => sum + player.overall, 0) / unitPlayers.length) : null;
  const roles = roleMixLabel(unitPlayers);
  const bondAverage = averageLinkScore(unitLinks || []);
  const freshLinks = (unitLinks || []).filter((link) => link.fresh && link.score != null);
  const weakLinks = (unitLinks || []).filter((link) => link.tier === "weak" && link.score != null);
  const strongLinks = (unitLinks || []).filter((link) => link.tier === "strong");
  const isGoalieUnit = selectedGroup === "goalies";
  const linkName = (slot) => {
    const id = String(selectedLine?.slots?.[slot] || "");
    return lastName(playerMap[id]?.name || slot);
  };
  return <section className={`lb-region lb-inspector-region ${open ? "open" : ""}`}>
    <div className="lb-region-head">
      <h2 className="lb-region-title">{title}</h2>
      <span className="lb-region-note">{selectedLine?.name || "Lineup"}</span>
      <button type="button" className="lb-icon lb-drawer-close" onClick={onClose} aria-label="Close inspector" title="Close">×</button>
    </div>
    <div className="lb-inspector">
      <div className="lb-tabs">{TABS.map((id) => (
        <button type="button" key={id} className={`lb-tab ${tab === id ? "active" : ""}`} onClick={() => { setTab(id); setComparing(false); }}>{id}</button>
      ))}</div>
      <div className="lb-inspector-body">
        {comparing ? <div>
          {comparisonPlayers.length ? comparisonPlayers.map((player) => (
            <div className="lb-compare" key={player.id}>
              <div>
                <div className="lb-compare-name">{player.name}</div>
                <div className="lb-compare-meta">{player.overall} OVR · {player.fit}% fit · {player.availability.label}</div>
              </div>
              <button type="button" className="lb-btn" onClick={() => onReplace(player.id)} disabled={!player.availability.placeable}>Select</button>
            </div>
          )) : <div className="lb-empty">No valid candidates</div>}
        </div> : tab === "unit" ? <>
          <div>
            <div className="lb-inspector-title">{selectedLine?.name || "Unit"}</div>
            <div className="lb-inspector-sub">{isGoalieUnit ? "Not part of the chemistry system" : chemistryLoading ? "Loading report" : chemistry?.projected ? "Projected — save to score live" : "Live backend chemistry"}</div>
          </div>
          {isGoalieUnit ? null : <div className="lb-gauge">
            <span className={`lb-gauge-score ${scoreTone(chemistry?.score)}`}>{chemistry?.score ?? 0}</span>
            <div>
              <div className="lb-gauge-label">{shortText(chemistry?.label, 4) || "Unit"}</div>
              <div className="lb-gauge-source">Unit chemistry</div>
            </div>
          </div>}
          <div className="lb-block">
            <div className="lb-kv"><span className="lb-kv-label">Avg OVR</span><span className="lb-kv-value">{average ?? "—"}</span></div>
            <div className="lb-kv"><span className="lb-kv-label">Role mix</span><span className="lb-kv-value">{roles}</span></div>
            {isGoalieUnit ? null : <div className="lb-kv"><span className="lb-kv-label">Avg bond</span><span className="lb-kv-value">{bondAverage == null ? "—" : bondAverage}</span></div>}
            {isGoalieUnit ? null : <div className="lb-kv"><span className="lb-kv-label">New pairings</span><span className={`lb-kv-value ${freshLinks.length ? "warn" : "ok"}`}>{freshLinks.length}</span></div>}
          </div>
          {isGoalieUnit ? null : <div className="lb-block">
            <div className="lb-block-title">Links in this unit</div>
            {(unitLinks || []).length ? unitLinks.map((link) => (
              <div className="lb-linkrow" key={link.key}>
                <span className="lb-linkrow-names">{linkName(link.slotA)} — {linkName(link.slotB)}</span>
                <span className={`lb-linkrow-score ${link.tier}`}>{link.score == null ? "—" : link.score}</span>
              </div>
            )) : <div className="lb-note"><span className="lb-note-text">Fill the unit to score its links.</span></div>}
          </div>}
          {chemistry?.fitRead ? (
            <div className={`lb-block lb-fitread lb-fitread--${String(chemistry.fitRead.verdict || "").toLowerCase()}`}>
              <div className="lb-fitread-head">
                <span className="lb-fitread-label">Chemistry</span>
                <span className="lb-fitread-verdict">{chemistry.fitRead.verdict}</span>
              </div>
              {(chemistry.fitRead.reasons || []).slice(0, 4).map((r, i) => (
                <div className="lb-note" key={`fr-${i}`}><span className="lb-note-mark good">+</span><span className="lb-note-text">{r}</span></div>
              ))}
              {(chemistry.fitRead.concerns || []).slice(0, 3).map((r, i) => (
                <div className="lb-note" key={`fc-${i}`}><span className="lb-note-mark warn">!</span><span className="lb-note-text">{r}</span></div>
              ))}
              {(chemistry.fitRead.players || []).some((pl) => (pl.tags || []).length) ? (
                <div className="lb-fitread-tags">
                  {(chemistry.fitRead.players || []).map((pl) => (
                    <span key={pl.name} className="lb-fitread-tag"><b>{pl.name}</b> {(pl.tags || []).join(", ") || "balanced"}</span>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}
          <div className="lb-block">
            <div className="lb-block-title">Read on this unit</div>
            {strongLinks.length ? <div className="lb-note"><span className="lb-note-mark good">+</span><span className="lb-note-text">{strongLinks.length} strong complementary link{strongLinks.length > 1 ? "s" : ""} — roles on this unit fit together.</span></div> : null}
            {(chemistry?.factors || []).map((factor, index) => (
              <div className="lb-note" key={`factor-${index}`}><span className="lb-note-mark good">+</span><span className="lb-note-text">{factor}</span></div>
            ))}
            {freshLinks.length ? <div className="lb-note"><span className="lb-note-mark warn">!</span><span className="lb-note-text">{freshLinks.length} pairing{freshLinks.length > 1 ? "s have" : " has"} no shared history yet. Familiarity builds while they stay together.</span></div> : null}
            {weakLinks.length && !freshLinks.length ? <div className="lb-note"><span className="lb-note-mark warn">!</span><span className="lb-note-text">{weakLinks.length} weak link{weakLinks.length > 1 ? "s" : ""} dragging this unit down.</span></div> : null}
            {(chemistry?.concerns || []).map((concern, index) => (
              <div className="lb-note" key={`concern-${index}`}><span className="lb-note-mark warn">!</span><span className="lb-note-text">{concern}</span></div>
            ))}
            {isGoalieUnit ? <div className="lb-note"><span className="lb-note-mark">·</span><span className="lb-note-text">Goalies carry no linemate bonds. Only the starter assignment reaches the sim.</span></div> : null}
          </div>
        </> : tab === "fit" ? <div>
          <BarRow label="Position fit" value={chemistry?.positionFit} />
          <div style={{ height: 9 }} />
          <BarRow label="Role balance" value={chemistry?.roleBalance} />
          <div style={{ height: 9 }} />
          <BarRow label="Linemate fit" value={chemistry?.linemateFit} />
          <div style={{ height: 9 }} />
          <BarRow label="Familiarity" value={chemistry?.familiarity ?? bondAverage} />
          <div style={{ height: 9 }} />
          <BarRow label="Coach fit" value={chemistry?.coachFit} />
          <div style={{ height: 9 }} />
          <BarRow label="Handedness fit" value={chemistry?.handednessFit} />
        </div> : tab === "player" ? <div>
          {selectedPlayer ? <>
            <div className="lb-inspector-player">
              <PlayerHeadshot player={selectedPlayer} size="lg" />
              <div>
                <div className="lb-inspector-player-name">{selectedPlayer.name}</div>
                <div className="lb-inspector-player-meta">{selectedPlayer.position} · {selectedPlayer.overall} OVR · {selectedPlayer.availability?.label}</div>
                <div className="lb-inspector-player-meta">{shortRole(selectedPlayer.role) || "—"} · {selectedPlayer.handedness} · {getCountry(selectedPlayer)}</div>
              </div>
            </div>
            <div className="lb-block">
              <div className="lb-kv"><span className="lb-kv-label">Morale</span><span className="lb-kv-value">{selectedPlayer.morale ?? "—"}</span></div>
              <div className="lb-kv"><span className="lb-kv-label">Confidence</span><span className="lb-kv-value">{selectedPlayer.confidence ?? "—"}</span></div>
              <div className="lb-kv"><span className="lb-kv-label">Fatigue</span><span className="lb-kv-value">{selectedPlayer.fatigue ?? "—"}</span></div>
              <div className="lb-kv"><span className="lb-kv-label">Role satisfaction</span><span className="lb-kv-value">{selectedPlayer.role_satisfaction ?? "—"}</span></div>
              <div className="lb-kv"><span className="lb-kv-label">Coach trust</span><span className="lb-kv-value">{selectedPlayer.coach_trust ?? "—"}</span></div>
            </div>
          </> : <div className="lb-empty">Select a player</div>}
        </div> : <div>
          {warnings.length ? warnings.map((warning) => (
            <div className="lb-note" key={warning.key}><span className="lb-note-mark warn">!</span><span className="lb-note-text">{warning.text}</span></div>
          )) : <div className="lb-empty">No unit warnings</div>}
        </div>}
        {selectedSlot ? <div className="lb-inspector-actions">
          <button type="button" className="lb-btn" onClick={() => setComparing((current) => !current)}>{comparing ? "Close" : "Compare"}</button>
          <button type="button" className="lb-btn" onClick={() => setComparing(true)}>Replace</button>
          <button type="button" className="lb-btn" onClick={onToggleSelectedLock}>{selectedLocked ? "Unlock" : "Lock"}</button>
          <button type="button" className="lb-btn danger" onClick={onRemoveSelected} disabled={selectedLocked || !selectedPlayer}>Remove</button>
        </div> : null}
      </div>
    </div>
  </section>;
}

function AutoBuildPopover({ state, setState, changes, onApply }) {
  if (!state.open) return null;
  return <div className="lb-popover" role="dialog" aria-label="Auto build lineup">
    <h2 className="lb-popover-title">{state.scope ? "Auto build unit" : "Auto build lineup"}</h2>
    <div className="lb-auto-options">{AUTO_MODES.map(([id, label]) => (
      <button type="button" key={id} className={`lb-auto-option ${state.mode === id ? "active" : ""}`} onClick={() => setState((current) => ({ ...current, mode: id }))}>{label}</button>
    ))}</div>
    <div className="lb-preview">{changes.length ? changes.map((change) => (
      <div className="lb-preview-row" key={change.key}>
        <span className="lb-preview-label">{change.label}</span>
        <span className="lb-preview-change">{change.before} → {change.after}</span>
      </div>
    )) : <div className="lb-empty">No changes found</div>}</div>
    <div className="lb-popover-actions">
      <button type="button" className="lb-btn" onClick={() => setState((current) => ({ ...current, open: false, scope: null }))}>Cancel</button>
      <button type="button" className="lb-btn primary" onClick={onApply} disabled={!changes.length}>Apply</button>
    </div>
  </div>;
}

function LineBuilderToast({ toast, onDismiss, onDetails }) {
  if (!toast) return null;
  return <div className={`lb-toast ${toast.type}`} role="status">
    <span className="lb-toast-message">{shortText(toast.message)}</span>
    <span className="lb-toast-actions">
      {toast.onClick ? <button type="button" className="fm-mini" onClick={toast.onClick}>{toast.actionLabel || "View"}</button> : null}
      {toast.details ? <button type="button" className="fm-mini" onClick={onDetails}>i</button> : null}
      <button type="button" className="fm-mini" onClick={onDismiss} aria-label="Dismiss message" title="Dismiss">×</button>
    </span>
  </div>;
}

/* ===========================================================================
   Kart Lines (2026-11 overhaul): top bar with tabs, hero band, line rails,
   kart player cards and a player / line drawer. Same handlers as the old
   board, so drag-and-drop, locks, swaps, undo and save are unchanged.
=========================================================================== */
function unitBookKey(group, players) {
  const ids = players.filter(Boolean).map((p) => String(p.id)).sort();
  if (group === "defense") return ids.length === 2 ? `D|${ids.join("|")}` : "";
  return ids.length >= 2 ? `F|${ids.join("|")}` : "";
}
function energyOf(player) {
  if (player?.fatigue == null) return null;
  const f = Number(player?.fatigue);
  if (!Number.isFinite(f)) return null;
  return Math.max(0, Math.min(100, 100 - f));
}
function EnergyPips({ player, compact = false }) {
  const e = energyOf(player);
  if (e == null) return null;
  // In lists, energy only shows when it matters; full value lives in the player card.
  if (compact && e >= 85) return null;
  const n = e >= 70 ? 3 : e >= 45 ? 2 : 1;
  return <span className={`kl-energy e${n}`} title={`Energy ${Math.round(e)}% after fatigue`}>{compact ? `Tired · ${Math.round(e)}%` : `Energy ${Math.round(e)}%`}</span>;
}
function seasonChip(player, stat) {
  if (!stat) return null;
  if (isGoalie(player?.position)) {
    if (stat.sv_pct == null) return `${stat.gp || 0} GP`;
    return `.${String(Math.round(stat.sv_pct * 1000)).padStart(3, "0")}`;
  }
  return `${stat.pts ?? 0} P`;
}
function lastOf(name) {
  return String(name || "").split(" ").slice(-1)[0] || "—";
}

// Shared across the ES / PP / PK tabs so switching tabs never flashes "—" while it reloads.
let linesHubCache = null;
function useLinesHub(enabled, refreshKey) {
  const sid = getFranchiseSessionId();
  const [hub, setHub] = useState(() => linesHubCache);
  useEffect(() => {
    if (!enabled) return undefined;
    let live = true;
    getLinesHub().then((data) => {
      if (!live || !data?.ok) return;
      linesHubCache = { sid, data };
      setHub(linesHubCache);
    }).catch(() => {});
    return () => { live = false; };
  }, [enabled, refreshKey, sid]);
  return enabled && hub?.sid === sid ? hub.data : null;
}

const OtherClubs = createContext(null);

function KartLinesTop({ team, tab, setScreen, onGoalies, onEvenStrength, onStrategy, strategyTab = "", title, subtitle, history, actions, ahlTabs = null }) {
  const [more, setMore] = useState(false);
  const otherClubs = useContext(OtherClubs);
  const [moreBox, setMoreBox] = useState(null);
  const moreRef = useRef(null);
  const openMore = () => {
    const rect = moreRef.current?.getBoundingClientRect();
    if (rect) setMoreBox({ top: rect.bottom + 6, right: Math.max(8, window.innerWidth - rect.right) });
    setMore((open) => !open);
  };
  const tabs = ahlTabs || [
    ["even", "Even strength", () => (onEvenStrength ? onEvenStrength() : setScreen(SCREENS.EDIT_LINES))],
    ["pp", "Power play", () => setScreen(SCREENS.POWER_PLAY)],
    ["pk", "Penalty kill", () => setScreen(SCREENS.PENALTY_KILL)],
    ["goalies", "Goalies", () => (onGoalies ? onGoalies() : (() => { try { sessionStorage.setItem("kl.openGoalies", "1"); } catch { /* */ } setScreen(SCREENS.EDIT_LINES); })())],
  ];
  // Strategy sections sit on the same bar: one click from any Lines screen, no folding/unfolding.
  const openStrategy = (id) => {
    if (onStrategy) { onStrategy(id); return; }
    try { sessionStorage.setItem("sbd.openTab", id); } catch { /* storage off */ }
    setScreen(SCREENS.EDIT_LINES);
  };
  const stratTabs = ahlTabs ? [] : [["systems", "Systems"], ["deploy", "Deployment"], ["perf", "Performance"]];
  return <header className="kl-top">
    <button type="button" className="kl-back" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
    <div className="kl-plate">
      {team?.logo ? <img src={team.logo} alt="" /> : null}
      <div><strong>{title}</strong>{subtitle ? <small>{subtitle}</small> : null}</div>
    </div>
    <nav className="kl-tabs" aria-label="Lines sections">
      {tabs.map(([id, label, go]) => <button type="button" key={id} className={tab === id && !strategyTab ? "is-on" : ""} aria-current={tab === id && !strategyTab ? "page" : undefined} onClick={go}>{label}</button>)}
      <span className="kl-tabs__sep" aria-hidden="true" />
      {stratTabs.map(([id, label]) => <button type="button" key={id} className={`kl-tabs__strat${strategyTab === id ? " is-on" : ""}`} aria-current={strategyTab === id ? "page" : undefined} onClick={() => openStrategy(id)}>{label}</button>)}
      <span className="kl-more" ref={moreRef}>
        <button type="button" onClick={openMore} aria-expanded={more} aria-haspopup="menu">More ▾</button>
        {more && moreBox ? createPortal(
          <span
            className="kl-more-menu"
            role="menu"
            style={{ position: "fixed", top: moreBox.top, right: moreBox.right, left: "auto", zIndex: 4000 }}
            onMouseLeave={() => setMore(false)}
          >
            <button type="button" role="menuitem" onClick={() => { setMore(false); actions.reset(); }}>Undo all unsaved changes</button>
            <button type="button" role="menuitem" onClick={() => { setMore(false); actions.clear(); }}>Empty every spot</button>
            {otherClubs?.teams?.length ? <label className="kl-more-club">See another club's lines
              <select value="" onChange={(e) => otherClubs.view(e.target.value)} aria-label="See another club's lines">
                <option value="">Pick a club</option>
                {otherClubs.teams.map((t) => <option key={t.team_id} value={t.team_id}>{t.name}</option>)}
              </select>
            </label> : null}
            <button type="button" role="menuitem" onClick={() => setScreen(SCREENS.ROSTER)}>Roster</button>
            <button type="button" role="menuitem" onClick={() => setScreen(SCREENS.CHEMISTRY)}>Chemistry</button>
            <button type="button" role="menuitem" onClick={() => setScreen(SCREENS.AHL_CENTER)}>AHL roster</button>
          </span>,
          document.body
        ) : null}
      </span>
    </nav>
    {actions.hidden ? null : <div className="kl-actions">
      {history ? <>
        <button type="button" className="kl-ico" onClick={history.undo} disabled={!history.canUndo} title="Undo (Ctrl+Z)" aria-label="Undo">↶</button>
        <button type="button" className="kl-ico" onClick={history.redo} disabled={!history.canRedo} title="Redo (Ctrl+Y)" aria-label="Redo">↷</button>
      </> : null}
      <button type="button" className="kl-btn is-blue" onClick={actions.auto} disabled={actions.disabled}>Auto build</button>
      {actions.saveError ? <span className="kl-err">Save failed</span> : null}
      <button type="button" className={`kl-save${actions.unsaved ? " is-dirty" : ""}`} onClick={actions.save} disabled={actions.saving || actions.disabled}>
        {actions.saving ? "Saving…" : actions.unsaved ? (actions.saveLabel || "Save") : "Saved ✓"}
      </button>
    </div>}
  </header>;
}

function KartFace({ player, size = "md" }) {
  return <span className={`kl-face kl-face--${size}`}>{player ? <PlayerHeadshot player={player} size={size === "lg" ? "lg" : "md"} /> : null}</span>;
}

function LinesHero({ lineState, playerMap, hub, issues, onFix, assignedPlayers, ahl, affiliateGame, unsaved, touched, advisories = [] }) {
  const [issueIdx, setIssueIdx] = useState(0);
  useEffect(() => { setIssueIdx(0); }, [issues.length]);
  const skaters = new Set();
  for (const g of ["forwards", "defense"]) for (const l of lineState[g] || []) for (const id of Object.values(l.slots || {})) if (id) skaters.add(String(id));
  const goalies = ["Starter", "Backup"].filter((s) => lineState.goalies?.[0]?.slots?.[s]).length;
  const avg = assignedPlayers.length ? Math.round(assignedPlayers.reduce((a, p) => a + p.overall, 0) / assignedPlayers.length) : null;
  const issue = issues[issueIdx] || null;
  const ng = ahl ? affiliateGame : hub?.next_game;
  const l1 = ["LW", "C", "RW"].map((s) => playerMap[String(lineState.forwards?.[0]?.slots?.[s] || "")]).filter(Boolean);
  const l1Ovr = l1.length ? Math.round(l1.reduce((a, p) => a + p.overall, 0) / l1.length) : null;
  const edge = ng?.top_line?.ovr != null && l1Ovr != null ? l1Ovr - ng.top_line.ovr : null;
  const dateLabel = ng?.date ? new Date(`${ng.date}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" }) : "";
  return <section className="kl-hero kl-hero--lineup">
    <article className="kl-tile">
      <em>{ahl ? "Affiliate lineup" : "NHL lineup"}</em>
      <strong>{skaters.size}/18 skaters · {goalies}/2 goalies <small>· {avg ?? "—"} avg OVR</small></strong>
      {hub?.team?.record && !/^0-0-0/.test(String(hub.team.record)) ? <p>{hub.team.record} · PP {hub.team.pp_pct != null ? `${Math.round(hub.team.pp_pct * 1000) / 10}%` : "—"} · PK {hub.team.pk_pct != null ? `${Math.round(hub.team.pk_pct * 1000) / 10}%` : "—"}</p> : null}
    </article>
    <article className={`kl-tile kl-tile--fix${issue ? ` sev-${issue.severity || "warn"}` : " is-clear"}`}>
      <em>{issue ? `Fix this${issues.length > 1 ? ` · ${issueIdx + 1}/${issues.length}` : ""}` : "Lineup check"}</em>
      <strong>{issue ? issue.text : `Legal lineup${!unsaved ? "" : touched ? " · unsaved changes" : " · gaps filled for you, press Save to keep it"}`}</strong>
      {issue?.detail ? <p>{issue.detail}</p> : !issue && advisories.length ? <details className="kl-advice"><summary>{advisories.length} small warning{advisories.length === 1 ? "" : "s"}. See why</summary><ul>{advisories.map((text) => <li key={text}>{text}</li>)}</ul></details> : null}
      <div className="kl-fix-row">
        {issue?.fixLabel ? <button type="button" className="kl-btn is-go" onClick={() => onFix(issue)}>{issue.fixLabel}</button> : null}
        {issues.length > 1 ? <>
          <button type="button" className="kl-ico" onClick={() => setIssueIdx((i) => (i - 1 + issues.length) % issues.length)} aria-label="Previous issue">‹</button>
          <button type="button" className="kl-ico" onClick={() => setIssueIdx((i) => (i + 1) % issues.length)} aria-label="Next issue">›</button>
        </> : null}
      </div>
    </article>
    <article className="kl-tile kl-tile--next">
      <em>{ahl ? "Projected next AHL game" : "Next NHL game"}</em>
      {ng ? <>
        <strong>{ng.home ? "vs" : "@"} {ng.opp_name || ng.opp_abbr} <small>{ng.opp_record || ""}</small></strong>
        <p>{dateLabel}{ng.days_away === 0 ? " · tonight" : ng.days_away === 1 ? " · tomorrow" : ""}</p>
        {ng.top_line ? <div className="kl-match">
          <span>Their top line <b>{ng.top_line.names.join("–")}</b> <i>{ng.top_line.ovr}</i></span>
          {edge != null ? <span className={edge >= 0 ? "ok" : "bad"}>Your L1 {l1Ovr} · {edge >= 0 ? `+${edge} edge` : `${edge} behind`}</span> : null}
        </div> : null}
      </> : <p>{ahl ? "No affiliate matchup projected." : "No game scheduled soon."}</p>}
    </article>
  </section>;
}

function RailCard({ descriptor, player, stat, workload, tier, locked, selected, targetState, onSelect, onToggleLock, onRemove, onKeyDown, registerRef }) {
  const flag = player?.availability?.key === "injured" ? "INJ" : player?.availability?.key === "suspended" || player?.availability?.key === "leave" ? "SUSP" : player && !player.availability?.placeable ? "OUT" : null;
  const classes = ["kl-card", player ? `t-${tier || "none"}` : "is-empty", selected ? "is-sel" : "", locked ? "is-locked" : "", targetState ? `tg-${targetState}` : "", flag ? "is-out" : ""].filter(Boolean).join(" ");
  return <div
    ref={(node) => registerRef && registerRef(descriptor.key, node)}
    data-slot-key={descriptor.key}
    data-pid={player && !locked && player.availability?.placeable ? player.id : undefined}
    className={classes}
    role="button"
    tabIndex={0}
    aria-label={player ? `${descriptor.slot}, ${player.name}, ${player.overall} overall` : `${descriptor.slot}, empty`}
    onClick={(e) => { e.stopPropagation(); onSelect(descriptor); }}
    onKeyDown={(e) => onKeyDown && onKeyDown(e, descriptor)}
  >
    <span className="kl-card-slot">{descriptor.label || descriptor.slot}</span>
    {player ? <>
      <KartFace player={player} />
      <span className="kl-card-body">
        <span className="fm-card-name kl-card-name">{lastOf(player.name)}{player.letter ? ` ${player.letter}` : ""}</span>
        <span className="kl-card-role">{roleName(player) || player.position}{/^[LR]/.test(player.handedness) ? ` · ${player.handedness[0]}` : ""}
          {["LW", "C", "RW"].includes(descriptor.slot) && ["LW", "C", "RW"].includes(player.position) && player.position !== descriptor.slot
            ? <i className="kl-offpos" title={`Natural ${player.position}, playing ${descriptor.slot}. Any forward can play any forward slot; off his natural spot he loses a little.`}>{player.position}→{descriptor.slot}</i> : null}
        </span>
        {selected ? <span className="kl-card-stats"><EnergyPips player={player} /></span> : null}
      </span>
      <span className="kl-card-right">
        <span className={`fm-card-ovr kl-ovr ${overallTierClass(player.overall)}`}>{player.overall}</span>
        {(() => {
          // Overall is the headline badge; this season's points (wins for goalies) sit under it.
          const played = stat && Number(stat.gp) > 0;
          const goalie = isGoalie(player.position);
          const raw = played ? Number(goalie ? stat.w : stat.pts) : 0;
          const v = Number.isFinite(raw) ? raw : 0;
          return <span className="kl-card-pts" title={goalie ? "Wins this season" : "Points this season"} aria-label={`${v} ${goalie ? "wins" : "points"} this season`}><em>{goalie ? "WINS" : "PTS"}</em><b>{v}</b></span>;
        })()}
      </span>
      {flag ? <span className="kl-stamp">{flag}</span> : null}
      {locked ? <span className="kl-lock" title="Locked">🔒</span> : null}
      {selected ? <span className="kl-card-acts">
        <button type="button" onClick={(e) => { e.stopPropagation(); onToggleLock(descriptor); }} title={locked ? "Unlock" : "Lock"}>{locked ? "Unlock" : "Lock"}</button>
        <button type="button" className="danger" onClick={(e) => { e.stopPropagation(); onRemove(descriptor); }} disabled={locked} title="Take him out">Out</button>
      </span> : null}
    </> : <span className="kl-card-empty">+ Drop a player</span>}
  </div>;
}

function RailLink({ link }) {
  const tier = link?.score == null ? "none" : link.tier;
  const title = link?.score == null ? "No data yet" : `Chemistry ${link.score}${link.fresh ? " · new pairing" : ""}`;
  return <span className={`kl-link l-${tier}`} title={title} aria-label={title}><i /></span>;
}

function RailUnit({
  group, line, index, playerMap, links, chemistry, warnings, hub, locks, selectedUnit, selectedSlotKey, selectedPlayer,
  onSelectUnit, onSlotSelect, onSlotKeyDown, registerSlotRef, onToggleLock, onRemove, onShare, onDeploy,
  menuOpen, onMenuToggle, actions, clipboard, slots, goalieSlot = false, ahl, fixedMinutes, workloads, unitIssue, onFix,
}) {
  const selected = selectedUnit?.group === group && selectedUnit?.lineId === line.id;
  const grade = goalieSlot ? null : chemGrade(chemistry?.score);
  const players = slots.map((s) => playerMap[String(line.slots?.[s] || "")] || null);
  const ahlLeader = ahl && players.some((p) => p && (p.letter === "C" || p.letter === "A"));
  const together = goalieSlot ? null : hub?.units?.[unitBookKey(group, players)];
  const share = goalieSlot ? null : shownShare(line, index, group);
  const minutes = ahl ? fixedMinutes?.[group]?.[index] : share == null ? null : (share / 100 * PLANNING_MINUTES.EV).toFixed(1);
  const role = group === "defense" ? pairRoleOf(line, index) : group === "forwards" ? lineRoleOf(line, index) : null;
  const linkFor = (a, b) => (links || []).find((l) => (l.slotA === a && l.slotB === b) || (l.slotA === b && l.slotB === a));
  return <div className={`kl-rail kl-rail--${group}${selected ? " is-sel" : ""}`} onClick={() => onSelectUnit(group, line.id)}>
    <div className={`kl-badge tone-${gradeTone(grade || "—")}`}>
      <small>{group === "defense" ? "Pair" : group === "goalies" ? "Net" : "Line"} {index + 1}</small>
      {grade ? <><b title={ahl ? `Fit ${chemistry?.label || grade} · chemistry ${chemistry?.score ?? "—"}. A leader on this line helps the prospects here grow.` : (together?.gp ? `Chemistry grade from ${together.gp} games together (score ${chemistry?.score ?? "—"}).` : `Projected chemistry: these players have no games together yet, so this is read from their profiles (score ${chemistry?.score ?? "—"}).`)}>{grade}</b>{ahl ? <small>{chemistry?.label || "Fit"}</small> : null}</> : goalieSlot ? <b className="kl-badge-g">G</b> : null}
      {ahlLeader ? <em>Leader</em> : null}
      {warnings?.length ? (() => {
        const errs = warnings.filter((w) => w.level !== "advisory");
        const tip = warnings.map((w) => `${w.level === "advisory" ? "Advisory" : "Must fix"}: ${w.text}`).join("\n");
        return <span className={`kl-badge-warn${errs.length ? "" : " is-advisory"}`} title={tip} aria-label={tip} role="img">{errs.length ? "!" : "⚠"}</span>;
      })() : null}
    </div>
    <div className="kl-cards">
      {slots.map((slot, si) => {
        const descriptor = { key: slotKey(group, line.id, slot), group, lineId: line.id, lineName: line.name, slot, playerId: String(line.slots?.[slot] || "") };
        const player = players[si];
        const slotLinks = (links || []).filter((l) => l.slotA === slot || l.slotB === slot);
        const tiers = slotLinks.map((l) => l.tier);
        const worst = tiers.includes("weak") ? "weak" : tiers.includes("forming") ? "forming" : tiers.includes("strong") ? "strong" : "";
        let targetState = "";
        if (selectedPlayer) targetState = !selectedPlayer.availability?.placeable || !posFit(selectedPlayer, slot) ? "invalid" : player ? "swap" : "valid";
        return <React.Fragment key={descriptor.key}>
          {si > 0 && !goalieSlot ? <RailLink link={linkFor(slots[si - 1], slot)} /> : null}
          <RailCard
            descriptor={descriptor}
            player={player}
            stat={player ? hub?.players?.[player.id] : null}
            workload={player ? workloads?.[player.id] : null}
            tier={worst}
            locked={Boolean(locks[descriptor.key])}
            selected={selectedSlotKey === descriptor.key}
            targetState={targetState}
            onSelect={onSlotSelect}
            onToggleLock={onToggleLock}
            onRemove={onRemove}
            onKeyDown={onSlotKeyDown}
            registerRef={registerSlotRef}
          />
        </React.Fragment>;
      })}
    </div>
    {!goalieSlot && !ahl ? <div className="kl-together" title="Even-strength results while these players are on the ice together this season">
      {together && together.gp ? <>
        <span><b>{together.gp}</b>GP</span>
        <span><b>{together.gf}–{together.ga}</b>GF–GA</span>
        <span><b>{together.pts}</b>PTS</span>
        <span><b>{together.xgf_pct != null ? `${Math.round(together.xgf_pct)}%` : "—"}</b>xGF</span>
      </> : <span className="kl-together-none">{hub ? "No shared games yet" : "Results unavailable"}</span>}
    </div> : null}
    {!goalieSlot && ahl ? <div className="kl-ctrl" title="AHL ice time comes from the line slot, not a slider: each player on this unit plays about this much per game, all situations included."><b>{minutes ?? "—"} min</b><small>about this per player, per game · set by slot</small></div> : null}
    {!goalieSlot && !ahl ? <div className="kl-ctrl" onClick={(e) => e.stopPropagation()}>
      <label className="kl-role" title={role?.hint}>
        <span>Job</span>
        <select value={role?.id} onChange={(e) => {
          if (group === "defense") onDeploy(group, line.id, { pair_role: e.target.value });
          else {
            const r = LINE_ROLES.find((x) => x.id === e.target.value);
            if (r) onDeploy(group, line.id, { zone: r.zone, usage: r.usage });
          }
        }}>
          {(group === "defense" ? PAIR_ROLES : LINE_ROLES).map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}
        </select>
      </label>
      <div className="kl-min">
        <b>{minutes}</b><span>EV MIN</span>
        <input
          type="range" min={shareLimits(group)[0]} max={shareLimits(group)[1]} step={1}
          value={Math.max(shareLimits(group)[0], Math.min(shareLimits(group)[1], Math.round(share)))}
          onChange={(e) => onShare(group, line.id, e.target.value)}
          onPointerDown={(e) => e.stopPropagation()}
          aria-label={`${group === "defense" ? "Pair" : "Line"} ${index + 1} even-strength share`}
        />
        <small>{Math.round(share)}%</small>
      </div>
    </div> : null}
    <button type="button" className="kl-menu-btn" onClick={(e) => { e.stopPropagation(); onMenuToggle(group, line.id); }} aria-label="Unit actions">⋯</button>
    {unitIssue ? <div className="kl-unit-issue" onClick={(e) => e.stopPropagation()}>{unitIssue.text}{unitIssue.fixLabel ? <button type="button" className="kl-btn" onClick={() => onFix(unitIssue)}>{unitIssue.fixLabel}</button> : null}</div> : null}
    {menuOpen ? <UnitMenu line={line} group={group} locks={locks} clipboard={clipboard} actions={actions} /> : null}
  </div>;
}

function KartBoard({
  lineState, playerMap, chemistryByUnit, warningsByUnit, linksByUnit, hub, mode, setMode, showThird, shareTotals, onCoach,
  goaliePanel, rosterEmpty, unitIssues = {}, ahl, ...rest
}) {
  const showF = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.FORWARDS;
  const showD = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.DEFENSE;
  const showG = mode === LINEUP_MODES.ALL || mode === LINEUP_MODES.GOALIES;
  const coach = lineState.coach_adjustments || "light";
  const total = (t) => (t == null ? null : <span className={`kl-total${Math.round(t) === 100 ? " ok" : " bad"}`}>Ice time {Math.round(t)}%{Math.round(t) === 100 ? " ✓" : " · must be 100"}</span>);
  const common = { playerMap, hub, ahl, ...rest };
  return <section className={`lb-region lb-board-region kl-board mode-${mode}`}>
    <div className="kl-filter">
      {[[LINEUP_MODES.ALL, "All"], [LINEUP_MODES.FORWARDS, "Forwards"], [LINEUP_MODES.DEFENSE, "Defence"], [LINEUP_MODES.GOALIES, "Goalies"]].map(([id, label]) => (
        <button type="button" key={id} className={mode === id ? "is-on" : ""} onClick={() => setMode(id)}>{label}</button>
      ))}
      {!ahl && mode !== LINEUP_MODES.GOALIES ? <span className="kl-legend" title="Special-teams minutes use saved units and shares. Actual game time varies.">Minutes assume {PLANNING_MINUTES.EV} at even strength</span> : null}
      <div className="lb-mobile-tools">
        <button type="button" className="lb-icon" onClick={rest.onTogglePool} aria-label="Open player pool">☰</button>
      </div>
    </div>
    {rosterEmpty ? <div className="lb-empty">Roster unavailable</div> : <div className="fm-scroll kl-scroll">
      {showF ? <div className="kl-section">
        <div className="kl-section-head">
          <h3>Forwards</h3>
          {total(shareTotals?.forwards)}
          {!ahl ? <span className="kl-coach" title="What the coach changes during a game">
            Coach during games
            {COACH_CONTROL.map(([m, label, hint]) => <button type="button" key={m} title={hint} className={coach === m ? "is-on" : ""} onClick={() => onCoach?.(m)}>{label}</button>)}
          </span> : null}
        </div>
        {lineState.forwards.map((line, i) => <RailUnit key={line.id} {...common} group="forwards" line={line} index={i} slots={["LW", "C", "RW"]}
          unitIssue={unitIssues[line.id]}
          links={linksByUnit[`forwards:${line.id}`] || []} chemistry={chemistryByUnit[`forwards:${line.id}`]} warnings={warningsByUnit[`forwards:${line.id}`] || []}
          menuOpen={rest.menuKey === `forwards:${line.id}`} />)}
      </div> : null}
      {showD ? <div className="kl-section">
        <div className="kl-section-head"><h3>Defence</h3>{total(shareTotals?.defense)}</div>
        {lineState.defense.map((line, i) => <RailUnit key={line.id} {...common} group="defense" line={line} index={i} slots={["LD", "RD"]}
          unitIssue={unitIssues[line.id]}
          links={linksByUnit[`defense:${line.id}`] || []} chemistry={chemistryByUnit[`defense:${line.id}`]} warnings={warningsByUnit[`defense:${line.id}`] || []}
          menuOpen={rest.menuKey === `defense:${line.id}`} />)}
      </div> : null}
      {showG ? <div className="kl-section">
        <div className="kl-section-head"><h3>Goalies</h3></div>
        {lineState.goalies.map((line, i) => <RailUnit key={line.id} {...common} group="goalies" goalieSlot line={line} index={i}
          slots={["Starter", "Backup", ...(showThird ? ["Third"] : [])]} links={[]} chemistry={null} warnings={warningsByUnit[`goalies:${line.id}`] || []}
          menuOpen={rest.menuKey === `goalies:${line.id}`} />)}
        {ahl ? null : mode === LINEUP_MODES.GOALIES ? goaliePanel : <p className="kl-goalie-hint"><button type="button" onClick={() => setMode(LINEUP_MODES.GOALIES)}>Choose who starts when</button></p>}
      </div> : null}
    </div>}
  </section>;
}

function KartDrawer({ open, onClose, player, stat, line, group, chemistry, links, warnings, hub, playerMap, locked, onToggleLock, onRemove, onFixUnit, ahl, workload }) {
  if (!open) return null;
  const bar = (label, v) => (v == null ? null : <div className="kl-bar"><span>{label}</span><i><s style={{ width: `${Math.max(0, Math.min(100, v))}%` }} /></i><b>{Math.round(v)}</b></div>);
  if (player) {
    const mySlot = Object.entries(line?.slots || {}).find(([, id]) => String(id || "") === String(player.id))?.[0];
    const seen = new Set();
    const mates = (links || []).filter((l) => l.score != null && mySlot && (l.slotA === mySlot || l.slotB === mySlot)).map((l) => {
      const other = playerMap[String(line?.slots?.[l.slotA === mySlot ? l.slotB : l.slotA] || "")];
      if (!other || seen.has(other.id)) return null;
      seen.add(other.id);
      return { name: lastOf(other.name), tier: l.tier, score: l.score };
    }).filter(Boolean);
    const g = isGoalie(player.position);
    return <aside className="kl-drawer" aria-label="Player card">
      <button type="button" className="kl-drawer-x" onClick={onClose} aria-label="Close">×</button>
      <div className="kl-pc-hero">
        <KartFace player={player} size="lg" />
        <div>
          <strong>{player.name}</strong>
          <span>{player.position} · {roleName(player) || "—"}{player.age ? ` · ${player.age}` : ""}</span>
          <b className="kl-pc-ovr">{player.overall}</b>
        </div>
      </div>
      <div className="kl-pc-season">
        {stat ? (g
          ? [["GP", stat.gp], ["W", stat.w], ["SV%", stat.sv_pct != null ? stat.sv_pct.toFixed(3).replace(/^0/, "") : "—"], ["GAA", stat.gaa ?? "—"]]
          : [["GP", stat.gp], ["G", stat.g], ["A", stat.a], ["P", stat.pts], ["+/-", stat.pm > 0 ? `+${stat.pm}` : stat.pm], ["TOI", stat.toi_pg ?? "—"]]
        ).map(([k, v]) => <span key={k}><b>{v ?? 0}</b>{k}</span>) : <span className="kl-muted">No games yet this season</span>}
      </div>
      <div className="kl-pc-block">
        <h4>Right now</h4>
        {bar("Energy", energyOf(player))}
        {bar("Morale", player.morale)}
        {bar("Confidence", player.confidence)}
        {player.availability?.key !== "active" ? <p className="kl-warnline">{player.availability?.label}: {player.availability?.reason}</p> : null}
      </div>
      {workload ? <div className="kl-pc-block">
        <h4>Projected workload</h4>
        <p>{Object.entries(workload).map(([state, minutes]) => `${state} ${minutes.toFixed(1)} min`).join(" · ")}</p>
        <small>Uses the current lineup and saved special teams.</small>
      </div> : null}
      {mates.length ? <div className="kl-pc-block">
        <h4>With his linemates</h4>
        <div className="kl-chips">{mates.map((m) => <span key={m.name} className={`kl-chip l-${m.tier}`} title={`Chemistry ${m.score}`}>{m.name} · {m.tier === "strong" ? "clicks" : m.tier === "weak" ? "clash" : "building"}</span>)}</div>
      </div> : null}
      <div className="kl-pc-acts">
        <button type="button" className="kl-btn" onClick={onToggleLock}>{locked ? "Unlock slot" : "Lock slot"}</button>
        <button type="button" className="kl-btn is-red" onClick={onRemove} disabled={locked}>Take out</button>
      </div>
    </aside>;
  }
  if (!line) return null;
  const ps = Object.values(line.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean);
  const together = hub?.units?.[unitBookKey(group, ps)];
  const grade = chemGrade(chemistry?.score);
  const strong = (links || []).filter((l) => l.tier === "strong").length;
  const weak = (links || []).filter((l) => l.tier === "weak");
  const bullets = [];
  if (strong) bullets.push(`${strong} pairing${strong > 1 ? "s" : ""} that click`);
  weak.slice(0, 1).forEach((l) => bullets.push(`${lastOf(playerMap[String(line.slots?.[l.slotA] || "")]?.name)} and ${lastOf(playerMap[String(line.slots?.[l.slotB] || "")]?.name)} clash`));
  (warnings || []).slice(0, 2).forEach((w) => bullets.push(shortText(w.text, 14)));
  return <aside className="kl-drawer" aria-label="Unit card">
    <button type="button" className="kl-drawer-x" onClick={onClose} aria-label="Close">×</button>
    <div className="kl-uc-hero">
      {!ahl && group !== "goalies" ? <b className={`kl-grade tone-${gradeTone(grade)}`}>{grade}</b> : null}
      <div><strong>{line.name}</strong><span>{ps.map((p) => lastOf(p.name)).join(" – ") || "Empty"}</span></div>
    </div>
    {!ahl && group !== "goalies" ? <div className="kl-pc-season">
      {together && together.gp ? [["GP", together.gp], ["GF", together.gf], ["GA", together.ga], ["PTS", together.pts], ["xGF%", together.xgf_pct != null ? Math.round(together.xgf_pct) : "—"]].map(([k, v]) => <span key={k}><b>{v}</b>{k}</span>)
        : <span className="kl-muted">{hub ? "No games together yet. Results show here once they play." : "Shared results unavailable."}</span>}
    </div> : null}
    {!ahl && group !== "goalies" && chemistry?.score != null && !chemistry?.calculating ? (() => {
      // Same curve as SimEngine engine.chem_edge: 60 is a typical unit.
      const e = Math.max(-1, Math.min(1, (Number(chemistry.score) - 60) / 30));
      const pct = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v))}%`;
      return <div className="kl-pc-block">
        <h4>Modeled chemistry</h4>
        {chemistry.linemateFit != null ? <p>Projected linemate compatibility <b>{chemistry.linemateFit}/100</b></p> : null}
        {chemistry.timeTogether ? (() => {
          const tt = chemistry.timeTogether;
          const pctBuilt = Math.round((Number(tt.progress) || 0) * 100);
          const form = Number(tt.form) || 0;
          const played = Math.round(Number(tt.played) || 0);
          const trend = played < 1 ? "Untested" : form >= 0.15 ? "Building" : form <= -0.15 ? "Slipping" : "Stalled";
          return <div className="kl-chem-grow">
            <div className="kl-chem-grow__top">
              <span>Earned on the ice · <em>{trend}</em></span>
              <b>+{Math.round(tt.gain)} <small>of +{Math.round(tt.ceiling)}</small></b>
            </div>
            <i><s style={{ width: `${pctBuilt}%` }} /></i>
            <p>{played} games together. {pctBuilt >= 90 ? "Fully built." : "Only grows when this unit wins its minutes: points, goal differential and shot share. Bad games wear it down."} Splitting them up slowly erases it.</p>
          </div>;
        })() : null}
        <div className="kl-chem-fx">
          <span className={e >= 0 ? "up" : "down"}><b>{pct(10 * e)}</b>shot quality</span>
          <span className={e >= 0 ? "up" : "down"}><b>{pct(-7 * e)}</b>chances against</span>
          <span className={e >= 0 ? "up" : "down"}><b>{pct(12 * e)}</b>share of goals</span>
        </div>
      </div>;
    })() : null}
    <div className="kl-pc-block">
      <h4>Read</h4>
      {bullets.length ? <ul className="kl-bullets">{bullets.slice(0, 3).map((b, i) => <li key={i}>{b}</li>)}</ul> : <p className="kl-muted">Nothing to flag.</p>}
    </div>
    {group !== "goalies" ? <div className="kl-pc-acts"><button type="button" className="kl-btn is-go" onClick={onFixUnit}>Auto build this unit</button></div> : null}
  </aside>;
}

export function EvenStrengthLines(props) {
  const { franchiseState, setScreen, setFranchiseState, setNavGuard, pendingPromiseNav, setPendingPromiseNav } = useGameUI();
  // AHL mode: same Edit Lines screen for the affiliate (no chemistry layer).
  const ahl = Boolean(props.ahl);
  const [ahlData, setAhlData] = useState(null);
  const [ahlView, setAhlView] = useState("growth");
  const ahlGrowth = ahl && ahlView === "growth";
  const sessionId = ahl ? `ahl:${getFranchiseSessionId()}` : getFranchiseSessionId();
  useEffect(() => {
    if (!ahl) return undefined;
    let active = true;
    // Refetch when the day moves or a call-up / send-down changes the affiliate roster.
    getAhlLines().then((d) => { if (active) setAhlData(d || null); }).catch(() => { if (active) setAhlData((prev) => prev || { roster: [], lines: null }); });
    return () => { active = false; };
  }, [ahl, franchiseState?.calendar_cursor, franchiseState?.roster_revision]);
  const team = useMemo(() => teamIdentity(franchiseState, props), [franchiseState, props]);
  const [chemReport, setChemReport] = useState(null);
  const [chemLoading, setChemLoading] = useState(true);
  const [chemNonce, setChemNonce] = useState(0);
  // Which lineup the current chemistry report describes ("saved" or a preview key).
  const [chemKey, setChemKey] = useState("saved");
  const [search, setSearch] = useState("");
  const [mode, setMode] = useState(LINEUP_MODES.ALL);
  // Which strategy section is open ("" = none). Arriving from PP/PK with a section picked opens it.
  const [strategyTab, setStrategyTab] = useState(() => { try { const t = sessionStorage.getItem("sbd.openTab") || ""; sessionStorage.removeItem("sbd.openTab"); return t; } catch { return ""; } });
  const [selectedUnit, setSelectedUnit] = useState({ group: "forwards", lineId: "f1" });
  const [selectedSlotKey, setSelectedSlotKey] = useState("");
  const [selectedPlayerId, setSelectedPlayerId] = useState("");
  const [tab, setTab] = useState("unit");
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [poolOpen, setPoolOpen] = useState(false);
  const [menuKey, setMenuKey] = useState("");
  const [clipboard, setClipboard] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [history, setHistory] = useState([]);
  const [future, setFuture] = useState([]);
  const [locks, setLocks] = useState({});
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [toast, setToast] = useState(null);
  const [announcement, setAnnouncement] = useState("");
  const [autoBuild, setAutoBuild] = useState({ open: false, mode: "position", scope: null });
  const [lineState, setLineState] = useState(() => {
    const cached = ahl ? null : readSessionLineupCache(LINEUP_KIND, sessionId);
    return cached?.forwards && cached?.defense && cached?.goalies ? cloneLines(cached) : emptyLines(false);
  });
  const [savedSnapshot, setSavedSnapshot] = useState(() => snapshot(lineState, {}));
  const openedKey = useRef("");
  const hydratedSession = useRef("");
  const rosterKeyRef = useRef("");
  const navWarnedAt = useRef(0);
  const staleNotice = useRef("");
  const slotRefs = useRef(new Map());

  // Refetch after every save so the report stops describing the previous lineup.
  useEffect(() => {
    let active = true;
    if (ahl) { setChemReport(null); setChemLoading(false); return () => { active = false; }; }
    setChemLoading(true);
    getFranchiseChemistry()
      .then((data) => { if (active) { setChemReport(data || null); setChemKey("saved"); } })
      .catch(() => { if (active) setChemReport(null); })
      .finally(() => { if (active) setChemLoading(false); });
    return () => { active = false; };
  }, [franchiseState?.session_id, chemNonce, ahl]);

  // Unsaved edits are scored live by the backend chemistry model (nothing is
  // saved), so a swap shows its real chemistry immediately instead of an
  // estimate that changes on save.
  useEffect(() => {
    if (ahl) return undefined;
    if (JSON.stringify(lineState) === JSON.stringify(savedSnapshot?.lineState)) return undefined;
    let active = true;
    const key = JSON.stringify(lineState);
    const timer = window.setTimeout(() => {
      previewFranchiseChemistry(lineState)
        .then((data) => { if (active && data) { setChemReport(data); setChemKey(key); } })
        // A failed preview falls back to the estimate instead of "scoring" forever.
        .catch(() => { if (active) setChemKey(key); });
    }, 300);
    return () => { active = false; window.clearTimeout(timer); };
  }, [lineState, savedSnapshot, ahl]);

  const players = useMemo(() => {
    if (ahl) return (Array.isArray(ahlData?.roster) ? ahlData.roster : []).map(normalizePlayer);
    return liveNhlPlayers(franchiseState, props);
  }, [franchiseState, props, ahl, ahlData]);
  const playerMap = useMemo(() => players.reduce((map, player) => { map[player.id] = player; return map; }, {}), [players]);
  const showThird = !ahl && (players.filter((player) => isGoalie(player.position)).length >= 3 || Boolean(lineState.goalies?.[0]?.slots?.Third));

  const rosterKey = useMemo(() => players.map((player) => player.id).join("|"), [players]);
  useEffect(() => {
    if (!players.length) return;
    const first = hydratedSession.current !== sessionId;
    const rosterChanged = Boolean(rosterKeyRef.current) && rosterKeyRef.current !== rosterKey;
    if (!first && rosterChanged) {
      setLineState((current) => {
        const cleaned = sanitizeLineup(current, players, showThird);
        if (cleaned.removed > 0) {
          setToast({ type: "warning", message: `${cleaned.removed} player${cleaned.removed === 1 ? "" : "s"} no longer on the roster left the lines.` });
        }
        return cleaned.lineState;
      });
      rosterKeyRef.current = rosterKey;
      return;
    }
    if (!first) return;
    const backendRaw = ahl ? ahlData?.lines : franchiseState?.lines?.even_strength?.lines;
    const backend = backendRaw ? sanitizeLineup({ ...backendRaw, goalie_plan: ahl ? undefined : franchiseState?.lines?.even_strength?.goalie_plan }, players, showThird) : null;
    const cacheRaw = ahl ? null : readSessionLineupCache(LINEUP_KIND, sessionId);
    const cache = cacheRaw ? sanitizeLineup(cacheRaw, players, showThird) : null;
    const hasBackend = Boolean(backend?.retained);
    const hasCache = Boolean(cache?.retained);
    const chosen = hasBackend ? backend : hasCache ? cache : { lineState: buildBestInitialLines(players, "position", showThird), removed: 0 };
    // Only the backend counts as "saved": a browser-cached or auto-built lineup
    // is still unsaved, otherwise the Chemistry report projects different lines.
    const savedBase = hasBackend ? chosen.lineState : emptyLines(showThird);
    // AHL lines have no deploy shares (ice time is set by the slot), so they never need one.
    const needsDeploySave = !ahl && hasBackend && [...(backendRaw?.forwards || []), ...(backendRaw?.defense || [])].some((line) => line && line.toi_share == null);
    hydratedSession.current = sessionId;
    rosterKeyRef.current = rosterKey;
    const next = chosen.lineState;
    next.coach_adjustments = String(backendRaw?.coach_adjustments || cacheRaw?.coach_adjustments || "light");
    setLineState(next);
    openedKey.current = snapshotKey(snapshot(next, {}));
    setLocks({});
    setHistory([]);
    setFuture([]);
    setSelectedSlotKey("");
    setSelectedPlayerId("");
    if (needsDeploySave) {
      const stripped = cloneLines(chosen.lineState);
      for (const line of [...stripped.forwards, ...stripped.defense]) delete line.toi_share;
      setSavedSnapshot(snapshot(stripped, {}));
    } else {
      setSavedSnapshot(snapshot(savedBase, {}));
    }
    if (chosen.removed > 0 && staleNotice.current !== sessionId) {
      staleNotice.current = sessionId;
      setToast({ type: "warning", message: `${chosen.removed} stale assignments removed.` });
    }
  }, [players, rosterKey, franchiseState?.lines, sessionId, showThird, ahl, ahlData]);
  useEffect(() => {
    const nav = pendingPromiseNav;
    if (!nav?.player_id) return;
    if (!players.length || hydratedSession.current !== sessionId) return;
    const screen = String(nav.screen || "");
    const wantsAhl = screen === "ahl_center";
    const wantsLines = screen === "edit_lines" || screen === "";
    if (ahl && !wantsAhl) return;
    if (!ahl && !wantsLines) return;
    if (!lineState?.forwards) return;
    const pid = String(nav.player_id);
    const row = findAssignment(lineState, pid);
    if (String(nav.unit || "") === "goalies") setMode(LINEUP_MODES.GOALIES);
    else if (row?.group === "defense") setMode(LINEUP_MODES.DEFENSE);
    else if (row?.group === "goalies") setMode(LINEUP_MODES.GOALIES);
    if (row) {
      setSelectedUnit({ group: row.group, lineId: row.lineId });
      setSelectedSlotKey(row.key);
    }
    setSelectedPlayerId(pid);
    setPoolOpen(true);
    const message = wantsAhl
      ? "Call him up and dress him to keep the promise."
      : String(nav.unit || "") === "goalies"
        ? "Make him the starter to keep the promise."
        : "Move him up a line to keep the promise.";
    setToast({ type: "warning", message: nav.label || message });
    setPendingPromiseNav?.(null);
  }, [pendingPromiseNav, lineState, ahl, setPendingPromiseNav, players.length, sessionId]);
  useEffect(() => { if (!ahl && hydratedSession.current && players.length) writeSessionLineupCache(LINEUP_KIND, lineState, sessionId); }, [lineState, players.length, sessionId, ahl]);
  useEffect(() => { if (toast?.type !== "success") return undefined; const timer = window.setTimeout(() => setToast(null), 2600); return () => window.clearTimeout(timer); }, [toast]);

  const unsaved = useMemo(() => snapshotKey(snapshot(lineState, locks)) !== snapshotKey(savedSnapshot), [lineState, locks, savedSnapshot]);
  // Lines the screen filled in by itself are "unsaved", but leaving loses nothing the GM did.
  const touched = useMemo(() => snapshotKey(snapshot(lineState, locks)) !== openedKey.current, [lineState, locks]);
  const assignedSet = useMemo(() => new Set(descriptors(lineState, showThird).map((row) => row.playerId).filter(Boolean)), [lineState, showThird]);
  const assignedWhere = useMemo(() => {
    const out = {};
    const idx = { forwards: {}, defense: {} };
    for (const group of ["forwards", "defense"]) (lineState[group] || []).forEach((line, i) => { idx[group][line.id] = i + 1; });
    for (const row of descriptors(lineState, showThird)) {
      if (!row.playerId) continue;
      out[row.playerId] = row.group === "goalies" ? row.slot
        : row.group === "defense" ? `Pair ${idx.defense[row.lineId] || ""} · ${row.slot}`
          : `Line ${idx.forwards[row.lineId] || ""} · ${row.slot}`;
    }
    return out;
  }, [lineState, showThird]);
  const lockedSet = useMemo(() => {
    const set = new Set();
    for (const row of descriptors(lineState, showThird)) if (locks[row.key] && row.playerId) set.add(row.playerId);
    return set;
  }, [lineState, locks, showThird]);
  const duplicateIds = useMemo(() => new Set(duplicates(lineState).map((entry) => entry.playerId)), [lineState]);

  const linksByUnit = useMemo(() => {
    const result = {};
    for (const line of lineState.forwards || []) result[`forwards:${line.id}`] = buildLinks(FWD_LINKS, FWD_GEO, slotPlayersFor(line, playerMap), chemReport);
    for (const line of lineState.defense || []) result[`defense:${line.id}`] = buildLinks(DEF_LINKS, DEF_GEO, slotPlayersFor(line, playerMap), chemReport);
    for (const line of lineState.goalies || []) result[`goalies:${line.id}`] = [];
    return result;
  }, [lineState, playerMap, chemReport]);

  // Depth relationship between consecutive units: the anchor players carry it.
  const depthLinks = useMemo(() => {
    const chain = (lines, anchorSlot) => {
      const out = [];
      for (let index = 0; index < lines.length - 1; index += 1) {
        const a = playerMap[String(lines[index]?.slots?.[anchorSlot] || "")];
        const b = playerMap[String(lines[index + 1]?.slots?.[anchorSlot] || "")];
        const bond = a && b ? pairChemistry(a, b, chemReport, anchorSlot, anchorSlot) : null;
        out.push({ score: bond?.score ?? null, tier: bond ? linkTier(bond.score) : "empty" });
      }
      return out;
    };
    return { forwards: chain(lineState.forwards || [], "C"), defense: chain(lineState.defense || [], "LD") };
  }, [lineState, playerMap, chemReport]);

  const allLinks = useMemo(() => Object.values(linksByUnit).flat().filter((link) => link.score != null), [linksByUnit]);
  const chemMeter = useMemo(() => allLinks.map((link) => link.tier), [allLinks]);

  const lineKey = useMemo(() => JSON.stringify(lineState), [lineState]);
  const savedKey = useMemo(() => JSON.stringify(savedSnapshot?.lineState), [savedSnapshot]);
  // True while the report on screen still describes a different lineup.
  const chemPending = !ahl && (lineKey === savedKey ? chemKey !== "saved" && chemKey !== lineKey : chemKey !== lineKey);
  const chemistryByUnit = useMemo(() => {
    const result = {};
    for (const group of GROUPS) for (const line of lineState[group] || []) {
      const unitPlayers = Object.values(line.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean);
      const computed = calculateUnitChemistry(unitPlayers, group === "defense" ? "defense" : group === "goalies" ? "goalie" : "forward", chemReport);
      // Only the backend unit score is graded. The old fallback graded the average of
      // the pair links (a different, inflated scale), so a new line showed A+ for a
      // moment and then "randomly" fell to D when the real score landed.
      if (computed?.projected && group !== "goalies" && unitPlayers.length >= 2 && chemPending) {
        result[`${group}:${line.id}`] = { ...computed, score: null, label: "Scoring…", calculating: true };
      } else {
        result[`${group}:${line.id}`] = computed;
      }
    }
    return result;
  }, [lineState, playerMap, chemReport, chemPending]);
  const warningsByUnit = useMemo(() => {
    const result = {};
    for (const group of GROUPS) for (const line of lineState[group] || []) result[`${group}:${line.id}`] = unitWarnings(line, group, playerMap, chemReport, duplicateIds);
    return result;
  }, [lineState, playerMap, chemReport, duplicateIds]);
  const seasonToiWarnings = useMemo(() => {
    const rows = franchiseState?.flags?.lineup_toi_mismatches || [];
    return rows.map((row) => ({
      key: `toi-${row.player_id || row.name}`,
      text: `${row.name}: saved as ${row.line_role}, but season TOI is ${row.avg_toi_min} min/game (expected ~${row.expected_toi_min} min for that line).`,
      type: "toi",
    }));
  }, [franchiseState?.flags?.lineup_toi_mismatches]);
  const validation = useMemo(() => validateLineup(lineState, playerMap), [lineState, playerMap]);
  const selectedLine = useMemo(() => lineState[selectedUnit.group]?.find((line) => line.id === selectedUnit.lineId) || lineState[selectedUnit.group]?.[0] || null, [lineState, selectedUnit]);
  const selectedSlot = useMemo(() => findSlot(lineState, selectedSlotKey), [lineState, selectedSlotKey]);
  const selectedPlayer = useMemo(() => playerMap[selectedPlayerId || selectedSlot?.playerId] || null, [playerMap, selectedPlayerId, selectedSlot]);
  const unitPlayers = useMemo(() => selectedLine ? Object.values(selectedLine.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean) : [], [selectedLine, playerMap]);
  const selectedChemistry = useMemo(() => chemistryByUnit[`${selectedUnit.group}:${selectedLine?.id}`] || calculateUnitChemistry([], "forward", chemReport), [chemistryByUnit, selectedUnit, selectedLine, chemReport]);
  const selectedLinks = useMemo(() => linksByUnit[`${selectedUnit.group}:${selectedLine?.id}`] || [], [linksByUnit, selectedUnit, selectedLine]);
  const selectedWarnings = useMemo(() => warningsByUnit[`${selectedUnit.group}:${selectedLine?.id}`] || validation.errors, [warningsByUnit, selectedUnit, selectedLine, validation.errors]);
  const inspectorWarnings = useMemo(
    () => (tab === "warnings" ? [...seasonToiWarnings, ...selectedWarnings] : selectedWarnings),
    [tab, seasonToiWarnings, selectedWarnings],
  );
  const focusSlot = useMemo(() => selectedSlot?.slot || Object.entries(selectedLine?.slots || {}).find(([, id]) => !id)?.[0] || Object.keys(selectedLine?.slots || {})[0] || null, [selectedSlot, selectedLine]);

  const filteredPool = useMemo(() => {
    const query = search.trim().toLowerCase();
    return sortPoolPlayers(players.filter((player) => (mode !== LINEUP_MODES.GOALIES || isGoalie(player.position))
      && (!query || `${player.name} ${player.position} ${player.role}`.toLowerCase().includes(query))), "overall", focusSlot);
  }, [players, search, focusSlot, mode]);
  const comparisonPlayers = useMemo(() => selectedSlot ? sortPoolPlayers(players.filter((player) => posFit(player, selectedSlot.slot)).map((player) => ({ ...player, fit: chemistryFitScore(player, selectedSlot.slot) })), "overall", selectedSlot.slot).slice(0, 5) : [], [players, selectedSlot]);
  const assignedPlayers = useMemo(() => [...assignedSet].map((id) => playerMap[id]).filter(Boolean), [assignedSet, playerMap]);
  const teamChemistry = useMemo(() => {
    const scores = Object.entries(chemistryByUnit || {})
      .filter(([key, entry]) => !key.startsWith("goalies:") && entry && entry.score != null && !entry.calculating)
      .map(([, entry]) => Number(entry.score))
      .filter((score) => Number.isFinite(score) && score > 0);
    if (!scores.length) return { score: 0, projected: true };
    return {
      score: Math.round(scores.reduce((sum, score) => sum + score, 0) / scores.length),
      // Goalie tandems aren't scored as a unit by the backend, so only skater
      // units decide whether the board is live or projected.
      projected: Object.entries(chemistryByUnit || {}).some(([key, entry]) => !key.startsWith("goalies:") && entry?.projected),
    };
  }, [chemistryByUnit]);
  const statusMetrics = useMemo(() => {
    const skaters = new Set();
    for (const group of ["forwards", "defense"]) for (const line of lineState[group] || []) for (const id of Object.values(line.slots || {})) if (id) skaters.add(String(id));
    const activeGoalies = ["Starter", "Backup"].filter((slot) => lineState.goalies?.[0]?.slots?.[slot]).length;
    const scratches = players.filter((player) => player.availability?.key === "scratched").length;
    const average = assignedPlayers.length ? Math.round(assignedPlayers.reduce((sum, player) => sum + player.overall, 0) / assignedPlayers.length) : null;
    const warningCount = Object.values(warningsByUnit).reduce((sum, warnings) => sum + warnings.length, 0) + validation.errors.length;
    const freshCount = allLinks.filter((link) => link.fresh).length;
    return [
      { label: "Skaters", value: `${skaters.size}/18`, tone: skaters.size === 18 ? "good" : "warn" },
      { label: "Goalies", value: `${activeGoalies}/2`, tone: activeGoalies === 2 ? "good" : "warn" },
      { label: "Team chem", value: assignedPlayers.length ? teamChemistry.score : null, title: "Average chemistry across all dressed lines, pairs, and goalies" },
      { label: "Avg OVR", value: average },
      { label: "New pairs", value: freshCount, tone: freshCount ? "warn" : "good", title: "Pairings with no shared history yet" },
      { label: "Scratches", value: scratches },
      { label: "Warnings", value: warningCount, tone: warningCount ? "warn" : "good" },
    ];
  }, [lineState, players, assignedPlayers, warningsByUnit, validation.errors, teamChemistry, allLinks]);
  const autoPreview = useMemo(() => autoBuild.open ? autoBuildState({ current: lineState, players, locks, mode: autoBuild.mode, scope: autoBuild.scope, includeThird: showThird }) : lineState, [autoBuild, lineState, players, locks, showThird]);
  const autoChanges = useMemo(() => previewChanges(lineState, autoPreview, playerMap), [lineState, autoPreview, playerMap]);

  const commit = useCallback((nextLines, nextLocks = locks, message = "Lineup updated.") => {
    const before = snapshot(lineState, locks);
    const after = snapshot(nextLines, nextLocks);
    if (snapshotKey(before) === snapshotKey(after)) return false;
    setHistory((current) => [...current, before].slice(-HISTORY_LIMIT));
    setFuture([]);
    setLineState(after.lineState);
    setLocks(after.locks);
    setSaveError(false);
    setAnnouncement(message);
    return true;
  }, [lineState, locks]);

  const onShareSet = useCallback((group, lineId, raw) => {
    const units = lineState[group] || [];
    const index = units.findIndex((line) => line.id === lineId);
    if (index < 0) return;
    const shares = editShares(units.map((line, i) => shownShare(line, i, group)), index, Number(raw), group);
    commit(
      { ...lineState, [group]: units.map((line, i) => ({ ...line, toi_share: shares[i] })) },
      locks,
      "Ice time updated."
    );
  }, [lineState, locks, commit]);
  const shareTotals = useMemo(() => {
    if (ahl) return null;
    const sum = (group) => (lineState[group] || []).reduce((acc, line, i) => acc + (Number(shownShare(line, i, group)) || 0), 0);
    return { forwards: sum("forwards"), defense: sum("defense") };
  }, [lineState, ahl]);
  const sharesValid = ahl || ["forwards", "defense"].every((group) => validShares(lineState[group].map((line, i) => shownShare(line, i, group)), group));
  const shareMessage = shareTotals && !sharesValid
    ? `Ice time must add up to 100% per group, with ${SHARE_LIMITS.forwards[0]}–${SHARE_LIMITS.forwards[1]}% per forward line and ${SHARE_LIMITS.defense[0]}–${SHARE_LIMITS.defense[1]}% per pair. Past that, players tire and lose their edge.`
    : "";
  const guardedSetScreen = useCallback((next) => {
    if (!sharesValid) {
      setToast({ type: "error", message: `${shareMessage} Fix it before leaving Lines.` });
      return;
    }
    setScreen(next);
  }, [sharesValid, shareMessage, setScreen]);
  const onCoach = useCallback((modeId) => {
    const mode = ["off", "light", "full"].includes(modeId) ? modeId : "light";
    commit({ ...lineState, coach_adjustments: mode }, locks, mode === "off" ? "Coach will follow the shares you set." : mode === "full" ? "Coach can adjust for the score, matchups and a hot line." : "Coach adjusts lightly for the score and fatigue.");
  }, [lineState, locks, commit]);
  const onDeploy = useCallback((group, lineId, patch) => {
    const next = {
      ...lineState,
      [group]: (lineState[group] || []).map((line) => (line.id === lineId ? { ...line, ...patch } : line)),
    };
    commit(next, locks, "Deployment updated.");
  }, [lineState, locks, commit]);

  const undo = useCallback(() => {
    if (!history.length) return;
    const previous = history[history.length - 1];
    setHistory((current) => current.slice(0, -1));
    setFuture((current) => [snapshot(lineState, locks), ...current].slice(0, HISTORY_LIMIT));
    setLineState(cloneLines(previous.lineState));
    setLocks({ ...previous.locks });
    setSelectedSlotKey("");
    setSelectedPlayerId("");
    setAnnouncement("Change undone.");
  }, [history, lineState, locks]);
  const redo = useCallback(() => {
    if (!future.length) return;
    const next = future[0];
    setFuture((current) => current.slice(1));
    setHistory((current) => [...current, snapshot(lineState, locks)].slice(-HISTORY_LIMIT));
    setLineState(cloneLines(next.lineState));
    setLocks({ ...next.locks });
    setSelectedSlotKey("");
    setSelectedPlayerId("");
    setAnnouncement("Change restored.");
  }, [future, lineState, locks]);

  const placePlayer = useCallback((playerId, target) => {
    const player = playerMap[String(playerId || "")];
    if (!player || !target) return false;
    if (!player.availability?.placeable) { setToast({ type: "error", message: player.availability?.reason || "Player unavailable." }); setAnnouncement("Invalid move."); return false; }
    if (!posFit(player, target.slot)) { setToast({ type: "error", message: `${player.name} cannot play ${target.slot}.` }); setAnnouncement("Invalid position."); return false; }
    if (locks[target.key]) { setToast({ type: "warning", message: "Unlock this slot first." }); return false; }
    if (player.fatigue != null && player.fatigue >= 85) setToast({ type: "warning", message: `${player.name} is severely fatigued (${Math.round(player.fatigue)}).` });
    const source = findAssignment(lineState, player.id);
    if (source && locks[source.key]) { setToast({ type: "warning", message: "Unlock the player slot first." }); return false; }
    if (source?.key === target.key) return false;
    const targetId = target.playerId || "";
    if (source && targetId) {
      const targetPlayer = playerMap[targetId];
      if (!targetPlayer || !posFit(targetPlayer, source.slot)) { setToast({ type: "error", message: "This swap breaks position rules." }); setAnnouncement("Invalid swap."); return false; }
    }
    let next = lineState;
    if (source) next = setSlot(next, source.group, source.lineId, source.slot, "");
    next = removePlayer(next, player.id);
    next = setSlot(next, target.group, target.lineId, target.slot, player.id);
    if (source && targetId) next = setSlot(next, source.group, source.lineId, source.slot, targetId);
    const changed = commit(next, locks, targetId ? "Players swapped." : "Player placed.");
    if (changed) {
      setSelectedUnit({ group: target.group, lineId: target.lineId });
      // Clear the slot so the next click starts a fresh move instead of moving him again.
      setSelectedSlotKey("");
      setSelectedPlayerId("");
      setInspectorOpen(true);
    }
    return changed;
  }, [playerMap, locks, lineState, commit]);

  const onPlayerSelect = useCallback((playerId) => {
    if (selectedSlot) { placePlayer(playerId, selectedSlot); return; }
    setSelectedPlayerId((current) => current === playerId ? "" : playerId);
    setInspectorOpen(true);
    setTab("player");
    setComparing(false);
  }, [selectedSlot, placePlayer]);
  const onSlotSelect = useCallback((row) => {
    if (selectedPlayerId) { placePlayer(selectedPlayerId, row); return; }
    if (selectedSlot && selectedSlot.key !== row.key && selectedSlot.playerId) {
      placePlayer(selectedSlot.playerId, row);
      return;
    }
    setSelectedUnit({ group: row.group, lineId: row.lineId });
    setSelectedSlotKey((current) => current === row.key ? "" : row.key);
    setSelectedPlayerId("");
    setInspectorOpen(true);
    setComparing(false);
  }, [selectedPlayerId, selectedSlot, placePlayer]);
  const onDragStart = useCallback((event, playerId) => {
    const player = playerMap[playerId];
    const source = findAssignment(lineState, playerId);
    if (!player?.availability?.placeable || (source && locks[source.key])) { event.preventDefault(); return; }
    event.dataTransfer.setData("application/x-nhl-player", JSON.stringify({ pid: playerId }));
    event.dataTransfer.setData("text/plain", String(playerId));
    event.dataTransfer.effectAllowed = "move";
    setSelectedPlayerId(playerId);
  }, [playerMap, lineState, locks]);
  const onDrop = useCallback((event, target) => {
    event.preventDefault();
    const raw = event.dataTransfer.getData("application/x-nhl-player");
    const fallback = event.dataTransfer.getData("text/plain");
    let playerId = fallback;
    try { playerId = raw ? JSON.parse(raw)?.pid : fallback; } catch { playerId = fallback; }
    if (playerId) placePlayer(String(playerId), target);
    setSelectedPlayerId("");
  }, [placePlayer]);
  const removeSlot = useCallback((row) => {
    if (!row || locks[row.key]) return;
    const next = setSlot(lineState, row.group, row.lineId, row.slot, "");
    if (commit(next, locks, "Player removed.")) setSelectedPlayerId("");
  }, [lineState, locks, commit]);
  const toggleLock = useCallback((row) => {
    if (!row) return;
    const nextLocks = { ...locks };
    if (nextLocks[row.key]) delete nextLocks[row.key];
    else if (row.playerId) nextLocks[row.key] = true;
    commit(lineState, nextLocks, nextLocks[row.key] ? "Slot locked." : "Slot unlocked.");
  }, [lineState, locks, commit]);
  // Pointer drag (shared with the PP / PK boards).
  useBoardPointerDrag((pid, key) => {
    const target = descriptors(lineState, showThird).find((row) => row.key === key);
    if (target && pid) placePlayer(String(pid), target);
  });
  const registerSlotRef = useCallback((key, node) => { if (node) slotRefs.current.set(key, node); else slotRefs.current.delete(key); }, []);
  const onSlotKeyDown = useCallback((event, row) => {
    if (event.key === "Enter") { event.preventDefault(); onSlotSelect(row); return; }
    if (event.key === " ") { event.preventDefault(); if (selectedPlayerId) placePlayer(selectedPlayerId, row); else onSlotSelect(row); return; }
    if (event.key === "Delete") { event.preventDefault(); removeSlot(row); return; }
    if (!event.key.startsWith("Arrow")) return;
    event.preventDefault();
    const visible = descriptors(lineState, showThird).filter((item) => mode === LINEUP_MODES.ALL || item.group === mode);
    const index = visible.findIndex((item) => item.key === row.key);
    const perRow = row.group === "forwards" ? 3 : row.group === "defense" ? 2 : showThird ? 3 : 2;
    let nextIndex = index;
    if (event.key === "ArrowLeft") nextIndex -= 1;
    if (event.key === "ArrowRight") nextIndex += 1;
    if (event.key === "ArrowUp") nextIndex -= perRow;
    if (event.key === "ArrowDown") nextIndex += perRow;
    if (visible[nextIndex]) slotRefs.current.get(visible[nextIndex].key)?.focus();
  }, [onSlotSelect, selectedPlayerId, placePlayer, removeSlot, mode, lineState, showThird]);

  useEffect(() => {
    const handler = (event) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(event.target?.tagName)) return;
      if (event.key === "Escape") { setSelectedPlayerId(""); setSelectedSlotKey(""); setMenuKey(""); setComparing(false); setAutoBuild((current) => ({ ...current, open: false, scope: null })); }
      if (event.key === "Delete" && selectedSlot) removeSlot(selectedSlot);
      if (["1", "2", "3", "4"].includes(event.key)) setMode({ 1: LINEUP_MODES.ALL, 2: LINEUP_MODES.FORWARDS, 3: LINEUP_MODES.DEFENSE, 4: LINEUP_MODES.GOALIES }[event.key]);
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); if (event.shiftKey) redo(); else undo(); }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [selectedSlot, removeSlot, undo, redo]);

  const openWarnings = useCallback((group, lineId) => { setSelectedUnit({ group, lineId }); setTab("warnings"); setInspectorOpen(true); setComparing(false); }, []);

  const clearUnit = useCallback(async (group, lineId) => {
    const line = lineState[group]?.find((item) => item.id === lineId);
    if (!line) return;
    const hasLocks = Object.keys(line.slots).some((slot) => locks[slotKey(group, lineId, slot)]);
    if (hasLocks && !(await gameConfirm("This unit has locked slots. Clear it anyway?", { confirmLabel: "Clear unit", danger: true }))) return;
    let next = lineState;
    const nextLocks = { ...locks };
    for (const slot of Object.keys(line.slots)) { next = setSlot(next, group, lineId, slot, ""); delete nextLocks[slotKey(group, lineId, slot)]; }
    commit(next, nextLocks, "Unit cleared.");
    setMenuKey("");
  }, [lineState, locks, commit]);
  const lockUnit = useCallback((group, lineId, locked) => {
    const line = lineState[group]?.find((item) => item.id === lineId);
    if (!line) return;
    const nextLocks = { ...locks };
    for (const [slot, id] of Object.entries(line.slots)) {
      const key = slotKey(group, lineId, slot);
      if (locked && id) nextLocks[key] = true;
      else delete nextLocks[key];
    }
    commit(lineState, nextLocks, locked ? "Unit locked." : "Unit unlocked.");
    setMenuKey("");
  }, [lineState, locks, commit]);
  const copyUnit = useCallback((group, lineId) => {
    const line = lineState[group]?.find((item) => item.id === lineId);
    if (!line) return;
    setClipboard({ group, slots: { ...line.slots } });
    setToast({ type: "success", message: "Unit copied." });
    setMenuKey("");
  }, [lineState]);
  const pasteUnit = useCallback((group, lineId) => {
    const line = lineState[group]?.find((item) => item.id === lineId);
    if (!line || !clipboard) return;
    if (JSON.stringify(Object.keys(clipboard.slots || {})) !== JSON.stringify(Object.keys(line.slots || {}))) { setToast({ type: "error", message: "Unit positions do not match." }); return; }
    let next = lineState;
    for (const [slot, playerId] of Object.entries(clipboard.slots)) {
      const key = slotKey(group, lineId, slot);
      if (locks[key]) continue;
      const player = playerMap[String(playerId || "")];
      if (!playerId || !player || !posFit(player, slot)) { next = setSlot(next, group, lineId, slot, ""); continue; }
      const source = findAssignment(next, player.id);
      if (source && locks[source.key]) continue;
      next = removePlayer(next, player.id);
      next = setSlot(next, group, lineId, slot, player.id);
    }
    commit(next, locks, "Unit pasted.");
    setMenuKey("");
  }, [lineState, clipboard, locks, playerMap, commit]);
  const resetUnit = useCallback((group, lineId) => {
    const savedLine = savedSnapshot.lineState?.[group]?.find((item) => item.id === lineId);
    const currentLine = lineState[group]?.find((item) => item.id === lineId);
    if (!savedLine || !currentLine) return;
    let next = lineState;
    const nextLocks = { ...locks };
    for (const slot of Object.keys(currentLine.slots)) {
      next = setSlot(next, group, lineId, slot, savedLine.slots?.[slot] || "");
      const key = slotKey(group, lineId, slot);
      if (savedSnapshot.locks?.[key]) nextLocks[key] = true; else delete nextLocks[key];
    }
    commit(next, nextLocks, "Unit reset.");
    setMenuKey("");
  }, [savedSnapshot, lineState, locks, commit]);
  const actions = useMemo(() => ({
    clear: clearUnit,
    autoBuild: (group, lineId) => { setAutoBuild((current) => ({ ...current, open: true, scope: { group, lineId } })); setMenuKey(""); },
    lock: (group, lineId) => lockUnit(group, lineId, true),
    unlock: (group, lineId) => lockUnit(group, lineId, false),
    copy: copyUnit,
    paste: pasteUnit,
    reset: resetUnit,
    close: () => setMenuKey(""),
  }), [clearUnit, lockUnit, copyUnit, pasteUnit, resetUnit]);

  const resetSaved = useCallback(async () => {
    if (unsaved && !(await gameConfirm("Discard your unsaved line changes?", { confirmLabel: "Discard", danger: true }))) return;
    setHistory((current) => [...current, snapshot(lineState, locks)].slice(-HISTORY_LIMIT));
    setFuture([]);
    setLineState(cloneLines(savedSnapshot.lineState));
    setLocks({ ...savedSnapshot.locks });
    setSelectedSlotKey("");
    setSelectedPlayerId("");
    setToast({ type: "success", message: "Saved lineup restored." });
  }, [unsaved, lineState, locks, savedSnapshot]);
  const clearAll = useCallback(async () => {
    if (!(await gameConfirm("Clear every lineup slot?", { confirmLabel: "Clear all", danger: true }))) return;
    const { goalie_plan } = lineState;
    commit({ ...emptyLines(showThird), goalie_plan }, {}, "All lineup slots cleared.");
  }, [showThird, lineState, commit]);
  const applyAutoBuild = useCallback(() => {
    if (!autoChanges.length) return;
    commit(autoPreview, locks, "Auto build applied.");
    setAutoBuild((current) => ({ ...current, open: false, scope: null }));
  }, [autoChanges, autoPreview, locks, commit]);
  // Lineup gate: holes (empty slots or unavailable players) must be filled before leaving.
  const lineupHoles = useMemo(
    () => validation.warnings.filter((w) => w.type === "missing").length
      + validation.errors.filter((e) => e.type === "availability" || e.type === "stale").length,
    [validation],
  );
  const holeFill = useMemo(() => {
    if (!lineupHoles) return null;
    const keep = { ...locks };
    for (const row of descriptors(lineState, showThird)) {
      if (row.playerId && playerMap[row.playerId]?.availability?.placeable) keep[row.key] = true;
    }
    return autoBuildState({ current: lineState, players, locks: keep, mode: autoBuild.mode || "position", scope: null, includeThird: showThird });
  }, [lineupHoles, lineState, locks, players, playerMap, showThird, autoBuild.mode]);
  const holesFillable = useMemo(() => {
    if (!holeFill) return false;
    const after = validateLineup(holeFill, playerMap);
    return !after.incomplete && !after.errors.some((e) => e.type === "availability");
  }, [holeFill, playerMap]);
  const autoFillHoles = useCallback(() => {
    if (!holeFill) return;
    commit(holeFill, locks, "Open slots filled. Save to lock in the lineup.");
  }, [holeFill, locks, commit]);
  const saveLines = useCallback(async () => {
    if (saving || !players.length) return;
    if (!sharesValid) {
      setSaveError(true);
      setToast({ type: "error", message: shareMessage });
      return;
    }
    if (validation.errors.length) {
      setSaveError(true);
      setToast({ type: "error", message: validation.errors[0].text, details: validation.errors.length > 1 });
      return;
    }
    if (validation.incomplete && holesFillable) { setToast({ type: "error", message: "Every slot must be filled before saving.", actionLabel: "Auto-fill", onClick: autoFillHoles }); return; }
    setSaving(true);
    setSaveError(false);
    if (ahl) {
      try {
        const response = await saveAhlLines({ lines: lineState });
        const saved = response?.lines ? sanitizeLineup(response.lines, players).lineState : lineState;
        setAhlData(response || null);
        setLineState(saved);
        setSavedSnapshot(snapshot(saved, locks));
        setToast({ type: "success", message: "AHL lines saved. Ice time follows these slots." });
      } catch (e) {
        setSaveError(true);
        setToast({ type: "error", message: e?.response?.data?.detail || "Backend save failed." });
      } finally {
        setSaving(false);
      }
      return;
    }
    try {
      const { goalie_plan, ...lines } = lineState;
      const response = await saveFranchiseLines({ unit_type: "even_strength", lines, goalie_plan });
      if (response?.lines) setFranchiseState((previous) => ({ ...(previous || {}), lines: response.lines, ...(response?.lines_revision != null ? { lines_revision: response.lines_revision } : {}) }));
      writeSessionLineupCache(LINEUP_KIND, lineState, sessionId);
      props.onSaveEditLines?.(lineState);
      props.onSave?.({ type: "editLines", lines: lineState });
      setSavedSnapshot(snapshot(lineState, locks));
      setChemNonce((value) => value + 1);
      const fallout = Array.isArray(response?.storyline_events) ? response.storyline_events : [];
      if (fallout.length) {
        setToast({
          type: "success",
          message: `Line change generated ${fallout.length} reaction(s)`,
          actionLabel: "Storylines",
          onClick: () => setScreen(SCREENS.STORYLINES),
        });
      } else {
        setToast(response?.warnings?.length ? { type: "warning", message: shortText(response.warnings[0]), details: response.warnings.length > 1 } : { type: "success", message: "Lines saved." });
      }
    } catch {
      setSaveError(true);
      setToast({ type: "error", message: "Backend save failed." });
    } finally {
      setSaving(false);
    }
  }, [saving, players, validation, holesFillable, autoFillHoles, lineState, locks, sessionId, props, setFranchiseState, setScreen, ahl, sharesValid, shareMessage]);
  useEffect(() => {
    if (!setNavGuard || ahl) return undefined;
    setNavGuard(() => {
      if (!players.length) return true;
      // Never trap the GM on this screen: a second attempt to leave within a few
      // seconds always goes through (the first one just warns).
      const now = Date.now();
      if (navWarnedAt.current && now - navWarnedAt.current < 6000) { navWarnedAt.current = 0; return true; }
      if ((lineupHoles && holesFillable) || (unsaved && touched && !lineupHoles)) navWarnedAt.current = now;
      if (lineupHoles && holesFillable) {
        setToast({
          type: "error",
          message: `Lineup incomplete: ${lineupHoles} slot${lineupHoles === 1 ? "" : "s"} still open. Fill and save, or leave again to exit anyway.`,
          actionLabel: "Auto-fill",
          onClick: autoFillHoles,
        });
        return false;
      }
      if (unsaved && touched && !lineupHoles) {
        setToast({ type: "warning", message: "Unsaved lines — save, or leave again to discard.", actionLabel: "Save", onClick: () => saveLines() });
        return false;
      }
      return true;
    });
    return () => setNavGuard(null);
  }, [setNavGuard, players.length, lineupHoles, holesFillable, autoFillHoles, unsaved, touched, saveLines, ahl]);
  const replaceSelected = useCallback((playerId) => { if (selectedSlot && placePlayer(playerId, selectedSlot)) setComparing(false); }, [selectedSlot, placePlayer]);
  const hub = useLinesHub(!ahl && Boolean(franchiseState?.session_id || sessionId), `${franchiseState?.lines_revision || 0}:${franchiseState?.calendar_cursor || 0}`);
  const savedPlans = franchiseState?.lines;
  const workloads = useMemo(() => ahl || !sharesValid ? null : projectWorkloads(lineState, savedPlans, playerMap), [ahl, sharesValid, lineState, savedPlans, playerMap]);
  useEffect(() => {
    try {
      if (sessionStorage.getItem("kl.openGoalies") === "1") { sessionStorage.removeItem("kl.openGoalies"); setMode(LINEUP_MODES.GOALIES); }
    } catch { /* storage off */ }
  }, []);
  const lineIssues = useMemo(() => {
    const out = validation.errors.map((err) => ({ id: err.key, severity: "bad", text: err.text }));
    const goalieCount = ["Starter", "Backup"].filter((sl) => lineState.goalies?.[0]?.slots?.[sl]).length;
    if (goalieCount < 2) out.push({ id: "goalies", severity: "bad", text: goalieCount ? "Only one goalie dressed" : "No goalie dressed", detail: "You need a starter and a backup.", fixLabel: holesFillable ? "Dress a backup" : "", run: "fill" });
    const rows = descriptors(lineState, showThird);
    rows.filter((r) => r.playerId && playerMap[r.playerId] && !playerMap[r.playerId].availability?.placeable).slice(0, 2).forEach((r) => {
      const pl = playerMap[r.playerId];
      out.push({ id: `out-${r.key}`, severity: "bad", text: `${lastOf(pl.name)} can't play`, detail: pl.availability?.reason, fixLabel: holesFillable ? "Replace him" : "", run: "fill" });
    });
    const empty = rows.filter((r) => r.group !== "goalies" && !r.playerId).length;
    if (empty) out.push({ id: "empty", severity: "bad", text: `${empty} empty spot${empty > 1 ? "s" : ""} in the lineup`, fixLabel: holesFillable ? "Fill them" : "", run: "fill" });
    if (ahl) return out;
    for (const group of ["forwards", "defense"]) {
      if (!validShares(lineState[group].map((line, i) => shownShare(line, i, group)), group)) out.push({ id: `share-${group}`, severity: "bad", text: `Invalid ${group === "defense" ? "defence" : "forward"} ice time`, detail: shareMessage, fixLabel: "Reset ice time", run: { resetShares: group } });
    }
    (lineState.forwards || []).forEach((line, i) => {
      const role = lineRoleOf(line, i);
      const grinders = ["LW", "C", "RW"].map((sl) => playerMap[String(line.slots?.[sl] || "")]).filter((pl) => pl && /grind|check|enforc/i.test(String(roleName(pl) || pl.role || ""))).length;
      if (role.id === "scoring" && grinders >= 2) out.push({ id: `role-${line.id}`, unitId: line.id, severity: "warn", text: `Told to score with ${grinders} grinders`, fixLabel: "Make it Checking", run: { deploy: ["forwards", line.id, { zone: "defensive", usage: "checking" }] } });
      const sc = Number(chemistryByUnit[`forwards:${line.id}`]?.score);
      if (Number.isFinite(sc) && sc > 0 && sc < 50) out.push({ id: `chem-${line.id}`, unitId: line.id, severity: "warn", text: `These three don't click. Chemistry grade: ${chemGrade(sc)}.`, fixLabel: "Rebuild this line", run: { auto: ["forwards", line.id] } });
    });
    (lineState.defense || []).forEach((line, i) => {
      const sc = Number(chemistryByUnit[`defense:${line.id}`]?.score);
      if (Number.isFinite(sc) && sc > 0 && sc < 50) out.push({ id: `chemd-${line.id}`, unitId: line.id, severity: "warn", text: `These two don't click. Chemistry grade: ${chemGrade(sc)}.`, fixLabel: "Rebuild this pair", run: { auto: ["defense", line.id] } });
    });
    return out;
  }, [lineState, playerMap, showThird, holesFillable, shareMessage, chemistryByUnit, validation, ahl]);
  const runFix = useCallback((issue) => {
    const r = issue?.run;
    if (r === "fill") { autoFillHoles(); return; }
    if (r?.resetShares) {
      const group = r.resetShares;
      commit({ ...lineState, [group]: lineState[group].map((line, i) => ({ ...line, toi_share: DEFAULT_SHARES[group][i] })) }, locks, "Ice time reset.");
      return;
    }
    if (r?.deploy) { onDeploy(...r.deploy); return; }
    if (r?.auto) { actions.autoBuild(...r.auto); }
  }, [autoFillHoles, lineState, commit, locks, onDeploy, actions]);
  const selectedLocked = selectedSlot ? Boolean(locks[selectedSlot.key]) : false;
  const rosterLoading = !franchiseState && !players.length;
  const live = !unsaved && !teamChemistry.projected;

  const ahlCoachLines = async () => {
    if (saving) return;
    setSaving(true);
    try {
      const response = await saveAhlLines({ auto: true });
      setAhlData(response || null);
      if (response?.lines) {
        const built = sanitizeLineup(response.lines, (response.roster || []).map(normalizePlayer), showThird).lineState;
        setLineState(built);
        setSavedSnapshot(snapshot(built, {}));
      }
      setToast({ type: "success", message: "Coach's lines set: prospects get the big minutes, injured players sit." });
    } catch (e) {
      setToast({ type: "error", message: e?.response?.data?.detail || "Couldn't build AHL lines." });
    } finally {
      setSaving(false);
    }
  };

  return <div className={`linebuilder-root lb-dd kl${ahl ? " lb-ahl" : ""}`}>
    <EditLinesStyles />
    <main className="lb-shell kl-shell">
      <KartLinesTop
        team={team}
        ahlTabs={ahl ? [["growth", "Player growth", () => setAhlView("growth")], ["lines", "AHL lines", () => setAhlView("lines")], ["nhl", "NHL lines", () => guardedSetScreen(SCREENS.EDIT_LINES)]] : null}
        tab={ahl ? ahlView : mode === LINEUP_MODES.GOALIES ? "goalies" : "even"}
        setScreen={guardedSetScreen}
        onGoalies={() => { setStrategyTab(""); setMode(LINEUP_MODES.GOALIES); }}
        onEvenStrength={() => { setStrategyTab(""); setMode(LINEUP_MODES.ALL); }}
        onStrategy={ahl ? undefined : (id) => setStrategyTab((cur) => (cur === id ? "" : id))}
        strategyTab={strategyTab}
        title={ahl ? `AHL team${ahlData?.team_name ? ` · ${ahlData.team_name}` : ""}` : "Lines"}
        subtitle={ahl ? (unsaved ? "Unsaved line changes" : ahlGrowth ? "Decide who develops and how" : "Higher lines play more minutes") : live ? "Live" : unsaved ? "Unsaved changes" : "Projected"}
        history={{ undo, redo, canUndo: history.length > 0, canRedo: future.length > 0 }}
        actions={{
          hidden: ahlGrowth && !unsaved,
          clear: clearAll,
          reset: resetSaved,
          auto: ahl ? ahlCoachLines : () => setAutoBuild((current) => ({ ...current, open: !current.open, scope: null })),
          save: saveLines,
          saving,
          unsaved,
          saveError,
          disabled: !players.length,
          saveLabel: "Save lines",
        }}
      />
      {ahlGrowth ? (ahlData ? <AhlDevelopment data={ahlData} onSaved={(d) => d && setAhlData((prev) => ({ ...d, lines: prev?.lines || d.lines }))} onLines={() => setAhlView("lines")} /> : <div className="lb-loading"><div className="lb-skeleton" /></div>) : null}
      {players.length && !strategyTab && !ahlGrowth ? <LinesHero
        advisories={[...new Set(Object.values(warningsByUnit).flat().filter((w) => w.level === "advisory").map((w) => w.text))]}
        lineState={lineState}
        playerMap={playerMap}
        ahl={ahl}
        affiliateGame={ahlData?.next_game}
        unsaved={unsaved}
        touched={touched}
        hub={hub}
        issues={lineIssues.filter((issue) => !issue.unitId)}
        onFix={runFix}
        assignedPlayers={assignedPlayers}
      /> : null}
      {!ahl && players.length && strategyTab ? (
        <StrategyBoard
          tab={strategyTab}
          onJump={(where) => guardedSetScreen(where === "pp" ? SCREENS.POWER_PLAY : SCREENS.PENALTY_KILL)}
          franchiseState={franchiseState}
          lineState={lineState}
          playerMap={playerMap}
          chemistryByUnit={chemistryByUnit}
          chemReport={chemReport}
          onDeploy={onDeploy}
          onShareSet={onShareSet}
          onCoach={onCoach}
          shareTotals={shareTotals}
          onApplyLines={(next, msg) => commit(next, locks, msg)}
          getUnitResults={(group, players) => hub?.units?.[unitBookKey(group, players)]}
          playerStats={hub?.players}
          hubTeam={hub?.team}
        />
      ) : null}
      {ahlGrowth || (strategyTab && !ahl && players.length) ? null : <div className="lb-workspace">
        {rosterLoading
          ? <section className="lb-region lb-pool-region"><div className="lb-region-head"><h2 className="lb-region-title">Player pool</h2></div><div className="lb-loading"><div className="lb-skeleton" /></div></section>
          : <PlayerPool players={filteredPool} assignedSet={assignedSet} lockedSet={lockedSet} selectedPlayerId={selectedPlayerId} search={search} setSearch={setSearch} focusSlot={focusSlot} onPlayerSelect={onPlayerSelect} onDragStart={onDragStart} open={poolOpen} onClose={() => setPoolOpen(false)} stats={ahl ? null : (hub?.players || {})} assignedWhere={assignedWhere} />}
        <KartBoard
          ahl={ahl}
          fixedMinutes={ahlData?.toi_by_line}
          workloads={workloads}
          unitIssues={Object.fromEntries(lineIssues.filter((issue) => issue.unitId).reverse().map((issue) => [issue.unitId, issue]))}
          onFix={runFix}
          goaliePanel={ahl ? null : <GoaliePlanPanel plan={lineState.goalie_plan || {}} onChange={(plan) => commit({ ...lineState, goalie_plan: plan }, locks, "Goalie plan updated.")} starter={playerMap[String(lineState.goalies?.[0]?.slots?.Starter || "")]} backup={playerMap[String(lineState.goalies?.[0]?.slots?.Backup || "")]} starts={hub?.goalies?.starts || null} stats={hub?.players || null} />}
          mode={mode}
          setMode={setMode}
          lineState={lineState}
          playerMap={playerMap}
          chemistryByUnit={chemistryByUnit}
          warningsByUnit={warningsByUnit}
          linksByUnit={linksByUnit}
          hub={hub}
          selectedUnit={selectedUnit}
          selectedSlotKey={selectedSlotKey}
          selectedPlayer={selectedPlayerId ? playerMap[selectedPlayerId] : null}
          locks={locks}
          showThird={showThird}
          menuKey={menuKey}
          clipboard={clipboard}
          onSelectUnit={(group, lineId) => { setSelectedUnit({ group, lineId }); setSelectedSlotKey(""); setInspectorOpen(true); }}
          onSlotSelect={onSlotSelect}
          onRemove={removeSlot}
          onToggleLock={toggleLock}
          onSlotKeyDown={onSlotKeyDown}
          registerSlotRef={registerSlotRef}
          onMenuToggle={(group, lineId) => { const key = `${group}:${lineId}`; setMenuKey((current) => current === key ? "" : key); }}
          actions={actions}
          onTogglePool={() => setPoolOpen((current) => !current)}
          rosterEmpty={!players.length && !rosterLoading}
          onShare={onShareSet}
          onDeploy={onDeploy}
          onCoach={onCoach}
          shareTotals={shareTotals}
        />
        <KartDrawer
          open={inspectorOpen}
          onClose={() => { setInspectorOpen(false); setSelectedSlotKey(""); }}
          player={selectedPlayer}
          stat={selectedPlayer ? hub?.players?.[selectedPlayer.id] : null}
          line={selectedLine}
          group={selectedUnit.group}
          chemistry={selectedChemistry}
          ahl={ahl}
          workload={selectedPlayer ? workloads?.[selectedPlayer.id] : null}
          links={selectedLinks}
          warnings={selectedWarnings}
          hub={hub}
          playerMap={playerMap}
          locked={selectedLocked}
          onToggleLock={() => selectedSlot && toggleLock(selectedSlot)}
          onRemove={() => selectedSlot && removeSlot(selectedSlot)}
          onFixUnit={() => selectedLine && actions.autoBuild(selectedUnit.group, selectedLine.id)}
        />
      </div>}
      <AutoBuildPopover state={autoBuild} setState={setAutoBuild} changes={autoChanges} onApply={applyAutoBuild} />
    </main>
    <LineBuilderToast toast={toast} onDismiss={() => setToast(null)} onDetails={() => { setTab("warnings"); setInspectorOpen(true); setToast(null); }} />
    <div className="lb-live" aria-live="polite">{announcement}</div>
  </div>;
}

/* Special-teams assignments share the lineup editor's player cards and drag behavior. */
function specialTeamsProfile(player, key, fallback = 75) {
  const profile = player?.chemistry_profile || {};
  return Number(profile[key] ?? profile[String(key).replaceAll("_", "")] ?? fallback);
}

function calculatePowerPlayChemistry(players) {
  const selected = players.filter(Boolean);
  if (!selected.length) {
    return { score: 0, label: "No unit", creativity: 0, movement: 0, finishing: 0, balance: 0, tips: ["Select players to build your power play unit."] };
  }
  const avgOverall = selected.reduce((sum, p) => sum + (Number(p.overall) || 0), 0) / selected.length;
  const creativity = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "creativity"), 0) / selected.length;
  const movement = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "puck_movement"), 0) / selected.length;
  const finishing = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "offensive_instinct"), 0) / selected.length;
  const hasCenter = selected.some((p) => p.position === "C");
  const hasDefense = selected.some((p) => isDefense(p.position));
  const roleText = (p) => `${p.role || ""} ${p.play_role_label || ""} ${p.role_label || ""} ${p.archetype || ""} ${roleName(p) || ""}`.toLowerCase();
  const hasShooter = selected.some((p) => /sniper|shooter|power forward|scorer/.test(roleText(p)));
  const hasPlaymaker = selected.some((p) => /playmaker|puck mover|offensive d/.test(roleText(p)));
  const hasNetFront = selected.some((p) => /net|power forward|grinder|physical/.test(roleText(p)));
  const balance = (hasCenter ? 20 : 5) + (hasDefense ? 20 : 5) + (hasShooter ? 20 : 8) + (hasPlaymaker ? 20 : 8) + (hasNetFront ? 20 : 8);
  const handMixBonus = selected.some((p) => p.handedness === "L") && selected.some((p) => p.handedness === "R") ? 5 : 0;
  const score = clamp(avgOverall * 0.22 + creativity * 0.24 + movement * 0.22 + finishing * 0.2 + balance * 0.12 + handMixBonus);
  const label = chemistryLabel(score);
  const tips = [];
  const weakestBy = (key) => [...selected].sort((x, y) => specialTeamsProfile(x, key) - specialTeamsProfile(y, key))[0];
  if (selected.length >= 4 && !hasShooter) tips.push("Nobody here is a shooter by type. A sniper gives the unit a trigger.");
  if (selected.length >= 4 && !hasPlaymaker) tips.push("No playmaker or puck-moving D on this unit.");
  if (selected.length >= 4 && !hasNetFront) tips.push("No one built for the net front: screens and rebounds will be thin.");
  if (!hasDefense && selected.length >= 4) tips.push("Five forwards: more skill on the ice, but more shorthanded goals against.");
  if (selected.length >= 4 && movement < 70) { const w = weakestBy("puck_movement"); tips.push(`Puck movement is the weak spot (${Math.round(movement)}): ${w ? lastName(w.name) : "one player"} moves it least.`); }
  if (score >= 82) tips.push("Strong mix of movement, finishing, and role fit.");
  return { score, label, creativity: clamp(creativity), movement: clamp(movement), finishing: clamp(finishing), balance: clamp(balance), tips };
}

function calculatePenaltyKillChemistry(players) {
  const selected = players.filter(Boolean);
  if (!selected.length) {
    return { score: 0, label: "No unit", defensive: 0, discipline: 0, balance: 0, trust: 0, tips: ["Select players to build your penalty kill unit."] };
  }
  const avgOverall = selected.reduce((sum, p) => sum + (Number(p.overall) || 0), 0) / selected.length;
  const defensive = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "defensive_buy_in"), 0) / selected.length;
  const discipline = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "discipline"), 0) / selected.length;
  const workEthic = selected.reduce((sum, p) => sum + specialTeamsProfile(p, "work_ethic"), 0) / selected.length;
  const hasTwoForwards = selected.filter((p) => isForward(p.position)).length >= 2;
  const hasTwoDefense = selected.filter((p) => isDefense(p.position)).length >= 2;
  const balance = (hasTwoForwards ? 50 : 20) + (hasTwoDefense ? 50 : 20);
  const roleBonus = selected.some((p) => String(p.role).toLowerCase().includes("shutdown")) ? 5 : 0;
  const checkerBonus = selected.some((p) => {
    const role = String(p.role).toLowerCase();
    return role.includes("checker") || role.includes("grinder");
  }) ? 4 : 0;
  const score = clamp(avgOverall * 0.2 + defensive * 0.34 + discipline * 0.22 + workEthic * 0.14 + balance * 0.1 + roleBonus + checkerBonus);
  const label = chemistryLabel(score);
  const tips = [];
  const weakestPk = (key) => [...selected].sort((x, y) => specialTeamsProfile(x, key) - specialTeamsProfile(y, key))[0];
  if (selected.length >= 3 && defensive < 72) { const w = weakestPk("defensive_buy_in"); tips.push(`Defensive buy-in is the weak spot (${Math.round(defensive)}). ${w ? `${lastName(w.name)} buys in least (${Math.round(specialTeamsProfile(w, "defensive_buy_in"))}).` : ""}`); }
  if (selected.length >= 3 && discipline < 70) { const w = weakestPk("discipline"); tips.push(`Discipline drags this unit down. ${w ? `${lastName(w.name)} takes the most risks (${Math.round(specialTeamsProfile(w, "discipline"))}).` : ""}`); }
  if (!hasTwoDefense) tips.push("This PK unit should include two defencemen.");
  if (!hasTwoForwards) tips.push("This PK unit should include two forwards.");
  if (score >= 82) tips.push("Strong defensive trust — this unit can handle tough matchups.");
  return { score, label, defensive: clamp(defensive), discipline: clamp(discipline), balance: clamp(balance), trust: clamp(workEthic), tips };
}

/** Rating-group average 0..1 from the roster row (same groups the engine uses). */
function ratingGroup(player, title) {
  const groups = Array.isArray(player?.rating_groups) ? player.rating_groups : [];
  const g = groups.find((x) => String(x?.title || "").toLowerCase().startsWith(String(title).toLowerCase()));
  const rows = Array.isArray(g?.rows) ? g.rows : [];
  if (rows.length) return rows.reduce((sum, r) => sum + (Number(r.v) || 0), 0) / rows.length / 99;
  const prof = player?.chemistry_profile || {};
  const fallback = {
    offense: prof.offensive_instinct, playmaking: prof.puck_movement ?? prof.creativity, defense: prof.defensive_buy_in,
    physical: prof.work_ethic, skating: prof.puck_movement, iq: prof.creativity,
  }[String(title).toLowerCase().split(" ")[0]];
  const v = Number(fallback);
  return Number.isFinite(v) ? v / 100 : (Number(player?.overall) || 75) / 99;
}
const ppOffense = (p) => 0.5 * ratingGroup(p, "Offense") + 0.35 * ratingGroup(p, "Playmaking") + 0.15 * ratingGroup(p, "Skating");
const ppPoint = (p) => 0.5 * ratingGroup(p, "Offense") + 0.5 * ratingGroup(p, "Playmaking");
const pkForward = (p) => 0.6 * ratingGroup(p, "Defense") + 0.25 * ratingGroup(p, "Skating") + 0.15 * ratingGroup(p, "IQ");
const pkDefender = (p) => 0.7 * ratingGroup(p, "Defense") + 0.3 * ratingGroup(p, "Physical");
function dressedSkaterIds(lines) {
  const ids = new Set();
  for (const group of ["forwards", "defense"]) {
    for (const line of lines?.[group] || []) {
      for (const id of Object.values(line?.slots || {})) {
        if (id) ids.add(String(id));
      }
    }
  }
  return ids;
}

/**
 * Who is dressed tonight, resolved exactly like the Even Strength screen picks its
 * lineup: saved lines, else this session's cached lineup, else the auto-built one.
 * Without the fallbacks a save with no stored even-strength lines had an empty set,
 * which switched the dressed check off and let healthy scratches onto the PP / PK.
 */
function effectiveDressedIds(franchiseState, players, sessionId) {
  const saved = dressedSkaterIds(franchiseState?.lines?.even_strength?.lines);
  if (saved.size) return saved;
  if (!players?.length) return saved;
  try {
    const cached = readSessionLineupCache(LINEUP_KIND, sessionId);
    const fromCache = cached ? dressedSkaterIds(sanitizeLineup(cached, players, false)?.lineState) : new Set();
    if (fromCache.size) return fromCache;
  } catch {
    /* fall through to the auto-built lineup */
  }
  return dressedSkaterIds(buildBestInitialLines(players, "position", false));
}

function stripUndressedSpecialTeams(lines, dressedIds) {
  if (!dressedIds || !dressedIds.size) return lines;
  return (Array.isArray(lines) ? lines : []).map((line) => {
    const slots = { ...(line?.slots || {}) };
    for (const slot of Object.keys(slots)) {
      if (slots[slot] && !dressedIds.has(String(slots[slot]))) slots[slot] = "";
    }
    return { ...line, slots };
  });
}

const specialTeamsPool = (players, dressedIds) => (players || []).filter((p) => {
  if (p?.availability?.placeable === false || p?.scratched || p?.availability?.key === "scratched") return false;
  if (dressedIds && dressedIds.size && !dressedIds.has(String(p.id))) return false;
  return true;
});

function makeInitialPowerPlayLines(players, dressedIds) {
  // 4F-1D, like most NHL power plays: the best offensive forwards, one puck-moving D up top.
  const pool = specialTeamsPool(players, dressedIds);
  const fwd = pool.filter((p) => isForward(p.position)).sort((a, b) => ppOffense(b) - ppOffense(a));
  const dee = pool.filter((p) => isDefense(p.position)).sort((a, b) => ppPoint(b) - ppPoint(a));
  const unit = (n, four, d) => {
    const group = [...four];
    const centers = group.filter((p) => String(p.position) === "C");
    const byDish = (a, b) => ratingGroup(b, "Playmaking") - ratingGroup(a, "Playmaking");
    const center = [...(centers.length ? centers : group)].sort(byDish)[0];
    if (center) group.splice(group.indexOf(center), 1);
    group.sort((a, b) => ratingGroup(b, "Offense") - ratingGroup(a, "Offense"));
    return { id: `pp${n}`, name: `Power Play ${n}`, slots: { LW: group[0]?.id || "", C: center?.id || "", RW: group[1]?.id || "", LD: d?.id || "", RD: group[2]?.id || "" } };
  };
  return [unit(1, fwd.slice(0, 4), dee[0]), unit(2, fwd.slice(4, 8), dee[1])];
}

function makeInitialPenaltyKillLines(players, dressedIds) {
  // Killers by defensive rating, not by overall: two forwards + two D per unit.
  const pool = specialTeamsPool(players, dressedIds);
  const fwd = pool.filter((p) => isForward(p.position)).sort((a, b) => pkForward(b) - pkForward(a));
  const dee = pool.filter((p) => isDefense(p.position)).sort((a, b) => pkDefender(b) - pkDefender(a));
  return [1, 2, 3].map((n, i) => ({
    id: `pk${n}`,
    name: `Penalty Kill ${n}`,
    slots: { F1: fwd[i * 2]?.id || "", F2: fwd[i * 2 + 1]?.id || "", D1: dee[i * 2]?.id || dee[0]?.id || "", D2: dee[i * 2 + 1]?.id || dee[1]?.id || "" },
  }));
}

/* Coach plans. Fits mirror the engine's (_gm_pp_setup_fits / _gm_pk_system_fits). */
const PP_SETUPS = [
  { id: "umbrella", name: "Umbrella", tag: "Point bombs", note: "A big shot up top, two flanks and a net-front. Needs a D who can shoot and pass." },
  { id: "one_three_one", name: "1-3-1", tag: "One-timer", note: "Half-wall playmaker feeding a one-timer, a bumper in the slot. Needs 4 forwards." },
  { id: "overload", name: "Overload", tag: "Quick passing", note: "Load one side and move it fast. Needs mobile passers." },
  { id: "net_front", name: "Net-front", tag: "Screens", note: "Shoot through a big body for rebounds and deflections. Needs a physical forward." },
];
const PK_SYSTEMS = [
  { id: "box", name: "Box", tag: "Safe", note: "Four in a square, protect the slot. Works with any sound defenders." },
  { id: "diamond", name: "Diamond", tag: "Cover the point", note: "Pressure the top man. Needs mobile defencemen." },
  { id: "aggressive", name: "Aggressive", tag: "Hunt pucks", note: "Forwards chase the carrier. More shorthanded goals, needs fast forwards." },
  { id: "wedge", name: "Wedge +1", tag: "Block shots", note: "Collapse and block everything. Needs physical, brave killers." },
];
const GOALIE_PLANS = [
  { id: "auto", name: "Coach decides", note: "The coach picks from the depth chart and form." },
  { id: "workhorse", name: "Workhorse", note: "Starter plays ~65 games and only sits after long runs." },
  { id: "starter", name: "Clear No. 1", note: "Starter plays ~55–60 games; backup gets every ~5th start." },
  { id: "balanced", name: "Starter + rest", note: "Starter ~50 games; backup gets regular rest starts." },
  { id: "tandem", name: "Tandem", note: "Split the net roughly 50/50." },
  { id: "hot_hand", name: "Hot hand", note: "Whoever has the better recent save % keeps the net." },
];
function ppSetupFits(players) {
  const list = (players || []).filter(Boolean);
  if (!list.length) return null;
  const fw = list.filter((p) => isForward(p.position));
  const dd = list.filter((p) => isDefense(p.position));
  const f = fw.length ? fw : list;
  const max = (arr, fn) => Math.max(...arr.map(fn));
  const shot = max(list, (p) => ratingGroup(p, "Offense"));
  const point = max(dd.length ? dd : list, ppPoint);
  const dish = max(f, (p) => ratingGroup(p, "Playmaking"));
  const move = f.reduce((sum, p) => sum + 0.5 * ratingGroup(p, "Playmaking") + 0.5 * ratingGroup(p, "Skating"), 0) / f.length;
  const net = max(f, (p) => 0.6 * ratingGroup(p, "Physical") + 0.4 * ratingGroup(p, "Offense"));
  return {
    umbrella: 0.55 * point + 0.45 * shot + (dd.length ? 0.015 : -0.03),
    one_three_one: 0.5 * dish + 0.5 * shot + (fw.length >= 4 ? 0.02 : -0.02),
    overload: 0.6 * move + 0.4 * dish,
    net_front: 0.55 * net + 0.45 * shot,
  };
}
function pkSystemFits(players) {
  const list = (players || []).filter(Boolean);
  if (!list.length) return null;
  const fw = list.filter((p) => isForward(p.position));
  const dd = list.filter((p) => isDefense(p.position));
  const avg = (arr, fn) => (arr.length ? arr : list).reduce((sum, p) => sum + fn(p), 0) / (arr.length || list.length);
  const dfn = avg(list, (p) => ratingGroup(p, "Defense"));
  return {
    box: 0.8 * dfn + 0.2 * avg(list, (p) => ratingGroup(p, "IQ")),
    diamond: 0.5 * dfn + 0.5 * avg(dd, (p) => ratingGroup(p, "Skating")),
    aggressive: 0.4 * dfn + 0.6 * avg(fw, (p) => ratingGroup(p, "Skating")),
    wedge: 0.5 * dfn + 0.5 * avg(list, (p) => ratingGroup(p, "Physical")),
  };
}
/** Fit -> grade relative to the other options (what the engine rewards). */
function fitGrades(fits) {
  if (!fits) return {};
  const vals = Object.values(fits);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const out = {};
  for (const [k, v] of Object.entries(fits)) {
    const edge = Math.max(-12, Math.min(12, 3.5 * (v - mean) * 100));
    out[k] = { fit: Math.round(v * 100), edge: Math.round(edge * 10) / 10 };
  }
  return out;
}

const GOALIE_SPLITS = { workhorse: [65, 17], starter: [58, 24], balanced: [50, 32], tandem: [41, 41], hot_hand: [48, 34], auto: [54, 28] };
function GoaliePlanPanel({ plan, onChange, starter, backup, starts = null, stats = null }) {
  const usage = plan?.usage || "auto";
  const b2b = plan?.b2b || "auto";
  const split = GOALIE_SPLITS[usage] || GOALIE_SPLITS.auto;
  const last = (p) => (p?.name ? String(p.name).split(" ").slice(-1)[0] : "—");
  const line = (p) => {
    const st = p ? stats?.[p.id] : null;
    if (!st || !st.gp) return "no starts yet";
    const sv = st.sv_pct != null ? `.${String(Math.round(st.sv_pct * 1000)).padStart(3, "0")}` : "—";
    return `${st.gp} GP · ${st.w ?? 0} W · ${sv} SV% · ${st.gaa ?? "—"} GAA`;
  };
  return <div className="kg-plan">
    <div className="dsk-row"><DeskButton name="nets">Pick starters by date</DeskButton><OfficeButton tabs={["ebug", "shots"]}>Emergency goalie</OfficeButton></div>
    <section className="kg-policy">
      <header><strong>How the coach splits the net</strong><span>Starts out of 84. Injuries, fatigue and form still move them around.</span>
        {[starter, backup].filter(Boolean).map((p) => <span key={p.id} className="kg-now"><b>{last(p)}</b> {line(p)}{starts?.[p.id]?.gp ? ` · started ${starts[p.id].gp}` : ""}</span>)}
      </header>
      <table className="kg-table">
        <thead><tr><th>Plan</th><th>{last(starter)}</th><th>{last(backup)}</th><th className="kg-split-h">Split</th><th>What the coach does</th></tr></thead>
        <tbody>
          {GOALIE_PLANS.map((o) => {
            const [s1, s2] = GOALIE_SPLITS[o.id] || GOALIE_SPLITS.auto;
            const on = usage === o.id;
            return <tr key={o.id} className={on ? "is-on" : ""} onClick={() => onChange({ ...plan, usage: o.id })}>
              <th><button type="button" aria-pressed={on} onClick={(e) => { e.stopPropagation(); onChange({ ...plan, usage: o.id }); }}>{on ? "● " : "○ "}{o.name}</button></th>
              <td>~{s1}</td><td>~{s2}</td>
              <td className="kg-split"><i style={{ width: `${(s1 / (s1 + s2)) * 100}%` }} /></td>
              <td className="kg-note">{o.note}</td>
            </tr>;
          })}
        </tbody>
      </table>
    </section>
    <section className="kg-season">
      <header><strong>What 84 games look like</strong><span>About {split[0]} starts for {last(starter)} and {split[1]} for {last(backup)}. The order is only an example.</span></header>
      <div className="kg-pucks" role="img" aria-label={`About ${split[0]} starts for ${last(starter)} and ${split[1]} for ${last(backup)}`}>
        {Array.from({ length: 84 }, (_, i) => <i key={i} className={Math.floor(((i + 1) * split[1]) / 84) > Math.floor((i * split[1]) / 84) ? "is-backup" : ""} />)}
      </div>
      <p><i /> {last(starter)} <i className="is-backup" /> {last(backup)}</p>
    </section>
    <section className="kg-b2b">
      <strong>Back-to-backs</strong>
      <div className="st-seg">
        {[["auto", "Coach decides"], ["backup", "Backup starts"], ["starter", "Starter plays both"]].map(([id, label]) => <button type="button" key={id} className={b2b === id ? "is-on" : ""} onClick={() => onChange({ ...plan, b2b: id })}>{label}</button>)}
      </div>
      <span>{b2b === "backup" ? "The backup starts the second night." : b2b === "starter" ? "The starter plays both nights. Expect a tired second game." : "The coach looks at fatigue and the opponent each time."}</span>
    </section>
  </div>;
}

/**
 * Pointer drag-and-drop for the line boards. Native HTML5 drag never fires reliably here,
 * and the headshot <img> inside each card is natively draggable: grabbing a card by the
 * face started an image drag, the browser cancelled the pointer stream, pointerup never
 * came and the ghost stayed on screen for good (and the drop was lost). This version
 * blocks native drags inside the board, cleans up on cancel / blur / Escape / unmount,
 * and keeps one set of listeners for the life of the screen.
 */
function useBoardPointerDrag(onDropKey) {
  const cbRef = useRef(onDropKey);
  cbRef.current = onDropKey;
  useEffect(() => {
    const root = document.querySelector(".linebuilder-root");
    if (!root) return undefined;
    const THRESH = 6;
    let drag = null;
    const clearHover = () => root.querySelectorAll(".is-dragover").forEach((el) => el.classList.remove("is-dragover"));
    const clear = () => {
      if (drag?.ghost) drag.ghost.remove();
      drag = null;
      document.body.classList.remove("lb-dragging");
      document.querySelectorAll(".lb-pointer-ghost").forEach((g) => g.remove());
      clearHover();
    };
    clear();
    const onNativeDrag = (e) => { if (root.contains(e.target)) e.preventDefault(); };
    const onDown = (e) => {
      if (e.button !== 0 || e.target.closest("input,button,select,textarea,a")) return;
      const src = e.target.closest("[data-pid]");
      if (!src || !root.contains(src)) return;
      if (e.target.closest("img")) e.preventDefault();
      drag = { pid: src.getAttribute("data-pid"), x: e.clientX, y: e.clientY, active: false, ghost: null, src };
    };
    const onMove = (e) => {
      if (!drag) return;
      if (!drag.active) {
        if (Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) < THRESH) return;
        drag.active = true;
        const name = drag.src.querySelector(".fm-card-name, .lb-player-name, strong")?.textContent
          || drag.src.getAttribute("aria-label")?.split(",")[0] || "Player";
        const ovr = drag.src.querySelector(".fm-card-ovr, .lb-player-ovr")?.textContent || "";
        const g = document.createElement("div");
        g.className = "lb-pointer-ghost";
        g.innerHTML = `<b></b><span></span>`;
        g.querySelector("b").textContent = ovr;
        g.querySelector("span").textContent = name;
        document.body.appendChild(g);
        drag.ghost = g;
        document.body.classList.add("lb-dragging");
      }
      e.preventDefault();
      drag.ghost.style.left = `${e.clientX + 10}px`;
      drag.ghost.style.top = `${e.clientY + 10}px`;
      clearHover();
      const over = document.elementFromPoint(e.clientX, e.clientY)?.closest?.("[data-slot-key]");
      if (over && root.contains(over)) over.classList.add("is-dragover");
    };
    const onUp = (e) => {
      const d = drag;
      if (!d) return;
      const wasActive = d.active;
      clear();
      if (!wasActive) return;
      const over = document.elementFromPoint(e.clientX, e.clientY)?.closest?.("[data-slot-key]");
      if (over && root.contains(over) && d.pid) cbRef.current?.(String(d.pid), over.getAttribute("data-slot-key"));
      // swallow the click that follows a drag
      const stop = (ev) => { ev.stopPropagation(); ev.preventDefault(); window.removeEventListener("click", stop, true); };
      window.addEventListener("click", stop, true);
      setTimeout(() => window.removeEventListener("click", stop, true), 0);
    };
    const onKey = (e) => { if (e.key === "Escape") clear(); };
    root.addEventListener("dragstart", onNativeDrag);
    root.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove, { passive: false });
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", clear);
    window.addEventListener("blur", clear);
    window.addEventListener("keydown", onKey);
    return () => {
      clear();
      root.removeEventListener("dragstart", onNativeDrag);
      root.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", clear);
      window.removeEventListener("blur", clear);
      window.removeEventListener("keydown", onKey);
    };
  }, []);
}

function StrategyPanel({ kind, strategy, onChange, unitPlayers, team }) {
  const isPP = kind === "power_play";
  const options = isPP ? PP_SETUPS : PK_SYSTEMS;
  const key = isPP ? "setup" : "system";
  const grades = fitGrades(isPP ? ppSetupFits(unitPlayers) : pkSystemFits(unitPlayers));
  const best = Object.entries(grades).sort((a, b) => b[1].edge - a[1].edge)[0]?.[0];
  const chosen = strategy?.[key] || "";
  const shownId = chosen || (isPP ? "umbrella" : "box");
  const shownName = options.find((o) => o.id === shownId)?.name || "";
  const share = Math.round((Number(strategy?.unit1_share) || (isPP ? 0.65 : 0.6)) * 100);
  const seasonPct = isPP ? team?.pp_pct : team?.pk_pct;
  const pk2Part = Math.max(0.4, Math.min(1, Number(strategy?.unit2_share) || 0.65));
  const seg = isPP
    ? { field: "mindset", label: "How to attack", opts: [["shoot", "Shoot first", "+PP goals, more shorthanded chances against"], ["balanced", "Balanced", ""], ["possession", "Possession", "Fewer turnovers, safer"]] }
    : { field: "pressure", label: "How hard to chase", opts: [["passive", "Passive", "Protect the slot, fewer SH goals"], ["balanced", "Balanced", ""], ["aggressive", "Aggressive", "Force turnovers, more SH goals"]] };
  return <div className="st-plan">
    <div className="st-plan-head">
      <strong>{isPP ? "Power-play formation" : "Penalty-kill formation"}</strong>
      <OfficeButton className="st-office" tabs={isPP ? ["practice", "plays", "shots"] : ["practice", "plays"]}>Practice and plays</OfficeButton>
      <span>{chosen ? <>Running <b>{shownName}</b>.</> : <>Pick one. Nothing is set yet, so the rink shows <b>{shownName}</b>.</>}{seasonPct != null ? <> This season: <b>{Math.round(seasonPct * 1000) / 10}%</b>.</> : null}</span>
    </div>
    <div className="st-plan-cards">
      {options.map((o) => {
        const g = grades[o.id];
        const on = chosen === o.id;
        return <button type="button" key={o.id} className={`st-plan-card${on ? " is-on" : ""}${best === o.id ? " is-best" : ""}`} onClick={() => onChange({ ...strategy, [key]: on ? "" : o.id })}>
          <MiniRink kind={kind} option={o.id} />
          <span className="st-plan-card__top"><b>{o.name}</b>{best === o.id ? <em>Best fit</em> : null}</span>
          <p>{o.note}</p>
          {g ? <span className={`st-plan-edge ${g.edge >= 0 ? "up" : "down"}`}>{g.edge > 0 ? "Suits your players" : g.edge < 0 ? "Doesn't suit your players" : "Okay for your players"}</span> : null}
        </button>;
      })}
    </div>
    <div className="st-plan-row">
      <span className="st-plan-label">{seg.label}</span>
      <div className="st-seg">
        {seg.opts.map(([id, label, hint]) => <button type="button" key={id} title={hint} className={(strategy?.[seg.field] || "balanced") === id ? "is-on" : ""} onClick={() => onChange({ ...strategy, [seg.field]: id })}>{label}</button>)}
      </div>
    </div>
    <div className="st-icetime">
      <div className="st-icetime__head">
        <strong>Ice time on the {isPP ? "power play" : "penalty kill"}</strong>
        <span>{isPP ? "Share of each 2-minute power play." : "Share of each 2-minute kill. PK3 only plays if it has at least 3 players."}</span>
      </div>
      {(() => {
        const u1 = share;
        const u2 = isPP ? 100 - share : Math.round((100 - share) * pk2Part);
        const u3 = isPP ? 0 : 100 - share - u2;
        const units = isPP ? [["PP1", u1, "u1"], ["PP2", u2, "u2"]] : [["PK1", u1, "u1"], ["PK2", u2, "u2"], ["PK3", u3, "u3"]];
        return <ul className="st-alloc">
          {units.map(([label, pctv, cls]) => <li key={label} className={cls}>
            <b>{label}</b><i><s style={{ width: `${pctv}%` }} /></i><span>{pctv}%</span><small>~{Math.round(pctv * 1.2)}s of 2:00</small>
          </li>)}
        </ul>;
      })()}
      <label className="st-icetime__ctl">
        <span>{isPP ? "PP1" : "PK1"} gets</span>
        <input type="range" min="50" max="85" step="5" value={share} onChange={(e) => onChange({ ...strategy, unit1_share: Number(e.target.value) / 100 })} aria-label="Top unit share" />
        <b>{share}%</b>
      </label>
      {!isPP ? (
        <label className="st-icetime__ctl">
          <span>PK2 gets</span>
          <input type="range" min="40" max="100" step="5" value={Math.round(pk2Part * 100)} onChange={(e) => onChange({ ...strategy, unit2_share: Number(e.target.value) / 100 })} aria-label="PK2 share of the time PK1 is off" />
          <b>{Math.round((100 - share) * pk2Part)}%</b>
        </label>
      ) : null}
    </div>
  </div>;
}

function emptySpecialTeamsLines(kind) {
  if (kind === "penalty_kill") {
    return [1, 2, 3].map((n) => ({ id: `pk${n}`, name: `Penalty Kill ${n}`, slots: { F1: "", F2: "", D1: "", D2: "" } }));
  }
  return [1, 2].map((n) => ({ id: `pp${n}`, name: `Power Play ${n}`, slots: { LW: "", C: "", RW: "", LD: "", RD: "" } }));
}

function specialTeamsSlotAllowed(player, slot, kind) {
  if (!player) return false;
  if (kind === "penalty_kill") {
    if (String(slot).startsWith("D")) return isDefense(player.position);
    if (String(slot).startsWith("F")) return isForward(player.position);
    return false;
  }
  // Power play: any skater can take any spot, so 3F/2D, 4F/1D and 5F units all work,
  // and swapping a forward with a defenceman between units is never refused.
  return isDefense(player.position) || isForward(player.position);
}

const PP_SLOTS = ["LW", "C", "RW", "LD", "RD"];
/**
 * Rebuild one power-play unit to run `target` forwards (3, 4 or 5). Only players who are not on
 * either unit come in, best first, and the weakest at the job goes out. Defencemen end up on the
 * point spots. Returns null when there is nobody left to bring in.
 */
export function setPowerPlayForwards(lines, lineId, target, players, dressedIds) {
  const line = (lines || []).find((row) => row.id === lineId);
  if (!line) return null;
  const byId = new Map((players || []).map((p) => [String(p.id), p]));
  const used = new Set(lines.flatMap((row) => Object.values(row.slots || {})).filter(Boolean).map(String));
  const bench = specialTeamsPool(players, dressedIds).filter((p) => !used.has(String(p.id)));
  const benchF = bench.filter((p) => isForward(p.position)).sort((a, b) => ppOffense(b) - ppOffense(a));
  const benchD = bench.filter((p) => isDefense(p.position)).sort((a, b) => ppPoint(b) - ppPoint(a));
  const slots = { ...line.slots };
  const at = (slot) => byId.get(String(slots[slot] || "")) || null;
  const where = (test) => PP_SLOTS.filter((slot) => at(slot) && test(at(slot).position));
  const empty = () => PP_SLOTS.filter((slot) => !at(slot));
  while (where(isForward).length < target) {
    const incoming = benchF.shift();
    const spot = empty()[0] || where(isDefense).sort((a, b) => ppPoint(at(a)) - ppPoint(at(b)))[0];
    if (!incoming || !spot) return null;
    slots[spot] = incoming.id;
  }
  while (where(isForward).length > target || where(isDefense).length < 5 - target) {
    const incoming = benchD.shift();
    const out = empty()[0] || where(isForward).sort((a, b) => ppOffense(at(a)) - ppOffense(at(b)))[0];
    if (!incoming || !out) return null;
    // The defenceman takes a point spot; a better forward standing there moves into the hole.
    const point = ["LD", "RD"].includes(out) ? out : ["LD", "RD"].find((slot) => !at(slot) || isForward(at(slot).position)) || out;
    if (point !== out) slots[out] = slots[point] || "";
    slots[point] = incoming.id;
  }
  return lines.map((row) => row.id === lineId ? { ...row, slots } : row);
}

function findSpecialTeamsAssignment(lines, playerId) {
  const id = String(playerId || "");
  for (const line of lines || []) {
    for (const [slot, value] of Object.entries(line.slots || {})) {
      if (String(value || "") === id) return { lineId: line.id, slot, key: `${line.id}:${slot}` };
    }
  }
  return null;
}

function specialTeamsShape(kind, strategy) {
  if (kind === "power_play") {
    return {
      umbrella: [[24, 62, "Left flank"], [50, 24, "Net front"], [76, 62, "Right flank"], [50, 83, "High point"], [50, 52, "High slot"]],
      one_three_one: [[24, 53, "Left half-wall"], [50, 53, "Bumper"], [76, 53, "Right half-wall"], [50, 82, "Point"], [50, 24, "Net front"]],
      overload: [[22, 32, "Corner support"], [49, 24, "Net front"], [28, 59, "Half-wall"], [31, 84, "Strong-side point"], [71, 70, "Weak-side support"]],
      net_front: [[29, 36, "Rebound support"], [50, 23, "Screen"], [71, 44, "Back door"], [32, 77, "Left point"], [68, 78, "Right point"]],
    }[strategy?.setup || "umbrella"];
  }
  return {
    box: [[29, 70, "High left"], [71, 70, "High right"], [29, 28, "Low left"], [71, 28, "Low right"]],
    diamond: [[50, 80, "High pressure"], [74, 52, "Right seam"], [26, 52, "Left seam"], [50, 23, "Crease"]],
    aggressive: [[24, 75, "Puck pressure"], [67, 64, "Outlet pressure"], [32, 29, "Low left"], [66, 27, "Low right"]],
    wedge: [[22, 68, "Rover"], [52, 62, "High slot"], [37, 26, "Low left"], [67, 26, "Low right"]],
  }[strategy?.system || "box"] || null;
}

/** The formation drawn small: where the players stand, net at the top. */
function MiniRink({ kind, option }) {
  const shape = specialTeamsShape(kind, kind === "power_play" ? { setup: option } : { system: option }) || [];
  return <svg className="st-mini" viewBox="0 0 100 100" preserveAspectRatio="none" shapeRendering="crispEdges" aria-hidden="true">
    <rect width="100" height="100" fill="#eaf6ff" />
    <rect y="9" width="100" height="3" fill="#e2402f" /><rect x="40" y="12" width="20" height="9" fill="#7cc4ff" />
    <rect y="92" width="100" height="4" fill="#1f6bff" />
    {shape.map(([x, y, label]) => <g key={label}><rect x={x - 6} y={y - 7} width="12" height="14" fill="#15112b" /><rect x={x - 4} y={y - 5} width="8" height="10" fill={kind === "power_play" ? "#ffcf1f" : "#6df35c"} /></g>)}
  </svg>;
}

/** Everyone on the unit, his job in this formation and the two skills that job leans on. */
function UnitJobs({ kind, line, strategy, playerMap }) {
  const isPP = kind === "power_play";
  const slots = isPP ? PP_SLOTS : ["F1", "F2", "D1", "D2"];
  const shape = specialTeamsShape(kind, strategy) || [];
  const skills = isPP ? [["Shot", "Offense"], ["Pass", "Playmaking"]] : [["Defence", "Defense"], ["Skating", "Skating"]];
  return <section className="st-jobs">
    <header><strong>{line?.name} jobs</strong><span>What each player does in this formation.</span></header>
    <ul>{slots.map((slot, i) => {
      const player = playerMap[String(line?.slots?.[slot] || "")];
      const rated = Array.isArray(player?.rating_groups) && player.rating_groups.length > 0;
      return <li key={slot}>
        <span className="st-jobs__face">{player ? <PlayerHeadshot player={player} size="md" /> : null}</span>
        <span className="st-jobs__who"><b>{shape[i]?.[2] || slot}</b><small>{player ? `${player.name} · ${player.position}` : "Open spot"}</small></span>
        {player && rated ? skills.map(([label, group]) => {
          const value = Math.round(ratingGroup(player, group) * 99);
          return <span className="st-jobs__skill" key={label}><small>{label}</small><b className={overallTierClass(value)}>{value}</b></span>;
        }) : null}
      </li>;
    })}</ul>
  </section>;
}

function RinkMarkings() {
  return <div className="st-rink-markings" aria-hidden="true">
    <i className="st-rink-goal-line" /><i className="st-rink-crease" /><i className="st-rink-net" />
    <i className="st-rink-circle st-rink-circle--left" /><i className="st-rink-circle st-rink-circle--right" />
    <i className="st-rink-blue-line" />
  </div>;
}

function SpecialTeamsUnit({ kind, line, index, playerMap, chemReport, chemistry, strategy, selected, selectedSlot, selectedPlayerId, onSelectUnit, onSlotSelect, onDrop, onDragStart, onRemove }) {
  const isPP = kind === "power_play";
  const pairs = isPP ? PP_LINKS : PK_LINKS;
  const slots = isPP ? ["LW", "C", "RW", "LD", "RD"] : ["F1", "F2", "D1", "D2"];
  const shape = specialTeamsShape(kind, strategy);
  const geo = shape ? Object.fromEntries(slots.map((slot, i) => {
    const [cx, cy] = shape[i];
    // Markers are centred on the formation point (CSS translates them by -50%), so the
    // shape on the ice is the formation itself and nothing can hang off the rink edge.
    return [slot, { left: cx, top: cy, width: null, height: null, cx, cy }];
  })) : isPP ? PP_GEO : PK_GEO;
  const slotPlayers = slotPlayersFor(line, playerMap);
  const links = buildLinks(pairs, geo, slotPlayers, chemReport);
  const unitNumber = String(line.name || "").replace(/\D+/g, "") || String(index + 1);
  const selectedPlayer = playerMap[selectedPlayerId] || null;
  return <div className={`fm-unit st-rink ${isPP ? "ppf" : "pkbox"} ${selected ? "selected" : ""}`} onClick={() => onSelectUnit(line.id)}>
    <RinkMarkings />
    <LinkLayer links={links} />
    <span className="st-rink-legend" title="Lines join teammates and show their chemistry. They are not passing lanes.">Lines = chemistry · <i className="strong" />strong <i className="forming" />forming <i className="weak" />weak</span>
    <div className="fm-unit-tag">
      <span className="fm-unit-kicker">{isPP ? "PP" : "PK"}</span>
      <span className="fm-unit-num">{unitNumber}</span>
      <span className={`fm-unit-score ${scoreTone(chemistry?.score)}`}>{chemistry?.score ?? 0}</span>
      {isPP ? (() => {
        const sk = slots.map((sl) => slotPlayers[sl]).filter(Boolean);
        const f = sk.filter((pl) => isForward(pl.position)).length;
        return sk.length ? <span className="fm-unit-formation" title="Forwards · defencemen on this unit">{f}F·{sk.length - f}D</span> : null;
      })() : null}
    </div>
    {slots.map((slot, i) => {
      const descriptor = { key: `${line.id}:${slot}`, lineId: line.id, slot, playerId: String(line.slots?.[slot] || "") };
      const player = playerMap[descriptor.playerId] || null;
      descriptor.label = shape?.[i]?.[2] || slot;
      const slotLinks = links.filter((link) => link.slotA === slot || link.slotB === slot);
      const tiers = slotLinks.map((link) => link.tier);
      const worst = tiers.includes("weak") ? "weak" : tiers.includes("forming") ? "forming" : tiers.includes("strong") ? "strong" : "";
      const fresh = Boolean(player) && slotLinks.length > 0 && slotLinks.every((link) => link.fresh);
      let targetState = "";
      if (selectedPlayer) targetState = !specialTeamsSlotAllowed(selectedPlayer, slot, kind) ? "invalid" : player ? "swap" : "valid";
      return <FormationCard
        key={descriptor.key}
        descriptor={descriptor}
        geo={geo[slot]}
        player={player}
        tier={worst}
        pips={tiers}
        fresh={fresh}
        locked={false}
        selected={selectedSlot === descriptor.key}
        targetState={targetState}
        onSelect={() => onSlotSelect(line.id, slot)}
        onDrop={(event) => onDrop(event, line.id, slot)}
        onDragStart={onDragStart}
        onRemove={() => onRemove(line.id, slot)}
        onKeyDown={(event) => {
          if (event.target !== event.currentTarget) return;
          if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSlotSelect(line.id, slot); }
          if (event.key === "Delete" && player) { event.preventDefault(); onRemove(line.id, slot); }
        }}
        registerRef={null}
      />;
    })}
  </div>;
}

function SpecialTeamsLines({ kind, ...props }) {
  const isPP = kind === "power_play";
  const { franchiseState, setScreen, setFranchiseState, pendingPromiseNav, setPendingPromiseNav } = useGameUI();
  const sessionId = getFranchiseSessionId();
  const team = useMemo(() => teamIdentity(franchiseState, props), [franchiseState, props]);
  const activeScreen = isPP ? SCREENS.POWER_PLAY : SCREENS.PENALTY_KILL;
  const title = isPP ? "Power play" : "Penalty kill";
  const chemistryFn = isPP ? calculatePowerPlayChemistry : calculatePenaltyKillChemistry;
  const makeInitial = isPP ? makeInitialPowerPlayLines : makeInitialPenaltyKillLines;

  const [chemReport, setChemReport] = useState(null);
  const [search, setSearch] = useState("");
  const [toast, setToast] = useState(null);
  const [invalidMsg, setInvalidMsg] = useState("");
  const [unsaved, setUnsaved] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [selectedLineId, setSelectedLineId] = useState(isPP ? "pp1" : "pk1");
  const [selectedSlot, setSelectedSlot] = useState("");
  const [selectedSlotKey, setSelectedSlotKey] = useState("");
  const [selectedPlayerId, setSelectedPlayerId] = useState("");
  const [poolOpen, setPoolOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(() => window.innerWidth > 1150);
  const [lines, setLines] = useState(() => {
    try {
      const backend = franchiseState?.lines?.[kind]?.lines;
      if (Array.isArray(backend) && backend.length) return backend;
      const cached = readSessionLineupCache(kind, sessionId);
      if (Array.isArray(cached) && cached.length) return cached;
    } catch {
      // ignore bad cache
    }
    return emptySpecialTeamsLines(kind);
  });
  const hydratedSession = useRef("");
  const [strategy, setStrategy] = useState(() => franchiseState?.lines?.[kind]?.strategy || {});
  useEffect(() => {
    setStrategy(franchiseState?.lines?.[kind]?.strategy || {});
  }, [franchiseState?.lines?.[kind]?.strategy, kind, sessionId]);
  // Undo / redo, same as the even-strength builder.
  const [stHistory, setStHistory] = useState([]);
  const [stFuture, setStFuture] = useState([]);
  const planRef = useRef({ lines, strategy });
  planRef.current = { lines, strategy };
  const rememberLines = useCallback(() => {
    const previous = planRef.current;
    setStHistory((current) => [...current, previous].slice(-HISTORY_LIMIT));
    setStFuture([]);
  }, []);
  const changeStrategy = useCallback((next) => {
    rememberLines();
    setStrategy(next);
    setUnsaved(true);
  }, [rememberLines]);
  const undoLines = useCallback(() => {
    if (!stHistory.length) return;
    const previous = stHistory[stHistory.length - 1];
    const currentPlan = planRef.current;
    setStFuture((future) => [currentPlan, ...future].slice(0, HISTORY_LIMIT));
    setStHistory((current) => current.slice(0, -1));
    setLines(previous.lines);
    setStrategy(previous.strategy);
    setUnsaved(true);
  }, [stHistory]);
  const redoLines = useCallback(() => {
    if (!stFuture.length) return;
    const [next, ...rest] = stFuture;
    const currentPlan = planRef.current;
    setStHistory((history) => [...history, currentPlan].slice(-HISTORY_LIMIT));
    setStFuture(rest);
    setLines(next.lines);
    setStrategy(next.strategy);
    setUnsaved(true);
  }, [stFuture]);

  useEffect(() => {
    let active = true;
    getFranchiseChemistry().then((data) => { if (active) setChemReport(data || null); }).catch(() => { if (active) setChemReport(null); });
    return () => { active = false; };
  }, [franchiseState?.session_id]);

  const players = useMemo(() => liveNhlPlayers(franchiseState, props), [franchiseState, props]);
  const playerMap = useMemo(() => players.reduce((map, player) => { map[player.id] = player; return map; }, {}), [players]);
  const dressedIds = useMemo(
    () => effectiveDressedIds(franchiseState, players, sessionId),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [franchiseState?.lines?.even_strength?.lines, players, sessionId]
  );
  const stHub = useLinesHub(true, `${franchiseState?.lines_revision || 0}:${franchiseState?.calendar_cursor || 0}`);
  const playersRef = useRef(players);
  playersRef.current = players;
  const stRosterKey = useRef("");

  useEffect(() => {
    const backend = franchiseState?.lines?.[kind]?.lines;
    if (Array.isArray(backend) && backend.length) {
      const pool = playersRef.current;
      const dressed = effectiveDressedIds(franchiseState, pool, sessionId);
      const stripped = pool.length ? stripUnitSlots(backend, pool) : backend;
      setLines(stripUndressedSpecialTeams(stripped, dressed));
      setUnsaved(false);
      hydratedSession.current = `${sessionId}:${kind}`;
    }
  }, [franchiseState?.lines?.[kind]?.lines, kind, sessionId]);

  const stRosterKeyValue = players.map((player) => player.id).join("|");
  useEffect(() => {
    if (!players.length) return;
    if (stRosterKey.current && stRosterKey.current !== stRosterKeyValue) {
      setLines((current) => stripUnitSlots(current, players));
    }
    stRosterKey.current = stRosterKeyValue;
  }, [stRosterKeyValue, players]);

  useEffect(() => {
    const key = `${sessionId}:${kind}`;
    if (!players.length || hydratedSession.current === key) return;
    const backend = franchiseState?.lines?.[kind]?.lines;
    if (Array.isArray(backend) && backend.length) {
      setLines(stripUndressedSpecialTeams(stripUnitSlots(backend, players), dressedIds));
      hydratedSession.current = key;
      return;
    }
    const cached = readSessionLineupCache(kind, sessionId);
    if (Array.isArray(cached) && cached.length) setLines(stripUndressedSpecialTeams(stripUnitSlots(cached, players), dressedIds));
    else setLines(makeInitial(players, dressedIds));
    // Not on the backend yet — keep Save live until the user commits it.
    setUnsaved(true);
    hydratedSession.current = key;
  }, [players, kind, sessionId, franchiseState?.lines, makeInitial, dressedIds]);
  // Anyone scratched since the units were built comes straight off them.
  useEffect(() => {
    if (!dressedIds.size) return;
    setLines((current) => {
      const next = stripUndressedSpecialTeams(current, dressedIds);
      const changed = JSON.stringify(next) !== JSON.stringify(current);
      if (changed) setUnsaved(true);
      return changed ? next : current;
    });
  }, [dressedIds]);
  useEffect(() => {
    const nav = pendingPromiseNav;
    if (!nav?.player_id) return;
    if (hydratedSession.current !== `${sessionId}:${kind}`) return;
    const want = isPP ? "power_play" : "penalty_kill";
    if (nav.screen !== want && nav.unit !== want) return;
    const pid = String(nav.player_id);
    setSelectedPlayerId(pid);
    setPoolOpen(true);
    for (const line of lines || []) {
      const slots = line?.slots || {};
      const slot = Object.keys(slots).find((key) => String(slots[key] || "") === pid);
      if (slot) {
        setSelectedLineId(line.id);
        setSelectedSlot(slot);
        setSelectedSlotKey(`${line.id}:${slot}`);
        break;
      }
    }
    setToast({
      type: "warning",
      message: nav.label || (isPP ? "Put him on a unit he was not already on." : "Give him penalty-kill reps to keep the promise."),
    });
    setPendingPromiseNav?.(null);
  }, [pendingPromiseNav, lines, isPP, setPendingPromiseNav, sessionId, kind]);

  useEffect(() => { if (toast?.type !== "success") return undefined; const timer = window.setTimeout(() => setToast(null), 2600); return () => window.clearTimeout(timer); }, [toast]);

  const assignedSet = useMemo(() => new Set(lines.flatMap((line) => Object.values(line.slots || {})).filter(Boolean).map(String)), [lines]);
  const emptyLockedSet = useMemo(() => new Set(), []);
  const geo = isPP ? PP_GEO : PK_GEO;
  const linkPairs = isPP ? PP_LINKS : PK_LINKS;
  const linksByLine = useMemo(() => {
    const result = {};
    for (const line of lines) result[line.id] = buildLinks(linkPairs, geo, slotPlayersFor(line, playerMap), chemReport);
    return result;
  }, [lines, playerMap, chemReport, geo, linkPairs]);
  const allLinks = useMemo(() => Object.values(linksByLine).flat().filter((link) => link.score != null), [linksByLine]);
  const chemMeter = useMemo(() => allLinks.map((link) => link.tier), [allLinks]);
  const selectedLine = useMemo(() => lines.find((line) => line.id === selectedLineId) || lines[0] || null, [lines, selectedLineId]);
  const unitPlayers = useMemo(() => selectedLine ? Object.values(selectedLine.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean) : [], [selectedLine, playerMap]);
  const unitChemistry = useMemo(() => chemistryFn(unitPlayers), [chemistryFn, unitPlayers]);
  const chemistryByLine = useMemo(() => {
    const result = {};
    for (const line of lines) {
      const linePlayers = Object.values(line.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean);
      result[line.id] = chemistryFn(linePlayers);
    }
    return result;
  }, [lines, playerMap, chemistryFn]);
  const selectedPlayer = useMemo(() => {
    if (selectedPlayerId && playerMap[selectedPlayerId]) return playerMap[selectedPlayerId];
    if (selectedLine && selectedSlot) return playerMap[String(selectedLine.slots?.[selectedSlot] || "")] || null;
    return null;
  }, [selectedPlayerId, playerMap, selectedLine, selectedSlot]);
  const filteredPool = useMemo(() => {
    const query = search.trim().toLowerCase();
    // Goalies never skate on special teams units, and neither does anyone not dressed
    // tonight (healthy scratches, injured, suspended): keep them out of this pool.
    const dressedOk = (player) => !dressedIds.size || dressedIds.has(String(player.id));
    return sortPoolPlayers(players.filter((player) => !isGoalie(player.position) && player.availability?.placeable !== false && !player.scratched && player.availability?.key !== "scratched" && dressedOk(player) && (!query || `${player.name} ${player.position} ${player.role}`.toLowerCase().includes(query))), "overall", null);
  }, [players, search, dressedIds]);
  const missingCount = useMemo(() => lines.reduce((sum, line) => sum + Object.values(line.slots || {}).filter((id) => !id).length, 0), [lines]);
  const statusMetrics = useMemo(() => {
    const filled = lines.reduce((sum, line) => sum + Object.keys(line.slots || {}).length, 0);
    const freshCount = allLinks.filter((link) => link.fresh).length;
    const average = Object.values(chemistryByLine).map((entry) => entry.score).filter(Boolean);
    return [
      { label: "Units", value: `${lines.length}` },
      { label: "Skaters", value: `${assignedSet.size}/${filled}`, tone: missingCount ? "warn" : "good" },
      { label: "Team chem", value: average.length ? Math.round(average.reduce((sum, value) => sum + value, 0) / average.length) : null, title: `Average chemistry across all ${isPP ? "power play" : "penalty kill"} units` },
      { label: "New pairs", value: freshCount, tone: freshCount ? "warn" : "good", title: "Pairings with no shared history yet" },
      { label: "Warnings", value: missingCount + (invalidMsg ? 1 : 0), tone: missingCount || invalidMsg ? "warn" : "good" },
    ];
  }, [lines, assignedSet, missingCount, invalidMsg, allLinks, chemistryByLine, isPP]);

  const placePlayer = useCallback((playerId, lineId, slot) => {
    const player = playerMap[String(playerId || "")];
    if (!player || !lineId || !slot) return false;
    if (!specialTeamsSlotAllowed(player, slot, kind)) {
      setInvalidMsg(`${player.name || "Player"} is not a valid fit for ${slot}.`);
      setToast({ type: "error", message: `${player.name} cannot play ${slot}.` });
      return false;
    }
    if (player.scratched || player.availability?.key === "scratched" || (dressedIds.size && !dressedIds.has(String(player.id)))) {
      setToast({ type: "error", message: `${player.name} is a healthy scratch. Dress him before he can play the power play or the penalty kill.` });
      return false;
    }
    if (!player.availability?.placeable) {
      setToast({ type: "error", message: player.availability?.reason || "Player unavailable." });
      return false;
    }
    const from = findSpecialTeamsAssignment(lines, player.id);
    const target = lines.find((line) => line.id === lineId);
    if (!target || !Object.hasOwn(target.slots, slot) || from?.key === `${lineId}:${slot}`) return false;
    const replaced = target.slots[slot];
    if (from && replaced && !specialTeamsSlotAllowed(playerMap[replaced], from.slot, kind)) {
      setToast({ type: "error", message: "That swap would put a player in an incompatible role." });
      return false;
    }
    setInvalidMsg("");
    rememberLines();
    setLines((current) => {
      const from = findSpecialTeamsAssignment(current, player.id);
      const targetLine = current.find((line) => line.id === lineId);
      const replaced = targetLine?.slots?.[slot] || "";
      let next = current.map((line) => line.id === lineId ? { ...line, slots: { ...line.slots, [slot]: player.id } } : line);
      if (from) {
        next = next.map((line) => line.id === from.lineId ? { ...line, slots: { ...line.slots, [from.slot]: replaced && replaced !== player.id ? replaced : "" } } : line);
      }
      return next;
    });
    setUnsaved(true);
    setSaveError(false);
    setSelectedLineId(lineId);
    setSelectedSlot(slot);
    setSelectedSlotKey(`${lineId}:${slot}`);
    setSelectedPlayerId("");
    setInspectorOpen(true);
    return true;
  }, [playerMap, kind, rememberLines, dressedIds, lines]);

  const onDragStart = useCallback((event, playerId) => {
    event.dataTransfer.setData("application/x-nhl-player", JSON.stringify({ pid: playerId }));
    event.dataTransfer.setData("text/plain", String(playerId));
    event.dataTransfer.effectAllowed = "move";
    setSelectedPlayerId(playerId);
    setInvalidMsg("");
  }, []);

  const onDropSlot = useCallback((event, lineId, slot) => {
    event.preventDefault();
    const raw = event.dataTransfer.getData("application/x-nhl-player");
    const fallback = event.dataTransfer.getData("text/plain");
    let playerId = fallback;
    try { playerId = raw ? JSON.parse(raw)?.pid : fallback; } catch { playerId = fallback; }
    if (playerId) placePlayer(String(playerId), lineId, slot);
  }, [placePlayer]);

  useBoardPointerDrag((pid, key) => {
    const [lineId, slot] = String(key || "").split(":");
    if (lineId && slot) placePlayer(pid, lineId, slot);
  });

  const onPlayerSelect = useCallback((playerId) => {
    if (selectedLineId && selectedSlot) { placePlayer(playerId, selectedLineId, selectedSlot); return; }
    setSelectedPlayerId((current) => current === playerId ? "" : playerId);
    setInspectorOpen(true);
  }, [selectedLineId, selectedSlot, placePlayer]);

  const onSlotSelect = useCallback((lineId, slot) => {
    if (selectedPlayerId) { placePlayer(selectedPlayerId, lineId, slot); return; }
    setSelectedLineId(lineId);
    setSelectedSlot((current) => current === slot && selectedLineId === lineId ? "" : slot);
    setSelectedSlotKey((current) => current === `${lineId}:${slot}` ? "" : `${lineId}:${slot}`);
    setSelectedPlayerId("");
    setInspectorOpen(true);
  }, [selectedPlayerId, selectedLineId, placePlayer]);

  const clearAll = useCallback(async () => {
    if (!(await gameConfirm(`Clear all ${isPP ? "power play" : "penalty kill"} slots?`, { confirmLabel: "Clear all", danger: true }))) return;
    rememberLines();
    setLines(emptySpecialTeamsLines(kind));
    setUnsaved(true);
    setInvalidMsg("");
  }, [kind, isPP, rememberLines]);

  const removeAssignment = useCallback((lineId, slot) => {
    rememberLines();
    setLines((current) => current.map((line) => line.id === lineId ? { ...line, slots: { ...line.slots, [slot]: "" } } : line));
    setUnsaved(true);
    setSaveError(false);
  }, [rememberLines]);

  const ppForwards = unitPlayers.filter((player) => isForward(player.position)).length;
  const changePpForwards = (target) => {
    if (!selectedLine || (ppForwards === target && unitPlayers.length === 5)) return;
    const next = setPowerPlayForwards(lines, selectedLine.id, target, players, dressedIds);
    if (!next) {
      setToast({ type: "error", message: `Not enough ${target > ppForwards ? "forwards" : "defencemen"} left who aren't already on a power-play unit.` });
      return;
    }
    rememberLines();
    setLines(next);
    setUnsaved(true);
    setSaveError(false);
    setInvalidMsg("");
    setSelectedSlot("");
    setSelectedSlotKey("");
    setSelectedPlayerId("");
  };

  const resetLines = useCallback(() => {
    const fresh = makeInitial(players, dressedIds);
    rememberLines();
    setLines(fresh);
    writeSessionLineupCache(kind, fresh, sessionId);
    setUnsaved(true);
    setInvalidMsg("");
    setToast({ type: "success", message: "Units auto-built." });
  }, [makeInitial, players, dressedIds, kind, sessionId, rememberLines]);

  /** Reset = back to what the backend has saved, like the even-strength Reset. */
  const revertToSaved = useCallback(() => {
    const saved = franchiseState?.lines?.[kind]?.lines;
    if (!Array.isArray(saved) || !saved.length) {
      setToast({ type: "warning", message: `No saved ${isPP ? "power play" : "penalty kill"} units yet.` });
      return;
    }
    rememberLines();
    setLines(stripUndressedSpecialTeams(stripUnitSlots(saved, players), dressedIds));
    setStrategy(franchiseState?.lines?.[kind]?.strategy || {});
    setUnsaved(false);
    setInvalidMsg("");
  }, [franchiseState?.lines, kind, isPP, rememberLines, players, dressedIds]);

  const saveLines = useCallback(async () => {
    if (saving) return;
    const seen = new Set();
    for (const line of lines) {
      for (const [slot, id] of Object.entries(line.slots || {})) {
        if (!id) continue;
        const player = playerMap[id];
        if (seen.has(id) || !specialTeamsSlotAllowed(player, slot, kind) || !player?.availability?.placeable || (dressedIds.size && !dressedIds.has(id))) {
          setSaveError(true);
          setToast({ type: "error", message: `Review ${line.name} ${slot}. The player must be dressed, eligible and assigned once.` });
          return;
        }
        seen.add(id);
      }
    }
    setSaving(true);
    setSaveError(false);
    try {
      const res = await saveFranchiseLines({ unit_type: kind, lines, strategy });
      if (res?.lines) setFranchiseState((prev) => ({ ...(prev || {}), lines: res.lines, ...(res?.lines_revision != null ? { lines_revision: res.lines_revision } : {}) }));
      writeSessionLineupCache(kind, lines, sessionId);
      if (isPP) props.onSavePowerPlay?.(lines);
      else props.onSavePenaltyKill?.(lines);
      props.onSave?.({ type: isPP ? "powerPlay" : "penaltyKill", lines });
      setUnsaved(false);
      const fallout = Array.isArray(res?.storyline_events) ? res.storyline_events : [];
      if (fallout.length) {
        setToast({
          type: "success",
          message: `Unit change generated ${fallout.length} reaction(s)`,
          actionLabel: "Storylines",
          onClick: () => setScreen(SCREENS.STORYLINES),
        });
      } else {
        setToast({ type: "success", message: `${isPP ? "PP" : "PK"} units saved.` });
      }
    } catch {
      setSaveError(true);
      setToast({ type: "error", message: "Backend save failed." });
    } finally {
      setSaving(false);
    }
  }, [saving, kind, lines, strategy, sessionId, isPP, props, setFranchiseState, setScreen, playerMap, dressedIds]);

  const metricRows = isPP
    ? [["Creativity", unitChemistry.creativity], ["Puck movement", unitChemistry.movement], ["Finishing", unitChemistry.finishing], ["Role balance", unitChemistry.balance]]
    : [["Defensive buy-in", unitChemistry.defensive], ["Discipline", unitChemistry.discipline], ["Unit balance", unitChemistry.balance], ["Work ethic / trust", unitChemistry.trust]];

  const selectedLinks = linksByLine[selectedLine?.id] || [];
  const bondAverage = averageLinkScore(selectedLinks);
  const freshLinks = selectedLinks.filter((link) => link.fresh && link.score != null);
  const rosterLoading = !franchiseState && !players.length;
  const linkName = (slot) => lastName(playerMap[String(selectedLine?.slots?.[slot] || "")]?.name || slot);

  return <div className="linebuilder-root kl kl-st">
    <EditLinesStyles />
    <main className="lb-shell kl-shell">
      <KartLinesTop
        team={team}
        tab={isPP ? "pp" : "pk"}
        setScreen={setScreen}
        title={title}
        subtitle={unsaved ? "Unsaved changes" : "Saved"}
        history={{ undo: undoLines, redo: redoLines, canUndo: stHistory.length > 0, canRedo: stFuture.length > 0 }}
        actions={{ clear: clearAll, reset: revertToSaved, auto: resetLines, save: saveLines, saving, unsaved, saveError, disabled: !players.length, saveLabel: "Save units" }}
      />
      <div className="lb-workspace">
        {rosterLoading
          ? <section className="lb-region lb-pool-region"><div className="lb-region-head"><h2 className="lb-region-title">Player pool</h2></div><div className="lb-loading"><div className="lb-skeleton" /></div></section>
          : <PlayerPool players={filteredPool} assignedSet={assignedSet} lockedSet={emptyLockedSet} selectedPlayerId={selectedPlayerId} search={search} setSearch={setSearch} focusSlot={null} onPlayerSelect={onPlayerSelect} onDragStart={onDragStart} open={poolOpen} onClose={() => setPoolOpen(false)} stats={stHub?.players || {}} />}

        <section className="lb-region lb-board-region">
          <div className="lb-modebar">
            <span className="lb-mode active" aria-current="page">{isPP ? "PP units" : "PK units"}</span>
            <div className="lb-mobile-tools">
              <button type="button" className="lb-icon" onClick={() => setPoolOpen((v) => !v)} aria-label="Open player pool" title="Players">☰</button>
              <button type="button" className="lb-icon" onClick={() => setInspectorOpen((v) => !v)} aria-label="Open unit details" title="Details">▤</button>
            </div>
          </div>
          {!players.length && !rosterLoading ? <div className="lb-empty">Roster unavailable</div> : <div className="fm-scroll">
            <div className="st-units" role="tablist" aria-label={isPP ? "Power-play units" : "Penalty-kill units"}>
              {lines.map((line, index) => {
                const ids = Object.values(line.slots || {}).filter(Boolean);
                const names = ids.map((id) => lastName(playerMap[String(id)]?.name || "")).filter(Boolean);
                const need = Object.keys(line.slots || {}).length;
                const sc = chemistryByLine[line.id]?.score;
                const on = (selectedLine?.id || lines[0]?.id) === line.id;
                return <button type="button" role="tab" aria-selected={on} key={line.id} className={`st-unit-tab${on ? " is-on" : ""}`} onClick={() => setSelectedLineId(line.id)}>
                  <b>{isPP ? "PP" : "PK"}{index + 1}</b>
                  <span>{names.length ? names.join(" · ") : "Empty"}</span>
                  <small>{ids.length}/{need} filled{sc ? ` · ${chemGrade(sc)} chemistry` : ""}</small>
                </button>;
              })}
            </div>
            <div className="st-stage">
            <div className="st-stage__rink">
            {isPP ? <div className="st-mix" role="group" aria-label={`Forwards on ${selectedLine?.name || "this unit"}`}>
              <strong>Who's on the ice</strong>
              {[[3, "3 forwards, 2 D", "Safest at the points"], [4, "4 forwards, 1 D", "What most teams run"], [5, "5 forwards", "All skill, more shorthanded goals against"]].map(([count, label, hint]) => (
                <button type="button" key={count} title={hint} aria-pressed={ppForwards === count && unitPlayers.length === 5} className={ppForwards === count && unitPlayers.length === 5 ? "is-on" : ""} onClick={() => changePpForwards(count)}>{label}</button>
              ))}
            </div> : null}
            {lines.filter((line) => line.id === (selectedLine?.id || lines[0]?.id)).map((line) => { const index = lines.indexOf(line); return <SpecialTeamsUnit
              key={line.id}
              kind={kind}
              line={line}
              index={index}
              playerMap={playerMap}
              chemReport={chemReport}
              chemistry={chemistryByLine[line.id]}
              strategy={strategy}
              selected={selectedLineId === line.id}
              selectedSlot={selectedSlotKey}
              selectedPlayerId={selectedPlayerId}
              onSelectUnit={(lineId) => { setSelectedLineId(lineId); setInspectorOpen(true); }}
              onSlotSelect={onSlotSelect}
              onDrop={onDropSlot}
              onDragStart={onDragStart}
              onRemove={removeAssignment}
            />; })}
            <p className="st-stage__note">{isPP ? "Drag any skater onto any spot. Forwards can play the points." : "Two forwards and two defencemen per unit. Drag a player onto a spot; the spots move with the system you pick."}</p>
            </div>
            <div className="st-side">
              <StrategyPanel kind={kind} team={stHub?.team} strategy={strategy} onChange={changeStrategy} unitPlayers={Object.values(lines[0]?.slots || {}).map((id) => playerMap[String(id || "")]).filter(Boolean)} />
              <UnitJobs kind={kind} line={selectedLine} strategy={strategy} playerMap={playerMap} />
            </div>
            </div>
          </div>}
        </section>

        <section className={`lb-region lb-inspector-region ${inspectorOpen ? "open" : ""}`}>
          <div className="lb-region-head">
            <h2 className="lb-region-title">Inspector</h2>
            <span className="lb-region-note">{selectedLine?.name || title}</span>
            <button type="button" className="lb-icon lb-drawer-close" onClick={() => setInspectorOpen(false)} aria-label="Close inspector" title="Close">×</button>
          </div>
          <div className="lb-inspector" style={{ gridTemplateRows: "minmax(0,1fr)" }}>
            <div className="lb-inspector-body">
              <div>
                <div className="lb-inspector-title">{selectedLine?.name || title}</div>
                <div className="lb-inspector-sub">{isPP ? "Power play unit" : "Penalty kill unit"}</div>
              </div>
              <div className="lb-gauge">
                <span className={`lb-gauge-score ${scoreTone(unitChemistry.score)}`}>{unitChemistry.score}</span>
                <div>
                  <div className="lb-gauge-label">{shortText(unitChemistry.label, 4)}</div>
                  <div className="lb-gauge-source">Special teams score</div>
                </div>
              </div>
              <div className="lb-block">
                {metricRows.map(([label, value]) => <BarRow key={label} label={label} value={value} />)}
              </div>
              <div className="lb-block">
                <div className="lb-block-title">Links in this unit</div>
                {selectedLinks.length ? selectedLinks.map((link) => (
                  <div className="lb-linkrow" key={link.key}>
                    <span className="lb-linkrow-names">{linkName(link.slotA)} — {linkName(link.slotB)}</span>
                    <span className={`lb-linkrow-score ${link.tier}`}>{link.score == null ? "—" : link.score}</span>
                  </div>
                )) : <div className="lb-note"><span className="lb-note-text">Fill the unit to score its links.</span></div>}
                <div className="lb-kv"><span className="lb-kv-label">Avg bond</span><span className="lb-kv-value">{bondAverage == null ? "—" : bondAverage}</span></div>
              </div>
              <div className="lb-block">
                <div className="lb-block-title">Read on this unit</div>
                {freshLinks.length ? <div className="lb-note"><span className="lb-note-mark warn">!</span><span className="lb-note-text">{freshLinks.length} pairing{freshLinks.length > 1 ? "s have" : " has"} no shared history yet.</span></div> : null}
                {(unitChemistry.tips || []).map((tip, index) => (
                  <div className="lb-note" key={`tip-${index}`}><span className="lb-note-mark warn">!</span><span className="lb-note-text">{tip}</span></div>
                ))}
                {invalidMsg ? <div className="lb-note"><span className="lb-note-mark bad">×</span><span className="lb-note-text">{invalidMsg}</span></div> : null}
                {unsaved ? <div className="lb-kv"><span className="lb-kv-label">Status</span><span className="lb-kv-value warn">Unsaved changes</span></div> : null}
              </div>
              {selectedPlayer ? <div className="lb-inspector-player">
                <PlayerHeadshot player={selectedPlayer} size="lg" />
                <div>
                  <div className="lb-inspector-player-name">{selectedPlayer.name}</div>
                  <div className="lb-inspector-player-meta">{selectedPlayer.position} · {selectedPlayer.overall} OVR</div>
                  <div className="lb-inspector-player-meta">{shortRole(selectedPlayer.role) || "—"} · {selectedPlayer.handedness}</div>
                  <UnitReadout role={(stHub?.special_teams_roles?.[selectedPlayer.id] || stHub?.special_teams_roles?.[String(selectedPlayer.id).replace(/^NHL_(?=\d+$)/, "")])?.[isPP ? "pp" : "pk"]}
                    kind={isPP ? "pp" : "pk"}
                    draft={lines.findIndex(line => Object.values(line.slots || {}).some(id => String(id) === String(selectedPlayer.id))) + 1} />
                </div>
              </div> : null}
            </div>
          </div>
        </section>
      </div>
    </main>
    <LineBuilderToast toast={toast} onDismiss={() => setToast(null)} onDetails={() => setInspectorOpen(true)} />
  </div>;
}

export function PowerPlay(props) { return <SpecialTeamsLines kind="power_play" {...props} />; }
export function PenaltyKill(props) { return <SpecialTeamsLines kind="penalty_kill" {...props} />; }

/** Wraps a lines editor with a "view another team" picker (read-only scouting view). */
export function LinesScope({ level = "nhl", children }) {
  const { franchiseState } = useGameUI();
  const [viewTeamId, setViewTeamId] = useState("");
  const userTeamId = String(franchiseState?.user_team_id ?? "");
  const teams = useMemo(() => {
    const orgs = franchiseState?.roster_browser?.organizations || [];
    return orgs
      .map((o) => ({ team_id: String(o?.team_id ?? ""), name: o?.name || o?.abbr || "Team", abbr: o?.abbr || "", is_user: String(o?.team_id ?? "") === userTeamId }))
      .filter((t) => t.team_id)
      .sort((a, b) => a.name.localeCompare(b.name));
  }, [franchiseState?.roster_browser?.organizations, userTeamId]);
  if (viewTeamId && viewTeamId !== userTeamId) {
    return (
      <TeamLinesViewer
        teamId={viewTeamId}
        level={level}
        teams={teams}
        onChangeTeam={(tid) => setViewTeamId(String(tid) === userTeamId ? "" : String(tid))}
        onBack={() => setViewTeamId("")}
      />
    );
  }
  return (
    <div className="lines-scope">
      <OtherClubs.Provider value={{ teams: teams.filter((t) => !t.is_user), view: setViewTeamId }}>{children}</OtherClubs.Provider>
    </div>
  );
}

export default function EditLines(props) {
  const { screen } = useGameUI();
  if (screen === SCREENS.POWER_PLAY) return <LinesScope level="nhl"><SpecialTeamsLines kind="power_play" {...props} /></LinesScope>;
  if (screen === SCREENS.PENALTY_KILL) return <LinesScope level="nhl"><SpecialTeamsLines kind="penalty_kill" {...props} /></LinesScope>;
  return <LinesScope level="nhl"><EvenStrengthLines {...props} /></LinesScope>;
}
