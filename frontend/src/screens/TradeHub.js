import CallCard from "../components/game/CallCard";
import DeskButton from "../components/desks/Desks";
import LiveDraftBar from "../components/tradehub/LiveDraftBar";
import DealOdds from "../components/tradehub/DealOdds";
import LegacyLink from "../components/legacy/LegacyLink";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { applyTradeToRosterBrowser } from "../utils/rosterBrowser";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS, normalizeNhlAbbr, teamNameToNhlAbbr, NHL_ABBR_SET } from "../game/constants";
import {
  evaluateTradePackage,
  findTradeOffers,
  getInboundTradeOffers,
  declineInboundTradeOffer,
  getTradeAssets,
  peekTradeAssets,
  getTradeHistory,
  getTradeMarket,
  submitTradePackage,
  getDeadlineDay,
  startDeadlineDay,
  tickDeadlineDay,
  deadlineDayAction,
  getDeadlineDesk,
  proposeDeadlineDeal,
  getTradeTalk,
  tradeTalk,
  skipDeadlineDay,
} from "../services/franchiseService";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import { ensurePlayerHeadshotFields, nationalityCode } from "../utils/playerHeadshots";
import { nearestFlagApiSize } from "../utils/countryFlags";
import TradeClauseMeeting, { protectionOf, useTradeMeetings } from "./TradeClauseMeeting";
import ClauseWaiverDesk from "./ClauseWaiverDesk";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { EventMediaBar } from "../components/franchise/social/PlayerSocial";
import { bigMoment } from "../components/figure/moments";
import BackRoom from "../components/game/BackRoom";
import { TeamIdentityTag } from "../components/teamIdentity/TeamIdentity";
import PS1PlayerPortrait from "../components/portraits/PS1PlayerPortrait";
import { getTeamPortraitColors } from "../components/portraits/ps1PortraitUtils";
import { normalizeRosterBrowserPlayer } from "./RosterScreen";
import {
  AssetIntelPanel,
  GmNegotiationPanel,
  MarketIntelPanel,
  PackageList,
  TradeAnalysisBoard,
  TradeValueHero,
  useAssetIntel,
} from "../components/tradehub/TradeWarRoom";
import "../components/tradehub/TradeTalk.css";
import {
  getBaseOverall,
  getOverallDrop,
  getOverallModifierBadge,
  getOverallTooltip,
  getUniversalOverall,
} from "../utils/playerOverall";
import "./overallChange.css";

function buildIceholeBuzzMap(franchiseState) {
  const threads = franchiseState?.narrative_universe?.reddit_threads;
  if (!Array.isArray(threads)) return new Map();
  const map = new Map();
  for (const t of threads) {
    const pid = String(t?.player_id || "");
    const isRumor = String(t?.flair || "") === "Rumor" || String(t?.knowledge_type || "") === "claim";
    if (!pid || !isRumor || Number(t?.upvotes || 0) < 180) continue;
    const prev = map.get(pid);
    if (!prev || Number(t.upvotes) > Number(prev.upvotes || 0)) map.set(pid, t);
  }
  return map;
}

function buildTradeRumorGroups(franchiseState, exploredTradeIds) {
  const threads = safeArray(franchiseState?.narrative_universe?.reddit_threads);
  const explored = Array.isArray(exploredTradeIds) ? exploredTradeIds : [];
  const groups = new Map();
  threads.forEach((t) => {
    const tid = String(t?.source_trade_id || "");
    if (!tid) return;
    if (!groups.has(tid)) groups.set(tid, []);
    groups.get(tid).push(t);
  });
  return [...groups.entries()].filter(([tid]) => explored.includes(tid));
}

const SLOTS = 10;
const MAX_TRADE_TEAMS = 6;
const DRAG_MIME = "application/x-nhl-trade-asset";

const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const safeArray = (v) => (Array.isArray(v) ? v : []);
const roundOverall = (v) => Math.round(Number(v) || 0);

function formatMoneyM(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "$0.0M";
  if (Math.abs(n) >= 10) return `$${n.toFixed(1)}M`;
  return `$${n.toFixed(2)}M`;
}

function formatMoneyShort(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "$0.0M";
  if (Math.abs(n) >= 10) return `$${n.toFixed(1)}M`;
  return `$${n.toFixed(2)}M`;
}

function normalizeMoneyMillions(value) {
  const raw = Number(value);
  if (!Number.isFinite(raw) || !raw) return 0;
  if (raw > 1_000_000) return raw / 1_000_000;
  if (raw > 1_000) return raw / 1_000_000;
  return raw;
}

function resolvePlayerCapHit(row, contract = {}, extra = {}) {
  return normalizeMoneyMillions(
    contract.capHit ??
      contract.cap_hit ??
      contract.aav ??
      contract.salary ??
      extra.capHit ??
      row?.cap_hit ??
      row?.capHit ??
      row?.aav ??
      row?.salary ??
      0,
  );
}

function resolveContractType(row, contract = {}) {
  const raw = String(
    contract.contract_type ??
      contract.contractType ??
      contract.type ??
      row?.contract_type ??
      row?.contractType ??
      "",
  ).toLowerCase();
  if (raw.includes("entry")) return "entry_level";
  if (raw) return raw;
  const capHit = resolvePlayerCapHit(row, contract);
  const age = Number(row?.age) || 99;
  if (capHit > 0 && capHit <= 1.3 && age <= 23) return "entry_level";
  return capHit > 0 ? "standard" : "unsigned";
}

/** Rights-only assets: no contract (RFA rights) or a summer pending FA. */
function rightsInfo(item) {
  const rs = String(item?.rightsStatus || "");
  const isRfa = rs === "rfa_rights" || item?.isRfaRights || item?.is_rfa_rights || item?.noContract;
  const pct = item?.rightsMult != null ? Math.round((1 - Number(item.rightsMult)) * 100) : null;
  const cut = pct ? ` · value −${pct}%` : "";
  const hist = safeArray(item?.rightsHistory);
  const via = hist.length ? hist[hist.length - 1]?.from_team_id : null;
  if (isRfa) {
    return {
      kind: "rfa_rights",
      pill: "NO CONTRACT",
      term: "RFA RIGHTS",
      title: `Unsigned RFA — you'd be trading his rights, not a contract. He still has to be signed${
        item?.rfaQualified === true ? " (qualified)" : item?.rfaQualified === false ? " (not qualified yet)" : ""
      }${cut}.${hist.length ? ` Rights have moved ${hist.length}× by trade.` : ""}`,
      via,
    };
  }
  if (rs === "pending_ufa") {
    return {
      kind: "pending_ufa",
      pill: "UFA RIGHTS",
      term: "UFA JUL 1",
      title: `Pending UFA — the season is over, so this only buys his negotiating rights until July 1${cut}.`,
    };
  }
  if (rs === "pending_rfa") {
    return {
      kind: "pending_rfa",
      pill: "PENDING RFA",
      term: "RFA JUL 1",
      title: `Contract ends July 1; the new club must qualify and re-sign him${cut}.`,
    };
  }
  return null;
}

function formatPlayerCapLabel(item) {
  const ri = rightsInfo(item);
  if (ri?.kind === "rfa_rights") return "UNSIGNED";
  const capHit = Number(item?.capHit) || 0;
  if (capHit > 0) return formatMoneyShort(capHit);
  const contractType = String(item?.contractType || "").toLowerCase();
  if (contractType.includes("entry")) return "ELC";
  return "—";
}

function formatPlayerTermLabel(item) {
  const ri = rightsInfo(item);
  if (ri) return ri.term;
  const years = Number(item?.years) || 0;
  if (years > 0) return `${years}Y`;
  const contractType = String(item?.contractType || "").toLowerCase();
  if (contractType.includes("unsigned") || item?.isDraftRights) return "UNSIGNED";
  const age = Number(item?.age);
  if (age > 0 && age < 27) return "RFA";
  return "UFA";
}

const PROSPECT_MAX_AGE = 21;

const VALUE_TIER_CLASS = {
  Franchise: "tier-franchise",
  FRANCHISE: "tier-franchise",
  Elite: "tier-elite",
  ELITE: "tier-elite",
  "Top Asset": "tier-top",
  "TOP ASSET": "tier-top",
  Useful: "tier-useful",
  USEFUL: "tier-useful",
  Depth: "tier-depth",
  DEPTH: "tier-depth",
  LOW: "tier-depth",
  Replacement: "tier-depth",
  REPLACEMENT: "tier-depth",
  "Negative Value": "tier-negative",
  "NEGATIVE VALUE": "tier-negative",
  UNKNOWN: "tier-unknown",
};

const FLAG_ISO3_TO_ISO2 = {
  CAN: "CA",
  USA: "US",
  SWE: "SE",
  FIN: "FI",
  CZE: "CZ",
  SVK: "SK",
  RUS: "RU",
  GER: "DE",
  SUI: "CH",
  AUT: "AT",
  NOR: "NO",
  DEN: "DK",
  LAT: "LV",
  BLR: "BY",
  UKR: "UA",
  FRA: "FR",
};

function assetValueLabel(item) {
  const tier = String(item?.valueTier || "").trim();
  if (tier) return tier.toUpperCase();

  const raw = Number(item?.tradeValue ?? item?.value_hint);
  if (!Number.isFinite(raw)) return "UNKNOWN";
  return valueTierFromScore(raw);
}

function valueTierFromScore(score) {
  const raw = Number(score);
  if (!Number.isFinite(raw)) return "UNKNOWN";
  if (raw >= 120) return "FRANCHISE";
  if (raw >= 90) return "ELITE";
  if (raw >= 60) return "TOP ASSET";
  if (raw >= 38) return "USEFUL";
  if (raw >= 18) return "DEPTH";
  if (raw >= 0) return "REPLACEMENT";
  return "NEGATIVE VALUE";
}

function roundTradeValue(raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return null;
  return Math.round(n * 10) / 10;
}

/**
 * Relative bar fill against the peak TV currently shown in the list / package.
 * Uncapped scores: a 40 looks short next to a 140 franchise piece.
 */
function tradeValueBarPct(tv, peak = null) {
  const v = Math.max(0, Number(tv) || 0);
  const p = Math.max(Number(peak) || 0, v, 1);
  if (v <= 0) return 3;
  return clamp(Math.round((v / p) * 100), 3, 100);
}

function assetValuePct(item, peak = null) {
  const raw = Number(item?.tradeValue ?? item?.value_hint);
  if (!Number.isFinite(raw)) return 6;
  return tradeValueBarPct(raw, peak);
}

/** Mirrors SimEngine `_talent_base` — uncapped depth vs star spread. */
function talentValueAnchor(ovr) {
  const o = Number(ovr) || 0;
  if (o <= 0) return 3;
  let anchor;
  if (o < 70) anchor = 5 + Math.max(0, o - 60) * 1.0;
  else if (o < 76) anchor = 12 + (o - 70) * 2.0;
  else if (o < 81) anchor = 22 + (o - 75) * 4.0;
  else if (o < 85) anchor = 45 + (o - 80) * 6.25;
  else if (o < 88) anchor = 72 + (o - 84) * 8.0;
  else if (o < 91) anchor = 100 + (o - 87) * 10.0;
  else if (o < 94) anchor = 130 + (o - 90) * 10.0;
  else anchor = 160 + (o - 93) * 12.0;
  return Math.max(3, Math.round(anchor * 10) / 10);
}

/** Pool sort/bar — prefer backend TV; fall back to steep OVR anchor. */
function poolPlayerValueScore(item) {
  const backend = roundTradeValue(item?.tradeValue ?? item?.value_hint);
  // Backend TV can legitimately be <= 0 (albatross contracts) — never mask it with the OVR curve.
  if (backend != null && item?.tradeValueSource !== "ovr-anchor") return backend;
  if (backend != null && backend > 0) return backend;
  return talentValueAnchor(roundOverall(item?.ovr)) || 12;
}

function pickRoundValueAnchor(round) {
  const rnd = Number(round) || 7;
  // Late picks stay cheap so they cannot masquerade as NHL roster chips.
  const anchors = { 1: 72, 2: 48, 3: 32, 4: 20, 5: 12, 6: 8, 7: 5 };
  return anchors[rnd] || 5;
}

/** Pick pool bar width — prefer backend TV, else round anchor. */
function poolPickValueScore(item) {
  const backend = roundTradeValue(item?.tradeValue ?? item?.value_hint);
  if (backend != null && backend > 0) return backend;
  return pickRoundValueAnchor(item?.round);
}

function assetValueTierClass(item) {
  return VALUE_TIER_CLASS[assetValueLabel(item)] || VALUE_TIER_CLASS[item?.valueTier] || "tier-unknown";
}

function resolveFlagIso2(player) {
  const enriched = ensurePlayerHeadshotFields(player || {});
  const raw =
    enriched.nationality_code ||
    enriched.nationalityCode ||
    nationalityCode(enriched.nationality || enriched.country || "") ||
    "";
  const u = String(raw).toUpperCase();
  if (u === "UK") return "GB";
  if (/^[A-Z]{2}$/.test(u)) return u;
  return FLAG_ISO3_TO_ISO2[u] || null;
}

function tradeFlagUrl(player, size = 64) {
  const iso2 = resolveFlagIso2(player);
  if (!iso2) return null;
  return `https://flagsapi.com/${iso2}/flat/${nearestFlagApiSize(size)}.png`;
}

function sanitizeTradeExplain(lines) {
  return safeArray(lines).filter((line) => {
    const s = String(line);
    if (/\bTV\b/i.test(s)) return false;
    if (/trade\s*value/i.test(s) && /\d+/.test(s)) return false;
    if (/value\s*[:=]?\s*\d+/i.test(s)) return false;
    if (/[+\-]\s*\d+/.test(s) && /talent|age|contract|pts|value|risk/i.test(s)) return false;
    return s.trim().length > 0;
  });
}

function TradeFlagBadge({ player, size = "sm" }) {
  const [failed, setFailed] = useState(false);
  const enriched = ensurePlayerHeadshotFields(player || {});
  const imgSize = size === "lg" ? 80 : size === "md" ? 72 : 64;
  const url = tradeFlagUrl(enriched, imgSize);
  const label = resolveFlagIso2(enriched) || "";
  const sizeClass = size === "lg" ? "is-lg" : size === "md" ? "is-md" : "";

  if (url && !failed) {
    return (
      <img
        className={`trade-flag-badge ${sizeClass}`.trim()}
        src={url}
        alt={label}
        loading="lazy"
        onError={() => setFailed(true)}
      />
    );
  }

  if (label) {
    return <span className={`trade-flag-fallback ${sizeClass}`.trim()}>{label}</span>;
  }

  return null;
}


const TRADE_VALUE_FORMULA_VERSION = 12;

function resolveBackendTradeValue(row, tradeAssets, teamId) {
  const pid = String(row?.player_id || row?.id || "");
  const formulaOk = Number(tradeAssets?.formula_version) >= TRADE_VALUE_FORMULA_VERSION;
  const apiTrade = tradeAssets?.teams?.[String(teamId)]?.players?.[pid];

  // Prefer live trade-assets API (recomputed) over any stale row embedding.
  if (formulaOk && apiTrade?.trade_value != null && Number.isFinite(Number(apiTrade.trade_value))) {
    return {
      tradeValue: roundTradeValue(apiTrade.trade_value),
      valueTier: apiTrade.value_tier || null,
      breakdown: apiTrade.breakdown || {},
      explain: safeArray(apiTrade.explain),
      riskFlags: safeArray(apiTrade.risk_flags),
      contractFlags: safeArray(apiTrade.contract_flags),
      capImpact: apiTrade.cap_impact || null,
      tradeable: apiTrade.tradeable !== false,
      tradeBlockReason: String(apiTrade.trade_block_reason || ""),
      clauseLabel: String(apiTrade.clause_label || ""),
      clauseDisplay: String(apiTrade.clause_display || ""),
      clausePending: String(apiTrade.clause_pending || ""),
      clauseKicksInYear: apiTrade.clause_kicks_in_year || null,
      approvedTradeTeams: safeArray(apiTrade.approved_trade_teams || apiTrade.approved_trade_team_ids),
      canTradeToPartner: apiTrade.can_trade_to_partner,
      requiresNtcWaive: Boolean(apiTrade.requires_ntc_waive),
      ntcWaived: Boolean(apiTrade.ntc_waived),
      ntcWaiverReason: String(apiTrade.ntc_waiver_reason || ""),
      rightsStatus: String(apiTrade.rights_status || ""),
      rightsMult: apiTrade.rights_mult != null ? Number(apiTrade.rights_mult) : null,
      noContract: Boolean(apiTrade.no_contract),
      rightsHistory: safeArray(apiTrade.rights_history),
      rfaQualified: apiTrade.rfa_qualified,
      source: "backend",
    };
  }

  const fromRow = row?.trade?.trade_value ?? row?.trade_value;
  if (formulaOk && fromRow != null && Number.isFinite(Number(fromRow))) {
    return {
      tradeValue: roundTradeValue(fromRow),
      valueTier: row?.trade?.value_tier || row?.value_tier || null,
      breakdown: row?.trade?.breakdown || row?.trade?.components || {},
      explain: safeArray(row?.trade?.explain),
      riskFlags: safeArray(row?.trade?.risk_flags),
      contractFlags: safeArray(row?.trade?.contract_flags),
      capImpact: row?.trade?.cap_impact || null,
      tradeable: row?.tradeable !== false,
      tradeBlockReason: String(row?.trade_block_reason || ""),
      clauseLabel: String(row?.clause_label || row?.protection || ""),
      clauseDisplay: String(row?.clause_display || row?.contract?.clause_display || ""),
      clausePending: String(row?.clause_pending || row?.contract?.clause_pending || ""),
      clauseKicksInYear: row?.clause_kicks_in_year || row?.contract?.clause_kicks_in_year || null,
      approvedTradeTeams: safeArray(row?.approved_trade_teams || row?.approved_trade_team_ids),
      canTradeToPartner: row?.can_trade_to_partner,
      requiresNtcWaive: Boolean(row?.requires_ntc_waive),
      ntcWaived: Boolean(row?.ntc_waived),
      ntcWaiverReason: String(row?.ntc_waiver_reason || ""),
      source: "backend",
    };
  }

  // Stale session cache / old formula — show live OVR curve (no new save required).
  const ovr = roundOverall(row?.overall ?? row?.ovr ?? apiTrade?.ovr);
  if (ovr > 0) {
    const anchor = talentValueAnchor(ovr);
    return {
      tradeValue: anchor,
      valueTier: valueTierFromScore(anchor),
      breakdown: {},
      explain: ["Live OVR value curve"],
      riskFlags: safeArray(apiTrade?.risk_flags || row?.trade?.risk_flags),
      contractFlags: safeArray(apiTrade?.contract_flags || row?.trade?.contract_flags),
      capImpact: apiTrade?.cap_impact || row?.trade?.cap_impact || null,
      tradeable: apiTrade?.tradeable !== false && row?.tradeable !== false,
      tradeBlockReason: String(apiTrade?.trade_block_reason || row?.trade_block_reason || ""),
      clauseLabel: String(apiTrade?.clause_label || row?.clause_label || row?.protection || ""),
      clauseDisplay: String(apiTrade?.clause_display || row?.clause_display || row?.contract?.clause_display || ""),
      clausePending: String(apiTrade?.clause_pending || row?.clause_pending || row?.contract?.clause_pending || ""),
      clauseKicksInYear: apiTrade?.clause_kicks_in_year || row?.clause_kicks_in_year || row?.contract?.clause_kicks_in_year || null,
      approvedTradeTeams: safeArray(
        apiTrade?.approved_trade_teams ||
          apiTrade?.approved_trade_team_ids ||
          row?.approved_trade_teams ||
          row?.approved_trade_team_ids,
      ),
      canTradeToPartner: apiTrade?.can_trade_to_partner ?? row?.can_trade_to_partner,
      requiresNtcWaive: Boolean(apiTrade?.requires_ntc_waive || row?.requires_ntc_waive),
      ntcWaived: Boolean(apiTrade?.ntc_waived || row?.ntc_waived),
      ntcWaiverReason: String(apiTrade?.ntc_waiver_reason || row?.ntc_waiver_reason || ""),
      source: "ovr-anchor",
    };
  }

  return {
    tradeValue: null,
    valueTier: null,
    breakdown: {},
    explain: ["Needs backend value"],
    riskFlags: [],
    contractFlags: [],
    capImpact: null,
    tradeable: true,
    tradeBlockReason: "",
    clauseLabel: "",
    clauseDisplay: "",
    clausePending: "",
    clauseKicksInYear: null,
    requiresNtcWaive: false,
    ntcWaived: false,
    ntcWaiverReason: "",
    source: "missing",
  };
}


function computeFanReaction({ userTeam, userOutgoing, evaluation, franchiseState }) {
  const baseRaw =
    franchiseState?.team?.fan_morale ??
    franchiseState?.team?.fan_satisfaction ??
    franchiseState?.fan_morale ??
    franchiseState?.fan_satisfaction ??
    null;
  let score =
    baseRaw != null
      ? Math.round(Number(baseRaw) * (Number(baseRaw) <= 1 ? 100 : 1))
      : clamp(Math.round(42 + (Number(userTeam?.playoffOdds) || 40) * 0.38), 35, 78);

  safeArray(userOutgoing)
    .filter(Boolean)
    .forEach((p) => {
      const ovr = Number(p.ovr) || 0;
      if (p.type === "pick") {
        if (Number(p.round) === 1) score -= 10;
        else if (Number(p.round) === 2) score -= 4;
        return;
      }
      if (ovr >= 88) score -= 20;
      else if (ovr >= 84) score -= 14;
      else if (ovr >= 80) score -= 8;
      else if (ovr >= 76) score -= 4;
      if (Number(p.age) <= 24 && ovr >= 78) score -= 6;
    });

  const userNet = Number(evaluation?.asset_breakdown?.user?.net) || 0;
  if (evaluation?.accepted && userNet >= -2) score += 5;
  if (userNet < -10) score -= 6;

  return clamp(Math.round(score), 8, 98);
}

/** Prefer backend fan_reaction when present; fall back to local preview math. */
function resolveFanReaction({
  userTeam,
  userOutgoing,
  evaluation,
  franchiseState,
  hasProposed = false,
  partnerTeam = null,
}) {
  const localFactors = fanReactionFactors(
    userOutgoing,
    hasProposed ? evaluation : null,
    userTeam,
    partnerTeam,
  ).slice(0, 3);
  const backend = evaluation?.fan_reaction;
  if (backend && Number.isFinite(Number(backend.fan_reaction_score))) {
    const score = Number(backend.fan_reaction_score);
    const heat = Number.isFinite(Number(backend.fan_heat))
      ? Number(backend.fan_heat)
      : clamp(100 - score, 0, 100);
    const backendFactors = safeArray(backend.fan_factors).slice(0, 3);
    return {
      score,
      heat,
      category: backend.fan_category || fanReactionCategory(score),
      heatLabel: backend.fan_heat_label || fanHeatLabelFromHeat(heat),
      factors: backendFactors.length ? backendFactors : localFactors,
      effects: backend.fan_effects || null,
      headline: backend.fan_headline || "",
      summary: backend.fan_summary || "",
      source: "backend",
    };
  }
  const score = computeFanReaction({
    userTeam,
    userOutgoing,
    evaluation: hasProposed ? evaluation : null,
    franchiseState,
  });
  const heat = clamp(100 - score, 0, 100);
  return {
    score,
    heat,
    category: fanReactionCategory(score),
    heatLabel: fanHeatLabelFromHeat(heat),
    factors: localFactors,
    effects: null,
    headline: "",
    summary: "",
    source: "local",
  };
}

function fanHeatLabelFromHeat(heat) {
  const h = Number(heat) || 0;
  if (h >= 75) return "Furious";
  if (h >= 55) return "Backlash";
  if (h >= 30) return "Uneasy";
  return "Calm";
}

function fanEffectsSummary(effects) {
  if (!effects || typeof effects !== "object") return [];
  const rows = [];
  const conf = Number(effects.fan_confidence_delta);
  const owner = Number(effects.owner_patience_delta);
  const gm = Number(effects.gm_trust_delta);
  if (conf) rows.push(`Confidence ${conf > 0 ? "+" : ""}${Math.round(conf)}`);
  if (owner) rows.push(`Owner Patience ${owner > 0 ? "+" : ""}${Math.round(owner)}`);
  if (gm) rows.push(`GM Trust ${gm > 0 ? "+" : ""}${Math.round(gm)}`);
  return rows.slice(0, 3);
}

function FanReasonChips({ factors }) {
  const chips = safeArray(factors).slice(0, 3);
  if (!chips.length) return null;
  return (
    <div className="trade-fan-reason-chips">
      {chips.map((f) => (
        <span key={f} className="trade-fan-reason-chip">{f}</span>
      ))}
    </div>
  );
}

function inferLogoAbbr(teamId, teamName) {
  // Full names first: the three-letter fallback turned "Columbus" into COL (Colorado's
  // code) and every New York / New Jersey club into "NEW".
  const exactId = String(teamId || "").trim().toUpperCase();
  if (NHL_ABBR_SET.has(exactId)) return exactId;
  const byName = teamNameToNhlAbbr(teamName);
  if (byName) return byName;
  const a = normalizeNhlAbbr(teamId);
  if (a) return a;
  const b = normalizeNhlAbbr(teamName);
  if (b) return b;
  const t = String(teamName || teamId || "?").replace(/[^A-Za-z]/g, "");
  return (t.slice(0, 3).toUpperCase() || "?").slice(0, 3);
}

function teamHueFromId(id) {
  let h = 0;
  const s = String(id || "");
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
  return Math.abs(h) % 360;
}

function normalizeSkaterPosition(raw) {
  const u = String(raw || "").trim().toUpperCase();
  if (!u) return { pos: "—", handed: "Right" };
  if (["C", "LW", "RW", "F", "LD", "RD", "D", "G"].includes(u)) {
    const handed =
      u === "RD" || u === "RW" ? "Right" : u === "LD" || u === "LW" ? "Left" : "Left";
    return { pos: u, handed };
  }
  if (u.includes("GOAL")) return { pos: "G", handed: "Left" };
  if (u.includes("LEFT") && u.includes("DEF")) return { pos: "LD", handed: "Left" };
  if (u.includes("RIGHT") && u.includes("DEF")) return { pos: "RD", handed: "Right" };
  if (u.includes("DEF")) return { pos: "D", handed: "Left" };
  if (u.includes("CENTER") || u === "CENTRE") return { pos: "C", handed: "Left" };
  if (u.includes("LEFT") && u.includes("WING")) return { pos: "LW", handed: "Left" };
  if (u.includes("RIGHT") && u.includes("WING")) return { pos: "RW", handed: "Right" };
  if (u.includes("LW")) return { pos: "LW", handed: "Left" };
  if (u.includes("RW")) return { pos: "RW", handed: "Right" };
  if (u.includes("LD")) return { pos: "LD", handed: "Left" };
  if (u.includes("RD")) return { pos: "RD", handed: "Right" };
  if (u === "D" || u.includes(" D")) return { pos: "D", handed: "Left" };
  if (u.includes("G")) return { pos: "G", handed: "Left" };
  if (u.includes("C")) return { pos: "C", handed: "Left" };
  return { pos: u, handed: "Right" };
}

function resolveOpponentOvr(row) {
  return getUniversalOverall(row) || roundOverall(Number(row?.ovr ?? row?.overall ?? 0) || 0);
}

function roleFromOverall(ovr, pos) {
  const o = Number(ovr) || 0;
  const p = String(pos || "F").toUpperCase();
  if (p === "G") {
    if (o >= 86) return "STARTER";
    if (o >= 80) return "BACKUP";
    return "DEPTH";
  }
  if (o >= 90) return "ELITE";
  if (o >= 86) return p === "D" ? "TOP PAIR" : "1ST LINE";
  if (o >= 82) return p === "D" ? "TOP 4" : "TOP 6";
  if (o >= 78) return p === "D" ? "2ND PAIR" : "MIDDLE 6";
  if (o >= 72) return "DEPTH";
  return "PROSPECT";
}

/** A pick by its real number once the draft is live, by round before that. */
function pickTitle(p, tail = "") {
  if (p?.overall_pick) return `${p.year} #${p.overall_pick} overall`;
  return `${p?.year || ""} ${roundLabel(p?.round)}${tail}`.trim();
}

function roundLabel(r) {
  const n = Number(r) || 0;
  if (n === 1) return "1ST";
  if (n === 2) return "2ND";
  if (n === 3) return "3RD";
  return `${n}TH`;
}

function scoutingLabel(level, pct) {
  const p = Number(pct) || 0;
  if (level === "fully_scouted" || p >= 90) return "FULL INTEL";
  if (level === "pro_scouted" || p >= 65) return "PRO SCOUTED";
  if (level === "basic_profile" || p >= 40) return "PARTIAL";
  if (level === "name_known" || p >= 15) return "NAME ONLY";
  return "LIMITED INTEL";
}

function displayOvr(player) {
  const ovr = getUniversalOverall(player) || roundOverall(Number(player?.ovr) || 0);
  if (!ovr) return "—";
  const pct = Number(player?.scouted_pct) || 0;
  const conf = String(player?.ovr_confidence || "");
  if (!player?.is_user_roster && (conf === "hidden" || pct < 25)) return "??";
  const badge = getOverallModifierBadge(player);
  if (badge) return `${ovr} ${badge}`;
  const drop = getOverallDrop(player);
  if (drop >= 1) return `${ovr}↓${drop}`;
  return String(ovr);
}

function clauseProtectionKind(raw) {
  const clause = String(raw || "").toUpperCase();
  if (clause.includes("NMC")) return "NMC";
  if (clause.includes("M-NTC") || clause.includes("MODIFIED")) return "M-NTC";
  if (clause.includes("NTC")) return "NTC";
  return "NONE";
}

function clauseTimingText(asset) {
  const display = String(asset?.clauseDisplay || asset?.clause_display || "").trim();
  if (display && display !== "None") return display;
  const pending = String(asset?.clausePending || asset?.clause_pending || "").trim();
  const year = Number(asset?.clauseKicksInYear || asset?.clause_kicks_in_year || 0);
  if (pending && year) {
    const yy = String(year + 1).slice(-2);
    return `${pending} starts ${year}-${yy}`;
  }
  const active = String(asset?.protection || asset?.clauseLabel || "").trim();
  if (active && active !== "None" && active !== "NONE") return active;
  return "";
}

function clauseFromRow(row, contract) {
  const clause = String(
    row?.clause_label || row?.protection || contract?.clause_label || contract?.clause || "",
  ).toUpperCase();
  if (clause.includes("NMC")) return "NMC";
  if (clause.includes("M-NTC") || clause.includes("MODIFIED")) return "M-NTC";
  if (clause.includes("NTC")) return "NTC";
  return "None";
}

function clauseBlockReason(protection, tradeMeta) {
  const label = String(tradeMeta?.clauseLabel || protection || "").toUpperCase();
  if (tradeMeta?.tradeable === false && tradeMeta?.tradeBlockReason) {
    return tradeMeta.tradeBlockReason;
  }
  if (label.includes("NMC")) return "No-movement clause";
  if (label.includes("NTC") && !label.includes("M-NTC")) return "No-trade clause";
  if (label.includes("M-NTC") || label.includes("MODIFIED")) {
    const approved = safeArray(tradeMeta?.approvedTradeTeams);
    if (tradeMeta?.canTradeToPartner === false || approved.length === 0) {
      return "Modified no-trade clause — destination not approved";
    }
    if (tradeMeta?.canTradeToPartner === false) {
      return "Modified no-trade clause — destination not approved";
    }
  }
  return "";
}

function seasonStatsFromRow(row, franchiseState) {
  const pid = String(row?.player_id || row?.id || "");
  const fromRow = row?.season_stats || row?.seasonStats || row?.stats || null;
  const fromState =
    pid && franchiseState?.player_season_stats
      ? franchiseState.player_season_stats[pid] || franchiseState.player_season_stats[String(pid)]
      : null;
  const src = fromRow || fromState || {};
  const gp = Number(src.gp ?? src.games_played);
  const g = Number(src.g ?? src.goals);
  const a = Number(src.a ?? src.assists);
  const pts = Number(src.pts ?? src.points);
  const warRaw = src.war ?? src.WATR ?? src.watr ?? src.total_impact;
  const war = warRaw != null && Number.isFinite(Number(warRaw)) ? Number(warRaw) : null;
  return {
    gp: Number.isFinite(gp) ? gp : null,
    g: Number.isFinite(g) ? g : null,
    a: Number.isFinite(a) ? a : null,
    pts: Number.isFinite(pts) ? pts : (Number.isFinite(g) && Number.isFinite(a) ? g + a : null),
    war,
  };
}

function normalizePlayerFromRow(row, teamId, franchiseState, isUserTeam = false, index = 0, tradeAssets = null, partnerTeamId = null) {
  const rowContract = row?.contract || {};
  const rowCapHit = resolvePlayerCapHit(row, rowContract);
  const norm = franchiseState ? normalizeRosterBrowserPlayer(row, franchiseState, index) : null;
  const contract = norm?.contract || rowContract;
  const capHit =
    rowCapHit > 0
      ? rowCapHit
      : resolvePlayerCapHit(row, contract, norm?.contract || {});
  const years =
    Number(
      contract.term ??
        contract.years_remaining ??
        contract.years ??
        norm?.contract?.term ??
        0,
    ) || 0;
  const contractType = resolveContractType(row, contract);
  const protection = clauseFromRow(row, contract);
  const tradeMeta = resolveBackendTradeValue(row, tradeAssets, teamId);
  const ntcWaived = Boolean(tradeMeta.ntcWaived || row?.ntc_waived || row?.ntcWaived);
  const requiresNtcWaive =
    Boolean(tradeMeta.requiresNtcWaive || row?.requires_ntc_waive) ||
    ((protection === "NTC" || protection === "M-NTC") && !ntcWaived && tradeMeta.tradeable === false);
  const clauseBlocked = Boolean(clauseBlockReason(protection, tradeMeta)) && !ntcWaived;
  const conductRestricted = Boolean(
    row?.conduct_trade_restricted ||
      row?.conductTradeRestricted ||
      tradeMeta?.conductTradeRestricted
  );
  const blockReason =
    ntcWaived
      ? ""
      : tradeMeta.tradeBlockReason ||
        clauseBlockReason(protection, tradeMeta) ||
        (protection === "NMC" ? "No-movement clause" : "") ||
        (conductRestricted ? "Restricted trade market after conduct matter" : "");
  const season = seasonStatsFromRow(row, franchiseState);

  const base = {
    tradeValue: tradeMeta.tradeValue,
    valueTier: tradeMeta.valueTier,
    tradeBreakdown: tradeMeta.breakdown,
    tradeExplain: tradeMeta.explain,
    tradeRiskFlags: tradeMeta.riskFlags,
    tradeContractFlags: tradeMeta.contractFlags,
    tradeCapImpact: tradeMeta.capImpact,
    tradeValueSource: tradeMeta.source,
    tradeable: (tradeMeta.tradeable !== false && !clauseBlocked) || ntcWaived,
    tradeBlockReason: blockReason,
    conductTradeRestricted: conductRestricted,
    clauseLabel: tradeMeta.clauseLabel || protection,
    clauseDisplay: String(
      contract.clause_display ||
        contract.clauseDisplay ||
        tradeMeta.clauseDisplay ||
        ""
    ),
    clausePending: String(contract.clause_pending || contract.clausePending || tradeMeta.clausePending || ""),
    clauseKicksInYear:
      contract.clause_kicks_in_year || contract.clauseKicksInYear || tradeMeta.clauseKicksInYear || null,
    approvedTradeTeams: tradeMeta.approvedTradeTeams,
    requiresNtcWaive,
    ntcWaived,
    ntcWaiverReason: tradeMeta.ntcWaiverReason || row?.ntc_waiver_reason || "",
    rightsStatus: tradeMeta.rightsStatus || "",
    rightsMult: tradeMeta.rightsMult ?? null,
    noContract: Boolean(tradeMeta.noContract),
    rightsHistory: tradeMeta.rightsHistory || [],
    rfaQualified: tradeMeta.rfaQualified,
    gp: season.gp,
    g: season.g,
    a: season.a,
    pts: season.pts,
    war: season.war,
  };

  if (isUserTeam && norm) {
    const { handed } = normalizeSkaterPosition(norm.position || row?.position);
    return {
      id: String(norm.id || norm.key || row?.player_id || `${teamId}-${norm.name}`),
      name: String(norm.name || row?.name || "?"),
      pos: String(norm.position || normalizeSkaterPosition(row?.position).pos),
      age: Number(norm.age ?? row?.age) || 25,
      handed:
        row?.handed ??
        row?.shoots ??
        row?.catches ??
        norm?.handed ??
        norm?.shoots ??
        norm?.catches ??
        handed,
      nationality: norm?.nationality || row?.nationality || row?.country || row?.birth_country || "",
      nationalityCode:
        norm?.nationalityCode ||
        norm?.nationality_code ||
        row?.nationalityCode ||
        row?.nationality_code ||
        row?.country_code ||
        nationalityCode(norm?.nationality || row?.nationality || row?.country || "") ||
        "",
      ovr: getUniversalOverall(norm) || roundOverall(Number(norm.ovr) || 0),
      base_ovr: getBaseOverall(norm) || getUniversalOverall(norm),
      overall_drop: getOverallDrop(norm),
      ovr_modifiers: norm?.ovr_modifiers || row?.ovr_modifiers || [],
      capHit,
      years,
      contractType,
      protection,
      archetype: String(norm.archetype || row?.archetype || "").trim(),
      role: String(norm.roleLabel || norm.role || "").trim(),
      depthTier: String(row?.depth_tier || norm.assetTag || "depth").toLowerCase(),
      scoutingTag: "FULL INTEL",
      scouted_pct: 100,
      scouting_level: "fully_scouted",
      ovr_confidence: "exact",
      headshot_url: norm.headshot_url || row?.headshot_url || row?.headshotUrl || row?.nhl_headshot_url || row?.portrait_url || null,
      nhl_headshot_url: row?.nhl_headshot_url || norm?.nhl_headshot_url || null,
      nhl_player_id: row?.nhl_player_id || norm?.nhl_player_id || null,
      portrait_source: row?.portrait_source || norm?.portrait_source || null,
      is_injured: Boolean(norm.is_injured ?? row?.is_injured),
      is_user_roster: true,
      teamId: String(teamId),
      potentialGrade: potentialGradeFromPlayer(row, roundOverall(Number(norm.ovr) || 0), Number(norm.age) || 25),
      potentialScore: numericPotential(row),
      ...base,
    };
  }

  const fullName = String(norm?.name || row?.name || "?");
  const { pos, handed } = normalizeSkaterPosition(row?.position || norm?.position);
  const age = Number(row?.age ?? norm?.age) || 25;
  const ovr =
    getUniversalOverall(norm) ||
    getUniversalOverall(row) ||
    roundOverall(resolveOpponentOvr(row));
  const scoutedPct = row?.scouted_pct != null ? Number(row.scouted_pct) : 100;
  const scoutingLevel = String(row?.scouting_level || "fully_scouted");

  return {
    id: String(row?.player_id || norm?.id || `${teamId}-${fullName}`),
    name: fullName,
    pos,
    age,
    handed:
      row?.handed ??
      row?.shoots ??
      row?.catches ??
      norm?.handed ??
      norm?.shoots ??
      norm?.catches ??
      handed,
    nationality: norm?.nationality || row?.nationality || row?.country || row?.birth_country || "",
    nationalityCode:
      norm?.nationalityCode ||
      norm?.nationality_code ||
      row?.nationalityCode ||
      row?.nationality_code ||
      row?.country_code ||
      nationalityCode(norm?.nationality || row?.nationality || row?.country || "") ||
      "",
    ovr,
    base_ovr: getBaseOverall(norm) || getBaseOverall(row) || ovr,
    overall_drop: getOverallDrop(norm) || getOverallDrop(row),
    ovr_modifiers: norm?.ovr_modifiers || row?.ovr_modifiers || [],
    capHit,
    years,
    contractType,
    protection,
    archetype: String(row?.archetype || norm?.archetype || "").trim(),
    role: roleFromOverall(ovr, pos),
    depthTier: String(row?.depth_tier || roleFromOverall(ovr, pos)).toLowerCase(),
    scoutingTag: scoutingLabel(scoutingLevel, scoutedPct),
    scouted_pct: scoutedPct,
    scouting_level: scoutingLevel,
    ovr_confidence: String(row?.ovr_confidence || "exact"),
    headshot_url: row?.headshot_url || row?.headshotUrl || row?.nhl_headshot_url || row?.portrait_url || norm?.headshot_url || null,
    nhl_headshot_url: row?.nhl_headshot_url || norm?.nhl_headshot_url || null,
    nhl_player_id: row?.nhl_player_id || norm?.nhl_player_id || null,
    portrait_source: row?.portrait_source || norm?.portrait_source || null,
    is_injured: Boolean(row?.is_injured ?? norm?.is_injured),
    is_user_roster: false,
    teamId: String(teamId),
    potentialGrade: potentialGradeFromPlayer(row, ovr, age),
    potentialScore: numericPotential(row),
    ...base,
  };
}

function normalizePickFromBackend(pick, ownerTeamId) {
  const id = String(pick?.pick_id || pick?.id || "");
  const year = Number(pick?.year ?? pick?.draftYear) || 0;
  const round = Number(pick?.round) || 0;
  const origId = String(pick?.original_team_id || ownerTeamId);
  const tradeValueRaw =
    pick?.trade_value ?? pick?.tradeValue ?? pick?.value ?? pick?.value_hint;
  const tradeValue =
    tradeValueRaw != null && Number.isFinite(Number(tradeValueRaw))
      ? Number(tradeValueRaw)
      : null;
  return {
    id,
    pick_id: id,
    year,
    round,
    original_team_id: origId,
    current_owner_team_id: String(pick?.current_owner_team_id || ownerTeamId),
    owner: String(pick?.owner || ownerTeamId),
    protection: pick?.protection || null,
    value_hint: pick?.value_hint != null ? Number(pick.value_hint) : tradeValue,
    tradeValue,
    valueTier: pick?.value_tier || pick?.valueTier || null,
    overall_pick: Number(pick?.overall_pick) || null,
    projectedSlot: pick?.projected_slot ?? pick?.projectedSlot ?? null,
    projectedRange: pick?.projected_range || pick?.projectedRange || null,
    pickValueContext: pick?.pick_value_context || pick?.value_context || pick?.pickValueContext || null,
    originalTeamAbbr: normalizeNhlAbbr(origId) || "—",
    display: pick?.display || pick?.label || `${year} ${roundLabel(round)}`,
    type: "pick",
    teamId: String(ownerTeamId),
  };
}

function getOwnedPicks(teamId, tradeAssets, rosterOrgs, franchiseState) {
  const tid = String(teamId);
  const fromApi = safeArray(tradeAssets?.teams?.[tid]?.picks);
  const org = safeArray(rosterOrgs).find((o) => String(o.team_id) === tid);
  const fromOrg = safeArray(org?.trade_picks);
  const raw = fromApi.length ? fromApi : fromOrg;
  const minYear = resolveTradeableDraftYear(franchiseState, tradeAssets);
  return raw
    .map((p) => normalizePickFromBackend(p, tid))
    .filter((p) => {
      if (p?.resolved === true) return false;
      const y = Number(p?.year ?? p?.draftYear ?? p?.draft_year);
      if (!Number.isFinite(y)) return false;
      return minYear == null || y >= minYear;
    });
}

function resolveTradeableDraftYear(franchiseState, tradeAssets) {
  const explicit =
    tradeAssets?.tradeable_draft_year ??
    tradeAssets?.tradeableDraftYear ??
    franchiseState?.tradeable_draft_year ??
    franchiseState?.tradeableDraftYear;
  if (explicit != null && Number.isFinite(Number(explicit))) return Number(explicit);
  const draftDone = Boolean(
    franchiseState?.draft_completed ?? franchiseState?.draftCompleted ?? tradeAssets?.draft_completed,
  );
  const draftYear = resolveDraftYear(franchiseState);
  return draftDone ? draftYear + 1 : draftYear;
}

function readApiCapMoney(apiCap, keys) {
  for (const key of keys) {
    if (apiCap[key] == null || apiCap[key] === "") continue;
    const n = normalizeMoneyMillions(apiCap[key]);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function getOrgCapSummaryFromBrowser(teamId, franchiseState) {
  const org = safeArray(franchiseState?.roster_browser?.organizations).find(
    (row) => String(row.team_id) === String(teamId),
  );
  const cap = org?.cap_summary || org?.capSummary || {};
  if (!cap || typeof cap !== "object") return null;
  const hit = readApiCapMoney(cap, ["total_cap_hit_m", "totalCapHitM", "total_cap_hit", "totalCapHit"]);
  const limit = readApiCapMoney(cap, ["upper_limit_m", "upperLimitM", "upper_limit", "upperLimit"]);
  const space = readApiCapMoney(cap, ["usable_cap_space_m", "usableCapSpaceM", "usable_cap_space", "usableCapSpace"]);
  if (hit == null && limit == null && space == null) return null;
  return { capHit: hit, capLimit: limit, capSpace: space };
}

function getTeamCapSummary(teamId, franchiseState, tradeAssets, rosterPlayers) {
  const tid = String(teamId);
  const userId = String(franchiseState?.team?.id || franchiseState?.user_team_id || "");
  const apiCap = tradeAssets?.teams?.[tid]?.cap || {};
  const isUser = tid === userId;
  const teamState = franchiseState?.team || {};
  const browserCap = getOrgCapSummaryFromBrowser(tid, franchiseState);

  const hasApiHit = apiCap.total_cap_hit != null || apiCap.totalCapHit != null;
  const hasApiSpace = apiCap.usable_cap_space != null || apiCap.usableCapSpace != null;

  let capHit = readApiCapMoney(apiCap, ["total_cap_hit", "totalCapHit"]);
  if (capHit == null) capHit = browserCap?.capHit ?? null;
  if (capHit == null && isUser) {
    capHit = normalizeMoneyMillions(teamState.cap_hit ?? teamState.capHit);
  }

  let capLimit = readApiCapMoney(apiCap, [
    "effective_cap_limit",
    "effectiveCapLimit",
    "upper_limit",
    "upperLimit",
  ]);
  if (capLimit == null) capLimit = browserCap?.capLimit ?? null;
  if (capLimit == null && isUser) {
    capLimit = normalizeMoneyMillions(teamState.salary_cap ?? teamState.cap_limit ?? teamState.cap_limit_m);
  }

  let capSpace = readApiCapMoney(apiCap, [
    "usable_cap_space",
    "usableCapSpace",
    "projected_cap_space",
    "projectedCapSpace",
    "real_cap_space",
    "realCapSpace",
  ]);
  if (capSpace == null) capSpace = browserCap?.capSpace ?? null;
  if (capSpace == null && isUser) {
    capSpace = normalizeMoneyMillions(
      teamState.cap_space ?? teamState.capSpace ?? teamState.cap_snapshot?.usable_cap_space_m,
    );
  }

  // Only derive missing space from engine totals — never from roster-browser sums
  // (those ignore LTIR, retained, bury, and pending July-1 exclusions).
  if (capSpace == null && !hasApiSpace && hasApiHit && capLimit != null && capHit != null) {
    const effectiveLimit =
      readApiCapMoney(apiCap, ["effective_cap_limit", "effectiveCapLimit"]) ?? capLimit;
    capSpace = effectiveLimit - capHit;
  }

  const rosterSum = safeArray(rosterPlayers).reduce((s, p) => s + (Number(p.capHit) || 0), 0);
  if (capHit == null && rosterSum > 0) capHit = rosterSum;

  return {
    capHit: capHit != null && capHit > 0 ? capHit : capHit === 0 ? 0 : null,
    capLimit: capLimit != null && capLimit > 0 ? capLimit : capLimit === 0 ? 0 : null,
    capSpace: Number.isFinite(capSpace) ? capSpace : null,
  };
}

function getTeamRecord(teamId, standings) {
  const row = safeArray(standings).find((r) => String(r.team_id) === String(teamId));
  if (!row) return "--";
  return `${Number(row.w) || 0}-${Number(row.l) || 0}-${Number(row.otl) || 0}`;
}

function getTeamDirection(teamId, tradeAssets, franchiseState, standings) {
  const tid = String(teamId);
  const dir = tradeAssets?.teams?.[tid]?.team_direction;
  if (dir) return String(dir).toUpperCase();
  const st = safeArray(standings).find((r) => String(r.team_id) === tid);
  const gp = Number(st?.gp) || 0;
  // Before ~10 games the record says nothing; don't brand the whole league sellers.
  if (gp < 10) {
    const strat0 = String(franchiseState?.team?.strategy || "");
    if (tid === String(franchiseState?.user_team_id) && strat0) return strat0.toUpperCase();
    return "LISTENING";
  }
  const ppg = (Number(st?.pts) || 0) / Math.max(1, gp);
  if (ppg < 0.88) return "SELLER";
  if (ppg > 1.12) return "BUYER";
  if (ppg > 1.03) return "CONTENDER";
  const strat = String(franchiseState?.team?.strategy || "");
  if (tid === String(franchiseState?.user_team_id) && strat) return strat.toUpperCase();
  return "LISTENING";
}

function collectStandings(franchiseState) {
  if (Array.isArray(franchiseState?.standings)) return franchiseState.standings;
  if (Array.isArray(franchiseState?.standings?.teams)) return franchiseState.standings.teams;
  if (Array.isArray(franchiseState?.league_standings)) return franchiseState.league_standings;
  return [];
}

function standingRowForTeam(teamId, franchiseState) {
  const tid = String(teamId);
  return collectStandings(franchiseState).find((r) => String(r.team_id || r.id) === tid) || null;
}

function computePointsPace(row) {
  const gp = Math.max(1, Number(row?.gp) || 0);
  const pts = Number(row?.pts) || 0;
  return pts / gp;
}

function computePointsPct(row) {
  const gp = Number(row?.gp) || 0;
  const pts = Number(row?.pts) || 0;
  if (gp <= 0) return null;
  return Math.round((pts / (gp * 2)) * 1000) / 10;
}

function computeGoalDifferential(row) {
  if (!row) return null;
  const gf = row.gf ?? row.goals_for ?? row.goalsFor;
  const ga = row.ga ?? row.goals_against ?? row.goalsAgainst;
  if (gf == null || ga == null) return null;
  const diff = Number(gf) - Number(ga);
  return Number.isFinite(diff) ? diff : null;
}

function countInjuredPlayers(players) {
  return safeArray(players).filter((p) => p.is_injured).length;
}

function roundSuffix(r) {
  const n = Number(r) || 0;
  if (n === 1) return "1st";
  if (n === 2) return "2nd";
  if (n === 3) return "3rd";
  if (n <= 0) return null;
  return `${n}th`;
}

function resolveDraftYear(franchiseState) {
  const explicit =
    franchiseState?.draft_year ??
    franchiseState?.draftYear ??
    franchiseState?.upcoming_draft_year;
  if (explicit != null && Number.isFinite(Number(explicit))) return Number(explicit);
  const seasonYear = Number(franchiseState?.season_year) || new Date().getFullYear();
  return seasonYear + 1;
}

function pickMatchesYear(pick, draftYear) {
  const raw = pick?.year ?? pick?.draft_year ?? pick?.draftYear;
  if (raw == null) return false;
  return Number(raw) === Number(draftYear);
}

function formatCurrentYearPicks(picks, draftYear) {
  const list = safeArray(picks).filter((p) => pickMatchesYear(p, draftYear));
  if (!list.length) return null;
  const rounds = [...new Set(list.map((p) => Number(p.round)).filter((r) => r > 0))].sort((a, b) => a - b);
  if (!rounds.length) return null;
  const roundStr = rounds.map((r) => roundSuffix(r)).join(", ");
  if (roundStr.length > 20) {
    return `${String(draftYear).slice(-2)}: ${rounds.join(", ")}`;
  }
  return `${draftYear}: ${roundStr}`;
}

function parseLast10WinPct(lastTen) {
  const s = String(lastTen || "").trim();
  if (!s || s === "—") return null;
  const m = s.match(/(\d+)[\s\-–]+(\d+)(?:[\s\-–]+(\d+))?/);
  if (!m) return null;
  const wins = Number(m[1]);
  const losses = Number(m[2]);
  const otl = Number(m[3]) || 0;
  if (!Number.isFinite(wins) || !Number.isFinite(losses)) return null;
  const total = wins + losses + otl;
  return total > 0 ? wins / total : null;
}

function parseStreakDelta(streak) {
  const s = String(streak || "").trim().toUpperCase();
  if (!s || s === "—") return 0;
  const m = s.match(/([WL])(\d+)/);
  if (!m) return 0;
  const n = Number(m[2]) || 0;
  return m[1] === "W" ? n : -n;
}

function normalizeMarketLabel(raw) {
  const key = String(raw || "").trim().toLowerCase();
  const map = {
    cool: { label: "Cool", tone: "good", tradeLeverageHint: "Calm" },
    stable: { label: "Stable", tone: "neutral", tradeLeverageHint: "Flexible" },
    warm: { label: "Warm", tone: "warn", tradeLeverageHint: "Pressured" },
    hot: { label: "Hot", tone: "bad", tradeLeverageHint: "Pressured" },
    panic: { label: "Panic", tone: "bad", tradeLeverageHint: "Desperate" },
  };
  return map[key] || null;
}

function deriveMarketPressure(teamIntel, standingsRow, tradeContext) {
  const tid = String(teamIntel?.id || "");
  const ta = tradeContext?.tradeAssets?.teams?.[tid] || {};
  const backendLabel = ta.market_label ?? ta.market_pressure_label;
  if (backendLabel) {
    const normalized = normalizeMarketLabel(backendLabel);
    if (normalized) return normalized;
  }

  let pressure = 50;

  const odds = Number(teamIntel?.playoffOdds);
  if (Number.isFinite(odds)) {
    if (odds >= 80) pressure -= 18;
    else if (odds >= 65) pressure -= 12;
    else if (odds >= 50) pressure -= 4;
    else if (odds >= 35) pressure += 6;
    else if (odds >= 20) pressure += 14;
    else pressure += 22;
  }

  const ptsPct = Number(teamIntel?.pointsPct);
  if (Number.isFinite(ptsPct)) {
    if (ptsPct >= 58) pressure -= 10;
    else if (ptsPct >= 52) pressure -= 4;
    else if (ptsPct >= 48) pressure += 2;
    else if (ptsPct >= 44) pressure += 8;
    else pressure += 14;
  }

  const divRank = Number(teamIntel?.standings?.divisionRank);
  if (divRank > 0) {
    if (divRank <= 3) pressure -= 6;
    else if (divRank <= 5) pressure += 0;
    else if (divRank <= 7) pressure += 8;
    else pressure += 14;
  }

  const l10WinPct = parseLast10WinPct(teamIntel?.lastTen);
  if (l10WinPct != null) {
    if (l10WinPct >= 0.65) pressure -= 10;
    else if (l10WinPct >= 0.5) pressure -= 2;
    else if (l10WinPct >= 0.4) pressure += 6;
    else pressure += 14;
  }

  const streak = parseStreakDelta(teamIntel?.streak);
  if (streak <= -4) pressure += 16;
  else if (streak <= -2) pressure += 8;
  else if (streak >= 4) pressure -= 8;
  else if (streak >= 2) pressure -= 4;

  const diff = Number(teamIntel?.goalDiff);
  if (Number.isFinite(diff)) {
    if (diff >= 15) pressure -= 6;
    else if (diff >= 0) pressure -= 2;
    else if (diff >= -10) pressure += 4;
    else pressure += 10;
  }

  const inj = Number(teamIntel?.injuryCount) || 0;
  if (inj >= 5) pressure += 14;
  else if (inj >= 3) pressure += 8;
  else if (inj >= 2) pressure += 4;

  const status = String(teamIntel?.tradeDirectionLabel || teamIntel?.statusLabel || "").toUpperCase();
  if (["REBUILD", "REBUILDER", "SELLER", "TANKING"].includes(status)) pressure += 10;
  if (status === "INJURED") pressure += 12;
  if (status === "CAP TIGHT") pressure += 8;
  if (["CONTENDER", "PLAYOFF", "STANLEY CUP CONTENDER"].some((k) => status.includes(k))) pressure -= 8;
  if (status === "BUBBLE") pressure += 6;

  const cap = Number(teamIntel?.capSpace);
  if (Number.isFinite(cap) && cap < 0) pressure += 6;

  const backendHeat =
    ta.market_pressure ?? ta.market_heat ?? ta.fan_pressure ?? ta.media_pressure;
  if (backendHeat != null && Number.isFinite(Number(backendHeat))) {
    pressure += (Number(backendHeat) - 0.5) * 30;
  }

  const deadlinePhase = Number(
    tradeContext?.deadlinePhase ?? tradeContext?.tradeMarket?.deadline_phase,
  );
  if (Number.isFinite(deadlinePhase)) {
    if (deadlinePhase > 0.55) pressure += 6;
    else if (deadlinePhase > 0.25) pressure += 3;
  }

  if (standingsRow) {
    const leagueRank = Number(teamIntel?.standings?.leagueRank);
    if (leagueRank >= 28) pressure += 8;
    else if (leagueRank >= 24) pressure += 4;
  }

  if (pressure <= 28) {
    return { label: "Cool", tone: "good", tradeLeverageHint: "Calm", score: pressure };
  }
  if (pressure <= 42) {
    return { label: "Stable", tone: "neutral", tradeLeverageHint: "Flexible", score: pressure };
  }
  if (pressure <= 56) {
    return { label: "Warm", tone: "warn", tradeLeverageHint: "Pressured", score: pressure };
  }
  if (pressure <= 72) {
    return { label: "Hot", tone: "bad", tradeLeverageHint: "Pressured", score: pressure };
  }
  return { label: "Panic", tone: "bad", tradeLeverageHint: "Desperate", score: pressure };
}

function compactStatusLabel(label) {
  const s = String(label || "").toUpperCase().trim();
  if (!s || s === "—") return "—";
  if (s.includes("STANLEY") || s === "CONTENDER") return "CONTENDER";
  if (s.includes("PLAYOFF")) return "PLAYOFF";
  if (s.includes("BUBBLE")) return "BUBBLE";
  if (s.includes("REBUILD") || s.includes("TANK")) return "REBUILD";
  if (s.includes("SELL")) return "SELLER";
  if (s.includes("CAP TIGHT") || s.includes("CAP-TIGHT")) return "CAP TIGHT";
  if (s.includes("INJUR")) return "INJURED";
  if (s.includes("BUYER")) return "BUYER";
  if (s.includes("LISTEN")) return "LISTENING";
  return s;
}

function estimatePlayoffOdds(row, franchiseState) {
  // Frontend fallback only — prefer backend playoff_odds / playoff_pct from trade assets.
  if (row?.playoff_odds != null) return Math.round(Number(row.playoff_odds));
  if (row?.playoff_pct != null) return Math.round(Number(row.playoff_pct));
  const ppg = computePointsPace(row);
  if (ppg >= 1.18) return 96;
  if (ppg >= 1.1) return 82;
  if (ppg >= 1.02) return 58;
  if (ppg >= 0.95) return 38;
  if (ppg >= 0.88) return 18;
  return 6;
}

function resolvePlayoffOdds(ta, stRow, franchiseState) {
  const gp = Number(stRow?.gp) || 0;
  const ptsPct = computePointsPct(stRow);
  const raw =
    ta?.playoff_odds ??
    ta?.playoff_pct ??
    stRow?.playoff_odds ??
    stRow?.playoff_pct;
  let odds =
    raw != null && Number.isFinite(Number(raw))
      ? Math.round(Number(raw))
      : estimatePlayoffOdds(stRow, franchiseState);
  if (odds == null || !Number.isFinite(Number(odds))) return null;
  odds = Math.round(Number(odds));
  // Pace honesty: do not show contender-level odds for buried teams.
  if (gp >= 10 && ptsPct != null) {
    if (ptsPct <= 30) odds = Math.min(odds, 12);
    else if (ptsPct <= 40) odds = Math.min(odds, 28);
  }
  return odds;
}

function resolveStatusLabel(ta, direction, stRow, franchiseState) {
  const gp = Number(stRow?.gp) || 0;
  const ptsPct = computePointsPct(stRow);
  const paceStatus = contenderStatusLabel(direction, stRow, franchiseState);
  // Mid-season record beats stale backend CONTENDER labels.
  if (gp >= 10 && ptsPct != null) {
    if (ptsPct <= 43) return ptsPct <= 35 ? "TANKING" : "SELLER";
    if (ptsPct >= 55) return "CONTENDER";
  }
  const raw = ta?.outlook_label ?? ta?.contention_label ?? ta?.team_status;
  if (raw) {
    const up = String(raw).toUpperCase();
    if (gp >= 10 && ptsPct != null && ptsPct <= 43 && /CONTEND|PLAYOFF|CUP/i.test(up)) {
      return ptsPct <= 35 ? "TANKING" : "SELLER";
    }
    return up;
  }
  return String(paceStatus || "BUBBLE").toUpperCase();
}

function sidebarStatusLabel(team) {
  const st = team?.standings || {};
  const gp = Number(st.gp ?? team?.gp) || 0;
  const ptsPct =
    team?.pointsPct != null
      ? Number(team.pointsPct)
      : null;
  if (gp >= 10 && ptsPct != null && ptsPct <= 43) {
    return ptsPct <= 35 ? "TANKING" : "SELLER";
  }
  const direction = compactStatusLabel(team?.direction);
  const raw = compactStatusLabel(team?.tradeDirectionLabel || team?.statusLabel || team?.direction || "—");
  if (direction === "REBUILD" && raw === "PLAYOFF") return "REBUILD";
  if (direction === "CONTENDER" && raw === "REBUILD" && !(gp >= 10 && ptsPct != null && ptsPct <= 43)) {
    return "CONTENDER";
  }
  if (/CONTEND|CUP|PLAYOFF/i.test(raw) && gp >= 10 && ptsPct != null && ptsPct <= 43) {
    return ptsPct <= 35 ? "TANKING" : "SELLER";
  }
  return raw;
}

function deriveTradeDirectionLabel(team) {
  const dir = String(team?.direction || "").toUpperCase();
  const ppg = Number(team?.pointsPace) || 0;
  const ptsPct = team?.pointsPct != null ? Number(team.pointsPct) : null;
  const gpHint = Number(team?.standings?.gp) || 0;
  if (gpHint >= 10 && ptsPct != null && ptsPct <= 43) {
    return ptsPct <= 35 ? "TANKING" : "SELLER";
  }
  if (dir && !["LISTENING", "UNKNOWN", ""].includes(dir)) {
    if (/CONTEND/i.test(dir) && ptsPct != null && ptsPct <= 43) return "SELLER";
    return dir;
  }
  const backend = team?.statusLabel || team?.outlookLabel;
  if (backend) {
    const up = String(backend).toUpperCase();
    if (/CONTEND|PLAYOFF|CUP/i.test(up) && ptsPct != null && ptsPct <= 43) return "SELLER";
    return up;
  }
  const ovr = Number(team?.ratings?.overall) || 0;
  const cap = team?.capSpace;
  const inj = Number(team?.injuryCount) || 0;
  const pipeline = Number(team?.pipelineStrength) || 0;
  const pickCount = Number(team?.pickCount) || 0;
  if (inj >= 3) return "INJURED";
  if (cap != null && Number.isFinite(Number(cap)) && Number(cap) < 1.5) return "CAP TIGHT";
  if (gpHint < 10) return ovr >= 84 ? "CONTENDER" : "BUBBLE";
  if (ppg >= 1.05 && ovr >= 82) return "CONTENDER";
  if (ppg >= 0.95 && (Number(cap) > 3 || pickCount >= 4)) return "BUYER";
  if (ppg < 0.88 && pipeline >= 78) return "REBUILDER";
  if (ppg < 0.92) return "SELLER";
  return "BUBBLE";
}

function formatCapCompact(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  const abs = formatMoneyShort(Math.abs(n));
  return n < 0 ? `-${abs}` : abs;
}


function contenderStatusLabel(direction, row, franchiseState) {
  // Frontend fallback when backend outlook_label is unavailable.
  const raw = String(direction || "").toLowerCase();
  const ppg = computePointsPace(row);
  const odds = estimatePlayoffOdds(row, franchiseState);
  if (raw === "rebuild" || ppg < 0.82) return ppg < 0.75 ? "Tanking" : "Rebuilder";
  if (raw === "contender" && ppg > 1.08 && odds >= 75) return "Stanley Cup Contender";
  if (odds >= 55 || ppg > 1.0) return "Playoff Team";
  if (odds >= 25 || ppg > 0.92) return "Bubble Team";
  if (raw === "declining") return "Rebuilder";
  return "Bubble Team";
}

function gmPersonalityLabel(direction, needsSummary, depth) {
  const raw = String(direction || "").toLowerCase();
  const map = {
    rebuild: "Prospect Hoarder",
    contender: "Aggressive Buyer",
    declining: "Cap Dumping",
    emerging: "Win Now",
    seller: "Cap Dumping",
    buyer: "Aggressive Buyer",
  };
  if (map[raw]) return map[raw];
  if (Number(depth?.pipeline_strength) >= 82) return "Prospect Hoarder";
  if (safeArray(needsSummary?.values).some((v) => /pick|prospect/i.test(v))) return "Future Assets";
  return "Pragmatic Dealer";
}

function computeTeamRatings(players) {
  const list = safeArray(players);
  const isFwd = (p) => ["C", "LW", "RW", "F"].includes(String(p?.pos || "").toUpperCase());
  const isDef = (p) => ["D", "LD", "RD"].includes(String(p?.pos || "").toUpperCase());
  const isG = (p) => String(p?.pos || "").toUpperCase() === "G";
  const avg = (arr) =>
    arr.length ? Math.round(arr.reduce((s, p) => s + (Number(p.ovr) || 0), 0) / arr.length) : 0;
  const fwds = list.filter(isFwd).sort((a, b) => (b.ovr || 0) - (a.ovr || 0));
  const defs = list.filter(isDef).sort((a, b) => (b.ovr || 0) - (a.ovr || 0));
  const gs = list.filter(isG).sort((a, b) => (b.ovr || 0) - (a.ovr || 0));
  const offense = avg([...fwds.slice(0, 6), ...defs.slice(0, 2)]);
  const defense = avg(defs.slice(0, 4));
  const goaltending = avg(gs.slice(0, 2));
  const parts = [
    { v: offense, w: 0.42 },
    { v: defense, w: 0.38 },
    { v: goaltending, w: 0.2 },
  ].filter((p) => p.v > 0);
  const weight = parts.reduce((s, p) => s + p.w, 0) || 1;
  const overall = parts.length
    ? Math.round(parts.reduce((s, p) => s + p.v * p.w, 0) / weight)
    : avg(list.slice(0, 18));
  return { overall, offense, defense, goaltending };
}

function computeStandingsRanks(teamId, franchiseState, row) {
  const standings = collectStandings(franchiseState);
  const sorted = [...standings].sort(
    (a, b) => (Number(b.pts) || 0) - (Number(a.pts) || 0) || (Number(b.w) || 0) - (Number(a.w) || 0),
  );
  const leagueRank = sorted.findIndex((r) => String(r.team_id || r.id) === String(teamId)) + 1;
  const conf = row?.conference || row?.conf || "";
  const div = row?.division || "";
  let confRank = Number(row?.conference_rank || row?.conf_rank) || 0;
  let divRank = Number(row?.division_rank || row?.div_rank) || 0;
  if (!confRank && conf) {
    const confTeams = sorted.filter((r) => (r.conference || r.conf) === conf);
    confRank = confTeams.findIndex((r) => String(r.team_id || r.id) === String(teamId)) + 1;
  }
  if (!divRank && div) {
    const divTeams = sorted.filter((r) => r.division === div);
    divRank = divTeams.findIndex((r) => String(r.team_id || r.id) === String(teamId)) + 1;
  }
  return {
    leagueRank: leagueRank || null,
    conferenceRank: confRank || null,
    divisionRank: divRank || null,
    conference: conf || "—",
    division: div || "—",
    gp: Number(row?.gp) || 0,
    pts: Number(row?.pts) || 0,
  };
}

/** Numeric potential the roster rows already carry (same value every post-draft screen shows). */
function numericPotential(row) {
  const v = Number(row?.potential_score ?? row?.potentialScore ?? row?.potential);
  if (!Number.isFinite(v) || v <= 0) return null;
  return Math.round(v <= 1.5 ? v * 99 : v);
}

/** Unsigned draftees show a scouting grade, never the exact potential. */
function potShown(item) {
  const pot = Number(item?.potentialScore) || 0;
  const unsigned = item?.isDraftRights || item?.unsigned || item?.draft_rights;
  if (!unsigned) return { text: String(Math.max(pot, Math.round(Number(item?.ovr) || 0))), title: "Potential (projected peak)" };
  const g = pot >= 90 ? "A" : pot >= 84 ? "B+" : pot >= 78 ? "B" : pot >= 72 ? "C+" : "C";
  return { text: g, title: "Scouting grade — unsigned draftee, exact ceiling unknown" };
}

function showPotFor(item) {
  return Number(item?.potentialScore) > 0;
}

function potentialGradeFromPlayer(row, ovr, age) {
  const explicit = row?.potential || row?.potential_tier || row?.potentialTier;
  if (explicit && String(explicit).length <= 4) return String(explicit).toUpperCase();
  const ps = Number(row?.potential_score ?? row?.potentialScore ?? 0);
  const score = ps || Number(ovr) + Math.max(0, 24 - Number(age || 25));
  if (score >= 92) return "A+";
  if (score >= 88) return "A";
  if (score >= 84) return "B+";
  if (score >= 80) return "B";
  if (score >= 76) return "C+";
  if (score >= 72) return "C";
  return "D";
}

function rowHasNhlSpc(row, apiBlock = {}) {
  if (apiBlock && apiBlock.tradeable === true) return true;
  if (apiBlock && String(apiBlock.trade_block_reason || "").toLowerCase().includes("spc required")) {
    return false;
  }
  if (apiBlock && apiBlock.assignment_level && apiBlock.assignment_level !== "nhl" && apiBlock.trade_value != null) {
    return apiBlock.tradeable !== false;
  }
  const c = row?.contract || {};
  if (c.is_nhl_spc === false || c.nhl_spc === false || c.standard_player_contract === false) return false;
  if (c.is_nhl_spc === true || c.nhl_spc === true || c.standard_player_contract === true) return true;
  const ctype = String(c.type || c.contract_type || c.contractType || "").toUpperCase().replace(/[\s-]+/g, "_");
  if (["AHL", "ECHL", "AHL_ECHL", "PTO", "ATO", "TRYOUT", "AHL_ONLY", "ECHL_ONLY", "MINORS"].includes(ctype)) {
    return false;
  }
  const aav = Number(c.capHit ?? c.aav ?? c.aav_m ?? c.cap_hit_m ?? 0);
  const years = Number(c.term ?? c.years_remaining ?? c.years ?? 0);
  const signed = Boolean(c.isSigned || c.signed || String(row?.signed_status || "").toLowerCase() === "signed");
  if (years > 0 && (aav > 0 || signed || ctype === "ELC" || ctype === "STANDARD" || ctype === "SPC" || ctype === "")) {
    // Empty type with remaining term usually means NHL SPC in this save model.
    if (ctype === "" && aav <= 0 && !signed) return false;
    return years > 0 && (aav > 0 || signed || ["ELC", "STANDARD", "SPC", "NHL", "RFA_BRIDGE"].includes(ctype) || ctype === "");
  }
  return false;
}

function buildAffiliatePlayersForTeam(org, teamId, franchiseState, isUser, tradeAssets) {
  const seen = new Set();
  const out = [];
  const add = (row, source, index) => {
    const pid = String(row?.player_id || row?.id || "");
    if (pid && seen.has(pid)) return;
    if (pid) seen.add(pid);
    const base = normalizePlayerFromRow(row, teamId, franchiseState, isUser, index, tradeAssets);
    const apiBlock = tradeAssets?.teams?.[String(teamId)]?.players?.[pid] || {};
    const hasSpc = rowHasNhlSpc(row, apiBlock);
    const tradeable =
      hasSpc &&
      apiBlock.tradeable !== false &&
      base.tradeable !== false;
    out.push({
      ...base,
      type: "player",
      tradeable,
      tradeBlockReason: tradeable
        ? undefined
        : apiBlock.trade_block_reason ||
          base.tradeBlockReason ||
          "Affiliate-only contract — NHL SPC required",
      league: String(row?.league || source.toUpperCase()),
      orgLevel: source,
      assignment_level: apiBlock.assignment_level || source,
    });
  };
  safeArray(org?.ahl).forEach((row, i) => add(row, "ahl", i + 100));
  safeArray(org?.echl).forEach((row, i) => add(row, "echl", i + 200));
  return out.sort(compareAssetsByTradeValue);
}

function buildProspectsForTeam(org, teamId, franchiseState, isUser, tradeAssets) {
  const seen = new Set();
  const out = [];
  const add = (row, source, index) => {
    const isRfaRights = source === "rfa_rights" || row?.is_rfa_rights === true;
    const age = Number(row?.age) || 99;
    // The age gate is for rostered youth. Rights you own (RFA or drafted) stay tradeable at any
    // age: every summer the drafted players who turned 22 used to vanish from the finder.
    if (!isRfaRights && source !== "prospect" && age > PROSPECT_MAX_AGE) return;
    const pid = String(row?.player_id || row?.id || "");
    if (pid && seen.has(pid)) return;
    if (pid) seen.add(pid);
    const isNhl = source === "nhl";
    const base = normalizePlayerFromRow(row, teamId, franchiseState, isUser, index, tradeAssets);
    const apiBlock = tradeAssets?.teams?.[String(teamId)]?.players?.[pid] || {};
    const hasNhlSpc = rowHasNhlSpc(row, apiBlock);
    // Unsigned draft rights / owned RFA rights are their own tradeable asset class.
    const isDraftRights = !isRfaRights && (source === "prospect" || apiBlock.is_draft_rights === true);
    // Youth tab: true prospects. Tradeable NHL-SPC affiliates still appear under MINORS.
    let tradeable;
    if (isNhl) {
      tradeable = base.tradeable !== false;
    } else if (isDraftRights || isRfaRights) {
      tradeable = apiBlock.tradeable !== false && base.tradeable !== false;
    } else {
      tradeable = hasNhlSpc && apiBlock.tradeable !== false && base.tradeable !== false;
    }
    out.push({
      ...base,
      type: isNhl || (tradeable && !isDraftRights && !isRfaRights) ? "player" : "prospect",
      tradeable,
      tradeBlockReason: tradeable
        ? undefined
        : apiBlock.trade_block_reason ||
          (source !== "nhl" && !isRfaRights ? "Affiliate-only contract — NHL SPC required" : base.tradeBlockReason),
      league: isRfaRights
        ? "RFA Rights"
        : isNhl
          ? "NHL"
          : String(row?.league || row?.development_path || source.toUpperCase()),
      orgLevel: source,
      assignment_level: apiBlock.assignment_level || source,
      isDraftRights,
      isRfaRights,
    });
  };
  safeArray(org.nhl).forEach((row, i) => add(row, "nhl", i));
  safeArray(org.ahl).forEach((row, i) => add(row, "ahl", i + 100));
  safeArray(org.echl).forEach((row, i) => add(row, "echl", i + 200));
  safeArray(org.prospects).forEach((row, i) => add(row, "prospect", i + 300));
  safeArray(org.rfa_rights).forEach((row, i) => add(row, "rfa_rights", i + 400));
  return out.sort(compareAssetsByTradeValue);
}

function buildTeamsMeta(franchiseState, tradeAssets, tradeMarket = null) {
  const rb = franchiseState?.roster_browser;
  const userTeamId = String(franchiseState?.user_team_id || franchiseState?.team?.id || "");
  if (!rb?.organizations?.length || !userTeamId) return null;

  const standings = franchiseState?.standings || [];
  const draftYear = resolveDraftYear(franchiseState);
  const tradeContext = { tradeAssets, tradeMarket, deadlinePhase: tradeMarket?.deadline_phase };
  const players = {};
  const affiliates = {};
  const picks = {};
  const prospects = {};

  rb.organizations.forEach((org) => {
    const tid = String(org.team_id);
    const isUser = tid === userTeamId;
    players[tid] = safeArray(org.nhl)
      .map((row, index) => {
        const p = normalizePlayerFromRow(row, tid, franchiseState, isUser, index, tradeAssets);
        return { ...p, type: "player", orgLevel: "nhl", assignment_level: "nhl", league: "NHL" };
      })
      .sort(compareAssetsByTradeValue);
    affiliates[tid] = buildAffiliatePlayersForTeam(org, tid, franchiseState, isUser, tradeAssets);
    prospects[tid] = buildProspectsForTeam(org, tid, franchiseState, isUser, tradeAssets);
    picks[tid] = getOwnedPicks(tid, tradeAssets, rb.organizations, franchiseState);
  });

  const teams = rb.organizations.map((org) => {
    const tid = String(org.team_id);
    const isUser = tid === userTeamId;
    const name = String(org.name || tid);
    const cap = getTeamCapSummary(tid, franchiseState, tradeAssets, players[tid]);
    const ta = tradeAssets?.teams?.[tid] || {};
    const stRow = standingRowForTeam(tid, franchiseState);
    const ranks = computeStandingsRanks(tid, franchiseState, stRow);
    const ratings = computeTeamRatings(players[tid]);
    const direction = getTeamDirection(tid, tradeAssets, franchiseState, standings);
    const needsSummary = ta.needs_summary || {};
    const depth = ta.depth || {};
    const rosterCapacity = ta.roster_capacity || {};
    const contractSlots = ta.contract_slots || {};
    const playoffOdds = resolvePlayoffOdds(ta, stRow, franchiseState);
    const statusLabel = resolveStatusLabel(ta, direction, stRow, franchiseState);
    const healthAdjustedRating =
      ta.health_adjusted_rating != null && Number.isFinite(Number(ta.health_adjusted_rating))
        ? Math.min(
            Math.round(Number(ta.health_adjusted_rating)),
            Math.round(Number(ratings.overall) || 99) + 2,
          )
        : ratings.overall;
    const injuryCount = countInjuredPlayers(players[tid]);
    const goalDiff = computeGoalDifferential(stRow);
    const pointsPct = computePointsPct(stRow);
    const pipelineStrength =
      depth?.pipeline_strength != null && Number.isFinite(Number(depth.pipeline_strength))
        ? Math.round(Number(depth.pipeline_strength))
        : null;
    const teamPicks = picks[tid];
    const pickCount = safeArray(teamPicks).length;
    const currentYearPicks = formatCurrentYearPicks(teamPicks, draftYear);
    const intelBase = {
      id: tid,
      name,
      abbr: inferLogoAbbr(org.abbreviation || org.abbr || org.team_abbrev || tid, org.full_name || name),
      hue: teamHueFromId(tid),
      isUser,
      gp: Number(stRow?.gp) || Number(ranks.gp) || 0,
      record: getTeamRecord(tid, standings),
      direction,
      statusLabel,
      gmPersonality: gmPersonalityLabel(direction, needsSummary, depth),
      capHit: cap.capHit,
      capLimit: cap.capLimit,
      capSpace: cap.capSpace,
      capDetail: ta.cap || {},
      needs: ta.needs || {},
      needsSummary,
      depth,
      rosterCapacity,
      contractSlots,
      rosterCount:
        rosterCapacity.nhl_count != null && Number.isFinite(Number(rosterCapacity.nhl_count))
          ? Number(rosterCapacity.nhl_count)
          : safeArray(org.nhl).length,
      prospectCount: safeArray(prospects[tid]).length,
      ratings,
      healthAdjustedRating,
      injuryImpact: ta.injury_impact != null ? Number(ta.injury_impact) : null,
      injuryCount,
      goalDiff,
      pointsPct,
      pipelineStrength,
      pickCount,
      currentYearPicks,
      projectedPoints: ta.projected_points ?? null,
      standingsContext: ta.standings_context || null,
      standings: ranks,
      playoffOdds,
      lastTen: stRow?.last_10 || stRow?.l10 || stRow?.recent_record || "—",
      streak: stRow?.streak || stRow?.current_streak || "—",
      pointsPace: ta.points_pace != null
        ? Number(ta.points_pace).toFixed(2)
        : stRow
          ? computePointsPace(stRow).toFixed(2)
          : "—",
      ppPct: stRow?.pp_pct ?? stRow?.power_play_pct ?? null,
      pkPct: stRow?.pk_pct ?? stRow?.penalty_kill_pct ?? null,
      gfRank: stRow?.gf_rank ?? stRow?.goals_for_rank ?? null,
      gaRank: stRow?.ga_rank ?? stRow?.goals_against_rank ?? null,
      avgAge: stRow?.avg_age ?? stRow?.average_age ?? null,
    };
    const tradeDirectionLabel = deriveTradeDirectionLabel(intelBase);
    return {
      ...intelBase,
      tradeDirectionLabel,
      marketPressure: deriveMarketPressure(
        { ...intelBase, tradeDirectionLabel },
        stRow,
        tradeContext,
      ),
    };
  });

  return {
    teams,
    players,
    affiliates,
    picks,
    prospects,
    userTeamId,
    seasonYear: Number(franchiseState?.season_year) || new Date().getFullYear(),
    draftYear,
  };
}

function assetToPayload(asset) {
  if (!asset) return null;
  if (asset.type === "pick") {
    return {
      type: "pick",
      id: String(asset.id || asset.pick_id),
      team: String(asset.teamId || asset.team),
    };
  }
  return {
    type: "player",
    id: String(asset.id),
    team: String(asset.teamId || asset.team),
    retained: Number(asset.retained_pct || asset.retained || 0),
    ntc_waived: Boolean(asset.ntcWaived || asset.ntc_waived),
  };
}

function buildAssetsByTeam(userTeamId, partnerTeamId, userOutgoing, partnerOutgoing) {
  return {
    [String(partnerTeamId)]: safeArray(userOutgoing).filter(Boolean).map(assetToPayload).filter(Boolean),
    [String(userTeamId)]: safeArray(partnerOutgoing).filter(Boolean).map(assetToPayload).filter(Boolean),
  };
}

function buildRoutedAssetsByTeam(teamIds, sends) {
  const ids = [...new Set(safeArray(teamIds).map(String).filter(Boolean))];
  const out = {};
  ids.forEach((tid) => { out[tid] = []; });
  ids.forEach((src) => {
    safeArray(sends?.[src]).filter(Boolean).forEach((asset) => {
      const dest = String(asset.destTeamId || "");
      if (!dest || dest === src || !out[dest]) return;
      const row = assetToPayload({ ...asset, teamId: src, team: src });
      if (row) out[dest].push(row);
    });
  });
  return out;
}

function clubSends(sends, tid) {
  return safeArray(sends?.[String(tid)]).filter(Boolean);
}

function clubReceives(routed, tid) {
  return safeArray(routed?.[String(tid)]);
}

function tagReason(reason) {
  const r = String(reason || "").toLowerCase();
  if (r.includes("cap") || r.includes("salary") || r.includes("roster maximum")) return { tag: "CAP", text: reason };
  if (r.includes("nmc") || r.includes("ntc") || r.includes("clause") || r.includes("no-trade") || r.includes("no-move"))
    return { tag: "CLAUSE", text: reason };
  if (r.includes("pick") || r.includes("registry") || r.includes("does not own")) return { tag: "PICK", text: reason };
  if (r.includes("rebuild") || r.includes("valuation") || r.includes("reject") || r.includes("interest") || r.includes("premium"))
    return { tag: "VALUE", text: reason };
  if (r.includes("duplicate") || r.includes("not found")) return { tag: "ASSET", text: reason };
  if (r.includes("retained")) return { tag: "RET", text: reason };
  return { tag: "INFO", text: reason };
}



function getEvaluationReasons(evaluation) {
  const blocking = safeArray(evaluation?.rejection_reasons);
  const warnings = safeArray(evaluation?.warnings);
  const all = [...blocking, ...warnings.map((w) => `[WARN] ${w}`)];
  return all.map(tagReason);
}

function fanReactionShortLabel(score) {
  const s = Number(score) || 0;
  if (s >= 80) return "Love it";
  if (s >= 60) return "Supportive";
  if (s >= 40) return "Mixed";
  if (s >= 20) return "Risk";
  return "Disaster";
}

function fanReactionCategory(score) {
  const s = Number(score) || 0;
  if (s >= 80) return "Fan Favorite Move";
  if (s >= 60) return "Supportive";
  if (s >= 40) return "Mixed";
  if (s >= 20) return "Backlash Risk";
  return "PR Disaster";
}

function fanRiskReason(userOutgoing) {
  const out = safeArray(userOutgoing).filter(Boolean);
  const star = out.find((p) => p.type !== "pick" && Number(p.ovr) >= 88);
  if (star) return "Core piece moved";
  const young = out.find((p) => p.type !== "pick" && Number(p.age) <= 24 && Number(p.ovr) >= 78);
  if (young) return "Young core moved";
  const first = out.find((p) => p.type === "pick" && Number(p.round) === 1);
  if (first) return "First-round pick moved";
  return "Popular asset moved";
}

function fanReactionFactors(userOutgoing, evaluation, userTeam = null, partnerTeam = null) {
  const factors = [];
  const out = safeArray(userOutgoing).filter(Boolean);
  const userDiv = userTeam?.standings?.division;
  const partnerDiv = partnerTeam?.standings?.division;
  if (userDiv && partnerDiv && userDiv !== "—" && userDiv === partnerDiv) {
    factors.push("RIVAL");
  }
  out.forEach((p) => {
    if (p.type === "pick") {
      if (Number(p.round) === 1) factors.push("1ST PICK");
      else if (Number(p.round) <= 3) factors.push("WEAK RETURN");
      return;
    }
    const ovr = Number(p.ovr) || 0;
    if (ovr >= 88) factors.push("STAR MOVE");
    else if (Number(p.age) <= 24 && ovr >= 78) factors.push("YOUNG CORE");
    else if (ovr >= 82) factors.push("FAN FAVORITE");
  });
  const userNet = Number(evaluation?.asset_breakdown?.user?.net) || 0;
  if (evaluation?.accepted && userNet >= -2) factors.push("FAIR DEAL");
  else if (userNet < -10 || (out.some((p) => Number(p.ovr) >= 82) && userNet < 0)) {
    factors.push("WEAK RETURN");
  }
  if (out.some((p) => p.type === "player" && Number(p.ovr) >= 80) && userNet < -8) {
    factors.push("OVERPAY");
  }
  if (!factors.length && out.length) {
    factors.push(out.some((p) => p.type !== "pick" && Number(p.ovr) >= 80) ? "STAR MOVE" : "PACKAGE MOVE");
  }
  return [...new Set(factors)].slice(0, 3);
}

function tradeOutcomeLabel(evaluation, hasAssets) {
  if (!hasAssets) return "ADD ASSETS";
  if (!evaluation) return "EVALUATING";
  const review = evaluation?.trade_review || {};
  if (review.result_label) return String(review.result_label).toUpperCase();
  const reasons = safeArray(evaluation.rejection_reasons).join(" ").toLowerCase();
  if (reasons.includes("clause") || reasons.includes("ntc") || reasons.includes("nmc")) return "CLAUSE BLOCK";
  if (!evaluation.can_execute && reasons.includes("cap")) return "CAP FAILED";
  if (!evaluation.can_execute) return "BLOCKED";
  if (!evaluation.accepted) {
    const userNet = Number(evaluation?.asset_breakdown?.user?.net) || 0;
    if (userNet < -10 || reasons.includes("value") || reasons.includes("overpay")) return "OVERPAY";
    return "REJECTED";
  }
  if (evaluation.accepted) return "ACCEPTED";
  return "PENDING";
}

function tradeOutcomeTone(evaluation, hasAssets) {
  const label = tradeOutcomeLabel(evaluation, hasAssets);
  if (label === "ACCEPTED" || label === "FAIR DEAL" || label === "CLOSE") return "good";
  if (label === "NEEDS SWEETENER" || label === "OVERPAY" || label === "CLOSE") return "warn";
  if (["BLOCKED", "CAP FAILED", "CLAUSE BLOCK", "REJECTED"].includes(label)) return "bad";
  return "neutral";
}

function findAssetInPackage(asset, leftAssets, rightAssets) {
  if (!asset) return null;
  const key = `${asset.type}-${asset.id}`;
  for (let i = 0; i < leftAssets.length; i++) {
    const a = leftAssets[i];
    if (a && `${a.type}-${a.id}` === key) return { side: "left", slotIndex: i };
  }
  for (let i = 0; i < rightAssets.length; i++) {
    const a = rightAssets[i];
    if (a && `${a.type}-${a.id}` === key) return { side: "right", slotIndex: i };
  }
  return null;
}


function emptySlots(n = SLOTS) {
  return Array.from({ length: n }, () => null);
}

// Every slot is always on the table: the board shows the deal's full shape.
function padSlots(assets) {
  const list = safeArray(assets).slice(0, SLOTS);
  while (list.length < SLOTS) list.push(null);
  return list;
}

function TradeLogo({ team, size = 168 }) {
  const src = resolveFranchiseTeamLogo({ name: team?.name, team_id: team?.id, id: team?.id }, team?.name);
  if (src) {
    return (
      <img
        className="trade-team-logo-img"
        src={src}
        alt=""
        style={{ width: size, height: size, objectFit: "contain" }}
      />
    );
  }
  return (
    <div className="trade-team-logo-fallback" style={{ width: size, height: size }}>
      {team?.abbr || "?"}
    </div>
  );
}

const renderTradeLogo = (team, size) => <TradeLogo team={team} size={size} />;

function assetValueNumber(asset) {
  const v = Number(asset?.tradeValue ?? asset?.value_hint);
  return Number.isFinite(v) ? (Math.round(v * 10) / 10).toFixed(1) : "—";
}

function PositionIcon({ pos }) {
  const p = String(pos || "F").toUpperCase();
  const cls =
    p === "G" ? "pos-g" : p === "D" || p === "LD" || p === "RD" ? "pos-d" : "pos-f";
  return <span className={`trade-pos-icon ${cls}`}>{p.slice(0, 2)}</span>;
}

function PickIcon({ round, year, className = "" }) {
  return (
    <div className={`trade-pick-icon ${className}`.trim()} aria-hidden="true">
      <span className="trade-pick-icon-round">R{round}</span>
      <span className="trade-pick-icon-year">{year}</span>
    </div>
  );
}


function parseDragPayload(event) {
  try {
    const raw = event.dataTransfer.getData(DRAG_MIME);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function AssetCard({
  asset,
  side,
  slotIndex,
  accentHue,
  onRemove,
  onRetained,
  draggable = true,
  compact = false,
  onDragStart,
  protectedWarning = "",
}) {
  if (!asset) return null;

  const valueRaw = asset.type === "pick" ? poolPickValueScore(asset) : poolPlayerValueScore(asset);
  const poolTv = Number(asset?.poolTradeValue);
  const valueTitle = asset?.quotedFor
    ? `Trade value to the club receiving him${
        Number.isFinite(poolTv) && Math.abs(poolTv - Number(asset.tradeValue)) >= 0.5
          ? ` (your board: ${poolTv.toFixed(1)})`
          : ""
      }`
    : "Trade value";
  const valueTxt = Number.isFinite(Number(asset?.tradeValue))
    ? Number(asset.tradeValue).toFixed(1)
    : Number.isFinite(Number(valueRaw))
      ? Number(valueRaw).toFixed(1)
      : "—";
  const removeBtn = onRemove ? (
    <button type="button" className="kd-card-x" onClick={onRemove} aria-label="Remove from deal" title="Remove">
      ×
    </button>
  ) : null;

  if (asset.type === "pick") {
    const orig = asset.originalTeamAbbr || inferLogoAbbr(asset.original_team_id, asset.original_team_id);
    return (
      <div className={`kd-card kd-card--pick${compact ? " is-compact" : ""}`} draggable={draggable} onDragStart={onDragStart}>
        <span className="kd-pick-ticket" aria-hidden="true">
          <b>{asset.overall_pick ? `#${asset.overall_pick}` : roundLabel(asset.round)}</b>
          <i>{asset.year}</i>
        </span>
        <span className="kd-card-main">
          <b className="kd-card-name">{pickTitle(asset, " round")}</b>
          <span className="kd-card-meta">
            <span>{orig ? `Orig. ${orig}` : "Draft pick"}</span>
            <span className="kd-term tone-free" title={valueTitle}>VAL {valueTxt}</span>
            {asset.protection ? <span className="kd-term tone-mid">{asset.protection}</span> : null}
          </span>
        </span>
        <span className="kd-card-value" title={valueTitle}><em>{asset?.quotedFor ? "THEIR VALUE" : "TRADE VALUE"}</em><b>{valueTxt}</b></span>
        {removeBtn}
      </div>
    );
  }

  const retained = Number(asset.retained_pct || 0);
  const capHit = playerPackageCapHit(asset);
  const capDisplay = capHit > 0 ? capHit : Number(asset.capHit) || 0;
  const headPlayer = ensurePlayerHeadshotFields({
    ...asset,
    position: asset.pos,
    headshot_id: asset.headshot_id,
    headshot_url: asset.headshot_url,
  });
  const clauseMini = clauseTimingText(asset);
  const ovrText = displayOvr(asset);
  const ovrChange = ovrText.split(" ")[1] || "";
  const ovrNum = parseInt(ovrText, 10) || 0;
  const ovrTier = ovrNum >= 90 ? "s" : ovrNum >= 84 ? "a" : ovrNum >= 78 ? "b" : ovrNum ? "c" : "u";

  return (
    <div
      className={`kd-card kd-card--player${compact ? " is-compact" : ""}${asset.type === "prospect" ? " is-prospect" : ""}`}
      draggable={draggable}
      onDragStart={onDragStart}
    >
      <span className="kd-card-face">
        <PlayerHeadshot player={headPlayer} size="sm" className="kd-face" flag={null} number={null} />
      </span>
      <span className="kd-card-main">
        <b className="kd-card-name">
          {asset.name}
          {isFranchisePlayer(asset) ? <em className="kd-star" title="Franchise player">★</em> : null}
        </b>
        <span className="kd-card-meta">
          <i className="kd-pos">{asset.pos || "—"}</i>
          <span>Age {asset.age || "—"}</span>
          <span className="kd-cap">{capDisplay > 0 ? formatMoneyShort(capDisplay) : formatPlayerCapLabel(asset)}</span>
          <span className="kd-term tone-mid">{assetCardTermLabel(asset)}</span>
          <span className="kd-term tone-free" title={valueTitle}>VAL {valueTxt}</span>
          {retained > 0 ? <span className="kd-term tone-long">{retained}% retained</span> : null}
        </span>
        {protectedWarning ? <span className="kd-card-warn">{protectedWarning}</span> : null}
        {clauseMini ? <span className="kd-card-warn is-clause">{clauseMini}</span> : null}
      </span>
      <span className={`kd-ovr tier-${ovrTier}`} title={getOverallTooltip(asset)}>
        <em>OVR</em>
        <b>{ovrText.split(" ")[0]}</b>
        {ovrChange ? <i className={`ovr-change ${ovrChange[0] === "+" ? "is-up" : "is-down"}`}>{ovrChange}</i> : null}
      </span>
      {showPotFor(asset) ? (
        <span className="kd-pot" title={potShown(asset).title}>
          <em>POT</em>
          <b>{potShown(asset).text}</b>
        </span>
      ) : null}
      <span className="kd-card-value" title={valueTitle}><em>{asset?.quotedFor ? "THEIR VALUE" : "TRADE VALUE"}</em><b>{valueTxt}</b></span>
      {removeBtn}
    </div>
  );
}

function TradeSlot({
  slotIndex,
  asset,
  side,
  teamId,
  accentHue,
  isDropTarget,
  onDrop,
  onDragOver,
  onDragLeave,
  onRemove,
  onRetained,
  onDragStartFromSlot,
  protectedWarning = "",
}) {
  return (
    <div
      className={`trade-slot ${asset ? "filled" : "empty"} ${isDropTarget ? "drop-active" : ""} ${protectedWarning ? "protected-conflict" : ""}`}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <div className="trade-slot-index">{slotIndex + 1}</div>
      {asset ? (
        <AssetCard
          asset={asset}
          side={side}
          slotIndex={slotIndex}
          accentHue={accentHue}
          onRemove={onRemove}
          onRetained={onRetained}
          protectedWarning={protectedWarning}
          onDragStart={(e) => onDragStartFromSlot(e, slotIndex, asset)}
        />
      ) : (
        <div className="trade-slot-placeholder">
          <small>Empty</small>
        </div>
      )}
    </div>
  );
}


function assetSortValue(item) {
  const tv = Number(item?.tradeValue ?? item?.value_hint);
  if (Number.isFinite(tv) && tv > 0) return tv;
  if (item?.type === "pick") return pickRoundValueAnchor(item?.round);
  if (item?.type === "player" || item?.type === "prospect") {
    return poolPlayerValueScore(item);
  }
  return talentValueAnchor(roundOverall(item?.ovr)) || 0;
}

function compareAssetsByTradeValue(a, b) {
  const diff = assetSortValue(b) - assetSortValue(a);
  if (diff !== 0) return diff;
  return (Number(b?.ovr) || 0) - (Number(a?.ovr) || 0);
}

function lookupBreakdownAsset(asset, evaluation, side, direction) {
  if (!asset || !evaluation?.asset_breakdown) return null;
  const list = safeArray(evaluation.asset_breakdown[side]?.[direction]);
  const assetId = String(asset.id || asset.player_id || "");
  const nameKey = String(asset.name || "").toLowerCase();
  return list.find((a) => {
    const bid = String(a.asset_id || a.player_id || a.id || "");
    if (assetId && bid && assetId === bid) return true;
    return String(a.name || "").toLowerCase() === nameKey;
  }) || null;
}

function resolveReviewAssetValueItem(asset, evaluation, side, direction) {
  const bdRow = lookupBreakdownAsset(asset, evaluation, side, direction);
  if (bdRow) {
    const tv = Number(bdRow.trade_value ?? bdRow.total ?? bdRow.value);
    if (Number.isFinite(tv)) {
      return {
        tradeValue: tv,
        valueTier: bdRow.value_tier || valueTierFromScore(tv),
      };
    }
  }
  if (asset?.type === "pick") {
    const score = poolPickValueScore(asset);
    return { tradeValue: score, valueTier: valueTierFromScore(score) };
  }
  const score = poolPlayerValueScore(asset);
  return { tradeValue: score, valueTier: valueTierFromScore(score) };
}

function reviewAssetValuePct(valueItem) {
  const raw = Number(valueItem?.tradeValue);
  if (!Number.isFinite(raw)) return 12;
  return clamp(Math.round(raw), 8, 100);
}

function shortenReviewHint(text, max = 36) {
  const s = String(text || "").trim().split(/[.!]/)[0].trim();
  if (!s) return "";
  if (s.length <= max) return s;
  return `${s.slice(0, max - 1).trim()}…`;
}

function packageValuesFromEvaluation(evaluation, userOutgoing, partnerOutgoing) {
  const bal = evaluation?.trade_review?.trade_balance;
  if (bal != null) {
    const out = Number(bal.user_out);
    const inc = Number(bal.user_in);
    if (Number.isFinite(out) && Number.isFinite(inc)) {
      return {
        userGive: Math.round(out * 10) / 10,
        partnerGive: Math.round(inc * 10) / 10,
      };
    }
  }
  const bd = evaluation?.asset_breakdown?.user;
  if (bd) {
    const out = Number(bd.outgoing_total);
    const inc = Number(bd.incoming_total);
    if (Number.isFinite(out) && Number.isFinite(inc)) {
      return {
        userGive: Math.round(out * 10) / 10,
        partnerGive: Math.round(inc * 10) / 10,
      };
    }
  }
  return {
    userGive: Math.round(packageDisplayValue(userOutgoing) * 10) / 10,
    partnerGive: Math.round(packageDisplayValue(partnerOutgoing) * 10) / 10,
  };
}

function partnerWantHintFromBackend(wants, partnerName) {
  if (wants?.source !== "backend") return "";
  const summary = String(wants?.summary || "").trim();
  if (summary && !summary.toLowerCase().includes("no clear")) {
    return shortenReviewHint(summary, 36);
  }
  const chip = safeArray(wants?.chips)[0];
  if (chip) return `${partnerName} wants ${String(chip).toLowerCase()} help`;
  return "";
}

function packageVisualPct(value, peak) {
  const v = Number(value) || 0;
  const p = Math.max(Number(peak) || 0, 1);
  if (v <= 0) return 0;
  return clamp(Math.round((v / p) * 100), 4, 100);
}

function packageBalanceIsEven(userGive, partnerGive) {
  const left = Number(userGive) || 0;
  const right = Number(partnerGive) || 0;
  const diff = Math.abs(left - right);
  const total = Math.max(left + right, 1);
  return diff <= 3 || diff / total <= 0.08;
}

function packageDisplayValue(assets) {
  return safeArray(assets)
    .filter(Boolean)
    .reduce((sum, asset) => {
      if (asset.type === "pick") {
        const raw = Number(asset.tradeValue ?? asset.value_hint);
        return sum + (Number.isFinite(raw) ? raw : 0);
      }
      const tv = Number(asset.tradeValue);
      if (Number.isFinite(tv) && tv > 0) return sum + tv;
      return sum + assetSortValue(asset);
    }, 0);
}

function packageCapDelta(assets) {
  return safeArray(assets)
    .filter(Boolean)
    .reduce((sum, asset) => {
      if (asset.type !== "player") return sum;
      const cap = Number(asset.capHit) || 0;
      const retained = Number(asset.retained_pct || 0);
      return sum + cap * (1 - retained / 100);
    }, 0);
}

/** Live cap space after the assets currently sitting in package slots. */
function projectedTeamCapSpace(team, outgoingAssets, incomingAssets) {
  const base = Number(team?.capSpace);
  if (!Number.isFinite(base)) return null;
  const outgoing = packageCapDelta(outgoingAssets);
  const incoming = packageCapDelta(incomingAssets);
  return base + outgoing - incoming;
}

function playerPackageCapHit(asset) {
  if (!asset || asset.type !== "player") return 0;
  const cap = Number(asset.capHit) || 0;
  const retained = Number(asset.retained_pct || 0);
  return cap * (1 - retained / 100);
}

function assetCardTermLabel(asset) {
  const years = Number(asset?.years) || 0;
  if (years > 0) return `${years} YR${years === 1 ? "" : "S"}`;
  const contractType = String(asset?.contractType || "").toLowerCase();
  if (contractType.includes("entry")) return "ELC";
  const age = Number(asset?.age);
  if (age > 0 && age < 27) return "RFA";
  return "UFA";
}

function playerCapImpactLabel(side, capHit) {
  const hit = Number(capHit) || 0;
  if (hit <= 0) return "";
  const amt = formatMoneyShort(hit);
  return side === "left" ? `LEAVING ${amt}` : `ARRIVING ${amt}`;
}


function packageBalanceQualitative(userGive, partnerGive) {
  const left = Number(userGive) || 0;
  const right = Number(partnerGive) || 0;
  if (left <= 0 && right <= 0) return "—";
  if (packageBalanceIsEven(left, right)) return "Even";
  const diff = Math.abs(left - right);
  const total = Math.max(left + right, 1);
  const ratio = diff / total;
  if (left > right) {
    if (ratio >= 0.35) return "You pay more";
    if (ratio >= 0.18) return "Heavy ask";
    return "Slight overpay";
  }
  if (ratio >= 0.35) return "They pay more";
  if (ratio >= 0.18) return "Light offer";
  return "Close";
}

function gmInterestQualitative(evaluation, partnerTeamId) {
  if (!evaluation) return "—";
  const pct = Number(evaluation.interest_level?.[partnerTeamId]) || 0;
  if (pct >= 0.66) return "High";
  if (pct >= 0.38) return "Medium";
  return "Low";
}


function shortReviewVerdict(evaluation) {
  if (!evaluation) return "PENDING";
  if (evaluation.accepted && evaluation.can_execute) return "ACCEPTED";
  if (!evaluation.can_execute) return "BLOCKED";
  if (evaluation.accepted === false) return "REJECTED";
  return "PENDING";
}

function shortReviewVerdictTone(verdict) {
  if (verdict === "ACCEPTED") return "good";
  if (verdict === "BLOCKED" || verdict === "REJECTED") return "bad";
  return "warn";
}

function balanceReviewShort(userGive, partnerGive) {
  const raw = packageBalanceQualitative(userGive, partnerGive);
  const map = {
    Even: "EVEN",
    Close: "CLOSE",
    "You pay more": "YOU PAY",
    "Heavy ask": "HEAVY",
    "They pay more": "THEY PAY",
    "Light offer": "LIGHT",
  };
  return map[raw] || String(raw || "—").toUpperCase().slice(0, 8);
}

function tradeBalancePct(userGive, partnerGive) {
  const left = Number(userGive) || 0;
  const right = Number(partnerGive) || 0;
  const total = Math.max(left + right, 1);
  const diff = Math.abs(left - right) / total;
  if (diff <= 0.08) return 50;
  if (left > right) return clamp(50 + diff * 100, 55, 95);
  return clamp(50 - diff * 100, 5, 45);
}

function gmInterestPct(evaluation, partnerTeamId) {
  const raw = Number(evaluation?.interest_level?.[partnerTeamId]);
  if (Number.isFinite(raw)) return clamp(Math.round(raw * 100), 0, 100);
  const label = gmInterestQualitative(evaluation, partnerTeamId);
  if (label === "High") return 78;
  if (label === "Medium") return 52;
  if (label === "Low") return 24;
  return 0;
}

function tradeReviewReasonSummary(evaluation) {
  const reasons = getEvaluationReasons(evaluation);
  const text = reasons.map((r) => `${r.tag || ""} ${r.text || ""}`).join(" ").toLowerCase();
  if (!evaluation) return "Awaiting result.";
  if (evaluation.accepted && evaluation.can_execute) return "Deal can execute.";
  if (text.includes("cap")) return "Cap does not fit.";
  if (text.includes("clause") || text.includes("ntc") || text.includes("nmc")) return "Clause blocks player.";
  if (text.includes("pick")) return "Pick ownership issue.";
  if (text.includes("roster") || text.includes("slot")) return "Roster limit failed.";
  if (text.includes("value") || text.includes("sweetener") || evaluation.accepted === false) return "Need better return.";
  return "Trade blocked.";
}

function partnerWantChips(partnerTeam, evaluation) {
  const chips = [];
  safeArray(evaluation?.immersion?.partner_needs).forEach((n) => chips.push(n));
  safeArray(partnerTeam?.needsSummary?.needs_short).forEach((n) => chips.push(n));
  safeArray(partnerTeam?.needsSummary?.values).forEach((n) => chips.push(n));
  safeArray(partnerTeam?.needsSummary?.shopping).forEach((n) => chips.push(n));
  return [...new Set(chips)]
    .map((x) => String(x).toUpperCase().replace(/[^A-Z0-9 ]/g, "").trim())
    .filter(Boolean)
    .slice(0, 4);
}

function partnerUntouchableChips(meta, partnerTeamId) {
  return partnerProtectionLists(meta, partnerTeamId).displayNames;
}

/** Soft = high-end core (AI may reject). Hard = legally/unavailable (cannot propose). */
function partnerProtectionLists(meta, partnerTeamId) {
  const players = safeArray(meta?.players?.[partnerTeamId]);
  const soft = [];
  const hard = [];
  players.forEach((p) => {
    const ovr = Number(p.ovr) || 0;
    const tier = String(assetValueLabel(p) || "").toUpperCase();
    const clause = String(p.protection || p.clauseLabel || "").toUpperCase();
    const kind = clauseProtectionKind(clause);
    const isNmc = kind === "NMC";
    const needsNtcWaive = !p.ntcWaived && kind === "NTC";
    const mntcHard = !p.ntcWaived && kind === "M-NTC" && p.canTradeToPartner === false;
    const unavailable =
      p.tradeable === false &&
      !needsNtcWaive && // waived path flips tradeable later; NTC without waive is hard via needsNtcWaive
      Boolean(p.tradeBlockReason || isNmc);

    const hardHit = (isNmc && !p.ntcWaived) || needsNtcWaive || mntcHard || unavailable;
    const softHit =
      !hardHit &&
      (ovr >= 88 ||
        (Number(p.age) <= 24 && ovr >= 82) ||
        tier.includes("FRANCHISE") ||
        tier.includes("ELITE"));

    if (hardHit) hard.push(p);
    else if (softHit) soft.push(p);
  });
  const byOvr = (a, b) => (Number(b.ovr) || 0) - (Number(a.ovr) || 0);
  hard.sort(byOvr);
  soft.sort(byOvr);
  const hardNames = hard.slice(0, 6).map((p) => p.name);
  const softNames = soft.slice(0, 6).map((p) => p.name);
  return {
    hardNames,
    softNames,
    displayNames: [...hardNames, ...softNames].slice(0, 6),
  };
}

function partnerHardProtectedConflict(partnerOutgoing, hardNames) {
  const blocked = new Set(safeArray(hardNames).map((n) => String(n).toLowerCase()));
  return safeArray(partnerOutgoing)
    .filter((a) => a?.type === "player" && blocked.has(String(a.name).toLowerCase()))
    .map((a) => a.name);
}

function partnerSoftProtectedConflict(partnerOutgoing, softNames) {
  const flagged = new Set(safeArray(softNames).map((n) => String(n).toLowerCase()));
  return safeArray(partnerOutgoing)
    .filter((a) => a?.type === "player" && flagged.has(String(a.name).toLowerCase()))
    .map((a) => a.name);
}


function gmReviewShort(evaluation, partnerTeamId) {
  const raw = gmInterestQualitative(evaluation, partnerTeamId);
  if (raw === "High") return "HIGH";
  if (raw === "Medium") return "MED";
  if (raw === "Low") return "LOW";
  return "—";
}

function fansReviewLabel(fanMeter) {
  const label = fanMeter?.heatLabel || fanHeatLabelFromHeat(fanMeter?.heat ?? (100 - Number(fanMeter?.score ?? fanMeter)));
  return String(label || "—").toUpperCase();
}

function fansReviewTone(fanMeter) {
  const heat = Number(fanMeter?.heat ?? (100 - Number(fanMeter?.score ?? fanMeter))) || 0;
  if (heat >= 55) return "bad";
  if (heat >= 30) return "warn";
  return "good";
}



function reviewReasonChips(evaluation) {
  const chips = [];
  const reasons = getEvaluationReasons(evaluation);
  const text = reasons.map((r) => `${r.tag || ""} ${r.text || ""}`).join(" ").toLowerCase();
  if (text.includes("cap")) chips.push("CAP");
  if (text.includes("clause") || text.includes("ntc") || text.includes("nmc")) chips.push("CLAUSE");
  if (text.includes("pick")) chips.push("PICK");
  if (text.includes("value")) chips.push("VALUE");
  if (text.includes("star")) chips.push("STAR");
  safeArray(evaluation?.warnings).forEach((w) => {
    if (String(w).toLowerCase().includes("fan")) chips.push("FANS");
  });
  return [...new Set(chips)].slice(0, 3);
}




function sortPoolByValue(list) {
  return [...safeArray(list)].sort(compareAssetsByTradeValue);
}

function pickRangeDisplay(pick) {
  const r = String(pick?.projectedRange || pick?.projected_range || "").trim().toUpperCase();
  if (!r || r === "UNKNOWN" || r === "?") return null;
  return r;
}

function pickOutlookLabel(pick) {
  const range = pickRangeDisplay(pick);
  if (range === "LOTTERY") return "Lottery upside";
  if (range === "TOP 10") return "Top-10 range";
  if (range === "MID") return "Middle of round";
  if (range === "LATE") return "Late first";
  if (range === "CONTENDER") return "Contender slot";
  return "Draft capital";
}

function groupPicksByDraftYear(picks) {
  const byYear = {};
  safeArray(picks).forEach((pick) => {
    const year = Number(pick.year) || 0;
    if (!byYear[year]) byYear[year] = [];
    byYear[year].push(pick);
  });

  return Object.keys(byYear)
    .map(Number)
    .sort((a, b) => a - b)
    .map((year) => {
      const yearPicks = [...byYear[year]].sort((a, b) => {
        const rd = (Number(a.round) || 0) - (Number(b.round) || 0);
        if (rd !== 0) return rd;
        return assetSortValue({ ...b, type: "pick" }) - assetSortValue({ ...a, type: "pick" });
      });
      return { year, count: yearPicks.length, picks: yearPicks };
    });
}

function PickValueMeter({ item, showLabel = true, className = "" }) {
  const valueItem = {
    tradeValue: item?.tradeValue ?? item?.value_hint,
    valueTier: item?.valueTier,
  };
  const pct = assetValuePct(valueItem);
  const tierClass = assetValueTierClass(valueItem);
  return (
    <div className={`trade-pick-value-meter ${tierClass} ${className}`.trim()}>
      {showLabel && <span className="trade-pick-value-label">TRADE VALUE</span>}
      <div className="trade-pick-value-track" aria-hidden="true">
        <div className="trade-pick-value-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function DraftPickYearSection({
  group,
  side,
  teamId,
  teamLookup,
  teamLookupByAbbr,
  usedIds,
  onDragStart,
  onQuickAdd,
  onAssetClick,
  peakValue = null,
}) {
  return (
    <>
      <div className="kd-year">
        <span>{group.year} Draft</span>
        <small>{group.count} pick{group.count === 1 ? "" : "s"}</small>
      </div>
      {group.picks.map((pick) => (
        <AssetPoolRow
          key={pick.id}
          item={pick}
          side={side}
          teamId={teamId}
          teamLookup={teamLookup}
          teamLookupByAbbr={teamLookupByAbbr}
          usedIds={usedIds}
          onDragStart={onDragStart}
          onQuickAdd={onQuickAdd}
          onAssetClick={onAssetClick}
          peakValue={peakValue}
        />
      ))}
    </>
  );
}

function PlayerValueFocus({ item, peakValue = null }) {
  const tvRaw =
    item?.type === "pick"
      ? poolPickValueScore(item)
      : poolPlayerValueScore(item);
  const tv = Number.isFinite(Number(tvRaw)) ? Number(tvRaw) : null;
  const pct = tradeValueBarPct(tv || 0, peakValue);

  const tier = valueTierFromScore(tv ?? 0).toLowerCase().replace(/\s+/g, "-");
  const isPick = item?.type === "pick";

  return (
    <div className={`trade-player-value-focus value-${tier} ${isPick ? "is-pick-value" : ""}`.trim()}>
      <div className="trade-player-value-head">
        <span>TRADE VALUE</span>
        <strong>{tv != null ? tv.toFixed(1) : "—"}</strong>
      </div>
      <div className="trade-player-value-track" aria-hidden="true">
        <div className="trade-player-value-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

// Quick picks for retained salary, up to whatever the league rule allows.
function retentionChoices(maxPct) {
  const max = Number.isFinite(Number(maxPct)) && Number(maxPct) > 0 ? Math.round(Number(maxPct)) : 50;
  return [...new Set([0, 25, 50, max])].filter((p) => p <= max).sort((a, b) => a - b);
}

// Big values read as whole numbers; small ones keep a decimal so depth pieces stay distinct.
function formatDeskValue(v) {
  const n = Number(v);
  if (v == null || !Number.isFinite(n)) return "—";
  return Math.abs(n) >= 100 ? Math.round(n).toLocaleString("en-US") : n.toFixed(1);
}

function AssetPoolRow({
  item,
  side,
  teamId,
  teamLookup,
  teamLookupByAbbr,
  usedIds,
  onDragStart,
  onQuickAdd,
  onAssetClick,
  peakValue = null,
  iceholeThread = null,
  onOpenIcehole = null,
}) {
  const key = `${item.type}-${item.id}`;
  const used = usedIds.has(key);
  const isAhlProspect = item.type === "prospect" && item.tradeable === false;
  const blocked = item.tradeable === false && !protectionOf(item);
  const affiliateLevel = String(item.orgLevel || item.assignment_level || "").toLowerCase();
  const isAffiliate = affiliateLevel === "ahl" || affiliateLevel === "echl";
  const clauseUpper = String(item.protection || item.clauseLabel || "").toUpperCase();
  const ntcLocked = Boolean(protectionOf(item));
  const draggable = !used && !blocked;
  const originalTeamId = String(item?.original_team_id || "");
  const originalTeamById = teamLookup?.[originalTeamId] || null;
  const pickOrigAbbr =
    normalizeNhlAbbr(item?.original_team_id) ||
    normalizeNhlAbbr(item?.originalTeamAbbr) ||
    normalizeNhlAbbr(originalTeamById?.abbr) ||
    "";
  const originalTeam = originalTeamById || (pickOrigAbbr ? teamLookupByAbbr?.[pickOrigAbbr] || null : null);
  const pickOrigLogo = resolveFranchiseTeamLogo(
    {
      team_id: originalTeam?.id ?? item?.original_team_id,
      id: originalTeam?.id ?? item?.original_team_id,
      name: originalTeam?.name || pickOrigAbbr,
      abbr: originalTeam?.abbr || pickOrigAbbr,
    },
    originalTeam?.name || pickOrigAbbr,
  );
  const blockTitle =
    item.ntcWaived
      ? "Clause waived — slightly reduced trade value"
      : item.tradeBlockReason ||
        (isAhlProspect || (isAffiliate && blocked)
          ? "Affiliate without NHL SPC"
          : blocked
            ? "Not tradeable"
            : "");

  const handleClick = (e) => {
    if (e.detail > 1) return;
    if (used || blocked || isAhlProspect) {
      onAssetClick?.(item, side, teamId);
      return;
    }
    onQuickAdd?.(item);
  };

  const statusPill = used ? (
    <span className="trade-pool-status-pill in-deal">IN DEAL</span>
  ) : item.ntcWaived && !ntcLocked ? (
    <span className="trade-pool-status-pill waived" title={blockTitle}>
      WAIVED
    </span>
  ) : ntcLocked ? (
    <span
      className="trade-pool-status-pill locked"
      title={
        /M-NTC/.test(clauseUpper) && !/NMC/.test(clauseUpper)
          ? `${blockTitle ? `${blockTitle} — ` : ""}Add to check his approved destinations`
          : `${blockTitle ? `${blockTitle} — ` : ""}Add to the draft to discuss this destination`
      }
    >
      {/NMC/.test(clauseUpper) ? "NMC" : /M-NTC/.test(clauseUpper) ? "M-NTC" : "NTC"}
    </span>
  ) : item.conductTradeRestricted ? (
    <span className="trade-pool-status-pill locked" title={blockTitle || "Restricted trade market after conduct matter"}>
      CONDUCT
    </span>
  ) : blocked || isAhlProspect ? (
    <span className="trade-pool-status-pill locked" title={blockTitle}>
      LOCKED
    </span>
  ) : isAffiliate ? (
    <span className="trade-pool-status-pill" title="NHL SPC — tradeable from affiliate">
      {affiliateLevel.toUpperCase()}
    </span>
  ) : rightsInfo(item) ? (
    <span className={`trade-pool-status-pill rights rights--${rightsInfo(item).kind}`} title={rightsInfo(item).title}>
      {rightsInfo(item).pill}
    </span>
  ) : item.isDraftRights ? (
    <span className="trade-pool-status-pill" title="Unsigned draft rights — tradeable">
      DRAFT RIGHTS
    </span>
  ) : null;

  const seasonLine =
    item.type !== "pick" && (item.gp != null || item.pts != null)
      ? [
          item.gp != null ? `${item.gp} GP` : null,
          posGroupOf(item.pos || item.position) !== "G" && (item.g != null || item.a != null || item.pts != null)
            ? `${Number(item.g) || 0}G ${Number(item.a) || 0}A ${Number(item.pts) || 0}P`
            : null,
        ]
          .filter(Boolean)
          .join(" · ")
      : "";
  const valueRaw = item.type === "pick" ? poolPickValueScore(item) : poolPlayerValueScore(item);
  const valueNum = Number.isFinite(Number(valueRaw)) ? Number(valueRaw) : null;
  const valuePct = tradeValueBarPct(valueNum || 0, peakValue);
  const ovrText = item.type === "pick" ? "" : displayOvr(item);
  const ovrChange = ovrText.split(" ")[1] || "";
  const ovrNum = parseInt(ovrText, 10) || 0;
  const ovrTier = ovrNum >= 90 ? "s" : ovrNum >= 84 ? "a" : ovrNum >= 78 ? "b" : ovrNum ? "c" : "u";
  const termRaw = formatPlayerTermLabel(item);
  const termYears = /^(\d+)Y$/.exec(termRaw);
  const termText = termYears ? `${termYears[1]} YR${termYears[1] === "1" ? "" : "S"}` : termRaw;
  const termTone = rightsInfo(item)
    ? "rights"
    : termYears ? (Number(termYears[1]) <= 1 ? "expiring" : Number(termYears[1]) >= 5 ? "long" : "mid") : "free";

  return (
    <div
      className={`kd-row kd-row--${item.type || "player"}${used ? " is-used" : ""}${isAhlProspect || blocked ? " is-locked" : ""}`}
      draggable={draggable}
      onDragStart={draggable ? (e) => onDragStart(e, item, "pool") : undefined}
      onDoubleClick={() => draggable && onQuickAdd(item)}
      onClick={handleClick}
      title={used ? "Already in the deal" : blockTitle || "Click to add · drag into a slot"}
    >
      {item.type === "pick" ? (
        <>
          <span className="kd-pick-ticket" aria-hidden="true">
            <b>{item.overall_pick ? `#${item.overall_pick}` : roundLabel(item.round)}</b>
            <i>{item.year}</i>
          </span>
          <span className="kd-row-main">
            <b className="kd-row-name">{pickTitle(item, " round")}</b>
            <span className="kd-row-meta">
              {pickOrigLogo ? <img className="kd-pick-logo" src={pickOrigLogo} alt="" /> : null}
              <span>{pickOrigAbbr && String(originalTeam?.id || "") !== String(teamId) ? `via ${pickOrigAbbr}` : "Own pick"}</span>
              {pickOutlookLabel(item) ? <span className="kd-term tone-mid">{pickOutlookLabel(item)}</span> : null}
              {statusPill ? <span className="kd-row-tag">{statusPill}</span> : null}
            </span>
          </span>
          <span className="kd-row-value" title="Trade value">
            <em>VALUE</em>
            <b>{formatDeskValue(valueNum)}</b>
            <i><s style={{ width: `${valuePct}%` }} /></i>
          </span>
        </>
      ) : (
        <>
          <span className="kd-row-face">
            <PlayerHeadshot
              player={ensurePlayerHeadshotFields({ ...item, position: item.pos })}
              size="sm"
              className="kd-face"
              flag={null}
              number={null}
            />
            <TradeFlagBadge player={item} size="sm" />
          </span>
          <span className="kd-row-main">
            <b className="kd-row-name">
              <span className="kd-row-nm">{item.name}</span>
              {statusPill ? <span className="kd-row-tag">{statusPill}</span> : null}
              {iceholeThread ? (
                <button
                  type="button"
                  className="kd-buzz"
                  title={String(iceholeThread.title || "IceHole trade rumor thread")}
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpenIcehole?.(iceholeThread);
                  }}
                >
                  BUZZ
                </button>
              ) : null}
            </b>
            <span className="kd-row-meta">
              <i className="kd-pos">{item.pos || "—"}</i>
              <span>{Number(item.age) ? `Age ${item.age}` : "—"}</span>
              <span className="kd-cap">{formatPlayerCapLabel(item)}</span>
              <span className={`kd-term tone-${termTone}`} title={rightsInfo(item)?.title || "Contract years remaining"}>{termText}</span>
              {rightsInfo(item)?.via ? (
                <span className="kd-via" title="Rights acquired by trade">
                  via {normalizeNhlAbbr(rightsInfo(item).via) || normalizeNhlAbbr(teamLookup?.[String(rightsInfo(item).via)]?.abbr) || "trade"}
                </span>
              ) : null}
            </span>
            {seasonLine ? <span className="kd-row-season">{seasonLine}</span> : null}
          </span>
          <span className={`kd-ovr tier-${ovrTier}`} title="Overall">
            <em>OVR</em>
            <b>{ovrText.split(" ")[0]}</b>
            {ovrChange ? <i className={`ovr-change ${ovrChange[0] === "+" ? "is-up" : "is-down"}`}>{ovrChange}</i> : null}
          </span>
          {showPotFor(item) ? (
            <span className="kd-pot" title={potShown(item).title}>
              <em>POT</em>
              <b>{potShown(item).text}</b>
            </span>
          ) : null}
          <span className="kd-row-value" title="Trade value">
            <em>VALUE</em>
            <b>{formatDeskValue(valueNum)}</b>
            <i><s style={{ width: `${valuePct}%` }} /></i>
          </span>
        </>
      )}
    </div>
  );
}

// ---------- shared player filters (roster pools + league search)
const POOL_FILTER_DEFAULT = { ovrMin: "", ovrMax: "", ageMin: "", ageMax: "", capMin: "", capMax: "", term: "any", hideBlocked: false, hideInjured: false };

function poolFilterCount(f) {
  return ["ovrMin", "ovrMax", "ageMin", "ageMax", "capMin", "capMax"].filter((k) => String(f[k] ?? "") !== "").length
    + (f.term !== "any" ? 1 : 0) + (f.hideBlocked ? 1 : 0) + (f.hideInjured ? 1 : 0);
}

function poolFilterPass(r, f) {
  const n = (v) => (String(v ?? "") === "" ? null : Number(v));
  const ovr = parseInt(displayOvr(r), 10) || Number(r.ovr) || 0;
  const age = Number(r.age) || 0;
  const cap = Number(r.capHit) || 0;
  const yrs = Number(r.years) || 0;
  if (n(f.ovrMin) != null && ovr < n(f.ovrMin)) return false;
  if (n(f.ovrMax) != null && ovr > n(f.ovrMax)) return false;
  if (n(f.ageMin) != null && age < n(f.ageMin)) return false;
  if (n(f.ageMax) != null && age > n(f.ageMax)) return false;
  if (n(f.capMin) != null && cap < n(f.capMin)) return false;
  if (n(f.capMax) != null && cap > n(f.capMax)) return false;
  if (f.term === "expiring" && !(yrs <= 1)) return false;
  if (f.term === "short" && !(yrs >= 2 && yrs <= 3)) return false;
  if (f.term === "long" && !(yrs >= 4)) return false;
  if (f.term === "elc" && !/entry|elc/i.test(String(r.contractType || ""))) return false;
  if (f.hideBlocked && r.tradeable === false) return false;
  if (f.hideInjured && r.is_injured) return false;
  return true;
}

function PoolFilterBar({ value, onChange, compact = false }) {
  const set = (k) => (e) => onChange({ ...value, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  const num = (k, ph, step = 1) => <input type="number" inputMode="decimal" step={step} min="0" placeholder={ph} value={value[k]} onChange={set(k)} aria-label={ph} />;
  return (
    <div className={`kd-pf${compact ? " is-compact" : ""}`}>
      <label><em>OVR</em>{num("ovrMin", "min")}<i>–</i>{num("ovrMax", "max")}</label>
      <label><em>Age</em>{num("ageMin", "min")}<i>–</i>{num("ageMax", "max")}</label>
      <label><em>Cap $M</em>{num("capMin", "min", 0.25)}<i>–</i>{num("capMax", "max", 0.25)}</label>
      <label><em>Contract</em>
        <select value={value.term} onChange={set("term")}>
          <option value="any">Any</option><option value="expiring">Expiring / rental</option>
          <option value="short">2–3 years</option><option value="long">4+ years</option><option value="elc">Entry-level</option>
        </select>
      </label>
      <label className="kd-pf-check"><input type="checkbox" checked={value.hideBlocked} onChange={set("hideBlocked")} />Tradeable only</label>
      <label className="kd-pf-check"><input type="checkbox" checked={value.hideInjured} onChange={set("hideInjured")} />Healthy only</label>
      {poolFilterCount(value) ? <button type="button" className="kd-pf-clear" onClick={() => onChange(POOL_FILTER_DEFAULT)}>Clear</button> : null}
    </div>
  );
}

function AssetPool({
  teamId,
  side,
  meta,
  usedIds,
  onDragStart,
  onQuickAdd,
  onAssetClick,
  iceholeByPlayerId = null,
  onOpenIcehole = null,
}) {
  const players = safeArray(meta?.players?.[teamId]);
  const affiliates = safeArray(meta?.affiliates?.[teamId]);
  const picks = safeArray(meta?.picks?.[teamId]);
  const prospects = safeArray(meta?.prospects?.[teamId]);
  const teamLookup = useMemo(
    () => Object.fromEntries(safeArray(meta?.teams).map((t) => [String(t.id), t])),
    [meta?.teams],
  );
  const teamLookupByAbbr = useMemo(
    () =>
      Object.fromEntries(
        safeArray(meta?.teams)
          .map((t) => [normalizeNhlAbbr(t?.abbr || t?.id || ""), t])
          .filter(([abbr]) => Boolean(abbr)),
      ),
    [meta?.teams],
  );

  const rosterRows = useMemo(() => {
    const byId = new Map();
    const levelRank = (level) => {
      const org = String(level || "").toLowerCase();
      if (org === "nhl") return 3;
      if (org === "ahl" || org === "echl") return 2;
      return 1;
    };
    const push = (p, fallbackType, levelHint) => {
      const id = String(p?.id || p?.player_id || "");
      if (!id) return;
      const orgLevel = String(p?.orgLevel || p?.assignment_level || levelHint || "nhl").toLowerCase();
      const existing = byId.get(id);
      const rank = levelRank(orgLevel);
      const existingRank = existing ? levelRank(existing.orgLevel) : 0;
      if (existing && existingRank >= rank) return;
      byId.set(id, {
        ...p,
        type: p.type || fallbackType,
        orgLevel: p.orgLevel || p.assignment_level || levelHint || "nhl",
      });
    };
    players.forEach((p) => push(p, "player", "nhl"));
    affiliates.forEach((p) =>
      push(p, p.type || "player", String(p.orgLevel || p.assignment_level || "ahl").toLowerCase()),
    );
    prospects.forEach((p) => push(p, p.type || "prospect", "youth"));
    return sortPoolByValue(Array.from(byId.values()));
  }, [players, affiliates, prospects]);

  const rosterPeak = useMemo(() => {
    let peak = 1;
    for (const row of rosterRows) {
      const score = poolPlayerValueScore(row);
      if (score > peak) peak = score;
    }
    return peak;
  }, [rosterRows]);

  const pickYearGroups = useMemo(
    () => groupPicksByDraftYear(picks.map((p) => ({ ...p, type: "pick" }))),
    [picks],
  );

  const picksPeak = useMemo(() => {
    let peak = 1;
    for (const p of picks) {
      const score = poolPickValueScore(p);
      if (score > peak) peak = score;
    }
    return peak;
  }, [picks]);

  const [filter, setFilter] = useState("ALL");
  const [sortKey, setSortKey] = useState("value");
  const [sortAsc, setSortAsc] = useState(false);
  const [query, setQuery] = useState("");
  const [showFilters, setShowFilters] = useState(false);
  const [pf, setPf] = useState(POOL_FILTER_DEFAULT);
  const activeFilters = poolFilterCount(pf);
  const shownRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    let rows = rosterRows.filter((r) => {
      const pos = String(r.pos || r.position || "").toUpperCase();
      if (filter === "F" && !/^(C|LW|RW|F|W)$/.test(pos)) return false;
      if (filter === "D" && pos !== "D") return false;
      if (filter === "G" && pos !== "G") return false;
      if (filter === "PROS" && !(r.type === "prospect" || String(r.orgLevel || "").toLowerCase() !== "nhl")) return false;
      if (q && !String(r.name || "").toLowerCase().includes(q)) return false;
      return poolFilterPass(r, pf);
    });
    const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : -1);
    const by = {
      value: (r) => num(poolPlayerValueScore(r)),
      ovr: (r) => num(parseInt(displayOvr(r), 10)),
      pts: (r) => num(r.pts),
      cap: (r) => num(r.capHit),
      term: (r) => num(r.years),
      age: (r) => -num(r.age),
    }[sortKey];
    if (by && (sortKey !== "value" || sortAsc)) rows = [...rows].sort((a, b) => (sortAsc ? by(a) - by(b) : by(b) - by(a)));
    return rows;
  }, [rosterRows, filter, sortKey, sortAsc, query, pf]);

  const chips = [
    ["ALL", "All", rosterRows.length],
    ["F", "F", null],
    ["D", "D", null],
    ["G", "G", null],
    ["PROS", "Minors", null],
    ["PICKS", "Picks", picks.length],
  ];
  const showingPicks = filter === "PICKS";

  return (
    <div className="kd-pool">
      <div className="kd-pool-tools">
        <div className="kd-chips" role="tablist">
          {chips.map(([key, label, count]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={filter === key}
              className={`kd-chip${filter === key ? " is-on" : ""}`}
              onClick={() => setFilter(key)}
            >
              {label}
              {count != null ? <small>{count}</small> : null}
            </button>
          ))}
        </div>
        {!showingPicks ? (
          <div className="kd-pool-search">
            <input
              type="search"
              placeholder="Find a player"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <select value={sortKey} onChange={(e) => setSortKey(e.target.value)} aria-label="Sort roster">
              <option value="value">Sort: Value</option>
              <option value="ovr">Sort: OVR</option>
              <option value="pts">Sort: Points</option>
              <option value="cap">Sort: Cap hit</option>
              <option value="term">Sort: Term</option>
              <option value="age">Sort: Youngest</option>
            </select>
            <button type="button" className="kd-pool-dir" onClick={() => setSortAsc((v) => !v)} title={sortAsc ? "Lowest first" : "Highest first"} aria-label="Flip sort order">{sortAsc ? "▲" : "▼"}</button>
            <button type="button" className={`kd-pool-ftoggle${showFilters || activeFilters ? " is-on" : ""}`} onClick={() => setShowFilters((v) => !v)} aria-expanded={showFilters}>
              Filters{activeFilters ? <small>{activeFilters}</small> : null}
            </button>
          </div>
        ) : null}
        {!showingPicks && showFilters ? <PoolFilterBar value={pf} onChange={setPf} /> : null}
      </div>
      <div className="kd-pool-list">
        {showingPicks ? (
          pickYearGroups.length ? (
            pickYearGroups.map((group) => (
              <DraftPickYearSection
                key={group.year}
                group={group}
                side={side}
                teamId={teamId}
                teamLookup={teamLookup}
                teamLookupByAbbr={teamLookupByAbbr}
                usedIds={usedIds}
                onDragStart={onDragStart}
                onQuickAdd={onQuickAdd}
                onAssetClick={onAssetClick}
                peakValue={picksPeak}
              />
            ))
          ) : (
            <div className="kd-empty">No tradeable picks on file.</div>
          )
        ) : shownRows.length ? (
          shownRows.map((item) => (
            <AssetPoolRow
              key={`${item.type}-${item.id}-${item.orgLevel || "nhl"}`}
              item={item}
              side={side}
              teamId={teamId}
              teamLookup={teamLookup}
              teamLookupByAbbr={teamLookupByAbbr}
              usedIds={usedIds}
              onDragStart={onDragStart}
              onQuickAdd={onQuickAdd}
              onAssetClick={onAssetClick}
              peakValue={rosterPeak}
              iceholeThread={iceholeByPlayerId?.get?.(String(item.id || item.player_id || "")) || null}
              onOpenIcehole={onOpenIcehole}
            />
          ))
        ) : (
          <div className="kd-empty">{query ? "Nobody by that name." : "No players here."}</div>
        )}
      </div>
    </div>
  );
}

function FanReactionBadge({ score, compact = true }) {
  const s = Number(score) || 0;
  const label = fanReactionShortLabel(s);
  const tone = s >= 70 ? "high" : s < 40 ? "low" : "mid";
  if (compact) {
    return (
      <span className={`trade-fan-badge trade-fan-badge-${tone}`} title={`Fans: ${fanReactionCategory(s)} (${s}%)`}>
        Fans: {label}
      </span>
    );
  }
  return (
    <div className={`trade-fan-meter trade-fan-meter-${tone}`}>
      <div className="trade-fan-meter-head">
        <span>Fan Pulse</span>
        <strong>{s}%</strong>
      </div>
      <div className="trade-fan-meter-track">
        <div style={{ width: `${s}%` }} />
      </div>
      <span className="trade-fan-meter-label">{fanReactionCategory(s)}</span>
    </div>
  );
}

// Fan backlash meter — reflects backend fan_reaction when available.
function FanVitriolMeter({ fanData, score, hasAssets, compact = false }) {
  const data = fanData || {};
  const safeScore = Number.isFinite(Number(data.score ?? score)) ? Number(data.score ?? score) : 50;
  const vitriol = hasAssets
    ? Number.isFinite(Number(data.heat))
      ? Number(data.heat)
      : clamp(100 - safeScore, 0, 100)
    : 0;
  const label = hasAssets ? (data.heatLabel || fanHeatLabelFromHeat(vitriol)) : "—";
  let tone = "low";
  if (vitriol >= 75) tone = "high";
  else if (vitriol >= 55) tone = "mid";
  else if (vitriol >= 30) tone = "warn";
  const factors = compact ? [] : safeArray(data.factors).slice(0, 2);

  return (
    <div className={`trade-fan-vitriol trade-fan-vitriol-${tone} ${compact ? "is-compact" : ""}`.trim()}>
      <div className="trade-fan-vitriol-head">
        <span>FAN HEAT</span>
        <strong>{label}</strong>
      </div>
      <div className="trade-fan-vitriol-track" aria-hidden="true">
        <div className="trade-fan-vitriol-fill" style={{ width: `${vitriol}%` }} />
      </div>
      {factors.length > 0 ? <FanReasonChips factors={factors} /> : null}
    </div>
  );
}


function tradeValueComparisonLabel(userGive, partnerGive, partnerAbbr) {
  const left = Number(userGive) || 0;
  const right = Number(partnerGive) || 0;

  // The panel header already states the deal state; the spine labels what the
  // two bars measure so the same words are not printed twice.
  if (left <= 0 && right <= 0) {
    return {
      headline: "TRADE VALUE",
      leftLabel: "—",
      rightLabel: "—",
      leftTone: "neutral",
      rightTone: "neutral",
    };
  }

  if (left <= 0 || right <= 0) {
    return {
      headline: "TRADE VALUE",
      leftLabel: left > 0 ? left.toFixed(1) : "—",
      rightLabel: right > 0 ? right.toFixed(1) : "—",
      leftTone: "neutral",
      rightTone: "neutral",
    };
  }

  if (packageBalanceIsEven(left, right)) {
    return {
      headline: "EVEN",
      leftLabel: left.toFixed(1),
      rightLabel: right.toFixed(1),
      leftTone: "even",
      rightTone: "even",
    };
  }

  if (left > right) {
    return {
      headline: "YOU PAY MORE",
      leftLabel: left.toFixed(1),
      rightLabel: right.toFixed(1),
      leftTone: "higher",
      rightTone: "lower",
    };
  }

  return {
    headline: partnerAbbr ? `${partnerAbbr} PAYS MORE` : "THEY PAY MORE",
    leftLabel: left.toFixed(1),
    rightLabel: right.toFixed(1),
    leftTone: "lower",
    rightTone: "higher",
  };
}

function FacingTradeValueBars({
  userGive,
  partnerGive,
  userGivePct,
  partnerGivePct,
  partnerAbbr,
  hasAssets,
}) {
  const comparison = tradeValueComparisonLabel(userGive, partnerGive, partnerAbbr);
  const leftWidth = hasAssets ? userGivePct : 0;
  const rightWidth = hasAssets ? partnerGivePct : 0;
  const net = (Number(partnerGive) || 0) - (Number(userGive) || 0);
  const gap = Math.abs((Number(userGive) || 0) - (Number(partnerGive) || 0));
  const showMeta = hasAssets && ((Number(userGive) || 0) > 0 || (Number(partnerGive) || 0) > 0);

  return (
    <div className="trade-clear-value">
      <div className="trade-clear-value-head">
        <span>YOU SEND</span>
        <strong>{comparison.headline}</strong>
        <span>{partnerAbbr || "THEY"} SENDS</span>
      </div>

      <div className="trade-clear-value-body">
        <div className={`trade-clear-side trade-clear-left ${comparison.leftTone}`}>
          <div className="trade-clear-side-label">
            <span>YOU</span>
            <strong>Trade Value {comparison.leftLabel}</strong>
          </div>
          <div className="trade-clear-track">
            <div
              className="trade-clear-fill trade-clear-fill-left"
              style={{ width: `${leftWidth}%` }}
            />
          </div>
        </div>

        <div className={`trade-clear-side trade-clear-right ${comparison.rightTone}`}>
          <div className="trade-clear-side-label">
            <span>{partnerAbbr || "THEY"}</span>
            <strong>Trade Value {comparison.rightLabel}</strong>
          </div>
          <div className="trade-clear-track">
            <div
              className="trade-clear-fill trade-clear-fill-right"
              style={{ width: `${rightWidth}%` }}
            />
          </div>
        </div>
      </div>

      {showMeta ? (
        <div className="trade-clear-value-meta">
          Net {net >= 0 ? "+" : "−"}
          {Math.abs(net).toFixed(1)} · Gap {gap.toFixed(1)}
        </div>
      ) : null}
    </div>
  );
}

function DynamicTradeAnalysis({
  partnerAbbr,
  hasProposed,
  evaluation,
  userOutgoing,
  partnerOutgoing,
  fanMeter,
  fanData,
  onReviewClick,
  blockDetail = null,
  userTeamId = "",
  partnerId = "",
  quote = null,
}) {
  const { userGive, partnerGive } = hasProposed && evaluation
    ? packageValuesFromEvaluation(evaluation, userOutgoing, partnerOutgoing)
    : quote
      ? packageValuesFromEvaluation(quote, userOutgoing, partnerOutgoing)
      : {
        userGive: Math.round(packageDisplayValue(userOutgoing) * 10) / 10,
        partnerGive: Math.round(packageDisplayValue(partnerOutgoing) * 10) / 10,
      };
  const peak = Math.max(userGive, partnerGive, 1);
  const userGivePct = packageVisualPct(userGive, peak);
  const partnerGivePct = packageVisualPct(partnerGive, peak);
  const bothSides = userOutgoing.length > 0 && partnerOutgoing.length > 0;
  const hasAnyAssets = userOutgoing.length > 0 || partnerOutgoing.length > 0;

  let panelHeadline = "PACKAGE BALANCE";
  if (!hasAnyAssets) panelHeadline = "BUILD DEAL";
  else if (!bothSides) panelHeadline = "ADD BOTH SIDES";

  // Desk stays lean — full cap cards live in Trade Review.
  const capLine =
    hasProposed && evaluation?.cap_impact
      ? (() => {
          const yours = evaluation.cap_impact[userTeamId];
          const theirs = evaluation.cap_impact[partnerId];
          const y = yours?.after_usable ?? yours?.projectedCapSpace;
          const t = theirs?.after_usable ?? theirs?.projectedCapSpace;
          if (y == null && t == null) return null;
          return (
            <div className="trade-desk-cap-line">
              <span>After: you {y != null ? formatMoneyM(y) : "—"}</span>
              <span>·</span>
              <span>{partnerAbbr || "Them"} {t != null ? formatMoneyM(t) : "—"}</span>
            </div>
          );
        })()
      : null;

  return (
    <section className="trade-analysis-panel trade-analysis-rink">
      <div className="trade-analysis-rink-head">
        <span className="trade-analysis-headline">
          {hasProposed ? "TRADE RESULT" : panelHeadline}
        </span>
        {hasProposed && bothSides && (
          <button
            type="button"
            className="trade-analysis-review-btn"
            onClick={() => onReviewClick?.()}
          >
            Review
          </button>
        )}
      </div>

      <FacingTradeValueBars
        userGive={userGive}
        partnerGive={partnerGive}
        userGivePct={userGivePct}
        partnerGivePct={partnerGivePct}
        partnerAbbr={partnerAbbr}
        hasAssets={bothSides}
      />

      {capLine}

      <FanVitriolMeter
        fanData={fanData || fanMeter}
        score={Number(fanMeter?.score ?? fanMeter)}
        hasAssets={hasAnyAssets}
        compact
      />
    </section>
  );
}




function AssetContextMenu({
  asset,
  side,
  teamId,
  isUserSide,
  inPackage,
  onAdd,
  onCompare,
  onDetails,
  onRemove,
  onRetain,
  onAskPrice,
  onAskNtcWaive,
  onTradeProtection,
  onClose,
}) {
  if (!asset) return null;
  const isPick = asset.type === "pick";
  const clauseWord = protectionOf(asset);
  const canAskWaive = onAskNtcWaive && inPackage;

  return (
    <div className="trade-ctx-overlay" onClick={onClose}>
      <div className="trade-ctx-menu" onClick={(e) => e.stopPropagation()}>
        {isPick ? (
          <div className="trade-ctx-head pick">
            <PickIcon round={asset.round} year={asset.year} />
            <div>
              <strong>{pickTitle(asset)}</strong>
              <span>{inferLogoAbbr(asset.original_team_id, asset.original_team_id)}</span>
            </div>
          </div>
        ) : (
          <div className="trade-ctx-head">
            <PlayerHeadshot
              player={ensurePlayerHeadshotFields({ ...asset, position: asset.pos })}
              size="md"
              flag={resolveFlagIso2(asset)}
            />
            <div>
              <strong className="trade-ctx-name-row">
                <TradeFlagBadge player={asset} size="sm" />
                <span>{asset.name}</span>
              </strong>
              <span>{asset.pos} · {displayOvr(asset)} OVR · {asset.age}Y</span>
            </div>
          </div>
        )}
        <div className="trade-ctx-stats">
          {isPick ? (
            <>
              <div className="trade-ctx-pick-meter">
                <PickValueMeter item={asset} />
              </div>
              <div><span>ORIGIN</span><strong>{asset.originalTeamAbbr || inferLogoAbbr(asset.original_team_id, asset.original_team_id)}</strong></div>
              <div><span>RANGE</span><strong>{pickRangeDisplay(asset) || "—"}</strong></div>
              <div><span>PROT</span><strong>{asset.protection || "—"}</strong></div>
            </>
          ) : (
            <>
              <div><span>CAP</span><strong>{formatPlayerCapLabel(asset)}</strong></div>
              <div><span>YEARS</span><strong>{asset.years > 0 ? asset.years : "—"}</strong></div>
              <div><span>TRADE VALUE</span><strong>{assetValueLabel(asset)}</strong></div>
              <div><span>ROLE</span><strong>{asset.role || roleFromOverall(asset.ovr, asset.pos)}</strong></div>
              <div><span>POT</span><strong>{asset.potentialScore ? `${asset.potentialScore} · ${asset.potentialGrade || ""}` : asset.potentialGrade || "—"}</strong></div>
              <div><span>CLAUSE</span><strong>{clauseTimingText(asset) || "—"}</strong></div>
            </>
          )}
        </div>
        {asset.ntcWaived ? (
          <div className="trade-ctx-block trade-ctx-waive-ok">
            {clauseWord} waived{asset.ntcWaiverReason ? ` — ${asset.ntcWaiverReason}` : ""}. Value slightly reduced.
          </div>
        ) : asset.tradeable === false ? (
          <div className="trade-ctx-block">{asset.tradeBlockReason || "Not tradeable"}</div>
        ) : null}
        {safeArray(asset.tradeRiskFlags).slice(0, 3).map((f, i) => (
          <span key={i} className="trade-ctx-risk-tag">{f}</span>
        ))}
        <div className="trade-ctx-actions">
          {!inPackage && (asset.tradeable !== false || clauseWord) && (
            <button type="button" onClick={onAdd}>Add</button>
          )}
          {canAskWaive && (
            <button type="button" className="primary" onClick={onAskNtcWaive}>
              Meet about {clauseWord}
            </button>
          )}
          {onTradeProtection && (
            <button type="button" className={canAskWaive ? "" : "primary"} onClick={onTradeProtection}>
              Ask to waive {clauseWord}
            </button>
          )}
          <button type="button" onClick={onCompare}>Compare</button>
          <button type="button" onClick={onDetails}>Details</button>
          {inPackage && <button type="button" className="danger" onClick={onRemove}>Remove</button>}
          {isUserSide && !isPick && inPackage && onRetain && (
            <button type="button" onClick={onRetain}>Retain Salary</button>
          )}
          {!isUserSide && onAskPrice && (
            <button type="button" onClick={onAskPrice}>Ask Price</button>
          )}
          <button type="button" className="ghost" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}

// Breakdown keys shown as value drivers. `talent` is the baseline, `rental` is
// folded into `market`, and `prospect_upside` / `ntc_waive` are sub-parts.
const VALUE_DRIVER_LABELS = [
  ["age", "Age"],
  ["potential", "Potential"],
  ["production", "Production"],
  ["contract", "Contract"],
  ["cap_dump", "Contract burden"],
  ["team_need", "Team need"],
  ["team_window", "Team window"],
  ["market", "Market / rental"],
  ["position", "Position"],
  ["elc", "ELC"],
  ["injury", "Injury"],
  ["risk", "Risk"],
  ["prospect_premium", "Prospect ceiling"],
  ["role_adjust", "Role / org level"],
  ["role_contract", "Pay vs role"],
];

function valueDriverStrength(abs) {
  if (abs >= 8) return "Major";
  if (abs >= 3) return "Moderate";
  return "Minor";
}

function ValueDriversPanel({ breakdown }) {
  const b = breakdown || {};
  const rows = VALUE_DRIVER_LABELS
    .map(([key, label]) => ({ key, label, v: Number(b[key]) }))
    .filter((r) => Number.isFinite(r.v) && Math.abs(r.v) >= 0.5)
    .sort((a, c) => Math.abs(c.v) - Math.abs(a.v));
  if (!rows.length) {
    return <p className="tv-empty">No value drivers reported for this asset.</p>;
  }
  const peak = Math.max(8, ...rows.map((r) => Math.abs(r.v)));
  return (
    <div className="tv-drivers">
      {rows.map((r) => {
        const pct = Math.max(6, Math.round((Math.abs(r.v) / peak) * 100));
        const up = r.v > 0;
        return (
          <div key={r.key} className={`tv-driver ${up ? "is-up" : "is-down"}`}>
            <span className="tv-driver-label">{r.label}</span>
            <div className="tv-driver-track" aria-hidden="true">
              <div className="tv-driver-half neg">{!up && <i style={{ width: `${pct}%` }} />}</div>
              <div className="tv-driver-half pos">{up && <i style={{ width: `${pct}%` }} />}</div>
            </div>
            <span className="tv-driver-tag">{valueDriverStrength(Math.abs(r.v))} {up ? "boost" : "drag"}</span>
          </div>
        );
      })}
    </div>
  );
}

function ContractMarketCard({ asset }) {
  const cap = asset.tradeCapImpact || {};
  const incoming = Number(cap.incoming_cap_m ?? asset.capHit);
  const full = Number(cap.full_cap_m);
  const fair = Number(cap.expected_cap_m);
  const retained = Number(cap.retained_pct || asset.retained_pct || 0);
  const years = Number(cap.years_remaining ?? asset.years) || 0;
  const hasFair = Number.isFinite(fair) && fair > 0 && Number.isFinite(incoming) && incoming > 0;
  const delta = hasFair ? incoming - fair : 0;
  const tone = !hasFair ? "neutral" : delta > 0.75 ? "bad" : delta < -0.75 ? "good" : "neutral";
  const verdict = !hasFair
    ? "No market comp"
    : tone === "bad"
      ? `Overpaid ${formatMoneyShort(delta)}/yr`
      : tone === "good"
        ? `Bargain ${formatMoneyShort(-delta)}/yr`
        : "Market rate";
  const scale = hasFair ? Math.max(incoming, fair) * 1.1 : 1;
  const flags = safeArray(asset.tradeContractFlags);
  return (
    <div className={`tv-card tv-contract tone-${tone}`}>
      <div className="tv-card-head">
        <span>Contract vs market</span>
        <strong>{verdict}</strong>
      </div>
      <div className="tv-contract-grid">
        <div><span>Cap hit</span><strong>{incoming > 0 ? formatMoneyShort(incoming) : formatPlayerCapLabel(asset)}</strong></div>
        <div><span>Fair AAV</span><strong>{hasFair ? formatMoneyShort(fair) : "—"}</strong></div>
        <div><span>Term</span><strong>{years > 0 ? `${years} yr${years === 1 ? "" : "s"}` : "—"}</strong></div>
        <div>
          <span>Total gap</span>
          <strong>{hasFair && years > 0 ? `${delta > 0 ? "+" : "−"}${formatMoneyShort(Math.abs(delta) * years)}` : "—"}</strong>
        </div>
      </div>
      {hasFair && (
        <div className="tv-contract-bars" aria-hidden="true">
          <div className="tv-contract-bar"><em>Paid</em><div><i className="paid" style={{ width: `${(incoming / scale) * 100}%` }} /></div></div>
          <div className="tv-contract-bar"><em>Fair</em><div><i className="fair" style={{ width: `${(fair / scale) * 100}%` }} /></div></div>
        </div>
      )}
      {retained > 0 && Number.isFinite(full) && full > 0 && (
        <p className="tv-note">{retained}% retained — full hit {formatMoneyShort(full)}</p>
      )}
      {flags.length > 0 && (
        <div className="tv-chips">
          {flags.map((f) => <span key={f} className="tv-chip">{f}</span>)}
        </div>
      )}
    </div>
  );
}

function AssetDetailDrawer({
  asset,
  tab,
  onTabChange,
  onClose,
  evaluation,
  userTeamId,
  partnerTeamId,
  partnerTeam,
  userTeam,
  userOutgoing,
  franchiseState,
  tradeMarket,
  tradeHistory,
  meta: detailMeta = null,
  intelTeamId = "",
}) {
  const detailIntel = useAssetIntel(asset, intelTeamId || asset?.teamId);
  if (!asset) return null;
  const isPick = asset.type === "pick";
  const valueItem = { tradeValue: asset.tradeValue ?? asset.value_hint, valueTier: asset.valueTier };
  const breakdown = asset.tradeBreakdown || {};
  const explainLines = sanitizeTradeExplain(asset.tradeExplain);
  const riskFlags = safeArray(asset.tradeRiskFlags);
  const fanScore = resolveFanReaction({ userTeam, userOutgoing, evaluation, franchiseState, hasProposed: Boolean(evaluation) });
  const partnerImpact = evaluation?.team_needs_impact?.[partnerTeamId];
  const needFit = partnerImpact?.strengthens?.length ? "Strong" : partnerImpact?.weakens?.length ? "Weak" : "—";
  const valueNum = roundTradeValue(valueItem.tradeValue);
  const userSlots = evaluation?.contract_slot_impact?.[userTeamId];
  const roster = evaluation?.roster_impact?.[userTeamId];
  const interest = evaluation?.interest_level?.[partnerTeamId];
  const recent = safeArray(tradeHistory).length
    ? safeArray(tradeHistory).slice(-4).reverse()
    : safeArray(tradeMarket?.recent_trades).slice(0, 4);
  const headPlayer = !isPick
    ? ensurePlayerHeadshotFields({ ...asset, position: asset.pos })
    : null;
  const handLabel = asset.handed ? String(asset.handed).charAt(0).toUpperCase() : null;
  const valueTierClass = assetValueTierClass(valueItem);

  const tabs = ["Value", "Contract", "Fit", "Fan", "Market"];

  return (
    <div className="trade-drawer-overlay trade-drawer-overlay-asset" onClick={onClose}>
      <div className="trade-drawer trade-drawer-asset" onClick={(e) => e.stopPropagation()}>
        <div className="trade-asset-detail-hero">
          <button type="button" className="trade-drawer-close trade-asset-detail-close" onClick={onClose}>×</button>
          <div className="trade-asset-hero-visual">
            {isPick ? (
              <div className="trade-asset-hero-pick">
                <PickIcon round={asset.round} year={asset.year} />
              </div>
            ) : (
              <PS1PlayerPortrait
                player={headPlayer}
                size="xl"
                className="trade-asset-hero-ps1-portrait"
                teamColors={getTeamPortraitColors(headPlayer, partnerTeam || asset)}
              />
            )}
          </div>
          <div className="trade-asset-hero-main">
            <div className="trade-asset-hero-identity">
              {!isPick && <TradeFlagBadge player={asset} size="lg" />}
              <strong>{isPick ? pickTitle(asset) : asset.name}</strong>
              <span>
                {isPick
                  ? `ORIG ${inferLogoAbbr(asset.original_team_id, asset.original_team_id)}`
                  : `${asset.pos} · ${asset.age}Y${handLabel ? ` · ${handLabel}` : ""}`}
              </span>
            </div>
            <TradeValueHero asset={asset} meta={detailMeta} intel={detailIntel} />
            <div className="trade-asset-hero-tiles">
              {!isPick && (
                <div className="trade-asset-hero-tile tile-ovr">
                  <span>OVR</span>
                  <strong>{displayOvr(asset)}</strong>
                </div>
              )}
              <div className="trade-asset-hero-tile tile-cap">
                <span>{isPick ? "PICK" : "CAP HIT"}</span>
                <strong>
                  {isPick
                    ? `${asset.year} ${roundSuffix(asset.round) || roundLabel(asset.round)}`
                    : formatPlayerCapLabel(asset)}
                </strong>
              </div>
              {!isPick && (
                <div className="trade-asset-hero-tile tile-term">
                  <span>TERM</span>
                  <strong>{asset.years > 0 ? `${asset.years}Y` : "—"}</strong>
                </div>
              )}
              <div className={`trade-asset-hero-tile tile-value ${valueTierClass}`}>
                <span>TRADE VALUE</span>
                {isPick ? (
                  <PickValueMeter item={asset} showLabel={false} className="trade-asset-hero-pick-meter" />
                ) : (
                  <>
                    <div className="tv-hero-value">
                      <strong>{valueNum != null ? valueNum.toFixed(1) : "—"}</strong>
                      <em>{assetValueLabel(valueItem)}</em>
                    </div>
                    <div className="trade-value-chip-track hero">
                      <div className="trade-value-chip-fill" style={{ width: `${assetValuePct(valueItem)}%` }} />
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
        <div className="trade-drawer-tabs">
          {tabs.map((t) => (
            <button key={t} type="button" className={tab === t ? "active" : ""} onClick={() => onTabChange(t)}>{t}</button>
          ))}
        </div>
        <div className="trade-drawer-body">
          {tab === "Value" && (
            <>
              <div className="trade-asset-value-panel">
                {isPick ? (
                  <>
                    <PickValueMeter item={asset} className="trade-asset-value-panel-meter" />
                    <div className="trade-drawer-kv">
                      <span>Original Team</span>
                      <strong>{asset.originalTeamAbbr || inferLogoAbbr(asset.original_team_id, asset.original_team_id)}</strong>
                      <span>Projected Range</span>
                      <strong>{pickRangeDisplay(asset) || "—"}</strong>
                      <span>Protection</span>
                      <strong>{asset.protection || "—"}</strong>
                      <span>Value Outlook</span>
                      <strong>{pickOutlookLabel(asset)}</strong>
                      <span>Why</span>
                      <strong>{asset.pickValueContext || "—"}</strong>
                    </div>
                  </>
                ) : (
                  <div className="tv-layout">
                    <div className="tv-col">
                      <div className="tv-card">
                        <div className="tv-card-head">
                          <span>Value drivers</span>
                          <strong>{breakdown.valued_on === "potential" ? "Valued on ceiling" : "Adjusts talent baseline"}</strong>
                        </div>
                        <ValueDriversPanel breakdown={breakdown} />
                      </div>
                      {explainLines.length > 0 && (
                        <div className="tv-card">
                          <div className="tv-card-head"><span>Scouting notes</span></div>
                          <ul className="tv-list">
                            {explainLines.map((line, i) => <li key={i}>{line}</li>)}
                          </ul>
                        </div>
                      )}
                    </div>
                    <div className="tv-col">
                      <ContractMarketCard asset={asset} />
                      <div className="tv-card">
                        <div className="tv-card-head"><span>Profile</span></div>
                        <div className="tv-kv">
                          <span>Role</span><strong>{asset.role || roleFromOverall(asset.ovr, asset.pos)}</strong>
                          <span>Need fit</span><strong>{needFit}</strong>
                          <span>Contract</span><strong>{asset.contractType || "—"}</strong>
                          <span>Clause</span><strong>{clauseTimingText(asset) || "None"}</strong>
                        </div>
                      </div>
                      {riskFlags.length > 0 && (
                        <div className="tv-card tone-bad">
                          <div className="tv-card-head"><span>Risks</span></div>
                          <ul className="tv-list warn">
                            {riskFlags.map((f, i) => <li key={i}>{f}</li>)}
                          </ul>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
          {tab === "Contract" && (
            <>
              {isPick ? (
                <div className="trade-drawer-kv">
                  <span>Year</span><strong>{asset.year || "—"}</strong>
                  <span>Round</span><strong>{asset.round ? roundLabel(asset.round) : "—"}</strong>
                  <span>Protection</span><strong>{asset.protection || "—"}</strong>
                  <span>Condition</span><strong>{asset.condition || "—"}</strong>
                </div>
              ) : (
                <>
                  <div className="trade-drawer-kv">
                    <span>Cap Hit</span><strong>{formatPlayerCapLabel(asset)}</strong>
                    <span>Years</span><strong>{asset.years > 0 ? asset.years : "—"}</strong>
                    <span>Type</span><strong>{asset.contractType || "—"}</strong>
                    <span>Clause</span><strong>{clauseTimingText(asset) || "—"}</strong>
                  </div>
                  {asset.tradeBlockReason && <p className="trade-drawer-warn">{asset.tradeBlockReason}</p>}
                  {safeArray(asset.approvedTradeTeams).length > 0 && (
                    <p className="trade-drawer-line">Approved: {asset.approvedTradeTeams.filter((x) => !/^\d+$/.test(String(x).trim())).join(", ")}</p>
                  )}
                  {asset.retained_pct > 0 && <p className="trade-drawer-line">Retained: {asset.retained_pct}%</p>}
                </>
              )}
            </>
          )}
          {tab === "Fit" && (
            <>
              <div className="trade-drawer-kv">
                <span>Role</span><strong>{asset.role || roleFromOverall(asset.ovr, asset.pos)}</strong>
                <span>Partner Interest</span><strong>{interest != null ? `${Math.round(interest * 100)}%` : "—"}</strong>
              </div>
              {partnerImpact?.strengthens?.length > 0 && (
                <p className="trade-drawer-line ok">Helps: {partnerImpact.strengthens.join(", ")}</p>
              )}
              {partnerImpact?.weakens?.length > 0 && (
                <p className="trade-drawer-line warn">Hurts: {partnerImpact.weakens.join(", ")}</p>
              )}
              {roster && <p className="trade-drawer-line">Roster after: {roster.after ?? "—"}</p>}
              {userSlots && (
                <p className="trade-drawer-line">Slots: {userSlots.before} → {userSlots.after}/{userSlots.limit || 50}</p>
              )}
              {partnerTeam?.needsSummary?.needs_short?.length > 0 && (
                <p className="trade-drawer-line">{partnerTeam.abbr} needs: {partnerTeam.needsSummary.needs_short.join(", ")}</p>
              )}
            </>
          )}
          {tab === "Fan" && (
            <>
              <FanReactionBadge score={fanScore.score} compact={false} />
              <p className="trade-drawer-line">{fanScore.category || fanReactionCategory(fanScore.score)}</p>
              <FanReasonChips factors={fanScore.factors} />
              {fanScore.score < 40 && <p className="trade-drawer-warn">Fan Risk: {fanRiskReason(userOutgoing)}</p>}
            </>
          )}
          {tab === "Market" && (
            <>
              <p className="trade-drawer-line">Market: {tradeMarket?.market_temperature || "—"}</p>
              <p className="trade-drawer-line">{partnerTeam?.abbr || "Partner"} · {partnerTeam?.direction || "—"}</p>
              {recent.length ? recent.map((t, i) => (
                <p key={i} className="trade-drawer-line">{t.headline || t.summary || "Trade"}</p>
              )) : <p className="trade-drawer-muted">No market comps</p>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function mapReviewResultTone(tone) {
  const t = String(tone || "").toLowerCase();
  if (t === "accepted") return "good";
  if (t === "close") return "warn";
  if (t === "blocked" || t === "rejected") return "bad";
  return "warn";
}

function humanizeFanFactor(raw) {
  const s = String(raw || "").trim();
  const low = s.toLowerCase();
  if (!s) return "";
  if (low.includes("star") && (low.includes(" in") || low.endsWith("in"))) return "Franchise star moved";
  if (low.includes("star player") || low === "star") return "Star player moved";
  if (low.includes("young core")) return "Young core piece moved";
  if (low.includes("first-round") || low.includes("1st")) return "First-round pick moved";
  if (low.includes("overpay")) return "Fans see an overpay";
  if (low.includes("fair")) return "Fans see fair value";
  if (low.includes("captain")) return "Captain traded";
  return s.charAt(0).toUpperCase() + s.slice(1);
}


function gmReadDisplayLabel(gmRead, evaluation, partnerTeamId) {
  const raw = String(gmRead?.label || gmReviewShort(evaluation, partnerTeamId) || "").toUpperCase();
  if (raw === "HIGH") return "Eager — close to yes";
  if (raw === "MED") return "Open, but wants premium";
  if (raw === "LOW") return "Cold — major change needed";
  return "Interest unclear";
}


function playerLastName(name) {
  const parts = String(name || "").trim().split(/\s+/);
  return parts.length ? parts[parts.length - 1] : name;
}

function isFranchisePlayer(player) {
  if (!player) return false;
  const ovr = Number(player.ovr) || 0;
  const tier = String(assetValueLabel(player) || "").toUpperCase();
  return ovr >= 88 || tier.includes("FRANCHISE");
}


function resolvePickOriginTeam(asset, meta) {
  const teamLookup = Object.fromEntries(safeArray(meta?.teams).map((t) => [String(t.id), t]));
  const teamLookupByAbbr = Object.fromEntries(
    safeArray(meta?.teams).map((t) => [String(t.abbr || "").toUpperCase(), t]),
  );
  const originalTeamId = String(asset?.original_team_id || "");
  const byId = teamLookup[originalTeamId] || null;
  const abbr = asset.originalTeamAbbr
    || normalizeNhlAbbr(byId?.abbr)
    || normalizeNhlAbbr(originalTeamId)
    || inferLogoAbbr(originalTeamId, originalTeamId);
  const team = byId
    || teamLookupByAbbr[String(abbr).toUpperCase()]
    || { abbr: abbr !== "?" && abbr !== "—" ? abbr : null, name: abbr };
  return { team, abbr: team?.abbr || (abbr !== "?" && abbr !== "—" ? abbr : null) };
}

function reviewValueLabelForBlock(netGap, balance, isRejected, mainProblem) {
  const key = mainProblem?.primaryKey;
  if (isRejected && key === "CAP") {
    const close = Math.abs(Number(netGap) || 0) <= 4
      || ["CLOSE", "EVEN"].includes(String(balance?.label || "").toUpperCase());
    return close ? "Fair value · cap blocks" : "Cap blocks first";
  }
  return valueGapQualitativeLabel(netGap, balance?.label, isRejected, key);
}

function pickReviewShortLabel(pick) {
  const range = pickRangeDisplay(pick);
  if (range === "LOTTERY") return "Lottery chance";
  if (range === "TOP 10") return "Top-10 slot";
  if (range === "LATE") return "Late 1st";
  if (range === "MID") return "Mid-round";
  if (range === "CONTENDER") return "Contender slot";
  const round = Number(pick?.round) || 0;
  if (round === 1) return "1st-round capital";
  if (round === 2) return "2nd-round pick";
  const tier = String(assetValueLabel(pick) || "").trim();
  return tier && tier !== "UNKNOWN" ? tier : "Draft pick";
}

function resolveCapBlockContext({
  evaluation,
  userTeamId,
  partnerTeamId,
  partnerTeam,
  userTeam,
  userOutgoing,
  partnerOutgoing,
  capBefore,
  capAfter,
}) {
  const userCap = evaluation?.cap_impact?.[userTeamId];
  const partnerCap = evaluation?.cap_impact?.[partnerTeamId];
  const userAfter = Number(userCap?.after_usable ?? userCap?.projectedCapSpace ?? capAfter);
  const partnerAfter = Number(partnerCap?.after_usable ?? partnerCap?.projectedCapSpace);
  let failingTeam = "user";
  let failingAbbr = userTeam?.abbr || "YOU";
  let after = userAfter;

  if (Number.isFinite(partnerAfter) && partnerAfter < 0) {
    failingTeam = "partner";
    failingAbbr = partnerTeam?.abbr || "THEM";
    after = partnerAfter;
  } else if (Number.isFinite(userAfter) && userAfter < 0) {
    failingTeam = "user";
    failingAbbr = userTeam?.abbr || "YOU";
    after = userAfter;
  }

  const addCapPool = failingTeam === "user" ? partnerOutgoing : userOutgoing;
  const culprit = safeArray(addCapPool)
    .filter((a) => a?.type === "player")
    .sort((a, b) => playerPackageCapHit(b) - playerPackageCapHit(a))[0] || null;
  const before = failingTeam === "user"
    ? Number(userCap?.before_usable ?? capBefore)
    : Number(partnerCap?.before_usable ?? partnerTeam?.capSpace);
  const overBy = Number.isFinite(after) && after < 0 ? Math.abs(after) : 0;

  return {
    failingTeam,
    failingAbbr,
    culprit,
    before: Number.isFinite(before) ? before : capBefore,
    after: Number.isFinite(after) ? after : capAfter,
    overBy,
  };
}

function gmReadDetail(mainProblem, gmRead, evaluation, partnerTeamId) {
  const key = mainProblem?.primaryKey;
  if (key === "CAP") return "Shed salary before they re-engage.";
  if (key === "PROTECTED") return "Will not move protected core.";
  if (key === "VALUE") {
    const target = mainProblem?.blockedAsset;
    return target ? `Wants premium for ${target}.` : "Needs more value in return.";
  }
  if (key === "FIT") return "Wants a different player profile.";
  const label = String(gmRead?.label || gmReviewShort(evaluation, partnerTeamId) || "").toUpperCase();
  if (label === "LOW") return "Needs a major package change.";
  if (label === "MED") return "Add a pick or top-six piece.";
  if (label === "HIGH") return "Close — minor tweak may work.";
  return "";
}


function valueGapQualitativeLabel(netGap, balanceLabel, isRejected, primaryKey = "") {
  const bal = String(balanceLabel || "").toUpperCase();
  const gap = Number(netGap) || 0;
  const key = String(primaryKey || "").toUpperCase();
  if (bal === "STEAL" || bal === "THEY PAY") return "You win value";
  if (bal === "YOU PAY" || bal === "HEAVY") return "Overpay risk";
  if (gap <= -12 || bal === "HEAVY") return "Premium required";
  if (gap <= -4 || bal === "YOU PAY") return "Short";
  if (bal === "CLOSE" || bal === "EVEN" || Math.abs(gap) <= 3) {
    if (!isRejected) return "Close";
    if (key === "CAP") return "Close — cap blocks";
    if (key === "VALUE") return "Close — needs sweetener";
    if (key === "PROTECTED") return "Close — protected";
    if (key === "FIT") return "Close — bad fit";
    return "Close — blocked";
  }
  if (gap >= 4) return "Ahead on value";
  return "Close";
}

function valueGapMarkerPct(netGap, balanceScore) {
  const score = Number(balanceScore);
  if (Number.isFinite(score)) return clamp(Math.round(score), 8, 92);
  const gap = Number(netGap) || 0;
  return clamp(50 - gap * 2.5, 8, 92);
}

function resolveMainProblem({
  evaluation,
  why,
  noTouchConflict,
  partnerOutgoing,
  userOutgoing,
  partnerTeam,
  userTeam,
  userTeamId,
  partnerTeamId,
  capBefore,
  capAfter,
  netGap,
  balance,
}) {
  if (noTouchConflict?.length) {
    const name = noTouchConflict[0];
    return {
      sentence: `${playerLastName(name)} is protected. Choose another target.`,
      type: "hard",
      negotiable: false,
      primaryKey: "PROTECTED",
      blockedAsset: name,
      subline: "Value will not fix this.",
    };
  }

  const reasons = getEvaluationReasons(evaluation);
  const blob = `${reasons.map((r) => `${r.tag || ""} ${r.text || ""}`).join(" ")} ${why?.summary || ""}`.toLowerCase();
  const incoming = safeArray(partnerOutgoing).filter((a) => a?.type === "player");
  const targetName = incoming[0]?.name ? playerLastName(incoming[0].name) : null;

  if ((blob.includes("clause") || blob.includes("nmc") || blob.includes("ntc")) && !blob.includes("m-ntc")) {
    const blocked = incoming.find((a) => {
      const kind = clauseProtectionKind(a.protection || a.clauseLabel);
      return kind === "NMC" || kind === "NTC";
    });
    const who = blocked?.name ? playerLastName(blocked.name) : targetName;
    return {
      sentence: who ? `${who} has a clause. Remove or rework.` : "Clause blocks this deal.",
      type: "hard",
      negotiable: false,
      primaryKey: "CLAUSE",
      blockedAsset: blocked?.name || null,
      subline: "",
    };
  }

  if (blob.includes("cap") || blob.includes("salary")) {
    const capCtx = resolveCapBlockContext({
      evaluation,
      userTeamId,
      partnerTeamId,
      partnerTeam,
      userTeam,
      userOutgoing,
      partnerOutgoing,
      capBefore,
      capAfter,
    });
    const culprit = capCtx.culprit?.name ? playerLastName(capCtx.culprit.name) : null;
    return {
      sentence: `${capCtx.failingAbbr} cannot absorb this cap.`,
      type: "hard",
      negotiable: false,
      primaryKey: "CAP",
      blockedAsset: capCtx.culprit?.name || null,
      subline: culprit
        ? `Retain salary or drop ${culprit} before value matters.`
        : "Retain salary or remove cap before value matters.",
    };
  }

  if (blob.includes("pick") && (blob.includes("own") || blob.includes("registry"))) {
    return {
      sentence: "Pick ownership issue.",
      type: "hard",
      negotiable: false,
      primaryKey: "PICK",
      blockedAsset: null,
    };
  }

  if (blob.includes("roster") || blob.includes("slot")) {
    return {
      sentence: "Roster slots do not fit.",
      type: "hard",
      negotiable: false,
      primaryKey: "ROSTER",
      blockedAsset: null,
    };
  }

  if (evaluation?.accepted && evaluation?.can_execute) {
    return {
      sentence: targetName ? `${targetName} deal clears.` : "Deal can execute.",
      type: "ok",
      negotiable: false,
      primaryKey: "ACCEPTED",
      blockedAsset: null,
    };
  }

  const gap = Number(netGap) || 0;
  if (!evaluation?.accepted || gap < -3) {
    return {
      sentence: targetName
        ? `Need more value for ${targetName}.`
        : "Package is short on value.",
      type: "soft",
      negotiable: true,
      primaryKey: "VALUE",
      blockedAsset: targetName,
    };
  }

  if (blob.includes("need") || blob.includes("fit")) {
    return {
      sentence: targetName ? `${targetName} is not what they want.` : "Roster fit is off.",
      type: "soft",
      negotiable: true,
      primaryKey: "FIT",
      blockedAsset: targetName,
    };
  }

  const valLabel = valueGapQualitativeLabel(gap, balance?.label, true);
  return {
    sentence: why?.summary || (valLabel.includes("Close") ? "Close, but not enough." : "Adjust the package."),
    type: "soft",
    negotiable: true,
    primaryKey: "VALUE",
    blockedAsset: targetName,
  };
}

function resolveReviewBlockers(evaluation, why, fanHeat = 0, noTouchConflict = []) {
  if (noTouchConflict?.length) {
    return { primary: "PROTECTED", pills: [{ key: "PROTECTED", label: "Protected", active: true }] };
  }

  const reasons = getEvaluationReasons(evaluation);
  const blob = `${reasons.map((r) => `${r.tag || ""} ${r.text || ""}`).join(" ")} ${why?.summary || ""}`.toLowerCase();
  const primaryCode = String(why?.primary_code || "").toUpperCase();
  const heat = Number(fanHeat) || 0;
  const hardCap = blob.includes("cap") || blob.includes("salary") || primaryCode === "CAP";
  const hardClause = blob.includes("clause") || blob.includes("nmc") || (blob.includes("ntc") && !blob.includes("m-ntc")) || blob.includes("m-ntc") || primaryCode === "CLAUSE";

  const hierarchy = [
    { key: "CAP", label: "Cap", hit: hardCap },
    { key: "CLAUSE", label: "Clause", hit: hardClause },
    { key: "PICK", label: "Pick", hit: blob.includes("pick") && (blob.includes("own") || blob.includes("registry")) },
    { key: "ROSTER", label: "Roster", hit: blob.includes("roster") || blob.includes("slot") || primaryCode === "ROSTER" },
    {
      key: "VALUE",
      label: "Value",
      hit: !hardCap && !hardClause && (
        blob.includes("value") || blob.includes("return") || blob.includes("reject")
        || primaryCode === "VALUE" || evaluation?.accepted === false
      ),
    },
    { key: "FIT", label: "Fit", hit: blob.includes("need") || blob.includes("fit") || primaryCode === "FIT" },
    { key: "FANS", label: "Fans", hit: heat >= 55 && !hardCap && !blob.includes("value") },
  ];

  const primaryHit = hierarchy.find((d) => d.hit);
  const primary = primaryHit?.key || primaryCode || "VALUE";
  const pills = [{
    key: primary,
    label: primaryHit?.label || (primary === "VALUE" ? "Value" : primary),
    active: true,
  }];
  return { primary, pills };
}

function untouchableReasonForPlayer(player) {
  if (!player) return "Protected by partner.";
  if (player.tradeable === false) return String(player.tradeBlockReason || "Unavailable.");
  const clause = String(player.protection || player.clauseLabel || "").toUpperCase();
  if (clause.includes("NMC")) return "No-movement clause.";
  if (clause.includes("M-NTC") || clause.includes("MODIFIED")) return "Modified no-trade — only listed teams.";
  if (clause.includes("NTC")) return "No-trade clause.";
  const ovr = Number(player.ovr) || 0;
  if (ovr >= 88) return "Franchise cornerstone.";
  if (Number(player.age) <= 24 && ovr >= 82) return "Young core.";
  const tier = String(assetValueLabel(player) || "").toUpperCase();
  if (tier.includes("FRANCHISE") || tier.includes("ELITE")) return "Elite untouchable.";
  return "Core piece protected.";
}

function untouchableProtectionInfo(player, reasonText) {
  const r = String(reasonText || "").toLowerCase();
  if (player?.captain || player?.isCaptain || r.includes("captain")) {
    return { tag: "CAPTAIN", note: reasonText || "Protected by partner." };
  }
  if (r.includes("no-movement") || r.includes("nmc") || r.includes("no-trade") || r.includes("ntc")) {
    return { tag: "UNTOUCHABLE", note: reasonText || "Protected by partner." };
  }
  if (r.includes("franchise") || r.includes("cornerstone")) {
    return { tag: "FRANCHISE", note: reasonText || "Protected by partner." };
  }
  if (r.includes("young core") || r.includes("prospect")) {
    return { tag: "CORE PROSPECT", note: reasonText || "Protected by partner." };
  }
  if (r.includes("recent") || r.includes("signed")) {
    return { tag: "RECENT SIGNING", note: reasonText || "Protected by partner." };
  }
  if (r.includes("playoff") || r.includes("rental")) {
    return { tag: "PLAYOFF PIECE", note: reasonText || "Protected by partner." };
  }
  const pos = String(player?.pos || "").toUpperCase();
  const ovr = Number(player?.ovr) || 0;
  if (pos === "D" && ovr >= 84) return { tag: "TOP PAIR", note: reasonText || "Protected by partner." };
  if (ovr >= 86) return { tag: "CORE", note: reasonText || "Protected by partner." };
  return { tag: "CORE", note: reasonText || "Protected by partner." };
}

function buildUntouchableRows(names, playerLookup) {
  return dedupeReviewLines(names).map((name) => {
    const player = lookupReviewPlayer(name, playerLookup);
    const reason = untouchableReasonForPlayer(player);
    const info = untouchableProtectionInfo(player, reason);
    return { name, reason: info.note, tag: info.tag };
  });
}

function partnerShortName(team) {
  const name = String(team?.name || "").trim();
  if (name) return name.split(/\s+/)[0];
  return team?.abbr || "Partner";
}

function reviewBlockerChipLabel(primaryKey) {
  const k = String(primaryKey || "").toUpperCase();
  if (k === "PROTECTED" || k === "CLAUSE") return "UNTOUCHABLE";
  if (k === "FANS") return "FAN HEAT";
  if (["VALUE", "CAP", "FIT", "PICK", "ROSTER"].includes(k)) return k === "ROSTER" ? "FIT" : k;
  return "VALUE";
}

function reviewHeadlineCause(partnerTeam, mainProblem) {
  const abbr = partnerShortName(partnerTeam);
  const key = mainProblem?.primaryKey;
  const target = mainProblem?.blockedAsset ? playerLastName(mainProblem.blockedAsset) : null;
  if (mainProblem?.type === "ok") {
    return target ? `${abbr} accepts this deal.` : "Deal can execute.";
  }
  if (key === "PROTECTED") return `${abbr} will not trade ${target || "that player"}.`;
  if (key === "CAP") return `${abbr} cannot absorb this cap hit.`;
  if (key === "VALUE") return target ? `${abbr} needs more for ${target}.` : `${abbr} needs one stronger asset.`;
  if (key === "FIT") return `${abbr} wants a different player profile.`;
  if (key === "FANS") return "Fan backlash blocks this move.";
  if (key === "CLAUSE") return "Contract clause blocks the deal.";
  return mainProblem?.sentence || `${abbr} rejected this package.`;
}

function proposeDisabledReasonLabel(rd, externalReason) {
  const raw = String(externalReason || "").toUpperCase();
  if (raw.includes("PROTECTED") || raw.includes("UNTOUCHABLE")) return "Untouchable blocked";
  if (raw.includes("CAP")) return "Cap problem";
  if (raw.includes("CLAUSE")) return "Clause blocked";
  if (raw.includes("SWEETENER") || raw.includes("NEEDS")) return "Needs sweetener";
  if (externalReason) return externalReason;
  const key = rd.mainProblem?.primaryKey;
  if (key === "CAP") return "Cap problem";
  if (key === "PROTECTED" || key === "CLAUSE") return "Untouchable blocked";
  return "Needs sweetener";
}

function resolveDualTeamCap({
  evaluation,
  userTeamId,
  partnerTeamId,
  userTeam,
  partnerTeam,
  userOutgoing,
  partnerOutgoing,
  capBefore,
}) {
  const userCap = evaluation?.cap_impact?.[userTeamId];
  const partnerCap = evaluation?.cap_impact?.[partnerTeamId];
  let userBefore = Number(userCap?.before_usable ?? capBefore ?? userTeam?.capSpace);
  let userAfter = Number(userCap?.after_usable ?? userCap?.projectedCapSpace);
  let partnerBefore = Number(partnerCap?.before_usable ?? partnerTeam?.capSpace);
  let partnerAfter = Number(partnerCap?.after_usable ?? partnerCap?.projectedCapSpace);

  if (!Number.isFinite(userAfter) && Number.isFinite(userBefore)) {
    userAfter = userBefore + packageCapDelta(userOutgoing) - packageCapDelta(partnerOutgoing);
  }
  if (!Number.isFinite(partnerBefore) && Number.isFinite(partnerTeam?.capSpace)) {
    partnerBefore = Number(partnerTeam.capSpace);
  }
  if (!Number.isFinite(partnerAfter) && Number.isFinite(partnerBefore)) {
    partnerAfter = partnerBefore + packageCapDelta(partnerOutgoing) - packageCapDelta(userOutgoing);
  }

  const userDelta = Number.isFinite(userBefore) && Number.isFinite(userAfter) ? userAfter - userBefore : null;
  const partnerDelta = Number.isFinite(partnerBefore) && Number.isFinite(partnerAfter)
    ? partnerAfter - partnerBefore
    : null;
  const bad = (Number.isFinite(userAfter) && userAfter < 0) || (Number.isFinite(partnerAfter) && partnerAfter < 0);

  return {
    userAbbr: userTeam?.abbr || "YOU",
    partnerAbbr: partnerTeam?.abbr || "THEM",
    userBefore: Number.isFinite(userBefore) ? userBefore : null,
    userAfter: Number.isFinite(userAfter) ? userAfter : null,
    userDelta,
    partnerBefore: Number.isFinite(partnerBefore) ? partnerBefore : null,
    partnerAfter: Number.isFinite(partnerAfter) ? partnerAfter : null,
    partnerDelta,
    fits: !bad,
  };
}

function formatCapDeltaLabel(delta) {
  if (!Number.isFinite(delta) || delta === 0) return null;
  return `${delta >= 0 ? "+" : "-"}${formatMoneyShort(Math.abs(delta))}`;
}

function normalizeWantCategory(category, index) {
  const cat = String(category || "").toUpperCase();
  if (cat.includes("TOP")) return "TOP ASK";
  if (cat.includes("GOOD")) return "GOOD FIT";
  if (cat.includes("DEPTH")) return "DEPTH INTEREST";
  if (cat.includes("CAP")) return "CAP FIT";
  if (cat.includes("PICK")) return "PICK INTEREST";
  if (index === 0) return "TOP ASK";
  if (index <= 2) return "GOOD FIT";
  return "DEPTH INTEREST";
}

function buildNextStepText(rd) {
  const top = rd.fixSuggestions?.[0];
  if (top?.label && top?.text) return `${top.label.toLowerCase()} — ${top.text}`;
  if (top?.label) return top.label;
  if (rd.mainProblem?.subline) return rd.mainProblem.subline;
  return "Adjust the package and re-check.";
}

function buildWantReason(name, wants, evaluation, category, index = 0) {
  if (wants?.source === "backend") {
    if (index === 0 && wants.summary && !wants.summary.toLowerCase().includes("no clear")) {
      return shortenReviewHint(wants.summary, 40);
    }
    const chips = safeArray(wants?.chips).map((c) => String(c).toUpperCase());
    if (category === "TOP ASK" && chips.includes("DEFENSE")) return "Fills defensive need";
    if (category === "TOP ASK" && chips.includes("TOP 6")) return "Top-six scoring target";
    if (category === "TOP ASK" && chips.includes("GOALIE")) return "Goaltending upgrade";
    if (category === "GOOD FIT") return "Strong roster fit";
    if (category === "CAP FIT") return "Cap-friendly target";
    if (category === "PICK INTEREST") return "Draft capital interest";
    return "On partner shopping list";
  }
  return "";
}

function buildWantsRanked(players, summary, wants, evaluation) {
  if (wants?.source !== "backend") return [];
  return safeArray(players).map((name, i) => {
    const category = normalizeWantCategory(i === 0 ? "Top Ask" : i <= 2 ? "Good Fit" : "Depth Interest", i);
    return {
      rank: i + 1,
      name,
      category,
      note: buildWantReason(name, wants, evaluation, category, i),
    };
  });
}

function buildFixActions(evaluation, rd, noTouchConflict, partnerOutgoing, userOutgoing) {
  const actions = [];
  const mainKey = rd.mainProblem?.primaryKey || rd.blockers?.primary || "";
  const partnerName = partnerShortName(rd.partnerTeam || { abbr: "Partner" });

  if (noTouchConflict?.length) {
    noTouchConflict.forEach((name, i) => {
      actions.push({
        action: "remove",
        label: `Replace ${playerLastName(name)}`,
        hint: "Untouchable player",
        playerName: name,
        side: "incoming",
        rank: i + 1,
        fixType: "replace",
      });
    });
    actions.push({
      action: "adjust",
      label: "Add Forward",
      hint: `${partnerName} wants scoring depth`,
      rank: 9,
      fixType: "forward",
    });
    return actions.sort((a, b) => a.rank - b.rank).slice(0, 3);
  }

  if (mainKey === "CAP") {
    const capCtx = rd.capBlockContext;
    if (capCtx?.culprit?.name) {
      const side = capCtx.failingTeam === "user" ? "incoming" : "outgoing";
      actions.push({
        action: "remove",
        label: `Replace ${playerLastName(capCtx.culprit.name)}`,
        hint: "Trim cap hit first",
        playerName: capCtx.culprit.name,
        side,
        rank: 1,
        fixType: "replace",
      });
    }
    actions.push({
      action: "retain",
      label: "Add Pick",
      hint: "Retain salary to fit cap",
      rank: capCtx?.culprit ? 2 : 1,
      fixType: "pick",
    });
    actions.push({
      action: "adjust",
      label: "Replace Asset",
      hint: "Swap for lower cap hit",
      rank: 3,
      fixType: "replace",
    });
    return actions.sort((a, b) => a.rank - b.rank).slice(0, 3);
  }

  if (mainKey === "VALUE" || mainKey === "FIT") {
    const wantHint = partnerWantHintFromBackend(rd.wants, partnerName);
    safeArray(evaluation?.suggested_counteroffers).slice(0, 1).forEach((c) => {
      actions.push({
        action: "counter",
        label: c.add_asset ? shortenReviewHint(c.label, 28) : "Add Pick",
        hint: shortenReviewHint(c.explanation || c.summary || "Closes value gap", 36),
        rank: 1,
        fixType: "pick",
        addAsset: c.add_asset || null,
      });
    });
    if (!actions.length) {
      actions.push({
        action: "adjust",
        label: "Add Pick",
        hint: shortenReviewHint(rd.why?.summary, 36) || "2nd-rounder closes gap",
        rank: 1,
        fixType: "pick",
      });
    }
    actions.push({
      action: "adjust",
      label: "Add Forward",
      hint: wantHint || "Raise package value",
      rank: 2,
      fixType: "forward",
    });
    const outgoingStar = safeArray(userOutgoing).find((a) => a?.type === "player");
    const fanHint = rd.fanHasBackend && rd.fanReasons?.[0]
      ? shortenReviewHint(rd.fanReasons[0], 36)
      : mainKey === "FIT" ? "Bad roster fit" : "";
    actions.push({
      action: "remove",
      label: outgoingStar?.name ? `Replace ${playerLastName(outgoingStar.name)}` : "Replace Asset",
      hint: fanHint || "Try different outgoing piece",
      playerName: outgoingStar?.name,
      side: "outgoing",
      rank: 3,
      fixType: "replace",
    });
    return actions.sort((a, b) => a.rank - b.rank).slice(0, 3);
  }

  if (mainKey === "CLAUSE") {
    const blocked = safeArray(partnerOutgoing).find((a) => {
      const kind = clauseProtectionKind(a?.protection || a?.clauseLabel);
      return a?.type === "player" && (kind === "NMC" || kind === "NTC" || kind === "M-NTC");
    }) || safeArray(userOutgoing).find((a) => {
      const kind = clauseProtectionKind(a?.protection || a?.clauseLabel);
      return a?.type === "player" && (kind === "NMC" || kind === "NTC" || kind === "M-NTC");
    });
    if (blocked?.name) {
      const kind = clauseProtectionKind(blocked.protection || blocked.clauseLabel);
      const isNtc = kind === "NTC";
      const isMntc = kind === "M-NTC";
      if ((isNtc || isMntc) && !blocked.ntcWaived && (isNtc || blocked.canTradeToPartner === false)) {
        actions.push({
          action: "waive",
          label: `Ask ${playerLastName(blocked.name)} to Waive`,
          hint: isMntc ? "Destination is off his modified list" : "NTC can be waived",
          playerName: blocked.name,
          side: safeArray(partnerOutgoing).some((a) => a?.name === blocked.name) ? "incoming" : "outgoing",
          rank: 1,
          fixType: "ntc_waive",
        });
      }
      actions.push({
        action: "remove",
        label: `Replace ${playerLastName(blocked.name)}`,
        hint: "Clause block",
        playerName: blocked.name,
        side: safeArray(partnerOutgoing).some((a) => a?.name === blocked.name) ? "incoming" : "outgoing",
        rank: 2,
        fixType: "replace",
      });
    }
    actions.push({ action: "adjust", label: "Add Pick", hint: "Sweeten without clause player", rank: 3, fixType: "pick" });
    return actions.slice(0, 3);
  }

  if (!actions.length && rd.resultTone === "bad") {
    actions.push({ action: "adjust", label: "Add Pick", hint: "Sweeten the offer", rank: 1, fixType: "pick" });
    actions.push({ action: "adjust", label: "Add Forward", hint: "Raise package value", rank: 2, fixType: "forward" });
    actions.push({ action: "adjust", label: "Replace Asset", hint: "Try a different piece", rank: 3, fixType: "replace" });
  }
  return actions.sort((a, b) => (a.rank || 9) - (b.rank || 9)).slice(0, 3);
}

function buildFixSuggestions(evaluation, rd) {
  return buildFixActions(
    evaluation,
    rd,
    rd.noTouchConflict,
    rd.partnerOutgoing,
    rd.userOutgoing,
  ).map((a) => ({
    type: a.fixType || (a.action === "counter" ? "counter" : "hint"),
    label: a.label,
    text: a.hint || "",
    action: a.action,
    playerName: a.playerName,
    side: a.side,
    rank: a.rank,
    addAsset: a.addAsset || null,
  }));
}

function isHardProtectedTradeAsset(player) {
  if (player?.clauseCleared) return false;
  if (!player || player.type === "pick") return false;
  const kind = clauseProtectionKind(player.protection || player.clauseLabel);
  const isNmc = kind === "NMC" && !player.ntcWaived;
  const needsNtcWaive = !player.ntcWaived && kind === "NTC";
  const mntcHard = !player.ntcWaived && kind === "M-NTC" && player.canTradeToPartner === false;
  if (isNmc || needsNtcWaive || mntcHard) return true;
  if (player.tradeable === false && (player.tradeBlockReason || isNmc)) return true;
  return false;
}


function formatReviewBulletLabel(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  const pickMatch = s.match(/^(\d{4})-round(\d+)/i);
  if (pickMatch) return `${pickMatch[1]} R${pickMatch[2]}`;
  return s;
}

function isLikelyPlayerName(raw) {
  const t = formatReviewBulletLabel(raw);
  if (!t) return false;
  if (/^\d{4}\s*r\d+/i.test(t)) return false;
  if (/^(VALUE|CAP|PICK|ROSTER|CLAUSE|FIT|DEFENSE|GOALIE|TOP 6|DEPTH|RENTAL|ACCEPTED)$/i.test(t)) return false;
  return /[a-z]/i.test(t) && /\s/.test(t);
}

function dedupeReviewLines(lines) {
  const out = [];
  const seen = new Set();
  safeArray(lines).forEach((line) => {
    const formatted = formatReviewBulletLabel(line);
    const key = formatted.toLowerCase();
    if (formatted && !seen.has(key)) {
      seen.add(key);
      out.push(formatted);
    }
  });
  return out.slice(0, 5);
}

function buildReviewPlayerLookup({ meta, userTeamId, partnerTeamId, userOutgoing, partnerOutgoing }) {
  const lookup = {};
  const add = (p) => {
    if (!p?.name) return;
    lookup[p.name] = p;
    lookup[String(p.name).toLowerCase()] = p;
  };
  safeArray(userOutgoing).forEach((a) => { if (a?.type === "player") add(a); });
  safeArray(partnerOutgoing).forEach((a) => { if (a?.type === "player") add(a); });
  safeArray(meta?.players?.[userTeamId]).forEach(add);
  safeArray(meta?.players?.[partnerTeamId]).forEach(add);
  safeArray(meta?.affiliates?.[userTeamId]).forEach(add);
  safeArray(meta?.affiliates?.[partnerTeamId]).forEach(add);
  safeArray(meta?.prospects?.[userTeamId]).forEach(add);
  safeArray(meta?.prospects?.[partnerTeamId]).forEach(add);
  return lookup;
}

function lookupReviewPlayer(name, lookup) {
  if (!name || !lookup) return null;
  return lookup[name] || lookup[String(name).toLowerCase()] || null;
}




function reviewDisplayChips(block, preferPlayers = true) {
  const players = dedupeReviewLines(safeArray(block?.players).map(formatReviewBulletLabel));
  const chips = safeArray(block?.chips).map(formatReviewBulletLabel);
  if (preferPlayers && players.length) {
    const positional = chips.filter(
      (c) => !players.some((p) => String(p).toUpperCase() === String(c).toUpperCase()),
    );
    return dedupeReviewLines([...players, ...positional]).slice(0, 5);
  }
  return dedupeReviewLines(chips).slice(0, 5);
}

function reviewWantsPlayers(wants) {
  return dedupeReviewLines(safeArray(wants?.players).filter(isLikelyPlayerName));
}

function fanBacklashTone(fanBlock) {
  const heat = Number(fanBlock?.score) || 0;
  if (heat >= 55) return "bad";
  if (heat >= 30) return "warn";
  return "good";
}

function fanBacklashFromEvaluation(evalFan) {
  if (!evalFan || typeof evalFan !== "object") return null;
  const score = Number(
    evalFan.fan_heat ?? (100 - Number(evalFan.fan_reaction_score ?? 50)),
  ) || 0;
  return {
    label: String(evalFan.fan_heat_label || fanHeatLabelFromHeat(score)).toUpperCase(),
    score,
    reasons: safeArray(evalFan.fan_factors).slice(0, 2),
    source: "backend",
  };
}

function resolveTradeReviewData({
  evaluation,
  fanMeter,
  userTeamId,
  partnerTeamId,
  partnerTeam,
  userTeam,
  userOutgoing,
  partnerOutgoing,
  meta,
}) {
  const review = evaluation?.trade_review || null;
  const hasBackendReview = Boolean(review);
  const userCap = evaluation?.cap_impact?.[userTeamId];
  const localUserGive = Math.round(packageDisplayValue(userOutgoing));
  const localPartnerGive = Math.round(packageDisplayValue(partnerOutgoing));
  const fanHeat = Number(fanMeter?.heat ?? (100 - Number(fanMeter?.score ?? fanMeter))) || 0;

  const fallbackWhy = {
    primary_code: shortReviewVerdict(evaluation),
    summary: tradeReviewReasonSummary(evaluation),
    chips: shortReviewVerdict(evaluation) === "ACCEPTED"
      ? ["ACCEPTED"]
      : reviewReasonChips(evaluation),
    players: [],
    source: "fallback",
  };
  const fallbackWants = {
    summary: partnerWantChips(partnerTeam, evaluation).length ? "" : "No clear ask.",
    chips: partnerWantChips(partnerTeam, evaluation),
    players: [],
    source: "fallback",
  };
  const untouchableNames = partnerUntouchableChips(meta, partnerTeamId);
  const fallbackUntouchables = {
    summary: untouchableNames.length ? "Core pieces protected." : "No protected core.",
    players: untouchableNames,
    chips: [],
    source: "fallback",
  };

  const explicitAfter = Number(userCap?.after_usable ?? userCap?.projectedCapSpace);
  const explicitDelta = Number(userCap?.delta);
  const baseCap = Number(userTeam?.capSpace);
  const fallbackProjected = Number.isFinite(baseCap)
    ? baseCap + packageCapDelta(userOutgoing) - packageCapDelta(partnerOutgoing)
    : null;
  const fallbackDelta = Number.isFinite(baseCap) && Number.isFinite(fallbackProjected)
    ? fallbackProjected - baseCap
    : null;
  const afterUse = Number.isFinite(explicitAfter) ? explicitAfter : fallbackProjected;
  const deltaUse = Number.isFinite(explicitDelta) ? explicitDelta : fallbackDelta;
  const fallbackCap = {
    projected_space_m: Number.isFinite(afterUse) ? afterUse : null,
    delta_m: Number.isFinite(deltaUse) ? deltaUse : null,
    label: Number.isFinite(deltaUse)
      ? `${deltaUse >= 0 ? "+" : "-"}${formatMoneyShort(Math.abs(deltaUse))}`
      : "—",
    tone: Number.isFinite(afterUse) ? (afterUse >= 0 ? "good" : "bad") : "neutral",
  };

  const why = review?.why || fallbackWhy;
  const wants = review?.team_wants || fallbackWants;
  const untouchables = review?.untouchables || fallbackUntouchables;
  const gmRead = review?.gm_interest || (hasBackendReview
    ? { label: "—", score: 0, reasons: [], source: "backend" }
    : {
      label: gmReviewShort(evaluation, partnerTeamId),
      score: gmInterestPct(evaluation, partnerTeamId),
      reasons: [],
      source: "fallback",
    });
  const balance = review?.trade_balance || (hasBackendReview
    ? { label: "—", score: 0, summary: "", source: "backend" }
    : {
      label: balanceReviewShort(localUserGive, localPartnerGive),
      score: tradeBalancePct(localUserGive, localPartnerGive),
      summary: "",
      source: "fallback",
    });
  if (!balance.summary) {
    const net = localUserGive - localPartnerGive;
    balance.summary = net === 0
      ? "Package is near fair."
      : net > 0
        ? "You receive more value."
        : "You give more value.";
  }
  const fanBacklash = review?.fan_backlash
    || fanBacklashFromEvaluation(evaluation?.fan_reaction)
    || {
      label: fansReviewLabel(fanMeter),
      score: fanHeat,
      reasons: safeArray(fanMeter?.factors).slice(0, 2),
      source: "fallback",
    };
  const capAfter = review?.cap_after || (hasBackendReview
    ? { projected_space_m: null, delta_m: null, label: "—", tone: "neutral", source: "backend" }
    : fallbackCap);

  const playerLookup = buildReviewPlayerLookup({ meta, userTeamId, partnerTeamId, userOutgoing, partnerOutgoing });
  const untouchableRows = buildUntouchableRows(
    [...safeArray(untouchables.players), ...safeArray(untouchables.chips)],
    playerLookup,
  );
  // Only hard locks (NMC / unwaived NTC / unavailable) block proposing — high OVR is a soft risk.
  const noTouchConflict = safeArray(partnerOutgoing)
    .filter((a) => a?.type === "player" && isHardProtectedTradeAsset(lookupReviewPlayer(a.name, playerLookup) || a))
    .map((a) => a.name);
  const netGap = localUserGive - localPartnerGive;
  const isRejected = !(evaluation?.accepted && evaluation?.can_execute);
  const capBefore = Number.isFinite(baseCap) ? baseCap : null;
  const capAfterNum = Number(capAfter.projected_space_m);
  const capBlockContext = resolveCapBlockContext({
    evaluation,
    userTeamId,
    partnerTeamId,
    partnerTeam,
    userTeam,
    userOutgoing,
    partnerOutgoing,
    capBefore,
    capAfter: capAfterNum,
  });

  const blockers = resolveReviewBlockers(evaluation, why, fanBacklash.score, noTouchConflict);
  const mainProblem = resolveMainProblem({
    evaluation,
    why,
    noTouchConflict,
    partnerOutgoing,
    userOutgoing,
    partnerTeam,
    userTeam,
    userTeamId,
    partnerTeamId,
    capBefore,
    capAfter: capAfterNum,
    netGap,
    balance,
  });
  const valueLabel = reviewValueLabelForBlock(netGap, balance, isRejected, mainProblem);
  const valueMarkerPct = valueGapMarkerPct(netGap, balance.score);
  const humanFanReasons = dedupeReviewLines(
    safeArray(fanBacklash.reasons).map(humanizeFanFactor).filter(Boolean),
  ).filter((r, i, arr) => {
    const low = r.toLowerCase();
    if (low.includes("franchise star") && arr.some((x) => x.toLowerCase().includes("star player"))) return false;
    return true;
  }).slice(0, 1);
  const fanHasBackend = fanBacklash?.source === "backend"
    || Boolean(safeArray(evaluation?.fan_reaction?.fan_factors).length);
  const wantsHasBackend = wants?.source === "backend";
  const wantsRanked = buildWantsRanked(reviewWantsPlayers(wants), wants.summary, wants, evaluation);
  const metricPrimary = mainProblem.primaryKey === "CAP" ? "cap"
    : mainProblem.primaryKey === "VALUE" ? "value"
      : mainProblem.primaryKey || "value";

  const draft = {
    hasBackendReview,
    resultLabel: review?.result_label || shortReviewVerdict(evaluation),
    resultTone: mapReviewResultTone(review?.result_tone) || shortReviewVerdictTone(shortReviewVerdict(evaluation)),
    why,
    whyChips: reviewDisplayChips(why, true).filter((c) => !/^(VALUE|CAP OK|FIT|ACCEPTED)$/i.test(c)),
    wants,
    wantsPlayers: reviewWantsPlayers(wants),
    wantsRanked,
    wantsChips: safeArray(wants?.chips).slice(0, 4),
    untouchables,
    untouchableRows,
    gmRead,
    gmDisplay: gmReadDisplayLabel(gmRead, evaluation, partnerTeamId),
    gmDetail: gmReadDetail(mainProblem, gmRead, evaluation, partnerTeamId),
    balance,
    valueLabel,
    valueMarkerPct,
    fanBacklash,
    fanReasons: humanFanReasons,
    fanHasBackend,
    wantsHasBackend,
    fanSubject: fanHasBackend ? humanFanReasons[0] : "",
    capAfter,
    capBefore,
    capBlockContext,
    dualCap: resolveDualTeamCap({
      evaluation,
      userTeamId,
      partnerTeamId,
      userTeam,
      partnerTeam,
      userOutgoing,
      partnerOutgoing,
      capBefore,
    }),
    blockers,
    mainProblem,
    noTouchConflict,
    partnerOutgoing,
    userOutgoing,
    partnerTeam,
    userTeam,
    netGap,
    metricPrimary,
    fixSuggestions: [],
    fanTone: (hasBackendReview || evaluation?.fan_reaction)
      ? fanBacklashTone(fanBacklash)
      : fansReviewTone(fanMeter),
    balanceTone: isRejected && valueLabel.includes("Close") ? "warn" : "balance",
    gmTone: "gm",
    playerLookup,
  };
  draft.fixSuggestions = buildFixSuggestions(evaluation, draft);
  draft.headlineCause = reviewHeadlineCause(partnerTeam, mainProblem);
  draft.blockerChip = reviewBlockerChipLabel(mainProblem?.primaryKey);
  draft.nextStep = buildNextStepText(draft);
  draft.partnerLabel = partnerShortName(partnerTeam);

  return draft;
}






function TradeReviewValueBar({ asset, evaluation, breakdownSide, breakdownDirection, compact }) {
  const valueItem = resolveReviewAssetValueItem(asset, evaluation, breakdownSide, breakdownDirection);
  const pct = reviewAssetValuePct(valueItem);
  const tierClass = assetValueTierClass(valueItem);
  const label = assetValueLabel(valueItem);
  return (
    <div className={`trade-review-anchor-value ${tierClass} ${compact ? "compact" : ""}`}>
      <span className="trade-review-anchor-value-label">{label !== "UNKNOWN" ? label : "VALUE"}</span>
      <div className="trade-player-value-track">
        <div className="trade-player-value-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function TradeReviewAnchorAsset({
  asset,
  protectedNames,
  meta,
  evaluation,
  breakdownSide,
  breakdownDirection,
  onClick,
  compact,
}) {
  if (!asset) return null;
  const isProtected = asset.type === "player"
    && protectedNames?.has(String(asset.name).toLowerCase());

  if (asset.type === "pick") {
    const origin = resolvePickOriginTeam(asset, meta);
    const range = pickRangeDisplay(asset);
    return (
      <button
        type="button"
        className={`trade-review-anchor-asset pick ${compact ? "compact" : ""}`}
        onClick={onClick}
        title={`${asset.year} Round ${asset.round}`}
      >
        <div className="trade-review-anchor-pick-top">
          <PickIcon round={asset.round} year={asset.year} className="trade-review-anchor-pick-icon" />
          <div className="trade-review-anchor-pick-main">
            <strong>{asset.year} Round {asset.round}</strong>
            <span>{pickReviewShortLabel(asset)}{range ? ` · ${range}` : ""}</span>
          </div>
          <div className="trade-review-anchor-pick-origin">
            {origin.team?.abbr || origin.abbr ? (
              <>
                <TradeLogo team={origin.team} size={compact ? 22 : 28} />
                <span>{origin.abbr || origin.team?.abbr}</span>
              </>
            ) : (
              <span className="trade-review-pick-own-fallback">Owned</span>
            )}
          </div>
        </div>
        <TradeReviewValueBar
          asset={asset}
          evaluation={evaluation}
          breakdownSide={breakdownSide}
          breakdownDirection={breakdownDirection}
          compact={compact}
        />
      </button>
    );
  }

  const role = asset.role || roleFromOverall(asset.ovr, asset.pos);
  const franchise = isFranchisePlayer(asset);
  const ovr = displayOvr(asset);
  const pos = String(asset.pos || "F").toUpperCase();
  const term = formatPlayerTermLabel(asset);

  return (
    <button
      type="button"
      className={`trade-review-anchor-asset player ${compact ? "compact" : ""} ${isProtected ? "protected" : ""}`}
      onClick={onClick}
      title={isProtected ? "Protected — cannot acquire" : "View player"}
    >
      <div className="trade-review-anchor-player-row">
        <div className="trade-review-anchor-shot">
          <PlayerHeadshot
            player={ensurePlayerHeadshotFields(asset)}
            size={compact ? "sm" : "md"}
            className="trade-review-anchor-headshot"
            flag={null}
            number={null}
          />
        </div>
        <div className="trade-review-anchor-body">
          <div className="trade-review-anchor-name-row">
            {franchise ? <em className="trade-review-franchise-mark">★</em> : null}
            <strong className="trade-review-anchor-name">{asset.name}</strong>
          </div>
          <div className="trade-review-anchor-meta">
            <span className={`trade-review-pos-badge trade-pos-icon ${pos === "G" ? "pos-g" : pos === "D" ? "pos-d" : "pos-f"}`}>
              {pos}
            </span>
            <span>{asset.age}Y</span>
            <span>{role}</span>
            <span>{formatPlayerCapLabel(asset)}</span>
            <span className={rightsInfo(asset) ? "trade-review-rights" : undefined} title={rightsInfo(asset)?.title}>{term}</span>
          </div>
          <TradeReviewValueBar
            asset={asset}
            evaluation={evaluation}
            breakdownSide={breakdownSide}
            breakdownDirection={breakdownDirection}
            compact={compact}
          />
          {isProtected ? <span className="trade-review-mini-warn">Protected</span> : null}
        </div>
        {ovr && ovr !== "—" ? (
          <div className="trade-review-anchor-ovr">
            <span>OVR</span>
            <strong>{ovr}</strong>
          </div>
        ) : null}
      </div>
    </button>
  );
}


function TradeReviewPackageSide({
  label,
  team,
  assets,
  protectedNames,
  meta,
  evaluation,
  breakdownSide,
  breakdownDirection,
  onAssetClick,
}) {
  const list = safeArray(assets).filter(Boolean);
  const multi = list.length > 1;
  return (
    <div className="trade-review-package-side anchor">
      <div className="trade-review-side-head">
        <TradeLogo team={team} size={36} />
        <span className="trade-review-side-label">{label}</span>
      </div>
      <div className="trade-review-anchor-assets">
        {list.length ? list.map((a) => (
          <TradeReviewAnchorAsset
            key={`${a.type}-${a.id}`}
            asset={a}
            protectedNames={protectedNames}
            meta={meta}
            evaluation={evaluation}
            breakdownSide={breakdownSide}
            breakdownDirection={breakdownDirection}
            onClick={onAssetClick ? () => onAssetClick(a) : undefined}
            compact={multi}
          />
        )) : <div className="trade-review-anchor-asset empty">Empty</div>}
      </div>
    </div>
  );
}

function TradeReviewValueTile({ label, markerPct, tone, primary }) {
  return (
    <div className={`trade-review-icon-tile balance ${tone} ${primary ? "primary-metric" : "secondary-metric"}`}>
      <span className="trade-review-tile-kicker">Value</span>
      <strong className="trade-review-tile-main">{label}</strong>
      <div className="trade-review-value-track">
        <div className="trade-review-value-center" />
        <div className="trade-review-value-marker" style={{ left: `${markerPct}%` }} />
      </div>
    </div>
  );
}

function TradeReviewCapTile({ capCtx, dualCap, tone, primary, capBlocked }) {
  const dc = dualCap || {};
  const bad = capBlocked || dc.fits === false;
  const userBeforeText = Number.isFinite(dc.userBefore) ? formatMoneyShort(dc.userBefore) : "—";
  const userAfterText = Number.isFinite(dc.userAfter) ? formatMoneyShort(dc.userAfter) : "—";
  const partnerBeforeText = Number.isFinite(dc.partnerBefore) ? formatMoneyShort(dc.partnerBefore) : "—";
  const partnerAfterText = Number.isFinite(dc.partnerAfter) ? formatMoneyShort(dc.partnerAfter) : "—";
  const userDeltaText = formatCapDeltaLabel(dc.userDelta);
  const partnerDeltaText = formatCapDeltaLabel(dc.partnerDelta);
  const overText = bad
    ? (capCtx?.overBy > 0
      ? `${formatMoneyShort(capCtx.overBy)} over cap`
      : `${capCtx?.failingAbbr || dc.partnerAbbr || "Team"} cannot absorb`)
    : "Cap fits";

  return (
    <div className={`trade-review-icon-tile cap ${tone} ${bad ? "bad" : ""} ${primary ? "primary-metric" : "secondary-metric"}`}>
      <span className="trade-review-tile-kicker">Cap Space</span>
      <div className="trade-review-dual-cap">
        <div className="trade-review-dual-cap-row">
          <span className="trade-review-dual-cap-team">{dc.userAbbr || "YOU"}</span>
          <strong className="trade-review-dual-cap-flow">
            {userBeforeText}
            <em>→</em>
            {userAfterText}
          </strong>
          {userDeltaText ? <span className={`trade-review-dual-cap-delta ${dc.userDelta >= 0 ? "pos" : "neg"}`}>{userDeltaText}</span> : null}
        </div>
        <div className="trade-review-dual-cap-row">
          <span className="trade-review-dual-cap-team">{dc.partnerAbbr || "THEM"}</span>
          <strong className="trade-review-dual-cap-flow">
            {partnerBeforeText}
            <em>→</em>
            {partnerAfterText}
          </strong>
          {partnerDeltaText ? <span className={`trade-review-dual-cap-delta ${dc.partnerDelta >= 0 ? "pos" : "neg"}`}>{partnerDeltaText}</span> : null}
        </div>
      </div>
      <div className={`trade-review-cap-verdict ${bad ? "bad" : "good"}`}>{overText}</div>
    </div>
  );
}

function TradeReviewContextRow({ row, playerLookup, onClick }) {
  const player = lookupReviewPlayer(row.name, playerLookup);
  const ovr = player ? displayOvr(player) : null;
  const pos = player ? String(player.pos || "F").toUpperCase() : null;
  return (
    <button type="button" className="trade-review-context-row anchor" onClick={onClick}>
      <span className={`trade-review-want-tag ${String(row.category || "").toLowerCase().replace(/\s+/g, "-")}`}>
        {row.category}
      </span>
      <span className="trade-review-context-text">
        <span className="trade-review-context-name">
          {pos ? (
            <span className={`trade-review-pos-badge sm trade-pos-icon ${pos === "G" ? "pos-g" : pos === "D" ? "pos-d" : "pos-f"}`}>
              {pos}
            </span>
          ) : null}
          {row.name}
        </span>
        <span className="trade-review-context-note">{row.note}</span>
      </span>
      {ovr && ovr !== "—" ? <span className="trade-review-context-ovr">{ovr}</span> : null}
    </button>
  );
}

function TradeReviewLockRow({ row, playerLookup, conflict, onClick }) {
  const player = lookupReviewPlayer(row.name, playerLookup);
  const ovr = player ? displayOvr(player) : null;
  const isConflict = conflict?.has(String(row.name).toLowerCase());
  return (
    <button
      type="button"
      className={`trade-review-context-row lock anchor ${isConflict ? "conflict" : ""}`}
      onClick={onClick}
    >
      <span className="trade-review-lock-tag">{row.tag || "CORE"}</span>
      <span className="trade-review-context-text">
        <span className="trade-review-context-name">{row.name}</span>
        <span className="trade-review-context-note">{row.reason}</span>
      </span>
      {ovr && ovr !== "—" ? <span className="trade-review-context-ovr">{ovr}</span> : null}
    </button>
  );
}

function TradeReviewDrawer({
  evaluation,
  userTeamId,
  partnerTeamId,
  partnerTeam,
  userTeam,
  hasAssets,
  fanMeter,
  tradeMarket,
  tradeHistory,
  comparedAssets,
  meta,
  userOutgoing,
  partnerOutgoing,
  onClose,
  onPropose,
  onReset,
  onRemoveIncoming,
  onRemoveOutgoing,
  onAddUserAsset,
  onViewTeamNeeds,
  onAssetClick,
  proposeDisabled,
  proposeLabel,
  proposeBlockReason,
}) {
  void tradeMarket;
  void tradeHistory;
  void comparedAssets;
  void fanMeter;
  const [wantsExpanded, setWantsExpanded] = useState(false);
  const [noTouchExpanded, setNoTouchExpanded] = useState(false);

  if (!evaluation && !hasAssets) return null;

  const rd = resolveTradeReviewData({
    evaluation,
    fanMeter,
    userTeamId,
    partnerTeamId,
    partnerTeam,
    userTeam,
    userOutgoing,
    partnerOutgoing,
    meta,
  });
  const playerLookup = rd.playerLookup;
  const protectedSet = new Set(rd.untouchableRows.map((r) => String(r.name).toLowerCase()));
  const conflictSet = new Set(rd.noTouchConflict.map((n) => String(n).toLowerCase()));
  const fanPct = clamp(Math.round(Number(rd.fanBacklash.score) || 0), 0, 100);
  void fanPct;
  const accepted = rd.resultTone === "good";
  const showNoTouchExpanded = noTouchExpanded || rd.noTouchConflict.length > 0;
  const visibleWants = wantsExpanded ? rd.wantsRanked : rd.wantsRanked.slice(0, 3);
  const visibleLocks = showNoTouchExpanded ? rd.untouchableRows : rd.untouchableRows.slice(0, 2);
  const capPrimary = rd.metricPrimary === "cap";
  const wantsHidden = Math.max(0, rd.wantsRanked.length - 3);
  const locksHidden = Math.max(0, rd.untouchableRows.length - 2);
  const proposeReason = proposeDisabledReasonLabel(rd, proposeBlockReason);
  const fanReason = rd.fanHasBackend ? (rd.fanReasons[0] || "") : "";
  const partnerLabel = rd.partnerLabel || partnerShortName(partnerTeam);
  const wantsSummary = rd.wantsHasBackend && rd.wants?.summary
    && !String(rd.wants.summary).toLowerCase().includes("no clear")
    ? rd.wants.summary
    : "";

  const handleFixAction = (suggestion) => {
    if (suggestion.action === "remove" && suggestion.playerName) {
      if (suggestion.side === "outgoing" && onRemoveOutgoing) {
        onRemoveOutgoing(suggestion.playerName);
      } else if (onRemoveIncoming) {
        onRemoveIncoming(suggestion.playerName);
      }
      onClose();
      return;
    }
    if (suggestion.action === "retain") {
      onClose();
      return;
    }
    if (suggestion.addAsset && onAddUserAsset) {
      onAddUserAsset(suggestion.addAsset);
    }
    onClose();
  };

  const capTile = (
    <TradeReviewCapTile
      capCtx={rd.capBlockContext}
      dualCap={rd.dualCap}
      tone={rd.capAfter.tone || "neutral"}
      primary={capPrimary}
      capBlocked={rd.mainProblem?.primaryKey === "CAP"}
    />
  );
  const valueTile = (
    <TradeReviewValueTile
      label={rd.valueLabel}
      markerPct={rd.valueMarkerPct}
      tone={rd.balanceTone}
      primary={!capPrimary && rd.metricPrimary === "value"}
    />
  );

  return (
    <div className="trade-review-overlay" onClick={onClose}>
      <div className="trade-review-shell trade-review-board" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="trade-review-x" onClick={onClose} aria-label="Close">×</button>

        <header className="trade-review-board-head trade-review-team-head">
          <TradeLogo team={userTeam} size={40} />
          <div className="trade-review-title-block">
            <h2>Trade Review</h2>
            <div className="trade-review-team-matchup">
              <strong>{userTeam?.abbr || "YOU"}</strong>
              <span className="trade-review-match-arrow">→</span>
              <strong>{partnerTeam?.abbr || "THEM"}</strong>
            </div>
          </div>
          <TradeLogo team={partnerTeam} size={72} />
        </header>

        <div className="trade-review-board-main">
          <TradeReviewPackageSide
            label="You Send"
            team={userTeam}
            assets={userOutgoing}
            protectedNames={protectedSet}
            meta={meta}
            evaluation={evaluation}
            breakdownSide="user"
            breakdownDirection="outgoing"
            onAssetClick={onAssetClick}
          />

          <div className="trade-review-verdict-stack">
            <div className={`trade-review-verdict-core ${rd.resultTone}`}>
              <strong className="trade-review-result-word">{rd.resultLabel}</strong>
              {!accepted ? (
                <>
                  <p className="trade-review-headline-cause">{rd.headlineCause}</p>
                  <span className="trade-review-blocker-chip">{rd.blockerChip}</span>
                </>
              ) : (
                <p className="trade-review-headline-cause">{rd.headlineCause}</p>
              )}
            </div>

            {rd.noTouchConflict.length ? (
              <div className="trade-review-hard-banner">
                Cannot acquire {rd.noTouchConflict.map(playerLastName).join(", ")}
              </div>
            ) : null}

            {!accepted && rd.fixSuggestions.length ? (
              <div className="trade-review-fix-actions large">
                {rd.fixSuggestions.map((s) => (
                  <button
                    key={`${s.label}-${s.action}-${s.rank}`}
                    type="button"
                    className={`trade-review-fix-btn large ${s.type} ${s.rank === 1 ? "best" : ""}`}
                    onClick={() => handleFixAction(s)}
                  >
                    <strong>{s.label}</strong>
                    {s.text ? <span>{s.text}</span> : null}
                  </button>
                ))}
              </div>
            ) : null}

            {!accepted ? (
              <div className="trade-review-next-step">
                <span className="trade-review-next-step-label">Next Step</span>
                <p>{rd.nextStep}</p>
              </div>
            ) : null}
          </div>

          <TradeReviewPackageSide
            label="You Get"
            team={partnerTeam}
            assets={partnerOutgoing}
            protectedNames={protectedSet}
            meta={meta}
            evaluation={evaluation}
            breakdownSide="user"
            breakdownDirection="incoming"
            onAssetClick={onAssetClick}
          />
        </div>

        <div className="trade-review-icon-grid trade-review-icon-grid-4">
          {capPrimary ? capTile : valueTile}
          {capPrimary ? valueTile : capTile}
          <div className={`trade-review-icon-tile gm ${rd.gmTone} secondary-metric`}>
            <span className="trade-review-tile-kicker">Partner GM</span>
            <strong className="trade-review-tile-main">{rd.gmDisplay}</strong>
            {rd.gmDetail ? <span className="trade-review-tile-detail">{rd.gmDetail}</span> : null}
          </div>
          <div className={`trade-review-icon-tile fans ${rd.fanTone} secondary-metric`}>
            <span className="trade-review-tile-kicker">Fan Heat</span>
            <strong className="trade-review-tile-main">{rd.fanBacklash.label}</strong>
            {fanReason ? <span className="trade-review-fan-subject">{fanReason}</span> : null}
          </div>
        </div>

        <div className="trade-review-negot-context compact">
          <section className="trade-review-context-panel compact">
            <div className="trade-review-context-head">
              <h3>{partnerLabel} Wants</h3>
              {wantsHidden > 0 && !wantsExpanded ? (
                <button type="button" className="trade-review-expand-btn" onClick={() => setWantsExpanded(true)}>
                  +{wantsHidden} more
                </button>
              ) : wantsExpanded && rd.wantsRanked.length > 3 ? (
                <button type="button" className="trade-review-expand-btn" onClick={() => setWantsExpanded(false)}>
                  Less
                </button>
              ) : null}
            </div>
            {wantsSummary ? <p className="trade-review-panel-lead">{wantsSummary}</p> : null}
            {visibleWants.length ? visibleWants.map((row) => (
              <TradeReviewContextRow
                key={row.name}
                row={row}
                playerLookup={playerLookup}
                onClick={onViewTeamNeeds}
              />
            )) : (
              <p className="trade-review-panel-empty">
                {rd.wantsHasBackend ? "No specific targets listed." : "Run trade check for partner asks."}
              </p>
            )}
          </section>

          <section className={`trade-review-context-panel compact ${rd.noTouchConflict.length ? "alert" : ""}`}>
            <div className="trade-review-context-head">
              <h3>{partnerLabel} No-Touch List</h3>
              {locksHidden > 0 && !showNoTouchExpanded ? (
                <button type="button" className="trade-review-expand-btn" onClick={() => setNoTouchExpanded(true)}>
                  +{locksHidden} more
                </button>
              ) : showNoTouchExpanded && rd.untouchableRows.length > 2 ? (
                <button type="button" className="trade-review-expand-btn" onClick={() => setNoTouchExpanded(false)}>
                  Less
                </button>
              ) : null}
            </div>
            {visibleLocks.length ? visibleLocks.map((row) => (
              <TradeReviewLockRow
                key={row.name}
                row={row}
                playerLookup={playerLookup}
                conflict={conflictSet}
                onClick={onAssetClick ? () => onAssetClick(lookupReviewPlayer(row.name, playerLookup)) : undefined}
              />
            )) : (
              <p className="trade-review-panel-empty">No protected core listed.</p>
            )}
          </section>
        </div>

        <footer className="trade-review-footer trade-review-footer-negotiate">
          <button type="button" className="trade-review-btn secondary" onClick={onReset}>Reset Deal</button>
          <button type="button" className="trade-review-btn adjust-primary" onClick={onClose}>
            Adjust Package
          </button>
          <button
            type="button"
            className={`trade-review-btn propose ${accepted ? "ready" : "blocked"}`}
            disabled={proposeDisabled || !accepted}
            onClick={onPropose}
          >
            <span className="trade-review-btn-label">{proposeLabel || "Propose Trade"}</span>
            {!accepted && proposeReason ? (
              <em className="trade-review-btn-block-reason">{proposeReason}</em>
            ) : null}
          </button>
        </footer>
      </div>
    </div>
  );
}

/* ── Market desk: league read, partner GM read, market board ─────────── */

function marketSideOf(team) {
  const label = String(team?.tradeDirectionLabel || team?.direction || "").toUpperCase();
  if (/SELL|REBUILD|RETOOL|TANK|DECLIN/.test(label)) return "seller";
  if (/CONTEND|BUYER|WIN/.test(label)) return "buyer";
  return "neutral";
}

const MARKET_APPETITE = {
  seller: {
    wants: "Picks, prospects & cap relief",
    avoids: "Aging or expensive veterans",
    tip: "Lead with futures. Taking back salary buys a discount.",
  },
  buyer: {
    wants: "NHL-ready talent & rentals",
    avoids: "Long-term projects",
    tip: "They pay a premium for help now, especially near the deadline.",
  },
  neutral: {
    wants: "Hockey trades that fill a need",
    avoids: "Overpaying in value",
    tip: "Match their need list and keep the value gap close.",
  },
};

const TRADE_JUDGING_STEPS = [
  ["Value", "Their GM compares incoming vs outgoing trade value."],
  ["Cap", "Both sides must stay cap- and roster-legal after the deal."],
  ["Fit", "Filling a team need raises a player's value to them."],
  ["Mood", "GM style, leverage, and fan heat decide close calls."],
];

function tradeRecordHeadline(t) {
  if (t?.headline) return String(t.headline);
  const teams = safeArray(t?.participating_teams).map((id) => inferLogoAbbr(id, id));
  return teams.length ? `${teams.join(" ↔ ")} complete a trade` : "Trade completed";
}


/** League-wide player search: pick a name, land in talks with his club, him on the table. */
function PlayerJump({ meta, onPick }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const userTid = String(meta?.userTeamId || "");
  const teamById = useMemo(() => Object.fromEntries(safeArray(meta?.teams).map((t) => [String(t.id), t])), [meta?.teams]);
  const hits = useMemo(() => {
    const needle = q.trim().toLowerCase();
    if (needle.length < 2) return [];
    const out = [];
    Object.entries(meta?.players || {}).forEach(([tid, rows]) => {
      if (String(tid) === userTid) return;
      safeArray(rows).forEach((p) => {
        const nm = String(p?.name || "").toLowerCase();
        if (nm.includes(needle)) out.push({ tid: String(tid), p });
      });
    });
    return out.sort((a, b) => (Number(b.p.ovr) || 0) - (Number(a.p.ovr) || 0)).slice(0, 8);
  }, [q, meta?.players, userTid]);
  return (
    <div className="kd-jump">
      <input
        value={q}
        placeholder="Find any player…"
        aria-label="Find a player to trade for"
        onChange={(e) => { setQ(e.target.value); setOpen(true); }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
      />
      {open && hits.length ? (
        <ul className="kd-jump-list" role="listbox">
          {hits.map(({ tid, p }) => {
            const t = teamById[tid];
            return (
              <li key={`${tid}-${p.id}`}>
                <button
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => { onPick(tid, p); setQ(""); setOpen(false); }}
                >
                  <b>{Math.round(Number(p.ovr) || 0) || "—"}</b>
                  <span><strong>{p.name}</strong><small>{p.position || p.pos || ""} · {t?.abbr || tid} · {formatMoneyM(p.capHit)}</small></span>
                  <em>Trade for him ›</em>
                </button>
              </li>
            );
          })}
        </ul>
      ) : null}
    </div>
  );
}

/** League-wide player search with real filters; "Trade for him" opens talks with him on the table. */
function LeagueSearch({ meta, onPick, onClose }) {
  const userTid = String(meta?.userTeamId || "");
  const teams = safeArray(meta?.teams);
  const teamById = useMemo(() => Object.fromEntries(teams.map((t) => [String(t.id), t])), [teams]);
  const [q, setQ] = useState("");
  const [pos, setPos] = useState("ALL");
  const [club, setClub] = useState("ALL");
  const [minors, setMinors] = useState(false);
  const [f, setF] = useState({ ...POOL_FILTER_DEFAULT, hideBlocked: true });
  const [sortKey, setSortKey] = useState("value");
  const [asc, setAsc] = useState(false);
  const [limit, setLimit] = useState(60);
  const dirOf = (t) => {
    const d = String(t?.tradeDirectionLabel || t?.direction || "").toLowerCase();
    if (/rebuild|sell|retool|tank/.test(d)) return "sell";
    if (/contend|buy|cup|win/.test(d)) return "buy";
    return "mid";
  };
  const all = useMemo(() => {
    const out = [];
    const add = (src) => Object.entries(src || {}).forEach(([tid, rows]) => {
      if (String(tid) === userTid) return;
      safeArray(rows).forEach((p) => out.push({ tid: String(tid), p }));
    });
    add(meta?.players);
    if (minors) { add(meta?.affiliates); add(meta?.prospects); }
    const seen = new Set();
    return out.filter(({ p }) => { const k = String(p.id); if (seen.has(k)) return false; seen.add(k); return true; });
  }, [meta?.players, meta?.affiliates, meta?.prospects, minors, userTid]);
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : -1);
    const by = {
      value: (r) => num(poolPlayerValueScore(r.p)), ovr: (r) => num(parseInt(displayOvr(r.p), 10)), pts: (r) => num(r.p.pts),
      age: (r) => -num(r.p.age), cap: (r) => num(r.p.capHit), term: (r) => num(r.p.years),
    }[sortKey];
    return all
      .filter(({ tid, p }) => {
        const ps = String(p.pos || p.position || "").toUpperCase();
        if (pos === "C" && ps !== "C") return false;
        if (pos === "W" && !/^(LW|RW|W)$/.test(ps)) return false;
        if (pos === "D" && ps !== "D") return false;
        if (pos === "G" && ps !== "G") return false;
        if (club === "sell" || club === "buy" || club === "mid") { if (dirOf(teamById[tid]) !== club) return false; }
        else if (club !== "ALL" && tid !== club) return false;
        if (needle && !String(p.name || "").toLowerCase().includes(needle)) return false;
        return poolFilterPass(p, f);
      })
      .sort((a, b) => (asc ? by(a) - by(b) : by(b) - by(a)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [all, q, pos, club, f, sortKey, asc, teamById]);
  const peak = useMemo(() => Math.max(1, ...rows.slice(0, 200).map((r) => poolPlayerValueScore(r.p) || 0)), [rows]);
  const head = (key, label) => (
    <button type="button" className={sortKey === key ? "is-on" : ""} onClick={() => (sortKey === key ? setAsc((v) => !v) : (setSortKey(key), setAsc(key === "age")))}>
      {label}{sortKey === key ? (asc ? " ▲" : " ▼") : ""}
    </button>
  );
  return (
    <div className="kd-ls-backdrop" role="dialog" aria-modal="true" aria-label="League player search" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <section className="kd-ls">
        <header className="kd-ls-head">
          <h2>League player search <small>{rows.length} match{rows.length === 1 ? "" : "es"}</small></h2>
          <button type="button" className="kd-ls-x" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <div className="kd-ls-tools">
          <input type="search" autoFocus placeholder="Name…" value={q} onChange={(e) => setQ(e.target.value)} />
          <div className="kd-chips">
            {["ALL", "C", "W", "D", "G"].map((k) => <button key={k} type="button" className={`kd-chip${pos === k ? " is-on" : ""}`} onClick={() => setPos(k)}>{k === "ALL" ? "All" : k}</button>)}
          </div>
          <select value={club} onChange={(e) => setClub(e.target.value)} aria-label="Team">
            <option value="ALL">All clubs</option>
            <option value="sell">Sellers / rebuilding</option>
            <option value="mid">Bubble clubs</option>
            <option value="buy">Contenders</option>
            {teams.filter((t) => String(t.id) !== userTid).map((t) => <option key={t.id} value={String(t.id)}>{t.name || t.abbr}</option>)}
          </select>
          <label className="kd-pf-check"><input type="checkbox" checked={minors} onChange={(e) => setMinors(e.target.checked)} />AHL & prospects</label>
        </div>
        <PoolFilterBar value={f} onChange={setF} compact />
        <div className="kd-ls-table">
          <div className="kd-ls-row is-head">
            {head("ovr", "OVR")}<span>Player</span>{head("age", "Age")}<span>Club</span>{head("pts", "Season")}{head("cap", "Cap")}{head("term", "Yrs")}{head("value", "Value")}<span />
          </div>
          {rows.slice(0, limit).map(({ tid, p }) => {
            const t = teamById[tid];
            const v = poolPlayerValueScore(p) || 0;
            const ps = String(p.pos || p.position || "");
            const line = ps === "G" ? (p.gp ? `${p.gp} GP` : "—") : (p.gp != null ? `${p.gp}GP ${p.g ?? 0}-${p.a ?? 0}-${p.pts ?? 0}` : "—");
            return (
              <div key={`${tid}-${p.id}`} className={`kd-ls-row${p.tradeable === false ? " is-blocked" : ""}`}>
                <b className="kd-ls-ovr">{parseInt(displayOvr(p), 10) || "—"}</b>
                <span className="kd-ls-who"><strong>{p.name}</strong><small>{ps}{p.is_injured ? " · INJ" : ""}{p.protection && p.protection !== "None" ? ` · ${p.protection}` : ""}{p.type === "prospect" || String(p.orgLevel || "nhl").toLowerCase() !== "nhl" ? " · minors" : ""}</small></span>
                <span>{p.age || "—"}</span>
                <span className="kd-ls-club">{t ? renderTradeLogo(t, 22) : null}<small>{t?.abbr || tid}</small></span>
                <span className="kd-ls-line">{line}</span>
                <span>{formatMoneyM(p.capHit)}</span>
                <span>{p.years || "—"}</span>
                <span className="kd-ls-val"><s style={{ width: `${Math.max(3, Math.min(100, (v / peak) * 100))}%` }} /><small>{Math.round(v)}</small></span>
                <button type="button" className="kd-ls-go" disabled={p.tradeable === false} title={p.tradeBlockReason || "Open talks with him on the table"} onClick={() => { onPick(tid, p); onClose(); }}>Trade for ›</button>
              </div>
            );
          })}
          {rows.length > limit ? <button type="button" className="kd-ls-more" onClick={() => setLimit((n) => n + 60)}>Show more ({rows.length - limit} left)</button> : null}
          {!rows.length ? <p className="kd-empty">Nobody fits those filters.</p> : null}
        </div>
      </section>
    </div>
  );
}

/** Cap at a glance while you build: before/after for both clubs, roster count, and one-click fixes. */
function CapPlanner({ meta, userTeam, partnerTeam, leftAssets, rightAssets, onRetain, onAddUser, onAddPartner }) {
  if (!userTeam || !partnerTeam) return null;
  const out = safeArray(leftAssets).filter(Boolean);
  const inc = safeArray(rightAssets).filter(Boolean);
  if (!out.length && !inc.length) return null;
  const capOf = (a) => (a?.type === "player" ? (Number(a.capHit) || 0) * (1 - (Number(a.retained_pct) || 0) / 100) : 0);
  const sum = (arr) => arr.reduce((t, a) => t + capOf(a), 0);
  const uNow = Number(userTeam.capSpace);
  const pNow = Number(partnerTeam.capSpace);
  const uAfter = Number.isFinite(uNow) ? uNow + sum(out) - sum(inc) : null;
  const pAfter = Number.isFinite(pNow) ? pNow + sum(inc) - sum(out) : null;
  const isNhl = (a) => a?.type === "player" && String(a.orgLevel || a.assignment_level || "nhl").toLowerCase() === "nhl";
  const uRoster = Number(userTeam.rosterCount) || 0;
  const uRosterAfter = uRoster - out.filter(isNhl).length + inc.filter((a) => a?.type === "player").length;
  const used = new Set([...out, ...inc].map((a) => `${a.type}-${a.id}`));
  const fixes = [];
  const fmt = (v) => formatMoneyM(v);
  if (uAfter != null && uAfter < 0) {
    const over = -uAfter;
    safeArray(rightAssets).forEach((a, i) => {
      if (!a || a.type !== "player" || (Number(a.retained_pct) || 0) >= 50) return;
      const save = (Number(a.capHit) || 0) * (0.5 - (Number(a.retained_pct) || 0) / 100);
      if (pAfter != null && pAfter - save < 0) return;
      fixes.push({ key: `ret-r-${i}`, text: `Ask ${partnerTeam.abbr} to keep 50% of ${a.name}`, gain: save, fixes: save >= over, run: () => onRetain("right", i, 50) });
    });
    safeArray(meta?.players?.[userTeam.id])
      .filter((p) => !used.has(`player-${p.id}`) && p.tradeable !== false && (Number(p.capHit) || 0) >= over * 0.6)
      .sort((a, b) => (Number(a.capHit) || 0) - (Number(b.capHit) || 0) || (Number(a.value) || 0) - (Number(b.value) || 0))
      .slice(0, 2)
      .forEach((p) => {
        const cap = Number(p.capHit) || 0;
        fixes.push({ key: `send-${p.id}`, text: `Send ${p.name} back (${fmt(cap)})`, gain: cap, fixes: cap >= over && (pAfter == null || pAfter - cap >= 0), run: () => onAddUser(p) });
      });
  }
  if (pAfter != null && pAfter < 0) {
    const over = -pAfter;
    safeArray(leftAssets).forEach((a, i) => {
      if (!a || a.type !== "player" || (Number(a.retained_pct) || 0) >= 50) return;
      const save = (Number(a.capHit) || 0) * (0.5 - (Number(a.retained_pct) || 0) / 100);
      if (uAfter != null && uAfter - save < 0) return;
      fixes.push({ key: `ret-l-${i}`, text: `Keep 50% of ${a.name}'s salary`, gain: save, fixes: save >= over, run: () => onRetain("left", i, 50) });
    });
    safeArray(meta?.players?.[partnerTeam.id])
      .filter((p) => !used.has(`player-${p.id}`) && p.tradeable !== false && (Number(p.capHit) || 0) >= over * 0.6)
      .sort((a, b) => (Number(a.capHit) || 0) - (Number(b.capHit) || 0))
      .slice(0, 2)
      .forEach((p) => {
        const cap = Number(p.capHit) || 0;
        fixes.push({ key: `take-${p.id}`, text: `Take back ${p.name} (${fmt(cap)})`, gain: cap, fixes: cap >= over && (uAfter == null || uAfter - cap >= 0), run: () => onAddPartner(p) });
      });
  }
  const tone = (v) => (v == null ? "" : v < 0 ? "is-bad" : v < 1 ? "is-warn" : "is-ok");
  return (
    <section className={`kd-cap${(uAfter ?? 0) < 0 || (pAfter ?? 0) < 0 ? " is-over" : ""}`} aria-label="Cap check">
      <div className="kd-cap-row">
        <div className={`kd-cap-cell ${tone(uAfter)}`}>
          <em>{userTeam.abbr || "You"} cap room</em>
          <b>{fmt(uNow)} <i>→</i> {fmt(uAfter)}</b>
        </div>
        <div className={`kd-cap-cell ${tone(pAfter)}`}>
          <em>{partnerTeam.abbr || "Them"} cap room</em>
          <b>{fmt(pNow)} <i>→</i> {fmt(pAfter)}</b>
        </div>
        <div className={`kd-cap-cell ${uRosterAfter > 23 ? "is-warn" : "is-ok"}`}>
          <em>Your NHL roster</em>
          <b>{uRoster} <i>→</i> {uRosterAfter}<small>/23</small></b>
        </div>
      </div>
      {(uAfter != null && uAfter < 0) || (pAfter != null && pAfter < 0) ? (
        <div className="kd-cap-fix">
          <strong>
            {uAfter != null && uAfter < 0 ? `You'd be ${fmt(-uAfter)} over the cap.` : `${partnerTeam.abbr} would be ${fmt(-pAfter)} over the cap.`} Quick fixes:
          </strong>
          {fixes.length ? (
            <div className="kd-cap-fix-list">
              {fixes.slice(0, 4).map((f) => (
                <button key={f.key} type="button" className={f.fixes ? "is-fix" : ""} onClick={f.run}>
                  {f.text}<small>{f.fixes ? "fixes it" : `saves ${fmt(f.gain)}`}</small>
                </button>
              ))}
            </div>
          ) : (
            <span className="kd-cap-none">No single move fixes it. Take less salary back or add more of your contracts.</span>
          )}
        </div>
      ) : uRosterAfter > 23 ? (
        <p className="kd-cap-note">You'd be at {uRosterAfter} NHL players. The trade still goes through; send someone down before the next game.</p>
      ) : null}
    </section>
  );
}

function MarketPulseStrip({ tradeMarket, teams, userTeamId }) {
  const phase = clamp(Number(tradeMarket?.deadline_phase) || 0, 0, 1);
  const others = safeArray(teams).filter((t) => String(t.id) !== String(userTeamId));
  const buyers = others.filter((t) => marketSideOf(t) === "buyer").length;
  const sellers = others.filter((t) => marketSideOf(t) === "seller").length;
  const share = buyers + sellers > 0 ? buyers / (buyers + sellers) : 0.5;
  const [head, tip] = share >= 0.62
    ? ["Seller's market", "More clubs are buying, so your veterans fetch more."]
    : share <= 0.38
      ? ["Buyer's market", "More clubs are selling, so players cost less."]
      : ["Balanced market", "Prices are normal. Fit decides close deals."];
  const recent = safeArray(tradeMarket?.recent_trades).slice(0, 6);
  return (
    <div className="kd-pulse">
      <p><strong>{head}</strong> {tip}</p>
      <div className="kd-pulse-deadline">
        <span>Trade deadline</span>
        <i aria-hidden="true"><s style={{ width: `${Math.round(phase * 100)}%` }} /></i>
        <b>{phase >= 1 ? "Passed" : phase > 0 ? `${Math.round(phase * 100)}% of the way` : "Far off"}</b>
      </div>
      <div className="kd-pulse-wire">
        {recent.length ? (
          <>
            <b>Latest trades</b>
            {recent.map((t, i) => (
              <span key={t.trade_id || i} className={t.user_involved ? "is-user" : ""}>{tradeRecordHeadline(t)}</span>
            ))}
          </>
        ) : (
          <span>No trades yet this season</span>
        )}
      </div>
    </div>
  );
}


/** GM-to-GM talk before you propose: feel them out, sell a player, get a showcase request. */
function TradeTalkPanel({ meta, partnerId, partnerTeam }) {
  const [talk, setTalk] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [open, setOpen] = useState(false);
  const [picking, setPicking] = useState(null);
  const [pick, setPick] = useState("");
  const logRef = useRef(null);
  const userTid = String(meta?.userTeamId || "");

  useEffect(() => {
    if (!partnerId || !open) return undefined;
    let alive = true;
    setErr("");
    getTradeTalk(partnerId).then((t) => { if (alive) setTalk(t); }).catch(() => { if (alive) setTalk(null); });
    return () => { alive = false; };
  }, [partnerId, open]);
  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [talk?.log?.length]);

  const rosterFor = (tid) => safeArray(meta?.players?.[tid])
    .slice()
    .sort((a, b) => (Number(b.ovr) || 0) - (Number(a.ovr) || 0));
  const run = async (tac, playerId = "") => {
    setBusy(true);
    setErr("");
    try {
      const res = await tradeTalk(partnerId, tac, playerId);
      setTalk(res?.talk || null);
      setPicking(null);
      setPick("");
    } catch (e) {
      setErr(e?.response?.data?.detail || "The line went dead.");
    } finally {
      setBusy(false);
    }
  };
  if (!partnerId || !partnerTeam) return null;
  const tactics = safeArray(talk?.tactics);
  const pickList = picking ? rosterFor(picking.pick === "mine" ? userTid : String(partnerId)) : [];
  return (
    <section className={`kd-talk tt${open ? " is-open" : ""}`} aria-label="Talk to their GM">
      <button type="button" className="tt-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span><b>Talk to {talk?.gm || `the ${partnerTeam.abbr || partnerTeam.name} GM`}</b><small>{talk ? `${talk.relation?.tier || "Neutral"}. ${talk.moves_left} of ${talk.moves_max} talks left` : "A good talk can earn a better price"}</small></span>
        <i>{open ? "Hang up" : "Call"}</i>
      </button>
      {open ? (
        <div className="tt-body">
          <div className="tt-log" ref={logRef} aria-live="polite">
            {safeArray(talk?.log).length
              ? safeArray(talk.log).map((l, i) => <p key={i} className={`is-${l.who}`}>{l.text}</p>)
              : <p className="is-note">Pick something to say. You get {talk?.moves_max ?? 3} talks with each GM every {talk?.window_days ?? 14} days.</p>}
          </div>
          <div className="tt-say">
            {err ? <p className="tt-err" role="alert">{err}</p> : null}
            {picking ? (
              <div className="tt-pick">
                <label>{picking.label}
                  <select value={pick} onChange={(e) => setPick(e.target.value)}>
                    <option value="">Choose a player</option>
                    {pickList.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.pos || p.position}, {Math.round(Number(p.ovr) || 0)}</option>)}
                  </select>
                </label>
                <button type="button" className="is-go" disabled={busy || !pick} onClick={() => run(picking.id, pick)}>Say it</button>
                <button type="button" onClick={() => { setPicking(null); setPick(""); }}>Back</button>
              </div>
            ) : tactics.map((t) => (
              <button key={t.id} type="button" disabled={busy || Boolean(t.locked)} onClick={() => (t.pick ? setPicking(t) : run(t.id))}>
                <b>{t.label}</b>
                <small>{t.locked || t.hint}</small>
              </button>
            ))}
          </div>
          {safeArray(talk?.effects).length || safeArray(talk?.showcases).length || talk?.revealed?.needs ? (
            <ul className="tt-know">
              {talk?.revealed?.needs ? (
                <li>
                  They are {talk.revealed.direction === "contend" ? "buying" : talk.revealed.direction === "rebuild" ? "selling" : "undecided"}
                  {talk.revealed.needs.length ? `, short at ${talk.revealed.needs.join(", ")}` : ""}
                  {safeArray(talk.revealed.movable).length ? `, and would move ${talk.revealed.movable.map((m) => m.name).join(", ")}` : ""}
                </li>
              ) : null}
              {safeArray(talk?.effects).map((e, i) => <li key={i} className={e.good ? "is-good" : "is-bad"}>{e.text}</li>)}
              {safeArray(talk?.showcases).map((sc) => (
                <li key={sc.player_id} className={sc.result === "passed" ? "is-good" : sc.result === "failed" ? "is-bad" : ""}>
                  They are watching {sc.name}. {sc.result === "passed" ? "He passed." : sc.result === "failed" ? "He did not impress them." : `${sc.played || 0} of ${sc.games} games played${sc.points ? `, ${sc.got || 0} of ${sc.points} points` : ""}.`}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function PartnerReadCard({ team, interest, info, children = null }) {
  if (!team) return null;
  const side = marketSideOf(team);
  const appetite = MARKET_APPETITE[side];
  const needs = safeArray(info?.needs).slice(0, 3);
  const surplus = safeArray(info?.surplus).slice(0, 2);
  const leverage = team.marketPressure?.tradeLeverageHint || team.marketPressure?.label || "";
  const hue = Number.isFinite(Number(team.hue)) ? Number(team.hue) : 210;
  return (
    <div className={`kd-gm side-${side}`} style={{ "--kd-team": `hsl(${hue} 62% 46%)` }}>
      <div className="kd-gm-body">
        <div className="kd-gm-who">
          <strong>{team.gmPersonality || "Pragmatic Dealer"}</strong>
          <span className={`kd-gm-side side-${side}`}>{side === "seller" ? "Seller" : side === "buyer" ? "Buyer" : "On the fence"}</span>
          {leverage ? <span className="kd-gm-lev">{leverage}</span> : null}
          <details className="kd-gm-how">
            <summary>How he judges</summary>
            <ol>
              {TRADE_JUDGING_STEPS.map(([k, v]) => (
                <li key={k}><strong>{k}</strong><span>{v}</span></li>
              ))}
            </ol>
          </details>
          {interest != null ? (
            <span className="kd-gm-interest" title="How close their GM is to yes">
              Interest <b>{Math.round(interest * 100)}%</b>
            </span>
          ) : null}
        </div>
        <dl className="kd-gm-read">
          <div className="is-want"><dt>Wants</dt><dd>{appetite.wants}</dd></div>
          <div className="is-avoid"><dt>Avoids</dt><dd>{appetite.avoids}</dd></div>
          {needs.length ? <div className="is-need"><dt>Needs</dt><dd>{needs.join(", ")}</dd></div> : null}
          {surplus.length ? <div className="is-has"><dt>Can spare</dt><dd>{surplus.join(", ")}</dd></div> : null}
        </dl>
      </div>
      {children}
    </div>
  );
}

function marketBlockPlayers(meta, teamId, limit = 2) {
  return safeArray(meta?.players?.[teamId])
    .filter((p) => p && p.tradeable !== false && Number.isFinite(Number(p.tradeValue)))
    .sort((a, b) => Number(b.tradeValue) - Number(a.tradeValue))
    .slice(0, limit);
}

// "3 yrs" / "Entry-level" / "RFA": contract length in plain words.
function plainTerm(asset) {
  const t = assetCardTermLabel(asset);
  return t === "ELC" ? "Entry-level" : t.replace(/ YRS?$/, (m) => m.toLowerCase());
}

function MarketTeamRow({ team, onOpenTalks, isPartner, info, meta }) {
  const side = marketSideOf(team);
  const hue = Number.isFinite(Number(team.hue)) ? Number(team.hue) : 210;
  const cap = Number(team.capSpace);
  const needs = safeArray(info?.needs).slice(0, 3);
  const surplus = safeArray(info?.surplus).slice(0, 2);
  const block = marketBlockPlayers(meta, team.id, 2);
  return (
    <article
      className={`kd-mcard side-${side}${isPartner ? " is-partner" : ""}`}
      style={{ "--kd-team": `hsl(${hue} 62% 46%)`, "--kd-team-dk": `hsl(${hue} 60% 24%)` }}
    >
      <header className="kd-mcard-head">
        <span className="kd-mcard-logo"><TradeLogo team={team} size={34} /></span>
        <span className="kd-mcard-who">
          <strong>{team.name}</strong>
          <em>{team.tradeDirectionLabel || team.direction || "—"}{team.record ? ` · ${team.record}` : ""}</em>
        </span>
        <span className="kd-mcard-odds"><b>{team.playoffOdds != null ? `${team.playoffOdds}%` : "—"}</b><em>playoff odds</em></span>
      </header>
      <dl className="kd-mcard-facts">
        <div><dt>Cap space</dt><dd className={cap < 1 ? "is-tight" : ""}>{Number.isFinite(cap) ? formatMoneyM(cap) : "—"}</dd></div>
        <div><dt>Needs</dt><dd>{needs.length ? needs.join(", ") : "No clear holes"}</dd></div>
        {surplus.length ? <div><dt>Can spare</dt><dd>{surplus.join(", ")}</dd></div> : null}
        <div><dt>GM</dt><dd>{team.gmPersonality || "Pragmatic Dealer"}</dd></div>
        <div><dt>Style</dt><dd><TeamIdentityTag teamId={team.id} abbr={team.abbr} name={team.name} compact /></dd></div>
      </dl>
      {block.length ? (
        <div className="kd-mcard-block">
          <strong>{side === "seller" ? "On the block" : "Best assets"}</strong>
          {block.map((p) => (
            <span key={p.id} className="kd-mcard-chip">
              <b>{p.name}</b>
              <span>{p.pos || "—"}</span>
              <span>{displayOvr(p)} OVR</span>
              <span>{plainTerm(p)}</span>
            </span>
          ))}
        </div>
      ) : null}
      <button type="button" className="kd-go is-sm is-wide" onClick={() => onOpenTalks(team.id)}>
        {isPartner ? "Back to deal" : "Start a deal"}
      </button>
    </article>
  );
}

function MarketBoard({ teams, userTeamId, partnerId, tradeMarket, onOpenTalks, needsIndex = {}, meta = null }) {
  const [sort, setSort] = useState("cap");
  const others = safeArray(teams).filter((t) => String(t.id) !== String(userTeamId));
  const sorter = (a, b) =>
    sort === "cap"
      ? (Number(b.capSpace) || 0) - (Number(a.capSpace) || 0)
      : (Number(b.playoffOdds) || 0) - (Number(a.playoffOdds) || 0);
  const buyers = others.filter((t) => marketSideOf(t) === "buyer").sort(sorter);
  const sellers = others.filter((t) => marketSideOf(t) === "seller").sort(sorter);
  const neutral = others.filter((t) => marketSideOf(t) === "neutral").sort(sorter);
  const column = (title, blurb, list, side) => (
    <section className={`kd-mcol side-${side}`}>
      <header className="kd-mcol-head">
        <strong>{title}</strong>
        <b>{list.length}</b>
        <span>{blurb}</span>
      </header>
      <div className="kd-mcol-list">
        {list.length ? (
          list.map((t) => (
            <MarketTeamRow
              key={t.id}
              team={t}
              meta={meta}
              info={needsIndex[t.id]}
              onOpenTalks={onOpenTalks}
              isPartner={String(t.id) === String(partnerId)}
            />
          ))
        ) : (
          <p className="kd-empty">No clubs here right now.</p>
        )}
      </div>
    </section>
  );
  return (
    <div className="kd-board">
      <div className="kd-board-bar">
        <span className="kd-board-sort">Sort clubs by</span>
        <div className="kd-seg" role="group" aria-label="Sort clubs">
          <button type="button" className={sort === "cap" ? "is-on" : ""} onClick={() => setSort("cap")}>Cap room</button>
          <button type="button" className={sort === "odds" ? "is-on" : ""} onClick={() => setSort("odds")}>Playoff odds</button>
        </div>
      </div>
      <div className="kd-board-cols">
        {column("Buyers", "Want NHL help now. Pay with picks and prospects.", buyers, "buyer")}
        {column("On the fence", "Only trade for a player who fills a hole.", neutral, "neutral")}
        {column("Sellers", "Moving veterans. Want picks, prospects and cap relief.", sellers, "seller")}
      </div>
    </div>
  );
}

/* ── Needs index: league-relative lineup ranks per team ──────────────── */

// The backend needs model compares against a fixed ~74 OVR target, which the
// dynasty rating pool almost always clears. Ranking each lineup slot against
// the rest of the league gives a usable "who is thin where" signal.
const NEED_BUCKETS = [
  { key: "top6F", label: "Top-6 F", short: "T6 F", pos: "F", from: 0, to: 6 },
  { key: "bot6F", label: "Bottom-6 F", short: "B6 F", pos: "F", from: 6, to: 12 },
  { key: "top4D", label: "Top-4 D", short: "T4 D", pos: "D", from: 0, to: 4 },
  { key: "pair3D", label: "3rd-pair D", short: "3P D", pos: "D", from: 4, to: 6 },
  { key: "g1", label: "Starting G", short: "G1", pos: "G", from: 0, to: 1 },
];

const BACKEND_NEED_TO_BUCKET = { "Top-line F": "top6F", "Depth F": "bot6F", "Top-4 D": "top4D", G: "g1" };

const WANT_TAGS = ["Picks", "Prospects", "Cap relief", "NHL talent", "Rentals"];

function posGroupOf(pos) {
  const p = String(pos || "").toUpperCase();
  if (p === "G") return "G";
  if (p === "D" || p === "LD" || p === "RD") return "D";
  return "F";
}

function sliceAvg(values, from, to) {
  const s = values.slice(from, to);
  return s.length ? s.reduce((a, b) => a + b, 0) / s.length : null;
}

function teamWants(team, side) {
  const wants =
    side === "seller" ? ["Picks", "Prospects", "Cap relief"] : side === "buyer" ? ["NHL talent", "Rentals"] : ["NHL talent", "Picks"];
  if (Number(team?.capSpace) < 2 && !wants.includes("Cap relief")) wants.push("Cap relief");
  return wants;
}

function buildNeedsIndex(meta) {
  const teams = safeArray(meta?.teams);
  if (!teams.length) return {};
  const depth = {};
  teams.forEach((t) => {
    const groups = { F: [], D: [], G: [] };
    safeArray(meta.players?.[t.id]).forEach((p) => {
      const ovr = Number(p.ovr);
      if (Number.isFinite(ovr) && ovr > 0) groups[posGroupOf(p.pos)].push(ovr);
    });
    Object.values(groups).forEach((arr) => arr.sort((a, b) => b - a));
    depth[t.id] = groups;
  });
  const n = teams.length;
  const ranks = {};
  NEED_BUCKETS.forEach((b) => {
    const scored = teams
      .map((t) => ({ id: t.id, v: sliceAvg(depth[t.id][b.pos], b.from, b.to) }))
      .sort((x, y) => (y.v ?? -1) - (x.v ?? -1));
    scored.forEach((row, i) => {
      ranks[row.id] = ranks[row.id] || {};
      ranks[row.id][b.key] = { rank: i + 1, value: row.v };
    });
  });
  const needCut = Math.ceil(n * 0.72);
  const surplusCut = Math.floor(n * 0.25);
  const index = {};
  teams.forEach((t) => {
    const side = marketSideOf(t);
    const buckets = {};
    NEED_BUCKETS.forEach((b) => {
      const r = ranks[t.id][b.key];
      buckets[b.key] = { ...r, tier: r.rank > needCut ? "need" : r.rank <= surplusCut ? "surplus" : "ok" };
    });
    safeArray(t.needsSummary?.needs_short).forEach((label) => {
      const key = BACKEND_NEED_TO_BUCKET[label];
      if (key) buckets[key].tier = "need";
    });
    const byRank = (a, c) => buckets[c.key].rank - buckets[a.key].rank;
    index[t.id] = {
      side,
      buckets,
      depth: depth[t.id],
      needs: NEED_BUCKETS.filter((b) => buckets[b.key].tier === "need").sort(byRank).map((b) => b.label),
      surplus: NEED_BUCKETS.filter((b) => buckets[b.key].tier === "surplus")
        .sort((a, c) => buckets[a.key].rank - buckets[c.key].rank)
        .map((b) => b.label),
      wants: teamWants(t, side),
    };
  });
  return index;
}

/** Which lineup slot a player would fill on `teamDepth`, and by how much he upgrades it. */
function playerUpgradeFor(player, teamDepth) {
  const group = posGroupOf(player?.pos);
  const ovr = Number(player?.ovr) || 0;
  const list = safeArray(teamDepth?.[group]);
  const slots = NEED_BUCKETS.filter((b) => b.pos === group);
  for (const b of slots) {
    const incumbent = list[b.to - 1];
    if (incumbent == null) return { bucket: b, delta: ovr };
    if (ovr > incumbent) return { bucket: b, delta: ovr - incumbent };
  }
  return null;
}

function rankOrdinal(rank) {
  return `#${rank}`;
}

function NeedChips({ info, limit = 3, showSurplus = false }) {
  if (!info) return null;
  const needs = info.needs.slice(0, limit);
  const extra = showSurplus ? info.surplus.slice(0, 2) : [];
  if (!needs.length && !extra.length) return <span className="th-chip is-quiet">Set lineup</span>;
  return (
    <>
      {needs.map((n) => <span key={n} className="th-chip is-need">{n}</span>)}
      {extra.map((n) => <span key={n} className="th-chip is-surplus">+{n}</span>)}
    </>
  );
}

// Clubs a player would crack the depth chart of, best fit first.
function clubsForPlayer(player, meta, index) {
  if (!player) return [];
  const cap = Number(player.capHit) || 0;
  return safeArray(meta?.teams)
    .filter((t) => String(t.id) !== String(meta?.userTeamId))
    .map((t) => {
      const info = index?.[t.id];
      const up = info ? playerUpgradeFor(player, info.depth) : null;
      if (!up) return null;
      const bucket = info.buckets[up.bucket.key];
      const capFits = t.capSpace == null || !Number.isFinite(Number(t.capSpace)) || Number(t.capSpace) >= cap;
      const age = Number(player.age) || 26;
      const sideFit =
        (info.side === "buyer" && age >= 25) || (info.side === "seller" && age <= 24) || info.side === "neutral";
      const score =
        up.delta * 2 + (bucket.tier === "need" ? 10 : bucket.tier === "ok" ? 4 : 0) + (capFits ? 6 : -12) + (sideFit ? 5 : 0);
      return { team: t, info, up, bucket, capFits, sideFit, score };
    })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score);
}

function ShopPlayerPanel({ player, meta, index, onShop, onClose }) {
  const matches = useMemo(() => clubsForPlayer(player, meta, index).slice(0, 8), [player, meta, index]);
  return (
    <section className="th-shop">
      <div className="th-section-head">
        <h3>Best fits for {player.name}</h3>
        <button type="button" className="tf-link" onClick={onClose}>Close</button>
      </div>
      <div className="th-shop-list">
        {!matches.length ? (
          <p className="th-empty">No club would play him ahead of who they have.</p>
        ) : (
          matches.map((m) => (
            <div key={m.team.id} className="th-shop-row">
              <TradeLogo team={m.team} size={30} />
              <div className="th-shop-main">
                <strong>{m.team.name}</strong>
                <span>{m.up.bucket.label}, +{Math.round(m.up.delta)} OVR on their current player</span>
                {!m.capFits ? <span className="is-need">Not enough cap space</span> : null}
              </div>
              <button type="button" className="th-ghost-btn" onClick={() => onShop(m.team.id, player)}>Offer him</button>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function NeedsFinder({ meta, index, partnerId, onOpenTalks, onShop }) {
  const [mode, setMode] = useState("need");
  const [bucket, setBucket] = useState("");
  const [wants, setWants] = useState([]);
  const [side, setSide] = useState("any");
  const [minCap, setMinCap] = useState(0);
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState("");
  const [shopId, setShopId] = useState("");
  const roster = useMemo(
    () =>
      safeArray(meta?.players?.[meta?.userTeamId])
        .filter((p) => p.tradeable !== false)
        .slice()
        .sort((x, y) => (Number(y.tradeValue) || 0) - (Number(x.tradeValue) || 0)),
    [meta],
  );
  const shopPlayer = roster.find((p) => String(p.id) === String(shopId)) || null;

  const toggleWant = (w) => setWants((prev) => (prev.includes(w) ? prev.filter((x) => x !== w) : [...prev, w]));
  const q = query.trim().toLowerCase();
  const effectiveSort = sortKey || bucket;
  const rows = safeArray(meta?.teams)
    .filter((t) => String(t.id) !== String(meta.userTeamId))
    .map((t) => ({ team: t, info: index[t.id] }))
    .filter(({ team, info }) => {
      if (!info) return false;
      if (q && !`${team.name} ${team.abbr}`.toLowerCase().includes(q)) return false;
      if (side !== "any" && info.side !== side) return false;
      if (minCap && !(Number(team.capSpace) >= minCap)) return false;
      if (bucket && info.buckets[bucket].tier !== (mode === "need" ? "need" : "surplus")) return false;
      if (wants.length && !wants.every((w) => info.wants.includes(w))) return false;
      return true;
    })
    .sort((a, b) => {
      if (effectiveSort) {
        const ra = a.info.buckets[effectiveSort].rank;
        const rb = b.info.buckets[effectiveSort].rank;
        return mode === "need" ? rb - ra : ra - rb;
      }
      return b.info.needs.length - a.info.needs.length;
    });

  return (
    <div className={`th-finder${shopPlayer ? " has-shop" : ""}`}>
      <aside className="th-finder-filters">
        <input
          className="th-input"
          type="search"
          placeholder="Search clubs"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search clubs"
        />
        <div className="th-filter-group">
          <span className="th-kicker">Show clubs that</span>
          <div className="th-seg th-seg-full">
            <button type="button" className={mode === "need" ? "is-active" : ""} onClick={() => setMode("need")}>Need</button>
            <button type="button" className={mode === "surplus" ? "is-active" : ""} onClick={() => setMode("surplus")}>Have extra</button>
          </div>
        </div>
        <div className="th-filter-group">
          <span className="th-kicker">Position</span>
          <div className="th-chip-row">
            <button type="button" className={`th-chip-btn ${!bucket ? "is-on" : ""}`} onClick={() => setBucket("")}>Any</button>
            {NEED_BUCKETS.map((b) => (
              <button
                key={b.key}
                type="button"
                className={`th-chip-btn ${bucket === b.key ? "is-on" : ""}`}
                onClick={() => setBucket(bucket === b.key ? "" : b.key)}
              >
                {b.label}
              </button>
            ))}
          </div>
        </div>
        <div className="th-filter-group">
          <span className="th-kicker">They want</span>
          <div className="th-chip-row">
            {WANT_TAGS.map((w) => (
              <button key={w} type="button" className={`th-chip-btn ${wants.includes(w) ? "is-on" : ""}`} onClick={() => toggleWant(w)}>
                {w}
              </button>
            ))}
          </div>
        </div>
        <div className="th-filter-group">
          <span className="th-kicker">Direction</span>
          <div className="th-seg th-seg-full">
            {[["any", "Any"], ["buyer", "Buyers"], ["seller", "Sellers"]].map(([k, l]) => (
              <button key={k} type="button" className={side === k ? "is-active" : ""} onClick={() => setSide(k)}>{l}</button>
            ))}
          </div>
        </div>
        <div className="th-filter-group">
          <span className="th-kicker">Cap room at least</span>
          <div className="th-seg th-seg-full">
            {[0, 2, 5, 10].map((v) => (
              <button key={v} type="button" className={minCap === v ? "is-active" : ""} onClick={() => setMinCap(v)}>
                {v ? `$${v}M` : "Any"}
              </button>
            ))}
          </div>
        </div>
      </aside>

      <section className="th-finder-table-wrap">
        <div className="th-section-head">
          <h3>{rows.length} clubs</h3>
          <p className="th-finder-legend">
            League rank at each spot. <b className="is-need">Red: they need help.</b> <b className="is-surplus">Green: they have extra.</b>
          </p>
          <label className="th-shop-pick">
            <span>Who fits my player?</span>
            <select className="th-input" value={shopId} onChange={(e) => setShopId(e.target.value)}>
              <option value="">Choose a player…</option>
              {roster.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}, {p.pos}, {p.ovr} OVR{p.capHit ? `, ${formatMoneyShort(p.capHit)}` : ""}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="th-finder-table" role="table" aria-label="Team needs and wants">
          <div className="th-ft-row th-ft-head" role="row">
            <span role="columnheader">Club</span>
            <span role="columnheader">Status</span>
            {NEED_BUCKETS.map((b) => (
              <button
                key={b.key}
                type="button"
                role="columnheader"
                className={`th-ft-sort ${effectiveSort === b.key ? "is-sorted" : ""}`}
                onClick={() => setSortKey(sortKey === b.key ? "" : b.key)}
                title={`Sort by ${b.label}`}
              >
                {b.label}
              </button>
            ))}
            <span role="columnheader">Wants</span>
            <span role="columnheader" className="th-ft-num">Cap space</span>
          </div>
          {rows.length ? (
            rows.map(({ team, info }) => (
              <button
                key={team.id}
                type="button"
                role="row"
                className={`th-ft-row ${String(team.id) === String(partnerId) ? "is-partner" : ""}`}
                onClick={() => onOpenTalks(team.id)}
                title={`Open talks with ${team.name}`}
              >
                <span className="th-ft-club">
                  <TradeLogo team={team} size={26} />
                  <strong>{team.name}</strong>
                </span>
                <span className={`th-ft-side side-${info.side}`}>{String(team.tradeDirectionLabel || team.direction || "—").toLowerCase()}</span>
                {NEED_BUCKETS.map((b) => {
                  const c = info.buckets[b.key];
                  return (
                    <span key={b.key} className={`th-ft-cell tier-${c.tier} ${bucket === b.key ? "is-focus" : ""}`}>
                      {rankOrdinal(c.rank)}
                    </span>
                  );
                })}
                <span className="th-ft-wants">
                  {info.wants.join(", ")}
                </span>
                <span className="th-ft-num th-num">{team.capSpace != null ? formatMoneyM(team.capSpace) : "—"}</span>
              </button>
            ))
          ) : (
            <p className="th-empty">No clubs match these filters.</p>
          )}
        </div>
      </section>

      {shopPlayer ? <ShopPlayerPanel player={shopPlayer} meta={meta} index={index} onShop={onShop} onClose={() => setShopId("")} /> : null}
    </div>
  );
}

/* ── Trade finder: accepted offers built around one asset ────────────── */

function finderAssetLabel(a) {
  if (!a) return "—";
  if (a.type === "pick") {
    const ab = a.original_team_id ? inferLogoAbbr(a.original_team_id, a.original_team_id) : "";
    const orig = ab && !/^\?+$/.test(ab) && String(a.original_team_id) !== String(a.team || "") ? ` (${ab})` : "";
    return `${pickTitle(a)}${orig}`;
  }
  return a.name || "?";
}

function finderAssetMeta(a) {
  if (a.type === "pick") return "Pick";
  return [
    a.pos,
    a.age ? `${a.age}y` : null,
    a.level === "AHL" ? "AHL" : null,
    (a.cap_full_m ?? a.cap_m) ? `$${Number(a.cap_full_m ?? a.cap_m).toFixed(2)}M` : null,
    a.clause_display && a.clause_display !== "None" ? a.clause_display : null,
    Number(a.retained) > 0 ? `${a.retained}% retained` : null,
  ].filter(Boolean).join(" · ");
}

function orgAssetsFor(meta, teamId) {
  const tid = String(teamId || "");
  const seen = new Set();
  const players = [
    ...safeArray(meta?.players?.[tid]),
    ...safeArray(meta?.affiliates?.[tid]),
    // Unsigned draft rights and owned RFA rights are tradeable too.
    ...safeArray(meta?.prospects?.[tid]).filter(
      (p) => p && (p.isDraftRights || p.isRfaRights) && p.tradeable !== false,
    ),
  ]
    .filter((p) => {
      if (!p || (p.type === "prospect" && !p.isDraftRights && !p.isRfaRights)) return false;
      const id = String(p.id || "");
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    })
    .sort((a, b) => (Number(b.tradeValue) || 0) - (Number(a.tradeValue) || 0));
  const picks = safeArray(meta?.picks?.[tid])
    .slice()
    .sort((a, b) => (Number(a.year) || 0) - (Number(b.year) || 0) || (Number(a.round) || 0) - (Number(b.round) || 0));
  return { players, picks };
}

function finderTermLabel(a) {
  const y = Number(a?.years ?? a?.years_remaining);
  if (Number.isFinite(y) && y > 0) return `${y} YR${y === 1 ? "" : "S"}`;
  return "";
}

function fmtNum(v, digits = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : null;
}

/* Merge what the finder sent with what the hub already knows (stats, term, value). */
function enrichOfferAsset(a, lookup) {
  if (!a || a.type === "pick") return a;
  const m = lookup?.[String(a.id)] || {};
  const pick = (...vals) => vals.find((v) => v !== undefined && v !== null && v !== "");
  return {
    ...a,
    age: pick(a.age, m.age),
    years: pick(a.years, a.years_remaining, Number(m.years) > 0 ? m.years : undefined),
    gp: pick(a.gp, m.gp),
    g: pick(a.g, m.g),
    a: pick(a.a, m.a),
    pts: pick(a.pts, m.pts),
    war: pick(a.war, m.war),
    sv_pct: pick(a.sv_pct, m.sv_pct, m.svPct),
    gaa: pick(a.gaa, m.gaa),
    isDraftRights: a.isRfaRights
      ? false
      : a.level === "Prospect" || m.isDraftRights || m.type === "prospect",
    isRfaRights: Boolean(a.isRfaRights || m.isRfaRights || m.is_rfa_rights),
    league: pick(m.league, a.level),
  };
}

function OfferStatStrip({ a }) {
  const isG = String(a.pos || "").toUpperCase() === "G";
  if ((a.isDraftRights || a.isRfaRights) && !(Number(a.gp) > 0)) {
    return (
      <div className="kd-ostat is-rights">
        <span>
          <em>RIGHTS</em>
          <b>
            {a.isRfaRights
              ? "RFA"
              : a.league && a.league !== "Prospect"
                ? a.league
                : "Unsigned"}
          </b>
        </span>
        {a.pot != null ? <span><em>POT</em><b>{a.pot}</b></span> : null}
      </div>
    );
  }
  const cells = isG
    ? [
      ["GP", a.gp ?? "—"],
      ["SV%", a.sv_pct != null ? Number(a.sv_pct).toFixed(3).replace(/^0/, "") : "—"],
      ["GAA", fmtNum(a.gaa, 2) ?? "—"],
      ["WAR", fmtNum(a.war, 1) ?? "—"],
    ]
    : [
      ["GP", a.gp ?? "—"],
      ["G", a.g ?? "—"],
      ["A", a.a ?? "—"],
      ["P", a.pts ?? "—"],
      ["WAR", fmtNum(a.war, 1) ?? "—"],
    ];
  return (
    <div className="kd-ostat">
      {cells.map(([k, v]) => {
        const war = k === "WAR" && v !== "—" ? Number(v) : null;
        return (
          <span key={k} className={war != null ? (war >= 1 ? "is-up" : war < 0 ? "is-down" : "") : ""}>
            <em>{k}</em><b>{v}</b>
          </span>
        );
      })}
    </div>
  );
}

function OfferAssetRow({ a, maxValue }) {
  const value = Number(a.value) || 0;
  const pct = Math.max(4, Math.min(100, (Math.max(0, value) / Math.max(1, maxValue)) * 100));
  const cap = a.cap_full_m ?? a.cap_m;
  const term = finderTermLabel(a);
  const tone = value >= 40 ? "s" : value >= 22 ? "a" : value >= 10 ? "b" : "c";
  if (a.type === "pick") {
    return (
      <li className="kd-oasset is-pick">
        <div className="kd-oasset-top">
          <span className="kd-pick-ticket is-sm" aria-hidden="true">
            <b>{roundLabel(a.round)}</b>
            <i>{a.year}</i>
          </span>
          <span className="kd-oasset-id">
            <b className="kd-oasset-name">{finderAssetLabel(a)}</b>
            <span className="kd-oasset-chips">
              <i className="kd-chip">Draft pick</i>
              {a.original_team_id && String(a.original_team_id) !== String(a.team || "") ? (
                <i className="kd-chip is-dim">via {inferLogoAbbr(a.original_team_id, a.original_team_id)}</i>
              ) : null}
            </span>
          </span>
        </div>
        <div className={`kd-ovalue tier-${tone}`}>
          <em>Trade value</em>
          <span className="kd-ovalue-track"><span style={{ width: `${pct}%` }} /></span>
          <b>{value.toFixed(1)}</b>
        </div>
      </li>
    );
  }
  return (
    <li className={`kd-oasset${a.isDraftRights || a.isRfaRights ? " is-rights" : ""}`}>
      <div className="kd-oasset-top">
        <span className="kd-row-face is-sm">
          <PlayerHeadshot
            player={ensurePlayerHeadshotFields({ ...a, ...(a.headshot || {}), position: a.pos })}
            size="sm"
            className="kd-face"
            flag={null}
            number={null}
          />
        </span>
        <span className="kd-oasset-id">
          <b className="kd-oasset-name" title={a.name}>{a.name || "?"}</b>
          <span className="kd-oasset-chips">
            <i className="kd-pos">{a.pos || "—"}</i>
            {a.age ? <i className="kd-chip">Age {a.age}</i> : null}
            {a.isRfaRights ? (
              <i className="kd-chip is-free">RFA rights</i>
            ) : a.level && a.level !== "NHL" ? (
              <i className="kd-chip is-free">{a.level === "Prospect" ? "Draft rights" : a.level}</i>
            ) : null}
          </span>
        </span>
        {a.ovr != null ? (
          <span className="kd-rate-pair">
            <span className={`kd-ovr tier-${a.ovr >= 90 ? "s" : a.ovr >= 84 ? "a" : a.ovr >= 78 ? "b" : "c"}`}>
              <em>OVR</em>
              <b>{a.ovr}</b>
            </span>
            {a.pot != null ? (
              <span className={`kd-ovr is-pot tier-${a.pot >= 90 ? "s" : a.pot >= 84 ? "a" : a.pot >= 78 ? "b" : "c"}`}>
                <em>POT</em>
                <b>{a.pot}</b>
              </span>
            ) : null}
          </span>
        ) : null}
      </div>
      <div className="kd-ocontract">
        <em>Cap hit</em>
        {cap ? <b>${Number(cap).toFixed(2)}M</b> : Number(a.aav_m) > 0 ? (
          <b title="Entry-level and league-minimum deals don't count against the cap in this league">
            $0.00M <small className="kd-ocap-note">(${Number(a.aav_m).toFixed(2)}M salary, cap-exempt)</small>
          </b>
        ) : <b className="is-dim">{a.isRfaRights ? "RFA rights" : a.isDraftRights ? "Unsigned" : "—"}</b>}
        {term ? <span className="kd-term tone-mid">{term}</span> : null}
        {Number(a.retained) > 0 ? <span className="kd-term tone-long">{a.retained}% retained</span> : null}
        {a.clause_display && a.clause_display !== "None" ? <span className="kd-term tone-expiring">{a.clause_display}</span> : null}
      </div>
      <OfferStatStrip a={a} />
      <div className={`kd-ovalue tier-${tone}`}>
        <em>Trade value</em>
        <span className="kd-ovalue-track"><span style={{ width: `${pct}%` }} /></span>
        <b>{value.toFixed(1)}</b>
      </div>
    </li>
  );
}

function OfferBalanceBar({ give, get }) {
  const total = Math.max(0.1, Math.abs(give) + Math.abs(get));
  const getShare = Math.max(6, Math.min(94, (Math.max(0, get) / total) * 100));
  const net = get - give;
  const rel = give > 0 ? net / give : 0;
  const verdict =
    Math.abs(rel) <= 0.06 ? "Even swap" : rel > 0.25 ? "You fleece them" : rel > 0 ? "You win it" : rel < -0.25 ? "You overpay" : "Slight overpay";
  return (
    <div className="kd-obalance">
      <div className="kd-obalance-labels">
        <span className="is-give"><em>You give</em><b>{give.toFixed(1)}</b></span>
        <span className={`kd-obalance-verdict ${net >= 0 ? "is-up" : "is-down"}`}>
          {verdict} <i>{net >= 0 ? "+" : ""}{net.toFixed(1)}</i>
        </span>
        <span className="is-get"><em>You get</em><b>{get.toFixed(1)}</b></span>
      </div>
      <div className="kd-obalance-track" aria-hidden="true">
        <span className="is-give" style={{ width: `${100 - getShare}%` }} />
        <span className="is-get" style={{ width: `${getShare}%` }} />
        <i className="kd-obalance-mid" />
      </div>
    </div>
  );
}

export function FinderOfferCard({ offer, team, onLoad, onDecline = null, lookup = null, callInfo = null }) {
  const gives = safeArray(offer.user_gives).map((a) => enrichOfferAsset(a, lookup));
  const gets = safeArray(offer.user_gets).map((a) => enrichOfferAsset(a, lookup));
  const give = Number(offer.user_gives_value) || 0;
  const get = Number(offer.user_gets_value) || 0;
  const maxValue = Math.max(1, ...[...gives, ...gets].map((a) => Number(a.value) || 0));
  const interest = offer.interest != null ? Math.round(offer.interest * 100) : null;
  const hue = Number.isFinite(Number(team?.hue)) ? Number(team.hue) : 210;
  const capOut = gives.reduce((t, a) => t + (Number(a.cap_m ?? a.cap_full_m) || 0), 0);
  const capIn = gets.reduce((t, a) => t + (Number(a.cap_m ?? a.cap_full_m) || 0), 0);
  const capNet = capIn - capOut;
  const side = (list, empty) => (
    list.length ? (
      <ul className="kd-oassets">
        {list.map((a) => <OfferAssetRow key={`${a.type}-${a.id}`} a={a} maxValue={maxValue} />)}
      </ul>
    ) : <p className="kd-oempty">{empty}</p>
  );
  return (
    <article className={`kd-offer${offer.desperate ? " is-desperate" : ""}${callInfo ? " is-call" : ""}`} style={{ "--kd-team": `hsl(${hue} 62% 46%)`, "--kd-team-dk": `hsl(${hue} 60% 24%)` }}>
      <header className="kd-offer-head">
        <span className="kd-offer-logo">{team ? <TradeLogo team={team} size={34} /> : null}</span>
        <span className="kd-offer-who">
          <strong>{offer.partner_name}</strong>
          <em>{[team?.tradeDirectionLabel || team?.direction, offer.archetype].filter(Boolean).join(" · ")}</em>
          {offer.fills_need ? <i className="kd-need-tag" title="Brings back an NHL player at a position where your top end is below league average">Fills your {offer.fills_need} need</i> : null}
        </span>
        <span className="kd-offer-yes" title="Their GM accepts this as-is">
          <em>GM says</em>
          <b>YES{interest != null ? ` ${interest}%` : ""}</b>
        </span>
      </header>
      {callInfo ? (
        <div className="kd-ocall">
          <i className={`kd-ocall-tag is-${offer.call_type || "wants_player"}`}>{offer.call_label || "Trade call"}</i>
          <b>{offer.headline}</b>
          {callInfo.daysLeft != null ? (
            <span className={`kd-ocall-clock${callInfo.daysLeft <= 1 ? " is-hot" : ""}`}>
              {callInfo.daysLeft <= 0 ? "Expires today" : `${callInfo.daysLeft} day${callInfo.daysLeft === 1 ? "" : "s"} left`}
            </span>
          ) : null}
        </div>
      ) : null}
      {offer.desperate ? (
        <>
          <p className="kd-offer-hot"><b>Offer you can't refuse.</b></p>
          <p className="kd-offer-note"><b>Why they're desperate.</b> {offer.desperation?.reason || offer.desperate_note || "A desperate club is overpaying. It won't last."}</p>
        </>
      ) : null}
      <div className="kd-offer-body">
        <div className="kd-offer-side is-give">
          <span className="kd-kicker">You give · {gives.length}</span>
          {side(gives, "Nothing")}
        </div>
        <div className="kd-offer-side is-get">
          <span className="kd-kicker">You get · {gets.length}</span>
          {side(gets, "Nothing — they just take the contract")}
        </div>
      </div>
      <OfferBalanceBar give={give} get={get} />
      <div className="kd-ocap">
        <span><em>Cap out</em><b>${capOut.toFixed(2)}M</b></span>
        <span><em>Cap in</em><b>${capIn.toFixed(2)}M</b></span>
        <span className={capNet > 0.005 ? "is-down" : capNet < -0.005 ? "is-up" : ""}>
          <em>Cap change</em><b>{capNet > 0 ? "+" : ""}{capNet.toFixed(2)}M</b>
        </span>
      </div>
      {safeArray(offer.send_downs).length ? (
        <p className="kd-offer-note">Roster move: {safeArray(offer.send_downs).join(", ")} goes to the AHL to make room.</p>
      ) : null}
      <footer className="kd-offer-foot">
        {onDecline ? <button type="button" className="kd-mini" onClick={onDecline}>Decline</button> : <span />}
        <button type="button" className="kd-go is-sm" onClick={() => onLoad(offer)}>Load into desk</button>
      </footer>
    </article>
  );
}

function TradeFinder({ meta, partnerId, onLoadOffer, tradeHistory = [], onOpenTalks, autoFind, needsIndex = {} }) {
  const [mode, setMode] = useState("sell");
  const [kind, setKind] = useState("player");
  const [targetTeam, setTargetTeam] = useState(partnerId || "");
  const [assetId, setAssetId] = useState("");
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [inbound, setInbound] = useState([]);
  const [inboundToday, setInboundToday] = useState(null);
  const [callsOpen, setCallsOpen] = useState(false);
  const [posFilter, setPosFilter] = useState("ALL");
  const [sort, setSort] = useState({ key: "value", dir: -1 });

  useEffect(() => {
    let alive = true;
    getInboundTradeOffers()
      .then((d) => {
        if (!alive) return;
        setInbound(safeArray(d?.offers));
        if (d?.today != null) setInboundToday(Number(d.today));
      })
      .catch(() => {});
    return () => { alive = false; };
  }, []);

  const finderTokenRef = useRef("");
  useEffect(() => {
    if (!autoFind?.assetId || !meta) return undefined;
    if (finderTokenRef.current === autoFind.token) return undefined;
    finderTokenRef.current = autoFind.token;
    let cancel = false;
    setKind(autoFind.assetType === "player" ? "player" : "pick");
    setMode(autoFind.mode === "sell" ? "sell" : "buy");
    setTargetTeam(autoFind.targetTeamId || "");
    setAssetId(String(autoFind.assetId));
    setStatus("loading");
    setError("");
    setResult(null);
    findTradeOffers({
      asset_type: autoFind.assetType === "player" ? "player" : "pick",
      asset_id: String(autoFind.assetId),
      mode: autoFind.mode === "sell" ? "sell" : "buy",
      target_team_id: autoFind.mode === "sell" ? undefined : autoFind.targetTeamId,
      limit: 12,
    })
      .then((data) => {
        if (cancel) return;
        // Show every offer instead of dropping the top one straight into the desk —
        // the draft floor "Find" used to land you on a single deal.
        setResult(data);
        setStatus("done");
      })
      .catch((e) => {
        if (cancel) return;
        setError(e?.response?.data?.detail || e?.message || "Trade finder failed");
        setStatus("error");
      });
    return () => { cancel = true; };
  }, [autoFind?.token, autoFind?.assetId, autoFind?.assetType, autoFind?.mode, autoFind?.targetTeamId, meta]);

  const declineInbound = async (offerId) => {
    try {
      const d = await declineInboundTradeOffer(offerId);
      setInbound(safeArray(d?.offers));
    } catch (e) {
      setInbound((rows) => rows.filter((r) => r.offer_id !== offerId));
    }
  };

  const teamById = useMemo(() => {
    const m = {};
    safeArray(meta?.teams).forEach((t) => { m[String(t.id)] = t; });
    return m;
  }, [meta]);
  const others = safeArray(meta?.teams).filter((t) => String(t.id) !== String(meta?.userTeamId));
  const sourceTid = mode === "sell" ? meta?.userTeamId : targetTeam;
  const { players, picks } = orgAssetsFor(meta, sourceTid);
  const isPlayer = kind === "player";
  const valueOf = (a) => {
    const v = a?.tradeValue ?? a?.value_hint;
    return v != null && Number.isFinite(Number(v)) ? Number(v) : null;
  };
  // Selling: which clubs he'd help. Buying: where he'd slot into your lineup.
  const fitById = useMemo(() => {
    const m = {};
    if (!isPlayer) return m;
    players.forEach((p) => {
      if (mode === "sell") {
        const clubs = clubsForPlayer(p, meta, needsIndex).filter((x) => x.capFits);
        m[String(p.id)] = { n: clubs.length, text: clubs.slice(0, 3).map((x) => x.team.abbr).join(", ") };
      } else {
        const up = playerUpgradeFor(p, needsIndex?.[meta?.userTeamId]?.depth);
        m[String(p.id)] = { n: up ? up.delta : 0, text: up ? up.bucket.label : "" };
      }
    });
    return m;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, needsIndex, mode, isPlayer, sourceTid]);
  const q = query.trim().toLowerCase();
  const sortValue = {
    name: (a) => (isPlayer ? String(a.name || "") : `${a.year}-${a.round}`),
    age: (a) => Number(a.age) || 0,
    ovr: (a) => parseInt(displayOvr(a), 10) || 0,
    pot: (a) => (showPotFor(a) ? Number(a.potentialScore) || 0 : 0),
    cap: (a) => Number(a.capHit) || 0,
    term: (a) => Number(a.years) || 0,
    pts: (a) => Number(a.pts) || 0,
    fit: (a) => fitById[String(a.id)]?.n || 0,
    value: (a) => valueOf(a) ?? -1,
  }[sort.key];
  const list = (isPlayer ? players : picks)
    .filter((a) => {
      if (isPlayer && posFilter !== "ALL" && posGroupOf(a.pos) !== posFilter) return false;
      if (!q) return true;
      const text = isPlayer ? `${a.name} ${a.pos}` : `${a.year} ${roundLabel(a.round)} ${a.originalTeamAbbr || ""}`;
      return text.toLowerCase().includes(q);
    })
    .sort((a, b) => {
      const x = sortValue(a);
      const y = sortValue(b);
      return (typeof x === "string" ? x.localeCompare(y) : x - y) * sort.dir;
    });
  const columns = isPlayer
    ? [
        ["name", "Player"], ["", "Pos"], ["age", "Age"], ["ovr", "OVR"], ["pot", "Potential"], ["cap", "Cap hit"],
        ["term", "Contract"], ["pts", "This season"], ["fit", mode === "sell" ? "Clubs he helps" : "Role on your club"], ["value", "Trade value"],
      ]
    : [["name", "Pick"], ["", "From"], ["", "Outlook"], ["value", "Trade value"]];

  const reset = () => {
    setAssetId("");
    setResult(null);
    setError("");
    setStatus("idle");
  };

  const run = async () => {
    if (!assetId) return;
    setStatus("loading");
    setError("");
    setResult(null);
    try {
      const data = await findTradeOffers({
        asset_type: kind,
        asset_id: assetId,
        mode,
        target_team_id: mode === "buy" ? targetTeam : undefined,
        limit: 12,
      });
      setResult(data);
      setStatus("done");
    } catch (e) {
      setError(e?.response?.data?.detail || e?.message || "Trade finder failed");
      setStatus("error");
    }
  };

  const offers = safeArray(result?.offers);
  const near = safeArray(result?.near_misses);
  const selectedFinderAsset = assetId
    ? list.find((a) => String(a.id || a.pick_id) === String(assetId)) ||
      (kind === "player" ? players : picks).find((a) => String(a.id || a.pick_id) === String(assetId)) ||
      null
    : null;

  const searched = status === "loading" || status === "done" || status === "error";
  const [showIntel, setShowIntel] = useState(false);
  const assetLookup = useMemo(() => {
    const m = {};
    ["players", "affiliates", "prospects"].forEach((k) => {
      Object.values(meta?.[k] || {}).forEach((list) => safeArray(list).forEach((p) => {
        if (p?.id && !m[String(p.id)]) m[String(p.id)] = p;
      }));
    });
    return m;
  }, [meta]);
  const selValue = selectedFinderAsset
    ? Number(selectedFinderAsset.tradeValue ?? selectedFinderAsset.value_hint)
    : null;

  const pickAsset = (id) => { setAssetId(assetId === id ? "" : id); setResult(null); setStatus("idle"); setShowIntel(false); };
  const selFit = selectedFinderAsset ? fitById[String(selectedFinderAsset.id)] : null;
  const needClub = mode === "buy" && !targetTeam;

  return (
    <div className="tf">
      {inbound.length > 0 ? (
        <button type="button" className="tf-calls" onClick={() => setCallsOpen((v) => !v)} aria-expanded={callsOpen}>
          <strong>{inbound.length} GM{inbound.length === 1 ? " has" : "s have"} called with an offer</strong>
          <span>{callsOpen ? "Back to the finder" : "See the offers"}</span>
        </button>
      ) : null}
      {inbound.length > 0 && callsOpen ? (
        <section className="tf-results">
          <div className="kd-offers">
                {inbound.map((o) => (
                  <FinderOfferCard
                    key={o.offer_id}
                    offer={o}
                    team={teamById[String(o.partner_team_id)]}
                    onLoad={onLoadOffer}
                    onDecline={() => declineInbound(o.offer_id)}
                    lookup={assetLookup}
                    callInfo={{ daysLeft: inboundToday != null && o.expires_day != null ? Number(o.expires_day) - inboundToday : null }}
                  />
                ))}
          </div>
        </section>
      ) : searched ? (
        <section className="tf-results">
            <div className="kd-finder-summary">
              <span className="kd-finder-sum-who">
                <em>{mode === "sell" ? "Trading away" : "Going after"}</em>
                <strong>{selectedFinderAsset ? finderAssetLabel({ ...selectedFinderAsset, type: kind }) : "Asset"}</strong>
              </span>
              {selValue != null && Number.isFinite(selValue) ? (
                <span className="kd-finder-sum-stat"><em>Value</em><b>{formatDeskValue(selValue)}</b></span>
              ) : null}
              {result ? (
                <>
                  <span className="kd-finder-sum-stat is-green"><em>Offers</em><b>{offers.length}</b></span>
                  <span className="kd-finder-sum-stat"><em>Clubs checked</em><b>{result.evaluated}</b></span>
                  {Number(result.filtered_illegal) > 0 ? (
                    <span className="kd-finder-sum-stat is-dim" title="Hidden: cap, roster or contract limits"><em>Blocked by cap or roster</em><b>{result.filtered_illegal}</b></span>
                  ) : null}
                </>
              ) : null}
              <span className="kd-finder-sum-actions">
                <button type="button" className="kd-mini" onClick={() => setShowIntel((v) => !v)}>{showIntel ? "Hide bidders" : "Who is interested"}</button>
                <button type="button" className="kd-mini" onClick={reset}>Back to the list</button>
              </span>
            </div>
            {showIntel && selectedFinderAsset ? (
              <AssetIntelPanel
                asset={selectedFinderAsset}
                teamId={sourceTid}
                meta={meta}
                tradeHistory={tradeHistory}
                renderLogo={renderTradeLogo}
                onOpenTalks={onOpenTalks}
                title={mode === "sell" ? "Who is interested" : "Target intel"}
              />
            ) : null}
            {status === "loading" && <div className="kd-banner is-yellow"><strong>Calling around the league…</strong><span>Every GM is running the numbers.</span></div>}
            {status === "error" && <div className="kd-banner is-red"><strong>{error}</strong></div>}
            {result?.cooldown?.active ? <div className="kd-banner is-yellow"><strong>{result.cooldown.message}</strong></div> : null}
            {result?.note && <div className="kd-banner"><strong>{result.note}</strong></div>}
            {status === "done" && !offers.length && !result?.note && (
              <div className="kd-banner is-red">
                <strong>{mode === "sell" ? "No club will make an offer right now" : "Nothing you have gets this deal done right now"}</strong>
                {near.length > 0 && (
                  <ul className="kd-near">
                    {near.map((o, i) => (
                      <li key={i}><b>{o.partner_name}</b> — {safeArray(o.reasons)[0] || "declined on value"}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            <div className="kd-offers">
              {offers.map((o) => (
                <FinderOfferCard key={`${o.partner_team_id}-${o.user_gets.map((a) => a.id).join(".")}-${o.user_gives.map((a) => a.id).join(".")}`} offer={o} team={teamById[String(o.partner_team_id)]} onLoad={onLoadOffer} lookup={assetLookup} />
              ))}
            </div>
        </section>
      ) : (
        <div className={`tf-body${selectedFinderAsset ? " has-pick" : ""}`}>
          <section className="tf-list">
            <div className="tf-tools">
              <div className="kd-seg">
                <button type="button" className={mode === "sell" ? "is-on" : ""} onClick={() => { setMode("sell"); reset(); }}>Trade one away</button>
                <button type="button" className={mode === "buy" ? "is-on" : ""} onClick={() => { setMode("buy"); reset(); }}>Go get one</button>
              </div>
              {mode === "buy" ? (
                <select className="kd-select" value={targetTeam} onChange={(e) => { setTargetTeam(e.target.value); reset(); }} aria-label="Team to acquire from">
                  <option value="">Choose a club…</option>
                  {others.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
                </select>
              ) : null}
              <div className="kd-seg">
                {[["ALL", "All"], ["F", "Forwards"], ["D", "Defence"], ["G", "Goalies"]].map(([key, label]) => (
                  <button key={key} type="button" className={isPlayer && posFilter === key ? "is-on" : ""} onClick={() => { if (!isPlayer) reset(); setKind("player"); setPosFilter(key); if (sort.key === "name" && !isPlayer) setSort({ key: "value", dir: -1 }); }}>{label}</button>
                ))}
                <button type="button" className={!isPlayer ? "is-on" : ""} onClick={() => { setKind("pick"); setSort({ key: "name", dir: 1 }); reset(); }}>Picks</button>
              </div>
              <input className="kd-search" type="search" placeholder={isPlayer ? "Search players" : "Search picks"} value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search assets" />
            </div>
            <div className={`tf-table${isPlayer ? "" : " is-picks"}`}>
              <div className="tf-row tf-head">
                {columns.map(([key, label]) => (
                  key ? (
                    <button
                      key={label}
                      type="button"
                      className={sort.key === key ? "is-sorted" : ""}
                      title={`Sort by ${label.toLowerCase()}`}
                      onClick={() => setSort((v) => ({ key, dir: v.key === key ? -v.dir : key === "name" || key === "age" ? 1 : -1 }))}
                    >
                      {label}{sort.key === key ? (sort.dir < 0 ? " ▼" : " ▲") : ""}
                    </button>
                  ) : <span key={label}>{label}</span>
                ))}
              </div>
              {needClub ? (
                <p className="kd-empty">Choose a club above to see who they have.</p>
              ) : list.length ? list.map((a) => {
                const id = String(a.id || a.pick_id);
                const on = assetId === id;
                if (!isPlayer) {
                  return (
                    <button key={id} type="button" aria-pressed={on} className={`tf-row${on ? " is-on" : ""}`} onClick={() => pickAsset(id)}>
                      <span className="tf-who"><strong>{pickTitle(a, " round")}</strong></span>
                      <span>{a.originalTeamAbbr || "—"}</span>
                      <span>{pickOutlookLabel(a)}</span>
                      <b className="tf-value">{formatDeskValue(valueOf(a))}</b>
                    </button>
                  );
                }
                const ovr = parseInt(displayOvr(a), 10) || 0;
                const fit = fitById[id] || { n: 0, text: "" };
                const clause = protectionOf(a) ? String(a.protection || a.clauseLabel || "NTC").toUpperCase() : "";
                return (
                  <button key={id} type="button" aria-pressed={on} className={`tf-row${on ? " is-on" : ""}`} onClick={() => pickAsset(id)}>
                    <span className="tf-who">
                      <span className="kd-row-face">
                        <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...a, position: a.pos })} size="sm" className="kd-face" flag={null} number={null} />
                      </span>
                      <span>
                        <strong>{a.name}</strong>
                        <em>{[a.archetype, clause ? `${clause}: he can say no` : ""].filter(Boolean).join(" · ")}</em>
                      </span>
                    </span>
                    <span>{a.pos || "—"}</span>
                    <span>{a.age || "—"}</span>
                    <b className={`tf-ovr tier-${ovr >= 90 ? "s" : ovr >= 84 ? "a" : ovr >= 78 ? "b" : "c"}`}>{ovr || "—"}</b>
                    <span>{showPotFor(a) ? potShown(a).text : "—"}</span>
                    <span>{formatPlayerCapLabel(a)}</span>
                    <span>{plainTerm(a)}</span>
                    <span>{Number(a.gp) > 0 ? (posGroupOf(a.pos) === "G" ? `${a.gp} GP` : `${a.gp} GP, ${Number(a.g) || 0} G, ${Number(a.a) || 0} A`) : "No games yet"}</span>
                    <span className="tf-fit">
                      {mode === "sell"
                        ? fit.n ? <><b>{fit.n} club{fit.n === 1 ? "" : "s"}</b><em>{fit.n > 3 ? `Best: ${fit.text}` : fit.text}</em></> : "None"
                        : fit.text ? `${fit.text}, +${Math.round(fit.n)} OVR` : "Depth"}
                    </span>
                    <b className="tf-value">{formatDeskValue(valueOf(a))}</b>
                  </button>
                );
              }) : <p className="kd-empty">Nobody matches that.</p>}
            </div>
          </section>
          {selectedFinderAsset ? (
            <div className="tf-side">
              <AssetIntelPanel
                asset={selectedFinderAsset}
                teamId={sourceTid}
                meta={meta}
                tradeHistory={tradeHistory}
                renderLogo={renderTradeLogo}
                onOpenTalks={onOpenTalks}
                title={mode === "sell" ? "Who is interested" : "Who else is interested"}
              />
            </div>
          ) : null}
        </div>
      )}
      {!searched && !(callsOpen && inbound.length) ? (
        <footer className="kd-dealbar" aria-label="Selected asset">
          {selectedFinderAsset ? (
            <>
              <span className="kd-dealbar-n"><em>{mode === "sell" ? "Trading away" : "Going after"}</em><b>{isPlayer ? selectedFinderAsset.name : pickTitle(selectedFinderAsset, " round")}</b></span>
              <span className="kd-dealbar-n"><em>Trade value</em><b>{formatDeskValue(valueOf(selectedFinderAsset))}</b></span>
            </>
          ) : null}
          <p className="kd-dealbar-next">
            <em>Next step</em>
            <b>
              {needClub ? "Choose a club"
                : !selectedFinderAsset ? (mode === "sell" ? "Click who you want to trade away" : "Click who you want")
                  : mode === "sell" ? "Ask all 31 clubs what they'd pay" : "See what it would cost you"}
            </b>
            {selectedFinderAsset && mode === "sell" && isPlayer && selFit ? <span>{selFit.n ? `He'd make ${selFit.n} club${selFit.n === 1 ? "" : "s"} with the cap space better` : "No club with the cap space would play him ahead of who they have"}</span> : null}
          </p>
          <button type="button" className="kd-go" disabled={!assetId} onClick={run}>{mode === "sell" ? "Find offers" : "Build offers"}</button>
        </footer>
      ) : null}
    </div>
  );
}

function TeamDetailDrawer({ team, meta, partnerId, onClose }) {
  if (!team) return null;
  const st = team.standings || {};
  const capDetail = team.capDetail || {};
  const picks = safeArray(meta?.picks?.[team.id]);
  const youth = safeArray(meta?.prospects?.[team.id]).slice(0, 5);

  return (
    <div className="trade-drawer-overlay" onClick={onClose}>
      <div className="trade-drawer trade-drawer-team" onClick={(e) => e.stopPropagation()}>
        <div className="trade-drawer-head">
          <TradeLogo team={team} size={56} />
          <div>
            <strong>{team.name}</strong>
            <TeamIdentityTag teamId={team.id} abbr={team.abbr} name={team.name} className="is-block" />
            <span>{team.record} · {team.direction}</span>
          </div>
          <button type="button" className="trade-drawer-close" onClick={onClose}>×</button>
        </div>
        <div className="trade-drawer-body">
          <div className="trade-review-grid">
            <div><span>OVR</span><strong>{team.ratings?.overall ?? "—"}</strong></div>
            <div><span>Cap Space</span><strong>{team.capSpace != null ? formatMoneyM(team.capSpace) : "—"}</strong></div>
            <div><span>Playoff</span><strong>{team.playoffOdds != null ? `${team.playoffOdds}%` : "—"}</strong></div>
            <div><span>Pace</span><strong>{team.pointsPace}</strong></div>
            <div><span>Conf</span><strong>#{st.conferenceRank || "—"}</strong></div>
            <div><span>Div</span><strong>#{st.divisionRank || "—"}</strong></div>
          </div>
          <p className="trade-drawer-line">GM: {team.gmPersonality || "—"}</p>
          {team.marketPressure?.label && (
            <p className="trade-drawer-line">
              Market: {team.marketPressure.label}
              {team.marketPressure.tradeLeverageHint
                ? ` · Leverage: ${team.marketPressure.tradeLeverageHint}`
                : ""}
            </p>
          )}
          {capDetail.projected_deadline_space != null && (
            <p className="trade-drawer-line">Deadline room: {formatMoneyM(capDetail.projected_deadline_space)}</p>
          )}
          {capDetail.retained_slots_used != null && (
            <p className="trade-drawer-line">Retained slots: {capDetail.retained_slots_used}/{capDetail.retained_slots_max ?? 3}</p>
          )}
          {Number(capDetail.ltir_pool) > 0 && (
            <p className="trade-drawer-line">LTIR pool: {formatMoneyM(capDetail.ltir_pool)}</p>
          )}
          {team.needsSummary?.needs_short?.length > 0 && (
            <div className="trade-hub-chip-row">
              {team.needsSummary.needs_short.map((n) => (
                <span key={n} className="trade-hub-chip trade-hub-chip-need">{n}</span>
              ))}
            </div>
          )}
          {picks.length > 0 && (
            <>
              <div className="trade-hub-panel-title">Picks</div>
              {picks.map((p) => (
                <p key={p.id} className="trade-drawer-line">{pickTitle(p)} · {inferLogoAbbr(p.original_team_id, p.original_team_id)}</p>
              ))}
            </>
          )}
          {youth.length > 0 && (
            <>
              <div className="trade-hub-panel-title">Top Youth</div>
              {youth.map((p) => (
                <p key={p.id} className="trade-drawer-line">{p.name} · {displayOvr(p)} OVR</p>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  );
}




function formatRosterCapacityLine(team) {
  const rc = team?.rosterCapacity || {};
  const count = rc.nhl_count ?? team?.rosterCount;
  const max = rc.nhl_max ?? 23;
  if (count == null || !Number.isFinite(Number(count))) return null;
  return `${Math.round(Number(count))}/${Math.round(Number(max))} NHL`;
}

function formatRosterCompositionLine(team) {
  const rc = team?.rosterCapacity || {};
  if (rc.composition) return String(rc.composition);
  const f = rc.forwards;
  const d = rc.defense;
  const g = rc.goalies;
  if (f == null && d == null && g == null) return null;
  return `${f ?? "—"}F · ${d ?? "—"}D · ${g ?? "—"}G`;
}

function formatContractSlotsLine(team) {
  const slots = team?.contractSlots || {};
  const used = slots.used ?? slots.nhl_spcs_used;
  const limit = slots.limit ?? 50;
  if (used == null || !Number.isFinite(Number(used))) return null;
  return `${Math.round(Number(used))}/${Math.round(Number(limit))} SPC`;
}

function RosterCapacityStrip({ team, compact = false }) {
  if (!team) return null;
  const nhl = formatRosterCapacityLine(team);
  const composition = formatRosterCompositionLine(team);
  const slots = formatContractSlotsLine(team);
  if (!nhl && !composition && !slots) return null;
  const rc = team.rosterCapacity || {};
  const slotsObj = team.contractSlots || {};
  const nhlTone =
    Number(rc.nhl_count) > Number(rc.nhl_max ?? 23)
      ? "bad"
      : Number(rc.nhl_count) < Number(rc.nhl_min ?? 20)
        ? "warn"
        : "ok";
  const slotTone =
    Number(slotsObj.used) > Number(slotsObj.limit ?? 50)
      ? "bad"
      : Number(slotsObj.available) <= 2
        ? "warn"
        : "ok";

  return (
    <div className={`trade-roster-capacity${compact ? " is-compact" : ""}`} aria-label="Roster capacity">
      {!compact ? <span className="trade-roster-capacity__title">Roster Capacity</span> : null}
      <div className="trade-roster-capacity__row">
        {nhl ? <span className={`trade-roster-capacity__pill tone-${nhlTone}`}>{nhl}</span> : null}
        {composition ? <span className="trade-roster-capacity__pill">{composition}</span> : null}
        {slots ? <span className={`trade-roster-capacity__pill tone-${slotTone}`}>{slots}</span> : null}
      </div>
    </div>
  );
}

function TeamPlayersDrawer({
  team,
  side,
  meta,
  usedIds,
  onClose,
  onDragStart,
  onQuickAdd,
  onAssetClick,
  iceholeByPlayerId = null,
  onOpenIcehole = null,
}) {
  if (!team) return null;
  const cap =
    team.capSpace != null && Number.isFinite(Number(team.capSpace))
      ? formatCapCompact(team.capSpace)
      : "—";
  const po =
    team.playoffOdds != null && Number.isFinite(Number(team.playoffOdds))
      ? `${team.playoffOdds}%`
      : "—";
  const status = sidebarStatusLabel(team);

  return (
    <div className="trade-drawer-overlay trade-players-overlay" onClick={onClose}>
      <div
        className="trade-drawer trade-drawer-players trade-players-fullscreen"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="trade-drawer-head trade-players-full-head">
          <TradeLogo team={team} size={72} />
          <div className="trade-players-header-main">
            <strong>{team.name}</strong>
            <TeamIdentityTag teamId={team.id} abbr={team.abbr} name={team.name} className="is-block" />
            <span>{team.abbr} · Roster Assets · Click a line to add it to the package</span>
            <div className="trade-players-intel-strip">
              <span className="trade-players-intel-pill"><span>REC</span> {team.record || "—"}</span>
              <span className="trade-players-intel-pill"><span>SPACE</span> {cap}</span>
              <span className="trade-players-intel-pill"><span>PO</span> {po}</span>
              <span className="trade-players-intel-pill"><span>STATUS</span> {status}</span>
            </div>
            <RosterCapacityStrip team={team} compact />
          </div>
          <button type="button" className="trade-drawer-close" onClick={onClose}>×</button>
        </div>
        <div className="trade-drawer-body trade-drawer-players-body trade-players-full-body">
          <AssetPool
            teamId={team.id}
            side={side}
            meta={meta}
            usedIds={usedIds}
            onDragStart={onDragStart}
            onQuickAdd={onQuickAdd}
            onAssetClick={onAssetClick}
            iceholeByPlayerId={iceholeByPlayerId}
            onOpenIcehole={onOpenIcehole}
          />
        </div>
      </div>
    </div>
  );
}

function TradeImpactPreview({ userTeam, userOutgoing, partnerOutgoing, userAfterCap }) {
  const out = safeArray(userOutgoing).filter(Boolean);
  const inn = safeArray(partnerOutgoing).filter(Boolean);
  if (!out.length && !inn.length) return null;
  const grp = (a) => {
    const p = String(a?.pos || a?.position || "").toUpperCase();
    return p === "G" ? "g" : /D/.test(p) ? "d" : "f";
  };
  const isRosterPlayer = (a) =>
    a?.type !== "pick" && !a?.isDraftRights && !a?.isRfaRights && a?.type !== "prospect";
  const rc = userTeam?.rosterCapacity || {};
  const base = { f: Number(rc.forwards), d: Number(rc.defense), g: Number(rc.goalies) };
  const delta = { f: 0, d: 0, g: 0 };
  out.filter(isRosterPlayer).forEach((a) => { delta[grp(a)] -= 1; });
  inn.filter(isRosterPlayer).forEach((a) => { delta[grp(a)] += 1; });
  const capNow = Number(userTeam?.capSpace);
  const capAfter = Number(userAfterCap);
  const ages = (list) => list.filter(isRosterPlayer).map((a) => Number(a.age)).filter((n) => n > 0);
  const avg = (xs) => (xs.length ? xs.reduce((x, y) => x + y, 0) / xs.length : null);
  const ageOut = avg(ages(out));
  const ageIn = avg(ages(inn));
  const bestOvr = (list) => Math.max(0, ...list.filter(isRosterPlayer).map((a) => parseInt(displayOvr(a), 10) || 0));
  const picks = (list) => list.filter((a) => a?.type === "pick").length;
  const rows = [];
  ["f", "d", "g"].forEach((k) => {
    if (!delta[k]) return;
    const label = { f: "Forwards", d: "Defence", g: "Goalies" }[k];
    const now = Number.isFinite(base[k]) ? base[k] : null;
    rows.push({ k, label, before: now != null ? String(now) : "—", after: now != null ? String(now + delta[k]) : `${delta[k] > 0 ? "+" : ""}${delta[k]}`, tone: delta[k] > 0 ? "up" : "down" });
  });
  if (Number.isFinite(capNow) && Number.isFinite(capAfter) && Math.abs(capAfter - capNow) >= 0.005) {
    rows.push({ k: "cap", label: "Cap room", before: formatMoneyM(capNow), after: formatMoneyM(capAfter), tone: capAfter < 0 ? "bad" : capAfter > capNow ? "up" : "down" });
  }
  if (ageOut != null || ageIn != null) {
    rows.push({ k: "age", label: "Avg age moved", before: ageOut != null ? ageOut.toFixed(1) : "—", after: ageIn != null ? ageIn.toFixed(1) : "—", tone: "flat", note: "out → in" });
  }
  const bo = bestOvr(out);
  const bi = bestOvr(inn);
  if (bo || bi) rows.push({ k: "ovr", label: "Best player", before: bo ? `${bo} OVR` : "—", after: bi ? `${bi} OVR` : "—", tone: bi > bo ? "up" : bi < bo ? "down" : "flat", note: "out → in" });
  const pk = picks(inn) - picks(out);
  if (picks(inn) || picks(out)) rows.push({ k: "picks", label: "Draft picks", before: `${picks(out)} out`, after: `${picks(inn)} in`, tone: pk > 0 ? "up" : pk < 0 ? "down" : "flat" });
  if (!rows.length) return null;
  return (
    <section className="kd-impact" aria-label="What this trade does to your club">
      <header><strong>What it does to {userTeam?.abbr || "you"}</strong><span>before → after</span></header>
      <ul>
        {rows.map((r) => (
          <li key={r.k} className={`tone-${r.tone}`}>
            <em>{r.label}{r.note ? <small> ({r.note})</small> : null}</em>
            <span>{r.before}</span>
            <i aria-hidden="true">→</i>
            <b>{r.after}</b>
          </li>
        ))}
      </ul>
    </section>
  );
}

function TeamBrowserPanel({
  team,
  side,
  meta,
  usedIds,
  evaluation,
  onTeamClick,
  onViewPlayers,
  onAssetClick,
  onDragStart,
  onQuickAdd,
  isActive,
  projectedCapSpace = null,
  iceholeByPlayerId = null,
  onOpenIcehole = null,
  teamPicker = null,
  headAction = null,
}) {
  if (!team) return null;
  const baseCap = Number(team.capSpace);
  const liveCap = Number.isFinite(Number(projectedCapSpace)) ? Number(projectedCapSpace) : baseCap;
  const capDelta = Number.isFinite(baseCap) && Number.isFinite(liveCap) ? liveCap - baseCap : 0;
  const capTone = !Number.isFinite(liveCap) ? "" : liveCap < 0 ? "bad" : Math.abs(capDelta) >= 0.005 ? (capDelta > 0 ? "ok" : "warn") : "";
  const nhlLine = formatRosterCapacityLine(team);
  const composition = formatRosterCompositionLine(team);

  const hue = Number.isFinite(Number(team.hue)) ? Number(team.hue) : 210;
  return (
    <aside
      className={`kd-rail side-${side}${isActive ? " is-active" : ""}`}
      style={{ "--kd-team": `hsl(${hue} 62% 46%)`, "--kd-team-dk": `hsl(${hue} 60% 24%)` }}
    >
      <header className="kd-rail-head">
        <button type="button" className="kd-rail-logo" onClick={() => onTeamClick?.(team)} title="Team details" aria-label={`${team.name || team.abbr} details`}>
          <TradeLogo team={team} size={44} />
        </button>
        <div className="kd-rail-name">
          <small>{side === "left" ? "Your club" : "Trading with"}</small>
          {teamPicker || <strong>{team.name || team.abbr}</strong>}
          <em>{sidebarStatusLabel(team)}{team.record ? ` · ${team.record}` : ""}</em>
        </div>
        <div className="kd-rail-acts">
          <button type="button" className="kd-rail-full" onClick={() => onViewPlayers?.()} title="Open the full roster view">
            Full roster
          </button>
          {headAction}
        </div>
      </header>
      <div className="kd-rail-line">
        <span className={capTone ? `tone-${capTone}` : ""}>
          <em>{Math.abs(capDelta) >= 0.005 ? "Cap after" : "Cap space"}</em>
          <b>{Number.isFinite(liveCap) ? formatCapCompact(liveCap) : "—"}</b>
        </span>
        <span><em>Roster</em><b>{nhlLine ? nhlLine.replace(/\s*NHL$/i, "") : "—"}</b></span>
        {composition ? <span><b className="is-small">{composition}</b></span> : null}
      </div>
      <AssetPool
        teamId={team.id}
        side={side}
        meta={meta}
        usedIds={usedIds}
        onDragStart={onDragStart}
        onQuickAdd={onQuickAdd}
        onAssetClick={onAssetClick}
        iceholeByPlayerId={iceholeByPlayerId}
        onOpenIcehole={onOpenIcehole}
      />
    </aside>
  );
}

function classifyTradeSubmitError(message) {
  const raw = String(message || "").toLowerCase();

  if (
    raw.includes("pick registry") ||
    raw.includes("draft pick") ||
    raw.includes("unresolved pick") ||
    raw.includes("owned_pick") ||
    raw.includes("current_owner")
  ) {
    return {
      label: "PICK ERROR",
      detail: "Draft pick ownership failed.",
      severity: "technical",
    };
  }

  if (raw.includes("cap") || raw.includes("salary")) {
    return {
      label: "CAP BLOCKED",
      detail: "Salary rules blocked it.",
      severity: "blocked",
    };
  }

  if (
    raw.includes("clause") ||
    raw.includes("ntc") ||
    raw.includes("nmc") ||
    raw.includes("no-trade") ||
    raw.includes("no movement")
  ) {
    return {
      label: "CLAUSE BLOCKED",
      detail: "Contract clause blocked it.",
      severity: "blocked",
    };
  }

  if (raw.includes("slot") || raw.includes("contract")) {
    return {
      label: "SLOT BLOCKED",
      detail: "Contract slots blocked it.",
      severity: "blocked",
    };
  }

  return {
    label: "TRADE FAILED",
    detail: "Server rejected trade.",
    severity: "rejected",
  };
}

function shortProposeReason(evaluation, bothSidesHaveAssets, evaluating, protectedConflict = []) {
  if (!bothSidesHaveAssets) return "Add assets to both sides";
  if (protectedConflict.length) return `Blocked: ${playerLastName(protectedConflict[0])} untouchable`;
  if (evaluating) return "Checking…";
  if (!evaluation) return "";

  const detail = evaluation?.trade_review?.block_detail || evaluation?.block_detail;
  if (detail?.message && (!evaluation.accepted || !evaluation.can_execute)) {
    return detail.message;
  }

  const reasons = safeArray(evaluation.rejection_reasons);
  if (reasons[0]) return String(reasons[0]);

  const blob = reasons.join(" ").toLowerCase();
  if (blob.includes("pick")) return "Pick ownership problem";
  if (blob.includes("cap")) return "Cap problem";
  if (blob.includes("clause")) return "Clause blocked";
  if (blob.includes("slot")) return "Roster slot risk";
  if (!evaluation.can_execute) return "Rules blocked this trade";
  if (evaluation.accepted === false) return "Partner needs a better return";
  if (evaluation.accepted) return "Ready";
  return "Pending";
}

function resolveDeskBlockDetail({
  evaluation,
  hasProposed,
  bothSidesHaveAssets,
  protectedConflict,
  softProtectedConflict,
  partnerTeam,
  userTeam,
  userOutgoing,
  partnerOutgoing,
}) {
  if (protectedConflict.length) {
    return {
      code: "PROTECTED",
      message: `${partnerTeam?.abbr || "Partner"} will not trade ${playerLastName(protectedConflict[0])}.`,
      unblock_hint: "Remove the untouchable from the package.",
      tone: "bad",
      badge: "BLOCKED",
    };
  }

  if (!bothSidesHaveAssets) {
    const missing =
      userOutgoing.length === 0 && partnerOutgoing.length === 0
        ? "both packages"
        : userOutgoing.length === 0
          ? "your package"
          : "the partner package";
    return {
      code: "INCOMPLETE",
      message: `Add assets to ${missing}.`,
      unblock_hint: "",
      tone: "warn",
      badge: null,
    };
  }

  if (hasProposed && evaluation) {
    const detail = evaluation.trade_review?.block_detail || evaluation.block_detail;
    if (detail?.message && (!evaluation.accepted || !evaluation.can_execute)) {
      return {
        code: detail.code || "BLOCKED",
        message: detail.message,
        unblock_hint: detail.unblock_hint || "",
        tone: tradeOutcomeTone(evaluation, true) === "warn" ? "warn" : "bad",
        badge: tradeOutcomeLabel(evaluation, true),
      };
    }
    if (evaluation.accepted && evaluation.can_execute) {
      return {
        code: "ACCEPTED",
        message: "Deal is ready to execute.",
        unblock_hint: "",
        tone: "good",
        badge: "ACCEPTED",
      };
    }
  }

  if (softProtectedConflict.length) {
    return {
      code: "CORE",
      message: `${playerLastName(softProtectedConflict[0])} is core — partner may reject.`,
      unblock_hint: "Swap for a lesser ask or add a sweetener.",
      tone: "warn",
      badge: "RISK",
    };
  }

  const partnerAfter = projectedTeamCapSpace(partnerTeam, partnerOutgoing, userOutgoing);
  if (Number.isFinite(partnerAfter) && partnerAfter < -0.05) {
    return {
      code: "CAP",
      message: `${partnerTeam?.abbr || "Partner"} would be −${formatMoneyShort(Math.abs(partnerAfter))} under.`,
      unblock_hint: "Retain salary or move salary the other way.",
      tone: "bad",
      badge: "BLOCKED",
    };
  }

  const userAfter = projectedTeamCapSpace(userTeam, userOutgoing, partnerOutgoing);
  if (Number.isFinite(userAfter) && userAfter < -0.05) {
    return {
      code: "CAP",
      message: `You would be −${formatMoneyShort(Math.abs(userAfter))} under.`,
      unblock_hint: "Retain salary or move salary out.",
      tone: "bad",
      badge: "BLOCKED",
    };
  }

  return null;
}

function buildTradeDecisionToast({
  accepted,
  evaluation,
  userOutgoing,
  fanMeter,
  fanReaction,
  errorMessage,
  partnerAbbr,
}) {
  const fan = fanReaction || (typeof fanMeter === "object" ? fanMeter : null);
  const fanScore = Number(fan?.score ?? fanMeter ?? 50);
  const fanFx = fan?.effects || evaluation?.fan_reaction?.fan_effects || null;
  const fanHeatLabel = fan?.heatLabel || evaluation?.fan_reaction?.fan_heat_label || "";
  const userBd = evaluation?.asset_breakdown?.user || {};
  const userNet = Number(userBd.net) || 0;
  const fairnessGap = Number(evaluation?.fairness_gap);
  const blockDetail = evaluation?.trade_review?.block_detail || evaluation?.block_detail || {};
  const detailMessage = String(blockDetail.message || "").trim();
  const detailUnblock = String(blockDetail.unblock_hint || "").trim();
  const rejectionList = safeArray(evaluation?.rejection_reasons)
    .map((r) => String(r || "").replace(/Package net value \([^)]*\) is too unfavorable/, "you are asking for more than you give").trim())
    .filter(Boolean);
  const reasonsText = rejectionList.join(" ").toLowerCase();
  const rawError = String(errorMessage || "").toLowerCase();
  const allReasons = `${reasonsText} ${rawError} ${detailMessage.toLowerCase()}`;

  if (accepted) {
    const partner = partnerAbbr || "partner";
    if (userNet >= 12) {
      return {
        type: "accepted",
        severity: "steal",
        title: "TRADE COMPLETE",
        badge: "FLEECE",
        message: `Deal with ${partner} is locked in — you won this one.`,
        modal: true,
      };
    }

    if (fanScore < 40) {
      const fx = fanEffectsSummary(fanFx);
      return {
        type: "accepted",
        severity: "risky",
        title: "TRADE COMPLETE",
        badge: "FAN RISK",
        message: fan?.summary || `Deal with ${partner} is done, but fans are restless.`,
        fanHeatLabel: fanHeatLabel || "Backlash",
        fanEffects: fx,
        modal: true,
      };
    }

    if (Math.abs(userNet) <= 4) {
      return {
        type: "accepted",
        severity: "fair",
        title: "TRADE COMPLETE",
        badge: "FAIR DEAL",
        message: `Deal with ${partner} is done.`,
        modal: true,
      };
    }

    return {
      type: "accepted",
      severity: "swing",
      title: "TRADE COMPLETE",
      badge: "BIG SWING",
      message: `Bold deal with ${partner} is complete.`,
      modal: true,
    };
  }

  if (!accepted) {
    const classified = classifyTradeSubmitError(errorMessage);

    if (classified.label === "PICK ERROR") {
      return {
        type: "rejected",
        severity: "technical",
        title: "FAILED",
        badge: "PICK ERROR",
        message: "Backend pick bug.",
      };
    }
  }

  if (allReasons.includes("cap") || allReasons.includes("salary")) {
    return {
      type: "rejected",
      severity: "blocked",
      title: "BLOCKED",
      badge: "CAP BLOCK",
      message: detailMessage || "Clear space.",
      unblockHint: detailUnblock,
      reasons: rejectionList,
      modal: true,
    };
  }

  if (
    allReasons.includes("clause") ||
    allReasons.includes("ntc") ||
    allReasons.includes("nmc") ||
    allReasons.includes("no-trade") ||
    allReasons.includes("no-movement")
  ) {
    return {
      type: "rejected",
      severity: "blocked",
      title: "BLOCKED",
      badge: "CLAUSE BLOCK",
      message: detailMessage || "Player declined.",
      unblockHint: detailUnblock,
      reasons: rejectionList,
      modal: true,
    };
  }

  if (allReasons.includes("roster") || allReasons.includes("slot")) {
    return {
      type: "rejected",
      severity: "blocked",
      title: "BLOCKED",
      badge: "ROSTER BLOCK",
      message: detailMessage || "Roster or contract slots do not fit.",
      unblockHint: detailUnblock || "Move a player out or free an SPC slot.",
      reasons: rejectionList,
      modal: true,
    };
  }

  if (evaluation?.can_execute && evaluation?.accepted === false && userNet > -8) {
    return {
      type: "rejected",
      severity: "close",
      title: "REJECTED",
      badge: "CLOSE",
      message: detailMessage || "Add sweetener.",
      unblockHint: detailUnblock || "Add a pick or swap for a lesser ask.",
      reasons: rejectionList,
      valueGap: Number.isFinite(fairnessGap) ? fairnessGap : null,
      modal: true,
    };
  }

  return {
    type: "rejected",
    severity: "lowball",
    title: "REJECTED",
    badge: "LOWBALL",
    message: detailMessage || "Not enough.",
    unblockHint: detailUnblock || "Improve the package value.",
    reasons: rejectionList,
    valueGap: Number.isFinite(fairnessGap) ? fairnessGap : null,
    modal: true,
  };
}

/* ===================================================================================
   DEADLINE DAY war room. One screen, no scroll: clock + coffee up top, phone lines on
   the left, the insider panel in the middle, your block and shopping list on the right,
   a ticker along the bottom. Backed by /api/franchise/deadline-day.
   =================================================================================== */
const DDW_PAGE = 3;

function ddwAssetLabel(a) {
  if (!a) return "";
  if (a.type === "pick") return `${a.year || ""} R${a.round || "?"} pick`.trim();
  return a.name || "Player";
}

function DdwAssets({ list, empty }) {
  const rows = safeArray(list);
  if (!rows.length) return <p className="ddw-none">{empty}</p>;
  return (
    <ul className="ddw-assets">
      {rows.slice(0, 3).map((a) => (
        <li key={`${a.type}-${a.id}`} className={`is-${a.type || "player"}`}>
          {a.type === "pick" ? <i className="ddw-pickchip">PICK</i> : <i className="ddw-ovr">{Math.round(Number(a.ovr ?? a.overall) || 0) || "—"}</i>}
          <span>{ddwAssetLabel(a)}</span>
          {a.type !== "pick" && (a.pos || a.position) ? <em>{a.pos || a.position}{a.age ? ` · ${a.age}` : ""}</em> : null}
        </li>
      ))}
      {rows.length > 3 ? <li className="ddw-more">+{rows.length - 3} more</li> : null}
    </ul>
  );
}

function DdwCall({ call, busy, coffee, onAct, fresh }) {
  const o = call.offer || {};
  const lev = call.kind === "leverage";
  return (
    <article className={`ddw-call is-${call.kind}${fresh ? " is-new" : ""}${o.desperate ? " is-desperate" : ""}${o.lowball ? " is-lowball" : ""}`}>
      <header className="ddw-call__head">
        <span className="ddw-call__logo"><TradeLogo team={call.team} size={40} /></span>
        <span className="ddw-call__who">
          <strong>{call.team?.gm}</strong>
          <em>{call.team?.abbr} · {call.label}</em>
        </span>
        <span className="ddw-call__timer" title="The offer expires at this time">Until {call.expires_label}</span>
      </header>
      <p className="ddw-call__quote">“{call.quote}”</p>
      <CallCard offer={o} />
      {lev ? (
        <div className="ddw-bluff" title="Your read on whether this GM is bluffing. It can be wrong.">
          <em>Is he bluffing?</em>
          <i><s style={{ "--w": `${Math.max(0, Math.min(100, Number(call.bluff_meter) || 0))}%` }} /></i>
          <b>{call.verified ? "No, it is real" : `${call.bluff_meter}% likely`}</b>
        </div>
      ) : null}
      {call.reply ? <p className="ddw-call__reply">{call.reply}</p> : null}
      <div className="ddw-call__acts">
        <button type="button" className="ddw-btn is-go" disabled={busy} onClick={() => onAct("accept", { callId: call.id })}>Accept</button>
        {lev && !call.verified ? (
          <button type="button" className="ddw-btn is-bluff" disabled={busy || coffee <= 0} onClick={() => onAct("call_bluff", { callId: call.id })}>Call his bluff</button>
        ) : null}
        <button type="button" className="ddw-btn is-hang" disabled={busy} onClick={() => onAct("decline", { callId: call.id })}>Hang up</button>
      </div>
    </article>
  );
}

const DDW_RESULT = {
  accepted: ["DEAL!", "is-good"],
  declined: ["Hung up", "is-dim"],
  expired: ["Missed", "is-dim"],
  vanished: ["Bluffed you", "is-bad"],
  busted: ["Busted!", "is-good"],
  failed: ["League said no", "is-bad"],
};

const DDD_DIR = { rebuild: "Seller", middle: "Bubble", contend: "Buyer", contender: "Buyer", retool: "Retool" };

function dddLine(r) {
  if (r.type === "pick") return r.original ? `via ${r.original}` : "draft pick";
  if (r.pos === "G") return r.gp ? `${r.gp} GP${r.sv_pct ? ` · ${Number(r.sv_pct).toFixed(3).replace(/^0/, "")}` : ""}${r.gaa ? ` · ${Number(r.gaa).toFixed(2)} GAA` : ""}` : "no starts";
  return r.gp != null ? `${r.gp} GP · ${r.g ?? 0}G ${r.a ?? 0}A ${r.pts ?? 0}P · ${Number(r.plusMinus) > 0 ? "+" : ""}${r.plusMinus ?? 0}` : "no games";
}

function DddTable({ title, rows, picks, picked, onToggle, maxValue, tone }) {
  const [tab, setTab] = useState("players");
  const [sort, setSort] = useState("value");
  const list = tab === "players" ? [...safeArray(rows)] : safeArray(picks);
  if (tab === "players") {
    list.sort((a, b) => {
      if (sort === "age") return (a.age ?? 99) - (b.age ?? 99);
      if (sort === "cap") return (b.cap_m || 0) - (a.cap_m || 0);
      if (sort === "pts") return (b.pts ?? -1) - (a.pts ?? -1);
      if (sort === "ovr") return (b.ovr || 0) - (a.ovr || 0);
      return (b.value || 0) - (a.value || 0);
    });
  }
  return (
    <div className={`ddd-side is-${tone}`}>
      <header className="ddd-side__head">
        <h3>{title}</h3>
        <span className="ddd-tabs">
          <button type="button" className={tab === "players" ? "is-on" : ""} onClick={() => setTab("players")}>Players</button>
          <button type="button" className={tab === "picks" ? "is-on" : ""} onClick={() => setTab("picks")}>Picks</button>
        </span>
        {tab === "players" ? (
          <select className="ddd-sort" value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort roster">
            <option value="value">Trade value</option><option value="ovr">OVR</option><option value="pts">Points</option>
            <option value="age">Youngest</option><option value="cap">Cap hit</option>
          </select>
        ) : null}
      </header>
      <div className="ddd-rows">
        {tab === "players" ? <div className="ddd-row is-head"><span /><span>Player</span><span>Age</span><span>This season</span><span>Contract</span><span>Value</span></div> : null}
        {list.map((r) => {
          const on = picked.some((x) => x.id === r.id && x.type === r.type);
          const vw = Math.max(3, Math.min(100, Math.sqrt(Math.max(0, r.value || 0) / Math.max(1, maxValue)) * 100));
          return (
            <button type="button" key={`${r.type}-${r.id}`} className={`ddd-row${on ? " is-on" : ""}${r.injured ? " is-hurt" : ""}`} onClick={() => onToggle(r)} aria-pressed={on}>
              {r.type === "pick" ? <i className="ddw-pickchip">R{r.round}</i> : <i className="ddw-ovr">{r.ovr}</i>}
              <span className="ddd-who"><b>{r.type === "pick" ? `${r.year} round ${r.round}` : r.name}{r.rental ? <i className="ddw-rental">Last year of deal</i> : null}{r.injured ? <i className="ddd-hurt">INJ</i> : null}</b>
                <em>{r.type === "pick" ? dddLine(r) : `${r.pos}${r.tier ? ` · ${r.tier}` : ""}`}</em></span>
              {r.type === "pick" ? null : <span className="ddd-age">{r.age ?? "—"}</span>}
              {r.type === "pick" ? null : <span className="ddd-line">{dddLine(r)}</span>}
              {r.type === "pick" ? null : <span className="ddd-cap">${Number(r.cap_m || 0).toFixed(2)}M<small>{r.years != null ? `${r.years} yr${r.years === 1 ? "" : "s"}` : "—"}</small></span>}
              <span className="ddd-val" title={`Trade value ${r.value ?? "—"}`}><s style={{ width: `${vw}%` }} /><small>{r.value != null ? Math.round(r.value) : "—"}</small></span>
            </button>
          );
        })}
        {!list.length ? <p className="ddw-none">Nothing here.</p> : null}
      </div>
    </div>
  );
}

function DeadlineDesk({ live, busy, onClose, onDeal }) {
  const [desk, setDesk] = useState(null);
  const [partner, setPartner] = useState("");
  const [give, setGive] = useState([]);
  const [get, setGet] = useState([]);
  const [ev, setEv] = useState(null);
  const [working, setWorking] = useState(false);
  const [err, setErr] = useState("");

  const load = useCallback(async (tid) => {
    setWorking(true); setErr("");
    try { setDesk(await getDeadlineDesk(tid)); } catch (e) { setErr(e?.response?.data?.detail || "Couldn't load the rosters."); }
    finally { setWorking(false); }
  }, []);
  useEffect(() => { load(""); }, [load]);

  const pickPartner = (tid) => { setPartner(tid); setGive([]); setGet([]); setEv(null); load(tid); };
  const toggle = (setter) => (r) => { setEv(null); setter((xs) => (xs.some((x) => x.id === r.id && x.type === r.type) ? xs.filter((x) => !(x.id === r.id && x.type === r.type)) : [...xs, r])); };

  const sum = (xs) => xs.reduce((t, x) => t + (Number(x.value) || 0), 0);
  const capOf = (xs) => xs.reduce((t, x) => t + (x.type === "player" ? Number(x.cap_m) || 0 : 0), 0);
  const gv = sum(give); const tv = sum(get);
  const capNet = capOf(get) - capOf(give);
  const lean = gv + tv > 0 ? tv / (gv + tv) : 0.5;
  const maxValue = Math.max(1, ...safeArray(desk?.mine).map((r) => r.value || 0), ...safeArray(desk?.theirs).map((r) => r.value || 0));
  const pt = desk?.partner;

  const send = async (execute) => {
    if (!partner || (!give.length && !get.length)) return;
    setWorking(true); setErr("");
    try {
      const res = await proposeDeadlineDeal(partner, give, get, execute);
      setEv(res?.evaluation || null);
      if (execute) {
        onDeal?.(res);
        if (res?.traded) { setGive([]); setGet([]); load(partner); }
      }
    } catch (e) { setErr(e?.response?.data?.detail || "The league office bounced it."); }
    finally { setWorking(false); }
  };

  const verdict = ev ? (ev.accepted ? ["They'd take it", "is-good"] : ev.verdict === "blocked" ? ["League office blocks it", "is-bad"] : ["They'd pass", "is-bad"]) : null;
  return (
    <section className="ddd" aria-label="Trade desk">
      <header className="ddd-head">
        <h2>🛠 Trade desk <small>Build your own deal: pick any club, choose what you give and what you get.</small></h2>
        <button type="button" className="ddw-btn is-mini" onClick={onClose}>✕ Close</button>
      </header>
      <div className="ddd-partners" role="radiogroup" aria-label="Trade partner">
        {safeArray(desk?.partners).map((t) => (
          <button type="button" key={t.id} role="radio" aria-checked={partner === t.id} className={`ddd-partner is-${t.direction || "middle"}${partner === t.id ? " is-on" : ""}`} onClick={() => pickPartner(t.id)} title={`${t.name || t.abbr} · ${DDD_DIR[t.direction] || "Bubble"}`}>
            <TradeLogo team={t} size={30} /><b>{t.abbr}</b><em>{DDD_DIR[t.direction] || "Bubble"}</em>
          </button>
        ))}
      </div>
      {err ? <p className="ddd-err">{err}</p> : null}
      <div className="ddd-board">
        <DddTable title="You give" rows={desk?.mine} picks={desk?.my_picks} picked={give} onToggle={toggle(setGive)} maxValue={maxValue} tone="give" />
        <div className="ddd-mid">
          <div className="ddd-scale" title="Trade value of what you get vs. what you give">
            <span>Give <b>{Math.round(gv)}</b></span>
            <i><s style={{ left: `${Math.round(lean * 100)}%` }} /></i>
            <span>Get <b>{Math.round(tv)}</b></span>
          </div>
          <p className={`ddd-capnet${capNet > 0 ? " is-up" : ""}`}>Cap {capNet >= 0 ? "+" : "−"}${Math.abs(capNet).toFixed(2)}M on your books</p>
          <ul className="ddd-basket">
            {give.map((a) => <li key={`g-${a.id}`} className="is-give">− {ddwAssetLabel(a)}</li>)}
            {get.map((a) => <li key={`t-${a.id}`} className="is-get">+ {ddwAssetLabel(a)}</li>)}
            {!give.length && !get.length ? <li className="ddw-none">{partner ? "Click rows on both sides to build it." : "Pick a club above."}</li> : null}
          </ul>
          <div className="ddd-acts">
            <button type="button" className="ddw-btn" disabled={working || !partner || (!give.length && !get.length)} onClick={() => send(false)}>Ask their read</button>
            <button type="button" className="ddw-btn is-go" disabled={working || busy || !live || !partner || (!give.length && !get.length)} onClick={() => send(true)}>☎ Send offer</button>
          </div>
          {verdict ? (
            <div className={`ddd-verdict ${verdict[1]}`}>
              <b>{verdict[0]}</b>
              {safeArray(ev.rejection_reasons).slice(0, 3).map((r) => <span key={r}>{r}</span>)}
            </div>
          ) : null}
          <small className="ddd-note">Sending costs 10 minutes on the clock. "Ask their read" is free.</small>
        </div>
        {pt ? (
          <DddTable title={`${pt.abbr} give`} rows={desk?.theirs} picks={desk?.their_picks} picked={get} onToggle={toggle(setGet)} maxValue={maxValue} tone="get" />
        ) : <div className="ddd-side is-empty"><p>{working ? "Pulling their roster…" : "Choose a trade partner to see their roster."}</p></div>}
      </div>
    </section>
  );
}

export function DeadlineDayScreen() {
  const { setScreen, refreshFranchise, resumeInterruptedSim } = useGameUI();
  const [dd, setDd] = useState(null);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState(null);
  const [page, setPage] = useState(0);
  const [deskOpen, setDeskOpen] = useState(false);
  const seenCalls = useRef(new Set());
  const [freshIds, setFreshIds] = useState([]);

  const absorb = useCallback((payload) => {
    if (!payload) return;
    const ids = safeArray(payload.calls).map((c) => c.id);
    const fresh = ids.filter((id) => !seenCalls.current.has(id));
    ids.forEach((id) => seenCalls.current.add(id));
    setFreshIds(fresh);
    setDd(payload);
  }, []);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        let p = await getDeadlineDay();
        if (p && (p.status === "invite" || (p.status === "none" && p.pending))) p = await startDeadlineDay();
        if (alive) absorb(p);
      } catch (e) {
        if (alive) setToast({ tone: "bad", text: e?.response?.data?.detail || "Couldn't reach the war room." });
      }
    })();
    return () => { alive = false; };
  }, [absorb]);

  useEffect(() => {
    if (!toast) return undefined;
    const t = setTimeout(() => setToast(null), 4200);
    return () => clearTimeout(t);
  }, [toast]);

  const run = useCallback(async (fn, okTone = "info") => {
    if (busy) return;
    setBusy(true);
    try {
      const res = await fn();
      const payload = res?.payload || res?.deadline_day || res;
      absorb(payload);
      if (res?.message) setToast({ tone: res.traded ? "good" : okTone, text: res.message });
      if (res?.traded) refreshFranchise?.();
    } catch (e) {
      setToast({ tone: "bad", text: e?.response?.data?.detail || "That didn't go through." });
    } finally {
      setBusy(false);
    }
  }, [busy, absorb, refreshFranchise]);

  const act = (action, args) => run(() => deadlineDayAction(action, args));
  const tick = (n) => run(() => tickDeadlineDay(n));
  const skip = () => run(async () => {
    const r = await skipDeadlineDay();
    refreshFranchise?.();
    return r;
  });
  const leave = () => {
    const done = dd?.status === "final" || dd?.status === "skipped";
    refreshFranchise?.();
    setScreen(SCREENS.HUB);
    // Season / multi-day bulk that paused for Deadline Day picks up again once the desk closes.
    if (done) resumeInterruptedSim?.();
  };

  if (dd && (!dd.status || dd.status === "none")) {
    return (
      <div className="ddw is-loading">
        <div className="ddw-loading"><b>☎</b><strong>Deadline Day isn't today</strong><span>The war room opens on the trade deadline.</span>
          <button type="button" className="ddw-btn" onClick={leave}>◀ Back to the hub</button></div>
      </div>
    );
  }

  if (!dd || !dd.status || dd.status === "none" || dd.status === "invite") {
    return (
      <div className="ddw is-loading">
        <div className="ddw-loading"><b>☎</b><strong>Patching you into the war room…</strong>{toast ? <em>{toast.text}</em> : null}
          <button type="button" className="ddw-btn" onClick={leave}>◀ Back to the hub</button></div>
      </div>
    );
  }

  const calls = safeArray(dd.calls);
  const pages = Math.max(1, Math.ceil(calls.length / DDW_PAGE));
  const pg = Math.min(page, pages - 1);
  const shownCalls = calls.slice(pg * DDW_PAGE, pg * DDW_PAGE + DDW_PAGE);
  const feed = safeArray(dd.feed);
  const breaking = feed.find((f) => f.big) || feed[0];
  const rest = feed.filter((f) => f !== breaking).slice(0, 12);
  const insiders = Object.fromEntries(safeArray(dd.insiders).map((i) => [i.key, i]));
  const team = dd.team || {};
  const live = dd.status === "live";
  const minutes = Number(dd.minutes_left) || 0;
  const coffee = Number(dd.coffee) || 0;
  const tickerItems = feed.slice(0, 14);
  const dirLabel = { contend: "Buyer", rebuild: "Seller", middle: "Bubble team" }[team.direction] || "Bubble team";

  return (
    <div className={`ddw${dd.frenzy ? " is-frenzy" : ""}${live ? "" : " is-over"}`}>
      <header className="ddw-top">
        <button type="button" className="ddw-back" onClick={leave}>◀ Hub</button>
        <div className="ddw-logo" aria-label="Deadline Day">
          <span>DEADLINE</span><b>DAY</b><i className={live ? "is-live" : ""}>{live ? "Live" : "Over"}</i>
        </div>
        <div className="ddw-clock">
          <em>{dd.frenzy ? "Final hour" : "The time is"}</em>
          <strong>{dd.clock_label}</strong>
          <i className="ddw-clockbar"><s style={{ width: `${Math.round((Number(dd.progress) || 0) * 100)}%` }} /></i>
          <small>{live ? `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m left. Trades close at ${dd.close_label}` : `Closed at ${dd.close_label}`}</small>
        </div>
        <div className="ddw-stats">
          <span><em>Cap space</em><b>{team.cap_space_m != null ? `$${Number(team.cap_space_m).toFixed(2)}M` : "—"}</b></span>
          <span><em>Roster</em><b>{team.roster_n ?? "—"}/23</b></span>
          <span><em>League trades</em><b>{dd.league_trades}</b></span>
          <span><em>Your trades</em><b>{safeArray(dd.your_trades).length}</b></span>
        </div>
        <div className="ddw-coffee" title="Offering a player around, leaking a name, calling a GM and calling a bluff each use one move">
          <em>Moves left</em>
          <span>{Array.from({ length: Number(dd.coffee_max) || 6 }).map((_, i) => <i key={i} className={i < coffee ? "is-full" : ""} />)}</span><b>{coffee}</b>
        </div>
        <div className="ddw-go">
          <button type="button" className="ddw-btn is-go is-big" disabled={busy || !live} onClick={() => tick(1)}>{busy ? "Working the phones…" : "Next 30 minutes"}</button>
          <button type="button" className={`ddw-btn is-desk${deskOpen ? " is-on" : ""}`} onClick={() => setDeskOpen((v) => !v)}>Build a trade</button>
          <button type="button" className="ddw-btn is-red" disabled={busy || !live} onClick={() => tick(12)}>Skip to 3:00 PM</button>
        </div>
      </header>

      {deskOpen ? (
        <DeadlineDesk live={live} busy={busy} onClose={() => setDeskOpen(false)} onDeal={(res) => {
          absorb(res?.payload);
          if (res?.message) setToast({ tone: res.traded ? "good" : "info", text: res.message });
          if (res?.traded) refreshFranchise?.();
        }} />
      ) : null}
      <main className="ddw-grid">
        <section className="ddw-col ddw-phones">
          <header className="ddw-col__head">
            <h2>Offers for you</h2>
            <span className="ddw-chip">{calls.length} waiting</span>
            {pages > 1 ? (
              <span className="ddw-pager">
                <button type="button" onClick={() => setPage(Math.max(0, pg - 1))} disabled={pg === 0}>◀</button>
                <b>{pg + 1}/{pages}</b>
                <button type="button" onClick={() => setPage(Math.min(pages - 1, pg + 1))} disabled={pg >= pages - 1}>▶</button>
              </span>
            ) : null}
          </header>
          <div className="ddw-calls">
            {shownCalls.length ? shownCalls.map((c) => (
              <DdwCall key={c.id} call={c} busy={busy || !live} coffee={coffee} onAct={act} fresh={freshIds.includes(c.id)} />
            )) : (
              <div className="ddw-quiet"><strong>Nobody is calling.</strong><span>Offer one of your players around, or call about a player you want.</span></div>
            )}
          </div>
          {safeArray(dd.recent_calls).length ? (
            <ul className="ddw-recent">
              {safeArray(dd.recent_calls).slice(0, 3).map((c) => {
                const [label, tone] = DDW_RESULT[c.status] || [c.status, "is-dim"];
                return <li key={c.id} className={tone}><b>{label}</b><span>{c.team?.abbr} · {c.reply || c.headline}</span></li>;
              })}
            </ul>
          ) : null}
        </section>

        <section className="ddw-col ddw-panel">
          <header className="ddw-col__head">
            <h2>Trades and rumours</h2>
            <span className="ddw-insiders">
              {safeArray(dd.insiders).map((i) => (
                <i key={i.key} title={`${i.name} · ${i.role}`} style={{ "--ih": i.hue }}>{i.tag}</i>
              ))}
            </span>
          </header>
          {breaking ? (
            <article className={`ddw-breaking is-${breaking.kind}`}>
              <span className="ddw-stamp">{breaking.kind === "trade" || breaking.kind === "you" ? "TRADE!" : breaking.kind === "leverage" ? "BLUFF!" : breaking.kind === "rumour" ? "RUMOUR" : "BREAKING"}</span>
              <div className="ddw-breaking__who">
                <i style={{ "--ih": insiders[breaking.insider]?.hue ?? 210 }}>{insiders[breaking.insider]?.tag || "TV"}</i>
                <span><b>{insiders[breaking.insider]?.name || "Deadline Desk"}</b><em>{breaking.time}</em></span>
              </div>
              <p>{breaking.text}</p>
              <div className="ddw-breaking__teams">
                {safeArray(breaking.teams).slice(0, 2).map((t) => <span key={t.id || t}><TradeLogo team={typeof t === "object" ? t : { id: t }} size={46} /></span>)}
              </div>
            </article>
          ) : null}
          <ul className="ddw-feed">
            {rest.map((f) => (
              <li key={f.n} className={`is-${f.kind}`}>
                <i style={{ "--ih": insiders[f.insider]?.hue ?? 210 }}>{insiders[f.insider]?.tag || "TV"}</i>
                <time>{f.time}</time>
                <span>{f.text}</span>
              </li>
            ))}
          </ul>
          {/* Puckr reaction to the deadline (same posts as the Social tab's Deadline pill). */}
          <EventMediaBar event="deadline" rev={`${feed.length}:${dd.clock || dd.progress || ""}`} userTeamId={String(team?.id || team?.team_id || "")}
            defaultOpen={false} title="Deadline media · fans & insiders" className="evmb--ddw" />
        </section>

        <section className="ddw-col ddw-room">
          <header className="ddw-col__head">
            <h2>Your moves</h2>
            <span className={`ddw-chip is-${team.direction || "middle"}`}>{dirLabel}</span>
          </header>
          <div className="ddw-needs">
            <em>Needs</em>
            {safeArray(team.needs).map((n) => <span key={n}>{n}</span>)}
          </div>
          <div className="ddw-sub">
            <h3>Players you could trade <small>Longer bar: more clubs want him</small></h3>
            <ul className="ddw-block">
              {safeArray(dd.block).slice(0, 5).map((p) => (
                <li key={p.id}>
                  <i className="ddw-ovr">{p.ovr}</i>
                  <span className="ddw-block__who"><b>{p.name}</b><em>{p.pos}{p.age ? ` · ${p.age}y` : ""} · {p.years != null ? `${p.years} yr${p.years === 1 ? "" : "s"}` : "—"} · ${Number(p.cap_m || 0).toFixed(1)}M</em></span>
                  <span className="ddw-heat" title={`Interest: ${p.heat} of 100`}><s style={{ width: `${Math.max(4, p.heat)}%` }} /></span>
                  <button type="button" className="ddw-btn is-mini" disabled={busy || !live || coffee <= 0} onClick={() => act("shop", { playerId: p.id })} title="Ask every club for an offer. Uses one move.">Offer</button>
                  <button type="button" className="ddw-btn is-mini is-leak" disabled={busy || !live || coffee <= 0} onClick={() => act("leak", { playerId: p.id })} title="Let a reporter know he is available. More clubs call in the next half hour. Uses one move.">Leak</button>
                </li>
              ))}
            </ul>
          </div>
          <div className="ddw-sub">
            <h3>Players you could get <small>Contract ends this summer first</small></h3>
            <ul className="ddw-block is-targets">
              {safeArray(dd.targets).slice(0, 5).map((p) => (
                <li key={p.id}>
                  <span className="ddw-tlogo"><TradeLogo team={p.team} size={28} /></span>
                  <span className="ddw-block__who"><b>{p.name}{p.rental ? <i className="ddw-rental">Last year of deal</i> : null}</b><em>{p.team?.abbr} · {p.pos} · {p.ovr} OVR{p.age ? ` · ${p.age}y` : ""} · ${Number(p.cap_m || 0).toFixed(1)}M</em></span>
                  <button type="button" className="ddw-btn is-mini is-call" disabled={busy || !live || coffee <= 0} onClick={() => act("call_target", { playerId: p.id, teamId: p.team?.id })} title="Ask their GM what he wants. Uses one move.">Call</button>
                </li>
              ))}
              {!safeArray(dd.targets).length ? <li className="ddw-none">No sellers are taking calls.</li> : null}
            </ul>
          </div>
        </section>
      </main>

      <footer className="ddw-ticker">
        <b>League trades</b>
        <div className="ddw-ticker__win">
          <div className="ddw-ticker__track">
            {[...tickerItems, ...tickerItems].map((f, i) => <span key={`${f.n}-${i}`} className={`is-${f.kind}`}>{f.time} · {f.text}</span>)}
          </div>
        </div>
      </footer>

      {toast ? <div className={`ddw-toast is-${toast.tone}`} role="status">{toast.text}</div> : null}

      {live && dd.clock === 540 && !safeArray(dd.your_trades).length && feed.length <= 3 ? (
        <button type="button" className="ddw-skip" disabled={busy} onClick={skip} title="Your staff takes the calls. Other clubs still trade.">Let my staff do it</button>
      ) : null}

      {!live ? (
        <div className="ddw-final" role="dialog" aria-label="Deadline Day report">
          <div className="ddw-final__card">
            <span className="ddw-final__kicker">{dd.status === "skipped" ? "Your staff did it" : "How your day went"}</span>
            <h2>{dd.summary?.headline || "Trades are closed"}</h2>
            {dd.summary ? <div className={`ddw-grade is-${String(dd.summary.grade || "C").charAt(0)}`}>{dd.summary.grade}</div> : null}
            <p>{dd.summary?.verdict || `${dd.league_trades} trades around the league. Your staff kept the phones quiet.`}</p>
            <div className="ddw-final__stats">
              <span><b>{safeArray(dd.your_trades).length}</b><em>Your trades</em></span>
              <span><b>{dd.league_trades}</b><em>League trades</em></span>
              <span><b>{dd.poker || 0}</b><em>Bluffs you caught</em></span>
              <span><b>{coffee}</b><em>Moves left</em></span>
            </div>
            {safeArray(dd.your_trades).length ? (
              <ul className="ddw-final__deals">
                {safeArray(dd.your_trades).map((t, i) => <li key={i}><time>{t.time}</time><span>From {t.team?.abbr}: <b>{t.gets || "futures"}</b> for {t.gives || "cap space"}</span></li>)}
              </ul>
            ) : null}
            <button type="button" className="ddw-btn is-go is-big" onClick={leave}>Back to the season</button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default function TradeHub() {
  const { setScreen, franchiseState, setFranchiseState, hydrateFranchiseHeavyState, setPendingSocialNav, hydrateFranchiseNarrative, pendingPromiseNav, setPendingPromiseNav, pendingTradeSeed, setPendingTradeSeed, setFranchiseEventForceOpen } = useGameUI();
  const [backRoomOpen, setBackRoomOpen] = useState(false);
  const [clauseDesk, setClauseDesk] = useState(null);

  useEffect(() => {
    hydrateFranchiseNarrative?.();
  }, [franchiseState?.narrative_revision, franchiseState?.session_id, hydrateFranchiseNarrative]);

  const iceholeByPlayerId = useMemo(
    () => buildIceholeBuzzMap(franchiseState),
    [franchiseState?.narrative_universe?.reddit_threads, franchiseState?.narrative_revision]
  );

  const openIceholeThread = useCallback(
    (thread) => {
      setPendingSocialNav({
        subTab: "icehole",
        subreddit: thread?.subreddit || "all",
        threadId: thread?.thread_id || null,
      });
      setScreen(SCREENS.STORYLINES);
    },
    [setPendingSocialNav, setScreen]
  );

  // Open on the desk prefetched after the last sim (GameUIContext); refresh behind it.
  const [tradeAssets, setTradeAssets] = useState(() => peekTradeAssets());
  const [tradeMarket, setTradeMarket] = useState(null);
  const [tradeHistory, setTradeHistory] = useState([]);
  const [assetsLoading, setAssetsLoading] = useState(() => !peekTradeAssets());
  const [assetsError, setAssetsError] = useState(false);

  const [partnerId, setPartnerId] = useState("");
  const [extraPartnerIds, setExtraPartnerIds] = useState([]);
  const [extraAssets, setExtraAssets] = useState({});
  const [addClubOpen, setAddClubOpen] = useState(false);
  const [leagueSearch, setLeagueSearch] = useState(false);
  const [assetsReloadTick, setAssetsReloadTick] = useState(0);
  const [hubView, setHubView] = useState("negotiate");
  const [deskPane, setDeskPane] = useState("left"); // narrow windows show one roster at a time
  const [leftAssets, setLeftAssets] = useState(emptySlots());
  const [rightAssets, setRightAssets] = useState(emptySlots());

  const [evaluation, setEvaluation] = useState(null);
  const [evaluating, setEvaluating] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitStatus, setSubmitStatus] = useState("idle");

  const [retMenu, setRetMenu] = useState(null);
  const [toast, setToast] = useState("");
  const [confirmDeal, setConfirmDeal] = useState(null);
  const [decisionToast, setDecisionToast] = useState(null);
  const [dropTarget, setDropTarget] = useState(null);

  const [selectedAsset, setSelectedAsset] = useState(null);
  const [selectedAssetSide, setSelectedAssetSide] = useState(null);
  const [selectedAssetTeamId, setSelectedAssetTeamId] = useState(null);
  const [detailAsset, setDetailAsset] = useState(null);
  const [activeDetailTab, setActiveDetailTab] = useState("Value");
  const [selectedTeamDetail, setSelectedTeamDetail] = useState(null);
  const [selectedTradeReview, setSelectedTradeReview] = useState(false);
  const [hasProposed, setHasProposed] = useState(false);
  const [exploredTradeIds, setExploredTradeIds] = useState([]);
  const [comparedAssets, setComparedAssets] = useState([]);
  const [teamPlayersMenu, setTeamPlayersMenu] = useState(null);

  const decisionToastTimer = useRef(null);

  const tradeRumorGroups = useMemo(
    () => buildTradeRumorGroups(franchiseState, exploredTradeIds),
    [franchiseState?.narrative_universe?.reddit_threads, franchiseState?.narrative_revision, exploredTradeIds]
  );

  const meta = useMemo(
    () => buildTeamsMeta(franchiseState, tradeAssets || franchiseState?.trade_assets, tradeMarket),
    [franchiseState, tradeAssets, tradeMarket],
  );

  const userTeam = useMemo(
    () => meta?.teams?.find((t) => String(t.id) === String(meta.userTeamId)) || null,
    [meta],
  );

  const partnerTeam = useMemo(
    () => meta?.teams?.find((t) => String(t.id) === String(partnerId)) || null,
    [meta, partnerId],
  );

  const extraTeams = useMemo(
    () => extraPartnerIds.map((id) => meta?.teams?.find((t) => String(t.id) === String(id))).filter(Boolean),
    [meta, extraPartnerIds],
  );
  const multiClub = extraPartnerIds.length > 0;
  const dealTeamIds = useMemo(() => {
    const ids = [meta?.userTeamId, partnerId, ...extraPartnerIds].map((x) => String(x || "")).filter(Boolean);
    return [...new Set(ids)].slice(0, MAX_TRADE_TEAMS);
  }, [meta?.userTeamId, partnerId, extraPartnerIds]);
  const teamsById = useMemo(() => {
    const map = {};
    safeArray(meta?.teams).forEach((t) => { map[String(t.id)] = t; });
    return map;
  }, [meta]);
  const destChoices = useCallback((fromTid) => dealTeamIds
    .filter((tid) => String(tid) !== String(fromTid))
    .map((tid) => teamsById[tid])
    .filter(Boolean), [dealTeamIds, teamsById]);

  const needsIndex = useMemo(() => buildNeedsIndex(meta), [meta]);

  const partnerOptions = useMemo(() => {
    if (!meta?.teams) return [];
    return meta.teams.filter((t) => String(t.id) !== String(meta.userTeamId));
  }, [meta]);

  useEffect(() => {
    return () => {
      if (decisionToastTimer.current) {
        clearTimeout(decisionToastTimer.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!franchiseState?.session_id && !franchiseState?.team?.id) {
      setAssetsLoading(false);
      return;
    }
    let cancelled = false;
    // Keep showing a cached desk while the fresh one loads; only a cold open shows the card.
    setAssetsLoading(!peekTradeAssets() || assetsReloadTick > 0);
    setAssetsError(false);
    // The desk can render from assets alone. Market temperature and the wire
    // fill in afterwards so a slow history query cannot hold the screen.
    getTradeAssets()
      .catch(() => getTradeAssets())
      .then((assets) => {
        if (cancelled) return;
        if (assets) setTradeAssets(assets);
        else {
          setAssetsError(true);
          if (franchiseState?.trade_assets) setTradeAssets(franchiseState.trade_assets);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAssetsError(true);
          if (franchiseState?.trade_assets) setTradeAssets(franchiseState.trade_assets);
        }
      })
      .finally(() => {
        if (!cancelled) setAssetsLoading(false);
      });
    getTradeMarket()
      .then((market) => {
        if (!cancelled && market) setTradeMarket(market);
      })
      .catch(() => null);
    getTradeHistory({ limit: 20 })
      .then((historyRes) => {
        if (!cancelled) setTradeHistory(safeArray(historyRes?.history));
      })
      .catch(() => null);
    return () => {
      cancelled = true;
    };
  }, [franchiseState?.session_id, franchiseState?.team?.id, assetsReloadTick]);

  useEffect(() => {
    if (!partnerOptions.length) {
      setPartnerId("");
      return;
    }
    setPartnerId((prev) => {
      if (prev && partnerOptions.some((t) => String(t.id) === String(prev))) return prev;
      return String(partnerOptions[0].id);
    });
  }, [partnerOptions.map((t) => t.id).join("|")]);

  useEffect(() => {
    setRightAssets(emptySlots());
    setExtraPartnerIds((prev) => prev.filter((id) => String(id) !== String(partnerId)));
    setExtraAssets((prev) => {
      const next = { ...prev };
      delete next[String(partnerId)];
      return next;
    });
    setEvaluation(null);
    setSubmitStatus("idle");
    setHasProposed(false);
    setSelectedTradeReview(false);
  }, [partnerId]);

  // Draft floor "open this pick in Trade Hub" and the finder both land a partner
  // package after the partner-change reset above clears the bar.
  const pendingRightRef = useRef(null);
  const [finderAuto, setFinderAuto] = useState(null);
  // Seeded from elsewhere (systems / line-fit finder): talks with his club, him on the table.
  useEffect(() => {
    const seed = pendingTradeSeed;
    if (!seed?.partnerId || !seed?.playerId || !meta) return;
    const tid = String(seed.partnerId);
    const item = [...safeArray(meta.players?.[tid]), ...safeArray(meta.affiliates?.[tid])].find((p) => String(p?.id) === String(seed.playerId));
    setPendingTradeSeed(null);
    if (!item) return;
    const prepared = prepareAssetForSide(item, "right", tid);
    if (!prepared) return;
    const slots = emptySlots();
    slots[0] = prepared;
    setHubView("negotiate");
    if (String(partnerId) === tid) {
      setRightAssets(slots);
    } else {
      pendingRightRef.current = { tid, slots };
      setPartnerId(tid);
    }
  }, [pendingTradeSeed, meta]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const seed = pendingTradeSeed;
    if (!seed?.partnerId || !seed?.pick) return;
    const pick = normalizePickFromBackend(seed.pick, seed.partnerId);
    if (!pick.id) return;
    const slots = emptySlots();
    slots[0] = pick;
    pendingRightRef.current = { tid: String(seed.partnerId), slots };
    setHubView(seed.finder ? "finder" : "negotiate");
    if (seed.finder?.assetId) {
      setFinderAuto({
        mode: seed.finder.mode || "buy",
        assetType: seed.finder.assetType || "pick",
        assetId: String(seed.finder.assetId),
        targetTeamId: String(seed.finder.targetTeamId || seed.partnerId),
        token: `${seed.finder.assetId}:${Date.now()}`,
      });
    }
    setPartnerId((prev) => {
      if (String(prev) === String(seed.partnerId)) {
        setRightAssets(slots);
        pendingRightRef.current = null;
      }
      return String(seed.partnerId);
    });
    setPendingTradeSeed(null);
  }, [pendingTradeSeed, setPendingTradeSeed]);
  useEffect(() => {
    // Only for the club these belong to: on opening, this ran once before the club had changed and lost them.
    if (pendingRightRef.current && pendingRightRef.current.tid === String(partnerId)) {
      setRightAssets(pendingRightRef.current.slots);
      pendingRightRef.current = null;
    }
  }, [partnerId]);

  const meetingRoutes = useMemo(() => {
    if (!multiClub) return null;
    const routes = [];
    const push = (assets, from, fallback) => {
      safeArray(assets).filter(Boolean).forEach((player) => {
        routes.push({ assets: [player], from, to: player.destTeamId || fallback });
      });
    };
    push(leftAssets, meta?.userTeamId, partnerId);
    push(rightAssets, partnerId, meta?.userTeamId);
    extraPartnerIds.forEach((tid) => push(extraAssets[String(tid)], tid, meta?.userTeamId));
    return routes;
  }, [multiClub, leftAssets, rightAssets, extraAssets, extraPartnerIds, meta?.userTeamId, partnerId]);
  const meeting = useTradeMeetings(leftAssets, rightAssets, meta?.userTeamId, partnerId,
    franchiseState?.current_date || franchiseState?.calendar_cursor, meetingRoutes);
  const { decisions } = meeting;
  const permissionSignature = JSON.stringify(meeting.moves.map(m => [m.key, !!m.decision?.accepted]));
  const packageSignature = useMemo(
    () => JSON.stringify({ left: leftAssets, right: rightAssets, extra: extraAssets, clubs: extraPartnerIds, permissionSignature }),
    [leftAssets, rightAssets, extraAssets, extraPartnerIds, permissionSignature],
  );

  useEffect(() => {
    setEvaluation(null);
    setEvaluating(false);
    setSubmitStatus("idle");
    setSelectedTradeReview(false);
    setHasProposed(false);
  }, [packageSignature]);

  // Live quote: what each asset is worth to the club that would RECEIVE it (the
  // pool prices everyone from your own club's view, so values used to "drop" on Propose).
  const [quote, setQuote] = useState(null);
  const quoteSeq = useRef(0);
  useEffect(() => {
    const uid = String(meta?.userTeamId || "");
    const extraFilled = extraPartnerIds.some((tid) => safeArray(extraAssets[String(tid)]).some(Boolean));
    const anyAssets = leftAssets.some(Boolean) || rightAssets.some(Boolean) || extraFilled;
    if (!uid || !partnerId || !anyAssets) {
      setQuote(null);
      return undefined;
    }
    const seq = ++quoteSeq.current;
    const timer = setTimeout(async () => {
      try {
        const sends = {
          [uid]: leftAssets.filter(Boolean).map((a) => ({ ...a, destTeamId: a.destTeamId || partnerId })),
          [String(partnerId)]: rightAssets.filter(Boolean).map((a) => ({ ...a, destTeamId: a.destTeamId || uid })),
        };
        extraPartnerIds.forEach((tid) => {
          sends[String(tid)] = safeArray(extraAssets[String(tid)]).filter(Boolean).map((a) => ({ ...a, destTeamId: a.destTeamId || uid }));
        });
        const res = await evaluateTradePackage({
          assets_by_team: multiClub
            ? buildRoutedAssetsByTeam(dealTeamIds, sends)
            : buildAssetsByTeam(uid, partnerId, leftAssets.filter(Boolean), rightAssets.filter(Boolean)),
          quote: true,
        });
        if (seq === quoteSeq.current) setQuote({ ...(res?.evaluation || res || {}), signature: packageSignature, partnerId });
      } catch {
        if (seq === quoteSeq.current) setQuote(null);
      }
    }, 280);
    return () => clearTimeout(timer);
  }, [packageSignature, partnerId, meta?.userTeamId]); // eslint-disable-line react-hooks/exhaustive-deps

  const liveQuote = quote && quote.signature === packageSignature && quote.partnerId === partnerId ? quote : null;
  const quotedAsset = useCallback(
    (asset, acquirerId) => {
      const consent = protectionOf(asset) && Object.values(decisions).find(d =>
        d.payload.player_id === String(asset.id) && d.payload.destination_team_id === String(acquirerId));
      if (consent) asset = { ...asset, clauseCleared: !!consent.accepted,
        ntcWaived: !!consent.accepted && consent.waived !== false,
        tradeable: !!consent.accepted, canTradeToPartner: !!consent.accepted,
        tradeBlockReason: consent.accepted ? "" : consent.reason, ntcWaiverReason: consent.reason };
      if (!asset || !liveQuote) return asset;
      const rows = safeArray(liveQuote.value_breakdown?.[String(acquirerId)]?.incoming);
      const aid = String(asset.id || asset.pick_id || asset.player_id || "");
      const row = rows.find((r) => String(r.asset_id || r.player_id || r.id || "") === aid);
      const tv = Number(row?.trade_value ?? row?.total);
      if (!row || !Number.isFinite(tv)) return asset;
      return {
        ...asset,
        tradeValue: Math.round(tv * 10) / 10,
        valueTier: row.value_tier || asset.valueTier,
        poolTradeValue: asset.tradeValue,
        quotedFor: String(acquirerId),
      };
    },
    [liveQuote, decisions],
  );
  const leftShown = useMemo(
    () => leftAssets.map((a) => (a ? quotedAsset(a, a.destTeamId || partnerId) : a)),
    [leftAssets, quotedAsset, partnerId],
  );
  const rightShown = useMemo(
    () => rightAssets.map((a) => (a ? quotedAsset(a, a.destTeamId || meta?.userTeamId) : a)),
    [rightAssets, quotedAsset, meta?.userTeamId],
  );
  const extraShown = useMemo(() => {
    const out = {};
    extraPartnerIds.forEach((tid) => {
      out[String(tid)] = safeArray(extraAssets[String(tid)]).map((a) => (
        a ? quotedAsset(a, a.destTeamId || meta?.userTeamId) : a
      ));
    });
    return out;
  }, [extraPartnerIds, extraAssets, quotedAsset, meta?.userTeamId]);
  const userOutgoing = useMemo(() => leftShown.filter(Boolean), [leftShown]);
  const partnerOutgoing = useMemo(() => rightShown.filter(Boolean), [rightShown]);
  const routedPackage = useMemo(() => {
    if (!multiClub || !meta?.userTeamId || !partnerId) return null;
    const uid = String(meta.userTeamId);
    const sends = {
      [uid]: userOutgoing.map((a) => ({ ...a, destTeamId: a.destTeamId || partnerId })),
      [String(partnerId)]: partnerOutgoing.map((a) => ({ ...a, destTeamId: a.destTeamId || uid })),
    };
    extraPartnerIds.forEach((tid) => {
      sends[String(tid)] = clubSends(extraShown, tid).map((a) => ({ ...a, destTeamId: a.destTeamId || uid }));
    });
    return buildRoutedAssetsByTeam(dealTeamIds, sends);
  }, [multiClub, meta?.userTeamId, partnerId, userOutgoing, partnerOutgoing, extraShown, extraPartnerIds, dealTeamIds]);
  const userIncoming = useMemo(() => {
    if (!multiClub) return partnerOutgoing;
    return clubReceives(routedPackage, meta?.userTeamId);
  }, [multiClub, partnerOutgoing, routedPackage, meta?.userTeamId]);
  const bothSidesHaveAssets = (() => {
    if (!multiClub) return userOutgoing.length > 0 && partnerOutgoing.length > 0;
    if (!routedPackage) return false;
    return dealTeamIds.every((tid) => clubSends(
      { [String(meta?.userTeamId)]: userOutgoing, [String(partnerId)]: partnerOutgoing, ...Object.fromEntries(extraPartnerIds.map((id) => [String(id), clubSends(extraShown, id)])) },
      tid,
    ).length > 0 && clubReceives(routedPackage, tid).length > 0);
  })();

  const fanMeter = useMemo(
    () =>
      resolveFanReaction({
        userTeam,
        userOutgoing,
        evaluation: hasProposed ? evaluation : null,
        franchiseState,
        hasProposed,
        partnerTeam,
      }),
    [userTeam, partnerTeam, userOutgoing, evaluation, franchiseState, hasProposed],
  );

  const assetsPayload = useMemo(() => {
    if (!meta?.userTeamId || !partnerId || !bothSidesHaveAssets) return null;
    if (multiClub) return routedPackage;
    return buildAssetsByTeam(meta.userTeamId, partnerId, userOutgoing, partnerOutgoing);
  }, [meta?.userTeamId, partnerId, userOutgoing, partnerOutgoing, bothSidesHaveAssets, multiClub, routedPackage]);

  const slotsForSide = useCallback((side) => {
    if (side === "left") return leftAssets;
    if (side === "right") return rightAssets;
    if (String(side).startsWith("x:")) return padSlots(extraAssets[String(side).slice(2)]);
    return emptySlots();
  }, [leftAssets, rightAssets, extraAssets]);

  const writeSide = useCallback((side, updater) => {
    if (side === "left") setLeftAssets(updater);
    else if (side === "right") setRightAssets(updater);
    else if (String(side).startsWith("x:")) {
      const tid = String(side).slice(2);
      setExtraAssets((prev) => ({ ...prev, [tid]: updater(padSlots(prev[tid])) }));
    }
  }, []);

  const defaultDestForSide = useCallback((side) => {
    if (side === "left") return partnerId;
    return meta?.userTeamId;
  }, [partnerId, meta?.userTeamId]);

  const addToSide = useCallback(
    (side, slotIndex, asset) => {
      const current = slotsForSide(side);
      const filled = current.filter(Boolean).length;
      if (filled >= SLOTS && !current[slotIndex]) {
        setToast("PACKAGE FULL");
        setTimeout(() => setToast(""), 1800);
        return;
      }
      const dup = current.some(
        (a) => a && a.type === asset.type && String(a.id) === String(asset.id),
      );
      if (dup) return;
      const stamped = asset && !asset.destTeamId ? { ...asset, destTeamId: defaultDestForSide(side) } : asset;
      writeSide(side, (prev) => {
        const next = [...prev];
        next[slotIndex] = stamped;
        return next;
      });
    },
    [slotsForSide, writeSide, defaultDestForSide],
  );

  const removeFromSide = useCallback((side, slotIndex) => {
    writeSide(side, (prev) => {
      const next = [...prev];
      next[slotIndex] = null;
      return next;
    });
  }, [writeSide]);

  const setRetained = useCallback((side, slotIndex, pct) => {
    writeSide(side, (prev) => {
      const next = [...prev];
      const a = next[slotIndex];
      if (!a || a.type !== "player") return prev;
      next[slotIndex] = { ...a, retained_pct: pct };
      return next;
    });
    setRetMenu(null);
  }, [writeSide]);

  const setAssetDest = useCallback((side, slotIndex, destTeamId) => {
    writeSide(side, (prev) => {
      const next = [...prev];
      const a = next[slotIndex];
      if (!a) return prev;
      next[slotIndex] = { ...a, destTeamId: String(destTeamId) };
      return next;
    });
  }, [writeSide]);

  const leftUsedIds = useMemo(
    () => new Set(leftAssets.filter(Boolean).map((a) => `${a.type}-${a.id}`)),
    [leftAssets],
  );
  const rightUsedIds = useMemo(
    () => new Set(rightAssets.filter(Boolean).map((a) => `${a.type}-${a.id}`)),
    [rightAssets],
  );

  const prepareAssetForSide = useCallback((item, side, teamId) => {
    if (item.type === "prospect" && item.tradeable === false) return null;
    if (item.type === "pick") {
      return { ...item, type: "pick", teamId };
    }
    if (item.tradeable === false && !protectionOf(item)) return null;
    return {
      ...item,
      type: "player",
      teamId,
      retained_pct: item.retained_pct || 0,
      ntcWaived: Boolean(item.ntcWaived),
    };
  }, []);

  const findOpenSlot = useCallback((side) => {
    const current = slotsForSide(side);
    const idx = current.findIndex((a) => !a);
    return idx >= 0 ? idx : null;
  }, [slotsForSide]);

  const handleDragStart = useCallback((event, item, source, side, slotIndex, teamId) => {
    event.dataTransfer.setData(
      DRAG_MIME,
      JSON.stringify({ item, source, side, slotIndex, teamId }),
    );
    event.dataTransfer.effectAllowed = "move";
  }, []);

  const handleDropOnSlot = useCallback(
    (event, side, slotIndex, teamId) => {
      event.preventDefault();
      setDropTarget(null);
      const payload = parseDragPayload(event);
      if (!payload?.item) return;

      const { item, source, side: fromSide, slotIndex: fromSlot } = payload;
      const prepared = prepareAssetForSide(item, side, teamId);
      if (!prepared) {
        const kind = clauseProtectionKind(item.protection || item.clauseLabel);
        const needsWaive = kind === "NTC" && !item.ntcWaived;
        const mntcBlocked = kind === "M-NTC" && item.canTradeToPartner === false;
        setToast(
          needsWaive
            ? "Ask the player to waive their NTC first"
            : mntcBlocked
              ? "That club is not on his modified no-trade list"
              : item.tradeBlockReason || "Asset is not tradeable",
        );
        setTimeout(() => setToast(""), 2000);
        return;
      }

      if (source === "slot" && fromSide === side && fromSlot === slotIndex) return;

      if (source === "slot" && fromSide === side) {
        writeSide(side, (prev) => {
          const next = [...prev];
          const moving = next[fromSlot];
          next[fromSlot] = next[slotIndex];
          next[slotIndex] = moving;
          return next;
        });
        return;
      }

      if (source === "slot" && fromSide !== side) {
        setToast("Move asset within its team package");
        setTimeout(() => setToast(""), 1800);
        return;
      }

      addToSide(side, slotIndex, prepared);
    },
    [addToSide, prepareAssetForSide, writeSide],
  );

  const handleQuickAdd = useCallback(
    (side, teamId, item) => {
      const slotIndex = findOpenSlot(side);
      if (slotIndex == null) {
        setToast("PACKAGE FULL");
        setTimeout(() => setToast(""), 1800);
        return;
      }
      const prepared = prepareAssetForSide(item, side, teamId);
      if (!prepared) return;
      addToSide(side, slotIndex, prepared);
      setSelectedAsset(null);
      setToast("ADDED TO PACKAGE");
      setTimeout(() => setToast(""), 1400);
    },
    [addToSide, findOpenSlot, prepareAssetForSide],
  );

  useEffect(() => {
    const id = pendingTradeSeed?.waiverPlayerId;
    if (!id || !meta?.userTeamId || assetsLoading) return;
    const tid = String(meta.userTeamId);
    const item = [...safeArray(meta.players?.[tid]), ...safeArray(meta.affiliates?.[tid])]
      .find(p => String(p.id) === id);
    setPendingTradeSeed(null);
    setHubView("negotiate");
    if (item) handleQuickAdd("left", tid, item);
    else {
      setToast("Player unavailable for trade");
      setTimeout(() => setToast(""), 2000);
    }
  }, [pendingTradeSeed, meta, assetsLoading, handleQuickAdd, setPendingTradeSeed]);

  const handleAssetClick = useCallback((item, side, teamId) => {
    setSelectedAsset(item);
    setSelectedAssetSide(side);
    setSelectedAssetTeamId(teamId);
  }, []);

  const handleResetPackage = useCallback(() => {
    setLeftAssets(emptySlots());
    setRightAssets(emptySlots());
    setExtraAssets((prev) => {
      const next = {};
      Object.keys(prev).forEach((tid) => { next[tid] = emptySlots(); });
      return next;
    });
    setEvaluation(null);
    setSubmitStatus("idle");
    setHasProposed(false);
    setSelectedTradeReview(false);
    setSelectedAsset(null);
    setDetailAsset(null);
  }, []);

  const packageLoc = useMemo(() => {
    const found = findAssetInPackage(selectedAsset, leftAssets, rightAssets);
    if (found || !selectedAsset) return found;
    const key = `${selectedAsset.type}-${selectedAsset.id}`;
    for (const tid of extraPartnerIds) {
      const rows = padSlots(extraAssets[String(tid)]);
      for (let i = 0; i < rows.length; i++) {
        const a = rows[i];
        if (a && `${a.type}-${a.id}` === key) return { side: `x:${tid}`, slotIndex: i };
      }
    }
    return null;
  }, [selectedAsset, leftAssets, rightAssets, extraPartnerIds, extraAssets]);

  const selectedMove = meeting.moves.find(m => m.payload.player_id === String(selectedAsset?.id)
    && m.payload.source_team_id === String(selectedAssetTeamId));
  const isUserAssetSide = selectedAssetSide === "left";

  const partnerProtection = useMemo(
    () => partnerProtectionLists(meta, partnerId),
    [meta, partnerId],
  );


  const protectedConflict = useMemo(
    () => partnerHardProtectedConflict(partnerOutgoing.filter(a => !a.clauseCleared), partnerProtection.hardNames),
    [partnerOutgoing, partnerProtection.hardNames],
  );

  const softProtectedConflict = useMemo(
    () => partnerSoftProtectedConflict(partnerOutgoing, partnerProtection.softNames),
    [partnerOutgoing, partnerProtection.softNames],
  );

  const protectedWarningForAsset = useCallback((asset) => {
    if (!asset || asset.type !== "player") return "";
    const name = String(asset.name).toLowerCase();
    if (protectedConflict.some((n) => String(n).toLowerCase() === name)) {
      return "Protected — cannot acquire";
    }
    if (softProtectedConflict.some((n) => String(n).toLowerCase() === name)) {
      return "Core piece — partner may reject";
    }
    return "";
  }, [protectedConflict, softProtectedConflict]);

  const removeIncomingByName = useCallback((name) => {
    const target = String(name).toLowerCase();
    setRightAssets((prev) => prev.map((a) => (
      a?.type === "player" && String(a.name).toLowerCase() === target ? null : a
    )));
  }, []);

  const removeOutgoingByName = useCallback((name) => {
    const target = String(name).toLowerCase();
    setLeftAssets((prev) => prev.map((a) => (
      a?.type === "player" && String(a.name).toLowerCase() === target ? null : a
    )));
  }, []);

  const partnerAfterCap = projectedTeamCapSpace(partnerTeam, partnerOutgoing, multiClub ? clubReceives(routedPackage, partnerId) : userOutgoing);
  const userAfterCap = projectedTeamCapSpace(userTeam, userOutgoing, multiClub ? userIncoming : partnerOutgoing);
  const partnerSlotsAfter = (() => {
    const used = Number(partnerTeam?.contractSlots?.used);
    const limit = Number(partnerTeam?.contractSlots?.limit ?? 50);
    if (!Number.isFinite(used)) return null;
    const out = partnerOutgoing.filter((a) => a && (a.type === "player" || a.type === "prospect")).length;
    const inn = userOutgoing.filter((a) => a && (a.type === "player" || a.type === "prospect")).length;
    return { used: used - out + inn, limit };
  })();
  const userSlotsAfter = (() => {
    const used = Number(userTeam?.contractSlots?.used);
    const limit = Number(userTeam?.contractSlots?.limit ?? 50);
    if (!Number.isFinite(used)) return null;
    const out = userOutgoing.filter((a) => a && (a.type === "player" || a.type === "prospect")).length;
    const inn = partnerOutgoing.filter((a) => a && (a.type === "player" || a.type === "prospect")).length;
    return { used: used - out + inn, limit };
  })();

  const meetingNeeded = meeting.pending.length > 0 && (bothSidesHaveAssets || (multiClub && (userOutgoing.length + partnerOutgoing.length + extraPartnerIds.reduce((n, tid) => n + clubSends(extraAssets, tid).length, 0)) > 0));
  const hardIllegalReason = (() => {
    if (meetingNeeded) return "Meet with the protected player before proposing.";
    const pickOnly =
      safeArray(userOutgoing).every((a) => a?.type === "pick") &&
      safeArray(partnerOutgoing).every((a) => a?.type === "pick") &&
      safeArray(userOutgoing).length > 0 &&
      safeArray(partnerOutgoing).length > 0;
    if (protectedConflict.length > 0) {
      return `${partnerTeam?.abbr || "Partner"} will not trade ${playerLastName(protectedConflict[0])}. Fix: remove him from your ask.`;
    }
    if (!pickOnly && Number.isFinite(partnerAfterCap) && partnerAfterCap < -0.05) {
      return `${partnerTeam?.abbr || "Partner"} would be ${formatMoneyShort(Math.abs(partnerAfterCap))} over the salary cap. Fix: take salary back from them, retain salary on a player you send, or swap in a cheaper contract.`;
    }
    if (!pickOnly && Number.isFinite(userAfterCap) && userAfterCap < -0.05) {
      return `Would put you ${formatMoneyShort(Math.abs(userAfterCap))} over the salary cap. Fix: send back at least ${formatMoneyShort(Math.abs(userAfterCap))} in cap hit, ask them to retain salary, or remove an incoming contract.`;
    }
    // The NHL 23-man limit is not a trade blocker: overflow is assigned to the AHL as
    // part of the deal. The organizational limit that matters is 50 contracts (below).
    if (!pickOnly && partnerSlotsAfter && partnerSlotsAfter.used > partnerSlotsAfter.limit) {
      return `${partnerTeam?.abbr || "Partner"} would exceed the 50-contract limit (${partnerSlotsAfter.used}/50). Fix: ask for one more of their contracts back or send a pick instead of a player.`;
    }
    if (!pickOnly && userSlotsAfter && userSlotsAfter.used > userSlotsAfter.limit) {
      return `Would exceed your 50-contract limit (${userSlotsAfter.used}/50). Fix: add one of your NHL contracts to the deal or remove an incoming contract.`;
    }
    if (evaluation?.can_execute === false && hasProposed) {
      const detail = evaluation?.trade_review?.block_detail || evaluation?.block_detail;
      const detailCode = String(detail?.code || detail?.primaryKey || "").toUpperCase();
      const detailMsg = String(detail?.message || "");
      // Never hard-lock Propose on a stale ACCEPTED / "works" summary from a prior eval.
      const looksAccepted =
        detailCode === "ACCEPTED" ||
        /\bworks\.?$/i.test(detailMsg) ||
        /deal can execute/i.test(detailMsg);
      if (detailMsg && !looksAccepted && ["CAP", "CLAUSE", "ROSTER", "PICK", "RULES", "PROTECTED"].includes(detailCode)) {
        return detailMsg;
      }
      const first = safeArray(evaluation?.rejection_reasons)[0];
      if (first && !/\bworks\.?$/i.test(String(first))) return String(first);
    }
    return "";
  })();

  const proposeDisabled =
    !bothSidesHaveAssets ||
    !partnerId ||
    !assetsPayload ||
    submitting ||
    Boolean(hardIllegalReason);

  const proposeSoftBlocked =
    !proposeDisabled &&
    softProtectedConflict.length > 0;

  const proposeHoverReason =
    hardIllegalReason ||
    (!partnerId
      ? "No trade partner selected. Fix: pick a club from the partner menu."
      : submitting
        ? "Waiting for their GM's answer…"
        : !bothSidesHaveAssets
      ? multiClub
        ? "Every club in a multi-club deal has to send and receive something. Fix: route an asset to any club that is sitting out."
        : userOutgoing.length === 0 && partnerOutgoing.length === 0
        ? "Nothing on the table. Fix: add at least one asset you send and one you receive."
        : userOutgoing.length === 0
          ? "You aren't sending anything. Fix: use + Add Asset under Assets You Send."
          : "You aren't asking for anything. Fix: use + Add Asset under Assets You Receive."
      : !assetsPayload
        ? "Package could not be built. Fix: remove and re-add the last asset."
      : softProtectedConflict.length
        ? `${playerLastName(softProtectedConflict[0])} is core — partner may reject.`
        : "");

  const deskBlockDetail = useMemo(
    () =>
      resolveDeskBlockDetail({
        evaluation,
        hasProposed,
        bothSidesHaveAssets,
        protectedConflict,
        softProtectedConflict,
        partnerTeam,
        userTeam,
        userOutgoing,
        partnerOutgoing,
      }),
    [
      evaluation,
      hasProposed,
      bothSidesHaveAssets,
      protectedConflict,
      softProtectedConflict,
      partnerTeam,
      userTeam,
      userOutgoing,
      partnerOutgoing,
    ],
  );

  // The one line in the bottom bar: what to do next, or what is stopping the deal.
  const dealStep = (() => {
    const theirs = partnerTeam?.abbr || "their";
    if (meetingNeeded) return { label: "Next step", text: `Ask ${meeting.pending[0].player.name} about his trade clause` };
    if (submitting) return { label: "Waiting", text: `${theirs} GM is thinking it over` };
    if (!multiClub && !userOutgoing.length && !partnerOutgoing.length) return { label: "Next step", text: "Click a player on each side" };
    if (hardIllegalReason) {
      const [why, fix] = String(hardIllegalReason).split(/\s*Fix:\s*/);
      return { label: "Can't propose yet", text: why, fix: fix ? `Fix: ${fix}` : "", bad: true };
    }
    if (multiClub && !bothSidesHaveAssets) return { label: "Next step", text: "Every club has to send and receive something" };
    if (!userOutgoing.length && !partnerOutgoing.length) return { label: "Next step", text: "Click a player on each side" };
    if (!userOutgoing.length) return { label: "Next step", text: "Click one of your players to send" };
    if (!partnerOutgoing.length) return { label: "Next step", text: `Click a player on the ${theirs} roster` };
    if (!assetsPayload) return { label: "Can't propose yet", text: "Remove the last asset and add it again", bad: true };
    if (hasProposed && evaluation) {
      return evaluation.accepted && evaluation.can_execute
        ? { label: "Answer", text: "They said yes" }
        : { label: "Answer", text: "They said no. Change the deal and try again", bad: true };
    }
    if (softProtectedConflict.length) return { label: "Risky ask", text: `${playerLastName(softProtectedConflict[0])} is a core player, so they may say no` };
    return { label: "Next step", text: multiClub ? "Propose it to the other GMs" : `Propose it to the ${theirs} GM` };
  })();

  const proposeLabel = submitting ? "PROPOSING…" : "PROPOSE TRADE";

  const shortReason =
    deskBlockDetail?.message ||
    (hasProposed
      ? shortProposeReason(evaluation, bothSidesHaveAssets, evaluating, protectedConflict)
      : "");
  const unblockHint = deskBlockDetail?.unblock_hint || "";
  const proposeOutcomeBadge = hasProposed && evaluation
    ? tradeOutcomeLabel(evaluation, bothSidesHaveAssets)
    : deskBlockDetail?.badge || "";
  const proposeOutcomeTone = hasProposed && evaluation
    ? tradeOutcomeTone(evaluation, bothSidesHaveAssets)
    : deskBlockDetail?.tone || "neutral";

  const showDecisionToast = useCallback((payload) => {
    if (decisionToastTimer.current) {
      clearTimeout(decisionToastTimer.current);
    }

    setDecisionToast(payload);

    const holdMs = payload?.modal || payload?.type === "accepted" ? 7000 : 4000;
    decisionToastTimer.current = setTimeout(() => {
      setDecisionToast(null);
    }, holdMs);
  }, []);

  const dismissDecisionToast = useCallback(() => {
    if (decisionToastTimer.current) {
      clearTimeout(decisionToastTimer.current);
      decisionToastTimer.current = null;
    }
    setDecisionToast(null);
  }, []);

  const assetToastLabel = (asset) => {
    if (!asset) return "";
    if (asset.type === "pick") return pickTitle(asset);
    return playerLastName(asset.name) || asset.name || "Player";
  };

  const handlePropose = useCallback(async () => {
    if (!assetsPayload || !bothSidesHaveAssets || !partnerId || submitting || hardIllegalReason) return;
    setHasProposed(true);
    setSubmitting(true);
    setSubmitStatus("idle");
    setEvaluating(true);

    let ev = null;
    try {
      const evalRes = await evaluateTradePackage({ assets_by_team: assetsPayload, proposal: true });
      ev = evalRes?.evaluation || evalRes;
      setEvaluation(ev);
      if (ev?.trade_id) {
        setExploredTradeIds((prev) => (prev.includes(ev.trade_id) ? prev : [...prev, ev.trade_id]));
      }
      setEvaluating(false);

      const reactionScore = resolveFanReaction({
        userTeam,
        userOutgoing,
        evaluation: ev,
        franchiseState,
        hasProposed: true,
        partnerTeam,
      });

      if (!ev?.accepted || !ev?.can_execute) {
        const rejectedToast = buildTradeDecisionToast({
          accepted: false,
          evaluation: ev,
          userOutgoing,
          fanReaction: reactionScore,
          partnerAbbr: partnerTeam?.abbr,
        });
        showDecisionToast(rejectedToast);
        setSubmitStatus("rejected");
        hydrateFranchiseNarrative?.({ force: true });
        return;
      }

      try {
        const sentLine = userOutgoing.map(assetToastLabel).filter(Boolean).join(" · ");
        const gotLine = (multiClub ? userIncoming : partnerOutgoing).map(assetToastLabel).filter(Boolean).join(" · ");
        const clubNames = [partnerTeam, ...extraTeams].map((t) => t?.name || t?.abbr).filter(Boolean).join(" · ");

        // U23: they said yes — confirm before the deal is final.
        const confirmed = await new Promise((resolve) => {
          setConfirmDeal({ sentLine, gotLine, partnerName: clubNames || partnerTeam?.name || partnerTeam?.abbr || "Partner", resolve });
        });
        setConfirmDeal(null);
        if (!confirmed) {
          setSubmitStatus("idle");
          setToast("DEAL ON THE TABLE — NOT SIGNED");
          setTimeout(() => setToast(""), 1800);
          return;
        }

        const res = await submitTradePackage({ assets_by_team: assetsPayload });
        const record = res?.trade_result?.history_record || res?.trade_result?.execution?.history_record;
        if (res?.state) {
          setFranchiseState((prev) => {
            const next = prev ? { ...prev, ...res.state } : res.state;
            return next?.roster_browser
              ? { ...next, roster_browser: applyTradeToRosterBrowser(next.roster_browser, record?.moved_players) }
              : next;
          });
        }
        // Rosters, lines and the call-up desk all read this list; without a refetch they kept
        // showing (and counting) the players who just left.
        hydrateFranchiseHeavyState?.({
          includeRosterBrowser: true,
          includeDraftClassRankings: false,
          includeDraftClassHud: false,
          forceRosterBrowser: true,
        });

        const execFan = res?.trade_result?.fan_reaction || ev?.fan_reaction;
        const acceptedFan = execFan
          ? {
              score: Number(execFan.fan_reaction_score),
              heat: Number(execFan.fan_heat),
              heatLabel: execFan.fan_heat_label,
              category: execFan.fan_category,
              summary: execFan.fan_summary,
              effects: execFan.fan_effects,
              factors: safeArray(execFan.fan_factors).slice(0, 3),
            }
          : reactionScore;

        const acceptedToast = {
          ...buildTradeDecisionToast({
            accepted: true,
            evaluation: { ...ev, fan_reaction: execFan || ev?.fan_reaction },
            userOutgoing,
            fanReaction: acceptedFan,
            partnerAbbr: partnerTeam?.abbr,
          }),
          sentLine,
          gotLine,
          partnerAbbr: partnerTeam?.abbr || "Partner",
          modal: true,
        };

        showDecisionToast(acceptedToast);
        bigMoment("trade", (record?.moved_players || []).filter((m) => String(m.acquiring_team_id) === String(franchiseState?.user_team_id ?? franchiseState?.team?.id)).map((m) => m.asset_id));
        const rosterWarn = res?.trade_result?.roster_warning;
        if (rosterWarn?.message) {
          setTimeout(() => {
            setToast(String(rosterWarn.message).toUpperCase());
            setTimeout(() => setToast(""), 4200);
          }, 2200);
        }

        setSubmitStatus("accepted");
        setLeftAssets(emptySlots());
        setRightAssets(emptySlots());
        setExtraAssets((prev) => {
          const next = {};
          Object.keys(prev).forEach((tid) => { next[tid] = emptySlots(); });
          return next;
        });
        setEvaluation(null);
        setHasProposed(false);
        setSelectedTradeReview(false);
        Promise.all([getTradeAssets(), getTradeMarket(), getTradeHistory({ limit: 20 })])
          .then(([a, m, h]) => {
            if (a) setTradeAssets(a);
            if (m) setTradeMarket(m);
            if (h?.history) setTradeHistory(safeArray(h.history));
          })
          .catch(() => {});
      } catch (e) {
        const msg = e?.response?.data?.detail || e?.message || "Trade rejected";
        const cleanMsg = typeof msg === "string" ? msg : "Trade rejected";
        const classified = classifyTradeSubmitError(cleanMsg);

        console.warn("Trade submit failed:", cleanMsg);

        const rejectedEvaluation = {
          accepted: false,
          can_execute: false,
          rejection_reasons: [classified.label],
          technical_detail: cleanMsg,
          // Do not spread prior ACCEPTED trade_review — that left "… works." while locking Propose.
          trade_review: {
            block_detail: { code: "REJECTED", message: classified.label },
          },
        };

        const rejectedToast = buildTradeDecisionToast({
          accepted: false,
          evaluation: rejectedEvaluation,
          userOutgoing,
          fanReaction: reactionScore,
          errorMessage: cleanMsg,
          partnerAbbr: partnerTeam?.abbr,
        });

        showDecisionToast(rejectedToast);

        setSubmitStatus("rejected");
        setEvaluation(rejectedEvaluation);
      }
    } catch (e) {
      const msg = e?.response?.data?.detail || e?.message || "Evaluation failed";
      const cleanMsg = typeof msg === "string" ? msg : "Evaluation failed";
      const classified = classifyTradeSubmitError(cleanMsg);

      console.warn("Trade evaluation failed:", cleanMsg);

      const rejectedEvaluation = {
        accepted: false,
        can_execute: false,
        rejection_reasons: [classified.label],
        technical_detail: cleanMsg,
      };

      const rejectedToast = buildTradeDecisionToast({
        accepted: false,
        evaluation: rejectedEvaluation,
        userOutgoing,
        fanReaction: fanMeter,
        errorMessage: cleanMsg,
        partnerAbbr: partnerTeam?.abbr,
      });

      showDecisionToast(rejectedToast);
      setSubmitStatus("rejected");
      setEvaluation(rejectedEvaluation);
    } finally {
      setSubmitting(false);
      setEvaluating(false);
    }
  }, [
    assetsPayload,
    bothSidesHaveAssets,
    partnerId,
    submitting,
    hardIllegalReason,
    setFranchiseState,
    hydrateFranchiseHeavyState,
    userOutgoing,
    partnerOutgoing,
    userIncoming,
    multiClub,
    extraTeams,
    fanMeter,
    userTeam,
    franchiseState,
    partnerTeam,
    showDecisionToast,
    hydrateFranchiseNarrative,
  ]);

  // A trade call opened from its popup lands straight on the desk. Declared above the
  // early returns so hook order never changes; the loader is read through a ref.
  const loadOfferRef = useRef(null);
  useEffect(() => {
    const offer = pendingTradeSeed?.inboundOffer;
    if (!offer || !meta || !loadOfferRef.current) return;
    setPendingTradeSeed(null);
    loadOfferRef.current(offer);
  }, [pendingTradeSeed, meta, setPendingTradeSeed]);

  if ((assetsLoading && !tradeAssets) || (!tradeAssets && assetsError)) {
    return (
      <div className="kd-root trade-hub-root">
        <div className="kd-shell kd-loading">
          <div className="kd-loading-card">
            <div className="kd-plate" aria-hidden="true"><span>TRADE</span><b>DESK</b></div>
            {assetsLoading ? (
              <>
                <p>Calling 31 general managers…</p>
                <i className="kd-loading-bar"><s /></i>
              </>
            ) : (
              <>
                <p>The league office didn't pick up. Trade data failed to load.</p>
                <button type="button" className="kd-go" onClick={() => setAssetsReloadTick((n) => n + 1)}>Retry</button>
              </>
            )}
            <button type="button" className="kd-back" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
          </div>
        </div>
      </div>
    );
  }

  if (!meta || !userTeam) {
    return (
      <div className="nhlcal-root trade-hub-root">
        <div className="trade-hub-shell">
          <div className="trade-hub-loading trade-hub-empty-card">
            TRADE ASSETS UNAVAILABLE
            <span>Start or refresh franchise state.</span>
            <button type="button" className="trade-hub-back-btn" onClick={() => setScreen(SCREENS.HUB)}>
              RETURN TO HUB
            </button>
          </div>
        </div>
        {null}
      </div>
    );
  }

  const openTalks = (teamId) => {
    setPartnerId(String(teamId));
    setHubView("negotiate");
  };

  // One step from anywhere: talks with his club, and him already on the table.
  const jumpToPlayer = (teamId, item) => {
    const tid = String(teamId);
    const prepared = prepareAssetForSide(item, "right", tid);
    if (!prepared) return;
    setHubView("negotiate");
    if (String(partnerId) === tid) {
      handleQuickAdd("right", tid, item);
      return;
    }
    const slots = emptySlots();
    slots[0] = prepared;
    pendingRightRef.current = { tid: String(tid), slots };
    setPartnerId(tid);
  };

  // U19: a concrete counter ("Add your 2027 2nd-round pick") drops that asset into your side.
  const addUserAssetFromCounter = (a) => {
    if (!a || !meta) return;
    const userTid = String(meta.userTeamId);
    const { players, picks } = orgAssetsFor(meta, userTid);
    const pool = a.type === "pick" ? picks : players;
    const item = pool.find((x) => String(x.id || x.pick_id) === String(a.id));
    if (!item) return;
    const prepared = prepareAssetForSide(item, "left", userTid) || { ...item, type: a.type, teamId: userTid };
    setLeftAssets((prev) => {
      const list = [...safeArray(prev)];
      const at = list.findIndex((x) => !x);
      if (at >= 0) list[at] = prepared;
      else if (list.length < SLOTS) list.push(prepared);
      return list;
    });
    setEvaluation(null);
    setHasProposed(false);
    setToast("COUNTER ADDED — PROPOSE AGAIN");
    setTimeout(() => setToast(""), 1800);
  };

  const loadFinderOffer = (offer) => {
    const targetTid = String(offer.partner_team_id);
    const userTid = String(meta.userTeamId);
    const toSlots = (list) => [...list, ...emptySlots(SLOTS)].slice(0, SLOTS);
    const resolve = (list, tid, side) =>
      safeArray(list)
        .map((a) => {
          const { players, picks } = orgAssetsFor(meta, tid);
          const pool = a.type === "pick" ? picks : players;
          const item = pool.find((x) => String(x.id || x.pick_id) === String(a.id));
          if (!item) return null;
          const prepared = prepareAssetForSide(item, side, tid) || { ...item, type: a.type, teamId: tid };
          const ret = Number(a.retained || 0);
          return ret > 0 ? { ...prepared, retained_pct: ret } : prepared;
        })
        .filter(Boolean);
    const left = resolve(offer.user_gives, userTid, "left");
    const right = resolve(offer.user_gets, targetTid, "right");
    setLeftAssets(toSlots(left));
    setEvaluation(null);
    setHasProposed(false);
    setSubmitStatus("idle");
    if (String(partnerId) === targetTid) {
      setRightAssets(toSlots(right));
    } else {
      pendingRightRef.current = { tid: String(targetTid), slots: toSlots(right) };
      setPartnerId(targetTid);
    }
    setHubView("negotiate");
    setToast("OFFER LOADED — PROPOSE TO SEND");
    setTimeout(() => setToast(""), 1800);
  };

  loadOfferRef.current = loadFinderOffer;

  const leftPadded = padSlots(leftShown);
  const deskValues = hasProposed && evaluation
    ? packageValuesFromEvaluation(evaluation, userOutgoing, multiClub ? userIncoming : partnerOutgoing)
    : liveQuote
      ? packageValuesFromEvaluation(liveQuote, userOutgoing, multiClub ? userIncoming : partnerOutgoing)
      : {
        userGive: Math.round(packageDisplayValue(userOutgoing) * 10) / 10,
        partnerGive: Math.round(packageDisplayValue(multiClub ? userIncoming : partnerOutgoing) * 10) / 10,
      };
  const deskFocusAsset =
    selectedAsset || partnerOutgoing[partnerOutgoing.length - 1] || userOutgoing[userOutgoing.length - 1] || null;
  const deskFocusTeamId = selectedAsset
    ? selectedAssetTeamId
    : deskFocusAsset?.teamId || (partnerOutgoing.length ? partnerId : meta?.userTeamId);
  const dropIntoPackage = (e, side, teamId) => {
    const current = slotsForSide(side);
    const payload = parseDragPayload(e);
    // Re-dropping a card already in this list keeps its place.
    if (payload?.source === "slot" && payload?.side === side) {
      e.preventDefault();
      return;
    }
    const idx = current.findIndex((a) => !a);
    if (idx < 0) {
      e.preventDefault();
      setToast("PACKAGE FULL");
      setTimeout(() => setToast(""), 1800);
      return;
    }
    handleDropOnSlot(e, side, idx, teamId);
  };
  const applyCounterSuggestion = (sugg) => {
    const uid = String(meta?.userTeamId || "");
    const pool = [
      ...safeArray(meta?.players?.[uid]),
      ...safeArray(meta?.affiliates?.[uid]),
      ...safeArray(meta?.picks?.[uid]),
    ];
    const adds = safeArray(sugg?.add)
      .map((a) => pool.find((p) => (a.type === "pick") === (p.type === "pick") && String(p.type === "pick" ? p.pick_id || p.id : p.id) === String(a.id)))
      .filter(Boolean)
      .map((item) => prepareAssetForSide(item, "left", uid))
      .filter(Boolean);
    if (adds.length) {
      setLeftAssets((prev) => {
        const next = [...prev];
        adds.forEach((item) => {
          if (next.some((x) => x && x.type === item.type && String(x.id) === String(item.id))) return;
          const idx = next.findIndex((x) => !x);
          if (idx >= 0) next[idx] = item;
        });
        return next;
      });
    }
    const drops = safeArray(sugg?.drop).map((a) => String(a.id));
    if (drops.length) {
      setRightAssets((prev) => prev.map((x) => (x && drops.includes(String(x.id)) ? null : x)));
    }
    setToast(adds.length || drops.length ? "COUNTER APPLIED — PROPOSE AGAIN" : "ASSET NO LONGER AVAILABLE");
    setTimeout(() => setToast(""), 1800);
  };
  const rightPadded = padSlots(rightShown);

  const slotDragProps = (side, slotIndex, teamId) => ({
    isDropTarget: dropTarget === `${side}-${slotIndex}`,
    onDragOver: (e) => {
      e.preventDefault();
      setDropTarget(`${side}-${slotIndex}`);
    },
    onDragLeave: () => setDropTarget((v) => (v === `${side}-${slotIndex}` ? null : v)),
    onDrop: (e) => handleDropOnSlot(e, side, slotIndex, teamId),
    onDragStartFromSlot: (e, idx, asset) =>
      handleDragStart(e, asset, "slot", side, idx, teamId),
  });

  return (
    <div className="kd-root trade-hub-root">
      <div className="kd-shell">
      {pendingPromiseNav?.screen === "trade" ? (
        <p className="trade-hub-explanation">
          {pendingPromiseNav.label || "Add an 80+ player who is not already in the organization."}
          <button type="button" className="trade-hub-back-btn" onClick={() => setPendingPromiseNav?.(null)}>Dismiss</button>
        </p>
      ) : null}
      <header className="kd-top">
        <button type="button" className="kd-nav" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
        <button type="button" className="kd-nav" onClick={() => setScreen(SCREENS.GM_OFFICE)} title="Pick terms, three-team deals, NTC lists, pro scouts, owner and coach">
          GM Office
        </button>
        <div className="kd-plate" aria-hidden="true">
          <span>TRADE</span>
          <b>DESK</b>
        </div>
        <nav className="kd-tabs" aria-label="Trade desk view">
          {[
            ["negotiate", "Deal"],
            ["finder", "Trade finder"],
            ["needs", "Team needs"],
            ["market", "Market"],
          ].map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-current={hubView === key ? "page" : undefined}
              className={`kd-tab${hubView === key ? " is-on" : ""}`}
              onClick={() => setHubView(key)}
            >
              {label}
            </button>
          ))}
          <LegacyLink page="trees" className="kd-tab">Trade trees</LegacyLink>
        </nav>
        <DeskButton name="fit">Would he fit?</DeskButton>
        <DeskButton name="calls">Call log</DeskButton>
        <span className="kd-top-cap">
          {hubView !== "negotiate" && userTeam?.capSpace != null ? <>Your cap space <b>{formatMoneyM(userTeam.capSpace)}</b></> : null}
        </span>
        <div className="kd-find">
          <PlayerJump meta={meta} onPick={jumpToPlayer} />
          <button type="button" className="kd-find-more" onClick={() => setLeagueSearch(true)} title="Search every player in the league by OVR, age, cap hit, contract and more">Filters</button>
        </div>
        <button type="button" className="kd-backroom" title="The back room" aria-label="The back room" onClick={() => setBackRoomOpen(true)}>
          🕵️
        </button>
        {backRoomOpen ? <BackRoom onClose={() => setBackRoomOpen(false)} /> : null}
        {leagueSearch ? <LeagueSearch meta={meta} onPick={jumpToPlayer} onClose={() => setLeagueSearch(false)} /> : null}
      </header>

      {(tradeAssets?.live_draft) ? <LiveDraftBar draft={tradeAssets.live_draft} onBack={() => { setFranchiseEventForceOpen?.(true); setScreen(SCREENS.HUB); }} /> : null}
      {hubView === "market" ? <MarketPulseStrip tradeMarket={tradeMarket} teams={meta.teams} userTeamId={meta.userTeamId} /> : null}

      {hubView === "finder" ? (
        <main className="kd-main">
          <TradeFinder meta={meta} needsIndex={needsIndex} partnerId={partnerId} onLoadOffer={loadFinderOffer} tradeHistory={tradeHistory} onOpenTalks={openTalks} autoFind={finderAuto} />
        </main>
      ) : hubView === "needs" ? (
        <main className="kd-main">
          <NeedsFinder
            meta={meta}
            index={needsIndex}
            partnerId={partnerId}
            onOpenTalks={openTalks}
            onShop={(teamId, player) => {
              openTalks(teamId);
              handleQuickAdd("left", meta.userTeamId, player);
            }}
          />
        </main>
      ) : hubView === "negotiate" && !partnerId && partnerOptions.length > 0 ? (
        <main className="kd-main">
          <div className="trade-hub-loading">OPENING THE DESK…</div>
        </main>
      ) : hubView === "market" || !partnerId ? (
        <main className="kd-main">
          <div className="kd-market-wrap">
            <MarketBoard
              teams={meta.teams}
              userTeamId={meta.userTeamId}
              partnerId={partnerId}
              tradeMarket={tradeMarket}
              needsIndex={needsIndex}
              meta={meta}
              onOpenTalks={openTalks}
            />
            <MarketIntelPanel
              meta={meta}
              tradeHistory={tradeHistory}
              tradeMarket={tradeMarket}
              renderLogo={renderTradeLogo}
              onOpenTalks={openTalks}
            />
          </div>
        </main>
      ) : (
        <main className={`kd-desk show-${deskPane}`}>
          <div className="kd-pane-tabs" role="group" aria-label="Roster shown">
            {[["left", userTeam?.abbr || "You"], ["right", partnerTeam?.abbr || "Them"]].map(([key, label]) => (
              <button key={key} type="button" aria-pressed={deskPane === key} className={deskPane === key ? "is-on" : ""} onClick={() => setDeskPane(key)}>
                {label} roster
              </button>
            ))}
          </div>
          <TeamBrowserPanel
            iceholeByPlayerId={iceholeByPlayerId}
            onOpenIcehole={openIceholeThread}
            team={userTeam}
            side="left"
            evaluation={hasProposed ? evaluation : null}
            meta={meta}
            usedIds={leftUsedIds}
            projectedCapSpace={projectedTeamCapSpace(userTeam, leftAssets, rightAssets)}
            isActive={
              teamPlayersMenu?.teamId === meta.userTeamId ||
              String(selectedTeamDetail?.id) === String(meta.userTeamId)
            }
            onTeamClick={setSelectedTeamDetail}
            onViewPlayers={() => setTeamPlayersMenu({ teamId: meta.userTeamId, side: "left" })}
            onAssetClick={handleAssetClick}
            onDragStart={(e, item, source) =>
              handleDragStart(e, item, source, "left", null, meta.userTeamId)
            }
            onQuickAdd={(item) => handleQuickAdd("left", meta.userTeamId, item)}
            headAction={
              <button type="button" className="kd-rail-full" onClick={() => setClauseDesk({ playerId: "" })} title="Ask your NTC / NMC players to waive, for any trade or for clubs you pick">
                Waive clauses
              </button>
            }
          />


          <section className="kd-table">
            <PartnerReadCard
              team={partnerTeam}
              info={needsIndex[partnerId]}
              interest={hasProposed && evaluation ? evaluation.interest_level?.[partnerId] ?? null : null}
            >
              <TradeTalkPanel meta={meta} partnerId={partnerId} partnerTeam={partnerTeam} />
            </PartnerReadCard>
            <div className="kd-clubs">
              <span>{multiClub ? `${dealTeamIds.length} clubs in this deal` : "Two clubs in this deal"}</span>
              {extraTeams.map((t) => (
                <button
                  type="button"
                  key={t.id}
                  className="kd-club-chip"
                  onClick={() => {
                    setExtraPartnerIds((prev) => prev.filter((id) => String(id) !== String(t.id)));
                    setExtraAssets((prev) => {
                      const next = { ...prev };
                      delete next[String(t.id)];
                      return next;
                    });
                    const drop = (list, fallback) => list.map((a) => (a && String(a.destTeamId) === String(t.id) ? { ...a, destTeamId: fallback } : a));
                    setLeftAssets((prev) => drop(prev, partnerId));
                    setRightAssets((prev) => drop(prev, meta.userTeamId));
                  }}
                >
                  Drop {t.abbr}
                </button>
              ))}
              {dealTeamIds.length < MAX_TRADE_TEAMS ? (
                <button type="button" className="kd-club-add" onClick={() => setAddClubOpen((v) => !v)}>
                  Add a club
                </button>
              ) : null}
              {addClubOpen ? (
                <select
                  value=""
                  onChange={(e) => {
                    const tid = e.target.value;
                    if (!tid) return;
                    setExtraPartnerIds((prev) => (prev.includes(tid) || prev.length + 2 >= MAX_TRADE_TEAMS ? prev : [...prev, tid]));
                    setExtraAssets((prev) => ({ ...prev, [tid]: emptySlots() }));
                    setLeftAssets((prev) => prev.map((a) => (a && !a.destTeamId ? { ...a, destTeamId: partnerId } : a)));
                    setRightAssets((prev) => prev.map((a) => (a && !a.destTeamId ? { ...a, destTeamId: meta.userTeamId } : a)));
                    setAddClubOpen(false);
                  }}
                >
                  <option value="">Pick a club…</option>
                  {partnerOptions.filter((t) => String(t.id) !== String(partnerId) && !extraPartnerIds.includes(String(t.id))).map((t) => (
                    <option key={t.id} value={t.id}>{t.name}</option>
                  ))}
                </select>
              ) : null}
              {multiClub ? <em>Choose where each piece goes. Every club has to send and get something.</em> : <em>Up to 10 pieces per club.</em>}
            </div>
            <div className={multiClub ? "kd-trays is-multi" : "kd-trays"}>
              <PackageList
                title="You send"
                side="left"
                team={userTeam}
                slots={leftPadded}
                maxSlots={SLOTS}
                totalValue={multiClub ? deskValues.userGive : null}
                renderLogo={renderTradeLogo}
                emptyHint="Click your players to add"
                onAdd={() => setTeamPlayersMenu({ teamId: meta.userTeamId, side: "left" })}
                onDropAsset={(e) => dropIntoPackage(e, "left", meta.userTeamId)}
                renderAsset={(asset, i) => (
                  <div className="kd-slot-card" onClick={() => handleAssetClick(asset, "left", meta.userTeamId)}>
                    <AssetCard
                      asset={asset}
                      side="left"
                      slotIndex={i}
                      accentHue={userTeam.hue}
                      onRemove={(e) => { e?.stopPropagation?.(); removeFromSide("left", i); }}
                      onRetained={asset?.type === "player" ? () => setRetMenu({ side: "left", slot: i }) : undefined}
                      onDragStart={(e) => handleDragStart(e, asset, "slot", "left", i, meta.userTeamId)}
                    />
                    {multiClub ? (
                      <label className="kd-dest" onClick={(e) => e.stopPropagation()}>
                        Goes to
                        <select value={asset.destTeamId || partnerId} onChange={(e) => setAssetDest("left", i, e.target.value)}>
                          {destChoices(meta.userTeamId).map((t) => <option key={t.id} value={t.id}>{t.abbr}</option>)}
                        </select>
                      </label>
                    ) : null}
                  </div>
                )}
              />

              {multiClub ? null : <div className="kd-swap" aria-hidden="true"><span>⇄</span></div>}

              <PackageList
                title={multiClub ? `${partnerTeam?.abbr || "Partner"} sends` : "You get"}
                side="right"
                team={partnerTeam}
                slots={rightPadded}
                maxSlots={SLOTS}
                totalValue={multiClub ? Math.round(packageDisplayValue(partnerOutgoing) * 10) / 10 : null}
                renderLogo={renderTradeLogo}
                emptyHint={`Pick from ${partnerTeam?.abbr || "their"} roster`}
                onAdd={() => setTeamPlayersMenu({ teamId: partnerId, side: "right" })}
                onDropAsset={(e) => dropIntoPackage(e, "right", partnerId)}
                renderAsset={(asset, i) => (
                  <div className="kd-slot-card" onClick={() => handleAssetClick(asset, "right", partnerId)}>
                    <AssetCard
                      asset={asset}
                      side="right"
                      slotIndex={i}
                      accentHue={partnerTeam?.hue || 200}
                      protectedWarning={protectedWarningForAsset(asset)}
                      onRemove={(e) => { e?.stopPropagation?.(); removeFromSide("right", i); }}
                      onRetained={asset?.type === "player" ? () => setRetMenu({ side: "right", slot: i }) : undefined}
                      onDragStart={(e) => handleDragStart(e, asset, "slot", "right", i, partnerId)}
                    />
                    {multiClub ? (
                      <label className="kd-dest" onClick={(e) => e.stopPropagation()}>
                        Goes to
                        <select value={asset.destTeamId || meta.userTeamId} onChange={(e) => setAssetDest("right", i, e.target.value)}>
                          {destChoices(partnerId).map((t) => <option key={t.id} value={t.id}>{t.abbr}</option>)}
                        </select>
                      </label>
                    ) : null}
                  </div>
                )}
              />
              {multiClub && extraTeams.map((t) => {
                const side = `x:${t.id}`;
                const slots = padSlots(extraShown[String(t.id)]);
                return (
                  <PackageList
                    key={t.id}
                    title={`${t.abbr} sends`}
                    side="right"
                    team={t}
                    slots={slots}
                    maxSlots={SLOTS}
                    totalValue={Math.round(packageDisplayValue(clubSends(extraShown, t.id)) * 10) / 10}
                    renderLogo={renderTradeLogo}
                    emptyHint={`Pick from ${t.abbr} roster`}
                    onAdd={() => setTeamPlayersMenu({ teamId: t.id, side })}
                    onDropAsset={(e) => dropIntoPackage(e, side, t.id)}
                    renderAsset={(asset, i) => (
                      <div className="kd-slot-card" onClick={() => handleAssetClick(asset, side, t.id)}>
                        <AssetCard
                          asset={asset}
                          side="right"
                          slotIndex={i}
                          accentHue={t.hue || 200}
                          onRemove={(e) => { e?.stopPropagation?.(); removeFromSide(side, i); }}
                          onRetained={asset?.type === "player" ? () => setRetMenu({ side, slot: i }) : undefined}
                          onDragStart={(e) => handleDragStart(e, asset, "slot", side, i, t.id)}
                        />
                        <label className="kd-dest" onClick={(e) => e.stopPropagation()}>
                          Goes to
                          <select value={asset.destTeamId || meta.userTeamId} onChange={(e) => setAssetDest(side, i, e.target.value)}>
                            {destChoices(t.id).map((club) => <option key={club.id} value={club.id}>{club.abbr}</option>)}
                          </select>
                        </label>
                      </div>
                    )}
                  />
                );
              })}
            </div>
            {multiClub ? (
              <div className="kd-gets">
                {dealTeamIds.map((tid) => {
                  const got = clubReceives(routedPackage, tid);
                  const club = String(tid) === String(meta.userTeamId) ? null : [partnerTeam, ...extraTeams].find((x) => String(x?.id) === String(tid));
                  return (
                    <p key={tid} className={got.length ? "" : "is-none"}>
                      <b>{club ? `${club.abbr} get` : "You get"}</b>
                      <span>{got.length ? got.map(assetToastLabel).filter(Boolean).join(", ") : "Nothing yet"}</span>
                    </p>
                  );
                })}
              </div>
            ) : null}

            <CapPlanner
              meta={meta}
              userTeam={userTeam}
              partnerTeam={partnerTeam}
              leftAssets={leftAssets}
              rightAssets={rightAssets}
              onRetain={setRetained}
              onAddUser={(p) => handleQuickAdd("left", meta.userTeamId, p)}
              onAddPartner={(p) => handleQuickAdd("right", partnerId, p)}
            />

            <TradeAnalysisBoard
              userGive={deskValues.userGive}
              partnerGive={deskValues.partnerGive}
              userOutgoing={userOutgoing}
              partnerOutgoing={multiClub ? userIncoming : partnerOutgoing}
              partnerAbbr={multiClub ? extraTeams.concat(partnerTeam).filter(Boolean).map((t) => t.abbr).join("/") : partnerTeam?.abbr}
              evaluation={hasProposed ? evaluation : null}
              hasProposed={hasProposed}
              onReviewClick={() => setSelectedTradeReview(true)}
            />

            <TradeImpactPreview
              userTeam={userTeam}
              userOutgoing={userOutgoing}
              partnerOutgoing={multiClub ? userIncoming : partnerOutgoing}
              userAfterCap={userAfterCap}
            />

            {shortReason && deskBlockDetail?.code !== "INCOMPLETE" && submitStatus !== "accepted" && !(decisionToast?.modal) && (
              <div className={`trade-hub-block-reason trade-hub-warning-reason tone-${deskBlockDetail?.tone || "warn"}`}>
                <strong>{deskBlockDetail?.code === "CAP" || deskBlockDetail?.badge === "BLOCKED" ? "Why blocked" : deskBlockDetail?.badge === "REJECTED" || deskBlockDetail?.badge === "OVERPAY" ? "Why rejected" : "Note"}</strong>
                <span>{shortReason}</span>
                {unblockHint ? <em>What would unblock: {unblockHint}</em> : null}
              </div>
            )}
            <div className="kd-intel">
              <GmNegotiationPanel
                evaluation={hasProposed ? evaluation : null}
                hasProposed={hasProposed}
                partnerTeam={partnerTeam}
                partnerId={partnerId}
                assetsPayload={assetsPayload}
                onApplySuggestion={applyCounterSuggestion}
                renderLogo={renderTradeLogo}
              />
              {deskFocusAsset ? (
                <AssetIntelPanel
                  asset={deskFocusAsset}
                  teamId={deskFocusTeamId}
                  meta={meta}
                  tradeHistory={tradeHistory}
                  renderLogo={renderTradeLogo}
                  onOpenTalks={(tid) => { if (String(tid) !== String(partnerId)) openTalks(tid); }}
                  emptyText=""
                />
              ) : null}
            </div>

            {false && tradeRumorGroups.length ? (
              <section className="trade-rumor-groups">
                <h4>Rumors tied to deals you&apos;ve explored</h4>
                {tradeRumorGroups.map(([tradeId, threads]) => (
                  <div key={tradeId} className="trade-rumor-group">
                    <strong>{tradeId}</strong>
                    <ul>
                      {threads.map((t) => (
                        <li key={t.thread_id}>
                          <button type="button" className="trade-rumor-link" onClick={() => openIceholeThread(t)}>
                            {t.title}
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </section>
            ) : null}

            {assetsError && (
              <div className="trade-hub-warn-inline">Cached trade data</div>
            )}

            {toast && <div className="trade-hub-toast-float">{toast}</div>}
          </section>

          <TeamBrowserPanel
            iceholeByPlayerId={iceholeByPlayerId}
            onOpenIcehole={openIceholeThread}
            team={partnerTeam}
            side="right"
            evaluation={hasProposed ? evaluation : null}
            meta={meta}
            usedIds={rightUsedIds}
            projectedCapSpace={projectedTeamCapSpace(partnerTeam, rightAssets, leftAssets)}
            isActive={
              teamPlayersMenu?.teamId === partnerId ||
              String(selectedTeamDetail?.id) === String(partnerId)
            }
            onTeamClick={setSelectedTeamDetail}
            onViewPlayers={() => setTeamPlayersMenu({ teamId: partnerId, side: "right" })}
            onAssetClick={handleAssetClick}
            onDragStart={(e, item, source) =>
              handleDragStart(e, item, source, "right", null, partnerId)
            }
            onQuickAdd={(item) => handleQuickAdd("right", partnerId, item)}
            teamPicker={
              <select
                className="kd-rail-pick"
                aria-label="Trade partner"
                value={partnerId}
                onChange={(e) => {
                  setPartnerId(e.target.value);
                  setHubView("negotiate");
                }}
              >
                {!partnerId && <option value="">Select trade partner</option>}
                {partnerOptions.map((t) => {
                  const dir = t.tradeDirectionLabel || t.direction || "";
                  const room = t.capSpace != null && Number.isFinite(Number(t.capSpace)) ? `${formatMoneyM(t.capSpace)} room` : "";
                  const status = [dir, room].filter(Boolean).join(" · ");
                  return (
                    <option key={t.id} value={t.id}>
                      {status && String(t.id) !== String(partnerId) ? `${t.name} — ${status}` : t.name}
                    </option>
                  );
                })}
              </select>
            }
          />
          <footer className="kd-dealbar" aria-label="Deal summary">
            <span className="kd-dealbar-n"><em>You send</em><b>{formatDeskValue(userOutgoing.length ? deskValues.userGive : 0)}</b></span>
            <span className="kd-dealbar-n"><em>You get</em><b>{formatDeskValue((multiClub ? userIncoming : partnerOutgoing).length ? deskValues.partnerGive : 0)}</b></span>
            <span className={`kd-dealbar-n${Number(userAfterCap) < 0 ? " is-bad" : ""}`}><em>Your cap after</em><b>{Number.isFinite(Number(userAfterCap)) ? formatMoneyM(userAfterCap) : "—"}</b></span>
            {["preseason", "regular"].includes(String(franchiseState?.phase || "")) ? <DealOdds out={userOutgoing} back={userIncoming} /> : null}
            <p className={`kd-dealbar-next${dealStep.bad ? " is-bad" : ""}`} role="status">
              <em>{dealStep.label}</em>
              <b>{dealStep.text}</b>
              {dealStep.fix ? <span>{dealStep.fix}</span> : null}
              {liveQuote?.room_note ? <span className="kd-room">{liveQuote.room_note}</span> : null}
            </p>
            <div className="kd-propose">
              {proposeOutcomeBadge && !shortReason ? (
                <span className={`trade-outcome-badge trade-outcome-${proposeOutcomeTone}`}>
                  {proposeOutcomeBadge}
                </span>
              ) : null}
              {meetingNeeded ? (
                <button type="button" className="trade-hub-propose-btn is-meet" onClick={() => meeting.open(meeting.pending[0].key)}>
                  Meet · {meeting.pending[0].player.name} ({meeting.pending[0].label})
                </button>
              ) : <div
                className={`trade-hub-propose-tip-wrap${proposeDisabled && proposeHoverReason ? " is-blocked" : ""}`}
                title={proposeDisabled && proposeHoverReason ? proposeHoverReason : undefined}
              >
                <button
                  type="button"
                  className={`trade-hub-propose-btn ${submitStatus === "accepted" ? "accepted" : ""} ${submitStatus === "rejected" && hasProposed ? "rejected" : ""} ${proposeSoftBlocked ? "soft-blocked" : ""} ${proposeDisabled && hardIllegalReason ? "hard-blocked" : ""}`}
                  disabled={proposeDisabled}
                  onClick={handlePropose}
                  aria-disabled={proposeDisabled}
                >
                  {proposeLabel}
                </button>
                {proposeDisabled && proposeHoverReason ? (
                  <div className="trade-hub-propose-tooltip" role="tooltip">
                    <strong>Propose locked</strong>
                    <span>{proposeHoverReason}</span>
                  </div>
                ) : null}
              </div>}
            </div>
          </footer>
        </main>
      )}

      {teamPlayersMenu && meta && (() => {
        const menuTeam = meta.teams?.find((t) => String(t.id) === String(teamPlayersMenu.teamId));
        const menuUsedIds = teamPlayersMenu.side === "left"
          ? leftUsedIds
          : teamPlayersMenu.side === "right"
            ? rightUsedIds
            : new Set(clubSends(extraAssets, String(teamPlayersMenu.side).replace(/^x:/, "")).map((a) => `${a.type}-${a.id}`));
        if (!menuTeam) return null;
        return (
          <TeamPlayersDrawer
            team={menuTeam}
            side={teamPlayersMenu.side}
            meta={meta}
            usedIds={menuUsedIds}
            onClose={() => setTeamPlayersMenu(null)}
            onDragStart={(e, item, source) =>
              handleDragStart(
                e,
                item,
                source,
                teamPlayersMenu.side,
                null,
                teamPlayersMenu.teamId,
              )
            }
            onQuickAdd={(item) =>
              handleQuickAdd(teamPlayersMenu.side, teamPlayersMenu.teamId, item)
            }
            onAssetClick={handleAssetClick}
            iceholeByPlayerId={iceholeByPlayerId}
            onOpenIcehole={openIceholeThread}
          />
        );
      })()}

      {clauseDesk && (
        <ClauseWaiverDesk
          initialPlayerId={clauseDesk.playerId}
          onClose={() => setClauseDesk(null)}
          onChanged={() => {
            meeting.retry();
            getTradeAssets().then((a) => { if (a) setTradeAssets(a); }).catch(() => {});
          }}
        />
      )}
      {meeting.current && (bothSidesHaveAssets || multiClub) && userTeam && partnerTeam && (
        <TradeClauseMeeting key={meeting.current.key} meeting={meeting} userTeam={userTeam}
          partnerTeam={partnerTeam} left={userOutgoing} right={partnerOutgoing} teamsById={teamsById} />
      )}
      {selectedAsset && !detailAsset && (
        <AssetContextMenu
          asset={selectedAsset}
          side={selectedAssetSide}
          teamId={selectedAssetTeamId}
          isUserSide={isUserAssetSide}
          inPackage={Boolean(packageLoc)}
          onAdd={() => {
            const side = selectedAssetSide === "left" || selectedAssetSide === "right" || String(selectedAssetSide || "").startsWith("x:")
              ? selectedAssetSide
              : "right";
            handleQuickAdd(side, selectedAssetTeamId, selectedAsset);
          }}
          onCompare={() => {
            setComparedAssets((prev) => {
              const next = [...prev.filter((a) => a.id !== selectedAsset.id), selectedAsset].slice(-2);
              setToast(next.length >= 2 ? "Compare in Trade Review" : "Pick one more to compare");
              setTimeout(() => setToast(""), 1600);
              return next;
            });
          }}
          onDetails={() => {
            setDetailAsset(selectedAsset);
            setActiveDetailTab("Value");
            setSelectedAsset(null);
          }}
          onRemove={() => {
            if (packageLoc) removeFromSide(packageLoc.side, packageLoc.slotIndex);
            setSelectedAsset(null);
          }}
          onRetain={
            isUserAssetSide && packageLoc && selectedAsset?.type === "player"
              ? () => {
                  setRetMenu({ side: packageLoc.side, slot: packageLoc.slotIndex });
                  setSelectedAsset(null);
                }
              : undefined
          }
          onAskPrice={
            hasProposed && !isUserAssetSide && safeArray(evaluation?.suggested_counteroffers).length
              ? () => {
                  setSelectedTradeReview(true);
                  setSelectedAsset(null);
                }
              : undefined
          }
          onTradeProtection={
            selectedAsset?.type !== "pick" && protectionOf(selectedAsset)
              && String(selectedAssetTeamId) === String(meta?.userTeamId)
              ? () => {
                  setClauseDesk({ playerId: String(selectedAsset.id) });
                  setSelectedAsset(null);
                }
              : null
          }
          onAskNtcWaive={selectedMove && bothSidesHaveAssets ? () => {
            setSelectedAsset(null);
            setTeamPlayersMenu(null);
            meeting.open(selectedMove.key);
          } : null}
          onClose={() => setSelectedAsset(null)}
        />
      )}

      {confirmDeal && (
        <div className="trade-ctx-overlay" onClick={() => confirmDeal.resolve(false)}>
          <div className="trade-ctx-menu trade-confirm-deal" role="dialog" aria-label="Confirm trade" onClick={(e) => e.stopPropagation()}>
            <div className="trade-ctx-head">
              <div>
                <strong>{String(confirmDeal.partnerName).toUpperCase()} ACCEPTED</strong>
                <span>Confirm to make it official</span>
              </div>
            </div>
            <p className="trade-confirm-line"><b>You send:</b> {confirmDeal.sentLine || "—"}</p>
            <p className="trade-confirm-line"><b>You get:</b> {confirmDeal.gotLine || "—"}</p>
            {evaluation?.room_note ? <p className="trade-confirm-line"><b>Your room:</b> {evaluation.room_note}</p> : null}
            <div className="trade-confirm-actions">
              <button type="button" className="trade-hub-back-btn" onClick={() => confirmDeal.resolve(false)}>NOT YET</button>
              <button type="button" className="th-cta-btn" onClick={() => confirmDeal.resolve(true)}>CONFIRM TRADE</button>
            </div>
          </div>
        </div>
      )}

      {detailAsset && (
        <AssetDetailDrawer
          asset={detailAsset}
          tab={activeDetailTab}
          onTabChange={setActiveDetailTab}
          onClose={() => setDetailAsset(null)}
          evaluation={hasProposed ? evaluation : null}
          userTeamId={meta?.userTeamId}
          partnerTeamId={partnerId}
          partnerTeam={partnerTeam}
          userTeam={userTeam}
          userOutgoing={userOutgoing}
          franchiseState={franchiseState}
          tradeMarket={tradeMarket}
          tradeHistory={tradeHistory}
          meta={meta}
          intelTeamId={selectedAssetTeamId || detailAsset?.teamId}
        />
      )}

      {selectedTradeReview && hasProposed && (
        <TradeReviewDrawer
          evaluation={hasProposed ? evaluation : null}
          userTeamId={meta.userTeamId}
          partnerTeamId={partnerId}
          partnerTeam={partnerTeam}
          userTeam={userTeam}
          hasAssets={bothSidesHaveAssets}
          fanMeter={fanMeter}
          tradeMarket={tradeMarket}
          tradeHistory={tradeHistory}
          comparedAssets={comparedAssets}
          userOutgoing={userOutgoing}
          partnerOutgoing={partnerOutgoing}
          meta={meta}
          onClose={() => setSelectedTradeReview(false)}
          onPropose={handlePropose}
          onReset={handleResetPackage}
          onRemoveIncoming={removeIncomingByName}
          onRemoveOutgoing={removeOutgoingByName}
          onAddUserAsset={addUserAssetFromCounter}
          onViewTeamNeeds={() => {
            setSelectedTradeReview(false);
            setSelectedTeamDetail(partnerTeam);
          }}
          onAssetClick={(asset) => {
            if (!asset) return;
            setDetailAsset(asset);
            setActiveDetailTab("Contract");
          }}
          proposeDisabled={proposeDisabled}
          proposeLabel={proposeLabel}
          proposeBlockReason={shortReason}
        />
      )}

      {selectedTeamDetail && (
        <TeamDetailDrawer
          team={selectedTeamDetail}
          meta={meta}
          partnerId={partnerId}
          onClose={() => setSelectedTeamDetail(null)}
        />
      )}

      {retMenu && (
        <div className="trade-hub-ret-overlay" onClick={() => setRetMenu(null)}>
          <div className="trade-hub-ret-menu" onClick={(e) => e.stopPropagation()}>
            <div className="trade-hub-ret-title">RETAINED SALARY</div>
            {retentionChoices(userTeam?.capDetail?.retention_max_pct).map((pct) => (
              <button
                key={pct}
                type="button"
                onClick={() => setRetained(retMenu.side, retMenu.slot, pct)}
              >
                {pct}%
              </button>
            ))}
          </div>
        </div>
      )}

      </div>

      {decisionToast ? (
        decisionToast.modal || decisionToast.type === "accepted" ? (
          <div className="trade-success-overlay" onClick={dismissDecisionToast} role="presentation">
            <div
              className={`trade-success-modal trade-decision-${decisionToast.type} trade-decision-${decisionToast.severity}`}
              onClick={(e) => e.stopPropagation()}
              role="dialog"
              aria-label={decisionToast.title || "Trade result"}
            >
              <div className="trade-decision-glow" />
              <div className="trade-decision-kicker">
                <span>{decisionToast.badge || "DONE"}</span>
              </div>
              <strong>{decisionToast.title || "TRADE COMPLETE"}</strong>
              <p className="trade-decision-why">{decisionToast.message}</p>
              {decisionToast.unblockHint ? (
                <p className="trade-decision-unblock">
                  <em>What would unblock:</em> {decisionToast.unblockHint}
                </p>
              ) : null}
              {decisionToast.valueGap != null && deskValues.partnerGive > deskValues.userGive ? (
                <p className="trade-decision-gap">You offer {formatDeskValue(deskValues.userGive)} · You ask for {formatDeskValue(deskValues.partnerGive)}</p>
              ) : null}
              {safeArray(decisionToast.reasons).length > 1 ? (
                <ul className="trade-decision-reasons">
                  {decisionToast.reasons.slice(0, 4).map((r, i) => (
                    <li key={`${r}-${i}`}>{r}</li>
                  ))}
                </ul>
              ) : null}
              {(decisionToast.sentLine || decisionToast.gotLine) && (
                <div className="trade-success-swap">
                  {decisionToast.sentLine ? (
                    <div>
                      <span>You sent</span>
                      <strong>{decisionToast.sentLine}</strong>
                    </div>
                  ) : null}
                  {decisionToast.gotLine ? (
                    <div>
                      <span>You got</span>
                      <strong>{decisionToast.gotLine}</strong>
                    </div>
                  ) : null}
                </div>
              )}
              {decisionToast.fanHeatLabel && (
                <div className="trade-fan-toast-extra">
                  <span>FANBASE REACTION</span>
                  <strong>{decisionToast.fanHeatLabel}</strong>
                  {safeArray(decisionToast.fanEffects).map((line) => (
                    <small key={line}>{line}</small>
                  ))}
                </div>
              )}
              <button type="button" className="trade-success-dismiss" onClick={dismissDecisionToast}>
                Continue
              </button>
            </div>
          </div>
        ) : (
          <div className={`trade-decision-toast trade-decision-${decisionToast.type} trade-decision-${decisionToast.severity}`}>
            <div className="trade-decision-glow" />
            <div className="trade-decision-kicker">
              <span>{decisionToast.badge}</span>
            </div>
            <strong>{decisionToast.title}</strong>
            <p>{decisionToast.message}</p>
          </div>
        )
      ) : null}

      {null}
    </div>
  );
}


