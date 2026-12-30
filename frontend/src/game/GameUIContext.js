import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  advanceFranchise,
  getFranchiseAdvanceProgress,
  advanceFreeAgencyDay,
  advanceSeasonPhase,
  continueOffseason,
  dismissFranchisePopups,
  generateNextSeason,
  getFranchiseCrisis,
  getFranchiseNarrative,
  getFranchiseState,
  getFranchiseStateHeavy,
  prefetchStatsCentral,
  prefetchTradeAssets,
  listTeams,
  reopenOffseasonStage,
  resetFranchiseStateCache,
  startFranchise,
  stopFranchiseAdvance,
  submitDecision,
  submitStorylineChoice,
  enterPlayoffs,
} from "../services/franchiseService";
import { syncClubPresentation, syncLeagueIdentities } from "../utils/clubPresentation";
import { isInGame, markInGame } from "../utils/inGame";
import {
  api,
  clearFranchiseHubSnapshot,
  clearFranchiseSession,
  formatFranchiseApiError,
  getFranchiseSessionId,
  isExpiredFranchiseSessionError,
  pingFranchiseSession,
  readFranchiseHubSnapshot,
  resetFranchiseServerSessions,
  resolveApiBaseUrl,
  setFranchiseSessionId,
  syncFranchiseSessionWithBackend,
  writeFranchiseHubSnapshot,
} from "../services/api";
import { markNavigation, record as perfRecord } from "../services/perfProfiler";
import { isAbortError, isSimBusyError, startSimStallWatchdog, waitForSimIdle } from "./simRecovery";
import { HUB_MENU, SCREENS, buildDefaultFranchiseTeamList } from "./constants";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import SimProgress from "./SimProgress";
import {
  activeBreakingAlerts,
  breakingAlertKey,
  readDismissedBreakingKeys,
  writeDismissedBreakingKeys,
} from "../utils/breakingAlerts";
import hubWallTextureSrc from "../pictures/office-wall-tile-1024.jpg";
import officeFontBold from "../styles/ArchivoBlack-Regular.ttf";
import { ShowcasePopupLayer } from "../components/game/ShowcasePopupLayer";
import { TradeDemandCrisisOverlay } from "../components/game/TradeDemandCrisisOverlay";
import { FranchiseEventLayer } from "../components/game/FranchiseEventLayer";
import { resolveWorldJuniorsPayload } from "../events/worldJuniors/wjcPayload";

const WorldJuniorsEvent = React.lazy(() => import("../events/worldJuniors/WorldJuniorsEvent"));

const GameUIContext = createContext(null);
export const FranchiseStateContext = createContext(null);

export function useFranchiseState() {
  return useContext(FranchiseStateContext);
}

export const INJURIES_STORAGE_KEY = "nhl_franchise_injuries_enabled";

function franchiseTeamKey(team) {
  if (!team || typeof team !== "object") {
    return "";
  }
  return String(
    team.abbr ||
      team.abbreviation ||
      team.team_id ||
      team.teamId ||
      team.id ||
      team.name ||
      ""
  )
    .trim()
    .toUpperCase();
}

function remapTeamIndex(prevTeams, prevIndex, nextTeams) {
  if (!Array.isArray(nextTeams) || !nextTeams.length) {
    return -1;
  }
  if (prevIndex == null || prevIndex < 0 || !Array.isArray(prevTeams)) {
    return -1;
  }
  const code = franchiseTeamKey(prevTeams[prevIndex]);
  if (!code) {
    return Math.min(prevIndex, nextTeams.length - 1);
  }
  const found = nextTeams.findIndex((team) => franchiseTeamKey(team) === code);
  return found >= 0 ? found : -1;
}

function sameTeamRoster(left, right) {
  if (!Array.isArray(left) || !Array.isArray(right) || left.length !== right.length) {
    return false;
  }
  return left.every((team, index) => franchiseTeamKey(team) === franchiseTeamKey(right[index]));
}

function readInjuriesPref() {
  try {
    const stored = localStorage.getItem(INJURIES_STORAGE_KEY);
    if (stored != null) return stored === "true";
  } catch {
    /* ignore */
  }
  return true;
}

export function useGameUI() {
  const ctx = useContext(GameUIContext);
  if (!ctx) throw new Error("useGameUI outside GameUIProvider");
  return ctx;
}

/* ---------------------------------------------------------------------------
   HUB WARM-UP
   ---------------------------------------------------------------------------
   The opening hallway, office cinematic and franchise setup are all real
   playable time. That time is used to pull the hub's expensive resources into
   the browser cache so the final transition is not a cold start.

   Each stage is tracked independently so the setup loading state can describe
   what is still settling in plain language, and so the hub transition can be
   held until the core scene is genuinely prepared.
*/

export const HUB_WARMUP_STAGES = Object.freeze({
  ENVIRONMENT: "environment",
  CRESTS: "crests",
  OPERATIONS: "operations",
});

export const HUB_WARMUP_LABELS = Object.freeze({
  environment: "Executive office",
  crests: "League identity",
  operations: "Records",
});

function prefetchImage(src, timeoutMs = 25000) {
  return new Promise((resolve) => {
    if (!src || typeof window === "undefined") {
      resolve(false);
      return;
    }

    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      resolve(ok);
    };

    const timer = window.setTimeout(() => finish(false), timeoutMs);
    const img = new Image();
    img.decoding = "async";
    img.onload = () => finish(true);
    img.onerror = () => finish(false);
    img.src = src;
  });
}

function prefetchResource(src, timeoutMs = 40000) {
  return new Promise((resolve) => {
    if (!src || typeof window === "undefined" || typeof fetch !== "function") {
      resolve(false);
      return;
    }

    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      resolve(ok);
    };

    const timer = window.setTimeout(() => finish(false), timeoutMs);
    fetch(src, { mode: "cors", credentials: "same-origin" })
      .then((res) => finish(Boolean(res && res.ok)))
      .catch(() => finish(false));
  });
}

function prefetchImagesBatched(sources, batchSize = 6) {
  const list = Array.from(new Set((sources || []).filter(Boolean)));
  if (!list.length) return Promise.resolve(true);

  return new Promise((resolve) => {
    let index = 0;
    const runBatch = () => {
      const slice = list.slice(index, index + batchSize);
      index += batchSize;
      if (!slice.length) {
        resolve(true);
        return;
      }
      Promise.allSettled(slice.map((src) => prefetchImage(src))).finally(() => {
        if (typeof window.requestIdleCallback === "function") {
          window.requestIdleCallback(runBatch, { timeout: 1200 });
        } else {
          window.setTimeout(runBatch, 48);
        }
      });
    };
    runBatch();
  });
}

function playGlobalBreakingSting(level) {
  if (typeof window === "undefined") return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const ctx = new Ctx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = level === "league_defining" ? "sawtooth" : "square";
    osc.frequency.value = level === "league_defining" ? 880 : 660;
    gain.gain.value = 0.035;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.3);
    osc.stop(ctx.currentTime + 0.35);
  } catch {
    /* optional */
  }
}

const ADVANCE_SAFETY_MS = 12 * 60 * 1000;

function formatSimDate(iso) {
  const raw = String(iso || "").slice(0, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(raw)) return "";
  const d = new Date(`${raw}T12:00:00`);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

function advancingLabelFor({ mode = "day", count = 1, targetIso = "" } = {}) {
  const m = String(mode || "day").toLowerCase();
  const c = Math.max(1, Number(count) || 1);
  if (m === "to_date") {
    const when = formatSimDate(targetIso);
    return when ? `Simulating to ${when}…` : "Simulating to selected date…";
  }
  if (m === "season") return "Simulating regular season…";
  if (m === "games") return c === 1 ? "Simulating next game…" : `Simulating ${c} games…`;
  if (m === "days" || (m === "day" && c > 1)) return `Simulating ${c} league days…`;
  if (m === "next_game") return "Simulating next game…";
  return "Simulating league day…";
}

function leanStateIdentity(prev, next) {
  if (!prev || !next) return false;
  return (
    prev.stats_revision === next.stats_revision &&
    prev.narrative_revision === next.narrative_revision &&
    prev.prospect_revision === next.prospect_revision &&
    prev.calendar_cursor === next.calendar_cursor &&
    prev.franchise_today_iso === next.franchise_today_iso &&
    prev.scouting_as_of_iso === next.scouting_as_of_iso &&
    prev.phase === next.phase &&
    prev.season_phase === next.season_phase &&
    prev.offseason_stage === next.offseason_stage &&
    prev.next_important_event === next.next_important_event &&
    prev.session_id === next.session_id
  );
}

const LEAN_MERGE_PROGRESS_KEYS = [
  "playoff_live",
  "playoff_payload",
  "champion_id",
  "phase",
  "season_phase",
  "offseason_stage",
  "next_important_event",
  "awards_payload",
  "awards",
  "retirements_payload",
  "retirements",
  "board_of_governors",
  "salary_cap_payload",
  "salary_cap",
  "development_report_payload",
  "development_report",
  "draft_lottery_payload",
  "draft_lottery",
  "draft_combine_payload",
  "draft_combine",
  "draft_state",
  "draft_payload",
  "draft",
  "draft_review_payload",
  "draft_review",
  "prospect_rights_payload",
  "prospect_rights",
  "resign_payload",
  "contracts",
  "free_agency_market_payload",
  "free_agency_market",
  "free_agents",
  "roster_cleanup_payload",
  "roster_cleanup",
  "draft_state",
  "draft",
  "draft_completed",
  "draft_started",
  "next_season_generated",
];

function applyLeanProgressFields(merged, incoming) {
  for (const key of LEAN_MERGE_PROGRESS_KEYS) {
    if (incoming[key] !== undefined && incoming[key] !== null) {
      merged[key] = incoming[key];
    }
  }
  return merged;
}

function isNonemptyNarrativeUniverse(nu) {
  return nu && typeof nu === "object" && !Array.isArray(nu) && Object.keys(nu).length > 0;
}

function mergeNarrativeUniverse(prior, incoming) {
  if (!incoming || typeof incoming !== "object" || !("narrative_universe" in incoming)) {
    return prior?.narrative_universe;
  }
  const next = incoming.narrative_universe;
  if (!next || typeof next !== "object" || Array.isArray(next)) {
    return next ?? prior?.narrative_universe;
  }
  if (!isNonemptyNarrativeUniverse(next) && isNonemptyNarrativeUniverse(prior?.narrative_universe)) {
    return prior.narrative_universe;
  }
  return next;
}

/** Saved lines only move forward: a state response that started before a lines save
 *  (older lines_revision) must not put the previous sheet back on screen. */
function pickNewerLines(prior, incoming) {
  const next = incoming?.lines;
  if (!next || typeof next !== "object") return { lines: prior?.lines, rev: prior?.lines_revision };
  const pr = Number(prior?.lines_revision);
  const nr = Number(incoming?.lines_revision);
  if (Number.isFinite(pr) && Number.isFinite(nr) && nr < pr && prior?.lines) {
    return { lines: prior.lines, rev: pr };
  }
  return { lines: next, rev: Number.isFinite(nr) ? nr : prior?.lines_revision };
}

function seasonOf(obj) {
  const n = Number(obj?.season_year ?? obj?.season_calendar_year);
  return Number.isFinite(n) && n > 0 ? n : null;
}

/** Playoff bracket/results are season-scoped: drop anything stamped for another
 *  season, and never let a response that omits them keep last year's copy. */
function mergePlayoffFields(merged, prior, incoming) {
  const curSeason = seasonOf(incoming) ?? seasonOf(prior);
  const seasonChanged = seasonOf(incoming) != null && seasonOf(prior) != null && seasonOf(incoming) !== seasonOf(prior);
  for (const key of ["playoff_live", "playoff_payload"]) {
    let val;
    if (Object.prototype.hasOwnProperty.call(incoming, key)) val = incoming[key];
    else val = seasonChanged ? null : prior[key];
    const sy = seasonOf(val);
    if (val && curSeason != null && sy != null && sy !== curSeason) val = null;
    merged[key] = val ?? (key === "playoff_payload" ? {} : null);
  }
  return merged;
}

function mergeFranchisePayload(prev, incoming) {
  if (!incoming || typeof incoming !== "object") return prev;
  const prior = prev && typeof prev === "object" ? prev : {};
  if (leanStateIdentity(prior, incoming) && seasonOf(prior) === seasonOf(incoming)) {
    const merged = {
      ...prior,
      trade_demand_crisis: incoming.trade_demand_crisis ?? prior.trade_demand_crisis,
      pending_decisions: incoming.pending_decisions ?? prior.pending_decisions,
      retirement_talks: incoming.retirement_talks ?? prior.retirement_talks,
      pendingDecisions: incoming.pendingDecisions ?? prior.pendingDecisions,
      pending_ui_popups: incoming.pending_ui_popups ?? prior.pending_ui_popups,
      narrative_summary: incoming.narrative_summary ?? prior.narrative_summary,
      storyline_events: Array.isArray(incoming.storyline_events)
        ? incoming.storyline_events
        : prior.storyline_events,
      active_storylines: incoming.active_storylines ?? prior.active_storylines,
      storyline_choices: incoming.storyline_choices ?? prior.storyline_choices,
      flags: incoming.flags ?? prior.flags,
    };
    if (incoming.lines && typeof incoming.lines === "object") {
      const pick = pickNewerLines(prior, incoming);
      merged.lines = pick.lines;
      merged.lines_revision = pick.rev;
    }
    return mergePlayoffFields(applyLeanProgressFields(merged, incoming), prior, incoming);
  }
  const prospectRevChanged =
    incoming?.prospect_revision != null && incoming.prospect_revision !== prior.prospect_revision;
  const calendarChanged =
    incoming?.franchise_today_iso != null && incoming.franchise_today_iso !== prior.franchise_today_iso;
  const cursorChanged =
    incoming?.calendar_cursor != null && incoming.calendar_cursor !== prior.calendar_cursor;
  const scoutingChanged =
    incoming?.scouting_as_of_iso != null && incoming.scouting_as_of_iso !== prior.scouting_as_of_iso;
  const draftStale = prospectRevChanged || calendarChanged || cursorChanged || scoutingChanged;
  return mergePlayoffFields({
    ...prior,
    ...incoming,
    roster: incoming?.roster ?? prior.roster,
    lines: pickNewerLines(prior, incoming).lines,
    lines_revision: pickNewerLines(prior, incoming).rev,
    roster_browser: incoming?.roster_browser ?? prior.roster_browser,
    draft_class_rankings: incoming?.draft_class_rankings ?? (draftStale ? undefined : prior.draft_class_rankings),
    draft_class_hud: incoming?.draft_class_hud ?? (draftStale ? undefined : prior.draft_class_hud),
    offseason_stage: incoming.offseason_stage ?? prior.offseason_stage,
    draft: incoming.draft ?? prior.draft,
    draft_state: incoming.draft_state ?? prior.draft_state,
    narrative_universe: mergeNarrativeUniverse(prior, incoming),
  }, prior, incoming);
}

const TICKER_CAT = { trade_calls: "Trade call", trade_wire: "Trade", waivers: "Waivers", injuries: "Injury", contracts: "Contract",
  milestones: "Milestone", games: "Game", storylines: "News" };

/** Alerts set to "Ticker" in Franchise Command scroll here instead of popping up. */
function AlertTicker({ franchiseState }) {
  const items = Array.isArray(franchiseState?.notification_ticker) ? franchiseState.notification_ticker : [];
  const [hiddenUpTo, setHiddenUpTo] = useState("");
  const last = items.length ? String(items[items.length - 1].id || items.length) : "";
  if (!items.length || hiddenUpTo === last) return null;
  const recent = items.slice(-12).reverse();
  return (
    <div className="nt-ticker" role="marquee" aria-label="League ticker">
      <span className="nt-ticker__tag">Ticker</span>
      <div className="nt-ticker__track">
        <div className="nt-ticker__run" style={{ "--nt-dur": `${Math.max(25, recent.length * 9)}s` }}>
          {recent.map((t) => (
            <span key={t.id} className="nt-ticker__item"><b>{TICKER_CAT[t.cat] || t.source || "News"}</b>{t.headline}</span>
          ))}
        </div>
      </div>
      <button type="button" className="nt-ticker__x" onClick={() => setHiddenUpTo(last)} aria-label="Hide ticker until something new">✕</button>
    </div>
  );
}

function BreakingNewsLayer({ franchiseState, screen, setScreen }) {
  const sessionId = String(franchiseState?.session_id || getFranchiseSessionId() || "anon");
  const [dismissedBreaking, setDismissedBreaking] = useState(() =>
    readDismissedBreakingKeys(sessionId)
  );
  const alerts = Array.isArray(franchiseState?.narrative_universe?.breaking_alerts)
    ? franchiseState.narrative_universe.breaking_alerts
    : Array.isArray(franchiseState?.narrative_summary?.breaking_alerts)
      ? franchiseState.narrative_summary.breaking_alerts
      : [];
  const pending = activeBreakingAlerts(alerts, dismissedBreaking);
  const active = pending[0] || null;

  useEffect(() => {
    setDismissedBreaking(readDismissedBreakingKeys(sessionId));
  }, [sessionId]);

  const dismissAlerts = useCallback(
    (list) => {
      const batch = Array.isArray(list) ? list : [];
      if (!batch.length) return;
      setDismissedBreaking((prev) => {
        const next = new Set(prev);
        batch.forEach((alert) => {
          const key = breakingAlertKey(alert);
          if (key) next.add(key);
        });
        writeDismissedBreakingKeys(sessionId, next);
        return next;
      });
    },
    [sessionId]
  );

  useEffect(() => {
    if (!active?.level || screen === SCREENS.STORYLINES) return;
    playGlobalBreakingSting(active.level);
  }, [active?.storyline_id, active?.headline, active?.level, screen]);

  // The card covers part of the screen, so it steps aside on its own until there is newer news.
  const activeKey = active ? String(active.storyline_id || active.headline || "") : "";
  const [restingKey, setRestingKey] = useState("");
  const [cardHovered, setCardHovered] = useState(false);
  useEffect(() => {
    if (!activeKey || cardHovered || screen === SCREENS.STORYLINES) return undefined;
    const t = setTimeout(() => setRestingKey(activeKey), 12000);
    return () => clearTimeout(t);
  }, [activeKey, cardHovered, screen]);

  if (!active || restingKey === activeKey || screen === SCREENS.STORYLINES || screen === SCREENS.SETUP || !franchiseState) return null;

  return (
    <div
      className="nhl-breaking-global"
      role="status"
      onMouseEnter={() => setCardHovered(true)}
      onMouseLeave={() => setCardHovered(false)}
      style={{
        position: "fixed",
        top: 12,
        right: 12,
        zIndex: 11000,
        width: "min(360px, calc(100vw - 24px))",
        border: "1px solid rgba(255, 96, 109, 0.55)",
        borderTop: "3px solid #ff606d",
        background: "linear-gradient(180deg, rgba(40, 8, 12, 0.98), rgba(9, 25, 38, 0.98))",
        padding: "12px 14px",
        boxShadow: "0 12px 32px rgba(0,0,0,.4)",
      }}
    >
      <p style={{ margin: "0 0 4px", fontSize: 11, fontWeight: 900, letterSpacing: ".12em", textTransform: "uppercase", color: "#ff606d" }}>
        Breaking news{pending.length > 1 ? `, ${pending.length - 1} more` : ""}
      </p>
      <strong style={{ display: "block", fontSize: 13, lineHeight: 1.35, marginBottom: 8 }}>
        {String(active.headline || "Major league development")}
      </strong>
      <div style={{ display: "flex", gap: 8 }}>
        <button
          type="button"
          onClick={() => {
            dismissAlerts(pending);
            setScreen?.(SCREENS.STORYLINES);
          }}
          style={{
            border: "1px solid rgba(73, 231, 240, 0.5)",
            borderRadius: 6,
            background: "rgba(19, 216, 231, 0.18)",
            color: "#13d8e7",
            padding: "6px 10px",
            fontSize: 11,
            fontWeight: 800,
            cursor: "pointer",
          }}
        >
          Read the news
        </button>
        <button
          type="button"
          onClick={() => dismissAlerts(pending)}
          style={{
            border: "1px solid rgba(156, 218, 236, 0.2)",
            borderRadius: 6,
            background: "transparent",
            color: "#e9f7fb",
            padding: "6px 10px",
            fontSize: 11,
            fontWeight: 800,
            cursor: "pointer",
          }}
        >
          Dismiss{pending.length > 1 ? " all" : ""}
        </button>
      </div>
    </div>
  );
}

export function GameUIProvider({ children }) {
  const [screen, setScreenState] = useState(() =>
    getFranchiseSessionId() && isInGame() ? SCREENS.HUB : SCREENS.MENU
  );
  const screenRef = useRef(screen);
  const navGuardRef = useRef(null);
  const setNavGuard = useCallback((fn) => {
    navGuardRef.current = typeof fn === "function" ? fn : null;
  }, []);
  // Set once openScreenAfterSim exists: opening the Trade Desk mid-sim stops the sim first.
  const simDeferRef = useRef(null);
  // Remaining days of a bulk sim that paused for an alert (Continue on the last alert resumes it).
  const simResumeRef = useRef(null);
  // Bumped whenever a pending resume is cancelled, so a resume already scheduled with
  // setTimeout is dropped too.
  const simResumeTokenRef = useRef(0);
  const setScreen = useCallback((next) => {
    const to = typeof next === "function" ? next(screenRef.current) : next;
    const from = screenRef.current;
    // Entering the Trade Desk ends a paused bulk sim for good: it must not resume behind the desk.
    if (to === SCREENS.TRADE) {
      simResumeRef.current = null;
      simResumeTokenRef.current += 1;
    }
    if (to !== from && to === SCREENS.TRADE && simDeferRef.current && simDeferRef.current(to)) return;
    if (to !== from && navGuardRef.current) {
      try {
        if (navGuardRef.current(to, from) === false) return;
      } catch {
        /* guard errors never trap the user */
      }
    }
    if (to !== from) {
      markNavigation(from, to);
    }
    screenRef.current = to;
    setScreenState(to);
  }, []);
  const [hubMenuIndex, setHubMenuIndex] = useState(1);
  const [rosterRowIndex, setRosterRowIndex] = useState(0);
  const [setupTeamIndex, setSetupTeamIndex] = useState(-1);
  const [setupGamesPerTeam, setSetupGamesPerTeam] = useState(84);
  const [capLedgerTab, setCapLedgerTab] = useState("contracts");
  const [statsCentralTab, setStatsCentralTab] = useState("overview");
  const [commandPlaceholder, setCommandPlaceholder] = useState(null);

  const [teams, setTeams] = useState([]);
  const teamsRef = useRef(teams);
  teamsRef.current = teams;
  const [teamsLoading, setTeamsLoading] = useState(false);
  const [gmName, setGmName] = useState("");
  const [playerUniverse, setPlayerUniverse] = useState("generated");
  const [injuriesEnabled, setInjuriesEnabledState] = useState(readInjuriesPref);
  const [fantasyDraft, setFantasyDraft] = useState(false);
  const [newClub, setNewClub] = useState(null);
  const [challenge, setChallenge] = useState(null);
  const [franchiseState, setFranchiseState] = useState(() => {
    if (!getFranchiseSessionId()) return null;
    const snap = readFranchiseHubSnapshot();
    return snap && typeof snap === "object" ? snap : null;
  });
  const [, setClubLook] = useState(0);
  useEffect(() => {
    syncClubPresentation(franchiseState?.franchise_identity);
    syncLeagueIdentities(franchiseState?.league_identities);
    const bump = () => setClubLook((n) => n + 1);
    window.addEventListener("club-presentation", bump);
    return () => window.removeEventListener("club-presentation", bump);
  }, [franchiseState?.franchise_identity, franchiseState?.league_identities]);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [sessionBootstrapping, setSessionBootstrapping] = useState(() =>
    Boolean(getFranchiseSessionId() && isInGame())
  );
  const [advancing, setAdvancing] = useState(false);
  const [advancingLabel, setAdvancingLabel] = useState("Simulating league day…");
  const [advancingCanStop, setAdvancingCanStop] = useState(false);
  // A screen to open as soon as the running sim finishes (e.g. a trade call clicked mid-sim):
  // the sim stops at the end of the day, then the screen opens with its data ready, instead
  // of landing on a half-loaded screen under the sim overlay.
  const [afterSim, setAfterSim] = useState(null);
  const advancingDepthRef = useRef(0);
  const franchiseStateRef = useRef(null);
  // Dismissed alert ids stay suppressed until the server drops them — otherwise a lean
  // refresh / nhl-franchise-popups race puts the same popup back and buttons feel dead.
  const dismissedPopupIdsRef = useRef(new Set());
  franchiseStateRef.current = franchiseState;
  const advancingSafetyTimerRef = useRef(null);
  const [franchiseEventForceOpen, setFranchiseEventForceOpen] = useState(false);
  const [franchisePhaseTransition, setFranchisePhaseTransition] = useState({
    active: false,
    label: "",
  });
  const franchisePhaseDepthRef = useRef(0);

  const beginFranchisePhaseTransition = useCallback((label = "") => {
    franchisePhaseDepthRef.current += 1;
    setFranchisePhaseTransition({ active: true, label: String(label || "") });
  }, []);

  const endFranchisePhaseTransition = useCallback(() => {
    franchisePhaseDepthRef.current = Math.max(0, franchisePhaseDepthRef.current - 1);
    if (franchisePhaseDepthRef.current === 0) {
      setFranchisePhaseTransition({ active: false, label: "" });
    }
  }, []);

  const beginAdvancing = useCallback((label = "Simulating league day…", opts = {}) => {
    advancingDepthRef.current += 1;
    setAdvancingLabel(label);
    setAdvancingCanStop(Boolean(opts && opts.canStop));
    setAdvancing(true);
    if (advancingSafetyTimerRef.current) {
      clearTimeout(advancingSafetyTimerRef.current);
    }
    advancingSafetyTimerRef.current = setTimeout(() => {
      if (advancingDepthRef.current > 0) {
        advancingDepthRef.current = 0;
        setAdvancing(false);
        if (process.env.NODE_ENV !== "production") {
          console.warn("[GameUI] Cleared stuck advance overlay (safety timeout)");
        }
      }
    }, ADVANCE_SAFETY_MS);
  }, []);

  const endAdvancing = useCallback(() => {
    advancingDepthRef.current = Math.max(0, advancingDepthRef.current - 1);
    if (advancingDepthRef.current === 0) {
      if (advancingSafetyTimerRef.current) {
        clearTimeout(advancingSafetyTimerRef.current);
        advancingSafetyTimerRef.current = null;
      }
      setAdvancing(false);
      setAdvancingCanStop(false);
    }
  }, []);

  const openScreenAfterSim = useCallback(async (next, reason = "Stopping after today's games…") => {
    if (!advancingDepthRef.current) {
      setScreen(next);
      return;
    }
    setAfterSim({ screen: next, reason });
    try {
      await stopFranchiseAdvance();
    } catch {
      /* the sim still ends on its own; the screen opens when it does */
    }
  }, [setScreen]);

  simDeferRef.current = (to) => {
    if (!advancingDepthRef.current) return false;
    openScreenAfterSim(to, "Stopping after today's games to open the Trade Desk…");
    return true;
  };

  useEffect(() => {
    if (advancing || !afterSim) return;
    const next = afterSim.screen;
    setAfterSim(null);
    setScreen(next);
  }, [advancing, afterSim, setScreen]);


  useEffect(() => {
    const resetIfIdle = () => {
      if (advancingDepthRef.current === 0) {
        setAdvancing(false);
      }
    };
    window.addEventListener("focus", resetIfIdle);
    document.addEventListener("visibilitychange", resetIfIdle);
    return () => {
      window.removeEventListener("focus", resetIfIdle);
      document.removeEventListener("visibilitychange", resetIfIdle);
      advancingDepthRef.current = 0;
      if (advancingSafetyTimerRef.current) {
        clearTimeout(advancingSafetyTimerRef.current);
      }
    };
  }, []);
  const [worldJuniorsOpen, setWorldJuniorsOpen] = useState(false);
  const [wjcEventSnapshot, setWjcEventSnapshot] = useState(null);
  const [pendingDraftProspectId, setPendingDraftProspectId] = useState(null);
  const [pendingMeetingPlayerId, setPendingMeetingPlayerId] = useState(null);
  const [pendingSocialNav, setPendingSocialNav] = useState(null);
  const [pendingPromiseNav, setPendingPromiseNav] = useState(null);
  const [pendingTradeSeed, setPendingTradeSeed] = useState(null);
  const [hubWarmup, setHubWarmup] = useState(() => ({
    [HUB_WARMUP_STAGES.ENVIRONMENT]: "waiting",
    [HUB_WARMUP_STAGES.CRESTS]: "waiting",
    [HUB_WARMUP_STAGES.OPERATIONS]: "waiting",
  }));
  const hubWarmupRef = useRef({ started: new Set(), promises: [] });
  const narrativeHydratedRef = useRef(false);

  useEffect(() => {
    narrativeHydratedRef.current = false;
  }, [franchiseState?.session_id]);


  const expireFranchiseSession = useCallback(() => {
    clearFranchiseSession();
    resetFranchiseStateCache();
    dismissedPopupIdsRef.current.clear();
    setFranchiseState(null);
    setScreen(SCREENS.MENU);
    // Silently return to the main menu — no expired-session banner.
    setError(null);
  }, []);

  const handleFranchiseApiError = useCallback(
    (e, { rethrow = false } = {}) => {
      if (isExpiredFranchiseSessionError(e)) {
        expireFranchiseSession(formatFranchiseApiError(e));
        if (rethrow) throw e;
        return true;
      }
      setError(formatFranchiseApiError(e));
      if (rethrow) throw e;
      return false;
    },
    [expireFranchiseSession]
  );

  const scrubDismissedPopups = useCallback((list) => {
    const dismissed = dismissedPopupIdsRef.current;
    if (!Array.isArray(list)) return list || [];
    if (!dismissed.size) return list;
    const kept = [];
    const alive = new Set();
    for (const pop of list) {
      const id = String(pop?.id || pop?.popup_id || "").trim();
      if (id && dismissed.has(id)) continue;
      kept.push(pop);
      if (id) alive.add(id);
    }
    // Server no longer has these — safe to forget.
    for (const id of [...dismissed]) {
      if (!alive.has(id) && !list.some((p) => String(p?.id || p?.popup_id || "").trim() === id)) {
        // Still in dismissed but absent from this payload: leave them suppressed so a
        // half-updated lean payload cannot resurrect them mid-dismiss.
      }
    }
    return kept;
  }, []);

  const rememberDismissedPopups = useCallback((ids) => {
    const bucket = dismissedPopupIdsRef.current;
    (Array.isArray(ids) ? ids : []).forEach((raw) => {
      const id = String(raw || "").trim();
      if (id && !id.startsWith("__drop_first__:")) bucket.add(id);
    });
  }, []);

  const refreshFranchise = useCallback(async ({ crisisTick = false, quiet = false } = {}) => {
    if (!getFranchiseSessionId()) return;
    if (!quiet) setError(null);
    const t0 = performance.now();
    try {
      const s = await getFranchiseState({ crisisTick });
      // Authoritative lean state always wins for identity fields that can change
      // with backend code (roster contracts, lines, morale, etc.).
      setFranchiseState((prev) => {
        if (!prev || typeof prev !== "object") {
          const fresh = s && typeof s === "object"
            ? { ...s, pending_ui_popups: scrubDismissedPopups(s.pending_ui_popups) }
            : s;
          writeFranchiseHubSnapshot(fresh);
          return fresh;
        }
        const merged = mergeFranchisePayload(prev, s);
        if (merged && typeof merged === "object") {
          merged.pending_ui_popups = scrubDismissedPopups(merged.pending_ui_popups);
        }
        writeFranchiseHubSnapshot(merged);
        return merged;
      });
      perfRecord("ui.refresh_franchise", performance.now() - t0);
    } catch (e) {
      perfRecord("ui.refresh_franchise", performance.now() - t0, { error: true });
      if (handleFranchiseApiError(e)) return;
    }
  }, [handleFranchiseApiError, scrubDismissedPopups]);

  useEffect(() => {
    if (!franchiseState?.trade_demand_crisis) return undefined;
    const tick = async () => {
      if (typeof document !== "undefined" && document.visibilityState !== "visible") return;
      try {
        const res = await getFranchiseCrisis();
        if (res?.trade_demand_crisis !== undefined) {
          setFranchiseState((prev) =>
            prev ? { ...prev, trade_demand_crisis: res.trade_demand_crisis } : prev
          );
        }
      } catch {
        // Ignore transient crisis poll failures.
      }
    };
    tick();
    const timer = setInterval(tick, 2000);
    const onVisibility = () => {
      if (document.visibilityState === "visible") tick();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [franchiseState?.trade_demand_crisis?.demand_id]);

  useEffect(() => {
    if (!franchiseState?.team && franchiseState?.stats_revision == null) return undefined;
    const timer = window.setTimeout(() => {
      prefetchStatsCentral(franchiseState?.stats_revision ?? null).catch(() => {});
    }, 250);
    return () => window.clearTimeout(timer);
  }, [franchiseState?.stats_revision, franchiseState?.session_id]);

  const mergeFranchiseState = useCallback((nextState) => {
    if (!nextState || typeof nextState !== "object") return;
    setFranchiseState((prev) => {
      const merged = mergeFranchisePayload(prev, nextState);
      if (merged && typeof merged === "object") {
        merged.pending_ui_popups = scrubDismissedPopups(merged.pending_ui_popups);
      }
      writeFranchiseHubSnapshot(merged);
      return merged;
    });
  }, [scrubDismissedPopups]);

  const hydrateFranchiseNarrative = useCallback(async (options = {}) => {
    const force = options?.force === true;
    if (!getFranchiseSessionId()) return null;
    if (!force && narrativeHydratedRef.current) return null;
    narrativeHydratedRef.current = true;
    try {
      const data = await getFranchiseNarrative();
      setFranchiseState((prev) => {
        if (!prev) return prev;
        const merged = {
          ...prev,
          narrative_revision: data?.narrative_revision ?? prev.narrative_revision,
          narrative_universe: data?.narrative_universe ?? prev.narrative_universe,
        };
        writeFranchiseHubSnapshot(merged);
        return merged;
      });
      return data;
    } catch (e) {
      narrativeHydratedRef.current = false;
      handleFranchiseApiError(e);
      return null;
    }
  }, [handleFranchiseApiError]);

  const hydrateFranchiseHeavyState = useCallback(
    async ({
      includeRosterBrowser = true,
      includeDraftClassRankings = true,
      includeDraftClassHud = true,
      includeNhlCalendarFull = false,
      forceRosterBrowser = false,
    } = {}) => {
      if (!getFranchiseSessionId()) return null;
      const prev = franchiseStateRef.current;
      let skipRoster = false;
      let skipDraft = false;
      let skipCalendar = false;
      if (includeRosterBrowser && prev?.roster_browser && !forceRosterBrowser) skipRoster = true;
      if (includeDraftClassRankings && prev?.draft_class_rankings) {
        const boardRev = Number(
          prev.draft_class_rankings.prospect_revision ?? prev.draft_class_rankings.revision ?? NaN
        );
        const liveRev = Number(prev.prospect_revision ?? NaN);
        const boardIso = String(prev.draft_class_rankings.scouting_as_of_iso || prev.draft_class_rankings.stats_as_of_iso || "");
        const liveIso = String(
          prev.scouting_as_of_iso
          || prev.franchise_today_iso
          || prev.nhl_today?.iso
          || ""
        );
        const boardCursor = Number(prev.draft_class_rankings.calendar_cursor ?? NaN);
        const liveCursor = Number(prev.calendar_cursor ?? NaN);
        const hudIso = String(prev.draft_class_hud?.scouting_as_of_iso || prev.draft_class_hud?.franchise_today_iso || "");
        const revMatch = Number.isFinite(boardRev) && Number.isFinite(liveRev) && boardRev === liveRev;
        const isoMatch = !boardIso || !liveIso || boardIso === liveIso;
        const cursorMatch =
          !Number.isFinite(boardCursor) ||
          !Number.isFinite(liveCursor) ||
          boardCursor === liveCursor;
        const hudMatch = !hudIso || !liveIso || hudIso === liveIso || hudIso === String(prev.scouting_as_of_iso || "");
        const boardEmpty = !(
          Array.isArray(prev.draft_class_rankings.entries) && prev.draft_class_rankings.entries.length
        );
        skipDraft = revMatch && isoMatch && cursorMatch && hudMatch && !boardEmpty;
      }
      if (includeNhlCalendarFull && prev?.nhl_calendar_full_complete === true && Array.isArray(prev?.nhl_calendar_full) && prev.nhl_calendar_full.length > 0) {
        skipCalendar = true;
      }
      const needRoster = includeRosterBrowser && !skipRoster;
      const needDraft = (includeDraftClassRankings || includeDraftClassHud) && !skipDraft;
      const needCalendar = includeNhlCalendarFull && !skipCalendar;
      if (!needRoster && !needDraft && !needCalendar) return null;
      try {
        const heavy = await getFranchiseStateHeavy({
          includeRosterBrowser: needRoster,
          includeDraftClassRankings: needDraft && includeDraftClassRankings,
          includeDraftClassHud: needDraft && includeDraftClassHud,
          includeNhlCalendarFull: needCalendar,
        });
        setFranchiseState((prev) => {
          const merged = { ...(prev || {}), ...(heavy || {}) };
          writeFranchiseHubSnapshot(merged);
          return merged;
        });
        return heavy;
      } catch (e) {
        if (handleFranchiseApiError(e)) return null;
        return null;
      }
    },
    [handleFranchiseApiError]
  );

  // A signing, a trade or a move changes who is on a club: fetch the rosters again at once,
  // instead of showing the old list until the next day is simulated.
  useEffect(() => {
    let timer = 0;
    const reload = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        hydrateFranchiseHeavyState({ includeRosterBrowser: true, forceRosterBrowser: true, includeDraftClassRankings: false, includeDraftClassHud: false });
      }, 150);
    };
    window.addEventListener("nhl-roster-changed", reload);
    return () => { window.clearTimeout(timer); window.removeEventListener("nhl-roster-changed", reload); };
  }, [hydrateFranchiseHeavyState]);

  /*
    After a sim the backend rebuilds the Rosters / Lines / Trade Hub payloads in the
    background. Pull them once the calendar has settled, so those screens open on
    today's data instead of showing yesterday's and catching up a few seconds later.
  */
  /*
    Training camp must always be seen. Whatever got the save to the camp stage (Generate
    Next Season, sim to season start, a stage continue, a reload), open the camp event
    once per season, even if an earlier offseason screen was dismissed.
  */
  const campShownRef = useRef("");
  useEffect(() => {
    const stage = String(franchiseState?.offseason_stage || "").toLowerCase();
    if (stage !== "next_season_reveal") return;
    const key = `${franchiseState?.session_id || ""}|${franchiseState?.season_calendar_year ?? ""}`;
    let seen = campShownRef.current === key;
    try {
      seen = seen || window.sessionStorage.getItem(`camp-shown:${key}`) === "1";
    } catch (e) {
      /* storage unavailable: the ref still guards this tab */
    }
    if (seen) return;
    campShownRef.current = key;
    try {
      window.sessionStorage.setItem(`camp-shown:${key}`, "1");
    } catch (e) {
      /* ignore */
    }
    setFranchiseEventForceOpen(true);
  }, [franchiseState?.offseason_stage, franchiseState?.session_id, franchiseState?.season_calendar_year, setFranchiseEventForceOpen]);

  const screenPrefetchKeyRef = useRef("");
  useEffect(() => {
    const sid = franchiseState?.session_id;
    if (!sid) return undefined;
    const key = `${sid}|${franchiseState?.calendar_cursor ?? ""}|${franchiseState?.offseason_stage ?? ""}|${franchiseState?.season_calendar_year ?? ""}`;
    const prior = screenPrefetchKeyRef.current;
    if (prior === key) return undefined;
    const timer = window.setTimeout(() => {
      screenPrefetchKeyRef.current = key;
      prefetchTradeAssets(key).catch(() => null);
      const prefetchDraftBoard = () => hydrateFranchiseHeavyState({
        includeRosterBrowser: false,
        includeDraftClassRankings: true,
        includeDraftClassHud: true,
      });
      // First load already hydrates the roster browser; only a day change makes it stale.
      if (prior && prior.split("|")[0] === sid) {
        hydrateFranchiseHeavyState({
          includeRosterBrowser: true,
          forceRosterBrowser: true,
          includeDraftClassRankings: false,
          includeDraftClassHud: false,
        }).then(() => prefetchDraftBoard()).catch(() => null);
      } else {
        prefetchDraftBoard().catch(() => null);
      }
    }, 1500);
    return () => window.clearTimeout(timer);
  }, [
    franchiseState?.session_id,
    franchiseState?.calendar_cursor,
    franchiseState?.offseason_stage,
    franchiseState?.season_calendar_year,
    hydrateFranchiseHeavyState,
  ]);

  useEffect(() => {
    let cancelled = false;

    (async () => {
      const sid = getFranchiseSessionId();
      if (!sid || !isInGame()) {
        if (!cancelled) setSessionBootstrapping(false);   // the main menu is up: it opens the franchise
        return;
      }

      setSessionBootstrapping(true);
      const backendRestarted = await syncFranchiseSessionWithBackend();
      if (cancelled) return;

      if (backendRestarted || !getFranchiseSessionId()) {
        clearFranchiseSession();
        resetFranchiseStateCache();
        setFranchiseState(null);
        setScreen(SCREENS.MENU);
        setError(null);
        setSessionBootstrapping(false);
        return;
      }

      setScreen(SCREENS.HUB);
      try {
        await refreshFranchise();
      } finally {
        if (!cancelled) setSessionBootstrapping(false);
      }
      // The hub only needs the lean state; the roster browser (seconds of backend work on a
      // single-threaded API) loads once the hub has settled so it doesn't queue the hub's calls.
      const whenIdle = window.requestIdleCallback || ((cb) => window.setTimeout(cb, 1500));
      whenIdle(
        () => {
          if (cancelled) return;
          hydrateFranchiseHeavyState({
            includeRosterBrowser: true,
            includeDraftClassRankings: false,
            includeDraftClassHud: false,
          }).then(() => {
            if (cancelled) return null;
            return hydrateFranchiseHeavyState({
              includeRosterBrowser: false,
              includeDraftClassRankings: true,
              includeDraftClassHud: true,
            });
          }).catch(() => null);
        },
        { timeout: 5000 }
      );
    })();

    const onBackendChanged = () => {
      (async () => {
        if (!getFranchiseSessionId() || !isInGame()) return;
        const alive = await pingFranchiseSession();
        if (!alive) expireFranchiseSession();
      })();
    };
    window.addEventListener("nhl-franchise-backend-changed", onBackendChanged);
    const onFreshPopups = (ev) => {
      const incoming = Array.isArray(ev?.detail) ? ev.detail : null;
      if (!incoming) return;
      setFranchiseState((prev) =>
        prev ? { ...prev, pending_ui_popups: scrubDismissedPopups(incoming) } : prev
      );
    };
    window.addEventListener("nhl-franchise-popups", onFreshPopups);

    return () => {
      cancelled = true;
      window.removeEventListener("nhl-franchise-backend-changed", onBackendChanged);
      window.removeEventListener("nhl-franchise-popups", onFreshPopups);
    };
  }, [refreshFranchise, expireFranchiseSession, hydrateFranchiseHeavyState, scrubDismissedPopups]);

  const loadTeams = useCallback(async () => {
    const fallback = buildDefaultFranchiseTeamList();
    if (!teamsRef.current.length) {
      setTeams(fallback);
    }
    setTeamsLoading(true);
    try {
      await resolveApiBaseUrl();
      const t = await listTeams();
      const list = Array.isArray(t) && t.length > 0 ? t : fallback;
      const current = teamsRef.current.length ? teamsRef.current : fallback;
      if (!sameTeamRoster(current, list)) {
        setSetupTeamIndex((index) => remapTeamIndex(current, index, list));
        setTeams(list);
      }
    } catch (e) {
      console.warn(
        "Franchise teams API unavailable; using local 32-club list.",
        e
      );
    } finally {
      setTeamsLoading(false);
    }
  }, []);

  const setInjuriesEnabled = useCallback((enabled) => {
    const next = Boolean(enabled);
    setInjuriesEnabledState(next);
    try {
      localStorage.setItem(INJURIES_STORAGE_KEY, String(next));
    } catch {
      /* ignore */
    }
  }, []);

  const markHubWarmup = useCallback((stage, status) => {
    setHubWarmup((current) =>
      current[stage] === status ? current : { ...current, [stage]: status }
    );
  }, []);

  const primeHubAssets = useCallback(
    (stage) => {
      const store = hubWarmupRef.current;
      if (!stage || store.started.has(stage)) return;

      let job = null;

      if (stage === HUB_WARMUP_STAGES.ENVIRONMENT) {
        job = Promise.all([
          prefetchImage(hubWallTextureSrc),
          prefetchResource(officeFontBold),
        ]);
      } else if (stage === HUB_WARMUP_STAGES.CRESTS) {
        const roster = teams.length ? teams : buildDefaultFranchiseTeamList();
        const crests = Array.from(
          new Set(
            roster
              .map((club) => resolveFranchiseTeamLogo(club, club?.name))
              .filter(Boolean)
          )
        );
        job = prefetchImagesBatched(crests);
      } else if (stage === HUB_WARMUP_STAGES.OPERATIONS) {
        /*
          Records can only be pulled once a session exists. Before that this
          stage stays queued rather than reporting itself finished, so the
          real hydration still happens when the franchise actually starts.
        */
        if (!getFranchiseSessionId()) {
          return;
        }
        // Roster browser first so the hub can appear. The draft board warms after
        // that, off the hub-ready path, so Draft Class opens from cache.
        job = hydrateFranchiseHeavyState({
          includeRosterBrowser: true,
          includeDraftClassRankings: false,
          includeDraftClassHud: false,
        });
        Promise.resolve(job).then(() => hydrateFranchiseHeavyState({
          includeRosterBrowser: false,
          includeDraftClassRankings: true,
          includeDraftClassHud: true,
        })).catch(() => null);
      }

      if (!job) {
        return;
      }

      store.started.add(stage);
      markHubWarmup(stage, "loading");

      store.promises.push(
        Promise.resolve(job)
          .catch(() => null)
          .then(() => {
            markHubWarmup(stage, "ready");
          })
      );
    },
    [markHubWarmup, teams, hydrateFranchiseHeavyState]
  );

  const awaitHubReady = useCallback(async () => {
    const store = hubWarmupRef.current;
    // Drain repeatedly: a warm-up stage may queue another while it settles.
    for (let pass = 0; pass < 4; pass += 1) {
      const pending = store.promises.slice();
      if (!pending.length) break;
      await Promise.allSettled(pending);
      if (store.promises.length === pending.length) break;
    }
  }, []);

  const beginFranchise = useCallback(async () => {
    if (!teams.length) {
      const message = "No team selected. Check that the API is running, then try again.";
      setError(message);
      return { ok: false, error: message };
    }
    const selectedTeam = teams[setupTeamIndex] || (newClub ? teams[0] : null);
    if (!selectedTeam) {
      const message = "Choose a club before opening hockey operations.";
      setError(message);
      return { ok: false, error: message };
    }
    setError(null);
    setLoading(true);
    try {
      await resolveApiBaseUrl({ force: true });
      await resetFranchiseServerSessions();   // autosaves the franchise you leave, so before its id goes
      clearFranchiseSession();
      resetFranchiseStateCache();
      setFranchiseState(null);
      const t = selectedTeam;
      const teamQuery = String(
        t?.team_id ??
          t?.teamId ??
          t?.id ??
          t?.abbr ??
          t?.abbreviation ??
          t?.name ??
          ""
      ).trim();
      if (!teamQuery) {
        throw new Error("No valid team id was found for the selected team.");
      }
      const universe =
        playerUniverse === "real_nhl" ? "real_nhl" : "generated";
      const res = await startFranchise({
        team_query: teamQuery,
        head_coach_name: gmName.trim() || "General Manager",
        coach_archetype: "balanced",
        games_per_team: Number(setupGamesPerTeam) || 84,
        injuries_enabled: injuriesEnabled,
        player_universe: universe,
        fantasy_draft: fantasyDraft && !challenge && !newClub,
        new_club: newClub ? { abbr: newClub.abbr, nickname: newClub.nickname, look: newClub.look } : null,
        challenge: challenge?.id || "",
      });
      const nextSessionId = String(res?.session_id || "").trim();
      let nextState = res?.state ?? res?.franchiseState;
      if (nextState == null && res && typeof res === "object") {
        const looksLikeApiEnvelope =
          Object.prototype.hasOwnProperty.call(res, "session_id") &&
          (Object.prototype.hasOwnProperty.call(res, "ok") ||
            Object.prototype.hasOwnProperty.call(res, "state"));
        if (!looksLikeApiEnvelope) {
          nextState = res;
        }
      }
      if (!nextSessionId) {
        throw new Error("Backend returned no session id.");
      }
      setFranchiseSessionId(nextSessionId);
      markInGame(true);
      if (!nextState || typeof nextState !== "object") {
        // Some backend variants return only session id from /start.
        // In that case, fetch the authoritative state and continue.
        nextState = await getFranchiseState();
      }
      if (!nextState || typeof nextState !== "object") {
        throw new Error("Backend returned no franchise state.");
      }
      setFranchiseState(nextState);
      writeFranchiseHubSnapshot(nextState);
      setHubMenuIndex(1);
      setScreen(SCREENS.HUB);
      // Finish hub warmup in the background — don't keep the loading screen up for it.
      primeHubAssets(HUB_WARMUP_STAGES.ENVIRONMENT);
      primeHubAssets(HUB_WARMUP_STAGES.CRESTS);
      primeHubAssets(HUB_WARMUP_STAGES.OPERATIONS);
      // Do not block the setup → hub transition on roster browser / heavy state warm.
      void awaitHubReady();
      return { ok: true };
    } catch (e) {
      console.error("[beginFranchise]", e);
      const message = formatFranchiseApiError(e);
      setError(message);
      return { ok: false, error: message };
    } finally {
      setLoading(false);
    }
  }, [
    teams,
    setupTeamIndex,
    gmName,
    setupGamesPerTeam,
    fantasyDraft,
    newClub,
    challenge,
    injuriesEnabled,
    playerUniverse,
    primeHubAssets,
    awaitHubReady,
  ]);

  const onAdvanceFranchise = useCallback(
    async ({ mode = "day", count = 1, auto_resolve: autoResolve, target_iso: targetIso = "" } = {}) => {
      if (!franchiseState) return null;
      const phase = String(franchiseState.phase || franchiseState.season_phase || "");
      if (phase === "complete") return null;
      // Free agency: Hub day/week/month advances the living FA market clock.
      if (["post_cup", "offseason"].includes(phase)) {
        const stage = String(franchiseState.offseason_stage || "");
        const faOpen =
          stage === "free_agency" ||
          Boolean(franchiseState.free_agency_open) ||
          String(franchiseState.free_agency_market?.market_status || "") === "open";
        if (!faOpen) return null;
        const faMode = String(mode || "day").toLowerCase();
        const faCount = Math.max(1, Number(count) || 1);
        let days = faCount;
        if (faMode === "week" || faMode === "weeks") days = 7 * faCount;
        else if (faMode === "month" || faMode === "months") days = 30 * faCount;
        else if (faMode === "season") days = 14;
        beginAdvancing("Advancing free agency market…");
        setError(null);
        try {
          const res = await advanceFreeAgencyDay(days);
          if (res?.state) mergeFranchiseState(res.state);
          return res;
        } catch (e) {
          // The market tick may still have finished server-side: resync instead of
          // leaving the hub on pre-sim state (used to need a manual browser refresh).
          await waitForSimIdle({ maxMs: 60000 });
          await refreshFranchise();
          if (!isSimBusyError(e)) handleFranchiseApiError(e);
          return null;
        } finally {
          endAdvancing();
        }
      }
      const m = String(mode || "day").toLowerCase();
      const c = Math.max(1, Number(count) || 1);
      const soloDay = m === "day" && c === 1;
      if (soloDay && !franchiseState?.flags?.can_advance) return null;
      if (m === "to_date" && !/^\d{4}-\d{2}-\d{2}$/.test(String(targetIso || ""))) return null;
      const multiDayBlock =
        m === "days" || m === "games" || m === "next_game" || m === "to_date" || (m === "day" && c > 1);
      const seasonBlock = m === "season";
      const bulkSim = multiDayBlock || seasonBlock;
      const effectiveAuto = autoResolve === undefined ? Boolean(bulkSim) : Boolean(autoResolve);
      beginAdvancing(advancingLabelFor({ mode: m, count: c, targetIso }), { canStop: Boolean(bulkSim) });
      setError(null);
      // A new sim supersedes any sim waiting to resume after a popup.
      simResumeRef.current = null;
      wrapTokenRef.current += 1;
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      const stopWatchdog = controller ? startSimStallWatchdog(controller) : () => {};
      let res = null;
      try {
        if (bulkSim) {
          if (!effectiveAuto && franchiseState?.flags && !franchiseState.flags.can_advance) return null;
          const targetMode =
            m === "next_game"
              ? "next_game"
              : m === "to_date"
                ? "to_date"
                : seasonBlock
                  ? "season"
                  : m === "games"
                    ? "games"
                    : "days";
          const targetCount = seasonBlock ? 1 : c;
          res = await advanceFranchise({
            mode: targetMode,
            count: targetCount,
            auto_resolve: effectiveAuto,
            auto_fill_lines: effectiveAuto,
            ...(targetMode === "to_date" ? { target_iso: String(targetIso) } : {}),
            signal: controller?.signal,
          });
          mergeFranchiseState(res?.state);
        } else {
          res = await advanceFranchise({
            mode: "day",
            count: 1,
            auto_resolve: effectiveAuto,
            auto_fill_lines: effectiveAuto,
            signal: controller?.signal,
          });
          mergeFranchiseState(res?.state);
        }
        const step = res?.step || {};
        if (step.wrapping) catchUpAfterSimRef.current?.();
        const lastStep = step?.bulk ? step.last_step || step : step;
        const status = String(lastStep?.status || step?.status || "").toLowerCase();
        const stopped = String(step?.stopped_reason || lastStep?.reason || "").toLowerCase();
        const completed = step?.bulk ? Number(step?.steps_completed || 0) : status === "ok" ? 1 : 0;
        const pending = (step?.pending_decisions || lastStep?.pending_decisions || [])[0];
        // Something that has to be answered today (an injury that needs a replacement, a request
        // on the desk) stops the sim the same way an alert does, and resumes once it's answered.
        const decisionStop = ["pending_decisions", "injury_decision", "daily_tick_decision", "callup_decision"].includes(stopped);
        const pausedForDesk = step?.bulk && (stopped === "user_action" || stopped === "trade_demand" || decisionStop);
        // Remember what is left of the sim so Continue on the interrupting popup resumes it.
        // Deadline Day uses the same resume path once the war room (or staff handoff) finishes.
        let resumable = false;
        if (step?.bulk && (stopped === "user_action" || stopped === "trade_deadline_day" || decisionStop)) {
          let resume = null;
          if (m === "to_date") resume = { mode: "to_date", count: 1, target_iso: String(targetIso) };
          else if (seasonBlock) resume = { mode: "season", count: 1 };
          else if (m === "next_game") {
            if (completed < Number(step?.target_days || 0)) resume = { mode: "next_game", count: 1 };
          } else if (c - completed > 0) resume = { mode: m === "games" ? "games" : "days", count: c - completed };
          if (resume) {
            const st = res?.state || {};
            simResumeRef.current = {
              ...resume,
              auto_resolve: autoResolve,
              cursor: st.calendar_cursor ?? null,
              iso: st.franchise_today_iso ?? null,
            };
            resumable = true;
          }
        }
        const stalled =
          status === "blocked"
          || (step?.bulk && completed <= 0 && Boolean(stopped) && stopped !== "count" && stopped !== "user_stop" && !decisionStop);
        const stopMessage = step?.bulk ? String(step?.stop_message || "").trim() : "";
        const landedPhase = String(res?.state?.season_phase || res?.state?.phase || "").toLowerCase();
        if (landedPhase === "playoff_ready" || landedPhase === "playoffs") {
          // The bracket is the screen. Don't cover it with "sim paused for an alert".
        } else if (stopped === "trade_deadline_day" || (status === "blocked" && String(lastStep?.reason || "") === "trade_deadline_day")) {
          // The Deadline Day invite takes over; no error banner on top of it.
        } else if (stopMessage && !stalled && !pausedForDesk) {
          // Any other early stop (decision, injury call, storyline, safety limit) used
          // to end the sim silently partway through.
          setError(stopMessage);
        } else if (stalled || pausedForDesk) {
          setError(
            String(
              (stopMessage && resumable ? `${stopMessage} Press Continue on it to keep simming.` : stopMessage)
              || lastStep?.message
              || step?.message
              || pending?.title
              || (pausedForDesk
                ? stopped === "trade_demand"
                  ? "Sim stopped. A player on your team has demanded a trade."
                  : resumable
                    ? "Sim paused for an alert. Press Continue on it to keep simming."
                    : "Sim paused. A player meeting or waiver is waiting on the desk."
                : "Sim stopped. Resolve the alert on the desk, then try again.")
            )
          );
        }
      } catch (e) {
        // Never rethrow — Axios Network Error must not open the React crash overlay.
        // Recover: the sim may have finished (or still be finishing) server-side, so
        // wait for it to go idle, then resync instead of freezing on stale state.
        stopWatchdog();
        await waitForSimIdle({ maxMs: isAbortError(e) ? 20000 : 120000 });
        await refreshFranchise();
        if (isAbortError(e)) {
          setError("The sim response was lost — your franchise has been resynced.");
        } else if (isSimBusyError(e)) {
          setError("Another sim was still finishing, so this one didn't start. Your franchise is up to date. Press sim again.");
        } else {
          handleFranchiseApiError(e);
        }
        return null;
      } finally {
        stopWatchdog();
        endAdvancing();
      }
      return res;
    },
    [franchiseState, handleFranchiseApiError, beginAdvancing, endAdvancing, refreshFranchise]
  );

  // The result of a sim comes back as soon as the games are played. The league's side work
  // (farm games, growth, storylines, calls) lands a second or two later: pick it up then.
  const wrapTokenRef = useRef(0);
  const catchUpAfterSim = useCallback(async () => {
    wrapTokenRef.current += 1;
    const token = wrapTokenRef.current;
    for (let i = 0; i < 80; i += 1) {
      // eslint-disable-next-line no-await-in-loop
      await new Promise((resolve) => setTimeout(resolve, 350));
      if (token !== wrapTokenRef.current) return;
      // eslint-disable-next-line no-await-in-loop
      const p = await getFranchiseAdvanceProgress();
      if (token !== wrapTokenRef.current || p?.active || p?.job_id) return;
      if (!p?.wrapping && !p?.unreachable) {
        await refreshFranchise({ quiet: true });
        return;
      }
    }
  }, [refreshFranchise]);
  const catchUpAfterSimRef = useRef(catchUpAfterSim);
  useEffect(() => {
    catchUpAfterSimRef.current = catchUpAfterSim;
  }, [catchUpAfterSim]);

  const onAdvanceFranchiseRef = useRef(onAdvanceFranchise);
  useEffect(() => {
    onAdvanceFranchiseRef.current = onAdvanceFranchise;
  }, [onAdvanceFranchise]);

  /** Called when the last interrupting popup is dismissed with Continue. */
  const resumeInterruptedSim = useCallback(() => {
    const r = simResumeRef.current;
    simResumeRef.current = null;
    if (!r) return false;
    const st = franchiseState || {};
    // Stale resume (the calendar moved since the stop): drop it.
    if (r.cursor != null && st.calendar_cursor != null && Number(st.calendar_cursor) !== Number(r.cursor)) return false;
    if (r.cursor == null && r.iso && st.franchise_today_iso && st.franchise_today_iso !== r.iso) return false;
    // The GM is on (or heading to) the Trade Desk: the paused sim stays stopped.
    if (screenRef.current === SCREENS.TRADE) return false;
    const { cursor, iso, ...opts } = r;
    const token = simResumeTokenRef.current;
    window.setTimeout(() => {
      // Cancelled in the meantime (e.g. "Load trade" on the call opened the desk right after
      // the alert closed), or the desk is open: do not restart the sim behind it.
      if (token !== simResumeTokenRef.current) return;
      if (screenRef.current === SCREENS.TRADE) return;
      onAdvanceFranchiseRef.current?.(opts);
    }, 300);
    return true;
  }, [franchiseState]);

  const cancelSimResume = useCallback(() => {
    simResumeRef.current = null;
    simResumeTokenRef.current += 1;
  }, []);

  const onAdvanceDay = useCallback(async () => {
    await onAdvanceFranchise({ mode: "day", count: 1, auto_resolve: true });
  }, [onAdvanceFranchise]);

  const onEnterPlayoffs = useCallback(async () => {
    if (!franchiseState) return null;
    beginFranchisePhaseTransition("Entering playoffs…");
    setError(null);
    try {
      const res = await enterPlayoffs();
      if (res?.state) {
        mergeFranchiseState(res.state);
        setFranchiseEventForceOpen(true);
      }
      return res;
    } catch (e) {
      handleFranchiseApiError(e);
      return null;
    } finally {
      endFranchisePhaseTransition();
    }
  }, [
    franchiseState,
    handleFranchiseApiError,
    setFranchiseEventForceOpen,
    beginFranchisePhaseTransition,
    endFranchisePhaseTransition,
  ]);

  const onAdvanceSeasonPhase = useCallback(async (payload = {}) => {
    beginFranchisePhaseTransition("Advancing season…");
    setError(null);
    try {
      const res = await advanceSeasonPhase(payload);
      if (res?.state) mergeFranchiseState(res.state);
      return res;
    } catch (e) {
      handleFranchiseApiError(e);
      return null;
    } finally {
      endFranchisePhaseTransition();
    }
  }, [handleFranchiseApiError, beginFranchisePhaseTransition, endFranchisePhaseTransition]);

  const continueOffseasonLock = useRef(false);
  const onContinueOffseason = useCallback(async () => {
    if (continueOffseasonLock.current) return null;
    continueOffseasonLock.current = true;
    try {
      beginFranchisePhaseTransition("Continuing…");
      setError(null);
      const phaseForContinue = String(
        franchiseState?.phase || franchiseState?.season_phase || ""
      ).toLowerCase();
      const fromStage = String(
        phaseForContinue === "post_cup"
          ? "post_cup"
          : franchiseState?.offseason_stage || ""
      );
      const res = await continueOffseason({ from_stage: fromStage });
      if (res?.state) {
        mergeFranchiseState(res.state);
        const nextPhase = String(res.state.phase || res.state.season_phase || "").toLowerCase();
        // After Enter Preseason, land on the hub — do not reopen last year's
        // awards / playoff cinematic from a stale pending popup.
        if (nextPhase !== "preseason" && nextPhase !== "regular") {
          setFranchiseEventForceOpen(true);
        } else {
          setFranchiseEventForceOpen(false);
        }
      }
      return res;
    } catch (e) {
      handleFranchiseApiError(e);
      return null;
    } finally {
      continueOffseasonLock.current = false;
      endFranchisePhaseTransition();
    }
  }, [
    franchiseState,
    handleFranchiseApiError,
    setFranchiseEventForceOpen,
    beginFranchisePhaseTransition,
    endFranchisePhaseTransition,
  ]);

  const onReopenOffseasonStage = useCallback(
    async (stage = "free_agency") => {
      beginFranchisePhaseTransition("Opening stage…");
      setError(null);
      try {
        const res = await reopenOffseasonStage({ stage });
        if (res?.state) {
          mergeFranchiseState(res.state);
          setFranchiseEventForceOpen(true);
        }
        return res;
      } catch (e) {
        handleFranchiseApiError(e);
        return null;
      } finally {
        endFranchisePhaseTransition();
      }
    },
    [
      handleFranchiseApiError,
      setFranchiseEventForceOpen,
      beginFranchisePhaseTransition,
      endFranchisePhaseTransition,
    ]
  );

  const openFranchiseEvent = useCallback(() => {
    setFranchiseEventForceOpen(true);
  }, [setFranchiseEventForceOpen]);

  const openWorldJuniors = useCallback(() => {
    const state = franchiseState;
    const pops =
      Array.isArray(state?.pending_ui_popups) && state.pending_ui_popups.length
        ? state.pending_ui_popups
        : Array.isArray(state?.pendingUiPopups)
          ? state.pendingUiPopups
          : [];
    const wjcPop = pops.find(
      (pop) => pop && (pop.kind === "wjc_tournament" || pop.wjc_live === true || pop.wjc_phase)
    );
    const resolved = resolveWorldJuniorsPayload(state, wjcPop || null);
    setWjcEventSnapshot(resolved.hasData && resolved.raw ? { ...resolved.raw } : null);
    setWorldJuniorsOpen(true);
  }, [franchiseState]);

  const openDraftClassFromWjc = useCallback(
    (prospectId = null) => {
      if (prospectId) setPendingDraftProspectId(String(prospectId));
      setWorldJuniorsOpen(false);
      setWjcEventSnapshot(null);
      setScreen(SCREENS.DRAFT_CLASS);
    },
    [setScreen]
  );

  const onGenerateNextSeason = useCallback(async () => {
    beginFranchisePhaseTransition("Building next season…");
    setError(null);
    try {
      const res = await generateNextSeason();
      if (res?.state) {
        mergeFranchiseState(res.state);
        const stage = String(res.state.offseason_stage || "").toLowerCase();
        const nextPhase = String(res.state.phase || res.state.season_phase || "").toLowerCase();
        if (stage === "next_season_reveal" || nextPhase === "offseason") {
          setFranchiseEventForceOpen(true);
        } else if (nextPhase === "preseason" || nextPhase === "regular") {
          setFranchiseEventForceOpen(false);
        } else {
          setFranchiseEventForceOpen(true);
        }
      }
      return res;
    } catch (e) {
      handleFranchiseApiError(e);
      return null;
    } finally {
      endFranchisePhaseTransition();
    }
  }, [
    handleFranchiseApiError,
    setFranchiseEventForceOpen,
    beginFranchisePhaseTransition,
    endFranchisePhaseTransition,
  ]);

  const onResolveDecision = useCallback(async (decisionId, choiceId) => {
    setError(null);
    try {
      const res = await submitDecision(decisionId, choiceId);
      mergeFranchiseState(res.state);
      return { ok: true, left: (res.state?.pending_decisions || []).length };
    } catch (e) {
      const message = String(e?.response?.data?.detail || e?.message || "");
      if (/not found\.?$/i.test(message) && /^Decision /.test(message)) {
        // It was answered already and this card was a leftover: catch up and move on.
        await refreshFranchise();
        return { ok: true, left: 0 };
      }
      handleFranchiseApiError(e);
      return { ok: false, message };
    }
  }, [handleFranchiseApiError, refreshFranchise]);

  const onResolveStorylineChoice = useCallback(async (storylineId, choiceId) => {
    setError(null);
    try {
      const res = await submitStorylineChoice(storylineId, choiceId);
      mergeFranchiseState(res.state);
      await hydrateFranchiseNarrative?.({ force: true });
      return res;
    } catch (e) {
      handleFranchiseApiError(e);
      throw e;
    }
  }, [handleFranchiseApiError, hydrateFranchiseNarrative]);

  const onDismissShowcasePopups = useCallback(async (ids) => {
    const rawIds = ids || [];
    const dropFirst = rawIds.some((x) => String(x || "").startsWith("__drop_first__:"));
    const cleanIds = rawIds.map((x) => String(x || "").trim()).filter((x) => x && !x.startsWith("__drop_first__:"));
    if (!cleanIds.length && !dropFirst) return;
    setError(null);
    const drop = new Set(cleanIds);
    setFranchiseState((prev) => {
      if (!prev) return prev;
      let pending = Array.isArray(prev.pending_ui_popups) ? prev.pending_ui_popups : [];
      if (dropFirst && pending.length) {
        const headId = String(pending[0]?.id || pending[0]?.popup_id || "").trim();
        if (headId) drop.add(headId);
        pending = pending.slice(1);
      }
      if (drop.size) {
        rememberDismissedPopups([...drop]);
        pending = pending.filter((p) => !drop.has(String(p?.id || p?.popup_id || "")));
      }
      pending = scrubDismissedPopups(pending);
      const merged = { ...prev, pending_ui_popups: pending };
      writeFranchiseHubSnapshot(merged);
      return merged;
    });
    if (!cleanIds.length || !getFranchiseSessionId()) return;
    try {
      await dismissFranchisePopups(cleanIds);
    } catch (e) {
      handleFranchiseApiError(e);
    }
  }, [handleFranchiseApiError, rememberDismissedPopups, scrubDismissedPopups]);

  const closeWorldJuniors = useCallback(async () => {
    setWorldJuniorsOpen(false);
    setWjcEventSnapshot(null);
    const state = franchiseState;
    const pops =
      Array.isArray(state?.pending_ui_popups) && state.pending_ui_popups.length
        ? state.pending_ui_popups
        : Array.isArray(state?.pendingUiPopups)
          ? state.pendingUiPopups
          : [];
    const wjcPop = pops.find(
      (pop) => pop && (pop.kind === "wjc_tournament" || pop.wjc_live === true || pop.wjc_phase)
    );
    if (wjcPop?.id) {
      try {
        const res = await dismissFranchisePopups([wjcPop.id]);
        if (res?.state) mergeFranchiseState(res.state);
      } catch {
        /* overlay already closed */
      }
    }
  }, [franchiseState]);

  /** Back to the main menu. The franchise is saved first and stays there under Continue. */
  const goMainMenu = useCallback(async ({ save = true } = {}) => {
    simResumeRef.current = null;
    simResumeTokenRef.current += 1;
    if (save && getFranchiseSessionId()) {
      try {
        const { data } = await api.post("/api/franchise/autosave", null, { timeout: 60000 });
        if (!data?.save) throw new Error("busy");
      } catch (e) {
        if (!isExpiredFranchiseSessionError(e)) return { ok: false };   // not saved: stay in the game
      }
    }
    markInGame(false);
    clearFranchiseHubSnapshot();
    resetFranchiseStateCache();
    dismissedPopupIdsRef.current.clear();
    setFranchiseState(null);
    setError(null);
    setScreen(SCREENS.MENU);
    return { ok: true };
  }, [setScreen]);

  const goNewFranchise = useCallback(async () => {
    const { ok } = await goMainMenu();
    if (ok) setScreen(SCREENS.SETUP);
  }, [goMainMenu, setScreen]);
  const [challengeRoom, setChallengeRoom] = useState(false);   // the menu's Challenges button opens the room on the setup sheet

  const openCommandPlaceholder = useCallback((payload) => {
    setCommandPlaceholder({
      title: payload?.title || "Coming Soon",
      subtitle:
        payload?.subtitle || "This feature does not have a dedicated screen yet.",
      description: payload?.description || "",
      targetId: payload?.targetId || payload?.target || "",
    });
    setScreen(SCREENS.PLACEHOLDER);
  }, []);

  const openHubMenu = useCallback(
    (idx) => {
      setHubMenuIndex(idx);
      const item = HUB_MENU[idx];
      if (!item) return;
      if (item.id === "roster") {
        setRosterRowIndex(0);
        setScreen(SCREENS.ROSTER);
      } else if (item.id === "calendar") {
        setScreen(SCREENS.CALENDAR);
      } else if (item.id === "stats") {
        setScreen(SCREENS.STATS);
      } else if (item.id === "ops") {
        setScreen(SCREENS.TRADE);
      } else if (item.id === "draft_class") {
        setScreen(SCREENS.DRAFT_CLASS);
      } else if (item.id === "scouting") {
        setScreen(SCREENS.SCOUTING);
      } else if (item.id === "chemistry") {
        setScreen(SCREENS.CHEMISTRY);
      } else if (item.id === "puckgpt") {
        setScreen(SCREENS.PUCKGPT);
      } else if (item.id === "office") {
        setScreen(SCREENS.HUB);
      } else if (item.id === "settings") {
        setScreen(SCREENS.SETTINGS);
      } else if (item.id === "new") {
        goNewFranchise();
      }
    },
    [goNewFranchise]
  );

  const value = useMemo(
    () => ({
      screen,
      setScreen,
      openScreenAfterSim,
      setNavGuard,
      hubMenuIndex,
      setHubMenuIndex,
      rosterRowIndex,
      setRosterRowIndex,
      setupTeamIndex,
      setSetupTeamIndex,
      setupGamesPerTeam,
      setSetupGamesPerTeam,
      teams,
      teamsLoading,
      loadTeams,
      gmName,
      setGmName,
      playerUniverse,
      setPlayerUniverse,
      injuriesEnabled,
      setInjuriesEnabled,
      fantasyDraft,
      setFantasyDraft,
      newClub,
      setNewClub,
      challenge,
      setChallenge,
      franchiseState,
      setFranchiseState,
      error,
      setError,
      loading,
      sessionBootstrapping,
      advancing,
      refreshFranchise,
      hydrateFranchiseHeavyState,
      hydrateFranchiseNarrative,
      mergeFranchiseState,
      expireFranchiseSession,
      beginFranchise,
      onAdvanceDay,
      onAdvanceFranchise,
      onEnterPlayoffs,
      onAdvanceSeasonPhase,
      onContinueOffseason,
      onReopenOffseasonStage,
      onGenerateNextSeason,
      openFranchiseEvent,
      franchiseEventForceOpen,
      setFranchiseEventForceOpen,
      franchisePhaseTransition,
      beginFranchisePhaseTransition,
      endFranchisePhaseTransition,
      worldJuniorsOpen,
      openWorldJuniors,
      closeWorldJuniors,
      wjcEventSnapshot,
      pendingDraftProspectId,
      setPendingDraftProspectId,
      pendingMeetingPlayerId,
      setPendingMeetingPlayerId,
      pendingSocialNav,
      setPendingSocialNav,
      pendingPromiseNav,
      setPendingPromiseNav,
      pendingTradeSeed,
      setPendingTradeSeed,
      openDraftClassFromWjc,
      onResolveDecision,
      onResolveStorylineChoice,
      onDismissShowcasePopups,
      resumeInterruptedSim,
      cancelSimResume,
      openHubMenu,
      goNewFranchise,
      goMainMenu,
      challengeRoom,
      setChallengeRoom,
      capLedgerTab,
      setCapLedgerTab,
      statsCentralTab,
      setStatsCentralTab,
      commandPlaceholder,
      setCommandPlaceholder,
      openCommandPlaceholder,
      hubWarmup,
      primeHubAssets,
      awaitHubReady,
    }),
    [
      screen,
      openScreenAfterSim,
      setNavGuard,
      hubMenuIndex,
      rosterRowIndex,
      setupTeamIndex,
      setupGamesPerTeam,
      teams,
      teamsLoading,
      loadTeams,
      gmName,
      playerUniverse,
      injuriesEnabled,
      setInjuriesEnabled,
      fantasyDraft,
      setFantasyDraft,
      newClub,
      setNewClub,
      challenge,
      setChallenge,
      franchiseState,
      error,
      loading,
      sessionBootstrapping,
      advancing,
      refreshFranchise,
      hydrateFranchiseHeavyState,
      hydrateFranchiseNarrative,
      mergeFranchiseState,
      expireFranchiseSession,
      beginFranchise,
      onAdvanceDay,
      onAdvanceFranchise,
      onEnterPlayoffs,
      onAdvanceSeasonPhase,
      onContinueOffseason,
      onReopenOffseasonStage,
      onGenerateNextSeason,
      openFranchiseEvent,
      franchiseEventForceOpen,
      setFranchiseEventForceOpen,
      franchisePhaseTransition,
      beginFranchisePhaseTransition,
      endFranchisePhaseTransition,
      worldJuniorsOpen,
      openWorldJuniors,
      closeWorldJuniors,
      wjcEventSnapshot,
      pendingDraftProspectId,
      setPendingDraftProspectId,
      pendingMeetingPlayerId,
      setPendingMeetingPlayerId,
      pendingSocialNav,
      setPendingSocialNav,
      pendingPromiseNav,
      setPendingPromiseNav,
      pendingTradeSeed,
      setPendingTradeSeed,
      openDraftClassFromWjc,
      onResolveDecision,
      onResolveStorylineChoice,
      onDismissShowcasePopups,
      resumeInterruptedSim,
      cancelSimResume,
      openHubMenu,
      goNewFranchise,
      goMainMenu,
      challengeRoom,
      capLedgerTab,
      statsCentralTab,
      commandPlaceholder,
      openCommandPlaceholder,
      hubWarmup,
      primeHubAssets,
      awaitHubReady,
    ]
  );

  return (
    <FranchiseStateContext.Provider value={franchiseState}>
      <GameUIContext.Provider value={value}>
        {children}
      {advancing ? <SimProgress label={advancingLabel} canStop={advancingCanStop} stopReason={afterSim ? afterSim.reason : ""} /> : null}
      <BreakingNewsLayer franchiseState={franchiseState} screen={screen} setScreen={setScreen} />
      <AlertTicker franchiseState={franchiseState} />
      <ShowcasePopupLayer />
      <TradeDemandCrisisOverlay />
      <FranchiseEventLayer />
      {worldJuniorsOpen ? (
        <div className="wjc-event-shell wjc-event-shell--global" role="presentation">
          <React.Suspense fallback={null}>
            <WorldJuniorsEvent
              franchiseState={franchiseState}
              eventData={wjcEventSnapshot}
              onClose={closeWorldJuniors}
              onBackToHub={closeWorldJuniors}
              onSimNextTournamentDay={onAdvanceDay}
              onOpenDraftBoard={openDraftClassFromWjc}
            />
          </React.Suspense>
        </div>
      ) : null}
      </GameUIContext.Provider>
    </FranchiseStateContext.Provider>
  );
}
