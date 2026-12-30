import { bigMoment } from "../components/figure/moments";
import { api, baseURL, getFranchiseSessionId, isNetworkError, isTimeoutError } from "./api";

/** Avoid infinite spinner if backend never responds (axios default timeout is 0 = none). */
const FRANCHISE_START_TIMEOUT_MS = 900_000;
let inflightFranchiseStatePromise = null;
let inflightFranchiseStateSessionId = null;
let inflightFranchiseStateHeavyPromise = null;
let inflightFranchiseStateHeavyKey = null;
let inflightFranchiseNarrativePromise = null;

const prospectProfileCache = new Map();
const inflightProspectProfiles = new Map();

export function resetFranchiseStateCache() {
  inflightFranchiseStatePromise = null;
  inflightFranchiseStateSessionId = null;
  prospectProfileCache.clear();
  inflightProspectProfiles.clear();
}

export async function listTeams() {
  // SimEngine boot on this route can take minutes; cap wait so UI never hangs forever.
  const { data } = await api.get("/api/franchise/teams", { timeout: 300000 });
  return data.teams || [];
}

export async function startFranchise(payload) {
  try {
    const res = await api.post("/api/franchise/start", payload, {
      timeout: FRANCHISE_START_TIMEOUT_MS,
      validateStatus: () => true,
    });
    const data = res.data;
    const status = res.status;
    if (status < 200 || status >= 300) {
      const msg =
        (data && typeof data.message === "string" && data.message) ||
        (data && typeof data.detail === "string" && data.detail) ||
        `Begin Franchise failed: HTTP ${status}`;
      console.error("[startFranchise] HTTP error", status, data);
      throw new Error(msg);
    }
    if (data && data.ok === false) {
      console.error("[startFranchise] backend returned ok:false", data);
      throw new Error(data.message || "Begin Franchise failed");
    }
    return data;
  } catch (e) {
    if (e?.code === "ECONNABORTED") {
      console.error("[startFranchise] timeout", baseURL);
      throw new Error(
        `Begin Franchise timed out after ${Math.round(FRANCHISE_START_TIMEOUT_MS / 60000)} minutes. Check the backend terminal for progress.`
      );
    }
    console.error("[startFranchise] request failed", e);
    throw e;
  }
}

/** Ask the running sim to stop at the next day boundary. Never throws (best effort). */
export async function stopFranchiseAdvance() {
  try {
    const { data } = await api.post("/api/franchise/advance/stop", null, { timeout: 15000 });
    return data;
  } catch (e) {
    return { ok: false, stop_requested: false, error: e?.message || "stop failed" };
  }
}

/** Progress snapshot of the running sim ({ active, done, total, iso, ... }). Never throws. */
export async function getFranchiseAdvanceProgress() {
  try {
    const { data } = await api.get("/api/franchise/advance/progress", { timeout: 8000 });
    return data || { active: false };
  } catch {
    // No answer is not the same as "no sim running".
    return { active: false, unreachable: true };
  }
}

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Ask for a background sim's answer until it is ready. A dropped call or a gateway error
 * (502/503/504) only means "ask again": the sim runs on the server either way.
 */
async function waitForSimResult(jobId, signal) {
  const GIVE_UP_AFTER = 40; // failed calls in a row, about two minutes
  let failed = 0;
  let wait = 120;
  for (;;) {
    if (signal?.aborted) {
      const err = new Error("canceled");
      err.code = "ERR_CANCELED";
      throw err;
    }
    await pause(wait);
    wait = Math.min(1200, wait + 60);
    try {
      const { data } = await api.get("/api/franchise/advance/result", { params: { job_id: jobId }, timeout: 45000 });
      failed = 0;
      if (data?.status !== "running") return data;
    } catch (e) {
      const status = Number(e?.response?.status) || 0;
      const retry = !status || status === 502 || status === 503 || status === 504;
      failed += 1;
      if (!retry || failed >= GIVE_UP_AFTER) throw e;
      await pause(Math.min(4000, 500 * failed));
    }
  }
}

/**
 * A 409 only means "something else holds the sim slot right now" and nothing was simmed, so asking again is safe.
 * It used to end the sim without a word.
 */
export async function retryWhileBusy(run, signal, { tries = 4, waitMs = 1200 } = {}) {
  for (let n = 1; ; n += 1) {
    try {
      return await run();
    } catch (e) {
      if (e?.response?.status !== 409 || n >= tries || signal?.aborted) throw e;
      await pause(waitMs);
    }
  }
}

export const advanceFranchise = (opts = {}) => retryWhileBusy(() => advanceOnce(opts), opts?.signal);

/** @param {{ mode?: string, count?: number, auto_resolve?: boolean, auto_fill_lines?: boolean, target_iso?: string }} [opts] */
async function advanceOnce(opts = {}) {
  const { mode = "day", count = 1, auto_resolve = true, auto_fill_lines = false, target_iso, signal } = opts;
  const m = String(mode || "day").toLowerCase();
  const heavy =
    m === "season" ||
    m === "days" ||
    m === "games" ||
    m === "next_game" ||
    m === "to_date" ||
    (m === "day" && Number(count) > 1) ||
    Number(count) > 1;
  try {
    const { data } = await api.post(
      "/api/franchise/advance",
      {
        mode,
        count,
        auto_resolve,
        auto_fill_lines,
        background: true,
        ...(target_iso ? { target_iso } : {}),
      },
      { timeout: 60000, ...(signal ? { signal } : {}) }
    );
    // An older server answers in one long request; a current one hands back a job.
    if (!data?.job_id) return data;
    return await waitForSimResult(data.job_id, signal);
  } catch (e) {
    if (e?.code === "ERR_CANCELED" || e?.response?.status === 409) throw e;
    if (isTimeoutError(e)) {
      const err = new Error(
        heavy
          ? "Season/bulk advance timed out. The sim may still have finished — refresh Hub, then retry or open Playoffs if the season ended."
          : "Day advance timed out. Retry Advance Day — the backend may still be processing."
      );
      err.code = "ECONNABORTED";
      err.cause = e;
      throw err;
    }
    if (isNetworkError(e)) {
      const err = new Error(
        "Connection dropped during advance (often a backend reload while simming). Check that the API is up, then retry Advance — avoid saving backend files mid-sim."
      );
      err.code = "ERR_NETWORK";
      err.cause = e;
      throw err;
    }
    throw e;
  }
}

export async function enterPlayoffs() {
  const { data } = await api.post("/api/franchise/playoffs/enter");
  return data;
}

export async function playoffSeriesPreview(high, low) {
  const { data } = await api.get("/api/franchise/playoffs/preview", { params: { high, low }, timeout: 20000 });
  return data;
}

export async function playoffAction(action, body = {}) {
  const heavy = ["sim_rest", "finish", "complete", "sim_round"].includes(
    String(action || "").toLowerCase()
  );
  const { data } = await api.post(
    "/api/franchise/playoffs/action",
    {
      action,
      ...body,
    },
    { timeout: heavy ? 300000 : 180000 }
  );
  return data;
}

/** @param {{ target?: string }} [payload] */
export async function advanceSeasonPhase(payload = {}) {
  const { data } = await api.post("/api/franchise/season/advance-phase", payload);
  return data;
}

/** @param {{ stage?: string }} [payload] */
export async function enterOffseasonStage(payload = {}) {
  return continueOffseason(payload);
}

export async function continueOffseason(payload = {}) {
  const { data } = await api.post("/api/franchise/offseason/continue", payload, {
    timeout: 300000,
  });
  return data;
}

/** @param {{ stage?: string }} [payload] */
export async function reopenOffseasonStage(payload = {}) {
  const { data } = await api.post("/api/franchise/offseason/reopen-stage", payload, {
    timeout: 120000,
  });
  return data;
}

export async function getFreeAgencyDesk() {
  const { data } = await api.get("/api/franchise/free-agency/desk", {
    timeout: 120000,
  });
  return data;
}

export async function generateNextSeason() {
  const { data } = await api.post("/api/franchise/next-season/generate");
  return data;
}

/** Board of Governors: meeting, rulebook, franchise values, relocation/expansion. */
export async function getGovernance({ signal } = {}) {
  const { data } = await api.get("/api/franchise/governance", { signal });
  return data;
}

/** @param {{ proposal_id: string, vote: "yes"|"no"|"abstain" }} body */
export async function voteGovernance(body) {
  const { data } = await api.post("/api/franchise/governance/vote", body || {});
  return data;
}

/** @param {{ proposal_id: string, side: "yes"|"no" }} body */
export async function lobbyGovernance(body) {
  const { data } = await api.post("/api/franchise/governance/lobby", body || {});
  return data;
}

/** Expansion draft protection list (7F / 3D / 1G or 8 skaters + 1G). @param {string[]} playerIds */
export async function setExpansionProtection(playerIds, scheme) {
  const body = { player_ids: playerIds || [] };
  if (scheme) body.scheme = scheme;
  const { data } = await api.post("/api/franchise/governance/expansion-protection", body);
  return data;
}

/** League option: hold an expansion vote every N seasons (0 = market-driven only). */
export async function setExpansionSchedule(everyNSeasons) {
  const { data } = await api.post("/api/franchise/governance/expansion-protection", { schedule_every: Number(everyNSeasons) || 0 });
  return data;
}

export async function getProspectRightsDesk() {
  const { data } = await api.get("/api/franchise/prospect-rights/desk");
  return data;
}

export async function searchAllPlayers(q, limit = 40) {
  const { data } = await api.get("/api/franchise/search/players", { params: { q, limit } });
  return data;
}

export async function getPlayerDossierRow(playerId) {
  const { data } = await api.get(`/api/franchise/player/${encodeURIComponent(String(playerId || ""))}/dossier-row`);
  return data;
}

export async function getProspectLedger() {
  const { data } = await api.get("/api/franchise/prospects/stats");
  return data;
}

export async function getPlayoffStats() {
  const { data } = await api.get("/api/franchise/playoffs/stats");
  return data;
}

export async function getAhlLedger(season) {
  const { data } = await api.get("/api/franchise/ahl/ledger", { params: season ? { season } : {} });
  return data;
}

/** Read-only lines for any club. level: "nhl" | "ahl". */
export async function getTeamLinesView(teamId, level = "nhl") {
  const { data } = await api.get("/api/franchise/lines/view", { params: { team_id: teamId, level } });
  return data;
}

/** European leagues hub: selected league view + NHL watch list. */
export async function getEurope(league = "KHL", watch = "signable") {
  const { data } = await api.get("/api/franchise/europe", { params: { league, watch } });
  return data;
}

export async function getEchlLedger(season) {
  const { data } = await api.get("/api/franchise/echl/ledger", { params: season ? { season } : {} });
  return data;
}

/** Stats Central: one European league in the AHL ledger shape. */
/** GM Office: front-office powers (deal desk, negotiation, clauses, intel, org). */
export async function getGmOffice(tab = "deals", teamId = "", playerId = "") {
  const params = { tab };
  if (teamId) params.team_id = teamId;
  if (playerId) params.player_id = playerId;
  const { data } = await api.get("/api/franchise/gm-office", { params });
  return data;
}

export async function gmOfficeAction(body) {
  const { data } = await api.post("/api/franchise/gm-office/action", body);
  return data;
}

export async function getEuropeLedger(league = "KHL") {
  const { data } = await api.get("/api/franchise/europe/ledger", { params: { league } });
  return data;
}

export async function requestEuropeRelease(playerId) {
  const { data } = await api.post("/api/franchise/europe/release", { player_id: playerId });
  return data;
}

export async function getEuropePlayer(playerId) {
  const { data } = await api.get(`/api/franchise/europe/player/${encodeURIComponent(playerId)}`);
  return data;
}

export async function getAhlLines() {
  const { data } = await api.get("/api/franchise/ahl/lines");
  return data;
}

/** @param {{ lines?: object, auto?: boolean }} body */
export async function saveAhlLines(body) {
  const { data } = await api.post("/api/franchise/ahl/lines", body || {});
  return data;
}

/** Mentors and the AHL club plan. @param {{ style?: string, kid_id?: string, mentor_id?: string }} body */
export async function saveAhlDevelopment(body) {
  const { data } = await api.post("/api/franchise/ahl/development", body || {});
  return data;
}

/** Re-sign phase: one farm player's deal. @param {{ player_id: string, action: string, years?: number }} body */
export async function signFarmDeal(body) {
  const { data } = await api.post("/api/franchise/farm/deal", body || {});
  return data;
}

export async function saveAhlLeadership(body) {
  const { data } = await api.post("/api/franchise/ahl/leadership", body || {});
  return data;
}

export async function getLeagueOperations({ signal } = {}) {
  const { data } = await api.get("/api/franchise/league-operations", { signal });
  return data;
}

export async function getFranchiseState({ crisisTick = false } = {}) {
  const sid = getFranchiseSessionId();
  if (!sid) {
    resetFranchiseStateCache();
    throw new Error("No franchise session");
  }
  if (
    !crisisTick &&
    inflightFranchiseStatePromise &&
    inflightFranchiseStateSessionId === sid
  ) {
    return inflightFranchiseStatePromise;
  }
  inflightFranchiseStateSessionId = sid;
  const params = crisisTick ? { crisis_tick: 1 } : undefined;
  inflightFranchiseStatePromise = api
    .get("/api/franchise/state", { params })
    .then((res) => res.data)
    .finally(() => {
      if (inflightFranchiseStateSessionId === sid) {
        resetFranchiseStateCache();
      }
    });
  return inflightFranchiseStatePromise;
}

export async function getFranchiseCrisis() {
  const { data } = await api.get("/api/franchise/crisis");
  return data;
}

export async function askPuckGpt(query) {
  const { data } = await api.get("/api/franchise/puckgpt", { params: { q: query || "" } });
  return data;
}

/**
 * Stream a PuckGPT answer. onEvent gets {type: "instant"|"lookup"|"token"|"reset"|"done"|"error", ...}.
 * Returns an abort function.
 */
export function streamPuckGpt(query, onEvent) {
  const ctrl = new AbortController();
  const base = String(api.defaults.baseURL || baseURL || "").replace(/\/$/, "");
  const sid = getFranchiseSessionId();
  (async () => {
    try {
      const res = await fetch(`${base}/api/franchise/puckgpt/stream?q=${encodeURIComponent(query || "")}`, {
        headers: sid ? { "X-Franchise-Session": sid } : {},
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) throw new Error(`PuckGPT stream failed (${res.status})`);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl = buf.indexOf("\n");
        while (nl >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (line) {
            try {
              onEvent(JSON.parse(line));
            } catch {
              /* skip a bad line */
            }
          }
          nl = buf.indexOf("\n");
        }
      }
      if (buf.trim()) {
        try { onEvent(JSON.parse(buf.trim())); } catch { /* ignore */ }
      }
      onEvent({ type: "eof" });
    } catch (err) {
      if (err?.name !== "AbortError") onEvent({ type: "error", message: err?.message || "PuckGPT stream failed" });
    }
  })();
  return () => ctrl.abort();
}

export async function warmPuckGpt() {
  const { data } = await api.post("/api/franchise/puckgpt/llm/warm", {}, { timeout: 8000 });
  return data;
}

export async function getFranchiseSystems() {
  const { data } = await api.get("/api/franchise/systems", { timeout: 60000 });
  return data;
}

export async function setFranchiseSystem(category, option) {
  const { data } = await api.post("/api/franchise/systems", { category, option }, { timeout: 60000 });
  return data;
}

export async function getSystemOption(category, option) {
  const { data } = await api.get("/api/franchise/systems/option", { params: { category, option }, timeout: 60000 });
  return data;
}

export async function getSystemsLineFit(ids, unit = "fwd") {
  const { data } = await api.get("/api/franchise/systems/line-fit", { params: { ids: (ids || []).join(","), unit }, timeout: 90000 });
  return data;
}

export async function getFutureDraftBoards() {
  const { data } = await api.get("/api/franchise/future-draft-boards", { timeout: 90000 });
  return data;
}

export async function getUpcomingFaClass() {
  const { data } = await api.get("/api/franchise/governance/fa-class", { timeout: 60000 });
  return data;
}

export async function getPuckGptLlmStatus() {
  const { data } = await api.get("/api/franchise/puckgpt/llm-status", { timeout: 8000 });
  return data;
}

export async function startPuckGptModelDownload() {
  const { data } = await api.post("/api/franchise/puckgpt/llm/pull", {}, { timeout: 8000 });
  return data;
}

export async function getPuckGptModelDownload() {
  const { data } = await api.get("/api/franchise/puckgpt/llm/pull", { timeout: 8000 });
  return data;
}

export async function setPuckGptLlm(patch) {
  const { data } = await api.post("/api/franchise/puckgpt/llm", patch || {}, { timeout: 8000 });
  return data;
}

export async function getFranchiseNarrative() {
  const sid = getFranchiseSessionId();
  if (!sid) throw new Error("No franchise session");
  if (inflightFranchiseNarrativePromise) {
    return inflightFranchiseNarrativePromise;
  }
  inflightFranchiseNarrativePromise = api
    .get("/api/franchise/narrative")
    .then((res) => res.data)
    .finally(() => {
      inflightFranchiseNarrativePromise = null;
    });
  return inflightFranchiseNarrativePromise;
}

let statsCentralCache = null;
let statsCentralInflight = null;
let statsCentralInflightRev = null;

export function peekStatsCentral(revision, seasonYear) {
  if (!statsCentralCache?.payload) return null;
  if (revision == null) return null;
  if (seasonYear != null && statsCentralCache.seasonYear !== seasonYear) return null;
  if (statsCentralCache.revision === revision) return statsCentralCache.payload;
  return null;
}

export function prefetchStatsCentral(revision, seasonYear) {
  const rev = revision ?? null;
  const cached = peekStatsCentral(rev, seasonYear);
  if (cached) return Promise.resolve(cached);
  if (statsCentralInflight && statsCentralInflightRev === rev) return statsCentralInflight;
  statsCentralInflightRev = rev;
  statsCentralInflight = api
    .get("/api/franchise/stats-central")
    .then((res) => {
      const payload = res.data;
      const storedRev = payload?.stats_revision == null ? rev : payload.stats_revision;
      const storedSeason = payload?.season_year ?? payload?.season_calendar_year ?? seasonYear ?? null;
      statsCentralCache = { revision: storedRev, seasonYear: storedSeason, payload };
      return payload;
    })
    .finally(() => {
      if (statsCentralInflightRev === rev) {
        statsCentralInflight = null;
        statsCentralInflightRev = null;
      }
    });
  return statsCentralInflight;
}

export async function getStatsCentral(revision, seasonYear) {
  return prefetchStatsCentral(revision ?? null, seasonYear ?? null);
}

/** Game-by-game form for every club and player. The server caches it until a game is played. */
export async function getStatsTrends(scope = "regular_season") {
  const { data } = await api.get("/api/franchise/stats-central/trends", { params: { scope } });
  return data;
}

// Playoff Stats Central: same payload shape as the regular season (stat_scope "playoffs").
let playoffStatsCentralCache = null;
export function peekStatsCentralPlayoffs(revision, seasonYear) {
  const c = playoffStatsCentralCache;
  if (!c?.payload || revision == null) return null;
  if (seasonYear != null && c.seasonYear !== seasonYear) return null;
  return c.revision === revision ? c.payload : null;
}
export async function getStatsCentralPlayoffs(revision, seasonYear) {
  const cached = peekStatsCentralPlayoffs(revision ?? null, seasonYear ?? null);
  if (cached) return cached;
  const { data } = await api.get("/api/franchise/stats-central", { params: { scope: "playoffs" } });
  playoffStatsCentralCache = {
    revision: data?.stats_revision ?? revision ?? null,
    seasonYear: data?.season_year ?? seasonYear ?? null,
    payload: data,
  };
  return data;
}

export async function getDraftClassDetail() {
  const { data } = await api.get("/api/franchise/draft-class/detail");
  return data;
}

export async function getDraftProspectProfile(prospectId, options = {}) {
  const id = String(prospectId || "").trim();
  if (!id) return null;
  const rev = options.prospectRevision;
  const cached = prospectProfileCache.get(id);
  if (cached && (!rev || cached.rev === rev)) {
    return cached.profile;
  }
  const inflight = inflightProspectProfiles.get(id);
  if (inflight) return inflight;
  const promise = api
    .get(`/api/franchise/draft-class/prospect/${encodeURIComponent(id)}/profile`, { timeout: 60000 })
    .then((res) => {
      const profile = res.data?.profile || null;
      if (profile) {
        prospectProfileCache.set(id, {
          rev: rev ?? profile.prospect_revision ?? null,
          profile,
        });
      }
      return profile;
    })
    .finally(() => {
      inflightProspectProfiles.delete(id);
    });
  inflightProspectProfiles.set(id, promise);
  return promise;
}

export function prefetchDraftProspectProfile(prospectId, options = {}) {
  return getDraftProspectProfile(prospectId, options).catch(() => null);
}

export async function getFranchiseStateHeavy(options = {}) {
  const params = {
    include_roster_browser: options.includeRosterBrowser !== false,
    include_draft_class_rankings: options.includeDraftClassRankings !== false,
    include_draft_class_hud: options.includeDraftClassHud !== false,
  };
  if (options.includeNhlCalendarFull) {
    params.include_nhl_calendar_full = true;
  }
  const cacheKey = JSON.stringify(params);
  if (inflightFranchiseStateHeavyPromise && inflightFranchiseStateHeavyKey === cacheKey) {
    return inflightFranchiseStateHeavyPromise;
  }
  inflightFranchiseStateHeavyKey = cacheKey;
  inflightFranchiseStateHeavyPromise = api
    .get("/api/franchise/state/heavy", { params, timeout: 180000 })
    .then((res) => res.data)
    .finally(() => {
      if (inflightFranchiseStateHeavyKey === cacheKey) {
        inflightFranchiseStateHeavyPromise = null;
        inflightFranchiseStateHeavyKey = null;
      }
    });
  return inflightFranchiseStateHeavyPromise;
}

export async function getPlayerDevelopmentOutlook(playerId) {
  const { data } = await api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/development-outlook`);
  return data;
}

export async function getCapGrowth() {
  const { data } = await api.get("/api/franchise/cap-growth");
  return data;
}

export async function signTvDeal(option) {
  const { data } = await api.post("/api/franchise/tv-deal", { option });
  return data;
}

export async function getContractOffice() {
  const { data } = await api.get("/api/franchise/contract-office");
  return data;
}

// Next July's free agents (league-wide + your club) and who already extended / re-signed.
export async function getUpcomingFreeAgents() {
  const { data } = await api.get("/api/franchise/contracts/upcoming-free-agents");
  return data;
}

export async function getFreeAgentDetail(playerId) {
  const { data } = await api.get(`/api/franchise/free-agents/${encodeURIComponent(playerId)}`);
  return data;
}

// Moves that resolve on the spot (waiver claims / clears) send their alert back
// with the response; hand it to the popup layer now instead of on the next sim.
function broadcastFreshPopups(data) {
  if (data && Array.isArray(data.pending_ui_popups) && typeof window !== "undefined") {
    try {
      window.dispatchEvent(new CustomEvent("nhl-franchise-popups", { detail: data.pending_ui_popups }));
    } catch (_) {
      /* old browsers: the next sim picks it up */
    }
  }
}

async function postContractAction(path, payload) {
  const { data } = await api.post(`/api/franchise/contracts/${path}`, payload);
  broadcastFreshPopups(data);
  if (["offer", "re-sign", "sign-free-agent"].includes(path) && !payload?.evaluate_only && data?.ok && (data.signed || data.status === "signed")) bigMoment("sign", data.player_id || payload?.player_id, { years: data.final_term ?? data.contract?.years, hit: data.final_cap_hit ?? data.contract?.cap_hit_m });
  return data;
}

/** The short 3D scene for a big pick, deal or trophy. show is false when the player is not big enough news. */
export async function getMoment(kind, ids, deal) {
  const { data } = await api.get("/api/franchise/moment", { params: { kind, ids: (ids || []).join(","), years: Math.round(Number(deal?.years)) || 0, hit: Number(deal?.hit) || 0 } });
  return data;
}

export function offerContract(payload) {
  return postContractAction("offer", payload);
}

export function reSignContract(payload) {
  return postContractAction("re-sign", payload);
}

/** Preview player response without persisting a deal. */
export function evaluateContractOffer(payload) {
  return postContractAction("re-sign", { ...payload, evaluate_only: true });
}

export function signFreeAgent(payload) {
  return postContractAction("sign-free-agent", payload);
}

export function qualifyRfa(payload) {
  return postContractAction("qualify-rfa", payload);
}

export function releaseRfaRights(payload) {
  return postContractAction("release-rights", payload);
}

export function buyoutContract(payload) {
  return postContractAction("buyout", payload);
}

export function waiveContract(payload) {
  return postContractAction("waive", payload);
}

export function buryContract(payload) {
  return postContractAction("bury", payload);
}

export async function getRosterMoves(playerId) {
  const { data } = await api.get("/api/franchise/roster/moves", {
    params: { player_id: playerId },
  });
  return data;
}

export async function moveRosterPlayer(payload) {
  const { data } = await api.post("/api/franchise/roster/move", payload || {});
  broadcastFreshPopups(data);
  return data;
}

export async function getNegotiationMeetings(playerId) {
  const { data } = await api.get(`/api/franchise/negotiation/meetings/${encodeURIComponent(playerId)}`);
  return data;
}

export async function runNegotiationMeeting(playerId, kind, option = "") {
  const { data } = await api.post("/api/franchise/negotiation/meetings", { player_id: playerId, kind, option });
  return data;
}

export async function getDisasterDraft() {
  const { data } = await api.get("/api/franchise/disaster-draft");
  return data;
}

export async function pickDisasterDraft(body) {
  const { data } = await api.post("/api/franchise/disaster-draft/pick", body);
  return data;
}

export async function getChallenges() {
  const { data } = await api.get("/api/franchise/challenges");
  return data || {};
}

export async function getChallengeRosters() {
  const { data } = await api.get("/api/franchise/challenges/rosters");
  return data || {};
}

/** The challenge this franchise is in, and its buttons (take a dare, buy a prize). */
export async function getChallengeRun() {
  const { data } = await api.get("/api/franchise/challenge-run");
  return data || {};
}

export async function challengeRun(body) {
  const { data } = await api.post("/api/franchise/challenge-run", body);
  return data || {};
}

export async function rollChallenge(level, seed) {
  const { data } = await api.get("/api/franchise/challenges/roll", { params: { level, seed } });
  return data?.challenge;
}

/** Save, add, like, delete or check a community challenge. */
export async function challengeAction(body) {
  const { data } = await api.post("/api/franchise/challenges", body);
  return data || {};
}

export async function getArbitrationRoom(playerId) {
  const { data } = await api.get("/api/franchise/arbitration-room", { params: { player_id: playerId } });
  return data;
}

export async function arbitrationAction(body) {
  const { data } = await api.post("/api/franchise/arbitration-room", body);
  return data;
}

export async function getSeriesRoom() {
  const { data } = await api.get("/api/franchise/series-room");
  return data;
}

export async function setSeriesPlan(plan) {
  const { data } = await api.post("/api/franchise/series-room", { plan });
  return data;
}

export async function getNewClubOptions() {
  const { data } = await api.get("/api/franchise/new-club");
  return data;
}

export async function getExpansionDraft() {
  const { data } = await api.get("/api/franchise/expansion-draft");
  return data;
}

export async function expansionDraftAction(body) {
  const { data } = await api.post("/api/franchise/expansion-draft", body, { timeout: 120000 });
  return data;
}

export async function getFantasyDraft() {
  const { data } = await api.get("/api/franchise/fantasy-draft");
  return data;
}

export async function fantasyDraftAction(body) {
  const { data } = await api.post("/api/franchise/fantasy-draft", body, { timeout: 120000 });
  return data;
}

export async function getCapPlotOptions(playerId, mode = "") {
  const q = mode ? `?mode=${encodeURIComponent(mode)}` : "";
  const { data } = await api.get(`/api/franchise/cap-plot/${encodeURIComponent(playerId)}${q}`);
  return data;
}

export async function executeCapPlot(body) {
  const { data } = await api.post("/api/franchise/cap-plot/execute", body);
  return data;
}

export async function getEspionageRoom() {
  const { data } = await api.get("/api/franchise/espionage");
  return data;
}

export async function hireEspionage(body) {
  const { data } = await api.post("/api/franchise/espionage/hire", body);
  return data;
}

export async function auditBooks() {
  const { data } = await api.post("/api/franchise/espionage/audit", {});
  return data;
}

export async function getInternationalHub(season) {
  const { data } = await api.get("/api/franchise/international", season ? { params: { season } } : undefined);
  return data;
}

/** Stats Central · Summer tourneys: IIHF Worlds + U15-U18 results for a season. */
export async function getSummerTourneys(season) {
  const { data } = await api.get("/api/franchise/stats-central/summer-tourneys", season ? { params: { season } } : undefined);
  return data;
}

export async function getInternationalTournament(tournamentId) {
  const { data } = await api.get(`/api/franchise/international/${encodeURIComponent(tournamentId)}`);
  return data;
}

export async function getWaiverWire() {
  const { data } = await api.get("/api/franchise/waivers");
  return data;
}

export async function claimWaiverPlayer(playerId, claim = true) {
  const { data } = await api.post("/api/franchise/waivers/claim", { player_id: playerId, claim });
  return data;
}

export function signElcContract(payload) {
  return postContractAction("sign-elc", payload);
}

/** Preview structured ELC offer (acceptance, cap, slots) — no mutation. */
export function previewElcOffer(payload) {
  return postContractAction("preview-elc-offer", payload);
}

/** Submit structured ELC offer (persists exact terms on accept). */
export function submitElcOffer(payload) {
  return postContractAction("submit-elc-offer", payload);
}

/** Prospect Rights stage decision (ELC, keep path, expire, etc.). */
export function prospectRightsDecision(payload) {
  return postContractAction("prospect-rights", payload);
}

export function evaluateElcSigning(payload) {
  return postContractAction("evaluate-elc", payload);
}

export function submitOfferSheet(payload) {
  return postContractAction("offer-sheet", payload);
}

export function matchOfferSheet(payload) {
  return postContractAction("match-offer-sheet", payload);
}

export function declineOfferSheet(payload) {
  return postContractAction("decline-offer-sheet", payload);
}

export function fileArbitration(payload) {
  return postContractAction("arbitration-file", payload);
}

export function settleArbitration(payload) {
  return postContractAction("arbitration-settle", payload);
}

export async function simFreeAgencyToSeasonStart() {
  // Bounded: an unanswered request used to leave the FA desk busy forever.
  const { data } = await api.post("/api/franchise/free-agency/sim-to-season", null, { timeout: 600000 });
  return data;
}

export async function advanceFreeAgencyDay(days = 1) {
  const { data } = await api.post(
    "/api/franchise/free-agency/advance-day",
    { days: Math.max(1, Number(days) || 1) },
    { timeout: 300000 }
  );
  return data;
}

/** The Free Agent Frenzy: the live ten-minute event. */
export async function faLive() {
  const { data } = await api.get("/api/franchise/free-agency/live", { timeout: 120000 });
  return data;
}

export async function faLiveMove(move, payload = {}) {
  const { data } = await api.post(`/api/franchise/free-agency/live/${move}`, payload, { timeout: 120000 });
  return data;
}

/** Advance exclusive own-FA negotiating window and resolve pending offers. */
export async function advanceContractNegotiationDay(days = 1) {
  const { data } = await api.post("/api/franchise/contracts/advance-day", {
    days: Math.max(1, Number(days) || 1),
  });
  return data;
}

/** Chemistry for an unsaved lineup, scored by the backend model. Nothing is saved. */
export async function previewFranchiseChemistry(lines, unitType = "even_strength") {
  const { data } = await api.post("/api/franchise/chemistry/preview", { unit_type: unitType, lines });
  return data;
}

/** Deadline Day war room. */
/** CBA talks: state, your stance per issue, final offer / cave. */
export async function getCba() {
  const { data } = await api.get("/api/franchise/cba");
  return data;
}
export async function setCbaStance(issue, stance) {
  const { data } = await api.post("/api/franchise/cba/stance", { issue, stance });
  return data;
}
export async function cbaAction(action) {
  const { data } = await api.post("/api/franchise/cba/action", { action });
  return data;
}

/** Season Timeline hub: today, milestones, playoff race, and everything waiting on you. */
export async function getSeasonHub() {
  const { data } = await api.get("/api/franchise/season-hub");
  return data;
}

export async function getDeadlineDay() {
  const { data } = await api.get("/api/franchise/deadline-day");
  return data;
}

export async function startDeadlineDay() {
  const { data } = await api.post("/api/franchise/deadline-day/start", {});
  return data;
}

export async function tickDeadlineDay(ticks = 1) {
  const { data } = await api.post("/api/franchise/deadline-day/tick", { ticks });
  return data;
}

export async function skipDeadlineDay() {
  const { data } = await api.post("/api/franchise/deadline-day/skip", {});
  return data;
}

export async function deadlineDayAction(action, { callId, playerId, teamId } = {}) {
  const { data } = await api.post("/api/franchise/deadline-day/action", {
    action,
    call_id: callId || null,
    player_id: playerId || null,
    team_id: teamId || null,
  });
  return data;
}

/** Deadline Day trade desk: both rosters with value, OVR, age, contract and season line. */
export async function getDeadlineDesk(teamId = "") {
  const { data } = await api.get("/api/franchise/deadline-day/desk", { params: { team_id: teamId || "" } });
  return data;
}

/** Price (execute=false) or send (execute=true) a deal you built on Deadline Day. */
export async function proposeDeadlineDeal(partnerId, give, get, execute = false) {
  const { data } = await api.post("/api/franchise/deadline-day/propose", {
    partner_id: partnerId,
    give: give.map((a) => ({ type: a.type, id: a.id })),
    get: get.map((a) => ({ type: a.type, id: a.id })),
    execute,
  });
  return data;
}

/** Trade Hub: GM-to-GM talk before you propose (feel out, sell a player, showcase, ...). */
export async function getTradeTalk(teamId) {
  const { data } = await api.get(`/api/franchise/trade-talk/${encodeURIComponent(teamId)}`);
  return data;
}

export async function tradeTalk(teamId, tactic, playerId = "") {
  const { data } = await api.post("/api/franchise/trade-talk", { team_id: teamId, tactic, player_id: playerId || null });
  return data;
}

export async function getFranchiseChemistry() {
  const { data } = await api.get("/api/franchise/chemistry");
  return data;
}

export async function getFranchiseLines() {
  const { data } = await api.get("/api/franchise/lines");
  return data;
}

/** @param {{unit_type: string, lines: any}} payload */
/** Lines screen numbers: season stats, unit on-ice results, next opponent, PP/PK %, goalie usage. */
export async function getLinesHub() {
  const { data } = await api.get("/api/franchise/lines/hub");
  return data;
}

export async function saveFranchiseLines(payload) {
  const { data } = await api.post("/api/franchise/lines", payload);
  return data;
}

/** Stored box score for one finished game. @param {string} gameId */
export async function getBoxScore(gameId) {
  const { data } = await api.get(`/api/franchise/box-score/${encodeURIComponent(gameId)}`);
  return data.box_score;
}

/** Per-game log + season totals + WJC history. @param {string} playerId @param {number=} season */
export async function getPlayerGameLog(playerId, season) {
  const { data } = await api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/game-log`, {
    params: season ? { season } : undefined,
  });
  return data;
}

/** @param {string} gameId */
export async function getFranchiseGame(gameId) {
  const { data } = await api.get(`/api/franchise/game/${encodeURIComponent(gameId)}`);
  return data.game;
}

export async function advanceDay() {
  return advanceFranchise({ mode: "day", count: 1, auto_resolve: true });
}

export async function submitDecision(decisionId, choiceId) {
  const { data } = await api.post("/api/franchise/decision", {
    decision_id: decisionId,
    choice_id: choiceId,
  });
  return data;
}

export async function submitStorylineChoice(storylineId, choiceId) {
  const { data } = await api.post("/api/franchise/storyline/choice", {
    storyline_id: storylineId,
    choice_id: choiceId,
  });
  return data;
}

/** Bench Buzz mailbag: answer one fan letter (once per letter). */
export async function answerBenchBuzzMailbag(letterId, replyId) {
  const { data } = await api.post("/api/franchise/bench-buzz/mailbag/answer", {
    letter_id: letterId,
    reply_id: replyId,
  });
  return data;
}

/** Resolve player-initiated universe meeting. */
export async function resolvePlayerMeeting(interactionId, choiceId) {
  const { data } = await api.post("/api/franchise/player-meetings/resolve", {
    interaction_id: interactionId,
    choice_id: choiceId,
  });
  return data;
}

/** Start GM-initiated player meeting. */
export async function startPlayerMeeting(playerId, interactionType) {
  const { data } = await api.post("/api/franchise/player-meetings/start", {
    player_id: playerId,
    interaction_type: interactionType,
  });
  return data;
}

/** Resolve in-progress GM-initiated meeting. */
export async function advancePlayerMeeting(meetingId, choiceId) {
  const { data } = await api.post("/api/franchise/player-meetings/resolve", {
    meeting_id: meetingId,
    choice_id: choiceId,
  });
  return data;
}

/** Fetch player meeting detail + available interactions. */
export async function getPlayerMeetingDetail(playerId) {
  const { data } = await api.get(`/api/franchise/player-meetings/player/${encodeURIComponent(playerId)}`);
  return data;
}

/** @param {string[]} ids */
export async function dismissFranchisePopups(ids) {
  const { data } = await api.post("/api/franchise/popup/dismiss", { ids: ids || [] });
  return data;
}

/** @param {{ assets_by_team: Record<string, Array<{type:string,id:string,team:string,retained?:number}>> }} payload */
export async function submitTradePackage(payload) {
  const { data } = await api.post("/api/franchise/trade", payload || { assets_by_team: {} });
  return data;
}

/** Evaluate a trade package without executing (backend-authoritative). */
export async function evaluateTradePackage(payload) {
  const { data } = await api.post("/api/franchise/trade/evaluate", payload || { assets_by_team: {} });
  return data;
}

/**
 * Find accepted offers built around one asset.
 * mode "sell": shop your player/pick league-wide; mode "buy": price a partner's asset.
 */
export async function findTradeOffers(payload) {
  const { data } = await api.post("/api/franchise/trade/find", payload || {});
  return data;
}

/** Offers CPU clubs have phoned in about your players (open a few days). */
export async function getInboundTradeOffers() {
  const { data } = await api.get("/api/franchise/trade/inbound");
  return data;
}

export async function declineInboundTradeOffer(offerId) {
  const { data } = await api.post("/api/franchise/trade/inbound/decline", { offer_id: offerId });
  return data;
}

/** Ask an NTC/M-NTC player to waive for a destination team. */
export async function requestNtcWaive(payload) {
  const { data } = await api.post("/api/franchise/trade/ntc-waive", payload || {});
  return data;
}

/** Your protected players and, for one of them, every club's waiver status. */
export async function getClauseDesk(playerId = "") {
  const { data } = await api.get("/api/franchise/trade/clause-desk", { params: playerId ? { player_id: playerId } : {} });
  return data;
}

/** Ask a protected player to waive: scope "any", or "teams" with team_ids. */
export async function askClauseWaiver(payload) {
  const { data } = await api.post("/api/franchise/trade/clause-desk/ask", payload || {});
  return data;
}

let tradeAssetsCache = null; // { key, data }
let tradeAssetsInflight = null;
let tradeAssetsInflightKey = null;

/** Last trade desk fetched for ``key`` (calendar day), or the newest one when key is null. */
export function peekTradeAssets(key = null) {
  if (!tradeAssetsCache?.data) return null;
  if (key == null || tradeAssetsCache.key === key) return tradeAssetsCache.data;
  return null;
}

/** Fetch (once per calendar day) so Trade Hub opens on a ready desk. */
export function prefetchTradeAssets(key = null) {
  if (key != null && tradeAssetsCache?.key === key && tradeAssetsCache?.data) {
    return Promise.resolve(tradeAssetsCache.data);
  }
  if (tradeAssetsInflight && tradeAssetsInflightKey === key) return tradeAssetsInflight;
  tradeAssetsInflightKey = key;
  tradeAssetsInflight = api
    .get("/api/franchise/trade/assets", { params: { v: 3 } })
    .then(({ data }) => {
      if (data) tradeAssetsCache = { key, data };
      return data;
    })
    .finally(() => {
      if (tradeAssetsInflightKey === key) {
        tradeAssetsInflight = null;
        tradeAssetsInflightKey = null;
      }
    });
  return tradeAssetsInflight;
}

export function clearTradeAssetsCache() {
  tradeAssetsCache = null;
}

export async function getTradeAssets(options = {}) {
  // Default is the cached payload. Forcing a rebuild prices every roster and
  // is what made the desk sit on the loading card for several seconds.
  const force = options?.force === true;
  if (!force && options?.key !== undefined) return prefetchTradeAssets(options.key);
  const { data } = await api.get("/api/franchise/trade/assets", {
    params: force ? { force: 1, v: 3 } : { v: 3 },
  });
  if (data) tradeAssetsCache = { key: options?.key ?? tradeAssetsCache?.key ?? null, data };
  return data;
}

export async function getTradeHistory(params = {}) {
  const { data } = await api.get("/api/franchise/trade/history", { params });
  return data;
}

/** Evaluator-backed counter suggestions for a rejected package. */
export async function getTradeCounter(payload) {
  const { data } = await api.post("/api/franchise/trade/counter", payload || {});
  return data;
}

/** Interested clubs + demand level for one asset (Trade Hub Asset Intel). */
export async function getTradeAssetIntel({ assetType, assetId, teamId, limit = 8 } = {}) {
  const { data } = await api.get("/api/franchise/trade/asset-intel", {
    params: { asset_type: assetType, asset_id: assetId, team_id: teamId, limit },
  });
  return data;
}

export async function getTradeMarket() {
  const { data } = await api.get("/api/franchise/trade/market");
  return data;
}

export async function getEntryDraftState() {
  const { data } = await api.get("/api/franchise/entry-draft/state");
  return data;
}

export async function startEntryDraft() {
  const { data } = await api.post("/api/franchise/entry-draft/start");
  return data;
}

/** @param {{ player_id: string, pick_round?: number, pick_overall?: number }} body */
export async function submitDraftPick(body) {
  const { data } = await api.post("/api/franchise/draft/pick", body);
  if (Number(body?.pick_round) === 1) bigMoment("draft", body.player_id);
  return data;
}

export async function submitCpuDraftPick() {
  const { data } = await api.post("/api/franchise/entry-draft/cpu-pick");
  return data;
}

export async function simEntryDraftRound() {
  const { data } = await api.post("/api/franchise/entry-draft/sim-round");
  return data;
}

export async function simEntryDraftToUserPick() {
  const { data } = await api.post("/api/franchise/entry-draft/sim-to-user-pick");
  return data;
}

export async function completeEntryDraft() {
  const { data } = await api.post("/api/franchise/entry-draft/complete");
  return data;
}

export async function acceptEntryDraftTrade(offer) {
  const { data } = await api.post("/api/franchise/entry-draft/accept-trade", { offer: offer || {} });
  return data;
}

export async function quoteEntryDraftPickTrade(targetOverall) {
  const { data } = await api.post("/api/franchise/entry-draft/trade-quote", { target_overall: targetOverall });
  return data;
}

export async function tradeForEntryDraftPick(targetOverall, givePickIds) {
  const { data } = await api.post("/api/franchise/entry-draft/trade-for-pick", {
    target_overall: targetOverall,
    give_pick_ids: givePickIds || [],
  });
  return data;
}

export async function getEntryDraftResults() {
  const { data } = await api.get("/api/franchise/entry-draft/results");
  return data;
}

export async function getDraftCombineState() {
  const { data } = await api.get("/api/franchise/draft-combine/state");
  return data;
}

/** @param {{ prospect_id: string, meeting_type?: 'interview'|'dinner' }} body */
export async function submitCombineMeeting(body) {
  const { data } = await api.post("/api/franchise/draft-combine/meeting", body);
  return data;
}

export async function getSocialFeed(sessionId, params = {}) {
  const sid = sessionId || getFranchiseSessionId();
  const { data } = await api.get(`/api/franchise/${encodeURIComponent(sid)}/social-feed`, { params });
  return data;
}

/** Your reaction on a Puckr post (fire | clap | laugh | angry); same one again takes it back. */
export async function reactToSocialPost(sessionId, postId, reaction) {
  const sid = sessionId || getFranchiseSessionId();
  const { data } = await api.post(`/api/franchise/${encodeURIComponent(sid)}/social-feed/react`, { post_id: postId, reaction });
  return data;
}

export async function getBurnerState(sessionId) {
  const sid = sessionId || getFranchiseSessionId();
  const { data } = await api.get(`/api/franchise/${encodeURIComponent(sid)}/burner`);
  return data;
}

export async function previewBurnerPost(text, marketKey, sessionId) {
  const sid = sessionId || getFranchiseSessionId();
  const { data } = await api.post(`/api/franchise/${encodeURIComponent(sid)}/burner/preview`, {
    text,
    market_key: marketKey || undefined,
  });
  return data;
}

export async function postBurnerMessage(text, marketKey, sessionId) {
  const sid = sessionId || getFranchiseSessionId();
  const { data } = await api.post(`/api/franchise/${encodeURIComponent(sid)}/burner/post`, {
    text,
    market_key: marketKey || undefined,
  });
  return data;
}


/** Signing interest for every rights-held prospect: { players: { [id]: {interest,label,tone,warning,...} } }. */
export async function getProspectSigningInterest() {
  const { data } = await api.get("/api/franchise/prospect-talk/interest");
  return data;
}

/** Rights-held prospect check-in. { player_id, topic?, approach? } (no topic = overview). */
export async function prospectTalk(payload) {
  const { data } = await api.post("/api/franchise/prospect-talk", payload || {});
  return data;
}

const liveHeaders = (sessionId) => (sessionId ? { headers: { "X-Franchise-Session": sessionId } } : {});

export async function liveOpen(sessionId) {
  const { data } = await api.get("/api/franchise/live/open", { ...liveHeaders(sessionId), timeout: 15000 });
  return data;
}

export async function liveStart(sessionId, body = {}) {
  const { data } = await api.post("/api/franchise/live/start", body, { ...liveHeaders(sessionId), timeout: 120000 });
  return data;
}

export async function liveState(sessionId) {
  const { data } = await api.get("/api/franchise/live/state", { ...liveHeaders(sessionId), timeout: 30000 });
  return data;
}

export async function liveEvents(sessionId, sinceSeq = 0) {
  const { data } = await api.get("/api/franchise/live/events", {
    params: { since_seq: sinceSeq },
    ...liveHeaders(sessionId),
    timeout: 30000,
  });
  return data;
}

export async function liveAdvance(sessionId, body) {
  const { data } = await api.post("/api/franchise/live/advance", body || {}, {
    ...liveHeaders(sessionId),
    timeout: 120000,
  });
  return data;
}

export async function liveCoach(sessionId, order) {
  const { data } = await api.post("/api/franchise/live/coach", order || {}, {
    ...liveHeaders(sessionId),
    timeout: 30000,
  });
  return data;
}

export async function livePause(sessionId) {
  const { data } = await api.post("/api/franchise/live/pause", {}, { ...liveHeaders(sessionId), timeout: 15000 });
  return data;
}

export async function liveResume(sessionId) {
  const { data } = await api.post("/api/franchise/live/resume", {}, { ...liveHeaders(sessionId), timeout: 15000 });
  return data;
}

export async function liveCommit(sessionId) {
  const { data } = await api.post("/api/franchise/live/commit", {}, { ...liveHeaders(sessionId), timeout: 300000 });
  return data;
}

export async function liveAbort(sessionId) {
  const { data } = await api.post("/api/franchise/live/abort", {}, { ...liveHeaders(sessionId), timeout: 30000 });
  return data;
}

export function liveTtsUrl(audioKey) {
  return `${baseURL}/api/franchise/live/tts/${encodeURIComponent(audioKey || "")}`;
}

export async function liveTtsStatus() {
  const { data } = await api.get("/api/franchise/live/tts-status", { timeout: 8000 });
  return data;
}

/** Seat other announcers in the live booth ({ pbp, color } are voice ids from the status above). */
export async function liveTtsVoices(picks) {
  const { data } = await api.post("/api/franchise/live/tts-voices", picks, { timeout: 8000 });
  return data;
}

/** Star / unstar a draft prospect (same scouting-meta patch the Scouting screen uses). */
export async function setProspectShortlist(prospectId, on) {
  const res = await api.post("/api/franchise/scouting/focus", {
    prospect_id: String(prospectId),
    target_id: String(prospectId),
    target_type: "player",
    context: { meta_only: true, meta_patch: { watchlist: Boolean(on) }, prospect_id: String(prospectId) },
  });
  return res?.data || {};
}

/** A finished World Juniors, whole: bracket, results, rosters, stats, medals. */
export async function getWjcArchive(year) {
  const { data } = await api.get("/api/franchise/wjc/archive", { params: { year } });
  return data;
}
