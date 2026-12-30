import axios from "axios";
import { record as perfRecord } from "./perfProfiler";

function safeStorageGet(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Storage blocked (private mode / disabled) — session still works for this tab.
  }
}


const DEV_SAME_ORIGIN = "";

function buildApiCandidates() {
  return uniqueOrigins(
    [
      process.env.REACT_APP_API_URL,
      process.env.NODE_ENV === "development" ? DEV_SAME_ORIGIN : null,
      "http://127.0.0.1:8000",
      "http://127.0.0.1:8001",
      "http://localhost:8000",
      "http://localhost:8001",
    ].filter((url) => url !== null && url !== undefined)
  );
}

function uniqueOrigins(urls) {
  const seen = new Set();
  return urls
    .map((url) => String(url).replace(/\/$/, ""))
    .filter((url) => {
      const key = url || DEV_SAME_ORIGIN;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}

function healthCheckUrl(origin) {
  return origin ? `${origin}/api/health` : "/api/health";
}

export function formatApiDisplayUrl(origin = baseURL) {
  if (!origin) {
    if (typeof window !== "undefined" && window.location?.origin) {
      return `${window.location.origin}/api (dev proxy -> 127.0.0.1:8000)`;
    }
    return "dev proxy -> 127.0.0.1:8000";
  }
  return origin;
}

export let baseURL = buildApiCandidates()[0];

let resolveInFlight = null;
let apiResolved = false;

export function getApiBaseUrl() {
  return baseURL;
}

export async function resolveApiBaseUrl({ force = false } = {}) {
  if (force) {
    apiResolved = false;
    resolveInFlight = null;
  }
  if (!force && apiResolved) {
    return baseURL;
  }
  if (!force && resolveInFlight) {
    return resolveInFlight;
  }

  resolveInFlight = (async () => {
    // With a franchise open, a slow answer means the backend is busy simulating, not gone.
    // Giving up early moved the page to another port, which did not know the save, and the
    // player was dropped on the start screen. A server that is off still refuses at once.
    const inGame = Boolean(getFranchiseSessionId());
    for (const [i, origin] of buildApiCandidates().entries()) {
      try {
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), inGame && i === 0 ? 45000 : 1600);
        const res = await fetch(healthCheckUrl(origin), {
          method: "GET",
          cache: "no-store",
          signal: controller.signal,
        });
        window.clearTimeout(timer);
        if (!res.ok) {
          continue;
        }
        const body = await res.json().catch(() => null);
        if (body?.mode !== "interactive_franchise") {
          continue;
        }
        baseURL = origin;
        api.defaults.baseURL = origin;
        apiResolved = true;
        return origin;
      } catch {
        /* try the next local port */
      }
    }
    apiResolved = false;
    return baseURL;
  })();

  try {
    return await resolveInFlight;
  } finally {
    if (!apiResolved) {
      resolveInFlight = null;
    }
  }
}

export const SESSION_STORAGE_KEY = "nhl_franchise_session_id";
export const API_INSTANCE_STORAGE_KEY = "nhl_franchise_api_instance_id";
export const API_CODE_REVISION_STORAGE_KEY = "nhl_franchise_api_code_revision";
export const HUB_SNAPSHOT_STORAGE_KEY = "nhl_franchise_hub_snapshot_v1";

/** Frontend expects these /api/health code.features — missing means stale uvicorn. */
export const REQUIRED_BACKEND_FEATURES = [
  "lineup_persistence",
  "lines_route",
  "chemistry_profile_contract",
  "saved_line_deployment",
  "stale_save_invalidation",
];

/** Prefixed keys that must never bleed across sessions / backend restarts. */
export const FRANCHISE_LINEUP_STORAGE_PREFIXES = [
  "nhl_franchise_even_strength_lines_",
  "nhl_franchise_power_play_lines_",
  "nhl_franchise_penalty_kill_lines_",
];

/**
 * Big responses repeat the same lists under several names (the draft goes out as `draft` and
 * again inside `state`). With `X-Compact: 1` the server sends each block once and lists the
 * copies in `_aliases` as [copyPath, keptPath]; point each copy back at the kept block.
 */
export function expandAliases(data) {
  if (!data || typeof data !== "object" || !Array.isArray(data._aliases)) return data;
  const { _aliases: aliases, ...out } = data;
  aliases.forEach(([copyPath, keptPath]) => {
    const kept = keptPath.reduce((node, key) => node?.[key], out);
    const parent = copyPath.slice(0, -1).reduce((node, key) => node?.[key], out);
    if (parent && typeof parent === "object") parent[copyPath[copyPath.length - 1]] = kept;
  });
  return out;
}

/**
 * Big blocks that rarely change (awards, World Juniors, the prospect board, finished picks).
 * The server tags each one; we send the tags we hold in `X-Have` and it answers with the tag
 * alone for any block that has not changed. Kept by place, newest copy only.
 */
const heldSections = new Map();

export function heldSectionHeader() {
  return [...heldSections.values()].map((s) => s.tag).join(",");
}

const nodeAt = (root, path) => path.reduce((node, key) => node?.[key], root);

function withoutKeys(row, gone) {
  if (!Array.isArray(gone)) return row;
  gone.forEach((key) => delete row[key]);
  return row;
}

function expandRow(row, base) {
  const { _b: at, _x: gone, ...own } = row;
  return withoutKeys({ ...base[at], ...own }, gone);
}

function expandPicks(node, picks, depth = 4) {
  if (depth < 0 || !node || typeof node !== "object") return node;
  if (Array.isArray(node)) return node.map((x) => expandPicks(x, picks, depth - 1));
  if (node._p != null) {
    const { _p: at, _x: gone, ...own } = node;
    return withoutKeys({ ...picks[at], ...own }, gone);
  }
  const out = {};
  Object.keys(node).forEach((key) => { out[key] = expandPicks(node[key], picks, depth - 1); });
  return out;
}

/** Undo everything the server trimmed (backend services/payload_sections.py). */
export function fillSections(data) {
  if (!data || typeof data !== "object") return data;
  const { _sent: sent, _held: held, _chunked: chunked, _root: root, ...out } = data;
  (sent || []).forEach(([path, tag]) => heldSections.set(path.join("."), { tag, value: nodeAt(out, path) }));
  (held || []).forEach(([path, tag]) => {
    const kept = heldSections.get(path.join("."));
    const hit = kept?.tag === tag ? kept : [...heldSections.values()].find((s) => s.tag === tag);
    const parent = nodeAt(out, path.slice(0, -1));
    if (parent && hit) parent[path[path.length - 1]] = hit.value;
  });
  (chunked || []).forEach((path) => {
    const parent = nodeAt(out, path.slice(0, -1));
    if (parent) parent[path[path.length - 1]] = parent[path[path.length - 1]].flat();
  });
  const board = out.draft?.public_draft_board;
  if (Array.isArray(board)) {
    ["available_prospects", "team_board", "completed_picks"].forEach((key) => {
      if (Array.isArray(out.draft[key])) out.draft[key] = out.draft[key].map((r) => (r?._b != null ? expandRow(r, board) : r));
    });
  }
  const picks = out.draft?.completed_picks;
  if (Array.isArray(picks) && picks.length) {
    [out.draft, out].forEach((holder) => {
      ["draft_recap", "recap", "round_recaps", "simulated_picks", "pick_result", "batch_summary"].forEach((key) => {
        if (holder[key] && typeof holder[key] === "object") holder[key] = expandPicks(holder[key], picks);
      });
    });
  }
  const full = expandAliases(out);
  return root ? full[root] : full;
}

export const api = axios.create({
  baseURL,
  timeout: 0,
  headers: { "Content-Type": "application/json", "X-Compact": "1" },
});

/** A random id for this browser. On a public site it names the folder your saves are kept in. */
let folderKey = "";
function saveFolderKey() {
  if (folderKey) return folderKey;
  folderKey = safeStorageGet("nhl_gm_key") || "";
  if (!folderKey) {
    folderKey = window.crypto?.randomUUID?.() || Array.from({ length: 4 }, () => Math.random().toString(36).slice(2)).join("");
    safeStorageSet("nhl_gm_key", folderKey);
  }
  return folderKey;
}

api.interceptors.request.use((config) => {
  config.metadata = { ...(config.metadata || {}), start: performance.now() };
  const url = config.url || "";
  config.headers = config.headers || {};
  config.headers["X-GM-Key"] = saveFolderKey();
  if (url.includes("/franchise/start") || url.includes("/franchise/teams")) {
    return config;
  }
  const sid = safeStorageGet(SESSION_STORAGE_KEY);
  if (sid) {
    config.headers = config.headers || {};
    config.headers["X-Franchise-Session"] = sid;
    const have = heldSectionHeader();
    if (have) config.headers["X-Have"] = have;
  }
  return config;
});

export function isNetworkError(err) {
  if (err.response) return false;
  return (
    err.code === "ECONNABORTED" ||
    err.code === "ERR_NETWORK" ||
    err.code === "ECONNRESET" ||
    (err.message && err.message.toLowerCase().includes("network error"))
  );
}

export function isTimeoutError(err) {
  if (err.response) return false;
  const msg = String(err?.message || "").toLowerCase();
  return err.code === "ECONNABORTED" || msg.includes("timeout");
}

/** Remove every client cache that can make UI look like an old save after backend changes. */
export function clearFranchiseClientCaches() {
  try {
    localStorage.removeItem(SESSION_STORAGE_KEY);
    const doomed = [];
    for (let i = 0; i < localStorage.length; i += 1) {
      const key = localStorage.key(i);
      if (!key) continue;
      if (
        FRANCHISE_LINEUP_STORAGE_PREFIXES.some((prefix) => key.startsWith(prefix)) ||
        key === "nhl_franchise_even_strength_lines_v1" ||
        key === "nhl_franchise_power_play_lines_v1" ||
        key === "nhl_franchise_penalty_kill_lines_v1" ||
        key.startsWith("nhl_franchise_even_strength_lines_v2:") ||
        key.startsWith("nhl_franchise_power_play_lines_v2:") ||
        key.startsWith("nhl_franchise_penalty_kill_lines_v2:")
      ) {
        doomed.push(key);
      }
    }
    doomed.forEach((key) => localStorage.removeItem(key));
  } catch {
    // ignore quota / private mode
  }
}

export function clearFranchiseSession() {
  clearFranchiseClientCaches();
  clearFranchiseHubSnapshot();
}

/** Lean hub identity for instant paint after browser refresh while /state loads. */
export function readFranchiseHubSnapshot() {
  try {
    const sid = getFranchiseSessionId();
    if (!sid) return null;
    const raw = sessionStorage.getItem(HUB_SNAPSHOT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    if (String(parsed.session_id || "") !== String(sid)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function writeFranchiseHubSnapshot(state) {
  try {
    const sid = getFranchiseSessionId();
    if (!sid || !state || typeof state !== "object") return;
    const team = state.team;
    if (!team || typeof team !== "object") return;
    const snap = {
      session_id: sid,
      team,
      record: state.record ?? team.record,
      nhl_today: state.nhl_today,
      nhl_season_label: state.nhl_season_label,
      phase: state.phase,
      season_phase: state.season_phase,
      flags: state.flags,
      user_team_id: state.user_team_id,
      standings: state.standings,
      stats_revision: state.stats_revision,
    };
    sessionStorage.setItem(HUB_SNAPSHOT_STORAGE_KEY, JSON.stringify(snap));
  } catch {
    // ignore quota / private mode
  }
}

export function clearFranchiseHubSnapshot() {
  try {
    sessionStorage.removeItem(HUB_SNAPSHOT_STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function lineupStorageKey(kind, sessionId) {
  const sid = String(sessionId || getFranchiseSessionId() || "anon").trim() || "anon";
  return `nhl_franchise_${kind}_lines_v2:${sid}`;
}

export function readSessionLineupCache(kind, sessionId) {
  try {
    const key = lineupStorageKey(kind, sessionId);
    const raw = safeStorageGet(key);
    if (!raw) return null;
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function writeSessionLineupCache(kind, value, sessionId) {
  try {
    const key = lineupStorageKey(kind, sessionId);
    safeStorageSet(key, JSON.stringify(value));
  } catch {
    // ignore
  }
}

export async function resetFranchiseServerSessions() {
  try {
    await api.post("/api/franchise/reset", null, {
      timeout: 30000,
      validateStatus: (status) => status >= 200 && status < 500,
    });
  } catch {
    // The local session still needs to be cleared even if the backend is offline.
  }
}

export function isExpiredFranchiseSessionError(err) {
  const status = err?.response?.status;
  if (status !== 404 && status !== 400) return false;
  const detail = String(err?.response?.data?.detail || err?.response?.data?.message || "");
  if (/unknown or expired franchise session/i.test(detail)) return true;
  if (status === 400 && /missing x-franchise-session/i.test(detail)) return true;
  // Any other 404 is one missing thing (a box score, an old tournament), not a lost save.
  return false;
}

function rememberBackendIdentity(instanceId, codeRevision) {
  if (instanceId) safeStorageSet(API_INSTANCE_STORAGE_KEY, instanceId);
  if (codeRevision) safeStorageSet(API_CODE_REVISION_STORAGE_KEY, codeRevision);
}

/**
 * True when the current localStorage session id is live on this API process.
 * Uses always-200 probes so a missing session does not log as a console 404.
 */
export async function pingFranchiseSession() {
  if (!getFranchiseSessionId()) return false;
  try {
    const health = await api.get("/api/health", { timeout: 8000 });
    if (typeof health.data?.session_exists === "boolean") {
      return health.data.session_exists === true;
    }
    const state = await api.get("/api/franchise/state", {
      timeout: 8000,
      validateStatus: (status) => status === 200 || status === 404 || status === 400,
    });
    return state.status === 200;
  } catch {
    // No answer is not a "no": the backend may be mid-sim. Only a clear answer drops the save.
    return true;
  }
}

/**
 * Drop the client session id when this API process no longer has it.
 *
 * Do not POST /api/franchise/reset here. After an API restart the frontend
 * should only clear the client session id when the server no longer has that save.
 */
export async function syncFranchiseSessionWithBackend() {
  try {
    await resolveApiBaseUrl();
    const { data } = await api.get("/api/health", { timeout: 45000 });
    const instanceId = String(data?.instance_id || "").trim();
    const codeRevision = String(data?.code_revision || data?.code?.revision || "").trim();
    rememberBackendIdentity(instanceId, codeRevision);

    const sid = getFranchiseSessionId();
    if (!sid) return false;

    let exists = typeof data?.session_exists === "boolean" ? data.session_exists : null;
    if (exists == null) {
      exists = await pingFranchiseSession();
    }
    if (!exists) {
      clearFranchiseClientCaches();
      rememberBackendIdentity(instanceId, codeRevision);
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function noteBackendIdentityFromHeaders(headers) {
  if (!headers) return;
  const instanceId = String(headers["x-api-instance-id"] || "").trim();
  const codeRevision = String(headers["x-api-code-revision"] || "").trim();
  if (!instanceId && !codeRevision) return;

  const prevInstance = safeStorageGet(API_INSTANCE_STORAGE_KEY);
  const prevRevision = safeStorageGet(API_CODE_REVISION_STORAGE_KEY);
  const changed =
    (instanceId && prevInstance && prevInstance !== instanceId) ||
    (codeRevision && prevRevision && prevRevision !== codeRevision);

  rememberBackendIdentity(instanceId, codeRevision);
  if (!changed || typeof window === "undefined") return;

  // Tell the open tab to re-check its own session. Never reset all server
  // sessions — that would delete CLI-loaded snapshots in this new process.
  window.dispatchEvent(
    new CustomEvent("nhl-franchise-backend-changed", {
      detail: { instanceId, codeRevision },
    })
  );
}

function _perfNoteAxios(config, error) {
  try {
    const start = config?.metadata?.start;
    if (start == null) return;
    const ms = performance.now() - start;
    const url = String(config?.url || config?.baseURL || "unknown");
    const method = String(config?.method || "get").toUpperCase();
    const bytes = error
      ? 0
      : Number(
          (typeof config?.__responseSize === "number" && config.__responseSize) ||
            (config?.__responseData && JSON.stringify(config.__responseData).length) ||
            0
        );
    perfRecord(`api.${method} ${url.split("?")[0]}`, ms, {
      status: error?.response?.status || config?.__status,
      bytes: bytes || undefined,
      error: error ? String(error.code || error.message || "error") : undefined,
    });
  } catch {
    // never break API on profiler failure
  }
}

// Moves that change who is on a roster. The roster screen listens and refetches at once.
const ROSTER_MOVES = /\/api\/franchise\/(contracts\/(offer|re-sign|sign-|qualify|release|buyout|waive|bury|match-|decline-|arbitration|submit-|prospect-rights|advance-day)|free-agency\/|roster\/move|trade$|entry-draft\/accept-trade|offseason\/continue)/;

function announceRosterMove(response) {
  const cfg = response?.config || {};
  if (String(cfg.method || "").toLowerCase() !== "post" || !ROSTER_MOVES.test(String(cfg.url || ""))) return;
  const d = response.data || {};
  if (d.ok === false || d.accepted === false) return;
  // The live free-agent day posts every beat; only a signing by you matters here.
  if (/free-agency\/live/.test(cfg.url) && !d.roster_changed) return;
  if (typeof window !== "undefined") window.dispatchEvent(new Event("nhl-roster-changed"));
}

api.interceptors.response.use(
  (response) => {
    noteBackendIdentityFromHeaders(response?.headers);
    try {
      if (response?.config) {
        response.config.__status = response.status;
        // Avoid double-stringify cost on huge payloads — sample Content-Length when present.
        const cl = response.headers?.["content-length"] || response.headers?.["Content-Length"];
        if (cl) response.config.__responseSize = Number(cl);
      }
    } catch {
      // ignore
    }
    _perfNoteAxios(response?.config);
    if (response) response.data = fillSections(response.data);
    announceRosterMove(response);
    return response;
  },
  (error) => {
    noteBackendIdentityFromHeaders(error?.response?.headers);
    _perfNoteAxios(error?.config, error);
    // A dropped connection on a read is asked once more before anyone sees an error.
    // Anything that changes the save is never sent twice.
    const cfg = error?.config;
    if (
      cfg && !cfg.__retried && !cfg.signal?.aborted && error?.code !== "ERR_CANCELED" &&
      String(cfg.method || "get").toLowerCase() === "get" && isNetworkError(error) && !isTimeoutError(error)
    ) {
      cfg.__retried = true;
      return new Promise((resolve) => setTimeout(resolve, 700)).then(() => api.request(cfg));
    }
    if (isExpiredFranchiseSessionError(error)) {
      clearFranchiseClientCaches();
    }
    return Promise.reject(error);
  }
);

export function setFranchiseSessionId(id) {
  safeStorageSet(SESSION_STORAGE_KEY, id);
}

export function getFranchiseSessionId() {
  return safeStorageGet(SESSION_STORAGE_KEY);
}

/** User-facing message for failed franchise API calls */
export function formatFranchiseApiError(err) {
  if (isTimeoutError(err)) {
    return (
      "The game server took too long to answer. It's usually still working: try that again, " +
      "or use Resume Offseason Timeline from the Hub if you're past the Cup."
    );
  }
  if (isNetworkError(err)) {
    return (
      `Lost connection to the game server (${formatApiDisplayUrl()}). ` +
      "Try that again. If it keeps happening, the server isn't running: start backend/start_api.ps1."
    );
  }
  if (err.response?.status === 404) {
    if (isExpiredFranchiseSessionError(err)) {
      // Expired sessions silently return the user to setup — no banner text.
      return "";
    }
    return (
      `404 from ${formatApiDisplayUrl()} — often an old API without /api/franchise. ` +
      `Stop uvicorn/Python on port 8000, then run backend/start_api.ps1. ` +
      `Check ${formatApiDisplayUrl()}/api/health for mode: interactive_franchise.`
    );
  }
  const data = err.response?.data;
  const d = data?.detail ?? data?.message;
  if (typeof d === "string") return d;
  if (d) return JSON.stringify(d);
  return err.message || String(err);
}
