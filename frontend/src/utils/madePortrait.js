import { api, getApiBaseUrl } from "../services/api";
import { getNhlHeadshotUrl } from "./playerHeadshots";

/* Pictures of the players nobody ever photographed. A face is drawn once by a background worker, kept on this
   computer, and dressed in whatever colours the screen asks for. */

const SIZE = 384; const LOOK = 2;                 // raise LOOK when the way faces are drawn changes
let broken = false;
const CREW = Math.max(1, Math.min(3, Math.floor(((typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 2) / 4)));
export const canDraw = () => typeof Worker !== "undefined" && typeof OffscreenCanvas !== "undefined" && typeof createImageBitmap !== "undefined" && !broken;

/* who is who: age and country by player id, because many screens send only a name */
let book = null; let asked = 0; let asking = null;
function lookUp(force) {
  if (asking) return asking; if (book && !(force && Date.now() - asked > 20000)) return Promise.resolve(book);
  asked = Date.now(); asking = api.get("/api/franchise/faces").then(({ data }) => { book = { by: data.men || {}, name: {} }; Object.entries(book.by).forEach(([id, m]) => { if (m[2]) book.name[m[2]] = m[2] in book.name ? "" : id; }); return book; }).catch(() => book || { by: {}, name: {} }).finally(() => { asking = null; });
  return asking;
}
export const forgetFaces = () => { book = null; };
const idOf = (p) => String(p.id || p.player_id || p.playerId || p.prospect_id || p.pid || "");
/** The same man on every screen: his id settles his face, the club files settle his age and country. */
export async function whoIs(player = {}) {
  let id = idOf(player); const name = String(player.name || player.full_name || "").trim(); let b = await lookUp(); if (id && !b.by[id] && !(name && b.name[name])) b = await lookUp(true);
  if (!b.by[id] && name && b.name[name]) id = b.name[name];
  const m = b.by[id]; const age = Number(m ? m[0] : player.age) || 22;
  return { id: id || String(player.avatar_seed || name || "x"), age: age < 22 ? age : Math.floor(age / 2) * 2, nat: (m && m[1]) || player.nationality_code || player.nationality || player.country || player.birth_country || "", url: (m && m[3]) || getNhlHeadshotUrl(player) || "" };
}

/* heads are kept between visits */
let db = null;
const store = () => { if (!db) db = new Promise((ok, no) => { const q = indexedDB.open("ndm-faces", 1); q.onupgradeneeded = () => q.result.createObjectStore("heads"); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); }); return db; };
const kept = async (k) => { try { const d = await store(); return await new Promise((ok) => { const q = d.transaction("heads").objectStore("heads").get(k); q.onsuccess = () => ok(q.result || null); q.onerror = () => ok(null); }); } catch { return null; } };
let put = 0;
const keep = async (k, v) => { try { const d = await store(); const s = d.transaction("heads", "readwrite").objectStore("heads"); s.put(v, k); put += 1; if (put % 200 === 1) { const n = s.count(); n.onsuccess = () => { let over = n.result - 6000; if (over > 0) { const c = s.openCursor(); c.onsuccess = () => { if (c.result && over > 0) { over -= 1; c.result.delete(); c.result.continue(); } }; } }; } } catch { /* private window: drawn again next visit */ } };

const crew = []; const line = []; let hiring = null; let count = 0;
function fail() { broken = true; crew.forEach((c) => { c.on?.no(new Error("no faces")); c.on = null; }); line.splice(0).forEach((t) => t.no(new Error("no faces"))); }
async function staff() {
  if (!hiring) hiring = import("../components/figure/portraitCrew").then(({ hire }) => { for (let i = 0; i < CREW; i += 1) { const w = { hand: hire(), on: null }; w.hand.onmessage = ({ data }) => { const t = w.on; w.on = null; if (t) { if (data.error) t.no(new Error(data.error)); else t.ok(data); } next(); }; w.hand.onerror = fail; crew.push(w); } });
  return hiring;
}
function next() { crew.forEach((w) => { if (w.on || !line.length) return; let t = line.pop(); while (t && !t.want()) { t.no(new Error("gone")); t = line.pop(); } if (!t) return; w.on = t; w.hand.postMessage(t.msg); }); }   // newest first: what is on screen now matters most

/** Get the crew ready while nothing else is going on, so the first faces come quickly. */
export function warmFaces() { if (canDraw() && !hiring) staff().then(() => { crew.forEach(() => { count += 1; const job = count; new Promise((ok, no) => { line.unshift({ ok, no, want: () => true, msg: { job } }); }).catch(() => {}); }); next(); }, () => {}); }

const done = new Map();                           // picture addresses, ready to show
const headKeyOf = (who) => (who.url ? `${LOOK}|${who.url}` : `${LOOK}|${who.id}|${who.age}|${who.nat}`);
const keyOf = (who, kit) => `${headKeyOf(who)}|${kit.primary || ""}|${kit.secondary || ""}`;
const quick = new Map();                          // player as the screen knows him, to his picture, so coming back is instant
const quickKey = (p, kit) => `${idOf(p) || p.avatar_seed || p.name}|${p.age || ""}|${kit.primary || ""}|${kit.secondary || ""}`;
export const peekPortrait = (player, kit = {}) => { const k = quick.get(quickKey(player, kit)); return (k && done.get(k)?.url) || ""; };

export async function requestPortrait(player, kit = {}, want = () => true) {
  const who = await whoIs(player); const key = keyOf(who, kit); quick.set(quickKey(player, kit), key);
  const hit = done.get(key); if (hit?.url) return hit.url; if (hit) { hit.wants.push(want); return hit.job; }
  const wants = [want]; const entry = { wants, url: "" }; const headKey = headKeyOf(who);
  entry.job = (async () => {
    const [head] = await Promise.all([kept(headKey), staff()]);
    const r = await new Promise((ok, no) => { count += 1; line.push({ ok, no, want: () => wants.some((w) => w()), msg: { job: count, who, kit, head, size: SIZE, base: getApiBaseUrl() || "" } }); next(); });
    if (r.made) keep(headKey, r.made);
    entry.url = URL.createObjectURL(r.done); if (done.size > 900) { const [old, e] = done.entries().next().value; if (e.url) { URL.revokeObjectURL(e.url); done.delete(old); } } return entry.url;
  })();
  done.set(key, entry);
  try { return await entry.job; } catch (e) { done.delete(key); throw e; }
}

/** Just his head on a clear ground, for the 3D men on the live rink. */
export async function requestHead(player, want = () => true) {
  const who = await whoIs(player); const key = headKeyOf(who); let head = await kept(key);
  if (!head) { await staff(); const r = await new Promise((ok, no) => { count += 1; line.unshift({ ok, no, want, msg: { job: count, who, kit: null, head: null, size: SIZE, base: getApiBaseUrl() || "" } }); next(); }); head = r.done; if (r.made) keep(key, r.made); }
  return createImageBitmap(head);
}
