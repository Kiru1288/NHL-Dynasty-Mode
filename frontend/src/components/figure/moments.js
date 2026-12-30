/* The few moments that stop the game for four seconds: a first-round pick, a big signing, a star traded in, the Cup. */
const KEY = "nhl.bigMoments";

export function momentsOn() {
  try { return window.localStorage.getItem(KEY) !== "off"; } catch { return true; }
}
export function setMoments(on) {
  try { window.localStorage.setItem(KEY, on ? "on" : "off"); } catch { /* private window: this visit only */ }
}
/** kind: draft, sign, trade, captain, cup or award. The server decides whether the player is big enough to stop for. */
export function bigMoment(kind, ids, deal) {
  if (typeof window === "undefined" || !momentsOn()) return;
  window.dispatchEvent(new CustomEvent("nhl-big-moment", { detail: { kind, ids: [].concat(ids || []).filter(Boolean).map(String), deal } }));
}
