/* Refreshing the page mid-game goes straight back to your office; a new visit starts at the main menu. */

const KEY = "nhl_in_game";

export function isInGame() {
  try {
    return window.sessionStorage.getItem(KEY) === "1";
  } catch {
    return false;
  }
}

export function markInGame(on) {
  try {
    if (on) window.sessionStorage.setItem(KEY, "1");
    else window.sessionStorage.removeItem(KEY);
  } catch {
    /* private mode */
  }
}
