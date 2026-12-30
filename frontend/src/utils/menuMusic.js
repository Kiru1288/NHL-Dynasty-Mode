const KEY = "nhl_menu_music";
export const MENU_MUSIC_EVENT = "nhl-menu-music";

export function menuMusicOn() {
  try {
    return window.localStorage.getItem(KEY) !== "0";
  } catch {
    return true;
  }
}

export function setMenuMusic(on) {
  try {
    window.localStorage.setItem(KEY, on ? "1" : "0");
  } catch {
    /* private mode */
  }
  window.dispatchEvent(new Event(MENU_MUSIC_EVENT));
}
