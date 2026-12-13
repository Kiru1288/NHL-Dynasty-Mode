// Stats Central navigation: leagues, pages and player sub-views.


/* =========================================================
   TAB CONFIG
   icons intentionally small
========================================================= */

export const TABS = [
  { id: "team_stats", label: "Teams", section: "Team Stats" },
  { id: "player_stats", label: "Players", section: "Player Stats" },
  { id: "league_leaders", label: "Leaders", section: "League Leaders" },
  { id: "playoffs", label: "Playoffs", section: "Playoffs" },
  { id: "prospects", label: "Prospects", section: "Prospects" },
];

export const SC_LEAGUES = [
  { id: "nhl", label: "NHL", name: "NHL" },
  { id: "ahl", label: "AHL", name: "AHL" },
  { id: "echl", label: "ECHL", name: "ECHL" },
  { id: "europe", label: "Europe", name: "European leagues" },
];

export const AHL_TABS = ["team_stats", "player_stats", "league_leaders"];

export function normalizeStatsMenu(tabId) {
  if (tabId === "team" || tabId === "overview") return "team_stats";
  if (["players", "goalies", "advanced", "compare"].includes(tabId)) return "player_stats";
  if (["leaders", "awards"].includes(tabId)) return "league_leaders";
  if (tabId === "playoff") return "playoffs";
  return ["team_stats", "player_stats", "league_leaders", "playoffs", "prospects"].includes(tabId) ? tabId : "team_stats";
}

/** Per-viewer session memory for navigation; storage failures fall back silently. */
export function readSessionChoice(key, allowed, fallback) {
  try {
    const saved = window.sessionStorage.getItem(key);
    return allowed.includes(saved) ? saved : fallback;
  } catch {
    return fallback;
  }
}

export function writeSessionChoice(key, value) {
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    /* per-viewer convenience only */
  }
}

export const PLAYER_SUBMENUS = [
  { id: "overview", label: "Overview" },
  { id: "skaters", label: "Skaters" },
  { id: "goalies", label: "Goalies" },
  { id: "analytics", label: "Analytics" },
  { id: "special_teams", label: "Special Teams" },
  { id: "trends", label: "Trends" },
  { id: "compare", label: "Compare" },
];

export const LEAGUE_LEADER_VIEWS = [
  { id: "leaders", label: "Category Leaders" },
  { id: "awards", label: "Award Races" },
];
