/**
 * The user's saved crest, jersey colours, and arena name.
 * Screens ask this before the stock NHL logo so a custom mark actually shows up.
 */
import { crestToSvgString } from "../components/legacy/crest";

let presentation = null;
let rasterToken = 0;
const leagueLooks = new Map();

export function clubPresentation() {
  return presentation;
}

export function syncClubPresentation(identity) {
  rasterToken += 1;
  const token = rasterToken;
  if (!identity || typeof identity !== "object") {
    presentation = null;
    return;
  }
  const home = identity.home_jersey || identity.uniforms?.home || {};
  const arena = identity.arena || {};
  const worn = Boolean(identity.use_custom_crest || arena.customized || identity.rebranded);
  presentation = {
    teamId: String(identity.team_id || ""),
    abbr: String(identity.abbreviation || "").toUpperCase(),
    name: worn ? String(identity.name || "") : "",
    arenaName: arena.customized ? String(arena.name || "") : "",
    colors: identity.colors || null,
    jersey: worn
      ? {
          body: home.body || "",
          sleeve: home.sleeve || "",
          shoulder: home.shoulder || "",
          number: home.number_color || "",
        }
      : { body: "" },
    logoSrc: "",
  };
  if (!identity.use_custom_crest || !identity.crest?.layers?.length) return;
  let svg = "";
  try {
    svg = crestToSvgString(identity.crest, 256);
  } catch {
    return;
  }
  const svgUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  presentation.logoSrc = svgUrl;
  const img = new Image();
  img.onload = () => {
    if (token !== rasterToken || !presentation) return;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 256;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, 256, 256);
      ctx.drawImage(img, 0, 0, 256, 256);
      presentation.logoSrc = canvas.toDataURL("image/png");
      window.dispatchEvent(new Event("club-presentation"));
    } catch {
      /* SVG data URL still works in <img> */
    }
  };
  img.src = svgUrl;
}

function crestUrl(crest) {
  if (!crest?.layers?.length) return "";
  try {
    const svg = crestToSvgString(crest, 128);
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  } catch {
    return "";
  }
}

export function syncLeagueIdentities(rows) {
  leagueLooks.clear();
  for (const row of rows || []) {
    if (!row || typeof row !== "object") continue;
    const home = row.home_jersey || {};
    const entry = {
      logoSrc: row.use_custom_crest ? crestUrl(row.crest) : "",
      arenaName: String(row.arena_name || ""),
      name: String(row.name || ""),
      jersey: home.body
        ? {
            body: home.body || "",
            sleeve: home.sleeve || "",
            shoulder: home.shoulder || "",
            number: home.number_color || "",
          }
        : null,
    };
    const id = String(row.team_id || "");
    const abbr = String(row.abbreviation || "").toUpperCase();
    const name = String(row.name || "").trim().toLowerCase();
    if (id) leagueLooks.set(id, entry);
    if (abbr) leagueLooks.set(abbr, entry);
    if (name) leagueLooks.set(name, entry);
  }
}

function leagueHit(team) {
  if (!team) return null;
  const keys = [];
  if (typeof team === "string") {
    const raw = team.trim();
    if (!raw) return null;
    keys.push(raw.toUpperCase(), raw.toLowerCase());
  } else {
    const id = String(team.team_id || team.id || "");
    const abbr = String(team.abbrev || team.abbr || team.team_abbrev || team.team_abbr || "").toUpperCase();
    const name = String(team.name || team.team_name || team.full_name || "").trim().toLowerCase();
    if (id) keys.push(id);
    if (abbr) keys.push(abbr);
    if (name) keys.push(name);
  }
  for (let i = 0; i < keys.length; i += 1) {
    const hit = leagueLooks.get(keys[i]);
    if (hit) return hit;
  }
  return null;
}

function sameClub(team) {
  if (!presentation || !team) return false;
  if (typeof team === "string") {
    const raw = team.trim();
    if (!raw) return false;
    return raw.toUpperCase() === presentation.abbr || raw.toLowerCase() === presentation.name.toLowerCase();
  }
  const id = String(team.team_id || team.id || "");
  if (presentation.teamId && id) return id === presentation.teamId;
  const abbr = String(team.abbrev || team.abbr || team.team_abbrev || team.team_abbr || "").toUpperCase();
  if (presentation.abbr && abbr) return abbr === presentation.abbr;
  const name = String(team.name || team.team_name || team.full_name || "").trim().toLowerCase();
  return Boolean(presentation.name && name && name === presentation.name.toLowerCase());
}

export function customLogoForTeam(team) {
  if (presentation?.logoSrc && sameClub(team)) return presentation.logoSrc;
  return leagueHit(team)?.logoSrc || "";
}

export function customArenaForTeam(team) {
  if (presentation?.arenaName && sameClub(team)) return presentation.arenaName;
  return leagueHit(team)?.arenaName || "";
}

export function customJerseyForTeam(team) {
  if (presentation?.jersey?.body && sameClub(team)) return presentation.jersey;
  return leagueHit(team)?.jersey || null;
}
