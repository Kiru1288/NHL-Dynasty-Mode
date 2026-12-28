/**
 * Universal player overall — one source of truth across Roster, Stats Central,
 * Edit Lines, and Trade Hub.
 *
 * Backend fields (preferred order for display):
 *   base_ovr → ovr → overall
 * Modifiers are a badge (ovr_badge), not part of the number.
 *
 * Scale: values <= 1.5 are treated as 0–1 fractions and mapped to 0–99.
 */

function toFiniteNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function normalizeOverallScale(value) {
  const n = toFiniteNumber(value);
  if (n === null || n <= 0) return 0;
  if (n <= 1.5) return Math.max(1, Math.min(99, Math.round(n * 99)));
  return Math.max(1, Math.min(99, Math.round(n)));
}

function firstPositiveOverall(...candidates) {
  for (const candidate of candidates) {
    const scaled = normalizeOverallScale(candidate);
    if (scaled > 0) return scaled;
  }
  return 0;
}

/**
 * Canonical display overall for a player row from any screen/API shape.
 */
export function getUniversalOverall(player) {
  if (!player || typeof player !== "object") return 0;

  return firstPositiveOverall(
    player.base_ovr,
    player.baseOvr,
    player.sim_ovr,
    player.simOvr,
    player.ovr,
    player.overall,
    player.display_overall,
    player.displayOverall,
    player.rating,
    player.effective_ovr,
    player.effectiveOvr
  );
}

/**
 * Small number beside the overall, e.g. "−3" or "+2". Empty when nothing is applied.
 * Never carries a reason: that lives in the player dossier.
 */
export function getOverallModifierBadge(player) {
  if (!player || typeof player !== "object") return "";
  let total = 0;
  if (Array.isArray(player.ovr_modifiers) && player.ovr_modifiers.length) {
    total = player.ovr_modifiers.reduce((sum, mod) => sum + (Number(mod?.amount) || 0), 0);
  } else {
    const preset = String(player.ovr_badge || player.ovrBadge || "").trim().match(/^([+−-])\s*(\d+)/);
    if (preset) total = Number(preset[2]) * (preset[1] === "+" ? 1 : -1);
  }
  if (!total) return "";
  return total < 0 ? `−${Math.abs(total)}` : `+${total}`;
}

/**
 * Whole points his overall has moved since the season started (the number shown minus where he began).
 * Null when the season-start rating isn't known. Temporary changes are not part of it.
 */
export function getSeasonGrowth(player) {
  const start = normalizeOverallScale(player?.season_start_ovr);
  const now = getUniversalOverall(player);
  if (start && now) return now - start;
  const sent = toFiniteNumber(player?.ovr_change_season ?? player?.season_ovr_delta ?? player?.growth_delta);
  return sent === null ? null : Math.round(sent);
}

/**
 * Pre-modifier / ratings-blend base overall when available.
 */
export function getBaseOverall(player) {
  if (!player || typeof player !== "object") return 0;

  return firstPositiveOverall(
    player.base_ovr,
    player.baseOvr,
    player.true_overall,
    player.trueOverall,
    player.ovr,
    player.overall
  );
}

/**
 * Points dropped from base → current (storyline / rumor / conduct modifiers).
 */
export function getOverallDrop(player) {
  const base = getBaseOverall(player);
  const current = getUniversalOverall(player);
  if (base <= 0 || current <= 0) return 0;
  return Math.max(0, base - current);
}

export function getOverallTooltip(player) {
  const current = getUniversalOverall(player);
  const base = getBaseOverall(player);
  const drop = getOverallDrop(player);

  if (current <= 0) return "Overall rating unavailable";
  const badge = getOverallModifierBadge(player);
  if (badge) return `Overall ${current} · ${badge}`;
  if (drop > 0 && base > 0) {
    return `Overall ${current} (base ${base}, ↓${drop})`;
  }
  return `Overall rating ${current}`;
}

/**
 * Attach universal overall fields onto a player object for consistent UI/sort.
 */
export function withUniversalOverall(player) {
  if (!player || typeof player !== "object") return player;

  const ovr = getUniversalOverall(player);
  const baseOvr = getBaseOverall(player) || ovr;
  const drop = Math.max(0, baseOvr - ovr);

  return {
    ...player,
    ovr,
    overall: ovr,
    base_ovr: baseOvr,
    effective_ovr: ovr,
    overall_drop: drop,
  };
}
