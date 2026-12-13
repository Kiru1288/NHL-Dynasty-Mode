// Skater ranking, tone and identity helpers used by player tables.
import { UNRANKED_METRICS, competitionRanks, rankLabel } from "../statsCore";
import { firstPresent, fmtPct, getAverageTOIMinutes, hasRealPct, normalizePct, normalizePosition, per82, perGame, safe } from "./format";

export function fmtOverviewShPct(value) {
  if (!hasRealPct(value)) return null;
  return fmtPct(value, 1);
}

export function getOverviewPlayoffLine(team = {}) {
  const value = firstPresent(
    team.playoff_position,
    team.playoff_spot,
    team.playoff_status,
    team.clinched_playoff_spot === true ? "Clinched" : null,
    team.in_playoffs === true ? "In playoffs" : null
  );
  if (value === null || value === undefined || value === "") return "";
  if (typeof value === "boolean") return value ? "Playoff spot" : "";
  return String(value);
}

export function getSkaterRankMap(players, key, direction = "desc") {
  if (UNRANKED_METRICS.has(key)) return new Map();
  return competitionRanks(players, (player) => player?.[key], {
    direction,
    idFn: (player) => String(player.player_id || player.id || player.name),
  });
}

export function getPlayerRank(player, rankMap) {
  return rankMap.get(String(player.player_id || player.id || player.name)) || 0;
}

export function formatRank(rank, total, map = null) {
  if (!rank) return "—";
  const label = map ? rankLabel(rank, map) : String(rank);
  return `${label}${total ? ` of ${total}` : ""}`;
}

export function getMetricTone(metric, value, row = {}) {
  const n = safe(value, 0);

  if (metric === "pts" || metric === "g" || metric === "a" || metric === "p60") {
    if (n >= 1.0) return "elite";
    if (n >= 0.7) return "good";
    if (n >= 0.4) return "neutral";
    return "warn";
  }

  if (metric === "cf_pct" || metric === "xgf_pct" || metric === "gf_pct") {
    const pctValue = normalizePct(value, 0);
    if (pctValue >= 0.55) return "elite";
    if (pctValue >= 0.52) return "good";
    if (pctValue >= 0.48) return "neutral";
    if (pctValue >= 0.45) return "warn";
    return "bad";
  }

  if (metric === "shooting_pct") {
    const pctValue = normalizePct(value, 0);
    if (pctValue >= 0.18) return "elite";
    if (pctValue >= 0.13) return "good";
    if (pctValue >= 0.08) return "neutral";
    return "warn";
  }

  if (metric === "war" || metric === "watr" || metric === "total_impact") {
    if (n >= 3.0) return "elite";
    if (n >= 1.5) return "good";
    if (n >= 0.2) return "neutral";
    if (n >= -0.5) return "warn";
    return "bad";
  }

  if (metric === "discipline") {
    if (n >= 60) return "bad";
    if (n >= 35) return "warn";
    return "neutral";
  }

  if (metric === "toi") {
    if (n >= 21) return "elite";
    if (n >= 18) return "good";
    if (n >= 13) return "neutral";
    return "depth";
  }

  return "";
}

export function getSkaterIdentityLabel(row) {
  const position = normalizePosition(row?.position || row?.pos);
  const ppg = perGame(row?.pts, row?.gp);
  const g82 = per82(row?.g, row?.gp);
  const pts82 = per82(row?.pts, row?.gp);
  const avgToi = getAverageTOIMinutes(row);
  const xgfPct = normalizePct(row?.xgf_pct, 0);
  const cfPct = normalizePct(row?.cf_pct, 0);
  const impact = safe(row?.analytics_rating, 0);
  const hits = safe(row?.hit, 0);
  const blocks = safe(row?.blk, 0);
  const takeaways = safe(row?.takeaways, 0);
  const ppPoints = safe(row?.pp_points, 0);
  const shPoints = safe(row?.sh_points, 0);
  const pkToi = safe(row?.pk_toi_sec, 0);

  if (impact >= 82 && ppg >= 1) return "Franchise Driver";
  if (pts82 >= 90) return "Elite Scoring Star";
  if (g82 >= 40) return "Pure Goal Scorer";
  if (ppPoints >= 12 && ppg >= 0.65) return "Power-Play Weapon";
  if (position === "D" && avgToi >= 22 && xgfPct >= 0.5) return "Top-Pair Driver";
  if (position === "D" && blocks + hits >= 80) return "Shutdown Defender";
  if (xgfPct >= 0.54 && cfPct >= 0.52 && ppg >= 0.55) return "Two-Way Driver";
  if (takeaways >= 25 && xgfPct >= 0.5) return "Puck-Hound Creator";
  if (pkToi > 0 && shPoints > 0) return "PK Threat";
  if (hits >= 70) return "Physical Forechecker";
  if (ppg >= 0.5) return "Middle-Six Producer";
  if (avgToi >= 15) return "Reliable Regular";
  return "Depth Contributor";
}

export function getSkaterRowClass(row) {
  const impact = safe(row?.analytics_rating, 0);
  const ppg = perGame(row?.pts, row?.gp);
  const avgToi = getAverageTOIMinutes(row);

  if (impact >= 82 || ppg >= 1) return "is-star-row";
  if (avgToi >= 20) return "is-usage-row";
  if (safe(row?.rookie, 0) || row?.is_rookie) return "is-rookie-row";
  return "";
}

export function hasUsefulColumnData(players, key, minPositiveRows = 1) {
  const rows = Array.isArray(players) ? players : [];
  return rows.filter((row) => safe(row?.[key], 0) > 0).length >= minPositiveRows;
}

export function hasFaceoffData(players) {
  return (players || []).some((p) => safe(p.fow, 0) + safe(p.fol, 0) > 0);
}

export function getStablePctTone(metric, pctValue, sampleSize = 0) {
  const pctValueNorm = normalizePct(pctValue, 0);

  if (sampleSize > 0 && sampleSize < 5) return "sample";

  if (metric === "gf_pct" && sampleSize > 0 && sampleSize < 8) return "sample";

  if (pctValueNorm >= 0.55) return "elite";
  if (pctValueNorm >= 0.52) return "good";
  if (pctValueNorm >= 0.48) return "neutral";
  if (pctValueNorm >= 0.45) return "warn";
  return "bad";
}

export function getGFPercentSample(row) {
  return safe(row?.gf_on, 0) + safe(row?.ga_on, 0);
}
