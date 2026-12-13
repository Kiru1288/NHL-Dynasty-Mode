// Payload normalization: backend rows → one consistent skater/goalie/team shape.
import { useMemo } from "react";
import { useFranchiseState } from "../../game/GameUIContext";
import { mergePlayerHeadshotIdentity, pickHeadshotIdentityFields } from "../../utils/playerHeadshots";
import { getBaseOverall, getOverallDrop, getUniversalOverall } from "../../utils/playerOverall";
import { attachLogosToTeamRows, attachTeamLogosToRows } from "../../utils/teamLogos";
import { attachTeamLeagueRanks, deriveTeamAnalyticsFromPlayerLedger, firstPresent, getAverageTOIMinutes, hasRealNumber, hasRealPct, isGoalieRow, normalizePct, normalizePdo, normalizePosition, pct, per60, perGame, pickStat, pickString, playerId, playerName, safe, safeInt, safeString, sortRows, teamIdFromInfo, teamNameFromInfo } from "./format";
import { normalizeTeamIdentity } from "./teamModel";

/* =========================================================
   PAYLOAD SHAPE HELPERS
========================================================= */

function getStatsPayload(franchiseState) {
  const state = franchiseState || {};

  const statsCentral = state.stats_central || {};
  const analytics = state.analytics || {};
  const playerAnalytics = state.player_analytics || {};
  const fullAnalytics = state.full_analytics || {};
  const teamAnalytics = state.team_analytics || {};

  return {
    ...analytics,
    ...playerAnalytics,
    ...fullAnalytics,
    ...teamAnalytics,
    ...statsCentral,
  };
}

function collectRows(...groups) {
  const out = [];

  for (const group of groups) {
    if (Array.isArray(group)) {
      for (const row of group) {
        if (row && typeof row === "object") out.push(row);
      }
    }
  }

  return out;
}

function uniqueById(rows, fallbackPrefix = "row") {
  const seen = new Set();
  const out = [];

  (rows || []).forEach((row, index) => {
    const id = pickString(
      row?.player_id,
      row?.id,
      row?.pid,
      row?.team_id,
      row?.abbrev,
      `${fallbackPrefix}_${index}`
    );

    if (seen.has(id)) return;
    seen.add(id);
    out.push(row);
  });

  return out;
}

function normalizeGameRow(game, index = 0) {
  const homeId = pickString(game?.home_id, game?.home_team_id, game?.home, game?.home_team, "HOME");
  const awayId = pickString(game?.away_id, game?.away_team_id, game?.away, game?.away_team, "AWAY");

  return {
    ...game,
    game_id: pickString(game?.game_id, game?.id, `${game?.day || "d"}_${homeId}_${awayId}_${index}`),
    day: safeInt(firstPresent(game?.day, game?.calendar_day, game?.date), 0),
    calendar_iso: pickString(game?.calendar_iso, game?.iso, game?.date_iso, ""),
    home_id: homeId,
    away_id: awayId,
    home_name: pickString(game?.home_name, game?.home_team_name, game?.home_team, homeId),
    away_name: pickString(game?.away_name, game?.away_team_name, game?.away_team, awayId),
    home_goals: safeInt(game?.home_goals, 0),
    away_goals: safeInt(game?.away_goals, 0),
    home_shots: safeInt(game?.home_shots, 0),
    away_shots: safeInt(game?.away_shots, 0),
    home_xg: safe(game?.home_xg, 0),
    away_xg: safe(game?.away_xg, 0),
    overtime: Boolean(game?.overtime),
    shootout: Boolean(game?.shootout),
  };
}

/* =========================================================
   SKATER NORMALIZATION
========================================================= */

export function normalizeSkater(row, index, teamId) {
  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);

  const g = safeInt(firstPresent(row?.g, row?.goals), 0);
  const a = safeInt(firstPresent(row?.a, row?.assists), 0);

  /*
    The backend analytics file is supposed to make:
    points = goals + assists.

    The frontend still calculates g + a as a safety fallback,
    but does not create random/scaled scoring.
  */
  const ptsBackend = firstPresent(row?.pts, row?.points);
  const pts = ptsBackend !== undefined ? safeInt(ptsBackend, g + a) : g + a;

  const sog = safeInt(firstPresent(row?.sog, row?.shots, row?.shots_on_goal), 0);
  const missedShots = safeInt(firstPresent(row?.missed_shots, row?.miss), 0);
  const blockedAttemptsFor = safeInt(
    firstPresent(row?.blocked_attempts_for, row?.blocked_shot_attempts_for, row?.bsf),
    0
  );

  const totalShotAttempts = safeInt(
    firstPresent(row?.total_shot_attempts, row?.total_shots, row?.shot_attempts),
    sog + missedShots + blockedAttemptsFor
  );

  const pim = safeInt(firstPresent(row?.pim, row?.pims, row?.penalty_minutes), 0);
  const hit = safeInt(firstPresent(row?.hit, row?.hits), 0);
  const blk = safeInt(firstPresent(row?.blk, row?.blocks, row?.blocked_shots), 0);

  const takeaways = safeInt(firstPresent(row?.tak, row?.takeaways, row?.tk), 0);
  const giveaways = safeInt(firstPresent(row?.giv, row?.giveaways, row?.gv), 0);

  const ppg = safeInt(firstPresent(row?.ppg, row?.power_play_goals), 0);
  const ppa = safeInt(firstPresent(row?.ppa, row?.power_play_assists), 0);
  const shg = safeInt(firstPresent(row?.shg, row?.short_handed_goals), 0);
  const sha = safeInt(firstPresent(row?.sha, row?.short_handed_assists), 0);

  const gwg = safeInt(firstPresent(row?.gwg, row?.game_winning_goals), 0);
  const otg = safeInt(firstPresent(row?.otg, row?.overtime_goals), 0);

  const fow = safeInt(firstPresent(row?.fow, row?.faceoff_wins), 0);
  const fol = safeInt(firstPresent(row?.fol, row?.faceoff_losses), 0);

  const toiSec = pickStat(row?.toi_sec, row?.time_on_ice_sec, 0);
  const toiMinFromSec = toiSec > 0 ? toiSec / 60 : 0;
  const toiMin = pickStat(row?.toi, row?.toi_min, row?.time_on_ice, toiMinFromSec, 0);

  const evToiSec = pickStat(row?.ev_toi_sec, row?.even_strength_toi_sec, 0);
  const ppToiSec = pickStat(row?.pp_toi_sec, row?.power_play_toi_sec, 0);
  const pkToiSec = pickStat(row?.pk_toi_sec, row?.penalty_kill_toi_sec, 0);

  const cf = pickStat(row?.cf, row?.corsi_for, row?.shot_attempts_for, 0);
  const ca = pickStat(row?.ca, row?.corsi_against, row?.shot_attempts_against, 0);

  const ff = pickStat(row?.ff, row?.fenwick_for, 0);
  const fa = pickStat(row?.fa, row?.fenwick_against, 0);

  const xgf = pickStat(row?.xgf, row?.expected_goals_for, row?.on_ice_xgf, 0);
  const xga = pickStat(row?.xga, row?.expected_goals_against, row?.on_ice_xga, 0);

  const ixg = pickStat(
    row?.ixg,
    row?.individual_xg,
    row?.individual_expected_goals,
    row?.xg,
    0
  );

  const xa = pickStat(row?.xa, row?.expected_assists, 0);

  const gfOn = pickStat(row?.gf_on, row?.on_ice_gf, row?.goals_for_on_ice, 0);
  const gaOn = pickStat(row?.ga_on, row?.on_ice_ga, row?.goals_against_on_ice, 0);

  const onIceShotsFor = pickStat(row?.on_ice_shots_for, row?.shots_for_on_ice, row?.sf_on, 0);
  const onIceShotsAgainst = pickStat(
    row?.on_ice_shots_against,
    row?.shots_against_on_ice,
    row?.sa_on,
    0
  );

  const scf = pickStat(row?.scf, row?.scoring_chances_for, 0);
  const sca = pickStat(row?.sca, row?.scoring_chances_against, 0);
  const hdcf = pickStat(row?.hdcf, row?.high_danger_chances_for, 0);
  const hdca = pickStat(row?.hdca, row?.high_danger_chances_against, 0);

  const cfSample = cf + ca;
  const cfPctRaw = firstPresent(row?.cf_pct, row?.corsi_pct, row?.corsi_percentage, row?.corsi_for_pct, row?.cf_percentage);
  const cfPct =
    cfSample > 0 && cf > 0 && ca > 0
      ? pct(cf, cfSample)
      : cfPctRaw !== undefined
        ? normalizePct(cfPctRaw)
        : undefined;

  const ffPct =
    ff > 0 && fa > 0
      ? pct(ff, ff + fa)
      : firstPresent(row?.ff_pct, row?.fenwick_pct, row?.fenwick_percentage) !== undefined
        ? normalizePct(firstPresent(row?.ff_pct, row?.fenwick_pct, row?.fenwick_percentage))
        : undefined;

  const xgfPctGp = safeInt(firstPresent(row?.xgf_pct_gp), 0);
  const xgfPctSum = pickStat(row?.xgf_pct_sum, 0);
  const xgfSample = xgf + xga;
  const xgfPctRaw = firstPresent(row?.xgf_pct, row?.expected_goals_pct, row?.expected_goals_for_pct);
  const xgfPct =
    xgfSample > 0 && xgf > 0 && xga > 0
      ? pct(xgf, xgfSample)
      : xgfPctGp > 0
        ? xgfPctSum / xgfPctGp
        : xgfPctRaw !== undefined
          ? normalizePct(xgfPctRaw)
          : undefined;

  const gfSample = gfOn + gaOn;
  const gfPct =
    gfSample > 0
      ? pct(gfOn, gfSample)
      : undefined;

  // Rates always follow the counting stats on this row; stale backend rate fields
  // (prior season / pre-reset ledger) made 1-GP rows show 82-game rates.
  const shootingPct =
    sog > 0
      ? pct(g, sog)
      : firstPresent(row?.shooting_pct, row?.sh_pct) !== undefined && gp === 0
        ? normalizePct(firstPresent(row?.shooting_pct, row?.sh_pct))
        : 0;

  const faceoffPct =
    firstPresent(row?.faceoff_pct, row?.fo_pct) !== undefined
      ? normalizePct(firstPresent(row?.faceoff_pct, row?.fo_pct))
      : pct(fow, fow + fol);

  // No games means no rate. Zero here read as a measured 0.00 P/GP.
  const pPerGp = gp > 0 ? perGame(pts, gp) : null;
  const gPerGp = gp > 0 ? perGame(g, gp) : null;
  const aPerGp = gp > 0 ? perGame(a, gp) : null;

  const pointsPer60Raw = firstPresent(row?.points_per_60, row?.pts_per_60, row?.p60);
  const goalsPer60Raw = firstPresent(row?.goals_per_60, row?.g_per_60);
  const assistsPer60Raw = firstPresent(row?.assists_per_60, row?.a_per_60);
  const hasToi = safe(toiMin, 0) > 0;
  const pointsPer60 = hasRealNumber(pointsPer60Raw) && hasToi ? Number(pointsPer60Raw) : hasToi ? per60(pts, toiMin) : null;
  const goalsPer60 = hasRealNumber(goalsPer60Raw) && hasToi ? Number(goalsPer60Raw) : hasToi ? per60(g, toiMin) : null;
  const assistsPer60 = hasRealNumber(assistsPer60Raw) && hasToi ? Number(assistsPer60Raw) : hasToi ? per60(a, toiMin) : null;

  const finishing = hasRealNumber(row?.finishing) ? Number(row.finishing) : null;
  const shotQuality = hasRealNumber(row?.shot_quality) ? Number(row.shot_quality) : (hasRealNumber(row?.xg_per_shot) ? Number(row.xg_per_shot) : null);

  const offensiveImpact = pickStat(row?.offensive_impact, row?.offense_score, 0);
  const defensiveImpact = pickStat(row?.defensive_impact, row?.defense_score, 0);
  const specialTeamsImpact = pickStat(row?.special_teams_impact, 0);
  const transitionImpact = pickStat(row?.transition_impact, 0);
  const clutchScore = pickStat(row?.clutch_score, row?.clutch_impact, 0);

  const analyticsRatingRaw = hasRealNumber(row?.analytics_rating)
    ? Number(row.analytics_rating)
    : (hasRealNumber(row?.impact_score) ? Number(row.impact_score) : null);
  const analyticsRating = analyticsRatingRaw !== null && analyticsRatingRaw > 0 ? analyticsRatingRaw : null;
  const warRaw = firstPresent(row?.war, row?.total_impact, row?.watr, row?.WATR);
  // Always show computed WAR when present. war_valid is a sample-size flag for
  // awards/qualified leaderboards — hiding it early-season made every row look like 0.00
  // (especially once null was mis-formatted as 0.00).
  const war = hasRealNumber(warRaw) ? Number(warRaw) : null;
  const warValid = row?.war_valid !== false;

  const roleLabel = pickString(
    row?.role_label,
    row?.role,
    row?.deployment_role,
    row?.line_role,
    "Regular"
  );

  const archetype = pickString(
    row?.analytics_archetype,
    row?.player_type,
    row?.playstyle,
    row?.archetype,
    roleLabel
  );

  const position = normalizePosition(firstPresent(row?.position, row?.pos, "F"));

  return {
    ...row,

    _kind: "skater",
    _index: index,

    player_id: playerId(row, index),
    id: playerId(row, index),
    name: playerName(row),
    player_name: playerName(row),

    team_id: pickString(row?.team_id, row?.team, teamId),
    team: pickString(row?.team, row?.team_id, teamId),
    team_name: pickString(row?.team_name, row?.team_full_name),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev),

    position,
    pos: position,

    gp,
    games_played: gp,

    g,
    goals: g,
    a,
    assists: a,
    pts,
    points: pts,

    primary_assists:
      firstPresent(
        row?.primary_assists,
        row?.primary_a,
        row?.a1
      ) !== undefined
        ? safeInt(
            firstPresent(
              row?.primary_assists,
              row?.primary_a,
              row?.a1
            ),
            0
          )
        : null,
    secondary_assists:
      firstPresent(
        row?.secondary_assists,
        row?.secondary_a,
        row?.a2
      ) !== undefined
        ? safeInt(
            firstPresent(
              row?.secondary_assists,
              row?.secondary_a,
              row?.a2
            ),
            0
          )
        : null,
    primary_points:
      firstPresent(row?.primary_points) !== undefined
        ? safeInt(row?.primary_points, 0)
        : firstPresent(
              row?.primary_assists,
              row?.primary_a,
              row?.a1
            ) !== undefined
          ? g +
            safeInt(
              firstPresent(
                row?.primary_assists,
                row?.primary_a,
                row?.a1
              ),
              0
            )
          : null,

    sog,
    shots: sog,
    shots_on_goal: sog,
    missed_shots: missedShots,
    blocked_attempts_for: blockedAttemptsFor,
    total_shot_attempts: totalShotAttempts,
    shooting_pct: shootingPct,
    sh_pct: shootingPct,

    pim,
    pims: pim,
    penalty_minutes: pim,

    hit,
    hits: hit,

    blk,
    blocks: blk,
    blocked_shots: blk,

    takeaways,
    tak: takeaways,
    giveaways,
    giv: giveaways,

    ppg,
    power_play_goals: ppg,
    ppa,
    power_play_assists: ppa,
    pp_points: safeInt(firstPresent(row?.pp_points), ppg + ppa),

    shg,
    short_handed_goals: shg,
    sha,
    short_handed_assists: sha,
    sh_points: safeInt(firstPresent(row?.sh_points), shg + sha),

    gwg,
    game_winning_goals: gwg,
    otg,
    overtime_goals: otg,

    fow,
    faceoff_wins: fow,
    fol,
    faceoff_losses: fol,
    faceoff_pct: faceoffPct,
    fo_pct: faceoffPct,

    plus_minus: (() => {
      const raw = firstPresent(row?.plus_minus, row?.pm, row?.plusMinus, row?.["+/-"], row?.goal_differential_on_ice);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),
    pm: (() => {
      const raw = firstPresent(row?.plus_minus, row?.pm, row?.plusMinus, row?.["+/-"]);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),
    plusMinus: (() => {
      const raw = firstPresent(row?.plus_minus, row?.plusMinus, row?.pm, row?.["+/-"]);
      if (raw !== undefined && raw !== null && raw !== "") return safeInt(raw, 0);
      const gf = Number(firstPresent(row?.gf_on, row?.on_ice_gf) ?? 0) || 0;
      const ga = Number(firstPresent(row?.ga_on, row?.on_ice_ga) ?? 0) || 0;
      return Math.round(gf - ga);
    })(),

    toi_sec: toiSec,
    toi: toiMin,
    toi_min: toiMin,
    ev_toi_sec: evToiSec,
    pp_toi_sec: ppToiSec,
    pk_toi_sec: pkToiSec,

    cf,
    corsi_for: cf,
    ca,
    corsi_against: ca,
    cf_pct: cfPct,
    corsi_pct: cfPct,

    ff,
    fenwick_for: ff,
    fa,
    fenwick_against: fa,
    ff_pct: ffPct,
    fenwick_pct: ffPct,

    xgf,
    expected_goals_for: xgf,
    xga,
    expected_goals_against: xga,
    xgf_pct: xgfPct,

    ixg,
    individual_xg: ixg,
    xa,
    expected_assists: xa,

    gf_on: gfOn,
    on_ice_gf: gfOn,
    ga_on: gaOn,
    on_ice_ga: gaOn,
    gf_pct: gfPct,

    on_ice_shots_for: onIceShotsFor,
    on_ice_shots_against: onIceShotsAgainst,

    scf,
    scoring_chances_for: scf,
    sca,
    scoring_chances_against: sca,
    hdcf,
    high_danger_chances_for: hdcf,
    hdca,
    high_danger_chances_against: hdca,

    points_per_game: pPerGp,
    pts_per_game: pPerGp,
    goals_per_game: gPerGp,
    assists_per_game: aPerGp,

    points_per_60: pointsPer60,
    goals_per_60: goalsPer60,
    assists_per_60: assistsPer60,

    shot_quality: shotQuality,
    finishing,

    offensive_impact: offensiveImpact,
    defensive_impact: defensiveImpact,
    special_teams_impact: specialTeamsImpact,
    transition_impact: transitionImpact,
    clutch_score: clutchScore,

    analytics_rating: analyticsRating,
    impact_score: analyticsRating,
    war,
    war_valid: warValid,
    watr: war,
    WATR: war,
    total_impact: war,

    role_label: roleLabel,
    analytics_archetype: archetype,

    age: safeInt(row?.age, 0),
    rookie: Boolean(row?.rookie || row?.is_rookie),
    is_rookie: Boolean(row?.rookie || row?.is_rookie),

    cap_hit: pickStat(row?.cap_hit, row?.cap_hit_millions, row?.salary, 0),
    overall: safeInt(firstPresent(row?.overall, row?.ovr, row?.effective_ovr), 0),
    ovr: safeInt(firstPresent(row?.ovr, row?.overall, row?.effective_ovr), 0),
    potential: pickStat(row?.potential, 0),
    ...pickHeadshotIdentityFields(row),
  };
}

/* =========================================================
   GOALIE NORMALIZATION
========================================================= */

export function normalizeGoalie(row, index, teamId) {
  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);
  const starts = safeInt(firstPresent(row?.starts, row?.gs), gp);

  const wins = safeInt(firstPresent(row?.wins, row?.w), 0);
  const losses = safeInt(firstPresent(row?.losses, row?.l), 0);
  const otl = safeInt(firstPresent(row?.otl, row?.ot), 0);

  const sa = safeInt(firstPresent(row?.sa, row?.shots_against), 0);
  const ga = safeInt(firstPresent(row?.ga, row?.goals_against), 0);
  const savesRaw = firstPresent(row?.saves);
  const saves = savesRaw !== undefined ? safeInt(savesRaw, 0) : Math.max(0, sa - ga);

  const toiSec = pickStat(row?.toi_sec, row?.time_on_ice_sec, 0);
  const toiMinFromSec = toiSec > 0 ? toiSec / 60 : 0;
  const toiMin = pickStat(row?.toi, row?.toi_min, row?.time_on_ice, toiMinFromSec, gp * 60);

  // Counting stats win over a stored rate: SV% = saves / shots against.
  const svPctStored = firstPresent(row?.sv_pct, row?.save_pct, row?.sv);
  const svPct =
    sa > 0
      ? Math.max(0, sa - ga) / sa
      : gp > 0 && hasRealNumber(svPctStored)
        ? normalizePct(svPctStored)
        : null;

  const gaaStored = firstPresent(row?.gaa, row?.goals_against_average);
  const gaa =
    gp <= 0
      ? null
      : toiMin > 0 && (sa > 0 || ga > 0)
        ? (ga * 60) / toiMin
        : hasRealNumber(gaaStored)
          ? Number(gaaStored)
          : null;

  const xga = hasRealNumber(row?.xga)
    ? Number(row.xga)
    : hasRealNumber(row?.goalie_xga)
      ? Number(row.goalie_xga)
      : hasRealNumber(row?.expected_goals_against)
        ? Number(row.expected_goals_against)
        : null;
  const gsaa = pickStat(row?.gsaa, row?.goals_saved_above_average, 0);
  const gsaxValid = row?.gsax_valid === true || (xga != null && xga > 0);
  const gsaxFromRow = hasRealNumber(row?.gsax) ? Number(row.gsax) : null;
  const gsax =
    gsaxValid && gsaxFromRow != null
      ? gsaxFromRow
      : gsaxValid && xga != null
        ? xga - ga
        : hasRealNumber(gsaa)
          ? Number(gsaa)
          : null;

  const qualityStarts = safeInt(firstPresent(row?.quality_starts, row?.qs), 0);
  const badStarts = safeInt(firstPresent(row?.bad_starts), 0);

  const qualityStartPct =
    firstPresent(row?.quality_start_pct, row?.qs_pct) !== undefined
      ? normalizePct(firstPresent(row?.quality_start_pct, row?.qs_pct))
      : pct(qualityStarts, starts);

  const hdSvPctRaw = firstPresent(row?.hd_sv_pct, row?.high_danger_save_pct);
  const mdSvPctRaw = firstPresent(row?.md_sv_pct, row?.medium_danger_save_pct);
  const ldSvPctRaw = firstPresent(row?.ld_sv_pct, row?.low_danger_save_pct);
  const hdSvPct = hdSvPctRaw !== undefined ? normalizePct(hdSvPctRaw) : null;
  const mdSvPct = mdSvPctRaw !== undefined ? normalizePct(mdSvPctRaw) : null;
  const ldSvPct = ldSvPctRaw !== undefined ? normalizePct(ldSvPctRaw) : null;

  const analyticsRatingRaw = hasRealNumber(row?.analytics_rating)
    ? Number(row.analytics_rating)
    : (hasRealNumber(row?.goalie_rating) ? Number(row.goalie_rating) : (hasRealNumber(row?.impact_score) ? Number(row.impact_score) : null));
  const analyticsRating = analyticsRatingRaw !== null && analyticsRatingRaw > 0 ? analyticsRatingRaw : null;
  const warRaw = firstPresent(row?.war, row?.total_impact, row?.watr, row?.WATR);
  const war = hasRealNumber(warRaw) ? Number(warRaw) : null;

  return {
    ...row,

    _kind: "goalie",
    _index: index,

    player_id: playerId(row, index),
    id: playerId(row, index),
    name: playerName(row),
    player_name: playerName(row),

    team_id: pickString(row?.team_id, row?.team, teamId),
    team: pickString(row?.team, row?.team_id, teamId),
    team_name: pickString(row?.team_name, row?.team_full_name),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev),

    position: "G",
    pos: "G",

    gp,
    games_played: gp,
    starts,

    wins,
    w: wins,
    losses,
    l: losses,
    otl,

    sa,
    shots_against: sa,
    ga,
    goals_against: ga,
    saves,

    sv_pct: svPct,
    save_pct: svPct,
    gaa,

    so: safeInt(firstPresent(row?.so, row?.shutouts), 0),
    shutouts: safeInt(firstPresent(row?.so, row?.shutouts), 0),

    toi_sec: toiSec,
    toi: toiMin,
    toi_min: toiMin,

    xga,
    expected_goals_against: xga,
    gsax,
    goals_saved_above_expected: gsax,
    gsaa,

    quality_starts: qualityStarts,
    quality_start_pct: qualityStartPct,
    bad_starts: badStarts,

    hd_sv_pct: hdSvPct,
    md_sv_pct: mdSvPct,
    ld_sv_pct: ldSvPct,

    rebound_control_pct: normalizePct(row?.rebound_control_pct, 0),

    analytics_rating: analyticsRating,
    impact_score: analyticsRating,
    war,
    watr: war,
    WATR: war,
    total_impact: war,

    role_label: pickString(row?.role_label, row?.role, "Goalie"),
    analytics_archetype: pickString(row?.analytics_archetype, row?.goalie_style, row?.archetype, "Goalie"),

    age: safeInt(row?.age, 0),
    rookie: Boolean(row?.rookie || row?.is_rookie),
    is_rookie: Boolean(row?.rookie || row?.is_rookie),

    cap_hit: pickStat(row?.cap_hit, row?.cap_hit_millions, row?.salary, 0),
    overall: safeInt(firstPresent(row?.overall, row?.ovr, row?.effective_ovr), 0),
    ovr: safeInt(firstPresent(row?.ovr, row?.overall, row?.effective_ovr), 0),
    potential: pickStat(row?.potential, 0),
    ...pickHeadshotIdentityFields(row),
  };
}

/* =========================================================
   TEAM NORMALIZATION
========================================================= */

export function normalizeTeam(row, index = 0) {
  const teamId = pickString(row?.team_id, row?.id, row?.abbrev, row?.abbr, row?.name, `T${index + 1}`);

  const gp = safeInt(firstPresent(row?.gp, row?.games_played, row?.games), 0);
  const wins = safeInt(firstPresent(row?.wins, row?.w), 0);
  const losses = safeInt(firstPresent(row?.losses, row?.l), 0);
  const otl = safeInt(firstPresent(row?.otl, row?.ot), 0);
  const points = safeInt(firstPresent(row?.points, row?.pts), wins * 2 + otl);

  const gf = safeInt(firstPresent(row?.gf, row?.goals_for), 0);
  const ga = safeInt(firstPresent(row?.ga, row?.goals_against), 0);

  const sf = safeInt(firstPresent(row?.sf, row?.shots_for), 0);
  const sa = safeInt(firstPresent(row?.sa, row?.shots_against), 0);

  const ppg = safeInt(firstPresent(row?.ppg, row?.power_play_goals), 0);
  const ppo = safeInt(firstPresent(row?.ppo, row?.power_play_opportunities), 0);
  const ppga = safeInt(firstPresent(row?.ppga, row?.power_play_goals_against), 0);
  const oppPpo = safeInt(
    firstPresent(row?.opp_ppo, row?.opp_power_play_opportunities, row?.times_shorthanded),
    0
  );

  const cf = pickStat(row?.cf, row?.corsi_for, row?.shot_attempts_for, 0);
  const ca = pickStat(row?.ca, row?.corsi_against, row?.shot_attempts_against, 0);
  const ff = pickStat(row?.ff, row?.fenwick_for, row?.unblocked_attempts_for, 0);
  const fa = pickStat(row?.fa, row?.fenwick_against, row?.unblocked_attempts_against, 0);
  const xgf = pickStat(row?.xgf, row?.expected_goals_for, 0);
  const xga = pickStat(row?.xga, row?.expected_goals_against, 0);

  const shPct =
    firstPresent(row?.sh_pct, row?.shooting_pct) !== undefined
      ? normalizePct(firstPresent(row?.sh_pct, row?.shooting_pct))
      : sf > 0
        ? pct(gf, sf)
        : undefined;

  const svPct =
    firstPresent(row?.sv_pct, row?.save_pct) !== undefined
      ? normalizePct(firstPresent(row?.sv_pct, row?.save_pct))
      : sa > 0
        ? pct(sa - ga, sa)
        : undefined;

  const ppPct =
    firstPresent(row?.pp_pct, row?.power_play_pct) !== undefined
      ? normalizePct(firstPresent(row?.pp_pct, row?.power_play_pct))
      : ppo > 0
        ? pct(ppg, ppo)
        : undefined;

  const pkPctRaw = firstPresent(row?.pk_pct, row?.penalty_kill_pct);
  const pkPct =
    oppPpo > 0
      ? pkPctRaw !== undefined
        ? normalizePct(pkPctRaw)
        : 1 - pct(ppga, oppPpo)
      : undefined;

  const cfSample = cf + ca;
  // Require both sides — CF-only (light-sim artifact) must not become 100%.
  const cfPctRaw = firstPresent(row?.cf_pct, row?.corsi_pct, row?.corsi_for_pct, row?.cf_percentage);
  const cfPct =
    cfSample > 0 && cf > 0 && ca > 0
      ? pct(cf, cfSample)
      : cfPctRaw !== undefined
        ? normalizePct(cfPctRaw)
        : undefined;

  const ffPct =
    ff > 0 && fa > 0
      ? pct(ff, ff + fa)
      : firstPresent(row?.ff_pct, row?.fenwick_pct) !== undefined
        ? normalizePct(firstPresent(row?.ff_pct, row?.fenwick_pct))
        : undefined;

  const xgfPctGp = safeInt(firstPresent(row?.xgf_pct_gp), 0);
  const xgfPctSum = pickStat(row?.xgf_pct_sum, 0);
  const xgfSample = xgf + xga;
  const xgfPctRaw = firstPresent(row?.xgf_pct, row?.expected_goals_pct, row?.expected_goals_for_pct);
  const xgfPct =
    xgfSample > 0 && xgf > 0 && xga > 0
      ? pct(xgf, xgfSample)
      : xgfPctGp > 0
        ? xgfPctSum / xgfPctGp
        : xgfPctRaw !== undefined
          ? normalizePct(xgfPctRaw)
          : undefined;

  // Zero xGF with no against sample is missing data, not a real 0.0 season.
  const xgfDisplay = xgf > 0 ? xgf : undefined;
  const xgaDisplay = xga > 0 ? xga : undefined;

  const pdo =
    firstPresent(row?.pdo) !== undefined && (row?.pdo_valid !== false || (hasRealNumber(shPct) && hasRealNumber(svPct)))
      ? normalizePdo(row?.pdo)
      : hasRealNumber(shPct) && hasRealNumber(svPct)
        ? (shPct + svPct) * 100
        : undefined;

  return {
    ...row,

    _kind: "team",
    _index: index,

    team_id: teamId,
    id: teamId,
    name: pickString(row?.name, row?.team_name, row?.full_name, teamId),
    abbrev: pickString(row?.abbrev, row?.abbr, row?.team_abbrev, row?.team_abbr),
    team_abbrev: pickString(row?.team_abbrev, row?.team_abbr, row?.abbrev, row?.abbr),

    gp,
    games_played: gp,

    win_pct: gp > 0 ? wins / gp : undefined,
    points_pct: gp > 0 ? points / (gp * 2) : undefined,

    gf_per_game: gp > 0 ? gf / gp : undefined,
    ga_per_game: gp > 0 ? ga / gp : undefined,
    sf_per_game: gp > 0 ? sf / gp : undefined,
    sa_per_game: gp > 0 ? sa / gp : undefined,

    wins,
    w: wins,
    losses,
    l: losses,
    otl,
    points,
    pts: points,

    gf,
    goals_for: gf,
    ga,
    goals_against: ga,
    goal_diff: safeInt(firstPresent(row?.goal_diff, row?.gd), gf - ga),

    sf,
    shots_for: sf,
    sa,
    shots_against: sa,

    ppg,
    power_play_goals: ppg,
    ppo,
    power_play_opportunities: ppo,
    ppga,
    opp_ppo: oppPpo,

    pp_pct: ppPct,
    power_play_pct: ppPct,
    pk_pct: pkPct,
    penalty_kill_pct: pkPct,

    cf,
    ca,
    ff,
    fa,
    xgf: xgfDisplay,
    xga: xgaDisplay,

    sh_pct: shPct,
    shooting_pct: shPct,
    sv_pct: svPct,
    save_pct: svPct,
    pdo,

    cf_pct: cfPct,
    corsi_pct: cfPct,
    ff_pct: ffPct,
    fenwick_pct: ffPct,
    xgf_pct: xgfPct,

    analytics_rating: pickStat(row?.analytics_rating, row?.team_rating, row?.impact_score, 0),

    division_rank: safeInt(firstPresent(row?.division_rank, row?.div_rank), 0),
    conference_rank: safeInt(firstPresent(row?.conference_rank, row?.conf_rank), 0),
    league_rank: safeInt(firstPresent(row?.league_rank), 0),

    division: pickString(row?.division, ""),
    conference: pickString(row?.conference, ""),
  };
}

/* =========================================================
   FRONTEND IMPACT FALLBACKS
========================================================= */




export function getAnalyticsTone(value) {
  const n = safe(value, 0);

  if (n >= 74) return "elite";
  if (n >= 62) return "good";
  if (n >= 48) return "neutral";
  if (n >= 36) return "warn";
  return "bad";
}

/* =========================================================
   FULL STATS CENTRAL NORMALIZATION
========================================================= */

export function normalizeStatsCentral(franchiseState) {
  const state = franchiseState || {};
  const payload = getStatsPayload(state);

  const teamInfo = state.team || state.user_team || payload.team_info || payload.user_team || {};
  const teamId = teamIdFromInfo(teamInfo);

  const rawPlayers = collectRows(
    payload.players,
    payload.skaters,
    payload.player_rows,
    payload.enriched_players,
    payload.league_leaders,
    payload.user_team_skaters,
    payload.my_skaters,
    payload.team_skaters
  );

  const rawGoalies = collectRows(
    payload.goalies,
    payload.goalie_rows,
    payload.enriched_goalies,
    payload.user_team_goalies,
    payload.my_goalies,
    payload.team_goalies
  );

  const mixedSkaters = rawPlayers.filter((p) => !isGoalieRow(p));
  const mixedGoalies = rawPlayers.filter((p) => isGoalieRow(p));

  const skaters = uniqueById(mixedSkaters, "skater").map((p, index) =>
    normalizeSkater(p, index, teamId)
  );

  const goalies = uniqueById([...rawGoalies, ...mixedGoalies], "goalie").map((p, index) =>
    normalizeGoalie(p, index, teamId)
  );

  const userSkaterRaw = collectRows(
    payload.user_team_skaters,
    payload.my_skaters,
    payload.team_skaters
  );

  const userGoalieRaw = collectRows(
    payload.user_team_goalies,
    payload.my_goalies,
    payload.team_goalies
  );

  const rosterRows = Array.isArray(state?.roster) ? state.roster : [];
  const rosterSkaterIds = new Set(
    rosterRows
      .filter(
        (row) =>
          normalizePosition(firstPresent(row?.position, row?.pos, "F")) !== "G"
      )
      .map((row) =>
        pickString(row?.player_id, row?.playerId, row?.id, row?.pid, "")
      )
      .filter(Boolean)
  );
  const rosterGoalieIds = new Set(
    rosterRows
      .filter(
        (row) =>
          normalizePosition(firstPresent(row?.position, row?.pos, "")) === "G"
      )
      .map((row) =>
        pickString(row?.player_id, row?.playerId, row?.id, row?.pid, "")
      )
      .filter(Boolean)
  );

  // The user-team lists can carry a short (playoff / single-game) ledger; the league
  // regular-season row is the authority whenever the same player is in it.
  const leagueRawById = new Map();
  [...mixedSkaters, ...rawGoalies, ...mixedGoalies].forEach((row) => {
    const id = pickString(row?.player_id, row?.id, row?.pid, "");
    if (id && !leagueRawById.has(id)) leagueRawById.set(id, row);
  });
  const preferLeagueRow = (row) => {
    const id = pickString(row?.player_id, row?.id, row?.pid, "");
    const league = id ? leagueRawById.get(id) : null;
    return league ? { ...row, ...league } : row;
  };

  const userSkaterRowsByPayload = userSkaterRaw.length
    ? uniqueById(userSkaterRaw.filter((p) => !isGoalieRow(p)).map(preferLeagueRow), "user_skater")
    : skaters.filter((p) => String(p.team_id) === String(teamId) || String(p.team) === String(teamId));
  const userGoalieRowsByPayload = userGoalieRaw.length
    ? uniqueById(userGoalieRaw.map(preferLeagueRow), "user_goalie")
    : goalies.filter((p) => String(p.team_id) === String(teamId) || String(p.team) === String(teamId));

  const userSkatersMerged = uniqueById(
    [
      ...userSkaterRowsByPayload,
      ...skaters.filter((p) =>
        rosterSkaterIds.has(
          pickString(p?.player_id, p?.playerId, p?.id, p?.pid, "")
        )
      ),
    ],
    "user_skater_merged"
  );
  const userGoaliesMerged = uniqueById(
    [
      ...userGoalieRowsByPayload,
      ...goalies.filter((p) =>
        rosterGoalieIds.has(
          pickString(p?.player_id, p?.playerId, p?.id, p?.pid, "")
        )
      ),
    ],
    "user_goalie_merged"
  );

  // Before opening night the stat ledger has no lines yet; the club still has a
  // roster. Rostered players without a line appear with zero counts and no rates.
  const rowIdOf = (row) => pickString(row?.player_id, row?.playerId, row?.id, row?.pid, "");
  const seenSkaterIds = new Set(userSkatersMerged.map(rowIdOf));
  const seenGoalieIds = new Set(userGoaliesMerged.map(rowIdOf));
  const rosterOnly = (row) => ({
    player_id: rowIdOf(row),
    name: row?.name || row?.player_name,
    position: firstPresent(row?.position, row?.pos),
    team_id: teamId,
    jersey_number: firstPresent(row?.jersey_number, row?.number),
    overall: row?.overall,
    age: row?.age,
    gp: 0,
  });
  rosterRows.forEach((row) => {
    const id = rowIdOf(row);
    if (!id) return;
    const isG = normalizePosition(firstPresent(row?.position, row?.pos, "")) === "G";
    if (isG && !seenGoalieIds.has(id)) {
      userGoaliesMerged.push(rosterOnly(row));
      seenGoalieIds.add(id);
    } else if (!isG && !seenSkaterIds.has(id)) {
      userSkatersMerged.push(rosterOnly(row));
      seenSkaterIds.add(id);
    }
  });

  const userSkaters = userSkatersMerged.map((p, index) =>
    normalizeSkater(p, index, teamId)
  );
  const userGoalies = userGoaliesMerged.map((p, index) =>
    normalizeGoalie(p, index, teamId)
  );

  const rawTeams = collectRows(
    payload.teams,
    payload.team_analytics,
    payload.league_team_stats,
    payload.league_teams
  );

  const teamsDirectory = collectRows(payload.teams_directory);
  let teamsNormalized = uniqueById([...rawTeams, ...teamsDirectory], "team").map((t, index) =>
    normalizeTeam(t, index)
  );

  if (!teamsNormalized.length) {
    const standingsRows = Array.isArray(state.standings) ? state.standings : [];
    teamsNormalized = standingsRows.map((t, index) => normalizeTeam(t, index));
  }
  const teams = attachLogosToTeamRows(teamsNormalized, state);

  const playerOverallLookup = buildPlayerOverallLookup(state);

  const skatersWithOverall = applyPlayerOverallLookup(
    skaters,
    playerOverallLookup,
    state
  );
  const goaliesWithOverall = applyPlayerOverallLookup(
    goalies,
    playerOverallLookup,
    state
  );
  const userSkatersWithOverall = applyPlayerOverallLookup(
    userSkaters,
    playerOverallLookup,
    state
  );
  const userGoaliesWithOverall = applyPlayerOverallLookup(
    userGoalies,
    playerOverallLookup,
    state
  );

  const skatersWithLogos = attachTeamLogosToRows(skatersWithOverall, teams, state);
  const goaliesWithLogos = attachTeamLogosToRows(goaliesWithOverall, teams, state);
  const userSkatersWithLogos = attachTeamLogosToRows(userSkatersWithOverall, teams, state);
  const userGoaliesWithLogos = attachTeamLogosToRows(userGoaliesWithOverall, teams, state);

  const teamRaw =
    payload.team ||
    payload.user_team_analytics ||
    payload.team_team_stats ||
    payload.team_stats ||
    teams.find((t) => String(t.team_id) === String(teamId)) ||
    {};

  const team = normalizeTeam(
    {
      ...teamRaw,
      team_id: teamId,
      name: teamNameFromInfo(teamInfo, teamRaw?.name || teamId),
    },
    0
  );

  const standingsRows = Array.isArray(state.standings) ? state.standings : [];
  const standing = standingsRows.find((row) => {
    const sid = pickString(row?.team_id, row?.id, row?.abbrev, row?.abbr, row?.name);
    return String(sid) === String(teamId);
  });

  if (standing) {
    team.wins = safeInt(firstPresent(standing.w, standing.wins, team.wins), team.wins);
    team.w = team.wins;

    team.losses = safeInt(firstPresent(standing.l, standing.losses, team.losses), team.losses);
    team.l = team.losses;

    team.otl = safeInt(firstPresent(standing.otl, team.otl), team.otl);

    team.points = safeInt(firstPresent(standing.pts, standing.points, team.points), team.points);
    team.pts = team.points;

    team.division_rank = safeInt(
      firstPresent(standing.division_rank, standing.div_rank, team.division_rank),
      team.division_rank
    );

    team.conference_rank = safeInt(
      firstPresent(standing.conference_rank, standing.conf_rank, team.conference_rank),
      team.conference_rank
    );

    team.league_rank = safeInt(
      firstPresent(standing.league_rank, team.league_rank),
      team.league_rank
    );
  }

  const derivedTeam = deriveTeamAnalyticsFromPlayerLedger(team);
  const rankedTeam = attachLogosToTeamRows(
    [attachTeamLeagueRanks(derivedTeam, teams.length ? teams : [derivedTeam])],
    state
  )[0];

  const calendarRaw = Array.isArray(payload.calendar)
    ? payload.calendar
    : Array.isArray(state.calendar)
      ? state.calendar
      : [];

  const calendar = calendarRaw.map((day, index) => ({
    ...day,
    day: safeInt(firstPresent(day?.day, day?.calendar_day, index), index),
    calendar_iso: pickString(day?.calendar_iso, day?.iso, day?.date, ""),
    segment: pickString(day?.segment, day?.season_segment, ""),
    games: Array.isArray(day?.games) ? day.games.map((g, gi) => normalizeGameRow(g, gi)) : [],
    events: Array.isArray(day?.events) ? day.events : [],
  }));

  const recentGamesRaw = Array.isArray(payload.recent_games)
    ? payload.recent_games
    : Array.isArray(payload.games)
      ? payload.games
      : Array.isArray(state.recent_games)
        ? state.recent_games
        : [];

  const recentGames = recentGamesRaw.map((g, index) => normalizeGameRow(g, index));

  const logs = collectRows(
    payload.analytics_log,
    payload.stat_log,
    payload.recent_stat_events,
    payload.news_events,
    state.timeline,
    state.notifications,
    state.storyline_events
  );

  const awardsWatch =
    payload.awards_watch ||
    state.awards_watch ||
    {};

  const meta =
    payload.meta ||
    payload.simulation_meta ||
    state.simulation_meta ||
    {};

  return {
    payload,
    teamId,
    teamInfo,
    team: rankedTeam,
    franchiseState: state,

    skaters: skatersWithLogos,
    goalies: goaliesWithLogos,
    userSkaters: userSkatersWithLogos,
    userGoalies: userGoaliesWithLogos,
    teams,

    calendar,
    recentGames,
    logs,
    awardsWatch,
    meta,

    hasCalendar: calendar.length > 0,
    hasRecentGames: recentGames.length > 0,
    hasSkaters: skaters.length > 0,
    hasGoalies: goalies.length > 0,
  };
}

export function getPlayerTeamLabel(player) {
  return pickString(
    player?.team_abbrev,
    player?.team_abbr,
    player?.team_name,
    player?.team_id,
    player?.team,
    "—"
  );
}

export function getPlayerOverall(player) {
  return getUniversalOverall(player);
}

function addRosterBrowserRowLookupEntry(lookup, row) {
  if (!row || typeof row !== "object") return;

  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid
  );

  if (!id || lookup.has(id)) return;

  lookup.set(id, row);
}

function buildPlayerOverallLookup(franchiseState) {
  const lookup = new Map();
  const browser = franchiseState?.roster_browser;

  (browser?.organizations || []).forEach((organization) => {
    ["nhl", "ahl", "echl", "prospects"].forEach((poolKey) => {
      (organization?.[poolKey] || []).forEach((row) =>
        addRosterBrowserRowLookupEntry(lookup, row)
      );
    });
  });

  [
    browser?.free_agents,
    browser?.overseas_free_agents,
    franchiseState?.user_roster,
    franchiseState?.roster,
  ].forEach((rows) => {
    (rows || []).forEach((row) =>
      addRosterBrowserRowLookupEntry(lookup, row)
    );
  });

  collectRows(
    franchiseState?.players,
    franchiseState?.player_rows,
    franchiseState?.league_players
  ).forEach((row) => addRosterBrowserRowLookupEntry(lookup, row));

  return lookup;
}

function resolvePlayerDisplayOverall(
  row,
  franchiseState,
  rosterRowById,
  overallCache,
  index = 0
) {
  if (!row) return 0;

  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid,
    playerId(row, index)
  );

  if (id && overallCache?.has(id)) {
    return overallCache.get(id);
  }

  /*
    Universal OVR comes from roster_browser / serialized player fields
    (effective_ovr / ovr / base_ovr). Season-stat rows often zero overall —
    never let those zeros overwrite a real roster OVR.
  */
  const rosterRow = id ? rosterRowById?.get(id) : null;
  const source = rosterRow || row;
  const overall = getUniversalOverall(source);

  if (id && overall > 0) {
    overallCache?.set(id, overall);
  }

  return overall;
}

function resolvePlayerOverallMeta(row, rosterRowById, index = 0) {
  const id = pickString(
    row?.player_id,
    row?.playerId,
    row?.id,
    row?.pid,
    playerId(row, index)
  );
  const rosterRow = id ? rosterRowById?.get(id) : null;
  const source = rosterRow || row || {};
  const ovr = getUniversalOverall(source);
  const base = getBaseOverall(source) || ovr;
  const drop = getOverallDrop(source);

  return {
    ovr,
    overall: ovr,
    base_ovr: base,
    effective_ovr: ovr,
    overall_drop: drop,
    ovr_modifiers: source?.ovr_modifiers || row?.ovr_modifiers || [],
  };
}

function applyPlayerOverallLookup(rows, rosterRowById, franchiseState) {
  if (!Array.isArray(rows) || !franchiseState) return rows;

  const overallCache = new Map();

  return rows.map((row, index) => {
    const id = pickString(
      row?.player_id,
      row?.playerId,
      row?.id,
      row?.pid,
      playerId(row, index)
    );
    const rosterRow = id ? rosterRowById?.get(id) : null;
    const overall = resolvePlayerDisplayOverall(
      row,
      franchiseState,
      rosterRowById,
      overallCache,
      index
    );

    const meta = resolvePlayerOverallMeta(row, rosterRowById, index);
    const rosterPosition = firstPresent(rosterRow?.position, rosterRow?.pos);
    const rosterJersey = firstPresent(
      rosterRow?.jersey_number,
      rosterRow?.number,
      rosterRow?.sweater
    );
    const merged = mergePlayerHeadshotIdentity(
      {
        ...row,
        ...meta,
        position: firstPresent(row?.position, row?.pos, rosterPosition),
        jersey_number: firstPresent(row?.jersey_number, row?.number, rosterJersey),
        ...(overall > 0
          ? {
              overall,
              ovr: overall,
            }
          : {}),
      },
      rosterRow
    );

    return merged;
  });
}

export function playerMatchesScopeFilter(player, {
  search = "",
  position = "all",
  team = "all",
  minGp = 0,
  seasonScope = "all",
} = {}) {
  const query = safeString(search, "").trim().toLowerCase();
  const playerPosition = normalizePosition(firstPresent(player?.position, player?.pos, "F"));
  const playerTeam = normalizeTeamIdentity(
    firstPresent(
      player?.team_id,
      player?.team,
      player?.team_abbrev,
      player?.team_abbr,
      player?.team_name
    )
  );
  const rowScope = safeString(
    firstPresent(player?.stat_scope, player?.season_scope, player?.scope),
    ""
  ).toLowerCase();

  if (position !== "all") {
    if (position === "F" && !["C", "LW", "RW", "F"].includes(playerPosition)) {
      return false;
    }

    if (position !== "F" && playerPosition !== position) {
      return false;
    }
  }

  if (team !== "all" && playerTeam !== team) {
    return false;
  }

  if (safe(player?.gp, 0) < safe(minGp, 0)) {
    return false;
  }

  if (seasonScope !== "all" && rowScope && rowScope !== seasonScope) {
    return false;
  }

  if (!query) return true;

  return [
    player?.name,
    player?.player_name,
    getPlayerTeamLabel(player),
    player?.position,
    player?.role_label,
    player?.analytics_archetype,
  ]
    .join(" ")
    .toLowerCase()
    .includes(query);
}

export function getPlayerPercentile(rows, player, key, direction = "desc") {
  const eligible = (rows || []).filter((row) => hasRealNumber(row?.[key]));
  if (!eligible.length || !hasRealNumber(player?.[key])) return null;

  const sorted = sortRows(eligible, key, direction);
  const index = sorted.findIndex(
    (row) => String(row.player_id || row.id) === String(player.player_id || player.id)
  );

  if (index < 0) return null;
  if (sorted.length === 1) return 100;

  return Math.round((1 - index / (sorted.length - 1)) * 100);
}

export function getPlayerInsightRows(players, type, limit = 5) {
  const rows = Array.isArray(players) ? players : [];

  if (type === "process") {
    return [...rows]
      .filter(
        (player) =>
          safe(player?.gp, 0) >= 8 &&
          hasRealPct(player?.xgf_pct) &&
          normalizePct(player?.xgf_pct, 0) >= 0.52 &&
          safe(player?.finishing, 0) < 0
      )
      .sort((a, b) => {
        const xgfDifference =
          normalizePct(b?.xgf_pct, 0) - normalizePct(a?.xgf_pct, 0);

        if (xgfDifference !== 0) return xgfDifference;
        return safe(a?.finishing, 0) - safe(b?.finishing, 0);
      })
      .slice(0, limit);
  }

  if (type === "regression") {
    return [...rows]
      .filter((player) => safe(player?.gp, 0) >= 8 && hasRealNumber(player?.finishing))
      .sort((a, b) => Math.abs(safe(b?.finishing, 0)) - Math.abs(safe(a?.finishing, 0)))
      .slice(0, limit);
  }

  if (type === "underused") {
    return [...rows]
      .filter(
        (player) =>
          safe(player?.gp, 0) >= 8 &&
          getAverageTOIMinutes(player) > 0 &&
          getAverageTOIMinutes(player) < 14 &&
          perGame(player?.pts, player?.gp) >= 0.5
      )
      .sort(
        (a, b) =>
          perGame(b?.pts, b?.gp) - perGame(a?.pts, a?.gp)
      )
      .slice(0, limit);
  }

  return [];
}

export function useOverallRows(rows) {
  const franchiseState = useFranchiseState();
  const lookup = useMemo(() => buildPlayerOverallLookup(franchiseState), [franchiseState]);
  return useMemo(() => applyPlayerOverallLookup(rows, lookup, franchiseState) || [], [rows, lookup, franchiseState]);
}
