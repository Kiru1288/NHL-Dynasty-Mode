// Team stat views, column presets, ranking and column definitions.
import { UNRANKED_METRICS, competitionRanks, rankLabel, seasonHasStarted } from "../statsCore";
import { TeamNameCell, teamDisplayLabel } from "./cells";
import { fmtOne, fmtPct, fmtPdo, fmtTwo, fmtZero, formatSigned, pickString, safe } from "./format";

/* =========================================================
   TEAM TAB
========================================================= */

export const TEAM_STAT_VIEWS = [
  {
    id: "standings",
    label: "Standings",
    defaultSort: "points",
    defaultDir: "desc",
  },
  {
    id: "roster",
    label: "Club",
    defaultSort: "pts",
    defaultDir: "desc",
  },
  {
    id: "overall",
    label: "Overall",
    defaultSort: "points",
    defaultDir: "desc",
  },
  {
    id: "offense",
    label: "Offense",
    defaultSort: "gf",
    defaultDir: "desc",
  },
  {
    id: "defense",
    label: "Defense",
    defaultSort: "ga",
    defaultDir: "asc",
  },
  {
    id: "special",
    label: "Special Teams",
    defaultSort: "pp_pct",
    defaultDir: "desc",
  },
  {
    id: "analytics",
    label: "Analytics",
    defaultSort: "xgf_pct",
    defaultDir: "desc",
  },
  {
    id: "rates",
    label: "Rates",
    defaultSort: "xgd",
    defaultDir: "desc",
  },
  {
    id: "expected",
    label: "Expected",
    defaultSort: "flurry_xgf_pct",
    defaultDir: "desc",
  },
  {
    id: "danger",
    label: "Danger",
    defaultSort: "hd_xgf",
    defaultDir: "desc",
  },
  {
    id: "outcomes",
    label: "Shot outcomes",
    defaultSort: "x_rebounds_for",
    defaultDir: "desc",
  },
  {
    id: "situations",
    label: "Situations",
    defaultSort: "comeback_wins",
    defaultDir: "desc",
  },
  {
    id: "ledger",
    label: "Full ledger",
    defaultSort: "points",
    defaultDir: "desc",
  },
];

export const TEAM_COLUMN_PRESETS = {
  overall: [
    "rank",
    "team",
    "gp",
    "wins",
    "losses",
    "otl",
    "points",
    "points_pct",
    "goal_diff",
  ],
  offense: [
    "rank",
    "team",
    "gp",
    "gf",
    "gf_per_game",
    "sf",
    "sf_per_game",
    "sh_pct",
    "xgf",
  ],
  defense: [
    "rank",
    "team",
    "gp",
    "ga",
    "ga_per_game",
    "sa",
    "sa_per_game",
    "sv_pct",
    "xga",
  ],
  special: [
    "rank",
    "team",
    "gp",
    "pp_pct",
    "ppg",
    "ppo",
    "pk_pct",
    "ppga",
    "opp_ppo",
  ],
  analytics: [
    "rank",
    "team",
    "gp",
    "cf_pct",
    "ff_pct",
    "xgf_pct",
    "gf_pct",
    "xgd",
    "gf_above_xgf",
    "ga_above_expected",
    "pdo",
    "goal_diff",
  ],
  rates: [
    "rank",
    "team",
    "gp",
    "gf_60",
    "ga_60",
    "gd_60",
    "xgf_60",
    "xga_60",
    "xgd_60",
    "sf_60",
    "sa_60",
    "sh_pct",
    "sv_pct",
    "sh_pct_unblocked",
    "shots_blocked",
  ],
  expected: [
    "rank",
    "team",
    "gp",
    "xgf",
    "xga",
    "xgf_pct",
    "flurry_xgf",
    "flurry_xga",
    "flurry_xgf_pct",
    "score_xgf",
    "score_xga",
    "score_xgf_pct",
    "flurry_score_xgf_pct",
    "score_cf_pct",
    "gf_above_xgf",
    "ga_above_expected",
    "sh_above_expected",
    "sv_above_expected",
    "pdo_above_expected",
  ],
  danger: [
    "rank",
    "team",
    "gp",
    "ld_sf",
    "md_sf",
    "hd_sf",
    "ld_sa",
    "md_sa",
    "hd_sa",
    "ld_xgf",
    "md_xgf",
    "hd_xgf",
    "hd_xga",
    "ld_gf",
    "md_gf",
    "hd_gf",
    "hd_ga",
  ],
  outcomes: [
    "rank",
    "team",
    "gp",
    "sf",
    "missed_shots",
    "shots_blocked",
    "miss_pct",
    "block_pct",
    "x_miss",
    "miss_above_expected",
    "x_rebounds_for",
    "rebound_xgf",
    "rebound_gf",
    "x_freeze_for",
    "x_zone_for",
    "x_clear_for",
    "sh_pct",
    "sh_pct_unblocked",
    "sh_pct_attempts",
    "pim_60",
    "hit_60",
  ],
  situations: [
    "rank", "team", "gp",
    "comeback_wins", "multi_comeback_wins", "comeback_pct",
    "led_after_2", "wins_led_after_2", "lead_hold_pct",
    "blown_leads_after_2", "losses_led_after_2", "otl_led_after_2", "blow_lead_pct", "blown_multi_leads",
    "led_after_1", "tied_after_1", "trailed_after_1",
    "wins_led_after_1", "wins_tied_after_1", "wins_trailed_after_1",
    "tied_after_2", "trailed_after_2", "wins_tied_after_2",
    "regulation_wins", "regulation_losses", "ot_wins", "ot_losses", "ot_games",
    "one_goal_wins", "one_goal_losses", "one_goal_games",
    "wins_by_2", "wins_by_3", "losses_by_2", "losses_by_3", "ties",
    "shutout_wins", "shutout_losses", "blowout_wins", "blowout_losses",
    "home_wins", "home_losses", "home_otl", "home_points", "home_point_pct",
    "road_wins", "road_losses", "road_otl", "road_points", "road_point_pct",
    "wins_outshot", "losses_outshooting", "wins_out_xg", "losses_with_xg_edge",
    "wins_with_pp_goal", "losses_allowing_pp",
    "scored_first", "en_goals_for", "en_goals_against",
    "p1_gf", "p1_ga", "p2_gf", "p2_ga", "p3_gf", "p3_ga", "ot_gf", "ot_ga",
    "periods_won", "periods_lost", "periods_tied",
  ],
};

TEAM_COLUMN_PRESETS.ledger = [...new Set(Object.values(TEAM_COLUMN_PRESETS).flat())];

const TEAM_LEDGER_GROUP_LABELS = {
  overall: "Record",
  offense: "Offense",
  defense: "Defense",
  special: "Special teams",
  analytics: "Possession",
  rates: "Rates",
  expected: "Expected",
  danger: "Danger",
  outcomes: "Shot outcomes",
  situations: "Situations",
};

const TEAM_LEDGER_GROUPS = {};

Object.entries(TEAM_COLUMN_PRESETS).forEach(([preset, keys]) => {
  if (preset === "ledger") return;
  const label = TEAM_LEDGER_GROUP_LABELS[preset] || preset;
  keys.forEach((key) => {
    if (key === "rank" || key === "team" || key === "gp") return;
    if (!TEAM_LEDGER_GROUPS[key]) TEAM_LEDGER_GROUPS[key] = label;
  });
});

const SITUATION_COLUMN_GROUPS = {
  comeback_wins: "Comebacks",
  multi_comeback_wins: "Comebacks",
  comeback_pct: "Comebacks",
  led_after_2: "Led after 2",
  wins_led_after_2: "Led after 2",
  lead_hold_pct: "Led after 2",
  blown_leads_after_2: "Led after 2",
  losses_led_after_2: "Led after 2",
  otl_led_after_2: "Led after 2",
  blow_lead_pct: "Led after 2",
  blown_multi_leads: "Led after 2",
  led_after_1: "After 1st",
  tied_after_1: "After 1st",
  trailed_after_1: "After 1st",
  wins_led_after_1: "After 1st",
  wins_tied_after_1: "After 1st",
  wins_trailed_after_1: "After 1st",
  tied_after_2: "After 2nd",
  trailed_after_2: "After 2nd",
  wins_tied_after_2: "After 2nd",
  regulation_wins: "Decisions",
  regulation_losses: "Decisions",
  ot_wins: "Decisions",
  ot_losses: "Decisions",
  ot_games: "Decisions",
  one_goal_wins: "Margins",
  one_goal_losses: "Margins",
  one_goal_games: "Margins",
  wins_by_2: "Margins",
  wins_by_3: "Margins",
  losses_by_2: "Margins",
  losses_by_3: "Margins",
  ties: "Margins",
  shutout_wins: "Margins",
  shutout_losses: "Margins",
  blowout_wins: "Margins",
  blowout_losses: "Margins",
  home_wins: "Home",
  home_losses: "Home",
  home_otl: "Home",
  home_points: "Home",
  home_point_pct: "Home",
  road_wins: "Road",
  road_losses: "Road",
  road_otl: "Road",
  road_points: "Road",
  road_point_pct: "Road",
  wins_outshot: "Shots and special teams",
  losses_outshooting: "Shots and special teams",
  wins_out_xg: "Shots and special teams",
  losses_with_xg_edge: "Shots and special teams",
  wins_with_pp_goal: "Shots and special teams",
  losses_allowing_pp: "Shots and special teams",
  scored_first: "Scoring",
  en_goals_for: "Scoring",
  en_goals_against: "Scoring",
  p1_gf: "Periods",
  p1_ga: "Periods",
  p2_gf: "Periods",
  p2_ga: "Periods",
  p3_gf: "Periods",
  p3_ga: "Periods",
  ot_gf: "Periods",
  ot_ga: "Periods",
  periods_won: "Periods",
  periods_lost: "Periods",
  periods_tied: "Periods",
};

export function teamColumnGroup(view, key) {
  if (key === "rank" || key === "team" || key === "gp") return "";
  if (view === "situations") return SITUATION_COLUMN_GROUPS[key] || "Situations";
  if (view === "ledger") return TEAM_LEDGER_GROUPS[key] || "";
  return "";
}

export const TEAM_METRIC_DIRECTIONS = {
  gp: "desc",
  wins: "desc",
  losses: "asc",
  otl: "asc",
  points: "desc",
  points_pct: "desc",
  win_pct: "desc",

  gf: "desc",
  gf_per_game: "desc",
  sf: "desc",
  sf_per_game: "desc",
  sh_pct: "desc",
  xgf: "desc",

  ga: "asc",
  ga_per_game: "asc",
  sa: "asc",
  sa_per_game: "asc",
  sv_pct: "desc",
  xga: "asc",

  ppg: "desc",
  ppo: "desc",
  pp_pct: "desc",
  ppga: "asc",
  opp_ppo: "asc",
  pk_pct: "desc",

  cf_pct: "desc",
  ff_pct: "desc",
  xgf_pct: "desc",
  gf_pct: "desc",
  pdo: "desc",
  goal_diff: "desc",
  xgd: "desc",
  gf_above_xgf: "desc",
  ga_above_expected: "asc",
  gf_60: "desc",
  ga_60: "asc",
  gd_60: "desc",
  xgf_60: "desc",
  xga_60: "asc",
  xgd_60: "desc",
  sf_60: "desc",
  sa_60: "asc",
  sh_pct_unblocked: "desc",
  sv_pct_unblocked: "desc",
  shots_blocked: "desc",
  missed_shots: "desc",
  flurry_xgf: "desc",
  flurry_xga: "asc",
  flurry_xgf_pct: "desc",
  score_xgf: "desc",
  score_xga: "asc",
  score_xgf_pct: "desc",
  flurry_score_xgf_pct: "desc",
  score_cf_pct: "desc",
  score_ff_pct: "desc",
  sh_above_expected: "desc",
  sv_above_expected: "desc",
  pdo_above_expected: "desc",
  hd_sf: "desc",
  md_sf: "desc",
  ld_sf: "desc",
  hd_sa: "asc",
  md_sa: "asc",
  ld_sa: "asc",
  hd_xgf: "desc",
  md_xgf: "desc",
  ld_xgf: "desc",
  hd_xga: "asc",
  hd_gf: "desc",
  md_gf: "desc",
  ld_gf: "desc",
  hd_ga: "asc",
  x_rebounds_for: "desc",
  rebound_xgf: "desc",
  rebound_gf: "desc",
  x_miss: "desc",
  miss_above_expected: "desc",
  miss_pct: "desc",
  block_pct: "desc",
  pim_60: "asc",
  hit_60: "desc",
  comeback_wins: "desc",
  multi_comeback_wins: "desc",
  comeback_pct: "desc",
  led_after_1: "desc",
  tied_after_1: "desc",
  trailed_after_1: "desc",
  led_after_2: "desc",
  tied_after_2: "desc",
  trailed_after_2: "desc",
  wins_led_after_1: "desc",
  wins_tied_after_1: "desc",
  wins_trailed_after_1: "desc",
  wins_led_after_2: "desc",
  wins_tied_after_2: "desc",
  lead_hold_pct: "desc",
  losses_led_after_2: "asc",
  otl_led_after_2: "asc",
  blown_leads_after_2: "asc",
  blow_lead_pct: "asc",
  blown_multi_leads: "asc",
  regulation_wins: "desc",
  regulation_losses: "asc",
  ot_wins: "desc",
  ot_losses: "asc",
  ot_games: "desc",
  one_goal_wins: "desc",
  one_goal_losses: "asc",
  one_goal_games: "desc",
  wins_by_2: "desc",
  wins_by_3: "desc",
  losses_by_2: "asc",
  losses_by_3: "asc",
  ties: "asc",
  shutout_wins: "desc",
  shutout_losses: "asc",
  blowout_wins: "desc",
  blowout_losses: "asc",
  home_wins: "desc",
  home_losses: "asc",
  home_otl: "asc",
  home_points: "desc",
  home_point_pct: "desc",
  road_wins: "desc",
  road_losses: "asc",
  road_otl: "asc",
  road_points: "desc",
  road_point_pct: "desc",
  wins_outshot: "desc",
  losses_outshooting: "asc",
  wins_out_xg: "desc",
  losses_with_xg_edge: "asc",
  wins_with_pp_goal: "desc",
  losses_allowing_pp: "asc",
  scored_first: "desc",
  en_goals_for: "desc",
  en_goals_against: "asc",
  p1_gf: "desc",
  p1_ga: "asc",
  p2_gf: "desc",
  p2_ga: "asc",
  p3_gf: "desc",
  p3_ga: "asc",
  ot_gf: "desc",
  ot_ga: "asc",
  periods_won: "desc",
  periods_lost: "asc",
  periods_tied: "desc",
};

function hasTeamNumber(value) {
  if (value === null || value === undefined || value === "") return false;
  return Number.isFinite(Number(value));
}

export function teamRowId(team) {
  return pickString(
    team?.team_id,
    team?.id,
    team?.abbrev,
    team?.abbr,
    team?.team_abbrev,
    team?.name,
    "unknown-team"
  );
}

export function normalizeTeamIdentity(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
}

function getTeamIdentityValues(team) {
  return [
    team?.team_id,
    team?.id,
    team?.abbrev,
    team?.abbr,
    team?.team_abbrev,
    team?.team_abbr,
    team?.name,
    team?.team_name,
    team?.full_name,
  ]
    .map(normalizeTeamIdentity)
    .filter(Boolean);
}

export function isUserTeamRow(team, data) {
  const userValues = new Set([
    ...getTeamIdentityValues(data?.team),
    ...getTeamIdentityValues(data?.teamInfo),
    normalizeTeamIdentity(data?.teamId),
  ]);

  return getTeamIdentityValues(team).some((value) =>
    userValues.has(value)
  );
}

export function sortTeamRows(rows, key, direction = "desc") {
  const multiplier = direction === "asc" ? 1 : -1;

  return [...(rows || [])].sort((a, b) => {
    if (key === "name") {
      return (
        teamDisplayLabel(a).localeCompare(teamDisplayLabel(b)) *
        multiplier
      );
    }

    const aValid = hasTeamNumber(a?.[key]);
    const bValid = hasTeamNumber(b?.[key]);

    if (!aValid && !bValid) {
      return teamDisplayLabel(a).localeCompare(teamDisplayLabel(b));
    }

    if (!aValid) return 1;
    if (!bValid) return -1;

    const difference =
      (Number(a[key]) - Number(b[key])) * multiplier;

    if (difference !== 0) return difference;

    const pointsDifference =
      safe(b?.points, 0) - safe(a?.points, 0);

    if (pointsDifference !== 0) return pointsDifference;

    return teamDisplayLabel(a).localeCompare(teamDisplayLabel(b));
  });
}

export function buildTeamRankMaps(rows) {
  const teams = Array.isArray(rows) ? rows : [];
  const maps = {
    __total: teams.length,
  };

  // Before opening night every club is 0-0-0; any rank would be arbitrary.
  if (!seasonHasStarted(teams)) return maps;

  Object.entries(TEAM_METRIC_DIRECTIONS).forEach(
    ([metric, direction]) => {
      if (UNRANKED_METRICS.has(metric)) return;
      maps[metric] = competitionRanks(
        teams.filter((team) => hasTeamNumber(team?.[metric])),
        (team) => team?.[metric],
        { direction, idFn: (team) => teamRowId(team) }
      );
    }
  );

  return maps;
}

export function getTeamLeagueRank(rankMaps, team, metric) {
  return (
    rankMaps?.[metric]?.get(teamRowId(team)) ||
    0
  );
}

export function getTeamRankTone(metric, rank, total) {
  if (!rank || !total) return "";

  if (["gp", "ppo", "opp_ppo", "pdo"].includes(metric)) {
    return "";
  }

  if (rank <= 5) return "is-top-five";
  if (rank > Math.max(0, total - 5)) return "is-bottom-five";

  return "";
}

export const TEAM_ALWAYS_SHOWN_COLUMNS = new Set([
  "view_rank", "name", "team", "gp", "games_played", "wins", "losses", "otl", "points",
  "points_pct", "goal_diff", "goals_for", "goals_against",
]);

// Shot / goal counts are whole numbers; "2324.0" read like a rate.
const TEAM_COUNT_METRICS = new Set([
  "hd_sf", "md_sf", "ld_sf", "hd_sa", "md_sa", "ld_sa",
  "hd_gf", "md_gf", "ld_gf", "hd_ga", "rebound_gf", "rebound_ga",
  "shots_blocked", "missed_shots",
]);

export function formatTeamStatValue(metric, value) {
  if (!hasTeamNumber(value)) return "—";
  if (TEAM_COUNT_METRICS.has(metric)) return fmtZero(value);

  if (metric === "sv_pct") {
    return fmtPct(value, 3);
  }

  if (
    [
      "pp_pct",
      "pk_pct",
      "cf_pct",
      "ff_pct",
      "xgf_pct",
      "sh_pct",
      "sh_pct_unblocked",
      "sv_pct_unblocked",
      "gf_pct",
      "points_pct",
      "win_pct",
    ].includes(metric)
  ) {
    return fmtPct(value, 1);
  }

  if (metric === "pdo") {
    return fmtPdo(value);
  }

  if (
    [
      "gf_per_game",
      "ga_per_game",
      "sf_per_game",
      "sa_per_game",
    ].includes(metric)
  ) {
    return fmtTwo(value);
  }

  if (["xgf", "xga"].includes(metric)) {
    return fmtOne(value);
  }

  if (
    [
      "gf_60",
      "ga_60",
      "gd_60",
      "xgf_60",
      "xga_60",
      "xgd_60",
      "sf_60",
      "sa_60",
      "gf_above_xgf",
      "ga_above_expected",
      "xgd",
      "shots_blocked",
      "missed_shots",
    ].includes(metric)
  ) {
    return fmtOne(value);
  }

  if (metric === "goal_diff") {
    return formatSigned(value);
  }

  if (
    metric.endsWith("_pct") ||
    metric === "sh_above_expected" ||
    metric === "sv_above_expected" ||
    metric === "miss_pct" ||
    metric === "block_pct"
  ) {
    return fmtPct(value, 1);
  }

  if (
    metric.startsWith("flurry_") ||
    metric.startsWith("score_") ||
    metric.startsWith("hd_") ||
    metric.startsWith("md_") ||
    metric.startsWith("ld_") ||
    metric.startsWith("x_") ||
    metric.startsWith("rebound_") ||
    metric.endsWith("_60") ||
    metric === "miss_above_expected" ||
    metric === "pdo_above_expected"
  ) {
    return fmtOne(value);
  }

  return fmtZero(value);
}

function TeamMetricValue({
  team,
  metric,
  rankMaps,
}) {
  const formatted = formatTeamStatValue(metric, team?.[metric]);
  const rank = getTeamLeagueRank(rankMaps, team, metric);
  const total = rankMaps?.__total || 0;
  // Before opening night every club is tied at zero — a "#1" chip there is noise.
  const hasPlayed = Number(team?.gp ?? team?.games_played ?? 0) > 0;
  const tone = hasPlayed ? getTeamRankTone(metric, rank, total) : "";
  let title = hasPlayed && rank ? `League rank ${rankLabel(rank, rankMaps?.[metric])} of ${total}` : undefined;
  if ((metric === "sv_pct" || metric === "save_pct") && hasPlayed) {
    const goalieGa = Number(team?.ga_goalie_sum ?? NaN);
    const enGa = Number(team?.en_goals_against ?? 0);
    const sa = Number(team?.sa ?? team?.shots_against ?? 0);
    if (Number.isFinite(goalieGa) && sa > 0) {
      title = `${title ? `${title}. ` : ""}Saves ÷ shots faced by goalies: ${sa - goalieGa} / ${sa}.`
        + (Number(team?.ga ?? 0) !== goalieGa
          ? ` Team GA ${team?.ga} also counts ${enGa > 0 ? enGa : Number(team?.ga) - goalieGa} empty-net goal${(enGa || Number(team?.ga) - goalieGa) === 1 ? "" : "s"}, which no goalie faced.`
          : "");
    }
  }

  return (
    <span
      className={`sc-team-value ${tone}`}
      title={title}
    >
      <strong>{formatted}</strong>
    </span>
  );
}

export function filterTeamRows({
  rows,
  search,
  conference,
  division,
  scope,
  data,
}) {
  const query = String(search || "").trim().toLowerCase();

  return (rows || []).filter((team) => {
    if (scope === "team" && !isUserTeamRow(team, data)) {
      return false;
    }

    if (
      conference !== "all" &&
      normalizeTeamIdentity(team?.conference) !== conference
    ) {
      return false;
    }

    if (
      division !== "all" &&
      normalizeTeamIdentity(team?.division) !== division
    ) {
      return false;
    }

    if (!query) return true;

    const haystack = [
      teamDisplayLabel(team),
      team?.team_id,
      team?.abbrev,
      team?.team_abbrev,
      team?.conference,
      team?.division,
    ]
      .join(" ")
      .toLowerCase();

    return haystack.includes(query);
  });
}

export function getTeamColumnDefinitions({
  data,
  rankMaps,
  onSort,
  sortKey = "points",
  sortLabel = "PTS",
}) {
  const metricColumn = (
    key,
    label,
    className = ""
  ) => ({
    key,
    label,
    sortKey: key,
    align: "right",
    className,
    onClick: () => onSort(key),
    render: (row) => (
      <TeamMetricValue
        team={row}
        metric={key}
        rankMaps={rankMaps}
      />
    ),
  });

  return {
    rank: {
      key: "view_rank",
      label: "RK",
      className: "is-rank-col",
      title: "League rank in the sorted stat. Ties share a rank (T-4). Games played and opportunity counts are not ranked.",
      render: (row) => {
        const total = rankMaps?.__total || 0;
        const map = rankMaps?.[sortKey];
        const statRank = sortKey === "name" || UNRANKED_METRICS.has(sortKey) ? 0 : getTeamLeagueRank(rankMaps, row, sortKey);
        return (
          <span
            className="sc-rank-cell"
            title={statRank ? `${rankLabel(statRank, map)} of ${total} in ${sortLabel}` : undefined}
          >
            {statRank ? rankLabel(statRank, map) : "—"}
          </span>
        );
      },
    },

    team: {
      key: "team",
      label: "Team",
      sortKey: "name",
      className: "is-team-col",
      onClick: () => onSort("name"),
      render: (row) => (
        <TeamNameCell
          team={row}
          isUser={isUserTeamRow(row, data)}
        />
      ),
    },

    gp: metricColumn(
      "gp",
      "GP",
      "is-group-start"
    ),

    wins: metricColumn(
      "wins",
      "W"
    ),

    losses: metricColumn(
      "losses",
      "L"
    ),

    otl: metricColumn(
      "otl",
      "OTL"
    ),

    points: metricColumn(
      "points",
      "PTS"
    ),

    points_pct: metricColumn(
      "points_pct",
      "PTS%"
    ),

    goal_diff: metricColumn(
      "goal_diff",
      "DIFF",
      "is-group-start"
    ),

    gf: metricColumn(
      "gf",
      "GF",
      "is-group-start"
    ),

    gf_per_game: metricColumn(
      "gf_per_game",
      "GF/GP"
    ),

    sf: metricColumn(
      "sf",
      "SF"
    ),

    sf_per_game: metricColumn(
      "sf_per_game",
      "SF/GP"
    ),

    sh_pct: metricColumn(
      "sh_pct",
      "SH%"
    ),

    xgf: metricColumn(
      "xgf",
      "xGF",
      "is-group-start"
    ),

    ga: metricColumn(
      "ga",
      "GA",
      "is-group-start"
    ),

    ga_per_game: metricColumn(
      "ga_per_game",
      "GA/GP"
    ),

    sa: metricColumn(
      "sa",
      "SA"
    ),

    sa_per_game: metricColumn(
      "sa_per_game",
      "SA/GP"
    ),

    sv_pct: metricColumn(
      "sv_pct",
      "SV%"
    ),

    xga: metricColumn(
      "xga",
      "xGA",
      "is-group-start"
    ),

    pp_pct: metricColumn(
      "pp_pct",
      "PP%",
      "is-group-start"
    ),

    ppg: metricColumn(
      "ppg",
      "PPG"
    ),

    ppo: metricColumn(
      "ppo",
      "PPO"
    ),

    pk_pct: metricColumn(
      "pk_pct",
      "PK%",
      "is-group-start"
    ),

    ppga: metricColumn(
      "ppga",
      "PPGA"
    ),

    opp_ppo: metricColumn(
      "opp_ppo",
      "TSH"
    ),

    cf_pct: metricColumn(
      "cf_pct",
      "CF%",
      "is-group-start"
    ),

    ff_pct: metricColumn(
      "ff_pct",
      "FF%"
    ),

    xgf_pct: metricColumn(
      "xgf_pct",
      "x Goal Share"
    ),

    pdo: metricColumn(
      "pdo",
      "PDO",
      "is-group-start"
    ),

    gf_pct: metricColumn("gf_pct", "Goal Share"),
    xgd: metricColumn("xgd", "xGD"),
    gf_above_xgf: metricColumn("gf_above_xgf", "Goals above expected"),
    ga_above_expected: metricColumn("ga_above_expected", "Goals against above expected"),
    gf_60: metricColumn("gf_60", "GF/60"),
    ga_60: metricColumn("ga_60", "GA/60"),
    gd_60: metricColumn("gd_60", "GD/60"),
    xgf_60: metricColumn("xgf_60", "xGF/60"),
    xga_60: metricColumn("xga_60", "xGA/60"),
    xgd_60: metricColumn("xgd_60", "xGD/60"),
    sf_60: metricColumn("sf_60", "SF/60"),
    sa_60: metricColumn("sa_60", "SA/60"),
    sh_pct_unblocked: metricColumn("sh_pct_unblocked", "SH% FF"),
    sv_pct_unblocked: metricColumn("sv_pct_unblocked", "SV% FF"),
    shots_blocked: metricColumn("shots_blocked", "BLK"),
    missed_shots: metricColumn("missed_shots", "MISS"),
    ...Object.fromEntries(
      [
        ["flurry_xgf", "Flurry xGF"],
        ["flurry_xga", "Flurry xGA"],
        ["flurry_xgf_pct", "Flurry xGF%"],
        ["score_xgf", "Score xGF"],
        ["score_xga", "Score xGA"],
        ["score_xgf_pct", "Score xGF%"],
        ["flurry_score_xgf_pct", "F+S xGF%"],
        ["score_cf_pct", "Score CF%"],
        ["score_ff_pct", "Score FF%"],
        ["sh_above_expected", "SH% Ax"],
        ["sv_above_expected", "SV% Ax"],
        ["pdo_above_expected", "PDO Ax"],
        ["xsh_pct", "xSH%"],
        ["xsv_pct", "xSV%"],
        ["hd_sf", "HD SF"],
        ["md_sf", "MD SF"],
        ["ld_sf", "LD SF"],
        ["hd_sa", "HD SA"],
        ["md_sa", "MD SA"],
        ["ld_sa", "LD SA"],
        ["hd_xgf", "HD xGF"],
        ["md_xgf", "MD xGF"],
        ["ld_xgf", "LD xGF"],
        ["hd_xga", "HD xGA"],
        ["hd_gf", "HD GF"],
        ["md_gf", "MD GF"],
        ["ld_gf", "LD GF"],
        ["hd_ga", "HD GA"],
        ["x_rebounds_for", "xReb F"],
        ["x_rebounds_against", "xReb A"],
        ["rebound_xgf", "Reb xGF"],
        ["rebound_gf", "Reb GF"],
        ["rebound_ga", "Reb GA"],
        ["x_freeze_for", "xFreeze"],
        ["x_zone_for", "xIn zone"],
        ["x_clear_for", "xClear"],
        ["x_miss", "xMiss"],
        ["miss_above_expected", "Miss Ax"],
        ["miss_pct", "Miss%"],
        ["block_pct", "Blk%"],
        ["sh_pct_attempts", "SH% CF"],
        ["pim_60", "PIM/60"],
        ["hit_60", "Hit/60"],
        ["ice_seconds", "Ice sec"],
        ["comeback_wins", "Comeback W"],
        ["multi_comeback_wins", "Multi CB W"],
        ["comeback_pct", "CB%"],
        ["led_after_1", "Led P1"],
        ["tied_after_1", "Tied P1"],
        ["trailed_after_1", "Trail P1"],
        ["led_after_2", "Led P2"],
        ["tied_after_2", "Tied P2"],
        ["trailed_after_2", "Trail P2"],
        ["wins_led_after_1", "W led P1"],
        ["wins_tied_after_1", "W tied P1"],
        ["wins_trailed_after_1", "W trail P1"],
        ["wins_led_after_2", "W led P2"],
        ["wins_tied_after_2", "W tied P2"],
        ["lead_hold_pct", "Hold%"],
        ["losses_led_after_2", "L led P2"],
        ["otl_led_after_2", "OTL led P2"],
        ["blown_leads_after_2", "Blown P2"],
        ["blow_lead_pct", "Blow%"],
        ["blown_multi_leads", "Blown 2+"],
        ["regulation_wins", "RW"],
        ["regulation_losses", "RL"],
        ["ot_wins", "OTW"],
        ["ot_losses", "OTL"],
        ["ot_games", "OT GP"],
        ["one_goal_wins", "1G W"],
        ["one_goal_losses", "1G L"],
        ["one_goal_games", "1G GP"],
        ["wins_by_2", "W by 2"],
        ["wins_by_3", "W by 3+"],
        ["losses_by_2", "L by 2"],
        ["losses_by_3", "L by 3+"],
        ["ties", "T"],
        ["shutout_wins", "SO W"],
        ["shutout_losses", "SO L"],
        ["blowout_wins", "Blow W"],
        ["blowout_losses", "Blow L"],
        ["home_wins", "H W"],
        ["home_losses", "H L"],
        ["home_otl", "H OTL"],
        ["home_points", "H PTS"],
        ["home_point_pct", "H PTS%"],
        ["road_wins", "R W"],
        ["road_losses", "R L"],
        ["road_otl", "R OTL"],
        ["road_points", "R PTS"],
        ["road_point_pct", "R PTS%"],
        ["wins_outshot", "W outshot"],
        ["losses_outshooting", "L outshoot"],
        ["wins_out_xg", "W low xG"],
        ["losses_with_xg_edge", "L high xG"],
        ["wins_with_pp_goal", "W w/ PPG"],
        ["losses_allowing_pp", "L w/ PPGA"],
        ["scored_first", "Scored 1st"],
        ["en_goals_for", "EN GF"],
        ["en_goals_against", "EN GA"],
        ["p1_gf", "P1 GF"],
        ["p1_ga", "P1 GA"],
        ["p2_gf", "P2 GF"],
        ["p2_ga", "P2 GA"],
        ["p3_gf", "P3 GF"],
        ["p3_ga", "P3 GA"],
        ["ot_gf", "OT GF"],
        ["ot_ga", "OT GA"],
        ["periods_won", "Per W"],
        ["periods_lost", "Per L"],
        ["periods_tied", "Per T"],
      ].map(([key, label]) => [key, metricColumn(key, label)])
    ),
  };
}

export const TEAM_VIEW_GROUP = {
  standings: "table",
  roster: "table",
  overall: "basic",
  offense: "basic",
  defense: "basic",
  special: "basic",
  ledger: "ledger",
};
