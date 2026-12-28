import React, { useCallback, useEffect, useMemo, useState } from "react";
import { teamNameToNhlAbbr } from "../../game/constants";
import { seasonHasStarted } from "../statsCore";
import { TeamLogoMark, teamDisplayLabel } from "./cells";
import { ScPageBar, ScSearch, ScSegmented, ScSelect } from "./chrome";
import { firstPresent, fmtSavePct, fmtToiSec, fmtZero, pickString, safeInt } from "./format";
import { DataTable } from "./table";
import { TEAM_ALWAYS_SHOWN_COLUMNS, TEAM_COLUMN_PRESETS, TEAM_METRIC_DIRECTIONS, TEAM_STAT_VIEWS, TEAM_VIEW_GROUP, buildTeamRankMaps, filterTeamRows, formatTeamStatValue, getTeamColumnDefinitions, getTeamLeagueRank, getTeamRankTone, isUserTeamRow, normalizeTeamIdentity, sortTeamRows, teamColumnGroup, teamRowId } from "./teamModel";

export function TeamStatsPage({ data, loadState }) {
  return (
    <div className="sc-team-menu-stack">
      <TeamTab
        data={data}
        loadState={loadState}
      />
    </div>
  );
}

function TeamStatsToolbar({
  view,
  onViewChange,
  scope,
  onScopeChange,
  search,
  onSearchChange,
  conference,
  onConferenceChange,
  division,
  onDivisionChange,
  conferences,
  divisions,
  visibleCount,
  totalCount,
  onReset,
  standingsMode,
  onStandingsModeChange,
  clubId,
  onClubChange,
  clubOptions,
}) {
  const isStandings = view === "standings";
  const isRoster = view === "roster";
  const active = TEAM_STAT_VIEWS.find((item) => item.id === view);
  return (
    <ScPageBar
      eyebrow="NHL · Team Stats"
      title={active?.label || "Team Stats"}
      meta={isRoster ? "One club's skaters and goalies" : isStandings ? `${totalCount} teams · points, then NHL tiebreakers` : `${visibleCount} of ${totalCount} teams`}
      tabs={TEAM_STAT_VIEWS.map((item) => ({ ...item, group: TEAM_VIEW_GROUP[item.id] || "advanced" }))}
      activeTab={view}
      onTabChange={(id) => onViewChange(TEAM_STAT_VIEWS.find((item) => item.id === id))}
      tabsLabel="Team statistics category"
      filters={
        isRoster ? (
          <ScSelect label="Team" value={clubId} onChange={onClubChange}>
            {clubOptions.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </ScSelect>
        ) : isStandings ? (
          <ScSegmented
            label="Group by"
            value={standingsMode}
            onChange={onStandingsModeChange}
            options={STANDINGS_MODES.map((m) => [m.id, m.label])}
          />
        ) : (
          <>
            <ScSegmented label="Show" value={scope} onChange={onScopeChange} options={[["league", "League"], ["team", "My Team"]]} />
            <ScSelect label="Conference" value={conference} onChange={onConferenceChange}>
              <option value="all">All</option>
              {conferences.map((item) => (
                <option key={item} value={normalizeTeamIdentity(item)}>
                  {item}
                </option>
              ))}
            </ScSelect>
            <ScSelect label="Division" value={division} onChange={onDivisionChange}>
              <option value="all">All</option>
              {divisions.map((item) => (
                <option key={item} value={normalizeTeamIdentity(item)}>
                  {item}
                </option>
              ))}
            </ScSelect>
            <ScSearch value={search} onChange={onSearchChange} placeholder="Search teams" />
          </>
        )
      }
      onReset={isStandings || isRoster ? undefined : onReset}
    />
  );
}

function getTeamProfileMetrics(view) {
  if (view === "offense") {
    return [
      ["GF", "gf"],
      ["GF / GP", "gf_per_game"],
      ["SF / GP", "sf_per_game"],
      ["SH%", "sh_pct"],
      ["xGF", "xgf"],
    ];
  }

  if (view === "defense") {
    return [
      ["GA", "ga"],
      ["GA / GP", "ga_per_game"],
      ["SA / GP", "sa_per_game"],
      ["SV%", "sv_pct"],
      ["xGA", "xga"],
    ];
  }

  if (view === "special") {
    return [
      ["PP%", "pp_pct"],
      ["PP Goals", "ppg"],
      ["PP Chances", "ppo"],
      ["PK%", "pk_pct"],
      ["PP Goals Against", "ppga"],
    ];
  }

  if (view === "analytics") {
    return [
      ["CF%", "cf_pct"],
      ["FF%", "ff_pct"],
      ["x Goal Share", "xgf_pct"],
      ["Goal Share", "gf_pct"],
      ["PDO", "pdo"],
      ["Goal Diff", "goal_diff"],
    ];
  }

  return [
    ["Points", "points"],
    ["Points %", "points_pct"],
    ["Goals For", "gf"],
    ["Goals Against", "ga"],
    ["Goal Diff", "goal_diff"],
  ];
}

function TeamProfileMetric({
  team,
  label,
  metric,
  rankMaps,
}) {
  const rank = getTeamLeagueRank(rankMaps, team, metric);
  const total = rankMaps?.__total || 0;
  const tone = getTeamRankTone(metric, rank, total);

  return (
    <div className={`sc-team-profile-metric ${tone}`}>
      <span>{label}</span>
      <strong>
        {formatTeamStatValue(metric, team?.[metric])}
      </strong>
      <em>
        {rank ? `League #${rank}` : "Rank unavailable"}
      </em>
    </div>
  );
}

function clubSort(rows, key, dir) {
  const sign = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const av = a?.[key];
    const bv = b?.[key];
    if (typeof av === "string" || typeof bv === "string") {
      return String(av || "").localeCompare(String(bv || "")) * sign;
    }
    return ((Number(av) || 0) - (Number(bv) || 0)) * sign;
  });
}

function ClubStatHead({ label, colKey, sort, onSort, left = false }) {
  const on = sort.key === colKey;
  return (
    <th className={left ? "l" : ""}>
      <button type="button" className={on ? "is-on" : ""} onClick={() => onSort(colKey)}>
        {label}{on ? (sort.dir === "asc" ? " ↑" : " ↓") : ""}
      </button>
    </th>
  );
}

function teamKeys(team) {
  return [team?.team_id, team?.id, team?.abbrev, team?.abbr, team?.team_abbrev, team?.team_abbr, team?.name, team?.team_name]
    .map(normalizeTeamIdentity)
    .filter(Boolean);
}

function sameClub(player, team) {
  const keys = new Set(teamKeys(team));
  if (!keys.size) return false;
  return [player?.team_id, player?.team, player?.team_abbrev, player?.team_abbr, player?.team_name]
    .map(normalizeTeamIdentity)
    .some((value) => value && keys.has(value));
}

function placeOf(list, team, key, higherBetter) {
  const ranked = [...list].sort((a, b) => {
    const gap = (Number(b?.[key]) || 0) - (Number(a?.[key]) || 0);
    return higherBetter ? gap : -gap;
  });
  const at = ranked.findIndex((row) => sameClub(row, team) || teamKeys(row).some((value) => teamKeys(team).includes(value)));
  return at < 0 ? null : at + 1;
}

function ordinal(n) {
  const v = Math.abs(Number(n) || 0);
  const teen = v % 100;
  if (teen >= 11 && teen <= 13) return `${v}th`;
  const last = v % 10;
  return `${v}${last === 1 ? "st" : last === 2 ? "nd" : last === 3 ? "rd" : "th"}`;
}

function ClubRead({ team, teams, skaters, goalies, yours }) {
  if (!team) return null;
  const pts = Number(team.pts ?? team.points ?? 0);
  const gf = Number(team.gf ?? 0);
  const ga = Number(team.ga ?? 0);
  const played = teams.some((row) => Number(row.gp) > 0);
  const ptsRank = placeOf(teams, team, "pts", true) || placeOf(teams, team, "points", true);
  const gfRank = placeOf(teams, team, "gf", true);
  const gaRank = placeOf(teams, team, "ga", false);
  const byPts = [...teams].sort((a, b) => (Number(b.pts ?? b.points) || 0) - (Number(a.pts ?? a.points) || 0));
  const leader = byPts[0];
  const leaderPts = Number(leader?.pts ?? leader?.points ?? 0);
  const scorers = [...skaters].sort((a, b) => (Number(b.pts) || 0) - (Number(a.pts) || 0));
  const top = scorers[0];
  const net = [...goalies].sort((a, b) => (Number(b.sv_pct) || 0) - (Number(a.sv_pct) || 0))[0];
  const name = teamDisplayLabel(team);
  if (!played) {
    return (
      <aside className="sc-read">
        <strong>{yours ? "Your club" : name}</strong>
        <p>No games yet, so there is nothing to rank. The ledger below is the roster as it stands.</p>
      </aside>
    );
  }
  const gap = leader && !sameClub(leader, team) ? leaderPts - pts : 0;
  return (
    <aside className="sc-read">
      <strong>{yours ? "Your club" : name}</strong>
      <p>
        {ptsRank ? `${ordinal(ptsRank)} of ${teams.length} in points (${pts}).` : `${pts} points.`}
        {gfRank ? ` ${ordinal(gfRank)} in goals for (${gf}).` : ""}
        {gaRank ? ` ${ordinal(gaRank)} in goals against (${ga}, fewer is better).` : ""}
        {gap > 0 && leader ? ` ${leaderPts - pts} points behind ${teamDisplayLabel(leader)}.` : ptsRank === 1 ? " First in the league." : ""}
      </p>
      <p>
        {top ? `Top scorer: ${top.name}, ${top.pts || 0} points in ${top.gp || 0} games.` : "No skater has a point yet."}
        {net && Number(net.gp) > 0 ? ` Best save percentage: ${net.name} at ${fmtSavePct(net.sv_pct)}.` : ""}
      </p>
    </aside>
  );
}

/** One club's skaters and goalies, in the same table as the playoff ledger. */
function MyClubPlayers({ data, team }) {
  const [group, setGroup] = useState("skaters");
  const [sort, setSort] = useState({ key: "pts", dir: "desc" });
  const yours = isUserTeamRow(team, data);
  const skaterPool = yours && (data?.userSkaters || []).length ? data.userSkaters : (data?.skaters || []).filter((row) => sameClub(row, team));
  const goaliePool = yours && (data?.userGoalies || []).length ? data.userGoalies : (data?.goalies || []).filter((row) => sameClub(row, team));
  const skaters = skaterPool;
  const goalies = goaliePool;
  const isSk = group === "skaters";
  const rows = clubSort(isSk ? skaters : goalies, sort.key, sort.dir);
  const onSort = (key) => {
    setSort((cur) => (cur.key === key ? { key, dir: cur.dir === "desc" ? "asc" : "desc" } : { key, dir: key === "name" ? "asc" : "desc" }));
  };
  const head = (label, key, left) => <ClubStatHead label={label} colKey={key} sort={sort} onSort={onSort} left={left} />;
  return (
    <section className="sc-club-players sc-po-main">
      <ClubRead team={team} teams={data?.teams || []} skaters={skaters} goalies={goalies} yours={yours} />
      <div className="sc-po-toggle" role="group" aria-label="Player group">
        <button type="button" className={isSk ? "is-active" : ""} onClick={() => { setGroup("skaters"); setSort({ key: "pts", dir: "desc" }); }}>
          Skaters ({skaters.length})
        </button>
        <button type="button" className={!isSk ? "is-active" : ""} onClick={() => { setGroup("goalies"); setSort({ key: "w", dir: "desc" }); }}>
          Goalies ({goalies.length})
        </button>
      </div>
      <div className="sc-po-tablewrap">
        {rows.length ? (
          <table className="sc-po-table">
            <thead>
              <tr>
                <th>#</th>
                {isSk ? (
                  <>
                    {head("Player", "name", true)}
                    {head("Pos", "position")}
                    {head("GP", "gp")}
                    {head("G", "g")}
                    {head("A", "a")}
                    {head("PTS", "pts")}
                    {head("+/-", "plus_minus")}
                    {head("P/GP", "points_per_game")}
                    {head("SOG", "sog")}
                    {head("TOI/GP", "toi_sec")}
                  </>
                ) : (
                  <>
                    {head("Goalie", "name", true)}
                    {head("GP", "gp")}
                    {head("W", "w")}
                    {head("L", "l")}
                    {head("SV%", "sv_pct")}
                    {head("GAA", "gaa")}
                    {head("SA", "shots_against")}
                    {head("GA", "ga")}
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={r.player_id || r.id || i} className="is-user">
                  <td>{i + 1}</td>
                  <td className="l">{r.name}</td>
                  {isSk ? (
                    <>
                      <td>{r.position || r.pos}</td>
                      <td>{r.gp || 0}</td>
                      <td>{r.g || 0}</td>
                      <td>{r.a || 0}</td>
                      <td className="b">{r.pts || 0}</td>
                      <td>{Number(r.plus_minus || 0) > 0 ? `+${r.plus_minus}` : r.plus_minus || 0}</td>
                      <td>{Number(r.gp) > 0 ? Number(r.points_per_game || 0).toFixed(2) : "—"}</td>
                      <td>{r.sog || 0}</td>
                      <td>{Number(r.gp) > 0 ? fmtToiSec((Number(r.toi_sec) || 0) / Number(r.gp)) : "—"}</td>
                    </>
                  ) : (
                    <>
                      <td>{r.gp || 0}</td>
                      <td className="b">{r.w || 0}</td>
                      <td>{r.l || 0}</td>
                      <td>{fmtSavePct(r.sv_pct)}</td>
                      <td>{r.gaa != null ? Number(r.gaa).toFixed(2) : "—"}</td>
                      <td>{r.shots_against || 0}</td>
                      <td>{r.ga || 0}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="sc-empty">No {isSk ? "skater" : "goalie"} stats for {team ? teamDisplayLabel(team) : "this club"} yet.</p>
        )}
      </div>
    </section>
  );
}

function TeamStatsProfile({
  team,
  data,
  view,
  rankMaps,
}) {
  if (!team) {
    return (
      <section className="sc-team-selected-profile is-empty">
        Select a team to inspect its profile.
      </section>
    );
  }

  const isUser = isUserTeamRow(team, data);
  const leagueRank = getTeamLeagueRank(
    rankMaps,
    team,
    "points"
  );

  const location = [
    team?.division,
    team?.conference,
  ]
    .filter(Boolean)
    .join(" · ");

  const metrics = getTeamProfileMetrics(view);

  return (
    <section className="sc-team-selected-profile">
      <div className="sc-team-profile-identity">
        <div className="sc-team-profile-logo">
          <TeamLogoMark team={team} size="large" />
        </div>

        <div className="sc-team-profile-copy">
          <span>
            {isUser ? "YOUR FRANCHISE" : "SELECTED TEAM"}
          </span>

          <h2>{teamDisplayLabel(team)}</h2>

          <p>
            {location || team?.team_abbrev || teamNameToNhlAbbr(teamDisplayLabel(team)) || "League"}
          </p>
        </div>
      </div>

      <div className="sc-team-profile-headline">
        <div>
          <strong>
            {fmtZero(team.wins)}-{fmtZero(team.losses)}-{fmtZero(team.otl)}
          </strong>
          <span>Record</span>
        </div>

        <div>
          <strong>{fmtZero(team.points)}</strong>
          <span>Points</span>
        </div>

        <div>
          <strong>
            {formatTeamStatValue("goal_diff", team.goal_diff)}
          </strong>
          <span>Goal Diff</span>
        </div>

        <div>
          <strong>
            {leagueRank ? `#${leagueRank}` : "—"}
          </strong>
          <span>League</span>
        </div>
      </div>

      <div className="sc-team-profile-metrics">
        {metrics.map(([label, metric]) => (
          <TeamProfileMetric
            key={metric}
            team={team}
            label={label}
            metric={metric}
            rankMaps={rankMaps}
          />
        ))}
      </div>
    </section>
  );
}

/* NHL standings: Division / Wild Card / Conference / League. Order comes from the
   backend (points, P%, RW, ROW, W, head-to-head, GD) via standings_order. */
const STANDINGS_MODES = [
  { id: "league", label: "League" },
  { id: "conference", label: "Conference" },
  { id: "division", label: "Division" },
  { id: "wildcard", label: "Wild Card" },
];

function standingsFallbackCompare(a, b) {
  const pct = (t) => (t.gp > 0 ? t.pts / (t.gp * 2) : 0);
  return (
    b.pts - a.pts ||
    pct(b) - pct(a) ||
    b.rw - a.rw ||
    b.row - a.row ||
    b.w - a.w ||
    b.gf - b.ga - (a.gf - a.ga) ||
    b.gf - a.gf
  );
}

function buildStandingsRows(teamRows, standings) {
  const byId = new Map();
  (teamRows || []).forEach((t) => byId.set(String(teamRowId(t)), t));
  const src = Array.isArray(standings) && standings.length ? standings : teamRows || [];
  const out = src.map((row) => {
    const id = String(teamRowId(row));
    const team = byId.get(id) || {};
    return {
      ...team,
      ...row,
      team_id: id,
      conference: pickString(row?.conference, team?.conference, ""),
      division: pickString(row?.division, team?.division, ""),
      gp: safeInt(firstPresent(row?.gp, team?.gp), 0),
      w: safeInt(firstPresent(row?.w, row?.wins, team?.wins), 0),
      l: safeInt(firstPresent(row?.l, row?.losses, team?.losses), 0),
      otl: safeInt(firstPresent(row?.otl, team?.otl), 0),
      pts: safeInt(firstPresent(row?.pts, row?.points, team?.points), 0),
      rw: safeInt(firstPresent(row?.rw, team?.rw), 0),
      row: safeInt(firstPresent(row?.row, team?.row), 0),
      gf: safeInt(firstPresent(row?.gf, team?.gf), 0),
      ga: safeInt(firstPresent(row?.ga, team?.ga), 0),
      _order: safeInt(row?.standings_order, 0),
    };
  });
  const ordered = out.length > 0 && out.every((r) => r._order > 0);
  return out.sort((a, b) => (ordered ? a._order - b._order : standingsFallbackCompare(a, b)));
}

const CLINCH_TITLES = {
  p: "Clinched Presidents' Trophy",
  z: "Clinched conference",
  y: "Clinched division",
  x: "Clinched playoff spot",
  e: "Eliminated",
};

function StandingsRow({ t, rankLabel, data, extraClass = "" }) {
  const diff = t.gf - t.ga;
  const classes = [
    isUserTeamRow(t, data) ? "is-user-team-row" : "",
    t.clinch === "e" ? "is-eliminated" : "",
    extraClass,
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <tr className={classes}>
      <td className="is-rk">{rankLabel}</td>
      <td className="is-team">
        <TeamLogoMark team={t} size="table" />
        <span className="sc-standings-team-name">{teamDisplayLabel(t)}</span>
        {t.clinch ? (
          <span className={`sc-clinch-mark sc-clinch-mark--${t.clinch}`} title={CLINCH_TITLES[t.clinch] || ""}>
            {t.clinch}
          </span>
        ) : null}
      </td>
      <td>{t.gp}</td>
      <td>{t.w}</td>
      <td>{t.l}</td>
      <td>{t.otl}</td>
      <td className="is-pts">{t.pts}</td>
      <td>{t.gp > 0 ? (t.pts / (t.gp * 2)).toFixed(3).replace(/^0/, "") : "—"}</td>
      <td className="is-opt">{t.rw}</td>
      <td className="is-opt">{t.row}</td>
      <td className="is-opt">{t.gf}</td>
      <td className="is-opt">{t.ga}</td>
      <td className={diff > 0 ? "is-pos" : diff < 0 ? "is-neg" : ""}>{diff > 0 ? `+${diff}` : diff}</td>
    </tr>
  );
}

const STANDINGS_COL_COUNT = 13;

/**
 * sections: [{ label, rows, rankLabel?: (i) => string, cutAfter?: n, cutLabel? }]
 */
function StandingsGroupTable({ title, note, sections, data }) {
  return (
    <section className="sc-standings-block">
      {title ? (
        <header>
          <strong>{title}</strong>
          {note ? <span>{note}</span> : null}
        </header>
      ) : null}
      <div className="sc-table-wrap sc-standings-wrap" role="region" aria-label={title || "Standings"}>
      <table className="sc-standings-table">
        <thead>
          <tr>
            <th className="is-rk">#</th>
            <th className="is-team">Team</th>
            <th>GP</th>
            <th>W</th>
            <th>L</th>
            <th>OTL</th>
            <th className="is-pts">PTS</th>
            <th>P%</th>
            <th className="is-opt">RW</th>
            <th className="is-opt">ROW</th>
            <th className="is-opt">GF</th>
            <th className="is-opt">GA</th>
            <th>DIFF</th>
          </tr>
        </thead>
        {sections.map((section) => (
          <tbody key={section.label || "rows"}>
            {section.label ? (
              <tr className={`sc-standings-section ${section.tone || ""}`}>
                <td colSpan={STANDINGS_COL_COUNT}>{section.label}</td>
              </tr>
            ) : null}
            {section.rows.length ? (
              section.rows.map((t, i) => (
                <React.Fragment key={t.team_id}>
                  <StandingsRow
                    t={t}
                    data={data}
                    rankLabel={section.rankLabel ? section.rankLabel(i) : i + 1}
                    extraClass={section.cutAfter && i < section.cutAfter ? "is-in" : ""}
                  />
                  {section.cutAfter && i === section.cutAfter - 1 && section.rows.length > section.cutAfter ? (
                    <tr className="sc-standings-cutline">
                      <td colSpan={STANDINGS_COL_COUNT}>
                        <span>{section.cutLabel || "Playoff line"}</span>
                      </td>
                    </tr>
                  ) : null}
                </React.Fragment>
              ))
            ) : (
              <tr>
                <td className="is-empty" colSpan={STANDINGS_COL_COUNT}>No teams yet.</td>
              </tr>
            )}
          </tbody>
        ))}
      </table>
      </div>
    </section>
  );
}

function StandingsClinchLegend({ rows }) {
  if (!rows.some((t) => t && t.clinch)) return null;
  return (
    <p className="sc-clinch-legend">
      <b>p</b> Presidents' Trophy · <b>z</b> conference · <b>y</b> division · <b>x</b> playoff spot · <b>e</b> eliminated
    </p>
  );
}

function TeamStandingsBoard({ rows, data, mode = "division" }) {
  const standingsSrc = data?.franchiseState?.standings;
  const built = useMemo(() => buildStandingsRows(rows, standingsSrc), [rows, standingsSrc]);
  const started = seasonHasStarted(built);
  // 0-0-0 everywhere: any order is a tiebreak artifact, so list clubs by name
  // and draw no seeds or playoff lines until a game is played.
  const standings = useMemo(
    () => (started ? built : [...built].sort((a, b) => teamDisplayLabel(a).localeCompare(teamDisplayLabel(b)))),
    [built, started]
  );
  const noRank = started ? undefined : () => "—";
  const conferences = useMemo(() => {
    const confs = Array.from(new Set(standings.map((t) => t.conference).filter(Boolean)));
    // NHL order: Eastern first.
    return confs.sort((a, b) => (/east/i.test(a) ? -1 : /east/i.test(b) ? 1 : a.localeCompare(b)));
  }, [standings]);
  const divisionsOf = (conf) =>
    Array.from(
      new Set(standings.filter((t) => t.conference === conf).map((t) => t.division).filter(Boolean))
    ).sort();
  const confLabel = (conf) => (/conference/i.test(conf) ? conf : `${conf} Conference`);
  const divLabel = (div) => (/division/i.test(div) ? div : `${div} Division`);

  const renderConference = (conf) => {
    const confRows = standings.filter((t) => t.conference === conf);
    if (mode === "conference") {
      return (
        <StandingsGroupTable
          data={data}
          sections={[{ label: "", rows: confRows, rankLabel: noRank }]}
        />
      );
    }
    if (mode === "division" || !started) {
      return divisionsOf(conf).map((div) => (
        <StandingsGroupTable
          key={div}
          title={divLabel(div)}
          data={data}
          sections={[{
            label: "",
            rows: confRows.filter((t) => t.division === div),
            cutAfter: started ? 3 : 0,
            cutLabel: "Division playoff spots",
            rankLabel: noRank,
          }]}
        />
      ));
    }
    // Wild card: NHL format. Top 3 per division qualify, then the two best
    // remaining clubs in the conference (WC1/WC2). Everyone below is out.
    const top = new Set();
    const sections = divisionsOf(conf).map((div) => {
      const leaders = confRows.filter((t) => t.division === div).slice(0, 3);
      leaders.forEach((t) => top.add(t.team_id));
      return { label: divLabel(div), rows: leaders };
    });
    const rest = confRows.filter((t) => !top.has(t.team_id));
    sections.push({
      label: "Wild Card",
      tone: "is-wildcard",
      rows: rest,
      cutAfter: 2,
      cutLabel: "Playoff line",
      rankLabel: (i) => (i < 2 ? `WC${i + 1}` : String(i + 1)),
    });
    return <StandingsGroupTable data={data} sections={sections} />;
  };

  let body;
  if (mode === "league" || !conferences.length) {
    body = (
      <div className="sc-standings-league">
        <StandingsGroupTable
          title="League"
          note={started ? "Points, then NHL tiebreakers" : "No games played. Listed by name."}
          data={data}
          sections={[{ label: "", rows: standings, rankLabel: noRank }]}
        />
      </div>
    );
  } else {
    body = (
      <div className="sc-standings-confs">
        {conferences.map((conf) => (
          <div key={conf} className={`sc-standings-conf ${/east/i.test(conf) ? "is-east" : "is-west"}`}>
            <h3 className="sc-standings-conf__title">{confLabel(conf)}</h3>
            {renderConference(conf)}
          </div>
        ))}
      </div>
    );
  }

  return (
    <section className="sc-team-table-panel sc-standings-board">
      <div className="sc-standings-scroll">
        {!started && standings.length ? (
          <p className="sc-state-note">No games played yet. Clubs are listed by name; ranks and playoff lines start after opening night.</p>
        ) : null}
        {standings.length ? body : <div className="sc-empty">Standings appear once the schedule is loaded.</div>}
        <StandingsClinchLegend rows={standings} />
      </div>
    </section>
  );
}

function TeamTab({ data, loadState }) {
  const rows = useMemo(() => {
    return data.teams?.length
      ? data.teams
      : data.team
        ? [data.team]
        : [];
  }, [data.teams, data.team]);

  const [view, setView] = useState("standings");
  const [standingsMode, setStandingsMode] = useState("division");
  const [scope, setScope] = useState("league");
  const [search, setSearch] = useState("");
  const [conference, setConference] = useState("all");
  const [division, setDivision] = useState("all");
  const [sortKey, setSortKey] = useState("points");
  const [sortDir, setSortDir] = useState("desc");
  const [selectedTeamId, setSelectedTeamId] = useState("");
  const [clubId, setClubId] = useState("");

  const rankMaps = useMemo(
    () => buildTeamRankMaps(rows),
    [rows]
  );

  useEffect(() => {
    if (!rows.length) return;

    const currentExists = rows.some(
      (team) =>
        teamRowId(team) === selectedTeamId
    );

    if (currentExists) return;

    const preferredTeam =
      rows.find((team) =>
        isUserTeamRow(team, data)
      ) || rows[0];

    setSelectedTeamId(
      teamRowId(preferredTeam)
    );
  }, [rows, selectedTeamId, data]);

  useEffect(() => {
    if (!rows.length || rows.some((team) => teamRowId(team) === clubId)) return;
    const preferred = rows.find((team) => isUserTeamRow(team, data)) || rows[0];
    setClubId(teamRowId(preferred));
  }, [rows, clubId, data]);

  const clubOptions = useMemo(
    () => rows.map((team) => ({
      id: teamRowId(team),
      label: `${teamDisplayLabel(team)}${isUserTeamRow(team, data) ? " (you)" : ""}`,
    })),
    [rows, data]
  );

  const clubTeam = useMemo(
    () => rows.find((team) => teamRowId(team) === clubId) || rows.find((team) => isUserTeamRow(team, data)) || null,
    [rows, clubId, data]
  );

  const conferences = useMemo(() => {
    return Array.from(
      new Set(
        rows
          .map((team) =>
            pickString(team?.conference)
          )
          .filter(Boolean)
      )
    ).sort();
  }, [rows]);

  const divisions = useMemo(() => {
    const eligibleRows =
      conference === "all"
        ? rows
        : rows.filter(
            (team) =>
              normalizeTeamIdentity(
                team?.conference
              ) === conference
          );

    return Array.from(
      new Set(
        eligibleRows
          .map((team) =>
            pickString(team?.division)
          )
          .filter(Boolean)
      )
    ).sort();
  }, [rows, conference]);

  useEffect(() => {
    if (division === "all") return;

    const divisionStillExists =
      divisions.some(
        (item) =>
          normalizeTeamIdentity(item) ===
          division
      );

    if (!divisionStillExists) {
      setDivision("all");
    }
  }, [division, divisions]);

  const filteredTeams = useMemo(() => {
    return filterTeamRows({
      rows,
      search,
      conference,
      division,
      scope,
      data,
    });
  }, [
    rows,
    search,
    conference,
    division,
    scope,
    data,
  ]);

  const sortedTeams = useMemo(() => {
    return sortTeamRows(
      filteredTeams,
      sortKey,
      sortDir
    ).map((team, index) => ({
      ...team,
      _viewRank: index + 1,
    }));
  }, [filteredTeams, sortKey, sortDir]);

  const selectedTeam = useMemo(() => {
    return (
      rows.find(
        (team) =>
          teamRowId(team) ===
          selectedTeamId
      ) ||
      rows.find((team) =>
        isUserTeamRow(team, data)
      ) ||
      rows[0] ||
      null
    );
  }, [rows, selectedTeamId, data]);

  const handleSort = useCallback(
    (key) => {
      if (key === sortKey) {
        setSortDir((current) =>
          current === "desc"
            ? "asc"
            : "desc"
        );
        return;
      }

      setSortKey(key);

      if (key === "name") {
        setSortDir("asc");
        return;
      }

      setSortDir(
        TEAM_METRIC_DIRECTIONS[key] ||
          "desc"
      );
    },
    [sortKey]
  );

  const handleViewChange =
    useCallback((nextView) => {
      setView(nextView.id);
      setSortKey(nextView.defaultSort);
      setSortDir(nextView.defaultDir);
    }, []);

  const resetFilters = useCallback(() => {
    setScope("league");
    setSearch("");
    setConference("all");
    setDivision("all");

    const currentView =
      TEAM_STAT_VIEWS.find(
        (item) => item.id === view
      ) || TEAM_STAT_VIEWS[0];

    setSortKey(currentView.defaultSort);
    setSortDir(currentView.defaultDir);
  }, [view]);

  const sortLabel = useMemo(() => {
    const base = getTeamColumnDefinitions({ data, rankMaps, onSort: () => {} });
    const hit = Object.values(base).find((c) => c && c.sortKey === sortKey);
    return hit?.label || String(sortKey || "").toUpperCase();
  }, [data, rankMaps, sortKey]);

  const columnDefinitions = useMemo(
    () =>
      getTeamColumnDefinitions({
        data,
        rankMaps,
        onSort: handleSort,
        sortKey,
        sortLabel,
      }),
    [data, rankMaps, handleSort, sortKey, sortLabel]
  );

  const columns = (TEAM_COLUMN_PRESETS[view] || [])
    .map((columnKey, index, keys) => {
      const column = columnDefinitions[columnKey];
      if (!column) return null;
      const group = teamColumnGroup(view, columnKey);
      const previous = index > 0 ? teamColumnGroup(view, keys[index - 1]) : "";
      return {
        ...column,
        group,
        className: [column.className, group && group !== previous ? "is-group-start" : ""]
          .filter(Boolean)
          .join(" "),
      };
    })
    .filter(Boolean)
    // A column with no value on any club (BLK, MISS, SH% CF, HD splits the sim
    // doesn't track) printed 32 rows of "—" / 0. Drop it instead.
    .filter((column) => {
      if (TEAM_ALWAYS_SHOWN_COLUMNS.has(column.key) || !rows.length) return true;
      return rows.some((team) => {
        const v = Number(team?.[column.key]);
        return Number.isFinite(v) && v !== 0;
      });
    });
  const wideTable = columns.length >= 16;

  if (
    loadState === "loading" &&
    !rows.length
  ) {
    return (
      <div className="sc-team-state-message">
        <strong>
          Loading team statistics
        </strong>
        <span>
          Preparing league comparison data.
        </span>
      </div>
    );
  }

  if (
    loadState === "error" &&
    !rows.length
  ) {
    return (
      <div className="sc-team-state-message is-error">
        <strong>
          Team statistics unavailable
        </strong>
        <span>
          The league data could not be loaded.
        </span>
      </div>
    );
  }

  return (
    <div className="sc-team-stats-workspace scn-page">
      <TeamStatsToolbar
        standingsMode={standingsMode}
        onStandingsModeChange={setStandingsMode}
        view={view}
        onViewChange={handleViewChange}
        scope={scope}
        onScopeChange={setScope}
        search={search}
        onSearchChange={setSearch}
        conference={conference}
        onConferenceChange={setConference}
        division={division}
        onDivisionChange={setDivision}
        conferences={conferences}
        divisions={divisions}
        visibleCount={sortedTeams.length}
        totalCount={rows.length}
        onReset={resetFilters}
        clubId={clubId}
        onClubChange={setClubId}
        clubOptions={clubOptions}
      />

      {view === "standings" ? (
        <TeamStandingsBoard rows={rows} data={data} mode={standingsMode} />
      ) : view === "roster" ? (
        <MyClubPlayers data={data} team={clubTeam} />
      ) : (
      <section className="sc-team-table-panel">
        {wideTable ? (
          <div className="sc-team-scroll-hint">
            Scroll sideways. Rank and team stay pinned.
          </div>
        ) : null}
        <DataTable
          columns={columns}
          rows={sortedTeams}
          sortKey={sortKey}
          sortDir={sortDir}
          tableClassName={`sc-team-stats-table${wideTable ? " is-wide" : ""}`}
          empty="No teams match the current filters."
          getRowId={(team) =>
            teamRowId(team)
          }
          selectedRowId={selectedTeamId}
          onRowClick={(team) =>
            setSelectedTeamId(
              teamRowId(team)
            )
          }
          rowAriaLabel={(team) =>
            `Select ${teamDisplayLabel(
              team
            )}`
          }
          rowClassName={(team) =>
            isUserTeamRow(team, data)
              ? "is-user-team-row"
              : ""
          }
        />
      </section>
      )}

      {view === "roster" ? null : (
        <TeamStatsProfile
          team={selectedTeam}
          data={data}
          view={view}
          rankMaps={rankMaps}
        />
      )}
    </div>
  );
}
