import { useEffect, useMemo, useState } from "react";
import { leaderboardRows } from "../statsCore";
import { AwardsTab } from "./AwardsTab";
import { PlayerNameCell } from "./cells";
import { ScPageBar, ScSearch } from "./chrome";
import { LEAGUE_LEADER_VIEWS } from "./config";
import { fmtMaybeNumber, fmtMaybeOne, fmtMaybeTwo, fmtPct, fmtSavePct, hasRealNumber, safe } from "./format";
import { StatsDossierHost } from "./PlayerStatsPage";
import { PagedDataTable } from "./table";
import { isUserTeamRow } from "./teamModel";

export function LeagueLeadersPage({ data }) {
  const [view, setView] = useState("leaders");

  return (
    <div className="sc-league-leaders-workspace scn-page">
      <ScPageBar
        eyebrow="NHL · League Leaders"
        title={view === "leaders" ? "Category Leaders" : "Award Races"}
        meta={view === "leaders" ? "Top players in every stat category" : "Live trophy ballots"}
        tabs={LEAGUE_LEADER_VIEWS}
        activeTab={view}
        onTabChange={setView}
        tabsLabel="League leaders views"
      />

      <div className="sc-league-leaders-panel">
        {view === "leaders" ? (
          <LeadersTab data={data} />
        ) : (
          <AwardsTab data={data} />
        )}
      </div>
    </div>
  );
}

/* =========================================================
   LEADERS TAB
========================================================= */

const LEADER_CATEGORIES = [
  {
    id: "points", label: "Points", pool: "skaters", metric: "pts",
    columns: [["gp", "GP"], ["g", "G"], ["a", "A"], ["pts", "PTS", true], ["points_per_game", "P/GP"], ["points_per_60", "P/60"]],
  },
  {
    id: "goals", label: "Goals", pool: "skaters", metric: "g",
    columns: [["gp", "GP"], ["g", "G", true], ["sog", "SOG"], ["shooting_pct", "SH%"], ["goals_per_game", "G/GP"], ["goals_per_60", "G/60"]],
  },
  {
    id: "assists", label: "Assists", pool: "skaters", metric: "a",
    columns: [["gp", "GP"], ["a", "A", true], ["pts", "PTS"], ["assists_per_game", "A/GP"], ["assists_per_60", "A/60"]],
  },
  {
    id: "war", label: "WAR", pool: "skaters", metric: "war",
    columns: [["gp", "GP"], ["pts", "PTS"], ["war", "WAR", true]],
  },
  {
    id: "save_pct", label: "Save %", pool: "goalies", metric: "sv_pct", minGp: 5,
    columns: [["gp", "GP"], ["sa", "SA"], ["sv_pct", "SV%", true], ["gaa", "GAA"]],
  },
  {
    id: "gaa", label: "GAA", pool: "goalies", metric: "gaa", minGp: 5,
    columns: [["gp", "GP"], ["sa", "SA"], ["gaa", "GAA", true], ["sv_pct", "SV%"]],
  },
  {
    id: "gsax", label: "Goals saved above expected", pool: "goalies", metric: "gsax",
    columns: [["gp", "GP"], ["sa", "SA"], ["gsax", "Goals saved above expected", true], ["sv_pct", "SV%"]],
  },
];

function formatLeaderCell(key, row) {
  const v = row?.[key];
  if (key === "sv_pct") return fmtSavePct(v);
  if (key === "shooting_pct") return hasRealNumber(v) && safe(row?.sog, 0) > 0 ? fmtPct(v, 1) : "—";
  if (key === "gaa" || /_per_(game|60)$/.test(key)) return fmtMaybeTwo(v);
  if (key === "war") return fmtMaybeTwo(v);
  if (key === "gsax") return fmtMaybeOne(v);
  return fmtMaybeNumber(v);
}

function LeadersTab({ data }) {
  const [category, setCategory] = useState("points");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [dossierPlayer, setDossierPlayer] = useState(null);

  const teams = data?.teams || [];
  const franchiseState = data?.franchiseState || null;
  const active = LEADER_CATEGORIES.find((item) => item.id === category) || LEADER_CATEGORIES[0];

  // Ranks come from the full league pool for the category, so a filtered view
  // never turns a depth player into "#1".
  const rankedRows = useMemo(() => {
    const pool = active.pool === "goalies" ? data.goalies || [] : data.skaters || [];
    const played = pool.filter((row) => safe(row?.gp, 0) > 0);
    return leaderboardRows(played, active.metric, { minGp: active.minGp || 0 });
  }, [active, data.goalies, data.skaters]);

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return rankedRows;
    return rankedRows.filter((row) =>
      [row.name, row.team_name, row.team_abbrev, row.position].some((v) => String(v || "").toLowerCase().includes(q))
    );
  }, [rankedRows, search]);

  useEffect(() => {
    setPage(1);
  }, [category, search]);

  const leaderTie = rankedRows.length > 1 && rankedRows[0]._rank === rankedRows[1]._rank
    ? rankedRows.filter((row) => row._rank === rankedRows[0]._rank).length
    : 0;

  const mine = rankedRows.filter((row) => isUserTeamRow({
    team_id: row.team_id,
    id: row.team,
    abbrev: row.team_abbrev || row.team_abbr,
    name: row.team_name,
  }, data));
  const bestMine = mine[0] || null;
  const leader = rankedRows[0] || null;
  const runner = rankedRows.find((row) => row._rank !== leader?._rank) || null;
  const leaderValue = leader ? formatLeaderCell(active.metric, leader) : "";
  const runnerValue = runner ? formatLeaderCell(active.metric, runner) : "";
  const mineValue = bestMine ? formatLeaderCell(active.metric, bestMine) : "";

  const columns = [
    {
      label: "RK",
      key: "rank",
      className: "is-rank-col",
      title: "League rank. Ties share a rank.",
      render: (row) => <span className="sc-rank-cell">{row._rankLabel}</span>,
    },
    {
      label: active.pool === "goalies" ? "Goalie" : "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope="league"
          teams={teams}
          franchiseState={franchiseState}
          showOvr={false}
        />
      ),
    },
    ...active.columns.map(([key, label, primary]) => ({
      label,
      key,
      align: "right",
      className: primary ? "is-primary-col" : "",
      render: (row) => (primary ? <strong>{formatLeaderCell(key, row)}</strong> : formatLeaderCell(key, row)),
    })),
  ];

  const seasonIdle = !(data.skaters || []).some((row) => safe(row?.gp, 0) > 0)
    && !(data.goalies || []).some((row) => safe(row?.gp, 0) > 0);

  return (
    <div className="sc-leaders-workspace">
      <header className="sc-leader-category-header">
        <strong>League leaders</strong>
        <nav aria-label="Leader category" className="sc-subnav">
          {LEADER_CATEGORIES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={category === item.id ? "is-active" : ""}
              aria-pressed={category === item.id}
              onClick={() => setCategory(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        {active.minGp ? <span className="sc-state-note">Minimum {active.minGp} GP</span> : null}
        {leaderTie ? <span className="sc-state-note">{leaderTie} players tied for the lead</span> : null}
        <ScSearch value={search} onChange={setSearch} placeholder="Filter player or team…" />
      </header>

      {leader && !seasonIdle ? (
        <aside className="sc-read">
          <strong>{active.label}</strong>
          <p>
            {leader.name} leads at {leaderValue}
            {leader.team_abbrev || leader.team_abbr ? ` (${leader.team_abbrev || leader.team_abbr})` : ""}.
            {leaderTie > 1 ? ` ${leaderTie} players are tied.` : runner ? ` Next is ${runner.name} at ${runnerValue}.` : ""}
          </p>
          <p>
            {bestMine
              ? (String(bestMine.player_id || bestMine.id) === String(leader.player_id || leader.id)
                ? "That lead is yours."
                : `Your best is ${bestMine.name}, ${bestMine._rankLabel}, at ${mineValue}.`)
              : "Nobody on your club is on this list yet."}
          </p>
        </aside>
      ) : null}

      {seasonIdle ? (
        <p className="sc-state-note sc-state-note--block">
          No regular-season games played yet. Leaders appear after opening night.
        </p>
      ) : rankedRows.length ? (
        <PagedDataTable
          columns={columns}
          rows={rows}
          page={page}
          onPageChange={setPage}
          pageSize={25}
          density="compact"
          tableClassName="sc-leader-table-v2"
          onRowClick={(row) => row && setDossierPlayer(row)}
          empty={search.trim() ? "No qualified players match your filter." : "No qualified players yet."}
        />
      ) : (
        <p className="sc-state-note sc-state-note--block">
          {active.minGp ? `No goalie has reached ${active.minGp} games played yet.` : "No qualified players yet."}
        </p>
      )}
      {dossierPlayer ? <StatsDossierHost player={dossierPlayer} onClose={() => setDossierPlayer(null)} /> : null}
    </div>
  );
}
