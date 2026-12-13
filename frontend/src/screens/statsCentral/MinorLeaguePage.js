import { useEffect, useState } from "react";
import { getAhlLedger, getEchlLedger, getEuropeLedger } from "../../services/franchiseService";
import { formatClockFromMinutes } from "../../utils/toiFormat";
import { PlayerNameCell } from "./cells";
import { ScPageBar, ScSearch, ScSegmented } from "./chrome";
import { fmtSavePct, safe } from "./format";
import { StatsDossierHost } from "./PlayerStatsPage";
import { DataTable, PagedDataTable, rankColumn, rankMapFor, statColumn, useLocalSort } from "./table";

/* =========================================================
   AHL — same tables as NHL Stats Central, base stats only
========================================================= */
export function AhlStatsPage({ tab, franchiseState, euro = false, echl = false }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  const [scope, setScope] = useState(euro ? "all" : "mine");
  const [euroLeague, setEuroLeagueState] = useState(() => {
    try {
      return window.sessionStorage.getItem("statsCentralEuroLeague") || "KHL";
    } catch {
      return "KHL";
    }
  });
  const setEuroLeague = (code) => {
    setEuroLeagueState(code);
    try {
      window.sessionStorage.setItem("statsCentralEuroLeague", code);
    } catch {
      /* per-viewer convenience only */
    }
  };
  const [pos, setPos] = useState("all");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [view, setView] = useState("skaters");
  const psort = useLocalSort("p");
  const tsort = useLocalSort("pts");
  const [dossierPlayer, setDossierPlayer] = useState(null);

  useEffect(() => {
    setPage(1);
  }, [scope, pos, search, view, euroLeague, tab, psort.sort.key, psort.sort.dir]);

  useEffect(() => {
    let active = true;
    (euro ? getEuropeLedger(euroLeague) : echl ? getEchlLedger() : getAhlLedger())
      .then((res) => { if (active) { setD(res || null); setErr(""); } })
      .catch((e) => { if (active) setErr(e?.message || (euro ? "European stats unavailable" : "AHL stats unavailable")); });
    return () => { active = false; };
  }, [franchiseState?.calendar_cursor, euro, echl, euroLeague]);

  const lgName = euro ? (d?.league_name || euroLeague) : echl ? "ECHL" : "AHL";
  if (!d) {
    return <div className="sc-tab-page"><div className="sc-empty">{err || `Loading ${euro ? "European" : "AHL"} stats…`}</div></div>;
  }

  const col = (label, key, opts = {}) => statColumn(label, key, { ...opts, sort: psort });
  const playerCell = (row) => (
    <PlayerNameCell player={{ ...row, id: row.player_id, position: row.pos }} teams={[]} franchiseState={franchiseState} />
  );
  const scoped = (rows) => {
    const q = search.trim().toLowerCase();
    return rows
      .filter((r) => (scope === "mine" ? r.user_org : scope === "signable" ? r.signable : true))
      .filter((r) => (pos === "all" ? true : pos === "f" ? r.pos === "F" : r.pos === "D"))
      .filter((r) => !q || [r.name, r.team, r.pos].some((v) => String(v || "").toLowerCase().includes(q)));
  };

  // One club in view: the team column would repeat the same name on every row.
  const skaters = scoped(psort.sortRows(d.skaters || []));
  const goalies = scoped(psort.sortRows(d.goalies || []));
  const singleClub = new Set(scoped([...(d.skaters || []), ...(d.goalies || [])]).map((r) => r.team)).size <= 1;
  const teamCol = singleClub ? [] : [col("Team", "team", { left: true, className: "is-team-col" })];
  const playerRanks = rankMapFor(view === "skaters" ? skaters : goalies, psort.sort);
  const nhleFactor = euro ? Number(d?.league?.nhle) : NaN;
  const skaterCols = [
    rankColumn(playerRanks),
    col("Player", "name", { left: true, className: "is-player-col", render: playerCell }),
    ...teamCol,
    col("Age", "age", { className: "is-age-col" }),
    col("GP", "gp"),
    col("G", "g"),
    col("A", "a"),
    col("P", "p"),
    col("+/-", "pm"),
    col("PIM", "pim"),
    col("SOG", "sog"),
    col("P/GP", "ppg", { render: (r) => (Number(r.gp) > 0 ? Number(r.ppg || 0).toFixed(2) : "—") }),
    euro
      ? {
          ...col("TOI est.", "toi", { render: (r) => (r.toi ? formatClockFromMinutes(Number(r.toi)) : "—") }),
          description: "Estimated, not tracked. European box scores here don't log shifts: core forwards are modeled at 17:30 and core defence at 21:30 a night.",
        }
      : col("TOI", "toi", { render: (r) => (r.toi ? formatClockFromMinutes(Number(r.toi)) : "—") }),
    ...(euro
      ? [{
          ...col("NHLe/82", "nhle82", { render: (r) => (r.nhle82 != null ? r.nhle82 : "—") }),
          description: `NHL-equivalent points over 82 games: points per game × league factor${Number.isFinite(nhleFactor) ? ` (${nhleFactor.toFixed(2)} here)` : ""} × 82. Factors are fixed per league in the game's league table, in the range of public NHLe research; they are not fitted to this save.`,
        }]
      : []),
  ];
  const goalieCols = [
    rankColumn(playerRanks),
    col("Goalie", "name", { left: true, className: "is-player-col", render: playerCell }),
    ...teamCol,
    col("Age", "age", { className: "is-age-col" }),
    col("GP", "gp"),
    col("W", "w"),
    col("L", "l"),
    col("OTL", "otl"),
    col("SV%", "sv_pct", { render: (r) => (Number(r.gp) > 0 ? fmtSavePct(r.sv_pct) : "—") }),
    col("GAA", "gaa", { render: (r) => (Number(r.gp) > 0 && r.gaa != null ? Number(r.gaa).toFixed(2) : "—") }),
    col("SO", "so"),
  ];
  const tcol = (label, key, opts = {}) => statColumn(label, key, { ...opts, sort: tsort });
  const teamRows = tsort.sortRows(d.teams || []);
  const teamCols = [
    rankColumn(rankMapFor(teamRows, tsort.sort, { idOf: (r) => String(r.team_id) }), (r) => String(r.team_id)),
    tcol("Team", "name", { left: true, className: "is-player-col", render: (r) => <strong>{r.name}{r.parent_abbr ? <em style={{ marginLeft: 6, opacity: 0.6, fontStyle: "normal" }}>{r.parent_abbr}</em> : null}</strong> }),
    tcol("GP", "gp"), tcol("W", "w"), tcol("L", "l"), tcol("OTL", "otl"), tcol("PTS", "pts"),
    tcol("P%", "pts_pct", { render: (r) => (safe(r.gp, 0) > 0 ? Number(r.pts_pct || 0).toFixed(3).replace(/^0/, "") : "—") }),
    tcol("GF", "gf"), tcol("GA", "ga"), tcol("DIFF", "diff", { render: (r) => (r.diff > 0 ? `+${r.diff}` : r.diff) }),
    tcol("SF", "shots"), tcol("SA", "shots_against"),
    tcol("SH%", "sh_pct", { render: (r) => (safe(r.shots, 0) > 0 ? `${Number(r.sh_pct || 0).toFixed(1)}%` : "—") }),
    tcol("SV%", "sv_pct", { render: (r) => (safe(r.shots_against, 0) > 0 ? Number(r.sv_pct || 0).toFixed(3).replace(/^0/, "") : "—") }),
    tcol("L10", "last10", { left: true }), tcol("STRK", "streak", { left: true }),
  ];
  const mine = (d.teams || []).find((t) => t.user);
  const through = d.last_game_date ? `Through ${d.last_game_date}` : euro ? "Season starts Sept 15" : echl ? "Season starts Oct 17" : "Season starts Oct 10";
  const euroPicker = euro ? (
    <ScSegmented label="League" value={euroLeague} onChange={setEuroLeague} options={(d.leagues || []).map((x) => [x.code, x.name])} />
  ) : null;
  const scopeLabel = scope === "mine" ? "My affiliate" : scope === "signable" ? "NHL-signable" : `All ${lgName}`;

  if (tab === "team_stats") {
    return (
      <div className="sc-tab-page scn-page">
        <ScPageBar
          eyebrow={`${lgName} · Team Stats`}
          title={euro ? `${d.league_full || lgName} Standings` : `${lgName} Standings`}
          meta={`${mine ? `${mine.name} ${mine.w}-${mine.l}-${mine.otl}, ${mine.pts} pts · ` : ""}${(d.teams || []).length} clubs · ${euro && d.points_system === "3pt" ? "3 pts a regulation win · " : ""}${through}`}
          filters={euroPicker}
        />
        <section className="sc-overview-module">
          <div className="sc-overview-table-fill">
            <DataTable
              columns={teamCols}
              rows={teamRows}
              sortKey={tsort.sort.key}
              sortDir={tsort.sort.dir}
              density="compact"
              tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-ahl-table sc-ahl-team-table"
              getRowId={(row) => row.team_id}
              rowClassName={(row) => (row.user ? "is-user-team" : "")}
              empty={`No ${lgName} games played yet.`}
            />
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="sc-tab-page scn-page">
      <ScPageBar
        eyebrow={`${lgName} · ${tab === "league_leaders" ? "League Leaders" : "Player Stats"}`}
        title={scopeLabel}
        meta={`${tab === "league_leaders"
          ? `Top ${Math.min(25, (view === "skaters" ? skaters : goalies).length)}`
          : `${(view === "skaters" ? skaters : goalies).length} ${view}`} · ${through}`}
        tabs={[{ id: "skaters", label: "Skaters" }, { id: "goalies", label: "Goalies" }]}
        activeTab={view}
        onTabChange={(v) => { setView(v); psort.setSort({ key: v === "goalies" ? "w" : "p", dir: "desc" }); }}
        tabsLabel="Player group"
        filters={
          <>
            {euroPicker}
            <ScSegmented
              label="Show"
              value={scope}
              onChange={setScope}
              options={euro ? [["all", `All ${lgName}`], ["signable", "NHL-signable"]] : [["all", `All ${lgName}`], ["mine", "My affiliate"]]}
            />
            {view === "skaters" ? (
              <ScSegmented label="Position" value={pos} onChange={setPos} options={[["all", "All"], ["f", "Forwards"], ["d", "Defence"]]} />
            ) : null}
            <ScSearch value={search} onChange={setSearch} placeholder="Search player or team…" />
          </>
        }
        onReset={search || pos !== "all" ? () => { setSearch(""); setPos("all"); setPage(1); } : undefined}
      />
      <section className="sc-overview-module sc-overview-scoring-leaders">
        <div className="sc-overview-table-fill">
          {tab === "league_leaders" ? (
            <DataTable
              columns={view === "skaters" ? skaterCols : goalieCols}
              rows={(view === "skaters" ? skaters : goalies).slice(0, 25)}
              sortKey={psort.sort.key}
              sortDir={psort.sort.dir}
              density="compact"
              tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table sc-ahl-table"
              getRowId={(row) => row.player_id}
              onRowClick={(row) => row?.player_id && setDossierPlayer(row)}
              empty={`No ${lgName} games played yet.`}
            />
          ) : (
            <PagedDataTable
              columns={view === "skaters" ? skaterCols : goalieCols}
              rows={view === "skaters" ? skaters : goalies}
              page={page}
              onPageChange={setPage}
              pageSize={40}
              sortKey={psort.sort.key}
              sortDir={psort.sort.dir}
              density="compact"
              tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table sc-ahl-table"
              getRowId={(row) => row.player_id}
              onRowClick={(row) => row?.player_id && setDossierPlayer(row)}
              empty={search.trim() ? `No ${lgName} players match "${search.trim()}".` : `No ${lgName} games played yet.`}
            />
          )}
        </div>
      </section>
      {dossierPlayer ? <StatsDossierHost player={dossierPlayer} onClose={() => setDossierPlayer(null)} /> : null}
    </div>
  );
}
