import { useEffect, useMemo, useState } from "react";
import { useFranchiseState } from "../../game/GameUIContext";
import { formatFranchiseApiError } from "../../services/api";
import { getPlayoffStats } from "../../services/franchiseService";
import { getTeamLogoSrc } from "../../utils/teamLogos";
import { PlayerNameCell } from "./cells";
import { ScPageBar } from "./chrome";
import { useOverallRows } from "./data";
import { fmtSavePct, fmtToiSec } from "./format";
import { StatsDossierHost } from "./PlayerStatsPage";
import { DataTable, rankColumn, rankMapFor, statColumn, useLocalSort } from "./table";

export function PlayoffStatsPage() {
  const franchiseState = useFranchiseState();
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [view, setView] = useState("skaters");
  const [dossierPlayer, setDossierPlayer] = useState(null);
  const skaterSort = useLocalSort("pts");
  const goalieSort = useLocalSort("w");
  useEffect(() => {
    let alive = true;
    getPlayoffStats()
      .then((data) => alive && setState({ loading: false, error: "", data }))
      .catch((err) => alive && setState({ loading: false, error: formatFranchiseApiError(err) || "Could not load playoff stats", data: null }));
    return () => {
      alive = false;
    };
  }, []);

  const data = state.data || {};
  const rawSkaters = useMemo(() => (Array.isArray(data.skaters) ? data.skaters.map((r) => ({ ...r, id: r.player_id, team_abbr: r.team_abbr })) : []), [data.skaters]);
  const rawGoalies = useMemo(() => (Array.isArray(data.goalies) ? data.goalies.map((r) => ({ ...r, id: r.player_id, position: r.position || "G" })) : []), [data.goalies]);
  const skaters = useOverallRows(rawSkaters);
  const goalies = useOverallRows(rawGoalies);
  const series = Array.isArray(data.series) ? data.series : [];
  const userTeam = String(data.user_team_id || "");
  const rounds = [1, 2, 3, 4].map((r) => series.filter((s) => s.round === r)).filter((list) => list.length);
  const roundName = ["", "First Round", "Second Round", "Conference Final", "Stanley Cup Final"];
  const hasGames = skaters.length || goalies.length || series.length;

  const bar = (
    <ScPageBar
      eyebrow="NHL · Playoffs"
      title={data.champion ? `${data.champion} · Stanley Cup Champions` : "Playoff Stats"}
      meta={hasGames ? `${series.length} series · ${skaters.length} skaters · ${goalies.length} goalies` : "Postseason"}
      tabs={hasGames ? [{ id: "skaters", label: "Skaters" }, { id: "goalies", label: "Goalies" }] : null}
      activeTab={view}
      onTabChange={setView}
      tabsLabel="Playoff player group"
    />
  );
  if (state.loading || state.error || !hasGames) {
    return (
      <div className="scn-page sc-po-page">
        {bar}
        <div className="sc-po-empty">
          {state.loading ? "Loading playoff stats…" : state.error ? state.error : (
            <>
              <strong>No playoff games yet</strong>
              <span>Playoff stats show up here once the postseason starts.</span>
            </>
          )}
        </div>
      </div>
    );
  }

  const isSk = view === "skaters";
  const srt = isSk ? skaterSort : goalieSort;
  const rows = srt.sortRows(isSk ? skaters : goalies);
  const col = (label, key, opts = {}) => statColumn(label, key, { ...opts, sort: srt });
  const rank = rankColumn(rankMapFor(rows, srt.sort));
  const nameCol = col(isSk ? "Player" : "Goalie", "name", {
    left: true,
    className: "is-player-col",
    render: (row) => <PlayerNameCell player={row} franchiseState={franchiseState} />,
  });
  const columns = isSk
    ? [
        rank, nameCol,
        col("GP", "gp"), col("G", "g"), col("A", "a"),
        col("PTS", "pts", { className: "is-key-col" }),
        col("+/-", "plus_minus", { render: (r) => (Number(r.plus_minus || 0) > 0 ? `+${r.plus_minus}` : r.plus_minus || 0) }),
        col("P/GP", "p_per_gp", { render: (r) => (Number(r.gp) > 0 ? Number(r.p_per_gp || 0).toFixed(2) : "—") }),
        col("SOG", "sog", { render: (r) => r.sog || 0 }),
        col("TOI/GP", "toi_per_gp_sec", { render: (r) => fmtToiSec(r.toi_per_gp_sec) }),
      ]
    : [
        rank, nameCol,
        col("GP", "gp"), col("W", "w", { className: "is-key-col", render: (r) => r.w || 0 }), col("L", "l", { render: (r) => r.l || 0 }),
        col("SV%", "sv_pct", {
          render: (r) => {
            const sa = Number(r.shots_against || r.goalie_shots_against || 0);
            const ga = Number(r.ga || 0);
            return sa > 0 ? fmtSavePct((sa - ga) / sa) : fmtSavePct(r.sv_pct);
          },
        }),
        col("GAA", "gaa", { render: (r) => (r.gaa != null ? Number(r.gaa).toFixed(2) : "—") }),
        col("SA", "shots_against", { render: (r) => r.shots_against || r.goalie_shots_against || 0 }),
        col("GA", "ga", { render: (r) => r.ga || 0 }),
      ];

  return (
    <div className="scn-page sc-po-page">
      {bar}
      <div className="scn-po">
        <aside className="scn-insight-card scn-po-bracket">
          <header>
            <span>Bracket</span>
            <strong>{data.champion ? `${data.champion} win the Cup` : "Series"}</strong>
            <em>Your series are outlined in yellow.</em>
          </header>
          <div className="scn-po-rounds">
            {rounds.map((list, i) => (
              <div key={i} className="scn-po-round">
                <h4>{roundName[list[0].round] || `Round ${list[0].round}`}</h4>
                {list.map((s, j) => {
                  const done = s.wins_high >= 4 || s.wins_low >= 4;
                  const highWon = s.wins_high > s.wins_low;
                  return (
                    <div key={j} className={`scn-po-series${[s.high_id, s.low_id].includes(userTeam) ? " is-user" : ""}`}>
                      <span className={done && highWon ? "is-win" : done ? "is-out" : ""}>
                        {getTeamLogoSrc(s.high) ? <img src={getTeamLogoSrc(s.high)} alt="" /> : null}
                        {s.high}
                      </span>
                      <b>{s.wins_high}–{s.wins_low}</b>
                      <span className={done && !highWon ? "is-win" : done ? "is-out" : ""}>
                        {s.low}
                        {getTeamLogoSrc(s.low) ? <img src={getTeamLogoSrc(s.low)} alt="" /> : null}
                      </span>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        </aside>
        <section className="sc-overview-module scn-table-card">
          <div className="sc-overview-table-fill">
            <DataTable
              columns={columns}
              rows={rows}
              sortKey={srt.sort.key}
              sortDir={srt.sort.dir}
              density="compact"
              tableClassName="sc-skaters-table-v2 sc-skaters-table-v3"
              getRowId={(row) => row.player_id || row.name}
              rowClassName={(row) => (String(row.team_id) === userTeam ? "is-user-team" : "")}
              onRowClick={(row) => row?.player_id && setDossierPlayer(row)}
              empty="No playoff rows yet."
            />
          </div>
        </section>
      </div>
      {dossierPlayer ? <StatsDossierHost player={dossierPlayer} onClose={() => setDossierPlayer(null)} /> : null}
    </div>
  );
}
