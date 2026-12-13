import { useEffect, useMemo, useState } from "react";
import InternationalTournamentMenu from "../../events/internationalTournament/InternationalTournamentMenu";
import { useFranchiseState } from "../../game/GameUIContext";
import { formatFranchiseApiError } from "../../services/api";
import { getInternationalHub, getProspectLedger } from "../../services/franchiseService";
import { getTeamLogoSrc } from "../../utils/teamLogos";
import { AnyPlayerDossier, UniversalPlayerSearch } from "../RosterScreen";
import { competitionRanks, rankLabel, stableSort } from "../statsCore";
import { PlayerNameCell } from "./cells";
import { ScPageBar, ScSearch, ScSegmented, ScSelect } from "./chrome";
import { useOverallRows } from "./data";
import { teamIdFromInfo } from "./format";
import { PagedDataTable, statColumn } from "./table";

/* =========================================================
   PROSPECT LEDGER — junior / college / European leagues
========================================================= */

const PROSPECT_STATUS = ["All", "Draft eligible", "Overage", "Future class", "Exceptional", "Drafted", "Undrafted"];

/** Summer youth tournaments (U15-U18): the future draft classes, playing each other. */
function YouthTournamentStrip({ standalone = false }) {
  const [rows, setRows] = useState(null);
  const [open, setOpen] = useState("");
  useEffect(() => {
    let live = true;
    getInternationalHub()
      .then((h) => live && setRows((h?.tournaments || []).filter((t) => t.youth)))
      .catch(() => live && setRows([]));
    return () => { live = false; };
  }, [open]);
  if (!rows || !rows.length) {
    if (!standalone) return null;
    return <div className="sc-po-empty">{rows ? "No youth tournaments scheduled yet." : "Loading youth tournaments…"}</div>;
  }
  const fmt = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "");
  return (
    <section className="sc-youth">
      <div className="sc-youth-head">
        <span>Summer youth hockey</span>
        <p>Next summer's U15 to U18 tournaments, played by the real kids in the next four draft classes. They run on the free-agency days in July.</p>
      </div>
      <div className="sc-youth-cards">
        {rows.map((t) => (
          <button key={t.id} type="button" className={`sc-youth-card is-${t.status}`} onClick={() => setOpen(t.id)}>
            <b>{String(t.kind || "").toUpperCase()}</b>
            <strong>{t.label}</strong>
            <small>{fmt(t.start)} to {fmt(t.end)} · {t.draft_year} draft class</small>
            <em>{t.status === "complete" ? (t.podium?.[0] ? `Gold: ${t.podium[0].name}` : "Final") : t.status === "live" ? "Live now" : t.status === "ready" ? "Rosters set" : "Projected rosters"}</em>
          </button>
        ))}
      </div>
      {open ? <InternationalTournamentMenu youthOnly initialId={open} onClose={() => setOpen("")} /> : null}
    </section>
  );
}

export function ProspectLedgerPage() {
  const franchiseState = useFranchiseState();
  const [dossierRow, setDossierRow] = useState(null);
  const [state, setState] = useState({ loading: true, error: "", data: null });
  const [leagueCode, setLeagueCode] = useState("all");
  const [status, setStatus] = useState("All");
  const [pos, setPos] = useState("all");
  const [sort, setSort] = useState("pts");
  const [q, setQ] = useState("");
  const [rightsTeam, setRightsTeam] = useState("all");
  const [page, setPage] = useState(1);
  const [plView, setPlView] = useState("ledger");
  const userTeamId = teamIdFromInfo(franchiseState?.team || franchiseState?.user_team || {}, "");
  // Refetch when the calendar moves (a sim with this page open used to leave the old lines up).
  const ledgerDayKey = `${franchiseState?.calendar_cursor ?? ""}|${franchiseState?.prospect_revision ?? ""}`;
  useEffect(() => {
    let alive = true;
    getProspectLedger()
      .then((data) => alive && setState({ loading: false, error: "", data }))
      .catch((err) => alive && setState((prev) => (prev.data ? prev : { loading: false, error: formatFranchiseApiError(err) || "Could not load prospects", data: null })));
    return () => {
      alive = false;
    };
  }, [ledgerDayKey]);

  const data = state.data || {};
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const list = (Array.isArray(data.rows) ? data.rows : []).filter((r) => {
      if (leagueCode !== "all" && r.league_code !== leagueCode) return false;
      if (status !== "All" && r.status !== status) return false;
      if (pos === "F" && (r.position === "D" || r.position === "G")) return false;
      if (pos !== "all" && pos !== "F" && r.position !== pos) return false;
      if (rightsTeam !== "all" && String(r.rights_team_abbr || r.rights_team || "") !== rightsTeam) return false;
      if (needle && ![r.name, r.club, r.league, r.rights_team, r.rights_team_abbr].some((v) => String(v || "").toLowerCase().includes(needle))) return false;
      return true;
    });
    const key = sort;
    const played = (r) => !r.real && Number(r.gp || 0) > 0;
    const ranks = competitionRanks(list.filter(played), (r) => r[key], { idFn: (r) => String(r.player_id) });
    return stableSort(list, (r) => (played(r) ? r[key] : null), {
      tiebreakers: [
        (a, b) => Number(b.pts || 0) - Number(a.pts || 0),
        (a, b) => Number(a.gp || 0) - Number(b.gp || 0),
        (a, b) => String(a.name || "").localeCompare(String(b.name || "")),
      ],
    }).map((r) => {
      const rank = played(r) ? ranks.get(String(r.player_id)) : 0;
      return { ...r, id: r.player_id, _rankLabel: rankLabel(rank, ranks) };
    });
  }, [data.rows, leagueCode, status, pos, sort, q, rightsTeam]);

  useEffect(() => {
    setPage(1);
  }, [leagueCode, status, pos, sort, q, rightsTeam]);

  // Exact OVR is the franchise's own knowledge only: prospects whose rights you hold.
  const withOvr = useOverallRows(rows);
  const visibleRows = useMemo(
    () => withOvr.map((r) => ({ ...r, _ownRights: Boolean(userTeamId) && String(r.rights_team_id || "") === String(userTeamId) })),
    [withOvr, userTeamId]
  );
  const statusTag = (r) => (
    <span className={`scn-tag is-${String(r.status || "").toLowerCase().replace(/\s+/g, "-")}`}>
      {r.status}
      {r.status !== "Drafted" && r.draft_year ? ` · ${r.draft_year}` : ""}
    </span>
  );
  // The ledger only ranks downward on production, so a header click picks the metric.
  const ledgerSort = { toggle: (key) => setSort(key) };
  const pcol = (label, key, { sortable, ...opts } = {}) =>
    statColumn(label, key, { ...opts, sort: sortable ? ledgerSort : undefined });
  const prospectColumns = [
    { label: "RK", key: "rank", className: "is-rank-col", render: (row) => <span className="sc-rank-cell">{row._rankLabel}</span> },
    pcol("Player", "name", {
      left: true,
      className: "is-player-col",
      render: (r) => <PlayerNameCell player={r} franchiseState={franchiseState} showOvr={r._ownRights} sub="" />,
    }),
    pcol("Age", "age", { render: (r) => (Number(r.age) > 0 ? r.age : "—") }),
    pcol("Club", "club", { left: true, render: (r) => r.club || "—" }),
    pcol("League", "league", { left: true, render: (r) => r.league || "—" }),
    pcol("NHL rights", "rights_team_abbr", {
      render: (r) => (r.rights_team_abbr || r.rights_team ? (
        <span className="scn-rights" title={`Rights: ${r.rights_team}`}>
          {getTeamLogoSrc(r.rights_team_abbr || r.rights_team) ? <img src={getTeamLogoSrc(r.rights_team_abbr || r.rights_team)} alt="" /> : null}
          <b>{r.rights_team_abbr || r.rights_team}</b>
        </span>
      ) : "—"),
    }),
    pcol("GP", "gp", { render: (r) => (r.real ? "—" : r.gp) }),
    pcol("G", "g", { sortable: true, render: (r) => (r.real ? "—" : r.g) }),
    pcol("A", "a", { sortable: true, render: (r) => (r.real ? "—" : r.a) }),
    pcol("PTS", "pts", { sortable: true, className: "is-key-col", render: (r) => (r.real ? "—" : r.pts) }),
    pcol("P/GP", "ppg", { sortable: true, render: (r) => (r.real || !(Number(r.gp) > 0) ? "—" : Number(r.ppg || 0).toFixed(2)) }),
    pcol("Status", "status", { render: statusTag }),
  ];

  const rightsTeams = useMemo(() => {
    const seen = new Map();
    (Array.isArray(data.rows) ? data.rows : []).forEach((r) => {
      const abbr = String(r.rights_team_abbr || r.rights_team || "");
      if (abbr && !seen.has(abbr)) seen.set(abbr, String(r.rights_team || abbr));
    });
    return [...seen.entries()].sort((a, b) => a[1].localeCompare(b[1]));
  }, [data.rows]);

  const leagues = Array.isArray(data.leagues) ? data.leagues : [];
  const resetProspects = () => {
    setLeagueCode("all");
    setStatus("All");
    setPos("all");
    setRightsTeam("all");
    setQ("");
    setSort("pts");
    setPage(1);
  };
  const ledgerReady = !state.loading && !state.error;
  const bar = (
    <ScPageBar
      eyebrow="NHL · Prospects"
      title={plView === "youth" ? "Summer Youth Hockey" : "Prospect Ledger"}
      meta={plView === "youth"
        ? "U15 to U18 tournaments for the next four draft classes · July"
        : ledgerReady ? `${rows.length} of ${data.count || 0} prospects${data.draft_year ? ` · ${data.draft_year} draft` : ""}` : "Junior, college and European leagues"}
      tabs={[{ id: "ledger", label: "Ledger" }, { id: "youth", label: "Youth Tournaments" }]}
      activeTab={plView}
      onTabChange={setPlView}
      tabsLabel="Prospect views"
      filters={plView === "ledger" && ledgerReady ? (
        <>
          <ScSelect label="League" value={leagueCode} onChange={setLeagueCode}>
            <option value="all">All ({leagues.length})</option>
            {leagues.map((l) => (
              <option key={l.code} value={l.code}>{l.name}</option>
            ))}
          </ScSelect>
          <ScSelect label="Status" value={status} onChange={setStatus}>
            {PROSPECT_STATUS.map((st) => (
              <option key={st} value={st}>{st === "Exceptional" ? "Exceptional (15–16)" : st === "Draft eligible" ? `Draft eligible ${data.draft_year || ""}` : st}</option>
            ))}
          </ScSelect>
          <ScSelect label="Position" value={pos} onChange={setPos}>
            <option value="all">All</option>
            <option value="F">Forwards</option>
            <option value="C">C</option>
            <option value="LW">LW</option>
            <option value="RW">RW</option>
            <option value="D">D</option>
            <option value="G">G</option>
          </ScSelect>
          <ScSelect label="NHL rights" value={rightsTeam} onChange={(v) => { setRightsTeam(v); setPage(1); }}>
            <option value="all">All ({rightsTeams.length})</option>
            {rightsTeams.map(([abbr, name]) => (
              <option key={abbr} value={abbr}>{name}</option>
            ))}
          </ScSelect>
          <ScSegmented label="Sort" value={sort} onChange={setSort} options={[["pts", "Points"], ["g", "Goals"], ["a", "Assists"], ["ppg", "P/GP"]]} />
          <ScSearch value={q} onChange={(v) => { setQ(v); setPage(1); }} placeholder="Search player, club or NHL team" />
          <div className="scn-universal">
            <UniversalPlayerSearch franchiseState={franchiseState} placeholder="Any player, any league…" />
          </div>
        </>
      ) : null}
      onReset={plView === "ledger" && ledgerReady ? resetProspects : undefined}
    />
  );

  if (plView === "youth") {
    return (
      <div className="scn-page">
        {bar}
        <div className="sc-pl">
          <YouthTournamentStrip standalone />
        </div>
      </div>
    );
  }
  if (!ledgerReady) {
    return (
      <div className="scn-page">
        {bar}
        <div className="sc-po-empty">{state.loading ? "Loading prospect ledger…" : state.error}</div>
      </div>
    );
  }

  return (
    <div className="scn-page">
    {bar}
    <div className="sc-overview-module scn-table-card">
      <div className="sc-overview-table-fill scn-pl-scroll">
        <PagedDataTable
          columns={prospectColumns}
          rows={visibleRows}
          page={page}
          onPageChange={setPage}
          pageSize={50}
          sortKey={sort}
          sortDir="desc"
          density="compact"
          tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 scn-pl-table"
          getRowId={(row) => row.player_id || row.name}
          onRowClick={(row) => row?.player_id && setDossierRow(row)}
          empty="No prospects match these filters."
        />
      </div>
      {dossierRow ? (
        <AnyPlayerDossier
          key={dossierRow.player_id}
          playerId={dossierRow.player_id}
          franchiseState={franchiseState}
          onClose={() => setDossierRow(null)}
        />
      ) : null}
    </div>
    </div>
  );
}
