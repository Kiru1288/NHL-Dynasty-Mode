import PlayerHeadshot from "../../components/PlayerHeadshot";
import { getUniversalOverall } from "../../utils/playerOverall";
import { OvrBadge, PlayerNameCell, PlayerRowActions, SkaterStatCell } from "./cells";
import { fmtMaybeOne, fmtMaybePct, fmtMaybeTwo, fmtSavePct, fmtTwo, fmtZero, hasRealNumber, normalizePct, safe, topBy } from "./format";
import { DataTable, PLAYER_PAGE_SIZE, PagedDataTable } from "./table";

/* =========================================================
   GOALIES TAB
========================================================= */

export function GoaliesTab({
  goalies,
  scope,
  sortKey,
  sortDir,
  changeSort,
  density = "compact",
  page = 1,
  pageSize = PLAYER_PAGE_SIZE.league,
  onPageChange,
  selectedPlayerId = "",
  onSelectPlayer,
  pinnedIds = [],
  onTogglePin,
  onComparePlayer,
}) {
  const goalieRows = goalies || [];

  const actionColumn = {
    label: "",
    key: "actions",
    className: "is-actions-col",
    render: (row) => {
      const id = String(
        row.player_id || row.id
      );

      return (
        <PlayerRowActions
          player={row}
          isPinned={pinnedIds.includes(id)}
          onTogglePin={() =>
            onTogglePin(row)
          }
          onCompare={() =>
            onComparePlayer(row)
          }
        />
      );
    },
  };

  const columns = [
    {
      label: "Goalie",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
      onClick: () =>
        changeSort("name", "asc"),
    },
    {
      label: "GP",
      key: "gp",
      sortKey: "gp",
      align: "right",
      onClick: () => changeSort("gp"),
    },
    {
      label: "GS",
      key: "starts",
      sortKey: "starts",
      align: "right",
      onClick: () =>
        changeSort("starts"),
    },
    {
      label: "W",
      key: "wins",
      sortKey: "wins",
      align: "right",
      onClick: () =>
        changeSort("wins"),
    },
    {
      label: "L",
      key: "losses",
      sortKey: "losses",
      align: "right",
      onClick: () =>
        changeSort("losses", "asc"),
    },
    {
      label: "SV%",
      sortKey: "sv_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtSavePct(row.sv_pct)}
          tone={
            safe(row.sv_pct, 0) >= 0.915
              ? "elite"
              : safe(row.sv_pct, 0) >=
                  0.905
                ? "good"
                : safe(
                      row.sv_pct,
                      0
                    ) < 0.89
                  ? "bad"
                  : ""
          }
        />
      ),
      onClick: () =>
        changeSort("sv_pct"),
    },
    {
      label: "GAA",
      sortKey: "gaa",
      align: "right",
      render: (row) => fmtTwo(row.gaa),
      onClick: () =>
        changeSort("gaa", "asc"),
    },
    {
      label: "SA",
      key: "sa",
      sortKey: "sa",
      align: "right",
      onClick: () => changeSort("sa"),
    },
    {
      label: "SO",
      key: "so",
      sortKey: "so",
      align: "right",
      onClick: () => changeSort("so"),
    },
    {
      label: "Goals saved above expected",
      sortKey: "gsax",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeOne(row.gsax)}
          tone={
            safe(row.gsax, 0) > 0
              ? "good"
              : safe(row.gsax, 0) < 0
                ? "bad"
                : ""
          }
        />
      ),
      onClick: () => changeSort("gsax"),
    },
    {
      label: "QS%",
      sortKey: "quality_start_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(
          row.quality_start_pct
        ),
      onClick: () =>
        changeSort("quality_start_pct"),
    },
    {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) =>
        fmtMaybeTwo(row.war),
      onClick: () => changeSort("war"),
    },
    actionColumn,
  ];

  const qualified =
    scope === "league"
      ? goalieRows.filter(
          (goalie) =>
            safe(goalie.gp, 0) >= 5
        )
      : goalieRows;

  const topSavePct = topBy(
    qualified,
    (goalie) =>
      normalizePct(goalie.sv_pct, 0)
  );
  const topGsax = topBy(
    qualified,
    (goalie) =>
      hasRealNumber(goalie.gsax)
        ? goalie.gsax
        : -999
  );
  const workloadLeader = topBy(
    qualified,
    (goalie) => goalie.sa
  );
  const qualityLeader = topBy(
    qualified,
    (goalie) =>
      normalizePct(
        goalie.quality_start_pct,
        0
      )
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-goalie-table-v2",
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    rowAriaLabel: (row) =>
      `Inspect ${row.name}`,
    empty:
      "No goalies match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-goalies-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>GOALIE DATABASE</span>
          <strong>
            {scope === "team"
              ? "Crease Performance"
              : "League Goalies"}
          </strong>
          <em>
            {qualified.length} qualified · sorted by{" "}
            {String(sortKey).toUpperCase().replace(/_PCT$/, "%").replace(/_/g, " ")}{" "}
            {sortDir === "desc" ? "↓" : "↑"}
          </em>
        </div>
      </header>

      <section className="scn-leadrow">
        <GoalieLeaderCard
          label="Save Percentage"
          goalie={topSavePct}
          value={
            topSavePct
              ? fmtSavePct(
                  topSavePct.sv_pct
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Goals Saved"
          goalie={topGsax}
          value={
            topGsax
              ? fmtMaybeOne(
                  topGsax.gsax
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Workload"
          goalie={workloadLeader}
          value={
            workloadLeader
              ? `${fmtZero(
                  workloadLeader.sa
                )} SA`
              : "—"
          }
          onSelect={onSelectPlayer}
        />

        <GoalieLeaderCard
          label="Quality Starts"
          goalie={qualityLeader}
          value={
            qualityLeader
              ? fmtMaybePct(
                  qualityLeader.quality_start_pct
                )
              : "—"
          }
          onSelect={onSelectPlayer}
        />
      </section>

      {scope === "league" ? (
        <PagedDataTable
          {...tableProps}
          rows={qualified}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      ) : (
        <DataTable
          {...tableProps}
          rows={qualified}
        />
      )}
    </div>
  );
}

export function GoalieLeaderCard({
  label,
  goalie,
  value,
  onSelect,
}) {
  const ovr = goalie ? getUniversalOverall(goalie) : 0;
  return (
    <button
      type="button"
      disabled={!goalie}
      onClick={() => goalie && onSelect(goalie)}
      className="scn-leadcard"
    >
      <span className="scn-leadcard__face">
        {goalie ? (
          <PlayerHeadshot player={{ ...goalie, position: goalie.position || "G" }} size="lg" className="scn-leadcard__shot" style={{ "--size": "var(--scn-lead-face, 76px)" }} showFlag={false} preferPhoto />
        ) : null}
      </span>
      <span className="scn-leadcard__copy">
        <small>{label}</small>
        <span className="scn-pcell__line">
          <strong>{goalie?.name || "—"}</strong>
          {ovr > 0 ? <OvrBadge value={ovr} /> : null}
        </span>
        <em><b>{value}</b></em>
      </span>
    </button>
  );
}
