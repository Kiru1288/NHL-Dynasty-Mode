import { useMemo } from "react";
import { PlayerNameCell, stopRowAction } from "./cells";
import { fmtZero, formatTOISplit, safe } from "./format";
import { DataTable } from "./table";

export function SpecialTeamsTab({
  players,
  scope,
  density,
  selectedPlayerId,
  onSelectPlayer,
  onComparePlayer,
}) {
  const ppRows = useMemo(
    () =>
      [...players]
        .filter(
          (player) =>
            safe(player.pp_toi_sec, 0) > 0 ||
            safe(player.pp_points, 0) > 0
        )
        .sort((a, b) => {
          const pointDifference =
            safe(b.pp_points, 0) -
            safe(a.pp_points, 0);

          if (pointDifference !== 0) {
            return pointDifference;
          }

          return (
            safe(b.pp_toi_sec, 0) -
            safe(a.pp_toi_sec, 0)
          );
        })
        .slice(0, scope === "league" ? 16 : 10),
    [players, scope]
  );

  const pkRows = useMemo(
    () =>
      [...players]
        .filter(
          (player) =>
            safe(player.pk_toi_sec, 0) > 0 ||
            safe(player.sh_points, 0) > 0
        )
        .sort(
          (a, b) =>
            safe(b.pk_toi_sec, 0) -
            safe(a.pk_toi_sec, 0)
        )
        .slice(0, scope === "league" ? 16 : 10),
    [players, scope]
  );

  const actionColumn = {
    label: "",
    key: "actions",
    className: "is-actions-col",
    render: (row) => (
      <button
        type="button"
        className="scn-rowbtn is-compare"
        onClick={(event) =>
          stopRowAction(event, () =>
            onComparePlayer(row)
          )
        }
      >
        ⇄ Compare
      </button>
    ),
  };

  const ppColumns = [
    {
      label: "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
    },
    {
      label: "GP",
      key: "gp",
      align: "right",
    },
    {
      label: "PP PTS",
      align: "right",
      render: (row) =>
        fmtZero(row.pp_points),
    },
    {
      label: "PPG",
      align: "right",
      render: (row) => fmtZero(row.ppg),
    },
    {
      label: "PPA",
      align: "right",
      render: (row) => fmtZero(row.ppa),
    },
    {
      label: "PP TOI/GP",
      align: "right",
      render: (row) =>
        formatTOISplit(
          row.pp_toi_sec,
          row.gp
        ),
    },
    actionColumn,
  ];

  const pkColumns = [
    {
      label: "Player",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          scope={scope}
        />
      ),
    },
    {
      label: "GP",
      key: "gp",
      align: "right",
    },
    {
      label: "PK TOI/GP",
      align: "right",
      render: (row) =>
        formatTOISplit(
          row.pk_toi_sec,
          row.gp
        ),
    },
    {
      label: "SHP",
      align: "right",
      render: (row) =>
        fmtZero(row.sh_points),
    },
    {
      label: "BLK",
      align: "right",
      render: (row) => fmtZero(row.blk),
    },
    {
      label: "TAK",
      align: "right",
      render: (row) =>
        fmtZero(row.takeaways),
    },
    actionColumn,
  ];

  return (
    <div className="sc-special-teams-page">
      <section className="sc-special-team-panel">
        <header>
          <span>POWER PLAY</span>
          <strong>Man-Advantage Production</strong>
          <em>{ppRows.length} qualified</em>
        </header>

        <DataTable
          columns={ppColumns}
          rows={ppRows}
          density={density}
          selectedRowId={selectedPlayerId}
          onRowClick={onSelectPlayer}
          empty="No power-play usage has been recorded."
        />
      </section>

      <section className="sc-special-team-panel">
        <header>
          <span>PENALTY KILL</span>
          <strong>Short-Handed Usage</strong>
          <em>{pkRows.length} qualified</em>
        </header>

        <DataTable
          columns={pkColumns}
          rows={pkRows}
          density={density}
          selectedRowId={selectedPlayerId}
          onRowClick={onSelectPlayer}
          empty="No penalty-kill usage has been recorded."
        />
      </section>
    </div>
  );
}
