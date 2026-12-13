import PlayerHeadshot from "../../components/PlayerHeadshot";
import { PlayerNameCell, SkaterStatCell, stopRowAction } from "./cells";
import { getPlayerInsightRows } from "./data";
import { fmtMaybeNumber, fmtMaybeOne, fmtMaybePct, fmtMaybeTwo, fmtTwo, fmtZero, formatSigned, hasRealNumber, safe } from "./format";
import { getGFPercentSample, getMetricTone, getStablePctTone } from "./skaterMetrics";
import { DataTable, PLAYER_PAGE_SIZE, PagedDataTable } from "./table";

/* =========================================================
   ADVANCED TAB
========================================================= */

export function AdvancedTab({
  players,
  scope,
  changeSort,
  sortKey,
  sortDir,
  density = "compact",
  page = 1,
  pageSize = PLAYER_PAGE_SIZE.league,
  onPageChange,
  selectedPlayerId = "",
  onSelectPlayer,
  onComparePlayer,
}) {
  const columns = [
    {
      label: "Player",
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
      label: "P/60",
      sortKey: "points_per_60",
      align: "right",
      render: (row) =>
        fmtTwo(row.points_per_60),
      onClick: () =>
        changeSort("points_per_60"),
    },
    {
      label: "CF%",
      sortKey: "cf_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(row.cf_pct),
      onClick: () =>
        changeSort("cf_pct"),
    },
    {
      label: "FF%",
      sortKey: "ff_pct",
      align: "right",
      render: (row) =>
        fmtMaybePct(row.ff_pct),
      onClick: () =>
        changeSort("ff_pct"),
    },
    {
      label: "x Goal Share",
      sortKey: "xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(
            row.xgf_pct
          )}
          tone={getStablePctTone(
            "xgf_pct",
            row.xgf_pct,
            safe(row.xgf, 0) +
              safe(row.xga, 0)
          )}
        />
      ),
      onClick: () =>
        changeSort("xgf_pct"),
    },
    {
      label: "Goal Share",
      sortKey: "gf_pct",
      align: "right",
      render: (row) => {
        const sample =
          getGFPercentSample(row);

        return sample > 0
          ? fmtMaybePct(row.gf_pct)
          : "—";
      },
      onClick: () =>
        changeSort("gf_pct"),
    },
    {
      label: "iXG",
      sortKey: "ixg",
      align: "right",
      render: (row) =>
        hasRealNumber(row.ixg) ? Number(row.ixg).toFixed(1) : "—",
      onClick: () => changeSort("ixg"),
    },
    {
      label: "xA",
      sortKey: "xa",
      align: "right",
      render: (row) =>
        fmtMaybeNumber(row.xa),
      onClick: () => changeSort("xa"),
    },
    {
      label: "Finish",
      sortKey: "finishing",
      align: "right",
      render: (row) =>
        hasRealNumber(row.finishing)
          ? formatSigned(
              row.finishing,
              1
            )
          : "—",
      onClick: () =>
        changeSort("finishing"),
    },
    {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) => (
        <span
          className={`sc-impact-text is-${getMetricTone(
            "war",
            row.war,
            row
          )}`}
        >
          {fmtMaybeTwo(row.war)}
        </span>
      ),
      onClick: () => changeSort("war"),
    },
    {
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
    },
  ];

  const processRows = getPlayerInsightRows(
    players,
    "process",
    5
  );
  const regressionRows = getPlayerInsightRows(
    players,
    "regression",
    5
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-analytics-table-v2",
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    empty:
      "No advanced player analytics match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-analytics-page-v2">
      <section className="scn-insights">
        <div className="scn-insight-card is-process">
          <header>
            <span>Strong process</span>
            <strong>Results Lagging</strong>
            <em>Win the chances (x Goal Share) but finish below expected. Due to bounce back.</em>
          </header>
          <HiddenValueList
            players={processRows}
            onSelectPlayer={onSelectPlayer}
          />
        </div>

        <div className="scn-insight-card is-regression">
          <header>
            <span>Finishing</span>
            <strong>Regression Flags</strong>
            <em>Goals far from expected (iXG). Green runs hot, red runs cold.</em>
          </header>
          <RegressionList
            players={regressionRows}
            onSelectPlayer={onSelectPlayer}
          />
        </div>
      </section>

      {scope === "league" ? (
        <PagedDataTable
          {...tableProps}
          rows={players}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      ) : (
        <DataTable
          {...tableProps}
          rows={players}
        />
      )}
    </div>
  );
}

function InsightTiles({ rows, emptyText, onSelectPlayer, sub, tone }) {
  if (!rows.length) return <div className="sc-empty">{emptyText}</div>;
  return (
    <div className="scn-insight-tiles">
      {rows.map((player, index) => {
        const value = hasRealNumber(player.finishing) ? formatSigned(player.finishing, 1) : "—";
        return (
          <button
            key={`${player.player_id || player.id}-${index}`}
            type="button"
            className="scn-insight-tile"
            onClick={() => onSelectPlayer(player)}
          >
            <i className="scn-insight-tile__rank">{index + 1}</i>
            <PlayerHeadshot
              player={player}
              size="md"
              className="scn-insight-tile__shot"
              style={{ "--size": "52px" }}
              showFlag={false}
              preferPhoto
            />
            <b className={`scn-insight-tile__val is-${tone(player)}`}>{value}</b>
            <strong>{player.name}</strong>
            <em>{sub(player)}</em>
          </button>
        );
      })}
    </div>
  );
}

function HiddenValueList({ players, onSelectPlayer = () => {} }) {
  return (
    <InsightTiles
      rows={(players || []).slice(0, 5)}
      emptyText="No qualifying process-value players."
      onSelectPlayer={onSelectPlayer}
      sub={(player) => `${fmtMaybePct(player.xgf_pct)} x Goal Share · ${fmtZero(player.pts)} PTS`}
      tone={() => "warn"}
    />
  );
}

function RegressionList({ players, onSelectPlayer = () => {} }) {
  return (
    <InsightTiles
      rows={(players || []).slice(0, 5)}
      emptyText="No finishing sample is available."
      onSelectPlayer={onSelectPlayer}
      sub={(player) => `${fmtZero(player.g)} G · ${fmtMaybeOne(player.ixg)} iXG`}
      tone={(player) => (safe(player.finishing, 0) >= 0 ? "good" : "bad")}
    />
  );
}
