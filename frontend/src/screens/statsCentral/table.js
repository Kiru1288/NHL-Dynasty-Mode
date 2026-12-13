// Shared table architecture: column metadata, DataTable, pagination, sorting.
import { useCallback, useEffect, useState } from "react";
import { UNRANKED_METRICS, competitionRanks, rankLabel } from "../statsCore";
import { sortRows } from "./format";

export const PLAYER_PAGE_SIZE = {
  team: 22,
  league: 26,
};

export function useTablePageSize(scope, density) {
  const [pageSize, setPageSize] = useState(
    scope === "league" ? PLAYER_PAGE_SIZE.league : PLAYER_PAGE_SIZE.team
  );

  useEffect(() => {
    const compute = () => {
      const rowHeight = density === "comfortable" ? 48 : 40;
      const chrome = scope === "league" ? 300 : 260;
      const rows = Math.floor((window.innerHeight - chrome) / rowHeight);
      const floor = scope === "league" ? PLAYER_PAGE_SIZE.league : PLAYER_PAGE_SIZE.team;
      setPageSize(Math.max(floor, Math.min(42, rows)));
    };

    compute();
    window.addEventListener("resize", compute);
    return () => window.removeEventListener("resize", compute);
  }, [scope, density]);

  return pageSize;
}

function getVisibleRange(page, pageSize, total) {
  if (!total) return { start: 0, end: 0 };

  const safePage = Math.max(1, page);
  const start = (safePage - 1) * pageSize + 1;
  const end = Math.min(total, safePage * pageSize);

  return { start, end };
}

export function PagedDataTable({
  columns,
  rows,
  page,
  onPageChange,
  pageSize,
  empty,
  ...tableProps
}) {
  const totalRows = rows?.length || 0;
  const totalPages = Math.max(
    1,
    Math.ceil(totalRows / pageSize)
  );
  const safePage = Math.min(
    Math.max(1, page),
    totalPages
  );
  const startIndex =
    (safePage - 1) * pageSize;
  const pageRows = (rows || []).slice(
    startIndex,
    startIndex + pageSize
  );
  const range = getVisibleRange(
    safePage,
    pageSize,
    totalRows
  );

  useEffect(() => {
    if (page !== safePage) {
      onPageChange(safePage);
    }
  }, [page, safePage, onPageChange]);

  return (
    <div className="sc-paged-table">
      <DataTable
        columns={columns}
        rows={pageRows}
        empty={empty}
        {...tableProps}
      />

      <footer className="sc-table-pagination">
        <span>
          {totalRows
            ? `${range.start}–${range.end} of ${totalRows}`
            : "0 results"}
        </span>

        {totalPages > 1 ? (
          <nav aria-label="Table pagination">
            {totalPages > 2 ? (
              <button
                type="button"
                aria-label="First page"
                disabled={safePage <= 1}
                onClick={() => onPageChange(1)}
              >
                «
              </button>
            ) : null}
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => onPageChange(safePage - 1)}
            >
              Previous
            </button>

            <strong>
              {safePage} / {totalPages}
            </strong>

            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => onPageChange(safePage + 1)}
            >
              Next
            </button>
            {totalPages > 2 ? (
              <button
                type="button"
                aria-label="Last page"
                disabled={safePage >= totalPages}
                onClick={() => onPageChange(totalPages)}
              >
                »
              </button>
            ) : null}
          </nav>
        ) : null}
      </footer>
    </div>
  );
}

const COLUMN_FULL_NAMES = Object.freeze({
  RK: "Rank",
  Team: "Team",
  Player: "Player",
  Goalie: "Goalie",

  GP: "Games Played",
  GS: "Games Started",
  W: "Wins",
  L: "Losses",
  OTL: "Overtime Losses",
  PTS: "Points",
  "PTS%": "Points Percentage",
  DIFF: "Goal Differential",

  GF: "Goals For",
  "GF/GP": "Goals For Per Game",
  GA: "Goals Against",
  "GA/GP": "Goals Against Per Game",
  SF: "Shots For",
  "SF/GP": "Shots For Per Game",
  SA: "Shots Against",
  "SA/GP": "Shots Against Per Game",

  "SH%": "Shooting Percentage",
  "SV%": "Save Percentage",
  SV: "Saves",
  GAA: "Goals Against Average",
  SO: "Shutouts",
  GSAx: "Goals Saved Above Expected",
  "QS%": "Quality Start Percentage",

  "PP%": "Power Play Percentage",
  PPG: "Power Play Goals",
  PPO: "Power Play Opportunities",
  "PK%": "Penalty Kill Percentage",
  PPGA: "Power Play Goals Against",
  TSH: "Times Shorthanded",

  "CF%": "Corsi For Percentage",
  "FF%": "Fenwick For Percentage",
  "xGF%": "x Goal Share",
  "x Goal Share": "x Goal Share",
  xGF: "Expected Goals For",
  xGA: "Expected Goals Against",
  PDO: "Shooting Percentage Plus Save Percentage",

  OVR: "Overall Rating",
  G: "Goals",
  A: "Assists",
  "P/GP": "Points Per Game",
  "P/60": "Points Per 60 Minutes",
  "G/60": "Goals Per 60 Minutes",
  "A/60": "Assists Per 60 Minutes",
  SOG: "Shots on Goal",
  "GF%": "Goal Share",
  "Goal Share": "Goal Share",
  "G share": "Team Goal Share",
  "P share": "Team Point Share",
  "GF−xGF": "Goals Above Expected",
  "Goals above expected": "Goals Above Expected",
  "GA−xGA": "Goals Against Above Expected",
  "Goals against above expected": "Goals Against Above Expected",
  "Goals saved above expected": "Goals Saved Above Expected",
  PP: "Power Play Points",
  PK: "Penalty Kill Time on Ice",
  "FO%": "Faceoff Percentage",
  HIT: "Hits",
  BLK: "Blocked Shots",
  "TAK/GIV": "Takeaways and Giveaways",
  PIM: "Penalty Minutes",
  "TOI/GP": "Time on Ice Per Game",
  WAR: "Wins Above Replacement",
  iXG: "Individual Expected Goals",
  xA: "Expected Assists",
});

/* Plain-English definitions shown in the hover bar under stat ledgers.
   Looked up by column key first, then by header label, then built from tokens. */
const STAT_DESCRIPTIONS = Object.freeze({
  // record
  GP: "Games played.",
  GS: "Games started in net.",
  W: "Wins, in any fashion (regulation, OT or shootout).",
  L: "Regulation losses.",
  OTL: "Overtime or shootout losses — worth one standings point.",
  T: "Ties (legacy eras only).",
  PTS: "Standings points for teams (2 per win, 1 per OT loss); goals + assists for players.",
  Points: "Goals plus assists.",
  "PTS%": "Share of available standings points earned (points ÷ (GP × 2)).",
  "Points %": "Share of available standings points earned (points ÷ (GP × 2)).",
  DIFF: "Goal differential: goals for minus goals against.",
  "Goal Diff": "Goal differential: goals for minus goals against.",
  RW: "Regulation wins — the first standings tiebreaker.",
  RL: "Regulation losses.",
  OTW: "Wins that needed overtime or a shootout.",
  "OT GP": "Games that went past regulation.",
  // scoring
  G: "Goals scored.",
  A: "Assists — primary plus secondary.",
  Goals: "Goals scored.",
  Assists: "Assists — primary plus secondary.",
  "P/GP": "Points per game played.",
  "G/GP": "Goals per game played.",
  "A/GP": "Assists per game played.",
  RK: "League rank in this category. Tied values share a rank (T-n).",
  "+/-": "Even-strength and shorthanded goals for minus against while on the ice.",
  PPG: "Power-play goals.",
  PPA: "Power-play assists.",
  "PP PTS": "Power-play points (goals + assists).",
  PP: "Power-play points (goals + assists).",
  SHP: "Shorthanded points.",
  "G share": "Share of the team's goals this player scored.",
  "P share": "Share of the team's goals this player had a point on.",
  // shots
  SOG: "Shots on goal.",
  "SH%": "Shooting percentage: goals ÷ shots on goal.",
  SF: "Shots on goal for.",
  SA: "Shots on goal against.",
  "SF/GP": "Shots on goal per game.",
  "SA/GP": "Shots on goal allowed per game.",
  GF: "Goals for.",
  GA: "Goals against.",
  "GF/GP": "Goals scored per game.",
  "GA/GP": "Goals allowed per game.",
  MISS: "Shot attempts that missed the net.",
  "Miss%": "Share of unblocked attempts that missed the net.",
  "Blk%": "Share of shot attempts that were blocked before reaching the net.",
  BLK: "Shots blocked.",
  HIT: "Body checks delivered.",
  TAK: "Takeaways — pucks won off an opponent.",
  GIV: "Giveaways — pucks surrendered under no pressure.",
  "TAK/GIV": "Takeaways vs. giveaways.",
  PIM: "Penalty minutes.",
  "FO%": "Faceoff win percentage.",
  // ice time
  "TOI/GP": "Average ice time per game (minutes).",
  "PP TOI": "Total power-play ice time.",
  "PP TOI/GP": "Power-play ice time per game.",
  "PK TOI": "Total penalty-kill ice time.",
  "PK TOI/GP": "Penalty-kill ice time per game.",
  PK: "Penalty-kill ice time.",
  "Ice sec": "Total ice time in seconds.",
  // goalies
  "SV%": "Save percentage: saves ÷ shots against.",
  "Save %": "Save percentage: saves ÷ shots against.",
  SV: "Saves.",
  GAA: "Goals-against average: goals allowed per 60 minutes.",
  SO: "Shutouts.",
  GSAx: "Goals saved above expected: expected goals against minus actual goals allowed. Positive = stealing goals.",
  "QS%": "Quality-start rate: starts with SV% above league average (or ≥ .885 on low-shot nights).",
  // special teams
  "PP%": "Power-play conversion: PP goals ÷ PP opportunities.",
  PPO: "Power-play opportunities.",
  "PK%": "Penalty-kill success: share of opponent power plays killed.",
  PPGA: "Power-play goals allowed.",
  TSH: "Times shorthanded (opponent power plays).",
  // possession
  "CF%": "Corsi For %: share of all shot attempts (on goal, missed, blocked) taken by your side. 50% = even.",
  "FF%": "Fenwick For %: like CF% but ignoring blocked shots.",
  "GF%": "Goal Share: share of goals scored by your side while on the ice.",
  "Goal Share": "Goal Share: share of goals scored by your side while on the ice.",
  "Rel CF": "On-ice CF% minus the team's CF% without this player.",
  "Rel FF": "On-ice FF% minus the team's FF% without this player.",
  "Rel GF": "On-ice Goal Share minus the team's Goal Share without this player.",
  "Rel xGF": "On-ice x Goal Share minus the team's x Goal Share without this player.",
  PDO: "On-ice SH% + SV% (×100). Around 100 is normal; far above or below usually regresses (luck indicator).",
  // expected
  xGF: "Expected goals for — the sum of each shot's scoring probability (distance, angle, type, rebound, rush).",
  xGA: "Expected goals against.",
  "xGF%": "x Goal Share: share of expected goals created by your side. Best single measure of chance control.",
  "x Goal Share": "x Goal Share: share of expected goals created by your side. Best single measure of chance control.",
  xGD: "Expected goal differential (xGF − xGA).",
  "GF−xGF": "Goals above expected — finishing talent or luck.",
  "Goals above expected": "Goals above expected — finishing talent or luck.",
  "GA−xGA": "Goals against above expected — negative means goaltending is outperforming.",
  "Goals against above expected": "Goals against above expected — negative means goaltending is outperforming.",
  GSAx: "Goals saved above expected: expected goals against minus actual goals allowed. Positive = stealing goals.",
  "Goals saved above expected": "Goals saved above expected: expected goals against minus actual goals allowed. Positive = stealing goals.",
  iXG: "Individual expected goals from this player's own shots.",
  xA: "Expected assists: expected-goal value of shots this player set up.",
  "xSH%": "Expected shooting % given shot quality.",
  "xSV%": "Expected save % given shot quality faced.",
  "SH% Ax": "Shooting % above expected.",
  "SV% Ax": "Save % above expected.",
  "PDO Ax": "PDO above expected.",
  "SH% FF": "Goals ÷ unblocked shot attempts.",
  "SV% FF": "Saves ÷ unblocked shot attempts against.",
  "SH% CF": "Goals ÷ all shot attempts.",
  "Score xGF%": "x Goal Share adjusted for score state (trailing teams naturally push play).",
  "Score CF%": "CF% adjusted for score state.",
  "Score FF%": "FF% adjusted for score state.",
  "F+S xGF%": "x Goal Share adjusted for both flurries and score state.",
  "Flurry xGF": "xGF discounted for rapid-fire rebound flurries so one sequence isn't over-counted.",
  "Flurry xGA": "xGA discounted for rapid-fire rebound flurries.",
  "Flurry xGF%": "Flurry-adjusted x Goal Share.",
  xMiss: "Expected missed shots for the attempt mix taken.",
  "Miss Ax": "Missed shots above expected.",
  "xReb F": "Expected rebounds generated.",
  "xReb A": "Expected rebounds allowed.",
  "Reb xGF": "Expected goals from rebound shots.",
  "Reb GF": "Goals scored on rebounds.",
  "Reb GA": "Goals allowed on rebounds.",
  xFreeze: "Expected goalie freezes generated by your shots.",
  "xIn zone": "Expected shots that stay in the offensive zone after the save.",
  xClear: "Expected shots that lead to a defensive clear.",
  // player value
  WAR: "Wins above replacement — total value vs. a replacement-level call-up.",
  OVR: "Current overall rating.",
  Age: "Player age.",
  "Cap Hit": "Average annual value of the current contract.",
  // situations
  "Comeback W": "Wins after trailing at some point.",
  "Multi CB W": "Wins after trailing by 2+.",
  "CB%": "Share of games trailed that were won.",
  "Hold%": "Share of games leading after two periods that ended in a win.",
  "Blow%": "Share of games leading after two periods that were not won.",
  "Blown P2": "Leads after two periods that were lost.",
  "Blown 2+": "Multi-goal leads that were lost.",
  "Scored 1st": "Games where this team scored the opening goal.",
  "1G W": "One-goal wins.",
  "1G L": "One-goal losses.",
  "1G GP": "One-goal games.",
  "Blow W": "Wins by 4+ goals.",
  "Blow L": "Losses by 4+ goals.",
  "SO W": "Shutout wins.",
  "SO L": "Shutout losses.",
  "W outshot": "Wins while being outshot.",
  "L outshoot": "Losses despite outshooting the opponent.",
  "W low xG": "Wins despite losing the expected-goals battle.",
  "L high xG": "Losses despite winning the expected-goals battle.",
  "W w/ PPG": "Wins in games with at least one power-play goal.",
  "L w/ PPGA": "Losses in games where a power-play goal was allowed.",
  "EN GF": "Empty-net goals scored.",
  "EN GA": "Empty-net goals allowed.",
  "Per W": "Periods outscored the opponent.",
  "Per L": "Periods outscored by the opponent.",
  "Per T": "Periods tied.",
});

const STAT_TOKEN_WORDS = Object.freeze({
  HD: "high-danger", MD: "medium-danger", LD: "low-danger",
  P1: "after the 1st period", P2: "after the 2nd period", P3: "3rd period",
  H: "home", R: "road", W: "wins", L: "losses",
});

function describeStatColumn(column) {
  if (!column) return "";
  if (column.description) return column.description;
  const label = String(column.label || "");
  const key = String(column.key || "");
  if (STAT_DESCRIPTIONS[label]) return STAT_DESCRIPTIONS[label];
  if (STAT_DESCRIPTIONS[key]) return STAT_DESCRIPTIONS[key];
  const rate = label.match(/^(.*)\/60$/);
  if (rate) {
    const base = rate[1];
    const baseDesc = STAT_DESCRIPTIONS[base] || COLUMN_FULL_NAMES[base] || base;
    return `${String(baseDesc).replace(/\.$/, "")} — per 60 minutes of ice time.`;
  }
  const danger = label.match(/^(HD|MD|LD)\s+(.*)$/);
  if (danger) {
    const rest = STAT_DESCRIPTIONS[danger[2]] || COLUMN_FULL_NAMES[danger[2]] || danger[2];
    return `${String(rest).replace(/\.$/, "")} — ${STAT_TOKEN_WORDS[danger[1]]} chances only.`;
  }
  if (key) {
    const words = key
      .split("_")
      .map((t) => (t === "pct" ? "%" : t === "xg" ? "expected goals" : t === "gf" ? "goals for" : t === "ga" ? "goals against" : t))
      .join(" ");
    return words.charAt(0).toUpperCase() + words.slice(1) + ".";
  }
  return "";
}

function getColumnFullName(column) {
  return (
    column?.fullLabel ||
    COLUMN_FULL_NAMES[column?.label] ||
    column?.label ||
    ""
  );
}

function columnGroups(columns) {
  const groups = [];
  columns.forEach((column, index) => {
    const name = column?.group || "";
    const last = groups[groups.length - 1];
    if (last && last.name === name) {
      last.span += 1;
    } else {
      groups.push({
        name,
        span: 1,
        key: `${name || "col"}-${column?.key || index}`,
      });
    }
  });
  return groups;
}

export function DataTable({
  columns,
  rows,
  empty = "No rows found.",
  sortKey = "",
  sortDir = "desc",
  rowClassName,
  tableClassName = "",
  onRowClick = null,
  getRowId = null,
  selectedRowId = "",
  rowAriaLabel = null,
  density = "compact",
}) {
  const [hoverColumn, setHoverColumn] = useState(null);
  const showLegendBar = (columns?.length || 0) >= 6;
  const resolveRowId = (row, rowIndex) => {
    if (typeof getRowId === "function") {
      return String(getRowId(row, rowIndex));
    }

    return String(
      row?.player_id ||
        row?.team_id ||
        row?.id ||
        rowIndex
    );
  };

  return (
    <div
      className={`sc-table-wrap is-${density}`}
      role="region"
      aria-label="Statistics table"
    >
      <table className={`sc-table ${tableClassName}`}>
        <thead>
          {columns.some((column) => column?.group) ? (
            <tr className="sc-col-groups">
              {columnGroups(columns).map((group) => (
                <th key={group.key} colSpan={group.span} scope="colgroup">
                  {group.name}
                </th>
              ))}
            </tr>
          ) : null}
          <tr>
            {columns.map((column) => {
              const isSortable =
                typeof column.onClick === "function";
              const fullColumnName =
                getColumnFullName(column);
              const sortArrow = column.sortKey
                ? getSortArrow(
                    sortKey,
                    sortDir,
                    column.sortKey
                  )
                : "";

              return (
                <th
                  key={column.key || column.label}
                  title={fullColumnName}
                  aria-label={fullColumnName}
                  onMouseEnter={showLegendBar ? () => setHoverColumn(column) : undefined}
                  onMouseLeave={showLegendBar ? () => setHoverColumn(null) : undefined}
                  onFocus={showLegendBar ? () => setHoverColumn(column) : undefined}
                  onBlur={showLegendBar ? () => setHoverColumn(null) : undefined}
                  aria-sort={
                    isSortable
                      ? column.sortKey === sortKey
                        ? sortDir === "desc"
                          ? "descending"
                          : "ascending"
                        : "none"
                      : undefined
                  }
                  className={[
                    column.align === "right"
                      ? "is-right"
                      : "",
                    column.className || "",
                    isSortable ? "is-sortable" : "",
                    column.sortKey === sortKey
                      ? "is-sorted"
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={
                    column.onClick || undefined
                  }
                  role={
                    isSortable ? "button" : undefined
                  }
                  tabIndex={isSortable ? 0 : undefined}
                  onKeyDown={
                    isSortable
                      ? (event) => {
                          if (
                            event.key === "Enter" ||
                            event.key === " "
                          ) {
                            event.preventDefault();
                            column.onClick();
                          }
                        }
                      : undefined
                  }
                >
                  <span>
                    {column.label}
                    {sortArrow ? (
                      <em>{sortArrow}</em>
                    ) : null}
                  </span>
                </th>
              );
            })}
          </tr>
        </thead>

        <tbody>
          {rows?.length ? (
            rows.map((row, rowIndex) => {
              const rowId = resolveRowId(
                row,
                rowIndex
              );
              const isInteractive =
                typeof onRowClick === "function";
              const isSelected =
                selectedRowId !== "" &&
                String(selectedRowId) === rowId;
              const customClass =
                typeof rowClassName === "function"
                  ? rowClassName(row, rowIndex)
                  : "";

              return (
                <tr
                  key={rowId}
                  className={[
                    customClass,
                    isInteractive
                      ? "is-interactive-row"
                      : "",
                    isSelected
                      ? "is-selected-row"
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={
                    isInteractive
                      ? () =>
                          onRowClick(row, rowIndex)
                      : undefined
                  }
                  tabIndex={
                    isInteractive ? 0 : undefined
                  }
                  aria-selected={
                    isInteractive
                      ? isSelected
                      : undefined
                  }
                  aria-label={
                    typeof rowAriaLabel === "function"
                      ? rowAriaLabel(row, rowIndex)
                      : undefined
                  }
                  onKeyDown={
                    isInteractive
                      ? (event) => {
                          if (
                            event.key === "Enter" ||
                            event.key === " "
                          ) {
                            event.preventDefault();
                            onRowClick(
                              row,
                              rowIndex
                            );
                          }
                        }
                      : undefined
                  }
                >
                  {columns.map((column) => {
                    const value =
                      typeof column.render ===
                      "function"
                        ? column.render(
                            row,
                            rowIndex
                          )
                        : row[column.key];

                    return (
                      <td
                        key={
                          column.key ||
                          column.label
                        }
                        className={[
                          column.align === "right"
                            ? "is-right"
                            : "",
                          column.className || "",
                          column.sortKey && column.sortKey === sortKey
                            ? "is-sorted"
                            : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                      >
                        {value}
                      </td>
                    );
                  })}
                </tr>
              );
            })
          ) : (
            <tr>
              <td
                className="is-empty"
                colSpan={columns.length}
              >
                {empty}
              </td>
            </tr>
          )}
        </tbody>
      </table>
      {showLegendBar ? (
        <div className={`sc-legend-bar ${hoverColumn ? "is-active" : ""}`} aria-live="polite">
          {hoverColumn ? (
            <>
              <b>{hoverColumn.label}</b>
              <span className="sc-legend-bar__name">{getColumnFullName(hoverColumn)}</span>
              <span className="sc-legend-bar__desc">{describeStatColumn(hoverColumn)}</span>
            </>
          ) : (
            <span className="sc-legend-bar__hint">Hover a column header to see what it measures.</span>
          )}
        </div>
      ) : null}
    </div>
  );
}

function getSortArrow(sortKey, sortDir, key) {
  if (sortKey !== key) return "";
  return sortDir === "desc" ? " ↓" : " ↑";
}

/* =========================================================
   SHARED COLUMN + SORT API
   Every table builds columns with statColumn/rankColumn and sorts through
   useLocalSort, so missing values, rank ties and sort arrows behave the same.
========================================================= */

export const defaultRowId = (row) =>
  String(row?.player_id ?? row?.team_id ?? row?.id ?? row?.name ?? "");

/** Raw cell display: missing is "—", a real zero stays 0. */
export function cellValue(value) {
  return value === null || value === undefined || value === "" ? "—" : value;
}

/**
 * One column shape for every table.
 * `sort` is the table's controller from useLocalSort; leave it out for fixed columns.
 * Text columns (`left`) sort A→Z first; numbers sort high→low first.
 */
export function statColumn(label, key, {
  left = false,
  className,
  render,
  sort,
  sortKey = key,
  description,
  fullLabel,
  group,
} = {}) {
  return {
    label,
    key,
    sortKey: sort ? sortKey : undefined,
    align: left ? undefined : "right",
    className,
    description,
    fullLabel,
    group,
    render: render || ((row) => cellValue(row?.[key])),
    onClick: sort ? () => sort.toggle(sortKey, left ? "asc" : "desc") : undefined,
  };
}

/**
 * Competition ranks for the current sort, or null when the sort key is not a
 * ranked metric (names, teams, games played and other opportunity counts).
 */
export function rankMapFor(rows, sort, {
  idOf = defaultRowId,
  eligible = (row) => Number(row?.gp ?? 1) > 0,
  value,
} = {}) {
  const key = sort?.key;
  if (!key || key === "name" || key === "team" || UNRANKED_METRICS.has(key)) return null;
  return competitionRanks((rows || []).filter(eligible), value || ((row) => row?.[key]), {
    direction: sort.dir === "asc" ? "asc" : "desc",
    idFn: idOf,
  });
}

export function rankColumn(ranks, idOf = defaultRowId) {
  return {
    label: "RK",
    key: "rank",
    className: "is-rank-col",
    render: (row) => (
      <span className="sc-rank-cell">{ranks ? rankLabel(ranks.get(idOf(row)), ranks) : "—"}</span>
    ),
  };
}

export function useLocalSort(initialKey, initialDir = "desc") {
  const [sort, setSort] = useState({ key: initialKey, dir: initialDir });
  const sortRowsBy = useCallback((rows) => sortRows(rows, sort.key, sort.dir), [sort]);
  const toggle = useCallback((key, firstDir = "desc") => {
    setSort((cur) => ({ key, dir: cur.key === key ? (cur.dir === "desc" ? "asc" : "desc") : firstDir }));
  }, []);
  return { sort, setSort, sortRows: sortRowsBy, toggle };
}
