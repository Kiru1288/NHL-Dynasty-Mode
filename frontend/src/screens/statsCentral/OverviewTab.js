import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { getUniversalOverall } from "../../utils/playerOverall";
import { getTeamLogoSrc } from "../../utils/teamLogos";
import { UNRANKED_METRICS, categoryLeader as overviewLeader, competitionRanks, fmtToi } from "../statsCore";
import { OvrBadge, PlayerNameCell, SkaterStatCell, TeamLogoMark, teamDisplayLabel } from "./cells";
import { ScSearch, StatsChipGroup } from "./chrome";
import { firstPresent, fmtMaybeOne, fmtMaybeTwo, fmtSavePct, fmtZero, formatLeagueRank, formatSigned, formatSmallTOI, getAverageTOIMinutes, hasRealNumber, isDefenseRow, isForwardRow, isGoalieRow, perGame, safe, safeInt, sortRows, teamNameFromInfo } from "./format";
import { fmtOverviewShPct, getMetricTone, getOverviewPlayoffLine } from "./skaterMetrics";
import { DataTable, PagedDataTable, rankColumn } from "./table";

function useOverviewFillLayout(mainGridRef) {
  const [mainGridHeight, setMainGridHeight] = useState(null);

  useLayoutEffect(() => {
    const grid = mainGridRef.current;
    if (!grid) return undefined;

    const measure = () => {
      const shell = grid.closest(".statscentral-shell");
      const shellRect = shell?.getBoundingClientRect();
      const gridTop = grid.getBoundingClientRect().top;
      const anchorBottom = shellRect?.bottom ?? window.innerHeight;
      const shellPaddingBottom = shell
        ? parseFloat(window.getComputedStyle(shell).paddingBottom) || 0
        : 0;
      const next = Math.max(
        320,
        Math.floor(anchorBottom - gridTop - shellPaddingBottom - 4)
      );

      setMainGridHeight((current) => (current === next ? current : next));
    };

    measure();
    const raf1 = requestAnimationFrame(() => {
      measure();
      requestAnimationFrame(measure);
    });

    const ro =
      typeof ResizeObserver !== "undefined" ? new ResizeObserver(measure) : null;
    ro?.observe(grid);
    const shell = grid.closest(".statscentral-shell");
    if (shell) ro?.observe(shell);
    const chrome = grid
      .closest(".sc-player-overview")
      ?.querySelector(".sc-player-overview__chrome");
    if (chrome) ro?.observe(chrome);

    window.addEventListener("resize", measure);
    window.visualViewport?.addEventListener("resize", measure);

    return () => {
      cancelAnimationFrame(raf1);
      ro?.disconnect();
      window.removeEventListener("resize", measure);
      window.visualViewport?.removeEventListener("resize", measure);
    };
  }, [mainGridRef]);

  return mainGridHeight;
}

export function PlayerOverviewTab({
  data,
  scope,
  players,
  goalies,
  onSelectPlayer,
}) {
  const teams = data?.teams || [];
  const franchiseState = data?.franchiseState || null;
  const team = data?.team || {};
  const teamInfo = data?.teamInfo || {};
  const totalTeams =
    team.total_league_teams || teams.length || 32;

  const [posFilter, setPosFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [sortKey, setSortKey] = useState("pts");
  const [sortDir, setSortDir] = useState("desc");
  const [sortPreset, setSortPreset] = useState("points");
  const overviewRef = useRef(null);
  const mainGridRef = useRef(null);
  const mainGridHeight = useOverviewFillLayout(mainGridRef);

  // The parent already scopes these lists (club vs league). Preferring userSkaters
  // here showed Ottawa's roster under the League toggle.
  const skaters = useMemo(
    () => (Array.isArray(players) ? players : []).filter((row) => !isGoalieRow(row)),
    [players]
  );

  const goaliePool = useMemo(
    () => (Array.isArray(goalies) ? goalies : []),
    [goalies]
  );

  const filteredSkaters = useMemo(() => {
    const q = search.trim().toLowerCase();
    return skaters.filter((row) => {
      if (posFilter === "f" && !isForwardRow(row)) return false;
      if (posFilter === "d" && !isDefenseRow(row)) return false;
      if (q && ![row.name, row.team_name, row.team_abbrev, row.position].some((v) => String(v || "").toLowerCase().includes(q))) {
        return false;
      }
      return true;
    });
  }, [skaters, posFilter, search]);

  useEffect(() => {
    setPage(1);
  }, [scope, posFilter, search, sortKey, sortDir]);

  const sortedSkaters = useMemo(() => {
    if (sortKey === "toi_avg") {
      const dir = sortDir === "asc" ? 1 : -1;
      return [...filteredSkaters].sort(
        (a, b) =>
          (getAverageTOIMinutes(a) - getAverageTOIMinutes(b)) * dir
      );
    }
    if (sortKey === "overall") {
      const dir = sortDir === "asc" ? 1 : -1;
      return [...filteredSkaters].sort(
        (a, b) =>
          (getUniversalOverall(a) - getUniversalOverall(b)) * dir
      );
    }
    return sortRows(filteredSkaters, sortKey, sortDir);
  }, [filteredSkaters, sortKey, sortDir]);

  const changeSort = useCallback((key, forcedDir) => {
    setSortPreset("");
    setSortKey((prevKey) => {
      if (forcedDir) {
        setSortDir(forcedDir);
        return key;
      }
      if (prevKey === key) {
        setSortDir((prevDir) => (prevDir === "desc" ? "asc" : "desc"));
        return key;
      }
      setSortDir("desc");
      return key;
    });
  }, []);

  const applySortPreset = useCallback((preset) => {
    setSortPreset(preset);
    if (preset === "points") {
      setSortKey("pts");
      setSortDir("desc");
    } else if (preset === "goals") {
      setSortKey("g");
      setSortDir("desc");
    } else if (preset === "rate") {
      setSortKey("points_per_game");
      setSortDir("desc");
    }
  }, []);

  const goalieUsesGsax = goaliePool.some((g) => safe(g.gp, 0) > 0 && hasRealNumber(g.gsax));
  const leaderItems = [
    { id: "pts", label: "Points", unit: "PTS", lead: overviewLeader(skaters, (p) => safe(p.pts, 0)), fmt: fmtZero },
    { id: "g", label: "Goals", unit: "G", lead: overviewLeader(skaters, (p) => safe(p.g, 0)), fmt: fmtZero },
    { id: "a", label: "Assists", unit: "A", lead: overviewLeader(skaters, (p) => safe(p.a, 0)), fmt: fmtZero },
    {
      id: "ppg", label: "Points per game", unit: "P/GP", note: "min 5 GP",
      lead: overviewLeader(skaters, (p) => Number(perGame(p.pts, p.gp).toFixed(2)), { minGp: 5 }),
      fmt: (v) => fmtMaybeTwo(v),
    },
    {
      id: "toi", label: "Ice time", unit: "TOI/GP",
      lead: overviewLeader(skaters, (p) => Math.round(getAverageTOIMinutes(p) * 60) / 60),
      fmt: (v) => fmtToi(v),
    },
    goalieUsesGsax
      ? { id: "gsax", label: "Goalie", unit: "GSAx", lead: overviewLeader(goaliePool, (g) => (hasRealNumber(g.gsax) ? Number(Number(g.gsax).toFixed(1)) : null), { allowNonPositive: true }), fmt: (v) => fmtMaybeOne(v) }
      : { id: "sv", label: "Goalie", unit: "SV%", note: "min 5 GP", lead: overviewLeader(goaliePool, (g) => (hasRealNumber(g.sv_pct) ? Number(Number(g.sv_pct).toFixed(3)) : null), { minGp: 5 }), fmt: (v) => fmtSavePct(v) },
  ];

  const headerTeam = {
    ...team,
    ...teamInfo,
    name: teamNameFromInfo(teamInfo, team.name || "Franchise"),
    team_logo_src:
      team.team_logo_src ||
      teamInfo.team_logo_src ||
      getTeamLogoSrc(team) ||
      getTeamLogoSrc(teamInfo),
  };

  const tableRankMap = useMemo(() => {
    if (sortKey === "name" || UNRANKED_METRICS.has(sortKey)) return null;
    if (!filteredSkaters.some((row) => safe(row.gp, 0) > 0)) return null;
    const valueFn =
      sortKey === "toi_avg"
        ? (row) => (safe(row.gp, 0) > 0 ? getAverageTOIMinutes(row) : null)
        : sortKey === "overall"
          ? (row) => getUniversalOverall(row)
          : (row) => row?.[sortKey];
    return competitionRanks(filteredSkaters, valueFn, {
      direction: sortDir === "asc" ? "asc" : "desc",
      idFn: (row) => String(row.player_id || row.id),
    });
  }, [filteredSkaters, sortKey, sortDir]);

  const columns = [
    rankColumn(tableRankMap, (row) => String(row.player_id || row.id)),
    {
      label: "Player",
      sortKey: "name",
      className: "is-player-col",
      render: (row) => (
        <PlayerNameCell
          player={row}
          teams={teams}
          franchiseState={franchiseState}
          showOvr={false}
        />
      ),
      onClick: () => changeSort("name", "asc"),
    },
    {
      label: "GP",
      sortKey: "gp",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.gp)} />,
      onClick: () => changeSort("gp"),
    },
    {
      label: "G",
      sortKey: "g",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.g)}
          tone={getMetricTone("g", perGame(row.g, row.gp), row)}
        />
      ),
      onClick: () => changeSort("g"),
    },
    {
      label: "A",
      sortKey: "a",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.a)} />,
      onClick: () => changeSort("a"),
    },
    {
      label: "PTS",
      sortKey: "pts",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.pts)}
          tone={getMetricTone("pts", perGame(row.pts, row.gp), row)}
        />
      ),
      onClick: () => changeSort("pts"),
    },
    {
      label: "+/-",
      sortKey: "plus_minus",
      align: "right",
      render: (row) => {
        const pm = firstPresent(row.plus_minus, row.pm, row.plusMinus);
        const n =
          pm !== undefined && pm !== null && pm !== ""
            ? safeInt(pm, 0)
            : null;
        return (
          <SkaterStatCell
            value={n != null ? formatSigned(n, 0) : "—"}
          />
        );
      },
      onClick: () => changeSort("plus_minus"),
    },
    {
      label: "P/GP",
      sortKey: "points_per_game",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeTwo(
            safe(row.gp, 0) > 0
              ? perGame(row.pts, row.gp)
              : row.points_per_game
          )}
        />
      ),
      onClick: () => changeSort("points_per_game"),
    },
    {
      label: "SOG",
      sortKey: "sog",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtZero(row.sog)} />,
      onClick: () => changeSort("sog"),
    },
    {
      label: "SH%",
      sortKey: "shooting_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            fmtOverviewShPct(firstPresent(row.shooting_pct, row.sh_pct)) || "—"
          }
        />
      ),
      onClick: () => changeSort("shooting_pct"),
    },
    {
      label: "TOI/GP",
      sortKey: "toi_avg",
      align: "right",
      render: (row) => <SkaterStatCell value={formatSmallTOI(row)} />,
      onClick: () => changeSort("toi_avg"),
    },
    {
      label: "OVR",
      sortKey: "overall",
      align: "right",
      render: (row) => <OvrBadge value={getUniversalOverall(row)} label={false} />,
      onClick: () => changeSort("overall"),
    },
  ];

  return (
    <div className="sc-player-overview" ref={overviewRef}>
      <div className="sc-player-overview__chrome">
        <OverviewTeamSnapshotHeader
          team={headerTeam}
          totalTeams={totalTeams}
          skaterCount={skaters.length}
          goalieCount={goaliePool.length}
          scope={scope}
        />

        <OverviewLeaderStrip
          items={leaderItems}
          scope={scope}
          onSelectPlayer={onSelectPlayer}
        />
      </div>

      <section
        ref={mainGridRef}
        className="sc-overview-board-shell"
        style={
          mainGridHeight
            ? {
                height: mainGridHeight,
                minHeight: mainGridHeight,
                maxHeight: mainGridHeight,
                flex: "0 0 auto",
              }
            : undefined
        }
      >
        <OverviewScoringLeadersPanel
          rows={sortedSkaters}
          columns={columns}
          sortKey={sortKey}
          sortDir={sortDir}
          posFilter={posFilter}
          sortPreset={sortPreset}
          search={search}
          onSearch={setSearch}
          page={page}
          onPageChange={setPage}
          onPosFilter={setPosFilter}
          onSortPreset={applySortPreset}
          onSelectPlayer={onSelectPlayer}
          scope={scope}
        />
      </section>
    </div>
  );
}

function OverviewTeamSnapshotHeader({
  team = {},
  totalTeams = 32,
  skaterCount = 0,
  goalieCount = 0,
  scope = "team",
}) {
  const recordText =
    team.wins != null || team.losses != null
      ? `${safe(team.wins, 0)}-${safe(team.losses, 0)}-${safe(team.otl, 0)}`
      : "";
  const played = safe(team.gp, 0) > 0;
  const playoffLine = played ? getOverviewPlayoffLine(team) : "";
  const chips = played
    ? [
        { label: "GP", value: fmtZero(team.gp) },
        recordText ? { label: "Record", value: recordText } : null,
        team.points != null ? { label: "PTS", value: fmtZero(team.points) } : null,
        team.league_rank > 0
          ? { label: "League", value: formatLeagueRank(team.league_rank, totalTeams) }
          : null,
        team.division_rank > 0 ? { label: "Division", value: String(team.division_rank) } : null,
        team.conference_rank > 0 ? { label: "Conference", value: String(team.conference_rank) } : null,
        hasRealNumber(team.goal_diff) ? { label: "Diff", value: formatSigned(team.goal_diff) } : null,
        playoffLine ? { label: "Playoffs", value: playoffLine } : null,
      ].filter(Boolean)
    : [{ label: "Record", value: "0-0-0" }];

  return (
    <header className="scn-snap">
      <div className="scn-snap__id">
        <span className="scn-snap__logo">
          <TeamLogoMark team={team} size="large" />
        </span>
        <div>
          <small>{scope === "league" ? "Your club · table shows all NHL" : "Your club"}</small>
          <strong>{teamDisplayLabel(team)}</strong>
          <em>
            {skaterCount} skaters · {goalieCount} goalies{scope === "league" ? " league-wide" : ""}
            {team.division ? ` · ${team.division}` : ""}
          </em>
        </div>
      </div>
      {chips.length ? (
        <div className="scn-snap__tiles">
          {chips.slice(0, 6).map((chip) => (
            <div key={`${chip.label}-${chip.value}`} className={chip.label === "Diff" ? (String(chip.value).startsWith("-") ? "is-bad" : "is-good") : ""}>
              <span>{chip.label}</span>
              <strong>{chip.value}</strong>
            </div>
          ))}
        </div>
      ) : null}
    </header>
  );
}

function OverviewLeaderStrip({ items, scope, onSelectPlayer }) {
  const anyLeader = items.some((item) => item.lead);
  return (
    <section className="sc-leader-strip" aria-label={scope === "league" ? "League leaders" : "Club leaders"}>
      <span className="sc-leader-strip__title">{scope === "league" ? "League leaders" : "Club leaders"}</span>
      {anyLeader ? (
        items.map((item) => {
          const lead = item.lead;
          const tiedNames = lead ? lead.players.map((p) => p.name).join(", ") : "";
          const label = !lead
            ? "—"
            : lead.players.length === 1
              ? lead.players[0].name
              : `${lead.players.length} tied`;
          return (
            <button
              key={item.id}
              type="button"
              className="sc-leader-strip__item"
              disabled={!lead}
              title={lead ? `${item.label}${item.note ? ` (${item.note})` : ""}: ${tiedNames}` : `${item.label}: no qualified player yet`}
              onClick={() => lead && onSelectPlayer(lead.players[0])}
            >
              <small>{item.label}</small>
              <strong>{label}</strong>
              <b>{lead ? item.fmt(lead.value) : "—"}<i>{item.unit}</i></b>
            </button>
          );
        })
      ) : (
        <span className="sc-state-note">No games played yet. Leaders appear after opening night.</span>
      )}
    </section>
  );
}

function OverviewScoringLeadersPanel({
  rows,
  columns,
  sortKey,
  sortDir,
  posFilter,
  sortPreset,
  search,
  onSearch,
  page,
  onPageChange,
  onPosFilter,
  onSortPreset,
  onSelectPlayer,
  scope = "team",
}) {
  const usePagination = rows.length > 30;
  return (
    <section className="sc-overview-module sc-overview-scoring-leaders">
      <header className="sc-player-table-header">
        <div>
          <span>{scope === "league" ? "All NHL skaters" : "Club skaters"}</span>
          <strong>
            {scope === "league" ? "League scoring" : "Roster scoring"}
          </strong>
          <em>{rows.length} players · sorted by {String(sortKey).toUpperCase()}</em>
        </div>
        <div className="sc-overview-board-controls">
          <ScSearch value={search} onChange={onSearch} placeholder="Filter players…" />
          <StatsChipGroup
            label="Position filter"
            value={posFilter}
            onChange={onPosFilter}
            options={[
              ["all", "All"],
              ["f", "Forwards"],
              ["d", "Defence"],
            ]}
          />
          <StatsChipGroup
            label="Sort presets"
            value={sortPreset}
            onChange={onSortPreset}
            options={[
              ["points", "Points"],
              ["goals", "Goals"],
              ["rate", "Rate"],
            ]}
          />
        </div>
      </header>

      <div className="sc-overview-table-fill">
        {usePagination ? (
          <PagedDataTable
            columns={columns}
            rows={rows}
            page={page}
            onPageChange={onPageChange}
            pageSize={30}
            sortKey={sortKey}
            sortDir={sortDir}
            density="compact"
            tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table"
            getRowId={(row) => row.player_id || row.id}
            onRowClick={onSelectPlayer}
            empty="No skater scoring rows match the current filters."
          />
        ) : (
          <DataTable
            columns={columns}
            rows={rows}
            sortKey={sortKey}
            sortDir={sortDir}
            density="compact"
            tableClassName="sc-skaters-table-v2 sc-skaters-table-v3 sc-overview-scoring-table"
            getRowId={(row) => row.player_id || row.id}
            onRowClick={onSelectPlayer}
            empty="No skater scoring rows match the current filters."
          />
        )}
      </div>
    </section>
  );
}
