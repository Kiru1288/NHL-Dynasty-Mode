import { useCallback, useEffect, useMemo, useState } from "react";
import { useFranchiseState } from "../../game/GameUIContext";
import { AnyPlayerDossier } from "../RosterScreen";
import { AdvancedTab } from "./AdvancedTab";
import { DrawerMetric, PlayerAvatar } from "./cells";
import { ScPageBar, ScSearch, ScSegmented, ScSelect } from "./chrome";
import { CompareTab } from "./CompareTab";
import { PLAYER_SUBMENUS, readSessionChoice, writeSessionChoice } from "./config";
import { getPlayerPercentile, getPlayerTeamLabel, playerMatchesScopeFilter } from "./data";
import { firstPresent, fmtMaybeOne, fmtMaybePct, fmtMaybeTwo, fmtSavePct, fmtTwo, fmtZero, formatSmallTOI, normalizePosition, safe, safeString, sortRows } from "./format";
import { GoaliesTab } from "./GoaliesTab";
import { PlayerOverviewTab } from "./OverviewTab";
import { PlayersTab } from "./PlayersTab";
import { SpecialTeamsTab } from "./SpecialTeamsTab";
import { useTablePageSize } from "./table";
import { normalizeTeamIdentity } from "./teamModel";
import { TrendsTab } from "./TrendsTab";

const PLAYER_VIEW_KEY = "statsCentralPlayerView";

export function PlayerStatsPage({
  data,
  scope,
  onScopeChange,
  loadState,
}) {
  const [submenu, setSubmenu] = useState(() =>
    readSessionChoice(PLAYER_VIEW_KEY, PLAYER_SUBMENUS.map((item) => item.id), "overview")
  );
  const [search, setSearch] = useState("");
  const [position, setPosition] = useState("all");
  const [teamFilter, setTeamFilter] = useState("all");
  const [minGp, setMinGp] = useState(scope === "league" ? 1 : 0);
  const [seasonScope, setSeasonScope] = useState("all");
  const [sortKey, setSortKey] = useState(() => (submenu === "goalies" ? "sv_pct" : "pts"));
  const [sortDir, setSortDir] = useState("desc");
  const [density, setDensity] = useState("compact");
  const [page, setPage] = useState(1);
  const [selectedPlayerId, setSelectedPlayerId] = useState("");
  const [dossierPlayer, setDossierPlayer] = useState(null);
  const [pinnedIds, setPinnedIds] = useState([]);
  const [compareLeftId, setCompareLeftId] = useState("");
  const [compareRightId, setCompareRightId] = useState("");
  const tablePageSize = useTablePageSize(scope, density);

  useEffect(() => {
    setPage(1);
  }, [tablePageSize, submenu]);

  const activeSkaters = useMemo(
    () => (scope === "league" ? data.skaters || [] : data.userSkaters || []),
    [scope, data.skaters, data.userSkaters]
  );

  const activeGoalies = useMemo(
    () => (scope === "league" ? data.goalies || [] : data.userGoalies || []),
    [scope, data.goalies, data.userGoalies]
  );

  const allActivePlayers = useMemo(
    () => [...activeSkaters, ...activeGoalies],
    [activeSkaters, activeGoalies]
  );

  const availableTeams = useMemo(() => {
    const map = new Map();

    allActivePlayers.forEach((player) => {
      const rawValue = firstPresent(
        player?.team_id,
        player?.team,
        player?.team_abbrev,
        player?.team_abbr,
        player?.team_name
      );
      const value = normalizeTeamIdentity(rawValue);

      if (!value || map.has(value)) return;

      map.set(value, {
        value,
        label: getPlayerTeamLabel(player),
      });
    });

    return [...map.values()].sort((a, b) =>
      a.label.localeCompare(b.label)
    );
  }, [allActivePlayers]);

  const availableSeasonScopes = useMemo(() => {
    const scopes = new Set();

    allActivePlayers.forEach((player) => {
      const value = safeString(
        firstPresent(
          player?.stat_scope,
          player?.season_scope,
          player?.scope
        ),
        ""
      )
        .trim()
        .toLowerCase();

      if (value) scopes.add(value);
    });

    return [...scopes];
  }, [allActivePlayers]);

  const filterState = useMemo(
    () => ({
      search,
      position,
      team: teamFilter,
      minGp,
      seasonScope,
    }),
    [search, position, teamFilter, minGp, seasonScope]
  );

  const filteredSkaters = useMemo(
    () =>
      activeSkaters.filter((player) =>
        playerMatchesScopeFilter(player, filterState)
      ),
    [activeSkaters, filterState]
  );

  const filteredGoalies = useMemo(
    () =>
      activeGoalies.filter((player) =>
        playerMatchesScopeFilter(player, {
          ...filterState,
          position: "all",
        })
      ),
    [activeGoalies, filterState]
  );

  const sortedSkaters = useMemo(
    () => sortRows(filteredSkaters, sortKey, sortDir),
    [filteredSkaters, sortKey, sortDir]
  );

  const sortedGoalies = useMemo(() => {
    const goalieSortKey = [
      "pts",
      "g",
      "a",
      "points_per_game",
      "points_per_60",
    ].includes(sortKey)
      ? "sv_pct"
      : sortKey;

    const goalieSortDir =
      ["gaa", "losses", "ga"].includes(goalieSortKey)
        ? sortDir
        : sortDir;

    return sortRows(filteredGoalies, goalieSortKey, goalieSortDir);
  }, [filteredGoalies, sortKey, sortDir]);

  const selectedPlayer =
    allActivePlayers.find(
      (player) =>
        String(player.player_id || player.id) ===
        String(selectedPlayerId)
    ) || null;

  const changeSort = useCallback(
    (key, preferredDirection = "desc") => {
      if (sortKey === key) {
        setSortDir((current) =>
          current === "desc" ? "asc" : "desc"
        );
        return;
      }

      setSortKey(key);
      setSortDir(preferredDirection);
    },
    [sortKey]
  );

  const resetFilters = useCallback(() => {
    setSearch("");
    setPosition("all");
    setTeamFilter("all");
    setMinGp(scope === "league" ? 1 : 0);
    setSeasonScope("all");
    setPage(1);
  }, [scope]);

  const togglePin = useCallback((player) => {
    const id = String(player?.player_id || player?.id || "");

    if (!id) return;

    setPinnedIds((current) => {
      if (current.includes(id)) {
        return current.filter((value) => value !== id);
      }

      return [...current, id].slice(-3);
    });
  }, []);

  const sendToCompare = useCallback((player) => {
    const id = String(player?.player_id || player?.id || "");

    if (!id) return;

    setCompareLeftId((currentLeft) => {
      if (!currentLeft || currentLeft === id) {
        return id;
      }

      setCompareRightId(id);
      return currentLeft;
    });

    setSubmenu("compare");
    setPage(1);
  }, []);

  useEffect(() => {
    writeSessionChoice(PLAYER_VIEW_KEY, submenu);
  }, [submenu]);

  useEffect(() => {
    setPage(1);
  }, [
    submenu,
    scope,
    search,
    position,
    teamFilter,
    minGp,
    seasonScope,
  ]);

  useEffect(() => {
    setMinGp(scope === "league" ? 1 : 0);
    setTeamFilter("all");
    setPosition("all");
    setSelectedPlayerId("");
  }, [scope]);

  // Early season: don't leave Min GP stuck above every player's GP (empty League table).
  useEffect(() => {
    if (scope !== "league" || !activeSkaters.length) return;
    const maxGp = activeSkaters.reduce(
      (max, player) => Math.max(max, safe(player?.gp, 0)),
      0
    );
    if (maxGp > 0 && minGp > maxGp) {
      setMinGp(Math.min(1, maxGp));
    }
  }, [scope, activeSkaters, minGp]);

  if (loadState === "loading" && !allActivePlayers.length) {
    return (
      <div className="sc-player-state-message">
        <strong>Loading player statistics</strong>
        <span>Preparing the game-ledger player database.</span>
      </div>
    );
  }

  if (loadState === "error" && !allActivePlayers.length) {
    return (
      <div className="sc-player-state-message is-error">
        <strong>Player statistics unavailable</strong>
        <span>The current franchise analytics payload could not be loaded.</span>
      </div>
    );
  }

  const showFilters = [
    "skaters",
    "goalies",
    "analytics",
    "special_teams",
  ].includes(submenu);

  return (
    <div
      className={[
        "sc-player-workspace scn-page",
        showFilters ? "has-filter-bar" : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <PlayerStatsWorkspaceHeader
        submenu={submenu}
        onSubmenuChange={(id) => {
          setSubmenu(id);
          setSortKey(id === "goalies" ? "sv_pct" : "pts");
          setSortDir("desc");
          setPage(1);
        }}
        scope={scope}
        onScopeChange={onScopeChange}
        search={search}
        onSearchChange={setSearch}
        skaterCount={filteredSkaters.length}
        goalieCount={filteredGoalies.length}
        pinnedCount={pinnedIds.length}
        onReset={showFilters ? resetFilters : undefined}
      >
      {showFilters ? (
        <PlayerFilterBar
          hidePositions={submenu === "goalies"}
          scope={scope}
          position={position}
          onPositionChange={setPosition}
          teamFilter={teamFilter}
          onTeamFilterChange={setTeamFilter}
          availableTeams={availableTeams}
          minGp={minGp}
          onMinGpChange={setMinGp}
          seasonScope={seasonScope}
          onSeasonScopeChange={setSeasonScope}
          availableSeasonScopes={availableSeasonScopes}
          density={density}
          onDensityChange={setDensity}
        />
      ) : null}
      </PlayerStatsWorkspaceHeader>

      <div className="sc-player-panel" data-sc-fill-panel>
        {submenu === "overview" ? (
          <PlayerOverviewTab
            data={data}
            scope={scope}
            players={activeSkaters}
            goalies={activeGoalies}
            pinnedIds={pinnedIds}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "skaters" ? (
          <PlayersTab
            players={sortedSkaters}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            pinnedIds={pinnedIds}
            onTogglePin={togglePin}
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "goalies" ? (
          <GoaliesTab
            goalies={sortedGoalies}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            pinnedIds={pinnedIds}
            onTogglePin={togglePin}
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "analytics" ? (
          <AdvancedTab
            players={sortedSkaters}
            scope={scope}
            sortKey={sortKey}
            sortDir={sortDir}
            changeSort={changeSort}
            density={density}
            page={page}
            pageSize={tablePageSize}
            onPageChange={setPage}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "special_teams" ? (
          <SpecialTeamsTab
            players={filteredSkaters}
            scope={scope}
            density={density}
            selectedPlayerId={selectedPlayerId}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
            onComparePlayer={sendToCompare}
          />
        ) : null}

        {submenu === "trends" ? (
          <TrendsTab
            data={data}
            players={activeSkaters}
            goalies={activeGoalies}
            games={data.recentGames}
            scope={scope}
            onSelectPlayer={(player) =>
              setSelectedPlayerId(
                String(player.player_id || player.id)
              )
            }
          />
        ) : null}

        {submenu === "compare" ? (
          <CompareTab
            players={activeSkaters}
            goalies={activeGoalies}
            leftId={compareLeftId}
            rightId={compareRightId}
            onLeftIdChange={setCompareLeftId}
            onRightIdChange={setCompareRightId}
            pinnedIds={pinnedIds}
          />
        ) : null}
      </div>

      {selectedPlayer ? (
        <PlayerDetailDrawer
          player={selectedPlayer}
          comparisonPool={allActivePlayers}
          scope={scope}
          isPinned={pinnedIds.includes(
            String(selectedPlayer.player_id || selectedPlayer.id)
          )}
          onClose={() => setSelectedPlayerId("")}
          onTogglePin={() => togglePin(selectedPlayer)}
          onCompare={() => sendToCompare(selectedPlayer)}
          onOpenDossier={() => setDossierPlayer(selectedPlayer)}
        />
      ) : null}
      {dossierPlayer ? (
        <StatsDossierHost
          player={dossierPlayer}
          onClose={() => setDossierPlayer(null)}
        />
      ) : null}
    </div>
  );
}

// NHL rows used to stop at the quick card; only the prospect ledger could open
// the full dossier. Same AnyPlayerDossier the ledger uses.
export function StatsDossierHost({ player, onClose }) {
  const franchiseState = useFranchiseState();
  const id = String(player?.player_id || player?.id || "");
  if (!id) return null;
  return <AnyPlayerDossier playerId={id} seed={null} franchiseState={franchiseState} onClose={onClose} />;
}

function PlayerStatsWorkspaceHeader({
  submenu,
  onSubmenuChange,
  scope,
  onScopeChange,
  search,
  onSearchChange,
  skaterCount,
  goalieCount,
  pinnedCount,
  onReset,
  children,
}) {
  const active = PLAYER_SUBMENUS.find((item) => item.id === submenu);
  return (
    <ScPageBar
      eyebrow={`NHL · Player Stats · ${scope === "team" ? "My Team" : "League"}`}
      title={active?.label || "Player Stats"}
      meta={`${skaterCount} skaters · ${goalieCount} goalies${pinnedCount ? ` · ${pinnedCount} pinned` : ""}`}
      tabs={PLAYER_SUBMENUS}
      activeTab={submenu}
      onTabChange={(id) => onSubmenuChange(id)}
      tabsLabel="Player statistics views"
      filters={
        <>
          <ScSegmented
            label="Show"
            value={scope}
            onChange={onScopeChange}
            options={[["league", "League"], ["team", "My Team"]]}
          />
          {children}
          <ScSearch value={search} onChange={onSearchChange} placeholder="Search players" />
        </>
      }
      onReset={onReset}
    />
  );
}

function PlayerFilterBar({
  hidePositions = false,
  scope,
  position,
  onPositionChange,
  teamFilter,
  onTeamFilterChange,
  availableTeams,
  minGp,
  onMinGpChange,
  seasonScope,
  onSeasonScopeChange,
  availableSeasonScopes,
  density,
  onDensityChange,
}) {
  return (
    <>
      {hidePositions ? null : (
        <ScSegmented
          label="Position"
          value={position}
          onChange={onPositionChange}
          options={[["all", "All"], ["F", "F"], ["C", "C"], ["LW", "LW"], ["RW", "RW"], ["D", "D"]]}
        />
      )}

      {scope === "league" ? (
        <ScSelect label="Team" value={teamFilter} onChange={onTeamFilterChange}>
          <option value="all">All teams</option>
          {availableTeams.map((team) => (
            <option key={team.value} value={team.value}>
              {team.label}
            </option>
          ))}
        </ScSelect>
      ) : null}

      <label className="scn-field scn-field--num">
        <span className="scn-label">Min GP</span>
        <input
          type="number"
          min="0"
          max="82"
          value={minGp}
          onChange={(event) => onMinGpChange(Math.max(0, Number(event.target.value) || 0))}
        />
      </label>

      {availableSeasonScopes.length ? (
        <ScSelect label="Games" value={seasonScope} onChange={onSeasonScopeChange}>
          <option value="all">All games</option>
          {availableSeasonScopes.map((item) => (
            <option key={item} value={item}>
              {item.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase())}
            </option>
          ))}
        </ScSelect>
      ) : null}

      <ScSegmented
        label="Rows"
        value={density}
        onChange={onDensityChange}
        options={[["compact", "Compact"], ["comfortable", "Detailed"]]}
      />
    </>
  );
}

function PlayerDetailDrawer({
  player,
  comparisonPool,
  scope,
  isPinned,
  onClose,
  onTogglePin,
  onCompare,
  onOpenDossier,
}) {
  const isGoalie =
    normalizePosition(player.position) === "G";

  const percentileRows = isGoalie
    ? [
        ["SV%", "sv_pct", "desc"],
        ["GAA", "gaa", "asc"],
        ["GSAx", "gsax", "desc"],
        ["WAR", "war", "desc"],
      ]
    : [
        ["PTS", "pts", "desc"],
        ["P/GP", "points_per_game", "desc"],
        ["x Goal Share", "xgf_pct", "desc"],
        ["WAR", "war", "desc"],
      ];

  return (
    <aside
      className="sc-player-drawer"
      aria-label={`${player.name} details`}
    >
      <button
        type="button"
        className="sc-player-drawer-close"
        onClick={onClose}
        aria-label="Close player details"
      >
        ×
      </button>

      <div className="sc-player-drawer-identity">
        <PlayerAvatar player={player} />

        <div>
          <span>
            {scope === "league"
              ? getPlayerTeamLabel(player)
              : player.position}
          </span>
          <h2>{player.name}</h2>
          <p>
            {player.position}
            {player.age
              ? ` · ${player.age} years`
              : ""}
            {player.role_label
              ? ` · ${player.role_label}`
              : ""}
          </p>
        </div>
      </div>

      <div className="sc-player-drawer-actions">
        <button
          type="button"
          className={
            isPinned ? "is-active" : ""
          }
          onClick={onTogglePin}
        >
          {isPinned ? "Pinned" : "Pin"}
        </button>

        <button
          type="button"
          onClick={onCompare}
        >
          Compare
        </button>

        {onOpenDossier ? (
          <button
            type="button"
            className="is-primary"
            onClick={onOpenDossier}
          >
            Full dossier
          </button>
        ) : null}
      </div>

      <div className="sc-player-drawer-metrics">
        {isGoalie ? (
          <>
            <DrawerMetric
              label="GP"
              value={fmtZero(player.gp)}
            />
            <DrawerMetric
              label="SV%"
              value={fmtSavePct(
                player.sv_pct
              )}
            />
            <DrawerMetric
              label="GAA"
              value={fmtTwo(player.gaa)}
            />
            <DrawerMetric
              label="Goals saved above expected"
              value={fmtMaybeOne(
                player.gsax
              )}
            />
            <DrawerMetric
              label="QS%"
              value={fmtMaybePct(
                player.quality_start_pct
              )}
            />
            <DrawerMetric
              label="WAR"
              value={fmtMaybeTwo(player.war)}
            />
          </>
        ) : (
          <>
            <DrawerMetric
              label="GP"
              value={fmtZero(player.gp)}
            />
            <DrawerMetric
              label="PTS"
              value={fmtZero(player.pts)}
            />
            <DrawerMetric
              label="P/GP"
              value={fmtTwo(
                player.points_per_game
              )}
            />
            <DrawerMetric
              label="TOI/GP"
              value={formatSmallTOI(player)}
            />
            <DrawerMetric
              label="x Goal Share"
              value={fmtMaybePct(
                player.xgf_pct
              )}
            />
            <DrawerMetric
              label="WAR"
              value={fmtMaybeTwo(player.war)}
            />
          </>
        )}
      </div>

      <section className="sc-player-drawer-percentiles">
        <header>
          <span>Scope Percentiles</span>
          <strong>
            {comparisonPool.length} players
          </strong>
        </header>

        {percentileRows.map(
          ([label, key, direction]) => {
            const percentile =
              getPlayerPercentile(
                comparisonPool,
                player,
                key,
                direction
              );

            return (
              <div key={key}>
                <span>{label}</span>
                <div>
                  <i
                    style={{
                      width: `${
                        percentile || 0
                      }%`,
                    }}
                  />
                </div>
                <strong>
                  {percentile === null
                    ? "—"
                    : `${percentile}th`}
                </strong>
              </div>
            );
          }
        )}
      </section>
    </aside>
  );
}
