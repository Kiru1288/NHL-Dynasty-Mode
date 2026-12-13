import { useMemo, useState } from "react";
import { OvrBadge, PlayerNameCell, PlayerRowActions, SkaterStatCell } from "./cells";
import { getAnalyticsTone } from "./data";
import { cleanText, firstPresent, fmtMaybeOne, fmtMaybePct, fmtMaybeTwo, fmtOne, fmtRelPct, fmtTwo, fmtZero, formatMoney, formatSigned, formatSmallTOI, formatTOISplit, getAverageTOIMinutes, hasRealNumber, isDefenseRow, isForwardRow, perGame, safe, safeInt } from "./format";
import { GoalieLeaderCard } from "./GoaliesTab";
import { formatRank, getGFPercentSample, getMetricTone, getPlayerRank, getSkaterIdentityLabel, getSkaterRankMap, getSkaterRowClass, getStablePctTone, hasFaceoffData, hasUsefulColumnData } from "./skaterMetrics";
import { DataTable, PLAYER_PAGE_SIZE, PagedDataTable } from "./table";

/* =========================================================
   PLAYERS TAB
========================================================= */

export function PlayersTab({
  players,
  sortKey,
  sortDir,
  changeSort,
  scope = "team",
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
  const [view, setView] = useState("core");
  const totalPlayers = players.length;

  const activeRankMap = useMemo(
    () =>
      getSkaterRankMap(
        players,
        sortKey,
        sortDir
      ),
    [players, sortKey, sortDir]
  );

  const presets = [
    ["core", "Core"],
    ["scoring", "Scoring"],
    ["analytics", "Analytics"],
    ["usage", "Usage"],
    ["relative", "Vs team"],
    ["model", "Shot model"],
    ["contract", "Roster"],
  ];

  const rankSub = (row, key) => {
    if (sortKey !== key) return "";

    return formatRank(
      getPlayerRank(row, activeRankMap),
      totalPlayers
    );
  };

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

  const allColumns = {
    player: {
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

    gp: {
      label: "GP",
      key: "gp",
      sortKey: "gp",
      align: "right",
      onClick: () => changeSort("gp"),
    },

    g: {
      label: "G",
      sortKey: "g",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.g)}
          sub={rankSub(row, "g")}
          tone={getMetricTone(
            "g",
            perGame(row.g, row.gp),
            row
          )}
        />
      ),
      onClick: () => changeSort("g"),
    },

    a: {
      label: "A",
      sortKey: "a",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.a)}
          sub={rankSub(row, "a")}
        />
      ),
      onClick: () => changeSort("a"),
    },

    pts: {
      label: "PTS",
      sortKey: "pts",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.pts)}
          sub={rankSub(row, "pts")}
          tone={getMetricTone(
            "pts",
            perGame(row.pts, row.gp),
            row
          )}
        />
      ),
      onClick: () => changeSort("pts"),
    },

    plusMinus: {
      label: "+/-",
      sortKey: "plus_minus",
      align: "right",
      render: (row) => {
        const pm = firstPresent(row.plus_minus, row.pm, row.plusMinus);
        const n = pm !== undefined && pm !== null && pm !== "" ? safeInt(pm, 0) : null;
        return (
          <SkaterStatCell
            value={n != null ? formatSigned(n, 0) : "—"}
            sub={rankSub(row, "plus_minus")}
            tone={
              n != null && n >= 15
                ? "elite"
                : n != null && n <= -15
                  ? "warn"
                  : ""
            }
          />
        );
      },
      onClick: () => changeSort("plus_minus"),
    },

    ppg: {
      label: "P/GP",
      sortKey: "points_per_game",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtTwo(
            row.points_per_game
          )}
          sub={
            sortKey === "points_per_game"
              ? rankSub(
                  row,
                  "points_per_game"
                )
              : ""
          }
          tone={getMetricTone(
            "pts",
            row.points_per_game,
            row
          )}
        />
      ),
      onClick: () =>
        changeSort("points_per_game"),
    },

    toi: {
      label: "TOI/GP",
      sortKey: "toi",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatSmallTOI(row)}
          sub={rankSub(row, "toi")}
          tone={getMetricTone(
            "toi",
            getAverageTOIMinutes(row),
            row
          )}
        />
      ),
      onClick: () => changeSort("toi"),
    },

    sog: {
      label: "SOG",
      sortKey: "sog",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.sog)}
          sub={
            sortKey === "sog"
              ? rankSub(row, "sog")
              : `${fmtOne(
                  perGame(
                    row.sog,
                    row.gp
                  )
                )}/GP`
          }
        />
      ),
      onClick: () => changeSort("sog"),
    },

    shootingPct: {
      label: "SH%",
      sortKey: "shooting_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            safe(row.sog, 0) > 0
              ? `${((safe(row.g, 0) / safe(row.sog, 1)) * 100).toFixed(1)}%`
              : "—"
          }
          sub={rankSub(
            row,
            "shooting_pct"
          )}
          tone={getMetricTone(
            "shooting_pct",
            row.shooting_pct,
            row
          )}
        />
      ),
      onClick: () =>
        changeSort("shooting_pct"),
    },

    ixg: {
      label: "iXG",
      sortKey: "ixg",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            hasRealNumber(row.ixg)
              ? Number(row.ixg).toFixed(1)
              : "—"
          }
          sub={rankSub(row, "ixg")}
        />
      ),
      onClick: () => changeSort("ixg"),
    },

    finish: {
      label: "Finish",
      sortKey: "finishing",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            hasRealNumber(row.finishing)
              ? formatSigned(
                  row.finishing,
                  1
                )
              : "—"
          }
          sub={rankSub(
            row,
            "finishing"
          )}
          tone={
            safe(row.finishing, 0) >= 2
              ? "elite"
              : safe(
                    row.finishing,
                    0
                  ) <= -2
                ? "warn"
                : ""
          }
        />
      ),
      onClick: () =>
        changeSort("finishing"),
    },

    p60: {
      label: "P/60",
      sortKey: "points_per_60",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtTwo(
            row.points_per_60
          )}
          sub={rankSub(
            row,
            "points_per_60"
          )}
        />
      ),
      onClick: () =>
        changeSort("points_per_60"),
    },

    cfPct: {
      label: "CF%",
      sortKey: "cf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.cf_pct)}
          sub={rankSub(row, "cf_pct")}
          tone={getStablePctTone(
            "cf_pct",
            row.cf_pct,
            safe(row.cf, 0) +
              safe(row.ca, 0)
          )}
        />
      ),
      onClick: () =>
        changeSort("cf_pct"),
    },

    xgfPct: {
      label: "x Goal Share",
      sortKey: "xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(
            row.xgf_pct
          )}
          sub={rankSub(row, "xgf_pct")}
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

    gfPct: {
      label: "Goal Share",
      sortKey: "gf_pct",
      align: "right",
      render: (row) => {
        const sample =
          getGFPercentSample(row);

        return (
          <SkaterStatCell
            value={
              sample > 0
                ? fmtMaybePct(row.gf_pct)
                : "—"
            }
            sub={
              sortKey === "gf_pct"
                ? rankSub(
                    row,
                    "gf_pct"
                  )
                : sample > 0
                  ? `${fmtZero(
                      row.gf_on
                    )}-${fmtZero(
                      row.ga_on
                    )}`
                  : ""
            }
            tone={getStablePctTone(
              "gf_pct",
              row.gf_pct,
              sample
            )}
          />
        );
      },
      onClick: () =>
        changeSort("gf_pct"),
    },

    relCf: {
      label: "Rel CF",
      sortKey: "rel_cf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_cf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_cf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_cf_pct"),
    },

    relFf: {
      label: "Rel FF",
      sortKey: "rel_ff_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_ff_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_ff_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_ff_pct"),
    },

    relXgf: {
      label: "Rel xGF",
      sortKey: "rel_xgf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_xgf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_xgf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_xgf_pct"),
    },

    relGf: {
      label: "Rel GF",
      sortKey: "rel_gf_pct",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtRelPct(row.rel_gf_pct, row.gp)}
          sub={Number(row.gp) >= 20 ? rankSub(row, "rel_gf_pct") : ""}
        />
      ),
      onClick: () => changeSort("rel_gf_pct"),
    },

    goalShare: {
      label: "G share",
      sortKey: "team_goal_share",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.team_goal_share)}
          sub={rankSub(row, "team_goal_share")}
        />
      ),
      onClick: () => changeSort("team_goal_share"),
    },

    pointShare: {
      label: "P share",
      sortKey: "team_point_share",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybePct(row.team_point_share)}
          sub={rankSub(row, "team_point_share")}
        />
      ),
      onClick: () => changeSort("team_point_share"),
    },

    primaryA: {
      label: "A1/60",
      sortKey: "primary_assists_per_60",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            row.primary_assists_per_60 == null
              ? "—"
              : fmtTwo(row.primary_assists_per_60)
          }
          sub={
            row.primary_assists_estimated
              ? "est"
              : row.primary_assists == null
                ? ""
                : `${fmtZero(row.primary_assists)} A1`
          }
        />
      ),
      onClick: () => changeSort("primary_assists_per_60"),
    },

    g60: {
      label: "G/60",
      sortKey: "goals_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.goals_per_60)} sub={rankSub(row, "goals_per_60")} />,
      onClick: () => changeSort("goals_per_60"),
    },
    ixg60: {
      label: "iXG/60",
      sortKey: "ixg_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ixg_per_60)} sub={rankSub(row, "ixg_per_60")} />,
      onClick: () => changeSort("ixg_per_60"),
    },
    sog60: {
      label: "SOG/60",
      sortKey: "shots_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.shots_per_60)} sub={rankSub(row, "shots_per_60")} />,
      onClick: () => changeSort("shots_per_60"),
    },
    hd60: {
      label: "HD/60",
      sortKey: "ind_hd_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_hd_per_60)} />,
      onClick: () => changeSort("ind_hd_per_60"),
    },
    md60: {
      label: "MD/60",
      sortKey: "ind_md_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_md_per_60)} />,
      onClick: () => changeSort("ind_md_per_60"),
    },
    ld60: {
      label: "LD/60",
      sortKey: "ind_ld_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_ld_per_60)} />,
      onClick: () => changeSort("ind_ld_per_60"),
    },
    shAx: {
      label: "SH% Ax",
      sortKey: "sh_above_expected",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtRelPct(row.sh_above_expected)} />,
      onClick: () => changeSort("sh_above_expected"),
    },
    flurryX: {
      label: "Flurry xGF%",
      sortKey: "oi_flurry_xgf_pct",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtMaybePct(row.oi_flurry_xgf_pct)} />,
      onClick: () => changeSort("oi_flurry_xgf_pct"),
    },
    scoreX: {
      label: "Score xGF%",
      sortKey: "oi_score_xgf_pct",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtMaybePct(row.oi_score_xgf_pct)} />,
      onClick: () => changeSort("oi_score_xgf_pct"),
    },
    reb60: {
      label: "xReb/60",
      sortKey: "ind_x_rebounds_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.ind_x_rebounds_per_60)} />,
      onClick: () => changeSort("ind_x_rebounds_per_60"),
    },
    xa60: {
      label: "xA/60",
      sortKey: "xa_per_60",
      align: "right",
      render: (row) => <SkaterStatCell value={fmtTwo(row.xa_per_60)} />,
      onClick: () => changeSort("xa_per_60"),
    },

    war: {
      label: "WAR",
      sortKey: "war",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeTwo(row.war)}
          sub={rankSub(row, "war")}
          tone={getMetricTone(
            "war",
            row.war,
            row
          )}
        />
      ),
      onClick: () => changeSort("war"),
    },

    impact: {
      label: "ANALYTICS",
      sortKey: "analytics_rating",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtMaybeOne(row.analytics_rating)}
          sub={getSkaterIdentityLabel(row)}
          tone={getAnalyticsTone(row.analytics_rating)}
        />
      ),
      onClick: () => changeSort("analytics_rating"),
    },

    ppToi: {
      label: "PP TOI",
      sortKey: "pp_toi_sec",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatTOISplit(
            row.pp_toi_sec,
            row.gp
          )}
          sub={
            safe(row.pp_points, 0) > 0
              ? `${fmtZero(
                  row.pp_points
                )} PPP`
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("pp_toi_sec"),
    },

    pkToi: {
      label: "PK TOI",
      sortKey: "pk_toi_sec",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatTOISplit(
            row.pk_toi_sec,
            row.gp
          )}
          sub={
            safe(row.sh_points, 0) > 0
              ? `${fmtZero(
                  row.sh_points
                )} SHP`
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("pk_toi_sec"),
    },

    faceoff: {
      label: "FO%",
      sortKey: "faceoff_pct",
      align: "right",
      render: (row) => {
        const attempts =
          safe(row.fow, 0) +
          safe(row.fol, 0);

        return (
          <SkaterStatCell
            value={
              attempts > 0
                ? fmtMaybePct(
                    row.faceoff_pct
                  )
                : "—"
            }
            sub={rankSub(
              row,
              "faceoff_pct"
            )}
          />
        );
      },
      onClick: () =>
        changeSort("faceoff_pct"),
    },

    hits: {
      label: "HIT",
      sortKey: "hit",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.hit)}
          sub={rankSub(row, "hit")}
        />
      ),
      onClick: () => changeSort("hit"),
    },

    blocks: {
      label: "BLK",
      sortKey: "blk",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={fmtZero(row.blk)}
          sub={rankSub(row, "blk")}
        />
      ),
      onClick: () => changeSort("blk"),
    },

    age: {
      label: "Age",
      sortKey: "age",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={
            row.age
              ? fmtZero(row.age)
              : "—"
          }
          sub={
            row.rookie ||
            row.is_rookie
              ? "Rookie"
              : ""
          }
        />
      ),
      onClick: () =>
        changeSort("age", "asc"),
    },

    overall: {
      label: "OVR",
      sortKey: "overall",
      align: "right",
      render: (row) => <OvrBadge value={row.overall} label={false} />,
      onClick: () =>
        changeSort("overall"),
    },

    capHit: {
      label: "Cap Hit",
      sortKey: "cap_hit",
      align: "right",
      render: (row) => (
        <SkaterStatCell
          value={formatMoney(row.cap_hit)}
          sub={rankSub(
            row,
            "cap_hit"
          )}
        />
      ),
      onClick: () =>
        changeSort("cap_hit"),
    },

    role: {
      label: "Role",
      sortKey: "role_label",
      render: (row) => (
        <span className="sc-player-role-text">
          {cleanText(
            row.role_label,
            "Regular"
          )}
        </span>
      ),
      onClick: () =>
        changeSort(
          "role_label",
          "asc"
        ),
    },

    actions: actionColumn,
  };

  const presetKeys = {
    core: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "plusMinus",
      "ppg",
      "toi",
      "impact",
      "actions",
    ],
    scoring: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "plusMinus",
      "sog",
      "shootingPct",
      "ixg",
      "finish",
      "actions",
    ],
    analytics: [
      "player",
      "gp",
      "g",
      "a",
      "pts",
      "p60",
      "cfPct",
      "xgfPct",
      "gfPct",
      "ixg",
      "war",
      "impact",
      "actions",
    ],
    usage: [
      "player",
      "gp",
      "toi",
      "ppToi",
      "pkToi",
      "faceoff",
      "hits",
      "blocks",
      "actions",
    ],
    relative: [
      "player",
      "gp",
      "relCf",
      "relFf",
      "relXgf",
      "relGf",
      "goalShare",
      "pointShare",
      "cfPct",
      "xgfPct",
      "gfPct",
      "primaryA",
      "actions",
    ],
    model: [
      "player",
      "gp",
      "g60",
      "ixg60",
      "sog60",
      "finish",
      "shAx",
      "hd60",
      "md60",
      "ld60",
      "reb60",
      "primaryA",
      "xa60",
      "flurryX",
      "scoreX",
      "cfPct",
      "xgfPct",
    ],
    contract: [
      "player",
      "age",
      "overall",
      "capHit",
      "role",
      "gp",
      "toi",
      "actions",
    ],
  };

  const analyticsLeaders = useMemo(() => {
    const pool = [...players].filter((p) => safe(p.gp, 0) >= 10);
    const by = (key) =>
      [...pool].sort((a, b) => safe(b?.[key], 0) - safe(a?.[key], 0))[0] || null;
    return {
      impact: by("analytics_rating"),
      war: by("war"),
      xgf: by("xgf_pct"),
      cf: by("cf_pct"),
    };
  }, [players]);

  const columns = presetKeys[view]
    .map((key) => allColumns[key])
    .filter((column) => {
      if (column === allColumns.age) {
        return hasUsefulColumnData(
          players,
          "age",
          1
        );
      }

      if (column === allColumns.overall) {
        return hasUsefulColumnData(
          players,
          "overall",
          1
        );
      }

      if (column === allColumns.capHit) {
        return hasUsefulColumnData(
          players,
          "cap_hit",
          1
        );
      }

      if (column === allColumns.faceoff) {
        return hasFaceoffData(players);
      }

      return true;
    });

  const forwards = players.filter(
    (player) =>
      isForwardRow(player)
  );
  const defense = players.filter(
    (player) =>
      isDefenseRow(player)
  );

  const tableProps = {
    columns,
    sortKey,
    sortDir,
    density,
    tableClassName: "sc-skaters-table-v2 sc-skaters-table-v3",
    rowClassName: (row) =>
      getSkaterRowClass(row),
    getRowId: (row) =>
      row.player_id || row.id,
    selectedRowId: selectedPlayerId,
    onRowClick: onSelectPlayer,
    rowAriaLabel: (row) =>
      `Inspect ${row.name}`,
    empty:
      "No skaters match the current filters.",
  };

  return (
    <div className="sc-tab-page sc-skaters-page-v3">
      <header className="sc-player-table-header">
        <div>
          <span>SKATER DATABASE</span>
          <strong>
            {scope === "team"
              ? "Roster Performance"
              : "League Skaters"}
          </strong>
          <em>
            {players.length} results · sorted by{" "}
            {String(sortKey).toUpperCase()}{" "}
            {sortDir === "desc" ? "↓" : "↑"}
          </em>
        </div>

        <div className="sc-column-preset-toggle">
          {presets.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={
                view === id
                  ? "is-active"
                  : ""
              }
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      <section className="scn-leadrow" aria-label="Player analytics">
        <GoalieLeaderCard
          label="Analytics"
          goalie={analyticsLeaders.impact}
          value={
            analyticsLeaders.impact
              ? fmtMaybeOne(analyticsLeaders.impact.analytics_rating)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="WAR"
          goalie={analyticsLeaders.war}
          value={
            analyticsLeaders.war
              ? fmtMaybeTwo(analyticsLeaders.war.war)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="x Goal Share"
          goalie={analyticsLeaders.xgf}
          value={
            analyticsLeaders.xgf
              ? fmtMaybePct(analyticsLeaders.xgf.xgf_pct)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
        <GoalieLeaderCard
          label="CF%"
          goalie={analyticsLeaders.cf}
          value={
            analyticsLeaders.cf
              ? fmtMaybePct(analyticsLeaders.cf.cf_pct)
              : "—"
          }
          onSelect={onSelectPlayer}
        />
      </section>

      {scope === "team" ? (
        <div className="sc-roster-groups">
          <section>
            <header>
              <span>FORWARDS</span>
              <strong>{forwards.length}</strong>
            </header>

            <DataTable
              {...tableProps}
              rows={forwards}
            />
          </section>

          <section>
            <header>
              <span>DEFENCE</span>
              <strong>{defense.length}</strong>
            </header>

            <DataTable
              {...tableProps}
              rows={defense}
            />
          </section>
        </div>
      ) : (
        <PagedDataTable
          {...tableProps}
          rows={players}
          page={page}
          onPageChange={onPageChange}
          pageSize={pageSize}
        />
      )}
    </div>
  );
}
