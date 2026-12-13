import { useEffect, useMemo, useState } from "react";
import { formatClockFromMinutes } from "../../utils/toiFormat";
import { PlayerAvatar } from "./cells";
import { getPlayerTeamLabel } from "./data";
import { fmtMaybeOne, fmtMaybePct, fmtMaybeTwo, fmtSavePct, fmtTwo, fmtZero, formatSigned, getAverageTOIMinutes, hasRealNumber, normalizePosition, safe } from "./format";

/* =========================================================
   COMPARE TAB
========================================================= */

export function CompareTab({
  players,
  goalies,
  leftId,
  rightId,
  onLeftIdChange,
  onRightIdChange,
  pinnedIds = [],
}) {
  const allPlayers = useMemo(
    () => [...(players || []), ...(goalies || [])],
    [players, goalies]
  );
  const [category, setCategory] = useState("production");

  const resolvedLeftId =
    leftId || allPlayers[0]?.player_id || "";
  const left =
    allPlayers.find(
      (player) =>
        String(player.player_id) ===
        String(resolvedLeftId)
    ) ||
    allPlayers[0] ||
    null;

  const sameTypePool = left
    ? allPlayers.filter(
        (player) =>
          normalizePosition(player.position) ===
          normalizePosition(left.position)
      )
    : allPlayers;

  const resolvedRightId =
    rightId &&
    sameTypePool.some(
      (player) =>
        String(player.player_id) ===
        String(rightId)
    )
      ? rightId
      : sameTypePool.find(
          (player) =>
            String(player.player_id) !==
            String(left?.player_id)
        )?.player_id || "";

  const right =
    sameTypePool.find(
      (player) =>
        String(player.player_id) ===
        String(resolvedRightId)
    ) || null;

  useEffect(() => {
    if (!leftId && allPlayers[0]?.player_id) {
      onLeftIdChange(
        allPlayers[0].player_id
      );
    }
  }, [
    allPlayers,
    leftId,
    onLeftIdChange,
  ]);

  useEffect(() => {
    if (
      resolvedRightId &&
      String(rightId) !==
        String(resolvedRightId)
    ) {
      onRightIdChange(resolvedRightId);
    }
  }, [
    resolvedRightId,
    rightId,
    onRightIdChange,
  ]);

  const isGoalie =
    normalizePosition(left?.position) === "G";

  useEffect(() => {
    if (isGoalie) {
      setCategory("goalie");
    } else if (category === "goalie") {
      setCategory("production");
    }
  }, [isGoalie, category]);

  const categories = isGoalie
    ? [["goalie", "Goalie"]]
    : [
        ["production", "Production"],
        ["analytics", "Analytics"],
        ["usage", "Usage"],
      ];

  const rows = getCompareMetricRows(
    left,
    right,
    category
  );

  const pinnedPlayers = allPlayers.filter(
    (player) =>
      pinnedIds.includes(
        String(player.player_id || player.id)
      )
  );

  return (
    <div className="sc-tab-page sc-compare-page-v2">
      <header className="sc-player-table-header">
        <div>
          <span>COMPARE</span>
          <strong>
            Side-by-Side Decision Tool
          </strong>
          <em>
            Like-for-like player comparison
          </em>
        </div>

        <div className="sc-compare-category-tabs">
          {categories.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={
                category === id
                  ? "is-active"
                  : ""
              }
              onClick={() => setCategory(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      <section className="sc-compare-selector-row">
        <label>
          <span>Left Player</span>
          <select
            value={resolvedLeftId}
            onChange={(event) => {
              onLeftIdChange(
                event.target.value
              );
              onRightIdChange("");
            }}
          >
            {allPlayers.map((player) => (
              <option
                key={`left-${player.player_id}`}
                value={player.player_id}
              >
                {player.name} ·{" "}
                {getPlayerTeamLabel(player)} ·{" "}
                {player.position}
              </option>
            ))}
          </select>
        </label>

        <label>
          <span>Right Player</span>
          <select
            value={resolvedRightId}
            onChange={(event) =>
              onRightIdChange(
                event.target.value
              )
            }
          >
            {sameTypePool
              .filter(
                (player) =>
                  String(
                    player.player_id
                  ) !==
                  String(
                    left?.player_id
                  )
              )
              .map((player) => (
                <option
                  key={`right-${player.player_id}`}
                  value={player.player_id}
                >
                  {player.name} ·{" "}
                  {getPlayerTeamLabel(
                    player
                  )}{" "}
                  · {player.position}
                </option>
              ))}
          </select>
        </label>

        {pinnedPlayers.length ? (
          <div className="sc-compare-pinned">
            <span>Pinned</span>
            {pinnedPlayers.map((player) => (
              <button
                key={`pinned-${player.player_id}`}
                type="button"
                onClick={() => {
                  if (
                    normalizePosition(
                      player.position
                    ) ===
                    normalizePosition(
                      left?.position
                    )
                  ) {
                    onRightIdChange(
                      player.player_id
                    );
                  } else {
                    onLeftIdChange(
                      player.player_id
                    );
                    onRightIdChange("");
                  }
                }}
              >
                {player.name}
              </button>
            ))}
          </div>
        ) : null}
      </section>

      <section className="sc-compare-main-grid">
        <ComparePlayerCard
          player={left}
          side="left"
        />

        <div className="sc-compare-metric-board">
          {rows.map((row) => (
            <CompareMetricBar
              key={row.key}
              {...row}
            />
          ))}
        </div>

        <ComparePlayerCard
          player={right}
          side="right"
        />
      </section>
    </div>
  );
}

function getCompareMetricRows(
  left,
  right,
  category
) {
  if (!left || !right) return [];

  const metric = (
    key,
    label,
    formatter,
    options = {}
  ) => ({
    key,
    label,
    left: left?.[key],
    right: right?.[key],
    formatter,
    lowerIsBetter:
      options.lowerIsBetter || false,
  });

  if (category === "goalie") {
    return [
      metric(
        "gp",
        "Games Played",
        (value) => fmtZero(value)
      ),
      metric(
        "starts",
        "Starts",
        (value) => fmtZero(value)
      ),
      metric(
        "wins",
        "Wins",
        (value) => fmtZero(value)
      ),
      metric(
        "sv_pct",
        "Save Percentage",
        (value) => fmtSavePct(value)
      ),
      metric(
        "gaa",
        "Goals Against Average",
        (value) => fmtTwo(value),
        { lowerIsBetter: true }
      ),
      metric(
        "gsax",
        "Goals Saved Above Expected",
        (value) => fmtMaybeOne(value)
      ),
      metric(
        "quality_start_pct",
        "Quality Start Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "war",
        "WAR",
        (value) => fmtMaybeTwo(value)
      ),
    ];
  }

  if (category === "analytics") {
    return [
      metric(
        "points_per_60",
        "Points Per 60",
        (value) => fmtTwo(value)
      ),
      metric(
        "cf_pct",
        "Corsi For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "ff_pct",
        "Fenwick For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "xgf_pct",
        "Expected Goals For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "gf_pct",
        "Goals For Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "ixg",
        "Individual Expected Goals",
        (value) => fmtMaybeOne(value)
      ),
      metric(
        "finishing",
        "Finishing Above Expected",
        (value) =>
          hasRealNumber(value)
            ? formatSigned(value, 1)
            : "—"
      ),
      metric(
        "war",
        "WAR",
        (value) => fmtMaybeTwo(value)
      ),
    ];
  }

  if (category === "usage") {
    return [
      {
        key: "toi",
        label: "Time On Ice Per Game",
        left: getAverageTOIMinutes(left),
        right: getAverageTOIMinutes(right),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      {
        key: "pp_toi",
        label: "Power-Play Time Per Game",
        left:
          safe(left.pp_toi_sec, 0) /
          60 /
          Math.max(1, safe(left.gp, 0)),
        right:
          safe(right.pp_toi_sec, 0) /
          60 /
          Math.max(1, safe(right.gp, 0)),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      {
        key: "pk_toi",
        label: "Penalty-Kill Time Per Game",
        left:
          safe(left.pk_toi_sec, 0) /
          60 /
          Math.max(1, safe(left.gp, 0)),
        right:
          safe(right.pk_toi_sec, 0) /
          60 /
          Math.max(1, safe(right.gp, 0)),
        formatter: (value) =>
          formatClockFromMinutes(value),
        lowerIsBetter: false,
      },
      metric(
        "faceoff_pct",
        "Faceoff Percentage",
        (value) => fmtMaybePct(value)
      ),
      metric(
        "hit",
        "Hits",
        (value) => fmtZero(value)
      ),
      metric(
        "blk",
        "Blocked Shots",
        (value) => fmtZero(value)
      ),
      metric(
        "takeaways",
        "Takeaways",
        (value) => fmtZero(value)
      ),
      metric(
        "pim",
        "Penalty Minutes",
        (value) => fmtZero(value),
        { lowerIsBetter: true }
      ),
    ];
  }

  return [
    metric(
      "gp",
      "Games Played",
      (value) => fmtZero(value)
    ),
    metric(
      "g",
      "Goals",
      (value) => fmtZero(value)
    ),
    metric(
      "a",
      "Assists",
      (value) => fmtZero(value)
    ),
    metric(
      "pts",
      "Points",
      (value) => fmtZero(value)
    ),
    metric(
      "points_per_game",
      "Points Per Game",
      (value) => fmtTwo(value)
    ),
    metric(
      "sog",
      "Shots On Goal",
      (value) => fmtZero(value)
    ),
    metric(
      "shooting_pct",
      "Shooting Percentage",
      (value) => fmtMaybePct(value)
    ),
    metric(
      "toi",
      "Time On Ice Per Game",
      (_, playerSide) => playerSide
    ),
  ].map((row) => {
    if (row.key !== "toi") return row;

    return {
      ...row,
      left: getAverageTOIMinutes(left),
      right: getAverageTOIMinutes(right),
      formatter: (value) =>
        formatClockFromMinutes(value),
    };
  });
}

function CompareMetricBar({
  label,
  left,
  right,
  formatter,
  lowerIsBetter = false,
}) {
  const leftNumber = hasRealNumber(left)
    ? Number(left)
    : null;
  const rightNumber = hasRealNumber(right)
    ? Number(right)
    : null;

  const maxValue = Math.max(
    Math.abs(leftNumber || 0),
    Math.abs(rightNumber || 0),
    0.0001
  );

  const leftWidth =
    leftNumber === null
      ? 0
      : Math.min(
          100,
          (Math.abs(leftNumber) / maxValue) *
            100
        );
  const rightWidth =
    rightNumber === null
      ? 0
      : Math.min(
          100,
          (Math.abs(rightNumber) / maxValue) *
            100
        );

  const leftBetter =
    leftNumber !== null &&
    rightNumber !== null &&
    leftNumber !== rightNumber
      ? lowerIsBetter
        ? leftNumber < rightNumber
        : leftNumber > rightNumber
      : null;

  return (
    <div className="sc-compare-metric">
      <div className="sc-compare-metric-values">
        <strong
          className={
            leftBetter === true
              ? "is-good"
              : leftBetter === false
                ? "is-bad"
                : ""
          }
        >
          {formatter(left)}
        </strong>

        <span>{label}</span>

        <strong
          className={
            leftBetter === false
              ? "is-good"
              : leftBetter === true
                ? "is-bad"
                : ""
          }
        >
          {formatter(right)}
        </strong>
      </div>

      <div className="sc-compare-bars">
        <div>
          <i style={{ width: `${leftWidth}%` }} />
        </div>
        <div>
          <i style={{ width: `${rightWidth}%` }} />
        </div>
      </div>
    </div>
  );
}

function ComparePlayerCard({
  player,
  side,
}) {
  if (!player) {
    return (
      <div
        className={`sc-compare-card is-${side}`}
      >
        <strong>—</strong>
        <span>No player selected</span>
      </div>
    );
  }

  const isGoalie =
    normalizePosition(player.position) === "G";

  return (
    <article
      className={`sc-compare-card is-${side}`}
    >
      <div className="sc-compare-card-top">
        <PlayerAvatar player={player} />

        <div>
          <span>
            {getPlayerTeamLabel(player)}
          </span>
          <strong>{player.name}</strong>
          <em>
            {player.position}
            {player.age
              ? ` · ${player.age} years`
              : ""}
          </em>
        </div>
      </div>

      <div className="sc-compare-card-grid">
        <span>
          GP <b>{fmtZero(player.gp)}</b>
        </span>

        <span>
          WAR{" "}
          <b>{fmtMaybeTwo(player.war)}</b>
        </span>

        {isGoalie ? (
          <>
            <span>
              SV%{" "}
              <b>
                {fmtSavePct(
                  player.sv_pct
                )}
              </b>
            </span>

            <span>
              GAA{" "}
              <b>{fmtTwo(player.gaa)}</b>
            </span>
          </>
        ) : (
          <>
            <span>
              PTS{" "}
              <b>{fmtZero(player.pts)}</b>
            </span>

            <span>
              x Goal Share{" "}
              <b>
                {fmtMaybePct(
                  player.xgf_pct
                )}
              </b>
            </span>
          </>
        )}
      </div>
    </article>
  );
}
