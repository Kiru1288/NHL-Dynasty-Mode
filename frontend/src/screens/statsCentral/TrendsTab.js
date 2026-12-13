import PlayerHeadshot from "../../components/PlayerHeadshot";
import { getUniversalOverall } from "../../utils/playerOverall";
import { OvrBadge, StatCard } from "./cells";
import { getPlayerTeamLabel } from "./data";
import { firstPresent, fmtMaybePct, fmtPdo, fmtSavePct, fmtZero, formatSigned, formatSmallTOI, hasRealNumber, hasRealPct, normalizePct, normalizePdo, safe, trendTone } from "./format";

/* =========================================================
   TRENDS TAB
========================================================= */

function TrendRow({ rank, player, sub, value, unit = "", onSelect }) {
  const ovr = getUniversalOverall(player);
  return (
    <button type="button" className="scn-trend-row" onClick={() => onSelect(player)}>
      <i>{rank}</i>
      <PlayerHeadshot player={player} size="md" className="scn-trend-row__shot" style={{ "--size": "44px" }} showFlag={false} preferPhoto />
      <span>
        <strong>{player.name}</strong>
        <em>{sub}</em>
      </span>
      {ovr > 0 ? <OvrBadge value={ovr} /> : null}
      <b>
        {value}
        {unit ? <small>{unit}</small> : null}
      </b>
    </button>
  );
}

export function TrendsTab({
  data,
  players,
  goalies,
  games,
  scope = "team",
  onSelectPlayer = () => {},
}) {
  const recentGames = Array.isArray(games)
    ? games.slice(-20)
    : [];
  const last10 = recentGames.slice(-10);
  const previous10 = recentGames.slice(
    -20,
    -10
  );

  const average = (rows, getter) => {
    if (!rows.length) return null;

    return (
      rows.reduce(
        (sum, row) =>
          sum + safe(getter(row), 0),
        0
      ) / rows.length
    );
  };

  const last10Goals = average(
    last10,
    (game) =>
      safe(game.home_goals) +
      safe(game.away_goals)
  );
  const previous10Goals = average(
    previous10,
    (game) =>
      safe(game.home_goals) +
      safe(game.away_goals)
  );
  const last10Shots = average(
    last10,
    (game) =>
      safe(game.home_shots) +
      safe(game.away_shots)
  );
  const previous10Shots = average(
    previous10,
    (game) =>
      safe(game.home_shots) +
      safe(game.away_shots)
  );

  const hasGoalComparison =
    last10Goals !== null &&
    previous10Goals !== null;
  const hasShotComparison =
    last10Shots !== null &&
    previous10Shots !== null;

  const playerTrendRows = [...players]
    .filter(
      (player) =>
        hasRealNumber(
          firstPresent(
            player?.last_10_points,
            player?.last10_points,
            player?.recent_points
          )
        ) ||
        hasRealNumber(
          firstPresent(
            player?.last_10_war,
            player?.last10_war,
            player?.recent_war
          )
        )
    )
    .sort(
      (a, b) =>
        safe(
          firstPresent(
            b?.last_10_points,
            b?.last10_points,
            b?.recent_points
          ),
          0
        ) -
        safe(
          firstPresent(
            a?.last_10_points,
            a?.last10_points,
            a?.recent_points
          ),
          0
        )
    )
    .slice(0, 8);

  const goalieTrendRows = [...goalies]
    .filter(
      (goalie) =>
        hasRealPct(
          firstPresent(
            goalie?.last_10_sv_pct,
            goalie?.last10_sv_pct,
            goalie?.recent_sv_pct
          )
        )
    )
    .sort(
      (a, b) =>
        normalizePct(
          firstPresent(
            b?.last_10_sv_pct,
            b?.last10_sv_pct,
            b?.recent_sv_pct
          ),
          0
        ) -
        normalizePct(
          firstPresent(
            a?.last_10_sv_pct,
            a?.last10_sv_pct,
            a?.recent_sv_pct
          ),
          0
        )
    )
    .slice(0, 4);

  const processLeaders = [...players]
    .filter(
      (player) =>
        safe(player.gp, 0) >= 8 &&
        hasRealPct(player.xgf_pct)
    )
    .sort(
      (a, b) =>
        normalizePct(b.xgf_pct, 0) -
        normalizePct(a.xgf_pct, 0)
    )
    .slice(0, 5);

  return (
    <div className="sc-tab-page sc-trends-page-v2">

      <section className="sc-trend-summary-row">
        <StatCard
          label="Scoring Pace"
          value={
            hasGoalComparison
              ? formatSigned(
                  last10Goals -
                    previous10Goals,
                  2
                )
              : "—"
          }
          sub="Last 10 vs previous 10"
          tone={
            hasGoalComparison
              ? trendTone(
                  last10Goals -
                    previous10Goals,
                  0.05,
                  -0.05
                )
              : ""
          }
        />

        <StatCard
          label="Shot Pace"
          value={
            hasShotComparison
              ? formatSigned(
                  last10Shots -
                    previous10Shots,
                  1
                )
              : "—"
          }
          sub="Last 10 vs previous 10"
          tone={
            hasShotComparison
              ? trendTone(
                  last10Shots -
                    previous10Shots,
                  0.5,
                  -0.5
                )
              : ""
          }
        />

        <StatCard
          label="Team PDO"
          value={fmtPdo(data.team?.pdo)}
          sub="Shooting plus save percentage"
          tone={
            hasRealNumber(
              normalizePdo(data.team?.pdo)
            )
              ? (normalizePdo(
                  data.team?.pdo
                ) ?? 100) >= 103
                ? "warn"
                : (normalizePdo(
                      data.team?.pdo
                    ) ?? 100) <= 97
                  ? "bad"
                  : "neutral"
              : ""
          }
        />

        <StatCard
          label="Team x Goal Share"
          value={fmtMaybePct(
            data.team?.xgf_pct
          )}
          sub="Chance share"
          tone={
            data.team?.xgf_pct >= 0.52
              ? "good"
              : data.team?.xgf_pct <= 0.48
                ? "bad"
                : "neutral"
          }
        />
      </section>

      <section className="sc-trend-content-grid scn-trend-grid">
        <div className="scn-insight-card">
          <header>
            <span>Recent player splits</span>
            <strong>Last 10 Leaders</strong>
            <em>Points over each player's last ten games.</em>
          </header>
          {playerTrendRows.length ? (
            <div className="scn-trend-list">
              {playerTrendRows.map((player, index) => (
                <TrendRow
                  key={`trend-${player.player_id}`}
                  rank={index + 1}
                  player={player}
                  sub={`${getPlayerTeamLabel(player)} · ${player.position || ""}`}
                  value={fmtZero(safe(firstPresent(player?.last_10_points, player?.last10_points, player?.recent_points), 0))}
                  unit="PTS"
                  onSelect={onSelectPlayer}
                />
              ))}
            </div>
          ) : (
            <div className="sc-empty">Last-10 splits unlock after ten games.</div>
          )}
        </div>
        <div className="scn-insight-card is-regression">
          <header>
            <span>Process</span>
            <strong>x Goal Share Leaders</strong>
            <em>Share of expected goals while on the ice.</em>
          </header>
          <div className="scn-trend-list">
            {processLeaders.map((player, index) => (
              <TrendRow
                key={`process-trend-${player.player_id}`}
                rank={index + 1}
                player={player}
                sub={`${fmtZero(player.pts)} PTS · ${formatSmallTOI(player)} TOI`}
                value={fmtMaybePct(player.xgf_pct)}
                onSelect={onSelectPlayer}
              />
            ))}
          </div>
        </div>
        <div className="scn-insight-card">
          <header>
            <span>Goaltending</span>
            <strong>Recent Save Rate</strong>
            <em>Save percentage over the last ten starts.</em>
          </header>
          {goalieTrendRows.length ? (
            <div className="scn-trend-list">
              {goalieTrendRows.map((goalie, index) => (
                <TrendRow
                  key={`goalie-trend-${goalie.player_id}`}
                  rank={index + 1}
                  player={{ ...goalie, position: goalie.position || "G" }}
                  sub={`${getPlayerTeamLabel(goalie)} · ${fmtZero(goalie.gp)} GP`}
                  value={fmtSavePct(firstPresent(goalie?.last_10_sv_pct, goalie?.last10_sv_pct, goalie?.recent_sv_pct))}
                  onSelect={onSelectPlayer}
                />
              ))}
            </div>
          ) : (
            <div className="sc-empty">Recent goalie splits unlock after ten games.</div>
          )}
        </div>
      </section>
    </div>
  );
}
