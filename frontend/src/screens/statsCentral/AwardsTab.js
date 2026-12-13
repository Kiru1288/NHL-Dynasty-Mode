import { useState } from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { Pill, PlayerNameCell, Section, TeamLogoMark, TeamNameCell } from "./cells";
import { normalizeGoalie, normalizeSkater, normalizeTeam } from "./data";
import { firstPresent, fmtMaybeOne, fmtMaybePct, fmtOne, fmtPct, fmtTwo, fmtZero, hasRealNumber, isGoalieRow, normalizePosition, pickStat, pickString, safeInt } from "./format";
import { DataTable } from "./table";

/* =========================================================
   AWARDS TAB — CLEAN GROUPED BOARD
========================================================= */

const AWARD_GROUPS = {
  nhl: "nhl",
  custom: "custom",
};

const NHL_AWARD_DEFINITIONS = {
  hart: {
    shortLabel: "Hart",
    label: "Hart Memorial Trophy",
    type: "skater",
    primaryMetricLabel: "WAR",
    description:
      "Most valuable player to his team. Uses production, WAR, usage, team success, and all-situation value.",
    aliases: ["hart", "hart memorial trophy", "mvp"],
  },
  art_ross: {
    shortLabel: "Art Ross",
    label: "Art Ross Trophy",
    type: "skater",
    primaryMetricLabel: "PTS",
    description: "Awarded to the league leader in total points.",
    aliases: ["art ross", "art ross trophy", "art_ross", "points leader"],
  },
  rocket: {
    shortLabel: "Rocket",
    label: "Rocket Richard Trophy",
    type: "skater",
    primaryMetricLabel: "G",
    description: "Awarded to the league leader in goals.",
    aliases: ["rocket", "rocket richard", "rocket richard trophy", "goals leader"],
  },
  norris: {
    shortLabel: "Norris",
    label: "James Norris Trophy",
    type: "skater",
    primaryMetricLabel: "WAR",
    description:
      "Best all-around defenseman. Uses WAR, points, TOI, xGF%, CF%, and defensive value.",
    aliases: ["norris", "norris trophy", "james norris"],
  },
  selke: {
    shortLabel: "Selke",
    label: "Frank J. Selke Trophy",
    type: "skater",
    primaryMetricLabel: "DEF",
    description:
      "Best defensive forward. Uses defensive value, PK usage, faceoff value, shot suppression, and two-way play.",
    aliases: ["selke", "selke trophy", "defensive forward"],
  },
  calder: {
    shortLabel: "Calder",
    label: "Calder Memorial Trophy",
    type: "skater",
    primaryMetricLabel: "Rookie",
    description:
      "Best rookie. Uses rookie production, role difficulty, WAR, and team importance.",
    aliases: ["calder", "calder trophy", "rookie"],
  },
  vezina: {
    shortLabel: "Vezina",
    label: "Vezina Trophy",
    type: "goalie",
    primaryMetricLabel: "SV%",
    description:
      "Best goaltender. Uses SV%, GAA, GSAx, quality starts, workload, and consistency.",
    aliases: ["vezina", "vezina trophy", "best goalie"],
  },
  jennings: {
    shortLabel: "Jennings",
    label: "William M. Jennings Trophy",
    type: "team",
    primaryMetricLabel: "GA",
    description:
      "Awarded to the team/goaltenders with the fewest goals against.",
    aliases: ["jennings", "william jennings", "fewest goals against"],
  },
  presidents: {
    shortLabel: "Presidents",
    label: "Presidents’ Trophy",
    type: "team",
    primaryMetricLabel: "PTS",
    description: "Awarded to the team with the most standings points.",
    aliases: ["presidents", "presidents trophy", "best team", "most points"],
  },
};

const CUSTOM_AWARD_DEFINITIONS = {
  gretzky_offense: {
    shortLabel: "Gretzky Offense",
    label: "Wayne Gretzky Best Offensive Player",
    type: "skater",
    primaryMetricLabel: "OFF",
    description:
      "Best offensive monster. Uses points, goals, assists, iXG, xA, P/60, PP production, and offensive impact.",
    aliases: [
      "gretzky",
      "wayne gretzky",
      "wayne gretzky best overall offensive player",
      "best overall offensive player",
      "best offensive player",
      "offensive player",
      "overall offensive",
    ],
  },
  mcdavid_transition: {
    shortLabel: "McDavid Transition",
    label: "Connor McDavid Transition King",
    type: "skater",
    primaryMetricLabel: "Rush",
    description:
      "Best rush and transition driver. Uses controlled entries, speed-style impact, chance creation, and production.",
    aliases: ["mcdavid", "connor mcdavid", "transition king", "rush driver", "transition"],
  },
  datsyuk_two_way: {
    shortLabel: "Datsyuk Two-Way",
    label: "Pavel Datsyuk Two-Way Wizard",
    type: "skater",
    primaryMetricLabel: "2-Way",
    description:
      "Best skill-plus-defense forward. Uses takeaways, CF%, xGF%, defensive impact, and offensive production.",
    aliases: ["datsyuk", "pavel datsyuk", "two way", "two-way", "two way wizard"],
  },
  chara_shutdown: {
    shortLabel: "Chara Shutdown",
    label: "Zdeno Chara Shutdown Defender",
    type: "skater",
    primaryMetricLabel: "DEF",
    description:
      "Best defensive defenseman. Uses blocks, hits, defensive impact, xGA suppression, and hard minutes.",
    aliases: ["chara", "zdeno chara", "shutdown defender", "shutdown defenseman"],
  },
  hasek_goalie: {
    shortLabel: "Hasek Saver",
    label: "Dominik Hasek Chaos-Saver Award",
    type: "goalie",
    primaryMetricLabel: "GSAx",
    description:
      "Goalie who steals the most value above expected. Uses GSAx, SV%, high-danger SV%, and workload.",
    aliases: ["hasek", "dominik hasek", "chaos saver", "chaos-saver", "steal value"],
  },
};

function normalizeAwardText(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/[’']/g, "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function awardAliasMatches(definition, awardKey, awardLabel) {
  const key = normalizeAwardText(awardKey);
  const label = normalizeAwardText(awardLabel);
  const combined = `${key} ${label}`.trim();

  return (definition.aliases || []).some((alias) => {
    const cleanAlias = normalizeAwardText(alias);
    return key === cleanAlias || label === cleanAlias || combined.includes(cleanAlias);
  });
}

function findStrictAwardDefinition(awardKey, awardLabel = "") {
  const key = normalizeAwardText(awardKey);
  const label = normalizeAwardText(awardLabel);

  for (const [definitionKey, definition] of Object.entries(NHL_AWARD_DEFINITIONS)) {
    if (
      key === normalizeAwardText(definitionKey) ||
      label === normalizeAwardText(definitionKey) ||
      awardAliasMatches(definition, awardKey, awardLabel)
    ) {
      return {
        key: definitionKey,
        group: AWARD_GROUPS.nhl,
        ...definition,
      };
    }
  }

  for (const [definitionKey, definition] of Object.entries(CUSTOM_AWARD_DEFINITIONS)) {
    if (
      key === normalizeAwardText(definitionKey) ||
      label === normalizeAwardText(definitionKey) ||
      awardAliasMatches(definition, awardKey, awardLabel)
    ) {
      return {
        key: definitionKey,
        group: AWARD_GROUPS.custom,
        ...definition,
      };
    }
  }

  return null;
}

function humanizeAwardLabel(value) {
  const raw = pickString(value, "Custom Award").replace(/[_-]+/g, " ").trim();
  return raw.replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function genericAwardDefinition(awardKey, awardLabel = "", row = null) {
  const key = normalizeAwardText(awardKey).replace(/\s+/g, "_") || "custom_award";
  const label = humanizeAwardLabel(awardLabel || awardKey);
  const position = normalizePosition(firstPresent(row?.position, row?.pos));
  const isTeam =
    row &&
    firstPresent(row?.team_id, row?.id) !== undefined &&
    firstPresent(row?.player_id, row?.player_name, row?.full_name) === undefined &&
    position !== "G";

  return {
    key,
    group: AWARD_GROUPS.custom,
    shortLabel: label,
    label,
    type: isTeam ? "team" : position === "G" ? "goalie" : "skater",
    primaryMetricLabel: "Score",
    description: "Backend award watch candidate.",
  };
}

function getAwardDefinitionList(view) {
  const source =
    view === AWARD_GROUPS.nhl
      ? NHL_AWARD_DEFINITIONS
      : CUSTOM_AWARD_DEFINITIONS;

  return Object.entries(source).map(([key, definition]) => ({
    key,
    ...definition,
  }));
}

function getAwardPrimaryMetric(row) {
  const key = String(row.award_key || "");

  if (key === "art_ross") return fmtZero(row.pts);
  if (key === "rocket" && !hasRealNumber(row.score)) return fmtZero(row.g);
  if (key === "presidents") return fmtZero(row.points);
  if (key === "jennings") return fmtZero(row.ga);
  if (key === "vezina") return fmtPct(row.sv_pct, 3);
  if (key === "hasek_goalie") return fmtMaybeOne(row.gsax);
  if (row.award_subjective && row.reason) return "Case";

  if (row.position === "G") return fmtPct(row.sv_pct, 3);
  if (row._kind === "team") return fmtZero(row.points);

  return row.score === undefined || row.score === null
    ? fmtZero(row.pts)
    : fmtOne(row.score);
}

function getAwardSecondaryLine(row) {
  if (row.position === "G") {
    return `GAA ${fmtTwo(row.gaa)} · GSAx ${fmtMaybeOne(row.gsax)} · ${fmtZero(row.wins)}W`;
  }

  if (row._kind === "team") {
    return `${fmtZero(row.wins)}-${fmtZero(row.losses)}-${fmtZero(row.otl)} · GF ${fmtZero(row.gf)} · GA ${fmtZero(row.ga)}`;
  }

  const xgf = fmtMaybePct(row.xgf_pct);
  return `${fmtZero(row.g)}G · ${fmtZero(row.a)}A · ${fmtZero(row.pts)} PTS${xgf && xgf !== "—" ? ` · ${xgf} xGF%` : ""}`;
}

function getAwardBoardSummary(rows, teamId, teamInfo = {}) {
  const teamKeys = new Set(
    [
      teamId,
      teamInfo?.team_id,
      teamInfo?.id,
      teamInfo?.abbrev,
      teamInfo?.abbr,
      teamInfo?.team_abbrev,
      teamInfo?.name,
      teamInfo?.team_name,
      teamInfo?.full_name,
    ]
      .map((value) => String(value || "").toLowerCase().trim())
      .filter(Boolean)
  );
  const leaders = rows.filter((row) => safeInt(row.rank, 0) === 1);
  const myTeamLeaders = leaders.filter((row) => {
    const rowKeys = [
      row.team_id,
      row.team,
      row.team_abbrev,
      row.abbrev,
      row.team_name,
      row.name,
    ].map((value) => String(value || "").toLowerCase().trim());
    return rowKeys.some((value) => value && teamKeys.has(value));
  });

  return {
    awardCount: new Set(rows.map((row) => row.award_key)).size,
    candidateCount: rows.length,
    leaderCount: leaders.length,
    myTeamLeaderCount: myTeamLeaders.length,
  };
}

export function AwardsTab({ data }) {
  const [awardView, setAwardView] = useState(AWARD_GROUPS.nhl);

  // Award candidates carry a thin stat line (assists missing, goals stale).
  // Read G / A / PTS from the live skater ledger, and rank inside each race.
  const skaterById = new Map(
    (data.skaters || []).map((sk) => [String(sk.player_id || sk.id || ""), sk])
  );
  const raceCount = {};
  const backendAwards = buildAwardsRowsFromPayload(data.awardsWatch, data.teamId).map((row) => {
    const live = skaterById.get(String(row.player_id || row.id || ""));
    raceCount[row.award_key] = (raceCount[row.award_key] || 0) + 1;
    const rank = raceCount[row.award_key];
    return live
      ? {
          ...row,
          rank,
          g: live.g,
          a: live.a,
          pts: live.pts,
          xgf_pct: firstPresent(live.xgf_pct, row.xgf_pct),
          // Candidates carry the numeric team id as "abbr", which drew "13" in
          // the logo bubble. Use the ledger's team identity.
          team_id: live.team_id ?? row.team_id,
          team_abbr: live.team_abbr ?? row.team_abbr,
          team: live.team ?? row.team,
          team_name: live.team_name ?? row.team_name,
          team_logo_src: live.team_logo_src ?? row.team_logo_src,
        }
      : { ...row, rank };
  });
  const allRows = mergeAwardRows(backendAwards, []);

  const rows = allRows
    .filter((row) => row.award_group === awardView)
    .slice(0, 25);

  const definitions = getAwardDefinitionList(awardView);
  const summary = getAwardBoardSummary(rows, data.teamId, data.teamInfo);

  const columns = [
    {
      label: "Award",
      render: (row) => (
        <div className="sc-awards-award-cell">
          <strong>{row.award_short_label || row.award_label}</strong>
          <span>{row.award_label}</span>
        </div>
      ),
    },
    {
      label: "Rank",
      align: "right",
      render: (row) => (
        <span className={`sc-awards-rank ${safeInt(row.rank, 0) === 1 ? "is-leader" : ""}`}>
          #{row.rank || 1}
        </span>
      ),
    },
    {
      label: "Candidate",
      render: (row) =>
        row._kind === "team" ? (
          <TeamNameCell team={row} />
        ) : (
          <PlayerNameCell player={row} />
        ),
    },
    {
      label: "Main",
      align: "right",
      render: (row) => (
        <span className="sc-awards-primary-metric">
          {getAwardPrimaryMetric(row)}
        </span>
      ),
    },
    {
      label: "Profile",
      render: (row) => (
        <span className="sc-awards-profile-line">
          {getAwardSecondaryLine(row)}
        </span>
      ),
    },
  ];

  const leaderRows = rows.filter((row) => safeInt(row.rank, 0) === 1).slice(0, 6);

  return (
    <div className="sc-awards-board">
      <section className="sc-awards-subtabs">
        <button
          type="button"
          className={awardView === AWARD_GROUPS.nhl ? "is-active" : ""}
          onClick={() => setAwardView(AWARD_GROUPS.nhl)}
        >
          <strong>NHL Awards</strong>
          <span>Official trophies only</span>
        </button>

        <button
          type="button"
          className={awardView === AWARD_GROUPS.custom ? "is-active" : ""}
          onClick={() => setAwardView(AWARD_GROUPS.custom)}
        >
          <strong>Franchise Awards</strong>
          <span>Custom analytics awards only</span>
        </button>
      </section>

      <section className="sc-awards-summary-strip">
        <div>
          <span>Awards</span>
          <strong>{summary.awardCount}</strong>
        </div>
        <div>
          <span>Candidates</span>
          <strong>{summary.candidateCount}</strong>
        </div>
        <div>
          <span>Leaders</span>
          <strong>{summary.leaderCount}</strong>
        </div>
        <div>
          <span>My Team Leaders</span>
          <strong>{summary.myTeamLeaderCount}</strong>
        </div>
      </section>

      <section className="sc-awards-main-grid">
        <Section
          eyebrow="Awards Watch"
          title={
            awardView === AWARD_GROUPS.nhl
              ? "Official NHL Award Races"
              : "Franchise Award Races"
          }
          right={<Pill>{rows.length} / 25 rows</Pill>}
        >
          <DataTable
            columns={columns}
            rows={rows}
            empty={
              awardView === AWARD_GROUPS.nhl
                ? "No official NHL award candidates found."
                : "No made-up award candidates found."
            }
          />
        </Section>

        <Section
          eyebrow="Current Leaders"
          title={awardView === AWARD_GROUPS.nhl ? "Trophy Leaders" : "Custom Award Leaders"}
        >
          <div className="sc-awards-leader-list">
            {leaderRows.length ? (
              leaderRows.map((row) => (
                <AwardLeaderCard key={`${row.award_key}-${row.player_id || row.team_id}`} row={row} />
              ))
            ) : (
              <div className="sc-empty">No leaders found for this award group.</div>
            )}
          </div>
        </Section>
      </section>

      <section className="sc-awards-rules-row">
        <Section
          eyebrow="Award Rules"
          title={awardView === AWARD_GROUPS.nhl ? "Official Criteria" : "Custom Criteria"}
        >
          <div className="sc-awards-rule-grid">
            {definitions.map((definition) => (
              <article key={definition.key} className="sc-awards-rule-card">
                <strong>{definition.shortLabel}</strong>
                <span>{definition.description}</span>
              </article>
            ))}
          </div>
        </Section>
      </section>
    </div>
  );
}

function AwardLeaderCard({ row }) {
  return (
    <article className={`sc-awards-leader-card ${row.award_group === AWARD_GROUPS.custom ? "is-custom" : ""}`}>
      {row.player_id ? (
        <PlayerHeadshot player={row} size="md" className="sc-leader-card-face__shot" style={{ "--size": "var(--scx-leader-face, 56px)" }} showFlag={false} preferPhoto />
      ) : row.team_id ? (
        <TeamLogoMark team={row} size="table" />
      ) : null}
      <div>
        <span>{row.award_short_label || row.award_label}</span>
        <strong>{row.name || row.team_id || row.team || "—"}</strong>
        <em>{getAwardSecondaryLine(row)}</em>
      </div>

      <b>{getAwardPrimaryMetric(row)}</b>
    </article>
  );
}

function buildAwardsRowsFromPayload(awardsWatch, teamId) {
  if (!awardsWatch || typeof awardsWatch !== "object") return [];

  const rows = [];

  Object.entries(awardsWatch).forEach(([awardKey, value]) => {
    const values =
      Array.isArray(value)
        ? value
        : value && typeof value === "object"
          ? [value]
          : [];

    values.forEach((row, index) => {
      const rawAwardLabel = pickString(
        row?.award_label,
        row?.award,
        row?.trophy,
        row?.name_of_award,
        awardKey
      );

      const definition =
        findStrictAwardDefinition(awardKey, rawAwardLabel) ||
        genericAwardDefinition(awardKey, rawAwardLabel, row);

      const normalized = normalizeAwardCandidateEntity(row, index, teamId, definition.type);

      rows.push({
        ...normalized,
        award_key: definition.key,
        award_group: definition.group,
        award_type: definition.type,
        award_label: definition.label.toUpperCase(),
        award_short_label: definition.shortLabel.toUpperCase(),
        official: row?.official !== false && definition.group !== "custom",
        watch_type: row?.watch_type || (definition.group === "custom" ? "custom_franchise_award" : "official_live_race"),
        ceremony_enabled: row?.ceremony_enabled,
        display_metric: row?.display_metric || definition.metric || "",
        calculation_quality: row?.calculation_quality || "full",
        eligibility_confidence: row?.eligibility_confidence,
        award_description: definition.description,
        award_subjective: Boolean(row?.award_subjective),
        rank: safeInt(firstPresent(row?.rank), index + 1),
        score: pickStat(
          row?.score,
          row?.award_score,
          row?.analytics_rating,
          normalized.analytics_rating,
          normalized.pts,
          normalized.points,
          0
        ),
        reason: pickString(
          row?.award_rationale,
          row?.reason,
          row?.explanation,
          definition.description
        ),
      });
    });
  });

  return dedupeAwardRows(rows)
    .sort((a, b) => {
      const awardCompare = String(a.award_label).localeCompare(String(b.award_label));
      if (awardCompare !== 0) return awardCompare;
      return safeInt(a.rank, 999) - safeInt(b.rank, 999);
    })
    .slice(0, 80);
}

function mergeAwardRows(backendRows, fallbackRows) {
  const merged = [...(backendRows || [])];
  const backendKeys = new Set(merged.map((row) => row.award_key));

  (fallbackRows || []).forEach((row) => {
    if (!backendKeys.has(row.award_key)) {
      merged.push({ ...row, estimated: true });
    }
  });

  return dedupeAwardRows(merged).sort((a, b) => {
    const groupCompare = String(a.award_group).localeCompare(String(b.award_group));
    if (groupCompare !== 0) return groupCompare;
    const awardCompare = String(a.award_label).localeCompare(String(b.award_label));
    if (awardCompare !== 0) return awardCompare;
    return safeInt(a.rank, 999) - safeInt(b.rank, 999);
  });
}

function normalizeAwardCandidateEntity(row, index, teamId, awardType) {
  if (awardType === "team") {
    return normalizeTeam(row, index);
  }

  if (awardType === "goalie") {
    return normalizeGoalie(row, index, teamId);
  }

  if (isGoalieRow(row)) {
    return normalizeGoalie(row, index, teamId);
  }

  return normalizeSkater(row, index, teamId);
}

function dedupeAwardRows(rows) {
  const seen = new Set();

  return (rows || []).filter((row) => {
    const entityId = pickString(
      row.player_id,
      row.team_id,
      row.id,
      row.name,
      row.player_name,
      "unknown"
    );

    const key = `${row.award_key}_${entityId}_${row.rank}`;

    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}
