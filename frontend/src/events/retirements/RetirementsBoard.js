import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import TeamLogoBadge from "../../components/ui/TeamLogoBadge";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { resolveFranchiseTeamLogo } from "../../utils/teamLogos";
import { NHL_TEAM_NAME_BY_ABBR } from "../../game/constants";
import { useGameUI } from "../../game/GameUIContext";
import RetirementTalk, { isRetirementDecision } from "./RetirementTalk";
import {
  fmtInt,
  fmtMillions,
  fmtSvPct,
  getCareerTotals,
  getRetireeAge,
  getRetireeName,
  getRetireeOverall,
  getRetireePosition,
  getRetireeTeam,
  isGoalieRetiree,
  isMinorLeagueRetiree,
  isUserTeamRetiree,
  normalizeRetireesPayload,
  retireeToHeadshotPlayer,
  tributeScore,
  trophySummary,
} from "./retirementHelpers";

function seasonLabel(franchiseState) {
  const y = franchiseState?.season_year || franchiseState?.seasonYear;
  return y ? `${y}–${String(Number(y) + 1).slice(-2)}` : "";
}

function teamLogoFor(row) {
  const name = String(getRetireeTeam(row) || "").replace(/\s*\((AHL|ECHL)\)\s*$/i, "");
  if (!name || /^(UFA|free agent|overseas)$/i.test(name)) return "";
  return resolveFranchiseTeamLogo(
    { team_abbrev: row?.team_abbrev || undefined, name, team_name: name, full_name: name },
    name
  );
}

function headshotPlayer(row) {
  return ensurePlayerHeadshotFields(retireeToHeadshotPlayer(row));
}

const POS_NAME = { C: "Centre", LW: "Left wing", RW: "Right wing", W: "Wing", F: "Forward", D: "Defence", LD: "Defence", RD: "Defence", G: "Goaltender" };

function posName(row) {
  const pos = getRetireePosition(row);
  return POS_NAME[pos] || pos;
}

// Only reasons that say something. "Calls it a career at 36" next to "age 36" does not.
const WHY = {
  injury_retirement: "Injuries",
  decline_retirement: "Slowing down",
  cup_win_walkaway: "Going out a champion",
  no_contract_retirement: "No contract offers",
  free_agent_walkaway: "Turned down contract offers",
  role_frustration_retirement: "Lost his spot in the lineup",
  morale_retirement: "Lost his love of the grind",
  family_retirement: "Family",
};

const TROPHY_NAME = [
  [/richard/i, "Rocket Richard"],
  [/hart/i, "Hart"],
  [/lindsay/i, "Ted Lindsay"],
  [/art ross/i, "Art Ross"],
  [/calder memorial/i, "Calder"],
  [/conn smythe/i, "Conn Smythe"],
  [/messier/i, "Messier Leadership"],
  [/norris/i, "Norris"],
  [/vezina/i, "Vezina"],
  [/selke/i, "Selke"],
  [/lady byng/i, "Lady Byng"],
  [/masterton/i, "Masterton"],
  [/clancy/i, "King Clancy"],
  [/jennings/i, "Jennings"],
];

function trophyName(name) {
  const hit = TROPHY_NAME.find(([re]) => re.test(name));
  return hit ? hit[1] : name;
}

function cupsAndTrophies(row) {
  const trophies = trophySummary(row);
  const cupsFromList = trophies.find((t) => /stanley cup/i.test(t.name));
  const cups = Math.max(Number(row?.cups_won) || 0, cupsFromList ? cupsFromList.n : 0);
  const rest = trophies.filter((t) => !/stanley cup/i.test(t.name));
  return { cups, rest };
}

const isUndecided = (row) => row?.confirmed === false;
const rowKey = (row) => String(row?.player_id || row?.id || getRetireeName(row));
const leagueOf = (row) => (/^(AHL|ECHL)$/i.test(row?.level || "") ? String(row.level).toUpperCase() : null);

/** "Nashville Predators", "Senators (AHL)", "Free agent". */
function teamName(row) {
  const team = String(getRetireeTeam(row) || "");
  return /^(UFA|FA)$/i.test(team) ? "Free agent" : team;
}

/** Clubs in order. The save mixes full names and codes ("Nashville Predators → NSH"), so codes become names. */
function clubPath(row) {
  const out = [];
  getCareerTotals(row).teams.forEach((raw) => {
    const code = String(raw).toUpperCase();
    const own = String(row?.team_abbrev || "").toUpperCase();
    const name = NHL_TEAM_NAME_BY_ABBR[code] || (code === own && !row?.level ? teamName(row) : raw);
    if (out[out.length - 1] !== name) out.push(name);
  });
  return out;
}

function careerFigures(row) {
  const c = getCareerTotals(row);
  if (isGoalieRetiree(row)) {
    return [
      { k: "Games", v: fmtInt(c.gp) },
      { k: "Wins", v: fmtInt(c.w) },
      { k: "Save %", v: fmtSvPct(c.sv_pct) },
      { k: "Shutouts", v: fmtInt(c.so) },
    ];
  }
  return [
    { k: "Games", v: fmtInt(c.gp) },
    { k: "Goals", v: fmtInt(c.g) },
    { k: "Assists", v: fmtInt(c.a) },
    { k: "Points", v: fmtInt(c.pts) },
  ];
}

function bestSeason(row) {
  const b = row?.best_season;
  if (!b || typeof b !== "object") return null;
  const team = NHL_TEAM_NAME_BY_ABBR[String(b.team || "").toUpperCase()] || b.team;
  return {
    line: isGoalieRetiree(row)
      ? `${fmtInt(b.w)} wins${b.sv_pct ? `, ${fmtSvPct(b.sv_pct)} save %` : ""}`
      : `${fmtInt(b.pts)} points (${fmtInt(b.g)} G, ${fmtInt(b.a)} A)`,
    where: [b.season, team].filter(Boolean).join(", "),
  };
}

function Face({ row }) {
  return (
    <span className="rtb-face">
      <PlayerHeadshot player={headshotPlayer(row)} size="lg" preferPhoto showFlag={false} />
    </span>
  );
}

function TeamLogo({ row, size = 30 }) {
  const logo = teamLogoFor(row);
  if (!logo) return null;
  return <TeamLogoBadge teamLogo={logo} teamName={teamName(row)} size={size} variant="watermark" className="rtb-logo" />;
}

/** What losing this player means for your club, in one line. */
function lossLine(row) {
  if (isUndecided(row)) return "Still deciding";
  const league = leagueOf(row);
  if (league) return `He was in the ${league}. Your NHL roster is not affected.`;
  const cap = fmtMillions(row?.cap_hit_removed);
  return cap ? `Frees ${cap} in cap space.` : "Leaves your NHL roster.";
}

function YourClub({ rows, talks, capFreed, onPick, onTalk, pickedKey }) {
  const lost = rows.filter((r) => !isUndecided(r));
  const talkIds = new Set(talks.map((d) => String(d.meta?.player_id || d.player_id || "")));
  const cards = [...rows.filter((r) => isUndecided(r) && !talkIds.has(rowKey(r))), ...lost];
  if (!cards.length && !talks.length) {
    return (
      <section className="rtb-club is-none" aria-label="Your club">
        <h2>Nobody from your club is retiring</h2>
      </section>
    );
  }
  return (
    <section className={`rtb-club${cards.length + talks.length > 2 ? " is-many" : ""}`} aria-label="Your club">
      <div className="rtb-club-head">
        <h2>
          {lost.length
            ? `Your club loses ${lost.length} player${lost.length === 1 ? "" : "s"}`
            : talks.length === 1
              ? "One of your players is deciding"
              : "Your players are still deciding"}
        </h2>
        {capFreed ? <p>{capFreed} in cap space opens up</p> : null}
      </div>
      <div className="rtb-club-list">
        {talks.map((d) => {
          const name = d.meta?.player_name || d.player_name || "Your veteran";
          return (
            <button key={d.id} type="button" className="rtb-loss is-talk" onClick={() => onTalk(d.id)}>
              <span className="rtb-loss-id">
                <b>{name}</b>
                <span>Might retire. You can change his mind.</span>
              </span>
              <span className="rtb-talk">Talk now</span>
            </button>
          );
        })}
        {cards.map((row) => (
          <button
            key={rowKey(row)}
            type="button"
            className={`rtb-loss${pickedKey === rowKey(row) ? " is-picked" : ""}`}
            aria-pressed={pickedKey === rowKey(row)}
            onClick={() => onPick(row)}
          >
            <Face row={row} />
            <span className="rtb-loss-id">
              <b>{getRetireeName(row)}</b>
              <span>{[posName(row), getRetireeAge(row) != null ? `age ${getRetireeAge(row)}` : null, `${getRetireeOverall(row) ?? "—"} overall`].filter(Boolean).join(", ")}</span>
              <span>{lossLine(row)}</span>
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}

function BigName({ row, picked, onPick }) {
  const c = getCareerTotals(row);
  const goalie = isGoalieRetiree(row);
  const { cups } = cupsAndTrophies(row);
  return (
    <button type="button" className={`rtb-big${picked ? " is-picked" : ""}`} aria-pressed={picked} onClick={() => onPick(row)}>
      <Face row={row} />
      <span className="rtb-big-id">
        <b>{getRetireeName(row)}</b>
        <span className="rtb-team">
          <TeamLogo row={row} />
          {teamName(row)}
        </span>
        <span className="rtb-big-nums">
          <strong>{goalie ? `${fmtInt(c.w)} wins` : `${fmtInt(c.pts)} points`}</strong>
          {cups ? <em>{cups === 1 ? "1 Stanley Cup" : `${cups} Stanley Cups`}</em> : null}
        </span>
      </span>
    </button>
  );
}

const COLUMNS = [
  { id: "name", label: "Player", get: (r) => getRetireeName(r), text: true },
  { id: "pos", label: "Pos", get: (r) => getRetireePosition(r), text: true, minor: true },
  { id: "age", label: "Age", get: (r) => getRetireeAge(r), minor: true },
  { id: "gp", label: "Games", get: (r) => getCareerTotals(r).gp },
  { id: "g", label: "Goals", get: (r) => (isGoalieRetiree(r) ? null : getCareerTotals(r).g), minor: true },
  { id: "a", label: "Assists", get: (r) => (isGoalieRetiree(r) ? null : getCareerTotals(r).a), minor: true },
  { id: "pts", label: "Points", get: (r) => (isGoalieRetiree(r) ? null : getCareerTotals(r).pts) },
  { id: "cups", label: "Cups", get: (r) => cupsAndTrophies(r).cups, minor: true, cls: "is-cups" },
  { id: "ovr", label: "Overall", get: (r) => getRetireeOverall(r) },
];

function sortRows(rows, { id, up }) {
  const col = COLUMNS.find((c) => c.id === id) || COLUMNS[0];
  return [...rows].sort((a, b) => {
    const x = col.get(a);
    const y = col.get(b);
    // Blanks always go last, whichever way the column is sorted.
    const gap = (x == null ? 1 : 0) - (y == null ? 1 : 0);
    if (gap) return gap;
    const diff = x == null ? 0 : col.text ? String(x).localeCompare(String(y)) : Number(x) - Number(y);
    return (up ? diff : -diff) || getRetireeName(a).localeCompare(getRetireeName(b));
  });
}

function RetireeTable({ rows, sort, onSort, onPick, pickedKey }) {
  return (
    <div className="rtb-table-wrap">
      <table className="rtb-table">
        <thead>
          <tr>
            {COLUMNS.map((c) => (
              <th
                key={c.id}
                scope="col"
                className={`${c.text ? "is-text" : ""}${c.minor ? " is-extra" : ""}${c.cls ? ` ${c.cls}` : ""}`}
                aria-sort={sort.id === c.id ? (sort.up ? "ascending" : "descending") : "none"}
              >
                <button type="button" className={sort.id === c.id ? "is-on" : ""} onClick={() => onSort(c)}>
                  {c.label}
                  {sort.id === c.id ? <i aria-hidden="true">{sort.up ? "▲" : "▼"}</i> : null}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const key = rowKey(row);
            const c = getCareerTotals(row);
            const goalie = isGoalieRetiree(row);
            const noCareer = !c.gp;
            const cups = cupsAndTrophies(row).cups;
            return (
              <tr key={key} className={pickedKey === key ? "is-picked" : ""} onClick={() => onPick(row)}>
                <td className="is-text">
                  <button type="button" className="rtb-row-name" aria-pressed={pickedKey === key}>
                    <Face row={row} />
                    <span>
                      <b>{getRetireeName(row)}</b>
                      <span>{teamName(row)}</span>
                    </span>
                  </button>
                </td>
                <td className="is-text is-extra">{getRetireePosition(row)}</td>
                <td className="is-extra">{getRetireeAge(row) ?? "—"}</td>
                <td>{noCareer ? "0" : fmtInt(c.gp)}</td>
                {goalie && !noCareer ? (
                  <>
                    <td className="is-goalie is-extra" colSpan={2}>
                      {fmtSvPct(c.sv_pct)} save %
                    </td>
                    <td className="is-goalie">{fmtInt(c.w)} wins</td>
                  </>
                ) : (
                  <>
                    <td className="is-extra">{noCareer ? "—" : fmtInt(c.g)}</td>
                    <td className="is-extra">{noCareer ? "—" : fmtInt(c.a)}</td>
                    <td>{noCareer ? "—" : fmtInt(c.pts)}</td>
                  </>
                )}
                <td className="is-extra is-cups">{cups || "—"}</td>
                <td>
                  <span className="rtb-ovr">{getRetireeOverall(row) ?? "—"}</span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Career({ row, isMine }) {
  const c = getCareerTotals(row);
  const { cups, rest } = cupsAndTrophies(row);
  const best = bestSeason(row);
  const clubs = clubPath(row);
  const overall = getRetireeOverall(row);
  const peak = Math.round(Number(row?.peak_overall));
  const why = WHY[row?.retirement_type];
  const years = c.first && c.last ? `${c.first.slice(0, 4)} to ${c.last.slice(0, 4)}` : null;
  const cap = isMine && !leagueOf(row) ? fmtMillions(row?.cap_hit_removed) : null;
  const seasons = c.seasons ? `${c.seasons} season${c.seasons === 1 ? "" : "s"}` : null;
  const captain = row?.captaincy_status === "captain" && !leagueOf(row);
  return (
    <>
      <header>
        <h2>{getRetireeName(row)}</h2>
        <p>{[isUndecided(row) ? "Still deciding" : null, posName(row), getRetireeAge(row) != null ? `age ${getRetireeAge(row)}` : null, captain ? "captain" : null].filter(Boolean).join(", ")}</p>
      </header>
      <div className="rtb-career-who">
        <Face row={row} />
        <div>
          <span className="rtb-team">
            <TeamLogo row={row} size={40} />
            {teamName(row)}
          </span>
          <span className="rtb-final">
            <strong>{overall ?? "—"}</strong> overall
          </span>
          {Number.isFinite(peak) && overall != null && peak > overall ? <span className="rtb-peak">Was {peak} at his best</span> : null}
        </div>
      </div>
      {cups || rest.length ? (
        <ul className="rtb-honours" aria-label="Honours">
          {cups ? <li className="is-cup">{cups === 1 ? "1 Stanley Cup" : `${cups} Stanley Cups`}</li> : null}
          {rest.map((t) => (
            <li key={t.name} title={t.name}>
              {trophyName(t.name)}
              {t.n > 1 ? ` ×${t.n}` : ""}
            </li>
          ))}
        </ul>
      ) : null}
      {c.gp ? (
        <section>
          <h3>{c.source === "nhl" ? "NHL career" : "Recorded in this save"}</h3>
          {seasons || years ? <p>{[seasons, years].filter(Boolean).join(", ")}</p> : null}
          <dl className="rtb-figs">
            {careerFigures(row).map((f) => (
              <div key={f.k}>
                <dd>{f.v}</dd>
                <dt>{f.k}</dt>
              </div>
            ))}
          </dl>
        </section>
      ) : (
        <section>
          <h3>NHL career</h3>
          <p>No NHL games on record.</p>
        </section>
      )}
      {best ? (
        <section>
          <h3>Best season</h3>
          <p>{best.line}</p>
          {best.where ? <p className="is-soft">{best.where}</p> : null}
        </section>
      ) : null}
      {clubs.length ? (
        <section>
          <h3>{clubs.length === 1 ? "Club" : "Clubs"}</h3>
          <p>{clubs.join(" → ")}</p>
        </section>
      ) : null}
      {why ? (
        <section>
          <h3>Why he is retiring</h3>
          <p>{why}</p>
        </section>
      ) : null}
      {cap ? (
        <section>
          <h3>What it does for you</h3>
          <p>Frees {cap} in cap space.</p>
        </section>
      ) : null}
    </>
  );
}

export default function RetirementsBoard({ franchiseState = {}, retirees = [], onContinue, onBack }) {
  const userTeamId = franchiseState?.user_team_id ?? franchiseState?.userTeamId ?? null;
  const all = useMemo(() => normalizeRetireesPayload(retirees), [retirees]);
  const { mergeFranchiseState } = useGameUI();
  // Veterans on your club who are weighing retirement: talk to each before moving on.
  const talks = useMemo(
    () => (Array.isArray(franchiseState?.pending_decisions) ? franchiseState.pending_decisions : []).filter(isRetirementDecision),
    [franchiseState?.pending_decisions]
  );
  const [talkId, setTalkId] = useState(null);
  const [talkOpen, setTalkOpen] = useState(false);
  const openedOnce = useRef(false);
  useEffect(() => {
    if (!openedOnce.current && talks.length) {
      openedOnce.current = true;
      setTalkId(talks[0].id);
      setTalkOpen(true);
    }
  }, [talks]);
  const activeTalk = talks.find((d) => d.id === talkId) || null;
  const [lastTalk, setLastTalk] = useState(null);
  useEffect(() => {
    if (activeTalk) setLastTalk(activeTalk);
  }, [activeTalk]);
  const openTalk = (id) => {
    setTalkId(id);
    setTalkOpen(true);
  };

  // Every retiree appears once: your club, then the biggest names, then the table.
  const { mine, big, nhl, minors } = useMemo(() => {
    const own = all.filter((r) => isUserTeamRetiree(r, userTeamId)).sort((a, b) => tributeScore(b) - tributeScore(a));
    const others = all.filter((r) => !own.includes(r));
    const league = others.filter((r) => !isMinorLeagueRetiree(r)).sort((a, b) => tributeScore(b) - tributeScore(a));
    return {
      mine: own.sort((a, b) => Number(isMinorLeagueRetiree(a)) - Number(isMinorLeagueRetiree(b))),
      big: league.slice(0, 3),
      nhl: league.slice(3),
      minors: others.filter((r) => isMinorLeagueRetiree(r)),
    };
  }, [all, userTeamId]);

  const groups = [
    { id: "nhl", label: big.length ? "Other NHL players" : "NHL players", rows: nhl },
    { id: "minors", label: "Minors and free agents", rows: minors },
  ].filter((g) => g.rows.length);
  const [groupId, setGroupId] = useState("nhl");
  const group = groups.find((g) => g.id === groupId) || groups[0] || null;
  const [sort, setSort] = useState({ id: "gp", up: false });
  const onSort = (col) => setSort((s) => (s.id === col.id ? { id: col.id, up: !s.up } : { id: col.id, up: Boolean(col.text) }));

  const [pickKey, setPickKey] = useState(null);
  const firstNhlLoss = mine.find((r) => !isMinorLeagueRetiree(r));
  const picked = all.find((r) => rowKey(r) === pickKey) || firstNhlLoss || big[0] || mine[0] || group?.rows[0] || null;
  const pickedKey = picked ? rowKey(picked) : null;
  const careerRef = useRef(null);
  const onPick = useCallback((row) => {
    setPickKey(rowKey(row));
    const panel = careerRef.current;
    if (!panel) return;
    panel.scrollTop = 0;
    // On phones the career panel sits above the list, so bring it into view.
    if (window.matchMedia?.("(max-width: 1180px)").matches) panel.scrollIntoView({ block: "start" });
  }, []);

  const capFreed = fmtMillions(retirees && !Array.isArray(retirees) ? retirees?.summary?.cap_freed_user : null);
  const lastName = (d) => String(d.player_name || d.meta?.player_name || "your veteran").split(" ").slice(-1)[0];

  return (
    <section className="ret2-root rtb-root">
      <header className="ret2-head">
        <button type="button" className="ret2-back" onClick={onBack}>
          ← Back
        </button>
        <h1 className="ret2-heading">Retirements</h1>
        {seasonLabel(franchiseState) ? <span className="ret2-sub">{seasonLabel(franchiseState)} offseason</span> : null}
      </header>

      {!all.length && !talks.length ? (
        <p className="rtb-empty">Nobody retired this year.</p>
      ) : (
        <main className={`rtb-main${picked ? "" : " is-single"}`}>
          <div className="rtb-left">
            <YourClub
              rows={mine}
              talks={talks}
              capFreed={capFreed}
              onPick={onPick}
              onTalk={openTalk}
              pickedKey={pickedKey}
            />

            {big.length ? (
              <section className="rtb-bigs" aria-label="Biggest names retiring">
                <h2>{big.length === 1 ? "Biggest name retiring" : "Biggest names retiring"}</h2>
                <div>
                  {big.map((row) => (
                    <BigName key={rowKey(row)} row={row} picked={pickedKey === rowKey(row)} onPick={onPick} />
                  ))}
                </div>
              </section>
            ) : null}

            {group ? (
              <section className="rtb-list" aria-label={group.label}>
                <div className="rtb-tabs" role="tablist" aria-label="Which players to list">
                  {groups.map((g) => (
                    <button
                      key={g.id}
                      type="button"
                      role="tab"
                      aria-selected={g.id === group.id}
                      className={g.id === group.id ? "is-on" : ""}
                      onClick={() => setGroupId(g.id)}
                    >
                      {g.label} <span>{g.rows.length}</span>
                    </button>
                  ))}
                </div>
                <RetireeTable key={group.id} rows={sortRows(group.rows, sort)} sort={sort} onSort={onSort} onPick={onPick} pickedKey={pickedKey} />
              </section>
            ) : null}
          </div>

          {picked ? (
            <aside className="rtb-career" ref={careerRef} aria-label={`${getRetireeName(picked)}, career`} aria-live="polite">
              <Career row={picked} isMine={isUserTeamRetiree(picked, userTeamId)} />
            </aside>
          ) : null}
        </main>
      )}

      <footer className="rtb-foot">
        {talks.length ? (
          <button type="button" className="ret2-go" onClick={() => openTalk(talks[0].id)}>
            Talk to {lastName(talks[0])} to continue
          </button>
        ) : (
          <button type="button" className="ret2-go" onClick={onContinue}>
            Continue to Board of Governors
          </button>
        )}
      </footer>
      {talkOpen && (activeTalk || lastTalk) ? (
        <RetirementTalk
          key={(activeTalk || lastTalk).id}
          decision={activeTalk || lastTalk}
          talks={franchiseState?.retirement_talks || {}}
          franchiseState={franchiseState}
          mergeFranchiseState={mergeFranchiseState}
          onClose={() => {
            setTalkOpen(false);
            setLastTalk(null);
            const next = talks.find((d) => d.id !== talkId);
            if (next) {
              setTalkId(next.id);
              setTalkOpen(true);
            }
          }}
        />
      ) : null}
    </section>
  );
}
