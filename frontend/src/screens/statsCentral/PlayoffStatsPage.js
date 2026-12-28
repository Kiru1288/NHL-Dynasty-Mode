import React, { useEffect, useMemo, useState } from "react";
import { api } from "../../services/api";
import { getBoxScore } from "../../services/franchiseService";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { BoxScoreModal } from "../../components/dossier/ProspectVisuals";
import { TeamLogo, longDate } from "../../components/kit";
import { DataTable, statColumn, useLocalSort } from "./table";
import "./PlayoffStatsPage.css";

const clock = (s) => (s == null ? null : `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`);
const signed = (v, d = 0) => (v == null ? null : `${v > 0 ? "+" : ""}${Number(v).toFixed(d)}`);
const fixed = (v, d) => (v == null ? null : Number(v).toFixed(d));
const pct = (v) => (v == null ? null : `${Number(v).toFixed(1)}%`);
const save = (v) => (v == null ? null : Number(v).toFixed(3).replace(/^0/, ""));
const ROUNDS = ["", "First round", "Second round", "Conference finals", "Stanley Cup Final"];

/** key, heading, plain meaning, format. */
const COLUMNS = {
  skaters: {
    totals: [["gp", "GP", "Games played"], ["g", "G", "Goals"], ["a", "A", "Assists"], ["pts", "PTS", "Points", null, true], ["plus_minus", "+/-", "Goal difference on the ice", (v) => signed(v)], ["ppgp", "P/GP", "Points per game", (v) => fixed(v, 2)], ["sog", "SOG", "Shots on goal"], ["sh_pct", "SH%", "Shooting percentage", pct], ["ppp", "PPP", "Power-play points"], ["gwg", "GWG", "Game winners"], ["hit", "HIT", "Hits"], ["blk", "BLK", "Blocks"], ["pim", "PIM", "Penalty minutes"], ["toi_gp", "TOI", "Ice time per game", clock]],
    analytics: [["gp", "GP", "Games played"], ["p60", "PTS/60", "Points per 60 minutes", (v) => fixed(v, 2), true], ["ev60", "EV PTS/60", "Even-strength points per 60", (v) => fixed(v, 2)], ["g60", "G/60", "Goals per 60", (v) => fixed(v, 2)], ["ixg", "xG", "Expected goals from the chances created", (v) => fixed(v, 1)], ["gax", "G over xG", "Goals above what the chances were worth", (v) => signed(v, 1)], ["cf_pct", "SHOT SHARE", "Team's share of shot attempts when on the ice", pct], ["sog60", "SOG/60", "Shots per 60", (v) => fixed(v, 1)], ["fo_pct", "FO%", "Faceoffs won", pct], ["tkgv", "TK-GV", "Takeaways minus giveaways", (v) => signed(v)], ["hit60", "HIT/60", "Hits per 60", (v) => fixed(v, 1)], ["blk60", "BLK/60", "Blocks per 60", (v) => fixed(v, 1)]],
    compare: [["ppgp", "P/GP", "Points per game", (v) => fixed(v, 2), 2], ["g60", "G/60", "Goals per 60", (v) => fixed(v, 2), 2], ["sh_pct", "SH%", "Shooting percentage", pct, 1], ["toi_gp", "TOI", "Ice time per game", clock, "clock"]],
  },
  goalies: {
    totals: [["gp", "GP", "Games played"], ["w", "W", "Wins", null, true], ["l", "L", "Losses"], ["sv_pct", "SV%", "Save percentage", save], ["gaa", "GAA", "Goals against per 60", (v) => fixed(v, 2)], ["so", "SO", "Shutouts"], ["sa", "SA", "Shots faced"], ["saves", "SV", "Saves"], ["ga", "GA", "Goals allowed"]],
    analytics: [["gp", "GP", "Games played"], ["gsaa", "SAVED OVER AVG", "Goals stopped beyond an average goalie", (v) => signed(v, 1), true], ["gsaa60", "SAVED/60", "The same, per 60 minutes", (v) => signed(v, 2)], ["qs_pct", "QUALITY STARTS", "Starts good enough to win", pct], ["win_pct", "WIN%", "Share of games won", pct], ["sa60", "SA/60", "Shots faced per 60", (v) => fixed(v, 1)]],
    compare: [["sv_pct", "SV%", "Save percentage", save, 3], ["gaa", "GAA", "Goals against per 60", (v) => fixed(v, 2), -2], ["qs_pct", "QUALITY STARTS", "Starts good enough to win", pct, 1], ["win_pct", "WIN%", "Share of games won", pct, 1]],
  },
  teams: {
    totals: [["gp", "GP", "Games played"], ["w", "W", "Wins", null, true], ["l", "L", "Losses"], ["gf", "GF", "Goals for"], ["ga", "GA", "Goals against"], ["diff", "DIFF", "Goal difference", (v) => signed(v)], ["pp_pct", "PP%", "Power play", pct], ["pk_pct", "PK%", "Penalty kill", pct], ["hit_gp", "HIT/GP", "Hits per game", (v) => fixed(v, 1)], ["blk_gp", "BLK/GP", "Blocks per game", (v) => fixed(v, 1)]],
    analytics: [["gp", "GP", "Games played"], ["xgf_pct", "xG SHARE", "Share of the good chances", pct, true], ["cf_pct", "SHOT SHARE", "Share of all shot attempts", pct], ["gf_gp", "GF/GP", "Goals for per game", (v) => fixed(v, 2)], ["ga_gp", "GA/GP", "Goals against per game", (v) => fixed(v, 2)], ["sog_gp", "SOG/GP", "Shots per game", (v) => fixed(v, 1)]],
    compare: [["gf_gp", "GF/GP", "Goals for per game", (v) => fixed(v, 2), 2], ["ga_gp", "GA/GP", "Goals against per game", (v) => fixed(v, 2), -2], ["pp_pct", "PP%", "Power play", pct, 1], ["pk_pct", "PK%", "Penalty kill", pct, 1], ["xgf_pct", "xG SHARE", "Share of the good chances", pct, 1]],
  },
};
const FIRST_SORT = { skaters: { totals: "pts", analytics: "p60", compare: "ppgp_d" }, goalies: { totals: "w", analytics: "gsaa", compare: "sv_pct_d" }, teams: { totals: "w", analytics: "xgf_pct", compare: "gf_gp_d" } };

/** How far a number moved from the regular season. Green is better, whichever way that points. */
function Shift({ d, kind }) {
  if (d == null) return <span className="po-shift">–</span>;
  const low = typeof kind === "number" && kind < 0;
  const digits = kind === "clock" ? 0 : Math.abs(kind);
  if (Math.abs(d) < (kind === "clock" ? 10 : 0.5 / 10 ** digits)) return <span className="po-shift">Same</span>;
  const text = kind === "clock" ? `${d > 0 ? "+" : "-"}${clock(Math.abs(d))}` : digits === 3 ? `${d > 0 ? "+" : "-"}${save(Math.abs(d))}` : signed(d, digits);
  return <span className={`po-shift ${d > 0 !== low ? "is-up" : "is-down"}`}>{text}</span>;
}

function Leader({ title, row, value, note, onOpen }) {
  if (!row) return null;
  return (
    <button type="button" className="po-leader" onClick={() => onOpen(row)}>
      <span className="po-leader__face"><PlayerHeadshot player={{ ...row.face, id: row.player_id, player_id: row.player_id, name: row.name, position: row.pos }} size="md" showFlag={false} /></span>
      <span className="po-leader__text"><small>{title}</small><b>{row.name}</b><small>{row.team.abbr}, {note}</small></span>
      <strong>{value}</strong>
    </button>
  );
}

function Bracket({ series, userTeam, champion, openGame }) {
  const [open, setOpen] = useState("");
  const rounds = [1, 2, 3, 4].map((r) => series.filter((s) => s.round === r)).filter((l) => l.length);
  return (
    <div className="dk po-rounds">
      {champion ? <p className="po-champ"><TeamLogo team={champion} /> <b>{champion.name}</b> won the Stanley Cup</p> : null}
      {rounds.map((list) => (
        <section key={list[0].round}>
          <h3>{ROUNDS[list[0].round]}</h3>
          <div className="po-round">
            {list.map((s) => {
              const key = `${s.round}-${s.a.id}`;
              const mine = [s.a.id, s.b.id].includes(userTeam);
              return (
                <article key={key} className={`po-series${mine ? " is-mine" : ""}`}>
                  <button type="button" onClick={() => setOpen(open === key ? "" : key)} aria-expanded={open === key}>
                    {[["a", s.wins_a, s.wins_b], ["b", s.wins_b, s.wins_a]].map(([k, w, l]) => (
                      <span key={k} className={w >= 4 ? "is-win" : l >= 4 ? "is-out" : ""}><TeamLogo team={s[k]} /><b>{s[k].abbr}</b><strong>{w}</strong></span>
                    ))}
                  </button>
                  {open === key ? (
                    <ol>
                      {s.games.map((g, i) => (
                        <li key={g.id}><button type="button" onClick={() => openGame(g.id)}>
                          <span>Game {i + 1}</span><b>{s.a.abbr} {g.a}, {s.b.abbr} {g.b}{g.ot ? " OT" : ""}</b><small>{longDate(g.date)}</small>
                        </button></li>
                      ))}
                    </ol>
                  ) : null}
                </article>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}

function StatTable({ kind, view, rows, userTeam, onOpen }) {
  const sort = useLocalSort(FIRST_SORT[kind][view]);
  const specs = COLUMNS[kind][view];
  const compare = view === "compare";
  const list = useMemo(() => rows.filter((r) => !compare || r.regular).map((r) => {
    const out = { ...r, id: r.player_id || r.team.id, name: r.name || r.team.name };
    if (compare) specs.forEach(([k]) => {
      out[`${k}_r`] = r.regular[k];
      out[`${k}_d`] = r[k] == null || r.regular[k] == null ? null : r[k] - r.regular[k];
    });
    return out;
  }), [rows, compare, specs]);
  const sorted = sort.sortRows(list);
  const place = new Map(sorted.map((r, i) => [r.id, i + 1]));
  const name = statColumn(kind === "teams" ? "Team" : "Player", "name", {
    left: true, className: "is-player-col", sort,
    render: (r) => <span className="po-name"><TeamLogo team={r.team} /><b>{r.name}</b>{kind === "teams" ? null : <small>{r.pos}</small>}</span>,
  });
  const cols = compare
    ? specs.flatMap(([k, label, why, f, step]) => [
      statColumn(`${label} season`, `${k}_r`, { sort, description: `${why}, regular season`, render: (r) => f(r[`${k}_r`]) ?? "–" }),
      statColumn("Playoffs", k, { sort, description: `${why}, playoffs`, className: "is-key-col", render: (r) => f(r[k]) ?? "–" }),
      statColumn("Change", `${k}_d`, { sort, description: "Playoffs against regular season", render: (r) => <Shift d={r[`${k}_d`]} kind={step} /> }),
    ])
    : specs.map(([k, label, why, f, main]) => statColumn(label, k, { sort, description: why, className: main ? "is-key-col" : undefined, render: (r) => (f ? f(r[k]) : r[k]) ?? "–" }));
  return (
    <DataTable
      columns={[{ label: "#", key: "rank", className: "is-rank-col", render: (r) => place.get(r.id) }, name, ...cols]}
      rows={sorted}
      sortKey={sort.sort.key}
      sortDir={sort.sort.dir}
      density="compact"
      tableClassName="scp-table"
      getRowId={(r) => r.id}
      rowClassName={(r) => (r.team.id === userTeam ? "is-user-team" : "")}
      onRowClick={(r) => r.player_id && onOpen(r)}
      empty="Nobody matches. Clear a filter to see more."
    />
  );
}

export function PlayoffStatsPage({ Dossier }) {
  const [year, setYear] = useState(0);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [kind, setKind] = useState("skaters");
  const [view, setView] = useState("totals");
  const [pos, setPos] = useState("all");
  const [club, setClub] = useState("");
  const [query, setQuery] = useState("");
  const [player, setPlayer] = useState(null);
  const [game, setGame] = useState("");
  useEffect(() => {
    let live = true;
    api.get("/api/franchise/playoffs/board", { params: { year: year || undefined } })
      .then(({ data: d }) => { if (live) { setData(d); setError(""); } })
      .catch(() => live && setError("Playoff stats did not load. Open this page again to retry."));
    return () => { live = false; };
  }, [year]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (data?.[kind] || []).filter((r) =>
      (!club || r.team.id === club) &&
      (kind !== "skaters" || pos === "all" || (pos === "D") === /D/.test(r.pos)) &&
      (!q || String(r.name || r.team.name).toLowerCase().includes(q)));
  }, [data, kind, club, pos, query]);

  const has = Boolean(data?.years?.length);
  const jump = useMemo(() => (data?.skaters || [])
    .filter((r) => r.gp >= 10 && r.regular?.gp >= 20)
    .reduce((best, r) => (!best || r.ppgp - r.regular.ppgp > best.ppgp - best.regular.ppgp ? r : best), null), [data]);
  const goalie = (data?.goalies || []).filter((r) => r.gp >= 4).sort((a, b) => b.gsaa - a.gsaa)[0];
  const scorer = [...(data?.skaters || [])].sort((a, b) => b.g - a.g || b.pts - a.pts)[0];

  const title = data?.champion ? `${data.label} playoffs` : has ? `${data.label} playoffs so far` : "Playoffs";

  return (
    <div className="scp po-page">
      {has ? (
        <div className="scp-bar">
          <div className="scp-seg" role="group" aria-label="Playoff stats for">
            {[["skaters", "Skaters"], ["goalies", "Goalies"], ["teams", "Teams"], ["bracket", "Bracket"]].map(([id, label]) => (
              <button key={id} type="button" className={kind === id ? "is-on" : ""} aria-pressed={kind === id} onClick={() => { setKind(id); setQuery(""); }}>{label}</button>
            ))}
          </div>
          {kind === "bracket" ? null : (
            <nav className="scp-views" aria-label="Playoff numbers">
              {[["totals", "Totals"], ["analytics", "Analytics"], ["compare", "Playoffs against regular season"]].map(([id, label]) => (
                <button key={id} type="button" className={view === id ? "is-on" : ""} aria-current={view === id ? "page" : undefined} onClick={() => setView(id)}>{label}</button>
              ))}
            </nav>
          )}
        </div>
      ) : null}
      <div className="scp-body">
        <div className="scp-head">
          <h2>{title}</h2>
          <p>{data?.champion ? `${data.champion.name} won the Cup` : has ? "No champion yet" : ""}</p>
          {has ? (
            <div className="scp-filters">
              {data.years.length > 1 ? <select aria-label="Year" value={data.year} onChange={(e) => setYear(Number(e.target.value))}>{data.years.map((y) => <option key={y.year} value={y.year}>{y.label}</option>)}</select> : null}
              {kind === "skaters" ? <select aria-label="Position" value={pos} onChange={(e) => setPos(e.target.value)}><option value="all">All positions</option><option value="F">Forwards</option><option value="D">Defence</option></select> : null}
              {kind === "skaters" || kind === "goalies" ? <select aria-label="Club" value={club} onChange={(e) => setClub(e.target.value)}><option value="">All clubs</option>{data.teams.map((t) => <option key={t.team.id} value={t.team.id}>{t.team.name}</option>)}</select> : null}
              {kind === "skaters" || kind === "goalies" ? <input type="search" placeholder="Find a player" aria-label="Find a player" value={query} onChange={(e) => setQuery(e.target.value)} /> : null}
            </div>
          ) : null}
        </div>
        {error ? <p className="dk po-none">{error}</p> : !data ? <p className="dk po-none">Loading playoff stats</p> : null}
        {data && !has ? <p className="dk po-none">No playoff games yet. Every line shows up here once the first round starts, and stays after the Cup is won.</p> : null}
        {has && (kind === "skaters" || kind === "goalies") && !query && !club ? (
          <div className="dk po-leaders">
            <Leader title="Most points" row={data.skaters[0]} value={data.skaters[0]?.pts} note={`${data.skaters[0]?.g} G, ${data.skaters[0]?.a} A`} onOpen={setPlayer} />
            <Leader title="Most goals" row={scorer} value={scorer?.g} note={`${scorer?.gp} games`} onOpen={setPlayer} />
            <Leader title="Best goalie" row={goalie} value={save(goalie?.sv_pct)} note={`${goalie?.w} wins`} onOpen={setPlayer} />
            <Leader title="Biggest jump" row={jump} value={signed(jump ? jump.ppgp - jump.regular.ppgp : null, 2)} note="points a game" onOpen={setPlayer} />
          </div>
        ) : null}
        {has && kind === "bracket" ? <Bracket series={data.series} userTeam={data.user_team_id} champion={data.champion} openGame={setGame} /> : null}
        {has && kind !== "bracket" ? <StatTable key={`${kind}-${view}`} kind={kind} view={view} rows={rows} userTeam={data.user_team_id} onOpen={setPlayer} /> : null}
      </div>
      {player ? <Dossier player={{ ...player, id: player.player_id }} onClose={() => setPlayer(null)} /> : null}
      {game ? <BoxScoreModal gameId={game} fetchBox={getBoxScore} onClose={() => setGame("")} /> : null}
    </div>
  );
}
