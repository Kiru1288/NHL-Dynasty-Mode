import React, { useCallback, useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { EventMediaBar } from "../../components/franchise/social/PlayerSocial";
import { Rating, Tabs } from "../../components/kit";
import { getWjcArchive } from "../../services/franchiseService";
import { wjcFlagUrl } from "../../utils/countryFlags";
import { asArray, normalizeWjcFields, resolveWorldJuniorsPayload } from "./wjcPayload";
import "./WorldJuniors.css";

/**
 * The World Juniors on one screen: live, finished, or any past year.
 * Top: what matters now (medals, or today's games). Below: one tab at a time.
 */
const DATES = ["Dec 26", "Dec 27", "Dec 28", "Dec 29", "Dec 30", "Dec 31", "Jan 1", "Jan 2", "Jan 3", "Jan 4", "Jan 5"];
const n = (v) => Number(v) || 0;
const played = (g) => g?.home_goals != null && g?.away_goals != null;
const extra = (g) => (g.shootout || g.decided === "SO" ? "SO" : g.overtime || g.decided === "OT" ? "OT" : "");
const winnerOf = (g) => (played(g) ? (n(g.home_goals) > n(g.away_goals) ? g.home : g.away) : "");
const sv = (v) => (v == null ? "–" : `.${String(Math.round(Number(v) * 1000)).padStart(3, "0")}`);
const signed = (v) => (n(v) > 0 ? `+${n(v)}` : `${n(v)}`);
const plural = (v, word) => `${n(v)} ${word}${n(v) === 1 ? "" : "s"}`;
const isD = (p) => /D/.test(String(p.position || ""));
const DRAFT = { draft_eligible: "Draft eligible", drafted_user: "Your prospect", drafted_nhl: "Drafted" };

function Flag({ code }) {
  return code ? <img className="wj-flag" src={wjcFlagUrl(code, 64)} alt="" loading="lazy" /> : <i className="wj-flag" />;
}

function gamesOf(p) {
  const po = p.playoffs || {};
  const byKey = new Map();
  [...asArray(p.upcoming_groups), ...asArray(p.upcoming_playoffs), ...asArray(p.round_robin_games), ...asArray(po.quarterfinals),
    ...asArray(po.semifinals), po.relegation, po.bronze, po.gold, ...asArray(p.all_games)]
    .filter((g) => g && g.home && g.away)
    .forEach((g) => byKey.set(`${g.game_day}-${g.home}-${g.away}`, g));
  return [...byKey.values()].sort((a, b) => n(a.game_day) - n(b.game_day));
}

/** One matchup. Winner in ink on yellow, loser faded. */
function Match({ game, title, nameOf, onOpen, big = false }) {
  const done = played(game);
  const won = winnerOf(game);
  const side = (s) => (
    <span className={done ? (game[s] === won ? "is-won" : "is-lost") : ""}>
      <Flag code={game?.[s]} /><b>{game?.[s] ? nameOf(game[s]) : "To be decided"}</b><strong>{done ? n(game[`${s}_goals`]) : ""}</strong>
    </span>
  );
  return (
    <button type="button" className={`wj-match${big ? " is-big" : ""}`} disabled={!done} onClick={() => onOpen(game)}>
      {title ? <em>{title}</em> : null}
      {side("home")}{side("away")}
      <small>{done ? `Final${extra(game) ? ` in ${extra(game) === "OT" ? "overtime" : "a shootout"}` : ""}` : game?.start_time ? `${DATES[n(game.game_day) - 1] || ""}, ${game.start_time}` : "Not played yet"}</small>
    </button>
  );
}

function Bracket({ p, nameOf, onOpen }) {
  const po = p.playoffs || {};
  const soon = asArray(p.upcoming_playoffs);
  const find = (re) => soon.filter((g) => re.test(String(g.round || "")));
  const semis = asArray(po.semifinals).length ? asArray(po.semifinals) : find(/semi/i);
  const pool = asArray(po.quarterfinals).length ? asArray(po.quarterfinals) : find(/quarter/i);
  // Each quarterfinal sits beside the semifinal its winner went to.
  const quarters = [];
  semis.forEach((s) => [s.home, s.away].forEach((c) => {
    const q = pool.find((g) => winnerOf(g) === c);
    if (q) quarters.push(q);
  }));
  pool.forEach((q) => { if (!quarters.includes(q)) quarters.push(q); });
  while (quarters.length < 4) quarters.push(null);
  const gold = po.gold || find(/gold/i)[0];
  const bronze = po.bronze || find(/bronze/i)[0];
  const releg = po.relegation || find(/releg/i)[0];
  const m = (game, title, big) => <Match game={game} title={title} nameOf={nameOf} onOpen={onOpen} big={big} />;
  return (
    <>
      <div className="wj-bracket">
        <section><h3>Quarterfinals</h3><div>{quarters.slice(0, 4).map((g, i) => <React.Fragment key={i}>{m(g)}</React.Fragment>)}</div></section>
        <section><h3>Semifinals</h3><div>{[0, 1].map((i) => <React.Fragment key={i}>{m(semis[i])}</React.Fragment>)}</div></section>
        <section className="is-final"><h3>Gold medal game</h3><div>{m(gold, "", true)}</div></section>
      </div>
      <div className="wj-two">
        <section><h3>Bronze medal game</h3>{m(bronze)}</section>
        <section><h3>Relegation game</h3>{m(releg)}<p className="dk-soft">The loser drops out of next year’s tournament.</p></section>
      </div>
    </>
  );
}

function Groups({ p, nameOf }) {
  const names = Object.keys(p.groups || {});
  const table = (g) => {
    const rows = asArray(p.standings).filter((r) => String(r.group || "") === g).sort((a, b) => n(a.place) - n(b.place));
    const list = rows.length ? rows : asArray(p.groups[g]).map((code) => ({ code }));
    return (
      <section key={g}>
        <h3>Group {g}</h3>
        <div className="dk-scroll"><table className="dk-table">
          <thead><tr><th>Team</th><th>GP</th><th>W</th><th>OTW</th><th>OTL</th><th>L</th><th>Goals</th><th>PTS</th></tr></thead>
          <tbody>{list.map((r, i) => (
            <tr key={r.code} className={i === 4 ? "is-cut" : ""}>
              <td><Flag code={r.code} />{nameOf(r.code)}</td><td>{n(r.gp)}</td><td>{n(r.w)}</td><td>{n(r.otw)}</td><td>{n(r.otl)}</td><td>{n(r.l)}</td><td>{n(r.gf)}-{n(r.ga)}</td><td><b>{n(r.pts)}</b></td>
            </tr>
          ))}</tbody>
        </table></div>
      </section>
    );
  };
  if (!names.length) return <p className="dk-none">The groups are drawn before the tournament starts.</p>;
  return <><p className="wj-lead">Top four in each group reach the quarterfinals. The two last-place teams play to stay up.</p><div className="wj-two">{names.map(table)}</div></>;
}

function Results({ games, nameOf, labels, onOpen, codes }) {
  const [code, setCode] = useState("");
  const list = games.filter((g) => !code || g.home === code || g.away === code);
  const days = [...new Set(list.map((g) => n(g.game_day)))];
  return (
    <>
      <select aria-label="Team" value={code} onChange={(e) => setCode(e.target.value)}>
        <option value="">Every team</option>{codes.map((c) => <option key={c} value={c}>{nameOf(c)}</option>)}
      </select>
      {days.map((d) => (
        <section key={d} className="wj-day">
          <h3>{DATES[d - 1] || `Day ${d}`}<small>{labels?.[d] || ""}</small></h3>
          <div className="wj-games">{list.filter((g) => n(g.game_day) === d).map((g) => (
            <Match key={`${g.home}${g.away}`} game={g} title={g.is_playoff ? g.round : g.group ? `Group ${g.group}` : ""} nameOf={nameOf} onOpen={onOpen} />
          ))}</div>
        </section>
      ))}
      {!list.length ? <p className="dk-none">No games yet.</p> : null}
    </>
  );
}

function RosterTable({ title, rows, goalies, onPlayer }) {
  if (!rows.length) return null;
  return (
    <section>
      <h3>{title}</h3>
      <div className="dk-scroll"><table className="dk-table">
        <thead><tr><th>Player</th><th>Age</th><th>OVR</th><th>GP</th>{goalies ? <><th>W</th><th>SV%</th></> : <><th>G</th><th>A</th><th>PTS</th><th>+/-</th></>}</tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.player_id} className={r.is_user_prospect ? "is-mine" : ""}>
            <td><button type="button" className="wj-name" onClick={() => onPlayer(r)}>{r.name}{r.captain ? " (C)" : ""}</button>
              <small>{[r.position, r.is_user_prospect ? "Your prospect" : r.rights ? `${r.rights} prospect` : r.draft === "draft_eligible" ? "Draft eligible" : "", r.injured ? "Hurt" : ""].filter(Boolean).join(", ")}</small></td>
            <td>{r.age ?? "–"}</td><td>{n(r.ovr) || "–"}</td><td>{n(r.gp)}</td>
            {goalies ? <><td>{n(r.w)}</td><td>{sv(r.sv_pct)}</td></> : <><td>{n(r.g)}</td><td>{n(r.a)}</td><td><b>{n(r.pts)}</b></td><td>{signed(r.plus_minus)}</td></>}
          </tr>
        ))}</tbody>
      </table></div>
    </section>
  );
}

function Teams({ p, code, setCode, codes, games, nameOf, onOpen, onPlayer }) {
  const rows = asArray(p.rosters?.[code]?.players).map((r) => ({ ...r, wjc_country: code }));
  const place = asArray(p.final_ranking).find((r) => r.code === code)?.place;
  const mine = games.filter((g) => g.home === code || g.away === code);
  const points = (a, b) => n(b.pts) - n(a.pts) || n(b.ovr) - n(a.ovr);
  return (
    <>
      <div className="wj-nations">{codes.map((c) => (
        <button key={c} type="button" className={c === code ? "is-on" : ""} aria-pressed={c === code} onClick={() => setCode(c)}><Flag code={c} />{nameOf(c)}</button>
      ))}</div>
      <header className="wj-teamhead"><Flag code={code} /><h2>{nameOf(code)}</h2>{place ? <p>Finished {place}{["st", "nd", "rd"][place - 1] || "th"}</p> : null}</header>
      {mine.length ? <div className="wj-games">{mine.map((g) => <Match key={`${g.game_day}${g.home}`} game={g} title={g.is_playoff ? g.round : `Group ${g.group}`} nameOf={nameOf} onOpen={onOpen} />)}</div> : null}
      {rows.length ? (
        <div className="wj-two is-roster">
          <RosterTable title="Forwards" rows={rows.filter((r) => r.position !== "G" && !isD(r)).sort(points)} onPlayer={onPlayer} />
          <div>
            <RosterTable title="Defence" rows={rows.filter(isD).sort(points)} onPlayer={onPlayer} />
            <RosterTable title="Goalies" goalies rows={rows.filter((r) => r.position === "G").sort((a, b) => n(b.gp) - n(a.gp))} onPlayer={onPlayer} />
          </div>
        </div>
      ) : <p className="dk-none">Rosters are named just before the tournament.</p>}
    </>
  );
}

function Players({ people, nameOf, codes, onPlayer, watched }) {
  const [who, setWho] = useState("skaters");
  const [code, setCode] = useState("");
  const [sort, setSort] = useState("pts");
  const goalies = who === "goalies";
  const key = goalies ? "sv_pct" : sort;
  const rows = people
    .filter((r) => (!code || r.wjc_country === code) && (goalies ? r.position === "G" && n(r.gp) > 0 : who === "watch" ? watched.has(String(r.player_id))
      : r.position !== "G" && n(r.gp) > 0 && (who !== "draft" || r.draft === "draft_eligible")))
    .sort((a, b) => n(b[key]) - n(a[key]) || n(b.pts) - n(a.pts) || n(b.g) - n(a.g))
    .slice(0, 60);
  return (
    <>
      <div className="wj-filters">
        <Tabs label="Players" value={who} onChange={setWho} items={[["skaters", "Skaters"], ["goalies", "Goalies"], ["draft", "Draft eligible"], ["watch", "Watching"]]} />
        <select aria-label="Team" value={code} onChange={(e) => setCode(e.target.value)}><option value="">Every team</option>{codes.map((c) => <option key={c} value={c}>{nameOf(c)}</option>)}</select>
        {!goalies ? <select aria-label="Sort" value={sort} onChange={(e) => setSort(e.target.value)}>{[["pts", "Most points"], ["g", "Most goals"], ["a", "Most assists"], ["sog", "Most shots"], ["plus_minus", "Best plus-minus"]].map(([k, t]) => <option key={k} value={k}>{t}</option>)}</select> : null}
      </div>
      {rows.length ? (
        <div className="dk-scroll"><table className="dk-table wj-stats">
          <thead><tr><th>Player</th><th>GP</th>{goalies ? <><th>W</th><th>L</th><th>Saves</th><th>GA</th><th>SV%</th></> : <><th>G</th><th>A</th><th>PTS</th><th>+/-</th><th>Shots</th></>}</tr></thead>
          <tbody>{rows.map((r, i) => (
            <tr key={r.player_id} className={r.is_user_prospect ? "is-mine" : ""}>
              <td><i>{i + 1}</i><Flag code={r.wjc_country} /><span><button type="button" className="wj-name" onClick={() => onPlayer(r)}>{r.name}</button><small>{[r.position, DRAFT[r.draft] && (r.rights && !r.is_user_prospect ? `${r.rights} prospect` : DRAFT[r.draft])].filter(Boolean).join(", ")}</small></span></td>
              <td>{n(r.gp)}</td>
              {goalies ? <><td>{n(r.w)}</td><td>{n(r.l)}</td><td>{n(r.sv)}</td><td>{n(r.ga)}</td><td><b>{sv(r.sv_pct)}</b></td></>
                : <><td>{n(r.g)}</td><td>{n(r.a)}</td><td><b>{n(r.pts)}</b></td><td>{signed(r.plus_minus)}</td><td>{n(r.sog)}</td></>}
            </tr>
          ))}</tbody>
        </table></div>
      ) : <p className="dk-none">{who === "watch" ? "Open a player and press Watch to keep track of them here." : "Nobody has played yet."}</p>}
    </>
  );
}

function Awards({ p, nameOf }) {
  const a = p.awards || {};
  const line = (label, r) => (r ? <li key={label}><small>{label}</small><b><Flag code={r.country} />{r.name}</b><span>{r.line}</span></li> : null);
  if (!a.mvp) return <p className="dk-none">Awards are handed out after the gold medal game.</p>;
  return (
    <div className="wj-two">
      <section><h3>Award winners</h3><ul className="wj-awards">
        {[["Most valuable player", a.mvp], ["Top scorer", a.top_scorer], ["Most goals", a.goal_leader], ["Best goalie", a.best_goalie], ["Best defenceman", a.best_defenceman], ["Best forward", a.best_forward]].map(([l, r]) => line(l, r))}
      </ul></section>
      <section><h3>All-star team</h3><ul className="wj-awards">{asArray(a.all_star_team).map((r) => line(r.position === "G" ? "Goalie" : isD(r) ? "Defence" : "Forward", r))}</ul>
        <h3>Final standings</h3><ol className="wj-order">{asArray(p.final_ranking).map((r) => <li key={r.code}><i>{r.place}</i><Flag code={r.code} />{nameOf(r.code)}{r.code === p.relegated ? <small>Relegated</small> : null}</li>)}</ol>
      </section>
    </div>
  );
}

function Mine({ p, mine, nameOf, onPlayer }) {
  const advice = asArray(p.user_loan_guidance);
  const hurt = asArray(p.injuries);
  const cuts = Object.entries(p.camp_cuts || {}).flatMap(([code, rows]) => asArray(rows).filter((r) => r.is_user_prospect).map((r) => ({ ...r, code })));
  const CALL = { loan: "sent for the whole tournament", loan_partial: "sent for the group games", keep: "kept with the club" };
  return (
    <>
      {mine.length ? <div className="wj-cards">{mine.map((r) => (
        <button key={r.player_id} type="button" onClick={() => onPlayer(r)}>
          <h3><Flag code={r.wjc_country} />{r.name}</h3>
          <p>{r.position === "G" ? `${plural(r.w, "win")}, ${sv(r.sv_pct)} in ${plural(r.gp, "game")}` : `${plural(r.g, "goal")}, ${plural(r.a, "assist")} in ${plural(r.gp, "game")}`}</p>
          <small>{r.position} for {nameOf(r.wjc_country)}{hurt.some((i) => i.player_id === r.player_id) ? ", hurt" : ""}</small>
        </button>
      ))}</div> : <p className="dk-none">{Object.keys(p.rosters || {}).length ? "None of your prospects made a team this year." : "Teams are named just before the tournament. Your prospects show up here if they make it."}</p>}
      {cuts.length ? <p className="wj-lead">Cut in selection camp: {cuts.map((c) => `${c.name} (${nameOf(c.code)})`).join(", ")}</p> : null}
      {advice.length ? <section><h3>Send them or keep them?</h3><ul className="wj-advice">{advice.map((r) => (
        <li key={r.player_id}><div><b>{r.name}</b><small>{r.position}, {r.age}, {r.ovr} OVR, {r.country_label}</small></div><div><b>{r.recommendation_label}</b><small>{asArray(r.reasons).slice(0, 2).join(" ")}{r.decision ? ` You decided: ${CALL[r.decision]}.` : ""}</small></div></li>
      ))}</ul></section> : null}
    </>
  );
}

function Past({ p, nameOf, year, onYear, saved }) {
  const table = asArray(p.history?.medal_table);
  return (
    <div className="wj-two">
      <section><h3>Past tournaments</h3><ul className="wj-past">{asArray(p.history?.tournaments).map((t) => (
        <li key={t.year}><strong>{t.year}</strong>
          <div>{[["Gold", t.gold], ["Silver", t.silver], ["Bronze", t.bronze]].map(([k, c]) => <span key={k}><i className={`is-${k.toLowerCase()}`}>{k}</i><Flag code={c} />{nameOf(c, t[`${k.toLowerCase()}_label`])}</span>)}
            {t.mvp?.name ? <small>MVP {t.mvp.name}</small> : null}</div>
          {saved.includes(n(t.year)) && n(t.year) !== year ? <button type="button" className="dk-btn" onClick={() => onYear(n(t.year))}>Open</button> : null}</li>
      ))}</ul></section>
      <section><h3>Medals since 2020</h3><div className="dk-scroll"><table className="dk-table wj-medals">
        <thead><tr><th>Country</th><th>Gold</th><th>Silver</th><th>Bronze</th><th>Total</th></tr></thead>
        <tbody>{table.map((r) => <tr key={r.code}><td><Flag code={r.code} />{nameOf(r.code, r.label)}</td><td>{r.gold}</td><td>{r.silver}</td><td>{r.bronze}</td><td><b>{r.total}</b></td></tr>)}</tbody>
      </table></div></section>
    </div>
  );
}

function GameSheet({ game, nameOf, onClose }) {
  const box = game.box_score || {};
  const goalie = (s) => box[`${s}_goalie`];
  return (
    <div className="dk-shade" role="presentation" onClick={onClose}>
      <section className="wj-sheet" role="dialog" aria-modal="true" aria-label="Game" onClick={(e) => e.stopPropagation()}>
        <header><h2>{game.round || "Group game"}</h2><button type="button" className="dk-btn" onClick={onClose}>Close</button></header>
        <Match game={game} nameOf={nameOf} onOpen={() => {}} big />
        <p className="wj-lead">{[asArray(game.period_scores).length ? `By period: ${game.period_scores.map(([h, a]) => `${h}-${a}`).join(", ")}` : "", game.home_shots != null ? `Shots ${game.home_shots}-${game.away_shots}` : "", game.attendance ? `${Number(game.attendance).toLocaleString()} fans` : ""].filter(Boolean).join(". ")}</p>
        <div className="wj-two">{["home", "away"].map((s) => (
          <section key={s}>
            <h3><Flag code={game[s]} />{nameOf(game[s])}</h3>
            {game[`pog_${s}`]?.name ? <p className="wj-star">Best player: {game[`pog_${s}`].name}, {game[`pog_${s}`].line}</p> : null}
            <table className="dk-table"><thead><tr><th>Player</th><th>G</th><th>A</th><th>Shots</th><th>+/-</th></tr></thead>
              <tbody>{[...asArray(box[s])].sort((a, b) => n(b.pts) - n(a.pts)).map((r) => <tr key={r.player_id} className={r.is_user_prospect ? "is-mine" : ""}><td>{r.name}</td><td>{n(r.g)}</td><td>{n(r.a)}</td><td>{n(r.sog)}</td><td>{signed(r.plus_minus)}</td></tr>)}</tbody></table>
            {goalie(s) ? <p className="wj-star">{goalie(s).name} stopped {goalie(s).sv} of {goalie(s).sa}</p> : null}
          </section>
        ))}</div>
      </section>
    </div>
  );
}

function PlayerSheet({ player, games, nameOf, onClose, onDraft, isWatched, onWatch }) {
  const id = String(player.player_id);
  const log = games.map((g) => {
    const s = g.home === player.wjc_country ? "home" : g.away === player.wjc_country ? "away" : "";
    if (!s || !g.box_score) return null;
    const same = (r) => String(r?.player_id) === id;
    const row = player.position === "G" ? [g.box_score[`${s}_goalie`]].find(same) : asArray(g.box_score[s]).find(same);
    return row ? { g, row, vs: g[s === "home" ? "away" : "home"], won: winnerOf(g) === player.wjc_country } : null;
  }).filter(Boolean);
  const before = n(player.stock_rank_before);
  const after = n(player.stock_rank_after);
  return (
    <div className="dk-shade" role="presentation" onClick={onClose}>
      <section className="wj-sheet is-small" role="dialog" aria-modal="true" aria-label={player.name} onClick={(e) => e.stopPropagation()}>
        <header><h2><Flag code={player.wjc_country} />{player.name}</h2><button type="button" className="dk-btn" onClick={onClose}>Close</button></header>
        <p className="wj-lead">{[player.position, player.age ? `age ${player.age}` : "", player.is_user_prospect ? "your prospect" : player.rights ? `${player.rights} prospect` : DRAFT[player.draft]?.toLowerCase(), player.club || player.junior_team].filter(Boolean).join(", ")}</p>
        <Rating ovr={player.ovr} />
        {before && after && before !== after ? <p className="wj-star">Draft rank moved from {before} to {after}</p> : null}
        <h3>Game by game</h3>
        {log.length ? <ul className="wj-log">{log.map(({ g, row, vs, won }) => (
          <li key={g.game_day}><small>{DATES[n(g.game_day) - 1]}</small><b><Flag code={vs} />{won ? "Beat" : "Lost to"} {nameOf(vs)}</b><span>{player.position === "G" ? `${n(row.sv)} of ${n(row.sa)} saved` : `${n(row.g)} G, ${n(row.a)} A, ${n(row.sog)} shots`}</span></li>
        ))}</ul> : <p className="dk-none">No games played.</p>}
        <footer>
          <button type="button" className="dk-btn" aria-pressed={isWatched} onClick={() => onWatch(id)}>{isWatched ? "Stop watching" : "Watch"}</button>
          {onDraft && player.draft === "draft_eligible" ? <button type="button" className="dk-btn is-main" onClick={() => onDraft(player.draft_prospect_id || player.player_id)}>Open on draft board</button> : null}
        </footer>
      </section>
    </div>
  );
}

export default function WorldJuniors({ franchiseState, eventData, onClose, onBackToHub, onSimNextTournamentDay, onOpenDraftBoard }) {
  const now = useMemo(() => resolveWorldJuniorsPayload(franchiseState, eventData), [franchiseState, eventData]);
  const saved = asArray(now.history?.saved_years).map(Number);
  const thisYear = n(now.host?.year);
  const [year, setYear] = useState(0);
  const [old, setOld] = useState(null);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("");
  const [team, setTeam] = useState("");
  const [game, setGame] = useState(null);
  const [player, setPlayer] = useState(null);
  const [busy, setBusy] = useState(false);
  const watchKey = `wjc-watch-${franchiseState?.session_id || ""}`;
  const [watched, setWatched] = useState(() => {
    try { return new Set(JSON.parse(localStorage.getItem(watchKey) || "[]")); } catch { return new Set(); }
  });

  useEffect(() => {
    if (!year) { setOld(null); return undefined; }
    let live = true;
    setError("");
    getWjcArchive(year).then((d) => live && setOld(d)).catch(() => live && setError("That tournament could not be opened."));
    return () => { live = false; };
  }, [year]);

  const past = year && n(old?.year) === year;
  const p = useMemo(() => (past ? { ...normalizeWjcFields(old), history: now.history, user_loan_guidance: [] } : now), [past, old, now]);
  const games = useMemo(() => gamesOf(p), [p]);
  const nameOf = useCallback((code, fallback) => {
    const label = [...asArray(p.countries), ...asArray(p.all_countries), ...asArray(now.countries), ...asArray(now.all_countries)].find((c) => c?.code === code)?.label || fallback || code;
    return /Russia/.test(label) ? "Russia" : label;
  }, [p, now]);
  const people = useMemo(() => {
    const by = new Map();
    const add = (r) => by.set(String(r.player_id), { ...by.get(String(r.player_id)), ...r });
    asArray(p.tournament_prospects).forEach((r) => add({ ...r, draft: r.prospect_classification, ovr: 0 }));
    Object.entries(p.rosters || {}).forEach(([code, t]) => asArray(t.players).forEach((r) => add({ ...r, wjc_country: code })));
    asArray(p.player_stats).forEach(add);
    return [...by.values()].filter((r) => r.made_wjc_team !== false);
  }, [p]);

  const done = Boolean(p.medals_final);
  const started = done || n(p.wjc_day) > 0;
  const day = n(p.wjc_day);
  const codes = Object.keys(p.rosters || {}).length ? Object.keys(p.rosters) : Object.values(p.groups || {}).flat();
  const mine = people.filter((r) => r.is_user_prospect);
  const shown = tab || (!started ? "groups" : done || day >= 7 ? "bracket" : "groups");
  const code = codes.includes(team) ? team : mine[0]?.wjc_country || codes[0] || "";
  const today = games.filter((g) => n(g.game_day) === day);
  const medals = p.medal_labels || {};
  const gold = p.playoffs?.gold;
  const leave = onClose || onBackToHub;
  const open = (id) => { setTab(id); setTeam(""); };
  const next = async () => {
    setBusy(true);
    try { await onSimNextTournamentDay(); setTab(""); } finally { setBusy(false); }
  };
  const watch = (id) => setWatched((was) => {
    const ids = new Set(was);
    if (!ids.delete(id)) ids.add(id);
    try { localStorage.setItem(watchKey, JSON.stringify([...ids])); } catch { /* This visit only. */ }
    return ids;
  });
  const pickPlayer = (r) => setPlayer(people.find((x) => String(x.player_id) === String(r.player_id)) || r);

  return createPortal(
    <div className="wj dk">
      <header className="wj-top">
        <button type="button" className="dk-btn" onClick={leave}>Back</button>
        <div><h1>World Juniors {p.host?.year || ""}</h1><p>{[p.host?.city, done ? "Final" : started ? `Day ${day} of 11, ${DATES[day - 1]}` : "Starts Dec 26"].filter(Boolean).join(". ")}</p></div>
        {saved.some((y) => y !== thisYear) ? (
          <select aria-label="Tournament year" value={year || thisYear} onChange={(e) => { const y = n(e.target.value); setTab(""); setYear(y === thisYear ? 0 : y); }}>
            {[...new Set([thisYear, ...saved])].map((y) => <option key={y} value={y}>{y} tournament</option>)}
          </select>
        ) : null}
        {onSimNextTournamentDay && !done && !year ? <button type="button" className="dk-btn is-main is-big" disabled={busy} onClick={next}>{busy ? "Playing…" : started ? "Play next day" : "Play one day"}</button> : null}
      </header>
      {error ? <p className="wj-error" role="alert">{error}</p> : null}

      {done && medals.gold ? (
        <section className="wj-podium" aria-label="Medals">
          {["silver", "gold", "bronze"].map((k) => (
            <button key={k} type="button" className={`is-${k}`} onClick={() => { setTab("teams"); setTeam(medals[k]); }}>
              <Flag code={medals[k]} /><b>{nameOf(medals[k])}</b><span>{k}</span>
            </button>
          ))}
          <div className="wj-story">
            {gold ? <h2>{nameOf(winnerOf(gold))} beat {nameOf(winnerOf(gold) === gold.home ? gold.away : gold.home)} {Math.max(n(gold.home_goals), n(gold.away_goals))}-{Math.min(n(gold.home_goals), n(gold.away_goals))}{extra(gold) ? ` in ${extra(gold) === "OT" ? "overtime" : "a shootout"}` : ""}</h2> : null}
            {p.awards?.mvp ? <p>MVP: {p.awards.mvp.name}, {p.awards.mvp.line}</p> : null}
            {mine.length ? <p>Your best: {[...mine].sort((a, b) => n(b.pts) - n(a.pts))[0].name}, {n([...mine].sort((a, b) => n(b.pts) - n(a.pts))[0].pts)} points</p> : null}
          </div>
        </section>
      ) : started ? (
        <section className="wj-today">
          <h2>{today.length ? "Today’s games" : "Rest day"}<small>{p.day_labels?.[day] || ""}</small></h2>
          {today.length ? <div className="wj-games">{today.map((g) => <Match key={g.home + g.away} game={g} title={g.is_playoff ? g.round : `Group ${g.group}`} nameOf={nameOf} onOpen={setGame} />)}</div> : <p>No games. The next round starts tomorrow.</p>}
        </section>
      ) : null}

      <section className="wj-page">
        <Tabs label="World Juniors" value={shown} onChange={open} items={[
          ["bracket", "Bracket"], ["groups", "Groups"], ["results", "Results"], ["teams", "Teams"], ["players", "Players"],
          ["mine", mine.length ? `Your prospects (${mine.length})` : "Your prospects"], ["awards", "Awards"], ["past", "Past winners"], ["news", "News"],
        ]} />
        <div className="wj-body">
          {shown === "bracket" ? <Bracket p={p} nameOf={nameOf} onOpen={setGame} /> : null}
          {shown === "groups" ? <Groups p={p} nameOf={nameOf} /> : null}
          {shown === "results" ? <Results games={games} nameOf={nameOf} labels={p.day_labels} onOpen={setGame} codes={codes} /> : null}
          {shown === "teams" ? <Teams p={p} code={code} setCode={setTeam} codes={codes} games={games} nameOf={nameOf} onOpen={setGame} onPlayer={pickPlayer} /> : null}
          {shown === "players" ? <Players people={people} nameOf={nameOf} codes={codes} onPlayer={pickPlayer} watched={watched} /> : null}
          {shown === "mine" ? <Mine p={p} mine={mine} nameOf={nameOf} onPlayer={pickPlayer} /> : null}
          {shown === "awards" ? <Awards p={p} nameOf={nameOf} /> : null}
          {shown === "past" ? <Past p={p} nameOf={nameOf} year={year || thisYear} saved={saved} onYear={(y) => { setTab(""); setYear(y === thisYear ? 0 : y); }} /> : null}
          {shown === "news" ? <EventMediaBar event="wjc" title="News and reactions" rev={day} userTeamId={franchiseState?.user_team_id} /> : null}
        </div>
      </section>
      {game ? <GameSheet game={game} nameOf={nameOf} onClose={() => setGame(null)} /> : null}
      {player ? <PlayerSheet player={player} games={games} nameOf={nameOf} onClose={() => setPlayer(null)} onDraft={year ? null : onOpenDraftBoard} isWatched={watched.has(String(player.player_id))} onWatch={watch} /> : null}
    </div>,
    document.body
  );
}
