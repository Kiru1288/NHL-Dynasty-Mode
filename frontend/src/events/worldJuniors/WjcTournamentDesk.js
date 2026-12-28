import React, { useMemo, useState } from "react";
import { wjcFlagUrl } from "../../utils/countryFlags";
import { asArray } from "./wjcPayload";

/**
 * World Juniors · tournament desk (the second view of the holiday rink village).
 *  Groups:   both IIHF groups with 3-2-1-0 points, OT/SO columns, QF and relegation lines.
 *  Rosters:  every national team, captains, your prospects, stats, injuries.
 *  Leaders:  points, goals, assists, +/-, goaltending.
 *  Awards:   directorate, MVP, media all-star team, top three per nation (after the final).
 *  Your kids: staff loan calls, your players' lines, camp cuts, tournament injuries.
 *  History:  past podiums, all-time medal table, promotion / relegation, U20 ranking.
 * Also exports WjcGameSheet: the full game sheet (shots, OT/SO, players of the game, crowd).
 */

const TABS = [
  ["groups", "Groups"],
  ["rosters", "Rosters"],
  ["leaders", "Leaders"],
  ["awards", "Awards"],
  ["mine", "Your players"],
  ["history", "History"],
];

const num = (v, d = 0) => (Number.isFinite(Number(v)) ? Number(v) : d);

export function WjcFlag({ code, size = 24 }) {
  const src = code ? wjcFlagUrl(code, size >= 40 ? 64 : 48) : null;
  return src ? (
    <img className="wjd-flag" src={src} alt={code} width={size} height={Math.round(size * 0.7)} loading="lazy" />
  ) : (
    <span className="wjd-flag is-blank" style={{ width: size, height: Math.round(size * 0.7) }}>{code || "?"}</span>
  );
}

function svPct(v) {
  if (v == null) return "—";
  return `.${String(Math.round(Number(v) * 1000)).padStart(3, "0")}`;
}

function decidedTag(g) {
  if (!g) return "";
  if (g.shootout || g.decided === "SO") return "SO";
  if (g.overtime || g.decided === "OT") return "OT";
  return "";
}

/* ───────────────────────────── game sheet ───────────────────────────── */

export function WjcGameSheet({ game, onClose, labelOf, featuredId }) {
  if (!game) return null;
  const box = game.box_score || {};
  const tag = decidedTag(game);
  const side = (s) => {
    const lines = asArray(box[s]);
    const gl = box[`${s}_goalie`];
    const pog = game[`pog_${s}`];
    return (
      <div className="wjd-sheet__side">
        <h4><WjcFlag code={game[s]} size={26} /> {game[`${s}_label`] || labelOf(game[s])}</h4>
        {pog ? <p className="wjd-pog"><i className="wjd-px wjd-px--star" /> Player of the game: <b>{pog.name}</b> <small>{pog.line}</small></p> : null}
        <table className="wjd-table wjd-table--tight">
          <thead><tr><th>Skater</th><th>G</th><th>A</th><th>P</th><th>SOG</th><th>+/-</th></tr></thead>
          <tbody>
            {lines.map((r) => (
              <tr key={r.player_id} className={r.is_user_prospect ? "is-mine" : ""}>
                <td>{r.name} <small>{r.position}</small></td><td>{r.g}</td><td>{r.a}</td><td><b>{r.pts}</b></td><td>{r.sog}</td><td>{r.plus_minus > 0 ? `+${r.plus_minus}` : r.plus_minus}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {gl ? (
          <p className="wjd-goalie"><i className="wjd-px wjd-px--puck" /> <b>{gl.name}</b> {gl.sv}/{gl.sa} saves · {svPct(gl.sv_pct)}{gl.shutout ? " · SHUTOUT" : ""}</p>
        ) : null}
      </div>
    );
  };
  return (
    <div className="wjd-sheet-backdrop" role="presentation" onClick={onClose}>
      <div className="wjd-sheet" role="dialog" aria-label="Game Centre" onClick={(e) => e.stopPropagation()}>
        <header className="wjd-sheet__head">
          <span>Game Centre · {game.round}{game.group ? ` · Group ${game.group}` : ""} · Day {game.game_day}</span>
          <button type="button" onClick={onClose} aria-label="Close">✕</button>
        </header>
        {[game.pog_home, game.pog_away].filter(p => p && featuredId && p.player_id === featuredId).map(p =>
          <p className="wjd-pog" key={p.player_id}>Player of the game · <b>{p.name}</b> · {p.line}</p>)}
        <div className="wjd-sheet__score">
          <div><WjcFlag code={game.home} size={52} /><b>{game.home_label || labelOf(game.home)}</b></div>
          <strong>{game.home_goals}<i>–</i>{game.away_goals}{tag ? <em>{tag}</em> : null}</strong>
          <div><WjcFlag code={game.away} size={52} /><b>{game.away_label || labelOf(game.away)}</b></div>
        </div>
        <div className="wjd-sheet__facts">
          <span>Shots {game.home_shots ?? "—"} – {game.away_shots ?? "—"}</span>
          {game.venue ? <span><i className="wjd-px wjd-px--pin" /> {game.venue}</span> : null}
          {game.attendance ? <span><i className="wjd-px wjd-px--crown" /> {Number(game.attendance).toLocaleString()}</span> : null}
          {tag === "SO" ? <span>Decided in a shootout</span> : tag === "OT" ? <span>{game.round === "Gold Medal" ? "20-minute 3-on-3 OT" : "10-minute 3-on-3 OT"}</span> : null}
        </div>
        {game.injury ? <p className="wjd-injury"><i className="wjd-px wjd-px--heart" /> {game.injury.name} ({game.injury.country}) left with a {game.injury.injury} injury and is out for the tournament.</p> : null}
        {game.period_scores?.length ? <div className="wjd-sheet__facts">{game.period_scores.map(([h, a], i) =>
          <span key={i}>{i < 3 ? "P" + (i + 1) : tag} · {h}–{a}</span>)}</div> : <p>Period breakdown unavailable for this game.</p>}
        <div className="wjd-sheet__box">{side("home")}{side("away")}</div>
      </div>
    </div>
  );
}

/* ───────────────────────────── sections ───────────────────────────── */

export function Groups({ payload, labelOf, onGame, highlight }) {
  const groups = payload.groups || {};
  const rows = asArray(payload.standings);
  const names = Object.keys(groups).length ? Object.keys(groups).sort() : [""];
  const games = asArray(payload.all_games).filter((g) => !g.is_playoff);
  return (
    <div className="wjd-groups">
      {names.map((gname) => {
        const list = rows.filter((r) => (gname ? r.group === gname : true)).sort((a, b) => num(a.place) - num(b.place));
        const gg = games.filter((g) => !gname || g.group === gname);
        return (
          <section key={gname || "all"} className="wjd-card">
            <header className="wjd-card__head"><h3>{gname ? `Group ${gname}` : "Standings"}</h3><span>Top four to the quarterfinals · fifth plays the relegation game</span></header>
            <table className="wjd-table">
              <thead><tr><th>#</th><th>Nation</th><th>GP</th><th>W</th><th>OTW</th><th>OTL</th><th>L</th><th>GF</th><th>GA</th><th>+/-</th><th>PTS</th></tr></thead>
              <tbody>
                {list.map((r) => (
                  <tr key={r.code} data-highlight={highlight === r.code} className={`${num(r.place) === 4 ? "is-cut" : ""} ${num(r.place) === 5 ? "is-rel" : ""} ${payload.host?.code === r.code ? "is-host" : ""}`}>
                    <td><span className="wjd-rank">{r.place}</span></td>
                    <td className="wjd-nation"><WjcFlag code={r.code} size={22} /> {r.label || labelOf(r.code)}{payload.host?.code === r.code ? <em className="wjd-chip">Host</em> : null}</td>
                    <td>{num(r.gp)}</td><td>{num(r.w)}</td><td>{num(r.otw)}</td><td>{num(r.otl)}</td><td>{num(r.l)}</td>
                    <td>{num(r.gf)}</td><td>{num(r.ga)}</td><td className={num(r.diff) > 0 ? "is-pos" : num(r.diff) < 0 ? "is-neg" : ""}>{num(r.diff) > 0 ? "+" : ""}{num(r.diff)}</td>
                    <td><b>{num(r.pts)}</b></td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="wjd-results">
              {gg.map((g, i) => (
                <button key={i} type="button" className="wjd-result" onClick={() => onGame(g)}>
                  <small>D{g.game_day}</small>
                  <WjcFlag code={g.home} size={16} /> {g.home} <b>{g.home_goals}–{g.away_goals}</b> {g.away} <WjcFlag code={g.away} size={16} />
                  {decidedTag(g) ? <em>{decidedTag(g)}</em> : null}
                </button>
              ))}
            </div>
          </section>
        );
      })}
      {asArray(payload.division_ia).length ? (
        <p className="wjd-note">Division I-A: {asArray(payload.division_ia).map((d) => d.label).join(", ")} — the winner is promoted to next year's tournament.</p>
      ) : null}
    </div>
  );
}

function Rosters({ payload, labelOf }) {
  const rosters = payload.rosters || {};
  const codes = Object.keys(rosters);
  const firstMine = codes.find((c) => asArray(rosters[c].players).some((p) => p.is_user_prospect));
  const [code, setCode] = useState(firstMine || codes[0] || "");
  const r = rosters[code] || { players: [] };
  const players = asArray(r.players);
  const groupsOf = (pos) => players.filter((p) => (pos === "G" ? p.position === "G" : pos === "D" ? ["D", "LD", "RD"].includes(p.position) : !["G", "D", "LD", "RD"].includes(p.position)));
  return (
    <div className="wjd-rosters">
      <nav className="wjd-nations">
        {codes.map((c) => (
          <button type="button" key={c} className={c === code ? "is-on" : ""} onClick={() => setCode(c)}>
            <WjcFlag code={c} size={22} /> {c}
            {asArray(rosters[c].players).some((p) => p.is_user_prospect) ? <i>★</i> : null}
          </button>
        ))}
      </nav>
      <section className="wjd-card">
        <header className="wjd-card__head">
          <h3><WjcFlag code={code} size={30} /> {r.label || labelOf(code)}</h3>
          <span>{players.length} players · {r.real} scouted prospects{payload.captains?.[code] ? ` · captain ${players.find((p) => p.player_id === payload.captains[code])?.name || ""}` : ""}</span>
        </header>
        {[["F", "Forwards"], ["D", "Defence"], ["G", "Goalies"]].map(([pos, title]) => (
          <div key={pos} className="wjd-roster-block">
            <h4>{title}</h4>
            <div className="wjd-roster">
              {groupsOf(pos).map((p) => (
                <div key={p.player_id} className={`wjd-player ${p.is_user_prospect ? "is-mine" : ""} ${p.injured ? "is-hurt" : ""} ${p.npc ? "is-npc" : ""}`}>
                  <span className="wjd-ovr">{p.ovr}</span>
                  <div>
                    <b>{p.name}{p.captain ? <em className="wjd-c">C</em> : null}{p.injured ? <em className="wjd-chip wjd-chip--hurt">Injured</em> : null}</b>
                    <small>{p.position} · {p.age} · {p.club || "—"}{p.league ? ` (${p.league})` : ""}</small>
                  </div>
                  <span className="wjd-line">{pos === "G" ? `${num(p.w)}W ${svPct(p.sv_pct)}` : `${num(p.g)}-${num(p.a)}-${num(p.pts)}`}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </section>
    </div>
  );
}

function Board({ title, rows, render, unit }) {
  return (
    <section className="wjd-card">
      <header className="wjd-card__head"><h3>{title}</h3></header>
      {rows.length ? (
        <ol className="wjd-board">
          {rows.map((r, i) => (
            <li key={r.player_id || i} className={`${i === 0 ? "is-top" : ""} ${r.is_user_prospect ? "is-mine" : ""}`}>
              <span className="wjd-board__n">{i + 1}</span>
              <WjcFlag code={r.wjc_country} size={20} />
              <span className="wjd-board__who"><b>{r.name}</b><small>{r.position} · {num(r.gp)} GP</small></span>
              <strong>{render(r)}<small>{unit}</small></strong>
            </li>
          ))}
        </ol>
      ) : <p className="wjd-empty">No games played yet.</p>}
    </section>
  );
}

function Leaders({ payload }) {
  const L = payload.leaders || {};
  return (
    <div className="wjd-leaders">
      <Board title="Points" rows={asArray(L.points).slice(0, 10)} render={(r) => num(r.pts)} unit="PTS" />
      <Board title="Goals" rows={asArray(L.goals)} render={(r) => num(r.g)} unit="G" />
      <Board title="Assists" rows={asArray(L.assists)} render={(r) => num(r.a)} unit="A" />
      <Board title="Plus / minus" rows={asArray(L.plus_minus)} render={(r) => `${num(r.plus_minus) > 0 ? "+" : ""}${num(r.plus_minus)}`} unit="" />
      <Board title="Goaltending" rows={asArray(L.goalies)} render={(r) => svPct(r.sv_pct)} unit="SV%" />
    </div>
  );
}

function AwardCard({ title, a, big }) {
  if (!a) return null;
  return (
    <div className={`wjd-award ${big ? "is-big" : ""} ${a.is_user_prospect ? "is-mine" : ""}`}>
      <em>{title}</em>
      <div><WjcFlag code={a.country} size={big ? 40 : 26} /><b>{a.name}</b></div>
      <small>{a.position} · {a.country_label}</small>
      <span>{a.line}</span>
    </div>
  );
}

function Awards({ payload, labelOf }) {
  const A = payload.awards || {};
  if (!payload.medals_final) {
    return <section className="wjd-card"><p className="wjd-empty is-big">The directorate names its awards after the gold-medal game on January 5.</p></section>;
  }
  return (
    <div className="wjd-awards">
      <section className="wjd-card wjd-span">
        <header className="wjd-card__head"><h3>Final ranking</h3>{payload.relegated ? <span>{labelOf(payload.relegated)} relegated · {labelOf(payload.promoted)} promoted for next year</span> : null}</header>
        <div className="wjd-final">
          {asArray(payload.final_ranking).map((r) => (
            <div key={r.code} className={`wjd-final__row p${r.place}`}>
              <span>{r.place}</span><WjcFlag code={r.code} size={24} /><b>{r.label || labelOf(r.code)}</b>
              {r.place <= 3 ? <i className={`wjd-mdl wjd-mdl--${["g", "s", "b"][r.place - 1]}`} /> : r.code === payload.relegated ? <i>⬇</i> : null}
            </div>
          ))}
        </div>
      </section>
      <section className="wjd-card wjd-span">
        <header className="wjd-card__head"><h3>Directorate awards</h3><span>Chosen by the IIHF directorate</span></header>
        <div className="wjd-award-row">
          <AwardCard title="Most valuable player" a={A.mvp} big />
          <AwardCard title="Best goaltender" a={A.best_goalie} />
          <AwardCard title="Best defenceman" a={A.best_defenceman} />
          <AwardCard title="Best forward" a={A.best_forward} />
          <AwardCard title="Top scorer" a={A.top_scorer} />
        </div>
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Media all-star team</h3></header>
        <div className="wjd-allstar">
          {asArray(A.all_star_team).map((a, i) => (
            <div key={a.player_id || i} className={`wjd-allstar__p ${a.is_user_prospect ? "is-mine" : ""}`}>
              <em>{a.position}</em><WjcFlag code={a.country} size={22} /><b>{a.name}</b><small>{a.line}</small>
            </div>
          ))}
        </div>
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Best three per nation</h3></header>
        <div className="wjd-three">
          {Object.entries(A.best_three || {}).map(([code, list]) => (
            <div key={code} className="wjd-three__row">
              <WjcFlag code={code} size={20} />
              <span>{asArray(list).map((a) => a.name).join(" · ")}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

const REC_TONE = { loan: "go", loan_partial: "mid", keep: "stop" };

function Mine({ payload, labelOf }) {
  const guidance = asArray(payload.user_loan_guidance);
  const mine = asArray(payload.player_stats).filter((r) => r.is_user_prospect);
  const cuts = Object.entries(payload.camp_cuts || {}).flatMap(([code, list]) => asArray(list).map((p) => ({ ...p, code })));
  const myCuts = cuts.filter((c) => c.is_user_prospect);
  const injuries = asArray(payload.injuries);
  return (
    <div className="wjd-mine">
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Your players at the tournament</h3></header>
        {mine.length ? (
          <table className="wjd-table">
            <thead><tr><th>Player</th><th>Nation</th><th>GP</th><th>G</th><th>A</th><th>P</th><th>+/-</th><th>SV%</th></tr></thead>
            <tbody>
              {mine.map((r) => (
                <tr key={r.player_id} className="is-mine">
                  <td>{r.name} <small>{r.position}</small></td><td><WjcFlag code={r.wjc_country} size={18} /> {r.wjc_country}</td>
                  <td>{num(r.gp)}</td><td>{num(r.g)}</td><td>{num(r.a)}</td><td><b>{num(r.pts)}</b></td><td>{num(r.plus_minus)}</td><td>{r.position === "G" ? svPct(r.sv_pct) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="wjd-empty">None of your players have dressed yet.</p>}
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Send to the WJC or keep in the NHL?</h3><span>Staff calls for your U20 NHL roster players</span></header>
        {guidance.length ? guidance.map((r) => (
          <div key={r.player_id} className={`wjd-guide is-${REC_TONE[r.recommendation] || "mid"}`}>
            <div><b>{r.name}</b> <small>{r.position} · {r.age} · {r.ovr} OVR · {r.country_label || r.country}</small><em>{r.recommendation_label}</em></div>
            <small>NHL GP {r.nhl_gp ?? 0} · TOI {r.toi_per_gp ? `${r.toi_per_gp}m` : "—"}{r.decision ? ` · Your call: ${r.decision === "loan" ? "full loan" : r.decision === "loan_partial" ? "prelims only" : "kept"}` : ""}</small>
            <ul>{asArray(r.reasons).map((w, i) => <li key={i}>{w}</li>)}</ul>
          </div>
        )) : <p className="wjd-empty">No U20-eligible players on your NHL roster.</p>}
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Camp cuts</h3><span>Invited to selection camp, not named to the team</span></header>
        {myCuts.length ? <p className="wjd-warn">Your cut prospects: {myCuts.map((c) => `${c.name} (${c.code})`).join(", ")}</p> : null}
        <div className="wjd-cuts">
          {cuts.slice(0, 40).map((c) => (
            <span key={`${c.code}-${c.player_id}`} className={`wjd-cut ${c.is_user_prospect ? "is-mine" : ""}`}><WjcFlag code={c.code} size={16} /> {c.name} <small>{c.position}</small></span>
          ))}
          {!cuts.length ? <p className="wjd-empty">No camp records this year.</p> : null}
        </div>
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Injury report</h3></header>
        {injuries.length ? injuries.map((i) => (
          <div key={i.player_id} className={`wjd-inj ${i.is_user_prospect ? "is-mine" : ""}`}>
            <WjcFlag code={i.country} size={18} /> <b>{i.name}</b> <small>{labelOf(i.country)} · {i.injury} · day {i.game_day} ({i.round})</small>
          </div>
        )) : <p className="wjd-empty">Clean bill of health so far.</p>}
      </section>
    </div>
  );
}

function History({ payload, labelOf }) {
  const H = payload.history || {};
  const maxTot = Math.max(1, ...asArray(H.medal_table).map((r) => r.total));
  return (
    <div className="wjd-history">
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>All-time medal table</h3><span>Since 2020</span></header>
        {asArray(H.medal_table).map((r) => (
          <div key={r.code} className="wjd-medal">
            <WjcFlag code={r.code} size={22} /><b>{r.label}</b>
            <div className="wjd-medal__bar">
              <i className="g" style={{ width: `${(r.gold / maxTot) * 100}%` }} />
              <i className="s" style={{ width: `${(r.silver / maxTot) * 100}%` }} />
              <i className="b" style={{ width: `${(r.bronze / maxTot) * 100}%` }} />
            </div>
            <span className="wjd-mdls"><i className="wjd-mdl wjd-mdl--g" />{r.gold} <i className="wjd-mdl wjd-mdl--s" />{r.silver} <i className="wjd-mdl wjd-mdl--b" />{r.bronze}</span>
          </div>
        ))}
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>Past tournaments</h3></header>
        {asArray(H.tournaments).map((t) => (
          <div key={t.year} className={`wjd-past ${t.real ? "is-real" : ""}`}>
            <div className="wjd-past__head"><b>{t.year}</b><small>{t.city}{t.host_label ? `, ${t.host_label}` : ""}</small></div>
            <div className="wjd-past__pod">
              <span><i className="wjd-mdl wjd-mdl--g" /> <WjcFlag code={t.gold} size={16} /> {t.gold_label || t.gold}</span>
              <span><i className="wjd-mdl wjd-mdl--s" /> <WjcFlag code={t.silver} size={16} /> {t.silver_label || t.silver}</span>
              <span><i className="wjd-mdl wjd-mdl--b" /> <WjcFlag code={t.bronze} size={16} /> {t.bronze_label || t.bronze}</span>
            </div>
            {t.mvp ? <small>MVP {t.mvp.name} ({t.mvp.country}) · top scorer {t.top_scorer?.name}</small> : null}
            {t.relegated ? <small>⬇ {t.relegated_label} · ⬆ {t.promoted_label}</small> : null}
            {asArray(t.user_lines).length ? <small className="wjd-good">Your players: {asArray(t.user_lines).map((u) => `${u.name} ${u.g}-${u.a}-${u.pts}`).join(", ")}</small> : null}
          </div>
        ))}
      </section>
      <section className="wjd-card">
        <header className="wjd-card__head"><h3>U20 world ranking</h3><span>Seeds next year's groups</span></header>
        <ol className="wjd-ranking">
          {asArray(payload.world_ranking).map((c, i) => (
            <li key={c} className={i >= 10 ? "is-out" : ""}><span>{i + 1}</span><WjcFlag code={c} size={18} /> {labelOf(c)}{i >= 10 ? <em className="wjd-chip">Division I-A</em> : null}</li>
          ))}
        </ol>
      </section>
    </div>
  );
}

export default function WjcTournamentDesk({ payload, labelOf, onGame }) {
  const [tab, setTab] = useState("groups");
  const counts = useMemo(() => ({
    mine: asArray(payload.player_stats).filter((r) => r.is_user_prospect).length,
  }), [payload]);
  return (
    <div className="wjd">
      <nav className="wjd-tabs">
        {TABS.map(([k, label]) => (
          <button type="button" key={k} className={tab === k ? "is-on" : ""} onClick={() => setTab(k)}>
            {label}{k === "mine" && counts.mine ? <b>{counts.mine}</b> : null}{k === "awards" && payload.medals_final ? <b>★</b> : null}
          </button>
        ))}
        {payload.host?.city ? <span className="wjd-host"><WjcFlag code={payload.host.code} size={20} /> {payload.host.year} · {payload.host.city}</span> : null}
      </nav>
      <div className="wjd-body">
        {tab === "groups" ? <Groups payload={payload} labelOf={labelOf} onGame={onGame} /> : null}
        {tab === "rosters" ? <Rosters payload={payload} labelOf={labelOf} /> : null}
        {tab === "leaders" ? <Leaders payload={payload} /> : null}
        {tab === "awards" ? <Awards payload={payload} labelOf={labelOf} /> : null}
        {tab === "mine" ? <Mine payload={payload} labelOf={labelOf} /> : null}
        {tab === "history" ? <History payload={payload} labelOf={labelOf} /> : null}
      </div>
    </div>
  );
}
