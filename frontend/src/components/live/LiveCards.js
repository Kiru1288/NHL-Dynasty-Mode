import React, { useCallback, useEffect, useRef, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import PregameFilm from "./PregameFilm";
import ReplayRoom from "./ReplayRoom";
import Zamboni from "./Zamboni";
import TeamMark from "./TeamMark";

const n0 = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
const other = (s) => (s === "home" ? "away" : "home");
const PERIOD = { 1: "1st period", 2: "2nd period", 3: "3rd period", 4: "Overtime", 5: "Shootout" };
export const periodWord = (p) => PERIOD[n0(p)] || `Period ${p}`;
const CALL = {
  tripping: "Tripping", hooking: "Hooking", holding: "Holding", slashing: "Slashing", interference: "Interference", high_sticking: "High-sticking",
  cross_checking: "Cross-checking", roughing: "Roughing", delay: "Delay of game", too_many_men: "Too many men", boarding: "Boarding", fighting: "Fighting",
  abuse_official: "Abuse of officials", unsportsmanlike: "Unsportsmanlike conduct", embellishment: "Embellishment", elbowing: "Elbowing", charging: "Charging", kneeing: "Kneeing",
  holding_stick: "Holding the stick", puck_over_glass: "Puck over the glass",
};

/** What the whistle was for, in one big line and one plain sentence. */
export function whistleText(stop, teams) {
  const team = teams?.[stop.side]?.abbr || "";
  const opp = teams?.[other(stop.side)]?.abbr || "";
  switch (stop.reason) {
    case "offside":
      return ["Offside", `${team} crossed the blue line ahead of the puck`];
    case "icing":
      return ["Icing", `${team} shot it the length of the ice. Faceoff in their end, and no line change`];
    case "freeze":
    case "frozen":
      return ["Goalie covers", `${stop.who || team} holds on to the puck`];
    case "kicked":
      return ["No goal on the ice", `The referee says ${stop.who || team} kicked it in. The league will check`];
    case "glass":
    case "out":
    case "out_of_play":
      return ["Out of play", "The puck left the ice"];
    case "penalty":
      if (!team) return ["Penalty", "The referee is making the call"];
      if (stop.call === "too_many_men")
        return ["Too many men on the ice", `${team} had six skaters out. ${stop.who ? `${stop.who} serves` : "They serve"} the 2 minutes. ${opp} power play`];
      if (stop.call === "abuse_official") return ["Abuse of officials", `The ${team} bench would not let it go. ${stop.who ? `${stop.who} serves` : "They serve"} the 2 minutes. ${opp} power play`];
      return [
        `${CALL[stop.call] || "Penalty"}${stop.who ? ` · ${stop.who}` : ""}`,
        `${team} short a man for ${stop.minutes || 2} minutes${stop.victim ? `. Fouled ${stop.victim}` : ""}. ${opp} power play`,
      ];
    case "fight":
      if (stop.benchMan) return [`${stop.benchMan} leaves the bench`, "He jumped the boards to join the fight. Automatic 10-game suspension"];
      if (stop.brawl) return ["Line brawl", `${stop.who || ""} and ${stop.victim || ""} started it. Everybody has a partner`];
      return ["Fight", `${stop.who || ""} and ${stop.victim || ""}: 5 minutes each, sides stay even`];
    case "penalty_shot":
      return [`Penalty shot · ${stop.who || team}`, `Pulled down on a breakaway${stop.victim ? ` by ${stop.victim}` : ""}. One man against the goalie`];
    case "after_penalty_shot":
      return ["No goal", "The penalty shot is stopped. Faceoff in the zone"];
    case "underreview":
      if (stop.call === "kick") return ["League review", `Toronto is looking at whether ${team} kicked it in`];
      return ["Goal under review", `${team} challenge: ${stop.call === "interference" ? "goalie interference" : "offside"}. The officials are at the screen`];
    case "nogoal":
      if (stop.call === "kick") return ["No goal", `The ruling: ${team} kicked it in. A skate may not swing at the puck`];
      return ["No goal", `${team} win the challenge for ${stop.call === "interference" ? "goalie interference" : "offside"}. The goal comes off the board`];
    case "goalstands":
      if (stop.call === "kick") return ["Good goal", "The ruling: no kick. The goal counts"];
      return ["The goal stands", `${team} lose the challenge and go short a man`];
    case "goal":
      return ["Goal", `${team} score. Faceoff at centre ice`];
    default:
      return ["Whistle", "Faceoff coming up"];
  }
}

export function WhistleCard({ stop, teams, colors }) {
  if (!stop || stop.reason === "opening" || stop.reason === "goal") return null;
  const [head, body] = whistleText(stop, teams);
  const team = /^(out|glass)/.test(stop.reason) ? null : teams?.[stop.side];
  return (
    <div key={stop.key} className={`lg-whistle is-${stop.reason}`} style={stop.side ? colors[stop.side]?.card : undefined} role="status">
      {team ? <TeamMark team={team} size={52} /> : null}
      <div>
        <strong>{head}</strong>
        <span>{body}</span>
      </div>
    </div>
  );
}

/** Round by round: a filled light for a goal, a cross for a stop. */
export function ShootoutBoard({ attempts, teams, colors }) {
  const by = { away: [], home: [] };
  attempts.forEach((e) => by[e.side]?.push(String(e.outcome || "").toUpperCase() === "GOAL"));
  const n = Math.max(3, by.away.length, by.home.length);
  return (
    <div className="lg-soboard" aria-label="Shootout">
      <b>Shootout</b>
      {["away", "home"].map((s) => (
        <div key={s} className="lg-soboard__row">
          <span style={colors[s]?.card}>{teams?.[s]?.abbr}</span>
          {Array.from({ length: n }, (_, i) => (
            <i key={i} className={by[s][i] === undefined ? "" : by[s][i] ? "is-goal" : "is-stop"} aria-label={by[s][i] === undefined ? "to come" : by[s][i] ? "goal" : "stopped"}>
              {by[s][i] === undefined ? "" : by[s][i] ? "●" : "✕"}
            </i>
          ))}
          <strong>{by[s].filter(Boolean).length}</strong>
        </div>
      ))}
    </div>
  );
}

/** Shootout: the three who go, picked before anybody moves. One tap adds a man to the next open spot. */
export function ShootoutPick({ hold, teams, userSide, colors, onSend }) {
  const all = hold.skaters || [];
  const known = new Set(all.map((p) => p.player_id));
  const [ids, setIds] = useState(() => (hold.order || []).filter((x) => known.has(x)).slice(0, 3));
  const [busy, setBusy] = useState(false);
  const by = new Map(all.map((p) => [p.player_id, p]));
  const toggle = (id) => setIds((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : cur.length < 3 ? [...cur, id] : cur));
  const send = (list) => {
    setBusy(true);
    onSend(list);
  };
  const left = 3 - ids.length;
  return (
    <section className="lg-pick" aria-label="Pick your shootout shooters">
      <header>
        <h2>Shootout: who shoots?</h2>
        <span>
          {teams?.[userSide]?.abbr} {hold.first ? "shoot first" : "shoot second"}
          {hold.goalie ? ` · ${hold.goalie} in the ${teams?.[other(userSide)]?.abbr} net` : ""}
        </span>
      </header>
      <ol className="lg-pick__slots">
        {[0, 1, 2].map((i) => {
          const p = by.get(ids[i]);
          return (
            <li key={i}>
              <button type="button" disabled={!p || busy} className={p ? "is-set" : ""} style={p ? colors[userSide]?.card : undefined} onClick={() => toggle(ids[i])} title={p ? "Take him out" : undefined}>
                <i>{i + 1}</i>
                <b>{p ? p.short : "Tap a player"}</b>
                {p ? <em>{p.odds}%</em> : null}
              </button>
            </li>
          );
        })}
      </ol>
      <ul className="lg-pick__list">
        {all.map((p) => (
          <li key={p.player_id}>
            <button type="button" aria-pressed={ids.includes(p.player_id)} disabled={busy || (left === 0 && !ids.includes(p.player_id))} onClick={() => toggle(p.player_id)}>
              <i>{p.number ? `#${p.number}` : ""}</i>
              <b>{p.short}</b>
              <span>
                {p.pos} · {p.goals} goal{p.goals === 1 ? "" : "s"}
              </span>
              <em>{p.odds}%</em>
            </button>
          </li>
        ))}
      </ul>
      <footer>
        <span>% is his chance to score on this goalie</span>
        <button type="button" className="lg-btn is-ghost" disabled={busy} onClick={() => send([])}>
          Let the coach pick
        </button>
        <button type="button" className="lg-btn is-lg" disabled={busy || left > 0} onClick={() => send(ids)}>
          {left > 0 ? `Pick ${left} more` : "Send them out"}
        </button>
      </footer>
    </section>
  );
}

/** A goal against you that looked wrong. The tape is the evidence: run it back, then say yes or no. */
export function ChallengeCard({ hold, teams, userSide, colors, roster, score, when, onAnswer }) {
  const [busy, setBusy] = useState(false);
  const sure = hold.look === "clear";
  const crease = hold.why === "interference";
  const them = teams?.[hold.side]?.abbr || "Them";
  const us = teams?.[userSide]?.abbr || "You";
  const theirs = n0(score?.[hold.side]);
  const ours = n0(score?.[userSide]);
  const mins = hold.minutes || 2;
  const line = (o, t) => `${us} ${o}–${t} ${them}`;
  const answer = (go) => {
    setBusy(true);
    onAnswer(go);
  };
  return (
    <section className="lg-pick lg-challenge" aria-label="Coach's challenge">
      <header>
        <h2>{crease ? "Was your goalie interfered with?" : "Was that goal offside?"}</h2>
        <span>
          {them} goal by {hold.scorer}
          {when ? `, ${when}` : ""}
        </span>
      </header>
      {hold.clip ? <ReplayRoom clip={hold.clip} why={hold.why} colors={colors} teams={teams} roster={roster} tag={crease ? "Red ring: the man in the crease" : "Red ring: the man at the blue line"} /> : null}
      <p className="lg-challenge__ask">
        <b>{crease ? "Did he stop your goalie from playing the puck?" : "Is his skate over the blue line before the puck?"}</b>
        <span className={sure ? "is-sure" : ""}>Video coach: {sure ? "challenge it" : "too close to call"}</span>
      </p>
      <div className="lg-challenge__do">
        <button type="button" className="lg-btn is-lg" style={colors[userSide]?.card} disabled={busy} onClick={() => answer(true)}>
          Challenge
          <small>
            Win: {line(ours, Math.max(0, theirs - 1))}. Lose: {mins}-minute penalty
          </small>
        </button>
        <button type="button" className="lg-btn is-lg is-no" disabled={busy} onClick={() => answer(false)}>
          Let it stand
          <small>{line(ours, theirs)}. No risk</small>
        </button>
      </div>
    </section>
  );
}

/** A puck that may have been kicked in. The league looks at it by itself; you watch the same tape they do. */
export function KickReview({ hold, teams, colors, roster, when, onDone }) {
  const [busy, setBusy] = useState(false);
  const team = teams?.[hold.side]?.abbr || "";
  const done = useRef(onDone);
  done.current = onDone;
  const go = () => {
    setBusy(true);
    done.current();
  };
  return (
    <section className="lg-pick lg-challenge" aria-label="League review">
      <header>
        <h2>Did he kick it in?</h2>
        <span>
          {team}, {hold.scorer}
          {when ? `, ${when}` : ""}
        </span>
      </header>
      {hold.clip ? <ReplayRoom clip={hold.clip} why="kick" colors={colors} teams={teams} roster={roster} tag="Red ring: the man at the net" /> : null}
      <p className="lg-challenge__ask">
        <b>{hold.good ? "Called a goal on the ice." : "Called no goal on the ice."} The league is checking his skate.</b>
      </p>
      <div className="lg-challenge__do is-one">
        <button type="button" className="lg-btn is-lg" disabled={busy} onClick={go}>
          Hear the ruling
        </button>
      </div>
    </section>
  );
}

/** A call that went against you. One bark lifts the bench; keep barking and it costs two minutes. */
export function ArgueBar({ card, onArgue }) {
  const [busy, setBusy] = useState(0);
  const key = `${card.seq}-${card.n}`;
  return (
    <div className="lg-argue" role="alert">
      <p>
        <b>{card.text}</b>
        <span>{card.risk ? `Penalty risk: ${card.risk}%` : "No risk the first time"}</span>
      </p>
      <button
        type="button"
        className="lg-btn"
        disabled={busy === key}
        onClick={() => {
          setBusy(key);
          onArgue();
        }}
      >
        {card.n ? "Keep arguing" : "Argue the call"}
      </button>
    </div>
  );
}

function TeamHead({ side, teams, colors, children }) {
  const t = teams?.[side] || {};
  return (
    <div className="lg-pre__team" style={colors[side]?.card}>
      <TeamMark team={t} size={132} />
      <b>{t.name || t.abbr}</b>
      {children}
    </div>
  );
}
const Form = ({ form }) =>
  form?.length ? (
    <span className="lg-form" aria-label={`Last ${form.length} games`}>
      {form.map((f, i) => (
        <i key={i} className={`is-${f}`}>
          {f}
        </i>
      ))}
    </span>
  ) : null;

function LineRows({ lines, get }) {
  const row = (ids, label) => (
    <div className="lg-pre__line" key={label}>
      <small>{label}</small>
      {ids.map((id) => {
        const p = get(id);
        return (
          <span key={id}>
            <em>{p.number}</em>
            {p.last || p.short}
            {p.letter ? <u>{p.letter}</u> : null}
          </span>
        );
      })}
    </div>
  );
  return (
    <div className="lg-pre__lines">
      {(lines?.F || []).map((l, i) => row(l, `Line ${i + 1}`))}
      {(lines?.D || []).map((l, i) => row(l, `Pair ${i + 1}`))}
    </div>
  );
}

/** Four short pages before the puck drops: who is playing, both lineups, and the goalies. About 40 seconds, or skip it. */
const ROUNDS = ["", "Round 1", "Round 2", "Conference final", "Stanley Cup Final"];
/** "Round 1, game 3. TOR leads 2–0." */
export function seriesLine(x, teams) {
  const h = n0(x.home_wins);
  const a = n0(x.away_wins);
  const top = h >= a ? "home" : "away";
  const how = h === a ? (h ? `Series tied ${h}–${a}` : "") : `${teams?.[top]?.abbr || "Home"} leads ${Math.max(h, a)}–${Math.min(h, a)}`;
  return [`${ROUNDS[n0(x.round)] || "Playoffs"}, game ${n0(x.game_no)}`, how].filter(Boolean).join(". ");
}

export function PregameShow({ data, teams, colors, roster, userSide, rivalry, night, held, rafters, onCue, onSay, onMusic, onDone }) {
  const still = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
  const [film, setFilm] = useState(!still);
  const endFilm = useCallback(() => setFilm(false), []);
  const [page, setPage] = useState(0);
  const mine = userSide || "home";
  const them = other(mine);
  const get = (id) => roster.get(String(id)) || {};
  const lines = data?.lines || {};
  const pages = ["The matchup", ...(lines[mine]?.F?.length ? [`${teams?.[mine]?.abbr || "Your"} lineup`] : []), ...(lines[them]?.F?.length ? [`${teams?.[them]?.abbr || "Their"} lineup`] : []), ...(data?.goalies?.home?.player_id ? ["In goal"] : [])];
  const last = page >= pages.length - 1;
  useEffect(() => {
    if (held || film) return undefined;
    const id = setTimeout(() => (last ? onDone() : setPage((p) => p + 1)), page === 0 ? 7000 : 9000);
    return () => clearTimeout(id);
  }, [page, last, held, film, onDone]);
  const title = pages[page];
  const arena = teams?.home?.look?.arena?.name;
  const star = (s) => {
    const x = data?.leaders?.[s];
    const p = x && get(x.player_id);
    return x && x.pts ? (
      <div className="lg-pre__star">
        <PlayerHeadshot model player={{ ...p, player_id: x.player_id }} size="md" showFlag={false} teamColors={{ primary: colors[s]?.primary, secondary: colors[s]?.secondary }} />
        <span>
          <small>Leading scorer</small>
          <b>{p.name}</b>
          {x.g} goals, {x.a} assists
        </span>
      </div>
    ) : null;
  };
  if (film) return <PregameFilm data={data} teams={teams} colors={colors} roster={roster} userSide={userSide} rafters={rafters} night={night || rivalry} onCue={onCue} onSay={onSay} onMusic={onMusic} onDone={endFilm} />;
  return (
    <div className="lg-pre">
      <header>
        <h2>{title}</h2>
        <span>{night || rivalry || (arena ? `Live from ${arena}` : "Tonight")}</span>
      </header>
      <div className="lg-pre__body" key={page}>
        {page === 0 ? (
          <div className="lg-pre__vs">
            {["away", "home"].map((s, i) => (
              <React.Fragment key={s}>
                {i ? <span className="lg-pre__at">at</span> : null}
                <TeamHead side={s} teams={teams} colors={colors}>
                  {teams?.[s]?.record ? <strong>{teams[s].record}</strong> : null}
                  <Form form={teams?.[s]?.form} />
                </TeamHead>
              </React.Fragment>
            ))}
          </div>
        ) : title === "In goal" ? (
          <div className="lg-pre__vs">
            {["away", "home"].map((s, i) => {
              const g = data?.goalies?.[s] || {};
              const p = get(g.player_id);
              return (
                <React.Fragment key={s}>
                  {i ? <span className="lg-pre__at">vs</span> : null}
                  <div className="lg-pre__team" style={colors[s]?.card}>
                    <PlayerHeadshot model player={{ ...p, player_id: g.player_id }} size="lg" showFlag={false} teamColors={{ primary: colors[s]?.primary, secondary: colors[s]?.secondary }} />
                    <b>{p.name || "Goalie"}</b>
                    {g.gp ? (
                      <strong>
                        {g.sv} save %, {g.w} wins
                      </strong>
                    ) : (
                      <strong>First start of the season</strong>
                    )}
                  </div>
                </React.Fragment>
              );
            })}
          </div>
        ) : (
          (() => {
            const s = page === 1 && lines[mine]?.F?.length ? mine : them;
            return (
              <div className="lg-pre__roster">
                <div className="lg-pre__side" style={colors[s]?.card}>
                  <TeamMark team={teams?.[s]} size={96} />
                  {star(s)}
                </div>
                <LineRows lines={lines[s]} get={get} />
              </div>
            );
          })()
        )}
      </div>
      <footer>
        <div className="lg-pre__dots" role="tablist" aria-label="Pregame pages">
          {pages.map((t, i) => (
            <button key={t} type="button" role="tab" aria-selected={i === page} className={i === page ? "is-on" : ""} onClick={() => setPage(i)}>
              {t}
            </button>
          ))}
        </div>
        <button type="button" className="lg-btn is-lg" onClick={onDone}>
          Drop the puck
        </button>
      </footer>
    </div>
  );
}

/** Goals in the order they were scored, under the period they came in. */
function GoalList({ goals, teams, empty = "No goals." }) {
  if (!goals.length) return <p className="lg-goals__none">{empty}</p>;
  let p = null;
  return (
    <ol className="lg-goals">
      {goals.map((e) => {
        const head = e.period !== p ? periodWord(e.period) : null;
        p = e.period;
        const kind = e.meta?.strength_engine === "PP" ? "Power play" : e.meta?.strength_engine === "SH" ? "Short-handed" : e.empty_net ? "Empty net" : "";
        return (
          <React.Fragment key={e.seq}>
            {head ? <li className="lg-goals__per">{head}</li> : null}
            <li>
              <time>{e.clock}</time>
              <TeamMark team={teams?.[e.side]} size={28} />
              <span>
                <b>{e.shooter_name || "Goal"}</b>
                <small>{[(e.assist_names || []).length ? `from ${e.assist_names.join(" and ")}` : "unassisted", kind].filter(Boolean).join(" · ")}</small>
              </span>
              {e.score_after ? (
                <strong>
                  {e.score_after.away}–{e.score_after.home}
                </strong>
              ) : null}
            </li>
          </React.Fragment>
        );
      })}
    </ol>
  );
}

function BigScore({ teams, colors, score, winner }) {
  return (
    <div className="lg-bigscore">
      {["away", "home"].map((s) => (
        <div key={s} className={winner === s ? "is-win" : ""} style={colors[s]?.card}>
          <TeamMark team={teams?.[s]} size={84} />
          <b>{teams?.[s]?.abbr}</b>
          <strong>{n0(score?.[s])}</strong>
        </div>
      ))}
    </div>
  );
}

function Compare({ rows }) {
  return (
    <div className="lg-cmp">
      {rows.map(([label, a, h]) => (
        <div key={label}>
          <b className={n0(a) > n0(h) ? "is-lead" : ""}>{a}</b>
          <span>{label}</span>
          <b className={n0(h) > n0(a) ? "is-lead" : ""}>{h}</b>
        </div>
      ))}
    </div>
  );
}

const STAR = ["1st star", "2nd star", "3rd star"];
export function Stars({ stars, teams, colors }) {
  if (!stars.length) return null;
  return (
    <ol className="lg-tri">
      {stars.slice(0, 3).map((s, i) => (
        <li key={s.id}>
          <small>{STAR[i]}</small>
          <PlayerHeadshot model player={s.face} size="md" showFlag={false} teamColors={{ primary: colors[s.side]?.primary, secondary: colors[s.side]?.secondary }} />
          <b>{s.name}</b>
          <span>
            {teams?.[s.side]?.abbr} · {s.line}
          </span>
        </li>
      ))}
    </ol>
  );
}

export function Intermission({ period, score, sog, stats, goals, stars, teams, colors, roster, rafters, booth, onCue, onSay, onHush, onPlan, onGo, waiting }) {
  const next = n0(period) + 1;
  const nx = periodWord(next);
  const [driving, setDriving] = useState(false);
  const start = `Start ${next === 4 || next === 5 ? nx.toLowerCase() : `the ${nx}`}`;
  // the crew talks its way through the break, one line after the other
  const [talk, setTalk] = useState(null);
  const say = useRef(null);
  say.current = onSay;
  const hush = useRef(null);
  hush.current = onHush;
  const first = booth?.[0]?.id;
  useEffect(() => {
    if (!first) return undefined;
    let id = 0;
    let i = 0;
    const next = () => {
      const l = booth[i];
      if (!l) {
        setTalk(null);
        return;
      }
      setTalk(l);
      say.current?.(l);
      i += 1;
      id = setTimeout(next, (l.dur || 3) * 1000 + (booth[i] && booth[i].speaker === l.speaker ? 700 : 260));
    };
    id = setTimeout(next, 900);
    return () => {
      clearTimeout(id);
      hush.current?.();
    };
  }, [first]); // eslint-disable-line react-hooks/exhaustive-deps
  const seat = talk?.speaker === "color" ? "color" : talk?.speaker === "pa" ? "pa" : "pbp";
  return (
    <div className={`lg-inter${driving ? " is-driving" : ""}`}>
      <Zamboni teams={teams} colors={colors} roster={roster} rafters={rafters} driving={driving} onDrive={setDriving} onCue={onCue} />
      <div className="lg-inter__crew">
        <span className={seat === "pbp" && talk ? "is-on" : ""}>Play-by-play</span>
        <span className={seat === "color" && talk ? "is-on" : ""}>Analyst</span>
        <p aria-live="polite">{talk?.text || ""}</p>
        <button type="button" className="lg-btn is-lg" onClick={() => setDriving((v) => !v)}>
          {driving ? "Hand back the keys" : "Drive the Zamboni"}
        </button>
        {driving ? (
          <button type="button" className="lg-btn is-lg" onClick={onGo} disabled={waiting}>
            {start}
          </button>
        ) : null}
      </div>
    <div className="lg-break" hidden={driving}>
      <h2>End of the {n0(period) === 4 ? "overtime" : periodWord(period)}</h2>
      <BigScore teams={teams} colors={colors} score={score} />
      <div className="lg-break__cols">
        <section>
          <h3>Goals</h3>
          <GoalList goals={goals} teams={teams} empty="No goals yet." />
        </section>
        <section>
          <h3>So far</h3>
          <Compare
            rows={[
              ["Shots on goal", n0(sog.away), n0(sog.home)],
              ["Best chances", n0(stats?.away?.hd_chances), n0(stats?.home?.hd_chances)],
              ["Penalty minutes", n0(stats?.away?.pim), n0(stats?.home?.pim)],
            ]}
          />
          <Stars stars={stars} teams={teams} colors={colors} />
        </section>
      </div>
      <footer>
        <button type="button" className="lg-btn is-ghost is-lg" onClick={onPlan}>
          Change lines or plan
        </button>
        <button type="button" className="lg-btn is-lg" onClick={onGo} disabled={waiting}>
          {start}
        </button>
      </footer>
    </div>
    </div>
  );
}

export function FinalCard({ decision, score, sog, stats, goals, shootout, stars, teams, colors, winner, userSide, saveState, onContinue, onRetry }) {
  const word = decision && decision !== "REG" ? (decision === "SO" ? "Final, shootout" : "Final, overtime") : "Final";
  const periods = [...new Set([1, 2, 3, ...goals.map((g) => Math.min(4, n0(g.period))).filter((p) => p === 4)])]; // every overtime in one column
  const lost = winner === "home" ? "away" : "home";
  const decider = shootout.length ? null : goals.filter((g) => g.side === winner)[n0(score?.[lost])]; // the goal that beat them
  const outcome = userSide ? (winner === userSide ? "You win" : "You lose") : "";
  const pp = (s) => (stats?.[s]?.pp_opps !== undefined ? `${n0(stats[s].pp_goals)} of ${n0(stats[s].pp_opps)}` : "–");
  return (
    <div className="lg-break is-final">
      <h2>
        {word}
        {outcome ? <em className={winner === userSide ? "is-win" : ""}>{outcome}</em> : null}
      </h2>
      <BigScore teams={teams} colors={colors} score={score} winner={winner} />
      <table className="lg-linescore">
        <thead>
          <tr>
            <th aria-label="Team" />
            {periods.map((p) => (
              <th key={p}>{p === 4 ? "OT" : p}</th>
            ))}
            {shootout.length ? <th>SO</th> : null}
            <th>Total</th>
          </tr>
        </thead>
        <tbody>
          {["away", "home"].map((s) => (
            <tr key={s}>
              <th>{teams?.[s]?.abbr}</th>
              {periods.map((p) => (
                <td key={p}>{goals.filter((g) => g.side === s && Math.min(4, n0(g.period)) === p).length}</td>
              ))}
              {shootout.length ? <td>{shootout.filter((x) => x.side === s && String(x.outcome).toUpperCase() === "GOAL").length}</td> : null}
              <td className="is-total">{n0(score?.[s])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="lg-break__cols">
        <section>
          <h3>
            Goals
            {decider?.shooter_name ? <small>Winner: {decider.shooter_name}</small> : null}
          </h3>
          <GoalList goals={goals} teams={teams} />
        </section>
        <section>
          <h3>Three stars</h3>
          <Stars stars={stars} teams={teams} colors={colors} />
          <Compare
            rows={[
              ["Shots on goal", n0(sog.away), n0(sog.home)],
              ["Power play", pp("away"), pp("home")],
              ["Best chances", n0(stats?.away?.hd_chances), n0(stats?.home?.hd_chances)],
            ]}
          />
        </section>
      </div>
      <footer>
        {saveState === "failed" ? (
          <>
            <span className="lg-break__save is-bad">The result did not save.</span>
            <button type="button" className="lg-btn is-lg" onClick={onRetry}>
              Save again
            </button>
          </>
        ) : (
          <>
            <span className="lg-break__save">{saveState === "saved" ? "Result saved." : "Saving the result and playing the rest of the league's games…"}</span>
            <button type="button" className="lg-btn is-lg" onClick={onContinue} disabled={saveState !== "saved"}>
              Continue
            </button>
          </>
        )}
      </footer>
    </div>
  );
}
