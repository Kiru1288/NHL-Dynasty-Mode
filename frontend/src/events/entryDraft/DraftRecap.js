import React, { useMemo, useState } from "react";
import PlayerFace from "../../components/PlayerFace";
import { Rating, Tabs, TeamLogo } from "../../components/kit";
import { FrontPage } from "./DraftNight";
import "./DraftRecap.css";

/* The morning after the draft: your grade and why, every pick, every club. Grades come from services/draft_grades.py. */

const list = (v) => (Array.isArray(v) ? v : []);
const nth = (n) => `${n}${["th", "st", "nd", "rd"][(n % 100 - 20) % 10] || ["th", "st", "nd", "rd"][n % 100] || "th"}`;
const tone = (letter) => ({ A: "is-good", B: "is-fine", C: "is-mid" }[String(letter || "")[0]] || "is-bad");
const club = (id, name) => ({ team_id: id, name, abbr: String(name || id || "").split(" ").pop() });
const pid = (p) => String(p?.prospect_id ?? "");
const slotOf = (p) => Number(p?.overall_pick || 0);

function Grade({ letter, className = "" }) {
  return <b className={`rcp-mark ${tone(letter)} ${className}`}>{letter || "–"}</b>;
}

function Verdict({ r, team, year }) {
  const parts = list(r.grade_breakdown);
  return (
    <header className="rcp-top">
      <div className={`rcp-grade ${tone(r.user_grade)}`}>
        <strong aria-label={`Draft grade ${r.user_grade}`}>{r.user_grade}</strong>
        <span>{r.user_grade_score} out of 100</span>
        <span>{r.user_class_rank}</span>
      </div>
      <div className="rcp-why">
        <p className="rcp-club"><TeamLogo team={team} />{team.name} {year} draft</p>
        <h2>{r.grade_headline || r.grade_summary}</h2>
        <ul>
          {parts.map((p) => (
            <li key={p.key} className={tone(p.letter)}>
              <span>{p.label}<small>{p.weight}% of the grade</small></span>
              <i><s style={{ width: `${Math.max(4, Math.min(100, (p.value - 40) / 0.6))}%` }} /></i>
              <Grade letter={p.letter} />
              <p>{p.note}</p>
            </li>
          ))}
        </ul>
      </div>
    </header>
  );
}

function PickRow({ pick, grade, on, onClick, withTeam }) {
  return (
    <button type="button" className={`rcp-row${on ? " is-on" : ""}`} aria-pressed={on} onClick={onClick}>
      <span className="rcp-no">{slotOf(pick)}</span>
      {withTeam ? <TeamLogo team={club(pick.team_id, pick.team_name)} /> : null}
      <span className="rcp-who has-face"><PlayerFace p={pick} size={44} /><b>{pick.prospect_name}</b><small>{[pick.position, `round ${pick.round}`, pick.development_path].filter(Boolean).join(", ")}</small></span>
      <Rating ovr={pick.drafted_overall} pot={pick.drafted_potential} />
      <Grade letter={grade?.letter} />
    </button>
  );
}

function PickPanel({ pick, grade, instead, mine, score, letter, onOpen }) {
  const [swap, setSwap] = useState(null);
  const other = list(instead).find((x) => pid(x) === swap);
  return (
    <aside className="rcp-panel" key={pid(pick)}>
      <header>
        <Grade letter={grade?.letter} className="is-big" />
        <PlayerFace p={pick} size={76} />
        <div>
          <h3>{pick.prospect_name}</h3>
          <p>{[pick.position, pick.age ? `${pick.age} years old` : "", `${nth(slotOf(pick))} overall`].filter(Boolean).join(", ")}</p>
        </div>
        <Rating ovr={pick.drafted_overall} pot={pick.drafted_potential} className="is-big" />
      </header>
      <p className="rcp-say">{grade?.why}</p>
      <dl>
        <div><dt>Board rank</dt><dd>{pick.public_rank_at_pick || pick.final_rank || "–"}</dd></div>
        <div><dt>NHL in</dt><dd>{pick.nhl_eta != null ? `${pick.nhl_eta} year${Number(pick.nhl_eta) === 1 ? "" : "s"}` : "–"}</dd></div>
        <div><dt>Risk</dt><dd>{pick.risk_score || "–"}</dd></div>
      </dl>
      <button type="button" className="rcp-btn" onClick={() => onOpen(pick)}>Open his file</button>
      {mine && list(instead).length ? (
        <section className="rcp-swap">
          <h4>Who else was there<small>Tap one to see your grade with him instead</small></h4>
          {list(instead).map((x) => (
            <button key={pid(x)} type="button" className={`rcp-alt${swap === pid(x) ? " is-on" : ""}`} aria-pressed={swap === pid(x)} onClick={() => setSwap(swap === pid(x) ? null : pid(x))}>
              <span className="rcp-who"><b>{x.name}</b><small>{x.position}, went {nth(x.taken)} to {x.team_name}</small></span>
              <Rating ovr={x.overall} pot={x.potential} />
            </button>
          ))}
          {other ? (
            <p className={`rcp-if ${other.change > 0 ? "is-bad" : "is-good"}`} role="status">
              <Grade letter={letter} /><span>to</span><Grade letter={other.letter} />
              <b>{other.change > 0 ? `He would have been worth ${other.change} more point${other.change === 1 ? "" : "s"}.` : other.change < 0 ? `You did better. He would have cost ${-other.change} point${other.change === -1 ? "" : "s"}.` : `No difference. Still ${score}.`}</b>
            </p>
          ) : null}
        </section>
      ) : null}
    </aside>
  );
}

function Split({ picks, grades, r, mine, onOpen, empty, withTeam }) {
  const [on, setOn] = useState("");
  const pick = picks.find((p) => pid(p) === on) || picks[0];
  if (!pick) return <p className="rcp-none">{empty}</p>;
  return (
    <div className="rcp-split">
      <div className="rcp-list">
        {picks.map((p) => <PickRow key={pid(p)} pick={p} grade={grades[pid(p)]} on={p === pick} onClick={() => setOn(pid(p))} withTeam={withTeam} />)}
      </div>
      <PickPanel key={pid(pick)} pick={pick} grade={grades[pid(pick)]} instead={r.instead?.[pid(pick)]} mine={mine} score={r.user_grade_score} letter={r.user_grade} onOpen={onOpen} />
    </div>
  );
}

function Clubs({ r, all, uid, onOpen }) {
  const rows = list(r.team_grades);
  const [on, setOn] = useState(() => String((rows.find((t) => String(t.team_id) !== uid) || {}).team_id || ""));
  const team = rows.find((t) => String(t.team_id) === on);
  return (
    <div className="rcp-split is-clubs">
      <ol className="rcp-clubs">
        {rows.map((t) => (
          <li key={t.team_id}>
            <button type="button" className={`${String(t.team_id) === on ? "is-on" : ""}${String(t.team_id) === uid ? " is-me" : ""}`} aria-pressed={String(t.team_id) === on} onClick={() => setOn(String(t.team_id))}>
              <span>{t.rank}</span><TeamLogo team={club(t.team_id, t.team_name)} /><b>{t.team_name}</b><Grade letter={t.letter} />
            </button>
          </li>
        ))}
      </ol>
      {team ? (
        <section className="rcp-team">
          <h3>{team.team_name}<small>{team.score} out of 100, {team.picks} pick{team.picks === 1 ? "" : "s"}</small></h3>
          <p className="rcp-parts">{list(team.parts).map((p) => <span key={p.key}>{p.label}<Grade letter={p.letter} /></span>)}</p>
          {all.filter((p) => String(p.team_id) === on).map((p) => <PickRow key={pid(p)} pick={p} grade={r.pick_grades?.[pid(p)]} on={false} onClick={() => onOpen(p)} />)}
        </section>
      ) : null}
    </div>
  );
}

function Board({ r, all, onOpen }) {
  const [round, setRound] = useState(1);
  const rounds = [...new Set(all.map((p) => Number(p.round)))].sort((a, b) => a - b);
  return (
    <>
      <div className="rcp-rounds" role="group" aria-label="Round">
        {rounds.map((n) => <button key={n} type="button" className={n === round ? "is-on" : ""} aria-pressed={n === round} onClick={() => setRound(n)}>Round {n}</button>)}
      </div>
      <Split key={round} picks={all.filter((p) => Number(p.round) === round)} grades={r.pick_grades || {}} r={r} onOpen={onOpen} withTeam empty="No picks in this round." />
    </>
  );
}

function Talk({ r, night, onOpen, uid }) {
  const gap = (p) => slotOf(p) - Number(p.public_rank_at_pick || p.final_rank || slotOf(p));
  const col = (title, note, rows) => (
    <section className="rcp-talk">
      <h3>{title}<small>{note}</small></h3>
      {rows.length ? rows.slice(0, 6).map((p) => (
        <button key={pid(p)} type="button" className={`rcp-alt${String(p.team_id) === uid ? " is-me" : ""}`} onClick={() => onOpen(p)}>
          <TeamLogo team={club(p.team_id, p.team_name)} />
          <span className="rcp-who"><b>{p.prospect_name}</b><small>Ranked {p.public_rank_at_pick || p.final_rank}, went {nth(slotOf(p))}</small></span>
          <em>{Math.abs(gap(p))} spots</em>
        </button>
      )) : <p className="rcp-none">Nobody this year.</p>}
    </section>
  );
  const left = list(r.still_on_board);
  return (
    <>
      <FrontPage night={night} />
      <div className="rcp-three">
        {col("Fell the furthest", "Taken later than ranked", list(r.best_steals))}
        {col("Went the earliest", "Taken before their rank", list(r.biggest_reaches))}
        <section className="rcp-talk">
          <h3>Never picked<small>The good ones reach the open market in free agency</small></h3>
          {left.length ? left.slice(0, 6).map((p) => (
            <p key={p.name} className="rcp-alt"><span className="rcp-who"><b>{p.name}</b><small>{p.position}</small></span><em>{p.projected_rank ? `Ranked ${p.projected_rank}` : "Unranked"}</em></p>
          )) : <p className="rcp-none">Everybody on the board was taken.</p>}
        </section>
      </div>
    </>
  );
}

export default function DraftRecap({ draft, completed, userPicks, draftOrder, userTeamId, onContinue, onOpen }) {
  const r = draft?.recap || {};
  const uid = String(userTeamId || "");
  const [tab, setTab] = useState("mine");
  const all = useMemo(() => list(completed).slice().sort((a, b) => slotOf(a) - slotOf(b)), [completed]);
  // The recap's own rows carry a little more (age, handedness) than the live ones.
  const mine = useMemo(() => {
    const full = new Map(list(r.user_picks).map((p) => [pid(p), p]));
    return list(userPicks).map((p) => ({ ...p, ...full.get(pid(p)) })).sort((a, b) => slotOf(a) - slotOf(b));
  }, [userPicks, r.user_picks]);
  const name = mine[0]?.team_name || list(draftOrder).find((s) => String(s.team_id) === uid)?.team_name || "";
  return (
    <div className="dk rcp">
      {mine.length ? <Verdict r={r} team={club(uid, name)} year={draft?.draft_year} /> : (
        <header className="rcp-top is-empty"><h2>You did not make a pick this year</h2><p>There is nothing to grade. See how the other clubs did below.</p></header>
      )}
      <Tabs label="Draft recap" value={tab} onChange={setTab} items={[["mine", "Your picks"], ["clubs", "All 32 clubs"], ["board", "Every pick"], ["talk", "Talk of the draft"]]} />
      <main>
        {tab === "mine" ? <Split picks={mine} grades={r.pick_grades || {}} r={r} mine onOpen={onOpen} empty="You did not make a pick this year." /> : null}
        {tab === "clubs" ? <Clubs r={r} all={all} uid={uid} onOpen={onOpen} /> : null}
        {tab === "board" ? <Board r={r} all={all} onOpen={onOpen} /> : null}
        {tab === "talk" ? <Talk r={r} night={draft?.night} onOpen={onOpen} uid={uid} /> : null}
      </main>
      <footer><button type="button" className="rcp-go" onClick={onContinue}>Continue the offseason</button></footer>
    </div>
  );
}
