import React, { useCallback, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { challengeAction, getChallenges, rollChallenge } from "../../services/franchiseService";
import { useGameUI } from "../../game/GameUIContext";
import { Tabs, TeamLogo } from "../kit";
import ChallengeMaker from "./ChallengeMaker";
import "./ChallengeRoom.css";

/* Setup sheet: pick a challenge start, share one, or make one (backend: services/challenges.py, challenge_maker.py). */

export const HARD = ["", "Easy", "Fair", "Hard", "Very hard", "Brutal"];
const GROUPS = [["all", "All"], ["roster", "Broken rosters"], ["rules", "House rules"], ["goals", "Big goals"], ["nightmare", "Nightmares"]];
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const said = (e, dflt) => e?.response?.data?.message || dflt;

function Hardness({ stars }) {
  return <span className={`chr-hard is-${stars}`}>{HARD[stars]}</span>;
}

function Row({ c, on, onClick }) {
  return (
    <button type="button" className={`chr-row${on ? " is-on" : ""}`} aria-pressed={on} onClick={onClick}>
      {c.community ? <TeamLogo team={c.club} /> : null}
      <span><b>{c.title}</b><small>{c.community ? `By ${c.maker}${c.mine ? " (you)" : ""}` : c.goal}</small></span>
      {c.best ? <em>Beaten</em> : null}
      <Hardness stars={c.stars} />
    </button>
  );
}

function CopyCode({ code }) {
  const [state, setState] = useState("");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setState("done");
    } catch {
      setState("hand"); // no clipboard here: show the code so it can be selected
    }
  };
  return (
    <>
      <button type="button" onClick={copy}>{state === "done" ? "Code copied" : "Copy the code"}</button>
      {state === "hand" ? <textarea readOnly value={code} aria-label="Challenge code" onFocus={(e) => e.target.select()} /> : null}
    </>
  );
}

function Detail({ c, onPlay, onEdit, act }) {
  const [sure, setSure] = useState(false);
  return (
    <article className="chr-detail">
      <header>
        {c.community ? <TeamLogo team={c.club} /> : null}
        <div>
          <h2>{c.title}</h2>
          {c.community ? <p>Made by {c.maker}</p> : null}
        </div>
        <Hardness stars={c.stars} />
      </header>
      <p className="chr-goal">{c.goal}</p>
      {c.pitch ? <p className="chr-pitch">{c.pitch}</p> : null}
      <button type="button" className="chr-play" onClick={() => onPlay(c)}>Play this challenge</button>
      {c.community ? (
        <p className={`chr-proof${c.proof ? " is-done" : ""}`}>
          {c.proof ? `${c.mine ? "You have" : `${c.maker} has`} beaten it, in ${plural(c.proof.seasons, "season")}.` : `${c.mine ? "You have" : `${c.maker} has`} not beaten it yet. It might be impossible.`}
          {" "}{c.tries ? `Your record: ${plural(c.tries, "try").replace("trys", "tries")}, ${plural(c.wins, "win")}.` : "You have not tried it."}
        </p>
      ) : null}
      {c.best ? <p className="chr-proof is-done">Your best: {c.best.medal}, {plural(c.best.seasons, "season")}, {c.best.club}.</p> : null}
      <div className="chr-cols">
        <section>
          <h3>Rules</h3>
          <ul>{c.rules.map((r) => <li key={r}>{r}</li>)}</ul>
        </section>
        <section>
          <h3>Medals</h3>
          <ul>{c.medals.map((m) => <li key={m.medal}><b className={`is-${m.medal}`}>{m.medal}</b>{m.text}</li>)}</ul>
        </section>
        {c.changes?.length ? (
          <section className="is-wide">
            <h3>What is different about the club</h3>
            <ul>{c.changes.map((t) => <li key={t}>{t}</li>)}</ul>
          </section>
        ) : null}
      </div>
      <p className="chr-more">Every season also brings three jobs and a dare. They pay points, and points buy a way past the rules.</p>
      {c.community ? (
        <footer>
          <CopyCode key={c.id} code={c.code} />
          {c.mine ? <button type="button" onClick={() => onEdit(c)}>Change it</button> : (
            <button type="button" className={c.like > 0 ? "is-on" : ""} aria-pressed={c.like > 0} onClick={() => act({ do: "like", id: c.id, like: c.like > 0 ? 0 : 1 })}>{c.like > 0 ? "You like this one" : "Like it"}</button>
          )}
          <button type="button" className={sure ? "is-bad" : ""} onClick={() => (sure ? act({ do: "delete", id: c.id }) : setSure(true))}>{sure ? "Yes, delete it" : "Delete"}</button>
        </footer>
      ) : null}
    </article>
  );
}

function AddCode({ act }) {
  const [code, setCode] = useState("");
  const [note, setNote] = useState(null);
  const add = async (e) => {
    e.preventDefault();
    const res = await act({ do: "add", code });
    setNote(res.error ? { bad: true, text: res.error } : { text: `Added: ${res.done.title} by ${res.done.maker}.` });
    if (!res.error) setCode("");
  };
  return (
    <form className="chr-add" onSubmit={add}>
      <label htmlFor="chr-code">Got a code from someone?</label>
      <input id="chr-code" value={code} onChange={(e) => { setCode(e.target.value); setNote(null); }} placeholder="Paste it here" autoComplete="off" spellCheck="false" />
      <button type="submit" disabled={!code.trim()}>Add it</button>
      {note ? <p role="status" className={note.bad ? "is-bad" : "is-good"}>{note.text}</p> : null}
    </form>
  );
}

const seed = () => Math.random().toString(36).slice(2, 10);

function Today({ data, onPlay, act }) {
  const [level, setLevel] = useState(3);
  const [mine, setMine] = useState(null);
  const [err, setErr] = useState("");
  const roll = async (n) => {
    setLevel(n);
    setErr("");
    try { setMine(await rollChallenge(n, seed())); } catch { setErr("It did not come up. Is the game server running?"); }
  };
  return (
    <div className="chr-pair">
      <section>
        <div className="chr-head"><h2>Today&apos;s challenge</h2><p>The same for everybody today. Tomorrow it is gone.</p></div>
        {data?.today ? <Detail c={data.today} onPlay={onPlay} act={act} /> : null}
      </section>
      <section>
        <div className="chr-head">
          <h2>Surprise me</h2>
          <p>Pick how hard. The game makes one up on the spot.</p>
          <div className="chr-levels">{[1, 2, 3, 4, 5].map((n) => <button key={n} type="button" className={mine && level === n ? "is-on" : ""} onClick={() => roll(n)}>{HARD[n]}</button>)}</div>
          {err ? <p className="is-bad" role="status">{err}</p> : null}
        </div>
        {mine ? <Detail key={mine.id} c={mine} onPlay={onPlay} act={act} /> : null}
        {mine ? <button type="button" className="chr-again" onClick={() => roll(level)}>Give me another one</button> : null}
      </section>
    </div>
  );
}

function Runs({ rows }) {
  if (!rows.length) return <section className="chr-none"><h2>No runs yet</h2><p>Every challenge you finish or lose is kept here with its score.</p></section>;
  const best = Math.max(...rows.map((r) => r.score));
  return (
    <section className="chr-runs">
      <header><h2>Your runs</h2><p>Best score: <b>{best.toLocaleString()}</b></p></header>
      <ol>
        {rows.map((r, i) => (
          <li key={`${r.when}-${r.id}-${i}`}>
            <TeamLogo team={r.club} />
            <span><b>{r.title}</b><small>{r.when}. {plural(r.seasons, "season")}, {plural(r.cups, "Cup")}, {plural(r.jobs, "job")} done</small></span>
            <em className={r.medal ? `is-${r.medal}` : "is-none"}>{r.medal || "Lost"}</em>
            <strong>{r.score.toLocaleString()}</strong>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default function ChallengePicker({ value, onPick }) {
  const { challengeRoom, setChallengeRoom } = useGameUI();
  const [open, setOpen] = useState(Boolean(challengeRoom));   // the main menu's Challenges button lands here
  useEffect(() => { if (challengeRoom) setChallengeRoom(false); }, [challengeRoom, setChallengeRoom]);
  const [tab, setTab] = useState("today");
  const [group, setGroup] = useState("all");
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [on, setOn] = useState("");
  const [draft, setDraft] = useState(null);

  useEffect(() => {
    if (!open) return undefined;
    getChallenges().then((d) => { setData(d); setErr(""); }).catch(() => setErr("The challenges did not load. Is the game server running?"));
    const esc = (e) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [open]);

  const act = useCallback(async (body) => {
    try {
      const res = await challengeAction(body);
      setData((d) => ({ ...d, maker: res.maker, community: res.community }));
      if (res.done) setOn(res.done.id);
      return res;
    } catch (e) {
      return { error: said(e, "That did not work. Is the game server running?") };
    }
  }, []);

  const play = (c) => { onPick(c); setOpen(false); };
  const go = (next) => { setTab(next); setDraft(null); setOn(""); };
  const house = data?.challenges || [];
  const rows = (tab === "community" ? data?.community : house.filter((x) => group === "all" || x.group === group)) || [];
  const c = rows.find((x) => x.id === on) || rows.find((x) => x.id === value?.id) || rows[0];
  const room = open ? (
    <div className="dk chr" role="dialog" aria-modal="true" aria-label="Challenges">
      <header className="chr-top">
        <h1>Challenges</h1>
        <Tabs label="Challenges" value={tab} onChange={go} items={[["today", "Today"], ["house", "From the game"], ["community", "Community"], ["make", "Make one"], ["runs", "Your runs"]]} />
        {value ? <button type="button" onClick={() => play(null)}>Play without one</button> : null}
        <button type="button" onClick={() => setOpen(false)}>Back</button>
      </header>
      <main key={tab}>
        {err ? <p className="chr-none">{err}</p> : null}
        {tab === "today" ? <Today data={data} onPlay={play} act={act} /> : tab === "runs" ? <Runs rows={data?.runs || []} /> : tab === "make" ? (
          <ChallengeMaker countries={data?.countries} start={draft} maker={data?.maker || ""} act={act} onDone={(id) => { setTab("community"); setDraft(null); setOn(id); }} />
        ) : (
          <>
            {tab === "community" ? <AddCode act={act} /> : (
              <div className="chr-groups">
                {GROUPS.map(([k, t]) => <button key={k} type="button" className={group === k ? "is-on" : ""} aria-pressed={group === k} onClick={() => { setGroup(k); setOn(""); }}>{t}</button>)}
                {house.length ? <p>{house.filter((x) => x.best).length} of {house.length} beaten</p> : null}
              </div>
            )}
            {c ? (
              <div className="chr-split">
                <div className="chr-list">{rows.map((x) => <Row key={x.id} c={x} on={x === c} onClick={() => setOn(x.id)} />)}</div>
                <Detail key={c.id} c={c} onPlay={play} act={act} onEdit={(x) => { setDraft(x); setTab("make"); }} />
              </div>
            ) : data && tab === "community" ? (
              <section className="chr-none">
                <h2>No community challenges yet</h2>
                <p>Build a club, set the rules and send the code to a friend. When they send you one, paste it above.</p>
                <button type="button" className="chr-play" onClick={() => go("make")}>Make the first one</button>
              </section>
            ) : null}
          </>
        )}
      </main>
    </div>
  ) : null;

  return (
    <>
      <button type="button" className={`chp-open${value ? " is-on" : ""}`} onClick={() => setOpen(true)}>
        <strong>{value ? value.title : "Challenges"}</strong>
        <span>{value ? value.goal : "Play one from the community, or make your own"}</span>
      </button>
      {room ? createPortal(room, document.body) : null}
    </>
  );
}
