import React, { useCallback, useEffect, useState } from "react";
import { api } from "../../services/api";
import { arr, Face, TeamMark } from "./benchBuzzShared";
import "../kit/LifeStories.css";

/* Player lives: the storylines running at your club, and how every player feels, what he
   wants and what he dreads. All of it comes from services/life_stories and life_wants. */

const STEPS = [["start", "How it began"], ["turn", "Turning point"], ["end", "How it ended"]];
const MOOD_ORDER = { bad: 0, warn: 1, neutral: 2, good: 3 };

export function Track({ story }) {
  const said = new Map(arr(story.chapters).map((c) => [c.chapter, c]));
  return (
    <ol className="lfs-track">
      {STEPS.map(([key, label], i) => {
        const c = said.get(key);
        const tone = key === "turn" ? (story.good ? "is-good" : "is-bad") : key === "end" ? (story.grade >= 3 ? "is-good" : "is-bad") : "";
        const open = !c && (i === 0 || said.has(STEPS[i - 1][0]));
        return (
          <li key={key} className={c ? tone : "is-todo"}>
            <small>{label}</small>
            {c ? <b>{c.head}</b> : <b>{open ? "Still to come" : "Later"}</b>}
            {c ? <p>{c.text}</p> : null}
            {c?.effect ? <em>{c.effect}</em> : null}
          </li>
        );
      })}
    </ol>
  );
}

function Story({ story, onChoose, busy, onOpen }) {
  const read = arr(story.chapters).find((c) => c.chapter === "turn")?.note;
  return (
    <article className={`lfs-story ${story.choices.length ? "is-asking" : ""}`}>
      <header>
        <Face row={story} px={56} />
        <div>
          <h3>{story.title}</h3>
          <button type="button" className="lfs-name" onClick={() => onOpen(story.player_id)}>{story.name}</button>
        </div>
        <TeamMark teamId={story.team_id} abbr={story.team} />
      </header>
      <Track story={story} />
      {story.choices.length ? (
        <div className="lfs-ask">
          <p><b>What do you do?</b> {read} {story.days_left ? `He will settle it alone in ${story.days_left} day${story.days_left === 1 ? "" : "s"}.` : ""}</p>
          <div>
            {story.choices.map((c) => (
              <button key={c.id} type="button" disabled={busy} onClick={() => onChoose(story.event_id, c.id)}>{c.label}</button>
            ))}
          </div>
        </div>
      ) : story.choice ? <p className="lfs-did">You chose: {story.choice}</p> : null}
    </article>
  );
}

export default function LifeDesk({ onChoose, onOpenPlayer }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [who, setWho] = useState("club");
  const [sort, setSort] = useState("best");
  const load = useCallback(
    () => api.get("/api/franchise/life-stories", { timeout: 20000 })
      .then((r) => { setD(r.data); setErr(""); })
      .catch((e) => setErr(e?.response?.status === 404 ? "Restart the game server to open this page." : "Could not load the players. Try again.")),
    []
  );
  useEffect(() => { load(); }, [load]);
  const choose = async (id, choice) => {
    setBusy(true);
    try {
      await onChoose(id, choice);
      await load();
    } finally {
      setBusy(false);
    }
  };
  if (!d) return <section className="lfs"><p className="lfs-none">{err || "Loading..."}</p></section>;
  const club = who === "club";
  const running = arr(club ? d.yours : d.league);
  const over = arr(club ? d.finished : d.league_finished);
  const people = [...arr(d.people)].sort((a, b) =>
    sort === "best" ? 0 : sort === "low" ? MOOD_ORDER[a.tone] - MOOD_ORDER[b.tone] || a.morale - b.morale : b.morale - a.morale);
  return (
    <section className="lfs">
      <header className="lfs-head">
        <h2>{club ? "What your players are going through" : "What the league's stars are going through"}</h2>
        <div role="group" aria-label="Whose stories">
          {[["club", "Your club"], ["league", "Other clubs"]].map(([k, l]) => (
            <button key={k} type="button" aria-pressed={who === k} className={who === k ? "is-on" : ""} onClick={() => setWho(k)}>{l}</button>
          ))}
        </div>
      </header>
      {running.length ? (
        <div className="lfs-stories">
          {running.map((x) => <Story key={x.id} story={x} busy={busy} onChoose={choose} onOpen={onOpenPlayer} />)}
        </div>
      ) : <p className="lfs-none">No storyline is running. Play a few days and one will start.</p>}

      {club ? (
        <div className="lfs-people">
          <header>
            <h2>How they feel</h2>
            <label>Show first
              <select value={sort} onChange={(e) => setSort(e.target.value)}>
                <option value="best">Best players</option>
                <option value="low">Unhappiest</option>
                <option value="high">Happiest</option>
              </select>
            </label>
          </header>
          <ul>
            <li className="lfs-cols" aria-hidden><span>Player</span><span>OVR</span><span>Mood</span><span>Wants to</span><span>Dreads</span></li>
            {people.map((p) => (
              <li key={p.player_id}>
                <span className="lfs-who">
                  <Face row={p} px={40} />
                  <span><button type="button" className="lfs-name" onClick={() => onOpenPlayer(p.player_id)}>{p.name}</button><small>{p.pos}, age {p.age}</small></span>
                </span>
                <b className="lfs-ovr">{p.overall}</b>
                <span className={`lfs-mood is-${p.tone}`}><b>{p.mood}</b><small>{p.why[0] || ""}</small></span>
                <span data-l="Wants to">{p.want || "Nothing special"}</span>
                <span data-l="Dreads">{p.fear || "Nothing much"}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {club && arr(d.wishes).length ? (
        <div className="lfs-wishes">
          <h2>Lately</h2>
          <ul>{d.wishes.map((w, i) => (
            <li key={i} className={w.kind === "want" ? "is-good" : "is-bad"}>
              <b>{w.name}</b> {w.kind === "want" ? `got his wish: ${w.text}.` : `got what he dreaded: ${w.text}.`}
              <em>{w.kind === "want" ? "Mood up" : "Mood down"}</em>
            </li>
          ))}</ul>
        </div>
      ) : null}

      {over.length ? (
        <div className="lfs-over">
          <h2>How it turned out</h2>
          <ul>{over.map((x) => {
            const last = x.chapters[x.chapters.length - 1] || {};
            return (
              <li key={x.id} className={x.grade >= 3 ? "is-good" : "is-bad"}>
                <TeamMark teamId={x.team_id} abbr={x.team} />
                <span><b>{last.head}</b><small>{last.text}</small></span>
                <em>{last.effect}</em>
              </li>
            );
          })}</ul>
        </div>
      ) : null}
    </section>
  );
}
