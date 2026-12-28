import React, { useState } from "react";
import { SocialPostCard, Avatar, formatFollowers } from "./PlayerSocial";
import { Tabs, longDate } from "../../kit";
import "./Social.css";

const list = (v) => (Array.isArray(v) ? v : []);
const VOICES = ["fan", "burner", "meme", "player", "agent"];
/** Reporters, clubs and stats desks write stories. Everybody else is a voice. */
export const isVoice = (p) => VOICES.includes(p.authorType);
const weight = (p) => Number(p.likes || 0) + 2 * Number(p.reposts || 0) + (p.attach ? 1500 : 0);

/** The feed laid out as a sports front page: one lead, the stories, and what people are saying next to them. */
export function FrontPage({ posts, onOpen, onAuthor }) {
  const [more, setMore] = useState(false);
  const stories = posts.filter((p) => !isVoice(p));
  const voices = posts.filter(isVoice);
  const lead = [...stories.slice(0, 10)].sort((a, b) => weight(b) - weight(a))[0];
  const rest = stories.filter((p) => p !== lead);
  const said = more ? voices : voices.slice(0, Math.max(8, Math.ceil(rest.length * 0.8)));
  const card = (p, props) => <SocialPostCard key={p.id} post={p} onOpen={onOpen} onAuthor={onAuthor} {...props} />;
  return (
    <div className="sn-front">
      {lead ? card(lead, { lead: true }) : null}
      <div className={rest.length && voices.length ? "sn-cols" : "sn-cols is-one"}>
        {rest.length ? <div className="sn-stories">{rest.map((p) => card(p))}</div> : null}
        {voices.length ? (
          <section className="sn-voices" aria-label="What people are saying">
            {rest.length ? <h3>What people are saying</h3> : null}
            {said.map((p) => card(p))}
            {voices.length > said.length ? <button type="button" className="dk-btn" onClick={() => setMore(true)}>Show {voices.length - said.length} more</button> : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}

/** Forum threads. The comments open inside the thread they belong to. */
export function ForumThreads({ threads, openId, onToggle }) {
  return (
    <div className="sn-threads">
      {threads.map((t) => {
        const open = openId === t.id;
        const comments = list(t.comments);
        return (
          <article key={t.id} className={`sn-thread ${open ? "is-open" : ""}`}>
            <div className="sn-votes" title={`${Math.round(t.upvoteRatio * 100)}% liked it`}><i aria-hidden="true">▲</i><b>{formatFollowers(t.upvotes)}</b></div>
            <div className="sn-thread__main">
              <button type="button" className="sn-thread__open" aria-expanded={open} onClick={() => onToggle(t.id)}>
                <span className="sn-thread__meta"><b>{t.subreddit}</b><em>{t.flair}</em>{t.controversial ? <em className="is-hot">Heated</em> : null}<span>{longDate(t.createdAt)}</span></span>
                <h4>{t.title}</h4>
                {t.body ? <p>{t.body}</p> : null}
                <span className="sn-thread__more">{open ? "Hide the comments" : comments.length ? `Read ${comments.length} comment${comments.length === 1 ? "" : "s"}` : "No comments yet"}</span>
              </button>
              {open && comments.length ? (
                <div className="sn-comments">
                  {comments.map((c) => (
                    <div key={c.id} className="sn-comment">
                      <p><b>{c.author}</b>{c.flair ? <em>{c.flair}</em> : null}{c.isRival ? <em className="is-rival">Rival fan</em> : null}<span>{c.upvotes} upvotes</span></p>
                      <div>{c.text}</div>
                      {list(c.replies).map((r) => <div key={r.id} className="sn-comment is-reply"><p><b>{r.author}</b><span>{r.upvotes} upvotes</span></p><div>{r.text}</div></div>)}
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          </article>
        );
      })}
    </div>
  );
}

/** Players' secret accounts, laid out as case files: how strong the case is, who they suspect, what they have. */
export function BurnerWatch({ summary, onMeet }) {
  const [who, setWho] = useState("all");
  const all = list(summary?.burner_watch);
  const mine = all.filter((b) => b.is_user_team);
  const rows = [...(who === "mine" ? mine : all)].sort((a, b) => Number(b.is_user_team) - Number(a.is_user_team) || Number(b.suspicion) - Number(a.suspicion));
  return (
    <section className="sn-watch">
      <header>
        <div><h3>Burner watch</h3><p>Players run secret accounts. Fans try to work out whose they are, and they are not always right.</p></div>
        {mine.length ? <Tabs label="Which cases" value={who} onChange={setWho} items={[["all", `Whole league (${all.length})`], ["mine", `Your players (${mine.length})`]]} /> : null}
      </header>
      <div className="sn-cases">
        {rows.map((b) => {
          const pct = Math.max(0, Math.min(100, Number(b.suspicion) || 0));
          const known = b.unmasked ? b.owner_name : b.accused_name;
          return (
            <article key={b.handle} className={`sn-case ${b.unmasked ? "is-caught" : pct >= 70 ? "is-close" : ""}`}>
              <div className="sn-case__top"><b>{b.handle}</b><span>{b.posts} post{Number(b.posts) === 1 ? "" : "s"}</span></div>
              <div className="sn-case__who">
                {known ? <Avatar avatar={b.accused_avatar} playerId={b.accused_id} name={known} size="sm" /> : <span className="sn-case__q" aria-hidden="true">?</span>}
                <div><small>{b.unmasked ? "Caught" : known ? "Fans suspect" : "Nobody suspected yet"}</small>{known ? <strong>{known}</strong> : null}{b.is_user_team ? <em>Your team</em> : null}</div>
              </div>
              {b.unmasked ? null : <div className="sn-case__bar"><span>How sure they are</span><b>{Math.round(pct)}%</b><i><u style={{ width: `${pct}%` }} /></i></div>}
              {list(b.evidence).length ? <><small>What they have</small><ul>{list(b.evidence).map((e) => <li key={e}>{e}</li>)}</ul></> : null}
              {b.is_user_team && b.accused_id && onMeet ? <button type="button" className="dk-btn" onClick={() => onMeet(b.accused_id)}>Talk to {known ? known.split(" ").pop() : "him"}</button> : null}
            </article>
          );
        })}
      </div>
      {!rows.length ? <p className="dk-none">No secret accounts have been spotted yet. Play a few more days.</p> : null}
    </section>
  );
}

/** Names in the news and how people feel about them. */
export function NamesInTheNews({ names, moodOf, onAuthor }) {
  if (!names.length) return null;
  return (
    <section className="sn-box">
      <h3>Names in the news</h3>
      <ol className="sn-names">
        {names.map((n) => (
          <li key={n.name}>
            <button type="button" disabled={!n.pid} onClick={() => onAuthor?.(n.pid)}>{n.name}</button>
            <span>{n.posts} post{n.posts === 1 ? "" : "s"}, {moodOf(n)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}
