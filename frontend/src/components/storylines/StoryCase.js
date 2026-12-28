import React, { useState } from "react";
import "./StoryCase.css";

/** One story, opened: what happened, why, what it does, and what you can do about it. */
export default function StoryCase({ story, face, kicker, byline = [], reasons = [], context, effects = [], beats = [], related = [], choices = [], busyId, onChoose, onOpen, onBack, backLabel = "Stories", links = [], next, scrollRef, children }) {
  const [all, setAll] = useState(false);
  const shown = all ? beats : beats.slice(-4);
  return (
    <article className="stc dk" ref={scrollRef}>
      <header className="stc-hero">
        <div className="stc-face">{face}</div>
        <div>
          <p className="stc-crumbs"><button type="button" className="dk-btn" onClick={onBack}>Back to {backLabel}</button><span>{kicker}</span></p>
          <h2>{story.headline}</h2>
          <p className="stc-byline">{byline.filter(Boolean).join(" · ")}</p>
        </div>
      </header>
      <div className="stc-body">
        <div className="stc-main">
          {story.summary ? <p className="stc-lede">{story.summary}</p> : null}
          {context?.text ? <p>{context.text}</p> : null}
          {children}
          {reasons.length ? <section><h3>What set it off</h3><ul className="stc-list">{reasons.map((r, i) => <li key={i}>{r}</li>)}</ul></section> : null}
          {beats.length > 1 ? (
            <section>
              <h3>How it got here</h3>
              <ol className="stc-beats">{shown.map((b, i) => <li key={b.id || i}><time>{b.when}</time><span><b>{b.headline}</b>{b.summary}</span></li>)}</ol>
              {beats.length > 4 ? <button type="button" className="dk-btn" onClick={() => setAll((v) => !v)}>{all ? "Show the latest" : `Show all ${beats.length}`}</button> : null}
            </section>
          ) : null}
          {next ? <section><h3>What comes next</h3><p>{next}</p></section> : null}
        </div>
        <aside className="stc-side">
          {choices.length || links.length ? (
            <section className="stc-call">
              <h3>Your call</h3>
              {links.map((l) => <button key={l.label} type="button" className="stc-choice is-link" onClick={l.onClick}><b>{l.label}</b>{l.note ? <span>{l.note}</span> : null}</button>)}
              {choices.map((o) => (
                <button key={o.id} type="button" className="stc-choice" disabled={Boolean(busyId)} onClick={() => onChoose(o.id)}>
                  <b>{busyId === o.id ? "Working on it" : o.label}</b>
                  {o.effect_summary ? <span>{o.effect_summary}</span> : null}
                </button>
              ))}
            </section>
          ) : null}
          {effects.length ? (
            <section className="stc-card">
              <h3>What it changes</h3>
              <ul className="stc-fx">{effects.map((f) => <li key={f.label}><span>{f.label}</span><b className={f.value > 0 ? "is-up" : f.value < 0 ? "is-down" : ""}>{f.text}</b></li>)}</ul>
            </section>
          ) : story.newsOnly ? <section className="stc-card"><p>News only. It changes nothing for the player or the club.</p></section> : null}
          {related.length ? (
            <section className="stc-card">
              <h3>More on this</h3>
              {related.map((r) => <button key={r.id} type="button" className="stc-more" onClick={() => onOpen(r.id)}><b>{r.headline}</b><small>{r.when}</small></button>)}
            </section>
          ) : null}
        </aside>
      </div>
    </article>
  );
}
