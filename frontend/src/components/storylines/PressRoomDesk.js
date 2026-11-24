import React, { useEffect, useMemo, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* Press Room: media availabilities about your club. Each question shows who is asking
   (reporter, outlet, beat, how they get on with the player), the question as a speech
   bubble, and the answers side by side with a readable effect preview. */

const arr = (v) => (Array.isArray(v) ? v : []);
const s = (v, f = "") => (v == null || v === "" ? f : String(v));

// Effects where a smaller number is good news for the GM.
const LOWER_IS_BETTER = /media pressure|media stress|story heat|trade (rumou?r|heat)|tension|stress|friction|grievance/i;

function parseEffects(preview) {
  return s(preview)
    .split(/\s*[·|,]\s*/)
    .map((part) => {
      const m = part.trim().match(/^(.*?)\s*([+\-\u2212]\s*\d+(?:\.\d+)?)$/);
      if (!m) return part.trim() ? { label: part.trim(), delta: null, tone: "flat" } : null;
      const delta = Number(m[2].replace(/\s/g, "").replace("\u2212", "-"));
      const label = m[1].trim();
      const up = delta > 0;
      const good = LOWER_IS_BETTER.test(label) ? !up : up;
      return { label, delta, tone: delta === 0 ? "flat" : good ? "good" : "bad" };
    })
    .filter(Boolean);
}

const TONE_WORD = {
  diplomatic: "Diplomatic",
  neutral: "Measured",
  firm: "Firm",
  cold: "Cold",
  supportive: "Supportive",
  defiant: "Defiant",
  honest: "Candid",
  humorous: "Light",
};

function initials(name) {
  return s(name, "?")
    .split(/\s+/)
    .map((w) => w[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
}

function ReporterId({ q }) {
  const info = q.reporter_info || {};
  const mood = s(q.reporter_mood);
  const rel = s(info.relationship) || (mood === "hostile" ? "Has an edge" : mood === "friendly" ? "Friendly" : "");
  const relTone = /edge|wary/i.test(rel) ? "bad" : /friend/i.test(rel) ? "good" : "flat";
  return (
    <div className="bbc-press-who">
      <span className="bbc-press-mono" aria-hidden>{initials(q.reporter_name)}</span>
      <div className="bbc-press-whotext">
        <strong>{s(q.reporter_name, "Reporter")}</strong>
        {q.outlet ? <span className="bbc-press-outlet">{s(q.outlet)}</span> : null}
        {info.role ? <span className="bbc-press-beat">{s(info.role)}</span> : null}
        <div className="bbc-press-whostats">
          {info.credibility != null ? <em>Cred {Math.round(Number(info.credibility))}</em> : null}
          {rel ? <em className={`is-${relTone}`}>{rel}</em> : null}
        </div>
      </div>
    </div>
  );
}

function AnswerOption({ resp, disabled, busy, onClick }) {
  const tone = s(resp.tone).toLowerCase();
  const effects = parseEffects(resp.effect_preview || resp.effect_summary);
  return (
    <button type="button" className={`bbc-answer is-${tone || "neutral"}`} disabled={disabled} onClick={onClick}>
      <span className="bbc-answer__tone">{TONE_WORD[tone] || s(resp.tone, "Answer").replace(/_/g, " ")}</span>
      <strong className="bbc-answer__label">{s(resp.label)}</strong>
      {resp.description || resp.detail ? <span className="bbc-answer__desc">{s(resp.description || resp.detail)}</span> : null}
      {effects.length ? (
        <span className="bbc-answer__fx">
          {effects.map((fx, i) => (
            <i key={i} className={`is-${fx.tone}`}>
              {fx.label}
              {fx.delta != null ? <b>{fx.delta > 0 ? `+${fx.delta}` : fx.delta}</b> : null}
            </i>
          ))}
        </span>
      ) : null}
      {busy ? <em className="bbc-answer__busy">Answering…</em> : null}
    </button>
  );
}

function recordLine(ctx) {
  const c = ctx || {};
  const gp = Number(c.games_played);
  const rec = s(c.record);
  if (!rec || (Number.isFinite(gp) && gp <= 0) || rec === "0-0-0") return "No games played yet";
  const rank = c.league_rank != null && Number(c.league_rank) > 0 ? ` · #${Number(c.league_rank)} in the league` : "";
  return `Record ${rec}${rank}`;
}

const REPORTER_COLORS = ["#ffd166", "#8fd3ff", "#b8f2a0", "#ffb3c7", "#d9cbff", "#ffcf99"];

function reporterColor(name) {
  const str = s(name);
  let h = 0;
  for (let i = 0; i < str.length; i += 1) h = (h * 31 + str.charCodeAt(i)) >>> 0;
  return REPORTER_COLORS[h % REPORTER_COLORS.length];
}

/* Totals of every locked-in answer's preview, so the GM sees the net effect before wrapping up. */
function projectedImpact(questions, picks) {
  const totals = new Map();
  questions.forEach((q) => {
    const pick = picks[s(q.id)];
    if (!pick) return;
    const resp = arr(q.responses).find((r) => s(r.id) === s(pick.response_id));
    if (!resp) return;
    parseEffects(resp.effect_preview || resp.effect_summary).forEach((fx) => {
      if (fx.delta == null) return;
      totals.set(fx.label, (totals.get(fx.label) || 0) + fx.delta);
    });
  });
  return [...totals.entries()]
    .filter(([, v]) => Math.abs(v) >= 0.5)
    .map(([label, delta]) => {
      const good = LOWER_IS_BETTER.test(label) ? delta < 0 : delta > 0;
      return { label, delta: Math.round(delta * 10) / 10, tone: good ? "good" : "bad" };
    })
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}

function SeasonPresser({ press, today, busyChoice, onRespond }) {
  const qs = arr(press.questions);
  const picks = press.picks && typeof press.picks === "object" ? press.picks : {};
  const answeredIds = new Set(Object.keys(picks));
  const firstOpen = Math.max(0, qs.findIndex((q) => !answeredIds.has(s(q.id))));
  const [idx, setIdx] = useState(firstOpen);
  const answeredCount = qs.filter((q) => answeredIds.has(s(q.id))).length;
  const allDone = qs.length > 0 && answeredCount >= qs.length;
  const [reviewing, setReviewing] = useState(allDone);
  useEffect(() => {
    if (allDone) setReviewing(true);
  }, [allDone]);
  const impact = useMemo(() => projectedImpact(qs, picks), [qs, picks]);
  const daysLeft = press.expires_day != null && Number.isFinite(today) ? Math.max(0, Number(press.expires_day) - today) : null;
  const sid = s(press.storyline_id || press.id);
  const q = qs[Math.min(idx, qs.length - 1)] || null;
  const pick = q ? picks[s(q.id)] : null;

  const choose = (question, resp) => {
    onRespond?.(press, s(question.id), s(resp.id));
    // Move on to the next unanswered question.
    const order = qs.map((x, i) => [x, i]);
    const next = order.find(([x, i]) => i > idx && !answeredIds.has(s(x.id)) && s(x.id) !== s(question.id))
      || order.find(([x]) => !answeredIds.has(s(x.id)) && s(x.id) !== s(question.id));
    if (next) setIdx(next[1]);
    else setReviewing(true);
  };

  return (
    <article className="sp-presser">
      <header className="sp-head">
        <div className="sp-head__title">
          <span className="sp-kicker">Press conference · {qs.length} questions</span>
          <h3>{s(press.headline, "Press conference")}</h3>
          <p>Your answers lock in as you go and can be changed. <b>Nothing takes effect until you wrap up</b> — then every impact lands at once.</p>
          <div className="sp-why">
            <span className="sp-why__label">Where things stand</span>
            <span className="sp-chip is-record">{recordLine(press.context)}</span>
            {arr(press.context_triggers).slice(0, 5).map((t) => (
              <span key={s(t.code || t.label)} className="sp-chip">{s(t.label)}</span>
            ))}
          </div>
        </div>
        <div className="sp-head__stats">
          <div className="sp-stat">
            <strong>{answeredCount}<small>/{qs.length}</small></strong>
            <span>answered</span>
          </div>
          {daysLeft != null ? (
            <div className={`sp-stat${daysLeft <= 2 ? " is-urgent" : ""}`}>
              <strong>{daysLeft === 0 ? "Today" : daysLeft}</strong>
              <span>{daysLeft === 0 ? "last day" : daysLeft === 1 ? "day left" : "days left"}</span>
            </div>
          ) : null}
        </div>
        <div className="sp-progress" aria-hidden>
          <span style={{ width: `${qs.length ? (answeredCount / qs.length) * 100 : 0}%` }} />
        </div>
      </header>

      <div className="sp-body">
        <nav className="sp-rail" aria-label="Questions">
          {qs.map((x, i) => {
            const done = answeredIds.has(s(x.id));
            const on = !reviewing && i === idx;
            return (
              <button
                type="button"
                key={s(x.id)}
                className={`sp-rail__item${done ? " is-done" : ""}${on ? " is-on" : ""}`}
                onClick={() => { setIdx(i); setReviewing(false); }}
              >
                <span className="sp-rail__num">{done ? "✓" : i + 1}</span>
                <span className="sp-rail__text">
                  <b>{s(x.reporter_name, "Reporter")}</b>
                  <em>{done ? s(picks[s(x.id)]?.label) : s(x.question).slice(0, 58) + (s(x.question).length > 58 ? "…" : "")}</em>
                </span>
              </button>
            );
          })}
          <button
            type="button"
            className={`sp-rail__item is-wrap${reviewing ? " is-on" : ""}`}
            onClick={() => setReviewing(true)}
          >
            <span className="sp-rail__num">★</span>
            <span className="sp-rail__text"><b>Wrap up</b><em>Review &amp; finish</em></span>
          </button>
        </nav>

        <div className="sp-main">
          {!reviewing && q ? (
            <section className="sp-q">
              <div className="sp-q__who">
                <span className="sp-q__mono" style={{ background: reporterColor(q.reporter_name) }}>{initials(q.reporter_name)}</span>
                <div>
                  <strong>{s(q.reporter_name, "Reporter")}</strong>
                  <span>{[s(q.outlet), s(q.reporter_info?.role)].filter(Boolean).join(" · ")}</span>
                </div>
                <span className="sp-q__count">Question {Math.min(idx, qs.length - 1) + 1} of {qs.length}</span>
              </div>
              {q.player_name || q.topic_label ? (
                <div className="sp-q__topic">
                  {q.player_name ? <b>About {s(q.player_name)}</b> : null}
                  {q.topic_label ? <span>{s(q.topic_label)}</span> : null}
                </div>
              ) : null}
              <p className="sp-q__text">{s(q.question)}</p>
              <div className="sp-answers">
                {arr(q.responses).map((resp) => {
                  const tone = s(resp.tone).toLowerCase() || "neutral";
                  const fx = parseEffects(resp.effect_preview || resp.effect_summary);
                  const chosen = pick && s(pick.response_id) === s(resp.id);
                  const busy = busyChoice === `${sid}:${s(q.id)}:${s(resp.id)}`;
                  return (
                    <button
                      type="button"
                      key={s(resp.id)}
                      className={`sp-ans is-${tone}${chosen ? " is-chosen" : ""}`}
                      disabled={Boolean(busyChoice)}
                      onClick={() => choose(q, resp)}
                    >
                      <span className="sp-ans__tone">{TONE_WORD[tone] || tone}</span>
                      {chosen ? <span className="sp-ans__lock">Locked in</span> : null}
                      <strong className="sp-ans__label">{s(resp.label)}</strong>
                      {resp.description ? <span className="sp-ans__desc">{s(resp.description)}</span> : null}
                      {fx.length ? (
                        <span className="sp-ans__fx">
                          {fx.map((f, i) => (
                            <i key={i} className={`is-${f.tone}`}>
                              {f.label}
                              {f.delta != null ? <b>{f.delta > 0 ? `+${f.delta}` : f.delta}</b> : null}
                            </i>
                          ))}
                        </span>
                      ) : null}
                      {busy ? <em className="sp-ans__busy">Locking in…</em> : null}
                    </button>
                  );
                })}
              </div>
              <div className="sp-q__nav">
                <button type="button" disabled={idx <= 0} onClick={() => setIdx((i) => Math.max(0, i - 1))}>◀ Previous</button>
                {idx < qs.length - 1 ? (
                  <button type="button" onClick={() => setIdx((i) => Math.min(qs.length - 1, i + 1))}>Next ▶</button>
                ) : (
                  <button type="button" onClick={() => setReviewing(true)}>Review ▶</button>
                )}
              </div>
            </section>
          ) : (
            <section className="sp-wrap">
              <h4>{allDone ? "Ready to wrap up" : `${qs.length - answeredCount} question${qs.length - answeredCount === 1 ? "" : "s"} still open`}</h4>
              <ol className="sp-wrap__list">
                {qs.map((x, i) => {
                  const pk = picks[s(x.id)];
                  return (
                    <li key={s(x.id)} className={pk ? "is-done" : ""}>
                      <button type="button" onClick={() => { setIdx(i); setReviewing(false); }}>
                        <span className="sp-wrap__q">{s(x.question)}</span>
                        <span className={`sp-wrap__a is-${s(pk?.tone).toLowerCase() || "none"}`}>{pk ? s(pk.label) : "Not answered"}</span>
                      </button>
                    </li>
                  );
                })}
              </ol>
              <div className="sp-impact">
                <span className="sp-kicker">Projected impact if you wrap up now</span>
                {impact.length ? (
                  <div className="sp-impact__chips">
                    {impact.map((f) => (
                      <i key={f.label} className={`is-${f.tone}`}>{f.label}<b>{f.delta > 0 ? `+${f.delta}` : f.delta}</b></i>
                    ))}
                  </div>
                ) : <p>Answer questions to see the combined effect.</p>}
              </div>
              <button
                type="button"
                className="sp-finish"
                disabled={!allDone || Boolean(busyChoice)}
                onClick={() => onRespond?.(press, "__finish__", "go")}
              >
                {busyChoice === `${sid}:__finish__:go` ? "Wrapping up…" : allDone ? "Wrap up the press conference" : `Answer all ${qs.length} to wrap up`}
              </button>
            </section>
          )}
        </div>
      </div>
    </article>
  );
}

export default function PressRoomDesk({
  queue = [],
  recent = [],
  calendarDay,
  busyChoice,
  outcome = null,
  emptyState = null,
  windowDays = 4,
  onRespond,
}) {
  const today = Number(calendarDay);
  const open = arr(queue);
  return (
    <div className="bbc-press">
      <header className="bbc-press-head">
        <div className="bbc-press-head__title">
          <span className="bbc-label">Media room · on the record</span>
          <h2 className="bbc-h">Press Room</h2>
          <p>
            About every two months the whole media pack shows up for a full press conference: ten questions on
            your record, your hottest stories and your players. Nothing lands until you wrap it up.
          </p>
        </div>
        <div className="bbc-press-head__rules">
          <div className="bbc-press-levers">
            {["Fan confidence", "Player morale & trust", "Story heat", "Trade rumours", "Reporter relationships"].map((l) => (
              <span key={l}>{l}</span>
            ))}
          </div>
          <p>
            A press conference stays open for two weeks and never pauses the sim. If it closes with answers
            missing, only what you said counts and the rest reads as a cut-short presser. Reporters remember what
            you said, and the players you talk about hear it.
          </p>
        </div>
        <div className="bbc-press-head__count">
          <strong>{open.length}</strong>
          <span>{open.length === 1 ? "Presser open" : "Pressers open"}</span>
        </div>
      </header>

      {outcome}

      {open.length
        ? open.map((press) => {
            if (press.deferred) {
              return <SeasonPresser key={s(press.id)} press={press} today={today} busyChoice={busyChoice} onRespond={onRespond} />;
            }
            const daysLeft =
              press.expires_day != null && Number.isFinite(today) ? Math.max(0, Number(press.expires_day) - today) : null;
            const qs = arr(press.questions);
            const answered = new Set(arr(press.answered_questions).map((id) => s(id)));
            const coverage = new Map(arr(press.coverage).map((c) => [s(c.question_id), c]));
            const pid = s(press.player_id);
            return (
              <article key={s(press.id)} className="bbc-presser">
                <div className="bbc-presser__top">
                  {pid ? (
                    <div className="bbc-face bbc-presser__face" style={{ "--bbc-face": "112px" }}>
                      <PlayerHeadshot
                        player={ensurePlayerHeadshotFields({
                          ...(press.portrait || {}),
                          id: pid,
                          player_id: pid,
                          name: s(press.player_name),
                        })}
                        size="lg"
                        preferPhoto
                      />
                    </div>
                  ) : null}
                  <div className="bbc-presser__headline">
                    <span className="bbc-label">Media availability{press.player_name ? ` · about ${s(press.player_name)}` : ""}</span>
                    <h3 className="bbc-h bbc-h--md">{s(press.headline, "Media availability scheduled")}</h3>
                    {press.summary ? <p>{s(press.summary)}</p> : null}
                    <div className="bbc-presser__why">
                      <span className="bbc-presser__whylabel">Why the media is here</span>
                      <span className="bbc-presser__trigger is-record">{recordLine(press.context)}</span>
                      {arr(press.context_triggers).map((t) => (
                        <span key={s(t.code || t.label)} className="bbc-presser__trigger">
                          {s(t.label)}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="bbc-presser__status">
                    <div className="bbc-presser__stat">
                      <strong>
                        {answered.size}/{qs.length}
                      </strong>
                      <span>answered</span>
                    </div>
                    {daysLeft != null ? (
                      <div className={`bbc-presser__stat${daysLeft <= 1 ? " is-urgent" : ""}`}>
                        <strong>{daysLeft === 0 ? "Today" : daysLeft}</strong>
                        <span>{daysLeft === 0 ? "closes" : daysLeft === 1 ? "day left" : "days left"}</span>
                      </div>
                    ) : null}
                  </div>
                </div>

                <div className="bbc-presser__qs">
                  {qs.map((q, qi) => {
                    const done = answered.has(s(q.id));
                    const cov = coverage.get(s(q.id));
                    return (
                      <section key={s(q.id)} className={`bbc-q${done ? " is-done" : ""}`}>
                        <ReporterId q={q} />
                        <div className="bbc-q__main">
                          <div className="bbc-q__bubble">
                            <span className="bbc-q__num">{q.is_followup ? "Follow-up" : `Q${qi + 1}`}</span>
                            <p>{s(q.question)}</p>
                          </div>
                          {done ? (
                            <div className="bbc-q__said">
                              {cov?.quote ? (
                                <blockquote>“{s(cov.quote)}”</blockquote>
                              ) : (
                                <p>
                                  You answered: <b>{s(cov?.response_label, "on the record")}</b>
                                </p>
                              )}
                              {cov?.headline ? <p className="bbc-q__ran">Ran as: <em>{s(cov.headline)}</em></p> : null}
                              {cov?.reaction ? <p className="bbc-q__react">{s(cov.reaction)}</p> : null}
                            </div>
                          ) : (
                            <div className="bbc-q__answers">
                              {arr(q.responses).map((resp) => {
                                const sid = s(press.storyline_id || press.id);
                                const choiceId = `${s(q.id)}:${s(resp.id)}`;
                                return (
                                  <AnswerOption
                                    key={s(resp.id)}
                                    resp={resp}
                                    disabled={Boolean(busyChoice)}
                                    busy={busyChoice === `${sid}:${choiceId}`}
                                    onClick={() => onRespond?.(press, s(q.id), s(resp.id))}
                                  />
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </section>
                    );
                  })}
                </div>
              </article>
            );
          })
        : emptyState}

      {arr(recent).length ? (
        <section className="bbc-press-recent">
          <h3 className="bbc-h bbc-h--sm">Recent coverage</h3>
          <div className="bbc-press-recent__grid">
            {arr(recent).map((press) => (
              <div key={s(press.id)} className={`bbc-clip is-${s(press.status)}`}>
                <span className="bbc-clip__stamp">{s(press.status) === "expired" ? "Skipped" : "Held"}</span>
                <strong>{s(press.headline, "Media availability")}</strong>
                {arr(press.coverage).map((c, i) => (
                  <p key={i}>
                    {c.quote ? <>“{s(c.quote)}” </> : c.response_label ? <b>{s(c.response_label)}. </b> : null}
                    {c.headline ? <em>{s(c.headline)}</em> : null}
                    {c.reaction ? <span className="bbc-clip__react"> {s(c.reaction)}</span> : null}
                  </p>
                ))}
              </div>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}
