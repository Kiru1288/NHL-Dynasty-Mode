import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getGovernance, getUpcomingFaClass, lobbyGovernance, setExpansionProtection, voteGovernance } from "../../services/franchiseService";
import { getTeamLogoSrc, toLogoUrl } from "../../utils/teamLogos";
import { pickFranchiseData } from "../shared/eventHelpers";

/*
 * Board of Governors — annual offseason meeting.
 * The vote is the screen: one proposal, a giant Yes and No, and those two sides become the scoreboard.
 * The reasons behind it sit on a details page, one click away.
 * Then a recap. League info, past votes and upcoming free agents are separate pages off the top bar.
 * Every number comes from /api/franchise/governance (proposal.analysis is the per-proposal read).
 * Older payloads without `analysis` fall back to proposal.effects / forecast.
 */

const P = "gov3";
const REVEAL_MS = 55;

function asArray(v) {
  return Array.isArray(v) ? v : [];
}

function num(v, d = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
}

function money(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`;
  return `$${n.toFixed(1)}M`;
}

function plural(n, word) {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

function listText(arr) {
  const a = asArray(arr).filter(Boolean);
  if (a.length <= 1) return a.join("");
  return `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`;
}

function logoFor(abbr, name) {
  return toLogoUrl(getTeamLogoSrc({ team_abbrev: abbr, abbr, name }));
}

function Logo({ abbr, name, size = 28, className = "" }) {
  const [bad, setBad] = useState(false);
  const src = bad ? "" : logoFor(abbr, name);
  return (
    <span className={`${P}-logo ${className}`} style={{ width: size, height: size }} title={name || abbr}>
      {src ? <img src={src} alt="" loading="lazy" onError={() => setBad(true)} /> : <span>{String(abbr || "").slice(0, 3)}</span>}
    </span>
  );
}

function votesNeededFor(kind, n) {
  if (!n) return 0;
  if (kind === "majority") return Math.floor(n / 2) + 1;
  if (kind === "two_thirds") return Math.ceil((2 / 3) * n - 1e-9);
  return Math.ceil(0.75 * n - 1e-9);
}

/* ---------------------------------------------------------------- what a proposal means */

const isOpen = (p) => p?.status === "pending";
const effectsOf = (p) => (asArray(p?.analysis?.effects).length ? asArray(p.analysis.effects) : asArray(p?.effects));

/** Is this rule good for the user's club? One answer, used everywhere on the screen. */
function clubRead(p) {
  const club = p?.analysis?.club;
  if (!club) return { tone: "flat", text: "Barely affects you", money: null };
  const m = club.net_m == null ? null : num(club.net_m);
  const cash = m != null && Math.abs(m) >= 0.05 ? m : null;
  if (p.kind === "expansion") return { tone: "flat", text: "Mixed for you", money: cash, why: "You get paid, but new clubs can take your unprotected players." };
  if (cash != null && ((club.verdict === "good" && cash <= -0.5) || (club.verdict === "bad" && cash >= 0.5))) {
    return { tone: "flat", text: "Mixed for you", money: cash };
  }
  if (club.verdict === "good") return { tone: "good", text: "Good for you", money: cash };
  if (club.verdict === "bad") return { tone: "bad", text: "Bad for you", money: cash };
  if (cash != null && Math.abs(cash) >= 0.5) {
    return { tone: cash > 0 ? "good" : "bad", text: cash > 0 ? "Slightly good for you" : "Slightly bad for you", money: cash };
  }
  return { tone: "flat", text: "Barely affects you", money: cash };
}

function moneyLine(m) {
  if (m == null) return "";
  const amount = `$${Math.abs(m).toFixed(1)}M`;
  return m > 0 ? `Makes you ${amount} a year` : `Costs you ${amount} a year`;
}

/** "you got your way" / "you lost this one", or null when the user abstained. */
function gotYourWay(p) {
  if (p.user_vote !== "yes" && p.user_vote !== "no") return null;
  return (p.user_vote === "yes") === (p.status === "passed");
}

function Effects({ proposal }) {
  const rows = effectsOf(proposal);
  if (!rows.length) return <p className="bog-soft">No measurable effect.</p>;
  return (
    <ul className="bog-fx">
      {rows.map((e) => (
        <li key={`${e.key}-${e.label}`} className={`is-${e.tone || "mixed"}`}>
          <b className={String(e.text || "").length > 14 ? "is-long" : ""}>{e.text}</b>
          <span>{e.label}</span>
          {e.club || e.note ? <small>{e.club || e.note}</small> : null}
        </li>
      ))}
    </ul>
  );
}

/* ---------------------------------------------------------------- governors, grouped by reason */

function ReasonRows({ teams }) {
  const groups = new Map();
  teams.forEach((t) => {
    const key = t.reason || "No reason given";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(t);
  });
  return [...groups.entries()]
    .sort((a, b) => b[1].length - a[1].length)
    .map(([reason, rows]) => (
      <li key={reason}>
        <span className="bog-why">{reason.replace(" — ", ": ")}</span>
        <span className="bog-logos">
          {rows.map((t) => (
            <span key={t.team_id || t.abbr} className={t.is_user ? "is-user" : t.lobbied ? "is-called" : ""} title={`${t.name || t.abbr}${t.lobbied ? " (you called them)" : ""}`}>
              <Logo abbr={t.abbr} name={t.name} size={34} />
            </span>
          ))}
        </span>
      </li>
    ));
}

function GovernorGroup({ tone, label, teams }) {
  if (!teams.length) return null;
  return (
    <section className={`bog-govs is-${tone}`}>
      <h3>
        {label} <span>{teams.length}</span>
      </h3>
      <ul>
        <ReasonRows teams={teams} />
      </ul>
    </section>
  );
}

function VoteBar({ segments, needed, total }) {
  const n = Math.max(1, total);
  return (
    <div className="bog-bar">
      <div>
        {segments
          .filter((s) => s.n > 0)
          .map((s) => (
            <i key={s.tone} className={`is-${s.tone}`} style={{ "--bog-seats": s.n }}>
              <span>{s.text}</span>
            </i>
          ))}
      </div>
      <u style={{ left: `${(needed / n) * 100}%` }}>
        <em>{needed} to pass</em>
      </u>
    </div>
  );
}

/* ---------------------------------------------------------------- the vote: one proposal, two giant sides */

function SideLogos({ teams }) {
  return (
    <span className="bog-side-logos">
      {teams.map((t) => (
        <span key={t.team_id || t.abbr} className={t.is_user ? "is-user" : t.lobbied ? "is-called" : ""} title={t.reason ? `${t.name || t.abbr}: ${t.reason}` : t.name}>
          <Logo abbr={t.abbr} name={t.name} size={44} />
        </span>
      ))}
    </span>
  );
}

/** What the proposal is, and whether it is good for you. Nothing else. */
function ProposalHead({ proposal, onDetails }) {
  const read = clubRead(proposal);
  return (
    <header className="bog-head">
      <div>
        <h2>{proposal.title}</h2>
        <p>{proposal.summary || "No description on file."}</p>
        <ul>
          {effectsOf(proposal).map((e) => (
            <li key={`${e.key}-${e.label}`} className={`is-${e.tone || "mixed"}`}>
              <b>{e.text}</b> {e.label}
            </li>
          ))}
        </ul>
      </div>
      <div className={`bog-read is-${read.tone}`}>
        <strong>{read.text}</strong>
        {read.money != null ? <span>{moneyLine(read.money)}</span> : null}
        <button type="button" className="bog-small" onClick={onDetails}>
          Why? See details
        </button>
      </div>
    </header>
  );
}

function LobbyStrip({ proposal, tokens, reach, busy, onLobby }) {
  if (proposal.lobbied) {
    return (
      <div className="bog-lobby">
        <b>
          You asked {plural(asArray(proposal.lobbied.teams).length, "governor")} to vote {proposal.lobbied.side === "yes" ? "yes" : "no"}
        </b>
      </div>
    );
  }
  if (tokens <= 0) return null;
  return (
    <div className="bog-lobby">
      <b>Lobby {reach} governors first?</b>
      <button type="button" className="bog-small" disabled={busy} onClick={() => onLobby("yes")}>
        For yes
      </button>
      <button type="button" className="bog-small" disabled={busy} onClick={() => onLobby("no")}>
        For no
      </button>
      <span>{plural(tokens, "use")} left</span>
    </div>
  );
}

function VoteStage({ proposal, tokens, reach, busy, error, onVote, onLobby, onDetails }) {
  const proj = proposal.analysis?.projection;
  const label = proposal.forecast?.label || "Too close to call";
  const teams = asArray(proj?.teams);
  // Only governors who are close to certain count as yes or no; the rest really are up for grabs.
  const yes = teams.filter((t) => t.lean === "for");
  const no = teams.filter((t) => t.lean === "against");
  const open = teams.length - yes.length - no.length;
  const ifYes = Math.round(num(proj?.p_pass_if_yes) * 100);
  const ifNo = Math.round(num(proj?.p_pass_if_no) * 100);
  const sides = [
    { vote: "yes", text: "Vote yes", odds: ifYes, teams: yes },
    { vote: "no", text: "Vote no", odds: ifNo, teams: no },
  ];
  return (
    <article className="bog-stage">
      <ProposalHead proposal={proposal} onDetails={onDetails} />
      <div className="bog-ask">
        <strong>{ifYes - ifNo >= 10 ? "Your vote could decide this" : "How do you vote?"}</strong>
        <span>{label}</span>
      </div>
      <div className="bog-sides">
        {sides.map((s) => (
          <button key={s.vote} type="button" className={`bog-side is-${s.vote}`} disabled={busy} onClick={() => onVote(s.vote)}>
            <strong>{s.text}</strong>
            {proj ? <em>{s.odds}% chance it passes</em> : null}
            {s.teams.length ? (
              <span className="bog-side-who">
                <SideLogos teams={s.teams} />
              </span>
            ) : null}
          </button>
        ))}
      </div>
      <footer className="bog-strip">
        {error ? (
          <p className="bog-error" role="alert">
            {error}
          </p>
        ) : null}
        {teams.length ? (
          <VoteBar
            needed={num(proposal.votes_needed)}
            total={teams.length + 1}
            segments={[
              { tone: "yes", n: yes.length, text: `${yes.length} yes` },
              { tone: "you", n: 1, text: "" },
              { tone: "swing", n: open, text: `${open} undecided` },
              { tone: "no", n: no.length, text: `${no.length} no` },
            ]}
          />
        ) : null}
        <LobbyStrip proposal={proposal} tokens={tokens} reach={reach} busy={busy} onLobby={onLobby} />
        <button type="button" className="bog-small bog-skip" disabled={busy} onClick={() => onVote("abstain")}>
          Don't vote
        </button>
      </footer>
    </article>
  );
}

/** The same two sides become the scoreboard while the votes come in. */
function ResultStage({ proposal, shown, done, nextTitle, onNext, onDetails }) {
  const passed = proposal.status === "passed";
  const by = (v) => shown.filter((b) => b.vote === v);
  const count = (v) => (done ? num(proposal.tally?.[v]) : by(v).length);
  const won = gotYourWay(proposal);
  const needed = num(proposal.votes_needed);
  const tone = done ? (passed ? "is-good" : "is-bad") : "";
  return (
    <article className="bog-stage is-result">
      <ProposalHead proposal={proposal} onDetails={onDetails} />
      <div className={`bog-ask ${tone}`} aria-live="polite">
        <strong>{done ? (passed ? "Passed" : "Rejected") : "Counting votes"}</strong>
        <span>{needed} yes votes needed</span>
      </div>
      <div className="bog-sides">
        {["yes", "no"].map((v) => (
          <div key={v} className={`bog-side is-${v}${done && (v === "yes") !== passed ? " is-beaten" : ""}`}>
            <strong>{count(v)}</strong>
            <em>{v === "yes" ? "Yes" : "No"}</em>
            <span className="bog-side-who">
              <SideLogos teams={by(v)} />
            </span>
          </div>
        ))}
      </div>
      <footer className="bog-strip">
        {done ? (
          <>
            <p className="bog-yours">
              {won == null ? "You didn't vote." : won ? "You got your way." : "You lost this one."}{" "}
              {passed ? "The change goes ahead." : "Nothing changes."}
            </p>
            <button type="button" className={`${P}-go bog-next`} onClick={onNext}>
              {nextTitle ? "Next vote" : "See the full results"}
            </button>
          </>
        ) : null}
      </footer>
    </article>
  );
}

function AgendaTabs({ proposals, active, reveal, onPick }) {
  const navRef = useRef(null);
  // On a phone the tabs scroll sideways: keep the open proposal's tab in view.
  useEffect(() => {
    const nav = navRef.current;
    const tab = nav?.children[active];
    if (tab) nav.scrollLeft += tab.getBoundingClientRect().left - nav.getBoundingClientRect().left;
  }, [active]);
  return (
    <nav ref={navRef} className="bog-tabs" aria-label="Tonight's proposals" style={{ "--bog-n": proposals.length }}>
      {proposals.map((p, i) => {
        const counting = reveal[p.id] != null && reveal[p.id] < asArray(p.ballots).length;
        const decided = !isOpen(p) && !counting;
        return (
          <button key={p.id} type="button" aria-current={i === active ? "step" : undefined} className={i === active ? "is-on" : ""} onClick={() => onPick(i)}>
            <b>
              {i + 1}. {p.title}
            </b>
            {decided ? <em className={`is-tag is-${p.status === "passed" ? "good" : "bad"}`}>{p.status === "passed" ? "Passed" : "Rejected"}</em> : null}
          </button>
        );
      })}
    </nav>
  );
}

/* ---------------------------------------------------------------- details: only for players who ask */

function Details({ proposal, onClose }) {
  const read = clubRead(proposal);
  const analysis = proposal.analysis || {};
  const groups = asArray(analysis.groups);
  const helps = groups.filter((g) => num(g.score) > 0).map((g) => g.label);
  const hurts = groups.filter((g) => num(g.score) < 0).map((g) => g.label);
  const voted = !isOpen(proposal);
  const teams = asArray(analysis.projection?.teams);
  const ballots = asArray(proposal.ballots);
  const calls = asArray(proposal.lobbied?.calls);
  const blocs = voted ? asArray(analysis.result_blocs) : [];
  return (
    <div className="bog-details">
      <section>
        <h2>{proposal.title}</h2>
        <Effects proposal={proposal} />
        <h3 className={`is-${read.tone}`}>{read.text}</h3>
        {read.why ? <p>{read.why}</p> : null}
        {asArray(analysis.club?.because).map((t) => (
          <p key={t}>{t}.</p>
        ))}
        {helps.length ? <p>Helps most: {listText(helps)}.</p> : null}
        {hurts.length ? <p>Hurts most: {listText(hurts)}.</p> : null}
        {calls.length ? (
          <>
            <h3>What the governors you called said</h3>
            <ul className="bog-calls">
              {calls.map((c) => (
                <li key={c.abbr}>
                  <Logo abbr={c.abbr} name={c.name} size={30} />
                  <span>“{String(c.line || "").replace(/\s*\([^)]*\)\s*$/, "")}”</span>
                </li>
              ))}
            </ul>
          </>
        ) : null}
        <button type="button" className={`${P}-go`} onClick={onClose}>
          Back to the vote
        </button>
      </section>
      <section className="bog-all">
        {voted ? (
          <>
            <GovernorGroup tone="yes" label="Voted yes" teams={ballots.filter((b) => b.vote === "yes")} />
            <GovernorGroup tone="no" label="Voted no" teams={ballots.filter((b) => b.vote === "no")} />
          </>
        ) : (
          <>
            <GovernorGroup tone="yes" label="Likely yes" teams={teams.filter((t) => t.lean === "for")} />
            <GovernorGroup tone="swing" label="Undecided" teams={teams.filter((t) => t.lean !== "for" && t.lean !== "against")} />
            <GovernorGroup tone="no" label="Likely no" teams={teams.filter((t) => t.lean === "against")} />
          </>
        )}
        {blocs.length ? (
          <div className="bog-blocs">
            <h3>By type of club</h3>
            <table>
              <thead>
                <tr>
                  <th scope="col">Clubs</th>
                  <th scope="col">Yes</th>
                  <th scope="col">No</th>
                </tr>
              </thead>
              <tbody>
                {blocs.map((b) => (
                  <tr key={b.group}>
                    <td>{b.label}</td>
                    <td className={b.yes > b.no ? "is-more" : ""}>{b.yes}</td>
                    <td className={b.no > b.yes ? "is-more" : ""}>{b.no}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>
    </div>
  );
}

/* ---------------------------------------------------------------- recap */

function Recap({ gov, proposals, onContinue, onLookBack, setGov }) {
  const passed = proposals.filter((p) => p.status === "passed");
  const failed = proposals.filter((p) => p.status === "failed");
  const net = passed.reduce((s, p) => s + num(p.analysis?.club?.net_m), 0);
  const cap = num(gov?.pending_cap_adjust_m);
  const yourVote = (p) => {
    const won = gotYourWay(p);
    return won == null ? "You didn't vote" : `You voted ${p.user_vote}: ${won ? "got your way" : "lost"}`;
  };
  const totals = [
    Math.abs(net) >= 0.05 ? moneyLine(net) : null,
    Math.abs(cap) >= 0.005 ? `Next season's cap goes ${cap > 0 ? "up" : "down"} $${Math.abs(cap).toFixed(2)}M` : null,
  ].filter(Boolean);
  return (
    <div className="bog-recap">
      <section className="bog-sum">
        <h2>{passed.length ? `${plural(passed.length, "rule")} changed` : "No rules changed"}</h2>
        {totals.map((t) => (
          <p key={t}>{t}</p>
        ))}
      </section>

      {gov?.expansion_draft?.due ? <ExpansionProtectionPanel draft={gov.expansion_draft} onSaved={setGov} /> : null}

      {passed.length ? (
        <section className="bog-passed" aria-label="Passed">
          {passed.map((p) => {
            const read = clubRead(p);
            return (
              <article key={p.id}>
                <header>
                  <h3>{p.title}</h3>
                  <span>
                    Passed {num(p.tally?.yes)} to {num(p.tally?.no)}
                  </span>
                </header>
                <p>{p.summary}</p>
                <Effects proposal={p} />
                <footer>
                  <em className={`is-${read.tone}`}>{read.text}</em>
                  <span>{yourVote(p)}</span>
                </footer>
              </article>
            );
          })}
        </section>
      ) : null}

      {failed.length ? (
        <section className="bog-failed" aria-label="Rejected">
          <h2>Rejected, so nothing changes</h2>
          <ul>
            {failed.map((p) => (
              <li key={p.id}>
                <b>{p.title}</b>
                <span>{p.summary}</span>
                <span>
                  {num(p.tally?.yes)} to {num(p.tally?.no)}, needed {num(p.votes_needed)}
                </span>
                <span>{yourVote(p)}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <footer className="bog-foot">
        {proposals.length ? (
          <button type="button" className="bog-small" onClick={onLookBack}>
            Look back at the votes
          </button>
        ) : null}
        <button type="button" className={`${P}-go`} onClick={onContinue}>
          {gov?.expansion_draft?.due ? "Hold the expansion draft and continue" : "Continue to Cap Report"}
        </button>
      </footer>
    </div>
  );
}

/* ---------------------------------------------------------------- league info */

function LeagueInfo({ gov, club }) {
  const impact = gov.user_impact || {};
  const fan = gov.fan_report || {};
  const book = asArray(gov.rulebook);
  const news = asArray(gov.political_news);
  const n = num(gov?.meeting?.n_teams, 32);
  const fans = [...asArray(gov.fan_ticker)].sort((a, b) => num(b.value) - num(a.value));
  const rank = fans.findIndex((r) => r.is_user) + 1;
  const mods = asArray(gov.modifiers).filter((m) => Math.abs(num(m.value)) > 1e-6 || ["ot_minutes", "ties_allowed", "pts_reg_win", "pts_ot_win", "pts_otl"].includes(m.key));
  const facts = [
    ["Revenue", impact.annual_revenue_m != null ? money(impact.annual_revenue_m) : null],
    ["Profit", impact.annual_profit_m != null ? money(impact.annual_profit_m) : null],
    ["Franchise value", impact.franchise_value_b != null ? `$${num(impact.franchise_value_b).toFixed(2)}B` : null],
    ["Scouting budget", impact.scouting_budget ? money(impact.scouting_budget) : null],
    ["Signing bonuses", impact.bonus_eligible == null ? null : impact.bonus_eligible ? `Up to ${Math.round(num(impact.bonus_max_pct) * 100)}%` : `Locked under $${num(impact.bonus_floor_m, 155).toFixed(0)}M revenue`],
  ].filter(([, v]) => v);
  return (
    <div className="bog-info">
      <div>
        <section>
          <h2>{club?.name || "Your club"}</h2>
          {club?.traits?.length ? <p>Governors see you as: {listText(club.traits)}.</p> : null}
          <dl>
            {facts.map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        </section>
        {asArray(fan.effects).length ? (
          <section>
            <h2>What your fans are worth</h2>
            <dl>
              {fan.effects.map((e) => (
                <div key={e.label}>
                  <dt>{e.label}</dt>
                  <dd className={`is-${e.tone || "mixed"}`}>{e.text}</dd>
                </div>
              ))}
            </dl>
          </section>
        ) : null}
      </div>
      <div>
        <section>
          <h2>Board rules in force: {book.length}</h2>
          {gov.on_ice?.points ? (
            <p>
              Standings points {gov.on_ice.points}. {gov.on_ice.ot_minutes}-minute overtime, {gov.on_ice.shootout ? "then a shootout" : "no shootout"}.
            </p>
          ) : null}
          {book.length ? (
            <ul className="bog-book">
              {book.slice(0, 40).map((r) => (
                <li key={r.rule_id}>
                  <b>{r.title}</b>
                  <span>
                    {[r.season, ...asArray(r.effects).map((e) => `${e.label} ${e.text}`)].filter(Boolean).join(", ")}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p>None yet. The league plays by the standard NHL rulebook.</p>
          )}
          {book.length && mods.length ? (
            <>
              <h3>All rules added together</h3>
              <dl>
                {mods.map((m) => (
                  <div key={m.key}>
                    <dt>{m.label}</dt>
                    <dd className={`is-${m.tone || "mixed"}`}>{m.text}</dd>
                  </div>
                ))}
              </dl>
            </>
          ) : null}
        </section>
        <section>
          <h2>Votes a rule needs</h2>
          <dl>
            <div>
              <dt>On-ice, players, schedule, media</dt>
              <dd>
                {votesNeededFor("majority", n)} of {n}
              </dd>
            </div>
            <div>
              <dt>Cap, contracts, revenue, trades, draft</dt>
              <dd>
                {votesNeededFor("two_thirds", n)} of {n}
              </dd>
            </div>
            <div>
              <dt>Relocation, expansion, league structure</dt>
              <dd>
                {votesNeededFor("three_quarters", n)} of {n}
              </dd>
            </div>
          </dl>
        </section>
        {news.length ? (
          <section>
            <h2>Around the league</h2>
            <ul className="bog-book">
              {news.map((x) => (
                <li key={x.id}>
                  <b>{x.headline}</b>
                  <span>{x.detail}</span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
      </div>
      {fans.length ? (
        <div>
          <section>
            <h2>{rank ? `Fan confidence: you rank ${rank} of ${fans.length}` : "Fan confidence"}</h2>
            <ol className="bog-fans">
              {fans.map((r, i) => {
                const d = num(r.delta);
                return (
                  <li key={r.team_id || r.abbr} className={r.is_user ? "is-user" : ""}>
                    <span>{i + 1}</span>
                    <Logo abbr={r.abbr} name={r.name} size={24} />
                    <b>{r.name || r.abbr}</b>
                    <em className={d > 0.4 ? "is-pro" : d < -0.4 ? "is-con" : ""}>{d > 0.4 ? `▲ ${d.toFixed(1)}` : d < -0.4 ? `▼ ${Math.abs(d).toFixed(1)}` : ""}</em>
                    <strong>{Math.round(num(r.value))}</strong>
                  </li>
                );
              })}
            </ol>
          </section>
        </div>
      ) : null}
    </div>
  );
}

/* ---------------------------------------------------------------- past votes */

function VotingArchive({ gov }) {
  const hist = asArray(gov?.history);
  const [filter, setFilter] = React.useState("all");
  const shown = hist.filter((h) => filter === "all" || (filter === "mine" ? h.user_vote && h.user_vote !== "abstain" && ((h.user_vote === "yes") === (h.status === "passed")) : filter === "lost" ? h.user_vote && h.user_vote !== "abstain" && ((h.user_vote === "yes") !== (h.status === "passed")) : h.status === filter));
  const seasons = [...new Set(shown.map((h) => h.season))].sort((a, b) => b - a);
  const won = hist.filter((h) => h.user_vote && h.user_vote !== "abstain" && ((h.user_vote === "yes") === (h.status === "passed"))).length;
  const cast = hist.filter((h) => h.user_vote && h.user_vote !== "abstain").length;
  return (
    <div className="gvn-archive">
      <section className="bog-sum">
        <h2>{plural(hist.length, "past vote")}</h2>
        {cast ? <p>You got your way {won} of {cast} times</p> : null}
      </section>
      <div className="gvn-filters" role="tablist">
        {[["all", "Everything"], ["passed", "Passed"], ["failed", "Rejected"], ["mine", "You got your way"], ["lost", "You lost"]].map(([k, l]) => (
          <button key={k} type="button" className={filter === k ? "is-on" : ""} onClick={() => setFilter(k)}>{l}</button>
        ))}
      </div>
      {!shown.length ? <p className={`${P}-muted`}>Nothing here yet. Every vote is saved here after the meeting.</p> : null}
      {seasons.map((yr) => (
        <section key={yr} className="gvn-season">
          <h3>{yr}-{String((Number(yr) + 1) % 100).padStart(2, "0")}</h3>
          <table className="gvn-table">
            <thead><tr><th>Rule</th><th>Type</th><th>Result</th><th>Vote</th><th>You</th></tr></thead>
            <tbody>
              {shown.filter((h) => h.season === yr).map((h) => (
                <tr key={h.proposal_id} className={`is-${h.status}`}>
                  <td>{h.title}</td>
                  <td>{h.category_label || h.kind}</td>
                  <td><b className={h.status === "passed" ? "up" : "down"}>{h.status === "passed" ? "Passed" : "Rejected"}</b></td>
                  <td>{h.yes}–{h.no} <small>({h.votes_needed} needed)</small></td>
                  <td>{h.user_vote === "yes" ? "Yes" : h.user_vote === "no" ? "No" : "Abstained"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- expansion */

const PROTECT_LABEL = { F: "Forwards", D: "Defense", G: "Goalies", S: "Skaters" };
const SCHEME_LIMITS = { "7-3-1": { F: 7, D: 3, G: 1 }, "8-1": { S: 8, G: 1 } };

function ExpansionProtectionPanel({ draft, onSaved }) {
  const players = asArray(draft?.players);
  const [scheme, setScheme] = useState(draft?.scheme || "7-3-1");
  const limits = SCHEME_LIMITS[scheme] || SCHEME_LIMITS["7-3-1"];
  const slotOf = (pos) => (pos === "G" || scheme === "7-3-1" ? pos : "S");
  const [picked, setPicked] = useState(() => new Set(players.filter((p) => p.protected && !p.exempt).map((p) => p.player_id)));
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState("");
  const counts = Object.fromEntries(Object.keys(limits).map((k) => [k, 0]));
  players.forEach((p) => {
    if (picked.has(p.player_id) && !p.exempt) counts[slotOf(p.pos)] += 1;
  });
  const exposure = { F: 0, D: 0, G: 0 };
  players.forEach((p) => {
    if (!picked.has(p.player_id) && p.exposable) exposure[p.pos] += 1;
  });
  const exposeNeed = draft?.exposure?.need || { F: 2, D: 1, G: 1 };
  const toggle = (p) => {
    if (p.exempt) return;
    setMsg("");
    const slot = slotOf(p.pos);
    if (picked.has(p.player_id)) {
      if (p.nmc) {
        setMsg("No-move clauses must be protected.");
        return;
      }
      setPicked((prev) => {
        const next = new Set(prev);
        next.delete(p.player_id);
        return next;
      });
    } else if (counts[slot] < num(limits[slot])) {
      setPicked((prev) => new Set(prev).add(p.player_id));
    } else {
      setMsg(`You can protect ${limits[slot]} ${PROTECT_LABEL[slot].toLowerCase()}.`);
    }
  };
  const changeScheme = (next) => {
    setScheme(next);
    setMsg("");
    const lim = SCHEME_LIMITS[next];
    const used = {};
    const keep = new Set();
    players
      .filter((p) => picked.has(p.player_id) && !p.exempt)
      .sort((a, b) => Number(b.nmc) - Number(a.nmc) || b.ovr - a.ovr)
      .forEach((p) => {
        const s = p.pos === "G" || next === "7-3-1" ? p.pos : "S";
        if ((used[s] || 0) < lim[s]) {
          used[s] = (used[s] || 0) + 1;
          keep.add(p.player_id);
        }
      });
    setPicked(keep);
  };
  const save = async () => {
    setSaving(true);
    setMsg("");
    try {
      const data = await setExpansionProtection([...picked], scheme);
      if (data?.governance) onSaved?.(data.governance);
      setMsg("Protection list saved.");
    } catch (e) {
      setMsg(e?.response?.data?.detail || e?.message || "Could not save the list");
    } finally {
      setSaving(false);
    }
  };
  return (
    <section className={`${P}-xp`}>
      <div className={`${P}-sec-head`}>Before you leave: protect your players from the expansion draft ({asArray(draft?.cities).join(" & ")})</div>
      <ul className={`${P}-xp-copy`}>
        <li>
          You lose {num(draft?.n_new, 1) === 1 ? "one unprotected player" : `${draft.n_new} unprotected players`}. {draft?.when}.
        </li>
        <li>Protect 7 forwards, 3 defensemen and 1 goalie, or any 8 skaters and 1 goalie.</li>
        <li>First- and second-year pros are safe already. Players with a no-move clause must be protected.</li>
        <li>
          Leave at least {exposeNeed.F} forwards and {exposeNeed.D} defenseman unprotected who are under contract with 40+ games last season (or
          70+ career), plus a signed goalie. If you don't, your weakest protected player at that position is left open.
        </li>
        {draft?.user_set ? null : <li>Until you save, your highest-rated players are protected for you.</li>}
      </ul>
      <div className={`${P}-xp-schemes`}>
        {Object.keys(SCHEME_LIMITS).map((k) => (
          <button key={k} type="button" className={`${P}-quiet ${scheme === k ? "is-on" : ""}`} onClick={() => changeScheme(k)}>
            {k === "7-3-1" ? "7F / 3D / 1G" : "8 skaters / 1G"}
          </button>
        ))}
        <span className={`${P}-muted`}>
          Protected: {Object.keys(limits).map((k) => `${PROTECT_LABEL[k]} ${counts[k]} of ${limits[k]}`).join(", ")}. Left open and eligible:{" "}
          {["F", "D", "G"].map((k) => `${PROTECT_LABEL[k]} ${exposure[k]} (need ${exposeNeed[k]})`).join(", ")}.
        </span>
      </div>
      <div className={`${P}-xp-list`}>
        {players.map((p) => (
          <label key={p.player_id} className={`${P}-xp-row ${p.contract || p.exempt ? "" : "is-dim"}`}>
            <input type="checkbox" checked={p.exempt || picked.has(p.player_id)} disabled={p.exempt} onChange={() => toggle(p)} />
            <span className={`${P}-xp-pos`}>{p.pos}</span>
            <span className={`${P}-xp-name`}>{p.name}</span>
            <span>
              {Math.round(p.ovr)} OVR · {p.age}
            </span>
            <span className={`${P}-muted`}>{p.exempt ? "Exempt" : p.nmc ? "NMC" : !p.contract ? "Unsigned" : ""}</span>
          </label>
        ))}
      </div>
      <div className={`${P}-xp-dock`}>
        <button type="button" className={`${P}-go is-alt`} disabled={saving} onClick={save}>
          {saving ? "Saving…" : "Save protection list"}
        </button>
        {msg ? <span className={`${P}-muted`}>{msg}</span> : null}
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- upcoming free agents */

const FA_SORTS = { ovr: "OVR", age: "Age", est: "Est. AAV", cap: "Cap hit" };

/** Every player whose deal ends this summer, league-wide: the class governors are about to bid on. */
function FaClassView() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [status, setStatus] = useState("UFA");
  const [pos, setPos] = useState("all");
  const [sort, setSort] = useState("ovr");
  const [q, setQ] = useState("");

  useEffect(() => {
    let live = true;
    getUpcomingFaClass()
      .then((d) => live && setData(d))
      .catch((e) => live && setErr(e?.message || "Couldn't load the free-agent class."));
    return () => { live = false; };
  }, []);

  const rows = useMemo(() => {
    const all = asArray(data?.rows);
    const needle = q.trim().toLowerCase();
    const out = all.filter((r) => {
      if (status === "yours" && !r.is_user) return false;
      if ((status === "UFA" || status === "RFA") && r.status !== status) return false;
      if (pos !== "all" && (pos === "F" ? !["C", "LW", "RW", "F"].includes(r.pos) : r.pos !== pos)) return false;
      if (needle && !`${r.name} ${r.team_abbr} ${r.team_name}`.toLowerCase().includes(needle)) return false;
      return true;
    });
    const key = { ovr: (r) => -num(r.ovr), age: (r) => num(r.age), est: (r) => -num(r.est_aav_m), cap: (r) => -num(r.cap_hit_m) }[sort];
    return out.sort((a, b) => key(a) - key(b)).slice(0, 150);
  }, [data, status, pos, sort, q]);

  const top = asArray(data?.rows).filter((r) => r.status === "UFA").slice(0, 3);
  return (
    <div className={`${P}-fac`}>
      <div className={`${P}-fac-hero`}>
        <div className={`${P}-fac-title`}>
          <span className={`${P}-fac-kicker`}>Upcoming free agents</span>
          <div className={`${P}-intro-name`} role="heading" aria-level={2}>The class of {data?.season_year || "this summer"}</div>
          <p className={`${P}-intro-sub`}>Every player whose contract ends this summer, across the league. RFAs stay with their club unless it walks away; UFAs can go anywhere.</p>
        </div>
        <div className={`${P}-fac-stats`}>
          <div><b>{data ? data.ufa_count : "—"}</b><span>UFAs</span></div>
          <div><b>{data ? data.rfa_count : "—"}</b><span>RFAs</span></div>
          <div><b>{data ? data.elite_ufas : "—"}</b><span>85+ UFAs</span></div>
          <div><b>{data ? money(data.cap_expiring_m) : "—"}</b><span>cap coming off</span></div>
        </div>
      </div>

      {top.length ? (
        <div className={`${P}-fac-marquee`}>
          {top.map((r, i) => (
            <div key={r.player_id} className={`${P}-fac-star`}>
              <span className={`${P}-fac-rank`}>#{i + 1} UFA</span>
              <Logo abbr={r.team_abbr} name={r.team_name} size={40} />
              <div>
                <strong>{r.name}</strong>
                <small>{r.pos} · age {r.age} · {r.team_abbr}</small>
              </div>
              <b>{Math.round(num(r.ovr))}</b>
              {r.est_aav_m != null ? <em>~{money(r.est_aav_m)}/yr</em> : null}
            </div>
          ))}
        </div>
      ) : null}

      <div className={`${P}-fac-body`}>
        <div className={`${P}-fac-table`}>
          <div className={`${P}-fac-tools`}>
            {[["UFA", `UFAs ${data?.ufa_count ?? ""}`], ["RFA", `RFAs ${data?.rfa_count ?? ""}`], ["all", "Everyone"], ["yours", `Yours ${asArray(data?.yours).length || ""}`]].map(([k, label]) => (
              <button key={k} type="button" className={`${P}-fac-chip${status === k ? " is-on" : ""}`} onClick={() => setStatus(k)}>{label}</button>
            ))}
            <span className={`${P}-fac-sep`} />
            {["all", "F", "D", "G"].map((k) => (
              <button key={k} type="button" className={`${P}-fac-chip is-small${pos === k ? " is-on" : ""}`} onClick={() => setPos(k)}>{k === "all" ? "All" : k}</button>
            ))}
            <input className={`${P}-fac-search`} placeholder="Search player or team" value={q} onChange={(e) => setQ(e.target.value)} />
          </div>
          {err ? <p className={`${P}-error`}>{err}</p> : null}
          {!data && !err ? <p className={`${P}-fac-empty`}>Reading every contract in the league…</p> : null}
          {data ? (
            <div className={`${P}-fac-scroll`}>
              <table>
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Club</th>
                    <th>Status</th>
                    {Object.entries(FA_SORTS).map(([k, label]) => (
                      <th key={k} className={`is-sort${sort === k ? " is-on" : ""}`} onClick={() => setSort(k)}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.player_id} className={r.is_user ? "is-me" : ""}>
                      <td><strong>{r.name}</strong><small>{r.pos} · POT {Math.round(num(r.pot))}</small></td>
                      <td><span className={`${P}-fac-club`}><Logo abbr={r.team_abbr} name={r.team_name} size={22} />{r.team_abbr}</span></td>
                      <td><span className={`${P}-fac-tag is-${String(r.status).toLowerCase()}`}>{r.status}</span><small>{r.window}</small></td>
                      <td className="is-num"><b>{Math.round(num(r.ovr))}</b></td>
                      <td className="is-num">{r.age}</td>
                      <td className="is-num">{r.est_aav_m != null ? money(r.est_aav_m) : "—"}</td>
                      <td className="is-num">{money(r.cap_hit_m)}</td>
                    </tr>
                  ))}
                  {!rows.length ? <tr><td colSpan={7} className={`${P}-fac-empty`}>Nobody matches.</td></tr> : null}
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
        <aside className={`${P}-fac-side`}>
          <div className={`${P}-card`}>
            <h4>UFAs by position</h4>
            <div className={`${P}-fac-pos`}>
              {Object.entries(data?.ufa_by_pos || {}).map(([k, v]) => (
                <div key={k}><b>{v}</b><span>{k}</span></div>
              ))}
            </div>
          </div>
          <div className={`${P}-card`}>
            <h4>Most cap coming off</h4>
            {asArray(data?.most_exposed).map((b) => (
              <div key={b.team_id} className={`${P}-fac-team`}>
                <Logo abbr={b.team_abbr} name={b.team_name} size={24} />
                <span>{b.team_name || b.team_abbr}</span>
                <b>{money(b.cap_m)}</b>
                <small>{b.n} players</small>
              </div>
            ))}
          </div>
          {asArray(data?.yours).length ? (
            <div className={`${P}-card`}>
              <h4>Your decisions coming</h4>
              {asArray(data.yours).slice(0, 8).map((r) => (
                <div key={r.player_id} className={`${P}-fac-team`}>
                  <span className={`${P}-fac-tag is-${String(r.status).toLowerCase()}`}>{r.status}</span>
                  <span>{r.name}</span>
                  <b>{Math.round(num(r.ovr))}</b>
                  <small>~{r.est_aav_m != null ? money(r.est_aav_m) : "—"}</small>
                </div>
              ))}
            </div>
          ) : null}
        </aside>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- main */

const PAGES = [
  { id: "info", label: "League info" },
  { id: "archive", label: "Past votes" },
  { id: "fa", label: "Upcoming free agents" },
];

export default function BoardOfGovernorsMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const initial = pickFranchiseData(franchiseState, eventData, ["board_of_governors", "offseason.board_of_governors"]);
  const [gov, setGov] = useState(initial && typeof initial === "object" ? initial : null);
  const [loaded, setLoaded] = useState(false);
  const [stage, setStage] = useState("floor"); // "floor" (voting) or "recap"
  const [page, setPage] = useState(null); // a side page over the meeting, or null
  const [active, setActive] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reveal, setReveal] = useState({});
  const timerRef = useRef(null);
  const landed = useRef(false);
  const rootRef = useRef(null);

  const proposals = useMemo(() => asArray(gov?.meeting?.proposals), [gov]);
  const tokens = num(gov?.meeting?.lobby_tokens);
  const club = proposals.find((p) => p.analysis?.club)?.analysis?.club;
  const fanValue = num(gov?.fan_report?.value, 55);

  useEffect(() => {
    let alive = true;
    getGovernance()
      .then((data) => {
        if (alive && data?.governance) setGov(data.governance);
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setLoaded(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => () => clearInterval(timerRef.current), []);

  // Once, when the meeting arrives: open the first undecided proposal, or the recap if every vote is in.
  useEffect(() => {
    if (landed.current || !loaded || !proposals.length) return;
    landed.current = true;
    const first = proposals.findIndex(isOpen);
    if (first >= 0) setActive(first);
    else setStage("recap");
  }, [loaded, proposals]);

  // Phones scroll the whole screen: every new step starts at the top.
  useEffect(() => {
    if (rootRef.current) rootRef.current.scrollTop = 0;
  }, [active, stage, page]);

  const startReveal = useCallback((pid, total) => {
    clearInterval(timerRef.current);
    setReveal({ [pid]: 0 }); // any earlier count shows its final result
    timerRef.current = setInterval(() => {
      setReveal((r) => {
        const n = (r[pid] || 0) + 1;
        if (n >= total) clearInterval(timerRef.current);
        return { ...r, [pid]: n };
      });
    }, REVEAL_MS);
  }, []);

  const current = proposals[active];

  const handleVote = async (vote) => {
    if (!current || busy) return;
    setBusy(true);
    setError("");
    try {
      const data = await voteGovernance({ proposal_id: current.id, vote });
      // Reset the count first, so the final score never flashes before the votes are counted.
      startReveal(current.id, asArray(data?.proposal?.ballots).length);
      if (data?.governance) setGov(data.governance);
      if (rootRef.current) rootRef.current.scrollTop = 0;
    } catch (e) {
      setError(e?.response?.data?.detail || e?.message || "Your vote didn't go through. Try again.");
    } finally {
      setBusy(false);
    }
  };

  const handleLobby = async (side) => {
    if (!current || busy) return;
    setBusy(true);
    setError("");
    try {
      const data = await lobbyGovernance({ proposal_id: current.id, side });
      if (data?.governance) setGov(data.governance);
    } catch (e) {
      setError(e?.response?.data?.detail || e?.message || "Your calls didn't go through. Try again.");
    } finally {
      setBusy(false);
    }
  };

  const pick = (i) => {
    setError("");
    setActive(i);
  };

  const count = current ? reveal[current.id] : null;
  const ballots = asArray(current?.ballots);
  const shown = ballots.slice(0, count == null ? ballots.length : count);
  const counted = shown.length >= ballots.length;

  const later = proposals.findIndex((p, i) => i > active && isOpen(p));
  const nextIndex = later >= 0 ? later : proposals.findIndex(isOpen);
  const handleNext = () => {
    if (nextIndex >= 0) pick(nextIndex);
    else setStage("recap");
  };

  useEffect(() => {
    if (page || stage !== "floor" || !isOpen(current) || busy) return undefined;
    const onKey = (e) => {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target && /input|textarea|select/i.test(e.target.tagName)) return;
      if (e.key === "a" || e.key === "A") handleVote("yes");
      if (e.key === "d" || e.key === "D") handleVote("no");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }); // re-bind with fresh closures

  return (
    <section ref={rootRef} className={`${P}-root bog-root`}>
      <header className={`${P}-top`}>
        <button type="button" className={`${P}-hub`} onClick={page ? () => setPage(null) : onBack}>
          {page ? "← Back to the meeting" : "← Hub"}
        </button>
        <h1 className={`${P}-brand`}>Board of Governors</h1>
        <nav className="bog-pages" aria-label="More from the league">
          {PAGES.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`${P}-fac-open${page === p.id ? " is-on" : ""}`}
              aria-pressed={page === p.id}
              onClick={() => setPage(page === p.id ? null : p.id)}
            >
              {p.label}
            </button>
          ))}
        </nav>
      </header>

      {page === "info" ? <LeagueInfo gov={gov || {}} club={club} /> : null}
      {page === "details" && current ? <Details proposal={current} onClose={() => setPage(null)} /> : null}
      {page === "archive" ? <VotingArchive gov={gov || {}} /> : null}
      {page === "fa" ? <FaClassView /> : null}

      {!page && !proposals.length ? (
        <div className="bog-none">
          <p>{loaded ? "No rule changes to vote on this year." : "Opening the meeting..."}</p>
          {loaded ? (
            <button type="button" className={`${P}-go`} onClick={onContinue}>
              Continue to Cap Report
            </button>
          ) : null}
        </div>
      ) : null}

      {!page && stage === "floor" && current ? (
        <>
          <AgendaTabs proposals={proposals} active={active} reveal={reveal} onPick={pick} />
          {isOpen(current) ? (
            <VoteStage
              key={current.id}
              proposal={current}
              tokens={tokens}
              reach={fanValue >= 80 ? 5 : 4}
              busy={busy}
              error={error}
              onVote={handleVote}
              onLobby={handleLobby}
              onDetails={() => setPage("details")}
            />
          ) : (
            <ResultStage
              key={current.id}
              proposal={current}
              shown={shown}
              done={counted}
              nextTitle={nextIndex >= 0 ? proposals[nextIndex].title : null}
              onNext={handleNext}
              onDetails={() => setPage("details")}
            />
          )}
        </>
      ) : null}

      {!page && stage === "recap" && proposals.length ? (
        <Recap gov={gov || {}} proposals={proposals} onContinue={onContinue} onLookBack={() => setStage("floor")} setGov={setGov} />
      ) : null}
    </section>
  );
}
