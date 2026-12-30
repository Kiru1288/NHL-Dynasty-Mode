import React from "react";
import { getPlayerName, getPlayerPosition, safeArray } from "../shared/eventHelpers";
import PlayerFace from "../../components/PlayerFace";
import { flagApiUrl, resolveCountryCode } from "../../utils/countryFlags";
import { RateChip, Tabs, TeamLogo } from "../../components/kit";
import {
  fellBy, formatPickClockSeconds, getId, getPickDisplayTag, getRank, getTeamRank, isPhilosophyNeedLabel, isStarred,
  needGroups, needLabel, posGroupOf, resolveCurrentOvrLabel, resolvePotentialOvrLabel, useProspectFile,
} from "./EntryDraftMenu";
import Night, { Booth, useBoothVoice } from "./DraftNight";
import "./DraftRoom.css";

/** The live draft: every prospect on the left, the one you're looking at on the right. */

const top = (label) => { const n = String(label ?? "").match(/\d+/g); return n ? Number(n[n.length - 1]) : 0; };
const mid = (label) => { const n = String(label ?? "").match(/\d+/g); return n ? n.reduce((a, b) => a + Number(b), 0) / n.length : 0; };
const statsOf = (p) => p.dossier?.stats || p.stat_line || p.actual_stats || p;
const line = (p) => {
  const s = p.stat_line || p.actual_stats || p;
  const gp = Number(s.gp ?? s.games_played ?? p.gp) || 0;
  return {
    gp, g: Number(s.goals ?? p.goals) || 0, a: Number(s.assists ?? p.assists) || 0, pts: Number(s.points ?? p.points) || 0,
    ppg: Number(s.ppg ?? p.ppg) || 0, sv: Number(s.save_pct ?? p.save_pct) || 0, gaa: Number(s.gaa ?? p.gaa) || 0, w: Number(s.wins ?? p.wins) || 0,
  };
};
const heightOf = (p) => String(p.height_display || p.height || "");
const inches = (p) => { const m = heightOf(p).match(/(\d+)\D+(\d+)/); return m ? Number(m[1]) * 12 + Number(m[2]) : 0; };
const styleOf = (p) => String(p.dossier?.play_style || p.playstyle || p.archetype || "").replace(/_/g, " ").toLowerCase();
const pct3 = (v) => (v ? v.toFixed(3).replace(/^0/, "") : "–");
const league = (p) => p.league_display || p.league || p.league_name || "";
const club = (p) => p.team || p.club || p.junior_team || p.team_name || "";

const SKILLS = { shooting: "Shooting", passing: "Passing", skating: "Skating", hockey_iq: "Hockey sense", physical: "Strength", defense: "Defence", coachability: "Coachable" };
const CHAPTERS = {
  offence: "Offence", transition: "Skating and puck carrying", mental: "Hockey sense", physical: "Strength", defence: "Defence", character: "Character",
  reflexes: "Reflexes", positioning: "Positioning", rebound: "Rebounds", athleticism: "Athleticism", puck_play: "Puck play", puckplay: "Puck play",
};
function skillsOf(p) {
  const bands = Object.entries(p.skill_bands || {}).filter(([k, v]) => SKILLS[k] && v);
  if (bands.length > 2) return bands.map(([k, v]) => [SKILLS[k], Math.round(Math.min(v.low, v.high)), Math.round(Math.max(v.low, v.high))]);
  const ch = (p.chapter_profile || p.dossier?.chapter_profile)?.chapters || {};
  return Object.entries(ch).filter(([k]) => !["overall", "potential"].includes(k)).map(([k, v]) => {
    const lo = Number(typeof v === "object" ? v?.low ?? v?.value ?? v?.mid : v);
    const hi = Number(typeof v === "object" ? v?.high ?? v?.value ?? v?.mid : v);
    return lo > 0 ? [CHAPTERS[k] || k.replace(/_/g, " "), Math.round(lo), Math.round(hi || lo)] : null;
  }).filter(Boolean);
}

const sure = (p) => {
  const n = Number(p.scouted_percentage) || 0;
  return n >= 75 ? "Very sure" : n >= 55 ? "Fairly sure" : n >= 30 ? "Not very sure" : "Barely scouted";
};
const need = (p, set) => set.has(posGroupOf(getPlayerPosition(p)));

function Nums({ p, big }) {
  const now = resolveCurrentOvrLabel(p);
  const pot = resolvePotentialOvrLabel(p);
  return (
    <span className={`dr-nums${big ? " is-big" : ""}`}>
      <span><RateChip text={now} /><small>OVR</small></span>
      <span className="is-pot"><RateChip text={pot} /><small>POT</small></span>
    </span>
  );
}

function Flag({ p }) {
  const code = resolveCountryCode(p.country_code || p.nationality || p.country);
  return code ? <img className="dr-flag" src={flagApiUrl(code, 40)} alt={p.nationality || p.country || ""} /> : null;
}

/* ---------------- the prospect list ---------------- */

const COLS = [
  ["rank", "Rank", (p) => -(getRank(p) ?? 9999)],
  ["mine", "Your scouts", (p) => -(getTeamRank(p) ?? 9999)],
  ["name", "Prospect", null],
  ["ovr", "OVR", (p) => mid(resolveCurrentOvrLabel(p))],
  ["pot", "POT", (p) => top(resolvePotentialOvrLabel(p)) * 100 + mid(resolvePotentialOvrLabel(p))],
  ["size", "Size", (p) => inches(p) * 1000 + (Number(p.weight) || 0)],
  ["prod", "Points", (p) => (getPlayerPosition(p) === "G" ? line(p).sv : line(p).ppg)],
];

function List({ rows, sort, onSort, selectedId, compareIds, onPick, onCompare, onStar, stars, needs, overallNow }) {
  const [n, setN] = React.useState(60);
  return (
    <div className="dr-list">
      <div className="dr-row is-head">
        {COLS.map(([k, label]) => <button key={k} type="button" className={`c-${k}${sort === k ? " is-on" : ""}`} aria-pressed={sort === k} onClick={() => onSort(k)}>{label}{sort === k ? " ▾" : ""}</button>)}
        <span className="c-act">Save</span>
      </div>
      {rows.slice(0, n).map((p) => {
        const id = getId(p);
        const s = line(p);
        const goalie = getPlayerPosition(p) === "G";
        const fell = fellBy(p, overallNow);
        return (
          <div key={id} className={`dr-row${selectedId === id ? " is-on" : ""}`}>
            <button type="button" className="dr-hit" onClick={() => onPick(p)} aria-label={`Open ${getPlayerName(p)}`} />
            <b className="c-rank">{getRank(p) ?? "–"}</b>
            <span className="c-mine">{getTeamRank(p) ?? "–"}</span>
            <span className="c-name has-face">
              <PlayerFace p={p} size={46} />
              <strong>{getPlayerName(p)}</strong>
              <small><b>{getPlayerPosition(p)}</b> {styleOf(p)}{need(p, needs) ? <em>You need one</em> : null}{fell >= 5 ? <em className="is-fall">Fell {fell}</em> : null}</small>
            </span>
            <RateChip className="c-ovr" text={resolveCurrentOvrLabel(p)} />
            <RateChip className="c-pot" text={resolvePotentialOvrLabel(p)} />
            <span className="c-size">{heightOf(p)}<small>{p.weight ? `${p.weight} lb` : ""}</small></span>
            <span className="c-prod">{goalie ? pct3(s.sv) : `${s.g}G ${s.a}A`}<small>{s.gp} games</small></span>
            <span className="c-act">
              <button type="button" aria-pressed={isStarred(p, stars)} className={`dr-star${isStarred(p, stars) ? " is-on" : ""}`} onClick={() => onStar(p)} aria-label={`${isStarred(p, stars) ? "Remove from" : "Add to"} shortlist: ${getPlayerName(p)}`}>★</button>
              <button type="button" aria-pressed={compareIds.includes(id)} className={`dr-vs${compareIds.includes(id) ? " is-on" : ""}`} onClick={() => onCompare(p)} aria-label={`Compare ${getPlayerName(p)}`}>VS</button>
            </span>
          </div>
        );
      })}
      {!rows.length ? <p className="dk-none dr-pad">Nobody matches. Change the filter.</p> : null}
      {rows.length > n ? <button type="button" className="dr-more" onClick={() => setN(n + 100)}>Show more ({rows.length - n} left)</button> : null}
    </div>
  );
}

/* ---------------- one prospect ---------------- */

function File({ prospect, revision, isUserPick, loading, onDraft, needs, stars, onStar, onCompare, comparing, onBack }) {
  const p = useProspectFile(prospect, revision) || prospect;
  const drafted = Boolean(prospect.team_id && prospect.overall_pick && prospect.prospect_name);
  const d = p.dossier || {};
  const s = line(p);
  const goalie = getPlayerPosition(p) === "G";
  const nhle = Number(statsOf(p).nhle || p.nhle) || 0;
  const wjc = d.wjcPerformance?.played ? d.wjcPerformance : null;
  const skills = skillsOf(p);
  const good = safeArray(d.strengthsEvidence).slice(0, 3);
  const bad = safeArray(d.weaknessesEvidence).slice(0, 3);
  const segs = safeArray(d.outcome_distribution?.segments).filter((x) => x.pct > 0);
  const likely = segs.slice().sort((a, b) => b.pct - a.pct)[0];
  const depth = d.teamFit?.position_depth?.[posGroupOf(getPlayerPosition(p))];
  const tag = drafted ? getPickDisplayTag(p).tag : null;
  return (
    <section className="dr-file" aria-label={getPlayerName(p)}>
      <button type="button" className="dr-back" onClick={onBack}>Back to the list</button>
      <header>
        <div className="dr-id">
          <PlayerFace p={p} size={84} />
          <Flag p={p} />
          <h2>{getPlayerName(p)}</h2>
          <p>{[getPlayerPosition(p), styleOf(p), p.age ? `age ${p.age}` : "", heightOf(p), p.weight ? `${p.weight} lb` : ""].filter(Boolean).join(", ")}</p>
          <small>{[club(p), league(p)].filter(Boolean).join(", ")}</small>
        </div>
        <Nums p={p} big />
      </header>
      {drafted ? (
        <p className="dr-taken"><TeamLogo team={{ team_id: p.team_id, name: p.nhl_team_name || prospect.team_name, abbr: "" }} className="dr-logo" />Taken #{prospect.overall_pick} by {p.nhl_team_name || prospect.team_name}{tag && tag !== "Expected" ? <em>{tag}</em> : null}</p>
      ) : (
        <div className="dr-do">
          {isUserPick ? <button type="button" className="dk-btn is-go is-big" disabled={loading} onClick={() => onDraft(prospect)}>Draft {getPlayerName(p)}</button> : null}
          <button type="button" className={`dk-btn${stars ? " is-main" : ""}`} onClick={() => onStar(prospect)}>{stars ? "On your shortlist" : "Add to shortlist"}</button>
          <button type="button" className={`dk-btn${comparing ? " is-main" : ""}`} onClick={() => onCompare(prospect)}>{comparing ? "Stop comparing" : "Compare"}</button>
        </div>
      )}
      <ul className="dr-facts">
        <li><small>Ranked</small><b>{getRank(p) != null ? `#${getRank(p)}` : "–"}</b></li>
        <li><small>Your scouts say</small><b>{getTeamRank(p) != null ? `#${getTeamRank(p)}` : "–"}</b></li>
        <li><small>How sure</small><b>{sure(p)}</b></li>
        <li><small>Most likely</small><b>{likely ? likely.label : "Unknown"}</b></li>
      </ul>
      {!drafted ? (
        <p className={`dr-fit${need(p, needs) ? " is-yes" : ""}`}>
          <b>{need(p, needs) ? "Fills a need." : "Not a need."}</b>{" "}
          {depth != null ? `You already have ${depth} ${{ C: "centres", W: "wingers", D: "defensemen", G: "goalies" }[posGroupOf(getPlayerPosition(p))]} in the organization.` : ""}
        </p>
      ) : null}
      {skills.length ? (
        <div className="dr-block">
          <h3>Skills</h3>
          <ul className="dr-skills">
            {skills.map(([label, lo, hi]) => (
              <li key={label}><span>{label}</span><i aria-hidden="true"><s style={{ width: `${Math.min(100, (lo + hi) / 2)}%` }} className={hi >= 85 ? "is-top" : hi >= 70 ? "" : "is-low"} /></i><b>{lo === hi ? hi : `${lo}–${hi}`}</b></li>
            ))}
          </ul>
        </div>
      ) : <p className="dr-unknown">Your scouts haven't rated the skills yet.</p>}
      <div className="dr-block">
        <h3>This season</h3>
        <ul className="dr-line">
          {(goalie ? [[s.gp, "Games"], [s.w, "Wins"], [pct3(s.sv), "Save pct"], [s.gaa ? s.gaa.toFixed(2) : "–", "Goals against"]]
            : [[s.gp, "Games"], [s.g, "Goals"], [s.a, "Assists"], [s.pts, "Points"], [s.ppg.toFixed(2), "Per game"]]).map(([v, l]) => <li key={l}><b>{v}</b><small>{l}</small></li>)}
        </ul>
        {nhle && !goalie ? <p className="dr-note">Worth about {Math.round(nhle)} points over an NHL season.</p> : null}
        {wjc ? <p className="dr-note">World Juniors: {goalie ? `${pct3(Number(wjc.savePct) || 0)} in ${wjc.games} games` : `${wjc.goals} goals, ${wjc.assists} assists in ${wjc.games} games`}{wjc.team ? ` for ${wjc.team}` : ""}{wjc.result && !/^none$/i.test(wjc.result) ? `, ${String(wjc.result).toLowerCase()}` : ""}.</p> : null}
      </div>
      {segs.length ? (
        <div className="dr-block">
          <h3>Where this could end up</h3>
          <div className="dr-ends">{segs.map((x) => <span key={x.key} className={`is-${x.key}`} style={{ flexGrow: x.pct }} />)}</div>
          <ul className="dr-ends-key">{segs.map((x) => <li key={x.key} className={`is-${x.key}`}><i />{x.label} {x.pct}%</li>)}</ul>
        </div>
      ) : null}
      {good.length || bad.length ? (
        <div className="dr-block dr-says">
          {good.length ? <div><h3>Like</h3><ul>{good.map((x) => <li key={x.title}><b>{x.title}</b><small>{x.fact}</small></li>)}</ul></div> : null}
          <div className="is-bad"><h3>Worry</h3>{bad.length ? <ul>{bad.map((x) => <li key={x.title}><b>{x.title}</b><small>{x.fact}</small></li>)}</ul> : <p className="dk-soft">Nothing on file.</p>}</div>
        </div>
      ) : null}
    </section>
  );
}

/* ---------------- side by side ---------------- */

function Compare({ rows, needs, isUserPick, loading, onDraft, onRemove, onPick, onBack }) {
  const goalies = rows.every((p) => getPlayerPosition(p) === "G");
  const names = [...new Set(rows.flatMap((p) => skillsOf(p).map((s) => s[0])))];
  const skill = (p, name) => skillsOf(p).find((s) => s[0] === name);
  // [label, text, number to compare (higher wins), or null for facts with no winner]
  const table = [
    ["OVR now", (p) => resolveCurrentOvrLabel(p) || "?", (p) => mid(resolveCurrentOvrLabel(p)), 1],
    ["Potential", (p) => resolvePotentialOvrLabel(p) || "?", (p) => mid(resolvePotentialOvrLabel(p)), 1],
    ["Rank", (p) => (getRank(p) != null ? `#${getRank(p)}` : "–"), (p) => -(getRank(p) ?? 9999)],
    ["How sure", (p) => sure(p), (p) => ["Barely scouted", "Not very sure", "Fairly sure", "Very sure"].indexOf(sure(p))],
    ["Size", (p) => `${heightOf(p)}${p.weight ? `, ${p.weight} lb` : ""}`, (p) => inches(p) * 7 + (Number(p.weight) || 0)],
    goalies ? ["Save pct", (p) => pct3(line(p).sv), (p) => line(p).sv] : ["Points a game", (p) => `${line(p).ppg.toFixed(2)}`, (p) => line(p).ppg],
    ...(goalies ? [] : [["NHL value of those points", (p) => (Number(p.nhle) ? Math.round(Number(p.nhle)) : "–"), (p) => Number(p.nhle) || 0]]),
    ...names.map((n) => [n, (p) => { const s = skill(p, n); return s ? (s[1] === s[2] ? s[2] : `${s[1]}–${s[2]}`) : "?"; }, (p) => { const s = skill(p, n); return s ? (s[1] + s[2]) / 2 : 0; }]),
    ["Position you need", (p) => (need(p, needs) ? "Yes" : "No"), (p) => (need(p, needs) ? 1 : 0)],
  ];
  const wins = rows.map(() => 0);
  const lines = table.map(([label, text, val, main]) => {
    const v = rows.map(val);
    const best = Math.max(...v);
    const win = v.map((x) => rows.length > 1 && x === best && v.filter((y) => y === best).length < rows.length);
    win.forEach((w, i) => { if (w) wins[i] += 1; });
    return { label, cells: rows.map(text), win, main };
  });
  return (
    <section className="dr-file dr-compare" aria-label="Compare prospects">
      <button type="button" className="dr-back" onClick={onBack}>Back to the list</button>
      <table>
        <thead>
          <tr>
            <th scope="col"><h2>Compare</h2></th>
            {rows.map((p, i) => (
              <th scope="col" key={getId(p)}>
                <button type="button" className="dr-x" onClick={() => onRemove(p)} aria-label={`Remove ${getPlayerName(p)}`}>×</button>
                <button type="button" className="dr-link" onClick={() => onPick(p)}>{getPlayerName(p)}</button>
                <small>{getPlayerPosition(p)}, {styleOf(p)}</small>
                {rows.length > 1 ? <em className={wins[i] === Math.max(...wins) ? "is-best" : ""}>Better in {wins[i]}</em> : null}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{lines.map((l) => <tr key={l.label} className={l.main ? "is-main" : ""}><th scope="row">{l.label}</th>{l.cells.map((c, i) => <td key={getId(rows[i])} className={l.win[i] ? "is-win" : ""}>{c}</td>)}</tr>)}</tbody>
        {isUserPick ? <tfoot><tr><th />{rows.map((p) => <td key={getId(p)}><button type="button" className="dk-btn is-go" disabled={loading} onClick={() => onDraft(p)}>Draft</button></td>)}</tr></tfoot> : null}
      </table>
      {rows.length < 3 ? <p className="dr-unknown">Press VS on {rows.length < 2 ? "another prospect" : "one more prospect"} to add them here.</p> : null}
    </section>
  );
}

/* ---------------- picks: made, coming, offers ---------------- */

function Picks({ picks, onPick, selectedId, uid, empty }) {
  return (
    <ul className="dr-picks">
      {picks.length ? picks.map((p) => {
        const { tag, tone } = getPickDisplayTag(p);
        return (
          <li key={p.overall_pick} className={`${String(p.team_id) === uid ? "is-mine" : ""}${selectedId === getId(p) ? " is-on" : ""}`}>
            <button type="button" onClick={() => onPick(p)}>
              <b className="dr-no">{p.overall_pick}</b>
              <TeamLogo team={{ team_id: p.team_id, name: p.team_name, abbr: "" }} className="dr-logo" />
              <span className="dr-who has-face"><PlayerFace p={p} size={42} /><strong>{p.prospect_name || getPlayerName(p)}</strong><small>{getPlayerPosition(p)}, {String(p.team_id) === uid ? "your pick" : p.team_name}</small></span>
              {tag && !/expected|bpa/i.test(tag) ? <em className={`is-${tone}`}>{tag}</em> : <span />}
              <Nums p={p} />
            </button>
          </li>
        );
      }) : <li className="dk-none dr-pad">{empty}</li>}
    </ul>
  );
}

function Order({ order, now, uid, onCall, onHub, loading }) {
  const [n, setN] = React.useState(40);
  const rest = order.filter((s) => Number(s.overall_pick) >= now && !s.selected_prospect_id);
  return (
    <ul className="dr-picks">
      {rest.slice(0, n).map((s) => {
        const mine = String(s.team_id) === uid;
        return (
          <li key={s.overall_pick} className={mine ? "is-mine" : ""}>
            <div>
              <b className="dr-no">{s.overall_pick}</b>
              <TeamLogo team={{ team_id: s.team_id, name: s.team_name, abbr: "" }} className="dr-logo" />
              <span className="dr-who"><strong>{mine ? "Your pick" : s.team_name}</strong><small>Round {s.round}{s.is_traded ? `, came from ${s.original_owner_team_name}` : ""}{Number(s.overall_pick) === now ? ", picking now" : ""}</small></span>
              {mine ? null : (
                <span className="dr-get">
                  <button type="button" className="dk-btn is-main" disabled={loading} onClick={() => onCall(s)}>Get this pick</button>
                  <button type="button" className="dr-link" onClick={() => onHub(s)}>Offer players too</button>
                </span>
              )}
            </div>
          </li>
        );
      })}
      {rest.length > n ? <li><button type="button" className="dr-more" onClick={() => setN(n + 60)}>Show more picks</button></li> : null}
    </ul>
  );
}

function Offers({ offers, now, onAccept, busy }) {
  return (
    <ul className="dr-offers">
      {offers.map((o) => (
        <li key={o.offer_id}>
          <TeamLogo team={{ team_id: o.from_team_id, name: o.team_name, abbr: "" }} className="dr-logo" />
          <div>
            <h3>{o.team_name}</h3>
            <p>You get <b>{o.assets_in || safeArray(o.incoming_assets).join(" + ")}</b></p>
            <p>You give <b>#{now}{safeArray(o.outgoing_assets).length > 1 ? ` + ${safeArray(o.outgoing_assets).slice(1).join(" + ")}` : ""}</b></p>
            {o.value_meter?.summary ? <small>{o.value_meter.summary}</small> : null}
          </div>
          <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => onAccept(o)}>{busy ? "Calling" : "Take the trade"}</button>
        </li>
      ))}
    </ul>
  );
}

/* ---------------- pop-ups ---------------- */

export function DraftAsk({ ask, loading }) {
  if (!ask) return null;
  const cancel = ask.onCancel;
  return (
    <div className="dk dk-shade dr-ask" role="dialog" aria-modal="true" aria-label={ask.title} onKeyDown={(e) => e.key === "Escape" && cancel()}>
      <div>
        <h2>{ask.title}</h2>
        {String(ask.message || "").split("\n").map((t) => <p key={t}>{t}</p>)}
        <footer>
          <button type="button" className="dk-btn" autoFocus disabled={loading && !ask.waits} onClick={cancel}>Cancel</button>
          <button type="button" className={`dk-btn ${ask.danger ? "is-stop" : "is-go"}`} disabled={loading && !ask.waits} onClick={() => ask.onConfirm?.()}>{ask.confirmLabel || "Confirm"}</button>
        </footer>
      </div>
    </div>
  );
}

export function PickTrade({ trade, onChoose, onConfirm, onHub, onClose }) {
  if (!trade) return null;
  const { slot = {}, quote: q } = trade;
  const options = safeArray(q?.options);
  const why = trade.error || (q && !q.ok ? q.reason : "");
  return (
    <div className="dk dk-shade dr-ask" role="dialog" aria-modal="true" aria-label={`Trade for pick ${slot.overall_pick}`}>
      <div>
        <h2>Get pick #{slot.overall_pick}</h2>
        <p>{slot.team_name} hold it.</p>
        {trade.loading ? <p>Calling them</p> : null}
        {why ? <p className="is-bad">{why}</p> : null}
        {q?.ok ? (
          <>
            <h3>{options.length > 1 ? "Pick one. You give:" : "You give:"}</h3>
            <div className="dr-options" role="radiogroup" aria-label="What you give">
              {(options.length ? options : [{ give: q.give, label: "" }]).map((o, i) => (
                <button key={o.give_pick_ids?.join(".") || i} type="button" role="radio" aria-checked={(trade.optIdx || 0) === i} className={(trade.optIdx || 0) === i ? "is-on" : ""} onClick={() => onChoose(i)}>
                  <b>{safeArray(o.give).map((g) => g.label).join(" + ")}</b>
                  {o.interest != null ? <small>{Math.round(Number(o.interest) * 100)}% interested</small> : null}
                </button>
              ))}
            </div>
          </>
        ) : null}
        <footer>
          <button type="button" className="dk-btn" onClick={onClose}>Not now</button>
          {why ? <button type="button" className="dk-btn is-main" onClick={() => onHub(slot)}>Offer players too</button> : null}
          {q?.ok ? <button type="button" className="dk-btn is-go" disabled={trade.busy} onClick={onConfirm}>{trade.busy ? "Calling" : "Make the trade"}</button> : null}
        </footer>
      </div>
    </div>
  );
}

/* ---------------- the room ---------------- */

function useWidth() {
  const [w, setW] = React.useState(() => window.innerWidth);
  React.useEffect(() => {
    const f = () => setW(window.innerWidth);
    window.addEventListener("resize", f);
    return () => window.removeEventListener("resize", f);
  }, []);
  return w;
}

export default function DraftRoom(props) {
  const {
    draft, completed, available, needs, uid, overallNow, isUserPick, loading, error, clock, revision,
    selected, onSelect, compareIds, onCompare, stars, onStar, onDraft, onNext, onGoToMine, onFinish, onBack, onCall, onHub, onAccept, accepting, going, ending, onNight, nightBusy,
  } = props;
  const [tab, setTab] = React.useState("all");
  const [pos, setPos] = React.useState("all");
  const [find, setFind] = React.useState("");
  const [sort, setSort] = React.useState("rank");
  const [side, setSide] = React.useState("one"); // one player, or compare
  const [open, setOpen] = React.useState(false); // phones show the list or the player
  const width = useWidth();
  const night = draft.night?.room ? draft.night : null;
  const voice = useBoothVoice(night?.booth, going);
  const now = Number(overallNow || 0);
  const needSet = React.useMemo(() => needGroups(needs), [needs]);
  const offers = isUserPick ? safeArray(draft.trade_offers) : [];
  const order = safeArray(draft.draft_order);
  const mine = order.filter((s) => String(s.team_id) === uid && Number(s.overall_pick) >= now && !s.selected_prospect_id).map((s) => Number(s.overall_pick));
  const away = mine.length ? mine[0] - now : null;
  const done = React.useMemo(() => completed.slice().sort((a, b) => Number(b.overall_pick) - Number(a.overall_pick)), [completed]);
  const myPicks = done.filter((p) => String(p.team_id) === uid);

  const rows = React.useMemo(() => {
    const q = find.trim().toLowerCase();
    const val = COLS.find(([k]) => k === sort)?.[2];
    return available
      .filter((p) => (tab === "short" ? isStarred(p, stars) : true) && (pos === "all" || posGroupOf(getPlayerPosition(p)) === pos)
        && (!q || `${getPlayerName(p)} ${club(p)} ${league(p)} ${p.nationality || ""}`.toLowerCase().includes(q)))
      .map((p) => [p, val ? val(p) : 0, getRank(p) ?? 9999])
      .sort((a, b) => (val ? b[1] - a[1] : getPlayerName(a[0]).localeCompare(getPlayerName(b[0]))) || a[2] - b[2])
      .map(([p]) => p);
  }, [available, tab, pos, find, sort, stars]);

  const compared = compareIds.map((id) => available.find((p) => getId(p) === id)).filter(Boolean);
  const shown = selected || rows[0] || available[0];
  const pick = (p) => { onSelect(p); setSide("one"); setOpen(true); };
  const compare = (p) => {
    const id = getId(p);
    const has = compareIds.includes(id);
    // The first VS press pairs the player with the one already on screen.
    if (!has && !compared.length && shown && getId(shown) !== id && available.some((x) => getId(x) === getId(shown))) onCompare(shown);
    onCompare(p);
    setSide(has && compared.length <= 1 ? "one" : "compare");
    if (!has && window.innerWidth <= 900 && (compared.length || (shown && getId(shown) !== id))) setOpen(true);
  };
  // The crowd has one tab of its own. Your turn always brings the player back.
  const tabbed = Boolean(night) && width > 900;
  React.useEffect(() => { if (tabbed) setSide((x) => (x === "night" && isUserPick ? "one" : x)); }, [tabbed, isUserPick]);
  React.useEffect(() => { if (side === "compare" && !compared.length) setSide("one"); }, [side, compared.length]);
  React.useEffect(() => { if (tab === "offers" && !offers.length) setTab("all"); }, [tab, offers.length]);
  React.useEffect(() => { if (!night || width <= 900) setSide((x) => (x === "night" ? "one" : x)); if (!night || width > 900) setTab((t) => (t === "night" ? "all" : t)); }, [width, night]);
  const crowd = night ? (
    <Night night={night} act={onNight} busy={loading || nightBusy} voice={voice} order={order} onGet={onCall}
      onOpen={(id) => { const p = available.find((x) => getId(x) === id) || done.find((x) => getId(x) === id); if (p) pick(p); }} />
  ) : null;
  const showCrowd = () => { if (width > 900) setSide("night"); else setTab("night"); };

  const needNames = safeArray(needs).map(needLabel).filter((n) => n && !isPhilosophyNeedLabel(n));
  const round = Number(draft.current_pick?.round || draft.current_round || 1);
  const toEnd = <button type="button" className="dk-btn" disabled={ending} onClick={onFinish}>{ending ? "Simming the draft" : "Sim to end"}</button>;
  const low = isUserPick ? clock.left <= 60 : false;

  return (
    <section className={`dk dr${isUserPick ? " is-yours" : ""}${open ? " is-open" : ""}`}>
      <header className="dr-top">
        <button type="button" className="dk-btn" onClick={onBack}>Hub</button>
        <div className="dr-clock">
          <TeamLogo team={{ team_id: draft.current_team_id, name: draft.current_team_name, abbr: "" }} className="dr-logo" />
          <h1>{isUserPick ? "You're up" : `${draft.current_team_name || "Next club"} are picking`}<small>Round {round}, pick {now} of {draft.total_picks || 224}</small></h1>
          <time className={low ? "is-low" : ""}>{formatPickClockSeconds(clock.left)}</time>
        </div>
        <div className="dr-go">
          {isUserPick ? (
            <>
              <p><b>Pick #{now}</b><small>{needNames.length ? `You need: ${needNames.join(", ").toLowerCase()}` : "Take the best player"}</small></p>
              <button type="button" className="dk-btn" disabled={loading || !clock.canAdd} onClick={clock.add}>{clock.canAdd ? "Add 2 minutes" : "Time added"}</button>
              {toEnd}
            </>
          ) : (
            <>
              <p><b>{mine.length ? `You pick #${mine[0]}` : "No picks left"}</b><small>{mine.length ? (away === 1 ? "Next up" : `${away} picks away`) : "Trade for one under Coming up"}</small></p>
              <button type="button" className="dk-btn is-main" disabled={going || !mine.length} onClick={onGoToMine}>{going ? "On the way" : "Go to my pick"}</button>
              <button type="button" className="dk-btn" disabled={loading} onClick={onNext}>Next pick</button>
              {toEnd}
            </>
          )}
        </div>
      </header>

      {error ? <p className="dr-error" role="alert">{error}</p> : null}
      <div className="dr-now">
      <Booth night={night} onOpen={showCrowd} />
      <ol className="dr-last" aria-label="Latest picks">
        {done.slice(0, 3).map((p) => (
          <li key={p.overall_pick}>
            <button type="button" onClick={() => pick(p)}>
              <b>{p.overall_pick}</b><TeamLogo team={{ team_id: p.team_id, name: p.team_name, abbr: "" }} className="dr-logo" />
              <span><strong>{p.prospect_name || getPlayerName(p)}</strong><small>{getPlayerPosition(p)}, {resolveCurrentOvrLabel(p) || "?"} OVR, {resolvePotentialOvrLabel(p) || "?"} POT</small></span>
            </button>
          </li>
        ))}
        {!done.length ? <li className="dr-pad">No picks yet.</li> : null}
      </ol>
      </div>

      <div className={`dr-body${side === "compare" ? " is-compare" : ""}`}>
        <section className="dr-left" aria-label="Draft lists">
          <Tabs label="Draft lists" value={tab} onChange={setTab} items={[
            ["all", "Prospects"], ["short", `Shortlist ${available.filter((p) => isStarred(p, stars)).length}`],
            ...(offers.length ? [["offers", `Offers for #${now} (${offers.length})`]] : []),
            ["order", "Coming up"], ["done", `Taken ${done.length}`], ["mine", `My picks ${myPicks.length}`],
          ].flatMap((x) => (x[0] === "short" && night && width <= 900 ? [x, ["night", "Live"]] : [x]))} />
          {tab === "night" ? crowd : tab === "all" || tab === "short" ? (
            <>
              <div className="dr-find">
                <input type="search" placeholder="Find a prospect" aria-label="Find a prospect" value={find} onChange={(e) => setFind(e.target.value)} />
                <div role="group" aria-label="Position">
                  {[["all", "All"], ["C", "C"], ["W", "W"], ["D", "D"], ["G", "G"]].map(([k, l]) => <button key={k} type="button" aria-pressed={pos === k} className={pos === k ? "is-on" : ""} onClick={() => setPos(k)}>{l}</button>)}
                </div>
                <label><span>Sort by</span><select value={sort} onChange={(e) => setSort(e.target.value)}>
                  <option value="rank">Rank</option><option value="mine">Your scouts' rank</option><option value="pot">Potential</option><option value="ovr">OVR now</option><option value="prod">Points a game</option><option value="size">Size</option><option value="name">Name</option>
                </select></label>
              </div>
              <List key={`${tab}${pos}${sort}`} rows={rows} sort={sort} onSort={setSort} selectedId={shown && getId(shown)} compareIds={compareIds} onPick={pick} onCompare={compare} onStar={onStar} stars={stars} needs={needSet} overallNow={now} />
            </>
          ) : tab === "offers" ? <Offers offers={offers} now={now} onAccept={onAccept} busy={accepting} />
            : tab === "order" ? <Order order={order} now={now} uid={uid} onCall={onCall} onHub={onHub} loading={loading} />
              : <Picks picks={tab === "mine" ? myPicks : done} onPick={pick} uid={uid} selectedId={shown && getId(shown)} empty={tab === "mine" ? "You haven't picked yet." : "No picks yet."} />}
        </section>
        <div className="dr-right">
          {compared.length || tabbed ? (
            <Tabs label="Player, compare or live" value={side} onChange={setSide} items={[["one", shown ? getPlayerName(shown) : "Player"], ...(compared.length ? [["compare", `Compare ${compared.length}`]] : []), ...(tabbed ? [["night", "Live"]] : [])]} />
          ) : null}
          {side === "night" && crowd ? crowd : side === "compare" && compared.length ? (
            <Compare rows={compared} needs={needSet} isUserPick={isUserPick} loading={loading} onDraft={onDraft} onRemove={onCompare} onPick={pick} onBack={() => setOpen(false)} />
          ) : shown ? (
            <File key={getId(shown)} prospect={shown} revision={revision} isUserPick={isUserPick} loading={loading} onDraft={onDraft} needs={needSet} stars={isStarred(shown, stars)} onStar={onStar} onCompare={compare} comparing={compareIds.includes(getId(shown))} onBack={() => setOpen(false)} />
          ) : null}
        </div>
      </div>
    </section>
  );
}
