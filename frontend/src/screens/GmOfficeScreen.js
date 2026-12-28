import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import JobDesk from "../components/game/JobDesk";
import BuildingDesk from "../components/game/BuildingDesk";
import AgentsDesk from "../components/game/AgentsDesk";
import PeopleDesk from "../components/game/PeopleDesk";
import CollegeRace from "../components/game/CollegeRace";
import HindsightDesk from "../components/game/HindsightDesk";
import SeasonMachine from "../components/game/SeasonMachine";
import FamiliesDesk from "../components/game/FamiliesDesk";
import BoxOffice from "../components/game/BoxOffice";
import DreamCupDesk from "../components/game/DreamCupDesk";
import TheRoomDesk from "../components/game/TheRoomDesk";
import TraditionsDesk from "../components/game/TraditionsDesk";
import RumoursDesk from "../components/game/RumoursDesk";
import PlaysDesk from "../components/game/PlaysDesk";
import PanelDesk from "../components/game/PanelDesk";
import TodayDesk from "../components/game/TodayDesk";
import EbugDesk from "../components/game/EbugDesk";
import BookDesk from "../components/game/BookDesk";
import RookiesDesk from "../components/game/RookiesDesk";
import SaleDesk from "../components/game/SaleDesk";
import CardsDesk from "../components/game/CardsDesk";
import HouseDesk from "../components/game/HouseDesk";
import ExitDesk from "../components/game/ExitDesk";
import BloodDesk from "../components/game/BloodDesk";
import LastYearDesk from "../components/game/LastYearDesk";
import PollDesk from "../components/game/PollDesk";
import ShootoutDesk from "../components/game/ShootoutDesk";
import LongDesk from "../components/game/LongDesk";
import AbroadDesk from "../components/game/AbroadDesk";
import NamingDesk from "../components/game/NamingDesk";
import AllStarDesk from "../components/game/AllStarDesk";
import TapesDesk from "../components/game/TapesDesk";
import RivalDesk from "../components/game/RivalDesk";
import HockeySchoolsDesk from "../components/game/HockeySchoolsDesk";
import FormerPlayersDesk from "../components/game/FormerPlayersDesk";
import MoneyballDesk from "../components/game/MoneyballDesk";
import MedicalDesk from "../components/game/MedicalDesk";
import NationalDesk from "../components/game/NationalDesk";
import { getGmOffice, gmOfficeAction } from "../services/franchiseService";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";

/**
 * GM Office — the front-office powers beyond "propose a trade".
 *  Deal Desk:   3–6 club deals, pick protection / conditions, future considerations,
 *               retention broker, physicals, dated trades, rules.
 *  Negotiation: GM relationships, bluffing, quiet/public shopping, auctions, holds,
 *               "what would it take?", rival bids.
 *  Contracts:   NTC / NMC lists with every club's waive odds, permission to talk,
 *               agent destinations, rights trades, draftee deadlines, AHL loans, paper moves.
 *  Intel:       pro scouts, medicals, locker room, market prices, 3-year cap, trade tree,
 *               buyers & sellers.
 *  Coaches:     your staff, the hot seat, the coaching market, every bench in the league.
 *  Practice:    what the club does on each off day, tired legs, flights.
 *  Org:         owner budget, coach asks, deadline frenzy, rental curve, fans, expansion.
 */

const GROUPS = [
  { key: "today", label: "Today", tabs: [{ key: "today", label: "Today" }] },
  { key: "deals", label: "Deals", tabs: [
    { key: "race", label: "College race" },
    { key: "deals", label: "Deal Desk" },
    { key: "rumour", label: "Draft rumours" },
    { key: "negotiation", label: "Negotiation" },
    { key: "contracts", label: "Contracts & Clauses" },
    { key: "agents", label: "Agents" },
    { key: "families", label: "Families" },
  ] },
  { key: "season", label: "Season", tabs: [
    { key: "machine", label: "Season machine" },
    { key: "rookies", label: "Rookie tournament" },
    { key: "panel", label: "TV panel" },
    { key: "allstar", label: "All-Star weekend" },
    { key: "tapes", label: "Goal tapes" },
    { key: "blood", label: "Bad blood" },
    { key: "poll", label: "Players' poll" },
    { key: "book", label: "The book on you" },
    { key: "number", label: "Moneyball" },
    { key: "intel", label: "Intel" },
    { key: "org", label: "Org & Deadline" },
  ] },
  { key: "club", label: "Your team", tabs: [
    { key: "room", label: "The room" },
    { key: "house", label: "House rules" },
    { key: "exit", label: "Exit meetings" },
    { key: "medical", label: "Medical room" },
    { key: "practice", label: "Practice" },
    { key: "plays", label: "Your plays" },
    { key: "shots", label: "Shootout list" },
    { key: "coaches", label: "Coaches" },
    { key: "people", label: "Your people" },
    { key: "last", label: "One last year" },
    { key: "after", label: "Former players" },
    { key: "ebug", label: "Emergency goalie" },
  ] },
  { key: "rink", label: "Your rink", tabs: [
    { key: "box", label: "Box office" },
    { key: "tradition", label: "Traditions" },
    { key: "naming", label: "Arena name" },
    { key: "abroad", label: "Games abroad" },
    { key: "building", label: "Facilities" },
    { key: "school", label: "Hockey schools" },
  ] },
  { key: "you", label: "You", tabs: [
    { key: "job", label: "Your job" },
    { key: "sale", label: "Who owns the club" },
    { key: "rival", label: "Your rival" },
    { key: "hindsight", label: "Was I right?" },
    { key: "long", label: "The long view" },
    { key: "dream", label: "Dream Cup" },
    { key: "cards", label: "Hockey cards" },
    { key: "country", label: "National team" },
  ] },
];
const TABS = GROUPS.flatMap((g) => g.tabs);

const WHEN = [
  { key: "", label: "File it now" },
  { key: "days:7", label: "In a week" },
  { key: "after_draft", label: "After the draft" },
  { key: "july_1", label: "July 1" },
];

function errText(e) {
  return e?.response?.data?.detail || e?.message || "Something went wrong.";
}

function money(v) {
  if (v == null || Number.isNaN(Number(v))) return "—";
  return `$${Number(v).toFixed(2)}M`;
}

function pct(v) {
  if (v == null) return "—";
  return `${Math.round(Number(v) * 100)}%`;
}

function Meter({ value, max = 100, tone = "blue", label }) {
  const w = Math.max(0, Math.min(100, (Number(value || 0) / (max || 1)) * 100));
  return (
    <div className={`gmo-meter gmo-meter--${tone}`} title={label}>
      <i style={{ width: `${w}%` }} />
    </div>
  );
}

function Card({ title, sub, children, className = "", right }) {
  return (
    <section className={`gmo-card ${className}`}>
      <header className="gmo-card__head">
        <h3>{title}</h3>
        {sub ? <span>{sub}</span> : null}
        {right ? <div className="gmo-card__right">{right}</div> : null}
      </header>
      {children}
    </section>
  );
}

function Empty({ children }) {
  return <p className="gmo-empty">{children}</p>;
}

/** Player portrait (NHL photo when we have one, generated face otherwise). */
function Face({ p, size = "sm" }) {
  if (!p) return null;
  const hp = ensurePlayerHeadshotFields({ ...p, ...(p.headshot || {}), position: p.pos || p.position, age: p.age });
  return (
    <span className={`gmo-face gmo-face--${size}`}>
      <PlayerHeadshot player={hp} size={size} flag={null} number={null} showFlag={false} />
    </span>
  );
}

function PlayerLine({ p, children, onClick }) {
  return (
    <div className={`gmo-pl ${p.injured ? "is-hurt" : ""}`}>
      <Face p={p} size="xs" />
      <button type="button" className="gmo-pl__who" onClick={onClick} disabled={!onClick}>
        <b>{p.name}</b>
        <small>
          {p.pos} · {p.age} · {p.team || ""} {p.loc && p.loc !== "NHL" ? `· ${p.loc}` : ""}
        </small>
      </button>
      <span className="gmo-ovr">{p.ovr}</span>
      <span className="gmo-pl__cap">{p.cap ? money(p.cap) : p.contract_type}</span>
      {p.clause && p.clause !== "None" ? <em className="gmo-tag gmo-tag--clause">{p.clause}</em> : <span />}
      <div className="gmo-pl__act">{children}</div>
    </div>
  );
}

/* ───────────────────────────── Deal Desk ───────────────────────────── */

function DealDesk({ data, act, reload, teamsById, uid, partners, setPartners }) {
  const [deal, setDeal] = useState({}); // acq -> [asset]
  const [opts, setOpts] = useState({ physical: false, when: "", broker: null });
  const [preview, setPreview] = useState(null);
  const [brokerQuote, setBrokerQuote] = useState(null);
  const sel = data.selected_teams || [uid];

  const otherTeams = (tid) => sel.filter((t) => t !== tid);

  const add = (tid, asset, toTid) => {
    const acq = toTid || otherTeams(tid)[0];
    if (!acq) return;
    const sent = Object.values(deal).flat().filter((a) => String(a.team) === String(tid)).length;
    const same = (a) => a.id === asset.id && String(a.team) === String(tid) && a.type === asset.type;
    if (sent >= 10 && !Object.values(deal).flat().some(same)) return;
    setPreview(null);
    setDeal((d) => {
      // One player or pick goes to one club: sending him somewhere else moves him.
      const next = Object.fromEntries(Object.entries(d).map(([club, rows]) => [club, rows.filter((a) => !same(a))]));
      return { ...next, [acq]: [...(next[acq] || []), { ...asset, team: tid }] };
    });
  };
  const remove = (acq, idx) => {
    setPreview(null);
    setDeal((d) => ({ ...d, [acq]: (d[acq] || []).filter((_, i) => i !== idx) }));
  };
  const patch = (acq, idx, change) => {
    setPreview(null);
    setDeal((d) => ({ ...d, [acq]: (d[acq] || []).map((a, i) => (i === idx ? { ...a, ...change } : a)) }));
  };

  const packageBody = (mode) => {
    const abt = {};
    sel.forEach((t) => { abt[t] = []; });
    Object.entries(deal).forEach(([acq, rows]) => {
      abt[acq] = rows.map((a) => {
        const o = { type: a.type, id: a.id, team: a.team };
        if (a.retained) o.retained = Number(a.retained);
        if (a.protection) o.protection = a.protection;
        if (a.trigger) o.conditions = [{ trigger: a.trigger, team_id: a.cond_team || a.team, player_id: a.cond_player || "", n: Number(a.cond_n || 0) }];
        if (a.round) o.round = a.round;
        if (a.year) o.year = a.year;
        return o;
      });
    });
    const body = { action: "propose", assets_by_team: abt, mode };
    if (opts.physical) body.physical = true;
    if (opts.when) body.execute_on = opts.when;
    if (opts.broker) body.broker = opts.broker;
    return body;
  };

  const doPreview = async () => {
    const r = await act(packageBody("preview"), { silent: true });
    if (r) setPreview(r);
  };
  const doExecute = async () => {
    const r = await act(packageBody("execute"));
    if (r && r.ok) {
      setDeal({});
      setPreview(null);
      setOpts({ physical: false, when: "", broker: null });
      reload();
    } else if (r) setPreview(r);
  };

  const dealPlayers = Object.values(deal).flat().filter((a) => a.type === "player" && Number(a.cap) > 1);
  const quoteBroker = async (pid) => {
    const r = await act({ action: "broker_quote", player_id: pid, pct: 50 }, { silent: true });
    setBrokerQuote(r ? { ...r, player_id: pid } : null);
  };

  const ev = preview?.evaluation;
  const cpuPartners = Object.keys(teamsById).filter((t) => t !== uid);

  return (
    <div className="gmo-grid gmo-grid--deals">
      <Card
        title="Deal Desk"
        sub="Up to six clubs and ten assets from each. Click an asset to send it; terms appear on the slip."
        className="gmo-span"
        right={
          <div className="gmo-partners">
            {[0, 1, 2, 3, 4].map((i) => (
              <select
                key={i}
                value={partners[i] || ""}
                onChange={(e) => {
                  const next = [...partners];
                  next[i] = e.target.value;
                  setPartners(next.filter(Boolean).slice(0, 5));
                  setDeal({});
                  setPreview(null);
                }}
              >
                <option value="">{i === 0 ? "Partner club…" : i === 1 ? "+ Third club (optional)" : `+ Club ${i + 2} (optional)`}</option>
                {cpuPartners.map((t) => (
                  <option key={t} value={t} disabled={partners.includes(t) && partners[i] !== t}>{teamsById[t]?.abbr} — {teamsById[t]?.name}</option>
                ))}
              </select>
            ))}
          </div>
        }
      >
        <div className={`gmo-desk gmo-desk--${Math.max(2, sel.length)}`}>
          {sel.map((tid) => {
            const a = (data.assets || {})[tid] || { players: [], picks: [] };
            const t = teamsById[tid] || {};
            return (
              <div key={tid} className={`gmo-col ${tid === uid ? "is-me" : ""}`}>
                <div className="gmo-col__head">
                  <strong>{t.abbr}</strong>
                  <small>{tid === uid ? "Your club" : `${t.direction || ""} · GM rel ${t.relation ?? "—"}`}</small>
                  {sel.length > 1 ? (
                    <button type="button" className="gmo-mini" onClick={() => add(tid, { type: "future_considerations", id: `fc-${tid}`, label: "Future considerations" })}>
                      + Future considerations
                    </button>
                  ) : null}
                </div>
                <div className="gmo-col__list">
                  {a.players.map((p) => (
                    <div key={p.id} className={`gmo-asset ${p.hold ? "is-hold" : ""}`}>
                      <span className="gmo-asset__who">
                        <Face p={p} size="xs" />
                        <b className="gmo-ovr gmo-ovr--sm">{p.ovr}</b> {p.name}
                        <small> {p.pos} · {p.loc} · {p.cap ? money(p.cap) : p.contract_type}{p.years ? ` × ${p.years}` : ""}</small>
                        {p.clause !== "None" ? <em className="gmo-tag gmo-tag--clause">{p.clause}</em> : null}
                        {p.injured ? <em className="gmo-tag gmo-tag--hurt">IR</em> : null}
                      </span>
                      <div>
                        {otherTeams(tid).map((to) => (
                          <button type="button" key={to} className="gmo-mini" onClick={() => add(tid, { type: "player", id: p.id, label: p.name, cap: p.cap }, to)}>
                            → {teamsById[to]?.abbr}
                          </button>
                        ))}
                      </div>
                    </div>
                  ))}
                  {a.picks.map((pk) => (
                    <div key={pk.id} className="gmo-asset gmo-asset--pick">
                      <span><i className="gmo-px gmo-px--pin" /> {pk.label}{pk.protection ? <em className="gmo-tag">{pk.protection.replace("_", "-")}</em> : null}</span>
                      <div>
                        {otherTeams(tid).map((to) => (
                          <button type="button" key={to} className="gmo-mini" onClick={() => add(tid, { type: "pick", id: pk.id, label: pk.label, round: pk.round, year: pk.year }, to)}>
                            → {teamsById[to]?.abbr}
                          </button>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
          {sel.length < 2 ? (
            <div className="gmo-col gmo-col--pick">
              <div className="gmo-col__head"><strong>Pick a partner</strong><small>buyers first</small></div>
              <div className="gmo-partner-grid">
                {cpuPartners
                  .map((t) => teamsById[t])
                  .filter(Boolean)
                  .sort((a, b) => ({ contend: 0, middle: 1, rebuild: 2 }[a.direction] ?? 1) - ({ contend: 0, middle: 1, rebuild: 2 }[b.direction] ?? 1))
                  .map((t) => (
                    <button type="button" key={t.id} className={`gmo-partner is-${t.direction || "middle"}`} onClick={() => { setPartners([t.id]); setDeal({}); setPreview(null); }}>
                      <b>{t.abbr}</b>
                      <small>{t.direction === "contend" ? "Buying" : t.direction === "rebuild" ? "Selling" : "Listening"}</small>
                      <em>GM {t.relation ?? "—"}</em>
                    </button>
                  ))}
              </div>
            </div>
          ) : null}
        </div>
      </Card>

      <Card title="Trade slip" sub={sel.length < 2 ? "Pick a partner club first." : "Set terms, preview, then file it."} className="gmo-slip">
        {sel.filter((t) => (deal[t] || []).length).length === 0 ? <Empty>Nothing on the slip yet.</Empty> : null}
        {sel.map((acq) =>
          (deal[acq] || []).length ? (
            <div key={acq} className="gmo-slip__team">
              <h4>{teamsById[acq]?.abbr} receives</h4>
              {(deal[acq] || []).map((a, i) => (
                <div key={`${a.type}-${a.id}`} className="gmo-slip__row">
                  <div className="gmo-slip__main">
                    <b>{a.type === "future_considerations" ? "Future considerations" : a.label}</b>
                    <small>from {teamsById[a.team]?.abbr}</small>
                    <button type="button" className="gmo-x" onClick={() => remove(acq, i)}>✕</button>
                  </div>
                  {a.type === "player" ? (
                    <label className="gmo-field">
                      Retain
                      <input type="range" min="0" max="50" step="5" value={a.retained || 0} onChange={(e) => patch(acq, i, { retained: Number(e.target.value) })} />
                      <em>{a.retained || 0}%</em>
                    </label>
                  ) : null}
                  {a.type === "pick" && Number(a.round) === 1 ? (
                    <label className="gmo-field">
                      Protection
                      <select value={a.protection || ""} onChange={(e) => patch(acq, i, { protection: e.target.value })}>
                        <option value="">Unprotected</option>
                        {(data.protections || []).map((p) => <option key={p} value={p}>{p.replace("_", "-").replace("top", "Top")} (rolls a year)</option>)}
                      </select>
                    </label>
                  ) : null}
                  {a.type === "pick" && Number(a.round) > 1 ? (
                    <div className="gmo-cond">
                      <label className="gmo-field">
                        Becomes a round-{Number(a.round) - 1}
                        <select value={a.trigger || ""} onChange={(e) => patch(acq, i, { trigger: e.target.value })}>
                          <option value="">No condition</option>
                          {(data.triggers || []).map((t) => <option key={t.id} value={t.id}>{t.label.replace("{team}", "a club").replace("{player}", "a player").replace("{n}", "N")}</option>)}
                        </select>
                      </label>
                      {a.trigger ? (
                        <div className="gmo-cond__more">
                          <select value={a.cond_team || ""} onChange={(e) => patch(acq, i, { cond_team: e.target.value })}>
                            <option value="">Club: {teamsById[a.team]?.abbr}</option>
                            {sel.map((t) => <option key={t} value={t}>{teamsById[t]?.abbr}</option>)}
                          </select>
                          {["resign", "games", "points"].includes(a.trigger) ? (
                            <select value={a.cond_player || ""} onChange={(e) => patch(acq, i, { cond_player: e.target.value })}>
                              <option value="">Which player?</option>
                              {Object.values(deal).flat().filter((x) => x.type === "player").map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
                            </select>
                          ) : null}
                          {["games", "points"].includes(a.trigger) ? (
                            <input type="number" min="1" max="82" placeholder="N" value={a.cond_n || ""} onChange={(e) => patch(acq, i, { cond_n: e.target.value })} />
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              ))}
            </div>
          ) : null,
        )}
        <div className="gmo-opts">
          <label className="gmo-check"><input type="checkbox" checked={opts.physical} onChange={(e) => setOpts({ ...opts, physical: e.target.checked })} /> Conditional on physicals</label>
          <label className="gmo-field">
            Filing
            <select value={opts.when} onChange={(e) => setOpts({ ...opts, when: e.target.value })}>
              {WHEN.map((w) => <option key={w.key} value={w.key}>{w.label}</option>)}
            </select>
          </label>
          {dealPlayers.length ? (
            <div className="gmo-broker">
              <span>Retention broker</span>
              {dealPlayers.map((p) => (
                <button type="button" key={p.id} className="gmo-mini" onClick={() => quoteBroker(p.id)}>Quote: {p.label}</button>
              ))}
              {brokerQuote ? (
                brokerQuote.ok ? (
                  <div className="gmo-broker__q">
                    <small>A third club eats {money(brokerQuote.retain_m)} of {brokerQuote.player}'s {money(brokerQuote.full_cap)}. He'd cost {money(brokerQuote.after_cap)}.</small>
                    {(brokerQuote.candidates || []).map((c) => (
                      <button
                        type="button"
                        key={c.team_id}
                        className={`gmo-mini ${opts.broker?.team_id === c.team_id ? "is-on" : ""}`}
                        onClick={() => setOpts({ ...opts, broker: { player_id: brokerQuote.player_id, team_id: c.team_id, pct: 50, fee_round: c.fee_round } })}
                      >
                        {c.abbr} · fee R{c.fee_round}
                      </button>
                    ))}
                    {opts.broker ? (
                      <label className="gmo-field">
                        Fee pick
                        <select value={opts.broker.fee_pick || ""} onChange={(e) => setOpts({ ...opts, broker: { ...opts.broker, fee_pick: e.target.value } })}>
                          <option value="">Choose your pick…</option>
                          {(((data.assets || {})[uid] || {}).picks || []).filter((pk) => Number(pk.round) >= Number(opts.broker.fee_round || 1)).map((pk) => <option key={pk.id} value={pk.id}>{pk.label}</option>)}
                        </select>
                      </label>
                    ) : null}
                  </div>
                ) : <small className="gmo-bad">{brokerQuote.reason}</small>
              ) : null}
            </div>
          ) : null}
        </div>
        <div className="gmo-slip__go">
          <button type="button" className="gmo-btn" disabled={sel.length < 2 || !Object.values(deal).flat().length} onClick={doPreview}>Preview</button>
          <button type="button" className="gmo-btn gmo-btn--go" disabled={sel.length < 2 || !Object.values(deal).flat().length} onClick={doExecute}>{opts.when ? "Agree dated deal" : "File trade"}</button>
        </div>
        {ev ? (
          <div className={`gmo-verdict ${ev.accepted ? "is-yes" : "is-no"}`}>
            <strong>{ev.accepted ? "They'd take it" : "Not accepted"}</strong>
            {ev.value_delta != null ? <span>Value to you: {ev.value_delta > 0 ? "+" : ""}{Number(ev.value_delta).toFixed(1)}</span> : null}
            {(ev.rejection_reasons || []).map((r) => <small key={r}>• {r}</small>)}
            {(preview.notes || ev.gm_power_notes || []).map((n) => <small key={n} className="gmo-note">★ {n}</small>)}
          </div>
        ) : null}
        {preview?.physical ? (
          <div className={`gmo-verdict ${preview.physical.passed ? "is-yes" : "is-no"}`}>
            <strong>Physicals</strong>
            {preview.physical.players.map((r) => <small key={r.player_id}>{r.passed ? "✔" : "✘"} {r.name} — medical grade {r.grade}</small>)}
          </div>
        ) : null}
      </Card>

      <Card title="Pick terms on file" sub="Protections roll a year when they fire; conditions are checked before the draft.">
        {(data.pick_terms || []).length === 0 ? <Empty>No protected or conditional picks yet.</Empty> : null}
        <div className="gmo-terms">
          {(data.pick_terms || []).map((t) => (
            <div key={t.pick_id} className="gmo-term">
              <b>{t.label}</b>
              <small>{teamsById[t.from]?.abbr} → {teamsById[t.to]?.abbr} · held by {t.owner}</small>
              {t.protection ? <em className="gmo-tag">{t.protection.replace("_", "-")} protected</em> : null}
              {(t.conditions || []).map((c, i) => <em key={i} className="gmo-tag gmo-tag--cond">Condition: {c.trigger}{c.n ? ` ${c.n}` : ""}</em>)}
              <span className={`gmo-status gmo-status--${String(t.status || "pending").split(" ")[0]}`}>{t.status}</span>
            </div>
          ))}
        </div>
      </Card>

      <Card title="Future considerations" sub="Small favours owed. Call one in for a friendlier price.">
        {(data.fc_ledger || []).length === 0 ? <Empty>No favours on the books.</Empty> : null}
        {(data.fc_ledger || []).map((e) => (
          <div key={e.id} className="gmo-row">
            <span><b>{e.owed_by_abbr}</b> owes <b>{e.owed_to_abbr}</b> <small>· {e.iso}</small></span>
            <span className={`gmo-status gmo-status--${e.status}`}>{e.status}</span>
            {e.status === "owed" && e.owed_to === uid ? <button type="button" className="gmo-mini" onClick={() => act({ action: "call_favor", fc_id: e.id }).then(reload)}>Call it in</button> : <span />}
          </div>
        ))}
      </Card>

      <Card title="Dated deals" sub="Agreed now, filed later.">
        {(data.scheduled || []).length === 0 ? <Empty>No pending dated deals.</Empty> : null}
        {(data.scheduled || []).map((r) => (
          <div key={r.id} className="gmo-sched">
            <div><b>{r.label}</b> <span className={`gmo-status gmo-status--${r.status}`}>{r.status}</span></div>
            {(r.summary || []).map((s) => <small key={s}>{s}</small>)}
            {r.reason ? <small className="gmo-bad">{r.reason}</small> : null}
            {r.status === "pending" ? <button type="button" className="gmo-mini" onClick={() => act({ action: "cancel_scheduled", id: r.id }).then(reload)}>Back out</button> : null}
          </div>
        ))}
      </Card>

      <Card title="Rulebook" sub="Only the rules that matter right now.">
        {(() => {
          const rules = data.rules || [];
          const live = rules.filter((r) => r.status && r.status !== "ok");
          const quiet = rules.filter((r) => !r.status || r.status === "ok");
          return (
            <>
              {live.length === 0 ? <Empty>Nothing is blocking a trade today.</Empty> : null}
              {live.map((r) => (
                <div key={r.rule} className={`gmo-rule gmo-rule--${r.status}`}>
                  <b>{r.rule}</b>
                  <small>{r.detail}</small>
                </div>
              ))}
              {quiet.length ? (
                <details className="gmo-rule-more">
                  <summary>{quiet.length} other rule{quiet.length === 1 ? "" : "s"} · all clear</summary>
                  {quiet.map((r) => (
                    <div key={r.rule} className="gmo-rule gmo-rule--ok">
                      <b>{r.rule}</b>
                      <small>{r.detail}</small>
                    </div>
                  ))}
                </details>
              ) : null}
            </>
          );
        })()}
        {(data.retention_log || []).length ? <h4 className="gmo-sub">Broker deals</h4> : null}
        {(data.retention_log || []).map((r, i) => <small key={i} className="gmo-log">{r.name}: {r.pct_of_full}% kept by {teamsById[r.broker]?.abbr}</small>)}
      </Card>
    </div>
  );
}

/* ───────────────────────────── Negotiation ───────────────────────────── */

function priceWord(mult) {
  const m = Number(mult) || 1;
  if (m >= 1.12) return "Charges you a lot more";
  if (m > 1.015) return "Charges a premium";
  if (m <= 0.9) return "Gives you a real break";
  if (m < 0.985) return "Gives you a break";
  return "Fair prices";
}

function Negotiation({ data, act, reload, teamsById, uid }) {
  const [wTeam, setWTeam] = useState("");
  const [wRoster, setWRoster] = useState([]);
  const [wResult, setWResult] = useState(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    if (!wTeam) { setWRoster([]); return; }
    getGmOffice("deals", wTeam).then((d) => setWRoster(((d.assets || {})[wTeam] || {}).players || [])).catch(() => setWRoster([]));
  }, [wTeam]);

  const ask = async (pid) => {
    const r = await act({ action: "what_would_it_take", player_id: pid }, { silent: true });
    setWResult(r);
  };
  const takeOffer = async (o) => {
    const partner = o.partner_team_id;
    const abt = {
      [partner]: (o.user_gives || []).map((a) => ({ type: a.type, id: a.id, team: uid, retained: a.retained || 0 })),
      [uid]: (o.user_gets || []).map((a) => ({ type: a.type, id: a.id, team: partner, retained: a.retained || 0 })),
    };
    const r = await act({ action: "propose", assets_by_team: abt });
    if (r?.ok) { setWResult(null); reload(); }
  };

  const rels = (data.relations || []).filter((r) => !filter || r.abbr.toLowerCase().includes(filter.toLowerCase()) || r.name.toLowerCase().includes(filter.toLowerCase()));

  return (
    <div className="gmo-grid gmo-grid--neg">
      <Card title="GM relationships" sub="Fleece a GM and he remembers. Trust lowers his prices." className="gmo-span"
        right={<input className="gmo-search" placeholder="Find a club…" value={filter} onChange={(e) => setFilter(e.target.value)} />}>
        <div className="gmo-rels">
          {rels.map((r) => (
            <div key={r.team_id} className={`gmo-rel gmo-rel--${r.tier.split(" ")[0].toLowerCase()}`}>
              <div className="gmo-rel__top">
                <strong>{r.abbr}</strong>
                <small>{r.gm || "GM"} · {r.direction}</small>
              </div>
              <Meter value={r.score} tone={r.score >= 62 ? "green" : r.score >= 42 ? "yellow" : "red"} />
              <div className="gmo-rel__stats">
                <span>{r.tier}</span>
                <span className={r.price_mult > 1.015 ? "is-neg" : r.price_mult < 0.985 ? "is-pos" : ""}>{priceWord(r.price_mult)}</span>
              </div>
              <div className="gmo-pips" title="Rejections today">
                {Array.from({ length: r.patience_limit || 4 }).map((_, i) => <i key={i} className={i < r.patience_used ? "is-used" : ""} />)}
              </div>
              <div className="gmo-rel__tags">
                {r.favors ? <em className="gmo-tag gmo-tag--good">Owes you {r.favors}</em> : null}
                {r.leverage ? <em className={`gmo-tag ${r.leverage.worked ? "gmo-tag--good" : "gmo-tag--hurt"}`}>{r.leverage.worked ? "Leverage" : "Bluff burned"}</em> : null}
              </div>
              {r.history?.[0] ? <small className="gmo-rel__why">{r.history[0].delta > 0 ? "▲" : "▼"} {r.history[0].why}</small> : null}
              {String(r.team_id) === String(wTeam) && !r.leverage ? (
                <button type="button" className="gmo-mini" title="Only works while you're talking to this club. Burns trust if he calls it." onClick={() => act({ action: "bluff", team_id: r.team_id }).then(reload)}>Claim a better offer</button>
              ) : null}
            </div>
          ))}
        </div>
      </Card>

      <Card title="What would it take?" sub="Their GM names his price. Showing interest can bring rival bidders.">
        <div className="gmo-inline">
          <select value={wTeam} onChange={(e) => { setWTeam(e.target.value); setWResult(null); }}>
            <option value="">Pick a club…</option>
            {Object.keys(teamsById).filter((t) => t !== uid).map((t) => <option key={t} value={t}>{teamsById[t].abbr} — {teamsById[t].name}</option>)}
          </select>
        </div>
        <div className="gmo-scroll">
          {wRoster.filter((p) => p.loc === "NHL" || p.loc === "AHL" || p.loc === "Prospect").slice(0, 30).map((p) => (
            <PlayerLine key={p.id} p={p}><button type="button" className="gmo-mini" onClick={() => ask(p.id)}>Ask</button></PlayerLine>
          ))}
        </div>
        {wResult ? (
          <div className="gmo-wwit">
            <p className="gmo-quote">{wResult.message}</p>
            {wResult.rivals ? <small className="gmo-bad">Rivals in: {(wResult.rivals.teams || []).map((t) => teamsById[t]?.abbr).join(", ")}</small> : null}
            {(wResult.offers || []).map((o, i) => (
              <div key={i} className="gmo-offer">
                <div><em>You send</em>{(o.user_gives || []).map((a) => <b key={a.id}>{a.name}{a.ovr ? ` (${a.ovr})` : ""}</b>)}</div>
                <div><em>You get</em>{(o.user_gets || []).map((a) => <b key={a.id}>{a.name}{a.ovr ? ` (${a.ovr})` : ""}</b>)}</div>
                <button type="button" className="gmo-btn gmo-btn--go" onClick={() => takeOffer(o)}>Take it</button>
              </div>
            ))}
          </div>
        ) : null}
      </Card>

      <Card title="Shop, hold, auction" sub="Public shopping brings calls but hurts him; quiet keeps it in the family.">
        <div className="gmo-scroll gmo-scroll--tall">
          {(data.my_players || []).map((p) => {
            const shop = (data.shopping || []).find((s) => s.id === p.id);
            return (
              <PlayerLine key={p.id} p={p}>
                <select value={shop?.mode || "off"} onChange={(e) => act({ action: "shop", player_id: p.id, mode: e.target.value }).then(reload)}>
                  <option value="off">Not shopping</option>
                  <option value="quiet">Quietly</option>
                  <option value="public">Publicly</option>
                </select>
                <button type="button" className={`gmo-mini ${p.hold ? "is-on" : ""}`} onClick={() => act({ action: "hold", player_id: p.id, on: !p.hold, days: 3 }).then(reload)}>{p.hold ? "Back on the market" : "Off-limits 3 days"}</button>
                <button type="button" className="gmo-mini" onClick={() => act({ action: "auction_start", player_id: p.id, days: 2 }).then(reload)}>Auction</button>
                {p.clause !== "None" ? <button type="button" className="gmo-mini" onClick={() => act({ action: "leak", player_id: p.id, kind: "ntc" }).then(reload)}>Leak</button> : null}
              </PlayerLine>
            );
          })}
        </div>
      </Card>

      <Card title="Auctions" sub="Bids close on the date shown; best package wins.">
        {(data.auctions || []).length === 0 ? <Empty>No auctions running.</Empty> : null}
        {(data.auctions || []).map((a) => (
          <div key={a.player_id} className="gmo-auction">
            <div className="gmo-auction__head">
              <b>{a.name}</b>
              <span className={`gmo-status gmo-status--${a.status}`}>{a.status === "open" ? `${a.days_left} day(s) left` : "closed"}</span>
              {a.status === "open" ? <button type="button" className="gmo-mini" onClick={() => act({ action: "auction_close_now", player_id: a.player_id }).then(reload)}>Close now</button> : null}
            </div>
            {(a.bids || []).map((b, i) => (
              <div key={i} className="gmo-offer">
                <div><em>{teamsById[b.partner_team_id]?.abbr} offers</em>{(b.user_gets || []).map((x) => <b key={x.id}>{x.name}{x.ovr ? ` (${x.ovr})` : ""}</b>)}</div>
                <button type="button" className="gmo-btn gmo-btn--go" onClick={() => act({ action: "auction_accept", player_id: a.player_id, index: i }).then(reload)}>Accept</button>
              </div>
            ))}
            {a.status === "closed" && !(a.bids || []).length ? <small className="gmo-bad">No bids met your price.</small> : null}
          </div>
        ))}
      </Card>

      <Card title="Rival interest & holds">
        {(data.rivals || []).map((r) => (
          <div key={r.player_id} className="gmo-row">
            <span><b>{r.name}</b> <small>({r.team})</small></span>
            <span className="gmo-bad">{r.rivals.join(", ")} bidding</span>
            <small>{r.days_left}d</small>
          </div>
        ))}
        {(data.holds || []).map((h) => (
          <div key={h.player_id} className="gmo-row">
            <span><b>{h.name}</b></span><span>Held out (trade)</span><small>{h.days_left}d</small>
          </div>
        ))}
        {!(data.rivals || []).length && !(data.holds || []).length ? <Empty>No rival bidders or held players.</Empty> : null}
      </Card>
    </div>
  );
}

/* ───────────────────────────── Contracts ───────────────────────────── */

function NtcGrid({ detail, act, reload, uid }) {
  if (!detail) return <Empty>No clause players on this club.</Empty>;
  const p = detail.player;
  const counts = detail.grid.reduce((m, g) => ({ ...m, [g.status]: (m[g.status] || 0) + 1 }), {});
  const conferences = ["Eastern", "Western"];
  return (
    <div className="gmo-ntc">
      <div className="gmo-ntc__hero">
        <Face p={p} size="md" />
        <div className="gmo-ntc__id">
          <em className="gmo-tag gmo-tag--clause gmo-tag--big">{detail.clause.label}</em>
          <h2>{p.name}</h2>
          <small>{p.pos} · {p.age} · {money(p.cap)} × {p.years} · {p.team}</small>
          <p>{detail.summary}</p>
        </div>
        <div className="gmo-ntc__legend">
          <span className="gmo-key gmo-key--approved">Approved {counts.approved || 0}</span>
          <span className="gmo-key gmo-key--blocked">On his no-trade list {counts.blocked || 0}</span>
          <span className="gmo-key gmo-key--ask">Must ask {counts.ask || 0}</span>
          {counts.open ? <span className="gmo-key gmo-key--open">Open {counts.open}</span> : null}
          {detail.leak_bonus ? <span className="gmo-key gmo-key--leak">Media pressure +{Math.round(detail.leak_bonus * 100)}%</span> : null}
          {p.team_id === uid ? <button type="button" className="gmo-mini" onClick={() => act({ action: "leak", player_id: p.id, kind: "ntc" }).then(reload)}>Leak "not in our plans"</button> : null}
        </div>
      </div>
      {(detail.clause_by_year || []).length ? (
        <div className="gmo-years">
          {detail.clause_by_year.map((c, i) => (
            <span key={i} className={`gmo-year gmo-year--${String(c || "none").toLowerCase().replace(/[^a-z]/g, "")}`}>
              <b>Y{i + 1}</b>{c || "—"}
            </span>
          ))}
        </div>
      ) : null}
      {conferences.map((conf) => {
        const rows = detail.grid.filter((g) => (g.conference || "").startsWith(conf.slice(0, 4)));
        if (!rows.length) return null;
        return (
          <div key={conf} className="gmo-ntc__conf">
            <h4>{conf}</h4>
            <div className="gmo-ntc__tiles">
              {rows.map((g) => (
                <div key={g.team_id} className={`gmo-tile gmo-tile--${g.status}`} title={`${g.abbr}: ${g.status}${g.chance != null ? ` · ${pct(g.chance)} to waive` : ""}`}>
                  <strong>{g.abbr}</strong>
                  <span>{g.status === "blocked" ? "✖" : g.status === "approved" ? "✔" : g.chance != null ? pct(g.chance) : "—"}</span>
                  <i style={{ height: `${Math.round((g.chance || 0) * 100)}%` }} />
                </div>
              ))}
            </div>
          </div>
        );
      })}
      {detail.grid.some((g) => !g.conference) ? (
        <div className="gmo-ntc__tiles">
          {detail.grid.filter((g) => !g.conference).map((g) => (
            <div key={g.team_id} className={`gmo-tile gmo-tile--${g.status}`}><strong>{g.abbr}</strong><span>{g.chance != null ? pct(g.chance) : "—"}</span></div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function Contracts({ data, act, reload, teamsById, uid, clauseTeam, setClauseTeam, setPlayerId }) {
  const [offer, setOffer] = useState({});
  const [loanTo, setLoanTo] = useState("");
  const [rightsTo, setRightsTo] = useState("");
  return (
    <div className="gmo-grid gmo-grid--contracts">
      <Card title="No-trade lists" sub="Who can he be traded to — and the odds he waives for everyone else." className="gmo-span"
        right={
          <select value={clauseTeam || uid} onChange={(e) => { setClauseTeam(e.target.value); setPlayerId(""); }}>
            {Object.keys(teamsById).map((t) => <option key={t} value={t}>{teamsById[t].abbr}{t === uid ? " (you)" : ""}</option>)}
          </select>
        }>
        <div className="gmo-ntcwrap">
          <div className="gmo-ntclist">
            {(data.clause_players || []).map((p) => (
              <button type="button" key={p.id} className={`gmo-ntcpick ${data.ntc_detail?.player?.id === p.id ? "is-on" : ""}`} onClick={() => setPlayerId(p.id)}>
                <Face p={p} size="xs" />
                <em className="gmo-tag gmo-tag--clause">{p.clause}</em>
                <b>{p.name}</b>
                <small>{money(p.cap)} × {p.years}</small>
              </button>
            ))}
            {!(data.clause_players || []).length ? <Empty>No NTC/NMC contracts.</Empty> : null}
          </div>
          <NtcGrid detail={data.ntc_detail} act={act} reload={reload} uid={uid} />
        </div>
      </Card>

      <Card title="Permission to talk" sub="Agree his extension before you trade for him; it's signed the moment the deal clears.">
        <div className="gmo-scroll">
          {(data.expiring_cpu || []).slice(0, 18).map((p) => {
            const perm = (data.permissions || []).find((x) => x.player_id === p.id);
            const o = offer[p.id] || {};
            return (
              <div key={p.id} className="gmo-perm">
                <PlayerLine p={p}>
                  {!perm ? <button type="button" className="gmo-mini" onClick={() => act({ action: "permission", player_id: p.id }).then(reload)}>Ask permission</button>
                    : <span className={`gmo-status gmo-status--${perm.status}`}>{perm.status}</span>}
                </PlayerLine>
                {perm && perm.status === "granted" ? (
                  <div className="gmo-inline">
                    <small>Ask {perm.ask?.years} × {money(perm.ask?.aav_m)}</small>
                    <input type="number" step="0.25" placeholder="AAV $M" value={o.aav ?? ""} onChange={(e) => setOffer({ ...offer, [p.id]: { ...o, aav: e.target.value } })} />
                    <input type="number" min="1" max="8" placeholder="Yrs" value={o.yrs ?? ""} onChange={(e) => setOffer({ ...offer, [p.id]: { ...o, yrs: e.target.value } })} />
                    <button type="button" className="gmo-mini" onClick={() => act({ action: "permission", player_id: p.id, aav_m: Number(o.aav || perm.ask?.aav_m), years: Number(o.yrs || perm.ask?.years) }).then(reload)}>Offer</button>
                  </div>
                ) : null}
                {perm && perm.status === "agreed" ? <small className="gmo-good">Agreed: {perm.years} × {money(perm.aav_m)} — trade for him to lock it in.</small> : null}
              </div>
            );
          })}
        </div>
      </Card>

      <Card title="Trade demands & agents" sub="Agents steer players toward some cities and block others. A leaked demand lowers the return.">
        {(data.demands || []).length === 0 ? <Empty>No open trade demands.</Empty> : null}
        {(data.demands || []).map((d) => (
          <div key={d.id} className="gmo-demand">
            <div><b>{d.name}</b> <small>{d.team} · {d.ovr}</small> {d.public ? <em className="gmo-tag gmo-tag--hurt">Public</em> : <em className="gmo-tag gmo-tag--good">Quiet</em>}</div>
            <div className="gmo-chips"><em>Prefers</em>{(d.agent?.preferred || []).map((a) => <span key={a} className="gmo-chip gmo-chip--go">{a}</span>)}</div>
            <div className="gmo-chips"><em>Blocks</em>{(d.agent?.blocked || []).map((a) => <span key={a} className="gmo-chip gmo-chip--no">{a}</span>)}</div>
          </div>
        ))}
      </Card>

      <Card title="Negotiating rights" sub={data.rights_window ? "May–June: trade a pending free agent's rights for a pick." : "Opens in May. Prices shown for planning."}>
        <div className="gmo-inline">
          <select value={rightsTo} onChange={(e) => setRightsTo(e.target.value)}>
            <option value="">Sell to club…</option>
            {Object.keys(teamsById).filter((t) => t !== uid).map((t) => <option key={t} value={t}>{teamsById[t].abbr}</option>)}
          </select>
        </div>
        <div className="gmo-scroll">
          {(data.expiring_mine || []).map((p) => (
            <PlayerLine key={p.id} p={p}>
              <em className="gmo-tag">{p.expiring}{p.qo_m ? ` · QO ${money(p.qo_m)}` : ""}</em>
              <button type="button" className="gmo-mini" disabled={!data.rights_window || !rightsTo} onClick={() => act({ action: "rights_trade", player_id: p.id, team_id: rightsTo }).then(reload)}>Sell for R{p.rights_round}</button>
            </PlayerLine>
          ))}
          <h4 className="gmo-sub">Buy rights</h4>
          {(data.expiring_cpu || []).slice(0, 12).map((p) => (
            <PlayerLine key={p.id} p={p}>
              <em className="gmo-tag">{p.expiring}</em>
              <button type="button" className="gmo-mini" disabled={!data.rights_window} onClick={() => act({ action: "rights_trade", player_id: p.id }).then(reload)}>Buy for R{p.rights_round}</button>
            </PlayerLine>
          ))}
        </div>
      </Card>

      <Card title="Unsigned draftees" sub="Sign by June 1, two years after the draft, or lose him. Near the deadline, clubs pay less.">
        {(data.draftees || []).length === 0 ? <Empty>Every draftee is signed.</Empty> : null}
        {(data.draftees || []).map((p) => (
          <div key={p.id} className="gmo-draftee">
            <b>{p.name}</b><small>{p.pos} · {p.age} · {Number(p.pot) >= 90 ? "A" : Number(p.pot) >= 84 ? "B+" : Number(p.pot) >= 78 ? "B" : Number(p.pot) >= 72 ? "C+" : "C"} prospect</small>
            <Meter value={Math.max(0, 730 - p.days_to_deadline)} max={730} tone={p.days_to_deadline <= 120 ? "red" : "yellow"} />
            <em className={p.days_to_deadline <= 120 ? "gmo-bad" : ""}>{p.days_to_deadline} days</em>
          </div>
        ))}
      </Card>

      <Card title="AHL loans" sub="Send an AHL-contract player to another farm for ice time. He comes back.">
        <div className="gmo-inline">
          <select value={loanTo} onChange={(e) => setLoanTo(e.target.value)}>
            <option value="">Loan to club…</option>
            {Object.keys(teamsById).filter((t) => t !== uid).map((t) => <option key={t} value={t}>{teamsById[t].abbr}</option>)}
          </select>
        </div>
        {(data.loanable || []).map((p) => (
          <PlayerLine key={p.id} p={p}>
            <button type="button" className="gmo-mini" disabled={!loanTo} onClick={() => act({ action: "loan", player_id: p.id, team_id: loanTo }).then(reload)}>Loan</button>
          </PlayerLine>
        ))}
        {(data.loans || []).map((l) => (
          <div key={l.id} className="gmo-row">
            <span><b>{l.name}</b> → {teamsById[l.to]?.abbr}</span>
            <span className={`gmo-status gmo-status--${l.status}`}>{l.status}{l.ovr_end ? ` · ${l.ovr_start}→${l.ovr_end}` : ""}</span>
            {l.status === "active" ? <button type="button" className="gmo-mini" onClick={() => act({ action: "loan_recall", loan_id: l.id }).then(reload)}>Recall</button> : <span />}
          </div>
        ))}
      </Card>

      <Card title="Paper moves & AHL playoffs" sub={`Deadline-week paper transactions keep waiver-exempt kids AHL-playoff eligible. Eligible now: ${data.ahl_playoff?.eligible || 0}.`}>
        {(data.paper_candidates || []).length === 0 ? <Empty>No waiver-exempt players on the NHL roster.</Empty> : null}
        {(data.paper_candidates || []).map((p) => (
          <PlayerLine key={p.id} p={p}>
            {(data.ahl_playoff?.paper || []).includes(p.id) ? <em className="gmo-tag gmo-tag--good">Filed</em>
              : <button type="button" className="gmo-mini" onClick={() => act({ action: "paper", player_id: p.id }).then(reload)}>Paper move</button>}
          </PlayerLine>
        ))}
      </Card>
    </div>
  );
}

/* ───────────────────────────── Intel ───────────────────────────── */

function ScoutReport({ r }) {
  return (
    <div className="gmo-report">
      <div className="gmo-report__head">
        <Face p={{ ...r, pos: r.pos }} size="sm" />
        <span className="gmo-ovr">{r.ovr}</span>
        <div><b>{r.name}</b><small>{r.pos} · {r.age} · {r.team} · filed {r.iso}</small></div>
        <span className="gmo-pot">POT {r.pot}</span>
      </div>
      <div className="gmo-report__grid">
        <div><em>Verdict</em><b>{r.verdict}</b><small>{r.upside}</small></div>
        <div><em>Form</em><b>{r.form?.pts} pts / {r.form?.gp} GP</b><small>{r.form?.ppg} P/GP{r.form?.xgf_pct != null ? ` · xGF ${r.form.xgf_pct}%` : ""}</small></div>
        <div><em>Medical</em><b className={`gmo-grade gmo-grade--${r.medical?.grade}`}>{r.medical?.grade}</b><small>{r.medical?.games_lost_career} games lost</small></div>
        <div><em>Room</em><b>{r.character?.tag}</b><small>{(r.character?.flags || []).join(" · ") || "No flags"}</small></div>
      </div>
      <div className="gmo-bars">
        {[["Consistency", r.consistency], ["Clutch", r.clutch], ["Playoff nerves", r.playoff_nerves], ["Coachable", r.character?.coachable], ["Leadership", r.character?.leadership]].map(([k, v]) => (
          <label key={k}><span>{k}</span><Meter value={v} tone={k === "Playoff nerves" ? (v > 60 ? "red" : "green") : v >= 60 ? "green" : v >= 40 ? "yellow" : "red"} /><b>{v}</b></label>
        ))}
      </div>
      <p className="gmo-quote">"{r.note}"</p>
    </div>
  );
}

function CapBars({ f }) {
  if (!f || !f.years) return null;
  const maxCap = Math.max(...f.years.map((y) => y.cap || 1));
  return (
    <div className="gmo-cap">
      <h4>{f.abbr}</h4>
      {f.years.map((y) => {
        const c = (y.committed / maxCap) * 100;
        const r = (y.retained / maxCap) * 100;
        const rf = Math.max(0, Math.min(100 - c - r, (y.rfa_raises / maxCap) * 100));
        return (
          <div key={y.season} className="gmo-cap__row">
            <span className="gmo-cap__season">{y.season}</span>
            <div className="gmo-cap__bar">
              <i className="seg-c" style={{ width: `${c}%` }} />
              <i className="seg-r" style={{ width: `${r}%` }} />
              <i className="seg-f" style={{ width: `${rf}%` }} />
            </div>
            <span className={`gmo-cap__space ${y.space_after_rfas < 0 ? "is-neg" : ""}`}>{money(y.space)} <small>→ {money(y.space_after_rfas)} after RFAs</small></span>
            <small className="gmo-cap__exp">{(y.expiring || []).slice(0, 4).map((e) => `${e.name} (${e.status} ${e.ovr})`).join(" · ") || "No expiring deals"}</small>
          </div>
        );
      })}
      <div className="gmo-cap__key"><span className="k-c">Committed</span><span className="k-r">Retained</span><span className="k-f">Projected RFA raises</span></div>
    </div>
  );
}

function Intel({ data, act, reload, teamsById, uid, intelTeam, setIntelTeam, setPlayerId }) {
  const [roster, setRoster] = useState([]);
  useEffect(() => {
    if (!intelTeam) { setRoster([]); return; }
    getGmOffice("deals", intelTeam).then((d) => setRoster(((d.assets || {})[intelTeam] || {}).players || [])).catch(() => setRoster([]));
  }, [intelTeam]);
  const mg = data.market_guide || {};
  const maxV = Math.max(1, ...(mg.rows || []).map((r) => r.value));
  const board = data.board || [];
  const focus = data.focus;
  return (
    <div className="gmo-grid gmo-grid--intel">
      <Card title="Pro scouts" sub={`${(data.scouts?.assignments || []).length}/${data.scouts?.slots || 3} on assignment. Reports take a few days.`} className="gmo-span">
        <div className="gmo-scouts">
          {Array.from({ length: data.scouts?.slots || 3 }).map((_, i) => {
            const a = (data.scouts?.assignments || [])[i];
            return (
              <div key={i} className={`gmo-scout ${a ? "is-busy" : ""}`}>
                <span className="gmo-scout__ico gmo-px gmo-px--star" aria-hidden="true" />
                {a ? (<><b>{a.name}</b><small>{teamsById[a.team_id]?.abbr} · report day {a.ready_day}</small></>) : <small>Free — pick a target below</small>}
              </div>
            );
          })}
        </div>
        <div className="gmo-inline">
          <select value={intelTeam} onChange={(e) => setIntelTeam(e.target.value)}>
            <option value="">Scout a club…</option>
            {Object.keys(teamsById).filter((t) => t !== uid).map((t) => <option key={t} value={t}>{teamsById[t].abbr} — {teamsById[t].name}</option>)}
          </select>
        </div>
        <div className="gmo-scroll">
          {roster.slice(0, 30).map((p) => (
            <PlayerLine key={p.id} p={p} onClick={() => setPlayerId(p.id)}>
              <button type="button" className="gmo-mini" onClick={() => act({ action: "pro_scout", player_id: p.id }).then(reload)}>Assign scout</button>
              <button type="button" className="gmo-mini" onClick={() => setPlayerId(p.id)}>Medical & room</button>
            </PlayerLine>
          ))}
        </div>
      </Card>

      {focus ? (
        <Card title={`File: ${focus.player.name}`} sub={focus.report ? "Full pro-scout report" : `Without a scout: OVR reads ${focus.fog?.ovr_lo}–${focus.fog?.ovr_hi}, character unknown`}>
          {focus.report ? <ScoutReport r={focus.report} /> : null}
          <div className="gmo-med">
            <div className={`gmo-grade gmo-grade--${focus.medical.grade} gmo-grade--big`}>{focus.medical.grade}</div>
            <div>
              <b>Medical</b>
              <small>{focus.medical.injuries} injuries · {focus.medical.games_lost_career} games lost · {focus.medical.major} major{focus.medical.current ? ` · HURT (${focus.medical.games_remaining} games left)` : ""}</small>
              <small>{(focus.medical.recent || []).map((x) => `${x.label} (${x.games}g)`).join(" · ")}</small>
            </div>
          </div>
          <div className="gmo-med">
            <div className="gmo-roomtag">{focus.room.tag}</div>
            <div>
              <b>Locker room</b>
              <small>{(focus.room.flags || []).join(" · ") || "Nothing your contacts flagged."}</small>
              {(focus.room.recent || []).map((h, i) => <small key={i}>• {h}</small>)}
            </div>
          </div>
        </Card>
      ) : null}

      <Card title="Scout reports">
        {(data.scouts?.reports || []).length === 0 ? <Empty>No reports filed yet.</Empty> : null}
        <div className="gmo-scroll gmo-scroll--tall">{(data.scouts?.reports || []).map((r) => <ScoutReport key={r.player_id + r.day} r={r} />)}</div>
      </Card>

      <Card title="Market price guide" sub={`What assets are going for today, in trade value. 1.0 = an average ${mg.draft_year || ""} 1st.`}>
        <div className="gmo-market">
          {(mg.rows || []).map((r) => (
            <div key={r.asset} className="gmo-market__row">
              <span>{r.asset}</span>
              <div className="gmo-market__bar"><i style={{ width: `${Math.max(3, (r.value / maxV) * 100)}%` }} /></div>
              <b>{r.firsts != null ? `${r.firsts}×` : Math.round(r.value)}</b>
            </div>
          ))}
          {mg.error ? <small className="gmo-bad">{mg.error}</small> : null}
        </div>
      </Card>

      <Card title="3-year cap forecast" sub="Committed money, retained hits and next summer's RFA raises."
        right={
          <select value={data.cap_forecast?.partner?.team_id || ""} onChange={(e) => setIntelTeam(e.target.value)}>
            <option value="">Compare a club…</option>
            {Object.keys(teamsById).filter((t) => t !== uid).map((t) => <option key={t} value={t}>{teamsById[t].abbr}</option>)}
          </select>
        }>
        <CapBars f={data.cap_forecast?.mine} />
        <CapBars f={data.cap_forecast?.partner} />
      </Card>

      <Card title="Trade tree" sub="Your deals re-graded on what happened after.">
        {(data.trade_tree?.mine || []).length === 0 ? <Empty>Make a trade from here and it's tracked.</Empty> : null}
        {(data.trade_tree?.mine || []).map((t) => (
          <div key={t.trade_id} className="gmo-tree">
            <div className="gmo-tree__head">
              <b>{t.iso}</b> <small>with {t.partners.join(", ")}</small>
              <span className="gmo-tree__then">Day of: {t.grade_then}</span>
              <span className={`gmo-grade gmo-grade--${t.grade_now}`}>{t.grade_now}</span>
            </div>
            <div className="gmo-tree__sides">
              <div><em>In</em>{t.in.map((p) => <small key={p.name}>{p.name} {p.ovr_then}→{p.ovr_now} · {p.pts_since} pts</small>)}{(t.picks_in || []).map((x) => <small key={x}><i className="gmo-px gmo-px--pin" /> {x}</small>)}</div>
              <div><em>Out</em>{t.out.map((p) => <small key={p.name}>{p.name} {p.ovr_then}→{p.ovr_now} · now {p.now_with}</small>)}{(t.picks_out || []).map((x) => <small key={x}><i className="gmo-px gmo-px--pin" /> {x}</small>)}</div>
            </div>
          </div>
        ))}
        {(data.trade_tree?.league || []).length ? <h4 className="gmo-sub">Around the league</h4> : null}
        {(data.trade_tree?.league || []).slice(0, 8).map((h, i) => (
          <small key={i} className="gmo-log">{h.headline?.replace("TRADE EXECUTED: ", "")}{(h.branches || []).length ? ` — 🌿 ${h.branches.join(", ")} moved again` : ""}</small>
        ))}
      </Card>

      <Card title="Buyers & sellers" sub="From standings, direction, form and cap room." className="gmo-span">
        <MarketSpectrum board={board} />
        <div className="gmo-board">
          {["Buyer", "On the fence", "Seller"].map((lab) => (
            <div key={lab} className={`gmo-board__col gmo-board__col--${lab.split(" ")[0].toLowerCase()}`}>
              <h4>{lab}s</h4>
              {board.filter((b) => b.label === lab).map((b) => (
                <div key={b.team_id} className="gmo-board__team">
                  <b>{b.abbr}</b>
                  <small>{b.projected ? `proj ${Math.round(Number(b.pct || 0) * 164)} pts` : `${b.points ?? "—"} pts`} · {money(b.cap_space)} room{b.need ? ` · needs ${b.need}` : ""}</small>
                  <span className={b.hot > 0 ? "is-pos" : b.hot < 0 ? "is-neg" : ""}>{b.hot > 0 ? `🔥${b.hot}` : b.hot < 0 ? `❄${-b.hot}` : ""}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

/** One line, sellers on the left and buyers on the right, every club placed by its score. */
function MarketSpectrum({ board }) {
  const rows = (board || []).filter((b) => Number.isFinite(Number(b.score)));
  if (rows.length < 2) return null;
  const lim = Math.max(1.5, ...rows.map((b) => Math.abs(Number(b.score))));
  const placed = [...rows]
    .sort((a, b) => Number(a.score) - Number(b.score))
    .map((b, i) => ({ ...b, x: 50 + (Number(b.score) / lim) * 46, lane: i % 3 }));
  return (
    <div className="gmo-spectrum" aria-label="Market spectrum, sellers to buyers">
      <div className="gmo-spectrum__track">
        <span className="gmo-spectrum__zone is-seller" style={{ width: `${50 - (0.5 / lim) * 46}%` }} />
        <span className="gmo-spectrum__zone is-fence" style={{ width: `${(1 / lim) * 46}%` }} />
        <span className="gmo-spectrum__zone is-buyer" />
        {placed.map((b) => (
          <i
            key={b.team_id}
            className={`gmo-spectrum__dot lane-${b.lane} is-${String(b.label).split(" ")[0].toLowerCase()}`}
            style={{ left: `${b.x}%` }}
            title={`${b.abbr} · ${b.label} (${Number(b.score).toFixed(2)})`}
          >
            {b.abbr}
          </i>
        ))}
      </div>
      <div className="gmo-spectrum__ends"><span>◀ Selling</span><span>On the fence</span><span>Buying ▶</span></div>
    </div>
  );
}

/* ───────────────────────────── Org & Deadline ───────────────────────────── */

function RentalCurve({ points, now }) {
  if (!points || !points.length) return null;
  const W = 560;
  const H = 130;
  const max = Math.max(...points.map((p) => p.premium), 0.01);
  const path = points.map((p, i) => `${i ? "L" : "M"}${(i / (points.length - 1)) * W},${H - (p.premium / max) * (H - 10)}`).join(" ");
  return (
    <svg className="gmo-curve" viewBox={`0 0 ${W} ${H + 18}`} role="img" aria-label="Rental premium by days to deadline">
      <path d={`${path} L${W},${H} L0,${H} Z`} className="gmo-curve__fill" />
      <path d={path} className="gmo-curve__line" />
      <text x="0" y={H + 14}>60 days</text>
      <text x={W - 64} y={H + 14}>Deadline</text>
      <text x={W - 46} y="14">+{Math.round(max * 100)}%</text>
      {now ? <text x="6" y="12">Now: +{(now * 100).toFixed(1)}%</text> : null}
    </svg>
  );
}

function Org({ data, act, reload, teamsById }) {
  const o = data.owner || {};
  const c = data.coach || {};
  const fr = data.frenzy || {};
  const ex = data.expansion || {};
  const [prot, setProt] = useState(ex.protected || []);
  useEffect(() => { setProt(ex.protected || []); }, [ex.protected]);
  const roster = ex.roster || [];
  const count = (b) => roster.filter((p) => prot.includes(p.id) && (b === "G" ? p.pos === "G" : b === "D" ? ["D", "LD", "RD"].includes(p.pos) : !["G", "D", "LD", "RD"].includes(p.pos))).length;
  const hours = [9, 10, 11, 12, 13, 14, 15];
  return (
    <div className="gmo-grid gmo-grid--org">
      <Card title="Ownership" sub={`${o.market || ""} market · ${o.needs_approval ? "a hands-on owner: big deals need sign-off" : "lets you run the hockey side"}`}>
        <div className="gmo-budget">
          <div className="gmo-budget__nums"><b>{money(o.payroll_m)}</b><small>owed this season vs {money(o.budget_m)} budget (cap {money(o.cap_m)})</small></div>
          <Meter value={o.payroll_m} max={o.budget_m || 1} tone={o.payroll_m > o.budget_m ? "red" : "green"} />
        </div>
        <div className="gmo-bars">
          {[["Ambition", o.ambition], ["Spending", o.willingness], ["Meddling", o.meddling]].map(([k, v]) => (
            <label key={k}><span>{k}</span><Meter value={(v || 0) * 100} tone={k === "Meddling" ? "red" : "blue"} /><b>{Math.round((v || 0) * 100)}</b></label>
          ))}
        </div>
        <div className="gmo-inline">
          {o.approval_active ? <em className="gmo-tag gmo-tag--good">Approval active</em> : null}
          <button type="button" className="gmo-btn" onClick={() => act({ action: "owner_ask", reason: "budget" }).then(reload)}>Ask ownership for room</button>
        </div>
        {(o.asks || []).map((a, i) => <small key={i} className="gmo-log">{a.ok ? "✔ approved" : "✘ denied"} · day {a.day}</small>)}
      </Card>

      <Card title={String(c.name || "").trim().length > 3 ? `Head coach · ${c.name}` : "Head coach"} sub="Get him what he asks for; trade his go-to guys and he'll let you know.">
        <div className="gmo-budget">
          <div className="gmo-budget__nums"><b>{c.gm_trust}</b><small>trust in the GM</small></div>
          <Meter value={c.gm_trust} tone={c.gm_trust >= 60 ? "green" : c.gm_trust >= 40 ? "yellow" : "red"} />
        </div>
        <ul className="gmo-asks">
          {(c.requests || []).map((r) => (
            <li key={r.kind} className={r.met ? "is-met" : ""}><i>{r.met ? "✔" : "•"}</i><b>{r.label}</b><small>{r.why}</small></li>
          ))}
        </ul>
      </Card>

      {fr.active || (Number.isFinite(Number(data.deadline?.days_to_deadline)) && Number(data.deadline?.days_to_deadline) <= 7) ? (
        <Card title="Deadline frenzy" sub={fr.active ? "It's deadline day. The phones won't stop." : `${data.deadline?.days_to_deadline ?? "—"} days to the deadline.`}>
          <div className="gmo-clock">
            {hours.map((h) => (
              <span key={h} className={`gmo-clock__h ${fr.active && h <= fr.hour ? "is-past" : ""} ${fr.active && h === fr.hour ? "is-now" : ""}`}>{h > 12 ? h - 12 : h}{h >= 12 ? "pm" : "am"}</span>
            ))}
          </div>
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!fr.active || fr.hour >= 15} onClick={() => act({ action: "frenzy_next" }).then(reload)}>Next hour ▶</button>
          {(fr.calls || []).map((call, i) => (
            <div key={i} className="gmo-call">
              <em>{call.hour}:00</em>
              {call.rumor ? <span><i className="gmo-px gmo-px--mail" /> {call.rumor}</span> : <span><i className="gmo-px gmo-px--bolt" /> {teamsById[call.partner_team_id]?.abbr}: {(call.user_gets || []).map((x) => x.name).join(", ")} for {(call.user_gives || []).map((x) => x.name).join(", ")}</span>}
            </div>
          ))}
        </Card>
      ) : (
        <Card title="Deadline frenzy" sub="Opens the week of the trade deadline.">
          <Empty>{Number.isFinite(Number(data.deadline?.days_to_deadline)) && Number(data.deadline?.days_to_deadline) < 99 ? `${Number(data.deadline?.days_to_deadline)} days to go. Hour-by-hour calls start on deadline day.` : "The deadline has passed for this season."}</Empty>
        </Card>
      )}

      <Card title="Rental pricing curve" sub="What contenders add for an expiring player as the deadline nears.">
        <RentalCurve points={[...(data.rental_curve || [])]} now={data.rental_now} />
      </Card>

      <Card title="Fans & the room" sub="How the last deal landed.">
        <div className="gmo-budget">
          <div className="gmo-budget__nums"><b>{data.fan_confidence}</b><small>fan confidence</small></div>
          <Meter value={data.fan_confidence} tone={data.fan_confidence >= 55 ? "green" : data.fan_confidence >= 40 ? "yellow" : "red"} />
        </div>
        {(data.trade_reactions || []).map((r, i) => <small key={i} className="gmo-log">{r}</small>)}
        {(data.revenge || []).length ? <h4 className="gmo-sub">Revenge watch</h4> : null}
        {(data.revenge || []).map((r) => <small key={r.player_id} className="gmo-log">😤 {r.name} ({r.ovr}) — now with {r.team}</small>)}
      </Card>

      <Card title="Expansion planner" sub="7F + 3D + 1G, or 8 skaters + 1G. First- and second-year pros are exempt." className="gmo-span"
        right={<button type="button" className="gmo-btn" onClick={() => act({ action: "expansion", protect: prot }).then(reload)}>Save list ({count("F")}F/{count("D")}D/{count("G")}G)</button>}>
        <div className="gmo-protect">
          {roster.map((p) => {
            const on = prot.includes(p.id);
            const exempt = (ex.exempt || []).includes(p.id);
            return (
              <button type="button" key={p.id} disabled={exempt} className={`gmo-protect__p ${on ? "is-on" : ""} ${exempt ? "is-exempt" : ""}`}
                onClick={() => setProt(on ? prot.filter((x) => x !== p.id) : [...prot, p.id])}>
                <Face p={p} size="xs" /><b>{p.ovr}</b><span>{p.name}</span><small>{p.pos}{exempt ? " · exempt" : ""}</small>
              </button>
            );
          })}
        </div>
      </Card>
    </div>
  );
}

/* ───────────────────────────── Coaches ───────────────────────────── */

const SEAT_TABS = [["head", "Head coach"], ["pp", "Power play"], ["pk", "Penalty kill"], ["gk", "Goalies"]];
const heatTone = (h) => (h >= 60 ? "red" : h >= 40 ? "yellow" : "green");
const signed = (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)}%`;

function CoachRatings({ rows }) {
  return (
    <div className="gmo-cr">
      {rows.map((r) => (
        <div key={r.key}>
          <span>{r.label}</span>
          <div className="gmo-cr__bar">
            {r.value == null
              ? <i className="is-range" style={{ left: `${r.low - 40}%`, width: `${Math.max(6, r.high - r.low)}%`, transform: "scaleX(1.66)", transformOrigin: "0 0" }} />
              : <i style={{ width: `${Math.max(4, (r.value - 40) / 0.6)}%` }} />}
          </div>
          <b>{r.value == null ? `${r.low}–${r.high}` : r.value}</b>
        </div>
      ))}
    </div>
  );
}

/** Pay and years, with his answer shown before you send it. */
function CoachOffer({ coach, seat, verb, act, onDone, onClose }) {
  const [salary, setSalary] = useState(Number(coach.ask));
  const [years, setYears] = useState(seat === "head" ? 3 : 2);
  const [mind, setMind] = useState(null);
  useEffect(() => {
    let live = true;
    const t = setTimeout(async () => {
      const r = await act({ action: "coaching", do: "ask", coach_id: coach.id, seat, salary, years }, { silent: true });
      if (live) setMind(r?.interest || null);
    }, 180);
    return () => { live = false; clearTimeout(t); };
  }, [act, coach.id, seat, salary, years]);
  const max = Math.max(1, Number(coach.ask) * 2);
  return (
    <div className="gmo-offer">
      <label>
        <span>Pay a year</span>
        <input type="range" min={0.2} max={Math.min(9, max)} step={0.05} value={salary} onChange={(e) => setSalary(Number(e.target.value))} />
        <b>{money(salary)}</b>
      </label>
      <div className="gmo-offer__yrs">
        <span>Years</span>
        {[1, 2, 3, 4, 5].map((y) => <button type="button" key={y} className={`gmo-mini ${years === y ? "is-on" : ""}`} onClick={() => setYears(y)}>{y}</button>)}
      </div>
      {mind ? (
        <div className={`gmo-offer__mind ${mind.yes ? "is-yes" : "is-no"}`}>
          <strong>{mind.yes ? "He would say yes" : "He would say no"}</strong>
          {mind.why.map((w) => <span key={w.text}>{w.text} <b className={w.delta >= 0 ? "gmo-good" : "gmo-bad"}>{w.delta > 0 ? "+" : ""}{w.delta}</b></span>)}
        </div>
      ) : null}
      <div className="gmo-offer__go">
        <button type="button" className="gmo-btn" onClick={onClose}>Cancel</button>
        <button type="button" className="gmo-btn gmo-btn--go" disabled={!mind?.yes} onClick={async () => {
          const r = await act({ action: "coaching", do: verb === "Extend" ? "extend" : "hire", coach_id: coach.id, seat, salary, years });
          if (r?.ok) onDone();
        }}>{verb} {coach.name}</button>
      </div>
    </div>
  );
}

function Coaches({ data, act, reload }) {
  const c = data.coaches;
  const [seat, setSeat] = useState("head");
  const [offer, setOffer] = useState(null); // {id, verb}
  const [sure, setSure] = useState(false);
  const [boss, ...rest] = c.staff;
  const done = () => { setOffer(null); setSure(false); reload(); };
  const market = c.market.filter((m) => (m.hire_as || m.seat) === seat);
  const bossOpen = !boss.interim;
  return (
    <div className="gmo-coaches">
      {c.requests.map((r) => (
        <div className="gmo-ask" key={r.id}>
          <p><b>The {r.team}</b> want to make <b>{r.coach}</b> their head coach. Let him go?</p>
          <button type="button" className="gmo-btn" onClick={async () => { await act({ action: "coaching", do: "deny", request_id: r.id }); reload(); }}>No, he stays</button>
          <button type="button" className="gmo-btn gmo-btn--go" onClick={async () => { await act({ action: "coaching", do: "allow", request_id: r.id }); reload(); }}>Let him talk</button>
        </div>
      ))}

      <section className="gmo-boss">
        <div className="gmo-boss__who">
          <small>{boss.interim ? "Interim head coach" : "Your head coach"}</small>
          <h2>{boss.name}</h2>
          <p>{boss.style}. {boss.style_note}</p>
          <ul>
            <li><b>{boss.record}</b><span>this season</span></li>
            <li><b>{boss.interim ? "None" : boss.years}</b><span>{boss.interim ? "contract as head coach" : `year${boss.years === 1 ? "" : "s"} left`}</span></li>
            <li><b>{money(boss.salary)}</b><span>a year</span></li>
            {boss.cups ? <li><b>{boss.cups}</b><span>Stanley Cup{boss.cups === 1 ? "" : "s"}</span></li> : null}
          </ul>
        </div>
        <div className="gmo-boss__rate">
          <CoachRatings rows={boss.ratings} />
          <div className="gmo-does">{boss.does.map((d) => <span key={d.text}>{d.text} <b className={d.value >= 0 ? "gmo-good" : "gmo-bad"}>{signed(d.value)}</b></span>)}</div>
          {boss.bump_games ? <p className="gmo-note">New-coach lift: {boss.bump_games} more games.</p> : null}
        </div>
        <div className={`gmo-seat gmo-seat--${heatTone(c.seat.heat)}`}>
          <small>Hot seat</small>
          <strong>{c.seat.heat}</strong>
          <Meter value={c.seat.heat} tone={heatTone(c.seat.heat)} label="Pressure to make a change" />
          {c.seat.early ? <span>Too early to judge him.</span> : c.seat.reasons.slice(0, 3).map((r) => <span key={r.text}>{r.text}</span>)}
        </div>
        <div className="gmo-boss__act">
          {bossOpen ? (
            <>
              <button type="button" className="gmo-btn" onClick={() => { setSure(false); setOffer(offer?.id === boss.id ? null : { id: boss.id, verb: "Extend" }); }}>Extend his deal</button>
              {sure ? (
                <button type="button" className="gmo-btn gmo-btn--fire" onClick={async () => { await act({ action: "coaching", do: "fire" }); done(); }}>
                  Yes, fire him{boss.years > 0 ? `. You still owe ${money(boss.salary * boss.years)}` : ""}
                </button>
              ) : <button type="button" className="gmo-btn" onClick={() => { setOffer(null); setSure(true); }}>Fire him</button>}
            </>
          ) : <button type="button" className="gmo-btn gmo-btn--go" onClick={() => setOffer({ id: boss.id, verb: "Hire" })}>Give him the job</button>}
        </div>
        {offer?.id === boss.id ? <CoachOffer coach={boss} seat="head" verb={offer.verb} act={act} onDone={done} onClose={() => setOffer(null)} /> : null}
      </section>

      <section className="gmo-aides">
        {rest.map((a) => (
          <article key={a.seat_key}>
            <small>{a.seat_label}</small>
            <h4>{a.name}<span className="gmo-ovr">{a.overall}</span></h4>
            <div className="gmo-does">{a.does.map((d) => <span key={d.text}>{d.text} <b className={(d.low_is_good ? -d.value : d.value) >= 0 ? "gmo-good" : "gmo-bad"}>{signed(d.value)}</b></span>)}</div>
            <p>{a.years} year{a.years === 1 ? "" : "s"} left at {money(a.salary)}</p>
            <button type="button" className="gmo-mini" onClick={() => { setSeat(a.seat_key); setOffer(null); }}>Find a replacement</button>
          </article>
        ))}
        <p className="gmo-aides__bill">Staff pay: <b>{money(c.bill)}</b> a year{c.owed ? <>, plus <b>{money(c.owed)}</b> a year to {c.owed_names.join(", ")}</> : null}. It does not count against the cap.</p>
      </section>

      <div className="gmo-coachgrid">
        <Card title="Coaching market" sub={`${c.interviews_left} interview${c.interviews_left === 1 ? "" : "s"} left this season. An interview shows exact ratings.`}
          right={SEAT_TABS.map(([k, l]) => <button type="button" key={k} className={`gmo-mini ${seat === k ? "is-on" : ""}`} onClick={() => { setSeat(k); setOffer(null); }}>{l}</button>)}>
          {seat === "head" && bossOpen ? <p className="gmo-note">To hire one of them, fire {boss.name} first.</p> : null}
          <div className="gmo-market">
            {market.map((m) => (
              <article key={m.id} className={offer?.id === m.id ? "is-open" : ""}>
                <div className="gmo-market__who">
                  <b>{m.name}</b>
                  <small>{m.age} · {m.from_team ? m.job : m.origin || "Free"}{m.wins ? ` · ${m.career}` : ""}{m.cups ? ` · ${m.cups} Cup${m.cups === 1 ? "" : "s"}` : ""}</small>
                  <em className="gmo-tag" title={m.style_note}>{m.style}</em>
                  {m.former_player ? <em className="gmo-tag gmo-tag--good">Played in this league</em> : null}
                </div>
                <CoachRatings rows={m.ratings} />
                <div className="gmo-market__act">
                  <span>Wants <b>{money(m.ask)}</b></span>
                  <button type="button" className="gmo-mini" disabled={m.known || c.interviews_left <= 0} onClick={async () => { await act({ action: "coaching", do: "interview", coach_id: m.id }); reload(); }}>{m.known ? "Interviewed" : "Interview"}</button>
                  <button type="button" className="gmo-mini is-on" disabled={seat === "head" && bossOpen} onClick={() => setOffer(offer?.id === m.id ? null : { id: m.id, verb: "Hire" })}>Make offer</button>
                </div>
                {offer?.id === m.id ? <CoachOffer coach={m} seat={seat} verb="Hire" act={act} onDone={done} onClose={() => setOffer(null)} /> : null}
              </article>
            ))}
          </div>
        </Card>
        <div className="gmo-coachside">
          <Card title="Who is in trouble" sub="Pressure on every head coach, 0 to 100">
            <div className="gmo-scroll gmo-scroll--tall">
              {c.league.map((r) => (
                <div className={`gmo-hot ${r.is_you ? "is-you" : ""}`} key={r.team_id}>
                  <b>{r.abbr}</b>
                  <span>{r.coach}{r.interim ? " (interim)" : ""}<small>{r.record}</small></span>
                  <Meter value={r.heat} tone={heatTone(r.heat)} label={r.why} />
                  <strong>{r.heat}</strong>
                </div>
              ))}
            </div>
          </Card>
          <Card title="Coaching news">
            {c.log.length ? c.log.slice(0, 8).map((l, i) => <div className="gmo-cn" key={`${l.iso}${i}`}><b>{l.title}</b><small>{l.iso}</small><p>{l.text}</p></div>) : <Empty>No changes behind any bench yet.</Empty>}
          </Card>
        </div>
      </div>
    </div>
  );
}

/* ───────────────────────────── Practice & travel ───────────────────────────── */

const legs = (e) => (e >= 80 ? ["Fresh", "green"] : e >= 65 ? ["Normal", "blue"] : e >= 50 ? ["Tired", "yellow"] : ["Worn out", "red"]);
const dayNo = (iso) => Number(String(iso || "").slice(8, 10)) || "";
const monthOf = (iso) => ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][Number(String(iso || "").slice(5, 7))] || "";

function Practice({ data, act, reload }) {
  const p = data.practice;
  const [open, setOpen] = useState(null);
  const [word, tone] = legs(p.energy);
  const labels = Object.fromEntries(p.kinds.map((k) => [k.key, k.label]));
  const send = async (body, silent) => { await act({ action: "practice", ...body }, { silent }); reload(); };
  const you = p.travel.find((r) => r.is_you) || {};
  const picked = p.strip.find((d) => d.day === open && !d.game && !d.closed) || p.strip.find((d) => !d.game && !d.closed);
  return (
    <div className="gmo-prac">
      <section className="gmo-prac__top">
        <div className={`gmo-seat gmo-seat--${tone}`}>
          <small>Your club&apos;s legs</small>
          <strong>{p.energy}</strong>
          <Meter value={p.energy} tone={tone} label="Energy, 0 to 100" />
          <span><b>{word}.</b> {p.energy_rank === 1 ? "Freshest club in the league." : `${p.energy_rank} of ${p.clubs} in the league.`}{p.drag < -0.05 ? ` Costs ${Math.abs(p.drag).toFixed(1)}% club strength tonight.` : ""}</span>
        </div>
        {p.sharp.map((s) => (
          <div className="gmo-sharp" key={s.key}>
            <small>{s.label}</small>
            <strong>{s.value}</strong>
            <Meter value={s.value} tone={s.value >= 55 ? "green" : s.value >= 45 ? "blue" : "yellow"} label={`${s.label} sharpness`} />
            <span>{s.text} <b className={(s.low_is_good ? -s.effect : s.effect) >= 0 ? "gmo-good" : "gmo-bad"}>{signed(s.effect)}</b></span>
            <span>Ranked {s.rank} of {p.clubs}</span>
          </div>
        ))}
      </section>

      {p.live ? (
        <Card title="The next ten days" sub={p.planned ? `You set ${p.planned} day${p.planned === 1 ? "" : "s"}. Your coach plans the rest.` : "Your coach plans every off day. Pick a day to change it."}
          right={p.planned ? <button type="button" className="gmo-mini" onClick={() => send({ do: "clear" })}>Give it back to the coach</button> : null}>
          <div className="gmo-days">
            {p.strip.map((d) => {
              const [, t] = legs(d.energy);
              const inner = (
                <>
                  <small>{d.weekday}</small>
                  <b>{dayNo(d.iso)}<i>{monthOf(d.iso)}</i></b>
                  {d.closed ? <strong>League break</strong> : d.game ? <strong>{d.home ? "vs" : "at"} {d.opp}</strong> : <strong>{labels[d.kind]}</strong>}
                  <span>{d.closed ? "" : d.game ? (d.b2b ? "Second night in a row" : d.km ? `${d.km.toLocaleString()} km flight` : "No flight") : d.mine ? "Your pick" : "Coach's pick"}</span>
                  <Meter value={d.energy} tone={t} label={`Energy that morning: ${d.energy}`} />
                </>
              );
              return d.game || d.closed
                ? <div key={d.day} className={`gmo-day ${d.game ? "is-game" : ""} ${d.b2b ? "is-b2b" : ""}`}>{inner}</div>
                : <button type="button" key={d.day} className={`gmo-day is-off ${d.mine ? "is-mine" : ""} ${picked?.day === d.day ? "is-open" : ""}`} onClick={() => setOpen(d.day)}>{inner}</button>;
            })}
          </div>
          {picked ? (
            <div className="gmo-pick">
              <h4>{picked.weekday}, {monthOf(picked.iso)} {dayNo(picked.iso)}</h4>
              <div>
                {p.kinds.map((k) => (
                  <button type="button" key={k.key} className={picked.kind === k.key ? "is-on" : ""} onClick={() => { setOpen(picked.day); send({ do: "plan", day: picked.day, kind: picked.mine && picked.kind === k.key ? "coach" : k.key }, true); }}>
                    <b>{k.label}{picked.coach === k.key ? <i>Coach</i> : null}</b>
                    <span>{k.note}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </Card>
      ) : <Card title="No practice today"><Empty>The plan opens when the regular season starts.</Empty></Card>}

      <div className="gmo-prac__two">
        <Card title="Most tired players" sub="A tired player finishes worse and gets hurt more often">
          {p.people.length ? p.people.map((r) => {
            const [w, t] = legs(r.energy);
            return (
              <div className="gmo-tired" key={r.id}>
                <span><b>{r.name}</b><small>{r.pos}, {r.age}, {r.ovr} overall</small></span>
                <Meter value={r.energy} tone={t} label="Energy" />
                <em>{r.energy} {w}</em>
                {p.live ? <button type="button" className={`gmo-mini ${r.resting ? "is-on" : ""}`} disabled={!r.spare && !r.resting} title={r.spare ? "" : "You have no healthy extra at his position"} onClick={() => send({ do: "rest_player", player_id: r.id })}>{r.resting ? "Sitting out" : r.spare ? "Rest next game" : "No spare"}</button> : null}
              </div>
            );
          }) : <Empty>Nobody on the roster yet.</Empty>}
        </Card>
        <Card title="Flights this season" sub={`You fly ${Number(you.season_km || 0).toLocaleString()} km this season and play ${you.b2b || 0} back-to-backs`}>
          <div className="gmo-scroll">
            {p.travel.map((r, i) => (
              <div className={`gmo-km ${r.is_you ? "is-you" : ""}`} key={r.abbr}>
                <small>{i + 1}</small><b>{r.abbr}</b>
                <Meter value={r.season_km} max={p.travel[0].season_km || 1} tone="blue" label="Flights this season" />
                <span>{r.season_km.toLocaleString()} km</span><em>{r.b2b} b2b</em>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}

/* ───────────────────────────── Screen ───────────────────────────── */

export default function GmOfficeScreen() {
  const { setScreen } = useGameUI();
  const [tab, setTab] = useState(() => {
    try { // an alert can open one tab directly
      const t = sessionStorage.getItem("gmo-tab");
      sessionStorage.removeItem("gmo-tab");
      return TABS.some((x) => x.key === t) ? t : "today";
    } catch { return "today"; }
  });
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState(null);
  const [partners, setPartners] = useState([]);
  const [clauseTeam, setClauseTeam] = useState("");
  const [intelTeam, setIntelTeam] = useState("");
  const [machineTeam, setMachineTeam] = useState("");
  const [playerId, setPlayerId] = useState("");

  const teamParam = tab === "deals" ? partners.join(",") : tab === "contracts" ? clauseTeam : tab === "intel" ? intelTeam : tab === "machine" ? machineTeam : "";

  const load = useCallback(async () => {
    setBusy(true);
    try {
      const d = await getGmOffice(tab, teamParam, tab === "contracts" || tab === "intel" ? playerId : "");
      setData(d);
    } catch (e) {
      setToast({ tone: "bad", text: errText(e) });
    } finally {
      setBusy(false);
    }
  }, [tab, teamParam, playerId]);

  useEffect(() => { load(); }, [load]);

  const act = useCallback(async (body, { silent = false } = {}) => {
    try {
      const r = await gmOfficeAction(body);
      if (!silent || r?.message) setToast({ tone: r?.ok === false ? "bad" : "good", text: r?.message || r?.result?.headline || "Done." });
      return r;
    } catch (e) {
      setToast({ tone: "bad", text: errText(e) });
      return null;
    }
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const t = setTimeout(() => setToast(null), 5200);
    return () => clearTimeout(t);
  }, [toast]);

  const teamsById = useMemo(() => {
    const m = {};
    (data?.teams || []).forEach((t) => { m[t.id] = t; });
    return m;
  }, [data]);
  const uid = data?.user_team_id || "";
  const group = GROUPS.find((g) => g.tabs.some((x) => x.key === tab)) || GROUPS[0];
  const [last, setLast] = useState({}); // each section opens where you left it
  useEffect(() => { setLast((m) => ({ ...m, [group.key]: tab })); }, [group.key, tab]);
  const props = { data: data || {}, act, reload: load, teamsById, uid };

  return (
    <div className="gmo-root">
      <header className="gmo-top">
        <button type="button" className="gmo-back" onClick={() => setScreen(SCREENS.TRADE)}>◀ Trade Desk</button>
        <div className="gmo-title">
          <h1>GM Office</h1>
          <span>{data?.iso || ""} · {data?.deadline?.freeze_active ? "Deadline passed" : data?.deadline?.days_to_deadline == null || data.deadline.days_to_deadline < 0 ? "Offseason" : `${data.deadline.days_to_deadline} days to deadline`}{data?.freeze ? " · HOLIDAY FREEZE" : ""}</span>
        </div>
        <nav className="gmo-groups" aria-label="Sections">
          {GROUPS.map((g) => (
            <button type="button" key={g.key} aria-pressed={g === group} className={g === group ? "is-on" : ""} onClick={() => { if (g !== group) { setTab(last[g.key] || g.tabs.find((t) => t.key !== "race" || data?.race_live).key); setPlayerId(""); } }}>
              {g.label}{g.key === "deals" && data?.race_live ? <em>New</em> : null}
            </button>
          ))}
        </nav>
        {group.tabs.length > 1 ? <nav className="gmo-tabs" aria-label={group.label} ref={(n) => { const b = n?.querySelector(".is-on"); if (n && b && n.scrollWidth > n.clientWidth) n.scrollLeft = b.offsetLeft - n.offsetLeft - (n.clientWidth - b.offsetWidth) / 2; }}>
          {group.tabs.filter((t) => t.key !== "race" || data?.race_live).map((t) => (
            <button type="button" key={t.key} data-tab={t.key} aria-pressed={tab === t.key} className={tab === t.key ? "is-on" : ""} onClick={() => { setTab(t.key); setPlayerId(""); }}>{t.label}</button>
          ))}
        </nav> : null}
        <button type="button" className="gmo-back gmo-back--hub" onClick={() => setScreen(SCREENS.HUB)}>Hub</button>
      </header>
      {toast ? <div className={`gmo-toast gmo-toast--${toast.tone}`}>{toast.text}</div> : null}
      {data?.last_trade_report?.reactions?.length && tab === "deals" ? (
        <div className="gmo-ticker">{data.last_trade_report.reactions.map((r, i) => <span key={i}>{r}</span>)}</div>
      ) : null}
      {!data ? (
        <div className="gmo-loading">{busy ? "Opening the office…" : "The office is closed."}</div>
      ) : (
        <main className={`gmo-main ${busy ? "is-busy" : ""}`}>
          {tab === "deals" ? <DealDesk {...props} partners={partners} setPartners={setPartners} /> : null}
          {tab === "negotiation" ? <Negotiation {...props} /> : null}
          {tab === "contracts" ? <Contracts {...props} clauseTeam={clauseTeam} setClauseTeam={setClauseTeam} setPlayerId={setPlayerId} /> : null}
          {tab === "intel" ? <Intel {...props} intelTeam={intelTeam} setIntelTeam={setIntelTeam} setPlayerId={setPlayerId} /> : null}
          {tab === "building" && data.building ? <BuildingDesk {...props} /> : null}
          {tab === "race" && data.race ? <CollegeRace {...props} /> : null}
          {tab === "families" && data.families ? <FamiliesDesk {...props} /> : null}
          {tab === "after" && data.after ? <FormerPlayersDesk {...props} /> : null}
          {tab === "number" && data.number ? <MoneyballDesk {...props} /> : null}
          {tab === "box" && data.box ? <BoxOffice {...props} /> : null}
          {tab === "machine" && data.machine ? <SeasonMachine {...props} setTeam={setMachineTeam} /> : null}
          {tab === "medical" && data.medical ? <MedicalDesk {...props} /> : null}
          {tab === "room" && data.room ? <TheRoomDesk {...props} /> : null}
          {tab === "tradition" && data.tradition ? <TraditionsDesk {...props} /> : null}
          {tab === "panel" && data.panel ? <PanelDesk {...props} /> : null}
          {tab === "today" && data.today ? <TodayDesk data={data} go={(t) => { setTab(t); setPlayerId(""); window.scrollTo({ top: 0 }); }} /> : null}
          {tab === "cards" && data.cards ? <CardsDesk {...props} Face={Face} /> : null}
          {tab === "abroad" && data.abroad ? <AbroadDesk {...props} Face={Face} /> : null}
          {tab === "long" && data.long ? <LongDesk {...props} Face={Face} /> : null}
          {tab === "shots" && data.shots ? <ShootoutDesk {...props} Face={Face} /> : null}
          {tab === "poll" && data.poll ? <PollDesk {...props} Face={Face} open={(t) => { setTab(t); window.scrollTo({ top: 0 }); }} /> : null}
          {tab === "last" && data.last ? <LastYearDesk {...props} Face={Face} /> : null}
          {tab === "blood" && data.blood ? <BloodDesk {...props} Face={Face} /> : null}
          {tab === "exit" && data.exit ? <ExitDesk {...props} Face={Face} /> : null}
          {tab === "house" && data.house ? <HouseDesk {...props} Face={Face} /> : null}
          {tab === "sale" && data.sale ? <SaleDesk {...props} /> : null}
          {tab === "rookies" && data.rookies ? <RookiesDesk {...props} Face={Face} /> : null}
          {tab === "book" && data.book ? <BookDesk {...props} /> : null}
          {tab === "ebug" && data.ebug ? <EbugDesk {...props} Face={Face} /> : null}
          {tab === "naming" && data.naming ? <NamingDesk {...props} /> : null}
          {tab === "allstar" && data.allstar ? <AllStarDesk {...props} /> : null}
          {tab === "tapes" && data.tapes ? <TapesDesk {...props} /> : null}
          {tab === "plays" && data.book ? <PlaysDesk {...props} /> : null}
          {tab === "rumour" && data.rumour ? <RumoursDesk {...props} /> : null}
          {tab === "rival" && data.rival ? <RivalDesk {...props} /> : null}
          {tab === "school" && data.school ? <HockeySchoolsDesk {...props} /> : null}
          {tab === "dream" && data.dream ? <DreamCupDesk {...props} /> : null}
          {tab === "hindsight" && data.hindsight ? <HindsightDesk {...props} /> : null}
          {tab === "people" && data.people_desk ? <PeopleDesk {...props} /> : null}
          {tab === "agents" && data.agents_desk ? <AgentsDesk {...props} /> : null}
          {tab === "country" && data.country ? <NationalDesk {...props} /> : null}
          {tab === "job" && data.job ? <JobDesk {...props} /> : null}
          {tab === "coaches" && data.coaches ? <Coaches {...props} /> : null}
          {tab === "practice" && data.practice ? <Practice {...props} /> : null}
          {tab === "org" ? <Org {...props} /> : null}
        </main>
      )}
    </div>
  );
}
