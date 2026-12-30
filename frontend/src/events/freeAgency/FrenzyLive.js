import React from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import FaDossier from "./FaDossier";
import PlayerLife from "../../components/dossier/PlayerLife";
import { PlayerCareer, PlayerStats } from "../../components/dossier/PlayerFile";
import { Rating, Tabs, TeamLogo } from "../../components/kit";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { safeArray } from "../shared/eventHelpers";
import { faLive, faLiveMove, getFreeAgencyDesk, submitOfferSheet } from "../../services/franchiseService";
import "./Frenzy.css";

/**
 * The Free Agent Frenzy: free agency as one live fifteen-minute event.
 * Left: everyone on the market. Right: one player, with the bidding, the full file
 * and what the deal does to the club. The server owns the clock.
 */

export const money = (v) => (v == null || !Number.isFinite(Number(v)) ? "–" : `$${Number(v).toFixed(2)}M`);
export const years = (n) => `${n} year${Number(n) === 1 ? "" : "s"}`;
const clock = (s) => `${Math.floor(Math.max(0, s) / 60)}:${String(Math.floor(Math.max(0, s) % 60)).padStart(2, "0")}`;
export const POS = { C: "Centre", LW: "Left wing", RW: "Right wing", LD: "Left defence", RD: "Right defence", D: "Defence", G: "Goalie" };
const GROUP = { F: "Forwards", D: "Defence", G: "Goalies" };
const MANY = { F: "forwards", D: "defencemen", G: "goalies" };
const ONE = { F: "forward", D: "defenceman", G: "goalie" };
const MINIMUM = 0.9;
const BIDS = [
  ["jab", "Bid", "Just enough to lead"],
  ["hook", "Bid higher", "Harder to answer"],
  ["haymaker", "Big offer", "May make rivals quit"],
];
const TRICK_NOTE = { peek: "See every rival's limit", dinner: "Your bids count for 8% more", rumour: "Top rival drops out" };

const errText = (e, fallback) => {
  const d = e?.response?.data?.detail;
  return typeof d === "string" ? d : e?.message || fallback;
};

export function lastSeason(face) {
  const s = face?.season_stats;
  const gp = Number(s?.gp || face?.games_played || 0);
  if (!s || !gp) return "";
  if (s.is_goalie || face.position === "G") {
    const sv = Number(s.sv_pct ?? s.save_pct);
    return sv > 0 ? `${gp} GP, ${sv.toFixed(3).replace(/^0/, "")}` : `${gp} GP`;
  }
  return `${gp} GP, ${Number(s.goals ?? s.g ?? 0)} G, ${Number(s.assists ?? s.a ?? 0)} A`;
}

function useNow(ms, on) {
  const [, bump] = React.useState(0);
  React.useEffect(() => {
    if (!on) return undefined;
    const id = window.setInterval(() => bump((n) => n + 1), ms);
    return () => window.clearInterval(id);
  }, [ms, on]);
}

/** Seconds left right now: the server's number minus the time since it arrived. */
function useLeft(base, at, running) {
  useNow(200, running);
  return Math.max(0, Number(base || 0) - (running ? Math.min(4, (Date.now() - at) / 1000) : 0));
}

export const Face = ({ row, size = "md" }) => (
  <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...(row || {}) })} size={size} showFlag={false} />
);

export const Logo = ({ team }) => (team ? <TeamLogo team={team} className="fz-logo" /> : <span className="fz-logo is-mystery" aria-label="Mystery club">?</span>);

/** Where a free agent comes from. The board can show one group at a time. */
export const FROM = [["", "All"], ["college", "College"], ["undrafted", "Undrafted"], ["europe", "Europe"]];

export function FromBar({ rows, value, onChange }) {
  return (
    <div className="fz-terms fz-from" role="group" aria-label="Where players come from">
      {FROM.map(([k, label]) => {
        const n = k ? rows.filter((r) => r.fa_group === k).length : 0;
        return <button key={k} type="button" aria-pressed={value === k} className={value === k ? "is-on" : ""} onClick={() => onChange(k)}>{label}{k ? <small>{n}</small> : null}</button>;
      })}
    </div>
  );
}

export const KID_SETTLES = 5;
const kidSays = (p, day) => Boolean(p.entry_level?.yes || day >= KID_SETTLES);

/** College and undrafted players: one flat deal, no bidding, an answer on the spot. */
export function KidDeal({ p, day = 0, busy, note, onSign }) {
  const d = p.entry_level;
  if (!d) return null;
  const yes = kidSays(p, day);
  const from = d.group === "college" ? `Played college hockey for ${d.from}` : `Played for ${d.from}`;
  return (
    <>
      <section className="fz-think">
        <h3>The deal</h3>
        <dl>
          <div><dt>Entry-level contract</dt><dd>{money(d.aav_m)}</dd><small>{years(d.years)}. Every club pays the same, so there is no bidding</small></div>
          <div><dt>Starts with</dt><dd>Your AHL club</dd><small>You decide when to call up</small></div>
          <div className={yes ? "is-good" : "is-bad"}><dt>{d.wish}</dt><dd>{yes ? "Says yes" : "Says no today"}</dd><small>{yes ? "Rival clubs sign a few of these players every day" : `Your club doesn't offer that. Anyone still unsigned after day ${KID_SETTLES} says yes`}</small></div>
          <div><dt>Never drafted</dt><dd>Age {p.age}</dd><small>{from}</small></div>
        </dl>
      </section>
      <div className="fz-controls">
        {note ? <p className="fz-note" role="status">{note}</p> : null}
        <button type="button" className="dk-btn is-go is-big" disabled={busy || !yes} onClick={() => onSign(p)}>{yes ? `Sign for ${money(d.aav_m)} a year` : "Says no today"}</button>
      </div>
    </>
  );
}

const groupOf = (pos) => (pos === "G" ? "G" : ["D", "LD", "RD"].includes(pos) ? "D" : "F");
const keen = (r) => (r.interest_to_user == null ? "" : r.interest_to_user >= 65 ? "Keen on you" : r.interest_to_user >= 45 ? "Open to you" : "Not keen on you");

/** One player on the board: waiting, up for bids, or just signed. */
const BoardRow = React.memo(function BoardRow({ row, ask, want, no, lot, sign, at, running, teams, me, on, soon, onPick }) {
  const bidding = lot?.status === "open";
  const left = useLeft(lot?.left, at, running && bidding);
  const done = sign || (lot && !bidding ? { tid: lot.winner, aav: lot.lead_bid?.aav, years: lot.lead_bid?.years } : null);
  const lead = bidding && lot.lead === me;
  const behind = bidding && lot.mine && !lead;
  const clubs = Number(row.competing_clubs || 0);
  const cls = ["fz-row", on && "is-on", bidding && "is-live", lead && "is-lead", behind && "is-behind", done && (done.tid === me ? "is-mine" : "is-gone")].filter(Boolean).join(" ");
  let state;
  if (done) state = done.tid ? <><Logo team={teams[done.tid]} /><span>{done.tid === me ? "You signed" : "Signed"}</span></> : <span>No deal, back soon</span>;
  else if (bidding) state = lot.lead ? <><Logo team={lot.lead === "?" ? null : teams[lot.lead]} /><span>{lead ? "You lead" : behind ? "Outbid" : "Leads"}</span></> : <span>No bids yet</span>;
  else if (row.entry_level) state = <span>{row.entry_level.yes ? "Would sign today" : row.entry_level.wish}</span>;
  else state = <span>{no ? "Won't join you" : soon != null ? `Opens in ${clock(soon)}` : clubs ? `${clubs} ${clubs === 1 ? "club" : "clubs"} waiting` : "Nobody waiting"}</span>;
  return (
    <button type="button" className={cls} aria-pressed={on} onClick={() => onPick(row.pid)}>
      <span className="fz-face"><Face row={row} size="sm" /></span>
      <span className="fz-who"><strong>{row.name}</strong><small>{[row.position, `age ${row.age}`, row.school || (row.fa_group === "europe" && row.overseas_league) || "", bidding || row.school ? "" : keen(row)].filter(Boolean).join(", ")}</small></span>
      <Rating ovr={row.overall} pot={row.potential} />
      <span className="fz-state">{state}</span>
      <span className="fz-ask">
        <b>{money(done?.aav || lot?.lead_bid?.aav || row.entry_level?.aav_m || ask)}</b>
        <small>{row.entry_level && !done ? "entry-level" : done?.years ? years(done.years) : lot?.lead_bid ? years(lot.lead_bid.years) : want ? `asks ${years(want)}` : ""}</small>
      </span>
      <span className={`fz-secs ${left <= 12 ? "is-hot" : ""}`}>{bidding ? clock(Math.ceil(left)) : ""}</span>
    </button>
  );
});

const PAGE = 40;

/** The whole class. Players up for bids sit on top; signings happen in place. */
function Market({ rows, asks, lots, signs, now, at, running, teams, me, pick, next, onPick, sheets }) {
  const [pos, setPos] = React.useState("");
  const [show, setShow] = React.useState("open");
  const [sort, setSort] = React.useState("overall");
  const [q, setQ] = React.useState("");
  const [from, setFrom] = React.useState("");
  const [count, setCount] = React.useState(PAGE);
  React.useEffect(() => setCount(PAGE), [pos, show, sort, q, from]);
  const signed = React.useMemo(() => new Map(signs.map((s) => [s.pid, s])), [signs]);
  const byPid = React.useMemo(() => new Map(rows.map((r) => [r.pid, r])), [rows]);
  const fits = (r) => (!from || r.fa_group === from) && (!pos || groupOf(r.position) === pos) && (!q || String(r.name).toLowerCase().includes(q.trim().toLowerCase()));
  const lotRow = (l) => byPid.get(l.pid) || { ...l.face, pid: l.pid, name: l.name, position: l.pos, overall: l.ovr, age: l.age };
  const hot = show === "open" ? lots.map((l) => ({ row: lotRow(l), lot: l })).filter((x) => fits(x.row)) : [];
  const onIce = new Set(lots.map((l) => l.pid));
  let rest = [];
  // Before the market opens nobody has named a price yet; the board still shows who is out there.
  const priced = Object.keys(asks || {}).length > 0;
  if (show === "open") {
    // A signed player keeps his place for a few seconds, so you see him go.
    rest = rows.filter((r) => fits(r) && !onIce.has(r.pid) && (signed.has(r.pid) ? now - signed.get(r.pid).t < 8 : !priced || r.entry_level || asks[r.pid] != null));
    const val = (r) => (sort === "ask" ? -(asks[r.pid]?.[0] || 0) : sort === "interest" ? Number(r.interest_to_user || 0) : sort === "potential" ? Number(r.potential || 0) : Number(r.overall || 0));
    rest.sort((a, b) => val(b) - val(a) || Number(b.overall) - Number(a.overall) || String(a.name).localeCompare(String(b.name)));
  } else if (show !== "rfa") {
    rest = signs.filter((s) => show === "signed" || s.tid === me).slice().reverse().map((s) => byPid.get(s.pid)).filter((r) => r && fits(r));
  }
  const rfas = show === "rfa" ? safeArray(sheets?.targets).filter(fits) : [];
  const soon = new Map(safeArray(next).filter((n) => n.main).map((n) => [n.pid, n.in]));
  const mineN = signs.filter((s) => s.tid === me).length;
  const props = { at, running, teams, me, onPick };
  return (
    <section className={`fz-market is-${show}`} aria-label="Free agents">
      <div className="fz-tools">
        <Tabs label="Which players" value={show} onChange={setShow} items={[["open", "Open market"], ["rfa", `Restricted ${safeArray(sheets?.targets).length || ""}`.trim()], ["signed", `Signed ${signs.length || ""}`.trim()], ["mine", `Yours ${mineN || ""}`.trim()]]} />
        {show === "open" ? <FromBar rows={rows.filter((r) => !signed.has(r.pid))} value={from} onChange={setFrom} /> : null}
        <div className="fz-filters">
          <select aria-label="Position" value={pos} onChange={(e) => setPos(e.target.value)}>
            <option value="">All positions</option><option value="F">Forwards</option><option value="D">Defence</option><option value="G">Goalies</option>
          </select>
          <select aria-label="Sort players" value={sort} onChange={(e) => setSort(e.target.value)} disabled={show !== "open"}>
            <option value="overall">Best first</option><option value="potential">Most potential</option><option value="interest">Keen on you</option><option value="ask">Cheapest</option>
          </select>
          <input type="search" aria-label="Search free agents" placeholder="Find a player" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>
      <div className="fz-list" onScroll={(e) => { const el = e.currentTarget; if (el.scrollTop + el.clientHeight > el.scrollHeight - 300) setCount((n) => (n < rest.length ? n + PAGE : n)); }}>
        {hot.length ? <p className="fz-divide is-live">Up for bids now</p> : null}
        {hot.map((x) => <BoardRow key={x.row.pid} row={x.row} lot={x.lot} ask={x.lot.ask} no={x.lot.status === "open" && x.lot.prices["1"]?.jab == null} on={pick === x.row.pid} {...props} />)}
        {show === "open" && rest.length ? <p className="fz-divide">{!priced ? `${rest.length} players. Open the market to bid` : `${hot.length ? "Everyone else" : `${rest.length} players`}: pick anyone to start the bidding`}</p> : null}
        {show === "rfa" ? <p className="fz-divide">Another club owns their rights. Sign one and you pay that club in draft picks</p> : null}
        {rest.slice(0, count).map((r) => <BoardRow key={r.pid} row={r} ask={asks[r.pid]?.[0]} want={asks[r.pid]?.[1]} no={asks[r.pid]?.[2] === 0} sign={signed.get(r.pid)} soon={soon.get(r.pid)} on={pick === r.pid} {...props} />)}
        {rfas.map((t) => <RestrictedRow key={t.player_id} t={t} tiers={sheets?.tiers} on={pick === t.player_id} onPick={onPick} />)}
        {rest.length > count ? <button type="button" className="dk-btn fz-more" onClick={() => setCount((n) => n + PAGE)}>Show more</button> : null}
        {!hot.length && !rest.length && !rfas.length ? <p className="dk-none fz-pad">{!rows.length ? "Loading players" : show === "mine" ? "You haven't signed anyone yet." : show === "rfa" ? "No restricted players are open to offers." : show === "signed" ? "Nobody has signed yet." : q || pos ? "Nobody matches. Clear a filter to see more." : from ? "Nobody from this group is left." : "Nobody is left on the open market."}</p> : null}
      </div>
    </section>
  );
}

/** What an offer sheet costs in draft picks if his club lets him go. */
function pickCost(tiers, aav) {
  const hit = safeArray(tiers).filter((t) => aav >= Number(t.aav_floor_m || 0)).sort((a, b) => Number(b.aav_floor_m) - Number(a.aav_floor_m))[0];
  return !hit || hit.tier === "none" ? "No picks" : hit.label;
}
const sheetPrice = (t) => Math.max(Number(t.want_aav_m || 0), Number(t.market_value_m || 0));

function RestrictedRow({ t, tiers, on, onPick }) {
  return (
    <button type="button" className={`fz-row is-rfa ${on ? "is-on" : ""}`} aria-pressed={on} onClick={() => onPick(t.player_id)}>
      <span className="fz-face"><Face row={t} size="sm" /></span>
      <span className="fz-who"><strong>{t.name}</strong><small>{t.position}, age {t.age}</small></span>
      <Rating ovr={t.overall} pot={t.potential} />
      <span className="fz-state"><Logo team={{ abbr: t.rights_team_abbrev, name: t.rights_team_name }} /><span>{t.offer_sheet_pending ? "Offer sent" : <b className="fz-rfa">RFA</b>}</span></span>
      <span className="fz-ask"><b>{money(sheetPrice(t))}</b><small>{pickCost(tiers, sheetPrice(t))}</small></span>
      <span />
    </button>
  );
}

const KEEN = { 3: ["Plenty left", "high"], 2: ["Slowing down", "mid"], 1: ["Nearly done", "low"] };

/** Every offer, best first, each with its club's logo. A row lights up when that club bids. */
function OfferBoard({ lot, teams, me }) {
  const over = lot.status !== "open";
  const latest = lot.log[lot.log.length - 1];
  const clubs = lot.fighters.filter((f) => f.tid !== me);
  const thinking = clubs.filter((f) => !f.out && !f.aav);
  const quit = clubs.filter((f) => f.out && f.tid !== lot.winner);
  const rows = clubs.filter((f) => !thinking.includes(f) && !quit.includes(f));
  if (lot.mine) rows.push({ tid: me, ...lot.mine });
  const place = (f) => (f.tid === (over ? lot.winner : lot.lead) ? 0 : 1);
  rows.sort((a, b) => place(a) - place(b) || (b.value || 0) - (a.value || 0));
  const best = Math.max(0.01, ...rows.map((f) => f.value || 0));
  const line = (label, list) => (list.length ? (
    <p className="fz-aside"><span>{label}</span>{list.map((f, i) => <Logo key={`${f.tid}${i}`} team={f.tid === "?" ? null : teams[f.tid]} />)}</p>
  ) : null);
  return (
    <section className="fz-offers">
      <h3>Offers</h3>
      {rows.length ? (
        <ol aria-label={`Offers for ${lot.name}`}>
          {rows.map((f, i) => {
            const mine = f.tid === me;
            const top = place(f) === 0;
            const chip = over ? (top ? ["Signed", "lead"] : null) : top ? ["Leads", "lead"] : mine ? ["Outbid", "low"] : KEEN[f.hearts] || KEEN[1];
            const flash = !over && latest && latest.tid === f.tid && ["enter", "jab", "haymaker"].includes(latest.kind);
            return (
              <li key={`${f.tid}${f.tid === "?" ? i : ""}${flash ? latest.id : ""}`} className={[mine && "is-me", top && "is-top", flash && "is-new"].filter(Boolean).join(" ")}>
                <Logo team={f.tid === "?" ? null : teams[f.tid]} />
                <span className="fz-offers__who"><strong>{mine ? "You" : f.tid === "?" ? "Mystery club" : teams[f.tid]?.name}</strong>{f.limit ? <small>Stops at {money(f.limit)}</small> : null}</span>
                <span className="fz-offers__pay"><b>{money(f.aav)}</b><small>{years(f.years)}</small></span>
                {chip ? <em className={`is-${chip[1]}`}>{chip[0]}</em> : <em className="is-none" />}
                <i className="fz-offers__bar" aria-hidden="true"><s style={{ width: `${Math.max(6, Math.round(((f.value || 0) / best) * 100))}%` }} /></i>
              </li>
            );
          })}
        </ol>
      ) : <p className="dk-none">{over ? "No offer was close enough." : "No offers yet. The first bid sets the price."}</p>}
      {over ? null : line("Thinking it over", thinking)}
      {line("Dropped out", quit)}
    </section>
  );
}

/** The things worth knowing before you spend: fit, fair price, cap room, how the deal ages. */
function Thinking({ row, fit, price, term, me, ask, like, clauses }) {
  if (!fit) return null;
  const after = me.room - (price || 0);
  const need = Math.max(0, fit.want - fit.have);
  const others = Math.max(0, safeArray(me.needs).reduce((a, n) => a + Math.max(0, n.want - n.have), 0) - (need ? 1 : 0));
  const gap = fit.fair ? (price || ask) / fit.fair - 1 : 0;
  const end = Number(row.age) + Number(term);
  const promise = clauses?.[1] ? "Wants a no-move promise" : clauses?.[0] ? "Wants a no-trade promise" : "No trade promises needed";
  const items = [
    ["Role for you", fit.role, fit.role === "Extra player" ? "bad" : /First|Top|Starter/.test(fit.role) ? "good" : "", need ? `You are ${need} ${need > 1 ? MANY[fit.group] : ONE[fit.group]} short` : fit.bumps ? `Pushes out ${fit.bumps.name} (${fit.bumps.ovr})` : `You have ${fit.have} already`],
    ["Fair price", money(fit.fair), gap > 0.12 ? "bad" : gap < -0.05 ? "good" : "", gap > 0.02 ? `This bid is ${Math.round(gap * 100)}% over it` : gap < -0.02 ? `This bid is ${Math.round(-gap * 100)}% under it` : "This bid is right on it"],
    ["Cap room after", money(Math.max(0, after)), after < others * MINIMUM ? "bad" : after > others * MINIMUM * 3 ? "good" : "", others ? `For ${others} more roster ${others === 1 ? "spot" : "spots"}` : "Roster is full after this"],
    ["Age when it ends", end, end >= 36 ? "bad" : end <= 30 ? "good" : "", end >= 36 ? "Expect a decline before then" : end <= 30 ? "All prime years" : "Some decline by the end"],
    ["Likes your club", like > 0 ? `+${like}%` : like < 0 ? `${like}%` : "Neutral", like > 0 ? "good" : like < 0 ? "bad" : "", like > 0 ? `Your money counts for more. ${promise}` : like < 0 ? `Your money counts for less. ${promise}` : promise],
  ];
  return (
    <section className="fz-think">
      <h3>Before you bid</h3>
      <dl>{items.map(([k, v, tone, why]) => <div key={k} className={tone ? `is-${tone}` : ""}><dt>{k}</dt><dd>{v}</dd><small>{why}</small></div>)}</dl>
    </section>
  );
}

const FILE_TABS = [["bids", "Bidding"], ["stats", "Stats and analytics"], ["career", "Career"], ["life", "Life"]];

/** The right side: one player. Bidding, full stats and career are tabs of the same file. */
function PlayerPanel({ row, lot, quote, at, running, teams, me, meData, ask, want, no, tab, setTab, term, sheet, onFile, children }) {
  const live = lot?.status === "open";
  const left = useLeft(lot?.left, at, running && live);
  const over = lot && !live;
  const youLead = lot?.lead === me;
  let mood = "";
  let tone = "";
  if (over) {
    mood = lot.winner === me ? "You signed this player" : lot.winner ? `Signed with ${teams[lot.winner]?.name || "a rival"}` : "Turned everybody down";
    tone = lot.winner === me ? "win" : "over";
  } else if (live) {
    const richer = youLead && lot.fighters.some((f) => f.tid !== me && !f.out && f.aav > lot.mine.aav);
    const cheaper = !youLead && lot.mine && lot.lead_bid && lot.lead_bid.aav <= lot.mine.aav;
    mood = lot.going ? (youLead ? "Almost yours" : "Last chance to bid")
      : youLead ? (richer ? "You lead: likes your club more than the extra money" : "You lead")
        : lot.mine ? (cheaper ? "You're behind: prefers the other club at this money" : "You've been outbid")
          : lot.lead ? "You haven't made an offer" : "Nobody has made an offer yet";
    tone = youLead ? "win" : lot.mine ? "lose" : "";
  } else if (row.entry_level) mood = row.school ? `Never drafted, from ${row.school}` : "Never drafted";
  else if (sheet) mood = `Restricted: ${sheet.rights_team_name} can match any offer`;
  else mood = no ? "Won't play in your city" : "Not up for bids yet. Your bid starts it";
  const src = lot || quote || {};
  const price = src.prices?.[term]?.[youLead ? "hook" : "jab"] ?? null;
  const extra = live ? (lot.twist === "hothead" ? "Wants a quick answer" : lot.brawl ? "Bidding war" : lot.main ? "Big name" : "") : "";
  return (
    <section className="fz-panel" aria-label={row.name}>
      <header className="fz-hero">
        <span className="fz-hero__face"><Face row={row} size="lg" /></span>
        <div className="fz-hero__who">
          <h2><button type="button" className="fz-name" title="Open the full file" onClick={onFile}>{row.name}</button>{sheet ? <b className="fz-rfa is-big">RFA</b> : null}</h2>
          <p>{POS[row.position] || row.position}, age {row.age}{row.previous_team_abbrev ? `, was ${row.previous_team_abbrev}` : ""}</p>
          <p>{row.entry_level ? "Entry-level" : "Asks"} <b>{money(row.entry_level?.aav_m ?? lot?.ask ?? quote?.ask ?? ask)}</b>{want || lot?.want_years ? ` for ${years(lot?.want_years || want)}` : ""}{lastSeason(row) ? <span>{lastSeason(row)}</span> : null}</p>
        </div>
        <Rating ovr={row.overall} pot={row.potential} />
        {lot ? <p className={`fz-hero__clock ${left <= 12 && !over ? "is-hot" : ""}`}><b>{over ? "Done" : Math.ceil(left)}</b>{over ? null : <span>{running ? "seconds" : "paused"}</span>}</p> : null}
      </header>
      <p className={`fz-mood ${tone ? `is-${tone}` : ""}`} aria-live="polite">{mood}{extra ? <em>{extra}</em> : null}</p>
      <Tabs label="Player file" value={tab} onChange={setTab} items={sheet ? [["bids", "Offer sheet"], ...FILE_TABS.slice(1)] : row.entry_level ? [["bids", "The deal"], ...FILE_TABS.slice(1)] : FILE_TABS} />
      <div className="fz-body">
        {tab === "stats" ? <PlayerStats playerId={row.pid} empty="No NHL games in this franchise yet." />
          : tab === "career" ? <PlayerCareer playerId={row.pid} player={row} /> : tab === "life" ? <PlayerLife playerId={row.pid} />
            : sheet || row.entry_level ? null : (
              <div className="fz-cols">
                {lot ? <OfferBoard lot={lot} teams={teams} me={me} /> : (
                  <section className="fz-offers"><h3>Offers</h3><p className="dk-none">{Number(row.competing_clubs || 0) ? `${Number(row.competing_clubs) === 1 ? "1 club is" : `${row.competing_clubs} clubs are`} waiting. Nobody has bid yet.` : "Nobody has bid yet."}</p></section>
                )}
                {over ? null : <Thinking row={row} fit={src.fit} price={price} term={term} me={meData} ask={src.ask ?? ask} like={(src.likes_you || 0) + (src.boost ? 8 : 0)} clauses={src.clauses} />}
              </div>
            )}
        {tab === "bids" && (sheet || row.entry_level) ? children : null}
      </div>
      {sheet || row.entry_level ? null : children}
    </section>
  );
}

function Controls({ lot, me, meId, boxed, busy, tricks, term, setTerm, slim, onBid, onTrick, onWhistle, teams }) {
  const [dirty, setDirty] = React.useState(false);
  React.useEffect(() => setDirty(false), [lot.pid]);
  if (lot.status !== "open") return null;
  if (lot.banned) return <div className="fz-controls"><p className="fz-note is-bad">You were caught tampering, so you can't bid on this player any more.</p></div>;
  const price = lot.prices[term] || {};
  if (price.jab == null) return <div className="fz-controls"><p className="fz-note is-bad">Won't play in your city. Pick another player.</p></div>;
  const youLead = lot.lead === meId;
  const caughtText = me.caught === 0 ? "If caught: out of the bidding, suspended for 45 seconds, a fine and a cap penalty."
    : `If caught again: all of that, plus you lose a ${me.caught === 1 ? "second" : "first"}-round pick.`;
  return (
    <div className={`fz-controls ${slim ? "is-slim" : ""}`}>
      {lot.shady ? (
        <div className="fz-shady">
          <Logo team={teams[lot.shady.tid]} />
          <p><b>{teams[lot.shady.tid]?.name} {lot.shady.clue}.</b><small>{lot.shady.strong ? "Strong clue." : "Weak clue."} Right: they're out. Wrong: you're suspended for 20 seconds.</small></p>
          <button type="button" className="dk-btn is-stop" disabled={busy || boxed} onClick={onWhistle}>Report them</button>
        </div>
      ) : null}
      {slim ? null : <div className="fz-terms" role="group" aria-label="Contract length">
        <span>Years</span>
        {Object.keys(lot.prices).map((y) => (
          <button key={y} type="button" aria-pressed={y === term} className={y === term ? "is-on" : ""} onClick={() => setTerm(y)}>
            {y}{Number(y) === lot.want_years ? <small>Wants</small> : null}
          </button>
        ))}
        {lot.idle ? null : <button type="button" className="fz-rules" aria-expanded={dirty} onClick={() => setDirty((v) => !v)}>{dirty ? "Back to bidding" : "Bend the rules"}{me.heat > 0 ? <small>Suspicion {me.heat}</small> : null}</button>}
      </div>}
      {dirty && !slim ? (
        <div className="fz-bids">
          {tricks.map((t) => (
            <button key={t.kind} type="button" className="is-trick" disabled={busy || boxed || (t.kind === "peek" && lot.peek) || (t.kind === "dinner" && lot.boost)} onClick={() => { setDirty(false); onTrick(t.kind); }}>
              <span>{t.label}</span><small>{TRICK_NOTE[t.kind]}</small><b>{t.chance}% risk</b>
            </button>
          ))}
        </div>
      ) : (
        <div className="fz-bids">
          {BIDS.map(([key, label, note]) => {
            const p = price[key];
            const poor = p > me.room + 0.0001;
            const held = youLead && key === "jab";
            return (
              <button key={key} type="button" className={`is-${key}`} disabled={busy || boxed || poor || held} onClick={() => onBid(key, Number(term), p)}>
                <span>{held ? "Your offer" : slim ? `${label}, ${years(term)}` : label}</span>
                <b>{held ? money(lot.mine.aav) : money(p)}</b>
                <small>{poor ? "Not enough cap room" : held ? "You lead" : lot.idle && key === "jab" ? "Starts the bidding" : note}</small>
              </button>
            );
          })}
        </div>
      )}
      {dirty && !slim ? <p className="fz-note">{caughtText}</p> : null}
    </div>
  );
}

/** An offer sheet: pick the money and years, see the picks it costs, send it. */
function SheetForm({ t, sheets, me, live, onSent }) {
  const base = sheetPrice(t);
  const max = Number(sheets?.max_term || 7);
  const [aav, setAav] = React.useState(base);
  const [term, setTerm] = React.useState(Math.min(Number(t.want_years || 4), max));
  const [busy, setBusy] = React.useState(false);
  const [note, setNote] = React.useState("");
  React.useEffect(() => { setAav(base); setTerm(Math.min(Number(t.want_years || 4), max)); setNote(""); }, [t.player_id, base, t.want_years, max]);
  const cost = pickCost(sheets?.tiers, aav);
  const poor = aav > me.room;
  const send = async () => {
    setBusy(true);
    setNote("");
    try {
      const r = await submitOfferSheet({ player_id: t.player_id, rights_team_id: t.rights_team_id, aav_m: Number(aav.toFixed(3)), years: term });
      if (r?.ok) { setNote(`Offer sent. ${t.rights_team_name} have to match it or let the player go.`); onSent(t.player_id); } else setNote(r?.reason || "The offer was refused.");
    } catch (e) {
      setNote(errText(e, "The offer was refused."));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="fz-sheet">
      <ol>
        <li><b>You offer</b><span>Money and years, straight to the player.</span></li>
        <li><Logo team={{ abbr: t.rights_team_abbrev, name: t.rights_team_name }} /><b>{t.rights_team_name} decide</b><span>Match it, or let the player go.</span></li>
        <li><b>If they let go</b><span>The player is yours. You pay: {cost}.</span></li>
      </ol>
      <div className="fz-bids">
        {[["At the asking price", 1], ["Harder to match", 1.12], ["Very hard to match", 1.25]].map(([label, k]) => {
          const p = Math.round(base * k * 40) / 40;
          return <button key={k} type="button" className={Math.abs(aav - p) < 0.02 || (k === 1 && aav === base) ? "is-on" : ""} onClick={() => setAav(k === 1 ? base : p)}><span>{label}</span><b>{money(k === 1 ? base : p)}</b><small>{pickCost(sheets?.tiers, k === 1 ? base : p)}</small></button>;
        })}
      </div>
      <div className="fz-terms" role="group" aria-label="Contract length">
        <span>Years</span>
        {Array.from({ length: max }, (_, i) => i + 1).map((y) => <button key={y} type="button" className={y === term ? "is-on" : ""} aria-pressed={y === term} onClick={() => setTerm(y)}>{y}{y === Number(t.want_years) ? <small>Wants</small> : null}</button>)}
      </div>
      <button type="button" className="dk-btn is-go is-big" disabled={busy || !live || poor || t.offer_sheet_pending} onClick={send}>
        {t.offer_sheet_pending ? "Offer sent" : busy ? "Sending" : `Offer ${money(aav)} for ${years(term)}`}
      </button>
      <p className="fz-note" aria-live="polite">{note || (poor ? `You only have ${money(me.room)} of cap room.` : !live ? "Open the market to send an offer." : `Leaves you ${money(me.room - aav)} of cap room.`)}</p>
    </div>
  );
}

function Needs({ needs }) {
  return (
    <ul className="fz-needs" aria-label="What your roster needs">
      {safeArray(needs).map((n) => {
        const short = Math.max(0, n.want - n.have);
        return <li key={n.key} className={short ? "is-short" : ""}><b>{n.have}/{n.want}</b> {GROUP[n.key]}</li>;
      })}
    </ul>
  );
}

/** Every player you have a bid on, one tap away. */
function MyBids({ lots, me, at, running, onPick, pick }) {
  useNow(500, running);
  const mine = lots.filter((l) => l.mine && l.status === "open");
  if (!mine.length) return null;
  const gone = running ? Math.min(4, (Date.now() - at) / 1000) : 0;
  return (
    <ul className="fz-mybids" aria-label="Your live bids">
      {mine.map((l) => (
        <li key={l.pid}><button type="button" className={`${l.lead === me ? "is-lead" : "is-low"} ${pick === l.pid ? "is-on" : ""}`} onClick={() => onPick(l.pid)}>
          <b>{l.name}</b><span>{l.lead === me ? "You lead" : "Outbid"}</span><strong>{Math.max(0, Math.ceil(l.left - gone))}</strong>
        </button></li>
      ))}
    </ul>
  );
}

function Recap({ data, teams, me, onContinue, ctaLabel, onBack }) {
  const r = data.recap;
  const spent = r.mine.reduce((a, s) => a + s.aav, 0);
  return (
    <main className="fz-recap">
      <section className="fz-recap__hero">
        <h1>{r.mine.length ? `You signed ${r.mine.length} player${r.mine.length === 1 ? "" : "s"}` : "You signed nobody"}</h1>
        <p>{r.mine.length ? `${money(spent)} a year in new contracts.` : "Every club but yours left with someone new."} The league signed {r.total} in fifteen minutes.</p>
        <button type="button" className="dk-btn is-go is-big" onClick={onContinue}>{ctaLabel}</button>
      </section>
      <div className="fz-recap__cols">
        <section>
          <h2>Your new players</h2>
          <ul className="fz-names">
            {r.mine.map((s) => <li key={s.pid}><b>{s.ovr || "–"}</b><strong>{s.name}</strong><span>{money(s.aav)}, {years(s.years)}</span>{s.ask ? <em className={s.aav < s.ask + 0.01 ? "is-good" : "is-bad"}>{Math.abs(s.aav - s.ask) < 0.01 ? "Exactly the asking price" : s.aav <= s.ask ? `${money(s.ask - s.aav)} under the asking price` : `${money(s.aav - s.ask)} over the asking price`}</em> : null}</li>)}
            {!r.mine.length ? <li className="dk-soft">Players without a club stay available all season.</li> : null}
          </ul>
          {r.lost.length ? <h2>The ones that got away</h2> : null}
          <ul className="fz-names">
            {r.lost.map((s) => <li key={s.pid}><b>{s.ovr}</b><strong>{s.name}</strong><span>{teams[s.tid]?.name}: {money(s.aav)}, {years(s.years)}</span><em>You bid {money(s.mine)}, {years(s.mine_years)}{s.why ? `. ${s.why}` : ""}</em></li>)}
          </ul>
          {r.caught.length ? <h2>Caught tampering</h2> : null}
          <ul className="fz-names">{r.caught.map((c, i) => <li key={i} className="is-rap"><strong>{c.name}</strong><span>{c.punishment}</span></li>)}</ul>
        </section>
        <section>
          <h2>Talk of the league</h2>
          <ul className="fz-names">
            {r.priciest ? <li><Logo team={teams[r.priciest.tid]} /><strong>Biggest cheque</strong><span>{r.priciest.name}, {money(r.priciest.aav)}</span></li> : null}
            {r.bargain ? <li><Logo team={teams[r.bargain.tid]} /><strong>Best bargain</strong><span>{r.bargain.name}, {money(r.bargain.aav)}</span></li> : null}
            {r.brawl ? <li><Logo team={teams[r.brawl.tid]} /><strong>Biggest bidding war</strong><span>{r.brawl.name}: {r.brawl.raises} bids from {r.brawl.clubs} clubs</span></li> : null}
          </ul>
          <h2>Who spent the most</h2>
          <ul className="fz-names">
            {r.clubs.slice(0, 5).map((c) => <li key={c.tid} className={c.tid === me ? "is-me" : ""}><Logo team={teams[c.tid]} /><strong>{teams[c.tid]?.name}</strong><span>{c.n} signed, {money(c.spent)}</span></li>)}
          </ul>
        </section>
      </div>
      <nav className="fz-recap__foot"><button type="button" className="dk-btn" onClick={onBack}>Hub</button></nav>
    </main>
  );
}

export default function FrenzyLive({ onContinue, onBack, onReopenStage, onDone, ctaLabel = "Continue to New Season" }) {
  const [data, setData] = React.useState(null);
  const [at, setAt] = React.useState(Date.now());
  const [feed, setFeed] = React.useState([]);
  const [pick, setPick] = React.useState("");
  const [rows, setRows] = React.useState([]);
  const [asks, setAsks] = React.useState({});
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const [stamp, setStamp] = React.useState(null);
  const [sheets, setSheets] = React.useState(null);
  const [tab, setTab] = React.useState("bids");
  const [file, setFile] = React.useState(false); // phones show the board or one player, never both
  const [term, setTerm] = React.useState("");
  const [fast, setFast] = React.useState(false);
  const [lost, setLost] = React.useState(false);
  const rev = React.useRef(0);
  const lastFeed = React.useRef(0);
  const pickRef = React.useRef("");
  pickRef.current = pick;
  const day = React.useRef(-1);
  const liveRef = React.useRef(false);
  liveRef.current = data?.status === "live";
  const doneRef = React.useRef(onDone);
  doneRef.current = onDone;

  const take = React.useCallback((d) => {
    if (!d) return;
    // Answers can cross on the wire: an older picture never replaces a newer one.
    if (d.rev && d.rev < rev.current) return;
    if (d.rev) rev.current = d.rev;
    setData(d);
    setAt(Date.now());
    if (d.asks) {
      setAsks(d.asks);
      if (d.day != null) day.current = d.day;
    }
    const fresh = safeArray(d.feed);
    if (fresh.length) {
      const top = Math.max(...fresh.map((f) => f.id));
      const news = fresh.filter((f) => f.id > lastFeed.current);
      lastFeed.current = Math.max(lastFeed.current, top);
      setFeed((old) => {
        const seen = new Set(old.map((f) => f.id));
        return [...old, ...fresh.filter((f) => !seen.has(f.id))].sort((a, b) => a.t - b.t || a.id - b.id).slice(-40);
      });
      const loud = news.filter((f) => ["mine", "main"].includes(f.kind) || (f.kind === "phase" && f.t > 1)).pop();
      if (loud) setStamp({ id: loud.id, kind: loud.kind, text: loud.kind === "mine" ? "Signed" : loud.kind === "main" ? `Big name: ${loud.text.replace(/^.* on /, "")}` : loud.text });
    }
  }, []);

  React.useEffect(() => {
    let gone = false;
    faLive().then((d) => !gone && take(d)).catch((e) => !gone && setError(errText(e, "Couldn't reach the event.")));
    return () => { gone = true; };
  }, [take]);

  React.useEffect(() => {
    let gone = false;
    getFreeAgencyDesk().then((d) => {
      if (gone) return;
      const m = d?.free_agency_market || {};
      const seen = new Set();
      setSheets(m.offer_sheets ? { ...m.offer_sheets, targets: safeArray(m.offer_sheets.targets).map((x) => ({ ...x, pid: String(x.player_id) })) } : { targets: [] });
      setRows([...safeArray(m.free_agents), ...safeArray(m.overseas_free_agents)].flatMap((r) => {
        const pid = String(r.player_id || r.id || "");
        if (!pid || seen.has(pid)) return [];
        seen.add(pid);
        return [{ ...r, pid, overall: Math.round(Number(r.overall || 0)) }];
      }));
    }).catch((e) => !gone && setError(errText(e, "Couldn't load the free agents.")));
    return () => { gone = true; };
  }, []);

  const live = data?.status === "live";
  React.useEffect(() => {
    if (!live) return undefined;
    let gone = false;
    let timer = 0;
    // Some news is stamped a few seconds ahead, so ask from a little before the
    // newest line; lines already on the page are dropped by id.
    const loop = async () => {
      if (gone) return;
      const t0 = Date.now();
      if (!document.hidden) {
        try {
          const d = await faLiveMove("beat", { since: Math.max(0, lastFeed.current - 25), skip: fast, focus: pickRef.current, day: day.current });
          if (gone) return;
          take(d);
          setLost(false);
        } catch (e) {
          if (gone) return;
          setLost(true);
        }
      }
      timer = window.setTimeout(loop, fast ? 60 : Math.max(250, 1000 - (Date.now() - t0)));
    };
    timer = window.setTimeout(loop, fast ? 0 : 900);
    return () => { gone = true; window.clearTimeout(timer); };
  }, [live, fast, take]);

  // Clicking a player opens the whole file. The clock waits while you read it.
  const [reading, setReading] = React.useState(null);
  const held = React.useRef(false);
  const openFile = (pid) => {
    choose(pid);
    setReading(pid);
    if (live && !fast && !data?.paused) { held.current = true; move("pause", { on: true }); }
  };
  const closeFile = () => {
    setReading(null);
    if (held.current) { held.current = false; move("pause", { on: false }); }
  };

  const wasLive = React.useRef(false);
  React.useEffect(() => {
    if (live) wasLive.current = true;
    if (data?.status === "done") {
      setFast(false);
      if (wasLive.current && doneRef.current) doneRef.current();
      wasLive.current = false;
    }
  }, [live, data?.status]);

  React.useEffect(() => {
    if (!stamp) return undefined;
    const id = window.setTimeout(() => setStamp(null), stamp.note ? 4200 : 1900);
    return () => window.clearTimeout(id);
  }, [stamp]);
  React.useEffect(() => {
    if (!error) return undefined;
    const id = window.setTimeout(() => setError(""), 5000);
    return () => window.clearTimeout(id);
  }, [error]);

  const move = async (name, body) => {
    if (busy) return null;
    setBusy(true);
    setError("");
    try {
      const d = await faLiveMove(name, body);
      take(d);
      if (d?.result) setStamp({ id: `r${Date.now()}`, kind: d.result.kind === "ok" ? "good" : "caught", text: d.result.kind === "ok" ? "It worked" : "You were caught", note: d.result.text });
      return d;
    } catch (e) {
      setError(errText(e, "That didn't go through."));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const teams = data?.teams || {};
  const me = data?.user;
  const signs = React.useMemo(() => safeArray(data?.signs), [data?.signs]);
  const lots = safeArray(data?.lots);
  const open = lots.filter((l) => l.status === "open");
  const shown = lots.find((l) => l.pid === pick);
  const byRow = React.useMemo(() => new Map(rows.map((r) => [r.pid, r])), [rows]);
  const sheet = safeArray(sheets?.targets).find((x) => x.pid === pick) || null;
  // Stay on the player you picked until the deal is done. Otherwise follow your own bids,
  // then the best player up for bids, then the best on the board.
  const goneTo = signs.find((s) => s.pid === pick);
  const nextLot = [...open].sort((a, b) => Number(Boolean(b.mine)) - Number(Boolean(a.mine)) || b.ovr - a.ovr)[0] || null;
  const kid = !goneTo && byRow.get(pick)?.entry_level ? byRow.get(pick) : null;
  const waiting = kid || (!shown && pick && asks[pick] != null && !goneTo ? byRow.get(pick) : null);
  const best = React.useMemo(() => rows.reduce((a, r) => (asks[r.pid] != null && (!a || r.overall > a.overall) ? r : a), null), [rows, asks]);
  const lot = shown || null;
  const fallback = nextLot?.pid || (live && !fast ? "" : best?.pid) || "";
  React.useEffect(() => { if (!lot && !waiting && !sheet && fallback && fallback !== pick) setPick(fallback); }, [lot, waiting, sheet, fallback, pick]);
  const quote = waiting && data?.quote?.pid === pick ? { ...data.quote, status: "open", idle: true, lead: "", mine: null, shady: null } : null;
  const wantYears = String((lot || quote)?.want_years || (asks[pick] || [])[1] || 3);
  React.useEffect(() => { setTerm(wantYears); }, [pick, wantYears]);
  const choose = React.useCallback((pid) => {
    if (pid !== pickRef.current) setTab("bids");
    setPick(pid);
    pickRef.current = pid;
    setFile(true);
    // Ask for the price straight away instead of waiting for the next beat.
    if (liveRef.current) faLiveMove("beat", { since: Math.max(0, lastFeed.current - 25), focus: pid, day: day.current }).then(take).catch(() => {});
  }, [take]);

  const running = live && !fast && !data?.paused && !lost;
  const left = useLeft(data?.left, at, running);

  if (!data) return <div className="fz dk"><p className="dk-none fz-pad">{error || "Loading free agency"}</p></div>;
  if (data.status === "done") {
    return <div className="fz dk is-done"><Recap data={data} teams={teams} me={me} onContinue={onContinue} ctaLabel={ctaLabel} onBack={onBack} /></div>;
  }

  const mine = data.me;
  const lobby = data.status === "lobby";
  const start = async (skip) => {
    const d = await move("start", {});
    if (d && skip) setFast(true);
  };
  const boxed = mine.box > 0;
  const news = feed.filter((f) => f.kind !== "phase").slice(-1);
  const row = sheet || (lot ? byRow.get(lot.pid) || { ...lot.face, pid: lot.pid, name: lot.name, position: lot.pos, overall: lot.ovr, age: lot.age } : waiting);
  const status = lobby ? "Free agent frenzy" : data.paused ? "Paused" : fast ? "Speeding up" : data.phase.label;
  return (
    <div className={`fz dk ${lobby ? "is-lobby" : `is-live is-${data.phase.key}`} ${data.paused ? "is-paused" : ""} ${file ? "is-file" : ""}`}>
      <header className="fz-top">
        <div className={`fz-clock ${!lobby && left <= 60 ? "is-hot" : ""}`} role="timer" aria-label={`${clock(lobby ? data.length : left)} left`}>
          <b>{clock(lobby ? data.length : left)}</b><span>{status}</span>
        </div>
        <div className="fz-cash"><b>{money(mine.room)}</b><span>{mine.leading ? `cap room left, ${money(mine.promised)} tied up in bids` : "cap room to spend"}</span></div>
        <Needs needs={mine.needs} />
        <div className="fz-top__tools">
          {lobby ? (
            <>
              <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => start(false)}>{busy ? "Opening" : "Open the market"}</button>
              <button type="button" className="dk-btn" disabled={busy} onClick={() => start(true)}>Skip it</button>
              {onReopenStage ? <button type="button" className="dk-btn" disabled={busy} onClick={() => onReopenStage("re_sign")}>Back to re-signing</button> : null}
            </>
          ) : (
            <>
              <button type="button" className={`dk-btn ${data.paused ? "is-go" : "is-main"}`} disabled={busy || fast} onClick={() => move("pause", { on: !data.paused })}>{data.paused ? "Resume" : "Pause"}</button>
              <button type="button" className="dk-btn" onClick={() => setFast((v) => !v)}>{fast ? "Slow down" : "Speed up"}</button>
            </>
          )}
          <button type="button" className="dk-btn" onClick={onBack}>Hub</button>
        </div>
      </header>

      {lost ? <p className="fz-alert">Lost touch with the game. The clock is stopped until it answers.</p> : null}
      {error ? <p className="fz-alert" role="alert">{error}</p> : null}
      {boxed ? <p className="fz-alert">You're suspended for {Math.ceil(mine.box)} more seconds. No bids until then.</p> : null}

      <div className="fz-strip">
        <MyBids lots={lots} me={me} at={at} running={running} pick={pick} onPick={choose} />
        <p className="fz-news" aria-live="polite">
          {lobby ? "All 32 clubs bid at once. When a player's time runs out, the best offer signs. Pause whenever you need to think."
            : data.paused ? "Everything is stopped, rivals too. Take your time." : news.length ? <>{news[0].tid ? <Logo team={teams[news[0].tid]} /> : null}<span>{news[0].text}</span></> : "The first signings are coming."}
        </p>
      </div>

      {file ? <button type="button" className="fz-back" onClick={() => setFile(false)}>Back to all players</button> : null}
      <main className="fz-floor">
        <Market rows={rows} asks={asks} lots={lots} signs={signs} now={data.length - (data.left ?? data.length)} at={at} running={running} teams={teams} me={me} pick={pick} next={data.next} onPick={openFile} sheets={sheets} />
        {row ? (
          <PlayerPanel row={{ ...row, pid: row.pid || pick }} lot={sheet ? null : lot} quote={quote} at={at} running={running} teams={teams} me={me} meData={mine}
            ask={sheet ? sheetPrice(sheet) : (asks[pick] || [])[0]} want={(asks[pick] || [])[1] || sheet?.want_years} no={(asks[pick] || [])[2] === 0} tab={tab} setTab={setTab} term={term} sheet={sheet} onFile={() => openFile(pick)}>
            {kid ? <KidDeal p={kid} day={Number(data.day ?? day.current ?? 0)} busy={busy} onSign={() => move("kid", { player_id: pick })} /> : sheet ? <SheetForm t={sheet} sheets={sheets} me={mine} live={live && !boxed} onSent={(id) => setSheets((s) => ({ ...s, targets: s.targets.map((x) => (x.player_id === id ? { ...x, offer_sheet_pending: true } : x)) }))} />
              : lobby ? <div className="fz-controls"><p className="fz-note">Open the market to bid.</p></div>
                : lot && lot.status !== "open" ? (
                  <div className="fz-controls">
                    {lot.winner && lot.winner !== me && lot.why ? <p className="fz-note">Why them? {lot.why}</p> : null}
                    {nextLot ? <button type="button" className="dk-btn is-main is-big" onClick={() => choose(nextLot.pid)}>Next: {nextLot.name}</button> : null}
                  </div>
                ) : lot || quote ? (
                  <Controls lot={lot || quote} me={mine} meId={me} boxed={boxed} busy={busy} tricks={safeArray(data.tricks)} teams={teams} term={term} setTerm={setTerm} slim={tab !== "bids"}
                    onBid={(punch, y, max) => move("bid", { player_id: pick, years: y, punch, max_aav_m: max })}
                    onTrick={(kind) => move("trick", { player_id: pick, kind })}
                    onWhistle={() => move("whistle", { player_id: pick })} />
                ) : <div className="fz-controls"><p className="fz-note">Getting the price</p></div>}
          </PlayerPanel>
        ) : <section className="fz-panel"><p className="dk-none fz-pad">Pick a player from the board.</p></section>}
      </main>
      {reading ? <FaDossier player={byRow.get(reading) || sheet || row || { pid: reading }} onClose={closeFile} /> : null}
      {stamp ? <div key={stamp.id} className={`fz-stamp is-${stamp.kind}`} aria-live="assertive"><b>{stamp.text}</b>{stamp.note ? <span>{stamp.note}</span> : null}</div> : null}
    </div>
  );
}
