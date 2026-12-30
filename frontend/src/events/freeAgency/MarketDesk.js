import DeskButton from "../../components/desks/Desks";
import React from "react";
import PlayerLife from "../../components/dossier/PlayerLife";
import { PlayerCareer, PlayerStats } from "../../components/dossier/PlayerFile";
import FaDossier from "./FaDossier";
import { Rating, Tabs } from "../../components/kit";
import { safeArray } from "../shared/eventHelpers";
import { Face, FromBar, KidDeal, Logo, POS, lastSeason, money, years } from "./FrenzyLive";

/**
 * Free agency outside the July auction: the same board and player file, one day at a time.
 * FreeAgencyDesk owns the data and the offer form; this only lays it out.
 */

const idOf = (p) => String(p?.player_id || p?.id || "");
const team = (o) => (o?.team_id || o?.team_abbrev ? { team_id: o.team_id, abbreviation: o.team_abbrev, abbrev: o.team_abbrev, name: o.team_name } : null);
const rights = (p) => ({ team_id: p.rights_team_id, abbreviation: p.rights_team_abbrev, abbrev: p.rights_team_abbrev, name: p.rights_team_name });
const askOf = (p) => p?.askingAav ?? p?.asking_aav_m ?? p?.ask_aav_m ?? p?.want_aav_m;
const termOf = (p) => p?.askingTerm || p?.asking_term || p?.want_years;
const keen = (v) => (v == null ? "" : v >= 65 ? "Keen on you" : v >= 45 ? "Open to you" : "Not keen on you");
const nth = (n) => (n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`);
const MOOD = { signing: "Close to signing", weighing: "Weighing the offers", listening: "Listening to offers", waiting: "Waiting for offers" };

const GROUPS = [
  ["all", "Everyone"], ["F", "Forwards"], ["D", "Defence"], ["G", "Goalies"], ["watch", "My watchlist"], ["hot", "Several clubs bidding"],
  ["elite", "Stars"], ["top6", "Top-six forwards"], ["young", "Young players"], ["vet", "Veterans"], ["cheap", "Cheap deals"],
];
const SORTS = [["overall", "Best first"], ["potential", "Highest potential"], ["interest", "Wants you most"], ["ask", "Cheapest"], ["age", "Youngest"], ["height", "Tallest"]];
const FROM_BAR = { college: 1, undrafted: 1, europe: 1 };
const LISTS = { offersheet: 1, myrfa: 1, mine: 1, signed: 1 };

function DeskRow({ p, on, starred, skill, onPick, onStar }) {
  const lead = p.offer_leader;
  const clubs = Number(p.competing_clubs || 0);
  const rfa = p._offerSheet || p._ownRfa;
  let state;
  if (p._ownRfa) state = <span>{p.qualified ? "You hold the rights" : "Needs a qualifying offer"}</span>;
  else if (p._offerSheet) state = <><Logo team={rights(p)} /><b className="fz-rfa">RFA</b></>;
  else if (p.entry_level) state = <span>{p.entry_level.yes ? "Would sign today" : p.entry_level.wish}</span>;
  else if (p.your_offer_rank) state = <><Logo team={team(lead)} /><span>{lead?.is_user ? "Your offer leads" : `You're ${nth(p.your_offer_rank)}`}</span></>;
  else if (lead) state = <><Logo team={team(lead)} /><span>{clubs > 1 ? `Leads ${clubs} clubs` : "Only offer"}</span></>;
  else state = <span>No offers yet</span>;
  return (
    <button type="button" className={`fz-row${on ? " is-on" : ""}${lead?.is_user ? " is-lead" : p.your_offer_rank ? " is-behind" : ""}`} aria-pressed={on} onClick={() => onPick(idOf(p))}>
      <span className="fz-face"><Face row={p} size="sm" /></span>
      <span className="fz-who">
        <strong>{p.name}</strong>
        <small>{[p.position, `age ${p.age}`, p.school || (p.fa_group === "europe" && p.overseas_league) || "", rfa || p.school ? "" : keen(p.interest_to_user), skill ? skill(p) : ""].filter(Boolean).join(", ")}</small>
      </span>
      <Rating ovr={p.overall} pot={p.potential ?? p.pot} />
      <span className="fz-state">{state}</span>
      <span className="fz-ask">
        <b>{money(p._ownRfa ? p.qualifying_offer_aav_m : p.entry_level?.aav_m ?? askOf(p) ?? p.market_value_m)}</b>
        <small>{p.entry_level ? "entry-level" : p._ownRfa ? "to keep" : termOf(p) ? `asks ${years(termOf(p))}` : p._offerSheet ? "worth" : ""}</small>
      </span>
      <span className={`fz-star${starred ? " is-on" : ""}`} role="presentation" title={starred ? "On your watchlist" : "Add to your watchlist"} onClick={(e) => { e.stopPropagation(); onStar(idOf(p)); }}>★</span>
    </button>
  );
}
const Row = React.memo(DeskRow, (a, b) => a.p === b.p && a.on === b.on && a.starred === b.starred && a.skill === b.skill);

function Signing({ s, face }) {
  return (
    <li className="fz-row">
      <span className="fz-face"><Face row={face || s} size="sm" /></span>
      <span className="fz-who"><strong>{s.name}</strong><small>{[s.position, s.why?.label || s.why?.detail].filter(Boolean).join(", ")}</small></span>
      <Rating ovr={s.overall} pot={s.potential} />
      <span className="fz-state"><Logo team={team(s)} /><span>{s.team_name || s.team_abbrev}</span></span>
      <span className="fz-ask"><b>{money(s.aav_m)}</b><small>{s.years ? years(s.years) : ""}</small></span>
      <span />
    </li>
  );
}

function OffersBoard({ p }) {
  const offers = safeArray(p.competing_offers);
  return (
    <section className="fz-offers">
      <h3>Offers</h3>
      {offers.length ? (
        <ol>
          {offers.slice(0, 6).map((o, i) => (
            <li key={`${o.team_id}-${o.aav_m}`} className={`${i === 0 ? "is-top" : ""}${o.is_user ? " is-me" : ""}`}>
              <Logo team={team(o)} />
              <span className="fz-offers__who"><strong>{o.is_user ? "You" : o.team_name || o.team_abbrev}</strong></span>
              <span className="fz-offers__pay"><b>{money(o.aav_m)}</b><small>{years(o.years)}</small></span>
              <em className={i === 0 ? "is-lead" : o.is_user ? "is-low" : "is-none"}>{i === 0 ? "Leads" : "Behind"}</em>
              <i className="fz-offers__bar"><s style={{ width: `${Math.max(6, Number(o.value_pct) || 0)}%` }} /></i>
            </li>
          ))}
        </ol>
      ) : <p className="dk-none">No club has made an offer yet.</p>}
      {offers.length > 1 ? <p className="fz-note">Best offer first, counting money, years and how much the player likes the club.</p> : null}
      {p.your_offer_rank && !p.your_offer_leads && p.match_aav_m ? <p className="fz-tip">To lead, offer about <b>{money(p.match_aav_m)}</b>.</p> : null}
    </section>
  );
}

function Weigh({ p, cap }) {
  const ask = Number(askOf(p) ?? p.market_value_m) || 0;
  const factors = safeArray(p.interest_factors).slice(0, 4);
  const want = p.interest_to_user;
  const left = cap - ask;
  return (
    <section className="fz-think">
      <h3>Before you offer</h3>
      <dl>
        {want != null ? <div className={want >= 65 ? "is-good" : want < 45 ? "is-bad" : ""}><dt>Wants to join you</dt><dd>{Math.round(want)} of 100</dd></div> : null}
        <div className={left < 0 ? "is-bad" : ""}><dt>Cap room after</dt><dd>{money(left)}</dd></div>
        {p.role ? <div><dt>Role</dt><dd>{p.role}</dd></div> : null}
        {termOf(p) ? <div className={Number(p.age) + Number(termOf(p)) >= 36 ? "is-bad" : ""}><dt>Age when it ends</dt><dd>{Number(p.age) + Number(termOf(p))}</dd></div> : null}
        {factors.map((f) => <div key={f.key + f.label} className={Number(f.effect) >= 0 ? "is-good" : "is-bad"}><dt>{f.label}</dt><dd>{Number(f.effect) >= 0 ? "Helps you" : "Hurts you"}</dd></div>)}
      </dl>
    </section>
  );
}

function OwnRfa({ p, busy, note, onQualify }) {
  return (
    <section className="fz-think">
      <h3>Your restricted player</h3>
      <dl>
        <div><dt>Status</dt><dd>{p.qualified ? "You hold the rights" : "Not qualified yet"}</dd></div>
        <div><dt>Qualifying offer</dt><dd>{money(p.tender_aav_m ?? p.qualifying_offer_aav_m)}</dd></div>
        <div><dt>Last salary</dt><dd>{money(p.previous_aav_m)}</dd></div>
      </dl>
      <p className="fz-note">{p.qualified ? "Agree a deal from the Contracts screen, or match any offer sheet another club makes." : "Make the qualifying offer to keep the rights. If you don't by July 1, this player can leave for free."}</p>
      {p.qualified ? null : <button type="button" className="dk-btn is-go is-big" disabled={busy} onClick={() => onQualify(p)}>Keep the rights for {money(p.qualifying_offer_aav_m)}</button>}
      {note ? <p className="fz-note">{note}</p> : null}
    </section>
  );
}

function File({ onFile, p, cap, tab, setTab, onOffer, own, day, busy, kidNote, onKid }) {
  const sheet = p._offerSheet;
  const clubs = Number(p.competing_clubs || 0);
  const mood = sheet
    ? (p.offer_sheet_pending ? (p.offer_sheet_by_user ? "Your offer sheet is in" : "Another club's offer sheet is in") : `Restricted: ${p.rights_team_name || p.rights_team_abbrev || "the old club"} can match any offer`)
    : p.entry_level ? `Never drafted, from ${p.entry_level.from}`
    : p._ownRfa ? "Restricted: you have first say"
      : p.your_offer_rank ? (p.offer_leader?.is_user ? "Your offer leads" : "Another club's offer is better")
        : MOOD[p.decision_mood] || (clubs ? `${clubs} ${clubs === 1 ? "club has" : "clubs have"} made an offer` : "Waiting for offers");
  const answer = p.your_offer_answer_in;
  const rfa = sheet || p._ownRfa;
  const first = sheet ? "Offer sheet" : p._ownRfa ? "Rights" : "The deal";
  return (
    <section className="fz-panel" aria-label={p.name}>
      <header className="fz-hero">
        <span className="fz-hero__face"><Face row={p} size="lg" /></span>
        <div className="fz-hero__who">
          <h2><button type="button" className="fz-name" title="Open the full file" onClick={onFile}>{p.name}</button>{rfa ? <b className="fz-rfa is-big">RFA</b> : null}</h2>
          <p>{POS[p.position] || p.position}, age {p.age}{p.previous_team_abbrev ? `, was ${p.previous_team_abbrev}` : ""}{lastSeason(p) ? <span>{lastSeason(p)}</span> : null}</p>
          <p>{sheet ? "Worth" : p.entry_level ? "Entry-level" : "Asks"} <b>{money(sheet ? p.market_value_m : p.entry_level?.aav_m ?? askOf(p))}</b>{!p.entry_level && termOf(p) ? ` for ${years(termOf(p))}` : ""}{p.wants_clause && p.wants_clause !== "None" ? " and a trade promise" : ""}</p>
        </div>
        <Rating ovr={p.overall} pot={p.potential ?? p.pot} />
      </header>
      <p className={`fz-mood ${p.offer_leader?.is_user ? "is-win" : p.your_offer_rank ? "is-lose" : ""}`}>{mood}{answer != null ? <em>Answers in {answer} {answer === 1 ? "day" : "days"}</em> : null}</p>
      <Tabs label="Player file" value={tab} onChange={setTab} items={[["bids", first], ["stats", "Stats and analytics"], ["career", "Career"], ["life", "Life"]]} />
      <div className="fz-body">
        {tab === "stats" ? <PlayerStats playerId={idOf(p)} /> : tab === "career" ? <PlayerCareer playerId={idOf(p)} player={p} /> : tab === "life" ? <PlayerLife playerId={idOf(p)} />
          : p.entry_level ? <KidDeal p={p} day={day} busy={busy} note={kidNote} onSign={onKid} /> : p._ownRfa ? own : <div className="fz-cols">{sheet ? (
            <section className="fz-offers"><h3>How it works</h3><p className="fz-note">You agree money and years with the player. {p.rights_team_name || "The old club"} then has seven days to match. If they don't, the player is yours and you pay them draft picks. Bigger offers cost more picks.</p></section>
          ) : <OffersBoard p={p} />}<Weigh p={p} cap={cap} /></div>}
      </div>
      {p._ownRfa || p.entry_level ? null : (
        <div className="fz-controls"><button type="button" className="dk-btn is-go is-big" onClick={onOffer}>{sheet ? "Write the offer sheet" : p.your_offer_rank ? "Change your offer" : "Make an offer"}</button></div>
      )}
    </section>
  );
}

export default function MarketDesk({
  rows, list, filter, setFilter, sort, setSort, search, setSearch, skills, skill, setSkill, skillLabel,
  day, onKid, kidNote, cap, slots, sheets, ownRfas, signings, news, watch, onStar, selected, onPick, onOffer,
  busy, loading, error, note, onDay, onJump, onReopen, onBack, onContinue, continueLabel, onQualify, rfaBusy, rfaNote, emptyText,
}) {
  const [tab, setTab] = React.useState("bids");
  const [file, setFile] = React.useState(false);
  const [count, setCount] = React.useState(50);
  React.useEffect(() => setCount(50), [filter, sort, search, skill]);
  const face = React.useMemo(() => new Map(rows.map((r) => [idOf(r), r])), [rows]);
  const mine = rows.filter((r) => Number(r.your_offer_rank || 0) > 0);
  const show = LISTS[filter] ? filter : "open";
  const [reading, setReading] = React.useState(false);
  const pick = (id) => { onPick(id); setFile(true); setReading(true); };
  const at = idOf(selected);
  // Somebody is always open on the right, so the panel never starts empty.
  React.useEffect(() => {
    if (!list.length || filter === "signed") return;
    if (!at || !list.some((p) => idOf(p) === at)) onPick(idOf(list[0]));
  }, [list, at, filter]); // eslint-disable-line react-hooks/exhaustive-deps
  const tabs = [["open", "Open market"], ["offersheet", `Restricted ${sheets.length || ""}`.trim()], ["mine", `Your offers ${mine.length || ""}`.trim()], ["signed", `Signed ${signings.length || ""}`.trim()]];
  if (ownRfas.length) tabs.splice(2, 0, ["myrfa", `Your RFAs ${ownRfas.length}`]);
  const empty = { offersheet: "No restricted players are unsigned right now.", mine: "You have no offers out. Pick a player and make one.", myrfa: "You hold no restricted players." }[filter] || emptyText || "Nobody matches that. Try a wider search.";
  return (
    <div className={`fz dk is-desk ${file ? "is-file" : ""}`}>
      <header className="fz-top">
        <div className="fz-clock"><b>Open</b><span>free agent market</span></div>
        <div className="fz-cash"><b>{money(cap)}</b><span>cap room to spend</span></div>
        {slots != null ? <ul className="fz-needs"><li className={slots < 3 ? "is-short" : ""}><b>{slots}</b> contract spots left</li></ul> : null}
        <div className="fz-top__tools">
          <DeskButton name="watch">Price watch</DeskButton>
          <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => onDay(1)}>{busy ? "Working" : "Next day"}</button>
          <button type="button" className="dk-btn" disabled={busy} onClick={() => onDay(7)}>Next week</button>
          {onJump ? <button type="button" className="dk-btn" disabled={busy} onClick={onJump}>Skip to the season</button> : null}
          {onReopen ? <button type="button" className="dk-btn" disabled={busy} onClick={onReopen}>Back to re-signing</button> : null}
          {onContinue ? <button type="button" className="dk-btn is-main" disabled={busy} onClick={onContinue}>{continueLabel}</button> : null}
          <button type="button" className="dk-btn" onClick={onBack}>Hub</button>
        </div>
      </header>
      {error ? <p className="fz-alert" role="alert">{error}</p> : null}
      {note || news ? <div className="fz-strip"><p className="fz-news" aria-live="polite">{note || news}</p></div> : null}
      {file ? <button type="button" className="fz-back" onClick={() => setFile(false)}>Back to all players</button> : null}
      <main className="fz-floor">
        <section className={`fz-market is-${show === "signed" ? "signed" : "open"}`} aria-label="Free agents">
          <div className="fz-tools">
            <Tabs label="Which players" value={show} onChange={(v) => setFilter(v === "open" ? "all" : v)} items={tabs} />
            {show === "signed" ? null : (
              <>
              {show === "open" ? <FromBar rows={rows} value={FROM_BAR[filter] ? filter : ""} onChange={(k) => setFilter(k || "all")} /> : null}
              <div className="fz-filters">
                {show === "open" ? <select aria-label="Show a group" value={FROM_BAR[filter] ? "all" : filter} onChange={(e) => setFilter(e.target.value)}>{GROUPS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select> : null}
                <select aria-label="Sort" value={sort} onChange={(e) => { setSort(e.target.value); if (skill) setSkill(""); }}>{skill ? <option value="attr">By {skillLabel.toLowerCase()}</option> : null}{SORTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
                <select aria-label="Sort by one skill" value={skill} onChange={(e) => setSkill(e.target.value)}>{skills.map((o) => <option key={o.value || "any"} value={o.value}>{o.value ? o.label : "Any skill"}</option>)}</select>
                <input type="search" aria-label="Search free agents" placeholder="Find a player" value={search} onChange={(e) => setSearch(e.target.value)} />
              </div>
              </>
            )}
          </div>
          <div className="fz-list" onScroll={(e) => { const el = e.currentTarget; if (show !== "signed" && el.scrollTop + el.clientHeight > el.scrollHeight - 300 && count < list.length) setCount((n) => n + 50); }}>
            {show === "signed" ? (signings.length ? <ul>{signings.map((s, i) => <Signing key={`${s.player_id}-${i}`} s={s} face={face.get(String(s.player_id))} />)}</ul> : <p className="dk-none fz-pad">Nobody has signed yet.</p>)
              : list.length ? list.slice(0, count).map((p) => <Row key={idOf(p)} p={p} on={idOf(p) === at} starred={watch.has(idOf(p))} skill={onSkill(skill, skillLabel)} onPick={pick} onStar={onStar} />)
                : <p className="dk-none fz-pad">{loading ? "Loading players" : empty}</p>}
          </div>
        </section>
        {selected ? <File onFile={() => setReading(true)} p={selected} cap={cap} tab={tab} setTab={setTab} onOffer={onOffer} day={Number(day || 0)} busy={busy} kidNote={kidNote} onKid={onKid} own={<OwnRfa p={selected} busy={rfaBusy} note={rfaNote} onQualify={onQualify} />} />
          : <section className="fz-panel"><p className="dk-none fz-pad">Pick a player to see the file.</p></section>}
      </main>
      {reading && selected ? <FaDossier player={selected} onClose={() => setReading(false)} /> : null}
    </div>
  );
}

const skillFns = new Map();
/** One stable function per skill, so rows only redraw when the skill changes. */
function onSkill(skill, label) {
  if (!skill) return null;
  if (!skillFns.has(skill)) skillFns.set(skill, (p) => (p._skill != null ? `${label} ${p._skill}` : ""));
  return skillFns.get(skill);
}
