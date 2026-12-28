import React, { useCallback, useMemo, useState } from "react";
import { buildWjcDraftStockRows, isWjcNpc } from "./wjcBroadcastBuilder";
import { ProspectDetailModal } from "./WorldJuniorsBroadcastPanels";
import WjcTournamentDesk, { Groups, WjcGameSheet } from "./WjcTournamentDesk";
import { EventMediaBar } from "../../components/franchise/social/PlayerSocial";
import { wjcFlagUrl } from "../../utils/countryFlags";
import { asArray, resolveWorldJuniorsPayload } from "./wjcPayload";

const DAY_DATES = ["Dec 26", "Dec 27", "Dec 28", "Dec 29", "Dec 30", "Dec 31", "Jan 1", "Jan 2", "Jan 3", "Jan 4", "Jan 5"];
const DAY_TAG = ["Opening day", "Preliminary round", "Preliminary round", "Preliminary round", "Preliminary round", "New Year's Eve", "Rest day", "Quarterfinals", "Rest day", "Semifinals", "Medal day"];

function num(v, d = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
}

function Flag({ code, size = 40 }) {
  const src = code ? wjcFlagUrl(code, size >= 48 ? 64 : 48) : null;
  return src ? (
    <img className="wjv-flag" src={src} alt={code} width={size} height={Math.round(size * 0.72)} loading="lazy" />
  ) : (
    <span className="wjv-flag is-blank" style={{ width: size, height: Math.round(size * 0.72) }}>{code || "?"}</span>
  );
}

function collectGames(payload) {

  const p = payload?.playoffs || {};
  const results = [
    ...asArray(payload?.round_robin_games),
    ...asArray(p.quarterfinals),
    ...asArray(p.semifinals),
    ...(p.bronze ? [p.bronze] : []),
    ...(p.gold ? [p.gold] : []),
    ...(p.relegation ? [p.relegation] : []),
  ];
  const unique = new Map();
  for (const g of [...asArray(payload.upcoming_groups), ...asArray(payload.upcoming_playoffs), ...results, ...asArray(payload.all_games)]) {
    unique.set([g.game_day, g.home, g.away].join("-"), g);
  }
  return [...unique.values()].sort((a, b) => a.game_day - b.game_day);
}

const played = (g) => g?.home_goals != null && g?.away_goals != null;
export default function WorldJuniorsRevamp({ franchiseState, eventData, onClose, onBackToHub, onSimNextTournamentDay, onOpenDraftBoard }) {
  const payload = useMemo(() => resolveWorldJuniorsPayload(franchiseState, eventData), [franchiseState, eventData]);
  const games = useMemo(() => collectGames(payload), [payload]);
  const stock = useMemo(() => buildWjcDraftStockRows(payload, franchiseState), [payload, franchiseState]);

  const labelOf = useCallback(
    (code) =>
      [...asArray(payload.countries), ...asArray(payload.all_countries)].find((c) => String(c?.code) === String(code))?.label || code,
    [payload.countries, payload.all_countries]
  );
  const dayTag = useCallback((i) => (payload.day_labels && payload.day_labels[i + 1]) || DAY_TAG[i] || "", [payload.day_labels]);

  // game_day may be 0- or 1-based depending on the bundle; normalise to door index 0..10.
  const dayBase = useMemo(() => {
    const ds = games.map((g) => num(g.game_day, -1)).filter((d) => d >= 0);
    return ds.length && !ds.includes(0) ? 1 : 0;
  }, [games]);
  const doorOf = useCallback((g) => Math.max(0, Math.min(10, num(g.game_day, 0) - dayBase)), [dayBase]);
  const today = Math.max(0, Math.min(10, num(payload.wjc_day, 1) - 1));
  const [door, setDoor] = useState(null);
  const activeDoor = door == null ? today : door;
  const dayGames = games.filter((g) => doorOf(g) === activeDoor);

  const [view, setView] = useState("Overview");
  const [highlight, setHighlight] = useState("");
  const [team, setTeam] = useState("");
  const [country, setCountry] = useState("");
  const [group, setGroup] = useState("");
  const [stage, setStage] = useState("");
  const [position, setPosition] = useState("");
  const [nation, setNation] = useState("");
  const [scope, setScope] = useState("Skaters");
  const [dayOnly, setDayOnly] = useState(false);
  const [desk, setDesk] = useState(false);
  const watchKey = ["wjc-watch", franchiseState?.session_id, payload.season_label, franchiseState?.user_team_id].join("-");
  const [saved, setSaved] = useState({});
  const watched = useMemo(() => {
    if (saved.key === watchKey) return saved.ids;
    try { return new Set(JSON.parse(localStorage.getItem(watchKey) || "[]")); }
    catch { return new Set(); }
  }, [saved, watchKey]);
  function toggleWatch(id) {
    const ids = new Set(watched);
    if (ids.has(id)) ids.delete(id);
    else ids.add(id);
    setSaved({ key: watchKey, ids });
    try { localStorage.setItem(watchKey, JSON.stringify([...ids])); }
    catch { /* Still usable for this visit. */ }
  }
  const [game, setGame] = useState(null);
  const [featuredId, setFeaturedId] = useState(null);
  const [prospect, setProspect] = useState(null);
  const [busy, setBusy] = useState(false);

  const complete = Boolean(payload.medals_final);

  const leave = () => (onClose ? onClose() : onBackToHub?.());
  const sim = async () => {
    if (busy || typeof onSimNextTournamentDay !== "function") return;
    setBusy(true);
    try {
      await onSimNextTournamentDay();
      setDoor(null);
    } finally {
      setBusy(false);
    }
  };
  const openProspect = (row) => {
    if (!row || isWjcNpc(row)) return;
    setProspect(row);
  };
  const statsFor = (row) => asArray(payload.player_stats).find((p) => String(p?.player_id) === String(row?.player_id));

  const tabs = ["Overview", "Schedule & Results", "Teams & Rosters", "Standings & Bracket", "Players & Scouting"];
  const codes = [...new Set([...Object.keys(payload.rosters), ...games.flatMap(g => [g.home, g.away])])];
  const club = franchiseState?.team?.name || franchiseState?.team?.abbr || "My";
  const mine = club + " prospects";
  const scopes = ["Skaters", "Goalies", mine, "Draft eligibles", "Watchlist"];
  const stats = new Map(payload.player_stats.map(p => [String(p.player_id), p]));
  const people = new Map(stock.map(p => [String(p.player_id), p]));
  for (const p of payload.tournament_prospects) {
    const id = String(p.player_id);
    people.set(id, { ...people.get(id), ...p });
  }
  for (const [code, roster] of Object.entries(payload.rosters)) {
    for (const p of roster.players || []) {
      const id = String(p.player_id);
      people.set(id, { ...people.get(id), ...p, wjc_country: code });
    }
  }
  for (const [id, row] of stats) people.set(id, { ...people.get(id), ...row });
  const players = [...people.values()].filter(p => p.made_wjc_team !== false);
  const eligible = p => (p.draft || p.prospect_classification) === "draft_eligible";
  const owned = players.filter(p => p.is_user_prospect || p.is_user_org);
  const teamCode = codes.includes(team) ? team : owned[0]?.wjc_country || codes[0];
  const hasTeam = (g, c) => g.home === c || g.away === c;
  const date = DAY_DATES[activeDoor];
  const tomorrow = games.filter(g => doorOf(g) === activeDoor + 1);
  const finals = dayGames.filter(played);
  const pending = dayGames.filter(g => !played(g));
  const lead = finals.find(g => g.overtime || g.shootout) || finals[0] || pending[0];
  const venue = g => [g.venue || payload.host.city, g.start_time || (!played(g) && "Time TBD")].filter(Boolean).join(" · ");
  const decision = g => g.shootout || g.decided === "SO" ? "SO" : g.overtime || g.ot || g.decided === "OT" ? "OT" : "";
  const winner = g => g.home_goals > g.away_goals ? "home" : "away";
  function impact(g) {
    if (!played(g)) return [g.round, g.group && "Group " + g.group].filter(Boolean).join(" · ");
    const won = g[winner(g)];
    const lost = won === g.home ? g.away : g.home;
    if (g.is_playoff || !g.group) return labelOf(won) + " wins · " + (g.round || "Final");
    return labelOf(won) + (decision(g) ? " +2 pts · " : " +3 pts · ") + labelOf(lost) + (decision(g) ? " +1 pt" : " +0 pts");
  }
  function card(g) {
    const star = played(g) && g["pog_" + winner(g)];
    return <div key={[g.game_day,g.home,g.away].join("-")}><button type="button" className="ice-game" onClick={() => setGame(g)}>
      <small>{venue(g)} · {played(g) ? ["Final",decision(g)].filter(Boolean).join("/") : "Preview"}</small>
      <span><Flag code={g.home} size={26} />{labelOf(g.home)}
        <strong>{played(g) ? g.home_goals + "–" + g.away_goals : "vs"}</strong>
        {labelOf(g.away)}<Flag code={g.away} size={26} /></span>
      <em>{impact(g)}</em>
    </button>
      {star && <button type="button" className="ice-star" onClick={() => {setFeaturedId(star.player_id); setGame(g);}}>
        Player of the game · {star.name} · {star.line}
      </button>}
    </div>;
  }
  function report(p) {
    const match = dayGames.find(g => hasTeam(g, p.wjc_country));
    if (!match) return tomorrow.some(g => hasTeam(g, p.wjc_country)) ? "Plays tomorrow" : "No game on " + date;
    const side = match.home === p.wjc_country ? "home" : "away";
    const opponent = labelOf(side === "home" ? match.away : match.home);
    if (!played(match)) return "Faces " + opponent + " · " + (match.start_time || date);
    const box = match.box_score;
    if (!box) return "Game sheet unavailable";
    const same = row => String(row?.player_id) === String(p.player_id);
    const goalie = box[side + "_goalie"];
    if (same(goalie)) return goalie.sv + "/" + goalie.sa + " saves vs " + opponent + (goalie.shutout ? " · Shutout" : "");
    if (String(box[side + "_backup"]) === String(p.player_id)) return "Backup vs " + opponent;
    const row = asArray(box[side]).find(same);
    if (row) return (row.unit ? row.unit + " · " : "") + row.g + " G · " + row.a + " A · " + row.sog + " shots vs " + opponent;
    return match.period_scores ? "Did not dress" : "Appearance unconfirmed";
  }
  function picker(label, values, value, change, render = v => v) {
    return <select aria-label={label} value={value} onChange={e => change(e.target.value)}>
      <option value="">All {label}</option>
      {values.filter(Boolean).map(v => <option key={v} value={v}>{render(v)}</option>)}
    </select>;
  }
  const skaters = players.filter(p => p.position !== "G" && p.gp > 0)
    .sort((a,b) => b.pts - a.pts || b.g - a.g);
  function table(rows, goalie = false, short = false) {
    if (!rows.length) return <p>No players to show.</p>;
    const sorted = [...rows].sort((a,b) => goalie ? num(b.sv_pct,-1) - num(a.sv_pct,-1) : num(b.pts) - num(a.pts));
    let rank = 0;
    return <div className="ice-scroll"><table><thead><tr><th>#</th><th>Player</th><th>GP</th>
      {(goalie ? ["W","SV","SA","SV%","SO"] : ["G","A","PTS"]).map(k => <th key={k}>{k}</th>)}
      {!short && <><th>{date}</th><th>Watch</th></>}</tr></thead>
      <tbody>{sorted.map((p,i) => {
        const key = goalie ? "sv_pct" : "pts";
        if (!i || p[key] !== sorted[i-1][key]) rank = i + 1;
        const id = String(p.player_id);
        return <tr key={id}><td>{rank}</td><td><Flag code={p.wjc_country} size={20} /> {p.name} · {p.position}</td><td>{num(p.gp)}</td>
          {goalie ? <><td>{num(p.w)}</td><td>{p.sv ?? "—"}</td><td>{p.sa ?? "—"}</td><td>{p.sv_pct == null ? "—" : Number(p.sv_pct).toFixed(3)}</td><td>{p.shutouts ?? "—"}</td></> :
            <><td>{num(p.g)}</td><td>{num(p.a)}</td><td><b>{num(p.pts)}</b></td></>}
          {!short && <><td>{report(p)}{eligible(p) && p.stock_rank_before > 0 && p.stock_rank_after > 0 && p.stock_rank_before !== p.stock_rank_after ?
            " · Rank " + p.stock_rank_before + " → " + p.stock_rank_after : ""}</td>
            <td><button type="button" aria-label={"Watch " + p.name} aria-pressed={watched.has(id)} onClick={() => toggleWatch(id)}>{watched.has(id) ? "★" : "☆"}</button></td></>}
        </tr>;
      })}</tbody></table></div>;
  }
  const selection = players.filter(p => (!nation || nation === p.wjc_country) && (!position || position === p.position) &&
    (scope === mine ? owned.includes(p) : scope === "Draft eligibles" ? eligible(p) :
      scope === "Watchlist" ? watched.has(String(p.player_id)) : p.gp > 0));
  const schedule = games.filter(g => (!country || hasTeam(g,country)) && (!group || g.group === group) &&
    (!stage || g.round === stage) && (!dayOnly || doorOf(g) === activeDoor));
  const teamPlayers = players.filter(p => p.wjc_country === teamCode);
  const selectedGame = dayGames.find(g => hasTeam(g, teamCode));
  const side = selectedGame?.home === teamCode ? "home" : "away";
  const sheet = selectedGame?.box_score;
  const lines = asArray(sheet?.[side]);
  const dressed = new Set(lines.map(p => String(p.player_id)));
  const recorded = lines.length > 0 && lines.every(p => p.unit);
  function recordedUnits(label) {
    const units = [...new Set(lines.map(p => p.unit))].filter(unit => unit.startsWith(label)).sort();
    return <section className="ice-panel"><h3>{label === "Line" ? "Forward lines" : "Defence pairs"}</h3>
      {units.map(unit => <p key={unit}><b>{unit}</b> · {names(lines.filter(p => p.unit === unit))}</p>)}</section>;
  }
  const byRating = teamPlayers.filter(p => {
    if (sheet && selectedGame.period_scores && p.position !== "G") return dressed.has(String(p.player_id));
    return !payload.injuries.some(injury => String(injury.player_id) === String(p.player_id) && doorOf(injury) < activeDoor);
  }).sort((a,b) => b.ovr - a.ovr);
  const defence = byRating.filter(p => ["LD","RD","D"].includes(p.position));
  const forwards = byRating.filter(p => p.position !== "G" && !defence.includes(p));
  const starter = sheet?.[side + "_goalie"];
  const goalies = byRating.filter(p => p.position === "G");
  const names = rows => rows.map(p => p.name).join(" · ") || "—";
  function units(title, rows, size) {
    return <section className="ice-panel"><h3>{title}</h3>{rows.filter((_,i) => i % size === 0).map((p,i) =>
      <p key={p.player_id}><b>{i+1}</b>　{names(rows.slice(i*size, (i+1)*size))}</p>)}</section>;
  }
  function switchView(tab) {
    setView(tab);
    setDesk(false);
    if (tab === tabs[1]) setDayOnly(false);
  }
  return <section className="wjv ice-home" aria-label="World Juniors">
    <div className="wjv-snow" aria-hidden="true" />
    <div className="wjv-lights" aria-hidden="true">{DAY_DATES.concat(DAY_DATES).map((d,i) => <i key={i} />)}</div>
    <header className="wjv-top">
      <button type="button" className="wjv-btn" onClick={leave}>← {onClose ? "Close WJC" : "Franchise Hub"}</button>
      <div className="wjv-marquee">
        <span className="wjv-kicker">{payload.host.year} IIHF U20 · {payload.host.city || "Dec 26 – Jan 5"}</span>
        <h1>World Juniors</h1>
        <b>Day {activeDoor + 1} · {date} · {dayTag(activeDoor) || "Preliminary round"}</b>
      </div>
      <div className="wjv-actions">
        <button type="button" className="wjv-btn" aria-expanded={desk} onClick={() => setDesk(!desk)}>Tournament desk</button>
        {onOpenDraftBoard && <button type="button" className="wjv-btn" onClick={() => onOpenDraftBoard("__wjc__")}>Draft board</button>}
      </div>
      {onSimNextTournamentDay && !complete && <button type="button" className="wjv-btn is-go" disabled={busy} onClick={sim}>
        {busy ? "Advancing…" : payload.isPreTournament || today >= 10 ? "Advance one day" : "Advance to " + DAY_DATES[today+1]}</button>}
    </header>
    <nav className="ice-nav" aria-label="Tournament">{tabs.map(tab => <button type="button" key={tab} aria-pressed={view === tab && !desk} onClick={() => switchView(tab)}>{tab}</button>)}</nav>
    {!desk && tabs.slice(0,2).includes(view) && <nav className="wjv-advent" aria-label="Tournament days">{DAY_DATES.map((d,i) =>
      <button type="button" key={d} className={"wjv-door " + (i === activeDoor ? "is-on" : i < today ? "is-open" : "")}
        onClick={() => {setDoor(i); setDayOnly(true);}}><b>{i+1}</b><span>{d}</span><em>{dayTag(i)}</em></button>)}</nav>}
    {desk && <div className="ice-panel"><h2>Tournament desk</h2>
      <EventMediaBar event="wjc" title="News & reactions" rev={payload.wjc_day} userTeamId={franchiseState?.user_team_id} />
      <WjcTournamentDesk payload={payload} labelOf={labelOf} onGame={setGame} /></div>}
    {!desk && view === tabs[0] && <>
      {lead && <button className="ice-lead" type="button" onClick={() => setGame(lead)}>
        <Flag code={lead.home} /><Flag code={lead.away} />
        <span><b>{played(lead) ? labelOf(lead[winner(lead)]) + " beats " + labelOf(lead[winner(lead) === "home" ? "away" : "home"]) +
          " " + Math.max(lead.home_goals,lead.away_goals) + "–" + Math.min(lead.home_goals,lead.away_goals) +
          (decision(lead) === "OT" ? " in overtime" : decision(lead) === "SO" ? " in a shootout" : "") :
          labelOf(lead.home) + " vs " + labelOf(lead.away)}</b><small>{impact(lead)} · {venue(lead)}</small></span>
        <strong>Open game ›</strong></button>}
      <EventMediaBar event="wjc" rev={payload.wjc_day} maxPosts={3} defaultOpen={false} title="World Juniors media" className="evmb--wjc" userTeamId={franchiseState?.user_team_id} />
      <div className="ice-grid">
        <aside className="ice-panel"><h2>Banner wall</h2><div className="wjv-banners">
          {[...new Set(payload.standings.map(r => r.group))].map(key =>
            <div key={key || "all"}><h3>{key ? "Group " + key : "Standings"}</h3>
              {payload.standings.filter(r => r.group === key).sort((a,b) => a.place - b.place).map(r =>
                <button type="button" key={r.code} className={"wjv-pennant " + (r.place <= 4 ? "is-in" : "is-rel")}
                  onClick={() => {setHighlight(r.code); switchView(tabs[3]);}}>
                  <Flag code={r.code} size={24} /><b>{labelOf(r.code)}</b><span>{num(r.w)+num(r.otw)}–{num(r.l)+num(r.otl)}</span>
                  <strong>{r.pts} PTS</strong></button>)}</div>)}
        </div>{!payload.standings.length && <p>Groups appear when the field is set.</p>}</aside>
        <main className="ice-panel"><h2>{date} {pending.length ? "Games" : finals.length ? "Results" : "· Rest day"}</h2>
          {!!finals.length && !!pending.length && <h3>Final</h3>}{finals.map(card)}
          {!!pending.length && <h3>Upcoming</h3>}{pending.map(card)}
          {!dayGames.length && <p>{dayTag(activeDoor) === "Rest day" ? "No games scheduled." : "Matchups pending."}</p>}
          {complete && <p>Gold · {payload.medal_labels.gold}　Silver · {payload.medal_labels.silver}　Bronze · {payload.medal_labels.bronze}</p>}
        </main>
        <aside className="ice-panel"><h2>{mine}</h2>
          {owned.map(p => <button type="button" key={p.player_id} className="ice-report" onClick={() => openProspect(p)}>
            <Flag code={p.wjc_country} size={26} /><span><b>{p.name} · {p.position}</b><small>{report(p)}</small></span></button>)}
          {!owned.length && <p>No club prospects on these rosters.</p>}
          <button type="button" onClick={() => {setScope(mine); switchView(tabs[4]);}}>Prospects & watchlist ›</button>
        </aside>
      </div>
      <div className="ice-two"><section className="ice-panel"><h2>Scoring leaders</h2>{table(skaters.slice(0,5),false,true)}
        <button type="button" onClick={() => {setScope("Skaters"); setNation(""); setPosition(""); switchView(tabs[4]);}}>Full stats ›</button></section>
        {activeDoor < 10 && <section className="ice-panel"><h2>Tomorrow · {DAY_DATES[activeDoor+1]}</h2>
          {tomorrow.length ? tomorrow.map(card) : <p>{dayTag(activeDoor+1) === "Rest day" ? "Rest day" : "Matchups pending"}</p>}</section>}</div>
    </>}
    {!desk && view === tabs[1] && <section className="ice-panel">
      <div className="ice-tools">{picker("countries", codes, country, setCountry, labelOf)}
        {picker("groups", Object.keys(payload.groups), group, setGroup, c => "Group " + c)}
        {picker("stages", [...new Set(games.map(g => g.round))], stage, setStage)}
        <button type="button" aria-pressed={!dayOnly} onClick={() => setDayOnly(false)}>All dates</button></div>
      {DAY_DATES.map((d,i) => {
        const matches = schedule.filter(g => doorOf(g) === i);
        return matches.length ? <section key={d}><h3>{d} · {dayTag(i)}</h3><div className="ice-two">{matches.map(card)}</div></section> : null;
      })}
      {!schedule.length && <p>No confirmed games for this selection.</p>}
    </section>}
    {!desk && view === tabs[2] && <>
      <nav className="ice-tools">{codes.map(c => <button key={c} type="button" aria-pressed={teamCode === c} onClick={() => setTeam(c)}><Flag code={c} size={22} /> {labelOf(c)}</button>)}</nav>
      <h2>{labelOf(teamCode)} · {date}</h2>
      {starter && <div className="ice-panel">Starting goalie · {starter.name} · {starter.sv}/{starter.sa} saves{starter.shutout && " · Shutout"}</div>}
      <b>{recorded ? "Game lineup" : "Projected units by overall rating"}</b>
      <div className="ice-two">{recorded ? recordedUnits("Line") : units("Forward lines", forwards.slice(0,12),3)}
        {recorded ? recordedUnits("Pair") : units("Defence pairs", defence.slice(0,6),2)}
        {units("Goalie depth", goalies,1)}<section className="ice-panel"><h3>Special teams · projected</h3>
          {[0,1].map(i => <div key={i}><p>PP{i+1} · {names([...forwards.slice(i*3,i*3+3),...defence.slice(i*2,i*2+2)])}</p>
            <p>PK{i+1} · {names([...forwards.slice(i*2,i*2+2),...defence.slice(i*2,i*2+2)])}</p></div>)}</section></div>
      <section className="ice-panel ice-scroll"><table><thead><tr><th>Roster</th><th>Pos</th><th>NHL rights</th><th>Draft</th><th>{date}</th></tr></thead>
        <tbody>{teamPlayers.map(p => <tr key={p.player_id}><td>{p.name}{p.captain && " (C)"}</td><td>{p.position}</td>
          <td>{p.rights || p.owner_team_abbr || (eligible(p) ? "Unclaimed" : "—")}</td><td>{eligible(p) ? "Eligible" : p.rights || p.owner_team_abbr ? "Drafted" : "—"}</td><td>{report(p)}</td></tr>)}</tbody></table></section>
      <h2>Team schedule</h2><div className="ice-two">{games.filter(g => hasTeam(g,teamCode)).map(g => <div key={g.game_day}>{DAY_DATES[doorOf(g)]}{card(g)}</div>)}</div>
    </>}
    {!desk && view === tabs[3] && <div className="wjd ice-panel"><h2>Group standings</h2>
      <p>Regulation win 3 · OT/SO win 2 · OT/SO loss 1 · Regulation loss 0</p>
      <div className="ice-scroll"><Groups payload={payload} labelOf={labelOf} onGame={setGame} highlight={highlight} /></div>
      <h2>Knockout bracket</h2><div className="ice-two">{["Quarterfinal","Semifinal","Bronze","Gold Medal","Relegation"].map(round => {
        const matches = games.filter(g => g.round === round);
        return <section key={round}><h3>{round}</h3>{matches.length ? matches.map(card) : <p>Awaiting qualification</p>}</section>;
      })}</div></div>}
    {!desk && view === tabs[4] && <section className="ice-panel">
      <div className="ice-tools">{scopes.map(s => <button type="button" key={s} aria-pressed={s === scope} onClick={() => {setScope(s); setPosition("");}}>{s}</button>)}
        {picker("countries",codes,nation,setNation,labelOf)}{picker("positions",[...new Set(players.map(p=>p.position))],position,setPosition)}</div>
      {scope !== "Goalies" && <><h3>Skaters</h3>{table(selection.filter(p => p.position !== "G"))}</>}
      {scope !== "Skaters" && <><h3>Goalies</h3>{table(selection.filter(p => p.position === "G"),true)}</>}
    </section>}
    {game && !played(game) ? <div className="wjd-sheet-backdrop" onClick={() => setGame(null)}>
      <section className="ice-panel ice-preview" role="dialog" aria-label="Game Centre preview" onClick={e => e.stopPropagation()}>
        <button type="button" onClick={() => setGame(null)}>Close</button><h2>Game Centre · {DAY_DATES[doorOf(game)]}</h2>
        <p>{venue(game)} · {impact(game)}</p>
        {[game.home, game.away].map(c => {
          const r = payload.standings.find(row => row.code === c);
          return <div key={c}><h3><Flag code={c} size={32} /> {labelOf(c)}</h3>
            {r && <p>{r.gp} GP · {r.pts} PTS · {r.gf} GF · {r.ga} GA</p>}
            <p>Club prospects · {names(owned.filter(p => p.wjc_country === c))}</p>
            <button type="button" onClick={() => {setTeam(c); setGame(null); switchView(tabs[2]);}}>View roster</button></div>;
        })}
      </section></div> : <WjcGameSheet game={game} featuredId={featuredId} onClose={() => {setGame(null); setFeaturedId(null);}} labelOf={labelOf} />}
    <ProspectDetailModal prospect={prospect} tournamentStats={prospect ? statsFor(prospect) : null} franchiseState={franchiseState}
      onClose={() => setProspect(null)} onOpenDraftBoard={onOpenDraftBoard} />
  </section>;
}
