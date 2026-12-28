import React, { useState } from "react";
import { Tabs, TeamLogo } from "../../components/kit";
import { Box, Club, Face, People, cash, list, num, shortDate } from "./campParts";

const TABS = [["stories", "Storylines"], ["standings", "Standings"], ["moves", "Summer moves"], ["players", "Players"], ["contracts", "Contracts"], ["teams", "Team ratings"], ["schedule", "Schedule"], ["league", "League news"]];
const KIND = { contract: "Contract", unhappy: "Unhappy", holdout: "Contract", tension: "International", intl: "International", trade: "Trade", retire: "Retired", direction: "League", breakout: "Breakout", milestone: "Milestone", decline: "Slipping", rules: "New rule", coach: "Coaching", schedule: "Your schedule" };

function Stories({ pre }) {
  const [all, setAll] = useState(false);
  const rows = list(pre.storylines);
  if (!rows.length) return <p className="dk-none">A quiet summer. No big stories.</p>;
  return (
    <>
      <div className="tc-stories">{rows.slice(0, all ? rows.length : 9).map((s, i) => (
        <article key={i} className={`is-${s.tone || "neutral"}`}>
          <em>{KIND[s.kind] || "League"}</em>
          <div>{s.player ? <Face row={s.player} /> : null}<h3>{s.title}</h3></div>
          {s.body ? <p>{s.body}</p> : null}
        </article>
      ))}</div>
      {rows.length > 9 && !all ? <button type="button" className="dk-btn" onClick={() => setAll(true)}>Show {rows.length - 9} more</button> : null}
    </>
  );
}

function Standings({ pre }) {
  return (
    <>
      <p className="tc-note">Points each team should finish with, based on its roster today. The top eight in each conference make the playoffs.</p>
      <div className="tc-two">
        {list(pre.conferences).map((c) => (
          <Box key={c.name} title={c.name || "League"}>
            <table className="dk-table tc-standings"><thead><tr><th>Team</th><th>Plan</th><th>Points</th></tr></thead>
              <tbody>{list(c.teams).map((t) => (
                <tr key={t.id} className={`${t.is_user ? "is-mine" : ""}${t.conf_rank === 8 ? " is-cut" : ""}`}><td><i>{t.conf_rank}</i><Club team={t} /></td><td>{t.direction?.label}</td><td><b>{t.proj_pts}</b></td></tr>
              ))}</tbody></table>
          </Box>
        ))}
      </div>
    </>
  );
}

function Moves({ pre, outlook }) {
  const teams = list(pre.projections).filter((t) => list(t.adds).length || list(t.losses).length).sort((a, b) => Number(b.is_user) - Number(a.is_user));
  return (
    <div className="tc-two">
      <Box title="Who changed the most">
        {teams.length ? <ul className="tc-moves">{teams.slice(0, 12).map((t) => (
          <li key={t.id} className={t.is_user ? "is-mine" : ""}><Club team={t} />
            {list(t.adds).length ? <p className="is-in"><b>Added</b> {t.adds.map((a) => `${a.name} (${a.ovr})`).join(", ")}</p> : null}
            {list(t.losses).length ? <p className="is-out"><b>Lost</b> {t.losses.map((a) => `${a.name} (${a.ovr})`).join(", ")}</p> : null}</li>
        ))}</ul> : <p className="dk-none">Rosters barely moved.</p>}
      </Box>
      <div>
        {list(outlook.signings).length ? <Box title="Biggest signings"><ul className="tc-rows">{outlook.signings.slice(0, 6).map((s, i) => <li key={i}><TeamLogo team={s.team} /><div><b>{s.name}</b><small>{s.pos}, {s.ovr} OVR</small></div><strong>{cash(s.aav_m)}{s.years ? ` for ${s.years} yr` : ""}</strong></li>)}</ul></Box> : null}
        <Box title="Trades">{list(pre.trades).length ? <ul className="tc-rows">{pre.trades.map((t, i) => <li key={i}><span className="tc-pair">{list(t.teams).map((x) => <TeamLogo key={x.id} team={x} />)}</span><div><p>{list(t.players).map((p) => `${p.name} (${p.ovr}) to ${p.to?.abbr}`).join(", ") || t.headline}</p></div></li>)}</ul> : <p className="dk-none">No trades this summer.</p>}</Box>
        {outlook.first_pick ? <Box title="First overall pick"><Club team={outlook.first_pick.team} /><p className="tc-line">{outlook.first_pick.name}, {outlook.first_pick.pos}</p></Box> : null}
        {list(pre.retirements).length ? <Box title="Retired"><p className="tc-line">{pre.retirements.map((r) => `${r.name} (${r.ovr})`).join(", ")}</p></Box> : null}
      </div>
    </div>
  );
}

function Players({ pre }) {
  const w = pre.watch || {};
  const m = pre.movers || {};
  const moved = (p) => <span className={p.delta > 0 ? "is-up" : "is-down"}>{p.before} to {p.ovr}</span>;
  return (
    <div className="tc-three">
      <Box title="Award favourites"><ul className="tc-awards">{list(w.awards).map((a) => <li key={a.award}><small>{a.award} Trophy</small><b>{a.favorites?.[0]?.name || "Wide open"}</b><p>{list(a.favorites).slice(1).map((p) => p.name).join(", ")}</p></li>)}</ul></Box>
      <Box title="Ready to break out"><People rows={w.breakout} empty="Nobody stands out." /></Box>
      <Box title="Best rookies"><People rows={w.rookies} empty="A thin rookie class." /></Box>
      <Box title="Biggest jumps"><People rows={list(m.risers).slice(0, 6)} right={moved} empty="No big jumps." /></Box>
      <Box title="Biggest drops"><People rows={list(m.fallers).slice(0, 6)} right={moved} empty="Nobody slipped." /></Box>
      <Box title="Close to a milestone"><People rows={list(pre.milestones).slice(0, 6)} right={(p) => `${p.need} from ${p.milestone}`} empty="No milestones in reach." /></Box>
    </div>
  );
}

function Contracts({ pre }) {
  const c = pre.contract_years || {};
  return (
    <div className="tc-three">
      <Box title="Your expiring deals" note="Sign them during the season or risk losing them."><People rows={c.yours} right={(p) => cash(p.cap_hit)} empty="Nobody is in a contract year." /></Box>
      <Box title="Top free agents next summer" note={`${c.ufa_total || 0} players can walk for free.`}><People rows={c.headliners} right={(p) => cash(p.cap_hit)} empty="No big names." /></Box>
      <Box title="Unhappy players" note="These players could ask for a trade."><People rows={pre.unhappy} right={(p) => <small>{p.gripe}</small>} empty="Every room is happy." /></Box>
    </div>
  );
}

const UNITS = [["top6", "Top six"], ["bottom6", "Bottom six"], ["top4d", "Top four D"], ["bottom_d", "Third pair"], ["g1", "Goalie"], ["avg_age", "Age"]];
function Teams({ pre }) {
  const u = pre.units || {};
  const [by, setBy] = useState("top6");
  const rows = [...list(u.teams)].sort((a, b) => (a.ranks?.[by] || 99) - (b.ranks?.[by] || 99));
  if (!rows.length) return <p className="dk-none">No ratings yet.</p>;
  return (
    <>
      {list(u.your_read).length ? <ul className="tc-read">{u.your_read.map((l) => <li key={l}>{l}</li>)}</ul> : null}
      <div className="dk-scroll"><table className="dk-table tc-units"><thead><tr><th>Team</th>{UNITS.map(([k, t]) => <th key={k}><button type="button" className={by === k ? "is-on" : ""} onClick={() => setBy(k)}>{t}</button></th>)}</tr></thead>
        <tbody>{rows.map((t, i) => <tr key={t.id} className={t.is_user ? "is-mine" : ""}><td><i>{i + 1}</i><Club team={t} /></td>{UNITS.map(([k]) => { const r = t.ranks?.[k]; return <td key={k} className={k !== "avg_age" && r <= 5 ? "is-best" : k !== "avg_age" && r > 27 ? "is-worst" : ""}>{t[k]}</td>; })}</tr>)}</tbody></table></div>
      <p className="tc-note">Green is top five in the league. Red is bottom five.</p>
    </>
  );
}

function Schedule({ pre }) {
  const s = pre.schedule || {};
  if (!s.games) return <p className="dk-none">The schedule is not out yet.</p>;
  return (
    <div className="tc-two">
      <Box title="Your first ten games"><ul className="tc-rows">{list(s.first_ten).map((g, i) => <li key={i}><time>{shortDate(g.date)}</time><TeamLogo team={g.opp} /><div><b>{g.home ? "vs" : "at"} {g.opp?.name}</b></div></li>)}</ul></Box>
      <div>
        <Box title="What to plan for"><dl className="tc-facts is-list">
          <div><dt>Games on back-to-back nights</dt><dd>{s.back_to_backs}</dd></div>
          <div><dt>Longest road trip</dt><dd>{s.longest_road_trip} games{s.road_trip_starts ? ` from ${shortDate(s.road_trip_starts)}` : ""}</dd></div>
          <div><dt>October games</dt><dd>{s.october_games}{s.october_difficulty ? `, ${s.october_difficulty.toLowerCase()} opponents` : ""}</dd></div>
        </dl></Box>
        <Box title={`Opening night, ${shortDate(s.opening_night?.date)}`}>{list(s.opening_night?.games).length ? <ul className="tc-games">{s.opening_night.games.map((g, i) => <li key={i}><TeamLogo team={g.away} /><b>{g.away?.abbr} at {g.home?.abbr}</b><TeamLogo team={g.home} /></li>)}</ul> : <p className="dk-none">No games listed.</p>}</Box>
      </div>
    </div>
  );
}

function League({ pre, outlook }) {
  const o = pre.office || {};
  const intl = pre.international || {};
  const cap = o.cap || {};
  const room = (rows) => <ul className="tc-rows">{list(rows).map((t) => <li key={t.id}><TeamLogo team={t} /><div><b>{t.name || t.abbr}</b></div><strong className={num(t.cap_space) < 0 ? "is-down" : ""}>{cash(t.cap_space)}</strong></li>)}</ul>;
  return (
    <div className="tc-three">
      {outlook.champion ? <Box title="Defending champions"><Club team={outlook.champion} />{outlook.champion.runner_up ? <p className="tc-line">Beat {outlook.champion.runner_up.name} in the final.</p> : null}</Box> : null}
      <Box title="Most cap space">{room(cap.most_room)}</Box>
      <Box title="Tightest to the cap">{room(cap.tightest)}</Box>
      <Box title="Rule changes">{list(o.rules).length ? <ul className="tc-awards">{o.rules.map((r, i) => <li key={i}><small>{r.status === "passed" ? "Passed" : "Failed"} {r.votes}</small><b>{r.title}</b>{r.summary ? <p>{r.summary}</p> : null}</li>)}</ul> : <p className="dk-none">No new rules.</p>}</Box>
      <Box title="Coaches in trouble">{list(o.coaches).some((c) => c.hot_seat) ? <ul className="tc-rows">{o.coaches.filter((c) => c.hot_seat).map((c) => <li key={c.id}><TeamLogo team={{ abbr: c.abbr }} /><div><b>{c.name}</b><small>{c.is_user ? "Your coach" : "Could be fired"}</small></div></li>)}</ul> : <p className="dk-none">Every coach is safe for now.</p>}</Box>
      <Box title="International hockey"><ul className="tc-rows">{list(intl.upcoming).map((u) => <li key={u.name}><time>{shortDate(u.start)}</time><div><b>{u.name}</b><small>{u.nhl_pause ? "The NHL stops for this" : "The NHL keeps playing"}</small></div></li>)}</ul>
        {list(intl.tension).map((t, i) => <p key={i} className="tc-line">Bad blood between {list(t.pair).join(" and ")}{list(t.demands).length ? `. Trade requests: ${t.demands.map((d) => `${d.name} (${d.team})`).join(", ")}` : ""}</p>)}</Box>
      {list(outlook.awards).length ? <Box title="Last season’s award winners"><ul className="tc-awards">{outlook.awards.map((a) => <li key={a.award}><small>{a.award}</small><b>{a.winner}</b></li>)}</ul></Box> : null}
    </div>
  );
}

export default function SeasonPreview({ pre = {}, outlook = {} }) {
  const [tab, setTab] = useState("stories");
  const me = list(pre.projections).find((t) => t.is_user);
  return (
    <>
      {me ? <p className="tc-lead"><b>{me.proj_pts} points</b> is what your roster should earn. That is {me.conf_rank ? `number ${me.conf_rank} in the conference, ` : ""}{me.in_playoffs ? "good enough for the playoffs." : "outside the playoffs."}</p> : null}
      <Tabs label="Season preview" items={TABS} value={tab} onChange={setTab} />
      <div className="tc-body">
        {tab === "stories" ? <Stories pre={pre} /> : null}
        {tab === "standings" ? <Standings pre={pre} /> : null}
        {tab === "moves" ? <Moves pre={pre} outlook={outlook} /> : null}
        {tab === "players" ? <Players pre={pre} /> : null}
        {tab === "contracts" ? <Contracts pre={pre} /> : null}
        {tab === "teams" ? <Teams pre={pre} /> : null}
        {tab === "schedule" ? <Schedule pre={pre} /> : null}
        {tab === "league" ? <League pre={pre} outlook={outlook} /> : null}
      </div>
    </>
  );
}
