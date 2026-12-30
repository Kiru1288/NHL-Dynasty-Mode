import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import React, { useEffect, useMemo, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { getFranchiseSessionId } from "../services/api";
import { getGovernance, getLeagueOperations } from "../services/franchiseService";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";

const TABS = ["Overview", "CBA", "Markets", "Franchise Risk", "Board & Values"];
const CAP_SOURCES = {
  current: "Current", set: "Set in this save", announced: "Announced",
  board_adjusted: "Board-adjusted estimate", league_estimate: "League estimate",
  model: "Model forecast", extrapolated: "Model forecast",
};
const CONFIRMED = new Set(["current", "set", "announced"]);
const EMPTY = [];
const list = (value) => Array.isArray(value) ? value : EMPTY;
const known = (value) => typeof value === "number" && Number.isFinite(value);
const money = (value, digits = 1) => known(value)
  ? (value < 0 ? "−" : "") + "$" + Math.abs(value).toFixed(digits) + "M"
  : "—";
const billions = (value) => known(value) ? "$" + value.toFixed(2) + "B" : "—";
const leagueMoney = (value) => known(value) && Math.abs(value) >= 1000
  ? (value < 0 ? "−" : "") + billions(Math.abs(value) / 1000)
  : money(value);
const signed = (value) => (value > 0 ? "+" : "") + value;
const pointCount = (value) => known(value) ? value + (value === 1 ? " point" : " points") : null;
const percent = (value) => known(value) ? Math.round(value * 100) + "%" : "—";
const score = (value) => known(value) ? Number((value * 100).toFixed(1)) + " / 100" : "—";
const date = (value) => value
  ? new Date(value + "T12:00:00Z").toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric", timeZone: "UTC" })
  : "Date unavailable";
const riskLabel = (team) => team.relocation_risk_label === "Med" ? "Moderate" : team.relocation_risk_label;
const teamName = (team) => team.name || team.abbreviation;
const comparison = (team) => !known(team.revenue_yoy_delta) ? "No prior season"
  : team.revenue_yoy_delta === 0 ? "Flat"
    : (team.revenue_yoy_delta > 0 ? "+" : "") + money(team.revenue_yoy_delta);

const pct = (value) => Math.max(0, Math.min(100, Number(value) || 0));
const MOOD_TONE = { Calm: "good", Strong: "good", Quiet: "info", Hungry: "warn", Restless: "warn", Angry: "bad", Loud: "warn", Hostile: "bad", Weak: "bad" };

function Bar({ value, max = 100, tone = "", label }) {
  const width = max ? pct((Number(value) || 0) / max * 100) : 0;
  return <span className={"lo-bar" + (tone ? " is-" + tone : "")} aria-hidden={label ? undefined : "true"} title={label}><i style={{ width: width + "%" }} /></span>;
}

function Pulse({ data }) {
  const mood = data.owner_mood || {};
  const chips = list(data.league_pulse);
  if (!chips.length && !Object.keys(mood).length) return null;
  return <div className="lo-pulse">
    {data.league_health_label && <span className="lo-pulse__health">{data.league_health_label}</span>}
    {chips.map((chip) => <span key={chip} className="lo-pulse__chip">{chip}</span>)}
    <span className="lo-pulse__moods">{Object.entries(mood).map(([who, feel]) =>
      <span key={who} className={"lo-mood is-" + (MOOD_TONE[feel] || "info")}><small>{who}</small><b>{feel}</b></span>)}</span>
  </div>;
}

function RevenueLadder({ teams, average }) {
  const sorted = [...teams].filter((team) => known(team.revenue)).sort((a, b) => b.revenue - a.revenue);
  if (sorted.length < 4) return null;
  const top = sorted.slice(0, 5);
  const bottom = sorted.slice(-5);
  const max = sorted[0].revenue || 1;
  const row = (team) => <li key={team.id} className={(team.is_user ? "is-user " : "") + (team.losing_money ? "is-loss" : "")}>
    <Club team={team} /><Bar value={team.revenue} max={max} tone={team.losing_money ? "bad" : team.is_user ? "gold" : ""} />
    <b>{money(team.revenue)}</b><small className={team.losing_money ? "down" : "up"}>{money(team.profit)}</small>
  </li>;
  return <section className="league-ops__record lo-ladder">
    <h3>Revenue ladder</h3>
    <p className="league-ops__muted">Richest and poorest clubs this season{known(average) ? " · league average " + money(average) : ""}.</p>
    <div className="lo-ladder__cols">
      <div><h4>Top of the league</h4><ul>{top.map(row)}</ul></div>
      <div><h4>Bottom of the league</h4><ul>{bottom.map(row)}</ul></div>
    </div>
  </section>;
}

function useReport(load, field, stamp, enabled = true) {
  const [retry, setRetry] = useState(0);
  const [result, setResult] = useState(null);
  useEffect(() => {
    if (!enabled) return undefined;
    const controller = new AbortController();
    load({ signal: controller.signal }).then((response) => {
      if (!controller.signal.aborted) setResult({ stamp, retry, data: response?.[field] });
    }).catch(() => {
      if (!controller.signal.aborted) setResult({ stamp, retry });
    });
    return () => controller.abort();
  }, [load, field, stamp, retry, enabled]);
  const current = result?.stamp === stamp && result.retry === retry;
  return {
    data: current ? result.data : null,
    failed: current && !result.data,
    retry: () => setRetry((attempt) => attempt + 1),
  };
}

function ReportStatus({ report, label }) {
  return <p className="league-ops__status" role="status">
    {report.failed ? <>{label} unavailable. <button onClick={report.retry}>Try again</button></> : "Loading " + label + "…"}
  </p>;
}

function Facts({ items }) {
  return <dl className="league-ops__facts">
    {items.filter(([, value]) => value != null).map(([label, value]) =>
      <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
  </dl>;
}

function Club({ team }) {
  const logo = resolveFranchiseTeamLogo(team);
  return <span className="league-ops__club">{logo && <img src={logo} alt="" />}<span>{teamName(team)}</span></span>;
}

function Forecast({ points }) {
  if (!points.length) return <p>Cap forecast unavailable.</p>;
  const values = points.map((p) => p.cap);
  const step = Math.max(5, Math.ceil((Math.max(...values) - Math.min(...values)) / 15) * 5);
  const low = Math.floor(Math.min(...values) / step) * step;
  const high = Math.max(low + step, Math.ceil(Math.max(...values) / step) * step);
  const x = (index) => 68 + index * 466 / Math.max(1, points.length - 1);
  const y = (value) => 123 - (value - low) * 100 / (high - low);
  const ticks = Array.from({ length: 1 + (high - low) / step }, (_, index) => low + index * step);
  return <>
    <svg className="league-ops__chart" viewBox="0 0 584 145" role="img" aria-label="Salary cap by season. Dashed lines connect estimates. Exact figures are listed below.">
      {ticks.map((value) => <g key={value}><line className="gridline" x1="63" x2="553" y1={y(value)} y2={y(value)} />
        <text x="54" y={y(value) + 4} textAnchor="end">{money(value, 0)}</text></g>)}
      {points.map((p, i) => i > 0 && <line key={p.year} x1={x(i - 1)} x2={x(i)} y1={y(points[i - 1].cap)} y2={y(p.cap)}
        className="capline" strokeDasharray={CONFIRMED.has(p.source) && CONFIRMED.has(points[i - 1].source) ? undefined : "7 5"} />)}
      {points.map((p, i) => <g key={p.year}><circle cx={x(i)} cy={y(p.cap)} r="5" className={CONFIRMED.has(p.source) ? "confirmed" : ""} />
        <text x={x(i)} y="142" textAnchor="middle">{p.label}</text></g>)}
    </svg>
    <ul className="league-ops__forecast-key">
      {points.map((p) => <li key={p.year}><span>{p.label}</span><b>{money(p.cap, 2)}</b><small>{CAP_SOURCES[p.source] || p.source}</small></li>)}
    </ul>
  </>;
}

function Overview({ data, onOpen }) {
  const club = data.user_team || {};
  const relocation = data.relocation || {};
  const highRisk = list(relocation.watchlist)[0];
  const cba = data.cba || {};
  const urgentLabour = cba.years_remaining <= 1 && ["Med", "High"].includes(cba.lockout_risk_label);
  const relocationReview = known(relocation.review_threshold) && highRisk?.risk_score >= relocation.review_threshold;
  const belowAverage = known(club.revenue) && known(data.league_average_revenue)
    ? club.revenue - data.league_average_revenue : null;
  const headline = urgentLabour ? "The labour agreement is nearing expiry"
    : relocationReview ? highRisk.abbreviation + " is above the relocation review threshold"
      : club.losing_money ? teamName(club) + " is projecting a loss" : "League financial outlook";
  const discipline = list(data.suspension_list);
  const forecast = list(data.cap_forecast).filter((point) => known(point.cap));
  const nextCap = forecast[1];
  const factors = list(data.cap?.cap_growth_model?.factors).filter((factor) => factor.impact_pct !== 0);

  const watch = list(relocation.watchlist).slice(0, 4);
  const teamsAll = list(data.teams);
  const userRow = teamsAll.find((team) => team.is_user) || {};
  const me = { ...userRow, ...club };
  return <>
    <header className="lo-hero">
      <div className="lo-hero__head">
        <small>{data.financial_period}</small>
        <h2>{headline}</h2>
        {urgentLabour && <button onClick={() => onOpen("CBA")}>Open CBA docket</button>}
        {!urgentLabour && relocationReview && <button onClick={() => onOpen("Franchise Risk", highRisk.id)}>Open case</button>}
      </div>
      <Facts items={[
        ["League revenue", leagueMoney(data.league_revenue)], ["Combined profit / loss", leagueMoney(data.league_profit)],
        ["Average club revenue", money(data.league_average_revenue)],
        ["Clubs losing money", data.losing_teams_count + " of " + data.teams_count],
      ]} />
      <Pulse data={data} />
    </header>
    {club.id && <section className="lo-feature">
      <div className="lo-feature__id">
        <h3><Club team={club} /></h3>
        <span>Revenue rank <b>{club.rank}</b> of {data.teams_count}</span>
        {list(me.superstar_tags).length > 0 && <p className="lo-tags">{me.superstar_tags.map((tag) => <span key={tag}>{tag}</span>)}</p>}
        <button onClick={() => onOpen("Markets", club.id)}>Open market file</button>
      </div>
      <Facts items={[
        ["Revenue", money(club.revenue)], ["Profit / loss", money(club.profit)],
        ["Vs. league average", known(belowAverage) ? (belowAverage > 0 ? "+" : "") + money(belowAverage) : null],
        ["Payroll", known(me.payroll_m) ? money(me.payroll_m) : null],
        ["Attendance", known(me.attendance_rate) ? percent(me.attendance_rate) : null],
        ["Fan base", known(me.fan_rank) ? (me.fan_label || "") + " · " + me.fan_rank + " of " + (me.fan_rank_of || data.teams_count) : null],
        ["Box-office draw", me.top_player_name ? me.top_player_name + (known(me.top_player_overall) ? " · " + Math.round(me.top_player_overall) : "") : null],
        ["Jersey & merch", known(me.jersey_sales_m) ? money(me.jersey_sales_m) + (me.jersey_grade ? " · look " + me.jersey_grade : "") : null],
        ["Brand effect", known(me.jersey_brand_delta_m) ? (me.jersey_brand_delta_m >= 0 ? "+" : "") + money(me.jersey_brand_delta_m) : null],
      ]} />
    </section>}
    <div className="league-ops__split">
      <section className="league-ops__record">
        <h3>Salary-cap outlook</h3>
        {nextCap && <p><b>{money(nextCap.cap, 2)}</b> for {nextCap.label} · {CAP_SOURCES[nextCap.source]}</p>}
        <Forecast points={forecast} />
        {list(data.cap_drivers).length > 0 && <p className="lo-drivers">{data.cap_drivers.map((d) => <span key={d.label} className={d.sign === "-" ? "is-down" : "is-up"}>{d.sign === "-" ? "▼" : "▲"} {d.label}</span>)}</p>}
        <p className="league-ops__muted">{data.cap_forecast_note}</p>
        {(factors.length > 0 || known(data.escrow_target)) && <details>
          <summary>Cap conditions and escrow</summary>
          {known(data.escrow_target) && <p>Season escrow booked {money(data.escrow_collected)} against a {money(data.escrow_target)} target ({percent(data.escrow_progress)}).</p>}
          {factors.length > 0 && <>
            <h4>Model factors</h4>
            <ul className="league-ops__entries">{factors.map((factor) => <li key={factor.key}>
              <b>{factor.label} · {signed(factor.impact_pct)} percentage points</b><span>{factor.detail}</span>
            </li>)}</ul>
          </>}
        </details>}
      </section>
      <div className="league-ops__stack">
        {watch.length > 0 && <section className="league-ops__record lo-watch">
          <h3>Relocation watch</h3>
          <ul>{watch.map((item) => <li key={item.id}>
            <b>{item.abbreviation}</b><Bar value={item.risk_bar_pct} tone={item.risk === "High" ? "bad" : item.risk === "Med" ? "warn" : ""} />
            <span>{item.risk === "Med" ? "Moderate" : item.risk} · {item.reason}</span>
          </li>)}</ul>
          <button onClick={() => onOpen("Franchise Risk", watch[0].id)}>Open the case register</button>
        </section>}
        <section className="league-ops__record">
          <h3>Discipline</h3>
          {discipline.length ? <ul className="league-ops__entries">{discipline.map((item, index) => <li key={item.incident_id || item.player_id || index}>
            <b>{item.player_name} {item.team_abbr && "· " + item.team_abbr}</b>
            <span>{item.reason || item.category} · {item.games_remaining} remaining{known(item.games_initial) && " of " + item.games_initial}
              {item.status && " · " + item.status}</span>
          </li>)}</ul> : <p>No active suspensions.</p>}
        </section>
      </div>
    </div>
    <RevenueLadder teams={teamsAll} average={data.league_average_revenue} />
  </>;
}

function Bargaining({ cba, choice, onChoose, onTable }) {
  const issues = list(cba?.potential_changes);
  const selected = issues.find((issue) => issue.name === choice) || issues[0];
  if (!cba) return <p>No bargaining data available.</p>;
  return <>
    <header className="league-ops__lead"><div><small>Collective bargaining</small><h2>{cba.current_agreement}</h2></div>
      {onTable ? <button type="button" onClick={onTable}>Go to the Negotiation Table</button> : null}
      {cba.display_only && <span className="league-ops__tag">Read-only scenarios</span>}</header>
    <ol className="league-ops__timeline">
      <li><small>Agreement term begins</small><b>{cba.start_year}</b></li>
      <li><small>Current outlook</small><b>{cba.pressure_level === "Med" ? "Moderate" : cba.pressure_level} bargaining pressure</b></li>
      <li><small>Agreement expires</small><b>{cba.expiry_date || cba.bargaining_deadline ? date(cba.expiry_date || cba.bargaining_deadline) : cba.end_year || "Date unavailable"}</b>
        {known(cba.years_remaining) && <small>{cba.years_remaining} season{cba.years_remaining === 1 ? "" : "s"} left · lockout risk {String(cba.lockout_risk_label || "none").toLowerCase()}</small>}</li>
    </ol>
    {list(cba.key_rules).length > 0 && <p className="lo-tags lo-tags--rules">{cba.key_rules.map((rule) => <span key={rule}>{rule}</span>)}</p>}
    {cba.display_only && <p className="league-ops__muted">These scenarios model bargaining sentiment. Changes in the rulebook come from Board votes.</p>}
    <div className="league-ops__split">
      <section className="league-ops__record">
        <h3>Issue docket</h3>
        <p className="league-ops__muted">The model gives each side a support score out of 100. It derives the players’ score from the owners’ score with an offset, with bounds for both.</p>
        {issues.length ? <div className="league-ops__table"><table><thead><tr><th scope="col">Issue</th><th scope="col">Owners</th><th scope="col">Players</th><th scope="col">Chance</th></tr></thead>
          <tbody>{issues.map((issue) => <tr key={issue.name} className={issue === selected ? "selected" : ""}>
            <th scope="row"><button aria-pressed={issue === selected} onClick={() => onChoose(issue.name)}>{issue.name}</button></th>
            <td><span className="lo-cell-bar"><Bar value={issue.owner_support} tone="blue" />{issue.owner_support} / 100</span></td>
            <td><span className="lo-cell-bar"><Bar value={issue.player_support} tone="gold" />{issue.player_support} / 100</span></td>
            <td>{known(issue.likelihood) ? <span className={"lo-risk is-" + (issue.likelihood >= 60 ? "low" : issue.likelihood >= 40 ? "moderate" : "high")}>{issue.likelihood}%</span> : "—"}</td>
          </tr>)}</tbody>
        </table></div> : <p>No bargaining scenarios on file.</p>}
      </section>
      {selected && <aside className="league-ops__record">
        <small>Policy brief</small><h3>{selected.name}</h3>
        <Facts items={[["Owner support", selected.owner_support + " / 100"], ["Player support", selected.player_support + " / 100"],
          ["Fan reaction", known(selected.fan_reaction) ? selected.fan_reaction + " / 100" : null],
          ["Chance it lands", known(selected.likelihood) ? selected.likelihood + "%" : null],
          ["Where it stands", selected.status || null]]} />
        {known(selected.owner_support) && known(selected.player_support) && <p className="lo-gap">
          {Math.abs(selected.owner_support - selected.player_support) <= 8 ? "Both sides are close. This one could be settled at the table."
            : selected.owner_support > selected.player_support ? "Owners want it more than the players. Expect them to trade something for it."
              : "Players are pushing this. Owners will want something back."}
        </p>}
        <p>{selected.summary || "No proposed rule text is on file for this scenario."}</p>
      </aside>}
    </div>
  </>;
}

const MARKET_COLUMNS = [
  ["rank", "Revenue rank"], ["market_tier", "Market"], ["revenue", "Revenue"],
  ["profit", "Profit / loss"], ["revenue_yoy_delta", "Vs. prior season"], ["relocation_risk", "Relocation index"],
];
function Markets({ teams, data, selectedId, onSelect, onOpenRisk, filter, onFilter, sort, onSort }) {
  const review = data.relocation?.review_threshold;
  const rows = useMemo(() => teams.filter((team) => {
    if (filter === "Losing money") return team.losing_money;
    if (filter === "Growing") return team.revenue_yoy_direction === "up";
    if (filter === "Relocation watch") return known(review) && team.relocation_risk >= review;
    return true;
  }).sort((a, b) => {
    const first = a[sort.key];
    const second = b[sort.key];
    if (first == null) return second == null ? a.rank - b.rank : 1;
    if (second == null) return -1;
    const order = typeof first === "string" ? first.localeCompare(second) : first - second;
    return order * (sort.direction === "ascending" ? 1 : -1) || a.rank - b.rank;
  }), [teams, filter, sort, review]);
  const selected = rows.find((team) => team.id === selectedId) || rows[0];
  const selectSort = (key) => onSort((prior) => ({
    key, direction: prior.key === key && prior.direction === "ascending" ? "descending" : "ascending",
  }));

  return <>
    <header className="league-ops__lead"><div><small>{data.financial_period}</small><h2>Market register</h2></div>
      <span>{data.losing_teams_count} of {data.teams_count} clubs losing money</span></header>
    <div className="league-ops__split league-ops__split--markets">
      <section className="league-ops__record">
        <div className="league-ops__toolbar"><label>Show <select value={filter} onChange={(event) => onFilter(event.target.value)}>
          {["All clubs", "Losing money", "Growing", "Relocation watch"].map((item) => <option key={item}>{item}</option>)}
        </select></label><span>{rows.length} {rows.length === 1 ? "club" : "clubs"}</span></div>
        {rows.length ? <div className="league-ops__table" tabIndex={0} role="region" aria-label="Club financial register"><table>
          <thead><tr><th scope="col">Club</th>{MARKET_COLUMNS.map(([key, label]) => <th key={key} scope="col" aria-sort={sort.key === key ? sort.direction : undefined}>
            <button onClick={() => selectSort(key)}>{label} {sort.key === key && (sort.direction === "ascending" ? "↑" : "↓")}</button>
          </th>)}</tr></thead>
          <tbody>{rows.map((team) => <tr key={team.id} className={team === selected ? "selected" : ""}>
            <th scope="row"><button aria-pressed={team === selected} onClick={() => onSelect(team.id)}><Club team={team} /></button></th>
            <td>{team.rank}</td><td><span className={"lo-tier is-" + String(team.market_tier || "").toLowerCase()}>{team.market_tier}</span></td>
            <td><span className="lo-cell-bar"><Bar value={team.revenue_bar_pct} />{money(team.revenue)}</span></td><td className={team.losing_money ? "negative" : "positive"}>{money(team.profit)}</td>
            <td>{comparison(team)}</td><td><span className="lo-cell-bar"><Bar value={pct(team.relocation_risk * 100)} tone={team.relocation_risk >= (review || 0.55) ? "bad" : team.relocation_risk >= 0.35 ? "warn" : "good"} />{score(team.relocation_risk)}</span></td>
          </tr>)}</tbody>
        </table></div> : <p>No clubs match this filter.</p>}
      </section>
      {selected && <aside className="league-ops__record">
        <small>Market file</small><h3><Club team={selected} /></h3>
        <Facts items={[
          ["Annual revenue", money(selected.revenue)], ["Operating costs", money(selected.expenses)],
          ["Profit / loss", money(selected.profit)], ["Revenue sharing", known(selected.revenue_sharing_m) ? money(selected.revenue_sharing_m) : null],
          ["Prior-season revenue", known(selected.revenue_prior_m) ? money(selected.revenue_prior_m) : "No comparison available"],
          ["Change from prior season", known(selected.revenue_yoy_delta) ? comparison(selected) : null],
          ["Attendance", percent(selected.attendance_rate)], ["Fan confidence", known(selected.fan_rating) ? selected.fan_rating + " / 100" : "—"],
          ["Estimated franchise value", known(selected.franchise_value_b) ? billions(selected.franchise_value_b) : null],
        ]} />
        <Facts items={[
          ["Payroll", known(selected.payroll_m) ? money(selected.payroll_m) : null],
          ["Fan base", known(selected.fan_rank) ? (selected.fan_label || "") + " · " + selected.fan_rank + " of " + (selected.fan_rank_of || data.teams_count) : null],
          ["Box-office draw", selected.top_player_name ? selected.top_player_name + (known(selected.top_player_overall) ? " · " + Math.round(selected.top_player_overall) : "") : null],
          ["Playoff revenue", known(selected.playoff_revenue) && selected.playoff_revenue > 0 ? money(selected.playoff_revenue) : null],
          ["Jersey & merch", known(selected.jersey_sales_m) ? money(selected.jersey_sales_m) + (selected.jersey_grade ? " · look " + selected.jersey_grade + (known(selected.jersey_score) ? " (" + selected.jersey_score + ")" : "") : "") : null],
          ["Brand effect on revenue", known(selected.jersey_brand_delta_m) ? (selected.jersey_brand_delta_m >= 0 ? "+" : "") + money(selected.jersey_brand_delta_m) : null],
          ["Top-selling jersey", selected.jersey_top_seller || null],
        ]} />
        {(() => { const tags = [...new Set(list(selected.reason_tags).concat(list(selected.superstar_tags)))]; return tags.length > 0 && <p className="lo-tags">{tags.map((tag) => <span key={tag}>{tag}</span>)}</p>; })()}
        <button onClick={() => onOpenRisk(selected.id)}>Open relocation case</button>
      </aside>}
    </div>
  </>;
}

function FranchiseRisk({ teams, relocation, selectedId, onSelect, onOpenMarket }) {
  const rows = useMemo(() => [...teams].filter((team) => known(team.relocation_risk))
    .sort((a, b) => b.relocation_risk - a.relocation_risk || a.rank - b.rank), [teams]);
  const selected = rows.find((team) => team.id === selectedId) || rows[0];
  const review = relocation?.review_threshold;
  const groups = ["High", "Moderate", "Low"];
  return <>
    <header className="league-ops__lead"><div><small>Franchise viability</small><h2>Relocation case register</h2></div></header>
    <p className="league-ops__muted">
      The relocation index combines market size, losses, fan confidence, results, ownership patience and arena quality.
      {known(review) && " The Board’s review threshold is " + score(review) + ". Moves require a proposal and a vote."}
    </p>
    <Facts items={groups.map((group) => [group, rows.filter((team) => riskLabel(team) === group).length])} />
    <div className="league-ops__split">
      <section className="league-ops__record"><h3>Clubs ranked by relocation index</h3>
        {rows.length ? <div className="league-ops__table" tabIndex={0} role="region" aria-label="Relocation index rankings"><table>
          <thead><tr><th scope="col">Club</th><th scope="col">Category</th><th scope="col">Index</th><th scope="col">Review threshold</th></tr></thead>
          <tbody>{rows.map((team) => <tr key={team.id} className={team === selected ? "selected" : ""}>
            <th scope="row"><button aria-pressed={team === selected} onClick={() => onSelect(team.id)}><Club team={team} /></button></th>
            <td><span className={"lo-risk is-" + String(riskLabel(team) || "").toLowerCase()}>{riskLabel(team)}</span></td>
            <td><span className="lo-cell-bar"><Bar value={pct(team.relocation_risk * 100)} tone={riskLabel(team) === "High" ? "bad" : riskLabel(team) === "Moderate" ? "warn" : "good"} />{score(team.relocation_risk)}</span></td>
            <td>{known(review) && team.relocation_risk >= review ? "Met" : "—"}</td>
          </tr>)}</tbody>
        </table></div> : <p>No relocation assessments available.</p>}
      </section>
      {selected && <aside className="league-ops__record"><small>Franchise case</small><h3><Club team={selected} /></h3>
        <Facts items={[
          ["Relocation index", score(selected.relocation_risk)], ["Category", riskLabel(selected)],
          ["Market", selected.market_tier], ["Profit / loss", money(selected.profit)],
          ["Attendance", percent(selected.attendance_rate)], ["Winning percentage", percent(selected.win_pct)],
          ["Market signal", selected.market_pressure !== "Stable" ? selected.market_pressure : null],
        ]} />
        <button onClick={() => onOpenMarket(selected.id)}>Open market file</button>
      </aside>}
    </div>
  </>;
}

function Board({ report, userId }) {
  if (!report.data) return <ReportStatus report={report} label="Board records" />;
  const board = report.data;
  const meeting = board.meeting || {};
  const impact = board.user_impact || {};
  const fans = board.fan_report || {};
  const rules = list(board.rulebook);
  const votes = list(board.history);
  const values = list(board.franchise_values);
  const onIce = board.on_ice || {};
  const points = onIce.points_breakdown || {};
  const expansions = board.expansion || {};
  const relocations = list(board.relocations);
  const pending = list(expansions.pending);
  const joined = list(expansions.joined);
  const proposals = list(meeting.proposals);
  const hasFans = known(fans.value);
  return <>
    <header className="league-ops__lead"><div><small>{board.season_label}</small><h2>Board of Governors</h2></div></header>
    <div className="league-ops__split">
      <div className="league-ops__stack">
        <section className="league-ops__record"><h3>Meeting agenda</h3>
          {!proposals.length ? <p>No meeting in session. The Board convenes during the offseason.</p> : <>
            <p>{meeting.status === "closed" ? "Meeting closed" : "Offseason meeting"}{meeting.lobby_tokens > 0 && " · " + meeting.lobby_tokens + " lobby calls remaining"}</p>
            <ul className="league-ops__entries">{proposals.map((proposal) => <li key={proposal.id}><b>{proposal.title}</b>
              <span>{proposal.summary || proposal.category_label}</span>{proposal.status !== "pending" && <small>{proposal.status}</small>}</li>)}</ul>
          </>}
          {known(board.pending_cap_adjust_m) && board.pending_cap_adjust_m !== 0 && <p>Pending cap adjustment {money(board.pending_cap_adjust_m, 2)}</p>}
        </section>
        <section className="league-ops__record"><h3>Rulebook</h3>
          <Facts items={[
            ["Regulation win", pointCount(points.regulation_win)],
            ["Overtime or shootout win", pointCount(points.extra_time_win)],
            ["Overtime or shootout loss", pointCount(points.extra_time_loss)],
            ["Regulation loss", pointCount(points.regulation_loss)],
            ["Tie", pointCount(points.tie)],
            ["Regular-season overtime", known(onIce.ot_minutes) ? onIce.ot_minutes + " minutes" : null],
            ["Shootout", typeof onIce.shootout === "boolean" ? onIce.shootout ? "On" : "Off" : null],
          ]} />
          {rules.length ? <ul className="league-ops__entries">{rules.map((rule) => <li key={rule.rule_id}><details>
            <summary>{rule.title} <small>· Adopted {rule.season}</small></summary>
            {rule.summary && <p>{rule.summary}</p>}
            {list(rule.effects).map((effect) => <p key={effect.key || effect.label}>{effect.label} · {effect.text}</p>)}
          </details></li>)}</ul> : <p>No Board amendments in force.</p>}
        </section>
        <section className="league-ops__record"><h3>Vote record</h3>
          {votes.length ? <ul className="league-ops__entries">{votes.map((vote, index) => <li key={vote.proposal_id || index}>
            <details><summary>{vote.title} <small>· {vote.season}</small></summary>
              <p>{vote.status === "passed" ? "Passed" : "Rejected"} · {vote.yes} for, {vote.no} against{vote.user_vote && " · Your vote: " + vote.user_vote}</p>
              {vote.summary && <p>{vote.summary}</p>}
            </details>
          </li>)}</ul> : <p>No votes recorded.</p>}
        </section>
      </div>
      <div className="league-ops__stack">
        <section className="league-ops__record"><h3>Your franchise</h3>
          <Facts items={[
            ["Franchise value", known(impact.franchise_value_b) ? billions(impact.franchise_value_b) : null],
            ["Scouting budget", known(impact.scouting_budget) ? money(impact.scouting_budget / 1e6, 2) : null],
            ["Signing bonus", impact.bonus_eligible === true ? "Up to " + percent(impact.bonus_max_pct) + " of the contract"
              : impact.bonus_eligible === false && known(impact.bonus_floor_m) ? "Requires " + money(impact.bonus_floor_m) + " annual revenue" : null],
          ]} />
          {hasFans && <><h4>Fan confidence</h4><Facts items={[
            ["Current", fans.value + " / 100 · " + fans.tier],
            ["Baseline", known(fans.baseline) ? fans.baseline + " / 100" : null],
            ["Change this week", known(fans.delta) ? signed(fans.delta) + " points" : null],
          ]} />
            <ul className="league-ops__entries">{list(fans.reasons).map((reason) => <li key={reason.text}>{reason.text}</li>)}</ul>
            {list(fans.effects).length > 0 && <details><summary>Current fan effects</summary>
              <ul className="league-ops__entries">{fans.effects.map((effect) => <li key={effect.label}><b>{effect.label}</b><span>{effect.text}</span></li>)}</ul>
            </details>}
          </>}
        </section>
        <section className="league-ops__record"><h3>Franchise values</h3>
          {values.length ? <div className="league-ops__table" tabIndex={0} role="region" aria-label="Franchise valuations"><table>
            <thead><tr><th scope="col">Rank</th><th scope="col">Club</th><th scope="col">Value</th><th scope="col">Latest change</th></tr></thead>
            <tbody>{values.map((club, index) => <tr key={club.team_id} className={String(club.team_id) === String(userId) ? "selected" : ""}>
              <td>{index + 1}</td><th scope="row">{club.name || club.abbr}</th><td><span className="lo-cell-bar"><Bar value={club.value_b} max={values[0]?.value_b || 1} tone={String(club.team_id) === String(userId) ? "gold" : ""} />{billions(club.value_b)}</span></td>
              <td>{list(club.drivers).length ? <details><summary>{known(club.change_pct) ? signed(club.change_pct) + "%" : "Valuation note"}</summary>{club.drivers.join(" · ")}</details> : "—"}</td>
            </tr>)}</tbody>
          </table></div> : <p>No valuations on file.</p>}
        </section>
        <section className="league-ops__record"><h3>Relocation &amp; expansion</h3>
          {relocations.length + pending.length + joined.length === 0 ? <p>No franchise moves or expansion clubs on record.</p> :
            <ul className="league-ops__entries">
              {relocations.map((move) => <li key={move.season + "-" + move.team_id}><b>{move.from_city} → {move.to_city}</b><span>Relocated {move.season}</span></li>)}
              {pending.map((entry, index) => <li key={index}><b>{list(entry.cities).map((city) => city.city).join(" and ")}</b><span>Approved for {entry.start_season}</span></li>)}
              {joined.map((entry) => <li key={entry.team_id}><b>{entry.city} {entry.name}</b><span>Joined {entry.season}</span></li>)}
            </ul>}
        </section>
      </div>
    </div>
  </>;
}

export default function LeagueOperations() {
  const { franchiseState, setScreen } = useGameUI();
  const [tab, setTab] = useState("Overview");
  const [teamId, setTeamId] = useState(null);
  const [issue, setIssue] = useState(null);
  const [filter, setFilter] = useState("All clubs");
  const [sort, setSort] = useState({ key: "rank", direction: "ascending" });
  const [boardOpened, setBoardOpened] = useState(false);
  const userId = franchiseState?.user_team_id ?? franchiseState?.team?.id;
  const stamp = [getFranchiseSessionId(), userId, franchiseState?.stats_revision, franchiseState?.calendar_cursor,
    franchiseState?.franchise_today_iso, franchiseState?.phase, franchiseState?.league_operations?.season].join("|");
  const league = useReport(getLeagueOperations, "league_operations", stamp);
  const board = useReport(getGovernance, "governance", stamp, boardOpened);
  const data = useMemo(() => {
    const raw = league.data;
    if (!raw) return raw;
    const rows = list(raw.teams);
    const sum = (key) => rows.reduce((total, team) => total + (known(team[key]) ? team[key] : 0), 0);
    return {
      ...raw,
      teams_count: known(raw.teams_count) ? raw.teams_count : rows.length,
      league_revenue: known(raw.league_revenue) ? raw.league_revenue : rows.length ? sum("revenue") : raw.league_revenue,
      league_profit: known(raw.league_profit) ? raw.league_profit : rows.length ? sum("profit") : raw.league_profit,
      league_average_revenue: known(raw.league_average_revenue) ? raw.league_average_revenue : rows.length ? sum("revenue") / rows.length : raw.league_average_revenue,
    };
  }, [league.data]);
  const teams = list(data?.teams);
  const activeId = teamId ?? (userId == null ? null : String(userId));

  useEffect(() => {
    const escape = (event) => {
      if (event.key === "Escape" && !event.defaultPrevented) setScreen(SCREENS.HUB);
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [setScreen]);

  const open = (workspace, id) => {
    if (workspace === "Markets" && id != null) setFilter("All clubs");
    if (id != null) setTeamId(String(id));
    if (workspace === "Board & Values") setBoardOpened(true);
    setTab(workspace);
  };
  return <div className="game-screen league-ops lo-v2 lo-v3">
    <header className="league-ops__header">
      <button aria-label="Back to hub" onClick={() => setScreen(SCREENS.HUB)}>←</button>
      <div><h1>League Operations</h1>{data?.season && <span>{data.season}</span>}</div>
      {data?.user_team?.id && <div className="league-ops__summary">
        <b>{data.user_team.abbreviation}</b><span>{money(data.user_team.revenue)} revenue</span>
        {known(data.user_team.fan_rating) && <span>{Math.round(data.user_team.fan_rating)} / 100 fan confidence</span>}
      </div>}
      <DeskButton name="appeal">Suspension appeals</DeskButton>
      <OfficeButton tabs={["allstar", "blood", "panel"]}>League events</OfficeButton>
    </header>
    <nav className="league-ops__nav" aria-label="League Operations">
      {TABS.map((name) => <button key={name} aria-current={name === tab ? "page" : undefined} onClick={() => open(name)}>{name}</button>)}
    </nav>
    <main className="league-ops__workspace" key={tab}>
      {tab === "Board & Values" ? <Board report={board} userId={userId} />
        : !data ? <ReportStatus report={league} label="League Operations" />
          : tab === "CBA" ? <Bargaining cba={data.cba} choice={issue} onChoose={setIssue} onTable={() => setScreen?.(SCREENS.NEGOTIATIONS)} />
            : !teams.length ? <p>No club financial records available.</p>
              : <>
                {tab === "Overview" && <Overview data={data} onOpen={open} />}
                {tab === "Markets" && <Markets teams={teams} data={data} selectedId={activeId}
                  onSelect={setTeamId} onOpenRisk={(id) => open("Franchise Risk", id)}
                  filter={filter} onFilter={setFilter} sort={sort} onSort={setSort} />}
                {tab === "Franchise Risk" && <FranchiseRisk teams={teams} relocation={data.relocation} selectedId={activeId}
                  onSelect={setTeamId} onOpenMarket={(id) => open("Markets", id)} />}
              </>}
    </main>
  </div>;
}
