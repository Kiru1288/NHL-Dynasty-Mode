import React, { useMemo, useState } from "react";
import { pickFranchiseData } from "../shared/eventHelpers";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import TeamLogoBadge from "../../components/ui/TeamLogoBadge";
import { resolveFranchiseTeamLogo } from "../../utils/teamLogos";
import { formatCapMoney, normalizeMoneyToMillions, pickCapReport, seasonCapLabel } from "./capReportHelpers";

/*
 * Cap report. Three pages, one job each:
 *   Plan      - how much is left, and which expiring players that money can keep
 *   Contracts - who is signed, for how much, until when
 *   League    - who else has money to spend
 * The plan only does the math. Players are signed later, on the Re-sign screen.
 */

const POS_GROUPS = [
  { key: "F", label: "forwards", one: "forward" },
  { key: "D", label: "defence", one: "defence" },
  { key: "G", label: "goalies", one: "goalie" },
];
const TOP_KEEPS = 8;
const PRICES = [1, 2, 4, 6, 8, 10];

/* ------------------------------------------------------------------ helpers */

function num(value) {
  if (value === undefined || value === null || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

const m = normalizeMoneyToMillions;
const money = formatCapMoney;

/** $56M: for labels where the decimal adds nothing. */
function round(value) {
  const v = m(value);
  return v == null ? "—" : `${v < 0 ? "-" : ""}$${Math.round(Math.abs(v))}M`;
}

/** Contract-level precision: $0.85M, $10.75M. */
function money2(value) {
  const v = m(value);
  return v == null ? "—" : `${v < 0 ? "-" : ""}$${Math.abs(v).toFixed(2)}M`;
}

function count(n, one, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

function ordinal(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  const s = ["th", "st", "nd", "rd"];
  const mod = v % 100;
  return `${v}${s[(mod - 20) % 10] || s[mod] || s[0]}`;
}

function shortSeason(label) {
  const parts = String(label || "").split(/[-–]/);
  return parts.length < 2 ? String(label || "") : `${parts[0]}–${String(parts[1]).slice(-2)}`;
}

function posGroup(row) {
  if (row?.pos_group) return row.pos_group;
  const p = String(row?.position || "").toUpperCase();
  if (p.startsWith("G")) return "G";
  if (p.startsWith("D") || p === "LD" || p === "RD") return "D";
  return "F";
}

/** NMC / NTC / M-NTC in plain words. */
function clauseText(row) {
  const c = String(row?.clause || "").toUpperCase();
  if (!c) return "";
  return c.startsWith("M") ? ", can block some trades" : ", can refuse a trade";
}

const idOf = (r) => String(r?.player_id ?? r?.id ?? r?.name ?? "");
const isNhl = (r) => (r.level || "NHL") === "NHL";
const isEnding = (r) => Boolean(r.pending_july1) || (num(r.years_remaining) || 0) <= 0;
const sum = (list, pick) => list.reduce((t, r) => t + (pick(r) || 0), 0);

function logoFor(name, abbrev) {
  return resolveFranchiseTeamLogo({ name, team_name: name, abbrev }, name);
}

/** Older saves have no server-built table: read the contracts off the roster instead. */
function contractsFromRoster(roster) {
  return (Array.isArray(roster) ? roster : [])
    .filter((p) => p && p.contract)
    .map((p) => {
      const c = p.contract || {};
      return {
        ...p,
        player_id: p.id || p.player_id,
        cap_hit: num(c.cap_hit ?? c.aav ?? c.salary) || 0,
        years_remaining: num(c.years_remaining ?? c.years ?? c.term),
        rights: c.rights_status || c.rights || "",
        clause: c.clause_active ? c.clause_display || c.clause || "" : "",
        entry_level: Boolean(c.is_entry_level),
        two_way: Boolean(c.two_way),
        level: "NHL",
      };
    })
    .filter((r) => r.cap_hit > 0);
}

function commitmentsFrom(rows, season, cap) {
  const first = parseInt(String(season || "").slice(0, 4), 10);
  return [0, 1, 2, 3, 4].map((k) => {
    const list = rows.filter((r) => (num(r.years_remaining) || 0) > k);
    const committed = sum(list, (r) => m(r.cap_hit));
    const y = Number.isFinite(first) ? first + k : null;
    return { season: y ? `${y}-${y + 1}` : `Year ${k + 1}`, committed, cap, space: cap - committed, players: list.length };
  });
}

/* --------------------------------------------------------------- components */

function Face({ player }) {
  return (
    <span className="capn-face">
      <PlayerHeadshot player={{ ...player, id: idOf(player) }} size="lg" preferPhoto showFlag={false} />
    </span>
  );
}

function CapBar({ groups, other, planned, left, scale }) {
  const width = (v) => ({ width: `${(Math.max(0, v) / scale) * 100}%` });
  // Thin slices keep only what fits: the amount, then nothing.
  const fit = (v) => (v / scale < 0.045 ? " is-sliver" : v / scale < 0.13 ? " is-thin" : "");
  return (
    <div className="capn-bar" role="img" aria-label={left >= 0 ? `${money(left)} left` : `${money(-left)} over the cap`}>
      {groups.filter((g) => g.total > 0).map((g) => (
        <span key={g.key} className={`is-${g.key}${fit(g.total)}`} style={width(g.total)}>
          <b>{g.count} {g.count === 1 ? g.one : g.label}</b> <em>{round(g.total)}</em>
        </span>
      ))}
      {other > 0.5 ? <span className={`is-other${fit(other)}`} style={width(other)}><b>Other</b> <em>{round(other)}</em></span> : null}
      {planned > 0.05 ? <span className={`is-plan${fit(planned)}`} style={width(planned)}><b>Your plan</b> <em>{round(planned)}</em></span> : null}
      {left > 0.05 ? <span className={`is-left${fit(left)}`} style={width(left)}><b>Left</b> <em>{round(left)}</em></span> : null}
    </div>
  );
}

function KeepCard({ player, on, onToggle }) {
  const rfa = String(player.rights || "").toUpperCase().includes("RFA");
  return (
    <button type="button" className={`capn-keep${on ? " is-on" : ""}`} aria-pressed={on} onClick={onToggle}>
      <Face player={player} />
      <span className="capn-keep-id">
        <b>{player.name}</b>
        <span>
          {player.position}, age {player.age ?? "?"}
          {num(player.ovr) != null ? <em>{Math.round(player.ovr)}</em> : null}
        </span>
        <small className={rfa ? "is-rfa" : "is-ufa"}>{rfa ? "Yours to re-sign" : "Free to leave"}</small>
      </span>
      <span className="capn-keep-foot">
        <strong>{money(player.cost)}<small> a year</small></strong>
        <i>{on ? "Keeping ✓" : "Keep"}</i>
      </span>
    </button>
  );
}

function PlanPage({ club, plan, setPlan }) {
  const [allKeeps, setAllKeeps] = useState(false);
  const { ending, signed } = club;
  const toggle = (key, id) =>
    setPlan((p) => ({ ...p, [key]: p[key].includes(id) ? p[key].filter((x) => x !== id) : [...p[key], id] }));
  // A picked player never disappears when the list is shortened again.
  const keeps = ending.filter((r, i) => allKeeps || i < TOP_KEEPS || plan.keep.includes(idOf(r)));
  return (
    <div className={`capn-plan${!ending.length ? " is-none" : ending.length <= 4 ? " is-few" : ""}`}>
      {ending.length ? (
        <section className="capn-card capn-keeps">
          <header>
            <h2>Who do you want to keep?</h2>
            <p>Their contracts are up. Tap to add them to your plan.</p>
            {ending.length > TOP_KEEPS ? (
              <button type="button" className="capn-small" onClick={() => setAllKeeps(!allKeeps)}>
                {allKeeps ? `Show the top ${TOP_KEEPS}` : `Show all ${ending.length}`}
              </button>
            ) : null}
          </header>
          <div className={`capn-keep-grid${allKeeps ? " is-all" : ""}`}>
            {keeps.map((r) => (
              <KeepCard key={idOf(r)} player={r} on={plan.keep.includes(idOf(r))} onToggle={() => toggle("keep", idOf(r))} />
            ))}
          </div>
        </section>
      ) : null}
      <div className="capn-side">
        <section className="capn-card capn-moves">
          <header>
            <h2>Need more money?</h2>
            <p>Trade a contract away.</p>
          </header>
          <ul>
            {signed.map((r) => {
              const on = plan.move.includes(idOf(r));
              return (
                <li key={idOf(r)} className={on ? "is-on" : ""}>
                  <span>
                    <b>{r.name}</b>
                    <small>{r.position}, {count(num(r.years_remaining), "year")} left{clauseText(r)}</small>
                  </span>
                  <strong>{on ? "+" : ""}{money(r.cap_hit)}</strong>
                  <button type="button" className="capn-small" aria-pressed={on} aria-label={`${on ? "Undo trading" : "Trade"} ${r.name}`} onClick={() => toggle("move", idOf(r))}>
                    {on ? "Undo" : "Trade"}
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
        <section className="capn-card capn-adds">
          <header>
            <h2>Signing someone new?</h2>
            <p>Tap what you'd pay a year.</p>
          </header>
          <div>
            {PRICES.map((v) => (
              <button key={v} type="button" className="capn-small" onClick={() => setPlan((p) => ({ ...p, add: [...p.add, v] }))}>
                ${v}M
              </button>
            ))}
          </div>
          {plan.add.length ? (
            <div className="capn-added">
              {plan.add.map((v, i) => (
                <button
                  key={`${i}-${v}`}
                  type="button"
                  className="capn-small"
                  aria-label={`Remove the $${v}M signing`}
                  onClick={() => setPlan((p) => ({ ...p, add: p.add.filter((_, k) => k !== i) }))}
                >
                  New player ${v}M ×
                </button>
              ))}
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}

const LEVELS = [
  ["nhl", "NHL", isNhl],
  ["minors", "Minors", (r) => !isNhl(r)],
];
const SORTS = [
  ["cap", "Highest paid", (a, b) => (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0)],
  ["ovr", "Best", (a, b) => (num(b.ovr) || 0) - (num(a.ovr) || 0)],
  ["age", "Oldest", (a, b) => (num(b.age) || 0) - (num(a.age) || 0)],
  ["end", "Ending first", (a, b) => (num(a.years_remaining) || 0) - (num(b.years_remaining) || 0) || (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0)],
];

function contractTag(r) {
  if (r.value_label === "Bargain") return "Bargain";
  if (r.value_label === "Bad") return "Overpaid";
  if (r.entry_level) return "Rookie deal";
  return r.two_way ? "Two-way" : "";
}

function ContractRow({ r, n }) {
  const yrs = isEnding(r) ? 0 : Math.min(n, num(r.years_remaining) || 0);
  const ext = r.extension_signed && num(r.extension_aav) ? Math.min(n - yrs, num(r.extension_years) || 0) : 0;
  const rest = n - yrs - ext;
  const more = (num(r.years_remaining) || 0) > n ? ` (${num(r.years_remaining)} years)` : "";
  const tag = contractTag(r);
  return (
    <tr>
      <th scope="row">
        <span className="capn-row-id">
          <Face player={r} />
          <span>
            <b>{r.name}</b>
            <small>
              {r.position}, age {r.age ?? "?"}
              {clauseText(r)}
              {tag ? <em className={`is-${tag.toLowerCase().replace(/\W/g, "")}`}>{tag}</em> : null}
            </small>
          </span>
        </span>
      </th>
      <td className="capn-ovr">{num(r.ovr) != null ? Math.round(r.ovr) : "—"}</td>
      <td className="capn-hit">{money2(r.cap_hit)}</td>
      {yrs ? <td colSpan={yrs} className="capn-span"><i className={`is-${posGroup(r)}`}>{money2(r.cap_hit)}{more}</i></td> : null}
      {ext ? <td colSpan={ext} className="capn-span"><i className="is-ext">New deal {money2(r.extension_aav)}</i></td> : null}
      {rest > 0 ? (
        <td colSpan={rest} className="capn-span">
          <u className={String(r.rights || "").toUpperCase().includes("RFA") ? "is-rfa" : ""}>
            {String(r.rights || "").toUpperCase().includes("RFA") ? "Yours to re-sign" : "Free to leave"}
          </u>
        </td>
      ) : null}
    </tr>
  );
}

function ContractsPage({ contracts, seasons, used, limit, dead }) {
  const [level, setLevel] = useState("nhl");
  const [sort, setSort] = useState("cap");
  const rows = contracts.filter(LEVELS.find(([k]) => k === level)[2]).sort(SORTS.find(([k]) => k === sort)[2]);
  return (
    <div className="capn-page">
      <div className="capn-tools">
        <div role="group" aria-label="Level">
          {LEVELS.map(([k, label, test]) => (
            <button key={k} type="button" className={`capn-small${level === k ? " is-on" : ""}`} aria-pressed={level === k} onClick={() => setLevel(k)}>
              {label} ({contracts.filter(test).length})
            </button>
          ))}
        </div>
        <div role="group" aria-label="Sort by">
          {SORTS.map(([k, label]) => (
            <button key={k} type="button" className={`capn-small${sort === k ? " is-on" : ""}`} aria-pressed={sort === k} onClick={() => setSort(k)}>
              {label}
            </button>
          ))}
        </div>
        {used != null ? <p>{used} of {limit} contract slots used</p> : null}
      </div>
      <div className="capn-card capn-table-wrap">
        <table className="capn-table">
          <thead>
            <tr>
              <th scope="col">Player</th>
              <th scope="col">Rating</th>
              <th scope="col">Per year</th>
              {seasons.map((c) => (
                <th key={c.season} scope="col" className="is-season">
                  {shortSeason(c.season)}
                  <strong className={m(c.space) < 0 ? "is-bad" : ""}>{round(c.space)} free</strong>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => <ContractRow key={idOf(r)} r={r} n={seasons.length} />)}
          </tbody>
        </table>
        {!rows.length ? <p className="capn-none">No contracts here.</p> : null}
      </div>
      {dead.total > 0.005 ? (
        <section className="capn-card capn-dead">
          <h2>{money2(dead.total)} is going to nobody on your roster</h2>
          <ul>
            {dead.rows.map(([label, v]) => <li key={label}><span>{label}</span><b>{money2(v)}</b></li>)}
            {dead.items.map((it, i) => (
              <li key={`${it.name}-${i}`} className="is-item">
                <span>{it.name}, {String(it.kind || "").toLowerCase()}{it.seasons_remaining != null ? `, ${count(it.seasons_remaining, "season")} left` : ""}</span>
                <b>{money2(it.amount)}</b>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}

function LeaguePage({ rows, rank, spending, lastCap, cap, nextCap }) {
  const max = Math.max(1, ...rows.map((r) => Math.abs(m(r.cap_space) || 0)));
  const ahead = rank ? rank - 1 : null;
  return (
    <div className="capn-page">
      <div className="capn-league-top">
        <div>
          <h2>{ahead == null ? "Cap space around the league" : ahead === 0 ? "Nobody has more cap space than you" : `${count(ahead, "club")} can outspend you`}</h2>
          {rank ? <p>You have the {ordinal(rank)} most cap space of {rows.length} clubs.</p> : null}
        </div>
        <ol>
          {lastCap ? <li><span>Last season's cap</span><b>{money(lastCap)}</b></li> : null}
          <li className="is-now"><span>This season's cap</span><b>{money(cap)}</b></li>
          {nextCap ? <li><span>Next season, expected</span><b>{money(nextCap)}</b></li> : null}
        </ol>
      </div>
      {spending.length ? (
        <ul className="capn-ranks" aria-label="Your spending by position">
          {spending.map((g) => (
            <li key={g.key} className={`is-${g.key}`}>
              <strong>{g.rank === 1 ? "Most" : `${ordinal(g.rank)} most`} spent on {g.label}</strong>
              <span>You {money(g.total)}, average {money(g.league_avg)}</span>
            </li>
          ))}
        </ul>
      ) : null}
      <ol className="capn-card capn-league" style={{ "--capn-rows": Math.ceil(rows.length / 2) }}>
        {rows.map((r, i) => {
          const space = m(r.cap_space) || 0;
          return (
            <li key={r.team_id || r.team_name} className={`${r.is_user ? "is-user" : ""}${space < 0 ? " is-bad" : ""}`}>
              <span>{r.rank || i + 1}</span>
              <TeamLogoBadge teamLogo={logoFor(r.team_name, r.abbrev)} teamName={r.team_name} size={30} variant="badge" />
              <b>{r.team_name}</b>
              <i><u style={{ width: `${(Math.abs(space) / max) * 100}%` }} /></i>
              <strong>{space < 0 ? `${money(-space)} over` : money(space)}</strong>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/** One blunt line about where the club stands, or whether the plan works. */
function readPlan({ planned, spend, left, open, minSalary, capSpace, payroll, floor, topCost, topCount, slotsOver }) {
  const need = open * minSalary;
  if (!planned) {
    if (capSpace < 0) return ["bad", `You are ${money(-capSpace)} over the cap`, "Trade a contract away before opening night."];
    if (slotsOver > 0) return ["bad", `You have ${count(slotsOver, "contract")} too many`, "Get back to the limit before opening night."];
    if (floor != null && payroll < floor) return ["ask", `You must spend at least ${money(floor - payroll)} more`, `Every club has to spend ${money(floor)} by opening night.`];
    if (topCount > 1 && topCost > capSpace) return ["ask", "You can't keep everyone", `Your top ${topCount} would cost ${money(topCost)}. You have ${money(capSpace)}.`];
    if (topCount) return ["good", topCount > 1 ? "You can afford to keep your best players" : "You can afford to keep your player", `Your top ${topCount} would cost ${money(topCost)}. You have ${money(capSpace)}.`];
    return ["good", "Nobody's contract is up this summer", open ? `${count(open, "roster spot")} to fill.` : "Your roster is full."];
  }
  if (left < 0) return ["bad", `Too expensive by ${money(-left)}`, "Drop a player or trade a contract away."];
  if (open < 0) return ["bad", `${count(-open, "player")} too many`, "Your roster can't hold everyone in this plan."];
  if (left < need) return ["bad", "Not enough left to fill your roster", `${count(open, "empty spot")} will cost at least ${money(need)}. You'd have ${money(left)}.`];
  const short = floor != null ? floor - (payroll + spend) : 0;
  if (!open && short > 0) return ["ask", `You must spend ${money(short)} more`, `Every club has to spend ${money(floor)} by opening night.`];
  if (!open) return ["good", "This plan works", `Full roster with ${money(left)} to spare.`];
  return ["good", "This plan works so far", `${money(left)} left for ${count(open, "more player", "more players")}${open > 1 ? `, about ${money(left / open)} each` : ""}.`];
}

export default function CapReportBoard({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const raw = useMemo(
    () => pickFranchiseData(franchiseState, eventData, ["salary_cap", "cap", "offseason.salary_cap"]) || {},
    [franchiseState, eventData]
  );
  const report = useMemo(() => pickCapReport({ salary_cap: raw }, franchiseState), [franchiseState, raw]);
  const payload = raw.cap_report || raw.capReport || null;
  const d = useMemo(() => payload?.details || {}, [payload]);
  const [page, setPage] = useState("plan");
  const [plan, setPlan] = useState({ keep: [], move: [], add: [] });

  const cap = m(report.currentCap) || 0;
  const payroll = m(report.userTeam.payroll) || 0;
  const capSpace = m(report.userTeam.capSpace) ?? cap - payroll;
  const floor = m(d.floor ?? payload?.user_team?.floor);
  const minSalary = m(d.league_min_salary) || 0.85;
  const rosterMax = num(d.roster_max) || 23;
  const season = seasonCapLabel(franchiseState, report.season);

  const contracts = useMemo(
    () => (Array.isArray(d.contracts) && d.contracts.length ? d.contracts : contractsFromRoster(franchiseState?.roster)),
    [d, franchiseState?.roster]
  );
  const club = useMemo(() => {
    const signed = contracts.filter((r) => isNhl(r) && !isEnding(r)).sort((a, b) => (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0));
    const seen = new Set();
    const ending = (Array.isArray(d.expiring_now) ? d.expiring_now : contracts.filter(isEnding))
      .filter((r) => !r.extension_signed && !seen.has(idOf(r)) && seen.add(idOf(r)))
      .map((r) => ({ ...r, cost: Math.max(minSalary, m(r.est_aav) || m(r.cap_hit) || 0) }))
      .sort((a, b) => (num(b.ovr) || 0) - (num(a.ovr) || 0) || b.cost - a.cost);
    return { signed, ending };
  }, [contracts, d, minSalary]);
  const seasons = useMemo(
    () => (Array.isArray(d.commitments) && d.commitments.length ? d.commitments : commitmentsFrom(club.signed, season, cap))
      .slice(0, 5)
      // This season's figure is the real cap space, so both pages show the same number.
      .map((c, i) => (i ? c : { ...c, space: capSpace })),
    [d, club, season, cap, capSpace]
  );

  const kept = club.ending.filter((r) => plan.keep.includes(idOf(r)));
  const moved = club.signed.filter((r) => plan.move.includes(idOf(r)));
  const freed = sum(moved, (r) => m(r.cap_hit));
  const planned = sum(kept, (r) => r.cost) + sum(plan.add, (v) => v);
  const left = capSpace - planned + freed;
  const hasPlan = Boolean(kept.length || moved.length || plan.add.length);
  const signedCount = num(d.signed_next_count) ?? club.signed.length;
  const open = rosterMax - signedCount - kept.length - plan.add.length + moved.length;
  const top = club.ending.slice(0, TOP_KEEPS);

  const groups = POS_GROUPS.map((g) => {
    const list = club.signed.filter((r) => posGroup(r) === g.key && !moved.includes(r));
    return { ...g, count: list.length, total: sum(list, (r) => m(r.cap_hit)) };
  });
  const used = Math.max(0, cap - capSpace - freed);
  const other = used - sum(groups, (g) => g.total);

  const slots = num(d.contract_count);
  const slotLimit = num(d.contract_max) || 50;
  const [tone, headline, detail] = readPlan({
    planned: hasPlan, spend: planned - freed, left, open, minSalary, capSpace, payroll, floor,
    topCost: sum(top, (r) => r.cost), topCount: top.length, slotsOver: slots != null ? slots - slotLimit : 0,
  });

  const o = d.obligations || {};
  const deadRows = [
    ["Buried in the minors", o.buried],
    ["Buyouts", o.buyouts],
    ["Retained salary", o.retained ?? report.userTeam.retainedSalary],
    ["Bonus overage from last season", o.bonus_overage ?? report.userTeam.bonusOverages],
    ["League penalty", o.league_penalty],
    ["Other dead money", o.other_dead],
  ].filter(([, v]) => (m(v) || 0) > 0.0005);
  const dead = { rows: deadRows, total: sum(deadRows, ([, v]) => m(v)), items: Array.isArray(o.items) ? o.items : [] };

  const league = Array.isArray(d.league_table) ? d.league_table : [];
  const byGroup = Array.isArray(d.position_league) ? d.position_league : [];
  // Reports saved before the position fix filed every player under forwards. Don't show those ranks.
  const ranksOk = byGroup.some((r) => r.group !== "F" && (m(r.league_avg) || 0) > 0);
  const spending = ranksOk ? POS_GROUPS.map((g) => ({ ...byGroup.find((r) => r.group === g.key), ...g })).filter((g) => num(g.rank)) : [];
  const next = (d.cap_history || []).find((x) => x.projected) || null;
  const change = m(report.capChange);
  const pages = [
    ["plan", "Your cap"],
    contracts.length ? ["contracts", "All contracts"] : null,
    league.length ? ["league", "Other clubs"] : null,
  ].filter(Boolean);

  return (
    <section className="capr2-root capn-root">
      <header className="capr2-top">
        <button type="button" className="capr2-back" onClick={onBack}>← Back</button>
        <h1 className="capr2-top-name">Cap report</h1>
        <span className="capn-season">{season ? `${season} season` : "Next season"}</span>
        <nav className="capn-nav" aria-label="Cap report pages">
          {pages.map(([key, label]) => (
            <button key={key} type="button" className={`capn-small${page === key ? " is-on" : ""}`} aria-current={page === key ? "page" : undefined} onClick={() => setPage(key)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {page === "plan" ? (
        <main className="capn-main">
          <section className="capn-hero">
            <div className={`capn-left${tone === "bad" ? " is-bad" : ""}`} aria-live="polite">
              <span>{hasPlan ? "Left after your plan" : left < 0 ? "Over the cap" : "You can spend"}</span>
              <strong>{money(!hasPlan && left < 0 ? -left : left)}</strong>
              <span>{open > 0 ? `and need ${count(open, "more player")}` : open === 0 ? "and your roster is full" : `and have ${-open} too many`}</span>
            </div>
            <div className="capn-sum">
              <dl>
                <div>
                  <dt>Salary cap</dt>
                  <dd>{money(cap)}</dd>
                  {change != null && Math.abs(change) >= 0.05 ? <dd className="is-note">{change > 0 ? "Up" : "Down"} {money(Math.abs(change))} this year</dd> : null}
                </div>
                <i aria-hidden="true">−</i>
                <div>
                  <dt>Already spent</dt>
                  <dd>{money(cap - capSpace)}</dd>
                  <dd className="is-note">{count(signedCount, "player")} signed</dd>
                </div>
                {hasPlan ? (
                  <>
                    <i aria-hidden="true">{planned - freed >= 0 ? "−" : "+"}</i>
                    <div className="is-plan">
                      <dt>Your plan</dt>
                      <dd>{money(Math.abs(planned - freed))}</dd>
                      <dd className="is-note">
                        {[kept.length ? `${kept.length} kept` : "", plan.add.length ? `${plan.add.length} new` : "", moved.length ? `${moved.length} traded` : ""].filter(Boolean).join(", ")}
                      </dd>
                    </div>
                  </>
                ) : null}
              </dl>
              <CapBar groups={groups} other={other} planned={planned} left={left} scale={Math.max(cap, used + planned, sum(groups, (g) => g.total) + planned + Math.max(0, left), 1)} />
            </div>
          </section>
          <div className={`capn-say is-${tone}`} role="status">
            <strong>{headline}</strong>
            <span>{detail}</span>
            {hasPlan ? <button type="button" className="capn-small" onClick={() => setPlan({ keep: [], move: [], add: [] })}>Start over</button> : null}
          </div>
          <PlanPage club={club} plan={plan} setPlan={setPlan} />
        </main>
      ) : null}
      {page === "contracts" ? <ContractsPage contracts={contracts} seasons={seasons} used={slots} limit={slotLimit} dead={dead} /> : null}
      {page === "league" ? <LeaguePage rows={league} rank={num(d.cap_space_rank)} spending={spending} lastCap={m(report.previousCap)} cap={cap} nextCap={m(next?.upper)} /> : null}

      <footer className="capr2-foot capn-foot">
        {page === "plan" ? <p>Just a plan. You sign players after the draft.</p> : null}
        <button type="button" className="capr2-go" onClick={onContinue}>
          Next: player development <span aria-hidden="true">→</span>
        </button>
      </footer>
    </section>
  );
}
