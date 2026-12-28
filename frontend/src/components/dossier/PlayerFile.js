import React, { useEffect, useMemo, useState } from "react";
import { api } from "../../services/api";
import { Tabs, TeamLogo, longDate } from "../kit";
import "./PlayerFile.css";
import "./Attributes.css";

const DASH = "–";
const clock = (sec) => (sec == null ? DASH : `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, "0")}`);
const signed = (v, d = 0) => (v == null ? DASH : `${Number(v) > 0 ? "+" : ""}${Number(v).toFixed(d)}`);
const show = (v) => (v == null || v === "" ? DASH : v);

export function formatMetric(v, fmt) {
  if (v == null) return DASH;
  if (fmt === "%") return `${Number(v).toFixed(1)}%`;
  if (fmt === ".3") return Number(v).toFixed(3).replace(/^0/, "");
  if (fmt.startsWith("+")) return signed(v, Number(fmt.slice(1)));
  return Number(v).toFixed(Number(fmt));
}

/** A percentile in words, so nobody has to know what 84th means. */
export function standing(pct) {
  if (pct == null) return ["", ""];
  if (pct >= 90) return ["Elite", "is-top"];
  if (pct >= 70) return ["Strong", "is-good"];
  if (pct >= 40) return ["Average", "is-mid"];
  if (pct >= 20) return ["Below average", "is-low"];
  return ["Weak", "is-bad"];
}

export function usePlayerFile(playerId, year, scope, revision) {
  const [state, setState] = useState({ data: null, error: "" });
  useEffect(() => {
    if (!playerId) return undefined;
    let live = true;
    api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/file`, { params: { year: year || undefined, scope: scope || undefined } })
      .then(({ data }) => live && setState({ data, error: "" }))
      .catch(() => live && setState((s) => ({ data: s.data, error: "Stats did not load. Close and open this file again." })));
    return () => { live = false; };
  }, [playerId, year, scope, revision]);
  return state;
}

function headline(line, goalie) {
  if (goalie) return [["GP", line.gp], ["W", line.w], ["L", line.l], ["OTL", line.otl], ["SV%", formatMetric(line.sv_pct, ".3")], ["GAA", formatMetric(line.gaa, "2")]];
  return [["GP", line.gp], ["G", line.g], ["A", line.a], ["PTS", line.pts], ["+/-", signed(line.plus_minus)], ["TOI", clock(line.toi_gp)]];
}

export function BigLine({ line, goalie }) {
  return <dl className="pf-big">{headline(line, goalie).map(([k, v]) => <div key={k} className={k === (goalie ? "SV%" : "PTS") ? "is-key" : ""}><dt>{k}</dt><dd>{show(v)}</dd></div>)}</dl>;
}

function traditional(l, goalie) {
  if (goalie) return [["Shutouts", l.so], ["Shots faced", l.sa], ["Saves", l.saves], ["Goals allowed", l.ga], ["Time per game", clock(l.toi_gp)]];
  return [
    ["Points per game", l.ppgp?.toFixed(2)], ["Shots", l.sog], ["Shooting", l.sh_pct == null ? null : `${l.sh_pct}%`],
    ["Power-play points", l.ppp], ["Power-play goals", l.ppg], ["Shorthanded points", l.shp], ["Game winners", l.gwg],
    ["Hits", l.hit], ["Blocks", l.blk], ["Penalty minutes", l.pim], ["Takeaways", l.tk], ["Giveaways", l.gv],
    ["Power-play time", clock(l.pp_toi_gp)], ["Penalty-kill time", clock(l.pk_toi_gp)],
  ];
}

export function MetricBars({ metrics, word, only }) {
  const rows = only || metrics;
  return (
    <ul className="pf-bars">
      {rows.map((m) => {
        const [text, tone] = standing(m.pct);
        return (
          <li key={m.key} className={tone}>
            <span className="pf-bars__name"><b>{m.label}</b><small>{m.what}</small></span>
            <strong>{formatMetric(m.value, m.fmt)}</strong>
            <span className="pf-bars__track" aria-hidden="true">{m.pct != null ? <i style={{ width: `${m.pct}%` }} /> : null}</span>
            <span className="pf-bars__read">{m.pct == null ? "" : <><b>{text}</b><small>Better than {m.pct}% of {word}</small></>}</span>
          </li>
        );
      })}
    </ul>
  );
}

function SeasonPick({ data, onPick }) {
  const labels = [...new Map(data.options.map((o) => [o.year, o.label])).entries()];
  const stages = data.options.filter((o) => o.year === data.year).map((o) => o.scope);
  return (
    <div className="pf-pick">
      <select aria-label="Season" value={data.year} onChange={(e) => onPick(Number(e.target.value), data.scope)}>
        {labels.map(([y, l]) => <option key={y} value={y}>{l}</option>)}
      </select>
      {stages.length > 1 ? <Tabs label="Stage" value={data.scope} onChange={(s) => onPick(data.year, s)} items={[["regular", "Regular season"], ["playoffs", "Playoffs"]]} /> : null}
    </div>
  );
}

/** Totals beside analytics for one season. Used by the dossier and by free agency. */
export function PlayerStats({ playerId, revision, empty = "No NHL games in this franchise yet." }) {
  const [pick, setPick] = useState([0, ""]);
  useEffect(() => setPick([0, ""]), [playerId]);
  const { data, error } = usePlayerFile(playerId, pick[0], pick[1], revision);
  if (!data) return <p className="dk-none">{error || "Loading stats"}</p>;
  if (!data.line) return <p className="dk-none">{empty}</p>;
  const l = data.line;
  const small = l.gp < 10;
  return (
    <section className="pf-stats">
      <header className="pf-head">
        <h3>{data.scope === "playoffs" ? "Playoffs" : "Season"} {data.label}</h3>
        <SeasonPick data={data} onPick={(y, s) => setPick([y, s])} />
      </header>
      <BigLine line={l} goalie={data.goalie} />
      <div className="pf-cols">
        <div>
          <h4>Box score</h4>
          <dl className="pf-pairs">{traditional(l, data.goalie).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{show(v)}</dd></div>)}</dl>
        </div>
        <div>
          <h4>Analytics</h4>
          <p className="dk-soft">{small ? `Only ${l.gp} game${Number(l.gp) === 1 ? "" : "s"}, so these can still swing.` : `Ranked against ${data.peers} ${data.peer_word} who played enough.`}</p>
          <MetricBars metrics={data.metrics} word={data.peer_word} />
        </div>
      </div>
    </section>
  );
}

const isAhl = (r) => String(r?.league || r?.league_code || "").toUpperCase() === "AHL";
const num = (...xs) => { const v = xs.find((x) => x != null && x !== ""); return v == null ? null : Number(v); };

/** Real seasons, minor-league seasons and the seasons played here, as one list. */
export function careerRows(file, realSeasons = [], ahlSeasons = []) {
  const here = (file?.career || []).map((r) => ({ ...r, league: "NHL", here: true }));
  const covered = new Set(here.filter((r) => r.scope === "regular").map((r) => r.label));
  const real = realSeasons.filter((r) => !isAhl(r) && !covered.has(String(r.season || r.year)));
  const other = [...real, ...ahlSeasons].map((r) => ({
    label: String(r.season || r.year || ""), year: Number(String(r.season || r.year || "0").slice(0, 4)), scope: "regular",
    league: isAhl(r) ? "AHL" : String(r.league || "NHL"), club: r.team_abbrev || r.team || r.team_name || "",
    gp: num(r.gp, r.games_played), g: num(r.g, r.goals), a: num(r.a, r.assists), pts: num(r.pts, r.points), plus_minus: num(r.plus_minus, r.plusMinus),
    pim: num(r.pim), w: num(r.wins, r.w), l: num(r.losses, r.l), otl: num(r.otl), so: num(r.shutouts, r.so), sv_pct: num(r.sv_pct, r.svPct), gaa: num(r.gaa),
  })).filter((r) => r.gp > 0);
  const rank = (r) => (r.league === "NHL" ? 0 : 1) + (r.scope === "playoffs" ? 0.5 : 0);
  return [...here, ...other].sort((a, b) => b.year - a.year || rank(a) - rank(b));
}

const COLS = {
  skater: {
    totals: [["GP", (r) => r.gp], ["G", (r) => r.g], ["A", (r) => r.a], ["PTS", (r) => r.pts], ["+/-", (r) => signed(r.plus_minus)], ["PIM", (r) => r.pim], ["Shots", (r) => r.sog]],
    analytics: [["GP", (r) => r.gp], ["Pts per 60", (r) => r.p60?.toFixed(2)], ["Goals per 60", (r) => r.g60?.toFixed(2)], ["Expected goals", (r) => r.ixg?.toFixed(1)], ["Above expected", (r) => (r.gax == null ? null : signed(r.gax, 1))], ["Shot share", (r) => (r.cf_pct == null ? null : `${r.cf_pct}%`)], ["TOI", (r) => (r.toi_gp ? clock(r.toi_gp) : null)]],
  },
  goalie: {
    totals: [["GP", (r) => r.gp], ["W", (r) => r.w], ["L", (r) => r.l], ["OTL", (r) => r.otl], ["SV%", (r) => formatMetric(r.sv_pct, ".3")], ["GAA", (r) => formatMetric(r.gaa, "2")], ["SO", (r) => r.so]],
    analytics: [["GP", (r) => r.gp], ["Saved above avg", (r) => (r.gsaa == null ? null : signed(r.gsaa, 1))], ["Quality starts", (r) => (r.qs_pct == null ? null : `${r.qs_pct}%`)], ["Shots per 60", (r) => r.sa60?.toFixed(1)], ["Win rate", (r) => (r.win_pct == null ? null : `${r.win_pct}%`)]],
  },
};

function careerTotal(rows, goalie) {
  const nhl = rows.filter((r) => r.league === "NHL" && r.scope === "regular");
  const sum = (k) => nhl.reduce((n, r) => n + Number(r[k] || 0), 0);
  if (!nhl.length) return null;
  if (!goalie) return [["Seasons", new Set(nhl.map((r) => r.year)).size], ["GP", sum("gp")], ["G", sum("g")], ["A", sum("a")], ["PTS", sum("pts")]];
  const sv = nhl.reduce((n, r) => n + Number(r.sv_pct || 0) * r.gp, 0) / Math.max(1, sum("gp"));
  return [["Seasons", new Set(nhl.map((r) => r.year)).size], ["GP", sum("gp")], ["W", sum("w")], ["SO", sum("so")], ["SV%", formatMetric(sv, ".3")]];
}

export function CareerTable({ rows, goalie }) {
  const [stage, setStage] = useState("regular");
  const [view, setView] = useState("totals");
  const list = rows.filter((r) => r.scope === stage);
  const hasPlayoffs = rows.some((r) => r.scope === "playoffs");
  const cols = COLS[goalie ? "goalie" : "skater"][view];
  const hasDeep = list.some((r) => r.here);
  return (
    <section>
      <header className="pf-head">
        <h3>Season by season</h3>
        <div className="pf-pick">
          {hasPlayoffs ? <Tabs label="Stage" value={stage} onChange={setStage} items={[["regular", "Regular season"], ["playoffs", "Playoffs"]]} /> : null}
          {hasDeep ? <Tabs label="Columns" value={view} onChange={setView} items={[["totals", "Totals"], ["analytics", "Analytics"]]} /> : null}
        </div>
      </header>
      {view === "analytics" ? <p className="dk-soft">Analytics exist for seasons played in this franchise.</p> : null}
      <div className="dk-scroll">
        <table className="dk-table pf-career" aria-label="Season by season">
          <thead><tr><th>Season</th><th className="is-left">Club</th>{cols.map(([k]) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody>
            {list.map((r, i) => (
              <tr key={`${r.label}-${r.league}-${i}`} className={r.league === "NHL" ? "" : "is-minor"}>
                <td>{r.label}</td>
                <td className="is-left"><span className="pf-club">
                  {(r.clubs || []).map((c) => <TeamLogo key={c.id} team={c} />)}
                  {r.clubs ? r.clubs.map((c) => c.abbr).join(", ") : r.club}
                  {r.league !== "NHL" ? <em>{r.league}</em> : null}
                </span></td>
                {cols.map(([k, f]) => <td key={k}>{show(f(r))}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!list.length ? <p className="dk-none">No games at this stage.</p> : null}
    </section>
  );
}

const KIND = { moved: "New club", debut: "Debut", trade: "Trade", draft: "Draft", signing: "Signed", extension: "Extended", waivers: "Waivers", claim: "Claimed", callup: "Called up", senddown: "Sent down", release: "Released", buyout: "Bought out", rights: "Rights" };
const KIND_TONE = { moved: "is-trade", debut: "is-up", trade: "is-trade", signing: "is-sign", extension: "is-sign", callup: "is-up", senddown: "is-down", waivers: "is-down", release: "is-down", buyout: "is-down" };

export function Transactions({ playerId, revision, limit = 8, title = "Transaction history" }) {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState("");
  const [all, setAll] = useState(false);
  useEffect(() => {
    let live = true;
    setRows(null); setError(""); setAll(false);
    api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/transactions`)
      .then(({ data }) => live && setRows(data.transactions || []))
      .catch(() => live && setError("The transaction list did not load."));
    return () => { live = false; };
  }, [playerId, revision]);
  const visible = all ? rows : rows?.slice(0, limit);
  return (
    <section>
      <header className="pf-head"><h3>{title}</h3></header>
      {error ? <p className="dk-none">{error}</p> : null}
      {!rows && !error ? <p className="dk-none">Loading moves</p> : null}
      {rows && !rows.length ? <p className="dk-none">No trades, signings or call-ups yet.</p> : null}
      {visible?.length ? (
        <ol className="pf-moves">
          {visible.map((r, i) => (
            <li key={i}>
              <time>{longDate(r.date) || r.season || DASH}</time>
              <span className={`pf-kind ${KIND_TONE[r.kind] || ""}`}>{KIND[r.kind] || String(r.kind || "Move").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase())}</span>
              <span className="pf-moves__clubs">{r.from ? <><TeamLogo team={r.from} /><i aria-hidden="true">→</i></> : null}{r.to ? <TeamLogo team={r.to} /> : null}</span>
              <span className="pf-moves__text"><b>{r.title}</b>{r.detail ? <small>{r.detail}</small> : null}</span>
            </li>
          ))}
        </ol>
      ) : null}
      {rows?.length > limit && !all ? <button type="button" className="dk-btn" onClick={() => setAll(true)}>Show all {rows.length} moves</button> : null}
    </section>
  );
}

/** Hall of Fame chance, the next round numbers, letters and fights. */
export function CareerOutlook({ playerId, revision }) {
  const [state, setState] = useState({});
  useEffect(() => {
    let live = true;
    setState({});
    api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/outlook`)
      .then(({ data }) => live && setState({ data }))
      .catch(() => live && setState({ error: "The career outlook did not load." }));
    return () => { live = false; };
  }, [playerId, revision]);
  const d = state.data;
  if (!d?.hall) return <p className="dk-none">{state.error || "Loading career outlook"}</p>;
  const h = d.hall;
  const tone = h.path >= 60 ? "is-good" : h.path >= 12 ? "is-mid" : "is-low";
  const goal = Object.entries(h.finish).filter(([k]) => k !== "gp")[0];
  return (
    <section className="pf-hall">
      <header className="pf-head"><h3>Hall of Fame</h3><span className={`pf-hall__word ${tone}`}>{h.inducted ? "Inducted" : h.word}</span></header>
      <div className="pf-cols is-even">
        <div>
          <div className="pf-hall__odds">
            <strong className={tone}>{h.path}%</strong>
            <span><b>{h.inducted ? "In the Hall" : h.seasons_left ? "On the path he is on" : "On the ballot"}</b>
              <small>{h.seasons_left ? `${h.today}% if he stopped today. About ${h.seasons_left} season${h.seasons_left === 1 ? "" : "s"} left, finishing near ${goal[1].toLocaleString("en-US")} ${h.stat}.` : `${h.awards}, ${h.cups}.`}</small></span>
          </div>
          <span className="pf-hall__track" aria-hidden="true"><i className={tone} style={{ width: `${h.path}%` }} /><em style={{ left: `${h.today}%` }} /></span>
          <dl className="pf-pairs">
            <div><dt>Major awards</dt><dd>{parseInt(h.awards, 10) || 0}</dd></div>
            <div><dt>Stanley Cups</dt><dd>{parseInt(h.cups, 10) || 0}</dd></div>
            {d.captaincy.map((c, i) => <div key={i}><dt>Captain, {c.team}</dt><dd>{[c.from, c.to || "now"].filter(Boolean).join(" to ")}</dd></div>)}
            {!d.goalie || d.fights.total ? <div><dt>Fights</dt><dd>{d.fights.total ? `${d.fights.total} (${d.fights.won} won, ${d.fights.lost} lost)` : "None"}</dd></div> : null}
          </dl>
        </div>
        <div>
          <h4>Coming up</h4>
          {d.milestones.length ? <ul className="pf-miles">
            {d.milestones.map((m) => <li key={m.stat}><b>{m.target.toLocaleString("en-US")} {m.stat}</b>
              <span aria-hidden="true"><i style={{ width: `${Math.round((m.now / m.target) * 100)}%` }} /></span>
              <small>{m.left} to go{m.games ? `, about ${m.games} game${m.games === 1 ? "" : "s"}` : ""}</small></li>)}
          </ul> : <p className="dk-soft">No round numbers in reach.</p>}
          {d.fights.last.length ? <><h4>Last fights</h4><ul className="pf-miles is-plain">{d.fights.last.map((f, i) => <li key={i}><b>{f.against}</b><small>{f.result}, {longDate(f.date)}</small></li>)}</ul></> : null}
        </div>
      </div>
    </section>
  );
}

export function PlayerCareer({ playerId, player, revision, children }) {
  const { data, error } = usePlayerFile(playerId, 0, "", revision);
  const rows = useMemo(() => careerRows(data, player?.career_seasons || [], player?.ahl_seasons || (player?.career_seasons || []).filter(isAhl)), [data, player]);
  const goalie = String(player?.position || "").toUpperCase().startsWith("G");
  const total = careerTotal(rows, goalie);
  return (
    <div className="pf-careerview">
      {total ? <section><header className="pf-head"><h3>NHL career</h3></header><dl className="pf-big">{total.map(([k, v], i) => <div key={k} className={i === total.length - 1 ? "is-key" : ""}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></section> : null}
      {playerId ? <CareerOutlook playerId={playerId} revision={revision} /> : null}
      {rows.length ? <CareerTable rows={rows} goalie={goalie} /> : <p className="dk-none">{error || (data ? "No seasons played yet." : "Loading seasons")}</p>}
      <div className="pf-cols is-even">
        <Transactions playerId={playerId} revision={revision} />
        <div>{children}</div>
      </div>
    </div>
  );
}

/** The two or three things the numbers say loudest, good and bad. */
export function StandOut({ playerId, revision }) {
  const { data } = usePlayerFile(playerId, 0, "", revision);
  if (!data?.line) return null;
  const ranked = data.metrics.filter((m) => m.pct != null && !["hit60", "blk60"].includes(m.key)).sort((a, b) => b.pct - a.pct);
  const read = data.line.gp >= 5 && ranked.length >= 5;
  const best = ranked.slice(0, 3);
  const worst = ranked.slice(-2).reverse();
  return (
    <section>
      <header className="pf-head"><h3>{data.scope === "playoffs" ? "Playoffs" : "Season"} {data.label}</h3></header>
      <BigLine line={data.line} goalie={data.goalie} />
      {read ? <div className="pf-cols is-even pf-standout">
        <div><h4 className="is-good">Best at</h4><MetricBars only={best} word={data.peer_word} /></div>
        <div><h4 className="is-bad">Weakest at</h4><MetricBars only={worst} word={data.peer_word} /></div>
      </div> : null}
    </section>
  );
}
