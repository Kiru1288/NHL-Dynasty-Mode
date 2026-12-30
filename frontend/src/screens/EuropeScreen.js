import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { getEurope, getEuropePlayer, requestEuropeRelease } from "../services/franchiseService";
import { flagApiUrl } from "../utils/countryFlags";

/**
 * European leagues: KHL, SHL, Liiga, NL, DEL, Extraliga.
 * Standings, leaders, playoffs and champions per league; an NHL Watch list of
 * players you can (or soon can) sign; the transfer wire and who grew or slipped.
 * "Negotiate" hands the player to the Free Agency room.
 */

const WATCH_FILTERS = [
  { key: "sensation", label: "★ Sensation", count: "sensation" },
  { key: "signable", label: "Signable now", count: "signable" },
  { key: "outclause", label: "NHL out-clause", count: "outclause" },
  { key: "expiring", label: "Deal ends this year", count: "expiring" },
  { key: "breakouts", label: "Breakouts" },
  { key: "young", label: "Young upside" },
  { key: "ex_nhl", label: "Ex-NHL", count: "ex_nhl" },
  { key: "league", label: "This league only" },
  { key: "all", label: "Everyone" },
];

const LEADER_TABS = [
  { key: "points", label: "Points", unit: "PTS" },
  { key: "goals", label: "Goals", unit: "G" },
  { key: "defense", label: "Defence", unit: "PTS" },
  { key: "nhle", label: "NHL pace", unit: "NHLe/84" },
  { key: "goalies", label: "Goalies", unit: "SV%" },
];

const FA_FOCUS_KEY = "nhl_fa_focus_player";

function Flag({ code, country, size = 24 }) {
  const url = flagApiUrl(code || country, size * 2);
  if (!url) return <span className="eu-flag eu-flag--txt">{code}</span>;
  return <img className="eu-flag" src={url} alt={country || code} width={size} height={Math.round(size * 0.66)} loading="lazy" onError={(e) => { e.currentTarget.style.display = "none"; }} />;
}

function fmtSv(v) {
  if (v == null) return "—";
  return `.${String(Math.round(Number(v) * 1000)).padStart(3, "0")}`;
}

function statusTone(row) {
  if (row.signable) return "go";
  if (row.out_clause) return "soon";
  return "locked";
}

function seasonLine(row) {
  if (row.bucket === "G") {
    if (!row.gp) return "—";
    return `${row.gp} GP · ${fmtSv(row.sv)} · ${row.gaa ?? "—"} GAA`;
  }
  if (!row.gp) {
    const last = row.last_season;
    if (last && last.gp) return `Last year ${last.g}-${last.a}-${last.p} in ${last.gp} GP`;
    return "No games yet";
  }
  return `${row.g}-${row.a}-${row.p} in ${row.gp} GP`;
}

function Standings({ league }) {
  const table = league?.table || [];
  const threePt = league?.points === "3pt";
  return (
    <section className="eu-card eu-standings">
      <header className="eu-card__head">
        <h3>Standings</h3>
        <span>{threePt ? "3 pts a win · 2 OT win · 1 OT loss" : "2 pts a win · 1 OT loss"} · top {league?.playoff_teams} make the playoffs</span>
      </header>
      <div className="eu-table" role="table">
        <div className="eu-tr eu-tr--head" role="row">
          <span>#</span><span>Club</span><span>GP</span><span>W</span><span>OTW</span><span>OTL</span><span>L</span><span>GF-GA</span><span>Last 10</span><span>PTS</span>
        </div>
        {table.map((r) => (
          <div key={r.club} className={`eu-tr${r.playoff_line ? " is-cut" : ""}${r.rank <= (league?.playoff_teams || 8) ? " is-in" : ""}`} role="row">
            <span className="eu-rank">{r.rank}</span>
            <span className="eu-club"><b>{r.name}</b><small>{r.city}</small></span>
            <span>{r.gp}</span><span>{r.w}</span><span>{r.otw}</span><span>{r.otl}</span><span>{r.l}</span>
            <span className={r.gf - r.ga > 0 ? "is-pos" : r.gf - r.ga < 0 ? "is-neg" : ""}>{r.gf}-{r.ga}</span>
            <span className="eu-form">{String(r.last10 || "").split("").map((c, i) => <i key={i} className={`f-${c}`} />)}</span>
            <span className="eu-pts">{r.pts}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

function Leaders({ league, onOpen }) {
  const [tab, setTab] = useState("points");
  const def = LEADER_TABS.find((t) => t.key === tab) || LEADER_TABS[0];
  const rows = league?.leaders?.[tab] || [];
  return (
    <section className="eu-card eu-leaders">
      <header className="eu-card__head">
        <h3>Leaders</h3>
        <div className="eu-seg">
          {LEADER_TABS.map((t) => (
            <button key={t.key} type="button" className={t.key === tab ? "is-on" : ""} onClick={() => setTab(t.key)}>{t.label}</button>
          ))}
        </div>
      </header>
      {tab === "nhle" ? <p className="eu-hint">NHL pace: points per game times the league's NHL-equivalency factor ({league?.nhle}), over 84 games.</p> : null}
      <ol className="eu-lead">
        {rows.length ? rows.map((r, i) => (
          <li key={r.pid} className={i === 0 ? "is-top" : ""}>
            <b className="eu-lead__n">{i + 1}</b>
            <button type="button" className="eu-lead__who" onClick={() => r.in_europe && onOpen(r.pid)} disabled={!r.in_europe}>
              <strong>{r.name}</strong>
              <small>{r.pos} · {r.age} · {r.club} · {r.gp} GP{r.ovr ? ` · ${r.ovr} OVR` : ""}</small>
            </button>
            {r.signable ? <i className="eu-chip is-go">Signable</i> : !r.in_europe ? <i className="eu-chip">Left Europe</i> : null}
            <span className="eu-lead__v">{tab === "goalies" ? fmtSv(r.value) : r.value}<small>{def.unit}</small></span>
          </li>
        )) : <li className="eu-empty">No games played yet.</li>}
      </ol>
    </section>
  );
}

function PlayoffsAndHonours({ league }) {
  const po = league?.playoffs;
  const awards = league?.awards || {};
  const champs = league?.champions || [];
  const awardRows = [
    ["mvp", "Most points"], ["top_goals", "Top goal scorer"], ["best_d", "Best defenceman"], ["best_g", "Best goalie"],
  ].filter(([k]) => awards[k]);
  return (
    <section className="eu-card eu-honours">
      <header className="eu-card__head">
        <h3>{league?.trophy}</h3>
        <span>{po?.champion ? `${po.champion} are champions` : po ? `Playoffs · round ${po.rounds.length} of ${po.total_rounds}` : "Playoffs start when the regular season ends"}</span>
      </header>
      {po && po.rounds.length ? (
        <div className="eu-bracket">
          {po.rounds.map((rnd, ri) => (
            <div key={ri} className="eu-bracket__round">
              <em>{ri === po.total_rounds - 1 ? "Final" : ri === po.total_rounds - 2 ? "Semis" : `Round ${ri + 1}`}</em>
              {rnd.map((s, si) => (
                <div key={si} className="eu-series">
                  <span className={s.winner === s.high ? "is-w" : ""}>{s.high}<b>{s.high_wins}</b></span>
                  <span className={s.winner === s.low ? "is-w" : ""}>{s.low}<b>{s.low_wins}</b></span>
                </div>
              ))}
            </div>
          ))}
        </div>
      ) : null}
      {po?.champion ? <div className="eu-champ"><b>🏆</b><strong>{po.champion}</strong><span>{league?.trophy}</span></div> : null}
      {awardRows.length ? (
        <div className="eu-awards">
          {awardRows.map(([k, label]) => (
            <div key={k}><em>{label}</em><strong>{awards[k].name}</strong><small>{awards[k].club} · {awards[k].line}</small></div>
          ))}
        </div>
      ) : null}
      {champs.length ? (
        <div className="eu-champs">
          <em>Past champions</em>
          {champs.map((c) => <span key={c.season}><b>{c.season}-{String(c.season + 1).slice(-2)}</b>{c.name}<small>over {c.runner_up}</small></span>)}
        </div>
      ) : null}
    </section>
  );
}

function WatchList({ data, filter, setFilter, onOpen }) {
  const rows = data?.watch?.rows || [];
  const counts = data?.watch?.counts || {};
  const [pos, setPos] = useState("all");
  const shown = useMemo(() => rows.filter((r) => pos === "all" || r.bucket === pos), [rows, pos]);
  return (
    <section className="eu-card eu-watch">
      <header className="eu-card__head">
        <h3>NHL Watch</h3>
        <span>Who you can sign from Europe, and when. European free agents and expired deals can be signed any day; out-clauses run May 1 to Jun 30.</span>
      </header>
      <div className="eu-filters">
        {WATCH_FILTERS.map((f) => (
          <button key={f.key} type="button" className={f.key === filter ? "is-on" : ""} onClick={() => setFilter(f.key)}>
            {f.label}{f.count && counts[f.count] != null ? <b>{counts[f.count]}</b> : null}
          </button>
        ))}
        <span className="eu-filters__sep" />
        {["all", "F", "D", "G"].map((p) => (
          <button key={p} type="button" className={`is-pos${p === pos ? " is-on" : ""}`} onClick={() => setPos(p)}>{p === "all" ? "All" : p}</button>
        ))}
      </div>
      <div className="eu-wtable">
        <div className="eu-wr eu-wr--head"><span>Player</span><span>Club</span><span>OVR</span><span>POT</span><span>This season</span><span>NHL pace</span><span>Contract</span></div>
        {shown.length ? shown.map((r) => (
          <button key={r.pid} type="button" className={`eu-wr tone-${statusTone(r)}${r.sensation ? " is-sensation" : ""}`} onClick={() => onOpen(r.pid)}>
            <span className="eu-wr__who">
              <strong>{r.name}{r.sensation ? <i className="eu-chip is-star">★ Sensation</i> : r.breakout ? <i className="eu-chip is-hot">Breakout</i> : null}{r.ex_nhl ? <i className="eu-chip">Ex-NHL</i> : null}</strong>
              <small>{r.pos} · {r.age} · {r.nat || "—"}</small>
            </span>
            <span className="eu-wr__club"><b>{r.club}</b><small>{r.league_name}</small></span>
            <span className="eu-wr__num">{r.ovr}</span>
            <span className="eu-wr__num is-pot">{r.pot}</span>
            <span>{seasonLine(r)}{r.perf != null ? <i className={`eu-perf ${r.perf >= 0.25 ? "is-up" : r.perf <= -0.25 ? "is-down" : ""}`}>{r.perf >= 0.25 ? "▲ beating his OVR" : r.perf <= -0.25 ? "▼ below his OVR" : "on par"}</i> : null}</span>
            <span className="eu-wr__num">{r.nhle82 != null ? r.nhle82 : "—"}</span>
            <span className={`eu-status tone-${statusTone(r)}`}>{r.status}</span>
          </button>
        )) : <div className="eu-empty">Nobody fits this filter right now.</div>}
      </div>
    </section>
  );
}

function Wire({ data }) {
  const news = data?.news || [];
  const dev = data?.dev_report || [];
  return (
    <div className="eu-wire">
      <section className="eu-card">
        <header className="eu-card__head"><h3>Transfer wire</h3><span>Signings, departures, champions and retirements</span></header>
        <ul className="eu-news">
          {news.length ? news.map((n, i) => (
            <li key={i} className={`k-${n.kind}${n.yours ? " is-yours" : ""}`}>
              <em>{n.iso}</em><span>{n.text}</span>
            </li>
          )) : <li className="eu-empty">Quiet so far. News lands here as the season and the transfer windows play out.</li>}
        </ul>
      </section>
      <section className="eu-card">
        <header className="eu-card__head"><h3>Who grew, who slipped</h3><span>At season's end, production against his overall moves his rating</span></header>
        <ul className="eu-dev">
          {dev.length ? dev.map((d) => (
            <li key={d.pid} className={d.gain > 0 ? "is-up" : "is-down"}>
              <strong>{d.name}</strong>
              <small>{d.age} · {d.club} ({d.league}) · {d.line}</small>
              <b>{d.before} → {d.after}</b>
            </li>
          )) : <li className="eu-empty">Ratings move when the European seasons end in late April.</li>}
        </ul>
      </section>
    </div>
  );
}

function PlayerCard({ pid, onClose, onNegotiate }) {
  const [data, setData] = useState(null);
  const [release, setRelease] = useState(null);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    getEuropePlayer(pid).then((d) => { if (live) setData(d); }).catch(() => { if (live) setData({ ok: false, reason: "Couldn't load player" }); });
    return () => { live = false; };
  }, [pid, tick]);
  const askRelease = async () => {
    try {
      const r = await requestEuropeRelease(pid);
      setRelease(r);
      if (r?.released) setTick((n) => n + 1);
    } catch (e) {
      setRelease({ ok: false, reason: e?.response?.data?.detail || "The club didn't answer." });
    }
  };
  const p = data?.player;
  return (
    <div className="eu-modal" role="dialog" aria-modal="true" onClick={onClose}>
      <div className="eu-modal__card" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="eu-modal__x" onClick={onClose} aria-label="Close">✕</button>
        {!data ? <p className="eu-empty">Loading…</p> : !data.ok ? <p className="eu-empty">{data.reason}</p> : (
          <>
            <header className="eu-pc__head">
              <div className="eu-pc__nums"><b>{p.ovr}</b><small>OVR</small><b className="is-pot">{p.pot}</b><small>POT</small></div>
              <div className="eu-pc__id">
                <em>{p.pos} · {p.age} yrs · {p.nat || "—"}{p.ex_nhl ? " · Ex-NHL" : ""}</em>
                <h2>{p.name}</h2>
                <span>{p.club} · {p.league_name}{p.years_left ? ` · ${p.years_left} yr${p.years_left === 1 ? "" : "s"} left` : ""}{p.out_clause ? " · NHL out-clause" : ""}</span>
              </div>
            </header>
            {data.story ? <div className="eu-story"><b>★ European sensation</b><span>{data.story}</span></div> : null}
            <div className={`eu-status eu-status--big tone-${statusTone(p)}`}>{p.status}</div>
            <table className="eu-career">
              <thead><tr><th>Season</th><th>Club</th><th>GP</th>{p.bucket === "G" ? <><th>W</th><th>SV%</th><th>SO</th></> : <><th>G</th><th>A</th><th>P</th><th>+/-</th><th>NHL pace</th></>}</tr></thead>
              <tbody>
                {(data.lines || []).length ? data.lines.slice().reverse().map((l) => (
                  <tr key={`${l.season}-${l.club}`} className={l.current ? "is-cur" : ""}>
                    <td>{l.season}-{String(l.season + 1).slice(-2)}{l.current ? " ●" : ""}</td>
                    <td>{l.club} <small>{l.league}</small></td>
                    <td>{l.gp}</td>
                    {p.bucket === "G"
                      ? <><td>{l.w}</td><td>{l.sa ? fmtSv(1 - l.ga / l.sa) : "—"}</td><td>{l.so}</td></>
                      : <><td>{l.g}</td><td>{l.a}</td><td>{l.p}</td><td>{l.pm > 0 ? `+${l.pm}` : l.pm}</td><td>{l.nhle82 ?? "—"}</td></>}
                  </tr>
                )) : <tr><td colSpan={8} className="eu-empty">No European games on record yet.</td></tr>}
              </tbody>
            </table>
            {(data.development || []).length ? (
              <div className="eu-pc__dev">
                <em>Development</em>
                {data.development.map((d, i) => <span key={i} className={d.gain > 0 ? "is-up" : "is-down"}>{d.before} → {d.after} after {d.line}</span>)}
              </div>
            ) : null}
            <div className="eu-pc__acts">
              <button type="button" className="eu-btn is-go" disabled={!p.signable} onClick={() => onNegotiate(p)}>
                {p.signable ? "Negotiate in Free Agency →" : "Can't sign him yet"}
              </button>
              {!p.signable && p.years_left > 0 ? (
                <button type="button" className="eu-btn" onClick={askRelease} disabled={Boolean(release)}>
                  Ask {p.club} for a release
                </button>
              ) : null}
            </div>
            {release ? <p className={`eu-release ${release.released ? "is-yes" : "is-no"}`}>{release.reason}</p> : null}
          </>
        )}
      </div>
    </div>
  );
}

export default function EuropeScreen() {
  const { setScreen } = useGameUI();
  const [league, setLeague] = useState("KHL");
  const [view, setView] = useState("league");
  const [watch, setWatch] = useState("signable");
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);
  const [openPid, setOpenPid] = useState(null);

  useEffect(() => {
    let live = true;
    setLoading(true);
    getEurope(league, watch)
      .then((d) => { if (live) { setData(d); setErr(""); } })
      .catch((e) => { if (live) setErr(e?.response?.data?.detail || "Couldn't load the European leagues."); })
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [league, watch]);

  const negotiate = useCallback((p) => {
    try { window.sessionStorage.setItem(FA_FOCUS_KEY, String(p.player_id || p.pid)); } catch (_) { /* storage blocked */ }
    setScreen(SCREENS.FREE_AGENCY);
  }, [setScreen]);

  const L = data?.league;
  const meta = (data?.leagues || []).find((x) => x.code === league);
  return (
    <div className="eu-root">
      <header className="eu-top">
        <button type="button" className="eu-back" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
        <div className="eu-title">
          <h1>European Leagues</h1>
          <span>{data?.season_label || ""}{data?.phase?.label ? ` · ${data.phase.label}` : ""}</span>
        </div>
        <nav className="eu-views">
          {[["league", "Leagues"], ["watch", "NHL Watch"], ["wire", "Transfer wire"]].map(([k, label]) => (
            <button key={k} type="button" className={view === k ? "is-on" : ""} onClick={() => setView(k)}>
              {label}{k === "watch" && data?.watch?.counts?.signable ? <b>{data.watch.counts.signable}</b> : null}
            </button>
          ))}
        </nav>
        <DeskButton name="visits">Visit a player</DeskButton>
        <OfficeButton tabs={["country", "abroad", "school"]}>Your club abroad</OfficeButton>
      </header>

      <div className="eu-leaguebar">
        {(data?.leagues || []).map((x) => (
          <button key={x.code} type="button" className={`eu-lg${x.code === league ? " is-on" : ""}`} onClick={() => setLeague(x.code)}>
            <Flag code={x.flag} country={x.country} />
            <strong>{x.name}</strong>
            <small>{x.champion ? `🏆 ${x.champion}` : `${x.clubs} clubs`}</small>
          </button>
        ))}
      </div>

      {err ? <p className="eu-err">{err}</p> : null}
      {!data && loading ? <p className="eu-empty eu-loading">Loading Europe…</p> : null}

      {data && view === "league" && L ? (
        <main className="eu-main eu-main--league">
          <div className="eu-hero">
            <Flag code={L.flag} country={L.country} size={44} />
            <div>
              <em>{L.country} · {L.gp} games · NHL equivalency ×{L.nhle}</em>
              <h2>{L.full}</h2>
            </div>
            {meta?.champion ? <span className="eu-hero__champ">Reigning champion · <b>{meta.champion}</b></span> : null}
          </div>
          <Standings league={L} />
          <div className="eu-side">
            <Leaders league={L} onOpen={setOpenPid} />
            <PlayoffsAndHonours league={L} />
          </div>
        </main>
      ) : null}

      {data && view === "watch" ? (
        <main className="eu-main"><WatchList data={data} filter={watch} setFilter={setWatch} onOpen={setOpenPid} /></main>
      ) : null}

      {data && view === "wire" ? (
        <main className="eu-main"><Wire data={data} /></main>
      ) : null}

      {openPid ? <PlayerCard pid={openPid} onClose={() => setOpenPid(null)} onNegotiate={negotiate} /> : null}
    </div>
  );
}
