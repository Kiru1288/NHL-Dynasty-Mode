import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getFranchiseAdvanceProgress, stopFranchiseAdvance } from "../services/franchiseService";
import { getTeamLogoSrc } from "../utils/teamLogos";
import "./SimProgress.css";

const ISO = /^\d{4}-\d{2}-\d{2}$/;
const asDate = (iso) => (ISO.test(String(iso || "").slice(0, 10)) ? new Date(`${String(iso).slice(0, 10)}T12:00:00`) : null);
const fmt = (iso, opts) => asDate(iso)?.toLocaleDateString(undefined, opts) || "";
const daysBetween = (a, b) => {
  const x = asDate(a);
  const y = asDate(b);
  return x && y ? Math.round((y - x) / 86400000) : null;
};
const ordinal = (n) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"}`;

/** What the server is busy with, said the way a GM would say it. */
const PHASE = {
  Games: "Playing tonight's games",
  "Player development": "Updating player ratings",
  "Junior & minor leagues": "Playing junior and AHL games",
  Scouting: "Updating scouting reports",
  "Prospect stats": "Updating prospect stats",
  Storylines: "Writing the news",
  "Trade demands": "GMs are on the phone",
  "Roster checks": "Checking rosters",
  "League wrap-up": "Wrapping up the league's day",
};

function Logo({ abbr, name }) {
  const src = getTeamLogoSrc({ abbreviation: abbr, abbr, name });
  return src ? <img src={src} alt="" /> : <em>{abbr}</em>;
}

function NewsRow({ row }) {
  const when = fmt(row.iso, { month: "short", day: "numeric" });
  if (row.kind === "trade") {
    const names = (row.players || []).filter(Boolean);
    return (
      <li className={`smp-news__row is-trade${row.mine ? " is-mine" : ""}`}>
        <span className="smp-news__logos">{(row.teams || []).slice(0, 2).map((t) => <Logo key={t} abbr={t} />)}</span>
        <span className="smp-news__text"><b>{names.length ? names.join(", ") : "Draft picks"}</b><small>{(row.teams || []).join(" and ")} trade{row.pieces > names.length ? `, ${row.pieces} pieces` : ""}</small></span>
        <time>{when}</time>
      </li>
    );
  }
  if (row.kind === "injury") {
    return (
      <li className="smp-news__row is-injury">
        <span className="smp-news__tag">Hurt</span>
        <span className="smp-news__text"><b>{row.text}</b><small>{row.games ? `Out ${row.games} ${row.games === 1 ? "game" : "games"}` : "Day to day"}</small></span>
        <time>{when}</time>
      </li>
    );
  }
  return (
    <li className="smp-news__row is-date">
      <span className="smp-news__tag">Date</span>
      <span className="smp-news__text"><b>{row.text}</b></span>
      <time>{when}</time>
    </li>
  );
}

/** Full-screen sim progress: today's date, where the season is, and what just happened. */
export default function SimProgress({ label = "Simulating league day…", canStop = false, stopReason = "" }) {
  const [p, setP] = useState(null);
  const [asked, setAsked] = useState(false);
  const [lost, setLost] = useState(false);
  const misses = useRef(0);
  const stopping = asked || Boolean(stopReason) || Boolean(p?.stop_requested);

  useEffect(() => {
    if (!canStop) return undefined;
    let alive = true;
    let timer = 0;
    const tick = async () => {
      const next = await getFranchiseAdvanceProgress();
      if (!alive) return;
      if (next?.unreachable) {
        misses.current += 1;
        if (misses.current >= 6) setLost(true);
      } else {
        misses.current = 0;
        setLost(false);
        if (next && (next.active || next.finalizing)) setP(next);
      }
      // One request at a time: a slow answer never stacks up more behind it.
      timer = window.setTimeout(tick, 450);
    };
    tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [canStop]);

  const stop = useCallback(() => {
    setAsked(true);
    stopFranchiseAdvance();
  }, []);

  const iso = String(p?.iso || p?.start_iso || "");
  const start = String(p?.start_iso || "");
  const end = String(p?.target_iso || p?.end_iso || "");
  const total = Number(p?.total) || 0;
  const done = Number(p?.done) || 0;
  const isSeason = p?.mode === "season";
  // Dates decide the bar, so it agrees with the calendar. Short sims count their days.
  const pct = useMemo(() => {
    const span = daysBetween(start, end);
    const at = daysBetween(start, iso);
    if ((isSeason || p?.target_iso) && span > 0 && at != null) return Math.max(0, Math.min(100, (at / span) * 100));
    return total > 0 ? Math.max(0, Math.min(100, (done / total) * 100)) : 0;
  }, [start, end, iso, isSeason, p?.target_iso, total, done]);

  const lastIso = useMemo(() => {
    if (isSeason || p?.target_iso) return end;
    const d = asDate(start);
    if (!d || !total) return end;
    d.setDate(d.getDate() + total);
    return d.toISOString().slice(0, 10);
  }, [isSeason, p?.target_iso, end, start, total]);

  const flags = useMemo(() => {
    const span = daysBetween(start, lastIso);
    if (!(span > 0)) return [];
    let edge = -100;
    return (p?.marks || [])
      .map((m) => ({ ...m, at: (daysBetween(start, m.iso) / span) * 100 }))
      .filter((m) => m.at >= 0 && m.at <= 100)
      .map((m) => {
        const roomy = m.at - edge >= 11;
        if (roomy) edge = m.at;
        return { ...m, roomy, passed: m.iso <= iso };
      });
  }, [p?.marks, start, lastIso, iso]);

  const next = (p?.marks || []).find((m) => m.iso > iso);
  const away = next ? daysBetween(iso, next.iso) : null;
  const feed = p?.feed || [];
  const games = feed.filter((r) => r.kind === "game").slice(-8).reverse();
  const news = feed.filter((r) => r.kind !== "game").slice(-6).reverse();
  const rec = p?.record || {};
  const run = p?.run || {};
  const finalizing = Boolean(p && !p.active && p.finalizing);

  let doing = PHASE[p?.phase] || "Getting the league ready";
  if (finalizing) doing = "Saving your results";
  if (stopping) doing = stopReason || "Stopping. Finishing this one day so nothing is lost";
  if (lost) doing = "Lost contact with the game server. Still trying";

  if (!canStop) {
    return (
      <div className="smp-shade is-short" role="status" aria-live="polite" aria-busy="true">
        <div className="smp-mini"><i aria-hidden="true" /><b>{label}</b></div>
      </div>
    );
  }

  return (
    <div className="smp-shade" role="dialog" aria-modal="true" aria-label={label} aria-busy="true">
      <section className="smp">
        <header className="smp-head">
          <div className="smp-leaf" aria-label={fmt(iso, { weekday: "long", month: "long", day: "numeric", year: "numeric" })}>
            <span>{fmt(iso, { month: "short" }) || "…"} {fmt(iso, { year: "numeric" })}</span>
            <b>{asDate(iso)?.getDate() || "–"}</b>
            <small>{fmt(iso, { weekday: "long" })}</small>
          </div>
          <div className="smp-now">
            <h1>{label.replace(/…$/, "")}</h1>
            <p role="status" aria-live="polite" className={stopping || lost ? "is-loud" : ""}>{doing}</p>
          </div>
          <button type="button" className="smp-stop" onClick={stop} disabled={stopping || finalizing}>{stopping ? "Stopping" : "Stop"}</button>
        </header>

        <div className="smp-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
          <div className="smp-track__flags" aria-hidden="true">
            {flags.map((m) => (
              <span key={m.type} className={`${m.passed ? "is-passed" : ""}${m.type === "trade_deadline" ? " is-key" : ""}${m.at > 95 ? " is-end" : m.at < 5 ? " is-start" : ""}`} style={{ left: `${m.at}%` }}><i />{m.roomy ? <b>{m.label}</b> : null}</span>
            ))}
          </div>
          <div className="smp-track__rail"><div style={{ width: `${finalizing ? Math.max(pct, 2) : pct}%` }} /></div>
          <div className="smp-track__ends"><span>{fmt(start, { month: "short", day: "numeric" })}</span><span>{fmt(lastIso, { month: "short", day: "numeric" })}</span></div>
        </div>

        <dl className="smp-facts">
          <div><dt>Your record</dt><dd>{rec.gp != null ? `${rec.w}-${rec.l}-${rec.otl}` : "–"}</dd><small>{rec.gp ? `${rec.pts} points, ${ordinal(rec.conf_rank)} in conference` : "Season hasn't started"}</small></div>
          <div><dt>This sim</dt><dd>{`${run.w || 0}-${run.l || 0}-${run.otl || 0}`}</dd><small>{run.gf || run.ga ? `${run.gf} goals for, ${run.ga} against` : "No games yet"}</small></div>
          <div><dt>Next up</dt><dd>{next ? next.label : "–"}</dd><small>{next ? (away === 0 ? "Today" : `In ${away} ${away === 1 ? "day" : "days"}`) : ""}</small></div>
          <div><dt>League trades</dt><dd>{p?.trades_made || 0}</dd><small>{p?.games_played ? `${p.games_played} league games played` : ""}</small></div>
        </dl>

        <div className="smp-cols">
          <section>
            <h2>Your games</h2>
            {games.length ? (
              <ol className="smp-games">
                {games.map((g) => (
                  <li key={g.n} className={`is-${g.result.toLowerCase()}`}>
                    <Logo abbr={g.opp} name={g.opp_name} />
                    <b>{g.result}</b>
                    <strong>{g.gf}-{g.ga}{g.extra ? ` ${g.extra}` : ""}</strong>
                    <small>{g.home ? "vs" : "at"} {g.opp}</small>
                  </li>
                ))}
              </ol>
            ) : <p className="smp-none">Results land here as you play.</p>}
          </section>
          <section>
            <h2>League news</h2>
            {news.length ? <ul className="smp-news">{news.map((r) => <NewsRow key={r.n} row={r} />)}</ul> : <p className="smp-none">Trades, injuries and big dates land here.</p>}
          </section>
        </div>
      </section>
    </div>
  );
}
