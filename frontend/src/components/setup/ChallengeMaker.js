import React, { useEffect, useMemo, useRef, useState } from "react";
import { getChallengeRosters } from "../../services/franchiseService";
import { Rating, TeamLogo } from "../kit";
import { HARD } from "./ChallengePicker";

/* Build a challenge: the club, its players, then the goal and the rules. */

const GOALS = [["playoffs", "Make the playoffs"], ["final4", "Reach the conference final"], ["first", "Finish first in the league"], ["points115", "Get 115 points"], ["cup", "Win the Cup"], ["youngcup", "Win the Cup with a young team"], ["repeat", "Win the Cup twice in a row"], ["cups3", "Win three Cups"], ["streak", "Make the playoffs every season"]];
const GROUPS = [["F", "Forwards", ["C", "W"]], ["D", "Defense", ["D"]], ["G", "Goalies", ["G"]]];
const SEAT = { C: "Center", W: "Winger", D: "Defenseman", G: "Goalie" };
const LEAST = { repeat: 2, cups3: 3 };
const EMPTY = { title: "", pitch: "", maker: "", club: "", goal: "cup", seasons: 3, rules: {}, out: [], in: [], edit: {}, made: [], picks: 0 };
const NEW_MAN = { n: "", p: "C", a: 25, o: 85, t: 90, h: 6, y: 3 };
const nth = (n) => `${n}${["th", "st", "nd", "rd"][(n % 100 - 20) % 10] || ["th", "st", "nd", "rd"][n % 100] || "th"}`;
const pay = (p) => (p.h > 0 ? `$${p.h.toFixed(1)}M` : "no cap hit");
const plain = (t) => String(t || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

function Stepper({ label, value, min, max, onChange, show }) {
  return (
    <div className="chm-step">
      <span>{label}</span>
      <button type="button" aria-label={`${label}: less`} disabled={value <= min} onClick={() => onChange(value - 1)}>-</button>
      <b aria-live="polite">{show ? show(value) : value}</b>
      <button type="button" aria-label={`${label}: more`} disabled={value >= max} onClick={() => onChange(value + 1)}>+</button>
    </div>
  );
}

function PlayerForm({ man, fresh, onSave, onCancel }) {
  const [m, setM] = useState(man);
  const field = (key, label, min, max, step = 1) => (
    <label>{label}<input type="number" min={min} max={max} step={step} value={m[key]} onChange={(e) => setM({ ...m, [key]: e.target.value })} /></label>
  );
  const save = (e) => {
    e.preventDefault();
    if (!m.n.trim()) return;
    const num = (v, lo, hi) => Math.max(lo, Math.min(hi, Number(v) || lo));
    const o = Math.round(num(m.o, 45, 99));
    onSave({ ...m, a: Math.round(num(m.a, 18, 45)), o, t: Math.max(o, Math.round(num(m.t, 45, 99))), h: Math.max(0, Math.min(20, Number(m.h) || 0)), y: Math.round(num(m.y, 1, 8)) });
  };
  return (
    <form className="chm-form" onSubmit={save} noValidate>
      <h4>{fresh ? "A new player" : m.n}</h4>
      {fresh ? (
        <>
          <label className="is-wide">Name<input autoFocus value={m.n} maxLength={32} required onChange={(e) => setM({ ...m, n: e.target.value })} /></label>
          <label>Position<select value={m.p} onChange={(e) => setM({ ...m, p: e.target.value })}>{Object.entries(SEAT).map(([k, t]) => <option key={k} value={k}>{t}</option>)}</select></label>
          {field("a", "Age", 18, 45)}
        </>
      ) : null}
      {field("o", "Overall", 45, 99)}
      {field("t", "Potential", 45, 99)}
      {field("h", "Cap hit ($M)", 0, 20, 0.1)}
      {field("y", "Years left", 1, 8)}
      <div><button type="submit" className="is-main">{fresh ? "Add player" : "Save"}</button><button type="button" onClick={onCancel}>Cancel</button></div>
    </form>
  );
}

export default function ChallengeMaker({ start, maker, act, onDone, countries = [] }) {
  const [d, setD] = useState(() => ({ ...EMPTY, maker, ...(start?.def || {}) }));
  const [book, setBook] = useState(null);
  const [look, setLook] = useState(null);
  const [err, setErr] = useState("");
  const [open, setOpen] = useState("");
  const [find, setFind] = useState("");
  const [busy, setBusy] = useState(false);
  const turn = useRef(0);
  const put = (patch) => { setErr(""); setD((x) => ({ ...x, ...patch })); };
  const rule = (key, v) => { const rules = { ...d.rules }; if (v) rules[key] = v; else delete rules[key]; put({ rules }); };

  useEffect(() => { getChallengeRosters().then(setBook).catch(() => setErr("The rosters did not load. Is the game server running?")); }, []);
  useEffect(() => { if (maker) setD((x) => (x.maker ? x : { ...x, maker })); }, [maker]);

  const { club, goal, seasons, rules, out, in: came, edit, made, picks } = d;
  useEffect(() => {
    if (!club) { setLook(null); return undefined; }
    const my = ++turn.current;
    const t = setTimeout(async () => {
      const res = await act({ do: "check", challenge: { club, goal, seasons, rules, out, in: came, edit, made, picks } });
      if (my !== turn.current) return;
      if (res.error) setErr(res.error); else setLook(res.check);
    }, 150);
    return () => clearTimeout(t);
  }, [act, club, goal, seasons, rules, out, came, edit, made, picks]);

  const all = useMemo(() => (book?.clubs || []).flatMap((c) => c.players.map((p) => ({ ...p, club: c.abbr }))), [book]);
  const rows = look?.rows || [];
  const here = new Set(rows.map((p) => p.id));
  const hits = plain(find).length > 1 ? all.filter((p) => !here.has(p.id) && plain(p.n).includes(plain(find))).sort((a, b) => b.o - a.o).slice(0, 7) : [];
  const own = (id) => all.some((p) => p.id === id && p.club === club && !p.farm);

  const setClub = (abbr) => put({ club: abbr, out: [], in: [], edit: {} });
  const add = (p) => { setFind(""); put(out.some((x) => x.id === p.id) ? { out: out.filter((x) => x.id !== p.id) } : { in: [...came, { id: p.id, n: p.n }] }); };
  const drop = (p) => {
    setOpen("");
    if (p.made) return put({ made: made.filter((_, i) => `made${i}` !== p.id) });
    const { [p.id]: _gone, ...rest } = edit;
    return put({ edit: rest, in: came.filter((x) => x.id !== p.id), out: own(p.id) ? [...out, { id: p.id, n: p.n }] : out });
  };
  const change = (p, m) => {
    setOpen("");
    if (p.made) return put({ made: made.map((x, i) => (`made${i}` === p.id ? { n: m.n, p: m.p, a: m.a, o: m.o, t: m.t, h: m.h, y: m.y } : x)) });
    return put({ edit: { ...edit, [p.id]: { n: p.n, o: m.o, t: m.t, h: m.h, y: m.y } } });
  };
  const stop = !club ? "Pick a club first." : look?.problems?.[0] || (d.title.trim().length < 3 ? "Give the challenge a name." : "");
  const save = async () => {
    setBusy(true);
    const res = await act({ do: "save", challenge: d, old: start?.id || "" });
    setBusy(false);
    if (res.error) setErr(res.error); else onDone(res.done.id);
  };

  return (
    <div className="chm">
      <div className="chm-box is-clubs">
        <h3>1. Pick the club</h3>
        <div className="chm-clubs">
          {(book?.clubs || []).map((c) => (
            <button key={c.abbr} type="button" className={c.abbr === club ? "is-on" : ""} aria-pressed={c.abbr === club} aria-label={c.name} title={c.name} onClick={() => setClub(c.abbr)}><TeamLogo team={c.abbr} /></button>
          ))}
        </div>
      </div>
      <section className="chm-main">
        <div className="chm-box">
          <h3>2. Build the roster</h3>
          {!club ? <p className="chm-hint">Pick a club and its players show up here. Then swap them, change them or invent new ones.</p> : (
            <>
              <dl className="chm-look">
                <div><dt>Strength</dt><dd>{look ? `${look.power}, ${nth(look.rank)} of 32` : "..."}</dd></div>
                <div className={look && look.pay > look.cap ? "is-bad" : ""}><dt>Payroll</dt><dd>{look ? `$${look.pay.toFixed(1)}M of $${look.cap.toFixed(1)}M` : "..."}</dd></div>
                <div className={look && look.count > 23 ? "is-bad" : ""}><dt>Players</dt><dd>{look ? `${look.count} of 23` : "..."}</dd></div>
                <div><dt>Difficulty</dt><dd>{look ? HARD[look.stars] : "..."}</dd></div>
              </dl>
              <div className="chm-find">
                <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="Add a player: type a name" aria-label="Add a player by name" autoComplete="off" />
                <button type="button" onClick={() => setOpen(open === "new" ? "" : "new")}>Invent a player</button>
              </div>
              {hits.length ? <ul className="chm-hits">{hits.map((p) => <li key={p.id}><button type="button" onClick={() => add(p)}><TeamLogo team={p.club} /><b>{p.n}</b><small>{SEAT[p.p]}, {p.a}, {pay(p)}</small><Rating ovr={p.o} pot={p.t} /><em>Add</em></button></li>)}</ul>
                : plain(find).length > 1 ? <p className="chm-hint">Nobody by that name.</p> : null}
              {open === "new" ? <PlayerForm fresh man={NEW_MAN} onCancel={() => setOpen("")} onSave={(m) => { setOpen(""); put({ made: [...made, m] }); }} /> : null}
              {GROUPS.map(([key, text, seats]) => {
                const men = rows.filter((p) => seats.includes(p.p)).sort((a, b) => b.o - a.o);
                return (
                  <div key={key} className="chm-group">
                    <h4>{text}<span>{men.length}</span></h4>
                    {men.map((p) => (
                      <React.Fragment key={p.id}>
                        <div className={`chm-man${p.made || edit[p.id] || !own(p.id) ? " is-new" : ""}`}>
                          <span><b>{p.n}</b><small>{SEAT[p.p]}, {p.a}, {pay(p)} for {p.y} year{p.y === 1 ? "" : "s"}</small></span>
                          <Rating ovr={p.o} pot={p.t} />
                          <button type="button" aria-label={`Change ${p.n}`} onClick={() => setOpen(open === p.id ? "" : p.id)}>Change</button>
                          <button type="button" aria-label={`Remove ${p.n}`} onClick={() => drop(p)}>Remove</button>
                        </div>
                        {open === p.id ? <PlayerForm man={p} onCancel={() => setOpen("")} onSave={(m) => change(p, m)} /> : null}
                      </React.Fragment>
                    ))}
                  </div>
                );
              })}
              {out.length ? <div className="chm-group"><h4>Gone<span>{out.length}</span></h4>{out.map((p) => <div key={p.id} className="chm-man is-out"><span><b>{p.n}</b></span><button type="button" onClick={() => put({ out: out.filter((x) => x.id !== p.id) })}>Bring back</button></div>)}</div> : null}
            </>
          )}
        </div>
      </section>

      <section className="chm-side">
        <div className="chm-box">
          <h3>3. Set the goal</h3>
          <div className="chm-picks">
            {GOALS.map(([key, text]) => <button key={key} type="button" className={goal === key ? "is-on" : ""} aria-pressed={goal === key} onClick={() => put({ goal: key, seasons: Math.max(LEAST[key] || 1, seasons) })}>{text}</button>)}
          </div>
          <Stepper label="Seasons to do it" value={seasons} min={LEAST[goal] || 1} max={10} onChange={(n) => put({ seasons: n })} />
        </div>
        <div className="chm-box">
          <h3>4. House rules</h3>
          <div className="chm-picks">
            <button type="button" className={rules.no_trades ? "is-on" : ""} aria-pressed={Boolean(rules.no_trades)} onClick={() => rule("no_trades", !rules.no_trades)}>No trades</button>
            <button type="button" className={rules.no_signings ? "is-on" : ""} aria-pressed={Boolean(rules.no_signings)} onClick={() => rule("no_signings", !rules.no_signings)}>No signings or waiver claims</button>
            <button type="button" className={rules.no_picks ? "is-on" : ""} aria-pressed={Boolean(rules.no_picks)} onClick={() => rule("no_picks", !rules.no_picks)}>Picks and prospects stay</button>
            <button type="button" className={rules.no_division ? "is-on" : ""} aria-pressed={Boolean(rules.no_division)} onClick={() => rule("no_division", !rules.no_division)}>No trades in the division</button>
          </div>
          {rules.no_trades ? null : <Stepper label="Trades a season" value={rules.max_trades || 10} min={1} max={10} onChange={(n) => rule("max_trades", n > 9 ? 0 : n)} show={(n) => (n > 9 ? "No limit" : n)} />}
          {rules.no_signings ? null : <Stepper label="Signings a season" value={rules.max_new || 10} min={1} max={10} onChange={(n) => rule("max_new", n > 9 ? 0 : n)} show={(n) => (n > 9 ? "No limit" : n)} />}
          <Stepper label="Longest contract" value={rules.max_years || 8} min={1} max={8} onChange={(n) => rule("max_years", n > 7 ? 0 : n)} show={(n) => (n > 7 ? "Any" : `${n} year${n === 1 ? "" : "s"}`)} />
          <Stepper label="Biggest contract" value={rules.max_aav || 15} min={2} max={15} onChange={(n) => rule("max_aav", n > 14 ? 0 : n)} show={(n) => (n > 14 ? "Any" : `$${n}M a year`)} />
          <Stepper label="Best new player" value={rules.max_ovr || 96} min={70} max={96} onChange={(n) => rule("max_ovr", n > 95 ? 0 : n)} show={(n) => (n > 95 ? "Anyone" : `${n} overall`)} />
          <Stepper label="Youngest new player" value={rules.min_age || 20} min={20} max={36} onChange={(n) => rule("min_age", n < 21 ? 0 : n)} show={(n) => (n < 21 ? "Any age" : n)} />
          <Stepper label="Oldest new player" value={rules.max_age || 41} min={20} max={41} onChange={(n) => rule("max_age", n > 40 ? 0 : n)} show={(n) => (n > 40 ? "Any age" : n)} />
          <Stepper label="Payroll limit" value={Math.round((rules.budget || 1) * 20)} min={14} max={20} onChange={(n) => rule("budget", n >= 20 ? 0 : n / 20)} show={(n) => (n >= 20 ? "Full cap" : `${n * 5}% of cap`)} />
          <label className="chm-land">New players come from
            <select value={rules.country || ""} onChange={(e) => rule("country", e.target.value)}><option value="">Anywhere</option>{countries.map((x) => <option key={x} value={x}>{x}</option>)}</select>
          </label>
          <Stepper label="Years without top picks" value={picks} min={0} max={3} onChange={(n) => put({ picks: n })} show={(n) => n || "None"} />
        </div>
        <div className="chm-box">
          <h3>5. Name it</h3>
          <label>Name<input value={d.title} maxLength={40} onChange={(e) => put({ title: e.target.value })} placeholder="What is it called?" /></label>
          <label>The story, in a line or two<textarea value={d.pitch} maxLength={160} rows={3} onChange={(e) => put({ pitch: e.target.value })} placeholder="Why is this hard?" /></label>
          <label>Your nickname<input value={d.maker} maxLength={24} onChange={(e) => put({ maker: e.target.value })} placeholder="Shown to anyone you send it to" /></label>
        </div>
      </section>

      <footer className="chm-foot">
        <p role="status" className={err ? "is-bad" : ""}>{err || stop || "Ready. Save it, then copy the code and send it to anyone."}</p>
        <button type="button" className="chr-play" disabled={Boolean(stop) || busy} onClick={save}>{busy ? "Saving..." : "Save the challenge"}</button>
      </footer>
    </div>
  );
}
