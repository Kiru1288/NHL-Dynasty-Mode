import React, { useEffect, useState } from "react";
import { getFranchiseSystems, getSystemOption, setFranchiseSystem } from "../../../services/franchiseService";

/**
 * Systems page: pick a situation on the left, pick how you play it on the right.
 * Match scores and projected results stay off the screen so the choice is the GM's.
 * Backend: services/systems_service.py, engine: systems/tactics.py + playbook.py.
 */

const ABOUT = {
  forecheck: "How you chase the puck in their end.",
  neutral: "How you defend between the blue lines.",
  dzone: "How you defend in your own end.",
  breakout: "How you get the puck out of your end.",
  entry: "How you bring the puck into their end.",
  ozone: "How you attack once you're set up.",
  dactivation: "How often your defence joins the attack.",
  shots: "When your players shoot.",
  physical: "How hard you hit.",
  tempo: "How fast you play.",
  pp: "How you move the puck a man up.",
  pk: "How you defend a man short.",
};
// The formation is a separate setting on the special-teams pages.
const FORMATIONS = {
  pp: { page: "pp", title: "Power play", store: "power_play", field: "setup", names: { umbrella: "Umbrella", one_three_one: "1-3-1", overload: "Overload", net_front: "Net-front" } },
  pk: { page: "pk", title: "Penalty kill", store: "penalty_kill", field: "system", names: { box: "Box", diamond: "Diamond", aggressive: "Aggressive", wedge: "Wedge +1" } },
};
const STAT_ROWS = [
  ["gf", "Goals for"], ["ga", "Goals against"], ["sog", "Shots"], ["cf_pct", "Shot share %"], ["xgf_pct", "Chance share %"],
  ["hits", "Hits"], ["blk", "Blocks"], ["pim", "Penalty minutes"], ["ppg", "Power-play goals"],
];
const LOWER_BETTER = new Set(["ga", "pim"]);
const tone = (n) => (n >= 85 ? "is-good" : n < 65 ? "is-bad" : "");

function PlayerSkills({ title, players, learnMax }) {
  if (!players.length) return null;
  const skills = (players.find((p) => p.skills?.length)?.skills || []).map((s) => ({ key: s.key, label: s.label }));
  return <table className="stb-table">
    <thead><tr><th>{title}</th><th className="is-num">OVR</th>{skills.map((s) => <th key={s.key} className="is-num">{s.label}</th>)}<th className="is-num">Learned</th></tr></thead>
    <tbody>{players.map((p) => <tr key={p.id}>
      <th scope="row">{p.name}</th>
      <td className="is-num" data-l="OVR">{Math.round(Number(p.ovr) || 0)}</td>
      {skills.map((s) => { const v = p.skills?.find((x) => x.key === s.key)?.rating; return <td key={s.key} data-l={s.label} className={`is-num ${v == null ? "" : tone(v)}`}>{v == null ? "—" : Math.round(v)}</td>; })}
      <td className="is-num" data-l="Learned">{Math.round(((Number(p.learned) || 0) / learnMax) * 100)}%</td>
    </tr>)}</tbody>
  </table>;
}

export default function SystemsPanel({ onJump, specialTeams }) {
  const [data, setData] = useState(null);
  const [catKey, setCatKey] = useState("");
  const [preview, setPreview] = useState("");
  const [detail, setDetail] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    getFranchiseSystems()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e?.message || "Couldn't load systems."));
    return () => { live = false; };
  }, []);

  const cats = data?.categories || [];
  const c = cats.find((x) => x.key === catKey) || cats[0] || null;
  const opts = c?.options || [];
  const shown = opts.find((o) => o.key === preview) || opts.find((o) => o.key === c?.selected) || null;

  useEffect(() => {
    if (!c || !shown) return undefined;
    let live = true;
    setDetail(null);
    getSystemOption(c.key, shown.key)
      .then((d) => live && setDetail(d))
      .catch(() => live && setDetail({ ok: false }));
    return () => { live = false; };
  }, [c?.key, shown?.key, data]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!data) return <div className="stb-card"><p>{error || "Loading your systems…"}</p></div>;

  const use = async (option) => {
    setBusy(option.key);
    setError("");
    try {
      setData(await setFranchiseSystem(c.key, option.key));
      setPreview("");
    } catch (e) {
      setError(e?.message || "Couldn't change the system.");
    } finally {
      setBusy("");
    }
  };

  const learnMax = Number(data.learn_max) || 8;
  const players = detail?.ok ? detail.yours || [] : [];
  const others = (detail?.usage?.clubs || []).filter((x) => !x.user).map((x) => x.abbr || x.name);
  const formation = FORMATIONS[c?.key];
  const formationName = formation ? formation.names[specialTeams?.[formation.store]?.strategy?.[formation.field]] : "";
  const sw = data.impact?.since_switch?.[c?.key];
  const season = data.impact?.season;
  const list = (title, rows) => (rows.length ? <div key={title}>
    <h2>{title}</h2>
    {rows.map((x) => <button key={x.key} type="button" aria-pressed={x.key === c?.key} className={x.key === c?.key ? "is-on" : ""} onClick={() => { setCatKey(x.key); setPreview(""); }}>
      <strong>{x.label}</strong><span>{x.options.find((o) => o.key === x.selected)?.label || "Default"}</span>
    </button>)}
  </div> : null);

  return <div className="stb-systems">
    <nav className="stb-list" aria-label="Situations">
      {list("5-on-5", cats.filter((x) => x.strength === "EV"))}
      {list("Special teams", cats.filter((x) => x.strength !== "EV"))}
    </nav>
    <div className="stb-main">
      <section className="stb-card">
        <div className="stb-lead">
          <h2>{c?.label}</h2>
          <p>{ABOUT[c?.key] || ""} Changes apply right away.</p>
          {formation ? <p>Your {formation.title.toLowerCase()} formation is a separate choice: <b>{formationName || "not set"}</b>. <button type="button" className="stb-act" onClick={() => onJump?.(formation.page)}>{formationName ? "Change it" : "Set it"}</button></p> : null}
          {error ? <p className="is-bad">{error}</p> : null}
        </div>
        <div className="stb-options">
          {opts.map((o) => {
            const running = o.key === c.selected;
            const learned = Math.round(((Number(o.learned) || 0) / learnMax) * 100);
            return <article key={o.key} className={`stb-option${running ? " is-run" : ""}`}>
              <h3>{o.label}</h3>
              <p>{o.blurb}</p>
              <dl>
                {(o.skills_f || []).length ? <div><dt>Forwards need</dt><dd>{o.skills_f.slice(0, 3).join(", ")}</dd></div> : null}
                {(o.skills_d || []).length ? <div><dt>Defence needs</dt><dd>{o.skills_d.slice(0, 3).join(", ")}</dd></div> : null}
              </dl>
              <footer>
                {running ? <strong>You use this{learned ? ` · ${learned}% learned` : ""}</strong>
                  : <button type="button" className="stb-act is-go" disabled={Boolean(busy)} onClick={() => use(o)}>{busy === o.key ? "Switching…" : "Use this"}</button>}
                {shown?.key !== o.key ? <button type="button" className="stb-act" onClick={() => setPreview(o.key)}>Check my players</button> : null}
              </footer>
            </article>;
          })}
        </div>
      </section>

      <section className="stb-sheet">
        <header>
          <h2>Your players in {shown?.label}</h2>
          <span>{detail == null ? "Reading your roster…" : others.length ? `Also used by ${others.slice(0, 8).join(", ")}${others.length > 8 ? ` and ${others.length - 8} more` : ""}` : detail.ok ? "No other club uses it" : "Player ratings didn't load."}</span>
        </header>
        <div className="stb-pair">
          <PlayerSkills title="Forwards" players={players.filter((p) => p.pos !== "D")} learnMax={learnMax} />
          <PlayerSkills title="Defence" players={players.filter((p) => p.pos === "D")} learnMax={learnMax} />
        </div>
        <p className="stb-hint">Players learn a system by playing in it, over about 30 games.</p>
      </section>

      {sw || season ? <section className="stb-sheet">
        <header>
          <h2>{sw ? `Since you switched to ${opts.find((o) => o.key === sw.option)?.label || sw.option}` : "Your season so far"}</h2>
          <span>{sw ? (sw.after ? `Per game, over ${sw.after.gp} game${sw.after.gp === 1 ? "" : "s"}` : "Results show up after your next game") : `Per game, over ${season.gp} games`}</span>
        </header>
        {!sw || sw.after ? <table className="stb-table">
          <thead><tr><th>Per game</th>{STAT_ROWS.map(([k, label]) => <th key={k} className="is-num">{label}</th>)}</tr></thead>
          <tbody>
            {(sw ? [["Before", sw.before], ["Since", sw.after]] : [["Season", season]]).map(([label, row]) => <tr key={label}>
              <th scope="row">{label}</th>
              {STAT_ROWS.map(([k, name]) => {
                const a = row?.[k];
                const b = sw?.before?.[k];
                const better = label === "Since" && k !== "hits" && a != null && b != null && a !== b ? (LOWER_BETTER.has(k) ? a < b : a > b) : null;
                return <td key={k} data-l={name} className={`is-num ${better == null ? "" : better ? "is-good" : "is-bad"}`}>{a ?? "—"}</td>;
              })}
            </tr>)}
          </tbody>
        </table> : null}
      </section> : null}
    </div>
  </div>;
}
