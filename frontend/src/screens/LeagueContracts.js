import React from "react";
import { api } from "../services/api";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { Rating, Tabs, TeamLogo, money } from "../components/kit";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import "./LeagueContracts.css";

/** Every other club's contracts: who has cap room, who is running out of it, and whose players are about to be free. */

const list = (v) => (Array.isArray(v) ? v : []);
const SORTS = {
  space: ["Most cap room now", (a, b) => b.space - a.space],
  tight: ["Least cap room now", (a, b) => a.space - b.space],
  next: ["Most cap room next season", (a, b) => b.next_space - a.next_space],
  up: ["Most players to re-sign", (a, b) => b.ufa + b.rfa - a.ufa - a.rfa],
  name: ["Club name", (a, b) => String(a.name).localeCompare(String(b.name))],
};
const tone = (n) => (n < 3 ? "is-bad" : n > 15 ? "is-good" : "");
const names = (c) => [c.city, c.name].filter((x, i, a) => x && !(i === 0 && String(a[1]).includes(x))).join(" ");

function useClubs(teamId, rev) {
  const [state, set] = React.useState({ data: null, error: "" });
  React.useEffect(() => {
    let live = true;
    set((s) => ({ data: s.data?.team_id === teamId || !teamId ? s.data : null, error: "" }));
    api.get("/api/franchise/contracts/clubs", { params: teamId ? { team_id: teamId } : {} })
      .then((r) => live && set({ data: r?.data ?? r, error: "" }))
      .catch(() => live && set({ data: null, error: "Couldn't load the contracts. Try again." }));
    return () => { live = false; };
  }, [teamId, rev]);
  return state;
}

function Deal({ p, seasons, onOpen }) {
  const rfa = p.rights === "RFA";
  return (
    <button type="button" className={`lc-deal${p.ends ? " is-up" : ""}`} onClick={() => onOpen(p.player_id)}>
      <span className="lc-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ ...p, id: p.player_id })} size="sm" showFlag={false} /></span>
      <span className="lc-who">
        <strong>{p.name}</strong>
        <small>{[p.position, `age ${p.age}`, p.level === "NHL" || p.unsigned ? "" : p.level, p.clause ? `${p.clause} clause` : ""].filter(Boolean).join(", ")}</small>
      </span>
      <Rating ovr={p.overall} pot={p.potential} />
      <span className="lc-pay"><b>{p.unsigned ? "Unsigned" : money(p.cap_hit_m)}</b><small>{p.ask_m ? `will want ${money(p.ask_m)}` : p.unsigned ? "" : "a year"}</small></span>
      <span className="lc-years" aria-label={p.left > 0 ? `${p.left} ${p.left === 1 ? "season" : "seasons"} left, then ${p.rights}` : `Unsigned ${p.rights}`}>
        {seasons.map((s, k) => {
          const on = k < p.left;
          const more = !on && p.ext_aav_m && k < p.left + p.ext_years;
          const end = !on && !more && k === p.left + (p.ext_aav_m ? p.ext_years : 0);
          return <i key={s} className={on ? "is-on" : more ? "is-ext" : end ? (rfa ? "is-rfa" : "is-ufa") : ""}>{end ? p.rights : more && k === p.left ? "New" : ""}</i>;
        })}
      </span>
    </button>
  );
}

function Club({ teamId, rev, onOpen, onBack }) {
  const { data, error } = useClubs(teamId, rev);
  const [view, setView] = React.useState("up");
  if (!data) return <section className="lc-club"><p className="dk-none lc-pad">{error || "Loading contracts"}</p></section>;
  const players = list(data.players);
  const up = players.filter((p) => p.ends && ["NHL", "IR", "Unsigned"].includes(p.level)).sort((a, b) => b.overall - a.overall);
  const nhl = players.filter((p) => ["NHL", "IR"].includes(p.level));
  const farm = players.filter((p) => ["AHL", "ECHL"].includes(p.level));
  const shown = view === "up" ? up : view === "nhl" ? nhl : farm;
  const seasons = list(data.years).map((y) => y.season);
  return (
    <section className="lc-club" aria-label={names(data)}>
      <button type="button" className="lc-back" onClick={onBack}>Back to all clubs</button>
      <header><TeamLogo team={data} className="lc-logo" /><h2>{names(data)}</h2></header>
      <ol className="lc-room" aria-label="Cap room by season">
        {list(data.years).map((y, i) => (
          <li key={y.season} className={tone(y.space)}>
            <small>{y.season}</small><b>{money(y.space, 1)}</b><span>{i === 0 ? "cap room now" : "cap room"}</span>
            <i aria-hidden="true"><s style={{ width: `${Math.max(0, Math.min(100, (y.used / y.cap) * 100))}%` }} /></i>
          </li>
        ))}
      </ol>
      <Tabs label="Which players" value={view} onChange={setView} items={[["up", `Deal ends this year ${up.length}`], ["nhl", `All NHL deals ${nhl.length}`], ["farm", `Farm ${farm.length}`]]} />
      <div className="lc-deals">
        <p className="lc-cols"><span>Player</span><span>Cap hit</span>{seasons.map((s) => <span key={s}>{s}</span>)}</p>
        {shown.length ? shown.map((p) => <Deal key={p.player_id} p={p} seasons={seasons} onOpen={onOpen} />)
          : <p className="dk-none lc-pad">{view === "up" ? "Nobody's deal ends this year." : "Nobody here."}</p>}
      </div>
    </section>
  );
}

export default function LeagueContracts({ rev, onOpen }) {
  const { data, error } = useClubs("", rev);
  const [sort, setSort] = React.useState("space");
  const [pick, setPick] = React.useState("");
  const [open, setOpen] = React.useState(false);
  const clubs = React.useMemo(() => list(data?.clubs).slice().sort(SORTS[sort][1]), [data, sort]);
  const at = pick || clubs.find((c) => !c.mine)?.team_id || "";
  if (!clubs.length) return <div className="dk lc"><p className="dk-none lc-pad">{error || "Loading every club's contracts"}</p></div>;
  return (
    <div className={`dk lc ${open ? "is-club" : ""}`}>
      <section className="lc-list" aria-label="Clubs">
        <label className="lc-sort"><span>Sort by</span><select value={sort} onChange={(e) => setSort(e.target.value)}>{Object.entries(SORTS).map(([k, [l]]) => <option key={k} value={k}>{l}</option>)}</select></label>
        <p className="lc-head"><span>Club</span><span>Cap room now</span><span>Next season</span><span>Deals ending</span></p>
        <ul>
          {clubs.map((c) => (
            <li key={c.team_id}>
              <button type="button" aria-pressed={c.team_id === at} className={`${c.team_id === at ? "is-on" : ""}${c.mine ? " is-mine" : ""}`} onClick={() => { setPick(c.team_id); setOpen(true); }}>
                <span className="lc-name"><TeamLogo team={c} className="lc-logo" /><strong>{c.name}{c.mine ? <small>Your club</small> : null}</strong></span>
                <b className={tone(c.space)}>{money(c.space, 1)}</b>
                <b className={tone(c.next_space)}>{money(c.next_space, 1)}</b>
                <span className="lc-ends">{c.ufa ? <em>{c.ufa} UFA</em> : null}{c.rfa ? <em className="is-rfa">{c.rfa} RFA</em> : null}{c.ufa + c.rfa ? null : "None"}</span>
              </button>
            </li>
          ))}
        </ul>
      </section>
      {at ? <Club key={at} teamId={at} rev={rev} onOpen={onOpen} onBack={() => setOpen(false)} /> : null}
    </div>
  );
}
