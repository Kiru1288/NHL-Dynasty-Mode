import React, { useEffect, useMemo, useState } from "react";
import { bigMoment } from "../figure/moments";
import { api } from "../../services/api";
import { useGameUI } from "../../game/GameUIContext";
import PlayerHeadshot from "../PlayerHeadshot";
import PixelArena from "../arena/PixelArena";
import "./CaptainChoice.css";

const SORTS = [["score", "Leadership"], ["overall", "Overall"], ["age", "Age"], ["name", "Name"]];
const ageOf = (p) => Number(p.evidence?.Age || 0);

function compare(key) {
  if (key === "name") return (a, b) => String(a.name).localeCompare(String(b.name));
  if (key === "age") return (a, b) => ageOf(b) - ageOf(a);
  return (a, b) => Number(b[key] || 0) - Number(a[key] || 0);
}

/** Asked once before every season: who wears the C? Anyone on the roster can. */
export default function CaptainChoice({ season }) {
  const { mergeFranchiseState } = useGameUI();
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [pick, setPick] = useState("");
  const [alts, setAlts] = useState([]);
  const [sort, setSort] = useState("score");
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirmNone, setConfirmNone] = useState(false);
  const [done, setDone] = useState(null);

  useEffect(() => {
    let live = true;
    api.get("/api/franchise/captain-choice")
      .then(({ data: d }) => {
        if (!live) return;
        setData(d);
        setPick(d.captain?.player_id || "");
        setAlts((d.alternates || []).map((a) => String(a.player_id)));
      })
      .catch(() => live && setError("The roster did not load."));
    return () => { live = false; };
  }, [season]);

  const players = useMemo(() => (data?.players || [])
    .filter((p) => String(p.name).toLowerCase().includes(query.trim().toLowerCase()))
    .sort(compare(sort)), [data, query, sort]);
  const byId = useMemo(() => new Map((data?.players || []).map((p) => [String(p.player_id), p])), [data]);
  const chosen = byId.get(pick);
  const year = Number(season) || 0;

  const send = async (captainId) => {
    setBusy(true);
    setError("");
    try {
      const { data: out } = await api.post("/api/franchise/captain-choice", { captain_id: captainId, alternate_ids: captainId ? alts : [] });
      setDone(out);
      if (captainId && String(captainId) !== String(data?.captain?.player_id || "")) bigMoment("captain", captainId);
    } catch (e) {
      const why = e?.response?.data?.detail;
      setError(typeof why === "string" ? why : "That did not save. Try again.");
    } finally {
      setBusy(false);
    }
  };
  const wear = (id, letter) => {
    if (letter === "C") {
      setPick((v) => (v === id ? "" : id));
      setAlts((v) => v.filter((x) => x !== id));
    } else {
      setAlts((v) => (v.includes(id) ? v.filter((x) => x !== id) : [...v, id].slice(-3)));
      if (pick === id) setPick("");
    }
    setConfirmNone(false);
  };

  if (done) {
    return (
      <div className="cc dk" role="dialog" aria-modal="true" aria-label="Captain named">
        <PixelArena cheer />
        <section className="cc-done">
          <h2>{chosen && !confirmNone ? `${chosen.name} wears the C` : "No captain this season"}</h2>
          <ul>{(done.notes || []).map((n, i) => <li key={i}>{n}</li>)}</ul>
          <button type="button" className="dk-btn is-go" onClick={() => mergeFranchiseState(done.state || {})}>Start the season</button>
        </section>
      </div>
    );
  }
  return (
    <div className="cc dk" role="dialog" aria-modal="true" aria-label="Name your captain">
      <PixelArena />
      <section className="cc-card">
        <header>
          <h2>Who wears the C?</h2>
          <p>{year ? `${year}-${String(year + 1).slice(-2)} season. ` : ""}Any player can be captain. The room decides what it thinks of him.</p>
        </header>
        {error ? <p className="cc-error" role="alert">{error}</p> : null}
        <div className="cc-body">
          <div className="cc-list">
            <div className="cc-tools">
              <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a player" aria-label="Find a player" />
              <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort by">{SORTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
            </div>
            {!data && !error ? <p className="dk-none">Loading the roster</p> : null}
            <ul>
              {players.map((p) => {
                const id = String(p.player_id);
                const role = pick === id ? "C" : alts.includes(id) ? "A" : "";
                return (
                  <li key={id} className={role ? `is-${role.toLowerCase()}` : ""}>
                    <PlayerHeadshot player={{ ...p.face, name: p.name, player_id: id }} size="sm" showFlag={false} />
                    <span className="cc-who"><b>{p.name}</b><small>{[p.position, ageOf(p) || null, p.overall ? `${p.overall} OVR` : null].filter(Boolean).join(" · ")}</small></span>
                    <span className={`cc-score is-${p.room?.tone || "ok"}`}><b>{p.score == null ? "–" : Math.round(p.score)}</b><small>Leadership</small></span>
                    <span className="cc-letters">
                      {["C", "A"].map((l) => <button key={l} type="button" aria-pressed={role === l} aria-label={`${l === "C" ? "Captain" : "Alternate"}: ${p.name}`} onClick={() => wear(id, l)}>{l}</button>)}
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
          <aside className="cc-pick">
            {chosen ? (
              <>
                <div className="cc-hero"><PlayerHeadshot player={{ ...chosen.face, name: chosen.name, player_id: pick }} size="lg" showFlag={false} /><i aria-hidden="true">C</i></div>
                <h3>{chosen.name}</h3>
                <p className={`cc-room is-${chosen.room?.tone}`}>{chosen.room?.text}</p>
                <dl>{Object.entries(chosen.evidence || {}).filter(([k]) => k !== "Age").slice(0, 6).map(([k, v]) => <div key={k}><dt>{k.replace(" (in save)", "")}</dt><dd>{v}</dd></div>)}</dl>
              </>
            ) : <><h3>Nobody yet</h3><p className="cc-room is-bad">{data?.without}</p></>}
            <p className="cc-alts"><b>Alternates</b> {alts.map((a) => byId.get(a)?.name).filter(Boolean).join(", ") || "None. Pick up to three."}</p>
            <button type="button" className="dk-btn is-go" disabled={!pick || busy} onClick={() => send(pick)}>{busy ? "Saving" : pick && pick === String(data?.captain?.player_id || "") ? "Keep him as captain" : "Name captain"}</button>
            {confirmNone
              ? <button type="button" className="dk-btn is-stop" disabled={busy} onClick={() => { setPick(""); send(""); }}>Yes, no captain (every player -3 morale)</button>
              : <button type="button" className="dk-btn" disabled={busy || !data} onClick={() => setConfirmNone(true)}>Start without a captain</button>}
          </aside>
        </div>
      </section>
    </div>
  );
}
