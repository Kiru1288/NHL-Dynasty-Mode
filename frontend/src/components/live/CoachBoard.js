import React, { useMemo, useState } from "react";

const n0 = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
const TABS = [
  ["lines", "Lines"],
  ["special", "Power play and penalty kill"],
  ["plan", "Game plan"],
  ["goalie", "Goalie"],
];
const PLAN = [
  { key: "forecheck", label: "Chasing the puck in their end", dflt: "balanced", opts: [["passive", "Sit back", "Fewer rushes against, less pressure"], ["balanced", "Normal", "One man in hard, two reading"], ["aggressive", "Send two", "More turnovers, more rushes against"]] },
  { key: "defense", label: "Your defencemen", dflt: "balanced", opts: [["passive", "Protect the net", "Slot closed, shots from outside"], ["balanced", "Normal", "Pinch when it is safe"], ["aggressive", "Pinch in", "Keeps the puck in, risks breakaways"]] },
  { key: "breakout", label: "Getting out of your end", dflt: "balanced", opts: [["passive", "Off the boards", "Safe, but slower going forward"], ["balanced", "Short passes", "Five men come out together"], ["aggressive", "Long passes", "Faster rushes, more giveaways"]] },
  { key: "shot_selection", label: "Shooting", dflt: "balanced", opts: [["passive", "Wait for a good one", "Fewer, better shots"], ["balanced", "Normal", "Take what is there"], ["aggressive", "Shoot on sight", "More shots, weaker ones"]] },
];
const SPECIAL = [
  { key: "pp_style", label: "How the power play runs", dflt: "passive", opts: [["passive", "Set it up", "Move it until someone is open"], ["aggressive", "Shoot early", "Pucks and bodies at the net"]] },
  { key: "pk_style", label: "How the penalty kill plays", dflt: "passive", opts: [["passive", "Hold the box", "Middle closed"], ["aggressive", "Pressure", "Chase the puck, bigger gaps"]] },
];
const UNITS = [["pp1", "Power play 1"], ["pp2", "Power play 2"], ["pk1", "Penalty kill 1"], ["pk2", "Penalty kill 2"]];

function Choice({ t, value, live, onPick }) {
  return (
    <fieldset className="lg-choice">
      <legend>{t.label}</legend>
      <div>
        {t.opts.map(([v, name, what]) => (
          <button key={v} type="button" aria-pressed={value === v} className={value === v ? "is-on" : ""} disabled={!live} onClick={() => value !== v && onPick(v)}>
            <b>{name}</b>
            <small>{what}</small>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

const tired = (f) => (n0(f) >= 0.7 ? ["is-red", "Tired"] : n0(f) >= 0.4 ? ["is-amber", "Working"] : ["is-green", "Fresh"]);

function Man({ p, picked, target, onClick, disabled, note }) {
  const [cls, word] = tired(p.fatigue);
  return (
    <button type="button" className={`lg-man${picked ? " is-picked" : ""}${target ? " is-target" : ""}${p.on_ice ? " is-ice" : ""}${p.benched ? " is-sat" : ""}`} onClick={onClick} disabled={disabled} aria-pressed={!!picked}>
      <em>{p.number}</em>
      <span>
        <b>
          {p.short || p.name}
          {p.letter ? <u>{p.letter}</u> : null}
        </b>
        <small>{note || (p.benched ? "Sitting out" : p.on_ice ? "On the ice" : `${p.pos || p.position || ""}${n0(p.g) + n0(p.a) ? ` · ${n0(p.g)}G ${n0(p.a)}A` : ""}`)}</small>
      </span>
      <i className={cls} title={word} aria-label={word} />
    </button>
  );
}

/** Everything the bench can do, in one place. What is in force is always lit. Lines change by tapping two players. */
export default function CoachBoard({ bench, coach, live, onCoach, shootout, pull, tab: first = "lines", chip }) {
  const [tab, setTab] = useState(first);
  const [pick, setPick] = useState(null); // lines: a player id; special: { unit, id }
  const [sure, setSure] = useState(false);
  const tactics = coach?.tactics || {};
  const byId = useMemo(() => new Map((bench?.players || []).map((p) => [String(p.player_id), p])), [bench]);
  if (!bench?.lines?.F?.length) return <p className="lg-empty">Your bench shows up here in a moment.</p>;
  const L = bench.lines;
  const get = (id) => byId.get(String(id)) || { player_id: id, short: "?", number: "" };
  const inF = (id) => L.F.some((l) => l.map(String).includes(String(id)));
  const go = (k) => {
    setTab(k);
    setPick(null);
    setSure(false);
  };
  const tap = (id) => {
    if (!pick) setPick(id);
    else if (pick === id) setPick(null);
    else if (inF(pick) === inF(id)) {
      onCoach("swap_players", { a: pick, b: id });
      setPick(null);
    } else setPick(id);
  };
  const mode = coach?.deployment || "normal";
  const units = coach?.units || {};
  const group = (ids, label, code, on) => (
    <section key={label} className={`lg-unit${on ? " is-on" : ""}`}>
      <header>
        <b>{label}</b>
        {on ? (
          <span>On the ice</span>
        ) : (
          <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => onCoach("next_line", { line: code })}>
            Send out next
          </button>
        )}
      </header>
      {ids.map((id) => {
        const p = get(id);
        return <Man key={id} p={p} picked={pick === String(id)} target={pick && pick !== String(id) && inF(pick) === inF(id)} disabled={!live} onClick={() => tap(String(id))} />;
      })}
    </section>
  );
  const man = tab === "lines" && pick ? get(pick) : null;
  const goalieOn = L.G?.[0] && get(L.G[0]);
  const backup = coach?.backup_goalie && get(coach.backup_goalie);
  return (
    <div className="lg-board" style={chip}>
      <nav className="lg-board__tabs" aria-label="Coaching">
        {TABS.map(([k, t]) => (
          <button key={k} type="button" className={tab === k ? "is-on" : ""} aria-pressed={tab === k} onClick={() => go(k)}>
            {t}
          </button>
        ))}
      </nav>
      {tab === "lines" ? (
        <>
          <div className="lg-board__say">
            {man ? (
              <>
                <b>{man.name || man.short}</b>
                <span>Tap another {inF(pick) ? "forward" : "defenceman"} to trade places, or:</span>
                <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => { onCoach("bench_player", { player_id: pick }); setPick(null); }}>
                  {man.benched ? "Put him back in" : "Sit him"}
                </button>
                <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => { onCoach("bench_player", { player_id: pick, double_shift: !man.double_shift }); setPick(null); }}>
                  {man.double_shift ? "Normal shifts" : "Extra shifts"}
                </button>
              </>
            ) : (
              <span>Tap a player to move him.</span>
            )}
          </div>
          <div className="lg-units">
            {L.F.map((ids, i) => group(ids, `Line ${i + 1}`, `F${i + 1}`, bench.on_line?.F === i))}
            {L.D.map((ids, i) => group(ids, `Pair ${i + 1}`, `D${i + 1}`, bench.on_line?.D === i))}
          </div>
          <fieldset className="lg-choice">
            <legend>Ice time</legend>
            <div>
              {[["normal", "Normal", "Best players play most", ["roll_lines", { on: false }]], ["roll", "Everyone plays", "Four lines share the load", ["roll_lines", {}]], ["short", "Top lines only", "Two lines, and they tire", ["shorten_bench", {}]]].map(([k, name, what, o]) => (
                <button key={k} type="button" aria-pressed={mode === k} className={mode === k ? "is-on" : ""} disabled={!live} onClick={() => mode !== k && onCoach(...o)}>
                  <b>{name}</b>
                  <small>{what}</small>
                </button>
              ))}
              <button type="button" disabled={!live} onClick={() => onCoach("blender", { on: true })}>
                <b>Shuffle wingers</b>
                <small>New mix on the top three lines</small>
              </button>
              <button type="button" disabled={!live} onClick={() => onCoach("blender", { on: false })}>
                <b>Undo changes</b>
                <small>The lines you started with</small>
              </button>
            </div>
          </fieldset>
        </>
      ) : null}
      {tab === "special" ? (
        <>
          <div className="lg-board__say">
            {pick ? (
              <>
                <b>Replace {get(pick.id).short}</b>
                <span>Pick who takes the spot.</span>
                <button type="button" className="lg-btn is-ghost is-sm" onClick={() => setPick(null)}>
                  Cancel
                </button>
              </>
            ) : (
              <span>Tap a player on a unit to replace him.</span>
            )}
          </div>
          {pick ? (
            <div className="lg-pool">
              {(bench.players || [])
                .filter((p) => p.line_label !== "G" && !(units[pick.unit] || []).map(String).includes(String(p.player_id)))
                .map((p) => (
                  <Man
                    key={p.player_id}
                    p={p}
                    disabled={!live}
                    note={UNITS.filter(([u]) => (units[u] || []).map(String).includes(String(p.player_id))).map(([, t]) => t).join(", ") || p.pos}
                    onClick={() => {
                      onCoach("special_units", { [pick.unit]: units[pick.unit].map((x) => (String(x) === pick.id ? String(p.player_id) : String(x))) });
                      setPick(null);
                    }}
                  />
                ))}
            </div>
          ) : (
            <div className="lg-units is-four">
              {UNITS.map(([u, label]) => (
                <section key={u} className="lg-unit">
                  <header>
                    <b>{label}</b>
                  </header>
                  {(units[u] || []).map((id) => (
                    <Man key={id} p={get(id)} note={get(id).pos || get(id).position} disabled={!live} onClick={() => setPick({ unit: u, id: String(id) })} />
                  ))}
                </section>
              ))}
            </div>
          )}
          {SPECIAL.map((t) => (
            <Choice key={t.key} t={t} value={tactics[t.key] === "balanced" ? t.dflt : tactics[t.key] || t.dflt} live={live} onPick={(v) => onCoach("tactics", { [t.key]: v })} />
          ))}
        </>
      ) : null}
      {tab === "plan" ? (
        <>
          {PLAN.map((t) => (
            <Choice key={t.key} t={t} value={tactics[t.key] || t.dflt} live={live} onPick={(v) => onCoach("tactics", { [t.key]: v })} />
          ))}
          {shootout}
        </>
      ) : null}
      {tab === "goalie" ? (
        <div className="lg-net">
          <section>
            <small>In net</small>
            <b>{coach?.goalie_pulled ? "Nobody. The net is empty" : goalieOn?.name || "Your goalie"}</b>
            {backup ? (
              sure ? (
                <div>
                  <p>{backup.name} plays from the next whistle.</p>
                  <button type="button" className="lg-btn" disabled={!live} onClick={() => { onCoach("change_goalie", {}); setSure(false); }}>
                    Yes, put {backup.short} in
                  </button>
                  <button type="button" className="lg-btn is-ghost" onClick={() => setSure(false)}>
                    No
                  </button>
                </div>
              ) : (
                <button type="button" className="lg-btn is-ghost" disabled={!live || coach?.goalie_pulled} onClick={() => setSure(true)}>
                  Change goalie to {backup.short}
                </button>
              )
            ) : (
              <p>No other goalie is dressed.</p>
            )}
          </section>
          <section>
            <small>Extra attacker</small>
            <b>{coach?.goalie_pulled ? "Six skaters out" : "Pull the goalie for a sixth skater"}</b>
            <p>Your bench pulls him on its own late in a game you trail. Anyone who gets the puck can score on an empty net.</p>
            {pull}
          </section>
        </div>
      ) : null}
    </div>
  );
}
