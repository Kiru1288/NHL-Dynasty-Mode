import React from "react";
import { getNegotiationMeetings, getPlayerDossierRow, runNegotiationMeeting } from "../../services/franchiseService";

/* ------------------------------------------------------------------ win him over */

const MEET = "Meetings";
const GROUP_BLURB = {
  [MEET]: "Free. Do these before you spend a move.",
  "Locker room": "One of your players makes the call.",
  "Off the ice": "Sell the club, the city and the plan.",
  Promises: "Give him something he wants.",
  Hardball: "Push his price down. If it fails, his price goes up.",
  Wildcard: "Anything can happen.",
};

const signed = (n) => `${n > 0 ? "+" : "−"}${Math.abs(n).toFixed(1)}`;

/** What a move did, in numbers: interest and asking price. */
function Effect({ res }) {
  const di = Number(res?.interest_delta) || 0;
  const ask = Number(res?.ask_shift_m) || 0;
  return (
    <>
      {di ? <b className={di > 0 ? "is-up" : "is-down"}>{signed(di)} interest</b> : null}
      {ask ? <b className={ask < 0 ? "is-up" : "is-down"}>{ask < 0 ? "−" : "+"}${Math.abs(ask).toFixed(2)}M on his price</b> : null}
      {!di && !ask ? <b>No change</b> : null}
    </>
  );
}

/**
 * Everything you can do besides changing the offer: free meetings, then a few tactics.
 * Each one moves the real interest meter and/or his ask (services/negotiation_tactics.py,
 * services/negotiation_meetings.py). The odds shown are the odds the game rolls.
 */
export function WinHimOver({ playerId, onTranscript, onChanged, disabled = false }) {
  const [data, setData] = React.useState(null);
  const [tab, setTab] = React.useState(MEET);
  const [busy, setBusy] = React.useState("");
  const [error, setError] = React.useState("");
  const [last, setLast] = React.useState(null);

  const load = React.useCallback(async () => {
    if (!playerId) return;
    try {
      const res = await getNegotiationMeetings(playerId);
      setData(res && res.ok ? res : null);
    } catch {
      setData(null);
    }
  }, [playerId]);

  React.useEffect(() => {
    setData(null);
    setError("");
    setLast(null);
    setTab(MEET);
    load();
  }, [load]);

  const run = async (kind, id, label) => {
    if (busy || disabled) return;
    setBusy(`${kind}:${id}`);
    setError("");
    try {
      const res = await runNegotiationMeeting(playerId, kind, id);
      if (res?.ok) {
        const good = kind === "tactic" ? res.landed : kind === "hometown" ? res.accepted : Number(res.interest_delta) >= 0;
        setLast({ res, good, label, text: res.message });
        if (Array.isArray(res.transcript)) onTranscript?.(res.transcript, res);
        else if (res.message) onTranscript?.([{ who: "note", text: `${label}: ${res.message}` }], res);
        if (res.options) setData(res.options);
        else await load();
        onChanged?.(res);
      } else {
        setError(res?.reason || "That didn't happen.");
      }
    } catch (e) {
      setError(String(e?.message || "Couldn't reach his camp."));
    } finally {
      setBusy("");
    }
  };

  if (!data) return <p className="nwin-blurb">Calling his agent…</p>;
  const off = Boolean(busy) || disabled;
  const tactics = data.tactics || {};
  const options = Array.isArray(tactics.options) ? tactics.options : [];
  const groups = [MEET, ...Object.keys(GROUP_BLURB).filter((g) => options.some((o) => o.group === g))];
  const shown = options.filter((o) => o.group === tab);
  const open = shown.filter((o) => o.available || o.result).sort((a, b) => Number(b.chance || 0) - Number(a.chance || 0));
  const locked = shown.filter((o) => !o.available && !o.result);
  const noMoves = Number(tactics.left) <= 0;
  const card = (kind, o, { note, foot } = {}) => (
    <button key={o.id || kind} type="button" className="nwin-card" disabled={off} onClick={() => run(kind, o.id || "", o.label)}>
      <strong>{o.label}</strong>
      <span>{note}</span>
      <em>{busy === `${kind}:${o.id || ""}` ? "Working…" : foot}</em>
    </button>
  );
  const done = (title, r) => (
    <div className={`nwin-done ${Number(r?.interest_delta) < 0 || r?.accepted === false ? "is-bad" : "is-good"}`}>
      <strong>{title}</strong>
      <span>{r?.line}</span>
    </div>
  );
  const ht = data.hometown;
  const odd = data.goofy_demand;

  return (
    <section className="nwin" aria-label="Win him over">
      <div className="nwin-head">
        <p>
          <span>He cares about</span>
          <b>{(data.priorities || []).join(", ") || "Nothing in particular"}</b>
        </p>
        <p className="nwin-left">
          <b>{tactics.left ?? 0}</b>
          <span>{Number(tactics.left) === 1 ? "move left" : "moves left"}</span>
        </p>
      </div>
      {last ? (
        <div className={`nwin-last ${last.good ? "is-good" : "is-bad"}`} role="status">
          <strong>{last.label}: {last.good ? "it worked" : "it backfired"}</strong>
          <p>{last.text}</p>
          <p className="nwin-effect"><Effect res={last.res} /></p>
        </div>
      ) : null}
      {error ? <p className="nwin-error" role="alert">{error}</p> : null}
      <div className="nwin-tabs" role="tablist">
        {groups.map((g) => (
          <button key={g} type="button" role="tab" aria-selected={g === tab} className={g === tab ? "is-on" : ""} onClick={() => setTab(g)}>
            {g}
          </button>
        ))}
      </div>
      <p className="nwin-blurb">{tab !== MEET && noMoves ? "You've used every move in these talks." : GROUP_BLURB[tab]}</p>

      {tab === MEET ? (
        <>
          {data.pitch ? (
            data.pitch.used ? done("Your pitch", data.pitch.result) : (
              <>
                <h5>Pitch your club (one try)</h5>
                <div className="nwin-grid">{(data.pitch.options || []).map((o) => card("pitch", o, { note: o.fact, foot: "Interest" }))}</div>
              </>
            )
          ) : null}
          {data.agent_meeting?.used ? done("Agent meeting", data.agent_meeting.result) : (
            <>
              <h5>Meet his agent (one try)</h5>
              <div className="nwin-grid">{(data.agent_meeting?.options || []).map((o) => card("agent", o, { note: o.line, foot: "Interest and price" }))}</div>
            </>
          )}
          {ht ? (
            ht.active_discount_m ? done("Hometown discount", { line: `Agreed. He takes about $${Number(ht.active_discount_m).toFixed(2)}M less a year.` })
              : ht.used ? done("Hometown discount", { ...ht.result, accepted: Boolean(ht.result?.accepted) })
                : ht.eligible ? (
                  <>
                    <h5>Ask for a discount (one try)</h5>
                    <div className="nwin-grid">{card("hometown", { label: "Take less to stay" }, { note: "Loyal players who trust you may say yes. A no hurts his mood.", foot: "Price" })}</div>
                  </>
                ) : null
          ) : null}
          {odd ? (
            odd.used ? done("His odd request", odd.result) : (
              <>
                <h5>{odd.text}</h5>
                <div className="nwin-grid">
                  {card("goofy_demand", { id: "accept", label: "Say yes" }, { note: odd.reward, foot: "Costs nothing" })}
                  {card("goofy_demand", { id: "refuse", label: "Say no" }, { note: "He'll be a little less keen.", foot: "Interest" })}
                </div>
              </>
            )
          ) : null}
        </>
      ) : (
        <>
          <div className="nwin-grid">
            {open.map((o) => o.result ? (
              <div key={o.id} className={`nwin-card is-used ${o.result.ok ? "is-good" : "is-bad"}`}>
                <strong>{o.label}</strong>
                <span>{o.result.line}</span>
                <em><Effect res={o.result} /></em>
              </div>
            ) : card("tactic", o, {
              note: o.helper ? `${o.helper}. ${o.line}` : o.line,
              foot: <><b className={o.chance >= 55 ? "is-up" : o.chance >= 30 ? "is-mid" : "is-down"}>{o.chance}% chance</b><i>{o.moves === "price" ? "Lowers his price" : "Raises interest"}</i></>,
            }))}
          </div>
          {locked.length && !noMoves ? (
            <details className="nwin-locked">
              <summary>{locked.length} not possible with him</summary>
              {locked.map((o) => <p key={o.id}><b>{o.label}</b> {o.why_not}</p>)}
            </details>
          ) : null}
        </>
      )}
    </section>
  );
}

/* ------------------------------------------------------------------ scouting card */

const STAT_LABELS = [
  ["gp", "GP"],
  ["g", "G"],
  ["goals", "G"],
  ["a", "A"],
  ["assists", "A"],
  ["pts", "PTS"],
  ["points", "PTS"],
  ["plus_minus", "+/-"],
  ["pim", "PIM"],
  ["toi_per_game", "TOI"],
  ["w", "W"],
  ["wins", "W"],
  ["gaa", "GAA"],
  ["sv_pct", "SV%"],
  ["save_pct", "SV%"],
  ["so", "SO"],
  ["war", "WAR"],
];

function statLine(stats) {
  const s = stats && typeof stats === "object" ? stats : {};
  const seen = new Set();
  const out = [];
  for (const [k, label] of STAT_LABELS) {
    const v = s[k];
    if (v == null || v === "" || seen.has(label)) continue;
    seen.add(label);
    let txt = v;
    if (label === "SV%") txt = Number(v).toFixed(3).replace(/^0/, "");
    else if (label === "GAA" || label === "WAR") txt = Number(v).toFixed(2);
    else if (label === "TOI" && typeof v === "number") txt = `${Math.floor(v)}:${String(Math.round((v % 1) * 60)).padStart(2, "0")}`;
    else if (label === "+/-" && Number(v) > 0) txt = `+${v}`;
    out.push({ label, value: String(txt) });
  }
  return out;
}

function tone(v) {
  const n = Number(v);
  if (n >= 85) return "is-elite";
  if (n >= 75) return "is-good";
  if (n >= 62) return "is-ok";
  return "is-low";
}

const SKIP_GROUPS = new Set(["Personality", "Special Traits", "Development"]);

/** Stats, recent seasons and attribute ratings for the player across the table. */
export function NegotiationScoutCard({ playerId, fallback = {} }) {
  const [row, setRow] = React.useState(null);
  const [loading, setLoading] = React.useState(false);
  const [openGroup, setOpenGroup] = React.useState(null); // null = first group open

  React.useEffect(() => {
    let cancelled = false;
    if (!playerId) return undefined;
    setLoading(true);
    setRow(null);
    getPlayerDossierRow(playerId)
      .then((r) => {
        if (!cancelled) setRow(r && r.found !== false ? r : null);
      })
      .catch(() => {
        if (!cancelled) setRow(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [playerId]);

  const p = { ...(fallback || {}), ...(row || {}) };
  const ovr = p.ovr ?? p.overall ?? p.effective_ovr;
  const pot = p.potential ?? p.potential_score;
  const season = statLine(p.season_stats);
  const career = statLine(p.career_totals);
  const seasons = (Array.isArray(p.career_seasons) ? p.career_seasons : []).slice(-3).reverse();
  const groups = (Array.isArray(p.rating_groups) ? p.rating_groups : []).filter((g) => !SKIP_GROUPS.has(g.title) && Array.isArray(g.rows) && g.rows.length);
  const avg = (g) => Math.round(g.rows.reduce((s, r) => s + Number(r.v || 0), 0) / Math.max(1, g.rows.length));
  const bio = [
    p.position,
    p.shoots || p.handedness ? `shoots ${String(p.shoots || p.handedness).charAt(0).toUpperCase()}` : null,
    p.height_display || null,
    p.weight ? `${p.weight} lb` : null,
    p.nationality || p.birth_country || null,
    p.archetype || p.play_role_label || null,
  ].filter(Boolean);

  return (
    <section className="nscout" aria-label="Scouting report">
      <div className="nscout-top">
        <div className={`nscout-ovr ${tone(ovr)}`}>
          <b>{ovr != null ? Math.round(Number(ovr)) : "—"}</b>
          <span>OVR</span>
        </div>
        {pot != null ? (
          <div className="nscout-ovr is-pot">
            <b>{Math.round(Number(pot))}</b>
            <span>POT</span>
          </div>
        ) : null}
        <p className="nscout-bio">{bio.join(" · ") || (loading ? "Loading his file…" : "")}</p>
      </div>

      {season.length ? (
        <div className="nscout-block">
          <span className="nscout-lab">This season{p.season_stats?.league ? ` · ${p.season_stats.league}` : ""}</span>
          <div className="nscout-stats">
            {season.map((s) => (
              <div key={s.label}>
                <b>{s.value}</b>
                <span>{s.label}</span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {seasons.length ? (
        <div className="nscout-block">
          <span className="nscout-lab">Recent seasons</span>
          <table className="nscout-table">
            <tbody>
              {seasons.map((s, i) => {
                const line = statLine(s).filter((x) => ["GP", "G", "A", "PTS", "W", "SV%", "GAA"].includes(x.label));
                return (
                  <tr key={`${s.season || i}-${s.team_name || s.league || ""}`}>
                    <th>
                      {s.season_label || s.season || "—"}
                      <small>{s.team_name || s.team || s.league || ""}</small>
                    </th>
                    {line.map((x) => (
                      <td key={x.label}>
                        <b>{x.value}</b>
                        <span>{x.label}</span>
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}

      {career.length ? (
        <p className="nscout-career">
          <span className="nscout-lab">Career</span> {career.filter((c) => ["GP", "G", "A", "PTS", "W", "SV%"].includes(c.label)).map((c) => `${c.value} ${c.label}`).join(" · ")}
        </p>
      ) : null}

      {groups.length ? (
        <div className="nscout-block">
          <span className="nscout-lab">Attribute ratings</span>
          <div className="nscout-groups">
            {groups.map((g, gi) => {
              const a = avg(g);
              const open = openGroup === null ? gi === 0 : openGroup === g.title;
              return (
                <div key={g.title} className={`nscout-group${open ? " is-open" : ""}`}>
                  <button type="button" className="nscout-group-head" onClick={() => setOpenGroup(open ? "" : g.title)} aria-expanded={open}>
                    <span>{g.title}</span>
                    <i>
                      <b className={tone(a)} style={{ width: `${Math.max(4, Math.min(100, ((a - 40) / 59) * 100))}%` }} />
                    </i>
                    <strong className={tone(a)}>{a}</strong>
                  </button>
                  {open ? (
                    <div className="nscout-rows">
                      {g.rows.map((r) => (
                        <div key={r.id || r.label} className="nscout-row">
                          <span>{r.label}</span>
                          <i>
                            <b className={tone(r.v)} style={{ width: `${Math.max(4, Math.min(100, ((Number(r.v) - 40) / 59) * 100))}%` }} />
                          </i>
                          <strong className={tone(r.v)}>{r.v}</strong>
                        </div>
                      ))}
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
          <p className="nscout-hint">Tap a group to see every rating.</p>
        </div>
      ) : loading ? (
        <p className="nscout-hint">Loading ratings…</p>
      ) : null}
    </section>
  );
}
