import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import { getDraftCombineState, submitCombineMeeting } from "../../services/franchiseService";
import { safeArray } from "../shared/eventHelpers";

/* Draft Combine — one screen: movers, top performers, full results table, inline detail. */

const STANDOUT = 85;
const RED_FLAG = 15;

function fmtTest(cat, v) {
  if (v === null || v === undefined || v === "") return "—";
  if (cat?.id === "height" || cat?.id === "wingspan") {
    const n = Number(v);
    return `${Math.floor(n / 12)}'${(n % 12).toFixed(n % 1 ? 1 : 0)}"`;
  }
  const d = Number(cat?.decimals ?? 1);
  return Number(v).toFixed(d);
}

const getId = (p) => String(p?.key || p?.prospect_id || p?.id || p?.name || "");
const getName = (p) => p?.name || p?.prospect_name || p?.full_name || "—";

function rankChange(p) {
  if (p?.combine_rank_change != null) return Number(p.combine_rank_change) || 0;
  return Number(p?.combine_stock_delta) || 0;
}

function cellFor(p, c) {
  const t = p?.tests?.[c.id];
  if (t) return { v: t.value, pct: t.pct };
  const m = p?.measurements?.[c.id];
  return { v: m, pct: p?.measurements?.[`${c.id}_pct`] };
}

function pctTone(pct, kind) {
  if (pct == null || kind === "measurement") return "";
  if (pct >= STANDOUT) return "hi";
  if (pct <= RED_FLAG) return "lo";
  return "";
}

function moverReason(p) {
  const t = p?.combine_stock_test;
  const base = p?.combine_stock_reason || p?.stock_reason || "";
  if (t && /test/i.test(base)) return `${t.short || t.label} ${t.value}, ${
      t.pct >= 99 ? "best in class" : t.pct <= 1 ? "last in class" : t.pct >= 50 ? `top ${100 - t.pct}%` : `bottom ${t.pct}%`
    }`;
  // A faller who "met expectations" dropped because others tested past him; say that.
  if ((!base || /met expectations/i.test(base)) && rankChange(p) < 0) return "Tested fine, others moved past him";
  return base || "Met expectations";
}

const ord = (n) => {
  const v = Math.abs(Number(n)) % 100;
  return `${n}${v > 10 && v < 14 ? "th" : ["th", "st", "nd", "rd"][v % 10] || "th"}`;
};

/** His best and worst fitness test, as "Bench 16 reps (94th)". */
function testExtremes(p, fitness) {
  const scored = fitness.map((c) => ({ c, ...cellFor(p, c) })).filter((x) => x.pct != null).sort((x, y) => y.pct - x.pct);
  return { best: scored[0] || null, worst: scored.length > 1 ? scored[scored.length - 1] : null };
}

function DetailPanel({ p, catalog, meeting, meetingLoading, onMeeting }) {
  if (!p) return <p className="cmb-none">Pick a prospect to see all his results.</p>;
  const d = rankChange(p);
  const med = p.medical || {};
  const tests = catalog.map((c) => ({ c, ...cellFor(p, c) })).filter((x) => x.v != null);
  return (
    <div className="cmb-file__body">
      <h2>{getName(p)}</h2>
      <p className="cmb-file__line">{[p.position, p.league_display || p.league].filter(Boolean).join(" · ")}</p>
      <dl className="cmb-file__top">
        <div>
          <dt>Draft rank</dt>
          <dd>#{p.post_combine_rank || p.rank || "—"}</dd>
          <small className={d > 0 ? "is-up" : d < 0 ? "is-down" : ""}>{d ? `${d > 0 ? "Up" : "Down"} ${Math.abs(d)} here` : "Did not move"}</small>
        </div>
        <div>
          <dt>Athletic score</dt>
          <dd>{p.athletic_pct ?? "—"}</dd>
          <small>{p.athletic_rank ? `${ord(p.athletic_rank)} best here` : "out of 100"}</small>
        </div>
        <div>
          <dt>Interview</dt>
          <dd>{p.interview_score ?? "—"}</dd>
          <small>out of 100</small>
        </div>
      </dl>
      {d ? <p className="cmb-file__why">{moverReason(p)}</p> : null}
      {p.medical_risk_level && p.medical_risk_level !== "Low" ? (
        <p className="cmb-file__why is-bad">Medical risk: {String(p.medical_risk_level).toLowerCase()}{med.note ? `. ${med.note}` : ""}</p>
      ) : null}
      <h3>Every test, against this class</h3>
      <ul className="cmb-tests">
        {tests.map(({ c, v, pct }) => (
          <li key={c.id} className={pctTone(pct, c.kind)}>
            <span>{c.label}</span>
            <i aria-hidden="true"><s style={{ width: `${Math.max(3, pct ?? 0)}%` }} /></i>
            <b>{fmtTest(c, v)}{c.unit && c.id !== "height" && c.id !== "wingspan" ? ` ${c.unit}` : ""}</b>
          </li>
        ))}
      </ul>
      {meeting ? (
        meeting.already_met ? (
          <p className="cmb-file__why">You have already met him.</p>
        ) : (
          <div className="cmb-meet">
            <button type="button" className="cmb-go" disabled={!!meetingLoading} onClick={() => onMeeting(meeting.prospect_id, "interview")}>
              Interview him
            </button>
            <button type="button" className="cmb-alt" disabled={!!meetingLoading} onClick={() => onMeeting(meeting.prospect_id, "dinner")}>
              Take him to dinner
            </button>
          </div>
        )
      ) : null}
    </div>
  );
}

export default function DraftCombine({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const gameUI = useGameUI();
  const { setFranchiseState } = gameUI;
  const initial = franchiseState?.draft_combine || eventData?.draft_combine || {};

  const [combine, setCombine] = useState(initial);
  const [loading, setLoading] = useState(!initial?.completed);
  const [meetingLoading, setMeetingLoading] = useState("");
  const [meetingNote, setMeetingNote] = useState("");
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [sortKey, setSortKey] = useState("combine");
  const [desc, setDesc] = useState(true);

  useEffect(() => {
    if (initial?.completed) return undefined;
    let cancelled = false;
    (async () => {
      try {
        const res = await getDraftCombineState();
        if (cancelled) return;
        if (res?.state) setFranchiseState(res.state);
        if (res?.draft_combine) setCombine(res.draft_combine);
      } catch (e) {
        if (!cancelled) setError(e?.message || "Failed to load combine");
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [initial?.completed, setFranchiseState]);

  const prospects = safeArray(combine.prospects);
  const catalog = safeArray(combine.test_catalog);
  const fitness = useMemo(() => catalog.filter((c) => c.kind !== "measurement"), [catalog]);
  const meetings = safeArray(combine.meeting_options);
  const risers = safeArray(combine.late_risers);
  const fallers = safeArray(combine.late_fallers);

  const byId = useMemo(() => new Map(prospects.map((p) => [getId(p), p])), [prospects]);
  

  const leaders = useMemo(
    () =>
      fitness
        .map((c) => {
          let best = null;
          prospects.forEach((p) => {
            const t = p?.tests?.[c.id];
            if (t?.pct != null && (!best || t.pct > best.t.pct)) best = { p, t };
          });
          return best ? { c, ...best } : null;
        })
        .filter(Boolean),
    [fitness, prospects]
  );

  const sorted = useMemo(() => {
    const val = (p) => {
      if (sortKey === "combine") return Number(p.athletic_pct ?? -1);
      if (sortKey === "rank") return -Number(p.post_combine_rank || p.rank || 999);
      if (sortKey === "move") return rankChange(p);
      const c = catalog.find((x) => x.id === sortKey);
      const { v, pct } = cellFor(p, c || { id: sortKey });
      if (pct != null) return Number(pct);
      return v != null ? Number(v) : -1;
    };
    return [...prospects].sort((a, b) => (val(b) - val(a)) * (desc ? 1 : -1));
  }, [prospects, catalog, sortKey, desc]);

  const selected = byId.get(selectedId) || sorted[0] || null;
  const meeting = selected ? meetings.find((m) => String(m.prospect_id) === getId(selected)) || null : null;
  const sortBy = (id) => (sortKey === id ? setDesc(!desc) : (setSortKey(id), setDesc(true)));

  const runMeeting = useCallback(
    async (prospectId, meetingType) => {
      if (!prospectId) return;
      setMeetingLoading(`${prospectId}-${meetingType}`);
      setError("");
      setMeetingNote("");
      try {
        const res = await submitCombineMeeting({ prospect_id: prospectId, meeting_type: meetingType });
        if (res?.state) setFranchiseState(res.state);
        if (res?.draft_combine) setCombine(res.draft_combine);
        const r = res?.meeting_result || res?.result || res?.impression || res?.draft_combine?.last_meeting_result;
        setMeetingNote(r?.summary || r?.note || r?.message || `${meetingType} logged`);
      } catch (e) {
        setError(e?.response?.data?.detail || e?.message || "Meeting failed");
      } finally {
        setMeetingLoading("");
      }
    },
    [setFranchiseState]
  );

  const navigate = (screen) => {
    if (typeof gameUI?.setScreen === "function") gameUI.setScreen(screen);
  };
  const handleBack = () => (onBack ? onBack() : navigate(SCREENS.CALENDAR));

  const mover = (p) => {
    const d = rankChange(p);
    return (
      <li key={getId(p)}>
        <button type="button" onClick={() => setSelectedId(getId(p))}>
          <b className={d > 0 ? "is-up" : "is-down"}>{d > 0 ? "▲" : "▼"} {Math.abs(d)}</b>
          <strong>{getName(p)}</strong>
          <span>now #{p?.post_combine_rank ?? p?.rank ?? "—"}</span>
          <em>{moverReason(p)}</em>
        </button>
      </li>
    );
  };

  return (
    <div className="cmb-root">
      <header className="cmb-top">
        <button type="button" className="cmb-hub" onClick={handleBack}>
          {onBack ? "Hub" : "Calendar"}
        </button>
        <h1>Draft Combine</h1>
        <p>{loading ? "Loading the results" : `${combine.invite_count || prospects.length} prospects tested`}</p>
        {onContinue ? (
          <button type="button" className="cmb-go" disabled={loading} onClick={onContinue}>
            Go to the draft
          </button>
        ) : null}
      </header>

      {error ? <p className="cmb-error">{error}</p> : null}

      <main className="cmb-page">
        <div className="cmb-main">
          <section className="cmb-moves">
            <div className="is-up">
              <h2>Helped himself</h2>
              {risers.length ? <ul>{risers.map(mover)}</ul> : <p className="cmb-none">Nobody climbed the board.</p>}
            </div>
            <div className="is-down">
              <h2>Hurt himself</h2>
              {fallers.length ? <ul>{fallers.map(mover)}</ul> : <p className="cmb-none">Nobody dropped.</p>}
            </div>
          </section>

          <section className="cmb-list">
            <header>
              <h2>All results</h2>
              <div className="cmb-sort" role="group" aria-label="Sort by">
                {[
                  ["combine", "Best athletes"],
                  ["rank", "Draft rank"],
                  ["move", "Biggest risers"],
                ].map(([id, label]) => (
                  <button key={id} type="button" className={sortKey === id ? "is-on" : ""} aria-pressed={sortKey === id} onClick={() => sortBy(id)}>
                    {label}
                  </button>
                ))}
                <select aria-label="Sort by one test" value={catalog.some((c) => c.id === sortKey) ? sortKey : ""} onChange={(e) => e.target.value && (setSortKey(e.target.value), setDesc(true))}>
                  <option value="">One test…</option>
                  {catalog.map((c) => (
                    <option key={c.id} value={c.id}>{c.label}</option>
                  ))}
                </select>
              </div>
            </header>
            {!prospects.length || !catalog.length ? (
              <p className="cmb-none">{loading ? "Loading the results." : "Results appear once the combine has run."}</p>
            ) : (
              <>
                <div className="cmb-row is-head" aria-hidden="true">
                  <span>Draft rank</span>
                  <span>Prospect</span>
                  <span>Size</span>
                  <span>Athletic score</span>
                  <span>Best test</span>
                  <span>Weakest test</span>
                </div>
                {sorted.map((p) => {
                  const d = rankChange(p);
                  const { best, worst } = testExtremes(p, fitness);
                  const one = catalog.find((c) => c.id === sortKey);
                  const show = one ? { c: one, ...cellFor(p, one) } : best;
                  const h = catalog.find((c) => c.id === "height");
                  const w = catalog.find((c) => c.id === "weight");
                  const on = selected && getId(selected) === getId(p);
                  const risky = p.medical_risk_level && p.medical_risk_level !== "Low";
                  return (
                    <button key={getId(p)} type="button" className={`cmb-row${on ? " is-on" : ""}`} aria-pressed={!!on} onClick={() => setSelectedId(getId(p))}>
                      <span className="cmb-rank">
                        #{p.post_combine_rank || p.rank || "—"}
                        {d ? <i className={d > 0 ? "is-up" : "is-down"}>{d > 0 ? "▲" : "▼"}{Math.abs(d)}</i> : null}
                      </span>
                      <span className="cmb-who">
                        <strong>{getName(p)}</strong>
                        <small>
                          {[p.position, p.league_display || p.league].filter(Boolean).join(" · ")}
                          {risky ? <i className="is-down">{p.medical_risk_level} medical risk</i> : null}
                        </small>
                      </span>
                      <span className="cmb-size">
                        {h ? fmtTest(h, cellFor(p, h).v) : ""}
                        {w && cellFor(p, w).v != null ? <small>{fmtTest(w, cellFor(p, w).v)} lb</small> : null}
                      </span>
                      <span className={`cmb-ath ${pctTone(p.athletic_pct, "fitness")}`}>
                        <b>{p.athletic_pct ?? "—"}</b>
                        <i aria-hidden="true"><s style={{ width: `${Math.max(3, p.athletic_pct ?? 0)}%` }} /></i>
                      </span>
                      <span className="cmb-test is-up">
                        {show ? <>{show.c.short || show.c.label}<small>{fmtTest(show.c, show.v)}{show.pct != null ? `, ${ord(show.pct)} percentile` : ""}</small></> : "—"}
                      </span>
                      <span className="cmb-test is-down">
                        {worst ? <>{worst.c.short || worst.c.label}<small>{fmtTest(worst.c, worst.v)}, {ord(worst.pct)} percentile</small></> : "—"}
                      </span>
                    </button>
                  );
                })}
              </>
            )}
          </section>
        </div>

        <aside className="cmb-side">
          <section className="cmb-file">
            <DetailPanel p={selected} catalog={catalog} meeting={meeting} meetingLoading={meetingLoading} onMeeting={runMeeting} />
            {meetingNote ? <p className="cmb-file__why">{meetingNote}</p> : null}
          </section>
          {leaders.length ? (
            <details className="cmb-winners" open>
              <summary>Who won each test</summary>
              <ul>
                {leaders.map(({ c, p, t }) => (
                  <li key={c.id}>
                    <button type="button" onClick={() => setSelectedId(getId(p))}>
                      <span>{c.label}</span>
                      <strong>{getName(p)}</strong>
                      <em>{fmtTest(c, t.value)} {c.unit || ""}</em>
                    </button>
                  </li>
                ))}
              </ul>
            </details>
          ) : null}
        </aside>
      </main>
    </div>
  );
}
