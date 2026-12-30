/**
 * Franchise Identity: the club's headquarters.
 *
 *   Overview      the look on a turntable, the leadership group and the club's record
 *   Design Studio jerseys, logo maker, arena, locker room and showcase (DesignStudio)
 *   Brand & Sales what the look sells and every place the identity reaches the sim
 *   Captaincy     the leadership group and what the letters do
 *   Club Story    declared philosophy, identity versions and retired numbers
 *
 * Rebrands are drafted locally: nothing reaches the save until "Apply" / "Confirm", which
 * sends the whole identity once (backend validates, then appends one version). The Studio
 * previews the merch effect of a draft live (debounced, nothing saved).
 */
import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { getTeamLogoSrc } from "../utils/teamLogos";
import { CrestSVG, contrastRatio } from "../components/legacy/crest";
import DesignStudio, { JerseyFlat, SLOT_META } from "../components/legacy/DesignStudio";
import { backdropFor } from "../components/legacy/jerseyKits";
import "../components/legacy/identity.css";
import { apiError, legacyApi, seasonLabel, setLegacyFocus } from "../components/legacy/legacyApi";

const UniformStudio3D = React.lazy(() => import("../components/legacy/UniformStudio3D"));

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "studio", label: "Design Studio" },
  { id: "sales", label: "Brand & Sales" },
  { id: "captaincy", label: "Captaincy" },
  { id: "club", label: "Club Story" },
];
const SLOT_ORDER = ["home", "away", "alternate", "heritage_classic", "winter_classic", "stadium_series"];
const clone = (x) => JSON.parse(JSON.stringify(x));
const plural = (n, w) => `${n} ${w}${Number(n) === 1 ? "" : "s"}`;
const fmtM = (m, d = 1) => (Number.isFinite(Number(m)) ? `$${Number(m).toFixed(d)}M` : "—");
const signedM = (m) => (Number.isFinite(Number(m)) ? `${Number(m) >= 0 ? "+" : "−"}$${Math.abs(Number(m)).toFixed(1)}M` : "—");
const UNIT_FMT = {
  "$M": (v) => signedM(v), pts: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)} pts`, "%": (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`,
  goals: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)} goals/gm`, "morale/wk": (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} / wk`,
  players: (v) => plural(Math.round(v), "player"),
};
const fmtUnit = (r) => (UNIT_FMT[r.unit] || ((v) => String(v)))(Number(r.value));
const CREATIVE_TIPS = [
  ["distinct", "Give home and away their own details"], ["stripes", "Signature hem stripes"], ["pattern", "A body pattern"],
  ["chest_band", "A chest band"], ["numbers", "A number treatment"], ["texture", "A fabric finish"], ["alternate", "A third jersey"],
  ["specials", "A special-event kit"], ["crest", "An original crest"], ["crest_icon", "An emblem from the icon library"],
  ["ring_text", "Ring lettering on the crest"], ["pixel_patch", "A pixel shoulder patch"], ["emblem", "A shoulder emblem"],
  ["wordmark", "A chest wordmark"], ["vintage", "A vintage wash"], ["laces", "A laced collar"],
];
const AREA_ORDER = ["Merch", "People", "Fans", "Gate", "On ice", "Free agency", "Room"];

function crestFor(identity, fallbackLogo, size = 120) {
  return identity?.use_custom_crest ? <CrestSVG crest={identity.crest} size={size} /> : fallbackLogo ? <img src={fallbackLogo} alt="" className="lh-logo-img" /> : <CrestSVG crest={identity?.crest} size={size} />;
}

function Row({ label, value, sub, onOpen }) {
  if (value == null || value === "") return null;
  return (
    <div className={`fi-row ${onOpen ? "is-link" : ""}`} onClick={onOpen} role={onOpen ? "button" : undefined} tabIndex={onOpen ? 0 : undefined}>
      <span>{label}</span>
      <b>{value}{sub ? <small>{sub}</small> : null}</b>
    </div>
  );
}

export default function FranchiseIdentity() {
  const { setScreen, refreshFranchise } = useGameUI();
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [tab, setTab] = useState("overview");
  const [draft, setDraft] = useState(null);
  const [undo, setUndo] = useState([]);
  const [redo, setRedo] = useState([]);
  const [focus, setFocus] = useState(null);
  const [outdoorGames, setOutdoorGames] = useState(null);
  const [unveiled, setUnveiled] = useState(null);
  const [review, setReview] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState("");
  const [preview, setPreview] = useState({ name: null, number: 19, letter: "C" });
  const [brand, setBrand] = useState(null);
  const [brandDraft, setBrandDraft] = useState(null);
  const [overSlot, setOverSlot] = useState("home");
  const [spin, setSpin] = useState(true);
  const reqRef = useRef(null);

  const load = useCallback(() => {
    setErr("");
    legacyApi.brand().then(setBrand).catch(() => {});
    return legacyApi.identity().then(setData).catch((e) => setErr(apiError(e)));
  }, []);
  useEffect(() => {
    load();
    legacyApi.outdoorGames().then(setOutdoorGames).catch(() => {});
    try {
      const raw = sessionStorage.getItem("ds-focus");
      if (raw) {
        sessionStorage.removeItem("ds-focus");
        const f = JSON.parse(raw);
        setFocus({ slot: f.slot || "home", mode: f.mode || "jersey" });
        setTab("studio");
      }
    } catch {
      /* no focus */
    }
  }, [load]);

  const saved = data?.identity;
  const editing = draft != null;
  const ident = draft || saved;
  const logo = useMemo(() => getTeamLogoSrc(data?.original_identity?.abbreviation || ""), [data]);

  // Live merch projection for the draft (debounced like the 3D-Modeler rebuild).
  useEffect(() => {
    if (!draft) {
      setBrandDraft(null);
      return undefined;
    }
    let alive = true;
    const t = setTimeout(() => { legacyApi.brandPreview(draft).then((x) => alive && setBrandDraft(x)).catch(() => {}); }, 450);
    return () => { alive = false; clearTimeout(t); };
  }, [draft]);

  // On a phone the tab row scrolls sideways: keep the open tab in view.
  const tabsRef = useRef(null);
  useEffect(() => {
    const row = tabsRef.current;
    const on = row?.querySelector(".is-on");
    if (on) row.scrollLeft = on.offsetLeft - (row.clientWidth - on.offsetWidth) / 2;
  }, [tab, data]);
  // The sweater always carries a name: the captain's, else the best seller's, until one is typed in.
  const starName = data?.captains?.captain?.name || brand?.brand?.top_sellers?.[0]?.name || "Player";
  const shownPreview = useMemo(() => ({ ...preview, name: preview.name ?? String(starName).split(" ").slice(-1)[0].slice(0, 16) }), [preview, starName]);

  const edit = (fn) => {
    if (!data?.is_user_team) return;
    if (!draft) reqRef.current = `rb-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
    const base = draft || clone(saved);
    const next = clone(base);
    fn(next);
    setUndo((u) => [...u.slice(-49), base]);
    setRedo([]);
    setDraft(next);
  };
  const doUndo = () => {
    if (!undo.length) return;
    setRedo((r) => [...r, draft || clone(saved)]);
    setDraft(undo[undo.length - 1]);
    setUndo(undo.slice(0, -1));
  };
  const doRedo = () => {
    if (!redo.length) return;
    setUndo((u) => [...u, draft || clone(saved)]);
    setDraft(redo[redo.length - 1]);
    setRedo(redo.slice(0, -1));
  };
  const unveil = async ({ slots, occasion }) => {
    if (!draft) return;
    setSaving(true);
    setErr("");
    try {
      const out = await legacyApi.unveil(draft, slots, occasion, reqRef.current);
      setUnveiled({ ...out, occasion, projected: brandDraft?.brand || null });
      setDraft(null);
      setUndo([]);
      setRedo([]);
      await load();
      refreshFranchise?.();
    } catch (e) {
      setErr(apiError(e));
    } finally {
      setSaving(false);
    }
  };
  const discard = () => {
    setDraft(null);
    setUndo([]);
    setRedo([]);
    setReview(false);
  };
  const warnings = useMemo(() => {
    if (!ident) return [];
    const w = [];
    if (contrastRatio(ident.colors.primary, ident.colors.secondary) < 1.6) w.push("Primary and secondary are too close to tell apart.");
    SLOT_ORDER.forEach((k) => {
      const u = ident.uniforms?.[k];
      if (u && contrastRatio(u.number_color, u.body) < 2) w.push(`${SLOT_META[k]?.label || k} numbers are hard to read against the jersey.`);
    });
    if (!/^[A-Z]{2,4}$/.test(ident.abbreviation || "")) w.push("Abbreviation must be 2-4 capital letters.");
    return w;
  }, [ident]);
  const changed = useMemo(() => {
    if (!draft || !saved) return [];
    return Object.keys(draft).filter((k) => JSON.stringify(draft[k]) !== JSON.stringify(saved[k]));
  }, [draft, saved]);
  const confirm = async () => {
    setSaving(true);
    setErr("");
    try {
      const out = await legacyApi.rebrand(draft, "Rebrand from Franchise Identity", reqRef.current);
      setNotice(out.unchanged ? "Nothing changed." : `Identity v${out.version} saved: ${out.changed?.join(", ")}.`);
      setDraft(null);
      setUndo([]);
      setReview(false);
      await load();
      refreshFranchise?.();
    } catch (e) {
      setErr(apiError(e));
    } finally {
      setSaving(false);
    }
  };

  if (err && !data) {
    return <div className="lh-screen fi-screen"><div className="fi-empty">{err}<button type="button" className="dd-btn" onClick={load}>Retry</button></div></div>;
  }
  if (!data || !ident) return <div className="lh-screen fi-screen"><div className="fi-empty">Opening the front office…</div></div>;

  const s = data.summary || {};
  const cap = data.captains?.captain;
  const alts = data.captains?.alternates || [];
  const era = (data.eras || []).slice(-1)[0];
  const b = brand?.brand;
  const openPlayer = (pid) => {
    setLegacyFocus({ type: "player", player_id: pid });
    setScreen(SCREENS.LEGACY_HALL);
  };
  const game = (outdoorGames?.events || []).find((e) => e && e.user_involved && e.status !== "final");

  return (
    <div className={`lh-screen fi-screen fi-tab-${tab}`} style={{ "--team-1": ident.colors.primary, "--team-2": ident.colors.secondary, "--team-3": ident.colors.accent, "--team-4": ident.colors.neutral }}>
      <div className="fi-backdrop" aria-hidden="true"><i className="fi-backdrop__lights" /><i className="fi-backdrop__crowd" /><i className="fi-backdrop__boards" /><i className="fi-backdrop__ice" /></div>
      <header className="fi-top">
        <button type="button" className="fi-back" onClick={() => (editing ? setReview(true) : setScreen(SCREENS.HUB))}>{editing ? "Review" : "Back"}</button>
        <div className="fi-top__crest">{crestFor(ident, logo, 72)}</div>
        <div className="fi-top__title">
          <span>Franchise Identity{editing ? " · draft open" : ""}</span>
          <h1>{ident.name}</h1>
          <small>{ident.abbreviation} · identity v{data.current_version}{era ? ` · ${era.label}` : ""}</small>
        </div>
        <nav ref={tabsRef} className="fi-tabs" aria-label="Identity sections">
          {TABS.map((t) => <button key={t.id} type="button" className={tab === t.id ? "is-on" : ""} onClick={() => setTab(t.id)}>{t.label}</button>)}
        </nav>
      </header>

      {notice ? <div className="fi-toast" onClick={() => setNotice("")}>{notice}</div> : null}
      {err ? <div className="fi-toast is-err" onClick={() => setErr("")}>{err}</div> : null}
      {game && tab !== "studio" && data.is_user_team ? (
        <div className="fi-callout">
          <b>{game.title}</b>
          <span>{game.away?.abbr} @ {game.home?.abbr} · {game.iso} · {ident.uniforms?.[game.key] ? "Your jersey is set." : "The league wants a one-off jersey."}</span>
          <button type="button" onClick={() => { setFocus({ slot: game.key, mode: "jersey" }); setTab("studio"); }}>{ident.uniforms?.[game.key] ? "Edit it" : "Design it"}</button>
        </div>
      ) : null}

      {tab === "overview" && (
        <section className="fi-ov">
          <div className="fi-ov__stage" style={backdropFor("auto", ident.uniforms[overSlot] || ident.uniforms.home, ident.colors).style}>
            <Suspense fallback={<div className="lh-studio-canvas" />}>
              <UniformStudio3D uniform={ident.uniforms[overSlot] || ident.uniforms.home} crest={ident.use_custom_crest ? ident.crest : null} crestFallbackSrc={ident.use_custom_crest ? null : logo}
                preview={{ ...shownPreview, letter: cap ? "C" : preview.letter }} view="front" height="100%" autoRotate={spin} />
            </Suspense>
            <div className="fi-rack">
              {SLOT_ORDER.filter((k) => ident.uniforms?.[k]).map((k) => (
                <button key={k} type="button" className={overSlot === k ? "is-on" : ""} onClick={() => setOverSlot(k)}>
                  <JerseyFlat u={ident.uniforms[k]} side="front" crest={ident.use_custom_crest ? ident.crest : null} logo={ident.use_custom_crest ? null : logo} preview={shownPreview} uid={`ov-${k}`} />
                  <span>{SLOT_META[k]?.label || k}</span>
                </button>
              ))}
              <button type="button" className="fi-rack__tool" onClick={() => setSpin(!spin)}>{spin ? "Pause" : "Spin"}</button>
              <button type="button" className="fi-rack__tool" onClick={() => { setFocus({ slot: overSlot, mode: "locker" }); setTab("studio"); }}>Locker room</button>
            </div>
          </div>
          <div className="fi-ov__info">
            <div className="fi-sec">
              <span className="fi-kicker">The look</span>
              <div className="fi-swatches">
                {["primary", "secondary", "accent", "neutral"].map((k) => <span key={k} style={{ "--sw": ident.colors[k] }}><i />{k}</span>)}
              </div>
              {b ? (
                <div className="fi-strip" onClick={() => setTab("sales")} role="button" tabIndex={0}>
                  <span className={`fi-grade is-${b.rating?.grade}`}>{b.rating?.grade}</span>
                  <span><small>Jersey &amp; merch</small><b>{fmtM(b.total_m)}</b></span>
                  <span><small>Store rank</small><b>#{brand.rank} of {brand.of}</b></span>
                  <span><small>Revenue effect</small><b className={Number(b.revenue_delta_m) >= 0 ? "is-up" : "is-down"}>{signedM(b.revenue_delta_m)}</b></span>
                  <span><small>Top seller</small><b>{b.top_sellers?.[0]?.name || "—"}</b></span>
                </div>
              ) : null}
            </div>
            <div className="fi-sec">
              <span className="fi-kicker">Leadership</span>
              {cap ? (
                <div className="fi-leader" onClick={() => setTab("captaincy")} role="button" tabIndex={0}>
                  <span className="fi-letter">C</span>
                  <div>
                    <b>{cap.name}</b>
                    <small>Captain since {seasonLabel(cap.start_season)}{alts.length ? ` · A: ${alts.map((a) => a.name).join(", ")}` : ""}</small>
                  </div>
                </div>
              ) : (
                <div className="fi-leader is-empty" onClick={() => setTab("captaincy")} role="button" tabIndex={0}>
                  <span className="fi-letter">?</span>
                  <div><b>No captain</b><small>A leaderless room loses morale every week and gets no edge on the ice. Name one.</small></div>
                </div>
              )}
            </div>
            <div className="fi-sec fi-sec--grow">
              <span className="fi-kicker">The club · {s.championships?.length || 0} {s.championships?.length === 1 ? "title" : "titles"} · {s.playoff_appearances ?? 0} playoff {s.playoff_appearances === 1 ? "season" : "seasons"}</span>
              <Row label="In the save since" value={data.first_season_in_save ? seasonLabel(data.first_season_in_save) : null} />
              <Row label="Philosophy" value={data.philosophy?.declared_label || "Not declared"} sub={data.philosophy?.conflict || null} onOpen={() => setTab("club")} />
              <Row label="Best season" value={s.best_season ? `${s.best_season.label}: ${s.best_season.pts} pts` : null} />
              <Row label="Most games" value={s.most_games ? `${s.most_games.name} · ${s.most_games.gp} GP` : null} onOpen={s.most_games ? () => openPlayer(s.most_games.player_id) : null} />
              <Row label="Top homegrown" value={s.top_homegrown ? `${s.top_homegrown.name} · ${s.top_homegrown.pts} pts` : null} onOpen={s.top_homegrown ? () => openPlayer(s.top_homegrown.player_id) : null} />
              <Row label="Longest-serving" value={s.longest_serving_active ? `${s.longest_serving_active.name} · ${plural(s.longest_serving_active.seasons, "season")}` : null} onOpen={s.longest_serving_active ? () => openPlayer(s.longest_serving_active.player_id) : null} />
              <Row label="Playoff streak" value={s.longest_playoff_streak ? plural(s.longest_playoff_streak, "season") : null} />
              <span className="fi-kicker">Recent history</span>
              {(s.recent_events || []).length === 0 ? <p className="fi-muted">{s.coverage_note}</p> : null}
              <ol className="fi-timeline">
                {(s.recent_events || []).slice(0, 5).map((e) => <li key={e.id}><b>{seasonLabel(e.season)}</b>{e.headline}</li>)}
              </ol>
            </div>
            <div className="fi-actions">
              <button type="button" className="fi-btn is-primary" onClick={() => setTab("studio")}>Open the Design Studio</button>
              {data.is_user_team ? <DeskButton name="thirds">Third jersey nights</DeskButton> : null}
              {data.is_user_team ? <OfficeButton tabs={["building", "naming", "tradition"]}>Your building</OfficeButton> : null}
              <button type="button" className="fi-btn" onClick={() => { setLegacyFocus({ type: "franchise" }); setScreen(SCREENS.LEGACY_HALL); }}>Legacy Hall</button>
            </div>
          </div>
        </section>
      )}

      {tab === "studio" && (
        <DesignStudio
          ident={ident}
          options={data.options}
          canEdit={!!data.is_user_team}
          edit={edit}
          onUndo={doUndo}
          onRedo={doRedo}
          canUndo={undo.length > 0}
          canRedo={redo.length > 0}
          logo={logo}
          preview={shownPreview}
          setPreview={setPreview}
          initialSlot={focus?.slot}
          initialMode={focus?.mode}
          outdoorGames={outdoorGames}
          clubLook={data.club_look}
          brand={draft ? brandDraft || brand : brand}
          onUnveil={unveil}
          saving={saving}
          dirtyCount={changed.length}
          titles={(data.summary?.championships || []).length}
          versions={data.versions || []}
          history={{ summary: data.summary, retired_numbers: data.retired_numbers, captains: data.captains, versions: data.versions, first_season_in_save: data.first_season_in_save, rivals: data.rivals }}
        />
      )}

      {tab === "sales" && <BrandPanel brand={brand} openPlayer={openPlayer} onStudio={() => setTab("studio")} onCaptaincy={() => setTab("captaincy")} />}
      {tab === "captaincy" && <CaptaincyPanel onSaved={load} onError={setErr} canEdit={data.is_user_team} openPlayer={openPlayer} brand={brand} onNotice={setNotice} />}
      {tab === "club" && <ClubStory data={data} logo={logo} onSaved={load} onError={setErr} openPlayer={openPlayer} />}

      {unveiled ? <UnveilModal unveiled={unveiled} saved={saved} ident={ident} logo={logo} brand={brand} onClose={() => setUnveiled(null)} /> : null}

      {review && draft ? (
        <div className="fi-modal" role="dialog" aria-modal="true" aria-label="Review rebrand">
          <div className="fi-modal__card">
            <span className="fi-kicker">Review the draft</span>
            <h2>Changing {changed.join(", ") || "nothing"}</h2>
            <div className="fi-compare">
              <div>{crestFor(saved, logo, 96)}<b>{saved.name}</b><small>now · v{data.current_version}</small></div>
              <span>→</span>
              <div>{crestFor(draft, logo, 96)}<b>{draft.name !== saved.name ? draft.name : "Same name"}</b><small>proposed</small></div>
            </div>
            {brandDraft?.brand ? (
              <p className="fi-modal__note">Projected jersey &amp; merch <b>{fmtM(brandDraft.brand.total_m)}</b> ({signedM(brandDraft.delta_vs_live_m)} vs the live look), look {brandDraft.brand.rating?.grade} {brandDraft.brand.rating?.score}/100.</p>
            ) : null}
            <p className="fi-modal__small">The franchise keeps its id, roster, contracts and records. Ratings don't change, but the look moves jersey sales, the fan baseline and free-agent pull. Three rebrands in three seasons brings fatigue.</p>
            {warnings.length ? <ul className="fi-warn">{warnings.map((w) => <li key={w}>{w}</li>)}</ul> : null}
            <div className="fi-modal__actions">
              <button type="button" className="fi-btn" onClick={() => setReview(false)}>Keep editing</button>
              <button type="button" className="fi-btn is-warn" onClick={discard}>Discard</button>
              <button type="button" className="fi-btn is-primary" disabled={saving || !changed.length} onClick={confirm}>{saving ? "Saving…" : "Confirm rebrand"}</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function UnveilModal({ unveiled, saved, ident, logo, brand, onClose }) {
  const shown = unveiled.identity || saved || {};
  const r = unveiled.rating;
  const look = unveiled.club_look;
  const occ = unveiled.occasion ? String(unveiled.occasion).replace(/^new\s+/i, "").replace(/^./, (c) => c.toUpperCase()) : "New look";
  return (
    <div className="fi-modal" role="dialog" aria-modal="true" aria-label="Unveil reaction" onClick={onClose}>
      <div className="fi-modal__card fi-unveil" onClick={(e) => e.stopPropagation()}>
        <div className="fi-unveil__mark">
          {crestFor(shown, logo, 150)}
          <b>{shown.name || ident.name}</b>
          <small>{occ}</small>
        </div>
        <div className="fi-unveil__body">
          <span className="fi-kicker">The unveil</span>
          {r ? (
            <div className="fi-unveil__verdict">
              <span className={`fi-grade is-${r.grade}`}>{r.grade}</span>
              <div><h2>{r.verdict}</h2><p>Fans graded it {r.score}/100</p></div>
            </div>
          ) : <h2>Saved</h2>}
          {r?.notes?.length ? <ul className="fi-unveil__notes">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul> : null}
          <dl className="fi-unveil__stats">
            {look ? <div><dt>Home ice</dt><dd>{Number(look.home_edge) >= 0 ? "+" : ""}{Number(look.home_edge).toFixed(2)} goals a game</dd></div> : null}
            {look ? <div><dt>Tickets &amp; merch</dt><dd>{((Number(look.gate_mult) - 1) * 100) >= 0 ? "+" : ""}{((Number(look.gate_mult) - 1) * 100).toFixed(1)}%</dd></div> : null}
            {brand?.brand ? <div><dt>Jersey sales</dt><dd>{fmtM(brand.brand.total_m)} · #{brand.rank} in the league</dd></div> : null}
            <div><dt>Identity</dt><dd>v{unveiled.version} live{unveiled.changed?.length ? ` · ${unveiled.changed.join(", ")}` : ""}</dd></div>
          </dl>
          <button type="button" className="fi-btn is-primary" onClick={onClose}>Back to the studio</button>
        </div>
      </div>
    </div>
  );
}

function BrandPanel({ brand, openPlayer, onStudio, onCaptaincy }) {
  const [allLines, setAllLines] = useState(false);
  const [showOff, setShowOff] = useState(false);
  if (!brand?.brand) return <div className="fi-empty">Counting the team store…</div>;
  const b = brand.brand;
  const base = (b.lines || []).find((l) => l.key === "market_base");
  const merch = (b.lines || []).filter((l) => l.key !== "market_base" && Math.abs(l.m) >= 0.01).sort((x, y) => Math.abs(y.m) - Math.abs(x.m));
  const shownLines = allLines ? merch : merch.slice(0, 8);
  const maxAbs = Math.max(0.5, ...merch.map((l) => Math.abs(l.m)));
  const rows = (brand.impact?.rows || []).filter((r) => r.key !== "market_base");
  const live = rows.filter((r) => r.active && r.area !== "Merch" && r.area !== "People");
  const off = rows.filter((r) => !r.active);
  const hits = new Set((b.rating?.creativity?.elements || []).filter((h) => h.pts > 0).map((h) => h.key));
  const todo = CREATIVE_TIPS.filter(([k]) => !hits.has(k)).slice(0, 5);
  return (
    <section className="fi-brand">
      <header className="fi-hero">
        <span className={`fi-grade is-big is-${b.rating?.grade}`}>{b.rating?.grade}</span>
        <div className="fi-hero__main">
          <span className="fi-kicker">Jersey &amp; merch this season</span>
          <b className="fi-hero__num">{fmtM(b.total_m)}</b>
          <span className={Number(b.revenue_delta_m) >= 0 ? "is-up" : "is-down"}>{signedM(b.revenue_delta_m)} to team revenue against an average club · {b.market_tier} market base {fmtM(base?.m)}</span>
        </div>
        <dl className="fi-hero__stats">
          <div><dt>Look</dt><dd>{b.rating?.score}</dd></div>
          <div><dt>Design</dt><dd>{b.rating?.design?.score}</dd></div>
          <div><dt>Creativity</dt><dd>{b.rating?.creativity?.score}</dd></div>
          <div><dt>Store rank</dt><dd>#{brand.rank}<small>/{brand.of}</small></dd></div>
        </dl>
        <div className="fi-hero__go">
          <button type="button" className="fi-btn is-primary" onClick={onStudio}>Improve the look</button>
          <button type="button" className="fi-btn" onClick={onCaptaincy}>Captaincy</button>
        </div>
      </header>
      <div className="fi-cols">
        <section>
          <h3>Where the money comes from</h3>
          <ul className="fi-bars">
            {shownLines.map((l) => (
              <li key={l.key} className={l.m >= 0 ? "is-up" : "is-down"} title={l.note || ""}>
                <span>{l.label}</span><i><em style={{ width: `${Math.round((Math.abs(l.m) / maxAbs) * 100)}%` }} /></i><b>{signedM(l.m)}</b>
              </li>
            ))}
          </ul>
          {merch.length > 8 ? <button type="button" className="fi-link" onClick={() => setAllLines(!allLines)}>{allLines ? "Show the top 8" : `Show all ${merch.length} lines`}</button> : null}
        </section>
        <section>
          <h3>Best-selling sweaters</h3>
          <ol className="fi-sellers">
            {(b.top_sellers || []).map((p, i) => (
              <li key={p.player_id} onClick={() => openPlayer(p.player_id)}>
                <span className="fi-sellers__rank">{i + 1}</span>
                <span className="fi-sellers__name">{p.name}{p.letter ? <em>{p.letter}</em> : null}</span>
                <b>{p.units_k}K sold</b>
              </li>
            ))}
          </ol>
          <h3>Sell more</h3>
          {todo.length ? <ul className="fi-todo">{todo.map(([k, label]) => <li key={k}>{label}</li>)}</ul> : <p className="fi-muted">Every creative element is in. Now win.</p>}
        </section>
        <section>
          <h3>League team store</h3>
          <ol className="fi-league">
            {(brand.league || []).map((r) => (
              <li key={r.team_id} className={r.team_id === b.team_id ? "is-me" : ""}>
                <span className={`fi-grade is-mini is-${r.grade}`}>{r.grade}</span><span>{r.abbreviation || r.name}</span><b>{fmtM(r.total_m)}</b>
              </li>
            ))}
          </ol>
          {brand.rank > 10 ? <p className="fi-muted">You're #{brand.rank} of {brand.of}.</p> : null}
        </section>
      </div>
      <section className="fi-reach">
        <h3>What your identity is doing in the sim right now</h3>
        <div className="fi-reach__groups">
          {AREA_ORDER.filter((a) => a !== "Merch" && a !== "People").map((area) => {
            const list = live.filter((r) => r.area === area);
            if (!list.length) return null;
            return (
              <div key={area}>
                <span className="fi-kicker">{area}</span>
                {list.map((r) => <div key={r.key} className={`fi-row ${r.value < 0 ? "is-down" : "is-up"}`} title={r.how}><span>{r.label}</span><b>{fmtUnit(r)}</b></div>)}
              </div>
            );
          })}
        </div>
        <button type="button" className="fi-link" onClick={() => setShowOff(!showOff)}>
          {showOff ? "Hide the switched-off hooks" : `${off.length} more hooks switch on with new kits, banners, retired numbers and a captain`}
        </button>
        {showOff ? <p className="fi-off">{off.map((r) => r.label).join(" · ")}</p> : null}
      </section>
    </section>
  );
}

const STRENGTH_KEYS = ["Leadership", "Professionalism", "Team chemistry", "Composure"];

function CaptaincyPanel({ onSaved, onError, canEdit, openPlayer, brand, onNotice }) {
  const [d, setD] = useState(null);
  const [captain, setCaptain] = useState("");
  const [alts, setAlts] = useState([]);
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => legacyApi.captaincy().then((x) => {
    setD(x);
    setCaptain(x.captain?.player_id || "");
    setAlts((x.alternates || []).map((a) => a.player_id));
  }).catch((e) => onError(apiError(e))), [onError]);
  useEffect(() => { load(); }, [load]);
  if (!d) return <div className="fi-empty">Loading the leadership group…</div>;
  const cands = d.candidates || [];
  const byId = Object.fromEntries(cands.map((c) => [c.player_id, c]));
  const dirty = captain !== (d.captain?.player_id || "") || JSON.stringify([...alts].sort()) !== JSON.stringify((d.alternates || []).map((a) => a.player_id).sort());
  const save = async () => {
    setBusy(true);
    try {
      const out = await legacyApi.appoint(captain || null, alts);
      if (out?.effects?.length) onNotice?.(out.effects.join(" · "));
      await load();
      onSaved();
    } catch (e) {
      onError(apiError(e));
    } finally {
      setBusy(false);
    }
  };
  const setRole = (pid, role) => {
    setAlts((a) => a.filter((x) => x !== pid).concat(role === "A" ? [pid] : []).slice(-3));
    if (role === "C") setCaptain(pid);
    else if (captain === pid) setCaptain("");
  };
  const fx = (brand?.impact?.rows || []).filter((r) => ["captain_edge", "room_buffer", "captain_lift", "mentorship", "captain_pride", "leaderless", "fa_captain", "fa_open_c", "captain_jersey", "no_captain"].includes(r.key));
  const slot = (pid, letter, i = 0) => {
    const c = pid ? byId[pid] : null;
    return (
      <div className={`fi-slot ${c ? "" : "is-empty"}`} key={`${letter}-${i}`}>
        <span className={`fi-letter ${letter === "A" ? "is-a" : ""}`}>{letter}</span>
        <div>
          <b>{c ? c.name : letter === "C" ? "No captain" : "Open"}</b>
          <small>{c ? `${c.position} · leadership ${c.score ?? "–"}` : letter === "C" ? "Pick one from the list" : "Optional"}</small>
        </div>
      </div>
    );
  };
  return (
    <section className="fi-cap">
      <div className="fi-cap__group">
        <span className="fi-kicker">Leadership group</span>
        <div className="fi-slots">
          {slot(captain, "C")}
          {[0, 1, 2].map((i) => slot(alts[i], "A", i + 1))}
        </div>
        <button type="button" className="fi-btn is-primary" disabled={busy || !canEdit || !dirty} onClick={save}>{busy ? "Saving…" : dirty ? "Confirm leadership group" : "Leadership group is set"}</button>
        <span className="fi-kicker">What the letters do for you right now</span>
        <div className="fi-capfx">
          {fx.map((r) => <div key={r.key} className={`fi-row ${r.active ? (r.value < 0 ? "is-down" : "is-up") : "is-off"}`} title={r.how}><span>{r.label}</span><b>{r.active ? fmtUnit(r) : "off"}</b></div>)}
        </div>
        <p className="fi-muted">A respected C softens every loss, lifts struggling teammates, mentors the kids and gives a small scoring edge every game. Naming a captain: +6 morale (an A +3). Stripping the C: −10, and fans notice when he's a star or a long-timer. Trading him: every player −3, fans −4.</p>
        <span className="fi-kicker">Captains on record</span>
        {(d.history || []).length === 0 ? <p className="fi-muted">No captaincy recorded yet.</p> : null}
        <ol className="fi-timeline">
          {[...(d.history || [])].reverse().map((t) => (
            <li key={`${t.player_id}-${t.start_iso}-${t.start_season}`} onClick={() => openPlayer(t.player_id)}>
              <b>{seasonLabel(t.start_season)}–{t.end_season ? seasonLabel(t.end_season) : "now"}</b>{t.name}{t.end_reason ? ` · ${t.end_reason}` : ""}
            </li>
          ))}
        </ol>
      </div>
      <div className="fi-cap__list">
        <span className="fi-kicker">Candidates · ranked by leadership</span>
        <div className="fi-cands">
          {cands.map((c) => {
            const ev = c.evidence || {};
            const strengths = STRENGTH_KEYS.filter((k) => ev[k] != null).sort((x, y) => ev[y] - ev[x]).slice(0, 2);
            const role = captain === c.player_id ? "C" : alts.includes(c.player_id) ? "A" : "";
            return (
              <div key={c.player_id} className={`fi-cand ${role ? `has-${role}` : ""}`}>
                <button type="button" className="fi-cand__name" onClick={() => openPlayer(c.player_id)}>{c.name}<small>{c.position}{ev.Age ? ` · ${ev.Age}` : ""}{ev["Seasons with club (in save)"] ? ` · ${plural(ev["Seasons with club (in save)"], "season")} here` : ""}</small></button>
                <span className="fi-cand__score"><i><em style={{ width: `${Math.max(0, Math.min(100, Number(c.score) || 0))}%` }} /></i><b>{c.score ?? "–"}</b></span>
                <span className="fi-cand__str">{strengths.map((k) => `${k} ${ev[k]}`).join(" · ")}</span>
                <span className="fi-cand__roles">
                  {["C", "A"].map((r) => <button key={r} type="button" disabled={!canEdit} className={role === r ? "is-on" : ""} onClick={() => setRole(c.player_id, role === r ? "" : r)}>{r}</button>)}
                </span>
              </div>
            );
          })}
        </div>
        <p className="fi-muted">{d.method}</p>
      </div>
    </section>
  );
}

function ClubStory({ data, logo, onSaved, onError, openPlayer }) {
  const [busy, setBusy] = useState(false);
  const ph = data.philosophy || {};
  const pick = async (k) => {
    setBusy(true);
    try {
      await legacyApi.setPhilosophy(k);
      onSaved();
    } catch (e) {
      onError(apiError(e));
    } finally {
      setBusy(false);
    }
  };
  const retired = Object.entries(data.retired_numbers || {});
  return (
    <section className="fi-club">
      <div className="fi-club__ph">
        <span className="fi-kicker">Declared direction</span>
        <div className="fi-ph">
          {Object.entries(ph.options || {}).map(([k, label]) => (
            <button key={k} type="button" disabled={busy || !data.is_user_team} className={ph.declared === k ? "is-on" : ""} onClick={() => pick(k)}>{label}</button>
          ))}
        </div>
        <p className="fi-muted">{ph.effect_note}</p>
        {ph.conflict ? <p className="fi-flag">{ph.conflict}</p> : null}
      </div>
      <div className="fi-club__rec">
        <span className="fi-kicker">What the record shows</span>
        {(ph.observed || []).map((o) => <p key={o.key} className="fi-obs"><b>{o.label}</b> {o.evidence}</p>)}
        {Object.entries(ph.evidence || {}).map(([k, v]) => (
          <div key={k} className="fi-row"><span>{k.replace(/_/g, " ")}</span><b>{v == null ? "unknown" : typeof v === "number" && v < 1 && v > 0 ? `${Math.round(v * 100)}%` : String(v)}</b></div>
        ))}
      </div>
      <div className="fi-club__hist">
        <span className="fi-kicker">Identity history</span>
        <ol className="fi-versions">
          {[...(data.versions || [])].reverse().map((v) => (
            <li key={v.version} className={v.version === data.current_version ? "is-current" : ""}>
              <span className="fi-versions__crest">{v.identity?.use_custom_crest ? <CrestSVG crest={v.identity.crest} size={64} /> : logo ? <img src={logo} alt="" /> : <CrestSVG crest={v.identity?.crest} size={64} />}</span>
              <b>v{v.version} · {v.identity?.name}</b>
              <small>{v.effective_season ? `From ${seasonLabel(v.effective_season)}` : "Original"} · {v.reason}{v.changed?.length ? ` · ${v.changed.join(", ")}` : ""}</small>
              <span className="fi-versions__sw">{["primary", "secondary", "accent", "neutral"].map((k) => <i key={k} style={{ background: v.identity?.colors?.[k] }} />)}</span>
            </li>
          ))}
        </ol>
        <span className="fi-kicker">Retired numbers</span>
        {retired.length === 0 ? <p className="fi-muted">No numbers retired yet. Retire one from a player's dossier in Legacy Hall: replica sales start the next day.</p> : (
          <div className="fi-banners">
            {retired.map(([n, r]) => <button key={n} type="button" onClick={() => openPlayer(r.player_id)}><b>{n}</b><span>{r.name}</span><small>{seasonLabel(r.season)}</small></button>)}
          </div>
        )}
      </div>
    </section>
  );
}
