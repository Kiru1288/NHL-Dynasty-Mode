import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { getMoment } from "../../services/franchiseService";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { resolveFranchiseTeamLogo } from "../../utils/teamLogos";
import { useCrestImage } from "../legacy/UniformStudio3D";
import { PLAIN, plainLook, useLook } from "./PlayerFigure";
import { Skater3D } from "./skater3d";

const REFRESH_RELOAD_KEY = "nhl_moment_refresh_reload";

function momentReady(data) {
  return Boolean(data?.show && data.player && data.figure);
}

/** Your new man, in your sweater. A click, a key or five seconds ends it. */
function Moment({ data, look, onDone }) {
  const crest = useCrestImage(data.figure.club?.crest || null, resolveFranchiseTeamLogo({ abbr: data.figure.club?.abbr }), undefined);
  const host = useRef(null);
  const man = useRef(null);
  useEffect(() => {
    let m;
    try { m = new Skater3D(host.current); } catch { onDone(); return undefined; }
    m.spin = false; m.yaw = 0.32; m.far = 12.5;
    man.current = m;
    return () => { man.current = null; m.dispose(); };
  }, [onDone]);
  useEffect(() => {
    const m = man.current;
    if (!m) return undefined;
    m.dress(data.figure, data.figure.kits?.home || PLAIN, look, crest, data.kind !== "goal");
    if (data.kind === "cup") m.cup();
    if (data.kind === "award") m.cup(true);
    const t = setTimeout(() => m.play(data.move), 250);
    return () => clearTimeout(t);
  }, [data, look, crest]);
  useEffect(() => {
    const t = setTimeout(onDone, data.kind === "cup" ? 9000 : 5200);
    const key = (e) => { e.stopPropagation(); e.preventDefault(); onDone(); };
    window.addEventListener("keydown", key, true);
    return () => { clearTimeout(t); window.removeEventListener("keydown", key, true); };
  }, [data, onDone]);
  return createPortal(
    <div className={`f3m is-${data.kind}`} role="dialog" aria-modal="true" aria-label={`${data.title} ${data.player.name}`} onClick={onDone} style={{ "--club": data.figure.club?.colors?.primary || "#22315e" }}>
      <div className="f3m-stage" ref={host} />
      <div className="f3m-words">
        <p>{data.title}</p>
        <h2>{data.player.name}</h2>
        <strong>{data.line}</strong>
      </div>
      <button type="button" className="f3m-skip" onClick={onDone}>Continue</button>
    </div>, document.body);
}

/** Waits for his colouring, so the curtain never opens on an empty rink. */
function Curtain({ data, onDone }) {
  const player = useMemo(() => ensurePlayerHeadshotFields(data.player), [data]);
  const look = useLook(player);
  const [late, setLate] = useState(false);
  useEffect(() => { const t = setTimeout(() => setLate(true), 1800); return () => clearTimeout(t); }, []);
  const seen = useRef(null);
  if (!seen.current && (look || late)) seen.current = look || plainLook();
  return seen.current ? <Moment data={data} look={seen.current} onDone={onDone} /> : null;
}

function MomentLayer() {
  const [queue, setQueue] = useState([]);
  useEffect(() => {
    const on = (e) => {
      const { kind, ids, deal } = e.detail || {};
      getMoment(kind, ids, deal).then((d) => {
        if (!momentReady(d)) return;
        setQueue((q) => [...q, deal?.title ? { ...d, title: deal.title } : d].slice(-3));
      }).catch(() => { /* only a flourish: the pick or the deal is already made */ });
    };
    window.addEventListener("nhl-big-moment", on);
    return () => window.removeEventListener("nhl-big-moment", on);
  }, []);
  const done = useCallback(() => setQueue((q) => q.slice(1)), []);
  const current = queue[0];
  return current ? <Curtain key={`${current.kind}${current.player.id}`} data={current} onDone={done} /> : null;
}

/** Fast Refresh can leave a lazy chunk's signature helper unset; recover without taking the office down. */
class MomentSafe extends React.Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidMount() {
    try { window.sessionStorage.removeItem(REFRESH_RELOAD_KEY); } catch { /* private window */ }
  }

  componentDidCatch(error) {
    const msg = String(error?.message || error || "");
    if (!/^_s\d* is not a function$/.test(msg)) return;
    try {
      if (window.sessionStorage.getItem(REFRESH_RELOAD_KEY)) return;
      window.sessionStorage.setItem(REFRESH_RELOAD_KEY, "1");
      window.location.reload();
    } catch {
      window.location.reload();
    }
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export default function MomentRoot() {
  return (
    <MomentSafe>
      <MomentLayer />
    </MomentSafe>
  );
}
