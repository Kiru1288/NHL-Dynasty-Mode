import React, { useEffect, useMemo, useRef, useState } from "react";
import LiveRink from "./LiveRink";
import { POSE, makeSuit } from "./pixelSkaters";

/* A stoppage nobody planned, shown on the rink in 3D while the game waits: a pane of glass comes down, or a fan jumps the
   boards and security goes after them. */
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const deg = (dy, dx) => (Math.atan2(dy, dx) * 180) / Math.PI;
const HOLE = 34;

/** A bright orange hoodie, so nobody has to ask which of the three is the fan. */
function fanKit() {
  const k = makeSuit("#ff6a13", 3);
  return { ...k, key: "fan-orange", jersey: k.tie, sleeve: k.tie, shoulder: k.tie, stripe: k.tie, stripe2: k.tie, shirt: k.tie };
}

/** The fan runs a loop with a few cuts in it; two guards run at where the fan is and get there in the end. */
const PATH = [[-40, 40], [-18, 22], [8, -14], [30, 6], [44, -20], [22, -30], [-6, -8], [-30, -22], [-46, 2]];
const along = (d) => {
  let left = d;
  for (let i = 0; i < PATH.length - 1; i += 1) {
    const [a, b] = [PATH[i], PATH[i + 1]];
    const n = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (left <= n) return [a[0] + ((b[0] - a[0]) * left) / n, a[1] + ((b[1] - a[1]) * left) / n, deg(b[1] - a[1], b[0] - a[0])];
    left -= n;
  }
  const z = PATH[PATH.length - 1];
  return [z[0], z[1], 180];
};

export default function Interlude({ kind, booth = [], teams, colors, roster, rafters, onCue, onSay, onDone }) {
  const rink = useRef(null);
  const noMap = useRef(null);
  const live = useRef({});
  const [ix, setIx] = useState(-1);
  const kits = useMemo(() => ({ fan: fanKit(), guard: makeSuit("#ffcf1f", 0), crew: makeSuit("#2b7bd6", 2) }), []);
  const glass = kind === "glass_broken";
  const talk = booth.reduce((a, l) => a + (l.dur || 3) + 0.3, 1);
  const len = Math.max(glass ? 13 : 15, talk);
  live.current = { onCue, onSay, onDone, booth, kits };

  useEffect(() => {
    let raf = 0;
    let said = -1;
    let was = 0;
    const t0 = performance.now();
    const chase = [[-46, 41], [52, 40]];
    live.current.onCue?.(glass ? "bighit" : "cheer");
    if (glass) rink.current?.shatter(HOLE);
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      const LV = live.current;
      const t = (now - t0) / 1000;
      const dt = Math.min(0.05, t - was);
      was = t;
      if (t >= len) {
        cancelAnimationFrame(raf);
        LV.onDone();
        return;
      }
      let from = 0.5;
      LV.booth.forEach((l, n) => {
        if (t >= from && said < n) {
          said = n;
          setIx(n);
          LV.onSay?.(l);
        }
        from += (l.dur || 3) + 0.3;
      });
      const k = t / len;
      const extras = [];
      let stand;
      if (glass) {
        // two of the crew with shovels, one more bringing the pane
        [0, 1].forEach((i) => {
          const a = t * 0.7 + i * 2.4;
          const inn = clamp((t - 2 - i * 0.8) / 3, 0, 1);
          const x = 62 + (HOLE + (i ? 6 : -6) + Math.sin(a) * 4 - 62) * inn;
          const y = -36 + Math.sin(a * 0.6) * 4;
          extras.push({ id: `crew${i}`, x, y, face: inn < 1 ? 180 : Math.cos(a) > 0 ? 0 : 180, pose: POSE.walk, kit: LV.kits.crew });
        });
        stand = { x: HOLE, y: -34, yaw: -90 - 16 + 30 * k, tilt: 15 + 5 * k, zoom: 2.7 - 0.7 * k };
      } else {
        const caught = len - 5.2;
        const pace = Math.min(t, caught);
        const [x, y, face] = along(pace * (PATH.reduce((a, p, i) => (i ? a + Math.hypot(p[0] - PATH[i - 1][0], p[1] - PATH[i - 1][1]) : 0), 0) / caught));
        const down = t > caught;
        extras.push({ id: "fan0", x, y, face, pose: down ? POSE.fall : POSE.walk, kit: LV.kits.fan });
        chase.forEach((g, i) => {
          const goal = down ? [x + (i ? 2.6 : -2.6), y + 1.4] : [x - Math.cos((face * Math.PI) / 180) * (7 + 9 * i), y - Math.sin((face * Math.PI) / 180) * (7 + 9 * i)];
          const d = Math.hypot(goal[0] - g[0], goal[1] - g[1]);
          const go = t > 1.6 ? Math.min(d, (down ? 14 : 24) * dt) : 0;
          if (d > 0.4 && go) {
            g[0] += ((goal[0] - g[0]) / d) * go;
            g[1] += ((goal[1] - g[1]) / d) * go;
          }
          extras.push({ id: `guard${i}`, x: g[0], y: g[1], face: deg(y - g[1], x - g[0]), pose: POSE.walk, kit: LV.kits.guard });
        });
        stand = { x, y: y * 0.8, yaw: -90 + 22 * Math.sin(t * 0.5), tilt: 21, zoom: down ? 2.6 : 1.9 };
      }
      rink.current?.draw({ pos: new Map(), pucks: [], extras, pk: null, look: [stand.x, stand.y], stand, carrier: null, ph: "stoppage", warm: true, view: "ice", names: "off" });
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const line = booth[ix];
  return (
    <div className="lg-film is-odd">
      <LiveRink bare apiRef={rink} mapRef={noMap} colors={colors} teams={teams} roster={roster} bench={null} names="off" view="ice" mood={glass ? 0.5 : 1} rafters={rafters} onSkipReplay={() => {}} />
      <div className="lg-film__bars" aria-hidden="true" />
      <div className="lg-film__third" style={{ "--st-bg": "#c4161c", "--st-fg": "#ffffff" }}>
        <span>
          <b>{glass ? "The glass is broken" : "Fan on the ice"}</b>
          <small>{glass ? "Momentum is gone. Both teams rest." : "Security is on it. Play waits."}</small>
        </span>
      </div>
      <footer className="lg-film__foot">
        <p aria-live="polite">{line ? line.text : ""}</p>
        <button type="button" className="lg-btn is-lg" onClick={onDone}>
          Back to the game
        </button>
      </footer>
    </div>
  );
}
