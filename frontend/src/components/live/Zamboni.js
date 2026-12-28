import React, { useCallback, useEffect, useRef, useState } from "react";
import LiveRink from "./LiveRink";

/* The ice between periods. Two machines do their laps on their own; take the wheel of one and the other keeps working.
   Nothing here touches the game. */
const BEST_KEY = "nhl.live.zamboni.best";
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const turnTo = (a, b) => ((((b - a) % 360) + 540) % 360) - 180;
const rad = (d) => (d * Math.PI) / 180;

/** Laps from the boards inward, as a real driver does it. */
const LAPS = (() => {
  const out = [];
  [6.5, 14.5, 22.5, 30.5, 38].forEach((q) => {
    const X = 99 - q;
    const Y = 42 - q;
    const r = Math.max(4, Math.min(Y, 28 - q * 0.5));
    [0, 1, 2, 3].forEach((c) => {
      for (let i = 0; i <= 5; i += 1) {
        const a = rad(-90 + c * 90 + i * 18);
        const cx = c === 0 || c === 1 ? X - r : -X + r;
        const cy = c === 0 || c === 3 ? -Y + r : Y - r;
        out.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
      }
    });
  });
  return out;
})();
const onIce = (x, y) => {
  // keep the whole machine inside the boards
  const X = clamp(x, -90, 90);
  const Y = clamp(y, -36.5, 36.5);
  const cx = clamp(X, -68, 68);
  const cy = clamp(Y, -14.5, 14.5);
  const d = Math.hypot(X - cx, Y - cy);
  return d > 22 && Math.abs(X) > 68 && Math.abs(Y) > 14.5 ? [cx + ((X - cx) / d) * 22, cy + ((Y - cy) / d) * 22] : [X, Y];
};

const newDriver = (i) => ({ x: i ? -20 : 20, y: i ? 35.5 : -35.5, face: i ? 180 : 0, v: 0, at: null, coat: i ? "#3a2f55" : "#23364f", side: i });

function auto(d, dt, other) {
  if (d.at === null) {
    let best = 1e9;
    LAPS.slice(0, 24).forEach(([x, y], n) => {
      const q = Math.hypot(x - d.x, y - d.y) + Math.abs(turnTo(d.face, (Math.atan2(y - d.y, x - d.x) * 180) / Math.PI)) * 0.4;
      if (q < best) {
        best = q;
        d.at = n;
      }
    });
  }
  const [gx, gy] = LAPS[d.at % LAPS.length];
  const far = Math.hypot(gx - d.x, gy - d.y);
  if (far < 7) d.at = (d.at + 1) % LAPS.length;
  const want = (Math.atan2(gy - d.y, gx - d.x) * 180) / Math.PI;
  const off = turnTo(d.face, want);
  const ox = other.x + Math.cos(rad(other.face)) * other.v * 0.6 - d.x;
  const oy = other.y + Math.sin(rad(other.face)) * other.v * 0.6 - d.y;
  const near = Math.hypot(ox, oy);
  const ahead = near < 30 && Math.abs(turnTo(d.face, (Math.atan2(oy, ox) * 180) / Math.PI)) < 60; // he waits for the other machine to go by
  d.v += ((ahead ? 0 : Math.abs(off) > 35 ? 13 : 24) - d.v) * Math.min(1, dt * (ahead ? 3.5 : 1.5));
  d.face += clamp(off, -95 * dt, 95 * dt);
}

/** Between your eyes and your own machine? Then it is not drawn. */
const blocks = (d, me, yaw) => {
  const back = (d.x - me.x) * -Math.cos(rad(yaw)) + (d.y - me.y) * -Math.sin(rad(yaw));
  const side = Math.abs((d.x - me.x) * -Math.sin(rad(yaw)) + (d.y - me.y) * Math.cos(rad(yaw)));
  return back > 4 && side < 20 && back < 60;
};

const KEYS = { ArrowUp: "go", w: "go", W: "go", ArrowDown: "back", s: "back", S: "back", ArrowLeft: "left", a: "left", A: "left", ArrowRight: "right", d: "right", D: "right" };

export default function Zamboni({ teams, colors, roster, rafters, driving, onDrive, onCue }) {
  const rink = useRef(null);
  const noMap = useRef(null);
  const held = useRef({});
  const driveRef = useRef(false);
  driveRef.current = driving;
  const men = useRef([newDriver(0), newDriver(1)]);
  const clock = useRef(0);
  const [hud, setHud] = useState({ pct: 0, sec: 0, mph: 0 });
  const [doneIn, setDoneIn] = useState(null);
  const [best, setBest] = useState(() => {
    try {
      return Number(localStorage.getItem(BEST_KEY)) || 0;
    } catch {
      return 0;
    }
  });
  const cue = useRef(onCue);
  cue.current = onCue;

  useEffect(() => {
    if (!driving) return undefined;
    clock.current = 0;
    setHud({ pct: 0, sec: 0, mph: 0 });
    setDoneIn(null);
    rink.current?.scuff();
    men.current = [newDriver(0), { ...newDriver(1), x: -30, y: 14, at: 60 }]; // the other one works the middle, out of your way
    const set = (on) => (e) => {
      const k = KEYS[e.key];
      if (e.key === "Escape" && on) {
        e.stopPropagation();
        onDrive(false);
        return;
      }
      if (!k) return;
      e.preventDefault();
      e.stopPropagation(); // the arrows drive the machine now, not the replay
      held.current[k] = on;
    };
    const down = set(true);
    const up = set(false);
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up, true);
    return () => {
      held.current = {};
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up, true);
    };
  }, [driving]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let shown = 0;
    let fresh = false;
    let finished = false;
    let cam = null;
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      const api = rink.current;
      if (!api) return;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!fresh && api.cleaned() === 0) api.scuff(); // it takes until the rink is painted
      const mine = driveRef.current;
      men.current.forEach((d, i) => {
        if (i === 0 && mine) {
          const h = held.current;
          const want = h.go ? 27 : h.back ? -9 : 0;
          d.v += (want - d.v) * Math.min(1, dt * (h.go ? 0.9 : h.back ? 2.2 : 0.7)); // eight tonnes on ice: it takes its time
          const grip = clamp(Math.abs(d.v) / 9, 0, 1) * Math.sign(d.v || 1);
          d.steer = (d.steer || 0) + (((h.right ? 1 : 0) - (h.left ? 1 : 0)) - (d.steer || 0)) * Math.min(1, dt * 6);
          d.face += d.steer * 78 * grip * dt;
          clock.current += dt;
        } else auto(d, dt, men.current[1 - i]);
        const nx = d.x + Math.cos(rad(d.face)) * d.v * dt;
        const ny = d.y + Math.sin(rad(d.face)) * d.v * dt;
        const [x, y] = onIce(nx, ny);
        if (Math.hypot(x - nx, y - ny) > 0.05) {
          d.v *= 1 - Math.min(1, dt * 0.9); // along the boards it scrapes, and they turn it
          const go = Math.hypot(x - d.x, y - d.y);
          if (go > 0.01 && d.v > 1) d.face += turnTo(d.face, (Math.atan2(y - d.y, x - d.x) * 180) / Math.PI) * Math.min(1, dt * 3.5);
        }
        d.x = x;
        d.y = y;
        if (d.v > 1) {
          api.wet(x, y, d.face);
          fresh = true;
        }
      });
      const [a, b] = men.current; // they do not drive through each other
      const gap = Math.hypot(a.x - b.x, a.y - b.y);
      if (gap < 19 && gap > 0.1) {
        const [ux, uy] = [(b.x - a.x) / gap, (b.y - a.y) / gap];
        [b.x, b.y] = onIce(b.x + ux * (19 - gap) * Math.min(1, dt * 8), b.y + uy * (19 - gap) * Math.min(1, dt * 8));
      }
      const pct = api.cleaned();
      if (pct >= 0.97 && !finished && mine) {
        finished = true;
        const s = Math.round(clock.current);
        setDoneIn(s);
        cue.current?.("cheer");
        setBest((old) => {
          const v = old && old < s ? old : s;
          try {
            localStorage.setItem(BEST_KEY, String(v));
          } catch {
            // private window: the best time is simply not remembered
          }
          return v;
        });
      }
      if (pct < 0.5) finished = false;
      let stand;
      if (mine) {
        const m = men.current[0];
        if (!cam) cam = { yaw: m.face };
        cam.yaw += turnTo(cam.yaw, m.face) * (1 - Math.exp(-dt * 2.6));
        stand = { x: m.x + Math.cos(rad(cam.yaw)) * 9, y: m.y + Math.sin(rad(cam.yaw)) * 9, yaw: cam.yaw, tilt: 24, zoom: 2.05 };
      } else {
        cam = null;
        const T = now / 1000;
        stand = { x: 6 * Math.sin(T / 11), y: 2, yaw: -90 + 24 * Math.sin(T / 17), tilt: 31, zoom: 1.02 };
      }
      const wave = !mine && Math.floor(now / 4000) % 3 === 0;
      api.draw({ pos: new Map(), pucks: [], nonets: true, vehicle: men.current.filter((d, i) => !(mine && i === 1 && blocks(d, men.current[0], cam.yaw))).map((d) => ({ ...d, wave: wave && d.side === 1 })), pk: null, look: [stand.x, stand.y], stand, carrier: null, ph: "intermission", warm: true, view: "ice", names: "off" });
      if (now - shown > 200) {
        shown = now;
        setHud({ pct: Math.round(Math.min(1, pct / 0.97) * 100), sec: Math.round(clock.current), mph: Math.round(Math.abs(men.current[0].v) * 0.68) });
      }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const press = useCallback(
    (k) => ({
      onPointerDown: (e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture?.(e.pointerId);
        held.current[k] = true;
      },
      onPointerUp: () => {
        held.current[k] = false;
      },
      onPointerCancel: () => {
        held.current[k] = false;
      },
      onContextMenu: (e) => e.preventDefault(),
    }),
    []
  );
  const mmss = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  return (
    <div className={`lg-zam${driving ? " is-driving" : ""}`}>
      <LiveRink bare apiRef={rink} mapRef={noMap} colors={colors} teams={teams} roster={roster} bench={null} names="off" view="ice" mood={0.3} rafters={rafters} onSkipReplay={() => {}} />
      {driving ? (
        <>
          <div className="lg-zam__hud">
            <strong>{doneIn !== null ? `Clean sheet in ${mmss(doneIn)}` : `${hud.pct}% clean`}</strong>
            <i>
              <u style={{ width: `${hud.pct}%` }} />
            </i>
            <span>
              {mmss(hud.sec)} · {hud.mph} mph{best ? ` · best ${mmss(best)}` : ""}
            </span>
          </div>
          <div className="lg-zam__pad">
            <button type="button" aria-label="Steer left" {...press("left")}>◀</button>
            <button type="button" aria-label="Steer right" {...press("right")}>▶</button>
            <span>Arrow keys or WASD to drive</span>
            <button type="button" aria-label="Back up" {...press("back")}>▼</button>
            <button type="button" aria-label="Go" className="is-go" {...press("go")}>▲</button>
          </div>
        </>
      ) : null}
    </div>
  );
}
