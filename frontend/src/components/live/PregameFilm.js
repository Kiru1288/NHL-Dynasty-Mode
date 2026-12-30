import React, { useEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import LiveRink from "./LiveRink";
import TeamMark from "./TeamMark";
import { POSE } from "./pixelSkaters";

/* The opening show, all of it on tonight's own rink in 3D: the dark building, both teams coming through the gate, warm-ups,
   the men to watch, the starting fives under the spotlights. The booth talks over it and the music runs underneath. */
const other = (s) => (s === "home" ? "away" : "home");
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = (v) => {
  const k = clamp(v, 0, 1);
  return k * k * (3 - 2 * k);
};
const deg = (y, x) => (Math.atan2(y, x) * 180) / Math.PI;
const end = (side) => (side === "home" ? -1 : 1); // which way each team warms up

/** Warmups: each team circles its own end while shooters come in on the goalie one after another. */
export function warmFrame(t, ids) {
  const pos = new Map();
  const pucks = [];
  ["home", "away"].forEach((side) => {
    const m = end(side);
    const { skaters, goalie } = ids[side];
    if (goalie) pos.set(goalie, [m * 85.5, Math.sin(t * 1.3) * 1.4, m > 0 ? 180 : 0, POSE.ready]);
    skaters.forEach((id, i) => {
      if (i < 5) {
        const T = 6;
        const q = ((t + i * (T / 5)) % T) / T;
        const lane = (i % 2 ? 1 : -1) * (6 + i * 2);
        if (q < 0.5) {
          const k = q / 0.5;
          const x = 22 + 42 * k;
          pos.set(id, [m * x, lane, m > 0 ? 0 : 180, q > 0.4 ? POSE.shoot : POSE.stride]);
          if (q < 0.45) pucks.push([m * (x + 3.4), lane + 1.2, 0]);
        } else {
          const k = (q - 0.5) / 0.5;
          const a = Math.PI * k;
          const s = Math.sign(lane);
          const vx = -42 + Math.cos(a) * Math.PI * 10;
          const vy = s * Math.cos(a) * Math.PI * 24;
          pos.set(id, [m * (64 - 42 * k + Math.sin(a) * 10), lane + s * (Math.sin(a) * 24), deg(vy, m * vx), POSE.stride]);
        }
        if (q >= 0.45 && q < 0.53) {
          const k = (q - 0.45) / 0.08;
          pucks.push([m * (63 + 24 * k), lane * (1 - k * 0.85), Math.sin(k * Math.PI) * 2.4]);
        }
        return;
      }
      const n = Math.max(1, skaters.length - 5);
      const a = (t * 0.62 + ((i - 5) / n) * Math.PI * 2) * -m;
      pos.set(id, [m * (48 + Math.cos(a) * 36), Math.sin(a) * 35, deg(Math.cos(a) * 35 * -m, m * -Math.sin(a) * 36 * -m), POSE.stride]);
    });
  });
  return { pos, pucks };
}

/** Out of the gate one behind the other, then a hard lap of their own end. */
const GATE = 13; // feet from centre: where the tunnel meets the ice
const LAP = { cx: 48, rx: 35, ry: 33 };
function gateFrame(t, side, ids) {
  const m = end(side);
  const pos = new Map();
  const all = [ids[side].goalie, ...ids[side].skaters].filter(Boolean);
  let lead = null;
  all.forEach((id, i) => {
    const s = (t - 0.7 - i * 0.36) * 27; // feet travelled
    if (s < 0) return;
    const straight = 14;
    let x;
    let y;
    let face;
    if (s < straight) {
      const k = s / straight;
      x = GATE + 2 * k * k;
      y = 42 - 11 * k;
      face = deg(-1, m * 0.35);
    } else {
      const a = 1.23 * Math.PI - (s - straight) / 34; // round the ring, starting beside the gate
      const w = clamp((s - straight) / 22, 0, 1);
      const ex = LAP.cx + Math.cos(a) * LAP.rx * -1 * -1;
      const ey = -Math.sin(a) * LAP.ry * (1 - ((i % 3) - 1) * 0.08);
      x = (GATE + 2) * (1 - w) + ex * w;
      y = 31 * (1 - w) + ey * w;
      const vx = Math.sin(a) * LAP.rx;
      const vy = Math.cos(a) * LAP.ry;
      face = deg(vy, m * vx);
    }
    pos.set(id, [m * x, y, face, POSE.stride]);
    if (!lead) lead = [m * x, y];
  });
  return { pos, pucks: [], lead: lead || [m * GATE, 40] };
}

/** One man's moment: he comes down and shoots, or he makes the stop. Time runs slow at the release. */
function starFrame(t, len, star, ids) {
  const m = end(star.side) * (star.goalie ? 1 : 1);
  const k = t / len;
  const bg = warmFrame(t * 0.5 + 40, { [star.side]: { skaters: [], goalie: null }, [other(star.side)]: ids[other(star.side)] });
  const pos = bg.pos;
  const goalie = ids[star.side].goalie;
  const shooter = star.goalie ? ids[star.side].skaters[2] || ids[star.side].skaters[0] : star.id;
  const T = k < 0.45 ? (k / 0.45) * 0.62 : k < 0.75 ? 0.62 + ((k - 0.45) / 0.3) * 0.13 : 0.75 + ((k - 0.75) / 0.25) * 0.25; // slow in the middle
  const x = 14 + 46 * Math.min(1, T / 0.66);
  const y = star.goalie ? 24 - 5 * Math.min(1, T / 0.66) : -13 + 6 * Math.min(1, T / 0.66); // wide of the camera when the goalie is the story
  const shot = clamp((T - 0.66) / 0.09, 0, 1);
  pos.set(shooter, [m * (x + (T > 0.66 ? (T - 0.66) * 30 : 0)), y, m > 0 ? 6 : 174, T > 0.6 && T < 0.92 ? POSE.shoot : POSE.stride]);
  const caught = star.goalie && shot >= 1;
  if (goalie) pos.set(goalie, [m * 84.5, shot > 0.2 ? -2.4 * shot : Math.sin(t * 2), m > 0 ? 180 : 0, star.goalie ? (shot > 0.35 ? (star.pad ? POSE.butterfly : POSE.glove) : POSE.ready) : shot > 0.4 ? POSE.butterfly : POSE.ready]);
  const pucks = bg.pucks;
  if (!caught) pucks.push(shot > 0 ? [m * (x + 3 + (star.goalie ? 20 : 27) * shot), y * (1 - shot * (star.goalie ? 0.7 : 1.35)), Math.sin(shot * 1.6) * 3] : [m * (x + 3.6), y + 1.3, 0]);
  return { pos, pucks, at: star.goalie ? [m * 80, -2] : [m * (x + 6), y], m };
}

/** Both starting fives on their blue lines, facing each other across the crest. */
function lineFrame(ids) {
  const pos = new Map();
  ["home", "away"].forEach((side) => {
    const m = end(side);
    const row = [ids[side].goalie, ...ids[side].skaters.slice(0, 3), ...ids[side].skaters.slice(12, 14)].filter(Boolean);
    row.forEach((id, i) => pos.set(id, [m * 25, (i - (row.length - 1) / 2) * 7, m > 0 ? 180 : 0, i ? POSE.glide : POSE.ready]));
  });
  return { pos, pucks: [] };
}

export default function PregameFilm({ data, teams, colors, roster, userSide, rafters, night, onCue, onSay, onMusic, onDone }) {
  const mine = userSide || "home";
  const get = (id) => roster.get(String(id)) || {};
  const rink = useRef(null);
  const noMap = useRef(null);
  const live = useRef({});
  const lineup = useMemo(() => {
    const out = {};
    ["home", "away"].forEach((s) => {
      const L = data?.lines?.[s] || {};
      out[s] = { skaters: [...(L.F || []), ...(L.D || [])].flat().map(String), goalie: data?.goalies?.[s]?.player_id ? String(data.goalies[s].player_id) : null };
    });
    return out;
  }, [data]);
  const scenes = useMemo(() => {
    const them = other(mine);
    const star = (s) => data?.leaders?.[s]?.player_id;
    const net = (s) => data?.goalies?.[s]?.player_id;
    const stars = [
      star(mine) && { id: String(star(mine)), side: mine, sub: `${data.leaders[mine].g} goals, ${data.leaders[mine].a} assists` },
      net(them) && { id: String(net(them)), side: them, goalie: true, sub: data.goalies[them].gp ? `${data.goalies[them].sv} save percentage` : "First start of the season" },
      star(them) && { id: String(star(them)), side: them, sub: `${data.leaders[them].g} goals, ${data.leaders[them].a} assists` },
      net(mine) && { id: String(net(mine)), side: mine, goalie: true, pad: true, sub: data.goalies[mine].gp ? `${data.goalies[mine].sv} save percentage` : "First start of the season" },
    ].filter((x) => x && get(x.id).name);
    return [
      { k: "arena", min: 6 },
      { k: "gateAway", min: 7.5, side: "away" },
      { k: "gateHome", min: 9, side: "home" },
      { k: "warm", min: 8 },
      ...stars.map((x) => ({ k: `star:${x.id}`, min: 5, star: x })),
      { k: "lineAway", min: 6, side: "away" },
      { k: "lineHome", min: 6.5, side: "home" },
      { k: "ready", min: 3.2 },
    ].map((s) => ({ ...s, len: Math.max(s.min, (data?.booth?.[s.k] || []).reduce((a, l) => a + (l.dur || 3) + 0.25, 0.6)) }));
  }, [data, mine]); // eslint-disable-line react-hooks/exhaustive-deps
  const [at, setAt] = useState(0);
  const [lineIx, setLineIx] = useState(-1);
  const scene = scenes[Math.min(at, scenes.length - 1)];
  live.current = { scenes, lineup, onDone, onCue, onSay, data };

  useEffect(() => {
    onMusic?.(true);
    return () => onMusic?.(false);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let raf = 0;
    let i = 0;
    let t0 = performance.now();
    let was = -1;
    let said = -1;
    const loop = (now) => {
      raf = requestAnimationFrame(loop);
      const LV = live.current;
      let t = (now - t0) / 1000;
      const ready = LV.lineup.home.skaters.length && LV.lineup.away.skaters.length;
      if (i === 0 && !ready) {
        if (t > 14) {
          cancelAnimationFrame(raf);
          LV.onDone();
          return;
        }
        if (t > 3) t = 3 + Math.min(1, (t - 3) * 0.1); // the lineups are still on their way: stay on the building
      } else if (was === 0 && i === 0 && said < 0) t0 = now - t * 1000;
      if (t >= LV.scenes[i].len && (i || ready)) {
        i += 1;
        t0 = now;
        t = 0;
        said = -1;
        if (i >= LV.scenes.length) {
          cancelAnimationFrame(raf);
          LV.onDone();
          return;
        }
        rink.current?.cut();
      }
      const S = LV.scenes[i];
      if (i !== was) {
        was = i;
        setAt(i);
        setLineIx(-1);
        if (S.k === "gateHome") LV.onCue?.("cheer");
        else if (S.k === "gateAway") LV.onCue?.("groan");
        else if (S.k === "lineHome" || S.k === "ready") LV.onCue?.("swell");
        else if (S.star) LV.onCue?.("shot");
      }
      // the booth, one line after the other
      const talk = LV.data?.booth?.[S.k] || [];
      let from = 0.35;
      talk.forEach((l, n) => {
        if (t >= from && said < n) {
          said = n;
          setLineIx(n);
          LV.onSay?.(l);
        }
        from += (l.dur || 3) + 0.25;
      });
      const k = t / S.len;
      let f = { pos: new Map(), pucks: [] };
      let stand;
      let dark = 0;
      let spots = [];
      if (S.k === "arena") {
        stand = { x: 0, y: 0, yaw: -150 + 95 * ease(k), tilt: 15 + 15 * ease(k), zoom: 0.62 + 0.5 * ease(k) };
        dark = 0.8 - 0.2 * k;
        const a = t * 0.9;
        spots = [[Math.cos(a) * 46, Math.sin(a * 1.3) * 26, 17], [-Math.cos(a * 0.8) * 52, Math.cos(a * 1.1) * 24, 17], [0, 0, 20]];
      } else if (S.k.startsWith("gate")) {
        f = gateFrame(t, S.side, LV.lineup);
        const m = end(S.side);
        const first = S.side === "home";
        const go = ease((t - 2.2) / 3.5);
        stand = { x: m * (GATE + (LAP.cx - 8 - GATE) * go), y: 25 - 21 * go, yaw: 90 - m * (52 * go - 16), tilt: 13 + 17 * go, zoom: 2.7 - 1.35 * go };
        dark = first ? 0.76 : 0.5;
        spots = [[m * GATE, 38, 13], [...f.lead, first ? 15 : 12]];
        if (first) [...f.pos.values()].filter((_, n) => n % 4 === 3).forEach((p) => spots.push([p[0], p[1], 11]));
      } else if (S.k === "warm") {
        f = warmFrame(t + 3, LV.lineup);
        const m = end(mine);
        stand = { x: m * (58 - 76 * ease(k)), y: 0, yaw: -90 - m * 52 + m * 100 * ease(k), tilt: 24 + 7 * Math.sin(k * 3), zoom: 1.4 - 0.4 * Math.sin(k * Math.PI) };
      } else if (S.star) {
        f = starFrame(t, S.len, S.star, LV.lineup);
        const g = S.star.goalie;
        stand = { x: f.at[0], y: f.at[1], yaw: g ? (f.m > 0 ? 34 : 146) - 22 * f.m * k : (f.m > 0 ? 138 : 42) + f.m * 62 * ease(k), tilt: g ? 13 : 12 + 5 * k, zoom: g ? 3.7 + 0.7 * k : 4.3 - 0.7 * k };
        dark = 0.42;
        spots = [[f.at[0], f.at[1], 26], [f.m * 86, 0, 14]];
      } else if (S.k.startsWith("line")) {
        f = lineFrame(LV.lineup);
        const m = end(S.side);
        stand = { x: m * 25, y: -17 + 34 * ease(k), yaw: m > 0 ? 22 : 158, tilt: 11, zoom: 3.2 };
        dark = 0.78;
        spots = [...f.pos.entries()].filter(([, p]) => Math.sign(p[0]) === m).map(([, p]) => [p[0], p[1], 6.5]);
      } else {
        f = lineFrame(LV.lineup);
        stand = { x: 0, y: 0, yaw: -90 + 20 * k, tilt: 28 + 12 * k, zoom: 1.55 - 0.45 * ease(k) };
        dark = 0.7 * (1 - ease(k * 1.5));
      }
      rink.current?.draw({ ...f, pk: null, look: [stand.x, stand.y], stand, night: dark, spots, carrier: null, ph: "play", warm: true, view: "ice", names: "off" });
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const arena = teams?.home?.look?.arena?.name || teams?.home?.city || "";
  const line = (data?.booth?.[scene.k] || [])[lineIx];
  const st = scene.star;
  const p = st ? get(st.id) : null;
  const five = scene.k.startsWith("line") ? [...(data?.lines?.[scene.side]?.F?.[0] || []), ...(data?.lines?.[scene.side]?.D?.[0] || []), data?.goalies?.[scene.side]?.player_id].filter(Boolean) : null;
  const chip = (s) => ({ "--st-bg": colors[s].id, "--st-fg": colors[s].idInk });
  return (
    <div className={`lg-film is-${scene.k.split(":")[0]}`}>
      <LiveRink bare apiRef={rink} mapRef={noMap} colors={colors} teams={teams} roster={roster} bench={null} names="off" view="ice" mood={scene.k === "gateHome" || scene.k === "ready" ? 0.95 : 0.55} rafters={rafters} onSkipReplay={() => {}} />
      <div className="lg-film__bars" aria-hidden="true" />
      {scene.k === "arena" ? (
        <div className="lg-film__title">
          <small>{night || (arena ? `Live from ${arena}` : "Tonight")}</small>
          <div>
            {["away", "home"].map((s, n) => (
              <React.Fragment key={s}>
                {n ? <em>at</em> : null}
                <span style={chip(s)}>
                  <TeamMark team={teams?.[s]} size={92} />
                  <b>{teams?.[s]?.name || teams?.[s]?.abbr}</b>
                </span>
              </React.Fragment>
            ))}
          </div>
        </div>
      ) : null}
      {scene.k.startsWith("gate") || scene.k === "warm" ? (
        <div key={scene.k} className="lg-film__third" style={scene.side ? chip(scene.side) : undefined}>
          {scene.side ? <TeamMark team={teams?.[scene.side]} size={64} /> : null}
          <span>
            <b>{scene.side ? teams?.[scene.side]?.name : "Warm-ups"}</b>
            <small>{scene.side ? teams?.[scene.side]?.record || "" : arena}</small>
          </span>
        </div>
      ) : null}
      {p ? (
        <div key={st.id} className="lg-film__third is-star" style={chip(st.side)}>
          <PlayerHeadshot model player={{ ...p, player_id: st.id }} size="lg" showFlag={false} teamColors={{ primary: colors[st.side]?.primary, secondary: colors[st.side]?.secondary }} />
          <span>
            <b>
              <i>{p.number}</i>
              {p.name}
            </b>
            <small>{st.sub}</small>
          </span>
        </div>
      ) : null}
      {five ? (
        <div key={scene.k} className="lg-film__five" style={chip(scene.side)}>
          <strong>
            <TeamMark team={teams?.[scene.side]} size={44} />
            Starting for {teams?.[scene.side]?.abbr}
          </strong>
          <ol>
            {five.map((id, n) => (
              <li key={id} style={{ animationDelay: `${0.25 + n * 0.45}s` }}>
                <i>{get(id).number}</i>
                <b>{get(id).name}</b>
                <small>{get(id).pos}</small>
              </li>
            ))}
          </ol>
        </div>
      ) : null}
      <footer className="lg-film__foot">
        <p aria-live="polite">{line ? line.text : ""}</p>
        <button type="button" className="lg-btn is-lg" onClick={onDone}>
          Skip
        </button>
      </footer>
    </div>
  );
}
