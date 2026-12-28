import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../../services/api";
import PlayerHeadshot from "../PlayerHeadshot";
import { Rating, Tabs, TeamLogo, longDate, money } from "../kit";
import { apiError } from "./legacyApi";
import "./TradeTrees.css";

const line = (n) => {
  const s = n.stats || {};
  if (!s.gp) return "No NHL games for this club";
  return String(n.pos).startsWith("G") ? `${s.gp} GP, ${s.w} wins` : `${s.gp} GP, ${s.g} G, ${s.a} A, ${s.pts} PTS`;
};

function change(then, now) {
  const d = Number(now) - Number(then);
  if (!then || !now || !d) return null;
  return <em className={d > 0 ? "is-up" : "is-down"}>{d > 0 ? `Up ${d}` : `Down ${-d}`} since the trade</em>;
}

function Card({ node, open }) {
  const person = Boolean(node.player_id);
  const tone = node.next ? "is-moved" : node.here ? "is-here" : node.status && person ? "is-gone" : "";
  const body = person ? (
    <>
      <span className="tt-face">
        <PlayerHeadshot player={{ ...node.face, id: node.player_id, player_id: node.player_id, name: node.name, position: node.pos }} size="md" showFlag={false} />
      </span>
      <span className="tt-card__who">
        <strong>{node.name}</strong>
        <small>{[node.pos, node.age ? `age ${node.age}` : null].filter(Boolean).join(", ")}</small>
        <Rating ovr={node.ovr ?? node.ovr_then} pot={node.pot ?? node.pot_then} />
        {change(node.ovr_then, node.ovr)}
      </span>
      <span className="tt-card__facts">
        {node.drafted ? <span>Drafted{node.draft_overall ? ` #${node.draft_overall}` : ""} with the {node.label}</span> : null}
        <span><b>{line(node)}</b></span>
        {node.contract ? <span>{money(node.contract.cap_hit)} a year, {node.contract.years} left</span> : null}
        {node.retained_pct ? <span>{Math.round(node.retained_pct * (node.retained_pct <= 1 ? 100 : 1))}% of the salary was kept by the other club</span> : null}
      </span>
      {node.next ? null : <span className="tt-card__status">{node.status}</span>}
      {node.value > 0 ? <span className="tt-card__value"><b>{Math.round(node.value)}</b> value</span> : null}
    </>
  ) : (
    <>
      <span className="tt-face is-pick"><span>R{node.round}</span></span>
      <span className="tt-card__who"><strong>{node.year ? `${node.year} round ${node.round}` : node.label}</strong><small>Draft pick{node.pick_from ? `, from ${node.pick_from}` : ""}</small></span>
      {node.next ? null : <span className="tt-card__status">{node.status}</span>}
    </>
  );
  return person && open
    ? <button type="button" className={`tt-card ${tone}`} onClick={() => open(node.player_id)}>{body}</button>
    : <div className={`tt-card ${tone}`}>{body}</div>;
}

/** One level of the tree. A piece that was traded again drops through its next deal to whatever came back. */
function Level({ nodes, open }) {
  return (
    <ul>
      {nodes.map((n, i) => (
        <li key={`${n.id}-${i}`}>
          <Card node={n} open={open} />
          {n.next ? (
            <ul>
              <li>
                <div className="tt-deal">
                  <TeamLogo team={n.next.to} />
                  <span><b>Traded to {n.next.to.abbr}</b><small>{longDate(n.next.date)}</small></span>
                  {n.next.with?.length ? <small className="tt-deal__with">Went with {n.next.with.join(", ")}</small> : null}
                </div>
                {n.children?.length ? <Level nodes={n.children} open={open} /> : null}
              </li>
            </ul>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

const count = (nodes) => nodes.reduce((n, x) => n + 1 + count(x.children || []), 0);

function Tree({ tree, open }) {
  const box = useRef(null);
  const inner = useRef(null);
  const [zoom, setZoom] = useState(1);
  const fit = useCallback(() => {
    const b = box.current;
    const t = inner.current;
    if (!b || !t) return;
    const wide = t.scrollWidth / (Number(t.style.zoom) || 1);
    setZoom(window.innerWidth <= 760 ? 1 : Math.max(0.8, Math.min(1, (b.clientWidth - 12) / wide)));
  }, []);
  useLayoutEffect(fit, [tree, fit]);
  useLayoutEffect(() => {
    const b = box.current;
    if (b) b.scrollLeft = (b.scrollWidth - b.clientWidth) / 2;
  }, [tree, zoom]);
  return (
    <>
      <div className="tt-tools">
        <small>Value is points scored for the club, plus a little for each game played.</small>
        <span>
          <button type="button" className="dk-btn" onClick={() => setZoom((z) => Math.max(0.5, z - 0.15))} aria-label="Smaller">−</button>
          <button type="button" className="dk-btn" onClick={fit}>Fit</button>
          <button type="button" className="dk-btn" onClick={() => setZoom((z) => Math.min(1.3, z + 0.15))} aria-label="Bigger">+</button>
        </span>
      </div>
      <div className="tt-scroll" ref={box}>
        <div className="tt-tree" ref={inner} style={{ zoom }}>
          <ul>
            <li>
              <div className="tt-root">
                <span className="tt-root__logos">{tree.sides.map((s) => <TeamLogo key={s.team.id} team={s.team} />)}</span>
                <span><b>The trade</b><small>{longDate(tree.date)}</small></span>
                <strong>{tree.verdict.text}</strong>
              </div>
              <ul>
                {tree.sides.map((s) => (
                  <li key={s.team.id}>
                    <div className={`tt-club${tree.verdict.team_id === s.team.id ? " is-ahead" : ""}`}>
                      <TeamLogo team={s.team} />
                      <span><b>{s.team.name || s.team.abbr} got</b><small>{count(s.nodes)} {count(s.nodes) === 1 ? "piece" : "pieces"} so far</small></span>
                      <span className="tt-club__value"><b>{Math.round(s.value)}</b><small>value</small></span>
                    </div>
                    {s.nodes.length ? <Level nodes={s.nodes} open={open} /> : null}
                  </li>
                ))}
              </ul>
            </li>
          </ul>
        </div>
      </div>
    </>
  );
}

/** A trade, who each club got, and everything those pieces became. */
export default function TradeTrees({ teamId, userTeamId, openPlayer, teamName, focusTradeId = "" }) {
  const [scope, setScope] = useState("club");
  const [query, setQuery] = useState("");
  const [list, setList] = useState(null);
  const [picked, setPicked] = useState(focusTradeId);
  const [tree, setTree] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    const wait = setTimeout(() => {
      api.get("/api/franchise/trade/trees", { params: { team_id: scope === "club" ? teamId : "", q: query } })
        .then(({ data }) => {
          if (!live) return;
          setList(data);
          setError("");
          setPicked((id) => (id && (id === focusTradeId || data.trades.some((t) => t.trade_id === id)) ? id : data.trades.reduce((best, t) => (t.moved_again > (best?.moved_again ?? -1) ? t : best), null)?.trade_id || ""));
        })
        .catch((e) => live && setError(apiError(e)));
    }, query ? 250 : 0);
    return () => {
      live = false;
      clearTimeout(wait);
    };
  }, [scope, query, teamId, focusTradeId]);

  useEffect(() => {
    if (!picked) {
      setTree(null);
      return undefined;
    }
    let live = true;
    api.get(`/api/franchise/trade/trees/${encodeURIComponent(picked)}`)
      .then(({ data }) => live && setTree(data))
      .catch((e) => live && setError(apiError(e)));
    return () => {
      live = false;
    };
  }, [picked]);

  const club = teamName?.(teamId) || (String(teamId) === String(userTeamId) ? "Your club" : "This club");
  return (
    <section className="dk tt">
      <aside className="tt-list">
        <div className="tt-list__find">
          <Tabs label="Which trades" value={scope} onChange={setScope} items={[["club", club], ["league", "Whole league"]]} />
          <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a player" aria-label="Find a traded player" />
        </div>
        {list && !list.trades.length ? <p className="dk-none">{query ? "No trade with that name." : `${club} hasn't made a trade yet.`}</p> : null}
        <ol>
          {(list?.trades || []).map((t) => (
            <li key={t.trade_id}>
              <button type="button" className={`tt-row${picked === t.trade_id ? " is-on" : ""}`} onClick={() => setPicked(t.trade_id)}>
                <span className="tt-row__logos">{t.teams.slice(0, 2).map((x) => <TeamLogo key={x.id} team={x} />)}</span>
                <b>{t.players.length ? t.players.join(", ") : "Draft picks only"}</b>
                <small>{longDate(t.date)}{t.moved_again ? `, ${t.moved_again} moved again` : ""}</small>
              </button>
            </li>
          ))}
        </ol>
      </aside>
      <div>
        {error ? <p className="dk-none" role="alert">{error}</p> : null}
        {!tree && !error ? <p className="dk-none">{list && !list.trades.length ? "Pick another club or search the league." : "Loading the tree"}</p> : null}
        {tree ? (
          <>
            <h2>{tree.sides.map((s) => s.team.name || s.team.abbr).join(" and ")}</h2>
            <Tree tree={tree} open={openPlayer} />
          </>
        ) : null}
      </div>
    </section>
  );
}
