import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { resolveFranchiseTeamLogo } from "../../utils/teamLogos";

/*
 * Training camp opening: the bridge from free agency into the new season.
 * Act 1 (intro): the old season's calendar page tears away and a Zamboni resurfaces the ice,
 * revealing the new season. Act 2 (board): report day — locker room, the coach's whiteboard of
 * job battles, new faces, and the road to opening night. Act 3: blow the whistle to start camp.
 * Data: next_season.training_camp from the backend; older servers fall back to the roster.
 */

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const SLOTS = { F: 12, D: 6, G: 2 };
const GROUP_LABEL = { F: "Forwards", D: "Defence", G: "Goalies" };

function num(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function ovr99(v) {
  const n = num(v);
  if (n == null) return null;
  return Math.round(n <= 1.5 ? n * 99 : n);
}

function groupOf(pos) {
  const p = String(pos || "").toUpperCase();
  if (p.startsWith("G")) return "G";
  if (p.startsWith("D") || p === "LD" || p === "RD") return "D";
  return "F";
}

function fmtDate(iso, long = false) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(iso || ""));
  if (!m) return "";
  const mon = MONTHS[Number(m[2]) - 1] || "";
  return long ? `${mon} ${Number(m[3])}, ${m[1]}` : `${mon} ${Number(m[3])}`;
}

function daysBetween(a, b) {
  const da = Date.parse(String(a || "").slice(0, 10));
  const db = Date.parse(String(b || "").slice(0, 10));
  if (!Number.isFinite(da) || !Number.isFinite(db)) return null;
  return Math.round((db - da) / 86400000);
}

function money(v) {
  const n = num(v);
  if (n == null) return "";
  return `$${n.toFixed(Math.abs(n) >= 10 ? 1 : 2)}M`;
}

function nickname(teamName) {
  const name = String(teamName || "").trim();
  const multi = ["Maple Leafs", "Red Wings", "Blue Jackets", "Golden Knights"];
  const hit = multi.find((n) => name.endsWith(n));
  if (hit) return hit;
  const parts = name.split(/\s+/);
  return parts.length > 1 ? parts[parts.length - 1] : name;
}

function useFitCount(rowPx) {
  const ref = useRef(null);
  const [n, setN] = useState(6);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const measure = () => setN(Math.max(1, Math.floor(el.clientHeight / rowPx)));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [rowPx]);
  return [ref, n];
}

/** Older servers: no camp block yet. Build what we honestly can from the roster. */
function campFromRoster(franchiseState, ns) {
  const roster = Array.isArray(franchiseState?.roster) ? franchiseState.roster : [];
  if (!roster.length) return null;
  const rows = roster.map((p) => ({
    ...p,
    player_id: String(p.player_id || p.id || ""),
    name: p.name || p.full_name || "",
    position: p.position,
    group: groupOf(p.position),
    age: num(p.age),
    ovr: ovr99(p.ovr ?? p.overall) || 0,
    level: "NHL",
    entry_level: Boolean(p.contract?.is_entry_level),
  }));
  const groups = [];
  const battles = [];
  Object.entries(SLOTS).forEach(([g, slots]) => {
    const list = rows.filter((r) => r.group === g).sort((a, b) => b.ovr - a.ovr);
    if (!list.length) return;
    const cut = list[Math.min(slots, list.length) - 1].ovr;
    const lockN = Math.max(0, slots - (g === "G" ? 1 : 2));
    const contenders = list.slice(lockN).filter((r) => r.ovr >= cut - 6).slice(0, g === "G" ? 3 : 4);
    groups.push({ group: g, label: GROUP_LABEL[g], slots, in_camp: list.length, locks: list.slice(0, lockN), cut_ovr: cut, long_shots: [] });
    if (contenders.length > slots - lockN) {
      battles.push({
        group: g,
        title: g === "G" ? "The backup job" : `Last ${slots - lockN} ${g === "F" ? "forward" : "defence"} spots`,
        open_spots: slots - lockN,
        candidates: contenders.map((r) => ({ ...r, gap: Math.round((r.ovr - cut) * 10) / 10 })),
        closeness: contenders[0].ovr - contenders[contenders.length - 1].ovr,
      });
    }
  });
  battles.sort((a, b) => a.closeness - b.closeness);
  const ages = rows.map((r) => r.age).filter(Boolean);
  return {
    fallback: true,
    season_year: ns?.season_year,
    season_label: ns?.season_label,
    first_opponent: ns?.first_opponent,
    opening_night: ns?.opening_night,
    camp_opens: ns?.preseason_start,
    schedule_games: ns?.schedule_games,
    beats: [
      ns?.preseason_start ? { key: "camp", label: "Camp opens", iso: ns.preseason_start } : null,
      ns?.opening_night ? { key: "opening", label: "Opening night", iso: ns.opening_night } : null,
    ].filter(Boolean),
    in_camp: rows.length,
    nhl_count: rows.length,
    roster_limit: 23,
    avg_age: ages.length ? Math.round((ages.reduce((a, b) => a + b, 0) / ages.length) * 10) / 10 : null,
    avg_ovr: rows.length ? Math.round((rows.reduce((a, r) => a + r.ovr, 0) / rows.length) * 10) / 10 : null,
    new_faces: [],
    rookies: rows.filter((r) => (r.age || 99) <= 21 || r.entry_level).sort((a, b) => b.ovr - a.ovr).slice(0, 8),
    veterans: rows.filter((r) => (r.age || 0) >= 33).sort((a, b) => b.ovr - a.ovr).slice(0, 5),
    summer_risers: [],
    depth: { groups, battles },
    cap: {},
    last_season: {},
    expectation: null,
  };
}

function Face({ row, size = 64 }) {
  const player = useMemo(
    () => ensurePlayerHeadshotFields({ ...row, id: row?.player_id || row?.id, full_name: row?.name }),
    [row]
  );
  return (
    <span className="tcmp-face" style={{ width: size, height: size }}>
      <PlayerHeadshot player={player} size="sm" preferPhoto showFlag={false} style={{ "--size": `${size}px` }} />
    </span>
  );
}

function Intro({ fromLabel, toLabel, teamName, logo, onDone }) {
  useEffect(() => {
    const t = setTimeout(onDone, 3600);
    return () => clearTimeout(t);
  }, [onDone]);
  return (
    <div className="tcmp-intro" onClick={onDone} role="presentation">
      <div className="tcmp-cal" aria-hidden="true">
        <div className="tcmp-cal-rings">
          <i /><i /><i /><i />
        </div>
        <div className="tcmp-cal-sheet is-new">
          <span className="tcmp-cal-sup">Season</span>
          <strong>{toLabel}</strong>
          <span className="tcmp-cal-sub">Camp opens</span>
        </div>
        <div className="tcmp-cal-sheet is-old">
          <span className="tcmp-cal-sup">Season</span>
          <strong>{fromLabel || "Offseason"}</strong>
          <span className="tcmp-cal-sub">Signed, sealed, done</span>
        </div>
      </div>
      <div className="tcmp-intro-words">
        {logo ? <img className="tcmp-intro-logo" src={logo} alt="" draggable={false} /> : null}
        <div className="tcmp-intro-big">Camp opens</div>
        <div className="tcmp-intro-team">{teamName}</div>
      </div>
      <div className="tcmp-rink" aria-hidden="true">
        <div className="tcmp-rink-fresh" />
        <div className="tcmp-zam">
          <div className="tcmp-zam-body">
            <span className="tcmp-zam-cab" />
            <span className="tcmp-zam-driver" />
            <span className="tcmp-zam-word">ZAMBONI</span>
          </div>
          <span className="tcmp-zam-wheel is-a" />
          <span className="tcmp-zam-wheel is-b" />
          <span className="tcmp-zam-mist" />
        </div>
      </div>
      <div className="tcmp-intro-skip">Click to skip</div>
    </div>
  );
}

function Battle({ battle }) {
  const cands = battle.candidates || [];
  const open = num(battle.open_spots) || 1;
  return (
    <div className={`tcmp-battle is-${String(battle.group || "F").toLowerCase()}`}>
      <div className="tcmp-battle-hd">
        <span className="tcmp-marker">{battle.title}</span>
        <span className="tcmp-battle-odds">
          {cands.length} for {open}
          {num(battle.closeness) != null ? ` · ${battle.closeness <= 1 ? "dead even" : `${battle.closeness} OVR spread`}` : ""}
        </span>
      </div>
      <div className="tcmp-mags">
        {cands.map((c, i) => (
          <React.Fragment key={c.player_id || c.name}>
            {i === open ? <span className="tcmp-cutline" aria-label="Cut line"><b>cut line</b></span> : null}
            <div className={`tcmp-mag${i < open ? " is-in" : ""}${c.level === "AHL" ? " is-ahl" : ""}`} style={{ "--tilt": `${((i * 37) % 7) - 3}deg` }}>
              <span className="tcmp-pin" aria-hidden="true" />
              <Face row={c} size={58} />
              <div className="tcmp-mag-body">
                <span className="tcmp-mag-name">{c.name}</span>
                <span className="tcmp-mag-meta">
                  {c.position}
                  {c.age ? ` · ${c.age}` : ""}
                  {c.level === "AHL" ? " · from AHL" : ""}
                  {c.arrival ? ` · ${c.arrival === "Free agency" ? "signed" : c.arrival.toLowerCase()}` : ""}
                </span>
              </div>
              <span className="tcmp-mag-ovr">{Math.round(c.ovr)}</span>
            </div>
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

function DepthTally({ groups }) {
  return (
    <div className="tcmp-tally">
      {groups.map((g) => (
        <div key={g.group} className="tcmp-tally-row">
          <span className="tcmp-tally-name">{g.label}</span>
          <span className="tcmp-tally-dots" aria-label={`${g.locks.length} of ${g.slots} jobs locked`}>
            {Array.from({ length: g.slots }).map((_, i) => (
              <i key={i} className={i < g.locks.length ? "is-lock" : "is-open"} />
            ))}
          </span>
          <span className="tcmp-tally-num">
            {g.locks.length}/{g.slots} locked · {g.in_camp} in camp
          </span>
        </div>
      ))}
    </div>
  );
}

function FaceList({ rows, mode }) {
  const [ref, perPage] = useFitCount(70);
  const [page, setPage] = useState(0);
  useEffect(() => setPage(0), [mode]);
  const pages = Math.max(1, Math.ceil(rows.length / perPage));
  const safe = Math.min(page, pages - 1);
  const slice = rows.slice(safe * perPage, safe * perPage + perPage);
  return (
    <>
      <div className="tcmp-list" ref={ref}>
        {slice.map((r) => (
          <div key={r.player_id || r.name} className="tcmp-row">
            <Face row={r} size={52} />
            <div className="tcmp-row-body">
              <span className="tcmp-row-name">{r.name}</span>
              <span className="tcmp-row-meta">
                {r.position}
                {r.age ? ` · ${r.age}` : ""}
                {num(r.cap_hit) ? ` · ${money(r.cap_hit)}` : ""}
                {num(r.years_left) ? ` × ${r.years_left}y` : ""}
                {r.level === "AHL" ? " · AHL" : ""}
              </span>
            </div>
            {mode === "new" && r.arrival ? (
              <span className={`tcmp-stamp is-${String(r.arrival).toLowerCase().replace(/\s+/g, "-")}`}>{r.arrival}</span>
            ) : mode === "risers" && num(r.summer_delta) ? (
              <span className="tcmp-stamp is-up">+{r.summer_delta}</span>
            ) : null}
            <span className="tcmp-row-ovr">{Math.round(r.ovr)}</span>
          </div>
        ))}
        {!slice.length ? (
          <p className="tcmp-quiet">
            {mode === "new" ? "Same group as last spring. No new arrivals this summer." : "Nobody in this group yet."}
          </p>
        ) : null}
      </div>
      {pages > 1 ? (
        <div className="tcmp-pager">
          <button type="button" disabled={safe <= 0} onClick={() => setPage(safe - 1)} aria-label="Previous page">‹</button>
          <span>{safe + 1} / {pages}</span>
          <button type="button" disabled={safe >= pages - 1} onClick={() => setPage(safe + 1)} aria-label="Next page">›</button>
        </div>
      ) : null}
    </>
  );
}

function Road({ beats, opponent, opponentLogo, scheduleGames }) {
  if (!beats.length) return <div className="tcmp-road is-empty">Calendar loads when the season is generated.</div>;
  const first = beats[0]?.iso;
  return (
    <div className="tcmp-road">
      <div className="tcmp-road-line" aria-hidden="true" />
      <span className="tcmp-road-puck" aria-hidden="true" />
      {beats.map((b, i) => {
        const d = i === 0 ? null : daysBetween(first, b.iso);
        return (
          <div key={b.key} className={`tcmp-stop is-${b.key}${i === 0 ? " is-now" : ""}`}>
            <span className="tcmp-stop-dot" aria-hidden="true" />
            <span className="tcmp-stop-date">{fmtDate(b.iso)}</span>
            <span className="tcmp-stop-name">{b.label}</span>
            {b.key === "opening" && opponent ? (
              <span className="tcmp-stop-vs">
                {opponentLogo ? <img src={opponentLogo} alt="" draggable={false} /> : null}
                vs {nickname(opponent)}
              </span>
            ) : d != null ? (
              <span className="tcmp-stop-in">Day {d + 1}</span>
            ) : (
              <span className="tcmp-stop-in">{scheduleGames ? `${scheduleGames} games ahead` : "Day 1"}</span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function teamLogo(t) {
  if (!t) return "";
  return resolveFranchiseTeamLogo({ team_abbrev: t.abbr || undefined, name: t.name, team_name: t.name, full_name: t.name }, t.name || t.abbr || "");
}

function Move({ n }) {
  if (n == null || n === 0) return <span className="tcmp-lo-move is-flat">—</span>;
  return <span className={`tcmp-lo-move ${n > 0 ? "is-up" : "is-down"}`}>{n > 0 ? `▲${n}` : `▼${Math.abs(n)}`}</span>;
}

function RankRow({ r }) {
  const logo = teamLogo(r);
  return (
    <li className={`tcmp-lo-row${r.is_user ? " is-me" : ""}`}>
      <b className="tcmp-lo-rank">{r.proj_rank}</b>
      {logo ? <img src={logo} alt="" draggable={false} /> : <i className="tcmp-lo-nologo" />}
      <div className="tcmp-lo-name">
        <strong>{r.name}</strong>
        <small>
          F {r.f} · D {r.d} · G {r.g}
          {r.top_add ? ` · added ${r.top_add.name}` : ""}
        </small>
      </div>
      <span className={`tcmp-lo-tier is-${String(r.tier || "").toLowerCase().replace(/\s+/g, "-")}`}>{r.tier}</span>
      <div className="tcmp-lo-last">
        <b>{r.last_pts ?? "—"}</b>
        <small>pts last yr</small>
      </div>
      <Move n={r.move} />
    </li>
  );
}

/** Around the league: favourites, basement, defending champs and the summer's headlines. */
function LeagueOutlook({ outlook, seasonLabel }) {
  const o = outlook || {};
  const champ = o.champion;
  const me = o.user;
  const champLogo = teamLogo(champ);
  return (
    <main className="tcmp-main tcmp-league">
      <section className="tcmp-lo-col">
        <div className="tcmp-sec-hd">Defending champions</div>
        {champ ? (
          <div className="tcmp-lo-champ">
            <span className="tcmp-lo-cup" aria-hidden="true" />
            {champLogo ? <img src={champLogo} alt="" draggable={false} /> : null}
            <strong>{champ.name}</strong>
            <p>
              {champ.runner_up ? `Beat the ${champ.runner_up.name} in the Final.` : "Lifted the Cup last spring."}
              {champ.proj_rank ? ` Projected #${champ.proj_rank} on paper this year.` : ""}
            </p>
            {champ.is_user ? <span className="tcmp-lo-flag">That's you — everyone's gunning for you</span> : null}
          </div>
        ) : (
          <div className="tcmp-quiet">No champion on file from last season.</div>
        )}
        {me ? (
          <div className={`tcmp-lo-me is-${String(me.tier || "").toLowerCase().replace(/\s+/g, "-")}`}>
            <span className="tcmp-sec-hd">Where you stack up</span>
            <div className="tcmp-lo-me-grid">
              <div><b>#{me.proj_rank}</b><small>of {o.teams} on paper</small></div>
              <div><b>{me.tier}</b><small>preseason tier</small></div>
              <div><b>{me.last_rank ? `#${me.last_rank}` : "—"}</b><small>last season</small></div>
            </div>
            <p>
              {me.move > 0
                ? `Your summer moved you up ${me.move} spot${me.move === 1 ? "" : "s"} on paper.`
                : me.move < 0
                  ? `On paper you've slipped ${Math.abs(me.move)} spot${me.move === -1 ? "" : "s"} from last year's finish.`
                  : "Right about where you finished last year."}
            </p>
          </div>
        ) : null}
        {(o.division?.teams || []).length ? (
          <div className="tcmp-lo-div">
            <span className="tcmp-sec-hd">{o.division.name ? `${o.division.name} division race` : "Your division"}</span>
            <ol>
              {o.division.teams.map((r, i) => {
                const lg = teamLogo(r);
                return (
                  <li key={r.id} className={r.is_user ? "is-me" : ""}>
                    <i>{i + 1}</i>
                    {lg ? <img src={lg} alt="" draggable={false} /> : <span />}
                    <strong>{r.abbr || r.name}</strong>
                    <small>#{r.proj_rank} league</small>
                    <b>{Number(r.strength || 0).toFixed(1)}</b>
                  </li>
                );
              })}
            </ol>
          </div>
        ) : null}
      </section>

      <section className="tcmp-lo-col is-wide">
        <div className="tcmp-sec-hd">Preseason power rankings · {seasonLabel}</div>
        <div className="tcmp-lo-board">
          {(o.rankings || []).length ? (
            ["Contender", "Playoff team", "Bubble", "Rebuilding"].map((tier) => {
              const rows = o.rankings.filter((r) => r.tier === tier);
              if (!rows.length) return null;
              return (
                <div key={tier} className={`tcmp-lo-group is-${tier.toLowerCase().replace(/\s+/g, "-")}`}>
                  <span className="tcmp-marker">{tier === "Contender" ? "The favourites" : tier === "Playoff team" ? "In the hunt" : tier === "Bubble" ? "On the bubble" : "The basement"}</span>
                  <ol>{rows.map((r) => <RankRow key={r.id} r={r} />)}</ol>
                </div>
              );
            })
          ) : (
            <>
              <div className="tcmp-lo-group">
                <span className="tcmp-marker">The favourites</span>
                <ol>{(o.contenders || []).map((r) => <RankRow key={r.id} r={r} />)}</ol>
              </div>
              {(o.basement || []).length ? (
                <div className="tcmp-lo-group is-low">
                  <span className="tcmp-marker">The basement</span>
                  <ol>{o.basement.map((r) => <RankRow key={r.id} r={r} />)}</ol>
                </div>
              ) : null}
            </>
          )}
          <p className="tcmp-lo-note">Ranked by the opening-night roster: top 12 forwards, top 6 defence, the starting goalie and the top stars. ▲▼ is the change from last season's finish.</p>
        </div>
      </section>

      <section className="tcmp-lo-col">
        <div className="tcmp-sec-hd">Summer headlines</div>
        <div className="tcmp-lo-news">
          {(o.signings || []).length ? (
            <div className="tcmp-lo-card">
              <h4>Biggest signings</h4>
              <ul>
                {o.signings.slice(0, 5).map((sg, i) => {
                  const lg = teamLogo(sg.team);
                  return (
                    <li key={`${sg.name}-${i}`}>
                      {lg ? <img src={lg} alt="" draggable={false} /> : null}
                      <span><strong>{sg.name}</strong><small>{sg.pos} · {sg.ovr} OVR</small></span>
                      <b>{money(sg.aav_m)}{sg.years ? ` × ${sg.years}` : ""}</b>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}
          {o.first_pick ? (
            <div className="tcmp-lo-card is-pick">
              <h4>First overall</h4>
              <p><strong>{o.first_pick.name}</strong> {o.first_pick.pos ? `(${o.first_pick.pos}) ` : ""}went to the {o.first_pick.team?.name}.</p>
            </div>
          ) : null}
          {o.climber || o.faller ? (
            <div className="tcmp-lo-card">
              <h4>Biggest swings on paper</h4>
              {o.climber ? <p><span className="tcmp-lo-move is-up">▲{o.climber.move}</span> {o.climber.name} — from #{o.climber.last_rank} to #{o.climber.proj_rank}</p> : null}
              {o.faller ? <p><span className="tcmp-lo-move is-down">▼{Math.abs(o.faller.move)}</span> {o.faller.name} — from #{o.faller.last_rank} to #{o.faller.proj_rank}</p> : null}
            </div>
          ) : null}
          {(o.awards || []).length ? (
            <div className="tcmp-lo-card">
              <h4>Reigning award winners</h4>
              <ul className="is-awards">
                {o.awards.map((a) => (
                  <li key={a.award}><span><strong>{a.winner}</strong><small>{a.award}</small></span>{a.team ? <b>{a.team}</b> : null}</li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      </section>
    </main>
  );
}

const SP_TABS = [
  ["stories", "Storylines"],
  ["standings", "Standings"],
  ["moves", "Summer moves"],
  ["drama", "Contracts & drama"],
  ["players", "Players to watch"],
  ["units", "Team units"],
  ["movers", "Movers & milestones"],
  ["schedule", "Your schedule"],
  ["office", "League office"],
  ["intl", "International"],
];
const DIR_TONE = { all_in: "gold", contend: "good", push: "sky", crossroads: "warn", rebuild: "red" };
const STORY_ICON = { contract: "$", unhappy: "!", holdout: "✍", tension: "⚡", intl: "◎", trade: "⇄", retire: "★", direction: "➜", breakout: "▲", milestone: "◆", decline: "▼", rules: "§", coach: "☎", schedule: "✈" };
const STORY_KIND = { unhappy: "Locker room", tension: "Political tension", intl: "International", milestone: "Milestone watch", decline: "Summer slide", rules: "Board of Governors", coach: "Behind the bench", schedule: "Schedule" };

function TeamChip({ t, small = false }) {
  if (!t) return null;
  const lg = teamLogo(t);
  return (
    <span className={`tcmp-sp-chip${small ? " is-small" : ""}`}>
      {lg ? <img src={lg} alt="" draggable={false} /> : null}
      <b>{t.abbr || t.name}</b>
    </span>
  );
}

function PlayerLine({ p, right }) {
  if (!p) return null;
  return (
    <li className="tcmp-sp-pl">
      <Face row={p} size={40} />
      <span className="tcmp-sp-pl-name">
        <strong>{p.name}</strong>
        <small>
          {[p.position, p.age ? `${p.age}y` : null, p.team?.abbr].filter(Boolean).join(" · ")}
        </small>
      </span>
      <b className="tcmp-sp-ovr">{p.ovr}</b>
      {right ? <em>{right}</em> : null}
    </li>
  );
}

function SpStories({ pre }) {
  const rows = pre.storylines || [];
  if (!rows.length) return <div className="tcmp-quiet">A quiet summer: no big storylines on file.</div>;
  return (
    <div className="tcmp-sp-feed">
      {rows.map((s, i) => (
        <article key={`${s.kind}-${i}`} className={`tcmp-sp-story is-${s.tone || "neutral"}`}>
          <i className="tcmp-sp-story-ic" aria-hidden="true">{STORY_ICON[s.kind] || "•"}</i>
          {s.player ? <Face row={s.player} size={56} /> : null}
          <div>
            <span className="tcmp-sp-kind">{STORY_KIND[s.kind] || s.kind}</span>
            <strong>{s.title}</strong>
            {s.body ? <p>{s.body}</p> : null}
          </div>
        </article>
      ))}
    </div>
  );
}

function SpStandings({ pre }) {
  const confs = pre.conferences || [];
  return (
    <div className="tcmp-sp-confs">
      {confs.map((c) => (
        <div key={c.name} className="tcmp-sp-conf">
          <span className="tcmp-marker">{c.name || "League"}</span>
          <ol>
            {c.teams.map((t) => {
              const lg = teamLogo(t);
              const lo = Math.max(55, t.range?.[0] ?? t.proj_pts - 9);
              const hi = Math.min(125, t.range?.[1] ?? t.proj_pts + 9);
              return (
                <li key={t.id} className={`${t.is_user ? "is-me " : ""}${t.conf_rank === 8 ? "is-line" : ""}`}>
                  <i>{t.conf_rank}</i>
                  {lg ? <img src={lg} alt="" draggable={false} /> : <span />}
                  <span className="tcmp-sp-tn">
                    <strong>{t.name}</strong>
                    <small className={`is-${DIR_TONE[t.direction?.key] || "sky"}`}>{t.direction?.label}</small>
                  </span>
                  <span className="tcmp-sp-range" title={`${lo}-${hi} points`}>
                    <i style={{ left: `${((lo - 55) / 70) * 100}%`, width: `${((hi - lo) / 70) * 100}%` }} />
                    <b style={{ left: `${((t.proj_pts - 55) / 70) * 100}%` }} />
                  </span>
                  <b className="tcmp-sp-pts">{t.proj_pts}</b>
                </li>
              );
            })}
          </ol>
        </div>
      ))}
      <p className="tcmp-lo-note">Projected points from the same team-strength model the sim plays games with, ±9 for the bounces. Top 8 in each conference make it (the line is drawn under 8th).</p>
    </div>
  );
}

function SpMoves({ pre }) {
  const teams = (pre.projections || []).filter((t) => (t.adds || []).length || (t.losses || []).length);
  return (
    <div className="tcmp-sp-two">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Who changed the most</div>
        {teams.length ? teams.map((t) => (
          <div key={t.id} className={`tcmp-lo-card tcmp-sp-move${t.is_user ? " is-me" : ""}`}>
            <h4><TeamChip t={t} small /> <span className={`tcmp-sp-dir is-${DIR_TONE[t.direction?.key] || "sky"}`}>{t.direction?.label}</span></h4>
            <div className="tcmp-sp-io">
              <ul className="is-in">{(t.adds || []).map((a) => <li key={a.name}><b>+</b> {a.name} <small>{a.ovr} · {a.via}</small></li>)}</ul>
              <ul className="is-out">{(t.losses || []).map((a) => <li key={a.name}><b>−</b> {a.name} <small>{a.ovr}{a.to ? ` → ${a.to.abbr}` : ""}</small></li>)}</ul>
            </div>
          </div>
        )) : <div className="tcmp-quiet">Rosters barely moved this summer.</div>}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Summer trades</div>
        {(pre.trades || []).length ? (pre.trades || []).map((tr, i) => (
          <div key={i} className={`tcmp-lo-card${tr.user ? " is-pick" : ""}`}>
            <h4>{tr.teams.map((t) => <TeamChip key={t.id} t={t} small />)}</h4>
            <p>{tr.headline}</p>
          </div>
        )) : <div className="tcmp-quiet">No trades this summer.</div>}
        {(pre.retirements || []).length ? (
          <div className="tcmp-lo-card">
            <h4>Retired this summer</h4>
            <ul>{pre.retirements.map((r) => <li key={r.name}><span><strong>{r.name}</strong><small>{r.position} · {r.ovr} OVR · {r.age}</small></span></li>)}</ul>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function SpDrama({ pre }) {
  const cy = pre.contract_years || {};
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Contract years · {cy.ufa_total || 0} UFAs next summer</div>
        <ul className="tcmp-sp-list">{(cy.headliners || []).map((p) => <PlayerLine key={p.player_id} p={p} right={money(p.cap_hit)} />)}</ul>
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Your players in a contract year</div>
        {(cy.yours || []).length ? (
          <ul className="tcmp-sp-list">{cy.yours.map((p) => <PlayerLine key={p.player_id} p={p} right={p.rights} />)}</ul>
        ) : <div className="tcmp-quiet">Nobody on your roster is playing for a new deal.</div>}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Locker-room trouble</div>
        {(pre.unhappy || []).length ? (
          <ul className="tcmp-sp-list">{pre.unhappy.map((p, i) => <PlayerLine key={p.player_id || i} p={p} right={p.gripe} />)}</ul>
        ) : <div className="tcmp-quiet">Every room is happy. For now.</div>}
        {(pre.holdouts || []).length ? (
          <>
            <div className="tcmp-sec-hd">RFA drama</div>
            <ul className="tcmp-sp-list">{pre.holdouts.map((p, i) => <PlayerLine key={p.player_id || i} p={p} right={p.note} />)}</ul>
          </>
        ) : null}
      </div>
    </div>
  );
}

function SpPlayers({ pre }) {
  const w = pre.watch || {};
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Award favourites</div>
        {(w.awards || []).map((a) => (
          <div key={a.award} className="tcmp-lo-card tcmp-sp-award">
            <h4>{a.award}</h4>
            <ol>{(a.favorites || []).map((p, i) => <li key={p.player_id || i}><i>{i + 1}</i><strong>{p.name}</strong><small>{p.team?.abbr} · {p.ovr}</small></li>)}</ol>
          </div>
        ))}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Breakout watch</div>
        <ul className="tcmp-sp-list">{(w.breakout || []).map((p) => <PlayerLine key={p.player_id} p={p} right={Number(p.delta) > 0 ? `▲${p.delta}` : p.pot ? `POT ${p.pot}` : null} />)}</ul>
        <div className="tcmp-sec-hd">Rookies to watch</div>
        <ul className="tcmp-sp-list">{(w.rookies || []).map((p) => <PlayerLine key={p.player_id} p={p} />)}</ul>
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Father Time watch</div>
        <ul className="tcmp-sp-list">{(w.decline || []).map((p) => <PlayerLine key={p.player_id} p={p} right={`${p.age}y`} />)}</ul>
        {(pre.cup_odds || []).length ? (
          <div className="tcmp-lo-card tcmp-sp-cup">
            <h4>Cup favourites (est.)</h4>
            <ol>{pre.cup_odds.map((t) => <li key={t.id}><TeamChip t={t} small /><b>{t.pct}%</b></li>)}</ol>
          </div>
        ) : null}
      </div>
    </div>
  );
}

const UNIT_COLS = [
  ["top6", "Top 6 F"],
  ["bottom6", "Bottom 6"],
  ["top4d", "Top 4 D"],
  ["bottom_d", "3rd pair"],
  ["g1", "Starter G"],
  ["avg_age", "Age"],
];

function rankTone(rank, n) {
  if (!rank) return "";
  if (rank <= 5) return "is-top";
  if (rank > (n || 32) - 5) return "is-low";
  return "";
}

function SpUnits({ pre }) {
  const u = pre.units || {};
  const rows = u.teams || [];
  const [sortKey, setSortKey] = useState("top6");
  if (!rows.length) return <div className="tcmp-quiet">Unit rankings are not available for this save.</div>;
  const sorted = [...rows].sort((a, b) => (a.ranks?.[sortKey] || 99) - (b.ranks?.[sortKey] || 99));
  return (
    <div className="tcmp-sp-two">
      <div className="tcmp-sp-col tcmp-sp-wide">
        <div className="tcmp-sec-hd">Every lineup, unit by unit · click a column to rank</div>
        <table className="tcmp-sp-units">
          <thead>
            <tr>
              <th>Team</th>
              {UNIT_COLS.map(([k, label]) => (
                <th key={k} className={sortKey === k ? "is-sort" : ""} onClick={() => setSortKey(k)}>{label}</th>
              ))}
              <th>Crease</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((t) => (
              <tr key={t.id} className={t.is_user ? "is-me" : ""}>
                <td><TeamChip t={t} small /></td>
                {UNIT_COLS.map(([k]) => (
                  <td key={k} className={rankTone(t.ranks?.[k], u.n_teams)}>
                    <b>{k === "g1" ? t.g1 : t[k]}</b>
                    <small>#{t.ranks?.[k]}</small>
                  </td>
                ))}
                <td><small>{t.crease}</small></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="tcmp-sp-col">
        {u.you ? (
          <div className="tcmp-lo-card is-me">
            <h4>Your lineup read</h4>
            {(u.your_read || []).length ? <ul>{u.your_read.map((line) => <li key={line}>{line}</li>)}</ul> : <p>Middle of the pack everywhere: no glaring hole, no standout unit.</p>}
            <p className="tcmp-sp-note">Starter: {u.you.g1_name || "—"} ({u.you.g1}) · {u.you.crease}. Dressed lineup averages {u.you.avg_age} years.</p>
          </div>
        ) : null}
        <div className="tcmp-lo-card">
          <h4>Thinnest creases</h4>
          <ol>{(u.thin_creases || []).map((t, i) => <li key={t.id}><i>{i + 1}</i><TeamChip t={t} small /><small>{t.g1_name} · {t.g1}</small></li>)}</ol>
        </div>
        <div className="tcmp-lo-card">
          <h4>Oldest / youngest lineups</h4>
          <ul>
            {(u.oldest || []).map((t) => <li key={`o-${t.id}`}><TeamChip t={t} small /><small>{t.avg_age} avg · veteran</small></li>)}
            {(u.youngest || []).map((t) => <li key={`y-${t.id}`}><TeamChip t={t} small /><small>{t.avg_age} avg · young</small></li>)}
          </ul>
        </div>
      </div>
    </div>
  );
}

function SpMovers({ pre }) {
  const m = pre.movers || {};
  const ms = pre.milestones || [];
  const delta = (p) => {
    const d = Number(p.delta) || 0;
    return d > 0 ? `▲${d} (${p.before}→${p.ovr})` : `▼${Math.abs(d)} (${p.before}→${p.ovr})`;
  };
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Biggest summer jumps</div>
        {(m.risers || []).length ? <ul className="tcmp-sp-list">{m.risers.map((p) => <PlayerLine key={p.player_id} p={p} right={delta(p)} />)}</ul> : <div className="tcmp-quiet">No big jumps on file.</div>}
        <div className="tcmp-sec-hd">Slipped this summer</div>
        {(m.fallers || []).length ? <ul className="tcmp-sp-list">{m.fallers.map((p) => <PlayerLine key={p.player_id} p={p} right={delta(p)} />)}</ul> : <div className="tcmp-quiet">Nobody notable lost ground.</div>}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Your roster's summer</div>
        {(m.yours || []).length ? <ul className="tcmp-sp-list">{m.yours.map((p) => <PlayerLine key={p.player_id} p={p} right={delta(p)} />)}</ul> : <div className="tcmp-quiet">Your roster held steady.</div>}
        {(m.team_net_best || []).length ? (
          <div className="tcmp-lo-card">
            <h4>Whose roster grew the most</h4>
            <ol>{m.team_net_best.map((t, i) => <li key={t.id}><i>{i + 1}</i><TeamChip t={t} small /><b>{t.net > 0 ? `+${t.net}` : t.net}</b></li>)}</ol>
            <h4>…and shrank</h4>
            <ol>{(m.team_net_worst || []).map((t, i) => <li key={t.id}><i>{i + 1}</i><TeamChip t={t} small /><b>{t.net}</b></li>)}</ol>
          </div>
        ) : null}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Milestone watch</div>
        {ms.length ? (
          <ul className="tcmp-sp-list">{ms.map((p) => <PlayerLine key={`${p.player_id}-${p.milestone}`} p={p} right={`${p.milestone} · ${p.need} to go`} />)}</ul>
        ) : <div className="tcmp-quiet">No career milestones within reach this season.</div>}
        <p className="tcmp-lo-note">Career NHL totals in this save, at last season's pace.</p>
      </div>
    </div>
  );
}

function SpSchedule({ pre }) {
  const sc = pre.schedule || {};
  if (!sc.games) return <div className="tcmp-quiet">The schedule is not out yet.</div>;
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Your first ten</div>
        <ul className="tcmp-sp-cal">
          {(sc.first_ten || []).map((g, i) => (
            <li key={`${g.date}-${i}`}>
              <b>{fmtDate(g.date)}</b>
              <span><strong>{g.home ? "vs" : "@"} {g.opp?.name}</strong><small>{g.home ? "Home" : "Road"}{g.opp?.division ? ` · ${g.opp.division}` : ""}</small></span>
            </li>
          ))}
        </ul>
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">The grind</div>
        <div className="tcmp-sp-stats">
          <div><b>{sc.games}</b><small>games</small></div>
          <div><b>{sc.home}/{sc.away}</b><small>home / road</small></div>
          <div><b>{sc.back_to_backs}</b><small>back-to-backs</small></div>
          <div><b>{sc.longest_road_trip}</b><small>longest road trip{sc.road_trip_starts ? ` · from ${fmtDate(sc.road_trip_starts)}` : ""}</small></div>
          <div><b>{sc.october_games}</b><small>October games{sc.october_difficulty ? ` · ${sc.october_difficulty.toLowerCase()} slate` : ""}</small></div>
        </div>
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Opening night · {fmtDate(sc.opening_night?.date)}</div>
        {(sc.opening_night?.games || []).length ? (
          <ul className="tcmp-sp-list">
            {sc.opening_night.games.map((g, i) => (
              <li key={i} className="tcmp-sp-pl is-text tcmp-sp-matchup"><TeamChip t={g.away} small /><em>@</em><TeamChip t={g.home} small /></li>
            ))}
          </ul>
        ) : <div className="tcmp-quiet">No opening-night games on file.</div>}
      </div>
    </div>
  );
}

function SpOffice({ pre }) {
  const o = pre.office || {};
  const cap = o.cap || {};
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Cap room around the league</div>
        {cap.you ? <p className="tcmp-sp-note">You have {money(cap.you.cap_space)} in room · #{cap.you.rank} in the league.</p> : null}
        <div className="tcmp-lo-card">
          <h4>Most room</h4>
          <ol>{(cap.most_room || []).map((t, i) => <li key={t.id}><i>{i + 1}</i><TeamChip t={t} small /><b>{money(t.cap_space)}</b></li>)}</ol>
          <h4>Tightest</h4>
          <ol>{(cap.tightest || []).map((t, i) => <li key={t.id}><i>{i + 1}</i><TeamChip t={t} small /><b className={t.cap_space < 0 ? "is-neg" : ""}>{money(t.cap_space)}</b></li>)}</ol>
        </div>
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Behind the bench</div>
        {(o.coaches || []).length ? (o.coaches || []).map((c) => (
          <div key={c.id} className={`tcmp-lo-card${c.is_user ? " is-me" : ""}${c.hot_seat ? " is-hot" : ""}`}>
            <h4><TeamChip t={c} small /> {c.name}</h4>
            <p>{c.hot_seat ? "On the hot seat." : "Secure for now."} Job security {c.security}{c.years_left != null ? ` · ${c.years_left} yrs left` : ""}{c.style ? ` · ${c.style} pace` : ""}.</p>
          </div>
        )) : <div className="tcmp-quiet">No coach is under pressure going in.</div>}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Board of Governors</div>
        {(o.rules || []).length ? (o.rules || []).map((r, i) => (
          <div key={i} className={`tcmp-lo-card tcmp-sp-rule is-${r.status}`}>
            <h4>{r.title} <span>{r.status === "passed" ? "Passed" : r.status === "failed" ? "Failed" : r.status} {r.votes}</span></h4>
            {r.summary ? <p>{r.summary}</p> : null}
            {(r.effects || []).length ? <small>{r.effects.join(" · ")}</small> : null}
            {r.your_vote ? <small className="tcmp-sp-vote">You voted {r.your_vote}</small> : null}
          </div>
        )) : <div className="tcmp-quiet">No rule changes on the books this summer.</div>}
      </div>
    </div>
  );
}

function SpIntl({ pre }) {
  const it = pre.international || {};
  return (
    <div className="tcmp-sp-three">
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">On the international calendar</div>
        <ul className="tcmp-sp-cal">
          {(it.upcoming || []).map((u) => (
            <li key={u.name} className={u.nhl_pause ? "is-pause" : ""}>
              <b>{fmtDate(u.start)}</b>
              <span><strong>{u.name}</strong><small>{u.host ? `${u.host} · ` : ""}{u.nhl_pause ? "NHL pauses" : "NHL keeps playing"}</small></span>
            </li>
          ))}
        </ul>
        {it.russia_reinstated != null ? (
          <p className="tcmp-sp-note">{it.russia_reinstated ? "Russia is back in best-on-best play this season." : "Russia remains out of best-on-best play."}</p>
        ) : null}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Last season's champions</div>
        {(it.results || []).length ? (
          <ul className="tcmp-sp-list">{it.results.map((r) => <li key={r.name} className="tcmp-sp-pl is-text"><span className="tcmp-sp-pl-name"><strong>{r.name}</strong><small>{r.mvp ? `MVP ${r.mvp}` : ""}</small></span><em>{r.gold}</em></li>)}</ul>
        ) : <div className="tcmp-quiet">No international results on file from last season.</div>}
      </div>
      <div className="tcmp-sp-col">
        <div className="tcmp-sec-hd">Political tension</div>
        {(it.tension || []).length ? it.tension.map((t, i) => (
          <div key={i} className="tcmp-lo-card tcmp-sp-tension">
            <h4>{(t.pair || []).join(" vs ")} · {t.event}</h4>
            {(t.demands || []).length ? <ul>{t.demands.map((d) => <li key={d.name}><strong>{d.name}</strong> ({d.team}) wants out to {d.wants}</li>)}</ul> : null}
            {(t.frost || []).length ? <p>Frosty rooms: {t.frost.join(", ")}</p> : null}
          </div>
        )) : <div className="tcmp-quiet">No international grudges carried into this season.</div>}
      </div>
    </div>
  );
}

function SeasonPreview({ preview, seasonLabel }) {
  const pre = preview || {};
  const [tab, setTab] = useState("stories");
  const me = (pre.projections || []).find((t) => t.is_user);
  return (
    <main className="tcmp-main tcmp-sp">
      <aside className="tcmp-sp-rail">
        <div className="tcmp-sec-hd">Season preview · {seasonLabel}</div>
        {me ? (
          <div className={`tcmp-sp-me is-${DIR_TONE[me.direction?.key] || "sky"}`}>
            <TeamChip t={me} />
            <div className="tcmp-sp-me-pts"><b>{me.proj_pts}</b><small>projected points</small></div>
            <p>
              {me.conf_rank ? `#${me.conf_rank} in the ${me.conference || "conference"}` : ""} · {me.in_playoffs ? "in the playoffs on paper" : "outside the playoff line on paper"}.
            </p>
            <span className="tcmp-sp-dir">{me.direction?.label}: {me.direction?.line}</span>
          </div>
        ) : null}
        <nav className="tcmp-sp-tabs" role="tablist">
          {SP_TABS.map(([k, label]) => (
            <button key={k} type="button" role="tab" aria-selected={tab === k} className={tab === k ? "is-on" : ""} onClick={() => setTab(k)}>{label}</button>
          ))}
        </nav>
      </aside>
      <section className="tcmp-sp-body">
        {tab === "stories" ? <SpStories pre={pre} /> : null}
        {tab === "standings" ? <SpStandings pre={pre} /> : null}
        {tab === "moves" ? <SpMoves pre={pre} /> : null}
        {tab === "drama" ? <SpDrama pre={pre} /> : null}
        {tab === "players" ? <SpPlayers pre={pre} /> : null}
        {tab === "units" ? <SpUnits pre={pre} /> : null}
        {tab === "movers" ? <SpMovers pre={pre} /> : null}
        {tab === "schedule" ? <SpSchedule pre={pre} /> : null}
        {tab === "office" ? <SpOffice pre={pre} /> : null}
        {tab === "intl" ? <SpIntl pre={pre} /> : null}
      </section>
    </main>
  );
}

export default function TrainingCamp({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const ns = eventData?.next_season || franchiseState?.next_season || {};
  const camp = useMemo(() => {
    const c = ns?.training_camp;
    if (c && typeof c === "object" && Object.keys(c).length) return c;
    return campFromRoster(franchiseState, ns) || {};
  }, [ns, franchiseState]);

  const reduced =
    typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const [act, setAct] = useState(reduced ? "board" : "intro");
  const [listMode, setListMode] = useState("new");
  const [view, setView] = useState("camp");
  const [whistle, setWhistle] = useState(false);
  const endIntro = useCallback(() => setAct("board"), []);

  const teamName = camp.team_name || franchiseState?.user_team?.team_name || franchiseState?.team_name || "Your club";
  const abbr = camp.team_abbr || franchiseState?.user_team?.abbreviation || "";
  const logo = resolveFranchiseTeamLogo({ team_abbrev: abbr || undefined, name: teamName, team_name: teamName, full_name: teamName }, teamName);
  const oppLogo = camp.first_opponent
    ? resolveFranchiseTeamLogo({ name: camp.first_opponent, team_name: camp.first_opponent, full_name: camp.first_opponent }, camp.first_opponent)
    : "";
  const seasonLabel = camp.season_label || ns.season_label || (ns.season_year ? `${ns.season_year}–${Number(ns.season_year) + 1}` : "New season");
  const last = camp.last_season || {};
  const exp = camp.expectation;
  const depth = camp.depth || { groups: [], battles: [] };
  const battles = (depth.battles || []).slice(0, 3);
  const groups = depth.groups || [];
  const beats = Array.isArray(camp.beats) ? camp.beats : [];
  const untilOpening = daysBetween(camp.camp_opens || ns.preseason_start, camp.opening_night || ns.opening_night);
  const newFaces = camp.new_faces || [];
  const risers = camp.summer_risers || [];
  const lists = [
    { key: "new", label: `New faces${camp.new_faces_total ? ` (${camp.new_faces_total})` : ""}`, rows: newFaces },
    { key: "rookies", label: `Rookie watch${camp.rookies_total ? ` (${camp.rookies_total})` : ""}`, rows: camp.rookies || [] },
    risers.length ? { key: "risers", label: "Summer risers", rows: risers } : { key: "vets", label: "Veterans", rows: camp.veterans || [] },
  ];
  const activeList = lists.find((l) => l.key === listMode) || lists[0];
  const overLimit = num(camp.nhl_count) != null && camp.nhl_count > (camp.roster_limit || 23);
  const record = last.w != null ? `${last.w}-${last.l}-${last.otl}` : null;
  const goalDiff = last.gf != null && last.ga != null ? last.gf - last.ga : null;

  const blow = () => {
    if (whistle) return;
    setWhistle(true);
    setTimeout(() => onContinue && onContinue(), reduced ? 50 : 1300);
  };

  return (
    <div className={`tcmp-root is-${act}${whistle ? " is-whistle" : ""}`}>
      {act === "intro" ? (
        <Intro fromLabel={last.season_label} toLabel={seasonLabel} teamName={teamName} logo={logo} onDone={endIntro} />
      ) : null}

      <header className="tcmp-top">
        {onBack ? (
          <button type="button" className="tcmp-back" onClick={onBack}>‹ Hub</button>
        ) : null}
        <div className="tcmp-top-id">
          {logo ? <img className="tcmp-top-logo" src={logo} alt="" draggable={false} /> : null}
          <div>
            <div className="tcmp-sup">Training camp · Report day · {seasonLabel}</div>
            <div className="tcmp-head">{nickname(teamName)} camp opens</div>
          </div>
        </div>
        {camp.outlook && Object.keys(camp.outlook).length ? (
          <div className="tcmp-views" role="tablist">
            <button type="button" role="tab" aria-selected={view === "camp"} className={view === "camp" ? "is-on" : ""} onClick={() => setView("camp")}>Our camp</button>
            <button type="button" role="tab" aria-selected={view === "league"} className={view === "league" ? "is-on" : ""} onClick={() => setView("league")}>Around the league</button>
            {camp.preview && Object.keys(camp.preview).length ? (
              <button type="button" role="tab" aria-selected={view === "preview"} className={view === "preview" ? "is-on" : ""} onClick={() => setView("preview")}>Season preview</button>
            ) : null}
          </div>
        ) : null}
        <div className="tcmp-facts">
          <div className="tcmp-fact">
            <span>Camp opens</span>
            <strong>{fmtDate(camp.camp_opens || ns.preseason_start) || "Soon"}</strong>
          </div>
          <div className="tcmp-fact">
            <span>In camp</span>
            <strong>{camp.in_camp ?? "—"}</strong>
          </div>
          <div className={`tcmp-fact${overLimit ? " is-warn" : ""}`}>
            <span>NHL roster</span>
            <strong>
              {camp.nhl_count ?? "—"}/{camp.roster_limit || 23}
            </strong>
          </div>
          {camp.cap?.space != null ? (
            <div className={`tcmp-fact${camp.cap.space < 0 ? " is-warn" : ""}`}>
              <span>Cap space</span>
              <strong>{money(camp.cap.space)}</strong>
            </div>
          ) : null}
          {untilOpening != null ? (
            <div className="tcmp-fact is-count">
              <span>To opening night</span>
              <strong>{untilOpening} days</strong>
            </div>
          ) : null}
        </div>
      </header>

      {view === "preview" ? <SeasonPreview preview={camp.preview} seasonLabel={seasonLabel} /> : view === "league" ? <LeagueOutlook outlook={camp.outlook} seasonLabel={seasonLabel} /> : (
      <main className="tcmp-main">
        <section className="tcmp-room" aria-label="Locker room">
          <div className="tcmp-sec-hd">Locker room</div>
          {exp ? (
            <div className={`tcmp-sign is-${exp.tone || "neutral"}`}>
              <span className="tcmp-sign-sup">This year's mandate</span>
              <strong>{exp.title}</strong>
              <p>{exp.line}</p>
            </div>
          ) : (
            <div className="tcmp-sign is-neutral">
              <span className="tcmp-sign-sup">This year's mandate</span>
              <strong>Clean sheet</strong>
              <p>Last season's standings load with the camp report.</p>
            </div>
          )}
          {record ? (
            <div className="tcmp-score" aria-label="Last season">
              <div className="tcmp-score-hd">Last season{last.season_label ? ` · ${last.season_label}` : ""}</div>
              <div className="tcmp-score-grid">
                <div><b>{record}</b><span>W-L-OT</span></div>
                <div><b>{last.pts}</b><span>Points</span></div>
                <div><b>{last.league_rank ? `#${last.league_rank}` : "—"}</b><span>League</span></div>
                <div><b>{goalDiff != null ? `${goalDiff > 0 ? "+" : ""}${goalDiff}` : "—"}</b><span>Goal diff</span></div>
              </div>
              {last.champion ? <div className="tcmp-banner">Banner night on opening night</div> : null}
            </div>
          ) : null}
          <div className="tcmp-room-stats">
            {camp.avg_ovr != null ? (
              <div><span>Team OVR</span><b>{camp.avg_ovr}</b></div>
            ) : null}
            {camp.avg_age != null ? (
              <div><span>Avg age</span><b>{camp.avg_age}</b></div>
            ) : null}
            {camp.cap?.payroll != null ? (
              <div><span>Payroll</span><b>{money(camp.cap.payroll)}</b></div>
            ) : null}
          </div>
          {camp.captain ? (
            <div className="tcmp-capt">
              <Face row={camp.captain} size={72} />
              <div>
                <span className="tcmp-capt-c">C</span>
                <strong>{camp.captain.name}</strong>
                <span>Leads the room into camp</span>
              </div>
            </div>
          ) : (camp.veterans || [])[0] ? (
            <div className="tcmp-capt">
              <Face row={camp.veterans[0]} size={72} />
              <div>
                <span className="tcmp-capt-c is-vet">Vet</span>
                <strong>{camp.veterans[0].name}</strong>
                <span>Elder statesman · age {camp.veterans[0].age}</span>
              </div>
            </div>
          ) : null}
        </section>

        <section className="tcmp-board" aria-label="Job battles">
          <div className="tcmp-board-frame">
            <div className="tcmp-board-hd">
              <span className="tcmp-marker is-big">Job battles</span>
              <span className="tcmp-board-note">Closest races near the cut line · OVR</span>
            </div>
            <div className={`tcmp-battles n-${battles.length}`}>
              {battles.map((b) => (
                <Battle key={`${b.group}-${b.title}`} battle={b} />
              ))}
              {!battles.length ? (
                <div className="tcmp-quiet is-board">Every job is spoken for. The lineup is set before the first drill.</div>
              ) : null}
            </div>
            <DepthTally groups={groups} />
            <div className="tcmp-tray" aria-hidden="true">
              <i className="is-red" /><i className="is-blue" /><i className="is-black" /><span className="tcmp-eraser" />
            </div>
          </div>
        </section>

        <section className="tcmp-faces" aria-label="Camp roster">
          <div className="tcmp-tabs" role="tablist">
            {lists.map((l) => (
              <button
                key={l.key}
                type="button"
                role="tab"
                aria-selected={activeList.key === l.key}
                className={activeList.key === l.key ? "is-on" : ""}
                onClick={() => setListMode(l.key)}
              >
                {l.label}
              </button>
            ))}
          </div>
          <FaceList rows={activeList.rows} mode={activeList.key} />
          {camp.fallback ? <p className="tcmp-foot-note">Restart the server for the full camp report.</p> : null}
        </section>
      </main>
      )}

      <footer className="tcmp-bottom">
        <div className="tcmp-road-wrap">
          <div className="tcmp-sec-hd">Road to the playoffs</div>
          <Road beats={beats} opponent={camp.first_opponent} opponentLogo={oppLogo} scheduleGames={camp.schedule_games} />
        </div>
        <button type="button" className="tcmp-go" onClick={blow} disabled={whistle}>
          <span className="tcmp-whistle" aria-hidden="true">
            <i className="tcmp-whistle-body" />
            <i className="tcmp-whistle-cord" />
          </span>
          <span className="tcmp-go-words">
            <strong>Blow the whistle</strong>
            <span>Start camp · enter preseason</span>
          </span>
        </button>
      </footer>

      {whistle ? (
        <div className="tcmp-tweet" aria-hidden="true">
          <span className="tcmp-tweet-word">TWEEET!</span>
          <i className="tcmp-drop is-1" />
          <i className="tcmp-drop is-2" />
          <i className="tcmp-drop is-3" />
          <i className="tcmp-drop is-4" />
          <i className="tcmp-drop is-5" />
        </div>
      ) : null}
    </div>
  );
}
