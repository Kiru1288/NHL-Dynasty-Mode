import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../../PlayerHeadshot";
import "./Social.css";
import { getSocialFeed, reactToSocialPost } from "../../../services/franchiseService";

const arr = (v) => (Array.isArray(v) ? v : []);
const s = (v) => (v == null ? "" : String(v));

export function formatFollowers(n) {
  const v = Number(n) || 0;
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(v >= 10_000_000 ? 0 : 1)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(v >= 100_000 ? 0 : 1)}K`;
  return String(v);
}

function initials(name) {
  return s(name)
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0])
    .join("")
    .toUpperCase() || "?";
}

const INCIDENT_LABEL = {
  rant: "Late-night rant",
  rant_coach: "Shot at the coach",
  rant_teammates: "Called out teammates",
  rant_fans: "Went after the fans",
  unfollow: "Unfollowed the team",
  like: "Liked a post about the coach",
  guarantee_fail: "Guarantee blew up",
  guarantee_win: "Guarantee delivered",
  burner_unmasked: "Burner unmasked",
  cryptic: "Cryptic post",
};

export function Avatar({ avatar, playerId, name, color, size = "sm" }) {
  if (avatar && (avatar.headshot_id || avatar.avatar_seed || avatar.nhl_headshot_url || avatar.nhl_player_id || avatar.nhl_id)) {
    return (
      <span className="psx-avatar">
        <PlayerHeadshot player={{ ...avatar, id: playerId || avatar.player_id, name }} size={size} showFlag={false} />
      </span>
    );
  }
  return (
    <span className="sl-post__avatar" aria-hidden style={color ? { background: color } : undefined}>
      {initials(name)}
    </span>
  );
}

function QuoteCard({ quote }) {
  if (!quote) return null;
  return (
    <div className={`psx-quote${quote.deleted ? " is-deleted" : ""}`}>
      {quote.liked_by ? (
        <div className="psx-quote__liked">
          <Avatar avatar={quote.liked_by_avatar} name={quote.liked_by} size="xs" />
          <span>♥ Liked by <b>{quote.liked_by}</b></span>
        </div>
      ) : null}
      <div className="psx-quote__head">
        {quote.author_avatar ? <Avatar avatar={quote.author_avatar} name={quote.name} size="xs" /> : null}
        <strong>{quote.name}</strong>
        <span>{quote.handle}</span>
        {quote.time ? <em>· {quote.time}</em> : null}
        {quote.deleted ? <span className="psx-chip psx-chip--del">deleted</span> : null}
      </div>
      <p>{quote.text}</p>
    </div>
  );
}

function EvidenceCard({ card }) {
  if (!card || card.type !== "bio_diff") return null;
  return (
    <div className="psx-bio">
      <Avatar avatar={card.author_avatar} name={card.handle} size="xs" />
      <div>
        <small>{card.handle} · bio</small>
        <p><s>{card.before}</s></p>
        <p className="psx-bio__after">{card.after}</p>
      </div>
    </div>
  );
}

function Replies({ replies }) {
  const [open, setOpen] = useState(false);
  const rows = arr(replies);
  if (!rows.length) return null;
  const shown = open ? rows : rows.slice(0, 2);
  return (
    <div className="psx-replies" onClick={(e) => e.stopPropagation()} role="presentation">
      {shown.map((r, i) => (
        <div key={`${r.handle}-${i}`} className={`psx-reply${r.player_id ? " is-player" : ""}`}>
          <Avatar avatar={r.author_avatar} playerId={r.player_id} name={r.author_name || r.handle} size="xs" />
          <div>
            <div className="psx-reply__head">
              <strong>{r.author_name || r.handle}</strong>
              {r.verified ? <span className="sl-post__verified">✓</span> : null}
              <span>{r.handle}</span>
            </div>
            <p>{r.text}</p>
            <small>♥ {Number(r.likes || 0).toLocaleString()}</small>
          </div>
        </div>
      ))}
      {rows.length > 2 ? (
        <button type="button" className="bbd-more" onClick={() => setOpen((v) => !v)}>
          {open ? "Hide replies" : `Show ${rows.length - 2} more ${rows.length - 2 === 1 ? "reply" : "replies"}`}
        </button>
      ) : null}
    </div>
  );
}

function Attachments({ attach }) {
  if (!attach) return null;
  if (attach.type === "score") {
    return (
      <div className="sl-attach sl-attach--score">
        <span>{attach.status}</span>
        <b>{attach.away?.abbr} {attach.away?.score}</b>
        <b>{attach.home?.abbr} {attach.home?.score}</b>
        <small>SOG {attach.away?.shots ?? "—"}-{attach.home?.shots ?? "—"} · xG {Number(attach.away?.xg || 0).toFixed(1)}-{Number(attach.home?.xg || 0).toFixed(1)}</small>
        {arr(attach.stars).length ? <small>{arr(attach.stars).map((st, si) => `${si + 1}★ ${st.name} (${st.line})`).join(" · ")}</small> : null}
      </div>
    );
  }
  if (attach.type === "statline" || attach.type === "contract") {
    return (
      <div className="sl-attach sl-attach--player">
        <PlayerHeadshot player={{ ...attach, id: attach.player_id, position: attach.pos }} size="sm" />
        <div>
          <b>{attach.name}</b>
          <small>{[attach.pos, attach.abbr, attach.age ? `${attach.age}y` : ""].filter(Boolean).join(" · ")}</small>
          <small>
            {attach.type === "contract"
              ? `${attach.years}y × $${Number(attach.aav || 0).toFixed(2)}M`
              : `${attach.label ? `${attach.label}: ` : ""}${attach.line}`}
          </small>
        </div>
      </div>
    );
  }
  if (attach.type === "standings") {
    return (
      <div className="sl-attach sl-attach--standings">
        {arr(attach.rows).map((r) => (
          <small key={r.team_id} className={r.focus ? "is-focus" : ""}>
            {r.rank}. {r.abbr} {r.pts} pts ({r.gp} GP) · {Math.round(Number(r.odds || 0) * 100)}%
          </small>
        ))}
      </div>
    );
  }
  return null;
}

const ROLE = { fan: "Fan", burner: "Anonymous", meme: "Joke account", agent: "Agent", beat: "Reporter", insider: "Reporter", media: "Reporter", stats: "Stats desk", official: "League" };

/** One item from the feed. Reporters, clubs and stats desks read as a news story with a headline;
 *  fans and players read as a short quote. Clickable only when there's something to open. */
export function SocialPostCard({ post, lead = false, onOpen, onAuthor }) {
  const [reveal, setReveal] = useState(false);
  const clickable = Boolean(post.storyId || (post.authorPlayerId && onAuthor));
  const handleClick = () => {
    if (post.storyId) onOpen?.(post);
    else if (post.authorPlayerId) onAuthor?.(post.authorPlayerId);
  };
  const isPlayer = post.authorType === "player";
  const voice = isPlayer || ["fan", "burner", "meme", "agent"].includes(post.authorType) || post.kind === "player_burner";
  const hidden = post.deleted && !reveal;
  const headline = post.headline || post.related || post.text;
  const deck = post.headline ? post.deck : post.text !== headline ? post.text : "";
  const when = [post.age, post.time].filter(Boolean).join(", ");
  const extras = (
    <>
      <QuoteCard quote={post.quote} />
      <EvidenceCard card={post.evidenceCard} />
      <Attachments attach={post.attach} />
    </>
  );
  const foot = (
    <>
      {post.beef ? <p className="sn-note">Feuding with {post.beef.with_name}</p> : null}
      {post.ratioed ? <p className="sn-note">More people argued with this than liked it</p> : null}
      {post.reactions && post.id && !post.fallback ? <ReactionRow post={post} /> : null}
      <Replies replies={post.threadReplies} />
    </>
  );
  const link = clickable ? { role: "button", tabIndex: 0, onClick: handleClick, onKeyDown: (e) => { if (e.key === "Enter" && e.target === e.currentTarget) handleClick(); } } : {};
  if (!voice) {
    return (
      <article className={`dk sn-story ${lead ? "is-lead" : ""} ${clickable ? "is-link" : ""}`} {...link}>
        <span className="sn-tag">{post.section || "News"}</span>
        <h4>{headline}</h4>
        {deck ? <p>{deck}</p> : null}
        {extras}
        <p className="sn-by">{[post.name, post.outlet && post.outlet !== post.name ? post.outlet : "", when].filter(Boolean).join(" · ")}</p>
        {foot}
      </article>
    );
  }
  return (
    <article className={`dk sn-voice ${isPlayer ? "is-player" : ""} ${clickable ? "is-link" : ""}`} {...link}>
      <div className="sn-voice__who">
        <Avatar avatar={post.authorAvatar} playerId={post.authorPlayerId} name={post.name} color={post.color} size="xs" />
        <div>
          <b>{post.name}</b>
          <small>{[post.personaLabel || (isPlayer ? "Player" : ROLE[post.authorType]) || "Fan", isPlayer && post.followers ? `${formatFollowers(post.followers)} followers` : "", when].filter(Boolean).join(" · ")}</small>
        </div>
      </div>
      {hidden ? (
        <p className="sn-gone">This post was deleted. <button type="button" onClick={(e) => { e.stopPropagation(); setReveal(true); }}>See the screenshot</button></p>
      ) : <p className={post.deleted ? "is-gone" : ""}>{post.text}</p>}
      {post.kind === "player_burner" && post.burnerSuspicion ? <p className="sn-note">Fans are {post.burnerSuspicion}% sure who runs this account</p> : null}
      {extras}
      {foot}
    </article>
  );
}

const REACTIONS = [
  ["fire", "🔥", "Fire"],
  ["clap", "👏", "Respect"],
  ["laugh", "😂", "Funny"],
  ["angry", "😡", "Angry"],
];

/** Tap a reaction; tap it again to take it back. Saved on the post, so the Social tab
 *  and every event media bar show the same thing. */
export function ReactionRow({ post }) {
  const [counts, setCounts] = useState(post.reactions || {});
  const [mine, setMine] = useState(post.myReaction || "");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setCounts(post.reactions || {});
    setMine(post.myReaction || "");
  }, [post.id, post.reactions, post.myReaction]);
  const tap = async (e, key) => {
    e.stopPropagation();
    if (busy) return;
    const prevCounts = counts;
    const prevMine = mine;
    // Optimistic: the tap shows at once and rolls back if the server says no.
    const next = { ...counts };
    if (mine) next[mine] = Math.max(0, Number(next[mine] || 0) - 1);
    if (mine !== key) next[key] = Number(next[key] || 0) + 1;
    setCounts(next);
    setMine(mine === key ? "" : key);
    setBusy(true);
    try {
      const res = await reactToSocialPost(null, post.id, key);
      if (res?.reactions) setCounts(res.reactions);
      setMine(res?.my_reaction || "");
      post.reactions = res?.reactions || next;
      post.myReaction = res?.my_reaction || "";
    } catch {
      setCounts(prevCounts);
      setMine(prevMine);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="psx-react" onClick={(e) => e.stopPropagation()} role="group" aria-label="Reactions">
      {REACTIONS.map(([key, emo, label]) => (
        <button
          key={key}
          type="button"
          className={`psx-react__btn${mine === key ? " is-mine" : ""}`}
          title={mine === key ? `Remove your ${label.toLowerCase()} reaction` : label}
          onClick={(e) => tap(e, key)}
          disabled={busy}
        >
          <span aria-hidden="true">{emo}</span>
          <b>{formatFollowers(counts[key] || 0)}</b>
        </button>
      ))}
    </div>
  );
}

/** Feed rows from /social-feed into the card's shape. */
export function mapFeedPost(p) {
  return {
    id: s(p.id),
    kind: s(p.kind),
    authorType: s(p.author_type),
    authorPlayerId: s(p.author_player_id),
    authorAvatar: p.author_avatar || null,
    personaLabel: s(p.persona_label),
    followers: Number(p.followers) || 0,
    threadReplies: arr(p.thread_replies),
    quote: p.quote || null,
    evidenceCard: p.evidence_card || null,
    badge: s(p.badge || p.author_type),
    color: p.author_color || null,
    time: s(p.time),
    attach: p.attach || null,
    handle: s(p.handle || "@anon"),
    name: s(p.author_name || p.name || "Hockey Fan"),
    verified: Boolean(p.verified),
    age: s(p.calendar_iso).slice(5),
    text: s(p.text),
    headline: s(p.headline),
    deck: s(p.deck),
    section: s(p.section),
    outlet: s(p.outlet),
    likes: p.likes,
    reposts: p.reposts,
    replies: p.replies,
    reactions: p.reactions || null,
    myReaction: s(p.my_reaction),
    event: s(p.event),
    angle: s(p.angle),
    teamIds: arr(p.team_ids).map((t) => s(t)),
  };
}

const EVENT_BAR_LABEL = {
  draft: "Draft media",
  fa: "Free agency media",
  deadline: "Deadline media",
  wjc: "World Juniors media",
};
const EVENT_BAR_FILTERS = [
  ["all", "All"],
  ["news", "Headlines"],
  ["insiders", "Insiders"],
  ["fans", "Fans"],
  ["mine", "My team"],
];

/** Live media bar for a big event (draft, free agency, deadline, World Juniors).
 *  Same posts as the Social tab (tab=draft/fa/deadline/wjc), with reactions.
 *  ``rev`` changes when the event moves on (a pick made, a day passed) to refetch. */
export function EventMediaBar({ event = "draft", rev = 0, userTeamId = "", title, defaultOpen = true, maxPosts = 30, className = "" }) {
  const [open, setOpen] = useState(defaultOpen);
  const [rows, setRows] = useState([]);
  const [filter, setFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [fresh, setFresh] = useState(0);
  const seen = useRef(new Set());
  const load = useCallback(async () => {
    setLoading(true);
    try {
      const feed = await getSocialFeed(null, { tab: event });
      const mapped = arr(feed?.puckr).map(mapFeedPost);
      const newOnes = mapped.filter((p) => !seen.current.has(p.id));
      mapped.forEach((p) => seen.current.add(p.id));
      setFresh(seen.current.size > mapped.length ? newOnes.length : 0);
      setRows(mapped);
      setError("");
    } catch {
      setError("Couldn't load the feed.");
    } finally {
      setLoading(false);
    }
  }, [event]);
  useEffect(() => {
    if (open) load();
  }, [open, load, rev]);
  const shown = useMemo(() => {
    const uid = s(userTeamId);
    return rows.filter((p) => {
      if (filter === "news") return ["media", "official"].includes(p.authorType);
      if (filter === "insiders") return ["insider", "beat", "stats"].includes(p.authorType);
      if (filter === "fans") return ["fan", "burner", "meme"].includes(p.authorType);
      if (filter === "mine") return uid && p.teamIds.includes(uid);
      return true;
    }).slice(0, maxPosts);
  }, [rows, filter, userTeamId, maxPosts]);
  return (
    <section className={`evmb${open ? " is-open" : ""} ${className}`}>
      <button type="button" className="evmb__head" onClick={() => setOpen((v) => !v)}>
        {event !== "wjc" && <span className="evmb__live">LIVE</span>}
        <strong>{title || EVENT_BAR_LABEL[event] || "Media"}</strong>
        {fresh > 0 && !open ? <em>{fresh} new</em> : null}
        <i>{open ? "Hide" : "Show"}</i>
      </button>
      {open ? (
        <div className="evmb__body">
          <div className="evmb__filters">
            {EVENT_BAR_FILTERS.map(([id, label]) => (
              <button key={id} type="button" className={filter === id ? "is-on" : ""} onClick={() => setFilter(id)}>{label}</button>
            ))}
            <button type="button" className="evmb__refresh" onClick={load} disabled={loading}>{loading ? "…" : "↻"}</button>
          </div>
          {error ? <p className="evmb__note">{error}</p> : null}
          {!error && !shown.length ? <p className="evmb__note">{loading ? "Loading the feed…" : "Nothing posted yet. Reactions show up here as it happens."}</p> : null}
          <div className="evmb__list">
            {shown.map((post) => <SocialPostCard key={post.id} post={post} />)}
          </div>
        </div>
      ) : null}
    </section>
  );
}

/** Your players' accounts, with anything you should act on first, and the recent incidents. */
export function PlayerSocialRail({ summary, onMeet, onAuthor, activeAuthor }) {
  const [all, setAll] = useState(false);
  const live = (a) => (a.incident && !a.incident.handled && a.incident.kind !== "guarantee_win" ? a.incident : null);
  const accounts = [...arr(summary?.accounts)].sort((a, b) => Number(Boolean(live(b))) - Number(Boolean(live(a))));
  const incidents = arr(summary?.incidents);
  const flagged = accounts.filter(live).length;
  return (
    <>
      <section className="sn-box">
        <h3>Your players online</h3>
        {flagged ? <p className="sn-alert">{flagged} player{flagged === 1 ? "" : "s"} caused trouble. Talk to {flagged === 1 ? "him" : "them"}.</p> : null}
        {(all ? accounts : accounts.slice(0, 6)).map((a) => {
          const inc = live(a);
          return (
            <div key={a.player_id} className={`sn-acct ${inc ? "is-hot" : ""} ${activeAuthor === a.player_id ? "is-on" : ""}`}>
              <button type="button" className="sn-acct__who" onClick={() => onAuthor?.(a.player_id)}>
                <Avatar avatar={a.avatar} playerId={a.player_id} name={a.name} size="xs" />
                <span><b>{a.name}</b><small>{a.persona} · {formatFollowers(a.followers)} followers</small></span>
              </button>
              <dl>
                <div><dt>Fans like him</dt><dd className={a.fan_sentiment < 40 ? "is-bad" : ""}>{Math.round(Number(a.fan_sentiment) || 0)}</dd></div>
                <div><dt>Media stress</dt><dd className={a.media_stress > 65 ? "is-bad" : ""}>{Math.round(Number(a.media_stress) || 0)}</dd></div>
              </dl>
              {a.posting_ban ? <p className="sn-note">You banned him from posting</p> : null}
              {inc ? (
                <div className="sn-acct__inc">
                  <b>{INCIDENT_LABEL[inc.kind] || "Trouble online"}</b>
                  {inc.text ? <p>{s(inc.text).slice(0, 140)}</p> : null}
                  <button type="button" className="dk-btn is-main" onClick={() => onMeet?.(a.player_id)}>Call him in</button>
                </div>
              ) : null}
            </div>
          );
        })}
        {!accounts.length ? <p className="dk-none">Play a day and their posts show up here.</p> : null}
        {accounts.length > 6 ? <button type="button" className="dk-btn" onClick={() => setAll((v) => !v)}>{all ? "Show fewer" : `Show all ${accounts.length}`}</button> : null}
      </section>
      {incidents.length ? (
        <section className="sn-box">
          <h3>Recent trouble</h3>
          {incidents.slice(0, 8).map((i, idx) => (
            <div key={`${i.player_id}-${i.kind}-${idx}`} className="sn-inc">
              <Avatar avatar={i.avatar} playerId={i.player_id} name={i.player_name} size="xs" />
              <span><b>{i.player_name}</b><small>{INCIDENT_LABEL[i.kind] || i.kind}{i.is_user_team ? " · Your team" : ""}</small></span>
            </div>
          ))}
        </section>
      ) : null}
    </>
  );
}
