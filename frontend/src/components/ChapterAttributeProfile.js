import React from "react";
import "./dossier/Attributes.css";
import {
  chapterAttributeRows,
  chapterNumericValue,
  SKATER_CHAPTER_ORDER,
  GOALIE_CHAPTER_ORDER,
} from "../utils/chapterAttributes";

const LABEL_TO_KEY = new Map([...SKATER_CHAPTER_ORDER, ...GOALIE_CHAPTER_ORDER].map(([label, key]) => [label, key]));

/** Sub-ratings behind each headline chapter (ratings model v2: chapter = weighted average of these). */
function readBreakdown(player) {
  const prof = player?.chapter_profile || player?.chapterProfile || player?.dossier?.chapter_profile || null;
  const blocks = Array.isArray(prof?.breakdown) ? prof.breakdown : [];
  const byChapter = new Map(blocks.map((b) => [String(b.chapter), b]));
  const extras = Array.isArray(prof?.extras) ? prof.extras.filter((e) => Array.isArray(e?.rows) && e.rows.length) : [];
  return { byChapter, extras };
}

function toneForValue(value) {
  const n = chapterNumericValue(value);
  if (n == null) return "neutral";
  if (n >= 84) return "good";
  if (n >= 72) return "neutral";
  return "warn";
}

function formatValue(value) {
  if (value == null) return "—";
  if (typeof value === "object" && value.band) {
    return `${value.lo}–${value.high ?? value.hi}`;
  }
  const n = chapterNumericValue(value);
  return n != null ? String(n) : "—";
}

function subTone(v) {
  if (!Number.isFinite(v)) return "neutral";
  if (v >= 85) return "good";
  if (v >= 72) return "neutral";
  if (v >= 58) return "mid";
  return "warn";
}

function SubRow({ row }) {
  const v = Number(row?.v);
  const pct = Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : 0;
  return (
    <div className="chapter-sub__row">
      <span title={row.label}>{row.label}</span>
      <i className="chapter-sub__track" aria-hidden="true">
        <s className={`is-${subTone(v)}`} style={{ width: `${pct}%` }} />
      </i>
      <b className={`is-${subTone(v)}`}>{Number.isFinite(v) ? Math.round(v) : "—"}</b>
    </div>
  );
}

/** What each trade does once the puck drops. */
const USED_FOR = {
  Shooting: "Who shoots, from where, and how often it goes in",
  Playmaking: "Assists, passing lanes and power-play movement",
  "Puck Skills": "Keeping the puck, beating a man, giveaways",
  "Reads & Positioning": "How good the shots against him are",
  "Stick & Battles": "Takeaways, blocked shots and board wins",
  "Special Teams & Draws": "Penalty-kill minutes. Faceoffs decide who starts with the puck and count in no other number",
  Speed: "Rushes, races and backchecks",
  "Edges & Agility": "Turning defenders and holding gaps",
  "Carrying the Puck": "Zone entries and exits",
  "Hockey Sense": "Choosing the right play under pressure",
  Poise: "Late-game and big-moment play",
  "Strength & Contact": "Hits, net-front and board battles",
  Engine: "How much ice time he can take before fading",
  Leadership: "Room mood, captaincy and meetings",
  Habits: "How fast he grows, and penalties taken",
};

function SubCard({ title, value, sections, tone = "" }) {
  return (
    <article className={`chapter-card${tone ? ` is-${tone}` : ""}`}>
      <header className="chapter-card__head">
        <span>{title}</span>
        {value != null ? <b>{value}</b> : null}
      </header>
      {sections.map((sec) => (
        <div key={sec.title} className="chapter-sub__section">
          {sections.length > 1 || sec.value != null ? (
            <div className="chapter-sub__head">
              <span>{sec.title}</span>
              {sec.value != null ? <b>{sec.value}</b> : null}
            </div>
          ) : null}
          {USED_FOR[sec.title] ? <p className="chapter-sub__use">{USED_FOR[sec.title]}</p> : null}
          {(sec.rows || []).map((r) => <SubRow key={r.id} row={r} />)}
        </div>
      ))}
    </article>
  );
}

export default function ChapterAttributeProfile({ player, compact = false, className = "" }) {
  const rows = chapterAttributeRows(player);
  if (!rows.length) {
    return <p className="chapter-attribute-profile__empty">Chapter ratings are not available for this player.</p>;
  }
  const { byChapter, extras } = compact ? { byChapter: new Map(), extras: [] } : readBreakdown(player);
  const cards = [];
  rows.forEach(([label, value]) => {
    const key = LABEL_TO_KEY.get(label) || String(label).toLowerCase();
    const block = byChapter.get(key);
    if (block && Array.isArray(block.sections) && block.sections.length) {
      cards.push({ key, title: label, value: formatValue(value), sections: block.sections });
    }
  });

  const core = (
    <div className={`chapter-attribute-profile ${compact ? "is-compact" : ""} ${className}`.trim()}>
      {rows.map(([label, value]) => {
        const numeric = chapterNumericValue(value);
        const pct = numeric != null ? Math.max(0, Math.min(100, numeric)) : 0;
        return (
          <div key={label} className="chapter-attribute-profile__row">
            <div className="chapter-attribute-profile__meta">
              <span>{label}</span>
              <strong>{formatValue(value)}</strong>
            </div>
            <div className="chapter-attribute-profile__track" aria-hidden="true">
              <i className={`is-${toneForValue(value)}`} style={{ width: `${pct}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
  if (compact || (!cards.length && !extras.length)) return core;

  return (
    <div className="chapter-attr-v2">
      {core}
      <div className="chapter-attr-v2__label">
        <span>Sub-ratings</span>
        <em>Each headline number is the average of what is listed under it.</em>
      </div>
      <div className="chapter-subgrid">
        {cards.map((c) => (
          <SubCard key={c.key} title={c.title} value={c.value} sections={c.sections} />
        ))}
        {extras.map((panel) => (
          <SubCard key={panel.title} title={panel.title} value={null} sections={[{ title: panel.title, rows: panel.rows }]} tone="extra" />
        ))}
      </div>
    </div>
  );
}
