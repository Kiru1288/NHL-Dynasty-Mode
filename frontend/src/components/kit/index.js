import React from "react";
import { getTeamLogoSrc } from "../../utils/teamLogos";
import "./kit.css";

/** The colour of a rating, the same on every draft screen. A range is judged by its middle. */
export const RATE_TIERS = [
  // "generational" key kept for the gold styling; the word itself is reserved for the
  // backend class tier (one every several drafts), never a raw potential number.
  { min: 94, key: "generational", label: "Franchise ceiling" },
  { min: 90, key: "elite", label: "Elite" },
  { min: 86, key: "high", label: "High upside" },
  { min: 82, key: "strong", label: "Strong upside" },
  { min: 77, key: "moderate", label: "Moderate upside" },
  { min: 72, key: "depth", label: "Depth upside" },
  { min: 0, key: "fringe", label: "Limited upside" },
];
export function rateTier(text) {
  const nums = (String(text ?? "").match(/\d+/g) || []).slice(0, 2).map(Number).filter((n) => n > 0);
  const mid = nums.reduce((a, b) => a + b, 0) / nums.length;
  return nums.length ? RATE_TIERS.find((t) => mid >= t.min) : null;
}
export function RateChip({ text, className = "" }) {
  return <b className={`dk-chip tier-${rateTier(text)?.key || "fog"} ${className}`}>{text || "?"}</b>;
}

/** Overall and potential, always in the same order and always labelled. */
export function Rating({ ovr, pot, className = "" }) {
  const o = Number(ovr);
  const p = Number(pot) > 0 ? Math.max(Number(pot), o || 0) : 0; // past the peak: the ceiling is today's rating
  if (!(o > 0) && !(p > 0)) return null;
  return (
    <span className={`dk-rate ${className}`}>
      {o > 0 ? <span><b>{Math.round(o)}</b><small>OVR</small></span> : null}
      {p > 0 ? <span className="is-pot"><b>{Math.round(p)}</b><small>POT</small></span> : null}
    </span>
  );
}

export function TeamLogo({ team, className = "" }) {
  const t = typeof team === "string" ? { abbreviation: team, abbr: team } : { ...team, abbreviation: team?.abbr || team?.abbreviation };
  const src = getTeamLogoSrc(t);
  return src ? <img className={className} src={src} alt={t.name || t.abbr || ""} /> : <span className={className}>{t.abbr || ""}</span>;
}

export function Tabs({ items, value, onChange, label }) {
  return (
    <div className="dk-tabs" role="tablist" aria-label={label}>
      {items.map(([key, text]) => (
        <button key={key} type="button" role="tab" aria-selected={value === key} className={value === key ? "is-on" : ""} onClick={() => onChange(key)}>{text}</button>
      ))}
    </div>
  );
}

export const money = (v, digits = 2) => (Number.isFinite(Number(v)) ? `$${Number(v).toFixed(digits)}M` : "–");

export const longDate = (iso) => {
  const d = /^\d{4}-\d{2}-\d{2}/.test(String(iso || "")) ? new Date(`${String(iso).slice(0, 10)}T12:00:00`) : null;
  return d ? d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : String(iso || "");
};
