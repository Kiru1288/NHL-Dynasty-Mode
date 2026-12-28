import React from "react";

/**
 * Why he does or doesn't want to sign with this club: city, market, Canadian
 * market, roster and role. Effects are points on the Deal interest meter.
 */
export function InterestFactors({ factors, fit, title = "Fit with your club" }) {
  const list = Array.isArray(factors) ? factors : Array.isArray(fit?.factors) ? fit.factors : [];
  const score = Number(fit?.score);
  const premium = Number(fit?.fit_premium_pct);
  const tone = (n) => (Number(n) >= 0 ? "is-good" : "is-bad");
  return (
    <div className="nif" aria-label="Signing factors">
      <div className="nif__head">
        <span>{title}</span>
        <span className={Number.isFinite(score) ? tone(score) : "is-muted"}>
          {fit?.label || "Neutral"}
          {Number.isFinite(score) && score !== 0 ? ` (${score > 0 ? "+" : ""}${score.toFixed(1)})` : ""}
        </span>
      </div>
      {list.length ? (
        list.map((f) => (
          <div key={`${f.key}-${f.label}`} className="nif__row">
            <span>{f.label}</span>
            <span className={tone(f.effect)}>
              {Number(f.effect) > 0 ? "+" : ""}
              {Number(f.effect).toFixed(1)}
            </span>
          </div>
        ))
      ) : (
        <p className="nif__empty">No strong feelings about the city, market or roster.</p>
      )}
      {Number.isFinite(premium) && premium > 0.5 ? (
        <p className="nif__premium">Wants about {Math.round(premium)}% over his ask to sign here.</p>
      ) : null}
    </div>
  );
}
