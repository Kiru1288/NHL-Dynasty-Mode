// Shared page chrome: page bar, segmented controls, selects, search.
import React, { useRef } from "react";

/* =========================================================
   SHARED PAGE CHROME
   Every Stats Central page uses the same tiers, top to bottom:
     1. hero        back · title · league switch (NHL / AHL / ECHL / Europe)
     2. sections    Teams · Players · Leaders · Playoffs · Prospects
     3. page bar    what you are looking at: heading + view tabs
     4. filter row  how it is filtered: show · groups · search · reset
   Pages never build their own header; they pass content to ScPageBar.
========================================================= */
export function ScSegmented({ label, value, onChange, options, className = "" }) {
  return (
    <div className={`scn-seg ${className}`.trim()} role="group" aria-label={label || undefined}>
      {label ? <span className="scn-label">{label}</span> : null}
      <div className="scn-seg__opts">
        {options.map(([id, text]) => (
          <button
            key={id}
            type="button"
            className={value === id ? "is-active" : ""}
            aria-pressed={value === id}
            onClick={() => onChange(id)}
          >
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ScSelect({ label, value, onChange, children }) {
  return (
    <label className="scn-field">
      <span className="scn-label">{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)} aria-label={label}>
        {children}
      </select>
    </label>
  );
}

export function ScSearch({ value, onChange, placeholder }) {
  return (
    <label className="scn-search">
      <span aria-hidden="true">⌕</span>
      <input
        type="search"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        aria-label={placeholder}
      />
    </label>
  );
}

export function ScPageBar({ eyebrow, title, meta, tabs, activeTab, onTabChange, tabsLabel = "Views", filters, onReset }) {
  const tabRefs = useRef({});
  let lastGroup;
  const onTabsKeyDown = (event) => {
    if (!tabs || !tabs.length) return;
    const ids = tabs.map((item) => item.id);
    const at = ids.indexOf(activeTab);
    const nextIdx =
      event.key === "ArrowRight" ? (at + 1) % ids.length
        : event.key === "ArrowLeft" ? (at - 1 + ids.length) % ids.length
          : event.key === "Home" ? 0
            : event.key === "End" ? ids.length - 1
              : -1;
    if (nextIdx < 0) return;
    event.preventDefault();
    const item = tabs[nextIdx];
    onTabChange(item.id, item);
    tabRefs.current[item.id]?.focus();
  };
  return (
    <section className="scn-pagebar">
      <div className="scn-pagebar__top">
        <div className="scn-pagebar__heading">
          {eyebrow ? <span>{eyebrow}</span> : null}
          <strong>{title}</strong>
          {meta ? <em>{meta}</em> : null}
        </div>
        {tabs && tabs.length ? (
          <nav className="scn-viewtabs" aria-label={tabsLabel} onKeyDown={onTabsKeyDown}>
            {tabs.map((item) => {
              const sep = lastGroup !== undefined && item.group !== lastGroup;
              lastGroup = item.group;
              return (
                <React.Fragment key={item.id}>
                  {sep ? <i className="scn-viewtabs__sep" aria-hidden="true" /> : null}
                  <button
                    ref={(node) => { tabRefs.current[item.id] = node; }}
                    type="button"
                    className={activeTab === item.id ? "is-active" : ""}
                    aria-pressed={activeTab === item.id}
                    onClick={() => onTabChange(item.id, item)}
                  >
                    {item.label}
                  </button>
                </React.Fragment>
              );
            })}
          </nav>
        ) : null}
      </div>
      {filters ? (
        <div className="scn-filterbar">
          {filters}
          {onReset ? (
            <button type="button" className="scn-reset" onClick={onReset}>
              Reset
            </button>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

export function StatsChipGroup({ label, value, onChange, options }) {
  return (
    <div className="sc-column-preset-toggle" role="group" aria-label={label}>
      {options.map(([id, text]) => (
        <button
          key={id}
          type="button"
          className={value === id ? "is-active" : ""}
          aria-pressed={value === id}
          onClick={() => onChange(id)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
