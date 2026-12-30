import React from "react";
import "./SideMenu.css";

/* The one menu of a big screen: a list down the left side, one section open at a time.
 * On a phone it is a single picker at the top of the page.
 * sections: [{ key, label, items: [{ key, label, count, urgent }] }] */

function Count({ n, urgent }) {
  return n ? <em className={urgent ? "is-urgent" : ""}>{n}</em> : null;
}

export default function SideMenu({ label, sections, value, onPick }) {
  const here = sections.find((s) => s.items.some((i) => i.key === value)) || sections[0];
  const [open, setOpen] = React.useState(here.key);
  React.useEffect(() => { setOpen(here.key); }, [here.key, value]);
  return (
    <nav className="smn" aria-label={label}>
      <label className="smn-pick">
        <span>Go to</span>
        <select value={value} onChange={(e) => onPick(e.target.value)}>
          {sections.map((s) => (
            s.items.length > 1
              ? <optgroup key={s.key} label={s.label}>{s.items.map((i) => <option key={i.key} value={i.key}>{i.label}{i.count ? ` (${i.count})` : ""}</option>)}</optgroup>
              : <option key={s.key} value={s.items[0].key}>{s.label}</option>
          ))}
        </select>
      </label>
      <ul className="smn-list">
        {sections.map((s) => {
          const alone = s.items.length === 1;
          const shown = !alone && open === s.key;
          const waiting = s.items.reduce((n, i) => n + (i.urgent ? Number(i.count) || 0 : 0), 0);
          return (
            <li key={s.key} className={s === here ? "is-here" : ""}>
              <button type="button" className="smn-head" aria-expanded={alone ? undefined : shown} aria-current={alone && s === here ? "page" : undefined}
                onClick={() => (alone ? onPick(s.items[0].key) : setOpen(shown ? "" : s.key))}>
                <span>{s.label}</span>{shown ? null : <Count n={waiting} urgent />}
              </button>
              {shown ? (
                <ul>
                  {s.items.map((i) => (
                    <li key={i.key}>
                      <button type="button" className={i.key === value ? "is-on" : ""} aria-current={i.key === value ? "page" : undefined} onClick={() => onPick(i.key)}>
                        <span>{i.label}</span><Count n={i.count} urgent={i.urgent} />
                      </button>
                    </li>
                  ))}
                </ul>
              ) : null}
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
