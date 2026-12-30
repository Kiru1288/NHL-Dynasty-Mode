import React, { Suspense, lazy, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import "./Desks.css";

/* A GM Office job, opened on top of the screen it belongs to. The job itself is the same one the GM Office shows. */

const GmOfficeScreen = lazy(() => import("../../screens/GmOfficeScreen"));

const NAMES = {
  naming: "Arena name", agents: "Agents", sale: "Who owns the club", room: "The room", house: "House rules", medical: "Medical room", people: "Your people",
  practice: "Practice", plays: "Your plays", shots: "Shootout list", ebug: "Emergency goalie", rumour: "Draft rumours", families: "Families",
  number: "Moneyball", poll: "Players' poll", machine: "Season machine", building: "Facilities", tradition: "Traditions", box: "Box office",
  hindsight: "Was I right?", after: "Former players", long: "The long view", cards: "Hockey cards", country: "National team", abroad: "Games abroad", school: "Hockey schools",
  allstar: "All-Star weekend", panel: "TV panel", blood: "Bad blood", rookies: "Rookie tournament", exit: "Exit meetings", last: "One last year",
  book: "The book on you", rival: "Your rival", tapes: "Goal tapes", org: "Budget and deadline",
};

function OfficeBox({ title, tabs, onClose }) {
  const [tab, setTab] = useState(tabs[0]);
  const box = useRef(null);
  useEffect(() => {
    box.current?.focus();
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [onClose]);
  return createPortal(
    <div className="dsk" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="ofd" ref={box} tabIndex={-1}>
        <header>
          <h2>{title}</h2>
          {tabs.length > 1 ? (
            <nav aria-label={title}>{tabs.map((t) => <button key={t} type="button" aria-pressed={t === tab} className={t === tab ? "is-on" : ""} onClick={() => setTab(t)}>{NAMES[t]}</button>)}</nav>
          ) : null}
          <button type="button" className="ofd-close" onClick={onClose}>Close</button>
        </header>
        <Suspense fallback={<p className="ofd-wait">Loading</p>}><GmOfficeScreen key={tab} only={tab} onTab={setTab} /></Suspense>
      </div>
    </div>, document.body);
}

export default function OfficeButton({ tabs, children, className = "" }) {
  const [open, setOpen] = useState(false);
  const close = useRef(() => setOpen(false)).current;
  return (
    <>
      <button type="button" className={`dsk-open ${className}`} onClick={() => setOpen(true)}>{children || NAMES[tabs[0]]}</button>
      {open ? <OfficeBox title={children || NAMES[tabs[0]]} tabs={tabs} onClose={close} /> : null}
    </>
  );
}
