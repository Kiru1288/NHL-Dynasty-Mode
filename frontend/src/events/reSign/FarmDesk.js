import React from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { formatFranchiseApiError } from "../../services/api";
import { signFarmDeal } from "../../services/franchiseService";

const GROUPS = [
  ["wants_nhl", "Needs you: wants an NHL deal"],
  ["staff", "Your staff will re-sign them"],
  ["let_go", "You're letting them go"],
  ["signed", "Under contract next season"],
];
const money = (m) => (Number(m) < 1 ? `$${Math.round(Number(m) * 1000)}K` : `$${Number(m).toFixed(2)}M`);
const yearsText = (n) => `${n} year${Number(n) === 1 ? "" : "s"}`;

function Face({ row, size }) {
  return <span className="resign-shot-frame"><PlayerHeadshot player={ensurePlayerHeadshotFields({ ...row })} size={size} /></span>;
}

function planText(row) {
  if (row.status === "wants_nhl") return "Two-way deal or he leaves";
  if (row.status === "let_go") return "Leaves at free agency";
  if (row.two_way) return `Two-way deal, ${yearsText(row.years_left)}`;
  if (row.status === "signed") return row.signed_by_you ? `You signed him, ${yearsText(row.years_left)}` : `${yearsText(row.years_left)} left`;
  return `${row.plan_kind === "echl" ? "ECHL" : "AHL"} deal, ${yearsText(row.plan_years)}`;
}

/** Re-sign phase, farm tab: the staff renews these deals unless the GM picks someone. */
export default function FarmDesk({ farm, onResult }) {
  const rows = farm?.players || [];
  const [pickedId, setPickedId] = React.useState("");
  const [years, setYears] = React.useState(1);
  const [busy, setBusy] = React.useState(false);
  const [message, setMessage] = React.useState(null);
  const panelRef = React.useRef(null);
  const pick = (id) => {
    setPickedId(id);
    setMessage(null);
    // On narrow screens the deal panel sits under the list.
    if (window.innerWidth <= 1100) requestAnimationFrame(() => panelRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
  };
  const picked = rows.find((r) => r.player_id === pickedId) || rows[0] || null;

  const act = async (action) => {
    if (busy || !picked) return;
    setBusy(true);
    setMessage(null);
    try {
      const res = await signFarmDeal({ player_id: picked.player_id, action, years });
      setPickedId(picked.player_id);
      setMessage({ ok: true, text: res.message });
      onResult?.(res);
    } catch (e) {
      setMessage({ ok: false, text: formatFranchiseApiError(e) });
    } finally {
      setBusy(false);
    }
  };

  if (!rows.length) return <p className="resign-empty">Nobody in your organization is on an AHL-only or ECHL deal.</p>;
  const staff = farm.counts?.staff || 0;
  const ends = picked && picked.status !== "signed";

  return <>
    <p className="fmd-lead">
      <b>{staff ? `Your staff re-signs ${staff === 1 ? "1 farm player" : `${staff} farm players`} when free agency opens.` : "No farm deals are left for your staff."}</b>
      <span>Like someone? Pick him and choose his deal yourself.</span>
    </p>
    <div className="resign-table-layout">
      <div className="resign-table-wrap">
        <table className="resign-table fmd-table">
          <thead><tr><th>Player</th><th>Rating</th><th>Could reach</th><th>Next season</th></tr></thead>
          <tbody>
            {GROUPS.map(([key, label]) => {
              const list = rows.filter((r) => r.status === key);
              return list.length ? <React.Fragment key={key}>
                <tr className={`resign-group-row is-${key}`}><td colSpan={4}><span>{label}</span><em>{list.length}</em></td></tr>
                {list.map((r) => <tr key={r.player_id} className={`is-actionable${picked?.player_id === r.player_id ? " is-selected" : ""}`} onClick={() => pick(r.player_id)}>
                  <td><button type="button" className="fmd-pick" aria-pressed={picked?.player_id === r.player_id}>
                    <Face row={r} size="sm" />
                    <span className="rsd-who"><strong>{r.name}</strong><small>{r.position}, age {r.age}, {r.level}</small></span>
                  </button></td>
                  <td><b className="rsd-ovr">{r.overall}</b></td>
                  <td>{r.potential}</td>
                  <td className="fmd-plan">{planText(r)}</td>
                </tr>)}
              </React.Fragment> : null;
            })}
          </tbody>
        </table>
      </div>
      <aside ref={panelRef} className="resign-detail-panel fmd-panel" aria-label={`${picked.name}'s deal`}>
        <div className="resign-identity">
          <div className="resign-identity-shot"><Face row={picked} size="lg" /></div>
          <div className="resign-identity-copy">
            <h3>{picked.name}</h3>
            <p>{picked.position}, age {picked.age}, {picked.level}</p>
            <p>Rated {picked.overall}, could reach {picked.potential}</p>
          </div>
        </div>
        <div className="resign-detail-body">
          {message ? <p className={`fmd-msg ${message.ok ? "is-ok" : "is-bad"}`} role="status">{message.text}</p> : null}
          {picked.two_way ? <p className="resign-ask__note">He's on a two-way deal. You can call him up next season.</p> : <>
          <div className="fmd-years" role="group" aria-label="Years">
            <span>Years</span>
            {[1, 2, 3].map((n) => <button type="button" key={n} aria-pressed={years === n} className={years === n ? "is-on" : ""} onClick={() => setYears(n)}>{n}</button>)}
          </div>
          <button type="button" className="fmd-deal is-two" disabled={busy || !farm.two_way_open} onClick={() => act("two_way")}>
            <b>Sign a two-way deal</b>
            <span>{farm.two_way_open ? `You can call him up. ${money(farm.nhl_min_m)} a year in the NHL. Uses one of your 50 contract spots.` : farm.two_way_blocked}</span>
          </button>
          {ends ? <button type="button" className="fmd-deal" disabled={busy || picked.status === "wants_nhl"} onClick={() => act("ahl")}>
            <b>Sign an AHL-only deal</b>
            <span>{picked.status === "wants_nhl" ? "He won't take one. He wants an NHL deal." : `He can't be called up. ${money(farm.ahl_min_m)} a year. No cap hit and no contract spot.`}</span>
          </button> : <p className="resign-ask__note">He already has an AHL-only deal for next season. A two-way deal replaces it.</p>}
          {ends && picked.status !== "wants_nhl" ? <button type="button" className="fmd-out" disabled={busy} onClick={() => act(picked.status === "let_go" ? "staff" : "let_go")}>
            {picked.status === "let_go" ? "Let the staff re-sign him" : "Let him go"}
          </button> : null}
          </>}
        </div>
      </aside>
    </div>
  </>;
}
