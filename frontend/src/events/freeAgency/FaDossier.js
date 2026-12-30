import React from "react";
import { createPortal } from "react-dom";
import { useGameUI } from "../../game/GameUIContext";
import { PlayerProfileModal, normalizeRosterBrowserPlayer } from "../../screens/RosterScreen";
import { getPlayerDossierRow } from "../../services/franchiseService";

/** The full player file over the free agent board. Shows what the board knows until the whole row arrives. */
export default function FaDossier({ player, onClose }) {
  const { franchiseState } = useGameUI();
  const id = String(player.player_id || player.id || player.pid || "");
  const [full, setFull] = React.useState(null);
  const [tab, setTab] = React.useState("overview");
  React.useEffect(() => {
    let gone = false;
    setFull(null);
    setTab("overview");
    getPlayerDossierRow(id).then((r) => !gone && r?.found && setFull(r.player)).catch(() => {});
    return () => { gone = true; };
  }, [id]);
  const row = React.useMemo(() => {
    const raw = { ...player, id, player_id: id, ...(full || {}) };
    const gone = player.rights_team_id ? {} : { team_id: "", teamId: "", team: "", team_name: "Free agent", teamName: "Free agent", team_abbr: "", teamAbbr: "" };
    // He is on the market, so nothing in the file may treat him as one of your players.
    return { ...normalizeRosterBrowserPlayer({ ...raw, ...gone }, franchiseState, 0), ...gone, _source: "free_agents" };
  }, [player, full, id, franchiseState]);
  // One steady handler: the file listens for Escape, and a redraw mid-press must not drop it.
  const close = React.useRef(onClose);
  close.current = onClose;
  const shut = React.useCallback(() => close.current(), []);
  return createPortal(
    <div className="fz-dossier"><PlayerProfileModal player={row} players={[row]} playerIndex={0} activeTab={tab} setActiveTab={setTab} storylines={[]} franchiseState={franchiseState} onClose={shut} /></div>,
    document.body
  );
}
