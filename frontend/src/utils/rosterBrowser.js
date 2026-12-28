const KEYS = ["nhl", "ahl", "echl", "prospects"];
// Where a traded player lands on his new club, from the list he left.
const DEST = { nhl: "nhl", ahl: "ahl", echl: "ahl", prospects: "prospects" };
const idOf = (player) => String(player?.id || player?.player_id || "");

/**
 * Move traded players between clubs in a roster_browser payload, so every roster screen
 * shows the deal at once instead of the pre-trade lists. The server copy replaces it after.
 */
export function applyTradeToRosterBrowser(browser, movedPlayers) {
  const moved = new Map(
    (Array.isArray(movedPlayers) ? movedPlayers : [])
      .filter((m) => m?.asset_id && m?.applied !== false && (m.asset_type || "player") === "player")
      .map((m) => [String(m.asset_id), { to: String(m.acquiring_team_id), level: m.to_level === "prospect" ? "prospects" : m.to_level }])
  );
  if (!moved.size || !Array.isArray(browser?.organizations)) return browser;
  const arrivals = [];
  const stripped = browser.organizations.map((org) => {
    const next = { ...org };
    KEYS.forEach((key) => {
      if (!Array.isArray(org?.[key])) return;
      next[key] = org[key].filter((player) => {
        const { to, level } = moved.get(idOf(player)) || {};
        if (!to || to === String(org.team_id)) return true;
        const dest = level || DEST[key];
        arrivals.push({ to, dest, player: { ...player, counts_active: dest === "nhl" ? player.counts_active ?? true : false } });
        return false;
      });
    });
    return next;
  });
  arrivals.forEach(({ to, dest, player }) => {
    const org = stripped.find((o) => String(o.team_id) === to);
    if (org) org[dest] = [...(org[dest] || []), player];
  });
  return { ...browser, organizations: stripped };
}
