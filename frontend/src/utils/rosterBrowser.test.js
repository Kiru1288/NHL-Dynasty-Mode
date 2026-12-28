import { applyTradeToRosterBrowser } from "./rosterBrowser";
import { activeRosterCount } from "../screens/CapLedger";

const man = (id, position = "C") => ({ id, player_id: id, position, counts_active: true });
const browser = () => ({ organizations: [
  { team_id: "OTT", nhl: [man("g1", "G"), man("g2", "G"), ...Array.from({ length: 21 }, (_, i) => man(`s${i}`))], ahl: [{ ...man("g3", "G"), counts_active: false }], echl: [], prospects: [] },
  { team_id: "TOR", nhl: [man("t1")], ahl: [], echl: [], prospects: [] },
] });

test("trading a goalie away opens his roster spot straight away", () => {
  const before = browser();
  expect(activeRosterCount(before.organizations[0].nhl)).toBe(23);
  const [ott, tor] = applyTradeToRosterBrowser(before, [{ asset_type: "player", asset_id: "g2", source_team_id: "OTT", acquiring_team_id: "TOR" }]).organizations;
  expect(activeRosterCount(ott.nhl)).toBe(22);
  expect(tor.nhl.map((p) => p.id)).toEqual(["t1", "g2"]);
  expect(before.organizations[0].nhl).toHaveLength(23);
});

test("an AHL player lands on the new club's AHL list and does not count", () => {
  const [ott, tor] = applyTradeToRosterBrowser(browser(), [{ asset_type: "player", asset_id: "g3", acquiring_team_id: "TOR" }]).organizations;
  expect(ott.ahl).toHaveLength(0);
  expect(tor.ahl[0]).toMatchObject({ id: "g3", counts_active: false });
  expect(activeRosterCount(tor.nhl)).toBe(1);
});
